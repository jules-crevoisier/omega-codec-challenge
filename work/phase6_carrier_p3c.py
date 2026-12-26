#!/usr/bin/env python3
import argparse
import copy
import pickle
import sys
import time
from pathlib import Path
import einops
import numpy as np
import torch
import torch.nn.functional as F

REPO = Path(__file__).resolve().parent.parent
WORK = REPO / "work"
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(WORK))
sys.path.insert(0, str(REPO / "work/ref_pr158"))

import dz_motion
from frame_utils import rgb_to_yuv6
from modules import DistortionNet, posenet_sd_path, segnet_sd_path
from omega_carrier_v2 import decode_carrier_v2, encode_carrier_v2, selftest as carrier_v2_selftest
from phase2_fix_outliers import compute_ag_jac
from phase5a_compress_carrier import FastPoseEvalCL, est_bits, fast_dither_mode, fit_best_ar
from phase5a_fit_sparse_carrier import CachedChunkPoseEval, atomic_save_npy

PROFILES = [
    ("P1_m065", [4.0e-5, 3.5e-4, 9.0e-4, 8.0e-4, 1.5e-3, 7.5e-4, 2.0e-3, 2.0e-3, 2.0e-3]),
    ("P2_m090", [5.0e-5, 4.5e-4, 1.3e-3, 1.1e-3, 2.2e-3, 1.0e-3, 2.8e-3, 2.8e-3, 2.8e-3]),
]


def _nnz_counts(x: np.ndarray) -> tuple[int, int, int, int, int]:
    nnz = (x[:, 6:9] != 0.0).sum(axis=1)
    c6 = int((nnz == 0).sum())
    c7 = int((nnz == 1).sum())
    c8 = int((nnz == 2).sum())
    c9 = int((nnz == 3).sum())
    return c6, c7, c8, c9, int(nnz.sum())


def kn_from_q(q_arr: np.ndarray, mean9: np.ndarray, step_f16: np.ndarray) -> np.ndarray:
    return mean9[None, :] + q_arr.astype(np.float32) * step_f16[None, :]


def load_shared():
    seen_mm = np.memmap(WORK / "seen_p3c_dith_600.f32", mode="r", dtype=np.float32, shape=(600, 3, 384, 512))
    tok_p3c = np.load(WORK / "tok_p3c_600.npy")
    gt_pose = np.load(WORK / "gt_pose.npy").astype(np.float64)
    net = DistortionNet().eval()
    net.load_state_dicts(posenet_sd_path, segnet_sd_path, torch.device("cpu"))
    for p in net.parameters():
        p.requires_grad_(False)
    return seen_mm, tok_p3c, gt_pose, net


def make_posenet_cl(net) -> torch.nn.Module:
    posenet_cl = copy.deepcopy(net.posenet).to(memory_format=torch.channels_last).eval()
    for p in posenet_cl.parameters():
        p.requires_grad_(False)
    return posenet_cl


@torch.inference_mode()
def eval_dith(seen_mm, tok_p3c: np.ndarray, net, posenet_model, indices: np.ndarray, knobs_sub: np.ndarray, batch_size: int = 8, use_cl: bool = True) -> np.ndarray:
    N = len(indices)
    out = np.empty((N, 6), dtype=np.float32)
    preprocess_fn = net.posenet.preprocess_input
    for s in range(0, N, batch_size):
        e = min(s + batch_size, N)
        idx = indices[s:e]
        seen_b = torch.from_numpy(np.array(seen_mm[idx], dtype=np.float32, copy=True)).clamp(0.0, 255.0)
        tok_b = torch.from_numpy(tok_p3c[idx]).long()
        kn_b = torch.from_numpy(knobs_sub[s:e].astype(np.float32))
        sl_raw = dz_motion.slave(seen_b, tok_b, kn_b).clamp(0.0, 255.0)
        sl_u8 = fast_dither_mode(sl_raw, mode="nearest", etol=0.004)
        sl_seen = F.interpolate(sl_u8.float(), size=(384, 512), mode="bilinear")
        pair = torch.stack([sl_seen, seen_b], dim=1)
        yuv = preprocess_fn(pair)
        if use_cl:
            yuv = yuv.to(memory_format=torch.channels_last)
        out[s:e] = posenet_model(yuv)["pose"][..., :6].numpy()
    return out


def stage_refit(seen_mm, tok_p3c, gt_pose, net):
    t0 = time.time()
    x = np.load(WORK / "knobs_rdo_l0_600.npy").astype(np.float64)
    J = np.load(WORK / "pose_J_rdo_l0_600.npy").astype(np.float64)
    x_orig = x.copy()
    p = np.empty((600, 6), dtype=np.float64)
    mse = np.empty(600, dtype=np.float64)

    posenet_cl = make_posenet_cl(net)
    evaluator_cl = FastPoseEvalCL(net, seen_mm, tok_p3c)
    u_g, v_g = dz_motion.pixel_grid(torch.device("cpu"))
    rho_g = ((v_g - dz_motion.V0) / dz_motion.FX).clamp_min(0.0)

    c6, c7, c8, c9, nz0 = _nnz_counts(x)
    print(f"=== Stage refit start ({time.time()-t0:.1f}s): warm-start 6k={c6}, 7k={c7}, 8k={c8}, 9k={c9}, nz678={nz0}/1800 ===", flush=True)

    for cs, ce in ((0, 300), (300, 600)):
        N_c = ce - cs
        cev = CachedChunkPoseEval(posenet_cl, seen_mm, tok_p3c, cs, ce)
        loc_all = np.arange(N_c, dtype=np.int64)
        gt_c = gt_pose[cs:ce]
        x_c = x[cs:ce]
        p_c = cev.eval_local(loc_all, x_c, batch_size=8).astype(np.float64)
        m_c = np.mean((p_c - gt_c) ** 2, axis=1)
        print(f"  Chunk [{cs}:{ce}] init ({time.time()-t0:.1f}s): MSE={m_c.mean():.4e}, med={np.median(m_c):.3e}, >8e-8={int((m_c>8e-8).sum())}", flush=True)

        for it in range(1, 6):
            rem = np.where(m_c > 1e-8)[0]
            if len(rem) == 0:
                break
            dx = np.zeros((len(rem), 9), dtype=np.float64)
            for pos, li in enumerate(rem):
                keep = [0, 1, 2, 3, 4, 5] + [k for k in (6, 7, 8) if x_c[li, k] != 0.0]
                Jk = J[cs + int(li)][:, keep]
                rk = p_c[li] - gt_c[li]
                dk = -np.linalg.solve(Jk.T @ Jk + 5e-4 * np.eye(len(keep)), Jk.T @ rk)
                md = float(np.abs(dk).max())
                if md > 0.05:
                    dk *= 0.05 / md
                dx[pos, keep] = dk

            for alpha in (1.0, 0.3):
                sl = np.where(m_c[rem] > 1e-8)[0] if alpha == 0.3 else np.arange(len(rem))
                if len(sl) == 0:
                    break
                sub = rem[sl]
                xt = x_c[sub] + alpha * dx[sl]
                pt = cev.eval_local(sub, xt, batch_size=8).astype(np.float64)
                mt = np.mean((pt - gt_c[sub]) ** 2, axis=1)
                b = mt < m_c[sub]
                if b.any():
                    w = sub[b]
                    x_c[w] = xt[b]
                    p_c[w] = pt[b]
                    m_c[w] = mt[b]
            print(f"  Chunk [{cs}:{ce}] Frozen-J it {it}/5 ({time.time()-t0:.1f}s, rem={len(rem)}): MSE={m_c.mean():.4e}, >8e-8={int((m_c>8e-8).sum())}", flush=True)

        x[cs:ce] = x_c
        p[cs:ce] = p_c
        mse[cs:ce] = m_c
        del cev

    print(f"After Frozen-J ({time.time()-t0:.1f}s): 600f MSE={mse.mean():.8e}, med={np.median(mse):.3e}, >8e-8={int((mse>8e-8).sum())}, >1e-7={int((mse>1e-7).sum())}", flush=True)
    atomic_save_npy(WORK / "knobs_p3c_l0_600.npy", x.astype(np.float32))
    atomic_save_npy(WORK / "pose_p_p3c_l0_600.npy", p.astype(np.float32))
    atomic_save_npy(WORK / "pose_J_p3c_l0_600.npy", J.astype(np.float32))

    # Exact autograd AGLM preserving active sparsity
    act_base = np.where(mse > 8e-8)[0]
    ag_props = [(1e-2, 1.0), (1e-3, 1.0), (1e-2, 0.3), (1e-1, 1.0)]
    for ag_it in range(1, 5):
        act = act_base[mse[act_base] > 8e-8]
        if len(act) == 0:
            break
        p_ag, J_ag = compute_ag_jac(net.posenet, seen_mm, tok_p3c, act, x[act], u_g, v_g, rho_g, batch_size=8)
        J[act] = J_ag.astype(np.float64)
        p_ref = p_ag.astype(np.float64).copy()
        for lam, alpha in ag_props:
            sl = np.where(mse[act] > 8e-8)[0]
            if len(sl) == 0:
                break
            sub = act[sl]
            dx = np.zeros((len(sub), 9), dtype=np.float64)
            for pos, loc_i in enumerate(sl):
                f = int(sub[pos])
                keep = [0, 1, 2, 3, 4, 5] + [k for k in (6, 7, 8) if x[f, k] != 0.0]
                Jk = J_ag[loc_i][:, keep].astype(np.float64)
                rk = p_ref[loc_i] - gt_pose[f]
                dk = -np.linalg.solve(Jk.T @ Jk + lam * np.eye(len(keep)), Jk.T @ rk)
                md = float(np.abs(dk).max())
                if md > 0.06:
                    dk *= 0.06 / md
                dx[pos, keep] = dk
            xt = x[sub] + alpha * dx
            pt = evaluator_cl.eval_subset(sub, xt, batch_size=8).astype(np.float64)
            mt = np.mean((pt - gt_pose[sub]) ** 2, axis=1)
            b = mt < mse[sub]
            if b.any():
                w = sub[b]
                x[w] = xt[b]
                p[w] = pt[b]
                mse[w] = mt[b]
                p_ref[sl[b]] = pt[b]
        atomic_save_npy(WORK / "knobs_p3c_l0_600.npy", x.astype(np.float32))
        atomic_save_npy(WORK / "pose_p_p3c_l0_600.npy", p.astype(np.float32))
        atomic_save_npy(WORK / "pose_J_p3c_l0_600.npy", J.astype(np.float32))
        print(f"  AGLM it {ag_it}/4 ({time.time()-t0:.1f}s, act={len(act)}): 600f MSE={mse.mean():.8e}, >8e-8={int((mse>8e-8).sum())}, >1e-7={int((mse>1e-7).sum())}", flush=True)

    # Check frames still > 5e-7 with full 9k (cap at 10 frames)
    hi = np.where(mse > 5e-7)[0]
    if len(hi) > 10:
        hi = hi[np.argsort(mse[hi])[::-1][:10]]
    if len(hi) > 0:
        xt = x[hi].copy()
        pt = p[hi].copy()
        mt = mse[hi].copy()
        for _ in range(3):
            p_ag, J_ag = compute_ag_jac(net.posenet, seen_mm, tok_p3c, hi, xt, u_g, v_g, rho_g, batch_size=8)
            p_ref = p_ag.astype(np.float64).copy()
            for lam, alpha in ag_props:
                dx = np.zeros((len(hi), 9), dtype=np.float64)
                for pos in range(len(hi)):
                    Jk = J_ag[pos].astype(np.float64)
                    dk = -np.linalg.solve(Jk.T @ Jk + lam * np.eye(9), Jk.T @ (p_ref[pos] - gt_pose[hi[pos]]))
                    md = float(np.abs(dk).max())
                    if md > 0.06:
                        dk *= 0.06 / md
                    dx[pos] = dk
                x_try = xt + alpha * dx
                p_try = evaluator_cl.eval_subset(hi, x_try, batch_size=8).astype(np.float64)
                m_try = np.mean((p_try - gt_pose[hi]) ** 2, axis=1)
                b = m_try < mt
                if b.any():
                    xt[b] = x_try[b]
                    pt[b] = p_try[b]
                    mt[b] = m_try[b]
                    p_ref[b] = p_try[b]
        for pos, f in enumerate(hi):
            if mt[pos] < 0.5 * mse[f] and (mse[f] - mt[pos]) > 2e-7:
                print(f"  9k escape frame {f}: {mse[f]:.3e} -> {mt[pos]:.3e}", flush=True)
                x[f] = xt[pos]
                p[f] = pt[pos]
                mse[f] = mt[pos]

    atomic_save_npy(WORK / "knobs_p3c_l0_600.npy", x.astype(np.float32))
    atomic_save_npy(WORK / "pose_p_p3c_l0_600.npy", p.astype(np.float32))
    atomic_save_npy(WORK / "pose_J_p3c_l0_600.npy", J.astype(np.float32))

    c6, c7, c8, c9, nz_f = _nnz_counts(x)
    top10 = np.argsort(mse)[::-1][:10]
    print(
        f"\nSTAGE REFIT DONE in {time.time()-t0:.1f}s:\n"
        f"  6k={c6}, 7k={c7}, 8k={c8}, 9k={c9}, nz678={nz_f}/1800\n"
        f"  600f Cont MSE={mse.mean():.8e} (sqrt={np.sqrt(10*mse.mean()):.6f}), median={np.median(mse):.3e}, >1e-7={int((mse>1e-7).sum())}\n"
        f"  Top-10 worst frames: {[(int(f), round(float(mse[f]), 10)) for f in top10]}",
        flush=True,
    )


def stage_refit_jac(seen_mm, tok_p3c, gt_pose, net):
    t0 = time.time()
    x = np.load(WORK / "knobs_p3c_l0_600.npy").astype(np.float64)
    x_orig = np.load(WORK / "knobs_rdo_l0_600.npy").astype(np.float64)
    p = np.load(WORK / "pose_p_p3c_l0_600.npy").astype(np.float64)
    J = np.load(WORK / "pose_J_p3c_l0_600.npy").astype(np.float64)
    mse = np.mean((p - gt_pose) ** 2, axis=1)

    u_g, v_g = dz_motion.pixel_grid(torch.device("cpu"))
    rho_g = ((v_g - dz_motion.V0) / dz_motion.FX).clamp_min(0.0)

    max_move = np.max(np.abs(x - x_orig), axis=1)
    ref_mask = (max_move > 0.002) | (mse > 5e-8)
    ref_idx = np.where(ref_mask)[0]
    if len(ref_idx) > 180:
        score_ref = max_move[ref_idx] / 0.002 + mse[ref_idx] / 5e-8
        ref_idx = np.sort(ref_idx[np.argsort(score_ref)[::-1][:180]])
    print(f"=== Stage refit_jac: refreshing exact autograd J on {len(ref_idx)} frames ===", flush=True)
    if len(ref_idx) > 0:
        _p_r, J_r = compute_ag_jac(net.posenet, seen_mm, tok_p3c, ref_idx, x[ref_idx], u_g, v_g, rho_g, batch_size=8)
        J[ref_idx] = J_r.astype(np.float64)
        atomic_save_npy(WORK / "pose_J_p3c_l0_600.npy", J.astype(np.float32))
    print(f"STAGE REFIT_JAC DONE in {time.time()-t0:.1f}s ({len(ref_idx)} frames updated)", flush=True)


def guarded_k0_newton(evaluator_cl, gt_pose, mean9, J0, J0_sq_damped, q_cur, p_cur, mse_cur, step_f16: np.ndarray, cand_idx: np.ndarray, max_step: int = 30, do_half_fallback: bool = True, eval_fn=None):
    if len(cand_idx) == 0:
        return np.zeros(0, dtype=np.int64)
    r_nl = p_cur - gt_pose
    num = -np.sum(J0[cand_idx] * r_nl[cand_idx], axis=1)
    dq0 = np.clip(np.round((num / J0_sq_damped[cand_idx]) / float(step_f16[0])).astype(np.int64), -max_step, max_step)
    nz = dq0 != 0
    if not nz.any():
        return np.zeros(0, dtype=np.int64)
    sub = cand_idx[nz]
    dq_nz = dq0[nz]
    q_try = q_cur[sub].copy()
    q_try[:, 0] += dq_nz
    run_eval = eval_fn if eval_fn is not None else (lambda idx, kn: evaluator_cl.eval_subset(idx, kn, batch_size=8))
    pt = run_eval(sub, kn_from_q(q_try, mean9, step_f16)).astype(np.float64)
    mt = np.mean((pt - gt_pose[sub]) ** 2, axis=1)
    b = mt < mse_cur[sub]
    improved = []
    if b.any():
        w = sub[b]
        q_cur[w] = q_try[b]
        p_cur[w] = pt[b]
        mse_cur[w] = mt[b]
        improved.append(w)

    if do_half_fallback:
        fail_mask = (~b) & (mse_cur[sub] > 1e-7)
        if fail_mask.any():
            sub2 = sub[fail_mask]
            dq_half = dq_nz[fail_mask] // 2
            nz2 = dq_half != 0
            if nz2.any():
                sub2 = sub2[nz2]
                q_try2 = q_cur[sub2].copy()
                q_try2[:, 0] += dq_half[nz2]
                pt2 = run_eval(sub2, kn_from_q(q_try2, mean9, step_f16)).astype(np.float64)
                mt2 = np.mean((pt2 - gt_pose[sub2]) ** 2, axis=1)
                b2 = mt2 < mse_cur[sub2]
                if b2.any():
                    w2 = sub2[b2]
                    q_cur[w2] = q_try2[b2]
                    p_cur[w2] = pt2[b2]
                    mse_cur[w2] = mt2[b2]
                    improved.append(w2)
    return np.unique(np.concatenate(improved)) if improved else np.zeros(0, dtype=np.int64)


def stage_quant_screen(seen_mm, tok_p3c, gt_pose, net):
    t0 = time.time()
    carrier_v2_selftest()
    x_l0 = np.load(WORK / "knobs_p3c_l0_600.npy").astype(np.float64)
    J = np.load(WORK / "pose_J_p3c_l0_600.npy").astype(np.float64)
    N = 600
    all_idx = np.arange(N, dtype=np.int64)
    evaluator_cl = FastPoseEvalCL(net, seen_mm, tok_p3c)

    mean6 = x_l0[:, :6].mean(axis=0).astype(np.float32)
    mean9 = np.zeros(9, dtype=np.float32)
    mean9[:6] = mean6
    mean9_f64 = mean9.astype(np.float64)
    J0 = J[:, :, 0]
    J0_sq_damped = np.sum(J0 ** 2, axis=1) + 1e-4

    print("=== Stage quant_screen: Direct Round + 1 Guarded k[0] Newton Pass ===", flush=True)
    screened = []
    for tag, st_raw in PROFILES:
        step_f16 = np.asarray(st_raw, dtype="<f2").astype(np.float32)
        step_f64 = step_f16.astype(np.float64)
        q = np.zeros((N, 9), dtype=np.int64)
        for k in range(9):
            if float(step_f16[k]) > 0.0:
                q[:, k] = np.round((x_l0[:, k] - float(mean9_f64[k])) / float(step_f64[k])).astype(np.int64)

        p_cl = evaluator_cl.eval_subset(all_idx, kn_from_q(q, mean9, step_f16), batch_size=8).astype(np.float64)
        mse_arr = np.mean((p_cl - gt_pose) ** 2, axis=1)
        guarded_k0_newton(evaluator_cl, gt_pose, mean9, J0, J0_sq_damped, q, p_cl, mse_arr, step_f16, np.where(mse_arr > 1.5e-8)[0], max_step=30, do_half_fallback=True)

        kn0 = kn_from_q(q, mean9, step_f16)
        ar9 = fit_best_ar(kn0, mean6, step_f16)
        blob0 = encode_carrier_v2(kn0, mean6, step_f16, ar9, q=q)
        mse_cl = float(mse_arr.mean())
        med_cl = float(np.median(mse_arr))
        sc_cl = float(np.sqrt(10.0 * mse_cl) + 25.0 * len(blob0) / 37545489.0)
        nz678 = int((q[:, 6:9] != 0).sum())
        gt150 = int((mse_arr > 1.5e-7).sum())
        print(
            f"  SCREEN {tag:10s} ({time.time()-t0:5.1f}s): bytes={len(blob0):4d}, CL_MSE={mse_cl:.8e}, "
            f"med={med_cl:.3e}, >1.5e-7={gt150:2d}, nz678={nz678:3d}, contrib={sc_cl:.6f}",
            flush=True,
        )
        screened.append((sc_cl, tag, step_f16, ar9, q, p_cl, len(blob0), mse_cl, nz678, mean6))

    screened.sort(key=lambda z: z[0])
    with open(WORK / "phase6_quant_screen.pkl", "wb") as f:
        pickle.dump(screened, f)
    print(f"Saved work/phase6_quant_screen.pkl (winner={screened[0][1]}, contrib={screened[0][0]:.6f})", flush=True)


def stage_quant_polish(seen_mm, tok_p3c, gt_pose, net):
    t0 = time.time()
    carrier_v2_selftest()
    with open(WORK / "phase6_quant_screen.pkl", "rb") as f:
        screened = pickle.load(f)
    J = np.load(WORK / "pose_J_p3c_l0_600.npy").astype(np.float64)
    p_l0 = np.load(WORK / "pose_p_p3c_l0_600.npy").astype(np.float64)
    cont_mse = np.mean((p_l0 - gt_pose) ** 2, axis=1)

    N = 600
    evaluator_cl = FastPoseEvalCL(net, seen_mm, tok_p3c)
    u_g, v_g = dz_motion.pixel_grid(torch.device("cpu"))
    rho_g = ((v_g - dz_motion.V0) / dz_motion.FX).clamp_min(0.0)
    J0 = J[:, :, 0]
    J0_sq_damped = np.sum(J0 ** 2, axis=1) + 1e-4

    top2 = screened[:2]
    polished = []
    print("=== Stage quant_polish: Phase A + B + B2 Glitch Recovery + C RDO on Top 2 ===", flush=True)
    for sc0, tag, step_f16, ar0, q_in, p_in, nb0, mse0, nz0, mean6 in top2:
        mean9 = np.zeros(9, dtype=np.float32)
        mean9[:6] = mean6
        q_cur = q_in.copy()
        p_cur = p_in.copy()
        mse_cur = np.mean((p_cur - gt_pose) ** 2, axis=1)

        # Phase A: 1 more guarded k[0] Newton pass
        guarded_k0_newton(evaluator_cl, gt_pose, mean9, J0, J0_sq_damped, q_cur, p_cur, mse_cur, step_f16, np.where(mse_cur > 1.5e-8)[0], max_step=30, do_half_fallback=True)
        print(f"  [{tag}] Phase A k[0] ({time.time()-t0:.1f}s): MSE={mse_cur.mean():.4e}, >1.5e-7={int((mse_cur>1.5e-7).sum())}", flush=True)

        # Phase B: 3 passes TR +-1 discrete k[1..5] + active tail + k[0] Newton
        for _p in range(3):
            sub = np.where(mse_cur > 3.5e-8)[0]
            if len(sub) == 0:
                break
            r_nl = p_cur - gt_pose
            prop_idx, prop_q = [], []
            for t in sub:
                keep = [0, 1, 2, 3, 4, 5] + [k for k in (6, 7, 8) if q_cur[t, k] != 0]
                Jk = J[t][:, keep]
                dx_k = -np.linalg.solve(Jk.T @ Jk + 5e-4 * np.eye(len(keep)), Jk.T @ r_nl[t])
                dq = np.zeros(len(keep), dtype=np.int64)
                dq[0] = int(np.clip(np.round(dx_k[0] / float(step_f16[0])), -30, 30))
                for j in range(1, len(keep)):
                    kj = keep[j]
                    dq[j] = int(np.clip(np.round(dx_k[j] / float(step_f16[kj])), -1, 1))
                if (dq[1:] != 0).any():
                    qt = q_cur[t].copy()
                    qt[keep] += dq
                    prop_idx.append(int(t))
                    prop_q.append(qt)
            if len(prop_idx) == 0:
                break
            idx_arr = np.array(prop_idx, dtype=np.int64)
            q_arr = np.array(prop_q, dtype=np.int64)
            pt = evaluator_cl.eval_subset(idx_arr, kn_from_q(q_arr, mean9, step_f16), batch_size=8).astype(np.float64)
            mt = np.mean((pt - gt_pose[idx_arr]) ** 2, axis=1)
            b = mt < mse_cur[idx_arr]
            if b.any():
                w = idx_arr[b]
                q_cur[w] = q_arr[b]
                p_cur[w] = pt[b]
                mse_cur[w] = mt[b]
                guarded_k0_newton(evaluator_cl, gt_pose, mean9, J0, J0_sq_damped, q_cur, p_cur, mse_cur, step_f16, w, max_step=30, do_half_fallback=True)
        print(f"  [{tag}] Phase B TR+-1 ({time.time()-t0:.1f}s): MSE={mse_cur.mean():.4e}, >1.5e-7={int((mse_cur>1.5e-7).sum())}", flush=True)

        # Phase B2: Targeted Glitch Recovery
        glitch_idx = np.where((mse_cur > 1.5e-7) & (mse_cur > cont_mse + 1.0e-7))[0]
        if len(glitch_idx) > 30:
            glitch_idx = glitch_idx[np.argsort(mse_cur[glitch_idx] - cont_mse[glitch_idx])[::-1][:30]]
        if len(glitch_idx) > 0:
            print(f"  [{tag}] Phase B2 glitch recovery on {len(glitch_idx)} frames: {glitch_idx.tolist()}", flush=True)
            for _git in range(3):
                rem_g = glitch_idx[(mse_cur[glitch_idx] > 1.5e-7) & (mse_cur[glitch_idx] > cont_mse[glitch_idx] + 1.0e-7)]
                if len(rem_g) == 0:
                    break
                p_ag, J_ag = compute_ag_jac(net.posenet, seen_mm, tok_p3c, rem_g, kn_from_q(q_cur[rem_g], mean9, step_f16), u_g, v_g, rho_g, batch_size=8)
                p_ref = p_ag.astype(np.float64).copy()
                for lam in (1e-4, 5e-4, 5e-3, 5e-2):
                    prop_pos, prop_q = [], []
                    for pos, t in enumerate(rem_g):
                        keep = [0, 1, 2, 3, 4, 5] + [k for k in (6, 7, 8) if q_cur[t, k] != 0]
                        Jk = J_ag[pos][:, keep].astype(np.float64)
                        rk = p_ref[pos] - gt_pose[t]
                        dx_k = -np.linalg.solve(Jk.T @ Jk + lam * np.eye(len(keep)), Jk.T @ rk)
                        dq = np.zeros(len(keep), dtype=np.int64)
                        dq[0] = int(np.clip(np.round(dx_k[0] / float(step_f16[0])), -30, 30))
                        for j in range(1, len(keep)):
                            kj = keep[j]
                            dq[j] = int(np.clip(np.round(dx_k[j] / float(step_f16[kj])), -2, 2))
                        if (dq != 0).any():
                            qt = q_cur[t].copy()
                            qt[keep] += dq
                            prop_pos.append(pos)
                            prop_q.append(qt)
                    if prop_q:
                        p_arr = np.array(prop_pos, dtype=np.int64)
                        sub_t = rem_g[p_arr]
                        q_arr = np.array(prop_q, dtype=np.int64)
                        pt = evaluator_cl.eval_subset(sub_t, kn_from_q(q_arr, mean9, step_f16), batch_size=8).astype(np.float64)
                        mt = np.mean((pt - gt_pose[sub_t]) ** 2, axis=1)
                        b = mt < mse_cur[sub_t]
                        if b.any():
                            w_t = sub_t[b]
                            w_p = p_arr[b]
                            q_cur[w_t] = q_arr[b]
                            p_cur[w_t] = pt[b]
                            mse_cur[w_t] = mt[b]
                            p_ref[w_p] = pt[b]

            # Greedy 1D +-1 search over each active knob k for up to 12 frames still > 1.5e-7
            still_hi = np.where(mse_cur > 1.5e-7)[0]
            if len(still_hi) > 12:
                still_hi = still_hi[np.argsort(mse_cur[still_hi] - cont_mse[still_hi])[::-1][:12]]
            if len(still_hi) > 0:
                for k in range(9):
                    c_frames = [int(t) for t in still_hi if k < 6 or q_cur[t, k] != 0]
                    if not c_frames:
                        continue
                    idx_list, q_list = [], []
                    for t in c_frames:
                        for sgn in (-1, 1):
                            qt = q_cur[t].copy()
                            qt[k] += sgn
                            idx_list.append(t)
                            q_list.append(qt)
                    idx_arr = np.array(idx_list, dtype=np.int64)
                    q_arr = np.array(q_list, dtype=np.int64)
                    pt = evaluator_cl.eval_subset(idx_arr, kn_from_q(q_arr, mean9, step_f16), batch_size=8).astype(np.float64)
                    mt = np.mean((pt - gt_pose[idx_arr]) ** 2, axis=1)
                    for i, t in enumerate(c_frames):
                        m_neg, m_pos = float(mt[2 * i]), float(mt[2 * i + 1])
                        best_pos = 2 * i if m_neg < m_pos else 2 * i + 1
                        if float(mt[best_pos]) < mse_cur[t]:
                            q_cur[t] = q_arr[best_pos]
                            p_cur[t] = pt[best_pos]
                            mse_cur[t] = float(mt[best_pos])
            print(f"  [{tag}] Phase B2 done ({time.time()-t0:.1f}s): MSE={mse_cur.mean():.4e}, >1.5e-7={int((mse_cur>1.5e-7).sum())}", flush=True)

        # Phase C: Verified Nonlinear RDO Rate-Saving Snaps
        ar9 = fit_best_ar(kn_from_q(q_cur, mean9, step_f16), mean6, step_f16)
        r_nl = p_cur - gt_pose
        c1_acc = 0
        for k in (8, 7, 6):
            cand_t = np.where((q_cur[:, k] != 0) & (np.abs(q_cur[:, k]) <= 3))[0]
            if len(cand_t) == 0:
                continue
            q_prop = []
            for t in cand_t:
                qt = q_cur[t].copy()
                r_after_z = r_nl[t] - J[t][:, k] * (float(q_cur[t, k]) * float(step_f16[k]))
                dq0 = int(np.clip(np.round(-(J0[t] @ r_after_z) / J0_sq_damped[t] / float(step_f16[0])), -20, 20))
                qt[k] = 0
                qt[0] += dq0
                q_prop.append(qt)
            q_arr = np.array(q_prop, dtype=np.int64)
            pt = evaluator_cl.eval_subset(cand_t, kn_from_q(q_arr, mean9, step_f16), batch_size=8).astype(np.float64)
            mt = np.mean((pt - gt_pose[cand_t]) ** 2, axis=1)
            for pos, t in enumerate(cand_t):
                if float(mt[pos] - mse_cur[t]) < 2.0e-8 * est_bits(int(q_cur[t, k])):
                    q_cur[t] = q_arr[pos]
                    p_cur[t] = pt[pos]
                    mse_cur[t] = float(mt[pos])
                    r_nl[t] = p_cur[t] - gt_pose[t]
                    c1_acc += 1

        c2_acc = 0
        for k in (4, 2, 3, 5, 1):
            a1, a2 = int(ar9[k, 0]), int(ar9[k, 1])
            sk = float(step_f16[k])
            for parity in (0, 1):
                cand_t, cand_q = [], []
                for t in range(parity, N, 2):
                    q_m1 = int(q_cur[t - 1, k]) if t >= 1 else 0
                    q_m2 = int(q_cur[t - 2, k]) if t >= 2 else 0
                    pred_t = (a1 * q_m1 + a2 * q_m2) >> 3
                    q0_v = int(q_cur[t, k])
                    if abs(q0_v - pred_t) != 1:
                        continue
                    b_old = est_bits(q0_v - pred_t)
                    b_new = est_bits(0)
                    if t + 1 < N:
                        b_old += est_bits(int(q_cur[t + 1, k]) - ((a1 * q0_v + a2 * q_m1) >> 3))
                        b_new += est_bits(int(q_cur[t + 1, k]) - ((a1 * pred_t + a2 * q_m1) >> 3))
                    if t + 2 < N and a2 != 0:
                        q_p1 = int(q_cur[t + 1, k])
                        b_old += est_bits(int(q_cur[t + 2, k]) - ((a1 * q_p1 + a2 * q0_v) >> 3))
                        b_new += est_bits(int(q_cur[t + 2, k]) - ((a1 * q_p1 + a2 * pred_t) >> 3))
                    if b_new >= b_old:
                        continue
                    r_shift = r_nl[t] + J[t][:, k] * (float(pred_t - q0_v) * sk)
                    dq0 = int(np.clip(np.round(-(J0[t] @ r_shift) / J0_sq_damped[t] / float(step_f16[0])), -20, 20))
                    r_after = r_shift + J0[t] * (float(dq0) * float(step_f16[0]))
                    if float(np.mean(r_after ** 2)) - float(mse_cur[t]) < 1.2e-7:
                        qt = q_cur[t].copy()
                        qt[k] = pred_t
                        qt[0] += dq0
                        cand_t.append(t)
                        cand_q.append(qt)
                if cand_t:
                    idx_arr = np.array(cand_t, dtype=np.int64)
                    q_arr = np.array(cand_q, dtype=np.int64)
                    pt = evaluator_cl.eval_subset(idx_arr, kn_from_q(q_arr, mean9, step_f16), batch_size=8).astype(np.float64)
                    mt = np.mean((pt - gt_pose[idx_arr]) ** 2, axis=1)
                    for pos, t in enumerate(cand_t):
                        if float(mt[pos] - mse_cur[t]) < 5.5e-8:
                            q_cur[t] = q_arr[pos]
                            p_cur[t] = pt[pos]
                            mse_cur[t] = float(mt[pos])
                            r_nl[t] = p_cur[t] - gt_pose[t]
                            c2_acc += 1

        kn_pol = kn_from_q(q_cur, mean9, step_f16)
        ar9 = fit_best_ar(kn_pol, mean6, step_f16)
        blob_pol = encode_carrier_v2(kn_pol, mean6, step_f16, ar9, q=q_cur)
        mse_pol = float(mse_cur.mean())
        med_pol = float(np.median(mse_cur))
        nz_pol = int((q_cur[:, 6:9] != 0).sum())
        sc_pol = float(np.sqrt(10.0 * mse_pol) + 25.0 * len(blob_pol) / 37545489.0)
        print(
            f"  POLISH {tag:10s} ({time.time()-t0:5.1f}s, C1={c1_acc}, C2={c2_acc}): "
            f"{nb0}B -> {len(blob_pol)}B | CL_MSE {mse0:.3e} -> {mse_pol:.3e} (med={med_pol:.3e}, >1.5e-7={int((mse_cur>1.5e-7).sum())}) | "
            f"nz678 {nz0} -> {nz_pol} | contrib_cl {sc0:.6f} -> {sc_pol:.6f}",
            flush=True,
        )
        polished.append((sc_pol, tag, step_f16, ar9, q_cur, mean6, blob_pol, mse_pol, mse_cur))

    polished.sort(key=lambda z: z[0])
    win = polished[0]
    (WORK / "omega_carrier_p3c_predith.bin").write_bytes(win[6])
    with open(WORK / "phase6_quant_winner.pkl", "wb") as f:
        pickle.dump(win[:8], f)
    top10 = np.argsort(win[8])[::-1][:10]
    print(f"Saved winner ({win[1]}, {len(win[6])} B, CL_MSE={win[7]:.4e}) | Top-10 worst: {[(int(f), round(float(win[8][f]), 10)) for f in top10]}", flush=True)


def stage_dith_polish(seen_mm, tok_p3c, gt_pose, net):
    t0 = time.time()
    carrier_v2_selftest()
    with open(WORK / "phase6_quant_winner.pkl", "rb") as f:
        sc_prev, tag, step_f16, ar9, q_cur, mean6, blob_prev, mse_prev = pickle.load(f)
    J = np.load(WORK / "pose_J_p3c_l0_600.npy").astype(np.float64)
    J0 = J[:, :, 0]
    J0_sq_damped = np.sum(J0 ** 2, axis=1) + 1e-4

    mean9 = np.zeros(9, dtype=np.float32)
    mean9[:6] = mean6
    posenet_cl = make_posenet_cl(net)
    all_idx = np.arange(600, dtype=np.int64)

    def _eval_dith(idx, kn):
        return eval_dith(seen_mm, tok_p3c, net, posenet_cl, idx, kn, batch_size=8, use_cl=True)

    print(f"=== Stage dith_polish ({tag}, prev={len(blob_prev)}B, CL_no_dith={mse_prev:.4e}): Evaluating 600f fast_dither ===", flush=True)
    p_cur = _eval_dith(all_idx, kn_from_q(q_cur, mean9, step_f16)).astype(np.float64)
    mse_cur = np.mean((p_cur - gt_pose) ** 2, axis=1)
    mse_init_dith = float(mse_cur.mean())
    print(
        f"  PRE-DITH-POLISH ({time.time()-t0:.1f}s): dith_CL_MSE={mse_init_dith:.8e}, "
        f"med={np.median(mse_cur):.3e}, >1.5e-7={int((mse_cur>1.5e-7).sum())}",
        flush=True,
    )

    # 2 passes guarded k[0] Newton on fast_dither(slave)
    for k_it in range(1, 3):
        if time.time() - t0 > 400.0:
            print("  Elapsed > 400s, stopping k[0] polish early.", flush=True)
            break
        w = guarded_k0_newton(
            None, gt_pose, mean9, J0, J0_sq_damped, q_cur, p_cur, mse_cur, step_f16,
            np.where(mse_cur > 2.5e-8)[0], max_step=15, do_half_fallback=(time.time() - t0 < 380.0), eval_fn=_eval_dith
        )
        # Also +/-1 fallback for frames > 1e-7 not yet improved
        hi = np.where((mse_cur > 1.0e-7) & (~np.isin(all_idx, w)))[0]
        if len(hi) > 0 and time.time() - t0 < 410.0:
            idx_list, q_list = [], []
            for t in hi:
                for sgn in (-1, 1):
                    qt = q_cur[t].copy()
                    qt[0] += sgn
                    idx_list.append(int(t))
                    q_list.append(qt)
            idx_arr = np.array(idx_list, dtype=np.int64)
            q_arr = np.array(q_list, dtype=np.int64)
            pt = _eval_dith(idx_arr, kn_from_q(q_arr, mean9, step_f16)).astype(np.float64)
            mt = np.mean((pt - gt_pose[idx_arr]) ** 2, axis=1)
            for i, t in enumerate(hi):
                best_pos = 2 * i if mt[2 * i] < mt[2 * i + 1] else 2 * i + 1
                if float(mt[best_pos]) < mse_cur[t]:
                    q_cur[t] = q_arr[best_pos]
                    p_cur[t] = pt[best_pos]
                    mse_cur[t] = float(mt[best_pos])
        print(f"  Dith k[0] pass {k_it}/2 ({time.time()-t0:.1f}s): MSE={mse_cur.mean():.4e}, med={np.median(mse_cur):.3e}, >1.5e-7={int((mse_cur>1.5e-7).sum())}", flush=True)

    # 2 passes TR +-1 k[1..5] + active tail + k[0] Newton on fast_dither
    improved_tr = []
    for p_it in range(1, 3):
        if time.time() - t0 > 430.0:
            print("  Elapsed > 430s, stopping TR polish early.", flush=True)
            break
        sub = np.where(mse_cur > 5.5e-8)[0]
        if len(sub) == 0:
            break
        r_nl = p_cur - gt_pose
        prop_idx, prop_q = [], []
        for t in sub:
            keep = [0, 1, 2, 3, 4, 5] + [k for k in (6, 7, 8) if q_cur[t, k] != 0]
            Jk = J[t][:, keep]
            dx_k = -np.linalg.solve(Jk.T @ Jk + 5e-4 * np.eye(len(keep)), Jk.T @ r_nl[t])
            dq = np.zeros(len(keep), dtype=np.int64)
            dq[0] = int(np.clip(np.round(dx_k[0] / float(step_f16[0])), -15, 15))
            for j in range(1, len(keep)):
                kj = keep[j]
                dq[j] = int(np.clip(np.round(dx_k[j] / float(step_f16[kj])), -1, 1))
            if (dq != 0).any():
                qt = q_cur[t].copy()
                qt[keep] += dq
                prop_idx.append(int(t))
                prop_q.append(qt)
        if not prop_idx:
            break
        idx_arr = np.array(prop_idx, dtype=np.int64)
        q_arr = np.array(prop_q, dtype=np.int64)
        pt = _eval_dith(idx_arr, kn_from_q(q_arr, mean9, step_f16)).astype(np.float64)
        mt = np.mean((pt - gt_pose[idx_arr]) ** 2, axis=1)
        b = mt < mse_cur[idx_arr]
        if b.any():
            w = idx_arr[b]
            q_cur[w] = q_arr[b]
            p_cur[w] = pt[b]
            mse_cur[w] = mt[b]
            improved_tr.append(w)
        print(f"  Dith TR pass {p_it}/2 ({time.time()-t0:.1f}s, prop={len(idx_arr)}, acc={int(b.sum())}): MSE={mse_cur.mean():.4e}, >1.5e-7={int((mse_cur>1.5e-7).sum())}", flush=True)

    # Final k[0] Newton on frames touched in TR
    if improved_tr and time.time() - t0 <= 430.0:
        w_all = np.unique(np.concatenate(improved_tr))
        w_cand = w_all[mse_cur[w_all] > 2.5e-8]
        guarded_k0_newton(
            None, gt_pose, mean9, J0, J0_sq_damped, q_cur, p_cur, mse_cur, step_f16,
            w_cand, max_step=15, do_half_fallback=(time.time() - t0 < 430.0), eval_fn=_eval_dith
        )

    kn_fin = kn_from_q(q_cur, mean9, step_f16)
    ar9_fin = fit_best_ar(kn_fin, mean6, step_f16)
    blob_fin = encode_carrier_v2(kn_fin, mean6, step_f16, ar9_fin, q=q_cur)
    kn_dec = decode_carrier_v2(blob_fin)
    assert encode_carrier_v2(kn_dec, mean6, step_f16, ar9_fin) == blob_fin

    (WORK / "omega_carrier_p3c.bin").write_bytes(blob_fin)
    atomic_save_npy(WORK / "omega_carrier_p3c_knobs.npy", kn_dec.astype(np.float32))
    mse_fin = float(mse_cur.mean())
    nz_fin = int((q_cur[:, 6:9] != 0).sum())
    sc_fin = float(np.sqrt(10.0 * mse_fin) + 25.0 * len(blob_fin) / 37545489.0)
    print(
        f"\nSTAGE DITH_POLISH DONE in {time.time()-t0:.1f}s:\n"
        f"  bytes: {len(blob_prev)} B -> {len(blob_fin)} B | nz678={nz_fin}/1800\n"
        f"  dith_CL_MSE: {mse_init_dith:.8e} -> {mse_fin:.8e} (med={np.median(mse_cur):.3e})\n"
        f"  contrib_cl={sc_fin:.6f}",
        flush=True,
    )


def stage_verify(seen_mm, tok_p3c, gt_pose, net):
    t0 = time.time()
    carrier_v2_selftest()
    blob = (WORK / "omega_carrier_p3c.bin").read_bytes()
    kn_dec = decode_carrier_v2(blob)
    mean6 = np.frombuffer(blob[6:30], dtype="<f4")
    step_f16 = np.frombuffer(blob[30:48], dtype="<f2")
    ar9 = np.frombuffer(blob[48:66], dtype=np.int8).reshape(9, 2)
    assert encode_carrier_v2(kn_dec, mean6, step_f16, ar9) == blob

    all_idx = np.arange(600, dtype=np.int64)
    p_exact = eval_dith(seen_mm, tok_p3c, net, net.posenet, all_idx, kn_dec, batch_size=16, use_cl=False).astype(np.float64)
    mse_arr = np.mean((p_exact - gt_pose) ** 2, axis=1)
    best_mse = float(mse_arr.mean())
    pose_sqrt = float(np.sqrt(10.0 * best_mse))
    top10 = np.argsort(mse_arr)[::-1][:10]

    gt_seg = np.load(WORK / "gt_seg.npy")
    pred_dith = np.load(WORK / "pred_p3c_dith_600.npy")
    wrong_600 = int((pred_dith != gt_seg).sum())
    seg_err_600 = wrong_600 / float(gt_seg.size)

    tcm_path = WORK / "tok_p3c_600_bnn1.tcm"
    tcm_b = tcm_path.stat().st_size
    ren_b = (WORK / "active_renderer.bin").stat().st_size
    car_b = len(blob)
    zip_ovh = 109
    tot_bytes = tcm_b + ren_b + car_b + zip_ovh
    tot_score = 100.0 * seg_err_600 + pose_sqrt + 25.0 * tot_bytes / 37545489.0

    print("\n================ EXACT 600-FRAME REAL-0.raw PROJECTED SCORE ================", flush=True)
    print(f"  Token stream ({tcm_path.name}): {tcm_b:,} B (25*rate={25*tcm_b/37545489:.6f})", flush=True)
    print(f"  Renderer (active_renderer.bin): {ren_b:,} B (25*rate={25*ren_b/37545489:.6f})", flush=True)
    print(f"  Carrier (omega_carrier_p3c.bin):{car_b:,} B (25*rate={25*car_b/37545489:.6f})", flush=True)
    print(f"  Container + ZIP overhead:       {zip_ovh:,} B (25*rate={25*zip_ovh/37545489:.6f})", flush=True)
    print(f"  TOTAL archive.zip estimate:     {tot_bytes:,} B (rate={tot_bytes/37545489:.8f}, 25*rate={25*tot_bytes/37545489:.6f})", flush=True)
    print(f"  SegNet_600 ({wrong_600:,} px):       {seg_err_600:.8f} (100*seg={100*seg_err_600:.6f})", flush=True)
    print(f"  PoseNet_600 (exact NCHW+dith):  {best_mse:.8e} (med={np.median(mse_arr):.3e}, sqrt={pose_sqrt:.6f})", flush=True)
    print(f"  Top-10 worst frames:            {[(int(f), round(float(mse_arr[f]), 10)) for f in top10]}", flush=True)
    print(f"  TOTAL EXACT PROJECTED SCORE:    {tot_score:.6f} (vs #1 PR158 = 0.088296, target < 0.088)", flush=True)
    print(f"  Verified in {time.time()-t0:.1f}s", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["refit", "refit_jac", "quant_screen", "quant_polish", "dith_polish", "verify"])
    args = ap.parse_args()
    torch.set_num_threads(2)
    seen_mm, tok_p3c, gt_pose, net = load_shared()
    if args.stage == "refit":
        stage_refit(seen_mm, tok_p3c, gt_pose, net)
    elif args.stage == "refit_jac":
        stage_refit_jac(seen_mm, tok_p3c, gt_pose, net)
    elif args.stage == "quant_screen":
        stage_quant_screen(seen_mm, tok_p3c, gt_pose, net)
    elif args.stage == "quant_polish":
        stage_quant_polish(seen_mm, tok_p3c, gt_pose, net)
    elif args.stage == "dith_polish":
        stage_dith_polish(seen_mm, tok_p3c, gt_pose, net)
    elif args.stage == "verify":
        stage_verify(seen_mm, tok_p3c, gt_pose, net)


if __name__ == "__main__":
    main()
