#!/usr/bin/env python3
import argparse
import copy
import sys
import time
from pathlib import Path
import numpy as np
import torch

REPO = Path(__file__).resolve().parent.parent
WORK = REPO / "work"
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(WORK))
sys.path.insert(0, str(REPO / "work/ref_pr158"))

import dz_motion
from modules import DistortionNet, posenet_sd_path, segnet_sd_path
from omega_carrier_v2 import decode_carrier_v2, encode_carrier_v2, selftest as carrier_v2_selftest
from phase2_fit_carrier import FastPoseEval
from phase2_fix_outliers import compute_ag_jac
from phase5a_compress_carrier import FastPoseEvalCL, est_bits, fit_best_ar
from phase5a_fit_sparse_carrier import CachedChunkPoseEval, atomic_save_npy

AG_PROPS = [(1e-2, 1.0), (1e-3, 1.0), (1e-2, 0.3), (1e-1, 1.0)]
TAIL_SINGLETONS = ([6], [7], [8])
TAIL_PAIRS = ([6, 7], [6, 8], [7, 8])


def _nnz_counts(x: np.ndarray) -> tuple[int, int, int, int, int]:
    nnz = (x[:, 6:9] != 0.0).sum(axis=1)
    c6 = int((nnz == 0).sum())
    c7 = int((nnz == 1).sum())
    c8 = int((nnz == 2).sum())
    c9 = int((nnz == 3).sum())
    return c6, c7, c8, c9, int(nnz.sum())


def run_stage_l0(posenet, posenet_cl, sem_mm, tok_rdo, gt_pose, u_grid, v_grid, rho_grid, start: int, end: int):
    t0 = time.time()
    x_base = np.load(WORK / "knobs_rdo_sparse_600.npy").astype(np.float64)
    p_base = np.load(WORK / "pose_p_rdo_600.npy").astype(np.float64)
    J_base = np.load(WORK / "pose_J_rdo_600.npy").astype(np.float64)

    x_p = WORK / "knobs_rdo_l0_600.npy"
    p_p = WORK / "pose_p_rdo_l0_600.npy"
    x_out = np.load(x_p).astype(np.float64) if x_p.exists() else x_base.copy()
    p_out = np.load(p_p).astype(np.float64) if p_p.exists() else p_base.copy()

    cev = CachedChunkPoseEval(posenet_cl, sem_mm, tok_rdo, start, end)
    gt_c = gt_pose[start:end]
    x_c = x_out[start:end].copy()
    p_c = p_out[start:end].copy()
    mse_c = np.mean((p_c - gt_c) ** 2, axis=1)
    nnz_c = (x_c[:, 6:9] != 0.0).sum(axis=1)

    c6, c7, c8, c9, nz_c = _nnz_counts(x_c)
    print(
        f"Stage L0 [{start}:{end}] Start ({time.time()-t0:.1f}s): 6k={c6}, 7k={c7}, 8k={c8}, 9k={c9}, "
        f"nz678={nz_c}/{3*(end-start)}, chunk_MSE={mse_c.mean():.4e}, >8e-8={int((mse_c>8e-8).sum())}",
        flush=True,
    )

    def try_subset_batch(loc_list: np.ndarray, keep_lists: list[list[int]], x_init_sub: np.ndarray, n_frozen: int = 6, n_ag: int = 2):
        M = len(loc_list)
        if M == 0:
            return np.empty((0, 9), dtype=np.float64), np.empty((0, 6), dtype=np.float64), np.empty((0,), dtype=np.float64)
        xc = x_init_sub.copy().astype(np.float64)
        gt_sub = gt_c[loc_list]
        pc = cev.eval_local(loc_list, xc, batch_size=8).astype(np.float64)
        mc = np.mean((pc - gt_sub) ** 2, axis=1)

        # Frozen-J iterations using J_base[t][:, keep]
        for _it in range(n_frozen):
            rem_i = np.where(mc > 2e-8)[0]
            if len(rem_i) == 0:
                break
            dx_full = np.zeros((len(rem_i), 9), dtype=np.float64)
            for pos, j in enumerate(rem_i):
                li = int(loc_list[j])
                keep = keep_lists[j]
                Jk = J_base[start + li][:, keep]
                rk = pc[j] - gt_sub[j]
                dxk = -np.linalg.solve(Jk.T @ Jk + 5e-4 * np.eye(len(keep)), Jk.T @ rk)
                md = float(np.abs(dxk).max())
                if md > 0.05:
                    dxk *= 0.05 / md
                dx_full[pos, keep] = dxk

            for alpha in (1.0, 0.3):
                sl = np.where(mc[rem_i] > 2e-8)[0] if alpha == 0.3 else np.arange(len(rem_i))
                if len(sl) == 0:
                    break
                idx_rel = rem_i[sl]
                xt = xc[idx_rel] + alpha * dx_full[sl]
                pt = cev.eval_local(loc_list[idx_rel], xt, batch_size=8).astype(np.float64)
                mt = np.mean((pt - gt_sub[idx_rel]) ** 2, axis=1)
                b = mt < mc[idx_rel]
                if b.any():
                    w = idx_rel[b]
                    xc[w] = xt[b]
                    pc[w] = pt[b]
                    mc[w] = mt[b]

        # Exact autograd GN polish on promising frames (8e-8 < mse <= 5e-5, capped at 90 frames sorted ascending)
        prom = np.where((mc > 8e-8) & (mc <= 5e-5))[0]
        if len(prom) > 90:
            prom = prom[np.argsort(mc[prom])[:90]]
        for _ag_it in range(n_ag):
            act = prom[mc[prom] > 8e-8]
            if len(act) == 0:
                break
            glob_sub = (start + loc_list[act]).astype(np.int64)
            _p_ag, J_ag = compute_ag_jac(posenet, sem_mm, tok_rdo, glob_sub, xc[act], u_grid, v_grid, rho_grid, batch_size=8)
            p_ref = pc[act].copy()
            for lam, alpha in AG_PROPS:
                sl = np.where(mc[act] > 8e-8)[0]
                if len(sl) == 0:
                    break
                idx_rel = act[sl]
                dx_full = np.zeros((len(sl), 9), dtype=np.float64)
                for pos, loc_ag in enumerate(sl):
                    j = int(idx_rel[pos])
                    keep = keep_lists[j]
                    Jk = J_ag[loc_ag][:, keep].astype(np.float64)
                    rk = p_ref[loc_ag] - gt_sub[j]
                    dxk = -np.linalg.solve(Jk.T @ Jk + lam * np.eye(len(keep)), Jk.T @ rk)
                    md = float(np.abs(dxk).max())
                    if md > 0.06:
                        dxk *= 0.06 / md
                    dx_full[pos, keep] = dxk
                xt = xc[idx_rel] + alpha * dx_full
                pt = cev.eval_local(loc_list[idx_rel], xt, batch_size=8).astype(np.float64)
                mt = np.mean((pt - gt_sub[idx_rel]) ** 2, axis=1)
                b = mt < mc[idx_rel]
                if b.any():
                    w = idx_rel[b]
                    xc[w] = xt[b]
                    pc[w] = pt[b]
                    mc[w] = mt[b]
                    p_ref[sl[b]] = pt[b]

        return xc, pc, mc

    def commit_pass(tag: str, loc_list: np.ndarray, xc: np.ndarray, pc: np.ndarray, mc: np.ndarray):
        acc = (mc <= 8e-8) | ((mse_c[loc_list] > 8e-8) & (mc <= mse_c[loc_list] * 1.15 + 3e-8))
        n_acc = int(acc.sum())
        if n_acc > 0:
            w = loc_list[acc]
            x_c[w] = xc[acc]
            p_c[w] = pc[acc]
            mse_c[w] = mc[acc]
            nnz_c[w] = (x_c[w, 6:9] != 0.0).sum(axis=1)
        c6, c7, c8, c9, nz_c = _nnz_counts(x_c)
        print(
            f"  [{tag}] ({time.time()-t0:.1f}s) accepted {n_acc}/{len(loc_list)} | "
            f"6k={c6}, 7k={c7}, 8k={c8}, 9k={c9}, nz678={nz_c}/{3*(end-start)}, chunk_MSE={mse_c.mean():.4e}",
            flush=True,
        )

    # Pass 1: 6-knob S = []
    loc1 = np.where(nnz_c >= 1)[0]
    if len(loc1) > 0:
        x_init1 = np.zeros((len(loc1), 9), dtype=np.float64)
        keeps1 = []
        keep05 = [0, 1, 2, 3, 4, 5]
        drop68 = [6, 7, 8]
        for pos, li in enumerate(loc1):
            t = start + int(li)
            Jt = J_base[t]
            r0 = p_c[li] - gt_c[li]
            r_drop = r0 - Jt[:, drop68] @ x_c[li, drop68]
            Jk = Jt[:, keep05]
            dxk = -np.linalg.solve(Jk.T @ Jk + 1e-4 * np.eye(6), Jk.T @ r_drop)
            x_init1[pos, keep05] = x_c[li, keep05] + np.clip(dxk, -0.18, 0.18)
            keeps1.append(keep05)
        xc1, pc1, mc1 = try_subset_batch(loc1, keeps1, x_init1, n_frozen=6, n_ag=2)
        commit_pass("Pass 1 (6k)", loc1, xc1, pc1, mc1)

    # Pass 2: 7-knob |S| = 1
    loc2 = np.where(nnz_c >= 2)[0]
    if len(loc2) > 0:
        x_init2 = np.zeros((len(loc2), 9), dtype=np.float64)
        keeps2 = []
        for pos, li in enumerate(loc2):
            t = start + int(li)
            Jt = J_base[t]
            r0 = p_c[li] - gt_c[li]
            best_m = 1e30
            best_keep = [0, 1, 2, 3, 4, 5, 6]
            best_x = x_c[li].copy()
            for S in TAIL_SINGLETONS:
                keep = [0, 1, 2, 3, 4, 5] + S
                drop = [k for k in (6, 7, 8) if k not in S]
                r_drop = r0 - Jt[:, drop] @ x_c[li, drop]
                Jk = Jt[:, keep]
                dxk = -np.linalg.solve(Jk.T @ Jk + 1e-4 * np.eye(7), Jk.T @ r_drop)
                dxk_c = np.clip(dxk, -0.18, 0.18)
                m_lin = float(np.mean((r_drop + Jk @ dxk_c) ** 2))
                if m_lin < best_m:
                    best_m = m_lin
                    best_keep = keep
                    xn = np.zeros(9, dtype=np.float64)
                    xn[keep] = x_c[li, keep] + dxk_c
                    best_x = xn
            x_init2[pos] = best_x
            keeps2.append(best_keep)
        xc2, pc2, mc2 = try_subset_batch(loc2, keeps2, x_init2, n_frozen=5, n_ag=2)
        commit_pass("Pass 2 (7k)", loc2, xc2, pc2, mc2)

    # Pass 3: 8-knob |S| = 2
    loc3 = np.where(nnz_c == 3)[0]
    if len(loc3) > 0:
        x_init3 = np.zeros((len(loc3), 9), dtype=np.float64)
        keeps3 = []
        for pos, li in enumerate(loc3):
            t = start + int(li)
            Jt = J_base[t]
            r0 = p_c[li] - gt_c[li]
            best_m = 1e30
            best_keep = [0, 1, 2, 3, 4, 5, 6, 7]
            best_x = x_c[li].copy()
            for S in TAIL_PAIRS:
                keep = [0, 1, 2, 3, 4, 5] + S
                drop = [k for k in (6, 7, 8) if k not in S]
                r_drop = r0 - Jt[:, drop] @ x_c[li, drop]
                Jk = Jt[:, keep]
                dxk = -np.linalg.solve(Jk.T @ Jk + 1e-4 * np.eye(8), Jk.T @ r_drop)
                dxk_c = np.clip(dxk, -0.18, 0.18)
                m_lin = float(np.mean((r_drop + Jk @ dxk_c) ** 2))
                if m_lin < best_m:
                    best_m = m_lin
                    best_keep = keep
                    xn = np.zeros(9, dtype=np.float64)
                    xn[keep] = x_c[li, keep] + dxk_c
                    best_x = xn
            x_init3[pos] = best_x
            keeps3.append(best_keep)
        xc3, pc3, mc3 = try_subset_batch(loc3, keeps3, x_init3, n_frozen=5, n_ag=1)
        commit_pass("Pass 3 (8k)", loc3, xc3, pc3, mc3)

    x_out[start:end] = x_c
    p_out[start:end] = p_c
    atomic_save_npy(x_p, x_out.astype(np.float32))
    atomic_save_npy(p_p, p_out.astype(np.float32))

    mse_full = np.mean((p_out - gt_pose) ** 2, axis=1)
    f6, f7, f8, f9, f_nz = _nnz_counts(x_out)
    print(
        f"\nSTAGE L0 [{start}:{end}] DONE in {time.time()-t0:.1f}s: "
        f"FULL 600f 6k={f6}, 7k={f7}, 8k={f8}, 9k={f9}, nz678={f_nz}/1800, "
        f"600f MSE={mse_full.mean():.8e} (sqrt={np.sqrt(10*mse_full.mean()):.6f}), >1e-7={int((mse_full>1e-7).sum())}",
        flush=True,
    )


def run_stage_jac(posenet, sem_mm, tok_rdo, gt_pose, u_grid, v_grid, rho_grid, start: int, end: int):
    t0 = time.time()
    x_base = np.load(WORK / "knobs_rdo_sparse_600.npy").astype(np.float64)
    x_l0 = np.load(WORK / "knobs_rdo_l0_600.npy").astype(np.float32)

    p_l0_path = WORK / "pose_p_rdo_l0_600.npy"
    J_l0_path = WORK / "pose_J_rdo_l0_600.npy"
    p_all = np.load(p_l0_path) if p_l0_path.exists() else np.load(WORK / "pose_p_rdo_600.npy").copy()
    J_all = np.load(J_l0_path) if J_l0_path.exists() else np.load(WORK / "pose_J_rdo_600.npy").copy()

    changed = np.array([t for t in range(start, end) if np.max(np.abs(x_l0[t].astype(np.float64) - x_base[t])) > 1e-7], dtype=np.int64)
    print(f"Stage JAC [{start}:{end}] updating {len(changed)}/{end-start} changed frames...", flush=True)

    for s in range(0, len(changed), 80):
        e = min(s + 80, len(changed))
        idx = changed[s:e]
        ps, Js = compute_ag_jac(posenet, sem_mm, tok_rdo, idx, x_l0[idx], u_grid, v_grid, rho_grid, batch_size=8)
        p_all[idx] = ps
        J_all[idx] = Js
        print(f"  [Stage JAC [{start}:{end}]] {e}/{len(changed)} ({time.time()-t0:.1f}s)", flush=True)

    atomic_save_npy(p_l0_path, p_all.astype(np.float32))
    atomic_save_npy(J_l0_path, J_all.astype(np.float32))

    if end == 600:
        mse = np.mean((p_all.astype(np.float64) - gt_pose) ** 2, axis=1)
        f6, f7, f8, f9, f_nz = _nnz_counts(x_l0)
        print(
            f"\nFINAL STAGE JAC 600f Continuous PoseNet MSE: {mse.mean():.8e} (sqrt(10*mse)={np.sqrt(10*mse.mean()):.6f}), "
            f"median={np.median(mse):.4e}, max={mse.max():.4e}, >1e-7={int((mse>1e-7).sum())}, "
            f"nz678={f_nz}/1800 (6k={f6}, 7k={f7}, 8k={f8}, 9k={f9})",
            flush=True,
        )


def babai_rdo_quantize(
    x_l0: np.ndarray,
    J: np.ndarray,
    r0: np.ndarray,
    mean9: np.ndarray,
    step9: np.ndarray,
    ar9: np.ndarray,
    rdo_lam: float = 0.0,
):
    N, K = x_l0.shape
    step_f16 = np.asarray(step9, dtype="<f2").astype(np.float32)
    q = np.zeros((N, K), dtype=np.int64)
    I6 = 1e-4 * np.eye(6, dtype=np.float64)

    for t in range(N):
        Jt = J[t]
        xt = x_l0[t].copy()
        rt = r0[t].copy()

        # Quantize active sparse knobs in (8, 7, 6) first, compensating in 0..5
        J05 = Jt[:, :6]
        C05 = np.linalg.solve(J05.T @ J05 + I6, J05.T)
        for k in (8, 7, 6):
            sk = float(step_f16[k])
            if xt[k] == 0.0 or sk <= 0.0:
                q[t, k] = 0
                continue
            qk_r = int(np.round(xt[k] / sk))
            best_v = qk_r
            if rdo_lam > 0.0:
                best_cost = 1e30
                cands = {qk_r, 0, qk_r - 1, qk_r + 1}
                for v in cands:
                    dk = v * sk - xt[k]
                    r_new = rt + Jt[:, k] * dk
                    dx_comp = C05 @ r_new
                    if v != qk_r and float(np.abs(dx_comp).max()) > 0.08:
                        continue
                    dx_comp = np.clip(dx_comp, -0.08, 0.08)
                    r_proj = r_new - J05 @ dx_comp
                    mse_p = float(np.mean(r_proj ** 2))
                    cost = mse_p + rdo_lam * est_bits(v)
                    if cost < best_cost:
                        best_cost = cost
                        best_v = v
            q[t, k] = best_v
            xk_n = best_v * sk
            dk = xk_n - xt[k]
            xt[k] = xk_n
            rt = rt + Jt[:, k] * dk
            dx05 = np.clip(-C05 @ rt, -0.06, 0.06)
            xt[:6] += dx05
            rt = rt + J05 @ dx05

        # Sequentially quantize primary 6 knobs [4, 2, 3, 1, 5, 0]
        rem = [4, 2, 3, 1, 5, 0]
        for idx_r in range(6):
            k = rem[idx_r]
            rest = rem[idx_r + 1 :]
            sk = float(step_f16[k])
            if sk <= 0.0:
                q[t, k] = 0
                continue
            q1 = int(q[t - 1, k]) if t >= 1 else 0
            q2 = int(q[t - 2, k]) if t >= 2 else 0
            pred = (int(ar9[k, 0]) * q1 + int(ar9[k, 1]) * q2) >> 3
            qk_r = int(np.round((xt[k] - float(mean9[k])) / sk))
            best_v = qk_r

            if rdo_lam > 0.0 and len(rest) > 0:
                Jr = Jt[:, rest]
                Cr = np.linalg.solve(Jr.T @ Jr + 1e-4 * np.eye(len(rest)), Jr.T)
                cands = {qk_r, qk_r - 1, qk_r + 1}
                dp = pred - qk_r
                if abs(dp) <= 3:
                    cands.add(pred)
                if abs(dp) >= 2:
                    cands.add(qk_r + (2 if dp > 0 else -2))
                best_cost = 1e30
                for v in cands:
                    xk_try = float(mean9[k]) + v * sk
                    r_new = rt + Jt[:, k] * (xk_try - xt[k])
                    dx_comp = Cr @ r_new
                    if v != qk_r and float(np.abs(dx_comp).max()) > 0.08:
                        continue
                    dx_comp = np.clip(dx_comp, -0.06, 0.06)
                    r_proj = r_new - Jr @ dx_comp
                    mse_p = float(np.mean(r_proj ** 2))
                    cost = mse_p + rdo_lam * est_bits(v - pred)
                    if cost < best_cost:
                        best_cost = cost
                        best_v = v
            elif rdo_lam > 0.0 and len(rest) == 0:
                best_cost = 1e30
                for v in (qk_r - 1, qk_r, qk_r + 1):
                    xk_try = float(mean9[k]) + v * sk
                    r_new = rt + Jt[:, k] * (xk_try - xt[k])
                    mse_p = float(np.mean(r_new ** 2))
                    cost = mse_p + rdo_lam * est_bits(v - pred)
                    if cost < best_cost:
                        best_cost = cost
                        best_v = v

            q[t, k] = best_v
            xk_n = float(mean9[k]) + best_v * sk
            dk = xk_n - xt[k]
            xt[k] = xk_n
            rt = rt + Jt[:, k] * dk
            if len(rest) > 0:
                Jr = Jt[:, rest]
                dx_r = np.clip(-np.linalg.solve(Jr.T @ Jr + 1e-4 * np.eye(len(rest)), Jr.T @ rt), -0.06, 0.06)
                xt[rest] += dx_r
                rt = rt + Jr @ dx_r

    dx_tot = (mean9[None, :] + q * step_f16[None, :]) - x_l0
    quad_mse = float(np.mean(np.sum((r0 + np.einsum("tij,tj->ti", J, dx_tot)) ** 2, axis=1) / 6.0))
    return q, quad_mse


def run_stage_compress():
    t0 = time.time()
    carrier_v2_selftest()
    torch.set_num_threads(2)

    gt_seg = np.load(WORK / "gt_seg.npy")
    tok_rdo = np.load(WORK / "tok_rdo_600.npy")
    pred_rdo = np.load(WORK / "pred_rdo_600.npy")
    gt_pose = np.load(WORK / "gt_pose.npy").astype(np.float64)
    sem_mm = np.memmap(WORK / "sem_rdo_600.f16", mode="r", dtype=np.float16, shape=(600, 3, 384, 512))

    x_l0 = np.load(WORK / "knobs_rdo_l0_600.npy").astype(np.float64)
    p_l0 = np.load(WORK / "pose_p_rdo_l0_600.npy").astype(np.float64)
    J = np.load(WORK / "pose_J_rdo_l0_600.npy").astype(np.float64)
    r0 = p_l0 - gt_pose

    net = DistortionNet().eval()
    net.load_state_dicts(posenet_sd_path, segnet_sd_path, torch.device("cpu"))
    evaluator = FastPoseEval(net, sem_mm, tok_rdo)
    evaluator_cl = FastPoseEvalCL(net, sem_mm, tok_rdo)
    all_idx = np.arange(600, dtype=np.int64)

    mean6 = x_l0[:, :6].mean(axis=0).astype(np.float32)
    mean9 = np.zeros(9, dtype=np.float64)
    mean9[:6] = mean6.astype(np.float64)
    ref_step = np.array([5e-5, 5e-4, 1.5e-3, 1.2e-3, 2.5e-3, 1.2e-3, 3e-3, 3e-3, 3e-3], dtype=np.float32)
    ar9 = fit_best_ar(x_l0, mean6, ref_step)
    print("Fitted AR9 (/8):", ar9.tolist(), flush=True)

    # Targeted Babai-RDO Sweep (~36 configs)
    prof = np.array([0.0, 4.5e-4, 1.4e-3, 1.2e-3, 2.4e-3, 1.1e-3, 3.5e-3, 3.5e-3, 3.5e-3], dtype=np.float64)
    cands = []
    for s0 in (3e-5, 5e-5, 8e-5):
        for mult in (0.7, 1.0, 1.4, 2.0):
            st_raw = np.array([s0] + (prof[1:] * mult).tolist(), dtype=np.float64)
            step9 = np.asarray(st_raw, dtype="<f2").astype(np.float32)
            for rdo_lam in (0.0, 1.5e-8, 5e-8):
                q, qmse = babai_rdo_quantize(x_l0, J, r0, mean9, step9, ar9, rdo_lam=rdo_lam)
                blob = encode_carrier_v2(x_l0.astype(np.float32), mean6, step9, ar9, q=q)
                est_sc = np.sqrt(10.0 * max(qmse, 1e-12)) + 25.0 * len(blob) / 37545489.0
                nz678 = int((q[:, 6:9] != 0).sum())
                cands.append((est_sc, f"s0_{s0:.0e}_m{mult:.1f}", rdo_lam, len(blob), qmse, nz678, step9.copy(), q.copy(), blob))

    cands.sort(key=lambda z: z[0])
    print(f"\n=== Top 10 Quadratic Babai-RDO OC2 Candidates ({time.time()-t0:.1f}s) ===", flush=True)
    for est_sc, tag, rlam, nb, qmse, nz678, _, _, _ in cands[:10]:
        print(f"  {tag:14s} rlam={rlam:6.1e}: bytes={nb:4d}, quad_mse={qmse:.3e} (sqrt={np.sqrt(10*qmse):.6f}), nz678={nz678:4d}, est_contrib={est_sc:.6f}", flush=True)

    picked = []
    seen_b = []
    for row in cands:
        nb = row[3]
        if any(abs(nb - b) < 100 for b in seen_b):
            continue
        picked.append(row)
        seen_b.append(nb)
        if len(picked) == 4:
            break
    if len(picked) < 4:
        for row in cands:
            if row not in picked:
                picked.append(row)
                if len(picked) == 4:
                    break

    print("\n=== Screening Top 4 Diverse Candidates on Fast channels_last PoseNet ===", flush=True)
    screened = []
    for est_sc, tag, rlam, nb, qmse, nz678, step9, q, blob in picked:
        kn_dec = decode_carrier_v2(blob)
        p_cl = evaluator_cl.eval_subset(all_idx, kn_dec, batch_size=4).astype(np.float64)
        mse_cl = float(np.mean((p_cl - gt_pose) ** 2))
        sc_cl = np.sqrt(10.0 * mse_cl) + 25.0 * len(blob) / 37545489.0
        print(
            f"  CL {tag:14s} rlam={rlam:6.1e}: bytes={len(blob):4d}, CL_MSE={mse_cl:.8e} "
            f"(sqrt={np.sqrt(10*mse_cl):.6f}), nz678={nz678:4d}, contrib={sc_cl:.6f} ({time.time()-t0:.1f}s)",
            flush=True,
        )
        screened.append((sc_cl, tag, rlam, len(blob), mse_cl, nz678, step9, q, p_cl, blob))

    screened.sort(key=lambda z: z[0])
    top2 = screened[:2]

    print("\n=== Nonlinear Discrete Polish on Top 2 Screened Candidates ===", flush=True)
    polished = []
    for sc_cl, tag, rlam, nb0, mse0, nz0, step9, q_in, p_in, blob0 in top2:
        step_f16 = np.asarray(step9, dtype="<f2").astype(np.float32)
        q_cur = q_in.copy()
        p_cur = p_in.copy()
        mse_cur = np.mean((p_cur - gt_pose) ** 2, axis=1)

        def k0_newton_pass(cand_idx: np.ndarray):
            nonlocal q_cur, p_cur, mse_cur
            if len(cand_idx) == 0:
                return np.zeros(0, dtype=np.int64)
            r_nl = p_cur - gt_pose
            J0 = J[:, :, 0]
            num = -np.sum(J0[cand_idx] * r_nl[cand_idx], axis=1)
            den = np.sum(J0[cand_idx] ** 2, axis=1) + 1e-4
            dq0 = np.clip(np.round((num / den) / float(step_f16[0])).astype(np.int64), -20, 20)
            nz = dq0 != 0
            if not nz.any():
                return np.zeros(0, dtype=np.int64)
            sub = cand_idx[nz]
            q_try = q_cur[sub].copy()
            q_try[:, 0] += dq0[nz]
            kn_sub = mean9[None, :] + q_try * step_f16[None, :]
            pt = evaluator_cl.eval_subset(sub, kn_sub, batch_size=4).astype(np.float64)
            mt = np.mean((pt - gt_pose[sub]) ** 2, axis=1)
            b = mt < mse_cur[sub]
            if b.any():
                w = sub[b]
                q_cur[w] = q_try[b]
                p_cur[w] = pt[b]
                mse_cur[w] = mt[b]
                return w
            return np.zeros(0, dtype=np.int64)

        for _p in range(2):
            k0_newton_pass(np.where(mse_cur > 1.5e-8)[0])
            sub_b = np.where(mse_cur > 8e-8)[0]
            if len(sub_b) > 0:
                q_prop = []
                idx_prop = []
                r_nl = p_cur - gt_pose
                for t in sub_b:
                    keep = [0, 1, 2, 3, 4, 5] + [k for k in (6, 7, 8) if q_cur[t, k] != 0]
                    Jk = J[t][:, keep]
                    dx_k = -np.linalg.solve(Jk.T @ Jk + 5e-4 * np.eye(len(keep)), Jk.T @ r_nl[t])
                    md = float(np.abs(dx_k).max())
                    if md > 0.04:
                        dx_k *= 0.04 / md
                    dq = np.round(dx_k / step_f16[keep]).astype(np.int64)
                    if (dq != 0).any():
                        qt = q_cur[t].copy()
                        qt[keep] += dq
                        q_prop.append(qt)
                        idx_prop.append(int(t))
                if len(idx_prop) > 0:
                    idx_arr = np.array(idx_prop, dtype=np.int64)
                    q_arr = np.array(q_prop, dtype=np.int64)
                    kn_arr = mean9[None, :] + q_arr * step_f16[None, :]
                    pt = evaluator_cl.eval_subset(idx_arr, kn_arr, batch_size=4).astype(np.float64)
                    mt = np.mean((pt - gt_pose[idx_arr]) ** 2, axis=1)
                    b = mt < mse_cur[idx_arr]
                    if b.any():
                        w = idx_arr[b]
                        q_cur[w] = q_arr[b]
                        p_cur[w] = pt[b]
                        mse_cur[w] = mt[b]
                        k0_newton_pass(w)

        blob_pol = encode_carrier_v2(x_l0.astype(np.float32), mean6, step9, ar9, q=q_cur)
        kn_pol = decode_carrier_v2(blob_pol)
        p_check = evaluator_cl.eval_subset(all_idx, kn_pol, batch_size=4).astype(np.float64)
        mse_pol = float(np.mean((p_check - gt_pose) ** 2))
        sc_pol = np.sqrt(10.0 * mse_pol) + 25.0 * len(blob_pol) / 37545489.0
        nz_pol = int((q_cur[:, 6:9] != 0).sum())
        print(
            f"  POLISH {tag:14s} rlam={rlam:6.1e}: {nb0}B -> {len(blob_pol)}B | "
            f"CL_MSE {mse0:.3e} -> {mse_pol:.3e} | contrib_cl {sc_cl:.6f} -> {sc_pol:.6f} (nz678={nz_pol}, {time.time()-t0:.1f}s)",
            flush=True,
        )
        polished.append((sc_pol, tag, rlam, len(blob_pol), mse_pol, nz_pol, blob_pol))

    polished.sort(key=lambda z: z[0])
    _, best_tag, best_rlam, _, _, best_nz678, best_blob = polished[0]

    print("\n=== Verifying Polished Winner on EXACT NCHW 600-Frame PoseNet ===", flush=True)
    kn_final = decode_carrier_v2(best_blob)
    assert (
        encode_carrier_v2(
            kn_final,
            np.frombuffer(best_blob[6:30], dtype="<f4"),
            np.frombuffer(best_blob[30:48], dtype="<f2"),
            np.frombuffer(best_blob[48:66], dtype=np.int8).reshape(9, 2),
        )
        == best_blob
    )
    p_exact = evaluator.eval_subset(all_idx, kn_final, batch_size=16).astype(np.float64)
    best_mse = float(np.mean((p_exact - gt_pose) ** 2))
    best_sc = np.sqrt(10.0 * best_mse) + 25.0 * len(best_blob) / 37545489.0

    (WORK / "omega_carrier_v2.bin").write_bytes(best_blob)
    atomic_save_npy(WORK / "omega_carrier_v2_knobs.npy", kn_final.astype(np.float32))
    print(
        f"Saved omega_carrier_v2.bin ({best_tag} rlam={best_rlam:.1e}: {len(best_blob):,} B, nz678={best_nz678}/1800, "
        f"EXACT NCHW MSE={best_mse:.8e}, sqrt={np.sqrt(10*best_mse):.6f}, contrib={best_sc:.6f}) in {time.time()-t0:.1f}s",
        flush=True,
    )

    tcm_best = WORK / "tok_rdo_600_bnn_best.tcm"
    tcm_path = tcm_best if tcm_best.exists() else (WORK / "tok_rdo_600_bnn1.tcm")
    tcm_b = tcm_path.stat().st_size
    ren_b = (WORK / "active_renderer.bin").stat().st_size
    car_b = len(best_blob)
    zip_ovh = 109
    tot_bytes = tcm_b + ren_b + car_b + zip_ovh
    wrong_600 = int((pred_rdo != gt_seg).sum())
    seg_err_600 = wrong_600 / gt_seg.size
    pose_sqrt = float(np.sqrt(10.0 * best_mse))
    tot_score = 100.0 * seg_err_600 + pose_sqrt + 25.0 * tot_bytes / 37545489.0

    print("\n================ UPDATED 600-FRAME RUNNING SCORE TALLY ================", flush=True)
    print(f"  Token stream ({tcm_path.name}): {tcm_b:,} B (25*rate={25*tcm_b/37545489:.6f})", flush=True)
    print(f"  Renderer (active_renderer.bin): {ren_b:,} B (25*rate={25*ren_b/37545489:.6f})", flush=True)
    print(f"  Carrier (omega_carrier_v2.bin): {car_b:,} B (25*rate={25*car_b/37545489:.6f})", flush=True)
    print(f"  Container + ZIP overhead:       {zip_ovh:,} B (25*rate={25*zip_ovh/37545489:.6f})", flush=True)
    print(f"  TOTAL archive.zip estimate:     {tot_bytes:,} B (rate={tot_bytes/37545489:.8f}, 25*rate={25*tot_bytes/37545489:.6f})", flush=True)
    print(f"  SegNet_600 ({wrong_600:,} px):       {seg_err_600:.8f} (100*seg={100*seg_err_600:.6f})", flush=True)
    print(f"  PoseNet_600 (exact continuous): {best_mse:.8e} (sqrt={pose_sqrt:.6f})", flush=True)
    print(f"  TOTAL PROJECTED SCORE:          {tot_score:.6f} (vs #1 PR158 = 0.088296, target < 0.088)", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["l0", "jac", "compress"], required=True)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--end", type=int, default=600)
    args = ap.parse_args()

    if args.stage == "compress":
        run_stage_compress()
        return

    torch.set_num_threads(2)
    tok_rdo = np.load(WORK / "tok_rdo_600.npy")
    gt_pose = np.load(WORK / "gt_pose.npy").astype(np.float64)
    sem_mm = np.memmap(WORK / "sem_rdo_600.f16", mode="r", dtype=np.float16, shape=(600, 3, 384, 512))

    net = DistortionNet().eval()
    net.load_state_dicts(posenet_sd_path, segnet_sd_path, torch.device("cpu"))
    posenet = net.posenet.eval()
    for p in posenet.parameters():
        p.requires_grad_(False)
    posenet_cl = copy.deepcopy(posenet).to(memory_format=torch.channels_last).eval()
    u_grid, v_grid = dz_motion.pixel_grid(torch.device("cpu"))
    rho_grid = ((v_grid - dz_motion.V0) / dz_motion.FX).clamp_min(0.0)

    if args.stage == "l0":
        run_stage_l0(posenet, posenet_cl, sem_mm, tok_rdo, gt_pose, u_grid, v_grid, rho_grid, args.start, args.end)
    elif args.stage == "jac":
        run_stage_jac(posenet, sem_mm, tok_rdo, gt_pose, u_grid, v_grid, rho_grid, args.start, args.end)


if __name__ == "__main__":
    main()
