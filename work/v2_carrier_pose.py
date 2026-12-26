#!/usr/bin/env python3
from __future__ import annotations

import argparse
import copy
import struct
import sys
import time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F

REPO = Path(__file__).resolve().parent.parent
WORK = REPO / "work"
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(WORK))
sys.path.insert(0, str(REPO / "submissions/omega_codec_v2"))

import dz_motion
from modules import DistortionNet, posenet_sd_path, segnet_sd_path
from omega_format import ArithDecoder, _code_seq, decode_carrier, encode_carrier_v2, encode_carrier_v3
from phase2_fix_outliers import compute_ag_jac
from phase5a_compress_carrier import fast_dither_mode, fit_best_ar
from phase5a_fit_sparse_carrier import atomic_save_npy

H, W = 384, 512


def kn_from_q(q_arr: np.ndarray, mean9: np.ndarray, step_f32: np.ndarray) -> np.ndarray:
    return (mean9[None, :] + q_arr.astype(np.float32) * step_f32[None, :]).astype(np.float64)


def load_base_carrier():
    blob0 = (WORK / "omega_carrier_p3c.bin").read_bytes()
    magic, N, K = struct.unpack_from("<3sHB", blob0)
    assert magic == b"OC2" and N == 600 and K == 9
    mean6_0 = np.frombuffer(blob0[6:30], dtype="<f4").astype(np.float32)
    step9_f16 = np.frombuffer(blob0[30:48], dtype="<f2")
    step9_0 = step9_f16.astype(np.float32)
    ar9_0 = np.frombuffer(blob0[48:66], dtype=np.int8).reshape(9, 2)
    q0 = _code_seq(ArithDecoder(blob0[66:]), np.zeros((N, 9), dtype=np.int64), step9_0, ar9_0, encode=False)
    mean9_0 = np.zeros(9, dtype=np.float32)
    mean9_0[:6] = mean6_0
    knobs_q0 = kn_from_q(q0, mean9_0, step9_0)
    return mean6_0, mean9_0, step9_f16, step9_0, q0, knobs_q0


@torch.inference_mode()
def eval_dith(seen_mm, tok_v2: np.ndarray, net, posenet_cl, indices: np.ndarray, knobs_sub: np.ndarray, batch_size: int = 8) -> np.ndarray:
    N = len(indices)
    out = np.empty((N, 6), dtype=np.float32)
    preprocess_fn = net.posenet.preprocess_input
    for s in range(0, N, batch_size):
        e = min(s + batch_size, N)
        idx = indices[s:e]
        seen_b = torch.from_numpy(np.array(seen_mm[idx], dtype=np.float32, copy=True)).clamp(0.0, 255.0)
        tok_b = torch.from_numpy(tok_v2[idx]).long()
        kn_b = torch.from_numpy(knobs_sub[s:e].astype(np.float32))
        sl_raw = dz_motion.slave(seen_b, tok_b, kn_b).clamp(0.0, 255.0)
        sl_u8 = fast_dither_mode(sl_raw, mode="nearest", etol=0.004)
        sl_seen = F.interpolate(sl_u8.float(), size=(H, W), mode="bilinear")
        yuv = preprocess_fn(torch.stack([sl_seen, seen_b], dim=1)).to(memory_format=torch.channels_last)
        out[s:e] = posenet_cl(yuv)["pose"][..., :6].numpy()
    return out


def load_common():
    torch.set_num_threads(2)
    seen_mm = np.memmap(WORK / "seen_v2_dith_600.f32", mode="r", dtype=np.float32, shape=(600, 3, H, W))
    tok_v2 = np.load(WORK / "tok_v2_600.npy")
    gt_pose = np.load(WORK / "gt_pose.npy").astype(np.float64)
    net = DistortionNet().eval()
    net.load_state_dicts(posenet_sd_path, segnet_sd_path, torch.device("cpu"))
    for p in net.parameters():
        p.requires_grad_(False)
    posenet_cl = copy.deepcopy(net.posenet).to(memory_format=torch.channels_last).eval()
    return seen_mm, tok_v2, gt_pose, net, posenet_cl


def stage_eval():
    t0 = time.time()
    mean6_0, mean9_0, step9_f16, step9_0, q0, knobs_q0 = load_base_carrier()
    seen_mm, tok_v2, gt_pose, net, posenet_cl = load_common()

    all_idx = np.arange(600, dtype=np.int64)
    p_q0 = eval_dith(seen_mm, tok_v2, net, posenet_cl, all_idx, knobs_q0, batch_size=8).astype(np.float64)
    mse = np.mean((p_q0 - gt_pose) ** 2, axis=1)

    atomic_save_npy(WORK / "v2_pose_p_q0.npy", p_q0)
    atomic_save_npy(WORK / "v2_pose_q_cur.npy", q0.astype(np.int64))
    atomic_save_npy(WORK / "v2_pose_p_cur.npy", p_q0)

    targets = np.where(mse > 6e-8)[0]
    targets = targets[np.argsort(mse[targets])[::-1]]
    m_mean = float(mse.mean())
    print(
        f"=== PoseNet eval_dith baseline on v2 tokens ({time.time()-t0:.1f}s) ===\n"
        f"  600f dith MSE = {m_mean:.8e} | sqrt(10*P) = {np.sqrt(10.0*m_mean):.6f} | med = {np.median(mse):.3e}\n"
        f"  Frames > 6e-8: {len(targets)} | > 1.5e-7: {int((mse>1.5e-7).sum())}",
        flush=True,
    )
    for fi in targets[:45]:
        print(f"    f={int(fi):3d}: mse={mse[fi]:.4e}", flush=True)


def stage_rescue(K: int, M: int):
    t0 = time.time()
    mean6_0, mean9_0, step9_f16, step9_0, q0, knobs_q0 = load_base_carrier()
    seen_mm, tok_v2, gt_pose, net, posenet_cl = load_common()
    posenet_raw = net.posenet.eval()

    p_q0 = np.load(WORK / "v2_pose_p_q0.npy").astype(np.float64)
    q_cur = np.load(WORK / "v2_pose_q_cur.npy").astype(np.int64)
    p_cur = np.load(WORK / "v2_pose_p_cur.npy").astype(np.float64)

    mse_q0 = np.mean((p_q0 - gt_pose) ** 2, axis=1)
    mse_cur = np.mean((p_cur - gt_pose) ** 2, axis=1)
    targets = np.where(mse_q0 > 6e-8)[0]
    targets = targets[np.argsort(mse_q0[targets])[::-1]][:45]
    batch_t = targets[K:M]
    print(f"=== PoseNet Multi-Start LM Rescue targets[{K}:{M}] ({len(batch_t)}/{len(targets)} frames) ===", flush=True)

    u_g, v_g = dz_motion.pixel_grid(torch.device("cpu"))
    rho_g = ((v_g - dz_motion.V0) / dz_motion.FX).clamp_min(0.0)
    mean9_f64 = mean9_0.astype(np.float64)
    step9_f64 = step9_0.astype(np.float64)

    for fi_np in batch_t:
        fi = int(fi_np)
        idx_arr = np.array([fi], dtype=np.int64)
        m_orig = float(mse_cur[fi])

        # 1. Multi-start probe
        starts = [knobs_q0[fi].copy()]
        if fi > 0:
            starts.append(knobs_q0[fi - 1].copy())
        if fi < 599:
            starts.append(knobs_q0[fi + 1].copy())
        if 0 < fi < 599:
            starts.append(0.5 * (knobs_q0[fi - 1] + knobs_q0[fi + 1]))
        starts_np = np.stack(starts, axis=0)
        p_st = eval_dith(seen_mm, tok_v2, net, posenet_cl, np.full(len(starts), fi, dtype=np.int64), starts_np, batch_size=8).astype(np.float64)
        mses_st = np.mean((p_st - gt_pose[fi][None, :]) ** 2, axis=1)
        bi = int(np.argmin(mses_st))
        x_cur = starts_np[bi].copy()
        p_f = p_st[bi].copy()
        m_f = float(mses_st[bi])

        # 2. Damped Gauss-Newton / LM continuous rescue
        Jf_last = None
        for _it in range(1, 11):
            if m_f < 1.5e-8:
                break
            _, Jf_arr = compute_ag_jac(posenet_raw, seen_mm, tok_v2, idx_arr, x_cur[None, :], u_g, v_g, rho_g, batch_size=1)
            Jf = Jf_arr[0].astype(np.float64)
            Jf_last = Jf
            r = p_f - gt_pose[fi]
            JTJ = Jf.T @ Jf
            JTr = Jf.T @ r
            cands = []
            for lam in (1e-6, 1e-4, 1e-2, 1e-1):
                dx_base = -np.linalg.solve(JTJ + lam * np.eye(9), JTr)
                for alpha in (1.0, 0.5, 0.25):
                    cands.append(np.clip(x_cur + alpha * dx_base, -3.5, 3.5))
            cands_np = np.stack(cands, axis=0)
            p_c = eval_dith(seen_mm, tok_v2, net, posenet_cl, np.full(len(cands), fi, dtype=np.int64), cands_np, batch_size=8).astype(np.float64)
            mses_c = np.mean((p_c - gt_pose[fi][None, :]) ** 2, axis=1)
            best_i = int(np.argmin(mses_c))
            if float(mses_c[best_i]) < m_f * 0.99:
                x_cur = cands_np[best_i].copy()
                p_f = p_c[best_i].copy()
                m_f = float(mses_c[best_i])
            else:
                break

        # 3. Discrete quantization onto (mean6_0, step9_0) grid
        q_f = np.round((x_cur - mean9_f64) / step9_f64).astype(np.int64)
        # Keep tail zeroed if originally all zero and zeroed stays < 4e-8
        if (q0[fi, 6:9] == 0).all() and (q_f[6:9] != 0).any():
            q_z = q_f.copy()
            q_z[6:9] = 0
            p_z = eval_dith(seen_mm, tok_v2, net, posenet_cl, idx_arr, kn_from_q(q_z[None, :], mean9_0, step9_0), batch_size=1).astype(np.float64)[0]
            if float(np.mean((p_z - gt_pose[fi]) ** 2)) < 4e-8:
                q_f = q_z

        p_qf = eval_dith(seen_mm, tok_v2, net, posenet_cl, idx_arr, kn_from_q(q_f[None, :], mean9_0, step9_0), batch_size=1).astype(np.float64)[0]
        m_qf = float(np.mean((p_qf - gt_pose[fi]) ** 2))

        # Guarded k[0] Newton step using fresh Jf_last[:, 0]
        if Jf_last is not None and m_qf > 1.5e-8:
            J0 = Jf_last[:, 0]
            denom = float(np.sum(J0 ** 2) + 1e-4)
            r_nl = p_qf - gt_pose[fi]
            dq0 = int(np.clip(np.round(-(float(J0 @ r_nl) / denom) / float(step9_f64[0])), -30, 30))
            if dq0 != 0:
                q_tries = []
                for step_try in (dq0, dq0 // 2):
                    if step_try != 0:
                        qt = q_f.copy()
                        qt[0] += step_try
                        q_tries.append(qt)
                if q_tries:
                    q_tnp = np.stack(q_tries, axis=0)
                    p_t = eval_dith(seen_mm, tok_v2, net, posenet_cl, np.full(len(q_tries), fi, dtype=np.int64), kn_from_q(q_tnp, mean9_0, step9_0), batch_size=8).astype(np.float64)
                    m_t = np.mean((p_t - gt_pose[fi][None, :]) ** 2, axis=1)
                    bt = int(np.argmin(m_t))
                    if float(m_t[bt]) < m_qf:
                        q_f = q_tnp[bt].copy()
                        p_qf = p_t[bt].copy()
                        m_qf = float(m_t[bt])

        # 1 pass greedy 1D +-1 coordinate descent over all active knobs
        active_ks = [k for k in range(9) if k < 6 or q_f[k] != 0]
        q_cands = []
        for k in active_ks:
            for sgn in (-1, 1):
                qt = q_f.copy()
                qt[k] += sgn
                q_cands.append(qt)
        if q_cands:
            q_cnp = np.stack(q_cands, axis=0)
            p_cd = eval_dith(seen_mm, tok_v2, net, posenet_cl, np.full(len(q_cands), fi, dtype=np.int64), kn_from_q(q_cnp, mean9_0, step9_0), batch_size=8).astype(np.float64)
            m_cd = np.mean((p_cd - gt_pose[fi][None, :]) ** 2, axis=1)
            bc = int(np.argmin(m_cd))
            if float(m_cd[bc]) < m_qf:
                q_f = q_cnp[bc].copy()
                p_qf = p_cd[bc].copy()
                m_qf = float(m_cd[bc])

        status = "KEEP"
        if m_qf < m_orig:
            q_cur[fi] = q_f
            p_cur[fi] = p_qf
            mse_cur[fi] = m_qf
            status = f"IMPROVED (x{m_orig/max(m_qf,1e-12):.2f})"
        print(f"  f={fi:3d} (st={bi}): {m_orig:.4e} -> {m_qf:.4e} [{status}] ({time.time()-t0:.1f}s)", flush=True)

    atomic_save_npy(WORK / "v2_pose_q_cur.npy", q_cur)
    atomic_save_npy(WORK / "v2_pose_p_cur.npy", p_cur)
    m_all = float(mse_cur.mean())
    print(f"After chunk [{K}:{M}]: 600f dith MSE = {m_all:.8e} | sqrt(10*P) = {np.sqrt(10.0*m_all):.6f}", flush=True)


def stage_pack():
    mean6_0, mean9_0, step9_f16, step9_0, _q0, _knobs_q0 = load_base_carrier()
    q_cur = np.load(WORK / "v2_pose_q_cur.npy").astype(np.int64)
    p_cur = np.load(WORK / "v2_pose_p_cur.npy").astype(np.float64)
    gt_pose = np.load(WORK / "gt_pose.npy").astype(np.float64)

    kn_final = kn_from_q(q_cur, mean9_0, step9_0)
    ar9 = fit_best_ar(kn_final.astype(np.float32), mean6_0, step9_0)
    blob_oc2 = encode_carrier_v2(kn_final.astype(np.float32), mean6_0, step9_f16, ar9, q=q_cur)
    blob_oc3 = encode_carrier_v3(kn_final.astype(np.float32), mean6_0, step9_f16, q=q_cur)

    if len(blob_oc3) < len(blob_oc2):
        chosen = blob_oc3
        fmt = "OC3"
    else:
        chosen = blob_oc2
        fmt = "OC2"

    kn_dec = decode_carrier(chosen).astype(np.float64)
    max_diff = float(np.max(np.abs(kn_dec - kn_final)))
    assert max_diff == 0.0, f"Carrier round-trip mismatch: {max_diff}"

    out_p = WORK / "omega_carrier_v2_final.bin"
    out_p.write_bytes(chosen)

    mse = float(np.mean((p_cur - gt_pose) ** 2))
    print(
        f"=== Packed {out_p.name} ({fmt}) ===\n"
        f"  OC2={len(blob_oc2)} B | OC3={len(blob_oc3)} B -> CHOSEN {fmt}={len(chosen)} B\n"
        f"  Round-trip max_abs_diff = {max_diff}\n"
        f"  Final 600f dith PoseNet MSE = {mse:.8e} | sqrt(10*P) = {np.sqrt(10.0*mse):.6f}",
        flush=True,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["eval", "rescue", "pack"], required=True)
    ap.add_argument("--chunk-start", type=int, default=0)
    ap.add_argument("--chunk-end", type=int, default=15)
    args = ap.parse_args()
    if args.stage == "eval":
        stage_eval()
    elif args.stage == "rescue":
        stage_rescue(args.chunk_start, args.chunk_end)
    else:
        stage_pack()


if __name__ == "__main__":
    main()
