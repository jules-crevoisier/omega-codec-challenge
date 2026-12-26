#!/usr/bin/env python3
from __future__ import annotations

import copy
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
sys.path.insert(0, str(REPO / "work/ref_pr158"))

import dz_motion
from modules import DistortionNet, posenet_sd_path, segnet_sd_path
from omega_carrier_v2 import decode_carrier_v2, encode_carrier_v2
from phase2_fix_outliers import compute_ag_jac
from phase5a_compress_carrier import est_bits, fast_dither_mode, fit_best_ar


@torch.inference_mode()
def eval_dith(seen_mm, tok_p3c: np.ndarray, net, posenet_cl, indices: np.ndarray, knobs_sub: np.ndarray, batch_size: int = 8) -> np.ndarray:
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
        yuv = preprocess_fn(torch.stack([sl_seen, seen_b], dim=1)).to(memory_format=torch.channels_last)
        out[s:e] = posenet_cl(yuv)["pose"][..., :6].numpy()
    return out


def main():
    torch.set_num_threads(2)
    t0 = time.time()

    seen_mm = np.memmap(WORK / "seen_p3c_dith_600.f32", mode="r", dtype=np.float32, shape=(600, 3, 384, 512))
    tok_p3c = np.load(WORK / "tok_p3c_600.npy")
    gt_pose = np.load(WORK / "gt_pose.npy").astype(np.float64)
    knobs_opt = np.load(WORK / "omega_carrier_p3c_knobs.npy").astype(np.float64)
    p_cached = np.load(WORK / "pose_p_p3c_l0_600.npy").astype(np.float64)
    J_all = np.load(WORK / "pose_J_p3c_l0_600.npy").astype(np.float64)

    blob0 = (WORK / "omega_carrier_p3c.bin").read_bytes()
    mean6_0 = np.frombuffer(blob0[6:30], dtype="<f4").astype(np.float64)
    step9_0 = np.frombuffer(blob0[30:48], dtype="<f2").astype(np.float64)
    mean9_0 = np.zeros(9, dtype=np.float64)
    mean9_0[:6] = mean6_0
    knobs_q0 = decode_carrier_v2(blob0).astype(np.float64)

    net = DistortionNet().eval()
    net.load_state_dicts(posenet_sd_path, segnet_sd_path, torch.device("cpu"))
    for p in net.parameters():
        p.requires_grad_(False)
    posenet_raw = net.posenet.eval()
    posenet_cl = copy.deepcopy(net.posenet).to(memory_format=torch.channels_last).eval()

    # Step 2: Top-25 worst frames at quantized baseline knobs_q0
    diff2 = np.mean((p_cached - gt_pose) ** 2, axis=1)
    top25 = np.unique(np.concatenate([np.argsort(diff2)[::-1][:25], [75, 139, 423, 424]]))[:25]
    p25_q0 = eval_dith(seen_mm, tok_p3c, net, posenet_cl, top25, knobs_q0[top25], batch_size=8).astype(np.float64)
    mse25_q0 = np.mean((p25_q0 - gt_pose[top25]) ** 2, axis=1)

    print("=== Step 2: Exact dithered PoseNet MSE on Top-25 frames (baseline 9.7359e-8 overall) ===", flush=True)
    for pos, fi in enumerate(top25):
        if mse25_q0[pos] > 1.5e-7:
            print(f"  f={fi:3d}: dith_mse={mse25_q0[pos]:.4e}", flush=True)

    # Step 3: Damped Gauss-Newton / LM rescue on any frame with dith_mse > 1.5e-7
    u_g, v_g = dz_motion.pixel_grid(torch.device("cpu"))
    rho_g = ((v_g - dz_motion.V0) / dz_motion.FX).clamp_min(0.0)
    rescued = knobs_opt.copy()
    rescued_J = J_all.copy()

    rescue_targets = [int(top25[pos]) for pos in range(len(top25)) if mse25_q0[pos] > 1.5e-7]
    print(f"\n=== Step 3: LM Outlier Rescue on {len(rescue_targets)} frames (>1.5e-7) ===", flush=True)
    sum_before = float(mse25_q0[mse25_q0 > 1.5e-7].sum())
    sum_after = 0.0

    for fi in rescue_targets:
        pos0 = int(np.where(top25 == fi)[0][0])
        x_cur = knobs_q0[fi].copy()
        p_cur = p25_q0[pos0].copy()
        m_cur = float(mse25_q0[pos0])
        idx_arr = np.array([fi], dtype=np.int64)

        for it in range(1, 11):
            if m_cur < 2.0e-8:
                break
            _, Jf_arr = compute_ag_jac(posenet_raw, seen_mm, tok_p3c, idx_arr, x_cur[None, :], u_g, v_g, rho_g, batch_size=1)
            Jf = Jf_arr[0].astype(np.float64)
            rescued_J[fi] = Jf
            r = p_cur - gt_pose[fi]
            JTJ = Jf.T @ Jf
            JTr = Jf.T @ r

            cands = []
            cands_meta = []
            for lam in (1e-6, 1e-4, 1e-2, 1e-1):
                dx_base = -np.linalg.solve(JTJ + lam * np.eye(9), JTr)
                for alpha in (1.0, 0.5, 0.25):
                    xc = np.clip(x_cur + alpha * dx_base, -3.5, 3.5)
                    cands.append(xc)
                    cands_meta.append((lam, alpha))
            cands_np = np.stack(cands, axis=0)
            p_cands = eval_dith(seen_mm, tok_p3c, net, posenet_cl, np.full(len(cands), fi, dtype=np.int64), cands_np, batch_size=8).astype(np.float64)
            mses = np.mean((p_cands - gt_pose[fi][None, :]) ** 2, axis=1)
            best_i = int(np.argmin(mses))
            if float(mses[best_i]) < m_cur * 0.99:
                x_cur = cands_np[best_i].copy()
                p_cur = p_cands[best_i].copy()
                m_cur = float(mses[best_i])
            else:
                break

        rescued[fi] = x_cur
        # Refresh final J at rescued continuous point
        _, Jf_fin = compute_ag_jac(posenet_raw, seen_mm, tok_p3c, idx_arr, x_cur[None, :], u_g, v_g, rho_g, batch_size=1)
        rescued_J[fi] = Jf_fin[0].astype(np.float64)
        sum_after += m_cur
        print(f"  f={fi:3d}: {mse25_q0[pos0]:.4e} -> {m_cur:.4e} (x{mse25_q0[pos0]/max(m_cur,1e-12):.1f} better)", flush=True)

    dm_600 = (sum_after - sum_before) / 600.0
    base_pose_mse = 9.7359e-8
    new_pose_est = max(1e-12, base_pose_mse + dm_600)
    sc_base = float(np.sqrt(10.0 * base_pose_mse))
    sc_new = float(np.sqrt(10.0 * new_pose_est))
    print(
        f"Rescued {len(rescue_targets)} outliers sum MSE: {sum_before:.4e} -> {sum_after:.4e} | "
        f"600f PoseNet ~ {base_pose_mse:.4e} -> {new_pose_est:.4e} | sqrt(10*P): {sc_base:.6f} -> {sc_new:.6f} (d_score={sc_new-sc_base:+.6f})",
        flush=True,
    )
    np.save(WORK / "v2_knobs_rescued_600.npy", rescued)
    np.save(WORK / "v2_pose_J_600.npy", rescued_J)
    print(f"Saved work/v2_knobs_rescued_600.npy and work/v2_pose_J_600.npy ({time.time()-t0:.1f}s)", flush=True)

    # Step 4: J-Guided Coarser Carrier Quantization + exact 40-frame verification
    sample40 = np.unique(np.concatenate([np.arange(0, 600, 25), rescue_targets, top25[:10]]))[:40]
    p40_resc = eval_dith(seen_mm, tok_p3c, net, posenet_cl, sample40, rescued[sample40], batch_size=8).astype(np.float64)
    p40_q0 = eval_dith(seen_mm, tok_p3c, net, posenet_cl, sample40, knobs_q0[sample40], batch_size=8).astype(np.float64)
    mse40_q0 = float(np.mean((p40_q0 - gt_pose[sample40]) ** 2))
    mse40_resc = float(np.mean((p40_resc - gt_pose[sample40]) ** 2))
    print(f"\n=== Step 4: J-Guided Carrier Sweep (40f sample: q0_mse={mse40_q0:.4e}, resc_mse={mse40_resc:.4e}) ===", flush=True)

    def fit_ar_all(q_arr: np.ndarray) -> np.ndarray:
        ar_full = np.zeros((9, 2), dtype=np.int8)
        # Re-use fit_best_ar for knobs 0..5 + test AR(1) for 6..8
        mean_zero = np.zeros(6, dtype=np.float64)
        ar_full[:6] = fit_best_ar(q_arr[:, :6].astype(np.float64), mean_zero, np.ones(9, dtype=np.float64))[:6]
        for k in (6, 7, 8):
            ar_full[k] = (0, 0)
        return ar_full

    profiles = [(1.0, 1.0, 1.0), (2.0, 1.25, 1.0), (3.0, 1.5, 1.25), (4.0, 1.75, 1.5), (5.0, 2.0, 1.5)]
    mean9 = np.zeros(9, dtype=np.float64)
    mean9[:6] = mean6_0
    rate_wt = 25.0 / 37545489.0 / 8.0  # score per bit
    pose_wt_per_frame = 10.0 / (2.0 * np.sqrt(10.0 * max(new_pose_est, 2e-8))) / 600.0  # d(score) per unit MSE[f]

    for m0, m15, m68 in profiles:
        s_raw = step9_0.copy()
        s_raw[0] *= m0
        s_raw[1:6] *= m15
        s_raw[6:9] *= m68
        step_f32 = np.asarray(s_raw, dtype="<f2").astype(np.float64)

        q = np.round((rescued - mean9[None, :]) / step_f32[None, :]).astype(np.int64)
        ar = fit_ar_all(q)

        # Two passes of Babai / coordinate J-guided +-1 rounding
        for _pass in range(2):
            for t in range(600):
                preds = np.zeros(9, dtype=np.int64)
                for k in range(9):
                    q1 = int(q[t - 1, k]) if t >= 1 else 0
                    q2 = int(q[t - 2, k]) if t >= 2 else 0
                    preds[k] = (int(ar[k, 0]) * q1 + int(ar[k, 1]) * q2) >> 3
                Jt = rescued_J[t]
                for k in range(9):
                    cur_val = int(q[t, k])
                    xk_base = mean9 + q[t].astype(np.float64) * step_f32
                    dx0 = xk_base - rescued[t]
                    best_cost = pose_wt_per_frame * float(np.mean((Jt @ dx0) ** 2)) + rate_wt * est_bits(cur_val - int(preds[k]))
                    best_v = cur_val
                    cand_vals = [cur_val - 1, cur_val + 1]
                    if cur_val != 0 and k >= 6:
                        cand_vals.append(0)
                    for nv in cand_vals:
                        dx = dx0.copy()
                        dx[k] = mean9[k] + nv * step_f32[k] - rescued[t, k]
                        c_lin = pose_wt_per_frame * float(np.mean((Jt @ dx) ** 2)) + rate_wt * est_bits(nv - int(preds[k]))
                        if c_lin < best_cost:
                            best_cost = c_lin
                            best_v = nv
                    q[t, k] = best_v
            ar = fit_ar_all(q)

        bl = encode_carrier_v2(rescued, mean6_0.astype(np.float32), step_f32.astype(np.float32), ar, q=q)
        kn_q = decode_carrier_v2(bl)
        p40_cur = eval_dith(seen_mm, tok_p3c, net, posenet_cl, sample40, kn_q[sample40], batch_size=8).astype(np.float64)
        mse40_cur = float(np.mean((p40_cur - gt_pose[sample40]) ** 2))
        # Estimate 600f pose score using exact rescue baseline delta on sample40 (scaled fairly on outliers + uniform)
        # Report both sample40 exact MSE and byte delta vs 4,189 B
        d_bytes = len(bl) - len(blob0)
        # Separate 24 uniform frames [0..575 step 25] vs outliers in sample40
        uni_mask = np.isin(sample40, np.arange(0, 600, 25))
        mse_u0 = float(np.mean((p40_q0[uni_mask] - gt_pose[sample40[uni_mask]]) ** 2))
        mse_uc = float(np.mean((p40_cur[uni_mask] - gt_pose[sample40[uni_mask]]) ** 2))
        est_600_mse = max(1e-12, base_pose_mse + (mse40_cur - mse40_q0) * (len(sample40) / 600.0) + (mse_uc - mse_u0) * (560.0 / 600.0))
        d_pose_sc = float(np.sqrt(10.0 * est_600_mse)) - sc_base
        d_rate_sc = 25.0 * d_bytes / 37545489.0
        print(
            f"  prof ({m0:.1f},{m15:.2f},{m68:.2f}): bytes={len(bl):4d} ({d_bytes:+4d} B) | "
            f"40f_mse={mse40_cur:.4e} (uni {mse_u0:.3e}->{mse_uc:.3e}) | d_rate={d_rate_sc:+.6f} d_pose~={d_pose_sc:+.6f} -> net~={d_rate_sc+d_pose_sc:+.6f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
