#!/usr/bin/env python3
import ctypes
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
from modules import DistortionNet, segnet_sd_path, posenet_sd_path
from omega_carrier import encode_carrier, decode_carrier, selftest as carrier_selftest
from phase2_fit_carrier import FastPoseEval

dither_lib = ctypes.CDLL(str(WORK / "fast_dither.so"))
dither_lib.dither_full_u8.argtypes = [
    ctypes.POINTER(ctypes.c_float),
    ctypes.POINTER(ctypes.c_uint8),
    ctypes.c_int,
    ctypes.c_float,
    ctypes.c_float,
]
dither_lib.dither_full_u8.restype = None


def fast_dither(T: torch.Tensor, etol: float = 0.004) -> torch.Tensor:
    Tc = T.clamp(0.0, 255.0).contiguous()
    out = F.interpolate(Tc, size=(874, 1164), mode="bicubic", align_corners=False).clamp(0.0, 255.0).round().to(torch.uint8).contiguous()
    dither_lib.dither_full_u8(
        ctypes.cast(Tc.data_ptr(), ctypes.POINTER(ctypes.c_float)),
        ctypes.cast(out.data_ptr(), ctypes.POINTER(ctypes.c_uint8)),
        Tc.shape[0],
        ctypes.c_float(0.004),
        ctypes.c_float(etol),
    )
    return out


def est_bits(res: int) -> float:
    a = abs(res)
    if a == 0:
        return 0.5
    return 2.0 + 2.0 * float(a.bit_length())


def rdo_quantize(x_opt: np.ndarray, J: np.ndarray, mean: np.ndarray, step: np.ndarray, rho: np.ndarray, lam_pose: float, r0: np.ndarray = None):
    N, K = x_opt.shape
    if r0 is None:
        r0 = np.zeros((N, 6), dtype=np.float64)
    step_f16 = np.asarray(step, dtype="<f2").astype(np.float32)
    q = np.round((x_opt - mean[None, :]) / step_f16[None, :]).astype(np.int64)
    if lam_pose <= 0.0:
        dx = mean[None, :] + q * step_f16[None, :] - x_opt
        quad_mse = float(np.mean(np.sum((r0 + np.einsum("tij,tj->ti", J, dx)) ** 2, axis=1) / 6.0))
        return q, quad_mse

    H_all = np.einsum("tki,tkj->tij", J, J) / 6.0
    b_all = np.einsum("tki,tk->ti", J, r0) / 6.0
    for _sweep in range(3):
        for t in range(N):
            Ht = H_all[t]
            bt = b_all[t]
            xt = x_opt[t]
            qt = q[t].copy()
            dx = mean + qt * step_f16 - xt
            for k in range(K):
                sk = float(step_f16[k])
                if sk <= 0:
                    continue
                pred = (int(rho[k]) * int(q[t - 1, k])) >> 3 if t > 0 else 0
                q_next = int(q[t + 1, k]) if t + 1 < N else None
                h_kk = float(Ht[k, k]) * (sk * sk)
                dx_other = dx.copy()
                dx_other[k] -= qt[k] * sk
                g_k = float(Ht[k] @ dx_other + bt[k]) * sk
                q0 = int(qt[k])
                cands = {q0, pred}
                for dv in range(-3, 4):
                    cands.add(q0 + dv)
                for dv in (-2, -1, 0, 1, 2):
                    cands.add(pred + dv)
                if abs(q0 - pred) <= 12:
                    for v in range(min(q0, pred), max(q0, pred) + 1):
                        cands.add(v)
                if k >= 6:
                    cands.add(0)
                best_v = q0
                best_cost = 1e30
                for v in cands:
                    delta_mse = (v * v) * h_kk + 2.0 * v * g_k
                    bits = est_bits(v - pred)
                    if q_next is not None:
                        pred_next = (int(rho[k]) * v) >> 3
                        bits += est_bits(q_next - pred_next)
                    cost = delta_mse + lam_pose * bits
                    if cost < best_cost:
                        best_cost = cost
                        best_v = v
                qt[k] = best_v
                dx = dx_other.copy()
                dx[k] += best_v * sk
            q[t] = qt

    dx = mean[None, :] + q * step_f16[None, :] - x_opt
    quad_mse = float(np.mean(np.sum((r0 + np.einsum("tij,tj->ti", J, dx)) ** 2, axis=1) / 6.0))
    return q, quad_mse


def main():
    carrier_selftest()
    torch.set_num_threads(2)
    gt_seg = np.load(WORK / "gt_seg.npy")
    gt_pose = np.load(WORK / "gt_pose.npy")
    sem_mm = np.memmap(WORK / "sem_gt_600.f16", mode="r", dtype=np.float16, shape=(600, 3, 384, 512))
    x_opt = np.load(WORK / "knobs_opt_600.npy").astype(np.float64)
    p_opt = np.load(WORK / "pose_p_opt_600.npy").astype(np.float64)
    J = np.load(WORK / "pose_J_opt_600.npy").astype(np.float64)
    r0 = p_opt - gt_pose.astype(np.float64)

    net = DistortionNet().eval()
    net.load_state_dicts(posenet_sd_path, segnet_sd_path, torch.device("cpu"))
    evaluator = FastPoseEval(net, sem_mm, gt_seg)
    all_idx = np.arange(600)

    # Check 6-knob projection (knobs[6:9] = 0)
    x_6 = x_opt.copy()
    for t in range(600):
        J6 = J[t, :, :6]
        rhs = J[t, :, 6:9] @ x_opt[t, 6:9] - r0[t]
        dx6, *_ = np.linalg.lstsq(J6, rhs, rcond=None)
        x_6[t, :6] += dx6
        x_6[t, 6:9] = 0.0
    p6 = evaluator.eval_subset(all_idx, x_6, batch_size=16)
    r0_6 = (p6 - gt_pose).astype(np.float64)
    mse6 = float(np.mean(r0_6 ** 2))
    print(f"6-knob projection (knobs[6:9]=0) 600f PoseNet MSE = {mse6:.8e} (sqrt(10*mse)={np.sqrt(10*mse6):.6f})", flush=True)

    # Setup sensitivity-normalized base steps and mean-centered AR(1) rho
    col_norms = np.sqrt(np.mean(np.sum(J ** 2, axis=1), axis=0))
    print("Mean Jacobian col norms:", [f"{v:.3f}" for v in col_norms], flush=True)

    mean9 = x_opt.mean(axis=0).astype(np.float32)
    mean9[6:9] = 0.0  # keep sparse tail centered at 0
    # Equal MSE sensitivity per step: step[k] * col_norms[k] = const, anchored to step[0] ~ 2e-5
    c_anchor = 2e-5 * col_norms[0]
    base_step = (c_anchor / col_norms).astype(np.float32)

    rho9 = np.zeros(9, dtype=np.int8)
    for k in range(9):
        dk = x_opt[:, k] - float(mean9[k])
        if np.std(dk[:-1]) > 1e-8 and np.std(dk[1:]) > 1e-8:
            c = float(np.corrcoef(dk[:-1], dk[1:])[0, 1])
            rho9[k] = int(np.clip(round(8.0 * max(0.0, c)), 0, 8))
    print("Fitted mean9:", [f"{v:.5g}" for v in mean9])
    print("Base step9:", [f"{v:.5g}" for v in base_step])
    print("Fitted rho9 (/8):", rho9.tolist(), flush=True)

    # Sweep (q_scale, lam_pose) using quadratic MSE + exact encoded bytes
    cands = []
    for q_scale in (1.5, 3.0, 6.0, 12.0, 25.0, 50.0):
        step = np.asarray(base_step * q_scale, dtype="<f2").astype(np.float32)
        for lam in (0.0, 1e-9, 5e-9, 2e-8, 6e-8):
            q, qmse = rdo_quantize(x_opt, J, mean9, step, rho9, lam, r0=r0)
            blob = encode_carrier(x_opt.astype(np.float32), mean9, step, rho9, q=q)
            est_sc = np.sqrt(10.0 * max(qmse, 1e-12)) + 25.0 * len(blob) / 37545489.0
            nz678 = int((q[:, 6:9] != 0).sum())
            cands.append((est_sc, q_scale, lam, len(blob), qmse, nz678, blob))

    # Also test pure 6-knob with step[6:9]=0
    mean6 = x_6.mean(axis=0).astype(np.float32)
    mean6[6:9] = 0.0
    step6_base = base_step.copy()
    step6_base[6:9] = 0.0
    for q_scale in (1.5, 3.0, 6.0, 12.0, 25.0):
        step = np.asarray(step6_base * q_scale, dtype="<f2").astype(np.float32)
        q = np.zeros((600, 9), dtype=np.int64)
        q[:, :6] = np.round((x_6[:, :6] - mean6[:6]) / step[:6]).astype(np.int64)
        dx = mean6[None, :] + q * step[None, :] - x_6
        qmse = float(np.mean(np.sum((r0_6 + np.einsum("tij,tj->ti", J, dx)) ** 2, axis=1) / 6.0))
        blob = encode_carrier(x_6.astype(np.float32), mean6, step, rho9, q=q)
        est_sc = np.sqrt(10.0 * max(qmse, 1e-12)) + 25.0 * len(blob) / 37545489.0
        cands.append((est_sc, q_scale, -1.0, len(blob), qmse, 0, blob))

    cands.sort(key=lambda x: x[0])
    print("\n=== Top 10 Quadratic R-D Carrier Candidates ===", flush=True)
    for row in cands[:10]:
        est_sc, qs, lam, nb, qmse, nz678, _ = row
        print(f"  qs={qs:4.1f} lam={lam:7.1e}: bytes={nb:4d}, quad_mse={qmse:.3e}, nz678={nz678:4d}, est_score={est_sc:.6f}", flush=True)

    # Pick 4 diverse top candidates to verify on EXACT 600-frame PoseNet
    picked = []
    seen_b = set()
    for row in cands:
        nb = row[3]
        if any(abs(nb - b) < 150 for b in seen_b):
            continue
        picked.append(row)
        seen_b.add(nb)
        if len(picked) == 4:
            break

    print("\n=== Evaluating Top 4 Carrier Candidates on EXACT 600-Frame PoseNet ===", flush=True)
    best_sc, best_blob, best_mse = 1e9, None, None
    for est_sc, qs, lam, nb, qmse, nz678, blob in picked:
        kn_dec = decode_carrier(blob)
        p_exact = evaluator.eval_subset(all_idx, kn_dec, batch_size=16)
        mse_exact = float(np.mean((p_exact - gt_pose) ** 2))
        sc_exact = np.sqrt(10.0 * mse_exact) + 25.0 * len(blob) / 37545489.0
        print(f"  EXACT qs={qs:4.1f} lam={lam:7.1e}: bytes={len(blob):4d}, PoseNet_MSE={mse_exact:.8e}, sqrt(10*mse)={np.sqrt(10*mse_exact):.6f}, score_contrib={sc_exact:.6f}", flush=True)
        if sc_exact < best_sc:
            best_sc, best_blob, best_mse = sc_exact, blob, mse_exact

    (WORK / "omega_carrier.bin").write_bytes(best_blob)
    kn_final = decode_carrier(best_blob)
    np.save(WORK / "omega_carrier_knobs.npy", kn_final)
    print(f"\nSaved omega_carrier.bin ({len(best_blob):,} B, 600f PoseNet MSE={best_mse:.8e}, contrib={best_sc:.6f})", flush=True)

    # Full fast_dither parity verification on 60 evenly spaced frames (chunked in batches of 10 to bound RAM < 500MB)
    print("\n=== Full fast_dither + PoseNet Verification (60 frames) ===", flush=True)
    idx60 = np.arange(0, 600, 10)
    p_dit_list = []
    with torch.inference_mode():
        for s in range(0, 60, 10):
            sub_idx = idx60[s:s + 10]
            t_sub = torch.from_numpy(gt_seg[sub_idx]).long()
            s_sub = torch.from_numpy(np.asarray(sem_mm[sub_idx], dtype=np.float32)).clamp(0.0, 255.0)
            k_sub = torch.from_numpy(kn_final[sub_idx])
            m_sub = fast_dither(s_sub, etol=0.004).float()
            seen_sub = F.interpolate(m_sub, size=(384, 512), mode="bilinear")
            sl_sub = fast_dither(dz_motion.slave(seen_sub, t_sub, k_sub), etol=0.004).float()
            p_sub = net.posenet(net.posenet.preprocess_input(torch.stack([sl_sub, m_sub], dim=1)))["pose"][..., :6].numpy()
            p_dit_list.append(p_sub)
        p_dit60 = np.concatenate(p_dit_list, axis=0)
        p_dir60 = evaluator.eval_subset(idx60, kn_final[idx60], batch_size=16)
    mse_dit60 = float(np.mean((p_dit60 - gt_pose[idx60]) ** 2))
    mse_dir60 = float(np.mean((p_dir60 - gt_pose[idx60]) ** 2))
    print(f"60f Direct-384 PoseNet MSE={mse_dir60:.8e} (sqrt={np.sqrt(10*mse_dir60):.6f}) | Full fast_dither PoseNet MSE={mse_dit60:.8e} (sqrt={np.sqrt(10*mse_dit60):.6f})", flush=True)

    # Running score tally (gt_seg + active_renderer + omega_carrier)
    tcm_b = (WORK / "gt_seg_all.tcm").stat().st_size
    ren_b = (WORK / "active_renderer.bin").stat().st_size
    car_b = len(best_blob)
    pred_mm = np.memmap(WORK / "seg_pred_gt_600.u8", mode="r", dtype=np.uint8, shape=(600, 384, 512))
    seg_err_600 = float((pred_mm[:] != gt_seg).mean())
    tot_bytes = 16 + tcm_b + ren_b + car_b  # ~16B container overhead
    tot_score = 100.0 * seg_err_600 + np.sqrt(10.0 * best_mse) + 25.0 * tot_bytes / 37545489.0
    print("\n================ PHASE 2 RUNNING SCORE TALLY ================", flush=True)
    print(f"  Tokens (gt_seg plain TCM): {tcm_b:,} B (25*rate={25*tcm_b/37545489:.6f})", flush=True)
    print(f"  Renderer (active_renderer): {ren_b:,} B (25*rate={25*ren_b/37545489:.6f})", flush=True)
    print(f"  Carrier (omega_carrier):    {car_b:,} B (25*rate={25*car_b/37545489:.6f})", flush=True)
    print(f"  SegNet_600 (gt_seg):        {seg_err_600:.8f} (100*seg={100*seg_err_600:.6f})", flush=True)
    print(f"  PoseNet_600 (omega_carrier):{best_mse:.8e} (sqrt={np.sqrt(10*best_mse):.6f})", flush=True)
    print(f"  PRE-RDO / PRE-TCM_V2 TOTAL: {tot_score:.6f} (vs #1 PR158 = 0.088296!)", flush=True)


if __name__ == "__main__":
    main()
