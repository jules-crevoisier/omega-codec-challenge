#!/usr/bin/env python3
import argparse
import copy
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
from omega_render import Models, ArithEncoder, _int
from omega_carrier_v2 import encode_carrier_v2, decode_carrier_v2, selftest as carrier_v2_selftest
from phase2_fit_carrier import FastPoseEval
from phase3_rdo_probe24 import load_active_renderer

dither_lib = ctypes.CDLL(str(WORK / "fast_dither.so"))
dither_lib.dither_full_u8.argtypes = [
    ctypes.POINTER(ctypes.c_float),
    ctypes.POINTER(ctypes.c_uint8),
    ctypes.c_int,
    ctypes.c_float,
    ctypes.c_float,
]
dither_lib.dither_full_u8.restype = None


class FastPoseEvalCL:
    def __init__(self, net, sem_mm, tok_rdo: np.ndarray):
        self.preprocess_fn = net.posenet.preprocess_input
        self.posenet_cl = copy.deepcopy(net.posenet).to(memory_format=torch.channels_last).eval()
        for p in self.posenet_cl.parameters():
            p.requires_grad_(False)
        self.sem_mm = sem_mm
        self.tok_rdo = tok_rdo

    @torch.inference_mode()
    def eval_subset(self, indices: np.ndarray, knobs_sub: np.ndarray, batch_size: int = 4) -> np.ndarray:
        N = len(indices)
        out = np.empty((N, 6), dtype=np.float32)
        for s in range(0, N, batch_size):
            e = min(s + batch_size, N)
            idx = indices[s:e]
            sem_b = torch.from_numpy(np.asarray(self.sem_mm[idx], dtype=np.float32)).clamp(0.0, 255.0)
            tok_b = torch.from_numpy(self.tok_rdo[idx]).long()
            kn_b = torch.from_numpy(knobs_sub[s:e].astype(np.float32))
            sl_b = dz_motion.slave(sem_b, tok_b, kn_b).clamp(0.0, 255.0)
            pair = torch.stack([sl_b, sem_b], dim=1)
            yuv = self.preprocess_fn(pair).to(memory_format=torch.channels_last)
            out[s:e] = self.posenet_cl(yuv)["pose"][..., :6].numpy()
        return out


def fast_dither_mode(T: torch.Tensor, mode: str = "bicubic", etol: float = 0.004) -> torch.Tensor:
    Tc = T.clamp(0.0, 255.0).contiguous()
    if mode == "nearest":
        out = F.interpolate(Tc, size=(874, 1164), mode="nearest").clamp(0.0, 255.0).round().to(torch.uint8).contiguous()
    else:
        out = F.interpolate(Tc, size=(874, 1164), mode=mode, align_corners=False).clamp(0.0, 255.0).round().to(torch.uint8).contiguous()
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


def _exact_col_bits(qk: np.ndarray, k: int, a1: int, a2: int) -> int:
    c = ArithEncoder()
    m = Models()
    ctx = (f"k{k}",)
    N = len(qk)
    for t in range(N):
        q1 = int(qk[t - 1]) if t >= 1 else 0
        q2 = int(qk[t - 2]) if t >= 2 else 0
        pred = (a1 * q1 + a2 * q2) >> 3
        _int(c, m, ctx, int(qk[t]) - pred)
    return len(c.finish())


def fit_best_ar(x_opt: np.ndarray, mean6: np.ndarray, step: np.ndarray) -> np.ndarray:
    N = x_opt.shape[0]
    ar = np.zeros((9, 2), dtype=np.int8)
    for k in range(6):
        sk = float(np.asarray(step[k], dtype="<f2").astype(np.float32))
        if sk <= 0.0:
            continue
        qk = np.round((x_opt[:, k] - float(mean6[k])) / sk).astype(np.int64)
        q1 = np.concatenate([np.zeros(1, dtype=np.int64), qk[:-1]])
        q2 = np.concatenate([np.zeros(2, dtype=np.int64), qk[:-2]])

        # Rank all AR(2) pairs quickly by L1 proxy, keep all AR(1) (a2==0, a1 in 0..8) + top 20 AR(2)
        cands = [(a1, 0) for a1 in range(0, 9)]
        scored = []
        for a1 in range(-4, 15):
            for a2 in range(-8, 9):
                if a2 == 0 and 0 <= a1 <= 8:
                    continue
                res = np.abs(qk - ((a1 * q1 + a2 * q2) >> 3))
                l1 = float(np.sum(np.log2(res + 1.0)))
                scored.append((l1, a1, a2))
        scored.sort(key=lambda z: z[0])
        for _, a1, a2 in scored[:20]:
            cands.append((a1, a2))

        best_b = 10**9
        best_pair = (0, 0)
        for a1, a2 in cands:
            b = _exact_col_bits(qk, k, a1, a2)
            if b < best_b:
                best_b = b
                best_pair = (a1, a2)
        ar[k, 0] = best_pair[0]
        ar[k, 1] = best_pair[1]
    return ar


def rdo_quantize_ar2(
    x_opt: np.ndarray,
    J: np.ndarray,
    mean9: np.ndarray,
    step9: np.ndarray,
    ar9x2: np.ndarray,
    lam_pose: float,
    r0: np.ndarray,
):
    N, K = x_opt.shape
    step_f16 = np.asarray(step9, dtype="<f2").astype(np.float32)
    q = np.zeros((N, K), dtype=np.int64)
    for k in range(K):
        if step_f16[k] > 0:
            q[:, k] = np.round((x_opt[:, k] - float(mean9[k])) / float(step_f16[k])).astype(np.int64)

    if lam_pose <= 0.0:
        dx = mean9[None, :] + q * step_f16[None, :] - x_opt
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
            dx = mean9 + qt * step_f16 - xt
            for k in range(K):
                sk = float(step_f16[k])
                if sk <= 0.0:
                    qt[k] = 0
                    continue
                a1 = int(ar9x2[k, 0])
                a2 = int(ar9x2[k, 1])
                q_m1 = int(q[t - 1, k]) if t >= 1 else 0
                q_m2 = int(q[t - 2, k]) if t >= 2 else 0
                pred = (a1 * q_m1 + a2 * q_m2) >> 3
                q_p1 = int(q[t + 1, k]) if t + 1 < N else None
                q_p2 = int(q[t + 2, k]) if t + 2 < N else None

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
                    if q_p1 is not None:
                        pred_1 = (a1 * v + a2 * q_m1) >> 3
                        bits += est_bits(q_p1 - pred_1)
                    if q_p2 is not None and a2 != 0:
                        pred_2 = (a1 * q_p1 + a2 * v) >> 3
                        bits += est_bits(q_p2 - pred_2)
                    cost = delta_mse + lam_pose * bits
                    if cost < best_cost:
                        best_cost = cost
                        best_v = v
                qt[k] = best_v
                dx = dx_other.copy()
                dx[k] += best_v * sk
            q[t] = qt

    dx = mean9[None, :] + q * step_f16[None, :] - x_opt
    quad_mse = float(np.mean(np.sum((r0 + np.einsum("tij,tj->ti", J, dx)) ** 2, axis=1) / 6.0))
    return q, quad_mse


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["all", "compress", "parity"], default="all")
    args = ap.parse_args()

    torch.set_num_threads(2)

    gt_seg = np.load(WORK / "gt_seg.npy")
    tok_rdo = np.load(WORK / "tok_rdo_600.npy")
    pred_rdo = np.load(WORK / "pred_rdo_600.npy")
    gt_pose = np.load(WORK / "gt_pose.npy")
    sem_mm = np.memmap(WORK / "sem_rdo_600.f16", mode="r", dtype=np.float16, shape=(600, 3, 384, 512))

    net = DistortionNet().eval()
    net.load_state_dicts(posenet_sd_path, segnet_sd_path, torch.device("cpu"))
    evaluator = FastPoseEval(net, sem_mm, tok_rdo)
    all_idx = np.arange(600, dtype=np.int64)

    if args.mode in ("all", "compress"):
        carrier_v2_selftest()
        evaluator_cl = FastPoseEvalCL(net, sem_mm, tok_rdo)

        x_opt = np.load(WORK / "knobs_rdo_sparse_600.npy").astype(np.float64)
        p_opt = np.load(WORK / "pose_p_rdo_600.npy").astype(np.float64)
        J = np.load(WORK / "pose_J_rdo_600.npy").astype(np.float64)
        r0 = p_opt - gt_pose.astype(np.float64)

        col_norms = np.sqrt(np.mean(np.sum(J ** 2, axis=1), axis=0))
        print("Mean Jacobian col norms:", [f"{v:.3f}" for v in col_norms], flush=True)

        mean6 = x_opt[:, :6].mean(axis=0).astype(np.float32)
        mean9 = np.zeros(9, dtype=np.float64)
        mean9[:6] = mean6.astype(np.float64)
        c_anchor = 2e-5 * col_norms[0]
        base_step = (c_anchor / np.maximum(col_norms, 1e-8)).astype(np.float32)

        # Project x_opt onto 6 knobs for pure 6-knob sweep (fast CL evaluation)
        x_6 = x_opt.copy()
        for t in range(600):
            if (x_opt[t, 6:9] != 0.0).any():
                J6 = J[t, :, :6]
                rhs = J[t, :, 6:9] @ x_opt[t, 6:9] - r0[t]
                dx6 = np.linalg.solve(J6.T @ J6 + 1e-2 * np.eye(6), J6.T @ rhs)
                x_6[t, :6] += np.clip(dx6, -0.25, 0.25)
                x_6[t, 6:9] = 0.0
        p_6 = evaluator_cl.eval_subset(all_idx, x_6, batch_size=4)
        r0_6 = (p_6 - gt_pose).astype(np.float64)
        mse_6 = float(np.mean(r0_6 ** 2))
        print(f"Pure 6-knob projection CL MSE = {mse_6:.8e} (sqrt(10*mse)={np.sqrt(10*mse_6):.6f})", flush=True)

        mean6_pure = x_6[:, :6].mean(axis=0).astype(np.float32)
        mean9_pure = np.zeros(9, dtype=np.float64)
        mean9_pure[:6] = mean6_pure.astype(np.float64)

        # Fit AR(2) on representative base step * 2.0
        ar9 = fit_best_ar(x_opt, mean6, base_step * 2.0)
        ar6 = fit_best_ar(x_6, mean6_pure, base_step * 2.0)
        print("Fitted AR9 (/8):", ar9.tolist(), flush=True)
        print("Fitted AR6 (/8):", ar6.tolist(), flush=True)

        q_scales = (0.5, 0.75, 1.25, 2.0, 3.5, 6.0, 10.0)
        lams = (0.0, 1e-9, 5e-9, 1e-8, 2.5e-8, 6e-8, 1.5e-7)
        cands = []
        # 9-knob sparse sweeps
        for m678 in (1.0, 2.0, 4.0, 8.0):
            for q_scale in q_scales:
                st_raw = base_step * q_scale
                st_raw[6:9] *= m678
                step9 = np.asarray(st_raw, dtype="<f2").astype(np.float32)
                for lam in lams:
                    q, qmse = rdo_quantize_ar2(x_opt, J, mean9, step9, ar9, lam, r0=r0)
                    blob = encode_carrier_v2(x_opt.astype(np.float32), mean6, step9, ar9, q=q)
                    est_sc = np.sqrt(10.0 * max(qmse, 1e-12)) + 25.0 * len(blob) / 37545489.0
                    nz678 = int((q[:, 6:9] != 0).sum())
                    cands.append((est_sc, f"9k_m{m678:.0f}_qs{q_scale}", lam, len(blob), qmse, nz678, blob))

        # Pure 6-knob sweeps (step[6:9] = 0 -> zero bits emitted for 6..8)
        for q_scale in q_scales:
            st_raw = base_step * q_scale
            st_raw[6:9] = 0.0
            step6 = np.asarray(st_raw, dtype="<f2").astype(np.float32)
            for lam in lams:
                q, qmse = rdo_quantize_ar2(x_6, J, mean9_pure, step6, ar6, lam, r0=r0_6)
                blob = encode_carrier_v2(x_6.astype(np.float32), mean6_pure, step6, ar6, q=q)
                est_sc = np.sqrt(10.0 * max(qmse, 1e-12)) + 25.0 * len(blob) / 37545489.0
                cands.append((est_sc, f"6k_qs{q_scale}", lam, len(blob), qmse, 0, blob))

        cands.sort(key=lambda z: z[0])
        print("\n=== Top 12 Quadratic R-D OC2 Carrier Candidates ===", flush=True)
        for est_sc, tag, lam, nb, qmse, nz678, _ in cands[:12]:
            print(f"  {tag:14s} lam={lam:7.1e}: bytes={nb:4d}, quad_mse={qmse:.3e}, nz678={nz678:4d}, est_contrib={est_sc:.6f}", flush=True)

        picked = []
        seen_b = []
        for row in cands:
            nb = row[3]
            if any(abs(nb - b) < 120 for b in seen_b):
                continue
            picked.append(row)
            seen_b.append(nb)
            if len(picked) == 5:
                break
        if len(picked) < 5:
            for row in cands:
                if row not in picked:
                    picked.append(row)
                    if len(picked) == 5:
                        break

        print("\n=== Screening Top 5 OC2 Candidates with Fast channels_last PoseNet ===", flush=True)
        screened = []
        for est_sc, tag, lam, nb, qmse, nz678, blob in picked:
            kn_dec = decode_carrier_v2(blob)
            p_cl = evaluator_cl.eval_subset(all_idx, kn_dec, batch_size=4)
            mse_cl = float(np.mean((p_cl - gt_pose) ** 2))
            sc_cl = np.sqrt(10.0 * mse_cl) + 25.0 * len(blob) / 37545489.0
            print(
                f"  CL    {tag:14s} lam={lam:7.1e}: bytes={len(blob):4d}, CL_MSE={mse_cl:.8e}, "
                f"sqrt(10*mse)={np.sqrt(10*mse_cl):.6f}, nz678={nz678:4d}, contrib={sc_cl:.6f}",
                flush=True,
            )
            screened.append((sc_cl, tag, lam, len(blob), mse_cl, nz678, blob))

        screened.sort(key=lambda z: z[0])
        top2 = screened[:2]
        print("\n=== Evaluating Top 2 OC2 Candidates on EXACT NCHW 600-Frame PoseNet ===", flush=True)
        best_sc, best_blob, best_mse, best_tag, best_nz678 = 1e9, None, None, None, 0
        for sc_cl, tag, lam, nb, mse_cl, nz678, blob in top2:
            kn_dec = decode_carrier_v2(blob)
            p_exact = evaluator.eval_subset(all_idx, kn_dec, batch_size=16)
            mse_exact = float(np.mean((p_exact - gt_pose) ** 2))
            sc_exact = np.sqrt(10.0 * mse_exact) + 25.0 * len(blob) / 37545489.0
            print(
                f"  EXACT {tag:14s} lam={lam:7.1e}: bytes={len(blob):4d}, PoseNet_MSE={mse_exact:.8e}, "
                f"sqrt(10*mse)={np.sqrt(10*mse_exact):.6f}, nz678={nz678:4d}, contrib={sc_exact:.6f}",
                flush=True,
            )
            if sc_exact < best_sc:
                best_sc, best_blob, best_mse, best_tag, best_nz678 = sc_exact, blob, mse_exact, tag, nz678

        (WORK / "omega_carrier_v2.bin").write_bytes(best_blob)
        kn_final = decode_carrier_v2(best_blob)
        np.save(WORK / "omega_carrier_v2_knobs.npy", kn_final)
        assert encode_carrier_v2(kn_final, np.frombuffer(best_blob[6:30], dtype="<f4"), np.frombuffer(best_blob[30:48], dtype="<f2"), np.frombuffer(best_blob[48:66], dtype=np.int8).reshape(9, 2)) == best_blob
        print(
            f"\nSaved omega_carrier_v2.bin ({best_tag}: {len(best_blob):,} B, nz678={best_nz678}/1800, "
            f"600f PoseNet MSE={best_mse:.8e}, contrib={best_sc:.6f})",
            flush=True,
        )

        # Complete Updated 600-Frame Running Score Tally
        tcm_best = WORK / "tok_rdo_600_bnn_best.tcm"
        tcm_path = tcm_best if tcm_best.exists() else (WORK / "tok_rdo_600_bnn1.tcm")
        tcm_b = tcm_path.stat().st_size
        ren_b = (WORK / "active_renderer.bin").stat().st_size
        car_b = len(best_blob)
        zip_ovh = 109  # 9 B FZ1-like container header + 100 B stored ZIP header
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
    else:
        kn_final = np.load(WORK / "omega_carrier_v2_knobs.npy")

    if args.mode in ("all", "parity"):
        # 60-frame full fast_dither PoseNet & SegNet parity check (bicubic vs nearest)
        print("\n=== 60-Frame Full fast_dither Parity Check (bicubic vs nearest) ===", flush=True)
        idx60 = np.arange(0, 600, 10, dtype=np.int64)
        segnet = net.segnet.eval().to(memory_format=torch.channels_last)
        p_dir60 = evaluator.eval_subset(idx60, kn_final[idx60], batch_size=16)
        mse_dir60 = float(np.mean((p_dir60 - gt_pose[idx60]) ** 2))
        print(f"  60f Direct-384 Reference MSE = {mse_dir60:.8e} (sqrt={np.sqrt(10*mse_dir60):.6f})", flush=True)

        with torch.inference_mode():
            ren = load_active_renderer().to(memory_format=torch.channels_last).eval()
            for mode_name in ("bicubic", "nearest"):
                t0 = time.time()
                p_list = []
                seg_w = 0
                seg_diff_saved = 0
                for s in range(0, 60, 10):
                    sub_idx = idx60[s : s + 10]
                    t_sub = torch.from_numpy(tok_rdo[sub_idx]).long()
                    i_sub = torch.from_numpy(sub_idx).long()
                    rgb_sub = ren(t_sub, i_sub).clamp(0.0, 255.0)
                    k_sub = torch.from_numpy(kn_final[sub_idx])
                    m_u8 = fast_dither_mode(rgb_sub, mode=mode_name, etol=0.004)
                    m_flt = m_u8.float()
                    seen_sub = F.interpolate(m_flt, size=(384, 512), mode="bilinear")
                    sl_f = dz_motion.slave(seen_sub, t_sub, k_sub).clamp(0.0, 255.0)
                    sl_u8 = fast_dither_mode(sl_f, mode=mode_name, etol=0.004).float()
                    p_sub = net.posenet(net.posenet.preprocess_input(torch.stack([sl_u8, m_flt], dim=1)))["pose"][..., :6].numpy()
                    p_list.append(p_sub)
                    # SegNet parity check on 874x1164 master -> 384x512 bilinear
                    seg_in = F.interpolate(m_flt, size=(384, 512), mode="bilinear").to(memory_format=torch.channels_last)
                    sp = segnet(seg_in).argmax(1).numpy()
                    seg_w += int((sp != gt_seg[sub_idx]).sum())
                    seg_diff_saved += int((sp != pred_rdo[sub_idx]).sum())
                elapsed = time.time() - t0
                p_mode = np.concatenate(p_list, axis=0)
                mse_mode = float(np.mean((p_mode - gt_pose[idx60]) ** 2))
                ratio = mse_mode / max(mse_dir60, 1e-18)
                print(
                    f"  60f fast_dither({mode_name:7s}, {elapsed:5.2f}s): PoseNet MSE={mse_mode:.8e} "
                    f"(sqrt={np.sqrt(10*mse_mode):.6f}, ratio_vs_dir={ratio:.3f}x) | "
                    f"SegNet wrong={seg_w} px, diff_vs_pred_rdo={seg_diff_saved} px",
                    flush=True,
                )


if __name__ == "__main__":
    main()
