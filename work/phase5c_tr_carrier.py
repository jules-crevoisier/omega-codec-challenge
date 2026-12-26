#!/usr/bin/env python3
import argparse
import pickle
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

from modules import DistortionNet, posenet_sd_path, segnet_sd_path
from omega_carrier_v2 import decode_carrier_v2, encode_carrier_v2, selftest as carrier_v2_selftest
from phase2_fit_carrier import FastPoseEval
from phase5a_compress_carrier import FastPoseEvalCL, est_bits, fit_best_ar
from phase5a_fit_sparse_carrier import atomic_save_npy

PROFILES = [
    ("P0_dz", [4e-5, 1.0e-3, 1.0e-3, 1.0e-3, 1.0e-3, 1.0e-3, 1.5e-3, 1.5e-3, 1.5e-3]),
    ("P1_m065", [4e-5, 3.5e-4, 9.0e-4, 8.0e-4, 1.5e-3, 7.5e-4, 2.0e-3, 2.0e-3, 2.0e-3]),
    ("P2_m090", [5e-5, 4.5e-4, 1.3e-3, 1.1e-3, 2.2e-3, 1.0e-3, 2.8e-3, 2.8e-3, 2.8e-3]),
    ("P3_m120", [6e-5, 6.0e-4, 1.7e-3, 1.4e-3, 2.8e-3, 1.3e-3, 3.8e-3, 3.8e-3, 3.8e-3]),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=["all", "screen", "polish"], default="all")
    args = ap.parse_args()

    t0 = time.time()
    carrier_v2_selftest()
    torch.set_num_threads(2)

    x_l0 = np.load(WORK / "knobs_rdo_l0_600.npy").astype(np.float64)
    _p_l0 = np.load(WORK / "pose_p_rdo_l0_600.npy").astype(np.float64)
    J = np.load(WORK / "pose_J_rdo_l0_600.npy").astype(np.float64)
    gt_pose = np.load(WORK / "gt_pose.npy").astype(np.float64)
    gt_seg = np.load(WORK / "gt_seg.npy")
    tok_rdo = np.load(WORK / "tok_rdo_600.npy")
    pred_rdo = np.load(WORK / "pred_rdo_600.npy")
    sem_mm = np.memmap(WORK / "sem_rdo_600.f16", mode="r", dtype=np.float16, shape=(600, 3, 384, 512))

    net = DistortionNet().eval()
    net.load_state_dicts(posenet_sd_path, segnet_sd_path, torch.device("cpu"))
    evaluator = FastPoseEval(net, sem_mm, tok_rdo)
    evaluator_cl = FastPoseEvalCL(net, sem_mm, tok_rdo)
    all_idx = np.arange(600, dtype=np.int64)
    N = 600

    mean6 = x_l0[:, :6].mean(axis=0).astype(np.float32)
    mean9 = np.zeros(9, dtype=np.float32)
    mean9[:6] = mean6
    mean9_f64 = mean9.astype(np.float64)
    J0 = J[:, :, 0]
    J0_sq_damped = np.sum(J0 ** 2, axis=1) + 1e-4

    def kn_from_q(q_arr: np.ndarray, step_f16: np.ndarray) -> np.ndarray:
        return mean9[None, :] + q_arr.astype(np.float32) * step_f16[None, :]

    ckpt_path = WORK / "phase5c_screen.pkl"
    if args.phase in ("all", "screen"):
        # 1. Initial Direct-Round + 1D k[0] Linear Pre-Comp & Fast CL Screening across 4 profiles
        print("=== Screening 4 Trust-Region Profiles (Direct-Round + 1D k[0] Pre-Comp) ===", flush=True)
        screened = []
        for tag, st_raw in PROFILES:
            step_f16 = np.asarray(st_raw, dtype="<f2").astype(np.float32)
            step_f64 = step_f16.astype(np.float64)
            q = np.zeros((N, 9), dtype=np.int64)
            for k in range(9):
                if float(step_f16[k]) > 0.0:
                    q[:, k] = np.round((x_l0[:, k] - float(mean9_f64[k])) / float(step_f64[k])).astype(np.int64)

            dx18 = (mean9_f64[None, 1:] + q[:, 1:].astype(np.float64) * step_f64[None, 1:]) - x_l0[:, 1:]
            r_shift = np.einsum("tij,tj->ti", J[:, :, 1:], dx18)
            dx0 = -np.sum(J0 * r_shift, axis=1) / J0_sq_damped
            q[:, 0] = np.round((x_l0[:, 0] + np.clip(dx0, -0.05, 0.05) - float(mean9_f64[0])) / float(step_f64[0])).astype(np.int64)

            kn0 = kn_from_q(q, step_f16)
            ar9 = fit_best_ar(kn0, mean6, step_f16)
            blob0 = encode_carrier_v2(x_l0.astype(np.float32), mean6, step_f16, ar9, q=q)
            kn_dec = decode_carrier_v2(blob0)
            p_cl = evaluator_cl.eval_subset(all_idx, kn_dec, batch_size=4).astype(np.float64)
            mse_arr = np.mean((p_cl - gt_pose) ** 2, axis=1)
            mse_cl = float(mse_arr.mean())
            med_cl = float(np.median(mse_arr))
            sc_cl = float(np.sqrt(10.0 * mse_cl) + 25.0 * len(blob0) / 37545489.0)
            nz678 = int((q[:, 6:9] != 0).sum())
            print(
                f"  CL_INIT {tag:8s} ({time.time()-t0:5.1f}s): bytes={len(blob0):4d}, CL_MSE={mse_cl:.8e}, "
                f"median={med_cl:.3e}, sqrt(10*mse)={np.sqrt(10*mse_cl):.6f}, nz678={nz678:3d}, contrib={sc_cl:.6f}",
                flush=True,
            )
            screened.append((sc_cl, tag, step_f16, ar9, q, p_cl, len(blob0), mse_cl, nz678))

        screened.sort(key=lambda z: z[0])
        with open(ckpt_path, "wb") as f:
            pickle.dump(screened, f)
        print(f"Saved screening checkpoint to {ckpt_path} ({time.time()-t0:.1f}s)", flush=True)
        if args.phase == "screen":
            return
    else:
        with open(ckpt_path, "rb") as f:
            screened = pickle.load(f)
        print(f"Loaded screening checkpoint from {ckpt_path} (top={screened[0][1]}, contrib={screened[0][0]:.6f})", flush=True)

    top2 = screened[:2]

    def k0_newton_pass(q_cur, p_cur, mse_cur, step_f16: np.ndarray, cand_idx: np.ndarray):
        if len(cand_idx) == 0:
            return np.zeros(0, dtype=np.int64)
        r_nl = p_cur - gt_pose
        num = -np.sum(J0[cand_idx] * r_nl[cand_idx], axis=1)
        dq0 = np.clip(np.round((num / J0_sq_damped[cand_idx]) / float(step_f16[0])).astype(np.int64), -30, 30)
        nz = dq0 != 0
        if not nz.any():
            return np.zeros(0, dtype=np.int64)
        sub = cand_idx[nz]
        q_try = q_cur[sub].copy()
        q_try[:, 0] += dq0[nz]
        pt = evaluator_cl.eval_subset(sub, kn_from_q(q_try, step_f16), batch_size=4).astype(np.float64)
        mt = np.mean((pt - gt_pose[sub]) ** 2, axis=1)
        b = mt < mse_cur[sub]
        if b.any():
            w = sub[b]
            q_cur[w] = q_try[b]
            p_cur[w] = pt[b]
            mse_cur[w] = mt[b]
            return w
        return np.zeros(0, dtype=np.int64)

    # 2. Trust-Region Nonlinear Discrete Polish + Verified Nonlinear RDO on Top 2 Profiles
    print("\n=== Trust-Region Discrete Polish + Verified Nonlinear RDO on Top 2 Profiles ===", flush=True)
    polished = []
    for sc0, tag, step_f16, ar0, q_in, p_in, nb0, mse0, nz0 in top2:
        q_cur = q_in.copy()
        p_cur = p_in.copy()
        mse_cur = np.mean((p_cur - gt_pose) ** 2, axis=1)

        # Phase A: k[0] exact integer Newton (2 passes)
        for _ in range(2):
            k0_newton_pass(q_cur, p_cur, mse_cur, step_f16, np.where(mse_cur > 1.5e-8)[0])
        print(f"  [{tag}] after Phase A k[0] ({time.time()-t0:.1f}s): MSE={mse_cur.mean():.4e}, med={np.median(mse_cur):.3e}", flush=True)

        # Phase B: Trust-Region +-1 discrete k[1..5] polish + k[0] Newton (3 passes)
        for _p in range(3):
            sub = np.where(mse_cur > 4e-8)[0]
            if len(sub) == 0:
                break
            r_nl = p_cur - gt_pose
            prop_idx = []
            prop_q = []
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
            pt = evaluator_cl.eval_subset(idx_arr, kn_from_q(q_arr, step_f16), batch_size=4).astype(np.float64)
            mt = np.mean((pt - gt_pose[idx_arr]) ** 2, axis=1)
            b = mt < mse_cur[idx_arr]
            if b.any():
                w = idx_arr[b]
                q_cur[w] = q_arr[b]
                p_cur[w] = pt[b]
                mse_cur[w] = mt[b]
                k0_newton_pass(q_cur, p_cur, mse_cur, step_f16, w)
        print(f"  [{tag}] after Phase B TR+-1 ({time.time()-t0:.1f}s): MSE={mse_cur.mean():.4e}, med={np.median(mse_cur):.3e}", flush=True)

        # Phase C: Verified Nonlinear RDO Rate-Saving Snaps
        ar9 = fit_best_ar(kn_from_q(q_cur, step_f16), mean6, step_f16)
        r_nl = p_cur - gt_pose

        # C1: Tail zero-snap for k in (8, 7, 6)
        c1_acc = 0
        for k in (8, 7, 6):
            cand_t = np.where((q_cur[:, k] != 0) & (np.abs(q_cur[:, k]) <= 3))[0]
            if len(cand_t) == 0:
                continue
            q_prop = []
            for t in cand_t:
                qt = q_cur[t].copy()
                r_after_z = r_nl[t] - J[t, :, k] * (float(q_cur[t, k]) * float(step_f16[k]))
                dq0 = int(np.clip(np.round(-(J0[t] @ r_after_z) / J0_sq_damped[t] / float(step_f16[0])), -20, 20))
                qt[k] = 0
                qt[0] += dq0
                q_prop.append(qt)
            q_arr = np.array(q_prop, dtype=np.int64)
            pt = evaluator_cl.eval_subset(cand_t, kn_from_q(q_arr, step_f16), batch_size=4).astype(np.float64)
            mt = np.mean((pt - gt_pose[cand_t]) ** 2, axis=1)
            for pos, t in enumerate(cand_t):
                dmse = float(mt[pos] - mse_cur[t])
                if dmse < 2.0e-8 * est_bits(int(q_cur[t, k])):
                    q_cur[t] = q_arr[pos]
                    p_cur[t] = pt[pos]
                    mse_cur[t] = float(mt[pos])
                    r_nl[t] = p_cur[t] - gt_pose[t]
                    c1_acc += 1

        # C2: Checkerboard AR(2) predictor snap for k in (4, 2, 3, 5, 1)
        c2_acc = 0
        for k in (4, 2, 3, 5, 1):
            a1, a2 = int(ar9[k, 0]), int(ar9[k, 1])
            sk = float(step_f16[k])
            for parity in (0, 1):
                cand_t = []
                cand_q = []
                for t in range(parity, N, 2):
                    q_m1 = int(q_cur[t - 1, k]) if t >= 1 else 0
                    q_m2 = int(q_cur[t - 2, k]) if t >= 2 else 0
                    pred_t = (a1 * q_m1 + a2 * q_m2) >> 3
                    q0_v = int(q_cur[t, k])
                    if abs(q0_v - pred_t) != 1:
                        continue
                    # Bit cost check including t+1 predictor shift (only direct AR(1) nbr + check AR(2) nbr t+2 if a2 != 0)
                    b_old = est_bits(q0_v - pred_t)
                    b_new = est_bits(0)
                    if t + 1 < N:
                        pred_1_old = (a1 * q0_v + a2 * q_m1) >> 3
                        pred_1_new = (a1 * pred_t + a2 * q_m1) >> 3
                        b_old += est_bits(int(q_cur[t + 1, k]) - pred_1_old)
                        b_new += est_bits(int(q_cur[t + 1, k]) - pred_1_new)
                    if t + 2 < N and a2 != 0:
                        q_p1 = int(q_cur[t + 1, k])
                        pred_2_old = (a1 * q_p1 + a2 * q0_v) >> 3
                        pred_2_new = (a1 * q_p1 + a2 * pred_t) >> 3
                        b_old += est_bits(int(q_cur[t + 2, k]) - pred_2_old)
                        b_new += est_bits(int(q_cur[t + 2, k]) - pred_2_new)
                    if b_new >= b_old:
                        continue
                    # Fast linear filter after 1D k[0] comp
                    r_shift = r_nl[t] + J[t, :, k] * (float(pred_t - q0_v) * sk)
                    dq0 = int(np.clip(np.round(-(J0[t] @ r_shift) / J0_sq_damped[t] / float(step_f16[0])), -20, 20))
                    r_after = r_shift + J0[t] * (float(dq0) * float(step_f16[0]))
                    est_dmse = float(np.mean(r_after ** 2)) - float(mse_cur[t])
                    if est_dmse < 1.2e-7:
                        qt = q_cur[t].copy()
                        qt[k] = pred_t
                        qt[0] += dq0
                        cand_t.append(t)
                        cand_q.append(qt)
                if len(cand_t) > 0:
                    idx_arr = np.array(cand_t, dtype=np.int64)
                    q_arr = np.array(cand_q, dtype=np.int64)
                    pt = evaluator_cl.eval_subset(idx_arr, kn_from_q(q_arr, step_f16), batch_size=4).astype(np.float64)
                    mt = np.mean((pt - gt_pose[idx_arr]) ** 2, axis=1)
                    for pos, t in enumerate(cand_t):
                        if float(mt[pos] - mse_cur[t]) < 5.5e-8:
                            q_cur[t] = q_arr[pos]
                            p_cur[t] = pt[pos]
                            mse_cur[t] = float(mt[pos])
                            r_nl[t] = p_cur[t] - gt_pose[t]
                            c2_acc += 1

        ar9 = fit_best_ar(kn_from_q(q_cur, step_f16), mean6, step_f16)
        blob_pol = encode_carrier_v2(x_l0.astype(np.float32), mean6, step_f16, ar9, q=q_cur)
        mse_pol = float(mse_cur.mean())
        med_pol = float(np.median(mse_cur))
        nz_pol = int((q_cur[:, 6:9] != 0).sum())
        sc_pol = float(np.sqrt(10.0 * mse_pol) + 25.0 * len(blob_pol) / 37545489.0)
        print(
            f"  POLISH {tag:8s} ({time.time()-t0:5.1f}s, C1={c1_acc}, C2={c2_acc}): "
            f"{nb0}B -> {len(blob_pol)}B | CL_MSE {mse0:.3e} -> {mse_pol:.3e} (med={med_pol:.3e}) | "
            f"nz678 {nz0} -> {nz_pol} | contrib_cl {sc0:.6f} -> {sc_pol:.6f}",
            flush=True,
        )
        polished.append((sc_pol, tag, nz_pol, blob_pol))

    polished.sort(key=lambda z: z[0])
    _, best_tag, best_nz678, best_blob = polished[0]

    print("\n=== Verifying Winner on EXACT NCHW 600-Frame PoseNet ===", flush=True)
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
    mse_arr_exact = np.mean((p_exact - gt_pose) ** 2, axis=1)
    best_mse = float(mse_arr_exact.mean())
    best_sc = float(np.sqrt(10.0 * best_mse) + 25.0 * len(best_blob) / 37545489.0)

    (WORK / "omega_carrier_v2.bin").write_bytes(best_blob)
    atomic_save_npy(WORK / "omega_carrier_v2_knobs.npy", kn_final.astype(np.float32))
    print(
        f"Saved omega_carrier_v2.bin ({best_tag}: {len(best_blob):,} B, nz678={best_nz678}/1800, "
        f"EXACT NCHW MSE={best_mse:.8e}, median={np.median(mse_arr_exact):.3e}, "
        f"sqrt={np.sqrt(10*best_mse):.6f}, contrib={best_sc:.6f}) in {time.time()-t0:.1f}s",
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


if __name__ == "__main__":
    main()
