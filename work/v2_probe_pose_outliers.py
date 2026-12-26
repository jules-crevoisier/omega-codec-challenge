#!/usr/bin/env python3
from __future__ import annotations

import copy
import sys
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
from omega_carrier_v2 import ArithEncoder, _code_seq, decode_carrier_v2


def per_knob_bits(blob: bytes) -> None:
    magic, N, K = blob[:3], int.from_bytes(blob[3:5], "little"), blob[5]
    o = 6
    mean6 = np.frombuffer(blob[o : o + 24], dtype="<f4")
    o += 24
    step_f32 = np.frombuffer(blob[o : o + 18], dtype="<f2").astype(np.float32)
    o += 18
    ar_i8 = np.frombuffer(blob[o : o + 18], dtype=np.int8).reshape(9, 2)
    o += 18
    print(f"OC2 blob: total={len(blob)} B (hdr={o} B, payload={len(blob)-o} B), mean6={np.round(mean6, 4).tolist()}")

    knobs = decode_carrier_v2(blob)
    mean9 = np.zeros(9, dtype=np.float32)
    mean9[:6] = mean6
    q = np.zeros((N, K), dtype=np.int64)
    for k in range(K):
        if float(step_f32[k]) > 0.0:
            q[:, k] = np.round((knobs[:, k] - float(mean9[k])) / float(step_f32[k])).astype(np.int64)

    # Encode each knob sequence separately via _code_seq to isolate exact byte usage per knob
    for k in range(K):
        sub_q = q[:, k : k + 1]
        sub_s = np.array([step_f32[k]], dtype=np.float32)
        sub_ar = ar_i8[k : k + 1]
        enc = ArithEncoder()
        _code_seq(enc, sub_q, sub_s, sub_ar, encode=True)
        b_k = len(enc.finish())
        nz = int((q[:, k] != 0).sum())
        maxq = int(np.abs(q[:, k]).max())
        stdq = float(q[:, k].std())
        print(
            f"  knob {k} ({dz_motion.KNOBS[k]:12s}): step={step_f32[k]:.5f} ar=({ar_i8[k,0]:+d},{ar_i8[k,1]:+d})/8 "
            f"nz={nz:3d}/600 max|q|={maxq:4d} std(q)={stdq:6.1f} exact_stream={b_k:4d} B"
        )


def main():
    blob = (WORK / "omega_carrier_p3c.bin").read_bytes()
    per_knob_bits(blob)

    gt_pose = np.load(WORK / "gt_pose.npy").astype(np.float64)
    p_cur = np.load(WORK / "pose_p_p3c_l0_600.npy").astype(np.float64)
    J = np.load(WORK / "pose_J_p3c_l0_600.npy").astype(np.float64)
    knobs_l0 = np.load(WORK / "knobs_p3c_l0_600.npy").astype(np.float64)
    knobs_q = decode_carrier_v2(blob).astype(np.float64)

    # Compare actual dithered runtime PoseNet predictions at exact knobs_q on top-10 worst frames!
    torch.set_num_threads(2)
    seen_mm = np.memmap(WORK / "seen_p3c_dith_600.f32", mode="r", dtype=np.float32, shape=(600, 3, 384, 512))
    tok_p3c = np.load(WORK / "tok_p3c_600.npy")
    from phase5a_compress_carrier import fast_dither_mode

    net = DistortionNet().eval()
    net.load_state_dicts(posenet_sd_path, segnet_sd_path, torch.device("cpu"))
    posenet_cl = copy.deepcopy(net.posenet).to(memory_format=torch.channels_last).eval()

    diff2_cached = np.mean((p_cur - gt_pose) ** 2, axis=1)
    check_idx = np.unique(np.concatenate([np.argsort(diff2_cached)[::-1][:10], [75, 139, 423, 424]]))
    with torch.inference_mode():
        seen_b = torch.from_numpy(np.array(seen_mm[check_idx], dtype=np.float32, copy=True))
        tok_b = torch.from_numpy(tok_p3c[check_idx]).long()
        sl_raw = dz_motion.slave(seen_b, tok_b, torch.from_numpy(knobs_q[check_idx].astype(np.float32))).clamp(0.0, 255.0)
        sl_u8 = fast_dither_mode(sl_raw, mode="nearest", etol=0.004)
        sl_seen = F.interpolate(sl_u8.float(), size=(384, 512), mode="bilinear")
        yuv = net.posenet.preprocess_input(torch.stack([sl_seen, seen_b], dim=1)).to(memory_format=torch.channels_last)
        pq = posenet_cl(yuv)["pose"][..., :6].numpy().astype(np.float64)

    print("\n=== Top outlier frames: exact quantized dith MSE & Jacobian diagnosis ===")
    for pos, f in enumerate(check_idx):
        res_q = pq[pos] - gt_pose[f]
        mse_q = float(np.mean(res_q ** 2))
        sv = np.linalg.svd(J[f], compute_uv=False)
        res_l0 = p_cur[f] - gt_pose[f]
        mse_l0 = float(np.mean(res_l0 ** 2))
        # What is min achievable linearized MSE with continuous knobs vs L0?
        dx_lstsq, *_ = np.linalg.lstsq(J[f], -res_l0, rcond=None)
        res_lin = res_l0 + J[f] @ dx_lstsq
        mse_lin = float(np.mean(res_lin ** 2))
        print(
            f"  f={f:3d}: cached_l0_mse={mse_l0:.3e} | exact_q_dith_mse={mse_q:.3e} | lin_sol_mse={mse_lin:.3e}\n"
            f"       res_q={np.round(res_q, 5).tolist()}\n"
            f"       J svd={np.round(sv, 4).tolist()} | knobs_q={np.round(knobs_q[f], 4).tolist()}"
        )


if __name__ == "__main__":
    main()
