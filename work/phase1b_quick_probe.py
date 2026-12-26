#!/usr/bin/env python3
import ctypes
import shutil
import struct
import subprocess
import sys
import time
from pathlib import Path
import brotli
import einops
import numpy as np
import torch
import torch.nn.functional as F

REPO = Path(__file__).resolve().parent.parent
WORK = REPO / "work"
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(WORK))
sys.path.insert(0, str(REPO / "work/ref_pr158"))

import dz_render, dz_motion
from frame_utils import rgb_to_yuv6
from modules import DistortionNet, segnet_sd_path, posenet_sd_path
from omega_render import OmegaRenderer, encode_renderer, decode_renderer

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


def eval_seg(model, segnet, gt_seg: np.ndarray, idx: np.ndarray, bs: int = 4):
    model.eval()
    tok = torch.from_numpy(gt_seg[idx]).long()
    wrong = 0
    with torch.inference_mode():
        for i in range(0, len(idx), bs):
            tb = tok[i:i + bs]
            pred = segnet(model(tb, torch.zeros(tb.shape[0], dtype=torch.long))).argmax(dim=1)
            wrong += int((pred != tb).sum().item())
    return wrong / tok.numel(), wrong


def main():
    torch.set_num_threads(2)
    gt_seg = np.load(WORK / "gt_seg.npy")
    knobs = dz_motion.decode_blob((WORK / "carrier157.bin").read_bytes())
    net = DistortionNet().eval()
    net.load_state_dicts(posenet_sd_path, segnet_sd_path, torch.device("cpu"))
    segnet = net.segnet.eval()

    # === (a) Post-training deadzone / quantization sweep on renderer157 ===
    print("=== Probe (a): Post-training Deadzone & Quantization Sweep on renderer157 ===", flush=True)
    rblob = (WORK / "renderer157.bin").read_bytes()
    sem157 = dz_render.decode(rblob).eval()
    m64 = OmegaRenderer(width=64, dilations=(1, 1, 2, 4), hk=3, pw_groups=1, use_norm=True).eval()
    m64.load_state_dict(sem157.state_dict(), strict=True)

    width, hk, fdim, nd = struct.unpack_from("<BBBB", rblob)
    shapes = dz_render.shapes_of(sem157)
    steps157 = np.frombuffer(rblob[4 + nd:4 + nd + 2 * len(shapes)], dtype="<f2").astype(np.float32)
    names = [n for n, _ in m64.named_parameters()]
    q157 = {
        n: np.round(p.detach().numpy() / float(steps157[i])).astype(np.int64)
        for i, (n, p) in enumerate(m64.named_parameters())
    }
    raw_q_bytes = b"".join(q157[n].astype(np.int16).tobytes() for n in names)
    br_bytes = len(brotli.compress(raw_q_bytes, quality=11))
    print(f"renderer157.bin: {len(rblob):,} B | brotli(q_i16)={br_bytes:,} B", flush=True)

    idx12 = np.arange(0, 600, 50)
    idx30 = np.arange(0, 600, 20)
    base_err12, base_w12 = eval_seg(sem157, segnet, gt_seg, idx12)
    base_rd12 = 100.0 * base_err12 + 25.0 * len(rblob) / 37545489.0
    print(f"Baseline renderer157 idx12: bytes={len(rblob):5d}, err12={base_err12:.8f} ({base_w12} px), rd12={base_rd12:.6f}", flush=True)

    cands = []
    # Deadzone |q| <= 1 on pw.weight + step multipliers
    for dz_thr in (0, 1):
        for pw_mult in (1.0, 1.25, 1.5, 1.8):
            if dz_thr == 1 and pw_mult != 1.0:
                continue
            steps_test = steps157.copy()
            q_test = {}
            for i, n in enumerate(names):
                if "pw.weight" in n:
                    if dz_thr == 1:
                        qt = q157[n].copy()
                        qt[np.abs(qt) <= 1] = 0
                        q_test[n] = qt
                    else:
                        steps_test[i] = float(np.float16(steps157[i] * pw_mult).astype(np.float32))
                        q_test[n] = np.round(m64.state_dict()[n].numpy() / steps_test[i]).astype(np.int64)
                else:
                    q_test[n] = q157[n]
            blob = encode_renderer(m64, steps_test, q_dict=q_test)
            mq = decode_renderer(blob)
            err12, w12 = eval_seg(mq, segnet, gt_seg, idx12)
            rd12 = 100.0 * err12 + 25.0 * len(blob) / 37545489.0
            nz = sum(int((v != 0).sum()) for v in q_test.values())
            print(f"  dz={dz_thr} pw_mult={pw_mult:.2f}: bytes={len(blob):5d}, nz={nz:5d}/22083, err12={err12:.8f} ({w12:3d} px), rd12={rd12:.6f}", flush=True)
            cands.append((rd12, f"dz={dz_thr},pw={pw_mult}", blob))

    cands.sort(key=lambda x: x[0])
    # Evaluate baseline and best pruned candidate on idx30
    base_err30, base_w30 = eval_seg(sem157, segnet, gt_seg, idx30)
    base_rd30 = 100.0 * base_err30 + 25.0 * len(rblob) / 37545489.0
    print(f"idx30 baseline renderer157: bytes={len(rblob):,}, err30={base_err30:.8f} ({base_w30} px), rd30={base_rd30:.6f}", flush=True)

    best_tag, best_blob = cands[0][1], cands[0][2]
    mq_best = decode_renderer(best_blob)
    cand_err30, cand_w30 = eval_seg(mq_best, segnet, gt_seg, idx30)
    cand_rd30 = 100.0 * cand_err30 + 25.0 * len(best_blob) / 37545489.0
    print(f"idx30 best pruned ({best_tag}): bytes={len(best_blob):,}, err30={cand_err30:.8f} ({cand_w30} px), rd30={cand_rd30:.6f}", flush=True)

    if cand_rd30 < base_rd30:
        (WORK / "active_renderer.bin").write_bytes(best_blob)
        active_sem = mq_best
        print(f"-> Winner: pruned {best_tag} saved to work/active_renderer.bin ({len(best_blob):,} B)", flush=True)
    else:
        shutil.copy2(WORK / "renderer157.bin", WORK / "active_renderer.bin")
        active_sem = sem157
        print(f"-> Winner: baseline renderer157.bin copied to work/active_renderer.bin ({len(rblob):,} B)", flush=True)

    # === (b) Zero-Cost Renderer-Erased Pixel Probe on gt_seg[:12] ===
    print("\n=== Probe (b): Zero-Cost Renderer-Erased Pixel Probe on gt_seg[:12] ===", flush=True)
    gt12 = gt_seg[:12]
    with torch.inference_mode():
        t12 = torch.from_numpy(gt12).long()
        pred12 = segnet(active_sem(t12, torch.arange(12))).argmax(dim=1).numpy().astype(np.uint8)
    err_orig = int((pred12 != gt12).sum())

    # Matches 4-neighbor in pred12 or colocated pixel in pred12[t-1]
    pad = np.pad(pred12, ((0, 0), (1, 1), (1, 1)), mode="edge")
    nbr_match = (
        (pred12 == pad[:, 1:-1, :-2]) | (pred12 == pad[:, 1:-1, 2:]) |
        (pred12 == pad[:, :-2, 1:-1]) | (pred12 == pad[:, 2:, 1:-1])
    )
    prev_match = np.zeros_like(nbr_match)
    prev_match[1:] = (pred12[1:] == pred12[:-1])
    mask_erase = (pred12 != gt12) & (nbr_match | prev_match)
    tok_erased = np.where(mask_erase, pred12, gt12)
    with torch.inference_mode():
        pred_er = segnet(active_sem(torch.from_numpy(tok_erased).long(), torch.arange(12))).argmax(dim=1).numpy().astype(np.uint8)
    err_er = int((pred_er != gt12).sum())

    gt12.tofile(WORK / "gt12_probe.u8")
    tok_erased.tofile(WORK / "er12_probe.u8")
    params = (WORK / "ref_pr158/encoder_params.txt").read_text().split()
    subprocess.check_call([str(WORK / "tcm_cli"), "e", str(WORK / "gt12_probe.u8"), str(WORK / "gt12_probe.tcm"), *params], stderr=subprocess.DEVNULL)
    subprocess.check_call([str(WORK / "tcm_cli"), "e", str(WORK / "er12_probe.u8"), str(WORK / "er12_probe.tcm"), *params], stderr=subprocess.DEVNULL)
    sz_gt12 = (WORK / "gt12_probe.tcm").stat().st_size
    sz_er12 = (WORK / "er12_probe.tcm").stat().st_size
    print(f"gt_seg[:12]: SegNet errs={err_orig} px, TCM={sz_gt12:,} B", flush=True)
    print(f"tok_erased[:12]: erased={int(mask_erase.sum())} px, SegNet errs={err_er} px ({err_er-err_orig:+d}), TCM={sz_er12:,} B ({sz_er12-sz_gt12:+d} B)", flush=True)

    # === (c) Direct-384 vs fast_dither PoseNet Parity Check (10 frames) ===
    print("\n=== Probe (c): Direct-384 vs fast_dither PoseNet Parity Check (10 frames) ===", flush=True)
    idx10 = np.arange(0, 600, 60)
    with torch.inference_mode():
        t10 = torch.from_numpy(gt_seg[idx10]).long()
        k10 = torch.from_numpy(knobs[idx10])
        s10 = active_sem(t10, torch.from_numpy(idx10)).clamp(0.0, 255.0)
        sl384 = dz_motion.slave(s10, t10, k10).clamp(0.0, 255.0)
        pair384 = torch.stack([sl384, s10], dim=1)  # (10, 2, 3, 384, 512)
        yuv384 = einops.rearrange(rgb_to_yuv6(pair384.reshape(-1, 3, 384, 512)), "(b t) c h w -> b (t c) h w", b=10, t=2, c=6)
        p_direct = net.posenet(yuv384)["pose"][..., :6]

        for etol in (0.004, -1.0):
            m10 = fast_dither(s10, etol=etol).float()
            seen10 = F.interpolate(m10, size=(384, 512), mode="bilinear")
            sl10 = fast_dither(dz_motion.slave(seen10, t10, k10), etol=etol).float()
            p_dit = net.posenet(net.posenet.preprocess_input(torch.stack([sl10, m10], dim=1)))["pose"][..., :6]
            mse_diff = float((p_direct - p_dit).pow(2).mean().item())
            print(f"  Direct-384 vs fast_dither(etol={etol}) PoseNet MSE diff (10f): {mse_diff:.8e}", flush=True)


if __name__ == "__main__":
    main()
