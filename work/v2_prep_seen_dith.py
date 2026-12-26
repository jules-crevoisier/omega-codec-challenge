#!/usr/bin/env python3
from __future__ import annotations

import argparse
import os
import shutil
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

import dz_render
from modules import DistortionNet, posenet_sd_path, segnet_sd_path
from phase5a_compress_carrier import fast_dither_mode
from phase5a_fit_sparse_carrier import atomic_save_npy

H, W = 384, 512


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", type=int, required=True)
    ap.add_argument("--end", type=int, required=True)
    args = ap.parse_args()

    S, E = args.start, args.end
    assert 0 <= S < E <= 600
    torch.set_num_threads(2)
    t0 = time.time()

    seen_v2_p = WORK / "seen_v2_dith_600.f32"
    pred_v2_p = WORK / "pred_v2_dith_600.npy"
    if not seen_v2_p.exists():
        print("Copying seen_p3c_dith_600.f32 -> seen_v2_dith_600.f32 ...", flush=True)
        shutil.copyfile(WORK / "seen_p3c_dith_600.f32", seen_v2_p)
    if not pred_v2_p.exists():
        shutil.copyfile(WORK / "pred_p3c_dith_600.npy", pred_v2_p)

    tok_p3c = np.load(WORK / "tok_p3c_600.npy")
    tok_v2 = np.load(WORK / "tok_v2_600.npy")
    gt_seg = np.load(WORK / "gt_seg.npy")
    pred_dith_all = np.load(pred_v2_p)
    seen_mm = np.memmap(seen_v2_p, mode="r+", dtype=np.float32, shape=(600, 3, H, W))

    mod_fis = np.array([f for f in range(S, E) if (tok_v2[f] != tok_p3c[f]).any()], dtype=np.int64)
    print(f"=== Prep seen_v2_dith [{S}:{E}]: {len(mod_fis)}/{E-S} modified frames ===", flush=True)

    if len(mod_fis) > 0:
        ren = dz_render.decode((WORK / "renderer157.bin").read_bytes()).eval().to(memory_format=torch.channels_last)
        for p in ren.parameters():
            p.requires_grad_(False)
        net = DistortionNet().eval()
        net.load_state_dicts(posenet_sd_path, segnet_sd_path, torch.device("cpu"))
        segnet = net.segnet.eval()  # exact NCHW path matching evaluate.py
        for p in segnet.parameters():
            p.requires_grad_(False)

        with torch.inference_mode():
            for bs in range(0, len(mod_fis), 2):
                be = min(bs + 2, len(mod_fis))
                sub = mod_fis[bs:be]
                tok_b = torch.from_numpy(tok_v2[sub]).long()
                idx_b = torch.from_numpy(sub).long()
                sem = ren(tok_b, idx_b).clamp(0.0, 255.0).contiguous()
                m_u8 = fast_dither_mode(sem, mode="nearest", etol=0.004)
                seen = F.interpolate(m_u8.float(), size=(H, W), mode="bilinear")
                seen_mm[sub] = seen.numpy()
                if be % 40 == 0 or be == len(mod_fis):
                    print(f"  dithered {be}/{len(mod_fis)} ({time.time()-t0:.1f}s)", flush=True)
            seen_mm.flush()

            for bs in range(0, len(mod_fis), 8):
                be = min(bs + 8, len(mod_fis))
                sub = mod_fis[bs:be]
                seen_b = torch.from_numpy(np.array(seen_mm[sub], dtype=np.float32, copy=True))
                logits = segnet(seen_b)
                pred_dith_all[sub] = logits.argmax(dim=1).numpy().astype(np.uint8)

        atomic_save_npy(pred_v2_p, pred_dith_all)

    w_chunk = int((pred_dith_all[S:E] != gt_seg[S:E]).sum())
    print(f"Chunk [{S}:{E}] DONE in {time.time()-t0:.1f}s | wrong_chunk={w_chunk:,}", flush=True)

    if E == 600:
        wrong_600 = int((pred_dith_all != gt_seg).sum())
        seg_err = wrong_600 / float(gt_seg.size)
        print(
            f"\n=== FULL 600f SegNet Dither Parity (v2) ===\n"
            f"  wrong_v2_dith={wrong_600:,} px\n"
            f"  seg_err_v2={seg_err:.8f} (100*seg={100.0*seg_err:.6f})",
            flush=True,
        )


if __name__ == "__main__":
    main()
