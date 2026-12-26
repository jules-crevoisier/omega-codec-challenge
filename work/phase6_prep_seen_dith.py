#!/usr/bin/env python3
import argparse
import os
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

from modules import DistortionNet, posenet_sd_path, segnet_sd_path
from phase3_rdo_probe24 import H, W, load_active_renderer
from phase5a_compress_carrier import fast_dither_mode
from phase5a_fit_sparse_carrier import atomic_save_npy


def open_f32_memmap(path: Path, shape: tuple[int, ...]) -> np.memmap:
    expected = int(np.prod(shape)) * 4
    mode = "r+" if path.exists() and path.stat().st_size == expected else "w+"
    return np.memmap(path, mode=mode, dtype=np.float32, shape=shape)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", type=int, required=True)
    ap.add_argument("--end", type=int, required=True)
    args = ap.parse_args()

    start, end = args.start, args.end
    assert 0 <= start < end <= 600
    torch.set_num_threads(2)
    t0 = time.time()

    tok_p3c = np.load(WORK / "tok_p3c_600.npy")
    pred_p3c = np.load(WORK / "pred_p3c_600.npy")
    gt_seg = np.load(WORK / "gt_seg.npy")

    seen_mm = open_f32_memmap(WORK / "seen_p3c_dith_600.f32", (600, 3, H, W))
    pred_dith_path = WORK / "pred_p3c_dith_600.npy"
    if pred_dith_path.exists():
        pred_dith_all = np.load(pred_dith_path)
    else:
        pred_dith_all = np.zeros((600, H, W), dtype=np.uint8)
        atomic_save_npy(pred_dith_path, pred_dith_all)

    ren = load_active_renderer().to(memory_format=torch.channels_last).eval()
    for p in ren.parameters():
        p.requires_grad_(False)

    net = DistortionNet().eval()
    net.load_state_dicts(posenet_sd_path, segnet_sd_path, torch.device("cpu"))
    segnet = net.segnet.eval()  # exact NCHW path matching evaluate.py
    for p in segnet.parameters():
        p.requires_grad_(False)

    print(f"Prep seen_p3c_dith [{start}:{end}] starting...", flush=True)
    with torch.inference_mode():
        for b_s in range(start, end, 2):
            b_e = min(b_s + 2, end)
            tok_b = torch.from_numpy(tok_p3c[b_s:b_e]).long()
            idx_b = torch.arange(b_s, b_e, dtype=torch.long)
            sem = ren(tok_b, idx_b).clamp(0.0, 255.0).contiguous()
            m_u8 = fast_dither_mode(sem, mode="nearest", etol=0.004)
            seen = F.interpolate(m_u8.float(), size=(H, W), mode="bilinear")
            seen_mm[b_s:b_e] = seen.numpy()
            if (b_e - start) % 40 == 0 or b_e == end:
                print(f"  dithered {b_e - start}/{end - start} ({time.time() - t0:.1f}s)", flush=True)

        seen_mm.flush()

        pred_chunk = np.empty((end - start, H, W), dtype=np.uint8)
        for b_s in range(start, end, 8):
            b_e = min(b_s + 8, end)
            seen_b = torch.from_numpy(np.array(seen_mm[b_s:b_e], dtype=np.float32, copy=True))
            logits = segnet(seen_b)
            pred_chunk[b_s - start : b_e - start] = logits.argmax(dim=1).numpy().astype(np.uint8)

    pred_dith_all[start:end] = pred_chunk
    atomic_save_npy(pred_dith_path, pred_dith_all)

    wrong_chunk = int((pred_chunk != gt_seg[start:end]).sum())
    diff_chunk = int((pred_chunk != pred_p3c[start:end]).sum())
    print(
        f"Chunk [{start}:{end}] DONE in {time.time() - t0:.1f}s: "
        f"wrong_chunk={wrong_chunk:,}, diff_vs_pred_p3c={diff_chunk:,}",
        flush=True,
    )

    if end == 600:
        wrong_600 = int((pred_dith_all != gt_seg).sum())
        diff_600 = int((pred_dith_all != pred_p3c).sum())
        seg_err_600 = wrong_600 / float(gt_seg.size)
        print(
            f"\n=== FULL 600f SegNet Dither Parity ===\n"
            f"  wrong_600={wrong_600:,} px (vs pred_p3c_600 diff={diff_600:,} px)\n"
            f"  seg_err_600={seg_err_600:.8f} (100*seg={100.0 * seg_err_600:.6f})",
            flush=True,
        )


if __name__ == "__main__":
    main()
