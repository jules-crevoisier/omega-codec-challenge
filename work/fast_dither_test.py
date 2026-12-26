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
sys.path.insert(0, str(REPO / "work/ref_pr158"))
import dz_render, dz_dither

lib = ctypes.CDLL(str(WORK / "fast_dither.so"))
lib.dither_full_u8.argtypes = [
    ctypes.POINTER(ctypes.c_float),
    ctypes.POINTER(ctypes.c_uint8),
    ctypes.c_int,
    ctypes.c_float,
    ctypes.c_float,
]
lib.dither_full_u8.restype = None

def fast_dither(T: torch.Tensor, early_tol: float = 0.004) -> tuple:
    T_clamped = T.clamp(0.0, 255.0).contiguous()
    t0 = time.time()
    out = F.interpolate(T_clamped, size=(874, 1164), mode="bicubic", align_corners=False).clamp(0.0, 255.0).round().to(torch.uint8).contiguous()
    t_bic = time.time() - t0
    t1 = time.time()
    lib.dither_full_u8(
        ctypes.cast(T_clamped.data_ptr(), ctypes.POINTER(ctypes.c_float)),
        ctypes.cast(out.data_ptr(), ctypes.POINTER(ctypes.c_uint8)),
        T_clamped.shape[0],
        ctypes.c_float(0.004),
        ctypes.c_float(early_tol),
    )
    t_c = time.time() - t1
    return out, t_bic, t_c

def main():
    sem = dz_render.decode((WORK / "renderer157.bin").read_bytes()).eval()
    gt_seg = np.load(WORK / "gt_seg.npy")[:2]
    with torch.no_grad():
        T = sem(torch.from_numpy(gt_seg).long(), torch.arange(2))
    ref_dither = dz_dither.Dither("cpu")
    t0 = time.time()
    ref_out = ref_dither.full(T)
    t_ref = time.time() - t0
    ref_rec = F.interpolate(ref_out.float(), size=(384, 512), mode="bilinear", align_corners=False)
    ref_diff = (ref_rec - T.clamp(0.0, 255.0)).abs()
    print(f"dz_dither.py (2 frames): {t_ref:.3f}s ({t_ref/2:.3f}s/f), max_err={ref_diff.max().item():.6f}, mean_err={ref_diff.mean().item():.6f}, >0.004 frac={(ref_diff>0.004).float().mean().item():.5f}", flush=True)

    for etol in (-1.0, 0.004, 0.002):
        out, t_bic, t_c = fast_dither(T, early_tol=etol)
        rec = F.interpolate(out.float(), size=(384, 1164 if False else 512), mode="bilinear", align_corners=False)
        diff = (rec - T.clamp(0.0, 255.0)).abs()
        diff_px = int((out != ref_out).sum().item())
        rec_diff_vs_ref = (rec - ref_rec).abs().max().item()
        print(f"fast_dither (early_tol={etol}, 2f): bic={t_bic:.3f}s, C={t_c:.3f}s ({(t_bic+t_c)/2:.4f}s/f), max_err={diff.max().item():.6f}, mean_err={diff.mean().item():.6f}, diff_bytes={diff_px}, max_rec_diff_vs_ref={rec_diff_vs_ref:.6f}", flush=True)
        assert diff.max().item() <= ref_diff.max().item() + 0.005

if __name__ == "__main__":
    main()
