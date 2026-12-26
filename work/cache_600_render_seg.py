#!/usr/bin/env python3
import argparse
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

import dz_render
from modules import DistortionNet, segnet_sd_path, posenet_sd_path
from omega_render import decode_renderer


def load_active_renderer():
    blob = (WORK / "active_renderer.bin").read_bytes()
    if blob[:3] == b"OR1":
        return decode_renderer(blob).eval(), len(blob), "omega"
    return dz_render.decode(blob).eval(), len(blob), "dz"


def open_mm(path: Path, dtype, shape):
    expected = int(np.prod(shape)) * np.dtype(dtype).itemsize
    mode = "r+" if path.exists() and path.stat().st_size == expected else "w+"
    return np.memmap(path, mode=mode, dtype=dtype, shape=shape)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--end", type=int, default=600)
    ap.add_argument("--summary", action="store_true")
    args = ap.parse_args()

    torch.set_num_threads(2)
    gt_seg = np.load(WORK / "gt_seg.npy")
    sem_mm = open_mm(WORK / "sem_gt_600.f16", np.float16, (600, 3, 384, 512))
    pred_mm = open_mm(WORK / "seg_pred_gt_600.u8", np.uint8, (600, 384, 512))
    marg_mm = open_mm(WORK / "seg_margin_gt_600.f16", np.float16, (600, 384, 512))

    if args.end > args.start:
        model, rbytes, rfmt = load_active_renderer()
        print(f"Loaded active_renderer.bin ({rbytes:,} B, fmt={rfmt}); caching [{args.start}:{args.end}]", flush=True)
        net = DistortionNet().eval()
        net.load_state_dicts(posenet_sd_path, segnet_sd_path, torch.device("cpu"))
        segnet = net.segnet.eval()

        t0 = time.time()
        with torch.inference_mode():
            for s in range(args.start, args.end, 6):
                e = min(s + 6, args.end)
                tb = torch.from_numpy(gt_seg[s:e]).long()
                rgb = model(tb, torch.arange(s, e, dtype=torch.long)).clamp(0.0, 255.0)
                logits = segnet(rgb)
                top2 = logits.topk(2, dim=1)
                pred = top2.indices[:, 0].numpy().astype(np.uint8)
                margin = (top2.values[:, 0] - top2.values[:, 1]).numpy().astype(np.float16)

                sem_mm[s:e] = rgb.numpy().astype(np.float16)
                pred_mm[s:e] = pred
                marg_mm[s:e] = margin
                if (e - args.start) % 60 == 0 or e == args.end:
                    el = time.time() - t0
                    done = e - args.start
                    err_chunk = (pred_mm[args.start:e] != gt_seg[args.start:e]).mean()
                    print(f"  cached {e}/{args.end} ({el:.1f}s, {el/done:.2f}s/f) | chunk_err={err_chunk:.8f}", flush=True)
        sem_mm.flush()
        pred_mm.flush()
        marg_mm.flush()

    if args.summary:
        err_per_f = (pred_mm[:] != gt_seg).sum(axis=(1, 2))
        tot_wrong = int(err_per_f.sum())
        seg_err = tot_wrong / gt_seg.size
        m = np.asarray(marg_mm[:], dtype=np.float32)
        print("\n=== FULL 600-FRAME CACHE SUMMARY ===", flush=True)
        print(f"600f SegNet(active_renderer(gt_seg)) err = {seg_err:.8f} ({tot_wrong:,} wrong px / {gt_seg.size:,})", flush=True)
        print(f"Per-frame errors: min={err_per_f.min()}, median={np.median(err_per_f):.1f}, max={err_per_f.max()}", flush=True)
        print(f"Margin quantiles: 0.1%={np.percentile(m, 0.1):.3f}, 1%={np.percentile(m, 1.0):.3f}, 5%={np.percentile(m, 5.0):.3f}, median={np.median(m):.3f}", flush=True)
        print(f"Fraction with margin < 1.0: {(m < 1.0).mean():.5f} | < 2.0: {(m < 2.0).mean():.5f}", flush=True)


if __name__ == "__main__":
    main()
