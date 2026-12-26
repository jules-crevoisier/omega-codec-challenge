#!/usr/bin/env python3
import sys
import time
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

REPO = Path(__file__).resolve().parent.parent
WORK = REPO / "work"
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "work/ref_pr158"))

import dz_render
from modules import DistortionNet, segnet_sd_path, posenet_sd_path

def main():
    torch.set_num_threads(2)
    gt_seg = np.load(WORK / "gt_seg.npy")
    idx48 = np.linspace(0, 599, 48, dtype=int)
    sem = dz_render.decode((WORK / "renderer157.bin").read_bytes()).eval()

    out48 = np.empty((48, 3, 384, 512), dtype=np.float16)
    t0 = time.time()
    with torch.inference_mode():
        for i in range(0, 48, 4):
            tok = torch.from_numpy(gt_seg[idx48[i:i+4]]).long()
            pred = sem(tok, torch.from_numpy(idx48[i:i+4]))
            out48[i:i+4] = pred.numpy().astype(np.float16)
            print(f"teacher {i+4}/48 ({time.time()-t0:.1f}s)", flush=True)
    np.save(WORK / "teacher_idx48.npy", idx48)
    np.save(WORK / "teacher_sem48.npy", out48)
    print(f"Saved teacher_idx48.npy and teacher_sem48.npy in {time.time()-t0:.1f}s", flush=True)

    # Verify SegNet accepts 192x256 crops and benchmark 1 forward+backward step
    net = DistortionNet().eval()
    net.load_state_dicts(posenet_sd_path, segnet_sd_path, torch.device("cpu"))
    segnet = net.segnet.eval()
    for p in segnet.parameters():
        p.requires_grad_(False)

    dummy_renderer = nn.Sequential(nn.Conv2d(5, 24, 1), nn.GELU(), nn.Conv2d(24, 3, 3, padding=1))
    opt = torch.optim.AdamW(dummy_renderer.parameters(), lr=1e-3)
    x_oh = torch.randn(2, 5, 192, 256)
    y_gt = torch.randint(0, 5, (2, 192, 256))

    # Warmup
    logits = segnet(torch.sigmoid(dummy_renderer(x_oh)) * 255.0)
    assert logits.shape == (2, 5, 192, 256), f"Unexpected SegNet crop output shape: {logits.shape}"
    loss = F.cross_entropy(logits, y_gt)
    loss.backward()
    opt.step()
    opt.zero_grad()

    t1 = time.time()
    for _ in range(3):
        logits = segnet(torch.sigmoid(dummy_renderer(x_oh)) * 255.0)
        loss = F.cross_entropy(logits, y_gt)
        loss.backward()
        opt.step()
        opt.zero_grad()
    dt = (time.time() - t1) / 3.0
    print(f"SegNet 192x256 B=2 fwd+bwd verified! shape={tuple(logits.shape)}, {dt:.3f}s/step", flush=True)

if __name__ == "__main__":
    main()
