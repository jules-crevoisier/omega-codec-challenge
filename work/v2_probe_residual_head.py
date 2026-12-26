#!/usr/bin/env python3
from __future__ import annotations

import struct
import sys
import time
import zlib
from pathlib import Path
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

REPO = Path(__file__).resolve().parent.parent
WORK = REPO / "work"
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(WORK))
sys.path.insert(0, str(REPO / "work/ref_pr158"))

import dz_render
from modules import DistortionNet, posenet_sd_path, segnet_sd_path

H, W, NC = 384, 512, 5


class ResConv1(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(NC, 3, kernel_size=3, padding=1)
        nn.init.zeros_(self.conv.weight)
        nn.init.zeros_(self.conv.bias)

    def forward(self, tok_b: torch.Tensor) -> torch.Tensor:
        oh = F.one_hot(tok_b, NC).permute(0, 3, 1, 2).float()
        return self.conv(oh)


class ResConv2(nn.Module):
    def __init__(self):
        super().__init__()
        self.c1 = nn.Conv2d(NC + 4, 8, kernel_size=3, padding=1)
        self.c2 = nn.Conv2d(8, 3, kernel_size=3, padding=1)
        nn.init.kaiming_normal_(self.c1.weight, nonlinearity="relu")
        nn.init.zeros_(self.c1.bias)
        nn.init.zeros_(self.c2.weight)
        nn.init.zeros_(self.c2.bias)
        yy, xx = torch.meshgrid(torch.linspace(-1.0, 1.0, H), torch.linspace(-1.0, 1.0, W), indexing="ij")
        self.register_buffer("coords", torch.stack([xx, yy, xx.square(), yy.square()])[None], persistent=False)

    def forward(self, tok_b: torch.Tensor) -> torch.Tensor:
        oh = F.one_hot(tok_b, NC).permute(0, 3, 1, 2).float()
        x = torch.cat([oh, self.coords.expand(len(tok_b), -1, -1, -1)], dim=1)
        return self.c2(F.gelu(self.c1(x)))


def quantize_adapter(model: nn.Module) -> tuple[nn.Module, bytes]:
    import copy

    q_mod = copy.deepcopy(model).eval()
    scales = []
    q_arrs = []
    with torch.no_grad():
        for p in q_mod.parameters():
            arr = p.detach().cpu().numpy().astype(np.float32)
            mx = float(np.abs(arr).max())
            s = mx / 127.0 if mx > 0.0 else 0.0
            if s > 0.0:
                qi = np.clip(np.round(arr / s), -127, 127).astype(np.int8)
                p.copy_(torch.from_numpy(qi.astype(np.float32) * s).to(p.device))
            else:
                qi = np.zeros(arr.shape, dtype=np.int8)
            scales.append(s)
            q_arrs.append(qi.tobytes())
    raw = np.asarray(scales, dtype="<f4").tobytes() + b"".join(q_arrs)
    comp = zlib.compress(raw, 9)
    return q_mod, comp


@torch.inference_mode()
def eval_val(renderer, adapter, segnet, tok_arr: np.ndarray, gt_seg: np.ndarray, idx: np.ndarray, batch_size: int = 6):
    wrong = 0
    total = len(idx) * H * W
    idx0 = torch.arange(batch_size)
    for s in range(0, len(idx), batch_size):
        bi = idx[s : s + batch_size]
        tb = torch.from_numpy(tok_arr[bi]).long()
        gb = torch.from_numpy(gt_seg[bi]).long()
        rgb = renderer(tb, idx0[: len(bi)])
        if adapter is not None:
            rgb = (rgb + adapter(tb)).clamp(0.0, 255.0)
        pred = segnet(rgb).argmax(dim=1)
        wrong += int((pred != gb).sum().item())
    return wrong, wrong / total


def main():
    torch.set_num_threads(2)
    torch.manual_seed(42)
    t0 = time.time()

    renderer = dz_render.decode((WORK / "renderer157.bin").read_bytes()).eval().to(memory_format=torch.channels_last)
    for p in renderer.parameters():
        p.requires_grad_(False)
    net = DistortionNet().eval()
    net.load_state_dicts(posenet_sd_path, segnet_sd_path, torch.device("cpu"))
    segnet = net.segnet.eval().to(memory_format=torch.channels_last)
    for p in segnet.parameters():
        p.requires_grad_(False)

    gt_seg = np.load(WORK / "gt_seg.npy")
    tok_p3c = np.load(WORK / "tok_p3c_600.npy")
    pred_p3c = np.load(WORK / "pred_p3c_600.npy")

    val_idx = np.arange(12, 600, 25)
    train_idx = np.setdiff1d(np.arange(600), val_idx)
    pf_wrong = (pred_p3c != gt_seg).sum(axis=(1, 2)).astype(np.float64)
    w_err = pf_wrong[train_idx] + 5.0
    train_p = 0.5 * (1.0 / len(train_idx)) + 0.5 * (w_err / w_err.sum())

    w0_p3c, e0_p3c = eval_val(renderer, None, segnet, tok_p3c, gt_seg, val_idx)
    w0_gt, e0_gt = eval_val(renderer, None, segnet, gt_seg, gt_seg, val_idx)
    rd0 = 100.0 * e0_p3c
    print(f"[Step-0 Baseline] val_wrong_p3c={w0_p3c} px ({100*e0_p3c:.6f}) | val_wrong_gt={w0_gt} px ({100*e0_gt:.6f})", flush=True)

    best_dscore = 0.0
    best_save = None

    configs = [
        ("ResConv1", ResConv1, 16, 0.15, 0.02, (8, 16), 1),
        ("ResConv2", ResConv2, 18, 0.04, 0.005, (9, 18), 2),
    ]

    for name, cls, n_steps, lr_max, lr_min, eval_steps, seed in configs:
        print(f"\n=== Training {name} ({sum(p.numel() for p in cls().parameters())} params) ===", flush=True)
        rng = np.random.default_rng(seed)
        ad = cls().train()
        opt = torch.optim.AdamW(ad.parameters(), lr=lr_max, weight_decay=0.0)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_steps, eta_min=lr_min)
        idx0_b2 = torch.arange(2)

        for step in range(1, n_steps + 1):
            ad.train()
            bi = rng.choice(train_idx, size=2, replace=False, p=train_p)
            tb = torch.from_numpy(tok_p3c[bi]).long()
            gb = torch.from_numpy(gt_seg[bi]).long()

            with torch.no_grad():
                base_rgb = renderer(tb, idx0_b2).detach()
            delta = ad(tb)
            rgb = (base_rgb + delta).clamp(0.0, 255.0)
            logits = segnet(rgb)

            with torch.no_grad():
                pred = logits.argmax(dim=1)
                top2 = logits.topk(2, dim=1).values
                marg = top2[:, 0] - top2[:, 1]
                wt = torch.full_like(marg, 0.005)
                wt = torch.where((pred == gb) & (marg < 1.5), torch.tensor(0.4), wt)
                wt = torch.where((pred == gb) & (marg < 0.5), torch.tensor(3.0), wt)
                wt = torch.where(pred != gb, torch.tensor(15.0), wt)
                bw = int((pred != gb).sum().item())

            ce = (F.cross_entropy(logits, gb, reduction="none") * wt).sum() / wt.sum()
            l2_d = 1e-4 * delta.pow(2).mean()
            loss = ce + l2_d
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(ad.parameters(), 1.0)
            opt.step()
            sched.step()
            print(
                f"  [{name}] st={step:2d}/{n_steps} ({time.time()-t0:5.1f}s): ce={ce.item():.5f} l2={l2_d.item():.5f} "
                f"max|d|={float(delta.detach().abs().max()):.2f} bw={bw}",
                flush=True,
            )

            if step in eval_steps:
                ad.eval()
                wf_p, ef_p = eval_val(renderer, ad, segnet, tok_p3c, gt_seg, val_idx)
                q_ad, zblob = quantize_adapter(ad)
                wq_p, eq_p = eval_val(renderer, q_ad, segnet, tok_p3c, gt_seg, val_idx)
                wq_g, _ = eval_val(renderer, q_ad, segnet, gt_seg, gt_seg, val_idx)
                d_seg = 100.0 * (eq_p - e0_p3c)
                d_rate = 25.0 * len(zblob) / 37545489.0
                d_sc = d_seg + d_rate
                print(
                    f"  [EVAL {name} st={step:2d}] float_p3c={wf_p} ({wf_p-w0_p3c:+d}) | "
                    f"Q_int8 bytes={len(zblob):3d} B, Q_p3c={wq_p} ({wq_p-w0_p3c:+d}), Q_gt={wq_g} ({wq_g-w0_gt:+d}) | "
                    f"600f d_seg={d_seg:+.6f} d_rate={d_rate:+.6f} -> d_score={d_sc:+.6f}",
                    flush=True,
                )
                if d_sc < best_dscore:
                    best_dscore = d_sc
                    best_save = {
                        "name": name,
                        "step": step,
                        "state_dict": {k: v.detach().cpu().clone() for k, v in ad.state_dict().items()},
                        "q_state_dict": {k: v.detach().cpu().clone() for k, v in q_ad.state_dict().items()},
                        "zbytes": len(zblob),
                        "zblob": zblob,
                        "wq_p3c": wq_p,
                        "wq_gt": wq_g,
                        "d_score": d_sc,
                    }

    if best_save is not None and best_dscore <= -0.0005:
        torch.save(best_save, WORK / "v2_adapter_probe_best.pt")
        print(f"\nSAVED work/v2_adapter_probe_best.pt ({best_save['name']} st={best_save['step']}, d_score={best_dscore:+.6f})", flush=True)
    else:
        print(f"\nBest d_score={best_dscore:+.6f} (threshold -0.000500 not met for saving)", flush=True)


if __name__ == "__main__":
    main()
