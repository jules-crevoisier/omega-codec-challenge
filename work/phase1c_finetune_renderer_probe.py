#!/usr/bin/env python3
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

import dz_render
from modules import DistortionNet, segnet_sd_path, posenet_sd_path
from omega_render import OmegaRenderer, encode_renderer, decode_renderer


@torch.inference_mode()
def eval_val(model, segnet, gt_seg: np.ndarray, val_idx: np.ndarray, batch_size: int = 6):
    wrong = 0
    total = 0
    for s in range(0, len(val_idx), batch_size):
        idx = val_idx[s:s + batch_size]
        tb = torch.from_numpy(gt_seg[idx]).long()
        ib = torch.arange(len(idx))
        rgb = model(tb, ib)
        pred = segnet(rgb).argmax(dim=1)
        wrong += int((pred != tb).sum())
        total += tb.numel()
    return wrong, wrong / total


def main():
    torch.set_num_threads(2)
    torch.manual_seed(0)
    rng = np.random.default_rng(0)

    gt_seg = np.load(WORK / "gt_seg.npy")
    train_idx = np.arange(0, 600, 25)   # 24 frames
    val_idx = np.arange(12, 600, 50)    # 12 strictly held-out frames

    model = dz_render.decode((WORK / "renderer157.bin").read_bytes()).train()
    theta0 = {k: v.detach().clone() for k, v in model.named_parameters()}

    net = DistortionNet().eval()
    net.load_state_dicts(posenet_sd_path, segnet_sd_path, torch.device("cpu"))
    segnet = net.segnet.eval()
    for p in segnet.parameters():
        p.requires_grad_(False)

    w0, err0 = eval_val(model.eval(), segnet, gt_seg, val_idx)
    print(f"Baseline renderer157 on held-out 12f val_idx: wrong={w0} px, seg_err={err0:.8f} (100*seg={100*err0:.6f})", flush=True)

    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.0)
    n_steps = 8
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_steps, eta_min=5e-5)

    # Create shuffled index stream over train_idx (size 32 = 8 steps * batch 4)
    order = np.concatenate([rng.permutation(train_idx), rng.permutation(train_idx)])
    t0 = time.time()

    for step in range(n_steps):
        batch_idx = order[step * 4:(step + 1) * 4]
        tok_b = torch.from_numpy(gt_seg[batch_idx]).long()
        idx_b = torch.from_numpy(batch_idx).long()

        opt.zero_grad()
        rgb = model(tok_b, idx_b)
        logits = segnet(rgb)

        with torch.no_grad():
            pred = logits.argmax(dim=1)
            top2 = logits.topk(2, dim=1).values
            margin = top2[:, 0] - top2[:, 1]
            wt = torch.full_like(margin, 0.001)
            wt = torch.where(margin < 2.5, torch.tensor(0.02), wt)
            wt = torch.where((pred == tok_b) & (margin < 1.0), torch.tensor(0.25), wt)
            wt = torch.where(pred != tok_b, torch.tensor(1.0), wt)
            b_wrong = int((pred != tok_b).sum())

        ce = (F.cross_entropy(logits, tok_b, reduction="none") * wt).sum() / wt.sum()
        reg = 1e-4 * sum((p - theta0[n]).pow(2).sum() for n, p in model.named_parameters())
        loss = ce + reg
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()

        print(f"  FT step {step+1}/{n_steps} ({time.time()-t0:.1f}s): ce={ce.item():.5f}, reg={reg.item():.6f}, batch_wrong={b_wrong}", flush=True)

    model.eval()
    w_ft, err_ft = eval_val(model, segnet, gt_seg, val_idx)
    red_pct = (w_ft - w0) / w0 * 100.0
    print(f"\nFine-tuned float on held-out 12f val_idx: wrong={w_ft} px ({w_ft-w0:+d}, {red_pct:+.1f}%), seg_err={err_ft:.8f} (100*seg={100*err_ft:.6f})", flush=True)

    if w_ft < w0:
        torch.save(model.state_dict(), WORK / "renderer_ft_probe.pt")
        print(f"Saved float weights to {WORK / 'renderer_ft_probe.pt'}", flush=True)

    # Check OmegaRenderer exact parity + OR1 quantized round-trip at 3 step scales
    or_model = OmegaRenderer(
        width=model.width, dilations=model.dilations, hk=model.head.kernel_size[0], pw_groups=1, use_norm=True
    ).eval()
    or_model.load_state_dict(model.state_dict(), strict=True)
    with torch.no_grad():
        tb0 = torch.from_numpy(gt_seg[val_idx[:2]]).long()
        par = float((model(tb0, torch.arange(2)) - or_model(tb0)).abs().max())
        assert par < 1e-5, f"OmegaRenderer parity mismatch: {par}"
        print(f"OmegaRenderer float parity OK (max_diff={par:.2e})", flush=True)

    for step_scale in (0.008, 0.012, 0.018):
        steps = np.array(
            [max(float(p.detach().std()), float(p.detach().abs().mean()), 1e-3) * step_scale for _, p in or_model.named_parameters()],
            dtype=np.float32,
        )
        blob = encode_renderer(or_model, steps)
        q_model = decode_renderer(blob).eval()
        wq, errq = eval_val(q_model, segnet, gt_seg, val_idx)
        q_pct = (wq - w0) / w0 * 100.0
        print(
            f"  OR1 quantized scale={step_scale:.3f}: bytes={len(blob):,} B, val_wrong={wq} px ({wq-w0:+d}, {q_pct:+.1f}%), "
            f"seg_err={errq:.8f} (100*seg={100*errq:.6f})",
            flush=True,
        )


if __name__ == "__main__":
    main()
