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

from modules import DistortionNet, segnet_sd_path, posenet_sd_path
from omega_render import OmegaRenderer, encode_renderer, decode_renderer

CANDIDATES = [
    ("A", dict(width=24, dilations=(1, 2, 4), hk=3, pw_groups=1, use_norm=False)),
    ("B", dict(width=24, dilations=(1, 1, 2, 4), hk=3, pw_groups=1, use_norm=False)),
    ("C", dict(width=32, dilations=(1, 1, 2, 4), hk=3, pw_groups=2, use_norm=False)),
    ("D", dict(width=32, dilations=(1, 1, 2, 4), hk=3, pw_groups=1, use_norm=True)),
]


def boundary_weights(gt_48: np.ndarray) -> torch.Tensor:
    # gt_48: (48, 384, 512)
    t = torch.from_numpy(gt_48)
    edge = torch.zeros_like(t, dtype=torch.float32)
    edge[:, :, 1:] += (t[:, :, 1:] != t[:, :, :-1]).float()
    edge[:, :, :-1] += (t[:, :, 1:] != t[:, :, :-1]).float()
    edge[:, 1:, :] += (t[:, 1:, :] != t[:, :-1, :]).float()
    edge[:, :-1, :] += (t[:, 1:, :] != t[:, :-1, :]).float()
    # 7x7 max pool -> within 3px of class edge
    near = F.max_pool2d(edge[:, None], kernel_size=7, stride=1, padding=3)[:, 0] > 0
    w = torch.where(near, torch.tensor(5.0), torch.tensor(1.0))
    return w


def eval_30f(model: OmegaRenderer, segnet, gt_seg: np.ndarray, idx30: np.ndarray, sem48_idx: dict, sem48_t: torch.Tensor):
    model.eval()
    tok30 = torch.from_numpy(gt_seg[idx30]).long()
    wrong = 0
    tot = tok30.numel()
    l1_sum = 0.0
    l1_cnt = 0
    t0 = time.time()
    with torch.inference_mode():
        for i in range(0, len(idx30), 6):
            tb = tok30[i:i+6]
            rgb = model(tb)
            logits = segnet(rgb)
            pred = logits.argmax(dim=1)
            wrong += int((pred != tb).sum().item())
            for j in range(tb.shape[0]):
                fid = int(idx30[i + j])
                if fid in sem48_idx:
                    l1_sum += float((rgb[j] - sem48_t[sem48_idx[fid]]).abs().mean().item())
                    l1_cnt += 1
    dt = time.time() - t0
    return wrong / tot, wrong, l1_sum / max(1, l1_cnt), dt


def main():
    torch.set_num_threads(2)
    gt_seg = np.load(WORK / "gt_seg.npy")
    idx48 = np.load(WORK / "teacher_idx48.npy")
    sem48 = torch.from_numpy(np.load(WORK / "teacher_sem48.npy").astype(np.float32))
    gt48 = gt_seg[idx48]
    w48 = boundary_weights(gt48)
    tok48 = torch.from_numpy(gt48).long()

    net = DistortionNet().eval()
    net.load_state_dicts(posenet_sd_path, segnet_sd_path, torch.device("cpu"))
    segnet = net.segnet.eval()

    idx30 = np.arange(0, 600, 20)
    sem48_idx = {int(f): k for k, f in enumerate(idx48)}

    crop = 96
    batch_size = 16
    steps = 1000
    rng = np.random.default_rng(1234)

    print("=== Phase 1 Step 1.2: Compact OmegaRenderer Architecture Sweep ===", flush=True)
    for name, cfg in CANDIDATES:
        torch.manual_seed(42)
        m = OmegaRenderer(**cfg)
        n_params = sum(p.numel() for p in m.parameters())
        opt = torch.optim.AdamW(m.parameters(), lr=3e-3, weight_decay=1e-5)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=3e-4)

        m.train()
        t0 = time.time()
        for step in range(steps):
            fi = rng.integers(0, 48, size=batch_size)
            y0 = int(rng.integers(0, 384 - crop + 1))
            x0 = int(rng.integers(0, 512 - crop + 1))
            tb = tok48[fi, y0:y0+crop, x0:x0+crop]
            yb = sem48[fi, :, y0:y0+crop, x0:x0+crop]
            wb = w48[fi, y0:y0+crop, x0:x0+crop][:, None]

            pred = m(tb, y0=y0, x0=x0)
            loss = ((pred - yb).abs() * wb).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            if (step + 1) in (250, 500, 1000):
                print(f"  Cand {name} step {step+1:4d}/{steps}: loss={loss.item():.4f} ({time.time()-t0:.1f}s)", flush=True)

        # Estimate quantized size (step = max/32)
        q_steps = np.array([max(float(p.detach().abs().max()) / 32.0, 1e-4) for _, p in m.named_parameters()], dtype=np.float32)
        blob = encode_renderer(m, q_steps)
        m_q = decode_renderer(blob)

        # Speed test on 6 frames
        t_spd = time.time()
        with torch.inference_mode():
            _ = m_q(torch.from_numpy(gt_seg[:6]).long())
        render_spf = (time.time() - t_spd) / 6.0

        seg_err_fp, wrong_fp, l1_fp, dt_ev = eval_30f(m, segnet, gt_seg, idx30, sem48_idx, sem48)
        seg_err_q, wrong_q, _, _ = eval_30f(m_q, segnet, gt_seg, idx30, sem48_idx, sem48)
        score_est = 100.0 * seg_err_q + 25.0 * len(blob) / 37545489.0
        print(
            f"RESULT Cand {name} ({cfg}): params={n_params}, bytes={len(blob)}, "
            f"render_spf={render_spf:.3f}s, rgb_L1={l1_fp:.3f}, "
            f"seg_err_fp={seg_err_fp:.8f} ({wrong_fp} px), "
            f"seg_err_q={seg_err_q:.8f} ({wrong_q} px), "
            f"score_contrib={score_est:.6f}",
            flush=True,
        )
        torch.save({"cfg": cfg, "state_dict": m.state_dict(), "seg_err_fp": seg_err_fp, "seg_err_q": seg_err_q, "bytes": len(blob)}, WORK / f"cand_{name}.pt")


if __name__ == "__main__":
    main()
