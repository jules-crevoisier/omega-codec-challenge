#!/usr/bin/env python3
from __future__ import annotations

import copy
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
from modules import DistortionNet, posenet_sd_path, segnet_sd_path
from omega_render import OmegaRenderer, decode_renderer, encode_renderer


@torch.inference_mode()
def eval_val(model, segnet, tok_arr: np.ndarray, gt_seg: np.ndarray, idx: np.ndarray, batch_size: int = 4):
    model.eval()
    wrong = 0
    total = len(idx) * 384 * 512
    for s in range(0, len(idx), batch_size):
        b_idx = idx[s : s + batch_size]
        tb = torch.from_numpy(tok_arr[b_idx]).long()
        gb = torch.from_numpy(gt_seg[b_idx]).long()
        rgb = model(tb)
        pred = segnet(rgb).argmax(dim=1)
        wrong += int((pred != gb).sum().item())
    return wrong, wrong / total


def main():
    torch.set_num_threads(2)
    torch.manual_seed(42)
    rng = np.random.default_rng(42)

    t0 = time.time()
    blob157 = (WORK / "renderer157.bin").read_bytes()
    r157 = dz_render.decode(blob157).eval()
    nd = blob157[3]
    o = 4 + nd
    shapes157 = dz_render.shapes_of(r157)
    steps_157 = np.frombuffer(blob157[o : o + 2 * len(shapes157)], dtype="<f2").astype(np.float32)

    gt_seg = np.load(WORK / "gt_seg.npy")
    tok_p3c = np.load(WORK / "tok_p3c_600.npy")
    pred_p3c = np.load(WORK / "pred_p3c_600.npy")

    val_idx = np.arange(12, 600, 25)  # 24 frames across video
    train_idx = np.setdiff1d(np.arange(600), val_idx)
    pf_wrong = (pred_p3c != gt_seg).sum(axis=(1, 2)).astype(np.float64)
    w_err = pf_wrong[train_idx] + 5.0
    train_p = 0.5 * (1.0 / len(train_idx)) + 0.5 * (w_err / w_err.sum())

    # Verify Step-0 parity between r157 and OmegaRenderer + exact round-trip with steps_157
    model = OmegaRenderer(width=64, dilations=(1, 1, 2, 4), hk=3, pw_groups=1, use_norm=True)
    model.load_state_dict(r157.state_dict(), strict=True)
    model_eval = copy.deepcopy(model).eval()
    blob_or0 = encode_renderer(model_eval, steps_157)
    m_rt = decode_renderer(blob_or0).eval()

    with torch.no_grad():
        tb_chk = torch.from_numpy(tok_p3c[val_idx[:2]]).long()
        par_157 = float((r157(tb_chk, torch.arange(2)) - model_eval(tb_chk)).abs().max())
        par_rt = float((model_eval(tb_chk) - m_rt(tb_chk)).abs().max())
        max_w_diff = max(float((p1 - p2).abs().max()) for p1, p2 in zip(model_eval.parameters(), m_rt.parameters()))
    print(f"Step-0 parity: vs r157 RGB max_diff={par_157:.2e}, OR1 round-trip RGB={par_rt:.2e}, weight={max_w_diff:.2e}", flush=True)
    print(f"r157.bin={len(blob157):,} B vs OR1(steps_157)={len(blob_or0):,} B", flush=True)
    assert par_157 < 1e-5 and max_w_diff < 1e-7

    net = DistortionNet().eval()
    net.load_state_dicts(posenet_sd_path, segnet_sd_path, torch.device("cpu"))
    segnet = net.segnet.eval().to(memory_format=torch.channels_last)
    for p in segnet.parameters():
        p.requires_grad_(False)

    m_rt_cl = m_rt.to(memory_format=torch.channels_last)
    w0_p3c, e0_p3c = eval_val(m_rt_cl, segnet, tok_p3c, gt_seg, val_idx)
    w0_gt, e0_gt = eval_val(m_rt_cl, segnet, gt_seg, gt_seg, val_idx)
    rd0 = 100.0 * e0_p3c + 25.0 * len(blob_or0) / 37545489.0
    print(
        f"[Step  0] bytes={len(blob_or0):5d} | val_wrong_p3c={w0_p3c:4d} px ({100*e0_p3c:.6f}) | "
        f"val_wrong_gt={w0_gt:4d} px ({100*e0_gt:.6f}) | rd_p3c={rd0:.6f}",
        flush=True,
    )

    model = model.to(memory_format=torch.channels_last).train()
    theta0 = {n: p.detach().clone() for n, p in model.named_parameters()}
    step_map = {n: float(steps_157[i]) for i, (n, _) in enumerate(model.named_parameters())}
    n_pw = sum(p.numel() for n, p in model.named_parameters() if "pw.weight" in n)

    opt = torch.optim.AdamW(model.parameters(), lr=1.5e-4, weight_decay=0.0)
    n_steps = 24
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_steps, eta_min=3e-5)

    best_rd = rd0
    best_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    best_blob = blob_or0
    best_info = (0, len(blob_or0), w0_p3c, w0_gt, rd0)

    for step in range(1, n_steps + 1):
        model.train()
        b_idx = rng.choice(train_idx, size=2, replace=False, p=train_p)
        tok_b = torch.from_numpy(tok_p3c[b_idx]).long()
        gt_b = torch.from_numpy(gt_seg[b_idx]).long()

        p_hat = {}
        rate_pen = torch.tensor(0.0)
        for n, p in model.named_parameters():
            s = step_map[n]
            q = p / s
            p_hat[n] = (q + (q.round() - q).detach()) * s
            if "pw.weight" in n:
                rate_pen = rate_pen + torch.log2(1.0 + (p / s).abs()).sum()

        rgb = torch.func.functional_call(model, p_hat, (tok_b,), {"y0": 0, "x0": 0})
        logits = segnet(rgb)

        with torch.no_grad():
            pred = logits.argmax(dim=1)
            top2 = logits.topk(2, dim=1).values
            margin = top2[:, 0] - top2[:, 1]
            wt = torch.full_like(margin, 0.005)
            wt = torch.where(margin < 2.5, torch.tensor(0.2), wt)
            wt = torch.where((pred == gt_b) & (margin < 1.0), torch.tensor(2.0), wt)
            wt = torch.where(pred != gt_b, torch.tensor(15.0), wt)
            b_wrong = int((pred != gt_b).sum().item())

        ce = (F.cross_entropy(logits, gt_b, reduction="none") * wt).sum() / wt.sum()
        rp = 1.5e-4 * rate_pen / n_pw
        reg = 5e-5 * sum((p - theta0[n]).pow(2).sum() for n, p in model.named_parameters())
        loss = ce + rp + reg

        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()

        print(
            f"  step {step:2d}/{n_steps} ({time.time()-t0:5.1f}s): ce={ce.item():.5f} rp={rp.item():.5f} "
            f"reg={reg.item():.5f} batch_wrong={b_wrong}",
            flush=True,
        )

        if step in (8, 16, 24):
            m_cpu = OmegaRenderer(width=64, dilations=(1, 1, 2, 4), hk=3, pw_groups=1, use_norm=True)
            m_cpu.load_state_dict({k: v.detach().cpu() for k, v in model.state_dict().items()}, strict=True)
            blob_q = encode_renderer(m_cpu, steps_157)
            m_q = decode_renderer(blob_q).eval().to(memory_format=torch.channels_last)
            wp, ep = eval_val(m_q, segnet, tok_p3c, gt_seg, val_idx)
            wg, eg = eval_val(m_q, segnet, gt_seg, gt_seg, val_idx)
            rd = 100.0 * ep + 25.0 * len(blob_q) / 37545489.0
            d_rd = rd - rd0
            print(
                f"[Step {step:2d}] bytes={len(blob_q):5d} ({len(blob_q)-len(blob_or0):+5d}) | "
                f"val_wrong_p3c={wp:4d} px ({wp-w0_p3c:+4d}) | val_wrong_gt={wg:4d} px ({wg-w0_gt:+4d}) | "
                f"rd_p3c={rd:.6f} (600f extrap d_score={d_rd:+.6f})",
                flush=True,
            )
            if rd < best_rd:
                best_rd = rd
                best_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                best_blob = blob_q
                best_info = (step, len(blob_q), wp, wg, rd)

    print(
        f"\nBest step={best_info[0]}: bytes={best_info[1]:,}, val_wrong_p3c={best_info[2]}, "
        f"val_wrong_gt={best_info[3]}, rd_p3c={best_info[4]:.6f} (vs Step-0 {rd0:.6f}, delta={best_info[4]-rd0:+.6f})",
        flush=True,
    )
    if best_info[0] > 0:
        torch.save({"state_dict": best_sd, "steps": steps_157, "info": best_info}, WORK / "v2_renderer_probe_best.pt")
        (WORK / "v2_renderer_probe_best.bin").write_bytes(best_blob)
        print("Saved work/v2_renderer_probe_best.{pt,bin}", flush=True)

    # Quick post-probe pw step-scale sweep on val_idx
    print("\n=== Post-probe pw.weight step-scale sweep on val_idx (24f) ===", flush=True)
    m_best = OmegaRenderer(width=64, dilations=(1, 1, 2, 4), hk=3, pw_groups=1, use_norm=True)
    m_best.load_state_dict(best_sd, strict=True)
    names = [n for n, _ in m_best.named_parameters()]
    for pw_scale in (0.95, 1.00, 1.05, 1.15, 1.25):
        s_arr = np.array(
            [steps_157[i] * (pw_scale if "pw.weight" in names[i] else 1.0) for i in range(len(names))],
            dtype=np.float32,
        )
        blob_s = encode_renderer(m_best, s_arr)
        m_sq = decode_renderer(blob_s).eval().to(memory_format=torch.channels_last)
        wp, ep = eval_val(m_sq, segnet, tok_p3c, gt_seg, val_idx)
        rd = 100.0 * ep + 25.0 * len(blob_s) / 37545489.0
        print(
            f"  pw_scale={pw_scale:.2f}: bytes={len(blob_s):5d} ({len(blob_s)-len(blob_or0):+5d}) | "
            f"val_wrong_p3c={wp:4d} px ({wp-w0_p3c:+4d}) | rd={rd:.6f} (d_score={rd-rd0:+.6f})",
            flush=True,
        )
    print(f"Done in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
