#!/usr/bin/env python3
import argparse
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


def eval_30f(model: OmegaRenderer, segnet, gt_seg: np.ndarray, idx30: np.ndarray):
    model.eval()
    tok30 = torch.from_numpy(gt_seg[idx30]).long()
    wrong = 0
    tot = tok30.numel()
    with torch.inference_mode():
        for i in range(0, len(idx30), 6):
            tb = tok30[i:i + 6]
            logits = segnet(model(tb))
            wrong += int((logits.argmax(dim=1) != tb).sum().item())
    return wrong / tot, wrong


def eval_30f_state(model_tmpl: OmegaRenderer, params_dict: dict, segnet, gt_seg: np.ndarray, idx30: np.ndarray):
    tok30 = torch.from_numpy(gt_seg[idx30]).long()
    wrong = 0
    tot = tok30.numel()
    with torch.inference_mode():
        for i in range(0, len(idx30), 6):
            tb = tok30[i:i + 6]
            rgb = torch.func.functional_call(model_tmpl, params_dict, (tb,), {"y0": 0, "x0": 0})
            logits = segnet(rgb)
            wrong += int((logits.argmax(dim=1) != tb).sum().item())
    return wrong / tot, wrong


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cand", default="auto", help="A, B, C, D, or auto")
    ap.add_argument("--stage-a-sec", type=float, default=320.0)
    ap.add_argument("--stage-b-sec", type=float, default=200.0)
    args = ap.parse_args()

    torch.set_num_threads(2)
    gt_seg = np.load(WORK / "gt_seg.npy")
    idx48 = np.load(WORK / "teacher_idx48.npy")
    sem48 = torch.from_numpy(np.load(WORK / "teacher_sem48.npy").astype(np.float32))
    idx30 = np.arange(0, 600, 20)

    if args.cand == "auto":
        best_c, best_sc = None, 1e9
        for name in ("A", "B", "C", "D"):
            p = WORK / f"cand_{name}.pt"
            if not p.exists():
                continue
            ckpt = torch.load(p, map_location="cpu", weights_only=False)
            sc = 100.0 * ckpt["seg_err_q"] + 25.0 * ckpt["bytes"] / 37545489.0
            # slight tie-breaker preference for use_norm=False (crop-exact & faster)
            if not ckpt["cfg"].get("use_norm", False):
                sc -= 0.0003
            print(f"Candidate {name}: seg_err_q={ckpt['seg_err_q']:.8f}, bytes={ckpt['bytes']}, score_est={sc:.6f}")
            if sc < best_sc:
                best_sc = sc
                best_c = name
        cand_name = best_c
    else:
        cand_name = args.cand

    ckpt = torch.load(WORK / f"cand_{cand_name}.pt", map_location="cpu", weights_only=False)
    cfg = ckpt["cfg"]
    print(f"\nSelected Candidate {cand_name}: {cfg}", flush=True)

    model = OmegaRenderer(**cfg)
    model.load_state_dict(ckpt["state_dict"])

    net = DistortionNet().eval()
    net.load_state_dicts(posenet_sd_path, segnet_sd_path, torch.device("cpu"))
    segnet = net.segnet.eval()
    for p in segnet.parameters():
        p.requires_grad_(False)

    err0, w0 = eval_30f(model, segnet, gt_seg, idx30)
    print(f"Initial 30f SegNet err: {err0:.8f} ({w0} px)", flush=True)

    crop_h, crop_w = 192, 256
    batch = 2
    rng = np.random.default_rng(2026)

    def make_batch(use_teacher: bool):
        y0 = int(rng.integers(0, 384 - crop_h + 1))
        x0 = int(rng.integers(0, 512 - crop_w + 1))
        if use_teacher:
            ti = rng.integers(0, len(idx48), size=batch)
            fi = idx48[ti]
            yb = sem48[ti, :, y0:y0 + crop_h, x0:x0 + crop_w]
        else:
            fi = rng.integers(0, 600, size=batch)
            yb = None
        tb = torch.from_numpy(gt_seg[fi, y0:y0 + crop_h, x0:x0 + crop_w]).long()
        return tb, yb, y0, x0

    def seg_loss(tb, yb, y0, x0, params_dict=None):
        if params_dict is None:
            rgb = model(tb, y0=y0, x0=x0)
        else:
            rgb = torch.func.functional_call(model, params_dict, (tb,), {"y0": y0, "x0": x0})
        logits = segnet(rgb)
        ce = F.cross_entropy(logits, tb, reduction="none")
        with torch.no_grad():
            pred = logits.argmax(dim=1)
            top2 = logits.topk(2, dim=1).values
            margin = top2[:, 0] - top2[:, 1]
            wt = torch.ones_like(ce)
            wt = torch.where(margin < 2.0, torch.tensor(3.0), wt)
            wt = torch.where(pred != tb, torch.tensor(10.0), wt)
        loss = (ce * wt).mean()
        if yb is not None:
            loss = loss + 0.0005 * F.mse_loss(rgb, yb)
        return loss, int((pred != tb).sum().item())

    # Benchmark 2 steps for Stage A timing calibration
    opt = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=0.0)
    t_b0 = time.time()
    for s in range(2):
        tb, yb, y0, x0 = make_batch(s % 2 == 0)
        loss, _ = seg_loss(tb, yb, y0, x0)
        opt.zero_grad()
        loss.backward()
        opt.step()
    dt_step = (time.time() - t_b0) / 2.0
    steps_a = int(np.clip(args.stage_a_sec / max(dt_step, 0.2), 80, 260))
    print(f"Stage A benchmark: {dt_step:.2f}s/step -> running {steps_a} steps (~{steps_a*dt_step:.0f}s)", flush=True)

    # Re-load clean checkpoint before Stage A
    model.load_state_dict(ckpt["state_dict"])
    opt = torch.optim.AdamW(model.parameters(), lr=6e-4, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps_a, eta_min=5e-5)

    best_err = err0
    best_sd = {k: v.detach().clone() for k, v in model.state_dict().items()}
    n_params = sum(p.numel() for p in model.parameters())

    t_a0 = time.time()
    for step in range(1, steps_a + 1):
        model.train()
        tb, yb, y0, x0 = make_batch(step % 2 == 0)
        loss, wrong_c = seg_loss(tb, yb, y0, x0)
        l1 = 1e-5 * sum(p.abs().sum() for p in model.parameters()) / n_params
        tot_loss = loss + l1
        opt.zero_grad()
        tot_loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()

        if step % 40 == 0 or step == steps_a:
            ev_err, ev_w = eval_30f(model, segnet, gt_seg, idx30)
            print(f"[Stage A] step {step:3d}/{steps_a} ({time.time()-t_a0:.1f}s): loss={loss.item():.5f} | 30f seg_err={ev_err:.8f} ({ev_w} px)", flush=True)
            if ev_err <= best_err:
                best_err = ev_err
                best_sd = {k: v.detach().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_sd)
    print(f"Stage A best 30f SegNet err: {best_err:.8f}", flush=True)

    # Stage B: QAT + Sparsity Pruning
    steps_b = int(np.clip(args.stage_b_sec / max(dt_step, 0.2), 60, 140))
    print(f"\n=== Stage B: QAT ({steps_b} steps, ~{steps_b*dt_step:.0f}s) ===", flush=True)

    with torch.no_grad():
        base_steps = np.array([
            max(float(p.abs().max()) / 28.0, 1e-4) for _, p in model.named_parameters()
        ], dtype=np.float32)
    step_map = {name: float(np.float16(base_steps[i]).astype(np.float32)) for i, (name, _) in enumerate(model.named_parameters())}

    opt_b = torch.optim.AdamW(model.parameters(), lr=2e-4, weight_decay=0.0)
    sched_b = torch.optim.lr_scheduler.CosineAnnealingLR(opt_b, T_max=steps_b, eta_min=2e-5)

    t_b0 = time.time()
    best_qat_sd = {k: v.detach().clone() for k, v in model.state_dict().items()}
    best_qat_err = best_err

    for step in range(1, steps_b + 1):
        model.train()
        tb, yb, y0, x0 = make_batch(step % 2 == 0)
        p_hat = {}
        rate_pen = torch.tensor(0.0)
        for name, p in model.named_parameters():
            s = step_map[name]
            q = p / s
            q_ste = q + (q.round() - q).detach()
            p_hat[name] = q_ste * s
            rate_pen = rate_pen + torch.log2(1.0 + q.abs()).sum()
        loss, _ = seg_loss(tb, yb, y0, x0, params_dict=p_hat)
        tot_loss = loss + 2e-4 * (rate_pen / n_params)
        opt_b.zero_grad()
        tot_loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt_b.step()
        sched_b.step()

        if step % 30 == 0 or step == steps_b:
            with torch.no_grad():
                p_eval = {name: (p / step_map[name]).round() * step_map[name] for name, p in model.named_parameters()}
            ev_err, ev_w = eval_30f_state(model, p_eval, segnet, gt_seg, idx30)
            print(f"[Stage B] step {step:3d}/{steps_b} ({time.time()-t_b0:.1f}s): loss={loss.item():.5f} | 30f QAT seg_err={ev_err:.8f} ({ev_w} px)", flush=True)
            if ev_err <= best_qat_err:
                best_qat_err = ev_err
                best_qat_sd = {k: v.detach().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_qat_sd)

    # Sweep global quantization scale multiplier alpha with EXACT bytes and EXACT 30f SegNet eval
    print("\n=== Sweeping Quantization Scale Multiplier (exact bytes + 30f SegNet) ===", flush=True)
    best_rd = 1e9
    best_blob = None
    best_alpha = None
    for alpha in (0.6, 0.75, 0.9, 1.0, 1.15, 1.35, 1.6, 2.0):
        steps_a_np = np.clip(base_steps * alpha, 1e-4, 10.0).astype(np.float32)
        blob = encode_renderer(model, steps_a_np)
        m_q = decode_renderer(blob)
        err_q, w_q = eval_30f(m_q, segnet, gt_seg, idx30)
        rd = 100.0 * err_q + 25.0 * len(blob) / 37545489.0
        nz = sum(int((p.detach().abs() > 0).sum()) for p in m_q.parameters())
        print(f"  alpha={alpha:.2f}: bytes={len(blob):5d} nz={nz:5d}/{n_params} | 30f seg_err={err_q:.8f} ({w_q:3d} px) | score_contrib={rd:.6f}", flush=True)
        if rd < best_rd:
            best_rd = rd
            best_blob = blob
            best_alpha = alpha

    (WORK / "omega_renderer.bin").write_bytes(best_blob)
    m_final = decode_renderer(best_blob)
    torch.save({"cfg": cfg, "state_dict": m_final.state_dict(), "fp_state_dict": best_qat_sd, "alpha": best_alpha, "bytes": len(best_blob), "rd_30f": best_rd}, WORK / "omega_renderer.pt")
    print(f"\nSaved omega_renderer.bin ({len(best_blob):,} B, alpha={best_alpha}, 30f score_contrib={best_rd:.6f})", flush=True)


if __name__ == "__main__":
    main()
