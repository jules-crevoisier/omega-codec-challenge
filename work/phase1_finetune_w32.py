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
sys.path.insert(0, str(REPO / "work/ref_pr158"))

import dz_render
from modules import DistortionNet, segnet_sd_path, posenet_sd_path
from omega_render import OmegaRenderer, encode_renderer, decode_renderer


def eval_frames(model, segnet, gt_seg: np.ndarray, idx: np.ndarray, batch_size: int = 6):
    model.eval()
    tok = torch.from_numpy(gt_seg[idx]).long()
    wrong = 0
    tot = tok.numel()
    with torch.inference_mode():
        for i in range(0, len(idx), batch_size):
            tb = tok[i:i + batch_size]
            logits = segnet(model(tb))
            wrong += int((logits.argmax(dim=1) != tb).sum().item())
    return wrong / tot, wrong


def eval_frames_state(model_tmpl, params_dict, segnet, gt_seg: np.ndarray, idx: np.ndarray, batch_size: int = 6):
    tok = torch.from_numpy(gt_seg[idx]).long()
    wrong = 0
    tot = tok.numel()
    with torch.inference_mode():
        for i in range(0, len(idx), batch_size):
            tb = tok[i:i + batch_size]
            rgb = torch.func.functional_call(model_tmpl, params_dict, (tb,), {"y0": 0, "x0": 0})
            logits = segnet(rgb)
            wrong += int((logits.argmax(dim=1) != tb).sum().item())
    return wrong / tot, wrong


def build_pruned_w32(sem157) -> OmegaRenderer:
    with torch.no_grad():
        imp = sem157.head.weight.pow(2).sum(dim=(0, 2, 3)).sqrt()
        for blk in sem157.blocks:
            imp = imp + blk.dw.weight.pow(2).sum(dim=(1, 2, 3)).sqrt()
            imp = imp + blk.pw.weight.pow(2).sum(dim=(1, 2, 3)).sqrt()
            imp = imp + blk.pw.weight.pow(2).sum(dim=(0, 2, 3)).sqrt()

        keep_list = []
        for g in range(8):
            grp = imp[8 * g:8 * (g + 1)]
            topk = torch.topk(grp, 4).indices + 8 * g
            keep_list.append(torch.sort(topk).values)
        keep = torch.cat(keep_list, dim=0)

        m32 = OmegaRenderer(width=32, dilations=(1, 1, 2, 4), hk=3, pw_groups=1, use_norm=True)
        sd157 = sem157.state_dict()
        sd32 = {}
        sd32["mix.weight"] = sd157["mix.weight"][keep].clone()
        sd32["mix.bias"] = sd157["mix.bias"][keep].clone()
        scale = float(np.sqrt(2.0))
        for b in range(4):
            p = f"blocks.{b}"
            sd32[f"{p}.dw.weight"] = sd157[f"{p}.dw.weight"][keep].clone()
            sd32[f"{p}.dw.bias"] = sd157[f"{p}.dw.bias"][keep].clone()
            sd32[f"{p}.pw.weight"] = (sd157[f"{p}.pw.weight"][keep][:, keep] * scale).clone()
            sd32[f"{p}.pw.bias"] = sd157[f"{p}.pw.bias"][keep].clone()
            sd32[f"{p}.norm.weight"] = sd157[f"{p}.norm.weight"][keep].clone()
            sd32[f"{p}.norm.bias"] = sd157[f"{p}.norm.bias"][keep].clone()
        sd32["head.weight"] = (sd157["head.weight"][:, keep] * scale).clone()
        sd32["head.bias"] = sd157["head.bias"].clone()
        m32.load_state_dict(sd32, strict=True)
    return m32


def run_train(args):
    torch.set_num_threads(2)
    gt_seg = np.load(WORK / "gt_seg.npy")
    idx48 = np.load(WORK / "teacher_idx48.npy")
    sem48 = torch.from_numpy(np.load(WORK / "teacher_sem48.npy").astype(np.float32))
    idx12 = np.arange(0, 600, 50)

    sem157 = dz_render.decode((WORK / "renderer157.bin").read_bytes()).eval()
    model = build_pruned_w32(sem157)

    net = DistortionNet().eval()
    net.load_state_dicts(posenet_sd_path, segnet_sd_path, torch.device("cpu"))
    segnet = net.segnet.eval()
    for p in segnet.parameters():
        p.requires_grad_(False)

    err0, w0 = eval_frames(model, segnet, gt_seg, idx12)
    print(f"[W32] Pruned init idx12 SegNet err: {err0:.8f} ({w0} px)", flush=True)

    rng = np.random.default_rng(2027)
    n_params = sum(p.numel() for p in model.parameters())

    def make_crop_batch(use_teacher: bool):
        ch, cw = 192, 256
        y0 = int(rng.integers(0, 384 - ch + 1))
        x0 = int(rng.integers(0, 512 - cw + 1))
        if use_teacher:
            ti = rng.integers(0, len(idx48), size=2)
            fi = idx48[ti]
            yb = sem48[ti, :, y0:y0 + ch, x0:x0 + cw]
        else:
            fi = rng.integers(0, 600, size=2)
            yb = None
        tb = torch.from_numpy(gt_seg[fi, y0:y0 + ch, x0:x0 + cw]).long()
        return tb, yb, y0, x0

    def make_full_batch(use_teacher: bool):
        if use_teacher:
            ti = rng.integers(0, len(idx48), size=1)
            fi = idx48[ti]
            yb = sem48[ti]
        else:
            fi = rng.integers(0, 600, size=1)
            yb = None
        tb = torch.from_numpy(gt_seg[fi]).long()
        return tb, yb, 0, 0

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
            loss = loss + 0.0003 * F.mse_loss(rgb, yb)
        return loss

    # Quick 60-step RGB healing against teacher_sem48
    t_heal = time.time()
    opt_h = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-5)
    for step in range(1, 61):
        model.train()
        tb, yb, y0, x0 = make_crop_batch(True)
        loss = F.l1_loss(model(tb, y0=y0, x0=x0), yb)
        opt_h.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt_h.step()
    err_h, wh = eval_frames(model, segnet, gt_seg, idx12)
    print(f"[W32] Post-60-step RGB heal ({time.time()-t_heal:.1f}s): idx12 SegNet err={err_h:.8f} ({wh} px)", flush=True)

    # Stage A: 180 crop steps + 25 full-frame steps
    opt = torch.optim.AdamW(model.parameters(), lr=6e-4, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=180, eta_min=5e-5)
    best_a_err = err_h
    best_a_sd = {k: v.detach().clone() for k, v in model.state_dict().items()}

    t0 = time.time()
    for step in range(1, 181):
        model.train()
        tb, yb, y0, x0 = make_crop_batch(step % 2 == 0)
        loss = seg_loss(tb, yb, y0, x0)
        l1 = sum((1e-4 if "pw.weight" in n else 3e-5) * p.abs().sum() for n, p in model.named_parameters()) / n_params
        opt.zero_grad()
        (loss + l1).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if step in (60, 120, 180):
            ev_err, ev_w = eval_frames(model, segnet, gt_seg, idx12)
            print(f"[W32 Stage A] crop step {step:3d}/180 ({time.time()-t0:.1f}s): loss={loss.item():.5f} | idx12 err={ev_err:.8f} ({ev_w} px)", flush=True)
            if ev_err <= best_a_err:
                best_a_err = ev_err
                best_a_sd = {k: v.detach().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_a_sd)
    opt_full = torch.optim.AdamW(model.parameters(), lr=8e-5, weight_decay=0.0)
    for step in range(1, 26):
        model.train()
        tb, yb, y0, x0 = make_full_batch(step % 2 == 0)
        loss = seg_loss(tb, yb, y0, x0)
        l1 = sum((1e-4 if "pw.weight" in n else 3e-5) * p.abs().sum() for n, p in model.named_parameters()) / n_params
        opt_full.zero_grad()
        (loss + l1).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt_full.step()
    ev_err, ev_w = eval_frames(model, segnet, gt_seg, idx12)
    print(f"[W32 Stage A] post-25-fullframe ({time.time()-t0:.1f}s): idx12 err={ev_err:.8f} ({ev_w} px)", flush=True)
    if ev_err <= best_a_err:
        best_a_err = ev_err
        best_a_sd = {k: v.detach().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_a_sd)

    # Stage B: 80 crop + 15 full-frame STE QAT
    with torch.no_grad():
        base_steps = np.array([
            max(float(p.abs().max()) / (20.0 if "pw.weight" in name else 28.0), 1e-4)
            for name, p in model.named_parameters()
        ], dtype=np.float32)
    step_map = {name: float(np.float16(base_steps[i]).astype(np.float32)) for i, (name, _) in enumerate(model.named_parameters())}

    opt_b = torch.optim.AdamW(model.parameters(), lr=2e-4, weight_decay=0.0)
    sched_b = torch.optim.lr_scheduler.CosineAnnealingLR(opt_b, T_max=80, eta_min=2e-5)
    best_b_err = 1e9
    best_b_sd = {k: v.detach().clone() for k, v in model.state_dict().items()}

    t1 = time.time()
    for step in range(1, 81):
        model.train()
        tb, yb, y0, x0 = make_crop_batch(step % 2 == 0)
        p_hat = {}
        rate_pen = torch.tensor(0.0)
        for name, p in model.named_parameters():
            s = step_map[name]
            q = p / s
            p_hat[name] = (q + (q.round() - q).detach()) * s
            lam = 8e-4 if "pw.weight" in name else 2e-4
            rate_pen = rate_pen + lam * torch.log2(1.0 + q.abs()).sum()
        loss = seg_loss(tb, yb, y0, x0, params_dict=p_hat)
        opt_b.zero_grad()
        (loss + rate_pen / n_params).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt_b.step()
        sched_b.step()
        if step in (40, 80):
            with torch.no_grad():
                p_eval = {name: (p / step_map[name]).round() * step_map[name] for name, p in model.named_parameters()}
            ev_err, ev_w = eval_frames_state(model, p_eval, segnet, gt_seg, idx12)
            print(f"[W32 Stage B] crop step {step:3d}/80 ({time.time()-t1:.1f}s): loss={loss.item():.5f} | idx12 QAT err={ev_err:.8f} ({ev_w} px)", flush=True)
            if ev_err <= best_b_err:
                best_b_err = ev_err
                best_b_sd = {k: v.detach().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_b_sd)
    opt_bf = torch.optim.AdamW(model.parameters(), lr=4e-5, weight_decay=0.0)
    for step in range(1, 16):
        model.train()
        tb, yb, y0, x0 = make_full_batch(step % 2 == 0)
        p_hat = {}
        rate_pen = torch.tensor(0.0)
        for name, p in model.named_parameters():
            s = step_map[name]
            q = p / s
            p_hat[name] = (q + (q.round() - q).detach()) * s
            lam = 8e-4 if "pw.weight" in name else 2e-4
            rate_pen = rate_pen + lam * torch.log2(1.0 + q.abs()).sum()
        loss = seg_loss(tb, yb, y0, x0, params_dict=p_hat)
        opt_bf.zero_grad()
        (loss + rate_pen / n_params).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt_bf.step()

    with torch.no_grad():
        p_eval = {name: (p / step_map[name]).round() * step_map[name] for name, p in model.named_parameters()}
    ev_err, ev_w = eval_frames_state(model, p_eval, segnet, gt_seg, idx12)
    print(f"[W32 Stage B] post-15-fullframe ({time.time()-t1:.1f}s): idx12 QAT err={ev_err:.8f} ({ev_w} px)", flush=True)
    if ev_err <= best_b_err:
        best_b_err = ev_err
        best_b_sd = {k: v.detach().clone() for k, v in model.state_dict().items()}

    torch.save({"state_dict": best_b_sd, "base_steps": base_steps, "best_b_err12": best_b_err}, WORK / "omega_w32_qat.pt")
    print(f"[W32] Saved omega_w32_qat.pt (best idx12 QAT err={best_b_err:.8f})", flush=True)


def run_sweep(args):
    torch.set_num_threads(2)
    gt_seg = np.load(WORK / "gt_seg.npy")
    idx12 = np.arange(0, 600, 50)
    idx30 = np.arange(0, 600, 20)

    ckpt = torch.load(WORK / "omega_w32_qat.pt", map_location="cpu", weights_only=False)
    model = OmegaRenderer(width=32, dilations=(1, 1, 2, 4), hk=3, pw_groups=1, use_norm=True)
    model.load_state_dict(ckpt["state_dict"])
    base_steps = ckpt["base_steps"]
    names = [n for n, _ in model.named_parameters()]
    n_params = sum(p.numel() for p in model.parameters())

    net = DistortionNet().eval()
    net.load_state_dicts(posenet_sd_path, segnet_sd_path, torch.device("cpu"))
    segnet = net.segnet.eval()

    combos = [(0.8, 0.8), (1.0, 0.9), (1.2, 1.0), (1.5, 1.0), (1.8, 1.1), (2.2, 1.2)]
    results = []
    print("\n=== [W32] R-D Scale Sweep on idx12 ===", flush=True)
    for a_pw, a_oth in combos:
        steps = np.array([
            np.clip(base_steps[i] * (a_pw if "pw.weight" in names[i] else a_oth), 1e-4, 10.0)
            for i in range(len(names))
        ], dtype=np.float32)
        blob = encode_renderer(model, steps)
        m_q = decode_renderer(blob)
        err12, w12 = eval_frames(m_q, segnet, gt_seg, idx12)
        rd12 = 100.0 * err12 + 25.0 * len(blob) / 37545489.0
        nz = sum(int((p.detach().abs() > 0).sum()) for p in m_q.parameters())
        print(f"  (pw={a_pw:.1f}, oth={a_oth:.1f}): bytes={len(blob):5d} nz={nz:5d}/{n_params} ({100*nz/n_params:4.1f}%) | idx12 err={err12:.8f} ({w12:3d} px) | rd12={rd12:.6f}", flush=True)
        results.append((rd12, a_pw, a_oth, blob, nz))

    results.sort(key=lambda x: x[0])
    print("\n=== [W32] Re-evaluating top 2 on idx30 ===", flush=True)
    best_rd30, best_blob, best_pair, best_err30, best_nz = 1e9, None, None, None, None
    for _, a_pw, a_oth, blob, nz in results[:2]:
        m_q = decode_renderer(blob)
        t0 = time.time()
        err30, w30 = eval_frames(m_q, segnet, gt_seg, idx30)
        dt = time.time() - t0
        rd30 = 100.0 * err30 + 25.0 * len(blob) / 37545489.0
        print(f"  TOP (pw={a_pw:.1f}, oth={a_oth:.1f}): bytes={len(blob):5d}, idx30 err={err30:.8f} ({w30:3d} px), rd30={rd30:.6f}, eval30={dt:.1f}s", flush=True)
        if rd30 < best_rd30:
            best_rd30, best_blob, best_pair, best_err30, best_nz = rd30, blob, (a_pw, a_oth), err30, nz

    m_best = decode_renderer(best_blob)
    t_s = time.time()
    with torch.inference_mode():
        _ = m_best(torch.from_numpy(gt_seg[:6]).long())
    spf = (time.time() - t_s) / 6.0

    (WORK / "omega_w32.bin").write_bytes(best_blob)
    torch.save({
        "cfg": dict(width=32, dilations=(1, 1, 2, 4), hk=3, pw_groups=1, use_norm=True),
        "state_dict": m_best.state_dict(),
        "bytes": len(best_blob),
        "nz": best_nz,
        "n_params": n_params,
        "err30": best_err30,
        "rd30": best_rd30,
        "render_spf": spf,
        "alphas": best_pair,
    }, WORK / "omega_w32.pt")
    print(f"\n[W32] FINAL: bytes={len(best_blob):,}, nz={best_nz}/{n_params} ({100*best_nz/n_params:.1f}%), err30={best_err30:.8f}, score_contrib={best_rd30:.6f}, render_spf={spf:.3f}s", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=["train", "sweep", "all"], default="all")
    args = ap.parse_args()
    if args.phase in ("train", "all"):
        run_train(args)
    if args.phase in ("sweep", "all"):
        run_sweep(args)


if __name__ == "__main__":
    main()
