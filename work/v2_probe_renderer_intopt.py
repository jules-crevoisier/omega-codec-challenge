#!/usr/bin/env python3
from __future__ import annotations

import copy
import struct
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


class DzEncoder:
    def __init__(self):
        self.low = 0
        self.range = 0xFFFFFFFF
        self.buf = bytearray()

    def _emit(self, top: int):
        if top > 0xFF:
            i = len(self.buf) - 1
            while i >= 0 and self.buf[i] == 0xFF:
                self.buf[i] = 0
                i -= 1
            if i >= 0:
                self.buf[i] += 1
            else:
                self.buf.insert(0, 1)
            top &= 0xFF
        self.buf.append(top)

    def bit(self, model, val: int) -> int:
        bound = (self.range >> 12) * model.p0()
        if not val:
            self.range = bound
        else:
            self.low += bound
            self.range -= bound
        model.update(val)
        while self.range < (1 << 24):
            self._emit(self.low >> 24)
            self.low = (self.low << 8) & 0xFFFFFFFF
            self.range = (self.range << 8) & 0xFFFFFFFF
        return val

    def finish(self) -> bytes:
        for _ in range(4):
            self._emit(self.low >> 24)
            self.low = (self.low << 8) & 0xFFFFFFFF
        while len(self.buf) > 4 and self.buf[-1] == 0:
            self.buf.pop()
        return bytes(self.buf)


def encode_dz_render(q_dict: dict[str, np.ndarray], model_tmpl, steps_157: np.ndarray) -> bytes:
    shapes = dz_render.shapes_of(model_tmpl)
    enc = DzEncoder()
    dz_render._pass(enc, shapes, q_dict)
    hdr = struct.pack("<BBBB", 64, 3, 0, 4) + bytes((1, 1, 2, 4))
    steps_f16 = np.asarray(steps_157, dtype="<f2")
    return hdr + steps_f16.tobytes() + enc.finish()


@torch.inference_mode()
def eval_val(model, segnet, tok_arr: np.ndarray, gt_seg: np.ndarray, idx: np.ndarray, batch_size: int = 6):
    model.eval()
    wrong = 0
    total = len(idx) * 384 * 512
    idx0 = torch.arange(batch_size)
    for s in range(0, len(idx), batch_size):
        b_idx = idx[s : s + batch_size]
        tb = torch.from_numpy(tok_arr[b_idx]).long()
        gb = torch.from_numpy(gt_seg[b_idx]).long()
        rgb = model(tb, idx0[: len(b_idx)])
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

    q0 = {
        name: np.round(p.detach().cpu().numpy() / steps_157[i]).astype(np.int64)
        for i, (name, p) in enumerate(r157.named_parameters())
    }
    blob_rt = encode_dz_render(q0, r157, steps_157)
    r_rt = dz_render.decode(blob_rt).eval()
    max_w_diff = max(float((p1 - p2).abs().max()) for p1, p2 in zip(r157.parameters(), r_rt.parameters()))
    print(f"Step-0 dz_render round-trip: orig={len(blob157)} B, re={len(blob_rt)} B, max_w_diff={max_w_diff:.2e}", flush=True)
    assert max_w_diff == 0.0

    gt_seg = np.load(WORK / "gt_seg.npy")
    tok_p3c = np.load(WORK / "tok_p3c_600.npy")
    pred_p3c = np.load(WORK / "pred_p3c_600.npy")

    val_idx = np.arange(12, 600, 25)  # 24 frames
    train_idx = np.setdiff1d(np.arange(600), val_idx)
    pf_wrong = (pred_p3c != gt_seg).sum(axis=(1, 2)).astype(np.float64)
    w_err = pf_wrong[train_idx] + 5.0
    train_p = 0.5 * (1.0 / len(train_idx)) + 0.5 * (w_err / w_err.sum())

    net = DistortionNet().eval()
    net.load_state_dicts(posenet_sd_path, segnet_sd_path, torch.device("cpu"))
    segnet = net.segnet.eval().to(memory_format=torch.channels_last)
    for p in segnet.parameters():
        p.requires_grad_(False)

    r157_cl = copy.deepcopy(r157).to(memory_format=torch.channels_last).eval()
    w0_p3c, e0_p3c = eval_val(r157_cl, segnet, tok_p3c, gt_seg, val_idx)
    w0_gt, e0_gt = eval_val(r157_cl, segnet, gt_seg, gt_seg, val_idx)
    rd0 = 100.0 * e0_p3c + 25.0 * len(blob157) / 37545489.0
    print(
        f"[Step-0 Baseline] bytes={len(blob157):,} | val_wrong_p3c={w0_p3c} px ({100*e0_p3c:.6f}) | "
        f"val_wrong_gt={w0_gt} px ({100*e0_gt:.6f}) | rd0={rd0:.6f}",
        flush=True,
    )

    best_rd = rd0
    best_blob = blob157
    best_state = {k: v.detach().cpu().clone() for k, v in r157.state_dict().items()}
    best_tag = "Step-0"

    # ==================== METHOD 1: Gradient-Ranked +-1 Integer Bin Coordinate Snap ====================
    print("\n=== METHOD 1: Gradient-Ranked +-1 Integer Bin Coordinate Snap ===", flush=True)
    m1 = dz_render.decode(blob157).to(memory_format=torch.channels_last).train()
    m1.zero_grad()
    # Select 12 high-error training frames
    top_hard = train_idx[np.argsort(pf_wrong[train_idx])[::-1][:12]]
    idx0_b2 = torch.arange(2)
    for s in range(0, 12, 2):
        bi = top_hard[s : s + 2]
        tb = torch.from_numpy(tok_p3c[bi]).long()
        gb = torch.from_numpy(gt_seg[bi]).long()
        rgb = m1(tb, idx0_b2)
        logits = segnet(rgb)
        with torch.no_grad():
            pred = logits.argmax(1)
            top2 = logits.topk(2, dim=1).values
            marg = top2[:, 0] - top2[:, 1]
            wt = torch.full_like(marg, 0.005)
            wt = torch.where(marg < 2.5, torch.tensor(0.2), wt)
            wt = torch.where((pred == gb) & (marg < 1.0), torch.tensor(2.0), wt)
            wt = torch.where(pred != gb, torch.tensor(15.0), wt)
        loss = (F.cross_entropy(logits, gb, reduction="none") * wt).sum() / wt.sum() / 6.0
        loss.backward()
    print(f"  Accumulated exact grad on 12 hard frames ({time.time()-t0:.1f}s)", flush=True)

    # Flatten gradient scores
    items = []
    for i, (name, p) in enumerate(m1.named_parameters()):
        g_np = p.grad.detach().cpu().numpy()
        step_v = float(steps_157[i])
        sc = np.abs(g_np) * step_v
        sgn = np.sign(g_np).astype(np.int64)
        qi = q0[name]
        for idx_flat in np.ndindex(qi.shape):
            s_dir = int(sgn[idx_flat])
            if s_dir == 0:
                continue
            q_cur = int(qi[idx_flat])
            q_new = q_cur - s_dir
            toward_zero = abs(q_new) < abs(q_cur)
            items.append((float(sc[idx_flat]), toward_zero, name, idx_flat, q_new))
    items.sort(key=lambda z: z[0], reverse=True)

    def eval_qdict(tag: str, qd: dict[str, np.ndarray], check_gt: bool = False):
        nonlocal best_rd, best_blob, best_state, best_tag
        bl = encode_dz_render(qd, r157, steps_157)
        mq = dz_render.decode(bl).eval().to(memory_format=torch.channels_last)
        wp, ep = eval_val(mq, segnet, tok_p3c, gt_seg, val_idx)
        wg_str = ""
        if check_gt:
            wg, _ = eval_val(mq, segnet, gt_seg, gt_seg, val_idx)
            wg_str = f" | val_wrong_gt={wg} px ({wg-w0_gt:+d})"
        rd = 100.0 * ep + 25.0 * len(bl) / 37545489.0
        changed = sum(int((qd[n] != q0[n]).sum()) for n in q0)
        print(
            f"  [{tag:20s}] ({time.time()-t0:5.1f}s): bytes={len(bl):,} ({len(bl)-len(blob157):+4d}) | "
            f"bins_chg={changed:4d} | val_wrong_p3c={wp:3d} px ({wp-w0_p3c:+4d}){wg_str} | "
            f"rd={rd:.6f} (d_score={rd-rd0:+.6f})",
            flush=True,
        )
        if rd < best_rd:
            best_rd = rd
            best_blob = bl
            best_state = {k: v.detach().cpu().clone() for k, v in mq.state_dict().items()}
            best_tag = tag
        return rd

    for K in (30, 100, 300, 800, 2000):
        qd = {k: v.copy() for k, v in q0.items()}
        for _sc, _tz, name, idx_flat, q_new in items[:K]:
            qd[name][idx_flat] = q_new
        eval_qdict(f"M1_snap_K={K}", qd, check_gt=(K in (100, 300, 800)))

    tz_items = [it for it in items if it[1]]
    print(f"  Rate-reducing candidates (|q_new| < |q_cur|): {len(tz_items):,}", flush=True)
    for K in (200, 600, 1500):
        qd = {k: v.copy() for k, v in q0.items()}
        for _sc, _tz, name, idx_flat, q_new in tz_items[:K]:
            qd[name][idx_flat] = q_new
        eval_qdict(f"M1_rate_K={K}", qd, check_gt=False)

    # ==================== METHOD 2: Step-Scaled LR Float Warmstart + Bin-Crossing STE QAT ====================
    print("\n=== METHOD 2: Step-Scaled LR Float Warmstart (12s) + STE QAT (12s) ===", flush=True)
    m2 = dz_render.decode(blob157).to(memory_format=torch.channels_last).train()
    theta0 = {n: p.detach().clone() for n, p in m2.named_parameters()}
    param_list = list(m2.named_parameters())
    param_groups = [{"params": [p], "lr": 0.04 * float(steps_157[i])} for i, (_n, p) in enumerate(param_list)]
    opt2 = torch.optim.AdamW(param_groups, weight_decay=0.0)
    step_map = {n: float(steps_157[i]) for i, (n, _) in enumerate(param_list)}
    n_pw = sum(p.numel() for n, p in param_list if "pw.weight" in n)

    idx0_tr = torch.arange(2)
    for st in range(1, 13):
        m2.train()
        bi = rng.choice(train_idx, size=2, replace=False, p=train_p)
        tb = torch.from_numpy(tok_p3c[bi]).long()
        gb = torch.from_numpy(gt_seg[bi]).long()
        rgb = m2(tb, idx0_tr)
        logits = segnet(rgb)
        with torch.no_grad():
            pred = logits.argmax(1)
            top2 = logits.topk(2, dim=1).values
            marg = top2[:, 0] - top2[:, 1]
            wt = torch.full_like(marg, 0.005)
            wt = torch.where(marg < 2.5, torch.tensor(0.2), wt)
            wt = torch.where((pred == gb) & (marg < 1.0), torch.tensor(2.0), wt)
            wt = torch.where(pred != gb, torch.tensor(15.0), wt)
            bw = int((pred != gb).sum().item())
        ce = (F.cross_entropy(logits, gb, reduction="none") * wt).sum() / wt.sum()
        reg = 5e-5 * sum((p - theta0[n]).pow(2).sum() for n, p in m2.named_parameters())
        loss = ce + reg
        opt2.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m2.parameters(), 1.0)
        opt2.step()
        print(f"  [M2-Float] st={st:2d}/12 ({time.time()-t0:5.1f}s): ce={ce.item():.5f} bw={bw}", flush=True)

    # Eval Step-12 float and quantized
    m2_eval = copy.deepcopy(m2).eval()
    wf12, ef12 = eval_val(m2_eval, segnet, tok_p3c, gt_seg, val_idx)
    print(f"  [M2 Float st=12] val_wrong_p3c={wf12} px ({wf12-w0_p3c:+d}) | seg100={100*ef12:.6f}", flush=True)
    qd12 = {n: np.round(p.detach().cpu().numpy() / step_map[n]).astype(np.int64) for n, p in m2.named_parameters()}
    eval_qdict("M2_Q_st12", qd12, check_gt=True)

    # Stage 2: 12 STE QAT steps with LR annealing from 0.06 * step -> 0.015 * step
    for i, (_n, p) in enumerate(param_list):
        opt2.param_groups[i]["lr"] = 0.06 * float(steps_157[i])
    sched2 = torch.optim.lr_scheduler.CosineAnnealingLR(opt2, T_max=12, eta_min=0.0)
    # Adjust per-group eta_min via LambdaLR instead
    lrs0 = [0.06 * float(steps_157[i]) for i in range(len(param_list))]
    opt2 = torch.optim.AdamW([{"params": [p], "lr": lrs0[i]} for i, (_n, p) in enumerate(param_list)], weight_decay=0.0)
    sched2 = torch.optim.lr_scheduler.CosineAnnealingLR(opt2, T_max=12, eta_min=1e-5)

    for st in range(13, 25):
        m2.train()
        # Quantize via STE on detached parameter copy weights manually via functional forward?
        # Simpler & preserves m2.coords: temporarily swap data with STE or hook — use STE copy in forward:
        with torch.no_grad():
            w_float = {n: p.data.clone() for n, p in m2.named_parameters()}
            for n, p in m2.named_parameters():
                s = step_map[n]
                p.data.copy_(torch.round(p.data / s) * s)
        bi = rng.choice(train_idx, size=2, replace=False, p=train_p)
        tb = torch.from_numpy(tok_p3c[bi]).long()
        gb = torch.from_numpy(gt_seg[bi]).long()
        rgb = m2(tb, idx0_tr)
        logits = segnet(rgb)
        with torch.no_grad():
            pred = logits.argmax(1)
            top2 = logits.topk(2, dim=1).values
            marg = top2[:, 0] - top2[:, 1]
            wt = torch.full_like(marg, 0.005)
            wt = torch.where(marg < 2.5, torch.tensor(0.2), wt)
            wt = torch.where((pred == gb) & (marg < 1.0), torch.tensor(2.0), wt)
            wt = torch.where(pred != gb, torch.tensor(15.0), wt)
            bw = int((pred != gb).sum().item())
        ce = (F.cross_entropy(logits, gb, reduction="none") * wt).sum() / wt.sum()
        opt2.zero_grad()
        ce.backward()
        # Restore float weights before optimizer step + add gentle rate decay on pw.weight
        with torch.no_grad():
            for n, p in m2.named_parameters():
                p.data.copy_(w_float[n])
                if "pw.weight" in n and p.grad is not None:
                    s = step_map[n]
                    p.grad.add_(1.5e-4 / n_pw * torch.sign(p.data) / (s + torch.abs(p.data)))
                if p.grad is not None:
                    p.grad.add_(1e-4 * (p.data - theta0[n]))
        torch.nn.utils.clip_grad_norm_(m2.parameters(), 1.0)
        opt2.step()
        sched2.step()
        print(f"  [M2-STE]   st={st:2d}/24 ({time.time()-t0:5.1f}s): ce={ce.item():.5f} bw={bw}", flush=True)
        if st in (18, 24):
            qds = {n: np.round(p.detach().cpu().numpy() / step_map[n]).astype(np.int64) for n, p in m2.named_parameters()}
            eval_qdict(f"M2_QAT_st{st}", qds, check_gt=True)

    print(f"\nBEST OVERALL: {best_tag} | rd={best_rd:.6f} (vs Step-0 {rd0:.6f}, d_score={best_rd-rd0:+.6f})", flush=True)
    if best_rd < rd0:
        (WORK / "v2_renderer_best.bin").write_bytes(best_blob)
        torch.save({"state_dict": best_state, "steps": steps_157, "tag": best_tag, "rd": best_rd}, WORK / "v2_renderer_best.pt")
        print("Saved work/v2_renderer_best.{bin,pt}", flush=True)


if __name__ == "__main__":
    main()
