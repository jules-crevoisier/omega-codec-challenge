#!/usr/bin/env python3
from __future__ import annotations

import copy
import os
import subprocess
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
H, W = 384, 512


class TinyCausalCNN(nn.Module):
    def __init__(self, hid: int = 16):
        super().__init__()
        # Strict causal 5x5 mask on cur (dy < 0 or (dy == 0 and dx < 0)) -> 12 active taps
        mask = torch.zeros((1, 1, 5, 5), dtype=torch.float32)
        for dy in range(5):
            for dx in range(5):
                if (dy < 2) or (dy == 2 and dx < 2):
                    mask[0, 0, dy, dx] = 1.0
        self.register_buffer("cmask", mask, persistent=False)

        # Masked causal 5x5 conv on cur (5 classes -> hid) + depthwise 5x5 on pv & cmap (5+5=10)
        self.cur_causal = nn.Conv2d(5, hid, kernel_size=5, padding=2, bias=False)
        self.ctx_dw = nn.Conv2d(10, 10, kernel_size=5, padding=2, groups=10, bias=False)
        self.ctx_pw = nn.Conv2d(12, hid, kernel_size=1, bias=True)  # pv_dw(5) + cmap_dw(5) + coords(2)
        self.mid = nn.Conv2d(hid, hid, kernel_size=1, bias=True)
        self.head = nn.Conv2d(hid, 5, kernel_size=1, bias=True)

        yy, xx = torch.meshgrid(torch.linspace(-1.0, 1.0, H), torch.linspace(-1.0, 1.0, W), indexing="ij")
        self.register_buffer("coords", torch.stack([xx, yy])[None], persistent=False)

    def forward(self, cur_oh: torch.Tensor, pv_oh: torch.Tensor, cm_oh: torch.Tensor) -> torch.Tensor:
        w_masked = self.cur_causal.weight * self.cmask
        h_cur = F.conv2d(cur_oh, w_masked, bias=None, padding=2)
        pv_cm_dw = self.ctx_dw(torch.cat([pv_oh, cm_oh], dim=1))
        coords = self.coords.expand(len(cur_oh), -1, -1, -1)
        h_ctx = self.ctx_pw(torch.cat([pv_cm_dw, coords], dim=1))
        x = F.gelu(h_cur + h_ctx)
        x = x + F.gelu(self.mid(x))
        return self.head(x)


def quantize_pack(model: TinyCausalCNN) -> tuple[TinyCausalCNN, bytes, int]:
    qm = copy.deepcopy(model).eval()
    scales = []
    q_bytes = bytearray()
    n_active_weights = 0
    cm_bool = (model.cmask.squeeze().cpu().numpy() > 0.5)
    with torch.no_grad():
        for name, p in qm.named_parameters():
            arr = p.detach().cpu().numpy().astype(np.float32)
            if name == "cur_causal.weight":
                arr = arr * cm_bool[None, None, :, :]
                active = arr[:, :, cm_bool]
            else:
                active = arr.reshape(-1)
            n_active_weights += int(active.size)
            mx = float(np.abs(active).max())
            s = mx / 127.0 if mx > 0.0 else 0.0
            if s > 0.0:
                qi = np.clip(np.round(active / s), -127, 127).astype(np.int8)
                deq = qi.astype(np.float32) * s
                if name == "cur_causal.weight":
                    new_arr = np.zeros_like(arr)
                    new_arr[:, :, cm_bool] = deq.reshape(arr.shape[0], arr.shape[1], 12)
                    p.copy_(torch.from_numpy(new_arr))
                else:
                    p.copy_(torch.from_numpy(deq.reshape(arr.shape)))
            else:
                qi = np.zeros(active.shape, dtype=np.int8)
            scales.append(s)
            q_bytes.extend(qi.tobytes())
    raw = np.asarray(scales, dtype="<f4").tobytes() + bytes(q_bytes)
    comp = zlib.compress(raw, 9)
    return qm, comp, n_active_weights


def active_mask_60(tok: np.ndarray, cmap: np.ndarray) -> np.ndarray:
    m = np.ones_like(tok, dtype=bool)
    p = np.pad(tok, ((0, 0), (1, 1), (1, 1)), constant_values=5)
    cW = p[:, 1:-1, :-2]
    cN = p[:, :-2, 1:-1]
    cNW = p[:, :-2, :-2]
    cNE = p[:, :-2, 2:]
    unif = (cW < 5) & (cN == cW) & (cNW == cW) & (cNE == cW)
    for k in range(1, len(tok)):
        t1C = tok[k - 1]
        cm1C = cmap[k]
        cm_g = np.where(cm1C < 5, cm1C, t1C)
        unif[k] &= (t1C == cW[k]) & (cm_g == cW[k])
    unif[0] &= True
    return ~unif


def main():
    torch.set_num_threads(2)
    torch.manual_seed(0)
    t0 = time.time()

    tok = np.load(WORK / "tok_p3c_600.npy")[:60].copy()
    p_in = Path("/tmp/e3_p3c_60.u8")
    p_in.write_bytes(np.ascontiguousarray(tok, dtype=np.uint8).tobytes())
    params = (WORK / "ref_pr158/encoder_params.txt").read_text().split()

    # Baseline bnn=8 lr2=20 apmr=8 on 60f AND dump cmap60
    p_base = Path("/tmp/e3_base.tcm")
    p_cmap = Path("/tmp/e3_cmap60.u8")
    env = os.environ.copy()
    env["TCM_CMAP"] = str(p_cmap)
    res_b = subprocess.run(
        ["./work/tcm_v3_cli", "e", str(p_in), str(p_base), *params, "lr2=20", "apmr=8", "bnn=8"],
        check=True,
        env=env,
        capture_output=True,
        text=True,
    )
    sz_bnn8 = p_base.stat().st_size
    p_base.unlink(missing_ok=True)
    print(f"[Baseline 60f bnn=8 lr2=20 apmr=8] {sz_bnn8} B ({time.time()-t0:.1f}s)\n{res_b.stderr.strip()}", flush=True)

    cmap_all = np.fromfile(p_cmap, dtype=np.uint8).reshape(60, 3, H, W)
    cmap = cmap_all[:, 0].copy()
    p_cmap.unlink(missing_ok=True)

    pv = np.full_like(tok, 5)
    pv[1:] = tok[:-1]
    act = active_mask_60(tok, cmap)
    print(f"Active boundary pixels across 60f: {int(act.sum()):,} ({100.0*act.mean():.2f}%)", flush=True)

    def make_oh(arr_u8: np.ndarray) -> torch.Tensor:
        valid = torch.from_numpy(arr_u8 < 5).unsqueeze(1).float()
        clamped = torch.from_numpy(np.minimum(arr_u8, 4)).long()
        return F.one_hot(clamped, 5).permute(0, 3, 1, 2).float() * valid

    model = TinyCausalCNN(hid=16).train()
    opt = torch.optim.Adam(model.parameters(), lr=1e-2)
    rng = np.random.default_rng(7)
    n_steps = 25
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_steps, eta_min=1e-3)

    t_tr = time.time()
    for step in range(1, n_steps + 1):
        bi = rng.choice(60, size=6, replace=False)
        cur_oh = make_oh(tok[bi])
        pv_oh = make_oh(pv[bi])
        cm_oh = make_oh(cmap[bi])
        tgt = torch.from_numpy(tok[bi]).long()
        am = torch.from_numpy(act[bi])

        logits = model(cur_oh, pv_oh, cm_oh)  # (6, 5, H, W)
        ce_map = F.cross_entropy(logits, tgt, reduction="none")
        loss = ce_map[am].mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        if step in (1, 10, 20, 25):
            bits_per_act = float(loss.item()) / np.log(2.0)
            act_bytes = bits_per_act * int(act.sum()) / 8.0
            print(f"  CNN train step {step:2d}/{n_steps} ({time.time()-t_tr:.1f}s): {bits_per_act:.3f} b/active_px (est ~{act_bytes:.0f} B)", flush=True)

    qm, zcomp, n_act_w = quantize_pack(model)
    print(f"Quantized TinyCausalCNN: {n_act_w} active weights, int8+zlib={len(zcomp)} B", flush=True)

    # Evaluate exact Q8 log2-probs for all 60 frames
    probs_q8 = np.empty((60, H, W, 5), dtype=np.int16)
    tot_bits = 0.0
    qm.eval()
    with torch.inference_mode():
        for s in range(0, 60, 6):
            sl = slice(s, s + 6)
            logits = qm(make_oh(tok[sl]), make_oh(pv[sl]), make_oh(cmap[sl]))
            lp = F.log_softmax(logits, dim=1).clamp_min(np.log(1e-4))
            log2p = (lp / np.log(2.0)).permute(0, 2, 3, 1).numpy()  # (6, H, W, 5)
            # Standalone active loss
            t_sub = tok[sl]
            am_sub = act[sl]
            sel_lp = np.take_along_axis(log2p, t_sub[..., None], axis=-1)[..., 0]
            tot_bits += float((-sel_lp[am_sub]).sum())
            q8 = np.clip(np.round(log2p * 256.0), -8192, 0).astype(np.int16)
            probs_q8[sl] = q8

    print(f"Quantized Q8 standalone active_bytes={tot_bits/8.0:.1f} B ({tot_bits/max(int(act.sum()),1):.3f} b/active_px)", flush=True)

    p_q8 = Path("/tmp/e3_cnn60.q8")
    p_q8.write_bytes(np.ascontiguousarray(probs_q8, dtype="<i2").tobytes())
    p_out = Path("/tmp/e3_offcnn.tcm")
    env2 = os.environ.copy()
    env2["TCM_NN"] = str(p_q8)
    subprocess.run(
        ["./work/tcm_v3_cli", "e", str(p_in), str(p_out), *params, "lr2=20", "apmr=8", "bnn=0"],
        check=True,
        env=env2,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    sz_cnn = p_out.stat().st_size
    diff60 = sz_cnn - sz_bnn8
    net600 = 10 * diff60 + len(zcomp)
    d_sc = 25.0 * net600 / 37545489.0
    print(
        f"[TCM_NN + TinyCausalCNN 60f] stream={sz_cnn} B (vs bnn=8 {sz_bnn8} B -> {diff60:+d} B / 60f) | "
        f"+ model={len(zcomp)} B -> NET 600f={net600:+d} B (d_score={d_sc:+.6f})",
        flush=True,
    )

    p_in.unlink(missing_ok=True)
    p_q8.unlink(missing_ok=True)
    p_out.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
