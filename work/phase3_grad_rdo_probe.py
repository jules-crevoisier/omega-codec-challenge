#!/usr/bin/env python3
import subprocess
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
from omega_render import decode_renderer


def load_active_renderer():
    blob = (WORK / "active_renderer.bin").read_bytes()
    if blob[:3] == b"OR1":
        return decode_renderer(blob).eval()
    return dz_render.decode(blob).eval()


def render_from_oh(renderer, oh: torch.Tensor) -> torch.Tensor:
    coords = renderer.coords.expand(oh.shape[0], -1, -1, -1)
    x = renderer.mix(torch.cat([oh, coords], dim=1))
    for blk in renderer.blocks:
        if hasattr(blk, "film") and blk.film is not None:
            raise ValueError("film not supported")
        if hasattr(blk, "norm") and blk.norm is not None:
            r = blk.norm(blk.pw(blk.dw(x)))
        else:
            r = blk.pw(blk.dw(x))
        x = x + F.gelu(r)
    return torch.sigmoid(renderer.head(F.gelu(x))) * 255.0


def eval_12f(renderer, segnet, tok12: np.ndarray, gt12: np.ndarray, idx12: np.ndarray, params_tcm: list, tag: str):
    with torch.inference_mode():
        t_t = torch.from_numpy(tok12).long()
        rgb = renderer(t_t, torch.from_numpy(idx12))
        pred = segnet(rgb).argmax(dim=1).numpy().astype(np.uint8)
    wrong = int((pred != gt12).sum())
    seg_err = wrong / gt12.size

    p_u8 = WORK / f"_probe_{tag}.u8"
    p_tcm = WORK / f"_probe_{tag}.tcm"
    tok12.tofile(p_u8)
    subprocess.check_call([str(WORK / "tcm_cli"), "e", str(p_u8), str(p_tcm), *params_tcm], stderr=subprocess.DEVNULL)
    tcm_b = p_tcm.stat().st_size
    p_u8.unlink(missing_ok=True)
    p_tcm.unlink(missing_ok=True)
    return wrong, seg_err, tcm_b


def grad_round(renderer, segnet, tok12: np.ndarray, gt12: np.ndarray, idx12: np.ndarray, ks: list, nms_radius: int = 2):
    """Compute oh.grad on each frame in idx12 and return candidate token maps for each K in ks."""
    N, H, W = tok12.shape
    candidates = {k: tok12.copy() for k in ks}
    t0 = time.time()
    for i in range(N):
        tok_t = torch.from_numpy(tok12[i:i + 1]).long()
        gt_t = torch.from_numpy(gt12[i:i + 1]).long()
        oh = F.one_hot(tok_t, 5).permute(0, 3, 1, 2).float().requires_grad_(True)
        rgb = render_from_oh(renderer, oh)
        logits = segnet(rgb)
        with torch.no_grad():
            pred = logits.argmax(dim=1)
            top2 = logits.topk(2, dim=1).values
            margin = top2[:, 0] - top2[:, 1]
            wt = torch.zeros((1, H, W), dtype=torch.float32)
            wt = torch.where((pred == gt_t) & (margin < 0.8), torch.tensor(0.15), wt)
            wt = torch.where(pred != gt_t, torch.tensor(1.0), wt)
            err_mask = (pred != gt_t).float()[:, None]
            near_err = (F.max_pool2d(err_mask, kernel_size=9, stride=1, padding=4)[0, 0] > 0).numpy()

        loss = (F.cross_entropy(logits, gt_t, reduction="none") * wt).sum()
        loss.backward()
        g = oh.grad[0].detach().numpy()  # (5, H, W)
        cur = tok12[i]
        g_cur = np.take_along_axis(g, cur[None], axis=0)[0]
        c_best = np.argmin(g, axis=0)
        g_best = np.take_along_axis(g, c_best[None], axis=0)[0]
        gain = (g_cur - g_best) * near_err * (c_best != cur)

        ys, xs = np.where(gain > 0)
        order = np.argsort(gain[ys, xs])[::-1]

        chosen = []
        blocked = np.zeros((H, W), dtype=bool)
        max_k = max(ks)
        for o in order:
            y, x = int(ys[o]), int(xs[o])
            if blocked[y, x]:
                continue
            chosen.append((y, x, int(c_best[y, x])))
            if nms_radius > 0:
                y0, y1 = max(0, y - nms_radius), min(H, y + nms_radius + 1)
                x0, x1 = max(0, x - nms_radius), min(W, x + nms_radius + 1)
                blocked[y0:y1, x0:x1] = True
            if len(chosen) >= max_k:
                break

        for k in ks:
            for (y, x, c_new) in chosen[:k]:
                candidates[k][i, y, x] = c_new
    print(f"  grad_round computed in {time.time()-t0:.1f}s (nms_r={nms_radius})", flush=True)
    return candidates


def main():
    torch.set_num_threads(2)
    gt_seg = np.load(WORK / "gt_seg.npy")
    idx12 = np.arange(0, 600, 50)
    gt12 = gt_seg[idx12].copy()
    params_tcm = (WORK / "ref_pr158/encoder_params.txt").read_text().split()

    renderer = load_active_renderer()
    for p in renderer.parameters():
        p.requires_grad_(False)
    net = DistortionNet().eval()
    net.load_state_dicts(posenet_sd_path, segnet_sd_path, torch.device("cpu"))
    segnet = net.segnet.eval()
    for p in segnet.parameters():
        p.requires_grad_(False)

    # Verify render_from_oh exactness
    with torch.no_grad():
        t0 = torch.from_numpy(gt12[:2]).long()
        oh0 = F.one_hot(t0, 5).permute(0, 3, 1, 2).float()
        diff_oh = float((render_from_oh(renderer, oh0) - renderer(t0, torch.arange(2))).abs().max())
        assert diff_oh < 1e-5, f"render_from_oh mismatch: {diff_oh}"
        print(f"render_from_oh exactness check OK (max_diff={diff_oh:.2e})", flush=True)

    w0, err0, b0 = eval_12f(renderer, segnet, gt12, gt12, idx12, params_tcm, "r0")
    print(f"\nRound 0 (baseline gt_seg, 12f): wrong={w0} px, seg_err={err0:.8f}, tcm12={b0:,} B", flush=True)

    ks = [15, 35, 70, 120]
    cands = grad_round(renderer, segnet, gt12, gt12, idx12, ks, nms_radius=2)

    best_k, best_delta, best_tok = None, 1e9, None
    for k in ks:
        wk, errk, bk = eval_12f(renderer, segnet, cands[k], gt12, idx12, params_tcm, f"r1_k{k}")
        flips = int((cands[k] != gt12).sum())
        delta_sc = 100.0 * (errk - err0) + 25.0 * ((bk - b0) * 50.0) / 37545489.0
        print(f"Round 1 K={k:3d}: wrong={wk:3d} ({wk-w0:+d}), seg_err={errk:.8f}, flips={flips:4d}, tcm12={bk:,} B ({bk-b0:+d} B) | proj_600f_delta={delta_sc:+.6f}", flush=True)
        if delta_sc < best_delta:
            best_delta, best_k, best_tok = delta_sc, k, cands[k]

    # Also test Round 2 from best_k
    print(f"\nRunning Round 2 from best Round 1 (K={best_k})...", flush=True)
    cands2 = grad_round(renderer, segnet, best_tok, gt12, idx12, [best_k], nms_radius=2)
    w2, err2, b2 = eval_12f(renderer, segnet, cands2[best_k], gt12, idx12, params_tcm, f"r2_k{best_k}")
    flips2 = int((cands2[best_k] != gt12).sum())
    delta_sc2 = 100.0 * (err2 - err0) + 25.0 * ((b2 - b0) * 50.0) / 37545489.0
    print(f"Round 2 K={best_k:3d}: wrong={w2:3d} ({w2-w0:+d}), seg_err={err2:.8f}, flips={flips2:4d}, tcm12={b2:,} B ({b2-b0:+d} B) | proj_600f_delta={delta_sc2:+.6f}", flush=True)


if __name__ == "__main__":
    main()
