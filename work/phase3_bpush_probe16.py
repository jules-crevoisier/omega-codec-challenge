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

from modules import DistortionNet, segnet_sd_path, posenet_sd_path
from phase3_rdo_probe24 import (
    H, W, load_active_renderer, eval_24f, seg_eval_only, dilate5x5, proj_delta
)


@torch.inference_mode()
def seg_forward_margin(renderer, segnet, tok: np.ndarray, batch_size: int = 8):
    N = len(tok)
    pred = np.empty((N, H, W), dtype=np.uint8)
    margin = np.empty((N, H, W), dtype=np.float32)
    for s in range(0, N, batch_size):
        e = min(s + batch_size, N)
        t_b = torch.from_numpy(tok[s:e]).long()
        i_b = torch.arange(s, e)
        rgb = renderer(t_b, i_b)
        logits = segnet(rgb)
        top2 = logits.topk(2, dim=1)
        pred[s:e] = top2.indices[:, 0].numpy().astype(np.uint8)
        margin[s:e] = (top2.values[:, 0] - top2.values[:, 1]).numpy().astype(np.float32)
    return pred, margin


def main():
    torch.set_num_threads(2)
    gt16 = np.load(WORK / "gt_seg.npy")[100:116].copy()
    params_tcm = (WORK / "ref_pr158/encoder_params.txt").read_text().split()

    renderer = load_active_renderer()
    for p in renderer.parameters():
        p.requires_grad_(False)
    net = DistortionNet().eval()
    net.load_state_dicts(posenet_sd_path, segnet_sd_path, torch.device("cpu"))
    segnet = net.segnet.eval()
    for p in segnet.parameters():
        p.requires_grad_(False)

    # Stage 0 Baseline
    w0, err0, b0, pred, _pfw0, _ = eval_24f(renderer, segnet, gt16, gt16, params_tcm, "bp_b0", get_bits=False)
    print(f"Stage 0 Baseline (gt_seg[100:116]): wrong={w0} px, seg_err={err0:.8f}, tcm16={b0:,} B", flush=True)

    # Stage 3A: Forward-Only Closed-Loop Boundary-Push Pre-Distortion
    print("\n=== Stage 3A: Forward-Only Boundary-Push Pre-Distortion ===", flush=True)
    NBR4 = [(0, -1), (0, 1), (-1, 0), (1, 0)]
    NBR8 = [(0, -1), (0, 1), (-1, 0), (1, 0), (-1, -1), (-1, 1), (1, -1), (1, 1)]
    NBR12 = NBR8 + [(0, -2), (0, 2), (-2, 0), (2, 0)]
    schedules = [
        (1, NBR4, 1, True),
        (2, NBR8, 1, True),
        (3, NBR12, 2, True),
        (4, NBR8, 1, False),
    ]

    tok = gt16.copy()
    pred, margin = seg_forward_margin(renderer, segnet, tok, batch_size=8)
    tried = set()
    N = len(gt16)
    t_3a = time.time()

    for r_id, offsets, max_per_err, req_B in schedules:
        err_mask = (pred != gt16)
        best_prop = {}
        for i in range(N):
            eys, exs = np.where(err_mask[i])
            for y, x in zip(eys, exs):
                y, x = int(y), int(x)
                A = int(gt16[i, y, x])
                B = int(pred[i, y, x])
                cands = []
                for dy, dx in offsets:
                    ny, nx = y + dy, x + dx
                    if not (0 <= ny < H and 0 <= nx < W):
                        continue
                    if err_mask[i, ny, nx]:
                        continue
                    cur_n = int(tok[i, ny, nx])
                    if req_B:
                        if cur_n != B:
                            continue
                    else:
                        if cur_n == A:
                            continue
                    if (i, ny, nx, A) in tried:
                        continue
                    sp_cnt = 0
                    for oy, ox in ((ny - 1, nx), (ny + 1, nx), (ny, nx - 1), (ny, nx + 1)):
                        if 0 <= oy < H and 0 <= ox < W and int(tok[i, oy, ox]) == A:
                            sp_cnt += 1
                    t_bonus = 1.5 if (i > 0 and int(tok[i - 1, ny, nx]) == A) else 0.0
                    d_bonus = 0.3 if (abs(dy) + abs(dx) == 1) else 0.0
                    sc = float(margin[i, ny, nx]) + t_bonus + 0.5 * sp_cnt + d_bonus
                    cands.append((sc, ny, nx))
                cands.sort(key=lambda z: z[0], reverse=True)
                for sc, ny, nx in cands[:max_per_err]:
                    key = (i, ny, nx)
                    if key not in best_prop or sc > best_prop[key][0]:
                        best_prop[key] = (sc, A)

        n_prop = len(best_prop)
        tok_try = tok.copy()
        for (i, ny, nx), (sc, A) in best_prop.items():
            tok_try[i, ny, nx] = A

        pred_try, _ = seg_forward_margin(renderer, segnet, tok_try, batch_size=8)
        err_after = (pred_try != gt16)
        n_kept = 0
        for (i, ny, nx), (sc, A) in best_prop.items():
            y0, y1 = max(0, ny - 2), min(H, ny + 3)
            x0, x1 = max(0, nx - 2), min(W, nx + 3)
            eb = int(err_mask[i, y0:y1, x0:x1].sum())
            ea = int(err_after[i, y0:y1, x0:x1].sum())
            if ea < eb:
                n_kept += 1
            else:
                tok_try[i, ny, nx] = tok[i, ny, nx]
                tried.add((i, ny, nx, A))

        pred_new, margin_new = seg_forward_margin(renderer, segnet, tok_try, batch_size=8)
        acc_frames = 0
        for i in range(N):
            w_old = int(err_mask[i].sum())
            w_new = int((pred_new[i] != gt16[i]).sum())
            if w_new < w_old:
                tok[i] = tok_try[i]
                pred[i] = pred_new[i]
                margin[i] = margin_new[i]
                acc_frames += 1

        wrong_cur = int((pred != gt16).sum())
        flips_cur = int((tok != gt16).sum())
        print(
            f"  Round {r_id} ({time.time()-t_3a:.1f}s): proposed={n_prop:4d}, local_kept={n_kept:4d}, "
            f"acc_frames={acc_frames:2d}/{N} | wrong={wrong_cur:4d} ({wrong_cur-w0:+d}, {(wrong_cur-w0)/w0*100:+.1f}%), "
            f"total_flips={flips_cur:4d}",
            flush=True,
        )

    tok_3a = tok
    w3a, err3a, b3a, pred3a, pfw3a, bits3a = eval_24f(renderer, segnet, tok_3a, gt16, params_tcm, "bp_r3a", get_bits=True)
    flips3a = int((tok_3a != gt16).sum())
    bpf = 8.0 * (b3a - b0) / max(1, flips3a)
    dsc3a = proj_delta(err3a, err0, b3a, b0)
    sum_bytes3a = float(bits3a.sum() / 8.0)
    print(
        f"Stage 3A Final: wrong={w3a:4d} ({w3a-w0:+d}, {(w3a-w0)/w0*100:+.1f}% fixed), flips={flips3a:4d}, "
        f"tcm16={b3a:,} B ({b3a-b0:+d} B, {bpf:+.2f} bits/flip), sum(bits)/8={sum_bytes3a:.1f} B | proj_600f_delta={dsc3a:+.6f}",
        flush=True,
    )

    # Stage 3B: Bit-Aware Speculative Rate-Saving RDO + Exact SegNet Rollback
    print("\n=== Stage 3B: Bit-Aware Speculative Rate-Saving RDO ===", flush=True)
    prot = dilate5x5((tok_3a != gt16) | (pred3a != gt16))

    pad = np.pad(tok_3a, ((0, 0), (1, 1), (1, 1)), mode="edge")
    u, d, l, r = pad[:, :-2, 1:-1], pad[:, 2:, 1:-1], pad[:, 1:-1, :-2], pad[:, 1:-1, 2:]
    prev_tok = np.empty_like(tok_3a)
    prev_tok[0] = tok_3a[0]
    prev_tok[1:] = tok_3a[:-1]
    t_has_prev = np.zeros_like(tok_3a, dtype=bool)
    t_has_prev[1:] = True
    diff_prev = (prev_tok != tok_3a) & t_has_prev

    match_next = np.zeros_like(tok_3a, dtype=bool)
    match_next[1:-1] = (prev_tok[1:-1] == tok_3a[2:])
    prev_sp_cnt = (u == prev_tok).astype(np.int8) + (d == prev_tok) + (l == prev_tok) + (r == prev_tok)
    cond_temp_pref = diff_prev & (match_next | (prev_sp_cnt >= 2))

    cnts = np.stack([(u == c).astype(np.int8) + (d == c) + (l == c) + (r == c) for c in range(5)], axis=0)
    c_maj = np.argmax(cnts, axis=0).astype(np.uint8)
    maj_cnt = np.max(cnts, axis=0)
    cond_spatial = (maj_cnt >= 3) & (c_maj != tok_3a)
    cond_temp_fb = diff_prev

    cand_cls = tok_3a.copy()
    cand_cls = np.where(cond_temp_fb, prev_tok, cand_cls)
    cand_cls = np.where(cond_spatial, c_maj, cand_cls)
    cand_cls = np.where(cond_temp_pref, prev_tok, cand_cls)

    bits65_data = None
    for b_thr in (4.5, 6.5, 8.5):
        prop = (~prot) & (bits3a >= b_thr) & (cand_cls != tok_3a)
        n_prop = int(prop.sum())
        tok_spec = tok_3a.copy()
        tok_spec[prop] = cand_cls[prop]
        pred_spec, _ = seg_eval_only(renderer, segnet, tok_spec, gt16, batch_size=8)
        regressed = (pred_spec != gt16) & (pred3a == gt16)
        rb_mask = dilate5x5(regressed)
        tok_rb = tok_spec.copy()
        tok_rb[rb_mask] = tok_3a[rb_mask]
        n_kept = int((tok_rb != tok_3a).sum())
        w_rb, err_rb, b_rb, _, _, _ = eval_24f(renderer, segnet, tok_rb, gt16, params_tcm, f"bp_r3b_{str(b_thr).replace('.','p')}", get_bits=False)
        d3a = proj_delta(err_rb, err3a, b_rb, b3a)
        d0 = proj_delta(err_rb, err0, b_rb, b0)
        print(
            f"  B_thresh={b_thr:3.1f}b: proposed={n_prop:5d}, kept={n_kept:5d}, regressed_px={int(regressed.sum()):4d}, "
            f"wrong={w_rb:4d} ({w_rb-w3a:+d} vs 3A, {w_rb-w0:+d} vs 0), "
            f"tcm16={b_rb:,} B ({b_rb-b3a:+d} vs 3A, {b_rb-b0:+d} vs 0) | "
            f"proj_vs_3A={d3a:+.6f}, proj_vs_0={d0:+.6f}",
            flush=True,
        )
        if abs(b_thr - 6.5) < 1e-6:
            bits65_data = (prop, tok_spec, regressed, n_prop)

    # R-D threshold variant at B_thresh=6.5: allow regressed neighborhood if local max prop bits >= 11.0
    prop, tok_spec, regressed, n_prop = bits65_data
    high_bit_mask = F.max_pool2d(
        torch.from_numpy((bits3a * prop).astype(np.float32))[:, None], kernel_size=5, stride=1, padding=2
    )[:, 0].numpy() >= 11.0
    regressed_revert = regressed & (~high_bit_mask)
    rb_rd_mask = dilate5x5(regressed_revert)
    tok_rb_rd = tok_spec.copy()
    tok_rb_rd[rb_rd_mask] = tok_3a[rb_rd_mask]
    n_kept_rd = int((tok_rb_rd != tok_3a).sum())
    w_rd, err_rd, b_rd, _, _, _ = eval_24f(renderer, segnet, tok_rb_rd, gt16, params_tcm, "bp_r3b_rd6p5", get_bits=False)
    d3a_rd = proj_delta(err_rd, err3a, b_rd, b3a)
    d0_rd = proj_delta(err_rd, err0, b_rd, b0)
    print(
        f"  R-D var (B>=6.5, allow if max_nb_bits>=11.0): proposed={n_prop:5d}, kept={n_kept_rd:5d}, "
        f"reverted_reg={int(regressed_revert.sum())}/{int(regressed.sum())}, "
        f"wrong={w_rd:4d} ({w_rd-w3a:+d} vs 3A, {w_rd-w0:+d} vs 0), "
        f"tcm16={b_rd:,} B ({b_rd-b3a:+d} vs 3A, {b_rd-b0:+d} vs 0) | "
        f"proj_vs_3A={d3a_rd:+.6f}, proj_vs_0={d0_rd:+.6f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
