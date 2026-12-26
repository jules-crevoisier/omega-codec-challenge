#!/usr/bin/env python3
import ctypes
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

H, W = 384, 512

tcm_lib = ctypes.CDLL(str(WORK / "tcm_row.so"))
tcm_lib.tcm_open.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int]
tcm_lib.tcm_open.restype = ctypes.c_void_p
tcm_lib.tcm_decode_row.argtypes = [ctypes.c_void_p]
tcm_lib.tcm_decode_row.restype = ctypes.c_int
tcm_lib.tcm_finish_map.argtypes = [ctypes.c_void_p]
tcm_lib.tcm_finish_map.restype = ctypes.c_int
tcm_lib.tcm_get_bits.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
tcm_lib.tcm_get_bits.restype = ctypes.c_int
tcm_lib.tcm_close.argtypes = [ctypes.c_void_p]
tcm_lib.tcm_close.restype = None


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


@torch.inference_mode()
def seg_eval_only(renderer, segnet, tok24: np.ndarray, gt24: np.ndarray, batch_size: int = 8):
    N = len(tok24)
    pred = np.empty((N, H, W), dtype=np.uint8)
    for s in range(0, N, batch_size):
        e = min(s + batch_size, N)
        t_b = torch.from_numpy(tok24[s:e]).long()
        i_b = torch.arange(s, e)
        rgb = renderer(t_b, i_b)
        pred[s:e] = segnet(rgb).argmax(dim=1).numpy().astype(np.uint8)
    pfw = (pred != gt24).sum(axis=(1, 2))
    return pred, pfw


def extract_tcm_bits(stream_bytes: bytes, nmaps: int) -> np.ndarray:
    buf = np.frombuffer(stream_bytes, dtype=np.uint8).copy()
    ctx = tcm_lib.tcm_open(buf.ctypes.data, len(buf), nmaps, H, W, 0)
    if not ctx:
        raise RuntimeError("tcm_open failed")
    bits_map = np.empty((nmaps, H, W), dtype=np.float32)
    bits_row = np.empty((H, W), dtype=np.int16)
    try:
        for k in range(nmaps):
            for _y in range(H):
                rc = tcm_lib.tcm_decode_row(ctx)
                if rc != 0:
                    raise RuntimeError(f"tcm_decode_row failed at map={k} y={_y}: rc={rc}")
            if tcm_lib.tcm_finish_map(ctx) != 0:
                raise RuntimeError(f"tcm_finish_map failed at map={k}")
            if tcm_lib.tcm_get_bits(ctx, bits_row.ctypes.data) != 0:
                raise RuntimeError(f"tcm_get_bits failed at map={k}")
            bits_map[k] = bits_row.astype(np.float32) / 16.0
    finally:
        tcm_lib.tcm_close(ctx)
    return bits_map


def eval_24f(renderer, segnet, tok24: np.ndarray, gt24: np.ndarray, params_tcm: list, tag: str, get_bits: bool = False):
    pred24, pfw = seg_eval_only(renderer, segnet, tok24, gt24, batch_size=8)
    wrong = int(pfw.sum())
    seg_err = wrong / gt24.size

    p_u8 = WORK / f"_probe24_{tag}.u8"
    p_tcm = WORK / f"_probe24_{tag}.tcm"
    try:
        np.ascontiguousarray(tok24, dtype=np.uint8).tofile(p_u8)
        subprocess.check_call([str(WORK / "tcm_cli"), "e", str(p_u8), str(p_tcm), *params_tcm], stderr=subprocess.DEVNULL)
        raw_tcm = p_tcm.read_bytes()
        tcm_b = len(raw_tcm)
        bits24 = extract_tcm_bits(raw_tcm, len(tok24)) if get_bits else None
    finally:
        p_u8.unlink(missing_ok=True)
        p_tcm.unlink(missing_ok=True)
    return wrong, seg_err, tcm_b, pred24, pfw, bits24


def grad_round(renderer, segnet, tok24: np.ndarray, gt24: np.ndarray, ks: list, nms_radius: int = 2):
    N = len(tok24)
    candidates = {k: tok24.copy() for k in ks}
    max_k = max(ks)
    t0 = time.time()
    for i in range(N):
        tok_t = torch.from_numpy(tok24[i:i + 1]).long()
        gt_t = torch.from_numpy(gt24[i:i + 1]).long()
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
        g = oh.grad[0].detach().numpy()
        cur = tok24[i]
        g_cur = np.take_along_axis(g, cur[None], axis=0)[0]
        c_best = np.argmin(g, axis=0)
        g_best = np.take_along_axis(g, c_best[None], axis=0)[0]
        gain = (g_cur - g_best) * near_err * (c_best != cur)

        ys, xs = np.where(gain > 0)
        order = np.argsort(gain[ys, xs])[::-1]

        chosen = []
        blocked = np.zeros((H, W), dtype=bool)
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
    print(f"  grad_round({ks}, nms_r={nms_radius}) computed in {time.time()-t0:.1f}s", flush=True)
    return candidates


def dilate5x5(mask: np.ndarray) -> np.ndarray:
    t = torch.from_numpy(mask.astype(np.float32))[:, None]
    return F.max_pool2d(t, kernel_size=5, stride=1, padding=2)[:, 0].numpy() > 0


def proj_delta(seg_err, err0, tcm_b, b0) -> float:
    return 100.0 * (seg_err - err0) + 25.0 * ((tcm_b - b0) * 37.5) / 37545489.0


def main():
    torch.set_num_threads(2)
    gt24 = np.load(WORK / "gt_seg.npy")[100:116].copy()
    params_tcm = (WORK / "ref_pr158/encoder_params.txt").read_text().split()

    renderer = load_active_renderer()
    for p in renderer.parameters():
        p.requires_grad_(False)
    net = DistortionNet().eval()
    net.load_state_dicts(posenet_sd_path, segnet_sd_path, torch.device("cpu"))
    segnet = net.segnet.eval()
    for p in segnet.parameters():
        p.requires_grad_(False)

    # Exact render_from_oh check
    with torch.no_grad():
        t0 = torch.from_numpy(gt24[:2]).long()
        oh0 = F.one_hot(t0, 5).permute(0, 3, 1, 2).float()
        diff_oh = float((render_from_oh(renderer, oh0) - renderer(t0, torch.arange(2))).abs().max())
        assert diff_oh < 1e-5, f"render_from_oh mismatch: {diff_oh}"
        print(f"render_from_oh exactness check OK (max_diff={diff_oh:.2e})", flush=True)

    # Stage 0: Baseline
    w0, err0, b0, pred0, pfw0, bits0 = eval_24f(renderer, segnet, gt24, gt24, params_tcm, "b0", get_bits=True)
    sum_bytes0 = float(bits0.sum() / 8.0)
    pct_diff0 = abs(sum_bytes0 - b0) / b0 * 100.0
    print(f"\nStage 0 Baseline (gt_seg[100:116]): wrong={w0} px, seg_err={err0:.8f}, tcm16={b0:,} B, sum(bits)/8={sum_bytes0:.1f} B (diff={pct_diff0:.2f}%)", flush=True)

    # Stage 3A Round 1
    print("\n=== Stage 3A: Closed-Loop oh.grad Pre-Distortion ===", flush=True)
    ks1 = [20, 45, 90]
    cands1 = grad_round(renderer, segnet, gt24, gt24, ks1, nms_radius=2)
    r1_pfws = {0: pfw0}
    r1_toks = {0: gt24}
    best_fixed_k, best_fixed_proxy = None, 1e9
    for k in ks1:
        _, pfwk = seg_eval_only(renderer, segnet, cands1[k], gt24, batch_size=8)
        wk = int(pfwk.sum())
        r1_pfws[k] = pfwk
        r1_toks[k] = cands1[k]
        flips = int((cands1[k] != gt24).sum())
        proxy = wk + 0.15 * flips
        print(f"  Round 1 fixed K={k:2d} (SegNet only): wrong={wk:4d} ({wk-w0:+d}), flips={flips:4d}, proxy={proxy:.1f}", flush=True)
        if proxy < best_fixed_proxy:
            best_fixed_proxy, best_fixed_k = proxy, k

    wk_best, err_bestk, bk_best, _, pfw_bestk, _ = eval_24f(renderer, segnet, r1_toks[best_fixed_k], gt24, params_tcm, f"r1_k{best_fixed_k}", get_bits=False)
    best_fixed_sc = proj_delta(err_bestk, err0, bk_best, b0)
    print(f"  Round 1 best fixed K={best_fixed_k:2d}: wrong={wk_best:4d} ({wk_best-w0:+d}), tcm16={bk_best:,} B ({bk_best-b0:+d} B) | proj_600f_delta={best_fixed_sc:+.6f}", flush=True)

    # Per-frame hybrid K
    tok_hyb = gt24.copy()
    pfw_hyb = pfw0.copy()
    chosen_ks = []
    for i in range(len(gt24)):
        best_i_k = 0
        best_i_obj = float(pfw0[i])
        for k in ks1:
            fl_i = int((cands1[k][i] != gt24[i]).sum())
            obj = float(r1_pfws[k][i]) + 0.15 * fl_i
            if obj < best_i_obj:
                best_i_obj = obj
                best_i_k = k
        chosen_ks.append(best_i_k)
        if best_i_k > 0:
            tok_hyb[i] = r1_toks[best_i_k][i]
            pfw_hyb[i] = r1_pfws[best_i_k][i]

    wh, errh, bh, _, pfwh, _ = eval_24f(renderer, segnet, tok_hyb, gt24, params_tcm, "r1_hyb", get_bits=False)
    flips_h = int((tok_hyb != gt24).sum())
    dsch = proj_delta(errh, err0, bh, b0)
    print(f"  Round 1 hybrid K {chosen_ks}: wrong={wh:4d} ({wh-w0:+d}), flips={flips_h:4d}, tcm16={bh:,} B ({bh-b0:+d} B) | proj_600f_delta={dsch:+.6f}", flush=True)

    if dsch <= best_fixed_sc:
        tok_r1, pfw_r1 = tok_hyb, pfwh
    else:
        tok_r1, pfw_r1 = r1_toks[best_fixed_k], pfw_bestk

    # Stage 3A Round 2 with per-frame acceptance
    cands2 = grad_round(renderer, segnet, tok_r1, gt24, [30], nms_radius=2)
    _, pfw_r2_all = seg_eval_only(renderer, segnet, cands2[30], gt24, batch_size=8)
    tok_3a = tok_r1.copy()
    r2_acc = 0
    for i in range(len(gt24)):
        new_flips = int((cands2[30][i] != tok_r1[i]).sum())
        req_gain = max(2, int(0.2 * new_flips))
        if int(pfw_r2_all[i]) <= int(pfw_r1[i]) - req_gain:
            tok_3a[i] = cands2[30][i]
            r2_acc += 1

    w3a, err3a, b3a, pred3a, pfw3a, bits3a = eval_24f(renderer, segnet, tok_3a, gt24, params_tcm, "r3a", get_bits=True)
    flips3a = int((tok_3a != gt24).sum())
    dsc3a = proj_delta(err3a, err0, b3a, b0)
    sum_bytes3a = float(bits3a.sum() / 8.0)
    print(f"Stage 3A Final (R2 accepted {r2_acc}/{len(gt24)}f): wrong={w3a:4d} ({w3a-w0:+d}, {(w3a-w0)/w0*100:+.1f}%), flips={flips3a:4d}, tcm16={b3a:,} B ({b3a-b0:+d} B), sum(bits)/8={sum_bytes3a:.1f} B | proj_600f_delta={dsc3a:+.6f}", flush=True)

    # Stage 3B: Bit-Aware Speculative Rate-Saving RDO + Exact SegNet Rollback
    print("\n=== Stage 3B: Bit-Aware Speculative Rate-Saving RDO ===", flush=True)
    prot = dilate5x5((tok_3a != gt24) | (pred3a != gt24))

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
        pred_spec, _ = seg_eval_only(renderer, segnet, tok_spec, gt24, batch_size=8)
        regressed = (pred_spec != gt24) & (pred3a == gt24)
        rb_mask = dilate5x5(regressed)
        tok_rb = tok_spec.copy()
        tok_rb[rb_mask] = tok_3a[rb_mask]
        n_kept = int((tok_rb != tok_3a).sum())
        w_rb, err_rb, b_rb, _, _, _ = eval_24f(renderer, segnet, tok_rb, gt24, params_tcm, f"r3b_{str(b_thr).replace('.','p')}", get_bits=False)
        d3a = proj_delta(err_rb, err3a, b_rb, b3a)
        d0 = proj_delta(err_rb, err0, b_rb, b0)
        print(
            f"  B_thresh={b_thr:3.1f}b: proposed={n_prop:5d}, kept={n_kept:5d}, regressed_px={int(regressed.sum()):4d}, "
            f"wrong={w_rb:4d} ({w_rb-w3a:+d} vs 3A, {w_rb-w0:+d} vs 0), "
            f"tcm24={b_rb:,} B ({b_rb-b3a:+d} vs 3A, {b_rb-b0:+d} vs 0) | "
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
    w_rd, err_rd, b_rd, _, _, _ = eval_24f(renderer, segnet, tok_rb_rd, gt24, params_tcm, "r3b_rd6p5", get_bits=False)
    d3a_rd = proj_delta(err_rd, err3a, b_rd, b3a)
    d0_rd = proj_delta(err_rd, err0, b_rd, b0)
    print(
        f"  R-D var (B>=6.5, allow if max_nb_bits>=11.0): proposed={n_prop:5d}, kept={n_kept_rd:5d}, "
        f"reverted_reg={int(regressed_revert.sum())}/{int(regressed.sum())}, "
        f"wrong={w_rd:4d} ({w_rd-w3a:+d} vs 3A, {w_rd-w0:+d} vs 0), "
        f"tcm24={b_rd:,} B ({b_rd-b3a:+d} vs 3A, {b_rd-b0:+d} vs 0) | "
        f"proj_vs_3A={d3a_rd:+.6f}, proj_vs_0={d0_rd:+.6f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
