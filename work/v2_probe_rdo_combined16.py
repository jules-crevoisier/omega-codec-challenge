#!/usr/bin/env python3
from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path
import numpy as np
import torch

REPO = Path(__file__).resolve().parent.parent
WORK = REPO / "work"
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(WORK))
sys.path.insert(0, str(REPO / "work/ref_pr158"))

import dz_render
from modules import DistortionNet, posenet_sd_path, segnet_sd_path

H, W = 384, 512
OFFSETS_D2 = [(dy, dx) for dy in range(-2, 3) for dx in range(-2, 3) if abs(dy) + abs(dx) <= 2]


def run_tcm(arr: np.ndarray, params: list[str], extra: list[str], surp_prefix: str | None = None):
    p_in = Path("/tmp/e2_in.u8")
    p_out = Path("/tmp/e2_out.tcm")
    np.ascontiguousarray(arr, dtype=np.uint8).tofile(p_in)
    env = os.environ.copy()
    if surp_prefix:
        env["TCM_SURPRISAL"] = surp_prefix
    else:
        env.pop("TCM_SURPRISAL", None)
    subprocess.run(
        ["./work/tcm_v3_cli", "e", str(p_in), str(p_out), *params, *extra],
        check=True,
        env=env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    sz = p_out.stat().st_size
    q4 = best = None
    if surp_prefix:
        q4 = np.fromfile(f"{surp_prefix}.q4", dtype=np.uint16).reshape(arr.shape)
        best = np.fromfile(f"{surp_prefix}.best", dtype=np.uint8).reshape(arr.shape)
    p_in.unlink(missing_ok=True)
    p_out.unlink(missing_ok=True)
    return sz, q4, best


@torch.inference_mode()
def seg_eval(renderer, segnet, tok_sub: np.ndarray, batch_size: int = 4):
    N = len(tok_sub)
    pred = np.empty((N, H, W), dtype=np.uint8)
    marg = np.empty((N, H, W), dtype=np.float32)
    idx0 = torch.arange(batch_size)
    for s in range(0, N, batch_size):
        e = min(s + batch_size, N)
        tb = torch.from_numpy(tok_sub[s:e]).long()
        logits = segnet(renderer(tb, idx0[: e - s]))
        pred[s:e] = logits.argmax(1).numpy().astype(np.uint8)
        top2 = logits.topk(2, dim=1).values
        marg[s:e] = (top2[:, 0] - top2[:, 1]).numpy()
    return pred, marg


def report(tag: str, b_cur: int, w_cur: int, b0: int, w0: int, dt: float):
    db = b_cur - b0
    dw = w_cur - w0
    scale = 600.0 / 14.0
    ext_b = db * scale
    ext_w = dw * scale
    ext_sc = 25.0 * ext_b / 37545489.0 + 100.0 * ext_w / (600 * H * W)
    print(
        f"  [{tag:24s}] ({dt:5.1f}s) | bytes={b_cur} ({db:+4d} B) | wrong={w_cur} ({dw:+4d} px) | "
        f"600f extrap: {ext_b:+7.0f} B, {ext_w:+6.0f} px -> d_score={ext_sc:+.6f}",
        flush=True,
    )


def apply_per_error_unflip(cur_tok, cur_pred, cur_marg, tok_prev, pred_prev, marg_prev, gt, renderer, segnet, kept_edits_by_frame: dict[int, list], radius: int, require_nonincreasing: bool = True, max_allowed_dw_map: dict[int, int] | None = None):
    mod_fis = sorted(kept_edits_by_frame.keys())
    if not mod_fis:
        return 0, 0
    pr_wf, mg_wf = seg_eval(renderer, segnet, cur_tok[mod_fis])

    unflip_fis = []
    unflip_pos_map = {}
    rev_full = 0
    unflipped_cnt = 0

    for idx_m, i in enumerate(mod_fis):
        wb = int((pred_prev[i] != gt[i]).sum())
        wa = int((pr_wf[idx_m] != gt[i]).sum())
        lim = 0 if require_nonincreasing else max_allowed_dw_map[i]
        if wa <= wb + lim:
            cur_pred[i] = pr_wf[idx_m]
            cur_marg[i] = mg_wf[idx_m]
        else:
            # Find new error pixels introduced on this frame!
            new_err = (pr_wf[idx_m] != gt[i]) & (pred_prev[i] == gt[i])
            nys, nxs = np.where(new_err)
            if len(nys) == 0:
                cur_pred[i] = pr_wf[idx_m]
                cur_marg[i] = mg_wf[idx_m]
                continue
            unflipped_this = 0
            for pts, orig_vals in kept_edits_by_frame[i]:
                close = False
                for py, px in pts:
                    if np.any((np.abs(nys - py) <= radius) & (np.abs(nxs - px) <= radius)):
                        close = True
                        break
                if close:
                    for (py, px), ov in zip(pts, orig_vals):
                        cur_tok[i, py, px] = ov
                    unflipped_this += 1
            if unflipped_this > 0:
                unflipped_cnt += unflipped_this
                unflip_pos_map[i] = idx_m
                unflip_fis.append(i)
            else:
                cur_tok[i] = tok_prev[i]
                cur_pred[i] = pred_prev[i]
                cur_marg[i] = marg_prev[i]
                rev_full += 1

    if unflip_fis:
        pr2, mg2 = seg_eval(renderer, segnet, cur_tok[unflip_fis])
        for j, i in enumerate(unflip_fis):
            wb = int((pred_prev[i] != gt[i]).sum())
            wa2 = int((pr2[j] != gt[i]).sum())
            lim = 0 if require_nonincreasing else max_allowed_dw_map[i]
            if wa2 <= wb + lim:
                cur_pred[i] = pr2[j]
                cur_marg[i] = mg2[j]
            else:
                cur_tok[i] = tok_prev[i]
                cur_pred[i] = pred_prev[i]
                cur_marg[i] = marg_prev[i]
                rev_full += 1

    return unflipped_cnt, rev_full


def main():
    torch.set_num_threads(2)
    gt = np.load(WORK / "gt_seg.npy")[100:116].copy()
    tok0 = np.load(WORK / "tok_p3c_600.npy")[100:116].copy()
    pred0 = np.load(WORK / "pred_p3c_600.npy")[100:116].copy()
    marg0 = np.load(WORK / "margin_p3c_600.npy")[100:116].astype(np.float32).copy()

    params = (WORK / "ref_pr158/encoder_params.txt").read_text().split()
    tcm_extra = ["bnn=8", "lr2=20", "apmr=8"]
    b0, _, _ = run_tcm(tok0, params, tcm_extra, surp_prefix=None)
    w0 = int((pred0 != gt).sum())
    print(f"Baseline [100:116] (bnn=8 lr2=20 apmr=8): stream={b0} B, wrong={w0} px", flush=True)

    renderer = dz_render.decode((WORK / "renderer157.bin").read_bytes()).eval().to(memory_format=torch.channels_last)
    net = DistortionNet().eval()
    net.load_state_dicts(posenet_sd_path, segnet_sd_path, torch.device("cpu"))
    segnet = net.segnet.eval().to(memory_format=torch.channels_last)

    cur_tok = tok0.copy()
    cur_pred = pred0.copy()
    cur_marg = marg0.copy()
    win_r = 4
    nms_4b = 9
    t0 = time.time()

    # ==================== STAGE 1: Upgraded 4B (R1-R3 d<=2 single, R4 2-px pairs) ====================
    print("\n=== STAGE 1: Upgraded 4B with Per-Error-Pixel Un-Flipping ===", flush=True)
    for rnd in range(1, 5):
        tok_prev = cur_tok.copy()
        pred_prev = cur_pred.copy()
        marg_prev = cur_marg.copy()
        err_mask = cur_pred != gt
        sel_frames = [[] for _ in range(16)]
        tok_try = cur_tok.copy()

        for i in range(1, 15):
            eys, exs = np.where(err_mask[i])
            if len(eys) == 0:
                continue
            if rnd <= 3:
                best_cand = {}
                for y, x in zip(eys, exs):
                    y, x = int(y), int(x)
                    A = int(gt[i, y, x])
                    em = float(cur_marg[i, y, x])
                    for dy, dx in OFFSETS_D2:
                        ny, nx = y + dy, x + dx
                        if not (0 <= ny < H and 0 <= nx < W) or int(cur_tok[i, ny, nx]) == A:
                            continue
                        sp_cnt = sum(
                            1
                            for oy, ox in ((ny - 1, nx), (ny + 1, nx), (ny, nx - 1), (ny, nx + 1))
                            if 0 <= oy < H and 0 <= ox < W and int(cur_tok[i, oy, ox]) == A
                        )
                        mp = int(cur_tok[i - 1, ny, nx] == A)
                        mn = int(cur_tok[i + 1, ny, nx] == A)
                        sc = -2.0 * em + 2.5 * mp + 1.5 * mn + 1.2 * sp_cnt - 0.5 * (abs(dy) + abs(dx))
                        key = (ny, nx, A)
                        if key not in best_cand or sc > best_cand[key][0]:
                            best_cand[key] = (sc, ((ny, nx),), A, sp_cnt, mp, mn)
                cands = sorted(best_cand.values(), key=lambda z: z[0], reverse=True)
                blocked = np.zeros((H, W), dtype=bool)
                for _sc, pts, A, sp_cnt, mp, mn in cands:
                    ny, nx = pts[0]
                    if blocked[ny, nx]:
                        continue
                    sel_frames[i].append((pts, A, sp_cnt, mp, mn))
                    tok_try[i, ny, nx] = A
                    blocked[max(0, ny - nms_4b) : min(H, ny + nms_4b + 1), max(0, nx - nms_4b) : min(W, nx + nms_4b + 1)] = True
            else:
                best_pairs = {}
                for y, x in zip(eys, exs):
                    y, x = int(y), int(x)
                    A = int(gt[i, y, x])
                    em = float(cur_marg[i, y, x])
                    cand_pairs = []
                    # Pair centered on (y,x) + 1 neighbor, AND shifted 1px neighbor pair if tok[y,x]==A
                    for p1, p2 in (
                        ((y, x), (y, x + 1)),
                        ((y, x - 1), (y, x)),
                        ((y, x), (y + 1, x)),
                        ((y - 1, x), (y, x)),
                        ((y, x + 1), (y, x + 2)),
                        ((y, x - 2), (y, x - 1)),
                        ((y + 1, x), (y + 2, x)),
                        ((y - 2, x), (y - 1, x)),
                    ):
                        if not (0 <= p1[0] < H and 0 <= p1[1] < W and 0 <= p2[0] < H and 0 <= p2[1] < W):
                            continue
                        if int(cur_tok[i, p1[0], p1[1]]) == A and int(cur_tok[i, p2[0], p2[1]]) == A:
                            continue
                        cand_pairs.append((p1, p2))
                    for p1, p2 in cand_pairs:
                        mp = int(cur_tok[i - 1, y, x] == A)
                        mn = int(cur_tok[i + 1, y, x] == A)
                        dcenter = abs(p1[0] - y) + abs(p1[1] - x)
                        sc = -2.0 * em + 2.0 * (mp + mn) - 0.5 * dcenter + (1.0 if A in (1, 3) else 0.0)
                        key = (p1, p2, A)
                        if key not in best_pairs or sc > best_pairs[key][0]:
                            best_pairs[key] = (sc, (p1, p2), A, 0, mp, mn)
                cands = sorted(best_pairs.values(), key=lambda z: z[0], reverse=True)
                blocked = np.zeros((H, W), dtype=bool)
                for _sc, pts, A, sp_cnt, mp, mn in cands:
                    if any(blocked[py, px] for py, px in pts):
                        continue
                    sel_frames[i].append((pts, A, sp_cnt, mp, mn))
                    for py, px in pts:
                        tok_try[i, py, px] = A
                    y0 = max(0, min(p[0] for p in pts) - nms_4b)
                    y1 = min(H, max(p[0] for p in pts) + nms_4b + 1)
                    x0 = max(0, min(p[1] for p in pts) - nms_4b)
                    x1 = min(W, max(p[1] for p in pts) + nms_4b + 1)
                    blocked[y0:y1, x0:x1] = True

        act_fis = [i for i in range(1, 15) if sel_frames[i]]
        kept_by_f = {}
        kept_cnt = 0
        if act_fis:
            pr_try, _ = seg_eval(renderer, segnet, tok_try[act_fis])
            for pos, i in enumerate(act_fis):
                eb = cur_pred[i] != gt[i]
                ea = pr_try[pos] != gt[i]
                f_edits = []
                for pts, A, sp_cnt, mp, mn in sel_frames[i]:
                    y0 = max(0, min(p[0] for p in pts) - win_r)
                    y1 = min(H, max(p[0] for p in pts) + win_r + 1)
                    x0 = max(0, min(p[1] for p in pts) - win_r)
                    x1 = min(W, max(p[1] for p in pts) + win_r + 1)
                    de = int(ea[y0:y1, x0:x1].sum()) - int(eb[y0:y1, x0:x1].sum())
                    ok = ((de <= -2) or (de == -1 and (sp_cnt >= 1 or mp or mn))) if rnd <= 3 else (de <= -2)
                    if ok:
                        orig_vals = [int(cur_tok[i, py, px]) for py, px in pts]
                        for py, px in pts:
                            cur_tok[i, py, px] = A
                        f_edits.append((pts, orig_vals))
                        kept_cnt += 1
                if f_edits:
                    kept_by_f[i] = f_edits

        unf, rev = apply_per_error_unflip(
            cur_tok, cur_pred, cur_marg, tok_prev, pred_prev, marg_prev, gt, renderer, segnet, kept_by_f, radius=20, require_nonincreasing=True
        )
        b_cur, _, _ = run_tcm(cur_tok, params, tcm_extra, surp_prefix=None)
        w_cur = int((cur_pred != gt).sum())
        report(f"4B R{rnd} (k={kept_cnt},u={unf},r={rev})", b_cur, w_cur, b0, w0, time.time() - t0)

    # ==================== STAGE 2: Upgraded S1_per_flip (q4 thresholds 80, 64, 48) ====================
    print("\n=== STAGE 2: Upgraded S1_per_flip (q4 80->64->48, NMS=14, un-flip) ===", flush=True)
    surp_pref = "/tmp/e2surp"
    _, cur_q4, cur_best = run_tcm(cur_tok, params, tcm_extra, surp_prefix=surp_pref)

    for rnd_s, th in enumerate((80, 64, 48), start=1):
        kept_rnd = 0
        unf_rnd = 0
        rev_rnd = 0
        for parity in (0, 1):
            fis = [i for i in range(1, 15) if (i % 2) == parity]
            tok_prev = cur_tok.copy()
            pred_prev = cur_pred.copy()
            marg_prev = cur_marg.copy()
            tok_try = cur_tok[fis].copy()
            sel_all = []
            for pos, i in enumerate(fis):
                t = cur_tok[i]
                bc = cur_best[i]
                q4i = cur_q4[i]
                u = np.pad(t, ((1, 1), (1, 1)), mode="edge")
                n_ag = (
                    (u[:-2, 1:-1] == bc).astype(np.int8)
                    + (u[2:, 1:-1] == bc)
                    + (u[1:-1, :-2] == bc)
                    + (u[1:-1, 2:] == bc)
                )
                supp = (n_ag >= 2) | (cur_tok[i + 1] == bc)
                cand = (q4i >= th) & (bc < 5) & (t != bc) & supp & (cur_marg[i] > 0.7)
                ys, xs = np.where(cand)
                order = np.argsort(q4i[ys, xs])[::-1]
                blocked = np.zeros((H, W), dtype=bool)
                sel = []
                for k in order:
                    y, x = int(ys[k]), int(xs[k])
                    if blocked[y, x]:
                        continue
                    sel.append((y, x, int(bc[y, x])))
                    tok_try[pos, y, x] = int(bc[y, x])
                    blocked[max(0, y - 14) : min(H, y + 15), max(0, x - 14) : min(W, x + 15)] = True
                sel_all.append(sel)

            pr_try, _ = seg_eval(renderer, segnet, tok_try)
            kept_by_f = {}
            for pos, i in enumerate(fis):
                eb = cur_pred[i] != gt[i]
                ea = pr_try[pos] != gt[i]
                f_edits = []
                for y, x, tc in sel_all[pos]:
                    y0, y1 = max(0, y - win_r), min(H, y + win_r + 1)
                    x0, x1 = max(0, x - win_r), min(W, x + win_r + 1)
                    de = int(ea[y0:y1, x0:x1].sum()) - int(eb[y0:y1, x0:x1].sum())
                    if de <= 0:
                        orig_v = int(cur_tok[i, y, x])
                        cur_tok[i, y, x] = tc
                        f_edits.append((((y, x),), [orig_v]))
                        kept_rnd += 1
                if f_edits:
                    kept_by_f[i] = f_edits

            u, r = apply_per_error_unflip(
                cur_tok, cur_pred, cur_marg, tok_prev, pred_prev, marg_prev, gt, renderer, segnet, kept_by_f, radius=24, require_nonincreasing=True
            )
            unf_rnd += u
            rev_rnd += r

        b_cur, cur_q4, cur_best = run_tcm(cur_tok, params, tcm_extra, surp_prefix=surp_pref)
        w_cur = int((cur_pred != gt).sum())
        report(f"S1_th{th} R{rnd_s}(k={kept_rnd},u={unf_rnd},r={rev_rnd})", b_cur, w_cur, b0, w0, time.time() - t0)

    Path(f"{surp_pref}.q4").unlink(missing_ok=True)
    Path(f"{surp_pref}.best").unlink(missing_ok=True)


if __name__ == "__main__":
    main()
