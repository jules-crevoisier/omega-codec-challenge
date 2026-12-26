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
OFFSETS_D2 = [
    (dy, dx)
    for dy in range(-2, 3)
    for dx in range(-2, 3)
    if abs(dy) + abs(dx) <= 2
]


def run_tcm(arr: np.ndarray, params: list[str], bnn: int = 5, surp_prefix: str | None = None):
    p_in = Path("/tmp/p4rdo_in.u8")
    p_out = Path("/tmp/p4rdo_out.tcm")
    np.ascontiguousarray(arr, dtype=np.uint8).tofile(p_in)
    env = os.environ.copy()
    if surp_prefix:
        env["TCM_SURPRISAL"] = surp_prefix
    else:
        env.pop("TCM_SURPRISAL", None)
    subprocess.run(
        ["./work/tcm_v3_cli", "e", str(p_in), str(p_out), *params, f"bnn={bnn}"],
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
        f"  [{tag:18s}] ({dt:5.1f}s) | bytes={b_cur} ({db:+4d} B) | wrong={w_cur} ({dw:+4d} px) | "
        f"600f extrap: {ext_b:+7.0f} B, {ext_w:+6.0f} px -> d_score={ext_sc:+.6f}",
        flush=True,
    )


def run_surprisal_regime(name: str, mode: str, tok0, pred0, marg0, gt, renderer, segnet, params, b0: int, w0: int):
    print(f"\n--- Half A: {name} ---", flush=True)
    t0 = time.time()
    cur_tok = tok0.copy()
    cur_pred = pred0.copy()
    cur_marg = marg0.copy()
    surp_pref = "/tmp/p4surp"
    _, cur_q4, cur_best = run_tcm(cur_tok, params, bnn=5, surp_prefix=surp_pref)

    q4_th = 80 if mode == "S1" else 128
    tot_kept = 0
    for rnd in range(1, 3):
        for parity in (0, 1):
            fis = [i for i in range(1, 15) if (i % 2) == parity]
            tok_before = cur_tok[fis].copy()
            pred_before = cur_pred[fis].copy()
            marg_before = cur_marg[fis].copy()

            tok_try = tok_before.copy()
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
                cand = (q4i >= q4_th) & (bc < 5) & (t != bc) & supp
                if mode == "S1":
                    cand &= cur_marg[i] > 1.0
                ys, xs = np.where(cand)
                order = np.argsort(q4i[ys, xs])[::-1]
                blocked = np.zeros((H, W), dtype=bool)
                sel = []
                for k in order:
                    y, x = int(ys[k]), int(xs[k])
                    if blocked[y, x]:
                        continue
                    tc = int(bc[y, x])
                    sel.append((y, x, tc, int(q4i[y, x])))
                    tok_try[pos, y, x] = tc
                    blocked[max(0, y - 16) : min(H, y + 17), max(0, x - 16) : min(W, x + 17)] = True
                sel_all.append(sel)

            pr_try, _ = seg_eval(renderer, segnet, tok_try)
            act_pos = []
            bits_saved_f = {}
            for pos, i in enumerate(fis):
                eb = pred_before[pos] != gt[i]
                ea = pr_try[pos] != gt[i]
                kept_b = 0.0
                kept_n = 0
                for y, x, tc, q4v in sel_all[pos]:
                    y0, y1 = max(0, y - 4), min(H, y + 5)
                    x0, x1 = max(0, x - 4), min(W, x + 5)
                    de = int(ea[y0:y1, x0:x1].sum()) - int(eb[y0:y1, x0:x1].sum())
                    ok_loc = (de <= 0) if mode == "S1" else ((de <= 0) or (de == 1 and q4v >= 176))
                    if ok_loc:
                        cur_tok[i, y, x] = tc
                        kept_b += q4v / 16.0
                        kept_n += 1
                if kept_n > 0:
                    act_pos.append(pos)
                    bits_saved_f[pos] = (kept_b, kept_n)

            # Exact whole-frame SegNet check per modified frame
            if act_pos:
                mod_fis = [fis[p] for p in act_pos]
                pr_wf, mg_wf = seg_eval(renderer, segnet, cur_tok[mod_fis])
                revs = 0
                for idx_m, pos in enumerate(act_pos):
                    i = fis[pos]
                    wb = int((pred_before[pos] != gt[i]).sum())
                    wa = int((pr_wf[idx_m] != gt[i]).sum())
                    dw_f = wa - wb
                    ebits, k_n = bits_saved_f[pos]
                    accept_f = (dw_f <= 0) if mode == "S1" else (dw_f * 10.185 < ebits and dw_f <= max(1, int(ebits // 11)))
                    if accept_f:
                        cur_pred[i] = pr_wf[idx_m]
                        cur_marg[i] = mg_wf[idx_m]
                        tot_kept += k_n
                    else:
                        cur_tok[i] = tok_before[pos]
                        cur_pred[i] = pred_before[pos]
                        cur_marg[i] = marg_before[pos]
                        revs += 1

        b_cur, cur_q4, cur_best = run_tcm(cur_tok, params, bnn=5, surp_prefix=surp_pref)
        w_cur = int((cur_pred != gt).sum())
        report(f"{name} R{rnd} (k={tot_kept})", b_cur, w_cur, b0, w0, time.time() - t0)

    Path(f"{surp_pref}.q4").unlink(missing_ok=True)
    Path(f"{surp_pref}.best").unlink(missing_ok=True)


def main():
    torch.set_num_threads(2)
    gt = np.load(WORK / "gt_seg.npy")[100:116].copy()
    tok0 = np.load(WORK / "tok_p3c_600.npy")[100:116].copy()
    pred0 = np.load(WORK / "pred_p3c_600.npy")[100:116].copy()
    marg0 = np.load(WORK / "margin_p3c_600.npy")[100:116].astype(np.float32).copy()

    params = (WORK / "ref_pr158/encoder_params.txt").read_text().split()
    b0, _, _ = run_tcm(tok0, params, bnn=5, surp_prefix=None)
    w0 = int((pred0 != gt).sum())
    print(f"Baseline [100:116] (bnn=5): stream={b0} B, wrong={w0} px", flush=True)

    renderer = dz_render.decode((WORK / "renderer157.bin").read_bytes()).eval().to(memory_format=torch.channels_last)
    net = DistortionNet().eval()
    net.load_state_dicts(posenet_sd_path, segnet_sd_path, torch.device("cpu"))
    segnet = net.segnet.eval().to(memory_format=torch.channels_last)

    run_surprisal_regime("S1_zero_spill", "S1", tok0, pred0, marg0, gt, renderer, segnet, params, b0, w0)
    run_surprisal_regime("S2_true_rdo", "S2", tok0, pred0, marg0, gt, renderer, segnet, params, b0, w0)

    # Half B: Deep 1px + Dist-2 + 2px-Pair SegNet Error Crushing (Phase 4B)
    print("\n--- Half B: Phase 4B Deep SegNet Crushing (d<=2 + 2px pairs) ---", flush=True)
    t0 = time.time()
    cur_tok = tok0.copy()
    cur_pred = pred0.copy()
    cur_marg = marg0.copy()
    win_r = 4
    nms_r = 11

    for rnd in range(1, 5):
        tok_prev_r = cur_tok.copy()
        pred_prev_r = cur_pred.copy()
        marg_prev_r = cur_marg.copy()

        err_mask = cur_pred != gt
        sel_frames = [[] for _ in range(16)]
        tok_try = cur_tok.copy()

        for i in range(1, 15):
            eys, exs = np.where(err_mask[i])
            if len(eys) == 0:
                continue
            if rnd <= 2:
                # Single pixel dist <= 2
                best_cand = {}
                for y, x in zip(eys, exs):
                    y, x = int(y), int(x)
                    A = int(gt[i, y, x])
                    em = float(cur_marg[i, y, x])
                    for dy, dx in OFFSETS_D2:
                        ny, nx = y + dy, x + dx
                        if not (0 <= ny < H and 0 <= nx < W) or int(cur_tok[i, ny, nx]) == A:
                            continue
                        sp_cnt = 0
                        for oy, ox in ((ny - 1, nx), (ny + 1, nx), (ny, nx - 1), (ny, nx + 1)):
                            if 0 <= oy < H and 0 <= ox < W and int(cur_tok[i, oy, ox]) == A:
                                sp_cnt += 1
                        mp = int(cur_tok[i - 1, ny, nx] == A)
                        mn = int(cur_tok[i + 1, ny, nx] == A)
                        dist = abs(dy) + abs(dx)
                        sc = -2.0 * em + 2.5 * mp + 1.5 * mn + 1.2 * sp_cnt - 0.5 * dist
                        key = (ny, nx, A)
                        if key not in best_cand or sc > best_cand[key][0]:
                            best_cand[key] = (sc, ny, nx, A, sp_cnt, mp, mn)
                cands = sorted(best_cand.values(), key=lambda z: z[0], reverse=True)
                blocked = np.zeros((H, W), dtype=bool)
                for _sc, ny, nx, A, sp_cnt, mp, mn in cands:
                    if blocked[ny, nx]:
                        continue
                    sel_frames[i].append(((ny, nx), (ny, nx), A, sp_cnt, mp, mn))
                    tok_try[i, ny, nx] = A
                    blocked[max(0, ny - nms_r) : min(H, ny + nms_r + 1), max(0, nx - nms_r) : min(W, nx + nms_r + 1)] = True
            else:
                # Rounds 3-4: 2-pixel adjacent pair flips (horizontal & vertical)
                best_pairs = {}
                for y, x in zip(eys, exs):
                    y, x = int(y), int(x)
                    A = int(gt[i, y, x])
                    em = float(cur_marg[i, y, x])
                    pairs = []
                    if x + 1 < W:
                        pairs.append(((y, x), (y, x + 1)))
                    if x - 1 >= 0:
                        pairs.append(((y, x - 1), (y, x)))
                    if y + 1 < H:
                        pairs.append(((y, x), (y + 1, x)))
                    if y - 1 >= 0:
                        pairs.append(((y - 1, x), (y, x)))
                    for p1, p2 in pairs:
                        if int(cur_tok[i, p1[0], p1[1]]) == A and int(cur_tok[i, p2[0], p2[1]]) == A:
                            continue
                        mp = int(cur_tok[i - 1, y, x] == A)
                        mn = int(cur_tok[i + 1, y, x] == A)
                        sc = -2.0 * em + 2.0 * (mp + mn) + (1.0 if A in (1, 3) else 0.0)
                        key = (p1, p2, A)
                        if key not in best_pairs or sc > best_pairs[key][0]:
                            best_pairs[key] = (sc, p1, p2, A, 0, mp, mn)
                cands = sorted(best_pairs.values(), key=lambda z: z[0], reverse=True)
                blocked = np.zeros((H, W), dtype=bool)
                for _sc, p1, p2, A, sp_cnt, mp, mn in cands:
                    if blocked[p1[0], p1[1]] or blocked[p2[0], p2[1]]:
                        continue
                    sel_frames[i].append((p1, p2, A, sp_cnt, mp, mn))
                    tok_try[i, p1[0], p1[1]] = A
                    tok_try[i, p2[0], p2[1]] = A
                    y0, y1 = max(0, min(p1[0], p2[0]) - nms_r), min(H, max(p1[0], p2[0]) + nms_r + 1)
                    x0, x1 = max(0, min(p1[1], p2[1]) - nms_r), min(W, max(p1[1], p2[1]) + nms_r + 1)
                    blocked[y0:y1, x0:x1] = True

        act_fis = [i for i in range(1, 15) if sel_frames[i]]
        kept_rnd = 0
        if act_fis:
            pr_try, _ = seg_eval(renderer, segnet, tok_try[act_fis])
            mod_fis = []
            for pos, i in enumerate(act_fis):
                eb = cur_pred[i] != gt[i]
                ea = pr_try[pos] != gt[i]
                k_f = 0
                for p1, p2, A, sp_cnt, mp, mn in sel_frames[i]:
                    y0 = max(0, min(p1[0], p2[0]) - win_r)
                    y1 = min(H, max(p1[0], p2[0]) + win_r + 1)
                    x0 = max(0, min(p1[1], p2[1]) - win_r)
                    x1 = min(W, max(p1[1], p2[1]) + win_r + 1)
                    de = int(ea[y0:y1, x0:x1].sum()) - int(eb[y0:y1, x0:x1].sum())
                    if rnd <= 2:
                        ok = (de <= -2) or (de == -1 and (sp_cnt >= 2 or mp or mn))
                    else:
                        ok = de <= -3
                    if ok:
                        cur_tok[i, p1[0], p1[1]] = A
                        cur_tok[i, p2[0], p2[1]] = A
                        k_f += 1
                if k_f > 0:
                    mod_fis.append(i)
                    kept_rnd += k_f

            # Exact whole-frame SegNet sync after EVERY round with revert if wa > wb
            revs = 0
            if mod_fis:
                pr_wf, mg_wf = seg_eval(renderer, segnet, cur_tok[mod_fis])
                for idx_m, i in enumerate(mod_fis):
                    wb = int((pred_prev_r[i] != gt[i]).sum())
                    wa = int((pr_wf[idx_m] != gt[i]).sum())
                    if wa > wb:
                        cur_tok[i] = tok_prev_r[i]
                        cur_pred[i] = pred_prev_r[i]
                        cur_marg[i] = marg_prev_r[i]
                        revs += 1
                    else:
                        cur_pred[i] = pr_wf[idx_m]
                        cur_marg[i] = mg_wf[idx_m]

        b_cur, _, _ = run_tcm(cur_tok, params, bnn=5, surp_prefix=None)
        w_cur = int((cur_pred != gt).sum())
        report(f"4B R{rnd} (kept={kept_rnd})", b_cur, w_cur, b0, w0, time.time() - t0)


if __name__ == "__main__":
    main()
