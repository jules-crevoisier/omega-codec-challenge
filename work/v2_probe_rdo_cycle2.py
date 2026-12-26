#!/usr/bin/env python3
from __future__ import annotations

import os
import sys
import time
from pathlib import Path
import numpy as np
import torch

REPO = Path(__file__).resolve().parent.parent
WORK = REPO / "work"
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(WORK))
sys.path.insert(0, str(REPO / "submissions/omega_codec_v2"))

import dz_render
from modules import DistortionNet, posenet_sd_path, segnet_sd_path
from v2_probe_rdo_max16 import (
    H,
    W,
    OFFSETS_D2,
    apply_per_error_unflip_v2,
    report,
    run_tcm,
    seg_eval,
)


def make_causal_masks(cur_tok: np.ndarray, cur_best: np.ndarray, i: int):
    t = cur_tok[i]
    bc = cur_best[i]
    u = np.pad(t, ((1, 1), (1, 1)), mode="edge")
    N_, S_, W_, E_ = u[:-2, 1:-1], u[2:, 1:-1], u[1:-1, :-2], u[1:-1, 2:]
    n_ag = (N_ == bc).astype(np.int8) + (S_ == bc) + (W_ == bc) + (E_ == bc)
    e_ok = E_ == bc
    s_ok = S_ == bc
    n_ok = cur_tok[i + 1] == bc
    e_hurt = E_ == t
    s_hurt = S_ == t
    fut_ok = e_ok.astype(np.int8) + s_ok + n_ok
    no_es_hurt = (~e_hurt) & (~s_hurt)
    return n_ag, e_ok, s_ok, n_ok, fut_ok, no_es_hurt


def run_single_flip_stage(
    cur_tok,
    cur_pred,
    cur_marg,
    cur_q4,
    cur_best,
    gt,
    renderer,
    segnet,
    cond_fn,
    max_de: int,
    nms_r: int = 9,
    win_r: int = 4,
    unflip_r: int = 20,
    m_min: float | None = None,
):
    kept = unf = sp = rev = prop = 0
    tried = set()
    for parity in (0, 1):
        fis = [i for i in range(1, 15) if (i % 2) == parity]
        tok_prev = cur_tok.copy()
        pred_prev = cur_pred.copy()
        marg_prev = cur_marg.copy()
        sel_map = {}
        tok_try_list = []
        act_fis = []
        for i in fis:
            t = cur_tok[i]
            bc = cur_best[i]
            q4i = cur_q4[i]
            n_ag, e_ok, s_ok, n_ok, fut_ok, no_es_hurt = make_causal_masks(cur_tok, cur_best, i)
            cand = (bc < 5) & (t != bc) & cond_fn(q4i, n_ag, e_ok, s_ok, n_ok, fut_ok, no_es_hurt)
            if m_min is not None:
                cand &= cur_marg[i] > m_min
            ys, xs = np.where(cand)
            if len(ys) == 0:
                continue
            order = np.argsort(q4i[ys, xs])[::-1]
            blocked = np.zeros((H, W), dtype=bool)
            sel = []
            t_mod = t.copy()
            for k in order:
                y, x = int(ys[k]), int(xs[k])
                tc = int(bc[y, x])
                if blocked[y, x] or (i, y, x, tc) in tried:
                    continue
                sel.append((y, x, tc))
                t_mod[y, x] = tc
                blocked[max(0, y - nms_r) : min(H, y + nms_r + 1), max(0, x - nms_r) : min(W, x + nms_r + 1)] = True
            if sel:
                sel_map[i] = sel
                act_fis.append(i)
                tok_try_list.append(t_mod)
                prop += len(sel)
        if not act_fis:
            continue
        pr_try, _ = seg_eval(renderer, segnet, np.stack(tok_try_list, axis=0))
        kept_by_f = {}
        max_dw = {}
        for pos, i in enumerate(act_fis):
            eb = cur_pred[i] != gt[i]
            ea = pr_try[pos] != gt[i]
            f_edits = []
            allow_dw = 0
            for y, x, tc in sel_map[i]:
                y0, y1 = max(0, y - win_r), min(H, y + win_r + 1)
                x0, x1 = max(0, x - win_r), min(W, x + win_r + 1)
                de = int(ea[y0:y1, x0:x1].sum()) - int(eb[y0:y1, x0:x1].sum())
                if de <= max_de:
                    orig_v = int(cur_tok[i, y, x])
                    cur_tok[i, y, x] = tc
                    f_edits.append((((y, x),), [orig_v]))
                    kept += 1
                    if de > 0:
                        allow_dw += de
                else:
                    tried.add((i, y, x, tc))
            if f_edits:
                kept_by_f[i] = f_edits
                max_dw[i] = allow_dw
        req_ni = max_de == 0
        u, sp_sv, r = apply_per_error_unflip_v2(
            cur_tok,
            cur_pred,
            cur_marg,
            tok_prev,
            pred_prev,
            marg_prev,
            gt,
            renderer,
            segnet,
            kept_by_f,
            radius=unflip_r,
            require_nonincreasing=req_ni,
            max_allowed_dw_map=None if req_ni else max_dw,
        )
        unf += u
        sp += sp_sv
        rev += r
    return prop, kept, unf, sp, rev


def run_notch_2px(cur_tok, cur_pred, cur_marg, cur_q4, cur_best, gt, renderer, segnet, nms_r: int = 9, win_r: int = 4, unflip_r: int = 20):
    kept = unf = sp = rev = prop = 0
    for parity in (0, 1):
        fis = [i for i in range(1, 15) if (i % 2) == parity]
        tok_prev = cur_tok.copy()
        pred_prev = cur_pred.copy()
        marg_prev = cur_marg.copy()
        sel_map = {}
        tok_try_list = []
        act_fis = []
        for i in fis:
            t = cur_tok[i]
            q4i = cur_q4[i]
            bc = cur_best[i]
            hi = (q4i >= 48) & (t != bc)
            cands = []
            # Horizontal pairs
            mh = hi[:, :-1] & hi[:, 1:] & (t[:, :-1] == t[:, 1:])
            ys, xs = np.where(mh)
            for y, x in zip(ys.tolist(), xs.tolist()):
                sq4 = int(q4i[y, x]) + int(q4i[y, x + 1])
                if sq4 < 128:
                    continue
                cls = int(t[y, x])
                nbrs = []
                for ny, nx in ((y - 1, x), (y + 1, x), (y, x - 1), (y - 1, x + 1), (y + 1, x + 1), (y, x + 2)):
                    if 0 <= ny < H and 0 <= nx < W:
                        nbrs.append(int(t[ny, nx]))
                if not nbrs:
                    continue
                cnts = np.bincount(nbrs, minlength=5)
                B_cls = int(cnts.argmax())
                if B_cls != cls and int(cnts[B_cls]) >= 4:
                    cands.append((sq4, ((y, x), (y, x + 1)), B_cls))
            # Vertical pairs
            mv = hi[:-1, :] & hi[1:, :] & (t[:-1, :] == t[1:, :])
            ys, xs = np.where(mv)
            for y, x in zip(ys.tolist(), xs.tolist()):
                sq4 = int(q4i[y, x]) + int(q4i[y + 1, x])
                if sq4 < 128:
                    continue
                cls = int(t[y, x])
                nbrs = []
                for ny, nx in ((y, x - 1), (y, x + 1), (y - 1, x), (y + 1, x - 1), (y + 1, x + 1), (y + 2, x)):
                    if 0 <= ny < H and 0 <= nx < W:
                        nbrs.append(int(t[ny, nx]))
                if not nbrs:
                    continue
                cnts = np.bincount(nbrs, minlength=5)
                B_cls = int(cnts.argmax())
                if B_cls != cls and int(cnts[B_cls]) >= 4:
                    cands.append((sq4, ((y, x), (y + 1, x)), B_cls))
            if not cands:
                continue
            cands.sort(reverse=True)
            blocked = np.zeros((H, W), dtype=bool)
            sel = []
            t_mod = t.copy()
            for sq4, pts, B_cls in cands:
                if any(blocked[y, x] for y, x in pts):
                    continue
                sel.append((pts, B_cls, sq4))
                for y, x in pts:
                    t_mod[y, x] = B_cls
                y0 = max(0, min(p[0] for p in pts) - nms_r)
                y1 = min(H, max(p[0] for p in pts) + nms_r + 1)
                x0 = max(0, min(p[1] for p in pts) - nms_r)
                x1 = min(W, max(p[1] for p in pts) + nms_r + 1)
                blocked[y0:y1, x0:x1] = True
            if sel:
                sel_map[i] = sel
                act_fis.append(i)
                tok_try_list.append(t_mod)
                prop += len(sel)
        if not act_fis:
            continue
        pr_try, _ = seg_eval(renderer, segnet, np.stack(tok_try_list, axis=0))
        kept_by_f = {}
        max_dw = {}
        for pos, i in enumerate(act_fis):
            eb = cur_pred[i] != gt[i]
            ea = pr_try[pos] != gt[i]
            f_edits = []
            allow_dw = 0
            for pts, B_cls, sq4 in sel_map[i]:
                y0 = max(0, min(p[0] for p in pts) - win_r)
                y1 = min(H, max(p[0] for p in pts) + win_r + 1)
                x0 = max(0, min(p[1] for p in pts) - win_r)
                x1 = min(W, max(p[1] for p in pts) + win_r + 1)
                de = int(ea[y0:y1, x0:x1].sum()) - int(eb[y0:y1, x0:x1].sum())
                ok = (de <= 0) or (de == 1 and sq4 >= 144) or (de == 2 and sq4 >= 256)
                if ok:
                    orig_vals = [int(cur_tok[i, y, x]) for y, x in pts]
                    for y, x in pts:
                        cur_tok[i, y, x] = B_cls
                    f_edits.append((pts, orig_vals))
                    kept += 1
                    if de > 0:
                        allow_dw += de
            if f_edits:
                kept_by_f[i] = f_edits
                max_dw[i] = allow_dw
        u, sp_sv, r = apply_per_error_unflip_v2(
            cur_tok, cur_pred, cur_marg, tok_prev, pred_prev, marg_prev, gt, renderer, segnet, kept_by_f, radius=unflip_r, require_nonincreasing=False, max_allowed_dw_map=max_dw
        )
        unf += u
        sp += sp_sv
        rev += r
    return prop, kept, unf, sp, rev


def run_4b_cyc2(cur_tok, cur_pred, cur_marg, gt, renderer, segnet, n_rounds: int = 2, nms_r: int = 7, win_r: int = 4, unflip_r: int = 18):
    tried = set()
    tot_k = tot_u = tot_sp = tot_r = 0
    for _rnd in range(1, n_rounds + 1):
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
            best_cand = {}
            for y, x in zip(eys, exs):
                y, x = int(y), int(x)
                A = int(gt[i, y, x])
                em = float(cur_marg[i, y, x])
                for dy, dx in OFFSETS_D2:
                    ny, nx = y + dy, x + dx
                    if not (0 <= ny < H and 0 <= nx < W) or int(cur_tok[i, ny, nx]) == A:
                        continue
                    if (i, ny, nx, A) in tried:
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
                blocked[max(0, ny - nms_r) : min(H, ny + nms_r + 1), max(0, nx - nms_r) : min(W, nx + nms_r + 1)] = True
        act_fis = [i for i in range(1, 15) if sel_frames[i]]
        kept_by_f = {}
        if act_fis:
            pr_try, _ = seg_eval(renderer, segnet, tok_try[act_fis])
            for pos, i in enumerate(act_fis):
                eb = cur_pred[i] != gt[i]
                ea = pr_try[pos] != gt[i]
                f_edits = []
                for pts, A, sp_cnt, mp, mn in sel_frames[i]:
                    ny, nx = pts[0]
                    y0, y1 = max(0, ny - win_r), min(H, ny + win_r + 1)
                    x0, x1 = max(0, nx - win_r), min(W, nx + win_r + 1)
                    de = int(ea[y0:y1, x0:x1].sum()) - int(eb[y0:y1, x0:x1].sum())
                    ok = (de <= -2) or (de == -1 and (sp_cnt >= 2 or (mp and mn)))
                    if ok:
                        ov = int(cur_tok[i, ny, nx])
                        cur_tok[i, ny, nx] = A
                        f_edits.append((pts, [ov]))
                        tot_k += 1
                    else:
                        tried.add((i, ny, nx, A))
                if f_edits:
                    kept_by_f[i] = f_edits
        u, sp_sv, r = apply_per_error_unflip_v2(
            cur_tok, cur_pred, cur_marg, tok_prev, pred_prev, marg_prev, gt, renderer, segnet, kept_by_f, radius=unflip_r, require_nonincreasing=True
        )
        tot_u += u
        tot_sp += sp_sv
        tot_r += r
    return tot_k, tot_u, tot_sp, tot_r


def main():
    torch.set_num_threads(2)
    t0 = time.time()
    gt = np.load(WORK / "gt_seg.npy")[100:116].copy()
    cur_tok = np.load(WORK / "tok_v2_600.npy")[100:116].copy()
    cur_pred = np.load(WORK / "pred_v2_600.npy")[100:116].copy()
    cur_marg = np.load(WORK / "margin_v2_600.npy")[100:116].astype(np.float32).copy()

    params = (WORK / "ref_pr158/encoder_params.txt").read_text().split()
    tcm_extra = ["bnn=8", "lr2=16", "apmr=8", "apm5=1"]
    surp_pref = "/tmp/g1surp"

    renderer = dz_render.decode((WORK / "renderer157.bin").read_bytes()).eval().to(memory_format=torch.channels_last)
    net = DistortionNet().eval()
    net.load_state_dicts(posenet_sd_path, segnet_sd_path, torch.device("cpu"))
    segnet = net.segnet.eval().to(memory_format=torch.channels_last)

    b0, cur_q4, cur_best = run_tcm(cur_tok, params, tcm_extra, surp_prefix=surp_pref)
    w0 = int((cur_pred != gt).sum())
    print(f"=== Probe G1 Cycle-2 on tok_v2_600[100:116] | Base: bytes={b0} B, wrong={w0} px ===", flush=True)

    # G1a: S2-Causal th=96 de<=1
    p, k, u, sp, r = run_single_flip_stage(
        cur_tok, cur_pred, cur_marg, cur_q4, cur_best, gt, renderer, segnet,
        lambda q4i, n_ag, e_ok, s_ok, n_ok, fut_ok, no_es_hurt: (q4i >= 96) & no_es_hurt & (fut_ok >= 2),
        max_de=1, nms_r=9, unflip_r=20, m_min=None,
    )
    b1, cur_q4, cur_best = run_tcm(cur_tok, params, tcm_extra, surp_prefix=surp_pref)
    report(f"G1a_S2_th96 p={p} k={k} u={u} sp={sp} r={r}", b1, int((cur_pred != gt).sum()), b0, w0, time.time() - t0)

    # G1b: High-surprise multi-error Lagrangian flips (de<=2 @ q4>=208, de<=3 @ q4>=304)
    p2, k2, u2, sp2, r2 = run_single_flip_stage(
        cur_tok, cur_pred, cur_marg, cur_q4, cur_best, gt, renderer, segnet,
        lambda q4i, n_ag, e_ok, s_ok, n_ok, fut_ok, no_es_hurt: (q4i >= 208) & (no_es_hurt | (fut_ok >= 2) | (n_ag >= 3)),
        max_de=2, nms_r=9, unflip_r=20, m_min=None,
    )
    p3, k3, u3, sp3, r3 = run_single_flip_stage(
        cur_tok, cur_pred, cur_marg, cur_q4, cur_best, gt, renderer, segnet,
        lambda q4i, n_ag, e_ok, s_ok, n_ok, fut_ok, no_es_hurt: (q4i >= 304) & (no_es_hurt | (fut_ok >= 2)),
        max_de=3, nms_r=9, unflip_r=20, m_min=None,
    )
    b2, cur_q4, cur_best = run_tcm(cur_tok, params, tcm_extra, surp_prefix=surp_pref)
    report(f"G1b_multi p={p2+p3} k={k2+k3} u={u2+u3} r={r2+r3}", b2, int((cur_pred != gt).sum()), b0, w0, time.time() - t0)

    # G1c: 2-px adjacent boundary notch smoothing
    pn, kn, un, spn, rn = run_notch_2px(cur_tok, cur_pred, cur_marg, cur_q4, cur_best, gt, renderer, segnet)
    b3, cur_q4, cur_best = run_tcm(cur_tok, params, tcm_extra, surp_prefix=surp_pref)
    report(f"G1c_notch2 p={pn} k={kn} u={un} sp={spn} r={rn}", b3, int((cur_pred != gt).sum()), b0, w0, time.time() - t0)

    # G1d: Cycle-2 S1-Causal th=48 de<=0 m>0.0
    pd, kd, ud, spd, rd = run_single_flip_stage(
        cur_tok, cur_pred, cur_marg, cur_q4, cur_best, gt, renderer, segnet,
        lambda q4i, n_ag, e_ok, s_ok, n_ok, fut_ok, no_es_hurt: (q4i >= 48) & (no_es_hurt | (fut_ok >= 2) | (n_ag >= 3)),
        max_de=0, nms_r=9, unflip_r=20, m_min=0.0,
    )
    b4, cur_q4, cur_best = run_tcm(cur_tok, params, tcm_extra, surp_prefix=surp_pref)
    report(f"G1d_S1_c2 p={pd} k={kd} u={ud} sp={spd} r={rd}", b4, int((cur_pred != gt).sum()), b0, w0, time.time() - t0)

    # G1e: Cycle-2 4B-Plus (2 rounds)
    ke, ue, spe, re = run_4b_cyc2(cur_tok, cur_pred, cur_marg, gt, renderer, segnet, n_rounds=2)
    b5, _, _ = run_tcm(cur_tok, params, tcm_extra, surp_prefix=None)
    report(f"G1e_4B_c2 k={ke} u={ue} sp={spe} r={re}", b5, int((cur_pred != gt).sum()), b0, w0, time.time() - t0)

    for p in (Path(f"{surp_pref}.q4"), Path(f"{surp_pref}.best")):
        p.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
