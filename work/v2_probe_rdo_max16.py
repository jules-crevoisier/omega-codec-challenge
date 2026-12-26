#!/usr/bin/env python3
from __future__ import annotations

import argparse
from collections import deque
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
    p_in = Path("/tmp/f1_in.u8")
    p_out = Path("/tmp/f1_out.tcm")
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
        f"  [{tag:34s}] ({dt:5.1f}s) | bytes={b_cur} ({db:+4d} B) | wrong={w_cur} ({dw:+4d} px) | "
        f"600f extrap: {ext_b:+7.0f} B, {ext_w:+6.0f} px -> d_score={ext_sc:+.6f}",
        flush=True,
    )


def find_4cc_mask(mask: np.ndarray) -> list[list[tuple[int, int]]]:
    ys, xs = np.where(mask)
    if len(ys) == 0:
        return []
    pts = set(zip(ys.tolist(), xs.tolist()))
    ccs = []
    while pts:
        seed = pts.pop()
        q = deque([seed])
        cc = [seed]
        while q:
            y, x = q.popleft()
            for nb in ((y - 1, x), (y + 1, x), (y, x - 1), (y, x + 1)):
                if nb in pts:
                    pts.remove(nb)
                    q.append(nb)
                    cc.append(nb)
        ccs.append(cc)
    return ccs


def blob_census_600():
    t0 = time.time()
    gt600 = np.load(WORK / "gt_seg.npy")
    pred600 = np.load(WORK / "pred_p3c_600.npy")
    err600 = pred600 != gt600
    n_frames_ge8 = 0
    n_cc_ge8 = 0
    tot_px_ge8 = 0
    all_ccs = []
    for f in range(600):
        ccs = find_4cc_mask(err600[f])
        has_ge8 = False
        for cc in ccs:
            if len(cc) >= 8:
                has_ge8 = True
                n_cc_ge8 += 1
                tot_px_ge8 += len(cc)
                ys = np.array([p[0] for p in cc], dtype=np.int64)
                xs = np.array([p[1] for p in cc], dtype=np.int64)
                gt_cls = int(np.bincount(gt600[f, ys, xs], minlength=5).argmax())
                pr_cls = int(np.bincount(pred600[f, ys, xs], minlength=5).argmax())
                all_ccs.append((len(cc), f, gt_cls, pr_cls))
        if has_ge8:
            n_frames_ge8 += 1
    all_ccs.sort(reverse=True)
    top10 = [(f, sz, gc, pc) for sz, f, gc, pc in all_ccs[:10]]
    print(
        f"=== 600f Error-Blob Census (>=8 px CCs) ({time.time()-t0:.1f}s) ===\n"
        f"  frames_with_CC>=8: {n_frames_ge8}/600 | n_CC>=8: {n_cc_ge8} | total_px_in_CC>=8: {tot_px_ge8}/{int(err600.sum())} ({100.0*tot_px_ge8/max(1,int(err600.sum())):.1f}%)\n"
        f"  top10 (frame, size, gt_cls, pred_cls): {top10}",
        flush=True,
    )


def apply_per_error_unflip_v2(
    cur_tok,
    cur_pred,
    cur_marg,
    tok_prev,
    pred_prev,
    marg_prev,
    gt,
    renderer,
    segnet,
    kept_edits_by_frame: dict[int, list],
    radius: int,
    require_nonincreasing: bool = True,
    max_allowed_dw_map: dict[int, int] | None = None,
):
    mod_fis = sorted(kept_edits_by_frame.keys())
    if not mod_fis:
        return 0, 0, 0
    pr_wf, mg_wf = seg_eval(renderer, segnet, cur_tok[mod_fis])

    unflip_fis = []
    rem_edits_map: dict[int, list] = {}
    split_fis = []
    rev_full = 0
    unflipped_cnt = 0
    split_saved_cnt = 0

    for idx_m, i in enumerate(mod_fis):
        wb = int((pred_prev[i] != gt[i]).sum())
        wa = int((pr_wf[idx_m] != gt[i]).sum())
        lim = 0 if require_nonincreasing else max_allowed_dw_map[i]
        if wa <= wb + lim:
            cur_pred[i] = pr_wf[idx_m]
            cur_marg[i] = mg_wf[idx_m]
        else:
            new_err = (pr_wf[idx_m] != gt[i]) & (pred_prev[i] == gt[i])
            nys, nxs = np.where(new_err)
            if len(nys) == 0:
                cur_pred[i] = pr_wf[idx_m]
                cur_marg[i] = mg_wf[idx_m]
                continue
            unflipped_this = 0
            rem = []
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
                else:
                    rem.append((pts, orig_vals))
            rem_edits_map[i] = rem
            if unflipped_this > 0:
                unflipped_cnt += unflipped_this
                unflip_fis.append(i)
            else:
                if len(rem) >= 2:
                    split_fis.append(i)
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
                if len(rem_edits_map[i]) >= 2:
                    split_fis.append(i)
                else:
                    cur_tok[i] = tok_prev[i]
                    cur_pred[i] = pred_prev[i]
                    cur_marg[i] = marg_prev[i]
                    rev_full += 1

    if split_fis:
        half_toks = []
        half_slices = []
        for i in split_fis:
            rem = rem_edits_map[i]
            mid = len(rem) // 2
            h1, h2 = rem[:mid], rem[mid:]
            # Build H1 / H2 by reverting the other half from cur_tok[i]
            # (equivalently applying h1 or h2 onto tok_prev[i]; let's apply onto tok_prev[i])
            t_cur = cur_tok[i]
            # Collect target values for edits in rem directly from t_cur
            t1 = tok_prev[i].copy()
            for pts, _ov in h1:
                for py, px in pts:
                    t1[py, px] = t_cur[py, px]
            t2 = tok_prev[i].copy()
            for pts, _ov in h2:
                for py, px in pts:
                    t2[py, px] = t_cur[py, px]
            half_toks.append(t1)
            half_toks.append(t2)
            half_slices.append((t1, t2))
        pr_sp, mg_sp = seg_eval(renderer, segnet, np.stack(half_toks, axis=0))
        for j, i in enumerate(split_fis):
            wb = int((pred_prev[i] != gt[i]).sum())
            lim = 0 if require_nonincreasing else max_allowed_dw_map[i]
            p1, p2 = pr_sp[2 * j], pr_sp[2 * j + 1]
            m1, m2 = mg_sp[2 * j], mg_sp[2 * j + 1]
            t1, t2 = half_slices[j]
            w1 = int((p1 != gt[i]).sum())
            w2 = int((p2 != gt[i]).sum())
            if w1 <= w2:
                best_w, best_t, best_p, best_m = w1, t1, p1, m1
            else:
                best_w, best_t, best_p, best_m = w2, t2, p2, m2
            if best_w <= wb + lim:
                cur_tok[i] = best_t
                cur_pred[i] = best_p
                cur_marg[i] = best_m
                split_saved_cnt += 1
            else:
                cur_tok[i] = tok_prev[i]
                cur_pred[i] = pred_prev[i]
                cur_marg[i] = marg_prev[i]
                rev_full += 1

    return unflipped_cnt, split_saved_cnt, rev_full


def stage0_blob_rescue(cur_tok, cur_pred, cur_marg, gt, renderer, segnet):
    print("\n=== STAGE 0: Large Error-Blob Dilation Rescue (CC >= 8) ===", flush=True)
    tot_blobs = 0
    acc_blobs = 0
    tot_fixed = 0
    tot_flips = 0
    for i in range(1, 15):
        ccs = [cc for cc in find_4cc_mask(cur_pred[i] != gt[i]) if len(cc) >= 8]
        if not ccs:
            continue
        ccs.sort(key=len, reverse=True)
        for cc in ccs:
            if len(cc) < 8:
                continue
            tot_blobs += 1
            ys = np.array([p[0] for p in cc], dtype=np.int64)
            xs = np.array([p[1] for p in cc], dtype=np.int64)
            A = int(np.bincount(gt[i, ys, xs], minlength=5).argmax())
            B = int(np.bincount(cur_pred[i, ys, xs], minlength=5).argmax())
            cc_mask = np.zeros((H, W), dtype=bool)
            cc_mask[ys, xs] = True

            # 4-neighbors and 8-neighbors of cc_mask (excluding cc_mask itself)
            u = np.pad(cc_mask, ((1, 1), (1, 1)), mode="constant", constant_values=False)
            n4 = u[:-2, 1:-1] | u[2:, 1:-1] | u[1:-1, :-2] | u[1:-1, 2:]
            n8_cnt = (
                u[:-2, :-2].astype(np.int8)
                + u[:-2, 1:-1]
                + u[:-2, 2:]
                + u[1:-1, :-2]
                + u[1:-1, 2:]
                + u[2:, :-2]
                + u[2:, 1:-1]
                + u[2:, 2:]
            )
            ring4_only = n4 & (~cc_mask)
            ring8_only = (n8_cnt > 0) & (~cc_mask)

            yy, xx = np.meshgrid(np.arange(H), np.arange(W), indexing="ij")
            chk = ((yy + xx) % 2) == 0

            base_t = cur_tok[i].copy()
            base_t[cc_mask & (base_t != A)] = A

            cands = []
            # cand1: 4-ring dilation into B
            t1 = base_t.copy()
            t1[ring4_only & (cur_tok[i] == B)] = A
            cands.append(("ring4", t1))
            # cand2: tight 4-ring (>=2 8-neighbors in C)
            t2 = base_t.copy()
            t2[ring4_only & (cur_tok[i] == B) & (n8_cnt >= 2)] = A
            cands.append(("tight4", t2))
            # cand3: checkerboard 4-ring
            t3 = base_t.copy()
            t3[ring4_only & (cur_tok[i] == B) & chk] = A
            cands.append(("chk4", t3))
            if len(cc) >= 20:
                t4 = base_t.copy()
                t4[ring8_only & (cur_tok[i] == B)] = A
                cands.append(("ring8", t4))

            pr_c, mg_c = seg_eval(renderer, segnet, np.stack([c[1] for c in cands], axis=0))
            wb = int((cur_pred[i] != gt[i]).sum())
            best_obj = -1e9
            best_idx = -1
            for ci, (cname, ct) in enumerate(cands):
                wa = int((pr_c[ci] != gt[i]).sum())
                fixed = wb - wa
                nflips = int((ct != cur_tok[i]).sum())
                obj = fixed * 10.185 - nflips * 3.5
                print(
                    f"  f={100+i} CC(sz={len(cc)}, A={A}, B={B}) {cname:6s}: flips={nflips:3d}, fixed={fixed:+4d} px, obj={obj:+6.1f}",
                    flush=True,
                )
                if fixed >= 4 and fixed * 10.185 > nflips * 5.0 and obj > best_obj:
                    best_obj = obj
                    best_idx = ci
            if best_idx >= 0:
                cname, ct = cands[best_idx]
                wa = int((pr_c[best_idx] != gt[i]).sum())
                fixed = wb - wa
                nflips = int((ct != cur_tok[i]).sum())
                cur_tok[i] = ct
                cur_pred[i] = pr_c[best_idx]
                cur_marg[i] = mg_c[best_idx]
                acc_blobs += 1
                tot_fixed += fixed
                tot_flips += nflips
                print(f"  -> ACCEPTED {cname} on f={100+i}: fixed={fixed} px, flips={nflips}", flush=True)
    print(f"Stage 0 summary: accepted {acc_blobs}/{tot_blobs} blobs, total_fixed={tot_fixed} px, total_flips={tot_flips}", flush=True)


def run_stage1():
    torch.set_num_threads(2)
    blob_census_600()

    gt = np.load(WORK / "gt_seg.npy")[100:116].copy()
    tok0 = np.load(WORK / "tok_p3c_600.npy")[100:116].copy()
    pred0 = np.load(WORK / "pred_p3c_600.npy")[100:116].copy()
    marg0 = np.load(WORK / "margin_p3c_600.npy")[100:116].astype(np.float32).copy()

    params = (WORK / "ref_pr158/encoder_params.txt").read_text().split()
    tcm_extra = ["bnn=8", "lr2=20", "apmr=8"]
    b0, _, _ = run_tcm(tok0, params, tcm_extra, surp_prefix=None)
    w0 = int((pred0 != gt).sum())
    print(f"\nBaseline [100:116] (bnn=8 lr2=20 apmr=8): stream={b0} B, wrong={w0} px", flush=True)

    renderer = dz_render.decode((WORK / "renderer157.bin").read_bytes()).eval().to(memory_format=torch.channels_last)
    net = DistortionNet().eval()
    net.load_state_dicts(posenet_sd_path, segnet_sd_path, torch.device("cpu"))
    segnet = net.segnet.eval().to(memory_format=torch.channels_last)

    cur_tok = tok0.copy()
    cur_pred = pred0.copy()
    cur_marg = marg0.copy()
    t0 = time.time()

    stage0_blob_rescue(cur_tok, cur_pred, cur_marg, gt, renderer, segnet)
    b_s0, _, _ = run_tcm(cur_tok, params, tcm_extra, surp_prefix=None)
    w_s0 = int((cur_pred != gt).sum())
    report("Stage0 blob_rescue", b_s0, w_s0, b0, w0, time.time() - t0)

    print("\n=== STAGE 1: 4B-Plus (5 rounds d<=2, tried set, NMS=7, split unflip r=18) ===", flush=True)
    win_r = 4
    nms_r = 7
    tried = set()
    for rnd in range(1, 6):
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
        kept_cnt = 0
        if act_fis:
            pr_try, _ = seg_eval(renderer, segnet, tok_try[act_fis])
            for pos, i in enumerate(act_fis):
                eb = cur_pred[i] != gt[i]
                ea = pr_try[pos] != gt[i]
                f_edits = []
                for pts, A, sp_cnt, mp, mn in sel_frames[i]:
                    y0 = max(0, pts[0][0] - win_r)
                    y1 = min(H, pts[0][0] + win_r + 1)
                    x0 = max(0, pts[0][1] - win_r)
                    x1 = min(W, pts[0][1] + win_r + 1)
                    de = int(ea[y0:y1, x0:x1].sum()) - int(eb[y0:y1, x0:x1].sum())
                    if rnd <= 3:
                        ok = (de <= -2) or (de == -1 and (sp_cnt >= 1 or mp or mn))
                    else:
                        ok = (de <= -2) or (de == -1 and (sp_cnt >= 2 or (mp and mn)))
                    if ok:
                        orig_vals = [int(cur_tok[i, pts[0][0], pts[0][1]])]
                        cur_tok[i, pts[0][0], pts[0][1]] = A
                        f_edits.append((pts, orig_vals))
                        kept_cnt += 1
                    else:
                        tried.add((i, pts[0][0], pts[0][1], A))
                if f_edits:
                    kept_by_f[i] = f_edits

        unf, sp_sv, rev = apply_per_error_unflip_v2(
            cur_tok, cur_pred, cur_marg, tok_prev, pred_prev, marg_prev, gt, renderer, segnet, kept_by_f, radius=18, require_nonincreasing=True
        )
        w_cur = int((cur_pred != gt).sum())
        if rnd in (3, 5):
            b_cur, _, _ = run_tcm(cur_tok, params, tcm_extra, surp_prefix=None)
            report(f"4B+ R{rnd} (k={kept_cnt},u={unf},sp={sp_sv},r={rev})", b_cur, w_cur, b0, w0, time.time() - t0)
        else:
            print(f"  [4B+ R{rnd} (k={kept_cnt},u={unf},sp={sp_sv},r={rev})] ({time.time()-t0:5.1f}s) | wrong={w_cur} ({w_cur-w0:+4d} px)", flush=True)

    np.savez("/tmp/f1_s1.npz", cur_tok=cur_tok, cur_pred=cur_pred, cur_marg=cur_marg, b0=b0, w0=w0)
    print(f"Saved /tmp/f1_s1.npz cleanly in {time.time()-t0:.1f}s", flush=True)


def run_stage2():
    torch.set_num_threads(2)
    t0 = time.time()
    d = np.load("/tmp/f1_s1.npz")
    cur_tok = d["cur_tok"].copy()
    cur_pred = d["cur_pred"].copy()
    cur_marg = d["cur_marg"].astype(np.float32).copy()
    b0 = int(d["b0"])
    w0 = int(d["w0"])
    gt = np.load(WORK / "gt_seg.npy")[100:116].copy()

    params = (WORK / "ref_pr158/encoder_params.txt").read_text().split()
    tcm_extra = ["bnn=8", "lr2=20", "apmr=8"]
    surp_pref = "/tmp/f1surp"

    renderer = dz_render.decode((WORK / "renderer157.bin").read_bytes()).eval().to(memory_format=torch.channels_last)
    net = DistortionNet().eval()
    net.load_state_dicts(posenet_sd_path, segnet_sd_path, torch.device("cpu"))
    segnet = net.segnet.eval().to(memory_format=torch.channels_last)

    b_start, cur_q4, cur_best = run_tcm(cur_tok, params, tcm_extra, surp_prefix=surp_pref)
    report("Stage1 entry", b_start, int((cur_pred != gt).sum()), b0, w0, time.time() - t0)

    win_r = 4

    # === Stage 2A: S1-Causal ===
    print("\n=== STAGE 2A: S1-Causal (de<=0, m>0.0, NMS=7, causal-future supp, split unflip r=16) ===", flush=True)
    nms_2a = 7
    tried_2a = set()
    s1_rounds = [
        (1, 64),
        (2, 40),
        (3, 24),
        (4, 16),
    ]
    for rnd, th in s1_rounds:
        kept_rnd = unf_rnd = sp_rnd = rev_rnd = prop_rnd = 0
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
                N_, S_, W_, E_ = u[:-2, 1:-1], u[2:, 1:-1], u[1:-1, :-2], u[1:-1, 2:]
                n_ag = (N_ == bc).astype(np.int8) + (S_ == bc) + (W_ == bc) + (E_ == bc)
                e_ok = E_ == bc
                s_ok = S_ == bc
                n_ok = cur_tok[i + 1] == bc
                e_hurt = E_ == t
                s_hurt = S_ == t
                fut_ok = e_ok.astype(np.int8) + s_ok + n_ok
                no_es_hurt = (~e_hurt) & (~s_hurt)

                if rnd == 1:
                    cond = ((e_hurt.astype(np.int8) + s_hurt) <= 1) & ((n_ag >= 2) | n_ok)
                elif rnd == 2:
                    cond = no_es_hurt | (fut_ok >= 2) | (n_ag >= 3)
                elif rnd == 3:
                    cond = no_es_hurt | (e_ok & s_ok) | (n_ag >= 3)
                else:
                    cond = no_es_hurt & (fut_ok >= 1)

                cand = (q4i >= th) & (bc < 5) & (t != bc) & cond & (cur_marg[i] > 0.0)
                ys, xs = np.where(cand)
                order = np.argsort(q4i[ys, xs])[::-1]
                blocked = np.zeros((H, W), dtype=bool)
                sel = []
                for k in order:
                    y, x = int(ys[k]), int(xs[k])
                    tc = int(bc[y, x])
                    if blocked[y, x] or (i, y, x, tc) in tried_2a:
                        continue
                    sel.append((y, x, tc))
                    tok_try[pos, y, x] = tc
                    blocked[max(0, y - nms_2a) : min(H, y + nms_2a + 1), max(0, x - nms_2a) : min(W, x + nms_2a + 1)] = True
                sel_all.append(sel)
                prop_rnd += len(sel)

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
                    else:
                        tried_2a.add((i, y, x, tc))
                if f_edits:
                    kept_by_f[i] = f_edits

            u, sp_sv, r = apply_per_error_unflip_v2(
                cur_tok, cur_pred, cur_marg, tok_prev, pred_prev, marg_prev, gt, renderer, segnet, kept_by_f, radius=16, require_nonincreasing=True
            )
            unf_rnd += u
            sp_rnd += sp_sv
            rev_rnd += r

        b_cur, cur_q4, cur_best = run_tcm(cur_tok, params, tcm_extra, surp_prefix=surp_pref)
        w_cur = int((cur_pred != gt).sum())
        report(f"2A R{rnd} th={th} p={prop_rnd} k={kept_rnd} u={unf_rnd} sp={sp_rnd} r={rev_rnd}", b_cur, w_cur, b0, w0, time.time() - t0)

    # === Stage 2B: S2-Causal (Lagrangian de<=1) ===
    print("\n=== STAGE 2B: S2-Causal (Lagrangian de<=1, NMS=9, causal-future supp) ===", flush=True)
    nms_2b = 9
    tried_2b = set()
    for rnd, th in ((1, 144), (2, 112)):
        kept_rnd = unf_rnd = sp_rnd = rev_rnd = prop_rnd = 0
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
                N_, S_, W_, E_ = u[:-2, 1:-1], u[2:, 1:-1], u[1:-1, :-2], u[1:-1, 2:]
                n_ag = (N_ == bc).astype(np.int8) + (S_ == bc) + (W_ == bc) + (E_ == bc)
                e_ok = E_ == bc
                s_ok = S_ == bc
                n_ok = cur_tok[i + 1] == bc
                e_hurt = E_ == t
                s_hurt = S_ == t
                fut_ok = e_ok.astype(np.int8) + s_ok + n_ok
                no_es_hurt = (~e_hurt) & (~s_hurt)

                if rnd == 1:
                    cond = no_es_hurt | (fut_ok >= 2) | (n_ag >= 3)
                else:
                    cond = no_es_hurt & ((fut_ok >= 2) | (n_ag >= 3))

                cand = (q4i >= th) & (bc < 5) & (t != bc) & cond
                ys, xs = np.where(cand)
                order = np.argsort(q4i[ys, xs])[::-1]
                blocked = np.zeros((H, W), dtype=bool)
                sel = []
                for k in order:
                    y, x = int(ys[k]), int(xs[k])
                    tc = int(bc[y, x])
                    if blocked[y, x] or (i, y, x, tc) in tried_2b:
                        continue
                    sel.append((y, x, tc))
                    tok_try[pos, y, x] = tc
                    blocked[max(0, y - nms_2b) : min(H, y + nms_2b + 1), max(0, x - nms_2b) : min(W, x + nms_2b + 1)] = True
                sel_all.append(sel)
                prop_rnd += len(sel)

            pr_try, _ = seg_eval(renderer, segnet, tok_try)
            kept_by_f = {}
            max_dw = {}
            for pos, i in enumerate(fis):
                eb = cur_pred[i] != gt[i]
                ea = pr_try[pos] != gt[i]
                f_edits = []
                allow_dw = 0
                for y, x, tc in sel_all[pos]:
                    y0, y1 = max(0, y - win_r), min(H, y + win_r + 1)
                    x0, x1 = max(0, x - win_r), min(W, x + win_r + 1)
                    de = int(ea[y0:y1, x0:x1].sum()) - int(eb[y0:y1, x0:x1].sum())
                    if de <= 1:
                        orig_v = int(cur_tok[i, y, x])
                        cur_tok[i, y, x] = tc
                        f_edits.append((((y, x),), [orig_v]))
                        kept_rnd += 1
                        if de == 1:
                            allow_dw += 1
                    else:
                        tried_2b.add((i, y, x, tc))
                if f_edits:
                    kept_by_f[i] = f_edits
                    max_dw[i] = allow_dw

            u, sp_sv, r = apply_per_error_unflip_v2(
                cur_tok, cur_pred, cur_marg, tok_prev, pred_prev, marg_prev, gt, renderer, segnet, kept_by_f, radius=16, require_nonincreasing=False, max_allowed_dw_map=max_dw
            )
            unf_rnd += u
            sp_rnd += sp_sv
            rev_rnd += r

        b_cur, cur_q4, cur_best = run_tcm(cur_tok, params, tcm_extra, surp_prefix=surp_pref)
        w_cur = int((cur_pred != gt).sum())
        report(f"2B R{rnd} th={th} p={prop_rnd} k={kept_rnd} u={unf_rnd} sp={sp_rnd} r={rev_rnd}", b_cur, w_cur, b0, w0, time.time() - t0)

    # === Stage 2C: S3-Speck (2-px & 3-px isolated specks) ===
    print("\n=== STAGE 2C: S3-Speck (2-px & 3-px isolated specks, NMS=9) ===", flush=True)
    kept_s3 = unf_s3 = sp_s3 = rev_s3 = prop_s3 = 0
    for parity in (0, 1):
        fis = [i for i in range(1, 15) if (i % 2) == parity]
        tok_prev = cur_tok.copy()
        pred_prev = cur_pred.copy()
        marg_prev = cur_marg.copy()
        tok_try = cur_tok[fis].copy()
        sel_all = []
        for pos, i in enumerate(fis):
            t = cur_tok[i]
            q4i = cur_q4[i]
            bc = cur_best[i]
            cand_ccs: dict[tuple[tuple[int, int], ...], tuple[int, int]] = {}

            # Method A: same-class 4-CCs inside (q4i >= 32) & (t != bc)
            mask1 = (q4i >= 32) & (t != bc)
            for cls in range(5):
                for cc in find_4cc_mask(mask1 & (t == cls)):
                    if len(cc) in (2, 3):
                        cand_ccs[tuple(sorted(cc))] = (cls, int(sum(int(q4i[y, x]) for y, x in cc)))

            # Method B: same-class 4-CCs of t seeded by (q4i >= 64) & (t != bc)
            sys_, sxs_ = np.where((q4i >= 64) & (t != bc))
            seen_b = set()
            for sy, sx in zip(sys_.tolist(), sxs_.tolist()):
                if (sy, sx) in seen_b:
                    continue
                cls = int(t[sy, sx])
                q = deque([(sy, sx)])
                cc = [(sy, sx)]
                local_seen = {(sy, sx)}
                too_big = False
                while q:
                    y, x = q.popleft()
                    for ny, nx in ((y - 1, x), (y + 1, x), (y, x - 1), (y, x + 1)):
                        if 0 <= ny < H and 0 <= nx < W and (ny, nx) not in local_seen and int(t[ny, nx]) == cls:
                            local_seen.add((ny, nx))
                            cc.append((ny, nx))
                            q.append((ny, nx))
                            if len(cc) > 3:
                                too_big = True
                                break
                    if too_big:
                        break
                seen_b.update(local_seen)
                if len(cc) in (2, 3):
                    cand_ccs[tuple(sorted(cc))] = (cls, int(sum(int(q4i[y, x]) for y, x in cc)))

            # Filter outer 4-neighbors & score
            scored = []
            for pts_t, (cls, sum_q4) in cand_ccs.items():
                if sum_q4 < 112:
                    continue
                pts_set = set(pts_t)
                nbr_vals = []
                for y, x in pts_t:
                    for ny, nx in ((y - 1, x), (y + 1, x), (y, x - 1), (y, x + 1)):
                        if 0 <= ny < H and 0 <= nx < W and (ny, nx) not in pts_set:
                            nbr_vals.append(int(t[ny, nx]))
                if not nbr_vals:
                    continue
                cnts = np.bincount(nbr_vals, minlength=5)
                B_cls = int(cnts.argmax())
                if B_cls != cls and int(cnts[B_cls]) * 5 >= 4 * len(nbr_vals):
                    scored.append((sum_q4, pts_t, B_cls))

            scored.sort(reverse=True)
            blocked = np.zeros((H, W), dtype=bool)
            sel = []
            for sum_q4, pts_t, B_cls in scored:
                if any(blocked[y, x] for y, x in pts_t):
                    continue
                sel.append((pts_t, B_cls, sum_q4))
                for y, x in pts_t:
                    tok_try[pos, y, x] = B_cls
                y0 = max(0, min(p[0] for p in pts_t) - 9)
                y1 = min(H, max(p[0] for p in pts_t) + 10)
                x0 = max(0, min(p[1] for p in pts_t) - 9)
                x1 = min(W, max(p[1] for p in pts_t) + 10)
                blocked[y0:y1, x0:x1] = True
            sel_all.append(sel)
            prop_s3 += len(sel)

        pr_try, _ = seg_eval(renderer, segnet, tok_try)
        kept_by_f = {}
        max_dw = {}
        for pos, i in enumerate(fis):
            eb = cur_pred[i] != gt[i]
            ea = pr_try[pos] != gt[i]
            f_edits = []
            allow_dw = 0
            for pts_t, B_cls, sum_q4 in sel_all[pos]:
                y0 = max(0, min(p[0] for p in pts_t) - win_r)
                y1 = min(H, max(p[0] for p in pts_t) + win_r + 1)
                x0 = max(0, min(p[1] for p in pts_t) - win_r)
                x1 = min(W, max(p[1] for p in pts_t) + win_r + 1)
                de = int(ea[y0:y1, x0:x1].sum()) - int(eb[y0:y1, x0:x1].sum())
                ok = (de <= 0) or (de == 1 and sum_q4 >= 160) or (de == 2 and sum_q4 >= 320)
                if ok:
                    orig_vals = [int(cur_tok[i, y, x]) for y, x in pts_t]
                    for y, x in pts_t:
                        cur_tok[i, y, x] = B_cls
                    f_edits.append((pts_t, orig_vals))
                    kept_s3 += 1
                    if de > 0:
                        allow_dw += de
            if f_edits:
                kept_by_f[i] = f_edits
                max_dw[i] = allow_dw

        u, sp_sv, r = apply_per_error_unflip_v2(
            cur_tok, cur_pred, cur_marg, tok_prev, pred_prev, marg_prev, gt, renderer, segnet, kept_by_f, radius=16, require_nonincreasing=False, max_allowed_dw_map=max_dw
        )
        unf_s3 += u
        sp_s3 += sp_sv
        rev_s3 += r

    b_cur, _, _ = run_tcm(cur_tok, params, tcm_extra, surp_prefix=None)
    w_cur = int((cur_pred != gt).sum())
    report(f"2C S3 p={prop_s3} k={kept_s3} u={unf_s3} sp={sp_s3} r={rev_s3}", b_cur, w_cur, b0, w0, time.time() - t0)

    Path("/tmp/f1_s1.npz").unlink(missing_ok=True)
    Path(f"{surp_pref}.q4").unlink(missing_ok=True)
    Path(f"{surp_pref}.best").unlink(missing_ok=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", type=int, choices=[1, 2], required=True)
    args = ap.parse_args()
    if args.stage == 1:
        run_stage1()
    else:
        run_stage2()


if __name__ == "__main__":
    main()
