#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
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
sys.path.insert(0, str(REPO / "submissions/omega_codec_v2"))

import dz_render
from modules import DistortionNet, posenet_sd_path, segnet_sd_path

H, W = 384, 512
OFFSETS_D2 = [(dy, dx) for dy in range(-2, 3) for dx in range(-2, 3) if abs(dy) + abs(dx) <= 2]


def atomic_save_npy(path: Path, arr: np.ndarray) -> None:
    tmp = path.with_suffix(".tmp.npy")
    with tmp.open("wb") as f:
        np.save(f, arr)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


@torch.inference_mode()
def seg_eval(renderer, segnet, tok_sub: np.ndarray, global_fis: list[int] | np.ndarray, batch_size: int = 4):
    N = len(tok_sub)
    pred = np.empty((N, H, W), dtype=np.uint8)
    marg = np.empty((N, H, W), dtype=np.float32)
    idx_all = torch.as_tensor(global_fis, dtype=torch.long)
    for s in range(0, N, batch_size):
        e = min(s + batch_size, N)
        tb = torch.from_numpy(np.ascontiguousarray(tok_sub[s:e])).long()
        logits = segnet(renderer(tb, idx_all[s:e]))
        pred[s:e] = logits.argmax(1).numpy().astype(np.uint8)
        top2 = logits.topk(2, dim=1).values
        marg[s:e] = (top2[:, 0] - top2[:, 1]).numpy()
    return pred, marg


def load_models():
    torch.set_num_threads(2)
    renderer = dz_render.decode((WORK / "renderer157.bin").read_bytes()).eval().to(memory_format=torch.channels_last)
    for p in renderer.parameters():
        p.requires_grad_(False)
    net = DistortionNet().eval()
    net.load_state_dicts(posenet_sd_path, segnet_sd_path, torch.device("cpu"))
    segnet = net.segnet.eval().to(memory_format=torch.channels_last)
    for p in segnet.parameters():
        p.requires_grad_(False)
    return renderer, segnet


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
    global_offset: int,
    radius: int,
    require_nonincreasing: bool = True,
    max_allowed_dw_map: dict[int, int] | None = None,
):
    mod_fis = sorted(kept_edits_by_frame.keys())
    if not mod_fis:
        return 0, 0, 0
    pr_wf, mg_wf = seg_eval(renderer, segnet, cur_tok[mod_fis], [global_offset + i for i in mod_fis])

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
        pr2, mg2 = seg_eval(renderer, segnet, cur_tok[unflip_fis], [global_offset + i for i in unflip_fis])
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
        half_fis = []
        half_slices = []
        for i in split_fis:
            rem = rem_edits_map[i]
            mid = len(rem) // 2
            h1, h2 = rem[:mid], rem[mid:]
            t_cur = cur_tok[i]
            t1 = tok_prev[i].copy()
            for pts, _ov in h1:
                for py, px in pts:
                    t1[py, px] = t_cur[py, px]
            t2 = tok_prev[i].copy()
            for pts, _ov in h2:
                for py, px in pts:
                    t2[py, px] = t_cur[py, px]
            half_toks.extend((t1, t2))
            half_fis.extend((global_offset + i, global_offset + i))
            half_slices.append((t1, t2))
        pr_sp, mg_sp = seg_eval(renderer, segnet, np.stack(half_toks, axis=0), half_fis)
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


def mark_dirty(dirty: np.ndarray, tok_after: np.ndarray, tok_before: np.ndarray) -> None:
    N = len(tok_after)
    for loc_i in range(N):
        diff = tok_after[loc_i] != tok_before[loc_i]
        if not diff.any():
            continue
        ys, xs = np.where(diff)
        for y, x in zip(ys.tolist(), xs.tolist()):
            dirty[loc_i, max(0, y - 1) : min(H, y + 2), max(0, x - 1) : min(W, x + 2)] = True
            if loc_i - 1 >= 0:
                dirty[loc_i - 1, y, x] = True
            if loc_i + 1 < N:
                dirty[loc_i + 1, y, x] = True


def phase_init():
    gt = np.load(WORK / "gt_seg.npy")
    tok0 = np.load(WORK / "tok_p3c_600.npy").astype(np.uint8)
    pred0 = np.load(WORK / "pred_p3c_600.npy").astype(np.uint8)
    marg0 = np.load(WORK / "margin_p3c_600.npy").astype(np.float16)
    atomic_save_npy(WORK / "tok_v2_600.npy", tok0)
    atomic_save_npy(WORK / "pred_v2_600.npy", pred0)
    atomic_save_npy(WORK / "margin_v2_600.npy", marg0)
    w0 = int((pred0 != gt).sum())
    print(f"[init] Saved tok_v2_600, pred_v2_600, margin_v2_600 | baseline 600f wrong_undith={w0:,} px", flush=True)


def phase_p1(S: int, E: int):
    t0 = time.time()
    N = E - S
    gt_all = np.load(WORK / "gt_seg.npy")
    tok_all = np.load(WORK / "tok_v2_600.npy")
    pred_all = np.load(WORK / "pred_v2_600.npy")
    marg_all = np.load(WORK / "margin_v2_600.npy")

    gt = gt_all[S:E]
    tok0 = tok_all[S:E].copy()
    cur_tok = tok0.copy()
    cur_pred = pred_all[S:E].copy()
    cur_marg = marg_all[S:E].astype(np.float32).copy()

    w_before = int((cur_pred != gt).sum())
    renderer, segnet = load_models()
    win_r = 4
    nms_r = 7
    tried = set()

    print(f"=== [P1 4B+] Chunk [{S}:{E}] ({N}f): wrong_before={w_before} ===", flush=True)
    for rnd in range(1, 5):
        tok_prev = cur_tok.copy()
        pred_prev = cur_pred.copy()
        marg_prev = cur_marg.copy()
        err_mask = cur_pred != gt
        sel_frames = [[] for _ in range(N)]
        tok_try = cur_tok.copy()

        for loc_i in range(N):
            g_i = S + loc_i
            eys, exs = np.where(err_mask[loc_i])
            if len(eys) == 0:
                continue
            prev_t = cur_tok[loc_i - 1] if loc_i > 0 else (tok_all[g_i - 1] if g_i > 0 else None)
            next_t = cur_tok[loc_i + 1] if (loc_i + 1 < N) else (tok_all[g_i + 1] if g_i < 599 else None)
            best_cand = {}
            for y, x in zip(eys, exs):
                y, x = int(y), int(x)
                A = int(gt[loc_i, y, x])
                em = float(cur_marg[loc_i, y, x])
                for dy, dx in OFFSETS_D2:
                    ny, nx = y + dy, x + dx
                    if not (0 <= ny < H and 0 <= nx < W) or int(cur_tok[loc_i, ny, nx]) == A:
                        continue
                    if (loc_i, ny, nx, A) in tried:
                        continue
                    sp_cnt = sum(
                        1
                        for oy, ox in ((ny - 1, nx), (ny + 1, nx), (ny, nx - 1), (ny, nx + 1))
                        if 0 <= oy < H and 0 <= ox < W and int(cur_tok[loc_i, oy, ox]) == A
                    )
                    mp = int(prev_t[ny, nx] == A) if prev_t is not None else 0
                    mn = int(next_t[ny, nx] == A) if next_t is not None else 0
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
                sel_frames[loc_i].append((pts, A, sp_cnt, mp, mn))
                tok_try[loc_i, ny, nx] = A
                blocked[max(0, ny - nms_r) : min(H, ny + nms_r + 1), max(0, nx - nms_r) : min(W, nx + nms_r + 1)] = True

        act_locs = [loc_i for loc_i in range(N) if sel_frames[loc_i]]
        kept_by_f = {}
        kept_cnt = 0
        if act_locs:
            pr_try, _ = seg_eval(renderer, segnet, tok_try[act_locs], [S + l for l in act_locs])
            for pos, loc_i in enumerate(act_locs):
                eb = cur_pred[loc_i] != gt[loc_i]
                ea = pr_try[pos] != gt[loc_i]
                f_edits = []
                for pts, A, sp_cnt, mp, mn in sel_frames[loc_i]:
                    ny, nx = pts[0]
                    y0, y1 = max(0, ny - win_r), min(H, ny + win_r + 1)
                    x0, x1 = max(0, nx - win_r), min(W, nx + win_r + 1)
                    de = int(ea[y0:y1, x0:x1].sum()) - int(eb[y0:y1, x0:x1].sum())
                    if rnd <= 3:
                        ok = (de <= -2) or (de == -1 and (sp_cnt >= 1 or mp or mn))
                    else:
                        ok = (de <= -2) or (de == -1 and (sp_cnt >= 2 or (mp and mn)))
                    if ok:
                        orig_val = int(cur_tok[loc_i, ny, nx])
                        cur_tok[loc_i, ny, nx] = A
                        f_edits.append((pts, [orig_val]))
                        kept_cnt += 1
                    else:
                        tried.add((loc_i, ny, nx, A))
                if f_edits:
                    kept_by_f[loc_i] = f_edits

        unf, sp_sv, rev = apply_per_error_unflip_v2(
            cur_tok, cur_pred, cur_marg, tok_prev, pred_prev, marg_prev, gt, renderer, segnet, kept_by_f, global_offset=S, radius=18, require_nonincreasing=True
        )
        print(
            f"  R{rnd}/4 ({time.time()-t0:5.1f}s, act={len(act_locs):2d}f): kept={kept_cnt:3d}, unf={unf:2d}, split={sp_sv}, rev={rev}, wrong={int((cur_pred != gt).sum())}",
            flush=True,
        )

    tok_all[S:E] = cur_tok
    pred_all[S:E] = cur_pred
    marg_all[S:E] = cur_marg.astype(np.float16)
    atomic_save_npy(WORK / "tok_v2_600.npy", tok_all)
    atomic_save_npy(WORK / "pred_v2_600.npy", pred_all)
    atomic_save_npy(WORK / "margin_v2_600.npy", marg_all)

    w_after = int((cur_pred != gt).sum())
    flips = int((cur_tok != tok0).sum())
    w_600 = int((pred_all != gt_all).sum())
    print(
        f"[P1 DONE] [{S}:{E}] in {time.time()-t0:.1f}s ({(time.time()-t0)/N:.2f}s/f) | "
        f"wrong {w_before} -> {w_after} ({w_after - w_before:+d}) | flips={flips} | 600f wrong={w_600:,}",
        flush=True,
    )


def phase_surp(S: int, E: int):
    t0 = time.time()
    w_s = max(0, S - 4)
    tok_all = np.load(WORK / "tok_v2_600.npy")
    p_u8 = Path("/tmp/v2_surp.u8")
    p_tcm = Path("/tmp/v2_surp.tcm")
    pref = "/tmp/v2_surp"

    np.ascontiguousarray(tok_all[w_s:E], dtype=np.uint8).tofile(p_u8)
    params = (WORK / "ref_pr158/encoder_params.txt").read_text().split() + ["bnn=8", "lr2=16", "apmr=8", "apm5=1"]
    env = {**os.environ, "TCM_SURPRISAL": pref}
    subprocess.run(
        ["./work/tcm_v3_cli", "e", str(p_u8), str(p_tcm), *params],
        check=True,
        env=env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    chunk_bytes = int(p_tcm.stat().st_size)
    n_tot = E - w_s
    q4_sub = np.fromfile(f"{pref}.q4", dtype=np.uint16).reshape(n_tot, H, W)[S - w_s : E - w_s].copy()
    best_sub = np.fromfile(f"{pref}.best", dtype=np.uint8).reshape(n_tot, H, W)[S - w_s : E - w_s].copy()

    for p in (p_u8, p_tcm, Path(f"{pref}.q4"), Path(f"{pref}.best")):
        p.unlink(missing_ok=True)

    q4_p = WORK / "v2_cur_q4.npy"
    best_p = WORK / "v2_cur_best.npy"
    q4_all = np.load(q4_p) if q4_p.exists() else np.zeros((600, H, W), dtype=np.uint16)
    best_all = np.load(best_p) if best_p.exists() else np.zeros((600, H, W), dtype=np.uint8)
    q4_all[S:E] = q4_sub
    best_all[S:E] = best_sub
    atomic_save_npy(q4_p, q4_all)
    atomic_save_npy(best_p, best_all)

    # Track approx sum across chunked 0..200, 200..400, 400..600 calls
    meta_p = WORK / "v2_surp_sizes.json"
    meta = json.loads(meta_p.read_text()) if meta_p.exists() else {}
    meta[f"{S}:{E}"] = chunk_bytes
    meta_p.write_text(json.dumps(meta))
    tot_msg = ""
    if {"0:200", "200:400", "400:600"}.issubset(meta.keys()):
        ssum = meta["0:200"] + meta["200:400"] + meta["400:600"]
        tot_msg = f" | 3-chunk approx sum = {ssum:,} B"
    print(f"[SURP DONE] [{S}:{E}] (warmup [{w_s}:{E}]) in {time.time()-t0:.1f}s | chunk_tcm={chunk_bytes:,} B{tot_msg}", flush=True)


def run_causal_round(
    name: str,
    rnd_kind: str,
    th: int,
    require_nonincreasing: bool,
    cur_tok,
    cur_pred,
    cur_marg,
    tok_all,
    gt,
    cur_q4,
    cur_best,
    dirty,
    tried: set,
    S: int,
    E: int,
    renderer,
    segnet,
    nms_r: int = 9,
    win_r: int = 4,
    unflip_r: int = 20,
    m_min: float | None = 0.0,
):
    N = E - S
    kept_rnd = unf_rnd = sp_rnd = rev_rnd = prop_rnd = 0
    for parity in (0, 1):
        fis = [loc_i for loc_i in range(N) if (loc_i % 2) == parity]
        if not fis:
            continue
        tok_prev = cur_tok.copy()
        pred_prev = cur_pred.copy()
        marg_prev = cur_marg.copy()
        sel_map: dict[int, list] = {}
        tok_try_list = []
        act_locs = []
        for loc_i in fis:
            g_i = S + loc_i
            t = cur_tok[loc_i]
            bc = cur_best[loc_i]
            q4i = cur_q4[loc_i]
            u = np.pad(t, ((1, 1), (1, 1)), mode="edge")
            N_, S_, W_, E_ = u[:-2, 1:-1], u[2:, 1:-1], u[1:-1, :-2], u[1:-1, 2:]
            n_ag = (N_ == bc).astype(np.int8) + (S_ == bc) + (W_ == bc) + (E_ == bc)
            e_ok = E_ == bc
            s_ok = S_ == bc
            if loc_i + 1 < N:
                n_ok = cur_tok[loc_i + 1] == bc
            elif g_i < 599:
                n_ok = tok_all[g_i + 1] == bc
            else:
                n_ok = np.zeros((H, W), dtype=bool)
            e_hurt = E_ == t
            s_hurt = S_ == t
            fut_ok = e_ok.astype(np.int8) + s_ok + n_ok
            no_es_hurt = (~e_hurt) & (~s_hurt)

            if rnd_kind == "2A_R1":
                cond = ((e_hurt.astype(np.int8) + s_hurt) <= 1) & ((n_ag >= 2) | n_ok)
            elif rnd_kind == "2A_R2":
                cond = no_es_hurt | (fut_ok >= 2) | (n_ag >= 3)
            elif rnd_kind == "2A_R3":
                cond = no_es_hurt | (e_ok & s_ok) | (n_ag >= 3)
            elif rnd_kind == "2B_R1":
                cond = no_es_hurt | (fut_ok >= 2) | (n_ag >= 3)
            elif rnd_kind == "2B_R2":
                cond = no_es_hurt & ((fut_ok >= 2) | (n_ag >= 3))
            else:
                raise ValueError(rnd_kind)

            cand = (q4i >= th) & (bc < 5) & (t != bc) & cond & (~dirty[loc_i])
            if m_min is not None:
                cand &= cur_marg[loc_i] > m_min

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
                if blocked[y, x] or (loc_i, y, x, tc) in tried:
                    continue
                sel.append((y, x, tc))
                t_mod[y, x] = tc
                blocked[max(0, y - nms_r) : min(H, y + nms_r + 1), max(0, x - nms_r) : min(W, x + nms_r + 1)] = True
            if sel:
                sel_map[loc_i] = sel
                act_locs.append(loc_i)
                tok_try_list.append(t_mod)
                prop_rnd += len(sel)

        if not act_locs:
            continue
        pr_try, _ = seg_eval(renderer, segnet, np.stack(tok_try_list, axis=0), [S + l for l in act_locs])
        kept_by_f = {}
        max_dw = {}
        for pos, loc_i in enumerate(act_locs):
            eb = cur_pred[loc_i] != gt[loc_i]
            ea = pr_try[pos] != gt[loc_i]
            f_edits = []
            allow_dw = 0
            max_de = 0 if require_nonincreasing else 1
            for y, x, tc in sel_map[loc_i]:
                y0, y1 = max(0, y - win_r), min(H, y + win_r + 1)
                x0, x1 = max(0, x - win_r), min(W, x + win_r + 1)
                de = int(ea[y0:y1, x0:x1].sum()) - int(eb[y0:y1, x0:x1].sum())
                if de <= max_de:
                    orig_v = int(cur_tok[loc_i, y, x])
                    cur_tok[loc_i, y, x] = tc
                    f_edits.append((((y, x),), [orig_v]))
                    kept_rnd += 1
                    if de == 1:
                        allow_dw += 1
                else:
                    tried.add((loc_i, y, x, tc))
            if f_edits:
                kept_by_f[loc_i] = f_edits
                max_dw[loc_i] = allow_dw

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
            global_offset=S,
            radius=unflip_r,
            require_nonincreasing=require_nonincreasing,
            max_allowed_dw_map=None if require_nonincreasing else max_dw,
        )
        unf_rnd += u
        sp_rnd += sp_sv
        rev_rnd += r
        mark_dirty(dirty, cur_tok, tok_prev)

    return prop_rnd, kept_rnd, unf_rnd, sp_rnd, rev_rnd


def phase_p2a(S: int, E: int):
    t0 = time.time()
    N = E - S
    gt_all = np.load(WORK / "gt_seg.npy")
    tok_all = np.load(WORK / "tok_v2_600.npy")
    pred_all = np.load(WORK / "pred_v2_600.npy")
    marg_all = np.load(WORK / "margin_v2_600.npy")
    cur_q4 = np.load(WORK / "v2_cur_q4.npy")[S:E]
    cur_best = np.load(WORK / "v2_cur_best.npy")[S:E]

    gt = gt_all[S:E]
    tok0 = tok_all[S:E].copy()
    cur_tok = tok0.copy()
    cur_pred = pred_all[S:E].copy()
    cur_marg = marg_all[S:E].astype(np.float32).copy()

    w_before = int((cur_pred != gt).sum())
    renderer, segnet = load_models()
    dirty = np.zeros((N, H, W), dtype=bool)
    tried = set()

    print(f"=== [P2a S1-Causal R1+R2] Chunk [{S}:{E}] ({N}f): wrong_before={w_before} ===", flush=True)
    for name, kind, th in (("2A_R1", "2A_R1", 64), ("2A_R2", "2A_R2", 40)):
        p, k, u, sp, r = run_causal_round(
            name, kind, th, True, cur_tok, cur_pred, cur_marg, tok_all, gt, cur_q4, cur_best, dirty, tried, S, E, renderer, segnet, nms_r=9, win_r=4, unflip_r=20, m_min=0.0
        )
        print(f"  {name} th={th} ({time.time()-t0:5.1f}s): prop={p:4d}, kept={k:4d}, unf={u:3d}, sp={sp}, rev={r}, wrong={int((cur_pred!=gt).sum())}", flush=True)

    tok_all[S:E] = cur_tok
    pred_all[S:E] = cur_pred
    marg_all[S:E] = cur_marg.astype(np.float16)
    atomic_save_npy(WORK / "tok_v2_600.npy", tok_all)
    atomic_save_npy(WORK / "pred_v2_600.npy", pred_all)
    atomic_save_npy(WORK / "margin_v2_600.npy", marg_all)

    w_after = int((cur_pred != gt).sum())
    flips = int((cur_tok != tok0).sum())
    w_600 = int((pred_all != gt_all).sum())
    print(
        f"[P2a DONE] [{S}:{E}] in {time.time()-t0:.1f}s ({(time.time()-t0)/N:.2f}s/f) | "
        f"wrong {w_before} -> {w_after} ({w_after - w_before:+d}) | flips={flips} | 600f wrong={w_600:,}",
        flush=True,
    )


def phase_p2b(S: int, E: int):
    t0 = time.time()
    N = E - S
    gt_all = np.load(WORK / "gt_seg.npy")
    tok_all = np.load(WORK / "tok_v2_600.npy")
    pred_all = np.load(WORK / "pred_v2_600.npy")
    marg_all = np.load(WORK / "margin_v2_600.npy")
    cur_q4 = np.load(WORK / "v2_cur_q4.npy")[S:E]
    cur_best = np.load(WORK / "v2_cur_best.npy")[S:E]

    gt = gt_all[S:E]
    tok0 = tok_all[S:E].copy()
    cur_tok = tok0.copy()
    cur_pred = pred_all[S:E].copy()
    cur_marg = marg_all[S:E].astype(np.float32).copy()

    w_before = int((cur_pred != gt).sum())
    renderer, segnet = load_models()
    dirty = np.zeros((N, H, W), dtype=bool)
    tried_a = set()
    tried_b = set()

    print(f"=== [P2b S1-R3 + S2-R1/R2] Chunk [{S}:{E}] ({N}f): wrong_before={w_before} ===", flush=True)
    for name, kind, th, req_ni, m_min, tr in (
        ("2A_R3", "2A_R3", 24, True, 0.0, tried_a),
        ("2B_R1", "2B_R1", 144, False, None, tried_b),
        ("2B_R2", "2B_R2", 112, False, None, tried_b),
    ):
        p, k, u, sp, r = run_causal_round(
            name, kind, th, req_ni, cur_tok, cur_pred, cur_marg, tok_all, gt, cur_q4, cur_best, dirty, tr, S, E, renderer, segnet, nms_r=9, win_r=4, unflip_r=20, m_min=m_min
        )
        print(f"  {name} th={th} ({time.time()-t0:5.1f}s): prop={p:4d}, kept={k:4d}, unf={u:3d}, sp={sp}, rev={r}, wrong={int((cur_pred!=gt).sum())}", flush=True)

    tok_all[S:E] = cur_tok
    pred_all[S:E] = cur_pred
    marg_all[S:E] = cur_marg.astype(np.float16)
    atomic_save_npy(WORK / "tok_v2_600.npy", tok_all)
    atomic_save_npy(WORK / "pred_v2_600.npy", pred_all)
    atomic_save_npy(WORK / "margin_v2_600.npy", marg_all)

    w_after = int((cur_pred != gt).sum())
    flips = int((cur_tok != tok0).sum())
    w_600 = int((pred_all != gt_all).sum())
    print(
        f"[P2b DONE] [{S}:{E}] in {time.time()-t0:.1f}s ({(time.time()-t0)/N:.2f}s/f) | "
        f"wrong {w_before} -> {w_after} ({w_after - w_before:+d}) | flips={flips} | 600f wrong={w_600:,}",
        flush=True,
    )


def run_notch_2px_prod(cur_tok, cur_pred, cur_marg, cur_q4, cur_best, gt, dirty, S: int, E: int, renderer, segnet, nms_r: int = 9, win_r: int = 4, unflip_r: int = 20):
    N = E - S
    kept = unf = sp = rev = prop = 0
    for parity in (0, 1):
        fis = [loc_i for loc_i in range(N) if (loc_i % 2) == parity]
        if not fis:
            continue
        tok_prev = cur_tok.copy()
        pred_prev = cur_pred.copy()
        marg_prev = cur_marg.copy()
        sel_map = {}
        tok_try_list = []
        act_locs = []
        for loc_i in fis:
            t = cur_tok[loc_i]
            q4i = cur_q4[loc_i]
            bc = cur_best[loc_i]
            hi = (q4i >= 48) & (t != bc) & (~dirty[loc_i])
            cands = []
            mh = hi[:, :-1] & hi[:, 1:] & (t[:, :-1] == t[:, 1:])
            ys, xs = np.where(mh)
            for y, x in zip(ys.tolist(), xs.tolist()):
                sq4 = int(q4i[y, x]) + int(q4i[y, x + 1])
                if sq4 < 128:
                    continue
                cls = int(t[y, x])
                nbrs = [int(t[ny, nx]) for ny, nx in ((y - 1, x), (y + 1, x), (y, x - 1), (y - 1, x + 1), (y + 1, x + 1), (y, x + 2)) if 0 <= ny < H and 0 <= nx < W]
                if not nbrs:
                    continue
                cnts = np.bincount(nbrs, minlength=5)
                B_cls = int(cnts.argmax())
                if B_cls != cls and int(cnts[B_cls]) >= 4:
                    cands.append((sq4, ((y, x), (y, x + 1)), B_cls))
            mv = hi[:-1, :] & hi[1:, :] & (t[:-1, :] == t[1:, :])
            ys, xs = np.where(mv)
            for y, x in zip(ys.tolist(), xs.tolist()):
                sq4 = int(q4i[y, x]) + int(q4i[y + 1, x])
                if sq4 < 128:
                    continue
                cls = int(t[y, x])
                nbrs = [int(t[ny, nx]) for ny, nx in ((y, x - 1), (y, x + 1), (y - 1, x), (y + 1, x - 1), (y + 1, x + 1), (y + 2, x)) if 0 <= ny < H and 0 <= nx < W]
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
                sel_map[loc_i] = sel
                act_locs.append(loc_i)
                tok_try_list.append(t_mod)
                prop += len(sel)
        if not act_locs:
            continue
        pr_try, _ = seg_eval(renderer, segnet, np.stack(tok_try_list, axis=0), [S + l for l in act_locs])
        kept_by_f = {}
        max_dw = {}
        for pos, loc_i in enumerate(act_locs):
            eb = cur_pred[loc_i] != gt[loc_i]
            ea = pr_try[pos] != gt[loc_i]
            f_edits = []
            allow_dw = 0
            for pts, B_cls, sq4 in sel_map[loc_i]:
                y0 = max(0, min(p[0] for p in pts) - win_r)
                y1 = min(H, max(p[0] for p in pts) + win_r + 1)
                x0 = max(0, min(p[1] for p in pts) - win_r)
                x1 = min(W, max(p[1] for p in pts) + win_r + 1)
                de = int(ea[y0:y1, x0:x1].sum()) - int(eb[y0:y1, x0:x1].sum())
                ok = (de <= 0) or (de == 1 and sq4 >= 144) or (de == 2 and sq4 >= 256)
                if ok:
                    orig_vals = [int(cur_tok[loc_i, y, x]) for y, x in pts]
                    for y, x in pts:
                        cur_tok[loc_i, y, x] = B_cls
                    f_edits.append((pts, orig_vals))
                    kept += 1
                    if de > 0:
                        allow_dw += de
            if f_edits:
                kept_by_f[loc_i] = f_edits
                max_dw[loc_i] = allow_dw
        u, sp_sv, r = apply_per_error_unflip_v2(
            cur_tok, cur_pred, cur_marg, tok_prev, pred_prev, marg_prev, gt, renderer, segnet, kept_by_f, global_offset=S, radius=unflip_r, require_nonincreasing=False, max_allowed_dw_map=max_dw
        )
        unf += u
        sp += sp_sv
        rev += r
        mark_dirty(dirty, cur_tok, tok_prev)
    return prop, kept, unf, sp, rev


def run_4b_cyc2_prod(cur_tok, cur_pred, cur_marg, tok_all, gt, S: int, E: int, renderer, segnet, n_rounds: int = 2, nms_r: int = 7, win_r: int = 4, unflip_r: int = 18):
    N = E - S
    tried = set()
    tot_k = tot_u = tot_sp = tot_r = 0
    for _rnd in range(1, n_rounds + 1):
        tok_prev = cur_tok.copy()
        pred_prev = cur_pred.copy()
        marg_prev = cur_marg.copy()
        err_mask = cur_pred != gt
        sel_frames = [[] for _ in range(N)]
        tok_try = cur_tok.copy()
        for loc_i in range(N):
            g_i = S + loc_i
            eys, exs = np.where(err_mask[loc_i])
            if len(eys) == 0:
                continue
            prev_t = cur_tok[loc_i - 1] if loc_i > 0 else (tok_all[g_i - 1] if g_i > 0 else None)
            next_t = cur_tok[loc_i + 1] if (loc_i + 1 < N) else (tok_all[g_i + 1] if g_i < 599 else None)
            best_cand = {}
            for y, x in zip(eys, exs):
                y, x = int(y), int(x)
                A = int(gt[loc_i, y, x])
                em = float(cur_marg[loc_i, y, x])
                for dy, dx in OFFSETS_D2:
                    ny, nx = y + dy, x + dx
                    if not (0 <= ny < H and 0 <= nx < W) or int(cur_tok[loc_i, ny, nx]) == A:
                        continue
                    if (loc_i, ny, nx, A) in tried:
                        continue
                    sp_cnt = sum(
                        1
                        for oy, ox in ((ny - 1, nx), (ny + 1, nx), (ny, nx - 1), (ny, nx + 1))
                        if 0 <= oy < H and 0 <= ox < W and int(cur_tok[loc_i, oy, ox]) == A
                    )
                    mp = int(prev_t[ny, nx] == A) if prev_t is not None else 0
                    mn = int(next_t[ny, nx] == A) if next_t is not None else 0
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
                sel_frames[loc_i].append((pts, A, sp_cnt, mp, mn))
                tok_try[loc_i, ny, nx] = A
                blocked[max(0, ny - nms_r) : min(H, ny + nms_r + 1), max(0, nx - nms_r) : min(W, nx + nms_r + 1)] = True
        act_locs = [loc_i for loc_i in range(N) if sel_frames[loc_i]]
        kept_by_f = {}
        if act_locs:
            pr_try, _ = seg_eval(renderer, segnet, tok_try[act_locs], [S + l for l in act_locs])
            for pos, loc_i in enumerate(act_locs):
                eb = cur_pred[loc_i] != gt[loc_i]
                ea = pr_try[pos] != gt[loc_i]
                f_edits = []
                for pts, A, sp_cnt, mp, mn in sel_frames[loc_i]:
                    ny, nx = pts[0]
                    y0, y1 = max(0, ny - win_r), min(H, ny + win_r + 1)
                    x0, x1 = max(0, nx - win_r), min(W, nx + win_r + 1)
                    de = int(ea[y0:y1, x0:x1].sum()) - int(eb[y0:y1, x0:x1].sum())
                    ok = (de <= -2) or (de == -1 and (sp_cnt >= 2 or (mp and mn)))
                    if ok:
                        ov = int(cur_tok[loc_i, ny, nx])
                        cur_tok[loc_i, ny, nx] = A
                        f_edits.append((pts, [ov]))
                        tot_k += 1
                    else:
                        tried.add((loc_i, ny, nx, A))
                if f_edits:
                    kept_by_f[loc_i] = f_edits
        u, sp_sv, r = apply_per_error_unflip_v2(
            cur_tok, cur_pred, cur_marg, tok_prev, pred_prev, marg_prev, gt, renderer, segnet, kept_by_f, global_offset=S, radius=unflip_r, require_nonincreasing=True
        )
        tot_u += u
        tot_sp += sp_sv
        tot_r += r
    return tot_k, tot_u, tot_sp, tot_r


def phase_p2c(S: int, E: int):
    t0 = time.time()
    N = E - S
    gt_all = np.load(WORK / "gt_seg.npy")
    tok_all = np.load(WORK / "tok_v2_600.npy")
    pred_all = np.load(WORK / "pred_v2_600.npy")
    marg_all = np.load(WORK / "margin_v2_600.npy")
    cur_q4 = np.load(WORK / "v2_cur_q4.npy")[S:E]
    cur_best = np.load(WORK / "v2_cur_best.npy")[S:E]

    gt = gt_all[S:E]
    tok0 = tok_all[S:E].copy()
    cur_tok = tok0.copy()
    cur_pred = pred_all[S:E].copy()
    cur_marg = marg_all[S:E].astype(np.float32).copy()

    w_before = int((cur_pred != gt).sum())
    renderer, segnet = load_models()
    dirty = np.zeros((N, H, W), dtype=bool)
    tried = set()

    print(f"=== [P2c Cycle-2: Notch2 + S1_c2 + 4B_c2] Chunk [{S}:{E}] ({N}f): wrong_before={w_before} ===", flush=True)
    pn, kn, un, spn, rn = run_notch_2px_prod(cur_tok, cur_pred, cur_marg, cur_q4, cur_best, gt, dirty, S, E, renderer, segnet)
    print(f"  G1c_notch2 ({time.time()-t0:5.1f}s): prop={pn:3d}, kept={kn:3d}, unf={un:2d}, sp={spn}, rev={rn}, wrong={int((cur_pred!=gt).sum())}", flush=True)

    p1, k1, u1, sp1, r1 = run_causal_round(
        "G1d_S1_c2", "2A_R2", 48, True, cur_tok, cur_pred, cur_marg, tok_all, gt, cur_q4, cur_best, dirty, tried, S, E, renderer, segnet, nms_r=9, win_r=4, unflip_r=20, m_min=0.0
    )
    print(f"  G1d_S1_c2  ({time.time()-t0:5.1f}s): prop={p1:4d}, kept={k1:4d}, unf={u1:3d}, sp={sp1}, rev={r1}, wrong={int((cur_pred!=gt).sum())}", flush=True)

    ke, ue, spe, re = run_4b_cyc2_prod(cur_tok, cur_pred, cur_marg, tok_all, gt, S, E, renderer, segnet, n_rounds=2, nms_r=7, win_r=4, unflip_r=18)
    print(f"  G1e_4B_c2  ({time.time()-t0:5.1f}s): kept={ke:3d}, unf={ue:2d}, sp={spe}, rev={re}, wrong={int((cur_pred!=gt).sum())}", flush=True)

    tok_all[S:E] = cur_tok
    pred_all[S:E] = cur_pred
    marg_all[S:E] = cur_marg.astype(np.float16)
    atomic_save_npy(WORK / "tok_v2_600.npy", tok_all)
    atomic_save_npy(WORK / "pred_v2_600.npy", pred_all)
    atomic_save_npy(WORK / "margin_v2_600.npy", marg_all)

    w_after = int((cur_pred != gt).sum())
    flips = int((cur_tok != tok0).sum())
    w_600 = int((pred_all != gt_all).sum())
    print(
        f"[P2c DONE] [{S}:{E}] in {time.time()-t0:.1f}s ({(time.time()-t0)/N:.2f}s/f) | "
        f"wrong {w_before} -> {w_after} ({w_after - w_before:+d}) | flips={flips} | 600f wrong={w_600:,}",
        flush=True,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=["init", "p1", "surp", "p2a", "p2b", "p2c"], required=True)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--end", type=int, default=600)
    args = ap.parse_args()
    if args.phase == "init":
        phase_init()
    elif args.phase == "p1":
        phase_p1(args.start, args.end)
    elif args.phase == "surp":
        phase_surp(args.start, args.end)
    elif args.phase == "p2a":
        phase_p2a(args.start, args.end)
    elif args.phase == "p2b":
        phase_p2b(args.start, args.end)
    elif args.phase == "p2c":
        phase_p2c(args.start, args.end)


if __name__ == "__main__":
    main()
