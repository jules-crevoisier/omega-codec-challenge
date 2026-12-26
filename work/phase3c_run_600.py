#!/usr/bin/env python3
import argparse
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

from modules import DistortionNet, posenet_sd_path, segnet_sd_path
from phase3_nms_bpush_probe16 import passes_gate
from phase3_rdo_probe24 import H, W, load_active_renderer
from phase3_run_600 import atomic_save_npy, seg_forward_margin_cl

OFFSETS_R1 = [(0, 0), (0, -1), (0, 1), (-1, 0), (1, 0)]
OFFSETS_ALL = [(0, 0), (0, -1), (0, 1), (-1, 0), (1, 0), (-1, -1), (-1, 1), (1, -1), (1, 1)]
SCHED_A = ["gate_A", "gate_A", "gate_A", "gate_B", "gate_B"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", type=int, required=True)
    ap.add_argument("--end", type=int, required=True)
    args = ap.parse_args()

    start, end = args.start, args.end
    assert 0 <= start < end <= 600
    N = end - start
    torch.set_num_threads(2)

    gt_seg = np.load(WORK / "gt_seg.npy")
    tok_p = WORK / "tok_p3c_600.npy"
    pred_p = WORK / "pred_p3c_600.npy"
    marg_p = WORK / "margin_p3c_600.npy"

    if not (tok_p.exists() and pred_p.exists() and marg_p.exists()):
        print("Initializing tok_p3c_600 / pred_p3c_600 / margin_p3c_600 from tok_rdo_600 baseline...", flush=True)
        atomic_save_npy(tok_p, np.load(WORK / "tok_rdo_600.npy").astype(np.uint8))
        atomic_save_npy(pred_p, np.load(WORK / "pred_rdo_600.npy").astype(np.uint8))
        atomic_save_npy(marg_p, np.load(WORK / "margin_rdo_600.npy").astype(np.float16))

    tok_all = np.load(tok_p)
    pred_all = np.load(pred_p)
    marg_all = np.load(marg_p)

    renderer = load_active_renderer().to(memory_format=torch.channels_last).eval()
    for p in renderer.parameters():
        p.requires_grad_(False)
    net = DistortionNet().eval()
    net.load_state_dicts(posenet_sd_path, segnet_sd_path, torch.device("cpu"))
    segnet = net.segnet.eval().to(memory_format=torch.channels_last)
    for p in segnet.parameters():
        p.requires_grad_(False)

    tok0 = tok_all[start:end].copy()
    tok = tok0.copy()
    pred = pred_all[start:end].copy()
    margin = marg_all[start:end].astype(np.float32).copy()
    gt = gt_seg[start:end]
    prev_ext = tok_all[start - 1].copy() if start > 0 else tok_all[0].copy()
    next_ext = tok_all[end].copy() if end < 600 else tok_all[599].copy()

    wrong_before = int((pred != gt).sum())
    t0 = time.time()
    print(f"Phase 3C Chunk [{start}:{end}] Start ({N}f): wrong_before={wrong_before}", flush=True)

    # Stage A: Fixed Low-Margin-First Pass 2 (5 rounds)
    win_r = 4
    nms_r_a = 7
    tried = set()
    tok_prev_sync = tok.copy()
    pred_prev_sync = pred.copy()
    marg_prev_sync = margin.copy()

    for r, gate_name in enumerate(SCHED_A, start=1):
        offsets = OFFSETS_R1 if r <= 2 else OFFSETS_ALL
        req_B = r <= 3
        err_mask = pred != gt
        selected = [[] for _ in range(N)]

        for i in range(N):
            eys, exs = np.where(err_mask[i])
            if len(eys) == 0:
                continue
            cands = []
            for y, x in zip(eys, exs):
                y, x = int(y), int(x)
                A = int(gt[i, y, x])
                B = int(pred[i, y, x])
                err_marg = float(margin[i, y, x])
                for dy, dx in offsets:
                    ny, nx = y + dy, x + dx
                    if not (0 <= ny < H and 0 <= nx < W):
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
                    m_prev = int(tok[i - 1, ny, nx]) == A if i > 0 else int(prev_ext[ny, nx]) == A
                    m_next = int(tok[i + 1, ny, nx]) == A if (i + 1 < N) else int(next_ext[ny, nx]) == A
                    d_bonus = 0.4 if (abs(dy) + abs(dx) == 1) else 0.0
                    clean_bonus = 0.2 if not err_mask[i, ny, nx] else 0.0
                    sc = (
                        -2.0 * err_marg
                        + 2.5 * float(m_prev)
                        + 1.5 * float(m_next)
                        + 1.2 * sp_cnt
                        + d_bonus
                        + clean_bonus
                    )
                    cands.append((sc, ny, nx, A, sp_cnt, m_prev, m_next))

            cands.sort(key=lambda z: z[0], reverse=True)
            blocked = np.zeros((H, W), dtype=bool)
            for _sc, ny, nx, A, sp_cnt, m_prev, m_next in cands:
                if blocked[ny, nx]:
                    continue
                selected[i].append((ny, nx, A, sp_cnt, m_prev, m_next))
                blocked[max(0, ny - nms_r_a) : min(H, ny + nms_r_a + 1), max(0, nx - nms_r_a) : min(W, nx + nms_r_a + 1)] = True

        act_frames = np.array([i for i in range(N) if selected[i]], dtype=np.int64)
        n_prop = sum(len(selected[i]) for i in act_frames)
        n_kept = 0

        if len(act_frames) > 0:
            tok_try = tok.copy()
            for i in act_frames:
                for ny, nx, A, *_rest in selected[i]:
                    tok_try[i, ny, nx] = A

            pred_sub, marg_sub = seg_forward_margin_cl(renderer, segnet, tok_try, act_frames, start, batch_size=2)
            for pos, i in enumerate(act_frames):
                ea_map = pred_sub[pos] != gt[i]
                eb_map = err_mask[i]
                for ny, nx, A, sp_cnt, m_prev, m_next in selected[i]:
                    y0, y1 = max(0, ny - win_r), min(H, ny + win_r + 1)
                    x0, x1 = max(0, nx - win_r), min(W, nx + win_r + 1)
                    eb = int(eb_map[y0:y1, x0:x1].sum())
                    ea = int(ea_map[y0:y1, x0:x1].sum())
                    d_err = eb - ea
                    if passes_gate(gate_name, d_err, sp_cnt, m_prev, m_next):
                        tok[i, ny, nx] = A
                        pred[i, y0:y1, x0:x1] = pred_sub[pos, y0:y1, x0:x1]
                        margin[i, y0:y1, x0:x1] = marg_sub[pos, y0:y1, x0:x1]
                        n_kept += 1
                    else:
                        tried.add((i, ny, nx, A))

        sync_msg = ""
        if r == 3 or r == 5:
            changed_idx = np.array([i for i in range(N) if (tok[i] != tok_prev_sync[i]).any()], dtype=np.int64)
            reverted_f = 0
            if len(changed_idx) > 0:
                pred_full, marg_full = seg_forward_margin_cl(renderer, segnet, tok, changed_idx, start, batch_size=2)
                for pos, i in enumerate(changed_idx):
                    wb_f = int((pred_prev_sync[i] != gt[i]).sum())
                    wa_f = int((pred_full[pos] != gt[i]).sum())
                    if wa_f > wb_f:
                        tok[i] = tok_prev_sync[i]
                        pred[i] = pred_prev_sync[i]
                        margin[i] = marg_prev_sync[i]
                        reverted_f += 1
                    else:
                        pred[i] = pred_full[pos]
                        margin[i] = marg_full[pos]
            tok_prev_sync = tok.copy()
            pred_prev_sync = pred.copy()
            marg_prev_sync = margin.copy()
            sync_msg = f", exact_wrong={int((pred != gt).sum())} (synced={len(changed_idx)}, rev={reverted_f})"

        print(
            f"  R{r}/5 [{gate_name}] ({time.time()-t0:.1f}s, act={len(act_frames):2d}f): "
            f"prop={n_prop:4d}, kept={n_kept:4d}, wrong={int((pred != gt).sum())}{sync_msg}, flips_A={int((tok != tok0).sum())}",
            flush=True,
        )

    wrong_after_A = int((pred != gt).sum())
    flips_A = int((tok != tok0).sum())

    # Stage B: 1-Round NMS-Verified Spike Pruning
    tok_A = tok.copy()
    pred_A = pred.copy()
    marg_A = margin.copy()

    u = np.pad(tok, ((0, 0), (1, 1), (1, 1)), mode="edge")
    nU, nD, nL, nR = u[:, :-2, 1:-1], u[:, 2:, 1:-1], u[:, 1:-1, :-2], u[:, 1:-1, 2:]
    diff4 = (tok != nU).astype(np.int8) + (tok != nD) + (tok != nL) + (tok != nR)
    counts = np.stack([(nU == c).astype(np.int8) + (nD == c) + (nL == c) + (nR == c) for c in range(5)], axis=0)
    maj_cls = counts.argmax(axis=0).astype(np.uint8)
    maj_cnt = counts.max(axis=0)
    cand_mask = (diff4 >= 3) & (maj_cnt >= 3) & (pred == gt) & (margin > 0.25)

    nms_r_b = 10
    sel_b = [[] for _ in range(N)]
    for i in range(N):
        ys, xs = np.where(cand_mask[i])
        if len(ys) == 0:
            continue
        order = np.argsort(margin[i, ys, xs])[::-1]
        blocked = np.zeros((H, W), dtype=bool)
        for idx_k in order:
            y, x = int(ys[idx_k]), int(xs[idx_k])
            if blocked[y, x]:
                continue
            sel_b[i].append((y, x, int(maj_cls[i, y, x]), float(margin[i, y, x])))
            blocked[max(0, y - nms_r_b) : min(H, y + nms_r_b + 1), max(0, x - nms_r_b) : min(W, x + nms_r_b + 1)] = True

    act_b = np.array([i for i in range(N) if sel_b[i]], dtype=np.int64)
    kept_counts_b = np.zeros(N, dtype=np.int64)
    if len(act_b) > 0:
        tok_try = tok.copy()
        for i in act_b:
            for y, x, mc, _om in sel_b[i]:
                tok_try[i, y, x] = mc
        pred_sub, _marg_sub = seg_forward_margin_cl(renderer, segnet, tok_try, act_b, start, batch_size=2)
        for pos, i in enumerate(act_b):
            eb = pred[i] != gt[i]
            ea = pred_sub[pos] != gt[i]
            for y, x, mc, orig_marg in sel_b[i]:
                y0, y1 = max(0, y - win_r), min(H, y + win_r + 1)
                x0, x1 = max(0, x - win_r), min(W, x + win_r + 1)
                d_err = int(ea[y0:y1, x0:x1].sum()) - int(eb[y0:y1, x0:x1].sum())
                if d_err <= 0 or (orig_marg > 1.5 and d_err <= 1):
                    tok[i, y, x] = mc
                    kept_counts_b[i] += 1

    sync_b = np.where(kept_counts_b >= 1)[0].astype(np.int64)
    rev_b = 0
    if len(sync_b) > 0:
        pred_sb, marg_sb = seg_forward_margin_cl(renderer, segnet, tok, sync_b, start, batch_size=2)
        for pos, i in enumerate(sync_b):
            wb_f = int((pred_A[i] != gt[i]).sum())
            wa_f = int((pred_sb[pos] != gt[i]).sum())
            if wa_f - wb_f > max(1, int(0.35 * kept_counts_b[i])):
                tok[i] = tok_A[i]
                pred[i] = pred_A[i]
                margin[i] = marg_A[i]
                kept_counts_b[i] = 0
                rev_b += 1
            else:
                pred[i] = pred_sb[pos]
                margin[i] = marg_sb[pos]

    wrong_after_B = int((pred != gt).sum())
    pruned_B = int(kept_counts_b.sum())

    tok_all[start:end] = tok
    pred_all[start:end] = pred
    marg_all[start:end] = margin.astype(np.float16)
    atomic_save_npy(tok_p, tok_all)
    atomic_save_npy(pred_p, pred_all)
    atomic_save_npy(marg_p, marg_all)

    elapsed = time.time() - t0
    full_wrong = int((pred_all != gt_seg).sum())
    full_seg100 = 100.0 * full_wrong / gt_seg.size
    print(
        f"CHUNK [{start}:{end}] DONE in {elapsed:.1f}s: wrong {wrong_before} -> {wrong_after_A} -> {wrong_after_B}, "
        f"flips_A={flips_A}, pruned_B={pruned_B} (rev_f={rev_b}) | FULL 600f wrong={full_wrong:,} px (100*seg={full_seg100:.6f})",
        flush=True,
    )

    if end == 600:
        tok_rdo = np.load(WORK / "tok_rdo_600.npy")
        np.ascontiguousarray(tok_all, dtype=np.uint8).tofile(WORK / "tok_p3c_600.u8")
        seg_err = full_wrong / gt_seg.size
        flips_vs_gt = int((tok_all != gt_seg).sum())
        diff_vs_rdo = int((tok_all != tok_rdo).sum())
        print(
            f"\n=== FINAL PHASE 3C 600f TOTALS ===\n"
            f"  wrong={full_wrong:,} px, seg_err={seg_err:.8f} (100*seg={100*seg_err:.6f})\n"
            f"  flips_vs_gt={flips_vs_gt:,}, diff_vs_tok_rdo={diff_vs_rdo:,}\n"
            f"  exported {WORK / 'tok_p3c_600.u8'} ({(WORK / 'tok_p3c_600.u8').stat().st_size:,} B)",
            flush=True,
        )


if __name__ == "__main__":
    main()
