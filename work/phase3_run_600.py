#!/usr/bin/env python3
import argparse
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
sys.path.insert(0, str(REPO / "work/ref_pr158"))

from modules import DistortionNet, segnet_sd_path, posenet_sd_path
from phase3_rdo_probe24 import H, W, load_active_renderer
from phase3_nms_bpush_probe16 import passes_gate


@torch.inference_mode()
def seg_forward_margin_cl(renderer, segnet, tok_chunk: np.ndarray, local_indices: np.ndarray, global_start: int, batch_size: int = 2):
    M = len(local_indices)
    pred = np.empty((M, H, W), dtype=np.uint8)
    margin = np.empty((M, H, W), dtype=np.float32)
    for s in range(0, M, batch_size):
        e = min(s + batch_size, M)
        sub = local_indices[s:e]
        t_b = torch.from_numpy(tok_chunk[sub]).long()
        i_b = torch.from_numpy(global_start + sub).long()
        rgb = renderer(t_b, i_b).to(memory_format=torch.channels_last)
        logits = segnet(rgb)
        top2 = logits.topk(2, dim=1)
        pred[s:e] = top2.indices[:, 0].numpy().astype(np.uint8)
        margin[s:e] = (top2.values[:, 0] - top2.values[:, 1]).numpy().astype(np.float32)
    return pred, margin


def atomic_save_npy(path: Path, arr: np.ndarray):
    tmp = path.with_name(path.stem + ".tmp.npy")
    np.save(tmp, arr)
    os.replace(tmp, path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", type=int, required=True)
    ap.add_argument("--end", type=int, required=True)
    ap.add_argument("--rounds", type=int, default=5)
    ap.add_argument("--win_r", type=int, default=5)
    ap.add_argument("--nms_r", type=int, default=10)
    args = ap.parse_args()

    start, end = args.start, args.end
    assert 0 <= start < end <= 600
    torch.set_num_threads(2)

    gt_seg = np.load(WORK / "gt_seg.npy")
    pred_gt = np.memmap(WORK / "seg_pred_gt_600.u8", mode="r", dtype=np.uint8, shape=(600, H, W))
    margin_gt = np.memmap(WORK / "seg_margin_gt_600.f16", mode="r", dtype=np.float16, shape=(600, H, W))

    tok_p = WORK / "tok_rdo_600.npy"
    pred_p = WORK / "pred_rdo_600.npy"
    margin_p = WORK / "margin_rdo_600.npy"

    if not (tok_p.exists() and pred_p.exists() and margin_p.exists()):
        print("Initializing resumable tok_rdo_600 / pred_rdo_600 / margin_rdo_600 from baseline...", flush=True)
        atomic_save_npy(tok_p, np.asarray(gt_seg, dtype=np.uint8))
        atomic_save_npy(pred_p, np.asarray(pred_gt, dtype=np.uint8))
        atomic_save_npy(margin_p, np.asarray(margin_gt, dtype=np.float16))

    tok_all = np.load(tok_p)
    pred_all = np.load(pred_p)
    margin_all = np.load(margin_p)

    renderer = load_active_renderer().to(memory_format=torch.channels_last).eval()
    for p in renderer.parameters():
        p.requires_grad_(False)
    net = DistortionNet().eval()
    net.load_state_dicts(posenet_sd_path, segnet_sd_path, torch.device("cpu"))
    segnet = net.segnet.eval().to(memory_format=torch.channels_last)
    for p in segnet.parameters():
        p.requires_grad_(False)

    tok = tok_all[start:end].copy()
    pred = pred_all[start:end].copy()
    margin = margin_all[start:end].astype(np.float32).copy()
    gt = gt_seg[start:end]
    N = end - start
    prev_ext = tok_all[start - 1].copy() if start > 0 else None
    next_ext = tok_all[end].copy() if end < 600 else None

    if start == 0:
        p0, _ = seg_forward_margin_cl(renderer, segnet, tok[:2], np.arange(2, dtype=np.int64), 0, batch_size=2)
        diff = int((p0 != np.asarray(pred_gt[:2])).sum())
        assert diff == 0, f"channels_last parity mismatch: {diff} px"
        print("channels_last parity check OK (diff=0 px)", flush=True)

    wrong_before = int((pred != gt).sum())
    tok_prev_sync = tok.copy()
    pred_prev_sync = pred.copy()
    margin_prev_sync = margin.copy()

    NBR4 = [(0, -1), (0, 1), (-1, 0), (1, 0)]
    NBR8 = [(0, -1), (0, 1), (-1, 0), (1, 0), (-1, -1), (-1, 1), (1, -1), (1, 1)]
    tried = set()
    t0 = time.time()

    print(f"\n=== Phase 3 chunk [{start}:{end}] (N={N}, wrong_start={wrong_before} px, rounds={args.rounds}, win={2*args.win_r+1}x{2*args.win_r+1}, nms_r={args.nms_r}) ===", flush=True)

    for r in range(1, args.rounds + 1):
        offsets = NBR4 if r == 1 else NBR8
        req_B = (r < args.rounds)
        err_mask = (pred != gt)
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
                    m_prev = (int(tok[i - 1, ny, nx]) == A) if i > 0 else (prev_ext is not None and int(prev_ext[ny, nx]) == A)
                    m_next = (int(tok[i + 1, ny, nx]) == A) if (i + 1 < N) else (next_ext is not None and int(next_ext[ny, nx]) == A)
                    d_bonus = 0.4 if (abs(dy) + abs(dx) == 1) else 0.0
                    sc = float(margin[i, ny, nx]) + 2.5 * float(m_prev) + 1.5 * float(m_next) + 1.2 * sp_cnt + d_bonus
                    cands.append((sc, ny, nx, A, sp_cnt, m_prev, m_next))

            cands.sort(key=lambda z: z[0], reverse=True)
            blocked = np.zeros((H, W), dtype=bool)
            for _sc, ny, nx, A, sp_cnt, m_prev, m_next in cands:
                if blocked[ny, nx]:
                    continue
                selected[i].append((ny, nx, A, sp_cnt, m_prev, m_next))
                blocked[max(0, ny - args.nms_r):min(H, ny + args.nms_r + 1), max(0, nx - args.nms_r):min(W, nx + args.nms_r + 1)] = True

        act_frames = np.array([i for i in range(N) if selected[i]], dtype=np.int64)
        n_prop = sum(len(selected[i]) for i in act_frames)
        n_kept = 0

        if len(act_frames) > 0:
            tok_try = tok.copy()
            for i in act_frames:
                for ny, nx, A, *_rest in selected[i]:
                    tok_try[i, ny, nx] = A

            pred_sub, margin_sub = seg_forward_margin_cl(renderer, segnet, tok_try, act_frames, start, batch_size=2)
            for pos, i in enumerate(act_frames):
                ea_map = (pred_sub[pos] != gt[i])
                eb_map = err_mask[i]
                for ny, nx, A, sp_cnt, m_prev, m_next in selected[i]:
                    y0, y1 = max(0, ny - args.win_r), min(H, ny + args.win_r + 1)
                    x0, x1 = max(0, nx - args.win_r), min(W, nx + args.win_r + 1)
                    eb = int(eb_map[y0:y1, x0:x1].sum())
                    ea = int(ea_map[y0:y1, x0:x1].sum())
                    d_err = eb - ea
                    if passes_gate("gate_A", d_err, sp_cnt, m_prev, m_next):
                        tok[i, ny, nx] = A
                        pred[i, y0:y1, x0:x1] = pred_sub[pos, y0:y1, x0:x1]
                        margin[i, y0:y1, x0:x1] = margin_sub[pos, y0:y1, x0:x1]
                        n_kept += 1
                    else:
                        tried.add((i, ny, nx, A))

        w_est = int((pred != gt).sum())
        sync_msg = ""
        if r == 3 or r == args.rounds:
            changed_idx = np.array([i for i in range(N) if (tok[i] != tok_prev_sync[i]).any()], dtype=np.int64)
            reverted_f = 0
            if len(changed_idx) > 0:
                pred_full, margin_full = seg_forward_margin_cl(renderer, segnet, tok, changed_idx, start, batch_size=2)
                for pos, i in enumerate(changed_idx):
                    w_before = int((pred_prev_sync[i] != gt[i]).sum())
                    w_after = int((pred_full[pos] != gt[i]).sum())
                    if w_after > w_before:
                        tok[i] = tok_prev_sync[i]
                        pred[i] = pred_prev_sync[i]
                        margin[i] = margin_prev_sync[i]
                        reverted_f += 1
                    else:
                        pred[i] = pred_full[pos]
                        margin[i] = margin_full[pos]
            tok_prev_sync = tok.copy()
            pred_prev_sync = pred.copy()
            margin_prev_sync = margin.copy()
            w_exact = int((pred != gt).sum())
            sync_msg = f", exact_wrong={w_exact:4d} (synced={len(changed_idx)}, rev_f={reverted_f})"

        flips_cur = int((tok != gt).sum())
        print(
            f"  R{r}/{args.rounds} ({time.time()-t0:.1f}s, act={len(act_frames):2d}f): "
            f"prop={n_prop:4d}, kept={n_kept:4d}, est_wrong={w_est:4d}{sync_msg}, flips={flips_cur:4d}",
            flush=True,
        )

    wrong_after = int((pred != gt).sum())
    chunk_flips = int((tok != gt).sum())
    epf = (wrong_before - wrong_after) / max(1, chunk_flips)

    tok_all[start:end] = tok
    pred_all[start:end] = pred
    margin_all[start:end] = margin.astype(np.float16)
    atomic_save_npy(tok_p, tok_all)
    atomic_save_npy(pred_p, pred_all)
    atomic_save_npy(margin_p, margin_all)

    cum_wrong = int((pred_all != gt_seg).sum())
    cum_seg_err = cum_wrong / gt_seg.size
    cum_flips = int((tok_all != gt_seg).sum())
    print(
        f"CHUNK [{start:3d}:{end:3d}] DONE in {time.time()-t0:.1f}s: "
        f"wrong {wrong_before} -> {wrong_after} ({wrong_after-wrong_before:+d}, {(wrong_after-wrong_before)/max(1,wrong_before)*100:+.1f}%), "
        f"flips={chunk_flips}, err/flip={epf:.3f} | "
        f"CUMULATIVE 600f wrong={cum_wrong:,} px (100*seg={100*cum_seg_err:.6f}), total_flips={cum_flips:,}",
        flush=True,
    )


if __name__ == "__main__":
    main()
