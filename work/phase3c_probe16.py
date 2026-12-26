#!/usr/bin/env python3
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

from modules import DistortionNet, posenet_sd_path, segnet_sd_path
from phase3_nms_bpush_probe16 import passes_gate
from phase3_rdo_probe24 import H, W, load_active_renderer
from phase3_run_600 import seg_forward_margin_cl


def tcm_v2_16_bytes(tok16: np.ndarray, params: list[str], tag: str) -> int:
    p_u8 = WORK / f"_p3c_{tag}.u8"
    p_tcm = WORK / f"_p3c_{tag}.tcm"
    env = {**os.environ, "TCM_BITS": "0"}
    try:
        np.ascontiguousarray(tok16, dtype=np.uint8).tofile(p_u8)
        subprocess.check_call(
            [str(WORK / "tcm_v2_cli"), "e", str(p_u8), str(p_tcm), *params],
            env=env,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        return p_tcm.stat().st_size
    finally:
        p_u8.unlink(missing_ok=True)
        p_tcm.unlink(missing_ok=True)


def run_pass2_fixed(
    renderer,
    segnet,
    tok0: np.ndarray,
    pred0: np.ndarray,
    margin0: np.ndarray,
    gt16: np.ndarray,
    prev_ext: np.ndarray,
    next_ext: np.ndarray,
    gate_schedule: list[str],
    global_start: int = 100,
    win_r: int = 4,
    nms_r: int = 6,
):
    N = len(gt16)
    n_rounds = len(gate_schedule)
    assert n_rounds == 6

    tok = tok0.copy()
    pred = pred0.copy()
    margin = margin0.astype(np.float32).copy()
    tok_prev_sync = tok.copy()
    pred_prev_sync = pred.copy()
    margin_prev_sync = margin.copy()

    OFFSETS_R1 = [(0, 0), (0, -1), (0, 1), (-1, 0), (1, 0)]
    OFFSETS_ALL = [(0, 0), (0, -1), (0, 1), (-1, 0), (1, 0), (-1, -1), (-1, 1), (1, -1), (1, 1)]
    tried = set()
    wrong_before = int((pred != gt16).sum())
    t0 = time.time()

    for r in range(1, n_rounds + 1):
        gate_name = gate_schedule[r - 1]
        offsets = OFFSETS_R1 if r <= 2 else OFFSETS_ALL
        req_B = r <= 4
        err_mask = (pred != gt16)
        selected = [[] for _ in range(N)]

        for i in range(N):
            eys, exs = np.where(err_mask[i])
            if len(eys) == 0:
                continue
            cands = []
            for y, x in zip(eys, exs):
                y, x = int(y), int(x)
                A = int(gt16[i, y, x])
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
                blocked[max(0, ny - nms_r) : min(H, ny + nms_r + 1), max(0, nx - nms_r) : min(W, nx + nms_r + 1)] = True

        act_frames = np.array([i for i in range(N) if selected[i]], dtype=np.int64)
        n_prop = sum(len(selected[i]) for i in act_frames)
        n_kept = 0

        if len(act_frames) > 0:
            tok_try = tok.copy()
            for i in act_frames:
                for ny, nx, A, *_rest in selected[i]:
                    tok_try[i, ny, nx] = A

            pred_sub, margin_sub = seg_forward_margin_cl(
                renderer, segnet, tok_try, act_frames, global_start, batch_size=2
            )
            for pos, i in enumerate(act_frames):
                ea_map = pred_sub[pos] != gt16[i]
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
                        margin[i, y0:y1, x0:x1] = margin_sub[pos, y0:y1, x0:x1]
                        n_kept += 1
                    else:
                        tried.add((i, ny, nx, A))

        w_est = int((pred != gt16).sum())
        sync_msg = ""
        if r == 3 or r == n_rounds:
            changed_idx = np.array([i for i in range(N) if (tok[i] != tok_prev_sync[i]).any()], dtype=np.int64)
            reverted_f = 0
            if len(changed_idx) > 0:
                pred_full, margin_full = seg_forward_margin_cl(
                    renderer, segnet, tok, changed_idx, global_start, batch_size=2
                )
                for pos, i in enumerate(changed_idx):
                    w_before = int((pred_prev_sync[i] != gt16[i]).sum())
                    w_after = int((pred_full[pos] != gt16[i]).sum())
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
            w_exact = int((pred != gt16).sum())
            sync_msg = f", exact_wrong={w_exact:4d} (synced={len(changed_idx)}, rev_f={reverted_f})"

        extra_fl = int((tok != tok0).sum())
        print(
            f"  R{r}/{n_rounds} [{gate_name}] ({time.time()-t0:.1f}s, act={len(act_frames):2d}f): "
            f"prop={n_prop:4d}, kept={n_kept:4d}, est_wrong={w_est:4d}{sync_msg}, extra_flips={extra_fl:4d}",
            flush=True,
        )

    wrong_after = int((pred != gt16).sum())
    extra_flips = int((tok != tok0).sum())
    total_flips_gt = int((tok != gt16).sum())
    return tok, pred, margin, wrong_before, wrong_after, extra_flips, total_flips_gt, time.time() - t0


def spike_prune(tok: np.ndarray, margin: np.ndarray, marg_thr: float) -> tuple[np.ndarray, int]:
    u = np.pad(tok, ((0, 0), (1, 1), (1, 1)), mode="edge")
    nU, nD, nL, nR = u[:, :-2, 1:-1], u[:, 2:, 1:-1], u[:, 1:-1, :-2], u[:, 1:-1, 2:]
    diff4 = (tok != nU).astype(np.int8) + (tok != nD) + (tok != nL) + (tok != nR)
    counts = np.stack([(nU == c).astype(np.int8) + (nD == c) + (nL == c) + (nR == c) for c in range(5)], axis=0)
    maj_cls = counts.argmax(axis=0).astype(np.uint8)
    maj_cnt = counts.max(axis=0)
    mask = (diff4 >= 3) & (maj_cnt >= 3) & (margin > marg_thr)
    out = tok.copy()
    out[mask] = maj_cls[mask]
    return out, int(mask.sum())


def main():
    torch.set_num_threads(2)
    s, e = 100, 116
    gt_seg = np.load(WORK / "gt_seg.npy")
    tok_all = np.load(WORK / "tok_rdo_600.npy")
    pred_all = np.load(WORK / "pred_rdo_600.npy")
    margin_all = np.load(WORK / "margin_rdo_600.npy")

    gt16 = gt_seg[s:e]
    tok0 = tok_all[s:e].copy()
    pred0 = pred_all[s:e].copy()
    margin0 = margin_all[s:e].copy()
    prev_ext = tok_all[s - 1].copy()
    next_ext = tok_all[e].copy()

    params = (WORK / "ref_pr158/encoder_params.txt").read_text().split() + ["bnn=1"]

    renderer = load_active_renderer().to(memory_format=torch.channels_last).eval()
    for p in renderer.parameters():
        p.requires_grad_(False)
    net = DistortionNet().eval()
    net.load_state_dicts(posenet_sd_path, segnet_sd_path, torch.device("cpu"))
    segnet = net.segnet.eval().to(memory_format=torch.channels_last)
    for p in segnet.parameters():
        p.requires_grad_(False)

    base_wrong = int((pred0 != gt16).sum())
    base_bytes = tcm_v2_16_bytes(tok0, params, "base")
    print(f"Baseline tok_rdo_600[100:116]: wrong={base_wrong} px, tcm16_bytes={base_bytes:,} B, flips_vs_gt={int((tok0 != gt16).sum())}", flush=True)

    sched = ["gate_A", "gate_A", "gate_A", "gate_A", "gate_B", "gate_B"]
    print("\n=== Phase 3C Probe16 [pass2_fixed_margin] (win_r=4, nms_r=6, 6 rounds) ===", flush=True)
    tok_p2, pred_p2, marg_p2, _wb, w_p2, ef_p2, _tf_p2, elapsed = run_pass2_fixed(
        renderer, segnet, tok0, pred0, margin0, gt16, prev_ext, next_ext, sched, global_start=s, win_r=4, nms_r=6
    )
    b_p2 = tcm_v2_16_bytes(tok_p2, params, "pass2")

    rows = [
        ("baseline", base_wrong, 0, base_bytes, 0, 0, 0.0),
    ]

    def add_row(name: str, w: int, nb: int, ef: int):
        d_err = w - base_wrong
        d_bytes = nb - base_bytes
        proj_600f_dscore = 100.0 * (d_err / (16 * H * W)) + 25.0 * (d_bytes * (600.0 / 16.0)) / 37545489.0
        rows.append((name, w, d_err, nb, d_bytes, ef, proj_600f_dscore))

    add_row("pass2_fixed_margin", w_p2, b_p2, ef_p2)

    all16 = np.arange(16, dtype=np.int64)
    for thr in (1.5, 2.0):
        tok_sp, n_pruned = spike_prune(tok_p2, marg_p2, thr)
        pred_sp, _ = seg_forward_margin_cl(renderer, segnet, tok_sp, all16, s, batch_size=2)
        w_sp = int((pred_sp != gt16).sum())
        ef_sp = int((tok_sp != tok0).sum())
        b_sp = tcm_v2_16_bytes(tok_sp, params, f"sp_{thr:.1f}")
        print(f"Stage B spike_prune(m>{thr}): pruned {n_pruned} px -> wrong={w_sp}, bytes={b_sp}", flush=True)
        add_row(f"pass2 + spike_prune(m>{thr})", w_sp, b_sp, ef_sp)

    print(f"\n=== Phase 3C Probe16 Comparison Table ({elapsed:.1f}s pass2) ===", flush=True)
    print(f"{'config':28s} | {'wrong':>5s} | {'d_err':>5s} | {'tcm16_B':>7s} | {'d_bytes':>7s} | {'extra_fl':>8s} | {'proj_600f_dscore':>16s}", flush=True)
    print("-" * 92, flush=True)
    for name, w, de, nb, db, ef, ds in rows:
        print(f"{name:28s} | {w:5d} | {de:+5d} | {nb:7,d} | {db:+7d} | {ef:8d} | {ds:+16.6f}", flush=True)


if __name__ == "__main__":
    main()
