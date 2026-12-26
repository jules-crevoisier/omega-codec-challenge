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

from modules import DistortionNet, segnet_sd_path, posenet_sd_path
from phase3_rdo_probe24 import H, W, load_active_renderer, eval_24f, proj_delta
from phase3_bpush_probe16 import seg_forward_margin


@torch.inference_mode()
def seg_forward_margin_subset(renderer, segnet, tok: np.ndarray, indices: list, batch_size: int = 8):
    M = len(indices)
    pred = np.empty((M, H, W), dtype=np.uint8)
    margin = np.empty((M, H, W), dtype=np.float32)
    idx_arr = np.asarray(indices, dtype=np.int64)
    for s in range(0, M, batch_size):
        e = min(s + batch_size, M)
        sub = idx_arr[s:e]
        t_b = torch.from_numpy(tok[sub]).long()
        i_b = torch.from_numpy(sub).long()
        rgb = renderer(t_b, i_b)
        logits = segnet(rgb)
        top2 = logits.topk(2, dim=1)
        pred[s:e] = top2.indices[:, 0].numpy().astype(np.uint8)
        margin[s:e] = (top2.values[:, 0] - top2.values[:, 1]).numpy().astype(np.float32)
    return pred, margin


def passes_gate(gate_name: str, d_err: int, sp_cnt: int, m_prev: bool, m_next: bool) -> bool:
    if d_err >= 2:
        return True
    if d_err != 1:
        return False
    if gate_name == "gate_B":
        return sp_cnt >= 1
    if gate_name == "gate_A":
        return (sp_cnt >= 2) or m_prev or m_next
    if gate_name == "gate_C":
        return (sp_cnt >= 3) or (sp_cnt >= 2 and (m_prev or m_next)) or (sp_cnt >= 1 and m_prev and m_next)
    raise ValueError(f"Unknown gate: {gate_name}")


def tcm16_size(tok16: np.ndarray, params_tcm: list, tag: str) -> int:
    import subprocess
    p_u8 = WORK / f"_nms_{tag}.u8"
    p_tcm = WORK / f"_nms_{tag}.tcm"
    try:
        np.ascontiguousarray(tok16, dtype=np.uint8).tofile(p_u8)
        subprocess.check_call([str(WORK / "tcm_cli"), "e", str(p_u8), str(p_tcm), *params_tcm], stderr=subprocess.DEVNULL)
        return p_tcm.stat().st_size
    finally:
        p_u8.unlink(missing_ok=True)
        p_tcm.unlink(missing_ok=True)


def run_nms_bpush(
    renderer, segnet, gt16: np.ndarray, init_pred: np.ndarray, init_margin: np.ndarray,
    gate_name: str, win_r: int = 5, nms_r: int = 10, n_rounds: int = 4, sync_every: int = 2,
    eval_at: set | None = None, params_tcm: list | None = None, w0: int = 0, err0: float = 0.0, b0: int = 0,
):
    NBR4 = [(0, -1), (0, 1), (-1, 0), (1, 0)]
    NBR8 = [(0, -1), (0, 1), (-1, 0), (1, 0), (-1, -1), (-1, 1), (1, -1), (1, 1)]
    N = len(gt16)
    tok = gt16.copy()
    pred = init_pred.copy()
    margin = init_margin.copy()
    tok_prev_sync = tok.copy()
    pred_prev_sync = pred.copy()
    margin_prev_sync = margin.copy()
    tried = set()
    t0 = time.time()

    for r in range(1, n_rounds + 1):
        offsets = NBR4 if (r == 1 if n_rounds <= 4 else r <= 2) else NBR8
        req_B = (r < n_rounds)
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
                    m_prev = (i > 0 and int(tok[i - 1, ny, nx]) == A)
                    m_next = (i + 1 < N and int(tok[i + 1, ny, nx]) == A)
                    d_bonus = 0.4 if (abs(dy) + abs(dx) == 1) else 0.0
                    sc = float(margin[i, ny, nx]) + 2.5 * float(m_prev) + 1.5 * float(m_next) + 1.2 * sp_cnt + d_bonus
                    cands.append((sc, ny, nx, A, sp_cnt, m_prev, m_next))

            cands.sort(key=lambda z: z[0], reverse=True)
            blocked = np.zeros((H, W), dtype=bool)
            for _sc, ny, nx, A, sp_cnt, m_prev, m_next in cands:
                if blocked[ny, nx]:
                    continue
                selected[i].append((ny, nx, A, sp_cnt, m_prev, m_next))
                blocked[max(0, ny - nms_r):min(H, ny + nms_r + 1), max(0, nx - nms_r):min(W, nx + nms_r + 1)] = True

        act_frames = [i for i in range(N) if selected[i]]
        n_prop = sum(len(selected[i]) for i in act_frames)
        n_kept = 0
        if act_frames:
            tok_try = tok.copy()
            for i in act_frames:
                for ny, nx, A, *_rest in selected[i]:
                    tok_try[i, ny, nx] = A

            pred_sub, margin_sub = seg_forward_margin_subset(renderer, segnet, tok_try, act_frames, batch_size=8)
            for pos, i in enumerate(act_frames):
                ea_map = (pred_sub[pos] != gt16[i])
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
        flips_cur = int((tok != gt16).sum())
        sync_msg = ""
        synced_now = False
        if sync_every > 0 and (r % sync_every == 0 or r == n_rounds):
            pred_full, margin_full = seg_forward_margin(renderer, segnet, tok, batch_size=8)
            reverted_f = 0
            for i in range(N):
                w_before = int((pred_prev_sync[i] != gt16[i]).sum())
                w_after = int((pred_full[i] != gt16[i]).sum())
                if w_after > w_before:
                    tok[i] = tok_prev_sync[i]
                    pred[i] = pred_prev_sync[i]
                    margin[i] = margin_prev_sync[i]
                    reverted_f += 1
                else:
                    pred[i] = pred_full[i]
                    margin[i] = margin_full[i]
            tok_prev_sync = tok.copy()
            pred_prev_sync = pred.copy()
            margin_prev_sync = margin.copy()
            w_exact = int((pred != gt16).sum())
            flips_cur = int((tok != gt16).sum())
            sync_msg = f", exact_wrong={w_exact:4d} (rev_f={reverted_f})"
            synced_now = True

        print(
            f"  [{gate_name}] R{r}/{n_rounds} ({time.time()-t0:.1f}s, act={len(act_frames):2d}f): "
            f"prop={n_prop:4d}, kept={n_kept:4d}, est_wrong={w_est:4d}{sync_msg}, total_flips={flips_cur:4d}",
            flush=True,
        )

        if eval_at and r in eval_at and params_tcm is not None:
            if synced_now:
                wr = int((pred != gt16).sum())
                errr = wr / gt16.size
                br = tcm16_size(tok, params_tcm, f"{gate_name}_r{r}")
            else:
                wr, errr, br, _, _, _ = eval_24f(renderer, segnet, tok, gt16, params_tcm, f"{gate_name}_r{r}", get_bits=False)
            fl = int((tok != gt16).sum())
            epf = (w0 - wr) / max(1, fl)
            bpf = 8.0 * (br - b0) / max(1, fl)
            dsc = proj_delta(errr, err0, br, b0)
            print(
                f"  >>> EVAL [{gate_name} R{r}]: wrong={wr:4d} ({wr-w0:+d}, {(wr-w0)/w0*100:+.1f}%), "
                f"flips={fl:4d}, err/flip={epf:.3f}, tcm16={br:,} B ({br-b0:+d} B, {bpf:+.2f} bits/flip) | "
                f"proj_600f_delta={dsc:+.6f}",
                flush=True,
            )

    return tok, pred


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gates", default="gate_A")
    ap.add_argument("--win_r", type=int, default=5)
    ap.add_argument("--nms_r", type=int, default=10)
    ap.add_argument("--rounds", type=int, default=4)
    ap.add_argument("--sync_every", type=int, default=2)
    ap.add_argument("--eval_at", default="2,4")
    args = ap.parse_args()
    gates = [g.strip() for g in args.gates.split(",") if g.strip()]
    eval_at = {int(x) for x in args.eval_at.split(",") if x.strip()}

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

    cache_p = WORK / "_nms_bp_stage0_16.npz"
    if cache_p.exists():
        z = np.load(cache_p)
        w0, err0, b0 = int(z["w0"]), float(z["err0"]), int(z["b0"])
        pred0, margin0 = z["pred0"], z["margin0"]
    else:
        w0, err0, b0, _p0, _pfw0, _ = eval_24f(renderer, segnet, gt16, gt16, params_tcm, "nms_b0", get_bits=False)
        pred0, margin0 = seg_forward_margin(renderer, segnet, gt16, batch_size=8)
        np.savez(cache_p, w0=w0, err0=err0, b0=b0, pred0=pred0, margin0=margin0)

    print(f"Stage 0 Baseline (gt_seg[100:116]): wrong={w0} px, seg_err={err0:.8f}, tcm16={b0:,} B", flush=True)

    for g in gates:
        print(f"\n=== Running NMS Boundary-Push ({g}, win={2*args.win_r+1}x{2*args.win_r+1}, nms_r={args.nms_r}, rounds={args.rounds}, sync={args.sync_every}) ===", flush=True)
        tok_g, _pred_g = run_nms_bpush(
            renderer, segnet, gt16, pred0, margin0, g,
            win_r=args.win_r, nms_r=args.nms_r, n_rounds=args.rounds, sync_every=args.sync_every,
            eval_at=eval_at, params_tcm=params_tcm, w0=w0, err0=err0, b0=b0,
        )
        if args.rounds not in eval_at:
            wg, errg, bg, _, _, _ = eval_24f(renderer, segnet, tok_g, gt16, params_tcm, f"nms_{g}", get_bits=False)
            flips = int((tok_g != gt16).sum())
            epf = (w0 - wg) / max(1, flips)
            bpf = 8.0 * (bg - b0) / max(1, flips)
            dsc = proj_delta(errg, err0, bg, b0)
            print(
                f"FINAL [{g}]: wrong={wg:4d} ({wg-w0:+d}, {(wg-w0)/w0*100:+.1f}%), flips={flips:4d}, "
                f"err/flip={epf:.3f}, tcm16={bg:,} B ({bg-b0:+d} B, {bpf:+.2f} bits/flip) | "
                f"proj_600f_delta={dsc:+.6f}",
                flush=True,
            )


if __name__ == "__main__":
    main()
