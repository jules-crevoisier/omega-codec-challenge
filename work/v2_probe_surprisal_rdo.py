#!/usr/bin/env python3
from __future__ import annotations

import argparse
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


def run_tcm(arr: np.ndarray, params: list[str], bnn: int, surp_prefix: str | None = None) -> tuple[int, np.ndarray | None, np.ndarray | None]:
    p_in = Path("/tmp/surp_rdo_in.u8")
    p_out = Path("/tmp/surp_rdo_out.tcm")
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bnn", type=int, default=5)
    args = ap.parse_args()

    torch.set_num_threads(2)
    gt = np.load(WORK / "gt_seg.npy")[100:116].copy()
    tok = np.load(WORK / "tok_p3c_600.npy")[100:116].copy()
    pred = np.load(WORK / "pred_p3c_600.npy")[100:116].copy()
    marg = np.load(WORK / "margin_p3c_600.npy")[100:116].astype(np.float32).copy()

    params = (WORK / "ref_pr158/encoder_params.txt").read_text().split()
    surp_pref = "/tmp/surp16"
    b0, q4, best_c = run_tcm(tok, params, bnn=args.bnn, surp_prefix=surp_pref)
    w0 = int((pred != gt).sum())
    print(f"Baseline [100:116] (bnn={args.bnn}): stream={b0} B, wrong={w0} px", flush=True)

    tot_q4_bits = float(q4.sum()) / 16.0
    print(f"Exact bitq4 stats (sum={tot_q4_bits/8.0:.1f} B across 16f, payload stream={b0} B):", flush=True)
    for b_th in (1, 2, 3, 4, 6, 8):
        m = q4 >= (b_th * 16)
        b_bytes = float(q4[m].sum()) / 16.0 / 8.0
        n_diff_best = int((m & (tok != best_c)).sum())
        print(
            f"  >= {b_th} bit(s) (q4>={b_th*16:3d}): {int(m.sum()):7d} px | "
            f"{b_bytes:6.1f} B ({100.0*q4[m].sum()/max(q4.sum(),1):5.1f}% bits) | tok!=best_c: {n_diff_best:6d}",
            flush=True,
        )

    renderer = dz_render.decode((WORK / "renderer157.bin").read_bytes()).eval().to(memory_format=torch.channels_last)
    net = DistortionNet().eval()
    net.load_state_dicts(posenet_sd_path, segnet_sd_path, torch.device("cpu"))
    segnet = net.segnet.eval().to(memory_format=torch.channels_last)

    cur_tok = tok.copy()
    cur_pred = pred.copy()
    cur_marg = marg.copy()
    cur_q4 = q4.copy()
    cur_best = best_c.copy()
    cur_bytes = b0

    t0 = time.time()
    total_kept = 0
    for rnd in range(1, 3):
        for parity in (0, 1):
            fis = [i for i in range(1, 15) if (i % 2) == parity]
            tok_try = cur_tok[fis].copy()
            selected = []
            for pos, i in enumerate(fis):
                t = cur_tok[i]
                bc = cur_best[i]
                q4i = cur_q4[i]
                u = np.pad(t, ((1, 1), (1, 1)), mode="edge")
                n_agree = (
                    (u[:-2, 1:-1] == bc).astype(np.int8)
                    + (u[2:, 1:-1] == bc)
                    + (u[1:-1, :-2] == bc)
                    + (u[1:-1, 2:] == bc)
                )
                supp = (n_agree >= 2) | (cur_tok[i + 1] == bc)
                cand = (q4i >= 48) & (bc < 5) & (t != bc) & supp & (cur_marg[i] > 0.2)
                ys, xs = np.where(cand)
                order = np.argsort(q4i[ys, xs])[::-1]
                blocked = np.zeros((384, 512), dtype=bool)
                sel = []
                for k in order:
                    y, x = int(ys[k]), int(xs[k])
                    if blocked[y, x]:
                        continue
                    tc = int(bc[y, x])
                    sel.append((y, x, tc, int(q4i[y, x])))
                    tok_try[pos, y, x] = tc
                    blocked[max(0, y - 9) : min(384, y + 10), max(0, x - 9) : min(512, x + 10)] = True
                selected.append(sel)

            with torch.inference_mode():
                for st in range(0, len(fis), 4):
                    ed = min(st + 4, len(fis))
                    tb = torch.from_numpy(tok_try[st:ed]).long()
                    logits = segnet(renderer(tb, torch.arange(ed - st)))
                    pr = logits.argmax(1).numpy().astype(np.uint8)
                    for j in range(ed - st):
                        pos = st + j
                        i = fis[pos]
                        eb = cur_pred[i] != gt[i]
                        ea = pr[j] != gt[i]
                        for y, x, tc, _q4v in selected[pos]:
                            y0, y1 = max(0, y - 4), min(384, y + 5)
                            x0, x1 = max(0, x - 4), min(512, x + 5)
                            de = int(ea[y0:y1, x0:x1].sum()) - int(eb[y0:y1, x0:x1].sum())
                            if de <= 0:
                                cur_tok[i, y, x] = tc
                                total_kept += 1

        # Exact whole-frame SegNet sync on frames 1..14
        with torch.inference_mode():
            for st in range(1, 15, 4):
                ed = min(st + 4, 15)
                tb = torch.from_numpy(cur_tok[st:ed]).long()
                logits = segnet(renderer(tb, torch.arange(ed - st)))
                cur_pred[st:ed] = logits.argmax(1).numpy().astype(np.uint8)
                top2 = logits.topk(2, dim=1).values
                cur_marg[st:ed] = (top2[:, 0] - top2[:, 1]).numpy()

        cur_bytes, cur_q4, cur_best = run_tcm(cur_tok, params, bnn=args.bnn, surp_prefix=surp_pref)
        cur_wrong = int((cur_pred != gt).sum())
        db = cur_bytes - b0
        dw = cur_wrong - w0
        ext_b = db * (600.0 / 14.0)
        ext_w = dw * (600.0 / 14.0)
        ext_score = 25.0 * ext_b / 37545489.0 + 100.0 * ext_w / (600 * 384 * 512)
        print(
            f"Round {rnd} ({time.time()-t0:.1f}s): kept={total_kept:4d} | bytes={cur_bytes} ({db:+d} B) | "
            f"wrong={cur_wrong} ({dw:+d} px) | 600f extrap: {ext_b:+.0f} B, {ext_w:+.0f} px -> d_score={ext_score:+.6f}",
            flush=True,
        )

    Path(f"{surp_pref}.q4").unlink(missing_ok=True)
    Path(f"{surp_pref}.best").unlink(missing_ok=True)


if __name__ == "__main__":
    main()
