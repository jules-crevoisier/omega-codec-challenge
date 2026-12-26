#!/usr/bin/env python3
from __future__ import annotations

import argparse
import os
import subprocess
import time
from pathlib import Path
import numpy as np

REPO = Path(__file__).resolve().parent.parent
WORK = REPO / "work"
H, W = 384, 512


def run_with_rusage(cmd: list[str], env: dict | None = None, capture_stdout: bool = False) -> tuple[float, float, bytes]:
    t0 = time.time()
    out_r = out_w = -1
    if capture_stdout:
        out_r, out_w = os.pipe()
    devnull = os.open(os.devnull, os.O_WRONLY)
    pid = os.fork()
    if pid == 0:
        try:
            if capture_stdout:
                os.dup2(out_w, 1)
                os.close(out_r)
                os.close(out_w)
            else:
                os.dup2(devnull, 1)
            os.dup2(devnull, 2)
            os.close(devnull)
            if env is not None:
                os.execvpe(cmd[0], cmd, env)
            else:
                os.execvp(cmd[0], cmd)
        except Exception:
            os._exit(127)
    os.close(devnull)
    chunks = []
    if capture_stdout:
        os.close(out_w)
        while True:
            b = os.read(out_r, 1 << 20)
            if not b:
                break
            chunks.append(b)
        os.close(out_r)
    _, status, rusage = os.wait4(pid, 0)
    dt = time.time() - t0
    rc = os.WEXITSTATUS(status) if os.WIFEXITED(status) else -os.WTERMSIG(status)
    if rc != 0:
        raise RuntimeError(f"Command failed ({rc}): {' '.join(cmd)}")
    return dt, rusage.ru_maxrss / 1024.0, b"".join(chunks)


def verify_roundtrip(tcm_path: Path, raw60: bytes, env: dict, tag: str):
    p_dec = Path("/tmp/g2_dec.u8")
    dt_d, rss_d, _ = run_with_rusage(["./work/tcm_v4_cli", "d", str(tcm_path), str(p_dec)], env=env)
    assert p_dec.read_bytes() == raw60, f"BIT-EXACT 'd' MISMATCH on {tag}!"
    p_dec.unlink(missing_ok=True)
    dt_s, rss_s, raw_s = run_with_rusage(["./work/tcm_v4_cli", "s", str(tcm_path)], env=env, capture_stdout=True)
    assert raw_s == raw60, f"BIT-EXACT 's' MISMATCH on {tag}!"
    return dt_d, rss_d, dt_s, rss_s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=["1", "2a", "2b"], required=True)
    ap.add_argument("--best-bnn", type=int, default=8)
    args = ap.parse_args()

    tok60 = np.load(WORK / "tok_v2_600.npy")[:60].copy()
    p_in = Path("/tmp/g2_60.u8")
    p_out = Path("/tmp/g2_60.tcm")
    p_best = Path("/tmp/g2_60_best.tcm")
    p_best.unlink(missing_ok=True)
    raw60 = np.ascontiguousarray(tok60, dtype=np.uint8).tobytes()
    p_in.write_bytes(raw60)

    base_params = (WORK / "ref_pr158/encoder_params.txt").read_text().split()
    anchor_extra = ["lr2=16", "apmr=8", "apm5=1"]
    bb = f"bnn={args.best_bnn}"

    if args.part == "1":
        configs = [
            ("bnn=8 (anchor)", ["bnn=8", *anchor_extra], None),
            ("bnn=10 (v4a V1024)", ["bnn=10", *anchor_extra], None),
            ("bnn=11 (dual 8+fast)", ["bnn=11", *anchor_extra], None),
            ("bnn=12 (8+NNFIN+13:3)", ["bnn=12", *anchor_extra], None),
            ("bnn=13 (dual v4a+fast)", ["bnn=13", *anchor_extra], None),
        ]
    elif args.part == "2a":
        configs = [
            (f"{bb} anchor", [bb, *anchor_extra], None),
            (f"{bb} hb=22", [bb, *anchor_extra, "hb=22"], None),
            (f"{bb} hbs=4", [bb, *anchor_extra, "hbs=4"], None),
            (f"{bb} off=0", [bb, *anchor_extra, "off=0"], None),
        ]
    else:
        configs = [
            (f"{bb} anchor", [bb, *anchor_extra], None),
            (f"{bb} ann_mode=1 (13:3)", [bb, *anchor_extra], "1"),
            (f"{bb} ann_mode=2 (3:1)", [bb, *anchor_extra], "2"),
            (f"{bb} ann_mode=3 (15:1)", [bb, *anchor_extra], "3"),
        ]

    print(f"=== Probe G2 Part {args.part} on tok_v2_600[:60] ===", flush=True)
    base_sz = None
    best_sz = 1 << 30
    best_tag = ""
    best_env = None

    for tag, extra, ann_mode in configs:
        env = os.environ.copy()
        if ann_mode is not None:
            env["TCM_ANN_MODE"] = ann_mode
        else:
            env.pop("TCM_ANN_MODE", None)
        dt_e, rss_e, _ = run_with_rusage(["./work/tcm_v4_cli", "e", str(p_in), str(p_out), *base_params, *extra], env=env)
        sz = p_out.stat().st_size
        if base_sz is None:
            base_sz = sz
        diff = sz - base_sz
        print(
            f"  {tag:24s} | {sz:5d} B ({diff:+4d} B / 60f -> {diff*10:+5d} B / 600f) | enc={dt_e:5.2f}s ({rss_e:6.1f} MB)",
            flush=True,
        )
        if sz < best_sz:
            best_sz = sz
            best_tag = tag
            best_env = env
            p_out.replace(p_best)
        else:
            p_out.unlink(missing_ok=True)

    if args.part in ("1", "2b") and p_best.exists() and best_env is not None:
        dt_d, rss_d, dt_s, rss_s = verify_roundtrip(p_best, raw60, best_env, best_tag)
        print(
            f"[Verify BIT-EXACT OK] BEST={best_tag}: {best_sz} B | "
            f"dec_d={dt_d:.2f}s ({rss_d:.1f} MB) | dec_s={dt_s:.2f}s ({rss_s:.1f} MB)",
            flush=True,
        )

    for p in (p_in, p_out, p_best):
        p.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
