#!/usr/bin/env python3
from __future__ import annotations

import argparse
import os
import subprocess
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
WORK = REPO / "work"
H, W = 384, 512
MAP_BYTES = H * W


def run_child_timed(cmd: list[str]) -> tuple[float, float, bytes]:
    t0 = time.time()
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    out, _ = proc.communicate()
    dt = time.time() - t0
    if proc.returncode != 0:
        raise RuntimeError(f"Command failed ({proc.returncode}): {' '.join(cmd)}")
    # wait4 via subprocess already reaped, so fallback ru_maxrss /proc or Popen _wait; use pre-reap os.wait4 instead
    return dt, 0.0, out


def run_with_rusage(cmd: list[str], capture_stdout: bool = False) -> tuple[float, float, bytes]:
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
    if os.WIFEXITED(status):
        rc = os.WEXITSTATUS(status)
    else:
        rc = -os.WTERMSIG(status)
    if rc != 0:
        raise RuntimeError(f"Command failed ({rc}): {' '.join(cmd)}")
    rss_mb = rusage.ru_maxrss / 1024.0
    return dt, rss_mb, b"".join(chunks)


def run_enc(in_p: Path, out_p: Path, params: list[str], extra: list[str]) -> tuple[int, float, float]:
    dt, rss_mb, _ = run_with_rusage(["./work/tcm_v3_cli", "e", str(in_p), str(out_p), *params, *extra], capture_stdout=False)
    return out_p.stat().st_size, dt, rss_mb


def sweep_16f(part: int):
    p_in = Path("/tmp/tcm_sw2_16.u8")
    p_out = Path("/tmp/tcm_sw2_16.tcm")
    u8_path = WORK / "tok_p3c_600.u8"
    with u8_path.open("rb") as f:
        f.seek(100 * MAP_BYTES)
        p_in.write_bytes(f.read(16 * MAP_BYTES))

    base_params = (WORK / "ref_pr158/encoder_params.txt").read_text().split()
    anchor = ["bnn=8", "lr2=20", "apmr=8"]

    part1 = [
        ("lr2=16", ["lr2=16"]),
        ("lr2=18", ["lr2=18"]),
        ("apmr=9", ["apmr=9"]),
        ("mcv=5", ["mcv=5"]),
        ("f5=4", ["f5=4"]),
        ("f5=5", ["f5=5"]),
        ("apm5=1", ["apm5=1"]),
        ("apm7=1", ["apm7=1"]),
        ("apm7=2", ["apm7=2"]),
        ("m26=1", ["m26=1"]),
        ("m27=1", ["m27=1"]),
        ("m28=1", ["m28=1"]),
        ("m30=1", ["m30=1"]),
        ("pinit=1", ["pinit=1"]),
    ]
    part2 = [
        ("pinit=2", ["pinit=2"]),
        ("mcr=1", ["mcr=1"]),
        ("mcx=1", ["mcx=1"]),
        ("m7=1", ["m7=1"]),
        ("m9=1", ["m9=1"]),
        ("m12=1", ["m12=1"]),
        ("m13=1", ["m13=1"]),
        ("m16=1", ["m16=1"]),
        ("m21=1", ["m21=1"]),
        ("m22=1", ["m22=1"]),
        ("m24=1", ["m24=1"]),
        ("w0=50", ["w0=50"]),
        ("mlrd=8", ["mlrd=8"]),
        ("limit=511", ["limit=511"]),
    ]
    configs = part1 if part == 1 else part2
    base_sz = 3215

    print(f"=== Probe F2 Part {part} on tok_p3c[100:116] (anchor bnn=8 lr2=20 apmr=8 = {base_sz} B) ===", flush=True)
    for tag, ex in configs:
        sz, dt, rss = run_enc(p_in, p_out, base_params, [*anchor, *ex])
        p_out.unlink(missing_ok=True)
        diff = sz - base_sz
        ext = diff * (600.0 / 16.0)
        print(f"  {tag:10s} | {sz:5d} B ({diff:+4d} B) | 600f_extrap={ext:+6.0f} B | time={dt:5.2f}s | max_rss={rss:6.1f} MB", flush=True)

    p_in.unlink(missing_ok=True)
    p_out.unlink(missing_ok=True)


def verify_60f(winners_str: str, base_extra_str: str = ""):
    toggles = [w.strip() for w in winners_str.split() if w.strip()]
    base_extra = [w.strip() for w in base_extra_str.split() if w.strip()]
    p_in = Path("/tmp/tcm_sw2_60.u8")
    p_out = Path("/tmp/tcm_sw2_60.tcm")
    p_best = Path("/tmp/tcm_sw2_60_best.tcm")
    p_dec = Path("/tmp/tcm_sw2_60_dec.u8")
    p_best.unlink(missing_ok=True)
    with (WORK / "tok_p3c_600.u8").open("rb") as f:
        raw60 = f.read(60 * MAP_BYTES)
    p_in.write_bytes(raw60)

    base_params = (WORK / "ref_pr158/encoder_params.txt").read_text().split()
    anchor = ["bnn=8", "lr2=20", "apmr=8", *base_extra]

    sz0, dt0, rss0 = run_enc(p_in, p_best, base_params, anchor)
    anchor_desc = " ".join(anchor)
    print(f"=== Probe F2 Part 3 on tok_p3c[:60] | Anchor ({anchor_desc}) = {sz0} B ({dt0:.1f}s, {rss0:.1f} MB) ===", flush=True)

    runs = [(w, [w]) for w in toggles]
    if len(toggles) > 1:
        runs.append(("COMBINED(" + "+".join(toggles) + ")", toggles))
    elif not toggles:
        runs = []

    best_sz = sz0
    best_tag = "ANCHOR"
    best_enc_dt = dt0
    best_enc_rss = rss0

    for tag, ex in runs:
        extra = [*anchor, *ex]
        sz, dt, rss = run_enc(p_in, p_out, base_params, extra)
        diff = sz - sz0
        ext = diff * 10
        print(f"  {tag:36s} | {sz:5d} B ({diff:+4d} B / 60f -> {ext:+5d} B / 600f) | enc={dt:5.2f}s | max_rss={rss:6.1f} MB", flush=True)
        if sz < best_sz:
            best_sz = sz
            best_tag = tag
            best_enc_dt = dt
            best_enc_rss = rss
            p_out.replace(p_best)
        else:
            p_out.unlink(missing_ok=True)

    dt_d, rss_d, _ = run_with_rusage(["./work/tcm_v3_cli", "d", str(p_best), str(p_dec)], capture_stdout=False)
    assert p_dec.read_bytes() == raw60, f"bit-exact 'd' decode mismatch on {best_tag}!"
    dt_s, rss_s, raw_s = run_with_rusage(["./work/tcm_v3_cli", "s", str(p_best)], capture_stdout=True)
    assert raw_s == raw60, f"bit-exact 's' stream decode mismatch on {best_tag}!"
    print(
        f"[Verify BIT-EXACT OK] {best_tag}: {best_sz} B | enc={best_enc_dt:.2f}s ({best_enc_rss:.1f} MB) | "
        f"dec_d={dt_d:.2f}s ({rss_d:.1f} MB) | dec_s={dt_s:.2f}s ({rss_s:.1f} MB)",
        flush=True,
    )

    for p in (p_in, p_out, p_best, p_dec):
        p.unlink(missing_ok=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", type=int, choices=[1, 2, 3], required=True)
    ap.add_argument("--winners", type=str, default="")
    ap.add_argument("--base-extra", type=str, default="")
    args = ap.parse_args()
    if args.part in (1, 2):
        sweep_16f(args.part)
    else:
        verify_60f(args.winners, args.base_extra)


if __name__ == "__main__":
    main()
