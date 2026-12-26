#!/usr/bin/env python3
from __future__ import annotations

import resource
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
WORK = REPO / "work"


def run_enc(in_p: Path, out_p: Path, params: list[str], extra: list[str]) -> tuple[int, float, float]:
    t0 = time.time()
    subprocess.run(
        ["./work/tcm_v3_cli", "e", str(in_p), str(out_p), *params, *extra],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    dt = time.time() - t0
    rss_mb = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 1024.0
    return out_p.stat().st_size, dt, rss_mb


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", type=int, choices=[0, 1, 2], default=0)
    ap.add_argument("--bnn", type=int, default=0)
    ap.add_argument("--base-sz", type=int, default=0)
    args = ap.parse_args()

    p_in = Path("/tmp/p3c_60.u8")
    if not p_in.exists():
        p_in.write_bytes(Path(WORK / "tok_p3c_600.u8").read_bytes()[: 60 * 384 * 512])
    base_params = (WORK / "ref_pr158/encoder_params.txt").read_text().split()

    best_bnn = args.bnn
    base_sz = args.base_sz
    if args.part in (0, 1):
        # 1. Verify bnn=9 encode -> decode bit-exact
        p_out9 = Path("/tmp/tcm_p_bnn9.tcm")
        p_dec9 = Path("/tmp/tcm_p_dec9.u8")
        sz9, dt9, rss9 = run_enc(p_in, p_out9, base_params, ["bnn=9"])
        subprocess.run(["./work/tcm_v3_cli", "d", str(p_out9), str(p_dec9)], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        assert p_in.read_bytes() == p_dec9.read_bytes(), "bnn=9 decode mismatch!"
        print(f"[Verify] bnn=9 bit-exact decode OK! size={sz9} B (60f), time={dt9:.1f}s, child_max_rss={rss9:.0f} MB", flush=True)
        p_out9.unlink(missing_ok=True)
        p_dec9.unlink(missing_ok=True)

        # 2. Baseline comparison + header tweaks on best bnn
        sz8, dt8, _ = run_enc(p_in, Path("/tmp/tcm_p_b8.tcm"), base_params, ["bnn=8"])
        Path("/tmp/tcm_p_b8.tcm").unlink(missing_ok=True)
        sz5, dt5, _ = run_enc(p_in, Path("/tmp/tcm_p_b5.tcm"), base_params, ["bnn=5"])
        Path("/tmp/tcm_p_b5.tcm").unlink(missing_ok=True)

        print(f"Summary 60f baselines: bnn=8 -> {sz8} B ({dt8:.1f}s) | bnn=5 -> {sz5} B ({dt5:.1f}s) | bnn=9 -> {sz9} B ({dt9:.1f}s)", flush=True)
        best_bnn = min([(sz8, 8), (sz5, 5), (sz9, 9)], key=lambda z: z[0])[1]
        base_sz = min(sz8, sz5, sz9)
        Path("/tmp/tcm_p_best.txt").write_text(f"{best_bnn} {base_sz}")
    elif best_bnn == 0 and Path("/tmp/tcm_p_best.txt").exists():
        best_bnn, base_sz = map(int, Path("/tmp/tcm_p_best.txt").read_text().split())

    print(f"\nSweeping parameter tweaks (part={args.part}) on winning bnn={best_bnn} (baseline={base_sz} B):", flush=True)

    tweaks_1 = [
        ("lr=16", ["lr=16"]),
        ("lr=24", ["lr=24"]),
        ("lr2=20", ["lr2=20"]),
        ("lr2=28", ["lr2=28"]),
    ]
    tweaks_2 = [
        ("apmr=6", ["apmr=6"]),
        ("apmr=8", ["apmr=8"]),
        ("fmix=2", ["fmix=2"]),
        ("mcsw=3", ["mcsw=3"]),
        ("mcsw=6", ["mcsw=6"]),
        ("hb=22", ["hb=22"]),
    ]
    tweaks = tweaks_1 if args.part == 1 else (tweaks_2 if args.part == 2 else tweaks_1 + tweaks_2)
    for tag, ex in tweaks:
        po = Path(f"/tmp/tcm_p_{tag.replace('=','')}.tcm")
        sz, dt, rss = run_enc(p_in, po, base_params, [f"bnn={best_bnn}", *ex])
        po.unlink(missing_ok=True)
        diff = sz - base_sz
        print(f"  {tag:10s}: {sz:5d} B ({diff:+4d} B / 60f -> {diff*10:+5d} B / 600f) | time={dt:.1f}s | max_rss={rss:.0f} MB", flush=True)

    if args.part in (0, 2):
        p_in.unlink(missing_ok=True)
        Path("/tmp/tcm_p_best.txt").unlink(missing_ok=True)


if __name__ == "__main__":
    main()
