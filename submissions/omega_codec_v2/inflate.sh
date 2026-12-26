#!/usr/bin/env bash
set -euo pipefail

if [ "$#" -lt 2 ]; then
  echo "usage: $0 <archive.zip|archive_dir|payload> <out_dir> [video_names]" >&2
  exit 2
fi

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ARCHIVE="$1"
OUT="$2"
VIDEO_NAMES="${3:-}"
mkdir -p "$OUT"
OUT="$(cd "$OUT" && pwd)"

PY=""
for cand in "${PYTHON:-}" "$(command -v python 2>/dev/null || true)" "$(command -v python3 2>/dev/null || true)" "$HERE/../../.venv/bin/python"; do
  [ -n "$cand" ] && [ -x "$cand" ] || continue
  if "$cand" -c 'import numpy, torch' >/dev/null 2>&1; then
    PY="$cand"
    break
  fi
done
if [ -z "$PY" ]; then
  echo "[omega_codec_v2] error: could not find a Python interpreter with numpy and torch" >&2
  exit 69
fi

CCBIN="${CC:-cc}"
if ! command -v "$CCBIN" >/dev/null 2>&1; then
  echo "[omega_codec_v2] error: C compiler required (set CC)" >&2
  exit 69
fi

BUILD="$(mktemp -d)"
trap 'rm -rf "$BUILD"' EXIT

MARCH_FLAG=""
if [ "$(uname -m)" = "x86_64" ]; then
  MARCH="x86-64"
  if grep -qw sse4_2 /proc/cpuinfo 2>/dev/null; then MARCH="x86-64-v2"; fi
  if grep -qw avx2 /proc/cpuinfo 2>/dev/null && grep -qw fma /proc/cpuinfo 2>/dev/null && grep -qw bmi2 /proc/cpuinfo 2>/dev/null; then
    MARCH="x86-64-v3"
  fi
  MARCH_FLAG="-march=$MARCH"
fi

echo "[omega_codec_v2] compiling tcm_v3_dec and fast_dither.so ($CCBIN -O3 $MARCH_FLAG)..." >&2
"$CCBIN" -O3 $MARCH_FLAG -funroll-loops -std=c11 -ffp-contract=off -o "$BUILD/tcm_v3_dec" "$HERE/tcm_v3_dec.c" -lm
"$CCBIN" -O3 $MARCH_FLAG -fopenmp -shared -fPIC -o "$BUILD/fast_dither.so" "$HERE/fast_dither.c" -lm

export OMEGA_TCM_BIN="$BUILD/tcm_v3_dec"
export OMEGA_DITHER_LIB="$BUILD/fast_dither.so"
export OMEGA_BUILD_DIR="$BUILD"
export OMP_NUM_THREADS=1
export PYTHONPATH="$HERE${PYTHONPATH:+:$PYTHONPATH}"

"$PY" "$HERE/inflate_omega.py" "$ARCHIVE" "$OUT" "$VIDEO_NAMES"
echo "[omega_codec_v2] inflate finished cleanly" >&2
