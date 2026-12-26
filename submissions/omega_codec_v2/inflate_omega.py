#!/usr/bin/env python3
from __future__ import annotations

import ctypes
import hashlib
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import dz_motion  # noqa: E402
import dz_render  # noqa: E402
from omega_format import decode_carrier, read_payload, unpack_payload  # noqa: E402

N_MAPS = 600
EH, EW = 384, 512
CH, CW = 874, 1164
EXPECTED_RAW_BYTES = N_MAPS * 2 * CH * CW * 3


def load_dither_lib(path: str | Path) -> ctypes.CDLL:
    lib = ctypes.CDLL(str(path))
    lib.dither_full_u8.argtypes = [
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.c_int,
        ctypes.c_float,
        ctypes.c_float,
    ]
    lib.dither_full_u8.restype = None
    return lib


def fast_dither_u8(T: torch.Tensor, dither_lib: ctypes.CDLL) -> torch.Tensor:
    Tc = T.clamp(0.0, 255.0).contiguous()
    out = F.interpolate(Tc, size=(CH, CW), mode="nearest").clamp(0.0, 255.0).round().to(torch.uint8).contiguous()
    dither_lib.dither_full_u8(
        ctypes.cast(Tc.data_ptr(), ctypes.POINTER(ctypes.c_float)),
        ctypes.cast(out.data_ptr(), ctypes.POINTER(ctypes.c_uint8)),
        Tc.shape[0],
        ctypes.c_float(0.004),
        ctypes.c_float(0.004),
    )
    return out


def read_exact(stream, nbytes: int) -> bytes:
    chunks = []
    rem = nbytes
    while rem > 0:
        b = stream.read(rem)
        if not b:
            raise EOFError(f"unexpected EOF from decoder with {rem}/{nbytes} bytes remaining")
        chunks.append(b)
        rem -= len(b)
    return b"".join(chunks) if len(chunks) > 1 else chunks[0]


def resolve_out_name(video_names_file: str | None) -> str:
    if video_names_file:
        p = Path(video_names_file)
        if p.exists():
            for line in p.read_text().splitlines():
                s = line.strip()
                if s:
                    return f"{Path(s).stem}.raw"
    return "0.raw"


def main(argv: list[str]) -> int:
    if len(argv) < 3:
        raise SystemExit(f"usage: {argv[0]} <archive_dir|archive.zip|p> <out_dir> [video_names_file]")

    t_start = time.time()
    archive_arg = argv[1]
    out_dir = Path(argv[2]).expanduser()
    out_dir.mkdir(parents=True, exist_ok=True)
    video_names_file = argv[3] if len(argv) >= 4 and argv[3].strip() else None

    dither_lib = load_dither_lib(os.environ["OMEGA_DITHER_LIB"])
    tcm_bin = os.environ["OMEGA_TCM_BIN"]
    build_dir = Path(os.environ["OMEGA_BUILD_DIR"])

    parts = unpack_payload(read_payload(archive_arg))
    tcm_path = build_dir / "tokens.tcm"
    tcm_path.write_bytes(parts["token_stream"])

    proc = subprocess.Popen(
        [tcm_bin, "s", str(tcm_path)],
        stdout=subprocess.PIPE,
        bufsize=1024 * 1024,
    )
    assert proc.stdout is not None

    renderer = dz_render.decode(parts["renderer"]).eval()
    for p in renderer.parameters():
        p.requires_grad_(False)
    knobs = torch.from_numpy(decode_carrier(parts["carrier"]))

    device = os.environ.get("OMEGA_DEVICE") or ("cuda" if torch.cuda.is_available() else "cpu")
    threads_boosted = False
    if device == "cpu":
        renderer = renderer.to(memory_format=torch.channels_last)
        torch.set_num_threads(1)
    else:
        renderer = renderer.to(device)
        threads_boosted = True

    out_raw = out_dir / resolve_out_name(video_names_file)
    if out_raw.exists():
        out_raw.unlink()
    out = np.memmap(out_raw, mode="w+", dtype=np.uint8, shape=(N_MAPS * 2, CH, CW, 3))

    tok_sha = hashlib.sha256()
    map_bytes = EH * EW
    bs = 2
    try:
        with torch.inference_mode():
            for s in range(0, N_MAPS, bs):
                e = min(s + bs, N_MAPS)
                cur_bs = e - s
                if device == "cpu" and not threads_boosted and proc.poll() is not None:
                    torch.set_num_threads(min(2, os.cpu_count() or 2))
                    threads_boosted = True

                raw_buf = read_exact(proc.stdout, cur_bs * map_bytes)
                tok_sha.update(raw_buf)
                tok_np = np.frombuffer(raw_buf, dtype=np.uint8).reshape(cur_bs, EH, EW).copy()
                tok_b = torch.from_numpy(tok_np).long()

                idx_b = torch.arange(s, e, dtype=torch.long, device=device)
                sem = renderer(tok_b.to(device), idx_b).clamp(0.0, 255.0).cpu().contiguous()
                m_u8 = fast_dither_u8(sem, dither_lib)
                seen = F.interpolate(m_u8.float(), size=(EH, EW), mode="bilinear")
                sl_raw = dz_motion.slave(seen, tok_b, knobs[s:e]).clamp(0.0, 255.0).contiguous()
                sl_u8 = fast_dither_u8(sl_raw, dither_lib)

                out[2 * s : 2 * e : 2] = sl_u8.permute(0, 2, 3, 1).numpy()
                out[2 * s + 1 : 2 * e : 2] = m_u8.permute(0, 2, 3, 1).numpy()

                if e % 60 == 0 or e == N_MAPS:
                    print(f"[omega_v2] inflated {e}/{N_MAPS} maps ({time.time() - t_start:.1f}s)", flush=True)
    finally:
        if proc.stdout:
            proc.stdout.close()

    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"tcm_v3_dec failed with exit code {rc}")

    out.flush()
    del out
    actual_bytes = out_raw.stat().st_size
    if actual_bytes != EXPECTED_RAW_BYTES:
        raise RuntimeError(f"unexpected {out_raw} size: {actual_bytes} != {EXPECTED_RAW_BYTES}")

    print(
        f"[omega_v2] DONE in {time.time() - t_start:.1f}s -> {out_raw} ({actual_bytes:,} B), "
        f"token sha256={tok_sha.hexdigest()}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
