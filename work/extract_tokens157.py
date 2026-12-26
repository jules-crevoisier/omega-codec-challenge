#!/usr/bin/env python3
import hashlib
import os
import subprocess
import sys
import tempfile
import time
import zipfile
from pathlib import Path
import numpy as np

REPO = Path(__file__).resolve().parent.parent
WORK = REPO / "work"
REF157 = WORK / "ref_pr157"
VENDOR = REF157 / "vendor"
PR141 = VENDOR / "external" / "pr141"

def compile_libs():
    rc64_so = WORK / "rc64_backend.so"
    f26_so = WORK / "f26_corrector_native.so"
    if not rc64_so.exists():
        subprocess.check_call([
            "gcc", "-O3", "-std=c11", "-shared", "-fPIC",
            str(PR141 / "runtime/entropy/rc64_backend.c"),
            "-o", str(rc64_so)
        ])
    if not f26_so.exists():
        subprocess.check_call([
            "gcc", "-O3", "-std=c11", "-shared", "-fPIC",
            "-ffp-contract=off", "-fno-fast-math",
            str(PR141 / "runtime/f26_corrector_native.c"),
            "-lm", "-o", str(f26_so)
        ])
    os.environ["CPR1_RC64_LIBRARY"] = str(rc64_so)
    os.environ["F26_CORRECTOR_NATIVE_LIBRARY"] = str(f26_so)

def main():
    compile_libs()
    sys.path.insert(0, str(REF157))
    sys.path.insert(0, str(VENDOR))
    os.chdir(VENDOR)

    import brotli
    import torch
    import dz_hpac
    import dz_mc
    import dz_tokens
    import dzformat
    from canonical.inflate_canonical import install_rp1_shim
    install_rp1_shim()
    from container import token_decode as vendor_td
    from container.context_warp import apply_warp
    from container.payload_format import split_inner_payload, read_archive, write_archive
    from container.warp_signal import decode_warp_signal
    from container.archive_writer import EXTERNAL_ATTR_PR141
    from decoder import extfmt

    with zipfile.ZipFile(WORK / "pr157_archive.zip") as zf:
        p = zf.read("p")

    flags, hpac_stream, semantic_stream, carrier_blob, mc_blob, tail = dzformat.unpack(p)
    print(f"PR157 flags={flags}, hpac={len(hpac_stream)}B, sem={len(semantic_stream)}B, carrier={len(carrier_blob)}B, mc={len(mc_blob)}B, tail={len(tail)}B", flush=True)
    tail_core, trailer = split_inner_payload(tail)

    def hook():
        from runtime import residual_archive as ra
        from runtime.segment_layout import unpack_segments
        compact = len(ra.FIXED_MAGIC) + 2 + ra.packed_length(ra.FIXED_STATES * ra.NUM_CLASSES, ra.FIXED_BITS) - len(ra.FIXED_MAGIC)
        residual = ra.FIXED_MAGIC + tail_core[:compact]
        if flags & 1:
            from runtime import ihs2
            from runtime.f26_inflate import _load_renderer as load
            hpac = dz_hpac.decode(hpac_stream, ihs2, ihs2.layout_from_runtime(load(PR141 / "cpr1")))
        else:
            hpac = brotli.decompress(hpac_stream)
        parts = ra.ResidualArchiveParts(
            semantic_blob=b"" if flags & dzformat.RENDER else unpack_segments(semantic_stream),
            carrier_blob=b"",
            hpac_blob=hpac,
            token_stream=tail_core[compact:],
            table=ra._decode_fixed_table(residual),
            schema=ra.FIXED_SCHEMA,
            residual_payload=residual,
            compressed_models=b"",
            compensation_blob=None,
        )
        ra.read_residual_archive = lambda _path: parts
        hook.parts = parts

    vendor_td.POST_PURGE_HOOKS.append(hook)

    with tempfile.TemporaryDirectory() as tmp:
        shell = Path(tmp) / "archive.zip"
        with zipfile.ZipFile(shell, "w", zipfile.ZIP_STORED) as zf:
            zf.writestr("p", tail)

        sys.path.insert(0, str(PR141))
        for name in list(sys.modules):
            if name == "runtime" or name.startswith("runtime."):
                del sys.modules[name]
        hook()
        from runtime.residual_archive import read_residual_archive, _boundary_buckets, _sparse_class, _probability_table, NUM_CLASSES, _rr8_select_corrector
        from runtime.ihs2 import materialize_ihs1
        from runtime.f26_inflate import _load_renderer, _configure_device
        from runtime.hpac_inference import optimize_sparse_evaluator
        from runtime.entropy.rc64 import NativeDecoder

        core, warp_signal = split_inner_payload(read_archive(shell))
        renderer_dir = PR141 / "cpr1"
        renderer = _load_renderer(renderer_dir)
        device, _ = _configure_device(torch, "cpu", 4)
        warp_ids = decode_warp_signal(warp_signal, count=renderer.N)
        _, ext_payload = extfmt.split_trailer(warp_signal, renderer.N)
        prev2_record = extfmt.parse_payload(ext_payload)["prev2"]
        shell_core = Path(tmp) / "core_only.zip"
        write_archive(shell_core, core, EXTERNAL_ATTR_PR141)
        parts = read_residual_archive(shell_core)
        weight, bias, exponent, params = dz_tokens.decode_mc(mc_blob)
        model = dz_tokens.build_model(renderer, materialize_ihs1(parts.hpac_blob, renderer), prev2_record, device)
        dz_tokens.attach_mc(model, (weight, bias, exponent), device)
        sparse = _sparse_class(renderer_dir)(model, renderer.EVAL_H, renderer.EVAL_W)
        optimize_sparse_evaluator(sparse)

        plans = []
        for mask in renderer.group_masks(device):
            flat = np.flatnonzero(mask.detach().cpu().numpy().reshape(-1))
            plans.append((torch.from_numpy(flat).to(device), flat))
        pixels = renderer.EVAL_H * renderer.EVAL_W
        corrector = _rr8_select_corrector(pixels)
        decoder = NativeDecoder(Path(os.environ["CPR1_RC64_LIBRARY"]), parts.token_stream)
        previous = torch.zeros((1, renderer.EVAL_H, renderer.EVAL_W), dtype=torch.long, device=device)
        previous2 = previous
        tokens = np.empty((renderer.N, renderer.EVAL_H, renderer.EVAL_W), dtype=np.uint8)

        t_start = time.time()
        with torch.inference_mode():
            for frame in range(renderer.N):
                tf0 = time.time()
                index = torch.tensor([frame], dtype=torch.long, device=device)
                current = torch.zeros_like(previous)
                warp_id = warp_ids[frame]
                if frame:
                    boundary = _boundary_buckets(previous[0].numpy().astype(np.uint8)).reshape(-1)
                    composite = dz_mc.composite(previous[0], *params[frame].tolist())[None]
                else:
                    boundary = np.full(pixels, 4, dtype=np.uint8)
                    composite = previous
                context = dz_tokens.frame_context(model, index, apply_warp(previous, warp_id), apply_warp(previous2, warp_id), composite)
                corrector.begin_frame(boundary)
                for group, (device_positions, flat) in enumerate(plans):
                    base_logits = sparse.selected_logits(current, context, group).numpy()
                    predicted = base_logits.argmax(axis=1).astype(np.int64)
                    corrected = base_logits + parts.table.values[boundary[flat].astype(np.int64) * NUM_CLASSES + predicted]
                    state = corrector.group_state(_probability_table(corrected, renderer.HPAC_LOGIT_PRECISION), predicted, flat)
                    symbols = decoder.decode(corrector.coding_row(state)).astype(np.int64)
                    corrector.observe(state, symbols)
                    current.reshape(-1)[device_positions] = torch.from_numpy(symbols).to(device)
                tokens[frame] = current[0].numpy().astype(np.uint8)
                corrector.end_frame(tokens[frame].reshape(-1))
                previous2 = previous
                previous = current

                dt = time.time() - tf0
                el = time.time() - t_start
                if frame in (0, 1, 2, 5, 10) or frame % 50 == 0 or frame == renderer.N - 1:
                    avg = el / (frame + 1)
                    print(f"frame {frame:3d}: {dt:.3f}s (avg {avg:.3f}s/f, elapsed {el:.1f}s, est total {avg * renderer.N:.1f}s)", flush=True)
                if frame == 10:
                    avg10 = (time.time() - t_start) / 11
                    if avg10 > 2.0 and "--force" not in sys.argv:
                        print(f"TIMING GUARD TRIGGERED: avg10={avg10:.3f}s/frame > 2.0s/frame! Stopping early.", flush=True)
                        sys.exit(42)

        sha = hashlib.sha256(tokens.tobytes()).hexdigest()
        print(f"Decoded {renderer.N} frames in {time.time() - t_start:.1f}s, sha256={sha}", flush=True)
        np.save(WORK / "tokens157.npy", tokens)
        tokens.tofile(WORK / "tokens157.u8")
        assert sha.startswith("bb4e302afd794a98"), f"Unexpected token sha256: {sha}"
        print("Saved tokens157.npy and tokens157.u8 (sha256 verified!)", flush=True)

if __name__ == "__main__":
    main()
