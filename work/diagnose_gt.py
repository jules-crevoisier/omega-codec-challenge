#!/usr/bin/env python3
import ctypes
import os
import subprocess
import sys
import tempfile
import time
import zipfile
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F

REPO = Path(__file__).resolve().parent.parent
WORK = REPO / "work"
REF158 = WORK / "ref_pr158"
REF157 = WORK / "ref_pr157"
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REF158))

import dz_render, dz_motion
from modules import DistortionNet, segnet_sd_path, posenet_sd_path

# Load fast_dither
dither_lib = ctypes.CDLL(str(WORK / "fast_dither.so"))
dither_lib.dither_full_u8.argtypes = [
    ctypes.POINTER(ctypes.c_float),
    ctypes.POINTER(ctypes.c_uint8),
    ctypes.c_int,
    ctypes.c_float,
    ctypes.c_float,
]
dither_lib.dither_full_u8.restype = None

def fast_dither(T: torch.Tensor) -> torch.Tensor:
    T_clamped = T.clamp(0.0, 255.0).contiguous()
    out = F.interpolate(T_clamped, size=(874, 1164), mode="bicubic", align_corners=False).clamp(0.0, 255.0).round().to(torch.uint8).contiguous()
    dither_lib.dither_full_u8(
        ctypes.cast(T_clamped.data_ptr(), ctypes.POINTER(ctypes.c_float)),
        ctypes.cast(out.data_ptr(), ctypes.POINTER(ctypes.c_uint8)),
        T_clamped.shape[0],
        ctypes.c_float(0.004),
        ctypes.c_float(0.004),
    )
    return out

def part1_30frame_diagnostics(net, sem, knobs, gt_seg, gt_pose):
    print("\n=== PART 1: 30-FRAME DIAGNOSTICS (gt_seg + renderer157 + carrier157) ===", flush=True)
    idx = np.arange(0, 600, 20)
    tok = torch.from_numpy(gt_seg[idx]).long()
    kn = torch.from_numpy(knobs[idx])
    gt_s = torch.from_numpy(gt_seg[idx]).long()
    gt_p = torch.from_numpy(gt_pose[idx])

    sem_imgs = []
    masters = []
    slaves = []
    t0 = time.time()
    with torch.inference_mode():
        for i in range(0, len(idx), 5):
            s = sem(tok[i:i+5], torch.from_numpy(idx[i:i+5]))
            m = fast_dither(s).float()
            seen = F.interpolate(m, size=(384, 512), mode="bilinear")
            sl = fast_dither(dz_motion.slave(seen, tok[i:i+5], kn[i:i+5])).float()
            sem_imgs.append(s)
            masters.append(m)
            slaves.append(sl)
    sem_imgs = torch.cat(sem_imgs, dim=0)
    masters = torch.cat(masters, dim=0)
    slaves = torch.cat(slaves, dim=0)
    print(f"Rendered 30 frame pairs in {time.time() - t0:.2f}s", flush=True)

    with torch.inference_mode():
        # SegNet direct vs dithered
        out_direct = []
        out_dither = []
        for i in range(0, len(idx), 5):
            out_direct.append(net.segnet(sem_imgs[i:i+5]).argmax(dim=1))
            m_down = F.interpolate(masters[i:i+5], size=(384, 512), mode="bilinear")
            out_dither.append(net.segnet(m_down).argmax(dim=1))
        pred_direct = torch.cat(out_direct, dim=0)
        pred_dither = torch.cat(out_dither, dim=0)

        err_direct = (pred_direct != gt_s).float().mean().item()
        err_dither = (pred_dither != gt_s).float().mean().item()
        diff_dd = int((pred_direct != pred_dither).sum().item())
        tot_px = pred_direct.numel()
        print(f"SegNet(renderer157(gt_seg)) direct err: {err_direct:.8f} ({int((pred_direct!=gt_s).sum())} / {tot_px} px)", flush=True)
        print(f"SegNet(renderer157(gt_seg)) dither err: {err_dither:.8f} ({int((pred_dither!=gt_s).sum())} / {tot_px} px)", flush=True)
        print(f"Direct vs Dither SegNet disagreements: {diff_dd} / {tot_px} px ({100*diff_dd/tot_px:.6f}%)", flush=True)

        # PoseNet baseline
        pair = torch.stack([slaves, masters], dim=1)  # (30, 2, 3, 874, 1164)
        pin = net.posenet.preprocess_input(pair)
        pout = net.posenet(pin)["pose"][..., :6]
        pose_mse = (pout - gt_p).pow(2).mean().item()
        print(f"PoseNet MSE (gt_seg + renderer157 + carrier157, 30f): {pose_mse:.8e} (sqrt(10*mse)={np.sqrt(10*pose_mse):.6f})", flush=True)

        # PoseNet MSE with knobs[6:9]=0
        kn_no678 = kn.clone()
        kn_no678[:, 6:9] = 0.0
        sl_no678 = []
        for i in range(0, len(idx), 5):
            seen = F.interpolate(masters[i:i+5], size=(384, 512), mode="bilinear")
            sl_no678.append(fast_dither(dz_motion.slave(seen, tok[i:i+5], kn_no678[i:i+5])).float())
        sl_no678 = torch.cat(sl_no678, dim=0)
        pout_no678 = net.posenet(net.posenet.preprocess_input(torch.stack([sl_no678, masters], dim=1)))["pose"][..., :6]
        mse_no678 = (pout_no678 - gt_p).pow(2).mean().item()
        print(f"PoseNet MSE dropping knobs[6:9]=0 (30f): {mse_no678:.8e} (sqrt(10*mse)={np.sqrt(10*mse_no678):.6f})", flush=True)

        # Jacobian on 10 frames (idx[::3])
        j_idx = np.arange(0, 30, 3)
        seen10 = F.interpolate(masters[j_idx], size=(384, 512), mode="bilinear")
        m10 = masters[j_idx]
        t10 = tok[j_idx]
        k10 = kn[j_idx]
        base_p = pout[j_idx]  # (10, 6)
        J = np.zeros((10, 6, 9), dtype=np.float64)
        eps_arr = [1e-4] + [2e-3] * 8
        for k in range(9):
            kp = k10.clone()
            kp[:, k] += eps_arr[k]
            sl_p = fast_dither(dz_motion.slave(seen10, t10, kp)).float()
            pp = net.posenet(net.posenet.preprocess_input(torch.stack([sl_p, m10], dim=1)))["pose"][..., :6]
            J[:, :, k] = ((pp - base_p) / eps_arr[k]).numpy()
        col_norms = np.linalg.norm(J, axis=1).mean(axis=0)
        svals = np.linalg.svd(J, compute_uv=False).mean(axis=0)
        print("PoseNet Jacobian mean column L2 norms:", [f"{v:.4f}" for v in col_norms], flush=True)
        print("PoseNet Jacobian mean singular values (s0..s5):", [f"{v:.4f}" for v in svals], flush=True)

def part2_receptive_field(net, sem, gt_seg):
    print("\n=== PART 2: RECEPTIVE FIELD RADIUS FOR 1-PIXEL TOKEN FLIPS ===", flush=True)
    frames = [0, 200, 400]
    counts = []
    radii = []
    with torch.inference_mode():
        for f in frames:
            g = gt_seg[f]
            # Find boundary pixels where right or bottom neighbor differs
            ys, xs = np.where((g[10:-10, 10:-10] != g[10:-10, 11:-9]) | (g[10:-10, 10:-10] != g[11:-9, 10:-10]))
            ys += 10; xs += 10
            rng = np.random.default_rng(42 + f)
            picks = rng.choice(len(ys), size=4 if f == 0 else 3, replace=False)
            batch_tok = [torch.from_numpy(g).long()]
            flip_coords = []
            for p in picks:
                y, x = int(ys[p]), int(xs[p])
                nb = g[y, x + 1] if g[y, x + 1] != g[y, x] else g[y + 1, x]
                g2 = g.copy()
                g2[y, x] = nb
                batch_tok.append(torch.from_numpy(g2).long())
                flip_coords.append((y, x))
            bt = torch.stack(batch_tok, dim=0)
            s = sem(bt, torch.full((len(batch_tok),), f, dtype=torch.long))
            pred = net.segnet(s).argmax(dim=1).numpy()
            base = pred[0]
            for i, (y, x) in enumerate(flip_coords):
                diff_y, diff_x = np.where(pred[i + 1] != base)
                cnt = len(diff_y)
                counts.append(cnt)
                if cnt > 0:
                    r = int(max(np.abs(diff_y - y).max(), np.abs(diff_x - x).max()))
                    radii.append(r)
                else:
                    r = -1
                print(f"  f={f:3d} flip ({y:3d},{x:3d}): changed {cnt} SegNet px, max Linf dist={r}", flush=True)
    zero_frac = sum(1 for c in counts if c == 0) / len(counts)
    print(f"Summary ({len(counts)} flips): min={min(counts)}, median={np.median(counts):.1f}, max={max(counts)}, zero_change_frac={zero_frac:.2f}, max_Linf_radius={max(radii) if radii else 0}", flush=True)

def part3_tcm_bit_hist(gt_seg):
    print("\n=== PART 3: TCM PER-PIXEL BIT COST & ACTIVE BOUNDARY STATS (gt_seg[:60]) ===", flush=True)
    lib = ctypes.CDLL(str(WORK / "tcm_row.so"))
    u8p = ctypes.POINTER(ctypes.c_uint8)
    i16p = ctypes.POINTER(ctypes.c_int16)
    lib.tcm_open.argtypes = [u8p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int]
    lib.tcm_open.restype = ctypes.c_void_p
    lib.tcm_close.argtypes = [ctypes.c_void_p]
    lib.tcm_get_context.argtypes = [ctypes.c_void_p] + [u8p] * 5
    lib.tcm_get_context.restype = ctypes.c_int
    lib.tcm_decode_row.argtypes = [ctypes.c_void_p]
    lib.tcm_decode_row.restype = ctypes.c_int
    lib.tcm_finish_map.argtypes = [ctypes.c_void_p]
    lib.tcm_finish_map.restype = ctypes.c_int
    lib.tcm_get_map.argtypes = [ctypes.c_void_p, u8p]
    lib.tcm_get_map.restype = ctypes.c_int
    lib.tcm_get_bits.argtypes = [ctypes.c_void_p, i16p]
    lib.tcm_get_bits.restype = ctypes.c_int

    stream = (WORK / "gt_seg60.tcm").read_bytes()
    buf = (ctypes.c_uint8 * len(stream)).from_buffer_copy(stream)
    ctx = lib.tcm_open(buf, len(stream), 60, 384, 512, 0)
    assert ctx

    t1 = np.empty((384, 512), dtype=np.uint8)
    t2 = np.empty((384, 512), dtype=np.uint8)
    cm1 = np.empty((384, 512), dtype=np.uint8)
    cm2 = np.empty((384, 512), dtype=np.uint8)
    cm3 = np.empty((384, 512), dtype=np.uint8)
    mapp = np.empty((384, 512), dtype=np.uint8)
    bits = np.empty((384, 512), dtype=np.int16)

    all_bits = np.empty((60, 384, 512), dtype=np.int16)
    active_counts = []
    active_bits = []
    tot_bits_list = []

    for m in range(60):
        assert lib.tcm_get_context(ctx, t1.ctypes.data_as(u8p), t2.ctypes.data_as(u8p), cm1.ctypes.data_as(u8p), cm2.ctypes.data_as(u8p), cm3.ctypes.data_as(u8p)) == 0
        for y in range(384):
            assert lib.tcm_decode_row(ctx) == 0
        assert lib.tcm_finish_map(ctx) == 0
        assert lib.tcm_get_map(ctx, mapp.ctypes.data_as(u8p)) == 0
        assert lib.tcm_get_bits(ctx, bits.ctypes.data_as(i16p)) == 0
        assert np.array_equal(mapp, gt_seg[m]), f"Mismatch at frame {m}"
        all_bits[m] = bits

        # Active boundary pixel: {W, NW, N, NE, WW, NN, prev, prev_W, prev_N, prev_E, prev_S, cmap} not all equal
        pad = np.pad(mapp, 2, mode="constant", constant_values=5)
        W_  = pad[2:-2, 1:-3]
        WW_ = pad[2:-2, 0:-4]
        N_  = pad[1:-3, 2:-2]
        NN_ = pad[0:-4, 2:-2]
        NW_ = pad[1:-3, 1:-3]
        NE_ = pad[1:-3, 3:-1]
        p_pad = np.pad(t1, 1, mode="constant", constant_values=5)
        P_  = t1
        PW_ = p_pad[1:-1, 0:-2]
        PE_ = p_pad[1:-1, 2:]
        PN_ = p_pad[0:-2, 1:-1]
        PS_ = p_pad[2:, 1:-1]
        if m == 0:
            # No temporal prev on frame 0; check spatial causal only
            ref = W_
            unif = (NW_ == ref) & (N_ == ref) & (NE_ == ref) & (WW_ == ref) & (NN_ == ref) & (ref < 5)
        else:
            ref = W_
            unif = (
                (NW_ == ref) & (N_ == ref) & (NE_ == ref) & (WW_ == ref) & (NN_ == ref) &
                (P_ == ref) & (PW_ == ref) & (PE_ == ref) & (PN_ == ref) & (PS_ == ref) &
                (cm1 == ref) & (ref < 5)
            )
        act = ~unif
        if m >= 1:
            active_counts.append(act.mean())
            active_bits.append(bits[act].sum() / 16.0)
            tot_bits_list.append(bits.sum() / 16.0)
    lib.tcm_close(ctx)

    flat = all_bits.reshape(-1)
    n = flat.size
    print(f"gt_seg60.tcm stream={len(stream):,} B | sum(bitq4)/128={flat.sum()/128:,.1f} B", flush=True)
    print(f"  bitq4 == 0:      {100*(flat==0).mean():.2f}%", flush=True)
    print(f"  bit < 1 (q4<16): {100*(flat<16).mean():.2f}%", flush=True)
    print(f"  bit >= 5 (q4>=80): {100*(flat>=80).mean():.2f}% ({(flat>=80).sum():,} px)", flush=True)
    b10 = flat >= 163  # >= 10.1875 bits
    print(f"  bit >= 10.185:   {100*b10.mean():.3f}% ({b10.sum():,} px), byte share = {flat[b10].sum()/128:,.1f} B ({100*flat[b10].sum()/flat.sum():.1f}% of stream!)", flush=True)
    print(f"  bit >= 16:       {100*(flat>=256).mean():.3f}% ({(flat>=256).sum():,} px), byte share = {flat[flat>=256].sum()/128:,.1f} B", flush=True)
    act_frac = float(np.mean(active_counts))
    act_bit_share = float(np.sum(active_bits) / np.sum(tot_bits_list))
    print(f"  Active boundary pixels (frames 1..59): {100*act_frac:.2f}% of pixels carry {100*act_bit_share:.2f}% of all bits!", flush=True)

def part4_pr157_5frames(net, sem, knobs, gt_seg, gt_pose):
    print("\n=== PART 4: 5-FRAME COMPARISON AGAINST PR #157 (t=0..4) ===", flush=True)
    VENDOR = REF157 / "vendor"
    PR141 = VENDOR / "external" / "pr141"
    os.environ["CPR1_RC64_LIBRARY"] = str(WORK / "rc64_backend.so")
    os.environ["F26_CORRECTOR_NATIVE_LIBRARY"] = str(WORK / "f26_corrector_native.so")
    sys.path.insert(0, str(REF157))
    sys.path.insert(0, str(VENDOR))
    sys.path.insert(0, str(PR141))
    orig_cwd = os.getcwd()
    os.chdir(VENDOR)

    import dz_hpac, dz_mc, dz_tokens, dzformat
    from canonical.inflate_canonical import install_rp1_shim
    install_rp1_shim()
    from container.context_warp import apply_warp
    from container.payload_format import split_inner_payload, read_archive, write_archive
    from container.warp_signal import decode_warp_signal
    from container.archive_writer import EXTERNAL_ATTR_PR141
    from decoder import extfmt
    from runtime import residual_archive as ra
    from runtime import ihs2
    from runtime.ihs2 import materialize_ihs1
    from runtime.f26_inflate import _load_renderer, _configure_device
    from runtime.hpac_inference import optimize_sparse_evaluator
    from runtime.entropy.rc64 import NativeDecoder

    with zipfile.ZipFile(WORK / "pr157_archive.zip") as zf:
        p = zf.read("p")
    flags, hpac_stream, semantic_stream, carrier_blob, mc_blob, tail = dzformat.unpack(p)
    tail_core, trailer = split_inner_payload(tail)
    compact = len(ra.FIXED_MAGIC) + 2 + ra.packed_length(ra.FIXED_STATES * ra.NUM_CLASSES, ra.FIXED_BITS) - len(ra.FIXED_MAGIC)
    residual = ra.FIXED_MAGIC + tail_core[:compact]
    hpac = dz_hpac.decode(hpac_stream, ihs2, ihs2.layout_from_runtime(_load_renderer(PR141 / "cpr1")))
    parts = ra.ResidualArchiveParts(semantic_blob=b"", carrier_blob=b"", hpac_blob=hpac, token_stream=tail_core[compact:], table=ra._decode_fixed_table(residual), schema=ra.FIXED_SCHEMA, residual_payload=residual, compressed_models=b"", compensation_blob=None)
    with tempfile.TemporaryDirectory() as tmp:
        shell = Path(tmp) / "archive.zip"
        with zipfile.ZipFile(shell, "w", zipfile.ZIP_STORED) as zf:
            zf.writestr("p", tail)
        core, warp_signal = split_inner_payload(read_archive(shell))
    renderer = _load_renderer(PR141 / "cpr1")
    device = torch.device("cpu")
    torch.set_num_threads(2)
    warp_ids = decode_warp_signal(warp_signal, count=renderer.N)
    _, ext_payload = extfmt.split_trailer(warp_signal, renderer.N)
    prev2_record = extfmt.parse_payload(ext_payload)["prev2"]
    weight, bias, exponent, params = dz_tokens.decode_mc(mc_blob)
    model = dz_tokens.build_model(renderer, materialize_ihs1(parts.hpac_blob, renderer), prev2_record, device)
    dz_tokens.attach_mc(model, (weight, bias, exponent), device)
    sparse = ra._sparse_class(PR141 / "cpr1")(model, renderer.EVAL_H, renderer.EVAL_W)
    optimize_sparse_evaluator(sparse)
    plans = [(torch.from_numpy(np.flatnonzero(m.numpy().reshape(-1))), np.flatnonzero(m.numpy().reshape(-1))) for m in renderer.group_masks(device)]
    corrector = ra._rr8_select_corrector(renderer.EVAL_H * renderer.EVAL_W)
    decoder = NativeDecoder(Path(os.environ["CPR1_RC64_LIBRARY"]), parts.token_stream)
    previous = torch.zeros((1, renderer.EVAL_H, renderer.EVAL_W), dtype=torch.long, device=device)
    previous2 = previous
    tok5 = np.empty((5, 384, 512), dtype=np.uint8)
    with torch.inference_mode():
        for frame in range(5):
            index = torch.tensor([frame], dtype=torch.long, device=device)
            current = torch.zeros_like(previous)
            boundary = ra._boundary_buckets(previous[0].numpy().astype(np.uint8)).reshape(-1) if frame else np.full(384*512, 4, dtype=np.uint8)
            composite = dz_mc.composite(previous[0], *params[frame].tolist())[None] if frame else previous
            context = dz_tokens.frame_context(model, index, apply_warp(previous, warp_ids[frame]), apply_warp(previous2, warp_ids[frame]), composite)
            corrector.begin_frame(boundary)
            for group, (dpos, flat) in enumerate(plans):
                base_logits = sparse.selected_logits(current, context, group).numpy()
                predicted = base_logits.argmax(axis=1).astype(np.int64)
                corrected = base_logits + parts.table.values[boundary[flat].astype(np.int64) * ra.NUM_CLASSES + predicted]
                state = corrector.group_state(ra._probability_table(corrected, renderer.HPAC_LOGIT_PRECISION), predicted, flat)
                symbols = decoder.decode(corrector.coding_row(state)).astype(np.int64)
                corrector.observe(state, symbols)
                current.reshape(-1)[dpos] = torch.from_numpy(symbols)
            tok5[frame] = current[0].numpy().astype(np.uint8)
            corrector.end_frame(tok5[frame].reshape(-1))
            previous2, previous = previous, current
    os.chdir(orig_cwd)
    np.save(WORK / "tokens157_5.npy", tok5)

    gt5 = gt_seg[:5]
    flipped = tok5 != gt5
    print(f"tokens157[:5] vs gt_seg[:5]: flipped pixels per frame = {[int(flipped[i].sum()) for i in range(5)]} (total {int(flipped.sum())} / {flipped.size}, {100*flipped.mean():.2f}%)", flush=True)

    with torch.inference_mode():
        t_tok5 = torch.from_numpy(tok5).long()
        s5 = sem(t_tok5, torch.arange(5))
        m5 = fast_dither(s5).float()
        seen5 = F.interpolate(m5, size=(384, 512), mode="bilinear")
        sl5 = fast_dither(dz_motion.slave(seen5, t_tok5, torch.from_numpy(knobs[:5]))).float()
        seg_pred = net.segnet(F.interpolate(m5, size=(384, 512), mode="bilinear")).argmax(dim=1).numpy()
        pout5 = net.posenet(net.posenet.preprocess_input(torch.stack([sl5, m5], dim=1)))["pose"][..., :6].numpy()

    err = seg_pred != gt5
    pure_rend_err = (~flipped) & err
    rdo_err = flipped & err
    free_flips = flipped & (~err)
    print(f"PR157 frames 0..4 SegNet distortion = {err.mean():.8f} ({int(err.sum())} err px)", flush=True)
    print(f"  (a) Pure renderer errors (tok == gt, pred != gt): {int(pure_rend_err.sum())} px", flush=True)
    print(f"  (b) RDO flips causing error (tok != gt, pred != gt): {int(rdo_err.sum())} px", flush=True)
    print(f"  (c) FREE RDO flips (tok != gt, pred == gt): {int(free_flips.sum())} px ({100*free_flips.sum()/max(1, flipped.sum()):.1f}% of flips!)", flush=True)
    pose_mse5 = float(np.mean((pout5 - gt_pose[:5]) ** 2))
    print(f"PR157 frames 0..4 PoseNet MSE = {pose_mse5:.8e} (sqrt(10*mse)={np.sqrt(10*pose_mse5):.6f})", flush=True)

    # Also compare renderer157(gt_seg[:5])
    with torch.inference_mode():
        sg5 = sem(torch.from_numpy(gt5).long(), torch.arange(5))
        mg5 = fast_dither(sg5).float()
        gt_rend_pred = net.segnet(F.interpolate(mg5, size=(384, 512), mode="bilinear")).argmax(dim=1).numpy()
    print(f"gt_seg[:5] SegNet distortion = {(gt_rend_pred != gt5).mean():.8f} ({int((gt_rend_pred != gt5).sum())} err px)", flush=True)

    # TCM compressed size comparison on 5 frames
    tok5.tofile(WORK / "tok157_5.u8")
    gt5.tofile(WORK / "gt_5.u8")
    params_tcm = (REF158 / "encoder_params.txt").read_text().split()
    subprocess.check_call([str(WORK / "tcm_cli"), "e", str(WORK / "tok157_5.u8"), str(WORK / "tok157_5.tcm"), *params_tcm])
    subprocess.check_call([str(WORK / "tcm_cli"), "e", str(WORK / "gt_5.u8"), str(WORK / "gt_5.tcm"), *params_tcm])
    print(f"TCM size 5 frames: gt_seg[:5]={ (WORK / 'gt_5.tcm').stat().st_size:,} B vs tokens157[:5]={ (WORK / 'tok157_5.tcm').stat().st_size:,} B", flush=True)

def main():
    torch.set_num_threads(2)
    net = DistortionNet().eval()
    net.load_state_dicts(posenet_sd_path, segnet_sd_path, torch.device("cpu"))
    sem = dz_render.decode((WORK / "renderer157.bin").read_bytes()).eval()
    knobs = dz_motion.decode_blob((WORK / "carrier157.bin").read_bytes())
    gt_seg = np.load(WORK / "gt_seg.npy")
    gt_pose = np.load(WORK / "gt_pose.npy")

    part1_30frame_diagnostics(net, sem, knobs, gt_seg, gt_pose)
    part2_receptive_field(net, sem, gt_seg)
    part3_tcm_bit_hist(gt_seg)
    part4_pr157_5frames(net, sem, knobs, gt_seg, gt_pose)

if __name__ == "__main__":
    main()
