#!/usr/bin/env python3
from __future__ import annotations

import struct
import sys
import time
from pathlib import Path
import numpy as np

REPO = Path(__file__).resolve().parent.parent
WORK = REPO / "work"
sys.path.insert(0, str(REPO / "submissions/omega_codec_v2"))

import dz_render
from omega_format import ArithDecoder, ArithEncoder, Models, _code_seq, _int, _mag

# ==================== 1. OC3 Multivariate Causal Carrier Prototype ====================

OC3_MAGIC = b"OC3"
OC3_HDR = struct.Struct("<3sHB")
# Causal predictor taps for each channel k in 0..5:
# lag-1 & lag-2 of k, plus already-decoded current channels 0..k-1, plus lag-1 of correlated channels.
# Specifically, keep a compact fixed list of taps per channel k (fit float weights, quantize to int8 Q5 i.e. /32).
# Wait: for self lag-1/lag-2 use Q3 (like OC2 a1,a2 in /8) or Q4 (/16), and for cross-channel use Q4 (/16) or Q5 (/32).
OC3_PRED_SPECS: list[list[tuple[int, int]]] = [
    [(0, -1), (0, -2), (0, -3)],                                        # ch0: self AR(3)
    [(1, -1), (1, -2), (0, 0)],                                         # ch1: self AR(2) + ch0
    [(2, -1), (2, -2), (0, 0), (1, 0)],                                 # ch2: self AR(2) + ch0,1
    [(3, -1), (3, -2), (1, 0), (2, 0), (1, -1)],                        # ch3: corr -0.37 with ch1
    [(4, -1), (4, -2), (2, 0), (3, 0), (2, -1)],                        # ch4: corr -0.44 with ch2
    [(5, -1), (5, -2), (2, 0), (3, 0), (4, 0), (4, -1)],                # ch5: cross with 2,3,4
]


def _oc3_scale_ch0(v: int) -> int:
    return v


def _rice_int(c, m, ctx, v: int, k_shift: int = 0) -> int:
    """Adaptive Exp-Golomb / unary-quotient + fixed-bit-remainder signed int coder."""
    if not c.bit(m[ctx, "z"], 1 if v else 0):
        return 0
    neg = c.bit(m[ctx[0], "s"], 1 if v < 0 else 0)
    mag = abs(v) - 1
    if k_shift > 0:
        q = mag >> k_shift
        rem = mag & ((1 << k_shift) - 1)
        # Unary q (or Exp-Golomb on q)
        nq = (q + 1).bit_length() - 1
        kq = 0
        while c.bit(m[ctx, "u", kq], 1 if kq < nq else 0):
            kq += 1
        rest = q + 1 - (1 << kq)
        out_q = 0
        for i in range(kq - 1, -1, -1):
            out_q = (out_q << 1) | c.bit(m[ctx[0], "m", kq, i], (rest >> i) & 1)
        q_dec = (1 << kq) + out_q - 1
        out_r = 0
        for i in range(k_shift - 1, -1, -1):
            out_r = (out_r << 1) | c.bit(m[ctx[0], "r", i], (rem >> i) & 1)
        mag_dec = (q_dec << k_shift) | out_r
    else:
        mag_dec = _mag(c, m, ctx, mag)
    mag_out = mag_dec + 1
    return -mag_out if neg else mag_out


def _oc3_mag_bucket(prev_abs: float) -> int:
    if prev_abs <= 1:
        return 0
    if prev_abs <= 4:
        return 1
    if prev_abs <= 12:
        return 2
    if prev_abs <= 32:
        return 3
    if prev_abs <= 96:
        return 4
    if prev_abs <= 256:
        return 5
    return 6


def _oc3_fit_coeffs(q: np.ndarray) -> tuple[list[np.ndarray], np.ndarray]:
    """Fit int8 Q6 (/64) causal predictor weights for ch0..5 (scaled by ch_scale to avoid overflow)."""
    N = q.shape[0]
    # Scale factors so ch0 (std~2200) interacts naturally with ch1..5 (std~30..60)
    coeffs_list = []
    # For cross-channel taps from ch0 to ch1..5, divide ch0 by 64 before multiplying by Q6 weight
    shifts = np.zeros((6, 6), dtype=np.int8)
    for k in range(6):
        specs = OC3_PRED_SPECS[k]
        X = np.zeros((N, len(specs)), dtype=np.float64)
        for j, (ch, lag) in enumerate(specs):
            scale_div = 64.0 if (k > 0 and ch == 0) else 1.0
            if lag == 0:
                X[:, j] = q[:, ch].astype(np.float64) / scale_div
            else:
                X[-lag:, j] = q[:lag, ch].astype(np.float64) / scale_div
        y = q[:, k].astype(np.float64)
        w, *_ = np.linalg.lstsq(X, y, rcond=None)
        wq = np.clip(np.round(w * 64.0), -127, 127).astype(np.int8)
        coeffs_list.append(wq)
    return coeffs_list, shifts


def _oc3_code_seq(c, q: np.ndarray, step_f32: np.ndarray, coeffs: list[np.ndarray], k_shifts: np.ndarray, mode: str, encode: bool) -> np.ndarray:
    N, K = q.shape
    m = Models()
    out = q.copy() if encode else np.zeros((N, K), dtype=np.int64)
    for k in range(K):
        if float(step_f32[k]) <= 0.0:
            if not encode:
                out[:, k] = 0
            continue
        use_mv = k < 6 and mode in ("mv_eg", "mv_rice", "mv_eg_ctx", "mv_rice_ctx", "mv_rice_ctx_b")
        use_ctx = mode in ("mv_eg_ctx", "mv_rice_ctx", "mv_rice_ctx_b", "ar_ctx")
        use_rice = mode in ("mv_rice", "mv_rice_ctx", "mv_rice_ctx_b")
        ks = int(k_shifts[k]) if use_rice else 0
        acc = 1.0
        prev_r = 0.0
        for t in range(N):
            if use_mv:
                specs = OC3_PRED_SPECS[k]
                wq = coeffs[k]
                s_acc = 0
                for j, (ch, lag) in enumerate(specs):
                    ti = t + lag
                    if ti < 0:
                        val = 0
                    else:
                        val = int(out[ti, ch])
                        if k > 0 and ch == 0:
                            val = val >> 6
                    s_acc += int(wq[j]) * val
                pred = s_acc >> 6
            else:
                pred = 0

            if use_ctx:
                if mode == "mv_rice_ctx_b":
                    ctx = (k, _oc3_mag_bucket(prev_r))
                else:
                    ctx = (k, min(int(acc * 2).bit_length(), 6))
            else:
                ctx = (k,)

            if encode:
                res = int(out[t, k]) - pred
                if use_rice or ks > 0:
                    _rice_int(c, m, ctx, res, ks)
                else:
                    _int(c, m, ctx, res)
            else:
                if use_rice or ks > 0:
                    res = _rice_int(c, m, ctx, 0, ks)
                else:
                    res = _int(c, m, ctx, 0)
                out[t, k] = pred + res
            prev_r = float(abs(res))
            acc = acc * 0.75 + prev_r * 0.25
    return out


def test_oc3():
    cblob = (WORK / "omega_carrier_p3c.bin").read_bytes()
    magic, N, K = struct.unpack_from("<3sHB", cblob)
    co = 6
    mean6_raw = cblob[co : co + 24]
    co += 24
    step9_raw = cblob[co : co + 18]
    step9 = np.frombuffer(step9_raw, dtype="<f2").astype(np.float32)
    co += 18
    ar = np.frombuffer(cblob[co : co + 18], dtype=np.int8).reshape(9, 2)
    co += 18
    q_orig = _code_seq(ArithDecoder(cblob[co:]), np.zeros((N, 9), dtype=np.int64), step9, ar, encode=False)

    print(f"=== Probe G3a: Lossless Carrier OC3 on omega_carrier_p3c.bin ({len(cblob)} B) ===")
    coeffs, _ = _oc3_fit_coeffs(q_orig)
    coeff_bytes = sum(len(w) for w in coeffs)
    hdr_base = OC3_HDR.size + 24 + 18

    # Estimate optimal Rice k_shift per channel from residual abs mean
    k_shifts_opt = np.zeros(9, dtype=np.int8)
    for k in range(6):
        specs = OC3_PRED_SPECS[k]
        wq = coeffs[k]
        res = []
        for t in range(N):
            s_acc = 0
            for j, (ch, lag) in enumerate(specs):
                ti = t + lag
                if ti >= 0:
                    val = int(q_orig[ti, ch])
                    if k > 0 and ch == 0:
                        val = val >> 6
                    s_acc += int(wq[j]) * val
            res.append(abs(int(q_orig[t, k]) - (s_acc >> 6)))
        # Approximate optimal Rice shift k ~= round(log2(mean|r| * ln(2)))
        mr = max(1.0, float(np.mean(res)))
        k_shifts_opt[k] = int(np.clip(np.floor(np.log2(mr * 0.693)), 0, 11))
    for k in range(6, 9):
        nz = np.abs(q_orig[:, k])
        nz = nz[nz > 0]
        mr = float(nz.mean()) if len(nz) else 1.0
        k_shifts_opt[k] = int(np.clip(np.floor(np.log2(mr * 0.693)), 0, 8))

    # Also test OC2 AR(2) with Rice coding (no cross-channel coeffs)
    ar_bytes = 18
    for mode in ("mv_eg", "mv_eg_ctx", "mv_rice", "mv_rice_ctx", "mv_rice_ctx_b"):
        enc = ArithEncoder()
        _oc3_code_seq(enc, q_orig, step9, coeffs, k_shifts_opt, mode, encode=True)
        body = enc.finish()
        dec = _oc3_code_seq(ArithDecoder(body), np.zeros((N, 9), dtype=np.int64), step9, coeffs, k_shifts_opt, mode, encode=False)
        assert np.array_equal(dec, q_orig), f"OC3 round-trip mismatch in {mode}!"
        hdr_sz = hdr_base + coeff_bytes + (9 if "rice" in mode else 0)
        tot = hdr_sz + len(body)
        print(f"  {mode:15s} | hdr={hdr_sz:2d} B + arith={len(body):4d} B = {tot:4d} B ({tot - len(cblob):+4d} B vs OC2) | ROUNDTRIP OK")

    # Test Rice k_shift + exact OC2 AR(2) + zero-context comparison
    # Grid search best single k_shift per channel for mv_rice (just diagnostic upper bound)
    best_ch = []
    for k in range(9):
        s_only = np.zeros(9, dtype=np.float32)
        s_only[k] = step9[k]
        best_b = 1 << 30
        best_ks = 0
        for ks in range(0, 12 if k == 0 else 7):
            k_arr = np.zeros(9, dtype=np.int8)
            k_arr[k] = ks
            enc = ArithEncoder()
            _oc3_code_seq(enc, q_orig, s_only, coeffs, k_arr, "mv_rice", encode=True)
            b = len(enc.finish())
            if b < best_b:
                best_b = b
                best_ks = ks
        best_ch.append((k, best_ks, best_b))
    tot_opt_k = hdr_base + coeff_bytes + 9 + sum(x[2] for x in best_ch)
    print(f"  mv_rice (tuned k_shift per ch: {[x[1] for x in best_ch]}): est_total ~ {tot_opt_k} B ({tot_opt_k - len(cblob):+d} B vs OC2)")

    # Test exact OC2 AR(2) + tuned Rice (avoids 25B coeff header for ch0,5 if only ch1..4 help)
    ar_k_arr = np.zeros(9, dtype=np.int8)
    ar_only_bytes = 0
    for k in range(9):
        a1, a2 = int(ar[k, 0]), int(ar[k, 1])
        best_b = 1 << 30
        best_ks = 0
        for ks in range(0, 12 if k == 0 else 7):
            enc = ArithEncoder()
            m = Models()
            ctx = (k,)
            for t in range(N):
                q1 = int(q_orig[t - 1, k]) if t >= 1 else 0
                q2 = int(q_orig[t - 2, k]) if t >= 2 else 0
                pred = (a1 * q1 + a2 * q2) >> 3
                _rice_int(enc, m, ctx, int(q_orig[t, k]) - pred, ks)
            b = len(enc.finish())
            if b < best_b:
                best_b = b
                best_ks = ks
        ar_k_arr[k] = best_ks
        ar_only_bytes += best_b
    tot_ar_rice = hdr_base + ar_bytes + 9 + ar_only_bytes
    print(f"  OC2_AR2+rice (k={[int(x) for x in ar_k_arr]}): est_total ~ {tot_ar_rice} B ({tot_ar_rice - len(cblob):+d} B vs OC2)")


# ==================== 2. Lossless Renderer Re-coding Prototype ====================

def _ren_kind(name: str) -> str:
    parts = name.split(".")
    return parts[-2] + "." + parts[-1] if parts[0] == "blocks" else name


def _ren_code_pass(c, shapes, q, mode: str, k_map: dict[str, int] | None = None):
    enc = q is not None
    m = Models()
    out = {}
    for t_idx, (name, shape) in enumerate(shapes):
        kind = _ren_kind(name)
        rows = shape[0] if len(shape) > 1 else 1
        vals = q[name].reshape(rows, -1).astype(np.int64) if enc else np.zeros((rows, int(np.prod(shape)) // rows), np.int64)
        ks = k_map.get(name, 0) if k_map else 0
        for r in range(rows):
            acc = 1.0
            prev_abs = 0
            for j in range(vals.shape[1]):
                if mode == "orig_eg":
                    ctx = (kind, min(int(acc * 2).bit_length(), 8))
                elif mode == "per_tensor_eg":
                    ctx = (t_idx, min(int(acc * 2).bit_length(), 8))
                elif mode == "per_tensor_flat":
                    ctx = (t_idx,)
                elif mode == "per_tensor_prevabs":
                    ctx = (t_idx, min(prev_abs.bit_length(), 6))
                elif mode == "per_tensor_rice":
                    ctx = (t_idx, min(int(acc * 2).bit_length(), 6))
                elif mode == "kind_pos":
                    ctx = (kind, 0 if j == 0 else min(int(acc * 2).bit_length(), 6))
                elif mode == "global_ctx":
                    ctx = ("g", min(int(acc * 2).bit_length(), 8))
                else:
                    raise ValueError(mode)

                v_in = int(vals[r, j]) if enc else 0
                if mode == "per_tensor_rice":
                    v = _rice_int(c, m, ctx, v_in, ks)
                else:
                    v = _int(c, m, ctx, v_in)
                vals[r, j] = v
                prev_abs = abs(v)
                acc = acc * 0.75 + prev_abs * 0.25
        out[name] = vals.reshape(shape)
    return out


def _ren_code_bitplane_order0(c, shapes, q):
    """Test pure per-tensor zero-flag + sign + per-tensor unary/EG magnitude without cross-row acc decay."""
    enc = q is not None
    m = Models()
    out = {}
    for t_idx, (name, shape) in enumerate(shapes):
        vals = q[name].reshape(-1).astype(np.int64) if enc else np.zeros(int(np.prod(shape)), dtype=np.int64)
        for j in range(len(vals)):
            v_in = int(vals[j]) if enc else 0
            if not c.bit(m[t_idx, "z"], 1 if v_in else 0):
                vals[j] = 0
                continue
            neg = c.bit(m[t_idx, "s"], 1 if v_in < 0 else 0)
            mag = abs(v_in) - 1
            # Truncated binary / adaptive unary+bits on magnitude
            b = 0
            while c.bit(m[t_idx, "g", min(b, 16)], 1 if mag > b else 0):
                b += 1
            vals[j] = -(b + 1) if neg else (b + 1)
        out[name] = vals.reshape(shape)
    return out


def _ren_code_direct_hist(c, shapes, q):
    """Test per-tensor static-range adaptive binary tree (direct value frequency model per tensor, no EG)."""
    enc = q is not None
    out = {}
    m = Models()
    for t_idx, (name, shape) in enumerate(shapes):
        vals = q[name].reshape(-1).astype(np.int64) if enc else np.zeros(int(np.prod(shape)), dtype=np.int64)
        for j in range(len(vals)):
            v_in = int(vals[j]) if enc else 0
            if not c.bit(m[t_idx, "z"], 1 if v_in else 0):
                vals[j] = 0
                continue
            neg = c.bit(m[t_idx, "s"], 1 if v_in < 0 else 0)
            mag = abs(v_in) - 1
            # Exact adaptive binary prefix tree on (mag + 1) bit-length + MSB->LSB bits conditioned on prefix
            n = (mag + 1).bit_length() - 1
            k = 0
            while c.bit(m[t_idx, "u", k], 1 if k < n else 0):
                k += 1
            rest = mag + 1 - (1 << k)
            out_m = 0
            pref = 1
            for i in range(k - 1, -1, -1):
                bit = c.bit(m[t_idx, "p", k, pref], (rest >> i) & 1)
                out_m = (out_m << 1) | bit
                pref = (pref << 1) | bit
            mag_dec = (1 << k) + out_m - 1 + 1
            vals[j] = -mag_dec if neg else mag_dec
        out[name] = vals.reshape(shape)
    return out


def _ren_code_global_rice_prefix(c, shapes, q, share_kind: bool = True):
    """Share sign/mag contexts by tensor kind + per-tensor z-model + unary-bitplane (no acc bucket fragmentation)."""
    enc = q is not None
    out = {}
    m = Models()
    for t_idx, (name, shape) in enumerate(shapes):
        kind = _ren_kind(name)
        gkey = kind if share_kind else t_idx
        vals = q[name].reshape(-1).astype(np.int64) if enc else np.zeros(int(np.prod(shape)), dtype=np.int64)
        for j in range(len(vals)):
            v_in = int(vals[j]) if enc else 0
            if not c.bit(m[t_idx, "z"], 1 if v_in else 0):
                vals[j] = 0
                continue
            neg = c.bit(m[gkey, "s"], 1 if v_in < 0 else 0)
            mag = abs(v_in) - 1
            n = (mag + 1).bit_length() - 1
            k = 0
            while c.bit(m[t_idx, "u", k], 1 if k < n else 0):
                k += 1
            rest = mag + 1 - (1 << k)
            out_m = 0
            for i in range(k - 1, -1, -1):
                out_m = (out_m << 1) | c.bit(m[gkey, "m", k, i], (rest >> i) & 1)
            mag_dec = (1 << k) + out_m
            vals[j] = -mag_dec if neg else mag_dec
        out[name] = vals.reshape(shape)
    return out


def test_renderer():
    rblob = (WORK / "renderer157.bin").read_bytes()
    width, hk, fdim, nd = struct.unpack_from("<BBBB", rblob)
    model = dz_render.Renderer(width, tuple(rblob[4 : 4 + nd]), fdim, head_kernel=hk)
    shapes = dz_render.shapes_of(model)
    o = 4 + nd
    hdr_sz = o + 2 * len(shapes)
    q_orig = dz_render._pass(dz_render.Decoder(rblob[hdr_sz:]), shapes, None)

    print(f"\n=== Probe G3b: Lossless Renderer Re-coding on renderer157.bin ({len(rblob)} B, hdr={hdr_sz} B) ===")

    # Precompute Rice k_shift per tensor (only if used)
    k_map = {}
    for name, _ in shapes:
        nz = np.abs(q_orig[name].ravel())
        nz = nz[nz > 0]
        mr = float(nz.mean()) if len(nz) else 1.0
        k_map[name] = int(np.clip(np.floor(np.log2(max(1.0, mr * 0.693))), 0, 4))

    for mode in ("orig_eg", "per_tensor_eg", "per_tensor_flat", "per_tensor_prevabs", "per_tensor_rice", "kind_pos", "global_ctx"):
        enc = ArithEncoder()
        _ren_code_pass(enc, shapes, q_orig, mode, k_map=k_map)
        body = enc.finish()
        dec = _ren_code_pass(ArithDecoder(body), shapes, None, mode, k_map=k_map)
        for name, _ in shapes:
            assert np.array_equal(dec[name], q_orig[name]), f"Renderer mismatch in {mode}/{name}"
        extra_hdr = len(shapes) if mode == "per_tensor_rice" else 0
        tot = hdr_sz + extra_hdr + len(body)
        print(f"  {mode:20s} | hdr={hdr_sz+extra_hdr:2d} B + arith={len(body):5d} B = {tot:5d} B ({tot - len(rblob):+5d} B) | ROUNDTRIP OK")

    for label, fn in (
        ("unary_per_tensor", _ren_code_bitplane_order0),
        ("prefix_tree_tensor", _ren_code_direct_hist),
        ("hybrid_kind_tensor", lambda c, s, q: _ren_code_global_rice_prefix(c, s, q, share_kind=True)),
        ("hybrid_all_tensor", lambda c, s, q: _ren_code_global_rice_prefix(c, s, q, share_kind=False)),
    ):
        enc = ArithEncoder()
        fn(enc, shapes, q_orig)
        body = enc.finish()
        dec = fn(ArithDecoder(body), shapes, None)
        for name, _ in shapes:
            assert np.array_equal(dec[name], q_orig[name]), f"Renderer mismatch in {label}/{name}"
        tot = hdr_sz + len(body)
        print(f"  {label:20s} | hdr={hdr_sz:2d} B + arith={len(body):5d} B = {tot:5d} B ({tot - len(rblob):+5d} B) | ROUNDTRIP OK")


def main():
    t0 = time.time()
    test_oc3()
    test_renderer()
    print(f"\nDone in {time.time() - t0:.2f}s")


if __name__ == "__main__":
    main()
