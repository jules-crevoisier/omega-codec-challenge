#!/usr/bin/env python3
from __future__ import annotations

import struct
import zipfile
from pathlib import Path
import numpy as np

OM1_MAGIC = b"OM1"
OM1_HDR = struct.Struct("<3sBBHH")
MEMBER = "p"

PROB_BITS = 12
ONE = 1 << PROB_BITS
MASK64 = 0xFFFFFFFFFFFFFFFF

CARRIER_MAGIC = b"OC2"
OC3_MAGIC = b"OC3"
CARRIER_HDR = struct.Struct("<3sHB")

OC3_PRED_SPECS: list[list[tuple[int, int]]] = [
    [(0, -1), (0, -2), (0, -3)],
    [(1, -1), (1, -2), (0, 0)],
    [(2, -1), (2, -2), (0, 0), (1, 0)],
    [(3, -1), (3, -2), (1, 0), (2, 0), (1, -1)],
    [(4, -1), (4, -2), (2, 0), (3, 0), (2, -1)],
    [(5, -1), (5, -2), (2, 0), (3, 0), (4, 0), (4, -1)],
]
OC3_N_COEFFS = sum(len(s) for s in OC3_PRED_SPECS)  # 25


def pack_payload(renderer: bytes, carrier: bytes, token_stream: bytes) -> bytes:
    if len(renderer) > 0xFFFF or len(carrier) > 0xFFFF:
        raise ValueError("section too large for u16")
    return OM1_HDR.pack(OM1_MAGIC, 1, 0, len(renderer), len(carrier)) + renderer + carrier + token_stream


def unpack_payload(payload: bytes) -> dict:
    magic, ver, rsv, nr, nc = OM1_HDR.unpack_from(payload)
    if magic != OM1_MAGIC or ver != 1:
        raise ValueError(f"bad OM1 header: magic={magic!r}, ver={ver}")
    o = OM1_HDR.size
    renderer = payload[o : o + nr]
    o += nr
    carrier = payload[o : o + nc]
    o += nc
    if len(renderer) != nr or len(carrier) != nc:
        raise ValueError("truncated OM1 payload")
    return {"flags": ver, "rsv": rsv, "renderer": renderer, "carrier": carrier, "token_stream": payload[o:]}


def read_payload(path_or_dir: str | Path) -> bytes:
    p = Path(path_or_dir).expanduser()
    if p.is_dir():
        f = p / MEMBER
        if not f.exists():
            raise FileNotFoundError(f"{p} has no {MEMBER!r} payload")
        return f.read_bytes()
    if p.suffix == ".zip":
        with zipfile.ZipFile(p) as z:
            return z.read(MEMBER)
    return p.read_bytes()


def write_archive(zip_path: str | Path, payload: bytes) -> None:
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_STORED) as z:
        z.writestr(MEMBER, payload)


class Bit:
    __slots__ = ("n0", "n1")
    LIMIT = 1023

    def __init__(self):
        self.n0 = 0
        self.n1 = 0

    def p0(self) -> int:
        p = ((2 * self.n0 + 1) << PROB_BITS) // (2 * (self.n0 + self.n1) + 2)
        return min(max(p, 8), ONE - 8)

    def update(self, bit: int) -> None:
        if bit:
            self.n1 += 1
        else:
            self.n0 += 1
        if self.n0 + self.n1 > self.LIMIT:
            self.n0 = (self.n0 + 1) >> 1
            self.n1 = (self.n1 + 1) >> 1


class Models(dict):
    def __missing__(self, key):
        m = self[key] = Bit()
        return m


class ArithEncoder:
    def __init__(self):
        self.x1 = 0
        self.x2 = MASK64
        self.buf = bytearray()

    def bit(self, model: Bit, b: int) -> int:
        p1 = (ONE - model.p0()) << (32 - PROB_BITS)
        xmid = self.x1 + (((self.x2 - self.x1) * p1) >> 32)
        if b:
            self.x2 = xmid
        else:
            self.x1 = xmid + 1
        model.update(b)
        while ((self.x1 ^ self.x2) >> 56) == 0:
            self.buf.append((self.x2 >> 56) & 0xFF)
            self.x1 = (self.x1 << 8) & MASK64
            self.x2 = ((self.x2 << 8) | 0xFF) & MASK64
        return b

    def finish(self) -> bytes:
        for k in range(1, 9):
            sh = 64 - 8 * k
            v = ((self.x1 >> sh) << sh) if sh else self.x1
            if v < self.x1:
                inc = 1 << sh
                if v + inc > MASK64:
                    continue
                v += inc
            if v <= self.x2:
                for i in range(k):
                    self.buf.append((v >> (56 - 8 * i)) & 0xFF)
                break
        return bytes(self.buf)


class ArithDecoder:
    def __init__(self, data: bytes):
        self.data = data
        self.pos = 0
        self.x1 = 0
        self.x2 = MASK64
        self.x = 0
        for _ in range(8):
            self.x = (self.x << 8) | self._byte()

    def _byte(self) -> int:
        if self.pos < len(self.data):
            b = self.data[self.pos]
            self.pos += 1
            return b
        return 0

    def bit(self, model: Bit, _unused: int = 0) -> int:
        p1 = (ONE - model.p0()) << (32 - PROB_BITS)
        xmid = self.x1 + (((self.x2 - self.x1) * p1) >> 32)
        b = 1 if self.x <= xmid else 0
        if b:
            self.x2 = xmid
        else:
            self.x1 = xmid + 1
        model.update(b)
        while ((self.x1 ^ self.x2) >> 56) == 0:
            self.x = ((self.x << 8) | self._byte()) & MASK64
            self.x1 = (self.x1 << 8) & MASK64
            self.x2 = ((self.x2 << 8) | 0xFF) & MASK64
        return b


def _mag(c, m, ctx, mag: int) -> int:
    n = (mag + 1).bit_length() - 1
    k = 0
    while c.bit(m[ctx, "u", k], 1 if k < n else 0):
        k += 1
    rest, out = (mag + 1 - (1 << k), 0)
    for i in range(k - 1, -1, -1):
        out = (out << 1) | c.bit(m[ctx[0], "m", k, i], (rest >> i) & 1)
    return (1 << k) + out - 1


def _int(c, m, ctx, v: int) -> int:
    if not c.bit(m[ctx, "z"], 1 if v else 0):
        return 0
    neg = c.bit(m[ctx[0], "s"], 1 if v < 0 else 0)
    mag = _mag(c, m, ctx, abs(v) - 1) + 1
    return -mag if neg else mag


def _rice_int(c, m, ctx, v: int, k_shift: int = 0) -> int:
    if not c.bit(m[ctx, "z"], 1 if v else 0):
        return 0
    neg = c.bit(m[ctx[0], "s"], 1 if v < 0 else 0)
    mag = abs(v) - 1
    if k_shift > 0:
        q = mag >> k_shift
        rem = mag & ((1 << k_shift) - 1)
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


def _code_seq(c, q: np.ndarray, step_f32: np.ndarray, ar: np.ndarray, encode: bool) -> np.ndarray:
    N, K = q.shape
    m = Models()
    out = q.copy() if encode else np.zeros((N, K), dtype=np.int64)
    for k in range(K):
        if float(step_f32[k]) <= 0.0:
            if not encode:
                out[:, k] = 0
            continue
        a1 = int(ar[k, 0])
        a2 = int(ar[k, 1])
        ctx = (f"k{k}",)
        for t in range(N):
            q1 = int(out[t - 1, k]) if t >= 1 else 0
            q2 = int(out[t - 2, k]) if t >= 2 else 0
            pred = (a1 * q1 + a2 * q2) >> 3
            if encode:
                res = int(out[t, k]) - pred
                _int(c, m, ctx, res)
            else:
                res = _int(c, m, ctx, 0)
                out[t, k] = pred + res
    return out


def _oc3_fit_coeffs(q: np.ndarray) -> list[np.ndarray]:
    N = q.shape[0]
    coeffs_list = []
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
    return coeffs_list


def _oc3_code_seq(c, q: np.ndarray, step_f32: np.ndarray, coeffs: list[np.ndarray], k_shifts: np.ndarray, encode: bool) -> np.ndarray:
    N, K = q.shape
    m = Models()
    out = q.copy() if encode else np.zeros((N, K), dtype=np.int64)
    for k in range(K):
        if float(step_f32[k]) <= 0.0:
            if not encode:
                out[:, k] = 0
            continue
        ks = int(k_shifts[k])
        ctx = (k,)
        for t in range(N):
            if k < 6:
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
            if encode:
                res = int(out[t, k]) - pred
                _rice_int(c, m, ctx, res, ks)
            else:
                res = _rice_int(c, m, ctx, 0, ks)
                out[t, k] = pred + res
    return out


def encode_carrier_v2(
    knobs: np.ndarray,
    mean6: np.ndarray,
    step9: np.ndarray,
    ar9x2: np.ndarray,
    q: np.ndarray | None = None,
) -> bytes:
    N, K = knobs.shape
    assert K == 9
    mean_f32 = np.asarray(mean6[:6], dtype="<f4")
    assert mean_f32.shape == (6,)
    step_f16 = np.asarray(step9, dtype="<f2")
    assert step_f16.shape == (9,)
    ar_i8 = np.clip(np.asarray(ar9x2, dtype=np.int8), -128, 127)
    assert ar_i8.shape == (9, 2)

    step_f32 = step_f16.astype(np.float32)
    mean9 = np.zeros(9, dtype=np.float32)
    mean9[:6] = mean_f32.astype(np.float32)

    if q is None:
        q = np.zeros((N, K), dtype=np.int64)
        for k in range(K):
            if float(step_f32[k]) > 0.0:
                q[:, k] = np.round((knobs[:, k] - float(mean9[k])) / float(step_f32[k])).astype(np.int64)
    else:
        q = np.asarray(q, dtype=np.int64).copy()
        for k in range(K):
            if float(step_f32[k]) <= 0.0:
                q[:, k] = 0

    enc = ArithEncoder()
    _code_seq(enc, q, step_f32, ar_i8, encode=True)
    return CARRIER_HDR.pack(CARRIER_MAGIC, N, K) + mean_f32.tobytes() + step_f16.tobytes() + ar_i8.tobytes() + enc.finish()


def decode_carrier_v2(blob: bytes) -> np.ndarray:
    magic, N, K = CARRIER_HDR.unpack_from(blob)
    if magic != CARRIER_MAGIC or K != 9:
        raise ValueError(f"bad OC2 header: {magic!r}, K={K}")
    o = CARRIER_HDR.size
    mean6 = np.frombuffer(blob[o : o + 4 * 6], dtype="<f4").astype(np.float32)
    o += 4 * 6
    step_f32 = np.frombuffer(blob[o : o + 2 * 9], dtype="<f2").astype(np.float32)
    o += 2 * 9
    ar_i8 = np.frombuffer(blob[o : o + 18], dtype=np.int8).reshape(9, 2)
    o += 18

    mean9 = np.zeros(9, dtype=np.float32)
    mean9[:6] = mean6
    q = _code_seq(ArithDecoder(blob[o:]), np.zeros((N, 9), dtype=np.int64), step_f32, ar_i8, encode=False)
    return mean9[None, :] + q.astype(np.float32) * step_f32[None, :]


def encode_carrier_v3(
    knobs: np.ndarray,
    mean6: np.ndarray,
    step9: np.ndarray,
    q: np.ndarray | None = None,
) -> bytes:
    N, K = knobs.shape
    assert K == 9
    mean_f32 = np.asarray(mean6[:6], dtype="<f4")
    step_f16 = np.asarray(step9, dtype="<f2")
    step_f32 = step_f16.astype(np.float32)
    mean9 = np.zeros(9, dtype=np.float32)
    mean9[:6] = mean_f32.astype(np.float32)

    if q is None:
        q = np.zeros((N, K), dtype=np.int64)
        for k in range(K):
            if float(step_f32[k]) > 0.0:
                q[:, k] = np.round((knobs[:, k] - float(mean9[k])) / float(step_f32[k])).astype(np.int64)
    else:
        q = np.asarray(q, dtype=np.int64).copy()
        for k in range(K):
            if float(step_f32[k]) <= 0.0:
                q[:, k] = 0

    coeffs = _oc3_fit_coeffs(q)
    # Grid-search optimal Rice k_shift per channel to minimize exact coded bytes
    k_shifts = np.zeros(9, dtype=np.uint8)
    for k in range(9):
        if float(step_f32[k]) <= 0.0:
            continue
        s_only = np.zeros(9, dtype=np.float32)
        s_only[k] = step_f32[k]
        best_b = 1 << 30
        best_ks = 0
        for ks in range(0, 12 if k == 0 else 8):
            k_try = np.zeros(9, dtype=np.uint8)
            k_try[k] = ks
            enc = ArithEncoder()
            _oc3_code_seq(enc, q, s_only, coeffs, k_try, encode=True)
            b = len(enc.finish())
            if b < best_b:
                best_b = b
                best_ks = ks
        k_shifts[k] = best_ks

    coeffs_flat = np.concatenate(coeffs).astype(np.int8)
    assert len(coeffs_flat) == OC3_N_COEFFS

    enc = ArithEncoder()
    _oc3_code_seq(enc, q, step_f32, coeffs, k_shifts, encode=True)
    return (
        CARRIER_HDR.pack(OC3_MAGIC, N, K)
        + mean_f32.tobytes()
        + step_f16.tobytes()
        + coeffs_flat.tobytes()
        + k_shifts.tobytes()
        + enc.finish()
    )


def decode_carrier_v3(blob: bytes) -> np.ndarray:
    magic, N, K = CARRIER_HDR.unpack_from(blob)
    if magic != OC3_MAGIC or K != 9:
        raise ValueError(f"bad OC3 header: {magic!r}, K={K}")
    o = CARRIER_HDR.size
    mean6 = np.frombuffer(blob[o : o + 4 * 6], dtype="<f4").astype(np.float32)
    o += 4 * 6
    step_f32 = np.frombuffer(blob[o : o + 2 * 9], dtype="<f2").astype(np.float32)
    o += 2 * 9
    coeffs_flat = np.frombuffer(blob[o : o + OC3_N_COEFFS], dtype=np.int8)
    o += OC3_N_COEFFS
    coeffs = []
    pos = 0
    for specs in OC3_PRED_SPECS:
        coeffs.append(coeffs_flat[pos : pos + len(specs)])
        pos += len(specs)
    k_shifts = np.frombuffer(blob[o : o + 9], dtype=np.uint8)
    o += 9

    mean9 = np.zeros(9, dtype=np.float32)
    mean9[:6] = mean6
    q = _oc3_code_seq(ArithDecoder(blob[o:]), np.zeros((N, 9), dtype=np.int64), step_f32, coeffs, k_shifts, encode=False)
    return mean9[None, :] + q.astype(np.float32) * step_f32[None, :]


def decode_carrier(blob: bytes) -> np.ndarray:
    magic = blob[:3]
    if magic == OC3_MAGIC:
        return decode_carrier_v3(blob)
    if magic == CARRIER_MAGIC:
        return decode_carrier_v2(blob)
    raise ValueError(f"unknown carrier magic: {magic!r}")
