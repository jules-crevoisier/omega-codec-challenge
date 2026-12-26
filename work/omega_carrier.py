#!/usr/bin/env python3
import struct
import numpy as np
from omega_render import Models, ArithEncoder, ArithDecoder, _int

MAGIC = b"OC1"
HDR = struct.Struct("<3sHB")  # magic, N, K


def _code_seq(c, q: np.ndarray, rho: np.ndarray, encode: bool) -> np.ndarray:
    N, K = q.shape
    m = Models()
    out = q.copy() if encode else np.zeros((N, K), dtype=np.int64)
    for k in range(K):
        rk = int(rho[k])
        acc = 1.0
        prev_zero = 0
        for t in range(N):
            pred = (rk * int(out[t - 1, k])) >> 3 if t > 0 else 0
            ctx = ("k", k, prev_zero, min(int(acc * 2).bit_length(), 8))
            if encode:
                res = int(out[t, k]) - pred
                _int(c, m, ctx, res)
            else:
                res = _int(c, m, ctx, 0)
                out[t, k] = pred + res
            prev_zero = 1 if res == 0 else 0
            acc = acc * 0.75 + abs(res) * 0.25
    return out


def encode_carrier(knobs: np.ndarray, mean: np.ndarray, step: np.ndarray, rho: np.ndarray, q: np.ndarray | None = None) -> bytes:
    N, K = knobs.shape
    mean_f32 = np.asarray(mean, dtype="<f4")
    step_f16 = np.asarray(step, dtype="<f2")
    rho_i8 = np.clip(np.asarray(rho, dtype=np.int8), -8, 8)
    if q is None:
        step_f32 = step_f16.astype(np.float32)
        q = np.zeros((N, K), dtype=np.int64)
        for k in range(K):
            if step_f32[k] > 0:
                q[:, k] = np.round((knobs[:, k] - float(mean_f32[k])) / float(step_f32[k])).astype(np.int64)
    enc = ArithEncoder()
    _code_seq(enc, q, rho_i8, encode=True)
    return HDR.pack(MAGIC, N, K) + mean_f32.tobytes() + step_f16.tobytes() + rho_i8.tobytes() + enc.finish()


def decode_carrier(blob: bytes) -> np.ndarray:
    magic, N, K = HDR.unpack_from(blob)
    if magic != MAGIC:
        raise ValueError(f"bad OmegaCarrier magic: {magic!r}")
    o = HDR.size
    mean = np.frombuffer(blob[o:o + 4 * K], dtype="<f4").astype(np.float32)
    o += 4 * K
    step = np.frombuffer(blob[o:o + 2 * K], dtype="<f2").astype(np.float32)
    o += 2 * K
    rho = np.frombuffer(blob[o:o + K], dtype=np.int8)
    o += K
    q = _code_seq(ArithDecoder(blob[o:]), np.zeros((N, K), dtype=np.int64), rho, encode=False)
    return mean[None, :] + q.astype(np.float32) * step[None, :]


def selftest():
    rng = np.random.default_rng(7)
    knobs = rng.normal(0.0, 0.1, size=(600, 9)).astype(np.float32)
    knobs[:, 0] -= 1.1
    mean = knobs.mean(axis=0).astype(np.float32)
    step = np.array([2e-5] + [2e-3] * 8, dtype=np.float32)
    rho = np.array([6, 4, 6, 4, 2, 2, 0, 0, 0], dtype=np.int8)
    blob = encode_carrier(knobs, mean, step, rho)
    rec = decode_carrier(blob)
    blob2 = encode_carrier(rec, mean, step, rho)
    assert blob == blob2, f"Carrier round-trip mismatch: {len(blob)} vs {len(blob2)}"
    print(f"omega_carrier selftest OK! blob={len(blob)} bytes")


if __name__ == "__main__":
    selftest()
