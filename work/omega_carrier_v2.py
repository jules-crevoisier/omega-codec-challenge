#!/usr/bin/env python3
import struct
import numpy as np
from omega_render import Models, ArithEncoder, ArithDecoder, _int

MAGIC = b"OC2"
HDR = struct.Struct("<3sHB")  # magic, N, K=9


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
    return HDR.pack(MAGIC, N, K) + mean_f32.tobytes() + step_f16.tobytes() + ar_i8.tobytes() + enc.finish()


def decode_carrier_v2(blob: bytes) -> np.ndarray:
    magic, N, K = HDR.unpack_from(blob)
    if magic != MAGIC or K != 9:
        raise ValueError(f"bad OC2 header: {magic!r}, K={K}")
    o = HDR.size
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


def selftest():
    rng = np.random.default_rng(11)
    knobs = rng.normal(0.0, 0.05, size=(600, 9)).astype(np.float32)
    knobs[:, 0] -= 1.18
    knobs[:, 6:9] = 0.0
    knobs[75, 6:9] = [0.1, -0.05, 0.02]
    mean6 = knobs[:, :6].mean(axis=0).astype(np.float32)
    step9 = np.array([2e-5] + [1e-3] * 8, dtype=np.float32)
    ar = np.array([[6, 0], [5, 1], [6, -1], [4, 0], [3, 0], [3, 0], [0, 0], [0, 0], [0, 0]], dtype=np.int8)
    blob = encode_carrier_v2(knobs, mean6, step9, ar)
    rec = decode_carrier_v2(blob)
    blob2 = encode_carrier_v2(rec, mean6, step9, ar)
    assert blob == blob2, f"OC2 round-trip mismatch: {len(blob)} vs {len(blob2)}"
    # Also test step[6:9]=0 zero-bit path
    step_zero = step9.copy()
    step_zero[6:9] = 0.0
    blob_z = encode_carrier_v2(knobs, mean6, step_zero, ar)
    rec_z = decode_carrier_v2(blob_z)
    assert (rec_z[:, 6:9] == 0.0).all()
    blob_z2 = encode_carrier_v2(rec_z, mean6, step_zero, ar)
    assert blob_z == blob_z2
    print(f"omega_carrier_v2 selftest OK! 9k={len(blob)}B, 6k={len(blob_z)}B", flush=True)


if __name__ == "__main__":
    selftest()
