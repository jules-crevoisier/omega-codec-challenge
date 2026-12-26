#!/usr/bin/env python3
import struct
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

H, W, NC = (384, 512, 5)
MAGIC = b"OR1"
HDR = struct.Struct("<3sBBBBB")  # magic, width, hk, pw_groups, use_norm, nd

PROB_BITS = 12
ONE = 1 << PROB_BITS
MASK64 = 0xFFFFFFFFFFFFFFFF


class Bit:
    __slots__ = ("n0", "n1")
    LIMIT = 1023

    def __init__(self):
        self.n0 = 0
        self.n1 = 0

    def p0(self):
        p = ((2 * self.n0 + 1) << PROB_BITS) // (2 * (self.n0 + self.n1) + 2)
        return min(max(p, 8), ONE - 8)

    def update(self, bit):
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


class Block(nn.Module):
    def __init__(self, width: int, dilation: int, pw_groups: int = 1, use_norm: bool = False):
        super().__init__()
        self.dw = nn.Conv2d(width, width, 3, padding=dilation, dilation=dilation, groups=width)
        self.pw = nn.Conv2d(width, width, 1, groups=pw_groups)
        self.norm = nn.GroupNorm(max(1, width // 8), width) if use_norm else None
        if not use_norm:
            nn.init.zeros_(self.pw.bias)
            nn.init.normal_(self.pw.weight, std=0.05)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        r = self.pw(self.dw(x))
        if self.norm is not None:
            r = self.norm(r)
        return x + F.gelu(r)


class OmegaRenderer(nn.Module):
    def __init__(self, width: int = 24, dilations=(1, 2, 4), hk: int = 3, pw_groups: int = 1, use_norm: bool = False):
        super().__init__()
        self.width = int(width)
        self.dilations = tuple(int(d) for d in dilations)
        self.hk = int(hk)
        self.pw_groups = int(pw_groups)
        self.use_norm = bool(use_norm)

        self.mix = nn.Conv2d(NC + 4, self.width, 1)
        self.blocks = nn.ModuleList([
            Block(self.width, d, pw_groups=self.pw_groups, use_norm=self.use_norm)
            for d in self.dilations
        ])
        self.head = nn.Conv2d(self.width, 3, self.hk, padding=self.hk // 2)
        yy, xx = torch.meshgrid(
            torch.linspace(-1.0, 1.0, H),
            torch.linspace(-1.0, 1.0, W),
            indexing="ij",
        )
        self.register_buffer("coords", torch.stack([xx, yy, xx.square(), yy.square()])[None], persistent=False)

    def forward(self, tokens: torch.Tensor, index=None, *, y0: int = 0, x0: int = 0) -> torch.Tensor:
        b, h, w = tokens.shape
        coords = self.coords[:, :, y0:y0 + h, x0:x0 + w].expand(b, -1, -1, -1)
        oh = F.one_hot(tokens, NC).permute(0, 3, 1, 2).to(coords.dtype)
        x = self.mix(torch.cat([oh, coords], dim=1))
        for block in self.blocks:
            x = block(x)
        return torch.sigmoid(self.head(F.gelu(x))) * 255.0


def shapes_of(model: OmegaRenderer):
    return [(name, tuple(p.shape)) for name, p in model.named_parameters()]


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


def _kind(name: str) -> str:
    parts = name.split(".")
    return parts[-2] + "." + parts[-1] if parts[0] == "blocks" else name


def _pass(c, shapes, q):
    enc = q is not None
    m = Models()
    out = {}
    for name, shape in shapes:
        kind = _kind(name)
        rows = shape[0] if len(shape) > 1 else 1
        cols = int(np.prod(shape)) // rows
        vals = q[name].reshape(rows, cols).astype(np.int64) if enc else np.zeros((rows, cols), np.int64)
        for r in range(rows):
            acc = 1.0
            prev_zero = 0
            for j in range(cols):
                ctx = (kind, prev_zero, min(int(acc * 2).bit_length(), 8))
                v = _int(c, m, ctx, int(vals[r, j]) if enc else 0)
                vals[r, j] = v
                prev_zero = 1 if v == 0 else 0
                acc = acc * 0.75 + abs(v) * 0.25
        out[name] = vals.reshape(shape)
    return out


def encode_renderer(model: OmegaRenderer, steps: np.ndarray, q_dict: dict | None = None) -> bytes:
    shapes = shapes_of(model)
    steps_f16 = np.asarray(steps, dtype="<f2")
    steps_f32 = steps_f16.astype(np.float32)
    if q_dict is None:
        q_dict = {}
        with torch.no_grad():
            for i, (name, p) in enumerate(model.named_parameters()):
                s = float(steps_f32[i])
                if s > 0:
                    q_dict[name] = np.round(p.detach().cpu().numpy() / s).astype(np.int64)
                else:
                    q_dict[name] = np.zeros(p.shape, dtype=np.int64)
    enc = ArithEncoder()
    _pass(enc, shapes, q_dict)
    header = HDR.pack(MAGIC, model.width, model.hk, model.pw_groups, int(model.use_norm), len(model.dilations))
    return header + bytes(model.dilations) + steps_f16.tobytes() + enc.finish()


def decode_renderer(blob: bytes) -> OmegaRenderer:
    magic, width, hk, pw_groups, use_norm, nd = HDR.unpack_from(blob)
    if magic != MAGIC:
        raise ValueError(f"bad OmegaRenderer magic: {magic!r}")
    o = HDR.size
    dils = tuple(blob[o:o + nd])
    o += nd
    model = OmegaRenderer(width=width, dilations=dils, hk=hk, pw_groups=pw_groups, use_norm=bool(use_norm))
    shapes = shapes_of(model)
    n_steps = len(shapes)
    steps = np.frombuffer(blob[o:o + 2 * n_steps], dtype="<f2").astype(np.float32)
    o += 2 * n_steps
    q = _pass(ArithDecoder(blob[o:]), shapes, None)
    state = {
        name: torch.from_numpy(q[name].astype(np.float32) * steps[i])
        for i, (name, _) in enumerate(shapes)
    }
    model.load_state_dict(state, strict=True)
    return model.eval()


def selftest():
    m = OmegaRenderer(width=24, dilations=(1, 2, 4), hk=3, pw_groups=1, use_norm=False).eval()
    steps = np.array([max(float(p.detach().abs().max()) / 24.0, 1e-4) for _, p in m.named_parameters()], dtype=np.float32)
    blob = encode_renderer(m, steps)
    m2 = decode_renderer(blob)
    for (n1, p1), (n2, p2) in zip(m.named_parameters(), m2.named_parameters()):
        assert n1 == n2
    blob2 = encode_renderer(m2, steps)
    assert blob == blob2, f"Round-trip mismatch: {len(blob)} vs {len(blob2)}"
    tok = torch.randint(0, 5, (2, 192, 256))
    y_full = m2(tok, y0=10, x0=20)
    assert y_full.shape == (2, 3, 192, 256)
    print(f"omega_render selftest OK! blob={len(blob)} bytes, params={sum(p.numel() for p in m.parameters())}")


if __name__ == "__main__":
    selftest()
