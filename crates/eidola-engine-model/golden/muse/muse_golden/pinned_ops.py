"""The released model code's unspecified operations, pinned to the engine's rules.

Transformers' `muse_glimmer` modelling code (v5.27.1) states most of its
rounding points itself: which tensors are BF16, where a norm casts, the four
BF16 steps of the logit soft cap. What it leaves to PyTorch, the C library or a
kernel is replaced here, in the namespaces the model code reads it from, with
the rule `eidola-engine-model` fixes. The model code itself is not touched.
With these installed its output is a function of the tokens alone, and the Rust
forward reproduces it bit for bit.

| Operation | Rule |
|---|---|
| `F.linear` (BF16) | f32 dot products in the pinned order (16 interleaved partial sums, a halving tree, the tail); the result rounded once to BF16 |
| `Tensor.mean` (float, over one dim) | f32 in the pinned order, divided by the count |
| `torch.rsqrt`, `torch.pow(x, -0.5)` | `1 / sqrt(x)`, two correctly rounded f32 operations (PyTorch's square root runs through MKL on x86, which is not correctly rounded and differs by CPU) |
| `Tensor.pow(2)` | `x * x` |
| `torch.sigmoid`, `F.silu`, `torch.tanh` | f64 from `det_exp`, rounded to f32, then to the input dtype |
| `Tensor.cos`, `Tensor.sin` | `det_sin_cos` of the f32 argument in f64, rounded to f32 |
| `scalar ** tensor` (the RoPE frequencies) | `det_exp(e * det_ln(base))`, rounded to f32 |
| `eager_attention_forward` | per query and head, over the keys its mask allows in ascending position: scores are pinned-order dots times the scale; minus their maximum, `exp`, normaliser summed left to right, output `sum (w / sum w) * v`; rounded once to BF16 |

`check_environment()` refuses to run when a package that would replace the
model code's own PyTorch paths is importable. `self_test()`, run by
`install()`, checks the pinned square roots and the scaling against exact
references, and that PyTorch's products of a BF16 tensor and a Python scalar
are what the forward takes them for, and refuses to run on a mismatch.
"""

from __future__ import annotations

import functools
import importlib.util
import itertools
import math
import os
import struct
from concurrent.futures import ThreadPoolExecutor

import torch
import torch.nn.functional as F

F32, F64, BF16 = torch.float32, torch.float64, torch.bfloat16

_native = {
    "mean": torch.Tensor.mean,
    "sqrt": torch.sqrt,
    "pow": torch.Tensor.pow,
}


def _f64_bits(bits: int) -> float:
    return struct.unpack("<d", struct.pack("<Q", bits))[0]


_EXP_COEFFS = [
    0x3FF0000000000000, 0x3FF0000000000000, 0x3FE0000000000000, 0x3FC5555555555555,
    0x3FA5555555555555, 0x3F81111111111111, 0x3F56C16C16C16C17, 0x3F2A01A01A01A01A,
    0x3EFA01A01A01A01A, 0x3EC71DE3A556C734, 0x3E927E4FB7789F5C, 0x3E5AE64567F544E4,
    0x3E21EED8EFF8D898, 0x3DE6124613A86D09,
]  # fmt: skip


def det_exp(x: torch.Tensor) -> torch.Tensor:
    """`e^x` in f64 from correctly rounded + - * only (the engine's `det_exp`)."""
    x = x.to(F64)
    inv_ln2, ln2_hi, ln2_lo = (_f64_bits(b) for b in (0x3FF71547652B82FE, 0x3FE62E42FEE00000, 0x3DEA39EF35793C76))
    tiny = x < -708.0
    xs = torch.where(tiny, torch.zeros_like(x), x)
    t = xs * inv_ln2
    n = torch.copysign(torch.floor(t.abs() + 0.5), t)
    r = (xs - n * ln2_hi) - n * ln2_lo
    p = torch.full_like(r, _f64_bits(_EXP_COEFFS[13]))
    for c in reversed(_EXP_COEFFS[:13]):
        p = p * r + _f64_bits(c)
    out = scale_pow2(p, n.to(torch.int64))
    out = torch.where(tiny, torch.zeros_like(out), out)
    return torch.where(x > 709.782712893384, torch.full_like(out, torch.inf), out)


def _pow2(e: torch.Tensor) -> torch.Tensor:
    """2^e as f64 from its bits, e in [-1022, 1023]."""
    return ((e + 1023) << 52).view(F64)


def scale_pow2(p: torch.Tensor, n: torch.Tensor) -> torch.Tensor:
    """`p · 2^n` for n in [-1022, 1024], as the engine's `det_exp` scales."""
    n = n.clamp(-1022, 1024)
    hi = n.clamp(max=1023)
    return p * _pow2(hi) * _pow2(n - hi)


LN2_HI = _f64_bits(0x3FE62E42FEE00000)
LN2_LO = _f64_bits(0x3DEA39EF35793C76)
SQRT2 = 1.4142135623730951


def det_ln(x: torch.Tensor) -> torch.Tensor:
    """Natural log of a positive normal f64, from + - * / alone."""
    x = x.to(F64)
    bits = x.view(torch.int64)
    e = ((bits >> 52) & 0x7FF) - 1023
    m = ((bits & 0x000FFFFFFFFFFFFF) | 0x3FF0000000000000).view(F64)
    big = m > SQRT2
    m = torch.where(big, m * 0.5, m)
    e = (e + big.to(torch.int64)).to(F64)
    s = (m - 1.0) / (m + 1.0)
    z = s * s
    p = torch.full_like(z, 1.0 / 23.0)
    for k in range(10, -1, -1):
        p = p * z + 1.0 / (2 * k + 1)
    return e * LN2_HI + (2.0 * s * p + e * LN2_LO)


_INV_PIO2 = _f64_bits(0x3FE45F306DC9C883)
_PIO2 = (_f64_bits(0x3FF921FB54400000), _f64_bits(0x3DD0B4611A600000), _f64_bits(0x3BA3198A2E000000))
_SIN = [_f64_bits(b) for b in (0xBFC5555555555549, 0x3F8111111110F8A6, 0xBF2A01A019C161D5,
                               0x3EC71DE357B1FE7D, 0xBE5AE5E68A2B9CEB, 0x3DE5D93A5ACFD57C)]  # fmt: skip
_COS = [_f64_bits(b) for b in (0x3FA555555555554C, 0xBF56C16C16C15177, 0x3EFA01A019CB1590,
                               0xBE927E4F809C52AD, 0x3E21EE9EBDB4B1C4, 0xBDA8FAE9BE8838D4)]  # fmt: skip


def det_sin_cos(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """sin and cos of an f64 up to about 1.6e6 in magnitude, from + - * alone."""
    x = x.to(F64)
    assert bool((x.abs() < 1.6e6).all()), "det_sin_cos argument out of range"
    t = x * _INV_PIO2
    n = torch.copysign(torch.floor(t.abs() + 0.5), t)
    r = ((x - n * _PIO2[0]) - n * _PIO2[1]) - n * _PIO2[2]
    z = r * r
    ps = torch.full_like(z, _SIN[5])
    pc = torch.full_like(z, _COS[5])
    for k in range(4, -1, -1):
        ps = ps * z + _SIN[k]
        pc = pc * z + _COS[k]
    sin = r + (r * z) * ps
    cos = (1.0 - 0.5 * z) + (z * z) * pc
    q = n.to(torch.int64) % 4
    s = torch.where(q == 0, sin, torch.where(q == 1, cos, torch.where(q == 2, -sin, -cos)))
    c = torch.where(q == 0, cos, torch.where(q == 1, -sin, torch.where(q == 2, -cos, sin)))
    return s, c


def _pinned(d, shape, terms):
    full = d // 16 * 16
    acc = torch.zeros(*shape, 16, dtype=F32)
    for lo in range(0, full, 16):
        acc = acc + terms(lo, lo + 16)
    w = 8
    while w:
        acc = acc[..., :w] + acc[..., w : 2 * w]
        w //= 2
    tail = torch.zeros(shape, dtype=F32)
    if full < d:
        rest = terms(full, d)
        for j in range(d - full):
            tail = tail + rest[..., j]
    return acc[..., 0] + tail


def pinned_sum(x: torch.Tensor) -> torch.Tensor:
    """f32 sum over the last dim in the engine's order."""
    x = x.to(F32)
    return _pinned(x.size(-1), x.shape[:-1], lambda lo, hi: x[..., lo:hi])


def pinned_dot(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """f32 dot product over the last dim (broadcasting), in the pinned order."""
    a, b = a.to(F32), b.to(F32)
    shape = torch.broadcast_shapes(a.shape[:-1], b.shape[:-1])
    return _pinned(a.size(-1), shape, lambda lo, hi: a[..., lo:hi] * b[..., lo:hi])


def exp32(x: torch.Tensor) -> torch.Tensor:
    return det_exp(x).to(F32)


def _float_out(v: torch.Tensor, like: torch.Tensor) -> torch.Tensor:
    """An f32 result, then the input's dtype (one more rounding for BF16)."""
    return v.to(F32).to(like.dtype)


def _in_parts(f):
    """An element-wise function a part at a time: over the logits of a long
    sequence, the f64 intermediates would not fit in memory."""

    @functools.wraps(f)
    def whole(x, *args, **kwargs):
        flat = x.reshape(-1)
        parts = [f(part, *args, **kwargs) for part in flat.split(1 << 23)]
        return torch.cat(parts).view(x.shape) if len(parts) > 1 else f(x, *args, **kwargs)

    return whole


@_in_parts
def sigmoid(self):
    d = 1.0 + det_exp(-self.to(F64))
    return _float_out(torch.ones_like(d) / d, self)


@_in_parts
def silu(x, inplace=False):
    assert not inplace
    x64 = x.to(F64)
    return _float_out(x64 / (1.0 + det_exp(-x64)), x)


@_in_parts
def tanh(x):
    """`(1 - e) / (1 + e)` with `e = exp(-2|x|)`, and `x`'s sign; `x` itself
    under 2^-12, where that is its rounded value."""
    x64 = x.to(F64)
    e = det_exp(-2.0 * x64.abs())
    y = torch.copysign((1.0 - e) / (1.0 + e), x64)
    return _float_out(torch.where(x64.abs() < 2.0**-12, x64, y), x)


def sqrt32(x: torch.Tensor) -> torch.Tensor:
    """Correctly rounded f32 square root. The f64 candidate, rounded to f32,
    is moved one ulp at a time until `x` lies strictly between the squares of
    the midpoints to its neighbours: a midpoint has 25 significant bits, so its
    square is exact in f64, and an f32 never equals one."""
    assert x.dtype == F32
    pos = (x > 0) & (x < torch.inf)
    x64 = torch.where(pos, x, torch.ones_like(x)).to(F64)
    y = _native["sqrt"](x64).to(F32)
    zero, inf = torch.zeros_like(y), torch.full_like(y, torch.inf)
    for _ in range(8):
        y64 = y.to(F64)
        lo = (y64 + torch.nextafter(y, zero).to(F64)) * 0.5
        hi = (y64 + torch.nextafter(y, inf).to(F64)) * 0.5
        down, up = x64 < lo * lo, x64 > hi * hi
        if not bool((down | up).any()):
            special = torch.where((x == 0) | (x == torch.inf), x, torch.full_like(x, torch.nan))
            return torch.where(pos, y, special)
        y = torch.where(down, torch.nextafter(y, zero), torch.where(up, torch.nextafter(y, inf), y))
    raise AssertionError("sqrt32 did not converge")


def rsqrt(x):
    assert x.dtype == F32
    return torch.ones_like(x) / sqrt32(x)


def power(x, exponent):
    if not x.is_floating_point():
        return _native["pow"](x, exponent)
    if exponent == 2:
        return x * x
    assert exponent == -0.5, "a power the pins do not cover"
    return rsqrt(x)


def tensor_cos(self):
    assert self.dtype == F32
    return det_sin_cos(self)[1].to(F32)


def tensor_sin(self):
    assert self.dtype == F32
    return det_sin_cos(self)[0].to(F32)


def pow32(base: float, exponent: torch.Tensor) -> torch.Tensor:
    ln_base = det_ln(torch.tensor(float(base), dtype=F64))
    return det_exp(exponent.to(F64) * ln_base).to(F32)


def tensor_rpow(self, base):
    assert self.dtype == F32 and isinstance(base, (int, float))
    return pow32(base, self)


def tensor_mean(self, dim, keepdim=False):
    assert self.dtype == F32
    v = pinned_sum(self.movedim(dim, -1)) / self.size(dim)
    return v.unsqueeze(dim) if keepdim else v


# Rows handled per pass by `linear`, to bound the [rows, out, 16] working set.
_LINEAR_ELEMENTS = 1 << 22


def linear(x: torch.Tensor, weight: torch.Tensor, bias=None) -> torch.Tensor:
    assert bias is None
    assert x.dtype == weight.dtype and x.dtype in (F32, BF16), (x.dtype, weight.dtype)
    k = x.size(-1)
    xs, w = x.reshape(-1, k).float(), weight.float()
    out = torch.empty(xs.size(0), w.size(0), dtype=F32)
    step = max(1, _LINEAR_ELEMENTS // w.size(0))
    for m0 in range(0, xs.size(0), step):
        out[m0 : m0 + step] = pinned_dot(xs[m0 : m0 + step, None, :], w[None, :, :])
    return out.to(x.dtype).view(*x.shape[:-1], w.size(0))


def eager_attention_forward(module, query, key, value, attention_mask, scaling, dropout=0.0, **kwargs):
    """[B, H, Lq, D] queries over [B, KVH, Lk, D] keys and values, each query
    over the keys its additive mask leaves at zero; output [B, Lq, H, D]."""
    b, h, lq, d = query.shape
    lk = key.size(2)
    rep = h // key.size(1)
    assert attention_mask is not None and attention_mask.dtype != torch.bool
    allowed = (attention_mask == 0).expand(b, h, lq, lk)
    causal = torch.arange(lk)[None, :] <= (lk - lq + torch.arange(lq))[:, None]
    assert bool((allowed <= causal).all()), "a mask reaches past the query"
    out = attention_core(query, key.repeat_interleave(rep, 1), value.repeat_interleave(rep, 1), allowed, scaling)
    return out.transpose(1, 2).contiguous(), None


# One tile of a product: input rows by output columns. Tiles only divide the
# work: every output is its own pinned-order sum.
_TILE_ROWS, _TILE_COLS = 8, 256


@torch.jit.script
def _reduce(acc: torch.Tensor, tail: torch.Tensor) -> torch.Tensor:
    """The halving tree over 16 partial sums, plus the tail."""
    w = 8
    while w > 0:
        acc = acc[:w] + acc[w : 2 * w]
        w = w // 2
    return acc[0] + tail


# The kernels are TorchScript so that threads run them without Python's lock.
@torch.jit.script
def sum_blocks(terms: torch.Tensor) -> torch.Tensor:
    """`pinned_sum` over the first dimension of [d, M, N]."""
    d, m, n = terms.shape
    acc, tail = torch.zeros(16, m, n), torch.zeros(m, n)
    full = d // 16 * 16
    for lo in range(0, full, 16):
        acc.add_(terms[lo : lo + 16])
    for j in range(full, d):
        tail.add_(terms[j])
    return _reduce(acc, tail)


@torch.jit.script
def dot_columns(a: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """`pinned_dot` over the first dimension of [K, M] and [K, N]."""
    k, m, n = a.size(0), a.size(1), w.size(1)
    assert k % 16 == 0
    acc, buf = torch.zeros(16, m, n), torch.empty(16, m, n)
    for lo in range(0, k, 16):
        torch.mul(a[lo : lo + 16].unsqueeze(2), w[lo : lo + 16].unsqueeze(1), out=buf)
        acc.add_(buf)
    return _reduce(acc, torch.zeros(m, n))


def _threaded(f, items) -> None:
    """`f` of every item, over a thread for each core, each PyTorch call on
    its own thread alone."""
    threads = torch.get_num_threads()
    with ThreadPoolExecutor(os.cpu_count(), initializer=torch.set_num_threads, initargs=(1,)) as pool:
        list(pool.map(f, items))
    torch.set_num_threads(threads)


def tiled(rows: int, cols: int, column, tile) -> torch.Tensor:
    """[rows, cols] f32, `tile(row slice, column(column slice))` at a time,
    over a thread for each core."""
    out = torch.empty(rows, cols, dtype=F32)

    def run(lo: int) -> None:
        c = slice(lo, min(lo + _TILE_COLS, cols))
        held = column(c)
        for r in range(0, rows, _TILE_ROWS):
            r = slice(r, min(r + _TILE_ROWS, rows))
            out[r, c] = tile(r, held)

    _threaded(run, range(0, cols, _TILE_COLS))
    return out


@torch.jit.script
def _weighted_sum(e: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """`sum_j (e_j / sum e) * v_j` over `e` [Lk, Lq] and `v` [Lk, D], in
    ascending `j`: [Lq, D]."""
    lk, lq = e.shape
    den = torch.zeros(lq)
    for j in range(lk):
        den.add_(e[j])
    acc = torch.zeros(lq, v.size(1))
    for j in range(lk):
        acc.add_((e[j] / den).unsqueeze(1) * v[j].unsqueeze(0))
    return acc


def attention_core(q, k, v, allowed, scaling):
    """[..., Lq, D] over [..., Lk, D] under a boolean mask [..., Lq, Lk]."""
    scale = torch.tensor(scaling, dtype=F32)
    out = torch.empty(q.shape, dtype=q.dtype)
    lead = list(itertools.product(*map(range, q.shape[:-2])))
    rows = range(0, q.size(-2), 128)

    def run(item) -> None:
        h, lo = item
        r = slice(lo, lo + 128)
        qf, kf = (t.float().t().contiguous() for t in (q[h][r], k[h]))
        s = torch.cat([dot_columns(qf[:, i : i + 8].contiguous(), kf) for i in range(0, qf.size(1), 8)]) * scale
        # A hidden key's weight is +0, and adding its zeros changes no sum.
        s = torch.where(allowed[h][r], s, torch.full_like(s, -torch.inf))
        e = exp32(s - s.amax(-1, keepdim=True)).t().contiguous()
        out[h][r] = _weighted_sum(e, v[h].float()).to(q.dtype)

    _threaded(run, list(itertools.product(lead, rows)))
    return out


def _f32(v: float) -> float:
    return struct.unpack("<f", struct.pack("<f", v))[0]


def _sqrt_cases() -> torch.Tensor:
    """f32 inputs whose square roots lie nearest a rounding boundary, with
    subnormals, binade edges and random bit patterns."""
    g = torch.Generator().manual_seed(0)
    y = torch.randint(0x00800000, 0x5F7FFFFF, (40000,), generator=g, dtype=torch.int32).view(F32)
    mid = (y.to(F64) + torch.nextafter(y, torch.full_like(y, torch.inf)).to(F64)) * 0.5
    near = (mid * mid).to(F32)
    near = near[torch.isfinite(near) & (near > 0)]
    up, down = torch.full_like(near, torch.inf), torch.zeros_like(near)
    edges = torch.tensor([2.0**e for e in range(-149, 128)], dtype=F32)
    squares = torch.arange(1, 4097, dtype=F32) ** 2
    rand = torch.randint(1, 0x7F800000, (40000,), generator=g, dtype=torch.int32).view(F32)
    sub = torch.randint(1, 0x00800000, (4000,), generator=g, dtype=torch.int32).view(F32)
    around = torch.cat([edges, squares])
    x = torch.cat([near, torch.nextafter(near, up), torch.nextafter(near, down), around,
                   torch.nextafter(around, around * 2), torch.nextafter(around, around * 0), rand, sub,
                   torch.tensor([torch.finfo(F32).max, torch.finfo(F32).tiny])])
    return x[(x > 0) & (x < torch.inf)]


def _every_bf16() -> torch.Tensor:
    x = torch.arange(-(1 << 15), 1 << 15, dtype=torch.int32).to(torch.int16).view(BF16)
    return x[torch.isfinite(x)]


def self_test() -> None:
    """Refuse to run unless the pinned square roots and the `det_exp` scaling
    equal exact references here, and `BF16 tensor * scalar` and `/ scalar`
    round the f32 result once, the scalar rounded to f32 first."""
    x = _sqrt_cases()
    ref = [_f32(math.sqrt(v)) for v in x.tolist()]  # f64 then f32: innocuous double rounding
    bad = sum(a != b for a, b in zip(sqrt32(x).tolist(), ref))
    assert bad == 0, f"sqrt: {bad} of {len(ref)} not correctly rounded"
    inv = [_f32(1.0 / r) for r in ref]
    bad = sum(a != b for a, b in zip(rsqrt(x).tolist(), inv))
    assert bad == 0, f"rsqrt: {bad} of {len(inv)} differ from 1 / sqrt"
    g = torch.Generator().manual_seed(2)
    p = torch.rand(20000, generator=g, dtype=F64) * 0.5 + 0.5
    n = torch.randint(-1022, 1025, (20000,), generator=g)
    want = [math.ldexp(a, k) for a, k in zip(p.tolist(), n.tolist())]
    bad = sum(a != b for a, b in zip(scale_pow2(p, n).tolist(), want))
    assert bad == 0, f"scale_pow2: {bad} differ from ldexp"
    v = _every_bf16()
    for c in (3.87, 0.19611613513818404, 20.0):
        s = torch.full((v.numel(),), c, dtype=F32)
        assert torch.equal(v * c, (v.float() * s).to(BF16)), f"BF16 * {c} rounds otherwise here"
        assert torch.equal(v / c, (v.float() / s).to(BF16)), f"BF16 / {c} rounds otherwise here"
    t = tanh(v.float())
    err = (t.to(F64) - v.to(F64).tanh()).abs()
    assert bool((err <= 1e-7).all()) and torch.equal(torch.signbit(t), torch.signbit(v)), "tanh"
    small = v[v.abs() < 2.0**-11]
    assert torch.equal(tanh(small.float()).to(BF16), small.to(F64).tanh().to(F32).to(BF16)), "tanh of a small value"


def check_environment() -> None:
    for name in ("kernels", "flash_attn"):
        if importlib.util.find_spec(name) is not None:
            raise SystemExit(f"{name} is importable: it would replace the model code's own PyTorch paths")


def install() -> None:
    """Pin the operations listed in the module docstring, process-wide. Call
    before building a model: RoPE frequencies are computed at construction."""
    check_environment()
    self_test()
    from transformers.models.muse_glimmer import modeling_muse_glimmer as mg

    F.linear = linear
    F.silu = silu
    torch.sigmoid = sigmoid
    torch.tanh = tanh
    torch.rsqrt = rsqrt
    torch.pow = power
    torch.Tensor.pow = power
    torch.Tensor.__pow__ = power
    torch.Tensor.mean = tensor_mean
    torch.Tensor.cos = tensor_cos
    torch.Tensor.sin = tensor_sin
    torch.Tensor.__rpow__ = tensor_rpow
    mg.eager_attention_forward = eager_attention_forward
