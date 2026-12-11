"""The released model code's unspecified operations, pinned to the engine's rules.

Transformers' `qwen4_moe` modelling code (v5.26.0) states most of its rounding
points itself: which tensors are BF16, where a norm casts, that the router's
softmax is f32 and its weights BF16. What it leaves to PyTorch, the C library
or a kernel is replaced here, in the namespaces the model code reads it from,
with the rule `eidola-engine-model` fixes. The model code itself is not
touched. With these installed its output is a function of the tokens alone,
and the Rust forward reproduces it bit for bit.

| Operation | Rule |
|---|---|
| `F.linear` (BF16) | f32 dot products in the pinned order (16 interleaved partial sums, a halving tree, the tail); the result rounded once to BF16 |
| `torch.matmul` (f32; the indexer's scores) | each output a pinned-order f32 dot product |
| the hub FP8 kernel's `matmul_batched` (the routed experts) | per row, the expert's weights: per token and 128 columns `s = amax / 448`, codes `e4m3(x / s)` nearest-even and saturating (a NaN gives +0); each 128-term block dot exact, rounded once to f32; blocks ascending as `acc + (dot · s) · w_scale` in f32; BF16 out |
| `F.conv1d` (depthwise, any dilation) | per channel the products in tap order, oldest first, summed left to right in f32; rounded once to the input dtype |
| `Tensor.sum`, `Tensor.mean` (float, over one dim) | f32 in the pinned order; a mean divides that sum by the count |
| `F.softmax` (the router) | f32: the maximum subtracted, `exp`, the normaliser in the pinned order, each term divided by it |
| `torch.topk`, `select_topk_indices` | the largest values, ties to the lower index (a stable descending sort) |
| `torch.sqrt`, `Tensor.sqrt` (f32; BF16 through f32) | correctly rounded: an f64 candidate corrected by exact comparison with the squared midpoints to its f32 neighbours. PyTorch's own runs through MKL on x86, which is not correctly rounded and differs by CPU |
| `torch.rsqrt`, `Tensor.rsqrt` | `1 / sqrt(x)`, two correctly rounded f32 operations |
| `Tensor.pow`, `Tensor.__pow__` (float) | the exponent 2 only, as `x · x` |
| `Tensor.exp`, `sigmoid`, `F.silu`, `F.softplus` | f64 from `det_exp` / `det_ln`, rounded to f32 (then to the input dtype); softplus is `x` above 20 |
| `Tensor.cos`, `Tensor.sin` | `det_sin_cos` of the f32 argument in f64, rounded to f32 |
| `scalar ** tensor` (the RoPE frequencies) | `det_exp(e · det_ln(base))`, rounded to f32 |
| `eager_attention_forward` | per query and head, over the keys its mask allows (the indexer's selection) in ascending position: scores are pinned-order dots times the scale; minus their maximum, `exp`, normaliser summed left to right, output `Σ (w / Σw) · v`; rounded once to BF16 |
| `torch_chunk_gated_delta_rule` | replaced by the model code's own `torch_recurrent_gated_delta_rule`, so every token, prefill included, runs the token recurrence |

`det_exp` scales by powers of two built from their bits, as the engine does,
not through `torch.ldexp` (a multiplication by `pow(2, n)`).

`check_environment()` refuses to run when a package that would replace the
model code's own PyTorch paths (FLA, the hub `kernels`, `causal_conv1d`) is
importable. `self_test()`, run by `install()`, checks the pinned square roots
and the scaling against exact references, and the Python float powers the
model code computes its scales with, and refuses to run on a mismatch.
"""

from __future__ import annotations

import importlib.util
import math
import struct

import torch
import torch.nn.functional as F

F32, F64, BF16 = torch.float32, torch.float64, torch.bfloat16

_native = {
    "sum": torch.Tensor.sum,
    "mean": torch.Tensor.mean,
    "exp": torch.Tensor.exp,
    "sigmoid": torch.Tensor.sigmoid,
    "cos": torch.Tensor.cos,
    "sin": torch.Tensor.sin,
    "sqrt": torch.sqrt,
    "pow": torch.Tensor.pow,
    "linear": F.linear,
    "conv1d": F.conv1d,
    "matmul": torch.matmul,
    "topk": torch.topk,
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


def tensor_exp(self):
    assert self.is_floating_point()
    return _float_out(det_exp(self), self)


def sigmoid(self):
    d = 1.0 + det_exp(-self.to(F64))
    return _float_out(torch.ones_like(d) / d, self)


def silu(x, inplace=False):
    assert not inplace
    x64 = x.to(F64)
    return _float_out(x64 / (1.0 + det_exp(-x64)), x)


def softplus(x, beta=1.0, threshold=20.0):
    assert beta == 1.0 and threshold == 20.0 and x.dtype == F32
    e = det_exp(x)
    small = e < 2.0**-20
    big = det_ln(torch.where(small, torch.ones_like(e), 1.0 + e))
    v = torch.where(small, e - 0.5 * e * e, big).to(F32)
    return torch.where(x > 20.0, x, v)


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


def sqrt(x):
    if x.dtype == BF16:
        return sqrt32(x.to(F32)).to(BF16)
    return sqrt32(x)


def rsqrt(x):
    return torch.ones_like(x) / sqrt32(x)


def tensor_pow(self, exponent):
    if not self.is_floating_point():
        return _native["pow"](self, exponent)
    assert isinstance(exponent, (int, float)) and exponent == 2, "a power the pins do not cover"
    return self * self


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


def _reduce(x, args, kwargs, mean, native):
    dim = args[0] if args else kwargs.get("dim")
    if not x.is_floating_point():
        return native(x, *args, **kwargs)
    keepdim = args[1] if len(args) > 1 else kwargs.get("keepdim", False)
    assert isinstance(dim, int) and len(args) + len(kwargs) <= 2 and set(kwargs) <= {"dim", "keepdim"}, (
        "a float reduction the pins do not cover"
    )
    assert x.dtype in (F32, BF16), x.dtype
    v = pinned_sum(x.movedim(dim, -1))
    if mean:
        v = v / x.size(dim)
    if keepdim:
        v = v.unsqueeze(dim)
    return v.to(x.dtype)


def tensor_sum(self, *args, **kwargs):
    return _reduce(self, args, kwargs, False, _native["sum"])


def tensor_mean(self, *args, **kwargs):
    return _reduce(self, args, kwargs, True, _native["mean"])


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


def _e4m3_value(code: int) -> float:
    exp, man = (code >> 3) & 0xF, code & 7
    return man / 8 * 2.0**-6 if exp == 0 else (1 + man / 8) * 2.0 ** (exp - 7)


# Non-negative code points in code order, so the index parity is the code parity.
E4M3_TABLE = torch.tensor([_e4m3_value(c) for c in range(127)], dtype=F32)


def round_e4m3(v: torch.Tensor) -> torch.Tensor:
    """f32 -> nearest E4M3 value, ties to the even code, saturating at 448; a
    NaN gives +0."""
    nan = torch.isnan(v)
    v = torch.where(nan, torch.zeros_like(v), v).clamp(-448.0, 448.0)
    a = v.abs().contiguous()
    table = E4M3_TABLE
    hi = torch.searchsorted(table, a).clamp(max=table.numel() - 1)
    lo = (hi - 1).clamp(min=0)
    d_lo, d_hi = a - table[lo], table[hi] - a
    pick_hi = (d_hi < d_lo) | ((d_hi == d_lo) & (hi % 2 == 0))
    q = torch.copysign(table[torch.where(pick_hi, hi, lo)], v)
    return torch.where(nan, torch.zeros_like(q), q)


BLOCK = 128


def act_quant(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """[M, K] -> E4M3 values [M, K] (f32, not multiplied back) and scales [M, K/128]."""
    m, k = x.shape
    z = x.float().view(m, k // BLOCK, BLOCK)
    s = z.abs().amax(-1) / torch.tensor(448.0, dtype=F32)
    q = round_e4m3(z / s.unsqueeze(-1))
    return q.view(m, k), s


def fp8_linear(input, weight, weight_scale_inv, block_size=None, bias=None, activation_scale=None, allow_deepgemm=True):
    assert bias is None and activation_scale is None and tuple(block_size) == (BLOCK, BLOCK)
    assert weight.dtype == torch.float8_e4m3fn and input.dtype == BF16
    n, k = weight.shape
    x = input.reshape(-1, k)
    q, sa = act_quant(x)
    w = weight.float().to(F64).view(n, k // BLOCK, BLOCK)
    sw = weight_scale_inv.float().repeat_interleave(BLOCK, dim=0)[:n]  # [n, k/128]
    acc = torch.zeros(x.size(0), n, dtype=F32)
    qv = q.to(F64).view(-1, k // BLOCK, BLOCK)
    for kb in range(k // BLOCK):
        dot = (qv[:, kb] @ w[:, kb].T).to(F32)
        acc = acc + (dot * sa[:, kb, None]) * sw[None, :, kb]
    return acc.to(BF16).view(*input.shape[:-1], n)


def conv1d(input, weight, bias=None, stride=1, padding=0, dilation=1, groups=1):
    b, c, length = input.shape
    assert bias is None and stride == 1 and groups == c and weight.shape[:2] == (c, 1)
    kw = weight.size(-1)
    x = torch.nn.functional.pad(input.float(), (padding, padding))
    w = weight.float()[:, 0, :]
    out_len = length + 2 * padding - dilation * (kw - 1)
    acc = w[None, :, 0, None] * x[:, :, 0:out_len]
    for j in range(1, kw):
        acc = acc + w[None, :, j, None] * x[:, :, j * dilation : j * dilation + out_len]
    return acc.to(input.dtype)


def matmul(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    if a.dtype != F32 or b.dtype != F32:
        return _native["matmul"](a, b)
    assert a.dim() >= 2 and b.dim() >= 2
    return pinned_dot(a[..., :, None, :], b.transpose(-1, -2)[..., None, :, :])


def softmax(x, dim=None, _stacklevel=3, dtype=None):
    assert dim == -1 and dtype in (None, F32)
    x = x.to(F32)
    e = exp32(x - x.amax(-1, keepdim=True))
    return e / pinned_sum(e)[..., None]


def topk(x, k, dim=-1, largest=True, sorted=True):
    assert dim == -1 and largest and sorted
    values, indices = x.sort(dim=-1, descending=True, stable=True)
    return torch.return_types.topk((values[..., :k], indices[..., :k]))


def select_topk_indices(scores: torch.Tensor, budget: int, deterministic: bool = False) -> torch.Tensor:
    k = min(budget, scores.shape[-1])
    top_scores, indices = topk(scores, k)
    return indices.masked_fill(top_scores == float("-inf"), -1)


def eager_attention_forward(module, query, key, value, attention_mask, scaling, dropout=0.0, **kwargs):
    """[B, H, Lq, D] queries over [B, KVH, Lk, D] keys and values, each query
    over the keys its additive mask leaves at zero; output [B, Lq, H, D]."""
    b, h, lq, d = query.shape
    lk = key.size(2)
    rep = h // key.size(1)
    assert attention_mask is not None and attention_mask.dtype != torch.bool
    allowed = (attention_mask == 0).expand(b, h, lq, lk)
    causal = torch.arange(lk)[None, :] <= (lk - lq + torch.arange(lq))[:, None]
    assert bool((allowed <= causal).all()), "a selection reaches past the query"
    scale = torch.tensor(scaling, dtype=F32)
    out = torch.empty(b, lq, h, d, dtype=query.dtype)
    kf, vf = key.float(), value.float()
    for head in range(h):
        g = head // rep
        ok = allowed[:, head]
        s = pinned_dot(query[:, head, :, None, :].float(), kf[:, g, None, :, :]) * scale  # [B, Lq, Lk]
        s = torch.where(ok, s, torch.full_like(s, -torch.inf))
        m = s.amax(-1, keepdim=True)
        e = exp32(s - m)
        # Unselected keys are skipped, not added as zeros.
        den = torch.zeros(b, lq, dtype=F32)
        for j in range(lk):
            den = torch.where(ok[:, :, j], den + e[:, :, j], den)
        acc = torch.zeros(b, lq, d, dtype=F32)
        for j in range(lk):
            p = e[:, :, j] / den
            acc = torch.where(ok[:, :, j, None], acc + p[:, :, None] * vf[:, g, None, j, :], acc)
        out[:, :, head] = acc.to(query.dtype)
    return out, None


def batched_matmul(x, weight, weight_scale_inv, block_size=None, expert_ids=None):
    """The hub kernel's `matmul_batched`: row `r` of `x` through expert
    `expert_ids[r]`'s FP8 weight, each expert's rows at once."""
    out = torch.empty(x.size(0), weight.size(1), dtype=BF16)
    for e in expert_ids.unique().tolist():
        rows = (expert_ids == e).nonzero().view(-1)
        out[rows] = fp8_linear(x[rows], weight[e], weight_scale_inv[e], block_size)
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


def _half_powers_exact(d: int) -> bool:
    """Python's `d ** 0.5` and `d ** -0.5` are correctly rounded."""
    from fractions import Fraction

    def between(y: float, inside) -> bool:
        lo, hi = ((Fraction(y) + Fraction(math.nextafter(y, t))) / 2 for t in (0.0, math.inf))
        return inside(lo) < 0 < inside(hi)

    return between(d**0.5, lambda m: m * m - d) and between(d**-0.5, lambda m: m * m * d - 1)


def self_test() -> None:
    """Refuse to run unless the pinned square roots and the `det_exp` scaling
    equal exact references here, and Python's `d ** 0.5` and `d ** -0.5`, from
    which the model code takes its scales, are correctly rounded for the
    power-of-two dimensions it takes them of (the C library's `pow` is not
    for every integer)."""
    x = _sqrt_cases()
    ref = [_f32(math.sqrt(v)) for v in x.tolist()]  # f64 then f32: innocuous double rounding
    got = sqrt(x).tolist()
    bad = sum(a != b for a, b in zip(got, ref))
    assert bad == 0, f"sqrt: {bad} of {len(ref)} not correctly rounded"
    inv = [_f32(1.0 / r) for r in ref]
    bad = sum(a != b for a, b in zip(rsqrt(x).tolist(), inv))
    assert bad == 0, f"rsqrt: {bad} of {len(inv)} differ from 1 / sqrt"
    special = torch.tensor([0.0, -0.0, torch.inf, -1.0, -torch.inf, torch.nan])
    s = sqrt(special)
    assert s[:3].tolist() == [0.0, -0.0, torch.inf] and math.copysign(1, s[1]) < 0 and bool(s[3:].isnan().all())
    b = torch.randint(0, 0x7F80, (20000,), generator=torch.Generator().manual_seed(1), dtype=torch.int16).view(BF16)
    bad = int((sqrt(b) != torch.tensor([_f32(math.sqrt(v)) for v in b.float().tolist()]).to(BF16)).sum())
    assert bad == 0, f"BF16 sqrt: {bad} not correctly rounded"
    g = torch.Generator().manual_seed(2)
    p = torch.rand(20000, generator=g, dtype=F64) * 0.5 + 0.5
    n = torch.randint(-1022, 1025, (20000,), generator=g)
    want = [math.ldexp(a, k) for a, k in zip(p.tolist(), n.tolist())]
    bad = sum(a != b for a, b in zip(scale_pow2(p, n).tolist(), want))
    assert bad == 0, f"scale_pow2: {bad} differ from ldexp"
    bad = [d for d in (2**k for k in range(21)) if not _half_powers_exact(d)]
    assert not bad, f"d ** ±0.5 not correctly rounded for d in {bad}"


def check_environment() -> None:
    for name in ("fla", "kernels", "causal_conv1d"):
        if importlib.util.find_spec(name) is not None:
            raise SystemExit(f"{name} is importable: it would replace the model code's own PyTorch paths")


def install() -> None:
    """Pin the operations listed in the module docstring, process-wide. Call
    before building a model: RoPE frequencies are computed at construction."""
    check_environment()
    self_test()
    from types import SimpleNamespace

    from transformers.integrations import finegrained_fp8
    from transformers.models.qwen4_moe import modeling_qwen4_moe as mq

    F.linear = linear
    F.conv1d = conv1d
    F.silu = silu
    F.softplus = softplus
    F.softmax = softmax
    torch.sigmoid = sigmoid
    torch.sqrt = sqrt
    torch.rsqrt = rsqrt
    torch.Tensor.sqrt = sqrt
    torch.Tensor.rsqrt = rsqrt
    torch.Tensor.pow = tensor_pow
    torch.Tensor.__pow__ = tensor_pow
    torch.matmul = matmul
    torch.topk = topk
    torch.Tensor.sigmoid = sigmoid
    torch.Tensor.exp = tensor_exp
    torch.Tensor.cos = tensor_cos
    torch.Tensor.sin = tensor_sin
    torch.Tensor.sum = tensor_sum
    torch.Tensor.mean = tensor_mean
    torch.Tensor.__rpow__ = tensor_rpow
    finegrained_fp8.fp8_linear = fp8_linear
    kernel = SimpleNamespace(matmul=None, batched_matmul=batched_matmul, grouped_matmul=None)
    finegrained_fp8.load_finegrained_fp8_kernel = lambda: kernel
    mq.eager_attention_forward = eager_attention_forward
    mq.select_topk_indices = select_topk_indices
    recurrent = mq.torch_recurrent_gated_delta_rule

    def chunk_as_recurrent(query, key, value, g, beta, chunk_size=64, initial_state=None,
                           output_final_state=False, use_qk_l2norm_in_kernel=False, **kwargs):
        return recurrent(query, key, value, g=g, beta=beta, initial_state=initial_state,
                         output_final_state=output_final_state,
                         use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel, **kwargs)

    mq.torch_chunk_gated_delta_rule = chunk_as_recurrent
