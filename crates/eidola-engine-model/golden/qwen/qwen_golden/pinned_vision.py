"""The vision encoder's unspecified operations, pinned (`pinned_ops` has the rest).

Transformers' vision modules (`Qwen3_5Vision*`, and Qwen4's, which are the same
code) state where they cast: pixels to the weights' BF16, the position table's
blend from f32 to BF16, the rotation in f32 with one rounding. Left to PyTorch,
and replaced here by what `eidola-engine-model`'s `qwen_vision` fixes:

| Operation | Rule |
|---|---|
| `F.linear` with a bias (BF16) | the pinned f32 dot product, plus the bias in f32, rounded once to BF16 |
| `F.conv3d` (one patch a kernel) | the same, over the patch's values in channel, frame, row, column order |
| `F.layer_norm` (BF16) | in f32: the mean as a pinned sum over the count; the variance as the pinned dot of the centred row with itself over the count; `(x - mean) * (1 / sqrt(var + eps)) * weight + bias`; rounded once to BF16 |
| `F.gelu(approximate="tanh")` | `x / (1 + e^-2u)` with `u = sqrt(2 / pi) * (x + 0.044715 x^3)`, in f64, rounded to f32 and then to BF16 |
| `F.gelu` | `x * Phi(x)` in f64 (`gelu` below), rounded likewise |
| attention without a causal mask | `pinned_ops.eager_attention_forward`'s arithmetic over every key |
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from . import pinned_ops
from .pinned_ops import BF16, F32, F64, det_exp, exp32, pinned_dot, pinned_sum

SQRT_HALF = 0.7071067811865476
TWO_OVER_SQRT_PI = 1.1283791670955126
ONE_OVER_SQRT_PI = 0.5641895835477563
SQRT_TWO_OVER_PI = 0.7978845608028654
SERIES_TERMS = 40
FRACTION_DEPTH = 60


def linear(x, weight, bias=None):
    if bias is None:
        return pinned_ops.linear(x, weight)
    assert x.dtype == weight.dtype == bias.dtype == BF16
    k = x.size(-1)
    xs, w, b = x.reshape(-1, k).float(), weight.float(), bias.float()
    out = torch.empty(xs.size(0), w.size(0), dtype=F32)
    step = max(1, pinned_ops._LINEAR_ELEMENTS // w.size(0))
    for m0 in range(0, xs.size(0), step):
        out[m0 : m0 + step] = pinned_dot(xs[m0 : m0 + step, None, :], w[None, :, :]) + b
    return out.to(BF16).view(*x.shape[:-1], w.size(0))


def conv3d(input, weight, bias=None, stride=1, padding=0, dilation=1, groups=1):
    assert input.shape[1:] == weight.shape[1:], "one patch a kernel"
    assert groups == 1 and bias is not None
    out = linear(input.flatten(1), weight.flatten(1), bias)
    return out.view(*out.shape, 1, 1, 1)


def layer_norm(input, normalized_shape, weight=None, bias=None, eps=1e-5):
    assert tuple(normalized_shape) == (input.size(-1),) and input.dtype == weight.dtype == bias.dtype == BF16
    x, n = input.float(), input.size(-1)
    centred = x - (pinned_sum(x) / n)[..., None]
    variance = pinned_dot(centred, centred) / n
    inverse = 1.0 / torch.sqrt(variance + torch.tensor(eps, dtype=F32))
    return ((centred * inverse[..., None]) * weight.float() + bias.float()).to(BF16)


def _half_erfc(z):
    """`erfc(z) / 2` for z >= 0 in f64, from + - * / and `det_exp`: under 2 the
    series of erf whose terms are all positive, from there the continued
    fraction of erfc."""
    decay = det_exp(-(z * z))
    term, total = z, z
    for n in range(1, SERIES_TERMS):
        term = term * ((2.0 * z * z) / (2 * n + 1))
        total = total + term
    series = 0.5 * (1.0 - (TWO_OVER_SQRT_PI * decay) * total)
    f = z
    for k in range(FRACTION_DEPTH, 0, -1):
        f = z + (0.5 * k) / f
    fraction = 0.5 * ((ONE_OVER_SQRT_PI * decay) / f)
    return torch.where(z < 2.0, series, fraction)


def gelu(input, approximate="none"):
    assert input.dtype == BF16
    x = input.to(F64)
    if approximate == "tanh":
        u = SQRT_TWO_OVER_PI * (x + 0.044715 * (x * x * x))
        v = x / (1.0 + det_exp(-2.0 * u))
    else:
        upper = _half_erfc(x.abs() * SQRT_HALF)
        v = x * torch.where(x < 0.0, upper, 1.0 - upper)
    return v.to(F32).to(BF16)


def eager_attention_forward(module, query, key, value, attention_mask, scaling, dropout=0.0, **kwargs):
    if module.is_causal:
        return pinned_ops.eager_attention_forward(module, query, key, value, attention_mask, scaling, dropout, **kwargs)
    b, h, lq, d = query.shape
    lk = key.size(2)
    assert attention_mask is None and b == 1 and key.size(1) == h
    scale = torch.tensor(scaling, dtype=F32)
    out = torch.empty(b, lq, h, d, dtype=query.dtype)
    for head in range(h):
        q, k, v = query[0, head].float(), key[0, head].float(), value[0, head].float()
        s = pinned_dot(q[:, None, :], k[None, :, :]) * scale
        e = exp32(s - s.amax(-1, keepdim=True))
        den = torch.zeros(lq, dtype=F32)
        for j in range(lk):
            den = den + e[:, j]
        acc = torch.zeros(lq, d, dtype=F32)
        for j in range(lk):
            acc = acc + (e[:, j] / den)[:, None] * v[j]
        out[0, :, head] = acc.to(query.dtype)
    return out, None


def install() -> None:
    pinned_ops.install()
    from transformers.models.qwen3_5 import modeling_qwen3_5 as mq

    assert math.sqrt(0.5) == SQRT_HALF and math.sqrt(2 / math.pi) == SQRT_TWO_OVER_PI
    assert 1 / math.sqrt(math.pi) == ONE_OVER_SQRT_PI and 2 / math.sqrt(math.pi) == TWO_OVER_SQRT_PI
    F.linear = linear
    F.conv3d = conv3d
    F.layer_norm = layer_norm
    F.gelu = gelu
    mq.eager_attention_forward = eager_attention_forward
