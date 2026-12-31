"""NVFP4 weights and products, after vLLM's kernels.

vLLM (commit 3a5cc38a7b0b9ef7c17dc670ca186c3c651c1373) states the format and
the order of operations: `csrc/quantization/fp4/nvfp4_utils.cuh` quantises
activations (`cvt_warp_fp16_to_fp4`), `nvfp4_emulation_utils.py` decodes
weights. Two things it leaves to the hardware are fixed here:

- `rcp.approx.ftz.f32` is a correctly rounded f32 reciprocal;
- a W4A4 product sums each 16-column block's exact contribution
  `dot * (S_a * S_w)` over the blocks in the pinned order; a W4A16 product
  sums `x * (code * S_w)` over the columns in the pinned order. The per-tensor
  scales multiply that f32 sum once, and the result is rounded once to BF16.

A stored weight is `weight` (two E2M1 codes a byte, the low nibble first),
`weight_scale` (E4M3, one per 16 columns of a row), `weight_scale_2` (F32, one)
and, where activations are FP4 too, `input_scale` (F32, one). A weight's value
is `code * weight_scale * weight_scale_2`.
"""

from __future__ import annotations

import torch
from torch import nn

from .pinned_ops import BF16, F32, F64, _pinned, pinned_dot

BLOCK = 16
E2M1 = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0])


def _e4m3_value(code: int) -> float:
    exp, man = (code >> 3) & 0xF, code & 7
    return man / 8 * 2.0**-6 if exp == 0 else (1 + man / 8) * 2.0 ** (exp - 7)


# Non-negative code points in code order, so the index parity is the code parity.
E4M3_TABLE = torch.tensor([_e4m3_value(c) for c in range(127)], dtype=F32)
E2M1_TABLE = E2M1[:8]


def _nearest(v: torch.Tensor, table: torch.Tensor) -> torch.Tensor:
    """The index in `table` of the value nearest `|v|`, ties to the even index,
    saturating; a NaN gives index 0."""
    a = torch.nan_to_num(v.abs(), nan=0.0, posinf=torch.finfo(F32).max).clamp(max=float(table[-1])).contiguous()
    hi = torch.searchsorted(table, a).clamp(max=table.numel() - 1)
    lo = (hi - 1).clamp(min=0)
    d_lo, d_hi = a - table[lo], table[hi] - a
    return torch.where((d_hi < d_lo) | ((d_hi == d_lo) & (hi % 2 == 0)), hi, lo)


def round_e4m3(v: torch.Tensor) -> torch.Tensor:
    """A non-negative f32 to the nearest E4M3 value."""
    return E4M3_TABLE[_nearest(v, E4M3_TABLE)]


def round_e2m1(v: torch.Tensor) -> torch.Tensor:
    """f32 to the nearest E2M1 value, with `v`'s sign (a NaN gives +0)."""
    q = E2M1_TABLE[_nearest(v, E2M1_TABLE)]
    return torch.where(torch.isnan(v), torch.zeros_like(q), torch.copysign(q, v))


def unpack(packed: torch.Tensor) -> torch.Tensor:
    """[..., n / 2] bytes to [..., n] E2M1 values, the low nibble first."""
    b = packed.to(torch.int64)
    return E2M1[torch.stack((b & 0xF, b >> 4), dim=-1)].flatten(-2)


def quantise_input(x: torch.Tensor, input_scale: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """[M, K] BF16 to E2M1 values [M, K / 16, 16] and block scales [M, K / 16];
    a value is `code * scale * input_scale`."""
    z = x.float().view(x.size(0), -1, BLOCK)
    one = torch.ones((), dtype=F32)
    g = one / input_scale.to(F32)
    scale = round_e4m3(g * (z.abs().amax(-1) * (one / 6.0)))
    inverse = torch.where(scale != 0, one / (scale * (one / g)), torch.zeros_like(scale))
    return round_e2m1(z * inverse[..., None]), scale


# Values held at once by a product's largest intermediate.
_WORKING_SET = 1 << 26


def w4a4(x: torch.Tensor, codes: torch.Tensor, sw: torch.Tensor, alpha: torch.Tensor, input_scale: torch.Tensor):
    """`codes` [N, K / 16, 16], `sw` [N, K / 16]; x [M, K] BF16; out [M, N] BF16."""
    qa, sa = quantise_input(x, input_scale)
    n, blocks = sw.shape
    out = torch.empty(x.size(0), n, dtype=F32)
    a = qa.transpose(0, 1).contiguous()  # [blocks, M, 16]
    step = max(1, _WORKING_SET // (blocks * x.size(0)))
    for lo in range(0, n, step):
        w = codes[lo : lo + step].permute(1, 2, 0).contiguous()  # [blocks, 16, n']
        # Every partial sum is a multiple of 1/4 below 2^10: exact in any order.
        dot = torch.bmm(a, w).permute(1, 2, 0)  # [M, n', blocks]
        s = sa[:, None, :] * sw[None, lo : lo + step, :]
        terms = dot * s
        out[:, lo : lo + step] = _pinned(blocks, terms.shape[:-1], lambda i, j: terms[..., i:j])
    return (out * alpha).to(BF16)


def w4a16(x: torch.Tensor, values: torch.Tensor, alpha: torch.Tensor):
    """`values` [N, K], `code * block scale`; x [M, K] BF16; out [M, N] BF16."""
    out = torch.empty(x.size(0), values.size(0), dtype=F32)
    xf = x.float()
    step = max(1, (_WORKING_SET >> 2) // values.size(0))
    for lo in range(0, x.size(0), step):
        out[lo : lo + step] = pinned_dot(xf[lo : lo + step, None, :], values[None, :, :])
    return (out * alpha).to(BF16)


class Nvfp4Weight(nn.Module):
    """One stored NVFP4 weight `[rows, cols]`."""

    def __init__(self, weight, weight_scale, weight_scale_2, input_scale=None):
        super().__init__()
        rows, half = weight.shape
        assert weight.dtype == torch.uint8 and weight_scale.dtype == torch.float8_e4m3fn
        assert weight_scale.shape == (rows, 2 * half // BLOCK)
        self.weight, self.weight_scale = weight, weight_scale
        self.weight_scale_2 = weight_scale_2.to(F32).reshape(())
        self.input_scale = None if input_scale is None else input_scale.to(F32).reshape(())

    def values(self, rows=slice(None)) -> torch.Tensor:
        """`code * block scale` of some rows: exact in f32."""
        codes = unpack(self.weight[rows]).unflatten(-1, (-1, BLOCK))
        return (codes * self.weight_scale[rows].float()[..., None]).flatten(-2)

    def rows(self, index: torch.Tensor) -> torch.Tensor:
        """Whole rows in BF16: `bf16(code * (block scale * weight_scale_2))`."""
        codes = unpack(self.weight[index]).unflatten(-1, (-1, BLOCK))
        s = self.weight_scale[index].float() * self.weight_scale_2
        return (codes * s[..., None]).flatten(-2).to(BF16)


class Nvfp4Linear(Nvfp4Weight):
    """W4A4 when the weight has an `input_scale`, else W4A16."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        assert x.dtype == BF16
        flat = x.reshape(-1, x.size(-1))
        if self.input_scale is None:
            y = w4a16(flat, self.values(), self.weight_scale_2)
        else:
            codes = unpack(self.weight).unflatten(-1, (-1, BLOCK))
            alpha = self.input_scale * self.weight_scale_2
            y = w4a4(flat, codes, self.weight_scale.float(), alpha, self.input_scale)
        return y.view(*x.shape[:-1], y.size(-1))


def quantise_weight(w: torch.Tensor, global_scale: torch.Tensor | None = None) -> dict[str, torch.Tensor]:
    """A random f32 weight in the stored format (for the synthetic fixture):
    `weight_scale_2 = amax / 2688`, block scales clamped to [2^-9, 448]."""
    rows, cols = w.shape
    g = (w.abs().amax() / 2688.0) if global_scale is None else global_scale
    z = w.view(rows, cols // BLOCK, BLOCK)
    s = round_e4m3((z.abs().amax(-1) / 6.0 / g).clamp(2.0**-9, 448.0))
    code = _nearest(z.to(F64).div(s[..., None].to(F64) * g.to(F64)).to(F32), E2M1_TABLE)
    code = (code + 8 * (z < 0).to(code.dtype)).view(rows, cols)
    packed = (code[:, 0::2] | (code[:, 1::2] << 4)).to(torch.uint8)
    return {"weight": packed, "weight_scale": s.to(torch.float8_e4m3fn), "weight_scale_2": g.to(F32)}
