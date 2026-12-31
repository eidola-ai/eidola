"""The DFlash-2 drafter, rebuilt from the one vLLM serves.

Transformers has no DFlash-2 model. This follows vLLM (commit
3a5cc38a7b0b9ef7c17dc670ca186c3c651c1373): `qwen3_dflash2.py` (the block's
convolutions and the candidate selector) and `qwen3_dflash.py` (the context
keys and values, the layers).

- **Context.** For every position the target has run: its residual streams
  after `target_layer_ids`, concatenated in that order, through `fc` and
  `hidden_norm`; then each layer's `k_proj` with `k_norm` and RoPE at the
  position, and `v_proj`. No `input_layernorm`.
- **Block.** The anchor (the last chosen token, not yet run by the target) at
  the next position, then mask tokens, embedded by the target's table without
  its embedding norm. Every row attends to every row and to the context inside
  the window. Each layer convolves its normed input before attention and the
  attention's output after it, with coefficients from the normed input, and
  the same around the MLP.
- **Candidates.** The final norm, the target's head (no output multiplier, no
  soft cap), the `selector_top_k` largest logits of each mask row.
- **Selector.** `score = logit + sum bf16(predecessor * hidden) * successor`;
  the path takes the best candidate of each step from the anchor on.

The rounding points are the engine's: every tensor vLLM stores is BF16, the
residual sum is rounded before the next norm (vLLM's fused norm keeps it in
f32), sums run in the pinned order, and ties go to the lower token id. Drafts
are proposals: none of this can change a target's output.
"""

from __future__ import annotations

import torch

from .pinned_ops import (
    BF16,
    F32,
    attention_core,
    pinned_dot,
    pow32,
    rsqrt,
    silu,
    tensor_cos,
    tensor_mean,
    tensor_sin,
)


def rms_norm(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    f = x.float()
    r = rsqrt(tensor_mean(f * f, -1, keepdim=True) + eps)
    return (f * r * w.float()).to(BF16)


def convolve(x: torch.Tensor, base: torch.Tensor, delta: torch.Tensor) -> torch.Tensor:
    """`x` [rows, h]; `base` [taps, h]; `delta` [rows, taps, groups]. Tap `t`
    reads the row `t` before, and nothing before the block's first."""
    size = x.size(-1) // delta.size(-1)
    c = base.float()[None] + delta.float().repeat_interleave(size, dim=-1)
    acc = c[:, 0] * x.float()
    for t in range(1, base.size(0)):
        acc[t:] = acc[t:] + c[t:, t] * x.float()[:-t]
    return acc.to(BF16)


class Drafter:
    def __init__(self, config: dict, modules: dict, tensors: dict, embed, head):
        """`modules`: the linear layers by name; `tensors`: every other
        parameter; `embed(ids)`: the target's rows without its norm; `head(x)`:
        the target's head without its soft cap."""
        self.c, self.d = config, config["dflash_config"]
        self.m, self.t, self.embed, self.head = modules, tensors, embed, head
        dim = config["head_dim"]
        exponent = torch.arange(0, dim, 2, dtype=F32) / dim
        self.inv_freq = 1.0 / pow32(config["rope_parameters"]["rope_theta"], exponent)

    def norm(self, x, name):
        return rms_norm(x, self.t[f"{name}.weight"], self.c["rms_norm_eps"])

    def heads(self, x):
        return x.view(x.size(0), -1, self.c["head_dim"]).transpose(0, 1)

    def rotate(self, x, positions):
        """[heads, rows, d] at `positions` [rows], each step rounded to BF16."""
        a = positions.float()[:, None] * self.inv_freq
        cos, sin = (f(torch.cat((a, a), -1)).to(BF16) for f in (tensor_cos, tensor_sin))
        half = x.size(-1) // 2
        turned = torch.cat((-x[..., half:], x[..., :half]), -1)
        return x * cos + turned * sin

    @torch.no_grad()
    def context(self, taps: torch.Tensor, start: int = 0) -> list[tuple[torch.Tensor, torch.Tensor]]:
        """`taps` [rows, layers * h] at positions `start..`: each layer's keys
        and values, [KV heads, rows, d]."""
        x = self.norm(self.m["fc"](taps), "hidden_norm")
        positions = torch.arange(start, start + taps.size(0))
        out = []
        for i in range(self.c["num_hidden_layers"]):
            p = f"layers.{i}.self_attn"
            k = self.norm(self.heads(self.m[f"{p}.k_proj"](x)), f"{p}.k_norm")
            out.append((self.rotate(k, positions), self.heads(self.m[f"{p}.v_proj"](x))))
        return out

    def attention(self, i, x, positions, context):
        p = f"layers.{i}.self_attn"
        q = self.rotate(self.norm(self.heads(self.m[f"{p}.q_proj"](x)), f"{p}.q_norm"), positions)
        k = self.rotate(self.norm(self.heads(self.m[f"{p}.k_proj"](x)), f"{p}.k_norm"), positions)
        v = self.heads(self.m[f"{p}.v_proj"](x))
        k, v = torch.cat((context[0], k), 1), torch.cat((context[1], v), 1)
        n = context[0].size(1)
        at = torch.cat((torch.arange(n), positions))
        allowed = at[None, :] > positions[:, None] - self.c["sliding_window"]
        rep = q.size(0) // k.size(0)
        o = attention_core(q, k.repeat_interleave(rep, 0), v.repeat_interleave(rep, 0),
                           allowed.expand(q.size(0), -1, -1), self.c["head_dim"] ** -0.5)
        return self.m[f"{p}.o_proj"](o.transpose(0, 1).flatten(1))

    def around(self, name, x, f):
        """The convolution before and after `f`, both with coefficients of `x`."""
        base = self.t[f"{name}.base_kernel"]
        c = self.m[f"{name}.kernel_projection"](x).view(x.size(0), 2, base.size(1), -1)
        return convolve(f(convolve(x, base[0], c[:, 0])), base[1], c[:, 1])

    def mlp(self, i, x):
        p = f"layers.{i}.mlp"
        return self.m[f"{p}.down_proj"](silu(self.m[f"{p}.gate_proj"](x)) * self.m[f"{p}.up_proj"](x))

    @torch.no_grad()
    def block(self, anchor: int, context, drafts: int) -> dict[str, torch.Tensor]:
        """One block after `context` (every position before the anchor's)."""
        start = context[0][0].size(1)
        ids = torch.tensor([anchor] + [self.d["mask_token_id"]] * drafts)
        positions = torch.arange(start, start + ids.numel())
        h = self.embed(ids)
        for i in range(self.c["num_hidden_layers"]):
            p = f"layers.{i}"
            x = self.norm(h, f"{p}.input_layernorm")
            h = h + self.around(f"{p}.attention_conv", x, lambda y, i=i: self.attention(i, y, positions, context[i]))
            x = self.norm(h, f"{p}.post_attention_layernorm")
            h = h + self.around(f"{p}.mlp_conv", x, lambda y, i=i: self.mlp(i, y))
        normed = self.norm(h, "norm")[1:]
        values, candidates = self.head(normed).sort(dim=-1, descending=True, stable=True)
        top = self.d["selector_top_k"]
        values, candidates = values[:, :top], candidates[:, :top]
        z = self.m["candidate_selector.hidden_projection"](normed)
        before, after = (self.t[f"candidate_selector.{n}_codebook"] for n in ("predecessor", "successor"))
        scores, path, at = [], [], 0
        for s in range(drafts):
            prior = torch.full((top,), anchor) if s == 0 else candidates[s - 1]
            weighed = before[prior] * z[s]  # BF16
            edges = pinned_dot(weighed[:, None, :], after[candidates[s]][None, :, :])
            scores.append(values[s].float()[None, :] + edges)
            row = scores[-1][at]
            at = int((row == row.max()).nonzero()[0])
            path.append(int(candidates[s][at]))
        return {"normed": normed, "candidates": candidates, "logits": values, "scores": torch.stack(scores),
                "drafts": torch.tensor(path)}
