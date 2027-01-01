"""The committed synthetic fixtures: Muse-Glimmer-shaped models at small sizes.

Six layers in the released pattern counted from the last (global layers 1 and
5 without rotary position, sliding layers between), and a DFlash-2 drafter in
`drafter/`, in each of the two released storage formats; and, in NVFP4, once
more at what the GPU kernels fix: heads of the released width, MLP widths of
whole steps of 64, and the released block and count of candidates.

| | Released | `muse_tiny` (NVFP4) | `muse_tiny_bf16` | `muse_tiny_d128` (NVFP4) |
|---|---|---|---|---|
| hidden, intermediate | 6656, 19968 | 288, 576 (18 and 36 blocks of 16, so a pinned sum has a tail) | 96, 160 | 128, 192 |
| query heads, KV heads, head dim | 32, 2, 128 | 8, 2, 32 | 8, 2, 32 | 4, 1, 128 |
| window; the drafter's | 2048, 2048 | 16, 16 | 16, 16 | 16, 24 |
| drafter layers, KV heads, taps, block | 5, 8, 5, 16 | 2, 4, 3, 8 | 2, 4, 3, 8 | 2, 2, 3, 16 |
| selector rank, candidates | 256, 16 | 16, 4 | 16, 4 | 16, 16 |
| vocabulary | 202048 | 512 | 512 | 512 |

Planted so each rule the forward must get right changes the output:

- the head is large enough that logits run into the soft cap; rows `TIED` of it
  are equal and larger, and rows `OPPOSED` their negations, so one pair ties
  near the top of most rows;
- the MLP's `input_scale`s are small enough that some blocks saturate, and the
  first 16 rows of every `up_proj` are zero, so `down_proj` reads an all-zero
  block;
- the sequence is four windows long and holds an image placeholder, which is
  embedded as token 0;
- one sliding layer's window edge decides its output: every value is random,
  so one key more or fewer changes it.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from . import st
from .nvfp4 import quantise_weight

SEED = 20261231
SEQ_LEN = 64
# The second draft block's context: shorter than the window.
SHORT = 5
VOCAB = 512
IMAGE_TOKEN, VIDEO_TOKEN, MASK_TOKEN = 500, 501, 502
# Two pairs of equal head rows, the second the first's negation.
TIED, OPPOSED = (7, 11), (13, 17)
LAYERS = 6
TAPS = [0, 2, 4]


@dataclass(frozen=True)
class Size:
    fmt: str
    hidden: int
    inner: int
    heads: int = 8
    kv: int = 2
    draft_kv: int = 4
    head_dim: int = 32
    draft_window: int = 16
    block: int = 8
    top: int = 4


SIZES = {
    "muse_tiny": Size("nvfp4", 288, 576),
    "muse_tiny_bf16": Size("bf16", 96, 160),
    "muse_tiny_d128": Size("nvfp4", 128, 192, 4, 1, 2, 128, 24, 16, 16),
}


def config(size: Size) -> dict:
    fmt, h, i = size.fmt, size.hidden, size.inner
    is_global = [(LAYERS - 1 - k) % 4 == 0 for k in range(LAYERS)]
    out = {
        "architectures": ["MuseGlimmerForConditionalGeneration"],
        "dtype": "bfloat16",
        "image_token_id": IMAGE_TOKEN,
        "model_type": "muse_glimmer",
        "out_hidden_size": 64,
        "projector_hidden_act": "gelu",
        "projector_hidden_size": 32,
        "text_config": {
            "attention_bias": False,
            "attention_dropout": 0.0,
            "bos_token_id": 509,
            "eos_token_id": 510,
            "final_logit_softcapping": 20.0,
            "head_dim": size.head_dim,
            "hidden_activation": "silu",
            "hidden_size": h,
            "initializer_range": 0.02,
            "intermediate_size": i,
            "layer_rope_theta": [0 if g else 500000.0 for g in is_global],
            "layer_types": ["full_attention" if g else "sliding_attention" for g in is_global],
            "max_position_embeddings": 4096,
            "model_type": "muse_glimmer_text",
            "num_attention_heads": size.heads,
            "num_hidden_layers": LAYERS,
            "num_key_value_heads": size.kv,
            "output_multiplier": 0.19611613513818404,
            "pad_token_id": 511,
            "post_norm_eps": 1e-08,
            "qk_scale_factor": 3.87,
            "rms_norm_eps": 1e-05,
            "rope_parameters": {"rope_theta": 500000.0, "rope_type": "default"},
            "sliding_window": 16,
            "tie_word_embeddings": False,
            "use_cache": True,
            "vocab_size": VOCAB,
        },
        "transformers_version": "5.27.1",
        "video_token_id": VIDEO_TOKEN,
        "vision_config": {
            "hidden_act": "gelu",
            "hidden_size": 16,
            "intermediate_size": 32,
            "layer_types": ["full_attention"],
            "model_type": "muse_glimmer_vision",
            "num_attention_heads": 2,
            "num_hidden_layers": 1,
            "patch_size": 14,
        },
    }
    if fmt == "nvfp4":
        names = [f"model.language_model.layers.{k}" for k in range(LAYERS)]
        full, weight = ({"quant_algo": a, "group_size": 16} for a in ("NVFP4", "W4A16_NVFP4"))
        layers = {f"{p}.mlp.{m}_proj": full for p in names for m in ("gate", "up", "down")}
        layers |= {f"{p}.self_attn.{m}_proj": weight for p in names for m in ("q", "k", "v", "gate", "o")}
        layers |= {"model.language_model.embed_tokens": weight, "lm_head": weight}
        out["quantization_config"] = {
            "quant_method": "modelopt",
            "quant_algo": "MIXED_PRECISION",
            "kv_cache_quant_algo": None,
            "exclude_modules": [],
            "quantized_layers": layers,
        }
    return out


def drafter_config(size: Size) -> dict:
    fmt, h, i = size.fmt, size.hidden, size.inner
    out = {
        "architectures": ["DFlash2DraftModel"],
        "attention_bias": False,
        "bos_token_id": 509,
        "dflash_config": {
            "block_size": size.block,
            "conv_group_size": 16,
            "conv_kernel_size": 2,
            "mask_token_id": MASK_TOKEN,
            "selector_rank": 16,
            "selector_top_k": size.top,
            "target_layer_ids": TAPS,
        },
        "dtype": "bfloat16",
        "eos_token_id": [510],
        "head_dim": size.head_dim,
        "hidden_act": "silu",
        "hidden_size": h,
        "intermediate_size": i,
        "is_causal": False,
        "layer_types": ["sliding_attention"] * 2,
        "max_position_embeddings": 4096,
        "max_window_layers": 2,
        "model_type": "qwen3",
        "num_attention_heads": size.heads,
        "num_hidden_layers": 2,
        "num_key_value_heads": size.draft_kv,
        "num_target_layers": LAYERS,
        "pad_token_id": 511,
        "rms_norm_eps": 1e-05,
        "rope_parameters": {"rope_theta": 500000.0, "rope_type": "default"},
        "sliding_window": size.draft_window,
        "tie_word_embeddings": False,
        "use_cache": False,
        "use_sliding_window": True,
        "vocab_size": VOCAB,
    }
    if fmt == "nvfp4":
        out["quantization_config"] = {
            "quant_method": "modelopt",
            "quant_algo": "W4A16_NVFP4",
            "group_size": 16,
            "kv_cache_quant_algo": None,
            "exclude_modules": ["candidate_selector*", "*attention_conv*", "*mlp_conv*", "*embed_tokens*", "*lm_head*"],
        }
    return out


class Gen:
    def __init__(self, seed: int, fmt: str):
        self.rng, self.fmt, self.out = np.random.default_rng(seed), fmt, {}

    def normal(self, shape, std) -> torch.Tensor:
        return torch.from_numpy(self.rng.standard_normal(shape).astype(np.float32) * np.float32(std))

    def bf16(self, name: str, t: torch.Tensor) -> None:
        self.out[name] = st.entry(t.to(torch.bfloat16))

    def linears(self, prefix: str, shapes: dict[str, tuple[int, int]], input_scale=None, edit=None, std=None, scalar=False):
        """Projections that share one per-tensor scale."""
        w = {n: self.normal(s, s[1] ** -0.5 if std is None else std) for n, s in shapes.items()}
        if edit is not None:
            edit(w)
        shared = torch.stack([t.abs().amax() for t in w.values()]).amax() / 2688.0
        for n, t in w.items():
            name = f"{prefix}{n}"
            if self.fmt == "bf16":
                self.bf16(f"{name}.weight", t)
                continue
            parts = quantise_weight(t, shared)
            self.out[f"{name}.weight"] = st.entry(parts["weight"])
            self.out[f"{name}.weight_scale"] = st.entry(parts["weight_scale"])
            g = parts["weight_scale_2"].reshape(() if scalar else (1,))
            self.out[f"{name}.weight_scale_2"] = st.entry(g)
            if input_scale is not None:
                self.out[f"{name}.input_scale"] = st.entry(torch.tensor(input_scale / 2688.0, dtype=torch.float32))


def weights(size: Size) -> dict:
    g = Gen(SEED, size.fmt)
    h, i = size.hidden, size.inner
    q_width, kv_width = size.heads * size.head_dim, size.kv * size.head_dim
    p = "model.language_model."

    def tie(w):
        w["lm_head"][TIED[0]] *= 2.5
        w["lm_head"][TIED[1]] = w["lm_head"][TIED[0]]
        for t in OPPOSED:
            w["lm_head"][t] = -w["lm_head"][TIED[0]]

    def silence(w):
        w["up_proj"][:16] = 0.0

    g.linears(p, {"embed_tokens": (VOCAB, h)}, std=1.0)
    g.linears("", {"lm_head": (VOCAB, h)}, std=150.0 * h**-0.5, edit=tie)
    g.bf16(f"{p}norm.weight", 1.0 + g.normal((h,), 0.2))
    for k in range(LAYERS):
        q = f"{p}layers.{k}."
        for n in ("input", "post_attention", "pre_feedforward", "post_feedforward"):
            g.bf16(f"{q}{n}_layernorm.weight", g.normal((h,), 0.2))
        g.linears(f"{q}self_attn.", {"q_proj": (q_width, h), "k_proj": (kv_width, h), "v_proj": (kv_width, h), "gate_proj": (q_width, h)}, std=1.5 * h**-0.5)
        g.linears(f"{q}self_attn.", {"o_proj": (h, q_width)})
        g.linears(f"{q}mlp.", {"gate_proj": (i, h), "up_proj": (i, h)}, input_scale=3.0, edit=silence, std=1.5 * h**-0.5, scalar=True)
        g.linears(f"{q}mlp.", {"down_proj": (h, i)}, input_scale=2.5, scalar=True)
    return g.out


def drafter_weights(size: Size) -> dict:
    g = Gen(SEED + 1, size.fmt)
    h, i, d = size.hidden, size.inner, size.head_dim
    q_width, kv_width = size.heads * d, size.draft_kv * d
    c = drafter_config(size)["dflash_config"]
    g.linears("", {"fc": (h, h * len(TAPS))})
    for n, size in (("hidden_norm", h), ("norm", h)):
        g.bf16(f"{n}.weight", 1.0 + g.normal((size,), 0.2))
    for k in range(2):
        q = f"layers.{k}."
        for n, size in (("input_layernorm", h), ("post_attention_layernorm", h), ("self_attn.q_norm", d), ("self_attn.k_norm", d)):
            g.bf16(f"{q}{n}.weight", 1.0 + g.normal((size,), 0.2))
        g.linears(f"{q}self_attn.", {"q_proj": (q_width, h), "k_proj": (kv_width, h), "v_proj": (kv_width, h)}, std=2.0 * h**-0.5)
        g.linears(f"{q}self_attn.", {"o_proj": (h, q_width)})
        g.linears(f"{q}mlp.", {"gate_proj": (i, h), "up_proj": (i, h)})
        g.linears(f"{q}mlp.", {"down_proj": (h, i)})
        for n in ("attention_conv", "mlp_conv"):
            base = g.normal((2, 2, h), 0.2)
            base[:, 0] += 1.0
            g.bf16(f"{q}{n}.base_kernel", base)
            g.bf16(f"{q}{n}.kernel_projection.weight", g.normal((4 * h // c["conv_group_size"], h), 0.3 * h**-0.5))
    r = c["selector_rank"]
    g.bf16("candidate_selector.hidden_projection.weight", g.normal((r, h), h**-0.5))
    for n in ("predecessor", "successor"):
        g.bf16(f"candidate_selector.{n}_codebook", g.normal((VOCAB, r), 8.0))
    return g.out


def tokens() -> list[int]:
    out = np.random.default_rng(SEED + 2).integers(0, IMAGE_TOKEN, SEQ_LEN).tolist()
    out[21] = IMAGE_TOKEN
    return out
