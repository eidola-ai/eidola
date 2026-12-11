"""The committed synthetic fixture: a Qwen4-shaped model at small sizes.

Eight layers in the released pattern (three Gated DeltaNet layers, then one
sparse-attention layer, twice), the hashed n-gram injection before the second
layer, and one MTP layer, in the checkpoint's storage formats: routed experts
FP8 E4M3 with an F32 scale per 128×128 block, the n-gram table FP8 E4M3 in two
row shards with one BF16 scale, everything else BF16.

| | Released | Fixture |
|---|---|---|
| hidden, streams, mixer rank | 2048, 4, 256 | 128, 4, 16 |
| DeltaNet key heads, value heads, key dim, value dim | 16, 32, 128, 128 | 2, 4, 32, 16 (unequal dims, so a transposed state is caught) |
| attention query heads, KV heads, head dim, rotary width | 16, 2, 256, 64 | 4, 2, 64, 16 |
| indexer heads, head dim, group, budget | 4, 128, 4, 2048 | 4, 32, 4, 8 (two groups, so most queries exceed it) |
| experts, chosen, width; shared width | 256, 8, 512; 512 | 6, 3, 256; 128 (2×2 scale blocks per expert projection) |
| n-gram heads, head dim, prime base, row padding, shards | 16, 128, 10⁷, 512, 128 | 16, 8, 50, 16, 2 |
| vocabulary, end-of-sequence id | 248320, 248044 | 512, 500 |

Planted so each rule the forward must get right changes the output:

- the router rows of experts 1 and 4 are equal in every layer, so their
  probabilities tie and the lower index ranks first;
- one layer's router is sharp enough that its chosen weights span many
  binades, so summing the weighted expert outputs in another order than rank
  order changes the rounding;
- the second attention layer's indexer key projection is zero, so every group
  key is zero, every score ties at zero, and the lowest groups are chosen;
- some `dt_bias` values sit near softplus's threshold of 20;
- the tokens hold the end-of-sequence id at the start, twice in a row, and
  either side of single tokens, so the n-gram context resets at each kind of
  boundary;
- the norm weights are zero-centred random values (the DeltaNet's gated norm's
  plain ones around 0.85).
"""

from __future__ import annotations

import numpy as np
import torch

from . import pinned_ops, st

SEED = 20261204
SEQ_LEN = 64
# The stepwise golden: one call of this many tokens, then one token per call.
STEP_FIRST = 1
# Draft steps after the target's call.
MTP_STEPS = 4

VOCAB = 512
EOS = 500
IMAGE_TOKEN = VOCAB - 2
VIDEO_TOKEN = VOCAB - 1
TIED_EXPERTS = (1, 4)
ZERO_INDEXER_KEY_LAYER = 7
# A router this sharp spreads a token's expert weights over many binades, so
# the order of the weighted sum shows in its rounding.
SHARP_ROUTER_LAYER, SHARP_ROUTER_SCALE = 5, 30.0

LAYER_TYPES = ["linear_attention"] * 3 + ["full_attention"]

TEXT_CONFIG = {
    "attention_bias": False,
    "attention_dropout": 0.0,
    "bos_token_id": EOS,
    "dtype": "bfloat16",
    "eos_token_id": EOS,
    "full_attention_interval": 4,
    "hc_count": 4,
    "hc_lowrank": 16,
    "head_dim": 64,
    "heads_per_ngram": 8,
    "hidden_act": "silu",
    "hidden_size": 128,
    "indexer_budget": 8,
    "indexer_compress_ratio": 4,
    "indexer_head_dim": 32,
    "indexer_kv_heads": 1,
    "indexer_n_heads": 4,
    "initializer_range": 0.02,
    "layer_types": LAYER_TYPES * 2,
    "linear_conv_kernel_dim": 4,
    "linear_key_head_dim": 32,
    "linear_num_key_heads": 2,
    "linear_num_value_heads": 4,
    "linear_value_head_dim": 16,
    "make_ngram_vocab_size_divisible_by": 16,
    "mamba_ssm_dtype": "float32",
    "max_position_embeddings": 4096,
    "model_type": "qwen4_moe_text",
    "moe_intermediate_size": 256,
    "mtp": {
        "hybrid": True,
        "layer_types": ["full_attention"],
        "mtp_use_hidden_state_from_layer": None,
        "num_hidden_layers": 1,
        "rope_theta": 10000000,
    },
    "mtp_num_hidden_layers": 1,
    "mtp_use_dedicated_embeddings": False,
    "ngram_size": 3,
    "ngram_vocab_size_base": 50,
    "num_attention_heads": 4,
    "num_experts": 6,
    "num_experts_per_tok": 3,
    "num_hidden_layers": 8,
    "num_key_value_heads": 2,
    "output_gate_type": "sigmoid",
    "output_router_logits": False,
    "pad_token_id": None,
    "partial_rotary_factor": 0.25,
    "ple_conv_kernel_size": 4,
    "ple_embed_dim": 128,
    "ple_layer_ids": [2],
    "rms_norm_eps": 1e-06,
    "rope_parameters": {
        "mrope_interleaved": True,
        "mrope_section": [3, 3, 2],
        "partial_rotary_factor": 0.25,
        "rope_theta": 10000000,
        "rope_type": "default",
    },
    "router_aux_loss_coef": 0.001,
    "shared_expert_intermediate_size": 128,
    "split_ngram_parts": 2,
    "tie_word_embeddings": False,
    "use_cache": True,
    "vocab_size": VOCAB,
}

CONFIG = {
    "architectures": ["Qwen4MoeForConditionalGeneration"],
    "image_token_id": IMAGE_TOKEN,
    "language_model_only": False,
    "model_type": "qwen4_moe",
    "quantization_config": {
        "act_per_tensor": False,
        "activation_scheme": "dynamic",
        "modules_to_convert": ["ple.ple_embedding.ngram_embedding"],
        "modules_to_not_convert": ["lm_head", "model.language_model.embed_tokens"],
        "quant_method": "fp8",
        "weight_block_size": [128, 128],
        "weight_per_tensor": False,
    },
    "text_config": TEXT_CONFIG,
    "tie_word_embeddings": False,
    "transformers_version": "5.26.0",
    "video_token_id": VIDEO_TOKEN,
    "vision_config": {
        "deepstack_visual_indexes": [],
        "depth": 1,
        "hidden_act": "gelu_pytorch_tanh",
        "hidden_size": 64,
        "in_channels": 3,
        "initializer_range": 0.02,
        "intermediate_size": 128,
        "model_type": "qwen4_moe_vision",
        "num_heads": 2,
        "num_position_embeddings": 64,
        "out_hidden_size": 128,
        "patch_size": 16,
        "spatial_merge_size": 2,
        "temporal_patch_size": 2,
    },
    "vision_end_token_id": 509,
    "vision_start_token_id": 508,
}


class Gen:
    def __init__(self, seed: int):
        self.rng = np.random.default_rng(seed)

    def normal(self, shape, std) -> torch.Tensor:
        return torch.from_numpy(self.rng.standard_normal(shape).astype(np.float32) * np.float32(std))

    def uniform(self, shape, lo, hi) -> torch.Tensor:
        return torch.from_numpy(self.rng.uniform(lo, hi, shape).astype(np.float32))

    def bf16(self, t: torch.Tensor) -> tuple:
        return st.entry(t.to(torch.bfloat16))

    def linear(self, out: dict, name: str, rows: int, cols: int, std: float | None = None) -> None:
        out[f"{name}.weight"] = self.bf16(self.normal((rows, cols), cols**-0.5 if std is None else std))

    def fp8(self, out: dict, name: str, rows: int, cols: int) -> None:
        """`name.weight` E4M3 and `name.weight_scale_inv` F32 per 128×128 block,
        from a random weight of standard deviation `cols^-½`."""
        w = self.normal((rows, cols), cols**-0.5)
        blocks = w.view(rows // 128, 128, cols // 128, 128)
        scale = blocks.abs().amax(dim=(1, 3)) / 448.0
        codes = pinned_ops.round_e4m3(blocks / scale[:, None, :, None]).view(rows, cols)
        out[f"{name}.weight"] = st.entry(codes.to(torch.float8_e4m3fn), "F8_E4M3")
        out[f"{name}.weight_scale_inv"] = st.entry(scale.to(torch.float32))


def _norm(g: Gen, out: dict, name: str, n: int, std: float = 0.15) -> None:
    out[name] = g.bf16(g.normal((n,), std))


def _mixer(g: Gen, out: dict, p: str, inject: bool) -> None:
    c = TEXT_CONFIG
    w, r = c["hc_count"] * c["hidden_size"], c["hc_lowrank"]
    _norm(g, out, f"{p}.hc_norm.weight", w)
    g.linear(out, f"{p}.input_mix_weight_down", r, w)
    g.linear(out, f"{p}.input_mix_weight_up", w, r, 2.0 * r**-0.5)
    if inject:
        g.linear(out, f"{p}.block_inject_weight", c["hc_count"], w, 2.0 * w**-0.5)


def _moe(g: Gen, out: dict, p: str, router_scale: float = 1.0) -> None:
    c = TEXT_CONFIG
    h, i, s = c["hidden_size"], c["moe_intermediate_size"], c["shared_expert_intermediate_size"]
    router = g.normal((c["num_experts"], h), 4.0 * router_scale * h**-0.5)
    router[TIED_EXPERTS[1]] = router[TIED_EXPERTS[0]]
    out[f"{p}.mlp.gate.weight"] = g.bf16(router)
    for e in range(c["num_experts"]):
        g.fp8(out, f"{p}.mlp.experts.{e}.gate_proj", i, h)
        g.fp8(out, f"{p}.mlp.experts.{e}.up_proj", i, h)
        g.fp8(out, f"{p}.mlp.experts.{e}.down_proj", h, i)
    g.linear(out, f"{p}.mlp.shared_expert.gate_proj", s, h)
    g.linear(out, f"{p}.mlp.shared_expert.up_proj", s, h)
    g.linear(out, f"{p}.mlp.shared_expert.down_proj", h, s)
    g.linear(out, f"{p}.mlp.shared_expert_gate", 1, h)


def _attention(g: Gen, out: dict, p: str, zero_index_key: bool) -> None:
    c = TEXT_CONFIG
    h, d, nq, nkv = c["hidden_size"], c["head_dim"], c["num_attention_heads"], c["num_key_value_heads"]
    a = f"{p}.self_attn"
    g.linear(out, f"{a}.q_proj", 2 * nq * d, h)
    g.linear(out, f"{a}.k_proj", nkv * d, h)
    g.linear(out, f"{a}.v_proj", nkv * d, h)
    g.linear(out, f"{a}.o_proj", h, nq * d)
    _norm(g, out, f"{a}.q_norm.weight", d, 0.2)
    _norm(g, out, f"{a}.k_norm.weight", d, 0.2)
    nh, hd = c["indexer_n_heads"], c["indexer_head_dim"]
    qk = g.normal(((nh + 1) * hd, h), h**-0.5)
    if zero_index_key:
        qk[nh * hd :] = 0.0
    out[f"{a}.indexer.index_qk_proj.weight"] = g.bf16(qk)
    _norm(g, out, f"{a}.indexer.q_layernorm.weight", hd, 0.2)
    _norm(g, out, f"{a}.indexer.k_layernorm.weight", hd, 0.2)


def _deltanet(g: Gen, out: dict, p: str) -> None:
    c = TEXT_CONFIG
    h = c["hidden_size"]
    nk, nv = c["linear_num_key_heads"], c["linear_num_value_heads"]
    kd, vd = c["linear_key_head_dim"], c["linear_value_head_dim"]
    conv_dim = 2 * nk * kd + nv * vd
    q = f"{p}.linear_attn"
    g.linear(out, f"{q}.in_proj_qkv", conv_dim, h)
    g.linear(out, f"{q}.in_proj_z", nv * vd, h)
    g.linear(out, f"{q}.in_proj_b", nv, h)
    g.linear(out, f"{q}.in_proj_a", nv, h, 2.0 * h**-0.5)
    out[f"{q}.conv1d.weight"] = g.bf16(g.normal((conv_dim, 1, 4), 0.4))
    out[f"{q}.A_log"] = g.bf16(g.uniform((nv,), -5.0, -1.0))
    # Two heads straddle softplus's threshold: a + dt_bias crosses 20.
    dt = g.uniform((nv,), -3.0, 3.0)
    dt[1], dt[3] = 19.25, 20.5
    out[f"{q}.dt_bias"] = g.bf16(dt)
    out[f"{q}.norm.weight"] = g.bf16(g.uniform((vd,), 0.7, 1.0))
    g.linear(out, f"{q}.out_proj", h, nv * vd)


def _ngram(g: Gen, out: dict, p: str, index: int) -> None:
    from transformers.models.qwen4_moe import modeling_qwen4_moe as mq

    c = TEXT_CONFIG
    h, n, e = c["hidden_size"], c["hc_count"], c["ple_embed_dim"]
    heads = (c["ngram_size"] - 1) * c["heads_per_ngram"]
    sizes, offsets, total = [], [], 0
    for head in range(heads):
        size = mq._find_nth_prime_after(c["ngram_vocab_size_base"] - 1, index * heads + head + 1)
        sizes.append(size)
        offsets.append(total)
        total += size
    div = c["make_ngram_vocab_size_divisible_by"]
    rows = -(-total // div) * div
    parts = c["split_ngram_parts"]
    assert rows % parts == 0
    q = f"{p}.ple"
    pe = f"{q}.ple_embedding"
    mult = mq._build_layer_multipliers(VOCAB, c["ngram_size"], index, 1234)
    out[f"{pe}.layer_multipliers"] = st.entry(mult)
    out[f"{pe}.ngram_heads_vocab_sizes"] = st.entry(torch.tensor(sizes, dtype=torch.int64))
    out[f"{pe}.ngram_heads_offsets"] = st.entry(torch.tensor(offsets, dtype=torch.int64))
    scale = torch.tensor([1.0 / 64.0])
    codes = pinned_ops.round_e4m3(g.normal((rows, e // heads), 1.0) / scale).to(torch.float8_e4m3fn)
    for s, shard in enumerate(codes.chunk(parts)):
        out[f"{pe}.ngram_embedding.shard_{s}.weight"] = st.entry(shard.contiguous(), "F8_E4M3")
    out[f"{pe}.ngram_embedding.weight_scale"] = g.bf16(scale)
    g.linear(out, f"{q}.key_proj", n * h, e)
    g.linear(out, f"{q}.value_proj", h, e)
    for norm in ("norm_key", "norm_query", "norm_conv"):
        _norm(g, out, f"{q}.{norm}.weight", n * h)
    out[f"{q}.conv1d.weight"] = g.bf16(g.normal((n * h, 1, c["ple_conv_kernel_size"]), 0.4))


def _layer(g: Gen, out: dict, p: str, kind: str, ngram: int | None, zero_index_key: bool, router_scale: float) -> None:
    if ngram is not None:
        _ngram(g, out, p, ngram)
    _mixer(g, out, f"{p}.attn_hyper_connection", True)
    if kind == "linear_attention":
        _deltanet(g, out, p)
    else:
        _attention(g, out, p, zero_index_key)
    _mixer(g, out, f"{p}.mlp_hyper_connection", True)
    _moe(g, out, p, router_scale)


def weights() -> dict:
    g = Gen(SEED)
    c = TEXT_CONFIG
    h = c["hidden_size"]
    out: dict = {}
    out["model.language_model.embed_tokens.weight"] = g.bf16(g.normal((VOCAB, h), 1.0))
    out["lm_head.weight"] = g.bf16(g.normal((VOCAB, h), h**-0.5))
    _mixer(g, out, "model.language_model.hyper_connection_mixer", False)
    for i, kind in enumerate(c["layer_types"]):
        ngram = c["ple_layer_ids"].index(i + 1) if i + 1 in c["ple_layer_ids"] else None
        scale = SHARP_ROUTER_SCALE if i == SHARP_ROUTER_LAYER else 1.0
        _layer(g, out, f"model.language_model.layers.{i}", kind, ngram, i == ZERO_INDEXER_KEY_LAYER, scale)
    _norm(g, out, "mtp.pre_fc_norm_embedding.weight", h)
    _norm(g, out, "mtp.pre_fc_norm_hidden.weight", c["hc_count"] * h)
    g.linear(out, "mtp.fc_embedding", h, h)
    g.linear(out, "mtp.fc_hidden", h, h)
    _layer(g, out, "mtp.layers.0", "full_attention", None, False, 1.0)
    _mixer(g, out, "mtp.hyper_connection_mixer", False)
    return out


def tokens() -> list[int]:
    """Random ids with the end-of-sequence id first, twice in a row, and
    either side of single tokens."""
    rng = np.random.default_rng(SEED + 1)
    out: list[int] = []
    while len(out) < SEQ_LEN:
        t = int(rng.integers(0, VOCAB))
        if t not in (IMAGE_TOKEN, VIDEO_TOKEN, EOS):
            out.append(t)
    for i in (0, 9, 10, 20, 22, 41):
        out[i] = EOS
    return out
