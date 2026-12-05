"""The released model code as the oracle: Transformers' `qwen4_moe` modules,
built from a checkpoint directory, run on a CPU with the unspecified
operations pinned (`pinned_ops`).

The text model is `Qwen4MoeForCausalLM` exactly as Transformers v5.26.0
defines it, with the two modules its FP8 quantiser would swap in:

- each layer's routed experts are Transformers' `FP8Experts` holding the
  checkpoint's E4M3 weights and F32 block scales (each expert's `gate_proj`
  and `up_proj` concatenated into `gate_up_proj`, as the quantiser's loader
  does), dispatched to `fp8_batched_mm_experts_forward`: per row the BF16
  product of the expert output and its routing weight, the `top_k` products
  summed in f32 in rank order, one BF16 rounding;
- the n-gram table is Transformers' `FP8Embedding`, its row shards
  concatenated in order.

Every other projection is the model code's own BF16 `nn.Linear`. The weights
are assigned directly from the safetensors files (the quantiser, which needs a
GPU, is not involved); the vision tower is not read.

Transformers has no drafter (`_keys_to_ignore_on_load_unexpected` drops
`mtp.*`). `Mtp` rebuilds the one vLLM serves for this model
(`vllm/models/qwen4_exp/nvidia/mtp.py`, `Qwen4ExpMultiTokenPredictor`) from
Transformers' own classes:

1. `pre_fc_norm_embedding` of the token's embedding (the shared
   `embed_tokens`) and `pre_fc_norm_hidden` of the four-stream state, each a
   zero-centred RMS norm, the second over all `hc_count · hidden` values at
   once;
2. `fc_embedding` of the first; `fc_hidden` of each stream of the second;
3. the block output of step 2's embedding added to every stream with unit
   weight (vLLM's combine with no injection);
4. one decoder layer of the sparse-attention kind with its own cache and no
   n-gram injection: Transformers' `Qwen4MoeTextDecoderLayer` built from the
   text config with that one layer type, its RoPE the text model's at the
   row's position;
5. the layer's output streams are the next step's state; the drafter's
   `hyper_connection_mixer` (no injection weight) collapses them for the text
   model's head.

vLLM can let later draft steps reuse the first step's indexer selection
(`index_share_for_mtp_iteration`); the oracle does not: each step's indexer
selects for itself.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path

import torch
from torch import nn

from . import st

PREFIX = "model.language_model."


def text_config(directory: Path, layers: list[int] | None = None):
    from transformers.models.qwen4_moe.configuration_qwen4_moe import Qwen4MoeConfig

    raw = json.loads((directory / "config.json").read_text())
    raw.pop("quantization_config", None)
    cfg = Qwen4MoeConfig.from_dict(raw).text_config
    if layers is not None:
        assert layers == list(range(len(layers))), "a truncation keeps the first layers"
        cfg.layer_types = cfg.layer_types[: len(layers)]
        cfg.num_hidden_layers = len(layers)
        cfg.ple_layer_ids = [i for i in cfg.ple_layer_ids if i <= len(layers)]
    cfg._attn_implementation = "eager"
    cfg.dtype = torch.bfloat16
    return cfg


def _experts_class():
    from transformers.integrations import finegrained_fp8 as f8

    class Experts(f8.FP8Experts):
        """`FP8Experts` dispatched to the batched path."""

        has_post_expert_norm = False
        _is_expert_parallel = False

        def forward(self, hidden_states, top_k_index, top_k_weights):
            return f8.fp8_batched_mm_experts_forward(self, hidden_states, top_k_index, top_k_weights)

    return Experts


def _quantised_modules(module: nn.Module, cfg) -> None:
    from transformers.integrations.finegrained_fp8 import FP8Embedding

    experts = _experts_class()
    for name, child in list(module.named_modules()):
        parent_name, _, leaf = name.rpartition(".")
        if leaf == "experts" and name.endswith("mlp.experts"):
            setattr(module.get_submodule(parent_name), leaf, experts(cfg, block_size=(128, 128)))
        elif name.endswith("ple_embedding.ngram_embedding"):
            setattr(module.get_submodule(parent_name), leaf, FP8Embedding(child.num_embeddings, child.embedding_dim))


def _experts_state(entries: dict[str, st.Entry], prefix: str, n: int) -> dict[str, torch.Tensor]:
    """`{prefix}experts.{e}.{proj}.*` → the stacked `FP8Experts` parameters."""

    def get(e, proj, what):
        return entries.pop(f"{prefix}experts.{e}.{proj}.{what}").tensor()

    gate_up, gate_up_s, down, down_s = [], [], [], []
    for e in range(n):
        gate_up.append(torch.cat([get(e, "gate_proj", "weight"), get(e, "up_proj", "weight")]))
        gate_up_s.append(torch.cat([get(e, "gate_proj", "weight_scale_inv"), get(e, "up_proj", "weight_scale_inv")]))
        down.append(get(e, "down_proj", "weight"))
        down_s.append(get(e, "down_proj", "weight_scale_inv"))
    return {
        "gate_up_proj": torch.stack(gate_up),
        "gate_up_proj_scale_inv": torch.stack(gate_up_s),
        "down_proj": torch.stack(down),
        "down_proj_scale_inv": torch.stack(down_s),
    }


def _state_dict(entries: dict[str, st.Entry], cfg) -> tuple[dict, dict]:
    """(text model state, drafter state) in the modules' own names. Layers past
    a truncation and the vision tower are not read."""
    keep = set(range(cfg.num_hidden_layers))

    def local(name: str) -> tuple[dict, str] | None:
        if name.startswith(PREFIX):
            name = "model." + name[len(PREFIX) :]
            if name.startswith("model.layers.") and int(name.split(".")[2]) not in keep:
                return None
            return sd, name
        if name == "lm_head.weight":
            return sd, name
        if name.startswith("mtp."):
            return mtp_sd, name[4:]
        return None

    sd, mtp_sd = {}, {}
    for p in sorted({n.split("experts.")[0] for n in entries if ".mlp.experts." in n}):
        target = local(p + "experts")
        if target is None:
            continue
        for k, t in _experts_state(entries, p, cfg.num_experts).items():
            target[0][f"{target[1]}.{k}"] = t
    shards: dict[str, dict[int, torch.Tensor]] = {}
    for name in [n for n in entries if ".ngram_embedding.shard_" in n]:
        head, _, rest = name.partition(".shard_")
        shards.setdefault(head, {})[int(rest.split(".")[0])] = entries.pop(name).tensor()
    for head, parts in shards.items():
        assert sorted(parts) == list(range(len(parts))), head
        target = local(head)
        if target is not None:
            target[0][f"{target[1]}.weight"] = torch.cat([parts[i] for i in range(len(parts))])
    for name, e in entries.items():
        target = local(name)
        if target is not None and ".mlp.experts." not in name:
            target[0][target[1]] = e.tensor()
    return sd, mtp_sd


class Mtp(nn.Module):
    """vLLM's drafter composition from Transformers' modules (see the module
    docstring). Parameter names are the checkpoint's under `mtp.`."""

    def __init__(self, cfg):
        super().__init__()
        from transformers.models.qwen4_moe import modeling_qwen4_moe as mq

        h, eps, n = cfg.hidden_size, cfg.rms_norm_eps, cfg.hc_count
        self.cfg = copy.deepcopy(cfg)
        self.cfg.layer_types = ["indexed_attention"]
        self.cfg.num_hidden_layers = 1
        self.cfg.ple_layer_ids = []
        self.pre_fc_norm_embedding = mq.Qwen4MoeTextRMSNorm(h, eps=eps)
        self.pre_fc_norm_hidden = mq.Qwen4MoeTextRMSNorm(n * h, eps=eps)
        self.fc_embedding = nn.Linear(h, h, bias=False)
        self.fc_hidden = nn.Linear(h, h, bias=False)
        self.layers = nn.ModuleList([mq.Qwen4MoeTextDecoderLayer(self.cfg, 0)])
        self.hyper_connection_mixer = mq.Qwen4MoeTextGatedResidual(self.cfg, use_combine=False)
        self.hc_count = n

    def new_cache(self):
        from transformers import DynamicCache

        return DynamicCache(config=self.cfg)

    @torch.no_grad()
    def forward(self, model, tokens: torch.Tensor, hidden: torch.Tensor, start: int, cache):
        """Rows at positions `start..`, each the embedding of `tokens[r]` with
        the four-stream state `hidden[r]`, through the drafter's own `cache`
        (which holds exactly the positions before `start`): (output streams,
        mixed, logits)."""
        from transformers.masking_utils import create_compression_mask

        n, t = self.hc_count, tokens.numel()
        embeds = self.fc_embedding(self.pre_fc_norm_embedding(model.model.embed_tokens(tokens[None])))
        hn = self.pre_fc_norm_hidden(hidden[None])
        h = self.fc_hidden(hn.unflatten(-1, (n, -1)))
        x = (h + embeds.unsqueeze(-2)).flatten(-2)
        positions = torch.arange(start, start + t)
        cos_sin = model.model.rotary_emb(x, positions[None, None, :].expand(3, 1, -1))
        mask = create_compression_mask(config=self.cfg, inputs_embeds=x, attention_mask=None, cache=cache)
        out = self.layers[0](x, position_embeddings=cos_sin, attention_mask=mask, conv_mask=None, cache=cache)
        mixed = self.hyper_connection_mixer(out)
        return out[0], mixed[0], model.lm_head(mixed)[0]


def load(directory: Path, layers: list[int] | None = None, mtp: bool = True):
    """(model, mtp or None) from a checkpoint directory. `pinned_ops.install()`
    must have run."""
    from transformers.models.qwen4_moe import modeling_qwen4_moe as mq

    cfg = text_config(directory, layers)
    with torch.device("meta"):
        model = mq.Qwen4MoeForCausalLM(cfg)
        drafter = Mtp(cfg) if mtp else None
        _quantised_modules(model, cfg)
        if drafter is not None:
            _quantised_modules(drafter, cfg)
    entries: dict[str, st.Entry] = {}
    for file in sorted(directory.glob("*.safetensors")):
        if file.name != "golden.safetensors":
            entries.update(st.read_file(file))
    if not mtp:
        entries = {k: v for k, v in entries.items() if not k.startswith("mtp.")}
    sd, mtp_sd = _state_dict(entries, cfg)
    model.load_state_dict(sd, strict=True, assign=True)
    # Non-persistent buffers were built on the meta device: rebuild the RoPE
    # frequencies (under the pins) on the CPU.
    model.model.rotary_emb = mq.Qwen4MoeTextRotaryEmbedding(config=cfg)
    assert model.lm_head.weight.data_ptr() != model.model.embed_tokens.weight.data_ptr()
    model.eval()
    if drafter is not None:
        drafter.load_state_dict(mtp_sd, strict=True, assign=True)
        drafter.eval()
    for m in (model, drafter):
        if m is None:
            continue
        for n, p in list(m.named_parameters()) + list(m.named_buffers()):
            assert p.device.type == "cpu", f"{n} was never assigned"
    _check_ngram_metadata(model, cfg)
    return model, drafter


def _check_ngram_metadata(model, cfg) -> None:
    """The stored hash multipliers and head sizes equal the model code's own
    recomputation from the configuration."""
    from transformers.models.qwen4_moe import modeling_qwen4_moe as mq

    for i, layer in enumerate(model.model.layers):
        if layer.ple is None:
            continue
        e = layer.ple.ple_embedding
        want = mq._build_layer_multipliers(e.unigram_vocab_size, e.ngram_size, e.ple_layer_index, e.seed)
        assert torch.equal(e.layer_multipliers, want), f"layer {i}: stored multipliers differ"
        assert e.ngram_heads_vocab_sizes.tolist() == e.head_vocab_sizes, f"layer {i}: stored head sizes differ"
        assert e.ngram_heads_offsets.tolist() == e.head_offsets, f"layer {i}: stored offsets differ"


class Recorder:
    """Every decoder layer's output streams, every router's choices, every
    indexer's selection."""

    def __init__(self, model):
        layers = model.model.layers
        self.streams: list[list[torch.Tensor]] = [[] for _ in layers]
        self.routes: list[list[tuple[torch.Tensor, torch.Tensor]]] = [[] for _ in layers]
        self.selections: dict[int, list[torch.Tensor]] = {}
        self.hooks = []
        for k, layer in enumerate(layers):
            self.hooks.append(layer.register_forward_hook(lambda _m, _i, out, k=k: self.streams[k].append(out.detach().clone())))
            self.hooks.append(
                layer.mlp.gate.register_forward_hook(
                    lambda _m, _i, out, k=k: self.routes[k].append((out[2].detach().clone(), out[1].detach().clone()))
                )
            )
            attn = getattr(layer, "self_attn", None)
            if attn is not None:
                self.selections[k] = []
                self.hooks.append(
                    attn.indexer.register_forward_hook(lambda _m, _i, out, k=k: self.selections[k].append(out.detach().clone()))
                )

    def take(self):
        streams = [torch.cat(s, dim=1)[0].cpu() for s in self.streams]
        routes = [(torch.cat([i for i, _ in r]).cpu(), torch.cat([w for _, w in r]).cpu()) for r in self.routes]
        selections = {k: selections_of(v) for k, v in self.selections.items()}
        for s in self.streams + self.routes + list(self.selections.values()):
            s.clear()
        return streams, routes, selections

    def close(self) -> None:
        for h in self.hooks:
            h.remove()


def selections_of(calls: list[torch.Tensor]) -> torch.Tensor:
    """Per query, the positions it attends to, ascending, padded with -1:
    `[positions, width]` int32."""
    rows = [sorted(set(r for r in row.tolist() if r >= 0)) for call in calls for row in call[0].cpu()]
    width = max(len(r) for r in rows)
    return torch.tensor([r + [-1] * (width - len(r)) for r in rows], dtype=torch.int32)


@torch.no_grad()
def prefill(model, tokens: list[int], device: str = "cpu"):
    """The whole sequence as one call with a cache: logits, the head's input,
    the streams after the last layer, every layer's streams, routes and
    selections, and the cache."""
    rec = Recorder(model)
    out = model.model(input_ids=torch.tensor([tokens], device=device), use_cache=True)
    mixed = out.last_hidden_state
    logits = model.lm_head(mixed).cpu()
    mixed = mixed.cpu()
    streams, routes, selections = rec.take()
    rec.close()
    return {
        "logits": logits[0],
        "mixed": mixed[0],
        "streams": streams,
        "routes": routes,
        "selections": selections,
        "cache": out.past_key_values,
    }


@torch.no_grad()
def stepwise(model, tokens: list[int], first: int, device: str = "cpu"):
    """A call of the first `first` tokens, then one token per call with the
    cache: the logits, layer streams, routes and selections of every position."""
    rec = Recorder(model)
    out = model.model(input_ids=torch.tensor([tokens[:first]], device=device), use_cache=True)
    rows = [model.lm_head(out.last_hidden_state)[0].cpu()]
    cache = out.past_key_values
    for t in tokens[first:]:
        out = model.model(input_ids=torch.tensor([[t]], device=device), cache=cache, use_cache=True)
        cache = out.past_key_values
        rows.append(model.lm_head(out.last_hidden_state)[0].cpu())
    streams, routes, selections = rec.take()
    rec.close()
    return {"logits": torch.cat(rows), "streams": streams, "routes": routes, "selections": selections, "cache": cache}


def argmax(row: torch.Tensor) -> int:
    """The most likely token, ties to the lower id."""
    m = row.max()
    return int((row == m).nonzero()[0])


@torch.no_grad()
def drafts(model, mtp: Mtp, tokens: list[int], streams: torch.Tensor, logits: torch.Tensor, steps: int):
    """The drafter after the target's call over `tokens` (`streams` its
    pre-final-mixer state, `logits` its logits): step 0 over every position
    `i` with the token at `i + 1` (the target's own choice after the last),
    then `steps - 1` chained steps, each one row at the next position with the
    previous draft and the previous step's output streams."""
    n = len(tokens)
    nxt = argmax(logits[-1])
    cache = mtp.new_cache()
    out, _, lg = mtp(model, torch.tensor(tokens[1:] + [nxt]), streams, 0, cache)
    result = {"next": nxt, "step0.streams": out, "step0.logits": lg, "drafts": [argmax(lg[-1])], "steps": []}
    state = out[-1:]
    for k in range(1, steps):
        out, _, lg = mtp(model, torch.tensor([result["drafts"][-1]]), state, n - 1 + k, cache)
        result["steps"].append((out[0], lg[0]))
        result["drafts"].append(argmax(lg[0]))
        state = out
    return result


def deltanet_states(model, cache) -> dict[int, tuple[torch.Tensor, torch.Tensor]]:
    """Per DeltaNet layer: the last `kernel - 1` raw rows of its convolution
    input `[kernel - 1, channels]` and its recurrent state
    `[value heads, key dim, value dim]`."""
    out = {}
    for i, kind in enumerate(model.config.layer_types):
        if kind != "linear_attention":
            continue
        conv = cache.get_conv_state(i)[0]  # [channels, kernel]
        kernel = model.config.linear_conv_kernel_dim
        out[i] = (conv[:, -(kernel - 1) :].T.contiguous(), cache.get_recurrent_state(i)[0].float())
    return out


def attention_states(model, cache, length: int) -> dict[int, dict[str, torch.Tensor]]:
    """Per sparse-attention layer after `length` positions: its cached keys and
    values `[length, kv heads · head dim]`, the indexer's keys of the complete
    groups `[groups, head dim]`, and the raw indexer keys of the unfinished
    group `[open, head dim]`."""
    out = {}
    group = model.config.indexer_compress_ratio
    for i, kind in enumerate(model.config.layer_types):
        if kind == "linear_attention":
            continue
        layer = cache.layers[i]
        open_rows = length % group
        out[i] = {
            "keys": layer.keys[0].transpose(0, 1).flatten(1)[:length].contiguous(),
            "values": layer.values[0].transpose(0, 1).flatten(1)[:length].contiguous(),
            "index_keys": layer.compressed_states["indexer"][0, : length // group].contiguous(),
            "open_group": layer.compression_tails["indexer"][0, :open_rows, : model.config.indexer_head_dim].contiguous(),
        }
    return out


def load_released(directory: Path, device: str = "cuda"):
    """The model as released on a GPU, nothing pinned or emulated: Transformers'
    own loader, its FP8 quantiser and kernel dispatch, `sdpa` attention. The
    text model and the head, in the shape the helpers above read."""
    from types import SimpleNamespace

    from transformers.models.qwen4_moe import modeling_qwen4_moe as mq

    full = mq.Qwen4MoeForConditionalGeneration.from_pretrained(
        str(directory), dtype=torch.bfloat16, device_map=device, attn_implementation="sdpa"
    )
    full.eval()
    text = full.model.language_model
    return SimpleNamespace(model=text, lm_head=full.lm_head, config=text.config)
