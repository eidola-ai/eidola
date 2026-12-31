"""The released model code as the oracle: Transformers' `muse_glimmer`
modules, built from a checkpoint directory, run on a CPU with the unspecified
operations pinned (`pinned_ops`).

The model is `MuseGlimmerForConditionalGeneration` as Transformers v5.27.1
defines it, called with token ids alone; its vision modules are dropped after
construction and their tensors never read. A BF16 checkpoint runs the model
code's own `nn.Linear`s. In an NVFP4 checkpoint each quantised projection is an
`nvfp4.Nvfp4Linear` over the stored tensors, and the embedding table is decoded
a row at a time in front of the model code's own embedding norm: Transformers
does not read this format, so its arithmetic is vLLM's (`nvfp4`).

With no image given the model code embeds an image or video placeholder as
token 0, and so does this.
"""

from __future__ import annotations

import json
from pathlib import Path

import torch
from torch import nn

from . import st
from .drafter import Drafter
from .nvfp4 import Nvfp4Linear, Nvfp4Weight

PREFIX = "model.language_model."


def argmax(row: torch.Tensor) -> int:
    """The most likely token, ties to the lower id."""
    return int((row == row.max()).nonzero()[0])


class Embedding(nn.Module):
    """The NVFP4 table's rows, then the model code's embedding norm."""

    def __init__(self, table: Nvfp4Weight, norm: nn.Module):
        super().__init__()
        self.table, self.embed_norm = table, norm

    def raw(self, ids):
        return self.table.rows(ids)

    def forward(self, ids):
        return self.embed_norm(self.raw(ids))


def _entries(directory: Path) -> dict[str, st.Entry]:
    out: dict[str, st.Entry] = {}
    for file in sorted(directory.glob("*.safetensors")):
        if not file.name.startswith("golden"):
            out.update(st.read_file(file))
    return out


def _quantised(entries: dict[str, st.Entry], name: str, kind):
    """The NVFP4 weight `name`, or None where it is stored in BF16."""
    if f"{name}.weight_scale" not in entries:
        return None
    parts = {k: entries[f"{name}.{k}"].tensor() for k in ("weight", "weight_scale", "weight_scale_2")}
    if f"{name}.input_scale" in entries:
        parts["input_scale"] = entries[f"{name}.input_scale"].tensor()
    return kind(**parts)


def load(directory: Path, layers: int | None = None):
    """The model from a checkpoint directory, cut to its first `layers`
    layers. `pinned_ops.install()` must have run."""
    from transformers.models.muse_glimmer import modeling_muse_glimmer as mg
    from transformers.models.muse_glimmer.configuration_muse_glimmer import MuseGlimmerConfig

    raw = json.loads((directory / "config.json").read_text())
    raw.pop("quantization_config", None)
    cfg = MuseGlimmerConfig.from_dict(raw)
    text = cfg.text_config
    if layers is not None:
        text.num_hidden_layers = layers
        text.layer_types = text.layer_types[:layers]
        text.layer_rope_theta = text.layer_rope_theta[:layers]
    cfg._attn_implementation = "eager"
    text._attn_implementation = "eager"
    cfg.dtype = text.dtype = torch.bfloat16
    with torch.device("meta"):
        model = mg.MuseGlimmerForConditionalGeneration(cfg).to(torch.bfloat16)
    for name in ("vision_tower", "vision_adapter", "vision_projection"):
        delattr(model.model, name)
    entries = _entries(directory)
    for name, module in list(model.named_modules()):
        if not isinstance(module, (nn.Linear, nn.Embedding)):
            continue
        parent, _, leaf = name.rpartition(".")
        if isinstance(module, nn.Embedding):
            table = _quantised(entries, name, Nvfp4Weight)
            new = None if table is None else Embedding(table, module.embed_norm)
        else:
            new = _quantised(entries, name, Nvfp4Linear)
        if new is not None:
            setattr(model.get_submodule(parent), leaf, new)
    state = {n: entries[n].tensor() for n, _ in model.named_parameters()}
    model.load_state_dict(state, strict=True, assign=True)
    # Non-persistent buffers were built on the meta device: rebuild the RoPE
    # frequencies (under the pins) on the CPU.
    model.model.language_model.rotary_emb = mg.MuseGlimmerTextRotaryEmbedding(text)
    for n, p in list(model.named_parameters()) + list(model.named_buffers()):
        assert p.device.type == "cpu", f"{n} was never assigned"
    return model.eval()


def raw_embed(model, ids: torch.Tensor) -> torch.Tensor:
    """The embedding rows without the model's embedding norm."""
    table = model.model.language_model.embed_tokens
    if isinstance(table, Embedding):
        return table.raw(ids)
    return nn.functional.embedding(ids, table.weight)


def load_drafter(directory: Path, model) -> Drafter:
    config = json.loads((directory / "config.json").read_text())
    entries = _entries(directory)
    modules, tensors = {}, {}
    for name in [n.removesuffix(".weight") for n in entries if n.endswith(("_proj.weight", "fc.weight", "projection.weight"))]:
        module = _quantised(entries, name, Nvfp4Linear)
        if module is None:
            weight = entries[f"{name}.weight"].tensor()
            module = lambda x, w=weight: nn.functional.linear(x, w)  # noqa: E731
        modules[name] = module
    for name, e in entries.items():
        if e.dtype == "BF16":
            tensors[name] = e.tensor()
    return Drafter(config, modules, tensors, lambda ids: raw_embed(model, ids), model.lm_head)


class Recorder:
    """Every decoder layer's output stream, and the head's input."""

    def __init__(self, model):
        text = model.model.language_model
        self.streams: list[list[torch.Tensor]] = [[] for _ in text.layers]
        self.normed: list[torch.Tensor] = []
        self.hooks = [text.norm.register_forward_hook(lambda _m, _i, out: self.normed.append(out[0].clone()))]
        for k, layer in enumerate(text.layers):
            self.hooks.append(layer.register_forward_hook(lambda _m, _i, out, k=k: self.streams[k].append(out[0].clone())))

    def close(self):
        for h in self.hooks:
            h.remove()
        return [torch.cat(s) for s in self.streams], torch.cat(self.normed)


@torch.no_grad()
def run(model, tokens: list[int], chunks: list[int] | None = None, logits_to_keep: int = 0) -> dict:
    """The sequence through one cache, in calls of the given lengths (one call
    by default): logits (every row, or the last `logits_to_keep` of each call),
    the head's input, every layer's stream, and the cache."""
    rec, cache, rows, at = Recorder(model), None, [], 0
    for n in chunks or [len(tokens)]:
        out = model(input_ids=torch.tensor([tokens[at : at + n]]), cache=cache, use_cache=True,
                    logits_to_keep=logits_to_keep)
        cache, at = out.cache, at + n
        rows.append(out.logits[0])
    assert at == len(tokens)
    streams, normed = rec.close()
    return {"logits": torch.cat(rows), "normed": normed, "streams": streams, "cache": cache}


def cached(cache, layer: int) -> tuple[torch.Tensor, torch.Tensor]:
    """A layer's cached keys and values, `[positions, kv heads * head dim]`. A
    windowed layer's cache holds only the positions its next query can see."""
    c = cache.layers[layer]
    return tuple(t[0].transpose(0, 1).flatten(1).contiguous() for t in (c.keys, c.values))
