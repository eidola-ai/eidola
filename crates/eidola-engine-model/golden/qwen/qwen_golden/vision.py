"""The released vision encoder as the oracle: Transformers' `Qwen3_5VisionModel`
built from a checkpoint's `vision_config` and `model.visual.*` tensors, and the
images the goldens run.

Qwen4's vision classes are the same code under other names, so its checkpoint
runs through the same one."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from . import st

PREFIX = "model.visual."


def drawing(rows: int, columns: int) -> np.ndarray:
    """An image of `rows` by `columns` image tokens: gradients, a disc, fine lines."""
    height, width = rows * 32, columns * 32
    y, x = np.mgrid[0:height, 0:width].astype(np.int64)
    rgb = np.stack([x * 255 // (width - 1), y * 255 // (height - 1), (x + 2 * y) % 256], -1)
    rgb[(x // 24 + y // 24) % 5 == 0] = [250, 250, 245]
    rgb[((x // 24 + y // 24) % 5 == 0) & ((x * 7 + y * 3) % 11 < 3)] = [10, 10, 30]
    rgb[(x - width // 2) ** 2 + (y - height // 2) ** 2 < (min(width, height) // 4) ** 2] = [220, 30, 40]
    return rgb.astype(np.uint8)


def patches(rgb: np.ndarray) -> tuple[torch.Tensor, torch.Tensor]:
    """What the image processor returns for an image already at its grid's size:
    `pixel_values` in f32 and `image_grid_thw`. `eidola-engine-image`'s fixtures
    hold this layout to the processor's own output."""
    rows, columns = rgb.shape[0] // 16, rgb.shape[1] // 16
    v = (torch.from_numpy(rgb.copy()).permute(2, 0, 1).float() - 127.5) / 127.5
    v = v.view(3, rows // 2, 2, 16, columns // 2, 2, 16).permute(1, 4, 2, 5, 0, 3, 6)
    v = v[:, :, :, :, :, None].expand(-1, -1, -1, -1, -1, 2, -1, -1)
    return v.reshape(rows * columns, 3 * 2 * 16 * 16), torch.tensor([[1, rows, columns]])


def files(directory: Path) -> list[str]:
    """The checkpoint's files that hold the encoder."""
    index = json.loads((directory / "model.safetensors.index.json").read_text())["weight_map"]
    return sorted({file for name, file in index.items() if name.startswith(PREFIX)})


def load(directory: Path, weight_files: list[str], attention: str, dtype=torch.bfloat16):
    from transformers.models.qwen3_5 import modeling_qwen3_5 as mq
    from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5VisionConfig

    raw = json.loads((directory / "config.json").read_text())["vision_config"]
    raw.pop("model_type")
    assert raw.pop("deepstack_visual_indexes") == []
    cfg = Qwen3_5VisionConfig(**raw)
    cfg._attn_implementation = attention
    with torch.device("meta"):
        model = mq.Qwen3_5VisionModel(cfg)
    state = {}
    for file in weight_files:
        for name, e in st.read_file(directory / file).items():
            if name.startswith(PREFIX):
                assert e.dtype == "BF16", (name, e.dtype)
                state[name[len(PREFIX) :]] = e.tensor().to(dtype)
    model.load_state_dict(state, strict=True, assign=True)
    model.rotary_emb = mq.Qwen3_5VisionRotaryEmbedding(cfg)
    return model.eval()


@torch.no_grad()
def run(model, rgb: np.ndarray):
    """(each layer's input and the last one's output, the embeddings)."""
    streams = []
    hooks = [b.register_forward_pre_hook(lambda _m, a: streams.append(a[0].clone())) for b in model.blocks]
    pixels, grid = patches(rgb)
    out = model(pixels, grid_thw=grid)
    for h in hooks:
        h.remove()
    return [*streams, out.last_hidden_state], out.pooler_output
