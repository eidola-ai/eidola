"""Rewrite the committed vision fixture and its goldens.

    uv run python make_vision_synthetic.py [--out <dir>]

Writes `tests/fixtures/qwen_vision_tiny/`:

- `config.json` and `model.safetensors`: a checkpoint holding only a vision
  encoder, in seeded random BF16 weights. Three layers of 48 over three heads; a
  5x5 position table, smaller than some images' patch grids and larger than others';
- `golden.safetensors`: for each image (`image.N.rgb`, already at its grid's
  size), the released code's stream before every layer and after the last, and
  its embeddings, with the unspecified operations pinned
  (`qwen_golden/pinned_vision.py`);
- `positions.json`: the three-axis position ids `Qwen3_5Model.get_rope_index` gives
  prompts with no image, one, several, and one at the end, and where the next token
  stands;
- in the golden, `rope.*`: the text model's cosines and sines at some of them.

The bytes are a function of the code alone.
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
import types
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from qwen_golden import pinned_vision, st, synthetic, vision  # noqa: E402

OUT = Path(__file__).resolve().parent.parent.parent / "tests" / "fixtures" / "qwen_vision_tiny"
SEED = 20270102
DEPTH, WIDTH, INNER, SIDE, TEXT = 3, 48, 100, 5, 128
GRIDS = [(1, 1), (2, 3), (5, 2), (3, 7)]
IMAGE = synthetic.IMAGE_TOKEN
START, END = 508, 509


def config() -> dict:
    c = copy.deepcopy(synthetic.CONFIG)
    c["vision_config"] |= {
        "depth": DEPTH, "hidden_size": WIDTH, "intermediate_size": INNER, "num_heads": 3,
        "num_position_embeddings": SIDE * SIDE, "out_hidden_size": TEXT,
    }  # fmt: skip
    # The released rotary geometry.
    c["text_config"]["head_dim"] = 256
    c["text_config"]["rope_parameters"]["mrope_section"] = [11, 11, 10]
    return c


def weights() -> dict:
    rng = np.random.Generator(np.random.PCG64(SEED))

    def draw(*shape, scale, around=0.0):
        v = around + scale * rng.standard_normal(shape, dtype=np.float32)
        return st.entry(torch.from_numpy(v).to(torch.bfloat16))

    out, m = {}, 4 * WIDTH
    shapes = {"patch_embed.proj": (WIDTH, 3, 2, 16, 16), "merger.linear_fc1": (m, m), "merger.linear_fc2": (TEXT, m)}
    norms = ["merger.norm"]
    for i in range(DEPTH):
        b = f"blocks.{i}."
        shapes |= {b + "attn.qkv": (3 * WIDTH, WIDTH), b + "attn.proj": (WIDTH, WIDTH),
                   b + "mlp.linear_fc1": (INNER, WIDTH), b + "mlp.linear_fc2": (WIDTH, INNER)}  # fmt: skip
        norms += [b + "norm1", b + "norm2"]
    for name, shape in shapes.items():
        # Wide enough for attention to favour some patches, and for both tails of a GELU.
        fan = int(np.prod(shape[1:]))
        out[name + ".weight"] = draw(*shape, scale=1.6 / fan**0.5)
        out[name + ".bias"] = draw(shape[0], scale=0.3)
    for name in norms:
        out[name + ".weight"] = draw(WIDTH, scale=0.2, around=1.0)
        out[name + ".bias"] = draw(WIDTH, scale=0.1)
    out["pos_embed.weight"] = draw(SIDE * SIDE, WIDTH, scale=0.5)
    return {vision.PREFIX + k: v for k, v in out.items()}


def prompts() -> dict:
    """Name -> (grids of image tokens, token ids)."""

    def image(rows, columns):
        return [START, *[IMAGE] * (rows * columns), END]

    return {
        "no image": ([], [*range(1, 40)]),
        "one": ([(2, 3)], [1, 2, 3, *image(2, 3), 4, 5, 6, 7]),
        "one first": ([(4, 1)], [*[IMAGE] * 4, 9, 10]),
        "one tall": ([(5, 2)], [1, *image(5, 2), 4]),
        "several": ([(1, 1), (3, 7), (6, 2)], [1, *image(1, 1), *image(3, 7), 2, 3, *image(6, 2), 4, 5]),
        "ends with one": ([(3, 4)], [1, 2, START, *[IMAGE] * 12]),
        "two, the last ends": ([(2, 2), (2, 5)], [1, *image(2, 2), 7, 8, START, *[IMAGE] * 10]),
        "only one": ([(2, 2)], [IMAGE] * 4),
    }


def positions(cfg) -> list[dict]:
    from transformers.models.qwen3_5 import modeling_qwen3_5 as mq

    model = types.SimpleNamespace(config=cfg)
    model.get_vision_position_ids = types.MethodType(mq.Qwen3_5Model.get_vision_position_ids, model)
    cases = []
    for name, (grids, tokens) in prompts().items():
        ids = torch.tensor([tokens])
        thw = torch.tensor([[1, 2 * r, 2 * c] for r, c in grids]) if grids else None
        position_ids, delta = mq.Qwen3_5Model.get_rope_index(model, ids, (ids == IMAGE).int(), image_grid_thw=thw)
        cases.append({
            "name": name, "grids": grids, "tokens": tokens, "positions": position_ids[:, 0].tolist(),
            # A generated token's position is its index plus the delta.
            "next": len(tokens) + int(delta[0, 0]),
        })  # fmt: skip
    return cases


def main() -> None:
    from transformers.models.qwen3_5 import modeling_qwen3_5 as mq
    from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5Config

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=OUT)
    out = ap.parse_args().out
    torch.set_num_threads(1)
    pinned_vision.install()
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(config(), indent=2) + "\n")
    st.write_file(out / "model.safetensors", weights())

    model = vision.load(out, ["model.safetensors"], "eager")
    golden = {}
    for i, (rows, columns) in enumerate(GRIDS):
        rgb = vision.drawing(rows, columns)
        streams, embeddings = vision.run(model, rgb)
        golden[f"image.{i}.rgb"] = st.entry(rgb)
        for k, s in enumerate(streams):
            golden[f"image.{i}.stream.{k}"] = st.entry(s)
        golden[f"image.{i}.embeddings"] = st.entry(embeddings)
        print(rows, columns, [f"{s.float().abs().max():.1f}" for s in streams], f"{embeddings.float().abs().max():.1f}")

    raw = config()
    raw.pop("quantization_config")
    cfg = Qwen3_5Config.from_dict(raw)
    cases = positions(cfg)
    (out / "positions.json").write_text(json.dumps(cases) + "\n")
    at = torch.tensor(next(c for c in cases if c["name"] == "several")["positions"])
    at = torch.cat([at, torch.tensor([[262143, 5], [7, 262000], [90000, 3]])], dim=1)
    cos, sin = mq.Qwen3_5TextRotaryEmbedding(cfg.text_config)(torch.zeros(1, dtype=torch.bfloat16), at[:, None])
    golden["rope.positions"] = st.entry(at.to(torch.int64))
    golden["rope.cos"], golden["rope.sin"] = st.entry(cos[0]), st.entry(sin[0])
    st.write_file(out / "golden.safetensors", golden)


if __name__ == "__main__":
    main()
