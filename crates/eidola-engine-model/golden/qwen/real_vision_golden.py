"""Goldens of the released vision encoder over real weights.

    uv run python real_vision_golden.py --dir <checkpoint dir> --model qwen3.5-2b \\
        [--mode pinned|native|native-f32] [--tokens ROWS COLUMNS] [--ask]

Reads only the files that hold the encoder (`model.visual.*`), each first checked
against the model's recorded list, and runs the image `qwen_golden/vision.py` draws.
Writes `<dir>/golden/vision-<mode>.safetensors`: the image (`rgb`), the stream before
every layer and after the last (`stream.N`), and the embeddings.

- `pinned`: the unspecified operations pinned (`qwen_golden/pinned_vision.py`). Our
  forward equals it bit for bit.
- `native`: PyTorch's own BF16 arithmetic on this CPU and its default attention.
- `native-f32`: the same with every weight and value in f32, so what BF16 itself costs.

`--ask` (Qwen3.5 only) runs no golden. It gives the whole released model the image, with
the pinned golden's embeddings in place of the encoder's output, and prints its answer to
a question about it: whether this encoder is the one the text model was trained with.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import torch  # noqa: E402

from qwen_golden import pinned_ops, pinned_vision, st, upstream, vision  # noqa: E402

QUESTION = "Describe the shape in the middle of this picture and its colour, in one short sentence."


@torch.no_grad()
def ask(directory: Path) -> None:
    from transformers import AutoTokenizer
    from transformers.models.qwen3_5 import modeling_qwen3_5 as mq

    golden = st.read_file(directory / "golden" / "vision-pinned.safetensors")
    embeddings = golden["embeddings"].tensor().clone()
    rows, columns = (side // 32 for side in golden["rgb"].shape[:2])
    model = mq.Qwen3_5ForConditionalGeneration.from_pretrained(directory, dtype=torch.bfloat16, use_kernels=False)
    encoder = model.model.visual
    native = encoder.forward

    def released(*args, **kwargs):
        out = native(*args, **kwargs)
        out.pooler_output = embeddings if swapped else out.pooler_output
        return out

    encoder.forward = released
    tokenizer = AutoTokenizer.from_pretrained(directory)
    messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": QUESTION}]}]
    text = tokenizer.apply_chat_template(messages, add_generation_prompt=True, enable_thinking=False, tokenize=False)
    assert text.count("<|image_pad|>") == 1
    text = text.replace("<|image_pad|>", "<|image_pad|>" * (rows * columns))
    ids = tokenizer(text, add_special_tokens=False, return_tensors="pt").input_ids
    pixels, grid = vision.patches(golden["rgb"].tensor().numpy())
    for swapped in (False, True):
        model.model.rope_deltas = None
        out = model.generate(
            input_ids=ids, pixel_values=pixels, image_grid_thw=grid, max_new_tokens=40, do_sample=False,
            mm_token_type_ids=(ids == model.config.image_token_id).int(),
        )  # fmt: skip
        answer = tokenizer.decode(out[0, ids.size(1) :], skip_special_tokens=True)
        print("the pinned embeddings:" if swapped else "the released encoder: ", answer)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", type=Path, required=True)
    ap.add_argument("--model", choices=sorted(upstream.MODELS), required=True)
    ap.add_argument("--mode", choices=["pinned", "native", "native-f32"], default="pinned")
    ap.add_argument("--tokens", type=int, nargs=2, default=[12, 16], metavar=("ROWS", "COLUMNS"))
    ap.add_argument("--ask", action="store_true")
    a = ap.parse_args()
    upstream.use(a.model)
    for name in ("config.json", "model.safetensors.index.json"):
        upstream.check_file(a.dir / name)
    if a.ask:
        assert a.model.startswith("qwen3.5")
        upstream.check_dir(a.dir, "full")
        return ask(a.dir)
    files = vision.files(a.dir)
    for name in files:
        upstream.check_file(a.dir / name)
    pinned_ops.check_environment()
    if a.mode == "pinned":
        pinned_vision.install()
    dtype = torch.float32 if a.mode == "native-f32" else torch.bfloat16
    model = vision.load(a.dir, files, "eager" if a.mode == "pinned" else "sdpa", dtype)
    rgb = vision.drawing(*a.tokens)
    began = time.time()
    streams, embeddings = vision.run(model, rgb)
    print(f"{a.mode}: {len(streams) - 1} layers over {streams[0].size(0)} patches in {time.time() - began:.0f} s")
    golden = {"rgb": st.entry(rgb), "embeddings": st.entry(embeddings)}
    for i, s in enumerate(streams):
        assert bool(torch.isfinite(s).all()), f"stream {i} holds a value that is not finite"
        golden[f"stream.{i}"] = st.entry(s)
    (a.dir / "golden").mkdir(exist_ok=True)
    st.write_file(a.dir / "golden" / f"vision-{a.mode}.safetensors", golden)


if __name__ == "__main__":
    main()
