"""Rewrite the committed synthetic fixtures and their goldens.

    uv run python make_synthetic.py [--out <dir>]

For each size writes `config.json`, `model.safetensors` and `drafter/`
(seeded random weights in the checkpoint's storage formats,
`muse_golden/synthetic.py`) and `golden.safetensors`: the released model code's
outputs, and the rebuilt drafter's, with the unspecified operations pinned
(`muse_golden/pinned_ops.py`), for a fixed token sequence. The bytes are a
function of the code alone. It fails unless the model code's one-token calls
equal its one call bit for bit, and unless what the fixture plants happens.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import torch  # noqa: E402

from muse_golden import nvfp4, pinned_ops, reference, st, synthetic  # noqa: E402

FIXTURES = Path(__file__).resolve().parent.parent.parent / "tests" / "fixtures"


def i32(t) -> tuple:
    return st.entry(torch.as_tensor(t).to(torch.int32).contiguous())


def dump(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, indent=2) + "\n")


def planted(model, run: dict, tokens: list[int], fmt: str) -> None:
    """What the fixture is built to exercise, exercised."""
    logits = run["logits"].float()
    assert float(logits.abs().max()) == 20.0 and int((logits.abs() > 19).sum()) > 0.01 * logits.numel(), "the soft cap"
    a, b = synthetic.TIED
    best = logits.amax(-1)
    assert torch.equal(logits[:, a], logits[:, b]) and bool((logits[:, a] == best).any()), "tied rows"
    assert synthetic.IMAGE_TOKEN in tokens
    if fmt == "nvfp4":
        seen = {"zero": 0, "saturated": 0}
        down = model.model.language_model.layers[0].mlp.down_proj
        real = nvfp4.quantise_input

        def watch(x, scale):
            q, s = real(x, scale)
            seen["zero"] += int((s == 0).sum())
            seen["saturated"] += int((s == 448).sum())
            return q, s

        nvfp4.quantise_input = watch
        reference.run(model, tokens)
        nvfp4.quantise_input = real
        assert down.input_scale is not None and min(seen.values()) > 0, seen


def draft(golden: dict, name: str, model, drafter, run: dict, n: int, drafts: int, anchor: int | None = None) -> bool:
    """The drafter after the target ran `n` positions, from `anchor` or the
    target's best token. Whether the tied tokens
    are among a row's candidates."""
    taps = torch.cat([run["streams"][i][:n] for i in synthetic.TAPS], dim=-1)
    context = drafter.context(taps)
    anchor = reference.argmax(run["logits"][n - 1]) if anchor is None else anchor
    d = drafter.block(anchor, context, drafts)
    for i, (k, v) in enumerate(context):
        golden[f"{name}.context.{i}.keys"] = st.entry(k.transpose(0, 1).flatten(1).contiguous())
        golden[f"{name}.context.{i}.values"] = st.entry(v.transpose(0, 1).flatten(1).contiguous())
    golden[f"{name}.anchor"] = i32([anchor])
    for key in ("normed", "logits", "scores"):
        golden[f"{name}.{key}"] = st.entry(d[key].contiguous())
    for key in ("candidates", "drafts"):
        golden[f"{name}.{key}"] = i32(d[key])
    best = d["candidates"][:, 0].tolist()
    print(f"  {name}: anchor {anchor}, drafts {d['drafts'].tolist()}, unary best {best}")
    assert d["drafts"].tolist() != best, "the selector changes nothing"
    pairs = (synthetic.TIED, synthetic.OPPOSED)
    return any(set(p) <= set(row) for row in d["candidates"].tolist() for p in pairs)


def make(out: Path, size: synthetic.Size) -> None:
    (out / "drafter").mkdir(parents=True, exist_ok=True)
    dump(out / "config.json", synthetic.config(size))
    dump(out / "drafter" / "config.json", synthetic.drafter_config(size))
    st.write_file(out / "model.safetensors", synthetic.weights(size))
    st.write_file(out / "drafter" / "model.safetensors", synthetic.drafter_weights(size))
    model = reference.load(out)
    drafter = reference.load_drafter(out / "drafter", model)
    tokens = synthetic.tokens()
    one = reference.run(model, tokens)
    step = reference.run(model, tokens, [1] * len(tokens))
    same = torch.equal(one["logits"], step["logits"]) and all(map(torch.equal, one["streams"], step["streams"]))
    assert same, "the model code's one-token calls differ from its one call"
    planted(model, one, tokens, size.fmt)
    golden = {"tokens": i32(tokens), "logits": st.entry(one["logits"]), "normed": st.entry(one["normed"])}
    for i, s in enumerate(one["streams"]):
        golden[f"stream.{i}"] = st.entry(s)
        # One call's cache: a windowed layer keeps the last `window - 1` positions.
        golden[f"cache.{i}.keys"], golden[f"cache.{i}.values"] = map(st.entry, reference.cached(one["cache"], i))
    tied = [
        draft(golden, "draft", model, drafter, one, len(tokens), size.block - 1),
        draft(golden, "short", model, drafter, one, synthetic.SHORT, size.block - 1),
    ]
    at = tokens.index(synthetic.IMAGE_TOKEN)
    draft(golden, "placeholder", model, drafter, one, at, size.block - 1, synthetic.IMAGE_TOKEN)
    assert any(tied), "no tie among the candidates"
    st.write_file(out / "golden.safetensors", golden)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=FIXTURES)
    a = ap.parse_args()
    torch.set_num_threads(1)
    pinned_ops.install()
    for name, size in synthetic.SIZES.items():
        print(name)
        make(a.out / name, size)
        for file in sorted((a.out / name).rglob("*")):
            if file.is_file():
                data = file.read_bytes()
                print(f"  {file.relative_to(a.out / name)}: {len(data)} bytes, sha256 {hashlib.sha256(data).hexdigest()}")


if __name__ == "__main__":
    main()
