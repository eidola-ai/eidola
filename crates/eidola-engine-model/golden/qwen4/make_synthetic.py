"""Rewrite the committed synthetic fixture and its goldens.

    uv run python make_synthetic.py [--out <dir>]

Writes `config.json`, `model.safetensors` (seeded random weights in the
checkpoint's storage formats, `qwen4_golden/synthetic.py`) and
`golden.safetensors`: the released model code's outputs, with the unspecified
operations pinned (`qwen4_golden/pinned_ops.py`), for a fixed token sequence.
The bytes are a function of the code alone. It fails unless the model code's
one-token calls equal its one call bit for bit.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import torch  # noqa: E402

from qwen4_golden import pinned_ops, reference, st, synthetic  # noqa: E402

HERE = Path(__file__).resolve().parent
DEFAULT_OUT = HERE.parent.parent / "tests" / "fixtures" / "qwen4_tiny"


def bf16(t: torch.Tensor) -> tuple:
    assert t.dtype == torch.bfloat16, t.dtype
    return st.entry(t.contiguous())


def i32(t) -> tuple:
    return st.entry(torch.as_tensor(t).to(torch.int32).contiguous())


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    a = ap.parse_args()
    torch.set_num_threads(1)
    pinned_ops.install()
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "config.json").write_text(json.dumps(synthetic.CONFIG, indent=2) + "\n")
    st.write_file(a.out / "model.safetensors", synthetic.weights())

    model, mtp = reference.load(a.out)
    tokens = synthetic.tokens()
    golden: dict = {"tokens": i32(tokens)}

    one = reference.prefill(model, tokens)
    golden["prefill.logits"] = bf16(one["logits"])
    golden["prefill.mixed"] = bf16(one["mixed"])
    for i, s in enumerate(one["streams"]):
        golden[f"prefill.stream.{i}"] = bf16(s)
    for i, (idx, w) in enumerate(one["routes"]):
        golden[f"prefill.route.{i}"] = i32(idx)
        golden[f"prefill.route_weight.{i}"] = bf16(w)
    for i, sel in one["selections"].items():
        golden[f"prefill.selection.{i}"] = i32(sel)
    states = reference.deltanet_states(model, one["cache"])
    for i, (conv, rec) in states.items():
        golden[f"state.{i}.conv"] = bf16(conv)
        golden[f"state.{i}.recurrent"] = st.entry(rec)

    attention = reference.attention_states(model, one["cache"], len(tokens))
    for i, parts in attention.items():
        for k, t in parts.items():
            golden[f"state.{i}.{k}"] = bf16(t)

    step = reference.stepwise(model, tokens, synthetic.STEP_FIRST)
    golden["step.logits"] = bf16(step["logits"])
    same = {
        "logits": torch.equal(step["logits"], one["logits"]),
        "streams": all(torch.equal(x, y) for x, y in zip(step["streams"], one["streams"])),
        "routes": all(torch.equal(x[0], y[0]) and torch.equal(x[1], y[1]) for x, y in zip(step["routes"], one["routes"])),
        "selections": all(torch.equal(step["selections"][k], one["selections"][k]) for k in one["selections"]),
        "deltanet states": all(
            torch.equal(c, states[i][0]) and torch.equal(r, states[i][1])
            for i, (c, r) in reference.deltanet_states(model, step["cache"]).items()
        ),
        "attention states": all(
            torch.equal(t, attention[i][k])
            for i, parts in reference.attention_states(model, step["cache"], len(tokens)).items()
            for k, t in parts.items()
        ),
    }
    print(f"stepwise equals one call: {same}")
    assert all(same.values()), "the model code's one-token calls differ from its one call"

    d = reference.drafts(model, mtp, tokens, one["streams"][-1], one["logits"], synthetic.MTP_STEPS)
    golden["mtp.next"] = i32([d["next"]])
    golden["mtp.step0.streams"] = bf16(d["step0.streams"])
    golden["mtp.step0.logits"] = bf16(d["step0.logits"])
    for k, (s, lg) in enumerate(d["steps"], start=1):
        golden[f"mtp.step{k}.streams"] = bf16(s)
        golden[f"mtp.step{k}.logits"] = bf16(lg)
    golden["mtp.drafts"] = i32(d["drafts"])
    print(f"next {d['next']}, drafts {d['drafts']}")

    st.write_file(a.out / "golden.safetensors", golden)
    for name in ("config.json", "model.safetensors", "golden.safetensors"):
        data = (a.out / name).read_bytes()
        print(f"{name}: {len(data)} bytes, sha256 {hashlib.sha256(data).hexdigest()}")


if __name__ == "__main__":
    main()
