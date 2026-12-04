"""Goldens of the released checkpoint over the health check's long passage.

    uv run python real_golden.py --dir <dir> [--layers 4|40] [--mode pinned|released]
                                 [--path call|steps] [--device cpu|cuda]

Writes `<dir>/golden/reference-<mode>-<path>-L<layers>.safetensors`:

- `tokens`: the 2,600-token passage of `health_check.py` (the licence's first
  1,024 tokens, `<|endoftext|>`, the licence again), so queries past position 2,052 select
  and the n-gram context resets once;
- `top1`: the most likely next token at every position; `logits`: the last
  `TAIL` positions' logits; `streams`: those positions' streams after every
  layer (`stream.{i}`);
- `route.{i}`, `route_weight.{i}`: every layer's chosen experts (rank order)
  and weights at every position; `selection.{i}`: every sparse-attention
  layer's selected positions, ascending, padded with -1;
- with all 40 layers and `--mode pinned`, `mtp.*`: the drafter after the
  passage, as the fixture's goldens.

`--path call` runs the passage as one call; `--path steps` runs its first
`STEPS_FIRST` tokens as one call and the rest one token per call. Modes:

- `pinned` (CPU): the oracle the Rust forward equals bit for bit;
- `released` (`--device cuda`, all 40 layers): Transformers as released,
  nothing pinned or emulated. `compare_goldens.py` measures its two paths
  against each other (router and indexer flip rates) and against `pinned`.
"""

from __future__ import annotations

import argparse
import resource
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import torch  # noqa: E402

from qwen4_golden import health, reference, st, upstream  # noqa: E402

TAIL = 32
STEPS_FIRST = 2048
MTP_STEPS = 4


def log(msg: str) -> None:
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20
    print(f"[{time.strftime('%H:%M:%S')}] {msg} (peak RSS {rss:.1f} GB)", flush=True)


def i32(t) -> tuple:
    return st.entry(torch.as_tensor(t).to(torch.int32).contiguous())


def bf16(t: torch.Tensor) -> tuple:
    return st.entry(t.to(torch.bfloat16).contiguous())


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", type=Path, required=True)
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--mode", choices=["pinned", "released"], default="pinned")
    ap.add_argument("--path", choices=["call", "steps"], default="call")
    ap.add_argument("--device", default="cpu")
    a = ap.parse_args()
    full = a.layers == 40
    upstream.check_dir(a.dir, "full" if full else "prefix")
    tokens = health.sequences(a.dir)["long.tokens"]
    began = time.time()
    if a.mode == "pinned":
        assert a.device == "cpu", "the pinned reference runs on a CPU"
        from qwen4_golden import pinned_ops

        pinned_ops.install()
        model, mtp = reference.load(a.dir, None if full else list(range(a.layers)), mtp=full)
    else:
        assert full, "the released model runs whole"
        model, mtp = reference.load_released(a.dir, a.device), None
    log(f"loaded in {time.time() - began:.0f} s")
    began = time.time()
    if a.path == "call":
        run = reference.prefill(model, tokens, a.device)
    else:
        run = reference.stepwise(model, tokens, STEPS_FIRST, a.device)
    log(f"{a.path}: {len(tokens)} tokens in {time.time() - began:.0f} s")
    logits = run["logits"].float()
    out = {
        "tokens": i32(tokens),
        "top1": i32([int((r == r.max()).nonzero()[0]) for r in logits]),
        "logits": bf16(run["logits"][-TAIL:]),
    }
    for i, s in enumerate(run["streams"]):
        out[f"stream.{i}"] = bf16(s[-TAIL:])
    for i, (idx, w) in enumerate(run["routes"]):
        out[f"route.{i}"] = i32(idx)
        out[f"route_weight.{i}"] = bf16(w)
    for i, sel in run["selections"].items():
        out[f"selection.{i}"] = i32(sel)
    if mtp is not None and a.path == "call":
        began = time.time()
        d = reference.drafts(model, mtp, tokens, run["streams"][-1], run["logits"], MTP_STEPS)
        out["mtp.next"] = i32([d["next"]])
        out["mtp.step0.logits"] = bf16(d["step0.logits"][-TAIL:])
        for k, (s, lg) in enumerate(d["steps"], start=1):
            out[f"mtp.step{k}.streams"] = bf16(s)
            out[f"mtp.step{k}.logits"] = bf16(lg)
        out["mtp.drafts"] = i32(d["drafts"])
        log(f"drafter: next {d['next']}, drafts {d['drafts']} in {time.time() - began:.0f} s")
    name = f"reference-{a.mode}-{a.path}-L{a.layers}.safetensors"
    log(f"wrote {health.write(a.dir, name, out)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
