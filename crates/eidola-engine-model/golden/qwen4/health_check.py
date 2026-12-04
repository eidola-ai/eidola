"""Is this the model: the checkpoint's health through the reference.

    uv run python health_check.py --dir <dir> [--tokens-only] [--mode pinned|released] [--device cpu|cuda]

Checks every file against `upstream-sha256.json`, then (`qwen4_golden/health.py`):

- next-token accuracy over the first 1,024 tokens of the checkpoint's `LICENSE`
  of at least 0.99 (vLLM serving the released model measured 0.998);
- the same floor over a 2,600-token passage (the licence's first 1,024 tokens, `<|endoftext|>`,
  the licence again), overall and from position 2,052 on, where sparse-attention
  queries select;
- a greedy reply to "What is the capital of France? Answer with one word."
  with thinking off, containing "Paris".

`--tokens-only` writes only the token sequences (`golden/health-tokens.safetensors`,
which the Rust health test reads). Otherwise it writes
`golden/health-<mode>.safetensors`: the sequences, the reference's most likely
token at every position, and its reply. `pinned` is the CPU oracle the Rust
forward equals; `released` is Transformers as released on a GPU. Exits
non-zero if any check fails.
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


def log(msg: str) -> None:
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20
    print(f"[{time.strftime('%H:%M:%S')}] {msg} (peak RSS {rss:.1f} GB)", flush=True)


def i32(v) -> tuple:
    return st.entry(torch.tensor(v, dtype=torch.int32))


@torch.no_grad()
def top1(model, tokens: list[int], device: str) -> list[int]:
    out = model.model(input_ids=torch.tensor([tokens], device=device), use_cache=False)
    logits = model.lm_head(out.last_hidden_state)[0].float().cpu()
    return [int((r == r.max()).nonzero()[0]) for r in logits]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", type=Path, required=True)
    ap.add_argument("--tokens-only", action="store_true")
    ap.add_argument("--mode", choices=["pinned", "released"], default="pinned")
    ap.add_argument("--device", default="cpu")
    a = ap.parse_args()
    upstream.check_dir(a.dir, "full")
    seq = health.sequences(a.dir)
    tensors = {k: i32(v) for k, v in seq.items()}
    if a.tokens_only:
        log(f"wrote {health.write(a.dir, 'health-tokens.safetensors', tensors)}")
        return 0
    if a.mode == "pinned":
        assert a.device == "cpu", "the pinned reference runs on a CPU"
        from qwen4_golden import pinned_ops

        pinned_ops.install()
        model, _ = reference.load(a.dir, mtp=False)
    else:
        model = reference.load_released(a.dir, a.device)
    ok = True
    for name, start, skip in (
        ("license", 0, ()),
        ("long", 0, health.long_skip(seq)),
        ("long.sparse", health.SPARSE_FROM, health.long_skip(seq)),
    ):
        tokens = seq[f"{name.split('.')[0]}.tokens"]
        if name != "long.sparse":
            began = time.time()
            choice = top1(model, tokens, a.device)
            tensors[f"{name}.top1"] = i32(choice)
            log(f"{name}: {len(tokens)} tokens in {time.time() - began:.0f} s")
        acc = health.accuracy(choice, tokens, start, skip)
        ok &= acc >= health.FLOOR
        log(f"{name}: next-token accuracy {acc:.4f} (floor {health.FLOOR})")
    reply = health.greedy(model, seq["capital.prompt"], seq["capital.stop"], a.device)
    text = health.decode(a.dir, reply)
    tensors["capital.reply"] = i32(reply)
    ok &= health.ANSWER in text
    log(f"capital: {text!r}")
    tensors[f"mode.{a.mode}"] = i32([1])
    log(f"wrote {health.write(a.dir, f'health-{a.mode}.safetensors', tensors)}")
    if not ok:
        log("FAILED: the model is not healthy")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
