"""Goldens of the released NVFP4 checkpoint over the health check's passage.

    uv run python real_golden.py --dir <checkpoint> --drafter <drafter> --out <dir> [--layers <n>]

Writes `<out>/reference-L<layers>.safetensors` from the pinned reference, run
as one call:

- `tokens` (2,600), and `top1`, the most likely next token at every position;
- the last `TAIL` positions' `logits` and every layer's stream there
  (`stream.{i}`);
- with all 52 layers, the drafter after the passage: every context layer's
  keys and values at the last `TAIL` positions, the anchor, and a whole
  block's candidates, logits, scores and drafts.

At full depth it prints the passage's next-token accuracies and exits non-zero
when one is under the floor.
"""

from __future__ import annotations

import argparse
import resource
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import torch  # noqa: E402

from muse_golden import health, pinned_ops, reference, st, upstream  # noqa: E402

LAYERS, TAIL = 52, 32


def log(msg: str) -> None:
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    rss /= 2**30 if sys.platform == "darwin" else 2**20
    print(f"[{time.strftime('%H:%M:%S')}] {msg} (peak RSS {rss:.1f} GB)", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", type=Path, required=True)
    ap.add_argument("--drafter", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--layers", type=int, default=LAYERS)
    a = ap.parse_args()
    upstream.check_dir("nvfp4", a.dir)
    upstream.check_dir("drafter", a.drafter)
    seq = health.sequences(a.dir)
    tokens = seq["long.tokens"]
    pinned_ops.install()
    model = reference.load(a.dir, a.layers)
    log(f"{a.layers} layers loaded")
    began = time.time()
    run = reference.run(model, tokens)
    log(f"{len(tokens)} tokens in {time.time() - began:.0f} s")
    top1 = [reference.argmax(r.float()) for r in run["logits"]]
    out = {
        "tokens": health.i32(tokens),
        "top1": health.i32(top1),
        "logits": st.entry(run["logits"][-TAIL:].contiguous()),
    }
    for i, s in enumerate(run["streams"]):
        out[f"stream.{i}"] = st.entry(s[-TAIL:].contiguous())
    ok = True
    if a.layers == LAYERS:
        for name, acc in health.scores(top1, seq).items():
            log(f"{name}: next-token accuracy {acc:.4f} (floor {health.FLOOR})")
            ok &= acc >= health.FLOOR
        began = time.time()
        drafter = reference.load_drafter(a.drafter, model)
        taps = torch.cat([run["streams"][i] for i in drafter.d["target_layer_ids"]], dim=-1)
        context = drafter.context(taps)
        for i, (k, v) in enumerate(context):
            for name, t in (("keys", k), ("values", v)):
                out[f"draft.context.{i}.{name}"] = st.entry(t.transpose(0, 1).flatten(1)[-TAIL:].contiguous())
        d = drafter.block(top1[-1], context, drafter.d["block_size"] - 1)
        out["draft.anchor"] = health.i32([top1[-1]])
        for key in ("normed", "logits", "scores"):
            out[f"draft.{key}"] = st.entry(d[key].contiguous())
        for key in ("candidates", "drafts"):
            out[f"draft.{key}"] = health.i32(d[key])
        log(f"drafter: anchor {top1[-1]}, drafts {d['drafts'].tolist()} in {time.time() - began:.0f} s")
    log(f"wrote {health.write(a.out, f'reference-L{a.layers}.safetensors', out)}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
