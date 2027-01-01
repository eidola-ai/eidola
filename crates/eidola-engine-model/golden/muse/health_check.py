"""Is this the model: the inputs of the health check, and the pinned
reference's reply.

    uv run python health_check.py --dir <checkpoint> --out <dir> [--reply]

Checks every file against `upstream-sha256.json`, then writes
`<out>/health-tokens.safetensors`, the token sequences of
`muse_golden/health.py`, which the Rust health test and `real_golden.py` read.

With `--reply`, also runs the pinned reference's greedy reply to "What is the
capital of France? Answer with one word." and writes `<out>/health-reply.safetensors`;
exits non-zero unless the visible message begins with "Paris". One token at a
time through a CPU reference is slow.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import torch  # noqa: E402

from muse_golden import health, reference, upstream  # noqa: E402


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


@torch.no_grad()
def greedy(model, prompt: list[int], stops: list[int]) -> list[int]:
    out = model(input_ids=torch.tensor([prompt]), use_cache=True, logits_to_keep=1)
    reply = []
    while len(reply) < health.REPLY_TOKENS:
        reply.append(reference.argmax(out.logits[0, -1].float()))
        log(f"token {len(reply)}: {reply[-1]}")
        if reply[-1] in stops:
            break
        out = model(input_ids=torch.tensor([[reply[-1]]]), cache=out.cache, use_cache=True)
    return reply


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--reply", action="store_true")
    a = ap.parse_args()
    upstream.check_dir("nvfp4", a.dir)
    seq = health.sequences(a.dir)
    log(f"wrote {health.write(a.out, 'health-tokens.safetensors', {k: health.i32(v) for k, v in seq.items()})}")
    if not a.reply:
        return 0
    from muse_golden import pinned_ops

    pinned_ops.install()
    reply = greedy(reference.load(a.dir), seq["capital.prompt"], seq["capital.stop"])
    text = health.tokenizer(a.dir).decode(reply, skip_special_tokens=False)
    log(f"reply: {text!r}")
    log(f"wrote {health.write(a.out, 'health-reply.safetensors', {'capital.reply': health.i32(reply)})}")
    if health.ANSWER not in text:
        log("FAILED: the model is not healthy")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
