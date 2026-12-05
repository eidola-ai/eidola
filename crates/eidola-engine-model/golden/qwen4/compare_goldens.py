"""Two goldens of `real_golden.py` against each other.

    uv run python compare_goldens.py <a.safetensors> <b.safetensors> [--out <json>]

Reports, over the positions both cover: top-1 agreement; per layer the
router flip rate (the share of positions whose chosen expert set differs) and,
for sparse-attention layers, the indexer flip rate (the share of positions
whose selected set differs) and the mean share of `a`'s selection that `b`
also selected; the last positions' largest logit difference. Exact equality
is the expectation between the pinned reference and the Rust forward; between
two paths of the released model it measures how far the release is from
itself.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from qwen4_golden import st  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("a", type=Path)
    ap.add_argument("b", type=Path)
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    b = a.b
    ga, gb = st.read_file(a.a), st.read_file(b)
    assert ga["tokens"].tensor().tolist() == gb["tokens"].tensor().tolist(), "different token sequences"
    t1a, t1b = ga["top1"].tensor(), gb["top1"].tensor()
    report: dict = {"a": a.a.name, "b": b.name, "top1_agreement": float((t1a == t1b).float().mean())}
    layers = sorted({int(k.split(".")[1]) for k in ga if k.startswith("route.")} & {int(k.split(".")[1]) for k in gb if k.startswith("route.")})
    report["router_flip_rate"] = {}
    report["indexer_flip_rate"] = {}
    report["indexer_overlap"] = {}
    for i in layers:
        ra, rb = ga[f"route.{i}"].tensor().sort(-1).values, gb[f"route.{i}"].tensor().sort(-1).values
        report["router_flip_rate"][i] = float((ra != rb).any(-1).float().mean())
        if f"selection.{i}" in ga and f"selection.{i}" in gb:
            sa, sb = ga[f"selection.{i}"].tensor(), gb[f"selection.{i}"].tensor()
            flips, overlap = 0, 0.0
            for x, y in zip(sa.tolist(), sb.tolist()):
                x, y = {p for p in x if p >= 0}, {p for p in y if p >= 0}
                flips += x != y
                overlap += len(x & y) / len(x)
            report["indexer_flip_rate"][i] = flips / len(sa)
            report["indexer_overlap"][i] = overlap / len(sa)
    la, lb = ga["logits"].tensor().float(), gb["logits"].tensor().float()
    report["tail_logits_max_abs_diff"] = float((la - lb).abs().max())
    text = json.dumps(report, indent=1)
    print(text)
    if a.out:
        a.out.write_text(text + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
