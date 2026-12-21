#!/usr/bin/env python3
"""Verify and summarise a Qwen4 `serve_drafts` sweep across draft widths.

    python3 -I qwen4_drafts_check.py --out-dir DIR --summary FILE ...

Checks that every workload and concurrency ran all requested draft widths under
the same explicit configuration, exercised the expected DeltaNet path (hybrid
chunk grid vs serial control), explicitly records whether prompts came from a
natural prompts file or a synthetic random-ID smoke run, completed the whole
workload (the request and output-token counts `qwen4_workloads.json` implies,
every request finished by length), and produced identical
`output_tokens_sha256` across every draft width.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

CHUNK_GRID = 64
WORKLOADS_FILE = Path(__file__).resolve().parent / "qwen4_workloads.json"
MASK64 = (1 << 64) - 1
SHARED_KEYS = (
    "workload",
    "executor",
    "profile",
    "graphs",
    "path",
    "hybrid",
    "dn_overlap",
    "chunk_grid",
    "block_size",
    "prefill_chunk",
    "step_tokens",
    "max_model_len",
    "seats",
    "concurrency",
    "requests",
    "output_spread",
    "prompt_source",
    "smoke_random",
    "prompts_sha256",
    "state_buffers",
    "host_blocks",
    "host_state_buffers",
    "input_tokens",
    "output_tokens",
)


def parse_ints(spec: str) -> list[int]:
    parts = [p for p in re.split(r"[\s,]+", spec.strip()) if p]
    if not parts:
        raise ValueError("empty integer list")
    return [int(p) for p in parts]


def output_of(out: int, spread: int, seed: int) -> int:
    """A request's output length, as the bench's `output_of`."""
    if spread == 0:
        return out
    mixed = (((seed + 1) & MASK64) * 0x9E3779B97F4A7C15 & MASK64) >> 32
    return out - spread + mixed % (2 * spread + 1)


def expected_run(spec: dict, c: int, spread: int) -> tuple[int, int]:
    """Requests and output tokens a run of workload `spec` at concurrency `c` must
    complete (the bench's `expected_run`), from the workload file alone."""
    conversation = "turns" in spec
    turns = spec["turns"] if conversation else 1
    per = spec["conversations_per_concurrent" if conversation else "requests_per_concurrent"]
    at_least = spec["conversations_at_least" if conversation else "requests_at_least"]
    prompts = spec["turn_tokens" if conversation else "prompt_tokens"]
    n_prompts = len(prompts) if isinstance(prompts, list) else 1
    outs = spec["output_tokens"]
    outs = outs if isinstance(outs, list) else [outs]
    n = max(per * c, at_least)
    output = 0
    for conv in range(n):
        out = outs[(conv // n_prompts) % len(outs)]
        for turn in range(turns):
            output += output_of(out, spread, 7919 * c + 31 * conv + turn)
    return n * turns, output


def load_jsonl(path: Path) -> dict[int, dict]:
    by_conc: dict[int, dict] = {}
    for lineno, raw in enumerate(path.read_text().splitlines(), 1):
        raw = raw.strip()
        if not raw:
            continue
        row = json.loads(raw)
        c = row.get("concurrency")
        if not isinstance(c, int):
            raise ValueError(f"{path}:{lineno}: missing integer concurrency")
        if c in by_conc:
            raise ValueError(f"{path}:{lineno}: duplicate concurrency {c}")
        by_conc[c] = row
    return by_conc


def check_sweep(args: argparse.Namespace) -> tuple[dict, list[str]]:
    if args.hybrid == "off" and args.dn_overlap == "on":
        raise SystemExit("--dn-overlap on conflicts with --hybrid off")
    workloads = [w.strip().upper() for w in args.workloads.split(",") if w.strip()]
    drafts = parse_ints(args.drafts)
    concurrencies = parse_ints(args.concurrency)
    out_dir = Path(args.out_dir)

    prompts_sha = None
    if args.prompts:
        prompts_path = Path(args.prompts)
        if not prompts_path.is_file():
            raise SystemExit(f"prompts file not found: {prompts_path}")
        prompts_sha = hashlib.sha256(prompts_path.read_bytes()).hexdigest()
        expected_source = "prompts_file"
    else:
        expected_source = args.prompt_source or "random_ids"
    if args.prompt_source and args.prompt_source != expected_source:
        raise SystemExit(
            f"--prompt-source {args.prompt_source} conflicts with --prompts"
        )
    smoke_random = expected_source == "random_ids"
    expected_grid = CHUNK_GRID if args.hybrid == "on" else None
    workload_specs = json.loads(Path(args.workloads_file).read_text())
    for w in workloads:
        if w not in workload_specs:
            raise SystemExit(f"{args.workloads_file}: no workload {w}")

    failures: list[str] = []
    results: dict[str, dict] = {}

    for w in workloads:
        wl_lower = w.lower()
        by_draft: dict[int, dict[int, dict]] = {}
        for d in drafts:
            p = out_dir / f"serve_{wl_lower}_d{d}.jsonl"
            if not p.is_file():
                failures.append(f"{w} d={d}: missing file {p.name}")
                continue
            try:
                by_draft[d] = load_jsonl(p)
            except (OSError, ValueError, json.JSONDecodeError) as e:
                failures.append(f"{w} d={d}: {e}")

        wl_report: dict[str, dict] = {}
        for c in concurrencies:
            rows: list[tuple[int, dict]] = []
            for d in drafts:
                row = (by_draft.get(d) or {}).get(c)
                if row is None:
                    failures.append(f"{w} c={c} d={d}: missing measurement")
                    continue
                rows.append((d, row))
                expected_fields = {
                    "workload": w,
                    "executor": "cuda",
                    "profile": "fast",
                    "graphs": "on",
                    "path": "Replay",
                    "draft": d,
                    "concurrency": c,
                    "hybrid": args.hybrid,
                    "dn_overlap": args.dn_overlap,
                    "chunk_grid": expected_grid,
                    "block_size": args.block_size,
                    "prefill_chunk": args.prefill_chunk,
                    "step_tokens": args.step_tokens,
                    "max_model_len": args.max_model_len,
                    "seats": args.seats,
                    "prompt_source": expected_source,
                    "smoke_random": smoke_random,
                }
                for key, want in expected_fields.items():
                    got = row.get(key)
                    if got != want:
                        failures.append(
                            f"{w} c={c} d={d}: {key}={got!r}, expected {want!r}"
                        )
                if prompts_sha is not None and row.get("prompts_sha256") != prompts_sha:
                    failures.append(
                        f"{w} c={c} d={d}: prompts_sha256={row.get('prompts_sha256')!r}, "
                        f"expected {prompts_sha!r}"
                    )
                if prompts_sha is None and row.get("prompts_sha256") is not None:
                    failures.append(
                        f"{w} c={c} d={d}: unexpected prompts_sha256 on random run"
                    )

                # The whole workload completed: a request cut short (KV exhausted, say)
                # still counts in `requests` and the hash, so identical failures across
                # drafts would otherwise pass.
                spread = row.get("output_spread")
                if not isinstance(spread, int) or isinstance(spread, bool) or spread < 0:
                    failures.append(f"{w} c={c} d={d}: invalid output_spread {spread!r}")
                else:
                    want_req, want_out = expected_run(workload_specs[w], c, spread)
                    completion = {
                        "requests": want_req,
                        "expected_requests": want_req,
                        "complete_requests": want_req,
                        "output_tokens": want_out,
                        "expected_output_tokens": want_out,
                        "finish_reasons": {"length": want_req},
                        "workload_complete": True,
                    }
                    for key, want in completion.items():
                        got = row.get(key)
                        if got != want or type(got) is not type(want):
                            failures.append(
                                f"{w} c={c} d={d}: incomplete workload: {key}={got!r}, "
                                f"expected {want!r}"
                            )

                chunked_steps = row.get("chunked_steps", 0)
                chunked_rows = row.get("chunked_rows", 0)
                chunked_tokens = row.get("chunked_tokens", 0)
                dn_overlap_eligible_steps = row.get("dn_overlap_eligible_steps", 0)
                if args.hybrid == "on":
                    if not (chunked_steps > 0 and chunked_rows > 0 and chunked_tokens > 0):
                        failures.append(
                            f"{w} c={c} d={d}: hybrid on but observed chunked "
                            f"steps={chunked_steps}, rows={chunked_rows}, tokens={chunked_tokens}"
                        )
                    if args.dn_overlap == "off" and dn_overlap_eligible_steps != 0:
                        failures.append(
                            f"{w} c={c} d={d}: dn_overlap off but dn_overlap_eligible_steps={dn_overlap_eligible_steps}"
                        )
                else:
                    if chunked_steps != 0 or chunked_rows != 0 or chunked_tokens != 0 or dn_overlap_eligible_steps != 0:
                        failures.append(
                            f"{w} c={c} d={d}: hybrid off but observed chunked "
                            f"steps={chunked_steps}, rows={chunked_rows}, "
                            f"tokens={chunked_tokens}, dn_overlap_eligible_steps={dn_overlap_eligible_steps}"
                        )

            hashes: dict[int, str] = {}
            config_matched = True
            if rows:
                base_d, base = rows[0]
                for d, row in rows[1:]:
                    for key in SHARED_KEYS:
                        if row.get(key) != base.get(key):
                            config_matched = False
                            failures.append(
                                f"{w} c={c}: config mismatch on {key} between "
                                f"d={base_d} ({base.get(key)!r}) and d={d} ({row.get(key)!r})"
                            )
            for d, row in rows:
                h = row.get("output_tokens_sha256")
                if not isinstance(h, str) or not re.fullmatch(r"[0-9a-f]{64}", h):
                    failures.append(f"{w} c={c} d={d}: invalid output_tokens_sha256 {h!r}")
                else:
                    hashes[d] = h

            unique_hashes = sorted(set(hashes.values()))
            identity_ok = len(hashes) == len(drafts) and len(unique_hashes) == 1
            if len(unique_hashes) > 1:
                failures.append(
                    f"{w} c={c}: output_tokens_sha256 differs across drafts: {hashes}"
                )

            wl_report[str(c)] = {
                "drafts_found": [d for d, _ in rows],
                "config_matched": config_matched and len(rows) == len(drafts),
                "output_identity_ok": identity_ok,
                "output_tokens_sha256": unique_hashes[0] if len(unique_hashes) == 1 else None,
                "by_draft": {
                    str(d): {
                        "output_tokens_sha256": row.get("output_tokens_sha256"),
                        "output_tokens_per_second": row.get("output_tokens_per_second"),
                        "ttft_median": row.get("ttft_median"),
                        "itl_median_ms": row.get("itl_median_ms"),
                        "acceptance_by_depth": row.get("acceptance_by_depth"),
                        "chunk_grid": row.get("chunk_grid"),
                        "chunked_steps": row.get("chunked_steps"),
                        "chunked_rows": row.get("chunked_rows"),
                        "chunked_tokens": row.get("chunked_tokens"),
                        "hybrid_mixed_steps": row.get("hybrid_mixed_steps"),
                        "dn_overlap_eligible_steps": row.get("dn_overlap_eligible_steps"),
                        "kv_blocks": row.get("kv_blocks"),
                        "requests": row.get("requests"),
                        "complete_requests": row.get("complete_requests"),
                        "output_tokens": row.get("output_tokens"),
                        "finish_reasons": row.get("finish_reasons"),
                    }
                    for d, row in rows
                },
            }
        results[w] = wl_report

    summary = {
        "ok": not failures,
        "prompt_source": expected_source,
        "smoke_random": smoke_random,
        "prompts_sha256": prompts_sha,
        "expected_config": {
            "hybrid": args.hybrid,
            "dn_overlap": args.dn_overlap,
            "chunk_grid": expected_grid,
            "block_size": args.block_size,
            "prefill_chunk": args.prefill_chunk,
            "step_tokens": args.step_tokens,
            "max_model_len": args.max_model_len,
            "seats": args.seats,
            "drafts": drafts,
            "concurrency": concurrencies,
        },
        "workloads": results,
        "failures": failures,
    }
    return summary, failures


def main() -> int:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--out-dir", required=True)
    p.add_argument("--summary", required=True)
    p.add_argument("--workloads", default="B,C")
    p.add_argument("--drafts", default="0 1 2 3")
    p.add_argument("--concurrency", default="128")
    p.add_argument("--hybrid", choices=("on", "off"), required=True)
    p.add_argument("--dn-overlap", choices=("on", "off"), required=True)
    p.add_argument("--prefill-chunk", type=int, required=True)
    p.add_argument("--step-tokens", type=int, required=True)
    p.add_argument("--max-model-len", type=int, required=True)
    p.add_argument("--seats", type=int, required=True)
    p.add_argument("--block-size", type=int, default=16)
    p.add_argument("--workloads-file", default=str(WORKLOADS_FILE))
    p.add_argument("--prompts", default="")
    p.add_argument("--prompt-source", choices=("prompts_file", "random_ids"), default=None)
    args = p.parse_args()

    summary, failures = check_sweep(args)
    Path(args.summary).write_text(json.dumps(summary, indent=1) + "\n")
    mode = "SMOKE/RANDOM_IDS" if summary["smoke_random"] else "NATURAL_PROMPTS"
    print(
        f"serve_drafts ({mode}, hybrid={args.hybrid}, dn_overlap={args.dn_overlap}, "
        f"chunk={args.prefill_chunk}, step={args.step_tokens}, seats={args.seats}, "
        f"ctx={args.max_model_len}): {'PASS' if not failures else f'FAIL ({len(failures)})'}"
    )
    for f in failures:
        print(f"  FAILED: {f}", file=sys.stderr)
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
