#!/usr/bin/env python3
"""Fail unless every job a workflow job needs succeeded.

A job whose `needs` did not all succeed is skipped by default, and GitHub
counts a skipped job as satisfying a required status check, as does
`gh pr checks`. A job that must give a verdict therefore runs
`if: ${{ !cancelled() }}` and calls this first, with its `needs` context:

    env:
      NEEDS_JSON: ${{ toJSON(needs) }}
    run: python3 -I scripts/require-needs-success.py

Exit 0 only if the context names at least one job and every job's `result`
is `success`; otherwise print each job that did not succeed and exit 1. A
malformed or empty context is a failure, never a pass.

`--defer JOB` (repeatable) lets the named job's result through, so steps
that must run whatever it reports still run; the named job must be in the
context, and the calling job must check its result itself in a later step.

Python 3 standard library only.
"""

import json
import os
import sys


def verdict(raw, deferred=()):
    """Return (ok, lines) for a `needs` context serialized as JSON.

    A job in `deferred` passes whatever its result, but must be present.
    """
    try:
        needs = json.loads(raw)
    except (TypeError, ValueError) as err:
        return False, [f"the needs context is not JSON: {err}"]
    if not isinstance(needs, dict) or not needs:
        return False, ["the needs context names no job"]
    lines = []
    ok = True
    for job in sorted(set(deferred) - set(needs)):
        ok = False
        lines.append(f"error: {job}: deferred but not in the needs context")
    for job in sorted(needs):
        entry = needs[job]
        result = entry.get("result") if isinstance(entry, dict) else None
        if result == "success":
            lines.append(f"ok: {job}: success")
        elif job in deferred:
            shown = result if isinstance(result, str) else "no result"
            lines.append(f"ok: {job}: {shown} (deferred to a later step)")
        else:
            ok = False
            lines.append(f"error: {job}: {result if isinstance(result, str) else 'no result'}")
    return ok, lines


def parse_args(argv):
    """Return the jobs named by `--defer JOB`; anything else is an error."""
    deferred = []
    args = iter(argv)
    for arg in args:
        job = next(args, None) if arg == "--defer" else None
        if not job:
            raise SystemExit(f"usage: require-needs-success.py [--defer JOB]... (bad argument: {arg})")
        deferred.append(job)
    return deferred


def main():
    ok, lines = verdict(os.environ.get("NEEDS_JSON"), parse_args(sys.argv[1:]))
    for line in lines:
        print(line, file=sys.stdout if line.startswith("ok:") else sys.stderr)
    if not ok:
        print("error: a job this one needs did not succeed; this check cannot pass", file=sys.stderr)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
