#!/usr/bin/env python3
"""Scope OCI rehearsal and markdown lint; Rust checks always run.

Read NUL-separated paths from git diff --name-only --no-renames -z. Only the
expensive engine test execution is selective, after compilation, in
run-workspace-tests.py. There is deliberately no package/input ownership map.
"""

import argparse
from fnmatch import fnmatchcase
import json
import os
from pathlib import PurePosixPath
import sys


def plan(paths, full=False):
    oci = full or any(
        PurePosixPath(path).name in ("Cargo.toml", "Cargo.lock")
        or any(fnmatchcase(path, pattern) for pattern in (
            "rust-toolchain*", ".cargo/*", ".dockerignore", "oci/*/Containerfile", "oci/*.sh",
            "crates/eidola-engine-kernels/*", "scripts/*check-oci-stub-workspace*",
            ".github/workflows/rust-checks.yml", ".github/scripts/*",
        ))
        for path in paths
    )
    return {"oci": oci, "markdown": full or any(
        # The linter is pinned in devtools and built with the pinned Rust.
        path.endswith(".md") or path in (".rumdl.toml", "rust-toolchain.toml")
        or path.startswith("crates/devtools/") for path in paths
    )}


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--full", action="store_true")
    args = parser.parse_args()
    paths = [] if args.full else [os.fsdecode(p) for p in sys.stdin.buffer.read().split(b"\0") if p]
    for key, value in plan(paths, full=args.full).items():
        print(f"{key}={json.dumps(value)}")


if __name__ == "__main__":
    main()
