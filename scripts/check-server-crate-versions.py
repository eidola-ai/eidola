#!/usr/bin/env python3
"""Refuse a release version in any crate a server image links.

The workspace version is the client's release version: the updater compares
it, and the release tag must name it. Cargo hashes a crate's version into its
symbol names, so a crate carrying it changes every binary that links it when
the version is bumped. A server image (the gateway, the engine node, billing)
must instead be a function of its code alone, so that a client-only release
rebuilds it to the same digest, leaves every pin in place and needs no
redeployment. Every workspace crate such an image links therefore carries the
fixed version 0.0.0.

The images are the server Containerfiles below; their roots are the packages
each one builds (`cargo build ... -p <package>`). Edges are every declared
dependency on a workspace crate, normal or build, optional or not, so a
feature an image enables cannot hide one.
"""

import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SERVER_CONTAINERFILES = [
    "oci/eidola-server-gateway/Containerfile",
    "oci/eidola-server-engine/Containerfile",
    "oci/eidola-server-accounts/Containerfile",
    "oci/eidola-billing-worker/Containerfile",
    "oci/eidola-billing/Containerfile",
]
FIXED_VERSION = "0.0.0"


def main() -> int:
    roots = set()
    for path in SERVER_CONTAINERFILES:
        found = re.findall(r"cargo build\b[^\n]*?\s-p\s+([A-Za-z0-9_-]+)", (ROOT / path).read_text())
        if not found:
            print(f"error: {path} builds no package this check can see (`cargo build ... -p <package>`)", file=sys.stderr)
            return 1
        roots.update(found)

    metadata = json.loads(
        subprocess.check_output(
            ["cargo", "metadata", "--format-version", "1", "--no-deps", "--offline"],
            cwd=ROOT,
        )
    )
    packages = {p["name"]: p for p in metadata["packages"]}
    missing = sorted(roots - packages.keys())
    if missing:
        print(f"error: server images build packages that are not workspace members: {missing}", file=sys.stderr)
        return 1

    linked, stack = set(), sorted(roots)
    while stack:
        name = stack.pop()
        if name in linked:
            continue
        linked.add(name)
        for dep in packages[name]["dependencies"]:
            if dep.get("kind") in (None, "build") and dep.get("path") and dep["name"] in packages:
                stack.append(dep["name"])

    wrong = sorted(n for n in linked if packages[n]["version"] != FIXED_VERSION)
    if wrong:
        print(
            "error: these crates are linked into a server image but carry a version other than "
            f"{FIXED_VERSION}, so a client release would move the image's digest and every pin "
            f"above it. Set `version = \"{FIXED_VERSION}\"` in each one's Cargo.toml instead of "
            "inheriting the workspace version:",
            file=sys.stderr,
        )
        for n in wrong:
            print(f"  {n} {packages[n]['version']}", file=sys.stderr)
        return 1
    print(f"{len(linked)} crates linked into server images, all at {FIXED_VERSION}: {', '.join(sorted(linked))}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
