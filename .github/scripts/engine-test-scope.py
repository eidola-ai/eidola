#!/usr/bin/env python3
"""Decide whether a pull request's changes can reach the inference engine's tests.

    git diff --name-only BASE HEAD | engine-test-scope.py \\
        --workspace METADATA.json [--workspace METADATA.json ...] \\
        --package NAME [--package NAME ...]

Each METADATA.json is `cargo metadata --no-deps --format-version 1` for one
workspace; the first is the root workspace, whose packages' path dependencies
(normal, build and dev alike) are followed, and the others only name more
package directories (the dev tools' workspace). The packages named are the
engine's; what their tests can read is their own directories and those of
every workspace package they depend on, transitively.

Prints `true` when some changed path can change what those tests build or
read, and `false` otherwise, with each deciding path on stderr. A path counts
when the Rust scope classifier (`rust-check-scope.sh`) puts it in the Rust
scope and it lies in the directory of one of those packages, or in no
package's directory at all (the lockfile, the root manifest, the toolchain,
`models/`, `deploy/engine/`, `releases/`): only a path inside some other
package's directory is known not to reach them. A dependency bump therefore
runs them, and so does any file the classifier does not recognize.

python3 stdlib only.
"""

import argparse
import json
import os
import subprocess
import sys

CLASSIFIER = os.path.join(os.path.dirname(os.path.abspath(__file__)), "rust-check-scope.sh")


def in_rust_scope(path):
    result = subprocess.run(
        ["sh", CLASSIFIER], input=path + "\n", capture_output=True, text=True, check=True
    )
    return "rust=true" in result.stdout.split()


def package_dirs(metadata, root):
    dirs = {}
    for package in metadata["packages"]:
        directory = os.path.relpath(os.path.dirname(package["manifest_path"]), root)
        dirs[directory] = package["name"]
    return dirs


def closure(metadata, names):
    packages = {package["name"]: package for package in metadata["packages"]}
    missing = sorted(set(names) - set(packages))
    if missing:
        sys.exit(f"error: no workspace package named {', '.join(missing)}")
    seen = set()
    stack = list(names)
    while stack:
        name = stack.pop()
        if name in seen:
            continue
        seen.add(name)
        for dependency in packages[name]["dependencies"]:
            if dependency.get("path") and dependency["name"] in packages:
                stack.append(dependency["name"])
    return seen


def owner(path, dirs):
    """The package whose directory holds `path`, the innermost if nested."""
    best = None
    for directory, name in dirs.items():
        if path == directory or path.startswith(directory + "/"):
            if best is None or len(directory) > len(best[0]):
                best = (directory, name)
    return best


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--workspace", action="append", required=True, metavar="METADATA.json")
    parser.add_argument("--package", action="append", required=True, metavar="NAME")
    args = parser.parse_args()

    workspaces = []
    for path in args.workspace:
        with open(path, encoding="utf-8") as f:
            workspaces.append(json.load(f))
    root = workspaces[0]["workspace_root"]
    reach = closure(workspaces[0], args.package)
    dirs = {}
    for metadata in workspaces:
        dirs.update(package_dirs(metadata, root))

    print(f"the engine's tests read: {', '.join(sorted(reach))}", file=sys.stderr)
    decided = False
    for line in sys.stdin:
        path = line.strip()
        if not path or not in_rust_scope(path):
            continue
        found = owner(path, dirs)
        if found is None:
            print(f"  {path}: outside every package", file=sys.stderr)
            decided = True
        elif found[1] in reach:
            print(f"  {path}: in {found[1]}", file=sys.stderr)
            decided = True
    print("true" if decided else "false")
    return 0


if __name__ == "__main__":
    sys.exit(main())
