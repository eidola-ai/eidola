#!/usr/bin/env python3
"""Prune cargo target directories to what a CI job's build used, before caching.

    prune-cargo-target.py --workspace METADATA.json [--workspace ...] [UNITS.json ...]

Each METADATA.json is `cargo metadata --no-deps --format-version 1` for one
workspace; it names the target directory to prune and the workspace's own
packages and targets. Each UNITS.json is the JSON message stream of one cargo
invocation the job ran (`--message-format=json` or `json-render-diagnostics`),
whose `compiler-artifact` and `build-script-executed` messages name every unit
the build used, fresh or rebuilt.

In each target directory, every profile directory (one holding `deps`,
`.fingerprint` or `build`, such as `debug` or `wasm32-unknown-unknown/debug`)
keeps only those three directories, and in them:

  * an entry named after a workspace package or target is removed: a checkout
    gives every source file a new mtime, so cargo rebuilds the workspace's own
    units on every run and a cached copy is dead weight;
  * with UNITS.json files given, an entry is kept only if its hash is one a
    dependency unit in them names. Cargo suffixes every unit's files and
    directories in all three places with the same 16-hex-digit hash, which
    the messages carry (an artifact's file names, a build script's out_dir,
    or, for a root unit named only by its unhashed copy outside `deps`, the
    hashed file with the same contents).
    What is left is exactly the dependency build the job used: stale
    versions, features and toolchains go, and nothing goes by age.

Without UNITS.json files (a job that failed before every build ran), only the
workspace's entries are removed and every dependency entry is kept.

Anything else in a target directory (binaries, `incremental`, `tmp`, `doc`)
is removed; `CACHEDIR.TAG` is kept. Refuses to prune, and changes nothing,
when the UNITS.json files given name no dependency unit at all.

python3 stdlib only.
"""

import argparse
import filecmp
import json
import os
import re
import shutil
import sys

UNIT_DIRS = ("deps", ".fingerprint", "build")
HASH = re.compile(r"-([0-9a-f]{16})(?=$|\.)")
ENTRY = re.compile(r"^(.+?)-([0-9a-f]{16})(?:\..*)?$")


def normalize(name):
    return name.replace("-", "_")


def read_workspace(path):
    with open(path, encoding="utf-8") as f:
        metadata = json.load(f)
    members = set()
    for package in metadata["packages"]:
        members.add(normalize(package["name"]))
        for target in package["targets"]:
            members.add(normalize(target["name"]))
    return metadata["target_directory"], members


def hashes_in(name):
    return set(HASH.findall(name))


def same_contents(a, b):
    try:
        if os.path.getsize(a) != os.path.getsize(b):
            return False
        return filecmp.cmp(a, b, shallow=False)
    except OSError:
        return False


def uplifted_hashes(filename):
    """The hashes of the unit an unhashed, uplifted file was copied from.

    Cargo names the root units of a build (the binary, or the library, of a
    package asked for by `-p`) by a copy or hard link outside `deps`:
    `debug/rumdl` for `debug/deps/rumdl-<hash>`, `debug/librumdl_lib.rlib`
    for `debug/deps/librumdl_lib-<hash>.rlib`, and `debug/examples/x` for
    `debug/examples/x-<hash>`, and `debug/cargo-deny` for
    `debug/deps/cargo_deny-<hash>` (the hashed name is the crate's, with
    underscores). Its messages name only that copy, so the unit is found by
    its contents: a hashed file of the same name, beside the copy or in its
    `deps`, with the same bytes.
    """
    directory, name = os.path.split(filename)
    stem, dot, extension = name.partition(".")
    stems = "|".join(re.escape(s) for s in sorted({stem, normalize(stem)}))
    pattern = re.compile(f"(?:{stems})" + r"-([0-9a-f]{16})" + re.escape(dot + extension) + "$")
    found = set()
    for candidates in (os.path.join(directory, "deps"), directory):
        try:
            entries = os.listdir(candidates)
        except OSError:
            continue
        for entry in entries:
            match = pattern.match(entry)
            if match and same_contents(filename, os.path.join(candidates, entry)):
                found.add(match.group(1))
    return found


def read_units(paths):
    used = set()
    for path in paths:
        with open(path, encoding="utf-8") as f:
            for line in f:
                if not line.startswith("{"):
                    continue
                try:
                    message = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if message.get("package_id", "").startswith("path+"):
                    continue
                reason = message.get("reason")
                if reason == "compiler-artifact":
                    for filename in message.get("filenames", []):
                        named = hashes_in(os.path.basename(filename))
                        named |= hashes_in(os.path.basename(os.path.dirname(filename)))
                        used |= named or uplifted_hashes(filename)
                elif reason == "build-script-executed":
                    out_dir = message.get("out_dir") or ""
                    used |= hashes_in(os.path.basename(os.path.dirname(out_dir)))
    return used


def size_of(path):
    if os.path.islink(path) or not os.path.isdir(path):
        return os.lstat(path).st_size
    total = 0
    for root, dirs, files in os.walk(path):
        for name in files + dirs:
            try:
                total += os.lstat(os.path.join(root, name)).st_size
            except FileNotFoundError:
                # Removed since the walk listed it: it no longer counts.
                pass
    return total


class Pruner:
    def __init__(self, members, used):
        self.members = members
        self.used = used
        self.kept = 0
        self.removed = 0
        self.kept_bytes = 0
        self.removed_bytes = 0

    def remove(self, path):
        self.removed += 1
        self.removed_bytes += size_of(path)
        if os.path.isdir(path) and not os.path.islink(path):
            shutil.rmtree(path)
        else:
            os.unlink(path)

    def keep(self, path):
        self.kept += 1
        self.kept_bytes += size_of(path)

    def is_member(self, stem):
        candidates = {normalize(stem)}
        if stem.startswith("lib"):
            candidates.add(normalize(stem[3:]))
        return bool(candidates & self.members)

    def unit_entry(self, path):
        match = ENTRY.match(os.path.basename(path))
        if not match:
            self.remove(path)
        elif self.is_member(match.group(1)):
            self.remove(path)
        elif self.used is not None and match.group(2) not in self.used:
            self.remove(path)
        else:
            self.keep(path)

    def profile(self, path):
        for name in sorted(os.listdir(path)):
            child = os.path.join(path, name)
            if name in UNIT_DIRS and os.path.isdir(child) and not os.path.islink(child):
                for entry in sorted(os.listdir(child)):
                    self.unit_entry(os.path.join(child, entry))
            else:
                self.remove(child)

    def directory(self, path, depth):
        for name in sorted(os.listdir(path)):
            child = os.path.join(path, name)
            if name == "CACHEDIR.TAG" and depth == 0:
                continue
            if os.path.islink(child) or not os.path.isdir(child):
                self.remove(child)
            elif is_profile(child):
                self.profile(child)
            elif depth == 0 and contains_profile(child):
                # A target-triple directory (`wasm32-unknown-unknown`).
                self.directory(child, depth + 1)
            else:
                self.remove(child)


def is_profile(path):
    return any(os.path.isdir(os.path.join(path, name)) for name in UNIT_DIRS)


def contains_profile(path):
    return any(
        is_profile(os.path.join(path, name))
        for name in os.listdir(path)
        if os.path.isdir(os.path.join(path, name))
    )


def gib(n):
    return f"{n / 2**30:.2f} GiB"


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--workspace", action="append", required=True, metavar="METADATA.json")
    parser.add_argument("units", nargs="*", metavar="UNITS.json")
    args = parser.parse_args()

    workspaces = [read_workspace(path) for path in args.workspace]
    used = None
    if args.units:
        used = read_units(args.units)
        if not used:
            print(
                "error: the cargo messages given name no dependency unit; refusing to prune "
                "(a build that used nothing would leave an empty cache)",
                file=sys.stderr,
            )
            return 1
        print(f"{len(used)} dependency unit hashes named by {len(args.units)} message files")
    else:
        print("no cargo messages given: removing the workspace's own units only")

    for target, members in workspaces:
        if not os.path.isdir(target):
            print(f"{target}: absent, nothing to prune")
            continue
        pruner = Pruner(members, used)
        pruner.directory(target, 0)
        print(
            f"{target}: kept {pruner.kept} entries ({gib(pruner.kept_bytes)}), "
            f"removed {pruner.removed} ({gib(pruner.removed_bytes)})"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
