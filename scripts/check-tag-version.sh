#!/usr/bin/env bash
# Refuse to sign a release whose tag does not name the version its binaries
# report.
#
# Every installed client gates updates on `latest > installed`, where
# `installed` is its compile-time version: the workspace version in
# Cargo.toml, not the tag. A release tagged below its workspace version
# ships clients that report themselves newer than the releases that follow,
# and are told they are up to date until that version is passed.
#
# A pre-release tag (`v0.1.0-rc.1`) names the release it is a candidate for,
# so it goes on a commit that already builds that version: a candidate's
# binaries are the final release's, byte for byte, and the final tag can go
# on the same commit. A pre-release workspace version is refused.
#
#   scripts/check-tag-version.sh TAG [REPO]
#
# REPO (default: this repository) must have TAG's commit checked out.
# Bash and python3 (stdlib only).
set -euo pipefail

if [ "$#" -lt 1 ] || [ "$#" -gt 2 ]; then
  echo "usage: $0 TAG [REPO]" >&2
  exit 2
fi
tag="$1"
repo="${2:-$(cd "$(dirname "$0")/.." && pwd)}"

python3 -I - "$tag" "$repo/Cargo.toml" <<'PY'
import re, sys

tag, manifest = sys.argv[1], sys.argv[2]

version = None
in_table = False
for line in open(manifest, encoding="utf-8"):
    line = line.strip()
    if line.startswith("["):
        in_table = line == "[workspace.package]"
        continue
    m = re.fullmatch(r'version\s*=\s*"([^"]*)"\s*(#.*)?', line) if in_table else None
    if m:
        version = m.group(1)
        break
if version is None:
    sys.exit("error: Cargo.toml declares no [workspace.package] version")

m = re.fullmatch(r"v(\d+\.\d+\.\d+)(-[0-9A-Za-z.-]+)?", tag)
if not m:
    sys.exit(f"error: `{tag}` is not a release tag (vMAJOR.MINOR.PATCH[-PRE])")
if "-" in version or "+" in version:
    sys.exit(
        f"error: the workspace version {version} is not a final version; release "
        f"candidates are tagged vX.Y.Z-rc.N on a commit building X.Y.Z"
    )
if m.group(1) != version:
    sys.exit(
        f"error: tag `{tag}` names {tag[1:]}, but the binaries built from it report "
        f"{version} ([workspace.package] version in Cargo.toml); bump the workspace "
        f"version in a commit, then tag that commit"
    )
print(f"{tag} names the version its binaries report ({version}).")
PY
