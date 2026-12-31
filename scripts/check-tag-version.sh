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
here="$(cd "$(dirname "$0")" && pwd)"
repo="${2:-$here/..}"

version="$(python3 -I "$here/workspace-version.py" "$repo/Cargo.toml")" || {
  echo "The tagged commit must build a final version; tag a release candidate vX.Y.Z-rc.N on a commit building X.Y.Z." >&2
  exit 1
}

if [[ ! "$tag" =~ ^v([0-9]+\.[0-9]+\.[0-9]+)(-[0-9A-Za-z.-]+)?$ ]]; then
  echo "error: \`$tag\` is not a release tag (vMAJOR.MINOR.PATCH[-PRE])" >&2
  exit 1
fi
if [ "${BASH_REMATCH[1]}" != "$version" ]; then
  echo "error: tag \`$tag\` names ${tag#v}, but the binaries built from it report" \
    "$version ([workspace.package] version in Cargo.toml); bump the workspace" \
    "version in a commit, then tag that commit" >&2
  exit 1
fi
echo "$tag names the version its binaries report ($version)."
