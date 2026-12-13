#!/usr/bin/env bash
# Run as builder in a fresh volume. The host has checked out the exact commit
# into /source (read-only). Keep all the Nix result links inside the volume.
set -Eeuo pipefail
export USER=builder PATH="$HOME/.nix-profile/bin:$PATH"
cp -R /source "$HOME/cvmimage"
cd "$HOME/cvmimage"
[[ "$(git rev-parse HEAD)" == "$CVM_COMMIT" && -z "$(git status --porcelain)" ]] ||
  { echo "wrong commit or dirty tree" >&2; exit 1; }
for attr in "$@"; do
  out="result-${attr//./-}"
  echo "=== $(date -u +%FT%TZ) building $attr"
  start=$(date +%s)
  nix-build -I . -A "$attr" -o "$out" --cores "${CORES:-0}" --max-jobs "${JOBS:-1}"
  echo "=== $(date -u +%FT%TZ) built $attr in $(( $(date +%s) - start ))s -> $(readlink "$out")"
done
