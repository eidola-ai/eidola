#!/usr/bin/env bash
# Drive every branch of scripts/check-tag-version.sh against throwaway
# Cargo.toml files.
set -euo pipefail

script="$(cd "$(dirname "$0")" && pwd)/check-tag-version.sh"
work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT
failures=0

expect() {
  local want="$1" tag="$2" version="$3"
  printf '[package]\nversion = "9.9.9"\n\n[workspace.package]\nedition = "2024"\nversion = "%s"\n\n[workspace.dependencies]\nversion = "8.8.8"\n' "$version" >|"$work/Cargo.toml"
  if "$script" "$tag" "$work" >/dev/null 2>&1; then got=pass; else got=fail; fi
  if [ "$got" != "$want" ]; then
    echo "FAIL: $tag on $version: expected $want, got $got" >&2
    failures=$((failures + 1))
  fi
}

expect pass v0.1.0 0.1.0
expect pass v0.1.1-rc.2 0.1.1
expect fail v0.0.8 0.1.0
expect fail v0.1.2-rc.1 0.1.1
expect fail v0.1.1-rc.1 0.1.1-rc.1
expect fail v0.1.1+build 0.1.1
expect fail 0.1.1 0.1.1

if [ "$failures" -ne 0 ]; then
  echo "$failures case(s) failed" >&2
  exit 1
fi
echo "check-tag-version: all cases pass"
