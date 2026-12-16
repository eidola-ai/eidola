#!/usr/bin/env bash
# Drive every branch of scripts/workspace-version.py against throwaway
# Cargo.toml files.
set -euo pipefail

script="$(cd "$(dirname "$0")" && pwd)/workspace-version.py"
work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT
failures=0

# expect VERSION WANT_NAME WANT_CODE: "fail" when the script must refuse.
expect() {
  local version="$1" want_name="$2" want_code="$3" got_name got_code
  printf '[package]\nversion = "9.9.9"\n\n[workspace.package]\nedition = "2024"\nversion = "%s"  # comment\n\n[workspace.dependencies]\nversion = "8.8.8"\n' "$version" >|"$work/Cargo.toml"
  got_name="$(python3 -I "$script" "$work/Cargo.toml" 2>/dev/null)" || got_name=fail
  got_code="$(python3 -I "$script" --android-version-code "$work/Cargo.toml" 2>/dev/null)" || got_code=fail
  if [ "$got_name" != "$want_name" ] || [ "$got_code" != "$want_code" ]; then
    echo "FAIL: $version: expected $want_name / $want_code, got $got_name / $got_code" >&2
    failures=$((failures + 1))
  fi
}

expect 0.1.1 0.1.1 10100
expect 1.2.3 1.2.3 10020300
expect 0.0.1 0.0.1 100
expect 0.999.0 0.999.0 9990000
expect 210.0.0 210.0.0 2100000000
expect 209.999.99 209.999.99 2099999900
# The placeholder is a version, but never an Android release.
expect 0.0.0 0.0.0 fail
expect 0.1000.0 0.1000.0 fail
expect 0.0.100 0.0.100 fail
expect 210.0.1 210.0.1 fail
expect 211.0.0 211.0.0 fail
expect 0.1.1-rc.1 fail fail
expect 0.1.1+build fail fail
expect 01.1.1 fail fail
expect 0.1 fail fail

printf '[package]\nversion = "9.9.9"\n' >|"$work/Cargo.toml"
if python3 -I "$script" "$work/Cargo.toml" >/dev/null 2>&1; then
  echo "FAIL: a Cargo.toml without [workspace.package] version was accepted" >&2
  failures=$((failures + 1))
fi

# This repository's own version reads.
python3 -I "$script" >/dev/null || { echo "FAIL: this repository's Cargo.toml" >&2; failures=$((failures + 1)); }

if [ "$failures" -ne 0 ]; then
  exit 1
fi
echo "workspace-version: all cases pass"
