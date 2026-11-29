#!/usr/bin/env bash
# Drives .github/scripts/engine-test-scope.py over synthetic workspace
# metadata: a change reaches the engine's tests through the engine's own
# packages, any workspace package they depend on (normal, build or dev), or a
# Rust-scope path outside every package; a change inside any other package,
# or outside the Rust scope, does not. bash + python3 stdlib, no toolchain.
set -euo pipefail

scope="$(cd "$(dirname "$0")" && pwd)/engine-test-scope.py"
tmpdir="$(mktemp -d)"
trap 'rm -rf "$tmpdir"' EXIT
root=/src

# engine -> common (normal) -> base, engine -> testkit (dev); server -> engine, and
# server -> telemetry (build); app -> common. engine-tools sits beside engine
# with a name it starts with, and depends on engine without being reached;
# engine/fuzz is a package nested inside engine's directory that nothing
# reaches. No package lives at crates/app-extra.
cat > "$tmpdir/workspace.json" <<EOF
{"workspace_root": "$root", "packages": [
  {"name": "engine", "manifest_path": "$root/crates/engine/Cargo.toml", "dependencies": [
    {"name": "common", "path": "$root/crates/common", "kind": null},
    {"name": "testkit", "path": "$root/crates/testkit", "kind": "dev"},
    {"name": "serde", "kind": null}]},
  {"name": "server", "manifest_path": "$root/crates/server/Cargo.toml", "dependencies": [
    {"name": "engine", "path": "$root/crates/engine", "kind": null},
    {"name": "telemetry", "path": "$root/crates/telemetry", "kind": "build"}]},
  {"name": "common", "manifest_path": "$root/crates/common/Cargo.toml", "dependencies": [
    {"name": "base", "path": "$root/crates/base", "kind": null}]},
  {"name": "base", "manifest_path": "$root/crates/base/Cargo.toml", "dependencies": []},
  {"name": "testkit", "manifest_path": "$root/crates/testkit/Cargo.toml", "dependencies": []},
  {"name": "telemetry", "manifest_path": "$root/crates/telemetry/Cargo.toml", "dependencies": []},
  {"name": "app", "manifest_path": "$root/crates/app/Cargo.toml", "dependencies": [
    {"name": "common", "path": "$root/crates/common", "kind": null}]},
  {"name": "engine-tools", "manifest_path": "$root/crates/engine-tools/Cargo.toml", "dependencies": [
    {"name": "engine", "path": "$root/crates/engine", "kind": null}]},
  {"name": "fuzz", "manifest_path": "$root/crates/engine/fuzz/Cargo.toml", "dependencies": [
    {"name": "engine", "path": "$root/crates/engine", "kind": null}]}
]}
EOF
cat > "$tmpdir/devtools.json" <<EOF
{"workspace_root": "$root/crates/devtools", "packages": [
  {"name": "devtools", "manifest_path": "$root/crates/devtools/Cargo.toml", "dependencies": []}
]}
EOF

decide() {
  printf '%s\n' "$@" | python3 -I "$scope" \
    --workspace "$tmpdir/workspace.json" --workspace "$tmpdir/devtools.json" \
    --package engine --package server 2> "$tmpdir/reasons"
}

expect() {
  local expected=$1 name=$2 actual
  shift 2
  actual="$(decide "$@")"
  if [ "$actual" != "$expected" ]; then
    printf 'FAIL %s: expected %s, got %s for:\n' "$name" "$expected" "$actual" >&2
    printf '  %s\n' "$@" >&2
    cat "$tmpdir/reasons" >&2
    exit 1
  fi
  echo "ok - $name"
}

expect true "an engine package's own source" crates/engine/src/lib.rs
expect true "a second engine package's test fixture" crates/server/tests/fixtures/config.json
expect true "a normal dependency of the engine" crates/common/src/lib.rs
expect true "a dev-dependency of the engine" crates/testkit/src/lib.rs
expect true "a dependency of a dependency" crates/base/src/lib.rs
expect true "a build dependency of an engine package" crates/telemetry/src/lib.rs
expect true "the lockfile, outside every package" Cargo.lock
expect true "a deployment the engine's crates include, outside every package" \
  deploy/engine/some-model/some-variant/tinfoil-config.yml
expect true "this workflow, outside every package" .github/workflows/rust-checks.yml
expect true "a directory named like a package, but no package's" crates/app-extra/src/lib.rs
expect true "one reaching path among others" crates/app/src/lib.rs crates/engine/src/lib.rs docs/x.md

expect false "a package the engine does not depend on" crates/app/src/lib.rs
expect false "a package that depends on the engine" crates/engine-tools/src/main.rs
expect false "a package nested in an engine package's directory" crates/engine/fuzz/src/main.rs
expect false "the dev tools' workspace" crates/devtools/Cargo.lock
expect false "markdown in an engine package" crates/engine/AGENTS.md
expect false "a path outside the Rust scope" docs/verification.md
expect false "no change at all"

if printf 'crates/engine/src/lib.rs\n' | python3 -I "$scope" \
  --workspace "$tmpdir/workspace.json" --package no-such-package > /dev/null 2> "$tmpdir/err"; then
  echo "FAIL an unknown engine package was accepted" >&2
  exit 1
fi
grep -q "no workspace package named no-such-package" "$tmpdir/err" ||
  { echo "FAIL the refusal does not name the unknown package" >&2; cat "$tmpdir/err" >&2; exit 1; }
echo "ok - an unknown engine package is refused"
