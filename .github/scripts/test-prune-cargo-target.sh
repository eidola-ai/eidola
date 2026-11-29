#!/usr/bin/env bash
# Drives .github/scripts/prune-cargo-target.py over a synthetic target
# directory: what a build used stays, what it did not use goes, the
# workspace's own units always go, a failed job's prune keeps every
# dependency, and a message set naming nothing changes nothing.
# bash + python3 stdlib, no toolchain.
set -euo pipefail

prune="$(cd "$(dirname "$0")" && pwd)/prune-cargo-target.py"
tmpdir="$(mktemp -d)"
trap 'rm -rf "$tmpdir"' EXIT

used_hash=1111111111111111
build_hash=2222222222222222
run_hash=3333333333333333
wasm_hash=4444444444444444
stale_hash=5555555555555555
member_hash=6666666666666666
path_hash=7777777777777777
tool_bin_hash=8888888888888888
tool_lib_hash=9999999999999999
decoy_hash=aaaaaaaaaaaaaaaa
deny_hash=bbbbbbbbbbbbbbbb

fixture() {
  local t="$tmpdir/target"
  rm -rf "$t"
  mkdir -p "$t/debug/deps" "$t/debug/.fingerprint" "$t/debug/build" \
    "$t/debug/incremental/x" "$t/debug/examples" "$t/tmp" \
    "$t/wasm32-unknown-unknown/debug/deps" "$t/wasm32-unknown-unknown/debug/.fingerprint"
  touch "$t/CACHEDIR.TAG" "$t/.rustc_info.json"
  # A dependency the build used, its build script, and that script's run.
  touch "$t/debug/deps/libserde-$used_hash.rlib" "$t/debug/deps/libserde-$used_hash.rmeta" \
    "$t/debug/deps/serde-$used_hash.d"
  mkdir -p "$t/debug/.fingerprint/serde-$used_hash" \
    "$t/debug/.fingerprint/serde-$build_hash" "$t/debug/.fingerprint/serde-$run_hash" \
    "$t/debug/build/serde-$build_hash" "$t/debug/build/serde-$run_hash/out"
  touch "$t/debug/build/serde-$build_hash/build-script-build" \
    "$t/debug/build/serde-$build_hash/build_script_build-$build_hash" \
    "$t/debug/build/serde-$run_hash/output"
  # The same dependency at a version this build no longer uses.
  touch "$t/debug/deps/libserde-$stale_hash.rlib" "$t/debug/deps/serde-$stale_hash.d"
  mkdir -p "$t/debug/.fingerprint/serde-$stale_hash"
  # A dependency's wasm32 build.
  touch "$t/wasm32-unknown-unknown/debug/deps/libjs_sys-$wasm_hash.rlib"
  mkdir -p "$t/wasm32-unknown-unknown/debug/.fingerprint/js-sys-$wasm_hash"
  # The workspace's own units: a library, an integration test, a build script.
  touch "$t/debug/deps/libeidola_app_core-$member_hash.rlib" \
    "$t/debug/deps/chat_path-$member_hash" "$t/debug/deps/chat_path-$member_hash.d"
  mkdir -p "$t/debug/.fingerprint/eidola-app-core-$member_hash" \
    "$t/debug/build/eidola-app-core-$member_hash"
  # A path dependency outside the workspace, rebuilt from its checkout too.
  touch "$t/debug/deps/libvendored-$path_hash.rlib"
  mkdir -p "$t/debug/.fingerprint/vendored-$path_hash"
  # A registry package built by `-p` (a dev tool): its binary and library
  # are root units, which cargo names by unhashed copies outside `deps`.
  # Beside them, the same tool's binary from another build, the same size
  # but other bytes, which only the contents tell apart.
  printf 'tool binary, this build\n' > "$t/debug/deps/rumdl-$tool_bin_hash"
  printf 'tool binary, that build\n' > "$t/debug/deps/rumdl-$decoy_hash"
  cp "$t/debug/deps/rumdl-$tool_bin_hash" "$t/debug/rumdl"
  printf 'tool library\n' > "$t/debug/deps/librumdl_lib-$tool_lib_hash.rlib"
  cp "$t/debug/deps/librumdl_lib-$tool_lib_hash.rlib" "$t/debug/librumdl_lib.rlib"
  touch "$t/debug/deps/rumdl-$tool_bin_hash.d" "$t/debug/deps/librumdl_lib-$tool_lib_hash.d"
  # A binary whose name has a dash: its hashed file is named for the crate.
  printf 'other tool binary\n' > "$t/debug/deps/cargo_deny-$deny_hash"
  cp "$t/debug/deps/cargo_deny-$deny_hash" "$t/debug/cargo-deny"
  mkdir -p "$t/debug/.fingerprint/cargo-deny-$deny_hash"
  mkdir -p "$t/debug/.fingerprint/rumdl-$tool_bin_hash" "$t/debug/.fingerprint/rumdl-$tool_lib_hash" \
    "$t/debug/.fingerprint/rumdl-$decoy_hash"
  # Top-level outputs of a profile.
  touch "$t/debug/eidola-cli" "$t/debug/eidola-cli.d" "$t/debug/.cargo-lock"
}

cat > "$tmpdir/metadata.json" <<EOF
{"target_directory": "$tmpdir/target", "packages": [
  {"name": "eidola-app-core", "targets": [{"name": "eidola_app_core"}, {"name": "chat_path"}]}
]}
EOF

# The messages of one build, shaped as cargo writes them: the used library,
# its build script (named by its unhashed hard link, inside the hashed
# directory) and that script's run, the wasm32 library, a workspace unit and
# a path dependency, which name nothing to keep, and the dev tool's library
# and binary, named by their unhashed copies.
cat > "$tmpdir/units.json" <<EOF
   Compiling serde v1.0.0
{"reason":"compiler-artifact","package_id":"registry+https://github.com/rust-lang/crates.io-index#serde@1.0.0","filenames":["$tmpdir/target/debug/deps/libserde-$used_hash.rlib","$tmpdir/target/debug/deps/libserde-$used_hash.rmeta"],"fresh":true}
{"reason":"compiler-artifact","package_id":"registry+https://github.com/rust-lang/crates.io-index#serde@1.0.0","filenames":["$tmpdir/target/debug/build/serde-$build_hash/build-script-build"],"fresh":true}
{"reason":"build-script-executed","package_id":"registry+https://github.com/rust-lang/crates.io-index#serde@1.0.0","out_dir":"$tmpdir/target/debug/build/serde-$run_hash/out"}
{"reason":"compiler-artifact","package_id":"registry+https://github.com/rust-lang/crates.io-index#js-sys@0.3.0","filenames":["$tmpdir/target/wasm32-unknown-unknown/debug/deps/libjs_sys-$wasm_hash.rlib"],"fresh":false}
{"reason":"compiler-artifact","package_id":"path+file:///src/crates/eidola-app-core#0.1.0","filenames":["$tmpdir/target/debug/deps/chat_path-$member_hash"],"fresh":false}
{"reason":"compiler-artifact","package_id":"path+file:///src/vendor/vendored#0.1.0","filenames":["$tmpdir/target/debug/deps/libvendored-$path_hash.rlib"],"fresh":true}
{"reason":"compiler-artifact","package_id":"registry+https://github.com/rust-lang/crates.io-index#rumdl@0.3.4","filenames":["$tmpdir/target/debug/librumdl_lib.rlib"],"fresh":true}
{"reason":"compiler-artifact","package_id":"registry+https://github.com/rust-lang/crates.io-index#rumdl@0.3.4","filenames":["$tmpdir/target/debug/rumdl"],"executable":"$tmpdir/target/debug/rumdl","fresh":true}
{"reason":"compiler-artifact","package_id":"registry+https://github.com/rust-lang/crates.io-index#cargo-deny@0.20.2","filenames":["$tmpdir/target/debug/cargo-deny"],"executable":"$tmpdir/target/debug/cargo-deny","fresh":true}
{"reason":"build-finished","success":true}
EOF
echo '{"reason":"build-finished","success":true}' > "$tmpdir/empty-units.json"

listing() {
  (cd "$tmpdir/target" && find . -mindepth 1 | LC_ALL=C sort)
}

expect_listing() {
  local name=$1 expected=$2 actual
  actual="$(listing)"
  if [ "$actual" != "$expected" ]; then
    printf 'FAIL %s\nexpected:\n%s\nactual:\n%s\n' "$name" "$expected" "$actual" >&2
    diff <(printf '%s\n' "$expected") <(printf '%s\n' "$actual") >&2 || true
    exit 1
  fi
  echo "ok - $name"
}

used_layout="$(printf '%s\n' "./CACHEDIR.TAG
./debug
./debug/.fingerprint
./debug/.fingerprint/serde-$used_hash
./debug/.fingerprint/serde-$build_hash
./debug/.fingerprint/serde-$run_hash
./debug/build
./debug/build/serde-$build_hash
./debug/build/serde-$build_hash/build-script-build
./debug/build/serde-$build_hash/build_script_build-$build_hash
./debug/build/serde-$run_hash
./debug/build/serde-$run_hash/out
./debug/build/serde-$run_hash/output
./debug/deps
./debug/deps/libserde-$used_hash.rlib
./debug/deps/libserde-$used_hash.rmeta
./debug/deps/serde-$used_hash.d
./wasm32-unknown-unknown
./wasm32-unknown-unknown/debug
./wasm32-unknown-unknown/debug/.fingerprint
./wasm32-unknown-unknown/debug/.fingerprint/js-sys-$wasm_hash
./wasm32-unknown-unknown/debug/deps
./wasm32-unknown-unknown/debug/deps/libjs_sys-$wasm_hash.rlib" \
  "./debug/.fingerprint/rumdl-$tool_bin_hash" \
  "./debug/.fingerprint/rumdl-$tool_lib_hash" \
  "./debug/deps/librumdl_lib-$tool_lib_hash.d" \
  "./debug/deps/librumdl_lib-$tool_lib_hash.rlib" \
  "./debug/deps/rumdl-$tool_bin_hash" \
  "./debug/deps/rumdl-$tool_bin_hash.d" \
  "./debug/.fingerprint/cargo-deny-$deny_hash" \
  "./debug/deps/cargo_deny-$deny_hash" | LC_ALL=C sort)"

fixture
python3 -I "$prune" --workspace "$tmpdir/metadata.json" "$tmpdir/units.json" > /dev/null
expect_listing "a complete prune keeps exactly the dependency units the build named" "$used_layout"

# A failed job: no messages, so every dependency stays, stale ones, the
# path dependency and the tool's other build included, while the workspace's own units and the profile
# outputs still go.
fixture
python3 -I "$prune" --workspace "$tmpdir/metadata.json" > /dev/null
expect_listing "a members-only prune keeps every dependency and drops the workspace's units" \
  "$(printf '%s\n' "$used_layout" \
    "./debug/.fingerprint/serde-$stale_hash" \
    "./debug/deps/libserde-$stale_hash.rlib" \
    "./debug/deps/serde-$stale_hash.d" \
    "./debug/.fingerprint/vendored-$path_hash" \
    "./debug/deps/libvendored-$path_hash.rlib" \
    "./debug/.fingerprint/rumdl-$decoy_hash" \
    "./debug/deps/rumdl-$decoy_hash" | LC_ALL=C sort)"

# Messages that name no dependency unit would empty the cache: refuse, and
# touch nothing.
fixture
before="$(listing)"
if python3 -I "$prune" --workspace "$tmpdir/metadata.json" "$tmpdir/empty-units.json" 2> "$tmpdir/err"; then
  echo "FAIL a message set naming no dependency was accepted" >&2
  exit 1
fi
grep -q "refusing to prune" "$tmpdir/err" || { echo "FAIL refusal message missing" >&2; cat "$tmpdir/err" >&2; exit 1; }
expect_listing "a message set naming no dependency is refused and changes nothing" "$before"

# An absent target directory (a job that built nothing) is not an error.
rm -rf "$tmpdir/target"
python3 -I "$prune" --workspace "$tmpdir/metadata.json" "$tmpdir/units.json" > /dev/null
echo "ok - an absent target directory is left absent"
