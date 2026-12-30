#!/usr/bin/env bash
# The manifest the generator composes, over fixtures.
#
# The rows each producer in `scripts/artifact-manifest.sh` composes, and the
# artifact set `check-complete` requires, are code that otherwise runs only on
# a build that measures real artifacts. So it runs here, on every PR:
#
#   * the mobile producer records the fixture bundle and APK
#     (scripts/fixtures/manifest-composition/: a small bundle, stand-in APK
#     bytes), and the script's own `verify-full` composes them with every
#     other row the schema requires (fixture values, `rows.json`), a fixture
#     enclave and fixture release fields, holds the result to the complete
#     artifact set, and requires it to equal the committed
#     `good-schema-<N>-emitted.json`, byte for byte, where N is the schema
#     the script emits;
#   * that manifest passes `scripts/check-manifest-determinism.sh`, and
#     `scripts/release-assets.sh` publishes the bundle container the
#     producer wrote, under the name its row has.
#
# App-core's claims check reads the same committed manifest, so the bytes the
# emitter writes are the bytes the reader is tested on. `--update` rewrites it
# after a deliberate change to the producers or the fixtures. A change of
# schema writes a new file and deletes the old one.
#
# Usage: scripts/test-manifest-composition.sh [--update]
# Needs bash, jq and python3; builds nothing.

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SCRIPT="$REPO_ROOT/scripts/artifact-manifest.sh"
FIXTURES="$REPO_ROOT/scripts/fixtures/manifest-composition"
SCHEMA="$(sed -n 's/^MANIFEST_SCHEMA_VERSION=\([0-9][0-9]*\)$/\1/p' "$SCRIPT")"
if [[ ! "$SCHEMA" =~ ^[0-9]+$ ]]; then
  echo "FAIL: $SCRIPT must assign MANIFEST_SCHEMA_VERSION on exactly one line" >&2
  exit 1
fi
EMITTED="$REPO_ROOT/scripts/fixtures/manifest-determinism/good-schema-${SCHEMA}-emitted.json"
UPDATE=0
case "${1:-}" in
  "") ;;
  --update) UPDATE=1 ;;
  *)
    echo "usage: $0 [--update]" >&2
    exit 2
    ;;
esac

TMP_ROOT="$(mktemp -d)"
trap 'rm -rf "$TMP_ROOT"' EXIT
failures=0
fail() {
  echo "FAIL: $*" >&2
  failures=$((failures + 1))
}

# The script finds the repository, and the producers it calls, with git.
cd "$REPO_ROOT"

echo "── the producers compose a complete schema-${SCHEMA} manifest ──"
"$SCRIPT" record-mobile --bundle-dir "$FIXTURES/bundle" --apk "$FIXTURES/unsigned.apk" \
  --output "$TMP_ROOT/mobile.json" --artifact-dir "$TMP_ROOT/assets" 2> "$TMP_ROOT/mobile.err"
for key in eidola-mobile-bundle eidola-mobile-android-apk; do
  if [[ "$(jq -r --arg k "$key" '.artifacts | has($k)' "$TMP_ROOT/mobile.json")" != "true" ]]; then
    fail "the mobile partial has no $key row"
  fi
done

# `verify-full` is the composition CI runs: merge the partials, hold the
# result to the artifact set the schema requires, and compare it with a
# manifest. The enclave block is supplied rather than measured (measuring
# downloads the platform's image), from a fixture, so a release that moves
# the real enclave does not move this file; so are the release fields, so
# neither a new tag nor an edit to the trust root or the privacy
# guarantees does.
enclave="$(jq -c 'del(.schema_version)' "$FIXTURES/server-enclave.json")"
release_fields="$(jq -c . "$FIXTURES/release-fields.json")"
target="$EMITTED"
if [[ "$UPDATE" -eq 1 ]]; then
  target="$TMP_ROOT/emitted.json"
  : > "$target"
fi
if ! ENCLAVE_MEASUREMENTS="$enclave" MANIFEST_RELEASE_FIELDS="$release_fields" "$SCRIPT" verify-full \
  --partial "$FIXTURES/rows.json" \
  --partial "$TMP_ROOT/mobile.json" \
  --manifest "$target" \
  --server-enclave "$FIXTURES/server-enclave.json" \
  --output "$TMP_ROOT/composed.json" > "$TMP_ROOT/verify.out" 2>&1; then
  if [[ "$UPDATE" -eq 1 ]] && ! grep -q "carry the artifact set" "$TMP_ROOT/verify.out"; then
    cp "$TMP_ROOT/composed.json" "$EMITTED"
    echo "wrote $EMITTED"
  else
    cat "$TMP_ROOT/verify.out" >&2
    fail "verify-full refused the composition (or it is not $EMITTED)"
  fi
fi
if [[ "$UPDATE" -eq 0 ]] && ! cmp -s "$TMP_ROOT/composed.json" "$EMITTED"; then
  fail "the composed manifest is not byte for byte $EMITTED (run with --update after a deliberate change)"
fi

echo "── the emitted manifest passes the determinism gate ──"
if ! "$REPO_ROOT/scripts/check-manifest-determinism.sh" --manifest "$TMP_ROOT/composed.json" \
  --workflow "$REPO_ROOT/.github/workflows/artifacts.yml" > "$TMP_ROOT/determinism.out" 2>&1; then
  cat "$TMP_ROOT/determinism.out" >&2
  fail "check-manifest-determinism.sh refused the composition"
fi

echo "── the bundle container the producer wrote is the asset its row publishes ──"
jq '{schema_version, artifacts: {"eidola-mobile-bundle": .artifacts["eidola-mobile-bundle"]}}' \
  "$TMP_ROOT/composed.json" > "$TMP_ROOT/bundle-only.json"
if ! "$REPO_ROOT/scripts/release-assets.sh" verify --manifest "$TMP_ROOT/bundle-only.json" \
  --dir "$TMP_ROOT/assets" > "$TMP_ROOT/assets.out" 2>&1; then
  cat "$TMP_ROOT/assets.out" >&2
  fail "release-assets.sh refused the container the producer wrote"
elif ! grep -q 'eidola-mobile-bundle.tar$' "$TMP_ROOT/assets.out"; then
  fail "release-assets.sh did not publish eidola-mobile-bundle.tar"
fi

if [[ "$failures" -gt 0 ]]; then
  echo "$failures composition check(s) failed" >&2
  exit 1
fi
echo "OK: the generator composes a schema-${SCHEMA} manifest every gate accepts"
