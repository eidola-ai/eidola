#!/usr/bin/env bash
# Every check that needs only bash, git, jq and python3 (3.11+, stdlib), and
# no toolchain: `just check` and rust-checks.yml both run this list, and a new
# check goes here. All of them run before the first failure is reported.
#
# They run on every pull request, whatever it changes: most guard code that
# otherwise runs only on a promotion or a `v*` tag, where a mistake either
# blocks a release or lets a bad one out. Each check's own header says what it
# holds.
set -uo pipefail

cd "$(dirname "$0")/.."

failed=()
run() {
  [ -z "${GITHUB_ACTIONS:-}" ] || echo "::group::$*"
  [ -n "${GITHUB_ACTIONS:-}" ] || echo "── $*"
  "$@" || failed+=("$*")
  [ -z "${GITHUB_ACTIONS:-}" ] || echo "::endgroup::"
}

# Release manifests and trust inputs.
run python3 -I scripts/check-manifest-determinism.py
run ./scripts/artifact-manifest.sh check-complete
run ./scripts/test-manifest-composition.sh
run python3 -I scripts/test-manifest-client-jobs.py
run python3 -I scripts/test-extract-static-cli.py
run ./scripts/test-nix-build-store.sh
run python3 -I scripts/check-server-crate-versions.py
run ./scripts/check-rust-toolchain.sh
run ./scripts/test-check-rust-toolchain.sh
run ./scripts/test-weights-hash.sh
run ./scripts/test-platform-endorsements-drift.sh
run python3 -I scripts/rebuild-platform-image/test_cvm.py
run python3 -I scripts/test-update-llama-cpp.py

# Image builds.
run python3 -I scripts/check-containerfile-fetch.py
run python3 -I scripts/check-containerfile-fetch.py --self-test
run python3 -I scripts/test-check-oci-stub-workspace.py

# Tagging, signing and publishing a release.
run ./scripts/test-workspace-version.sh
run ./scripts/test-check-tag-version.sh
run ./scripts/test-check-signing-identity.sh
run ./scripts/test-release-assets.sh
run ./scripts/test-shipping-zip.sh
run python3 -I scripts/test-release-notes.py
run python3 -I scripts/test-monitor-rekor.py
run python3 -I .github/scripts/test-promotion-review.py

# The local development stack's scripts.
run python3 -I scripts/test-dev.py

# CI's own gates.
run ./scripts/test-require-needs-success.sh
run ./scripts/test-check-legal-doc-versions.sh
run python3 -I scripts/check-python-isolated.py
run python3 -I .github/scripts/test-rust-check-scope.py
run python3 -I .github/scripts/test-run-workspace-tests.py
run .github/scripts/test-prune-cargo-target.sh

if [ "${#failed[@]}" -ne 0 ]; then
  for check in "${failed[@]}"; do
    [ -z "${GITHUB_ACTIONS:-}" ] || echo "::error::check failed: $check"
    echo "FAILED: $check" >&2
  done
  exit 1
fi
echo "all script checks passed"
