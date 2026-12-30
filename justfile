set dotenv-load

# List available recipes
default:
    @just --list

# --- Development ---

# Run the local CPU stack, including the development gateway (detached).
dev:
    ./scripts/dev.sh --container

# Run the CPU engine, shims and database; write .env.local for dev-gateway.
services:
    ./scripts/dev.sh --host

# Run the development gateway on the host after `just services`.
dev-gateway:
    #!/usr/bin/env bash
    set -euo pipefail
    [ -f .env.local ] || { echo 'Run just services first' >&2; exit 1; }
    set -a
    source .env.local
    set +a
    exec cargo run -p eidola-server-gateway --features local-dev --example local_gateway

# Give a local account test credits without Stripe (default: one million).
dev-credit account credits="1000000":
    ./scripts/dev-credit.sh '{{account}}' '{{credits}}'

# Validate client -> gateway -> CPU engine, issuance and settlement, in a temporary profile.
dev-test:
    cargo test -p eidola-app-core --test chat_path local_cpu_stack_completes_a_paid_turn -- --ignored --exact --nocapture

# Check local orchestration, checkpoint verification and Compose without starting services.
test-dev:
    python3 scripts/test-dev.py
    ./scripts/test-weights-hash.sh
    docker compose --profile '*' config --quiet

# Stop everything started by `just dev` or `just services`.
down:
    docker compose --profile gateway --profile stripe --profile billing down --remove-orphans

# Point this machine's client (GUI + CLI) at the local dev stack
client-local:
    ./scripts/local-client.sh enable

# Undo `just client-local` — back to the built-in trust-root pins
client-reset:
    ./scripts/local-client.sh disable

# A development inference node reached directly, as a direct engine: the
# synthetic Qwen3.5 dev model on the CPU executor at 127.0.0.1:8090, named by
# its weights hash as a pinned node is, behind the attestation shim mock at
# https://localhost:8453 (its certificates under .dev-certs). Prints the
# commands that point a client at it. Its weights are in no catalog, so a
# client refuses them (they are not weights this build serves); the
# integration test `cargo test -p eidola-app-core --test engine_direct` drives
# the client against the same node with test weights made servable. Ctrl-C
# stops both.
#
# Run a development inference node behind the shim mock, to reach directly
engine-direct:
    #!/usr/bin/env bash
    set -euo pipefail
    dir=target/engine-dev-model-qwen35
    hash=$(cargo run -q -p eidola-server-engine --example dev_model -- --qwen35 "$dir")
    measurement=$(printf '31%.0s' $(seq 48))
    host_data=$(printf '42%.0s' $(seq 32))
    cargo build -q -p eidola-server-engine -p tinfoil-shim-mock
    MODEL_ID="$hash" WEIGHTS_DIR="$dir" WEIGHTS_SHA256="$hash" WEIGHTS_STORAGE=dev-writable \
    GATEWAY_TOKEN=dev-gateway-token EXECUTOR=cpu BIND_ADDR=127.0.0.1:8090 KV_BLOCK_SIZE=16 \
    KV_BLOCKS=1024 MAX_MODEL_LEN=4096 MAX_SEQS=8 MAX_BATCHED_TOKENS=512 MAX_PREFILL_CHUNK=512 \
    DRAFT_TOKENS=2 MAX_REQUESTS=32 PREFIX_CACHE=true CACHE_IDLE_TTL_SECS=900 \
    CACHE_MAX_AGE_SECS=7200 KV_HOST_BYTES=0 \
      target/debug/eidola-server-engine &
    node=$!
    UPSTREAM_URL=http://127.0.0.1:8090 LISTEN_ADDR=127.0.0.1:8453 CERT_DIR=.dev-certs \
    DEV_MEASUREMENT="$measurement" DEV_HOST_DATA="$host_data" \
      target/debug/tinfoil-shim-mock &
    shim=$!
    trap 'kill $node $shim 2>/dev/null' EXIT
    pin=$(printf '{"platform":{"sev_snp":{"measurement":"%s","host_data":"%s","guest_policy":"0x30133"}}}' "$measurement" "$host_data")
    cat <<EOT
    weights hash: $hash
    point a client at it (quit any running Eidola first; trust .dev-certs/tls-ca.pem
    as \`just client-local\` prints for the gateway's shim):
      eidola backend add eidola-engine dev-node --base-url https://localhost:8453
      printf %s dev-gateway-token | eidola backend token dev-node
      eidola configure --backend dev-node --trust-pin '$pin' \\
        --hardware-root-ca .dev-certs/ark.pem --hardware-intermediate-ca .dev-certs/ask.pem
      eidola backend models dev-node
    EOT
    wait

# Drop/recreate the local database. Rerun dev/services to seed engine placement.
db-reset:
    docker compose exec postgres dropdb -U eidola --if-exists eidola
    docker compose exec postgres createdb -U eidola eidola
    docker compose exec -T postgres psql -U eidola -d eidola -v ON_ERROR_STOP=1 -f - < crates/eidola-schema/schema.sql

# --- Build (local toolchain, fast iteration) ---

# Build a system: gateway, accounts, billing, cli, gui, notepad, www, or engine-server
build system:
    #!/usr/bin/env bash
    set -euo pipefail
    case "{{ system }}" in
      gateway)
        cargo build -p eidola-server-gateway
        ;;
      accounts)
        cargo build -p eidola-server-accounts
        ;;
      billing)
        cargo build -p eidola-billing-worker
        ;;
      cli)
        cargo build -p eidola-cli
        ;;
      gui)
        # The CLI is part of the app's payload on every platform.
        cargo build -p eidola-gui -p eidola-cli
        # On macOS, also assemble a proper .app bundle. AppKit needs an
        # Info.plist alongside the binary to treat the process as a real
        # app (vs. a command-line tool); otherwise menu key-equivalent
        # dispatch breaks when no window has key focus.
        if [[ "$(uname -s)" == "Darwin" ]]; then
          ./scripts/package-gui-app.sh debug
        fi
        ;;
      notepad)
        # A personal markdown editor on Eidola's writing surface; bundled
        # on macOS for the same reasons as the GUI, plus its document types.
        cargo build -p eidola-notepad
        if [[ "$(uname -s)" == "Darwin" ]]; then
          ./scripts/package-notepad-app.sh debug
        fi
        ;;
      www)
        # Build the website to target/www (drafts excluded, as deployed).
        cargo run -q -p eidola-www -- build
        ;;
      engine-server)
        cargo build -p eidola-server-engine
        ;;
      *)
        echo "error: unknown system '{{ system }}' (expected: gateway, accounts, billing, cli, gui, notepad, www, engine-server)" >&2
        exit 1
        ;;
    esac

# Build the inference node's OCI image the way CI does (Docker, linux/amd64:
# emulated on other hosts, and slow there) and print its digest, the value an
# engine deployment's tinfoil-config.yml pins. The GPU kernel image it is
# built from is built too, and the build fails unless that image's digest is
# the one oci/eidola-server-engine/Containerfile pins.
engine-image:
    #!/usr/bin/env bash
    set -euo pipefail
    metadata="$(mktemp)"
    trap 'rm -f "$metadata"' EXIT
    ./scripts/artifact-manifest.sh build --ensure-builder --targets server-engine --metadata-file "$metadata"
    jq -r '."server-engine"."containerimage.digest"' "$metadata"

# Build the inference engine's GPU kernels ahead of time on a GPU-less Linux
# builder (pinned Nix in a pinned container; requires Docker). `--verify` fails
# unless the result equals the committed kernels.manifest.json byte for byte;
# `--update` rewrites it. See crates/eidola-engine-kernels/AGENTS.md.
engine-kernels *args:
    crates/eidola-engine-kernels/scripts/build-in-docker.sh {{args}}

# Build the GPU kernel image the inference node's image is built from, as CI
# does, and print its digest: the value oci/eidola-server-engine/Containerfile
# pins on its `AS kernels` line, moved in the same commit as any change to the
# kernels. See crates/eidola-engine-kernels/AGENTS.md.
engine-kernels-image:
    #!/usr/bin/env bash
    set -euo pipefail
    metadata="$(mktemp)"
    trap 'rm -f "$metadata"' EXIT
    ./scripts/artifact-manifest.sh build --ensure-builder --targets engine-kernels --metadata-file "$metadata"
    jq -r '."engine-kernels"."containerimage.digest"' "$metadata"

# Vendor a release of the platform provider's signed platform endorsements
# (`platform-vX.Y.Z` of tinfoilsh/cvmimage) into
# releases/trust/platform-endorsements/<tag>/: downloads the release file and
# its attestation bundle, verifies them offline exactly as the gateway's build
# does, and writes only what verified, for review. The one network fetch of
# the endorsements; no build reads the network. See deploy/engine/README.md.
engine-platform-endorsements tag:
    ./scripts/engine-platform-endorsements.sh {{tag}}

# Build the bundled on-device inference engine sidecar (static llama.cpp
# `llama-server`) via Nix and materialize it at
# crates/eidola-gui/build/llama-server. `just build gui` / `just run gui`
# then copy it into the dev Eidola.app so the `local` backend has an engine.
# Optional for dev — a checkout without it just shows the missing-engine
# state (or set `llama_server_path`). Requires Nix.
engine:
    nix build .#llama-server -o crates/eidola-gui/build/llama-server

# --- Mobile app and shells (mobile/AGENTS.md, crates/eidola-mobile/AGENTS.md) ---

# Build the app bundle the shells embed (--self-test, --dev-backend URL, --out DIR)
mobile-bundle *args:
    mobile/build-bundle.sh {{args}}

# Two clean builds of the app bundle, byte for byte identical
mobile-bundle-repro *args:
    mobile/bundle-repro.sh {{args}}

# The release app bundle, built in the pinned StageX toolchain (Docker; --no-cache, --out DIR); prints its digest
mobile-bundle-release *args:
    mobile/build-bundle-release.sh {{args}}

# The app's headless self-test in the iOS Simulator or Android emulator against local shims
mobile-self-test platform *args:
    mobile/self-test.sh {{platform}} {{args}}

# Build the iOS shell for the Simulator (--bundle DIR, --release, --device)
mobile-ios-sim *args:
    mobile/ios/build.sh {{args}}

# Run the contract test page in the iOS Simulator under XCUITest (own simulator)
mobile-ios-test *args:
    mobile/ios/test-sim.sh {{args}}

# Build the Android shell APK (--bundle DIR, --debug, --aab, --out DIR)
mobile-android *args:
    mobile/android/build.sh {{args}}

# Run the contract test page on the Android emulator (own AVD)
mobile-android-test *args:
    mobile/android/test-emulator.sh {{args}}

# The phone interface's UI test in the iOS Simulator: real taps and typing, a local model stub
mobile-ios-ui-test *args:
    mobile/ios/test-ui.sh {{args}}

# The phone interface's UI test on the Android emulator: adb taps and typing, a local model stub
mobile-android-ui-test *args:
    mobile/android/test-ui.sh {{args}}

# Two clean Android builds, identical (APK and App Bundle), and a signed APK strips back to them
mobile-android-repro *args:
    mobile/android/repro.sh {{args}}

# Build and run a system: gateway, accounts, billing, cli, gui, notepad, www, or engine-server
[positional-arguments]
run system *args:
    #!/usr/bin/env bash
    set -euo pipefail
    system="$1"
    shift
    case "$system" in
      gateway)
        cargo run -p eidola-server-gateway -- "$@"
        ;;
      accounts)
        cargo run -p eidola-server-accounts -- "$@"
        ;;
      billing)
        cargo run -p eidola-billing-worker -- "$@"
        ;;
      cli)
        cargo run -p eidola-cli -- "$@"
        ;;
      gui)
        # Build + assemble the .app, then `open` it so AppKit launches us
        # in app-mode (full menu / key-equivalent dispatch). `cargo run`
        # alone would launch the bare binary, which AppKit treats as a
        # tool — visible in the menu bar showing "eidola-gui" instead of
        # "Eidola" and breaking ⌘N / ⌘Q etc. when no window has key
        # focus. On non-macOS we fall back to `cargo run`.
        if [[ "$(uname -s)" == "Darwin" ]]; then
          just build gui
          # A running stable copy must not swallow the dev launch. Pass
          # the profile explicitly through LaunchServices, even if empty.
          launch=(open -n -W)
          if [[ -n "${EIDOLA_PROFILE_DIR+x}" ]]; then
            launch+=(--env "EIDOLA_PROFILE_DIR=$EIDOLA_PROFILE_DIR")
          fi
          "${launch[@]}" "crates/eidola-gui/build/Eidola.app" --args "$@"
        else
          cargo run -p eidola-gui -- "$@"
        fi
        ;;
      notepad)
        if [[ "$(uname -s)" == "Darwin" ]]; then
          just build notepad
          open -W "crates/eidola-notepad/build/Eidola Notepad.app" --args "$@"
        else
          cargo run -p eidola-notepad -- "$@"
        fi
        ;;
      www)
        # Dev server at http://127.0.0.1:8000 — drafts included, rebuilds
        # on change. Pass --addr <host:port> to override.
        cargo run -q -p eidola-www -- serve "$@"
        ;;
      engine-server)
        # An inference node on 127.0.0.1:8090 serving the synthetic dev model (random
        # weights, gibberish output) through the CPU executor: MiMo-V2.6's, or with
        # `qwen` (`qwen35`, `qwen4`) as the first argument Qwen3.8's (Qwen3.5's, Qwen4's).
        # Gateway token: `dev-gateway-token`;
        # the weights hash is printed below and served by GET /v1/engine/info. No
        # EIDOLA_ENV_PREFIX, so the names are read as written. See
        # crates/eidola-server-engine/AGENTS.md.
        dir=target/engine-dev-model id=mimo-dev family=
        if [ "${1:-}" = qwen ]; then
          dir=target/engine-dev-model-qwen id=qwen-dev family=--qwen
          shift
        elif [ "${1:-}" = qwen35 ]; then
          dir=target/engine-dev-model-qwen35 id=qwen35-dev family=--qwen35
          shift
        elif [ "${1:-}" = qwen4 ]; then
          dir=target/engine-dev-model-qwen4 id=qwen4-dev family=--qwen4
          shift
        fi
        hash=$(cargo run -q -p eidola-server-engine --example dev_model -- ${family:+"$family"} "$dir")
        echo "weights hash: $hash"
        MODEL_ID="$id" \
        WEIGHTS_DIR="$dir" \
        WEIGHTS_SHA256="$hash" \
        WEIGHTS_STORAGE=dev-writable \
        GATEWAY_TOKEN=dev-gateway-token \
        EXECUTOR=cpu \
        BIND_ADDR=127.0.0.1:8090 \
        KV_BLOCK_SIZE=16 \
        KV_BLOCKS=1024 \
        MAX_MODEL_LEN=4096 \
        MAX_SEQS=8 \
        MAX_BATCHED_TOKENS=512 \
        MAX_PREFILL_CHUNK=512 \
        DRAFT_TOKENS=2 \
        MAX_REQUESTS=32 \
        PREFIX_CACHE=true \
        CACHE_IDLE_TTL_SECS=900 \
        CACHE_MAX_AGE_SECS=7200 \
        KV_HOST_BYTES=0 \
          cargo run -p eidola-server-engine -- "$@"
        ;;
      *)
        echo "error: unknown system '$system' (expected: gateway, accounts, billing, cli, gui, notepad, www, engine-server)" >&2
        exit 1
        ;;
    esac

# --- Checks & Tests (inner loop, runs on host) ---

# Lint and format check
check:
    cargo clippy --all-targets -- -D warnings
    cargo fmt --check
    rumdl check .
    cargo-deny check licenses bans sources
    cargo-deny --manifest-path crates/devtools/Cargo.toml check licenses sources
    ./scripts/check-manifest-determinism.sh
    python3 -I scripts/check-server-crate-versions.py
    ./scripts/test-workspace-version.sh
    ./scripts/check-rust-toolchain.sh
    ./scripts/test-check-rust-toolchain.sh
    python3 -I scripts/check-containerfile-fetch.py
    python3 -I scripts/check-containerfile-fetch.py --self-test
    ./scripts/test-require-needs-success.sh
    ./scripts/artifact-manifest.sh check-complete
    ./scripts/test-release-assets.sh
    python3 -I scripts/test-release-notes.py
    python3 -I .github/scripts/test-promotion-review.py
    ./scripts/test-manifest-schema-flip.sh
    python3 -I scripts/test-manifest-client-jobs.py
    ./scripts/test-check-signing-identity.sh
    ./scripts/test-weights-hash.sh
    python3 -I scripts/test-monitor-rekor.py
    ./scripts/test-platform-endorsements-drift.sh

# Apply auto-fixable markdown formatting via rumdl
format:
    cargo fmt
    rumdl check . --fix

# Render gpui views to PNGs in crates/eidola-gui/tests/snapshots/ — local-only debug
# aid (gitignored), not a regression gate. Pixel diffs aren't bit-stable
# across machines, so committed regression checks live in tests/behavior.rs.
render-snapshots *args:
    EIDOLA_RUN_VISUAL_TESTS=1 cargo test -p eidola-gui --test visual {{ args }}

# Accept the current rendered output as the new local visual baseline.
render-snapshots-update:
    UPDATE_SNAPSHOTS=1 cargo test -p eidola-gui --test visual

# Interactive UI driver for agent-led QA: real offscreen-rendered windows
# driven over a JSON-lines stdin/stdout protocol (open scenes, list named
# elements, click, type, screenshot). Protocol docs in
# crates/eidola-gui/examples/driver.rs.
driver:
    cargo run -p eidola-gui --example driver

# Run all tests
test:
    cargo test

# Run integration tests (requires: just services && just db-reset)
test-integration:
    BILLING_TEST_DATABASE_URL="${BILLING_TEST_DATABASE_URL:-${DATABASE_URL:-postgres://eidola@localhost/eidola?sslmode=verify-full}}" DATABASE_URL="${DATABASE_URL:-postgres://eidola@localhost/eidola?sslmode=verify-full}" DATABASE_SSL_CERT="${DATABASE_SSL_CERT:-$(cat .dev-certs/postgres/ca.pem)}" CREDENTIAL_MASTER_KEY="${CREDENTIAL_MASTER_KEY:-0000000000000000000000000000000000000000000000000000000000000000}" cargo test -p eidola-server-gateway -- --ignored

# Billing tests create isolated schemas; set BILLING_TEST_DATABASE_URL explicitly.
test-billing:
    #!/usr/bin/env bash
    set -euo pipefail
    : "${BILLING_TEST_DATABASE_URL:?set BILLING_TEST_DATABASE_URL to a disposable Postgres database}"
    # The local database's root, unless DATABASE_SSL_CERT names another.
    if [ -z "${DATABASE_SSL_CERT:-}" ] && [ -f .dev-certs/postgres/ca.pem ]; then
        DATABASE_SSL_CERT="$(cat .dev-certs/postgres/ca.pem)"
        export DATABASE_SSL_CERT
    fi
    cargo test -p eidola-billing -- --ignored --test-threads=1
    cargo test -p eidola-billing-worker -- --ignored --test-threads=1
    cargo test -p eidola-server-accounts -- --ignored --test-threads=1

# Load the paid gateway path and the account service on a disposable stack
# (its own Postgres container, a mock engine node, optimized servers) and
# print aggregate latencies, refusals, settlement and gateway memory. Flags go
# to the harness: `just load --rate 8 --duration 60`, `just load --help`.
load *args:
    cargo build --release --config 'profile.release.lto=false' --config 'profile.release.codegen-units=16' \
        -p eidola-server-gateway --features eidola-server-gateway/local-dev --example local_gateway
    cargo build --release --config 'profile.release.lto=false' --config 'profile.release.codegen-units=16' \
        -p eidola-server-accounts --bin eidola-server-accounts
    cargo run --release --config 'profile.release.lto=false' --config 'profile.release.codegen-units=16' \
        -p eidola-loadtest --bin eidola-load -- {{args}}

# The load harness's seconds-long smoke run, as CI runs it (Docker Postgres
# unless BILLING_TEST_DATABASE_URL names a disposable server).
load-smoke:
    #!/usr/bin/env bash
    set -euo pipefail
    if [ -n "${BILLING_TEST_DATABASE_URL:-}" ] && [ -z "${DATABASE_SSL_CERT:-}" ] && [ -f .dev-certs/postgres/ca.pem ]; then
        DATABASE_SSL_CERT="$(cat .dev-certs/postgres/ca.pem)"
        export DATABASE_SSL_CERT
    fi
    cargo build -p eidola-server-gateway --features eidola-server-gateway/local-dev --example local_gateway
    cargo build -p eidola-server-accounts --bin eidola-server-accounts
    cargo test -p eidola-loadtest --test smoke -- --ignored --nocapture

# Schema migration tests create and drop databases of their own, so the role
# in BILLING_TEST_DATABASE_URL needs CREATEDB.
test-schema:
    #!/usr/bin/env bash
    set -euo pipefail
    : "${BILLING_TEST_DATABASE_URL:?set BILLING_TEST_DATABASE_URL to a disposable Postgres database}"
    if [ -z "${DATABASE_SSL_CERT:-}" ] && [ -f .dev-certs/postgres/ca.pem ]; then
        DATABASE_SSL_CERT="$(cat .dev-certs/postgres/ca.pem)"
        export DATABASE_SSL_CERT
    fi
    cargo test -p eidola-schema -- --include-ignored --test-threads=1

# Run E2E webhook smoke tests (requires STRIPE_API_KEY)
test-webhook-smoke:
    ./scripts/test-webhook-smoke.sh

# --- Codegen ---

# Regenerate OpenAPI spec
update-openapi:
    ./scripts/update-gateway-openapi.sh

# Regenerate every identity asset from the brand geometry (macOS only —
# the .icns needs iconutil; Assets.car needs actool + ictool). See
# brand/AGENTS.md.
update-brand:
    python3 brand/generate.py

# Re-run the Apple detached-signature round-trip checks (macOS only) against
# a built universal .app: ad-hoc signing determinism, detach -> apply byte
# equality on both slices and the arm64-only sidecar, the __LINKEDIT vmsize
# transitions, the placement-driven apply onto the artifact as built, and
# codesign --verify --deep --strict. With no argument it
# builds .#eidola-gui-macos-universal first, which is slow; pass a path to
# an already-built Eidola.app to skip that. Result and verdict:
# scripts/fixtures/apple-roundtrip/round-trip.md.
apple-roundtrip *args:
    ./scripts/apple-roundtrip.sh {{ args }}

# Cross-platform external verification: unpack the reproducible unsigned app
# and detached signature archives, reconstruct the signed app in a temporary
# directory, check every recorded byte/hash, and print structurally parsed
# embedded claims. Apple trust is established by the authenticated release
# attestation, not by this structural parser alone.
#
# unsigned_archive is the flake's gzip'd POSIX tar
# (nix build .#eidola-gui-macos-universal-archive) — the bytes
# artifact-manifest.json binds through archiveSha256. Either argument may
# also be a zip; the container is read from the file's magic bytes.
verify-apple unsigned_archive signature_bundle:
    ./scripts/verify-apple.sh "{{ unsigned_archive }}" "{{ signature_bundle }}"

# Regression over both containers verify-apple reads, including Nix archives
# whose app directories extract read-only. Runs its body twice: once under the
# host's userland, once under GNU tar + mawk (native on a GNU host, otherwise
# via nix shell). Without either it says so and skips that second pass.
test-verify-apple:
    ./scripts/test-verify-apple.sh

# Developer ID signing and notarization of a tag's macOS app, by hand on a
# Mac: what artifacts.yml's `macos-sign` and `macos-signed-assets` jobs do,
# with the same APPLE_* variables in the environment
# (docs/contributing/release-macos-signing.md). HEAD must be the tag, with a
# clean tree, so the manifest the unsigned build is checked against is the
# tagged one. Downloads the release's unsigned build, signs, notarizes,
# staples, detaches and checks (scripts/sign-macos-release.sh all), then
# attaches both files to the release; never replaces one already there.
# Trailing args go to the script (e.g. --release-tool PATH).
release-sign-macos tag *args:
    #!/usr/bin/env bash
    set -euo pipefail
    tag='{{ tag }}'
    root="$(git rev-parse --show-toplevel)"
    if [ "$(git rev-parse HEAD)" != "$(git rev-parse "$tag^{commit}")" ]; then
      echo "error: HEAD is not $tag; check it out (git checkout $tag)" >&2
      exit 1
    fi
    if [ -n "$(git status --porcelain)" ]; then
      echo "error: the working tree has changes; the manifest must be the tagged one (git status)" >&2
      exit 1
    fi
    version="${tag#v}"
    shipped="Eidola-$version-macos-universal.zip"
    sigbundle="eidola-gui-$version-macos-universal.sigbundle.zip"
    attached="$(gh release view "$tag" --json assets --jq '.assets[].name')"
    for name in "$shipped" "$sigbundle"; do
      if printf '%s\n' "$attached" | grep -qxF "$name"; then
        echo "error: $tag already carries $name; delete both deliberately to sign again" >&2
        exit 1
      fi
    done
    input="$(mktemp -d "${TMPDIR:-/tmp}/eidola-macos-unsigned.XXXXXX")"
    trap 'rm -rf "$input"' EXIT
    gh release download "$tag" --pattern eidola-gui-macos-universal-unsigned.zip --dir "$input"
    out="$root/target/macos-signing/$tag"
    rm -rf "$out"
    "$root/scripts/sign-macos-release.sh" all \
      --unsigned "$input/eidola-gui-macos-universal-unsigned.zip" \
      --manifest "$root/artifact-manifest.json" \
      --version "$version" --out "$out" {{ args }}
    gh release upload "$tag" "$out/$shipped" "$out/$sigbundle"

# --- CI / Release ---

# Assert no key-dependent value can reach artifact-manifest.json: the
# per-type field allow-list, the signing-material key deny-list, and the
# job-graph rule that keeps signing out of the manifest's inputs. Runs the
# bad fixtures too, so the check is proven to still bite.
check-manifest-determinism:
    ./scripts/check-manifest-determinism.sh

# Pack a directory tree into the macOS shipping container, byte for byte —
# the re-zip half of forward verification, for the tree `just verify-apple`
# reconstructs. Same recipe the flake's zip derivation runs; runs on macOS
# or Linux with POSIX shell and Info-ZIP.
pack-shipping-zip tree output:
    ./scripts/pack-shipping-zip.sh "{{ tree }}" "{{ output }}"

# Symlink and determinism regressions for the shipping-zip recipe, and the
# assertion that the flake runs it rather than restating it. Info-ZIP only
# — no Nix, no toolchain.
test-shipping-zip:
    ./scripts/test-shipping-zip.sh

# Drive every branch of the release-asset check — the gate between the
# signed manifest and the files a tagged release attaches. That check
# otherwise runs only on a real `v*` tag; this runs it on every PR.
test-release-assets:
    ./scripts/test-release-assets.sh
    ./scripts/test-weights-hash.sh

# Run the next manifest schema's emit side over fixtures, with the emitted
# schema flipped in a copy of the script; --update rewrites its fixture.
test-manifest-schema-flip *args:
    ./scripts/test-manifest-schema-flip.sh {{args}}

# Compute enclave measurements from deploy/gateway/tinfoil-config.yml and CVM artifacts
measure:
    ./scripts/artifact-manifest.sh measure

# Update artifact-manifest.json in trust order, then build clients concurrently.
# One native Nix job overlaps up to two Docker jobs (--docker-jobs N to tune).
# Darwin builds both Linux architectures too; Linux carries over the macOS
# artifacts and the other architecture's deb, which CI verifies.
update-manifest *args:
    ./scripts/artifact-manifest.sh update --ensure-builder {{args}}

# List attestant signing keys on a PKCS#11 token (YubiKey/SmartCard/HSM)
# and print PIN-free cosign --key URIs (no pin-value, no slot-id). Reads
# only public objects, so it never prompts for or emits a PIN. Copy the
# printed uri into EIDOLA_ATTESTANT_COSIGN_KEY. Optional --module-path
# /path/to/libykcs11.{dylib,so} if auto-detection misses it. Full runbook:
# docs/contributing/release-attestant-yubikey.md
release-list-keys *args:
    cargo run -q -p release-tool -- pkcs11 list {{ args }}

# Capture INFORMATIONAL hardware-provenance evidence for an attestant key
# (YubiKey-PIV): runs ykman to write the slot-9c attestation cert + F9
# intermediate under releases/trust/attestant-provenance/<id>/ and fills
# meta.json (serial/firmware/PIN+touch policy parsed from the attestation
# cert). Not consulted by trust evaluation — see that dir's README.
# Non-YubiKey attestants populate the bundle by hand.
release-provenance-capture id *args:
    cargo run -q -p release-tool -- provenance capture --attestant-id {{ id }} {{ args }}

# (Re)derive meta.json device fields from a bundle's committed attestation
# cert — offline, no device/ykman. No args enriches every bundle; pass
# --attestant-id <id> for one.
release-provenance-enrich *args:
    cargo run -q -p release-tool -- provenance enrich {{ args }}

# Verify each committed provenance bundle's attestation cert matches the
# fingerprint its meta.json claims and is still pinned (vendor-neutral;
# CI-friendly). A bundle for an unpinned fingerprint fails as stale.
release-provenance-check *args:
    cargo run -q -p release-tool -- provenance check {{ args }}

# Confirm this clean checkout is the tag GitHub has, and print its commit.
[private]
release-checkout tag:
    #!/usr/bin/env bash
    set -euo pipefail
    tag='{{ tag }}'
    commit="$(git rev-parse --verify "refs/tags/$tag^{commit}")"
    remote="$(git ls-remote origin "refs/tags/$tag" "refs/tags/$tag^{}" | sort -k2 | tail -n1 | cut -f1)"
    if [ "$remote" != "$commit" ]; then
      echo "error: tag $tag is ${remote:-missing} on origin but $commit here; fetch the pushed tag (git fetch origin --tags --force)" >&2
      exit 1
    fi
    if [ "$(git rev-parse HEAD)" != "$commit" ]; then
      echo "error: HEAD is not $tag; check it out (git checkout $tag)" >&2
      exit 1
    fi
    if [ -n "$(git status --porcelain)" ]; then
      echo "error: the working tree has changes; use a clean checkout of $tag (git status)" >&2
      exit 1
    fi
    echo "$commit"

# Reproduce a release: rebuild everything `tag`'s manifest records from a
# clean checkout of it, require the result to equal the committed manifest,
# and print the commit and the manifest SHA-256 that `release-attest` asks
# for. Runs on any Mac the attestant exclusively controls; it needs no
# signing key and need not be the machine that attests. Only the number of
# concurrent Docker builds can be set: the manifest script's other options
# can redirect what the comparison below reads, or change what is built.
release-reproduce tag docker_jobs='2':
    #!/usr/bin/env bash
    set -euo pipefail
    commit="$({{ just_executable() }} release-checkout '{{ tag }}')"
    ./scripts/artifact-manifest.sh update --ensure-builder --complete --docker-jobs '{{ docker_jobs }}'
    if [ -n "$(git status --porcelain)" ]; then
      git status --short >&2
      echo "error: this build does not reproduce {{ tag }}; do not attest it. The files above differ from the tag (git diff)" >&2
      exit 1
    fi
    echo
    echo "Reproduced {{ tag }}"
    echo "Git commit:       $commit"
    echo "Manifest SHA-256: $(shasum -a 256 artifact-manifest.json | cut -d' ' -f1)"

# The release tool that attests and publishes `tag`, built from the release
# its manifest names as `previous_release`. The first release and the
# pinned break after v0.1.1 use `tag` itself (releases/README.md).
# First confirms this clean checkout is the tag GitHub has. Builds in
# a detached worktree under target/release-tool/ and prints the binary's
# path. For ordinary releases EIDOLA_RELEASE_TOOL can name a fixed build
# from a branch off the previous tag carrying the same policy.
[private]
release-tool-for tag:
    #!/usr/bin/env bash
    set -euo pipefail
    tag='{{ tag }}'
    root="$(git rev-parse --show-toplevel)"
    commit="$({{ just_executable() }} release-checkout "$tag")"
    previous="$(git show "$commit:artifact-manifest.json" | jq -rs '
      if length == 1 and (.[0] | has("previous_release")) then .[0].previous_release
      else error("the manifest records no previous_release") end
      | if . == null then ""
        elif (.version | type) != "string" then error("previous_release has no version")
        elif .version == "0.1.1" and .git_commit != "e46bd4e59988d5891222513bff465f05159a19b8" then
          error("v0.1.1 does not name the pinned predecessor commit")
        else "v" + .version end
    ')"
    source="${previous:-$tag}"
    if [ "$previous" = v0.1.1 ]; then
      source="$tag"
      # A stale override from the v0.1.1 recovery would select the old
      # verifier. Only the publisher's cache for this exact tag is valid.
      if [ -n "${EIDOLA_RELEASE_TOOL:-}" ] && [ "$EIDOLA_RELEASE_TOOL" != "$root/target/publish-tools/$commit/release-tool" ]; then
        echo "error: unset EIDOLA_RELEASE_TOOL to build the required tool from $tag" >&2
        exit 1
      fi
    fi
    if [ -n "${EIDOLA_RELEASE_TOOL:-}" ]; then
      echo "$EIDOLA_RELEASE_TOOL"
      exit 0
    fi
    dir="$root/target/release-tool/$source"
    if [ ! -e "$dir/.git" ]; then
      git worktree add --detach "$dir" "refs/tags/$source" >&2
    fi
    if [ "$(git -C "$dir" rev-parse HEAD)" != "$(git rev-parse --verify "refs/tags/$source^{commit}")" ] \
      || [ -n "$(git -C "$dir" status --porcelain)" ]; then
      echo "error: $dir is not a clean checkout of $source; remove it (git worktree remove --force $dir) and retry" >&2
      exit 1
    fi
    echo "building the release tool from $source" >&2
    (cd "$dir" && cargo build -q -p release-tool >&2)
    echo "$dir/target/debug/release-tool"

# Check a tag CI has already built and signed, with the release tool that
# will attest it: CI's signature on the manifest, the manifest committed at
# the tag against it byte for byte, and the release chain. Then the diff to
# review against the previous release. Rebuilds nothing (release-reproduce
# does). Run before `release-attest`.
release-verify tag:
    #!/usr/bin/env bash
    set -euo pipefail
    tool="$({{ just_executable() }} release-tool-for '{{ tag }}')"
    "$tool" verify '{{ tag }}' --release-checkout "$(git rev-parse --show-toplevel)"
    previous="$(git show '{{ tag }}:artifact-manifest.json' | jq -rs '
      if length == 1 and (.[0] | has("previous_release")) then .[0].previous_release
      else error("the manifest records no previous_release") end
      | if . == null then ""
        elif (.git_commit | type) != "string" then error("previous_release has no git_commit")
        else .git_commit end
    ')"
    if [ -n "$previous" ]; then
      git diff --stat "$previous" '{{ tag }}'
    fi

# Interactive, with the release tool that attests the tag (see
# release-tool-for): ask for the manifest SHA-256 the attestant's own build
# produced (release-reproduce), render each claim, prompt to type 'yes' to affirm, sign
# with cosign v3 (local PEM, PKCS#11 URI for a YubiKey/SmartCard, or any
# cosign-supported KMS URI) and the ML-DSA-87 key file, and upload the
# attestation and release-statement signatures; `release-publish` then
# offers the release to clients. Reads attestant
# identity from EIDOLA_ATTESTANT_COSIGN_KEY / _ML_DSA_KEY / _ID / _NAME /
# _JURISDICTION env vars (preferred — set once in your shell profile or
# .envrc). For local PEM keys, also set COSIGN_PASSWORD (empty string is OK
# for passphrase-less throwaway keys). For a YubiKey-PIV key, get a PIN-free
# URI from `just release-list-keys` and set it as EIDOLA_ATTESTANT_COSIGN_KEY;
# the PIN is prompted for automatically when COSIGN_PKCS11_PIN is unset (never
# put the PIN in the URI — cosign's own prompt fails against a YubiKey, so
# release-tool supplies it via the env var for the cosign child processes).
# The ML-DSA-87 key file's passphrase is prompted for before any claim.
# Trailing args are forwarded to `release-tool attest`, so per-invocation
# overrides also work, e.g.
#   just release-attest v0.1.1 --cosign-key /path/to/cosign.key \
#       --ml-dsa-key ~/eidola-attestant.ml-dsa-87.json \
#       --attestant-id mike-marcacci \
#       --attestant-name "Michael Marcacci" \
#       --jurisdiction "the State of California, United States"
#
# PKCS#11 note: cosign's PKCS#11 support is a build-time option, not a
# separate binary — the default Homebrew and GitHub-release `cosign`
# binaries are built without it and fail any PKCS#11 op with "This cosign
# was not built with pkcs11-tool support!". For a YubiKey-PIV key
# (`pkcs11:slot-id=…`), build cosign from source with the pivkey/pkcs11key
# tags (cgo, so a C toolchain is required):
#   CGO_ENABLED=1 go install -tags=pivkey,pkcs11key \
#       github.com/sigstore/cosign/v3/cmd/cosign@latest
# (this is the `go install` equivalent of cosign's `cosign-pivkey-pkcs11key`
# Makefile target) and ensure $(go env GOPATH)/bin precedes Homebrew on
# PATH. Alternatively use a KMS URI instead: KMS-backed keys (`awskms:`,
# `gcpkms:`, `azurekms:`, `hashivault:`) work with the stock cosign binary.
# Full provisioning runbook: docs/contributing/release-attestant-yubikey.md
release-attest tag *args:
    #!/usr/bin/env bash
    set -euo pipefail
    tool="$({{ just_executable() }} release-tool-for '{{ tag }}')"
    "$tool" attest '{{ tag }}' --release-checkout "$(git rev-parse --show-toplevel)" {{ args }}

# With the release tool that attests the tag (see release-tool-for): verify
# every attestation and release signature on the release as clients will,
# check the signed macOS app against the pinned signature, then upload
# release.json and mark the release latest. Needs `gh` able to edit the
# release (GH_TOKEN with contents:write). Runs in the manually dispatched
# publish workflow; `--rehearse --out <dir>` runs every check but the
# attestation threshold and uploads nothing:
#   just release-publish v0.1.1
#   just release-publish v0.1.1-rc.1 --rehearse --out target/publish-rehearsal
release-publish tag *args:
    #!/usr/bin/env bash
    set -euo pipefail
    tool="$({{ just_executable() }} release-tool-for '{{ tag }}')"
    "$tool" publish '{{ tag }}' {{ args }}
