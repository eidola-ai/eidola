#!/usr/bin/env bash
set -euo pipefail

usage() {
  cat <<'EOF'
Usage:
  scripts/artifact-manifest.sh build [--push] [--metadata-file PATH] [--builder NAME] [--ensure-builder] [--targets GROUP] [--set PATTERN=VALUE ...]
  scripts/artifact-manifest.sh print [--push] [(--metadata-file PATH [--targets "NAME ..."])...]
  scripts/artifact-manifest.sh verify [--push] [(--metadata-file PATH [--targets "NAME ..."])...] [--manifest PATH]
  scripts/artifact-manifest.sh build-macos [--output PATH] [--artifact-dir DIR]
  scripts/artifact-manifest.sh build-linux-gui [--output PATH] [--artifact-dir DIR]
  scripts/artifact-manifest.sh build-linux-deb [--output PATH] [--artifact-dir DIR]
  scripts/artifact-manifest.sh extract-cli [--arch amd64|arm64] [--push] [--metadata-file PATH] [--builder NAME] [--ensure-builder] [--output PATH] [--artifact-dir DIR]
  scripts/artifact-manifest.sh build-mobile [--builder NAME] [--ensure-builder] [--output PATH] [--artifact-dir DIR] [--unsigned-dir DIR]
  scripts/artifact-manifest.sh record-mobile --bundle-dir DIR --apk PATH [--output PATH] [--artifact-dir DIR]
  scripts/artifact-manifest.sh measure [--config PATH] [--verify-attestations] [--server-enclave-output PATH]
  scripts/artifact-manifest.sh check-complete [--manifest PATH]
  scripts/artifact-manifest.sh release-fields
  scripts/artifact-manifest.sh verify-full [--partial PATH ...] [--manifest PATH] [--config PATH] [--server-enclave PATH] [--output PATH] [--server-enclave-output PATH] [--verify-attestations]
  scripts/artifact-manifest.sh stamp-config [--metadata-file PATH] [--config PATH]
  scripts/artifact-manifest.sh check-engine-configs [--push] [--metadata-file PATH]
  scripts/artifact-manifest.sh update [--output PATH] [--metadata-file PATH] [--builder NAME] [--ensure-builder] [--docker-jobs N] [--complete] [--verify-attestations]

Options:
  --docker-jobs N              For `update`: maximum concurrent Docker client jobs
                               (default: 2), alongside one native Nix job. Each Linux
                               architecture is a separate job. Logs, partials and
                               per-job timings are kept in a printed temporary directory.
  --complete                   For `update`: refuse a host that cannot build every row
                               itself, instead of copying rows from the committed
                               manifest.
  --push                       Push images directly from BuildKit to the registry (uses ci
                               bake group with type=image,push=true). Requires REGISTRY and
                               TAGS env vars. Without this flag, images are built in BuildKit
                               without push for digest computation (type=image,push=false).
                               Requires a docker-container driver (--ensure-builder or
                               setup-buildx-action).
  --targets GROUP              For `build`: bake group to build (default: full manifest).
                               Recognized values: `all` (default), `server`, `cli`,
                               `cli-arm64` (the image the arm64 static CLI is taken
                               from; never pushed, so a dev target in either mode),
                               `server-engine` (the inference node's image, with the
                               `engine-kernels` image it is built from, which must be
                               the image its Containerfile pins), `engine-kernels`
                               (the GPU kernel image alone), `billing` (the
                               billing images: the account service's and the
                               worker's, and the combined image while the
                               emitted schema records it). Several selectors,
                               space-separated, build in one bake. Both push
                               and non-push modes accept the split selectors so CI can
                               build and push each phase independently.
                               For `print`/`verify`: space-separated list of target names
                               whose digests to read from the preceding --metadata-file
                               (e.g. "server postgres" or "cli"). Pairs are matched
                               positionally with --metadata-file occurrences.
  --metadata-file PATH         Path to a buildx bake metadata file. May be repeated for
                               `print`/`verify` to span multiple builds; each repetition
                               must be paired with a --targets value naming the targets to
                               read from that file.
  --server-enclave PATH        Path to server-enclave.json (default:
                               releases/trust/server-enclave.json). Valid for `verify-full`.
  --server-enclave-output PATH Write the computed enclave block (with `schema_version: 2`
                               envelope) to PATH. Valid for `measure` and `verify-full`.
  --arch ARCH                  For `extract-cli`: the static CLI to take, `amd64`
                               (default; out of the `cli` image) or `arm64` (out of
                               the `cli-arm64` image).
  --artifact-dir DIR           Copy the files a release publishes (the Nix installable's
                               `.tar.gz`, each `.deb`, each static Linux CLI, the mobile
                               bundle's container) into DIR, named after the manifest key
                               that records each one. Valid for `build-macos`,
                               `build-linux-gui`, `build-linux-deb`, `extract-cli`,
                               `build-mobile` and `record-mobile`.
  --unsigned-dir DIR           For `build-mobile`: also write the unsigned Android APK
                               (`eidola-mobile-android-apk.apk`, the file its row records)
                               and App Bundle (`eidola-mobile-android.aab`) into DIR: the
                               inputs of the release-time signing step, never published
                               as they are.
  --bundle-dir DIR, --apk PATH For `record-mobile`: an already built bundle and unsigned
                               APK to record (`build-mobile` builds both, then records
                               them the same way).

`extract-cli` reads the image's digest (`cli` for amd64, `cli-arm64` for
arm64) from the --metadata-file of the build that produced it, exports that
image again from the builder's cache, refuses unless the export is the image
the metadata names, takes the static binary out of its layer, and refuses
unless that is a static ELF executable for the architecture asked for. Its
partial records the binary from the schema that records it
(CLI_ARTIFACT_SET_SCHEMA); below that the binary is still extracted, so the
path is exercised, and the partial is empty.

`build-mobile` builds the release app bundle in the pinned StageX toolchain
(mobile/build-bundle-release.sh) against this tree's
releases/trust/server-enclave.json, the unsigned APK and App Bundle over it
(mobile/android/build.sh), and records both: the bundle's container and row
(mobile/tools/bundle_container.py) and the APK's sha256. Its partial carries
the two rows from the schema that records them (MOBILE_ARTIFACT_SET_SCHEMA);
below that everything is still built and written, and the partial is empty.
  --verify-attestations        Verify the provenance of the CVM release manifest and SEV-SNP
                               IGVM image via Sigstore (requires gh CLI). Fails the command
                               if attestation verification fails.

Every complete manifest (`update`, `verify-full`) carries, beside
`schema_version`, `artifacts` and `enclave`, the release fields computed from
this tree (`release_fields` in this script): `previous_release`,
`privacy_guarantees_sha256` and `update_policy_sha256`. `release-fields` prints
just those, as one JSON object; `verify-full` holds the committed manifest to
them. Computing `previous_release` needs the full history and tags. To
refresh the committed manifest's release fields without rebuilding anything:

  jq -S --argjson f "$(scripts/artifact-manifest.sh release-fields)" '. + $f' \
    artifact-manifest.json > artifact-manifest.json.new &&
    mv artifact-manifest.json.new artifact-manifest.json
EOF
}

if ! git rev-parse --show-toplevel >/dev/null 2>&1; then
  echo "error: not in a git repository" >&2
  exit 1
fi

REPO_ROOT="$(git rev-parse --show-toplevel)"
BUILDKIT_IMAGE="moby/buildkit:v0.28.0@sha256:37539dd4d60fc70968d164d3850d903a2c56f6402214a1953fbf9fcb81ada731"

# Pinned Nix runner image for cross-host Linux builds (see
# build_linux_gui_via_docker). This is a deliberately *different* mechanism
# from the StageX buildx builder: a plain `docker run` against nixos/nix, not
# the `eidola` BuildKit builder. Pinned by the multi-arch index digest so
# `--platform` selects the matching variant on any host.
NIX_IMAGE="nixos/nix:2.31.2@sha256:29fc5fe207f159ceb0143c25c19c774062fee02ce5eda118f3067547b3054894"

# `artifact-manifest.json` schema. Distinct from `server-enclave.json`
# (`schema_version: 1`). Bump when the artifact-entry shape changes (schema
# 2 added `archiveSha256` on Nix rows). See docs/verification.md.
#
# This assignment is the *emit* side of the manifest schema rotation, and
# the only site that turns a new shape on: everything schema-dependent
# below reads it. Clients accept a new version one release before this
# moves — `releases/README.md` → "Rotating document schema versions".
MANIFEST_SCHEMA_VERSION=7

# The schema at which the Linux artifact rows take their current shape (the
# same boundary `ARTIFACT_SET_SCHEMA` names on the client side). Below it,
# the Nix installable is recorded as `eidola-gui-linux-<arch>` and the
# Debian packages are not recorded at all; from it, the Nix installable
# narrows to `eidola-gui-linux-nix-<arch>` — there are two Linux
# installables now, and the old key implied there was one — and each
# `.deb` gets a `eidola-gui-linux-deb-<arch>` row. The flake attribute
# already carries the narrowed name; the manifest key does not follow it
# until this schema is emitted, because the key is what a shipped client
# compares against.
ARTIFACT_SET_SCHEMA=3

# The schema at which the inference node's image (`eidola-server-engine`,
# built by the `server-engine` bake target) is recorded. Below it the image
# is still built — CI builds it on every run, so the build is exercised long
# before the release that first records it — but no row is emitted for it:
# a row the declared schema does not have is a claims change to every
# installed client, exactly like a missing one.
ENGINE_IMAGE_SCHEMA=4

# The schema at which the command-line client's artifact set takes its
# current shape (the same boundary `CLI_ARTIFACT_SET_SCHEMA` names on the
# client side). Below it the standalone macOS CLI archive is recorded as
# `eidola-cli-macos-universal`; from it that row is gone — every GUI payload
# carries the CLI built beside it — and the static binary the `cli` image
# carries is recorded as a file of its own, `eidola-cli-linux-static-amd64`,
# extracted from that image (`extract-cli`), beside its arm64 counterpart
# `eidola-cli-linux-static-arm64`, extracted from the `cli-arm64` image that
# exists only to carry it. The `eidola-cli` image row is recorded by every
# schema, and stays one linux/amd64 image.
CLI_ARTIFACT_SET_SCHEMA=5

# The schema at which the billing image (`eidola-billing`, built by the
# `billing` bake target) is recorded: the same schema as the CLI's artifact
# set, for a different reason, so it has a name of its own. Below it the
# image is still built on every CI run and pushed on push events, like the
# inference node's, but no row is emitted for it. The image runs outside the attested boundary
# and nothing in this repository deploys or pins it; the row ties the digest
# an operator deploys to a reproducible build of the release's source.
BILLING_IMAGE_SCHEMA=5

# The schema at which the billing image splits in two, one image per binary
# (the same boundary `BILLING_SPLIT_SCHEMA` names on the client side): the
# account service's (`eidola-server-accounts`, the `server-accounts` bake
# target) and the billing worker's (`eidola-billing-worker`, the
# `billing-worker` target), and the combined `eidola-billing` row retires.
# Below it both images are still built on every CI run and pushed on push
# events, and recorded by no row; from it the combined image is no longer
# built.
BILLING_SPLIT_SCHEMA=7

# The schema at which the mobile app is recorded (the same boundary
# `MOBILE_ARTIFACT_SET_SCHEMA` names on the client side): the app bundle the
# shells boot, as a `bundle` row (`eidola-mobile-bundle`: its container's
# sha256, the bundle digest the shells show, and every file), and the
# Android shell's unsigned APK as a `file` row (`eidola-mobile-android-apk`).
# Below it both are still built on every CI run, so the build is exercised
# long before the release that first records them, and the partial is empty.
# The signed APK a user installs is not a row at any schema: its bytes depend
# on a key (releases/README.md → the attestation rotation).
MOBILE_ARTIFACT_SET_SCHEMA=6
MOBILE_BUNDLE_KEY="eidola-mobile-bundle"
MOBILE_APK_KEY="eidola-mobile-android-apk"

# The node's Containerfile pins the GPU kernel image it copies the kernels
# from; this is that line. The bake targets build the input from this tree
# instead (`engine-kernels`), so a build of the node also checks that build
# against the pin (`check_kernels_pin`).
ENGINE_CONTAINERFILE="$REPO_ROOT/oci/eidola-server-engine/Containerfile"
KERNELS_PIN_PATTERN='^FROM ghcr\.io/eidola-ai/eidola-engine-kernels@sha256:[0-9a-f]{64} AS kernels$'

# Every artifact key the emitted schema requires — the emitter's half of the
# contract `crates/eidola-app-core/src/updates.rs` states for clients. A
# manifest that omits one of these is not merely incomplete: an installed
# client reads the absence as `ClaimsChanged`, so composing one and writing
# it out is worse than refusing to.
#
# This exists because the composition can go short without anything failing.
# `just update-manifest` fills rows the current host cannot build by copying
# them from the committed manifest — which works only while the committed
# manifest already has them. The release that first emits a new schema is
# exactly the release where it does not.
required_artifact_keys() {
  local keys=(
    eidola-cli
    eidola-gui-macos-universal
    eidola-postgres
    eidola-server
  )
  if records_engine_image; then
    keys+=(eidola-server-engine)
  fi
  if records_billing_image; then
    keys+=(eidola-billing)
  fi
  if records_split_billing_images; then
    keys+=(eidola-billing-worker eidola-server-accounts)
  fi
  if records_static_cli; then
    keys+=("$(static_cli_key amd64)" "$(static_cli_key arm64)")
  else
    keys+=(eidola-cli-macos-universal)
  fi
  if records_mobile_app; then
    keys+=("$MOBILE_BUNDLE_KEY" "$MOBILE_APK_KEY")
  fi
  if records_current_linux_shape; then
    keys+=(
      eidola-gui-linux-deb-amd64
      eidola-gui-linux-deb-arm64
      eidola-gui-linux-nix-amd64
      eidola-gui-macos-universal-zip
    )
  else
    keys+=(eidola-gui-linux-amd64)
  fi
  printf '%s\n' "${keys[@]}" | sort
}

# Hold a composed manifest to that set — exactly, in both directions, since
# an unreviewed extra row is as much a claims change as a missing one.
# Returns 1 and explains rather than exiting, so callers that already
# accumulate a status can report everything they found.
assert_manifest_complete() {
  local manifest="$1" actual missing extra
  actual="$(printf '%s\n' "$manifest" | jq -r '.artifacts | keys[]' | sort)"
  missing="$(comm -23 <(required_artifact_keys) <(printf '%s\n' "$actual"))"
  extra="$(comm -13 <(required_artifact_keys) <(printf '%s\n' "$actual"))"

  if [[ -z "$missing" && -z "$extra" ]]; then
    return 0
  fi

  echo "::error::the composed manifest does not carry the artifact set schema ${MANIFEST_SCHEMA_VERSION} requires." >&2
  if [[ -n "$missing" ]]; then
    printf 'missing:\n%s\n' "$missing" >&2
  fi
  if [[ -n "$extra" ]]; then
    printf 'unexpected:\n%s\n' "$extra" >&2
  fi

  # The remedy is host-specific, and worth spelling out: no Linux host can
  # build the other architecture's `.deb`, so a schema whose Linux rows have
  # just changed cannot be regenerated from Linux at all until a manifest
  # carrying the new rows exists to copy from.
  if [[ "$(uname -s)" == "Linux" ]] && printf '%s\n' "$missing" | grep -q '^eidola-gui-linux-deb-'; then
    echo "This host builds only $(manifest_arch), and the committed manifest has no row to copy the other architecture from." >&2
    echo "Regenerate on a macOS host (its container path builds both Linux architectures), or take the manifest CI composes." >&2
  fi
  return 1
}

# CVM image artifacts for enclave measurement computation. The gateway runs on
# the platform provider's IGVM launch model: one SEV-SNP image per release,
# named by the release manifest the config's `cvm-version` pins inline
# (`cvm-version: X@sha256:HEX`). That pin is the only one: the manifest is
# downloaded from a mutable release tag and must hash to it, and the image
# must hash to the manifest's `igvm.snp`. Cache hits are re-hashed, not
# trusted.
CVM_CACHE_DIR="${XDG_CACHE_HOME:-$HOME/.cache}/eidola/cvm"

COMMAND="${1:-}"
if [[ "$COMMAND" = "-h" || "$COMMAND" = "--help" ]]; then
  usage
  exit 0
fi

if [[ -z "$COMMAND" ]]; then
  usage >&2
  exit 1
fi
shift

METADATA_FILE="/tmp/bake-metadata.json"
OUTPUT_FILE=""
MANIFEST_FILE="$REPO_ROOT/artifact-manifest.json"
SERVER_ENCLAVE_FILE="$REPO_ROOT/releases/trust/server-enclave.json"
ENGINE_ENCLAVES_FILE="$REPO_ROOT/releases/trust/engine-enclaves.json"
ENGINE_IMAGE_REF="ghcr.io/eidola-ai/eidola-server-engine@sha256:"
SERVER_ENCLAVE_OUTPUT=""
BUILDER_NAME="eidola"
ENSURE_BUILDER=0
BUILDER_SELECTED=0
DOCKER_JOBS=2
CLI_PATH=""
GUI_PATH=""
CONFIG_FILE="$REPO_ROOT/deploy/gateway/tinfoil-config.yml"
VERIFY_ATTESTATIONS=0
PUSH_MODE=0
ARTIFACT_DIR=""
UNSIGNED_DIR=""
MOBILE_BUNDLE_DIR=""
MOBILE_APK_PATH=""
TARGETS="all"
PARTIAL_FILES=()
BUILDX_SET_ARGS=()
STATIC_CLI_ARCH="amd64"

# Parallel arrays for `print`/`verify` multi-metadata mode. Each --metadata-file
# occurrence appends to PRINT_METADATA_FILES, each --targets to PRINT_TARGETS_LIST;
# the two are paired positionally. If TARGETS_LIST is shorter (i.e. fewer
# --targets than --metadata-files), the missing trailing entries default to
# "server cli postgres" for backward compatibility with single-file callers.
PRINT_METADATA_FILES=()
PRINT_TARGETS_LIST=()
REQUIRE_COMPLETE=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --metadata-file)
      METADATA_FILE="$2"
      PRINT_METADATA_FILES+=("$2")
      shift 2
      ;;
    --output)
      OUTPUT_FILE="$2"
      shift 2
      ;;
    --artifact-dir)
      ARTIFACT_DIR="$2"
      shift 2
      ;;
    --arch)
      STATIC_CLI_ARCH="$2"
      shift 2
      ;;
    --unsigned-dir)
      UNSIGNED_DIR="$2"
      shift 2
      ;;
    --bundle-dir)
      MOBILE_BUNDLE_DIR="$2"
      shift 2
      ;;
    --apk)
      MOBILE_APK_PATH="$2"
      shift 2
      ;;
    --manifest)
      MANIFEST_FILE="$2"
      shift 2
      ;;
    --complete)
      REQUIRE_COMPLETE=1
      shift
      ;;
    --docker-jobs)
      DOCKER_JOBS="$2"
      shift 2
      ;;
    --builder)
      BUILDER_SELECTED=1
      BUILDER_NAME="$2"
      shift 2
      ;;
    --ensure-builder)
      ENSURE_BUILDER=1
      shift
      ;;
    --partial)
      PARTIAL_FILES+=("$2")
      shift 2
      ;;
    --config)
      CONFIG_FILE="$2"
      shift 2
      ;;
    --push)
      PUSH_MODE=1
      shift
      ;;
    --set)
      BUILDX_SET_ARGS+=("$2")
      shift 2
      ;;
    --targets)
      TARGETS="$2"
      PRINT_TARGETS_LIST+=("$2")
      shift 2
      ;;
    --server-enclave)
      SERVER_ENCLAVE_FILE="$2"
      shift 2
      ;;
    --server-enclave-output)
      SERVER_ENCLAVE_OUTPUT="$2"
      shift 2
      ;;
    --verify-attestations)
      VERIFY_ATTESTATIONS=1
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "error: unknown argument: $1" >&2
      usage >&2
      exit 1
      ;;
  esac
done

# ── CVM artifact fetching ─────────────────────────────────────────────────────

compute_sha256() {
  local file="$1"
  if command -v sha256sum >/dev/null 2>&1; then
    sha256sum "$file" | cut -d' ' -f1
  else
    shasum -a 256 "$file" | cut -d' ' -f1
  fi
}

# Read the cvm-version field from deploy/gateway/tinfoil-config.yml into CVM_VERSION and its
# inline release-manifest pin into CVM_MANIFEST_PIN. The pin is required:
# it is what names the image the config launches. measure-enclave applies the
# same grammar (`eidola_common::engine_deployment::parse_cvm_version`) to the
# same bytes; this read only locates the downloads.
parse_cvm_version() {
  local raw digest
  raw="$(grep -E '^cvm-version:' "$CONFIG_FILE" | sed 's/^cvm-version:[[:space:]]*//')"
  CVM_VERSION="${raw%%@*}"
  digest="${raw#*@}"
  if [[ "$raw" != *@* || ! "$digest" =~ ^sha256:[0-9a-f]{64}$ ]]; then
    echo "error: cvm-version in $CONFIG_FILE must pin its release manifest inline: $raw" >&2
    echo "  expected: VERSION@sha256:<64 lowercase hex chars>" >&2
    exit 1
  fi
  if [[ ! "$CVM_VERSION" =~ ^[0-9][0-9A-Za-z.-]*$ ]]; then
    echo "error: cvm-version in $CONFIG_FILE is not a plain release version: $CVM_VERSION" >&2
    echo "  the gateway runs on a release's CPU image (no +build tag)" >&2
    exit 1
  fi
  CVM_MANIFEST_PIN="${digest#sha256:}"
}

# Download a URL to a local cache path, verifying it against an expected
# SHA-256. A cache hit is re-hashed rather than trusted; on mismatch the
# stale file is discarded and re-downloaded. A fresh download that still
# mismatches fails hard (mutable-tag substitution or a compromised mirror).
# Download URL to DEST and hold it to the SHA-256 EXPECTED. HOST_FETCH, when
# set, is the build-input mirror proxy's `/http/` (CI sets it;
# docs/contributing/build-input-mirror.md), asked for the URL pinned to
# EXPECTED: it serves and publishes only content that matches.
verified_download() {
  local url="$1" dest="$2" expected="$3" actual
  if [[ -f "$dest" ]]; then
    actual="$(compute_sha256 "$dest")"
    if [[ "$actual" == "$expected" ]]; then
      return 0
    fi
    echo "warning: cached $(basename "$dest") does not match its pinned hash; re-downloading" >&2
    echo "  expected: $expected" >&2
    echo "  actual:   $actual" >&2
    rm -f "$dest"
  fi
  mkdir -p "$(dirname "$dest")"
  echo "Downloading $(basename "$dest")..." >&2
  curl -fsSL --retry 3 -o "$dest" "${HOST_FETCH:+${HOST_FETCH}sha256:${expected}/}$url"
  actual="$(compute_sha256 "$dest")"
  if [[ "$actual" != "$expected" ]]; then
    echo "error: $(basename "$dest") hash mismatch after fresh download" >&2
    echo "  url:      $url" >&2
    echo "  expected: $expected" >&2
    echo "  actual:   $actual" >&2
    rm -f "$dest"
    exit 1
  fi
}

# Fetch the CVM release manifest and the release's SEV-SNP IGVM image, each
# verified against its pin: the manifest against the config's inline pin, the
# image against the manifest's `igvm.snp`. measure-enclave checks both again
# over the same bytes.
fetch_cvm_artifacts() {
  local cache_dir manifest_url manifest_file igvm_url igvm_file igvm_hash file

  parse_cvm_version
  cache_dir="${CVM_CACHE_DIR}/${CVM_VERSION}"

  manifest_url="https://github.com/tinfoilsh/cvmimage/releases/download/v${CVM_VERSION}/tinfoil-inference-v${CVM_VERSION}-manifest.json"
  manifest_file="${cache_dir}/tinfoil-inference-v${CVM_VERSION}-manifest.json"
  verified_download "$manifest_url" "$manifest_file" "$CVM_MANIFEST_PIN"

  if [[ "$(jq -er '.igvm.format_version' "$manifest_file")" != "1" ]]; then
    echo "error: CVM release manifest for ${CVM_VERSION} is not an IGVM release (igvm.format_version 1)" >&2
    exit 1
  fi
  igvm_hash="$(jq -er '.igvm.snp' "$manifest_file")"
  if [[ ! "$igvm_hash" =~ ^[0-9a-f]{64}$ ]]; then
    echo "error: CVM release manifest records no SEV-SNP image hash (igvm.snp)" >&2
    exit 1
  fi
  igvm_url="https://images.tinfoil.sh/cvm/tinfoil-snp-v${CVM_VERSION}.igvm"
  igvm_file="${cache_dir}/tinfoil-snp-v${CVM_VERSION}.igvm"
  verified_download "$igvm_url" "$igvm_file" "$igvm_hash"

  # When --verify-attestations is set, verify the provenance of both files
  # via Sigstore: built by the provider's release workflow, at this release's
  # tag, on GitHub-hosted runners. The hashes are already pinned above; this
  # additionally checks who built the pinned bytes. Fails hard.
  if [[ "$VERIFY_ATTESTATIONS" -eq 1 ]]; then
    for file in "$manifest_file" "$igvm_file"; do
      echo "Verifying the provenance of $(basename "$file")..." >&2
      if ! gh attestation verify "$file" -R tinfoilsh/cvmimage \
        --signer-workflow tinfoilsh/cvmimage/.github/workflows/release.yml \
        --source-ref "refs/tags/v${CVM_VERSION}" \
        --deny-self-hosted-runners >&2; then
        echo "error: provenance of $(basename "$file") could not be verified" >&2
        echo "  The hash checks passed, but no Sigstore attestation from the provider's" >&2
        echo "  release workflow at v${CVM_VERSION} covers these bytes." >&2
        exit 1
      fi
    done
    echo "CVM release provenance verified." >&2
  fi

  CVM_MANIFEST="$manifest_file"
  CVM_SNP_IGVM="$igvm_file"
}

# ── Enclave measurement ──────────────────────────────────────────────────────

# Update the gateway image digest in deploy/gateway/tinfoil-config.yml from build metadata.
# (Only the gateway runs inside the enclave; the database is hosted
# externally, so eidola-postgres's digest doesn't feed the measurement.)
# The gateway is built by the `server` bake target — see
# print_oci_partial_for_targets for why that name stays.
# The engine deployments' configs, `deploy/engine/<name>/<variant>/`, sorted.
engine_configs() {
  [[ -d "$REPO_ROOT/deploy/engine" ]] || return 0
  find "$REPO_ROOT/deploy/engine" -mindepth 3 -maxdepth 3 -name tinfoil-config.yml | LC_ALL=C sort
}

# Point every engine deployment at the node image this tree builds. A pin is
# the platform image's launch measurement bound to its config's hash, so the
# pins are re-measured after this (`measure_engine_enclaves`), and only then
# can the gateway that compiles them in be built.
stamp_engine_configs() {
  local digest config
  digest="$(metadata_digest "$METADATA_FILE" "$(target_key server-engine)")"
  while IFS= read -r config; do
    if [[ "$(grep -c "${ENGINE_IMAGE_REF}" "$config")" -ne 1 ]]; then
      echo "error: $config must name ${ENGINE_IMAGE_REF}<digest> on exactly one line" >&2
      exit 1
    fi
    sed -i.bak -e "s|${ENGINE_IMAGE_REF}[a-f0-9]*|${ENGINE_IMAGE_REF%sha256:}${digest}|" "$config"
    rm -f "${config}.bak"
  done < <(engine_configs)
}

# Fail unless every engine deployment names the node image this tree builds:
# a pin on any other image is a value no source here reproduces.
check_engine_configs() {
  local digest config named status=0
  digest="$(metadata_digest "$METADATA_FILE" "$(target_key server-engine)")"
  while IFS= read -r config; do
    named="$(grep -oE "${ENGINE_IMAGE_REF}[a-f0-9]{64}" "$config" || true)"
    if [[ "$named" != "${ENGINE_IMAGE_REF%sha256:}${digest}" ]]; then
      echo "error: ${config#"$REPO_ROOT"/} names ${named:-no engine image}, but this tree builds ${ENGINE_IMAGE_REF%sha256:}${digest}" >&2
      status=1
    fi
  done < <(engine_configs)
  if [[ "$status" -ne 0 ]]; then
    echo "  (\`just update-manifest\` stamps every deployment with the image this tree builds)" >&2
    exit 1
  fi
  echo "Every engine deployment names ${digest}." >&2
}

# Fetch the platform images the engine deployments launch on, each held to
# the hash its vendored release manifest records (which the deployment's
# `cvm-version` pins by hash), into one directory for the measurer.
fetch_engine_release_images() {
  local listing tag manifest image sha256 file f
  ENGINE_RELEASE_DIR="${CVM_CACHE_DIR}/engine-images"
  listing="$(cargo run -q -p measure-enclave --bin measure-engine-enclaves -- --workspace "$REPO_ROOT" --images)"
  while read -r tag manifest image sha256; do
    [[ -n "$tag" ]] || continue
    file="${ENGINE_RELEASE_DIR}/${image}"
    verified_download "https://images.tinfoil.sh/cvm/${image//+/%2B}" "$file" "$sha256"
    # As for the gateway's image: with --verify-attestations, also hold both
    # files to the provider's release workflow at that release's tag.
    if [[ "$VERIFY_ATTESTATIONS" -eq 1 ]]; then
      for f in "$REPO_ROOT/$manifest" "$file"; do
        echo "Verifying the provenance of $(basename "$f")..." >&2
        if ! gh attestation verify "$f" -R tinfoilsh/cvmimage \
          --signer-workflow tinfoilsh/cvmimage/.github/workflows/release.yml \
          --source-ref "refs/tags/${tag}" \
          --deny-self-hosted-runners >&2; then
          echo "error: provenance of $(basename "$f") could not be verified" >&2
          exit 1
        fi
      done
    fi
  done <<<"$listing"
}

measure_engine_enclaves() {
  fetch_engine_release_images
  cargo run -q -p measure-enclave --bin measure-engine-enclaves -- \
    --workspace "$REPO_ROOT" \
    --release-dir "$ENGINE_RELEASE_DIR" \
    --output "$ENGINE_ENCLAVES_FILE"
}

stamp_config_digests() {
  local server_digest

  server_digest="$(metadata_digest "$METADATA_FILE" "$(target_key server)")"

  if ! grep -q 'ghcr.io/eidola-ai/eidola-server-gateway@sha256:' "$CONFIG_FILE"; then
    echo "error: $CONFIG_FILE has no ghcr.io/eidola-ai/eidola-server-gateway@sha256: image to stamp" >&2
    exit 1
  fi
  sed -i.bak \
    -e "s|ghcr.io/eidola-ai/eidola-server-gateway@sha256:[a-f0-9]*|ghcr.io/eidola-ai/eidola-server-gateway@${server_digest}|" \
    "$CONFIG_FILE"
  rm -f "${CONFIG_FILE}.bak"
}

# Compute the gateway's SEV-SNP launch identity with the measure-enclave
# binary: `{cvm_version, igvm_sha256, sev_snp: {measurement, host_data,
# guest_policy}}`.
compute_measurements() {
  fetch_cvm_artifacts

  cargo run -q -p measure-enclave --bin measure-enclave -- \
    --config "$CONFIG_FILE" \
    --release-manifest "$CVM_MANIFEST" \
    --igvm "$CVM_SNP_IGVM"
}

# Wrap the enclave block (as emitted by measure-enclave) in the
# `schema_version` envelope `releases/trust/server-enclave.json` carries.
# Writes to PATH if given, else stdout. The schema_version is the same
# integer-versioned scheme used by the rest of the trust-root JSON files.
write_server_enclave_envelope() {
  local enclave="$1" out_path="$2"
  local enveloped

  enveloped="$(printf '%s\n' "$enclave" | jq -S '{schema_version: 2} + .')"

  if [[ -n "$out_path" ]]; then
    mkdir -p "$(dirname "$out_path")"
    printf '%s\n' "$enveloped" > "$out_path"
  else
    printf '%s\n' "$enveloped"
  fi
}

# ── Builder management ────────────────────────────────────────────────────────

ensure_builder() {
  local inspect_output needs_recreate

  needs_recreate=0
  if ! inspect_output="$(docker buildx inspect "$BUILDER_NAME" 2>/dev/null)"; then
    needs_recreate=1
  elif ! grep -Fq "image=\"${BUILDKIT_IMAGE}\"" <<<"$inspect_output"; then
    needs_recreate=1
  elif ! grep -Fq "linux/amd64*" <<<"$inspect_output"; then
    needs_recreate=1
  fi

  if [[ "$needs_recreate" -eq 1 ]]; then
    if docker buildx inspect "$BUILDER_NAME" >/dev/null 2>&1; then
      docker buildx rm "$BUILDER_NAME" >/dev/null
    fi

    echo "Creating docker-container builder '$BUILDER_NAME'..."
    docker buildx create \
      --name "$BUILDER_NAME" \
      --driver docker-container \
      --platform linux/amd64 \
      --driver-opt "image=${BUILDKIT_IMAGE}" \
      >/dev/null
  fi

  docker buildx inspect "$BUILDER_NAME" --bootstrap >/dev/null
}

# Return the bake metadata key for a target name.
# In push mode, the ci bake group prefixes targets with "ci-".
target_key() {
  local name="$1"
  if [[ "$PUSH_MODE" -eq 1 ]]; then
    echo "ci-${name}"
  else
    echo "$name"
  fi
}

build_metadata() {
  local -a builder_args buildx_set_args bake_targets
  builder_args=()
  buildx_set_args=()

  if [[ "$ENSURE_BUILDER" -eq 1 ]]; then
    ensure_builder
  fi
  if [[ "$ENSURE_BUILDER" -eq 1 || "$BUILDER_SELECTED" -eq 1 ]]; then
    builder_args=(--builder "$BUILDER_NAME")
  fi

  for buildx_set_arg in ${BUILDX_SET_ARGS[@]+"${BUILDX_SET_ARGS[@]}"}; do
    buildx_set_args+=(--set "$buildx_set_arg")
  done

  # Pick the exact bake targets for this phase: `$TARGETS` is one selector
  # or several, space-separated, and every target they name builds in one
  # bake, so BuildKit runs independent images side by side. Push mode uses the
  # registry-push variants (`ci-*`) defined in docker-bake.hcl; non-push mode
  # uses the dev variants. Both modes accept the same selectors, so CI's
  # per-job builds and the local `update_manifest` phases name images alike.
  bake_targets=()
  local selector
  local -a selectors billing
  read -r -a selectors <<<"$TARGETS"
  for selector in ${selectors[@]+"${selectors[@]}"}; do
    if [[ "$PUSH_MODE" -eq 1 ]]; then
      case "$selector" in
        all)
          bake_targets+=(ci-server ci-cli ci-postgres ci-engine-kernels ci-server-engine)
          read -r -a billing <<<"$(billing_targets ci-)"
          bake_targets+=("${billing[@]}")
          ;;
        server) bake_targets+=(ci-server ci-postgres) ;;
        cli)    bake_targets+=(ci-cli) ;;
        billing)
          read -r -a billing <<<"$(billing_targets ci-)"
          bake_targets+=("${billing[@]}")
          ;;
        # Never pushed: the dev target, built as the non-push mode builds it.
        cli-arm64)
          bake_targets+=(cli-arm64)
          buildx_set_args+=(--set "cli-arm64.output=type=image,push=false,${REPRODUCIBLE_IMAGE_OPTS}")
          ;;
        server-engine) bake_targets+=(ci-engine-kernels ci-server-engine) ;;
        engine-kernels) bake_targets+=(ci-engine-kernels) ;;
        *)
          echo "error: unknown --targets value: $selector (expected: all, server, cli, cli-arm64, billing, server-engine, engine-kernels)" >&2
          exit 1
          ;;
      esac
    else
      case "$selector" in
        all)
          bake_targets+=(server cli postgres engine-kernels server-engine)
          read -r -a billing <<<"$(billing_targets "")"
          bake_targets+=("${billing[@]}")
          ;;
        server) bake_targets+=(server postgres) ;;
        cli)    bake_targets+=(cli) ;;
        billing)
          read -r -a billing <<<"$(billing_targets "")"
          bake_targets+=("${billing[@]}")
          ;;
        cli-arm64) bake_targets+=(cli-arm64) ;;
        server-engine) bake_targets+=(engine-kernels server-engine) ;;
        engine-kernels) bake_targets+=(engine-kernels) ;;
        *)
          echo "error: unknown --targets value: $selector (expected: all, server, cli, cli-arm64, billing, server-engine, engine-kernels)" >&2
          exit 1
          ;;
      esac
    fi
  done
  if [[ "${#bake_targets[@]}" -eq 0 ]]; then
    echo "error: --targets named no selector" >&2
    exit 1
  fi
  if [[ "$PUSH_MODE" -ne 1 ]]; then
    # Build OCI images locally for digest computation. No push, no daemon load.
    # Requires a docker-container driver (--ensure-builder or setup-buildx-action).
    buildx_set_args+=(--set '*.output=type=image,push=false,rewrite-timestamp=true,force-compression=true,compression=gzip,oci-mediatypes=true')
  fi

  docker buildx bake "${bake_targets[@]}" \
    ${builder_args[@]+"${builder_args[@]}"} \
    ${buildx_set_args[@]+"${buildx_set_args[@]}"} \
    --metadata-file "$METADATA_FILE"

  for selector in ${selectors[@]+"${selectors[@]}"}; do
    case "$selector" in
      all | server-engine)
        check_kernels_pin
        break
        ;;
    esac
  done
}

# The digest the node's Containerfile pins its kernel image at.
kernels_pin() {
  local pin
  pin="$(grep -E "$KERNELS_PIN_PATTERN" "$ENGINE_CONTAINERFILE" | grep -oE 'sha256:[0-9a-f]{64}' || true)"
  if [[ "$(printf '%s\n' "$pin" | grep -c .)" -ne 1 ]]; then
    echo "error: $ENGINE_CONTAINERFILE must pin its kernel image on exactly one line matching: $KERNELS_PIN_PATTERN" >&2
    exit 1
  fi
  printf '%s\n' "$pin"
}

# The node's image was built from the `engine-kernels` target, not from the
# image its Containerfile pins: they must be the same image. A kernel change
# therefore moves the pin in the same commit, and the first build of a new pin
# (before it is published) is the build that publishes it.
check_kernels_pin() {
  local pin built
  pin="$(kernels_pin)"
  built="$(metadata_digest "$METADATA_FILE" "$(target_key engine-kernels)")"
  if [[ "$built" != "$pin" ]]; then
    echo "error: the kernel image this tree builds is $built, but $ENGINE_CONTAINERFILE pins $pin" >&2
    exit 1
  fi
  echo "kernel image matches the pin: $pin" >&2
}

# Extract a single image digest from a bake metadata file by target name.
# Returns the bare `sha256:...` string. Caller supplies the (push-aware)
# target key.
metadata_digest() {
  local metadata_file="$1" tgt="$2"
  jq -er '."'"$tgt"'"."containerimage.digest" | select(type == "string" and startswith("sha256:"))' "$metadata_file"
}

# Build a partial artifact-manifest from a list of target names.
# Each target is read from $METADATA_FILE using its push-aware key.
#
# The manifest key is `eidola-<bake target>`, so a bake target's name is a
# manifest key in disguise: renaming one is a manifest artifact-set rotation
# (`releases/README.md`), not a build tweak. That is why the gateway image is
# built by the `server` target and recorded as `eidola-server` although the
# image it pushes is `eidola-server-gateway` — the OCI digest the row records
# does not depend on the repository name, and installed clients expect the
# key they were built against.
print_oci_partial_for_targets() {
  local -a targets=("$@")
  local target digest jq_filter

  jq_filter="{ schema_version: ${MANIFEST_SCHEMA_VERSION}, artifacts: {} }"
  for target in "${targets[@]}"; do
    records_oci_target "$target" || continue
    digest="$(metadata_digest "$METADATA_FILE" "$(target_key "$target")")"
    jq_filter+=" | .artifacts[\"eidola-${target}\"] = { type: \"oci\", platform: \"linux/amd64\", digest: \"${digest}\" }"
  done

  jq -n "$jq_filter"
}

print_oci_manifest() {
  # Default behavior (no explicit pairs): emit server+cli+postgres digests
  # from the single legacy METADATA_FILE. Preserves backward compat with the
  # one-shot oci bake.
  if [[ "${#PRINT_METADATA_FILES[@]}" -eq 0 && "${#PRINT_TARGETS_LIST[@]}" -eq 0 ]]; then
    print_oci_partial_for_targets server cli postgres
    return
  fi

  # Single --metadata-file with no --targets: same legacy default but allow
  # the caller to point at a non-default metadata file.
  if [[ "${#PRINT_METADATA_FILES[@]}" -eq 1 && "${#PRINT_TARGETS_LIST[@]}" -eq 0 ]]; then
    print_oci_partial_for_targets server cli postgres
    return
  fi

  if [[ "${#PRINT_METADATA_FILES[@]}" != "${#PRINT_TARGETS_LIST[@]}" ]]; then
    echo "error: --metadata-file and --targets must be paired (got ${#PRINT_METADATA_FILES[@]} metadata files, ${#PRINT_TARGETS_LIST[@]} targets values)" >&2
    exit 1
  fi

  # Multi-mode: each (metadata-file, targets) pair produces a partial; merge
  # them all into a single artifact partial.
  local i partials_json saved_metadata_file partial
  saved_metadata_file="$METADATA_FILE"
  partials_json="[]"

  for ((i = 0; i < ${#PRINT_METADATA_FILES[@]}; i++)); do
    local -a tgts=()
    read -ra tgts <<<"${PRINT_TARGETS_LIST[i]}"
    METADATA_FILE="${PRINT_METADATA_FILES[i]}"
    partial="$(print_oci_partial_for_targets "${tgts[@]}")"
    partials_json="$(jq -n --argjson acc "$partials_json" --argjson p "$partial" '$acc + [$p]')"
  done

  METADATA_FILE="$saved_metadata_file"
  printf '%s\n' "$partials_json" | jq --argjson schema "$MANIFEST_SCHEMA_VERSION" '{
    schema_version: $schema,
    artifacts: (reduce .[] as $p ({}; . + ($p.artifacts // {})))
  }'
}

# The output options every recorded image is built with (docker-bake.hcl's
# `_ci` target, and the `--set` non-push builds add). An export with these
# options is the same image as the build's, digest for digest.
REPRODUCIBLE_IMAGE_OPTS="rewrite-timestamp=true,force-compression=true,compression=gzip,oci-mediatypes=true"

# Take the static Linux CLI for STATIC_CLI_ARCH out of the image the
# preceding build produced, and prove it came from there.
#
# amd64 is the `cli` image, whose digest the manifest's `eidola-cli` row
# records; arm64 is the `cli-arm64` image, cross-compiled by the same StageX
# toolchain and never published, which exists only to carry its binary. The
# digest in --metadata-file is that build's. The same target is exported
# again, from the builder's cache, as an OCI layout with the same output
# options, and nothing is taken from that export unless its manifest *is*
# that digest: every blob on the path from the manifest to the binary is
# hashed against the name it is addressed by, so the bytes written are the
# file the built image carries, not a second build that happened to agree.
# The image is `FROM scratch` with the binary as `/eidola`, and exactly one
# regular file by that name may appear across its layers. That file must be
# a 64-bit little-endian ELF executable for the architecture asked for, with
# no program interpreter and no shared library it needs: a binary that ran
# only on the builder, or only beside a libc, is not the one the row names.
#
# Sets STATIC_CLI_SHA256 and, with --artifact-dir, writes the binary there
# under its manifest key. Extraction does not depend on the emitted schema;
# only the row does (`print_static_cli_manifest`).
extract_static_cli() {
  local -a builder_args buildx_set_args
  local digest work buildx_set_arg extracted target key
  builder_args=()
  buildx_set_args=()

  target="$(static_cli_target "$STATIC_CLI_ARCH")"
  key="$(static_cli_key "$STATIC_CLI_ARCH")"

  if ! command -v python3 >/dev/null 2>&1; then
    echo "error: extracting the static CLI requires python3" >&2
    exit 1
  fi
  if [[ "$ENSURE_BUILDER" -eq 1 ]]; then
    ensure_builder
  fi
  if [[ "$ENSURE_BUILDER" -eq 1 || "$BUILDER_SELECTED" -eq 1 ]]; then
    builder_args=(--builder "$BUILDER_NAME")
  fi
  for buildx_set_arg in ${BUILDX_SET_ARGS[@]+"${BUILDX_SET_ARGS[@]}"}; do
    buildx_set_args+=(--set "$buildx_set_arg")
  done

  # The `cli` image is pushed as `ci-cli` in push mode; `cli-arm64` is never
  # pushed and keeps its own name in either mode.
  if [[ "$target" == "cli" ]]; then
    digest="$(metadata_digest "$METADATA_FILE" "$(target_key cli)")"
  else
    digest="$(metadata_digest "$METADATA_FILE" "$target")"
  fi
  work="$(mktemp -d "${TMPDIR:-/tmp}/eidola-cli-extract.XXXXXX")"

  # The dev target in either mode: for `cli` it is the `ci-cli` target's
  # build with a different destination, and the digest check below is what
  # makes that a fact rather than an assumption. Bake refuses to write
  # outside its working directory unless the destination is granted, and the
  # grant is exactly that one fresh directory.
  if ! docker buildx bake "$target" \
    --allow "fs.write=${work}" \
    ${builder_args[@]+"${builder_args[@]}"} \
    ${buildx_set_args[@]+"${buildx_set_args[@]}"} \
    --set "${target}.output=type=oci,dest=${work}/image.tar,${REPRODUCIBLE_IMAGE_OPTS}"; then
    rm -rf "$work"
    echo "error: exporting the ${target} image failed" >&2
    exit 1
  fi

  # The extractor announces that it finished, so a crash that printed
  # nothing cannot be mistaken for success.
  # shellcheck disable=SC2016 # the extractor is Python source, not shell
  if ! extracted="$(python3 -I -c '
import gzip
import hashlib
import io
import json
import struct
import sys
import tarfile

layout_path, want, out_path, arch = sys.argv[1:5]

MANIFEST_TYPE = "application/vnd.oci.image.manifest.v1+json"
LAYER_TYPE = "application/vnd.oci.image.layer.v1.tar+gzip"
BINARY = "eidola"
# ELF e_machine for each architecture a static CLI is built for.
MACHINES = {"amd64": 62, "arm64": 183}
PT_DYNAMIC, PT_INTERP, DT_NULL, DT_NEEDED = 2, 3, 0, 1


def die(message):
    print("error: {}".format(message), file=sys.stderr)
    sys.exit(1)


with tarfile.open(layout_path, "r:") as layout:
    def blob(digest):
        if not digest.startswith("sha256:"):
            die("unsupported digest {!r}".format(digest))
        member = layout.extractfile("blobs/sha256/" + digest[len("sha256:"):])
        if member is None:
            die("the export has no blob {}".format(digest))
        data = member.read()
        got = "sha256:" + hashlib.sha256(data).hexdigest()
        if got != digest:
            die("blob {} hashes to {}".format(digest, got))
        return data

    index = json.loads(layout.extractfile("index.json").read())
    manifests = index.get("manifests", [])
    if len(manifests) != 1:
        die("the export holds {} manifests; the cli image is one".format(len(manifests)))
    descriptor = manifests[0]
    if descriptor.get("mediaType") != MANIFEST_TYPE:
        die("the export is a {}, not an image manifest".format(descriptor.get("mediaType")))
    if descriptor.get("digest") != want:
        die(
            "the exported image is {}, but the build recorded {} — the binary "
            "would not be the one the manifest row covers".format(
                descriptor.get("digest"), want
            )
        )
    manifest = json.loads(blob(want))

    found = []
    for layer in manifest.get("layers", []):
        if layer.get("mediaType") != LAYER_TYPE:
            die("unsupported layer type {!r}".format(layer.get("mediaType")))
        with tarfile.open(fileobj=io.BytesIO(gzip.decompress(blob(layer["digest"]))), mode="r:") as fs:
            for entry in fs:
                name = entry.name
                while name.startswith("./"):
                    name = name[2:]
                name = name.lstrip("/")
                if name == BINARY or name == ".wh." + BINARY:
                    if not entry.isreg():
                        die("/{} in layer {} is not a regular file".format(BINARY, layer["digest"]))
                    found.append(fs.extractfile(entry).read())

if len(found) != 1:
    die("the image carries /{} {} times; expected exactly once".format(BINARY, len(found)))
elf = found[0]


def check_static(elf):
    if elf[:4] != b"\x7fELF":
        die("/{} is not an ELF file".format(BINARY))
    if elf[4] != 2 or elf[5] != 1:
        die("/{} is not a 64-bit little-endian ELF".format(BINARY))
    e_type, e_machine = struct.unpack_from("<HH", elf, 16)
    if e_machine != MACHINES[arch]:
        die("/{} is for ELF machine {}, not {} ({})".format(BINARY, e_machine, arch, MACHINES[arch]))
    if e_type not in (2, 3):
        die("/{} is not an executable (ELF type {})".format(BINARY, e_type))
    e_phoff, = struct.unpack_from("<Q", elf, 32)
    e_phentsize, e_phnum = struct.unpack_from("<HH", elf, 54)
    for i in range(e_phnum):
        p_type, _, p_offset, _, _, p_filesz = struct.unpack_from("<IIQQQQ", elf, e_phoff + i * e_phentsize)
        if p_type == PT_INTERP:
            die("/{} names a program interpreter; it is not static".format(BINARY))
        if p_type == PT_DYNAMIC:
            for at in range(p_offset, p_offset + p_filesz, 16):
                d_tag, _ = struct.unpack_from("<qQ", elf, at)
                if d_tag == DT_NULL:
                    break
                if d_tag == DT_NEEDED:
                    die("/{} needs a shared library; it is not static".format(BINARY))


if arch not in MACHINES:
    die("no static CLI is built for {!r}".format(arch))
check_static(elf)
with open(out_path, "wb") as handle:
    handle.write(elf)
print("@extracted")
' "${work}/image.tar" "$digest" "${work}/${key}" "$STATIC_CLI_ARCH")" || [[ "$extracted" != *"@extracted"* ]]; then
    rm -rf "$work"
    echo "error: the ${STATIC_CLI_ARCH} static CLI could not be taken from the ${target} image ${digest}" >&2
    exit 1
  fi

  chmod 0755 "${work}/${key}"
  STATIC_CLI_SHA256="$(file_sha256_hex "${work}/${key}")"
  copy_named_artifact "${work}/${key}" "$key"
  rm -rf "$work"
  echo "${STATIC_CLI_ARCH} static CLI taken from ${digest}: sha256:${STATIC_CLI_SHA256}" >&2
}

# The static CLI's partial for STATIC_CLI_ARCH: its `file` row from
# CLI_ARTIFACT_SET_SCHEMA, an empty artifacts object below it.
print_static_cli_manifest() {
  local rows='{}'
  if [[ -z "${STATIC_CLI_SHA256:-}" ]]; then
    echo "error: print_static_cli_manifest called before extract_static_cli" >&2
    return 1
  fi
  if records_static_cli; then
    rows="$(
      jq -n \
        --arg key "$(static_cli_key "$STATIC_CLI_ARCH")" \
        --arg platform "linux/${STATIC_CLI_ARCH}" \
        --arg sha "sha256:${STATIC_CLI_SHA256}" \
        '{ ($key): { type: "file", platform: $platform, sha256: $sha } }'
    )"
  fi
  jq -n \
    --argjson schema "$MANIFEST_SCHEMA_VERSION" \
    --argjson rows "$rows" \
    '{ schema_version: $schema, artifacts: $rows }'
}

# ── The mobile app ────────────────────────────────────────────────────────────

# Does the emitted schema record the mobile app bundle and the Android APK?
records_mobile_app() {
  ((MANIFEST_SCHEMA_VERSION >= MOBILE_ARTIFACT_SET_SCHEMA))
}

# Build the release app bundle and the unsigned Android APK and App Bundle
# over it, then record them (`record_mobile_artifacts`).
#
# The bundle comes out of the pinned StageX toolchain and compiles in this
# tree's releases/trust/server-enclave.json, so it is built after that file
# is final, as the client images are. The APK embeds exactly that bundle; it
# is built here with the pinned, hash-checked Android tools
# (mobile/android/tools.sh), which give the same bytes on Linux and macOS
# with any JDK from 17 up (mobile/AGENTS.md → Reproducibility).
build_mobile_artifacts() {
  local work tool
  local -a bundle_args=()
  for tool in docker java python3; do
    if ! command -v "$tool" >/dev/null 2>&1; then
      echo "error: building the mobile app requires $tool" >&2
      exit 1
    fi
  done
  if [[ "$ENSURE_BUILDER" -eq 1 ]]; then
    ensure_builder
  fi
  if [[ "$ENSURE_BUILDER" -eq 1 || "$BUILDER_SELECTED" -eq 1 ]]; then
    bundle_args=(--builder "$BUILDER_NAME")
  fi
  work="$(mktemp -d "${TMPDIR:-/tmp}/eidola-mobile.XXXXXX")"

  if ! "$REPO_ROOT/mobile/build-bundle-release.sh" --out "$work/bundle" \
    ${bundle_args[@]+"${bundle_args[@]}"} >&2; then
    rm -rf "$work"
    echo "error: the release app bundle did not build" >&2
    exit 1
  fi
  if ! "$REPO_ROOT/mobile/android/build.sh" --bundle "$work/bundle" --aab --out "$work/android" >&2; then
    rm -rf "$work"
    echo "error: the Android shell did not build over the release bundle" >&2
    exit 1
  fi

  MOBILE_BUNDLE_DIR="$work/bundle"
  MOBILE_APK_PATH="$work/android/eidola-shell-unsigned.apk"
  record_mobile_artifacts
  if [[ -n "$UNSIGNED_DIR" ]]; then
    mkdir -p "$UNSIGNED_DIR"
    cp "$MOBILE_APK_PATH" "$UNSIGNED_DIR/${MOBILE_APK_KEY}.apk"
    cp "$work/android/eidola-shell-unsigned.aab" "$UNSIGNED_DIR/eidola-mobile-android.aab"
  fi
  rm -rf "$work"
}

# Record a built bundle (MOBILE_BUNDLE_DIR) and unsigned APK (MOBILE_APK_PATH):
# the bundle's container, written by the one writer a test holds to the
# client's (mobile/tools/bundle_container.py), and its row, whose digest must
# be the one the shells will show for those files (mobile/tools/bundle_digest.py,
# which also refuses a file no shell would serve); and the APK's sha256.
# Sets MOBILE_BUNDLE_ROW and MOBILE_APK_SHA256 and, with --artifact-dir,
# writes the container there under its key. Recording does not depend on the
# emitted schema; only the partial does (`print_mobile_manifest`).
record_mobile_artifacts() {
  local work row shown
  if [[ -z "$MOBILE_BUNDLE_DIR" || ! -f "$MOBILE_BUNDLE_DIR/index.html" ]]; then
    echo "error: no bundle to record (--bundle-dir names a directory with an index.html)" >&2
    exit 1
  fi
  if [[ -z "$MOBILE_APK_PATH" || ! -f "$MOBILE_APK_PATH" ]]; then
    echo "error: no APK to record (--apk)" >&2
    exit 1
  fi
  work="$(mktemp -d "${TMPDIR:-/tmp}/eidola-mobile-record.XXXXXX")"
  if ! row="$(python3 -I "$REPO_ROOT/mobile/tools/bundle_container.py" \
    "$MOBILE_BUNDLE_DIR" "$work/${MOBILE_BUNDLE_KEY}.tar")"; then
    rm -rf "$work"
    echo "error: the bundle in $MOBILE_BUNDLE_DIR could not be packed" >&2
    exit 1
  fi
  if ! shown="$(python3 -I "$REPO_ROOT/mobile/tools/bundle_digest.py" "$MOBILE_BUNDLE_DIR")"; then
    rm -rf "$work"
    echo "error: $MOBILE_BUNDLE_DIR holds a file no shell would serve" >&2
    exit 1
  fi
  MOBILE_BUNDLE_ROW="$(printf '%s\n' "$row" | jq -c .)"
  if [[ "$(printf '%s\n' "$MOBILE_BUNDLE_ROW" | jq -r .digest)" != "sha256:${shown}" ]]; then
    rm -rf "$work"
    echo "error: the bundle row's digest is not the one the shells show for these files (sha256:${shown})" >&2
    exit 1
  fi
  if [[ "$(printf '%s\n' "$MOBILE_BUNDLE_ROW" | jq -r .sha256)" != "$(file_sha256 "$work/${MOBILE_BUNDLE_KEY}.tar")" ]]; then
    rm -rf "$work"
    echo "error: the bundle row does not record the container written beside it" >&2
    exit 1
  fi
  MOBILE_APK_SHA256="$(file_sha256_hex "$MOBILE_APK_PATH")"
  copy_named_artifact "$work/${MOBILE_BUNDLE_KEY}.tar" "${MOBILE_BUNDLE_KEY}.tar"
  rm -rf "$work"
  echo "mobile bundle: digest sha256:${shown}, container $(printf '%s\n' "$MOBILE_BUNDLE_ROW" | jq -r .sha256)" >&2
  echo "unsigned APK:  sha256:${MOBILE_APK_SHA256}" >&2
}

# The mobile partial: both rows from MOBILE_ARTIFACT_SET_SCHEMA, an empty
# artifacts object below it.
print_mobile_manifest() {
  local rows='{}'
  if [[ -z "${MOBILE_BUNDLE_ROW:-}" || -z "${MOBILE_APK_SHA256:-}" ]]; then
    echo "error: print_mobile_manifest called before record_mobile_artifacts" >&2
    return 1
  fi
  if records_mobile_app; then
    rows="$(
      jq -n \
        --arg bundle_key "$MOBILE_BUNDLE_KEY" \
        --argjson bundle "$MOBILE_BUNDLE_ROW" \
        --arg apk_key "$MOBILE_APK_KEY" \
        --arg apk "sha256:${MOBILE_APK_SHA256}" \
        '{
          ($bundle_key): $bundle,
          ($apk_key): { type: "file", platform: "android/universal", sha256: $apk }
        }'
    )"
  fi
  jq -n \
    --argjson schema "$MANIFEST_SCHEMA_VERSION" \
    --argjson rows "$rows" \
    '{ schema_version: $schema, artifacts: $rows }'
}

# Map `uname -m` to the GOARCH-style arch names used in manifest platform
# strings ("linux/amd64" etc., matching the OCI entries).
manifest_arch() {
  case "$(uname -m)" in
    x86_64) echo "amd64" ;;
    aarch64 | arm64) echo "arm64" ;;
    *)
      echo "error: unsupported architecture: $(uname -m)" >&2
      exit 1
      ;;
  esac
}

# Does the emitted schema record the current Linux artifact shape?
records_current_linux_shape() {
  ((MANIFEST_SCHEMA_VERSION >= ARTIFACT_SET_SCHEMA))
}

# Does the emitted schema record the inference node's image?
records_engine_image() {
  ((MANIFEST_SCHEMA_VERSION >= ENGINE_IMAGE_SCHEMA))
}

# Does the emitted schema record the combined billing image?
records_billing_image() {
  ((MANIFEST_SCHEMA_VERSION >= BILLING_IMAGE_SCHEMA && MANIFEST_SCHEMA_VERSION < BILLING_SPLIT_SCHEMA))
}

# Does the emitted schema record the account service's and the billing
# worker's images?
records_split_billing_images() {
  ((MANIFEST_SCHEMA_VERSION >= BILLING_SPLIT_SCHEMA))
}

# The bake targets the `billing` selector builds: both split images on every
# run, and the combined image only while the emitted schema records it.
billing_targets() {
  local prefix="$1"
  printf '%s ' "${prefix}server-accounts" "${prefix}billing-worker"
  if records_billing_image; then
    printf '%s ' "${prefix}billing"
  fi
}

# Does the emitted schema record the static Linux CLI as a file of its own —
# and, the other side of the same boundary, no standalone macOS CLI?
records_static_cli() {
  ((MANIFEST_SCHEMA_VERSION >= CLI_ARTIFACT_SET_SCHEMA))
}

# The manifest key, and so the published asset name, of the static Linux
# CLI for an architecture.
static_cli_key() {
  case "$1" in
    amd64 | arm64) echo "eidola-cli-linux-static-$1" ;;
    *)
      echo "error: no static CLI is built for architecture '$1' (expected amd64 or arm64)" >&2
      exit 1
      ;;
  esac
}

# The bake target whose image carries that architecture's static CLI: the
# `cli` image for amd64, and for arm64 the `cli-arm64` image, cross-compiled
# on the same x86-64 toolchain so that `cli` stays the one linux/amd64 image
# the `eidola-cli` row records.
static_cli_target() {
  case "$1" in
    amd64) echo "cli" ;;
    arm64) echo "cli-arm64" ;;
    *)
      echo "error: no static CLI is built for architecture '$1' (expected amd64 or arm64)" >&2
      exit 1
      ;;
  esac
}

# Does the emitted schema record this OCI bake target's image? Every target
# but the engine's and the billing images is recorded by every schema this
# script emits.
records_oci_target() {
  case "$1" in
    server-engine) records_engine_image ;;
    billing) records_billing_image ;;
    server-accounts | billing-worker) records_split_billing_images ;;
    *) return 0 ;;
  esac
}

# The manifest key for the Nix Linux installable, per emitted schema.
linux_nix_key() {
  if records_current_linux_shape; then
    echo "eidola-gui-linux-nix-$1"
  else
    echo "eidola-gui-linux-$1"
  fi
}

linux_deb_key() {
  echo "eidola-gui-linux-deb-$1"
}

# Published-asset names are derived from the manifest key they are covered
# by, so a downloaded file and the row a user checks it against cannot be
# mismatched by eye (docs/verification.md's hash table is that mapping).
copy_named_artifact() {
  local src="$1" name="$2"
  [[ -n "${ARTIFACT_DIR:-}" ]] || return 0
  mkdir -p "$ARTIFACT_DIR"
  # Removed rather than overwritten: store paths are read-only, so a copy
  # left by an earlier run — which is the normal case on a self-hosted
  # runner — would refuse the write.
  rm -f "$ARTIFACT_DIR/$name"
  cp "$src" "$ARTIFACT_DIR/$name"
  chmod u+w "$ARTIFACT_DIR/$name"
}

# Record the `.deb` built for one architecture: its sha256 for the manifest
# row, and (when --artifact-dir was given) the file itself for publication.
record_linux_deb() {
  local arch="$1" path="$2"
  case "$arch" in
    amd64) LINUX_DEB_AMD64_SHA256="$(file_sha256_hex "$path")" ;;
    arm64) LINUX_DEB_ARM64_SHA256="$(file_sha256_hex "$path")" ;;
    *)
      echo "error: unsupported deb architecture: $arch" >&2
      exit 1
      ;;
  esac
  copy_named_artifact "$path" "$(linux_deb_key "$arch").deb"
}

# Build the Linux GUI via Nix (glibc dynamic binary; see flake.nix for why
# the GUI can't be a static musl artifact like the server/cli), plus the
# `.deb` built over the same release binary. On a Linux host this runs Nix
# natively (sets LINUX_GUI_PATH + LINUX_GUI_ARCHIVE_PATH). On any other host
# (e.g. Darwin) it reproduces CI's native x86_64-linux build inside a pinned
# linux/amd64 Nix container (sets LINUX_GUI_NARHASH and
# LINUX_GUI_ARCHIVE_SHA256), so `just update-manifest` can compose the
# *full* manifest from a Mac instead of carrying the Linux GUI entry over
# stale.
build_linux_gui_artifact() {
  if [[ "$(uname -s)" == "Linux" ]]; then
    LINUX_GUI_PATH="$(
      nix build \
        '.#eidola-gui-linux-nix' \
        --no-link \
        --print-out-paths \
        --show-trace
    )"
    LINUX_GUI_ARCHIVE_PATH="$(
      nix build \
        '.#eidola-gui-linux-nix-archive' \
        --no-link \
        --print-out-paths \
        --show-trace
    )"
    copy_named_artifact "$LINUX_GUI_ARCHIVE_PATH" \
      "$(linux_nix_key "$(manifest_arch)").tar.gz"
    build_linux_deb_artifact
  else
    build_linux_gui_via_docker
  fi
}

# The `.deb` for the host's own architecture. Split out because the deb is
# also built alone, on the arm64 runner that produces no Nix installable.
build_linux_deb_artifact() {
  local deb_path
  if [[ "$(uname -s)" != "Linux" ]]; then
    echo "error: building the Linux .deb natively requires a Linux host" >&2
    exit 1
  fi
  deb_path="$(
    nix build \
      '.#eidola-linux-deb' \
      --no-link \
      --print-out-paths \
      --show-trace
  )"
  record_linux_deb "$(manifest_arch)" "$deb_path"
}

# Cross-host Linux build: run `nix build .#eidola-gui-linux-nix` (plus the
# matching `-archive` derivation and the `.deb`) inside a pinned Nix
# container and capture narHash + archiveSha256 + the deb's sha256. The
# store paths only exist inside the container, so hashes are computed
# there: `nix hash path --sri` for the payload NAR (byte-identical to
# `nix path-info`'s narHash) and `nix hash file --base16` for the
# flake-built `.tar.gz` and `.deb`.
#
# The container platform is a parameter because the arm64 `.deb` is a
# manifest row of its own from ARTIFACT_SET_SCHEMA on, and no Linux runner
# here builds both arches. On an Apple-silicon host the linux/arm64 run is
# the *native* one; linux/amd64 is the emulated one.
#
# Correctness rests on the same determinism CI's linux-gui job trusts: a
# pinned, sandboxed, reproducible derivation yields an identical narHash
# whether built natively on CI's x86_64 runner or emulated under linux/amd64
# on an arm64 Mac — the same emulation determinism the StageX OCI digests
# already depend on. The build reads the *working tree* (dirty or not) exactly
# as CI does — CI writes the stamped deploy/gateway/tinfoil-config.yml + server-enclave.json
# into its checkout before building — so the freshly stamped files from the
# earlier phases are what get built.
#
# Nix flags mirror CI (sandbox on; fail rather than silently fall back to an
# unsandboxed build) with one emulation concession: `filter-syscalls = false`
# disables the seccomp BPF hardening filter, which qemu can't load under
# emulation ("unable to load seccomp BPF program"). That filter only blocks
# setuid-type syscalls a Rust/gpui build never makes, so its absence cannot
# change the output.
#
# A persistent /nix volume keyed to the image digest keeps the expensive
# gpui/Mesa closure warm across runs (Docker auto-populates the fresh volume
# from the image's own /nix on first use); only the first run is a cold,
# emulated build. Each successful build prunes the volume to what the latest
# build needs (scripts/nix-build-store.sh). Bumping NIX_IMAGE keys a new
# volume so the store is never stale relative to the pinned Nix.
build_linux_gui_via_docker() {
  # The linux/amd64 run mirrors CI's Nix installable *and* its deb.
  run_linux_nix_container amd64 gui

  # The arm64 deb has no Nix-installable sibling — it is a deb row and
  # nothing else — so it is built only once the emitted schema records it.
  # Below that schema, building it would cost a second full gpui compile to
  # produce a hash no manifest carries.
  if records_current_linux_shape; then
    run_linux_nix_container arm64 deb
  fi
}

# One container build. `what` is `gui` (Nix installable + archive + deb) or
# `deb` (deb only).
run_linux_nix_container() {
  local arch="$1" what="$2"
  local nix_store_volume digest hashes platform build_script
  local -a repo_mounts=(-v "$REPO_ROOT:/repo") container_args=()
  # The update supervisor owns this container and can remove it if a sibling
  # fails or the run is interrupted, even if docker run has already exited.
  if [[ -n "${EIDOLA_MANIFEST_JOB_DIR:-}" ]]; then
    container_args=(--cidfile "$EIDOLA_MANIFEST_JOB_DIR/linux-${arch}.cid")
  fi

  # Linked worktrees keep their Git metadata outside the checkout. Preserve
  # both .git's path and the metadata's backlink to the checkout: Nix's Git
  # reader follows both, even though its input is mounted at /repo.
  if [[ -f "$REPO_ROOT/.git" ]]; then
    local git_dir git_common_dir
    git_dir="$(git -C "$REPO_ROOT" rev-parse --absolute-git-dir)"
    git_common_dir="$(git -C "$REPO_ROOT" rev-parse --path-format=absolute --git-common-dir)"
    repo_mounts+=(-v "$REPO_ROOT:$REPO_ROOT:ro" -v "$git_common_dir:$git_common_dir:ro")
    if [[ "$git_dir" != "$git_common_dir" && "$git_dir" != "$git_common_dir/"* ]]; then
      repo_mounts+=(-v "$git_dir:$git_dir:ro")
    fi
  fi

  if ! command -v docker >/dev/null 2>&1; then
    echo "error: building the Linux artifacts on a non-Linux host requires docker" >&2
    exit 1
  fi

  case "$arch" in
    amd64) platform="linux/amd64" ;;
    arm64) platform="linux/arm64" ;;
    *)
      echo "error: unsupported container architecture: $arch" >&2
      exit 1
      ;;
  esac

  # The store volume is keyed by image digest *and* platform: one Nix store
  # cannot hold two architectures' builds of the same derivation names
  # without thrashing, and each platform's closure is expensive to warm.
  digest="${NIX_IMAGE##*@sha256:}"
  nix_store_volume="eidola-nix-store-${digest:0:16}-${arch}"

  # shellcheck disable=SC2016 # $WHAT/$OUT_DIR/… are the container's env, not this shell's
  build_script='
        export NIX_CONFIG="experimental-features = nix-command flakes
sandbox = true
sandbox-fallback = false
filter-syscalls = false"
        git config --global --add safe.directory /repo
        if [ "$WHAT" = gui ]; then
          out="$(nix build .#eidola-gui-linux-nix --no-link --print-out-paths --show-trace)"
          archive="$(nix build .#eidola-gui-linux-nix-archive --no-link --print-out-paths --show-trace)"
          printf "NARHASH=%s\n" "$(nix hash path --sri "$out")"
          printf "ARCHIVESHA=%s\n" "$(nix hash file --base16 --type sha256 "$archive")"
          if [ -n "$OUT_DIR" ]; then cp "$archive" "$OUT_DIR/$ARCHIVE_NAME"; fi
        fi
        deb="$(nix build .#eidola-linux-deb --no-link --print-out-paths --show-trace)"
        printf "DEBSHA=%s\n" "$(nix hash file --base16 --type sha256 "$deb")"
        if [ -n "$OUT_DIR" ]; then cp "$deb" "$OUT_DIR/$DEB_NAME"; fi
        # What scripts/nix-build-store.sh keeps. The flake inputs are
        # read by the evaluator and are not in any derivation, so they need
        # roots of their own.
        mkdir -p /nix/var/nix/gcroots/eidola
        roots="$(mktemp -d /nix/var/nix/gcroots/eidola/build.XXXXXX)"
        inputs="$(nix flake archive --json 2>/dev/null | grep -oE "/nix/store/[a-z0-9]{32}-[^\"]+" || true)"
        for path in ${out:-} ${archive:-} "$deb" $inputs; do
          ln -sfn "$path" "$roots/$(basename "$path")"
        done
  '

  echo "Building Linux ${what} in a ${platform} Nix container (first run is a cold build — this is slow)..." >&2

  # --artifact-dir has to be reachable from inside the container, so the
  # files are written under the mounted repo and moved out afterwards.
  local container_out=""
  if [[ -n "${ARTIFACT_DIR:-}" ]]; then
    container_out="$(mktemp -d "$REPO_ROOT/.artifact-out.XXXXXX")"
  fi

  # shellcheck source=scripts/nix-build-store.sh
  source "$REPO_ROOT/scripts/nix-build-store.sh"
  lock_nix_build_store "$nix_store_volume"

  # The staging directory sits inside the repo, so a failed build must not
  # leave it behind: an untracked directory in the working tree is exactly
  # the kind of thing a later flake build trips over.
  if ! hashes="$(
    docker run --rm --platform "$platform" \
      ${container_args[@]+"${container_args[@]}"} \
      --privileged \
      "${repo_mounts[@]}" \
      -v "${nix_store_volume}:/nix" \
      -w /repo \
      -e WHAT="$what" \
      -e OUT_DIR="${container_out:+/repo/$(basename "$container_out")}" \
      -e ARCHIVE_NAME="$(linux_nix_key "$arch").tar.gz" \
      -e DEB_NAME="$(linux_deb_key "$arch").deb" \
      "$NIX_IMAGE" \
      sh -euc "$build_script"
  )"; then
    [[ -n "$container_out" ]] && rm -rf "$container_out"
    echo "error: the ${platform} Nix container build failed" >&2
    exit 1
  fi

  if [[ -n "$container_out" ]]; then
    mkdir -p "$ARTIFACT_DIR"
    cp -f "$container_out"/* "$ARTIFACT_DIR/"
    chmod -R u+w "$ARTIFACT_DIR"
    rm -rf "$container_out"
  fi

  prune_nix_build_store "$nix_store_volume" "$NIX_IMAGE" "$platform"

  local deb_sha
  deb_sha="$(printf '%s\n' "$hashes" | sed -n 's/^DEBSHA=//p')"
  if [[ -z "$deb_sha" ]]; then
    echo "error: Linux docker build produced no deb sha256" >&2
    echo "$hashes" >&2
    exit 1
  fi
  case "$arch" in
    amd64) LINUX_DEB_AMD64_SHA256="$deb_sha" ;;
    arm64) LINUX_DEB_ARM64_SHA256="$deb_sha" ;;
  esac

  if [[ "$what" == gui ]]; then
    LINUX_GUI_NARHASH="$(printf '%s\n' "$hashes" | sed -n 's/^NARHASH=//p')"
    LINUX_GUI_ARCHIVE_SHA256="$(printf '%s\n' "$hashes" | sed -n 's/^ARCHIVESHA=//p')"
    if [[ -z "$LINUX_GUI_NARHASH" || -z "$LINUX_GUI_ARCHIVE_SHA256" ]]; then
      echo "error: Linux GUI docker build produced no narHash/archiveSha256" >&2
      echo "$hashes" >&2
      exit 1
    fi
  fi
}

# The `.deb` rows for whichever architectures this run recorded, as an
# artifacts object. Empty below ARTIFACT_SET_SCHEMA: a manifest declaring a
# schema that does not record these rows must not carry them, which is the
# half of accept-before-emit the emitter owns.
linux_deb_rows() {
  local acc='{}' arch sha

  if records_current_linux_shape; then
    for arch in amd64 arm64; do
      case "$arch" in
        amd64) sha="${LINUX_DEB_AMD64_SHA256:-}" ;;
        arm64) sha="${LINUX_DEB_ARM64_SHA256:-}" ;;
      esac
      [[ -n "$sha" ]] || continue
      acc="$(
        jq -n \
          --argjson acc "$acc" \
          --arg key "$(linux_deb_key "$arch")" \
          --arg platform "linux/${arch}" \
          --arg sha "sha256:${sha}" \
          '$acc + { ($key): { type: "file", platform: $platform, sha256: $sha } }'
      )"
    done
  fi
  printf '%s\n' "$acc"
}

print_linux_gui_manifest() {
  local gui_hash archive_sha arch

  if [[ -n "${LINUX_GUI_NARHASH:-}" ]]; then
    # Cross-host docker path: the GUI container always builds linux/amd64
    # (matching CI), regardless of the host's own arch — so the key/platform
    # are fixed to amd64 rather than derived from `uname -m`.
    gui_hash="$LINUX_GUI_NARHASH"
    archive_sha="sha256:${LINUX_GUI_ARCHIVE_SHA256}"
    arch="amd64"
  elif [[ -n "${LINUX_GUI_PATH:-}" && -n "${LINUX_GUI_ARCHIVE_PATH:-}" ]]; then
    gui_hash="$(nix_nar_hash "$LINUX_GUI_PATH")"
    archive_sha="$(file_sha256 "$LINUX_GUI_ARCHIVE_PATH")"
    arch="$(manifest_arch)"
  else
    echo "error: print_linux_gui_manifest called before build_linux_gui_artifact" >&2
    return 1
  fi

  jq -n \
    --argjson schema "$MANIFEST_SCHEMA_VERSION" \
    --arg gui_hash "$gui_hash" \
    --arg archive_sha "$archive_sha" \
    --arg key "$(linux_nix_key "$arch")" \
    --arg platform "linux/${arch}" \
    --argjson debs "$(linux_deb_rows)" \
    '{
      schema_version: $schema,
      artifacts: ({
        ($key): {
          type: "nix",
          platform: $platform,
          narHash: $gui_hash,
          archiveSha256: $archive_sha
        }
      } + $debs)
    }'
}

# The partial from a runner that builds only a `.deb` — the arm64 job,
# which has no Nix installable to record. Empty artifacts below
# ARTIFACT_SET_SCHEMA, which is exactly right: the build still runs (so the
# path is exercised on every main push) while the manifest keeps its
# schema-2 shape.
print_linux_deb_manifest() {
  jq -n \
    --argjson schema "$MANIFEST_SCHEMA_VERSION" \
    --argjson debs "$(linux_deb_rows)" \
    '{ schema_version: $schema, artifacts: $debs }'
}

# Extract a subset of artifact entries from the committed manifest as a
# partial, for platforms the current host cannot build (e.g. the darwin
# artifacts on a Linux host). Keys are matched by any of the given prefixes;
# missing entries are silently absent (CI is the cross-platform authority
# and will flag a manifest that is missing a required artifact).
carry_over_partial() {
  if [[ ! -f "$MANIFEST_FILE" ]]; then
    jq -n --argjson schema "$MANIFEST_SCHEMA_VERSION" '{ schema_version: $schema, artifacts: {} }'
    return
  fi

  jq -S --argjson schema "$MANIFEST_SCHEMA_VERSION" '{
    schema_version: $schema,
    artifacts: (.artifacts | with_entries(
      select(.key as $k | $ARGS.positional | any(. as $p | $k | startswith($p)))
    ))
  }' "$MANIFEST_FILE" --args "$@"
}

# The standalone macOS CLI is built only while the emitted schema records
# it: the GUI `.app` carries the CLI from its own build either way, so from
# CLI_ARTIFACT_SET_SCHEMA there is nothing for a separate build to measure.
build_macos_artifacts() {
  if [[ "$(uname -s)" != "Darwin" ]]; then
    echo "error: macOS artifact builds require a Darwin host" >&2
    exit 1
  fi

  if ! records_static_cli; then
    CLI_PATH="$(
      nix build \
        '.#eidola-cli-macos-universal' \
        --no-link \
        --print-out-paths \
        --show-trace
    )"
    CLI_ARCHIVE_PATH="$(
      nix build \
        '.#eidola-cli-macos-universal-archive' \
        --no-link \
        --print-out-paths \
        --show-trace
    )"
    copy_named_artifact "$CLI_ARCHIVE_PATH" "eidola-cli-macos-universal.tar.gz"
  fi

  GUI_PATH="$(
    nix build \
      '.#eidola-gui-macos-universal' \
      --no-link \
      --print-out-paths \
      --show-trace
  )"
  GUI_ARCHIVE_PATH="$(
    nix build \
      '.#eidola-gui-macos-universal-archive' \
      --no-link \
      --print-out-paths \
      --show-trace
  )"

  copy_named_artifact "$GUI_ARCHIVE_PATH" "eidola-gui-macos-universal.tar.gz"

  # The unsigned shipping zip, built from the same `.app`: the container a
  # macOS download arrives in before it is signed, and the input the
  # updater reconstructs the signed app from. Published under the name
  # `scripts/release-assets.sh` gives its row.
  if records_current_linux_shape; then
    GUI_ZIP_PATH="$(
      nix build \
        '.#eidola-gui-macos-universal-zip' \
        --no-link \
        --print-out-paths \
        --show-trace
    )"
    copy_named_artifact "$GUI_ZIP_PATH" "eidola-gui-macos-universal-unsigned.zip"
  fi
}

nix_nar_hash() {
  local store_path="$1"

  nix path-info --json "$store_path" \
    | jq -er --arg path "$store_path" '.[$path].narHash | select(type == "string" and startswith("sha256-"))'
}

# SHA-256 of a file as lowercase hex, using `sha256sum` / `shasum -a 256`
# where available and falling back to `nix hash file` when neither is on
# PATH (the Nix container).
file_sha256_hex() {
  local path="$1" hex

  if command -v sha256sum >/dev/null 2>&1; then
    hex="$(sha256sum "$path" | awk '{print $1}')"
  elif command -v shasum >/dev/null 2>&1; then
    hex="$(shasum -a 256 "$path" | awk '{print $1}')"
  else
    hex="$(nix hash file --base16 --type sha256 "$path")"
  fi
  if [[ ! "$hex" =~ ^[0-9a-f]{64}$ ]]; then
    echo "error: could not hash $path (got ${hex:-empty})" >&2
    return 1
  fi
  printf '%s\n' "$hex"
}

# The same hash in the manifest's `sha256:` + hex form — what a user
# compares a `sha256sum` line against.
file_sha256() {
  local hex
  hex="$(file_sha256_hex "$1")" || return 1
  printf 'sha256:%s\n' "$hex"
}

print_macos_manifest() {
  local gui_hash gui_archive zip_sha cli_row='{}' zip_row='{}'

  if [[ -z "${GUI_PATH:-}" || -z "${GUI_ARCHIVE_PATH:-}" ]]; then
    echo "error: print_macos_manifest called before build_macos_artifacts" >&2
    return 1
  fi

  if ! records_static_cli; then
    if [[ -z "${CLI_PATH:-}" || -z "${CLI_ARCHIVE_PATH:-}" ]]; then
      echo "error: print_macos_manifest called before build_macos_artifacts" >&2
      return 1
    fi
    cli_row="$(
      jq -n \
        --arg cli_hash "$(nix_nar_hash "$CLI_PATH")" \
        --arg cli_archive "$(file_sha256 "$CLI_ARCHIVE_PATH")" \
        '{
          "eidola-cli-macos-universal": {
            type: "nix",
            platform: "darwin/universal",
            narHash: $cli_hash,
            archiveSha256: $cli_archive
          }
        }'
    )"
  fi

  if records_current_linux_shape; then
    if [[ -z "${GUI_ZIP_PATH:-}" ]]; then
      echo "error: print_macos_manifest called before build_macos_artifacts" >&2
      return 1
    fi
    zip_sha="$(file_sha256 "$GUI_ZIP_PATH")" || return 1
    zip_row="$(
      jq -n \
        --arg zip_sha "$zip_sha" \
        '{
          "eidola-gui-macos-universal-zip": {
            type: "file",
            platform: "darwin/universal",
            sha256: $zip_sha
          }
        }'
    )"
  fi

  gui_hash="$(nix_nar_hash "$GUI_PATH")"
  gui_archive="$(file_sha256 "$GUI_ARCHIVE_PATH")"

  jq -n \
    --argjson schema "$MANIFEST_SCHEMA_VERSION" \
    --arg gui_hash "$gui_hash" \
    --arg gui_archive "$gui_archive" \
    --argjson cli_row "$cli_row" \
    --argjson zip_row "$zip_row" \
    '{
      schema_version: $schema,
      artifacts: ({
        "eidola-gui-macos-universal": {
          type: "nix",
          platform: "darwin/universal",
          narHash: $gui_hash,
          archiveSha256: $gui_archive
        }
      } + $cli_row + $zip_row)
    }'
}

write_output() {
  local content="$1"

  if [[ -n "$OUTPUT_FILE" ]]; then
    printf '%s\n' "$content" > "$OUTPUT_FILE"
  else
    printf '%s\n' "$content"
  fi
}

write_temp_file() {
  local content="$1"
  local tmp_file

  tmp_file="$(mktemp "${TMPDIR:-/tmp}/artifact-manifest.XXXXXX")"
  printf '%s\n' "$content" > "$tmp_file"
  printf '%s\n' "$tmp_file"
}

# The manifest's release fields, computed from this tree, as one canonical
# JSON object. The tool that attests the release after this one is built
# from this one and never checks this tree out, so what it needs from this
# tree is recorded here, where CI's signature covers it:
#
#   previous_release           the release this tree follows: null, or its
#                              version and the commit its tag names
#                              (scripts/previous-release.py; needs history
#                              and tags)
#   privacy_guarantees_sha256  sha256 of docs/privacy-guarantees.md
#   update_policy_sha256       the update policy this tree's clients are
#                              built with (the update-policy-sha256 bin,
#                              the computation app-core's build.rs makes)
#
# MANIFEST_RELEASE_FIELDS, when set, is used instead, as ENCLAVE_MEASUREMENTS
# is: for composing fixtures (scripts/test-manifest-schema-flip.sh).
# Returns non-zero rather than exiting, since callers run it in a
# command substitution, where `set -e` does not reach.
release_fields() {
  local previous privacy policy
  if [[ -n "${MANIFEST_RELEASE_FIELDS:-}" ]]; then
    printf '%s\n' "$MANIFEST_RELEASE_FIELDS" | jq -cS .
    return
  fi
  previous="$(python3 -I "$REPO_ROOT/scripts/previous-release.py" "$REPO_ROOT")" || return 1
  privacy="$(compute_sha256 "$REPO_ROOT/docs/privacy-guarantees.md")" || return 1
  policy="$(cd "$REPO_ROOT" && cargo run -q -p eidola-attestation --bin update-policy-sha256 -- "$REPO_ROOT")" || return 1
  if [[ ! "$privacy" =~ ^[0-9a-f]{64}$ || ! "$policy" =~ ^[0-9a-f]{64}$ ]]; then
    echo "error: a release-field digest is not 64 lowercase hex (privacy: '$privacy', policy: '$policy')" >&2
    return 1
  fi
  jq -cnS \
    --argjson previous "$previous" \
    --arg privacy "$privacy" \
    --arg policy "$policy" \
    '{previous_release: $previous, privacy_guarantees_sha256: $privacy, update_policy_sha256: $policy}'
}

# The artifact rows of every --partial, under the emitted schema: no
# envelope beyond `schema_version`, for comparisons scoped to rows.
merge_artifact_partials() {
  if [[ "${#PARTIAL_FILES[@]}" -eq 0 ]]; then
    echo "error: provide at least one --partial file" >&2
    exit 1
  fi

  jq -S -s --argjson schema "$MANIFEST_SCHEMA_VERSION" '
    {
      schema_version: $schema,
      artifacts: (reduce .[] as $partial ({}; . + ($partial.artifacts // {})))
    }
  ' "${PARTIAL_FILES[@]}"
}

# The complete manifest: the rows of every --partial, the enclave block
# (when measured) and the release fields, with keys sorted for canonical
# output (matches the -cS normalization in verify).
merge_partials() {
  local merged fields
  merged="$(merge_artifact_partials)" || return 1

  # If enclave measurements were computed, merge them in
  if [[ -n "${ENCLAVE_MEASUREMENTS:-}" ]]; then
    merged="$(printf '%s\n' "$merged" | jq \
      --argjson enclave "$ENCLAVE_MEASUREMENTS" \
      '. + {enclave: $enclave}')"
  fi

  fields="$(release_fields)" || return 1
  printf '%s\n' "$merged" | jq -S --argjson fields "$fields" '. + $fields'
}

verify_full_manifest() {
  local actual_norm committed_norm actual_manifest
  local expected_envelope committed_envelope rc=0

  # Recompute enclave measurements from committed config if not already set
  if [[ -z "${ENCLAVE_MEASUREMENTS:-}" ]]; then
    ENCLAVE_MEASUREMENTS="$(compute_measurements)"
  fi

  expected_envelope="$(write_server_enclave_envelope "$ENCLAVE_MEASUREMENTS" "")"
  if [[ -n "$SERVER_ENCLAVE_OUTPUT" ]]; then
    mkdir -p "$(dirname "$SERVER_ENCLAVE_OUTPUT")"
    printf '%s\n' "$expected_envelope" > "$SERVER_ENCLAVE_OUTPUT"
  fi

  # Consistency check: the committed `releases/trust/server-enclave.json`
  # must match the enclave block we just recomputed from
  # `deploy/gateway/tinfoil-config.yml`. CI overwrites the committed file with the
  # recomputed value before the cli builds run (see the `enclave` job in
  # ci.yml), so the merged partials already contain reliable cli digests
  # even when the committed file is stale; this check is what surfaces
  # the drift to the developer so they know to update the committed file.
  if [[ -f "$SERVER_ENCLAVE_FILE" ]]; then
    committed_envelope="$(jq -cS . "$SERVER_ENCLAVE_FILE")"
    if [[ "$(printf '%s\n' "$expected_envelope" | jq -cS .)" != "$committed_envelope" ]]; then
      echo "::error::$SERVER_ENCLAVE_FILE does not match the enclave block recomputed from $CONFIG_FILE."
      echo "Committed:"
      echo "$committed_envelope" | jq .
      echo "Recomputed:"
      printf '%s\n' "$expected_envelope" | jq .
      rc=1
    fi
  else
    echo "::error::missing $SERVER_ENCLAVE_FILE — run \`just update-manifest\` to regenerate it"
    rc=1
  fi

  actual_manifest="$(merge_partials)"
  if [[ -n "$OUTPUT_FILE" ]]; then
    write_output "$actual_manifest"
  fi
  if ! assert_manifest_complete "$actual_manifest"; then
    rc=1
  fi

  actual_norm="$(printf '%s\n' "$actual_manifest" | jq -cS .)"
  committed_norm="$(jq -cS . "$MANIFEST_FILE")"

  if [[ "$actual_norm" != "$committed_norm" ]]; then
    echo "::error::Artifact manifest does not match build output."
    echo "Committed:"
    echo "$committed_norm" | jq .
    echo "Actual:"
    echo "$actual_norm" | jq .
    rc=1
  fi

  if [[ "$rc" -eq 0 ]]; then
    echo "Artifact manifest and server-enclave.json match build output."
  fi
  return "$rc"
}

# The manifest keys the given OCI targets are recorded under by the emitted
# schema, as a JSON array (the targets `print_oci_partial_for_targets` would
# emit a row for).
oci_target_keys() {
  local target
  for target in "$@"; do
    if records_oci_target "$target"; then
      printf 'eidola-%s\n' "$target"
    fi
  done | jq -R . | jq -cs .
}

verify_oci_manifest() {
  local actual_norm committed_subset keys
  local tmp_partial

  tmp_partial="$(write_temp_file "$(print_oci_manifest)")"
  PARTIAL_FILES=("$tmp_partial")

  # The committed rows for exactly the targets this run built: every
  # (metadata-file, targets) pair, or the legacy default set.
  local -a requested=()
  if [[ "${#PRINT_TARGETS_LIST[@]}" -eq 0 ]]; then
    requested=(server cli postgres)
  else
    local entry
    local -a tgts
    for entry in "${PRINT_TARGETS_LIST[@]}"; do
      read -ra tgts <<<"$entry"
      requested+=("${tgts[@]}")
    done
  fi
  keys="$(oci_target_keys "${requested[@]}")"

  actual_norm="$(merge_artifact_partials | jq -cS .)"
  committed_subset="$(jq -cS --argjson schema "$MANIFEST_SCHEMA_VERSION" --argjson keys "$keys" '
    . as $m | {
      schema_version: $schema,
      artifacts: (reduce $keys[] as $k ({}; .[$k] = $m.artifacts[$k]))
    }
  ' "$MANIFEST_FILE")"

  rm -f "$tmp_partial"

  if [[ "$actual_norm" = "$committed_subset" ]]; then
    echo "Artifact manifest matches OCI build output."
    return 0
  fi
  if [[ "${GITHUB_ACTIONS:-}" == "true" ]]; then
    echo "::error::Artifact manifest does not match OCI build output."
  else
    echo "Artifact manifest does not match OCI build output."
  fi
  echo "Committed OCI subset:"
  echo "$committed_subset" | jq .
  echo "Actual OCI subset:"
  echo "$actual_norm" | jq .
  return 1
}

# Trust order is serial: engine image -> engine pins -> gateway -> gateway
# pins. Once those files are written, independent clients build concurrently.
# Native Nix has its own slot; Docker jobs share a bounded pool. Workers write
# separate partials, and only a successful join may compose the final manifest.
# Prints how long the phase just finished took, and restarts the clock, so a
# run's log says where its time went.
phase_timing() {
  local elapsed=$((SECONDS - PHASE_STARTED))
  printf 'timing: %-34s %3dm%02ds\n' "$1" $((elapsed / 60)) $((elapsed % 60)) >&2
  PHASE_STARTED=$SECONDS
}

# Internal subprocess entry point for manifest-client-jobs.py. Each worker has
# its own shell globals, metadata, temporary files and partial. The parent has
# already initialized the builder and finished writing every trust input.
build_update_client() {
  local cli_partial static_partial arm64_partial
  case "$TARGETS" in
    cli)
      TARGETS="cli cli-arm64"
      build_metadata
      cli_partial="$(print_oci_partial_for_targets cli)"
      STATIC_CLI_ARCH="amd64"
      extract_static_cli
      static_partial="$(print_static_cli_manifest)"
      STATIC_CLI_ARCH="arm64"
      extract_static_cli
      arm64_partial="$(print_static_cli_manifest)"
      write_output "$(printf '%s\n' "$cli_partial" "$static_partial" "$arm64_partial" |
        jq -s '{schema_version: .[0].schema_version, artifacts: (map(.artifacts) | add)}')"
      ;;
    macos)
      build_macos_artifacts
      write_output "$(print_macos_manifest)"
      ;;
    linux)
      build_linux_gui_artifact
      write_output "$(print_linux_gui_manifest)"
      ;;
    linux-amd64)
      run_linux_nix_container amd64 gui
      write_output "$(print_linux_gui_manifest)"
      ;;
    linux-arm64)
      run_linux_nix_container arm64 deb
      write_output "$(print_linux_deb_manifest)"
      ;;
    mobile)
      build_mobile_artifacts
      write_output "$(print_mobile_manifest)"
      ;;
    *) echo "error: unknown update client: $TARGETS" >&2; exit 1 ;;
  esac
}

update_manifest() {
  local run_dir host_os actual_manifest original_metadata original_targets
  local original_ensure original_selected
  local -a client_args worker_args=()

  if [[ ! "$DOCKER_JOBS" =~ ^[1-9][0-9]*$ ]]; then
    echo "error: --docker-jobs must be a positive integer" >&2
    exit 1
  fi
  if [[ "$REQUIRE_COMPLETE" -eq 1 && "$(uname -s)" != "Darwin" ]]; then
    echo "error: only a macOS host builds every row of the manifest; this one would copy the rest from the committed manifest" >&2
    exit 1
  fi
  if [[ -z "$OUTPUT_FILE" ]]; then
    OUTPUT_FILE="$REPO_ROOT/artifact-manifest.json"
  fi

  original_metadata="$METADATA_FILE"
  original_targets="$TARGETS"
  original_ensure="$ENSURE_BUILDER"
  original_selected="$BUILDER_SELECTED"
  # The release fields need nothing built. Fail before expensive work when
  # the checkout has no tags or is shallow.
  release_fields > /dev/null || exit 1
  run_dir="$(mktemp -d "${TMPDIR:-/tmp}/eidola-manifest.XXXXXX")"
  echo "Manifest build logs and partials: $run_dir" >&2
  local run_started=$SECONDS
  PHASE_STARTED=$SECONDS

  # Initialize exactly once, before any workers can inspect/recreate a shared
  # builder. --builder selects it without mutating it in child processes.
  if [[ "$ENSURE_BUILDER" -eq 1 ]]; then
    ensure_builder
    ENSURE_BUILDER=0
    BUILDER_SELECTED=1
  fi

  METADATA_FILE="$run_dir/engine.metadata.json"
  TARGETS="server-engine"
  if records_billing_image || records_split_billing_images; then
    TARGETS+=" billing"
  fi
  build_metadata
  print_oci_partial_for_targets server-engine billing server-accounts billing-worker \
    > "$run_dir/engine.json"
  phase_timing "engine + billing images"
  stamp_engine_configs
  measure_engine_enclaves
  echo "Updated $ENGINE_ENCLAVES_FILE"
  phase_timing "engine pins"

  METADATA_FILE="$run_dir/server.metadata.json"
  TARGETS="server"
  build_metadata
  print_oci_partial_for_targets server postgres > "$run_dir/server.json"
  phase_timing "server + postgres images"

  stamp_config_digests
  ENCLAVE_MEASUREMENTS="$(compute_measurements)"
  write_server_enclave_envelope "$ENCLAVE_MEASUREMENTS" "$SERVER_ENCLAVE_FILE"
  echo "Updated $SERVER_ENCLAVE_FILE"
  phase_timing "enclave measurement"

  # Nix flakes only see tracked paths, including in linked worktrees.
  if ! git -C "$REPO_ROOT" ls-files --error-unmatch releases/trust/server-enclave.json >/dev/null 2>&1; then
    git -C "$REPO_ROOT" add --intent-to-add releases/trust/server-enclave.json
  fi

  host_os="$(uname -s)"
  client_args=(--work-dir "$run_dir" --docker-jobs "$DOCKER_JOBS" --host-os "$host_os")
  PARTIAL_FILES=("$run_dir/engine.json" "$run_dir/server.json" "$run_dir/cli.json")
  if [[ "$host_os" == "Darwin" ]]; then
    PARTIAL_FILES+=("$run_dir/macos.json" "$run_dir/linux-amd64.json")
    if records_current_linux_shape; then
      client_args+=(--linux-arm64)
      PARTIAL_FILES+=("$run_dir/linux-arm64.json")
    fi
  else
    PARTIAL_FILES+=("$run_dir/linux.json" "$run_dir/carried.json")
    local other_arch="amd64"
    if [[ "$(manifest_arch)" == "amd64" ]]; then
      other_arch="arm64"
    fi
    local -a carried=("eidola-gui-macos-" "$(linux_deb_key "$other_arch")")
    if ! records_static_cli; then
      carried+=("eidola-cli-macos-")
    fi
    carry_over_partial "${carried[@]}" > "$run_dir/carried.json"
    echo "note: darwin artifacts and the ${other_arch} .deb carried over from committed manifest; CI verifies them" >&2
  fi
  if records_mobile_app; then
    client_args+=(--mobile)
    PARTIAL_FILES+=("$run_dir/mobile.json")
  fi
  if [[ "$BUILDER_SELECTED" -eq 1 ]]; then
    worker_args+=(--builder "$BUILDER_NAME")
  fi
  if [[ "$PUSH_MODE" -eq 1 ]]; then
    worker_args+=(--push)
  fi
  local setting
  for setting in ${BUILDX_SET_ARGS[@]+"${BUILDX_SET_ARGS[@]}"}; do
    worker_args+=(--set "$setting")
  done
  if [[ -n "$ARTIFACT_DIR" ]]; then
    worker_args+=(--artifact-dir "$ARTIFACT_DIR")
  fi
  if [[ -n "$UNSIGNED_DIR" ]]; then
    worker_args+=(--unsigned-dir "$UNSIGNED_DIR")
  fi
  # Waiting on a background supervisor lets Bash handle TERM/INT promptly
  # and forward cancellation; a foreground command would defer its traps.
  local client_pid
  python3 -I "$REPO_ROOT/scripts/manifest-client-jobs.py" "${client_args[@]}" -- \
    ${worker_args[@]+"${worker_args[@]}"} &
  client_pid=$!
  trap 'kill -TERM "$client_pid" 2>/dev/null || true; wait "$client_pid" 2>/dev/null || true; exit 130' INT
  trap 'kill -TERM "$client_pid" 2>/dev/null || true; wait "$client_pid" 2>/dev/null || true; exit 143' TERM
  wait "$client_pid"
  trap - INT TERM
  phase_timing "all client artifacts"

  actual_manifest="$(merge_partials)"
  # Failed workers never reach this point; incomplete compositions cannot
  # overwrite the manifest either.
  assert_manifest_complete "$actual_manifest" || exit 1
  write_output "$actual_manifest"
  echo "Updated $OUTPUT_FILE"
  PHASE_STARTED=$run_started
  phase_timing "total"
  if [[ "$host_os" == "Darwin" ]]; then
    echo "Manifest SHA-256: $(compute_sha256 "$OUTPUT_FILE")"
  else
    echo "Not a full reproduction: some rows were copied from the committed manifest." >&2
  fi
  METADATA_FILE="$original_metadata"
  TARGETS="$original_targets"
  ENSURE_BUILDER="$original_ensure"
  BUILDER_SELECTED="$original_selected"
}

case "$COMMAND" in
  _update-client)
    build_update_client
    ;;
  build)
    build_metadata
    ;;
  print)
    print_oci_manifest
    ;;
  verify)
    verify_oci_manifest
    ;;
  build-macos)
    build_macos_artifacts
    write_output "$(print_macos_manifest)"
    ;;
  build-linux-gui)
    build_linux_gui_artifact
    write_output "$(print_linux_gui_manifest)"
    ;;
  build-linux-deb)
    build_linux_deb_artifact
    write_output "$(print_linux_deb_manifest)"
    ;;
  extract-cli)
    extract_static_cli
    write_output "$(print_static_cli_manifest)"
    ;;
  build-mobile)
    build_mobile_artifacts
    write_output "$(print_mobile_manifest)"
    ;;
  record-mobile)
    record_mobile_artifacts
    write_output "$(print_mobile_manifest)"
    ;;
  measure)
    enclave_json="$(compute_measurements)"
    if [[ -n "$SERVER_ENCLAVE_OUTPUT" ]]; then
      write_server_enclave_envelope "$enclave_json" "$SERVER_ENCLAVE_OUTPUT"
    else
      printf '%s\n' "$enclave_json"
    fi
    ;;
  stamp-config)
    # Stamp the freshly-built gateway digest from --metadata-file into
    # deploy/gateway/tinfoil-config.yml. Used by CI's two-phase oci job after
    # the gateway bake completes and before the enclave is recomputed.
    stamp_config_digests
    echo "Stamped $CONFIG_FILE with server digest from $METADATA_FILE"
    ;;
  check-engine-configs)
    # Require every engine deployment to name the node image recorded in
    # --metadata-file. Used by CI's engine job after its bake: the committed
    # pins are only reproducible if the image they are measured over is the
    # one this tree builds.
    check_engine_configs
    ;;
  check-complete)
    # Drift guard for the committed manifest: it must carry exactly the
    # artifact set the emitted schema requires. Cheap enough to run on every
    # PR, which is where a schema change should be caught — not at release
    # time, and not by a client's claims dialog. Its values, the release
    # fields included, are refreshed at release time and held to the tree by
    # `verify-full`.
    assert_manifest_complete "$(jq -c . "$MANIFEST_FILE")" || exit 1
    echo "$MANIFEST_FILE carries the artifact set schema ${MANIFEST_SCHEMA_VERSION} requires."
    ;;
  release-fields)
    release_fields
    ;;
  verify-full)
    verify_full_manifest
    ;;
  update)
    update_manifest
    ;;
  *)
    echo "error: unknown command: $COMMAND" >&2
    usage >&2
    exit 1
    ;;
esac
