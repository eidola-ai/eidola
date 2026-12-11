#!/usr/bin/env bash
# Cross-check every enclave identity this tree pins against the platform
# provider's own tools and statements, using none of our measurement code.
#
# Our measurer (`measure-enclave`) computes each deployment's launch identity
# and writes it to `artifact-manifest.json` (the gateway, which clients pin)
# and `releases/trust/engine-enclaves.json` (each engine deployment, which
# the gateway pins). This script recomputes each with the provider's own:
#
# - the config's measured digest from the provider's CLI
#   (`tinfoil container config`, which prints the JSON the platform stores
#   and measures): HOST_DATA on SEV-SNP, the first half of MRCONFIGID on TDX;
# - the image's launch measurement from the provider's measurer
#   (`cvmc measure`, the release's own digest code): the SEV-SNP launch
#   digest, or the TDX MRTD;
# - and the provider's signed statements: the release manifest the config
#   pins (launch digest, MRTD, zero RTMRs, image hashes) and each image's
#   manifest (guest policy, no ID key).
#
# Every file of the provider's is checked before it is used: hash-pinned where
# a pin exists (the config's inline release-manifest pin, the image hashes the
# manifest records, the release's checksums file, the CLI release this script
# pins), and built by the provider's release workflow at the release's tag
# (`gh attestation verify`).
#
# Two commands, run as two steps so that no provider binary runs where a token
# is held:
#
#   provider-cross-check.sh fetch DIR    download and verify into DIR
#                                        (needs GH_TOKEN; runs nothing fetched)
#   provider-cross-check.sh compare DIR  re-hash, run the provider's tools
#                                        (with an emptied environment),
#                                        compare (give it no token; it must
#                                        be the last step of its job)
#
# Run from the repository root, with `jq`, `curl`, `sha256sum` and `gh`.

set -euo pipefail

# The provider's CLI release, pinned by the SHA-256 of its linux/amd64
# archive (the release's `tinfoil-cli_<version>_checksums.txt`).
TINFOIL_CLI_VERSION=0.19.28
TINFOIL_CLI_SHA256=d7e7b05e7fa77b2ef701bfff195786a1f092ee7ec1e2fe5388d2af232516975f

CVM_REPO=tinfoilsh/cvmimage
CLI_REPO=tinfoilsh/tinfoil-cli
GATEWAY_CONFIG=deploy/gateway/tinfoil-config.yml
ENGINE_PINS=releases/trust/engine-enclaves.json
# shellcheck disable=SC2046 # one argument per zero
ZERO48="$(printf '0%.0s' $(seq 96))"
# shellcheck disable=SC2046
ZERO16="$(printf '0%.0s' $(seq 32))"

usage() {
  sed -n '2,36p' "${BASH_SOURCE[0]}"
}

command="${1:-}"
dir="${2:-}"
case "$command" in
  fetch | compare) [[ -n "$dir" ]] || { usage >&2; exit 2; } ;;
  -h | --help) usage; exit 0 ;;
  *) usage >&2; exit 2 ;;
esac

die() {
  echo "::error::$*" >&2
  exit 1
}

sha256() {
  sha256sum "$1" | cut -d' ' -f1
}

# `cvm-version`, as recorded: `<version>@sha256:<manifest>`, where a GPU
# image's version carries `+gpu` and is published under the plain tag.
split_release() {
  local raw="$1"
  version="${raw%%@sha256:*}"
  pin="${raw#*@sha256:}"
  tag="${version%%+*}"
  if [[ "$raw" != *@sha256:* || ! "$pin" =~ ^[0-9a-f]{64}$ || ! "$version" =~ ^[0-9][0-9A-Za-z.-]*(\+gpu)?$ ]]; then
    die "a recorded cvm-version must pin its release manifest inline: $raw"
  fi
}

# Every deployment the tree pins, one per line: `<config> <tee> <cvm-version>`,
# the gateway first. Read once, here, so that a malformed record stops the
# script rather than silently ending a loop early. The engine configs listed
# must be exactly the committed ones, so none goes unchecked.
list_deployments() {
  local gateway engines
  # `|| return`: errexit does not reach into a command substitution.
  gateway="$(jq -er '.enclave.cvm_version' artifact-manifest.json)" || return 1
  engines="$(jq -r '.models[][] | "\(.config) \(.pin.platform | keys | if length == 1 then .[0] else error("one TEE per pin") end) \(.cvm_version)"' "$ENGINE_PINS")" || return 1
  printf '%s sev_snp %s\n' "$GATEWAY_CONFIG" "$gateway"
  [[ -z "$engines" ]] || printf '%s\n' "$engines"
}
DEPLOYMENTS="$(list_deployments)" || die "could not list the pinned deployments"
deployments() {
  printf '%s\n' "$DEPLOYMENTS"
}

check_engine_set() {
  local listed committed
  listed="$(jq -r '[.models[][].config] | sort | .[]' "$ENGINE_PINS")" || die "could not read $ENGINE_PINS"
  committed="$(find deploy/engine -mindepth 3 -maxdepth 3 -name tinfoil-config.yml | LC_ALL=C sort)"
  [[ "$(LC_ALL=C sort <<<"$listed")" == "$committed" ]] ||
    die "$ENGINE_PINS lists $(wc -w <<<"$listed") engine configs, but deploy/engine/ holds $(wc -w <<<"$committed")"
}

# Where a release's files and a deployment's image live under DIR.
release_dir() { printf '%s/cvm/v%s' "$dir" "$tag"; }
manifest_path() { printf '%s/tinfoil-inference-v%s-manifest.json' "$(release_dir)" "$version"; }
checksums_path() { printf '%s/tinfoil-inference-v%s-checksums.sha256' "$(release_dir)" "$tag"; }
cvmc_path() { printf '%s/cvmc-v%s' "$(release_dir)" "$tag"; }
image_path() { printf '%s/tinfoil-%s-v%s.igvm' "$(release_dir)" "${1/sev_snp/snp}" "$version"; }
cli_archive() { printf '%s/tinfoil-cli_%s_linux_amd64.tar.gz' "$dir" "$TINFOIL_CLI_VERSION"; }

# Download URL to OUT, through the build-input mirror proxy when HOST_FETCH
# names its `/http/` (docs/contributing/build-input-mirror.md), asked for the
# URL pinned to SHA256 when one is given: the proxy publishes only content
# that matches a pin. Nothing is trusted for where it came from: every file
# is held to its pin and its attestation before anything uses it.
get() {
  local url="${1//+/%2B}" out="$2" sha256="${3:-}"
  [[ -s "$out" ]] && return 0
  curl -fsSL --retry 3 -A curl/8 -o "$out" "$(through_mirror "$url" "$sha256")"
}

# Ask the proxy for URL pinned to SHA256 for nothing but to publish it: a
# file whose pin is known only once it is downloaded and attested.
publish() {
  local url="${1//+/%2B}" sha256="$2"
  [[ -n "${HOST_FETCH:-}" ]] || return 0
  curl -fsSL --retry 3 -A curl/8 -o /dev/null "$(through_mirror "$url" "$sha256")"
}

through_mirror() {
  local url="$1" sha256="$2"
  if [[ -n "${HOST_FETCH:-}" && -n "$sha256" ]]; then
    printf '%ssha256:%s/%s' "$HOST_FETCH" "$sha256" "$url"
  else
    printf '%s%s' "${HOST_FETCH:-}" "$url"
  fi
}

checksum_of() {
  local file="$1" expected
  expected="$(awk -v name="./$(basename "$file")" '$2 == name { print $1 }' "$(checksums_path)")"
  [[ -n "$expected" ]] || die "$(basename "$file") is not in the release's checksums"
  printf '%s' "$expected"
}

# The hash checks, run by both commands: `compare` re-runs them before it runs
# anything, so it holds to the same files `fetch` verified.
verify_hashes() {
  local config tee raw
  [[ "$(sha256 "$(cli_archive)")" == "$TINFOIL_CLI_SHA256" ]] ||
    die "the CLI archive is not the pinned tinfoil-cli v$TINFOIL_CLI_VERSION"
  while read -r config tee raw; do
    split_release "$raw"
    [[ "$(sha256 "$(manifest_path)")" == "$pin" ]] ||
      die "$(basename "$(manifest_path)") does not hash to the pin $raw names"
    [[ "$(sha256 "$(cvmc_path)")" == "$(checksum_of "$(cvmc_path)")" ]] ||
      die "$(basename "$(cvmc_path)") is not the file the release's checksums record"
    [[ "$(sha256 "$(image_path "$tee")")" == "$(jq -er ".igvm.${tee/sev_snp/snp}" "$(manifest_path)")" ]] ||
      die "$(basename "$(image_path "$tee")") is not the image release $version records"
    [[ "$(sha256 "$(image_path "$tee").manifest.json")" == "$(checksum_of "$(image_path "$tee").manifest.json")" ]] ||
      die "$(basename "$(image_path "$tee")").manifest.json is not the file the release's checksums record"
  done < <(deployments)
}

# Run a provider binary with nothing of ours in its environment: no token,
# whatever the caller exported, and a home of its own.
provider() {
  mkdir -p "$dir/home"
  env -i PATH=/usr/bin:/bin HOME="$dir/home" "$@"
}

attest() {
  local file="$1" repo="$2" ref="$3"
  gh attestation verify "$file" -R "$repo" \
    --signer-workflow "$repo/.github/workflows/release.yml" \
    --source-ref "$ref" \
    --deny-self-hosted-runners > /dev/null
  echo "attested: $(basename "$file") ($repo@$ref)"
}

fetch() {
  local config tee raw file
  mkdir -p "$dir"
  check_engine_set

  get "https://github.com/$CLI_REPO/releases/download/v$TINFOIL_CLI_VERSION/$(basename "$(cli_archive)")" "$(cli_archive)" "$TINFOIL_CLI_SHA256"
  attest "$(cli_archive)" "$CLI_REPO" "refs/tags/v$TINFOIL_CLI_VERSION"

  # Each file pinned by one already held: the manifest by the deployment's
  # pin, the image by the manifest, the rest by the release's checksums,
  # which have no pin of their own and are vouched for by their attestation.
  local checksums
  while read -r config tee raw; do
    split_release "$raw"
    mkdir -p "$(release_dir)"
    get "https://github.com/$CVM_REPO/releases/download/v$tag/$(basename "$(manifest_path)")" "$(manifest_path)" "$pin"
    checksums="https://github.com/$CVM_REPO/releases/download/v$tag/$(basename "$(checksums_path)")"
    get "$checksums" "$(checksums_path)"
    attest "$(checksums_path)" "$CVM_REPO" "refs/tags/v$tag"
    publish "$checksums" "$(sha256 "$(checksums_path)")"
    get "https://images.tinfoil.sh/cvm/$(basename "$(cvmc_path)")" "$(cvmc_path)" "$(checksum_of "$(cvmc_path)")"
    get "https://images.tinfoil.sh/cvm/$(basename "$(image_path "$tee")")" "$(image_path "$tee")" \
      "$(jq -er ".igvm.${tee/sev_snp/snp}" "$(manifest_path)")"
    get "https://images.tinfoil.sh/cvm/$(basename "$(image_path "$tee")").manifest.json" "$(image_path "$tee").manifest.json" \
      "$(checksum_of "$(image_path "$tee").manifest.json")"
  done < <(deployments)

  verify_hashes

  # Each file once, whichever deployments share it.
  while read -r config tee raw; do
    split_release "$raw"
    for file in "$(manifest_path)" "$(checksums_path)" "$(cvmc_path)" "$(image_path "$tee")"; do
      printf '%s %s\n' "$file" "refs/tags/v$tag"
    done
  done < <(deployments) | LC_ALL=C sort -u | while read -r file ref; do
    attest "$file" "$CVM_REPO" "$ref"
  done
  echo "Every provider file is pinned and attested."
}

fail=0
check() {
  local what="$1" expected="$2" actual="$3"
  # An absent field reads as "null" on both sides; every expected value must
  # exist, or the comparison asserts nothing.
  if [[ -z "$expected" || "$expected" == "null" || "$expected" != "$actual" ]]; then
    echo "::error::$what: we record '$expected', the provider says '$actual'"
    fail=1
  else
    echo "  ok  $what"
  fi
}

compare() {
  local config tee raw json digest stated measured platform field value record image_manifest manifest
  check_engine_set
  verify_hashes

  # The server enclave the cli is built against is the one the manifest
  # records.
  check "releases/trust/server-enclave.json is artifact-manifest.json's enclave" \
    "$(jq -cS '.enclave' artifact-manifest.json)" \
    "$(jq -cS 'del(.schema_version)' releases/trust/server-enclave.json)"

  mkdir -p "$dir/cli" "$dir/measured"
  tar -xzf "$(cli_archive)" -C "$dir/cli" tinfoil
  local cli="$dir/cli/tinfoil"
  while read -r config tee raw; do
    split_release "$raw"
    chmod +x "$(cvmc_path)"
  done < <(deployments)

  local n=0
  while read -r config tee raw; do
    n=$((n + 1))
    split_release "$raw"
    echo "── $config ($tee, cvm-version $raw)"
    if [[ "$config" == "$GATEWAY_CONFIG" ]]; then
      record="$(jq -c '.enclave | {cvm_version, igvm_sha256} + .sev_snp' artifact-manifest.json)"
    else
      record="$(jq -c --arg config "$config" \
        '.models[][] | select(.config == $config) | {cvm_version, config_sha256} + .pin.platform[]' "$ENGINE_PINS")"
    fi
    field() { jq -r ".$1" <<<"$record"; }

    # The config as the platform measures it.
    json="$dir/measured/$n.json"
    provider "$cli" container config "$config" > "$json" 2> "$dir/measured/$n.digest" ||
      die "the provider's CLI refuses $config: $(cat "$dir/measured/$n.digest")"
    digest="$(sha256 "$json")"
    check "the CLI's digest is the SHA-256 of the JSON it prints" \
      "$digest" "$(sed -n 's/^sha256://p' "$dir/measured/$n.digest")"
    check "cvm-version (the provider's reading of the config)" "$(field cvm_version)" "$(jq -r '."cvm-version"' "$json")"
    [[ "$config" == "$GATEWAY_CONFIG" ]] || check "config_sha256 (the measured config)" "$(field config_sha256)" "$digest"

    # The image as the platform measures it, and as it says it does.
    image="$(image_path "$tee")"
    manifest="$(manifest_path)"
    image_manifest="$image.manifest.json"
    measured="$(provider "$(cvmc_path)" measure "$image")" || die "cvmc measure refuses $(basename "$image")"
    platform="$(sed -n 's/^platform: //p' <<<"$measured")"
    check "image platform (cvmc measure)" "${tee/sev_snp/sev-snp}" "$platform"
    case "$tee" in
      sev_snp)
        value="$(sed -n 's/^expected_snp_measurement: //p' <<<"$measured")"
        check "launch digest (cvmc measure)" "$(field measurement)" "$value"
        check "launch digest (release manifest)" "$(field measurement)" "$(jq -r '.igvm.snp_launch.measurement' "$manifest")"
        check "launch digest (image manifest)" "$(field measurement)" "$(jq -r '.launch.measurement' "$image_manifest")"
        check "guest policy (image manifest)" "$(field guest_policy)" "$(jq -r '.launch.policy' "$image_manifest")"
        check "HOST_DATA (the measured config)" "$(field host_data)" "$digest"
        # The image is launched without an ID block, which the client
        # refuses: the provider must state none.
        check "ID key digest (image manifest)" "$ZERO48" "$(jq -r '.launch.id_key_digest' "$image_manifest")"
        [[ "$config" != "$GATEWAY_CONFIG" ]] || check "IGVM image" "$(field igvm_sha256)" "$(sha256 "$image")"
        ;;
      tdx)
        value="$(sed -n 's/^expected_mrtd: //p' <<<"$measured")"
        check "MRTD (cvmc measure)" "$(field mrtd)" "$value"
        check "MRTD (release manifest)" "$(field mrtd)" "$(jq -r '.igvm.tdx_launch.mrtd' "$manifest")"
        check "MRTD (image manifest)" "$(field mrtd)" "$(jq -r '.launch.mrtd' "$image_manifest")"
        check "MRCONFIGID (the measured config, then 16 zero bytes)" "$(field mrconfigid)" "$digest$ZERO16"
        # The image extends no runtime register; the client requires all
        # four zero.
        for rtmr in rtmr0 rtmr1 rtmr2 rtmr3; do
          check "$rtmr (release manifest)" "$ZERO48" "$(jq -r ".igvm.tdx_launch.$rtmr" "$manifest")"
          check "$rtmr (image manifest)" "$ZERO48" "$(jq -r ".launch.$rtmr" "$image_manifest")"
        done
        ;;
      *) die "$config: a pin for $tee, which this cross-check does not know" ;;
    esac
  done < <(deployments)

  if [[ "$fail" -ne 0 ]]; then
    die "The recorded enclave identities disagree with the provider's own measurement."
  fi
  echo "All $n deployments match the provider's own measurement."
}

"$command"
