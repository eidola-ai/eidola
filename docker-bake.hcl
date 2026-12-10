variable "SOURCE_DATE_EPOCH" {
  default = "0"
}

variable "REGISTRY" {
  default = ""
}

# Comma-separated list of tags (env vars are strings, so we split in HCL)
variable "TAGS" {
  default = "dev"
}

# Registry namespace (e.g. ghcr.io/<owner>) for the shared BuildKit layer cache.
# Empty (the default, and what local builds use) disables the cache entirely.
# CI sets it only for the promotion PR; every push (v* release tags and main)
# leaves it empty, so the attested artifacts compile clean and the main push
# fetches every input a tag will read from the build-input mirror. The dev and
# ci-* variant of each image share one ref per image
# (eidola-buildcache:{server,cli,cli-arm64,billing,postgres,engine-kernels,server-engine}).
# See .github/workflows/artifacts.yml.
variable "CACHE_REGISTRY" {
  default = ""
}

# The prefix of every Containerfile URL `ADD` (`${FETCH}https://…`). Empty
# (the default) fetches each from its host; CI sets it to the build-input
# mirror proxy's `http://127.0.0.1:<port>/http/` (docs/contributing/build-input-mirror.md).
# The ADDs' checksums hold either way, and the images do not depend on it.
variable "FETCH" {
  default = ""
}

# The build-input mirror proxy's crates.io registry, which the images' crate
# fetches go through when set (oci/cargo-fetch.sh); CI sets it to
# `http://127.0.0.1:<port>/crates/`. Empty (the default), cargo fetches from
# crates.io. The images are identical either way.
variable "CRATES" {
  default = ""
}

# Where the `mobile-bundle` target writes the bundle's files.
variable "MOBILE_BUNDLE_OUT" {
  default = "mobile/build/bundle-release"
}

# Cargo profile: "release" for reproducible builds, "docker-dev" for fast iteration
variable "CARGO_PROFILE" {
  default = "release"
}

# ── Base target: shared settings applied to all images ─────────────────────────

target "_common" {
  platforms = ["linux/amd64"]
  args = {
    SOURCE_DATE_EPOCH = "${SOURCE_DATE_EPOCH}"
    CARGO_PROFILE     = "${CARGO_PROFILE}"
    FETCH             = "${FETCH}"
    CRATES            = "${CRATES}"
  }
  # Disable default inline provenance (contains non-deterministic metadata
  # like builder ID and timestamps that break cross-environment reproducibility).
  # An empty attest list is not enough — buildx still injects mode=min,inline-only
  # provenance unless explicitly disabled.
  attest = ["type=provenance,disabled=true"]
}

# ── Per-image cache bases ──────────────────────────────────────────────────────
# Inherited by both the dev and ci-* variant of each image so they share one
# registry cache ref. `ignore-error=true` keeps cache export non-fatal when the
# run lacks registry write creds (e.g. a fork PR's read-only token). When
# CACHE_REGISTRY is empty (local builds, every push) both lists are empty —
# no cache import or export.

target "_cache_server" {
  cache-from = CACHE_REGISTRY != "" ? ["type=registry,ref=${CACHE_REGISTRY}/eidola-buildcache:server"] : []
  cache-to   = CACHE_REGISTRY != "" ? ["type=registry,ref=${CACHE_REGISTRY}/eidola-buildcache:server,mode=max,image-manifest=true,oci-mediatypes=true,ignore-error=true"] : []
}

target "_cache_cli" {
  cache-from = CACHE_REGISTRY != "" ? ["type=registry,ref=${CACHE_REGISTRY}/eidola-buildcache:cli"] : []
  cache-to   = CACHE_REGISTRY != "" ? ["type=registry,ref=${CACHE_REGISTRY}/eidola-buildcache:cli,mode=max,image-manifest=true,oci-mediatypes=true,ignore-error=true"] : []
}

target "_cache_cli_arm64" {
  cache-from = CACHE_REGISTRY != "" ? ["type=registry,ref=${CACHE_REGISTRY}/eidola-buildcache:cli-arm64"] : []
  cache-to   = CACHE_REGISTRY != "" ? ["type=registry,ref=${CACHE_REGISTRY}/eidola-buildcache:cli-arm64,mode=max,image-manifest=true,oci-mediatypes=true,ignore-error=true"] : []
}

target "_cache_billing" {
  cache-from = CACHE_REGISTRY != "" ? ["type=registry,ref=${CACHE_REGISTRY}/eidola-buildcache:billing"] : []
  cache-to   = CACHE_REGISTRY != "" ? ["type=registry,ref=${CACHE_REGISTRY}/eidola-buildcache:billing,mode=max,image-manifest=true,oci-mediatypes=true,ignore-error=true"] : []
}

target "_cache_server_accounts" {
  cache-from = CACHE_REGISTRY != "" ? ["type=registry,ref=${CACHE_REGISTRY}/eidola-buildcache:server-accounts"] : []
  cache-to   = CACHE_REGISTRY != "" ? ["type=registry,ref=${CACHE_REGISTRY}/eidola-buildcache:server-accounts,mode=max,image-manifest=true,oci-mediatypes=true,ignore-error=true"] : []
}

target "_cache_billing_worker" {
  cache-from = CACHE_REGISTRY != "" ? ["type=registry,ref=${CACHE_REGISTRY}/eidola-buildcache:billing-worker"] : []
  cache-to   = CACHE_REGISTRY != "" ? ["type=registry,ref=${CACHE_REGISTRY}/eidola-buildcache:billing-worker,mode=max,image-manifest=true,oci-mediatypes=true,ignore-error=true"] : []
}

target "_cache_postgres" {
  cache-from = CACHE_REGISTRY != "" ? ["type=registry,ref=${CACHE_REGISTRY}/eidola-buildcache:postgres"] : []
  cache-to   = CACHE_REGISTRY != "" ? ["type=registry,ref=${CACHE_REGISTRY}/eidola-buildcache:postgres,mode=max,image-manifest=true,oci-mediatypes=true,ignore-error=true"] : []
}

target "_cache_engine_kernels" {
  cache-from = CACHE_REGISTRY != "" ? ["type=registry,ref=${CACHE_REGISTRY}/eidola-buildcache:engine-kernels"] : []
  cache-to   = CACHE_REGISTRY != "" ? ["type=registry,ref=${CACHE_REGISTRY}/eidola-buildcache:engine-kernels,mode=max,image-manifest=true,oci-mediatypes=true,ignore-error=true"] : []
}

target "_cache_server_engine" {
  cache-from = CACHE_REGISTRY != "" ? ["type=registry,ref=${CACHE_REGISTRY}/eidola-buildcache:server-engine"] : []
  cache-to   = CACHE_REGISTRY != "" ? ["type=registry,ref=${CACHE_REGISTRY}/eidola-buildcache:server-engine,mode=max,image-manifest=true,oci-mediatypes=true,ignore-error=true"] : []
}

# ── Local dev targets ─────────────────────────────────────────────────────────
# Every target declares its own context and dockerfile. Bake also reads
# compose.yaml and merges a compose service into the target of the same name,
# but that coupling is by name only: a target leaning on it silently falls
# back to `./Dockerfile` the moment the service is renamed. compose.yaml's
# build sections stay for `docker compose build`; they are not this file's
# source of truth.
# For reproducible builds, use a docker-container builder with OCI output and
# --set '*.output=type=image,push=false,rewrite-timestamp=true,force-compression=true,oci-mediatypes=true'
# (the default docker driver does not support these options).

# Local CPU development: native architecture, no CUDA kernels or StageX
# cross build. Never published or included in the release artifact set.
target "local" {
  context = "."
  dockerfile = "oci/local/Containerfile"
  tags = ["eidola-local:dev"]
  args = { CARGO_PROFILE = "${CARGO_PROFILE}" }
  output = ["type=docker"]
}

# The `server` and `ci-server` targets build the gateway image
# (eidola-server-gateway). The target name is not cosmetic:
# scripts/artifact-manifest.sh records each target's digest under the
# manifest key `eidola-<target>`, and installed clients compare that key set,
# so renaming a target is a manifest artifact-set rotation (releases/README.md).
target "server" {
  inherits   = ["_common", "_cache_server"]
  context    = "."
  dockerfile = "oci/eidola-server-gateway/Containerfile"
  tags       = ["eidola-server-gateway:dev"]
}

# The CLI image (`eidola-cli`). Its one file, the static binary, is recorded on
# its own too from manifest schema 5 (`eidola-cli-linux-static-amd64`):
# scripts/artifact-manifest.sh extract-cli exports this target again as an OCI
# layout, refuses unless that is the image the build recorded, and takes the
# binary out of it — for the `ci-cli` build as well, which is the same image.
target "cli" {
  inherits   = ["_common", "_cache_cli"]
  context    = "."
  dockerfile = "oci/eidola-cli/Containerfile"
  tags       = ["eidola-cli:dev"]
}

# The static CLI for 64-bit ARM Linux, cross-compiled on an x86-64 builder
# (every build stage of its Containerfile runs on linux/amd64; only the final,
# empty image is linux/arm64). Not published and not a manifest row: the
# image exists to carry its one file, which scripts/artifact-manifest.sh
# extract-cli --arch arm64 takes out of it and records from manifest schema 5
# as `eidola-cli-linux-static-arm64`. The `cli` target, and the `eidola-cli`
# row that records it, stay a linux/amd64 image. Never pushed, so it has no
# `ci-` variant.
target "cli-arm64" {
  inherits   = ["_common", "_cache_cli_arm64"]
  platforms  = ["linux/arm64"]
  context    = "."
  dockerfile = "oci/eidola-cli-arm64/Containerfile"
  tags       = ["eidola-cli-arm64:dev"]
}

# The billing images, one static binary each, built and pushed like the
# gateway's image. They run outside the attested boundary and nothing here
# deploys them: their deployment configuration lives with the operator.
#
# `server-accounts` (`eidola-server-accounts`): the account API and the Stripe
# webhook receiver. `billing-worker` (`eidola-billing-worker`): the billing
# worker, and the private support commands. Recorded under the manifest keys
# `eidola-server-accounts` and `eidola-billing-worker` from the manifest schema
# that records them (scripts/artifact-manifest.sh, BILLING_SPLIT_SCHEMA).
target "server-accounts" {
  inherits   = ["_common", "_cache_server_accounts"]
  context    = "."
  dockerfile = "oci/eidola-server-accounts/Containerfile"
  tags       = ["eidola-server-accounts:dev"]
}

target "billing-worker" {
  inherits   = ["_common", "_cache_billing_worker"]
  context    = "."
  dockerfile = "oci/eidola-billing-worker/Containerfile"
  tags       = ["eidola-billing-worker:dev"]
}

# `billing` (`eidola-billing`): both billing binaries in one image, recorded
# under the manifest key `eidola-billing` by the schemas before the split
# (BILLING_IMAGE_SCHEMA up to BILLING_SPLIT_SCHEMA), and built only while the
# emitted schema records it.
target "billing" {
  inherits   = ["_common", "_cache_billing"]
  context    = "."
  dockerfile = "oci/eidola-billing/Containerfile"
  tags       = ["eidola-billing:dev"]
}

# The mobile app bundle, built by the same StageX toolchain for
# wasm32-unknown-unknown (every build stage of its Containerfile runs on
# linux/amd64). Its output is the bundle's files, not an image: the image is
# empty but for them and never pushed, so the target exports a directory
# (MOBILE_BUNDLE_OUT; mobile/build-bundle-release.sh passes its own). It
# takes no registry layer cache: it is built from scratch wherever it is
# checked. Its profile is the `mobile` one, so CARGO_PROFILE does not reach
# it. No manifest row records an image digest for it; from manifest schema 6
# the `eidola-mobile-bundle` row records the files
# (scripts/artifact-manifest.sh build-mobile, MOBILE_ARTIFACT_SET_SCHEMA).
target "mobile-bundle" {
  inherits   = ["_common"]
  context    = "."
  dockerfile = "oci/eidola-mobile-bundle/Containerfile"
  output     = ["type=local,dest=${MOBILE_BUNDLE_OUT}"]
}

target "postgres" {
  inherits   = ["_common", "_cache_postgres"]
  context    = "."
  dockerfile = "oci/postgresql/Containerfile"
  tags       = ["eidola-postgres:dev"]
}

# The inference engine's GPU kernel images (Nix, CUDA toolkit), the input the
# node's image pins by digest. Not recorded in the manifest: the node's image
# carries every file of it.
target "engine-kernels" {
  inherits   = ["_common", "_cache_engine_kernels"]
  context    = "."
  dockerfile = "oci/eidola-engine-kernels/Containerfile"
  tags       = ["eidola-engine-kernels:dev"]
}

# The inference node (eidola-server-engine, CUDA executor). Recorded under
# the manifest key `eidola-server-engine` from the manifest schema that
# records it (scripts/artifact-manifest.sh, ENGINE_IMAGE_SCHEMA). The image
# is always the release profile, so CARGO_PROFILE does not reach it. Its
# Containerfile pins the kernel image by digest; here that input is the
# `engine-kernels` target built from this tree, and scripts/artifact-manifest.sh
# fails the build unless that target's digest is the pinned one, so an
# unpublished pin builds the same image a published one does.
target "server-engine" {
  inherits   = ["_common", "_cache_server_engine"]
  context    = "."
  dockerfile = "oci/eidola-server-engine/Containerfile"
  contexts   = { kernels = "target:engine-kernels" }
  tags       = ["eidola-server-engine:dev"]
}

target "shim" {
  inherits   = ["_common"]
  context    = "."
  dockerfile = "oci/tinfoil-shim-mock/Containerfile"
  tags       = ["tinfoil-shim-mock:dev"]
}

# Stripe CLI — pins the upstream image by digest so dependabot can propose
# updates via the Containerfile, rather than silently pulling :latest.
target "stripe-cli" {
  context    = "."
  dockerfile = "oci/stripe-cli/Containerfile"
  tags       = ["stripe-cli:dev"]
  attest     = []
}

group "default" {
  targets = ["server", "cli", "postgres", "shim"]
}

# ── CI targets (registry push) ────────────────────────────────────────────────
# These repeat context/dockerfile because they need a different output type
# (push to registry vs load to local daemon).

# Full reproducibility options require the docker-container driver
# (used by CI via setup-buildx-action).
target "_ci" {
  inherits = ["_common"]
  output   = ["type=image,push=true,rewrite-timestamp=true,force-compression=true,compression=gzip,oci-mediatypes=true"]
}

target "ci-server" {
  inherits   = ["_ci", "_cache_server"]
  context    = "."
  dockerfile = "oci/eidola-server-gateway/Containerfile"
  tags       = [for t in split(",", TAGS) : "${REGISTRY}/eidola-server-gateway:${t}"]
}

target "ci-cli" {
  inherits   = ["_ci", "_cache_cli"]
  context    = "."
  dockerfile = "oci/eidola-cli/Containerfile"
  tags       = [for t in split(",", TAGS) : "${REGISTRY}/eidola-cli:${t}"]
}

target "ci-billing" {
  inherits   = ["_ci", "_cache_billing"]
  context    = "."
  dockerfile = "oci/eidola-billing/Containerfile"
  tags       = [for t in split(",", TAGS) : "${REGISTRY}/eidola-billing:${t}"]
}

target "ci-server-accounts" {
  inherits   = ["_ci", "_cache_server_accounts"]
  context    = "."
  dockerfile = "oci/eidola-server-accounts/Containerfile"
  tags       = [for t in split(",", TAGS) : "${REGISTRY}/eidola-server-accounts:${t}"]
}

target "ci-billing-worker" {
  inherits   = ["_ci", "_cache_billing_worker"]
  context    = "."
  dockerfile = "oci/eidola-billing-worker/Containerfile"
  tags       = [for t in split(",", TAGS) : "${REGISTRY}/eidola-billing-worker:${t}"]
}

target "ci-postgres" {
  inherits   = ["_ci", "_cache_postgres"]
  context    = "."
  dockerfile = "oci/postgresql/Containerfile"
  tags       = [for t in split(",", TAGS) : "${REGISTRY}/eidola-postgres:${t}"]
}

target "ci-engine-kernels" {
  inherits   = ["_ci", "_cache_engine_kernels"]
  context    = "."
  dockerfile = "oci/eidola-engine-kernels/Containerfile"
  tags       = [for t in split(",", TAGS) : "${REGISTRY}/eidola-engine-kernels:${t}"]
}

target "ci-server-engine" {
  inherits   = ["_ci", "_cache_server_engine"]
  context    = "."
  dockerfile = "oci/eidola-server-engine/Containerfile"
  contexts   = { kernels = "target:ci-engine-kernels" }
  tags       = [for t in split(",", TAGS) : "${REGISTRY}/eidola-server-engine:${t}"]
}
