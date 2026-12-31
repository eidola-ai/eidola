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
# fetches every input a tag will read from the build-input mirror. See
# .github/workflows/artifacts.yml.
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

# ── Registry layer cache ──────────────────────────────────────────────────────
# One ref per image, which the dev and ci-* variants share. `ignore-error=true`
# keeps cache export non-fatal when the run lacks registry write creds (e.g. a
# fork PR's read-only token). When CACHE_REGISTRY is empty (local builds, every
# push) there is no cache import or export.

function "cache_from" {
  params = [image]
  result = CACHE_REGISTRY != "" ? ["type=registry,ref=${CACHE_REGISTRY}/eidola-buildcache:${image}"] : []
}

function "cache_to" {
  params = [image]
  result = CACHE_REGISTRY != "" ? ["type=registry,ref=${CACHE_REGISTRY}/eidola-buildcache:${image},mode=max,image-manifest=true,oci-mediatypes=true,ignore-error=true"] : []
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

# ── Images ────────────────────────────────────────────────────────────────────
# One target per image to load locally, `<target>`, and one to push to the
# registry, `ci-<target>`, whose output options make the push reproducible and
# need the docker-container driver. scripts/artifact-manifest.sh records each
# image's digest under the key releases/artifacts.json gives its target.
#
# - `server`: the gateway.
# - `cli`: the CLI. Its one file, the static binary, is recorded on its own too:
#   scripts/artifact-manifest.sh extract-cli exports this target again as an OCI
#   layout, refuses unless that is the image the build recorded, and takes the
#   binary out of it.
# - `server-accounts`: the account API and the Stripe webhook receiver.
# - `billing-worker`: the billing worker, and the private support commands.
#   These two run outside the attested boundary and nothing here deploys them:
#   their deployment configuration lives with the operator.
# - `engine-kernels`: the inference engine's GPU kernels (Nix, CUDA toolkit),
#   the input the node's image pins by digest. Not recorded in the manifest: the
#   node's image carries every file of it.
# - `server-engine`: the inference node (CUDA executor). Always the release
#   profile, so CARGO_PROFILE does not reach it. Its Containerfile pins the
#   kernel image by digest; here that input is the `engine-kernels` target built
#   from this tree, and scripts/artifact-manifest.sh fails the build unless that
#   target's digest is the pinned one, so an unpublished pin builds the same
#   image a published one does.
target "image" {
  matrix = {
    image = [
      { target = "server", name = "eidola-server-gateway", dir = "eidola-server-gateway" },
      { target = "cli", name = "eidola-cli", dir = "eidola-cli" },
      { target = "server-accounts", name = "eidola-server-accounts", dir = "eidola-server-accounts" },
      { target = "billing-worker", name = "eidola-billing-worker", dir = "eidola-billing-worker" },
      { target = "postgres", name = "eidola-postgres", dir = "postgresql" },
      { target = "engine-kernels", name = "eidola-engine-kernels", dir = "eidola-engine-kernels" },
      { target = "server-engine", name = "eidola-server-engine", dir = "eidola-server-engine" },
    ]
    prefix = ["", "ci-"]
  }
  name       = "${prefix}${image.target}"
  inherits   = ["_common"]
  context    = "."
  dockerfile = "oci/${image.dir}/Containerfile"
  contexts   = image.target == "server-engine" ? { kernels = "target:${prefix}engine-kernels" } : {}
  cache-from = cache_from(image.target)
  cache-to   = cache_to(image.target)
  tags       = prefix == "" ? ["${image.name}:dev"] : [for t in split(",", TAGS) : "${REGISTRY}/${image.name}:${t}"]
  output     = prefix == "" ? [] : ["type=image,push=true,rewrite-timestamp=true,force-compression=true,compression=gzip,oci-mediatypes=true"]
}

# The static CLI for 64-bit ARM Linux, cross-compiled on an x86-64 builder
# (every build stage of its Containerfile runs on linux/amd64; only the final,
# empty image is linux/arm64). Not published and not a manifest row: the
# image exists to carry its one file, which scripts/artifact-manifest.sh
# extract-cli --arch arm64 takes out of it and records as
# `eidola-cli-linux-static-arm64`. The `cli` target, and the `eidola-cli`
# row that records it, stay a linux/amd64 image. Never pushed, so it has no
# `ci-` variant.
target "cli-arm64" {
  inherits   = ["_common"]
  cache-from = cache_from("cli-arm64")
  cache-to   = cache_to("cli-arm64")
  platforms  = ["linux/arm64"]
  context    = "."
  dockerfile = "oci/eidola-cli-arm64/Containerfile"
  tags       = ["eidola-cli-arm64:dev"]
}

# The mobile app bundle, built by the same StageX toolchain for
# wasm32-unknown-unknown (every build stage of its Containerfile runs on
# linux/amd64). Its output is the bundle's files, not an image: the image is
# empty but for them and never pushed, so the target exports a directory
# (MOBILE_BUNDLE_OUT; mobile/build-bundle-release.sh passes its own). It
# takes no registry layer cache: it is built from scratch wherever it is
# checked. Its profile is the `mobile` one, so CARGO_PROFILE does not reach
# it. No manifest row records an image digest for it; the
# `eidola-mobile-bundle` row records the files
# (scripts/artifact-manifest.sh build-mobile).
target "mobile-bundle" {
  inherits   = ["_common"]
  context    = "."
  dockerfile = "oci/eidola-mobile-bundle/Containerfile"
  output     = ["type=local,dest=${MOBILE_BUNDLE_OUT}"]
}

# Stripe CLI — pins the upstream image by digest so dependabot can propose
# updates via the Containerfile, rather than silently pulling :latest.
target "stripe-cli" {
  context    = "."
  dockerfile = "oci/stripe-cli/Containerfile"
  tags       = ["stripe-cli:dev"]
  attest     = []
}
