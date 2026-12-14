#!/usr/bin/env bash
# Run only after verifying the published files (cvm.py fetch). No token,
# Docker socket, host checkout or published outputs go into the builder.
set -Eeuo pipefail
scripts="$(cd "$(dirname "$0")" && pwd)"
work="$(cd "$1" && pwd)"
read -r tag commit < "$scripts/pin"
tag="${2:-$tag}"
commit="${3:-$commit}"
[[ "$tag" =~ ^v[0-9]+\.[0-9]+\.[0-9]+$ && "$commit" =~ ^[0-9a-f]{40}$ ]] || exit 1
src="$work/source"
git -c credential.helper= clone --quiet --no-local --depth 1 --branch "$tag" \
  "${CVM_REPOSITORY:-https://github.com/tinfoilsh/cvmimage.git}" "$src"
[[ "$(git -C "$src" rev-parse HEAD)" == "$commit" ]] || { echo "tag moved" >&2; exit 1; }
mkdir "$work/out"

docker build --platform linux/amd64 --iidfile "$work/builder" "$scripts"
image=$(< "$work/builder")
store=$(docker volume create)
home=$(docker volume create)
trap 'docker volume rm "$store" "$home" >/dev/null' EXIT
mounts=(-v "$store:/nix" -v "$home:/home/builder")
# The hosted runner and the container's builder can have different UIDs.
docker run --rm --platform linux/amd64 "${mounts[@]}" -v "$work/out:/out" \
  "$image" chown 1000:1000 /nix /home/builder /out
# Nix needs user namespaces inside the container. Keep its syscall filter
# except under Rosetta, which cannot load the x86_64 BPF program.
options=(--platform linux/amd64 -u builder "${mounts[@]}" -v "$src:/source:ro")
options+=(--security-opt seccomp=unconfined --security-opt systempaths=unconfined)
if [[ -n "${CVM_APPARMOR_PROFILE:-}" ]]; then
  options+=(--security-opt "apparmor=$CVM_APPARMOR_PROFILE")
fi
if [[ "$(uname -sm)" == "Darwin arm64" ]]; then
  options+=(-e "NIX_CONFIG=filter-syscalls = false")
fi
docker run --rm "${options[@]}" "$image" install-nix.sh
docker run --rm "${options[@]}" \
  -v "$scripts:/scripts:ro" -v "$work/out:/out" -e "CVM_TAG=$tag" -e "CVM_COMMIT=$commit" \
  -e "JOBS=${JOBS:-1}" -e "CORES=${CORES:-0}" "$image" bash -ec '
    /scripts/build.sh cvm-compiler shipping-image variants.gpu.shipping-image
    /scripts/release.sh
  '
