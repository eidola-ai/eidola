#!/usr/bin/env bash
# Garbage-collect a persistent Nix store volume after a container build.
#
#   scripts/prune-nix-build-store.sh VOLUME IMAGE PLATFORM
#
# The build registers what it produced as roots under
# /nix/var/nix/gcroots/eidola. Collecting with keep-outputs and
# keep-derivations then keeps everything needed to build those roots again
# (toolchains, fetched sources, dependency builds), and removes the rest.
#
# Pruning is housekeeping: it never fails the build that ran it, and it is
# skipped while another container uses the volume. Nix names a process's
# temporary roots by pid, and pids collide across containers, so a collection
# could take paths a concurrent build is using.
set -euo pipefail

if [[ $# -ne 3 ]]; then
  echo "usage: $0 VOLUME IMAGE PLATFORM" >&2
  exit 2
fi
volume=$1
image=$2
platform=$3

if ! users="$(docker ps --quiet --filter "volume=$volume")"; then
  echo "warning: could not check whether $volume is in use; not pruning it" >&2
  exit 0
fi
if [[ -n "$users" ]]; then
  echo "Not pruning $volume: another container is using it." >&2
  exit 0
fi

echo "Pruning $volume..." >&2
# shellcheck disable=SC2016 # expanded by the container's shell
if ! docker run --rm --platform "$platform" --network none \
  -v "$volume:/nix" "$image" sh -euc '
    # Without roots, everything the build needed would be collected.
    if [ -z "$(ls -A /nix/var/nix/gcroots/eidola 2>/dev/null)" ]; then
      echo "no build roots registered" >&2
      exit 1
    fi
    if ! nix-store --gc --option keep-outputs true --option keep-derivations true \
      >/tmp/gc.log 2>&1; then
      tail -n 20 /tmp/gc.log >&2
      exit 1
    fi
    tail -n 1 /tmp/gc.log >&2
  '; then
  echo "warning: could not prune $volume" >&2
fi
