# shellcheck shell=bash
# Sourced by the scripts that build in a Nix container whose store is a
# persistent Docker volume. Usage, around the build's `docker run`:
#
#   lock_nix_build_store VOLUME
#   docker run ... -v VOLUME:/nix ...
#   prune_nix_build_store VOLUME IMAGE PLATFORM
#
# Nix names a process's temporary roots by pid, and pids collide across
# containers, so a collection could take paths a concurrent build is using.
# Builds therefore hold a per-volume lock shared, and the collector holds it
# exclusively. The lock is on file descriptor 9 of the calling shell, so it
# also ends when that shell and its children do.

# flock(2) on fd 9, which outlives the python process: the lock belongs to the
# open file, which the calling shell keeps open. Exits 75 if it would block.
_flock_nix_build_store() {
  python3 -I -c '
import fcntl, sys
try:
    fcntl.flock(9, getattr(fcntl, sys.argv[1]) | (fcntl.LOCK_NB if sys.argv[2] == "try" else 0))
except BlockingIOError:
    sys.exit(75)
' "$1" "$2"
}

# Hold VOLUME for a build, waiting for a running collection to finish.
lock_nix_build_store() {
  local dir="${XDG_CACHE_HOME:-$HOME/.cache}/eidola/nix-build-stores"
  mkdir -p "$dir"
  exec 9>"$dir/$1.lock"
  _flock_nix_build_store LOCK_SH wait
}

# Collect VOLUME down to what the latest build needs, then release it.
#
# Each build registers what it produced as roots in a directory of its own
# under /nix/var/nix/gcroots/eidola, since builds can register at the same
# time. Only the newest directory is kept. Collecting with keep-outputs and
# keep-derivations then keeps everything needed to build its roots again
# (toolchains, fetched sources, dependency builds), and removes the rest.
#
# Pruning is housekeeping: it never fails the build that ran it, and it is
# skipped while another build uses the volume.
prune_nix_build_store() {
  _collect_nix_build_store "$@" || echo "warning: could not prune $1" >&2
  exec 9>&-
}

_collect_nix_build_store() {
  local volume="$1" image="$2" platform="$3" status=0 users

  _flock_nix_build_store LOCK_EX try || status=$?
  if [[ $status -eq 75 ]]; then
    echo "Not pruning $volume: another build is using it." >&2
    return 0
  elif [[ $status -ne 0 ]]; then
    return 1
  fi
  # A container can outlive the script that started it, and its lock.
  users="$(docker ps --quiet --filter "volume=$volume")" || return 1
  if [[ -n "$users" ]]; then
    echo "Not pruning $volume: another container is using it." >&2
    return 0
  fi

  echo "Pruning $volume..." >&2
  # shellcheck disable=SC2016 # expanded by the container's shell
  docker run --rm --platform "$platform" --network none \
    -v "$volume:/nix" "$image" sh -euc '
      # Without roots, everything the build needed would be collected.
      cd /nix/var/nix/gcroots/eidola
      latest="$(ls -t | head -n 1)"
      if [ -z "$latest" ] || [ -z "$(ls -A "$latest")" ]; then
        echo "no build roots registered" >&2
        exit 1
      fi
      for build in *; do
        [ "$build" = "$latest" ] || rm -rf "$build"
      done
      if ! nix-store --gc --option keep-outputs true --option keep-derivations true \
        >/tmp/gc.log 2>&1; then
        tail -n 20 /tmp/gc.log >&2
        exit 1
      fi
      tail -n 1 /tmp/gc.log >&2
    '
}
