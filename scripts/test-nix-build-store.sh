#!/usr/bin/env bash
# Tests scripts/nix-build-store.sh's exclusion between builds and collections,
# with a stub docker. Needs no Docker.
set -euo pipefail

lib="$(cd "$(dirname "$0")" && pwd)/nix-build-store.sh"
tmp="$(mktemp -d)"
trap 'rm -rf "$tmp"' EXIT
export XDG_CACHE_HOME="$tmp/cache" STUB="$tmp"
mkdir "$tmp/bin"
export PATH="$tmp/bin:$PATH"
# `docker ps` prints $STUB/users; `docker run` records itself and, while
# $STUB/hold exists, keeps running.
cat >"$tmp/bin/docker" <<'STUB_DOCKER'
#!/usr/bin/env bash
case $1 in
  ps) [[ ! -e $STUB/ps-fails ]] || exit 1; cat "$STUB/users" 2>/dev/null || true ;;
  run)
    echo run >>"$STUB/runs"
    while [[ -e $STUB/hold ]]; do sleep 0.05; done
    [[ ! -e $STUB/run-fails ]]
    ;;
esac
STUB_DOCKER
chmod +x "$tmp/bin/docker"
# shellcheck source=scripts/nix-build-store.sh
source "$lib"

fail() { echo "FAIL: $1" >&2; exit 1; }
runs() { if [[ -e $tmp/runs ]]; then wc -l <"$tmp/runs" | tr -d ' '; else echo 0; fi; }
await() { local i; for i in {1..200}; do [[ -e $1 ]] && return; sleep 0.05; done; fail "timed out waiting for $1"; }

(lock_nix_build_store v; prune_nix_build_store v i p) 2>/dev/null
[[ $(runs) == 1 ]] || fail "an idle volume is collected"

# Another build holds the volume: no collection.
(lock_nix_build_store v; touch "$tmp/held"; while [[ ! -e $tmp/release ]]; do sleep 0.05; done) &
await "$tmp/held"
out="$( (lock_nix_build_store v; prune_nix_build_store v i p) 2>&1)"
[[ $out == *"another build is using it"* && $(runs) == 1 ]] || fail "a volume in use is not collected: $out"
(lock_nix_build_store other; prune_nix_build_store other i p) 2>/dev/null
[[ $(runs) == 2 ]] || fail "volumes are locked separately"
touch "$tmp/release"; wait

# A build that starts during a collection waits for it to finish.
rm "$tmp/runs"; touch "$tmp/hold"
(lock_nix_build_store v; prune_nix_build_store v i p) 2>/dev/null &
await "$tmp/runs"
(lock_nix_build_store v; touch "$tmp/started") &
sleep 0.5
[[ ! -e $tmp/started ]] || fail "a build started during a collection"
rm "$tmp/hold"; await "$tmp/started"; wait

# Pruning never fails its caller, and releases the lock whatever happens.
echo abc >"$tmp/users"; rm "$tmp/runs"
out="$( (lock_nix_build_store v; prune_nix_build_store v i p) 2>&1)"
[[ $out == *"another container is using it"* && $(runs) == 0 ]] || fail "a container without a lock is respected: $out"
rm "$tmp/users"
for failure in ps-fails run-fails; do
  touch "$tmp/$failure"
  lock_nix_build_store v
  out="$tmp/err"; prune_nix_build_store v i p 2>"$out"
  grep -q "warning: could not prune v" "$out" || fail "$failure warns"
  (lock_nix_build_store v; _flock_nix_build_store LOCK_EX try) || fail "$failure leaves the volume locked"
  rm "$tmp/$failure"
done
echo "nix-build-store: all checks passed"
