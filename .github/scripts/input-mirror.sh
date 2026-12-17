#!/usr/bin/env bash
# Runs the build-input mirror proxy (crates/eidola-input-mirror) around a CI
# job's builds; see docs/contributing/build-input-mirror.md.
#
#   input-mirror.sh start       start the proxy in the background on
#                               127.0.0.1:$INPUT_MIRROR_PORT and wait until it
#                               answers
#   input-mirror.sh nix         make it Nix's substituter for the rest of the
#                               job, in place of cache.nixos.org (other
#                               configured substituters stay, after it)
#   input-mirror.sh nix-upload  upload what the job's Nix builds fetched
#                               themselves, when the proxy is read-write
#   input-mirror.sh stop        stop it (pending uploads finish first) and
#                               check its record: any run fails if the proxy
#                               did not stop cleanly, a mirror-only run also
#                               on any miss, and after `nix` if Nix asked the
#                               proxy for nothing
#
# The binary is built beforehand, in a step that holds no mirror credential:
# `cargo build --locked --release -p eidola-input-mirror`, or
# `nix build .#eidola-input-mirror` with INPUT_MIRROR_BIN naming the result.
#
# The mode follows the ref, unless INPUT_MIRROR_MODE names one:
#   - a v* tag:                 mirror-only (a release fetches nothing upstream)
#   - a push to main or next:   read-write  (MIRROR_S3_* from the mirror-write
#                               environment; without them, read-through)
#   - anything else:            read-through
#
# The record, the proxy's log and its pid live in $RUNNER_TEMP/input-mirror.
set -euo pipefail

port="${INPUT_MIRROR_PORT:-5055}"
dir="${RUNNER_TEMP:?}/input-mirror"
bin="${INPUT_MIRROR_BIN:-${GITHUB_WORKSPACE:-.}/target/release/eidola-input-mirror}"

mode() {
  if [[ -n "${INPUT_MIRROR_MODE:-}" ]]; then
    echo "$INPUT_MIRROR_MODE"
  elif [[ "${GITHUB_REF:-}" == refs/tags/v* ]]; then
    echo mirror-only
  elif [[ "${GITHUB_EVENT_NAME:-}" == "push" ]] &&
    [[ "${GITHUB_REF:-}" == "refs/heads/main" || "${GITHUB_REF:-}" == "refs/heads/next" ]]; then
    echo read-write
  else
    echo read-through
  fi
}

start() {
  local mode pid
  mode="$(mode)"
  mkdir -p "$dir"
  # The binary is copied out of the workspace so nothing a build does to
  # target/ can affect the running proxy or the check that reads its record.
  install -m 0755 "$bin" "$dir/eidola-input-mirror"
  # The SHA-256 each Containerfile fetch is pinned to, which BuildKit does
  # not send: the proxy publishes `/http/` content only when it matches a pin
  # (downloads on the runner name their own, `/http/sha256:<hex>/<url>`).
  python3 -I "${GITHUB_WORKSPACE:-.}/scripts/check-containerfile-fetch.py" \
    --pins "${GITHUB_WORKSPACE:-.}" >"$dir/pins"
  nohup "$dir/eidola-input-mirror" serve \
    --mode "$mode" \
    --port "$port" \
    --record "$dir/record.jsonl" \
    --work-dir "$dir/work" \
    --pins "$dir/pins" \
    >"$dir/proxy.log" 2>&1 &
  pid=$!
  echo "$pid" >"$dir/pid"
  for _ in $(seq 1 60); do
    if curl -fsS "http://127.0.0.1:${port}/-/health" >/dev/null 2>&1; then
      echo "input mirror: ${mode} on 127.0.0.1:${port} (pid ${pid})"
      cat "$dir/proxy.log"
      return 0
    fi
    if ! kill -0 "$pid" 2>/dev/null; then
      break
    fi
    sleep 1
  done
  cat "$dir/proxy.log" >&2
  echo "::error::the input mirror proxy did not start"
  exit 1
}

stop() {
  local pid failed
  if [[ ! -f "$dir/pid" ]]; then
    echo "::error::the input mirror proxy was not started"
    exit 1
  fi
  pid="$(cat "$dir/pid")"
  # A proxy that is gone before it is asked to stop died during the build,
  # and BuildKit pulled from docker.io unrecorded from then on: fatal. The
  # check below fails too, on a record without its clean-shutdown event.
  failed=0
  if kill -TERM "$pid" 2>/dev/null; then
    # Uploads finish before it exits; a layer can take a while.
    for _ in $(seq 1 900); do
      kill -0 "$pid" 2>/dev/null || break
      sleep 1
    done
    if kill -0 "$pid" 2>/dev/null; then
      echo "::error::the input mirror proxy did not stop within 15 minutes"
      kill -KILL "$pid" 2>/dev/null || true
      failed=1
    fi
  else
    echo "::error::the input mirror proxy exited before the build finished"
    failed=1
  fi
  echo "::group::input mirror log"
  cat "$dir/proxy.log"
  echo "::endgroup::"
  local check=(check --record "$dir/record.jsonl")
  if [[ -f "$dir/nix" ]]; then
    check+=(--nix)
  fi
  if ! "$dir/eidola-input-mirror" "${check[@]}"; then
    echo "::error::the input mirror record fails its check: the proxy did not run to a clean stop, a mirror-only build fetched inputs the mirror does not hold, or Nix did not substitute through it (see above and the input-mirror record artifact)"
    exit 1
  fi
  exit "$failed"
}

# The proxy as Nix's substituter, in place of cache.nixos.org, with every
# other configured substituter kept after it. `cachix use` (cachix-action)
# writes a whole `substituters` line, cache.nixos.org included, into the
# user's configuration, which overrides the system one and which a trusted
# client passes to the daemon with each connection; NIX_CONFIG overrides
# both, and later steps get it through GITHUB_ENV. The system configuration
# names the proxy too, for clients that send no substituters, and the daemon
# is restarted to read it. Whether the builds then substituted through the
# proxy is checked from its record at `stop`.
nix_substituter() {
  local proxy="http://127.0.0.1:${port}/nix" others="" substituter config delimiter effective
  echo "substituters = $proxy" | sudo tee -a /etc/nix/nix.conf >/dev/null
  case "$(uname -s)" in
    # Without systemd (Namespace's runners) Nix is installed single-user:
    # there is no daemon, and each nix command reads the file itself.
    Linux) if [ -d /run/systemd/system ]; then sudo systemctl restart nix-daemon.service; fi ;;
    Darwin) sudo launchctl kickstart -k system/org.nixos.nix-daemon ;;
    *)
      echo "::error::no way to restart the Nix daemon on $(uname -s)"
      exit 1
      ;;
  esac
  local up=0
  for _ in $(seq 1 30); do
    if nix store info >/dev/null 2>&1; then
      up=1
      break
    fi
    sleep 1
  done
  if [[ "$up" != 1 ]]; then
    echo "::error::the Nix daemon did not come back after its restart"
    exit 1
  fi
  for substituter in $(nix config show substituters); do
    case "${substituter%/}" in
      https://cache.nixos.org | "$proxy") ;;
      *) others+=" $substituter" ;;
    esac
  done
  config="substituters = ${proxy}${others}"
  if [[ -n "${NIX_CONFIG:-}" ]]; then
    config="${NIX_CONFIG}"$'\n'"${config}"
  fi
  export NIX_CONFIG="$config"
  delimiter="NIX_CONFIG_$(od -An -N16 -tx1 /dev/urandom | tr -d ' \n')"
  printf 'NIX_CONFIG<<%s\n%s\n%s\n' "$delimiter" "$config" "$delimiter" >>"${GITHUB_ENV:?}"
  effective="$(nix config show substituters)"
  echo "Nix substituters: $effective"
  if [[ "$effective" != "$proxy"* || " $effective " == *" https://cache.nixos.org"* ]]; then
    echo "::error::Nix's substituters are not the proxy's: $effective"
    exit 1
  fi
  touch "$dir/nix"
}

# Content-addressed paths the builds fetched rather than substituted
# (`eidola-input-mirror nix-uploads`), copied to the mirror through the
# proxy's /nix/upload/, which takes only what it can check.
nix_upload() {
  if ! head -n 1 "$dir/record.jsonl" | grep -q '"mode":"read-write"'; then
    echo "::warning::the input mirror proxy is not read-write; nothing uploaded"
    return 0
  fi
  nix path-info --all --json >"$dir/nix-path-info.json"
  nix flake archive --json --dry-run >"$dir/nix-flake-archive.json"
  "$dir/eidola-input-mirror" nix-uploads \
    --path-info "$dir/nix-path-info.json" \
    --flake-archive "$dir/nix-flake-archive.json" >"$dir/nix-uploads.txt"
  echo "uploading $(wc -l <"$dir/nix-uploads.txt" | tr -d ' ') store paths the builds fetched"
  if [[ -s "$dir/nix-uploads.txt" ]]; then
    xargs nix copy --to "http://127.0.0.1:${port}/nix/upload?compression=zstd" <"$dir/nix-uploads.txt"
  fi
}

case "${1:-}" in
  start) start ;;
  nix) nix_substituter ;;
  nix-upload) nix_upload ;;
  stop) stop ;;
  *)
    echo "usage: $0 start|nix|nix-upload|stop" >&2
    exit 2
    ;;
esac
