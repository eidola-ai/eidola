#!/usr/bin/env bash
# Runs the build-input mirror proxy (crates/eidola-input-mirror) around a CI
# job's BuildKit builds; see docs/contributing/build-input-mirror.md.
#
#   input-mirror.sh start   start the proxy in the background on
#                           127.0.0.1:$INPUT_MIRROR_PORT and wait until it
#                           answers
#   input-mirror.sh stop    stop it (pending uploads finish first) and check
#                           its record: any run fails if the proxy did not
#                           stop cleanly, a mirror-only run also on any miss
#
# The binary is built beforehand, in a step that holds no mirror credential
# (`cargo build --locked --release -p eidola-input-mirror`).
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
bin="${GITHUB_WORKSPACE:-.}/target/release/eidola-input-mirror"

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
  nohup "$dir/eidola-input-mirror" serve \
    --mode "$mode" \
    --port "$port" \
    --record "$dir/record.jsonl" \
    --work-dir "$dir/work" \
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
  if ! "$dir/eidola-input-mirror" check --record "$dir/record.jsonl"; then
    echo "::error::the input mirror record fails its check: the proxy did not run to a clean stop, or a mirror-only build fetched inputs the mirror does not hold (see above and the input-mirror record artifact)"
    exit 1
  fi
  exit "$failed"
}

case "${1:-}" in
  start) start ;;
  stop) stop ;;
  *)
    echo "usage: $0 start|stop" >&2
    exit 2
    ;;
esac
