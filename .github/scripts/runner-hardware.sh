#!/usr/bin/env bash
# Records the runner's processor model, CPU count, memory and swap in the log
# and the job summary. Hosted runner pools mix processor generations whose
# speeds differ by up to about 2x, so a job's duration means little without
# the hardware it ran on.
set -euo pipefail

gib() { awk -v b="$1" 'BEGIN { printf "%.1f GiB", b / 1073741824 }'; }

case "$(uname -s)" in
Linux)
  cpu="$(lscpu | awk -F':[[:space:]]*' '/^Model name:/ && !seen { print $2; seen = 1 }')"
  cpus="$(nproc)"
  mem="$(gib "$(awk '/^MemTotal:/ { print $2 * 1024 }' /proc/meminfo)")"
  swap="$(gib "$(awk '/^SwapTotal:/ { print $2 * 1024 }' /proc/meminfo)")"
  ;;
Darwin)
  cpu="$(sysctl -n machdep.cpu.brand_string)"
  cpus="$(sysctl -n hw.ncpu)"
  mem="$(gib "$(sysctl -n hw.memsize)")"
  swap="$(sysctl -n vm.swapusage | sed -n 's/.*total = \([0-9.]*\)M.*/\1/p')"
  swap="$(gib "$(awk -v m="${swap:-0}" 'BEGIN { print m * 1048576 }')")"
  ;;
*)
  echo "runner-hardware: unsupported OS $(uname -s)" >&2
  exit 0
  ;;
esac

line="Runner: ${cpu:-unknown processor}, ${cpus} CPUs, ${mem} memory, ${swap} swap"
echo "$line"
if [ -n "${GITHUB_STEP_SUMMARY:-}" ]; then
  echo "$line" >> "$GITHUB_STEP_SUMMARY"
fi
