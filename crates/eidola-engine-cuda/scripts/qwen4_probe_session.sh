#!/usr/bin/env bash
# The first Qwen4 session on one B200: the kernels Qwen4 shares with Qwen3.8 at
# Qwen4's shapes, no checkpoint.
#
#   qwen4_probe_session.sh [step ...]     (no argument: every step, in order)
#   DRY_RUN=1 qwen4_probe_session.sh      print every command, run none
#
#   steps: facts setup build kernels_build kernels qwen4_bench summary
#
# - `kernels_build` builds the kernel set on this x86_64 machine (Docker, the
#   pinned Nix) and requires the committed manifest byte for byte;
# - `qwen4_bench`: copy bandwidth, the DeltaNet recurrence at Qwen4's heads
#   (decode, drafted and prefill rows), FA2 at head dimension 256 at Qwen4's
#   heads (1 to 256 rows, 1,024 to 8,192 keys), the cipher and the host copies
#   over the DeltaNet part of a state image (`examples/qwen4_kernel_bench.rs`),
#   as JSON lines in $OUT/qwen4_bench.jsonl.
#
# Expected on a fresh 20-vCPU box: setup and build 25 to 35 minutes,
# kernels_build 10 to 20 (first toolkit download), kernels a few minutes,
# qwen4_bench 5 to 10 (estimates). WORK defaults to ~/eidola-qwen4; see
# qwen_session_lib.sh for markers, resumption, DRY_RUN and the environment.
WORK="${WORK:-$HOME/eidola-qwen4}"
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/qwen_session_lib.sh"

qwen4_bench() {
    if [ -n "$DRY_RUN" ]; then
        (cd "$REPO" && x cargo run --release --locked -p eidola-engine-cuda --example qwen4_kernel_bench -- "$KERNELS")
        return 0
    fi
    (cd "$REPO" && cargo run --release --locked -p eidola-engine-cuda --example qwen4_kernel_bench -- \
        "$KERNELS") | tee "$OUT/qwen4_bench.txt"
    grep '^{' "$OUT/qwen4_bench.txt" > "$OUT/qwen4_bench.jsonl" || die "the bench printed no measurement"
}

main "facts setup build kernels_build kernels qwen4_bench summary" "" "$@"
