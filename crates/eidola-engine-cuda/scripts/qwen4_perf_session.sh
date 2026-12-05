#!/usr/bin/env bash
# The Qwen4 performance session on one B200: the released checkpoint served at
# the reference stack's workloads (`scripts/qwen4_workloads.json`).
#
#   qwen4_perf_session.sh [step ...]     (no argument: every step, in order)
#   DRY_RUN=1 qwen4_perf_session.sh      print every command, run none
#
#   steps: facts setup build kernels_build kernels fetch qwen4_bench serve_b
#          serve_b_mtp serve_c serve_c_mtp summary
#   named only: serve_b_eager serve_profile
#
# - `fetch`: the checkpoint by the model crate's golden/qwen4/full_session.sh
#   (every file hashed against its recorded upstream SHA-256 as it arrives)
#   into $CHECKPOINT; that session's markers and logs stay under
#   $WORK/golden-out, and its logs are copied into $OUT/golden. Never marked:
#   on a fresh machine it fetches again, on this one the model crate's session
#   skips it by its own marker;
# - `qwen4_bench`: as in qwen4_probe_session.sh;
# - the serving steps (`examples/qwen4_serve_bench.rs`, the CUDA executor, the
#   fast profile) prefill in chunks of 256 positions, the bench's default;
# - `serve_b`, `serve_b_mtp`: workload B (1,024 in, 256 out, greedy) at
#   concurrency 1 to 256, without drafts and with three, graphs on:
#   $OUT/serve_b*.jsonl;
# - `serve_c`, `serve_c_mtp`: workload C (7-turn conversations, each turn
#   1,760 tokens past the last, 256 out, temperature 1, top-p 0.95, top-k 20)
#   at concurrency 1 to 256: $OUT/serve_c*.jsonl;
# - `serve_b_eager` (named only): workload B with three drafts and graphs off,
#   the graphs' gain;
# - `serve_profile` (named only): Nsight Systems over workload B at
#   concurrency 1 and 64 with three drafts: $OUT/nsys.
#
# PROMPTS, when set, names the reference runs' tokenised prompts (`{"b": [...],
# "conversations": [...]}`); without it the prompts are seeded random ids, on
# which drafts are rarely accepted.
#
# Expected (estimates): build 25 to 35 minutes; fetch 15 to 30; each serving
# step a checkpoint load (2 to 4 minutes, graphs captured after it) and 5 to 20
# minutes of traffic. WORK defaults to ~/eidola-qwen4; see qwen_session_lib.sh.
WORK="${WORK:-$HOME/eidola-qwen4}"
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/qwen_session_lib.sh"

CHECKPOINT="${CHECKPOINT:-$WORK/checkpoint}"
PROMPTS="${PROMPTS:-}"
GOLDEN="$REPO/crates/eidola-engine-model/golden/qwen4/full_session.sh"
export CHECKPOINT PROMPTS GOLDEN

# golden <steps...>: the model crate's session on this machine, its logs kept.
golden() {
    x env WORK="$WORK/golden-work" CKPT="$CHECKPOINT" OUT="$WORK/golden-out" DEVICE=cuda \
        DRY_RUN="$DRY_RUN" bash "$GOLDEN" "$@"
    mkdir -p "$OUT/golden"
    [ -n "$DRY_RUN" ] || cp -r "$WORK/golden-out/logs" "$OUT/golden/" 2>/dev/null || true
}

fetch() { golden setup fetch; }

qwen4_bench() {
    if [ -n "$DRY_RUN" ]; then
        (cd "$REPO" && x cargo run --release --locked -p eidola-engine-cuda --example qwen4_kernel_bench -- "$KERNELS")
        return 0
    fi
    (cd "$REPO" && cargo run --release --locked -p eidola-engine-cuda --example qwen4_kernel_bench -- \
        "$KERNELS") | tee "$OUT/qwen4_bench.txt"
    grep '^{' "$OUT/qwen4_bench.txt" > "$OUT/qwen4_bench.jsonl" || die "the bench printed no measurement"
}

# serve <name> <workload> <draft> <graphs> [concurrency]
serve() {
    [ -n "$DRY_RUN" ] || [ -f "$CHECKPOINT/config.json" ] ||
        die "no checkpoint in $CHECKPOINT (the fetch step)"
    local args=(--executor cuda --draft "$3" --graphs "$4" --profile fast)
    [ -z "${5:-}" ] || args+=(--concurrency "$5")
    [ -z "$PROMPTS" ] || args+=(--prompts "$PROMPTS")
    (cd "$REPO" && x cargo run --release --locked -p eidola-engine-cuda --example qwen4_serve_bench -- \
        "$KERNELS" "$CHECKPOINT" "$OUT/$1.jsonl" "$2" "${args[@]}")
    [ -n "$DRY_RUN" ] || [ -s "$OUT/$1.jsonl" ] || die "$1 wrote no measurement"
}

serve_b() { serve serve_b B 0 on; }
serve_b_mtp() { serve serve_b_mtp B 3 on; }
serve_c() { serve serve_c C 0 on; }
serve_c_mtp() { serve serve_c_mtp C 3 on; }
serve_b_eager() { serve serve_b_eager B 3 off; }

serve_profile() {
    local nsys
    nsys="$(command -v nsys || ls /opt/nvidia/nsight-systems/*/bin/nsys 2>/dev/null | head -1 || true)"
    if [ -z "$nsys" ]; then
        x sudo apt-get install -y nsight-systems || die "no nsys, and nsight-systems did not install"
        nsys="$(command -v nsys || ls /opt/nvidia/nsight-systems/*/bin/nsys 2>/dev/null | head -1 || true)"
        [ -n "$nsys" ] || [ -n "$DRY_RUN" ] || die "nsight-systems installed no nsys"
        nsys="${nsys:-nsys}"
    fi
    mkdir -p "$OUT/nsys"
    local bin="$CARGO_TARGET_DIR/release/examples/qwen4_serve_bench"
    for c in 1 64; do
        x "$nsys" profile --trace cuda --cuda-graph-trace node -o "$OUT/nsys/serve_b_c$c" -f true \
            "$bin" "$KERNELS" "$CHECKPOINT" "$OUT/nsys/serve_b_c$c.jsonl" B \
            --executor cuda --draft 3 --graphs on --concurrency "$c"
    done
}

UNMARKED=" setup build kernels_build fetch summary "
main "facts setup build kernels_build kernels fetch qwen4_bench serve_b serve_b_mtp serve_c serve_c_mtp summary" \
    "serve_b_eager serve_profile" "$@"
