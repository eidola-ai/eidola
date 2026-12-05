#!/usr/bin/env bash
# The Qwen4 session on one B200: the released checkpoint checked whole on the
# GPU and served at the reference stack's workloads
# (`scripts/qwen4_workloads.json`).
#
#   qwen4_perf_session.sh [step ...]     (no argument: every step, in order)
#   DRY_RUN=1 qwen4_perf_session.sh      print every command, run none
#
#   steps: facts setup build kernels_build kernels fetch tokens device_suites
#          whole_compare whole_health whole_generate serve_b serve_b_mtp
#          serve_c serve_c_mtp summary
#   named only: pinned serve_depths serve_b_eager serve_profile qwen4_bench
#
# - `fetch`, `tokens`, `pinned`: the model crate's golden/qwen4/full_session.sh
#   on this machine: the checkpoint into $CHECKPOINT (every file hashed against
#   its recorded upstream SHA-256 as it arrives), the health check's token
#   sequences, and (named only: the reference on the CPU, hours) the pinned
#   golden of the passage, both into $CHECKPOINT/golden. That session's
#   markers and logs stay under $WORK/golden-out, its logs copied into
#   $OUT/golden. `fetch` is never marked: on a fresh machine it fetches again,
#   on this one the model crate's session skips it by its own marker;
# - `device_suites`: the exact profile's scenarios against the reference
#   executor (`tests/qwen4_tiny.rs`) and the fast profile's invariance
#   (`tests/qwen4_fast.rs`), each eagerly and with uniform decode steps on
#   their rungs, launched directly and replayed from graphs;
# - `whole_compare`, `whole_health`, `whole_generate`
#   (`examples/qwen4_whole.rs`, every checkpoint file checked against its
#   recorded hash first, decode steps by $WHOLE_PATH, by default replayed):
#   the exact profile equal to the model crate's forward on the CPU at every
#   position of the 2,600-token passage and the drafter equal to the reference
#   executor's, the fast profile's distance from the exact one; the health
#   check in both profiles; greedy tokens equal at draft widths 0 to 3:
#   $OUT/whole/<phase>.json;
# - the serving steps (`examples/qwen4_serve_bench.rs`, the CUDA executor, the
#   fast profile, graphs on, chunks of 256 prefill positions) at concurrency
#   $CONCURRENCY (by default 1, 64, 128 and 256): `serve_b`, `serve_b_mtp`
#   workload B (1,024 in, 256 out, greedy) undrafted and drafting
#   $MTP_DEPTH (by default 3); `serve_c`, `serve_c_mtp` workload C (7-turn
#   conversations, each turn 1,760 tokens past the last, 256 out, temperature
#   1, top-p 0.95, top-k 20): $OUT/serve_*.jsonl, a line a concurrency;
# - `serve_depths` (named only): B and C at concurrency 64 drafting 1 and 2;
# - `serve_b_eager` (named only): workload B drafting three, graphs off;
# - `serve_profile` (named only): Nsight Systems over workload B at
#   concurrency 1 and 64 drafting three: $OUT/nsys;
# - `qwen4_bench` (named only): as in qwen4_probe_session.sh.
#
# PROMPTS, when set, names the reference runs' tokenised prompts (`{"b": [...],
# "conversations": [...]}`); without it the prompts are seeded random ids, on
# which drafts are rarely accepted.
#
# The machine: one B200, at least 200 GB of RAM (the checkpoint mapped and the
# CPU forward's logits) and 300 GB of disk (the checkpoint's 60 GB, the
# Docker images and the builds). Expected (estimates): build 25 to 35
# minutes; kernels_build 20 to 40; fetch 15 to 30; device_suites 10;
# whole_compare 20 to 40 (the CPU forward of the passage, two walks of it, the
# drafter beside the reference executor); whole_health 10; whole_generate 15;
# each serving step a checkpoint load (2 to 4 minutes) and 5 to 15 minutes of
# traffic. WORK defaults to ~/eidola-qwen4; see qwen_session_lib.sh.
WORK="${WORK:-$HOME/eidola-qwen4}"
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/qwen_session_lib.sh"

CHECKPOINT="${CHECKPOINT:-$WORK/checkpoint}"
PROMPTS="${PROMPTS:-}"
CONCURRENCY="${CONCURRENCY:-1,64,128,256}"
MTP_DEPTH="${MTP_DEPTH:-3}"
WHOLE_PATH="${WHOLE_PATH:-replay}"
GOLDEN="$REPO/crates/eidola-engine-model/golden/qwen4/full_session.sh"
HASHES="$REPO/crates/eidola-engine-model/golden/qwen4/upstream-sha256.json"
export CHECKPOINT PROMPTS CONCURRENCY MTP_DEPTH WHOLE_PATH GOLDEN HASHES

# golden <steps...>: the model crate's session on this machine, its logs kept.
golden() {
    x env WORK="$WORK/golden-work" CKPT="$CHECKPOINT" OUT="$WORK/golden-out" DEVICE=cuda \
        DRY_RUN="$DRY_RUN" bash "$GOLDEN" "$@"
    mkdir -p "$OUT/golden"
    [ -n "$DRY_RUN" ] || cp -r "$WORK/golden-out/logs" "$OUT/golden/" 2>/dev/null || true
}

fetch() { golden setup fetch; }
tokens() { golden setup tokens; }
pinned() { golden setup pinned; }

device_suites() { device_tests qwen4_tiny qwen4_fast; }

# whole <phase>: the whole-model checks' phase.
whole() {
    [ -n "$DRY_RUN" ] || [ -f "$CHECKPOINT/golden/health-tokens.safetensors" ] ||
        die "no health-tokens.safetensors in $CHECKPOINT/golden (the fetch and tokens steps)"
    (cd "$REPO" && x cargo run --release --locked -p eidola-engine-cuda --example qwen4_whole -- \
        "$1" "$KERNELS" "$CHECKPOINT" "$OUT/whole" --hashes "$HASHES" --path "$WHOLE_PATH")
}
whole_compare() { whole compare; }
whole_health() { whole health; }
whole_generate() { whole generate; }

qwen4_bench() {
    if [ -n "$DRY_RUN" ]; then
        (cd "$REPO" && x cargo run --release --locked -p eidola-engine-cuda --example qwen4_kernel_bench -- "$KERNELS")
        return 0
    fi
    (cd "$REPO" && cargo run --release --locked -p eidola-engine-cuda --example qwen4_kernel_bench -- \
        "$KERNELS") | tee "$OUT/qwen4_bench.txt"
    grep '^{' "$OUT/qwen4_bench.txt" > "$OUT/qwen4_bench.jsonl" || die "the bench printed no measurement"
}

# serve <name> <workload> <draft> <graphs> [concurrency, by default $CONCURRENCY]
serve() {
    [ -n "$DRY_RUN" ] || [ -f "$CHECKPOINT/config.json" ] ||
        die "no checkpoint in $CHECKPOINT (the fetch step)"
    local args=(--executor cuda --draft "$3" --graphs "$4" --profile fast --concurrency "${5:-$CONCURRENCY}")
    [ -z "$PROMPTS" ] || args+=(--prompts "$PROMPTS")
    (cd "$REPO" && x cargo run --release --locked -p eidola-engine-cuda --example qwen4_serve_bench -- \
        "$KERNELS" "$CHECKPOINT" "$OUT/$1.jsonl" "$2" "${args[@]}")
    [ -n "$DRY_RUN" ] || [ -s "$OUT/$1.jsonl" ] || die "$1 wrote no measurement"
}

serve_b() { serve serve_b B 0 on; }
serve_b_mtp() { serve serve_b_mtp B "$MTP_DEPTH" on; }
serve_c() { serve serve_c C 0 on; }
serve_c_mtp() { serve serve_c_mtp C "$MTP_DEPTH" on; }
serve_depths() {
    for d in 1 2; do
        serve "serve_b_d$d" B "$d" on 64
        serve "serve_c_d$d" C "$d" on 64
    done
}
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
main "facts setup build kernels_build kernels fetch tokens device_suites whole_compare whole_health whole_generate serve_b serve_b_mtp serve_c serve_c_mtp summary" \
    "pinned serve_depths serve_b_eager serve_profile qwen4_bench" "$@"
