#!/usr/bin/env bash
# The whole of Muse Glimmer 1.5 on one B200: is the CUDA executor correct and reproducible
# on the released checkpoint, and so worth benchmarking?
#
#   muse_whole_session.sh [step ...]     (no argument: every step, in order)
#   DRY_RUN=1 muse_whole_session.sh      print every command, run none
#
#   steps: facts setup build kernels_build kernels muse_ops muse_tiny layers needle score
#          blocks reproduce pace muse_released muse_bench regressions verdict summary
#          collect
#   named only: serve_d0 serve_d3 serve_d7 serve_d15 serve_d0_split serve_d3_split
#          serve_d0_wide serve_steps serve_trace
#
# - `facts`: the card, and its power limit, which must be at least $POWER_FLOOR watts;
# - `muse_ops`: Muse's kernels against the model crate, and a row's attention bits however
#   it is cut;
# - `muse_tiny`: the executor on the fixture: the exact profile equals the reference step
#   for step, with a scan of the memory after each, and both profiles are reproducible;
# - `layers`, `needle`, `score`, `blocks`, `reproduce`, `pace`: the phases of
#   `examples/muse_whole.rs` on the released checkpoint. `pace` is not run on a model that
#   has not found the needle;
# - `muse_released`, `muse_bench`, `regressions`: two released layers from the reference's
#   own inputs, every kernel timed, and the executors that share changed code;
# - `verdict`: fails unless every step that proves the executor has passed. How far the
#   scores lie from the reference's is read from `score.json` afterwards;
# - `serve_d<K>`: `examples/muse_serve_bench.rs` over $LEVELS with K drafts a step; `_split`
#   splits the sliding windows at 512 keys, `_wide` takes steps of 4,096 tokens. Like
#   `pace`, not run on a model that has not found the needle. $ONLY_<step> names the levels
#   a step runs (default all);
# - `serve_steps`: the same with the draft width following the load, by $DRAFT_STEPS;
# - `serve_trace`: the levels of $TRACE_LEVELS under Nsight Systems, a process each
#   ($TRACES: `level:drafts`), every kernel of the replayed graphs its own row;
# - `collect` (never marked): the results in $OUT/results.json.
#
# Environment: EIDOLA_MUSE_DIR and EIDOLA_MUSE_DRAFTER_DIR, the two checkpoints;
# EIDOLA_MUSE_STEPS, the reference's states for `muse_released`; $INPUTS, a directory with
# `sequences.json`, `texts.json` and `needle.json` as the example reads them; $LEVELS and
# $TRACE_LEVELS, files of levels as `muse_serve_bench` reads them.
WORK="${WORK:-$HOME/eidola-muse}"
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/gpu_session_lib.sh"
UNMARKED="$UNMARKED facts verdict collect "
export POWER_FLOOR="${POWER_FLOOR:-950}" INPUTS="${INPUTS:-$WORK/inputs}"
export EIDOLA_MUSE_DIR="${EIDOLA_MUSE_DIR:-}" EIDOLA_MUSE_DRAFTER_DIR="${EIDOLA_MUSE_DRAFTER_DIR:-}"
export LEVELS="${LEVELS:-$INPUTS/levels.json}" TRACE_LEVELS="${TRACE_LEVELS:-$INPUTS/trace-levels.json}"
# Blocks of 16 positions: 256 conversations of 12,576 positions; their windows, and as much
# again for the windows the prefix cache keeps.
export BLOCKS="${BLOCKS:-210000}" WINDOW_BLOCKS="${WINDOW_BLOCKS:-65000}"
export DRAFT_STEPS="${DRAFT_STEPS:-default}"
export TRACES="${TRACES:-prefill:0 decode64:0 decode128:15}"
# The steps that must have passed before the executor may be benchmarked.
export PROOF="kernels muse_ops muse_tiny layers needle score blocks reproduce"

eval "shared_$(declare -f facts)"
facts() {
    shared_facts
    x nvidia-smi --query-gpu=power.limit,power.draw,clocks.sm,clocks_event_reasons.active --format=csv
    [ -n "$DRY_RUN" ] || powered
}

# Each of them, whichever fails.
muse_ops() {
    local rc=0
    device_test_named muse_ops kernels_equal_the_model_crate || rc=1
    device_test_named muse_ops every_bf16_value_quantises_to_the_references_code || rc=1
    device_test_named muse_ops fused_kernels_equal_the_reference_forms || rc=1
    device_test_named muse_ops attention_cuts_agree || rc=1
    return "$rc"
}
muse_tiny() { device_tests muse_tiny; }

# whole <phase> [option ...]: a phase on the released checkpoint.
whole() {
    local name="$1"; shift
    [ -n "$DRY_RUN" ] || [ -n "$EIDOLA_MUSE_DIR" ] || die "set EIDOLA_MUSE_DIR"
    (cd "$REPO" && x cargo run --release --locked -p eidola-engine-cuda --example muse_whole -- \
        "$name" --kernels "$KERNELS" --model "$EIDOLA_MUSE_DIR" --out "$OUT" "$@")
}
drafted() { whole "$@" --drafter "$EIDOLA_MUSE_DRAFTER_DIR"; }

layers() { whole layers --sequences "$INPUTS/sequences.json"; }
needle() { whole needle --needle "$INPUTS/needle.json" --max-len 40960; }
score() { whole score --sequences "$INPUTS/sequences.json"; }
blocks() { drafted blocks --texts "$INPUTS/texts.json"; }
reproduce() { drafted reproduce --sequences "$INPUTS/sequences.json"; }
pace() {
    [ -n "$DRY_RUN" ] || [ -e "$OUT/done/needle" ] || die "the needle was not found: no time means anything"
    [ -n "$DRY_RUN" ] || powered
    drafted pace --sequences "$INPUTS/sequences.json"
    [ -n "$DRY_RUN" ] || powered
}

# serve_one <step> <option ...>: the levels this step is given, as lines of
# $OUT/serve/<step>.jsonl. A level that was cut short fails the step and runs again with it;
# complete ones already there do not.
serve_one() {
    local step="$1" only; shift
    only="ONLY_$step"; only="${!only:-}"
    [ -n "$DRY_RUN" ] || [ -e "$OUT/done/needle" ] || die "the needle was not found: no time means anything"
    [ -n "$DRY_RUN" ] || powered
    mkdir -p "$OUT/serve"
    (cd "$REPO" && x cargo run --release --locked -p eidola-engine-cuda --example muse_serve_bench -- \
        --kernels "$KERNELS" --model "$EIDOLA_MUSE_DIR" --levels "$LEVELS" --out "$OUT/serve/$step.jsonl" \
        --drafter "$EIDOLA_MUSE_DRAFTER_DIR" --blocks "$BLOCKS" --window-blocks "$WINDOW_BLOCKS" \
        ${only:+--only "$only"} "$@")
    [ -n "$DRY_RUN" ] || powered
}
serve_d0() { serve_one serve_d0 --draft 0; }
serve_d3() { serve_one serve_d3 --draft 3; }
serve_d7() { serve_one serve_d7 --draft 7 --step-tokens 4096; }
serve_d15() { serve_one serve_d15 --draft 15 --step-tokens 4096; }
serve_d0_split() { serve_one serve_d0_split --draft 0 --window-split 512; }
serve_d3_split() { serve_one serve_d3_split --draft 3 --window-split 512; }
serve_d0_wide() { serve_one serve_d0_wide --draft 0 --step-tokens 4096; }
serve_steps() { serve_one serve_steps --draft-steps "$DRAFT_STEPS"; }
serve_trace() {
    local nsys t level drafts bin="$CARGO_TARGET_DIR/release/examples/muse_serve_bench"
    nsys="$(command -v nsys || ls /opt/nvidia/nsight-systems/*/bin/nsys 2>/dev/null | head -1 || true)"
    if [ -z "$nsys" ]; then
        as_root apt-get install -y nsight-systems || die "no nsys, and nsight-systems did not install"
        nsys="$(command -v nsys || ls /opt/nvidia/nsight-systems/*/bin/nsys 2>/dev/null | head -1 || true)"
        [ -n "$nsys" ] || [ -n "$DRY_RUN" ] || die "nsight-systems installed no nsys"
        nsys="${nsys:-nsys}"
    fi
    mkdir -p "$OUT/trace"
    (cd "$REPO" && x cargo build --release --locked -p eidola-engine-cuda --example muse_serve_bench)
    for t in $TRACES; do
        level="${t%%:*}" drafts="${t##*:}"
        [ -z "$DRY_RUN" ] && [ -s "$OUT/trace/$level.sqlite" ] && continue
        rm -f "$OUT/trace/$level.jsonl"
        x "$nsys" profile --trace cuda --cuda-graph-trace node -f true -o "$OUT/trace/$level.partial" \
            "$bin" --kernels "$KERNELS" --model "$EIDOLA_MUSE_DIR" --levels "$TRACE_LEVELS" --only "$level" \
            --out "$OUT/trace/$level.jsonl" --draft "$drafts" --drafter "$EIDOLA_MUSE_DRAFTER_DIR" --step-tokens 4096 \
            --blocks 20000 || die "the trace of $level"
        # Nsight's own exit code need not be the bench's.
        [ -n "$DRY_RUN" ] || grep -q '"complete":true' "$OUT/trace/$level.jsonl" || die "$level was cut short"
        x "$nsys" export --type sqlite --force-overwrite true -o "$OUT/trace/$level.sqlite.partial" "$OUT/trace/$level.partial.nsys-rep" ||
            die "the export of $level"
        [ -n "$DRY_RUN" ] || { mv "$OUT/trace/$level.sqlite.partial" "$OUT/trace/$level.sqlite"; rm -f "$OUT/trace/$level.partial.nsys-rep"; }
    done
}

muse_released() {
    if [ -z "$DRY_RUN" ] && { [ -z "$EIDOLA_MUSE_DIR" ] || [ -z "${EIDOLA_MUSE_STEPS:-}" ]; }; then
        die "set EIDOLA_MUSE_DIR and EIDOLA_MUSE_STEPS"
    fi
    local rc=0
    device_test_named muse_ops fused_kernels_equal_the_reference_forms_on_real_states || rc=1
    device_test_named muse_ops released_layers_from_the_references_inputs || rc=1
    return "$rc"
}
muse_bench() {
    if [ -n "$DRY_RUN" ]; then
        (cd "$REPO" && x cargo run --release --locked -p eidola-engine-cuda --example muse_kernel_bench -- "$KERNELS")
        return 0
    fi
    powered
    (cd "$REPO" && cargo run --release --locked -p eidola-engine-cuda --example muse_kernel_bench -- \
        "$KERNELS") | tee "$OUT/muse_bench.txt"
    powered
    grep '^{"bench":"step"' "$OUT/muse_bench.txt" > /dev/null || die "the bench did not finish"
    grep '^{' "$OUT/muse_bench.txt" > "$OUT/muse_bench.jsonl"
}
regressions() { device_tests qwen_tiny qwen4_tiny; }

verdict() {
    if [ -n "$DRY_RUN" ]; then
        say "would ask for the markers of: $PROOF"
        return 0
    fi
    local missing=""
    for s in $PROOF; do [ -e "$OUT/done/$s" ] || missing="$missing $s"; done
    [ -z "$missing" ] || die "VERDICT: not to be benchmarked; not passed:$missing"
    say "VERDICT: correct and reproducible here; read the scores' distance next"
}

collect() {
    if [ -n "$DRY_RUN" ]; then
        say "would write $OUT/results.json"
        return 0
    fi
    python3 -I - "$OUT" <<'EOF'
import glob, json, os, re, sys

out = sys.argv[1]
steps, tests, phases = {}, [], {}
if os.path.exists(f"{out}/steps.txt"):
    for line in open(f"{out}/steps.txt"):
        name, status, seconds = line.split()
        steps[name] = {"status": int(status), "seconds": int(seconds)}
for path in sorted(glob.glob(f"{out}/logs/*.log")):
    for line in open(path, errors="replace"):
        if m := re.match(r"^test result: (ok|FAILED)\. (\d+) passed; (\d+) failed", line):
            tests.append({"step": os.path.basename(path)[:-4], "result": m[1], "passed": int(m[2]), "failed": int(m[3])})
for name in ("needle", "layers", "score", "blocks", "reproduce", "pace"):
    if os.path.exists(f"{out}/{name}.json"):
        r = json.load(open(f"{out}/{name}.json"))
        phases[name] = {k: r[k] for k in ("failed", "seconds", "schedules", "reply", "pace") if k in r}
json.dump({"steps": steps, "tests": tests, "phases": phases}, open(f"{out}/results.json", "w"), indent=1)
for name, s in steps.items():
    print(f"step {name}: {'pass' if s['status'] == 0 else 'FAIL'} ({s['seconds']} s)")
print("tests:", sum(t["passed"] for t in tests), "passed,", sum(t["failed"] for t in tests), "failed")
EOF
}

main "facts setup build kernels_build kernels muse_ops muse_tiny layers needle score blocks reproduce pace muse_released muse_bench regressions verdict summary collect" "serve_d0 serve_d3 serve_d7 serve_d15 serve_d0_split serve_d3_split serve_d0_wide serve_steps serve_trace" "$@"
