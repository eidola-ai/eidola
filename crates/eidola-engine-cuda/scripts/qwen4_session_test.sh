#!/usr/bin/env bash
# The Qwen4 session scripts without a GPU: each dry run must exit zero, print the
# commands its steps would run, run and mark nothing, and refuse an unknown step.
# The library's failure paths are qwen_session_test.sh's. Run anywhere:
# `bash crates/eidola-engine-cuda/scripts/qwen4_session_test.sh`.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
T="$(mktemp -d)"
trap 'rm -rf "$T"' EXIT
fails=0
check() { # check <description> <condition...>
    local what="$1"; shift
    if "$@"; then echo "ok      $what"; else echo "FAILED  $what"; fails=$((fails + 1)); fi
}

# dry <name> <script> [steps...]: a dry run in a fresh WORK, its log in $T/log-<name>.
dry() {
    local name="$1" script="$2"; shift 2
    DRY_RUN=1 WORK="$T/work-$name" KERNELS="$T/kernels" bash "$HERE/$script" "$@" \
        > "$T/log-$name" 2>&1
}

rc=0
dry probe qwen4_probe_session.sh || rc=$?
check "the probe session's dry run exits zero" [ "$rc" -eq 0 ]
check "it would build every example" grep -q "would run: cargo build --release --locked -p eidola-engine-cuda --examples" "$T/log-probe"
check "it would run the kernel bench" grep -q "would run: cargo run .* --example qwen4_kernel_bench -- $T/kernels" "$T/log-probe"
check "it would verify the kernel build" grep -q "build-in-docker.sh --platform linux/amd64 --out $T/kernels --verify" "$T/log-probe"
for t in qwen4_ops qwen4_cutlass mimo_cutlass_params qwen4_tiny "qwen_ops --test qwen_tiny --test qwen_fast" \
    "deepseek_index --test deepseek_tiny"; do
    check "it would run --test $t on the device" grep -q -- "-p eidola-engine-cuda .*--test $t -- --nocapture --test-threads 1" "$T/log-probe"
done
check "it would pack the results" grep -q "pack $T/work-probe/out into $T/work-probe/qwen4-probe-out.tgz" "$T/log-probe"
check "it marks nothing" [ -z "$(ls "$T/work-probe/out/done")" ]

rc=0
dry perf qwen4_perf_session.sh || rc=$?
check "the perf session's dry run exits zero" [ "$rc" -eq 0 ]
check "it would fetch through the model crate's session" \
    grep -q "would run: env WORK=$T/work-perf/golden-work CKPT=$T/work-perf/checkpoint .*golden/qwen4/full_session.sh setup fetch" "$T/log-perf"
for w in "serve_b.jsonl B --executor cuda --draft 0 --graphs on" \
    "serve_b_mtp.jsonl B --executor cuda --draft 3 --graphs on" \
    "serve_c.jsonl C --executor cuda --draft 0 --graphs on" \
    "serve_c_mtp.jsonl C --executor cuda --draft 3 --graphs on"; do
    check "it would serve ${w%%.jsonl*}" grep -q -- "--example qwen4_serve_bench -- .*/$w --profile fast" "$T/log-perf"
done
check "it marks nothing" [ -z "$(ls "$T/work-perf/out/done")" ]

rc=0
dry named qwen4_perf_session.sh serve_b_eager serve_profile || rc=$?
check "the named-only steps dry-run" [ "$rc" -eq 0 ]
check "the eager step turns graphs off" grep -q -- "serve_b_eager.jsonl B --executor cuda --draft 3 --graphs off" "$T/log-named"
check "the profile runs the built bench" grep -q "release/examples/qwen4_serve_bench" "$T/log-named"

PROMPTS="$T/prompts.json" dry prompts qwen4_perf_session.sh serve_c || true
check "PROMPTS reaches the bench" grep -q -- "--prompts $T/prompts.json" "$T/log-prompts"

! dry unknown qwen4_probe_session.sh nonesuch
check "an unknown step fails" grep -q "unknown step nonesuch" "$T/log-unknown"

[ "$fails" -eq 0 ] || { echo "$fails check(s) failed"; exit 1; }
echo "all checks passed"
