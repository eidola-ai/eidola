#!/usr/bin/env bash
# The Qwen4 session scripts without a GPU: dry runs, skip rejection, and results
# collection from libtest logs, including a binary that crashes during a test.
# The library's failure paths are qwen_session_test.sh's. Run anywhere:
# `bash crates/eidola-engine-cuda/scripts/qwen4_session_test.sh`.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
T="$(mktemp -d "${TMPDIR:-/tmp}/qwen4-session.XXXXXXXX")"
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
check "it would write the health check's tokens" grep -q "golden/qwen4/full_session.sh setup tokens" "$T/log-perf"
check "it would run --test qwen4_tiny --test qwen4_fast on the device" \
    grep -q -- "-p eidola-engine-cuda --test qwen4_tiny --test qwen4_fast -- --nocapture --test-threads 1" "$T/log-perf"
for phase in compare health generate; do
    check "it would run the whole model's $phase" grep -q -- "--example qwen4_whole -- $phase $T/kernels $T/work-perf/checkpoint $T/work-perf/out/whole --hashes .*golden/qwen4/upstream-sha256.json --path replay" "$T/log-perf"
done
for w in "serve_b.jsonl B --executor cuda --draft 0 --graphs on" \
    "serve_b_mtp.jsonl B --executor cuda --draft 3 --graphs on" \
    "serve_c.jsonl C --executor cuda --draft 0 --graphs on" \
    "serve_c_mtp.jsonl C --executor cuda --draft 3 --graphs on"; do
    check "it would serve ${w%%.jsonl*}" grep -q -- "--example qwen4_serve_bench -- .*/$w --profile fast --concurrency 1.,64.,128.,256$" "$T/log-perf"
done
check "the reference's pinned golden is named only" bash -c "! grep -q 'full_session.sh setup pinned' '$T/log-perf'"
check "it marks nothing" [ -z "$(ls "$T/work-perf/out/done")" ]

rc=0
dry named qwen4_perf_session.sh serve_b_eager serve_profile serve_depths pinned qwen4_bench || rc=$?
check "the named-only steps dry-run" [ "$rc" -eq 0 ]
check "the eager step turns graphs off" grep -q -- "serve_b_eager.jsonl B --executor cuda --draft 3 --graphs off" "$T/log-named"
check "the profile runs the built bench" grep -q "release/examples/qwen4_serve_bench" "$T/log-named"
for d in 1 2; do
    for w in b c; do
        W=$(echo "$w" | tr bc BC)
        check "it would serve ${w} drafting $d at 64" grep -q -- "serve_${w}_d$d.jsonl $W --executor cuda --draft $d --graphs on --profile fast --concurrency 64" "$T/log-named"
    done
done
check "it would run the pinned reference" grep -q "golden/qwen4/full_session.sh setup pinned" "$T/log-named"
check "it would run the kernel bench" grep -q "example qwen4_kernel_bench" "$T/log-named"

rc=0
dry node qwen4_perf_session.sh node_equal node_serve || rc=$?
check "the node steps dry-run" [ "$rc" -eq 0 ]
check "it would run the node's device test on the checkpoint" grep -q -- "EIDOLA_TEST_QWEN4_WEIGHTS=$T/work-node/checkpoint EIDOLA_TEST_QWEN4_WEIGHTS_SHA256=[0-9a-f]\{64\} EIDOLA_ENGINE_CUDA_GRAPHS=on cargo test --release --locked -p eidola-server-engine --features cuda --test cuda real_qwen4_serves_what_the_executor_computes" "$T/log-node"
check "it would build the node" grep -q -- "cargo build --release --locked -p eidola-server-engine --features cuda --bin eidola-server-engine" "$T/log-node"
for v in EIDOLA_ENV_PREFIX=ENGINE_ ENGINE_EXECUTOR=cuda ENGINE_CUDA_GRAPHS=on ENGINE_MAX_SEQS=256 \
    ENGINE_MAX_MODEL_LEN=262144 ENGINE_KV_BLOCK_SIZE=16 ENGINE_DRAFT_TOKENS=3 \
    "ENGINE_KV_DEVICE_BYTES=$(sed -n 's/^ *- ENGINE_KV_DEVICE_BYTES: "\([0-9]*\)"$/\1/p' "$HERE/../../../deploy/engine/qwen4-35b-a3b/b200x1/tinfoil-config.yml")" \
    "ENGINE_WEIGHTS_DIR=$T/work-node/checkpoint" "ENGINE_KERNELS_DIR=$T/kernels" \
    ENGINE_WEIGHTS_STORAGE=dev-writable ENGINE_GPU_CC=not-required ENGINE_BIND_ADDR=127.0.0.1:8091; do
    check "the node would boot with $v" grep -q -- " $v " "$T/log-node"
done
check "it would boot the node's binary" grep -q "release/eidola-server-engine$" "$T/log-node"
check "it would check the node through its API" grep -q -- "qwen4_node.py check --config .*tinfoil-config.yml --base http://127.0.0.1:8091 " "$T/log-node"
check "it marks nothing" [ -z "$(ls "$T/work-node/out/done")" ]
NODE_SET="KV_HOST_BYTES=0 MAX_SEQS=192" NODE_BURST=8 GPU_CC=required dry node_set qwen4_perf_session.sh node_serve || true
check "NODE_SET reaches the node" grep -q -- " ENGINE_KV_HOST_BYTES=0 .* ENGINE_MAX_SEQS=192\| ENGINE_MAX_SEQS=192 .* ENGINE_KV_HOST_BYTES=0" "$T/log-node_set"
check "NODE_SET reaches the check" grep -q -- "qwen4_node.py check .*--set KV_HOST_BYTES=0 --set MAX_SEQS=192 " "$T/log-node_set"
check "GPU_CC reaches the node" grep -q -- " ENGINE_GPU_CC=required " "$T/log-node_set"
check "NODE_BURST reaches the check" grep -q -- "--burst 8$" "$T/log-node_set"

# The real node_equal pipeline, with its env-launched device test replaced by a stub.
mkdir -p "$T/checkpoint"
echo '{}' > "$T/checkpoint/config.json"
for mode in skipped passed; do
    rc=0
    DRY_RUN= WORK="$T/equal-$mode" CHECKPOINT="$T/checkpoint" NODE_TEST_RESULT="$mode" \
        bash -c '
            env() {
                printf "test real_qwen4_serves_what_the_executor_computes ... "
                if [ "$NODE_TEST_RESULT" = skipped ]; then
                    echo "skipped: no device configured" >&2
                else
                    echo "node: answers match" >&2
                fi
                echo "ok"
            }
            export -f env
            bash "$1" node_equal
        ' _ "$HERE/qwen4_perf_session.sh" > "$T/log-equal-$mode" 2>&1 || rc=$?
    if [ "$mode" = skipped ]; then
        check "a stderr skip fails node_equal" [ "$rc" -ne 0 ]
        check "a stderr skip leaves no marker" [ ! -e "$T/equal-$mode/out/done/node_equal" ]
        check "the skip reaches the node log" grep -q 'skipped:' "$T/equal-$mode/out/node_equal.txt"
    else
        check "a completed device test passes node_equal" [ "$rc" -eq 0 ]
        check "a completed device test is marked" [ -e "$T/equal-$mode/out/done/node_equal" ]
        check "node diagnostics reach the node log" grep -q 'node: answers match' "$T/equal-$mode/out/node_equal.txt"
    fi
done

check "the node client's host tests pass" python3 -I "$HERE/qwen4_node_test.py"

CONCURRENCY=1,8 MTP_DEPTH=2 WHOLE_PATH=direct dry env qwen4_perf_session.sh serve_b_mtp whole_health || true
check "CONCURRENCY and MTP_DEPTH reach the bench" grep -q -- "serve_b_mtp.jsonl B --executor cuda --draft 2 --graphs on --profile fast --concurrency 1.,8$" "$T/log-env"
check "WHOLE_PATH reaches the whole-model checks" grep -q -- "--example qwen4_whole -- health .* --path direct" "$T/log-env"

PROMPTS="$T/prompts.json" dry prompts qwen4_perf_session.sh serve_c || true
check "PROMPTS reaches the bench" grep -q -- "--prompts $T/prompts.json" "$T/log-prompts"

! dry unknown qwen4_probe_session.sh nonesuch
check "an unknown step fails" grep -q "unknown step nonesuch" "$T/log-unknown"

# Run the real regression step with cargo standing in for a device test binary.
cargo() {
    printf '    Running tests/smoke.rs (smoke)\n'
    printf 'test loads ... %s\n' "$DEVICE_OUTPUT"
    printf 'ok\n\ntest result: ok. 1 passed; 0 failed; 0 ignored\n'
}
export -f cargo
for output in 'skipping: no CUDA device' 'skipping: EIDOLA_ENGINE_KERNELS_DIR is not set' \
    'SKIPPED loads: no CUDA device'; do
    rm -rf "$T/skipped"
    rc=0
    DEVICE_OUTPUT="$output" DRY_RUN= WORK="$T/skipped" bash "$HERE/qwen4_probe_session.sh" \
        regressions qwen4_tiny > "$T/log-skipped" 2>&1 || rc=$?
    check "$output fails regressions" [ "$rc" -ne 0 ]
    check "the skipped step leaves no marker" [ ! -e "$T/skipped/out/done/regressions" ]
    check "the skip is recorded as a failed step" grep -q '^regressions 1 ' "$T/skipped/out/steps.txt"
    check "the skip stops later steps" test "$(grep -c 'qwen4_tiny: start' "$T/log-skipped")" -eq 0
done
DEVICE_OUTPUT=ok DRY_RUN= WORK="$T/passed" bash "$HERE/qwen4_probe_session.sh" \
    regressions > "$T/log-passed" 2>&1
check "completed regressions are marked" [ -e "$T/passed/out/done/regressions" ]
DEVICE_OUTPUT='skipping: EIDOLA_MIMO_DIR / EIDOLA_MIMO_GOLDEN not set' DRY_RUN= \
    WORK="$T/checkpoint" bash "$HERE/qwen4_probe_session.sh" regressions > "$T/log-checkpoint" 2>&1 || true
check "a checkpoint skip does not fail the step" [ -e "$T/checkpoint/out/done/regressions" ]
unset -f cargo

# The collector sees both libtest's terminal statuses and interleaved test output.
mkdir -p "$T/collected/out/logs"
printf 'qwen4_tiny 137 2\nqwen_regressions 101 3\n' > "$T/collected/out/steps.txt"
cat > "$T/collected/out/logs/qwen4_tiny.log" <<'LOG'
    Running tests/qwen4_tiny.rs (qwen4_tiny)
test qwen4_tiny_scenarios_on_the_device ... ok      one_request
LOG
cat > "$T/collected/out/logs/qwen_regressions.log" <<'LOG'
    Running tests/qwen_ops.rs (qwen_ops)
test completed ... ok
test ignored_case ... ignored
test ignored_with_reason ... ignored, needs a checkpoint
test failed_inline ... FAILED
test completed_with_output ... ok      subcase
ok
test failed_with_output ... ok      subcase
FAILED

failures:
    failed_inline
    failed_with_output

test result: FAILED. 2 passed; 2 failed; 2 ignored
    Running tests/qwen_tiny.rs (qwen_tiny)
test qwen_tiny_scenarios_on_the_device ... ok      one_request
LOG
printf '{"measurement":"copy","ms":1.25}\n' > "$T/collected/out/qwen4_bench.jsonl"
rc=0
DRY_RUN= WORK="$T/collected" bash "$HERE/qwen4_probe_session.sh" collect \
    > "$T/log-collected" 2>&1 || rc=$?
check "collection succeeds" [ "$rc" -eq 0 ]
check "collection leaves no marker" [ ! -e "$T/collected/out/done/collect" ]
check "collection preserves statuses and reports crashed tests" python3 -I - "$T/collected/out" <<'PY'
import json, sys
out = sys.argv[1]
data = json.load(open(f"{out}/results.json"))
actual = {(t["binary"], t["test"]): t["result"] for t in data["tests"]}
expected = {
    ("qwen4_tiny", "qwen4_tiny_scenarios_on_the_device"): "unfinished",
    ("qwen_ops", "completed"): "ok",
    ("qwen_ops", "ignored_case"): "ignored",
    ("qwen_ops", "ignored_with_reason"): "ignored",
    ("qwen_ops", "failed_inline"): "FAILED",
    ("qwen_ops", "completed_with_output"): "ok",
    ("qwen_ops", "failed_with_output"): "FAILED",
    ("qwen_tiny", "qwen_tiny_scenarios_on_the_device"): "unfinished",
}
assert actual == expected, actual
assert data["bench"] == [{"measurement": "copy", "ms": 1.25}]
report = open(f"{out}/results.txt").read()
for binary in ("qwen4_tiny", "qwen_tiny"):
    assert f"unfinished: {binary} {binary}_scenarios_on_the_device" in report, report
PY
# Check the archive's contents, without depending on a particular tar/tee schedule.
tar tzf "$T/collected/qwen4-probe-out.tgz" > "$T/archive-files"
check "the active collector log stays outside the archive" \
    test "$(grep -c '^out/logs/collect.log$' "$T/archive-files")" -eq 0
check "the collector log remains on disk" [ -s "$T/collected/out/logs/collect.log" ]
for file in results.json results.txt qwen4_bench.jsonl logs/qwen4_tiny.log logs/qwen_regressions.log; do
    tar xOf "$T/collected/qwen4-probe-out.tgz" "out/$file" > "$T/archived-file"
    check "the archive preserves $file" cmp -s "$T/collected/out/$file" "$T/archived-file"
done

[ "$fails" -eq 0 ] || { echo "$fails check(s) failed"; exit 1; }
echo "all checks passed"
