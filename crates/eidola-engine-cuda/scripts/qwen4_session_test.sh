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
check "it would write the health check's tokens" grep -q "golden/qwen4/full_session.sh setup tokens" "$T/log-perf"
check "it would run --test qwen4_tiny --test qwen4_fast on the device" \
    grep -q -- "-p eidola-engine-cuda --test qwen4_tiny --test qwen4_fast --test qwen4_gdn -- --nocapture --test-threads 1" "$T/log-perf"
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
dry named qwen4_perf_session.sh serve_b_eager serve_profile serve_drafts serve_shapes pinned qwen4_bench device_kernels device_regressions mma_probe || rc=$?
check "the named-only steps dry-run" [ "$rc" -eq 0 ]
check "the eager step turns graphs off" grep -q -- "serve_b_eager.jsonl B --executor cuda --draft 3 --graphs off" "$T/log-named"
check "the profile runs the built bench" grep -q "release/examples/qwen4_serve_bench" "$T/log-named"
check "it would profile C drafting three at 64" grep -q -- "nsys/serve_c_d3_c64 .*serve_c_d3_c64.jsonl C --executor cuda --draft 3 --graphs on --concurrency 64" "$T/log-named"
check "it would profile B undrafted at 256" grep -q -- "nsys/serve_b_d0_c256.jsonl B --executor cuda --draft 0 --graphs on --concurrency 256" "$T/log-named"
for shape in 256:2048 1024:4096 2048:8192; do
    chunk="${shape%%:*}" step="${shape##*:}"
    for w in b c; do
        W=$(echo "$w" | tr bc BC)
        check "it would serve $w at chunk $chunk, step $step" grep -q -- "serve_${w}_p${chunk}_s$step.jsonl $W --executor cuda --draft 0 --graphs on --profile fast --concurrency 64.,256 --prefill-chunk $chunk --step-tokens $step$" "$T/log-named"
    done
done
for d in 0 1 2 3; do
    for w in b c; do
        W=$(echo "$w" | tr bc BC)
        check "it would serve ${w} drafting $d at 64" grep -q -- "serve_${w}_d$d.jsonl $W --executor cuda --draft $d --graphs on --profile fast --concurrency 64" "$T/log-named"
    done
done
check "it would run the pinned reference" grep -q "golden/qwen4/full_session.sh setup pinned" "$T/log-named"
check "it would run the kernel bench" grep -q "example qwen4_kernel_bench" "$T/log-named"
check "it would run Qwen4's kernel suites" grep -q -- "--test qwen4_ops --test qwen4_cutlass -- --nocapture" "$T/log-named"
check "it would run the shared code's regressions" grep -q -- "--test qwen_ops --test qwen_tiny --test qwen_fast .* --test mimo_drafting .* --test deepseek_tiny -- --nocapture" "$T/log-named"
check "it would run the tensor-core probe" grep -q "example qwen4_mma_probe" "$T/log-named"

rc=0
dry node qwen4_perf_session.sh node_equal node_serve || rc=$?
check "the node steps dry-run" [ "$rc" -eq 0 ]
check "it would run the node's device test on the checkpoint" grep -q -- "EIDOLA_TEST_QWEN4_WEIGHTS=$T/work-node/checkpoint EIDOLA_TEST_QWEN4_WEIGHTS_SHA256=[0-9a-f]\{64\} EIDOLA_ENGINE_CUDA_GRAPHS=on cargo test --release --locked -p eidola-server-engine --features cuda --test cuda real_qwen4_serves_what_the_executor_computes" "$T/log-node"
check "it would build the node" grep -q -- "cargo build --release --locked -p eidola-server-engine --features cuda --bin eidola-server-engine" "$T/log-node"
for v in EIDOLA_ENV_PREFIX=ENGINE_ ENGINE_EXECUTOR=cuda ENGINE_CUDA_GRAPHS=on ENGINE_MAX_SEQS=128 \
    ENGINE_MAX_MODEL_LEN=1048576 ENGINE_KV_BLOCK_SIZE=64 ENGINE_DRAFT_TOKENS=3 \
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
check "GPU_CC reaches the node" grep -q -- " ENGINE_GPU_CC=required " "$T/log-node_set"
check "NODE_BURST reaches the check" grep -q -- "--burst 8$" "$T/log-node_set"

CONCURRENCY=1,8 MTP_DEPTH=2 WHOLE_PATH=direct dry env qwen4_perf_session.sh serve_b_mtp whole_health || true
check "CONCURRENCY and MTP_DEPTH reach the bench" grep -q -- "serve_b_mtp.jsonl B --executor cuda --draft 2 --graphs on --profile fast --concurrency 1.,8$" "$T/log-env"
check "WHOLE_PATH reaches the whole-model checks" grep -q -- "--example qwen4_whole -- health .* --path direct" "$T/log-env"

PROMPTS="$T/prompts.json" dry prompts qwen4_perf_session.sh serve_c || true
check "PROMPTS reaches the bench" grep -q -- "--prompts $T/prompts.json" "$T/log-prompts"

MAX_MODEL_LEN=262144 dry context qwen4_perf_session.sh serve_c serve_profile || true
check "MAX_MODEL_LEN reaches the bench" grep -q -- "serve_c.jsonl C --executor cuda .* --max-model-len 262144$" "$T/log-context"
check "MAX_MODEL_LEN reaches the profile" grep -q -- "serve_c_d3_c64.jsonl C .* --max-model-len 262144$" "$T/log-context"

SERVE_ARGS="--kv-blocks 144300 --state-buffers 321" dry sizing qwen4_perf_session.sh serve_b serve_profile || true
check "SERVE_ARGS reach the bench" grep -q -- "serve_b.jsonl B --executor cuda .* --kv-blocks 144300 --state-buffers 321$" "$T/log-sizing"
check "SERVE_ARGS reach the profile" grep -q -- "serve_b_d0_c256.jsonl B .* --kv-blocks 144300 --state-buffers 321$" "$T/log-sizing"

SERVE_ARGS="--chunked-prefill off" dry serial qwen4_perf_session.sh serve_c || true
check "the serial comparison reaches the bench" grep -q -- "--chunked-prefill off$" "$T/log-serial"

# The node check's client: it asks for the stream with its usage (the only answer the node
# gives) and joins it back, padding and all; an error event or a cut stream is a failure.
cat > "$T/stream.py" <<'EOF'
import sys
sys.path.insert(0, sys.argv[1])
import qwen4_node as q
sent = {}
def fake(method, url, token, body=None, headers=None, timeout=3600):
    sent.update(body)
    return 200, sent["reply"]
q.request = fake
def chat(reply):
    sent.clear()
    sent["reply"] = reply
    return q.Node("http://n", "t", "w", "m").chat("hi", 8)
ok = (b'data: {"choices":[{"delta":{"reasoning_content":"thi"},"finish_reason":null}]}\n\n'
      b':      \n\ndata: {"choices":[{"delta":{"reasoning_content":"nk"},"finish_reason":null}]}  \n\n'
      b'data: {"choices":[{"delta":{"content":"Paris"},"finish_reason":"stop"}]}\n\n'
      b'data: {"choices":[],"usage":{"prompt_tokens":5,"completion_tokens":3}}\n\n'
      b'data: [DONE]\n\n\n\n')
r = chat(ok)
assert sent["stream"] is True and sent["stream_options"] == {"include_usage": True}, sent
assert (r["status"], r["reasoning"], r["content"], r["finish"]) == (200, "think", "Paris", "stop"), r
assert (r["prompt_tokens"], r["completion_tokens"]) == (5, 3), r
r = chat(b'data: {"choices":[{"delta":{"content":"P"}}]}\n\nevent: error\ndata: {"error":{"type":"x"}}\n\n')
assert r["status"] is None and r["error"] == {"error": {"type": "x"}}, r
r = chat(b'data: {"choices":[{"delta":{"content":"P"}}]}\n\n')
assert r["status"] is None and "without [DONE]" in r["error"]["error"]["message"], r
print("stream ok")
EOF
check "the node check streams and joins the node's answer" python3 -I "$T/stream.py" "$HERE"

! dry unknown qwen4_probe_session.sh nonesuch
check "an unknown step fails" grep -q "unknown step nonesuch" "$T/log-unknown"

[ "$fails" -eq 0 ] || { echo "$fails check(s) failed"; exit 1; }
echo "all checks passed"
