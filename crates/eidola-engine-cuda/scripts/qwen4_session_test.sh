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
    check "it would run the whole model's $phase on the deployed fast path" \
        grep -q -- "--example qwen4_whole -- $phase $T/kernels $T/work-perf/checkpoint $T/work-perf/out/whole --hashes .*golden/qwen4/upstream-sha256.json --path replay --hybrid on --dn-overlap on --prefill-chunk 512 --step-tokens 2048$" "$T/log-perf"
done
for w in "serve_b.jsonl B --executor cuda --draft 0 --graphs on" \
    "serve_b_mtp.jsonl B --executor cuda --draft 3 --graphs on" \
    "serve_c.jsonl C --executor cuda --draft 0 --graphs on" \
    "serve_c_mtp.jsonl C --executor cuda --draft 3 --graphs on"; do
    check "it would serve ${w%%.jsonl*} on the deployed fast path" \
        grep -q -- "--example qwen4_serve_bench -- .*/$w --profile fast --hybrid on --dn-overlap on --prefill-chunk 512 --step-tokens 2048 --seats 128 --max-model-len 1048576 --concurrency 1.,64.,128.,256$" "$T/log-perf"
done
check "free smoke/random runs are explicitly identified" \
    grep -q "smoke/random IDs (PROMPTS unset)" "$T/log-perf"
check "the reference's pinned golden is named only" bash -c "! grep -q 'full_session.sh setup pinned' '$T/log-perf'"
check "it marks nothing" [ -z "$(ls "$T/work-perf/out/done")" ]

rc=0
dry named qwen4_perf_session.sh serve_b_eager serve_profile serve_drafts serve_shapes pinned qwen4_bench device_kernels device_regressions mma_probe || rc=$?
check "the named-only steps dry-run" [ "$rc" -eq 0 ]
check "the eager step turns graphs off" grep -q -- "serve_b_eager.jsonl B --executor cuda --draft 3 --graphs off --profile fast --hybrid on --dn-overlap on --prefill-chunk 512 --step-tokens 2048 --seats 128 --max-model-len 1048576" "$T/log-named"
check "the profile runs the built bench" grep -q "release/examples/qwen4_serve_bench" "$T/log-named"
check "it would profile C drafting three at 128 on the deployed fast path" \
    grep -q -- "nsys/serve_c_d3_c128 .*serve_c_d3_c128.jsonl C --executor cuda --draft 3 --graphs on --concurrency 128 --profile fast --hybrid on --dn-overlap on --prefill-chunk 512 --step-tokens 2048 --seats 128 --max-model-len 1048576$" "$T/log-named"
check "it would profile B undrafted at 128 on the deployed fast path" \
    grep -q -- "nsys/serve_b_d0_c128.jsonl B --executor cuda --draft 0 --graphs on --concurrency 128 --profile fast --hybrid on --dn-overlap on --prefill-chunk 512 --step-tokens 2048 --seats 128 --max-model-len 1048576$" "$T/log-named"
for shape in 256:2048 1024:4096 2048:8192; do
    chunk="${shape%%:*}" step="${shape##*:}"
    for w in b c; do
        W=$(echo "$w" | tr bc BC)
        check "it would serve $w at chunk $chunk, step $step" \
            grep -q -- "serve_${w}_p${chunk}_s$step.jsonl $W --executor cuda --draft 0 --graphs on --profile fast --hybrid on --dn-overlap on --prefill-chunk $chunk --step-tokens $step --seats 128 --max-model-len 1048576 --concurrency 64.,256$" "$T/log-named"
    done
done
for d in 0 1 2 3; do
    for w in b c; do
        W=$(echo "$w" | tr bc BC)
        check "it would serve ${w} drafting $d at matched 128" \
            grep -q -- "serve_${w}_d$d.jsonl $W --executor cuda --draft $d --graphs on --profile fast --hybrid on --dn-overlap on --prefill-chunk 512 --step-tokens 2048 --seats 128 --max-model-len 1048576 --concurrency 128$" "$T/log-named"
    done
done
check "serve_drafts would verify matched config and output identity" \
    grep -q -- "qwen4_drafts_check.py --out-dir $T/work-named/out --summary $T/work-named/out/serve_drafts.json --workloads B.,C --drafts 0. 1. 2. 3 --concurrency 128 --hybrid on --dn-overlap on --prefill-chunk 512 --step-tokens 2048 --max-model-len 1048576 --seats 128 --block-size 16 --prompt-source random_ids$" "$T/log-named"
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
# The committed deployment's own values.
deployed() { sed -n "s/^ *- $1: \"\([0-9]*\)\"\$/\1/p" "$HERE/../../../deploy/engine/qwen4-35b-a3b/b200x1/tinfoil-config.yml"; }
for v in EIDOLA_ENV_PREFIX=ENGINE_ ENGINE_EXECUTOR=cuda ENGINE_CUDA_GRAPHS=on \
    "ENGINE_MAX_SEQS=$(deployed ENGINE_MAX_SEQS)" "ENGINE_MAX_MODEL_LEN=$(deployed ENGINE_MAX_MODEL_LEN)" \
    ENGINE_KV_BLOCK_SIZE=16 ENGINE_DRAFT_TOKENS=3 \
    "ENGINE_KV_DEVICE_BYTES=$(deployed ENGINE_KV_DEVICE_BYTES)" \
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
check "CONCURRENCY and MTP_DEPTH reach the bench" \
    grep -q -- "serve_b_mtp.jsonl B --executor cuda --draft 2 --graphs on --profile fast --hybrid on --dn-overlap on --prefill-chunk 512 --step-tokens 2048 --seats 128 --max-model-len 1048576 --concurrency 1.,8$" "$T/log-env"
check "WHOLE_PATH reaches the whole-model checks" \
    grep -q -- "--example qwen4_whole -- health .* --path direct --hybrid on --dn-overlap on --prefill-chunk 512" "$T/log-env"

PROMPTS="$T/prompts.json" dry prompts qwen4_perf_session.sh serve_c serve_drafts || true
check "PROMPTS reaches the bench" grep -q -- "--prompts $T/prompts.json" "$T/log-prompts"
check "natural prompts are explicitly identified" grep -q "natural prompts ($T/prompts.json)" "$T/log-prompts"
check "PROMPTS reaches serve_drafts check" \
    grep -q -- "qwen4_drafts_check.py .* --concurrency 128 .* --prompts $T/prompts.json$" "$T/log-prompts"

MAX_MODEL_LEN=262144 SEATS=64 PREFILL_CHUNK=256 STEP_TOKENS=1024 dry context qwen4_perf_session.sh whole_compare serve_c serve_profile || true
check "PREFILL_CHUNK and STEP_TOKENS reach whole" grep -q -- "--example qwen4_whole -- compare .* --prefill-chunk 256 --step-tokens 1024$" "$T/log-context"
check "context/seats/chunk/step reach the bench" \
    grep -q -- "serve_c.jsonl C --executor cuda .* --prefill-chunk 256 --step-tokens 1024 --seats 64 --max-model-len 262144 " "$T/log-context"
check "context/seats/chunk/step reach the profile" \
    grep -q -- "serve_c_d3_c128.jsonl C .* --prefill-chunk 256 --step-tokens 1024 --seats 64 --max-model-len 262144$" "$T/log-context"

SERVE_ARGS="--kv-blocks 168138 --state-buffers 457" dry sizing qwen4_perf_session.sh serve_b serve_profile || true
check "SERVE_ARGS reach the bench" grep -q -- "serve_b.jsonl B --executor cuda .* --kv-blocks 168138 --state-buffers 457$" "$T/log-sizing"
check "SERVE_ARGS reach the profile" grep -q -- "serve_b_d0_c128.jsonl B .* --kv-blocks 168138 --state-buffers 457$" "$T/log-sizing"

# Explicit serial control and hybrid-no-overlap control stay consistent across whole, serve, drafts, and profile.
rc=0
QWEN4_HYBRID=off dry serial qwen4_perf_session.sh whole_compare whole_generate serve_b serve_drafts serve_profile || rc=$?
check "explicit serial control dry-runs" [ "$rc" -eq 0 ]
check "serial control reaches whole_compare" grep -q -- "--example qwen4_whole -- compare .* --hybrid off --dn-overlap off --prefill-chunk 512 --step-tokens 2048$" "$T/log-serial"
check "serial control reaches whole_generate" grep -q -- "--example qwen4_whole -- generate .* --hybrid off --dn-overlap off --prefill-chunk 512 --step-tokens 2048$" "$T/log-serial"
check "serial control reaches serve_b" grep -q -- "serve_b.jsonl B --executor cuda --draft 0 --graphs on --profile fast --hybrid off --dn-overlap off " "$T/log-serial"
check "serial control reaches serve_drafts check" grep -q -- "qwen4_drafts_check.py .* --hybrid off --dn-overlap off " "$T/log-serial"
check "serial control reaches serve_profile" grep -q -- "serve_c_d3_c128.jsonl C .* --hybrid off --dn-overlap off " "$T/log-serial"

# A larger chunk and step reach whole and serve alike, rather than whole qualifying another geometry.
rc=0
PREFILL_CHUNK=4096 STEP_TOKENS=8192 dry big_step qwen4_perf_session.sh whole_compare whole_generate serve_b serve_drafts || rc=$?
check "a 4096/8192 chunk and step dry-run" [ "$rc" -eq 0 ]
check "STEP_TOKENS=8192 reaches whole_compare" grep -q -- "--example qwen4_whole -- compare .* --prefill-chunk 4096 --step-tokens 8192$" "$T/log-big_step"
check "STEP_TOKENS=8192 reaches whole_generate" grep -q -- "--example qwen4_whole -- generate .* --prefill-chunk 4096 --step-tokens 8192$" "$T/log-big_step"
check "STEP_TOKENS=8192 reaches serve_b" grep -q -- "serve_b.jsonl B .* --prefill-chunk 4096 --step-tokens 8192 " "$T/log-big_step"
check "STEP_TOKENS=8192 reaches the drafts check" grep -q -- "qwen4_drafts_check.py .* --prefill-chunk 4096 --step-tokens 8192 " "$T/log-big_step"
! PREFILL_CHUNK=4096 dry bad_step qwen4_perf_session.sh whole_compare
check "a chunk above the step is refused before whole" grep -q "STEP_TOKENS (2048) must be at least PREFILL_CHUNK (4096)" "$T/log-bad_step"
check "the refused chunk reaches no whole check" test "$(grep -c -- '--example qwen4_whole' "$T/log-bad_step")" -eq 0

rc=0
QWEN4_HYBRID=on QWEN4_DN_OVERLAP=off dry no_overlap qwen4_perf_session.sh whole_compare serve_b serve_profile || rc=$?
check "explicit hybrid without overlap dry-runs" [ "$rc" -eq 0 ]
check "hybrid without overlap reaches whole" grep -q -- "--example qwen4_whole -- compare .* --hybrid on --dn-overlap off " "$T/log-no_overlap"
check "hybrid without overlap reaches serve" grep -q -- "serve_b.jsonl B .* --hybrid on --dn-overlap off " "$T/log-no_overlap"
check "hybrid without overlap reaches profile" grep -q -- "serve_b_d3_c128.jsonl B .* --hybrid on --dn-overlap off " "$T/log-no_overlap"

# Counterexamples: conflicting flags and sub-64 shapes under hybrid must fail (no silent fallback).
! QWEN4_HYBRID=off QWEN4_DN_OVERLAP=on dry bad_overlap qwen4_perf_session.sh serve_b
check "hybrid=off with dn_overlap=on is refused" grep -q "conflicts with QWEN4_HYBRID=off" "$T/log-bad_overlap"

! QWEN4_HYBRID=maybe dry bad_hybrid qwen4_perf_session.sh serve_b
check "invalid QWEN4_HYBRID is refused" grep -q "QWEN4_HYBRID must be on or off" "$T/log-bad_hybrid"

! PREFILL_CHUNK=32 dry bad_chunk qwen4_perf_session.sh serve_b
check "sub-64 prefill chunk under hybrid=on is refused" grep -q "QWEN4_HYBRID=on requires PREFILL_CHUNK" "$T/log-bad_chunk"

rc=0
QWEN4_HYBRID=off PREFILL_CHUNK=32 dry ok_serial_chunk qwen4_perf_session.sh whole_compare serve_b || rc=$?
check "sub-64 prefill chunk is allowed under explicit serial control" [ "$rc" -eq 0 ]

for bad_arg in "--hybrid on" "--dn-overlap off" "--prefill-chunk 256" "--max-model-len 262144" "--seats 64"; do
    ! SERVE_ARGS="$bad_arg" dry bad_serve_args qwen4_perf_session.sh serve_b
    check "SERVE_ARGS '$bad_arg' is refused as conflicting" grep -q "FAILED:" "$T/log-bad_serve_args"
done

! SWEEP_SHAPES="32:2048" dry bad_shape_hybrid qwen4_perf_session.sh serve_shapes
check "sub-64 SWEEP_SHAPES under hybrid=on is refused" grep -q "conflicts with QWEN4_HYBRID=on" "$T/log-bad_shape_hybrid"

rc=0
QWEN4_HYBRID=off SWEEP_SHAPES="32:2048" dry ok_shape_serial qwen4_perf_session.sh serve_shapes || rc=$?
check "sub-64 SWEEP_SHAPES under explicit serial control is allowed" [ "$rc" -eq 0 ]

# Direct verification of qwen4_drafts_check.py: matched config, output identity, exercise, and counterexamples.
check "serve_drafts checker validates matched 128 natural/smoke/serial runs and rejects mismatches" \
    python3 -I - "$HERE/qwen4_drafts_check.py" "$T/drafts-check" <<'PY'
import hashlib, json, subprocess, sys
from pathlib import Path

checker = sys.argv[1]
root = Path(sys.argv[2])
root.mkdir(parents=True, exist_ok=True)
prompts_file = root / "prompts.json"
prompts_bytes = b'{"b":[[1,2,3]],"conversations":[]}\n'
prompts_file.write_bytes(prompts_bytes)
prompts_sha = hashlib.sha256(prompts_bytes).hexdigest()

def make_row(workload, draft, *, hybrid="on", dn_overlap="on", prompt_source="prompts_file",
             sha=None, out_sha=None, chunked_rows=64, prefill_chunk=512, seats=128):
    is_hybrid = hybrid == "on"
    is_random = prompt_source == "random_ids"
    n_req = 256 if workload == "B" else 128 * 7
    return {
        "workload": workload,
        "executor": "cuda",
        "profile": "fast",
        "graphs": "on",
        "path": "Replay",
        "hybrid": hybrid,
        "dn_overlap": dn_overlap,
        "chunk_grid": 64 if is_hybrid else None,
        "chunked_steps": 16 if chunked_rows else 0,
        "chunked_rows": chunked_rows,
        "chunked_tokens": chunked_rows * 64,
        "hybrid_mixed_steps": 4 if chunked_rows else 0,
        "dn_overlap_eligible_steps": 4 if (chunked_rows and dn_overlap == "on") else 0,
        "block_size": 16,
        "prefill_chunk": prefill_chunk,
        "step_tokens": 2048,
        "max_model_len": 1048576,
        "seats": seats,
        "concurrency": 128,
        "requests": n_req,
        "expected_requests": n_req,
        "complete_requests": n_req,
        "finish_reasons": {"length": n_req},
        "workload_complete": True,
        "expected_output_tokens": n_req * 256,
        "output_spread": 0,
        "prompt_source": prompt_source,
        "smoke_random": is_random,
        "prompts_sha256": None if is_random else (sha or prompts_sha),
        "state_buffers": 457,
        "host_blocks": 0,
        "host_state_buffers": 0,
        "kv_blocks": 186108 if draft == 0 else 168138,
        "input_tokens": 262144,
        "output_tokens": n_req * 256,
        "output_tokens_sha256": out_sha or (f"{workload.lower()}" * 64),
        "output_tokens_per_second": 1000.0,
        "ttft_median": 0.1,
        "itl_median_ms": 10.0,
        "acceptance_by_depth": [0.8] * draft,
        "draft": draft,
    }

def write_suite(d, overrides=None, **kw):
    d.mkdir(parents=True, exist_ok=True)
    overrides = overrides or {}
    for w in ("B", "C"):
        for k in (0, 1, 2, 3):
            row = make_row(w, k, **kw)
            row.update(overrides.get((w, k), {}))
            (d / f"serve_{w.lower()}_d{k}.jsonl").write_text(json.dumps(row) + "\n")

def run_check(d, extra):
    out = d / "serve_drafts.json"
    cmd = [
        sys.executable, "-I", checker,
        "--out-dir", str(d), "--summary", str(out),
        "--workloads", "B,C", "--drafts", "0 1 2 3", "--concurrency", "128",
        "--prefill-chunk", "512", "--step-tokens", "2048",
        "--max-model-len", "1048576", "--seats", "128", "--block-size", "16",
        *extra,
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    return res.returncode, json.loads(out.read_text()), res.stdout + res.stderr

# 1. Passing natural prompts at matched 128 on deployed hybrid+overlap fast path.
d1 = root / "natural"
write_suite(d1)
rc, s, txt = run_check(d1, ["--hybrid", "on", "--dn-overlap", "on", "--prompts", str(prompts_file)])
assert rc == 0 and s["ok"] and not s["smoke_random"] and s["prompt_source"] == "prompts_file", (rc, s, txt)
assert s["workloads"]["B"]["128"]["output_identity_ok"] and s["workloads"]["C"]["128"]["output_identity_ok"]

# 2. Passing random smoke run is explicitly identified as smoke_random=True.
d2 = root / "random"
write_suite(d2, prompt_source="random_ids")
rc, s, txt = run_check(d2, ["--hybrid", "on", "--dn-overlap", "on", "--prompt-source", "random_ids"])
assert rc == 0 and s["ok"] and s["smoke_random"] and s["prompt_source"] == "random_ids" and "SMOKE/RANDOM_IDS" in txt, (rc, s, txt)

# 3. Passing explicit serial control run.
d3 = root / "serial"
write_suite(d3, hybrid="off", dn_overlap="off", chunked_rows=0)
rc, s, txt = run_check(d3, ["--hybrid", "off", "--dn-overlap", "off", "--prompts", str(prompts_file)])
assert rc == 0 and s["ok"] and s["expected_config"]["chunk_grid"] is None, (rc, s, txt)

# 4. Counterexample: output_tokens_sha256 mismatch between d=0 and d=3.
d4 = root / "bad-hash"
write_suite(d4, overrides={("C", 3): {"output_tokens_sha256": "0" * 64}})
rc, s, _ = run_check(d4, ["--hybrid", "on", "--dn-overlap", "on", "--prompts", str(prompts_file)])
assert rc != 0 and not s["ok"] and not s["workloads"]["C"]["128"]["output_identity_ok"], (rc, s)

# 5. Counterexample: config mismatch across drafts (prefill_chunk drifted).
d5 = root / "bad-cfg"
write_suite(d5, overrides={("B", 2): {"prefill_chunk": 256}})
rc, s, _ = run_check(d5, ["--hybrid", "on", "--dn-overlap", "on", "--prompts", str(prompts_file)])
assert rc != 0 and not s["ok"] and not s["workloads"]["B"]["128"]["config_matched"], (rc, s)

# 6. Counterexample: hybrid=on expected but chunked_rows == 0 (silent fallback).
d6 = root / "bad-exercise"
write_suite(d6, overrides={("B", 1): {"chunked_steps": 0, "chunked_rows": 0, "chunked_tokens": 0}})
rc, s, _ = run_check(d6, ["--hybrid", "on", "--dn-overlap", "on", "--prompts", str(prompts_file)])
assert rc != 0 and not s["ok"] and any("hybrid on" in f for f in s["failures"]), (rc, s)

# 7. Counterexample: hybrid=off expected but chunked_rows > 0.
d7 = root / "bad-serial"
write_suite(d7, hybrid="off", dn_overlap="off", chunked_rows=0, overrides={("B", 0): {"chunked_rows": 4}})
rc, s, _ = run_check(d7, ["--hybrid", "off", "--dn-overlap", "off", "--prompts", str(prompts_file)])
assert rc != 0 and not s["ok"] and any("hybrid off" in f for f in s["failures"]), (rc, s)

# 8. Counterexample: dn_overlap=on expected but JSONL reports off.
d8 = root / "bad-overlap"
write_suite(d8, overrides={("C", 1): {"dn_overlap": "off"}})
rc, s, _ = run_check(d8, ["--hybrid", "on", "--dn-overlap", "on", "--prompts", str(prompts_file)])
assert rc != 0 and not s["ok"] and any("dn_overlap" in f for f in s["failures"]), (rc, s)

# 9. Counterexample: every draft generated nothing (identical empty streams and hashes).
d9 = root / "bad-empty"
empty = {(w, k): {"output_tokens": 0, "complete_requests": 0, "workload_complete": False,
                  "finish_reasons": {"kv_exhausted": 256 if w == "B" else 896},
                  "output_tokens_sha256": "e" * 64}
         for w in ("B", "C") for k in (0, 1, 2, 3)}
write_suite(d9, overrides=empty)
rc, s, _ = run_check(d9, ["--hybrid", "on", "--dn-overlap", "on", "--prompts", str(prompts_file)])
assert rc != 0 and not s["ok"] and s["workloads"]["B"]["128"]["output_identity_ok"], (rc, s)
assert any("incomplete workload" in f for f in s["failures"]), (rc, s)

# 10. Counterexample: rows self-consistently report a short run (KV-exhausted requests and
# shrunken expectations): the workload file's counts still apply.
d10 = root / "bad-short"
short = {(w, k): {"requests": 200, "expected_requests": 200, "complete_requests": 200,
                  "output_tokens": 200 * 256, "expected_output_tokens": 200 * 256,
                  "finish_reasons": {"length": 200}}
         for w in ("B",) for k in (0, 1, 2, 3)}
write_suite(d10, overrides=short)
rc, s, _ = run_check(d10, ["--hybrid", "on", "--dn-overlap", "on", "--prompts", str(prompts_file)])
assert rc != 0 and not s["ok"] and any("B c=128" in f and "incomplete workload" in f for f in s["failures"]), (rc, s)
assert not any(f.startswith("C ") for f in s["failures"]), s["failures"]

# 11. Counterexample: one request cut short by an exhausted KV pool (all totals otherwise kept).
d11 = root / "bad-kv"
write_suite(d11, overrides={("C", 2): {"complete_requests": 895, "workload_complete": False,
                                       "finish_reasons": {"length": 895, "kv_exhausted": 1}}})
rc, s, _ = run_check(d11, ["--hybrid", "on", "--dn-overlap", "on", "--prompts", str(prompts_file)])
assert rc != 0 and any("C c=128 d=2" in f and "finish_reasons" in f for f in s["failures"]), (rc, s)

# 12. Counterexample: rows from before completion was recorded are refused, not trusted.
d12 = root / "bad-missing"
write_suite(d12)
for f in d12.glob("serve_b_d*.jsonl"):
    row = json.loads(f.read_text())
    for k in ("expected_requests", "complete_requests", "finish_reasons", "workload_complete",
              "expected_output_tokens"):
        row.pop(k)
    f.write_text(json.dumps(row) + "\n")
rc, s, _ = run_check(d12, ["--hybrid", "on", "--dn-overlap", "on", "--prompts", str(prompts_file)])
assert rc != 0 and any("complete_requests=None" in f for f in s["failures"]), (rc, s)
PY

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
