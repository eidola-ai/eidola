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
#   named only: pinned device_kernels device_regressions serve_drafts
#               serve_shapes serve_b_eager serve_profile qwen4_bench mma_probe
#               node_equal node_serve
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
# - `device_kernels` (named only): Qwen4's kernel families and its CUTLASS
#   GEMMs against their references (`tests/qwen4_ops.rs`,
#   `tests/qwen4_cutlass.rs`, `fast_bf16_configs_agree` among them);
# - `device_regressions` (named only): the device suites of the code Qwen4
#   shares: Qwen3.8's (`qwen_ops`, `qwen_tiny`, `qwen_fast`), MiMo's kernels,
#   graphs, invariance and drafting, DeepSeek's kernels and tiny model, the
#   sampler and the KV cipher;
# - `whole_compare`, `whole_health`, `whole_generate`
#   (`examples/qwen4_whole.rs`, every checkpoint file checked against its
#   recorded hash first, decode steps by $WHOLE_PATH, by default replayed, and
#   DeltaNet mode and step geometry by $QWEN4_HYBRID / $QWEN4_DN_OVERLAP /
#   $PREFILL_CHUNK / $STEP_TOKENS, as the serving steps take them, by default
#   the deployed fast path: hybrid on, dn-overlap on, 512 prefill chunks,
#   2,048-token steps, 16-position blocks):
#   the exact profile equal to the model crate's forward on the CPU at every
#   position of the 2,600-token passage and the drafter equal to the reference
#   executor's, the fast profile's distance from the exact one; the health
#   check in both profiles; greedy tokens equal at draft widths 0 to 3:
#   $OUT/whole/<phase>.json;
# - the serving steps (`examples/qwen4_serve_bench.rs`, the CUDA executor, the
#   fast profile, graphs on, blocks of 16, deployed fast path by default:
#   $QWEN4_HYBRID=on, $QWEN4_DN_OVERLAP=on, $PREFILL_CHUNK=512,
#   $STEP_TOKENS=2048, $MAX_MODEL_LEN=1048576, $SEATS=128) at concurrency
#   $CONCURRENCY (by default 1, 64, 128 and 256): `serve_b`, `serve_b_mtp`
#   workload B (1,024 in, 256 out, greedy) undrafted and drafting
#   $MTP_DEPTH (by default 3); `serve_c`, `serve_c_mtp` workload C (7-turn
#   conversations, each turn 1,760 tokens past the last, 256 out, temperature
#   1, top-p 0.95, top-k 20): $OUT/serve_*.jsonl, a line a concurrency;
# - `serve_drafts` (named only): repeatable sweep of B and C at matched
#   $DRAFTS_CONCURRENCY (by default 128, matching $SEATS=128) drafting each of
#   $SWEEP_DRAFTS (by default 0 1 2 3): $OUT/serve_{b,c}_d<k>.jsonl, followed by
#   `qwen4_drafts_check.py` verifying matched configuration, actual DeltaNet
#   exercise, prompt-source identification (natural prompts vs random-ID smoke),
#   and identical `output_tokens_sha256` across draft widths ($OUT/serve_drafts.json);
# - `serve_shapes` (named only): B and C undrafted at $SHAPES_CONCURRENCY (by
#   default 64 and 256) at each prefill chunk and step of $SWEEP_SHAPES
#   (`chunk:step` pairs, by default 256:2048 512:2048 1024:2048 2048:2048
#   1024:4096 2048:8192): $OUT/serve_{b,c}_p<chunk>_s<step>.jsonl;
# - `serve_b_eager` (named only): workload B drafting three, graphs off;
# - `serve_profile` (named only): Nsight Systems over each of $PROFILE_RUNS
#   (`workload:draft:concurrency`, by default B:3:1 B:3:128 B:0:1 B:0:128
#   C:0:128 C:3:128) under the same explicit fast-path and geometry settings as
#   the serving steps: $OUT/nsys/serve_<workload>_d<draft>_c<concurrency>;
# - `qwen4_bench` (named only): as in qwen4_probe_session.sh;
# - `mma_probe` (named only): whether a tensor-core product's bits depend on
#   its tiling (`examples/qwen4_mma_probe.rs`), a verdict a line:
#   $OUT/mma_probe.jsonl;
# - `node_equal` (named only): eidola-server-engine's device test
#   `real_qwen4_serves_what_the_executor_computes`, the node booted on
#   $CHECKPOINT in its profile with three drafts and graphs on, its answers to
#   the health prompts equal to the engine core's over the same executor;
# - `node_serve` (named only): the node's binary booted on $CHECKPOINT at the
#   committed deployment's sizing ($DEPLOYMENT's measured environment with
#   this machine's weights, kernels, storage, bind address, token and $GPU_CC,
#   and $NODE_SET's NAME=VALUE pairs), then through its HTTP API
#   (`qwen4_node.py check`): the health prompts, a short eval, and a burst of
#   $NODE_BURST requests of about 1,800 tokens (by default MAX_SEQS) with the
#   device's memory sampled, the pools and step scratch bound it logged, and a
#   check that the node did not fall back to serial DeltaNet when the sizing
#   fits the 64-position chunk grid: $OUT/node_serve.json, the node's log in
#   $OUT/logs/node_serve.server.log.
#
# Explicit DeltaNet and serving controls (shared across whole, serve*, and
# serve_profile; conflicting flags in SERVE_ARGS are refused rather than
# silently overriding):
#   QWEN4_HYBRID       on (default, deployed fast path) or off (serial control)
#   QWEN4_DN_OVERLAP   on or off (defaults to $QWEN4_HYBRID; on with hybrid=off
#                      is refused)
#   PREFILL_CHUNK      prefill chunk size (default 512; >= 64 with hybrid=on)
#   STEP_TOKENS        step token budget (default 2048; >= PREFILL_CHUNK)
#   MAX_MODEL_LEN      context length sizing step tables (default 1048576)
#   SEATS              concurrent request seats MAX_SEQS (default 128)
#   SERVE_ARGS         extra bench options (e.g. deployed B200 96 GiB device /
#                      112 GiB host pools: drafted `--kv-blocks 168138
#                      --state-buffers 457 --host-blocks 213608
#                      --host-state-buffers 419`; undrafted `--kv-blocks 186108
#                      --state-buffers 492 --host-blocks 236519
#                      --host-state-buffers 463`)
#
# PROMPTS, when set, names the reference runs' tokenised natural prompts
# (`{"b": [...], "conversations": [...]}`): recorded as `prompt_source:
# "prompts_file"`, `smoke_random: false` with `prompts_sha256`. When unset, the
# bench runs free smoke traffic over seeded random token ids (on which drafts
# are rarely accepted), explicitly identified in logs, JSONL output, and
# `serve_drafts.json` as `prompt_source: "random_ids"`, `smoke_random: true`.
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
DRAFTS_CONCURRENCY="${DRAFTS_CONCURRENCY:-${SWEEP_CONCURRENCY:-128}}"
SHAPES_CONCURRENCY="${SHAPES_CONCURRENCY:-${SWEEP_CONCURRENCY:-64,256}}"
MTP_DEPTH="${MTP_DEPTH:-3}"
WHOLE_PATH="${WHOLE_PATH:-replay}"
QWEN4_HYBRID="${QWEN4_HYBRID:-on}"
QWEN4_DN_OVERLAP="${QWEN4_DN_OVERLAP:-$QWEN4_HYBRID}"
PREFILL_CHUNK="${PREFILL_CHUNK:-512}"
STEP_TOKENS="${STEP_TOKENS:-2048}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-1048576}"
SEATS="${SEATS:-128}"
PROFILE_RUNS="${PROFILE_RUNS:-B:3:1 B:3:128 B:0:1 B:0:128 C:0:128 C:3:128}"
GOLDEN="$REPO/crates/eidola-engine-model/golden/qwen4/full_session.sh"
HASHES="$REPO/crates/eidola-engine-model/golden/qwen4/upstream-sha256.json"
DEPLOYMENT="${DEPLOYMENT:-$REPO/deploy/engine/qwen4-35b-a3b/b200x1/tinfoil-config.yml}"
NODE_TOOL="$HERE/qwen4_node.py"
DRAFTS_CHECK="$HERE/qwen4_drafts_check.py"
NODE_PORT="${NODE_PORT:-8091}"
NODE_BURST="${NODE_BURST:-}"
NODE_SET="${NODE_SET:-}"
GPU_CC="${GPU_CC:-not-required}"
PY="${PY:-python3}"
export CHECKPOINT PROMPTS CONCURRENCY DRAFTS_CONCURRENCY SHAPES_CONCURRENCY MTP_DEPTH \
    WHOLE_PATH QWEN4_HYBRID QWEN4_DN_OVERLAP PREFILL_CHUNK STEP_TOKENS MAX_MODEL_LEN SEATS \
    PROFILE_RUNS GOLDEN HASHES DEPLOYMENT NODE_TOOL DRAFTS_CHECK NODE_PORT NODE_BURST \
    NODE_SET GPU_CC PY

is_pos_int() { [[ "$1" =~ ^[1-9][0-9]*$ ]]; }

validate_session_config() {
    case "$QWEN4_HYBRID" in
        on|off) ;;
        *) die "QWEN4_HYBRID must be on or off (got '$QWEN4_HYBRID')" ;;
    esac
    case "$QWEN4_DN_OVERLAP" in
        on|off) ;;
        *) die "QWEN4_DN_OVERLAP must be on or off (got '$QWEN4_DN_OVERLAP')" ;;
    esac
    if [ "$QWEN4_HYBRID" = off ] && [ "$QWEN4_DN_OVERLAP" = on ]; then
        die "QWEN4_DN_OVERLAP=on conflicts with QWEN4_HYBRID=off"
    fi
    case "$WHOLE_PATH" in
        eager|direct|replay) ;;
        *) die "WHOLE_PATH must be eager, direct or replay (got '$WHOLE_PATH')" ;;
    esac
    is_pos_int "$PREFILL_CHUNK" || die "PREFILL_CHUNK must be a positive integer (got '$PREFILL_CHUNK')"
    is_pos_int "$STEP_TOKENS" || die "STEP_TOKENS must be a positive integer (got '$STEP_TOKENS')"
    is_pos_int "$MAX_MODEL_LEN" || die "MAX_MODEL_LEN must be a positive integer (got '$MAX_MODEL_LEN')"
    is_pos_int "$SEATS" || die "SEATS must be a positive integer (got '$SEATS')"
    [ "$STEP_TOKENS" -ge "$PREFILL_CHUNK" ] ||
        die "STEP_TOKENS ($STEP_TOKENS) must be at least PREFILL_CHUNK ($PREFILL_CHUNK)"
    [ "$SEATS" -ge 2 ] || die "SEATS ($SEATS) must be at least 2"
    if [ "$QWEN4_HYBRID" = on ] && { [ "$PREFILL_CHUNK" -lt 64 ] || [ "$STEP_TOKENS" -lt 64 ]; }; then
        die "QWEN4_HYBRID=on requires PREFILL_CHUNK ($PREFILL_CHUNK) and STEP_TOKENS ($STEP_TOKENS) >= 64 (set QWEN4_HYBRID=off for serial)"
    fi
    if [ -n "${SERVE_ARGS:-}" ]; then
        local tok flag
        for tok in $SERVE_ARGS; do
            flag="${tok%%=*}"
            case "$flag" in
                --hybrid|--dn-overlap)
                    die "set QWEN4_HYBRID / QWEN4_DN_OVERLAP instead of passing $flag in SERVE_ARGS (so whole, serve, and serve_profile stay consistent)" ;;
                --prefill-chunk|--step-tokens|--max-model-len|--seats|--prompts|--concurrency|--draft|--graphs|--profile|--executor)
                    die "set the dedicated session variable instead of passing $flag in SERVE_ARGS" ;;
            esac
        done
    fi
}

prompt_mode_note() {
    if [ -n "$PROMPTS" ]; then
        say "$1: natural prompts ($PROMPTS); hybrid=$QWEN4_HYBRID dn_overlap=$QWEN4_DN_OVERLAP chunk=$PREFILL_CHUNK step=$STEP_TOKENS ctx=$MAX_MODEL_LEN seats=$SEATS"
    else
        say "$1: smoke/random IDs (PROMPTS unset); hybrid=$QWEN4_HYBRID dn_overlap=$QWEN4_DN_OVERLAP chunk=$PREFILL_CHUNK step=$STEP_TOKENS ctx=$MAX_MODEL_LEN seats=$SEATS"
    fi
}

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
device_kernels() { device_tests qwen4_ops qwen4_cutlass; }
device_regressions() {
    device_tests qwen_ops qwen_tiny qwen_fast smoke sampler kv_cipher mimo_gemm mimo_moe_gemm \
        mimo_attention mimo_kv mimo_copy_rows mimo_qkv_rope_kv mimo_quant_ops mimo_moe_ops \
        mimo_preconditions mimo_graphs mimo_invariance mimo_drafting deepseek_ops \
        deepseek_gemm_ref deepseek_attention deepseek_index deepseek_tiny
}

# whole <phase>: the whole-model checks' phase.
whole() {
    [ -n "$DRY_RUN" ] || [ -f "$CHECKPOINT/golden/health-tokens.safetensors" ] ||
        die "no health-tokens.safetensors in $CHECKPOINT/golden (the fetch and tokens steps)"
    (cd "$REPO" && x cargo run --release --locked -p eidola-engine-cuda --example qwen4_whole -- \
        "$1" "$KERNELS" "$CHECKPOINT" "$OUT/whole" --hashes "$HASHES" --path "$WHOLE_PATH" \
        --hybrid "$QWEN4_HYBRID" --dn-overlap "$QWEN4_DN_OVERLAP" \
        --prefill-chunk "$PREFILL_CHUNK" --step-tokens "$STEP_TOKENS")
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

# The probe's CTA pairs run last; a run that ends in them (a fault, or a hang cut
# off after $PROBE_MINUTES) keeps every line before, and the step passes when the
# one-CTA phase finished.
mma_probe() {
    (cd "$REPO" && x cargo build --release --locked -p eidola-engine-cuda --example qwen4_mma_probe)
    local bin="$CARGO_TARGET_DIR/release/examples/qwen4_mma_probe" rc=0
    if [ -n "$DRY_RUN" ]; then
        x timeout "${PROBE_MINUTES:-10}m" "$bin" "$KERNELS"
        return 0
    fi
    timeout "${PROBE_MINUTES:-10}m" "$bin" "$KERNELS" > "$OUT/mma_probe.jsonl" || rc=$?
    cat "$OUT/mma_probe.jsonl"
    [ "$rc" -eq 0 ] || say "mma_probe: the probe exited $rc"
    grep -q '"line":"summary","phase":"one CTA"' "$OUT/mma_probe.jsonl" ||
        die "the probe did not finish its one-CTA phase"
}

# serve <name> <workload> <draft> <graphs> [concurrency, by default $CONCURRENCY]
#       [prefill_chunk, by default $PREFILL_CHUNK] [step_tokens, by default $STEP_TOKENS]
serve() {
    [ -n "$DRY_RUN" ] || [ -f "$CHECKPOINT/config.json" ] ||
        die "no checkpoint in $CHECKPOINT (the fetch step)"
    [ -n "$DRY_RUN" ] || [ -z "$PROMPTS" ] || [ -f "$PROMPTS" ] ||
        die "no prompts file at $PROMPTS"
    local conc="${5:-$CONCURRENCY}" chunk="${6:-$PREFILL_CHUNK}" step="${7:-$STEP_TOKENS}"
    prompt_mode_note "$1"
    local args=(--executor cuda --draft "$3" --graphs "$4" --profile fast
        --hybrid "$QWEN4_HYBRID" --dn-overlap "$QWEN4_DN_OVERLAP"
        --prefill-chunk "$chunk" --step-tokens "$step"
        --seats "$SEATS" --max-model-len "$MAX_MODEL_LEN"
        --concurrency "$conc")
    [ -z "$PROMPTS" ] || args+=(--prompts "$PROMPTS")
    # shellcheck disable=SC2206
    args+=(${SERVE_ARGS:-})
    (cd "$REPO" && x cargo run --release --locked -p eidola-engine-cuda --example qwen4_serve_bench -- \
        "$KERNELS" "$CHECKPOINT" "$OUT/$1.jsonl" "$2" "${args[@]}")
    [ -n "$DRY_RUN" ] || [ -s "$OUT/$1.jsonl" ] || die "$1 wrote no measurement"
}

serve_b() { serve serve_b B 0 on; }
serve_b_mtp() { serve serve_b_mtp B "$MTP_DEPTH" on; }
serve_c() { serve serve_c C 0 on; }
serve_c_mtp() { serve serve_c_mtp C "$MTP_DEPTH" on; }
serve_drafts() {
    local drafts="${SWEEP_DRAFTS:-0 1 2 3}" d
    prompt_mode_note "serve_drafts"
    for d in $drafts; do
        serve "serve_b_d$d" B "$d" on "$DRAFTS_CONCURRENCY"
        serve "serve_c_d$d" C "$d" on "$DRAFTS_CONCURRENCY"
    done
    local check_args=(--out-dir "$OUT" --summary "$OUT/serve_drafts.json"
        --workloads B,C --drafts "$drafts" --concurrency "$DRAFTS_CONCURRENCY"
        --hybrid "$QWEN4_HYBRID" --dn-overlap "$QWEN4_DN_OVERLAP"
        --prefill-chunk "$PREFILL_CHUNK" --step-tokens "$STEP_TOKENS"
        --max-model-len "$MAX_MODEL_LEN" --seats "$SEATS" --block-size 16)
    if [ -n "$PROMPTS" ]; then
        check_args+=(--prompts "$PROMPTS")
    else
        check_args+=(--prompt-source random_ids)
    fi
    x "$PY" -I "$DRAFTS_CHECK" "${check_args[@]}"
}
serve_shapes() {
    local shape chunk step
    for shape in ${SWEEP_SHAPES:-256:2048 512:2048 1024:2048 2048:2048 1024:4096 2048:8192}; do
        chunk="${shape%%:*}" step="${shape##*:}"
        is_pos_int "$chunk" && is_pos_int "$step" ||
            die "SWEEP_SHAPES entry '$shape' must be <chunk>:<step>"
        [ "$step" -ge "$chunk" ] ||
            die "SWEEP_SHAPES entry '$shape': step ($step) below chunk ($chunk)"
        if [ "$QWEN4_HYBRID" = on ] && { [ "$chunk" -lt 64 ] || [ "$step" -lt 64 ]; }; then
            die "SWEEP_SHAPES entry '$shape' conflicts with QWEN4_HYBRID=on (needs >= 64; set QWEN4_HYBRID=off for serial)"
        fi
        serve "serve_b_p${chunk}_s$step" B 0 on "$SHAPES_CONCURRENCY" "$chunk" "$step"
        serve "serve_c_p${chunk}_s$step" C 0 on "$SHAPES_CONCURRENCY" "$chunk" "$step"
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
    [ -n "$DRY_RUN" ] || [ -z "$PROMPTS" ] || [ -f "$PROMPTS" ] ||
        die "no prompts file at $PROMPTS"
    prompt_mode_note "serve_profile"
    mkdir -p "$OUT/nsys"
    local bin="$CARGO_TARGET_DIR/release/examples/qwen4_serve_bench" run w d c name common=()
    common=(--profile fast --hybrid "$QWEN4_HYBRID" --dn-overlap "$QWEN4_DN_OVERLAP"
        --prefill-chunk "$PREFILL_CHUNK" --step-tokens "$STEP_TOKENS"
        --seats "$SEATS" --max-model-len "$MAX_MODEL_LEN")
    [ -z "$PROMPTS" ] || common+=(--prompts "$PROMPTS")
    # shellcheck disable=SC2206
    common+=(${SERVE_ARGS:-})
    for run in $PROFILE_RUNS; do
        IFS=: read -r w d c <<<"$run"
        name="serve_$(echo "$w" | tr 'A-Z' 'a-z')_d${d}_c$c"
        x "$nsys" profile --trace cuda --cuda-graph-trace node -o "$OUT/nsys/$name" -f true \
            "$bin" "$KERNELS" "$CHECKPOINT" "$OUT/nsys/$name.jsonl" "$w" \
            --executor cuda --draft "$d" --graphs on --concurrency "$c" "${common[@]}"
        [ -n "$DRY_RUN" ] || "$nsys" stats --report cuda_gpu_kern_sum,cuda_api_sum --format csv \
            --output "$OUT/nsys/$name" "$OUT/nsys/$name.nsys-rep" >/dev/null ||
            echo "nsys stats of $name failed; the report is kept" >&2
    done
}

# The deployment's weights hash, or $WEIGHTS_SHA256.
node_weights() {
    if [ -n "${WEIGHTS_SHA256:-}" ]; then echo "$WEIGHTS_SHA256"; return 0; fi
    sed -n 's/^ *- ENGINE_WEIGHTS_SHA256: "\([0-9a-f]*\)"$/\1/p' "$DEPLOYMENT"
}

node_equal() {
    [ -n "$DRY_RUN" ] || [ -f "$CHECKPOINT/config.json" ] ||
        die "no checkpoint in $CHECKPOINT (the fetch step)"
    local log="$OUT/node_equal.txt"
    (cd "$REPO" && x env EIDOLA_TEST_QWEN4_WEIGHTS="$CHECKPOINT" \
        EIDOLA_TEST_QWEN4_WEIGHTS_SHA256="$(node_weights)" EIDOLA_ENGINE_CUDA_GRAPHS=on \
        cargo test --release --locked -p eidola-server-engine --features cuda --test cuda \
        real_qwen4_serves_what_the_executor_computes -- --nocapture --test-threads 1) 2>&1 | tee "$log"
    [ -n "$DRY_RUN" ] || ! grep -q 'skipped:' "$log" || die "the node's device test skipped"
}

# stop_group <pid file>: the process group it names, TERM then KILL.
stop_group() {
    [ -f "$1" ] || return 0
    local pid; pid="$(cat "$1")"
    if kill -0 "$pid" 2>/dev/null; then
        kill -TERM -- "-$pid" 2>/dev/null || kill -TERM "$pid" 2>/dev/null || true
        local i
        for i in $(seq 1 120); do kill -0 "$pid" 2>/dev/null || break; sleep 1; done
        kill -KILL -- "-$pid" 2>/dev/null || true
    fi
    rm -f "$1"
}

node_serve() {
    [ -n "$DRY_RUN" ] || [ -f "$CHECKPOINT/config.json" ] ||
        die "no checkpoint in $CHECKPOINT (the fetch step)"
    (cd "$REPO" && x cargo build --release --locked -p eidola-server-engine --features cuda \
        --bin eidola-server-engine)
    local bin="$CARGO_TARGET_DIR/release/eidola-server-engine" token weights
    token="$("$PY" -I -c 'import secrets; print(secrets.token_urlsafe(32))')"
    weights="$(node_weights)"
    local sets=(--set "WEIGHTS_DIR=$CHECKPOINT" --set "WEIGHTS_SHA256=$weights"
        --set "KERNELS_DIR=$KERNELS" --set WEIGHTS_STORAGE=dev-writable
        --set "BIND_ADDR=127.0.0.1:$NODE_PORT" --set "GATEWAY_TOKEN=$token" --set "GPU_CC=$GPU_CC")
    local pair overrides=()
    for pair in $NODE_SET; do overrides+=(--set "$pair"); done
    local env
    mapfile -t env < <("$PY" -I "$NODE_TOOL" env --config "$DEPLOYMENT" "${sets[@]}" "${overrides[@]}")
    [ "${#env[@]}" -gt 10 ] || die "no environment from $DEPLOYMENT"
    # The driver's libraries, where an image keeps them off the loader's default path.
    [ -n "${LD_LIBRARY_PATH:-}" ] && env+=(LD_LIBRARY_PATH="$LD_LIBRARY_PATH")
    local server_log="$OUT/logs/node_serve.server.log" pid=0
    if [ -n "$DRY_RUN" ]; then
        x env -i PATH="$PATH" "${env[@]}" "$bin"
    else
        setsid env -i PATH="$PATH" "${env[@]}" "$bin" > "$server_log" 2>&1 < /dev/null &
        echo $! > "$OUT/node_serve.pid"
        trap 'stop_group "$OUT/node_serve.pid"' EXIT
        pid="$(cat "$OUT/node_serve.pid")"
        say "node: pid $pid, log $server_log"
    fi
    local burst=()
    [ -z "$NODE_BURST" ] || burst=(--burst "$NODE_BURST")
    x "$PY" -I "$NODE_TOOL" check --config "$DEPLOYMENT" --base "http://127.0.0.1:$NODE_PORT" \
        --set "WEIGHTS_SHA256=$weights" "${overrides[@]}" \
        --token "$token" --log "$server_log" --out "$OUT/node_serve.json" \
        --pid "$pid" ${burst[@]+"${burst[@]}"}
    [ -n "$DRY_RUN" ] || tail -5 "$server_log"
}

validate_session_config
UNMARKED=" setup build kernels_build fetch summary "
main "facts setup build kernels_build kernels fetch tokens device_suites whole_compare whole_health whole_generate serve_b serve_b_mtp serve_c serve_c_mtp summary" \
    "pinned device_kernels device_regressions serve_drafts serve_shapes serve_b_eager serve_profile qwen4_bench mma_probe node_equal node_serve" "$@"
