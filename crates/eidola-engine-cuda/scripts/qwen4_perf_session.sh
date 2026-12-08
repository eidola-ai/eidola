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
#   (`tests/qwen4_fast.rs`), plus the chunked boundary replay checks
#   (`tests/qwen4_gdn.rs`), eagerly and with uniform decode steps on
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
# - `serve_drafts` (named only): B and C at $SWEEP_CONCURRENCY (by default
#   64) drafting each of $SWEEP_DRAFTS (by default 0 to 3):
#   $OUT/serve_{b,c}_d<k>.jsonl;
# - `serve_shapes` (named only): B and C undrafted at $SWEEP_CONCURRENCY (by
#   default 64 and 256) at each prefill chunk and step of $SWEEP_SHAPES
#   (`chunk:step` pairs, by default 256:2048 512:2048 1024:2048 2048:2048
#   1024:4096 2048:8192): $OUT/serve_{b,c}_p<chunk>_s<step>.jsonl;
# - `serve_b_eager` (named only): workload B drafting three, graphs off;
# - `serve_profile` (named only): Nsight Systems over each of $PROFILE_RUNS
#   (`workload:draft:concurrency`, by default B:3:1 B:3:64 B:0:1 B:0:256
#   C:0:64 C:3:64): $OUT/nsys/serve_<workload>_d<draft>_c<concurrency>;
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
#   device's memory sampled, the pools and step scratch bound it logged:
#   $OUT/node_serve.json, the node's log in $OUT/logs/node_serve.server.log.
#
# MAX_MODEL_LEN, when set, is the serving and profile steps' context (the
# deployment's is 1048576; by default each workload's longest sequence), which
# sizes the tables every step builds. SERVE_ARGS, when set, are more bench
# options for those steps. `--chunked-prefill on|off` compares the two fast
# forwards on the same build, with 64-token blocks and lagging replay in both.
# The deployment's drafting device pools are `--kv-blocks 39062
# --state-buffers 434` at 128 seats, and its host tier is `--host-blocks 54607
# --host-state-buffers 428`.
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
DEPLOYMENT="${DEPLOYMENT:-$REPO/deploy/engine/qwen4-35b-a3b/b200x1/tinfoil-config.yml}"
NODE_TOOL="$HERE/qwen4_node.py"
NODE_PORT="${NODE_PORT:-8091}"
NODE_BURST="${NODE_BURST:-}"
NODE_SET="${NODE_SET:-}"
GPU_CC="${GPU_CC:-not-required}"
PY="${PY:-python3}"
export CHECKPOINT PROMPTS CONCURRENCY MTP_DEPTH WHOLE_PATH GOLDEN HASHES DEPLOYMENT NODE_TOOL \
    NODE_PORT NODE_BURST NODE_SET GPU_CC PY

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

device_suites() { device_tests qwen4_tiny qwen4_fast qwen4_gdn; }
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
#       [bench option ...]
serve() {
    [ -n "$DRY_RUN" ] || [ -f "$CHECKPOINT/config.json" ] ||
        die "no checkpoint in $CHECKPOINT (the fetch step)"
    local args=(--executor cuda --draft "$3" --graphs "$4" --profile fast --concurrency "${5:-$CONCURRENCY}")
    [ -z "$PROMPTS" ] || args+=(--prompts "$PROMPTS")
    [ -z "${MAX_MODEL_LEN:-}" ] || args+=(--max-model-len "$MAX_MODEL_LEN")
    # shellcheck disable=SC2206
    args+=(${SERVE_ARGS:-} "${@:6}")
    (cd "$REPO" && x cargo run --release --locked -p eidola-engine-cuda --example qwen4_serve_bench -- \
        "$KERNELS" "$CHECKPOINT" "$OUT/$1.jsonl" "$2" "${args[@]}")
    [ -n "$DRY_RUN" ] || [ -s "$OUT/$1.jsonl" ] || die "$1 wrote no measurement"
}

serve_b() { serve serve_b B 0 on; }
serve_b_mtp() { serve serve_b_mtp B "$MTP_DEPTH" on; }
serve_c() { serve serve_c C 0 on; }
serve_c_mtp() { serve serve_c_mtp C "$MTP_DEPTH" on; }
serve_drafts() {
    local d
    for d in ${SWEEP_DRAFTS:-0 1 2 3}; do
        serve "serve_b_d$d" B "$d" on "${SWEEP_CONCURRENCY:-64}"
        serve "serve_c_d$d" C "$d" on "${SWEEP_CONCURRENCY:-64}"
    done
}
serve_shapes() {
    local shape chunk step
    for shape in ${SWEEP_SHAPES:-256:2048 512:2048 1024:2048 2048:2048 1024:4096 2048:8192}; do
        chunk="${shape%%:*}" step="${shape##*:}"
        serve "serve_b_p${chunk}_s$step" B 0 on "${SWEEP_CONCURRENCY:-64,256}" \
            --prefill-chunk "$chunk" --step-tokens "$step"
        serve "serve_c_p${chunk}_s$step" C 0 on "${SWEEP_CONCURRENCY:-64,256}" \
            --prefill-chunk "$chunk" --step-tokens "$step"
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
    local bin="$CARGO_TARGET_DIR/release/examples/qwen4_serve_bench" run w d c name prompts=()
    [ -z "$PROMPTS" ] || prompts=(--prompts "$PROMPTS")
    [ -z "${MAX_MODEL_LEN:-}" ] || prompts+=(--max-model-len "$MAX_MODEL_LEN")
    # shellcheck disable=SC2206
    prompts+=(${SERVE_ARGS:-})
    for run in ${PROFILE_RUNS:-B:3:1 B:3:64 B:0:1 B:0:256 C:0:64 C:3:64}; do
        IFS=: read -r w d c <<<"$run"
        name="serve_$(echo "$w" | tr 'A-Z' 'a-z')_d${d}_c$c"
        x "$nsys" profile --trace cuda --cuda-graph-trace node -o "$OUT/nsys/$name" -f true \
            "$bin" "$KERNELS" "$CHECKPOINT" "$OUT/nsys/$name.jsonl" "$w" \
            --executor cuda --draft "$d" --graphs on --concurrency "$c" ${prompts[@]+"${prompts[@]}"}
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
        real_qwen4_serves_what_the_executor_computes -- --nocapture --test-threads 1) | tee "$log"
    [ -n "$DRY_RUN" ] || ! grep -q '^skipped:' "$log" || die "the node's device test skipped"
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
    local pair
    for pair in $NODE_SET; do sets+=(--set "$pair"); done
    local env
    mapfile -t env < <("$PY" -I "$NODE_TOOL" env --config "$DEPLOYMENT" "${sets[@]}")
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
        --token "$token" --weights "$weights" --log "$server_log" --out "$OUT/node_serve.json" \
        --pid "$pid" ${burst[@]+"${burst[@]}"}
    [ -n "$DRY_RUN" ] || tail -5 "$server_log"
}

UNMARKED=" setup build kernels_build fetch summary "
main "facts setup build kernels_build kernels fetch tokens device_suites whole_compare whole_health whole_generate serve_b serve_b_mtp serve_c serve_c_mtp summary" \
    "pinned device_kernels device_regressions serve_drafts serve_shapes serve_b_eager serve_profile qwen4_bench mma_probe node_equal node_serve" "$@"
