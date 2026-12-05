#!/usr/bin/env bash
# The released checkpoint: the pinned reference, the reference as released on
# a GPU over two paths, the health check, and our forward against them.
#
#   full_session.sh <step> [...]     steps: setup setup-gpu fetch tokens pinned-prefix pinned health released released-steps health-released compare rust summary
#   full_session.sh all              every step this machine can run, in that order
#   DRY_RUN=1 full_session.sh all    print what each step would run, run nothing
#
# Run from a checkout of this repository on a Linux machine with Docker. The
# Python tooling runs only in containers of one pinned image (IMAGE): the CPU
# steps in this directory's locked project, the GPU steps (DEVICE=cuda, one
# NVIDIA GPU with the container toolkit) in a venv of the pins below. With
# DEVICE=cpu (the default) the GPU steps are skipped. Every step is idempotent
# and resumable: a finished step leaves a marker under $OUT/done/ and is
# skipped on a rerun (delete the marker to repeat it). A step that fails exits
# non-zero, leaves no marker and stops the session; everything it printed is
# in $OUT/logs/<step>.log.
#
# Every checkpoint file is checked against the recorded upstream hashes
# (upstream-sha256.json) before it gets the name anything loads, and again by
# every step that reads it.
#
# Environment (all optional):
#   WORK          scratch: results                                  (default ~/eidola-qwen4)
#   CKPT          the whole checkpoint, pre-fetched or to fetch into (default $WORK/checkpoint)
#   OUT           results                                           (default $WORK/out)
#   DEVICE        cpu or cuda                                       (default cpu)
#   TORCH_INDEX   PyTorch wheel index for this machine's CUDA        (default .../whl/cu130)
#   STEP_SECONDS  each step's time limit                            (default 21600)
#   DRY_RUN       1 prints the commands and runs none
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/../../../.." && pwd)"
WORK="${WORK:-$HOME/eidola-qwen4}"
CKPT="${CKPT:-$WORK/checkpoint}"
OUT="${OUT:-$WORK/out}"
DEVICE="${DEVICE:-cpu}"
TORCH_INDEX="${TORCH_INDEX:-https://download.pytorch.org/whl/cu130}"
STEP_SECONDS="${STEP_SECONDS:-21600}"
DRY_RUN="${DRY_RUN:-0}"
# python:3.12-slim (3.12.16, trixie), the multi-platform index.
IMAGE=python:3.12-slim@sha256:5b5fe805d367f8f5a359ded6ab2652b7f9a206453ee6ee789c0045ba6ec15016
UV=uv==0.11.6
GPU_PINS="torch==2.14.0 transformers==5.26.0 accelerate==1.16.0 kernels==0.19.1 numpy==2.3.4 tiktoken==0.12.0 xgrammar==0.2.9"
REL=crates/eidola-engine-model/golden/qwen4
export PATH="$HOME/.cargo/bin:$PATH"
export HERE ROOT WORK CKPT OUT DEVICE TORCH_INDEX STEP_SECONDS DRY_RUN IMAGE UV GPU_PINS REL

case "$DEVICE" in cpu|cuda) ;; *) echo "DEVICE is cpu or cuda, not $DEVICE" >&2; exit 2 ;; esac
mkdir -p "$WORK" "$CKPT" "$OUT/done" "$OUT/logs"

say() { printf '%s %s\n' "$(date +%H:%M:%S)" "$*"; }
die() { say "FAILED: $*" >&2; exit 1; }

# run <command...>: run it, or under DRY_RUN print it.
run() {
    if [ "$DRY_RUN" = 1 ]; then printf 'would run:'; printf ' %q' "$@"; printf '\n'; return 0; fi
    "$@"
}

dk() { if docker info >/dev/null 2>&1; then docker "$@"; else sudo docker "$@"; fi; }

# container [docker options] -- command...: one disposable container of the
# pinned image, the repository read-only, the checkpoint read-write (goldens
# go to $CKPT/golden), the venvs and caches in named volumes.
container() {
    local opts=()
    while [ "$1" != -- ]; do opts+=("$1"); shift; done
    shift
    run dk run --rm --network host ${opts[@]+"${opts[@]}"} \
        -v "$ROOT:/repo:ro" -v "$CKPT:/ckpt" -v q4-venv:/venv -v q4-venv-gpu:/venv-gpu -v q4-cache:/cache \
        -e UV_PROJECT_ENVIRONMENT=/venv -e UV_CACHE_DIR=/cache -e PYTHONDONTWRITEBYTECODE=1 -e HF_HOME=/cache/hf \
        -w "/repo/$REL" "$IMAGE" "$@"
}

# The CPU tooling: this directory's locked project.
cpu_py() { container -- sh -c "pip -q install $UV && timeout $STEP_SECONDS uv run --frozen --no-sync python -I $*"; }

# The GPU tooling: the released model's own dispatch. Triton compiles a
# helper with the system C compiler at run time, which the image lacks.
gpu_py() {
    container --gpus all -- sh -c "( command -v cc >/dev/null || ( apt-get update -qq && apt-get install -y -qq gcc libc6-dev >/dev/null ) ) \
        && timeout $STEP_SECONDS /venv-gpu/bin/python -I $*"
}

# run_step <name> <function>: skip when done, log, mark, fail loudly.
run_step() {
    local name="$1" fn="$2"
    if [ -e "$OUT/done/$name" ]; then say "$name: already done"; return 0; fi
    say "$name: start"
    local began=$SECONDS status
    set +e
    bash -euo pipefail -c "$(declare -f); $fn" 2>&1 | tee "$OUT/logs/$name.log"
    status=${PIPESTATUS[0]}
    set -e
    [ "$status" -eq 0 ] || die "$name exited with $status (see $OUT/logs/$name.log)"
    if [ "$DRY_RUN" = 1 ]; then say "$name: dry run, no marker"; return 0; fi
    touch "$OUT/done/$name"
    say "$name: done in $((SECONDS - began)) s"
}

setup() {
    command -v docker >/dev/null || die "Docker is not installed"
    run dk pull "$IMAGE"
    container -- sh -c "pip -q install $UV && uv sync --frozen && /venv/bin/python -c 'import torch, transformers; print(torch.__version__, transformers.__version__)'"
    command -v cargo >/dev/null || run sh -c 'curl --proto =https --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --default-toolchain none'
    command -v cc >/dev/null || die "no C compiler (the Rust build links with cc)"
    [ -x /usr/bin/time ] || die "no /usr/bin/time (the rust step records peak memory with it)"
}

# The GPU tooling's venv: a step of its own, so a session resumed on a GPU
# after a CPU-only run still builds it. `--no-config`: this directory's
# project settings (which drop `kernels` from the CPU lock) must not reach it.
setup_gpu() {
    [ "$DRY_RUN" = 1 ] || command -v nvidia-smi >/dev/null || die "nvidia-smi not found: no NVIDIA driver"
    run nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
    container --gpus all -- sh -c "pip -q install $UV && ( [ -x /venv-gpu/bin/python ] || uv venv --no-config /venv-gpu --python 3.12 ) \
        && uv pip install --no-config --python /venv-gpu/bin/python --index-url $TORCH_INDEX torch==2.14.0 \
        && uv pip install --no-config --python /venv-gpu/bin/python $GPU_PINS \
        && /venv-gpu/bin/python -c 'import torch; assert torch.cuda.is_available(), \"PyTorch sees no CUDA device\"; print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name(0))'"
}

fetch() { cpu_py fetch_checkpoint.py --dir /ckpt --truncation full; }

# The health check's token sequences, from the checkpoint's own tokenizer.
tokens() { cpu_py health_check.py --dir /ckpt --tokens-only; }

# The pinned reference over the first four layers: a quick first golden.
pinned_prefix() { cpu_py real_golden.py --dir /ckpt --layers 4 --mode pinned; }

# The pinned reference at full depth, with the drafter: what our forward must
# equal bit for bit.
pinned() { cpu_py real_golden.py --dir /ckpt --layers 40 --mode pinned; }

# The pinned reference's health.
health() { cpu_py health_check.py --dir /ckpt --mode pinned; }

# The reference as released on the GPU, the passage as one call, then a
# 2,048-token call and one token per call.
released() { gpu_py real_golden.py --dir /ckpt --layers 40 --mode released --device cuda --path call; }
released_steps() { gpu_py real_golden.py --dir /ckpt --layers 40 --mode released --device cuda --path steps; }
health_released() { gpu_py health_check.py --dir /ckpt --mode released --device cuda; }

# Router and indexer flip rates: the release against itself, and the pinned
# reference against each of its paths.
compare() {
    local g=/ckpt/golden
    cpu_py compare_goldens.py $g/reference-released-call-L40.safetensors $g/reference-released-steps-L40.safetensors \
        --out $g/compare-released-call-steps.json
    cpu_py compare_goldens.py $g/reference-pinned-call-L40.safetensors $g/reference-released-call-L40.safetensors \
        --out $g/compare-pinned-released-call.json
    cpu_py compare_goldens.py $g/reference-pinned-call-L40.safetensors $g/reference-released-steps-L40.safetensors \
        --out $g/compare-pinned-released-steps.json
}

# Our forward against the goldens (four layers, then all 40) and its health.
rust() {
    cd "$ROOT"
    run cargo build --release -p eidola-engine-model --tests
    for layers in 4 40; do
        run env EIDOLA_QWEN4_DIR="$CKPT" EIDOLA_QWEN4_LAYERS=$layers /usr/bin/time -v timeout "$STEP_SECONDS" \
            cargo test --release -p eidola-engine-model --test qwen4_real -- --ignored --nocapture --test-threads 1
    done
    run env EIDOLA_QWEN4_DIR="$CKPT" /usr/bin/time -v timeout "$STEP_SECONDS" \
        cargo test --release -p eidola-engine-model --test qwen4_health -- --ignored --nocapture
}

summary() {
    [ "$DRY_RUN" = 1 ] && { say "summary: dry run"; return 0; }
    {
        for f in "$OUT"/logs/*.log; do
            echo "== $(basename "$f" .log)"
            grep -E 'accuracy|capital|flip|agreement|differ|FAILED|healthy|peak RSS|Maximum resident|wrote|test result' "$f" || true
        done
    } > "$OUT/summary.txt"
    cat "$OUT/summary.txt"
    for f in "$OUT"/logs/*.log; do
        local step; step="$(basename "$f" .log)"
        [ "$step" = summary ] || [ -e "$OUT/done/$step" ] || die "$step has a log and no done marker"
    done
}

STEPS=(setup setup-gpu fetch tokens pinned-prefix pinned health released released-steps health-released compare rust summary)
gpu_only() { case "$1" in setup-gpu|released|released-steps|health-released|compare) return 0 ;; *) return 1 ;; esac; }
[ $# -gt 0 ] || { sed -n '2,30p' "$0"; exit 2; }
for arg in "$@"; do
    if [ "$arg" = all ]; then
        for s in "${STEPS[@]}"; do
            if gpu_only "$s" && [ "$DEVICE" != cuda ]; then say "$s: needs DEVICE=cuda; not run"; continue; fi
            run_step "$s" "${s//-/_}"
        done
        continue
    fi
    printf '%s\n' "${STEPS[@]}" | grep -qx -- "$arg" || die "unknown step $arg"
    if gpu_only "$arg" && [ "$DEVICE" != cuda ]; then die "$arg needs DEVICE=cuda"; fi
    run_step "$arg" "${arg//-/_}"
done
