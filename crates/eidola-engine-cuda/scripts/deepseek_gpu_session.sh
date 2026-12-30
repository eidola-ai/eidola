#!/usr/bin/env bash
# One GPU session for the DeepSeek-V4.1 kernels and executor: every device
# test of this crate that needs no checkpoint, in order, unattended.
#
#   deepseek_gpu_session.sh [step ...]        (no argument: every step, in order)
#
#   steps: facts setup build kernels ds_ops ds_gemm_ref ds_gemm ds_gemm_bench
#          ds_attention ds_index ds_tiny ds_tiny_banded ds_tiny_drafting
#          ds_tiny_memory summary
#   named only:  ds_gemm_profile
#   with the released checkpoint (never run by default; name them):
#          halves_build halves_encoder halves_decoder halves_reference
#          halves_invariance halves_banded
#
# `ds_gemm` is the quantised GEMMs on tensor cores: the probe of their block
# product, both forms against the scalar reference in every block shape, and
# their batch invariance (`ds_gemm.json`); `ds_gemm_bench` times every form
# and block shape per row count (`ds_gemm_bench.txt`, and its JSON lines in
# `ds_gemm_bench.jsonl`). The GEMMs alone, as one command:
#
#   deepseek_gpu_session.sh setup build kernels ds_gemm ds_gemm_bench summary
#
# `ds_gemm_profile` (never run by default; name it) profiles the tensor-core
# GEMMs with NVIDIA Nsight Compute, installing it from NVIDIA's apt repository
# when no `ncu` is found: both forms of `wo_b` (5120 × 8192) and `wq_b`
# (32768 × 1280) at 1 and 8 rows in the split block and the 8-row tile, and
# the routed experts' gate and up at 1 token and at 4,096 tokens (about 64
# rows an expert) in every block shape, each launched once
# (`ds_gemm_bench --once`). `ncu` runs under sudo (profiling counters are
# for administrators unless the driver allows them to all users), with the
# speed-of-light, memory, launch, occupancy, warp-state, scheduler,
# instruction and source-counter sections. Under $OUT/ncu: per case the
# report (`.ncu-rep`), its details page as text and as CSV, a per-kernel
# summary, and the bench's `launch` lines, which name each profiled launch in
# order. `DRY_RUN=1` prints every command of the step instead of running it.
#
#   deepseek_gpu_session.sh setup build kernels ds_gemm_profile
#
# `ds_tiny_banded` is `ds_tiny` with the executor's quantised GEMMs in the
# banded form (`EIDOLA_DS_GEMM_FORM=banded`), held to the same CPU reference
# executor bit for bit (`ds_tiny_banded.json`). `halves_banded` runs both
# device phases of the released model again in the banded form, under
# $OUT/ds_halves_banded, and requires every recording (boundary, both halves'
# layers, logits) to be byte for byte the exact run's: run it after
# `halves_encoder` and `halves_decoder`.
#
# `ds_tiny` is the executor without drafts; `ds_tiny_drafting` is every draft
# width and acceptance pattern, seeded sampling and the scenarios again with
# every draft slot drafted; `ds_tiny_memory` is idle encryption, resealing and
# the host tier (page-locked host memory) with drafts on. Each is the tiny
# fixture through the engine, held to the CPU reference executor step for
# step, and needs only the device and the kernel directory. `ds_tiny_memory`
# also locks a few megabytes of host memory for the reference executor's own
# host tier: the memory-lock hard limit (`ulimit -H -l`) must allow that.
#
# The `halves_*` steps are the released model on the exact executor, one half
# at a time (`examples/deepseek_halves.rs`): the encoder half's boundary and the
# decoder half's logits over real text, then the model crate's forward on the
# CPU over the same tokens, compared bit for bit. Each device phase ends with
# its invariance pass (the first positions again in other slots, blocks, rows
# and steps, equal bit for bit to the first run) and fails if it differs.
# `halves_reference` needs no GPU. Their recordings and `ds_halves.json` are
# under $OUT/ds_halves. `halves_invariance` is both device phases over the
# text's first 192 tokens only, for the invariance pass alone, under
# $OUT/ds_halves_invariance: it loads both halves again and leaves the
# recordings of the other steps as they are.
#
# Run from a checkout (or an unpacked `git archive`) of this repository on a
# Linux x86_64 machine with one NVIDIA Blackwell GPU and its driver (CUDA 13
# driver API). Nothing is compiled for the GPU here: the kernel images are the
# reproducible build's output, copied from the machine that built them
# (`eidola-engine-kernels`' `scripts/build-in-docker.sh`; its
# `target/engine-kernels/<builder arch>` directory, which is the same bytes
# from either builder architecture). Every image is checked against the
# manifest compiled into the tests before it is loaded.
#
# Every result is JSON under $OUT. See gpu_session_lib.sh for markers,
# resumption, DRY_RUN and the environment. Copy $OUT back.
#
# Environment besides (all optional):
#   CHECKPOINT  the released checkpoint directory, for the `halves_*` steps; its
#            golden/ holds a reference-*.safetensors with the tokens and the Engram map
#   EIDOLA_DS_HALVES_TOKENS, EIDOLA_DS_HALVES_CHUNK   tokens of the text and positions
#            per step                                  (default 256 and 96)
#   EIDOLA_DS_HALVES_INVARIANCE   positions the invariance pass repeats; 0 for none
#                                                      (default twice the chunk)
#
# Expected time on one B300, after `setup` and `build` (about 10 minutes
# together on a fresh machine): kernels under 1 minute; ds_ops 5 to 10
# (the casts over every f32 through the probe, the released shapes);
# ds_gemm_ref 3 to 8 (the whole vocabulary through the head); ds_gemm about
# 12 (the probe is 8.6 billion dot products a case, 48 cases an image) and
# ds_gemm_bench about 3;
# ds_attention and ds_index 1 to 3 each; ds_tiny about 1 (the CPU reference
# executor runs beside the device and is most of it); ds_tiny_drafting 3 to 6
# and ds_tiny_memory 1 to 3 (not measured). With the checkpoint:
# a half loads in 2 to 3 minutes, a step of 96 positions computes in about 2
# seconds a half, the invariance pass adds about 15 seconds a half, and the
# CPU reference takes about 11 minutes; halves_invariance is two loads and
# under a minute of steps.
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/gpu_session_lib.sh"
export CHECKPOINT="${CHECKPOINT:-}"
export EIDOLA_DS_SUMMARY_DIR="$OUT" EIDOLA_DS_BENCH_DIR="$OUT" EIDOLA_DS_TINY_SUMMARY="$OUT/ds_tiny.json"

# The scalar kernels; its suite replays the numerics probe (the casts over
# every f32) before the kernels' cases.
ds_ops() { device_tests deepseek_ops; }
ds_gemm_ref() { device_tests deepseek_gemm_ref; }
ds_gemm() { device_tests deepseek_gemm; }
ds_gemm_bench() {
    if [ -n "$DRY_RUN" ]; then
        (cd "$REPO" && x cargo run --release --locked -p eidola-engine-cuda --example deepseek_gemm_bench -- \
            "$KERNELS" --all-tiles)
        return 0
    fi
    (cd "$REPO" && cargo run --release --locked -p eidola-engine-cuda --example deepseek_gemm_bench -- \
        "$KERNELS" --all-tiles) | tee "$OUT/ds_gemm_bench.txt"
    grep '^{' "$OUT/ds_gemm_bench.txt" > "$OUT/ds_gemm_bench.jsonl"
}
ds_attention() { device_tests deepseek_attention; }
ds_index() { device_tests deepseek_index; }

find_ncu() {
    local c
    for c in "$(command -v ncu 2>/dev/null || true)" /usr/local/cuda/bin/ncu \
        /opt/nvidia/nsight-compute/*/ncu /usr/local/cuda-*/bin/ncu; do
        if [ -n "$c" ] && [ -x "$c" ]; then printf '%s\n' "$c"; return 0; fi
    done
    return 1
}

# Nsight Compute from NVIDIA's CUDA apt repository (its keyring first, when
# the repository is not configured): the newest `nsight-compute-<version>`.
install_ncu() {
    . /etc/os-release 2>/dev/null || true
    local release="ubuntu${VERSION_ID:-24.04}"
    release="${release//./}"
    if ! grep -rqs 'developer.download.nvidia.com/compute/cuda/repos' /etc/apt/; then
        x curl -fsSL -o "$WORK/cuda-keyring.deb" \
            "https://developer.download.nvidia.com/compute/cuda/repos/$release/x86_64/cuda-keyring_1.1-1_all.deb"
        x sudo dpkg -i "$WORK/cuda-keyring.deb"
    fi
    x sudo apt-get update -y
    local pkg
    pkg="$( (apt-cache search --names-only '^nsight-compute-[0-9]' 2>/dev/null || true) |
        cut -d' ' -f1 | sort -V | tail -1)"
    [ -n "$pkg" ] || pkg=nsight-compute
    x sudo apt-get install -y "$pkg"
}

# profile_case <name> <bench arguments>...: one bench run under ncu, and its
# report as text.
profile_case() {
    local name="$1"
    shift
    local ncu="$NCU" bin="$CARGO_TARGET_DIR/release/examples/deepseek_gemm_bench" dir="$OUT/ncu"
    local sudo=(sudo -E)
    [ "$(id -u)" -eq 0 ] && sudo=()
    x ${sudo[@]+"${sudo[@]}"} "$ncu" --target-processes all --kernel-name regex:'^eidola_ds_lin[48]_' \
        --section SpeedOfLight --section MemoryWorkloadAnalysis --section MemoryWorkloadAnalysis_Tables \
        --section LaunchStats --section Occupancy --section WarpStateStats --section SchedulerStats \
        --section ComputeWorkloadAnalysis --section InstructionStats --section SourceCounters \
        --export "$dir/$name" --force-overwrite \
        "$bin" "$KERNELS" --once --forms banded,tolerance "$@" > "$dir/$name.run.txt"
    grep '^launch ' "$dir/$name.run.txt" > "$dir/$name.launches.txt" || [ -n "$DRY_RUN" ]
    x ${sudo[@]+"${sudo[@]}"} chown "$(id -u):$(id -g)" "$dir/$name.ncu-rep"
    x "$ncu" --import "$dir/$name.ncu-rep" --page details > "$dir/$name.details.txt"
    x "$ncu" --import "$dir/$name.ncu-rep" --page details --csv > "$dir/$name.details.csv"
    x "$ncu" --import "$dir/$name.ncu-rep" --print-summary per-kernel > "$dir/$name.summary.txt"
}

# The tensor-core GEMMs under Nsight Compute (the header says what).
ds_gemm_profile() {
    need_kernels
    NCU="$(find_ncu || true)"
    if [ -z "$NCU" ]; then
        say "installing Nsight Compute"
        install_ncu
        NCU="$(find_ncu || echo /usr/local/cuda/bin/ncu)"
    fi
    export NCU
    x "$NCU" --version
    (cd "$REPO" && x cargo build --release --locked -p eidola-engine-cuda --example deepseek_gemm_bench)
    mkdir -p "$OUT/ncu"
    profile_case wo_b --only dense --dense 5120,8192 --rows 1,8 --tiles s8,t8
    profile_case wq_b --only dense --dense 32768,1280 --rows 1,8 --tiles s8,t8
    profile_case experts --only experts --rows 1,4096 --tiles s8,t8,t32
    x ls -l "$OUT/ncu"
}

# The executor: the tiny fixture and its wide-window configuration through the
# engine, equal to the CPU reference executor step for step; then with drafts,
# then its memory (idle encryption, resealing, the host tier).
ds_tiny() { device_test_named deepseek_tiny the_tiny_model_equals_the_cpu_reference_executor; }
ds_tiny_drafting() {
    device_test_named deepseek_tiny the_tiny_model_drafts_as_the_cpu_reference_executor
}
ds_tiny_banded() {
    EIDOLA_DS_GEMM_FORM=banded EIDOLA_DS_TINY_SUMMARY="$OUT/ds_tiny_banded.json" \
        device_test_named deepseek_tiny the_tiny_model_equals_the_cpu_reference_executor
}
ds_tiny_memory() {
    device_test_named deepseek_tiny the_tiny_model_keeps_its_memory_as_the_cpu_reference_executor
}

# The released model, one half at a time. Each device step loads its half
# (about 251 GB and 149 GB of weights from the checkpoint's files, the long
# part), runs the tokens in chunks and leaves its recording; the reference is
# the CPU's.
need_checkpoint() {
    [ -n "$DRY_RUN" ] || [ -d "$CHECKPOINT" ] || die "CHECKPOINT names no directory"
}
halves() {
    need_checkpoint
    (cd "$REPO" && x env EIDOLA_DEEPSEEK_FULL_DIR="$CHECKPOINT" EIDOLA_DS_HALVES_OUT="$OUT/ds_halves" \
        EIDOLA_DS_HALVES_PHASES="$1" \
        cargo run --release --locked -p eidola-engine-cuda --example deepseek_halves)
}
halves_build() {
    (cd "$REPO" && x cargo build --release --locked -p eidola-engine-cuda --example deepseek_halves)
}
halves_encoder() { halves encoder; }
halves_decoder() { halves decoder; }
halves_reference() { halves reference; }
# Both device phases over the first 192 tokens, for their invariance passes.
halves_invariance() {
    need_checkpoint
    (cd "$REPO" && x env EIDOLA_DEEPSEEK_FULL_DIR="$CHECKPOINT" \
        EIDOLA_DS_HALVES_OUT="$OUT/ds_halves_invariance" \
        EIDOLA_DS_HALVES_PHASES=encoder,decoder EIDOLA_DS_HALVES_TOKENS=192 \
        EIDOLA_DS_HALVES_CHUNK=96 EIDOLA_DS_HALVES_INVARIANCE=192 \
        cargo run --release --locked -p eidola-engine-cuda --example deepseek_halves)
}

# The released model's device phases with the banded GEMMs, and every
# recording against the exact run's.
halves_banded() {
    need_checkpoint
    [ -n "$DRY_RUN" ] || [ -f "$OUT/ds_halves/logits.bin" ] || die "run halves_encoder and halves_decoder first"
    (cd "$REPO" && x env EIDOLA_DEEPSEEK_FULL_DIR="$CHECKPOINT" EIDOLA_DS_HALVES_OUT="$OUT/ds_halves_banded" \
        EIDOLA_DS_HALVES_PHASES=encoder,decoder EIDOLA_DS_GEMM_FORM=banded \
        cargo run --release --locked -p eidola-engine-cuda --example deepseek_halves)
    local f
    for f in boundary_entries.bin boundary_streams.bin boundary_pre.bin encoder_layers.bin \
        decoder_layers.bin logits.bin; do
        x cmp "$OUT/ds_halves/$f" "$OUT/ds_halves_banded/$f" || die "banded $f differs from the exact run's"
        [ -n "$DRY_RUN" ] || say "banded $f: equal"
    done
}

main "facts setup build kernels ds_ops ds_gemm_ref ds_gemm ds_gemm_bench ds_attention ds_index ds_tiny ds_tiny_banded ds_tiny_drafting ds_tiny_memory summary" \
    "ds_gemm_profile halves_build halves_encoder halves_decoder halves_reference halves_invariance halves_banded" "$@"
