#!/usr/bin/env bash
# What the GPU sessions share (sourced by the *_session.sh scripts; not run on
# its own).
#
# A session is a list of steps. A finished step leaves a marker under
# $OUT/done/ and is skipped on a rerun, so a session resumes, on the same
# machine or on a fresh one with $OUT copied back (a preempted instance).
# `setup`, `build` and `kernels_build` are never marked (nor is a step a
# session adds to UNMARKED): they rebuild what a fresh machine lacks and cost
# little where it is already there. A step that
# fails exits non-zero, leaves no marker and stops the session. Sessions set
# EIDOLA_REQUIRE_DEVICE, so a device test without a device, its images or a
# kernel directory fails; a test that skips for want of a checkpoint does not.
# Everything a step prints is in $OUT/logs/<step>.log, and `summary` writes
# $OUT/session.json.
#
# DRY_RUN=1 prints every command a step would run, runs none and marks
# nothing.
#
# Environment (all optional):
#   WORK       scratch: the Rust target directory, the kernel build, the venvs
#              (default ~/eidola-gpu; the Qwen sessions set their own)
#   OUT        results (default $WORK/out)
#   KERNELS    a kernel build output directory; default: the checkout's
#              target/engine-kernels/amd64, else .../arm64, where a build is
#              there, else $WORK/kernels, where `kernels_build` builds it
#   DRY_RUN    1: print, run nothing
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$HERE/../../.." && pwd)"
WORK="${WORK:-$HOME/eidola-gpu}"
OUT="${OUT:-$WORK/out}"
DRY_RUN="${DRY_RUN:-}"
if [ -z "${KERNELS:-}" ]; then
    KERNELS="$WORK/kernels"
    for dir in "$REPO/target/engine-kernels/arm64" "$REPO/target/engine-kernels/amd64"; do
        if [ -d "$dir/cubin" ]; then KERNELS="$dir"; fi
    done
fi
export PATH="$HOME/.cargo/bin:$PATH"
RUSTUP_TOOLCHAIN="$(sed -n 's/^channel = "\(.*\)"/\1/p' "$REPO/rust-toolchain.toml")"
export RUSTUP_TOOLCHAIN
# One target directory for the session: every test and example is built once
# (`build`) and reused by the steps after it.
export CARGO_TARGET_DIR="${CARGO_TARGET_DIR:-$WORK/target}"
export EIDOLA_ENGINE_KERNELS_DIR="$KERNELS"
# A device test that cannot run fails instead of passing as skipped.
export EIDOLA_REQUIRE_DEVICE=1
export EIDOLA_QWEN_SUMMARY_DIR="$OUT"
export HERE REPO WORK OUT KERNELS DRY_RUN

mkdir -p "$WORK" "$OUT/done" "$OUT/logs"

say() { printf '%s %s\n' "$(date +%H:%M:%S)" "$*"; }
die() { say "FAILED: $*" >&2; exit 1; }

# x <command...>: run it, or under DRY_RUN print it.
x() {
    if [ -n "$DRY_RUN" ]; then
        printf 'would run:'
        printf ' %q' "$@"
        printf '\n'
    else
        "$@"
    fi
}

# as_root <command...>: x, through sudo unless this is root (an image run as root may have
# no sudo).
as_root() {
    if [ "$(id -u)" -eq 0 ]; then x "$@"; else x sudo -E "$@"; fi
}

# Steps a rerun repeats (cheap where their output is already there).
UNMARKED=" setup build kernels_build summary "

# run_step <name>: skip when done, log, mark, fail loudly. An unmarked step
# always runs, whatever marker $OUT holds.
run_step() {
    local name="$1"
    case "$UNMARKED" in
        *" $name "*) ;;
        *) if [ -e "$OUT/done/$name" ]; then say "$name: already done"; return 0; fi ;;
    esac
    say "$name: start"
    local began=$SECONDS
    # A fresh shell, so that errexit is live in the step whatever called it.
    set +e
    bash -euo pipefail -c "$(declare -f); $name" 2>&1 | tee "$OUT/logs/$name.log"
    local status=${PIPESTATUS[0]}
    set -e
    local seconds=$((SECONDS - began))
    [ -n "$DRY_RUN" ] && { say "$name: dry run ($status)"; [ "$status" -eq 0 ] || die "$name: dry run exited with $status"; return 0; }
    printf '%s %s %s\n' "$name" "$status" "$seconds" >> "$OUT/steps.txt"
    [ "$status" -eq 0 ] || die "$name exited with $status (see $OUT/logs/$name.log)"
    case "$UNMARKED" in *" $name "*) ;; *) touch "$OUT/done/$name" ;; esac
    say "$name: done in $seconds s"
}

# The device suites that need no checkpoint.
export MIMO_SUITES="sampler kv_cipher mimo_gemm mimo_moe_gemm mimo_attention mimo_kv mimo_copy_rows \
    mimo_qkv_rope_kv mimo_quant_ops mimo_moe_ops mimo_preconditions"
export DEEPSEEK_SUITES="deepseek_ops deepseek_gemm_ref deepseek_attention deepseek_index deepseek_tiny"

# device_tests <test binary>...: this crate's tests, one at a time on the device.
device_tests() {
    local args=()
    for t in "$@"; do args+=(--test "$t"); done
    (cd "$REPO" && x cargo test --release --locked -p eidola-engine-cuda "${args[@]}" -- \
        --nocapture --test-threads 1)
}

# device_test_named <test binary> <test name>: one test of a binary.
device_test_named() {
    (cd "$REPO" && x cargo test --release --locked -p eidola-engine-cuda --test "$1" -- \
        --nocapture --test-threads 1 --exact "$2")
}

# Fails where the card may not draw $POWER_FLOOR watts: no time measured there means anything.
powered() {
    local limit
    limit="$(nvidia-smi --query-gpu=power.limit --format=csv,noheader,nounits | head -1)"
    awk -v l="$limit" -v f="$POWER_FLOOR" 'BEGIN { exit !(l + 0 >= f + 0) }' ||
        die "the power limit is $limit W, under $POWER_FLOOR"
}

need_kernels() {
    [ -n "$DRY_RUN" ] || [ -d "$KERNELS/cubin" ] ||
        die "no kernel build output in $KERNELS: copy target/engine-kernels/<arch> here and set KERNELS"
}

facts() {
    x nvidia-smi --query-gpu=name,memory.total,driver_version,compute_cap --format=csv
    x nvidia-smi -q -d COMPUTE
    say "memory-lock limit: $(ulimit -l) (hard $(ulimit -H -l))"
    if [ -z "$DRY_RUN" ]; then
        say "cpus: $(nproc), memory: $(awk '/MemTotal/ {print $2 " kB"}' /proc/meminfo)"
    fi
    # An unpacked `git archive` has no revision to name.
    x git -C "$REPO" rev-parse HEAD || say "revision unknown: $REPO is not a git checkout"
}

setup() {
    command -v nvidia-smi >/dev/null || [ -n "$DRY_RUN" ] || die "nvidia-smi not found: no NVIDIA driver"
    if ! command -v cc >/dev/null || ! command -v c++ >/dev/null || ! command -v curl >/dev/null; then
        as_root apt-get update -y
        as_root env DEBIAN_FRONTEND=noninteractive apt-get install -y build-essential curl ca-certificates
    fi
    if ! command -v rustup >/dev/null; then
        if [ -n "$DRY_RUN" ]; then
            say "would install rustup"
        else
            curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs |
                sh -s -- -y --profile minimal --default-toolchain none
        fi
    fi
    x rustup toolchain install "$RUSTUP_TOOLCHAIN" --profile minimal
}

# Every test and example the steps run, built once, release.
build() {
    (cd "$REPO" && x cargo test --release --locked -p eidola-engine-cuda -p eidola-engine-kernels --no-run)
    (cd "$REPO" && x cargo build --release --locked -p eidola-engine-cuda --examples)
}

# The kernel set built on this machine (x86_64, Docker, pinned Nix) and held to
# the committed manifest byte for byte: the second builder architecture's
# reproducibility check, and the images every device step loads. Skipped when
# $KERNELS already holds a build that verifies.
kernels_build() {
    if [ -f "$KERNELS/manifest.json" ] && cmp -s "$KERNELS/manifest.json" \
        "$REPO/crates/eidola-engine-kernels/kernels.manifest.json"; then
        say "kernels_build: $KERNELS already matches the committed manifest"
        return 0
    fi
    command -v docker >/dev/null || [ -n "$DRY_RUN" ] || die "docker not found"
    x "$REPO/crates/eidola-engine-kernels/scripts/build-in-docker.sh" --platform linux/amd64 \
        --out "$KERNELS" --verify
}

# The images load and every entry resolves; the manifest holds.
kernels() {
    need_kernels
    say "kernels: $KERNELS"
    (cd "$REPO" && x cargo test --release --locked -p eidola-engine-kernels --test manifest)
    device_tests smoke
}

summary() {
    [ -n "$DRY_RUN" ] && { say "would write $OUT/session.json"; return 0; }
    {
        printf '{\n  "gpu": "%s",\n  "kernels": "%s",\n  "steps": [\n' \
            "$(nvidia-smi --query-gpu=name,driver_version --format=csv,noheader 2>/dev/null | head -1 || true)" \
            "$KERNELS"
        local sep=""
        if [ -f "$OUT/steps.txt" ]; then
            while read -r name status seconds; do
                printf '%s    {"step": "%s", "status": %s, "seconds": %s}' "$sep" "$name" "$status" "$seconds"
                sep=$',\n'
            done < "$OUT/steps.txt"
        fi
        printf '\n  ],\n  "results": ['
        sep=""
        for f in "$OUT"/*.json "$OUT"/*.txt; do
            [ -e "$f" ] || continue
            case "$(basename "$f")" in session.json|steps.txt) continue ;; esac
            printf '%s"%s"' "$sep" "$(basename "$f")"
            sep=", "
        done
        printf ']\n}\n'
    } > "$OUT/session.json"
    cat "$OUT/session.json"
}

# main <all steps> <named-only steps> [steps...]: run the steps given, or all.
main() {
    local all="$1" named="$2"
    shift 2
    for step in ${*:-$all}; do
        case " $all $named " in
            *" $step "*) ;;
            *) die "unknown step $step (steps: $all; named only: $named)" ;;
        esac
        if [ "$step" = summary ]; then summary; else run_step "$step"; fi
    done
    say "results in $OUT"
}
