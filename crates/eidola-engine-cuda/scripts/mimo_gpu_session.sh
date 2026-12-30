#!/usr/bin/env bash
# The MiMo-V2.6 device session on one GPU: every device test of its kernels and
# executor.
#
#   mimo_gpu_session.sh [step ...]      (no argument: every step, in order)
#   DRY_RUN=1 mimo_gpu_session.sh       print every command, run none
#
#   steps: facts setup build kernels mimo_kernels summary
#   with a checkpoint (named only): mimo_checkpoint
#
# - `mimo_kernels`: every kernel and wrapper that needs no checkpoint, and the
#   Rust-built CUTLASS Params against this machine's driver;
# - `mimo_checkpoint`: the executor on a truncated checkpoint against its golden
#   run: logits, drafts, graphs, invariance, the host tier and the idle scrub.
#   EIDOLA_MIMO_DIR names the checkpoint and EIDOLA_MIMO_GOLDEN its golden run.
#
# The kernel images are copied here (KERNELS), or add the step `kernels_build`.
# See gpu_session_lib.sh for markers, resumption and the environment.
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/gpu_session_lib.sh"

mimo_kernels() { device_tests $MIMO_SUITES mimo_cutlass_params; }
mimo_checkpoint() {
    [ -n "$DRY_RUN" ] || { [ -d "${EIDOLA_MIMO_DIR:-}" ] && [ -e "${EIDOLA_MIMO_GOLDEN:-}" ]; } ||
        die "set EIDOLA_MIMO_DIR and EIDOLA_MIMO_GOLDEN"
    need_kernels
    device_tests mimo_real_flash mimo_executor mimo_engine mimo_drafting mimo_graphs \
        mimo_invariance mimo_host_tier mimo_idle_scrub
    # The serving core's workloads again, replaying decode graphs.
    EIDOLA_ENGINE_CUDA_GRAPHS=on device_tests mimo_engine
}

main "facts setup build kernels mimo_kernels summary" "kernels_build mimo_checkpoint" "$@"
