# eidola-engine-cuda

CUDA executors for Eidola's inference engine on NVIDIA Blackwell GPUs: `src/mimo/` (`CudaExecutor`), `src/deepseek/` (`DsCudaExecutor`), `src/qwen/` (`QwenCudaExecutor`, Qwen3.8; Qwen3.5 is refused by `qwen::check_supported` and served by `eidola-engine-cpu`), and `src/muse/` (`MuseCudaExecutor`, Muse Glimmer 1.5). Shared root: `device.rs`, `module.rs`, `launch.rs`, `kv_cipher.rs`, `sampler.rs`, `bf16.rs`, `ops.rs`, `cutlass/` (GEMMs), `fa2/` (attention plans; head dimension 256), `permute.rs` (expert placement), `rungs.rs`, `lib.rs`; for the Qwen family (Qwen3.8, Qwen4), `profile.rs`, `memory.rs` (`DeviceMemory`, `GpuMemory`, `HostMemory`), `pools.rs` (pools and maintenance), `live_state.rs`, `deltanet.rs`, `qwen_sampler.rs`, `grid.rs`. Per-architecture state: [`../eidola-engine/architectures/README.md`](../eidola-engine/architectures/README.md). AGPL-3.0-only.

## Host boundary invariants

- **Driver API only:** `cudarc` with `driver` + `dynamic-loading` (`cuda-13000`). **No CUDA runtime, no NVRTC, no runtime JIT, no host C++.** Never enable `nvrtc`; crate builds and tests without CUDA.
- **Upstream params in Rust:** CUTLASS 2048-byte `GemmUniversal::Params` + CuTe TMA bit-21 fixup (`cutlass/gemm.rs`, `cutlass/tma.rs`, pinned against `oracle/cutlass_params.cu` via `tests/mimo_cutlass_params.rs`), DeepGEMM 5× TMA descriptors (`mimo/moe_gemm.rs`), FlashInfer `PagedParams`/`AttnParams` (`fa2/plan.rs`).
- **ABI mirrors:** `deepseek/abi.rs` and `qwen/abi.rs` mirror `eidola-engine-kernels` headers with compile-time `layout!` assertions.
- **Manifest-pinned images:** load only via `KernelDir` (size + SHA-256 against compiled-in manifest; no external manifest). CC `10.0` → `sm_100a`, `10.3` → `sm_103a`, other `10.x` → `sm_100f`; foreign cubins are refused, never JIT-compiled.
- **No silent narrowing:** `Cargo.toml` denies `clippy::cast_possible_truncation`, `cast_possible_wrap`, and `cast_sign_loss` across all targets; use `narrow` (`try_from`).
- **Bind context before every driver call:** CUDA context is per-thread; `Kernel::launch`, TMA descriptor encoding, and KV maintenance bind first (`cuTensorMapEncodeTiled` fails with `CUDA_ERROR_INVALID_CONTEXT` otherwise).
- **Host precondition checks:** safe wrappers bind entries via `bound_kernel`/`expect_image`, share module ownership, and validate alignment, divisibility, strides, limits, and `params_bytes` before launch (bare `Kernel` launch is `unsafe`).

## Executor, privacy, and batch-invariance invariants

- **Fail-fast construction:** `check_supported`, `check_device` (CC 10.x, `231,424 B` opt-in smem, `>= 148` SMs + cluster launch for experts), and kernel checks run **before** loading weights (`preflight` needs no GPU). DeepGEMM grid must equal `148` (`DEEPGEMM_INSTANCE_SMS`).
- **Batch invariance (unconditional):** every launch computes each row from its own inputs in fixed order. FA2 cuts requests at 64-key boundaries (preventing `-use_fast_math` rescale drift on trailing masked tiles), anchors sliding windows with `MASKED_PAGE`, and splits global layers (`1,024` MiMo, `512` Qwen).
- Greedy outputs match bit for bit across batching, chunking, cache state, draft widths, and graph replay (`Replay == Direct == Eager`).
- **Staged seam:** `KvStore::stage` validates maintenance and table updates before `commit`; shared writes, unmapped reads, drafts at pos 0, and multi-token drafts panic before launch.
- **Idle encryption:** consecutive `Encrypt`/`Decrypt` ops batch into `eidola_kv_chacha20`; `CipherItems` scrubs host buffers on growth and upload, and zeroes the device list behind the launch.
- **Idle scrub & drop:** first rowless step (`Engine::flush`) zeroes scratch, step tables, and pad blocks in place; every executor's `Drop` zeroes live KV, state and scratch, then the page-locked host tier (no allocator of the process scrubs it), best-effort. A Qwen-family slot's memory lives in `slots.rs`, whose ranges both a reset and a scrub zero; `tests/support/leftovers.rs` compares every host-device allocation with a new executor's.
- **Host tier:** page-locked ciphertext via `cuMemHostAlloc`; `Demote`/`Promote` run async on stream, `ZeroHost` runs on CPU after stream drain (`finish_host`).
- *MiMo (`src/mimo/`):* single-pass drafted step (non-chained MTP via `eidola_copy_rows`), CUDA decode graphs (`CudaGraphs::On/Off`) with pad blocks, DeepGEMM psum layout.
- *DeepSeek (`src/deepseek/`):* eager two-half window-chain executor (`Exact`/`Banded`/`Tolerance` via `EIDOLA_DS_GEMM_FORM`); dev-only single-GPU staging behind `--features dev-staged-experts`.
- *Qwen3.8 (`src/qwen/`):* `Exact` (bit-equal to CPU) and `Fast` (CUTLASS swapped/split FP8, FA2 d256, `qwen_fast`, `qwen_sampling`) profiles, decode graphs, `Live` vs `Lagging` state strategy, single target pass per drafted step.

## Verification

### Host-mode (no GPU required)

GPU tests print `SKIPPED` and pass without a device or `EIDOLA_ENGINE_KERNELS_DIR` (`tests/support/device.rs`); with `EIDOLA_REQUIRE_DEVICE=1`, as the session scripts set, they fail instead.

```sh
cargo test -p eidola-engine-cuda
cargo test -p eidola-engine-cuda --test deepseek_host
cargo test -p eidola-engine-cuda --test qwen_kernels_host --test qwen_host
scripts/qwen_session_test.sh
```

### GPU device sessions

The `scripts/*_session.sh` share `gpu_session_lib.sh`; `DRY_RUN=1` prints what one would run.

Run with `--release --test-threads 1` and `EIDOLA_ENGINE_KERNELS_DIR` (correctness tests run exact arch cubin and `sm_100f`):

```sh
# MiMo-V2.6 (scripts/mimo_gpu_session.sh; add EIDOLA_ENGINE_CUDA_GRAPHS=on for graph-replay tests)
EIDOLA_ENGINE_KERNELS_DIR=<kernels> EIDOLA_MIMO_DIR=<ckpt> EIDOLA_MIMO_GOLDEN=<golden> \
  cargo test --release -p eidola-engine-cuda -- --nocapture --test-threads 1
cargo run --release -p eidola-engine-cuda --example smoke -- <kernels>

# DeepSeek-V4.1 (full session: scripts/deepseek_gpu_session.sh)
EIDOLA_ENGINE_KERNELS_DIR=<kernels> EIDOLA_DS_SUMMARY_DIR=<dir> \
  cargo test --release -p eidola-engine-cuda --test deepseek_ops --test deepseek_gemm_ref --test deepseek_gemm -- --nocapture --test-threads 1

# Qwen3.8 (outputs -> EIDOLA_QWEN_SUMMARY_DIR)
scripts/qwen_probe_session.sh
scripts/qwen_gpu_session.sh
scripts/qwen_real_session.sh
```
