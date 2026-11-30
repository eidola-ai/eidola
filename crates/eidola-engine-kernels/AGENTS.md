# eidola-engine-kernels

AOT GPU kernels for Eidola's inference engine, built from open source on a GPU-less Linux builder into byte-reproducible, SHA-256-pinned images (`kernels.manifest.json`). Targets Blackwell datacenter GPUs: `sm_100a` (B200), `sm_103a` (B300), and `sm_100f` (any CC 10.x). AGPL-3.0-only.

## Layout and closed-tool boundary

- `csrc/`: CUDA sources, headers, and `kernels.json` (build matrix + `meta_aliases`).
- **Never rename kernel sources casually** (`ds_*.cu`, etc.): filenames are hashed inputs and moving them changes cubins and the measured kernel image digest.
- `nix/`: `default.nix`, `sources.nix`, `build-kernels.sh`, `render-flashinfer-sink.sh`; `scripts/build-in-docker.sh` runs Nix in Docker; `oracle/` holds dev-only C++ host checks.
- **Open source only:** CUTLASS (BSD-3-Clause), DeepGEMM headers (MIT), FlashInfer templates (Apache-2.0, rendered at build time), and Eidola CUDA — fetched by hash, never vendored.
- **Only closed build tool:** NVIDIA CUDA 13.2.51 (`nvcc`, `cicc`, `ptxas`, `fatbinary`, `cuobjdump`/`nvdisasm`, headers) via `allowUnfreePredicate` in `nix/default.nix`; nixpkgs matches root flake; gcc 15.3.0.
- **Forbidden:** prebuilt cubins (`trtllm-gen`), runtime compilation (NVRTC, PTX JIT — SASS only, zero PTX), CuTe Python DSL, or Python in the build.

## ABI, correctness, and batch invariance

- Every entry binds 1:1 to a 32-byte `EidolaKernelMeta` global (`<entry>_meta`, or `meta_aliases` in `csrc/kernels.json`) carrying block shape, dynamic smem, cluster shape, and `params_bytes`.
- `csrc/ds_abi.cuh` and `csrc/qwen_abi.cuh` are normative and mirror `eidola-engine-cuda` (`layout!` checks). Change both together.
- **Never call `ds_abi.cuh` `constexpr` helpers from device code:** without `--expt-relaxed-constexpr`, `nvcc` compiles them into a silent trap and drops following stores; use `ds::kv_*_bytes` in `csrc/ds_body.cuh` (`tests/deepseek_attention_manifest.rs`).
- **Exact profile (`--fmad=false`):** DeepSeek/Qwen exact kernels use `csrc/ds_numeric.cuh` (never `engine_ops_common.cuh` casts/scales); `tests/manifest.rs` asserts zero PTX `fma`/unrounded ops and zero SASS `FFMA` on division-free images.
- Keep `csrc/ds_body.cuh` `par.run` phases free of intra-phase cross-thread reads (host checks run ascending and descending over garbage smem).
- Sampling (`sampling.cu`, `qwen_sampling.cu`) and idle-KV cipher (`kv_cipher.cu`) are Eidola kernels matching `eidola-engine` bit for bit (no Philox; constant-time ChaCha20, zero stack/local memory; draft IDs bounded on device).
- **Batch invariance:** FA2 fixes one KV shape (`NUM_WARPS_KV = 1`, 64-key tiles), fixed global splits, `AnchoredSink` sliding windows, and fixed grids reading device work counts. DeepGEMM bakes in `148` SMs (grid = 148).

## Determinism doctrine

Cubins must match byte for byte across directories, clocks, parallelism, and host archs (`aarch64` == `x86_64`):

- Pass `-Xcicc --orig_src_path_name -Xcicc crates/eidola-engine-kernels/csrc/<file>` (Nix randomizes build paths; `cicc` hashes them into `_INTERNAL_*` symbols).
- Never pass `-lineinfo`, `-G`, or `-split-compile` (`-split-compile` varies `.text` size).
- Compile one arch per invocation (CUB embeds target archs into ABI namespaces).
- Disable nixpkgs nvcc hook (`dontSetupCUDAToolkitCompilers`), run `fatbinary --compress=false`, pass `-DNDEBUG`, and unset `NVCC_*`/`NIX_CFLAGS_COMPILE`/hardening vars.
- Keep empty `asm volatile` barriers (`split_rows`/`split_pass`) where x86_64 vs aarch64 codegen diverges.

## Building, verifying, and image pinning

```sh
cargo test -p eidola-engine-kernels
just engine-kernels --verify
crates/eidola-engine-kernels/scripts/build-in-docker.sh --check --verify
crates/eidola-engine-kernels/scripts/build-in-docker.sh --platform linux/amd64 --verify
crates/eidola-engine-kernels/scripts/build-in-docker.sh --cores 5 --update
just engine-kernels-image
```

- `cargo test` needs no CUDA (verifies hashes, SASS assertions, host C++ oracles); use `--cores 5` in a 16 GB Docker VM.
- After kernel/`nix/` edits: run `--update`, inspect `target/engine-kernels/<arch>/inspect/*.sass` and `.res-usage` (`STACK` spills), assert tensor-core paths in `tests/manifest.rs`, run `just engine-kernels-image`, and update `AS kernels` in `oci/eidola-server-engine/Containerfile` in the same commit.
- Root `flake.nix` passes its `nixpkgs` revision to `nix/default.nix`; bumping `flake.lock` moves the toolchain record.
