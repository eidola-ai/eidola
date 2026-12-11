# eidola-server-engine — Agent Development Guide

Inference node serving **one model** across implemented architectures (`crates/eidola-engine/AGENTS.md`, `crates/eidola-engine/architectures/`), plain HTTP behind the enclave shim. Called by the gateway or a direct-engine client (`crates/eidola-app-core/AGENTS.md`). AGPL-3.0-only.

## Trust boundary & boot checks

- **Gateway token (`auth.rs`):** Constant-time `Authorization: Bearer <GATEWAY_TOKEN>` checked first on chat/info routes (protects compute, not privacy); shape validated by `is_gateway_token`, never measured.
- **Weights hash (`model.rs`, `docs/model-identity.md`):** Chat requests require `X-Eidola-Weights-Sha256` checked **before reading the body** (`428`/`412`). Boot hashes covered files (`*.safetensors`, `config.json`, `model.safetensors.index.json`, `tokenizer.json`, `chat_template.jinja`, `generation_config.json`, `tiktoken.model`, and `tokenizer_config.json` beside it) via `canonical_manifest` (`scripts/weights-hash.py`) against `WEIGHTS_SHA256` before loading.
- **Storage & swap:** `WEIGHTS_STORAGE=verified-readonly` resolves the dir once (`O_PATH`), requires regular files (no symlinks), and checks read-only mount + superblock (`/proc/self/mountinfo` on Linux). Linux boot refuses active swap (`/proc/swaps`) on `verified-readonly` or host-tiered (`KV_HOST_BYTES > 0`) nodes.
- **GPU CC (`gpu_cc.rs`):** `GPU_CC=required` (mandatory on pinned CUDA nodes) `dlopen`s `libnvidia-ml.so.1` before opening GPUs and requires CC enabled, DevTools off, production env, and GPUs ready; never falls back to CPU.
- **Zero-on-free:** `main.rs` installs `zeroing::ZeroOnFree` globally (scrubs freed heap blocks, replaces `realloc`), covering CPU deployments and host buffers; CUDA zero-on-free (`cuMemsetD8Async`) and idle KV encryption run in the executor.

## Wire contract, shaping & concurrency

- **Strict subset (`api.rs`):** Mirrors `crates/eidola-server-gateway/src/types.rs` + `cache_key` (`deny_unknown_fields` everywhere; text-only; `stream: true` + `include_usage: true`; ≤ 32 MiB, depth ≤ 64, values ≤ 2^18; ≤ 4 stops × 256 B; `tool_choice` `auto`/`none`). Keep `eidola_common::engine_protocol` and gateway mirrors in sync.
- **Prompt, cache & usage:** Render from order-preserving JSON parse; `encode_prompt` prevents control-token injection. Validate `cached_prefix` budget and hit at first admission before opening the stream (`409`). Emit running `usage` on every delta/held-back chunk; set `continuable` on `length` endings only when exact resumption holds.
- **Shaped responses (`http.rs`, `eidola_common::stream_shape`):** Frame streams at `STREAM_CADENCE` (4 KiB / 20 ms, `no-transform`, no compression); pad non-stream responses to `body_bucket` (≥ 4 KiB). Probes require unpadded `/healthz == "ok"` and `/v1/engine/info` reporting pinned model, weights hash, and `verified-readonly`.
- **Concurrency (`worker.rs`):** `MAX_REQUESTS` admission permits are taken before the body is read and held to the last token (`503 overloaded` only there, pre-admission); `preparation_slots` (at most 8) bound reading, parsing and tokenizing, and are waited for, never refused. Host sizing (`host_memory_bytes`) counts each slot at its preparation peak and each permit at what a live request keeps (`live_request_bytes`, measured by `tests/live_memory.rs`). Engine-thread exit is fatal; watchdog trips after `STEP_STALL_LIMIT` (120 s), flips `/healthz` to `503`, fails streams, and calls `libc::_exit(70)` (skips device scrub). SIGINT/SIGTERM drain boundedly.

## Logging, telemetry & configuration

- **Content-free & OTLP (`telemetry.rs`):** Never log prompts, outputs, cache keys/salts, or per-request details (`ApiError::Display` is category-only; secrets zero on drop); log lifecycle only; `RUST_LOG` is ignored (fixed `info`). OTLP exports metrics/logs only (bundled roots) when prefixed `OTEL_EXPORTER_OTLP_ENDPOINT` is set; `engine.node.*` exports every 60 s with length-leaking counters floored to quanta, pool occupancy quantized to 1/256, and random `instance_id` matching `service.instance.id`.
- **`EIDOLA_ENV_PREFIX`:** All vars required (no defaults) via `eidola_common::env` (`ENGINE_` in pinned configs, no bare fallback). Measured vars parse via `eidola_common::engine_deployment::parse_measured` (shared with gateway `build.rs`; `KV_BLOCK_SIZE` divides 256 with `PREFIX_CACHE=true`); secrets are strictly `GATEWAY_TOKEN` and `OTEL_EXPORTER_OTLP_{ENDPOINT,HEADERS}`. Keep `cuda.rs` KV/host derivations aligned with `engine_deployment` minimums.

## Release image & commands

- `just dev` / `just services` run the catalog Qwen3.5-2B checkpoint on the CPU executor (`oci/local/Containerfile`). Bind mounts remain `WEIGHTS_STORAGE=dev-writable`; only the separate development gateway accepts that contract. Never relax production storage or pin checks for local development.
- **StageX glibc + kernels (`oci/eidola-server-engine/Containerfile`):** Cross-compiled `x86_64-unknown-linux-gnu` dynamic glibc binary (`-Zbuild-std` + static LLVM `libunwind`, no `libgcc_s`) to `dlopen` CDI-mounted NVIDIA libs; ships glibc + `libcrypto.so.3`, no RPATH/RUNPATH, `USER 65534:65534`. Kernels (`oci/eidola-engine-kernels/Containerfile`) are Nix-built, checked against `kernels.manifest.json`, digest-pinned, and re-verified at assemble and boot.
- **Commands & tests:** `just run engine-server [qwen|qwen35]`, `just engine-direct`, `just engine-image`, `just engine-kernels-image`, `cargo test -p eidola-server-engine [--features cuda]`, `cargo test -p eidola-server-engine --test parse_memory` (also with `-p eidola-gui`). GPU run: `EIDOLA_ENGINE_KERNELS_DIR=<dir> EIDOLA_TEST_CUDA_WEIGHTS=<dir> cargo test --release -p eidola-server-engine --features cuda --test cuda -- --nocapture --test-threads 1`.
