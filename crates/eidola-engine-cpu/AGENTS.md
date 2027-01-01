# eidola-engine-cpu

CPU reference executors for Eidola's inference engine: `src/mimo/` (`MimoCpuExecutor`), `src/deepseek/` (`DsCpuExecutor`), `src/muse/` (`MuseCpuExecutor`), and `src/recurrent/` (`RecurrentExecutor`, whose `RecurrentModel` seam `src/qwen/` fills for Qwen3.8/3.5 as `QwenCpuExecutor` and `src/qwen4/` as `Qwen4CpuExecutor`; the other three stay apart, so each reads whole). Shared root: `src/page.rs` (`PageBuf`, `Tag`), `src/maintenance.rs` (a group's blocks, host tier and tables, and the one maintenance interpreter), `src/pool.rs`, `src/state.rs` (state buffers and slot tails, laid out by `src/recurrent/state.rs`). Per-architecture state: [`../eidola-engine/architectures/README.md`](../eidola-engine/architectures/README.md). AGPL-3.0-only.

Oracle every GPU executor diffs against: proves paged, chunked, prefix-cached, preempted, and speculative execution through `Engine` reproduces `eidola-engine-model` **bit for bit** (`f32::to_bits`, zero tolerance).

## Bit-exactness and memory invariants

- Never reimplement kernels: call `eidola-engine-model`'s public kernels in reference order (KV ascending).
- Call `eidola_engine::sampling` (over `sampleable_vocab_size`) and `eidola_engine::kv_cipher` directly.
- Every KV row and state buffer carries a `Tag` (position/token).
- Unmapped, zeroed, encrypted, or wrong-position reads, shared writes, off-boundary resumes, and drafting at pos 0 panic.
- `PageBuf` allocates whole page-aligned pages zeroed before drop.
- `Encrypt`/`Decrypt` XOR payload bytes **and** tags (fresh ChaCha20 block per range) so encrypted reads fail tag checks.
- Per-slot state allocates once and zeroes in place on `ResetSlot`.
- Host tier (`host_blocks`) is `mlock`ed and refuses to start if locking fails; keep test tiers small and sequential for CI `RLIMIT_MEMLOCK`.

## Drafter and architecture row-layout invariants

- **Muse drafter:** always the drafter's whole block, never `k + 1` rows: they attend both ways, so a shorter block is another draft. The path through its candidates is the request's own sampling over the selector's scores; `src/muse/selector.rs` pins that arithmetic for every executor.
- **MiMo MTP (normative for GPU):** depth `d` at slot `s` (`s >= d + 1`) consumes token `s` and **target** hidden state at anchor `a = s - 1 - d` (non-chained vendor convention).
- Uses RoPE `a`, writes KV at `s`, predicts `s + 1`.
- Consumed-token indexing preserves the block invariant; every drafter block stores a **boundary tap** (levels `0..k`) for prefix-hit resumes.
- `MtpHidden::Normed` is default (vLLM/SGLang); `PreNorm` matches llama.cpp.
- **DeepSeek-V4.1:** splits `Encoder`/`Decoder` before layer 20; packs FP8 window KV (528 B) and FP4 global KV + index keys (356 B).
- Decoder runs only from `chain_start`; exact `ToEncoder`/`ToDecoder` transfers are asserted; drafter reads context KV in ring-slot order (no taps).
- **Qwen3.8 / Qwen3.5:** per-boundary DeltaNet buffers (`StatePool`) + per-slot tail (`block_size - 1 + k`); `SaveState` folds and stores before `ResetSlot`.
- Qwen drafting recurses on MTP's normed output, then **canonically rewrites** accepted draft rows from target normed states in the same step.
- **Qwen4:** one state image holds the DeltaNet and n-gram parts; the n-gram context comes from `history_ids`, never a slot. Attention rows keep `[K | V | raw indexer key | compressed key at a group's last row]`; block size is a multiple of the indexer group. Drafting recurses on the MTP's output streams; taps hold the target's four streams.

## Contract for faster executors

1. Honor `eidola-engine/src/executor.rs` and the drafter/state layouts above.
2. Validate against this crate's workloads and diff against `MimoCpuExecutor` or the dense oracle.
3. Document quantization tolerance vs CPU; **batch invariance with itself is bit-exact**.
4. Keep zero-on-free and slot-reset scrubbing observable after maintenance.

## Verification

```sh
cargo test -p eidola-engine-cpu
cargo test --release -p eidola-engine-cpu --test mimo_real_flash -- --ignored
cargo test --release -p eidola-engine-cpu --test deepseek_real -- --ignored
cargo test --release -p eidola-engine-cpu --test qwen_real -- --ignored
cargo test --release -p eidola-engine-cpu --test muse_real -- --ignored
# Muse at every draft width (0 to 7, and 15); the suites themselves run 0, 3, 7 and 15.
cargo test -p eidola-engine-cpu --test muse_engine --test muse_memory --test muse_drafting -- --ignored
```

- CPU numerics tests are slow (~6 min full suite); workspace dev profile builds this crate at `opt-level = 3`, while real-weights `--ignored` tests still need `--release`.
- Keep tests mutation-sensitive (wrong RoPE pos, skipped canonical rewrite, missing tap, skipped zero/tag encryption must fail).
