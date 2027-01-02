# eidola-engine

Serving core of Eidola's inference engine: executor seam, paged KV, salted prefix cache, scheduler, speculative decoding, and reference sampler. Knows nothing about weights, numerics, tokenizers, or HTTP. Per-architecture state and file maps: [`architectures/README.md`](architectures/README.md). AGPL-3.0-only.

## Seam and determinism

- Normative contract: [`src/executor.rs`](src/executor.rs) (`Executor`, `StepInput`, `StepOutput`, `Maintenance`, `TableUpdate`).
- Executor owns device and host-tier memory; host owns all allocation decisions.
- Step order: `Maintenance` → `TableUpdate`s → forward → on-device sampling/draft/verify/accept.
- Maintenance order: demotions → zeros & slot resets → promotions → encrypt/decrypt → host zeros.
- KV and logits depend only on the token prefix — never on batching, chunking, slot, or block.
- Greedy output is bit-identical across draft widths, chunkings, preemptions, and graph replay.
- `src/sampling.rs` is bit-exact (`f64`, `(seed, position, stream)` RNG, `det_exp`, `pinned_sum`).
- GPU samplers must be Eidola kernels — never FlashInfer Philox.
- `ModelSpec::sampleable_vocab_size` wraps rows in `Logits`; padded ids cannot be sampled or submitted.
- *MiMo (`All`):* blocks depend only on covered tokens; MTP rows index by consumed token with boundary taps.
- *DeepSeek (`Chain`):* decoder/drafter windows run only the causal triangle from `RowAux::chain_start`.
- *Qwen (`StateSpec`):* boundary state buffers + per-slot tail (`block_size - 1 + k`); drafts never write stored states; `SaveState` precedes `ResetSlot`.
- *Qwen4:* the same seam; its state's parts (`StateGroupSpec`s) share one buffer image, and its n-gram context is `token_history` (never in a snapshot).

## Paged KV and prefix cache

- Sliding-window layers are paged (not rings) so blocks can be shared.
- A hit of `m` blocks needs full blocks `0..m`, attached sliding windows, and (if stateful) a snapshot at `m - 1`.
- Keyed sequences retain windows/snapshots at three points (**branch**, **regeneration**, **continuation**), and at a fourth the request names: `resumed_prompt_tokens`, the prompt the next turn goes on from after a tool loop or a continued answer.
- Window blocks and snapshots no current point or branch needs are *superseded* and go first under pressure, to free host room if there is any, before any eviction or demotion; a wrong mark or hint may cost hits, never correctness.
- `required_cached_tokens` checks once at first admission via side-effect-free `KvManager::lookup` before compute, promotion, or decryption.
- Shorter hits refuse (`FinishReason::CachedPrefixMissing`) without blocking peers; never re-checked after preemption.
- Observed cache hits never feed into pricing.
- Eviction walks unreferenced trie leaves LRU-first; `strip_window` reclaims idle sliding windows (`protect` shields promoting chains).
- Host tier (`host_blocks`) holds ciphertext only; demotes whole encrypted entries, promotes only mapped blocks.

## Privacy invariants

- `BlockHash::root` requires `EngineSalt`; unkeyed requests use `CacheScope::Private` (random salt, purged on finish).
- `Lineage` derives `engine_salt` and `kv_key` via HMAC-SHA256 under per-process `BootKey`; client keys never enter `Engine`.
- `CacheKey`, `EngineSalt`, `KvKey`, `BootKey` live in single heap allocations zeroed on drop and redact `Debug`.
- `Engine::kv_keys_held` drops to 0 after request finish and `Engine::flush`.
- `KvManager::decref` always queues `Maintenance::Zero`; host frees queue `ZeroHost`; released slots queue `ResetSlot`.
- Unmapped held blocks/snapshots are ChaCha20-encrypted under `kv_key` (`src/kv_cipher.rs`).
- `All` nonces use `(hash, group)`; `Chain` blocks and state snapshots use a monotonic counter (`kv_nonce_attached`).
- `idle_ttl_ms` (15 min) and `max_age_ms` (2 h) enforce on lookup and scrub via `Engine::sweep`.
- RAM-only, zero I/O; host tier is `mlock`ed and node refuses swap.

## Scheduling and speculation

- Strict FCFS; admit waiting requests only in preemption-free steps; head-of-line blocks peers (prefix refusals do not).
- Shedding order before preempting newest peer or ending `KvExhausted`:
  1. Drop drafts across the whole step (`k` → `0`, never partial) when a KV pool refused; a row only the state pool refuses returns its blocks and sheds no drafts.
  2. Shrink prefill chunk to the next block boundary.
  3. `unpin` the sequence's branch and regeneration retention.
- Draft width stays at configured `k`, or follows `ModelSpec::draft_steps`: by the number of running sequences alone, never by anything else of a request (acceptance, content, length), since it shows in everyone's timing; `ModelSpec::validate` enforces a nondecreasing bucket ladder.
- `Engine::new` rejects non-progress configs; preemption is recompute-based with keyed RNG streams.

## Verification

```sh
cargo test -p eidola-engine
```

- Covers `engine`, `idle_encryption`, `required_prefix`, `host_tier`, `window_chain`, `recurrent_state`, `qwen4_state`, `window_eviction`, `snapshot_eviction`, `seam_transcripts`.
- Update `tests/seam_transcripts.rs` digests only with deliberate seam step-stream changes.
