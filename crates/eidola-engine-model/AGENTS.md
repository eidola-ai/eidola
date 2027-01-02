# eidola-engine-model

Config parsing, mmapped safetensors loader with SHA-256 manifest, exact dequantization, and dense reference forwards (the numerics oracle). Never depend on `eidola-engine`. Per-architecture state and file maps: [`../eidola-engine/architectures/README.md`](../eidola-engine/architectures/README.md). AGPL-3.0-only.

## Layout and numerics contract

- **Shared root:** `safetensors.rs` (`WeightSet` hashes semantic files once, rejects non-UTF-8 names), `numeric.rs`, `tensor.rs`, `compare.rs` (`NonFinite` on NaN/Inf); `rounding.rs` (every BF16 forward's bits, DeepSeek's included), `linear.rs`, `deltanet.rs`, `attention.rs` (Qwen3.8's kernels, shared with Qwen4 and Muse). A change to any of them must leave every user's suite unchanged.
- **Sibling architectures:** `src/mimo/`, `src/deepseek/`, `src/qwen/`, `src/qwen4/`, `src/muse/` (independent).
- Fixed reduction order (`tensor::dot` 16-lane → halving tree → tail; ascending position/expert sums) and deterministic f64 transcendentals (`det_exp`, `det_ln`, `det_sin_cos` — never libm).
- CPU executors call public kernels directly; MiMo is f32, DeepSeek/Qwen match BF16/FP8/FP4 rounding (nearest-even, saturating; NaN → `+0` on cast, `-inf` in top-k).

## Architecture quirks (silent-wrong-output traps)

### MiMo-V2.6 (`src/mimo/`)

- Read `hybrid_layer_pattern` and `moe_layer_freq` from config — never hard-code ratios.
- Global: 4 KV heads, `rope_theta = 1e7`; sliding: 8 KV heads, `swa_rope_theta = 1e4`.
- Partial NeoX RoPE: f64 `int(head_dim * partial_rotary_factor)` (64 of 192) on `[0, 64)`.
- Sliding window 128 includes query (`q - 127 <= k <= q`); sinks on sliding layers only.
- `attention_value_scale` (0.707 Flash / 0.612 Pro) folds into f32 `o_proj` only; GPUs apply as epilogue scalar, never in BF16.
- `o_proj` is BF16; FP8 scales are arbitrary f32; MXFP4 packs `2i` low nibble, E8M0/32.
- Rank-major fused QKV (`[Q_c | K_c | V_c]` per `tp_size`) tiles FP8 scales per chunk: `(r / R) * tiles_per_chunk + (r % R) / 128`, not `r / 128`.
- Router: `sigmoid(x·Wᵀ)` in f32 (BF16 weights), top-k on `score + bias` (ties → lower id), unbiased scores normalized by `sum + 1e-20`.
- Vocab padded to 152,576 (tokenizer 151,675). MTP: `eh_proj([enorm(embed) || hnorm(h_prev)])`, non-chained target hidden states.

### DeepSeek-V4.1 (`src/deepseek/`)

- Compressed layers: YaRN `θ = 160000`; ratio-0 and drafter: `θ = 10000`.
- RoPE rotates **last** 64 dims (adjacent pairs) and attention output unrotates query; window KV quantizes after rotation.
- Global entries stand at group's first position; index keys use unrotated latents.
- Global KV: FP4 + E4M3/16 (saturates); index K/Q: FP4 + pow2/32; FP8 weights: pow2/32×32 (`.scale`); `wo_a` stores FP8, runs BF16; FP4 low nibble first.
- Candidate source pins newest block. Attention runs 64-slot blocks with BF16 weights in value sum only (canonical right-aligned window; `reference_prefill` for upstream).
- Sub-layers apply prior mHC collapse (`comb[i][j]` old `i`→new `j`; 1 softmax-col + 19 row-col Sinkhorn).
- Router: `sqrt(softplus)` (bias selects only); weight multiplies SwiGLU hidden before down-proj quant.
- Engram pads lookbacks `< 0` with pad id; NaN gate → `+0`.
- Drafter reads post-Engram mean, attends bidirectionally over draft slots, reads window in ring-slot order; `image_token_id` refused; splits need `check_split`.

### Qwen3.8 and Qwen3.5 (`src/qwen/`)

- All RMSNorms are zero-centred (`1 + w`) **except** DeltaNet gated norm (plain `w`).
- Attention gate is `sigmoid`; DeltaNet gate is `silu(z)`; `q_proj` interleaves `[Q_h, gate_h]` per head.
- Text M-RoPE: partial NeoX on first 64/256 dims, BF16 per op; contiguous GQA (`h / 3` DeltaNet, `h / 6` attention).
- Conv history starts zero holding raw projections (tap 3 = current); `β` is BF16, `α` is f32.
- State `S[h][i][j]` (key-major) decays **before** read; queries scale by `128^-0.5` after L2 norm (eps inside root).
- FP8 activation scale is `amax / 448`; MTP input is `[normed embed || normed hidden]`; vision placeholders embed their own rows (no vision path); ids past the vocabulary are refused.
- **Qwen3.5:** BF16 weights, tied `lm_head`, F32 `A_log`/gated-norm weights round to BF16 at load.

### The Qwen family's vision encoder (`src/qwen_vision/`)

- Layers use the tanh GELU, the merger the exact one; rotation and attention scores are f32 with f32 cosines (the text model's are BF16).
- Patches stay in merge order; after an image, rotary positions fall behind the KV index.

### Qwen4 (`src/qwen4/`)

- Four residual streams: the HC/PLE norms run per 2,048-wide stream, the MTP hidden norm over all 8,192 at once.
- n-gram `ple_layer_index` is the position in the listed `ple_layer_ids`; the context resets after `<|endoftext|>`.
- Routed-expert outputs: `bf16(y · w)` summed in f32 in router-rank order, one rounding (not Transformers' expert-id loop).
- Indexer: group key from the BF16 mean of four raw keys, rotated at the group's first position; dense while complete groups ≤ budget; the open group always attends.

### Muse Glimmer 1.5 (`src/muse/`)

- NVFP4 packs `2i` low nibble; only MLP inputs are FP4 (stored `input_scale`).
- Layer norms are zero-centred (`post_norm_eps` after a block), the final norm and the drafter's plain, the embedding's weightless and skipped by the drafter.
- Global layers have no RoPE; `qk_scale` multiplies normed queries only.
- Soft-capped logits tie often at the top (lower id wins); the drafter reads the head uncapped.

## Verification and goldens

```sh
cargo test -p eidola-engine-model
cargo test --release -p eidola-engine-model --test mimo_real_flash -- --ignored
cargo test --release -p eidola-engine-model --test deepseek_real_full -- --ignored
cargo test --release -p eidola-engine-model --test qwen_real -- --ignored
cargo test --release -p eidola-engine-model --test qwen_health -- --ignored
cargo test --release -p eidola-engine-model --test qwen_vision_real -- --ignored
cargo test --release -p eidola-engine-model --test qwen4_real -- --ignored
cargo test --release -p eidola-engine-model --test qwen4_health -- --ignored
cargo test --release -p eidola-engine-model --test muse_real -- --ignored
cargo test --release -p eidola-engine-model --test muse_health -- --ignored
```

- **Agreement is not health:** real-weights tests check `golden/*/upstream*-sha256.json` first and enforce health floors; regenerate goldens via dev-only Python under `golden/{mimo,deepseek,qwen,qwen4,muse}/`.
