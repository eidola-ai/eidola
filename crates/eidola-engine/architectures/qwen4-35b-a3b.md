# Qwen4-35B-A3B

`Qwen/Qwen4-35B-A3B-FP8`, text only, on one Blackwell GPU. The architecture is `eidola_common::architecture::Architecture::Qwen4Moe35BA3B`.

**Status: the reference forward is exact against the pinned released modelling code on a synthetic fixture, and the CPU executor equals it bit for bit through the real scheduler; neither has run the released checkpoint.** The node serves it on the CPU executor (exact on a synthetic dev model, end to end) and on the CUDA executor's fast profile; it is in the catalog with a pinned one-B200 deployment, not launched, whose weights pack is reproducible from the repository at the catalog's revision.

## The model

- **A hybrid of 40 layers.** Three Gated DeltaNet layers then one sparse-attention layer, ten times over; every layer's feed-forward is a mixture of experts. Hidden size 2,048.
- **Four residual streams.** The embedding is copied into four streams of 2,048. Before each attention and each feed-forward block a gated mixer normalises each stream, weighs them through a rank-256 bottleneck and averages them into the block's input; the block's output is added back to each stream with a learned per-stream weight. A last mixer collapses the streams for the head. There is no other residual norm.
- **Gated DeltaNet.** Qwen3.8-27B's layer (`qwen3.8-27b.md` → The model) with 32 value heads instead of 48, and a sigmoid rather than SiLU gate on its output norm. Its state is 32 FP32 128 × 128 matrices a layer, about 63 MB a sequence over the 30 layers.
- **Sparse attention.** 16 query heads and 2 KV heads of 256, per-head norms on queries and keys, rotary position on the first 64 dimensions, a sigmoid output gate. An indexer (4 query heads and one key head of 128) scores groups of four consecutive keys, each compressed to its mean, and the query attends to the 512 best complete groups plus its own unfinished group. Below 2,052 positions every group is selected and the layer is dense attention. KV is 20 KiB a position in BF16.
- **Mixture of experts.** 256 experts 512 wide, eight chosen a token by a softmax router and renormalised, plus a shared expert of the same width scaled by a sigmoid gate.
- **Hashed n-gram embedding.** At the start of the second layer, the bigram and trigram ending at each token are hashed into sixteen heads of a 160-million-row table of 128-wide rows (20.5 GB in FP8 with one scale), projected to a key per stream and a shared value, gated by each stream, passed through a short causal convolution and added to the streams. Its convolution keeps nine positions of state.
- **One MTP drafting layer** of the sparse-attention kind, run repeatedly to draft several tokens; it shares the embedding and the head.
- **Precision.** The experts are FP8 E4M3 with an F32 scale per 128 × 128 block, and the n-gram table is FP8 with one scale. Everything else (the embedding, the head, the attention, the DeltaNet, the indexer, the routers, the shared experts and the residual mixers) is BF16.
- **Size.** 60.2 GB in 33 shards: 38.8 GB that a GPU holds (the MTP layer's 0.9 GB included), the 20.5 GB n-gram table, and a 0.9 GB vision encoder the text path never reads.

## Naming

The variant is `Qwen4Moe35BA3B`; its module in the model, chat, CPU and CUDA crates is `qwen4`; its test, example, script, fixture and kernel source files carry the prefix `qwen4_`. The `qwen` module and `qwen_*` files belong to Qwen3.8 and Qwen3.5, whose code this architecture does not share at the module level, and no `qwen_*` pattern matches a `qwen4_*` name.

## How it will be verified

As for the other architectures, each level is held to the one before it:

1. **The reference forward** (`eidola-engine-model`): an f32 forward with the released model's rounding points, exact against the released modelling code (Transformers' `qwen4_moe`, and vLLM's for the drafter) with its unspecified operations pinned, and a health check on the real checkpoint (a known one-word answer and a next-token accuracy floor over a fixed passage). Against the reference as it runs on a GPU, ours must be no further than the reference is from itself, expert-routing and indexer-selection flips included.
2. **The CPU executor** (`eidola-engine-cpu`) equal to that forward bit for bit through the real scheduler: chunkings, interleavings, prefix hits at state snapshots, contexts past the indexer's 2,048-token budget, and drafts accepted and rejected.
3. **The CUDA executor** (`eidola-engine-cuda`): an exact profile equal to the CPU executor, and a fast serving profile held to measured bounds and reproducible (greedy and seeded sampled tokens) whatever the batch, the chunking, a cache hit or the draft width.

## The state in the serving core

Qwen4 runs on Qwen3.8's seam (`qwen3.8-27b.md` → The recurrent state in the serving core) with nothing added to the engine: its `StateSpec` has two groups, `deltanet` and `ngram`, whose parts share one buffer image, so the n-gram convolution's nine positions are stored, snapshotted, zeroed, encrypted and demoted with the DeltaNet state by the same code. The n-gram hash's context (the two ids before a row) is the seam's `token_history`: the host passes it with every row, so no buffer or slot holds it. The indexer's state lives in the attention layers' KV blocks: each row keeps its raw indexer key after its V, and the row of a group's last position its group's compressed key, so a block's indexer bytes are a function of the tokens it covers and those before, and a query's open group is read back from the pages. `mock::qwen4_like_spec` is the shape the serving core's tests run (`tests/qwen4_state.rs`, and pinned in `tests/seam_transcripts.rs`).

## The CPU executor

`eidola-engine-cpu`'s `qwen4` module runs every step through the model crate's blocks: the row-wise operations over all of a step's rows at once, the recurrences, the injection's convolution and the attention over each sequence's own state and pages. The mixture of experts takes every row of the pass at once; each row's experts are quantised per row and its weighted outputs summed in router-rank order, so its bits do not depend on the rows beside it. The drafter's row at position `s` consumes the token at `s` and the target's four streams at `s - 1`; the draft chain recurses on the layer's own output streams in a copy of its state, and accepted drafts' rows are rewritten from the target's streams in the same step. A drafter block keeps the target's four streams at its last position as its boundary tap.

Verified (`tests/qwen4_engine.rs`, `tests/qwen4_memory.rs`), on the synthetic fixture and bit for bit against the dense oracle: every row's target, drafter and chain logits, every draft and produced token, and every stored state (both parts), across chunk sizes, step budgets, interleavings, a request alone and beside others, prefix hits at every snapshot point, contexts many times past the indexer's budget, the n-gram reset token at block boundaries, preemption, the host tier, and drafts accepted in every pattern, with seeded sampled output equal to undrafted decoding at every draft width, batching and chunking; and in memory, every freed block (indexer keys included) and state buffer zero, and every idle snapshot ciphertext in both its parts.

## Where the code will live

| Crate | Qwen4 code |
|---|---|
| `eidola-common` | `architecture.rs` (`Qwen4Moe35BA3B`, its `Shape` and `SparseMoeDims`), `engine_deployment` (one device: the sparse-MoE sizing rules), `weights_manifest` (required files; `tiktoken.model`, and `tokenizer_config.json` beside it) |
| `eidola-engine` | no code of its own: Qwen3.8's `StateSpec` with two groups and `token_history`; `mock::qwen4_like_spec`; `tests/qwen4_state.rs` |
| `eidola-engine-model` | `src/qwen4/`; `tests/qwen4_*`; `tests/fixtures/qwen4_tiny/`; `tests/data/qwen4-35b-a3b.config.json`; `golden/qwen4/` (pinned reference tooling, upstream hashes, health check) |
| `eidola-engine-chat` | `src/qwen4/` (the encoding, reasoning efforts, parsers); `tests/qwen4_*`; `tests/fixtures/qwen4/`; `dev/qwen4_*` |
| `eidola-engine-cpu` | `src/qwen4/` (`Qwen4CpuExecutor`, its state layout, `Qwen4DenseOracle`); with Qwen3.8, the shared `src/state.rs` (state buffers and slot tails) and the indexer width in `src/pool.rs`; `tests/qwen4_engine.rs`, `tests/qwen4_memory.rs`, `tests/qwen4_common/` |
| `eidola-engine-kernels` | `csrc/qwen4_*` and their `kernels.json` entries; `tests/qwen4_*` |
| `eidola-engine-cuda` | `src/qwen4/`; with Qwen3.8, the shared root `profile.rs`, `memory.rs`, `pools.rs`, `live_state.rs`, `rungs.rs`, `deltanet.rs`, `qwen_sampler.rs`, `fa2_d256.rs` and `grid.rs`; `oracle/qwen4_*`; `tests/qwen4_*`; `examples/qwen4_*`; `scripts/qwen4_*` |
| `eidola-server-engine` | the Qwen4 arms in `lib.rs`, `cuda.rs`, `model.rs`, `pipeline.rs`; `tests/qwen4.rs`, its dev model in `tests/common/` |
| `models/`, `deploy/engine/` | `models/qwen/qwen4-35b-a3b.toml`; `deploy/engine/qwen4-35b-a3b/b200x1/` |

Code another architecture already has and this one needs unchanged (the DeltaNet token recurrence, the FP8 block-scaled GEMM, the grouped expert GEMM, top-k selection) is shared by moving it to the crate's root, with the owning architecture's suites unchanged, rather than called across architecture modules.

## The reference forward

`eidola-engine-model`'s `qwen4` module reads the released `config.json` (unknown keys and unsupported values refused) and runs the text model and the drafter in f32 with the released model's BF16 rounding points, over any contiguous range of positions with carried state. Where the modelling code leaves the arithmetic open the forward fixes it: sums in the crate's pinned order, deterministic transcendentals, FP8 activation scales `amax / 448`, the DeltaNet as its token recurrence, BF16 keys and indexer keys, the routed experts' weighted outputs summed in f32 in router-rank order with one rounding, and router and indexer ties to the lower index. The drafter follows vLLM's without reusing the first step's indexer selection in later steps.

Verified (`golden/qwen4/README.md`): on a synthetic fixture in the checkpoint's formats with ties, a sharp router, end-of-sequence resets and contexts past the indexer's budget planted, the forward equals the pinned Transformers reference bit for bit (logits, every layer's streams, routes, selections and caches, the drafter's steps) as one call, one token per call, in chunks, and resumed from saved state. The released checkpoint's goldens, health check and GPU flip-rate measurement are prepared and not yet run.

## The node

`eidola-server-engine` reads a `qwen4_moe` `config.json` as this architecture (a released shape, or a development model narrower than its hidden size), and the tokenizer from `tiktoken.model` and `tokenizer_config.json`, whose pinned hashes the chat crate checks; both are in the weights hash. Requests are rendered by the chat crate's Qwen4 encoder, and the output parser reads the generated ids, so a control token is never recovered from text; the final end-of-sequence id ends the parse and is not pushed to it.

- **Reasoning effort.** The node's request subset carries no effort, thinking switch or `preserve_thinking`, so every prompt renders at the encoder's defaults: thinking on at effort `high`, every past turn's reasoning kept (so a new turn's prompt extends the last one's, and its cached prefix holds). When the subset carries OpenAI's `reasoning_effort`, it maps `none` to thinking off, `minimal` and `low` to `low`, `medium` and `high` to `high`, and `xhigh` to `xhigh`.
- **Refused:** stop sequences (the parsed output has no text position to end at), continuing a final assistant message (the encoder strips a past answer's outer whitespace and has no continuation mode, so no answer is continuable), and images.
- **The CUDA profile.** The node runs the fast profile, as Qwen3.8's, with the model's split BF16 projections and decode graphs as `CUDA_GRAPHS` says (on in the deployment). Its DeltaNet recurrence is the exact one's, token by token in the same order, with each product fused into the sum it joins (`qwen4_dn_rec`): a sequence's values still depend on nothing but its tokens, and a state value takes four floating-point operations a position where the unfused form takes seven, the bound on the recurrence's speed in a prefill.
- **Sizing.** `1 + S + max(S / 4, 16, P / 8192)` state buffers of 66,191,360 bytes beside a KV pool of `P` positions: the zero state, a base per seat, and a margin every seat shares for the prefix cache's snapshots (a conversation's continuation point, branch and regeneration points) and the fresh buffer a row writes when an entry holds its base. The margin grows with the KV, about one snapshot per cached conversation's KV, and the node takes the most KV blocks for which both pools fit its budget. Snapshots are reclaimed least recently used first, a snapshot a queued request's hit would resume from after every other, demoted to the host tier when there is one, and a step that finds no buffer preempts the newest sequence. The host tier seats no sequence, so it is split by conversation rather than in the device pools' mix: the most KV blocks whose bytes and a state buffer per 8,192 positions of them fit its budget (`engine_deployment::hybrid_host_pools`, Qwen3.8's rule too). A KV block holds every attention layer's K, V and indexer keys, and, when drafting, the drafter's and its tap; the pad blocks are the shared rule in `engine_deployment`.
- **Step scratch.** The executor's bound (`qwen4::executor::scratch_bound`) is computed, with no device, from the functions it sizes its scratch with, and the executor holds every pass's needs and every table it uploads to it. The node refuses a KV budget that leaves no room for it, and the shared rule (`sparse_moe_step_scratch_bytes`) bounds it in either profile. Each seat's page and KV tables are resident on the device at the whole context's width (`qwen4::seats`), and a pass's rows name their seat's rows (`row_table`), so a step uploads only the entries its new blocks and slot resets change. The drafter's page table holds one more entry, and its score table is the same words from the second; its closing groups' tables overlap a word apart. At the deployment's sizing the executor's bound is 11.7 GB, within the shared rule's 12.0 GB: 0.34 GB of the seats' resident tables, a 45 MB table ring (two of the largest step's tables, allocated once), the decode rungs' one 7 MB table, and the step's buffers. The lists' pages, which each layer writes, live in the step scratch, not the tables.
- **Drafting and context.** The deployment drafts three tokens at every step. A draft is accepted only where it equals the token the target samples at that position with the request's own seed, so a drafted request's output equals its undrafted output at any temperature, and greedy requests accept exactly as they would by comparing argmaxes. A sampled request's draft is the drafter's own sample under the request's parameters, drawn with the uniform the target's sample at that position uses (`sampling::propose`), so it equals the target's token whenever the two distributions' cumulative intervals overlap there; a greedy request's is the drafter's argmax. Measured on a B200 at the deployment's sizing (the whole context, its KV and state pools, 128 seats; outputs spread ±192 tokens around 256), for workload B (1,024-token prompts, greedy) and C (seven-turn conversations, each turn 1,760 tokens past the last, sampled at temperature 1, top-p 0.95, top-k 20): milliseconds a generated token for one sequence, output tokens a second for 128, and the share of drafts accepted at each depth:

  | Workload | Concurrency | Undrafted | Drafting every step | Accepted at depth 1 / 2 / 3 |
  |---|---|---|---|---|
  | B | 1 | 4.77 ms | 1.75 ms | 0.89 / 0.86 / 0.84 |
  | B | 128 | 3,422 | 5,023 | 0.95 / 0.84 / 0.72 |
  | C | 1 | 4.98 ms | 2.38 ms | 0.86 / 0.53 / 0.35 |
  | C | 128 | 2,455 | 2,601 | 0.66 / 0.38 / 0.21 |

  The C rows were measured with the drafter's argmax as every request's draft. Drafting nearly triples a single greedy sequence's speed and doubles a sampled one's. At 128 sequences it adds 47 % on B and 6 % on C, where sampling at temperature 1 leaves fewer drafts equal to the sampled token. A draft is one more query per row in every attention layer, and the indexer scores each query against the row's whole context, so drafting's return falls as contexts grow; a node whose traffic is all long contexts at high concurrency may be better served with `DRAFT_TOKENS` at 0.

## Outstanding work

Serving speed. Drafted at 128 sequences on a B200, the node serves about 60 % of a reference serving stack's output tokens a second on workload B and 48 % on C. Most of what remains is the serial DeltaNet recurrence, long-context list attention and the expert GEMMs, whose faster forms sum in a different floating-point order and would change the fast profile's output.
