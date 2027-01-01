# Muse Glimmer 1.5 30B

`meta-models/Muse-Glimmer-1.5-30B-NVFP4`, text only, on one Blackwell GPU, with the DFlash-2 drafter of `meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant`.

**Status: the reference forward and the drafter are exact against the pinned released code, on synthetic fixtures and on the released NVFP4 checkpoint, which passes its health check; the CPU executor equals that forward bit for bit through the real scheduler, and drafts with the block drafter.** No CUDA executor yet. `eidola_common::architecture::Architecture` has no variant for it: a variant names its prompt format, and the chat layer has none for this model.

## The model

- **52 dense layers**, hidden size 6,656, each attention then a SwiGLU MLP of 19,968. The vocabulary is 202,048, the context 1,048,576 positions.
- **Attention.** 32 query heads and 2 KV heads of 128. Three sliding layers then one global, thirteen times over, so the last layer is global. A sliding query sees 2,048 positions, its own included, with rotary position over the whole head (θ 500,000); a global query sees every earlier position with no rotary position at all. Queries and keys are RMS-normalised per head without a weight, queries are then multiplied by 3.87, and a sigmoid gate multiplies the output before `o_proj`.
- **Sandwich norms.** Each block has a norm before it (ε 1e-5) and another between its output and the residual (ε 1e-8), all zero-centred (`1 + w`). The embedding goes through a norm with no weight. The final norm's weight is plain.
- **Soft-capped logits.** `20 · tanh(l · 0.19611613 / 20)`, each step rounded to BF16. Values near ±20 are 0.125 apart, so ties at the top are ordinary; every choice breaks them by the lower token id, after the cap.
- **Precision (NVFP4).** Every projection, the embedding and the head are FP4 E2M1 with an E4M3 scale per 16 consecutive columns of a row and one F32 scale a tensor. The MLP's inputs are FP4 too (W4A4), with a calibrated F32 scale a tensor; everything else takes BF16 inputs (W4A16). The norms and the KV cache are BF16. The model was trained for this format. The BF16 release is the same network.
- **Size.** 17.4 GB in 5 shards, 1.7 GB of it a vision tower the text path never reads; the drafter is 1.9 GB. BF16 is 59.6 GB and 5.5 GB.
- **KV.** 1,024 bytes a layer and position: 13,312 bytes a position in the global layers, and at most 81.8 MB a sequence in the sliding ones.

## The drafter

DFlash-2 drafts a whole block in one pass. Its context, for every position the target has run, is the target's residual streams after layers 1, 13, 25, 37 and 49, projected and normalised once, from which each of its five layers makes that position's keys and values. A block is the last chosen token and up to 15 mask tokens: its rows attend to one another in both directions and to the context in a 2,048-position window. Short convolutions over the block wrap each layer's attention and MLP. Each mask row proposes the 16 best tokens of the target's own head, and a rank-256 selector scores each pair of consecutive candidates. The released code follows the best score; the executor samples the scores as the request samples the target (below). A draft is kept only if it equals the token the target chooses, as everywhere in the engine.

## Naming

The module is `muse` in the model, chat, CPU and CUDA crates; test, example, script, fixture and kernel source files carry the prefix `muse_`.

## How it will be verified

As for the other architectures, each level is held to the one before it:

1. **The reference forward** (`eidola-engine-model`): an f32 forward with the released model's rounding points, exact against the released modelling code (Transformers' `muse_glimmer`, and vLLM's for NVFP4 arithmetic and the drafter) with its unspecified operations pinned, and a health check on the real checkpoint (a known one-word answer and a next-token accuracy floor over a fixed passage).
2. **The CPU executor** (`eidola-engine-cpu`) equal to that forward bit for bit through the real scheduler: chunkings, interleavings, prefix hits, contexts past the window, and drafts accepted and rejected.
3. **The CUDA executor** (`eidola-engine-cuda`): held to measured bounds against the CPU executor, and reproducible (greedy and seeded sampled tokens) whatever the batch, the chunking, a cache hit or the draft width.

## The reference forward

`eidola-engine-model`'s `muse` module reads the released `config.json` files (unknown keys and unsupported values refused) and runs the text model and the drafter from either release, NVFP4 or BF16, in f32 with the released code's BF16 rounding points, over any contiguous range of positions with carried state. Where that code leaves the arithmetic open the forward fixes it: sums in the crate's pinned order, deterministic transcendentals, correctly rounded reciprocals in the FP4 activation quantiser, attention weights kept in f32, and ties to the lower token id.

Verified (`golden/muse/README.md`): on synthetic fixtures in both formats, with head ties, soft-capped logits, zero and saturated activation blocks and sequences past the window planted, the forward equals the pinned Transformers reference bit for bit (logits, every layer's stream and cache) as one call, one token per call, in chunks, and resumed from saved state; the drafter equals the rebuilt vLLM one (context, candidates, selector scores, drafts).

On the released NVFP4 checkpoint, over a 2,600-token passage past the window, all 52 layers equal the pinned reference: the most likely token at every position, the last 32 positions' logits and every layer's stream there, as one call and in calls of assorted lengths, and a whole drafted block. Healthy: the model answers "Paris" to a one-word question after its own reasoning; next-token accuracy is 0.999 over text the passage already holds and 0.957 and 0.966 over the checkpoint's licence recalled from memory, where every miss is a plausible other word; the drafter keeps all 15 drafts over copied text, 2.9 over recalled text and 5.6 over the model's own short reply. vLLM, serving the same checkpoint on a B200, scores 0.961 over the first 1,024 tokens of the passage, where this forward scores 0.957 (40 and 44 misses in 1,023).

## The CPU executor

`eidola-engine-cpu`'s `muse` module runs the reference forward's own code over paged f32 KV: one global group and one `Sliding { 2048 }` group, each with its own block count, and no per-slot state. It takes the model and its own configuration, so it needs no `Architecture` variant; the node cannot select it until there is one.

Verified on both synthetic fixtures, every position of every step against the dense forward: assorted chunkings and step budgets, interleaved requests, a request alone and beside others, hits at all three retained points, preemption, sequences of many windows in a small sliding pool, global layers without a rotary position, greedy ties at the soft cap, and the released code's logits for the golden sequence through the engine. The fixtures' window is 16 positions; the released 2,048 runs over the BF16 fixture's weights with the window set by the test, since no tensor's shape depends on it. On the released NVFP4 checkpoint (`tests/muse_real.rs`) the first four layers, one of them global, match over two short interleaved requests and a prefix hit; the whole model has not run through the engine.

**Drafting.** A decoding row whose last token is at `p` runs the drafter first, from the context KV earlier steps wrote before `p`, then one target pass over that token and the drafts. The streams of that pass become the context at every position it ran. The block is always the drafter's whole one, whatever width a step verifies, because its rows attend to one another: draft `i` is then the same at every width. The context is an ordinary `Sliding { 2048 }` group, encrypted, cached and zeroed with the target's. Candidates are ranked among the ids the model may emit.

The path through them is the request's own sampling over the selector's scores, each step drawn with the random value the target will use at that position; a greedy request takes the best-score path. `eidola-engine-cpu`'s `muse::selector` pins the arithmetic. On the released checkpoint at its default sampling, over nine replies of prose, code and reasoning, one seed each, this took 6 % more tokens a step than the best-score path when verifying 7 drafts (standard error 2 %; better on all nine) and 4 % when verifying 3.

Verified at every width of the fixtures' block (0 to 7) and at 3, 7 and 15 with the block set to the released 16 rows: what a request emits is the same as undrafted, greedy and sampled; every drafted block equals the reference drafter over the dense forward's streams; drafts wrong at any chosen depth, or the other id of a tie, change only the number of steps; the target's KV is the same bytes; a request's drafts do not depend on its batch-mates, on the chunks its prompt ran in or on a cache hit, and equal a path worked out separately from the definition. On the released checkpoint, the first four layers with the drafter reading their streams emit the same tokens at widths 0 and 15, greedy and sampled, over one short prompt; the drafter on the whole model has not run through the engine.

**What the window costs.** A retained prefix-cache point needs the 2,047 positions before it in all 39 sliding layers: 16 blocks of 128, 81.8 MB, as much as 6,144 positions of global KV, and 41.9 MB more in the drafter's five when drafting. Two points less than a window apart share the blocks they have in common. Windows, not conversation length, can therefore be what limits the cache, and a conversation whose window was taken back is recomputed from the last point that still has one, or from its start.

## Where the code will live

| Crate | Muse code |
|---|---|
| `eidola-common` | `architecture.rs` (the variant and its `Shape`), `engine_deployment` (sizing, draft caps), `weights_manifest` (required files) |
| `eidola-engine` | no architecture code: `Sliding { window }` and global KV groups; the seam for a block drafter |
| `eidola-engine-model` | `src/muse/`; `tests/muse_*`; `tests/fixtures/muse_tiny/`, `tests/fixtures/muse_tiny_bf16/`; `tests/data/muse-glimmer-1.5-30b*.config.json`; `golden/muse/` |
| `eidola-engine-chat` | `src/muse/`; `tests/muse_*`; `tests/fixtures/muse/` |
| `eidola-engine-cpu` | `src/muse/`; `tests/muse_*` |
| `eidola-engine-kernels`, `eidola-engine-cuda` | `csrc/muse_*`; `src/muse/`, `tests/muse_*`, `examples/muse_*`, `scripts/muse_*` |
| `eidola-server-engine` | the Muse arms of `lib.rs`, `cuda.rs`, `model.rs`, `pipeline.rs` |
| `models/`, `deploy/engine/` | a catalog row and a deployment |

## Outstanding work

- The variant, with the chat layer's prompt format.
- Wider draft caps, for this architecture alone: a deployment drafts at most 8 tokens on the CPU and 3 on CUDA (`Architecture::max_draft_tokens`), and this drafter was trained to draft 15 in one pass.
- A sizing model of its own: how the sliding and global pools, and the host tier, share memory.
- The CUDA executor, and a comparison with a GPU serving stack on the released checkpoint.
