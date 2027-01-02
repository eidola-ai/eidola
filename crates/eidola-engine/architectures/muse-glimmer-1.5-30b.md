# Muse Glimmer 1.5 30B

`meta-models/Muse-Glimmer-1.5-30B-NVFP4`, text only, on one Blackwell GPU, with the DFlash-2 drafter of `meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant`.

**Status: the reference forward equals Transformers' unmodified model code bit for bit, run over our own port of vLLM's NVFP4 arithmetic, and the drafter equals our rebuild of vLLM's, on synthetic fixtures and on the released NVFP4 checkpoint, which passes its health check. Against vLLM and Transformers on a GPU it is as far from each as they are from one another. The CPU executor equals that forward bit for bit through the real scheduler, and drafts with the block drafter. A CUDA executor runs the model and its drafter on one GPU.** Nothing is deployed on either executor, and the node offers neither. `eidola_common::architecture::Architecture` has no variant for it: a variant names its prompt format, and the chat layer has none for this model.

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

1. **The reference forward** (`eidola-engine-model`): an f32 forward with the released model's rounding points, equal bit for bit to Transformers' unmodified `muse_glimmer` over our ports of vLLM's NVFP4 arithmetic and drafter, with the operations they leave open pinned; then, since a port can share a misreading with the forward, compared with the engines themselves (below); and a health check on the real checkpoint (a known one-word answer and a next-token accuracy floor over a fixed passage).
2. **The CPU executor** (`eidola-engine-cpu`) equal to that forward bit for bit through the real scheduler: chunkings, interleavings, prefix hits, contexts past the window, and drafts accepted and rejected.
3. **The CUDA executor** (`eidola-engine-cuda`): held to measured bounds against the CPU executor step by step, and, over the whole model, to distributions: over many positions of varied text its distance from the reference may not exceed what rounding alone makes, measured at the same positions. No single token is ever compared with vLLM's. Its own reproducibility is exact: the same greedy and seeded sampled tokens whatever the batch, the chunking, a cache hit or the draft width.

## The reference forward

`eidola-engine-model`'s `muse` module reads the released `config.json` files (unknown keys and unsupported values refused) and runs the text model and the drafter from either release, NVFP4 or BF16, in f32 with the released code's BF16 rounding points, over any contiguous range of positions with carried state. Where that code leaves the arithmetic open the forward fixes it: sums in the crate's pinned order, deterministic transcendentals, correctly rounded reciprocals in the FP4 activation quantiser, attention weights kept in f32, and ties to the lower token id.

**What the goldens cover** (`golden/muse/README.md`). The model's structure, norms, rotation, gate, residuals and soft cap are Transformers' own code, unmodified. The NVFP4 decoding, the activation quantiser, both products, the order of every sum and the transcendentals are ours on both sides: there, equality shows that the Rust and the Python agree, and nothing about vLLM.

On synthetic fixtures in both formats, with head ties, soft-capped logits, zero and saturated activation blocks and sequences past the window planted, the forward equals the pinned Transformers reference bit for bit (logits, every layer's stream and cache) as one call, one token per call, in chunks, and resumed from saved state; the drafter equals the rebuilt vLLM one (context, candidates, selector scores, drafts).

On the released NVFP4 checkpoint, over a 2,600-token passage past the window, all 52 layers equal the pinned reference: the most likely token at every position, the last 32 positions' logits and every layer's stream there, as one call and in calls of assorted lengths, and a whole drafted block. Healthy: the model answers "Paris" to a one-word question after its own reasoning; next-token accuracy is 0.999 over text the passage already holds and 0.957 and 0.966 over the checkpoint's licence recalled from memory, where every miss is a plausible other word; the drafter keeps all 15 drafts over copied text, 2.9 over recalled text and 5.6 over the model's own short reply. vLLM, serving the same checkpoint on a B200, scores 0.961 over the first 1,024 tokens of the passage, where this forward scores 0.957 (40 and 44 misses in 1,023).

### Against the engines themselves

Nine replies sampled from this forward (prose, reasoning and code; 1,369 positions) were scored by it on a CPU and, on a B200, by vLLM and by Transformers with PyTorch's own kernels. Transformers does not read NVFP4, so its NVFP4 run uses our decoding and quantiser; its run of the unquantised release uses nothing of ours. The distance is the total variation between two next-token distributions, over each side's 20 likeliest tokens, averaged over the positions: 0 for the same distribution, 1 for two that share nothing.

| | This forward | vLLM | Transformers, NVFP4 |
|---|---|---|---|
| vLLM, NVFP4 | 0.059 | | |
| Transformers, NVFP4 | 0.058 | 0.059 | |
| Transformers, unquantised release | 0.072 | 0.072 | 0.072 |

Two copies of the NVFP4 model that differ only by noise, a tenth of every layer's output moved by one BF16 step, are 0.060 apart. Rounding is amplified because the MLP's inputs are quantised to FP4: a change of one BF16 step there is seven to eight times as large after the quantiser. Truncating the activation scales instead of rounding them, a deliberate fault, puts the model 0.065 from vLLM; a smaller one would not show in this figure.

**Single positions can differ sharply.** After "Lübeck, D", vLLM gives "anzig" 0.999 where this forward gives "öb" 0.51 and "umb" 0.28: 9.4 nats on one token. Transformers also prefers "umb", on both releases; with the noise above, 3 of its 16 NVFP4 runs give "umb" about as little probability as vLLM does.

**Step by step**, each from vLLM's own recorded input to it (all 52 layers, the last 40 of 202 tokens), the differences are of four kinds:

- vLLM rounds once after the rotation and once after `silu · up`; Transformers, and so this forward, rounds twice. With vLLM's rounding the rotated queries and keys agree in 99.95 % of entries or more, and every block scale of `down_proj`'s input does.
- The GPU's approximate reciprocal sends a value exactly halfway between two FP4 codes to the other one. Every code that differs is such a tie: 1,016 of 1.0 M at the gate and up inputs, over 12 rows of the 13 layers where those products differ, and 7,238 of 41.5 M at the down input.
- Attention differs by 0.13 % in every layer, under one BF16 rounding (0.17 %), with no bias in scale (below 5 in 100,000). vLLM's kernel does not expose where it rounds.
- The products of equal inputs differ at about 0.2 % of entries at most, as sums taken in another order do.

The norms, the gate, the residuals, the head and the soft cap agree: from vLLM's last stream this forward's head gives vLLM's probabilities. A whole layer, from vLLM's input to it, is a median 3.5 % of that layer's own update away from vLLM's (5.1 % at most; the first token aside), as far as rounding the attention weights to BF16 moves it.

This leaves unseen: an error in attention smaller than the 0.13 % already there; anything that appears only past 202 tokens, such as the sliding window's edge, which only the goldens cover; and the drafter.

## The CPU executor

`eidola-engine-cpu`'s `muse` module runs the reference forward's own code over paged f32 KV: one global group and one `Sliding { 2048 }` group, each with its own block count, and no per-slot state. It takes the model and its own configuration, so it needs no `Architecture` variant; the node cannot select it until there is one.

Verified on both synthetic fixtures, every position of every step against the dense forward: assorted chunkings and step budgets, interleaved requests, a request alone and beside others, hits at all three retained points, preemption, sequences of many windows in a small sliding pool, global layers without a rotary position, greedy ties at the soft cap, and the released code's logits for the golden sequence through the engine. The fixtures' window is 16 positions; the released 2,048 runs over the BF16 fixture's weights with the window set by the test, since no tensor's shape depends on it. On the released NVFP4 checkpoint (`tests/muse_real.rs`) the first four layers, one of them global, match over two short interleaved requests and a prefix hit; the whole model has not run through the engine.

**Drafting.** A decoding row whose last token is at `p` runs the drafter first, from the context KV earlier steps wrote before `p`, then one target pass over that token and the drafts. The streams of that pass become the context at every position it ran. The block is always the drafter's whole one, whatever width a step verifies, because its rows attend to one another: draft `i` is then the same at every width. The context is an ordinary `Sliding { 2048 }` group, encrypted, cached and zeroed with the target's. Candidates are ranked among the ids the model may emit.

The path through them is the request's own sampling over the selector's scores, each step drawn with the random value the target will use at that position; a greedy request takes the best-score path. `eidola-engine-cpu`'s `muse::selector` pins the arithmetic. On the released checkpoint at its default sampling, over nine replies of prose, code and reasoning, one seed each, this took 6 % more tokens a step than the best-score path when verifying 7 drafts (standard error 2 %; better on all nine) and 4 % when verifying 3.

Verified at every width of the fixtures' block (0 to 7) and at 3, 7 and 15 with the block set to the released 16 rows: what a request emits is the same as undrafted, greedy and sampled; every drafted block equals the reference drafter over the dense forward's streams; drafts wrong at any chosen depth, or the other id of a tie, change only the number of steps; the target's KV is the same bytes; a request's drafts do not depend on its batch-mates, on the chunks its prompt ran in or on a cache hit, and equal a path worked out separately from the definition. On the released checkpoint, the first four layers with the drafter reading their streams emit the same tokens at widths 0 and 15, greedy and sampled, over one short prompt; the drafter on the whole model has not run through the engine.

**What the window costs.** A retained prefix-cache point needs the 2,047 positions before it in all 39 sliding layers: 16 blocks of 128, 81.8 MB, as much as 6,144 positions of global KV, and 41.9 MB more in the drafter's five when drafting. Two points less than a window apart share the blocks they have in common. Windows, not conversation length, can therefore be what limits the cache, and a conversation whose window was taken back is recomputed from the last point that still has one, or from its start.

## The CUDA executor

`eidola-engine-cuda`'s `muse` module runs the target and the block drafter on one GPU, over three paged KV groups: one global, one `Sliding { 2048 }`, and the drafter's own. As for the CPU executor, a request's tokens are chosen from the target's logits under its own seed, so drafts change only the number of steps. It has two profiles: *exact* equals the reference forward bit for bit and is for checking; *fast* is for serving, and is held to bounds.

The attention's and the head's weights are kept in BF16, and the MLP's run on the tensor cores in FP4. Uniform decode steps replay captured graphs, for no drafts and for each configured width; any other runs the same launches directly.

**The draft width can follow the load.** Drafting pays most when few sequences run and costs when many do, so a configuration may name steps (`eidola_common::engine_deployment::DraftSteps`), such as `7:6-8,3:48-64,0`: 7 drafts until more than 8 sequences run and again at 6 or fewer, 3 until more than 64 and again at 48 or fewer, none beyond. The width follows the number of running sequences and nothing else of them, since it shows in every running request's timing. On one B200, output tokens a second in seven-turn conversations, by width:

| Conversations at once | 0 | 3 | 7 | 15 |
|---|---|---|---|---|
| 1 | 95 | 219 | 249 | 262 |
| 8 | 669 | 1,167 | 1,279 | 1,260 |
| 32 | 1,818 | 2,263 | | |
| 64 | 2,611 | 2,712 | 2,301 | 1,606 |
| 128 | 2,143 | 2,070 | | |

These are fixed widths; the steps themselves, and loads between 64 and 128, have not been measured. Widths 7 and 15 ran with larger steps and window pools. At 128 the pools were too small for the windows worth keeping, and recomputed prompts hide most of what drafting costs.

Its host tests run the same planner and, for our own kernels, the same bodies without a GPU. The tests that need a card skip themselves without one.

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
- Wider draft caps, for this architecture alone: a deployment drafts at most 8 tokens on the CPU and 3 on CUDA (`Architecture::max_draft_tokens`), and this drafter was trained to draft 15 in one pass. With them, draft steps in its deployment (`DRAFT_STEPS`, `Architecture::draft_follows_load`).
- A sizing model of its own: how the sliding and global pools, and the host tier, share memory.
- Serving on a GPU: the node's Muse arm for the CUDA executor, a catalog row and a deployment.
