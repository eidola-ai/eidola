# Qwen4-35B-A3B

`Qwen/Qwen4-35B-A3B-FP8`, text only, on one Blackwell GPU. The architecture is `eidola_common::architecture::Architecture::Qwen4Moe35BA3B`.

**Status: not started.** The variant is a stub: `Architecture::shape` panics for it, and no catalog row or deployment may name it. Nothing below is implemented or verified yet.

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
3. **The CUDA executor** (`eidola-engine-cuda`): an exact profile equal to the CPU executor, and a fast serving profile held to measured bounds and reproducible whatever the batch, the chunking, a cache hit or the draft width.

## Where the code will live

| Crate | Qwen4 code |
|---|---|
| `eidola-common` | `architecture.rs` (`Qwen4Moe35BA3B`, a stub); then its `Shape`, `engine_deployment` (one device) and `weights_manifest` (required files) |
| `eidola-engine` | the seam's state for this architecture (the DeltaNet and n-gram convolution states, the indexer's compressed keys) beside Qwen3.8's `StateSpec`; its mock shape and `tests/qwen4_*` |
| `eidola-engine-model` | `src/qwen4/`; `tests/qwen4_*`; `tests/fixtures/qwen4_tiny/`; `tests/data/qwen4-35b-a3b.config.json`; `golden/qwen4/` (pinned reference tooling, upstream hashes, health check) |
| `eidola-engine-chat` | `src/qwen4/` (the encoding, reasoning efforts, parsers); `tests/qwen4_*`; `tests/fixtures/qwen4/`; `dev/qwen4_*` |
| `eidola-engine-cpu` | `src/qwen4/`; `tests/qwen4_*` |
| `eidola-engine-kernels` | `csrc/qwen4_*` and their `kernels.json` entries; `tests/qwen4_*` |
| `eidola-engine-cuda` | `src/qwen4/`; `oracle/qwen4_*`; `tests/qwen4_*`; `examples/qwen4_*`; `scripts/qwen4_*` |
| `eidola-server-engine` | the Qwen4 arms in `lib.rs`, `cuda.rs`, `model.rs`, `pipeline.rs`; `tests/qwen4*.rs` |
| `models/`, `deploy/engine/` | a catalog row and a one-B200 deployment, when the engine serves it |

Code another architecture already has and this one needs unchanged (the DeltaNet token recurrence, the FP8 block-scaled GEMM, the grouped expert GEMM, top-k selection) is shared by moving it to the crate's root, with the owning architecture's suites unchanged, rather than called across architecture modules.

## Outstanding work

Everything: the reference forward and its health check, the chat format, the serving core's state for this architecture, the CPU and CUDA executors and their kernels, the node, a catalog row and a deployment, and speed measured against a reference serving stack on the same GPU.
