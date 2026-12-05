# Qwen4 golden generation (dev-only)

Python tooling that produces the reference outputs the Qwen4 forward (`src/qwen4/`) is checked against, and checks the released checkpoint's health: `Qwen/Qwen4-35B-A3B-FP8` at revision `4d35041fcd017a5608bd83bb65388757919d029c`, text only. It is never a build input: `cargo test` reads only the committed fixture under `tests/fixtures/qwen4_tiny/` and needs neither Python nor the network.

## What the goldens are

The reference is the released modelling code: `transformers/models/qwen4_moe/modeling_qwen4_moe.py` of Transformers v5.26.0, installed from PyPI at that version and run unmodified on a CPU. `qwen4_golden/reference.py` builds `Qwen4MoeForCausalLM` from a checkpoint directory, with the two modules Transformers' FP8 quantiser would swap in (the routed experts as `FP8Experts`, the n-gram table as `FP8Embedding`) holding the checkpoint's tensors as stored; its module docstring gives the details.

The model code states most of its rounding points, and those are followed as written. What it leaves to PyTorch, the C library or a kernel is replaced by `qwen4_golden/pinned_ops.py`, in the namespaces the model code reads it from; its module docstring tables each operation and its rule (the FP8 expert GEMM after the Hub kernel's source with `s = amax / 448`, pinned-order sums, deterministic transcendentals, correctly rounded square roots (PyTorch's own runs through MKL on x86, which neither rounds them correctly nor rounds them alike on every CPU), top-k ties to the lower index, an f32 attention over the indexer's selection with one rounding, and the DeltaNet token recurrence for every call). Two choices are the engine's, not the model code's:

- **The routed experts' sum.** Per token, each chosen expert's output times its weight is rounded to BF16, the `top_k` products are summed in f32 in the router's rank order, and the sum is rounded once.
- **Ties.** The router's and the indexer's top-k break ties to the lower index; the indexer's selection is used in ascending position.

With these in place the reference is a function of the tokens alone: its one-token calls equal its one call bit for bit (checked by `make_synthetic.py`), and the Rust forward reproduces it bit for bit. How far the reference as released on a GPU is from itself and from the pinned one is a separate measurement (`full_session.sh`).

`pinned_ops.check_environment()` refuses to run when `flash-linear-attention`, the Hub `kernels` package or `causal_conv1d` is importable. Transformers 5.26 depends on `kernels`, so `pyproject.toml` overrides that dependency away. `pinned_ops.self_test()`, run by `install()`, refuses to run unless the pinned square roots and powers of two equal exact references on the machine at hand, near-halfway inputs included.

**The drafter.** Transformers has no MTP code. `reference.Mtp` rebuilds the drafter vLLM serves from Transformers' own classes, without vLLM's option to reuse the first draft step's indexer selection in later steps (see the module docstring).

## Setup

Python runs only in disposable containers of one image, `python:3.12-slim@sha256:5b5fe805d367f8f5a359ded6ab2652b7f9a206453ee6ee789c0045ba6ec15016` (Python 3.12.16), with [uv](https://docs.astral.sh/uv/) 0.11.6. This directory is its own project: versions pinned in `pyproject.toml` (torch 2.14.0 from PyTorch's CPU-only index, Transformers 5.26.0, NumPy 2.3.4, tiktoken 0.12.0) and locked in `uv.lock`.

```sh
cd crates/eidola-engine-model/golden/qwen4
docker run --rm -v "$PWD":/work -w /work -v q4-venv:/venv -e UV_PROJECT_ENVIRONMENT=/venv \
    python:3.12-slim@sha256:5b5fe805d367f8f5a359ded6ab2652b7f9a206453ee6ee789c0045ba6ec15016 \
    sh -c 'pip -q install uv==0.11.6 && uv sync --frozen && uv run --frozen python make_synthetic.py'
```

## Synthetic fixture (committed)

`make_synthetic.py` rewrites `tests/fixtures/qwen4_tiny/` (about 10 MB):

- `config.json`: the checkpoint's config keys at small sizes;
- `model.safetensors`: seeded random weights in the checkpoint's storage formats; `qwen4_golden/synthetic.py` gives the dimensions and what is planted (tied router rows, a sharp router, an all-zero indexer key projection, end-of-sequence tokens at each kind of boundary);
- `golden.safetensors`: `tokens` (64); `prefill.*`, the sequence as one call (logits, the head's input, every layer's streams, routes, route weights and indexer selections); `state.*`, every layer's cache after it; `step.logits`, one token per call; `mtp.*`, the drafter's first step over every position and three chained steps.

Output is deterministic down to the file bytes. After regenerating, run `cargo test -p eidola-engine-model --test qwen4_tiny`.

## Recorded hashes

`upstream-sha256.json` records, for the pinned revision, the size of every published file and its SHA-256 (a weight shard's is its Git LFS object id; a small file's was computed from bytes whose Git blob id, also recorded, equals the repository's) or, for the few files never read here, the Git blob id alone. Nothing is loaded that has not been checked against it: `fetch_checkpoint.py` downloads each file whole under a name nothing loads and renames it only when size and digest match, and `real_golden.py`, `health_check.py` and the Rust tests check every file before they load.

## Real weights (local, not CI)

`fetch_checkpoint.py --truncation prefix` fetches the shards holding checkpoint layers 0-3, the drafter, the embedding, the head and the final mixer (16 of 33 shards, about 33 GB, most of it the n-gram table); `full` is every shard (about 60 GB).

`real_golden.py` runs a 2,600-token passage (the first 1,024 tokens of the checkpoint's `LICENSE`, `<|endoftext|>`, the licence again; so queries past position 2,052 select and the n-gram context resets once) and writes `<dir>/golden/reference-<mode>-<path>-L<layers>.safetensors`: the most likely token at every position, the last 32 positions' logits and every layer's streams there, every router's choices and weights and every indexer's selection at every position, and at full depth the drafter's steps. Modes: `pinned` (CPU), the goldens our forward equals; `released` (GPU), nothing pinned or emulated. Paths: `call`, the passage as one call; `steps`, a 2,048-token call then one token per call. `compare_goldens.py` reports top-1 agreement, per-layer router and indexer flip rates and selection overlap between two goldens.

`tests/qwen4_real.rs` (ignored; `EIDOLA_QWEN4_DIR`, `EIDOLA_QWEN4_LAYERS=4|40`) asserts exact equality with `reference-pinned-call`, as one call and in calls of assorted lengths.

## Health: is this the model

`health_check.py` checks the reference's run of the checkpoint against facts outside this tooling (`qwen4_golden/health.py`), and `tests/qwen4_health.rs` holds our forward to the same:

- next-token accuracy of at least 0.99 over the first 1,024 tokens of the checkpoint's `LICENSE` (vLLM serving the released model measured 0.998);
- the same floor over the 2,600-token passage, overall and from position 2,052 on (the positions predicting and holding the inserted `<|endoftext|>` are not scored);
- a greedy reply to "What is the capital of France? Answer with one word.", rendered by the checkpoint's own encoder with thinking off, containing "Paris".

`--tokens-only` writes the token sequences (`golden/health-tokens.safetensors`); a full run writes `golden/health-<mode>.safetensors` with the reference's most likely tokens and reply. The Rust test asserts equality with the pinned run's and reports the released run's.

## The session

`full_session.sh` runs everything on a Linux machine with Docker, resumably (`$OUT/done/<step>` markers; a failing step exits non-zero, leaves no marker and stops the session; logs in `$OUT/logs/`). `DRY_RUN=1` prints every command. With `DEVICE=cuda` (one NVIDIA GPU with the container toolkit) it adds the released model on the GPU, in a venv of torch 2.14.0 (CUDA wheels), Transformers 5.26.0, `kernels` 0.19.1, NumPy 2.3.4 and tiktoken 0.12.0.

```sh
CKPT=<dir> DEVICE=cuda ./full_session.sh all
```

| Step | What it does |
|---|---|
| `setup` | The image, the locked CPU project; rustup if there is no `cargo` |
| `setup-gpu` | The GPU venv (GPU only) |
| `fetch` | The whole checkpoint, each file checked before it is named |
| `tokens` | The health check's token sequences |
| `pinned-prefix`, `pinned` | The pinned reference at 4 and 40 layers |
| `health` | The pinned reference's health |
| `released`, `released-steps`, `health-released` | GPU: the released model over both paths, and its health |
| `compare` | GPU sessions: the released paths against each other and the pinned reference against each |
| `rust` | `tests/qwen4_real.rs` at 4 and 40 layers, then `tests/qwen4_health.rs` |
| `summary` | `summary.txt` from the logs; fails if any step that ran has no done marker |

Not yet run on the released checkpoint; wall-clock and peak memory are to be recorded here when it is.
