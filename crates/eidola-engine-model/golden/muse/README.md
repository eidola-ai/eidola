# Muse golden generation (dev-only)

Python tooling that produces the reference outputs the Muse Glimmer 1.5 forward and drafter (`src/muse/`) are checked against, and the inputs of the released checkpoint's health check: `meta-models/Muse-Glimmer-1.5-30B-NVFP4` and its drafter `meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant`, text only, at the revisions `upstream-sha256.json` records. It is never a build input: `cargo test` reads only the committed fixtures and needs neither Python nor the network.

## What the goldens are

- **The model** is the released modelling code, `transformers/models/muse_glimmer/modeling_muse_glimmer.py` of Transformers v5.27.1, installed from PyPI at that version and run unmodified on a CPU (`muse_golden/reference.py`).
- **NVFP4** is vLLM's arithmetic (`muse_golden/nvfp4.py`): Transformers does not read the format, so each quantised projection, the embedding and the head are modules over the stored tensors.
- **The drafter** is a rebuild of vLLM's DFlash-2 model (`muse_golden/drafter.py`): Transformers has only the older DFlash.
- **What they leave open** (summation order, transcendentals, the hardware's approximate reciprocals, top-k ties) is fixed by `muse_golden/pinned_ops.py` and `nvfp4.py`, whose docstrings list each operation and its rule. One of these departs from the model code: Transformers' eager attention rounds the softmax weights to BF16, and the pin keeps them in f32, as its other attention paths and vLLM do.

With these in place the reference is a function of the tokens alone: its one-token calls equal its one call bit for bit (checked by `make_synthetic.py`), and the Rust forward reproduces it bit for bit. Our ports are on both sides of that comparison, so it cannot show a misreading of vLLM's arithmetic. Measurements against vLLM and Transformers on a GPU do, and are in the architecture page (`crates/eidola-engine/architectures/muse-glimmer-1.5-30b.md`).

`pinned_ops.check_environment()` refuses to run when the Hub `kernels` package is importable; Transformers depends on it, so `pyproject.toml` overrides it away. `pinned_ops.self_test()`, run by `install()`, refuses to run unless the pinned operations equal exact references on the machine at hand.

## Setup

This directory is its own [uv](https://docs.astral.sh/uv/) project: versions pinned in `pyproject.toml` and locked in `uv.lock`. Nothing here loads code from a checkpoint.

```sh
cd crates/eidola-engine-model/golden/muse
uv sync --frozen && uv run --frozen python make_synthetic.py
```

## Synthetic fixtures (committed)

`make_synthetic.py` rewrites `tests/fixtures/muse_tiny/` (NVFP4), `tests/fixtures/muse_tiny_bf16/` and `tests/fixtures/muse_tiny_d128/` (NVFP4, at the sizes the GPU kernels fix): each a model of six layers and a drafter of two, seeded random weights in the released storage formats. `muse_golden/synthetic.py` gives the dimensions and what is planted (tied head rows, logits at the soft cap, zero and saturated activation blocks, an image placeholder, a sequence four windows long).

`golden.safetensors` holds `tokens` (64), `logits`, `normed`, every layer's `stream.{i}` and `cache.{i}.*` (a sliding layer's holds the last 15 positions), and a drafted block after the whole sequence (`draft.*`), after its first five tokens (`short.*`), and from the image placeholder after the tokens before it (`placeholder.*`): the context, the candidates and their logits, the selector's scores, and the drafts.

Output is deterministic down to the file bytes. After regenerating, run `cargo test -p eidola-engine-model --test muse_tiny`.

## Real weights (local, not CI)

`fetch_checkpoint.py` fetches a repository at its recorded revision. Every file is checked against `upstream-sha256.json` before anything reads it, by the scripts and by the Rust tests.

```sh
uv run --frozen python fetch_checkpoint.py --dir <checkpoint>
uv run --frozen python fetch_checkpoint.py --dir <drafter> --repository drafter
uv run --frozen python health_check.py --dir <checkpoint> --out <golden>
uv run --frozen python real_golden.py --dir <checkpoint> --drafter <drafter> --out <golden> --layers 4
uv run --frozen python real_golden.py --dir <checkpoint> --drafter <drafter> --out <golden>

export EIDOLA_MUSE_DIR=<checkpoint> EIDOLA_MUSE_DRAFTER_DIR=<drafter> EIDOLA_MUSE_GOLDEN=<golden>
cargo test --release -p eidola-engine-model --test muse_health -- --ignored --nocapture --test-threads 1
EIDOLA_MUSE_LAYERS=52 cargo test --release -p eidola-engine-model --test muse_real -- --ignored --nocapture --test-threads 1
```

- **`health_check.py`** writes the token sequences (`muse_golden/health.py`): a 2,600-token passage (the first 1,023 tokens of the checkpoint's `LICENSE` after `<|begin_of_text|>`, `<|end_of_text|>`, then the licence from its start: a copy up to position 2,047, then text the passage has not shown, past the 2,048-token window) and a one-word question rendered by the checkpoint's own template. With `--reply` it also runs the pinned reference's greedy answer.
- **`real_golden.py`** runs the passage through the pinned reference and writes the most likely token at every position, the last 32 positions' logits and every layer's stream there, and at full depth one drafted block of 15 and the context it reads.
- **`tests/muse_health.rs`** holds our forward to facts outside this tooling: next-token accuracy of at least 0.99 over the passage's copied text; a visible reply beginning "Paris"; and a drafter whose drafts are kept. Over recalled text it asks for 0.94, a bound set under this forward's own 0.957 and 0.966. vLLM, serving the same checkpoint on a B200, scores 0.961 over the passage's first 1,024 tokens, the first of those two stretches; nothing else has measured the second, past the window.
- **`tests/muse_real.rs`** asserts exact equality with `real_golden.py`'s output, as one call and in calls of assorted lengths.

Measured on a 16-core Mac shared with other work: `real_golden.py` takes about 50 minutes at full depth with a 25 GB peak, and each full-depth pass of our forward 25 to 45 minutes with 20 GB resident, most of it the mapped checkpoint.
