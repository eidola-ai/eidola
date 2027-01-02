# Fixture generators

Dev-only Python that produces the committed fixtures under `tests/fixtures/`. Nothing here is a build input and `cargo test` never runs it. The MiMo generators and their pinned versions (`requirements.txt`) are described in the crate's `AGENTS.md`.

## DeepSeek-V4.1

`deepseek_gen_fixtures.py` runs the reference prompt encoder and output parser that the model repository ships (`encoding/encoding.py` in [`deepseek-ai/DeepSeek-V4.1-Flash-1214`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214), MIT) and the reference `tokenizers` build, and writes `tests/fixtures/deepseek/`. The reference is read from a checkout you supply; it is not vendored.

1. Fetch the model repository's non-weight files at the revision to pin: `encoding/`, `inference/engram.py`, `tokenizer.json` and `config.json`.
2. From the crate directory, run the generator with [`uv`](https://docs.astral.sh/uv/), which installs the Python and packages pinned in the script's header and in `deepseek_gen_fixtures.py.lock`:

   ```sh
   uv run --script dev/deepseek_gen_fixtures.py \
       --model-dir <checkout> --revision <commit sha of the checkout>
   ```

3. Review the fixture diff like code, and run `cargo test -p eidola-engine-chat`.

Besides plain `tokenizers` ids, `token_ids.json` records the ids the reference's `tokenize_prompt` gives each intact prompt (`prompt_ids`), which serving's `Tokenizer::encode_prompt` must equal. The one deliberate difference is the vision grounding markers the reference keeps as control tokens in assistant history: this crate serves text only and encodes them as text, so those prompts also carry `tokenize_prompt`'s ids with the markers read as text (`text_only_prompt_ids`). See `src/deepseek/mod.rs`.

It also runs `build_compressed_token_map` from `inference/engram.py` (that function alone, compiled out of the file, since the rest of it needs torch) for the Engram map: `token_map.json` (class count and metadata, with `engram.py`'s SHA-256) and `token_map.bin.gz` (one little-endian u32 per id: 0 opens the next class, n > 0 is class n − 1).

The revision is recorded in each fixture file's `meta`, with the SHA-256 of `encoding.py` and `tokenizer.json`. Regenerating at the recorded revision reproduces the committed files byte for byte. A new revision whose `tokenizer.json` differs also needs its hash pinned in `src/tokenizer.rs`.

After changing the script's dependencies, refresh the lock with `uv lock --script dev/deepseek_gen_fixtures.py`.

The generator executes the reference code it is pointed at: run it only on a checkout you trust.

## Qwen3.8

Two generators, run with `uv` like the DeepSeek one, each with its dependencies pinned in its header and its lock file. Both read a directory holding the non-weight files of [`Qwen/Qwen3.8-27B-FP8`](https://huggingface.co/Qwen/Qwen3.8-27B-FP8) (Apache-2.0) at the revision to pin: `chat_template.jinja`, `tokenizer.json`, `tokenizer_config.json`, `generation_config.json` and `config.json`.

- `qwen_gen_template_fixtures.py` renders every case with `transformers.apply_chat_template` and encodes with the reference `tokenizers`, and writes `tests/fixtures/qwen/template_cases.json`, `template_token_ids.json` and copies of the template, generation config and tokenizer (gzip with a zero timestamp). The revision and the template's and tokenizer's SHA-256 are recorded in `meta`; a new revision whose files differ also needs their hashes pinned (`src/qwen/template.rs`, `src/tokenizer.rs`).

  ```sh
  uv run --script dev/qwen_gen_template_fixtures.py \
      --model-dir <dir> --revision <commit sha>
  ```

- `qwen_gen_vllm_fixtures.py` records what vLLM's Qwen3 output parser (`vllm/parser/qwen3.py` on its parser engine, which serves both `--reasoning-parser qwen3` and `--tool-call-parser qwen3_coder`) reads from outputs the template renders and from truncated and malformed ones, and writes `tests/fixtures/qwen/vllm_parser_cases.json`. It runs those files from a vLLM checkout you supply, with the few serving-layer modules they import replaced by stand-ins, and records the commit and each file's SHA-256.

  ```sh
  uv run --script dev/qwen_gen_vllm_fixtures.py \
      --vllm-src <vllm checkout> --vllm-commit <commit sha> --model-dir <dir>
  ```

Both execute code they are pointed at (the template, vLLM's parser): run them only on files you trust. Refresh a lock with `uv lock --script <script>` after changing its dependencies.

## Qwen3.5

`qwen_gen_template_fixtures.py --format qwen3.5` generates the Qwen3.5 corpus, `tests/fixtures/qwen35/`, from a directory holding the non-weight files of [`Qwen/Qwen3.5-2B`](https://huggingface.co/Qwen/Qwen3.5-2B) (Apache-2.0) at the revision to pin: `chat_template.jinja`, `tokenizer.json`, `tokenizer_config.json` and `config.json`. Qwen3.5-0.8B ships the same template and tokenizer. The case families are Qwen3.8's, a case setting `preserve_thinking` or `reasoning_effort` recorded as refused, plus the template's reading of reasoning out of content (`inline_reasoning`); it copies `config.json` (the end-of-sequence id's file) where Qwen3.8's copies `generation_config.json`. Regenerating Qwen3.8's corpus with the default `--format qwen3.8` reproduces its committed files byte for byte.

```sh
uv run --script dev/qwen_gen_template_fixtures.py --format qwen3.5 \
    --model-dir <dir> --revision <commit sha>
```

## Qwen4

`qwen4_gen_fixtures.py` runs the reference prompt encoder and response parser (`encoding_qwen4.py`) and tokenizer (`tokenization_qwen4.py`, on `tiktoken`) that [`Qwen/Qwen4-35B-A3B-FP8`](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8) (Apache-2.0) ships, and writes `tests/fixtures/qwen4/`: `encoding_cases.json` (conversations with the reference's prompt text and ids, or that it raised), `token_cases.json` (strings with their ids as text and as scaffolding), `output_cases.json` (response ids with what `parse_assistant_response_ids` reads, or that it raised), and copies of `tiktoken.model` (gzip with a zero timestamp), `tokenizer_config.json` and `generation_config.json`. The reference is imported from a directory you supply holding those five files at the revision to pin; it is not vendored.

The reference executes `tiktoken` and `transformers`; run it in a disposable container, never on the host. From the crate directory, with the packages pinned in the script's header:

```sh
docker run --rm -v <model files>:/model:ro -v "$PWD":/crate -w /crate \
    python:3.12-slim@sha256:5b5fe805d367f8f5a359ded6ab2652b7f9a206453ee6ee789c0045ba6ec15016 \
    sh -c 'pip install -q tiktoken==0.14.0 transformers==5.26.0 tokenizers==0.23.3 &&
           python -I dev/qwen4_gen_fixtures.py --model-dir /model --revision <commit sha>'
```

The revision, the reference files' SHA-256 and the package versions are recorded in each fixture file's `meta`. Regenerating at the recorded revision reproduces the committed files byte for byte. A new revision whose `tiktoken.model` or `tokenizer_config.json` differs also needs its hash pinned in `src/qwen4/tokenizer.rs`.

## Muse Glimmer 1.5

`muse_gen_fixtures.py` renders conversations with `transformers.apply_chat_template` and the template that [`meta-models/Muse-Glimmer-1.5-30B`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B) (Apache-2.0) ships, encodes them with the reference `tokenizers`, and writes `tests/fixtures/muse/`: `encoding_cases.json` (conversations as the items a node is sent, with the prompt and its ids) and copies of `generation_config.json` and `tokenizer.json` (gzip with a zero timestamp). It reads a directory holding those two files and `chat_template.jinja` at the revision to pin; every release of the 30B ships the same ones.

```sh
uv run --script dev/muse_gen_fixtures.py --model-dir <dir> --revision <commit sha>
```

The released template rewrites some of the text it is given (`<|`, `<image>`, `<video>`, and "reasoning effort" in the first system message), and the encoder does not (`src/muse/encoding.rs`). So each case's `prompt` is from the same template with those replacements taken out, and where that is another text the released template's is beside it as `template`. All other cases were checked to have the ids `apply_chat_template(tokenize=True)` gives.

The revision, the template's and tokenizer's SHA-256 and the package versions are in `meta`; regenerating at the recorded revision reproduces the committed files byte for byte. A new revision whose `tokenizer.json` differs also needs its hash pinned in `src/tokenizer.rs`. It executes the template it is pointed at: run it only on files you trust. Refresh the lock with `uv lock --script dev/muse_gen_fixtures.py`.

`muse_gen_vllm_fixtures.py` runs the parsers vLLM serves the model with (`muse_glimmer`) over whole outputs, in the trained form and out of it, and writes what they read to `tests/fixtures/muse/vllm_parser_cases.json`; `tests/muse_vllm_differential.rs` lists where this crate's reading differs and why. It executes the vLLM files it is pointed at, whose hashes and commit are in `meta`.

```sh
uv run --script dev/muse_gen_vllm_fixtures.py --vllm-src <checkout> --vllm-commit <commit sha>
```
