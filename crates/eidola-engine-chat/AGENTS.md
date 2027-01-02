# eidola-engine-chat

Prompt rendering, tokenization, and streaming output parsing (`reasoning_content` / `content` / `tool_calls`) for MiMo-V2.6 (`src/mimo/`), DeepSeek-V4.1 (`src/deepseek/`), Qwen3.8/3.5 (`src/qwen/`), Qwen4 (`src/qwen4/`, `qwen4_*` tests; shares no module with `qwen`), and Muse Glimmer 1.5 (`src/muse/`). Shared root: `json`, `pysem`, `args`, `prompt`, `tokenizer`, `output`, `format`, `error`, `jinja`, `reasoning`, `tool_call`. AGPL-3.0-only.

## Model artifacts and pinning

- Load templates, tokenizers, and EOS configs from the measured model dir (never compile in/download) and enforce SHA-256 pins (`PINNED_*`, `DEEPSEEK_V4_1_*`, `QWEN3_8_*`, `QWEN3_5_*`, `QWEN4_*`, `MUSE_GLIMMER_1_5_*`).
- Format pins reject other formats' files; new revisions require updating the pin **and** regenerating fixtures.

## Request data is never a control token

- Only template/encoder text may encode to an added token (`<|im_start|>`, `<|im_end|>`, `<think>`, `<tool_call>`, `｜DSML｜`).
- Never call bare `Tokenizer::encode` on a prompt in serving; always use `render_prompt` / `deepseek::encode` / `muse::encode` + `Tokenizer::encode_prompt_with_limit`.
- Jinja templates find data spans via double render (plain, then private-use sentinels around data strings) and refuse if stripping sentinels differs.
- `encode_prompt` suppresses added-token matches overlapping any data span without splitting segments, keeping Python `tokenizers` IDs exact when data spells no added token.
- Mark any new request field rendered by a template (`tests/*_prompt_data.rs` enforces this).

## Template, tokenizer, and format invariants

- Parse JSON with `json::parse` (never `serde_json::Value`) for insertion order, last-wins duplicates, and big ints.
- `src/jinja.rs` matches `transformers` (`tojson` with Python `float.__repr__`, `is iterable`, `{% generation %}` rewrite, `trim`/`startswith`/`endswith`); out-of-domain inputs fail closed.
- Pure-Rust `tokenizers` (`fancy-regex`, no Oniguruma) built with **`without_word_cache`** so BPE merges never retain prompt words in heap memory (`tests/tokenizer_memory.rs`).
- Hole-free `vocab_size()` (MiMo 151,675; DeepSeek 129,280; Qwen3.8 248,077; Qwen3.5 248,070; Muse 202,048) is `sampleable_vocab_size`; IDs past it return `ChatError::UnknownToken`.
- **MiMo:** call `ChatInput::normalize_tool_call_arguments` before render.
- **DeepSeek-V4.1:** code encoder (`src/deepseek/encoding.rs`), attaches `tools` to leading system turn, refuses images (`UnsupportedContent`), encodes the vision grounding markers as text even in assistant history (the reference's `tokenize_prompt` keeps them there), allows `｜DSML｜` self-overlap only, builds 99,092-class Engram map (`compressed_vocab`).
- **Qwen3.8:** thinks unless `enable_thinking: false`; keeps reasoning unless `preserve_thinking: false`.
- **Qwen3.5:** thinks **only** when `enable_thinking: true`; refuses `reasoning_effort`, `preserve_thinking`, `arguments: ""`; drops pre-last-user reasoning; reads inline `</think>`; formats scalars via Python `str()`.
- **Qwen4:** not a `ChatFormat`; ports `encoding_qwen4.py` (not the compat Jinja) to segments, each tokenized alone (`Qwen4Tokenizer::encode_prompt`: specials only in scaffolding), on a `tiktoken`-exact BPE (`tiktoken.model`, no normalizer; 248,320 ids, all defined). Efforts `xhigh`/`high`/`low`/`off` only; refuses media and array/object tool-call ids. Its `OutputParser` splits at control-token **ids** (never re-encodes text).
- **Muse Glimmer 1.5:** code encoder (`src/muse/encoding.rs`) from the request's **items**, not chat messages. Never rewrites a text, where the released template breaks up `<|`, `<image>` and `<video>`; writes no date. Its `tokenizer.json` sets `ignore_merges`: a word that is a token is never merged. Its `OutputParser` splits at control-token **ids**; a call runs only if recipient and tag name one declared tool.

## Output parsing and continuation

- Parsers never panic, scan linearly, bound recursion (JSON 256, Python 200), are split-invariant, and emit strict JSON `arguments`; unclosed/undeclared tool blocks stay in `content`.
- `src/args.rs` inverts the template (`parse(render(args)) == args`) for byte-exact KV history; SGLang's lossy rule (`ArgumentTyping::Sglang`) is test-only.
- **Continuation:** MiMo (template `continue_final_message`) and DeepSeek-V4.1 (`EncodeOptions::continue_final_message`: the continued message verbatim after the generation header, never `</think>` after continued reasoning, never the EOS), gated by `OutputParser::resumes_exactly`, which must also refuse output the format refuses in a message sent back (DeepSeek's image placeholder); Qwen4 (its own `EncodeOptions::continue_final_message`, gated by its `OutputParser::resumes_exactly`); and Qwen3.8/3.5 (`ChatTemplate::render_continued`: the template renders only the messages before it, since it trims and closes an answer). On MiMo and Qwen3.8/3.5 the verdict also refuses text that is not NFC, which a prompt's encoding composes. DeepSeek-V4.1 and Qwen4 also go on from the raw text of a half-written call (`encode_unfinished`, `OutputParser::{unfinished, resume}`): `deepseek::output::call_controls` and `qwen4::call_start` alone say which control tokens that text, which is request data, may place (a security boundary: hold each to arbitrary text); a finished call severs only where it does not render back. Muse goes on from any token, by an unfinished item outside a text, of which `muse::controls` says the same. Every parser's `is_severed` turns true **before** what makes an answer no longer continuable is passed on; the node sends `response.not_continuable` from it (`eidola_common::items::events`). `prompt_rules::check` and the encoder must agree on which messages continue (`tests/prompt_rules.rs` in `eidola-server-engine`).
- **Qwen4 prefix rule:** the turn-extension rule and snapshot points are in `src/qwen4/mod.rs`, held by `tests/qwen4_prefix.rs`.
- **DeepSeek-V4.1 prefix rule:** with the reference's `drop_thinking` (no tools, thinking mode) a new user turn extends the last prompt **but its final id** (`<think>` becomes `</think>`), never into the output; tools or chat mode extend prompt and output. Declared prefixes stop below an anchor's last id, so both are served (`tests/deepseek_prefix.rs`).

## Verification and fixtures

```sh
cargo test -p eidola-engine-chat
```

- Uses committed fixtures in `tests/fixtures/` (override: `EIDOLA_MIMO_MODEL_DIR`, `EIDOLA_DEEPSEEK_MODEL_DIR`). Dev-only generators live in `dev/` (`dev/README.md`, `dev/requirements.txt`):

```sh
python -I dev/mimo_gen_template_fixtures.py --model-dir <MiMo dir>
python -I dev/mimo_gen_sglang_fixtures.py --sglang-src <sglang> --sglang-commit <sha>
python -I dev/gen_tables.py
python -I dev/gen_float_repr_cases.py
```

- DeepSeek/Qwen regenerate via `uv`: `dev/deepseek_gen_fixtures.py`, `dev/qwen_gen_template_fixtures.py` (`--format qwen3.5`), `dev/qwen_gen_vllm_fixtures.py`.
- Qwen4 regenerates `tests/fixtures/qwen4/` with `dev/qwen4_gen_fixtures.py`, run in a disposable container (`dev/README.md`; override: `EIDOLA_QWEN4_MODEL_DIR`).
- Muse regenerates `tests/fixtures/muse/` with `dev/muse_gen_fixtures.py` and, from a vLLM checkout, `dev/muse_gen_vllm_fixtures.py` (`uv`; override: `EIDOLA_MUSE_MODEL_DIR`).
