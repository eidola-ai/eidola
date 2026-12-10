# Model catalog

One hand-written file per model the gateway sells: `models/<family>/<label>.toml` (each component `[a-z0-9][a-z0-9._-]*`; the names are for people). A model is identified by its **weights hash**, which the file holds as `sha256`, never by its file name or its tags. The gateway's build reads every file here, checks it, binds it to the engine pins in `releases/trust/engine-enclaves.json` and compiles the catalog in, so what `/v1/models` publishes is a function of this directory and the measured image. It holds four models: `mimo/mimo-v2.6-flash.toml`, pinned to the deployment under `deploy/engine/mimo-v2.6-flash/`, `qwen/qwen3.8-27b.toml`, pinned to the deployment under `deploy/engine/qwen3.8-27b/`, `qwen/qwen3.5-2b.toml`, pinned to the CPU deployment under `deploy/engine/qwen3.5-2b/`, which declares no engine prefix cache, and `qwen/qwen4-35b-a3b.toml`, pinned to the deployment under `deploy/engine/qwen4-35b-a3b/`.

The hash, its per-file manifest and how to reproduce both from the published files: [`docs/model-identity.md`](../docs/model-identity.md).

## A file

```toml
sha256 = "<the weights hash: 64 lowercase hex digits>"
architecture = "MimoV26Flash"          # an implemented eidola_common::architecture::Architecture
tags = ["mimo-v2.6-flash"]             # [A-Za-z0-9._-]+; each tag names exactly one hash
name = "MiMo-V2.6-Flash"
description = "…"

[source]
repo = "<owner>/<name>"                # on Hugging Face
revision = "<40-hex-digit commit>"

[[files]]                              # one per file the hash covers
path = "config.json"
size = 1234
sha256 = "<64 lowercase hex digits>"

[capabilities]
context_length = 1048576               # its pinned deployments' MAX_MODEL_LEN exactly
tool_calling = true
reasoning = true
input_modalities = ["text"]
output_modalities = ["text"]
max_output_tokens = 32768              # below context_length and at most 65536; required for a token-priced row
output_budget_class = "reasoning"      # or "standard"

[price]                                # USD, as charged; `PRICING_OVERRIDES` can replace it at boot
input_per_m = 1.80
output_per_m = 5.75                    # or per_request = … alone
cached_input_per_m = 0.45              # optional: a prompt token declared cached; at most input_per_m

[lifecycle]
status = "current"                     # or "deprecated" with retire_after = "YYYY-MM-DD", or "retired"
```

The build refuses: a hash listed twice; a tag on two files; a tag outside `[A-Za-z0-9._-]+`; a `files` list that is not exactly the files the engine hashes (every `*.safetensors` shard and `config.json`; `tokenizer.json`, `chat_template.jinja`, `generation_config.json`, `model.safetensors.index.json` and `tiktoken.model` when present, and `tokenizer_config.json` beside a `tiktoken.model`; each architecture requires the ones its engine reads) or whose aggregate is not `sha256`; an architecture that is not implemented; a token-priced row without `max_output_tokens`; a `max_output_tokens` above the node cap of 65,536; a `cached_input_per_m` above `input_per_m` or beside `per_request`; a served (current or deprecated) row without an engine pin for its hash, or a pin without one; a `cached_input_per_m` on weights whose deployments keep no prompt cache; a retired row that is still pinned.

## Lifecycle

- **current**: served; what its tags are for.
- **deprecated**: still served, its retirement announced for `retire_after`. A release retires it; the date is a notice, not a timer.
- **retired**: not served and not pinned. The file stays so a request naming it is refused as retired rather than unknown; its tags may be moved to another file.

Moving a tag is editing two files in one change: removing it from the old row and adding it to the new one. Every quantization served is its own set of standard-format (safetensors) files with its own hash and its own file here, never a transform applied at load time.

## Prompt-length tiers

A per-token price may include up to two `[[price.prompt_tiers]]` tables. For example, a tier has this shape:

```toml
[[price.prompt_tiers]]
prompt_tokens_gte = 262145
input_per_m = 3.60
cached_input_per_m = 0.90
output_per_m = 11.50
```

Qwen4-35B-A3B declares two tiers. A request whose prompt is below 131,072 tokens pays the base price: $0.06 per million input tokens, $0.003 per million cached input tokens and $0.36 per million output tokens. From 131,072 prompt tokens it pays $0.41, $0.0205 and $0.91; from 524,288, $0.63, $0.0315 and $1.63. The other models declare none.

Thresholds are in real prompt tokens, as counted by the engine. They are inclusive, positive, strictly increasing and no greater than `capabilities.context_length`. Rates are finite and non-negative USD per million tokens. Each tier supplies its own input and output rates; it must supply a cached-input rate exactly when the base price does, and that rate cannot exceed the tier's input rate. Tiers are refused beside `per_request`. Unknown fields, missing rates, repeated or unordered thresholds, and more than two tiers are refused at build time. Rates need not increase across tiers.

Settlement uses the engine's reported prompt count, capped at the shared byte contract's bound or the sum of declared cached tokens and the new-token budget. The last threshold reached replaces all rates for the whole request. The hold is fixed up front: compute a full-bound hold at the base rates and at every tier whose threshold is at or below the bound, including the entire maximum output at each candidate's completion rate, then take the maximum. Each term rounds up separately within its candidate; rates from different candidates are never mixed. Client and gateway share this arithmetic. Engine cache-hit counts affect neither holds nor settlement. See [anonymous-credit pricing](../docs/anonymous-credits.md#prompt-length-tiers) for early endings and missing usage.

`/v1/models` publishes the tables as `pricing.prompt_tiers`, with `prompt_tokens_gte` and scaled integer `per_prompt_token`, `per_cached_prompt_token` and `per_completion_token` prices. An empty table list is omitted. `PRICING_OVERRIDES` replaces base rates only; the catalog's tier rates remain intact. An override cannot add cached pricing to a tiered model whose tiers have none.
