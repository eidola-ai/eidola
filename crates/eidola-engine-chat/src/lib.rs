//! Chat layer of the inference engine: tokenizer, prompt rendering, and
//! streaming reasoning / tool-call output parsing, for each model architecture
//! the engine serves: MiMo-V2.6 (Flash and Pro), DeepSeek-V4.1, Qwen3.8 and
//! Qwen3.5 ([`ChatFormat`]), Qwen4 ([`qwen4`]) and Muse Glimmer 1.5 ([`muse`]).
//!
//! A MiMo request flows through it in this order:
//!
//! 1. [`ChatInput::from_json`] parses the request's `messages` and `tools`
//!    (order-preserving, Python value semantics), and
//!    [`ChatInput::normalize_tool_call_arguments`] decodes history tool-call
//!    arguments sent as JSON strings.
//! 2. [`mimo::ChatTemplate::render_prompt`] produces the prompt, its text
//!    byte-identical to Python `transformers.apply_chat_template` with the
//!    model's own template, and says which parts of it are request data.
//! 3. [`Tokenizer::encode_prompt`] turns it into token ids. Only the
//!    template's own text becomes an added token (`<|im_end|>`, `<think>`, …);
//!    request data that spells one is encoded as text.
//! 4. As the engine samples ids (stopping at [`Tokenizer::is_eos`] or a
//!    length limit), [`OutputParser`] turns them into OpenAI deltas —
//!    `reasoning_content`, `content`, `tool_calls` — and maps the
//!    [`FinishReason`].
//!
//! The model files (`chat_template.jinja`, `tokenizer.json`,
//! `generation_config.json`) are read from the model directory; the template
//! and tokenizer must match pinned SHA-256 hashes.
//!
//! A DeepSeek-V4.1 request takes the same steps through [`deepseek`]:
//! [`deepseek::encode`] in place of the template (the format is compiled
//! in, and takes tool-call arguments as the request sent them), a
//! [`Tokenizer`] loaded with [`Tokenizer::for_format`], and an
//! [`OutputParser`] configured with [`OutputConfig::deepseek_v4_1`].
//!
//! A Qwen3.8 or Qwen3.5 request takes MiMo's steps through [`qwen`]: the
//! model's own template ([`qwen::ChatTemplate`], which decodes string
//! tool-call arguments itself), a [`Tokenizer`] loaded with
//! [`Tokenizer::for_format`], and an [`OutputParser`] configured with
//! [`OutputConfig::qwen3_8`] or [`OutputConfig::qwen3_5`].
//!
//! A Qwen4 request goes through [`qwen4`] alone, which is not a
//! [`ChatFormat`]: [`qwen4::encode`] (the reference encoder, compiled in) to
//! segments, [`qwen4::Qwen4Tokenizer`] (loaded from `tiktoken.model`, not
//! `tokenizer.json`) to ids, and [`qwen4::OutputParser`], which reads the
//! generated ids themselves.
//!
//! A Muse Glimmer 1.5 prompt is [`muse::encode`]'s, from the request's items instead of
//! a [`ChatInput`], and a [`Tokenizer`] loaded with [`Tokenizer::for_format`] encodes it
//! ([`Tokenizer::encode_runs_as_sampled`]). Its output is read as ids by
//! [`muse::OutputParser`].

pub mod args;
#[cfg(test)]
mod cpu_time;
pub mod deepseek;
pub mod error;
pub mod format;
mod jinja;
/// The request's JSON, read and written with Python's `json` semantics: the node's
/// one parser, shared with the prompt rules a client checks a request by
/// (`eidola_common::prompt_rules`).
pub use eidola_common::py_json as json;
pub mod mimo;
pub mod muse;
pub mod output;
pub mod prompt;
pub mod pysem;
pub mod qwen;
pub mod qwen4;
pub mod reasoning;
pub mod replay;
pub mod tokenizer;
pub mod tool_call;

pub use args::{ArgumentTyping, ToolSchemas};
pub use error::ChatError;
pub use format::ChatFormat;
pub use output::{ChatDelta, FinishReason, OutputConfig, OutputParser, StopCause};
pub use prompt::{ChatInput, Prompt};
pub use tokenizer::{Detokenizer, Tokenizer};
pub use tool_call::{CallIdSource, PrefixedCallIds, ToolCall, UnparsedText};
