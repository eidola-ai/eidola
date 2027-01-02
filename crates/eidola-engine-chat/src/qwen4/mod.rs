//! The Qwen4 chat format (Qwen4-35B-A3B, text only).
//!
//! The format is defined by code the model repository ships, not by a
//! template: `encoding_qwen4.py` (the prompt encoder and the response parser)
//! and `tokenization_qwen4.py` (the tokenizer), Apache-2.0, at
//! `Qwen/Qwen4-35B-A3B-FP8` revision
//! `4d35041fcd017a5608bd83bb65388757919d029c`. Both are ported here; the Jinja
//! template the repository also ships (`tokenizer-compat/`) is a
//! compatibility rendering whose token ids can differ, and is not used.
//!
//! 1. [`encode`] renders a [`ChatInput`](crate::ChatInput) to a
//!    [`Qwen4Prompt`]: segments of scaffolding and data, as the reference's
//!    `encode` builds them, with [`EncodeOptions`] carrying
//!    `enable_thinking`, `reasoning_effort` ([`ReasoningEffort`]) and
//!    `preserve_thinking`.
//! 2. [`Qwen4Tokenizer::encode_prompt`] tokenizes each segment on its own,
//!    recognising special tokens only in scaffolding, giving the ids of the
//!    reference's `render_tokens`. The tokenizer ([`tokenizer`]) loads the
//!    pinned `tiktoken.model` and `tokenizer_config.json` from the model
//!    directory.
//! 3. [`OutputParser`] reads the generated ids into reasoning, content and
//!    tool calls, splitting at the control tokens' ids ([`output`]).
//!
//! # Prompt layout
//!
//! ```text
//! <|im_start|>system\nReasoning effort is set to {effort}.[\n\n# Tools …</tool_call>]<|im_end|>\n
//! (<|im_start|>{system|user}\n{content}<|im_end|>\n
//!  | <|im_start|>tool\n{content}\n<|im_end|>\n
//!  | <|im_start|>assistant\n<think>{reasoning}</think>{content}(<tool_call>\n{call}</tool_call>)*<|im_end|>\n)*
//! <|im_start|>assistant\n<think>[</think>]
//! ```
//!
//! The effort's system turn always comes first and carries the tools; a
//! client's own system message is a turn of its own after it. A past
//! assistant turn's reasoning and content are stripped of outer whitespace; a
//! last one that is continued is not, and is left open ([`encoding`], A
//! continued message).
//!
//! # When the next turn extends this one
//!
//! A hybrid model's prefix cache can reuse a turn only where the next
//! request's prompt extends it, and only at a point where it holds a
//! snapshot of the recurrent state. Each segment is tokenized on its own, so
//! a turn's ids never merge with the next turn's and the rule holds in ids,
//! not only in text (`tests/qwen4_prefix.rs`):
//!
//! - **The prompt is always a prefix of the next one** when the next request
//!   resends the conversation with the assistant's reply appended, whatever
//!   the reply holds: its turn starts `<|im_start|>assistant\n<think>`, which
//!   is how the generation prompt ends. With the effort `off` the prompt ends
//!   `<think></think>`, which a reply without reasoning renders too; a reply
//!   that carries reasoning keeps the prompt less its last id.
//! - **The prompt and the generated ids are a prefix of the next prompt**
//!   when the reply is given back as the parser gave it out (reasoning
//!   included, calls with the arguments it produced), the output ended with
//!   `<|im_end|>`, and it is in the trained form: its ids are those its text
//!   encodes to (reasoning and content without outer whitespace, the
//!   newline after `<tool_call>` its own token, a call's body as its
//!   arguments render) and no text follows a call. The next prompt goes on
//!   with `\n` (one id) and the new messages.
//! - **So they are of a prompt that continues the answer**, for one cut off
//!   partway that can be ([`OutputParser::resumes_exactly`]), outer whitespace
//!   and all (`tests/qwen4_continuation.rs`). Its prompt goes on with nothing.
//! - `preserve_thinking: false` empties the reasoning of the assistant turns
//!   before the last user message. A new user message therefore cuts the
//!   reuse at the first assistant turn after the previous user message: the
//!   next prompt extends the prompt of that turn's first request (the
//!   `<think>` it ends with stays; with the effort `off`, the
//!   `<think></think>`), not the later ones of its tool loop.
//! - A changed effort (`enable_thinking` or `reasoning_effort`) or changed
//!   tools change the first system turn, so nothing past its first few ids
//!   is shared.
//!
//! The safe snapshot points are therefore **the end of every prompt** (one id
//! earlier with the effort `off`, if a client may send reasoning back) and
//! **the end of the generated ids** (after `<|im_end|>`), the second only
//! useful when the output was in the trained form. Unlike Qwen3.8, no
//! newline follows `<think>` in the generation prompt, so no id of the prompt
//! is re-tokenized by the next request.
//!
//! The model is served text only: images, video and audio are refused.

pub mod encoding;
pub mod output;
pub mod tokenizer;

pub use encoding::{
    EncodeOptions, Qwen4Prompt, ReasoningEffort, Segment, SpannedIds, encode, encode_unfinished,
    normalize_tools, tool_schemas,
};
pub use output::{OutputParser, ParsedResponse, call_start, parse_response_ids};
pub use tokenizer::Qwen4Tokenizer;

pub const IM_START: &str = "<|im_start|>";
/// Ends every turn; the first of the end-of-sequence ids.
pub const IM_END: &str = "<|im_end|>";
pub const THINK_START: &str = "<think>";
pub const THINK_END: &str = "</think>";
pub const TOOL_CALL_START: &str = "<tool_call>";
pub const TOOL_CALL_END: &str = "</tool_call>";
