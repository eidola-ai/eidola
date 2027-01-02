//! The DeepSeek-V4.1 chat format (text only).
//!
//! The format is defined by the model repository's reference encoder,
//! `encoding/encoding.py` in `deepseek-ai/DeepSeek-V4.1-Flash-1214` (MIT), not
//! by a template file, so it is compiled in:
//!
//! 1. [`encode`] renders a [`ChatInput`](crate::ChatInput) to a
//!    [`Prompt`](crate::Prompt) whose text is byte-identical to the
//!    reference's `encode_messages`, with [`EncodeOptions`] carrying the
//!    thinking mode and the reasoning effort.
//! 2. [`Tokenizer::encode_prompt`](crate::Tokenizer::encode_prompt) encodes
//!    it; request data spells no added token. The ids are the reference's
//!    `tokenize_prompt` ids, which keep the encoder's control tokens and
//!    encode request text literally, with one deliberate exception below.
//! 3. [`OutputConfig::deepseek_v4_1`](crate::OutputConfig::deepseek_v4_1)
//!    makes an [`OutputParser`](crate::OutputParser) split the generated text
//!    into reasoning, content and DSML tool calls ([`output`]).
//!
//! [`engram::compressed_vocab`] derives the Engram compressed-vocabulary map
//! the model's Engram layers hash over from the tokenizer.
//!
//! Images are not served: a request carrying an image part is refused with
//! [`ChatError::UnsupportedContent`](crate::ChatError::UnsupportedContent).
//!
//! The vision grounding markers ([`GROUNDING_MARKERS`]) are text too. The
//! reference keeps them as control tokens where assistant history (content,
//! reasoning, tool-call argument names and values) spells them, since a
//! vision-grounded answer generates them. Served text only, the model never
//! generates them: their ids lie past the image placeholder's, where the
//! sampleable vocabulary ends. So a client can only have typed them, and like
//! any request data they encode as the text they spell rather than as a
//! control token. That is the one place served ids differ from
//! `tokenize_prompt`'s, and `tests/deepseek_encoding.rs` holds them to it.

pub mod encoding;
pub mod engram;
pub mod output;

pub use encoding::{EncodeOptions, ReasoningEffort, encode, encode_unfinished, tool_schemas};
pub use engram::{CompressedVocab, compressed_vocab};

/// Starts every prompt.
pub const BOS_TOKEN: &str = "<｜begin▁of▁sentence｜>";
/// Ends an assistant turn; the model's end-of-sequence token.
pub const EOS_TOKEN: &str = "<｜end▁of▁sentence｜>";
pub const SYSTEM_TOKEN: &str = "<｜System｜>";
pub const USER_TOKEN: &str = "<｜User｜>";
pub const ASSISTANT_TOKEN: &str = "<｜Assistant｜>";
pub const LATEST_REMINDER_TOKEN: &str = "<｜latest_reminder｜>";
pub const THINK_START: &str = "<think>";
pub const THINK_END: &str = "</think>";
/// The placeholder the reference writes for an image, which no text may spell.
pub const IMAGE_PLACEHOLDER: &str = "<｜deepseek_image｜>";
/// The vision grounding markers (`_GROUNDING_TOKENS` in the reference), which
/// this text-only format encodes as text wherever a request spells them.
pub const GROUNDING_MARKERS: [&str; 8] = [
    "<｜/polygon｜>",
    "<｜polygon｜>",
    "<｜/point｜>",
    "<｜point｜>",
    "<｜/box｜>",
    "<｜box｜>",
    "<｜/ref｜>",
    "<｜ref｜>",
];

pub(crate) const CALLS_OPEN: &str = "<｜DSML｜ calls>";
pub(crate) const CALLS_CLOSE: &str = "</｜DSML｜ calls>";
pub(crate) const INVOKE_OPEN: &str = "<｜DSML｜ invoke";
pub(crate) const INVOKE_CLOSE: &str = "</｜DSML｜ invoke>";
pub(crate) const PARAMETER_OPEN: &str = "<｜DSML｜ parameter";
pub(crate) const PARAMETER_CLOSE: &str = "</｜DSML｜ parameter>";
/// What the reference writes between the answer and its tool calls.
pub(crate) const CALLS_SEPARATOR: &str = "\n\n";
