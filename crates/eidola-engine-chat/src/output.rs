//! The streaming output pipeline: token ids → text → reasoning / content /
//! tool calls → OpenAI deltas, and the finish-reason mapping.
//!
//! ```text
//! ids ─ Detokenizer ─ text ─ ReasoningParser ─┬─ reasoning_content
//!                                             └─ content ─ ToolCallParser ─┬─ content
//!                                                                          └─ tool_calls
//! ```
//!
//! # Finish reasons
//!
//! The engine reports why generation stopped ([`StopCause`]); the OpenAI
//! `finish_reason` follows from it and from whether any tool call was
//! emitted ([`finish_reason`]):
//!
//! | Stop cause | No tool call | ≥ 1 tool call |
//! |---|---|---|
//! | end-of-sequence token (`generation_config.json` `eos_token_id`) | `stop` | `tool_calls` |
//! | a request `stop` sequence matched | `stop` | `tool_calls` |
//! | `max_tokens` or the context window reached | `length` | `length` |
//!
//! A response cut off by `length` keeps the calls already completed; a call
//! whose closing tag never arrived is given out as content (see
//! [`crate::tool_call::xml`] and [`crate::deepseek::output`]).

use std::ops::Range;

use eidola_common::engine_protocol::ContinueField;
use unicode_normalization_alignments::{
    IsNormalized, UnicodeNormalization, char::canonical_combining_class, is_nfc_quick,
};

use crate::args::ToolSchemas;
use crate::deepseek::IMAGE_PLACEHOLDER;
use crate::deepseek::output::{DsmlParser, ReasoningSplitter};
use crate::error::ChatError;
use crate::reasoning::{ReasoningDelta, ReasoningExtent, ReasoningParser};
use crate::tokenizer::{Detokenizer, Tokenizer};
use crate::tool_call::xml::{Markup, ToolCallParser};
use crate::tool_call::{CallIdSource, ToolCall, ToolCallDelta, partial_suffix};

/// Why the engine stopped generating.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StopCause {
    /// An end-of-sequence token was sampled.
    EndOfSequence,
    /// A request `stop` sequence matched.
    StopSequence,
    /// `max_tokens` (or the context window) was exhausted.
    MaxTokens,
}

/// OpenAI's `finish_reason`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FinishReason {
    Stop,
    Length,
    ToolCalls,
}

impl FinishReason {
    pub fn as_str(self) -> &'static str {
        match self {
            FinishReason::Stop => "stop",
            FinishReason::Length => "length",
            FinishReason::ToolCalls => "tool_calls",
        }
    }
}

/// The finish-reason mapping (module docs).
pub fn finish_reason(cause: StopCause, tool_calls_emitted: bool) -> FinishReason {
    match cause {
        StopCause::MaxTokens => FinishReason::Length,
        StopCause::EndOfSequence | StopCause::StopSequence if tool_calls_emitted => {
            FinishReason::ToolCalls
        }
        StopCause::EndOfSequence | StopCause::StopSequence => FinishReason::Stop,
    }
}

/// How to interpret one response's output.
#[derive(Clone, Debug)]
pub struct OutputConfig {
    /// Whether thinking is on.
    thinking: bool,
    /// The request's tools; `None` (or no tools, or `tool_choice: "none"`)
    /// disables tool-call parsing and leaves the markup in the content.
    tools: Option<ToolSchemas>,
    format: Format,
}

/// The format the output is written in, and for the formats that continue a
/// message, the final message's field the prompt ended inside
/// ([`crate::mimo::RenderOptions::continue_final_message`],
/// [`crate::deepseek::EncodeOptions::continue_final_message`],
/// [`crate::qwen::ChatTemplate::render_continued`]): the output starts
/// there, inside the reasoning or in the answer. `None` for a new assistant turn.
#[derive(Clone, Debug)]
enum Format {
    Mimo { continuing: Option<ContinueField> },
    DeepSeek { continuing: Option<Continued> },
    Qwen { continuing: Option<QwenContinued> },
}

/// The field a Qwen3.8 or Qwen3.5 output continues.
#[derive(Clone, Debug)]
struct QwenContinued {
    field: ContinueField,
    /// The end of the field's text already in the prompt, as far back as what
    /// follows could still compose with ([`composable_tail`]); `None` if that text
    /// is not in NFC.
    tail: Option<String>,
}

/// The field a DeepSeek-V4.1 output continues.
#[derive(Clone, Copy, Debug)]
struct Continued {
    field: ContinueField,
    /// Length of the longest prefix of the image placeholder at the end of the
    /// field's text already in the prompt (`IMAGE_PLACEHOLDER.len()` if that text
    /// already spells it).
    image_prefix: usize,
}

impl OutputConfig {
    fn of(format: Format, thinking: bool, tools: Option<ToolSchemas>) -> OutputConfig {
        OutputConfig {
            thinking,
            tools: tools.filter(|t| !t.is_empty()),
            format,
        }
    }

    /// The configuration for a MiMo-V2.6 response to a prompt rendered with
    /// [`crate::mimo::RenderOptions::enable_thinking`] as `enable_thinking`.
    pub fn new(enable_thinking: Option<bool>, tools: Option<ToolSchemas>) -> OutputConfig {
        let format = Format::Mimo { continuing: None };
        OutputConfig::of(format, enable_thinking != Some(false), tools)
    }

    /// The configuration for a DeepSeek-V4.1 response to a prompt encoded
    /// with [`crate::deepseek::EncodeOptions::thinking`] as `thinking`;
    /// `tools` are the request's, from [`crate::deepseek::tool_schemas`].
    pub fn deepseek_v4_1(thinking: bool, tools: Option<ToolSchemas>) -> OutputConfig {
        OutputConfig::of(Format::DeepSeek { continuing: None }, thinking, tools)
    }

    /// The configuration for a Qwen3.8 response to a prompt rendered with
    /// [`crate::qwen::RenderOptions::enable_thinking`] as `enable_thinking`;
    /// `tools` are the request's, from [`ToolSchemas::from_tools`].
    pub fn qwen3_8(enable_thinking: Option<bool>, tools: Option<ToolSchemas>) -> OutputConfig {
        let format = Format::Qwen { continuing: None };
        OutputConfig::of(format, enable_thinking != Some(false), tools)
    }

    /// The configuration for a Qwen3.5 response to a prompt rendered with
    /// [`crate::qwen::RenderOptions::enable_thinking`] as `enable_thinking`:
    /// Qwen3.8's markup and parsers, the output in the reasoning only when the
    /// prompt opened it (`Some(true)`; Qwen3.5 does not think by default).
    pub fn qwen3_5(enable_thinking: Option<bool>, tools: Option<ToolSchemas>) -> OutputConfig {
        let format = Format::Qwen { continuing: None };
        OutputConfig::of(format, enable_thinking == Some(true), tools)
    }

    /// The same configuration for the output of a prompt rendered with
    /// `continue_final_message` set to `field`.
    ///
    /// # Panics
    ///
    /// As [`Self::continuing_after`].
    pub fn continuing_in(self, field: Option<&'static str>) -> OutputConfig {
        match field {
            Some(field) => self.continuing_after(field, ""),
            None => self,
        }
    }

    /// The same configuration for the output of a prompt rendered with
    /// `continue_final_message` set to `field`, with `existing` as the text of
    /// that field already in the prompt. For DeepSeek-V4.1, output that
    /// completes the image placeholder across the boundary from `existing` is
    /// not offered as continuable; for Qwen3.8 and Qwen3.5, nor is output that
    /// composes with the end of `existing` under NFC.
    ///
    /// # Panics
    ///
    /// For a `field` that is not a [`ContinueField`]'s name.
    pub fn continuing_after(mut self, field: &'static str, existing: &str) -> OutputConfig {
        let field = [ContinueField::Content, ContinueField::ReasoningContent]
            .into_iter()
            .find(|f| f.field() == field)
            .unwrap_or_else(|| panic!("a message has no {field:?} to continue"));
        match &mut self.format {
            Format::Mimo { continuing } => *continuing = Some(field),
            Format::DeepSeek { continuing } => {
                let image_prefix = if existing.contains(IMAGE_PLACEHOLDER) {
                    IMAGE_PLACEHOLDER.len()
                } else {
                    partial_suffix(existing, IMAGE_PLACEHOLDER)
                };
                *continuing = Some(Continued {
                    field,
                    image_prefix,
                });
            }
            Format::Qwen { continuing } => {
                *continuing = Some(QwenContinued {
                    field,
                    tail: is_nfc(existing.chars()).then(|| composable_tail(existing).to_string()),
                });
            }
        }
        self
    }
}

/// One streaming step's worth of output.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ChatDelta {
    pub reasoning_content: String,
    pub content: String,
    pub tool_calls: Vec<ToolCall>,
}

impl ChatDelta {
    pub fn is_empty(&self) -> bool {
        self.reasoning_content.is_empty() && self.content.is_empty() && self.tool_calls.is_empty()
    }

    fn append(&mut self, other: ChatDelta) {
        self.reasoning_content.push_str(&other.reasoning_content);
        self.content.push_str(&other.content);
        self.tool_calls.extend(other.tool_calls);
    }

    /// The `choices[].delta` object of a streaming chunk (empty fields
    /// omitted).
    pub fn to_openai_delta(&self) -> serde_json::Value {
        let mut delta = serde_json::Map::new();
        if !self.reasoning_content.is_empty() {
            delta.insert(
                "reasoning_content".into(),
                self.reasoning_content.clone().into(),
            );
        }
        if !self.content.is_empty() {
            delta.insert("content".into(), self.content.clone().into());
        }
        if !self.tool_calls.is_empty() {
            delta.insert(
                "tool_calls".into(),
                self.tool_calls.iter().map(ToolCall::to_openai).collect(),
            );
        }
        delta.into()
    }
}

/// A format's reasoning splitter.
enum Reasoning {
    Think(ReasoningParser),
    DeepSeek(ReasoningSplitter),
}

impl Reasoning {
    fn push(&mut self, text: &str) -> ReasoningDelta {
        match self {
            Reasoning::Think(parser) => parser.push(text),
            Reasoning::DeepSeek(splitter) => splitter.push(text),
        }
    }

    fn finish(&mut self) -> ReasoningDelta {
        match self {
            Reasoning::Think(parser) => parser.finish(),
            Reasoning::DeepSeek(splitter) => splitter.finish(),
        }
    }

    fn extent(&self) -> ReasoningExtent {
        match self {
            Reasoning::Think(parser) => parser.extent(),
            Reasoning::DeepSeek(splitter) => splitter.extent(),
        }
    }

    fn in_reasoning(&self) -> bool {
        match self {
            Reasoning::Think(parser) => parser.in_reasoning(),
            Reasoning::DeepSeek(splitter) => splitter.in_reasoning(),
        }
    }

    fn in_content(&self) -> bool {
        match self {
            Reasoning::Think(parser) => parser.in_content(),
            Reasoning::DeepSeek(splitter) => splitter.in_content(),
        }
    }
}

/// A format's tool-call parser.
enum Tools {
    Xml(ToolCallParser),
    DeepSeek(DsmlParser),
}

impl Tools {
    fn push(&mut self, text: &str) -> ToolCallDelta {
        match self {
            Tools::Xml(parser) => parser.push(text),
            Tools::DeepSeek(parser) => parser.push(text),
        }
    }

    fn before_any_block(&self) -> bool {
        match self {
            Tools::Xml(parser) => parser.before_any_block(),
            Tools::DeepSeek(parser) => parser.before_any_block(),
        }
    }

    fn finish(&mut self) -> ToolCallDelta {
        match self {
            Tools::Xml(parser) => parser.finish(),
            Tools::DeepSeek(parser) => parser.finish(),
        }
    }
}

/// What a response has to be to be continued from what it gave out
/// ([`OutputParser::resumes_exactly`]): the text fed in, against what the format
/// renders back from the reasoning and content given out.
struct Continuation {
    raw: String,
    reasoning: String,
    content: String,
    /// The tag a continued prompt writes before the reasoning given out (`""`
    /// where this response's own prompt had written it); `None` when the output
    /// started in the answer.
    open: Option<&'static str>,
    /// For DeepSeek-V4.1, whose encoder refuses its image placeholder in a message
    /// sent back: how much of one the continued field's text in the prompt ends with
    /// ([`Continued::image_prefix`]; 0 for a new turn).
    image_prefix: Option<usize>,
    /// For Qwen3.8 and Qwen3.5, whose tokenizers put a prompt's text in NFC: the
    /// end of the continued field's text in the prompt ([`QwenContinued::tail`];
    /// empty for a new turn).
    nfc_after: Option<String>,
}

impl Continuation {
    /// `None` for an output that no continuation could resume, whatever it holds.
    fn of(format: &Format, thinking: bool) -> Option<Continuation> {
        // A new MiMo turn's output opens its reasoning with `<think>`; the other
        // formats' prompts have already written it.
        let mut nfc_after = None;
        let (field, new_turn, image_prefix) = match format {
            Format::Mimo { continuing } => (*continuing, "<think>", None),
            Format::DeepSeek { continuing } => {
                let image_prefix = continuing.map_or(0, |c| c.image_prefix);
                if image_prefix >= IMAGE_PLACEHOLDER.len() {
                    return None;
                }
                (continuing.map(|c| c.field), "", Some(image_prefix))
            }
            Format::Qwen { continuing } => {
                nfc_after = Some(match continuing {
                    Some(continued) => continued.tail.clone()?,
                    None => String::new(),
                });
                (continuing.as_ref().map(|c| c.field), "", None)
            }
        };
        Some(Continuation {
            raw: String::new(),
            reasoning: String::new(),
            content: String::new(),
            open: match field {
                None => thinking.then_some(new_turn),
                Some(ContinueField::ReasoningContent) => Some(""),
                Some(ContinueField::Content) => None,
            },
            image_prefix,
            nfc_after,
        })
    }

    /// Whether the texts given out come back as the bytes they are, where the
    /// tokenizer puts a prompt's text in NFC.
    fn keeps_its_bytes(&self) -> bool {
        let Some(tail) = &self.nfc_after else {
            return true;
        };
        // The continued field, where there is one, and the other.
        let (first, other) = match self.open {
            Some(_) => (&self.reasoning, &self.content),
            None => (&self.content, &self.reasoning),
        };
        is_nfc(tail.chars().chain(first.chars())) && is_nfc(other.chars())
    }

    /// Adds what was fed in and given out; false once the text given out can no
    /// longer be sent back.
    fn track(&mut self, fed: &str, reasoning: &str, content: &str) -> bool {
        let before = (self.reasoning.len(), self.content.len());
        self.raw.push_str(fed);
        self.reasoning.push_str(reasoning);
        self.content.push_str(content);
        let Some(image_prefix) = self.image_prefix else {
            return true;
        };
        // The continued field, where there is one.
        let (first, checked) = match self.open {
            Some(_) => (&self.reasoning, before.0),
            None => (&self.content, before.1),
        };
        !completes_image(first, checked, image_prefix)
            && !spells_image_since(&self.reasoning, before.0)
            && !spells_image_since(&self.content, before.1)
    }

    /// What the template or encoder renders after the prompt when the reasoning
    /// and content given out come back as a continued final message, and where
    /// in it the format's own `<think>` and `</think>` are. `None` where no
    /// continuation would resume a parse that has reached `at`.
    fn rendered(&self, at: &Reasoning) -> Option<(String, Vec<Range<usize>>)> {
        let (r, c) = (&self.reasoning, &self.content);
        // Nothing given out is no point to resume from: a client would send an
        // empty message back, as the reasoning, whatever mode the prompt was in.
        if r.is_empty() && c.is_empty() {
            return None;
        }
        // **The splitter must be in the mode a resumed one starts in**: the
        // answer once there is any (a resumed parser in content), the reasoning
        // before (a resumed parser inside the reasoning). Right after a lone
        // `<think>` the splitter is still at the start, where a further `<think>`
        // is a tag to strip: not where a continuation would resume.
        let resumed_mode = if c.is_empty() {
            at.in_reasoning()
        } else {
            at.in_content()
        };
        if !resumed_mode {
            return None;
        }
        let Some(open) = self.open else {
            // Thinking disabled, or the answer continued: the prompt already
            // holds any reasoning, so all the output is answer.
            return r.is_empty().then(|| (c.clone(), Vec::new()));
        };
        let mut text = String::new();
        let mut tags = Vec::new();
        if !open.is_empty() {
            tags.push(0..open.len());
        }
        text.push_str(open);
        text.push_str(r);
        if !c.is_empty() {
            tags.push(text.len()..text.len() + "</think>".len());
            text.push_str("</think>");
            text.push_str(c);
        }
        Some((text, tags))
    }
}

/// The whole output pipeline for one response.
pub struct OutputParser {
    detok: Detokenizer,
    reasoning: Reasoning,
    tools: Option<Tools>,
    tool_calls_emitted: bool,
    /// What the continuation verdict compares, kept only while it can still come
    /// out true: `None` from the first tool call, lossy character, ending inside a
    /// possible delimiter, or DeepSeek image placeholder (each final).
    continuation: Option<Continuation>,
}

impl std::fmt::Debug for OutputParser {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("OutputParser")
            .field("tool_calls_emitted", &self.tool_calls_emitted)
            .finish_non_exhaustive()
    }
}

impl OutputParser {
    pub fn new(config: OutputConfig, ids: impl CallIdSource + 'static) -> OutputParser {
        let OutputConfig {
            thinking,
            tools,
            format,
        } = config;
        let think = |parser: ReasoningParser| Reasoning::Think(parser.with_tools(tools.is_some()));
        let reasoning = match &format {
            Format::Mimo {
                continuing: Some(field),
            } => think(ReasoningParser::resuming(
                *field == ContinueField::ReasoningContent,
            )),
            Format::Qwen {
                continuing: Some(QwenContinued { field, .. }),
            } => think(ReasoningParser::resuming(
                *field == ContinueField::ReasoningContent,
            )),
            Format::Mimo { continuing: None } | Format::Qwen { continuing: None } => {
                think(ReasoningParser::new(thinking))
            }
            Format::DeepSeek { continuing } => {
                let thinking =
                    continuing.map_or(thinking, |c| c.field == ContinueField::ReasoningContent);
                Reasoning::DeepSeek(ReasoningSplitter::new(thinking).with_tools(tools.is_some()))
            }
        };
        OutputParser {
            detok: Detokenizer::new(true),
            reasoning,
            tools: tools.map(|schemas| match &format {
                Format::Mimo { .. } => Tools::Xml(ToolCallParser::new(schemas, ids)),
                Format::Qwen { .. } => {
                    Tools::Xml(ToolCallParser::in_markup(Markup::Newlines, schemas, ids))
                }
                Format::DeepSeek { .. } => Tools::DeepSeek(DsmlParser::new(schemas, ids)),
            }),
            tool_calls_emitted: false,
            continuation: Continuation::of(&format, thinking),
        }
    }

    /// The text fed in was decoded lossily (invalid UTF-8 anywhere in the
    /// stream, or an incomplete sequence flushed at the end: its
    /// [`Detokenizer::is_lossy`]), so it is not the bytes the model generated.
    /// Called by a caller that runs its own detokenizer and feeds text; final.
    pub fn mark_lossy(&mut self) {
        self.continuation = None;
    }

    /// **Whether this response can be continued from what it gave out**, read
    /// after [`Self::finish`]: true exactly when the reasoning and content it
    /// emitted, sent back as a continued final message (the answer once there
    /// is any, the reasoning before), make the template (MiMo-V2.6), the encoder
    /// (DeepSeek-V4.1) or [`crate::qwen::ChatTemplate::render_continued`]
    /// (Qwen3.8, Qwen3.5) render precisely the text the model generated after the
    /// prompt — nothing dropped, nothing added. A tool call, a tool-call block
    /// begun (past one the parser no longer reads as a resumed one would), a
    /// token skipped by `push_token`, lossy UTF-8 anywhere (invalid bytes
    /// mid-stream or a final character left incomplete), nothing given out at
    /// all, a repeated or (MiMo's, which no prompt writes) missing `<think>`,
    /// except DeepSeek's repeated one, which is text; reasoning ended by a
    /// tool-call block instead of `</think>`, a `</think>` with no answer after
    /// it, an ending inside a possible delimiter (`</thi`, `<tool_`, `<｜DSML｜`:
    /// text byte-exact, but a resumed parser would not know it is mid-delimiter),
    /// DeepSeek reasoning or content that spells its image placeholder (its
    /// encoder refuses that text in the message sent back, however the model wrote
    /// it), Qwen3.8 or Qwen3.5 text that is not in NFC (their tokenizers compose a
    /// prompt's), or a splitter in another mode than a resumed one starts in
    /// (still at the start, right after a lone `<think>`) each make it false — so
    /// a resumed parse of the
    /// rest splits exactly as an uninterrupted one would.
    pub fn resumes_exactly(&self) -> bool {
        self.renders_back(|_| true)
    }

    /// [`Self::resumes_exactly`], **with the same control tokens as well as the
    /// same text**. `added` is where in the text fed in the model sampled an
    /// added token (`<think>`, `</think>`, `<tool_call>`, …): the byte range of
    /// each one's text, in order. A continued prompt encodes an added token only
    /// where the template or encoder writes one, the `<think>` (MiMo only) and
    /// `</think>` around the reasoning, and everything given out as reasoning or
    /// content is request data there, which spells none
    /// ([`Tokenizer::encode_prompt`]).
    /// So the verdict is true only when the model sampled exactly those tags as
    /// tokens and no other: a sampled added token that reached the text, or a tag
    /// the model wrote out of ordinary tokens, would come back as a different
    /// control token sequence.
    ///
    /// It does not say the ordinary tokens come back as the ids sampled: the
    /// continued prompt encodes the text between the tags canonically, so a run
    /// the model sampled as `h`, `e`, `l`, `l`, `o` may come back as one `hello`.
    /// The model reads the same text and the same control tokens, not
    /// necessarily the same ids (and a prefix cache keyed by ids may miss).
    pub fn resumes_exactly_as_tokens(&self, added: &[Range<usize>]) -> bool {
        self.renders_back(|tags| tags == added)
    }

    /// Whether a continued prompt renders the text fed in, with its own tags as
    /// `tags` accepts them.
    fn renders_back(&self, tags: impl FnOnce(&[Range<usize>]) -> bool) -> bool {
        self.continuation.as_ref().is_some_and(|kept| {
            kept.rendered(&self.reasoning)
                .is_some_and(|(text, own)| text == kept.raw && tags(&own))
                && kept.keeps_its_bytes()
        })
    }

    /// Keeps what was fed in and given out for the continuation verdict.
    fn track(&mut self, fed: &str, reasoning: &str, content: &str) {
        if let Some(kept) = &mut self.continuation
            && !kept.track(fed, reasoning, content)
        {
            self.continuation = None;
        }
    }

    /// Notes tool calls given out: a tool round is never a continued answer.
    fn note_calls(&mut self, calls: &[ToolCall]) {
        if !calls.is_empty() {
            self.tool_calls_emitted = true;
            self.continuation = None;
        }
    }

    /// How far into the text fed ([`Self::push_text`]) the reasoning reaches,
    /// for counting reasoning tokens ([`crate::reasoning::ReasoningTokens`]).
    pub fn reasoning_extent(&self) -> ReasoningExtent {
        self.reasoning.extent()
    }

    /// Feeds one generated token. An id the tokenizer does not define is refused
    /// ([`ChatError::UnknownToken`]) and changes nothing.
    pub fn push_token(&mut self, tokenizer: &Tokenizer, id: u32) -> Result<ChatDelta, ChatError> {
        let text = self.detok.push(tokenizer, id)?;
        // A skipped control token disappears entirely, unlike a byte that
        // is waiting for the rest of its UTF-8 sequence.
        if self.detok.is_lossy() || (text.is_empty() && self.detok.skips(tokenizer, id)) {
            self.continuation = None;
        }
        Ok(self.push_text(&text))
    }

    /// Feeds already-decoded text.
    pub fn push_text(&mut self, text: &str) -> ChatDelta {
        if text.is_empty() {
            return ChatDelta::default();
        }
        let split = self.reasoning.push(text);
        let mut delta = ChatDelta {
            reasoning_content: split.reasoning,
            ..ChatDelta::default()
        };
        delta.append(self.route_content(&split.content));
        self.track(text, &delta.reasoning_content, &delta.content);
        delta
    }

    fn route_content(&mut self, content: &str) -> ChatDelta {
        let Some(parser) = &mut self.tools else {
            return ChatDelta {
                content: content.to_string(),
                ..ChatDelta::default()
            };
        };
        let parsed = parser.push(content);
        self.note_calls(&parsed.calls);
        ChatDelta {
            content: parsed.content,
            tool_calls: parsed.calls,
            ..ChatDelta::default()
        }
    }

    /// Ends the response: flushes held-back text and maps the finish reason.
    pub fn finish(&mut self, cause: StopCause) -> (ChatDelta, FinishReason) {
        let tail = self.detok.finish();
        if self.detok.is_lossy() {
            self.continuation = None;
        }
        let mut delta = self.push_text(&tail);
        let held = self.reasoning.finish().reasoning;
        // What a splitter held back is a possible partial delimiter (`</thi`,
        // `<tool_`): given out as text here, but a parser resumed from it starts
        // with nothing held and would read the rest of the delimiter as text.
        if !held.is_empty() {
            self.continuation = None;
        }
        delta.reasoning_content.push_str(&held);
        if let Some(parser) = &mut self.tools {
            // Past a block, the parser no longer reads text as it does before one,
            // and a resumed parser would start before any.
            let past_block = !parser.before_any_block();
            let rest = parser.finish();
            if past_block || !rest.content.is_empty() {
                self.continuation = None;
            }
            self.note_calls(&rest.calls);
            delta.content.push_str(&rest.content);
            delta.tool_calls.extend(rest.calls);
        }
        (delta, finish_reason(cause, self.tool_calls_emitted))
    }
}

/// Whether NFC leaves `text` as it is.
fn is_nfc(text: impl Iterator<Item = char> + Clone) -> bool {
    match is_nfc_quick(text.clone()) {
        IsNormalized::Yes => true,
        IsNormalized::No => false,
        IsNormalized::Maybe => text.clone().nfc().map(|(c, _)| c).eq(text),
    }
}

/// The end of `text` that NFC could still change by what is written after it: from
/// the last character that composes with nothing before it.
fn composable_tail(text: &str) -> &str {
    let at = text.char_indices().rev().find(|&(_, c)| {
        canonical_combining_class(c) == 0 && is_nfc_quick(std::iter::once(c)) == IsNormalized::Yes
    });
    &text[at.map_or(0, |(at, _)| at)..]
}

/// Whether a continued field's emitted `text`, `before` bytes of which were already
/// checked, completes DeepSeek's image placeholder from the `prefix` bytes of it left
/// at the end of the continued prompt.
fn completes_image(text: &str, before: usize, prefix: usize) -> bool {
    if prefix == 0 {
        return false;
    }
    let rest = &IMAGE_PLACEHOLDER[prefix..];
    // `<` occurs only at byte 0 of `IMAGE_PLACEHOLDER`, so no shorter suffix of the
    // continued prefix can start a boundary match.
    debug_assert!(!IMAGE_PLACEHOLDER[1..].contains('<'));
    before < rest.len() && text.starts_with(rest)
}

/// Whether `text` spells DeepSeek's image placeholder in a match that ends past
/// byte `from`, where earlier text was already checked: one that straddles the
/// two is found wherever the text was split.
fn spells_image_since(text: &str, from: usize) -> bool {
    let mut start = from.saturating_sub(IMAGE_PLACEHOLDER.len() - 1);
    while !text.is_char_boundary(start) {
        start -= 1;
    }
    text[start..].contains(IMAGE_PLACEHOLDER)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::json;
    use crate::tool_call::PrefixedCallIds;

    fn parser(thinking: Option<bool>, with_tools: bool) -> OutputParser {
        let tools = with_tools.then(|| {
            ToolSchemas::from_tools(
                &json::parse(
                    r#"[{"type":"function","function":{"name":"get_weather","parameters":{"type":"object","properties":{"city":{"type":"string"}}}}}]"#,
                )
                .unwrap(),
            )
        });
        OutputParser::new(
            OutputConfig::new(thinking, tools),
            PrefixedCallIds("call_".into()),
        )
    }

    fn run(p: &mut OutputParser, chunks: &[&str], cause: StopCause) -> (ChatDelta, FinishReason) {
        let mut all = ChatDelta::default();
        for c in chunks {
            all.append(p.push_text(c));
        }
        let (rest, reason) = p.finish(cause);
        all.append(rest);
        (all, reason)
    }

    /// Bytes the parser holds for the continuation verdict.
    fn kept(p: &OutputParser) -> usize {
        p.continuation.as_ref().map_or(0, |kept| {
            kept.raw.capacity() + kept.reasoning.capacity() + kept.content.capacity()
        })
    }

    /// The texts the continuation verdict compares are kept only while it can still
    /// be true: not past the first tool call; the verdict is unchanged.
    #[test]
    fn output_is_kept_only_while_a_continuation_could_resume_it() {
        let long = "word ".repeat(10_000);
        for config in [
            OutputConfig::qwen3_8(None, None),
            OutputConfig::qwen3_5(Some(true), None),
        ] {
            let weather = ToolSchemas::from_tools(
                &json::parse(r#"[{"type":"function","function":{"name":"get_weather"}}]"#).unwrap(),
            );
            let with_tools = OutputConfig {
                tools: Some(weather),
                ..config.clone()
            };
            let mut p = OutputParser::new(config, PrefixedCallIds("call_".into()));
            run(&mut p, &[&long, "</think>", &long], StopCause::MaxTokens);
            assert!(kept(&p) >= 4 * long.len());
            assert!(p.resumes_exactly());

            let mut p = OutputParser::new(with_tools, PrefixedCallIds("call_".into()));
            p.push_text(&long);
            assert!(kept(&p) >= 2 * long.len());
            p.push_text(
                "</think>\n\n<tool_call>\n<function=get_weather>\n</function>\n</tool_call>",
            );
            assert_eq!(kept(&p), 0);
            p.push_text(&long);
            p.finish(StopCause::MaxTokens);
            assert_eq!(kept(&p), 0);
            assert!(!p.resumes_exactly());
        }

        let mut p = parser(None, false);
        let (_, reason) = run(
            &mut p,
            &["<think>", &long, "</think>", &long],
            StopCause::MaxTokens,
        );
        assert_eq!(reason, FinishReason::Length);
        assert!(kept(&p) >= 4 * long.len());
        assert!(p.resumes_exactly());

        let mut p = parser(None, true);
        p.push_text(&long);
        assert!(kept(&p) >= 2 * long.len());
        p.push_text(
            "</think><tool_call><function=get_weather><parameter=city>Oslo</parameter></function></tool_call>",
        );
        assert_eq!(kept(&p), 0);
        p.push_text(&long);
        p.finish(StopCause::MaxTokens);
        assert_eq!(kept(&p), 0);
        assert!(!p.resumes_exactly());

        // DeepSeek's prompt opens the reasoning, so a `<think>` it writes is text.
        let mut p = OutputParser::new(
            OutputConfig::deepseek_v4_1(true, None),
            PrefixedCallIds("call_".into()),
        );
        run(
            &mut p,
            &["<think>", &long, "</think>", &long],
            StopCause::MaxTokens,
        );
        assert!(kept(&p) >= 4 * long.len());
        assert!(p.resumes_exactly());
        let weather = ToolSchemas::from_tools(
            &json::parse(r#"[{"type":"function","function":{"name":"get_weather"}}]"#).unwrap(),
        );
        let mut p = OutputParser::new(
            OutputConfig::deepseek_v4_1(true, Some(weather)),
            PrefixedCallIds("call_".into()),
        );
        p.push_text(&long);
        assert!(kept(&p) >= 2 * long.len());
        p.push_text(
            "</think>\n\n<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"get_weather\">\n</｜DSML｜ invoke>\n</｜DSML｜ calls>",
        );
        assert_eq!(kept(&p), 0);
        p.push_text(&long);
        p.finish(StopCause::MaxTokens);
        assert_eq!(kept(&p), 0);
        assert!(!p.resumes_exactly());

        // Nor past DeepSeek reasoning or content that spells the image
        // placeholder, even when it arrives split across chunks or completes
        // across a continuation boundary.
        for chunks in [
            ["<｜deepseek", "_image｜>"],
            ["</think><｜deep", "seek_image｜>"],
        ] {
            let mut p = OutputParser::new(
                OutputConfig::deepseek_v4_1(true, None),
                PrefixedCallIds("call_".into()),
            );
            p.push_text(&long);
            p.push_text(chunks[0]);
            assert!(kept(&p) >= 2 * long.len());
            p.push_text(chunks[1]);
            assert_eq!(kept(&p), 0);
            p.push_text(&long);
            p.finish(StopCause::MaxTokens);
            assert_eq!(kept(&p), 0);
            assert!(!p.resumes_exactly());
        }
        for (field, existing, chunks) in [
            ("reasoning_content", "quote <｜deepseek", ["_ima", "ge｜>"]),
            ("content", "quote <｜deepseek", ["_ima", "ge｜>"]),
        ] {
            let mut p = OutputParser::new(
                OutputConfig::deepseek_v4_1(true, None).continuing_after(field, existing),
                PrefixedCallIds("call_".into()),
            );
            p.push_text(chunks[0]);
            assert!(kept(&p) > 0);
            p.push_text(chunks[1]);
            assert_eq!(kept(&p), 0);
            p.push_text(&long);
            p.finish(StopCause::MaxTokens);
            assert_eq!(kept(&p), 0);
            assert!(!p.resumes_exactly());
        }
        // Existing text that already spells the placeholder never tracks.
        let mut p = OutputParser::new(
            OutputConfig::deepseek_v4_1(true, None).continuing_after("content", IMAGE_PLACEHOLDER),
            PrefixedCallIds("call_".into()),
        );
        p.push_text(&long);
        assert_eq!(kept(&p), 0);
        p.finish(StopCause::MaxTokens);
        assert_eq!(kept(&p), 0);
        assert!(!p.resumes_exactly());
    }

    /// A continuation whose output completes DeepSeek's image placeholder from
    /// the tail of the continued field is never continuable, at every character
    /// boundary of the placeholder and for any chunking; separated by `</think>`
    /// into different fields, or one character off, the same cut is exact.
    #[test]
    fn a_spelled_image_placeholder_across_continuation_boundaries_is_rejected() {
        let image = crate::deepseek::IMAGE_PLACEHOLDER;
        assert!(
            !image[1..].contains('<'),
            "boundary check assumes `<` appears only at byte 0"
        );
        let exact = |thinking: bool, field: &'static str, existing: &str, chunks: &[&str]| {
            let mut p = OutputParser::new(
                OutputConfig::deepseek_v4_1(thinking, None).continuing_after(field, existing),
                PrefixedCallIds("call_".into()),
            );
            run(&mut p, chunks, StopCause::MaxTokens);
            p.resumes_exactly()
        };
        for (i, _) in image.char_indices().skip(1) {
            let (prefix, suffix) = image.split_at(i);
            let existing = format!("quote {prefix}");
            let suffix_chars: Vec<&str> = suffix
                .char_indices()
                .map(|(k, ch)| &suffix[k..k + ch.len_utf8()])
                .collect();
            for (thinking, field, tail) in [
                (true, "reasoning_content", ""),
                (true, "reasoning_content", " more thought"),
                (true, "reasoning_content", "</think>answer"),
                (true, "content", ""),
                (true, "content", " more answer"),
                (false, "content", " more answer"),
            ] {
                let text = format!("{suffix}{tail}");
                assert!(
                    !exact(thinking, field, &existing, &[&text]),
                    "{existing:?} + {text:?} ({thinking}, {field})"
                );
                let mut by_char = suffix_chars.clone();
                if !tail.is_empty() {
                    by_char.push(tail);
                }
                assert!(
                    !exact(thinking, field, &existing, &by_char),
                    "{existing:?} + {by_char:?} ({thinking}, {field})"
                );
                // Changing the last character breaks the match: continuable.
                let mut near = suffix[..suffix.len() - 1].to_string();
                near.push('!');
                near.push_str(tail);
                assert!(
                    exact(thinking, field, &existing, &[&near]),
                    "{existing:?} + {near:?} ({thinking}, {field})"
                );
            }
            // Separated by `</think>` into different fields: neither field
            // spells the placeholder, so the cut is exact.
            let separated = format!("</think>{suffix}");
            assert!(
                exact(true, "reasoning_content", &existing, &[&separated]),
                "{existing:?} + {separated:?}"
            );
            // On MiMo the placeholder is ordinary text.
            let mut p = OutputParser::new(
                OutputConfig::new(Some(false), None).continuing_after("content", &existing),
                PrefixedCallIds("call_".into()),
            );
            run(&mut p, &[suffix], StopCause::MaxTokens);
            assert!(p.resumes_exactly());
        }
    }

    /// The placeholder is found in the reasoning or the answer given out
    /// wherever the text was split across chunks, down to one character a
    /// chunk; one character off it, the same cut is exact.
    #[test]
    fn a_spelled_image_placeholder_is_found_across_any_split() {
        let image = crate::deepseek::IMAGE_PLACEHOLDER;
        let exact = |thinking: bool, chunks: &[&str]| {
            let mut p = OutputParser::new(
                OutputConfig::deepseek_v4_1(thinking, None),
                PrefixedCallIds("call_".into()),
            );
            run(&mut p, chunks, StopCause::MaxTokens);
            p.resumes_exactly()
        };
        for (thinking, text) in [
            (true, format!("quoting {image} in thought")),
            (true, format!("ok</think>the tag {image} is reserved")),
            (true, format!("ok</think>{image}")),
            (false, format!("the tag {image}")),
            (false, format!("{image}{image}")),
        ] {
            assert!(!exact(thinking, &[&text]), "{text:?}");
            let chars: Vec<&str> = text
                .char_indices()
                .map(|(i, ch)| &text[i..i + ch.len_utf8()])
                .collect();
            assert!(!exact(thinking, &chars), "{text:?} by character");
            for (i, _) in text.char_indices().skip(1) {
                let (a, b) = text.split_at(i);
                assert!(!exact(thinking, &[a, b]), "{a:?} | {b:?}");
            }
            // The same text with one character of the placeholder changed is exact.
            let near = text.replace("_image", "_imagE");
            assert!(exact(thinking, &[&near]), "{near:?}");
        }
        assert!(spells_image_since(image, 0));
        assert!(!spells_image_since(image, image.len()));
        assert!(spells_image_since(image, image.len() - 1));
        assert!(spells_image_since(&format!("ｘ{image}"), 1 + image.len()));
        // On MiMo the placeholder is ordinary text.
        let mut p = parser(Some(false), false);
        run(&mut p, &[image], StopCause::MaxTokens);
        assert!(p.resumes_exactly());
    }

    /// Invalid UTF-8 the model generated mid-stream comes out as U+FFFD, which a
    /// continuation would send back as the bytes of U+FFFD, not the bytes
    /// generated: never continuable, however much valid text follows and frees
    /// the held texts. A U+FFFD the tokens spell validly is text and continues.
    #[test]
    fn skipping_a_special_token_prevents_continuation() {
        let t = crate::tokenizer::tests::synthetic();
        for (text, expected) in [("hello world", true), ("hello<|im_end|> world", false)] {
            let mut p = parser(Some(false), false);
            let mut out = ChatDelta::default();
            for id in t.encode(text).unwrap() {
                out.append(p.push_token(&t, id).unwrap());
            }
            out.append(p.finish(StopCause::MaxTokens).0);
            assert_eq!(out.content, "hello world");
            assert_eq!(p.resumes_exactly(), expected);
            assert_eq!(p.resumes_exactly_as_tokens(&[]), expected);
        }
    }

    #[test]
    fn invalid_utf8_mid_stream_is_never_continuable() {
        let t = crate::tokenizer::tests::synthetic();
        let byte = |b: u8| {
            (0..t.vocab_size() as u32)
                .find(|&id| t.token_bytes(id) == Some(&[b][..]))
                .unwrap()
        };
        let text = |s: &str| t.encode(s).unwrap();
        let cut = |ids: &[u32]| {
            let mut p = parser(None, false);
            let mut out = ChatDelta::default();
            for &id in ids {
                out.append(p.push_token(&t, id).unwrap());
            }
            let (rest, reason) = p.finish(StopCause::MaxTokens);
            out.append(rest);
            assert_eq!(reason, FinishReason::Length);
            (out.reasoning_content, p.resumes_exactly(), kept(&p))
        };
        let think = text("<think>");
        let after = text(&"more reasoning ".repeat(50));

        let valid = [&think[..], &[byte(0xEF), byte(0xBF), byte(0xBD)], &after].concat();
        let (r, exact, _) = cut(&valid);
        assert!(r.starts_with('\u{FFFD}'));
        assert!(exact, "a valid U+FFFD resumes exactly");

        for invalid in [&[byte(0xFF)][..], &[byte(0xE2), byte(0x82)], &[byte(0x80)]] {
            let ids = [&think[..], invalid, &after].concat();
            let (r, exact, held) = cut(&ids);
            assert!(r.starts_with('\u{FFFD}'), "{invalid:?}: {r:?}");
            assert!(!exact, "{invalid:?}");
            assert_eq!(held, 0, "{invalid:?}: nothing kept once lossy");
        }
    }

    #[test]
    fn reasoning_content_and_tool_call() {
        let mut p = parser(None, true);
        let (d, reason) = run(
            &mut p,
            &[
                "<think>need wea",
                "ther</think>Checking.",
                "<tool_call><function=get_weather><parameter=city>Oslo</parameter></function></tool_call>",
            ],
            StopCause::EndOfSequence,
        );
        assert_eq!(d.reasoning_content, "need weather");
        assert_eq!(d.content, "Checking.");
        assert_eq!(d.tool_calls.len(), 1);
        assert_eq!(d.tool_calls[0].arguments, r#"{"city": "Oslo"}"#);
        assert_eq!(reason, FinishReason::ToolCalls);
        assert_eq!(d.to_openai_delta()["tool_calls"][0]["id"], "call_0");
    }

    #[test]
    fn tool_call_opened_inside_reasoning() {
        let mut p = parser(None, true);
        let (d, reason) = run(
            &mut p,
            &["<think>plan<tool_call><function=get_weather></function></tool_call>"],
            StopCause::EndOfSequence,
        );
        assert_eq!(d.reasoning_content, "plan");
        assert_eq!(d.tool_calls[0].arguments, "{}");
        assert_eq!(reason, FinishReason::ToolCalls);
    }

    #[test]
    fn finish_reasons() {
        assert_eq!(
            finish_reason(StopCause::EndOfSequence, false),
            FinishReason::Stop
        );
        assert_eq!(
            finish_reason(StopCause::StopSequence, true),
            FinishReason::ToolCalls
        );
        assert_eq!(
            finish_reason(StopCause::MaxTokens, true),
            FinishReason::Length
        );
        let mut p = parser(Some(false), true);
        let (d, reason) = run(
            &mut p,
            &["Hi <tool_call><function=get_weather>"],
            StopCause::MaxTokens,
        );
        assert_eq!(
            (d.content.as_str(), reason),
            ("Hi <tool_call><function=get_weather>", FinishReason::Length)
        );
        assert!(d.reasoning_content.is_empty());
    }

    /// With tools offered, an answer that mentions `<tool_call>` and never
    /// closes it keeps every word, streamed or not.
    #[test]
    fn prose_mentioning_the_tag_reaches_the_answer() {
        let text = "Emit <tool_call> followed by the function, and the rest of the answer.";
        let mut p = parser(Some(false), true);
        let chunks: Vec<String> = text.chars().map(String::from).collect();
        let chunks: Vec<&str> = chunks.iter().map(String::as_str).collect();
        let (d, reason) = run(&mut p, &chunks, StopCause::EndOfSequence);
        assert_eq!((d.content.as_str(), reason), (text, FinishReason::Stop));
        assert!(d.tool_calls.is_empty());
        // Past a block, a cut is not resumed exactly.
        let mut p = parser(Some(false), true);
        run(&mut p, &[text], StopCause::MaxTokens);
        assert!(!p.resumes_exactly());
    }

    /// Which length endings can be continued from what the parser gave out —
    /// exactly those where the given-out text, rendered back as the continued
    /// message, is the text the model generated.
    #[test]
    fn a_cut_resumes_exactly_only_where_nothing_was_dropped() {
        let ends = |thinking: Option<bool>, tools: bool, chunks: &[&str]| {
            let mut p = parser(thinking, tools);
            run(&mut p, chunks, StopCause::MaxTokens);
            p.resumes_exactly()
        };
        // Inside the reasoning, inside the answer, and an answer with thinking off.
        assert!(ends(None, true, &["<think>weighing the"]));
        assert!(ends(None, true, &["<think>weighed</think>The sky is"]));
        assert!(ends(Some(false), true, &["The sky is"]));
        // Markup the parser keeps as text is still exact.
        assert!(ends(Some(false), false, &["Hi <tool_call><function=x>"]));
        // An unfinished tool call is given out as text, but the parser is past a
        // block.
        assert!(!ends(
            Some(false),
            true,
            &["Hi <tool_call><function=get_weather>"]
        ));
        assert!(!ends(
            None,
            true,
            &["<think>plan<tool_call><function=get_weather>"]
        ));
        // A completed call is a tool round, never a continued answer.
        assert!(!ends(
            Some(false),
            true,
            &["<tool_call><function=get_weather></function></tool_call>"]
        ));
        // A repeated `<think>` is stripped; a `</think>` with no answer after it
        // would be dropped by a reasoning continuation.
        assert!(!ends(None, true, &["<think><think>twice"]));
        assert!(!ends(None, true, &["<think>done</think>"]));
        // No opening `<think>`: the continued prompt would add one.
        assert!(!ends(None, true, &["straight into it"]));
        // Right after a lone `<think>` the splitter is still at the start, where
        // a further `<think>` is stripped; a resumed reasoning would keep it. And
        // with thinking off and nothing said, the splitter is in the answer while
        // a client would continue the (empty) reasoning.
        assert!(!ends(None, true, &["<think>"]));
        assert!(!ends(None, true, &["<think><think>"]));
        assert!(!ends(Some(false), true, &[""]));
        assert!(ends(None, true, &["<think>\n"]));
        // Inside a delimiter written out of ordinary tokens: the text is
        // byte-exact, but a resumed parser would not know it is mid-delimiter.
        assert!(!ends(None, true, &["<think>plan</thi"]));
        assert!(!ends(Some(false), true, &["Hi <tool_"]));
        assert!(!ends(None, false, &["<thi"]));
        // Past an undeclared function's block, returned to the answer as text:
        // the parser no longer reads as it does before any block.
        assert!(!ends(
            Some(false),
            true,
            &["<tool_call><function=unknown></function></tool_call>"]
        ));
        // An incomplete final character is flushed lossily.
        let mut p = parser(Some(false), false);
        run(&mut p, &["ok"], StopCause::MaxTokens);
        assert!(p.resumes_exactly());
        p.mark_lossy();
        assert!(!p.resumes_exactly());

        // Continuations, judged from where their prompt ended.
        let resumed = |field: &'static str, chunks: &[&str]| {
            let mut p = OutputParser::new(
                OutputConfig::new(None, None).continuing_in(Some(field)),
                PrefixedCallIds("call_".into()),
            );
            run(&mut p, chunks, StopCause::MaxTokens);
            p.resumes_exactly()
        };
        assert!(resumed("reasoning_content", &[" more thought"]));
        assert!(resumed("reasoning_content", &[" more</think>An answer"]));
        assert!(!resumed("reasoning_content", &[" more</think>"]));
        assert!(resumed("content", &[" and the rest"]));
        // Nothing given out: a client would send back an empty message.
        assert!(!resumed("reasoning_content", &[""]));
        assert!(!resumed("content", &[""]));
    }

    /// DeepSeek-V4.1's prompt already ends with `<think>` (thinking) or
    /// `</think>` (chat), so its cuts are judged without an opening tag: the
    /// reasoning from the first byte, then the answer after `</think>`.
    #[test]
    fn a_deepseek_cut_resumes_exactly_only_where_nothing_was_dropped() {
        let weather = || {
            ToolSchemas::from_tools(
                &json::parse(r#"[{"type":"function","function":{"name":"get_weather"}}]"#).unwrap(),
            )
        };
        let judged = |thinking: bool, continuing: Option<&'static str>, tools: bool, text: &str| {
            let mut p = OutputParser::new(
                OutputConfig::deepseek_v4_1(thinking, tools.then(weather))
                    .continuing_in(continuing),
                PrefixedCallIds("call_".into()),
            );
            run(&mut p, &[text], StopCause::MaxTokens);
            let tags: Vec<Range<usize>> = text
                .match_indices("</think>")
                .map(|(at, tag)| at..at + tag.len())
                .take(1)
                .collect();
            (p.resumes_exactly(), p.resumes_exactly_as_tokens(&tags))
        };
        let ends = |thinking, tools, text| judged(thinking, None, tools, text).0;
        for tools in [false, true] {
            // Inside the reasoning, inside the answer, and an answer in chat mode.
            assert!(ends(true, tools, "weighing the"));
            assert!(ends(true, tools, "weighed</think>The sky is"));
            assert!(ends(true, tools, "</think>Straight to it"));
            assert!(ends(false, tools, "The sky is"));
            // A `<think>` is text: the prompt opened the reasoning.
            assert!(ends(true, tools, "<think>twice"));
            // A `</think>` with no answer after it, and nothing said at all.
            assert!(!ends(true, tools, "done</think>"));
            assert!(!ends(true, tools, ""));
            assert!(!ends(false, tools, ""));
            // Inside a delimiter written out of ordinary tokens.
            assert!(!ends(true, tools, "plan</thi"));
            // In chat mode, `</think>` is answer text.
            assert!(ends(false, tools, "a</think>b"));
        }
        // With tools, a possible calls block is held back, and one begun is past.
        assert!(!ends(false, true, "Hi\n\n<｜DSML｜ ca"));
        assert!(!ends(false, true, "Hi <｜DSML｜ calls>"));
        assert!(!ends(true, true, "plan\n\n<｜DSML｜ calls>"));
        assert!(!ends(
            false,
            true,
            "<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"get_weather\">\n</｜DSML｜ invoke>\n</｜DSML｜ calls>"
        ));
        // Without tools the markup is text, and the cut is exact.
        assert!(ends(false, false, "Hi <｜DSML｜ calls>"));
        assert!(ends(true, false, "plan\n\n<｜DSML｜ calls>"));

        // The tags a continued prompt writes: one `</think>` after the reasoning
        // and none before it.
        assert_eq!(judged(true, None, false, "a</think>b"), (true, true));
        assert_eq!(judged(true, None, false, "thinking"), (true, true));
        let mut p = OutputParser::new(
            OutputConfig::deepseek_v4_1(true, None),
            PrefixedCallIds("call_".into()),
        );
        run(&mut p, &["a</think>b"], StopCause::MaxTokens);
        assert!(
            !p.resumes_exactly_as_tokens(&[]),
            "`</think>` spelled as text"
        );
        assert!(!p.resumes_exactly_as_tokens(&[1..9, 1..9]));
        assert!(
            !p.resumes_exactly_as_tokens(std::slice::from_ref(&(0..8))),
            "a tag where none was written"
        );

        // Continuations, judged from where their prompt ended.
        let resumed = |thinking, field, text| judged(thinking, Some(field), false, text);
        assert_eq!(resumed(true, "reasoning_content", " more"), (true, true));
        assert_eq!(
            resumed(true, "reasoning_content", " more</think>An answer"),
            (true, true)
        );
        assert!(!resumed(true, "reasoning_content", " more</think>").0);
        assert_eq!(resumed(true, "content", " and the rest"), (true, true));
        assert_eq!(resumed(false, "content", " and the rest"), (true, true));
        // The answer continued holds `</think>` as text.
        assert_eq!(resumed(true, "content", " a</think>b"), (true, false));
        assert!(!resumed(true, "content", "").0);
        assert!(!resumed(true, "reasoning_content", "").0);
    }

    /// A misspelled field is refused, never read as the answer.
    #[test]
    #[should_panic(expected = "no \"reasoning\" to continue")]
    fn only_a_message_field_is_continued() {
        let _ = OutputConfig::deepseek_v4_1(true, None).continuing_in(Some("reasoning"));
    }

    #[test]
    fn without_tools_markup_stays_content() {
        let mut p = parser(Some(false), false);
        let text = "<tool_call><function=x></function></tool_call>";
        let (d, reason) = run(&mut p, &[text], StopCause::EndOfSequence);
        assert_eq!((d.content.as_str(), reason), (text, FinishReason::Stop));
    }

    /// What NFC can still change at the end of a text starts at its last character
    /// that nothing before it composes with: the text before that, whatever follows,
    /// is settled.
    #[test]
    fn a_composable_tail_is_all_that_later_text_can_change() {
        for (text, tail) in [
            ("", ""),
            ("plain", "n"),
            ("cafe", "e"),
            ("caf\u{e9}", "\u{e9}"),
            ("q\u{323}", "q\u{323}"),
            ("x\u{1100}", "\u{1100}"),
            ("\u{301}", "\u{301}"),
        ] {
            assert_eq!(composable_tail(text), tail, "{text:?}");
            for next in ["a", "\u{301}", "\u{323}", "\u{1161}", "\u{11a8}"] {
                let settled = &text[..text.len() - tail.len()];
                let changed: String = format!("{tail}{next}").nfc().map(|(c, _)| c).collect();
                let whole: String = format!("{text}{next}").nfc().map(|(c, _)| c).collect();
                assert_eq!(format!("{settled}{changed}"), whole, "{text:?} + {next:?}");
            }
        }
    }

    proptest::proptest! {
        #[test]
        fn any_token_stream_is_safe_and_split_invariant(
            ids in proptest::collection::vec(0u32..270, 0..80),
            thinking: Option<bool>,
            with_tools: bool,
        ) {
            let tokenizer = crate::tokenizer::tests::synthetic();
            let mut one_by_one = parser(thinking, with_tools);
            let mut streamed = ChatDelta::default();
            for &id in &ids {
                // Ids past the vocabulary are refused and change nothing.
                match one_by_one.push_token(&tokenizer, id) {
                    Ok(delta) => streamed.append(delta),
                    Err(e) => {
                        proptest::prop_assert!((id as usize) >= tokenizer.vocab_size());
                        proptest::prop_assert_eq!(e, ChatError::UnknownToken(id));
                    }
                }
            }
            let (rest, reason) = one_by_one.finish(StopCause::EndOfSequence);
            streamed.append(rest);

            let known: Vec<u32> = ids
                .iter()
                .copied()
                .filter(|&id| (id as usize) < tokenizer.vocab_size())
                .collect();
            let mut whole = parser(thinking, with_tools);
            let mut at_once = whole.push_text(&tokenizer.decode(&known, true).unwrap());
            let (rest, reason_whole) = whole.finish(StopCause::EndOfSequence);
            at_once.append(rest);
            proptest::prop_assert_eq!(&streamed, &at_once);
            proptest::prop_assert_eq!(reason, reason_whole);
            for call in &streamed.tool_calls {
                proptest::prop_assert!(matches!(json::parse_strict(&call.arguments), Ok(json::Json::Object(_))));
            }
        }

        #[test]
        fn any_text_chunking_is_safe_and_split_invariant(
            chunks in proptest::collection::vec(
                proptest::prop_oneof![
                    "\\PC{0,8}",
                    proptest::strategy::Just("<think>".to_string()),
                    proptest::strategy::Just("</think>".to_string()),
                    proptest::strategy::Just("<tool_call><function=get_weather>".to_string()),
                    proptest::strategy::Just("<parameter=city>".to_string()),
                    proptest::strategy::Just("</parameter></function></tool_call>".to_string()),
                ],
                0..24,
            ),
            thinking: Option<bool>,
        ) {
            let mut streaming = parser(thinking, true);
            let mut streamed = ChatDelta::default();
            for c in &chunks {
                streamed.append(streaming.push_text(c));
            }
            streamed.append(streaming.finish(StopCause::MaxTokens).0);
            let mut whole = parser(thinking, true);
            let mut at_once = whole.push_text(&chunks.concat());
            at_once.append(whole.finish(StopCause::MaxTokens).0);
            proptest::prop_assert_eq!(streamed, at_once);
        }
    }
}
