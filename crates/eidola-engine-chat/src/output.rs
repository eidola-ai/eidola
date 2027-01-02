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
//! [`crate::tool_call::xml`] and [`crate::deepseek::output`]), but in the formats
//! that take one back (all but MiMo-V2.6), where its block is kept apart as raw text
//! that a later request goes on from ([`OutputParser::unfinished`]).

use std::ops::Range;

use eidola_common::engine_protocol::ContinueField;
use unicode_normalization_alignments::{
    IsNormalized, UnicodeNormalization, char::canonical_combining_class, is_nfc_quick,
};

use crate::args::ToolSchemas;
use crate::deepseek::IMAGE_PLACEHOLDER;
use crate::deepseek::output::{Cut, DsmlParser, ReasoningSplitter, call_controls};
use crate::error::ChatError;
use crate::qwen::template::TemplateKind;
use crate::qwen4::call_start;
use crate::reasoning::{ReasoningDelta, ReasoningExtent, ReasoningParser};
use crate::tokenizer::{Detokenizer, Tokenizer};
use crate::tool_call::xml::{Markup, ToolCallParser};
use crate::tool_call::{CallBlock, CallIdSource, ToolCall, ToolCallDelta, partial_suffix};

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
    Mimo {
        continuing: Option<Composing>,
    },
    DeepSeek {
        continuing: Option<Continued>,
    },
    Qwen {
        kind: TemplateKind,
        continuing: Option<Composing>,
    },
}

/// The field a MiMo-V2.6, Qwen3.8 or Qwen3.5 output continues, whose tokenizers put a
/// prompt's text in NFC.
#[derive(Clone, Debug)]
struct Composing {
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
        let format = Format::Qwen {
            kind: TemplateKind::Qwen3_8,
            continuing: None,
        };
        OutputConfig::of(format, enable_thinking != Some(false), tools)
    }

    /// The configuration for a Qwen3.5 response to a prompt rendered with
    /// [`crate::qwen::RenderOptions::enable_thinking`] as `enable_thinking`:
    /// Qwen3.8's markup and parsers, the output in the reasoning only when the
    /// prompt opened it (`Some(true)`; Qwen3.5 does not think by default).
    pub fn qwen3_5(enable_thinking: Option<bool>, tools: Option<ToolSchemas>) -> OutputConfig {
        let format = Format::Qwen {
            kind: TemplateKind::Qwen3_5,
            continuing: None,
        };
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
    /// not offered as continuable; for the others, nor is output that composes with
    /// the end of `existing` under NFC.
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
            Format::Mimo { continuing } | Format::Qwen { continuing, .. } => {
                *continuing = Some(Composing {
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

    #[cfg(test)]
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

    /// How many tags that open the reasoning were dropped from the output.
    fn opened(&self) -> usize {
        match self {
            Reasoning::Think(parser) => parser.opened(),
            Reasoning::DeepSeek(_) => 0,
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

    /// [`ToolCallParser::cut`] and [`DsmlParser::cut`].
    fn cut(&mut self) -> Option<Cut> {
        match self {
            Tools::Xml(parser) => parser.cut(),
            Tools::DeepSeek(parser) => parser.cut(),
        }
    }

    fn resume_after_calls(&mut self) {
        match self {
            Tools::Xml(parser) => parser.resume_after_calls(),
            Tools::DeepSeek(parser) => parser.resume_after_calls(),
        }
    }
}

/// What of a response has been given out, and whether a request that sends it back
/// goes on from there ([`OutputParser::resumes_exactly`]).
///
/// The splitters give out the text fed in as it stands, but for the tags they drop:
/// the reasoning is one run of it, after any `<think>`, and the answer another, after
/// the `</think>`. So where what is given out ends in the text fed is known from its
/// length, and it is what was sampled if the tags a continued prompt writes are the
/// added tokens the model sampled before that place, all of them and no others.
struct GivenOut {
    /// How many `<think>` the output itself opens its reasoning with: one in a new
    /// MiMo turn, none where the prompt has written it. `None` when the output
    /// started in the answer.
    opens: Option<usize>,
    reasoning: Given,
    content: Given,
    /// Where in the text fed the model sampled an added token, in order, no more than
    /// [`MAX_TRACKED_ADDED`]; `None` when only text is fed, whose tags are taken as
    /// sampled.
    added: Option<Vec<Range<usize>>>,
    /// Something given out does not come back as what was sampled, or what was sampled
    /// can no longer be given out so: final.
    severed: bool,
    /// The output has ended where a resumed parse would begin.
    whole: bool,
    /// The turn has calls that were given out before this output.
    after_calls: bool,
    /// In a format that takes the raw text of its calls back, where in the text fed the
    /// model sampled an added token since the last block of calls; kept until severed.
    in_calls: Option<Vec<Range<usize>>>,
}

/// One of a response's texts, as far as it was given out.
struct Given {
    len: usize,
    spelling: Spelling,
}

/// What a text sent back may not hold for its tokens to come back. Each variant keeps
/// the end of the text so far, the field's in the prompt before it, as much of it as
/// what follows can still change.
enum Spelling {
    /// DeepSeek-V4.1's encoder refuses its image placeholder in a message sent back:
    /// the longest beginning of one the text ends with.
    NoImage(String),
    /// The other formats' tokenizers put a prompt's text in NFC, so it must be in it
    /// already: what a later character could compose with or move.
    Nfc(String),
}

const THINK_START: &str = "<think>";
const THINK_END: &str = "</think>";

/// More than the added tokens an output that can be continued has.
const MAX_TRACKED_ADDED: usize = 3;

impl Given {
    fn new(spelling: Spelling) -> Given {
        Given { len: 0, spelling }
    }

    /// Adds `text`; false if it cannot be sent back.
    fn take(&mut self, text: &str) -> bool {
        self.len += text.len();
        match &mut self.spelling {
            Spelling::NoImage(begun) => {
                begun.push_str(text);
                let spelled = begun.contains(IMAGE_PLACEHOLDER);
                begun.drain(..begun.len() - partial_suffix(begun, IMAGE_PLACEHOLDER));
                !spelled
            }
            Spelling::Nfc(open) => {
                open.push_str(text);
                let composed = is_nfc(open.chars());
                *open = blocked_marks_dropped(composable_tail(open));
                composed
            }
        }
    }
}

impl GivenOut {
    fn of(format: &Format, thinking: bool) -> GivenOut {
        // A new MiMo turn's output opens its reasoning with `<think>`; the other
        // formats' prompts have already written it.
        let (field, new_turn) = match format {
            Format::Mimo { continuing } => (continuing.as_ref().map(|c| c.field), 1),
            Format::DeepSeek { continuing } => (continuing.map(|c| c.field), 0),
            Format::Qwen { continuing, .. } => (continuing.as_ref().map(|c| c.field), 0),
        };
        let mut severed = false;
        // The spelling of a field whose text in the prompt is the continued one's, or is
        // none.
        let mut spelling = |continued: bool| match format {
            Format::DeepSeek { continuing } => {
                let begun = continuing
                    .filter(|_| continued)
                    .map_or(0, |c| c.image_prefix);
                severed |= begun == IMAGE_PLACEHOLDER.len();
                Spelling::NoImage(IMAGE_PLACEHOLDER[..begun].to_string())
            }
            Format::Mimo { continuing } | Format::Qwen { continuing, .. } => {
                let tail = match continuing.as_ref().filter(|_| continued) {
                    Some(continued) => continued.tail.clone(),
                    None => Some(String::new()),
                };
                severed |= tail.is_none();
                Spelling::Nfc(tail.unwrap_or_default())
            }
        };
        GivenOut {
            reasoning: Given::new(spelling(field == Some(ContinueField::ReasoningContent))),
            content: Given::new(spelling(field == Some(ContinueField::Content))),
            opens: match field {
                None => thinking.then_some(new_turn),
                Some(ContinueField::ReasoningContent) => Some(0),
                Some(ContinueField::Content) => None,
            },
            added: None,
            severed,
            whole: false,
            after_calls: false,
            in_calls: (!matches!(format, Format::Mimo { .. })).then(Vec::new),
        }
    }

    /// Notes that the text fed has `block`, whose own positions are from `from` on, and
    /// that it is given out as calls or as raw text: whether it comes back with the
    /// control tokens that were sampled in it, after what was given out before it.
    fn take_block(&mut self, at: &Reasoning, from: usize, block: &CallBlock) {
        let sampled = match (&self.added, &mut self.in_calls) {
            (Some(_), Some(sampled)) => {
                let later = sampled.partition_point(|token| token.start < from + block.at.end);
                let inside = sampled.drain(..later);
                let first = from + block.at.start;
                let inside = inside.filter(|token| token.start >= first);
                inside.eq((block.controls.iter()).map(|at| from + at.start..from + at.end))
            }
            _ => true,
        };
        self.severed |= !sampled || !self.answers(at);
    }

    /// Where the reasoning given out ends in the text fed, `opened` tags before it.
    fn reasoning_end(&self, opened: usize) -> usize {
        opened * THINK_START.len() + self.reasoning.len
    }

    /// Whether the added tokens sampled before byte `end` of the text fed are the tags
    /// a continued prompt writes before what was given out up to there: those that open
    /// the reasoning, and the one that ends it if `answered`.
    fn tags_are_sampled(&self, end: usize, answered: bool) -> bool {
        let Some(added) = &self.added else {
            return true;
        };
        let opens = (0..self.opens.unwrap_or(0))
            .map(|at| at * THINK_START.len()..(at + 1) * THINK_START.len());
        let close = self.opens.filter(|_| answered).map(|opened| {
            let at = self.reasoning_end(opened);
            at..at + THINK_END.len()
        });
        let sampled = added.iter().filter(|tag| tag.start < end).cloned();
        sampled.eq(opens.chain(close))
    }

    /// Notes what one push gave out, the splitter now at `at`; `past_block` if it has
    /// a call, or text of a block of calls or after one. Past a block the parser no
    /// longer reads text as it does before one, where a resumed parser starts.
    fn track(&mut self, at: &Reasoning, reasoning: &str, content: &str, past_block: bool) {
        self.severed |= past_block;
        if !reasoning.is_empty() {
            let sent_back = self.reasoning.take(reasoning);
            let opened = at.opened();
            self.severed |= !sent_back
                || self.opens != Some(opened)
                || !self.tags_are_sampled(self.reasoning_end(opened), false);
        }
        if !content.is_empty() {
            let sent_back = self.content.take(content);
            // No format writes text after a turn's calls.
            self.severed |= !sent_back || !self.answers(at) || self.after_calls;
        }
    }

    /// Whether the answer given out follows the reasoning as a continued prompt
    /// writes the two.
    fn answers(&self, at: &Reasoning) -> bool {
        let ReasoningExtent::Ended(start) = at.extent() else {
            return false;
        };
        let begins = match self.opens {
            // With thinking disabled, or the answer continued, all the output is answer.
            None => 0,
            // Not where a tool-call block ended the reasoning, nor where the tag that
            // opens it was missing or repeated.
            Some(opens) => self.reasoning_end(opens) + THINK_END.len(),
        };
        start == begins && self.tags_are_sampled(start + self.content.len, true)
    }

    /// Whether an output that ends here, all of it given out, ends where a parser
    /// resumed from it would begin: in the answer once there is any, in the reasoning
    /// before.
    fn ends_whole(&self, at: &Reasoning) -> bool {
        let answered = self.content.len > 0;
        let resumed_mode = if answered {
            at.in_content()
        } else {
            // Nothing given out is no point to resume from: a client would send an
            // empty message back, as the reasoning, whatever mode the prompt was in.
            at.in_reasoning() && self.reasoning.len > 0
        };
        resumed_mode && self.tags_are_sampled(usize::MAX, answered)
    }
}

/// The whole output pipeline for one response.
pub struct OutputParser {
    detok: Detokenizer,
    reasoning: Reasoning,
    tools: Option<Tools>,
    tool_calls_emitted: bool,
    /// Bytes of text fed in.
    fed: usize,
    given: GivenOut,
    /// The reasoning has ended, before the output or in it.
    opened: bool,
    /// [`OutputParser::unfinished`].
    unfinished: Option<String>,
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
                continuing: Some(Composing { field, .. }),
            }
            | Format::Qwen {
                continuing: Some(Composing { field, .. }),
                ..
            } => think(ReasoningParser::resuming(
                *field == ContinueField::ReasoningContent,
            )),
            Format::Mimo { continuing: None }
            | Format::Qwen {
                continuing: None, ..
            } => think(ReasoningParser::new(thinking)),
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
                Format::Qwen { kind, .. } => Tools::Xml(
                    ToolCallParser::in_markup(Markup::Newlines, schemas, ids).sent_back_by(*kind),
                ),
                Format::DeepSeek { .. } => Tools::DeepSeek(DsmlParser::new(schemas, ids)),
            }),
            tool_calls_emitted: false,
            fed: 0,
            given: GivenOut::of(&format, thinking),
            opened: false,
            unfinished: None,
        }
    }

    /// Reads the raw text an earlier output was cut off in ([`Self::unfinished`]), which
    /// this one goes on from, before anything else. Answers what that text gives out by
    /// itself: nothing where it is the beginning of a block of calls. `after_calls` where
    /// the turn already has one. The configuration is the one that continues the answer
    /// ([`OutputConfig::continuing_in`]).
    pub fn resume(&mut self, raw: &str, after_calls: bool) -> ChatDelta {
        self.opened = true;
        self.given.after_calls = after_calls;
        let controls = match self.reasoning {
            Reasoning::Think(_) => call_start(raw).into_iter().collect(),
            // The format writes one block a turn.
            Reasoning::DeepSeek(_) if after_calls => Vec::new(),
            Reasoning::DeepSeek(_) => call_controls(raw),
        };
        for at in controls {
            self.added_token(at);
        }
        if let Some(tools) = self.tools.as_mut().filter(|_| after_calls) {
            tools.resume_after_calls();
        }
        self.push_text(raw)
    }

    /// [`Self::new`], for a caller that feeds text and says where in it the model
    /// sampled an added token ([`Self::added_token`]), so that a tag it does not name
    /// was spelled in ordinary ones.
    pub fn of_tokens(config: OutputConfig, ids: impl CallIdSource + 'static) -> OutputParser {
        let mut parser = OutputParser::new(config, ids);
        parser.given.added = Some(Vec::new());
        parser
    }

    /// The model sampled an added token whose text is the bytes `at` of all the text
    /// fed in: told before that text is fed, in order.
    pub fn added_token(&mut self, at: Range<usize>) {
        let added = self.given.added.get_or_insert_default();
        if added.len() < MAX_TRACKED_ADDED {
            added.push(at.clone());
        }
        if let Some(in_calls) = self.given.in_calls.as_mut().filter(|_| !self.given.severed) {
            in_calls.push(at);
        }
    }

    /// What was sampled is not what the text fed in says, or is given out where it
    /// cannot be resumed from: an invalid byte that became U+FFFD
    /// ([`Detokenizer::is_lossy`]), a control token the text leaves out, a possible stop
    /// sequence given out at the end. Called by a caller that runs its own
    /// detokenizer or stop sequences; final.
    pub fn sever(&mut self) {
        self.given.severed = true;
    }

    /// **Whether what has been given out can no longer be continued exactly**
    /// ([`Self::resumes_exactly`]), whatever follows. Once true it stays true, and
    /// until it is, what was given out so far, sent back, is the text and the control
    /// tokens the model sampled up to there, wherever in the output that is. So it is
    /// read after each push, before what the push gave out is passed on.
    pub fn is_severed(&self) -> bool {
        self.given.severed
    }

    /// **Whether this response can be continued from what it gave out**, read
    /// after [`Self::finish`]: true exactly when the reasoning and content it
    /// emitted, sent back as a continued final message (the answer once there
    /// is any, the reasoning before), make the template (MiMo-V2.6), the encoder
    /// (DeepSeek-V4.1) or [`crate::qwen::ChatTemplate::render_continued`]
    /// (Qwen3.8, Qwen3.5) render precisely the text the model generated after the
    /// prompt, nothing dropped and nothing added, so that a resumed parse of the rest
    /// splits exactly as an uninterrupted one would. Each of these makes it false:
    ///
    /// - in MiMo-V2.6's, a tool call, or a tool-call block begun. In the other formats
    ///   the calls and the raw text after them ([`Self::unfinished`]) are sent back too:
    ///   there, a block the format writes otherwise, or after other whitespace, or with
    ///   other control tokens than were sampled, one of no calls, one that is none, and
    ///   anything but whitespace after a block;
    /// - a token skipped by `push_token`, and lossy UTF-8 anywhere (invalid bytes
    ///   mid-stream or a final character left incomplete);
    /// - nothing given out at all;
    /// - a repeated or (MiMo's, which no prompt writes) missing `<think>`, except
    ///   DeepSeek's repeated one, which is text; reasoning ended by a tool-call block
    ///   instead of `</think>`, and, in MiMo-V2.6's, a `</think>` with no answer after
    ///   it;
    /// - an ending inside a possible delimiter (`</thi`, `<tool_`, `<｜DSML｜`): its
    ///   text is byte-exact, but a resumed parser would not know it is mid-delimiter;
    /// - DeepSeek reasoning or content that spells its image placeholder (its encoder
    ///   refuses that text in the message sent back, however the model wrote it);
    /// - text of any other format, a call's too, that is not in NFC (their tokenizers
    ///   compose a prompt's).
    ///
    /// **With the same control tokens as well as the same text**, where the parser is
    /// told of them ([`Self::push_token`], [`Self::added_token`]). A continued prompt
    /// encodes an added token only where the template or encoder writes one, the
    /// `<think>` (MiMo only) and `</think>` around the reasoning, and everything given
    /// out as reasoning or content is request data there, which spells none
    /// ([`Tokenizer::encode_prompt`]). So a sampled added token that reached the text,
    /// or a tag the model wrote out of ordinary tokens, makes it false as well.
    ///
    /// It does not say the ordinary tokens come back as the ids sampled: the
    /// continued prompt encodes the text between the tags canonically, so a run
    /// the model sampled as `h`, `e`, `l`, `l`, `o` may come back as one `hello`.
    /// The model reads the same text and the same control tokens, not
    /// necessarily the same ids (and a prefix cache keyed by ids may miss).
    pub fn resumes_exactly(&self) -> bool {
        (self.given.whole || self.unfinished.is_some()) && !self.given.severed
    }

    /// After [`Self::finish`]: the raw text read after everything given out, where the
    /// output was cut off in a block of calls, after one, or right after the reasoning;
    /// empty where nothing was. `None` for an output that ended any other way, and in a
    /// format that takes no such text back.
    pub fn unfinished(&self) -> Option<&str> {
        self.unfinished.as_deref()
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
        let skipped = self.detok.skips(tokenizer, id);
        if self.detok.is_lossy() || skipped {
            self.sever();
        }
        self.given.added.get_or_insert_default();
        if tokenizer.is_added(id) && !skipped {
            // An added token's text is whole characters, so it ends the text.
            let end = self.fed + text.len();
            let len = tokenizer.token_bytes(id).map_or(0, <[u8]>::len);
            self.added_token(end - len..end);
        }
        Ok(self.push_text(&text))
    }

    /// Feeds already-decoded text.
    pub fn push_text(&mut self, text: &str) -> ChatDelta {
        if text.is_empty() {
            return ChatDelta::default();
        }
        self.fed += text.len();
        let split = self.reasoning.push(text);
        let parsed = match &mut self.tools {
            Some(parser) => parser.push(&split.content),
            None => ToolCallDelta {
                content: split.content,
                ..ToolCallDelta::default()
            },
        };
        self.tool_calls_emitted |= !parsed.calls.is_empty();
        self.given.track(
            &self.reasoning,
            &split.reasoning,
            &parsed.content,
            parsed.past_block,
        );
        if let ReasoningExtent::Ended(from) = self.reasoning.extent() {
            for block in &parsed.blocks {
                self.given.take_block(&self.reasoning, from, block);
            }
        }
        ChatDelta {
            reasoning_content: split.reasoning,
            content: parsed.content,
            tool_calls: parsed.calls,
        }
    }

    /// Ends the response: flushes held-back text and maps the finish reason. What it
    /// flushes can end the chance to continue, and so can the ending itself
    /// ([`Self::is_severed`]).
    pub fn finish(&mut self, cause: StopCause) -> (ChatDelta, FinishReason) {
        let tail = self.detok.finish();
        if self.detok.is_lossy() {
            self.sever();
        }
        let mut delta = self.push_text(&tail);
        if cause == StopCause::MaxTokens
            && let Some(cut) = self.cut()
        {
            delta.content.push_str(&cut.content);
            self.unfinished = Some(cut.raw);
            return (delta, finish_reason(cause, self.tool_calls_emitted));
        }
        let held = self.reasoning.finish().reasoning;
        let mut whole = self.given.ends_whole(&self.reasoning);
        // What a splitter held back is a possible partial delimiter (`</thi`,
        // `<tool_`): given out as text here, but a parser resumed from it starts
        // with nothing held and would read the rest of the delimiter as text.
        self.given.severed |= !held.is_empty();
        delta.reasoning_content.push_str(&held);
        if let Some(parser) = &mut self.tools {
            // Past a block, the parser no longer reads text as it does before one,
            // and a resumed parser would start before any.
            whole &= parser.before_any_block();
            let rest = parser.finish();
            self.given.severed |= !rest.content.is_empty();
            delta.content.push_str(&rest.content);
        }
        self.given.whole = whole;
        // Of an output cut off, what was sampled and not given out is lost for good.
        self.given.severed |= cause == StopCause::MaxTokens && !whole;
        (delta, finish_reason(cause, self.tool_calls_emitted))
    }
}

impl OutputParser {
    /// What an output that is cut off now was cut off in, where its format takes that
    /// back as raw text: a block of calls, what followed one, or nothing yet after the
    /// reasoning.
    fn cut(&mut self) -> Option<Cut> {
        self.given.in_calls.as_ref()?;
        let ReasoningExtent::Ended(from) = self.reasoning.extent() else {
            return None;
        };
        let cut = match self.tools.as_mut().and_then(Tools::cut) {
            Some(cut) => cut,
            None if self.fed == from && (self.opened || self.given.opens.is_some()) => {
                Cut::default()
            }
            None => return None,
        };
        // Text before a block that is given out only now follows one that was not calls.
        self.given.severed |= !cut.content.is_empty();
        let composes = matches!(self.given.content.spelling, Spelling::Nfc(_));
        self.given.severed |= composes && !is_nfc(cut.raw.chars());
        self.given.take_block(&self.reasoning, from, &cut.block);
        Some(cut)
    }
}

/// Whether NFC leaves `text` as it is.
pub(crate) fn is_nfc(text: impl Iterator<Item = char> + Clone) -> bool {
    match is_nfc_quick(text.clone()) {
        IsNormalized::Yes => true,
        IsNormalized::No => false,
        IsNormalized::Maybe => text.clone().nfc().map(|(c, _)| c).eq(text),
    }
}

/// The end of `text`, which is in NFC, that what is written after it could still
/// change: from its last starter, since a character composes with the last one only and
/// moves past none.
fn composable_tail(text: &str) -> &str {
    let at = (text.char_indices().rev()).find(|&(_, c)| canonical_combining_class(c) == 0);
    &text[at.map_or(0, |(at, _)| at)..]
}

/// `tail` without each mark that follows one of its own class: it is blocked from
/// composing by that one, and blocks and moves what follows exactly as that one does.
/// What is left is a mark a class at most, however many were written.
fn blocked_marks_dropped(tail: &str) -> String {
    let mut last = 0;
    tail.chars()
        .filter(|&c| {
            let class = canonical_combining_class(c);
            let blocked = class != 0 && class == last;
            last = class;
            !blocked
        })
        .collect()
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
        let spelling = |given: &Given| match &given.spelling {
            Spelling::NoImage(text) | Spelling::Nfc(text) => text.capacity(),
        };
        let added = p.given.added.as_ref().map_or(0, Vec::capacity);
        spelling(&p.given.reasoning)
            + spelling(&p.given.content)
            + added * std::mem::size_of::<Range<usize>>()
    }

    /// The continuation verdict is kept without the texts it is of, however long they
    /// are and whatever they spell.
    #[test]
    fn the_verdict_keeps_no_text() {
        for config in [
            OutputConfig::new(None, None),
            OutputConfig::qwen3_8(None, None),
            OutputConfig::qwen3_5(Some(true), None),
            OutputConfig::deepseek_v4_1(true, None),
        ] {
            let open = match &config.format {
                Format::Mimo { .. } => "<think>",
                _ => "",
            };
            for piece in ["word ", "x\u{301}\u{301}", "\u{1161}", "<｜deepseek<", "각"] {
                let mut p = OutputParser::new(config.clone(), PrefixedCallIds("call_".into()));
                p.push_text(open);
                for _ in 0..5_000 {
                    p.push_text(piece);
                }
                p.push_text("</think>");
                for _ in 0..5_000 {
                    p.push_text(piece);
                }
                p.added_token(0..1);
                assert!(kept(&p) < 512, "{piece:?}: {}", kept(&p));
                let mut p = OutputParser::new(config.clone(), PrefixedCallIds("call_".into()));
                let long = piece.repeat(5_000);
                let chunks = [open, &long, "</think>", &long];
                run(&mut p, &chunks, StopCause::MaxTokens);
                assert!(p.resumes_exactly(), "{piece:?}");
            }
        }
    }

    /// A MiMo answer after no `<think>`, or two, is not one a continued prompt writes,
    /// though the caller names no tokens and there is no reasoning to tell by.
    #[test]
    fn an_answer_that_begins_elsewhere_does_not_resume() {
        for (opening, resumes) in [("", false), ("<think>", true), ("<think><think>", false)] {
            let mut p = parser(None, false);
            run(&mut p, &[opening, "</think>Yes"], StopCause::MaxTokens);
            assert_eq!(p.resumes_exactly(), resumes, "{opening:?}");
            assert_eq!(p.is_severed(), !resumes, "{opening:?}");
        }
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
            assert_eq!(p.is_severed(), !expected);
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
            (out.reasoning_content, p.resumes_exactly())
        };
        let think = text("<think>");
        let after = text(&"more reasoning ".repeat(50));

        let valid = [&think[..], &[byte(0xEF), byte(0xBF), byte(0xBD)], &after].concat();
        let (r, exact) = cut(&valid);
        assert!(r.starts_with('\u{FFFD}'));
        assert!(exact, "a valid U+FFFD resumes exactly");

        for invalid in [&[byte(0xFF)][..], &[byte(0xE2), byte(0x82)], &[byte(0x80)]] {
            let ids = [&think[..], invalid, &after].concat();
            let (r, exact) = cut(&ids);
            assert!(r.starts_with('\u{FFFD}'), "{invalid:?}: {r:?}");
            assert!(!exact, "{invalid:?}");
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
        p.sever();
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

    /// The verdict on a cut output of which `tags` were sampled as added tokens.
    fn of_tags(config: OutputConfig, text: &str, tags: &[Range<usize>]) -> bool {
        let mut p = OutputParser::of_tokens(config, PrefixedCallIds("call_".into()));
        for tag in tags {
            p.added_token(tag.clone());
        }
        run(&mut p, &[text], StopCause::MaxTokens);
        p.resumes_exactly()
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
            let config = || {
                OutputConfig::deepseek_v4_1(thinking, tools.then(weather)).continuing_in(continuing)
            };
            let mut p = OutputParser::new(config(), PrefixedCallIds("call_".into()));
            run(&mut p, &[text], StopCause::MaxTokens);
            let tag = text.find("</think>").map(|at| at..at + "</think>".len());
            (p.resumes_exactly(), of_tags(config(), text, tag.as_slice()))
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
            assert!(ends(true, tools, "done</think>"));
            assert!(!ends(true, tools, ""));
            assert!(!ends(false, tools, ""));
            // Inside a delimiter written out of ordinary tokens.
            assert!(!ends(true, tools, "plan</thi"));
            // In chat mode, `</think>` is answer text.
            assert!(ends(false, tools, "a</think>b"));
        }
        // With tools, a possible calls block is held back, until it has a control token.
        assert!(!ends(false, true, "Hi\n\n<"));
        assert!(ends(false, true, "Hi\n\n<｜DSML｜ ca"));
        assert!(ends(false, true, "Hi <｜DSML｜ calls>"));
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
        let sampled = |tags: &[Range<usize>]| {
            of_tags(OutputConfig::deepseek_v4_1(true, None), "a</think>b", tags)
        };
        assert!(!sampled(&[]), "`</think>` spelled as text");
        assert!(!sampled(&[1..9, 1..9]));
        assert!(
            !sampled(std::slice::from_ref(&(0..8))),
            "a tag where none was written"
        );

        // Continuations, judged from where their prompt ended.
        let resumed = |thinking, field, text| judged(thinking, Some(field), false, text);
        assert_eq!(resumed(true, "reasoning_content", " more"), (true, true));
        assert_eq!(
            resumed(true, "reasoning_content", " more</think>An answer"),
            (true, true)
        );
        assert!(resumed(true, "reasoning_content", " more</think>").0);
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

    /// What NFC can still change at the end of a text in it starts at its last starter:
    /// the text before that, whatever follows, is settled.
    #[test]
    fn a_composable_tail_is_all_that_later_text_can_change() {
        for (text, tail) in [
            ("", ""),
            ("plain", "n"),
            ("cafe", "e"),
            ("caf\u{e9}", "\u{e9}"),
            ("q\u{323}", "q\u{323}"),
            ("x\u{1100}", "\u{1100}"),
            ("x\u{1161}", "\u{1161}"),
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

    /// Characters NFC composes, moves, blocks and leaves: starters that take marks,
    /// marks of several classes, conjoining jamo and a syllable open to one more, a
    /// second part that is itself a starter, and ones it always rewrites.
    const NFC_EDGES: [char; 22] = [
        'a', 'e', 'x', ' ', 'é', 'ê', 'ệ', '\u{300}', '\u{301}', '\u{302}', '\u{323}', '\u{327}',
        '\u{334}', '\u{345}', '\u{1100}', '\u{1161}', '\u{11a8}', '가', '\u{9c7}', '\u{9be}',
        '\u{344}', '\u{212b}',
    ];

    proptest::proptest! {
        /// Whether a text is in NFC is the same read a piece at a time, each with only
        /// what the pieces before it left open, as read whole: once one piece is not,
        /// neither is the whole, and while none is, the whole is.
        #[test]
        fn a_text_read_in_pieces_is_in_nfc_where_the_whole_is(
            existing in proptest::collection::vec(proptest::sample::select(NFC_EDGES.to_vec()), 0..6),
            pieces in proptest::collection::vec(
                proptest::collection::vec(proptest::sample::select(NFC_EDGES.to_vec()), 1..3),
                0..12,
            ),
        ) {
            let mut whole: String = existing.into_iter().collect();
            proptest::prop_assume!(is_nfc(whole.chars()));
            let mut given = Given::new(Spelling::Nfc(composable_tail(&whole).to_string()));
            for piece in pieces {
                let piece: String = piece.into_iter().collect();
                whole.push_str(&piece);
                let composed = given.take(&piece);
                proptest::prop_assert_eq!(composed, is_nfc(whole.chars()), "{:?}", whole);
                if !composed {
                    break;
                }
            }
        }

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
