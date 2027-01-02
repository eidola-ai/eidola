//! The Qwen4 prompt encoder: `Qwen4ChatEncoder.encode` of
//! `encoding_qwen4.py`, rendering a [`ChatInput`] to the segments the
//! reference builds ([`Qwen4Prompt`]).
//!
//! Each segment is tokenized on its own. **Scaffolding** (role headers, the
//! think and tool-call tags, the tools prose) may spell special tokens;
//! **data** (everything the request supplied, the reasoning-effort sentence
//! and the format example in the tools prose) never does: a data segment
//! spelling `<|im_end|>` is that text, in ordinary tokens. Concatenating the
//! segments gives the reference's `render_string`, and tokenizing each gives
//! its `render_tokens`.
//!
//! The request is read as the reference reads Python values parsed by
//! `json.loads`: Python truthiness, `str.strip()`, `json.dumps(...,
//! ensure_ascii=False)` for what is not a string (tool definitions in the
//! client's own key order), and `str()` of a tool-call id. Inputs outside the
//! domain where this agrees with Python are refused rather than rendered
//! differently: an id that is an array or object (Python would match on its
//! `repr`), a lone surrogate, and nesting the crate's JSON parser refuses.
//! Images, video and audio are refused ([`ChatError::UnsupportedContent`]):
//! the model is served text only.
//!
//! # A continued message
//!
//! The reference closes every message and has no way to leave one open;
//! [`EncodeOptions::continue_final_message`] adds it. The prompt then ends
//! inside the last message, an answer cut off partway, whose texts are
//! written after the generation header exactly as they are given, outer
//! whitespace included, and nothing after them:
//!
//! - `<|im_start|>assistant\n<think>{reasoning}` when the reasoning is
//!   continued (the message then has no content, and the effort reasons);
//! - `<|im_start|>assistant\n<think>{reasoning}</think>{content}` when the
//!   content is.
//!
//! So it is the prompt that asked for the answer and what the model wrote
//! after it, wherever [`super::OutputParser::resumes_exactly`] says so. Every
//! earlier message renders as it does without the option. A message with tool
//! calls is refused.
//!
//! # An unfinished call
//!
//! [`encode_unfinished`] ends the prompt inside the last message too, after its
//! content and its calls, in the raw text of what the model had begun next:
//!
//! - `<|im_start|>assistant\n<think>{reasoning}</think>{content}{calls}{raw}`
//!
//! with the texts exactly as they are given and each call as any other message's. Of
//! `raw`, only the `<tool_call>` that [`super::output::call_start`] finds is
//! scaffolding.

use std::borrow::Cow;
use std::collections::HashMap;
use std::ops::Range;

use eidola_common::engine_protocol::ContinueField;

use crate::args::ToolSchemas;
use crate::error::ChatError;
use crate::json::{self, Json, py_float_repr};
use crate::prompt::ChatInput;
use crate::pysem::{is_py_space, py_strip};
use crate::replay::{Codec, Given, MarksOf, Piece, Pieces, TurnLengths};

use super::output::call_start;
use super::tokenizer::Qwen4Tokenizer;
use super::{IM_END, IM_START, THINK_END, THINK_START, TOOL_CALL_END, TOOL_CALL_START};

/// A reasoning-effort level the model was trained with.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ReasoningEffort {
    XHigh,
    High,
    Low,
    /// No reasoning: the generation prompt closes the think block.
    Off,
}

impl ReasoningEffort {
    /// The level the reference accepts by this name (`xhigh`, `high`, `low`,
    /// `off`).
    pub fn level(name: &str) -> Option<ReasoningEffort> {
        Some(match name {
            "xhigh" => ReasoningEffort::XHigh,
            "high" => ReasoningEffort::High,
            "low" => ReasoningEffort::Low,
            "off" => ReasoningEffort::Off,
            _ => return None,
        })
    }

    pub fn name(self) -> &'static str {
        match self {
            ReasoningEffort::XHigh => "xhigh",
            ReasoningEffort::High => "high",
            ReasoningEffort::Low => "low",
            ReasoningEffort::Off => "off",
        }
    }

    /// Whether the generation prompt leaves the think block open.
    pub fn thinks(self) -> bool {
        self != ReasoningEffort::Off
    }
}

/// The reference's keyword arguments, and the field a continuation ends in.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct EncodeOptions {
    /// Append `<|im_start|>assistant\n<think>` (and `</think>` when the
    /// effective effort is off).
    pub add_generation_prompt: bool,
    pub enable_thinking: Option<bool>,
    pub reasoning_effort: Option<ReasoningEffort>,
    /// `None` is `true`: every past assistant turn keeps its reasoning.
    /// `false` empties the reasoning of assistant turns before the last user
    /// message.
    pub preserve_thinking: Option<bool>,
    /// End the prompt inside this field of the last message, its texts as they
    /// are given (module docs, A continued message). No generation prompt is
    /// appended.
    pub continue_final_message: Option<ContinueField>,
}

impl EncodeOptions {
    /// The options of a serving request: a generation prompt, and the
    /// request's `enable_thinking`, `reasoning_effort` and
    /// `preserve_thinking` values (absent or `null` for `None`).
    pub fn from_request(
        enable_thinking: Option<&Json>,
        reasoning_effort: Option<&Json>,
        preserve_thinking: Option<&Json>,
    ) -> Result<EncodeOptions, ChatError> {
        let flag = |value: Option<&Json>, name: &str| match value {
            None | Some(Json::Null) => Ok(None),
            Some(Json::Bool(b)) => Ok(Some(*b)),
            Some(_) => Err(ChatError::InvalidInput(format!(
                "{name} must be true, false or null"
            ))),
        };
        let reasoning_effort = match reasoning_effort {
            None | Some(Json::Null) => None,
            Some(value) => Some(value.as_str().and_then(ReasoningEffort::level).ok_or_else(
                || {
                    ChatError::InvalidInput(
                        "reasoning_effort must be one of xhigh, high, low, off".into(),
                    )
                },
            )?),
        };
        let options = EncodeOptions {
            add_generation_prompt: true,
            enable_thinking: flag(enable_thinking, "enable_thinking")?,
            reasoning_effort,
            preserve_thinking: flag(preserve_thinking, "preserve_thinking")?,
            continue_final_message: None,
        };
        options.effort()?;
        Ok(options)
    }

    /// `normalize_thinking_controls`: the effort the prompt is rendered with.
    /// `enable_thinking: false` with an effort other than `off`, and
    /// `enable_thinking: true` with `off`, conflict.
    pub fn effort(&self) -> Result<ReasoningEffort, ChatError> {
        use ReasoningEffort::*;
        match (self.enable_thinking, self.reasoning_effort) {
            (None | Some(true), None) => Ok(High),
            (Some(false), None | Some(Off)) => Ok(Off),
            (None, Some(effort)) => Ok(effort),
            (Some(true), Some(effort)) if effort != Off => Ok(effort),
            _ => Err(ChatError::InvalidInput(
                "enable_thinking conflicts with reasoning_effort".into(),
            )),
        }
    }
}

/// One segment of a rendered prompt.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Segment {
    /// Its bytes in [`Qwen4Prompt::text`].
    pub range: Range<usize>,
    /// Scaffolding, which may spell special tokens; data never does.
    pub scaffolding: bool,
}

/// A prompt's ids and its generated spans in them
/// ([`Qwen4Tokenizer::encode_prompt_spans`]).
pub type SpannedIds = (Vec<u32>, Vec<Range<u32>>);

/// A rendered prompt: its text and segments.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Qwen4Prompt {
    text: String,
    segments: Vec<Segment>,
    effort: ReasoningEffort,
    /// Per assistant turn, the segments the model generated ([`Qwen4Prompt::generated`]).
    generated: Vec<Range<usize>>,
    /// Where the raw text of an unfinished call starts ([`encode_unfinished`]).
    unfinished: Option<usize>,
}

impl Qwen4Prompt {
    /// The reference's `render_string`.
    pub fn text(&self) -> &str {
        &self.text
    }

    /// The segments, in order, covering the text; none is empty.
    pub fn segments(&self) -> &[Segment] {
        &self.segments
    }

    /// The effective reasoning effort it was rendered with.
    pub fn effort(&self) -> ReasoningEffort {
        self.effort
    }

    /// Per earlier assistant turn, the range of [`Qwen4Prompt::segments`] its model
    /// generated after the template's generation prompt, through its closing
    /// `<|im_end|>`, or for a continued message through the prompt's end: from its
    /// reasoning on when the effort thinks, from its content on when it is off (that
    /// generation prompt closes the reasoning itself).
    pub fn generated(&self) -> &[Range<usize>] {
        &self.generated
    }

    /// The range of an unfinished call's raw text, with which the prompt then ends.
    fn raw(&self) -> Option<Range<usize>> {
        self.unfinished.map(|from| from..self.text.len())
    }

    fn push(&mut self, text: &str, scaffolding: bool) {
        if text.is_empty() {
            return;
        }
        let start = self.text.len();
        self.text.push_str(text);
        self.segments.push(Segment {
            range: start..self.text.len(),
            scaffolding,
        });
    }

    fn scaffolding(&mut self, text: &str) {
        self.push(text, true);
    }

    fn data(&mut self, text: &str) {
        self.push(text, false);
    }
}

impl Qwen4Tokenizer {
    /// The reference's `to_tokens`: each segment tokenized on its own, with
    /// special tokens recognised only in scaffolding. `None` as soon as the
    /// prompt is known to need at least `limit` ids.
    pub fn encode_prompt(
        &self,
        prompt: &Qwen4Prompt,
        limit: usize,
    ) -> Result<Option<Vec<u32>>, ChatError> {
        let mut out = Vec::new();
        if limit == 0 {
            return Ok(None);
        }
        for segment in &prompt.segments {
            let text = &prompt.text[segment.range.clone()];
            let more = if segment.scaffolding {
                self.encode_with_specials_into(text, &mut out, limit)?
            } else {
                self.encode_ordinary_into(text, &mut out, limit)?
            };
            if !more {
                return Ok(None);
            }
        }
        Ok(Some(out))
    }

    /// [`Qwen4Tokenizer::encode_prompt`] and the token ranges of the prompt's generated
    /// segments ([`Qwen4Prompt::generated`]), ascending, disjoint and non-empty: what the
    /// engine runs serially in a prompt it otherwise chunks.
    pub fn encode_prompt_spans(
        &self,
        prompt: &Qwen4Prompt,
        limit: usize,
    ) -> Result<Option<SpannedIds>, ChatError> {
        self.encode_prompt_as_sampled(prompt, &[], limit)
    }

    /// [`Qwen4Tokenizer::encode_prompt_spans`], the texts of each of the prompt's
    /// assistant messages encoded as they were sampled where `turns` has their lengths
    /// ([`crate::replay`]): one entry per assistant message, in order.
    pub fn encode_prompt_as_sampled(
        &self,
        prompt: &Qwen4Prompt,
        turns: &[TurnLengths],
        limit: usize,
    ) -> Result<Option<SpannedIds>, ChatError> {
        let mut out = Vec::new();
        if limit == 0 {
            return Ok(None);
        }
        if let Some(given) = Given::new(&self.replay_marks().0, turns, prompt.raw()) {
            let Some(at) = self.encode_given(prompt, given, &mut out, limit)? else {
                return Ok(None);
            };
            let spans = generated_spans(prompt, &at);
            return Ok(Some((out, spans)));
        }
        // Token offset at each segment's start, and at the end.
        let mut at = Vec::with_capacity(prompt.segments.len() + 1);
        for segment in &prompt.segments {
            at.push(out.len() as u32);
            let text = &prompt.text[segment.range.clone()];
            let more = if segment.scaffolding {
                self.encode_with_specials_into(text, &mut out, limit)?
            } else {
                self.encode_ordinary_into(text, &mut out, limit)?
            };
            if !more {
                return Ok(None);
            }
        }
        at.push(out.len() as u32);
        let spans = generated_spans(prompt, &at);
        Ok(Some((out, spans)))
    }

    /// Encodes `prompt` onto `out` with the runs `given` has the sampled ids of as
    /// those. Returns the token offset each segment starts at, and the end's; for one
    /// that starts inside a run, the run's (a generated span starts and ends at a
    /// control token, or ends with the prompt). `None` at `limit`.
    fn encode_given(
        &self,
        prompt: &Qwen4Prompt,
        mut given: Given<'_>,
        out: &mut Vec<u32>,
        limit: usize,
    ) -> Result<Option<Vec<u32>>, ChatError> {
        // A run's text, from the first of its parts to the last. Each part is encoded
        // by itself: a segment's.
        let mut run: Vec<Range<usize>> = Vec::new();
        let flush = |run: &mut Vec<Range<usize>>, given: &mut Given<'_>, out: &mut Vec<u32>| {
            let (Some(first), Some(last)) = (run.first(), run.last()) else {
                return Ok(true);
            };
            let text = &prompt.text[first.start..last.end];
            let before = out.len();
            // No more than `limit` ids are held, whatever the lengths say.
            let push = |id| {
                if out.len() < limit {
                    out.push(id);
                }
            };
            let at = first.start..last.end;
            if !given.run(text, at, |piece| self.base_token(piece), push) {
                out.truncate(before);
                for part in run.iter() {
                    if !self.encode_ordinary_into(&prompt.text[part.clone()], out, limit)? {
                        return Ok(false);
                    }
                }
            }
            run.clear();
            Ok::<bool, ChatError>(out.len() < limit)
        };
        let mut at = Vec::with_capacity(prompt.segments.len() + 1);
        // Where the next piece starts in the prompt's text.
        let mut from = 0;
        for segment in &prompt.segments {
            at.push(out.len() as u32);
            for piece in self.segment_pieces(prompt, segment) {
                match piece {
                    Piece::Run(range) => {
                        from = range.end;
                        run.push(range);
                    }
                    Piece::Added(id) => {
                        if !flush(&mut run, &mut given, out)? {
                            return Ok(None);
                        }
                        let name = self.token_bytes(id).map_or(0, <[u8]>::len);
                        given.added(id, from..from + name);
                        from += name;
                        out.push(id);
                        if out.len() >= limit {
                            return Ok(None);
                        }
                    }
                }
            }
        }
        if !flush(&mut run, &mut given, out)? {
            return Ok(None);
        }
        at.push(out.len() as u32);
        Ok(Some(at))
    }

    /// A segment's pieces, their runs as ranges of the prompt's text.
    fn segment_pieces(&self, prompt: &Qwen4Prompt, segment: &Segment) -> Vec<Piece> {
        if !segment.scaffolding {
            return vec![Piece::Run(segment.range.clone())];
        }
        let start = segment.range.start;
        let mut pieces = Vec::new();
        self.split_specials(&prompt.text[segment.range.clone()], |piece| {
            pieces.push(match piece {
                Piece::Run(range) => Piece::Run(start + range.start..start + range.end),
                added => added,
            });
        });
        pieces
    }
}

/// The token ranges of the segments the model generated, from the token offset each
/// segment starts at.
fn generated_spans(prompt: &Qwen4Prompt, at: &[u32]) -> Vec<Range<u32>> {
    let mut spans: Vec<Range<u32>> = Vec::new();
    for g in &prompt.generated {
        let span = at[g.start]..at[g.end];
        if span.is_empty() {
            continue;
        }
        match spans.last_mut() {
            Some(last) if last.end == span.start => last.end = span.end,
            _ => spans.push(span),
        }
    }
    spans
}

impl Codec for Qwen4Tokenizer {
    type Prompt = Qwen4Prompt;

    fn pieces(&self, prompt: &Qwen4Prompt) -> Result<Pieces, ChatError> {
        let mut pieces: Vec<Piece> = Vec::new();
        for segment in &prompt.segments {
            for piece in self.segment_pieces(prompt, segment) {
                match (pieces.last_mut(), piece) {
                    (Some(Piece::Run(last)), Piece::Run(next)) => last.end = next.end,
                    (_, piece) => pieces.push(piece),
                }
            }
        }
        Ok(Pieces(pieces))
    }

    fn encode_run(&self, prompt: &Qwen4Prompt, range: Range<usize>) -> Result<Vec<u32>, ChatError> {
        let mut out = Vec::new();
        let first = prompt
            .segments
            .partition_point(|segment| segment.range.end <= range.start);
        for segment in &prompt.segments[first..] {
            let part = segment.range.start.max(range.start)..segment.range.end.min(range.end);
            if part.is_empty() {
                break;
            }
            self.encode_ordinary_into(&prompt.text[part], &mut out, usize::MAX)?;
        }
        Ok(out)
    }

    fn ordinary_token(&self, bytes: &[u8]) -> Option<u32> {
        self.base_token(bytes)
    }

    fn token(&self, id: u32) -> Option<(&[u8], bool)> {
        Some((self.token_bytes(id)?, self.is_special(id)))
    }

    fn text(prompt: &Qwen4Prompt) -> &str {
        &prompt.text
    }

    fn unfinished(prompt: &Qwen4Prompt) -> Option<usize> {
        prompt.unfinished
    }

    fn marks(&self) -> &MarksOf {
        self.replay_marks()
    }
}

fn invalid(message: impl Into<String>) -> ChatError {
    ChatError::InvalidInput(message.into())
}

/// Python truthiness of a JSON value.
fn truthy(value: &Json) -> bool {
    match value {
        Json::Null => false,
        Json::Bool(b) => *b,
        Json::Int(i) => i.digits != "0",
        Json::Float(f) => *f != 0.0,
        Json::Str(s) => !s.is_empty(),
        Json::Array(items) => !items.is_empty(),
        Json::Object(members) => !members.is_empty(),
    }
}

/// `json.dumps(value, ensure_ascii=False)`, or the string itself
/// (`_as_text`).
fn as_text(value: &Json) -> String {
    match value {
        Json::Str(s) => s.clone(),
        other => json::dumps_default(other),
    }
}

/// Python's `str()` of a tool-call id; arrays and objects are refused.
fn id_key(value: &Json) -> Result<Cow<'_, str>, ChatError> {
    Ok(match value {
        Json::Str(s) => Cow::Borrowed(s),
        Json::Null => "None".into(),
        Json::Bool(true) => "True".into(),
        Json::Bool(false) => "False".into(),
        Json::Int(i) => Cow::Owned(i.to_string()),
        Json::Float(f) => Cow::Owned(py_float_repr(*f)),
        Json::Array(_) | Json::Object(_) => {
            return Err(invalid("a tool-call id must not be an array or object"));
        }
    })
}

/// A message after `normalize_messages`, borrowing the request.
struct Message<'a> {
    /// `system` (also for `developer`), `user`, `assistant` or `tool`.
    role: &'a str,
    object: &'a Json,
    /// `reasoning_content`, or its `reasoning` alias; `Some(Json::Null)`
    /// stands for the emptied reasoning of `preserve_thinking: false`.
    reasoning: Option<&'a Json>,
}

const EMPTY_REASONING: Json = Json::Null;

impl<'a> Message<'a> {
    fn get(&self, key: &str) -> Option<&'a Json> {
        self.object.get(key)
    }
}

fn normalize_messages<'a>(
    messages: &'a Json,
    preserve_thinking: bool,
) -> Result<Vec<Message<'a>>, ChatError> {
    let Some(items) = messages.as_array() else {
        return Err(invalid("messages must be an array"));
    };
    let mut out = Vec::with_capacity(items.len());
    for (i, object) in items.iter().enumerate() {
        if object.as_object().is_none() {
            return Err(invalid(format!("messages[{i}] must be an object")));
        }
        let role = match object.get("role").and_then(Json::as_str) {
            Some("developer") => "system",
            Some(role @ ("system" | "user" | "assistant" | "tool")) => role,
            _ => return Err(invalid(format!("messages[{i}].role is not supported"))),
        };
        let reasoning = match object.get("reasoning_content") {
            Some(value) => Some(value),
            None => object.get("reasoning"),
        };
        out.push(Message {
            role,
            object,
            reasoning,
        });
    }
    if !preserve_thinking {
        // With no user message, every turn keeps its reasoning.
        if let Some(last_user) = out.iter().rposition(|m| m.role == "user") {
            for m in &mut out[..last_user] {
                if m.role == "assistant" {
                    m.reasoning = Some(&EMPTY_REASONING);
                }
            }
        }
    }
    reorder_tool_results(out)
}

/// `_tool_call_id_index`: each id's 1-based position among the calls (every
/// entry counts; the first of a repeated id wins).
fn tool_call_id_index(
    tool_calls: Option<&Json>,
) -> Result<HashMap<Cow<'_, str>, usize>, ChatError> {
    let Some(calls) = tool_calls.and_then(Json::as_array) else {
        return Ok(HashMap::new());
    };
    let mut index = HashMap::with_capacity(calls.len());
    for (position, call) in calls.iter().enumerate() {
        if call.as_object().is_none() {
            continue;
        }
        let Some(id) = call.get("id").filter(|id| **id != Json::Null) else {
            continue;
        };
        index.entry(id_key(id)?).or_insert(position + 1);
    }
    Ok(index)
}

/// `_reorder_tool_results`: each run of tool messages, when every one names
/// a call of the latest assistant message by `tool_call_id` (or `id`), is put
/// in the order of those calls (stably).
fn reorder_tool_results(messages: Vec<Message<'_>>) -> Result<Vec<Message<'_>>, ChatError> {
    let mut out = Vec::with_capacity(messages.len());
    let mut index = HashMap::new();
    let mut messages = messages.into_iter().peekable();
    while let Some(m) = messages.next() {
        match m.role {
            "assistant" => {
                index = tool_call_id_index(m.get("tool_calls"))?;
                out.push(m);
            }
            "tool" => {
                let mut run = vec![m];
                while let Some(next) = messages.next_if(|m| m.role == "tool") {
                    run.push(next);
                }
                let mut keyed = Vec::with_capacity(run.len());
                let mut resolved = true;
                for m in &run {
                    let id = match m.object.get("tool_call_id") {
                        Some(id) => Some(id),
                        None => m.get("id"),
                    };
                    let position = match id.filter(|id| **id != Json::Null) {
                        Some(id) => index.get(&id_key(id)?).copied(),
                        None => None,
                    };
                    resolved &= position.is_some();
                    keyed.push(position.unwrap_or(0));
                }
                if resolved {
                    let mut order: Vec<usize> = (0..run.len()).collect();
                    order.sort_by_key(|&i| keyed[i]);
                    let mut run: Vec<Option<Message<'_>>> = run.into_iter().map(Some).collect();
                    out.extend(order.into_iter().map(|i| run[i].take().expect("once")));
                } else {
                    out.extend(run);
                }
            }
            _ => out.push(m),
        }
    }
    Ok(out)
}

/// `_normalize_tools`: each tool as `{"type": "function", "function": …}`,
/// a tool already of that shape as the client sent it.
pub fn normalize_tools(tools: Option<&Json>) -> Result<Vec<Json>, ChatError> {
    let Some(tools) = tools.filter(|t| truthy(t)) else {
        return Ok(Vec::new());
    };
    let Some(items) = tools.as_array() else {
        return Err(invalid("tools must be an array"));
    };
    let wrap = |function: &Json| {
        Json::Object(vec![
            ("type".into(), Json::Str("function".into())),
            ("function".into(), function.clone()),
        ])
    };
    items
        .iter()
        .enumerate()
        .map(|(i, tool)| {
            if tool.as_object().is_none() {
                return Err(invalid(format!("tools[{i}] must be an object")));
            }
            Ok(match tool.get("function") {
                Some(_) if tool.get("type").and_then(Json::as_str) == Some("function") => {
                    tool.clone()
                }
                Some(function) => wrap(function),
                None => wrap(tool),
            })
        })
        .collect()
}

/// The request's tools indexed for typing tool-call arguments, after the
/// encoder's normalization (a bare function schema is a tool too).
pub fn tool_schemas(tools: Option<&Json>) -> Result<ToolSchemas, ChatError> {
    Ok(ToolSchemas::from_tools(&Json::Array(normalize_tools(
        tools,
    )?)))
}

/// Renders a conversation as the reference's `encode` does; a continuation ends inside
/// the last message (module docs).
pub fn encode(input: &ChatInput, options: &EncodeOptions) -> Result<Qwen4Prompt, ChatError> {
    encode_ending(input, options, None)
}

/// Renders a conversation whose last message, an assistant's, goes on with the raw text of
/// an unfinished call (module docs). `options` continue no field.
pub fn encode_unfinished(
    input: &ChatInput,
    options: &EncodeOptions,
    raw: &str,
) -> Result<Qwen4Prompt, ChatError> {
    if options.continue_final_message.is_some() {
        return Err(invalid("a field and an unfinished call are both continued"));
    }
    encode_ending(input, options, Some(raw))
}

fn encode_ending(
    input: &ChatInput,
    options: &EncodeOptions,
    raw: Option<&str>,
) -> Result<Qwen4Prompt, ChatError> {
    let effort = options.effort()?;
    let messages = normalize_messages(&input.messages, options.preserve_thinking != Some(false))?;
    let tools = normalize_tools(input.tools.as_ref())?;
    let continued = match (options.continue_final_message, raw) {
        (None, None) => None,
        (Some(field), _) => Some(ContinuedMessage::of(&messages, field, effort)?),
        (None, Some(_)) => Some(ContinuedMessage::with_calls(&messages)?),
    };
    let closed = messages.len() - usize::from(continued.is_some());
    let mut prompt = Qwen4Prompt {
        text: String::new(),
        segments: Vec::new(),
        effort,
        generated: Vec::new(),
        unfinished: None,
    };

    // The effort's system turn comes first, and carries the tools.
    let effort_text = format!("Reasoning effort is set to {}.", effort.name());
    prompt.scaffolding(&format!("{IM_START}system\n"));
    prompt.data(&effort_text);
    if !tools.is_empty() {
        prompt.scaffolding("\n\n");
        render_tools(&mut prompt, &tools);
    }
    prompt.scaffolding(&format!("{IM_END}\n"));

    for (i, m) in messages[..closed].iter().enumerate() {
        let at = format!("messages[{i}]");
        match m.role {
            "system" | "user" => {
                prompt.scaffolding(&format!("{IM_START}{}\n", m.role));
                for part in content_parts(m.get("content"), &at)? {
                    prompt.data(&part);
                }
                prompt.scaffolding(&format!("{IM_END}\n"));
            }
            "tool" => {
                prompt.scaffolding(&format!("{IM_START}tool\n"));
                for part in content_parts(m.get("content"), &at)? {
                    prompt.data(&part);
                }
                prompt.scaffolding(&format!("\n{IM_END}\n"));
            }
            _ => render_assistant(&mut prompt, m, &at, effort.thinks())?,
        }
    }

    if let Some(message) = continued {
        message.render(&mut prompt, effort.thinks(), raw);
    } else if options.add_generation_prompt {
        prompt.scaffolding(&format!("{IM_START}assistant\n"));
        prompt.scaffolding(THINK_START);
        if effort == ReasoningEffort::Off {
            prompt.scaffolding(THINK_END);
        }
    }
    Ok(prompt)
}

fn render_tools(prompt: &mut Qwen4Prompt, tools: &[Json]) {
    prompt.scaffolding(concat!(
        "# Tools\n\n",
        "You may call one or more functions to assist with the user query.\n\n",
        "You are provided with function signatures within <tools></tools> XML tags:\n",
        "<tools>\n",
    ));
    for tool in tools {
        prompt.data(&json::dumps_default(tool));
        prompt.scaffolding("\n");
    }
    prompt.scaffolding("</tools>\n\nIf you choose to call a function, use exactly this format:\n");
    prompt.scaffolding(&format!("{TOOL_CALL_START}\n"));
    prompt.data(concat!(
        "<function={function-name}>\n",
        "<parameter={parameter-name}>\n",
        "{parameter-value}\n",
        "</parameter>\n",
        "</function>\n",
    ));
    prompt.scaffolding(TOOL_CALL_END);
}

/// `_render_content`: the data segments of a message's content (text only).
fn content_parts(content: Option<&Json>, at: &str) -> Result<Vec<String>, ChatError> {
    let at = format!("{at}.content");
    Ok(match content {
        None | Some(Json::Null) => Vec::new(),
        Some(Json::Str(s)) => vec![s.clone()],
        Some(Json::Array(parts)) => {
            let mut out = Vec::with_capacity(parts.len());
            for (i, part) in parts.iter().enumerate() {
                match part {
                    Json::Str(s) => out.push(s.clone()),
                    Json::Object(_) => match part.get("type") {
                        Some(Json::Str(t)) if t == "text" => match part.get("text") {
                            None => {}
                            Some(text) if !truthy(text) => {}
                            Some(Json::Str(text)) => out.push(text.clone()),
                            Some(_) => {
                                return Err(invalid(format!("{at}[{i}].text must be a string")));
                            }
                        },
                        Some(Json::Str(t))
                            if matches!(
                                t.as_str(),
                                "image"
                                    | "image_url"
                                    | "video"
                                    | "video_url"
                                    | "audio"
                                    | "audio_url"
                            ) =>
                        {
                            return Err(ChatError::UnsupportedContent(format!(
                                "{at}[{i}] is {t}; the model is served text only"
                            )));
                        }
                        _ => return Err(invalid(format!("{at}[{i}] has an unsupported type"))),
                    },
                    _ => return Err(invalid(format!("{at}[{i}] must be a string or an object"))),
                }
            }
            out
        }
        Some(other) => vec![as_text(other)],
    })
}

/// `_reasoning_to_text`, before stripping.
fn reasoning_text(reasoning: Option<&Json>, at: &str) -> Result<String, ChatError> {
    Ok(match reasoning {
        None | Some(Json::Null) => String::new(),
        Some(Json::Str(s)) => s.clone(),
        Some(Json::Array(parts)) => {
            let mut out = String::new();
            for part in parts {
                match part {
                    Json::Str(s) => out.push_str(s),
                    Json::Object(_)
                        if matches!(part.get("type"), None | Some(Json::Null))
                            || part.get("type").and_then(Json::as_str) == Some("text") =>
                    {
                        match part.get("text") {
                            None => {}
                            Some(Json::Str(s)) => out.push_str(s),
                            Some(_) => {
                                return Err(invalid(format!(
                                    "{at}.reasoning_content text parts must hold strings"
                                )));
                            }
                        }
                    }
                    other => out.push_str(&json::dumps_default(other)),
                }
            }
            out
        }
        Some(other) => json::dumps_default(other),
    })
}

/// The message a continuation ends the prompt in.
struct ContinuedMessage {
    reasoning: String,
    /// `None` where the reasoning is what is continued.
    content: Option<Vec<String>>,
    /// The bodies of its calls, which only an unfinished one follows.
    calls: Vec<String>,
}

impl ContinuedMessage {
    /// The last of `messages`, for an unfinished call to follow.
    fn with_calls(messages: &[Message<'_>]) -> Result<ContinuedMessage, ChatError> {
        let Some(m) = messages.last().filter(|m| m.role == "assistant") else {
            return Err(invalid("an unfinished call follows an assistant's message"));
        };
        let at = format!("messages[{}]", messages.len() - 1);
        Ok(ContinuedMessage {
            reasoning: reasoning_text(m.reasoning, &at)?,
            content: Some(content_parts(m.get("content"), &at)?),
            calls: call_bodies(m, &at)?,
        })
    }

    /// The last of `messages`, where a generation under `effort` cut off in `field` could
    /// have left it.
    fn of(
        messages: &[Message<'_>],
        field: ContinueField,
        effort: ReasoningEffort,
    ) -> Result<ContinuedMessage, ChatError> {
        let refuse = |why: &str| Err(invalid(format!("continue_final_message: {why}")));
        let Some(m) = messages.last().filter(|m| m.role == "assistant") else {
            return refuse("the last message must be an assistant's");
        };
        if m.get("tool_calls").is_some_and(truthy) {
            return refuse("a message with tool calls is not continued");
        }
        let at = format!("messages[{}]", messages.len() - 1);
        let reasoning = reasoning_text(m.reasoning, &at)?;
        let content = content_parts(m.get("content"), &at)?;
        let content = match field {
            ContinueField::Content => Some(content),
            ContinueField::ReasoningContent => {
                if !effort.thinks() || content.iter().any(|part| !part.is_empty()) {
                    return refuse(
                        "continuing the reasoning needs an effort that reasons and no content",
                    );
                }
                None
            }
        };
        Ok(ContinuedMessage {
            reasoning,
            content,
            calls: Vec::new(),
        })
    }

    fn render(&self, prompt: &mut Qwen4Prompt, thinks: bool, raw: Option<&str>) {
        prompt.scaffolding(&format!("{IM_START}assistant\n"));
        prompt.scaffolding(THINK_START);
        let mut from = prompt.segments.len();
        prompt.data(&self.reasoning);
        if let Some(content) = &self.content {
            prompt.scaffolding(THINK_END);
            if !thinks {
                from = prompt.segments.len();
            }
            for part in content {
                prompt.data(part);
            }
        }
        render_calls(prompt, &self.calls);
        if let Some(raw) = raw {
            prompt.unfinished = Some(prompt.text.len());
            let tag = call_start(raw).unwrap_or(0..0);
            prompt.data(&raw[..tag.start]);
            prompt.scaffolding(&raw[tag.clone()]);
            prompt.data(&raw[tag.end..]);
        }
        prompt.generated.push(from..prompt.segments.len());
    }
}

fn render_assistant(
    prompt: &mut Qwen4Prompt,
    m: &Message<'_>,
    at: &str,
    thinks: bool,
) -> Result<(), ChatError> {
    prompt.scaffolding(&format!("{IM_START}assistant\n"));
    let mut content = content_parts(m.get("content"), at)?;
    // Strip the content's outer whitespace, across parts that strip empty.
    for part in content.iter_mut().filter(|p| !p.is_empty()) {
        *part = part.trim_start_matches(is_py_space).to_string();
        if !part.is_empty() {
            break;
        }
    }
    for part in content.iter_mut().rev().filter(|p| !p.is_empty()) {
        *part = part.trim_end_matches(is_py_space).to_string();
        if !part.is_empty() {
            break;
        }
    }
    let reasoning = reasoning_text(m.reasoning, at)?;
    let bodies = call_bodies(m, at)?;

    prompt.scaffolding(THINK_START);
    let thought = prompt.segments.len();
    prompt.data(py_strip(&reasoning));
    prompt.scaffolding(THINK_END);
    let from = if thinks {
        thought
    } else {
        prompt.segments.len()
    };
    for part in &content {
        prompt.data(part);
    }
    render_calls(prompt, &bodies);
    prompt.scaffolding(IM_END);
    prompt.generated.push(from..prompt.segments.len());
    prompt.scaffolding("\n");
    Ok(())
}

/// The bodies of a message's calls, in order.
fn call_bodies(m: &Message<'_>, at: &str) -> Result<Vec<String>, ChatError> {
    let calls = match m.get("tool_calls") {
        Some(calls) if truthy(calls) => match calls.as_array() {
            Some(calls) => calls,
            None => return Err(invalid(format!("{at}.tool_calls must be an array"))),
        },
        _ => &[],
    };
    (calls.iter().enumerate())
        .map(|(i, call)| tool_call_body(call, &format!("{at}.tool_calls[{i}]")))
        .collect()
}

fn render_calls(prompt: &mut Qwen4Prompt, bodies: &[String]) {
    for body in bodies {
        prompt.scaffolding(&format!("{TOOL_CALL_START}\n"));
        prompt.data(body);
        prompt.scaffolding(TOOL_CALL_END);
    }
}

/// Whether a prompt writes the call of `arguments` to `name` as `raw` and the tag that
/// closes it. It is held against `raw` as it is written: a call can be nearly all of an
/// answer, and what reading one may hold is reserved.
pub(super) fn written_as(name: &str, arguments: &str, raw: &[u8]) -> bool {
    let mut left = raw
        .strip_prefix(TOOL_CALL_START.as_bytes())
        .and_then(|left| left.strip_prefix(b"\n"));
    let pairs = decoded_arguments(arguments, "call");
    pairs.is_ok_and(|pairs| {
        write_call(name, &pairs, |piece| {
            left = left.and_then(|left| left.strip_prefix(piece.as_bytes()));
        });
        left == Some(b"")
    })
}

/// `_tool_call_segments`' data: `<function=NAME>` and its parameters.
fn tool_call_body(call: &Json, at: &str) -> Result<String, ChatError> {
    if call.as_object().is_none() {
        return Err(invalid(format!("{at} must be an object")));
    }
    let (name, arguments) = match call.get("function") {
        Some(function @ Json::Object(_)) => (function.get("name"), function.get("arguments")),
        _ => (call.get("name"), call.get("arguments")),
    };
    let name = match name {
        None => "",
        Some(Json::Str(name)) => name,
        Some(_) => return Err(invalid(format!("{at} name must be a string"))),
    };
    let mut body = String::new();
    write_call(name, &arguments_pairs(arguments, at)?, |piece| {
        body.push_str(piece);
    });
    Ok(body)
}

/// Gives `write` a call's body, piece by piece.
fn write_call(name: &str, arguments: &[(String, Json)], mut write: impl FnMut(&str)) {
    write("<function=");
    write(name);
    write(">\n");
    for (key, value) in arguments {
        write("<parameter=");
        write(key);
        write(">\n");
        match value {
            Json::Str(text) => write(text),
            value => write(&as_text(value)),
        }
        write("\n</parameter>\n");
    }
    write("</function>\n");
}

/// `_normalize_arguments` (strict): the ordered `(name, value)` pairs.
fn arguments_pairs(arguments: Option<&Json>, at: &str) -> Result<Vec<(String, Json)>, ChatError> {
    match arguments {
        None | Some(Json::Null) => Ok(Vec::new()),
        Some(Json::Str(text)) => decoded_arguments(text, at),
        Some(value) => members(value.clone(), at),
    }
}

/// [`arguments_pairs`] of arguments in their JSON text.
fn decoded_arguments(text: &str, at: &str) -> Result<Vec<(String, Json)>, ChatError> {
    let text = py_strip(text);
    if text.is_empty() {
        return Ok(Vec::new());
    }
    let parsed = json::parse_python_lenient(text)
        .map_err(|e| invalid(format!("{at} arguments are not valid JSON: {e}")))?;
    members(parsed, at)
}

/// The pairs of an object, or of a list of them.
fn members(arguments: Json, at: &str) -> Result<Vec<(String, Json)>, ChatError> {
    match arguments {
        Json::Object(object) => Ok(object),
        Json::Array(items) => {
            let mut out = Vec::new();
            for item in items {
                let Json::Object(object) = item else {
                    return Err(invalid(format!(
                        "{at} argument list entries must be objects"
                    )));
                };
                out.extend(object);
            }
            Ok(out)
        }
        _ => Err(invalid(format!("{at} arguments must be an object"))),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn thinking_controls_follow_the_reference_table() {
        use ReasoningEffort::*;
        let cases: [(
            Option<bool>,
            Option<ReasoningEffort>,
            Option<ReasoningEffort>,
        ); 15] = [
            (None, None, Some(High)),
            (None, Some(Off), Some(Off)),
            (None, Some(Low), Some(Low)),
            (None, Some(High), Some(High)),
            (None, Some(XHigh), Some(XHigh)),
            (Some(false), None, Some(Off)),
            (Some(false), Some(Off), Some(Off)),
            (Some(false), Some(Low), None),
            (Some(false), Some(High), None),
            (Some(false), Some(XHigh), None),
            (Some(true), None, Some(High)),
            (Some(true), Some(Off), None),
            (Some(true), Some(Low), Some(Low)),
            (Some(true), Some(High), Some(High)),
            (Some(true), Some(XHigh), Some(XHigh)),
        ];
        for (enable_thinking, reasoning_effort, expected) in cases {
            let options = EncodeOptions {
                enable_thinking,
                reasoning_effort,
                ..EncodeOptions::default()
            };
            assert_eq!(
                options.effort().ok(),
                expected,
                "{enable_thinking:?} {reasoning_effort:?}"
            );
        }
    }

    #[test]
    fn result_order_uses_first_matching_id_and_keeps_ties_stable() {
        let input = json::parse(
            r#"[
            {"role":"assistant","tool_calls":[{"id":1},{"id":"b"},{"id":"1"}]},
            {"role":"tool","tool_call_id":"b","content":"B"},
            {"role":"tool","id":"1","content":"A1"},
            {"role":"tool","tool_call_id":1,"content":"A2"},
            {"role":"assistant","tool_calls":[{"id":1}]},
            {"role":"tool","tool_call_id":"b","content":"unmatched"},
            {"role":"tool","tool_call_id":1,"content":"matched"}
        ]"#,
        )
        .unwrap();
        let messages = normalize_messages(&input, true).unwrap();
        let results: Vec<_> = messages
            .iter()
            .filter_map(|m| m.get("content").and_then(Json::as_str))
            .collect();
        assert_eq!(results, ["A1", "A2", "B", "unmatched", "matched"]);
    }

    #[test]
    fn python_truthiness() {
        for (text, expected) in [
            ("null", false),
            ("false", false),
            ("0", false),
            ("-0", false),
            ("0.0", false),
            ("-0.0", false),
            ("\"\"", false),
            ("[]", false),
            ("{}", false),
            ("true", true),
            ("1", true),
            ("1e-300", true),
            ("\" \"", true),
            ("[0]", true),
        ] {
            assert_eq!(truthy(&json::parse(text).unwrap()), expected, "{text}");
        }
    }
}
