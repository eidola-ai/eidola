//! Reading Qwen4 output: reasoning, content and tool calls, split at the
//! control tokens' **ids** (`</think>`, `<tool_call>`, `</tool_call>`,
//! `<|im_end|>`), never by re-encoding text, so text that spells a tag is
//! text.
//!
//! [`parse_response_ids`] is the reference's `parse_assistant_response_ids`
//! over a complete body (the generation prompt's `<think>`, or
//! `<think></think>`, and the generated ids): `Err` exactly where the
//! reference raises, and arguments typed as it types them (`json.loads`, else
//! the text). [`OutputParser`] is what serving runs, a streaming reading that
//! agrees with it on every output in the trained form and degrades instead of
//! failing elsewhere:
//!
//! - **Reasoning** is everything before the first `</think>` id when the
//!   prompt left the think block open (an effort other than `off`); with the
//!   effort `off` the output starts in the content.
//! - **Content** is everything after it up to the first `<tool_call>` id.
//! - Each **`<tool_call>` … `</tool_call>`** block is read with the
//!   reference's markup, `\n<function=NAME>\n` then `<parameter=KEY>\nVALUE\n
//!   </parameter>` entries then `</function>\n` (each newline optionally
//!   `\r\n`; `NAME` and `KEY` verbatim). Values are typed by the request's
//!   tool schemas with the crate's rule ([`crate::args`]), which inverts the
//!   prompt's rendering of arguments; the reference applies `json.loads` to
//!   every value instead, which does not.
//! - `<|im_end|>` ends the output; anything after it is ignored.
//!
//! Where the reference would raise or drop text, serving gives the text out
//! as content (the rule of [`crate::tool_call::xml`]): a block that is not a
//! call to a declared tool (bad markup, or an undeclared name), a block left
//! open (cut off, or ended by `<|im_end|>`), and text between or after
//! blocks unless it is only whitespace next to a call. Without tools (or with
//! `tool_choice: "none"`) `<tool_call>` is ordinary content.
//!
//! Every id's text is its bytes (a special token's is its name), each span
//! between control ids read as UTF-8 on its own, as the reference decodes it.
//! Calls are given out whole when their `</tool_call>` arrives; everything
//! else streams as it is decoded. Scanning is linear in the output.
//!
//! A stop sequence, matched by the caller over the ids' bytes, can end the
//! output inside an id, a control token's name included: the bytes before it
//! are text where the parser is ([`OutputParser::push_text_bytes`]), as a
//! parser of decoded text reads a partial tag.
//!
//! An output cut off at its limit can be continued where the texts given out,
//! sent back open-ended
//! ([`EncodeOptions::continue_final_message`](super::EncodeOptions::continue_final_message)),
//! are what was read ([`OutputParser::resumes_exactly`]), and what was given out of
//! any output can be until the parser says that it no longer can
//! ([`OutputParser::is_severed`]). The output of a
//! continued message is read from the field its prompt ends in: by a parser
//! that thinks when that is the reasoning, and by one that does not when it is
//! the content.
//!
//! An output cut off in a call, or between two, is continued from the calls given out
//! and the raw text after them ([`OutputParser::unfinished`]), by a parser that has read
//! that text ([`OutputParser::resume`]). [`call_start`] says where such a text has its
//! control token. A call is given out after a check that it renders back to the ids it
//! was read from; one that does not severs.

use std::ops::Range;

use crate::args::{ToolSchemas, arguments_object};
use crate::error::ChatError;
use crate::json::{self, Json};
use crate::output::{ChatDelta, FinishReason, StopCause, finish_reason};
use crate::pysem::{is_py_space, py_strip};
use crate::tokenizer::Detokenizer;
use crate::tool_call::{CallIdSource, ToolCall};

use super::encoding::written_as;
use super::tokenizer::Qwen4Tokenizer;
use super::{IM_END, THINK_END, THINK_START, TOOL_CALL_END, TOOL_CALL_START};

/// The ids of the protocol's control tokens.
#[derive(Clone, Copy, Debug)]
struct Controls {
    think_start: u32,
    think_end: u32,
    call_start: u32,
    call_end: u32,
    im_end: u32,
}

impl Controls {
    fn of(tokenizer: &Qwen4Tokenizer) -> Result<Controls, ChatError> {
        let id = |tag: &str| {
            let ids = tokenizer.encode_with_specials(tag)?;
            match ids[..] {
                [id] => Ok(id),
                _ => Err(ChatError::InvalidArtifact(format!(
                    "{tag} is not one control token"
                ))),
            }
        };
        Ok(Controls {
            think_start: id(THINK_START)?,
            think_end: id(THINK_END)?,
            call_start: id(TOOL_CALL_START)?,
            call_end: id(TOOL_CALL_END)?,
            im_end: id(IM_END)?,
        })
    }
}

/// A call's markup: its name and `(key, value)` texts.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CallMarkup<'a> {
    pub name: &'a str,
    pub parameters: Vec<(&'a str, &'a str)>,
}

/// `\r?\n` at the start of `text`: what follows it.
fn after_newline(text: &str) -> Option<&str> {
    text.strip_prefix("\r\n")
        .or_else(|| text.strip_prefix('\n'))
}

/// The first `>` at or after `from` that is followed by `\r?\n`: its
/// position and where the text after the newline starts.
fn tag_end(text: &str, from: usize) -> Option<(usize, usize)> {
    let mut at = from;
    while let Some(p) = text[at..].find('>') {
        let gt = at + p;
        if let Some(rest) = after_newline(&text[gt + 1..]) {
            return Some((gt, text.len() - rest.len()));
        }
        at = gt + 1;
    }
    None
}

/// Reads the text between a `<tool_call>` id and its `</tool_call>` id as
/// the reference does: `_TOOLCALL_RE.fullmatch` for the name and body, then
/// `_PARAMETER_RE.finditer` over the body. `None` where the reference raises.
pub fn parse_call_markup(text: &str) -> Option<CallMarkup<'_>> {
    const FUNCTION: &str = "<function=";
    let rest = after_newline(text)?.strip_prefix(FUNCTION)?;
    let name_start = text.len() - rest.len();
    // The body ends where the text's final `</function>\r?\n` starts.
    let body_end = text
        .strip_suffix("</function>\n")
        .map(str::len)
        .or_else(|| text.strip_suffix("</function>\r\n").map(str::len))?;
    // The name is as short as it can be: up to the first `>\r?\n`.
    let (gt, body_start) = tag_end(text, name_start)?;
    if body_start > body_end {
        return None;
    }
    Some(CallMarkup {
        name: &text[name_start..gt],
        parameters: parse_parameters(&text[body_start..body_end]),
    })
}

/// `_PARAMETER_RE.finditer(body)`:
/// `(?:^|\r?\n)<parameter=(.*?)>\r?\n(.*?)\r?\n</parameter>`.
fn parse_parameters(body: &str) -> Vec<(&str, &str)> {
    const OPEN: &str = "<parameter=";
    const CLOSE: &str = "\n</parameter>";
    let mut out = Vec::new();
    let mut from = 0;
    loop {
        // The leftmost start at or after `from`: `<parameter=` at the text's
        // own start, or right after a newline.
        let mut search = from;
        let key_start = loop {
            let Some(p) = body[search..].find(OPEN) else {
                break None;
            };
            let at = search + p;
            if at == 0 || (at > from && body.as_bytes()[at - 1] == b'\n') {
                break Some(at + OPEN.len());
            }
            search = at + 1;
        };
        let Some(key_start) = key_start else {
            break;
        };
        // A match that fails here leaves every later start failing too: its
        // key ends no earlier, so its value starts no earlier.
        let Some((gt, value_start)) = tag_end(body, key_start) else {
            break;
        };
        let Some(close) = body[value_start..].find(CLOSE) else {
            break;
        };
        let close = value_start + close;
        let mut value_end = close;
        if value_end > value_start && body.as_bytes()[value_end - 1] == b'\r' {
            value_end -= 1;
        }
        out.push((&body[key_start..gt], &body[value_start..value_end]));
        from = close + CLOSE.len();
    }
    out
}

/// What the reference's `parse_assistant_response_ids` returns.
#[derive(Clone, Debug, PartialEq)]
pub struct ParsedResponse {
    pub reasoning_content: Option<String>,
    pub content: Option<String>,
    /// `(name, arguments object)` pairs.
    pub tool_calls: Vec<(String, Json)>,
}

/// `json.loads(value)`, else the text.
fn reference_value(raw: &str) -> Json {
    json::parse_python_lenient(raw).unwrap_or_else(|_| Json::Str(raw.to_string()))
}

/// The reference's `parse_assistant_response_ids` over a complete body: the
/// generation prompt's `<think>` (or `<think></think>`) and the generated
/// ids. `Err` where the reference raises: an unclosed think block or tool
/// call, or a block whose markup is not a call.
pub fn parse_response_ids(
    tokenizer: &Qwen4Tokenizer,
    ids: &[u32],
) -> Result<ParsedResponse, ChatError> {
    let c = Controls::of(tokenizer)?;
    let ids = match ids.iter().position(|&id| id == c.im_end) {
        Some(end) => &ids[..end],
        None => ids,
    };
    let invalid = |m: &str| ChatError::InvalidInput(format!("assistant response: {m}"));
    let find = |id: u32, from: usize| ids[from..].iter().position(|&x| x == id).map(|p| from + p);
    let decode = |range: std::ops::Range<usize>| tokenizer.decode(&ids[range]);

    let mut reasoning = None;
    let mut start = 0;
    if ids.first() == Some(&c.think_start) {
        let close = find(c.think_end, 1).ok_or_else(|| invalid("missing </think>"))?;
        reasoning = Some(decode(1..close)?);
        start = close + 1;
    }
    let first = find(c.call_start, start).unwrap_or(ids.len());
    let prefix = decode(start..first)?;
    let mut tool_calls = Vec::new();
    let mut pos = first;
    while pos < ids.len() {
        let close = find(c.call_end, pos + 1).ok_or_else(|| invalid("missing </tool_call>"))?;
        let text = decode(pos + 1..close)?;
        let call = parse_call_markup(&text).ok_or_else(|| invalid("invalid tool-call markup"))?;
        let arguments = arguments_object(
            call.parameters
                .iter()
                .map(|(k, v)| (k.to_string(), reference_value(v))),
        );
        tool_calls.push((call.name.to_string(), arguments));
        pos = find(c.call_start, close + 1).unwrap_or(ids.len());
    }
    Ok(ParsedResponse {
        reasoning_content: reasoning,
        content: (!prefix.is_empty()).then_some(prefix),
        tool_calls,
    })
}

/// Where the raw text of an unfinished call has its one control token: a
/// `<tool_call>` that only whitespace comes before. Any other tag in `raw` is text
/// of the call's, or text that is none, whatever it spells.
pub fn call_start(raw: &str) -> Option<Range<usize>> {
    let at = raw.len() - raw.trim_start_matches(is_py_space).len();
    raw[at..]
        .starts_with(TOOL_CALL_START)
        .then(|| at..at + TOOL_CALL_START.len())
}

/// Where the parser is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum State {
    Reasoning,
    Content,
    /// Inside a `<tool_call>` block.
    Block,
    /// After a block, holding any whitespace that follows it.
    AfterBlock,
}

/// Joins what a later push gave onto `into`.
fn append(into: &mut ChatDelta, next: ChatDelta) {
    into.reasoning_content.push_str(&next.reasoning_content);
    into.content.push_str(&next.content);
    into.tool_calls.extend(next.tool_calls);
}

/// The streaming output parser for one Qwen4 response.
pub struct OutputParser {
    controls: Controls,
    state: State,
    /// Decodes the current span between control ids.
    detok: Detokenizer,
    /// The bytes read since the last call, its `</tool_call>` left out: whitespace, then
    /// the current block with its tag.
    raw: Vec<u8>,
    /// Where the current block's text starts in `raw`, after its tag.
    block: usize,
    /// A control token was read as the current block's text.
    stray: bool,
    /// Text after the last block, not yet known to be content.
    gap: String,
    /// The last block was a call.
    after_call: bool,
    ended: bool,
    tools: Option<ToolSchemas>,
    ids: Box<dyn CallIdSource>,
    calls: usize,
    /// [`OutputParser::is_severed`].
    severed: bool,
    /// Something was read in the current state.
    begun: bool,
    /// The content is empty because the reasoning has just ended, not because the
    /// output has not started.
    opened: bool,
    /// [`OutputParser::unfinished`].
    unfinished: Option<String>,
    /// The output was cut off in the reasoning or the content, with something
    /// read of it.
    whole: bool,
}

impl std::fmt::Debug for OutputParser {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("OutputParser")
            .field("state", &self.state)
            .field("calls", &self.calls)
            .finish_non_exhaustive()
    }
}

impl OutputParser {
    /// A parser for the output of a prompt that leaves the reasoning open when
    /// `thinks`: one rendered with an effort that does
    /// ([`super::ReasoningEffort::thinks`]), unless it continues a message's
    /// content. `tools` are the request's
    /// ([`super::tool_schemas`]), `None` (or empty) when calls are not
    /// parsed.
    pub fn new(
        tokenizer: &Qwen4Tokenizer,
        thinks: bool,
        tools: Option<ToolSchemas>,
        ids: impl CallIdSource + 'static,
    ) -> Result<OutputParser, ChatError> {
        Ok(OutputParser {
            controls: Controls::of(tokenizer)?,
            state: if thinks {
                State::Reasoning
            } else {
                State::Content
            },
            detok: Detokenizer::new(false),
            raw: Vec::new(),
            block: 0,
            stray: false,
            gap: String::new(),
            after_call: false,
            ended: false,
            tools: tools.filter(|t| !t.is_empty()),
            ids: Box::new(ids),
            calls: 0,
            severed: false,
            begun: false,
            opened: false,
            unfinished: None,
            whole: false,
        })
    }

    /// Reads the raw text an earlier output was cut off in ([`Self::unfinished`]), which
    /// this one goes on from, before anything else. Answers what that text gives out by
    /// itself: nothing where it is the beginning of a call. `after_calls` where the turn
    /// already has a call. Its control token is where [`call_start`] says.
    pub fn resume(&mut self, raw: &str, after_calls: bool) -> ChatDelta {
        let mut delta = ChatDelta::default();
        self.opened = true;
        if after_calls {
            self.state = State::AfterBlock;
            self.after_call = true;
        } else {
            self.state = State::Content;
        }
        let mut text = raw;
        if let Some(tag) = call_start(raw) {
            append(
                &mut delta,
                self.push_text_bytes(&raw.as_bytes()[..tag.start]),
            );
            if self.tools.is_some() {
                self.open_block(&mut delta);
            } else {
                // No call is read: the tag is text, and comes back as none.
                self.severed = true;
                append(&mut delta, self.push_text_bytes(TOOL_CALL_START.as_bytes()));
            }
            text = &raw[tag.end..];
        }
        append(&mut delta, self.push_text_bytes(text.as_bytes()));
        delta
    }

    /// Feeds one generated id. An id past the vocabulary is refused
    /// ([`ChatError::UnknownToken`]) and changes nothing.
    pub fn push_token(
        &mut self,
        tokenizer: &Qwen4Tokenizer,
        id: u32,
    ) -> Result<ChatDelta, ChatError> {
        let bytes = tokenizer
            .token_bytes(id)
            .ok_or(ChatError::UnknownToken(id))?;
        let mut delta = ChatDelta::default();
        if self.ended {
            return Ok(delta);
        }
        let c = self.controls;
        match self.state {
            _ if id == c.im_end => {
                self.end_span(&mut delta);
                self.ended = true;
            }
            State::Reasoning if id == c.think_end => {
                self.end_span(&mut delta);
                self.state = State::Content;
                self.begun = false;
                self.opened = true;
            }
            State::Content | State::AfterBlock if id == c.call_start && self.tools.is_some() => {
                self.open_block(&mut delta);
            }
            State::Block if id == c.call_end => {
                self.close_block(&mut delta);
                self.state = State::AfterBlock;
            }
            _ => {
                // In a block it is not given out yet.
                if self.state == State::Block {
                    self.stray |= tokenizer.is_special(id);
                } else {
                    self.severed |= tokenizer.is_special(id);
                }
                self.text(&mut delta, bytes);
            }
        }
        self.severed |= self.detok.is_lossy();
        Ok(delta)
    }

    /// Feeds generated bytes that are not a whole id, read as text where the
    /// parser is: the bytes of the id a stop sequence starts inside that come
    /// before it, a control token's name included (its leading bytes are not
    /// that token, so that text does not come back as what was sampled: the caller
    /// [`Self::sever`]s there).
    pub fn push_text_bytes(&mut self, bytes: &[u8]) -> ChatDelta {
        let mut delta = ChatDelta::default();
        if !self.ended {
            self.text(&mut delta, bytes);
            self.severed |= self.detok.is_lossy();
        }
        delta
    }

    /// Bytes that are text in the current state.
    fn text(&mut self, delta: &mut ChatDelta, bytes: &[u8]) {
        self.begun |= !bytes.is_empty();
        match self.state {
            State::Reasoning => delta.reasoning_content = self.detok.push_bytes(bytes),
            State::Content => delta.content = self.detok.push_bytes(bytes),
            State::AfterBlock => {
                self.raw.extend_from_slice(bytes);
                let text = self.detok.push_bytes(bytes);
                self.after_block_text(delta, &text);
            }
            State::Block => self.raw.extend_from_slice(bytes),
        }
    }

    /// A `<tool_call>` that opens a block.
    fn open_block(&mut self, delta: &mut ChatDelta) {
        self.end_span(delta);
        self.raw.extend_from_slice(TOOL_CALL_START.as_bytes());
        self.block = self.raw.len();
        self.stray = false;
        self.state = State::Block;
    }

    /// Ends the span being decoded: bytes of an unfinished character become
    /// U+FFFD, as the reference's decode of that span has them.
    fn end_span(&mut self, delta: &mut ChatDelta) {
        let tail = self.detok.finish();
        match self.state {
            State::Reasoning => delta.reasoning_content.push_str(&tail),
            State::Content => delta.content.push_str(&tail),
            State::AfterBlock => self.after_block_text(delta, &tail),
            State::Block => {}
        }
    }

    /// Once there is prose, the whole gap is content, including any
    /// whitespace that follows it.
    fn after_block_text(&mut self, delta: &mut ChatDelta, text: &str) {
        if py_strip(text).is_empty() {
            self.gap.push_str(text);
        } else {
            delta.content = std::mem::take(&mut self.gap);
            delta.content.push_str(text);
            self.state = State::Content;
            self.raw.clear();
            // The format writes no text after a call.
            self.severed |= self.after_call;
        }
    }

    /// Give out held whitespace unless it is next to a call.
    fn release_gap(&mut self, delta: &mut ChatDelta, before_call: bool) {
        let gap = std::mem::take(&mut self.gap);
        if !(self.after_call || before_call) {
            delta.content.push_str(&gap);
        }
    }

    fn close_block(&mut self, delta: &mut ChatDelta) {
        let raw = std::mem::take(&mut self.raw);
        let text = String::from_utf8_lossy(&raw[self.block..]).into_owned();
        let schemas = self
            .tools
            .as_ref()
            .expect("blocks are read only with tools");
        let call = parse_call_markup(&text)
            .filter(|call| schemas.contains(call.name))
            .map(|call| {
                let arguments = arguments_object(
                    call.parameters
                        .iter()
                        .map(|(k, v)| (k.to_string(), schemas.convert(call.name, k, v))),
                );
                (call.name.to_string(), json::dumps_default(&arguments))
            });
        self.release_gap(delta, call.is_some());
        // A call comes back as the format writes one of its name and arguments, with
        // nothing before it. A block that is none does not as the text it is given out
        // as: its tags were control tokens.
        self.severed |= self.stray
            || !call
                .as_ref()
                .is_some_and(|(name, arguments)| written_as(name, arguments, &raw));
        match call {
            Some((name, arguments)) => {
                delta.tool_calls.push(ToolCall {
                    index: self.calls,
                    id: self.ids.call_id(self.calls),
                    name,
                    arguments,
                });
                self.calls += 1;
                self.after_call = true;
            }
            None => {
                delta.content.push_str(TOOL_CALL_START);
                delta.content.push_str(&text);
                delta.content.push_str(TOOL_CALL_END);
                self.after_call = false;
            }
        }
    }

    /// Ends the response: flushes what is held and maps the finish reason.
    pub fn finish(&mut self, cause: StopCause) -> (ChatDelta, FinishReason) {
        let mut delta = ChatDelta::default();
        let in_text = matches!(self.state, State::Reasoning | State::Content);
        let cut = cause == StopCause::MaxTokens && !self.ended;
        self.whole = cut && in_text && self.begun;
        let between = match self.state {
            State::Block => true,
            State::AfterBlock => self.after_call,
            State::Content => self.opened && !self.begun,
            State::Reasoning => false,
        };
        if cut && between {
            self.severed |= self.stray || std::str::from_utf8(&self.raw).is_err();
            let raw = std::mem::take(&mut self.raw);
            self.unfinished = Some(String::from_utf8_lossy(&raw).into_owned());
            self.ended = true;
            self.state = State::AfterBlock;
            return (delta, finish_reason(cause, self.calls > 0));
        }
        self.end_span(&mut delta);
        // After the span's end: a character left unfinished is lossy too. A block left
        // open by an output that ended is given out with its tag as text. And of an output
        // cut off, what was read and not given out is lost for good.
        self.severed |= self.detok.is_lossy()
            || self.state == State::Block
            || (cause == StopCause::MaxTokens && !self.whole);
        match self.state {
            State::Block => {
                self.release_gap(&mut delta, false);
                let raw = std::mem::take(&mut self.raw);
                let text = String::from_utf8_lossy(&raw[self.block..]).into_owned();
                delta.content.push_str(TOOL_CALL_START);
                delta.content.push_str(&text);
            }
            State::AfterBlock => self.release_gap(&mut delta, false),
            State::Reasoning | State::Content => {}
        }
        self.ended = true;
        self.state = State::AfterBlock;
        (delta, finish_reason(cause, self.calls > 0))
    }

    /// After [`Self::finish`]: whether the output was cut off where it can be
    /// continued from what was given out. The texts, sent back as an open-ended
    /// final message, and the calls and the raw text ([`Self::unfinished`]) after them
    /// are then the text that was read with its control tokens in their places, and the
    /// next id goes on where it would have.
    ///
    /// Not where a control token was read as text, which comes back spelled in
    /// ordinary ids; where bytes that are not UTF-8 were replaced; after a call that
    /// does not render back to what was read, or a block that became none; before
    /// anything was read at all; nor after an output that ended, by its
    /// end-of-sequence or a stop sequence.
    pub fn resumes_exactly(&self) -> bool {
        (self.whole || self.unfinished.is_some()) && !self.severed
    }

    /// After [`Self::finish`]: the raw text read after everything given out, where the
    /// output was cut off in a call, between two, or right after the reasoning; empty
    /// where nothing was. `None` for an output that ended any other way.
    pub fn unfinished(&self) -> Option<&str> {
        self.unfinished.as_deref()
    }

    /// What the caller feeds next is not what was sampled ([`Self::push_text_bytes`]),
    /// or is a possible stop sequence it held back until the end, which a resumed
    /// request would not know had begun; final.
    pub fn sever(&mut self) {
        self.severed = true;
    }

    /// Whether what has been given out can no longer be continued exactly
    /// ([`Self::resumes_exactly`]), whatever follows. Once true it stays true, and
    /// until it is, what was given out so far, sent back, is the text and the control
    /// tokens read up to there, wherever in the output that is. So it is read after
    /// each push and the finish, before what that gave out is passed on.
    pub fn is_severed(&self) -> bool {
        self.severed
    }

    /// Calls given out so far.
    pub fn calls_emitted(&self) -> usize {
        self.calls
    }

    /// Whether the next id would be sampled inside the reasoning: before the
    /// first `</think>` id of a response that thinks. That id itself is the
    /// last reasoning token; an id after `<|im_end|>` or the finish is not.
    pub fn in_reasoning(&self) -> bool {
        self.state == State::Reasoning && !self.ended
    }
}
