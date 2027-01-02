//! Reading Muse Glimmer 1.5's output: an answer's messages, told apart by the **ids** of
//! their control tokens, never by text that spells one.
//!
//! Each message is to a recipient ([`super`]). One to `self` is reasoning, one to
//! `commentary` or `user` is said to the user, and one to a declared tool is a call. Text
//! is given out as it is decoded, and a call once its message has ended.
//!
//! # Outside the trained form
//!
//! A call is one only if its tool is declared **and** is named alike by its message's
//! recipient and its own tag. Otherwise no message's text is lost, where vLLM's parsers
//! drop some of it (`tests/muse_vllm_differential.rs`).
//!
//! Two slips of the released model are read as the calls they mean: a tag that doubles
//! the recipient's name, `f.f` in a message to `f`, unless a tool is declared by that
//! name too ([`names`]), and a block's opening tag written twice ([`grammar::calls`]).
//!
//! - **Any other recipient's** text is given out as said to the user, whatever it holds,
//!   and so is a message's to nobody. So is a tool's whose text is no call
//!   ([`super::grammar`]), and any text around a call.
//! - **A header without the end of the message before it** ends that message. The model
//!   is known to leave its reasoning by writing ` to=tool<|message|>` in it; that
//!   spelling has been given out as reasoning by then, and stays.
//! - **Several calls in one message** are each given out.
//! - **Any other control token** is text, by its name.
//!
//! None of these comes back as it was sampled, so each ends what can be continued.
//!
//! # Continuing
//!
//! An answer cut off anywhere can be: in a text by leaving that item open, and elsewhere
//! by an unfinished item, which has all that was sampled since the last one given out.
//! [`OutputParser::is_severed`] turns true before anything is given out that would not
//! come back as the ids it was sampled in, token lengths sent along. Of a finished
//! message that is its header, which has no lengths, and a call, which is rendered from
//! its arguments: both are checked as they end.

use eidola_common::items::Phase;

use crate::args::arguments_object;
use crate::error::ChatError;
use crate::json;
use crate::output::{FinishReason, StopCause, finish_reason};
use crate::prompt::Writer;
use crate::tokenizer::{Detokenizer, Tokenizer};
use crate::tool_call::{CallIdSource, ToolCall};

use super::encoding::{Ending, MusePrompt, Tools, call_message};
use super::{EOM, EOT, MESSAGE, START, grammar};

/// More of an answer, in order.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Part {
    /// A reasoning item begins.
    Reasoning,
    /// A message begins: as what, where it is to a recipient that says so. One whose end
    /// never comes is sent back as that.
    Message(Option<Phase>),
    /// More of the item that began last, or that the prompt continues.
    Text(String),
    /// That item ends: of a message, as what.
    End(Option<Phase>),
    /// A whole call, by the name its tool was declared with and in the namespace.
    Call {
        call: ToolCall,
        namespace: Option<String>,
    },
}

/// How an answer ended.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Finished {
    pub parts: Vec<Part>,
    pub reason: FinishReason,
    /// The unfinished item's text, where a length ended the answer outside of a text
    /// ([`eidola_common::items::Item::Unfinished`]).
    pub unfinished: Option<String>,
}

/// The ids of the format's control tokens.
#[derive(Clone, Copy, Debug)]
struct Controls {
    start: u32,
    message: u32,
    eom: u32,
    eot: u32,
}

/// What a message's text is.
#[derive(Clone, Debug, PartialEq, Eq)]
enum Body {
    Reasoning,
    Said(Phase),
    /// To a recipient there is not, or to none that can be read: said to the user, as
    /// the answer if the turn ends with it.
    Stray,
    /// To this declared tool.
    Tool(String),
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum State {
    /// Between messages, or in a header.
    Header,
    Body(Body),
}

/// Where the output goes on from: what its prompt ends in.
#[derive(Clone, Debug)]
pub struct Begun(From);

#[derive(Clone, Debug)]
enum From {
    /// `<|start|>assistant`, and then the unfinished item's text, if the prompt has one.
    First(Own),
    /// The end of a message, and then the unfinished item's text.
    Later(Own),
    /// An item's text, of which this is the end.
    Text(Body, Vec<u8>),
}

/// An unfinished item's text in its prompt.
#[derive(Clone, Debug, Default)]
struct Own {
    ids: Vec<u32>,
    /// How many bytes of the first id are the prompt's, which wrote them before the text
    /// and in one token with its beginning.
    before: usize,
}

impl Begun {
    /// For the output of `prompt`, whose ids are `ids`.
    pub fn after(tokenizer: &Tokenizer, prompt: &MusePrompt, ids: &[u32]) -> Begun {
        let text = prompt.prompt.text();
        Begun(match &prompt.ending {
            Ending::Turn => From::First(Own::default()),
            Ending::Closed => From::Later(Own::default()),
            Ending::Text { start, phase } => {
                let body = phase.map_or(Body::Reasoning, Body::Said);
                From::Text(body, tail(&text.as_bytes()[*start..]).to_vec())
            }
            Ending::Unfinished { start, first } => {
                let mut bytes = text.len() - start;
                let mut before = 0;
                let own = ids.iter().rev().take_while(|id| {
                    let length = tokenizer.token_bytes(**id).map_or(0, <[u8]>::len);
                    let held = bytes > 0;
                    if held {
                        before = length.saturating_sub(bytes);
                    }
                    bytes = bytes.saturating_sub(length);
                    held
                });
                let own = own.count();
                let own = Own {
                    ids: ids[ids.len() - own..].to_vec(),
                    before,
                };
                if *first {
                    From::First(own)
                } else {
                    From::Later(own)
                }
            }
        })
    }
}

/// The end of `text` that can hold a recipient's name ([`grammar::recipient`]).
fn tail(text: &[u8]) -> &[u8] {
    &text[text.len().saturating_sub(TAIL_BYTES)..]
}

/// Longer than any tool's name that a request may declare.
const TAIL_BYTES: usize = 1024;

/// The streaming output parser for one answer.
pub struct OutputParser {
    controls: Controls,
    state: State,
    /// Nothing of the answer is before this message: its `<|start|>assistant` is the
    /// prompt's.
    first: bool,
    /// The current message was opened by a `<|start|>` of the model's.
    opened: bool,
    /// What was sampled since the last item given out, while nothing is given out of it.
    raw: Vec<u8>,
    /// Where the current message starts in `raw`, and its text.
    message_at: usize,
    body_at: usize,
    /// The ids of the current header, its `<|start|>` not included.
    header: Vec<u32>,
    /// Decodes the current text.
    detok: Detokenizer,
    /// The end of the current text as it was sampled, of any message's: what a header in
    /// the middle of it is read from, since the text given out may be other bytes.
    tail: Vec<u8>,
    /// The current text's item has begun.
    begun: bool,
    ended: bool,
    severed: bool,
    /// The output was cut off.
    cut: bool,
    tools: Option<Tools>,
    ids: Box<dyn CallIdSource>,
    calls: usize,
    /// Ids of the current message, and those of finished reasoning.
    sampled: u32,
    reasoning: u32,
    /// Not yet given out ([`Self::opening`]).
    early: Vec<Part>,
}

impl std::fmt::Debug for OutputParser {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("OutputParser")
            .field("calls", &self.calls)
            .finish_non_exhaustive()
    }
}

impl OutputParser {
    /// A parser for the output that goes on from `begun`. `tools` are the request's
    /// ([`super::tool_schemas`]), `None` (or empty) when calls are not parsed.
    pub fn new(
        tokenizer: &Tokenizer,
        begun: Begun,
        tools: Option<Tools>,
        ids: impl CallIdSource + 'static,
    ) -> Result<OutputParser, ChatError> {
        let id = |name: &str| {
            tokenizer
                .token_to_id(name)
                .ok_or_else(|| ChatError::InvalidArtifact(format!("{name} is no token")))
        };
        let mut parser = OutputParser {
            controls: Controls {
                start: id(START)?,
                message: id(MESSAGE)?,
                eom: id(EOM)?,
                eot: id(EOT)?,
            },
            state: State::Header,
            first: matches!(begun.0, From::First(_)),
            opened: false,
            raw: Vec::new(),
            message_at: 0,
            body_at: 0,
            header: Vec::new(),
            detok: Detokenizer::new(false),
            tail: Vec::new(),
            begun: false,
            ended: false,
            severed: false,
            cut: false,
            tools: tools.filter(|tools| !tools.schemas.is_empty()),
            ids: Box::new(ids),
            calls: 0,
            sampled: 0,
            reasoning: 0,
            early: Vec::new(),
        };
        match begun.0 {
            From::First(own) | From::Later(own) => {
                let mut ids = own.ids.into_iter();
                if own.before > 0
                    && let Some(id) = ids.next()
                    && let Some(bytes) = tokenizer.token_bytes(id)
                {
                    // Not read as a whole id: a header that begins so is not in a
                    // prompt's ids, which is what it is held to.
                    parser.raw.extend_from_slice(&bytes[own.before..]);
                    parser.header.push(id);
                }
                for id in ids {
                    let parts = parser.push_token(tokenizer, id)?;
                    parser.early.extend(parts);
                }
                (parser.sampled, parser.reasoning) = (0, 0);
            }
            From::Text(body, tail) => {
                parser.state = State::Body(body);
                parser.tail = tail;
                parser.begun = true;
            }
        }
        Ok(parser)
    }

    /// What the prompt's own end says of the answer, before any id: taken once, and first.
    pub fn opening(&mut self) -> Vec<Part> {
        std::mem::take(&mut self.early)
    }

    /// Feeds one generated id. An id past the vocabulary is refused
    /// ([`ChatError::UnknownToken`]) and changes nothing.
    pub fn push_token(&mut self, tokenizer: &Tokenizer, id: u32) -> Result<Vec<Part>, ChatError> {
        let bytes = tokenizer
            .token_bytes(id)
            .ok_or(ChatError::UnknownToken(id))?;
        let mut out = Vec::new();
        if self.ended {
            return Ok(out);
        }
        let c = self.controls;
        if id == c.message {
            self.message(tokenizer, bytes, &mut out);
            self.sampled += 1;
        } else if id == c.start {
            let between = self.state == State::Header && self.raw.len() == self.message_at;
            if !between || self.first {
                // No end of a message before it.
                self.severed = true;
                self.end(false, &mut out);
            }
            self.raw.extend_from_slice(bytes);
            self.opened = true;
            self.sampled += 1;
        } else if id == c.eom || id == c.eot || tokenizer.is_eos(id) {
            self.ended = id != c.eom;
            // A prompt ends what is said to the user as the turn's end, whatever follows.
            let answer = State::Body(Body::Said(Phase::FinalAnswer));
            self.severed |= !self.ended && (self.state == State::Header || self.state == answer);
            self.sampled += 1;
            self.end(self.ended, &mut out);
        } else {
            // A control token the format does not write here.
            self.severed |= tokenizer.is_added(id);
            if self.state == State::Header {
                self.header.push(id);
            }
            self.text(bytes, &mut out);
            self.sampled += 1;
        }
        Ok(out)
    }

    /// Feeds generated bytes that are not a whole id, read as text where the parser is:
    /// those of the id a stop sequence starts inside that come before it.
    pub fn push_text_bytes(&mut self, bytes: &[u8]) -> Vec<Part> {
        let mut out = Vec::new();
        if !self.ended {
            self.severed = true;
            self.text(bytes, &mut out);
        }
        out
    }

    fn text(&mut self, bytes: &[u8], out: &mut Vec<Part>) {
        if matches!(self.state, State::Body(_)) {
            self.tail.extend_from_slice(bytes);
            if self.tail.len() > 2 * TAIL_BYTES {
                self.tail = tail(&self.tail).to_vec();
            }
        }
        match self.state {
            State::Header | State::Body(Body::Tool(_)) => self.raw.extend_from_slice(bytes),
            State::Body(_) => {
                if !self.begun {
                    self.raw.extend_from_slice(bytes);
                }
                let text = self.detok.push_bytes(bytes);
                self.say(text, out);
            }
        }
    }

    /// Gives out more of the current text's item, which begins with its first.
    fn say(&mut self, text: String, out: &mut Vec<Part>) {
        self.severed |= self.detok.is_lossy();
        if text.is_empty() {
            return;
        }
        if !std::mem::replace(&mut self.begun, true) {
            out.push(match self.state {
                State::Body(Body::Reasoning) => Part::Reasoning,
                State::Body(Body::Said(phase)) => Part::Message(Some(phase)),
                _ => Part::Message(None),
            });
            self.raw.clear();
        }
        out.push(Part::Text(text));
    }

    /// A `<|message|>`: what is before it is a header, or says so in the middle of a text.
    fn message(&mut self, tokenizer: &Tokenizer, bytes: &[u8], out: &mut Vec<Part>) {
        let recipient = match self.state {
            State::Header => {
                let header = &self.raw[self.message_at..];
                let found = grammar::recipient(header).map(|(_, name)| name.to_string());
                let own = found
                    .as_ref()
                    .map(|name| format!("{}{name}", grammar::lead(self.first)));
                let comes_back = own.is_some_and(|own| {
                    own.as_bytes() == header && self.header_comes_back(tokenizer, &own)
                });
                self.severed |= !comes_back;
                found
            }
            State::Body(_) => {
                self.severed = true;
                let Some((at, name)) = grammar::recipient(&self.tail) else {
                    return self.text(bytes, out);
                };
                let (spelled, name) = (self.tail.len() - at, name.to_string());
                if !self.begun {
                    // `raw` ends in the whole text, and the tail is the end of that: this
                    // leaves everything before the text.
                    self.raw.truncate(self.raw.len() - spelled);
                }
                self.end(false, out);
                Some(name)
            }
        };
        self.raw.extend_from_slice(bytes);
        self.body_at = self.raw.len();
        let declared = |name: &str| {
            self.tools
                .as_ref()
                .is_some_and(|tools| tools.schemas.contains(name))
        };
        let body = match recipient.as_deref() {
            Some("self") => Body::Reasoning,
            Some("commentary") => Body::Said(Phase::Commentary),
            Some("user") => Body::Said(Phase::FinalAnswer),
            Some(name) if declared(name) => Body::Tool(name.to_string()),
            Some(_) | None => Body::Stray,
        };
        self.severed |= body == Body::Stray;
        self.state = State::Body(body);
    }

    /// Whether the prompt writes `header` in the ids it was sampled in. A finished item
    /// has lengths for its own text alone.
    fn header_comes_back(&self, tokenizer: &Tokenizer, header: &str) -> bool {
        let encode = |text: &str| {
            let mut prompt = Writer::default();
            prompt.data(text);
            tokenizer.encode_prompt(&prompt.finish())
        };
        let (text, opened) = if self.first {
            (format!("assistant{header}"), encode("assistant"))
        } else {
            let after = header.strip_prefix(START).unwrap_or(header);
            (after.to_string(), Ok(Vec::new()))
        };
        let (Ok(whole), Ok(opened)) = (encode(&text), opened) else {
            return false;
        };
        whole.strip_prefix(&opened[..]) == Some(&self.header[..])
    }

    /// Ends the current message, if there is one: `turn` if the answer ends with it.
    fn end(&mut self, turn: bool, out: &mut Vec<Part>) {
        let state = std::mem::replace(&mut self.state, State::Header);
        match state {
            State::Header => {}
            State::Body(Body::Tool(name)) => self.close_call(&name, turn, out),
            State::Body(body) => {
                self.state = State::Body(body.clone());
                let rest = self.detok.finish();
                self.say(rest, out);
                self.state = State::Header;
                let phase = match body {
                    Body::Reasoning => None,
                    Body::Said(phase) => Some(phase),
                    Body::Stray | Body::Tool(_) => Some(stray_phase(turn)),
                };
                if body == Body::Reasoning {
                    self.reasoning += self.sampled;
                }
                if self.begun {
                    out.push(Part::End(phase));
                } else {
                    // A message that says nothing is no item, so nothing sends it back.
                    self.severed |= !turn;
                }
            }
        }
        self.sampled = 0;
        (self.first, self.opened, self.begun) = (false, false, false);
        self.detok = Detokenizer::new(false);
        self.tail.clear();
        self.header.clear();
        self.message_at = self.raw.len();
    }

    /// Gives out the calls of a finished message to the tool `name`, or its text.
    fn close_call(&mut self, name: &str, turn: bool, out: &mut Vec<Part>) {
        let raw = std::mem::take(&mut self.raw);
        let body = String::from_utf8_lossy(&raw[self.body_at..]);
        let found = self.tools.as_ref().and_then(|tools| {
            let found = grammar::calls(&body)?;
            let named = found
                .calls
                .iter()
                .all(|call| names(&call.name, name, tools));
            named.then_some((found, tools))
        });
        let Some((found, tools)) = found else {
            self.severed = true;
            stray(&body, turn, out);
            return;
        };
        // Text around a call, or another call, is not in what one call is written as, so
        // it severs below.
        stray(found.before, false, out);
        // Nor can an answer that ended with its call go on after it: a prompt that does
        // writes another token there.
        self.severed |= turn;
        for call in &found.calls {
            let arguments = call.arguments.iter().map(|(key, value)| {
                let value = tools.schemas.convert(name, key, value);
                (key.clone(), value)
            });
            let arguments = json::dumps_default(&arguments_object(arguments));
            let back = call_message(name, &arguments);
            let opened = if self.first { "<|start|>assistant" } else { "" };
            self.severed |= back.is_none_or(|back| {
                back.strip_prefix(opened)
                    .is_none_or(|back| back.as_bytes() != &raw[self.message_at..])
            });
            let (namespace, name) = match tools.within.get(name) {
                Some((namespace, name)) => (Some(namespace.clone()), name.as_str()),
                None => (None, name),
            };
            out.push(Part::Call {
                call: ToolCall {
                    index: self.calls,
                    id: self.ids.call_id(self.calls),
                    name: name.to_string(),
                    arguments,
                },
                namespace,
            });
            self.calls += 1;
        }
        stray(found.after, turn, out);
    }

    /// Ends the answer: gives out what is held, and maps the finish reason.
    pub fn finish(&mut self, cause: StopCause) -> Finished {
        let mut parts = Vec::new();
        let mut unfinished = None;
        self.cut = cause == StopCause::MaxTokens;
        self.severed |= self.cut && self.ended;
        if !self.ended {
            let in_text = self.begun && matches!(self.state, State::Body(_));
            if self.cut && !in_text {
                if self.state == State::Body(Body::Reasoning) {
                    self.reasoning += self.sampled;
                }
                let text = String::from_utf8(std::mem::take(&mut self.raw));
                self.severed |= text.is_err();
                let text =
                    text.unwrap_or_else(|e| String::from_utf8_lossy(e.as_bytes()).into_owned());
                self.severed |= !self.taken_back(&text);
                unfinished = (!text.is_empty() || !self.severed).then_some(text);
            } else {
                self.end(true, &mut parts);
            }
        }
        self.ended = true;
        Finished {
            parts,
            reason: finish_reason(cause, self.calls > 0),
            unfinished,
        }
    }

    /// Whether the control tokens of the unfinished `text` are where the prompt's
    /// grammar will put them: any other that was sampled has severed the answer.
    fn taken_back(&self, text: &str) -> bool {
        let in_body = matches!(self.state, State::Body(_));
        let sampled = usize::from(self.opened) + usize::from(in_body);
        grammar::controls(text, self.first).len() == sampled
    }

    /// After [`Self::finish`]: whether the output was cut off where it can be continued
    /// from what was given out, its last item left open or the unfinished item after it.
    pub fn resumes_exactly(&self) -> bool {
        self.cut && !self.severed
    }

    /// What the caller feeds next is not what was sampled, or is a possible stop sequence
    /// it held back until the end, which a resumed request would not know had begun;
    /// final.
    pub fn sever(&mut self) {
        self.severed = true;
    }

    /// Whether what has been given out can no longer be continued exactly, whatever
    /// follows. Once true it stays true. Read after each push and the finish, before what
    /// that gave out is passed on.
    pub fn is_severed(&self) -> bool {
        self.severed
    }

    /// Calls given out so far.
    pub fn calls_emitted(&self) -> usize {
        self.calls
    }

    /// The generated ids of reasoning, its messages' headers and ends included. A header's
    /// are counted once its `<|message|>` says whose it is.
    pub fn reasoning_tokens(&self) -> u32 {
        let open = self.in_reasoning() && !self.ended;
        self.reasoning + if open { self.sampled } else { 0 }
    }

    /// Whether the next id would be sampled inside reasoning.
    pub fn in_reasoning(&self) -> bool {
        self.state == State::Body(Body::Reasoning) && !self.ended
    }
}

/// Whether a call's tag names the tool its message is to: by its name, or by that twice,
/// with a dot, where no tool has such a name.
fn names(tag: &str, tool: &str, tools: &Tools) -> bool {
    let doubled = || {
        tag.strip_prefix(tool)
            .and_then(|rest| rest.strip_prefix('.'))
            == Some(tool)
    };
    tag == tool || (doubled() && !tools.schemas.contains(tag))
}

/// What a text that is no answer of the model's is given out as.
fn stray_phase(turn: bool) -> Phase {
    if turn {
        Phase::FinalAnswer
    } else {
        Phase::Commentary
    }
}

/// Gives out `text` as a message, unless it is blank.
fn stray(text: &str, turn: bool, out: &mut Vec<Part>) {
    if !text.trim().is_empty() {
        let phase = Some(stray_phase(turn));
        out.extend([
            Part::Message(phase),
            Part::Text(text.to_string()),
            Part::End(phase),
        ]);
    }
}
