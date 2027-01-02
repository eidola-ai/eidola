//! What reading a caller's body comes to, whichever API it is written in: the
//! items and tools read so far, where each came from, and the first thing left
//! out.
//!
//! What every API's reader decides the same way is here: how the system
//! messages a conversation opens with are joined, how reasoning is carried by
//! a caller that holds it for the proxy ([`seal`]), which phase a message has
//! where the API loses it ([`place_phases`]), and what stands in for content a
//! model cannot be shown ([`Reading::unseen`]).

use base64::Engine as _;
use base64::engine::general_purpose::URL_SAFE_NO_PAD;
use eidola_common::items::{Content, Item, Part, PartKind, Phase, Role, Tool};
use serde_json::{Map, Value};

use super::contract::{
    RequestRefusal, null, null_or_false, null_or_one, null_or_zero, says_nothing,
};

/// What opens reasoning sealed by this proxy.
pub(crate) const SEALED: &str = "eidola1.";

pub(crate) type Read<T> = Result<T, RequestRefusal>;

/// A member, whether a value of it is taken, and what to send instead of one
/// that is not.
pub(crate) type Rule = (&'static str, fn(&Value) -> bool, &'static str);

/// Members that would change the answer if they were honored, which no route
/// does, in an OpenAI API: the values that change nothing, and how to say them.
/// Any other value is refused under any key.
pub(crate) const NOT_HONORED: &[Rule] = &[
    ("top_logprobs", null_or_zero, "0"),
    ("presence_penalty", null_or_zero, "0"),
    ("frequency_penalty", null_or_zero, "0"),
    ("repetition_penalty", null_or_one, "1"),
    ("functions", says_nothing, "`tools`"),
    ("verbosity", null, "null"),
    ("n", null_or_one, "1"),
    ("best_of", null_or_one, "1"),
    ("logprobs", null_or_false, "false"),
    ("logit_bias", says_nothing, "an empty object"),
    ("min_tokens", null_or_zero, "0"),
    ("ignore_eos", null_or_false, "false"),
    ("stop_token_ids", says_nothing, "an empty list"),
    ("audio", null, "null"),
    ("prediction", null, "null"),
    ("guided_json", null, "null"),
    ("guided_regex", null, "null"),
    ("guided_choice", null, "null"),
    ("guided_grammar", null, "null"),
    ("structured_outputs", null, "null"),
    ("json_schema", null, "null"),
    ("grammar", null, "null"),
];

/// The sampling members, each passed on as it came.
const SAMPLING: &[Rule] = &[
    ("temperature", Value::is_number, "a number"),
    ("top_p", Value::is_number, "a number"),
    ("top_k", is_integer, "an integer"),
    ("min_p", Value::is_number, "a number"),
    ("seed", is_integer, "an integer"),
    ("stop", is_stop, "a string or a list of strings"),
];

/// What has been read of a body, whose answer is written by `R`.
#[derive(Default)]
pub(crate) struct Reading<R> {
    pub(crate) input: Vec<Item>,
    pub(crate) tools: Vec<Tool>,
    pub(crate) left_out: Option<RequestRefusal>,
    pub(crate) paths: Paths,
    pub(crate) reply: R,
}

/// Where each item of the request's `input`, and each of its tools, came from
/// in the caller's body.
#[derive(Clone, Debug, Default)]
pub(crate) struct Paths {
    input: Vec<String>,
    tools: Vec<String>,
}

impl Paths {
    /// The caller's own path to what the proxy's request calls `param`, where
    /// it is in an item or a tool.
    pub(crate) fn of(&self, param: &str) -> Option<String> {
        for (list, from) in [("input", &self.input), ("tools", &self.tools)] {
            if let Some((index, rest)) = param
                .strip_prefix(list)
                .and_then(|p| p.strip_prefix('['))
                .and_then(|p| p.split_once(']'))
                && let Some(from) = index.parse::<usize>().ok().and_then(|i| from.get(i))
            {
                return Some(format!("{from}{rest}"));
            }
        }
        None
    }
}

/// Content a model is not shown.
#[derive(Clone, Copy, Debug)]
pub(crate) enum Unseen {
    Image,
    File,
}

impl Unseen {
    /// What the model is shown in its place. **The same text every time**: it
    /// is part of the prompt, so the turns after it find the same prefix.
    pub(crate) fn note(self) -> &'static str {
        match self {
            Unseen::Image => "[An image was here. It cannot be shown to this model.]",
            Unseen::File => "[A file was here. It cannot be shown to this model.]",
        }
    }
}

impl<R> Reading<R> {
    pub(crate) fn push(&mut self, from: String, item: Item) {
        self.input.push(item);
        self.paths.input.push(from);
    }

    pub(crate) fn push_tool(&mut self, from: String, tool: Tool) {
        self.tools.push(tool);
        self.paths.tools.push(from);
    }

    /// Judge an OpenAI body's own members: those the API's module does not `read`
    /// are noted, or refused where no route honors them, by its own
    /// `not_honored` or every API's.
    pub(crate) fn members(
        &mut self,
        object: &Map<String, Value>,
        read: &[&str],
        not_honored: &[Rule],
    ) -> Read<()> {
        for (name, value) in object {
            if read.contains(&name.as_str()) {
                continue;
            }
            match not_honored
                .iter()
                .chain(NOT_HONORED)
                .find(|(known, ..)| known == name)
            {
                Some((_, neutral, _)) if neutral(value) => {}
                Some((_, _, instead)) => {
                    return Err(RequestRefusal::unsupported(
                        name.as_str(),
                        format!(
                            "this proxy cannot honor `{name}`: leave it out, or send {instead}"
                        ),
                    ));
                }
                None if says_nothing(value) => {}
                None => self.leave(|| RequestRefusal::unknown("", name)),
            }
        }
        Ok(())
    }

    /// Note the members of the object at `at` that are none of `known`.
    pub(crate) fn unknown(&mut self, at: &str, object: &Map<String, Value>, known: &[&str]) {
        for (name, value) in object {
            if !known.contains(&name.as_str()) && name != "cache_control" && !says_nothing(value) {
                self.leave(|| RequestRefusal::unknown(at, name));
            }
        }
    }

    pub(crate) fn leave_out(&mut self, param: impl Into<String>, why: impl Into<String>) {
        self.leave(|| RequestRefusal::unsupported(param, why));
    }

    /// Note what is left out of what is sent: the first is all a caller is
    /// told.
    pub(crate) fn leave(&mut self, refusal: impl FnOnce() -> RequestRefusal) {
        self.left_out.get_or_insert_with(refusal);
    }

    /// The text that stands for the image or file at `at`: a flexible key's
    /// conversation goes on without it, and a strict key's request is refused.
    pub(crate) fn unseen(&mut self, at: &str, what: Unseen) -> String {
        self.leave_out(
            at,
            "this proxy takes only text, and this key refuses what it cannot honor: leave it out",
        );
        what.note().to_string()
    }

    /// Join a system message to the one the input opens with, where nothing
    /// else has been said since; false where it stands on its own.
    pub(crate) fn join_system(&mut self, content: &Content) -> bool {
        let [
            Item::Message {
                role: Role::System,
                content: first,
                ..
            },
        ] = self.input.as_mut_slice()
        else {
            return false;
        };
        let mut parts = match std::mem::replace(first, Content::Parts(Vec::new())) {
            Content::Text(text) => vec![part(text)],
            Content::Parts(parts) => parts,
        };
        parts.extend(joined(content.clone()));
        *first = Content::Parts(parts);
        true
    }
}

pub(crate) fn system(content: Content) -> Item {
    Item::Message {
        role: Role::System,
        content,
        phase: None,
        status: None,
        tokens: None,
    }
}

/// The parts of a message's content, the first of them after a blank line: what
/// a message joined to one before it adds.
fn joined(content: Content) -> impl Iterator<Item = Part> {
    let parts = match content {
        Content::Text(text) => vec![part(text)],
        Content::Parts(parts) => parts,
    };
    parts.into_iter().enumerate().map(|(i, mut part)| {
        if i == 0 {
            part.text.insert_str(0, "\n\n");
        }
        part
    })
}

pub(crate) fn part(text: String) -> Part {
    Part {
        kind: PartKind::Text,
        text,
    }
}

/// The content `texts` are. One part is its text, so a message is the same
/// whether a caller writes it as a string or as a list of one.
pub(crate) fn content_of(mut texts: Vec<Part>) -> Content {
    match texts.len() {
        1 => Content::Text(texts.remove(0).text),
        _ => Content::Parts(texts),
    }
}

/// Give each message of the assistant's the phase the engine that wrote it
/// gave it: `commentary` where a call comes right after it, and `final_answer`
/// anywhere else. The API loses it, and a prompt that is to repeat what was
/// generated needs it.
pub(crate) fn place_phases(items: &mut [Item]) {
    for i in 0..items.len() {
        let called = matches!(items.get(i + 1), Some(Item::FunctionCall { .. }));
        if let Item::Message {
            role: Role::Assistant,
            phase,
            ..
        } = &mut items[i]
        {
            *phase = Some(if called {
                Phase::Commentary
            } else {
                Phase::FinalAnswer
            });
        }
    }
}

/// A name that says something.
pub(crate) fn said(name: Option<&Value>) -> Option<&str> {
    name?.as_str().filter(|name| !name.is_empty())
}

pub(crate) fn is_integer(v: &Value) -> bool {
    v.is_i64() || v.is_u64()
}

/// Reasoning as a caller carries it for the proxy, which keeps none: its text,
/// marked as this proxy's. **Encoded, not encrypted**: whoever holds it can read
/// it, and could have written it.
pub(crate) fn seal(text: &str) -> String {
    format!("{SEALED}{}", URL_SAFE_NO_PAD.encode(text))
}

/// The text of reasoning [`seal`]ed by this proxy; `None` for anyone else's.
pub(crate) fn unseal(sealed: &str) -> Option<String> {
    let text = URL_SAFE_NO_PAD.decode(sealed.strip_prefix(SEALED)?).ok()?;
    String::from_utf8(text).ok()
}

fn is_stop(v: &Value) -> bool {
    v.is_string() || v.as_array().is_some_and(|s| s.iter().all(Value::is_string))
}

/// An OpenAI body's sampling members.
pub(crate) fn sampling(object: &Map<String, Value>) -> Read<Map<String, Value>> {
    let mut sampling = Map::new();
    for (name, ok, what) in SAMPLING {
        match object.get(*name) {
            None | Some(Value::Null) => {}
            Some(value) if ok(value) => {
                sampling.insert(name.to_string(), value.clone());
            }
            Some(_) => {
                return Err(RequestRefusal::invalid(
                    *name,
                    format!("`{name}` must be {what}"),
                ));
            }
        }
    }
    Ok(sampling)
}

pub(crate) fn object_of<'a>(at: &str, value: &'a Value) -> Read<&'a Map<String, Value>> {
    value
        .as_object()
        .ok_or_else(|| RequestRefusal::invalid(at, "this must be an object"))
}

pub(crate) fn text(at: &str, object: &Map<String, Value>, member: &str) -> Read<String> {
    object
        .get(member)
        .and_then(Value::as_str)
        .map(str::to_string)
        .ok_or_else(|| {
            RequestRefusal::invalid(
                format!("{at}.{member}"),
                format!("`{member}` must be a string"),
            )
        })
}
