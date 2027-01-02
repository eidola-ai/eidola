//! The APIs a caller may speak, and the door each is read and written through.
//!
//! An API is its requests' reader, its answers' [`Writer`] and its error
//! document. Each is one module, and this is all the rest of the proxy knows of
//! any: it asks an [`Api`] to read a body into a [`ProxyRequest`], whose
//! [`Reply`] makes the writer of its answer.

use eidola_common::items::Item;
use eidola_common::items::events::Event;
use hyper::{HeaderMap, StatusCode};
use serde_json::{Value, json};

use super::answer::WholeAnswer;
use super::contract::RequestRefusal;
use super::http::ErrorAnswer;
use super::request::ProxyRequest;
use super::{chat, messages, responses};

/// An API a caller may speak.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Api {
    /// OpenAI's Responses API, at `/v1/responses`.
    Responses,
    /// Anthropic's Messages API, at `/v1/messages`.
    Messages,
    /// OpenAI's Chat Completions API, at `/v1/chat/completions`.
    Chat,
}

impl Api {
    /// The API whose answers are asked for at `path`.
    pub(crate) fn at(path: &str) -> Option<Api> {
        match path {
            "/v1/responses" => Some(Api::Responses),
            "/v1/messages" => Some(Api::Messages),
            "/v1/chat/completions" => Some(Api::Chat),
            _ => None,
        }
    }

    /// The API a request for `path` is answered in, its failures too: the
    /// Responses API's, which every OpenAI error is like, where the path is no
    /// API's.
    pub(crate) fn spoken_at(path: &str) -> Api {
        if path == "/v1/messages" || path.starts_with("/v1/messages/") {
            Api::Messages
        } else {
            Api::at(path).unwrap_or(Api::Responses)
        }
    }

    pub(crate) fn read(self, body: &Value) -> Result<ProxyRequest, RequestRefusal> {
        match self {
            Api::Responses => responses::read(body),
            Api::Messages => messages::read(body),
            Api::Chat => chat::read(body),
        }
    }

    /// The name of the request's cache, where the API's callers give it in a
    /// header. **Read here and never forwarded**, as a body's is.
    pub(crate) fn cache_name(self, headers: &HeaderMap) -> Option<String> {
        match self {
            Api::Responses | Api::Chat => None,
            Api::Messages => {
                let session = headers.get(messages::SESSION_HEADER)?.to_str().ok()?;
                (!session.is_empty()).then(|| session.to_string())
            }
        }
    }

    /// The status and document a failure is answered with.
    pub(crate) fn error(self, error: &ErrorAnswer<'_>) -> (StatusCode, Value) {
        match self {
            Api::Responses => (error.status, openai_error(error)),
            Api::Messages => messages::error(error),
            Api::Chat => {
                let mut document = openai_error(error);
                if let Some(message) = too_long(error) {
                    document["error"]["message"] = message.into();
                }
                (error.status, document)
            }
        }
    }

    /// Whether a failure that waiting does not mend says so in
    /// `x-should-retry`, which Anthropic's clients read: Claude Code otherwise
    /// repeats one over a key for more than a minute.
    pub(crate) fn says_not_to_retry(self, status: StatusCode) -> bool {
        self == Api::Messages
            && status.is_client_error()
            && !matches!(status.as_u16(), 408 | 409 | 429)
    }
}

/// What a conversation that does not fit is refused with: **the words agents
/// look for** before they shorten one by themselves, Claude Code, pi and OpenClaw
/// among them. One whose cost is more than a request may hold is said so too,
/// since a shorter conversation mends it.
pub(crate) fn too_long(answer: &ErrorAnswer<'_>) -> Option<String> {
    matches!(
        answer.code,
        Some("context_length_exceeded" | "request_too_large")
    )
    .then(|| format!("prompt is too long: {}", answer.message))
}

/// The OpenAI error document: `{"error": {...}}`, with `param` where the
/// failure names a member of the request.
fn openai_error(answer: &ErrorAnswer<'_>) -> Value {
    let mut error = json!({
        "message": answer.message,
        "type": answer.kind,
        "code": answer.code,
    });
    if let Some(param) = &answer.param {
        error["param"] = json!(param);
    }
    json!({ "error": error })
}

/// What the answer to a request is written by, kept from its reading.
#[derive(Clone, Debug)]
pub(crate) enum Reply {
    Responses(responses::Reply),
    Messages(messages::Reply),
    Chat(chat::Reply),
}

impl Default for Reply {
    fn default() -> Self {
        Reply::Responses(Default::default())
    }
}

impl Reply {
    /// The caller's name for the member of the request's that the proxy calls
    /// `member`.
    pub(crate) fn member<'a>(&self, member: &'a str) -> &'a str {
        match self {
            Reply::Responses(_) => responses::member(member),
            Reply::Messages(_) => messages::member(member),
            Reply::Chat(_) => chat::member(member),
        }
    }

    /// The writer of the answer, which says it is `model`'s.
    pub(crate) fn writer(&self, model: &str) -> Box<dyn Writer> {
        match self {
            Reply::Responses(reply) => Box::new(responses::Writer::new(reply, model)),
            Reply::Messages(reply) => Box::new(messages::Writer::new(reply, model)),
            Reply::Chat(reply) => Box::new(chat::Writer::new(reply, model)),
        }
    }
}

/// The writer of one answer: of its stream's events as the items come, or of
/// the whole document.
pub(crate) trait Writer: Send {
    /// The events a stream opens with.
    fn open(&mut self) -> Vec<u8>;

    /// The events `event` comes to, where `items` is the whole answer as far as
    /// it has been read, `event` included.
    fn write(&mut self, event: &Event, items: &[Item]) -> Vec<u8>;

    /// The events that end the stream of a whole `answer`.
    fn finish(&mut self, answer: &WholeAnswer) -> Vec<u8>;

    /// The event that ends the stream of an answer that failed.
    fn fail(&mut self, error: &ErrorAnswer<'_>) -> Vec<u8>;

    /// The document of a whole `answer`.
    fn whole(&mut self, answer: &WholeAnswer) -> Value;

    /// What a caller is sent while nothing of the answer can be, so that it
    /// does not take the stream for a dead one.
    fn keep_alive(&self) -> Vec<u8> {
        b": keep-alive\n\n".to_vec()
    }
}
