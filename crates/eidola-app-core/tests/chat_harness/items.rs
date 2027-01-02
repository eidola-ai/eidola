//! `POST /v1/responses` at the mock gateway: every scripted answer, asked and
//! given in items.
//!
//! A request for items is rewritten as the chat completion it groups into and
//! answered by the mock's chat arm over a socket pair; the answer's events are
//! rewritten as they pass. So every behaviour the chat arm scripts, its
//! timings, cuts and refusals among them, is also one of items, and what a
//! test reads of a request ([`super::MockServer::chat_bodies`]) is its chat
//! form. Holds and declarations are checked against the items themselves.

use std::sync::Arc;

use eidola_common::items::{self, Content, Item, Role};
use serde_json::{Value, json};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};

tokio::task_local! {
    /// The request for items the chat arm is answering, if it is.
    pub static ASKED: Arc<items::Request>;
}

/// The request being answered, where it asked for items.
pub fn asked() -> Option<Arc<items::Request>> {
    ASKED.try_with(Arc::clone).ok()
}

/// What each recorded chat form's items are priced at.
static PRICES: std::sync::Mutex<Vec<(Value, u64)>> = std::sync::Mutex::new(Vec::new());

pub fn note_price(chat: &Value, request: &items::Request) {
    let tokens = items::prompt_tokens(&request.input, request.tools.as_deref());
    PRICES.lock().unwrap().push((chat.clone(), tokens));
}

/// The prompt tokens the hold of the request `chat` is the form of covers.
pub fn prompt_tokens_of(chat: &Value) -> u64 {
    let prices = PRICES.lock().unwrap();
    let found = prices.iter().find(|(of, _)| of == chat);
    found.expect("a request the mock was asked for items by").1
}

/// The path Eidola's routes are asked for an answer at.
pub const PATH: &str = "/v1/responses";

/// An answer the engine gave as items that render to what it generated.
#[derive(Clone)]
pub struct Replayed {
    pub key: String,
    pub tools: Vec<Value>,
    /// The request's items and the whole answer's, without their `status`.
    pub items: Vec<Item>,
    /// The tokens they are.
    pub tokens: u64,
}

pub fn without_status(items: &[Item]) -> Vec<Item> {
    let mut items = items.to_vec();
    for item in &mut items {
        if let Item::Message { status, .. } | Item::Reasoning { status, .. } = item {
            *status = None;
        }
    }
    items
}

fn incomplete(item: &Item) -> bool {
    matches!(
        item,
        Item::Message {
            status: Some(_),
            ..
        } | Item::Reasoning {
            status: Some(_),
            ..
        }
    )
}

/// The chat completion `body`, a request for items, groups into.
pub fn as_chat(body: &Value, request: &items::Request) -> Value {
    let mut messages: Vec<Value> = items::chat_messages(&request.input)
        .iter()
        .map(|m| m.to_value())
        .collect();
    let mut chat = json!({
        "model": request.model,
        "max_completion_tokens": request.max_output_tokens,
        "stream": true,
    });
    if let Some(last) = request.input.last().filter(|last| incomplete(last)) {
        let message = messages.last_mut().unwrap();
        for member in ["reasoning_content", "content"] {
            if message.get(member).is_none_or(Value::is_null) {
                message[member] = json!("");
            }
        }
        chat["add_generation_prompt"] = json!(false);
        chat["continue_final_message"] = match last {
            Item::Reasoning { .. } => json!("reasoning_content"),
            _ => json!(true),
        };
    }
    // It is in no message, and the mock prices a request by its chat form.
    if let Some(last @ Item::Unfinished { .. }) = request.input.last() {
        chat["unfinished"] = json!(last);
    }
    chat["messages"] = json!(messages);
    if let Some(tools) = &request.tools {
        chat["tools"] = tools.iter().map(items::Tool::to_chat).collect();
    }
    for member in [
        "temperature",
        "top_p",
        "top_k",
        "min_p",
        "seed",
        "stop",
        "tool_choice",
        "reasoning_effort",
        "cache_key",
        "cached_prefix",
        "credentials",
    ] {
        if let Some(value) = body.get(member) {
            chat[member] = value.clone();
        }
    }
    chat
}

/// An answer given as it stands in place of the chat arm's, whose refunds,
/// status and timing it keeps.
#[derive(Clone, Debug, Default)]
pub struct Script {
    /// The output items, as a request lists them. An item's `tokens` are what
    /// its entry in `replay` says. [`not_continuable`] among them is that event,
    /// in its place.
    pub items: Vec<Value>,
    pub output_tokens: u64,
    /// Whether it stopped at the ceiling, and can be gone on from.
    pub cut: bool,
}

/// The notice that an answer cannot be continued from here on.
pub fn not_continuable() -> Value {
    json!({"type": "response.not_continuable"})
}

impl Script {
    fn events(&self, model: &str, replays: bool) -> Vec<Value> {
        let input = super::reported_prompt_tokens();
        let mut out = vec![json!({
            "type": "response.created", "id": "resp-mock", "model": model,
            "input_tokens": input, "cached_tokens": 0,
        })];
        let notice = not_continuable();
        let mut index = 0;
        for item in &self.items {
            if *item == notice {
                out.push(notice.clone());
                continue;
            }
            let mut started = json!({"type": item["type"]});
            for member in ["call_id", "name", "namespace", "phase"] {
                if let Some(value) = item.get(member) {
                    started[member] = value.clone();
                }
            }
            out.push(json!({"type": "item.started", "index": index, "item": started}));
            let text = item.get("content").or(item.get("arguments")).unwrap();
            let text = text.as_str().unwrap();
            let middle = text.floor_char_boundary(text.len() / 2);
            for delta in [&text[..middle], &text[middle..]] {
                if !delta.is_empty() {
                    out.push(json!({"type": "item.delta", "index": index, "delta": delta}));
                }
            }
            let mut done = json!({"type": "item.done", "index": index});
            if let Some(phase) = item.get("phase") {
                done["phase"] = phase.clone();
            }
            out.push(done);
            index += 1;
        }
        let mut done = json!({
            "type": "response.done",
            "status": if self.cut { "incomplete" } else { "completed" },
            "usage": {
                "input_tokens": input, "cached_tokens": 0,
                "output_tokens": self.output_tokens, "reasoning_tokens": 0,
            },
        });
        if self.cut {
            done["reason"] = json!("max_output_tokens");
            done["continuable"] = json!(true);
        }
        if replays {
            let tokens: Vec<_> = self
                .items
                .iter()
                .filter(|i| **i != notice)
                .map(|i| i["tokens"].clone())
                .collect();
            done["replay"] = json!({"tokens": tokens});
        }
        out.push(done);
        out
    }
}

/// See [`super::MockConfig::items_script`].
pub type Scripts = Arc<std::sync::Mutex<std::collections::VecDeque<Script>>>;

/// Answer the first requests with `scripts`, one each.
pub fn scripts(scripts: impl IntoIterator<Item = Script>) -> Scripts {
    Arc::new(std::sync::Mutex::new(scripts.into_iter().collect()))
}

/// Where in an answer's events something happens.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum At {
    /// Once this many events were passed on, `response.created` the first.
    Event(usize),
    /// Once `response.done` was passed on.
    Done,
}

/// How a stream ends before its `[DONE]`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Cut {
    /// The connection closes under it, halfway through an event.
    Abort,
    /// The body ends.
    End,
    /// The gateway's own early ending: the refunds, if any, and the body ends.
    Refund,
    /// Nothing more comes, until [`super::MockConfig::stream_hold`] is
    /// released or the client leaves.
    Silence,
}

/// What becomes of one answer's events on their way to the client.
#[derive(Clone, Debug, Default)]
pub struct Tamper {
    /// `response.not_continuable` is put in once this many were passed on.
    pub warn: Option<usize>,
    pub cut: Option<(At, Cut)>,
}

/// See [`super::MockConfig::tampers`].
pub type Tampers = Arc<std::sync::Mutex<std::collections::VecDeque<Tamper>>>;

/// Cut the `n`th answer as `cuts[n]` says.
pub fn cuts(cuts: &[(At, Cut)]) -> Tampers {
    let cuts = cuts.iter().map(|cut| Tamper {
        warn: None,
        cut: Some(*cut),
    });
    Arc::new(std::sync::Mutex::new(cuts.collect()))
}

/// What the relay needs to know of the mock.
pub struct Relay {
    pub tamper: Tamper,
    pub hold: super::StreamHold,
    pub model: String,
    /// What to answer with, if not with what the chat arm says.
    pub script: Option<Script>,
    /// Whether answers come with a `replay`.
    pub replays: bool,
}

/// A socket pair: what the chat arm writes to, and what the relay reads.
pub async fn pair() -> std::io::Result<(TcpStream, TcpStream)> {
    let listener = TcpListener::bind("127.0.0.1:0").await?;
    let (ours, theirs) = tokio::join!(
        TcpStream::connect(listener.local_addr()?),
        listener.accept()
    );
    Ok((theirs?.0, ours?))
}

/// The HTTP request that carries `chat` to the chat arm.
async fn ask(stream: &mut TcpStream, chat: &Value, auth: Option<&str>) -> std::io::Result<()> {
    let body = chat.to_string();
    let auth = auth.map_or(String::new(), |a| format!("Authorization: {a}\r\n"));
    let head = format!(
        "POST /v1/chat/completions HTTP/1.1\r\n{auth}Content-Length: {}\r\n\r\n",
        body.len()
    );
    stream.write_all(head.as_bytes()).await?;
    stream.write_all(body.as_bytes()).await
}

/// Ask the chat arm for `chat` and pass its answer on to `to`, a stream's events
/// rewritten; give the whole answer where it came with a `replay`.
pub async fn relay(
    mut from: TcpStream,
    chat: &Value,
    auth: Option<&str>,
    to: &mut TcpStream,
    request: &items::Request,
    relay: Relay,
) -> std::io::Result<Option<(Vec<Item>, u64)>> {
    ask(&mut from, chat, auth).await?;
    let mut head = Vec::new();
    let mut read = [0u8; 16 * 1024];
    let body_at = loop {
        let n = from.read(&mut read).await?;
        head.extend_from_slice(&read[..n]);
        if let Some(at) = super::find_subslice(&head, b"\r\n\r\n") {
            break at + 4;
        }
        if n == 0 {
            to.write_all(&head).await?;
            return Ok(None);
        }
    };
    let text = String::from_utf8_lossy(&head[..body_at]).to_ascii_lowercase();
    if !text.contains("text/event-stream") || !text.contains("chunked") {
        to.write_all(&head).await?;
        loop {
            let n = from.read(&mut read).await?;
            if n == 0 {
                return to.flush().await.map(|()| None);
            }
            to.write_all(&read[..n]).await?;
        }
    }
    to.write_all(&head[..body_at]).await?;
    to.flush().await?;

    let mut framed = head[body_at..].to_vec();
    let mut events = Vec::new();
    let mut answer = Answer::new(request, relay);
    loop {
        // The chat arm's chunks, out of their framing.
        let mut ended = false;
        while let Some(line) = super::find_subslice(&framed, b"\r\n") {
            let size = std::str::from_utf8(&framed[..line]).unwrap();
            let size = usize::from_str_radix(size, 16).unwrap();
            if framed.len() < line + 2 + size + 2 {
                break;
            }
            events.extend_from_slice(&framed[line + 2..line + 2 + size]);
            framed.drain(..line + 2 + size + 2);
            ended = size == 0;
        }
        // What came together goes on together.
        let mut out = Vec::new();
        while let Some(len) = event_len(&events, ended) {
            let event: Vec<u8> = events.drain(..len).collect();
            out.extend(answer.rewrite(&event));
        }
        write_chunk(to, &out).await?;
        if let Some(cut) = answer.cut.filter(|cut| *cut != Cut::Refund) {
            match cut {
                Cut::Abort => to.write_all(b"40\r\ndata: {\"ty").await?,
                Cut::End => to.write_all(b"0\r\n\r\n").await?,
                _ => answer.relay.hold.hold_unless_closed(to).await,
            }
            to.flush().await?;
            to.shutdown().await?;
            // The mock's engine goes on to what it would have said.
            while from.read(&mut read).await? > 0 {}
            return Ok(None);
        }
        // Refunds held short of their event's blank line are passed on so too.
        if String::from_utf8_lossy(&events)
            .strip_prefix("data: ")
            .and_then(|data| serde_json::from_str::<Value>(data).ok())
            .is_some_and(|data| data.get("refunds").is_some())
        {
            let out = answer.rewrite(&std::mem::take(&mut events));
            write_chunk(to, &out).await?;
        }
        if ended {
            write_chunk(to, &std::mem::take(&mut events)).await?;
            to.write_all(b"0\r\n\r\n").await?;
            to.flush().await?;
            return Ok(answer.replayed());
        }
        let mut gone = [0u8; 1];
        let n = tokio::select! {
            n = from.read(&mut read) => n?,
            // The client left, so the chat arm is left too.
            _ = to.read(&mut gone) => return Ok(None),
        };
        if n == 0 {
            // Cut short: what was not a whole event is passed on as it is.
            write_chunk(to, &events).await?;
            return Ok(None);
        }
        framed.extend_from_slice(&read[..n]);
    }
}

async fn write_chunk(to: &mut TcpStream, bytes: &[u8]) -> std::io::Result<()> {
    if bytes.is_empty() {
        return Ok(());
    }
    let mut out = format!("{:x}\r\n", bytes.len()).into_bytes();
    out.extend_from_slice(bytes);
    out.extend_from_slice(b"\r\n");
    to.write_all(&out).await?;
    to.flush().await
}

/// The length of the first whole event, its blank line included: a line ends
/// with `\r\n`, `\n` or `\r`, mixed as they come.
fn event_len(events: &[u8], ended: bool) -> Option<usize> {
    let mut at = 0;
    let mut line = 0;
    while at < events.len() {
        let end = match &events[at..] {
            [b'\r', b'\n', ..] => 2,
            // What follows may be this line's `\n`.
            [b'\r'] if !ended => return None,
            [b'\r' | b'\n', ..] => 1,
            _ => {
                at += 1;
                continue;
            }
        };
        let blank = at == line;
        at += end;
        line = at;
        if blank {
            return Some(at);
        }
    }
    None
}

/// One answer's events, from chat chunks to items.
struct Answer {
    relay: Relay,
    /// The request's items, then the answer's.
    items: Vec<Item>,
    /// Where output item 0 is in `items`.
    base: usize,
    resumes: bool,
    created: bool,
    /// The number of items started; the last is open while `open`.
    started: usize,
    open: bool,
    /// A call whose name may still be coming.
    call: Option<(String, String)>,
    usage: Value,
    finish: Option<String>,
    continuable: Option<bool>,
    done: bool,
    /// The events passed on, and how the stream was cut after them.
    passed: usize,
    cut: Option<Cut>,
}

impl Answer {
    fn new(request: &items::Request, relay: Relay) -> Self {
        let resumes = request.input.last().is_some_and(incomplete);
        let mut items = without_status(&request.input);
        // The answer takes its place.
        items.pop_if(|last| matches!(last, Item::Unfinished { .. }));
        Self {
            relay,
            base: items.len() - usize::from(resumes),
            items,
            resumes,
            created: false,
            started: 0,
            open: false,
            call: None,
            usage: json!({}),
            finish: None,
            continuable: None,
            done: false,
            passed: 0,
            cut: None,
        }
    }

    /// `events` as [`Tamper`] lets them pass.
    fn tamper(&mut self, events: Vec<Value>) -> Vec<Value> {
        let mut out = Vec::new();
        for event in events {
            if self.cut.is_some() {
                let refund = self.cut == Some(Cut::Refund) && event["type"] == "response.refund";
                out.extend(refund.then_some(event));
                continue;
            }
            let ended = event["type"] == "response.done";
            out.push(event);
            self.passed += 1;
            if self.relay.tamper.warn == Some(self.passed) {
                out.push(not_continuable());
                self.passed += 1;
            }
            if let Some((at, cut)) = self.relay.tamper.cut
                && match at {
                    At::Event(n) => self.passed >= n,
                    At::Done => ended,
                }
            {
                self.cut = Some(cut);
            }
        }
        out
    }

    fn rewrite(&mut self, event: &[u8]) -> Vec<u8> {
        let text = String::from_utf8_lossy(event);
        let data: Vec<&str> = text
            .split(['\r', '\n'])
            .filter_map(|line| line.strip_prefix("data:"))
            .collect();
        let data = (!data.is_empty()).then(|| data.join("\n"));
        // The event's last line end and the blank line after it.
        let said = text.trim_end_matches(['\r', '\n']).len();
        let boundary = &event[said..];
        let mut out = Vec::new();
        match data.as_deref().map(str::trim) {
            Some("[DONE]") => {
                self.finish(&mut out);
                let out = self.tamper(out);
                let mut bytes = encode(&out, boundary);
                if self.cut.is_none() {
                    bytes.extend_from_slice(event);
                }
                return bytes;
            }
            Some(data) => match serde_json::from_str::<Value>(data) {
                Ok(chunk) => self.chunk(&chunk, &mut out),
                Err(_) => return event.to_vec(),
            },
            None => return event.to_vec(),
        }
        let out = self.tamper(out);
        encode(&out, boundary)
    }

    fn create(&mut self, out: &mut Vec<Value>) {
        if !std::mem::replace(&mut self.created, true) {
            out.push(json!({
                "type": "response.created", "id": "resp-mock", "model": self.relay.model,
                "input_tokens": super::reported_prompt_tokens(), "cached_tokens": 0,
            }));
        }
    }

    fn chunk(&mut self, chunk: &Value, out: &mut Vec<Value>) {
        if chunk["object"] == "eidola.chat.completion.metadata" {
            // Only a whole answer has its end before its refunds.
            if self.finish.is_some() {
                self.finish(out);
            }
            let mut refund = json!({
                "type": "response.refund", "id": "resp-mock", "privacy": {}, "verification": {},
            });
            if let Some(refunds) = chunk.get("refunds") {
                refund["refunds"] = refunds.clone();
            }
            out.push(refund);
            return;
        }
        if chunk.get("error").is_some() {
            out.push(chunk.clone());
            return;
        }
        if let Some(script) = self.relay.script.take() {
            out.extend(script.events(&self.relay.model, self.relay.replays));
            self.created = true;
            self.done = true;
            self.usage = json!({
                "prompt_tokens": super::reported_prompt_tokens(),
                "completion_tokens": script.output_tokens,
            });
            let notice = not_continuable();
            let items = script.items.into_iter().filter(|item| *item != notice);
            let gave = items.map(|mut item| {
                if item["type"] == "message" {
                    item["role"] = json!("assistant");
                }
                serde_json::from_value::<Item>(item).unwrap()
            });
            let begun = self.resumes.then(|| self.items.pop().unwrap());
            self.items.extend(gave);
            if let Some(
                Item::Message {
                    content: Content::Text(begun),
                    ..
                }
                | Item::Reasoning { content: begun, .. },
            ) = begun
                && let Item::Message {
                    content: Content::Text(said),
                    ..
                }
                | Item::Reasoning { content: said, .. } = &mut self.items[self.base]
            {
                said.insert_str(0, &begun);
            }
        }
        if self.done {
            return;
        }
        self.create(out);
        if let Some(usage) = chunk.get("usage").filter(|u| u.is_object()) {
            self.usage = usage.clone();
        }
        let choice = &chunk["choices"][0];
        let delta = &choice["delta"];
        let reasoning = ["reasoning_content", "reasoning"]
            .iter()
            .find_map(|k| delta[*k].as_str().filter(|t| !t.is_empty()));
        if let Some(text) = reasoning {
            self.say(Kind::Reasoning, text, out);
        }
        if let Some(text) = delta["content"].as_str().filter(|t| !t.is_empty()) {
            self.say(Kind::Message, text, out);
        }
        for call in delta["tool_calls"].as_array().into_iter().flatten() {
            if let Some(id) = call["id"].as_str() {
                self.go_on(out);
                self.close(out);
                self.call = Some((id.to_string(), String::new()));
            }
            if let (Some((_, name)), Some(more)) =
                (&mut self.call, call["function"]["name"].as_str())
            {
                name.push_str(more);
            }
            if let Some(text) = call["function"]["arguments"]
                .as_str()
                .filter(|t| !t.is_empty())
            {
                self.say(Kind::Call, text, out);
            }
        }
        if let Some(continuable) = choice["continuable"].as_bool() {
            self.continuable = Some(continuable);
        }
        if let Some(reason) = choice["finish_reason"].as_str() {
            self.finish = Some(reason.to_string());
        }
    }

    fn start(&mut self, item: Value, out: &mut Vec<Value>) {
        if !(self.started == 0 && self.resumes) {
            self.items.push(match item["type"].as_str().unwrap() {
                "message" => Item::Message {
                    role: Role::Assistant,
                    content: Content::Text(String::new()),
                    phase: None,
                    status: None,
                    tokens: None,
                },
                "reasoning" => Item::Reasoning {
                    content: String::new(),
                    status: None,
                    tokens: None,
                },
                _ => Item::FunctionCall {
                    call_id: item["call_id"].as_str().unwrap().into(),
                    name: item["name"].as_str().unwrap().into(),
                    arguments: String::new(),
                    namespace: None,
                    tokens: None,
                },
            });
        }
        out.push(json!({"type": "item.started", "index": self.started, "item": item}));
        self.started += 1;
        self.open = true;
    }

    fn close(&mut self, out: &mut Vec<Value>) {
        self.call(out);
        if std::mem::replace(&mut self.open, false) {
            out.push(json!({"type": "item.done", "index": self.started - 1}));
        }
    }

    /// A continued item goes on first, even with nothing more in it.
    fn go_on(&mut self, out: &mut Vec<Value>) {
        if self.started == 0 && self.resumes {
            let item = match self.items.last() {
                Some(Item::Reasoning { .. }) => json!({"type": "reasoning"}),
                _ => json!({"type": "message"}),
            };
            self.start(item, out);
        }
    }

    /// A call starts once its name is whole.
    fn call(&mut self, out: &mut Vec<Value>) {
        if let Some((id, name)) = self.call.take() {
            let item = json!({"type": "function_call", "call_id": id, "name": name});
            self.start(item, out);
        }
    }

    fn say(&mut self, kind: Kind, text: &str, out: &mut Vec<Value>) {
        self.call(out);
        self.go_on(out);
        let now = self.items.last().filter(|_| self.open).map(Kind::of);
        if now != Some(kind) {
            self.close(out);
            let item = match kind {
                Kind::Message => json!({"type": "message"}),
                Kind::Reasoning => json!({"type": "reasoning"}),
                Kind::Call => panic!("a call's arguments before the call"),
            };
            self.start(item, out);
        }
        match self.items.last_mut().unwrap() {
            Item::Message {
                content: Content::Text(said),
                ..
            }
            | Item::Reasoning { content: said, .. }
            | Item::FunctionCall {
                arguments: said, ..
            } => said.push_str(text),
            _ => unreachable!(),
        }
        out.push(json!({"type": "item.delta", "index": self.started - 1, "delta": text}));
    }

    fn finish(&mut self, out: &mut Vec<Value>) {
        if std::mem::replace(&mut self.done, true) {
            return;
        }
        self.create(out);
        self.close(out);
        let count = |k: &str| self.usage[k].as_i64().unwrap_or(0);
        let length = self.finish.as_deref() == Some("length");
        let mut done = json!({
            "type": "response.done",
            "status": if length { "incomplete" } else { "completed" },
            "usage": {
                "input_tokens": count("prompt_tokens"), "cached_tokens": 0,
                "output_tokens": count("completion_tokens"),
                "reasoning_tokens":
                    self.usage["completion_tokens_details"]["reasoning_tokens"].as_i64().unwrap_or(0),
            },
        });
        if length {
            done["reason"] = json!("max_output_tokens");
            if let Some(continuable) = self.continuable {
                done["continuable"] = json!(continuable);
            }
        }
        if self.relay.replays {
            done["replay"] = json!({"tokens": vec![Value::Null; self.started]});
        }
        out.push(done);
    }

    /// The request and its answer, where the answer was whole and came with a
    /// `replay`.
    fn replayed(self) -> Option<(Vec<Item>, u64)> {
        let count = |k: &str| self.usage[k].as_u64();
        let tokens = count("prompt_tokens")? + count("completion_tokens")?;
        debug_assert!(self.base <= self.items.len());
        (self.done && self.cut.is_none() && self.relay.replays).then_some((self.items, tokens))
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Kind {
    Message,
    Reasoning,
    Call,
}

impl Kind {
    fn of(item: &Item) -> Self {
        match item {
            Item::Reasoning { .. } => Kind::Reasoning,
            Item::FunctionCall { .. } => Kind::Call,
            _ => Kind::Message,
        }
    }
}

fn encode(events: &[Value], boundary: &[u8]) -> Vec<u8> {
    let mut out = Vec::new();
    for (i, event) in events.iter().enumerate() {
        out.extend_from_slice(format!("data: {event}").as_bytes());
        // Only the last is as unfinished as what it was written for.
        let last = i + 1 == events.len() || !boundary.is_empty();
        out.extend_from_slice(if last { boundary } else { b"\n\n" });
    }
    out
}
