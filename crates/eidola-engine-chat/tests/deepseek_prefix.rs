//! When the next DeepSeek-V4.1 turn's prompt extends this one's, in ids: what
//! a declared cached prefix relies on.
//!
//! A client declares only an earlier new-turn prompt (an anchor), rounded down
//! to a quantum strictly below its length
//! (`eidola_common::engine_protocol::declarable_cached_tokens`), so a later
//! request is served from the cache when its prompt begins with every id of
//! the anchor's but the last. The format meets that in every setting:
//!
//! - **Reasoning kept** (`drop_thinking: false`, or tools declared, which
//!   override it, or chat mode, which writes no reasoning): the next prompt is
//!   this prompt and the model's whole output, then more.
//! - **Reasoning dropped** (`drop_thinking: true`, the reference's default,
//!   without tools, in thinking mode): a new user message drops the earlier
//!   turns' reasoning and reopens their answers with `<｜Assistant｜></think>`
//!   instead of `<｜Assistant｜><think>`, so the next prompt is this prompt but
//!   its final id, then more: never past it into the output.
//!
//! A turn is simulated end to end: the prompt is encoded, the model's output is
//! what the encoder renders for the assistant turn after it (a model that
//! writes its trained form, ending with `<｜end▁of▁sentence｜>`), the output
//! parser reads it, and the client sends back what was given out (reasoning
//! included, calls with their arguments as JSON text) with the next messages.

use std::io::Read;
use std::path::PathBuf;
use std::sync::LazyLock;

use eidola_engine_chat::deepseek::{self, EncodeOptions};
use eidola_engine_chat::{
    ChatFormat, ChatInput, OutputConfig, OutputParser, PrefixedCallIds, StopCause, Tokenizer, json,
};
use serde_json::{Value, json};

static TOKENIZER: LazyLock<Tokenizer> = LazyLock::new(|| {
    let fixtures = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/deepseek");
    let compressed = std::fs::read(fixtures.join("tokenizer.json.gz")).unwrap();
    let mut tokenizer_json = Vec::new();
    flate2::read::GzDecoder::new(compressed.as_slice())
        .read_to_end(&mut tokenizer_json)
        .unwrap();
    let config = std::fs::read(fixtures.join("config.json")).unwrap();
    Tokenizer::for_format(ChatFormat::DeepSeekV4_1, &tokenizer_json, &config).unwrap()
});

fn id_of(token: &str) -> u32 {
    let ids = TOKENIZER.encode(token).unwrap();
    assert_eq!(ids.len(), 1, "{token} is one id");
    ids[0]
}

fn tools() -> Value {
    json!([{"type": "function", "function": {"name": "lookup", "parameters": {
        "type": "object",
        "properties": {"query": {"type": "string"}, "limit": {"type": "integer"},
                       "opts": {"type": "object"}}}}}])
}

/// How a conversation is encoded: the thinking mode, `drop_thinking`, and
/// whether the request declares [`tools`].
#[derive(Clone, Copy, Debug)]
struct Session {
    thinking: bool,
    drop_thinking: bool,
    tools: bool,
}

impl Session {
    fn all() -> impl Iterator<Item = Session> {
        [true, false].into_iter().flat_map(|thinking| {
            [true, false].into_iter().flat_map(move |drop_thinking| {
                [true, false].map(|tools| Session {
                    thinking,
                    drop_thinking,
                    tools,
                })
            })
        })
    }

    /// Whether the earlier turns' reasoning stays in the prompt.
    fn keeps_reasoning(self) -> bool {
        !self.drop_thinking || self.tools || !self.thinking
    }

    fn encode(self, messages: &Value, continuing: Option<&'static str>) -> Vec<u32> {
        let tools = self.tools.then(|| tools().to_string());
        let input = ChatInput::from_json(&messages.to_string(), tools.as_deref()).unwrap();
        let options = EncodeOptions {
            drop_thinking: self.drop_thinking,
            continue_final_message: continuing,
            ..EncodeOptions::new(self.thinking)
        };
        TOKENIZER
            .encode_prompt(&deepseek::encode(&input, options).unwrap())
            .unwrap()
    }

    fn parser(self, continuing: Option<&'static str>) -> OutputParser {
        let schemas = self
            .tools
            .then(|| deepseek::tool_schemas(&json::parse(&tools().to_string()).unwrap()).unwrap());
        OutputParser::new(
            OutputConfig::deepseek_v4_1(self.thinking, schemas).continuing_in(continuing),
            PrefixedCallIds("call_".into()),
        )
    }

    /// The prompt for `messages`, and the ids a model in its trained form
    /// generates for `reply` after it, its `<｜end▁of▁sentence｜>` included.
    fn generate(self, messages: &Value, reply: &Value) -> (Vec<u32>, Vec<u32>) {
        let prompt = self.encode(messages, None);
        let full = self.encode(&push(messages, std::slice::from_ref(reply)), None);
        assert!(full.starts_with(&prompt), "the reply extends the prompt");
        assert!(TOKENIZER.is_eos(*full.last().unwrap()));
        (prompt.clone(), full[prompt.len()..].to_vec())
    }

    /// What the parser gives out for `generated` (ending in an EOS, which the
    /// engine stops on and never parses, or cut by the token limit), as the
    /// reasoning, content and calls the client keeps.
    fn parse(self, generated: &[u32], continuing: Option<&'static str>) -> Parsed {
        let (text, cause) = match generated.split_last() {
            Some((&last, text)) if TOKENIZER.is_eos(last) => (text, StopCause::EndOfSequence),
            _ => (generated, StopCause::MaxTokens),
        };
        let mut parser = self.parser(continuing);
        let mut parsed = Parsed::default();
        for &id in text {
            parsed.add(parser.push_token(&TOKENIZER, id).unwrap());
        }
        parsed.add(parser.finish(cause).0);
        parsed
    }

    /// One turn: the prompt, the ids generated for `reply`, and the message the
    /// client sends back.
    fn turn(self, messages: &Value, reply: &Value) -> (Vec<u32>, Vec<u32>, Value) {
        let (prompt, generated) = self.generate(messages, reply);
        let returned = self.parse(&generated, None).message();
        (prompt, generated, returned)
    }
}

#[derive(Debug, Default)]
struct Parsed {
    reasoning: String,
    content: String,
    calls: Vec<Value>,
}

impl Parsed {
    fn add(&mut self, delta: eidola_engine_chat::ChatDelta) {
        self.reasoning.push_str(&delta.reasoning_content);
        self.content.push_str(&delta.content);
        self.calls
            .extend(delta.tool_calls.iter().map(|call| call.to_openai()));
    }

    /// The assistant message a client sends back.
    fn message(&self) -> Value {
        let mut message = json!({"role": "assistant", "content": self.content});
        if !self.reasoning.is_empty() {
            message["reasoning_content"] = json!(self.reasoning);
        }
        if !self.calls.is_empty() {
            message["tool_calls"] = Value::Array(self.calls.clone());
        }
        message
    }

    /// One tool result per call, in reverse order (the encoder writes them in
    /// the calls' order).
    fn results(&self) -> Vec<Value> {
        self.calls
            .iter()
            .rev()
            .map(|call| json!({"role": "tool", "tool_call_id": call["id"], "content": "ok"}))
            .collect()
    }
}

fn push(messages: &Value, more: &[Value]) -> Value {
    let mut out = messages.as_array().unwrap().clone();
    out.extend_from_slice(more);
    Value::Array(out)
}

fn call(query: &str, extra: Value) -> Value {
    let mut arguments = json!({"query": query});
    arguments
        .as_object_mut()
        .unwrap()
        .extend(extra.as_object().unwrap().clone());
    json!({"type": "function", "function": {"name": "lookup", "arguments": arguments.to_string()}})
}

/// Replies in the model's trained form; those with calls only where tools are
/// declared, and none with reasoning in chat mode.
fn replies(session: Session) -> Vec<Value> {
    let mut replies = vec![
        json!({"role": "assistant", "content": "Paris.", "reasoning_content": "Capital of France."}),
        json!({"role": "assistant", "content": "答案 😀 ạ̈\n\nwith  inner   space\n",
               "reasoning_content": "多行\n\n思考 "}),
        json!({"role": "assistant", "content": "Text that spells </think> and <think> as text."}),
        json!({"role": "assistant", "content": "No reasoning."}),
    ];
    if session.tools {
        replies.push(json!({"role": "assistant", "content": "", "reasoning_content": "Look both up.",
            "tool_calls": [call("fox", json!({"limit": 3})), call("dog", json!({"opts": {"b": [1, "x"], "a": null}}))]}));
        replies.push(json!({"role": "assistant", "content": "Checking.",
            "tool_calls": [call("{\"looks\": \"like json\"}", json!({}))]}));
    }
    if !session.thinking {
        for reply in &mut replies {
            reply.as_object_mut().unwrap().remove("reasoning_content");
        }
    }
    replies
}

/// For every reply, in every setting: the next prompt (a new user message, or
/// the results of the reply's calls) begins with this prompt but its last id;
/// where the reasoning is kept, with this prompt and the whole output; where
/// it is dropped, with neither.
#[test]
fn next_turn_extends_prompt_and_output_where_reasoning_is_kept() {
    let start =
        json!([{"role": "system", "content": "Be brief."}, {"role": "user", "content": "Go."}]);
    for session in Session::all() {
        for reply in replies(session) {
            let label = format!("{session:?} {reply}");
            let (prompt, generated, returned) = session.turn(&start, &reply);
            let parsed = session.parse(&generated, None);
            assert_eq!(returned["content"], reply["content"], "{label}");
            assert_eq!(
                returned.get("reasoning_content"),
                reply.get("reasoning_content"),
                "{label}"
            );
            let after = if parsed.calls.is_empty() {
                vec![json!({"role": "user", "content": "And then?"})]
            } else {
                parsed.results()
            };
            let next = session.encode(&push(&start, &[vec![returned], after].concat()), None);
            let extended = [prompt.clone(), generated.clone()].concat();
            assert!(next.starts_with(&prompt[..prompt.len() - 1]), "{label}");
            // A tool round keeps the reasoning whatever `drop_thinking` says: its
            // results open no user turn.
            let kept = session.keeps_reasoning() || !parsed.calls.is_empty();
            assert_eq!(next.starts_with(&extended), kept, "{label}");
            assert_eq!(next.starts_with(&prompt), kept, "{label}");
        }
    }
}

/// A conversation of user turns and tool rounds, turn after turn: where the
/// reasoning is kept, every prompt extends the one before and its output; where
/// it is dropped, every prompt extends the one before but its last id, the
/// thinking-mode header `<think>` that the next prompt writes as `</think>`.
#[test]
fn a_conversation_extends_turn_after_turn() {
    let think_start = id_of(deepseek::THINK_START);
    let think_end = id_of(deepseek::THINK_END);
    for session in Session::all() {
        let mut script = replies(session);
        // A tool round where tools are declared, then answers after user turns.
        script.rotate_right(usize::from(session.tools) * 2);
        let mut messages =
            json!([{"role": "system", "content": "Be brief."}, {"role": "user", "content": "Go."}]);
        for (n, reply) in script.iter().enumerate() {
            let label = format!("{session:?} turn {n}");
            let (prompt, generated, returned) = session.turn(&messages, reply);
            let parsed = session.parse(&generated, None);
            let after = if parsed.calls.is_empty() {
                vec![json!({"role": "user", "content": format!("Turn {n}?")})]
            } else {
                parsed.results()
            };
            messages = push(&messages, &[vec![returned], after].concat());
            let next = session.encode(&messages, None);
            let extended = [prompt.clone(), generated].concat();
            if session.keeps_reasoning() || !parsed.calls.is_empty() {
                assert!(next.starts_with(&extended), "{label}");
            } else {
                let end = prompt.len() - 1;
                assert!(next.starts_with(&prompt[..end]), "{label}");
                assert_eq!(
                    (prompt[end], next[end]),
                    (think_start, think_end),
                    "{label}"
                );
            }
        }
    }
}

/// An answer cut by its limit, continued (the reasoning, then the answer), and
/// followed by a new user message: each continued prompt is the original prompt
/// and the ids generated so far, the joined output is the reply, and the next
/// turn's prompt begins with the original prompt but its last id (the anchor
/// it declares, a continuation never being one). Where the reasoning is kept it
/// also extends every continued prompt and the whole output; where it is
/// dropped, none of them.
#[test]
fn a_continued_answer_then_a_new_turn() {
    let start = json!([{"role": "user", "content": "Explain the tides."}]);
    let reply = json!({"role": "assistant", "reasoning_content": "The moon pulls the oceans; the sun adds a smaller pull.",
                       "content": "The tides are driven mainly by the Moon. 潮汐主要由月球引起。"});
    let think_end = id_of(deepseek::THINK_END);
    for session in Session::all().filter(|s| !s.tools) {
        let mut reply = reply.clone();
        if !session.thinking {
            reply.as_object_mut().unwrap().remove("reasoning_content");
        }
        let (prompt, generated) = session.generate(&start, &reply);
        // Cut once inside the reasoning (thinking mode) and once inside the answer.
        let answer_at = generated
            .iter()
            .position(|&id| id == think_end)
            .map_or(0, |i| i + 1);
        let mut cuts = vec![answer_at + 3];
        if session.thinking {
            cuts.insert(0, 4);
        }
        let mut parsed = Parsed::default();
        let (mut from, mut continuing) = (0, None);
        let mut continued_prompts = Vec::new();
        for &to in &cuts {
            let part = session.parse(&generated[from..to], continuing);
            parsed.reasoning.push_str(&part.reasoning);
            parsed.content.push_str(&part.content);
            let field = if parsed.content.is_empty() {
                "reasoning_content"
            } else {
                "content"
            };
            let partial = json!({"role": "assistant", "reasoning_content": parsed.reasoning,
                                 "content": parsed.content});
            let continued = session.encode(&push(&start, &[partial]), Some(field));
            assert_eq!(
                continued,
                [&prompt[..], &generated[..to]].concat(),
                "{session:?} cut at {to}"
            );
            continued_prompts.push(continued);
            (from, continuing) = (to, Some(field));
        }
        let rest = session.parse(&generated[from..], continuing);
        parsed.reasoning.push_str(&rest.reasoning);
        parsed.content.push_str(&rest.content);
        assert_eq!(parsed.message()["content"], reply["content"]);
        assert_eq!(
            parsed.message().get("reasoning_content"),
            reply.get("reasoning_content")
        );

        let next = session.encode(
            &push(
                &start,
                &[parsed.message(), json!({"role": "user", "content": "And?"})],
            ),
            None,
        );
        let label = format!("{session:?}");
        assert!(next.starts_with(&prompt[..prompt.len() - 1]), "{label}");
        let kept = session.keeps_reasoning();
        assert_eq!(
            next.starts_with(&[prompt.clone(), generated.clone()].concat()),
            kept,
            "{label}"
        );
        for continued in &continued_prompts {
            assert_eq!(next.starts_with(continued), kept, "{label}");
        }
    }
}
