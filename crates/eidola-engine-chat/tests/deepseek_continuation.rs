//! A continued DeepSeek-V4.1 message resumes exactly where its generation
//! stopped.
//!
//! The encoder writes an assistant message's reasoning and content verbatim
//! and opens the reasoning in the prompt itself (`<｜Assistant｜><think>` in
//! thinking mode, `<｜Assistant｜></think>` in chat mode), so a continued
//! prompt is the original request's prompt followed by what the model
//! generated, as text and (for generations sampled as their own canonical
//! encoding, as here) as tokens: the engine's prefix cache can serve it whole
//! and the model reads exactly the sequence it would have kept reading. The
//! output of the continuation, parsed from where the prompt ended, joins the
//! partial output into the reasoning, answer and calls an uninterrupted
//! generation would have produced. Wherever the parser says otherwise, the
//! cut is not offered as continuable.

use std::io::Read;
use std::ops::Range;
use std::path::PathBuf;
use std::sync::LazyLock;

use eidola_engine_chat::deepseek::{self, EncodeOptions};
use eidola_engine_chat::{
    ChatError, ChatFormat, ChatInput, OutputConfig, OutputParser, PrefixedCallIds, Prompt,
    StopCause, Tokenizer, ToolSchemas,
};
use serde_json::{Value, json};

fn fixtures() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/deepseek")
}

static TOKENIZER: LazyLock<Tokenizer> = LazyLock::new(|| {
    let compressed = std::fs::read(fixtures().join("tokenizer.json.gz")).unwrap();
    let mut tokenizer_json = Vec::new();
    flate2::read::GzDecoder::new(compressed.as_slice())
        .read_to_end(&mut tokenizer_json)
        .unwrap();
    let config = std::fs::read(fixtures().join("config.json")).unwrap();
    Tokenizer::for_format(ChatFormat::DeepSeekV4_1, &tokenizer_json, &config).unwrap()
});

const QUESTION: &str = "Explain the tides.";

fn options(thinking: bool, continuing: Option<&'static str>) -> EncodeOptions {
    EncodeOptions {
        continue_final_message: continuing,
        ..EncodeOptions::new(thinking)
    }
}

fn input(messages: &Value, tools: Option<&Value>) -> ChatInput {
    ChatInput::from_json(
        &messages.to_string(),
        tools.map(Value::to_string).as_deref(),
    )
    .unwrap()
}

/// The prompt of a new turn answering [`QUESTION`].
fn original(thinking: bool, tools: Option<&Value>) -> String {
    let messages = json!([{"role": "user", "content": QUESTION}]);
    deepseek::encode(&input(&messages, tools), options(thinking, None))
        .unwrap()
        .into_text()
}

/// The field a client continues: the answer once there is any, the reasoning
/// before.
fn field_for(content: &str) -> &'static str {
    if content.is_empty() {
        "reasoning_content"
    } else {
        "content"
    }
}

/// The prompt of a request continuing `reasoning` and `content` so far, and the
/// field it continues — the rule a client follows.
fn continued(
    thinking: bool,
    tools: Option<&Value>,
    reasoning: &str,
    content: &str,
) -> (Prompt, &'static str) {
    let field = field_for(content);
    let messages = json!([
        {"role": "user", "content": QUESTION},
        {"role": "assistant", "reasoning_content": reasoning, "content": content},
    ]);
    let prompt = deepseek::encode(&input(&messages, tools), options(thinking, Some(field)))
        .expect("a continuation the client would send renders");
    (prompt, field)
}

/// The prompt of a request that goes on from what `cut` gave out, and what its output is
/// read from: the field of the message it continues, or the raw text after it.
fn gone_on(
    thinking: bool,
    tools: Option<&Value>,
    cut: &Parsed,
) -> (Prompt, &'static str, Option<String>) {
    let Some(raw) = &cut.unfinished else {
        let (prompt, field) = continued(thinking, tools, &cut.reasoning, &cut.content);
        return (prompt, field, None);
    };
    let calls: Vec<Value> = (cut.calls.iter())
        .map(|(name, arguments)| json!({"function": {"name": name, "arguments": arguments}}))
        .collect();
    let messages = json!([
        {"role": "user", "content": QUESTION},
        {"role": "assistant", "reasoning_content": cut.reasoning, "content": cut.content,
            "tool_calls": calls},
    ]);
    let prompt =
        deepseek::encode_unfinished(&input(&messages, tools), options(thinking, None), raw)
            .expect("an unfinished block the client would send renders");
    (prompt, "content", Some(raw.clone()))
}

/// What a parse gave out, and its verdicts.
#[derive(Debug, Default)]
struct Parsed {
    reasoning: String,
    content: String,
    calls: Vec<(String, String)>,
    /// [`OutputParser::resumes_exactly`].
    exact: bool,
    /// [`OutputParser::unfinished`].
    unfinished: Option<String>,
}

fn parser(
    thinking: bool,
    tools: Option<ToolSchemas>,
    continuing: Option<&'static str>,
) -> OutputParser {
    OutputParser::new(
        OutputConfig::deepseek_v4_1(thinking, tools).continuing_in(continuing),
        PrefixedCallIds("call_".into()),
    )
}

fn finished(mut parser: OutputParser, mut parsed: Parsed, cause: StopCause) -> Parsed {
    let (tail, _) = parser.finish(cause);
    parsed.reasoning.push_str(&tail.reasoning_content);
    parsed.content.push_str(&tail.content);
    parsed
        .calls
        .extend(tail.tool_calls.into_iter().map(|c| (c.name, c.arguments)));
    parsed.exact = parser.resumes_exactly();
    parsed.unfinished = parser.unfinished().map(str::to_string);
    parsed
}

/// Parses output text as a response cut by its ceiling.
fn parse_text(
    text: &str,
    thinking: bool,
    tools: Option<ToolSchemas>,
    continuing: Option<&'static str>,
) -> Parsed {
    parse_after(None, text, thinking, tools, continuing)
}

/// [`parse_text`] of an output that goes on from a raw text, and whether after calls.
fn parse_after(
    raw: Option<(&str, bool)>,
    text: &str,
    thinking: bool,
    tools: Option<ToolSchemas>,
    continuing: Option<&'static str>,
) -> Parsed {
    let mut p = parser(thinking, tools, continuing);
    let mut delta = raw.map_or_else(Default::default, |(raw, called)| p.resume(raw, called));
    let more = p.push_text(text);
    delta.reasoning_content.push_str(&more.reasoning_content);
    delta.content.push_str(&more.content);
    delta.tool_calls.extend(more.tool_calls);
    let parsed = Parsed {
        reasoning: delta.reasoning_content,
        content: delta.content,
        calls: delta
            .tool_calls
            .into_iter()
            .map(|c| (c.name, c.arguments))
            .collect(),
        ..Parsed::default()
    };
    finished(p, parsed, StopCause::MaxTokens)
}

/// Parses output tokens as serving does: special tokens skipped, and the verdict on
/// the added tokens sampled as well as the text.
fn parse_tokens(
    ids: &[u32],
    thinking: bool,
    continuing: Option<&'static str>,
    cause: StopCause,
) -> Parsed {
    let tokenizer = &*TOKENIZER;
    let mut p = parser(thinking, None, continuing);
    let mut parsed = Parsed::default();
    for &id in ids {
        let delta = p.push_token(tokenizer, id).unwrap();
        parsed.reasoning.push_str(&delta.reasoning_content);
        parsed.content.push_str(&delta.content);
    }
    finished(p, parsed, cause)
}

const THINKING_GENERATIONS: [&str; 5] = [
    "The moon's gravity pulls the oceans; the sun adds a smaller pull.\n\nSo: two bulges.</think>The tides are driven mainly by the Moon. 潮汐主要由月球引起。",
    "Short.</think>\n\nAnswer with a paragraph break.\n\n- and a list",
    "</think>No reasoning at all, straight to the answer.",
    "Only reasoning, and the ceiling arrives before any answer",
    "<think> is only text here.</think>Answer.",
];

const CHAT_GENERATIONS: [&str; 2] = [
    "The tides are driven mainly by the Moon. 潮汐主要由月球引起。",
    "\n\nA leading blank line, then </think> as text.",
];

fn generations(thinking: bool) -> &'static [&'static str] {
    if thinking {
        &THINKING_GENERATIONS
    } else {
        &CHAT_GENERATIONS
    }
}

/// Cut a generation after every one of its tokens and continue it from there,
/// in thinking and in chat mode: wherever the parser says the cut continues
/// exactly (as text and as tokens), the continued prompt is the original prompt
/// followed by precisely the cut text, and its tokens are the uninterrupted
/// sequence's; and wherever it says not, the continued prompt is not that. The
/// partial output joined to the continuation's output is the uninterrupted
/// output either way.
///
/// Right after `</think>` with no answer yet, the cut goes on from an empty raw text. The
/// cuts the parser refuses are those after a `<think>` the model wrote as text.
#[test]
fn a_generation_cut_after_any_token_continues_into_the_same_output() {
    let tokenizer = &*TOKENIZER;
    let (mut cuts, mut refused) = (0, 0);
    for thinking in [true, false] {
        let original = original(thinking, None);
        let original_ids = tokenizer.encode(&original).unwrap();
        for generation in generations(thinking) {
            let whole = format!("{original}{generation}");
            let whole_ids = tokenizer.encode(&whole).unwrap();
            assert!(
                whole_ids.starts_with(&original_ids),
                "the original prompt's tokens are a prefix of the whole sequence"
            );
            let generated = &whole_ids[original_ids.len()..];
            let uninterrupted = parse_tokens(generated, thinking, None, StopCause::EndOfSequence);
            let parsed_back = match (thinking, generation.contains("</think>")) {
                (true, true) => format!(
                    "{}</think>{}",
                    uninterrupted.reasoning, uninterrupted.content
                ),
                _ => format!("{}{}", uninterrupted.reasoning, uninterrupted.content),
            };
            assert_eq!(&parsed_back, generation);
            for k in 1..generated.len() {
                let cut_text = tokenizer.decode(&generated[..k], false).unwrap();
                if !generation.starts_with(&cut_text) {
                    // A cut inside a multi-byte character; the model's output
                    // is whole characters.
                    continue;
                }
                let cut = parse_tokens(&generated[..k], thinking, None, StopCause::MaxTokens);
                let (prompt, field, _) = gone_on(thinking, None, &cut);
                let label =
                    format!("cut after {k} tokens of {generation:?} (thinking: {thinking})");
                let prompt_ids = tokenizer.encode_prompt(&prompt).unwrap();
                // **The invariant continuation is offered under**, as text and
                // as tokens: the continued prompt is the original prompt and
                // the cut, its text, and its tokens the very tokens sampled.
                assert_eq!(
                    parse_text(&cut_text, thinking, None, None).exact,
                    prompt.text() == format!("{original}{cut_text}"),
                    "{label}"
                );
                assert_eq!(
                    cut.exact,
                    prompt_ids == whole_ids[..original_ids.len() + k],
                    "{label}"
                );
                if !cut.exact {
                    refused += 1;
                }
                assert!(
                    whole.starts_with(prompt.text()),
                    "{label}: {:?} is not a prefix",
                    prompt.text()
                );
                let rest = &whole[prompt.text().len()..];
                let resumed = parse_text(rest, thinking, None, Some(field));
                assert_eq!(
                    format!("{}{}", cut.reasoning, resumed.reasoning),
                    uninterrupted.reasoning,
                    "cut after {k}: reasoning"
                );
                assert_eq!(
                    format!("{}{}", cut.content, resumed.content),
                    uninterrupted.content,
                    "cut after {k}: content"
                );
                cuts += 1;
            }
        }
    }
    assert!(cuts > 60, "only {cuts} cuts checked");
    assert!(refused >= 1, "only {refused} cuts refused");
}

/// A generation continued again and again: each request continues what the
/// ones before it gave out, joined, and is cut by its ceiling a few tokens on.
/// Every continued prompt is the original prompt followed by everything
/// generated so far, in text and tokens, and the pieces join into the
/// uninterrupted output. A cut the parser refuses ends no request: the request
/// it falls in runs on to the next cut.
#[test]
fn a_generation_continued_many_times_joins_into_the_same_output() {
    let tokenizer = &*TOKENIZER;
    let mut chained = 0;
    for thinking in [true, false] {
        let original = original(thinking, None);
        let original_ids = tokenizer.encode(&original).unwrap();
        for generation in generations(thinking) {
            let whole_ids = tokenizer
                .encode(&format!("{original}{generation}"))
                .unwrap();
            let generated = &whole_ids[original_ids.len()..];
            let uninterrupted = parse_tokens(generated, thinking, None, StopCause::EndOfSequence);
            for step in [1, 2, 3, 5] {
                if generation.starts_with("<think>") {
                    // Sampled as its added token, which no continuation repeats.
                    continue;
                }
                let (mut reasoning, mut content) = (String::new(), String::new());
                let mut continuing = None;
                let (mut from, mut requests) = (0, 1);
                for to in (from + step..generated.len()).step_by(step) {
                    let cut = parse_tokens(
                        &generated[from..to],
                        thinking,
                        continuing,
                        StopCause::MaxTokens,
                    );
                    if !cut.exact {
                        continue;
                    }
                    reasoning.push_str(&cut.reasoning);
                    content.push_str(&cut.content);
                    let so_far = Parsed {
                        reasoning: reasoning.clone(),
                        content: content.clone(),
                        ..cut
                    };
                    let (prompt, field, _) = gone_on(thinking, None, &so_far);
                    assert_eq!(
                        tokenizer.encode_prompt(&prompt).unwrap(),
                        whole_ids[..original_ids.len() + to],
                        "{generation:?} cut at {to} by {step}"
                    );
                    assert_eq!(
                        prompt.text(),
                        format!(
                            "{original}{}",
                            tokenizer.decode(&generated[..to], false).unwrap()
                        )
                    );
                    continuing = Some(field);
                    from = to;
                    requests += 1;
                }
                let last = parse_tokens(
                    &generated[from..],
                    thinking,
                    continuing,
                    StopCause::EndOfSequence,
                );
                assert_eq!(
                    format!("{reasoning}{}", last.reasoning),
                    uninterrupted.reasoning
                );
                assert_eq!(
                    format!("{content}{}", last.content),
                    uninterrupted.content,
                    "{generation:?} by {step}"
                );
                chained += requests;
            }
        }
    }
    assert!(chained > 100, "only {chained} continued requests");
}

/// Continuing the answer ends the prompt after it (after the reasoning and its
/// `</think>` in thinking mode), and continuing the reasoning ends it inside
/// the open reasoning block; neither ends with `<｜end▁of▁sentence｜>`. The
/// continued content is what the reference renders for the same message
/// marked `wo_eos`.
#[test]
fn a_continued_prompt_ends_inside_the_field_it_continues() {
    let text = |thinking, reasoning: &str, content: &str| {
        continued(thinking, None, reasoning, content).0.into_text()
    };
    let thinking = original(true, None);
    assert!(thinking.ends_with("<｜Assistant｜><think>"));
    assert_eq!(
        text(true, "pulls", "The tides"),
        format!("{thinking}pulls</think>The tides")
    );
    assert_eq!(text(true, "pulls", ""), format!("{thinking}pulls"));
    assert_eq!(
        text(true, "", "The tides"),
        format!("{thinking}</think>The tides")
    );
    let chat = original(false, None);
    assert!(chat.ends_with("<｜Assistant｜></think>"));
    assert_eq!(text(false, "", "The tides"), format!("{chat}The tides"));
    // Chat mode writes no reasoning, continued or not.
    assert_eq!(
        text(false, "pulls", "The tides"),
        format!("{chat}The tides")
    );

    for thinking in [true, false] {
        let messages = json!([
            {"role": "user", "content": QUESTION},
            {"role": "assistant", "reasoning_content": "pulls", "content": "The tides"},
        ]);
        let mut reference = messages.clone();
        reference[1]["wo_eos"] = true.into();
        let continued =
            deepseek::encode(&input(&messages, None), options(thinking, Some("content"))).unwrap();
        let rendered = deepseek::encode(&input(&reference, None), options(thinking, None)).unwrap();
        assert_eq!(continued.text(), rendered.text(), "thinking: {thinking}");
        assert_eq!(continued.data_spans(), rendered.data_spans());
    }

    // The data spans: the continued fields are request data, the `</think>`
    // between them the encoder's own.
    let (prompt, _) = continued(true, None, "r</think>", "<think>c");
    let spans: Vec<&str> = prompt
        .data_spans()
        .iter()
        .map(|s| &prompt.text()[s.clone()])
        .collect();
    assert_eq!(spans, [QUESTION, "r</think>", "<think>c"]);
    let ids = TOKENIZER.encode_prompt(&prompt).unwrap();
    let think_end = TOKENIZER.encode("</think>").unwrap();
    assert_eq!(think_end.len(), 1);
    assert_eq!(
        ids.iter().filter(|&&id| id == think_end[0]).count(),
        1,
        "only the encoder's own `</think>` is the control token"
    );
}

/// A continuation in a longer conversation: earlier reasoning is dropped up to
/// the last user turn exactly as for a new turn, the continued message keeps
/// its own, and a turn of tool results or a mid-conversation system message
/// opens the turn it continues as it opens a new one.
#[test]
fn a_continuation_extends_the_new_turn_prompt_of_its_conversation() {
    let tools =
        json!([{"type": "function", "function": {"name": "f", "parameters": {"type": "object"}}}]);
    let call = json!({"role": "assistant", "reasoning_content": "call it", "content": "", "tool_calls": [
        {"id": "c1", "type": "function", "function": {"name": "f", "arguments": "{}"}}
    ]});
    let histories = [
        (
            json!([
                {"role": "user", "content": "a"},
                {"role": "assistant", "reasoning_content": "dropped", "content": "first"},
                {"role": "user", "content": "b"},
            ]),
            None,
        ),
        (
            json!([
                {"role": "system", "content": "s"},
                {"role": "user", "content": "a"},
                call.clone(),
                {"role": "tool", "tool_call_id": "c1", "content": "result"},
            ]),
            Some(&tools),
        ),
        (
            json!([
                {"role": "user", "content": "a"},
                {"role": "assistant", "content": "first"},
                {"role": "system", "content": "later"},
            ]),
            None,
        ),
        (
            json!([{"role": "tool", "tool_call_id": "c1", "content": "result"}]),
            None,
        ),
    ];
    for (history, tools) in histories {
        for thinking in [true, false] {
            let new_turn = deepseek::encode(&input(&history, tools), options(thinking, None))
                .unwrap()
                .into_text();
            for (reasoning, content, field, tail) in [
                ("more", "", "reasoning_content", "more"),
                ("more", "answer", "content", "more</think>answer"),
            ] {
                if !thinking && field == "reasoning_content" {
                    continue;
                }
                let mut messages = history.clone();
                messages.as_array_mut().unwrap().push(json!(
                    {"role": "assistant", "reasoning_content": reasoning, "content": content}
                ));
                let prompt =
                    deepseek::encode(&input(&messages, tools), options(thinking, Some(field)))
                        .unwrap();
                let tail = if thinking { tail } else { content };
                assert_eq!(
                    prompt.text(),
                    format!("{new_turn}{tail}"),
                    "{history} (thinking: {thinking}, {field})"
                );
            }
        }
    }
}

/// What the encoder refuses to continue: a message that does not follow a
/// generation header, one that is not the last or not an assistant's, one with
/// tool calls, and reasoning in chat mode or beside an answer.
#[test]
fn a_continuation_the_encoder_cannot_render_is_refused() {
    let user = json!({"role": "user", "content": "q"});
    let system = json!({"role": "system", "content": "s"});
    let partial = json!({"role": "assistant", "reasoning_content": "r", "content": "a"});
    let thought = json!({"role": "assistant", "reasoning_content": "r", "content": ""});
    let refused = |messages: Value, thinking: bool, field: &'static str| {
        matches!(
            deepseek::encode(&input(&messages, None), options(thinking, Some(field))),
            Err(ChatError::InvalidInput(_))
        )
    };
    for thinking in [true, false] {
        assert!(!refused(json!([user, partial]), thinking, "content"));
        assert!(refused(json!([partial]), thinking, "content"));
        assert!(refused(json!([system, partial]), thinking, "content"));
        assert!(refused(
            json!([user, partial, partial]),
            thinking,
            "content"
        ));
        assert!(refused(json!([user]), thinking, "content"));
        assert!(refused(json!([user, partial, user]), thinking, "content"));
        assert!(refused(json!([user, partial]), thinking, "reasoning"));
        let with_calls = json!({"role": "assistant", "content": "a", "tool_calls": [
            {"id": "c", "type": "function", "function": {"name": "f", "arguments": {}}}
        ]});
        assert!(refused(json!([user, with_calls]), thinking, "content"));
        // The reference's own fields: a task the turn answers, or ends with.
        let task = json!({"role": "user", "content": "q", "task": "query"});
        assert!(refused(json!([task, partial]), thinking, "content"));
        let mut tasked = partial.clone();
        tasked["task"] = "query".into();
        assert!(refused(json!([user, tasked]), thinking, "content"));
        // A latest reminder opens no turn.
        let reminder = json!({"role": "latest_reminder", "content": "x"});
        assert!(refused(
            json!([user, reminder, partial]),
            thinking,
            "content"
        ));
        assert!(refused(
            json!([user, partial]),
            thinking,
            "reasoning_content"
        ));
    }
    assert!(!refused(json!([user, thought]), true, "reasoning_content"));
    assert!(refused(json!([user, thought]), false, "reasoning_content"));
}

/// A continuation's output starts inside the field: reasoning until
/// `</think>`, with no leading tag to strip, or answer throughout.
#[test]
fn continued_output_is_split_from_where_the_prompt_ended() {
    let parse = |text: &str, continuing| {
        let p = parse_text(text, true, None, Some(continuing));
        (p.reasoning, p.content)
    };
    assert_eq!(
        parse(" and the sun.</think>The answer.", "reasoning_content"),
        (" and the sun.".into(), "The answer.".into())
    );
    assert_eq!(
        parse(" still thinking", "reasoning_content"),
        (" still thinking".into(), String::new())
    );
    assert_eq!(
        parse("<think> is text</think>ok", "reasoning_content"),
        ("<think> is text".into(), "ok".into())
    );
    assert_eq!(
        parse(" more.</think> <think>", "content"),
        (String::new(), " more.</think> <think>".into())
    );
}

fn weather_tools() -> (Value, ToolSchemas) {
    let tools = json!([{"type": "function", "function": {"name": "get_weather", "parameters": {
        "type": "object", "properties": {"city": {"type": "string"}}
    }}}]);
    let schemas =
        deepseek::tool_schemas(&eidola_engine_chat::json::parse(&tools.to_string()).unwrap())
            .unwrap();
    (tools, schemas)
}

/// **Continuable means the rest parses as if nothing had stopped.** Cut every
/// generation after every character — inside `</think>`, the blank line and
/// `<｜DSML｜ calls>` before a call, and the call's own markup included, as a
/// model writing those delimiters out of ordinary tokens would — with the tools
/// offered. Wherever the parser says the cut can be continued exactly, the
/// continued prompt is the original prompt followed by precisely the cut text,
/// and a parser resumed from where that prompt ends turns the rest of the
/// generation into exactly what an uninterrupted parse gives: the same
/// reasoning, the same answer, the same tool calls. The sweep also requires
/// that every cut from the block's first control token on is continuable where the
/// reasoning had ended, and that none inside another delimiter is.
#[test]
fn a_cut_that_says_it_continues_exactly_resumes_into_the_uninterrupted_parse() {
    let (tools, schemas) = weather_tools();
    let call = "\n\n<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"get_weather\">\n<｜DSML｜ parameter name=\"city\" string=\"true\">Oslo</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n</｜DSML｜ calls>";
    let thinking_generations = [
        format!("plan the call</think>Checking.{call}"),
        "Weighing it.\n</think>The tides follow the moon, mostly.".to_string(),
        "Reasoning that mentions </thi as text, then </think>An answer.".to_string(),
        format!("Calling straight from thought{call}"),
        "Ok.</think>Prose mentioning <｜DSML｜ as text, and more prose.".to_string(),
        "</think>Straight to the answer.".to_string(),
    ];
    let chat_generations = [
        format!("Checking.{call}"),
        "The tides follow the moon.\n\nMostly.".to_string(),
        "Prose mentioning <｜DSML｜ calls> as text.".to_string(),
    ];
    let delimiters = ["</think>", "\n\n<｜DSML｜ calls>", "<｜DSML｜ calls>"];
    let (mut continuable, mut inside, mut blocks) = (0, 0, 0);
    for (thinking, generations) in [
        (true, &thinking_generations[..]),
        (false, &chat_generations[..]),
    ] {
        let original = original(thinking, Some(&tools));
        for generation in generations {
            let whole = parse_text(generation, thinking, Some(schemas.clone()), None);
            for (i, _) in generation.char_indices().skip(1) {
                let (cut, rest) = generation.split_at(i);
                let first = parse_text(cut, thinking, Some(schemas.clone()), None);
                let label = format!("cut at {i} of {generation:?}");
                // Up to where the block's first control token ends.
                let in_delimiter = delimiters.iter().any(|d| {
                    d.char_indices()
                        .skip(1)
                        .take_while(|(k, _)| !d[..*k].contains("｜DSML｜"))
                        .any(|(k, _)| cut.ends_with(&d[..k]) && rest.starts_with(&d[k..]))
                });
                let in_block = cut.contains("<｜DSML｜") && whole.calls.len() == 1;
                if in_block {
                    blocks += 1;
                    let ended = !thinking || cut.contains("</think>");
                    assert_eq!(first.exact, ended, "{label}");
                    let closed = cut.ends_with("</｜DSML｜ calls>");
                    assert!(
                        !ended || first.unfinished.is_some() && closed != first.calls.is_empty()
                    );
                } else if in_delimiter {
                    inside += 1;
                    assert!(!first.exact, "{label}");
                }
                if !first.exact {
                    continue;
                }
                continuable += 1;
                let (prompt, field, raw) = gone_on(thinking, Some(&tools), &first);
                assert_eq!(prompt.text(), format!("{original}{cut}"), "{label}");
                let raw = raw.as_deref().map(|raw| (raw, !first.calls.is_empty()));
                let second = parse_after(raw, rest, thinking, Some(schemas.clone()), Some(field));
                assert_eq!(
                    format!("{}{}", first.reasoning, second.reasoning),
                    whole.reasoning,
                    "{label}"
                );
                assert_eq!(
                    format!("{}{}", first.content, second.content),
                    whole.content,
                    "{label}"
                );
                assert_eq!([first.calls, second.calls].concat(), whole.calls, "{label}");
            }
        }
    }
    assert!(continuable > 100, "only {continuable} continuable cuts");
    assert!(inside > 20, "only {inside} cuts inside a delimiter");
    assert!(blocks > 300, "only {blocks} cuts in a block");
}

/// Ids for `pieces`, each encoded on its own: the placeholder split across
/// pieces is ordinary vocabulary tokens, never its own id.
fn spelled(pieces: &[&str]) -> Vec<u32> {
    pieces
        .iter()
        .flat_map(|piece| TOKENIZER.encode(piece).unwrap())
        .collect()
}

/// **Output that spells the image placeholder is never continuable**, however
/// the model wrote it: the encoder refuses `<｜deepseek_image｜>` in the
/// reasoning or content a client sends back, so a continuation would be
/// refused rather than resumed. Reasoning and answers, new turns and
/// continuations, whole, split at every character and fed one character at a
/// time, and generated as ordinary tokens; the same text one character off the
/// placeholder is continuable, so the placeholder is what decides.
#[test]
fn output_that_spells_the_image_placeholder_is_not_continuable() {
    let image = deepseek::IMAGE_PLACEHOLDER;
    let image_id = TOKENIZER.token_to_id(image).unwrap();
    let near = "<｜deepseek_imagE｜>";
    // (thinking, the field continued, the text before, the text after)
    let cases: [(bool, Option<&'static str>, &str, &str); 7] = [
        (true, None, "quoting ", " in thought"),
        (true, None, "ok</think>the tag ", " is reserved"),
        (true, None, "ok</think>", ""),
        (false, None, "the tag ", " is reserved"),
        (true, Some("reasoning_content"), " and ", " again"),
        (true, Some("content"), " the tag ", ""),
        (false, Some("content"), "", " opens it"),
    ];
    for (thinking, continuing, before, after) in cases {
        let text = format!("{before}{image}{after}");
        let label = format!("{text:?} (thinking: {thinking}, {continuing:?})");
        let tags = |text: &str| -> Vec<Range<usize>> {
            if !thinking || continuing == Some("content") {
                return Vec::new();
            }
            text.find("</think>")
                .map(|at| at..at + "</think>".len())
                .into_iter()
                .collect()
        };
        let judged = |chunks: &[&str]| {
            let config = OutputConfig::deepseek_v4_1(thinking, None).continuing_in(continuing);
            let mut p = OutputParser::of_tokens(config, PrefixedCallIds("call_".into()));
            for tag in tags(&chunks.concat()) {
                p.added_token(tag);
            }
            for chunk in chunks {
                p.push_text(chunk);
            }
            p.finish(StopCause::MaxTokens);
            p.resumes_exactly()
        };

        // One character off the placeholder, the same cut continues exactly.
        let close = text.replace(image, near);
        assert!(judged(&[&close]), "{label}");

        assert!(!judged(&[&text]), "{label}");
        let p = parse_text(&text, thinking, None, continuing);
        assert!(!p.exact, "{label}");
        assert!(
            p.reasoning.contains(image) || p.content.contains(image),
            "{label}: given out as text"
        );
        let chars: Vec<&str> = text
            .char_indices()
            .map(|(i, ch)| &text[i..i + ch.len_utf8()])
            .collect();
        assert!(!judged(&chars), "{label} by character");
        for (i, _) in text.char_indices().skip(1) {
            let (a, b) = text.split_at(i);
            assert!(!judged(&[a, b]), "{label} split at {i}");
        }

        // The encoder refuses what a client would send back.
        let field = continuing.unwrap_or(field_for(&p.content));
        let (prior_reasoning, prior_content) = match continuing {
            None => (String::new(), String::new()),
            Some("reasoning_content") => ("prior".to_string(), String::new()),
            Some(_) => (String::new(), "prior".to_string()),
        };
        let messages = json!([
            {"role": "user", "content": QUESTION},
            {
                "role": "assistant",
                "reasoning_content": format!("{prior_reasoning}{}", p.reasoning),
                "content": format!("{prior_content}{}", p.content),
            },
        ]);
        assert!(
            matches!(
                deepseek::encode(&input(&messages, None), options(thinking, Some(field))),
                Err(ChatError::UnsupportedContent(_))
            ),
            "{label}"
        );

        // Generated from ordinary tokens, with any `</think>` sampled as its own.
        let (lead, rest) = before
            .split_once("</think>")
            .map_or((before, None), |(l, r)| (l, Some(r)));
        let mut pieces = vec![lead];
        if let Some(rest) = rest {
            pieces.extend(["</think>", rest]);
        }
        pieces.extend(["<｜", "deepseek", "_image", "｜>", after]);
        pieces.retain(|piece| !piece.is_empty());
        let ids = spelled(&pieces);
        assert!(!ids.contains(&image_id), "{label}");
        assert_eq!(TOKENIZER.decode(&ids, true).unwrap(), text, "{label}");
        let p = parse_tokens(&ids, thinking, continuing, StopCause::MaxTokens);
        assert!(!p.exact, "{label}: as tokens");
        let close_pieces: Vec<&str> = pieces
            .iter()
            .map(|piece| if *piece == "_image" { "_imagE" } else { piece })
            .collect();
        let p = parse_tokens(
            &spelled(&close_pieces),
            thinking,
            continuing,
            StopCause::MaxTokens,
        );
        assert!(p.exact, "{label}: one character off, as tokens");
    }
}

/// **An image placeholder completed across continuation requests is never
/// continuable**: intermediate cuts whose joined field does not yet spell
/// `<｜deepseek_image｜>` remain continuable (and the encoder accepts them),
/// and the continuation whose output completes the placeholder is refused as
/// non-continuable (matching the encoder's refusal of the joined message).
/// Covers two-hop and three-hop splits, reasoning and answer continuations,
/// thinking and chat mode, and ordinary tokens; a `</think>` between prefix
/// and suffix keeps the two in separate fields and stays continuable.
#[test]
fn output_completing_the_image_placeholder_across_continuations_is_not_continuable() {
    let image = deepseek::IMAGE_PLACEHOLDER;
    let image_id = TOKENIZER.token_to_id(image).unwrap();
    let run_tokens = |thinking: bool, continuing: Option<(&'static str, &str)>, ids: &[u32]| {
        let config = OutputConfig::deepseek_v4_1(thinking, None);
        let config = match continuing {
            Some((field, existing)) => config.continuing_after(field, existing),
            None => config,
        };
        let mut p = OutputParser::new(config, PrefixedCallIds("call_".into()));
        let mut parsed = Parsed::default();
        for &id in ids {
            let delta = p.push_token(&TOKENIZER, id).unwrap();
            parsed.reasoning.push_str(&delta.reasoning_content);
            parsed.content.push_str(&delta.content);
        }
        finished(p, parsed, StopCause::MaxTokens)
    };

    // Multi-hop chains: each hop is ordinary tokens, and the final hop
    // completes `<｜deepseek_image｜>` across the continuation boundary.
    let chains: [(bool, &[&[&str]]); 5] = [
        // Two-hop in reasoning, ending in reasoning.
        (true, &[&["quote ", "<｜", "deepseek"], &["_image", "｜>"]]),
        // Two-hop in reasoning, then closing into an answer.
        (
            true,
            &[
                &["quote ", "<｜", "deepseek"],
                &["_image", "｜>", "</think>", "answer"],
            ],
        ),
        // Three-hop in reasoning.
        (
            true,
            &[&["quote ", "<｜", "deep"], &["seek_"], &["image", "｜>"]],
        ),
        // Two-hop in content (thinking mode).
        (
            true,
            &[
                &["ok", "</think>", "quote ", "<｜", "deepseek"],
                &["_image", "｜>", " rest"],
            ],
        ),
        // Three-hop in content (chat mode).
        (
            false,
            &[
                &["quote ", "<｜", "deep"],
                &["seek_"],
                &["image", "｜>", " rest"],
            ],
        ),
    ];

    for (thinking, hops) in chains {
        let mut reasoning = String::new();
        let mut content = String::new();
        let mut continuing: Option<(&'static str, String)> = None;
        for (h, pieces) in hops.iter().enumerate() {
            let ids = spelled(pieces);
            assert!(!ids.contains(&image_id), "ordinary tokens only: {pieces:?}");
            let parsed = run_tokens(
                thinking,
                continuing.as_ref().map(|(f, s)| (*f, s.as_str())),
                &ids,
            );
            reasoning.push_str(&parsed.reasoning);
            content.push_str(&parsed.content);
            let field = field_for(&content);
            let messages = json!([
                {"role": "user", "content": QUESTION},
                {"role": "assistant", "reasoning_content": reasoning, "content": content},
            ]);
            let encoded = deepseek::encode(&input(&messages, None), options(thinking, Some(field)));
            let is_last = h + 1 == hops.len();
            if is_last {
                assert!(
                    !parsed.exact,
                    "final hop {h} of {hops:?} (thinking: {thinking}) must not be continuable"
                );
                assert!(
                    matches!(encoded, Err(ChatError::UnsupportedContent(_))),
                    "encoder must refuse joined message after hop {h}"
                );
            } else {
                assert!(
                    parsed.exact,
                    "intermediate hop {h} of {hops:?} (thinking: {thinking}) stays continuable"
                );
                assert!(
                    encoded.is_ok(),
                    "encoder must accept intermediate hop {h}: {encoded:?}"
                );
                let existing = if field == "reasoning_content" {
                    reasoning.clone()
                } else {
                    content.clone()
                };
                continuing = Some((field, existing));
            }
        }
    }

    // `</think>` between prefix and suffix puts them in different fields:
    // neither field spells the placeholder, so both parser and encoder accept.
    let first = run_tokens(true, None, &spelled(&["quote ", "<｜", "deepseek"]));
    assert!(first.exact);
    let second = run_tokens(
        true,
        Some(("reasoning_content", &first.reasoning)),
        &spelled(&["</think>", "_image", "｜>"]),
    );
    assert!(second.exact);
    let messages = json!([
        {"role": "user", "content": QUESTION},
        {
            "role": "assistant",
            "reasoning_content": format!("{}{}", first.reasoning, second.reasoning),
            "content": second.content,
        },
    ]);
    assert!(deepseek::encode(&input(&messages, None), options(true, Some("content"))).is_ok());

    // One character off across the boundary stays continuable.
    let close = run_tokens(
        true,
        Some(("reasoning_content", &first.reasoning)),
        &spelled(&["_imagE", "｜>"]),
    );
    assert!(close.exact);
}
