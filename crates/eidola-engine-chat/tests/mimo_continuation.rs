//! A continued message resumes exactly where its generation stopped.
//!
//! `mimo_template_fixtures.rs` holds the continued render byte-exact to
//! `transformers`. This holds it to what continuation is for: the continued
//! prompt is the original request's prompt followed by what the model
//! generated, as text and (for generations sampled as their own canonical
//! encoding, as here) as tokens, so the engine's prefix cache can serve it
//! whole and the model reads exactly the sequence it would have kept reading;
//! and the output of the continuation, parsed from where the prompt ended,
//! joins the partial output into the same reasoning and answer an
//! uninterrupted generation would have produced.

use std::io::Read;
use std::path::PathBuf;

use eidola_engine_chat::json::Json;

use eidola_engine_chat::mimo::{ChatTemplate, RenderOptions};
use eidola_engine_chat::{
    ChatFormat, ChatInput, OutputConfig, OutputParser, PrefixedCallIds, Prompt, StopCause,
    Tokenizer,
};

fn fixtures() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/mimo")
}

fn template() -> ChatTemplate {
    ChatTemplate::from_model_dir(&fixtures()).expect("pinned template")
}

fn tokenizer() -> Tokenizer {
    let compressed = std::fs::read(fixtures().join("tokenizer.json.gz")).unwrap();
    let mut tokenizer_json = Vec::new();
    flate2::read::GzDecoder::new(compressed.as_slice())
        .read_to_end(&mut tokenizer_json)
        .unwrap();
    let generation_config = std::fs::read(fixtures().join("generation_config.json")).unwrap();
    Tokenizer::for_format(ChatFormat::MimoV2_6, &tokenizer_json, &generation_config)
        .expect("pinned tokenizer")
}

/// Parses model output: from the start of a new assistant turn (`None`), or
/// from inside the field a continued prompt ended in.
fn parse(output: &str, continuing: Option<&'static str>) -> (String, String) {
    let (r, c, _) = parse_judged(output, continuing);
    (r, c)
}

/// [`parse`], with the parser's verdict on whether the output can be continued
/// exactly ([`OutputParser::resumes_exactly`]).
fn parse_judged(output: &str, continuing: Option<&'static str>) -> (String, String, bool) {
    let config = OutputConfig::new(None, None).continuing_in(continuing);
    let mut parser = OutputParser::new(config, PrefixedCallIds("call_".into()));
    let mut delta = parser.push_text(output);
    let (tail, _) = parser.finish(StopCause::MaxTokens);
    delta.reasoning_content.push_str(&tail.reasoning_content);
    delta.content.push_str(&tail.content);
    (
        delta.reasoning_content,
        delta.content,
        parser.resumes_exactly(),
    )
}

/// The prompt of a request continuing `partial` (reasoning and answer so far),
/// and the field it continues: the answer once there is any, the reasoning
/// before — the rule a client follows.
fn continued_prompt(
    template: &ChatTemplate,
    question: &str,
    reasoning: &str,
    content: &str,
) -> (String, &'static str) {
    let (prompt, field) = continued(template, question, reasoning, content);
    (prompt.into_text(), field)
}

/// [`continued_prompt`] with its data spans, as serving encodes it.
fn continued(
    template: &ChatTemplate,
    question: &str,
    reasoning: &str,
    content: &str,
) -> (Prompt, &'static str) {
    let field = if content.is_empty() {
        "reasoning_content"
    } else {
        "content"
    };
    let messages = serde_json::json!([
        {"role": "user", "content": question},
        {"role": "assistant", "reasoning_content": reasoning, "content": content},
    ]);
    let input = ChatInput::from_json(&messages.to_string(), None).unwrap();
    let prompt = template
        .render_prompt(
            &input,
            RenderOptions {
                add_generation_prompt: false,
                enable_thinking: None,
                continue_final_message: Some(field),
            },
        )
        .unwrap();
    (prompt, field)
}

fn original_prompt(template: &ChatTemplate, question: &str) -> String {
    let messages = serde_json::json!([{"role": "user", "content": question}]);
    let input = ChatInput::from_json(&messages.to_string(), None).unwrap();
    template
        .render(
            &input,
            RenderOptions {
                add_generation_prompt: true,
                ..RenderOptions::default()
            },
        )
        .unwrap()
}

/// Cut a generation after every one of its tokens and continue it from there:
/// the continued prompt is a prefix of the uninterrupted sequence, in text and
/// in tokens, and the partial output joined to the continuation's output is the
/// uninterrupted output.
///
/// The one cut that does not continue the cut text verbatim is right after
/// `</think>` with no answer yet: the partial reads as reasoning only, so the
/// continuation reopens the reasoning and the model writes `</think>` again —
/// the continued prompt is then one token shorter than the cut, still a prefix
/// of the same sequence, and the joined output is still the same.
#[test]
fn a_generation_cut_after_any_token_continues_into_the_same_output() {
    let template = template();
    let tokenizer = tokenizer();
    let question = "Explain the tides.";
    let original = original_prompt(&template, question);
    let original_ids = tokenizer.encode(&original).unwrap();
    let generations = [
        "<think>The moon's gravity pulls the oceans; the sun adds a smaller pull.\n\nSo: two bulges.</think>The tides are driven mainly by the Moon. 潮汐主要由月球引起。",
        "<think>Short.</think>\n\nAnswer with a paragraph break.\n\n- and a list",
        "<think></think>No reasoning at all, straight to the answer.",
        "<think>Only reasoning, and the ceiling arrives before any answer",
    ];
    let mut cuts = 0;
    for generation in generations {
        let whole = format!("{original}{generation}");
        let whole_ids = tokenizer.encode(&whole).unwrap();
        assert!(
            whole_ids.starts_with(&original_ids),
            "the original prompt's tokens are a prefix of the whole sequence"
        );
        let generated = &whole_ids[original_ids.len()..];
        let (reasoning, content) = parse(generation, None);
        for k in 1..generated.len() {
            let cut_text = tokenizer.decode(&generated[..k], false).unwrap();
            if !generation.starts_with(&cut_text) {
                // A cut inside a multi-byte character; the model's output is
                // whole characters.
                continue;
            }
            let (r, c, exact) = parse_judged(&cut_text, None);
            let (prompt, field) = continued_prompt(&template, question, &r, &c);
            // **The invariant continuation is offered under**: the parser says
            // the cut can be continued exactly when the continued prompt is the
            // original prompt followed by precisely the cut text — except right
            // after the lone opening `<think>`, where nothing has been said and
            // the splitter is still where a further `<think>` is stripped.
            assert_eq!(
                exact,
                prompt == format!("{original}{cut_text}") && cut_text != "<think>",
                "cut after {k} tokens of {generation:?}"
            );
            assert!(
                whole.starts_with(&prompt),
                "cut after {k} tokens of {generation:?}: {prompt:?} is not a prefix"
            );
            let prompt_ids = tokenizer
                .encode_prompt(&continued(&template, question, &r, &c).0)
                .unwrap();
            assert!(
                whole_ids.starts_with(&prompt_ids),
                "cut after {k} tokens of {generation:?}: its tokens are not a prefix"
            );
            assert!(
                prompt_ids.len() >= original_ids.len() + k - 1,
                "cut after {k} tokens: the continued prompt keeps all but at most one"
            );
            let rest = &whole[prompt.len()..];
            let (r2, c2) = parse(rest, Some(field));
            assert_eq!(format!("{r}{r2}"), reasoning, "cut after {k}: reasoning");
            assert_eq!(format!("{c}{c2}"), content, "cut after {k}: content");
            cuts += 1;
        }
    }
    assert!(cuts > 60, "only {cuts} cuts checked");
}

/// Continuing the answer ends the prompt after it, and continuing the
/// reasoning ends it inside an open reasoning block: the two shapes the rule
/// above relies on, spelled out.
#[test]
fn a_continued_prompt_ends_inside_the_field_it_continues() {
    let template = template();
    let question = "q";
    let original = original_prompt(&template, question);
    let (prompt, _) = continued_prompt(&template, question, "pulls", "The tides");
    assert_eq!(prompt, format!("{original}<think>pulls</think>The tides"));
    let (prompt, _) = continued_prompt(&template, question, "pulls", "");
    assert_eq!(prompt, format!("{original}<think>pulls"));
}

/// A continuation's output starts inside the field: reasoning until
/// `</think>`, with no leading tag to strip, or answer throughout.
#[test]
fn continued_output_is_split_from_where_the_prompt_ended() {
    assert_eq!(
        parse(
            " and the sun.</think>The answer.",
            Some("reasoning_content")
        ),
        (" and the sun.".into(), "The answer.".into())
    );
    // Still reasoning when the ceiling arrives again.
    assert_eq!(
        parse(" still thinking", Some("reasoning_content")),
        (" still thinking".into(), String::new())
    );
    // A `<think>` the reasoning writes is its text, not a tag to drop.
    assert_eq!(
        parse("<think> is a tag</think>ok", Some("reasoning_content")),
        ("<think> is a tag".into(), "ok".into())
    );
    // Without tools, the literal opening tag does not switch channels.
    assert_eq!(
        parse(" <tool_call>private</think>ok", Some("reasoning_content")),
        (" <tool_call>private".into(), "ok".into())
    );
    // In the answer, reasoning tags are text.
    assert_eq!(
        parse(" more.</think> <think>", Some("content")),
        (String::new(), " more.</think> <think>".into())
    );
}

/// The renderer does not mutate what it was given: the request's own messages
/// are unchanged after a continued render, so nothing downstream ever sees the
/// sentinel.
#[test]
fn a_continued_render_leaves_its_input_alone() {
    let template = template();
    let messages = r#"[{"role":"user","content":"q"},{"role":"assistant","content":"a"}]"#;
    let input = ChatInput::from_json(messages, None).unwrap();
    let before = input.messages.clone();
    template
        .render(
            &input,
            RenderOptions {
                continue_final_message: Some("content"),
                ..RenderOptions::default()
            },
        )
        .unwrap();
    assert_eq!(input.messages, before);
    assert!(matches!(input.messages, Json::Array(_)));
}

/// The weather tool, offered to every parse in the delimiter sweep below.
fn weather_tools() -> eidola_engine_chat::ToolSchemas {
    eidola_engine_chat::ToolSchemas::from_tools(
        &eidola_engine_chat::json::parse(
            r#"[{"type":"function","function":{"name":"get_weather","parameters":{"type":"object","properties":{"city":{"type":"string"}}}}}]"#,
        )
        .unwrap(),
    )
}

/// A parse with the tools offered: reasoning, content, the calls as
/// `(name, arguments)`, and the verdict.
fn parse_with_tools(
    output: &str,
    continuing: Option<&'static str>,
) -> (String, String, Vec<(String, String)>, bool) {
    let config = OutputConfig::new(None, Some(weather_tools())).continuing_in(continuing);
    let mut parser = OutputParser::new(config, PrefixedCallIds("call_".into()));
    let mut delta = parser.push_text(output);
    let (tail, _) = parser.finish(StopCause::MaxTokens);
    delta.reasoning_content.push_str(&tail.reasoning_content);
    delta.content.push_str(&tail.content);
    delta.tool_calls.extend(tail.tool_calls);
    let calls = delta
        .tool_calls
        .iter()
        .map(|c| (c.name.clone(), c.arguments.clone()))
        .collect();
    (
        delta.reasoning_content,
        delta.content,
        calls,
        parser.resumes_exactly(),
    )
}

/// **Continuable means the rest parses as if nothing had stopped.** Cut every
/// generation after every character — inside `<think>`, `</think>`,
/// `<tool_call>` and the call's own markup included, as a model writing those
/// delimiters out of ordinary tokens would — with the tools offered. Wherever
/// the parser says the cut can be continued exactly, the continued prompt is
/// the original prompt followed by precisely the cut text, and a parser
/// resumed from where that prompt ends turns the rest of the generation into
/// exactly what an uninterrupted parse gives: the same reasoning, the same
/// answer, the same tool calls. The sweep also requires that some cuts are
/// continuable and that every cut inside a delimiter is not.
#[test]
fn a_cut_that_says_it_continues_exactly_resumes_into_the_uninterrupted_parse() {
    let template = template();
    let question = "Explain the tides.";
    let original = original_prompt(&template, question);
    let generations = [
        "<think>plan the call</think>Checking.<tool_call><function=get_weather><parameter=city>Oslo</parameter></function></tool_call>",
        "<think>Weighing it.\n</think>The tides follow the moon, mostly.",
        "<think>Reasoning that mentions </thi as text, then </think>An answer.",
        "<think>Calling straight from thought<tool_call><function=get_weather></function></tool_call>",
        "<think>Ok.</think>Prose mentioning <tool_ as text, and more prose.",
        // Leading tags: repeated, empty, and after leading whitespace.
        "<think><think>A doubled opener.</think>Then the answer.",
        "<think></think>Straight to the answer.",
        " <think>After a space.</think>The answer.",
        "\n<think>After a newline.</think>The answer.",
    ];
    let delimiters = ["<think>", "</think>", "<tool_call>"];
    let (mut continuable, mut inside) = (0, 0);
    for generation in generations {
        let (reasoning, content, calls, _) = parse_with_tools(generation, None);
        for (i, _) in generation.char_indices().skip(1) {
            let (cut, rest) = generation.split_at(i);
            let (r1, c1, calls1, exact) = parse_with_tools(cut, None);
            let in_delimiter = delimiters
                .iter()
                .any(|d| (1..d.len()).any(|k| cut.ends_with(&d[..k]) && rest.starts_with(&d[k..])));
            if in_delimiter {
                inside += 1;
                assert!(!exact, "cut inside a delimiter at {i} of {generation:?}");
            }
            if !exact {
                continue;
            }
            continuable += 1;
            assert!(calls1.is_empty(), "a call is never a continued answer");
            let (prompt, field) = continued_prompt(&template, question, &r1, &c1);
            assert_eq!(
                prompt,
                format!("{original}{cut}"),
                "cut at {i} of {generation:?}"
            );
            let (r2, c2, calls2, _) = parse_with_tools(rest, Some(field));
            assert_eq!(
                format!("{r1}{r2}"),
                reasoning,
                "cut at {i} of {generation:?}"
            );
            assert_eq!(format!("{c1}{c2}"), content, "cut at {i} of {generation:?}");
            assert_eq!(calls2, calls, "cut at {i} of {generation:?}");
        }
    }
    assert!(continuable > 50, "only {continuable} continuable cuts");
    assert!(inside > 10, "only {inside} cuts inside a delimiter");
}

/// Continuation cuts at the exact continued field rather than any later user
/// data that happens to spell `CONTINUE_FINAL_MESSAGE_TAG` (or private-use
/// characters), and refuses when the continued field is not rendered.
#[test]
fn continuing_field_cannot_be_hijacked_by_later_user_data() {
    let template = template();
    let tokenizer = tokenizer();

    // Positive pinned-fixture controls from `template_cases.json`.
    let cases: serde_json::Value = serde_json::from_str(
        &std::fs::read_to_string(fixtures().join("template_cases.json")).unwrap(),
    )
    .unwrap();
    for (name, field) in [
        ("continue/sentinel_text", "content"),
        ("continue/reasoning/thinking=None", "reasoning_content"),
    ] {
        let case = cases["cases"]
            .as_array()
            .unwrap()
            .iter()
            .find(|c| c["name"].as_str() == Some(name))
            .unwrap();
        let input =
            ChatInput::from_json(case["messages"].as_str().unwrap(), case["tools"].as_str())
                .unwrap();
        let prompt = template
            .render_prompt(
                &input,
                RenderOptions {
                    add_generation_prompt: case["add_generation_prompt"].as_bool().unwrap(),
                    enable_thinking: case["enable_thinking"].as_bool(),
                    continue_final_message: Some(field),
                },
            )
            .unwrap();
        assert_eq!(prompt.text(), case["expected"].as_str().unwrap(), "{name}");
    }

    // Positive control: continuing reasoning with empty content.
    let (control, _) = continued(&template, "q", "r", "");
    let control_ids = tokenizer.encode_prompt(&control).unwrap();
    assert_eq!(
        control.text(),
        "<|im_start|>user\nq<|im_end|><|im_start|>assistant\n<think>r"
    );
    let control_spans: Vec<&str> = control
        .data_spans()
        .iter()
        .map(|s| &control.text()[s.clone()])
        .collect();
    assert_eq!(control_spans, ["user", "q", "r"]);

    // Counterexamples: continuing `reasoning_content` when later `content`
    // spells `CONTINUE_FINAL_MESSAGE_TAG` (with or without trailing space, and
    // with private-use characters also present).
    for content in [
        "a CONTINUE_FINAL_MESSAGE_TAG rest",
        "a CONTINUE_FINAL_MESSAGE_TAG ",
        "a \u{E000}\u{E001}\u{E002} CONTINUE_FINAL_MESSAGE_TAG rest",
    ] {
        let messages = serde_json::json!([
            {"role": "user", "content": "q"},
            {"role": "assistant", "reasoning_content": "r", "content": content},
        ]);
        let input = ChatInput::from_json(&messages.to_string(), None).unwrap();
        let prompt = template
            .render_prompt(
                &input,
                RenderOptions {
                    continue_final_message: Some("reasoning_content"),
                    ..RenderOptions::default()
                },
            )
            .unwrap();
        assert_eq!(prompt.text(), control.text(), "{content:?}");
        assert_eq!(prompt.data_spans(), control.data_spans(), "{content:?}");
        assert_eq!(
            tokenizer.encode_prompt(&prompt).unwrap(),
            control_ids,
            "{content:?}"
        );
    }

    // Empty `reasoning_content` with `CONTINUE_FINAL_MESSAGE_TAG` in `content`.
    let empty_reasoning = ChatInput::from_json(
        &serde_json::json!([
            {"role": "user", "content": "q"},
            {"role": "assistant", "reasoning_content": "", "content": "a CONTINUE_FINAL_MESSAGE_TAG rest"},
        ])
        .to_string(),
        None,
    )
    .unwrap();
    let prompt = template
        .render_prompt(
            &empty_reasoning,
            RenderOptions {
                continue_final_message: Some("reasoning_content"),
                ..RenderOptions::default()
            },
        )
        .unwrap();
    assert_eq!(
        prompt.text(),
        "<|im_start|>user\nq<|im_end|><|im_start|>assistant\n<think>"
    );
    let spans: Vec<&str> = prompt
        .data_spans()
        .iter()
        .map(|s| &prompt.text()[s.clone()])
        .collect();
    assert_eq!(spans, ["user", "q"]);

    // Continuing `content` when later `tool_calls`, a later string part, or
    // `message.tools` spells `CONTINUE_FINAL_MESSAGE_TAG`.
    let with_later_tool_call = ChatInput::from_json(
        &serde_json::json!([
            {"role": "user", "content": "q"},
            {
                "role": "assistant",
                "reasoning_content": "r",
                "content": "partial",
                "tool_calls": [{
                    "type": "function",
                    "function": {"name": "f", "arguments": {"x": "CONTINUE_FINAL_MESSAGE_TAG rest"}}
                }]
            },
        ])
        .to_string(),
        None,
    )
    .unwrap();
    let prompt = template
        .render_prompt(
            &with_later_tool_call,
            RenderOptions {
                continue_final_message: Some("content"),
                ..RenderOptions::default()
            },
        )
        .unwrap();
    assert_eq!(
        prompt.text(),
        "<|im_start|>user\nq<|im_end|><|im_start|>assistant\n<think>r</think>partial"
    );

    let with_later_string_part = ChatInput::from_json(
        &serde_json::json!([
            {"role": "user", "content": "q"},
            {
                "role": "assistant",
                "content": [
                    {"type": "text", "text": "part"},
                    "CONTINUE_FINAL_MESSAGE_TAG rest"
                ]
            },
        ])
        .to_string(),
        None,
    )
    .unwrap();
    let prompt = template
        .render_prompt(
            &with_later_string_part,
            RenderOptions {
                continue_final_message: Some("content"),
                ..RenderOptions::default()
            },
        )
        .unwrap();
    assert_eq!(
        prompt.text(),
        "<|im_start|>user\nq<|im_end|><|im_start|>assistant\n<think></think>part"
    );

    let with_message_tools = ChatInput::from_json(
        &serde_json::json!([
            {
                "role": "user",
                "content": "partial",
                "tools": [{"type": "function", "function": {"name": "CONTINUE_FINAL_MESSAGE_TAG"}}]
            },
        ])
        .to_string(),
        None,
    )
    .unwrap();
    let prompt = template
        .render_prompt(
            &with_message_tools,
            RenderOptions {
                continue_final_message: Some("content"),
                ..RenderOptions::default()
            },
        )
        .unwrap();
    assert_eq!(prompt.text(), "<|im_start|>user\npartial");

    // Continuing a field the template does not render must be refused even when
    // another field spells `CONTINUE_FINAL_MESSAGE_TAG`.
    let unrendered_reasoning = ChatInput::from_json(
        &serde_json::json!([
            {"role": "user", "reasoning_content": "a", "content": "a CONTINUE_FINAL_MESSAGE_TAG rest"},
        ])
        .to_string(),
        None,
    )
    .unwrap();
    assert!(matches!(
        template.render_prompt(
            &unrendered_reasoning,
            RenderOptions {
                continue_final_message: Some("reasoning_content"),
                ..RenderOptions::default()
            },
        ),
        Err(eidola_engine_chat::ChatError::InvalidInput(_))
    ));

    let unrendered_image_text = ChatInput::from_json(
        &serde_json::json!([
            {"role": "user", "content": "x CONTINUE_FINAL_MESSAGE_TAG"},
            {"role": "user", "content": [{"type": "image", "text": "x"}]},
        ])
        .to_string(),
        None,
    )
    .unwrap();
    assert!(matches!(
        template.render_prompt(
            &unrendered_image_text,
            RenderOptions {
                continue_final_message: Some("content"),
                ..RenderOptions::default()
            },
        ),
        Err(eidola_engine_chat::ChatError::InvalidInput(_))
    ));
}
