//! `usage.completion_tokens_details.reasoning_tokens`, per format, on fixed outputs fed
//! through the node's decoder: the completion tokens sampled inside the reasoning, its
//! delimiters included, and never a token of the answer or of a tool call. Each output
//! is written as pieces encoded on their own, so token boundaries fall between pieces
//! and the expected count is the tokens of the reasoning pieces (plus the end of
//! sequence when the output ends inside the reasoning).
//!
//! Every count is checked fed a token at a time and all at once, running counts never
//! decrease nor pass the completion tokens, and the count is the same however the
//! output was cut: by the end of sequence, the token limit, memory or a stop sequence.

mod common;

use std::sync::Arc;

use common::*;
use eidola_engine::engine::FinishReason as EngineFinish;
use eidola_engine_chat::{OutputConfig, ToolSchemas, deepseek, json, qwen4};
use eidola_server_engine::model::{Codec, LoadedModel};
use eidola_server_engine::pipeline::{Decoder, Decoding, IntoDecoding};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Format {
    Mimo,
    DeepSeek,
    Qwen38,
    Qwen35,
    Qwen4,
}

const FORMATS: [Format; 5] = [
    Format::Mimo,
    Format::DeepSeek,
    Format::Qwen38,
    Format::Qwen35,
    Format::Qwen4,
];

fn declared() -> json::Json {
    json::parse(
        r#"[{"type":"function","function":{"name":"lookup","parameters":{"type":"object","properties":{"query":{"type":"string"}},"required":["query"]}}}]"#,
    )
    .unwrap()
}

impl Format {
    fn model(self) -> Arc<LoadedModel> {
        match self {
            Format::Mimo => loaded(),
            Format::DeepSeek => deepseek_loaded(),
            Format::Qwen38 => qwen_loaded(),
            Format::Qwen35 => qwen35_loaded(),
            Format::Qwen4 => qwen4_loaded(),
        }
    }

    fn encode(self, piece: &str) -> Vec<u32> {
        let model = self.model();
        match model.codec() {
            Codec::Qwen4(tokenizer) => tokenizer.encode_with_specials(piece).unwrap(),
            Codec::Text { tokenizer, .. } => tokenizer.encode(piece).unwrap(),
        }
    }

    fn decoding(self, thinking: bool, tools: bool) -> Decoding {
        let declared = declared();
        let schemas = || tools.then(|| ToolSchemas::from_tools(&declared));
        let config = match self {
            Format::Mimo => OutputConfig::new(Some(thinking), schemas()),
            Format::DeepSeek => OutputConfig::deepseek_v4_1(
                thinking,
                tools.then(|| deepseek::tool_schemas(&declared).unwrap()),
            ),
            Format::Qwen38 => OutputConfig::qwen3_8(Some(thinking), schemas()),
            Format::Qwen35 => OutputConfig::qwen3_5(thinking.then_some(true), schemas()),
            Format::Qwen4 => {
                return Decoding::Qwen4 {
                    tokenizer: self.model().qwen4_tokenizer().clone(),
                    thinks: thinking,
                    tools: tools.then(|| qwen4::tool_schemas(Some(&declared)).unwrap()),
                };
            }
        };
        config.into_decoding(&self.model())
    }

    /// What the model writes to open its reasoning: MiMo writes `<think>` itself, the
    /// others' prompts open it.
    fn open(self) -> &'static str {
        match self {
            Format::Mimo => "<think>",
            _ => "",
        }
    }

    /// A call of `lookup` in the format's markup.
    fn call(self) -> &'static str {
        match self {
            Format::Mimo => {
                "<tool_call><function=lookup><parameter=query>value</parameter></function></tool_call>"
            }
            Format::DeepSeek => {
                "\n\n<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"lookup\">\n\
                 <｜DSML｜ parameter name=\"query\" string=\"true\">value</｜DSML｜ parameter>\n\
                 </｜DSML｜ invoke>\n</｜DSML｜ calls>"
            }
            Format::Qwen38 | Format::Qwen35 | Format::Qwen4 => {
                "<tool_call>\n<function=lookup>\n<parameter=query>\nvalue\n</parameter>\n\
                 </function>\n</tool_call>"
            }
        }
    }
}

/// One piece of output, and whether it is reasoning.
type Piece = (&'static str, bool);

/// How the output ends.
#[derive(Clone, Copy, Debug)]
enum End {
    /// The end-of-sequence token.
    Eos,
    Length,
    KvExhausted,
}

struct Outcome {
    reasoning: u32,
    completion: u32,
    tool_calls: usize,
    reasoning_text: String,
}

fn decoder(format: Format, thinking: bool, tools: bool, stop: Vec<String>) -> Decoder {
    Decoder::new(
        format.model(),
        format.decoding(thinking, tools),
        stop,
        "call_".into(),
    )
}

/// Feeds `tokens` with `end` one at a time, checking the running count as it goes;
/// then all at once, which must count the same.
fn run(
    format: Format,
    thinking: bool,
    tools: bool,
    stop: &[&str],
    tokens: &[u32],
    end: End,
) -> Outcome {
    let finish = match end {
        End::Eos => EngineFinish::Stop,
        End::Length => EngineFinish::Length,
        End::KvExhausted => EngineFinish::KvExhausted,
    };
    let stop: Vec<String> = stop.iter().map(|s| s.to_string()).collect();
    let mut one = decoder(format, thinking, tools, stop.clone());
    let (mut last, mut tool_calls, mut reasoning_text) = (0, 0, String::new());
    for (i, &t) in tokens.iter().enumerate() {
        let step = one
            .push(&[t], (i + 1 == tokens.len()).then_some(finish))
            .unwrap();
        tool_calls += step.delta.tool_calls.len();
        reasoning_text.push_str(&step.delta.reasoning_content);
        assert!(
            one.reasoning_tokens() >= last,
            "{format:?}: never decreases"
        );
        assert!(
            one.reasoning_tokens() <= one.completion_tokens(),
            "{format:?}"
        );
        last = one.reasoning_tokens();
        if step.finish.is_some() {
            break;
        }
    }
    let mut all = decoder(format, thinking, tools, stop);
    all.push(tokens, Some(finish)).unwrap();
    assert_eq!(
        (all.reasoning_tokens(), all.completion_tokens()),
        (one.reasoning_tokens(), one.completion_tokens()),
        "{format:?}: the same fed at once"
    );
    Outcome {
        reasoning: one.reasoning_tokens(),
        completion: one.completion_tokens(),
        tool_calls,
        reasoning_text,
    }
}

/// The output's tokens and its reasoning tokens, `pieces` encoded each on its own,
/// with the end-of-sequence token after them for [`End::Eos`] (reasoning when the
/// output ends inside the reasoning).
fn output(format: Format, pieces: &[Piece], end: End) -> (Vec<u32>, u32) {
    let (mut tokens, mut reasoning) = (Vec::new(), 0);
    for &(text, inside) in pieces {
        let ids = format.encode(text);
        reasoning += inside as u32 * ids.len() as u32;
        tokens.extend(ids);
    }
    if let End::Eos = end {
        tokens.push(format.model().codec().eos_token_ids()[0]);
        reasoning += u32::from(pieces.last().is_some_and(|&(_, inside)| inside));
    }
    (tokens, reasoning)
}

fn check(format: Format, thinking: bool, tools: bool, pieces: &[Piece], end: End) -> Outcome {
    let (tokens, expected) = output(format, pieces, end);
    let got = run(format, thinking, tools, &[], &tokens, end);
    assert_eq!(got.completion, tokens.len() as u32, "{format:?} {pieces:?}");
    assert_eq!(got.reasoning, expected, "{format:?} {pieces:?} {end:?}");
    got
}

/// Reasoning, its end, then an answer: the reasoning and both its delimiters count, the
/// answer and the end of sequence do not.
#[test]
fn reasoning_then_an_answer() {
    for format in FORMATS {
        let pieces = [
            (format.open(), true),
            ("Two and two make four.", true),
            ("</think>", true),
            ("The answer is 4.", false),
        ];
        let got = check(format, true, false, &pieces, End::Eos);
        assert_eq!(got.reasoning_text.trim(), "Two and two make four.");
        assert!(got.reasoning > 0 && got.reasoning < got.completion);
    }
}

/// An output that ends inside its reasoning is all reasoning, however it ends: the end
/// of sequence, the token limit, memory, or a cut inside a possible closing delimiter.
#[test]
fn reasoning_only() {
    for format in FORMATS {
        for end in [End::Eos, End::Length, End::KvExhausted] {
            for tail in ["", "</th"] {
                let pieces = [
                    (format.open(), true),
                    ("Still thinking it over", true),
                    (tail, true),
                ];
                let got = check(format, true, false, &pieces, end);
                assert_eq!(got.reasoning, got.completion, "{format:?} {end:?} {tail:?}");
            }
        }
    }
}

/// Reasoning then a tool call: the call's tokens never count, whether the reasoning
/// was closed first or the call opening ended it (Qwen4 reads a call opened inside its
/// reasoning as reasoning, so it never ends there).
#[test]
fn reasoning_then_a_tool_call() {
    for format in FORMATS {
        let closed = [
            (format.open(), true),
            ("I should look it up.", true),
            ("</think>", true),
            (format.call(), false),
        ];
        let got = check(format, true, true, &closed, End::Eos);
        assert_eq!(got.tool_calls, 1, "{format:?}");
        if format == Format::Qwen4 {
            continue;
        }
        let unclosed = [
            (format.open(), true),
            ("I should look it up.", true),
            (format.call(), false),
        ];
        let got = check(format, true, true, &unclosed, End::Eos);
        assert_eq!(got.tool_calls, 1, "{format:?}");
    }
}

/// Thinking off: nothing is reasoning, even text that spells the delimiters.
#[test]
fn no_reasoning_with_thinking_off() {
    for format in FORMATS {
        for end in [End::Eos, End::Length] {
            let pieces = [
                ("The answer is 4.", false),
                ("</think> still answer", false),
            ];
            let got = check(format, false, false, &pieces, end);
            assert_eq!(got.reasoning, 0, "{format:?}");
        }
        let got = check(format, false, true, &[(format.call(), false)], End::Eos);
        assert_eq!((got.reasoning, got.tool_calls), (0, 1), "{format:?}");
    }
}

/// A stop sequence ends the output where it matches, its own tokens counted: inside the
/// reasoning they are reasoning, in the answer they are not. One that begins with the
/// closing delimiter holds it back undecided: unmatched, the answer after it still does
/// not count; matched, the output ends inside the reasoning and every token counts.
#[test]
fn a_stop_sequence_ends_the_count_where_it_matches() {
    for format in FORMATS {
        let inside = [(format.open(), true), ("thinking", true), (" HALT", true)];
        let (mut tokens, expected) = output(format, &inside, End::Length);
        let matched = tokens.len() as u32;
        tokens.extend(format.encode(" more thought</think>an answer"));
        let got = run(format, true, false, &["HALT"], &tokens, End::Eos);
        assert_eq!(
            (got.reasoning, got.completion),
            (expected, matched),
            "{format:?}"
        );

        let answer = [
            (format.open(), true),
            ("thinking", true),
            ("</think>", true),
            ("an answer HALT", false),
        ];
        let (mut tokens, expected) = output(format, &answer, End::Length);
        let matched = tokens.len() as u32;
        tokens.extend(format.encode(" and more"));
        let got = run(format, true, false, &["HALT"], &tokens, End::Eos);
        assert_eq!(
            (got.reasoning, got.completion),
            (expected, matched),
            "{format:?}"
        );

        let closed = [
            (format.open(), true),
            ("thinking", true),
            ("</think>", true),
            ("an answer", false),
        ];
        for end in [End::Eos, End::Length] {
            let (tokens, expected) = output(format, &closed, end);
            let got = run(format, true, false, &["</think>Z"], &tokens, end);
            assert_eq!(
                (got.reasoning, got.completion),
                (expected, tokens.len() as u32),
                "{format:?} {end:?}"
            );
            let got = run(format, true, false, &["</think>an"], &tokens, end);
            assert_eq!(got.reasoning, got.completion, "{format:?} {end:?}");
            assert!(got.completion < tokens.len() as u32, "{format:?} {end:?}");
        }
    }
}

/// A continued MiMo or DeepSeek message counts as a new one would from where its prompt
/// left off: inside the reasoning (no opening tag to write), or in the answer (none of
/// it).
#[test]
fn a_continued_message_counts_from_where_it_resumes() {
    for format in [Format::Mimo, Format::DeepSeek] {
        let model = format.model();
        let count = |field: &'static str, pieces: &[Piece]| {
            let (tokens, expected) = output(format, pieces, End::Eos);
            let config = match format {
                Format::Mimo => OutputConfig::new(None, None).continuing_in(Some(field)),
                Format::DeepSeek => {
                    OutputConfig::deepseek_v4_1(true, None).continuing_in(Some(field))
                }
                _ => unreachable!(),
            };
            let mut d = Decoder::new(model.clone(), config, Vec::new(), "c".into());
            d.push(&tokens, Some(EngineFinish::Stop)).unwrap();
            assert_eq!(d.reasoning_tokens(), expected, "{format:?} {field}");
        };
        count(
            "reasoning_content",
            &[
                ("more thought", true),
                ("</think>", true),
                ("answer", false),
            ],
        );
        count("content", &[("rest of the answer", false)]);
        count("content", &[("answer with </think> literal", false)]);
    }
}

/// Text that only spells a delimiter with ordinary tokens is read as the text parsers
/// read it: the closing tag split across tokens ends the reasoning there for the text
/// formats, and the token completing it is still reasoning.
#[test]
fn a_delimiter_spelled_in_pieces_counts_where_the_parser_splits() {
    for format in [
        Format::Mimo,
        Format::DeepSeek,
        Format::Qwen38,
        Format::Qwen35,
    ] {
        let pieces = [
            (format.open(), true),
            ("thought", true),
            ("</", true),
            ("think", true),
            (">", true),
            ("answer", false),
        ];
        check(format, true, false, &pieces, End::Eos);
    }
}

/// Over the node's wire: every chunk's running usage carries the count, never above
/// the completion tokens and never decreasing, and the final usage chunk carries the
/// count the decoder makes of the same tokens.
#[tokio::test(flavor = "multi_thread")]
async fn the_stream_carries_the_count_to_its_final_usage() {
    let node = TestNode::start(&[]).await;
    let events = node
        .chat_stream(&request("Think about the weather.", 8))
        .await;
    let chunks: Vec<serde_json::Value> = events[..events.len() - 1]
        .iter()
        .map(|e| serde_json::from_str(e).unwrap())
        .collect();
    let mut last = 0;
    for chunk in &chunks {
        let Some(usage) = chunk.get("usage") else {
            continue;
        };
        let reasoning = usage["completion_tokens_details"]["reasoning_tokens"]
            .as_u64()
            .unwrap_or_else(|| panic!("{chunk}"));
        assert!(reasoning >= last, "{chunk}");
        assert!(reasoning <= usage["completion_tokens"].as_u64().unwrap());
        last = reasoning;
    }
    let usage = &chunks.last().unwrap()["usage"];
    assert_eq!(usage["completion_tokens"], 8);
    // MiMo thinks by default: unless the dev model's gibberish closed its reasoning,
    // every token is reasoning.
    let reasoning: String = chunks
        .iter()
        .filter_map(|c| c["choices"][0]["delta"]["reasoning_content"].as_str())
        .collect();
    let content: String = chunks
        .iter()
        .filter_map(|c| c["choices"][0]["delta"]["content"].as_str())
        .collect();
    if content.is_empty() {
        assert!(!reasoning.is_empty());
        assert_eq!(usage["completion_tokens_details"]["reasoning_tokens"], 8);
    }
}
