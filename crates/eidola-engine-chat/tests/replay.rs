//! An answer sent back with its token lengths is the ids it was sampled in
//! (`eidola_engine_chat::replay`), in every format: whatever its texts, and however
//! they were split.

#[path = "support/qwen4.rs"]
mod support;

use std::io::Read;
use std::path::PathBuf;
use std::sync::OnceLock;

use eidola_engine_chat::qwen4::{self, Qwen4Prompt, Qwen4Tokenizer};
use eidola_engine_chat::replay::{Codec, Lengths, Slot, TurnLengths, last_turn, sampled_lengths};
use eidola_engine_chat::{ChatFormat, ChatInput, Prompt, Tokenizer, deepseek, mimo, qwen};
use proptest::prelude::*;
use proptest::test_runner::{Config, TestCaseError, TestRunner};
use serde_json::{Value, json};

fn path(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures")
        .join(name)
}

/// A tokenizer, and the conversations of its format as it encodes them.
trait Format {
    type Codec: Codec;
    fn codec(&self) -> &Self::Codec;
    fn render(&self, messages: &Value) -> <Self::Codec as Codec>::Prompt;
    /// Whether an answer still has its reasoning once a user message follows it.
    fn keeps_reasoning(&self) -> bool;
    fn encode(
        &self,
        prompt: &<Self::Codec as Codec>::Prompt,
        turns: &[TurnLengths],
        limit: usize,
    ) -> Option<Vec<u32>>;
}

struct Text {
    format: ChatFormat,
    dir: &'static str,
    tokenizer: Tokenizer,
}

impl Text {
    fn load(format: ChatFormat, dir: &'static str) -> Text {
        let mut json = Vec::new();
        flate2::read::GzDecoder::new(
            std::fs::read(path(dir).join("tokenizer.json.gz"))
                .unwrap()
                .as_slice(),
        )
        .read_to_end(&mut json)
        .unwrap();
        let eos = std::fs::read(path(dir).join(format.eos_config_file())).unwrap();
        Text {
            format,
            dir,
            tokenizer: Tokenizer::for_format(format, &json, &eos).unwrap(),
        }
    }
}

impl Format for Text {
    type Codec = Tokenizer;

    fn codec(&self) -> &Tokenizer {
        &self.tokenizer
    }

    fn keeps_reasoning(&self) -> bool {
        matches!(self.format, ChatFormat::MimoV2_6 | ChatFormat::Qwen3_8)
    }

    fn render(&self, messages: &Value) -> Prompt {
        static MIMO: OnceLock<mimo::ChatTemplate> = OnceLock::new();
        let mut input = ChatInput::from_json(&messages.to_string(), None).unwrap();
        match self.format {
            ChatFormat::MimoV2_6 => {
                input.normalize_tool_call_arguments().unwrap();
                MIMO.get_or_init(|| mimo::ChatTemplate::from_model_dir(&path("mimo")).unwrap())
                    .render_prompt(
                        &input,
                        mimo::RenderOptions {
                            add_generation_prompt: false,
                            enable_thinking: None,
                            continue_final_message: None,
                        },
                    )
                    .unwrap()
            }
            ChatFormat::DeepSeekV4_1 => {
                deepseek::encode(&input, deepseek::EncodeOptions::new(true)).unwrap()
            }
            ChatFormat::Qwen3_8 | ChatFormat::Qwen3_5 => {
                static TEMPLATES: [OnceLock<qwen::ChatTemplate>; 2] =
                    [OnceLock::new(), OnceLock::new()];
                TEMPLATES[usize::from(self.format == ChatFormat::Qwen3_5)]
                    .get_or_init(|| qwen::ChatTemplate::from_model_dir(&path(self.dir)).unwrap())
                    .render_prompt(
                        &input,
                        &qwen::RenderOptions {
                            add_generation_prompt: false,
                            enable_thinking: Some(true),
                            preserve_thinking: None,
                            reasoning_effort: None,
                        },
                    )
                    .unwrap()
            }
        }
    }

    fn encode(&self, prompt: &Prompt, turns: &[TurnLengths], limit: usize) -> Option<Vec<u32>> {
        self.tokenizer
            .encode_prompt_as_sampled(prompt, turns, limit)
            .unwrap()
    }
}

impl Format for &'static Qwen4Tokenizer {
    type Codec = Qwen4Tokenizer;

    fn codec(&self) -> &Qwen4Tokenizer {
        self
    }

    fn keeps_reasoning(&self) -> bool {
        true
    }

    fn render(&self, messages: &Value) -> Qwen4Prompt {
        let input = ChatInput::from_json(&messages.to_string(), None).unwrap();
        let options = qwen4::EncodeOptions {
            add_generation_prompt: false,
            ..qwen4::EncodeOptions::default()
        };
        qwen4::encode(&input, &options).unwrap()
    }

    fn encode(
        &self,
        prompt: &Qwen4Prompt,
        turns: &[TurnLengths],
        limit: usize,
    ) -> Option<Vec<u32>> {
        let (ids, spans) = self
            .encode_prompt_as_sampled(prompt, turns, limit)
            .unwrap()?;
        // A generated span still starts after the prompt's own tokens and ends its turn,
        // where the prompt does not end inside it.
        for span in spans {
            assert!(self.is_special(ids[span.start as usize - 1]));
            let open = <Qwen4Tokenizer as Codec>::unfinished(prompt).is_some();
            assert!(open || self.is_special(ids[span.end as usize - 1]));
        }
        Some(ids)
    }
}

/// `bytes` split into ordinary tokens as `picks` says: at each position one of the
/// tokens its bytes begin with.
fn split(codec: &impl Codec, bytes: &[u8], picks: &[usize]) -> Vec<u32> {
    let mut picks = picks.iter().cycle();
    let mut out = Vec::new();
    let mut at = 0;
    while at < bytes.len() {
        let tokens: Vec<(usize, u32)> = (1..=bytes.len() - at)
            .take(24)
            .filter_map(|len| Some((len, codec.ordinary_token(&bytes[at..at + len])?)))
            .collect();
        let (len, id) = tokens[picks.next().unwrap() % tokens.len()];
        out.push(id);
        at += len;
    }
    out
}

/// The ids of a turn, its runs split otherwise: those of its texts always, and the
/// rest (a header, the text between two calls) where `all` says so.
fn resampled(codec: &impl Codec, turn: &[u32], picks: &[usize], all: bool) -> Vec<u32> {
    let mut out = Vec::new();
    let mut at = 0;
    let mut holds_text = false;
    while at < turn.len() {
        let (bytes, added) = codec.token(turn[at]).unwrap();
        if added {
            holds_text = [&b"<think>"[..], b"</think>", b"<tool_call>"].contains(&bytes);
            out.push(turn[at]);
            at += 1;
            continue;
        }
        let mut run = Vec::new();
        let from = at;
        while let Some((bytes, false)) = turn.get(at).and_then(|id| codec.token(*id)) {
            run.extend_from_slice(bytes);
            at += 1;
        }
        // NFC in the encoder may have changed the bytes, which this text avoids.
        if holds_text || all {
            out.extend(split(codec, &run, picks));
        } else {
            out.extend_from_slice(&turn[from..at]);
        }
    }
    out
}

fn turn_lengths(lengths: Vec<(Slot, Lengths)>) -> TurnLengths {
    let mut turn = TurnLengths::default();
    for (slot, lengths) in lengths {
        match slot {
            Slot::Reasoning => turn.reasoning = Some(lengths),
            Slot::Content => turn.content = Some(lengths),
            Slot::Unfinished => turn.unfinished = Some(lengths),
            Slot::Call(call) => {
                turn.calls.resize(turn.calls.len().max(call + 1), None);
                turn.calls[call] = Some(lengths);
            }
        }
    }
    turn
}

/// A text a format neither trims nor normalizes.
fn text() -> impl Strategy<Value = String> {
    prop::collection::vec(
        prop::sample::select(vec![
            "word",
            " word",
            "\n\n",
            "  ",
            "12345",
            "é",
            "日本語",
            "🦀",
            "<think>",
            "</think>",
            "<tool_call>",
            "｜DSML｜",
            "<|im_end|>",
            ".\n",
            "```rust\n",
            "fn main() {}",
            "\t",
            "\u{1}",
        ]),
        0..12,
    )
    .prop_map(|parts| parts.concat().trim().to_string())
}

fn answer() -> impl Strategy<Value = Value> {
    (
        text(),
        text(),
        prop::collection::vec(prop::collection::vec(text(), 0..3), 0..3),
    )
        .prop_map(|(reasoning, content, calls)| {
            let mut message =
                json!({"role": "assistant", "reasoning_content": reasoning, "content": content});
            if !calls.is_empty() {
                message["tool_calls"] = calls
                    .iter()
                    .enumerate()
                    .map(|(i, values)| {
                        let arguments: serde_json::Map<_, _> = values
                            .iter()
                            .enumerate()
                            .map(|(k, v)| (format!("k{k}"), json!(v)))
                            .collect();
                        json!({
                            "id": format!("c{i}"),
                            "type": "function",
                            "function": {"name": "f", "arguments": Value::Object(arguments).to_string()},
                        })
                    })
                    .collect();
            }
            message
        })
}

const NEVER: &dyn Fn() -> bool = &|| false;

/// An answer before, the answer, how its runs are split and where it is cut off.
type Case = (Value, Value, Vec<usize>, u16);

fn holds<F: Format>(format: F) {
    let codec = format.codec();
    let mut runner = TestRunner::new(Config {
        failure_persistence: None,
        cases: 256,
        ..Config::default()
    });
    let strategy = (
        answer(),
        answer(),
        prop::collection::vec(0usize..24, 1..40),
        any::<u16>(),
    );
    // Holds one answer, its runs split as `picks` says, and gives how many of its runs
    // came with lengths and how many more tokens they made.
    let check = |(before, answered, picks, cut): Case| -> Result<(usize, isize), TestCaseError> {
        let user = json!({"role": "user", "content": "q"});
        let rendered = format.render(&json!([user, answered]));
        let canonical = format.encode(&rendered, &[], usize::MAX).unwrap();
        let start = last_turn(codec, &canonical).unwrap();
        let turn = &canonical[start..];
        let sampled = resampled(codec, turn, &picks, false);
        let lengths = sampled_lengths(codec, &rendered, &sampled, 1, NEVER).unwrap();
        let lengths = lengths.expect("the texts are the answer's");
        let runs = lengths.len();
        let lengths = turn_lengths(lengths);

        // Encoded with them, the prompt is the ids sampled.
        let replayed = format.encode(&rendered, std::slice::from_ref(&lengths), usize::MAX);
        let replayed = replayed.unwrap();
        prop_assert_eq!(&replayed[..start], &canonical[..start]);
        prop_assert_eq!(&replayed[start..], &sampled[..]);

        // Wherever the answer stands in a longer conversation, every other message
        // is encoded as before; a limit counts the ids it is encoded to.
        let both = format.render(&json!([user, before, user, answered, user]));
        let plain = format.encode(&both, &[], usize::MAX).unwrap();
        let turns = [TurnLengths::default(), lengths.clone()];
        let longer = format.encode(&both, &turns, usize::MAX).unwrap();
        let grown = sampled.len() as isize - turn.len() as isize;
        if format.keeps_reasoning() {
            prop_assert_eq!(longer.len() as isize - plain.len() as isize, grown);
            let found = longer.windows(sampled.len()).any(|w| w == &sampled[..]);
            prop_assert!(found || sampled.last() != turn.last());
        }
        prop_assert_eq!(decoded(codec, &longer), decoded(codec, &plain));
        prop_assert_eq!(format.encode(&both, &turns, longer.len()), None);
        prop_assert!(format.encode(&both, &turns, longer.len() + 1).is_some());

        // Lengths that are not the text's change nothing.
        let wrong = TurnLengths {
            reasoning: lengths.content.clone().map(|mut l| {
                l.push(1);
                l
            }),
            content: Some(vec![1]),
            calls: vec![Some(vec![255, 255]); 3],
            unfinished: None,
        };
        let ignored = format.encode(&rendered, &[wrong], usize::MAX).unwrap();
        prop_assert_eq!(decoded(codec, &ignored), decoded(codec, &canonical));

        // An answer cut off is checked as far as it goes: the run it stops in must
        // be whole.
        let at = 1 + usize::from(cut) % sampled.len();
        let cut = &sampled[..at];
        if let Some(lengths) = sampled_lengths(codec, &rendered, cut, 1, NEVER).unwrap() {
            let turn = turn_lengths(lengths);
            let replayed = format.encode(&rendered, &[turn], usize::MAX).unwrap();
            prop_assert_eq!(&replayed[start..start + at], cut);
        }

        // A run that holds none of the texts has no lengths to send, and a token
        // that is not the answer's has none either.
        let other = resampled(codec, turn, &picks, true);
        if let Some(lengths) = sampled_lengths(codec, &rendered, &other, 1, NEVER).unwrap() {
            let turn = turn_lengths(lengths);
            let replayed = format.encode(&rendered, &[turn], usize::MAX).unwrap();
            prop_assert_eq!(&replayed[start..], &other[..]);
        }
        let mut extra = sampled.clone();
        extra.insert(1 + picks[0] % sampled.len().max(2).min(sampled.len()), 11);
        prop_assert_eq!(
            sampled_lengths(codec, &rendered, &extra, 1, NEVER).unwrap(),
            None
        );
        prop_assert_eq!(
            sampled_lengths(codec, &rendered, &sampled, 1, &|| true).unwrap(),
            None
        );
        Ok((runs, grown))
    };
    // A byte a token: reasoning, text and, where a call has lengths, a call.
    let said = json!({
        "role": "assistant",
        "reasoning_content": "hello there",
        "content": "hello there",
        "tool_calls": [{"id": "c", "type": "function",
            "function": {"name": "f", "arguments": "{\"k0\":\"hello there\"}"}}],
    });
    let (runs, grown) = check((said.clone(), said, vec![0], 9)).unwrap();
    assert!(runs >= 2 && grown > 10, "{runs} runs, {grown} more tokens");
    runner
        .run(&strategy, |case| check(case).map(|_| ()))
        .unwrap();
}

/// A text an encoder would normalize (to NFC) was sampled as it stands, and comes back
/// so; and its model has no ordinary token longer than a length can say.
fn holds_raw<F: Format>(format: F, vocab: usize) {
    let codec = format.codec();
    let longest = (0..vocab as u32)
        .filter_map(|id| codec.token(id))
        .filter(|(_, added)| !added)
        .map(|(bytes, _)| bytes.len())
        .max();
    assert!(longest <= Some(255), "{longest:?}");

    let answered = |word: &str| {
        let user = json!({"role": "user", "content": "q"});
        format.render(
            &json!([user, {"role": "assistant", "reasoning_content": "r", "content": word}]),
        )
    };
    let plain = format
        .encode(&answered("cafeQ now"), &[], usize::MAX)
        .unwrap();
    let start = last_turn(codec, &plain).unwrap();
    let mut sampled = resampled(codec, &plain[start..], &[0], false);
    let mark = codec.ordinary_token(b"Q").unwrap();
    let at = sampled.iter().position(|id| *id == mark).unwrap();
    let accent = "\u{301}"
        .bytes()
        .map(|b| codec.ordinary_token(&[b]).unwrap());
    sampled.splice(at..=at, accent);

    let rendered = answered("cafe\u{301} now");
    let lengths = sampled_lengths(codec, &rendered, &sampled, 1, NEVER).unwrap();
    let turn = turn_lengths(lengths.expect("the text is the answer's"));
    assert!(turn.content.is_some());
    let replayed = format.encode(&rendered, &[turn], usize::MAX).unwrap();
    assert_eq!(&replayed[start..], &sampled[..]);
}

#[test]
fn text_an_encoder_normalizes_comes_back_as_it_was_sampled() {
    for (format, dir) in [
        (ChatFormat::MimoV2_6, "mimo"),
        (ChatFormat::DeepSeekV4_1, "deepseek"),
        (ChatFormat::Qwen3_8, "qwen"),
        (ChatFormat::Qwen3_5, "qwen35"),
    ] {
        let text = Text::load(format, dir);
        let vocab = text.tokenizer.vocab_size();
        holds_raw(text, vocab);
    }
    holds_raw(support::tokenizer(), support::tokenizer().vocab_size());
}

fn decoded(codec: &impl Codec, ids: &[u32]) -> Vec<u8> {
    ids.iter()
        .flat_map(|id| codec.token(*id).unwrap().0.to_vec())
        .collect()
}

#[test]
fn a_mimo_answer_comes_back_as_it_was_sampled() {
    holds(Text::load(ChatFormat::MimoV2_6, "mimo"));
}

#[test]
fn a_deepseek_answer_comes_back_as_it_was_sampled() {
    holds(Text::load(ChatFormat::DeepSeekV4_1, "deepseek"));
}

#[test]
fn a_qwen38_answer_comes_back_as_it_was_sampled() {
    holds(Text::load(ChatFormat::Qwen3_8, "qwen"));
}

#[test]
fn a_qwen35_answer_comes_back_as_it_was_sampled() {
    holds(Text::load(ChatFormat::Qwen3_5, "qwen35"));
}

#[test]
fn a_qwen4_answer_comes_back_as_it_was_sampled() {
    holds(support::tokenizer());
}

/// The lengths of a raw text are used for all of it or none: a list that is the beginning
/// of the text's, or goes on past it, changes no id, though every piece it names is a token.
fn raw_lengths_add_up<F: Format>(
    format: F,
    raw: &str,
    added: &str,
    prompt: &<F::Codec as Codec>::Prompt,
) {
    let at = raw.find(added).unwrap();
    let mut sizes = vec![1; at];
    sizes.push(u8::try_from(added.len()).unwrap());
    sizes.extend(vec![1; raw.len() - at - added.len()]);
    let encoded = |sizes: Option<&[u8]>| {
        let turns = [TurnLengths {
            unfinished: sizes.map(Lengths::from),
            ..TurnLengths::default()
        }];
        format.encode(prompt, &turns, usize::MAX).unwrap()
    };
    let plain = encoded(None);
    assert!(encoded(Some(&sizes)).len() > plain.len());
    assert_eq!(encoded(Some(&sizes[..sizes.len() - 1])), plain);
    sizes.push(1);
    assert_eq!(encoded(Some(&sizes)), plain);
}

#[test]
fn the_lengths_of_a_raw_text_are_used_whole_or_not() {
    let messages =
        json!([{"role": "user", "content": "q"}, {"role": "assistant", "content": null}]);
    let input = ChatInput::from_json(&messages.to_string(), None).unwrap();
    let raw = "<tool_call>\n<function=look>\n<parameter=q>\nthe tides";
    let prompt = qwen4::encode_unfinished(&input, &qwen4::EncodeOptions::default(), raw).unwrap();
    raw_lengths_add_up(support::tokenizer(), raw, "<tool_call>", &prompt);
    let raw = "\n\n<｜DSML｜ calls>\nthe tides";
    let prompt =
        deepseek::encode_unfinished(&input, deepseek::EncodeOptions::new(true), raw).unwrap();
    let text = Text::load(ChatFormat::DeepSeekV4_1, "deepseek");
    raw_lengths_add_up(text, raw, "｜DSML｜", &prompt);
    let raw = "<tool_call>\n<function=look>\n<parameter=q>\nthe tides";
    for (format, dir) in [
        (ChatFormat::Qwen3_8, "qwen"),
        (ChatFormat::Qwen3_5, "qwen35"),
    ] {
        let fixtures = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures");
        let template = qwen::ChatTemplate::from_model_dir(&fixtures.join(dir)).unwrap();
        let open = template.render_unfinished(&input, &qwen::RenderOptions::default(), raw);
        let text = Text::load(format, dir);
        raw_lengths_add_up(text, raw, "<tool_call>", &open.unwrap().prompt);
    }
}
