//! Token-id comparison of the Qwen4 prompt encoder and tokenizer against the
//! model repository's reference (`encoding_qwen4.py`,
//! `tokenization_qwen4.py`).
//!
//! The expected prompts and ids in `fixtures/qwen4/` were produced by the
//! reference (`dev/qwen4_gen_fixtures.py`).

#[path = "support/qwen4.rs"]
mod support;

use eidola_engine_chat::json::Json;
use eidola_engine_chat::qwen4::{self, EncodeOptions, Qwen4Prompt, ReasoningEffort};
use eidola_engine_chat::{ChatError, ChatInput};
use support::{corpus, ids, tokenizer};

/// The README's example, with the ids it prints.
#[test]
fn readme_example() {
    let input = ChatInput::from_json(
        r#"[{"role": "user", "content": "Write a Python function to merge two sorted linked lists. <think>"}]"#,
        Some("[]"),
    )
    .unwrap();
    let options = EncodeOptions {
        add_generation_prompt: true,
        reasoning_effort: Some(ReasoningEffort::High),
        preserve_thinking: Some(true),
        ..EncodeOptions::default()
    };
    let prompt = qwen4::encode(&input, &options).unwrap();
    let got = tokenizer()
        .encode_prompt(&prompt, usize::MAX)
        .unwrap()
        .unwrap();
    let expected = [
        248045, 8678, 198, 24342, 286, 4879, 369, 716, 310, 1496, 13, 248046, 198, 248045, 846,
        198, 7734, 264, 12654, 709, 310, 10562, 1330, 10300, 10278, 11140, 13, 361, 26003, 29,
        248046, 198, 248045, 74455, 198, 248068,
    ];
    assert_eq!(got, expected);
    // The `<think>` the user wrote is text: ` <`, `think`, `>`.
    assert_eq!(&got[27..30], &[361, 26003, 29]);
    assert_eq!(tokenizer().decode(&got).unwrap(), prompt.text());
}

#[test]
fn vocabulary_and_end_of_sequence() {
    let t = tokenizer();
    assert_eq!(t.vocab_size(), 248_320);
    assert_eq!(t.eos_token_ids(), &[248046, 248044]);
    assert_eq!(t.special_id("<|im_end|>"), Some(248046));
    assert_eq!(t.special_id("<think>"), Some(248068));
    assert_eq!(t.special_id("<|reserved_token_248319|>"), Some(248_319));
    assert_eq!(t.token_bytes(248_320), None);
    assert_eq!(t.decode(&[248_320]), Err(ChatError::UnknownToken(248_320)));
}

#[test]
fn tokenizer_matches_tiktoken() {
    let cases = corpus("token_cases.json");
    let cases = cases["cases"].as_array().unwrap();
    assert!(cases.len() >= 400);
    let t = tokenizer();
    let mut failures = Vec::new();
    for case in cases {
        let text = case["text"].as_str().unwrap();
        let ordinary = t.encode_ordinary(text).unwrap();
        let special = t.encode_with_specials(text).unwrap();
        if ordinary != ids(&case["ordinary"]) || special != ids(&case["special"]) {
            failures.push(format!("{text:?}"));
        }
        assert_eq!(t.decode(&ordinary).unwrap(), text);
        assert_eq!(t.decode(&special).unwrap(), text);
        assert!(ordinary.iter().all(|&id| !t.is_special(id)));
    }
    assert!(
        failures.is_empty(),
        "{} differ: {failures:#?}",
        failures.len()
    );
}

fn flag(value: &serde_json::Value) -> Result<Option<bool>, ()> {
    match value {
        serde_json::Value::Null => Ok(None),
        serde_json::Value::Bool(b) => Ok(Some(*b)),
        // "unset" leaves the reference's default, which is `true`.
        serde_json::Value::String(s) if s == "unset" => Ok(None),
        _ => Err(()),
    }
}

/// The case's options, or `None` where they are outside what the encoder
/// takes (the reference refuses those too).
fn options(case: &serde_json::Value) -> Option<EncodeOptions> {
    let reasoning_effort = match &case["reasoning_effort"] {
        serde_json::Value::Null => None,
        value => Some(ReasoningEffort::level(value.as_str()?)?),
    };
    Some(EncodeOptions {
        add_generation_prompt: case["add_generation_prompt"].as_bool().unwrap(),
        enable_thinking: flag(&case["enable_thinking"]).ok()?,
        reasoning_effort,
        preserve_thinking: flag(&case["preserve_thinking"]).ok()?,
        continue_final_message: None,
    })
}

fn encode(case: &serde_json::Value) -> Result<Qwen4Prompt, ChatError> {
    let input = ChatInput::from_json(case["messages"].as_str().unwrap(), case["tools"].as_str())?;
    let options = options(case).ok_or(ChatError::InvalidInput("options".into()))?;
    qwen4::encode(&input, &options)
}

#[test]
fn encoder_matches_reference() {
    let corpus = corpus("encoding_cases.json");
    let cases = corpus["cases"].as_array().unwrap();
    let t = tokenizer();
    let mut failures = Vec::new();
    let (mut rendered, mut refused) = (0, 0);
    for case in cases {
        let name = case["name"].as_str().unwrap();
        let got = encode(case);
        let served = case["served"].as_bool().unwrap();
        match (case.get("ids"), got) {
            (Some(expected), Ok(prompt)) if served => {
                let text = case["text"].as_str().unwrap();
                if prompt.text() != text {
                    failures.push(format!(
                        "{name}: text\n  rust:   {:?}\n  python: {text:?}",
                        prompt.text()
                    ));
                    continue;
                }
                let got = t.encode_prompt(&prompt, usize::MAX).unwrap().unwrap();
                if got != ids(expected) {
                    failures.push(format!("{name}: ids"));
                    continue;
                }
                assert_eq!(
                    prompt.segments().len() as u64,
                    case["segments"].as_u64().unwrap(),
                    "{name}"
                );
                // A limit at the length refuses; one past it does not.
                assert_eq!(t.encode_prompt(&prompt, got.len()).unwrap(), None, "{name}");
                assert_eq!(
                    t.encode_prompt(&prompt, got.len() + 1).unwrap().as_ref(),
                    Some(&got)
                );
                rendered += 1;
            }
            (Some(_), Err(e)) if !served => {
                assert!(
                    matches!(
                        e,
                        ChatError::InvalidInput(_) | ChatError::UnsupportedContent(_)
                    ),
                    "{name}: {e:?}"
                );
                refused += 1;
            }
            (None, Err(ChatError::InvalidInput(_))) => refused += 1,
            (expected, got) => failures.push(format!(
                "{name}: reference {}, rust {got:?}",
                if expected.is_some() {
                    "rendered".to_string()
                } else {
                    case["error"].to_string()
                }
            )),
        }
    }
    assert!(
        failures.is_empty(),
        "{} of {} differ:\n{}",
        failures.len(),
        cases.len(),
        failures.join("\n")
    );
    assert!(
        rendered >= 600 && refused >= 40,
        "{rendered} rendered, {refused} refused"
    );
    println!("{rendered} rendered, {refused} refused");
}

/// Every effort, with and without `enable_thinking`, and every
/// `preserve_thinking` setting, is in the corpus.
#[test]
fn corpus_covers_the_controls() {
    let corpus = corpus("encoding_cases.json");
    let cases = corpus["cases"].as_array().unwrap();
    for effort in ["xhigh", "high", "low", "off"] {
        for preserve in [
            serde_json::json!(true),
            serde_json::json!(false),
            serde_json::Value::Null,
            serde_json::json!("unset"),
        ] {
            assert!(
                cases.iter().any(|c| c.get("ids").is_some()
                    && c["reasoning_effort"] == effort
                    && c["preserve_thinking"] == preserve
                    && c["messages"].as_str().unwrap().contains("reasoning")),
                "{effort} {preserve}"
            );
        }
    }
}

#[test]
fn request_options() {
    let parse = |text: &str| eidola_engine_chat::json::parse(text).unwrap();
    let options = |e: Option<&str>, r: Option<&str>, p: Option<&str>| {
        let (e, r, p) = (e.map(parse), r.map(parse), p.map(parse));
        EncodeOptions::from_request(e.as_ref(), r.as_ref(), p.as_ref())
    };
    let ok = options(None, Some("\"low\""), Some("false")).unwrap();
    assert_eq!(ok.effort().unwrap(), ReasoningEffort::Low);
    assert!(ok.add_generation_prompt);
    assert_eq!(ok.preserve_thinking, Some(false));
    assert_eq!(
        options(Some("null"), None, None).unwrap().effort().unwrap(),
        ReasoningEffort::High
    );
    for (e, r, p) in [
        (Some("false"), Some("\"high\""), None),
        (Some("true"), Some("\"off\""), None),
        (None, Some("\"medium\""), None),
        (None, Some("\"none\""), None),
        (None, Some("1"), None),
        (Some("1"), None, None),
        (None, None, Some("\"yes\"")),
    ] {
        assert!(options(e, r, p).is_err(), "{e:?} {r:?} {p:?}");
    }
    let _ = Json::Null;
}

/// A message that is one huge piece: every limit gives what the unlimited
/// encoding implies (`None` at or below its length, the same ids above it),
/// whether the piece is refused before merging or merged and cut off.
#[test]
fn huge_piece_limits_match_unlimited() {
    let t = tokenizer();
    for content in ["a".repeat(100_000), " ".repeat(100_000) + "x"] {
        let messages = serde_json::json!([{"role": "user", "content": content}]).to_string();
        let input = ChatInput::from_json(&messages, Some("[]")).unwrap();
        let prompt = qwen4::encode(&input, &EncodeOptions::default()).unwrap();
        let whole = t.encode_prompt(&prompt, usize::MAX).unwrap().unwrap();
        let (spanned, spans) = t.encode_prompt_spans(&prompt, usize::MAX).unwrap().unwrap();
        assert_eq!(spanned, whole);
        let n = whole.len();
        for limit in [0, 1, 2, 10, 100, 781, 782, 783, n / 2, n - 1, n] {
            assert_eq!(t.encode_prompt(&prompt, limit).unwrap(), None, "{limit}");
            assert_eq!(t.encode_prompt_spans(&prompt, limit).unwrap(), None);
        }
        for limit in [n + 1, n + 2] {
            assert_eq!(
                t.encode_prompt(&prompt, limit).unwrap(),
                Some(whole.clone())
            );
            assert_eq!(
                t.encode_prompt_spans(&prompt, limit).unwrap(),
                Some((whole.clone(), spans.clone()))
            );
        }
    }
}
