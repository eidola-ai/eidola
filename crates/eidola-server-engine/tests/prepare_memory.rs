//! Peak allocations from parsing through preparation, on the pinned tokenizers.
mod common;
#[path = "../../eidola-engine-chat/tests/support/counting.rs"]
mod counting;

use counting::{CURRENT, PEAK};
use eidola_common::engine_deployment::{
    PREPARED_PER_BODY_BYTE, caps, ordered_tree_bytes, read_slot_bytes,
};
use eidola_common::engine_protocol::{
    GATEWAY_MAX_REQUEST_BODY_BYTES, MAX_REQUEST_BODY_BYTES, check_request_json,
};
use eidola_engine::secret::SaltDeriver;
use eidola_server_engine::{api::parse_request, pipeline};
use std::sync::atomic::Ordering;

// All measurements in this binary share one allocator's counters.
static MEASUREMENT: std::sync::Mutex<()> = std::sync::Mutex::new(());

#[test]
#[ignore = "large normalization and BPE allocation shapes"]
fn expanded_words_peak() {
    let _measurement = MEASUREMENT.lock().unwrap();
    let salts = SaltDeriver::new();
    for (name, load) in [
        ("mimo", common::loaded as fn() -> _),
        ("deepseek", common::deepseek_loaded),
        ("qwen", common::qwen_loaded),
        ("qwen35", common::qwen35_loaded),
        ("qwen4", common::qwen4_loaded),
    ] {
        let model = load();
        for size in [
            16 * 1024 * 1024 + 4096,
            GATEWAY_MAX_REQUEST_BODY_BYTES,
            MAX_REQUEST_BODY_BYTES,
        ] {
            for (shape, pattern) in [
                ("spaced_marks", "\u{344}"),
                ("spaced_music", "\u{1d160}"),
                ("spaced_letters_marks", "a\u{344}"),
                (
                    "spaced_letters",
                    "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ",
                ),
                ("reordered_marks", "\u{315}\u{344}\u{327}"),
                ("hangul", "각"),
            ] {
                let prefix = r#"{"model":"m","stream":true,"stream_options":{"include_usage":true},"messages":[{"role":"user","content":"a "#;
                let suffix = "\"}]}";
                let repeats = (size - prefix.len() - suffix.len()) / pattern.len();
                let mut body = String::with_capacity(size);
                body.push_str(prefix);
                for _ in 0..repeats {
                    body.push_str(pattern);
                }
                body.push_str(suffix);
                body.extend(std::iter::repeat_n(' ', size - body.len()));
                let values = check_request_json(body.as_bytes()).unwrap().values;
                let before = CURRENT.load(Ordering::SeqCst);
                let req = parse_request(body.as_bytes(), "m").unwrap();
                PEAK.store(CURRENT.load(Ordering::SeqCst), Ordering::SeqCst);
                let result = pipeline::prepare(&model, &salts, caps::MAX_MODEL_LEN, 1, req);
                let peak = PEAK.load(Ordering::SeqCst) - before;
                let budget = ordered_tree_bytes(size as u64, values as u64)
                    + size as u64 * PREPARED_PER_BODY_BYTE;
                assert!(
                    matches!(
                        &result,
                        Ok(_)
                            | Err(eidola_server_engine::error::ApiError::ContextLengthExceeded(_))
                    ),
                    "{name}/{shape}: {:?}",
                    result.as_ref().err()
                );
                println!(
                    "EXPANDED {name} {shape} {size} {peak} {:.4} {}",
                    peak as f64 / size as f64,
                    result.is_ok()
                );
                assert!(
                    peak as u64 <= budget,
                    "{name}/{shape}/{size}: {peak} > {budget}"
                );
            }
        }
    }
}

#[test]
fn preparation_peak_is_reserved() {
    // The ID vector's window bound is independent of a small body's size.
    // Its allocate-before-free growth needs at most six bytes per position.
    // Cap-sized measurements must fit the linear slot reservation alone.
    preparation_peaks(&[256 << 10], 6 * u64::from(caps::MAX_MODEL_LEN));
}

#[test]
#[ignore = "preparation allocations at both request body caps"]
fn preparation_peak_at_body_caps() {
    preparation_peaks(
        &[
            4 << 20,
            GATEWAY_MAX_REQUEST_BODY_BYTES,
            MAX_REQUEST_BODY_BYTES,
        ],
        0,
    );
}

/// An answer sent back with the lengths it was sampled in is prepared within the same
/// reservation, whether it fits the window or not.
#[test]
fn an_answer_with_its_lengths_is_prepared_within_the_reservation() {
    let _measurement = MEASUREMENT.lock().unwrap();
    let salts = SaltDeriver::new();
    for (name, load) in [
        ("mimo", common::loaded as fn() -> _),
        ("deepseek", common::deepseek_loaded),
        ("qwen", common::qwen_loaded),
        ("qwen35", common::qwen35_loaded),
        ("qwen4", common::qwen4_loaded),
    ] {
        let model = load();
        for (text, fits) in [(200_000usize, true), (2 << 20, false), (15 << 20, false)] {
            let lengths = eidola_common::items::TokenLengths::from_lengths(vec![1; text]).unwrap();
            let body = serde_json::json!({
                "model": "m",
                "input": [
                    {"type": "message", "role": "user", "content": "hi"},
                    {"type": "message", "role": "assistant", "content": "a".repeat(text),
                        "tokens": lengths.as_str()},
                    {"type": "message", "role": "user", "content": "hi"},
                ],
            })
            .to_string();
            drop(lengths);
            let values = check_request_json(body.as_bytes()).unwrap().values;
            let size = body.len() as u64;
            let budget = ordered_tree_bytes(size, values as u64)
                + size * PREPARED_PER_BODY_BYTE
                + 6 * u64::from(caps::MAX_MODEL_LEN);
            let before = CURRENT.load(Ordering::SeqCst);
            let (request, kept) =
                eidola_server_engine::items::parse_request(body.as_bytes(), "m").unwrap();
            PEAK.store(CURRENT.load(Ordering::SeqCst), Ordering::SeqCst);
            let result = pipeline::prepare(&model, &salts, caps::MAX_MODEL_LEN, 1, request);
            let peak = PEAK.load(Ordering::SeqCst) - before;
            drop(kept);
            // The same answer without them: with them, a byte a token is kept, and no more
            // ids than the window has positions.
            let mut without: serde_json::Value = serde_json::from_str(&body).unwrap();
            without["input"][1]
                .as_object_mut()
                .unwrap()
                .remove("tokens");
            let without = without.to_string();
            let before = CURRENT.load(Ordering::SeqCst);
            let (request, kept) =
                eidola_server_engine::items::parse_request(without.as_bytes(), "m").unwrap();
            PEAK.store(CURRENT.load(Ordering::SeqCst), Ordering::SeqCst);
            drop(pipeline::prepare(
                &model,
                &salts,
                caps::MAX_MODEL_LEN,
                1,
                request,
            ));
            let plain = PEAK.load(Ordering::SeqCst) - before;
            drop(kept);
            println!("LENGTHS {name} {text} {peak} {plain} {budget}");
            let most = plain + text + 6 * caps::MAX_MODEL_LEN as usize;
            assert!(peak <= most, "{name}/{text}: {peak} > {most}");
            // The Qwen3 templates drop an answer's empty reasoning before a user's message,
            // and the run its text is then part of is another: these are not its lengths.
            if !name.starts_with("qwen") || name == "qwen4" {
                let tokens = result
                    .as_ref()
                    .map(|prepared| prepared.prompt_tokens as usize);
                assert_eq!(tokens.is_ok(), fits, "{name}/{text}");
                assert!(
                    tokens.is_err() || tokens.is_ok_and(|n| n > text),
                    "{name}: a token a byte"
                );
            }
            assert!(peak as u64 <= budget, "{name}/{text}: {peak} > {budget}");
        }
    }
}

fn preparation_peaks(sizes: &[usize], fixed_token_bytes: u64) {
    let _measurement = MEASUREMENT.lock().unwrap();
    let salts = SaltDeriver::new();
    for (name, load) in [
        ("mimo", common::loaded as fn() -> _),
        ("deepseek", common::deepseek_loaded),
        ("qwen", common::qwen_loaded),
        ("qwen35", common::qwen35_loaded),
        ("qwen4", common::qwen4_loaded),
    ] {
        let model = load();
        for &size in sizes {
            for (shape, pattern) in [
                ("english", "The quick brown fox jumps over the lazy dog. "),
                ("cjk", "你好世界日本語"),
                ("digits", "1234567890"),
                ("letters", "a b c d e f "),
                ("letter_run", "a"),
                ("whitespace", " \t\n\r"),
                ("added", "<|im_start|><|im_end|><think>｜DSML｜"),
                (
                    "word",
                    "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ",
                ),
                ("combining", "\u{344}"),
                ("nfc_expansion", "\u{1d160}"),
                ("spaces", " "),
                ("newlines", "\n"),
            ] {
                let wrap = |s: &str| {
                    format!(
                        r#"{{"model":"m","stream":true,"stream_options":{{"include_usage":true}},"messages":[{{"role":"user","content":{}}}]}}"#,
                        serde_json::to_string(s).unwrap()
                    )
                };
                // A saturated text body and a fitting prompt in a body padded to
                // the same cap exercise both outcomes for every shape. The latter
                // remains below the window even at three NFC bytes per input byte.
                for fitting in [false, true] {
                    let escaped = serde_json::to_string(pattern).unwrap().len() - 2;
                    let repeats = (size - wrap("").len()) / escaped;
                    let repeats = if fitting {
                        repeats.min(200_000 / pattern.len())
                    } else {
                        repeats
                    };
                    let text = pattern.repeat(repeats);
                    let mut body = wrap(&text);
                    body.extend(std::iter::repeat_n(' ', size - body.len()));
                    drop(text);
                    let values = check_request_json(body.as_bytes()).unwrap().values;
                    let budget = ordered_tree_bytes(size as u64, values as u64)
                        + size as u64 * PREPARED_PER_BODY_BYTE
                        + fixed_token_bytes;
                    let limits: &[u32] = if fitting {
                        &[caps::MAX_MODEL_LEN]
                    } else {
                        &[131_072, caps::MAX_MODEL_LEN]
                    };
                    for &limit in limits {
                        let before = CURRENT.load(Ordering::SeqCst);
                        PEAK.store(before, Ordering::SeqCst);
                        let req = parse_request(body.as_bytes(), "m").unwrap();
                        let read_peak = PEAK.load(Ordering::SeqCst) - before + body.len();
                        assert!(read_peak as u64 <= read_slot_bytes(size as u64, values as u64));
                        // The HTTP task drops the body before preparation. Its
                        // parsed tree stays included in the admission peak.
                        PEAK.store(CURRENT.load(Ordering::SeqCst), Ordering::SeqCst);
                        let result = pipeline::prepare(&model, &salts, limit, 1, req);
                        let peak = PEAK.load(Ordering::SeqCst) - before;
                        if fitting {
                            assert!(result.is_ok(), "{name}/{shape}: fitting prompt refused");
                        }
                        let status = match result {
                            Ok(p) => format!("ok:{}", p.prompt_tokens),
                            Err(eidola_server_engine::error::ApiError::ContextLengthExceeded(
                                _,
                            )) => "window".into(),
                            // Qwen4's pre-tokenizer gives up on a long enough run of
                            // whitespace, and the request is refused; what it held to
                            // get there is measured all the same.
                            Err(eidola_server_engine::error::ApiError::InvalidRequest(m))
                                if name == "qwen4" && m.contains("did not cover the text") =>
                            {
                                "refused".into()
                            }
                            Err(e) => panic!("{e:?}"),
                        };
                        let shape = if fitting {
                            format!("{shape}_fit")
                        } else {
                            shape.to_owned()
                        };
                        println!("PREPARE {name} {shape} {size} {limit} {peak} {budget} {status}");
                        assert!(
                            peak as u64 <= budget,
                            "{name}/{shape}/{size}/{limit}: {peak} > {budget}"
                        );
                    }
                }
            }
        }
    }
}

#[test]
#[ignore = "rendering and nested request data at both body caps"]
fn rendered_data_peak() {
    let _measurement = MEASUREMENT.lock().unwrap();
    let salts = SaltDeriver::new();
    for (name, load) in [
        ("mimo", common::loaded as fn() -> _),
        ("deepseek", common::deepseek_loaded),
        ("qwen", common::qwen_loaded),
        ("qwen35", common::qwen35_loaded),
        ("qwen4", common::qwen4_loaded),
    ] {
        let model = load();
        for size in [
            16 * 1024 * 1024 + 4096,
            GATEWAY_MAX_REQUEST_BODY_BYTES,
            MAX_REQUEST_BODY_BYTES,
        ] {
            for shape in [
                "description",
                "arguments",
                "reasoning",
                "parts",
                "parameters",
                "parameters_tail",
                "escaped",
                "schema",
            ] {
                let mut request = serde_json::json!({
                    "model": "m", "stream": true, "stream_options": {"include_usage": true},
                    "messages": [{"role": "user", "content": "hi"}]
                });
                let text = format!("a {}\n", "\u{344}".repeat((size - 8192) / 2));
                match shape {
                    "description" => {
                        request["tools"] = serde_json::json!([{"type":"function", "function":{"name":"f", "description":text, "parameters":{"type":"object"}}}])
                    }
                    "arguments" => {
                        request["messages"] = serde_json::json!([
                            {"role":"user", "content":"hi"},
                            {"role":"assistant", "tool_calls":[{"id":"c", "type":"function", "function":{"name":"f", "arguments":serde_json::to_string(&serde_json::json!({"a": text})).unwrap()}}]},
                            {"role":"tool", "tool_call_id":"c", "content":"ok"}
                        ])
                    }
                    "reasoning" => {
                        request["messages"] = serde_json::json!([
                            {"role":"user", "content":"hi"},
                            {"role":"assistant", "content":"ok", "reasoning_content":text},
                            {"role":"user", "content":"hi"}
                        ])
                    }
                    "escaped" => {
                        request["messages"][0]["content"] =
                            serde_json::Value::String(format!("{}\n", "a".repeat(size - 8192)))
                    }
                    "parts" => {
                        let part = serde_json::json!({"type":"text", "text":"a"});
                        request["messages"][0]["content"] =
                            serde_json::Value::Array(vec![part; 50_000]);
                    }
                    "parameters" | "parameters_tail" => {
                        let args: serde_json::Map<_, _> = (0..120_000)
                            .map(|i| (format!("a{i}"), serde_json::json!("")))
                            .collect();
                        request["messages"] = serde_json::json!([
                            {"role":"user", "content":"hi"},
                            {"role":"assistant", "tool_calls":[{"id":"c", "type":"function", "function":{"name":"f", "arguments":args}}]},
                            {"role":"tool", "tool_call_id":"c", "content":"ok"}
                        ]);
                        if shape == "parameters_tail" {
                            // Combine per-parameter markup with a nearly full
                            // body of NFC-expanding text and a long whitespace run.
                            let base = serde_json::to_string(&request).unwrap().len();
                            let spaces = 1_000_005;
                            let content = format!(
                                "a{}{}",
                                " ".repeat(spaces),
                                "\u{344}".repeat((size - base - spaces - 8192) / 2)
                            );
                            request["messages"][1]["tool_calls"][0]["function"]["arguments"]["a0"] =
                                serde_json::Value::String(content);
                        }
                    }
                    "schema" => {
                        request["tools"] = serde_json::json!([{"type":"function", "function":{"name":"f", "parameters":vec![serde_json::json!({"a":[0]}); 60_000]}}])
                    }
                    _ => unreachable!(),
                }
                let mut body = serde_json::to_string(&request).unwrap();
                drop(request);
                drop(text);
                assert!(body.len() <= size);
                body.extend(std::iter::repeat_n(' ', size - body.len()));
                let values = check_request_json(body.as_bytes()).unwrap().values;
                let before = CURRENT.load(Ordering::SeqCst);
                let req = parse_request(body.as_bytes(), "m").unwrap();
                PEAK.store(CURRENT.load(Ordering::SeqCst), Ordering::SeqCst);
                let result = pipeline::prepare(&model, &salts, caps::MAX_MODEL_LEN, 1, req);
                let peak = PEAK.load(Ordering::SeqCst) - before;
                let budget = ordered_tree_bytes(size as u64, values as u64)
                    + size as u64 * PREPARED_PER_BODY_BYTE;
                assert!(
                    match &result {
                        Ok(_)
                        | Err(eidola_server_engine::error::ApiError::ContextLengthExceeded(_)) => {
                            true
                        }
                        // As in `preparation_peaks`: Qwen4's pre-tokenizer refuses a long
                        // enough whitespace run.
                        Err(eidola_server_engine::error::ApiError::InvalidRequest(m)) => {
                            name == "qwen4" && m.contains("did not cover the text")
                        }
                        Err(_) => false,
                    },
                    "{name}/{shape}: {:?}",
                    result.as_ref().err()
                );
                println!(
                    "RENDERED {name} {shape} {size} {values} {peak} {:.4} {}",
                    peak as f64 / size as f64,
                    result.is_ok()
                );
                assert!(peak as u64 <= budget);
            }
        }
    }
}
