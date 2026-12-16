//! The shared prompt rules read an encoded JSON string as this crate's parser does
//! (`eidola_common::prompt_rules::decode`), and strip with Python's whitespace as its
//! templates do: held to one answer here on every text generated.

use eidola_common::prompt_rules::{DecodeError, Decoded, decode, is_py_whitespace};
use eidola_engine_chat::json::{self, Json};
use proptest::prelude::*;
use proptest::test_runner::{Config, TestRunner};

/// The parser's answer, read as the shared decoder states it.
fn parsed(text: &str, constants: bool) -> Result<Decoded, DecodeError> {
    let result = if constants {
        json::parse_python_lenient(text)
    } else {
        json::parse(text)
    };
    match result {
        Ok(Json::Object(_)) => Ok(Decoded::Object),
        Ok(Json::Array(items)) => Ok(Decoded::Array {
            all_objects: items.iter().all(|i| matches!(i, Json::Object(_))),
        }),
        Ok(Json::Str(s)) => Ok(Decoded::String(s)),
        Ok(_) => Ok(Decoded::Scalar),
        Err(e) => Err(match e.message {
            "lone surrogate" => DecodeError::LoneSurrogate,
            "nesting too deep" => DecodeError::TooDeep,
            _ => DecodeError::Malformed,
        }),
    }
}

const FRAGMENTS: &[&str] = &[
    "{",
    "}",
    "[",
    "]",
    ":",
    ",",
    " ",
    "\t",
    "\n",
    "\u{a0}",
    "\u{b}",
    "\"",
    "\"a\"",
    "\"k\":",
    "\\",
    "\\u",
    "\\ud800",
    "\\udc00",
    "\\ud83d\\ude00",
    "\\u00e9",
    "\\uZZ",
    "\\n",
    "\\x",
    "1",
    "-",
    "0",
    "01",
    "1.",
    "1.5",
    "1e",
    "1e+",
    "1e400",
    "-0",
    "2.5E-3",
    "null",
    "nul",
    "true",
    "false",
    "NaN",
    "Infinity",
    "-Infinity",
    "Inf",
    "\u{1}",
    "é",
    "\u{e000}",
    "x",
];

fn text() -> impl Strategy<Value = String> {
    let whole = prop::sample::select(vec![
        "\"\\ud800\"".to_string(),
        "[\"\\ud800\", 1".to_string(),
        "[1,, \"\\ud800\"]".to_string(),
        "7".repeat(4300),
        "7".repeat(4301),
        format!("[{}.5]", "7".repeat(4301)),
        format!("{}{}", "[".repeat(255), "]".repeat(255)),
        format!("{}1{}", "[".repeat(255), "]".repeat(255)),
        format!("{}{}", "[".repeat(256), "]".repeat(256)),
        format!("{}1{}", "[".repeat(256), "]".repeat(256)),
        format!("{}{}", "[".repeat(257), "]".repeat(257)),
        format!("{}\"\\ud800\"", "[".repeat(256)),
        "\"{\\\"a\\\": 1}\"".to_string(),
    ]);
    let pieces = prop::collection::vec(prop::sample::select(FRAGMENTS), 0..12)
        .prop_map(|parts| parts.concat());
    (prop::option::of(whole), pieces, any::<bool>()).prop_map(|(whole, pieces, before)| match whole
    {
        None => pieces,
        Some(w) if before => w + &pieces,
        Some(w) => pieces + &w,
    })
}

#[test]
fn the_shared_decoder_reads_every_text_as_the_parser_does() {
    let mut runner = TestRunner::new(Config {
        failure_persistence: None,
        ..Config::default()
    });
    let cases = std::sync::atomic::AtomicUsize::new(0);
    runner
        .run(&(text(), any::<bool>()), |(text, constants)| {
            cases.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            prop_assert_eq!(
                decode(&text, constants),
                parsed(&text, constants),
                "{:?}",
                text
            );
            Ok(())
        })
        .unwrap();
    eprintln!("{} texts decoded", cases.into_inner());
}

#[test]
fn the_shared_whitespace_is_the_templates() {
    for c in (0..=0x10ffff).filter_map(char::from_u32) {
        assert_eq!(
            is_py_whitespace(c),
            eidola_engine_chat::pysem::is_py_space(c),
            "{c:?}"
        );
    }
}
