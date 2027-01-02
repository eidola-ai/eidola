//! The pinned Muse Glimmer 1.5 tokenizer and prompt corpus, shared by its tests.

#![allow(dead_code)]

use std::io::Read;
use std::path::PathBuf;
use std::sync::OnceLock;

use eidola_common::items::Item;
use eidola_engine_chat::json::{self, Json};
use eidola_engine_chat::muse::{self, EncodeOptions, MusePrompt, ReasoningEffort};
use eidola_engine_chat::{ChatFormat, Tokenizer};
use serde_json::Value;

fn fixtures() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/muse")
}

/// The pinned tokenizer: the committed copies, or the model directory named by
/// `EIDOLA_MUSE_MODEL_DIR`. Loaded once per test binary.
pub fn tokenizer() -> &'static Tokenizer {
    static TOKENIZER: OnceLock<Tokenizer> = OnceLock::new();
    TOKENIZER.get_or_init(|| {
        let format = ChatFormat::MuseGlimmer1_5;
        if let Some(dir) = std::env::var_os("EIDOLA_MUSE_MODEL_DIR") {
            return Tokenizer::for_format_from_model_dir(format, &PathBuf::from(dir)).unwrap();
        }
        let compressed = std::fs::read(fixtures().join("tokenizer.json.gz")).unwrap();
        let mut json = Vec::new();
        flate2::read::GzDecoder::new(compressed.as_slice())
            .read_to_end(&mut json)
            .unwrap();
        let eos = std::fs::read(fixtures().join(format.eos_config_file())).unwrap();
        Tokenizer::for_format(format, &json, &eos).unwrap()
    })
}

/// A conversation with the reference's prompt for it.
pub struct Case {
    pub name: String,
    pub items: Vec<Item>,
    pub tools: Option<Json>,
    pub options: EncodeOptions,
    pub prompt: String,
    /// What the released template writes, where that is another text.
    pub template: Option<String>,
    pub ids: Vec<u32>,
}

impl Case {
    pub fn encode(&self, items: &[Item]) -> MusePrompt {
        muse::encode(items, self.tools.as_ref(), &self.options).unwrap()
    }
}

pub fn corpus() -> Vec<Case> {
    let text = std::fs::read_to_string(fixtures().join("encoding_cases.json")).unwrap();
    let corpus: Value = serde_json::from_str(&text).unwrap();
    assert_eq!(
        corpus["meta"]["tokenizer_sha256"].as_str(),
        Some(tokenizer().sha256())
    );
    let string = |value: &Value| value.as_str().map(str::to_string);
    corpus["cases"]
        .as_array()
        .unwrap()
        .iter()
        .map(|case| Case {
            name: string(&case["name"]).unwrap(),
            items: serde_json::from_value(case["items"].clone()).unwrap(),
            tools: case["tools"]
                .as_str()
                .map(|text| json::parse(text).unwrap()),
            options: EncodeOptions {
                reasoning_effort: case["effort"]
                    .as_str()
                    .map_or_else(Default::default, |name| {
                        ReasoningEffort::level(name).unwrap()
                    }),
                ..EncodeOptions::default()
            },
            prompt: string(&case["prompt"]).unwrap(),
            template: string(&case["template"]),
            ids: serde_json::from_value(case["ids"].clone()).unwrap(),
        })
        .collect()
}

/// The prompt's ids.
pub fn ids(prompt: &MusePrompt) -> Vec<u32> {
    tokenizer()
        .encode_runs_as_sampled(&prompt.prompt, &prompt.lengths, usize::MAX)
        .unwrap()
        .unwrap()
}
