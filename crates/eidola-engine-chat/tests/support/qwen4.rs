//! The pinned Qwen4 tokenizer and fixture files, shared by the Qwen4 tests.

#![allow(dead_code)]

use std::io::Read;
use std::path::PathBuf;
use std::sync::OnceLock;

use eidola_engine_chat::qwen4::Qwen4Tokenizer;

pub fn fixtures() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/qwen4")
}

pub fn corpus(name: &str) -> serde_json::Value {
    serde_json::from_str(&std::fs::read_to_string(fixtures().join(name)).unwrap()).unwrap()
}

/// The pinned tokenizer: the committed copies, or the model directory named
/// by `EIDOLA_QWEN4_MODEL_DIR`. Loaded once per test binary.
pub fn tokenizer() -> &'static Qwen4Tokenizer {
    static TOKENIZER: OnceLock<Qwen4Tokenizer> = OnceLock::new();
    TOKENIZER.get_or_init(|| {
        if let Some(dir) = std::env::var_os("EIDOLA_QWEN4_MODEL_DIR") {
            return Qwen4Tokenizer::from_model_dir(&PathBuf::from(dir)).expect("pinned tokenizer");
        }
        let compressed = std::fs::read(fixtures().join("tiktoken.model.gz")).unwrap();
        let mut model = Vec::new();
        flate2::read::GzDecoder::new(compressed.as_slice())
            .read_to_end(&mut model)
            .unwrap();
        let config = std::fs::read(fixtures().join("tokenizer_config.json")).unwrap();
        let generation = std::fs::read(fixtures().join("generation_config.json")).unwrap();
        Qwen4Tokenizer::from_bytes(&model, &config, &generation).expect("pinned tokenizer")
    })
}

pub fn ids(value: &serde_json::Value) -> Vec<u32> {
    value
        .as_array()
        .unwrap()
        .iter()
        .map(|id| id.as_u64().unwrap() as u32)
        .collect()
}
