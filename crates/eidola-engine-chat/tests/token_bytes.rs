//! What token lengths rest on (`eidola_common::items::TokenLengths`): in every
//! tokenizer a node serves, no two ordinary tokens have the same bytes, so a
//! text and the lengths of its tokens say which tokens they are; and every
//! byte is a token by itself, so a text can be split into as many tokens as it
//! has bytes, which is why a request is priced by their number.

use std::collections::HashSet;
use std::io::Read;
use std::path::PathBuf;

use eidola_engine_chat::qwen4::Qwen4Tokenizer;
use eidola_engine_chat::{ChatFormat, Tokenizer};

fn file(path: &str) -> Vec<u8> {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures")
        .join(path);
    let bytes = std::fs::read(&path).unwrap();
    if path.extension().is_none_or(|e| e != "gz") {
        return bytes;
    }
    let mut out = Vec::new();
    flate2::read::GzDecoder::new(bytes.as_slice())
        .read_to_end(&mut out)
        .unwrap();
    out
}

fn check(name: &str, tokens: impl Iterator<Item = Vec<u8>>) {
    let mut seen = HashSet::new();
    for bytes in tokens {
        assert!(!bytes.is_empty(), "{name}: an empty token");
        assert!(
            seen.insert(bytes.clone()),
            "{name}: {bytes:?} is two tokens"
        );
    }
    assert!(seen.len() > 100_000, "{name}: {} tokens", seen.len());
    for byte in 0..=u8::MAX {
        assert!(seen.contains(&vec![byte]), "{name}: no token for {byte:#x}");
    }
}

fn check_format(format: ChatFormat, dir: &str, config: &str) {
    let json = file(&format!("{dir}/tokenizer.json.gz"));
    let config = file(&format!("{dir}/{config}"));
    let tokenizer = Tokenizer::for_format(format, &json, &config).unwrap();
    let ordinary = (0..tokenizer.vocab_size() as u32).filter(|id| !tokenizer.is_added(*id));
    let bytes = ordinary.filter_map(|id| tokenizer.token_bytes(id).map(|b| b.to_vec()));
    check(dir, bytes);
}

#[test]
fn a_mimo_tokens_bytes_are_its_alone() {
    check_format(ChatFormat::MimoV2_6, "mimo", "generation_config.json");
}

#[test]
fn a_deepseek_tokens_bytes_are_its_alone() {
    check_format(ChatFormat::DeepSeekV4_1, "deepseek", "config.json");
}

#[test]
fn a_qwen38_tokens_bytes_are_its_alone() {
    check_format(ChatFormat::Qwen3_8, "qwen", "generation_config.json");
}

#[test]
fn a_qwen35_tokens_bytes_are_its_alone() {
    check_format(ChatFormat::Qwen3_5, "qwen35", "config.json");
}

#[test]
fn a_muse_tokens_bytes_are_its_alone() {
    check_format(ChatFormat::MuseGlimmer1_5, "muse", "generation_config.json");
}

#[test]
fn a_qwen4_tokens_bytes_are_its_alone() {
    let tokenizer = Qwen4Tokenizer::from_bytes(
        &file("qwen4/tiktoken.model.gz"),
        &file("qwen4/tokenizer_config.json"),
        &file("qwen4/generation_config.json"),
    )
    .unwrap();
    let ordinary = (0..tokenizer.vocab_size() as u32).filter(|id| !tokenizer.is_special(*id));
    let bytes = ordinary.filter_map(|id| tokenizer.token_bytes(id).map(|b| b.to_vec()));
    check("qwen4", bytes);
}
