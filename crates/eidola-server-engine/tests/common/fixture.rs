//! A servable synthetic model directory, derived in Rust from the committed fixtures.
//!
//! The model crate's synthetic MiMo fixture has a 256-row head, but the node serves
//! through the real (pinned) MiMo tokenizer and template, whose ids reach 151,674. This
//! derives a model from the fixture with `embed_tokens` and `lm_head` widened to the real
//! padded head (152,576 rows): the fixture's 256 rows first, then deterministic
//! pseudo-random rows at the same scale. Every other tensor is copied byte for byte. The
//! chat artifacts are the chat crate's pinned fixture copies.
//!
//! The DeepSeek-V4.1 dev model is derived the same way from the model crate's synthetic
//! DeepSeek fixture (`tests/fixtures/deepseek_tiny`): its four vocabulary-shaped tensors
//! (the embedding, the head, and the drafter's Markov embedding and head) widened from 96
//! rows to the real tokenizer's 129,280; `config.json` with that vocabulary and the real
//! image token id (129,264), and the Engram compressed vocabulary of 99,092 classes the
//! node derives from that tokenizer; and the chat crate's pinned DeepSeek-V4.1
//! `tokenizer.json`. Like the released checkpoint, its shards carry no Engram map. Every
//! other tensor is the fixture's, byte for byte.
//!
//! The Qwen3.8 dev model is derived the same way from the model crate's synthetic Qwen
//! fixture (`tests/fixtures/qwen_tiny`): its embedding and head widened from 512 rows to
//! the released head's 248,320, `config.json` with that vocabulary and the released
//! special and vision token ids, and the chat crate's pinned Qwen3.8 `tokenizer.json`,
//! `chat_template.jinja` and `generation_config.json`. The head's rows of the vision
//! placeholders are zero, so they never rank among the dev model's random logits: the CPU
//! reference executor refuses to embed one (vision is not served), and a sampled one
//! would end the engine. Every other tensor is the fixture's, byte for byte.
//!
//! The Qwen3.5 dev model is derived the same way from the model crate's BF16 fixture with
//! a tied head (`tests/fixtures/qwen_tiny_bf16_tied`): its embedding, which is also its
//! head, widened to 248,320 rows, `config.json` as for Qwen3.8's, and the chat crate's
//! pinned Qwen3.5 `tokenizer.json` and `chat_template.jinja` (Qwen3.5's checkpoints ship
//! no `generation_config.json`, and neither does this). The embedding's rows of the vision
//! placeholders are zero, which as the head's rows keeps them out of the ranking as in
//! Qwen3.8's.
//!
//! The Muse Glimmer 1.5 dev model is derived the same way from the model crate's BF16
//! fixture (`tests/fixtures/muse_tiny_bf16`): its embedding and head widened from 512 rows
//! to the released 202,048, `config.json` with that vocabulary and the released special
//! and vision token ids, and the chat crate's pinned `tokenizer.json` and
//! `generation_config.json`. Its drafter, a model of its own, is derived likewise into
//! `drafter/`, the two codebooks of its candidates widened.
//!
//! The output is gibberish (random weights); tests assert structure and token-level
//! equality, never semantics.

#![allow(dead_code)]

use std::collections::BTreeMap;
use std::io::Read;
use std::path::{Path, PathBuf};

/// Rows of the widened head: MiMo-V2.6's padded vocabulary.
pub const WIDE_VOCAB: usize = 152_576;

const WIDENED: [&str; 2] = ["model.embed_tokens.weight", "lm_head.weight"];

fn crates_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("crates/")
        .to_path_buf()
}

/// Bumped when the derivation changes in a way this file's own bytes would not show.
const GENERATOR_VERSION: &str = "eidola-server-engine dev model v1";

/// Rows of the DeepSeek-V4.1 dev model's widened head: the released vocabulary.
pub const DEEPSEEK_VOCAB: usize = 129_280;

/// Classes of the Engram compressed vocabulary the pinned tokenizer derives.
pub const DEEPSEEK_COMPRESSED_VOCAB: usize = 99_092;

/// The released checkpoint's image token, which the text model never embeds.
pub const DEEPSEEK_IMAGE_TOKEN: u32 = 129_264;

const DEEPSEEK_WIDENED: [&str; 4] = [
    "embed.weight",
    "head.weight",
    "mtp.2.markov_head.embed.weight",
    "mtp.2.markov_head.head.weight",
];

/// Rows of the Qwen3.8 dev model's widened embedding and head: the released head's.
pub const QWEN_VOCAB: usize = 248_320;

/// The released Qwen3.8 tokenizer's ids: `<|endoftext|>` (BOS and EOS in `config.json`),
/// the vision start and end markers, and the image and video placeholders.
pub const QWEN_ENDOFTEXT: u32 = 248_044;
pub const QWEN_VISION_START: u32 = 248_053;
pub const QWEN_VISION_END: u32 = 248_054;
pub const QWEN_IMAGE_TOKEN: u32 = 248_056;
pub const QWEN_VIDEO_TOKEN: u32 = 248_057;

/// Rows of the Muse dev model's widened embedding and head: the released head's.
pub const MUSE_VOCAB: usize = 202_048;

/// The released Muse tokenizer's ids: `<|begin_of_text|>`, `<|end_of_text|>`, the padding
/// and mask tokens, and the image and video placeholders.
const MUSE_BEGIN: u32 = 200_000;
const MUSE_END: u32 = 200_001;
const MUSE_PAD: u32 = 200_018;
const MUSE_VIDEO: u32 = 200_091;
const MUSE_IMAGE: u32 = 200_092;

/// The Muse dev model's drafter, within its directory.
pub const MUSE_DRAFTER_DIR: &str = "drafter";

const QWEN_WIDENED: [&str; 2] = ["model.language_model.embed_tokens.weight", "lm_head.weight"];
/// With their scales, which only NVFP4 matrices have.
const MUSE_WIDENED: [&str; 4] = [
    QWEN_WIDENED[0],
    QWEN_WIDENED[1],
    "model.language_model.embed_tokens.weight_scale",
    "lm_head.weight_scale",
];

/// Every input file of the Qwen3.8 derivation.
fn qwen_input_files() -> Vec<PathBuf> {
    let tiny = crates_dir().join("eidola-engine-model/tests/fixtures/qwen_tiny");
    let chat = crates_dir().join("eidola-engine-chat/tests/fixtures/qwen");
    vec![
        tiny.join("config.json"),
        tiny.join("model.safetensors"),
        chat.join("tokenizer.json.gz"),
        chat.join("chat_template.jinja"),
        chat.join("generation_config.json"),
    ]
}

/// Every input file of the Qwen4 derivation.
fn qwen4_input_files() -> Vec<PathBuf> {
    let tiny = crates_dir().join("eidola-engine-model/tests/fixtures/qwen4_tiny");
    let chat = crates_dir().join("eidola-engine-chat/tests/fixtures/qwen4");
    vec![
        tiny.join("config.json"),
        tiny.join("model.safetensors"),
        chat.join("tiktoken.model.gz"),
        chat.join("tokenizer_config.json"),
        chat.join("generation_config.json"),
    ]
}

/// Every input file of the Muse derivation.
fn muse_input_files(tiny: &Path) -> Vec<PathBuf> {
    let chat = crates_dir().join("eidola-engine-chat/tests/fixtures/muse");
    vec![
        tiny.join("config.json"),
        tiny.join("model.safetensors"),
        tiny.join("drafter/config.json"),
        tiny.join("drafter/model.safetensors"),
        chat.join("tokenizer.json.gz"),
        chat.join("generation_config.json"),
    ]
}

/// Every input file of the Qwen3.5 derivation.
fn qwen35_input_files() -> Vec<PathBuf> {
    let tiny = crates_dir().join("eidola-engine-model/tests/fixtures/qwen_tiny_bf16_tied");
    let chat = crates_dir().join("eidola-engine-chat/tests/fixtures/qwen35");
    vec![
        tiny.join("config.json"),
        tiny.join("model.safetensors"),
        chat.join("tokenizer.json.gz"),
        chat.join("chat_template.jinja"),
    ]
}

/// Recorded inside a built directory: the fingerprint of the inputs it was built from.
/// (Not a file the node reads, so it is outside the weights hash.)
pub const FINGERPRINT_FILE: &str = ".fixture-fingerprint";

/// Every input file of the DeepSeek-V4.1 derivation.
fn deepseek_input_files() -> Vec<PathBuf> {
    let tiny = crates_dir().join("eidola-engine-model/tests/fixtures/deepseek_tiny");
    let chat = crates_dir().join("eidola-engine-chat/tests/fixtures/deepseek");
    vec![
        tiny.join("config.json"),
        tiny.join("model.safetensors"),
        chat.join("tokenizer.json.gz"),
    ]
}

/// Every input file of the derivation.
fn input_files() -> Vec<PathBuf> {
    let tiny = crates_dir().join("eidola-engine-model/tests/fixtures/mimo_tiny");
    let chat = crates_dir().join("eidola-engine-chat/tests/fixtures/mimo");
    vec![
        tiny.join("config.json"),
        tiny.join("model.safetensors"),
        chat.join("tokenizer.json.gz"),
        chat.join("chat_template.jinja"),
        chat.join("generation_config.json"),
    ]
}

/// SHA-256 over the generator version, this file's source (the derivation itself), and
/// every input file's name and bytes, each length-prefixed.
pub fn inputs_fingerprint() -> std::io::Result<String> {
    fingerprint_of(GENERATOR_VERSION, &input_files())
}

fn fingerprint_of(version: &str, inputs: &[PathBuf]) -> std::io::Result<String> {
    use sha2::{Digest, Sha256};
    let mut h = Sha256::new();
    let mut field = |bytes: &[u8]| {
        h.update((bytes.len() as u64).to_le_bytes());
        h.update(bytes);
    };
    field(version.as_bytes());
    field(include_bytes!("fixture.rs"));
    for path in inputs {
        field(path.file_name().unwrap().as_encoded_bytes());
        field(&std::fs::read(path)?);
    }
    Ok(hex::encode(h.finalize()))
}

/// Makes sure `out` holds the derived model built from the current inputs. A directory
/// whose recorded fingerprint differs (or is missing) is rebuilt: the new model is written
/// into a sibling directory, fingerprint last, and swapped into place by renames, so `out`
/// never holds a partial or mismatched model. Rebuilds are serialized across processes by
/// an exclusive lock on a sibling file, and the fingerprint is rechecked under it, so a
/// builder never moves aside a current model another process has just published.
pub fn ensure_dev_model(out: &Path) -> std::io::Result<()> {
    ensure_built(out, &inputs_fingerprint()?, write_dev_model)
}

/// [`ensure_dev_model`] for the DeepSeek-V4.1 dev model.
pub fn ensure_deepseek_dev_model(out: &Path) -> std::io::Result<()> {
    let fingerprint = fingerprint_of(
        "eidola-server-engine deepseek dev model v1",
        &deepseek_input_files(),
    )?;
    ensure_built(out, &fingerprint, write_deepseek_dev_model)
}

/// [`ensure_dev_model`] for the Qwen3.8 dev model.
pub fn ensure_qwen_dev_model(out: &Path) -> std::io::Result<()> {
    let fingerprint = fingerprint_of(
        "eidola-server-engine qwen dev model v1",
        &qwen_input_files(),
    )?;
    ensure_built(out, &fingerprint, write_qwen_dev_model)
}

/// [`ensure_dev_model`] for the Qwen4 dev model.
pub fn ensure_qwen4_dev_model(out: &Path) -> std::io::Result<()> {
    let fingerprint = fingerprint_of(
        "eidola-server-engine qwen4 dev model v1",
        &qwen4_input_files(),
    )?;
    ensure_built(out, &fingerprint, write_qwen4_dev_model)
}

/// [`ensure_dev_model`] for the Muse Glimmer 1.5 dev model.
pub fn ensure_muse_dev_model(out: &Path) -> std::io::Result<()> {
    ensure_muse_dev_model_of("muse_tiny_bf16", out)
}

/// The same from the model crate's NVFP4 fixture with heads 128 wide, which the CUDA
/// kernels run.
pub fn ensure_muse_d128_dev_model(out: &Path) -> std::io::Result<()> {
    ensure_muse_dev_model_of("muse_tiny_d128", out)
}

fn ensure_muse_dev_model_of(fixture: &str, out: &Path) -> std::io::Result<()> {
    let tiny = crates_dir()
        .join("eidola-engine-model/tests/fixtures")
        .join(fixture);
    let fingerprint = fingerprint_of(
        "eidola-server-engine muse dev model v1",
        &muse_input_files(&tiny),
    )?;
    ensure_built(out, &fingerprint, |out| write_muse_dev_model(&tiny, out))
}

/// [`ensure_dev_model`] for the Qwen3.5 dev model.
pub fn ensure_qwen35_dev_model(out: &Path) -> std::io::Result<()> {
    let fingerprint = fingerprint_of(
        "eidola-server-engine qwen3.5 dev model v1",
        &qwen35_input_files(),
    )?;
    ensure_built(out, &fingerprint, write_qwen35_dev_model)
}

fn ensure_built(
    out: &Path,
    fingerprint: &str,
    write: impl FnOnce(&Path) -> std::io::Result<()>,
) -> std::io::Result<()> {
    let current = |dir: &Path| {
        std::fs::read_to_string(dir.join(FINGERPRINT_FILE)).is_ok_and(|f| f == fingerprint)
    };
    if current(out) {
        return Ok(());
    }
    if let Some(parent) = out.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let lock = std::fs::File::create(out.with_extension("lock"))?;
    lock.lock()?;
    if current(out) {
        return Ok(());
    }
    let pid = std::process::id();
    let partial = out.with_extension(format!("partial-{pid}"));
    if partial.exists() {
        std::fs::remove_dir_all(&partial)?;
    }
    write(&partial)?;
    std::fs::write(partial.join(FINGERPRINT_FILE), fingerprint)?;
    if out.exists() {
        let stale = out.with_extension(format!("stale-{pid}"));
        if std::fs::rename(out, &stale).is_ok() {
            std::fs::remove_dir_all(&stale)?;
        }
    }
    std::fs::rename(&partial, out)
}

/// Writes the derived model into `out`.
pub fn write_dev_model(out: &Path) -> std::io::Result<()> {
    let tiny = crates_dir().join("eidola-engine-model/tests/fixtures/mimo_tiny");
    let chat = crates_dir().join("eidola-engine-chat/tests/fixtures/mimo");
    std::fs::create_dir_all(out)?;

    // config.json: the fixture's, with the widened head.
    let mut config: serde_json::Value =
        serde_json::from_slice(&std::fs::read(tiny.join("config.json"))?)?;
    config["vocab_size"] = WIDE_VOCAB.into();
    std::fs::write(out.join("config.json"), canonical_json(&config, true))?;

    // model.safetensors: every tensor copied, the two vocabulary matrices widened.
    let file = widened_safetensors(&tiny.join("model.safetensors"), &WIDENED, WIDE_VOCAB, &[])?;
    std::fs::write(out.join("model.safetensors"), file)?;

    // The pinned chat artifacts.
    let mut tokenizer = Vec::new();
    flate2::read::GzDecoder::new(std::fs::File::open(chat.join("tokenizer.json.gz"))?)
        .read_to_end(&mut tokenizer)?;
    std::fs::write(out.join("tokenizer.json"), tokenizer)?;
    for name in ["chat_template.jinja", "generation_config.json"] {
        std::fs::copy(chat.join(name), out.join(name))?;
    }
    Ok(())
}

/// Writes the DeepSeek-V4.1 dev model into `out` (module docs).
pub fn write_deepseek_dev_model(out: &Path) -> std::io::Result<()> {
    let tiny = crates_dir().join("eidola-engine-model/tests/fixtures/deepseek_tiny");
    let chat = crates_dir().join("eidola-engine-chat/tests/fixtures/deepseek");
    std::fs::create_dir_all(out)?;

    let mut config: serde_json::Value =
        serde_json::from_slice(&std::fs::read(tiny.join("config.json"))?)?;
    config["text_config"]["vocab_size"] = DEEPSEEK_VOCAB.into();
    config["image_token_id"] = DEEPSEEK_IMAGE_TOKEN.into();
    config["text_config"]["engram_compressed_vocab_size"] = DEEPSEEK_COMPRESSED_VOCAB.into();
    std::fs::write(out.join("config.json"), canonical_json(&config, true))?;

    let file = widened_safetensors(
        &tiny.join("model.safetensors"),
        &DEEPSEEK_WIDENED,
        DEEPSEEK_VOCAB,
        &[],
    )?;
    std::fs::write(out.join("model.safetensors"), file)?;

    let mut tokenizer = Vec::new();
    flate2::read::GzDecoder::new(std::fs::File::open(chat.join("tokenizer.json.gz"))?)
        .read_to_end(&mut tokenizer)?;
    std::fs::write(out.join("tokenizer.json"), tokenizer)?;
    Ok(())
}

/// Writes the Qwen3.8 dev model into `out` (module docs).
pub fn write_qwen_dev_model(out: &Path) -> std::io::Result<()> {
    let tiny = crates_dir().join("eidola-engine-model/tests/fixtures/qwen_tiny");
    let chat = crates_dir().join("eidola-engine-chat/tests/fixtures/qwen");
    std::fs::create_dir_all(out)?;

    let mut config: serde_json::Value =
        serde_json::from_slice(&std::fs::read(tiny.join("config.json"))?)?;
    config["text_config"]["vocab_size"] = QWEN_VOCAB.into();
    config["text_config"]["bos_token_id"] = QWEN_ENDOFTEXT.into();
    config["text_config"]["eos_token_id"] = QWEN_ENDOFTEXT.into();
    config["image_token_id"] = QWEN_IMAGE_TOKEN.into();
    config["video_token_id"] = QWEN_VIDEO_TOKEN.into();
    config["vision_start_token_id"] = QWEN_VISION_START.into();
    config["vision_end_token_id"] = QWEN_VISION_END.into();
    std::fs::write(out.join("config.json"), canonical_json(&config, true))?;

    let vision = [
        QWEN_VISION_START,
        QWEN_VISION_END,
        QWEN_IMAGE_TOKEN,
        QWEN_VIDEO_TOKEN,
    ]
    .map(|t| t as usize);
    let file = widened_safetensors(
        &tiny.join("model.safetensors"),
        &QWEN_WIDENED,
        QWEN_VOCAB,
        &[("lm_head.weight", &vision)],
    )?;
    std::fs::write(out.join("model.safetensors"), file)?;

    let mut tokenizer = Vec::new();
    flate2::read::GzDecoder::new(std::fs::File::open(chat.join("tokenizer.json.gz"))?)
        .read_to_end(&mut tokenizer)?;
    std::fs::write(out.join("tokenizer.json"), tokenizer)?;
    for name in ["chat_template.jinja", "generation_config.json"] {
        std::fs::copy(chat.join(name), out.join(name))?;
    }
    Ok(())
}

/// Writes the Qwen4 dev model into `out`: the model crate's tiny Qwen4 with its embedding
/// and head widened to the released vocabulary ([`QWEN_VOCAB`], the vision placeholders'
/// head rows zero), the released token ids in its configuration, and the released
/// tokenizer (`tiktoken.model`, `tokenizer_config.json`) and generation config.
pub fn write_qwen4_dev_model(out: &Path) -> std::io::Result<()> {
    let tiny = crates_dir().join("eidola-engine-model/tests/fixtures/qwen4_tiny");
    let chat = crates_dir().join("eidola-engine-chat/tests/fixtures/qwen4");
    std::fs::create_dir_all(out)?;

    let mut config: serde_json::Value =
        serde_json::from_slice(&std::fs::read(tiny.join("config.json"))?)?;
    config["text_config"]["vocab_size"] = QWEN_VOCAB.into();
    config["text_config"]["bos_token_id"] = QWEN_ENDOFTEXT.into();
    config["text_config"]["eos_token_id"] = QWEN_ENDOFTEXT.into();
    config["image_token_id"] = QWEN_IMAGE_TOKEN.into();
    config["video_token_id"] = QWEN_VIDEO_TOKEN.into();
    config["vision_start_token_id"] = QWEN_VISION_START.into();
    config["vision_end_token_id"] = QWEN_VISION_END.into();
    std::fs::write(out.join("config.json"), canonical_json(&config, true))?;

    let vision = [
        QWEN_VISION_START,
        QWEN_VISION_END,
        QWEN_IMAGE_TOKEN,
        QWEN_VIDEO_TOKEN,
    ]
    .map(|t| t as usize);
    let mut file = widened_safetensors(
        &tiny.join("model.safetensors"),
        &QWEN_WIDENED,
        QWEN_VOCAB,
        &[("lm_head.weight", &vision)],
    )?;
    // The n-gram hash's multipliers are bounded by the vocabulary: the stored ones are
    // the widened vocabulary's (one injection, at index 0; the configuration's seed).
    let seed = config["text_config"]["seed"].as_u64().unwrap_or(1234);
    let ngram = config["text_config"]["ngram_size"].as_u64().unwrap() as usize;
    let multipliers: Vec<u8> = qwen4_layer_multipliers(QWEN_VOCAB as u64, ngram, 0, seed)
        .iter()
        .flat_map(|m| (*m as i64).to_le_bytes())
        .collect();
    overwrite_tensor(
        &mut file,
        "model.language_model.layers.1.ple.ple_embedding.layer_multipliers",
        &multipliers,
    );
    std::fs::write(out.join("model.safetensors"), file)?;

    let mut tiktoken = Vec::new();
    flate2::read::GzDecoder::new(std::fs::File::open(chat.join("tiktoken.model.gz"))?)
        .read_to_end(&mut tiktoken)?;
    std::fs::write(out.join("tiktoken.model"), tiktoken)?;
    for name in ["tokenizer_config.json", "generation_config.json"] {
        std::fs::copy(chat.join(name), out.join(name))?;
    }
    Ok(())
}

/// Writes the Muse Glimmer 1.5 dev model of the fixture at `tiny` into `out` (module docs).
fn write_muse_dev_model(tiny: &Path, out: &Path) -> std::io::Result<()> {
    let chat = crates_dir().join("eidola-engine-chat/tests/fixtures/muse");
    let (tiny_drafter, drafter) = (tiny.join("drafter"), out.join(MUSE_DRAFTER_DIR));
    std::fs::create_dir_all(&drafter)?;

    let mut config: serde_json::Value =
        serde_json::from_slice(&std::fs::read(tiny.join("config.json"))?)?;
    config["text_config"]["vocab_size"] = MUSE_VOCAB.into();
    config["text_config"]["bos_token_id"] = MUSE_BEGIN.into();
    config["text_config"]["eos_token_id"] = MUSE_END.into();
    config["text_config"]["pad_token_id"] = MUSE_PAD.into();
    config["image_token_id"] = MUSE_IMAGE.into();
    config["video_token_id"] = MUSE_VIDEO.into();
    std::fs::write(out.join("config.json"), canonical_json(&config, true))?;
    let file = widened_safetensors(
        &tiny.join("model.safetensors"),
        &MUSE_WIDENED,
        MUSE_VOCAB,
        &[],
    )?;
    std::fs::write(out.join("model.safetensors"), file)?;

    let mut config: serde_json::Value =
        serde_json::from_slice(&std::fs::read(tiny_drafter.join("config.json"))?)?;
    config["vocab_size"] = MUSE_VOCAB.into();
    std::fs::write(drafter.join("config.json"), canonical_json(&config, true))?;
    let file = widened_safetensors(
        &tiny_drafter.join("model.safetensors"),
        &[
            "candidate_selector.predecessor_codebook",
            "candidate_selector.successor_codebook",
        ],
        MUSE_VOCAB,
        &[],
    )?;
    std::fs::write(drafter.join("model.safetensors"), file)?;

    let mut tokenizer = Vec::new();
    flate2::read::GzDecoder::new(std::fs::File::open(chat.join("tokenizer.json.gz"))?)
        .read_to_end(&mut tokenizer)?;
    std::fs::write(out.join("tokenizer.json"), tokenizer)?;
    std::fs::copy(
        chat.join("generation_config.json"),
        out.join("generation_config.json"),
    )?;
    Ok(())
}

/// Writes the Qwen3.5 dev model into `out` (module docs).
pub fn write_qwen35_dev_model(out: &Path) -> std::io::Result<()> {
    let tiny = crates_dir().join("eidola-engine-model/tests/fixtures/qwen_tiny_bf16_tied");
    let chat = crates_dir().join("eidola-engine-chat/tests/fixtures/qwen35");
    std::fs::create_dir_all(out)?;

    let mut config: serde_json::Value =
        serde_json::from_slice(&std::fs::read(tiny.join("config.json"))?)?;
    config["text_config"]["vocab_size"] = QWEN_VOCAB.into();
    config["text_config"]["eos_token_id"] = QWEN_ENDOFTEXT.into();
    config["image_token_id"] = QWEN_IMAGE_TOKEN.into();
    config["video_token_id"] = QWEN_VIDEO_TOKEN.into();
    config["vision_start_token_id"] = QWEN_VISION_START.into();
    config["vision_end_token_id"] = QWEN_VISION_END.into();
    std::fs::write(out.join("config.json"), canonical_json(&config, true))?;

    let vision = [
        QWEN_VISION_START,
        QWEN_VISION_END,
        QWEN_IMAGE_TOKEN,
        QWEN_VIDEO_TOKEN,
    ]
    .map(|t| t as usize);
    let embed = "model.language_model.embed_tokens.weight";
    let file = widened_safetensors(
        &tiny.join("model.safetensors"),
        &[embed],
        QWEN_VOCAB,
        &[(embed, &vision)],
    )?;
    std::fs::write(out.join("model.safetensors"), file)?;

    let mut tokenizer = Vec::new();
    flate2::read::GzDecoder::new(std::fs::File::open(chat.join("tokenizer.json.gz"))?)
        .read_to_end(&mut tokenizer)?;
    std::fs::write(out.join("tokenizer.json"), tokenizer)?;
    std::fs::copy(
        chat.join("chat_template.jinja"),
        out.join("chat_template.jinja"),
    )?;
    Ok(())
}

/// The safetensors file at `path` with the matrices named in `widened` grown to
/// `rows` rows (the original rows first, then deterministic random rows at the scale of
/// the original), and those of packed numbers (NVFP4's values and scales) by their own rows
/// again, the rows `zeroed` names of a BF16 matrix set to zero, every other tensor copied.
fn widened_safetensors(
    path: &Path,
    widened: &[&str],
    rows_to: usize,
    zeroed: &[(&str, &[usize])],
) -> std::io::Result<Vec<u8>> {
    let bytes = std::fs::read(path)?;
    let header_len = u64::from_le_bytes(bytes[..8].try_into().unwrap()) as usize;
    let header: serde_json::Map<String, serde_json::Value> =
        serde_json::from_slice(&bytes[8..8 + header_len])?;
    let data = &bytes[8 + header_len..];
    let mut names: Vec<&String> = header.keys().filter(|k| *k != "__metadata__").collect();
    names.sort();
    let mut new_header = serde_json::Map::new();
    if let Some(m) = header.get("__metadata__") {
        new_header.insert("__metadata__".into(), m.clone());
    }
    let mut new_data: Vec<u8> = Vec::new();
    for name in names {
        let entry = &header[name.as_str()];
        let offsets = entry["data_offsets"].as_array().unwrap();
        let (start, end) = (
            offsets[0].as_u64().unwrap() as usize,
            offsets[1].as_u64().unwrap() as usize,
        );
        let mut tensor = data[start..end].to_vec();
        let mut shape: Vec<u64> = entry["shape"]
            .as_array()
            .unwrap()
            .iter()
            .map(|d| d.as_u64().unwrap())
            .collect();
        if widened.contains(&name.as_str()) && entry["dtype"] != "BF16" {
            let row = tensor.len() / shape[0] as usize;
            tensor = tensor.iter().copied().cycle().take(rows_to * row).collect();
            shape[0] = rows_to as u64;
        } else if widened.contains(&name.as_str()) {
            let (rows, cols) = (shape[0] as usize, shape[1] as usize);
            let scale = tensor
                .as_chunks::<2>()
                .0
                .iter()
                .map(|b| bf16(u16::from_le_bytes(*b)).abs())
                .fold(0.0f32, f32::max);
            let mut rng = SplitMix(0xE1D0_1A00 ^ name.len() as u64);
            for _ in rows * cols..rows_to * cols {
                let u = (rng.next() >> 40) as f32 / (1u64 << 24) as f32; // [0, 1)
                let x = (2.0 * u - 1.0) * scale;
                tensor.extend_from_slice(&((x.to_bits() >> 16) as u16).to_le_bytes());
            }
            shape[0] = rows_to as u64;
            for (_, rows) in zeroed.iter().filter(|(n, _)| n == name) {
                for &r in *rows {
                    tensor[r * cols * 2..(r + 1) * cols * 2].fill(0);
                }
            }
        }
        let begin = new_data.len();
        new_data.extend_from_slice(&tensor);
        new_header.insert(
            name.clone(),
            serde_json::json!({
                "dtype": entry["dtype"],
                "shape": shape,
                "data_offsets": [begin, new_data.len()],
            }),
        );
    }
    let mut header_bytes = canonical_json(&serde_json::Value::Object(new_header), false);
    while !header_bytes.len().is_multiple_of(8) {
        header_bytes.push(b' ');
    }
    let mut file = Vec::with_capacity(8 + header_bytes.len() + new_data.len());
    file.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
    file.extend_from_slice(&header_bytes);
    file.extend_from_slice(&new_data);
    Ok(file)
}

/// Qwen4's n-gram hash multipliers for injection `index`: odd numbers below 2^63 over the
/// vocabulary, from SplitMix64 of the seed (the released checkpoint's `layer_multipliers`).
fn qwen4_layer_multipliers(vocab: u64, ngram_size: usize, index: u64, seed: u64) -> Vec<u64> {
    const GAMMA: u64 = 0x9E37_79B9_7F4A_7C15;
    let mix = |v: u64| {
        let v = v.wrapping_add(GAMMA);
        let v = (v ^ (v >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        let v = (v ^ (v >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        v ^ (v >> 31)
    };
    let half = (((1u64 << 63) - 1) / vocab / 2).max(1);
    let base = seed.wrapping_add(10_007u64.wrapping_mul(index));
    (0..ngram_size as u64)
        .map(|i| 2 * (mix(base.wrapping_add(GAMMA.wrapping_mul(i + 1))) % half) + 1)
        .collect()
}

/// Overwrites the data of tensor `name` in the safetensors `file` with `bytes`, its size.
fn overwrite_tensor(file: &mut [u8], name: &str, bytes: &[u8]) {
    let header_len = u64::from_le_bytes(file[..8].try_into().unwrap()) as usize;
    let header: serde_json::Value = serde_json::from_slice(&file[8..8 + header_len]).unwrap();
    let offsets = header[name]["data_offsets"].as_array().unwrap();
    let start = 8 + header_len + offsets[0].as_u64().unwrap() as usize;
    let end = 8 + header_len + offsets[1].as_u64().unwrap() as usize;
    assert_eq!(end - start, bytes.len(), "{name}");
    file[start..end].copy_from_slice(bytes);
}

/// `value` serialized with every object's keys sorted, at every depth.
///
/// `serde_json::Map` keeps insertion order when anything else in the build enables
/// serde_json's `preserve_order` feature, and sorts otherwise; a `Value` serialized as is
/// would make the dev model's bytes, and its weights hash, depend on what else was built.
pub fn canonical_json(value: &serde_json::Value, pretty: bool) -> Vec<u8> {
    if pretty {
        serde_json::to_vec_pretty(&SortedKeys(value))
    } else {
        serde_json::to_vec(&SortedKeys(value))
    }
    .expect("a JSON value serializes")
}

struct SortedKeys<'a>(&'a serde_json::Value);

impl serde::Serialize for SortedKeys<'_> {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        use serde::ser::{SerializeMap, SerializeSeq};
        use serde_json::Value;
        match self.0 {
            Value::Object(map) => {
                let mut keys: Vec<&String> = map.keys().collect();
                keys.sort();
                let mut out = serializer.serialize_map(Some(keys.len()))?;
                for key in keys {
                    out.serialize_entry(key, &SortedKeys(&map[key]))?;
                }
                out.end()
            }
            Value::Array(items) => {
                let mut out = serializer.serialize_seq(Some(items.len()))?;
                for item in items {
                    out.serialize_element(&SortedKeys(item))?;
                }
                out.end()
            }
            other => other.serialize(serializer),
        }
    }
}

/// The weights hash of `dir`, computed independently of the crate: `sha256sum`-style
/// lines for every hashed file, sorted by name, hashed. `tokenizer_config.json` is hashed
/// beside a `tiktoken.model` only.
pub fn weights_hash_of(dir: &Path) -> String {
    use sha2::{Digest, Sha256};
    let mut files = BTreeMap::new();
    let tiktoken = dir.join("tiktoken.model").exists();
    for entry in std::fs::read_dir(dir).unwrap() {
        let name = entry.unwrap().file_name().into_string().unwrap();
        let hashed = name.ends_with(".safetensors")
            || [
                "config.json",
                "model.safetensors.index.json",
                "tokenizer.json",
                "chat_template.jinja",
                "generation_config.json",
                "tiktoken.model",
            ]
            .contains(&name.as_str())
            || (tiktoken && name == "tokenizer_config.json");
        if hashed {
            let digest = Sha256::digest(std::fs::read(dir.join(&name)).unwrap());
            files.insert(name, hex::encode(digest));
        }
    }
    let manifest: String = files
        .iter()
        .map(|(name, digest)| format!("{digest}  {name}\n"))
        .collect();
    hex::encode(Sha256::digest(manifest.as_bytes()))
}

fn bf16(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

struct SplitMix(u64);

impl SplitMix {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }
}
