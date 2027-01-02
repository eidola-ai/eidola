//! The served model: its files, their identity (the **weights hash**), and the loaded
//! reference model, tokenizer, template and generation defaults.
//!
//! # The weights hash
//!
//! A node's weights hash identifies every covered file the weights directory holds, and
//! so every file it reads from it:
//!
//! * every `*.safetensors` file in the directory (the shards);
//! * `config.json`, and `model.safetensors.index.json` when present (the model crate's
//!   semantic files, which decide how the shards are read);
//! * `tokenizer.json`, `chat_template.jinja`, `generation_config.json` and
//!   `tiktoken.model` when present, and `tokenizer_config.json` beside a `tiktoken.model`
//!   (the chat artifacts, which decide the prompt, the EOS ids and the default sampling).
//!
//! The names are `eidola_common::weights_manifest`'s, the same for every architecture;
//! which of them must be present is the served architecture's
//! (`weights_manifest::required_files`): MiMo-V2.6 and Qwen3.8 read all three chat
//! artifacts; Qwen3.5 reads its template and tokenizer and its EOS id from `config.json`
//! (its checkpoints ship no generation config);
//! DeepSeek-V4.1 encodes its prompt with a compiled-in encoder and reads its EOS id from
//! `config.json`, so it needs only the tokenizer; and Qwen4 encodes its prompt with a
//! compiled-in encoder over its tiktoken vocabulary (`tiktoken.model` and its special
//! tokens in `tokenizer_config.json`) and reads its EOS ids and sampling defaults from
//! `generation_config.json`, as Muse Glimmer 1.5 does beside its `tokenizer.json`. Qwen3.5 and DeepSeek-V4.1 read `generation_config.json` when
//! there is one. A covered file the node does not read is hashed all the same.
//!
//! The **manifest** is one line per file, `<sha256 hex, lowercase>  <file name>\n` (two
//! spaces, as `sha256sum` prints), sorted by file name in byte order. The weights hash is
//! the SHA-256 of the manifest's bytes, in lowercase hex. Offline, in the directory:
//!
//! ```sh
//! LC_ALL=C ls *.safetensors config.json model.safetensors.index.json \
//!     tokenizer.json chat_template.jinja generation_config.json tiktoken.model 2>/dev/null \
//!   | LC_ALL=C sort | xargs sha256sum | sha256sum
//! ```
//!
//! with `tokenizer_config.json` added to the list in a directory that holds a
//! `tiktoken.model`.
//!
//! Every name in the manifest is a **safe name**: ASCII letters, digits, `.`, `_` and `-`,
//! not starting with `.` or `-` (`model-00001-of-00002.safetensors`). A shard named
//! otherwise is refused, so the procedure above reproduces the manifest byte for byte:
//! `sha256sum` escapes names holding a backslash or newline, `xargs` splits on whitespace
//! and quotes, a leading `-` reads as an option, and the shell's `*` skips a leading `.`.
//! Any name in the directory that is not UTF-8 is refused too.
//!
//! Every byte the node uses is the byte it hashed: the shards are memory-mapped once and
//! both hashed and loaded from that mapping, and the semantic and chat files are read once
//! and parsed from the bytes that were hashed. The hash is checked **before** any weight
//! is dequantised or copied to a device.
//!
//! The architecture is `config.json`'s `model_type`, read after the hash is checked:
//! `deepseek_v41` is DeepSeek-V4.1-Flash; `qwen3_5` is a Qwen model, told apart by the
//! configuration the model crate parses (`qwen_architecture`): FP8 weights are
//! Qwen3.8-27B and BF16 ones Qwen3.5-2B or -0.8B when every dimension is that model's,
//! a synthetic dev model only on a `dev-writable` node and narrower than every released
//! one, and refused otherwise; `qwen4_moe` is Qwen4-35B-A3B when every dimension is its
//! (`qwen4_architecture`), or a synthetic dev model only on a `dev-writable` node and
//! narrower than it; `muse_glimmer` is Muse Glimmer 1.5 30B by the same rule
//! (`muse_architecture`); and anything else is read as MiMo-V2.6, whose configuration parser
//! refuses what it is not.
//!
//! What is loaded depends on the executor: the CPU executor runs the reference model,
//! built here (MiMo's dequantised to f32; DeepSeek's from the model crate's DeepSeek
//! loader); the CUDA executor copies the checkpoint to the device as stored, from the
//! same verified mapping ([`LoadedModel::store`]), so no reference model is built. Qwen3.8's
//! and Qwen4's reference models keep their large weights in that mapping and decode only
//! their small ones, and both of each one's executors are built from it.

use std::collections::BTreeMap;
use std::path::Path;
use std::sync::Arc;

use eidola_common::architecture::{
    Architecture, BlockDrafterDims, HybridDims, MUSE_GLIMMER_DIMS, QWEN4_35B_A3B_DIMS,
    QWEN35_2B_DIMS, QWEN35_08B_DIMS, QWEN38_DIMS, SharedWindowDims, SparseMoeDims,
};
use eidola_common::prompt_rules::PromptFormat;
use eidola_common::weights_manifest::{self, TIKTOKEN_CONFIG_FILE, TIKTOKEN_FILE};
use eidola_engine::sampling::SamplingParams;
use eidola_engine_chat::mimo::ChatTemplate;
use eidola_engine_chat::mimo::template::CHAT_TEMPLATE_FILE;
use eidola_engine_chat::qwen;
use eidola_engine_chat::qwen4::Qwen4Tokenizer;
use eidola_engine_chat::tokenizer::{CONFIG_FILE, GENERATION_CONFIG_FILE, TOKENIZER_FILE};
use eidola_engine_chat::{ChatFormat, Tokenizer};
use eidola_engine_model::deepseek::{DsConfig, DsLoadOptions, DsModel, DsWeights};
use eidola_engine_model::mimo::{LoadOptions, MimoConfig, MimoModel, ModelWeights};
use eidola_engine_model::muse::{DrafterConfig, MuseConfig, MuseDrafter, MuseModel};
use eidola_engine_model::qwen::config::LayerKind;
use eidola_engine_model::qwen::{QwenConfig, QwenModel, QwenWeights, WeightFormat};
use eidola_engine_model::qwen4::{Qwen4Config, Qwen4Model, Qwen4Weights};
use eidola_engine_model::safetensors::{SEMANTIC_FILES, WeightSet};
use sha2::{Digest, Sha256};

use crate::config::{DrafterWeights, ExecutorKind, WeightsStorage};

/// The chat artifacts the weights hash covers besides the model crate's files, in any
/// directory that holds them; and [`TIKTOKEN_CONFIG_FILE`] beside a [`TIKTOKEN_FILE`]
/// (`weights_manifest::is_covered_in`).
pub const CHAT_FILES: [&str; 4] = [
    TOKENIZER_FILE,
    CHAT_TEMPLATE_FILE,
    GENERATION_CONFIG_FILE,
    TIKTOKEN_FILE,
];

/// `config.json`'s `model_type` for DeepSeek-V4.1.
pub const DEEPSEEK_V4_1_MODEL_TYPE: &str = "deepseek_v41";

/// `config.json`'s `model_type` for Qwen3.8 and Qwen3.5 (Transformers' `qwen3_5`).
pub const QWEN3_5_MODEL_TYPE: &str = "qwen3_5";

/// `config.json`'s `model_type` for Qwen4.
pub const QWEN4_MODEL_TYPE: &str = "qwen4_moe";

/// `config.json`'s `model_type` for Muse Glimmer 1.5.
pub const MUSE_GLIMMER_MODEL_TYPE: &str = "muse_glimmer";

/// A tensor of DeepSeek-V4.1's Engram compressed-vocabulary map (one `int32` or `int64`
/// per token id). The node derives the map from the tokenizer, as the reference does
/// (`eidola_engine_chat::deepseek::compressed_vocab`); shards that carry this tensor
/// too must carry exactly the derived map, or the model is refused.
pub const ENGRAM_TOKEN_MAP_TENSOR: &str = "engram.token_map";

/// Why the model could not be loaded. Every message is authored here from file names and
/// fixed text; none carries request data (there is none at boot).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModelError(pub String);

impl std::fmt::Display for ModelError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "model refused: {}", self.0)
    }
}

impl std::error::Error for ModelError {}

/// The canonical manifest text for `file name → sha256 hex` (see the module docs), in
/// the spelling the gateway's build checks catalog rows with
/// (`eidola_common::weights_manifest`).
pub fn canonical_manifest(files: &BTreeMap<String, String>) -> Result<String, ModelError> {
    if !files.keys().all(|name| is_safe_name(name)) {
        return Err(ModelError(UNSAFE_NAME.into()));
    }
    Ok(eidola_common::weights_manifest::manifest_text(
        files
            .iter()
            .map(|(name, digest)| (name.as_str(), digest.as_str())),
    ))
}

/// Whether `name` is a safe manifest name (module docs): `[A-Za-z0-9_][A-Za-z0-9._-]*`.
pub fn is_safe_name(name: &str) -> bool {
    eidola_common::weights_manifest::is_safe_name(name)
}

const UNSAFE_NAME: &str = "a weights file name has characters other than ASCII letters, digits, \
     `.`, `_` and `-`, or starts with `.` or `-`";

/// SHA-256 (lowercase hex) of the canonical manifest.
pub fn weights_hash(files: &BTreeMap<String, String>) -> Result<String, ModelError> {
    Ok(hex::encode(Sha256::digest(
        canonical_manifest(files)?.as_bytes(),
    )))
}

/// Sampling defaults from `generation_config.json` (applied when a request leaves a
/// parameter out), as vLLM applies a model's generation config.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GenerationDefaults {
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: u32,
}

impl GenerationDefaults {
    /// The defaults without a `generation_config.json`: temperature and `top_p` 1.0, no
    /// `top_k`.
    pub const NONE: GenerationDefaults = GenerationDefaults {
        temperature: 1.0,
        top_p: 1.0,
        top_k: 0,
    };

    /// Qwen3.5's defaults when its checkpoint ships no `generation_config.json` (the
    /// released 2B and 0.8B do not): the model card's recommendation for text without
    /// thinking, temperature 1.0, `top_p` 1.0, `top_k` 20 and `min_p` 0. Its
    /// `presence_penalty` 2.0 and `repetition_penalty` 1.0 have no counterpart in the
    /// engine's sampler and are not applied. Nothing is written into the weights
    /// directory, whose files the weights hash covers: the defaults are the node's, for
    /// the architecture.
    pub const QWEN3_5_MODEL_CARD: GenerationDefaults = GenerationDefaults {
        temperature: 1.0,
        top_p: 1.0,
        top_k: 20,
    };

    fn parse(bytes: &[u8]) -> Result<Self, ModelError> {
        let bad = |m: &str| ModelError(format!("{GENERATION_CONFIG_FILE}: {m}"));
        let v: serde_json::Value =
            serde_json::from_slice(bytes).map_err(|_| bad("not valid JSON"))?;
        let float = |key: &str, default: f32| -> Result<f32, ModelError> {
            match v.get(key) {
                None | Some(serde_json::Value::Null) => Ok(default),
                Some(x) => x
                    .as_f64()
                    .map(|f| f as f32)
                    .ok_or_else(|| bad(&format!("{key} must be a number"))),
            }
        };
        let top_k = match v.get("top_k") {
            None | Some(serde_json::Value::Null) => 0,
            Some(x) => x
                .as_u64()
                .and_then(|n| u32::try_from(n).ok())
                .ok_or_else(|| bad("top_k must be a non-negative integer"))?,
        };
        let d = GenerationDefaults {
            temperature: float("temperature", 1.0)?,
            top_p: float("top_p", 1.0)?,
            top_k,
        };
        SamplingParams::new(d.temperature, d.top_k, d.top_p, 0.0, 0)
            .map_err(|e| bad(&e.to_string()))?;
        Ok(d)
    }
}

/// What the node serves, per architecture.
// One value per process: the variants' sizes do not matter.
#[allow(clippy::large_enum_variant)]
pub enum Served {
    /// MiMo-V2.6-Flash: its configuration and the f32 reference model (CPU executor
    /// only).
    Mimo {
        config: MimoConfig,
        reference: Option<Arc<MimoModel>>,
    },
    /// DeepSeek-V4.1-Flash, text only: its configuration, the Engram compressed-vocabulary
    /// map when the model has Engram layers (`engram_token_map`, for either executor), and
    /// the reference model (CPU executor only).
    DeepSeek {
        config: DsConfig,
        token_map: Option<Vec<u32>>,
        model: Option<Arc<DsModel>>,
    },
    /// Qwen3.8-27B or Qwen3.5-2B or -0.8B, text only: the reference model over the
    /// verified mapping (its large weights left there, as both executors read them).
    Qwen { model: Arc<QwenModel> },
    /// Qwen4-35B-A3B, text only: the reference model over the verified mapping (its large
    /// weights left there, as both executors read them).
    Qwen4 { model: Arc<Qwen4Model> },
    /// Muse Glimmer 1.5 30B, text only: the reference model over the verified mapping. Its
    /// drafter is [`LoadedModel::drafter`].
    Muse { model: Arc<MuseModel> },
}

/// The chat side of the model served: its tokenizer, and how its prompts are rendered.
// One value per process: the variants' sizes do not matter.
#[allow(clippy::large_enum_variant)]
pub enum Codec {
    /// The formats whose output is read as text, over a `tokenizer.json`.
    Text {
        tokenizer: Arc<Tokenizer>,
        prompt: TextPrompt,
    },
    /// Qwen4, over its tiktoken vocabulary: the prompt encoder and the output parser,
    /// which reads ids, are compiled into the chat crate (`eidola_engine_chat::qwen4`).
    Qwen4(Arc<Qwen4Tokenizer>),
    /// Muse Glimmer 1.5, over its `tokenizer.json`: the prompt encoder, which renders a
    /// request's items, and the output parser, which reads ids, are compiled into the chat
    /// crate (`eidola_engine_chat::muse`).
    Muse(Arc<Tokenizer>),
}

/// How a text format renders a prompt.
pub enum TextPrompt {
    /// MiMo-V2.6's chat template.
    Mimo(ChatTemplate),
    /// DeepSeek-V4.1's encoder, compiled into the chat crate.
    DeepSeek,
    /// Qwen3.8's or Qwen3.5's chat template, whose kind names the format.
    Qwen(qwen::ChatTemplate),
}

impl Codec {
    /// The prompt format requests are rendered in, which the shared prompt rules
    /// (`eidola_common::prompt_rules`) refuse a request by.
    pub fn format(&self) -> PromptFormat {
        match self {
            Codec::Text { prompt, .. } => match prompt {
                TextPrompt::Mimo(_) => PromptFormat::MimoV26,
                TextPrompt::DeepSeek => PromptFormat::DeepSeekV41,
                TextPrompt::Qwen(template) => match template.kind() {
                    qwen::TemplateKind::Qwen3_8 => PromptFormat::Qwen38,
                    qwen::TemplateKind::Qwen3_5 => PromptFormat::Qwen35,
                },
            },
            Codec::Qwen4(_) => PromptFormat::Qwen4,
            Codec::Muse(_) => PromptFormat::MuseGlimmer15,
        }
    }

    /// The token ids that end a sequence.
    pub fn eos_token_ids(&self) -> &[u32] {
        match self {
            Codec::Text { tokenizer, .. } | Codec::Muse(tokenizer) => tokenizer.eos_token_ids(),
            Codec::Qwen4(tokenizer) => tokenizer.eos_token_ids(),
        }
    }

    /// The ids the tokenizer defines.
    pub fn vocab_size(&self) -> usize {
        match self {
            Codec::Text { tokenizer, .. } | Codec::Muse(tokenizer) => tokenizer.vocab_size(),
            Codec::Qwen4(tokenizer) => tokenizer.vocab_size(),
        }
    }
}

/// A directory of weights whose storage and hash were checked, and nothing of it parsed.
struct Verified {
    hash: String,
    /// The shards, memory-mapped.
    store: WeightSet,
    /// Every covered file's SHA-256.
    manifest: BTreeMap<String, String>,
    /// The chat artifacts the directory holds.
    chat: BTreeMap<&'static str, Vec<u8>>,
}

impl Verified {
    /// Opens `dir`, checks its storage against `storage`, computes its weights hash and
    /// refuses unless it equals `expected` (lowercase hex).
    fn open(dir: &Path, expected: &str, storage: WeightsStorage) -> Result<Self, ModelError> {
        // Storage first, before any weights file is opened, mapped or parsed: the
        // directory, then (from its listing, which reads only names) every file the node
        // will read.
        //
        // The directory is resolved once (`PinnedDir`), and every check, listing and open
        // below goes through that resolution, never through `dir` again: a symlink on the
        // configured path retargeted after the check cannot redirect what is opened.
        let pinned = PinnedDir::open(dir)?;
        let dir = pinned.path();
        let verified = storage == WeightsStorage::VerifiedReadonly;
        if verified {
            crate::storage::require_immutable(dir, "the weights directory")?;
        }
        let inventory = Inventory::list(dir)?;
        if verified {
            for name in inventory.all() {
                require_regular_file(dir, name)?;
                crate::storage::require_immutable(&dir.join(name), name)?;
            }
        }
        let store = WeightSet::open_dir(dir)
            .map_err(|e| ModelError(format!("cannot open the weights: {e}")))?;
        let mut opened: Vec<&str> = store.file_names();
        opened.sort_unstable();
        if opened
            != inventory
                .shards
                .iter()
                .map(String::as_str)
                .collect::<Vec<_>>()
        {
            return Err(ModelError(
                "the weights directory changed while it was being opened".into(),
            ));
        }
        let mut manifest = store.sha256_manifest();
        if !manifest.contains_key(CONFIG_FILE) {
            return Err(ModelError("config.json is missing".into()));
        }
        // Every chat artifact the directory holds is hashed (and read once, from the
        // bytes hashed); which of them the architecture needs is checked after the hash.
        let mut chat: BTreeMap<&str, Vec<u8>> = BTreeMap::new();
        for name in CHAT_FILES.into_iter().chain([TIKTOKEN_CONFIG_FILE]) {
            if !inventory.others.iter().any(|n| n == name) {
                continue;
            }
            let path = dir.join(name);
            let bytes = std::fs::read(&path)
                .map_err(|e| ModelError(format!("cannot read {name}: {}", e.kind())))?;
            manifest.insert(name.to_string(), hex::encode(Sha256::digest(&bytes)));
            chat.insert(name, bytes);
        }
        let hash = weights_hash(&manifest)?;
        if hash != expected {
            return Err(ModelError(format!(
                "the weights hash is {hash}, but the configuration expects {expected}"
            )));
        }
        Ok(Verified {
            hash,
            store,
            manifest,
            chat,
        })
    }
}

/// The weights of a drafter that is a model of its own, verified against their expected
/// hash. They are hashed as a model's are (the module docs), apart from the model's, which
/// they are no part of.
#[derive(Clone)]
pub struct DrafterPack {
    weights_hash: String,
    store: Arc<WeightSet>,
}

impl DrafterPack {
    /// Opens the drafter's directory and verifies it, its storage too.
    pub fn open(weights: &DrafterWeights, storage: WeightsStorage) -> Result<Self, ModelError> {
        let Verified { hash, store, .. } =
            Verified::open(Path::new(&weights.dir), &weights.sha256, storage)
                .map_err(|e| ModelError(format!("the drafter: {}", e.0)))?;
        Ok(DrafterPack {
            weights_hash: hash,
            store: Arc::new(store),
        })
    }

    pub fn weights_hash(&self) -> &str {
        &self.weights_hash
    }

    /// The verified shards and `config.json`, memory-mapped.
    pub fn store(&self) -> &Arc<WeightSet> {
        &self.store
    }
}

/// The model this node serves, verified against its expected weights hash and loaded.
///
/// Only [`LoadedModel::load`] constructs one, and it checks the hash first, so holding a
/// `LoadedModel` means holding weights whose identity was verified.
pub struct LoadedModel {
    weights_hash: String,
    storage: WeightsStorage,
    architecture: Architecture,
    served: Served,
    /// The verified shards, memory-mapped.
    store: Arc<WeightSet>,
    drafter: Option<DrafterPack>,
    codec: Codec,
    defaults: GenerationDefaults,
}

impl std::fmt::Debug for LoadedModel {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("LoadedModel")
            .field("weights_hash", &self.weights_hash)
            .finish_non_exhaustive()
    }
}

impl LoadedModel {
    /// Opens `dir`, checks its storage against `storage`, computes its weights hash,
    /// refuses unless it equals `expected` (lowercase hex), and only then parses the
    /// configuration and chat artifacts and, for the CPU executor, loads the reference
    /// model (the CUDA executor loads the shards itself, from [`LoadedModel::store`]).
    pub fn load(
        dir: &Path,
        expected: &str,
        storage: WeightsStorage,
        executor: ExecutorKind,
    ) -> Result<Self, ModelError> {
        let Verified {
            hash,
            store,
            manifest,
            mut chat,
        } = Verified::open(dir, expected, storage)?;

        let config_bytes = store
            .semantic_file(CONFIG_FILE)
            .expect("hashed above")
            .to_vec();
        let architecture = architecture_of(&config_bytes, storage)?;
        for name in weights_manifest::required_files(architecture) {
            if !manifest.contains_key(*name) {
                return Err(ModelError(format!("{name} is missing")));
            }
        }
        let store = Arc::new(store);
        let (served, codec, defaults) = match architecture {
            Architecture::DeepSeekV41Flash => {
                let config = eidola_engine_model::deepseek::config_of(&store)
                    .map_err(|e| ModelError(format!("config.json: {e}")))?;
                let tokenizer = Tokenizer::for_format(
                    ChatFormat::DeepSeekV4_1,
                    &chat[TOKENIZER_FILE],
                    &config_bytes,
                )
                .map_err(|e| ModelError(e.to_string()))?;
                let defaults = match chat.get(GENERATION_CONFIG_FILE) {
                    Some(bytes) => GenerationDefaults::parse(bytes)?,
                    None => GenerationDefaults::NONE,
                };
                check_head(tokenizer.vocab_size(), config.vocab_size)?;
                let token_map = if config.engram.is_some() {
                    Some(engram_token_map(&store, &tokenizer)?)
                } else {
                    None
                };
                let model = match executor {
                    ExecutorKind::Cpu => Some(Arc::new(load_deepseek(
                        &store,
                        config.clone(),
                        token_map.clone(),
                    )?)),
                    #[cfg(feature = "cuda")]
                    ExecutorKind::Cuda => None,
                };
                (
                    Served::DeepSeek {
                        config,
                        token_map,
                        model,
                    },
                    Codec::Text {
                        tokenizer: Arc::new(tokenizer),
                        prompt: TextPrompt::DeepSeek,
                    },
                    defaults,
                )
            }
            Architecture::Qwen38Dense27B
            | Architecture::Qwen35Dense2B
            | Architecture::Qwen35Dense08B => {
                let config = eidola_engine_model::qwen::config_of(&store)
                    .map_err(|e| ModelError(format!("config.json: {e}")))?;
                // Qwen3.8 names its end-of-sequence ids and sampling defaults in its
                // generation config; Qwen3.5's checkpoints ship none, and name the id in
                // `config.json` (`ChatFormat::Qwen3_5`).
                let format = match architecture {
                    Architecture::Qwen38Dense27B => ChatFormat::Qwen3_8,
                    _ => ChatFormat::Qwen3_5,
                };
                let eos_config = match format.eos_config_file() {
                    CONFIG_FILE => &config_bytes,
                    file => &chat[file],
                };
                let tokenizer = Tokenizer::for_format(format, &chat[TOKENIZER_FILE], eos_config)
                    .map_err(|e| ModelError(e.to_string()))?;
                let template_source =
                    String::from_utf8(chat.remove(CHAT_TEMPLATE_FILE).expect("required"))
                        .map_err(|_| ModelError(format!("{CHAT_TEMPLATE_FILE} is not UTF-8")))?;
                let template = qwen::ChatTemplate::for_format(format, template_source)
                    .map_err(|e| ModelError(e.to_string()))?;
                // Qwen3.8 requires its generation config; a Qwen3.5 directory without
                // one gets the model card's defaults.
                let defaults = match chat.get(GENERATION_CONFIG_FILE) {
                    Some(bytes) => GenerationDefaults::parse(bytes)?,
                    None => GenerationDefaults::QWEN3_5_MODEL_CARD,
                };
                check_head(tokenizer.vocab_size(), config.vocab_size)?;
                let weights = QwenWeights::load(store.clone(), config)
                    .map_err(|e| ModelError(format!("cannot load the weights: {e}")))?;
                (
                    Served::Qwen {
                        model: Arc::new(QwenModel::new(weights)),
                    },
                    Codec::Text {
                        tokenizer: Arc::new(tokenizer),
                        prompt: TextPrompt::Qwen(template),
                    },
                    defaults,
                )
            }
            Architecture::Qwen4Moe35BA3B => {
                let config = eidola_engine_model::qwen4::config_of(&store)
                    .map_err(|e| ModelError(format!("config.json: {e}")))?;
                // The tokenizer refuses a vocabulary or special tokens other than the
                // pinned ones; the end-of-sequence ids are the generation config's.
                let tokenizer = Qwen4Tokenizer::from_bytes(
                    &chat[TIKTOKEN_FILE],
                    &chat[TIKTOKEN_CONFIG_FILE],
                    &chat[GENERATION_CONFIG_FILE],
                )
                .map_err(|e| ModelError(e.to_string()))?;
                let defaults = GenerationDefaults::parse(&chat[GENERATION_CONFIG_FILE])?;
                check_head(tokenizer.vocab_size(), config.vocab_size)?;
                let weights = Qwen4Weights::load(store.clone(), config)
                    .map_err(|e| ModelError(format!("cannot load the weights: {e}")))?;
                (
                    Served::Qwen4 {
                        model: Arc::new(Qwen4Model::new(weights)),
                    },
                    Codec::Qwen4(Arc::new(tokenizer)),
                    defaults,
                )
            }
            Architecture::MuseGlimmer15Dense30B => {
                let tokenizer = Tokenizer::for_format(
                    ChatFormat::MuseGlimmer1_5,
                    &chat[TOKENIZER_FILE],
                    &chat[GENERATION_CONFIG_FILE],
                )
                .map_err(|e| ModelError(e.to_string()))?;
                let defaults = GenerationDefaults::parse(&chat[GENERATION_CONFIG_FILE])?;
                let model = eidola_engine_model::muse::model_of(store.clone(), Ok)
                    .map_err(|e| ModelError(format!("cannot load the weights: {e}")))?;
                check_head(tokenizer.vocab_size(), model.config().vocab_size)?;
                (
                    Served::Muse {
                        model: Arc::new(model),
                    },
                    Codec::Muse(Arc::new(tokenizer)),
                    defaults,
                )
            }
            _ => {
                let config = eidola_engine_model::mimo::config_of(&store)
                    .map_err(|e| ModelError(format!("config.json: {e}")))?;
                let reference = match executor {
                    ExecutorKind::Cpu => {
                        let weights = ModelWeights::load(
                            store.clone(),
                            config.clone(),
                            &LoadOptions::default(),
                        )
                        .map_err(|e| ModelError(format!("cannot load the weights: {e}")))?;
                        Some(Arc::new(MimoModel::new(weights)))
                    }
                    #[cfg(feature = "cuda")]
                    ExecutorKind::Cuda => None,
                };

                let tokenizer = Tokenizer::for_format(
                    ChatFormat::MimoV2_6,
                    &chat[TOKENIZER_FILE],
                    &chat[GENERATION_CONFIG_FILE],
                )
                .map_err(|e| ModelError(e.to_string()))?;
                let template_source =
                    String::from_utf8(chat.remove(CHAT_TEMPLATE_FILE).expect("required"))
                        .map_err(|_| ModelError(format!("{CHAT_TEMPLATE_FILE} is not UTF-8")))?;
                let template = ChatTemplate::from_source(template_source)
                    .map_err(|e| ModelError(e.to_string()))?;
                let defaults = GenerationDefaults::parse(&chat[GENERATION_CONFIG_FILE])?;

                check_head(tokenizer.vocab_size(), config.vocab_size)?;
                (
                    Served::Mimo { config, reference },
                    Codec::Text {
                        tokenizer: Arc::new(tokenizer),
                        prompt: TextPrompt::Mimo(template),
                    },
                    defaults,
                )
            }
        };
        Ok(LoadedModel {
            weights_hash: hash,
            drafter: None,
            storage,
            architecture,
            served,
            store,
            codec,
            defaults,
        })
    }

    /// The model with its drafter's weights, which the node opens beside it
    /// ([`DrafterPack::open`]).
    pub fn with_drafter(self, drafter: Option<DrafterPack>) -> Self {
        LoadedModel { drafter, ..self }
    }

    /// The drafter of `muse`, this node's model, over its verified weights, if it drafts.
    pub fn muse_drafter(&self, muse: &MuseModel) -> Result<Option<MuseDrafter>, crate::BootError> {
        (self.drafter.as_ref())
            .map(|pack| eidola_engine_model::muse::drafter_of(pack.store().clone(), muse.config()))
            .transpose()
            .map_err(|e| crate::BootError(format!("cannot load the drafter: {e}")))
    }

    /// The drafter's weights, where it is a model of its own.
    pub fn drafter(&self) -> Option<&DrafterPack> {
        self.drafter.as_ref()
    }

    /// The verified weights hash (lowercase hex).
    pub fn weights_hash(&self) -> &str {
        &self.weights_hash
    }

    /// The storage the weights were checked against.
    pub fn storage(&self) -> WeightsStorage {
        self.storage
    }

    /// The architecture served, from the verified `config.json`.
    pub fn architecture(&self) -> Architecture {
        self.architecture
    }

    /// What is served, per architecture.
    pub fn served(&self) -> &Served {
        &self.served
    }

    /// The model's tokenizer and prompt rendering.
    pub fn codec(&self) -> &Codec {
        &self.codec
    }

    /// The longest sequence the model's positions allow (`max_position_embeddings`).
    pub fn max_positions(&self) -> u32 {
        let n = match &self.served {
            Served::Mimo { config, .. } => config.max_position_embeddings,
            Served::DeepSeek { config, .. } => config.max_positions.unwrap_or(usize::MAX),
            Served::Qwen { model, .. } => model.config().max_position_embeddings,
            Served::Qwen4 { model, .. } => model.config().max_position_embeddings,
            Served::Muse { model } => model.config().max_position_embeddings,
        };
        u32::try_from(n).unwrap_or(u32::MAX)
    }

    /// The token ids the model may emit (the engine's `sampleable_vocab_size`): the
    /// tokenizer's ids, and for DeepSeek-V4.1 only those below its image token, which the
    /// text model cannot embed (the ids from it on are the vision tower's). The Qwen
    /// models' and Muse's vision placeholders sit among their added tokens, so the whole
    /// vocabulary is sampleable.
    pub fn sampleable_vocab_size(&self) -> u32 {
        let vocab = self.codec.vocab_size() as u32;
        match &self.served {
            Served::Mimo { .. }
            | Served::Qwen { .. }
            | Served::Qwen4 { .. }
            | Served::Muse { .. } => vocab,
            Served::DeepSeek { config, .. } => {
                config.image_token_id.map_or(vocab, |i| i.min(vocab))
            }
        }
    }

    /// The verified shards, memory-mapped: the bytes the weights hash covers.
    pub fn store(&self) -> &Arc<WeightSet> {
        &self.store
    }

    /// MiMo-V2.6's f32 reference model (weights and numerics), when loaded for the CPU
    /// executor; `None` otherwise.
    pub fn reference(&self) -> Option<&Arc<MimoModel>> {
        match &self.served {
            Served::Mimo { reference, .. } => reference.as_ref(),
            Served::DeepSeek { .. }
            | Served::Qwen { .. }
            | Served::Qwen4 { .. }
            | Served::Muse { .. } => None,
        }
    }

    /// A Qwen model's configuration (`config.json`'s text model, verified), when serving
    /// one.
    pub fn qwen_config(&self) -> Option<&QwenConfig> {
        match &self.served {
            Served::Qwen { model, .. } => Some(model.config()),
            _ => None,
        }
    }

    /// Qwen4's configuration (`config.json`'s text model, verified), when serving it.
    pub fn qwen4_config(&self) -> Option<&Qwen4Config> {
        match &self.served {
            Served::Qwen4 { model, .. } => Some(model.config()),
            _ => None,
        }
    }

    pub fn defaults(&self) -> GenerationDefaults {
        self.defaults
    }
}

/// Refuses a tokenizer that defines ids the model's head has no row for.
fn check_head(vocab: usize, rows: usize) -> Result<(), ModelError> {
    if vocab > rows {
        return Err(ModelError(format!(
            "the tokenizer defines {vocab} ids but the model's head has only {rows} rows"
        )));
    }
    Ok(())
}

/// The architecture `config.json` describes, by its `model_type` and, for a Qwen model,
/// its parsed configuration and the node's weights storage ([`qwen_architecture`];
/// module docs).
fn architecture_of(
    config_json: &[u8],
    storage: WeightsStorage,
) -> Result<Architecture, ModelError> {
    let v: serde_json::Value = serde_json::from_slice(config_json)
        .map_err(|_| ModelError("config.json is not valid JSON".into()))?;
    Ok(
        match v.get("model_type").and_then(serde_json::Value::as_str) {
            Some(DEEPSEEK_V4_1_MODEL_TYPE) => Architecture::DeepSeekV41Flash,
            Some(QWEN3_5_MODEL_TYPE) => qwen_architecture(
                &QwenConfig::from_json_bytes(config_json, CONFIG_FILE)
                    .map_err(|e| ModelError(format!("config.json: {e}")))?,
                storage,
            )?,
            Some(QWEN4_MODEL_TYPE) => qwen4_architecture(
                &Qwen4Config::from_json_bytes(config_json, CONFIG_FILE)
                    .map_err(|e| ModelError(format!("config.json: {e}")))?,
                storage,
            )?,
            Some(MUSE_GLIMMER_MODEL_TYPE) => muse_architecture(
                &MuseConfig::from_json_bytes(config_json, CONFIG_FILE)
                    .map_err(|e| ModelError(format!("config.json: {e}")))?,
                storage,
            )?,
            _ => Architecture::MimoV26Flash,
        },
    )
}

/// The architecture of a parsed `muse_glimmer` configuration, on a node whose weights
/// storage is `storage`: Muse Glimmer 1.5 30B when every dimension of the model is its
/// (`MUSE_GLIMMER_DIMS`, by [`muse_dims`]). Any other shape is refused, except a narrower
/// synthetic dev model on a `dev-writable` node, as for [`qwen4_architecture`].
pub fn muse_architecture(
    config: &MuseConfig,
    storage: WeightsStorage,
) -> Result<Architecture, ModelError> {
    let dims = muse_dims(config, None);
    let released = SharedWindowDims {
        drafter: BlockDrafterDims::NONE,
        ..MUSE_GLIMMER_DIMS
    };
    let dev = storage == WeightsStorage::DevWritable && dims.hidden < released.hidden;
    if dims == released || dev {
        Ok(Architecture::MuseGlimmer15Dense30B)
    } else {
        Err(ModelError(
            "config.json: a muse_glimmer model of a shape no architecture names (Muse Glimmer \
             1.5 30B's is the one served)"
                .into(),
        ))
    }
}

/// The [`SharedWindowDims`] of a Muse configuration and its drafter's, if it drafts: what
/// the node sizes the CUDA executor's pools and working memory from, and what it compares
/// with the released model's.
pub fn muse_dims(c: &MuseConfig, drafter: Option<&DrafterConfig>) -> SharedWindowDims {
    let n = |x: usize| x as u64;
    let layers = |kind| n(c.layers.iter().filter(|l| l.kind == kind).count());
    let a = &c.attention;
    SharedWindowDims {
        hidden: n(c.hidden_size),
        intermediate: n(c.intermediate_size),
        vocab: n(c.vocab_size),
        global_layers: layers(eidola_engine_model::muse::LayerKind::Global),
        sliding_layers: layers(eidola_engine_model::muse::LayerKind::Sliding),
        window: n(a.window),
        q_heads: n(a.num_q_heads),
        kv_heads: n(a.num_kv_heads),
        head_dim: n(a.head_dim),
        drafter: drafter.map_or(BlockDrafterDims::NONE, |d| BlockDrafterDims {
            intermediate: n(d.intermediate_size),
            layers: n(d.layers),
            q_heads: n(d.attention.num_q_heads),
            kv_heads: n(d.attention.num_kv_heads),
            target_layers: n(d.target_layers.len()),
            conv_taps: n(d.conv_taps),
            conv_group: n(d.conv_group),
            rank: n(d.selector_rank),
            top: n(d.top_k),
            block: n(d.block_size),
        }),
    }
}

/// The hidden size every `qwen4_moe` dev model is narrower than: Qwen4-35B-A3B's.
pub const QWEN4_DEV_HIDDEN_BELOW: u64 = QWEN4_35B_A3B_DIMS.hidden;

/// The architecture of a parsed `qwen4_moe` configuration, on a node whose weights
/// storage is `storage`: Qwen4-35B-A3B when every dimension is its
/// (`QWEN4_35B_A3B_DIMS`, by [`qwen4_dims`]), as for Qwen3.8 another checkpoint of
/// exactly that shape being that architecture too. Any other shape is refused, except a
/// synthetic dev model on a `dev-writable` node narrower than it (hidden size below
/// [`QWEN4_DEV_HIDDEN_BELOW`]), read as Qwen4-35B-A3B: what it serves is what its own
/// configuration says.
pub fn qwen4_architecture(
    config: &Qwen4Config,
    storage: WeightsStorage,
) -> Result<Architecture, ModelError> {
    let dims = qwen4_dims(config);
    let dev = storage == WeightsStorage::DevWritable && dims.hidden < QWEN4_DEV_HIDDEN_BELOW;
    if dims == QWEN4_35B_A3B_DIMS || dev {
        Ok(Architecture::Qwen4Moe35BA3B)
    } else {
        Err(ModelError(
            "config.json: a qwen4_moe model of a shape no architecture names (Qwen4-35B-A3B's \
             is the one served)"
                .into(),
        ))
    }
}

/// The [`SparseMoeDims`] of a Qwen4 configuration: what the CUDA executor sizes its
/// pools, seats and step scratch from, and what the node compares with
/// Qwen4-35B-A3B's. The widest stacked projection is the executor's: a DeltaNet layer's
/// (its convolved inputs, gate, decay and write rows), an attention layer's (query and
/// gate, keys, values, the indexer's queries and key), or a layer's router with its
/// shared expert's gate, up and scalar gate.
pub fn qwen4_dims(c: &Qwen4Config) -> SparseMoeDims {
    use eidola_engine_model::qwen4::LayerKind as Kind;
    let attention_layers = c
        .layers
        .iter()
        .filter(|l| l.kind == Kind::Attention)
        .count();
    let (a, d, ix, m) = (&c.attention, &c.deltanet, &c.indexer, &c.moe);
    let projection = (d.conv_dim() + d.value_dim() + 2 * d.num_v_heads)
        .max(2 * a.num_q_heads * a.head_dim + 2 * a.kv_width() + (ix.num_heads + 1) * ix.head_dim)
        .max((m.num_experts + 2 * m.shared_intermediate + 1).next_multiple_of(8));
    let n = |x: usize| x as u64;
    SparseMoeDims {
        hidden: n(c.hidden_size),
        streams: n(c.streams),
        mixer_rank: n(c.mixer_rank),
        vocab: n(c.vocab_size),
        attention_layers: n(attention_layers),
        deltanet_layers: n(c.layers.len() - attention_layers),
        ngram_injections: n(c.layers.iter().filter(|l| l.ngram.is_some()).count()),
        q_heads: n(a.num_q_heads),
        kv_heads: n(a.num_kv_heads),
        head_dim: n(a.head_dim),
        rotary: n(a.rotary_dim),
        k_heads: n(d.num_k_heads),
        v_heads: n(d.num_v_heads),
        k_dim: n(d.k_head_dim),
        v_dim: n(d.v_head_dim),
        index_heads: n(ix.num_heads),
        index_dim: n(ix.head_dim),
        index_group: n(ix.group),
        index_budget: n(ix.budget_groups),
        experts: n(m.num_experts),
        top_k: n(m.top_k),
        expert_width: n(m.intermediate),
        shared_width: n(m.shared_intermediate),
        ngram_width: n(c.ngram.embed_dim),
        ngram_history: n(c.ngram.conv_history()),
        projection: n(projection),
    }
}

/// The hidden size every `qwen3_5` dev model is narrower than: below every released
/// Qwen3.5's and Qwen3.8's (the 0.8B's 1,024 is the smallest).
pub const QWEN_DEV_HIDDEN_BELOW: u64 = QWEN35_08B_DIMS.hidden;

/// The Qwen architecture of a parsed `qwen3_5` configuration, on a node whose weights
/// storage is `storage`, by its weights' format and its exact dimensions:
///
/// - FP8 weights are Qwen3.8-27B when every dimension is its (`QWEN38_DIMS`). An
///   architecture names a shape and the weights hash names the model, so another FP8
///   checkpoint of exactly that shape (Qwen3.5-27B's or Qwen3.6-27B's) is that
///   architecture too.
/// - BF16 weights are Qwen3.5-2B when every dimension is the 2B's (`QWEN35_2B_DIMS`) and
///   Qwen3.5-0.8B when every one is the 0.8B's.
///
/// Any other shape is refused, so a released checkpoint of another size (Qwen3.5-4B,
/// -9B) is never served under a name that is not its own. The one exception is a
/// synthetic dev model: on a `dev-writable` node, a model narrower than every released
/// one (hidden size below [`QWEN_DEV_HIDDEN_BELOW`]) is read as its format's architecture
/// (Qwen3.8-27B's for FP8, Qwen3.5-2B's for BF16), as a model of another type is read as
/// MiMo-V2.6: what it serves is what its own configuration says. Neither condition alone
/// admits it: a pinned deployment is `verified-readonly`, and no released checkpoint is
/// that narrow.
pub fn qwen_architecture(
    config: &QwenConfig,
    storage: WeightsStorage,
) -> Result<Architecture, ModelError> {
    let dims = qwen_dims(config);
    let dev = storage == WeightsStorage::DevWritable && dims.hidden < QWEN_DEV_HIDDEN_BELOW;
    Ok(match config.weights {
        WeightFormat::Fp8Block128 if dims == QWEN38_DIMS || dev => Architecture::Qwen38Dense27B,
        WeightFormat::Fp8Block128 => {
            return Err(ModelError(format!(
                "config.json: an FP8 qwen3_5 model of hidden size {} without Qwen3.8-27B's \
                 dimensions (a dev model must be narrower than {QWEN_DEV_HIDDEN_BELOW} on a \
                 dev-writable node)",
                dims.hidden
            )));
        }
        WeightFormat::Bf16 if dims == QWEN35_2B_DIMS => Architecture::Qwen35Dense2B,
        WeightFormat::Bf16 if dims == QWEN35_08B_DIMS => Architecture::Qwen35Dense08B,
        WeightFormat::Bf16 if dev => Architecture::Qwen35Dense2B,
        WeightFormat::Bf16 => {
            return Err(ModelError(format!(
                "config.json: a BF16 qwen3_5 model of hidden size {} that is neither \
                 Qwen3.5-2B's nor Qwen3.5-0.8B's dimensions (a dev model must be narrower \
                 than {QWEN_DEV_HIDDEN_BELOW} on a dev-writable node)",
                dims.hidden
            )));
        }
    })
}

/// The dimensions of a Qwen model, as the shared rules count its pools, seats and scratch
/// from them (`eidola_common::architecture::HybridDims`).
pub fn qwen_dims(c: &QwenConfig) -> HybridDims {
    let deltanet = c.layers_of(LayerKind::DeltaNet).count() as u64;
    let attention = c.layers_of(LayerKind::Attention).count() as u64;
    let (a, d) = (&c.attention, &c.deltanet);
    HybridDims {
        hidden: c.hidden_size as u64,
        intermediate: c.intermediate_size as u64,
        vocab: c.vocab_size as u64,
        attention_layers: attention,
        deltanet_layers: deltanet,
        q_heads: a.num_q_heads as u64,
        kv_heads: a.num_kv_heads as u64,
        head_dim: a.head_dim as u64,
        rotary: a.rotary_dim as u64,
        k_heads: d.num_k_heads as u64,
        v_heads: d.num_v_heads as u64,
        k_dim: d.k_head_dim as u64,
        v_dim: d.v_head_dim as u64,
    }
}

/// DeepSeek-V4.1's reference model over the verified shards, with its Engram map
/// ([`engram_token_map`]) when the model has Engram layers. The vision tower's tensors are
/// mapped with their shards but never read.
fn load_deepseek(
    store: &Arc<WeightSet>,
    config: DsConfig,
    token_map: Option<Vec<u32>>,
) -> Result<DsModel, ModelError> {
    let weights = DsWeights::load(store.clone(), config, &DsLoadOptions::default())
        .map_err(|e| ModelError(format!("cannot load the weights: {e}")))?;
    DsModel::new(weights, token_map)
        .map_err(|e| ModelError(format!("cannot load the weights: {e}")))
}

/// The Engram compressed-vocabulary map: derived from the tokenizer, the reference's
/// definition, and checked against [`ENGRAM_TOKEN_MAP_TENSOR`] when the shards carry one.
/// The model crate checks its size against the config.
fn engram_token_map(store: &WeightSet, tokenizer: &Tokenizer) -> Result<Vec<u32>, ModelError> {
    let derived = eidola_engine_chat::deepseek::compressed_vocab(tokenizer)
        .map_err(|e| ModelError(format!("the Engram map: {e}")))?
        .map;
    let stored = match store.get(ENGRAM_TOKEN_MAP_TENSOR) {
        Ok(view) => Some(
            view.to_i64(ENGRAM_TOKEN_MAP_TENSOR)
                .map_err(|e| ModelError(format!("{ENGRAM_TOKEN_MAP_TENSOR}: {e}")))?,
        ),
        Err(_) => None,
    };
    agreeing_token_map(derived, stored.as_deref())
}

/// `derived`, when the shards carry no map or carry exactly it.
fn agreeing_token_map(derived: Vec<u32>, stored: Option<&[i64]>) -> Result<Vec<u32>, ModelError> {
    match stored {
        Some(stored)
            if stored.len() != derived.len()
                || stored
                    .iter()
                    .zip(&derived)
                    .any(|(s, d)| *s != i64::from(*d)) =>
        {
            Err(ModelError(format!(
                "the weights' {ENGRAM_TOKEN_MAP_TENSOR} is not the map the tokenizer derives"
            )))
        }
        _ => Ok(derived),
    }
}

/// The weights directory, resolved once. Every later check, listing and open goes through
/// [`PinnedDir::path`]:
///
/// * on Linux, `/proc/self/fd/<n>` of an `O_PATH` descriptor opened on the configured path
///   (no read access, nothing in it opened): the kernel resolves that magic link to the
///   directory the descriptor holds, whatever the configured path (or any directory above
///   it) points to later;
/// * elsewhere (development only), the canonical path at the time of opening, free of
///   symlinks.
struct PinnedDir {
    path: std::path::PathBuf,
    #[cfg(target_os = "linux")]
    _fd: std::os::fd::OwnedFd,
}

impl PinnedDir {
    fn open(dir: &Path) -> Result<Self, ModelError> {
        let refused = |e: std::io::Error| {
            ModelError(format!("cannot open the weights directory: {}", e.kind()))
        };
        #[cfg(target_os = "linux")]
        {
            use rustix::fs::{Mode, OFlags};
            use std::os::fd::AsRawFd;
            let fd = rustix::fs::open(
                dir,
                OFlags::PATH | OFlags::DIRECTORY | OFlags::CLOEXEC,
                Mode::empty(),
            )
            .map_err(|e| refused(e.into()))?;
            let path = std::path::PathBuf::from(format!("/proc/self/fd/{}", fd.as_raw_fd()));
            Ok(PinnedDir { path, _fd: fd })
        }
        #[cfg(not(target_os = "linux"))]
        {
            let path = std::fs::canonicalize(dir).map_err(refused)?;
            Ok(PinnedDir { path })
        }
    }

    fn path(&self) -> &Path {
        &self.path
    }
}

/// Under `verified-readonly`, refuses an entry the node will read unless it is a regular
/// file (`lstat`, not followed). A symlink's target is resolved again at every open,
/// through paths outside the pinned directory that its read-only mount does not cover;
/// a regular file in a directory on a read-only superblock cannot be replaced.
fn require_regular_file(dir: &Path, name: &str) -> Result<(), ModelError> {
    let meta = std::fs::symlink_metadata(dir.join(name))
        .map_err(|e| ModelError(format!("cannot inspect {name}: {}", e.kind())))?;
    if meta.file_type().is_file() {
        Ok(())
    } else {
        Err(ModelError(format!(
            "{name} is not a regular file; verified-readonly weights may not be symlinks"
        )))
    }
}

/// The files the node will read from a weights directory, from its listing alone.
struct Inventory {
    /// `*.safetensors`, sorted by name.
    shards: Vec<String>,
    /// The semantic and chat files present.
    others: Vec<String>,
}

impl Inventory {
    /// Lists `dir`. Every entry's name must be UTF-8 (the manifest is keyed by exact
    /// names, and the offline `sha256sum` procedure works on bytes): any other name is
    /// refused here, before anything is hashed.
    fn list(dir: &Path) -> Result<Self, ModelError> {
        let entries = std::fs::read_dir(dir)
            .map_err(|e| ModelError(format!("cannot list the weights directory: {}", e.kind())))?;
        let mut names = Vec::new();
        for entry in entries {
            let entry = entry.map_err(|e| {
                ModelError(format!("cannot list the weights directory: {}", e.kind()))
            })?;
            names.push(utf8_name(&entry.file_name())?.to_string());
        }
        let mut shards: Vec<String> = names
            .iter()
            .filter(|n| n.ends_with(".safetensors"))
            .cloned()
            .collect();
        shards.sort_unstable();
        // Refused from the listing, before anything is hashed.
        if !shards.iter().all(|n| is_safe_name(n)) {
            return Err(ModelError(UNSAFE_NAME.into()));
        }
        if shards.is_empty() {
            return Err(ModelError(
                "no *.safetensors files in the weights directory".into(),
            ));
        }
        let holds_tiktoken = names.iter().any(|n| n == TIKTOKEN_FILE);
        let others = SEMANTIC_FILES
            .iter()
            .chain(CHAT_FILES.iter())
            .chain([&TIKTOKEN_CONFIG_FILE])
            .filter(|n| weights_manifest::is_covered_in(n, holds_tiktoken))
            .filter(|n| names.iter().any(|m| m == *n))
            .map(|n| n.to_string())
            .collect();
        Ok(Inventory { shards, others })
    }

    fn all(&self) -> impl Iterator<Item = &str> {
        self.shards.iter().chain(&self.others).map(String::as_str)
    }
}

/// A directory entry's name, refused unless it is UTF-8.
fn utf8_name(name: &std::ffi::OsStr) -> Result<&str, ModelError> {
    name.to_str().ok_or_else(|| {
        ModelError("the weights directory holds a file whose name is not UTF-8".into())
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_stored_engram_map_must_be_the_derived_one() {
        let derived = vec![0, 1, 0, 2];
        assert_eq!(
            agreeing_token_map(derived.clone(), None),
            Ok(derived.clone())
        );
        assert_eq!(
            agreeing_token_map(derived.clone(), Some(&[0, 1, 0, 2])),
            Ok(derived.clone())
        );
        for stored in [
            &[0, 1, 0, 1][..],
            &[0, 1, 0],
            &[0, 1, 0, 2, 0],
            &[0, 1, 0, 2 + (1 << 32)],
        ] {
            let refused = agreeing_token_map(derived.clone(), Some(stored)).unwrap_err();
            assert!(refused.0.contains(ENGRAM_TOKEN_MAP_TENSOR), "{refused}");
        }
    }

    #[test]
    fn manifest_is_sha256sum_layout_sorted_by_name() {
        let mut m = BTreeMap::new();
        m.insert("b.safetensors".to_string(), "AB".repeat(32));
        m.insert("a.json".to_string(), "01".repeat(32));
        let text = canonical_manifest(&m).unwrap();
        assert_eq!(
            text,
            format!(
                "{}  a.json\n{}  b.safetensors\n",
                "01".repeat(32),
                "ab".repeat(32)
            )
        );
        assert_eq!(
            weights_hash(&m).unwrap(),
            hex::encode(Sha256::digest(text.as_bytes()))
        );
        m.insert("bad\nname".into(), "00".repeat(32));
        assert!(canonical_manifest(&m).is_err());
    }

    /// The files this node hashes are the files the gateway's build requires a catalog
    /// row's manifest to list (`eidola_common::weights_manifest`): the semantic files and
    /// chat artifacts, every other covered file a shard, and the tiktoken vocabulary's
    /// special tokens only beside it.
    #[test]
    fn the_hashed_files_are_the_catalogs() {
        use eidola_common::weights_manifest::{COVERED_FILES, is_covered, is_covered_in};
        let mut node: Vec<&str> = SEMANTIC_FILES
            .iter()
            .chain(CHAT_FILES.iter())
            .copied()
            .collect();
        node.sort_unstable();
        let mut covered = COVERED_FILES.to_vec();
        covered.sort_unstable();
        assert_eq!(node, covered);
        // Some architecture's node reads every covered file but the index.
        let mut required: Vec<&str> = Architecture::ALL
            .into_iter()
            .flat_map(weights_manifest::required_files)
            .copied()
            .filter(|n| is_covered(n))
            .chain(["model.safetensors.index.json"])
            .collect();
        required.sort_unstable();
        required.dedup();
        assert_eq!(node, required);
        assert!(!is_covered(TIKTOKEN_CONFIG_FILE));
        assert!(is_covered_in(TIKTOKEN_CONFIG_FILE, true));
    }

    /// A directory lists `tokenizer_config.json` among the files hashed only when it
    /// holds a `tiktoken.model`.
    #[test]
    fn the_tiktoken_config_is_listed_only_beside_a_tiktoken_vocabulary() {
        let dir = tempfile::tempdir().unwrap();
        for name in ["model.safetensors", "config.json", TIKTOKEN_CONFIG_FILE] {
            std::fs::write(dir.path().join(name), name).unwrap();
        }
        let listed = |dir: &Path| Inventory::list(dir).unwrap().others;
        assert_eq!(listed(dir.path()), ["config.json"]);
        std::fs::write(dir.path().join(TIKTOKEN_FILE), "ranks").unwrap();
        assert_eq!(
            listed(dir.path()),
            ["config.json", TIKTOKEN_FILE, TIKTOKEN_CONFIG_FILE]
        );
    }

    #[test]
    fn the_architecture_is_the_configs_model_type() {
        assert_eq!(
            architecture_of(
                br#"{"model_type": "deepseek_v41"}"#,
                WeightsStorage::DevWritable
            )
            .unwrap(),
            Architecture::DeepSeekV41Flash
        );
        // A Qwen configuration is read whole: its weights' format and dimensions say
        // which Qwen it is, and one the model crate refuses is refused.
        let read = |dir: &str, path: &str| {
            std::fs::read(
                std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
                    .join(dir)
                    .join(path),
            )
            .unwrap()
        };
        let model_crate = |path: &str| read("../eidola-engine-model/tests", path);
        let (dev, verified) = (
            WeightsStorage::DevWritable,
            WeightsStorage::VerifiedReadonly,
        );
        for storage in [dev, verified] {
            for (path, want) in [
                ("data/qwen3.8-27b.config.json", Architecture::Qwen38Dense27B),
                ("data/qwen3.5-2b.config.json", Architecture::Qwen35Dense2B),
                (
                    "data/qwen3.5-0.8b.config.json",
                    Architecture::Qwen35Dense08B,
                ),
            ] {
                assert_eq!(
                    architecture_of(&model_crate(path), storage).unwrap(),
                    want,
                    "{path} {storage:?}"
                );
            }
            // A released Qwen3.5 of another size is no architecture the engine has,
            // whatever the storage: the 4B by its dimensions; the 9B, whose config
            // leaves out the top-level `tie_word_embeddings`, already by the parser.
            let e = architecture_of(&read("tests", "data/qwen3.5-4b.config.json"), storage)
                .unwrap_err();
            assert!(e.0.contains("neither Qwen3.5-2B"), "4B {storage:?}: {e}");
            assert!(
                architecture_of(&read("tests", "data/qwen3.5-9b.config.json"), storage).is_err()
            );
        }
        // An FP8 checkpoint of another shape: Qwen3.8-27B's configuration with the 2B's
        // text dimensions put in, under either storage.
        let mut other: serde_json::Value =
            serde_json::from_slice(&model_crate("data/qwen3.8-27b.config.json")).unwrap();
        let small: serde_json::Value =
            serde_json::from_slice(&model_crate("data/qwen3.5-2b.config.json")).unwrap();
        for key in [
            "hidden_size",
            "intermediate_size",
            "num_attention_heads",
            "num_key_value_heads",
            "linear_num_value_heads",
            "num_hidden_layers",
            "layer_types",
        ] {
            other["text_config"][key] = small["text_config"][key].clone();
        }
        let other = serde_json::to_vec(&other).unwrap();
        for storage in [dev, verified] {
            let e = architecture_of(&other, storage).unwrap_err();
            assert!(e.0.contains("without Qwen3.8-27B's"), "{storage:?}: {e}");
        }
        // The synthetic fixtures, FP8 and BF16: on a dev-writable node only.
        for fixture in ["qwen_tiny", "qwen_tiny256"] {
            let fp8 = model_crate(&format!("fixtures/{fixture}/config.json"));
            assert_eq!(
                architecture_of(&fp8, dev).unwrap(),
                Architecture::Qwen38Dense27B
            );
            assert!(architecture_of(&fp8, verified).is_err(), "{fixture}");
        }
        let tiny = model_crate("fixtures/qwen_tiny_bf16_tied/config.json");
        assert_eq!(
            architecture_of(&tiny, dev).unwrap(),
            Architecture::Qwen35Dense2B
        );
        assert!(architecture_of(&tiny, verified).is_err());
        assert!(architecture_of(br#"{"model_type": "qwen3_5"}"#, dev).is_err());
        for other in [
            &br#"{"model_type": "mimo_v2"}"#[..],
            b"{}",
            br#"{"model_type": 5}"#,
        ] {
            assert_eq!(
                architecture_of(other, WeightsStorage::DevWritable).unwrap(),
                Architecture::MimoV26Flash
            );
        }
        assert!(architecture_of(b"{", WeightsStorage::DevWritable).is_err());
    }

    /// `qwen4_moe` is Qwen4-35B-A3B at the released configuration's dimensions under
    /// either storage (every one of them `QWEN4_35B_A3B_DIMS`'s, the widest stacked
    /// projection the DeltaNet's 12,352 rows), a narrower dev model only on a
    /// dev-writable node, and any other shape refused.
    #[test]
    fn qwen4_is_its_released_shape_or_a_dev_model() {
        let read = |path: &str| {
            std::fs::read(
                std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
                    .join("../eidola-engine-model/tests")
                    .join(path),
            )
            .unwrap()
        };
        let (dev, verified) = (
            WeightsStorage::DevWritable,
            WeightsStorage::VerifiedReadonly,
        );
        let released = read("data/qwen4-35b-a3b.config.json");
        let config = Qwen4Config::from_json_bytes(&released, CONFIG_FILE).unwrap();
        assert_eq!(qwen4_dims(&config), QWEN4_35B_A3B_DIMS);
        for storage in [dev, verified] {
            assert_eq!(
                architecture_of(&released, storage).unwrap(),
                Architecture::Qwen4Moe35BA3B
            );
        }
        let tiny = read("fixtures/qwen4_tiny/config.json");
        assert_eq!(
            architecture_of(&tiny, dev).unwrap(),
            Architecture::Qwen4Moe35BA3B
        );
        let e = architecture_of(&tiny, verified).unwrap_err();
        assert!(e.0.contains("no architecture names"), "{e}");
        // The released configuration with one more expert per token.
        let mut other: serde_json::Value = serde_json::from_slice(&released).unwrap();
        other["text_config"]["num_experts_per_tok"] = 9.into();
        let other = serde_json::to_vec(&other).unwrap();
        for storage in [dev, verified] {
            assert!(architecture_of(&other, storage).is_err(), "{storage:?}");
        }
        assert!(architecture_of(br#"{"model_type": "qwen4_moe"}"#, dev).is_err());
    }

    #[test]
    fn qwen4_dims_pads_the_widest_moe_projection() {
        let mut config = Qwen4Config::from_json_bytes(
            include_bytes!("../../eidola-engine-model/tests/fixtures/qwen4_tiny/config.json"),
            CONFIG_FILE,
        )
        .unwrap();
        // The shared expert makes the router/shared stack wider than attention or DeltaNet.
        config.moe.shared_intermediate = 512;
        for (experts, projection) in [(6, 1032), (7, 1032), (8, 1040)] {
            config.moe.num_experts = experts;
            assert_eq!(qwen4_dims(&config).projection, projection);
        }
    }

    /// Only names the offline `sha256sum` procedure reproduces byte for byte.
    #[test]
    fn manifest_names_are_safe() {
        for ok in [
            "model-00001-of-00002.safetensors",
            "config.json",
            "model.safetensors.index.json",
            "_x.safetensors",
        ] {
            assert!(is_safe_name(ok), "{ok}");
        }
        for bad in [
            "a\\b.safetensors",
            "a b.safetensors",
            "a\tb.safetensors",
            "a\nb.safetensors",
            "a\"b.safetensors",
            "a'b.safetensors",
            "-a.safetensors",
            ".a.safetensors",
            "é.safetensors",
            "",
        ] {
            assert!(!is_safe_name(bad), "{bad:?}");
            let m = BTreeMap::from([(bad.to_string(), "00".repeat(32))]);
            assert!(canonical_manifest(&m).is_err(), "{bad:?}");
        }
        // And from the listing, before anything is hashed.
        let tmp = tempfile::tempdir().unwrap();
        std::fs::write(tmp.path().join("ok.safetensors"), b"x").unwrap();
        Inventory::list(tmp.path()).unwrap();
        std::fs::write(tmp.path().join("a\\b.safetensors"), b"x").unwrap();
        let e = Inventory::list(tmp.path()).err().unwrap();
        assert!(e.to_string().contains("ASCII"), "{e}");
    }

    #[cfg(unix)]
    #[test]
    fn non_utf8_names_are_refused() {
        use std::os::unix::ffi::OsStrExt;
        let e = utf8_name(std::ffi::OsStr::from_bytes(b"\x80.safetensors")).unwrap_err();
        assert!(e.to_string().contains("not UTF-8"), "{e}");
        assert_eq!(
            utf8_name(std::ffi::OsStr::new("a.safetensors")).unwrap(),
            "a.safetensors"
        );
    }

    /// The directory is resolved once: retargeting a symlink on the configured path
    /// afterwards does not change what is listed or opened.
    #[cfg(unix)]
    #[test]
    fn the_weights_directory_is_resolved_once() {
        let tmp = tempfile::tempdir().unwrap();
        let (a, b, link) = (
            tmp.path().join("a"),
            tmp.path().join("b"),
            tmp.path().join("w"),
        );
        std::fs::create_dir(&a).unwrap();
        std::fs::create_dir(&b).unwrap();
        std::fs::write(a.join("a.safetensors"), b"a").unwrap();
        std::fs::write(b.join("b.safetensors"), b"b").unwrap();
        std::os::unix::fs::symlink(&a, &link).unwrap();
        let pinned = PinnedDir::open(&link).unwrap();
        std::fs::remove_file(&link).unwrap();
        std::os::unix::fs::symlink(&b, &link).unwrap();
        assert_eq!(
            Inventory::list(pinned.path()).unwrap().shards,
            ["a.safetensors"]
        );
        assert_eq!(
            std::fs::read(pinned.path().join("a.safetensors")).unwrap(),
            b"a"
        );
    }

    /// Where read-only mounts are available (`storage.rs`'s env-gated tests), the pinned
    /// path gets the same verdicts as the configured one; skipped otherwise.
    #[test]
    fn a_pinned_directory_gets_the_storage_verdict_of_its_mount() {
        if let Some(dir) = std::env::var_os("EIDOLA_TEST_READ_ONLY_DIR") {
            let pinned = PinnedDir::open(Path::new(&dir)).unwrap();
            crate::storage::require_immutable(pinned.path(), "dir").unwrap();
        }
        if let Some(dir) = std::env::var_os("EIDOLA_TEST_READ_ONLY_BIND_DIR") {
            let pinned = PinnedDir::open(Path::new(&dir)).unwrap();
            assert!(crate::storage::require_immutable(pinned.path(), "dir").is_err());
        }
    }

    #[cfg(unix)]
    #[test]
    fn verified_entries_must_be_regular_files() {
        let tmp = tempfile::tempdir().unwrap();
        let outside = tempfile::tempdir().unwrap();
        std::fs::write(tmp.path().join("real.safetensors"), b"x").unwrap();
        std::fs::write(outside.path().join("elsewhere"), b"x").unwrap();
        std::os::unix::fs::symlink(
            outside.path().join("elsewhere"),
            tmp.path().join("link.safetensors"),
        )
        .unwrap();
        std::fs::create_dir(tmp.path().join("dir.safetensors")).unwrap();
        require_regular_file(tmp.path(), "real.safetensors").unwrap();
        let e = require_regular_file(tmp.path(), "link.safetensors").unwrap_err();
        assert!(e.to_string().contains("not a regular file"), "{e}");
        assert!(require_regular_file(tmp.path(), "dir.safetensors").is_err());
    }

    #[test]
    fn generation_defaults_are_validated() {
        let d = GenerationDefaults::parse(br#"{"temperature": 0.6, "top_p": 0.95}"#).unwrap();
        assert_eq!((d.temperature, d.top_p, d.top_k), (0.6, 0.95, 0));
        let d = GenerationDefaults::parse(b"{}").unwrap();
        assert_eq!((d.temperature, d.top_p, d.top_k), (1.0, 1.0, 0));
        assert!(GenerationDefaults::parse(br#"{"top_p": 0}"#).is_err());
        assert!(GenerationDefaults::parse(br#"{"temperature": "hot"}"#).is_err());
    }
}
