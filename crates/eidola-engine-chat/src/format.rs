//! The chat formats over a `tokenizer.json`. Qwen4's ([`crate::qwen4`]) is not one: its
//! tokenizer is another type. `eidola_common::prompt_rules::PromptFormat` names all of them.

use crate::tokenizer::{
    CONFIG_FILE, GENERATION_CONFIG_FILE, PINNED_DEEPSEEK_V4_1_TOKENIZER_SHA256,
    PINNED_MIMO_V2_6_TOKENIZER_SHA256, PINNED_MUSE_GLIMMER_1_5_TOKENIZER_SHA256,
    PINNED_QWEN3_5_TOKENIZER_SHA256, PINNED_QWEN3_8_TOKENIZER_SHA256,
};

/// A chat format, prompt and output. The caller picks it from
/// the model it serves; everything format-specific is reached through it or
/// through the format's own module.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ChatFormat {
    /// MiMo-V2.6 (Flash and Pro): the model's Jinja template
    /// ([`crate::mimo::ChatTemplate`]) and `<tool_call>` markup.
    MimoV2_6,
    /// DeepSeek-V4.1: the prompt encoder and DSML tool calls of
    /// [`crate::deepseek`].
    DeepSeekV4_1,
    /// Qwen3.8 (27B, text only): the model's Jinja template
    /// ([`crate::qwen::ChatTemplate`]) and `<tool_call>` markup with each tag
    /// on its own line.
    Qwen3_8,
    /// Qwen3.5 (2B and 0.8B, text only): the model's own Jinja template
    /// ([`crate::qwen::ChatTemplate`], Qwen3.5's), Qwen3.8's markup and
    /// parsers, thinking off unless asked for. Its end-of-sequence ids are
    /// `config.json`'s `text_config.eos_token_id` and the turn's end,
    /// `<|im_end|>` (the checkpoints ship no `generation_config.json`).
    Qwen3_5,
    /// Muse Glimmer 1.5 (30B, text only): the prompt encoder of [`crate::muse`].
    MuseGlimmer1_5,
}

impl ChatFormat {
    /// The file in the model directory that names the end-of-sequence ids
    /// (`eos_token_id`).
    pub fn eos_config_file(self) -> &'static str {
        match self {
            ChatFormat::MimoV2_6 | ChatFormat::Qwen3_8 | ChatFormat::MuseGlimmer1_5 => {
                GENERATION_CONFIG_FILE
            }
            ChatFormat::DeepSeekV4_1 | ChatFormat::Qwen3_5 => CONFIG_FILE,
        }
    }

    /// The `tokenizer.json` hashes accepted for this format.
    pub fn pinned_tokenizer_sha256(self) -> &'static [&'static str] {
        match self {
            ChatFormat::MimoV2_6 => PINNED_MIMO_V2_6_TOKENIZER_SHA256,
            ChatFormat::DeepSeekV4_1 => PINNED_DEEPSEEK_V4_1_TOKENIZER_SHA256,
            ChatFormat::Qwen3_8 => PINNED_QWEN3_8_TOKENIZER_SHA256,
            ChatFormat::Qwen3_5 => PINNED_QWEN3_5_TOKENIZER_SHA256,
            ChatFormat::MuseGlimmer1_5 => PINNED_MUSE_GLIMMER_1_5_TOKENIZER_SHA256,
        }
    }
}
