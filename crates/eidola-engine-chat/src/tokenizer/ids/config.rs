//! Load-time contract for the IDs-only encoder.

use std::collections::{HashMap, HashSet};

use crate::{
    ChatError,
    json::{self, Json},
};

use super::{REMOVED, Regex};

pub(super) fn unsupported(property: &str, requirement: &str) -> ChatError {
    ChatError::InvalidArtifact(format!(
        "tokenizer.json: unsupported IDs-only {property}: {requirement}"
    ))
}

pub(super) fn field<'a>(value: &'a Json, name: &str) -> &'a Json {
    value.get(name).unwrap_or(&Json::Null)
}

pub(super) fn id(value: &Json) -> Option<u32> {
    match value {
        Json::Int(n) => u32::try_from(n.to_i128()?).ok(),
        _ => None,
    }
}

fn require(condition: bool, property: &str, requirement: &str) -> Result<(), ChatError> {
    if condition {
        Ok(())
    } else {
        Err(unsupported(property, requirement))
    }
}

fn keys(value: &Json, allowed: &[&str], at: &str) -> Result<(), ChatError> {
    let members = value
        .as_object()
        .ok_or_else(|| unsupported(at, "expected an object"))?;
    for (key, _) in members {
        require(
            allowed.contains(&key.as_str()),
            &format!("{at}.{key}"),
            "unknown property",
        )?;
    }
    Ok(())
}

fn is_type(value: &Json, expected: &str, at: &str) -> Result<(), ChatError> {
    require(
        field(value, "type").as_str() == Some(expected),
        &format!("{at}.type"),
        expected,
    )
}

fn disabled(value: &Json, key: &str, at: &str) -> Result<(), ChatError> {
    require(
        matches!(field(value, key), Json::Null | Json::Bool(false)),
        &format!("{at}.{key}"),
        "must be false or absent",
    )
}

fn byte_level(value: &Json, at: &str) -> Result<(), ChatError> {
    is_type(value, "ByteLevel", at)?;
    keys(
        value,
        &["type", "add_prefix_space", "trim_offsets", "use_regex"],
        at,
    )?;
    for key in ["add_prefix_space", "trim_offsets", "use_regex"] {
        require(
            value.get(key).is_none_or(|v| matches!(v, Json::Bool(_))),
            &format!("{at}.{key}"),
            "must be a boolean",
        )?;
    }
    Ok(())
}

#[derive(Clone, Copy)]
pub(super) struct Limits {
    pub merge_count: usize,
    pub token_bytes: usize,
}

impl Limits {
    pub const ENCODER: Self = Self {
        // u32::MAX is the tournament's no-merge sentinel, never a rank.
        merge_count: u32::MAX as usize,
        // The largest removed link is token length minus one.
        token_bytes: REMOVED as usize,
    };
}

pub(super) fn parse(bytes: &[u8]) -> Result<Json, ChatError> {
    let text = std::str::from_utf8(bytes).map_err(|e| unsupported("JSON", &e.to_string()))?;
    let value = json::parse(text).map_err(|e| unsupported("JSON", &e.to_string()))?;
    validate(&value, Limits::ENCODER)?;
    Ok(value)
}

/// Validates every file property the IDs-only pipeline relies on:
///
/// - Version 1.0; known configuration fields; no truncation or padding.
/// - NFC, no normalizer, or an empty normalizer Sequence.
/// - A pre-tokenizer Sequence of zero or more Split(Regex, Isolated, invert=false)
///   stages followed by ByteLevel(add_prefix_space=false, use_regex=false).
/// - BPE with no dropout, unknown token, byte fallback, or nonempty word affixes.
///   `fuse_unk` is inert with no unknown token. `ignore_merges` may be set: a word
///   that is itself a token is then that token, whatever its merges come to.
/// - Nonempty base symbols with unique, dense u32 IDs below REMOVED; all 256
///   byte-alphabet symbols; decoded lengths fitting the removed-link distance.
///   Non-alphabet symbols must be literal added tokens and cannot enter merges.
/// - Merge ranks below the no-merge sentinel; exactly two nonempty vocabulary
///   operands and their concatenation, all in the byte alphabet. Legacy merge
///   headers are refused so rank numbering cannot differ from the backend.
/// - Nonempty, unique added-token contents and IDs matching backend assignment;
///   no single_word/lstrip/rstrip; normalized only with identity normalization;
///   no containment or overlap between distinct tokens. Self-overlap is handled
///   by the shared prompt guard. Added IDs are neither bytes nor merge results,
///   so request data cannot produce them through BPE (with `ignore_merges`, no
///   base token at all).
/// - No post-processor, ByteLevel (its options affect offsets, not IDs), or
///   TemplateProcessing, which writes special tokens around a text only when asked
///   to, as no encoding here does; a ByteLevel decoder for the shared byte table.
///   Offset-only options and the added-token `special` flag may be either boolean
///   value.
pub(super) fn validate(value: &Json, limits: Limits) -> Result<(), ChatError> {
    keys(
        value,
        &[
            "version",
            "truncation",
            "padding",
            "added_tokens",
            "normalizer",
            "pre_tokenizer",
            "post_processor",
            "decoder",
            "model",
        ],
        "tokenizer",
    )?;
    require(
        field(value, "version").as_str() == Some("1.0"),
        "version",
        "must be 1.0",
    )?;
    for key in ["truncation", "padding"] {
        require(
            matches!(field(value, key), Json::Null),
            key,
            "must be absent",
        )?;
    }
    let normalizer = field(value, "normalizer");
    let nfc = field(normalizer, "type").as_str() == Some("NFC");
    match normalizer {
        Json::Null => {}
        _ if nfc => keys(normalizer, &["type"], "normalizer")?,
        _ => {
            is_type(normalizer, "Sequence", "normalizer")?;
            keys(normalizer, &["type", "normalizers"], "normalizer")?;
            require(
                field(normalizer, "normalizers")
                    .as_array()
                    .is_some_and(|a| a.is_empty()),
                "normalizer.normalizers",
                "must be empty (only NFC or identity is supported)",
            )?;
        }
    }
    let pre = field(value, "pre_tokenizer");
    is_type(pre, "Sequence", "pre_tokenizer")?;
    keys(pre, &["type", "pretokenizers"], "pre_tokenizer")?;
    let stages = field(pre, "pretokenizers")
        .as_array()
        .ok_or_else(|| unsupported("pre_tokenizer.pretokenizers", "expected an array"))?;
    let (last, splits) = stages
        .split_last()
        .ok_or_else(|| unsupported("pre_tokenizer.pretokenizers", "must end in ByteLevel"))?;
    let at = format!("pre_tokenizer.pretokenizers[{}]", stages.len() - 1);
    byte_level(last, &at)?;
    for key in ["add_prefix_space", "use_regex"] {
        require(
            field(last, key) == &Json::Bool(false),
            &format!("{at}.{key}"),
            "must be false",
        )?;
    }
    for (i, split) in splits.iter().enumerate() {
        let at = format!("pre_tokenizer.pretokenizers[{i}]");
        is_type(split, "Split", &at)?;
        keys(split, &["type", "pattern", "behavior", "invert"], &at)?;
        require(
            field(split, "behavior").as_str() == Some("Isolated"),
            &format!("{at}.behavior"),
            "must be Isolated",
        )?;
        require(
            field(split, "invert") == &Json::Bool(false),
            &format!("{at}.invert"),
            "must be false",
        )?;
        let at = format!("{at}.pattern");
        let pattern = field(split, "pattern");
        keys(pattern, &["Regex"], &at)?;
        let regex = field(pattern, "Regex")
            .as_str()
            .ok_or_else(|| unsupported(&at, "expected Regex"))?;
        Regex::new(regex).map_err(|e| unsupported(&at, &e.to_string()))?;
    }
    let post = field(value, "post_processor");
    if post != &Json::Null && field(post, "type").as_str() != Some("TemplateProcessing") {
        byte_level(post, "post_processor")?;
    }
    byte_level(field(value, "decoder"), "decoder")?;

    let model = field(value, "model");
    is_type(model, "BPE", "model")?;
    keys(
        model,
        &[
            "type",
            "dropout",
            "unk_token",
            "continuing_subword_prefix",
            "end_of_word_suffix",
            "fuse_unk",
            "byte_fallback",
            "ignore_merges",
            "vocab",
            "merges",
        ],
        "model",
    )?;
    for key in ["dropout", "unk_token"] {
        require(
            field(model, key) == &Json::Null,
            &format!("model.{key}"),
            "must be absent",
        )?;
    }
    disabled(model, "byte_fallback", "model")?;
    for key in ["fuse_unk", "ignore_merges"] {
        require(
            matches!(field(model, key), Json::Null | Json::Bool(_)),
            &format!("model.{key}"),
            "must be boolean or absent",
        )?;
    }
    for key in ["continuing_subword_prefix", "end_of_word_suffix"] {
        let v = field(model, key);
        require(
            v == &Json::Null || v.as_str() == Some(""),
            &format!("model.{key}"),
            "must be empty or absent",
        )?;
    }
    let members = field(model, "vocab")
        .as_object()
        .ok_or_else(|| unsupported("model.vocab", "expected an object"))?;
    let mut vocab = HashMap::with_capacity(members.len());
    let mut ids = HashSet::with_capacity(members.len());
    let decoder = super::super::byte_level_decoder_table();
    for (token, raw) in members {
        let id = id(raw).filter(|id| *id < REMOVED).ok_or_else(|| {
            unsupported(
                "model.vocab.id",
                "must be an integer below the removed-symbol marker (2^31)",
            )
        })?;
        require(ids.insert(id), "model.vocab.id", "base IDs must be unique")?;
        let len = super::super::byte_level_token_bytes(token, &decoder).len();
        require(len > 0, "model.vocab.token", "base tokens must be nonempty")?;
        require(
            len <= limits.token_bytes,
            "model.vocab.token_length",
            "exceeds the removed-link distance",
        )?;
        vocab.insert(token.as_str(), id);
    }
    require(
        ids.iter().all(|id| (*id as usize) < ids.len()),
        "model.vocab.id",
        "base IDs must be dense from zero",
    )?;
    let mut emitted = HashSet::new();
    for c in decoder.keys() {
        let id = vocab.get(c.to_string().as_str()).ok_or_else(|| {
            unsupported(
                "model.vocab.byte_alphabet",
                "must contain all 256 byte symbols",
            )
        })?;
        emitted.insert(*id);
    }
    let pairs = field(model, "merges")
        .as_array()
        .ok_or_else(|| unsupported("model.merges", "expected an array"))?;
    require(
        pairs.len() <= limits.merge_count,
        "model.merges.rank",
        "rank reaches the u32 no-merge sentinel",
    )?;
    let alphabet = |s: &str| s.chars().all(|c| decoder.contains_key(&c));
    for pair in pairs {
        let (a, b) = merge_pair(pair)?;
        require(
            !a.is_empty() && !b.is_empty(),
            "model.merges.pair",
            "operands must be nonempty",
        )?;
        require(
            alphabet(a) && alphabet(b),
            "model.merges.byte_alphabet",
            "operands must use the byte alphabet",
        )?;
        require(
            vocab.contains_key(a) && vocab.contains_key(b),
            "model.merges.operands",
            "operands must be in model.vocab",
        )?;
        let merged = format!("{a}{b}");
        let result = vocab.get(merged.as_str()).ok_or_else(|| {
            unsupported(
                "model.merges.result",
                "concatenation must be in model.vocab",
            )
        })?;
        emitted.insert(*result);
    }
    if ignores_merges(model) {
        emitted = ids;
    }

    let added = field(value, "added_tokens")
        .as_array()
        .ok_or_else(|| unsupported("added_tokens", "expected an array"))?;
    let mut contents = HashSet::new();
    let mut added_ids = HashSet::new();
    let mut next = vocab.len();
    for token in added {
        keys(
            token,
            &[
                "id",
                "content",
                "single_word",
                "lstrip",
                "rstrip",
                "normalized",
                "special",
            ],
            "added_tokens",
        )?;
        let content = field(token, "content")
            .as_str()
            .filter(|s| !s.is_empty())
            .ok_or_else(|| unsupported("added_tokens.content", "must be a nonempty string"))?;
        require(
            contents.insert(content),
            "added_tokens.content",
            "must be unique",
        )?;
        let id = id(field(token, "id"))
            .ok_or_else(|| unsupported("added_tokens.id", "must be a u32 integer"))?;
        require(added_ids.insert(id), "added_tokens.id", "must be unique")?;
        require(
            !emitted.contains(&id),
            "added_tokens.id",
            "must be unreachable from byte symbols and BPE merge results",
        )?;
        let expected = if let Some(id) = vocab.get(content) {
            *id as usize
        } else {
            let id = next;
            next += 1;
            id
        };
        require(
            id as usize == expected,
            "added_tokens.id",
            "must match the backend's vocabulary assignment",
        )?;
        for key in ["single_word", "lstrip", "rstrip"] {
            require(
                field(token, key) == &Json::Bool(false),
                &format!("added_tokens.{key}"),
                "must be false for literal matching",
            )?;
        }
        require(
            field(token, "normalized") == &Json::Bool(false)
                || (!nfc && field(token, "normalized") == &Json::Bool(true)),
            "added_tokens.normalized",
            "requires identity normalization",
        )?;
        require(
            matches!(field(token, "special"), Json::Bool(_)),
            "added_tokens.special",
            "must be a boolean",
        )?;
    }
    let overlaps = super::super::Overlaps::of(contents.iter().copied());
    require(
        overlaps.distinct.is_none(),
        "added_tokens.overlap",
        "distinct tokens must not contain or overlap each other",
    )?;
    for token in vocab.keys() {
        require(
            alphabet(token) || contents.contains(token),
            "model.vocab.byte_alphabet",
            "non-byte symbols must be literal added tokens",
        )?;
    }
    Ok(())
}

/// Whether a word that is itself a token of `model` is never merged.
pub(super) fn ignores_merges(model: &Json) -> bool {
    field(model, "ignore_merges") == &Json::Bool(true)
}

pub(super) fn merge_pair(pair: &Json) -> Result<(&str, &str), ChatError> {
    let pair = match pair {
        Json::Array(parts) if parts.len() == 2 => parts[0].as_str().zip(parts[1].as_str()),
        Json::Str(s) if !s.starts_with("#version") => {
            s.split_once(' ').filter(|(_, b)| !b.contains(' '))
        }
        _ => None,
    };
    pair.ok_or_else(|| {
        unsupported(
            "model.merges.pair",
            "expected two strings or one legacy pair without a header",
        )
    })
}
