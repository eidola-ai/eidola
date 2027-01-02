//! Tokenizer and incremental detokenizer.
//!
//! Pinned encoding uses an IDs-only BPE pipeline with the Hugging Face
//! `tokenizers` crate's regex backend and Unicode normalization tables.
//! Unpinned test tokenizers use that crate's full encoding pipeline, which also
//! serves as the differential reference. The Rust build uses `fancy-regex` and
//! the Python reference uses Oniguruma; equivalence is tested against the pinned
//! `tokenizer.json` (see the crate's AGENTS.md).
//!
//! Decoding does not go through `tokenizers`: every token id is mapped once to
//! the exact bytes the byte-level decoder would contribute for it, and the
//! [`Detokenizer`] turns a stream of those bytes into text with the same
//! lossy UTF-8 rule `tokenizers` applies to a whole sequence. Streaming output
//! concatenated therefore equals `tokenizer.decode(ids)` exactly, while never
//! emitting half a character.

mod ids;

use std::collections::HashMap;
use std::ops::Range;
use std::path::Path;

use tokenizers::tokenizer::{Model, Normalizer, OffsetType, PreTokenizedString, PreTokenizer};

use crate::ChatFormat;
use crate::error::ChatError;
use crate::prompt::{Prompt, sha256_hex};
use crate::replay::{Codec, Given, Marks, MarksOf, Pieces, RunLengths, TurnLengths};

/// File name of the tokenizer inside a model directory.
pub const TOKENIZER_FILE: &str = "tokenizer.json";
/// File name of the generation config inside a model directory.
pub const GENERATION_CONFIG_FILE: &str = "generation_config.json";
/// File name of the model config inside a model directory.
pub const CONFIG_FILE: &str = "config.json";

/// SHA-256 of the MiMo-V2.6 `tokenizer.json` (identical in Flash and Pro).
pub const MIMO_V2_6_TOKENIZER_SHA256: &str =
    "ff15eb925890d6b71b5160de4b846fbd13178438ab463b38ecc953e8cd1dcb3e";

/// Every MiMo-V2.6 `tokenizer.json` this crate will load.
pub const PINNED_MIMO_V2_6_TOKENIZER_SHA256: &[&str] = &[MIMO_V2_6_TOKENIZER_SHA256];

/// SHA-256 of the DeepSeek-V4.1-Flash `tokenizer.json`.
pub const DEEPSEEK_V4_1_TOKENIZER_SHA256: &str =
    "c90dfa01249db1be4245780a052ede752e1361c612ac6d08e2bdada7d599476b";

/// Every DeepSeek-V4.1 `tokenizer.json` this crate will load.
pub const PINNED_DEEPSEEK_V4_1_TOKENIZER_SHA256: &[&str] = &[DEEPSEEK_V4_1_TOKENIZER_SHA256];

/// SHA-256 of the Qwen3.8-27B `tokenizer.json`.
pub const QWEN3_8_TOKENIZER_SHA256: &str =
    "0997f410c57a1f4e53b09e4be8f4a172d90edd9564368fb0847030937229b9f3";

/// Every Qwen3.8 `tokenizer.json` this crate will load.
pub const PINNED_QWEN3_8_TOKENIZER_SHA256: &[&str] = &[QWEN3_8_TOKENIZER_SHA256];

/// SHA-256 of the `tokenizer.json` Qwen3.5-2B and Qwen3.5-0.8B share:
/// Qwen3.8-27B's vocabulary and merges without its seven audio tokens.
pub const QWEN3_5_TOKENIZER_SHA256: &str =
    "5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42";

/// Every Qwen3.5 `tokenizer.json` this crate will load.
pub const PINNED_QWEN3_5_TOKENIZER_SHA256: &[&str] = &[QWEN3_5_TOKENIZER_SHA256];

/// SHA-256 of the `tokenizer.json` every release of Muse Glimmer 1.5 30B shares.
pub const MUSE_GLIMMER_1_5_TOKENIZER_SHA256: &str =
    "c9dbee66967b58f31a7c27f723c3760da3526ccd0427578e8905b0abb0031c4d";

/// Every Muse Glimmer 1.5 `tokenizer.json` this crate will load.
pub const PINNED_MUSE_GLIMMER_1_5_TOKENIZER_SHA256: &[&str] = &[MUSE_GLIMMER_1_5_TOKENIZER_SHA256];

/// The token that ends every turn of the Qwen formats' templates.
const QWEN_TURN_END: &str = "<|im_end|>";

/// A model's tokenizer plus the per-token byte table used for decoding.
pub struct Tokenizer {
    inner: tokenizers::Tokenizer,
    ids: Option<ids::IdsEncoder>,
    /// Bytes each id contributes to decoded text; every id below its length is a
    /// token.
    token_bytes: Vec<Box<[u8]>>,
    /// Ids of added tokens flagged `special` (skipped when decoding).
    special: Vec<bool>,
    /// Ids of added tokens, which text matches whole and the model never merges.
    added: Vec<bool>,
    /// Added tokens a copy of which can overlap itself (`｜DSML｜`).
    self_overlapping: Vec<String>,
    eos: Vec<u32>,
    sha256: String,
    /// The ordinary tokens' ids in the order of their bytes.
    by_bytes: Vec<u32>,
    /// The added tokens that place a prompt's runs.
    marks: MarksOf,
}

impl Codec for Tokenizer {
    type Prompt = Prompt;

    fn pieces(&self, prompt: &Prompt) -> Result<Pieces, ChatError> {
        let encoder = self.ids.as_ref().ok_or_else(unpinned)?;
        let mut pieces = Vec::new();
        encoder.split_added(self, prompt.text(), prompt.data_spans(), |piece| {
            pieces.push(piece);
            Ok(true)
        })?;
        Ok(Pieces(pieces))
    }

    fn encode_run(&self, prompt: &Prompt, range: Range<usize>) -> Result<Vec<u32>, ChatError> {
        let encoder = self.ids.as_ref().ok_or_else(unpinned)?;
        encoder.encode_run(self, &prompt.text()[range])
    }

    fn ordinary_token(&self, bytes: &[u8]) -> Option<u32> {
        let at = self
            .by_bytes
            .binary_search_by_key(&bytes, |id| &self.token_bytes[*id as usize])
            .ok()?;
        Some(self.by_bytes[at])
    }

    fn token(&self, id: u32) -> Option<(&[u8], bool)> {
        Some((self.token_bytes(id)?, self.is_added(id)))
    }

    fn text(prompt: &Prompt) -> &str {
        prompt.text()
    }

    fn unfinished(prompt: &Prompt) -> Option<usize> {
        prompt.raw().map(|raw| raw.start)
    }

    fn marks(&self) -> &MarksOf {
        &self.marks
    }
}

/// Only a pinned tokenizer replays tokens; a synthetic test one does not.
fn unpinned() -> ChatError {
    ChatError::InvalidArtifact("tokenizer.json: not one that replays tokens".into())
}

impl std::fmt::Debug for Tokenizer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Tokenizer")
            .field("sha256", &self.sha256)
            .field("vocab_size", &self.token_bytes.len())
            .field("eos", &self.eos)
            .finish_non_exhaustive()
    }
}

impl Tokenizer {
    /// Loads the tokenizer of a model in `format` from its model directory:
    /// `tokenizer.json` and the file its end-of-sequence ids are read from
    /// ([`ChatFormat::eos_config_file`]).
    pub fn for_format_from_model_dir(
        format: ChatFormat,
        dir: &Path,
    ) -> Result<Tokenizer, ChatError> {
        let read = |name: &str| {
            let path = dir.join(name);
            std::fs::read(&path).map_err(|e| ChatError::Io {
                path: path.display().to_string(),
                message: e.to_string(),
            })
        };
        let tokenizer_json = read(TOKENIZER_FILE)?;
        let eos_config = read(format.eos_config_file())?;
        Tokenizer::for_format(format, &tokenizer_json, &eos_config)
    }

    /// Builds the tokenizer of a model in `format` from file contents: its
    /// `tokenizer.json`, which must match a hash pinned for that format, and
    /// the contents of [`ChatFormat::eos_config_file`].
    pub fn for_format(
        format: ChatFormat,
        tokenizer_json: &[u8],
        eos_config_json: &[u8],
    ) -> Result<Tokenizer, ChatError> {
        let sha256 = sha256_hex(tokenizer_json);
        if !format.pinned_tokenizer_sha256().contains(&sha256.as_str()) {
            return Err(ChatError::UnpinnedArtifact {
                what: "tokenizer.json",
                sha256,
            });
        }
        match format {
            ChatFormat::Qwen3_5 => {
                // The checkpoint's `config.json` names `<|endoftext|>`; the template
                // ends every turn with `<|im_end|>`, which the tokenizer's own config
                // names as its end of sequence and serving stacks stop on.
                let config = parse_eos_at(eos_config_json, CONFIG_FILE, &["text_config"])?;
                let mut t = Tokenizer::build(tokenizer_json, config, CONFIG_FILE, sha256, true)?;
                let turn_end = t
                    .inner
                    .token_to_id(QWEN_TURN_END)
                    .filter(|&id| t.is_special(id))
                    .ok_or_else(|| {
                        ChatError::InvalidArtifact(format!(
                            "tokenizer.json: no special {QWEN_TURN_END} token"
                        ))
                    })?;
                if !t.eos.contains(&turn_end) {
                    t.eos.insert(0, turn_end);
                }
                Ok(t)
            }
            _ => {
                let file = format.eos_config_file();
                let eos = parse_eos_at(eos_config_json, file, &[])?;
                Tokenizer::build(tokenizer_json, eos, file, sha256, true)
            }
        }
    }

    /// A tokenizer without the pin, its end-of-sequence ids read from a
    /// generation config, for synthetic test tokenizers.
    #[cfg(test)]
    pub(crate) fn from_unpinned_bytes(
        tokenizer_json: &[u8],
        generation_config_json: &[u8],
    ) -> Result<Tokenizer, ChatError> {
        let sha256 = sha256_hex(tokenizer_json);
        let eos = parse_eos_at(generation_config_json, GENERATION_CONFIG_FILE, &[])?;
        Tokenizer::build(tokenizer_json, eos, GENERATION_CONFIG_FILE, sha256, false)
    }

    /// The tokenizer of `tokenizer_json` with end-of-sequence ids `eos`, read from
    /// `eos_file`.
    fn build(
        tokenizer_json: &[u8],
        eos: Vec<u32>,
        eos_file: &str,
        sha256: String,
        pinned: bool,
    ) -> Result<Tokenizer, ChatError> {
        let ids = pinned
            .then(|| ids::IdsEncoder::new(tokenizer_json))
            .transpose()?;
        let mut inner = tokenizers::Tokenizer::from_bytes(tokenizer_json)
            .map_err(|e| ChatError::InvalidArtifact(format!("tokenizer.json: {e}")))?;
        without_word_cache(&mut inner);

        let char_bytes = byte_level_decoder_table();
        let vocab = inner.get_vocab(true);
        let size = vocab.values().copied().max().map_or(0, |m| m as usize + 1);
        let mut token_bytes: Vec<Box<[u8]>> = Vec::with_capacity(size);
        for id in 0..size as u32 {
            // `id_to_token` consults the added vocabulary first, exactly as
            // `Tokenizer::decode` does. The ids must be dense: `vocab_size` is the
            // sampleable vocabulary the engine is configured with, so a hole would be
            // an id the model may emit that has no token.
            let token = inner.id_to_token(id).ok_or_else(|| {
                ChatError::InvalidArtifact(format!("tokenizer.json: id {id} has no token"))
            })?;
            token_bytes.push(byte_level_token_bytes(&token, &char_bytes).into());
        }
        let mut special = vec![false; size];
        let mut added = vec![false; size];
        let decoder = inner.get_added_tokens_decoder();
        // Matching a `normalized` token against normalized text is a plain
        // literal match only when normalization changes nothing.
        let identity_normalizer = normalizer_is_identity(tokenizer_json)?;
        for (id, token) in &decoder {
            // `encode_prompt` reads an added token's span in the text off its
            // offsets, which is the token's own text only for a plain literal match.
            if token.single_word
                || token.lstrip
                || token.rstrip
                || (token.normalized && !identity_normalizer)
            {
                return Err(ChatError::InvalidArtifact(format!(
                    "tokenizer.json: added token {:?} is not matched as plain text",
                    token.content
                )));
            }
            if (*id as usize) < size {
                added[*id as usize] = true;
                special[*id as usize] = token.special;
            }
        }
        // No added token may contain or overlap another: leaving one unmatched
        // then never uncovers a different match. A token that can only overlap a
        // second copy of itself is accepted, and `encode_with_data` refuses the
        // text where a copy left unmatched hides one the template wrote.
        let overlaps = Overlaps::of(decoder.values().map(|token| token.content.as_str()));
        if let Some((a, b)) = overlaps.distinct {
            return Err(ChatError::InvalidArtifact(format!(
                "tokenizer.json: added tokens {a:?} and {b:?} overlap"
            )));
        }
        let self_overlapping = overlaps.own.into_iter().map(str::to_string).collect();
        for &id in &eos {
            if id as usize >= size {
                return Err(ChatError::InvalidArtifact(format!(
                    "{eos_file}: eos id {id} is outside the vocabulary"
                )));
            }
        }
        let mut by_bytes: Vec<u32> = (0..size as u32).filter(|id| !added[*id as usize]).collect();
        by_bytes.sort_unstable_by_key(|id| &token_bytes[*id as usize]);
        let marks = MarksOf(Marks::of(|name| {
            inner
                .token_to_id(name)
                .filter(|id| added.get(*id as usize) == Some(&true))
        }));
        Ok(Tokenizer {
            inner,
            ids,
            token_bytes,
            special,
            added,
            self_overlapping,
            eos,
            sha256,
            by_bytes,
            marks,
        })
    }

    /// The `tokenizers` tokenizer itself.
    pub(crate) fn backend(&self) -> &tokenizers::Tokenizer {
        &self.inner
    }

    /// Hex SHA-256 of the loaded `tokenizer.json`.
    pub fn sha256(&self) -> &str {
        &self.sha256
    }

    /// Encodes text as `tokenizers` does: added tokens (`<|im_start|>`,
    /// `<think>`, `<tool_call>`, …) appearing anywhere in it are matched as
    /// single tokens; no BOS or other special tokens are inserted. A prompt is
    /// encoded with [`Self::encode_prompt`], which keeps request data from
    /// spelling them.
    pub fn encode(&self, text: &str) -> Result<Vec<u32>, ChatError> {
        if let Some(encoder) = &self.ids {
            return encoder
                .encode(self, text, &[], usize::MAX, None)
                .map(|ids| ids.expect("unlimited encoding"));
        }
        self.inner
            .encode(text, false)
            .map(|encoding| encoding.get_ids().to_vec())
            .map_err(tokenization_failed)
    }

    /// Encodes a rendered prompt. **Only the template's own text spells an
    /// added token**: an occurrence that touches request data
    /// ([`Prompt::data_spans`]) is encoded as the ordinary text it is, exactly
    /// as if the vocabulary had no such added token there. The ids are those of
    /// [`Self::encode`] on the prompt's text whenever no occurrence touches
    /// data.
    pub fn encode_prompt(&self, prompt: &Prompt) -> Result<Vec<u32>, ChatError> {
        self.encode_with_data(prompt.text(), prompt.data_spans())
    }

    /// Encodes exactly as [`Self::encode_prompt`], returning `None` as soon as
    /// the prompt is known to require at least `limit` IDs. The caller reserves
    /// one context position for generation by passing the model's window.
    pub fn encode_prompt_with_limit(
        &self,
        prompt: &Prompt,
        limit: usize,
    ) -> Result<Option<Vec<u32>>, ChatError> {
        self.encode_prompt_as_sampled(prompt, &[], limit)
    }

    /// [`Self::encode_prompt_with_limit`], the texts of each of the prompt's assistant
    /// messages encoded as they were sampled where `turns` has their lengths
    /// ([`crate::replay`]): one entry per assistant message, in order.
    pub fn encode_prompt_as_sampled(
        &self,
        prompt: &Prompt,
        turns: &[TurnLengths],
        limit: usize,
    ) -> Result<Option<Vec<u32>>, ChatError> {
        if let Some(encoder) = &self.ids {
            let given = Given::new(&self.marks.0, turns, prompt.raw());
            return encoder.encode(self, prompt.text(), prompt.data_spans(), limit, given);
        }
        self.encode_prompt(prompt)
            .map(|ids| (ids.len() < limit).then_some(ids))
    }

    /// [`Self::encode_prompt_with_limit`], the runs `lengths` has encoded as they were
    /// sampled ([`crate::replay`]).
    pub fn encode_runs_as_sampled(
        &self,
        prompt: &Prompt,
        lengths: &RunLengths,
        limit: usize,
    ) -> Result<Option<Vec<u32>>, ChatError> {
        let encoder = self.ids.as_ref().ok_or_else(unpinned)?;
        let given = Given::of_runs(lengths, prompt.raw());
        encoder.encode(self, prompt.text(), prompt.data_spans(), limit, given)
    }

    /// [`Self::encode_prompt`] over text and its data spans (ascending and
    /// disjoint).
    pub(crate) fn encode_with_data(
        &self,
        text: &str,
        data: &[Range<usize>],
    ) -> Result<Vec<u32>, ChatError> {
        if let Some(encoder) = &self.ids {
            return encoder
                .encode(self, text, data, usize::MAX, None)
                .map(|ids| ids.expect("unlimited encoding"));
        }
        self.encode_with_data_reference(text, data)
    }

    fn encode_with_data_reference(
        &self,
        text: &str,
        data: &[Range<usize>],
    ) -> Result<Vec<u32>, ChatError> {
        let encoding = self
            .inner
            .encode(text, false)
            .map_err(tokenization_failed)?;
        let ids = encoding.get_ids();
        let offsets = encoding.get_offsets();
        // Added-token matches split the text into pieces encoded independently
        // of one another. A piece holding a match that touches data is encoded
        // again without any; the other pieces keep their ids.
        let mut out = Vec::with_capacity(ids.len());
        let (mut piece_token, mut piece_byte, mut unmatch) = (0, 0, false);
        let flush = |out: &mut Vec<u32>, tokens: Range<usize>, bytes: Range<usize>, plain| {
            if plain {
                self.refuse_hidden_token(text, bytes.clone(), data)?;
                out.extend(self.encode_plain(&text[bytes])?);
            } else {
                out.extend_from_slice(&ids[tokens]);
            }
            Ok::<(), ChatError>(())
        };
        for (k, (&id, &(start, end))) in ids.iter().zip(offsets).enumerate() {
            if !self.is_added(id) {
                continue;
            }
            if text.as_bytes().get(start..end) != self.token_bytes(id) || start < piece_byte {
                return Err(ChatError::InvalidInput(
                    "tokenization failed: an added token is not where it was matched".into(),
                ));
            }
            let at = data.partition_point(|span| span.end <= start);
            if data.get(at).is_some_and(|span| span.start < end) {
                unmatch = true;
                continue;
            }
            flush(&mut out, piece_token..k, piece_byte..start, unmatch)?;
            out.push(id);
            (piece_token, piece_byte, unmatch) = (k + 1, end, false);
        }
        flush(
            &mut out,
            piece_token..ids.len(),
            piece_byte..text.len(),
            unmatch,
        )?;
        Ok(out)
    }

    /// Refuses a piece about to be encoded with no added-token matching when it
    /// holds a self-overlapping added token entirely in the template's own
    /// text: a copy that touches request data was matched in its place, and
    /// leaving that one unmatched would lose the template's.
    fn refuse_hidden_token(
        &self,
        text: &str,
        piece: Range<usize>,
        data: &[Range<usize>],
    ) -> Result<(), ChatError> {
        for token in &self.self_overlapping {
            let first = token.chars().next().map_or(1, char::len_utf8);
            // Every occurrence, overlapping ones included.
            let mut from = piece.start;
            while let Some(at) = text[from..piece.end].find(token.as_str()) {
                let (start, end) = (from + at, from + at + token.len());
                let next = data.partition_point(|span| span.end <= start);
                if data.get(next).is_none_or(|span| span.start >= end) {
                    return Err(ChatError::InvalidInput(format!(
                        "request text overlaps the prompt's own {token:?}"
                    )));
                }
                from = start + first;
            }
        }
        Ok(())
    }

    /// Encodes text with no added-token matching: normalizer, pre-tokenizer
    /// and model, as `tokenizers` runs them on the text between two matches.
    fn encode_plain(&self, text: &str) -> Result<Vec<u32>, ChatError> {
        let mut pieces = PreTokenizedString::from(text);
        if let Some(normalizer) = self.inner.get_normalizer() {
            pieces
                .normalize(|text| normalizer.normalize(text))
                .map_err(tokenization_failed)?;
        }
        if let Some(pre_tokenizer) = self.inner.get_pre_tokenizer() {
            pre_tokenizer
                .pre_tokenize(&mut pieces)
                .map_err(tokenization_failed)?;
        }
        let model = self.inner.get_model();
        pieces
            .tokenize(|text| model.tokenize(text.get()))
            .map_err(tokenization_failed)?;
        let encoding = pieces
            .into_encoding(None, 0, OffsetType::Byte)
            .map_err(tokenization_failed)?;
        Ok(encoding.get_ids().to_vec())
    }

    /// Decodes a complete sequence, identical to `tokenizers`'
    /// `decode(ids, skip_special_tokens)` for ids the tokenizer defines. An id it does
    /// not define is an error ([`ChatError::UnknownToken`]), where `tokenizers` would
    /// silently drop it.
    pub fn decode(&self, ids: &[u32], skip_special_tokens: bool) -> Result<String, ChatError> {
        let mut detok = Detokenizer::new(skip_special_tokens);
        let mut out = String::new();
        for &id in ids {
            out.push_str(&detok.push(self, id)?);
        }
        out.push_str(&detok.finish());
        Ok(out)
    }

    /// The bytes token `id` contributes to decoded text, or `None` for an id the
    /// tokenizer does not define (`id >= vocab_size()`): a padded logit row has no
    /// bytes, and must not be mistaken for a token that decodes to nothing.
    pub fn token_bytes(&self, id: u32) -> Option<&[u8]> {
        self.token_bytes.get(id as usize).map(|b| &**b)
    }

    /// Whether `id` is an added token (special or not): one the tokenizer matches
    /// whole in text, outside the model's vocabulary.
    pub fn is_added(&self, id: u32) -> bool {
        self.added.get(id as usize).copied().unwrap_or(false)
    }

    /// Whether `id` is an added token flagged special.
    pub fn is_special(&self, id: u32) -> bool {
        self.special.get(id as usize).copied().unwrap_or(false)
    }

    /// End-of-sequence ids from `generation_config.json`.
    pub fn eos_token_ids(&self) -> &[u32] {
        &self.eos
    }

    /// Whether `id` ends generation.
    pub fn is_eos(&self, id: u32) -> bool {
        self.eos.contains(&id)
    }

    /// The id of a token string (vocabulary or added token).
    pub fn token_to_id(&self, token: &str) -> Option<u32> {
        self.inner.token_to_id(token)
    }

    /// The number of token ids, `0..vocab_size()`, every one of them defined (base
    /// vocabulary plus added tokens; 151,675 for MiMo-V2.6). This is the sampleable
    /// vocabulary the engine must be configured with (`ModelSpec::sampleable_vocab_size`):
    /// the model's head is padded past it, and those rows are not tokens.
    pub fn vocab_size(&self) -> usize {
        self.token_bytes.len()
    }
}

/// Which of a set of tokens, matched as literal text, can touch one another's text.
struct Overlaps<'a> {
    /// Tokens whose end is also their beginning, so that two copies can overlap.
    own: Vec<&'a str>,
    /// Two tokens of which one contains the other, or begins as the other ends.
    distinct: Option<(&'a str, &'a str)>,
}

impl<'a> Overlaps<'a> {
    /// In time that follows the tokens' number, not its square: a tokenizer may
    /// reserve thousands.
    fn of(tokens: impl Iterator<Item = &'a str>) -> Overlaps<'a> {
        let mut sorted: Vec<&str> = tokens.collect();
        sorted.sort_unstable();
        let beginning_with = |text: &'a str| {
            let from = sorted.partition_point(|token| *token < text);
            sorted[from..]
                .iter()
                .copied()
                .take_while(move |token| token.starts_with(text))
        };
        let (mut own, mut distinct) = (Vec::new(), None);
        for &a in &sorted {
            for (start, _) in a.char_indices() {
                for b in beginning_with(&a[start..]) {
                    if a != b {
                        distinct = Some((a, b));
                    } else if start > 0 {
                        own.push(a);
                    }
                }
                let ends = a[start..]
                    .char_indices()
                    .map(|(at, c)| start + at + c.len_utf8());
                for end in ends.filter(|&end| end - start < a.len()) {
                    if let Ok(b) = sorted.binary_search(&&a[start..end]) {
                        distinct = Some((a, sorted[b]));
                    }
                }
            }
        }
        own.dedup();
        Overlaps { own, distinct }
    }
}

/// Whether the tokenizer's normalizer leaves every text unchanged: absent, or
/// an empty sequence.
fn normalizer_is_identity(tokenizer_json: &[u8]) -> Result<bool, ChatError> {
    let tokenizer: serde_json::Value = serde_json::from_slice(tokenizer_json)
        .map_err(|e| ChatError::InvalidArtifact(format!("tokenizer.json: {e}")))?;
    Ok(match tokenizer.get("normalizer") {
        None | Some(serde_json::Value::Null) => true,
        Some(normalizer) => {
            normalizer.get("type").and_then(|t| t.as_str()) == Some("Sequence")
                && normalizer
                    .get("normalizers")
                    .and_then(|n| n.as_array())
                    .is_some_and(|n| n.is_empty())
        }
    })
}

/// The tokenizer's model with no word cache. `tokenizers`' BPE (and Unigram) model
/// caches, per thread, every word it has merged, keyed by the word's text and never freed:
/// across requests that is every word of every past prompt, live in memory between them,
/// where no zeroing of freed memory reaches it (a cleared cache keeps its entries
/// unreachable but in place). With capacity 0 nothing is ever inserted: a word is merged
/// again each time it is encoded, and what the encoding allocated is freed with its result
/// (`tests/tokenizer_memory.rs`). The model is replaced by a clone, whose cache is a fresh
/// one with nothing in it, resized to 0 before any word is encoded.
fn without_word_cache(inner: &mut tokenizers::Tokenizer) {
    let mut model = inner.get_model().clone();
    model.resize_cache(0);
    inner.with_model(model);
}

fn tokenization_failed(e: impl std::fmt::Display) -> ChatError {
    ChatError::InvalidInput(format!("tokenization failed: {e}"))
}

/// The `eos_token_id` of `file` (its contents `json`), under the members `path`.
pub(crate) fn parse_eos_at(json: &[u8], file: &str, path: &[&str]) -> Result<Vec<u32>, ChatError> {
    let invalid = |m: &str| ChatError::InvalidArtifact(format!("{file}: {m}"));
    let mut config: serde_json::Value =
        serde_json::from_slice(json).map_err(|e| invalid(&e.to_string()))?;
    for member in path {
        config = config
            .get_mut(*member)
            .map(serde_json::Value::take)
            .ok_or_else(|| invalid(&format!("missing {member}")))?;
    }
    let as_id = |v: &serde_json::Value| {
        v.as_u64()
            .and_then(|n| u32::try_from(n).ok())
            .ok_or_else(|| invalid("eos_token_id entries must be token ids"))
    };
    match config.get("eos_token_id") {
        Some(serde_json::Value::Array(ids)) if !ids.is_empty() => ids.iter().map(as_id).collect(),
        Some(v @ serde_json::Value::Number(_)) => Ok(vec![as_id(v)?]),
        _ => Err(invalid("missing eos_token_id")),
    }
}

/// The GPT-2 byte-level alphabet, inverted: each printable stand-in character
/// maps back to its byte.
fn byte_level_decoder_table() -> HashMap<char, u8> {
    let mut printable: Vec<u32> = ('!' as u32..='~' as u32).collect();
    printable.extend('¡' as u32..='¬' as u32);
    printable.extend('®' as u32..='ÿ' as u32);
    let mut table = HashMap::with_capacity(256);
    let mut extra = 0;
    for byte in 0..=255u32 {
        let c = if printable.contains(&byte) {
            byte
        } else {
            extra += 1;
            255 + extra
        };
        table.insert(char::from_u32(c).expect("valid char"), byte as u8);
    }
    table
}

/// `tokenizers`' byte-level decoder rule for one token: map every character
/// through the alphabet, or, if any character is outside it, take the token's
/// own UTF-8 bytes.
fn byte_level_token_bytes(token: &str, table: &HashMap<char, u8>) -> Vec<u8> {
    token
        .chars()
        .map(|c| table.get(&c).copied())
        .collect::<Option<Vec<u8>>>()
        .unwrap_or_else(|| token.as_bytes().to_vec())
}

/// Incremental, UTF-8-safe detokenizer.
///
/// Bytes that do not yet form a complete character are held back until the
/// next token completes them. Invalid sequences become U+FFFD using the same
/// maximal-subpart rule as `String::from_utf8_lossy` (which `tokenizers`
/// applies to whole sequences), so the concatenated output is independent of
/// how the ids were split into calls.
///
/// Whether any replacement was made is kept ([`Self::is_lossy`]): a U+FFFD the
/// bytes spell validly is text, one standing for invalid bytes is not, and the
/// output alone cannot tell them apart.
#[derive(Clone, Debug, Default)]
pub struct Detokenizer {
    pending: Vec<u8>,
    skip_special_tokens: bool,
    lossy: bool,
}

impl Detokenizer {
    pub fn new(skip_special_tokens: bool) -> Detokenizer {
        Detokenizer {
            pending: Vec::new(),
            skip_special_tokens,
            lossy: false,
        }
    }

    pub(crate) fn skips(&self, tokenizer: &Tokenizer, id: u32) -> bool {
        self.skip_special_tokens && tokenizer.is_special(id)
    }

    /// Feeds one token and returns the text it completes (possibly empty). An id the
    /// tokenizer does not define is refused, leaving the detokenizer unchanged.
    pub fn push(&mut self, tokenizer: &Tokenizer, id: u32) -> Result<String, ChatError> {
        let bytes = tokenizer
            .token_bytes(id)
            .ok_or(ChatError::UnknownToken(id))?;
        if self.skips(tokenizer, id) {
            return Ok(String::new());
        }
        Ok(self.push_bytes(bytes))
    }

    /// Feeds raw bytes and returns the text they complete.
    pub fn push_bytes(&mut self, bytes: &[u8]) -> String {
        self.pending.extend_from_slice(bytes);
        let mut out = String::new();
        let mut consumed = 0;
        loop {
            match std::str::from_utf8(&self.pending[consumed..]) {
                Ok(valid) => {
                    out.push_str(valid);
                    consumed = self.pending.len();
                    break;
                }
                Err(e) => {
                    let valid_end = consumed + e.valid_up_to();
                    out.push_str(
                        std::str::from_utf8(&self.pending[consumed..valid_end])
                            .expect("prefix validated"),
                    );
                    match e.error_len() {
                        Some(bad) => {
                            out.push(char::REPLACEMENT_CHARACTER);
                            self.lossy = true;
                            consumed = valid_end + bad;
                        }
                        None => {
                            // An incomplete but so-far-valid sequence: wait.
                            consumed = valid_end;
                            break;
                        }
                    }
                }
            }
        }
        self.pending.drain(..consumed);
        out
    }

    /// Ends the stream: held-back bytes that never completed a character
    /// become U+FFFD.
    pub fn finish(&mut self) -> String {
        self.lossy |= !self.pending.is_empty();
        let out = String::from_utf8_lossy(&self.pending).into_owned();
        self.pending.clear();
        out
    }

    /// Whether any bytes fed so far were not valid UTF-8 and became U+FFFD, here
    /// or at [`Self::finish`]: the text given out is then not the bytes the
    /// tokens spell. Once true it stays true. Bytes still held back waiting for a
    /// character to complete do not count until a later byte or the finish shows
    /// them invalid, so the flag, like the text, does not depend on how the bytes
    /// were split into calls.
    pub fn is_lossy(&self) -> bool {
        self.lossy
    }

    /// Number of bytes currently held back (at most 3).
    pub fn pending_len(&self) -> usize {
        self.pending.len()
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use proptest::prelude::*;

    /// A miniature byte-level BPE tokenizer with MiMo's pre-tokenizer,
    /// decoder, and added tokens, built in memory.
    pub(crate) fn synthetic_tokenizer_json() -> String {
        let table = byte_level_decoder_table();
        let mut by_byte: Vec<(u8, char)> = table.iter().map(|(c, b)| (*b, *c)).collect();
        by_byte.sort();
        let mut vocab = serde_json::Map::new();
        for (byte, c) in &by_byte {
            vocab.insert(c.to_string(), (*byte as u64).into());
        }
        // Merges producing multi-byte tokens, including one that ends inside
        // a UTF-8 sequence ("ä½" = the first two bytes of 你).
        let merges = [("h", "e"), ("he", "l"), ("ä", "½"), ("Ġ", "w")];
        let mut next = 256u64;
        let mut merge_list = Vec::new();
        for (a, b) in merges {
            vocab.insert(format!("{a}{b}"), next.into());
            merge_list.push(serde_json::json!([a, b]));
            next += 1;
        }
        let added = [
            ("<|endoftext|>", true),
            ("<|im_start|>", true),
            ("<|im_end|>", true),
            ("<think>", false),
            ("</think>", false),
            ("<tool_call>", false),
            ("</tool_call>", false),
        ];
        let added_tokens: Vec<_> = added
            .iter()
            .enumerate()
            .map(|(i, (content, special))| {
                serde_json::json!({
                    "id": next + i as u64, "content": content, "single_word": false,
                    "lstrip": false, "rstrip": false, "normalized": false, "special": special
                })
            })
            .collect();
        let byte_level = serde_json::json!({
            "type": "ByteLevel", "add_prefix_space": false, "trim_offsets": false, "use_regex": false
        });
        serde_json::json!({
            "version": "1.0",
            "truncation": null,
            "padding": null,
            "added_tokens": added_tokens,
            "normalizer": {"type": "NFC"},
            "pre_tokenizer": {"type": "Sequence", "pretokenizers": [
                {"type": "Split", "pattern": {"Regex": "(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+"}, "behavior": "Isolated", "invert": false},
                byte_level.clone()
            ]},
            "post_processor": byte_level.clone(),
            "decoder": byte_level,
            "model": {
                "type": "BPE", "dropout": null, "unk_token": null, "continuing_subword_prefix": "",
                "end_of_word_suffix": "", "fuse_unk": false, "byte_fallback": false,
                "ignore_merges": false, "vocab": vocab, "merges": merge_list
            }
        })
        .to_string()
    }

    pub(crate) fn synthetic() -> Tokenizer {
        Tokenizer::from_unpinned_bytes(
            synthetic_tokenizer_json().as_bytes(),
            br#"{"eos_token_id": [260, 262]}"#,
        )
        .unwrap()
    }

    #[test]
    fn rejects_unpinned_tokenizer() {
        let err = Tokenizer::for_format(
            ChatFormat::MimoV2_6,
            synthetic_tokenizer_json().as_bytes(),
            b"{}",
        );
        assert!(matches!(err, Err(ChatError::UnpinnedArtifact { .. })));
    }

    /// Ids past the vocabulary (a padded logit row) are refused, never decoded as
    /// nothing, and the detokenizer is left as it was.
    #[test]
    fn out_of_vocabulary_ids_are_refused() {
        let t = synthetic();
        let past = t.vocab_size() as u32;
        assert_eq!(t.token_bytes(past), None);
        assert_eq!(
            t.token_bytes(past - 1).map(<[u8]>::len).map(|n| n > 0),
            Some(true)
        );
        assert_eq!(
            t.decode(&[0, past], false),
            Err(ChatError::UnknownToken(past))
        );
        let mut detok = Detokenizer::new(false);
        // The first two bytes of 你, held back as an incomplete character.
        let partial = t.token_to_id("ä½").unwrap();
        assert_eq!(detok.push(&t, partial).unwrap(), "");
        assert_eq!(detok.pending_len(), 2);
        assert_eq!(detok.push(&t, past), Err(ChatError::UnknownToken(past)));
        assert_eq!(
            detok.push(&t, past + 1000),
            Err(ChatError::UnknownToken(past + 1000))
        );
        assert_eq!(detok.pending_len(), 2);
    }

    #[test]
    fn eos_from_generation_config() {
        let t = synthetic();
        assert_eq!(t.eos_token_ids(), &[260, 262]);
        assert!(t.is_eos(262));
        assert!(!t.is_eos(263));
    }

    #[test]
    fn decode_matches_tokenizers_for_every_single_token() {
        let t = synthetic();
        for id in 0..t.vocab_size() as u32 {
            for skip in [false, true] {
                assert_eq!(
                    t.decode(&[id], skip).unwrap(),
                    t.inner.decode(&[id], skip).unwrap(),
                    "id {id} skip {skip}"
                );
            }
        }
    }

    #[test]
    fn encode_round_trips_through_added_tokens() {
        let t = synthetic();
        let text = "<|im_start|>assistant\n<think>你好 hello</think><tool_call>😀<|im_end|>";
        let ids = t.encode(text).unwrap();
        assert!(ids.contains(&t.token_to_id("<think>").unwrap()));
        assert_eq!(t.decode(&ids, false).unwrap(), text);
        assert_eq!(
            t.decode(&ids, true).unwrap(),
            "assistant\n<think>你好 hello</think><tool_call>😀"
        );
    }

    /// The added tokens of [`synthetic`].
    const ADDED: [&str; 7] = [
        "<|endoftext|>",
        "<|im_start|>",
        "<|im_end|>",
        "<think>",
        "</think>",
        "<tool_call>",
        "</tool_call>",
    ];

    /// `encode_with_data` by its definition: scan for added tokens, keep the
    /// ones clear of every data span, and encode the text between them plainly.
    fn encode_with_data_by_definition(
        t: &Tokenizer,
        text: &str,
        data: &[Range<usize>],
    ) -> Vec<u32> {
        let mut out = Vec::new();
        let (mut piece, mut at) = (0, 0);
        while at < text.len() {
            let Some(token) = ADDED.iter().find(|token| text[at..].starts_with(**token)) else {
                at += text[at..].chars().next().unwrap().len_utf8();
                continue;
            };
            let end = at + token.len();
            if !data.iter().any(|span| span.start < end && at < span.end) {
                out.extend(t.encode_plain(&text[piece..at]).unwrap());
                out.push(t.token_to_id(token).unwrap());
                piece = end;
            }
            at = end;
        }
        out.extend(t.encode_plain(&text[piece..]).unwrap());
        out
    }

    #[test]
    fn data_spelling_an_added_token_is_ordinary_text() {
        let t = synthetic();
        let text = "<|im_start|>hel<|im_end|>lo<think>";
        let im_end = t.token_to_id("<|im_end|>").unwrap();
        assert!(t.encode(text).unwrap().contains(&im_end));
        // The data is `hel<|im_end|>lo`.
        let ids = t
            .encode_with_data(text, std::slice::from_ref(&(12..27)))
            .unwrap();
        assert!(!ids.contains(&im_end));
        assert_eq!(t.decode(&ids, false).unwrap(), text);
        assert_eq!(
            ids.iter().filter(|&&id| t.is_added(id)).count(),
            2,
            "the tokens outside the data stay"
        );
        // One byte of data inside a token is enough, at either end.
        for data in [12..16, 24..27, 24..25] {
            let ids = t.encode_with_data(text, std::slice::from_ref(&data));
            assert!(!ids.unwrap().contains(&im_end));
        }
        // Data beside it is not.
        for data in [12..15, 25..27] {
            let ids = t.encode_with_data(text, std::slice::from_ref(&data));
            assert!(ids.unwrap().contains(&im_end));
        }
    }

    #[test]
    fn overlapping_added_tokens_are_refused() {
        for (a, b) in [("<a>", "<a><b>"), ("<a|", "|b>"), ("<aa", "aa>")] {
            let mut json: serde_json::Value =
                serde_json::from_str(&synthetic_tokenizer_json()).unwrap();
            let added = json["added_tokens"].as_array_mut().unwrap();
            added[5]["content"] = a.into();
            added[6]["content"] = b.into();
            let built = Tokenizer::from_unpinned_bytes(
                json.to_string().as_bytes(),
                br#"{"eos_token_id": [260]}"#,
            );
            assert!(
                matches!(&built, Err(ChatError::InvalidArtifact(m)) if m.contains("overlap")),
                "{a} {b}: {built:?}"
            );
        }
        let mut json: serde_json::Value =
            serde_json::from_str(&synthetic_tokenizer_json()).unwrap();
        json["added_tokens"][3]["rstrip"] = true.into();
        let built = Tokenizer::from_unpinned_bytes(
            json.to_string().as_bytes(),
            br#"{"eos_token_id": [260]}"#,
        );
        assert!(matches!(built, Err(ChatError::InvalidArtifact(_))));
    }

    /// Text assembled from pieces that merge, normalize, split characters and
    /// spell added tokens whole and in part.
    fn prompt_like_text() -> impl Strategy<Value = String> {
        let piece = prop_oneof![
            proptest::sample::select(ADDED.to_vec()).prop_map(str::to_string),
            proptest::sample::select(vec![
                "he", "l", "hel", " w", "w", " ", "\n", "\n\n", "你", "e\u{301}", "<", ">", "|",
                "</", "<|", "think", "im_end", "'s", "1", "=",
            ])
            .prop_map(str::to_string),
        ];
        proptest::collection::vec(piece, 0..24).prop_map(|pieces| pieces.concat())
    }

    /// Ascending, disjoint spans of `text` on character boundaries.
    fn spans_of(text: &str, cuts: &[usize]) -> Vec<Range<usize>> {
        let bounds: Vec<usize> = text
            .char_indices()
            .map(|(i, _)| i)
            .chain([text.len()])
            .collect();
        let mut cuts: Vec<usize> = cuts.iter().map(|c| bounds[c % bounds.len()]).collect();
        cuts.sort_unstable();
        cuts.dedup();
        cuts.as_chunks::<2>().0.iter().map(|&[a, b]| a..b).collect()
    }

    proptest! {
        #[test]
        fn encoding_with_data_follows_its_definition(
            text in prompt_like_text(),
            cuts in proptest::collection::vec(any::<usize>(), 0..8),
        ) {
            let t = synthetic();
            let data = spans_of(&text, &cuts);
            let ids = t.encode_with_data(&text, &data).unwrap();
            prop_assert_eq!(&ids, &encode_with_data_by_definition(&t, &text, &data));
            // No data: `tokenizers`' own encoding, which a span covering the
            // whole text strips of every added token.
            prop_assert_eq!(t.encode_with_data(&text, &[]).unwrap(), t.encode(&text).unwrap());
            let all = t.encode_with_data(&text, std::slice::from_ref(&(0..text.len()))).unwrap();
            prop_assert!(all.iter().all(|&id| !t.is_added(id)));
            prop_assert_eq!(all, t.encode_plain(&text).unwrap());
        }

        #[test]
        fn plain_encoding_is_the_tokenizers_own_where_nothing_is_added(text in prompt_like_text()) {
            let t = synthetic();
            // Without `<`, nothing in the text is an added token.
            let text = text.replace('<', "(");
            prop_assert_eq!(t.encode_plain(&text).unwrap(), t.encode(&text).unwrap());
        }

        #[test]
        fn streaming_decode_equals_whole_decode(ids in proptest::collection::vec(0u32..270, 0..64), skip: bool) {
            let t = synthetic();
            let mut detok = Detokenizer::new(skip);
            let mut streamed = String::new();
            let mut bytes = Vec::new();
            for &id in &ids {
                // An id past the vocabulary is refused and leaves the stream as it
                // was (`tokenizers` drops such ids, so the comparison still holds).
                let Ok(piece) = detok.push(&t, id) else {
                    prop_assert!(id as usize >= t.vocab_size());
                    continue;
                };
                prop_assert!(!piece.is_empty() || detok.pending_len() <= 3);
                streamed.push_str(&piece);
                if !(skip && t.is_special(id)) {
                    bytes.extend_from_slice(t.token_bytes(id).unwrap());
                }
            }
            streamed.push_str(&detok.finish());
            prop_assert_eq!(&streamed, &t.inner.decode(&ids, skip).unwrap());
            // Lossy exactly when the bytes the text stands for (skipped special
            // tokens left out) are not UTF-8.
            prop_assert_eq!(detok.is_lossy(), std::str::from_utf8(&bytes).is_err());
        }

        #[test]
        fn utf8_stream_equals_lossy_whole(chunks in proptest::collection::vec(proptest::collection::vec(any::<u8>(), 0..6), 0..32)) {
            let mut detok = Detokenizer::new(false);
            let mut streamed = String::new();
            let mut all = Vec::new();
            for chunk in &chunks {
                streamed.push_str(&detok.push_bytes(chunk));
                all.extend_from_slice(chunk);
            }
            streamed.push_str(&detok.finish());
            prop_assert_eq!(streamed, String::from_utf8_lossy(&all).into_owned());
            prop_assert_eq!(detok.is_lossy(), std::str::from_utf8(&all).is_err());
        }

        /// The lossy flag over streams of valid characters (U+FFFD among them),
        /// lone and truncated sequences, and bytes never valid, cut anywhere:
        /// after every push it is whether the bytes so far hold a sequence already
        /// known invalid (a maximal subpart of `from_utf8_lossy`), so it does not
        /// depend on the cuts, never clears, and at the end is whether the whole
        /// stream is invalid. The text is the lossy decode of the whole.
        #[test]
        fn lossy_flag_is_split_invariant_and_sticky(
            pieces in proptest::collection::vec(0usize..UTF8_PIECES.len(), 0..24),
            cuts in proptest::collection::vec(0usize..8, 0..48),
        ) {
            let all: Vec<u8> = pieces.iter().flat_map(|&i| UTF8_PIECES[i].iter().copied()).collect();
            let mut detok = Detokenizer::new(false);
            let mut streamed = String::new();
            let (mut at, mut was_lossy) = (0, false);
            for len in cuts.iter().copied().chain(std::iter::once(all.len())) {
                let end = (at + len).min(all.len());
                streamed.push_str(&detok.push_bytes(&all[at..end]));
                at = end;
                let known_invalid = matches!(
                    std::str::from_utf8(&all[..at]),
                    Err(e) if e.error_len().is_some()
                );
                prop_assert_eq!(detok.is_lossy(), known_invalid, "after {} bytes", at);
                prop_assert!(detok.is_lossy() || !was_lossy, "the flag never clears");
                was_lossy = detok.is_lossy();
            }
            streamed.push_str(&detok.finish());
            prop_assert_eq!(&streamed, &String::from_utf8_lossy(&all).into_owned());
            prop_assert_eq!(detok.is_lossy(), std::str::from_utf8(&all).is_err());
        }
    }

    /// Byte pieces for [`lossy_flag_is_split_invariant_and_sticky`].
    const UTF8_PIECES: &[&[u8]] = &[
        b"a",
        b"<think>",
        "€".as_bytes(),
        "你".as_bytes(),
        "😀".as_bytes(),
        "\u{FFFD}".as_bytes(),
        &[0xE2, 0x82],
        &[0xE2],
        &[0x82],
        &[0xAC],
        &[0xF0, 0x9F],
        &[0xFF],
        &[0xC0, 0xAF],
        &[0xED, 0xA0, 0x80],
    ];

    /// Invalid UTF-8 in the middle of a stream marks it lossy for good, however
    /// much valid text follows; a U+FFFD the bytes spell validly does not, nor
    /// does a character still held back.
    #[test]
    fn invalid_utf8_mid_stream_is_lossy_for_good() {
        let mut detok = Detokenizer::new(false);
        assert_eq!(detok.push_bytes(&[0xEF, 0xBF]), "");
        assert_eq!(detok.push_bytes(&[0xBD]), "\u{FFFD}");
        assert!(!detok.is_lossy(), "a valid U+FFFD is text");
        assert_eq!(detok.push_bytes(&[0xE2, 0x82]), "");
        assert!(!detok.is_lossy(), "held back, not yet invalid");
        // `E2 82` is one maximal subpart: one replacement, then the `A`.
        assert_eq!(detok.push_bytes(b"A"), "\u{FFFD}A");
        assert!(detok.is_lossy());
        assert_eq!(detok.push_bytes("€ and more".as_bytes()), "€ and more");
        assert!(detok.is_lossy());
        assert_eq!(detok.finish(), "");
        assert!(detok.is_lossy());

        let mut detok = Detokenizer::new(false);
        assert_eq!(detok.push_bytes(b"ok"), "ok");
        assert_eq!(detok.push_bytes(&[0xF0, 0x9F]), "");
        assert!(!detok.is_lossy());
        assert_eq!(detok.finish(), "\u{FFFD}");
        assert!(detok.is_lossy(), "an incomplete final character");
    }

    /// A special token skipped between the bytes of one character leaves them
    /// joined, as `tokenizers` decodes the whole; written out, it splits them.
    #[test]
    fn a_skipped_special_token_inside_a_character_is_not_lossy() {
        let t = synthetic();
        let partial = t.token_to_id("ä½").unwrap();
        let rest = (0..t.vocab_size() as u32)
            .find(|&id| t.token_bytes(id) == Some(&"你".as_bytes()[2..]))
            .unwrap();
        let special = (0..t.vocab_size() as u32)
            .find(|&id| t.is_special(id))
            .unwrap();
        let ids = [partial, special, rest];
        for skip in [true, false] {
            let mut detok = Detokenizer::new(skip);
            let mut text = String::new();
            for id in ids {
                text.push_str(&detok.push(&t, id).unwrap());
            }
            text.push_str(&detok.finish());
            assert_eq!(text, t.inner.decode(&ids, skip).unwrap());
            assert_eq!(detok.is_lossy(), !skip, "skip {skip}: {text:?}");
        }
    }

    proptest! {
        /// Against its definition, over every pair.
        #[test]
        fn overlaps_are_the_ones_of_every_pair(
            tokens in prop::collection::btree_set("[ab\u{e9}]{1,5}", 0..6),
        ) {
            let (mut own, mut distinct) = (Vec::new(), false);
            for a in &tokens {
                for b in &tokens {
                    let overlaps = (1..a.len())
                        .any(|at| a.is_char_boundary(at) && b.starts_with(&a[at..]));
                    if a != b {
                        distinct |= overlaps || b.contains(a.as_str());
                    } else if overlaps {
                        own.push(a.as_str());
                    }
                }
            }
            let found = Overlaps::of(tokens.iter().map(String::as_str));
            prop_assert_eq!(found.own, own);
            prop_assert_eq!(found.distinct.is_some(), distinct);
        }
    }
}

/// Comparison against the reference Python tokenizer on the real MiMo
/// `tokenizer.json`. The pinned file is committed gzip-compressed under
/// `tests/fixtures/mimo/`; `EIDOLA_MIMO_MODEL_DIR` may name a model directory to
/// use instead. Either way the decompressed bytes must match the pin.
#[cfg(test)]
mod reference_tests {
    use super::*;
    use std::io::Read;
    use std::path::PathBuf;

    pub const MODEL_DIR_ENV: &str = "EIDOLA_MIMO_MODEL_DIR";

    fn fixtures_dir() -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures")
    }

    fn real() -> Tokenizer {
        if let Some(dir) = std::env::var_os(MODEL_DIR_ENV) {
            return Tokenizer::for_format_from_model_dir(ChatFormat::MimoV2_6, &PathBuf::from(dir))
                .expect("pinned tokenizer");
        }
        let compressed = std::fs::read(fixtures_dir().join("mimo/tokenizer.json.gz")).unwrap();
        let mut tokenizer_json = Vec::new();
        flate2::read::GzDecoder::new(compressed.as_slice())
            .read_to_end(&mut tokenizer_json)
            .unwrap();
        let generation_config =
            std::fs::read(fixtures_dir().join("mimo").join(GENERATION_CONFIG_FILE)).unwrap();
        Tokenizer::for_format(ChatFormat::MimoV2_6, &tokenizer_json, &generation_config)
            .expect("pinned tokenizer")
    }

    fn token_fixtures() -> serde_json::Value {
        let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures/mimo/template_token_ids.json");
        serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap()
    }

    fn ids(v: &serde_json::Value) -> Vec<u32> {
        v.as_array()
            .unwrap()
            .iter()
            .map(|x| x.as_u64().unwrap() as u32)
            .collect()
    }

    #[test]
    fn encodes_like_python_tokenizers() {
        let t = real();
        let fixtures = token_fixtures();
        assert_eq!(
            fixtures["meta"]["tokenizer_sha256"].as_str(),
            Some(t.sha256())
        );
        let cases: serde_json::Value = serde_json::from_str(
            &std::fs::read_to_string(
                PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                    .join("tests/fixtures/mimo/template_cases.json"),
            )
            .unwrap(),
        )
        .unwrap();
        let mut checked = 0;
        let mut failures = Vec::new();
        for case in cases["cases"].as_array().unwrap() {
            let (Some(text), Some(expected)) = (
                case["expected"].as_str(),
                fixtures["token_ids"].get(case["name"].as_str().unwrap()),
            ) else {
                continue;
            };
            let expected = ids(expected);
            if t.encode(text).unwrap() != expected {
                failures.push(case["name"].as_str().unwrap().to_string());
            }
            checked += 1;
        }
        for pair in fixtures["strings"].as_array().unwrap() {
            let text = pair[0].as_str().unwrap();
            let expected = ids(&pair[1]);
            if t.encode(text).unwrap() != expected {
                failures.push(format!("string {text:?}"));
            }
            checked += 1;
        }
        assert!(
            failures.is_empty(),
            "{} mismatches: {failures:#?}",
            failures.len()
        );
        assert!(checked > 600);
    }

    /// The plain encoding request data gets is Python's encoding wherever the
    /// text spells no added token, and never holds one where it does.
    #[test]
    fn plain_encoding_matches_python_and_holds_no_added_token() {
        let t = real();
        let fixtures = token_fixtures();
        let added: Vec<String> = (0..t.vocab_size() as u32)
            .filter(|&id| t.is_added(id))
            .map(|id| t.decode(&[id], false).unwrap())
            .collect();
        assert_eq!(added.len(), 32);
        let (mut same, mut spelled) = (0, 0);
        for pair in fixtures["strings"].as_array().unwrap() {
            let text = pair[0].as_str().unwrap();
            let plain = t.encode_plain(text).unwrap();
            assert!(plain.iter().all(|&id| !t.is_added(id)), "{text:?}");
            assert_eq!(
                t.encode_with_data(text, std::slice::from_ref(&(0..text.len())))
                    .unwrap(),
                plain,
                "{text:?}"
            );
            if added.iter().any(|token| text.contains(token.as_str())) {
                assert_eq!(
                    t.decode(&plain, false).unwrap(),
                    t.decode(&ids(&pair[1]), false).unwrap()
                );
                spelled += 1;
            } else {
                assert_eq!(plain, ids(&pair[1]), "{text:?}");
                same += 1;
            }
        }
        assert!(same > 200 && spelled > 0, "{same} {spelled}");
    }

    #[test]
    fn decode_table_matches_tokenizers_for_every_id() {
        let t = real();
        assert_eq!(t.eos_token_ids(), &[151643, 151645, 151672]);
        for id in 0..t.vocab_size() as u32 {
            assert_eq!(
                t.decode(&[id], false).unwrap(),
                t.inner.decode(&[id], false).unwrap(),
                "id {id}"
            );
        }
        // Random sequences, which split multi-byte characters across tokens.
        let mut state = 0x2545f4914f6cdd1du64;
        for _ in 0..2000 {
            let len = (state % 24) as usize;
            let seq: Vec<u32> = (0..len)
                .map(|_| {
                    state ^= state << 13;
                    state ^= state >> 7;
                    state ^= state << 17;
                    (state % t.vocab_size() as u64) as u32
                })
                .collect();
            for skip in [false, true] {
                assert_eq!(
                    t.decode(&seq, skip).unwrap(),
                    t.inner.decode(&seq, skip).unwrap()
                );
            }
        }
    }

    /// The vocabulary is dense, so `vocab_size` is exactly the set of ids the model may
    /// emit: the real tokenizer defines 151,643 base ids plus 32 added tokens, and the
    /// model head's 152,576 rows are padded past them.
    #[test]
    fn real_vocabulary_is_dense_with_added_tokens() {
        let t = real();
        assert_eq!(t.vocab_size(), 151_675);
        assert_eq!(t.token_to_id("<|endoftext|>"), Some(151_643));
        assert_eq!(t.token_to_id("<|mimo_audio_end|>"), Some(151_674));
        assert!(t.token_bytes(151_674).is_some());
        assert_eq!(t.token_bytes(151_675), None);
        assert_eq!(t.token_bytes(152_575), None);
    }

    fn deepseek() -> Tokenizer {
        let dir = fixtures_dir().join("deepseek");
        let compressed = std::fs::read(dir.join("tokenizer.json.gz")).unwrap();
        let mut tokenizer_json = Vec::new();
        flate2::read::GzDecoder::new(compressed.as_slice())
            .read_to_end(&mut tokenizer_json)
            .unwrap();
        let config = std::fs::read(dir.join(CONFIG_FILE)).unwrap();
        // Each format's pin refuses the other's tokenizer.
        assert!(matches!(
            Tokenizer::for_format(ChatFormat::MimoV2_6, &tokenizer_json, &config),
            Err(ChatError::UnpinnedArtifact { .. })
        ));
        Tokenizer::for_format(ChatFormat::DeepSeekV4_1, &tokenizer_json, &config)
            .expect("pinned tokenizer")
    }

    #[test]
    fn deepseek_decode_table_matches_tokenizers_for_every_id() {
        let t = deepseek();
        assert_eq!(t.eos_token_ids(), &[1]);
        assert_eq!(t.token_to_id("<｜end▁of▁sentence｜>"), Some(1));
        // 128,000 base ids and 1,280 added tokens, dense.
        assert_eq!(t.vocab_size(), 129_280);
        assert_eq!(t.token_bytes(129_280), None);
        for id in 0..t.vocab_size() as u32 {
            assert_eq!(
                t.decode(&[id], false).unwrap(),
                t.inner.decode(&[id], false).unwrap(),
                "id {id}"
            );
        }
        let mut state = 0x2545f4914f6cdd1du64;
        for _ in 0..2000 {
            let len = (state % 24) as usize;
            let seq: Vec<u32> = (0..len)
                .map(|_| {
                    state ^= state << 13;
                    state ^= state >> 7;
                    state ^= state << 17;
                    (state % t.vocab_size() as u64) as u32
                })
                .collect();
            for skip in [false, true] {
                assert_eq!(
                    t.decode(&seq, skip).unwrap(),
                    t.inner.decode(&seq, skip).unwrap()
                );
            }
        }
    }

    /// The format's markers are added tokens that are not special, so they
    /// reach the output parsers as text; the end-of-sequence token is special.
    #[test]
    fn deepseek_markers_decode_as_text() {
        let t = deepseek();
        for marker in [
            "<think>",
            "</think>",
            "｜DSML｜",
            "<｜User｜>",
            "<｜Assistant｜>",
        ] {
            let id = t.token_to_id(marker).unwrap();
            assert!(t.is_added(id) && !t.is_special(id), "{marker}");
            assert_eq!(t.decode(&[id], true).unwrap(), marker);
            assert_eq!(t.encode(marker).unwrap(), [id]);
        }
        assert!(t.is_special(1) && t.is_eos(1));
        assert_eq!(t.decode(&[1], true).unwrap(), "");
    }

    /// `｜DSML｜` can overlap a second copy of itself. A copy that touches
    /// request data is left unmatched like any other, and where that would
    /// lose a copy lying wholly in the format's own text, the prompt is
    /// refused.
    #[test]
    fn deepseek_self_overlapping_token_is_unmatched_or_refused() {
        let t = deepseek();
        let dsml = t.token_to_id("｜DSML｜").unwrap();
        assert_eq!(t.self_overlapping, ["｜DSML｜"]);

        let text = "a｜DSML｜b<｜DSML｜ calls>";
        let all = t.encode_with_data(text, &[]).unwrap();
        assert_eq!(all, t.encode(text).unwrap());
        assert_eq!(all.iter().filter(|&&id| id == dsml).count(), 2);
        let data = 0.."a｜DSML｜b".len();
        let served = t
            .encode_with_data(text, std::slice::from_ref(&data))
            .unwrap();
        assert_eq!(served.iter().filter(|&&id| id == dsml).count(), 1);
        assert_eq!(t.decode(&served, false).unwrap(), text);

        // Data `｜DSML` run into the format's own `｜DSML｜`.
        let text = "｜DSML｜DSML｜ calls";
        let data = 0.."｜DSML".len();
        assert!(matches!(
            t.encode_with_data(text, std::slice::from_ref(&data)),
            Err(ChatError::InvalidInput(_))
        ));
        // The same text as data throughout is only text.
        let served = t
            .encode_with_data(text, std::slice::from_ref(&(0..text.len())))
            .unwrap();
        assert!(!served.contains(&dsml));
        assert_eq!(t.decode(&served, false).unwrap(), text);
    }

    /// The Qwen formats' fixture directories, formats, added-token counts and
    /// vocabulary sizes: Qwen3.8-27B's tokenizer is Qwen3.5's with seven audio
    /// tokens added.
    const QWEN: [(&str, ChatFormat, usize, usize); 2] = [
        ("qwen", ChatFormat::Qwen3_8, 33, 248_077),
        ("qwen35", ChatFormat::Qwen3_5, 26, 248_070),
    ];

    fn qwen_in(dir: &str, format: ChatFormat) -> Tokenizer {
        let dir = fixtures_dir().join(dir);
        let compressed = std::fs::read(dir.join("tokenizer.json.gz")).unwrap();
        let mut tokenizer_json = Vec::new();
        flate2::read::GzDecoder::new(compressed.as_slice())
            .read_to_end(&mut tokenizer_json)
            .unwrap();
        let config = std::fs::read(dir.join(format.eos_config_file())).unwrap();
        // Each format's pin refuses the others' tokenizers.
        for other in [
            ChatFormat::MimoV2_6,
            ChatFormat::DeepSeekV4_1,
            ChatFormat::Qwen3_8,
            ChatFormat::Qwen3_5,
        ] {
            if other != format {
                assert!(matches!(
                    Tokenizer::for_format(other, &tokenizer_json, &config),
                    Err(ChatError::UnpinnedArtifact { .. })
                ));
            }
        }
        Tokenizer::for_format(format, &tokenizer_json, &config).expect("pinned tokenizer")
    }

    /// Every Qwen3.8 and Qwen3.5 fixture prompt and a few hundred strings
    /// encode to Python's ids, and request data's plain encoding is Python's
    /// wherever it spells no added token.
    #[test]
    fn qwen_encodes_like_python_tokenizers() {
        for (dir, format, added, _) in QWEN {
            qwen_encodes_like_python_in(dir, format, added);
        }
    }

    fn qwen_encodes_like_python_in(dir: &str, format: ChatFormat, added_tokens: usize) {
        let t = qwen_in(dir, format);
        let dir = fixtures_dir().join(dir);
        let fixtures: serde_json::Value = serde_json::from_str(
            &std::fs::read_to_string(dir.join("template_token_ids.json")).unwrap(),
        )
        .unwrap();
        assert_eq!(
            fixtures["meta"]["tokenizer_sha256"].as_str(),
            Some(t.sha256())
        );
        let cases: serde_json::Value = serde_json::from_str(
            &std::fs::read_to_string(dir.join("template_cases.json")).unwrap(),
        )
        .unwrap();
        let mut failures = Vec::new();
        let mut prompts = 0;
        for case in cases["cases"].as_array().unwrap() {
            let (Some(text), Some(expected)) = (
                case["expected"].as_str(),
                fixtures["token_ids"].get(case["name"].as_str().unwrap()),
            ) else {
                continue;
            };
            if t.encode(text).unwrap() != ids(expected) {
                failures.push(case["name"].as_str().unwrap().to_string());
            }
            prompts += 1;
        }
        let added: Vec<String> = (0..t.vocab_size() as u32)
            .filter(|&id| t.is_added(id))
            .map(|id| t.decode(&[id], false).unwrap())
            .collect();
        assert_eq!(added.len(), added_tokens);
        let mut strings = 0;
        for pair in fixtures["strings"].as_array().unwrap() {
            let text = pair[0].as_str().unwrap();
            let expected = ids(&pair[1]);
            if t.encode(text).unwrap() != expected {
                failures.push(format!("string {text:?}"));
            }
            let plain = t.encode_plain(text).unwrap();
            assert!(plain.iter().all(|&id| !t.is_added(id)), "{text:?}");
            if !added.iter().any(|token| text.contains(token.as_str())) {
                assert_eq!(plain, expected, "{text:?}");
            }
            strings += 1;
        }
        assert!(
            failures.is_empty(),
            "{} mismatches: {failures:#?}",
            failures.len()
        );
        assert!(prompts > 500 && strings > 400, "{prompts} {strings}");
    }

    /// The vocabulary is dense: 248,044 base ids and 33 added tokens (26 for
    /// Qwen3.5); the model's head is padded past them. Both end-of-sequence
    /// ids are special (Qwen3.5's `<|im_end|>` from the format, its
    /// `<|endoftext|>` from `config.json`), and the format's markers are not,
    /// so they reach the parsers as text.
    #[test]
    fn qwen_vocabulary_and_decode_table() {
        for (dir, format, _, vocab) in QWEN {
            qwen_vocabulary_in(dir, format, vocab);
        }
    }

    fn qwen_vocabulary_in(dir: &str, format: ChatFormat, vocab: usize) {
        let t = qwen_in(dir, format);
        assert_eq!(t.vocab_size(), vocab);
        assert_eq!(t.eos_token_ids(), &[248_046, 248_044]);
        assert_eq!(t.token_to_id("<|im_end|>"), Some(248_046));
        assert_eq!(t.token_to_id("<|endoftext|>"), Some(248_044));
        assert!(t.is_special(248_046) && t.is_special(248_044));
        assert_eq!(t.token_bytes(vocab as u32), None);
        for marker in [
            "<think>",
            "</think>",
            "<tool_call>",
            "</tool_call>",
            "<tool_response>",
            "</tool_response>",
        ] {
            let id = t.token_to_id(marker).unwrap();
            assert!(t.is_added(id) && !t.is_special(id), "{marker}");
            assert_eq!(t.decode(&[id], true).unwrap(), marker);
        }
        for id in 0..t.vocab_size() as u32 {
            assert_eq!(
                t.decode(&[id], false).unwrap(),
                t.inner.decode(&[id], false).unwrap(),
                "id {id}"
            );
        }
        let mut state = 0x2545f4914f6cdd1du64;
        for _ in 0..2000 {
            let len = (state % 24) as usize;
            let seq: Vec<u32> = (0..len)
                .map(|_| {
                    state ^= state << 13;
                    state ^= state >> 7;
                    state ^= state << 17;
                    (state % t.vocab_size() as u64) as u32
                })
                .collect();
            for skip in [false, true] {
                assert_eq!(
                    t.decode(&seq, skip).unwrap(),
                    t.inner.decode(&seq, skip).unwrap()
                );
            }
        }
    }

    /// The cost of encoding without the word cache (ignored; release build):
    ///
    ///     cargo test --release -p eidola-engine-chat --lib word_cache_cost -- --ignored --nocapture
    ///
    /// A long prompt (every Qwen3.5 fixture prompt joined, about 530 KB of text) encoded
    /// by `tokenizers` as loaded, its cache warm from the same text, and by this crate's
    /// tokenizer, which has none.
    #[test]
    #[ignore = "a measurement"]
    fn word_cache_cost() {
        let dir = fixtures_dir().join("qwen35");
        let compressed = std::fs::read(dir.join("tokenizer.json.gz")).unwrap();
        let mut json = Vec::new();
        flate2::read::GzDecoder::new(compressed.as_slice())
            .read_to_end(&mut json)
            .unwrap();
        let config = std::fs::read(dir.join(CONFIG_FILE)).unwrap();
        let ours = Tokenizer::for_format(ChatFormat::Qwen3_5, &json, &config).unwrap();
        let cached = tokenizers::Tokenizer::from_bytes(&json).unwrap();
        let cases: serde_json::Value = serde_json::from_str(
            &std::fs::read_to_string(dir.join("template_cases.json")).unwrap(),
        )
        .unwrap();
        let text: String = cases["cases"]
            .as_array()
            .unwrap()
            .iter()
            .filter_map(|c| c["expected"].as_str())
            .collect();
        let time = |f: &dyn Fn() -> usize| {
            f();
            let runs = 5;
            let t0 = std::time::Instant::now();
            let mut n = 0;
            for _ in 0..runs {
                n = f();
            }
            (t0.elapsed().as_secs_f64() / runs as f64, n)
        };
        let (with, n) = time(&|| cached.encode(text.as_str(), false).unwrap().len());
        let (without, m) = time(&|| ours.encode(&text).unwrap().len());
        assert_eq!(n, m);
        println!(
            "{} bytes, {n} tokens: {:.1} ms with a warm word cache, {:.1} ms without ({:.2}x)",
            text.len(),
            with * 1e3,
            without * 1e3,
            without / with
        );
    }
}
