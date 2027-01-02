//! IDs-only encoding for the pinned byte-level BPE pipelines.

mod config;

use super::Tokenizer;
#[cfg(test)]
use super::tokenization_failed;
use crate::ChatError;
use crate::replay::{Codec, Given, Piece};
use aho_corasick::{AhoCorasick, MatchKind};
use std::{collections::HashMap, ops::Range};
use tokenizers::utils::SysRegex as Regex;
use unicode_normalization_alignments::{
    IsNormalized,
    char::{canonical_combining_class, compose, decompose_canonical},
    is_nfc_quick,
};

pub(super) struct IdsEncoder {
    added: AhoCorasick,
    added_ids: Vec<u32>,
    nfc: bool,
    splits: Vec<Regex>,
    bytes: [u32; 256],
    lengths: Vec<usize>,
    merges: HashMap<(u32, u32), (u32, u32)>,
    longest: usize,
    vocabulary_shapes: Vec<([u64; 4], usize)>,
    /// A word that is itself a token is that token (`ignore_merges`).
    whole_words: bool,
}

impl IdsEncoder {
    /// Builds the encoder only after checking the file contract in
    /// [`config::validate`]. Unsupported properties are artifact errors; there is
    /// no fallback to a different encoding pipeline.
    pub(super) fn new(json: &[u8]) -> Result<Self, ChatError> {
        use config::{field, id};

        let v = config::parse(json)?;
        let model = field(&v, "model");
        let nfc = field(field(&v, "normalizer"), "type").as_str() == Some("NFC");
        let stages = field(field(&v, "pre_tokenizer"), "pretokenizers")
            .as_array()
            .expect("validated stages");
        let splits = stages[..stages.len() - 1]
            .iter()
            .map(|stage| {
                Regex::new(
                    field(field(stage, "pattern"), "Regex")
                        .as_str()
                        .expect("validated regex"),
                )
                .map_err(|e| config::unsupported("pre_tokenizer.pattern", &e.to_string()))
            })
            .collect::<Result<Vec<_>, _>>()?;
        let tokens = field(&v, "added_tokens")
            .as_array()
            .expect("validated added tokens");
        let added_ids = tokens
            .iter()
            .map(|token| id(field(token, "id")).expect("validated ID"))
            .collect();
        let added = AhoCorasick::builder()
            .match_kind(MatchKind::LeftmostLongest)
            .build(
                tokens
                    .iter()
                    .map(|token| field(token, "content").as_str().expect("validated content")),
            )
            .map_err(|e| config::unsupported("added_tokens", &e.to_string()))?;
        let decoder = super::byte_level_decoder_table();
        let vocab: HashMap<_, _> = field(model, "vocab")
            .as_object()
            .expect("validated vocabulary")
            .iter()
            .map(|(token, raw)| (token.as_str(), id(raw).expect("validated ID")))
            .collect();
        let mut bytes = [0; 256];
        let mut lengths = vec![0; vocab.len()];
        let mut vocabulary_shapes = Vec::with_capacity(vocab.len());
        for (token, id) in &vocab {
            let decoded = super::byte_level_token_bytes(token, &decoder);
            lengths[*id as usize] = decoded.len();
            vocabulary_shapes.push((alphabet(&decoded), decoded.len()));
        }
        for (c, byte) in decoder {
            bytes[byte as usize] = vocab[c.to_string().as_str()];
        }
        let longest = *lengths.iter().max().expect("complete byte alphabet");
        let mut merges = HashMap::new();
        for (rank, pair) in field(model, "merges")
            .as_array()
            .expect("validated merges")
            .iter()
            .enumerate()
        {
            let (a, b) = config::merge_pair(pair).expect("validated pair");
            merges.insert(
                (vocab[a], vocab[b]),
                (rank as u32, vocab[format!("{a}{b}").as_str()]),
            );
        }
        Ok(Self {
            added,
            added_ids,
            nfc,
            splits,
            bytes,
            lengths,
            merges,
            longest,
            vocabulary_shapes,
            whole_words: config::ignores_merges(model),
        })
    }

    /// The pinned pipelines are evaluated in their original order, without
    /// `NormalizedString`, owned pre-tokens, or `Encoding`'s auxiliary vectors:
    ///
    /// * MiMo: literal added tokens, NFC, its contraction/letter/digit/punctuation/
    ///   whitespace regex, then ByteLevel without a prefix or another regex.
    /// * Qwen3.8 and Qwen3.5: the same stages, with marks (`\\p{M}`) included in
    ///   letter runs. Their vocabularies differ, so each uses its own merge table.
    /// * DeepSeek: literal added tokens, identity normalization, digit groups of
    ///   1–3, CJK/kana runs, then its punctuation/letter/whitespace regex and
    ///   ByteLevel without a prefix or another regex.
    /// * Muse Glimmer 1.5: literal added tokens, no normalizer, one regex of letter
    ///   runs split where the case rises, digit groups of 1–3, punctuation and
    ///   whitespace, then ByteLevel without a prefix or another regex.
    ///
    /// Each regex sees the ENTIRE slice produced by its preceding stage. Both
    /// matches and unmatched gaps are recursively passed to the next stage;
    /// lookahead, greedy newline runs, combining marks and arbitrarily long words
    /// therefore see exactly the same context as `Split(Isolated)`. No artificial
    /// byte boundary is introduced. NFC uses the backend's own Unicode tables,
    /// and runs over the entire interval between surviving added tokens. Tokens
    /// touching data are suppressed before normalization; self-overlap is refused
    /// by the same rule as the reference path.
    ///
    /// The BPE models have no dropout, unknown tokens, byte fallback or word
    /// affixes. Every byte has a vocabulary symbol. Muse's has `ignore_merges`: a
    /// word that is itself a token is that token, and only another is merged.
    /// Merge priority is (rank, leftmost original byte position), exactly the
    /// backend's priority, including ties. ByteLevel post-processing only changes
    /// offsets and sequence metadata, neither of which contributes an ID.
    ///
    /// A long word is never split. Symbols cost four bytes per normalized byte;
    /// a block-minimum tournament adds less than four with four-byte blocks, or
    /// half a byte with 32-byte blocks when NFC expands the interval by more than
    /// two. There is no heap of stale merge candidates. Short
    /// words use the same priority with a linear minimum search. No word cache is
    /// kept. A normalized interval longer than remaining IDs × longest base token
    /// is refused before merging; otherwise traversal stops at `limit` IDs.
    ///
    /// A run `given` has the sampled ids of takes those instead ([`crate::replay`]).
    pub(super) fn encode(
        &self,
        owner: &Tokenizer,
        text: &str,
        data: &[Range<usize>],
        limit: usize,
        mut given: Option<Given<'_>>,
    ) -> Result<Option<Vec<u32>>, ChatError> {
        if limit == 0 {
            return Ok(None);
        }
        let mut output = Output {
            ids: Vec::new(),
            limit,
            capacity_limit: text.len().min(limit),
            block_size: 4,
        };
        // Where the next piece starts.
        let mut from = 0;
        let whole = self.split_added(owner, text, data, |piece| match piece {
            Piece::Added(id) => {
                let name = owner.token_bytes(id).map_or(0, <[u8]>::len);
                if let Some(given) = &mut given {
                    given.added(id, from..from + name);
                }
                from += name;
                Ok(output.push(id))
            }
            Piece::Run(range) => {
                from = range.end;
                let text = &text[range.clone()];
                let before = output.ids.len();
                // Past the limit an id is counted by none: `Output` keeps no more.
                let sampled = given.as_mut().is_some_and(|given| {
                    let token = |piece: &[u8]| owner.ordinary_token(piece);
                    given.run(text, range, token, |id| {
                        output.push(id);
                    })
                });
                if sampled {
                    Ok(output.remaining() > 0)
                } else {
                    output.ids.truncate(before);
                    self.plain(owner, text, &mut output)
                }
            }
        })?;
        Ok(whole.then_some(output.ids))
    }

    /// Gives `piece` the pieces of `text`, in order, until it answers `false`: the
    /// added tokens that touch none of `data`, and the runs of text between them.
    /// `false` if it did.
    pub(super) fn split_added(
        &self,
        owner: &Tokenizer,
        text: &str,
        data: &[Range<usize>],
        mut piece: impl FnMut(Piece) -> Result<bool, ChatError>,
    ) -> Result<bool, ChatError> {
        let (mut start, mut suppressed) = (0, false);
        for found in self.added.find_iter(text) {
            let at = data.partition_point(|s| s.end <= found.start());
            if data.get(at).is_some_and(|s| s.start < found.end()) {
                suppressed = true;
                continue;
            }
            if suppressed {
                owner.refuse_hidden_token(text, start..found.start(), data)?;
            }
            if start < found.start() && !piece(Piece::Run(start..found.start()))? {
                return Ok(false);
            }
            if !piece(Piece::Added(self.added_ids[found.pattern().as_usize()]))? {
                return Ok(false);
            }
            start = found.end();
            suppressed = false;
        }
        if suppressed {
            owner.refuse_hidden_token(text, start..text.len(), data)?;
        }
        if start < text.len() {
            return piece(Piece::Run(start..text.len()));
        }
        Ok(true)
    }

    /// The ids of a run by itself.
    pub(super) fn encode_run(&self, owner: &Tokenizer, text: &str) -> Result<Vec<u32>, ChatError> {
        let mut output = Output {
            ids: Vec::new(),
            limit: usize::MAX,
            capacity_limit: text.len(),
            block_size: 4,
        };
        self.plain(owner, text, &mut output)?;
        Ok(output.ids)
    }

    fn plain(&self, owner: &Tokenizer, text: &str, output: &mut Output) -> Result<bool, ChatError> {
        let original_len = text.len();
        let normalized;
        let text = if self.nfc && is_nfc_quick(text.chars()) != IsNormalized::Yes {
            normalized = normalize(text);
            &normalized
        } else {
            text
        };
        output.block_size = if text.len() > original_len.saturating_mul(2) {
            32
        } else {
            4
        };
        output.capacity_limit = output
            .capacity_limit
            .saturating_add(text.len().saturating_sub(original_len))
            .min(output.limit);
        if text.len() > output.remaining().saturating_mul(self.longest) {
            return Ok(false);
        }
        self.split(owner, text, 0, output)
    }

    fn split(
        &self,
        owner: &Tokenizer,
        text: &str,
        stage: usize,
        output: &mut Output,
    ) -> Result<bool, ChatError> {
        let Some(regex) = self.splits.get(stage) else {
            return Ok(self.word(owner, text.as_bytes(), output));
        };
        let mut start = 0;
        // Use the backend's regex wrapper, including its error/iteration rules.
        for (begin, end) in regex.find_iter(text) {
            if start < begin && !self.split(owner, &text[start..begin], stage + 1, output)? {
                return Ok(false);
            }
            if !self.split(owner, &text[begin..end], stage + 1, output)? {
                return Ok(false);
            }
            start = end;
        }
        if start < text.len() {
            return self.split(owner, &text[start..], stage + 1, output);
        }
        Ok(true)
    }

    fn word(&self, owner: &Tokenizer, word: &[u8], output: &mut Output) -> bool {
        // Every merged symbol consists only of bytes present in this word. For
        // large words, restrict the byte lower bound to that vocabulary subset;
        // a long run of one letter or combining mark need not allocate BPE scratch
        // when even its longest possible token cannot fit the remaining window.
        let longest = if word.len() >= 65536 {
            let present = alphabet(word);
            self.vocabulary_shapes
                .iter()
                .filter(|(mask, _)| {
                    mask.iter()
                        .zip(present)
                        .all(|(token, present)| token & !present == 0)
                })
                .map(|(_, len)| *len)
                .max()
                .unwrap_or(1)
        } else {
            self.longest
        };
        if word.len() > output.remaining().saturating_mul(longest) {
            return false;
        }
        if word.len() == 1 {
            return output.push(self.bytes[word[0] as usize]);
        }
        if word.is_empty() {
            return true;
        }
        if self.whole_words
            && word.len() <= self.longest
            && let Some(id) = owner.ordinary_token(word)
        {
            return output.push(id);
        }
        let mut symbols: Vec<u32> = word.iter().map(|b| self.bytes[*b as usize]).collect();
        if word.len() <= 64 {
            loop {
                let mut best = (u32::MAX, 0, 0);
                let mut at = 0;
                while at < symbols.len() {
                    if let Some((rank, id)) = self.pair(&symbols, at)
                        && rank < best.0
                    {
                        best = (rank, at, id);
                    }
                    at += self.lengths[symbols[at] as usize];
                }
                if best.0 == u32::MAX {
                    break;
                }
                self.merge(&mut symbols, best.1, best.2);
            }
        } else {
            let width = output.block_size;
            let leaves = symbols.len().div_ceil(width).next_power_of_two();
            let mut tree = vec![u32::MAX; 2 * leaves];
            for block in 0..symbols.len().div_ceil(width) {
                tree[leaves + block] = self.block_rank(&symbols, block, width);
            }
            for node in (1..leaves).rev() {
                tree[node] = tree[2 * node].min(tree[2 * node + 1]);
            }
            while tree[1] != u32::MAX {
                let mut node = 1;
                while node < leaves {
                    node = if tree[node * 2] == tree[node] {
                        node * 2
                    } else {
                        node * 2 + 1
                    };
                }
                let block = node - leaves;
                let at = (block * width..((block + 1) * width).min(symbols.len()))
                    .find(|&at| self.rank(&symbols, at) == tree[1])
                    .expect("a minimal pair");
                let (_, id) = self
                    .pair(&symbols, at)
                    .expect("the tournament holds a merge");
                let next = at + self.lengths[symbols[at] as usize];
                let prev = at.checked_sub(1).map(|p| symbol_start(p, symbols[p]));
                self.merge(&mut symbols, at, id);
                self.update_block(&symbols, &mut tree, leaves, at / width, width);
                if next / width != at / width {
                    self.update_block(&symbols, &mut tree, leaves, next / width, width);
                }
                if let Some(prev) = prev
                    && prev / width != at / width
                {
                    self.update_block(&symbols, &mut tree, leaves, prev / width, width);
                }
            }
        }
        let mut at = 0;
        while at < symbols.len() {
            let id = symbols[at];
            if !output.push(id) {
                return false;
            }
            at += self.lengths[id as usize];
        }
        true
    }

    fn pair(&self, symbols: &[u32], at: usize) -> Option<(u32, u32)> {
        let id = symbols[at];
        if id & REMOVED != 0 {
            return None;
        }
        let next = at + self.lengths[id as usize];
        symbols
            .get(next)
            .and_then(|next| self.merges.get(&(id, *next)))
            .copied()
    }
    fn rank(&self, symbols: &[u32], at: usize) -> u32 {
        self.pair(symbols, at).map_or(u32::MAX, |p| p.0)
    }
    fn merge(&self, symbols: &mut [u32], at: usize, id: u32) {
        let next = at + self.lengths[symbols[at] as usize];
        symbols[next] = removed_link(at, next);
        symbols[at] = id;
        let last = at + self.lengths[id as usize] - 1;
        symbols[last] = removed_link(at, last);
    }
    fn block_rank(&self, symbols: &[u32], block: usize, width: usize) -> u32 {
        (block * width..((block + 1) * width).min(symbols.len()))
            .map(|at| self.rank(symbols, at))
            .min()
            .unwrap_or(u32::MAX)
    }

    fn update_block(
        &self,
        symbols: &[u32],
        tree: &mut [u32],
        leaves: usize,
        block: usize,
        width: usize,
    ) {
        let mut node = leaves + block;
        tree[node] = self.block_rank(symbols, block, width);
        while node > 1 {
            node /= 2;
            let rank = tree[2 * node].min(tree[2 * node + 1]);
            if tree[node] == rank {
                break;
            }
            tree[node] = rank;
        }
    }
}

fn alphabet(bytes: &[u8]) -> [u64; 4] {
    let mut present = [0; 4];
    for byte in bytes {
        present[(*byte / 64) as usize] |= 1 << (*byte % 64);
    }
    present
}

const REMOVED: u32 = 1 << 31;

/// Links store distance within a vocabulary token. The pinned tokens span at
/// most 128 bytes; word positions use usize.
fn removed_link(start: usize, at: usize) -> u32 {
    let distance = at - start;
    assert!(distance < REMOVED as usize);
    REMOVED | distance as u32
}

fn symbol_start(at: usize, symbol: u32) -> usize {
    if symbol & REMOVED != 0 {
        at - (symbol & !REMOVED) as usize
    } else {
        at
    }
}

struct Output {
    ids: Vec<u32>,
    limit: usize,
    capacity_limit: usize,
    block_size: usize,
}
impl Output {
    fn remaining(&self) -> usize {
        self.limit.saturating_sub(self.ids.len())
    }
    fn push(&mut self, id: u32) -> bool {
        if self.ids.len() >= self.limit {
            return false;
        }
        if self.ids.len() == self.ids.capacity() {
            let capacity = self
                .ids
                .capacity()
                .saturating_mul(2)
                .max(16)
                .min(self.capacity_limit);
            self.ids
                .reserve_exact(capacity.saturating_sub(self.ids.len()));
        }
        self.ids.push(id);
        self.ids.len() < self.limit
    }
}

/// Canonical decomposition, stable ordering within each combining sequence, and
/// canonical composition, using exactly the Unicode tables of `tokenizers`' NFC.
/// A compact character vector avoids retaining a per-byte alignment map. Capacity
/// is counted before allocation, including decompositions that expand the input;
/// stable sorting needs at most half a combining run of scratch characters.
fn normalize(text: &str) -> String {
    let mut count = 0;
    for c in text.chars() {
        decompose_canonical(c, |_| count += 1);
    }
    let mut chars = Vec::with_capacity(count);
    for c in text.chars() {
        decompose_canonical(c, |c| chars.push(c));
    }
    let mut start = 0;
    for i in 0..chars.len() {
        if canonical_combining_class(chars[i]) == 0 {
            chars[start..i].sort_by_key(|c| canonical_combining_class(*c));
            start = i + 1;
        }
    }
    chars[start..].sort_by_key(|c| canonical_combining_class(*c));
    let (mut used, mut starter, mut last_class) = (0, None, 0);
    for i in 0..chars.len() {
        let c = chars[i];
        let class = canonical_combining_class(c);
        if let Some(at) = starter
            && (last_class == 0 || last_class < class)
            && let Some(composed) = compose(chars[at], c)
        {
            chars[at] = composed;
            continue;
        }
        if class == 0 {
            starter = Some(used);
        }
        last_class = class;
        chars[used] = c;
        used += 1;
    }
    let mut result = String::with_capacity(chars[..used].iter().map(|c| c.len_utf8()).sum());
    result.extend(chars[..used].iter());
    result
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{ChatFormat, Prompt};
    use proptest::prelude::*;
    use std::{io::Read, path::PathBuf, sync::OnceLock};
    use unicode_normalization_alignments::UnicodeNormalization;

    pub(super) fn tokenizers() -> &'static [Tokenizer] {
        static ALL: OnceLock<Vec<Tokenizer>> = OnceLock::new();
        ALL.get_or_init(|| {
            let loaders: Vec<_> = [
                ("mimo", ChatFormat::MimoV2_6),
                ("deepseek", ChatFormat::DeepSeekV4_1),
                ("qwen", ChatFormat::Qwen3_8),
                ("qwen35", ChatFormat::Qwen3_5),
                ("muse", ChatFormat::MuseGlimmer1_5),
            ]
            .into_iter()
            .map(|(name, format)| {
                std::thread::spawn(move || {
                    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                        .join("tests/fixtures")
                        .join(name);
                    let mut bytes = Vec::new();
                    flate2::read::GzDecoder::new(
                        std::fs::File::open(dir.join("tokenizer.json.gz")).unwrap(),
                    )
                    .read_to_end(&mut bytes)
                    .unwrap();
                    Tokenizer::for_format(
                        format,
                        &bytes,
                        &std::fs::read(dir.join(format.eos_config_file())).unwrap(),
                    )
                    .unwrap()
                })
            })
            .collect();
            loaders
                .into_iter()
                .map(|loader| loader.join().unwrap())
                .collect()
        })
    }

    fn differential(text: &str, data: &[Range<usize>]) {
        for tokenizer in tokenizers() {
            let reference = tokenizer.encode_with_data_reference(text, data);
            assert_eq!(
                tokenizer.encode_with_data(text, data),
                reference,
                "{} {text:?} {data:?}",
                tokenizer.sha256()
            );
            let prompt = Prompt::from_parts(text.into(), data.to_vec());
            if let Ok(expected) = reference {
                for limit in [0, 1, expected.len(), expected.len() + 1] {
                    let bounded = tokenizer.encode_prompt_with_limit(&prompt, limit).unwrap();
                    assert_eq!(
                        bounded,
                        (expected.len() < limit).then(|| expected.clone()),
                        "limit {limit}, {}",
                        tokenizer.sha256()
                    );
                }
            }
        }
    }

    #[test]
    fn merge_links_preserve_large_positions() {
        for start in [
            0,
            127,
            (1usize << 31) - 1,
            1usize << 31,
            u32::MAX as usize,
            usize::MAX - 128,
        ]
        .into_iter()
        .filter(|start| *start <= usize::MAX - 128)
        {
            for length in 2..=128 {
                let last = start + length - 1;
                assert_eq!(symbol_start(last, removed_link(start, last)), start);
            }
        }
        assert!(
            tokenizers()
                .iter()
                .all(|t| t.ids.as_ref().unwrap().longest <= 128)
        );
    }

    #[test]
    fn long_words_and_every_added_token_boundary_are_exact() {
        for pattern in [
            "a",
            "abcdefghijklmnopqrstuvwxyz",
            " \t\r\n",
            "你好日本語",
            "a\u{301}\u{327}",
            "\u{344}",
            "\u{1d160}",
            "1234567890",
            "<|im_start|>",
            "｜DSML｜",
        ] {
            let text = pattern.repeat(2049);
            differential(&text, &[]);
            differential(&text, std::slice::from_ref(&(0..text.len())));
        }
        for size in [63, 64, 65, 65535, 65536, 65537] {
            differential(&"a".repeat(size), &[]);
            differential(&"\u{1d160}".repeat(size / 4), &[]);
        }
        for token in [
            "<|im_start|>",
            "<|im_end|>",
            "<think>",
            "｜DSML｜",
            "<｜end▁of▁sentence｜>",
            "<|reserved_special_token_1999|>",
        ] {
            let text = format!("{}{}{}", "a".repeat(127), token, "\u{301}b\r\n".repeat(31));
            for at in 127..=127 + token.len() {
                if text.is_char_boundary(at) {
                    differential(&text, std::slice::from_ref(&(0..at)));
                }
            }
        }
    }

    #[test]
    fn canonical_normalization_matches_the_backend_tables() {
        use tokenizers::{NormalizedString, Normalizer};
        let all: String = (0..=0x10ffff).filter_map(char::from_u32).collect();
        for c in all.chars() {
            let (mut bytes, mut chars) = (0, 0);
            decompose_canonical(c, |part| {
                bytes += part.len_utf8();
                chars += 1;
            });
            assert!(
                chars * 2 <= 3 * c.len_utf8(),
                "canonical character count of {c:?}"
            );
            assert!(bytes <= 3 * c.len_utf8(), "canonical expansion of {c:?}");
        }
        assert_eq!(normalize(&all), all.nfc().map(|c| c.0).collect::<String>());
        // Also use the backend's normalizer, so a dependency/table divergence
        // cannot silently change only one encoder's Unicode interpretation.
        let mut backend = NormalizedString::from(all.as_str());
        tokenizers()[0]
            .inner
            .get_normalizer()
            .unwrap()
            .normalize(&mut backend)
            .unwrap();
        assert_eq!(normalize(&all), backend.get());
        for text in [
            "\u{344}".repeat(100_000),
            "a\u{315}\u{300}\u{301}".repeat(10_000),
            "\u{1100}\u{1161}\u{11a8}".repeat(10_000),
        ] {
            assert_eq!(
                normalize(&text),
                text.nfc().map(|c| c.0).collect::<String>()
            );
        }
    }

    fn adversarial() -> impl Strategy<Value = String> {
        proptest::collection::vec(
            prop_oneof![
                any::<char>().prop_map(|c| c.to_string()),
                prop::sample::select(vec![
                    "a",
                    "0",
                    " ",
                    "\t",
                    "\r\n",
                    "\u{301}",
                    "\u{327}",
                    "\u{344}",
                    "각",
                    "你好",
                    "'RE",
                    "<|im_start|>",
                    "<|im_end|>",
                    "<think>",
                    "<|start|>",
                    "HTTPServer",
                    "｜DSML｜"
                ])
                .prop_map(str::to_string),
                (0usize..300).prop_map(|n| "a".repeat(n)),
                (0usize..300).prop_map(|n| " \r\n".repeat(n)),
            ],
            0..48,
        )
        .prop_map(|parts| parts.concat())
    }

    proptest! {
        #![proptest_config(ProptestConfig::with_cases(256))]
        #[test]
        fn vocabulary_fragments_match_whole_encoding(ids in proptest::collection::vec(any::<u32>(), 0..48), format in 0usize..5) {
            let tokenizer = &tokenizers()[format];
            let ids: Vec<_> = ids.into_iter().map(|id| id % tokenizer.vocab_size() as u32).collect();
            let text = tokenizer.decode(&ids, false).unwrap();
            differential(&text, &[]);
            if !text.is_empty() { differential(&text, std::slice::from_ref(&(0..text.len()))); }
        }

        #[test]
        fn ids_and_limits_match_whole_encoding(text in adversarial(), a in any::<usize>(), b in any::<usize>()) {
            differential(&text, &[]);
            let boundaries: Vec<_> = text.char_indices().map(|(i, _)| i).chain(std::iter::once(text.len())).collect();
            let (a, b) = (boundaries[a % boundaries.len()], boundaries[b % boundaries.len()]);
            if a != b { differential(&text, std::slice::from_ref(&(a.min(b)..a.max(b)))); }
            prop_assert_eq!(normalize(&text), text.nfc().map(|c| c.0).collect::<String>());
        }
    }
}

#[cfg(test)]
mod differential;

#[cfg(test)]
mod validation_tests;
