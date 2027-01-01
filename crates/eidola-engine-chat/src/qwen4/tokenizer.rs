//! The Qwen4 tokenizer: Qwen3.5's byte-level BPE vocabulary loaded as
//! `tiktoken` loads it (`tiktoken.model`), and the 276 special and reserved
//! slots after it, exactly as `Qwen4Tokenizer` (`tokenization_qwen4.py`)
//! builds its `tiktoken.Encoding`.
//!
//! - **Ordinary text** ([`Qwen4Tokenizer::encode_ordinary`], the reference's
//!   `tokenize_segment(text, allow_special=False)`) is split by the
//!   pre-tokenizer pattern ([`PATTERN`], run by `fancy-regex` as `tiktoken`
//!   runs it) and each piece is merged by `tiktoken`'s rule: the piece whole if
//!   it is a token, else repeatedly the adjacent pair whose concatenation has
//!   the lowest rank, the leftmost among equal ranks. There is no
//!   normalization, and no special token is ever recognised.
//! - **Scaffolding** ([`Qwen4Tokenizer::encode_with_specials`],
//!   `allow_special=True`) also matches every special slot's name as its id,
//!   leftmost first (the longest of names that start at one place); the text
//!   between is ordinary.
//! - **Decoding** concatenates each id's bytes (a special slot's are its name)
//!   and reads them as UTF-8 with Python's `errors="replace"`, the rule
//!   [`crate::Detokenizer`] streams.
//!
//! Merging keeps the candidate pairs in a heap ordered by (rank, position),
//! which is the order `tiktoken`'s linear scan picks them in, so a long piece
//! costs `n log n` rather than `n²`. Nothing derived from encoded text is
//! cached between calls.

use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap};
use std::path::Path;

use aho_corasick::{AhoCorasick, MatchKind};
use tokenizers::utils::SysRegex;

use crate::error::ChatError;
use crate::json::{self, Json};
use crate::prompt::sha256_hex;
use crate::replay::{Marks, MarksOf, Piece};
use crate::tokenizer::{GENERATION_CONFIG_FILE, parse_eos_at};

/// The vocabulary file inside the model directory.
pub const TIKTOKEN_FILE: &str = "tiktoken.model";
/// The tokenizer configuration inside the model directory: it names the
/// special slots.
pub const TOKENIZER_CONFIG_FILE: &str = "tokenizer_config.json";

/// SHA-256 of Qwen4-35B-A3B's `tiktoken.model`.
pub const QWEN4_TIKTOKEN_SHA256: &str =
    "8dde380a6405e935f5de16a99eb61c824f3f814dd1ed298784c72babb7a03cdd";
/// SHA-256 of Qwen4-35B-A3B's `tokenizer_config.json`.
pub const QWEN4_TOKENIZER_CONFIG_SHA256: &str =
    "905ca410d792e6ac350c8b3047f49ea51ab5e9a2e83f054226a68cf458112d15";

/// `Qwen4Tokenizer.pat_str`, which the pinned `tokenizer_config.json` also
/// records as `pretokenize_regex`.
pub const PATTERN: &str = concat!(
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)",
    r"|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+",
    r"|\p{N}",
    r"| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*",
    r"|\s*[\r\n]+",
    r"|\s+(?!\S)",
    r"|\s+",
);

/// The longest token a vocabulary may hold, in bytes: merging keeps part lengths in
/// 16 bits.
pub const MAX_TOKEN_BYTES: usize = u16::MAX as usize;

/// Base tokens in `tiktoken.model`.
pub const BASE_TOKENS: u32 = 248_044;
/// Special and reserved slots after the base tokens.
pub const SPECIAL_SLOTS: u32 = 276;

/// A Qwen4 tokenizer, loaded from the pinned files.
pub struct Qwen4Tokenizer {
    /// Rank (id) of each base token's bytes.
    ranks: HashMap<Box<[u8]>, u32>,
    /// The bytes of every id, base tokens then special slots.
    token_bytes: Vec<Box<[u8]>>,
    /// Every special slot's name, matched leftmost-longest.
    specials: AhoCorasick,
    pattern: SysRegex,
    eos: Vec<u32>,
    /// The longest base token, in bytes: a piece of `n` bytes needs at least
    /// `n / longest` ids.
    longest: usize,
    /// The special tokens that place a prompt's runs.
    marks: MarksOf,
}

impl std::fmt::Debug for Qwen4Tokenizer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Qwen4Tokenizer")
            .field("vocab_size", &self.token_bytes.len())
            .field("eos", &self.eos)
            .finish_non_exhaustive()
    }
}

fn invalid(file: &str, message: impl std::fmt::Display) -> ChatError {
    ChatError::InvalidArtifact(format!("{file}: {message}"))
}

impl Qwen4Tokenizer {
    /// Loads `tiktoken.model`, `tokenizer_config.json` and
    /// `generation_config.json` (the end-of-sequence ids) from the model
    /// directory.
    pub fn from_model_dir(dir: &Path) -> Result<Qwen4Tokenizer, ChatError> {
        let read = |name: &str| {
            let path = dir.join(name);
            std::fs::read(&path).map_err(|e| ChatError::Io {
                path: path.display().to_string(),
                message: e.to_string(),
            })
        };
        Qwen4Tokenizer::from_bytes(
            &read(TIKTOKEN_FILE)?,
            &read(TOKENIZER_CONFIG_FILE)?,
            &read(GENERATION_CONFIG_FILE)?,
        )
    }

    /// Builds the tokenizer from file contents. `tiktoken.model` and
    /// `tokenizer_config.json` must match their pinned hashes.
    pub fn from_bytes(
        tiktoken_model: &[u8],
        tokenizer_config_json: &[u8],
        generation_config_json: &[u8],
    ) -> Result<Qwen4Tokenizer, ChatError> {
        for (what, bytes, pinned) in [
            (TIKTOKEN_FILE, tiktoken_model, QWEN4_TIKTOKEN_SHA256),
            (
                TOKENIZER_CONFIG_FILE,
                tokenizer_config_json,
                QWEN4_TOKENIZER_CONFIG_SHA256,
            ),
        ] {
            let sha256 = sha256_hex(bytes);
            if sha256 != pinned {
                return Err(ChatError::UnpinnedArtifact { what, sha256 });
            }
        }
        let eos = parse_eos_at(generation_config_json, GENERATION_CONFIG_FILE, &[])?;
        Qwen4Tokenizer::build(tiktoken_model, tokenizer_config_json, eos)
    }

    fn build(
        tiktoken_model: &[u8],
        tokenizer_config_json: &[u8],
        eos: Vec<u32>,
    ) -> Result<Qwen4Tokenizer, ChatError> {
        let mut token_bytes = load_tiktoken_bpe(tiktoken_model)?;
        if token_bytes.len() != BASE_TOKENS as usize {
            return Err(invalid(
                TIKTOKEN_FILE,
                format!("{} base tokens, expected {BASE_TOKENS}", token_bytes.len()),
            ));
        }
        if token_bytes.iter().any(|t| t.len() > MAX_TOKEN_BYTES) {
            return Err(invalid(
                TIKTOKEN_FILE,
                format!("a token is longer than {MAX_TOKEN_BYTES} bytes"),
            ));
        }
        let longest = token_bytes.iter().map(|t| t.len()).max().unwrap_or(1);
        let mut ranks = HashMap::with_capacity(token_bytes.len());
        for (id, bytes) in token_bytes.iter().enumerate() {
            if ranks.insert(bytes.clone(), id as u32).is_some() {
                return Err(invalid(TIKTOKEN_FILE, "a token is listed twice"));
            }
        }
        // Merging falls back to single bytes, so each must be a token.
        for byte in 0..=255u8 {
            if !ranks.contains_key([byte].as_slice()) {
                return Err(invalid(TIKTOKEN_FILE, format!("byte {byte} has no token")));
            }
        }

        let config = std::str::from_utf8(tokenizer_config_json)
            .map_err(|e| invalid(TOKENIZER_CONFIG_FILE, e))
            .and_then(|text| json::parse(text).map_err(|e| invalid(TOKENIZER_CONFIG_FILE, e)))?;
        if config.get("pretokenize_regex").and_then(Json::as_str) != Some(PATTERN) {
            return Err(invalid(
                TOKENIZER_CONFIG_FILE,
                "pretokenize_regex is not the pattern this tokenizer implements",
            ));
        }
        // `Qwen4Tokenizer.__init__`: a slot is named by `added_tokens_decoder`,
        // else `<|reserved_token_{id}|>`.
        let mut named: HashMap<u32, String> = HashMap::new();
        for (id, token) in config
            .get("added_tokens_decoder")
            .and_then(Json::as_object)
            .unwrap_or_default()
        {
            let id: u32 = id
                .parse()
                .map_err(|_| invalid(TOKENIZER_CONFIG_FILE, format!("added token id {id:?}")))?;
            let Some(content) = token.get("content").and_then(Json::as_str) else {
                return Err(invalid(
                    TOKENIZER_CONFIG_FILE,
                    format!("token {id} has no content"),
                ));
            };
            named.insert(id, content.to_string());
        }
        let mut names = Vec::with_capacity(SPECIAL_SLOTS as usize);
        for id in BASE_TOKENS..BASE_TOKENS + SPECIAL_SLOTS {
            let name = named
                .remove(&id)
                .unwrap_or_else(|| format!("<|reserved_token_{id}|>"));
            if name.is_empty() || names.contains(&name) {
                return Err(invalid(
                    TOKENIZER_CONFIG_FILE,
                    format!("special slot {id} has an empty or repeated name"),
                ));
            }
            names.push(name);
        }
        if let Some(id) = named.keys().next() {
            return Err(invalid(
                TOKENIZER_CONFIG_FILE,
                format!("added token {id} is not a special slot"),
            ));
        }
        token_bytes.extend(names.iter().map(|n| n.as_bytes().into()));
        let specials = AhoCorasick::builder()
            .match_kind(MatchKind::LeftmostLongest)
            .build(&names)
            .map_err(|e| invalid(TOKENIZER_CONFIG_FILE, e))?;
        let pattern = SysRegex::new(PATTERN).map_err(|e| invalid("pattern", e))?;
        for &id in &eos {
            if id as usize >= token_bytes.len() {
                return Err(invalid(
                    GENERATION_CONFIG_FILE,
                    format!("eos id {id} is outside the vocabulary"),
                ));
            }
        }
        let marks = MarksOf(Marks::of(|name| {
            let slot = names.iter().position(|known| known == name)?;
            Some(BASE_TOKENS + slot as u32)
        }));
        Ok(Qwen4Tokenizer {
            marks,
            ranks,
            token_bytes,
            specials,
            pattern,
            eos,
            longest,
        })
    }

    /// `tokenize_segment(text, allow_special=False)`: ordinary text, in which
    /// nothing is a special token.
    pub fn encode_ordinary(&self, text: &str) -> Result<Vec<u32>, ChatError> {
        let mut out = Vec::new();
        self.encode_ordinary_into(text, &mut out, usize::MAX)?;
        Ok(out)
    }

    /// `tokenize_segment(text, allow_special=True)`: every special slot's name
    /// in the text is its id.
    pub fn encode_with_specials(&self, text: &str) -> Result<Vec<u32>, ChatError> {
        let mut out = Vec::new();
        self.encode_with_specials_into(text, &mut out, usize::MAX)?;
        Ok(out)
    }

    /// [`Self::encode_with_specials`] onto `out`; `false` once the text is
    /// known to bring `out` to `limit` ids (as for
    /// [`Self::encode_ordinary_into`]).
    pub(crate) fn encode_with_specials_into(
        &self,
        text: &str,
        out: &mut Vec<u32>,
        limit: usize,
    ) -> Result<bool, ChatError> {
        let mut start = 0;
        for found in self.specials.find_iter(text) {
            if !self.encode_ordinary_into(&text[start..found.start()], out, limit)? {
                return Ok(false);
            }
            out.push(BASE_TOKENS + found.pattern().as_u32());
            if out.len() >= limit {
                return Ok(false);
            }
            start = found.end();
        }
        self.encode_ordinary_into(&text[start..], out, limit)
    }

    /// [`Self::encode_ordinary`] onto `out`; `false` once the text is known to
    /// bring `out` to `limit` ids. The rest of the text is then not encoded,
    /// and `out` holds a prefix of its ids, possibly fewer than `limit`: a
    /// piece longer than the remaining ids' worth of the longest token is
    /// refused before it is merged.
    pub(crate) fn encode_ordinary_into(
        &self,
        text: &str,
        out: &mut Vec<u32>,
        limit: usize,
    ) -> Result<bool, ChatError> {
        // The pattern's last alternatives take any character, so its matches
        // tile the text. A gap would be text the regex engine gave up on (its
        // backtracking limit), which must not vanish from the prompt.
        let mut covered = 0;
        for (start, end) in self.pattern.find_iter(text) {
            if start != covered {
                break;
            }
            let piece = &text.as_bytes()[start..end];
            // Each of the piece's ids is a base token, at most `longest` bytes.
            if piece.len() > limit.saturating_sub(out.len()).saturating_mul(self.longest) {
                return Ok(false);
            }
            match self.ranks.get(piece) {
                Some(&id) => out.push(id),
                None => {
                    if !byte_pair_encode(piece, &self.ranks, out, limit) {
                        return Ok(false);
                    }
                }
            }
            covered = end;
            if out.len() >= limit {
                return Ok(false);
            }
        }
        if covered != text.len() {
            return Err(ChatError::InvalidInput(
                "tokenization failed: the pre-tokenizer did not cover the text".into(),
            ));
        }
        Ok(true)
    }

    /// Decodes ids as `tiktoken`'s `decode` does: their bytes, read as UTF-8
    /// with U+FFFD for what is not. An id past the vocabulary is refused.
    pub fn decode(&self, ids: &[u32]) -> Result<String, ChatError> {
        let mut bytes = Vec::new();
        for &id in ids {
            bytes.extend_from_slice(self.token_bytes(id).ok_or(ChatError::UnknownToken(id))?);
        }
        Ok(String::from_utf8_lossy(&bytes).into_owned())
    }

    /// The bytes of `id` (a special slot's name), or `None` past the
    /// vocabulary.
    pub fn token_bytes(&self, id: u32) -> Option<&[u8]> {
        self.token_bytes.get(id as usize).map(|b| &**b)
    }

    /// The id of a special slot's name.
    pub fn special_id(&self, name: &str) -> Option<u32> {
        (BASE_TOKENS..BASE_TOKENS + SPECIAL_SLOTS)
            .find(|&id| &*self.token_bytes[id as usize] == name.as_bytes())
    }

    /// Whether `id` is a special slot (named or reserved).
    pub fn is_special(&self, id: u32) -> bool {
        (BASE_TOKENS..BASE_TOKENS + SPECIAL_SLOTS).contains(&id)
    }

    /// The ordinary token with these bytes.
    pub(crate) fn base_token(&self, bytes: &[u8]) -> Option<u32> {
        self.ranks.get(bytes).copied()
    }

    pub(crate) fn replay_marks(&self) -> &MarksOf {
        &self.marks
    }

    /// Gives `piece` each special token `text` spells and the ordinary text around it,
    /// in order.
    pub(crate) fn split_specials(&self, text: &str, mut piece: impl FnMut(Piece)) {
        let mut start = 0;
        for found in self.specials.find_iter(text) {
            if start < found.start() {
                piece(Piece::Run(start..found.start()));
            }
            piece(Piece::Added(BASE_TOKENS + found.pattern().as_u32()));
            start = found.end();
        }
        if start < text.len() {
            piece(Piece::Run(start..text.len()));
        }
    }

    /// End-of-sequence ids from `generation_config.json`.
    pub fn eos_token_ids(&self) -> &[u32] {
        &self.eos
    }

    pub fn is_eos(&self, id: u32) -> bool {
        self.eos.contains(&id)
    }

    /// Every id is defined: 248,320 (base tokens and special slots), the
    /// sampleable vocabulary.
    pub fn vocab_size(&self) -> usize {
        self.token_bytes.len()
    }
}

/// `tiktoken.load.load_tiktoken_bpe`: one `base64 rank` per line. The ranks
/// must be the ids `0..n` in order (`tiktoken` requires them unique, and the
/// vocabulary's ids are dense).
fn load_tiktoken_bpe(contents: &[u8]) -> Result<Vec<Box<[u8]>>, ChatError> {
    let text = std::str::from_utf8(contents).map_err(|e| invalid(TIKTOKEN_FILE, e))?;
    let mut tokens = Vec::new();
    for line in text.split('\n').filter(|line| !line.is_empty()) {
        let bad = || invalid(TIKTOKEN_FILE, format!("line {}", tokens.len() + 1));
        let (token, rank) = line.split_once(' ').ok_or_else(bad)?;
        if rank.parse::<usize>().ok() != Some(tokens.len()) {
            return Err(bad());
        }
        tokens.push(base64_decode(token).ok_or_else(bad)?.into());
    }
    Ok(tokens)
}

/// Standard base64 with padding.
fn base64_decode(text: &str) -> Option<Vec<u8>> {
    let bytes = text.as_bytes();
    if bytes.is_empty() || !bytes.len().is_multiple_of(4) {
        return None;
    }
    let value = |c: u8| -> Option<u32> {
        Some(match c {
            b'A'..=b'Z' => c - b'A',
            b'a'..=b'z' => c - b'a' + 26,
            b'0'..=b'9' => c - b'0' + 52,
            b'+' => 62,
            b'/' => 63,
            _ => return None,
        } as u32)
    };
    let mut out = Vec::with_capacity(bytes.len() / 4 * 3);
    let quads = bytes.len() / 4;
    for (i, quad) in bytes.chunks_exact(4).enumerate() {
        let pad = quad.iter().rev().take_while(|&&c| c == b'=').count();
        if pad > 2 || (pad > 0 && i + 1 != quads) {
            return None;
        }
        let mut n = 0u32;
        for &c in &quad[..4 - pad] {
            n = (n << 6) | value(c)?;
        }
        n <<= 6 * pad as u32;
        let decoded = [(n >> 16) as u8, (n >> 8) as u8, n as u8];
        // Padding must not hide set bits.
        if decoded[3 - pad..].iter().any(|&b| b != 0) {
            return None;
        }
        out.extend_from_slice(&decoded[..3 - pad]);
    }
    Some(out)
}

/// `tiktoken`'s `byte_pair_encode` of a piece that is not itself a token.
///
/// `tiktoken` starts from single bytes and repeatedly merges the adjacent
/// pair whose concatenated bytes have the lowest rank, the leftmost on a tie,
/// until no pair is a token. Parts are kept by length over the piece's byte
/// offsets (a part's start never moves, and a part is a token, so its length
/// fits [`MAX_TOKEN_BYTES`]), and the candidate pairs in a min-heap keyed by
/// (rank, start), which yields them in exactly that order. A popped entry is
/// merged when the pair now starting there has its rank: every current pair
/// has an entry, none ranked below the popped one, so that pair is the one
/// `tiktoken` merges next; any other entry is stale and skipped.
///
/// The heap holds at most an eighth more entries than the piece has bytes:
/// when it is full, the stale entries are dropped (the current pairs, fewer
/// than the parts, are what is left), and the room that leaves at least
/// doubles from one time to the next. Memory is two lengths and nine eighths
/// of a heap entry a byte, 13 bytes, whatever the piece; the parts' ids go
/// onto `out` only until it holds `limit` (`false` then, as for
/// [`Qwen4Tokenizer::encode_ordinary_into`]).
fn byte_pair_encode(
    piece: &[u8],
    ranks: &HashMap<Box<[u8]>, u32>,
    out: &mut Vec<u32>,
    limit: usize,
) -> bool {
    byte_pair_encode_in(piece, ranks, out, limit, piece.len() / 8)
}

/// [`byte_pair_encode`] with a heap of `piece.len() - 1 + slack` entries.
fn byte_pair_encode_in(
    piece: &[u8],
    ranks: &HashMap<Box<[u8]>, u32>,
    out: &mut Vec<u32>,
    limit: usize,
    slack: usize,
) -> bool {
    let n = piece.len();
    if n == 1 {
        out.push(ranks[piece]);
        return true;
    }
    assert!(
        u32::try_from(n).is_ok(),
        "a piece is shorter than 4 GiB (a request body is far shorter)"
    );
    // `len[i]` is the length of the part starting at `i`, 0 where none starts;
    // `back[i]` the length of the part before it, 0 for the first.
    let mut len: Vec<u16> = vec![1; n];
    let mut back: Vec<u16> = vec![1; n];
    back[0] = 0;
    let rank_of = |start: usize, end: usize| ranks.get(&piece[start..end]).copied();
    // The rank of the pair of parts starting at `start`, if it is a token.
    let pair_rank = |len: &[u16], start: usize| {
        let second = start + usize::from(len[start]);
        if len[start] == 0 || second >= n {
            return None;
        }
        rank_of(start, second + usize::from(len[second]))
    };
    let key = |rank: u32, start: usize| Reverse((u64::from(rank) << 32) | start as u64);
    let unkey = |Reverse(k): Reverse<u64>| ((k >> 32) as u32, (k & u64::from(u32::MAX)) as usize);
    let capacity = n - 1 + slack;
    let mut heap = BinaryHeap::with_capacity(capacity);
    for i in 0..n - 1 {
        if let Some(rank) = rank_of(i, i + 2) {
            heap.push(key(rank, i));
        }
    }
    let push = |heap: &mut BinaryHeap<Reverse<u64>>, len: &[u16], entry: Reverse<u64>| {
        if heap.len() == capacity {
            let mut entries = std::mem::take(heap).into_vec();
            entries.retain(|&e| {
                let (rank, start) = unkey(e);
                pair_rank(len, start) == Some(rank)
            });
            entries.sort_unstable();
            entries.dedup();
            *heap = BinaryHeap::from(entries);
        }
        heap.push(entry);
    };
    while let Some(entry) = heap.pop() {
        let (rank, start) = unkey(entry);
        if pair_rank(&len, start) != Some(rank) {
            continue;
        }
        let second = start + usize::from(len[start]);
        let end = second + usize::from(len[second]);
        let merged = u16::try_from(end - start).expect("a merged part is a token");
        len[start] = merged;
        len[second] = 0;
        if end < n {
            back[end] = merged;
            if let Some(rank) = pair_rank(&len, start) {
                push(&mut heap, &len, key(rank, start));
            }
        }
        if back[start] != 0 {
            let before = start - usize::from(back[start]);
            if let Some(rank) = pair_rank(&len, before) {
                push(&mut heap, &len, key(rank, before));
            }
        }
    }
    let mut at = 0;
    while at < n {
        if out.len() >= limit {
            return false;
        }
        let end = at + usize::from(len[at]);
        out.push(ranks[&piece[at..end]]);
        at = end;
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    /// `tiktoken`'s `_byte_pair_merge`, transcribed: the linear scan.
    fn byte_pair_encode_by_scan(piece: &[u8], ranks: &HashMap<Box<[u8]>, u32>) -> Vec<u32> {
        let get = |s: &[u8]| ranks.get(s).copied().unwrap_or(u32::MAX);
        let mut parts: Vec<(usize, u32)> = (0..piece.len() - 1)
            .map(|i| (i, get(&piece[i..i + 2])))
            .collect();
        parts.push((piece.len() - 1, u32::MAX));
        parts.push((piece.len(), u32::MAX));
        let rank_at = |parts: &Vec<(usize, u32)>, i: usize| {
            if i + 3 < parts.len() {
                get(&piece[parts[i].0..parts[i + 3].0])
            } else {
                u32::MAX
            }
        };
        loop {
            let mut min = (u32::MAX, usize::MAX);
            for (i, &(_, rank)) in parts[..parts.len() - 1].iter().enumerate() {
                if rank < min.0 {
                    min = (rank, i);
                }
            }
            if min.0 == u32::MAX {
                break;
            }
            let i = min.1;
            if i > 0 {
                parts[i - 1].1 = rank_at(&parts, i - 1);
            }
            parts[i].1 = rank_at(&parts, i);
            parts.remove(i + 1);
        }
        parts
            .windows(2)
            .map(|w| ranks[&piece[w[0].0..w[1].0]])
            .collect()
    }

    /// Single bytes, and multi-byte tokens over a small alphabet with ranks
    /// that make ties and competing merges common.
    fn toy_ranks(extra: &[Vec<u8>]) -> HashMap<Box<[u8]>, u32> {
        let mut ranks = HashMap::new();
        for b in 0..=255u8 {
            ranks.insert(vec![b].into_boxed_slice(), b as u32 + 1000);
        }
        for (rank, token) in extra.iter().enumerate() {
            ranks
                .entry(token.clone().into_boxed_slice())
                .or_insert(rank as u32);
        }
        ranks
    }

    proptest! {
        /// Long pieces of few bytes, with a heap of every slack down to none:
        /// dropping stale entries never changes a merge.
        #[test]
        fn heap_merge_with_compaction_is_tiktokens_scan(
            extra in proptest::collection::vec(proptest::collection::vec(b'a'..b'd', 2..6), 0..30),
            piece in proptest::collection::vec(b'a'..b'd', 2..400),
            slack in 0usize..40,
        ) {
            let ranks = toy_ranks(&extra);
            let mut heap = Vec::new();
            prop_assert!(byte_pair_encode_in(&piece, &ranks, &mut heap, usize::MAX, slack));
            let scan = byte_pair_encode_by_scan(&piece, &ranks);
            prop_assert_eq!(&heap, &scan);
            // Stopped at a limit, the ids are the first ones.
            let limit = scan.len() / 2;
            let mut first = Vec::new();
            prop_assert!(!byte_pair_encode_in(&piece, &ranks, &mut first, limit, slack));
            prop_assert_eq!(&first[..], &scan[..limit]);
        }

        #[test]
        fn heap_merge_is_tiktokens_scan(
            extra in proptest::collection::vec(proptest::collection::vec(b'a'..b'e', 2..5), 0..40),
            piece in proptest::collection::vec(b'a'..b'e', 2..60),
        ) {
            let ranks = toy_ranks(&extra);
            let mut heap = Vec::new();
            prop_assert!(byte_pair_encode(&piece, &ranks, &mut heap, usize::MAX));
            prop_assert_eq!(heap, byte_pair_encode_by_scan(&piece, &ranks));
        }
    }

    /// The pinned tokenizer from the committed fixtures.
    fn pinned() -> &'static Qwen4Tokenizer {
        use std::io::Read;
        static TOKENIZER: std::sync::OnceLock<Qwen4Tokenizer> = std::sync::OnceLock::new();
        TOKENIZER.get_or_init(|| {
            let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/qwen4");
            let compressed = std::fs::read(dir.join("tiktoken.model.gz")).unwrap();
            let mut model = Vec::new();
            flate2::read::GzDecoder::new(compressed.as_slice())
                .read_to_end(&mut model)
                .unwrap();
            let read = |name: &str| std::fs::read(dir.join(name)).unwrap();
            Qwen4Tokenizer::from_bytes(
                &model,
                &read(TOKENIZER_CONFIG_FILE),
                &read(GENERATION_CONFIG_FILE),
            )
            .unwrap()
        })
    }

    /// Encodes `text` onto `before` with `limit`, against the whole encoding:
    /// `false` exactly when the whole would reach `limit`, and the ids are
    /// always a prefix of the whole. Returns how many ids were kept.
    fn check_limit(
        t: &Qwen4Tokenizer,
        text: &str,
        specials: bool,
        before: &[u32],
        limit: usize,
    ) -> usize {
        let encode = |out: &mut Vec<u32>, limit| {
            if specials {
                t.encode_with_specials_into(text, out, limit).unwrap()
            } else {
                t.encode_ordinary_into(text, out, limit).unwrap()
            }
        };
        let mut whole = before.to_vec();
        assert!(encode(&mut whole, usize::MAX));
        let mut out = before.to_vec();
        let more = encode(&mut out, limit);
        assert_eq!(more, whole.len() < limit, "limit {limit}");
        assert!(out.len() <= limit.max(before.len()), "limit {limit}");
        assert_eq!(out[..], whole[..out.len()], "limit {limit}");
        if more {
            assert_eq!(out, whole);
        }
        out.len()
    }

    #[test]
    fn longest_pinned_token_is_128_spaces() {
        let t = pinned();
        assert_eq!(t.longest, 128);
        let id = t.encode_ordinary(&" ".repeat(128)).unwrap();
        assert_eq!(id.len(), 1);
        assert_eq!(t.token_bytes(id[0]).unwrap().len(), t.longest);
    }

    /// A piece that cannot fit the remaining ids is refused before any of it
    /// is merged or kept; a limit it fits within encodes it whole.
    #[test]
    fn huge_piece_with_few_ids_left_is_refused_unmerged() {
        let t = pinned();
        let word = "a".repeat(200_000);
        let whole = t.encode_ordinary(&word).unwrap();
        // The bound: fewer than 200,000 / 128 ids left.
        let bound = word.len().div_ceil(t.longest);
        for limit in [1, 2, 3, 64, bound - 1] {
            let mut out = Vec::new();
            assert!(!t.encode_ordinary_into(&word, &mut out, limit).unwrap());
            assert!(out.is_empty(), "limit {limit}");
        }
        // From the bound on, the piece is merged and its ids kept up to the limit.
        for limit in [bound, bound + 1, whole.len() / 2] {
            assert_eq!(check_limit(t, &word, false, &[], limit), limit);
        }
        for limit in [whole.len(), whole.len() + 1, usize::MAX] {
            check_limit(t, &word, false, &[], limit);
        }
        // Ids already held count against the limit.
        let held = t.encode_ordinary("held").unwrap();
        let mut out = held.clone();
        assert!(
            !t.encode_ordinary_into(&word, &mut out, held.len() + 1)
                .unwrap()
        );
        assert_eq!(out, held);
        // After a special token, and after ordinary pieces before it.
        let text = format!("x y<|im_end|>{word}");
        let mut out = Vec::new();
        assert!(!t.encode_with_specials_into(&text, &mut out, 10).unwrap());
        assert_eq!(out, t.encode_with_specials("x y<|im_end|>").unwrap());
        check_limit(t, &text, true, &[], whole.len() + out.len() + 1);
    }

    /// At the bound itself: a run of spaces tiles into longest tokens, so
    /// `k` of them fill exactly `k` ids and are not refused early.
    #[test]
    fn refusal_bound_is_exact_at_the_longest_token() {
        let t = pinned();
        for (text, before) in [
            (" ".repeat(256), vec![]),
            (" ".repeat(257), vec![]),
            (" ".repeat(128 * 5), vec![1, 2]),
            ("-".repeat(1000), vec![]),
            (format!("{}x", " ".repeat(384)), vec![]),
            ("héllo wörld, 你好世界 123 \n\n  end".into(), vec![7]),
        ] {
            let whole = before.len() + t.encode_ordinary(&text).unwrap().len();
            for limit in 0..=whole + 2 {
                check_limit(t, &text, false, &before, limit);
                check_limit(t, &text, true, &before, limit);
            }
        }
        // 256 spaces are two ids: one left refuses unmerged, two keeps both.
        let spaces = " ".repeat(256);
        assert_eq!(t.encode_ordinary(&spaces).unwrap().len(), 2);
        let mut out = Vec::new();
        assert!(!t.encode_ordinary_into(&spaces, &mut out, 1).unwrap());
        assert!(out.is_empty());
        assert!(!t.encode_ordinary_into(&spaces, &mut out, 2).unwrap());
        assert_eq!(out.len(), 2);
    }

    proptest! {
        /// Any positive limit, over text of long runs that merge into long tokens.
        #[test]
        fn limited_encoding_is_a_prefix_of_the_whole(
            parts in proptest::collection::vec(
                (proptest::sample::select(vec![" ", "-", "a", "/", "\n", "é", "<|im_end|>", "1"]), 1usize..300),
                1..6,
            ),
            // Not 0: a special token is kept past it (the prompt encoders
            // refuse a zero limit before encoding).
            limit in 1usize..40,
        ) {
            let text: String = parts.iter().map(|(s, n)| s.repeat(*n)).collect();
            let t = pinned();
            check_limit(t, &text, false, &[], limit);
            check_limit(t, &text, true, &[], limit);
        }
    }

    #[test]
    fn base64_is_strict() {
        assert_eq!(base64_decode("IQ==").unwrap(), b"!");
        assert_eq!(base64_decode("aGVsbG8=").unwrap(), b"hello");
        assert_eq!(base64_decode("AAAA").unwrap(), [0, 0, 0]);
        for bad in ["", "IQ=", "I===", "IR==", "IQ==IQ==", "I Q=", "aGVsbG8"] {
            assert_eq!(base64_decode(bad), None, "{bad:?}");
        }
    }
}
