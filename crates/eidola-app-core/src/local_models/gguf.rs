//! What a GGUF file says about itself, read from the head of its header.
//!
//! What is read is the metadata detection shows — `general.architecture`,
//! `general.name` and `general.file_type` — and the integers the architecture's
//! own keys hold, which say how the model is built ([`GgufInfo::numbers`]).
//! Writers put both before the tokenizer, so the reader stops at the first
//! `tokenizer.*` key (whose vocabulary arrays run to megabytes), after a
//! bounded number of keys, or at a bounded number of bytes, whichever comes
//! first. A key not reached reads as absent.

use std::collections::BTreeMap;
use std::io::{self, Read};

/// The file magic: `GGUF`, little-endian.
pub(crate) const MAGIC: &[u8; 4] = b"GGUF";

/// How much of a header the reader may consume.
const MAX_HEADER_BYTES: u64 = 4 << 20;
/// How much of a header [`read_split`] may consume: a split set's keys are
/// written last, after the vocabulary.
const MAX_SPLIT_HEADER_BYTES: u64 = 128 << 20;
/// How many metadata keys it may walk.
const MAX_KEYS: u64 = 256;
/// The longest string it will hold.
const MAX_STRING_BYTES: u64 = 64 << 10;
/// The longest array of integers it will hold: one for each layer.
const MAX_NUMBERS: u64 = 4096;

/// What the header says, as far as it was read.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct GgufInfo {
    pub(crate) architecture: Option<String>,
    pub(crate) name: Option<String>,
    /// `general.file_type` spelled as llama.cpp names it (`Q4_K_M`).
    pub(crate) quantization: Option<String>,
    /// Every other key's value that is an integer, a flag (0 or 1), or an
    /// array of either, by the key; a lone value is an array of one.
    numbers: BTreeMap<String, Vec<u64>>,
}

impl GgufInfo {
    /// The integers the architecture's own key `name` holds
    /// (`<architecture>.<name>`), at least one.
    pub(crate) fn numbers(&self, name: &str) -> Option<&[u64]> {
        let key = format!("{}.{name}", self.architecture.as_deref()?);
        self.numbers.get(&key).map(Vec::as_slice)
    }

    /// The one integer the architecture's own key `name` holds.
    pub(crate) fn number(&self, name: &str) -> Option<u64> {
        match self.numbers(name)? {
            [one] => Some(*one),
            _ => None,
        }
    }

    /// Whether this is a multimodal projector rather than a language model:
    /// a file llama.cpp loads beside a model (`--mmproj`), never as one.
    pub(crate) fn is_projector(&self) -> bool {
        self.architecture.as_deref() == Some("clip")
    }
}

/// The header of the file at `path`, or `None` where it cannot be read or is
/// not GGUF.
pub(crate) fn read_file(path: &std::path::Path) -> Option<GgufInfo> {
    let file = std::fs::File::open(path).ok()?;
    read_info(io::BufReader::new(file)).ok()
}

/// Read the header of a GGUF stream. `Err` when the stream is not GGUF (no
/// magic, an unknown version); a header cut short or past the bounds above
/// answers what it had read by then.
pub(crate) fn read_info(reader: impl Read) -> io::Result<GgufInfo> {
    let (mut r, keys) = Bounded::open(reader, MAX_HEADER_BYTES)?;
    let mut info = GgufInfo::default();
    for _ in 0..keys.min(MAX_KEYS) {
        let Ok(key) = r.string() else { break };
        if key.starts_with("tokenizer.") {
            break;
        }
        let Ok(kind) = r.u32() else { break };
        let value = match key.as_str() {
            "general.architecture" | "general.name" if kind == STRING => r.string().ok(),
            "general.file_type" if kind == U32 || kind == I32 => r.u32().ok().map(file_type_name),
            _ => {
                match r.numbers(kind) {
                    Ok(numbers) if numbers.is_empty() => {}
                    Ok(numbers) => {
                        info.numbers.insert(key, numbers);
                    }
                    Err(_) => break,
                }
                continue;
            }
        };
        let Some(value) = value else { break };
        match key.as_str() {
            "general.architecture" => info.architecture = Some(value),
            "general.name" => info.name = Some(value),
            _ => info.quantization = Some(value),
        }
    }
    Ok(info)
}

/// Which part of a split set the file at `path` says it is: its number, from
/// 1, and how many there are. `None` where it cannot be read, is not GGUF, or
/// says neither.
pub(crate) fn read_split(path: &std::path::Path) -> Option<(u64, u64)> {
    let file = std::fs::File::open(path).ok()?;
    split_of(io::BufReader::new(file)).ok()?
}

fn split_of(reader: impl Read) -> io::Result<Option<(u64, u64)>> {
    let (mut r, keys) = Bounded::open(reader, MAX_SPLIT_HEADER_BYTES)?;
    let (mut number, mut count) = (None, None);
    for _ in 0..keys {
        let key = r.string()?;
        let kind = r.u32()?;
        match key.as_str() {
            "split.no" => number = r.number(kind)?,
            "split.count" => count = r.number(kind)?,
            _ => r.skip_value(kind)?,
        }
        if let (Some(number), Some(count)) = (number, count) {
            return Ok(Some((number.saturating_add(1), count)));
        }
    }
    Ok(None)
}

const U8: u32 = 0;
const I8: u32 = 1;
const U16: u32 = 2;
const I16: u32 = 3;
const U32: u32 = 4;
const I32: u32 = 5;
const F32: u32 = 6;
const BOOL: u32 = 7;
const STRING: u32 = 8;
const ARRAY: u32 = 9;
const U64: u32 = 10;
const I64: u32 = 11;
const F64: u32 = 12;

/// llama.cpp's name for a `general.file_type` (`enum llama_ftype`).
fn file_type_name(file_type: u32) -> String {
    let name = match file_type {
        0 => "F32",
        1 => "F16",
        2 => "Q4_0",
        3 => "Q4_1",
        7 => "Q8_0",
        8 => "Q5_0",
        9 => "Q5_1",
        10 => "Q2_K",
        11 => "Q3_K_S",
        12 => "Q3_K_M",
        13 => "Q3_K_L",
        14 => "Q4_K_S",
        15 => "Q4_K_M",
        16 => "Q5_K_S",
        17 => "Q5_K_M",
        18 => "Q6_K",
        19 => "IQ2_XXS",
        20 => "IQ2_XS",
        21 => "Q2_K_S",
        22 => "IQ3_XS",
        23 => "IQ3_XXS",
        24 => "IQ1_S",
        25 => "IQ4_NL",
        26 => "IQ3_S",
        27 => "IQ3_M",
        28 => "IQ2_S",
        29 => "IQ2_M",
        30 => "IQ4_XS",
        31 => "IQ1_M",
        32 => "BF16",
        36 => "TQ1_0",
        37 => "TQ2_0",
        38 => "MXFP4_MOE",
        other => return format!("type {other}"),
    };
    name.to_string()
}

/// A reader that refuses to go past a byte budget.
struct Bounded<R> {
    inner: R,
    left: u64,
}

impl<R: Read> Read for Bounded<R> {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        if self.left == 0 {
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                "header past the read bound",
            ));
        }
        let max = buf.len().min(self.left as usize);
        let n = self.inner.read(&mut buf[..max])?;
        self.left -= n as u64;
        Ok(n)
    }
}

impl<R: Read> Bounded<R> {
    /// The reader past a GGUF file's fixed head, and how many metadata keys
    /// follow.
    fn open(inner: R, left: u64) -> io::Result<(Self, u64)> {
        let mut r = Bounded { inner, left };
        let mut magic = [0u8; 4];
        r.read_exact(&mut magic)?;
        if &magic != MAGIC {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "not a GGUF file",
            ));
        }
        let version = r.u32()?;
        if !(2..=3).contains(&version) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("unsupported GGUF version {version}"),
            ));
        }
        let _tensors = r.u64()?;
        let keys = r.u64()?;
        Ok((r, keys))
    }

    fn u32(&mut self) -> io::Result<u32> {
        let mut b = [0u8; 4];
        self.read_exact(&mut b)?;
        Ok(u32::from_le_bytes(b))
    }

    fn u64(&mut self) -> io::Result<u64> {
        let mut b = [0u8; 8];
        self.read_exact(&mut b)?;
        Ok(u64::from_le_bytes(b))
    }

    fn skip(&mut self, n: u64) -> io::Result<()> {
        let copied = io::copy(&mut self.by_ref().take(n), &mut io::sink())?;
        if copied < n {
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                "header cut short",
            ));
        }
        Ok(())
    }

    fn string(&mut self) -> io::Result<String> {
        let len = self.u64()?;
        if len > MAX_STRING_BYTES {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "string too long",
            ));
        }
        let mut b = vec![0u8; len as usize];
        self.read_exact(&mut b)?;
        Ok(String::from_utf8_lossy(&b).into_owned())
    }

    /// An integer's value, a flag's as 0 or 1; `None` for a value of another
    /// kind, of which nothing is read. A negative integer reads as 0.
    fn number(&mut self, kind: u32) -> io::Result<Option<u64>> {
        let (size, signed) = match kind {
            U8 | BOOL => (1, false),
            I8 => (1, true),
            U16 => (2, false),
            I16 => (2, true),
            U32 => (4, false),
            I32 => (4, true),
            U64 => (8, false),
            I64 => (8, true),
            _ => return Ok(None),
        };
        let mut b = [0u8; 8];
        self.read_exact(&mut b[..size])?;
        let negative = signed && b[size - 1] >> 7 == 1;
        Ok(Some(if negative { 0 } else { u64::from_le_bytes(b) }))
    }

    /// Read past a value, and give the integers it holds: none where it is of
    /// another kind, or an array longer than is held.
    fn numbers(&mut self, kind: u32) -> io::Result<Vec<u64>> {
        if kind != ARRAY {
            if let Some(number) = self.number(kind)? {
                return Ok(vec![number]);
            }
            self.skip_value(kind)?;
            return Ok(Vec::new());
        }
        let item = self.u32()?;
        let count = self.u64()?;
        let integers = !matches!(item, F32 | F64 | STRING | ARRAY);
        if !integers || count > MAX_NUMBERS {
            self.skip_array(item, count)?;
            return Ok(Vec::new());
        }
        let mut numbers = Vec::new();
        for _ in 0..count {
            let number = self.number(item)?.ok_or_else(|| {
                io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("unknown metadata type {item}"),
                )
            })?;
            numbers.push(number);
        }
        Ok(numbers)
    }

    fn skip_value(&mut self, kind: u32) -> io::Result<()> {
        match kind {
            U8 | I8 | BOOL => self.skip(1),
            U16 | I16 => self.skip(2),
            U32 | I32 | F32 => self.skip(4),
            U64 | I64 | F64 => self.skip(8),
            STRING => {
                let len = self.u64()?;
                self.skip(len)
            }
            ARRAY => {
                let item = self.u32()?;
                let count = self.u64()?;
                self.skip_array(item, count)
            }
            other => Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("unknown metadata type {other}"),
            )),
        }
    }

    fn skip_array(&mut self, item: u32, count: u64) -> io::Result<()> {
        match item {
            U8 | I8 | BOOL => self.skip(count),
            U16 | I16 => self.skip(count.saturating_mul(2)),
            U32 | I32 | F32 => self.skip(count.saturating_mul(4)),
            U64 | I64 | F64 => self.skip(count.saturating_mul(8)),
            // An array of arrays is no GGUF llama.cpp reads, and refusing it
            // keeps the walk one level deep.
            ARRAY => Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "nested metadata arrays",
            )),
            _ => {
                for _ in 0..count {
                    self.skip_value(item)?;
                }
                Ok(())
            }
        }
    }
}

/// A GGUF header holding `entries`, for tests: each entry a key and either a
/// string value, a `u32`, or an array of strings or flags.
#[cfg(test)]
pub(crate) fn header_for_test(entries: &[(&str, TestValue)]) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(MAGIC);
    out.extend_from_slice(&3u32.to_le_bytes());
    out.extend_from_slice(&0u64.to_le_bytes());
    out.extend_from_slice(&(entries.len() as u64).to_le_bytes());
    let string = |out: &mut Vec<u8>, s: &str| {
        out.extend_from_slice(&(s.len() as u64).to_le_bytes());
        out.extend_from_slice(s.as_bytes());
    };
    for (key, value) in entries {
        string(&mut out, key);
        match value {
            TestValue::Str(s) => {
                out.extend_from_slice(&STRING.to_le_bytes());
                string(&mut out, s);
            }
            TestValue::U32(v) => {
                out.extend_from_slice(&U32.to_le_bytes());
                out.extend_from_slice(&v.to_le_bytes());
            }
            TestValue::Strings(items) => {
                out.extend_from_slice(&ARRAY.to_le_bytes());
                out.extend_from_slice(&STRING.to_le_bytes());
                out.extend_from_slice(&(items.len() as u64).to_le_bytes());
                for item in *items {
                    string(&mut out, item);
                }
            }
            TestValue::Flags(items) => {
                out.extend_from_slice(&ARRAY.to_le_bytes());
                out.extend_from_slice(&BOOL.to_le_bytes());
                out.extend_from_slice(&(items.len() as u64).to_le_bytes());
                out.extend(items.iter().map(|item| u8::from(*item)));
            }
        }
    }
    out
}

#[cfg(test)]
pub(crate) enum TestValue {
    Str(&'static str),
    U32(u32),
    Strings(&'static [&'static str]),
    Flags(&'static [bool]),
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_general_keys_are_read_and_the_rest_skipped() {
        let bytes = header_for_test(&[
            ("general.architecture", TestValue::Str("qwen3")),
            ("general.type", TestValue::Str("model")),
            ("general.tags", TestValue::Strings(&["a", "bb"])),
            ("qwen3.context_length", TestValue::U32(40960)),
            ("general.name", TestValue::Str("Qwen3 8B")),
            ("general.file_type", TestValue::U32(15)),
            ("qwen3.sliding", TestValue::Flags(&[true, false])),
        ]);
        let info = read_info(&bytes[..]).unwrap();
        assert_eq!(info.architecture.as_deref(), Some("qwen3"));
        assert_eq!(info.name.as_deref(), Some("Qwen3 8B"));
        assert_eq!(info.quantization.as_deref(), Some("Q4_K_M"));
        // The architecture's integers, before and after the general keys.
        assert_eq!(info.number("context_length"), Some(40960));
        assert_eq!(info.numbers("sliding"), Some(&[1, 0][..]));
        assert_eq!(info.number("sliding"), None);
        assert_eq!(info.number("block_count"), None);
    }

    #[test]
    fn the_reader_stops_at_the_tokenizer_and_at_a_short_header() {
        let mut bytes = header_for_test(&[
            ("general.architecture", TestValue::Str("llama")),
            ("tokenizer.ggml.tokens", TestValue::Strings(&["x"])),
            ("general.name", TestValue::Str("never read")),
        ]);
        let info = read_info(&bytes[..]).unwrap();
        assert_eq!(info.architecture.as_deref(), Some("llama"));
        assert_eq!(info.name, None);
        // Cut inside the second key: what was read stands.
        bytes.truncate(75);
        assert_eq!(
            read_info(&bytes[..]).unwrap().architecture.as_deref(),
            Some("llama")
        );
    }

    /// A splitter writes a part's keys after the vocabulary, and a later
    /// part carries nothing else.
    #[test]
    fn a_split_part_says_which_it_is() {
        use TestValue::{Str, Strings, U32};
        let of = |entries: &[(&str, TestValue)]| split_of(&header_for_test(entries)[..]).unwrap();
        assert_eq!(
            of(&[
                ("general.architecture", Str("llama")),
                ("tokenizer.ggml.tokens", Strings(&["x", "yy"])),
                ("split.no", U32(0)),
                ("split.count", U32(3)),
            ]),
            Some((1, 3))
        );
        assert_eq!(
            of(&[("split.count", U32(3)), ("split.no", U32(2))]),
            Some((3, 3))
        );
        assert_eq!(of(&[("split.no", U32(2))]), None);
        assert_eq!(of(&[("general.architecture", Str("llama"))]), None);
        assert!(split_of(&b"<html>"[..]).is_err());
    }

    /// Arrays nested as deep as the byte bound allows end the walk instead
    /// of the stack: what was read before them stands.
    #[test]
    fn nested_arrays_end_the_walk() {
        let mut bytes = header_for_test(&[("general.architecture", TestValue::Str("llama"))]);
        // One more key than the helper wrote: the nested one.
        bytes[16..24].copy_from_slice(&2u64.to_le_bytes());
        bytes.extend_from_slice(&4u64.to_le_bytes());
        bytes.extend_from_slice(b"deep");
        bytes.extend_from_slice(&ARRAY.to_le_bytes());
        for _ in 0..300_000 {
            bytes.extend_from_slice(&ARRAY.to_le_bytes());
            bytes.extend_from_slice(&1u64.to_le_bytes());
        }
        bytes.extend_from_slice(&U8.to_le_bytes());
        bytes.extend_from_slice(&0u64.to_le_bytes());
        assert!(bytes.len() as u64 <= MAX_HEADER_BYTES);
        assert_eq!(
            read_info(&bytes[..]).unwrap().architecture.as_deref(),
            Some("llama")
        );
    }

    #[test]
    fn a_file_without_the_magic_is_not_gguf() {
        assert!(read_info(&b"GGML\x03\0\0\0"[..]).is_err());
        assert!(read_info(&b"GG"[..]).is_err());
    }

    #[test]
    fn a_projector_says_so() {
        let bytes = header_for_test(&[("general.architecture", TestValue::Str("clip"))]);
        assert!(read_info(&bytes[..]).unwrap().is_projector());
    }
}
