//! What a GGUF file says about itself, read from the head of its header.
//!
//! Only the metadata detection shows is read — `general.architecture`,
//! `general.name` and `general.file_type` — and only while it is cheap:
//! writers put the `general.*` keys first, so the reader stops at the first
//! `tokenizer.*` key (whose vocabulary arrays run to megabytes), after a
//! bounded number of keys, or at a bounded number of bytes, whichever comes
//! first. A key not reached reads as absent.

use std::io::{self, Read};

/// The file magic: `GGUF`, little-endian.
pub(crate) const MAGIC: &[u8; 4] = b"GGUF";

/// How much of a header the reader may consume.
const MAX_HEADER_BYTES: u64 = 4 << 20;
/// How many metadata keys it may walk.
const MAX_KEYS: u64 = 256;
/// The longest string it will hold.
const MAX_STRING_BYTES: u64 = 64 << 10;

/// What the header says, as far as it was read.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct GgufInfo {
    pub(crate) architecture: Option<String>,
    pub(crate) name: Option<String>,
    /// `general.file_type` spelled as llama.cpp names it (`Q4_K_M`).
    pub(crate) quantization: Option<String>,
}

impl GgufInfo {
    /// Whether this is a multimodal projector rather than a language model:
    /// a file llama.cpp loads beside a model (`--mmproj`), never as one.
    pub(crate) fn is_projector(&self) -> bool {
        self.architecture.as_deref() == Some("clip")
    }
}

/// Read the header of a GGUF stream. `Err` when the stream is not GGUF (no
/// magic, an unknown version); a header cut short or past the bounds above
/// answers what it had read by then.
pub(crate) fn read_info(reader: impl Read) -> io::Result<GgufInfo> {
    let mut r = Bounded {
        inner: reader,
        left: MAX_HEADER_BYTES,
    };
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
                if r.skip_value(kind).is_err() {
                    break;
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
        if info.architecture.is_some() && info.name.is_some() && info.quantization.is_some() {
            break;
        }
    }
    Ok(info)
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
                match item {
                    U8 | I8 | BOOL => self.skip(count),
                    U16 | I16 => self.skip(count.saturating_mul(2)),
                    U32 | I32 | F32 => self.skip(count.saturating_mul(4)),
                    U64 | I64 | F64 => self.skip(count.saturating_mul(8)),
                    // An array of arrays is no GGUF llama.cpp reads, and
                    // refusing it keeps the walk one level deep.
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
            other => Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("unknown metadata type {other}"),
            )),
        }
    }
}

/// A GGUF header holding `entries`, for tests: each entry a key and either a
/// string value or a `u32`.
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
        }
    }
    out
}

#[cfg(test)]
pub(crate) enum TestValue {
    Str(&'static str),
    U32(u32),
    Strings(&'static [&'static str]),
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
        ]);
        assert_eq!(
            read_info(&bytes[..]).unwrap(),
            GgufInfo {
                architecture: Some("qwen3".into()),
                name: Some("Qwen3 8B".into()),
                quantization: Some("Q4_K_M".into()),
            }
        );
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
