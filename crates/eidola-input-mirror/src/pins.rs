//! The SHA-256 each `/http/` URL is pinned to.
//!
//! The proxy publishes `/http/` content only when it matches a pin, so that
//! an upstream can never get bytes into the mirror that no build would
//! accept. A request names its pin itself (`/http/sha256:<hex>/<url>`), as
//! the downloads CI makes on the runner do; a Containerfile `ADD`, which
//! BuildKit requests by its URL alone, is pinned by its `--checksum`, which
//! reaches the proxy in a pins file (`scripts/check-containerfile-fetch.py
//! --pins`).

use std::collections::HashMap;
use std::path::Path;

use anyhow::{Context as _, bail};
use reqwest::Url;

/// URLs and the SHA-256s they are pinned to, read from lines of
/// `<hex sha256> <url>`. A URL may be pinned more than once (two
/// Containerfiles may fetch it), and its content may then match any of them.
#[derive(Clone, Debug, Default)]
pub struct Pins(HashMap<String, Vec<String>>);

impl Pins {
    /// Parses a pins file's text. Blank lines and lines starting with `#`
    /// are skipped.
    pub fn parse(text: &str) -> anyhow::Result<Self> {
        let mut pins = Self::default();
        for (n, line) in text.lines().enumerate() {
            let line = line.trim();
            if line.is_empty() || line.starts_with('#') {
                continue;
            }
            let (hex, url) = line
                .split_once(char::is_whitespace)
                .with_context(|| format!("line {}: not `<sha256> <url>`", n + 1))?;
            if !is_sha256_hex(hex) {
                bail!("line {}: {hex} is not a lowercase hex SHA-256", n + 1);
            }
            let url =
                Url::parse(url.trim()).with_context(|| format!("line {}: not a URL", n + 1))?;
            let hexes = pins.0.entry(url.into()).or_default();
            if !hexes.iter().any(|h| h == hex) {
                hexes.push(hex.to_owned());
            }
        }
        Ok(pins)
    }

    pub fn load(path: &Path) -> anyhow::Result<Self> {
        let text = std::fs::read_to_string(path)
            .with_context(|| format!("reading the pins {}", path.display()))?;
        Self::parse(&text).with_context(|| format!("{}", path.display()))
    }

    /// The SHA-256s `url` is pinned to; none if it is not pinned.
    pub fn get(&self, url: &Url) -> &[String] {
        self.0
            .get(url.as_str())
            .map(Vec::as_slice)
            .unwrap_or_default()
    }
}

/// Whether `hex` is a SHA-256 as pins write it: 64 lowercase hex digits.
pub fn is_sha256_hex(hex: &str) -> bool {
    hex.len() == 64 && hex.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_pins() {
        let a = "a".repeat(64);
        let b = "b".repeat(64);
        let pins = Pins::parse(&format!(
            "# Containerfile ADDs\n\n{a}  https://example.org/x.tar.gz\n{b} https://example.org/x.tar.gz\n{a} https://example.org/x.tar.gz\n"
        ))
        .unwrap();
        let url = Url::parse("https://example.org/x.tar.gz").unwrap();
        assert_eq!(pins.get(&url), [a.clone(), b]);
        // URLs are compared as parsed, so one spelling finds the other's pins.
        assert_eq!(
            pins.get(&Url::parse("HTTPS://EXAMPLE.org:443/x.tar.gz").unwrap()),
            pins.get(&url)
        );
        assert!(
            pins.get(&Url::parse("https://example.org/y").unwrap())
                .is_empty()
        );

        for bad in [
            "https://example.org/x",
            &format!("{} https://example.org/x", "A".repeat(64)),
            &format!("{} https://example.org/x", "a".repeat(63)),
            &format!("{a} not a url"),
        ] {
            assert!(Pins::parse(bad).is_err(), "{bad}");
        }
    }
}
