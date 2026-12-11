//! Nix binary caches under `/nix/`: a substituter in front of cache.nixos.org
//! for the Nix builds, and `/nix/upload/`, which `nix copy --to` fills the
//! mirror through.
//!
//! A binary cache is plain HTTP: `nix-cache-info`, one `<hash>.narinfo` per
//! store path, and the file each narinfo names, a compressed NAR named by a
//! SHA-256 (`nar/<nix32>.nar[.xz|.zst|…]`): of the file itself, as `nix copy`
//! names them, or of the NAR inside it, as cache.nixos.org now does. Either
//! way a NAR's URL never changes what it serves, so the mirror's pointer for
//! it is read first, and cache.nixos.org only when the mirror does not hold
//! it. The proxy cannot hold a compressed file to the hash of what it
//! decompresses to; Nix does, for every NAR, against the narinfo's `NarHash`.
//!
//! A narinfo is handled like a `/http/` URL: cache.nixos.org first, with the
//! mirror's pointer for its cache.nixos.org URL as the fallback and as the only
//! source in mirror-only mode. A store path that no source has is not a miss:
//! Nix asks for every path before it builds it, and builds what no substituter
//! has. Nothing a narinfo says is taken on trust. Nix accepts a store path from
//! a substituter only when a key it trusts (cache.nixos.org's) signed it, or
//! when the path is content-addressed and its name is the hash of its
//! contents; and it holds the NAR to the narinfo's hash. A wrong narinfo can
//! make a build fail, or build a path itself, but cannot change what it
//! builds.
//!
//! What cache.nixos.org does not have, a build fetches itself: sources,
//! toolchains, crates, flake inputs. Each is content-addressed by the hash its
//! source pins. In read-write mode `/nix/upload/` takes them, as a binary cache
//! `nix copy --to` writes: a narinfo counts as present there when the mirror
//! holds it and its NAR; a NAR is stored when it hashes to its name, as
//! `nix copy` names them; a narinfo when it names the store path its URL does,
//! its NAR is in the mirror, and it carries a content address or a signature
//! for Nix to check. Both are keyed by their URLs on cache.nixos.org, where
//! the substituter looks them up.

use std::sync::Arc;

use axum::body::Body;
use axum::http::{Method, StatusCode};
use axum::response::{IntoResponse, Response};
use futures_util::TryStreamExt as _;
use reqwest::Url;

use super::{Lookup, Mode, Proxy, blob_key, parse_hex_digest, serve, url_key};
use crate::record::{Event, Source};
use crate::spool::Spooled;
use crate::store::Store;

/// What every binary cache here answers to `nix-cache-info`.
const CACHE_INFO: &str = "StoreDir: /nix/store\nWantMassQuery: 1\nPriority: 40\n";

/// Largest narinfo accepted for upload.
const NARINFO_LIMIT: u64 = 1024 * 1024;

impl<S: Store> Proxy<S> {
    /// `GET`/`HEAD /nix/<rest>`.
    pub(super) async fn nix(self: &Arc<Self>, rest: &str, head: bool) -> Response {
        if rest == "nix-cache-info" {
            return CACHE_INFO.into_response();
        }
        if let Some(hash) = parse_narinfo(rest) {
            return match self.narinfo_url(hash) {
                Some(url) => {
                    self.serve_url(
                        format!("/nix/{rest}"),
                        url.to_string(),
                        url,
                        Lookup::Optional,
                        None,
                        head,
                    )
                    .await
                }
                None => (StatusCode::NOT_FOUND, "not a narinfo\n").into_response(),
            };
        }
        if let Some(file) = rest.strip_prefix("nar/")
            && is_nar_file(file)
            && let Some(url) = self.nar_url(file)
        {
            return self.nar(format!("/nix/{rest}"), url, head).await;
        }
        (StatusCode::NOT_FOUND, "not in a binary cache\n").into_response()
    }

    /// A NAR at its cache.nixos.org `url`: the mirror's copy, or, outside
    /// mirror-only mode, cache.nixos.org's, stored in read-write mode.
    async fn nar(self: &Arc<Self>, request: String, url: Url, head: bool) -> Response {
        let target = url.to_string();
        let fail = |status: StatusCode, why: &str| (status, format!("{why}\n")).into_response();
        match self.mirror_url(&target).await {
            Ok(Some((key, content))) => {
                tracing::info!(%request, %key, "served from the mirror");
                self.record(Event::Served {
                    request,
                    source: Source::Mirror,
                    sha256: content.sha256.clone(),
                    size: content.len,
                    key,
                    url: Some(target),
                });
                return serve(&content, "application/x-nix-nar", None, head).await;
            }
            Ok(None) => {}
            Err(error) => {
                tracing::warn!(%request, error = format!("{error:#}"), "reading the mirror");
                if self.mode == Mode::MirrorOnly {
                    return self.miss(
                        request,
                        format!("mirror unavailable: {error:#}"),
                        fail(StatusCode::BAD_GATEWAY, "mirror unavailable"),
                    );
                }
            }
        }
        if self.mode == Mode::MirrorOnly {
            return self.miss(
                request,
                "not in the mirror".into(),
                fail(StatusCode::NOT_FOUND, "not in the mirror"),
            );
        }
        let content = match self.fetch_or_status(url).await {
            Ok(Ok(content)) => content,
            Ok(Err(status)) => {
                return self.miss(
                    request,
                    format!("upstream: {status}"),
                    fail(status, "upstream refused"),
                );
            }
            Err(error) => {
                return self.miss(
                    request,
                    format!("upstream: {error:#}"),
                    fail(StatusCode::BAD_GATEWAY, "upstream failed"),
                );
            }
        };
        tracing::info!(%request, "served from upstream");
        self.record(Event::Served {
            request,
            source: Source::Upstream,
            sha256: content.sha256.clone(),
            size: content.len,
            key: blob_key("cache", &content.sha256),
            url: Some(target.clone()),
        });
        if self.mode == Mode::ReadWrite {
            let this = self.clone();
            let stored = content.clone();
            self.uploads.spawn(async move {
                this.store_url(&target, stored).await;
            });
        }
        serve(&content, "application/x-nix-nar", None, head).await
    }

    /// `/nix/upload/<rest>`: `GET`/`HEAD` answer what the mirror holds, `PUT`
    /// adds to it (read-write mode only).
    pub(super) async fn nix_upload(
        self: &Arc<Self>,
        rest: &str,
        method: &Method,
        body: Body,
    ) -> Response {
        let head = method == Method::HEAD;
        match (method, rest) {
            (&Method::GET | &Method::HEAD, "nix-cache-info") => CACHE_INFO.into_response(),
            (&Method::GET | &Method::HEAD, _) => match parse_narinfo(rest) {
                Some(hash) => self.held_narinfo(hash, head).await,
                None => (StatusCode::NOT_FOUND, "not held\n").into_response(),
            },
            (&Method::PUT, _) => {
                if self.mode != Mode::ReadWrite {
                    return (
                        StatusCode::FORBIDDEN,
                        format!("uploads need read-write mode; the proxy is {}\n", self.mode),
                    )
                        .into_response();
                }
                let spooled = match self
                    .spool
                    .from_stream(body.into_data_stream().map_err(std::io::Error::other))
                    .await
                {
                    Ok(spooled) => spooled,
                    Err(error) => {
                        tracing::error!(error = format!("{error:#}"), "spooling an upload");
                        return StatusCode::INTERNAL_SERVER_ERROR.into_response();
                    }
                };
                if let Some(file) = rest.strip_prefix("nar/").filter(|f| is_nar_file(f)) {
                    self.upload_nar(rest, file, spooled).await
                } else if let Some(hash) = parse_narinfo(rest) {
                    self.upload_narinfo(rest, hash, spooled).await
                } else {
                    (
                        StatusCode::BAD_REQUEST,
                        "only NARs and narinfos are stored\n",
                    )
                        .into_response()
                }
            }
            _ => StatusCode::METHOD_NOT_ALLOWED.into_response(),
        }
    }

    /// Where cache.nixos.org serves the narinfo of the store path `hash`;
    /// the mirror keys the narinfo's pointer by this URL whichever source it
    /// came from.
    fn narinfo_url(&self, hash: &str) -> Option<Url> {
        self.upstreams
            .nix_cache
            .join(&format!("{hash}.narinfo"))
            .ok()
    }

    /// Where cache.nixos.org serves the NAR file `file`; the mirror keys the
    /// NAR's pointer by this URL whichever source it came from.
    fn nar_url(&self, file: &str) -> Option<Url> {
        self.upstreams.nix_cache.join(&format!("nar/{file}")).ok()
    }

    /// Whether the mirror holds the NAR file `file`: a pointer for its URL,
    /// and the content it names. Only the pointer is read, not the content.
    async fn holds_nar(&self, file: &str) -> anyhow::Result<bool> {
        let Some(url) = self.nar_url(file) else {
            return Ok(false);
        };
        for tier in super::TIERS {
            let Some(pointer) = self
                .store
                .fetch(&url_key(tier, url.as_str()), &self.spool)
                .await?
            else {
                continue;
            };
            let Some(hex) = pointer.read(128).await?.and_then(|p| parse_hex_digest(&p)) else {
                continue;
            };
            for content_tier in super::TIERS {
                if self.store.exists(&blob_key(content_tier, &hex)).await? {
                    return Ok(true);
                }
            }
        }
        Ok(false)
    }

    /// The mirror's narinfo for `hash`, when the mirror also holds its NAR.
    async fn held_narinfo(self: &Arc<Self>, hash: &str, head: bool) -> Response {
        let Some(url) = self.narinfo_url(hash) else {
            return (StatusCode::NOT_FOUND, "not held\n").into_response();
        };
        let narinfo = match self.mirror_url(url.as_str()).await {
            Ok(Some((_, narinfo))) => narinfo,
            Ok(None) => return (StatusCode::NOT_FOUND, "not held\n").into_response(),
            Err(error) => {
                tracing::warn!(%url, error = format!("{error:#}"), "reading the mirror");
                return (StatusCode::BAD_GATEWAY, "mirror unavailable\n").into_response();
            }
        };
        let fields = match narinfo.read(NARINFO_LIMIT).await {
            Ok(Some(bytes)) => Narinfo::parse(&bytes),
            _ => None,
        };
        let Some(file) = fields.and_then(|f| f.nar) else {
            return (StatusCode::NOT_FOUND, "not held\n").into_response();
        };
        match self.holds_nar(&file).await {
            Ok(true) => serve(&narinfo, "text/x-nix-narinfo", None, head).await,
            Ok(false) => (StatusCode::NOT_FOUND, "not held\n").into_response(),
            Err(error) => {
                tracing::warn!(error = format!("{error:#}"), "reading the mirror");
                (StatusCode::BAD_GATEWAY, "mirror unavailable\n").into_response()
            }
        }
    }

    async fn upload_nar(self: &Arc<Self>, rest: &str, file: &str, content: Spooled) -> Response {
        let named = file
            .split_once('.')
            .and_then(|(hash, _)| nix32_sha256(hash));
        if named.as_deref() != Some(content.sha256.as_str()) {
            return (
                StatusCode::BAD_REQUEST,
                format!("{rest} hashes to sha256:{}\n", content.sha256),
            )
                .into_response();
        }
        let Some(url) = self.nar_url(file) else {
            return (StatusCode::BAD_REQUEST, "not a NAR\n").into_response();
        };
        if self.store_url(url.as_str(), content).await {
            StatusCode::OK.into_response()
        } else {
            (StatusCode::BAD_GATEWAY, "the mirror refused it\n").into_response()
        }
    }

    async fn upload_narinfo(
        self: &Arc<Self>,
        rest: &str,
        hash: &str,
        content: Spooled,
    ) -> Response {
        let bad = |why: &str| (StatusCode::BAD_REQUEST, format!("{rest}: {why}\n")).into_response();
        let fields = match content.read(NARINFO_LIMIT).await {
            Ok(Some(bytes)) => Narinfo::parse(&bytes),
            _ => None,
        };
        let Some(fields) = fields else {
            return bad("not a narinfo");
        };
        if fields.store_hash.as_deref() != Some(hash) {
            return bad("names another store path");
        }
        let Some(file) = fields.nar else {
            return bad("names no NAR");
        };
        if !fields.checkable {
            return bad("has neither a content address nor a signature");
        }
        if !matches!(self.holds_nar(&file).await, Ok(true)) {
            return bad("its NAR is not in the mirror");
        }
        let Some(url) = self.narinfo_url(hash) else {
            return bad("not a narinfo");
        };
        if self.store_url(url.as_str(), content).await {
            StatusCode::OK.into_response()
        } else {
            (StatusCode::BAD_GATEWAY, "the mirror refused it\n").into_response()
        }
    }
}

/// The fields of a narinfo this module reads.
#[derive(Debug, Default, PartialEq, Eq)]
struct Narinfo {
    /// The store path's hash part, from `StorePath`.
    store_hash: Option<String>,
    /// The NAR file `URL` names, under `nar/`.
    nar: Option<String>,
    /// Whether it carries a `CA` or a `Sig` line.
    checkable: bool,
}

impl Narinfo {
    fn parse(bytes: &[u8]) -> Option<Self> {
        let text = std::str::from_utf8(bytes).ok()?;
        let mut fields = Narinfo::default();
        for line in text.lines() {
            let Some((key, value)) = line.split_once(": ") else {
                continue;
            };
            match key {
                "StorePath" => {
                    let base = value.strip_prefix("/nix/store/")?;
                    let hash = base.get(..32)?;
                    if parse_store_hash(hash) && base.as_bytes().get(32) == Some(&b'-') {
                        fields.store_hash = Some(hash.to_owned());
                    }
                }
                "URL" => {
                    fields.nar = value
                        .strip_prefix("nar/")
                        .filter(|f| is_nar_file(f))
                        .map(str::to_owned);
                }
                "CA" | "Sig" => fields.checkable = true,
                _ => {}
            }
        }
        Some(fields)
    }
}

/// `<hash>.narinfo`'s hash part.
fn parse_narinfo(rest: &str) -> Option<&str> {
    rest.strip_suffix(".narinfo")
        .filter(|h| parse_store_hash(h))
}

/// A store path's hash part: 32 characters of Nix's base-32 alphabet.
fn parse_store_hash(hash: &str) -> bool {
    hash.len() == 32 && hash.bytes().all(|b| NIX32.contains(&b))
}

/// A NAR file's name: a SHA-256 in Nix's base 32, then `.nar`, optionally
/// with a compression suffix.
fn is_nar_file(file: &str) -> bool {
    let Some((hash, extension)) = file.split_once('.') else {
        return false;
    };
    matches!(
        extension,
        "nar" | "nar.xz" | "nar.zst" | "nar.bz2" | "nar.br" | "nar.gz" | "nar.lz4" | "nar.lzip"
    ) && nix32_sha256(hash).is_some()
}

/// Nix's base-32 alphabet (no `e`, `o`, `u`, `t`).
const NIX32: &[u8; 32] = b"0123456789abcdfghijklmnpqrsvwxyz";

/// The hex form of a SHA-256 written in Nix's base 32: 52 digits, least
/// significant last, packed little-endian five bits at a time.
fn nix32_sha256(text: &str) -> Option<String> {
    let digits = text.as_bytes();
    if digits.len() != 52 {
        return None;
    }
    let mut bytes = [0u8; 32];
    for (n, &c) in digits.iter().rev().enumerate() {
        let digit = NIX32.iter().position(|&a| a == c)? as u16;
        let (i, j) = (n * 5 / 8, n * 5 % 8);
        let shifted = digit << j;
        bytes[i] |= shifted as u8;
        let carry = (shifted >> 8) as u8;
        if i + 1 < bytes.len() {
            bytes[i + 1] |= carry;
        } else if carry != 0 {
            return None;
        }
    }
    Some(hex::encode(bytes))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decodes_nix32() {
        assert_eq!(
            nix32_sha256("1m87d40rflan2zcq69c3q7ljzcj3a2x7bk7xfj22690kb1533wr2").as_deref(),
            Some("22f3314a581324238474fdcc75ba5043b22fe9c1832583d917565197016907d5")
        );
        assert_eq!(
            nix32_sha256("0080000000000000000000000000000000000000000000000000").as_deref(),
            Some("0000000000000000000000000000000000000000000000000000000000000001")
        );
        assert_eq!(
            nix32_sha256("1zzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzz").as_deref(),
            Some("ffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff")
        );
        assert_eq!(
            nix32_sha256("1000000000000000000000000000000000000000000000000001").as_deref(),
            Some("0100000000000000000000000000000000000000000000000000000000000080")
        );
        // More than 256 bits, a letter outside the alphabet, a short hash.
        assert_eq!(
            nix32_sha256("2000000000000000000000000000000000000000000000000000"),
            None
        );
        assert_eq!(
            nix32_sha256("e000000000000000000000000000000000000000000000000000"),
            None
        );
        assert_eq!(nix32_sha256("1m87d40r"), None);
    }

    #[test]
    fn parses_paths() {
        let nar = "1m87d40rflan2zcq69c3q7ljzcj3a2x7bk7xfj22690kb1533wr2";
        assert!(is_nar_file(&format!("{nar}.nar.xz")));
        assert!(is_nar_file(&format!("{nar}.nar")));
        assert!(!is_nar_file(&format!("{nar}.tar")));
        assert!(!is_nar_file(&format!("{nar}.nar.xz/x")));
        assert!(!is_nar_file("../x.nar"));
        assert_eq!(
            parse_narinfo("184as4ansdrqycvrial4bzlpkc3942wi.narinfo"),
            Some("184as4ansdrqycvrial4bzlpkc3942wi")
        );
        assert_eq!(
            parse_narinfo("184as4ansdrqycvrial4bzlpkc3942wu.narinfo"),
            None
        );
        assert_eq!(parse_narinfo("../x.narinfo"), None);
    }

    #[test]
    fn parses_narinfos() {
        let narinfo = "StorePath: /nix/store/184as4ansdrqycvrial4bzlpkc3942wi-src\n\
            URL: nar/1m87d40rflan2zcq69c3q7ljzcj3a2x7bk7xfj22690kb1533wr2.nar.xz\n\
            Compression: xz\n\
            FileHash: sha256:1m87d40rflan2zcq69c3q7ljzcj3a2x7bk7xfj22690kb1533wr2\n\
            FileSize: 168\n\
            NarHash: sha256:0addczm9fjxkwraq3rf9z66ndy1w8scg7pi05xdyf4rjpl2h73gj\n\
            NarSize: 288\n\
            References: \n\
            CA: fixed:r:sha256:0addczm9fjxkwraq3rf9z66ndy1w8scg7pi05xdyf4rjpl2h73gj\n";
        assert_eq!(
            Narinfo::parse(narinfo.as_bytes()),
            Some(Narinfo {
                store_hash: Some("184as4ansdrqycvrial4bzlpkc3942wi".into()),
                nar: Some("1m87d40rflan2zcq69c3q7ljzcj3a2x7bk7xfj22690kb1533wr2.nar.xz".into()),
                checkable: true,
            })
        );
        let elsewhere = narinfo.replace("URL: nar/", "URL: ../");
        assert_eq!(Narinfo::parse(elsewhere.as_bytes()).unwrap().nar, None);
        let unchecked = narinfo.replace("CA: ", "Deriver: ");
        assert!(!Narinfo::parse(unchecked.as_bytes()).unwrap().checkable);
    }
}
