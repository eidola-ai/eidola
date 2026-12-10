//! crates.io's sparse registry under `/crates/`, for the image builds'
//! crate fetches (`oci/cargo-fetch.sh`).
//!
//! Cargo reads a sparse registry over plain HTTP: `config.json`, one index
//! file per package name, then each package from the download template
//! `config.json` names. The proxy answers `config.json` itself, with a
//! template that puts each package's SHA-256 in its download path
//! (`/crates/download/<name>/<version>/<sha256>`). Packages are therefore
//! digest-addressed content, like image blobs: served from the mirror when it
//! holds them, otherwise fetched from crates.io and held to that digest.
//! Cargo checks every package against `Cargo.lock` as well.
//!
//! Nothing in the tree pins the index files, and they change as versions are
//! published, so they are handled like `/http/` URLs: upstream first, with the
//! mirror's pointer for the URL as the fallback and as the only source in
//! mirror-only mode. Each is served with its content's SHA-256 as its `ETag`,
//! the same from either source: cargo uses a cached index file offline only if
//! it came with one. An index file decides nothing a build compiles. The image
//! builds fetch exactly what the lockfile names, holding the index to its
//! checksums, and build from each package's own manifest, so a wrong index
//! file can make a build fail but cannot change what it produces.

use std::sync::Arc;

use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use reqwest::Url;

use super::{Proxy, Tag, parse_hex_digest, serve};
use crate::spool::Spooled;
use crate::store::Store;

impl<S: Store> Proxy<S> {
    /// `/crates/<rest>`. `host` is the request's `Host`, which the download
    /// template in `config.json` names.
    pub(super) async fn crates(
        self: &Arc<Self>,
        rest: &str,
        host: Option<&str>,
        head: bool,
    ) -> Response {
        if rest == "config.json" {
            return config(host);
        }
        if let Some(download) = rest.strip_prefix("download/") {
            return match parse_download(download) {
                Some((name, version, hex)) => {
                    self.package(format!("/crates/{rest}"), name, version, &hex, head)
                        .await
                }
                None => (StatusCode::NOT_FOUND, "not a package download\n").into_response(),
            };
        }
        if !is_index_path(rest) {
            return (StatusCode::NOT_FOUND, "not an index file\n").into_response();
        }
        match self.upstreams.crates_index.join(rest) {
            Ok(url) => {
                self.serve_url(
                    format!("/crates/{rest}"),
                    url.to_string(),
                    url,
                    Tag::Content,
                    head,
                )
                .await
            }
            Err(_) => (StatusCode::NOT_FOUND, "not an index file\n").into_response(),
        }
    }

    async fn package(
        self: &Arc<Self>,
        request: String,
        name: &str,
        version: &str,
        hex: &str,
        head: bool,
    ) -> Response {
        // `+` (a version's build metadata) is literal in a path, but the
        // storage crates.io serves from reads it as a space.
        let file = format!("{name}/{name}-{}.crate", version.replace('+', "%2B"));
        let url = match self.upstreams.crates_download.join(&file) {
            Ok(url) => url,
            Err(_) => return (StatusCode::NOT_FOUND, "not a package download\n").into_response(),
        };
        let content = self
            .digest_content(
                request,
                hex,
                Some(url.to_string()),
                || self.fetch_package(url.clone()),
                |status, why| (status, format!("{}\n", why.message())).into_response(),
            )
            .await;
        match content {
            Ok(content) => serve(&content, "application/octet-stream", None, head).await,
            Err(response) => response,
        }
    }

    /// The package at `url`, or the status upstream refused with.
    async fn fetch_package(&self, url: Url) -> anyhow::Result<Result<Spooled, StatusCode>> {
        let response = self.client.get(url).send().await?;
        let status = response.status();
        if !status.is_success() {
            return Ok(Err(if status == StatusCode::NOT_FOUND {
                status
            } else {
                StatusCode::BAD_GATEWAY
            }));
        }
        Ok(Ok(self.spool.from_stream(response.bytes_stream()).await?))
    }
}

/// The registry's `config.json`: packages are downloaded from this proxy, by
/// name, version and the SHA-256 the index records for them.
fn config(host: Option<&str>) -> Response {
    let Some(host) = host.filter(|h| !h.is_empty() && !h.contains(['/', '"', '\\'])) else {
        return (StatusCode::BAD_REQUEST, "no Host\n").into_response();
    };
    let body = serde_json::json!({
        "dl": format!("http://{host}/crates/download/{{crate}}/{{version}}/{{sha256-checksum}}"),
    });
    (
        [(axum::http::header::CONTENT_TYPE, "application/json")],
        body.to_string(),
    )
        .into_response()
}

/// `<name>/<version>/<sha256>`, each part well formed.
fn parse_download(path: &str) -> Option<(&str, &str, String)> {
    let mut parts = path.split('/');
    let (name, version, hex) = (parts.next()?, parts.next()?, parts.next()?);
    if parts.next().is_some() {
        return None;
    }
    let name_ok = (1..=64).contains(&name.len())
        && name
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-'));
    let version_ok = (1..=128).contains(&version.len())
        && version.as_bytes()[0].is_ascii_digit()
        && version
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'-' | b'+'));
    (name_ok && version_ok).then_some(())?;
    Some((name, version, parse_hex_digest(hex.as_bytes())?))
}

/// A sparse index file's path: `1/<name>`, `2/<name>`, `3/<c>/<name>` or
/// `<ab>/<cd>/<name>`, lowercase as cargo requests it. No other path under
/// `/crates/` has that shape: `config.json` and `download/…` do not.
fn is_index_path(path: &str) -> bool {
    let parts: Vec<&str> = path.split('/').collect();
    let Some(&name) = parts.last() else {
        return false;
    };
    let name_ok = (1..=64).contains(&name.len())
        && name
            .bytes()
            .all(|b| matches!(b, b'a'..=b'z' | b'0'..=b'9' | b'_' | b'-'));
    name_ok
        && match (name.len(), parts.as_slice()) {
            (1, ["1", _]) | (2, ["2", _]) => true,
            (3, ["3", first, _]) => *first == &name[..1],
            (4.., [ab, cd, _]) => *ab == &name[..2] && *cd == &name[2..4],
            _ => false,
        }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_downloads_and_index_paths() {
        let hex = "ab".repeat(32);
        assert_eq!(
            parse_download(&format!("serde/1.0.230/{hex}")),
            Some(("serde", "1.0.230", hex.clone()))
        );
        assert!(parse_download(&format!("x/1.0.0+build.1/{hex}")).is_some());
        assert!(parse_download(&format!("../1.0.0/{hex}")).is_none());
        assert!(parse_download(&format!("serde/v1/{hex}")).is_none());
        assert!(parse_download("serde/1.0.0/abc").is_none());
        assert!(parse_download(&format!("serde/1.0.0/{hex}/x")).is_none());

        assert!(is_index_path("se/rd/serde"));
        assert!(is_index_path("3/u/url"));
        assert!(is_index_path("1/a"));
        assert!(!is_index_path("config.json"));
        assert!(!is_index_path("se/rd/../x"));
        assert!(!is_index_path("Se/rd/Serde"));
        assert!(!is_index_path("a/b/c/d"));
        assert!(is_index_path("dl/ib/dlib"));
        assert!(is_index_path("do/wn/download"));
        assert!(!is_index_path("se/rd/serdx/"));
        assert!(!is_index_path("xx/rd/serde"));
        assert!(!is_index_path("3/x/url"));
        assert!(!is_index_path("2/url"));
        assert!(!is_index_path("download/dlib/0.5.2"));
    }
}
