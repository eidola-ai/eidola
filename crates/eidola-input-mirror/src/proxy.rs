//! Request handling: the `/http/` fetch interface, the OCI pull API, the
//! crates.io registry (`crates`), the Nix binary caches (`nix`), and the
//! uploads that fill the mirror behind them.

mod crates;
mod nix;

use std::collections::HashMap;
use std::future::Future;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use axum::Router;
use axum::body::Body;
use axum::extract::{Request, State};
use axum::http::{HeaderMap, Method, StatusCode, header};
use axum::response::{IntoResponse, Response};
use reqwest::Url;
use serde::{Deserialize, Serialize};
use tokio::sync::{Notify, OnceCell};

use crate::destinations::UpstreamClient;
use crate::pins::{Pins, is_sha256_hex};
use crate::record::{Event, Recorder, Source};
use crate::registry::Registry;
use crate::spool::{Spool, Spooled};
use crate::store::Store;

/// How the proxy may use upstream and the mirror.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, clap::ValueEnum)]
#[serde(rename_all = "kebab-case")]
pub enum Mode {
    /// Misses are fetched upstream, verified, served and uploaded.
    ReadWrite,
    /// Misses are fetched upstream and served; nothing is written.
    ReadThrough,
    /// Only the mirror is read; a miss is an error.
    MirrorOnly,
}

impl std::fmt::Display for Mode {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Mode::ReadWrite => "read-write",
            Mode::ReadThrough => "read-through",
            Mode::MirrorOnly => "mirror-only",
        })
    }
}

/// The mirror's read tiers, in lookup order. Only `cache` is ever written.
const TIERS: [&str; 2] = ["release", "cache"];

/// The registry namespace mirrored (BuildKit names it in `?ns=`).
const NAMESPACE: &str = "docker.io";

/// Largest manifest read into memory to find its media type.
const MANIFEST_LIMIT: u64 = 4 * 1024 * 1024;

/// Content key of a SHA-256 in a tier.
fn blob_key(tier: &str, hex: &str) -> String {
    format!("{tier}/sha256/{hex}")
}

/// Pointer key of a URL in a tier: the hex SHA-256 of the URL as written.
fn url_key(tier: &str, url: &str) -> String {
    format!("{tier}/url/{}", crate::sha256_hex(url))
}

/// The upstream hosts the proxy fetches from outside mirror-only mode (the
/// `/http/` interface fetches whatever URL it is asked for).
#[derive(Clone, Debug)]
pub struct Upstreams {
    /// The registry mirrored as `docker.io`.
    pub registry: Url,
    /// crates.io's sparse index.
    pub crates_index: Url,
    /// Where crates.io serves packages, as
    /// `<crates_download><name>/<name>-<version>.crate`.
    pub crates_download: Url,
    /// The Nix binary cache the `/nix/` substituter fronts.
    pub nix_cache: Url,
}

impl Upstreams {
    /// Docker Hub, crates.io and cache.nixos.org.
    pub fn public() -> Self {
        let url = |s: &str| Url::parse(s).expect("a valid URL");
        Self {
            registry: url("https://registry-1.docker.io/"),
            crates_index: url("https://index.crates.io/"),
            crates_download: url("https://static.crates.io/crates/"),
            nix_cache: url("https://cache.nixos.org/"),
        }
    }
}

pub struct Proxy<S> {
    mode: Mode,
    store: S,
    spool: Spool,
    client: UpstreamClient,
    registry: Registry,
    upstreams: Upstreams,
    recorder: Recorder,
    uploads: Arc<Uploads>,
    pins: Pins,
}

impl<S: Store> Proxy<S> {
    /// A proxy over `store`, in `requested` mode unless that is read-write
    /// and the store cannot be written, in which case it degrades to
    /// read-through with a warning.
    pub fn new(
        requested: Mode,
        store: S,
        spool: Spool,
        client: UpstreamClient,
        upstreams: Upstreams,
        recorder: Recorder,
    ) -> Self {
        let mode = if requested == Mode::ReadWrite && !store.writable() {
            tracing::warn!("read-write requested without write credentials; running read-through");
            Mode::ReadThrough
        } else {
            requested
        };
        recorder.record(&Event::Started { mode, requested });
        Self {
            mode,
            store,
            spool,
            registry: Registry::new(upstreams.registry.clone(), client.clone()),
            upstreams,
            client,
            recorder,
            uploads: Arc::default(),
            pins: Pins::default(),
        }
    }

    /// The proxy, with `/http/` URLs pinned by `pins` where a request names
    /// no pin of its own.
    pub fn with_pins(mut self, pins: Pins) -> Self {
        self.pins = pins;
        self
    }

    /// The mode the proxy is running in.
    pub fn mode(&self) -> Mode {
        self.mode
    }

    pub fn router(self: Arc<Self>) -> Router {
        Router::new().fallback(handle::<S>).with_state(self)
    }

    /// Waits for every upload started so far to finish.
    pub async fn drain(&self) {
        self.uploads.wait().await;
    }

    /// Records a clean shutdown; call once serving has stopped and
    /// [`Proxy::drain`] has returned.
    pub fn stopped(&self) {
        self.record(Event::Stopped);
    }

    fn record(&self, event: Event) {
        self.recorder.record(&event);
    }

    fn miss(&self, request: String, reason: String, response: Response) -> Response {
        tracing::warn!(%request, %reason, "miss");
        self.record(Event::Miss { request, reason });
        response
    }

    /// `url`'s content, or the status upstream refused it with.
    async fn fetch_or_status(&self, url: Url) -> anyhow::Result<Result<Spooled, StatusCode>> {
        let response = self.client.get(url)?.send().await?;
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

    // ── /http/ ───────────────────────────────────────────────────────────

    /// `GET`/`HEAD /http/<url>` or `/http/sha256:<hex>/<url>`: the URL's
    /// content, held to the pin the request names, else to the pins file's
    /// pins for the URL.
    async fn http(self: &Arc<Self>, rest: String, head: bool) -> Response {
        let request = format!("/http/{rest}");
        let (pin, target) = match rest.strip_prefix("sha256:") {
            Some(pinned) => match pinned.split_once('/') {
                Some((hex, target)) if is_sha256_hex(hex) => {
                    (Some(hex.to_owned()), target.to_owned())
                }
                _ => {
                    return (StatusCode::BAD_REQUEST, "not /http/sha256:<hex>/<url>\n")
                        .into_response();
                }
            },
            None => (None, rest),
        };
        match Url::parse(&target) {
            Ok(url) if matches!(url.scheme(), "http" | "https") => {
                let pins = match pin {
                    Some(pin) => vec![pin],
                    None => self.pins.get(&url).to_vec(),
                };
                self.serve_url(request, target, url, Lookup::Plain, Some(&pins), head)
                    .await
            }
            _ => (StatusCode::BAD_REQUEST, "not an absolute http(s) URL\n").into_response(),
        }
    }

    /// The content at `url`, which `target` writes as requested (the URL's
    /// mirror pointer is keyed by that spelling): fetched upstream outside
    /// mirror-only mode, from the mirror when that fails or in mirror-only
    /// mode. A miss answers `404` in mirror-only mode or where upstream said
    /// the URL does not exist, `502` otherwise; `lookup` says whether a `404`
    /// is a miss.
    ///
    /// `pins`, for `/http/`, holds the content to the SHA-256s the URL is
    /// pinned to. Upstream content matching none of them is neither served
    /// nor published, and the mirror is looked up by them rather than by the
    /// URL's pointer; content of a URL pinned to nothing is served but never
    /// published. Without `pins`, the content's consumer checks it (cargo
    /// against `Cargo.lock`, Nix against signatures), and it is published as
    /// fetched.
    async fn serve_url(
        self: &Arc<Self>,
        request: String,
        target: String,
        url: Url,
        lookup: Lookup,
        pins: Option<&[String]>,
        head: bool,
    ) -> Response {
        let mut upstream_not_found = false;
        if self.mode != Mode::MirrorOnly {
            match self.fetch_url(url.clone()).await {
                Ok(content)
                    if pins.is_some_and(|p| !p.is_empty() && !p.contains(&content.sha256)) =>
                {
                    tracing::warn!(%request, sha256 = %content.sha256, "upstream content does not match its pin; trying the mirror");
                    self.record(Event::Mismatch {
                        request: request.clone(),
                        sha256: content.sha256.clone(),
                    });
                }
                Ok(content) => {
                    tracing::info!(%request, sha256 = %content.sha256, "served from upstream");
                    self.record(Event::Served {
                        request: request.clone(),
                        source: Source::Upstream,
                        sha256: content.sha256.clone(),
                        size: content.len,
                        key: blob_key("cache", &content.sha256),
                        url: Some(target.clone()),
                    });
                    if pins.is_some_and(<[String]>::is_empty) {
                        self.record(Event::Unpinned { request });
                    } else if self.mode == Mode::ReadWrite {
                        let this = self.clone();
                        let stored = content.clone();
                        self.uploads.spawn(async move {
                            this.store_url(&target, stored).await;
                        });
                    }
                    return lookup.apply(
                        &content,
                        serve(&content, "application/octet-stream", None, head).await,
                    );
                }
                Err(error) => {
                    upstream_not_found = error
                        .downcast_ref::<reqwest::Error>()
                        .and_then(reqwest::Error::status)
                        == Some(StatusCode::NOT_FOUND);
                    tracing::warn!(%url, error = format!("{error:#}"), "upstream failed; trying the mirror");
                }
            }
        }

        let (status, missing) = if self.mode == Mode::MirrorOnly {
            (StatusCode::NOT_FOUND, "not in the mirror")
        } else if upstream_not_found {
            (
                StatusCode::NOT_FOUND,
                "not found upstream nor in the mirror",
            )
        } else {
            (
                StatusCode::BAD_GATEWAY,
                "upstream failed and not in the mirror",
            )
        };
        let found = match pins {
            Some(pins) if !pins.is_empty() => self.mirror_pinned(pins).await,
            _ => self.mirror_url(&target).await,
        };
        match found {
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
                lookup.apply(
                    &content,
                    serve(&content, "application/octet-stream", None, head).await,
                )
            }
            Ok(None) if lookup == Lookup::Optional && status == StatusCode::NOT_FOUND => {
                self.record(Event::Absent { request });
                (status, "absent\n").into_response()
            }
            Ok(None) => self.miss(request, missing.into(), (status, "miss\n").into_response()),
            Err(error) => self.miss(
                request,
                format!("{missing}: {error:#}"),
                (status, "miss\n").into_response(),
            ),
        }
    }

    async fn fetch_url(&self, url: Url) -> anyhow::Result<Spooled> {
        let response = self.client.get(url)?.send().await?.error_for_status()?;
        self.spool.from_stream(response.bytes_stream()).await
    }

    /// The content the mirror's pointer for `url` names, checked against it.
    async fn mirror_url(&self, url: &str) -> anyhow::Result<Option<(String, Spooled)>> {
        for tier in TIERS {
            let Some(pointer) = self.store.fetch(&url_key(tier, url), &self.spool).await? else {
                continue;
            };
            let Some(hex) = pointer.read(128).await?.and_then(|p| parse_hex_digest(&p)) else {
                tracing::warn!(%url, tier, "malformed URL pointer in the mirror");
                continue;
            };
            if let Some(found) = self.mirror_blob(&hex).await? {
                return Ok(Some(found));
            }
        }
        Ok(None)
    }

    /// Uploads `content` and points `url` at it, unless the pointer already
    /// does; whether the pointer names it afterwards.
    async fn store_url(&self, url: &str, content: Spooled) -> bool {
        let hex = content.sha256.clone();
        if !self.store_blob(&hex, content).await {
            return false;
        }
        let key = url_key("cache", url);
        let claim = format!("{key} {hex}");
        self.uploads.once(&claim, || self.point_url(key, hex)).await
    }

    /// Writes the pointer `key` naming `hex`, unless it already does; whether
    /// it names `hex` afterwards.
    async fn point_url(&self, key: String, hex: String) -> bool {
        match self.store.fetch(&key, &self.spool).await {
            Ok(Some(pointer)) => {
                if pointer
                    .read(128)
                    .await
                    .ok()
                    .flatten()
                    .and_then(|p| parse_hex_digest(&p))
                    == Some(hex.clone())
                {
                    return true;
                }
            }
            Ok(None) => {}
            Err(error) => {
                tracing::warn!(%key, error = format!("{error:#}"), "reading a URL pointer")
            }
        }
        match self.spool.from_bytes(hex.into_bytes()).await {
            Ok(pointer) => self.put(key, pointer).await,
            Err(error) => {
                tracing::error!(error = format!("{error:#}"), "spooling a URL pointer");
                false
            }
        }
    }

    // ── content ──────────────────────────────────────────────────────────

    /// The content of the first of `pins` the mirror holds intact.
    async fn mirror_pinned(&self, pins: &[String]) -> anyhow::Result<Option<(String, Spooled)>> {
        for hex in pins {
            if let Some(found) = self.mirror_blob(hex).await? {
                return Ok(Some(found));
            }
        }
        Ok(None)
    }

    /// The content with SHA-256 `hex` from the first tier holding it intact.
    async fn mirror_blob(&self, hex: &str) -> anyhow::Result<Option<(String, Spooled)>> {
        for tier in TIERS {
            let key = blob_key(tier, hex);
            let Some(content) = self.store.fetch(&key, &self.spool).await? else {
                continue;
            };
            if content.sha256 == hex {
                return Ok(Some((key, content)));
            }
            tracing::warn!(%key, actual = %content.sha256, "mirror content does not match its key");
        }
        Ok(None)
    }

    /// Uploads verified `content` under its digest unless a tier already
    /// holds it intact; whether the mirror holds it afterwards.
    ///
    /// "Holds it" is decided by the same lookup that serves content, so an
    /// object whose bytes do not match its digest counts as absent and the
    /// cache tier's copy is overwritten with `content`. The check downloads
    /// the existing object rather than trusting its presence.
    async fn store_blob(&self, hex: &str, content: Spooled) -> bool {
        debug_assert_eq!(content.sha256, hex);
        let key = blob_key("cache", hex);
        self.uploads
            .once(&key.clone(), || async move {
                match self.mirror_blob(hex).await {
                    Ok(Some(_)) => return true,
                    Ok(None) => {}
                    Err(error) => {
                        tracing::warn!(%key, error = format!("{error:#}"), "checking the mirror");
                    }
                }
                self.put(key, content).await
            })
            .await
    }

    async fn put(&self, key: String, content: Spooled) -> bool {
        match self.store.put(&key, &content).await {
            Ok(()) => {
                tracing::info!(%key, "uploaded");
                self.record(Event::Uploaded { key });
                true
            }
            Err(error) => {
                let error = format!("{error:#}");
                tracing::warn!(%key, %error, "upload failed");
                self.record(Event::UploadFailed { key, error });
                false
            }
        }
    }

    // ── /v2/ ─────────────────────────────────────────────────────────────

    async fn oci(
        self: &Arc<Self>,
        rest: &str,
        query: Option<&str>,
        headers: &HeaderMap,
        head: bool,
    ) -> Response {
        let request = format!("/v2/{rest}");
        let namespace = query
            .into_iter()
            .flat_map(|q| q.split('&'))
            .find_map(|pair| pair.strip_prefix("ns="));
        if namespace.is_some_and(|ns| ns != NAMESPACE) {
            return oci_error(
                StatusCode::NOT_FOUND,
                "NAME_UNKNOWN",
                "registry not mirrored",
            );
        }
        let Some((name, kind, reference)) = parse_oci_path(rest) else {
            return oci_error(StatusCode::NOT_FOUND, "NAME_INVALID", "unsupported path");
        };
        match (reference.strip_prefix("sha256:"), kind) {
            (Some(hex), _) => match parse_hex_digest(hex.as_bytes()) {
                Some(hex) => {
                    self.oci_digest(request, name, kind, &hex, headers, head)
                        .await
                }
                None => oci_error(StatusCode::BAD_REQUEST, "DIGEST_INVALID", "invalid digest"),
            },
            (None, Kind::Manifests) if is_tag(reference) => {
                self.oci_tag(request, name, reference, headers, head).await
            }
            _ => oci_error(
                StatusCode::BAD_REQUEST,
                "DIGEST_INVALID",
                "invalid reference",
            ),
        }
    }

    async fn oci_digest(
        self: &Arc<Self>,
        request: String,
        name: &str,
        kind: Kind,
        hex: &str,
        headers: &HeaderMap,
        head: bool,
    ) -> Response {
        let content = self
            .digest_content(
                request,
                hex,
                None,
                || self.fetch_oci(name, kind, hex, headers),
                |status, why| match why {
                    Unavailable::WrongDigest => oci_error(status, "DIGEST_INVALID", why.message()),
                    _ => oci_error(status, kind.unknown(), why.message()),
                },
            )
            .await;
        match content {
            Ok(content) => serve_oci(kind, &content, head).await,
            Err(response) => response,
        }
    }

    /// Content named by its SHA-256 `hex`: from the first mirror tier
    /// holding it intact, or, outside mirror-only mode, from `upstream`
    /// (which yields the content or the status upstream refused with), held
    /// to `hex` before it is served and, in read-write mode, uploaded. `url`
    /// is the content's upstream location, for the record. Every outcome is
    /// recorded; a failure is the response `fail` builds for it.
    async fn digest_content<U>(
        self: &Arc<Self>,
        request: String,
        hex: &str,
        url: Option<String>,
        upstream: impl FnOnce() -> U,
        fail: impl Fn(StatusCode, Unavailable) -> Response,
    ) -> Result<Spooled, Response>
    where
        U: Future<Output = anyhow::Result<Result<Spooled, StatusCode>>>,
    {
        match self.mirror_blob(hex).await {
            Ok(Some((key, content))) => {
                tracing::info!(%request, %key, "served from the mirror");
                self.record(Event::Served {
                    request,
                    source: Source::Mirror,
                    sha256: content.sha256.clone(),
                    size: content.len,
                    key,
                    url,
                });
                return Ok(content);
            }
            Ok(None) => {}
            Err(error) => {
                tracing::warn!(%request, error = format!("{error:#}"), "reading the mirror");
                if self.mode == Mode::MirrorOnly {
                    let why = Unavailable::MirrorDown;
                    return Err(self.miss(
                        request,
                        format!("{}: {error:#}", why.message()),
                        fail(StatusCode::BAD_GATEWAY, why),
                    ));
                }
            }
        }
        if self.mode == Mode::MirrorOnly {
            let why = Unavailable::NotMirrored;
            return Err(self.miss(
                request,
                why.message().into(),
                fail(StatusCode::NOT_FOUND, why),
            ));
        }

        let content = match upstream().await {
            Ok(Ok(content)) => content,
            Ok(Err(status)) => {
                return Err(self.miss(
                    request,
                    format!("upstream: {status}"),
                    fail(status, Unavailable::UpstreamRefused),
                ));
            }
            Err(error) => {
                return Err(self.miss(
                    request,
                    format!("upstream: {error:#}"),
                    fail(StatusCode::BAD_GATEWAY, Unavailable::UpstreamFailed),
                ));
            }
        };
        if content.sha256 != hex {
            return Err(self.miss(
                request,
                format!("upstream content hashes to sha256:{}", content.sha256),
                fail(StatusCode::BAD_GATEWAY, Unavailable::WrongDigest),
            ));
        }
        tracing::info!(%request, "served from upstream");
        self.record(Event::Served {
            request,
            source: Source::Upstream,
            sha256: content.sha256.clone(),
            size: content.len,
            key: blob_key("cache", hex),
            url,
        });
        if self.mode == Mode::ReadWrite {
            let this = self.clone();
            let (hex, stored) = (hex.to_owned(), content.clone());
            self.uploads.spawn(async move {
                this.store_blob(&hex, stored).await;
            });
        }
        Ok(content)
    }

    /// The upstream content at a digest, or the status upstream refused with.
    async fn fetch_oci(
        &self,
        name: &str,
        kind: Kind,
        hex: &str,
        headers: &HeaderMap,
    ) -> anyhow::Result<Result<Spooled, StatusCode>> {
        let response = self
            .registry
            .request(
                Method::GET,
                name,
                kind.path(),
                &format!("sha256:{hex}"),
                headers.get(header::ACCEPT),
            )
            .await?;
        if !response.status().is_success() {
            let status = response.status();
            return Ok(Err(if status == StatusCode::NOT_FOUND {
                status
            } else {
                StatusCode::BAD_GATEWAY
            }));
        }
        Ok(Ok(self.spool.from_stream(response.bytes_stream()).await?))
    }

    /// A manifest by tag: passed through from upstream, never stored (tags
    /// move; only digests are pinned).
    async fn oci_tag(
        &self,
        request: String,
        name: &str,
        tag: &str,
        headers: &HeaderMap,
        head: bool,
    ) -> Response {
        if self.mode == Mode::MirrorOnly {
            return self.miss(
                request,
                "tag reference in mirror-only mode".into(),
                oci_error(
                    StatusCode::NOT_FOUND,
                    "MANIFEST_UNKNOWN",
                    "tags are not mirrored",
                ),
            );
        }
        let method = if head { Method::HEAD } else { Method::GET };
        let response = match self
            .registry
            .request(method, name, "manifests", tag, headers.get(header::ACCEPT))
            .await
        {
            Ok(response) => response,
            Err(error) => {
                return self.miss(
                    request,
                    format!("upstream: {error:#}"),
                    oci_error(
                        StatusCode::BAD_GATEWAY,
                        "MANIFEST_UNKNOWN",
                        "upstream failed",
                    ),
                );
            }
        };
        let status = response.status();
        let mut out = Response::builder().status(status.as_u16());
        for name in [
            header::CONTENT_TYPE,
            header::CONTENT_LENGTH,
            header::HeaderName::from_static("docker-content-digest"),
        ] {
            if let Some(value) = response.headers().get(&name) {
                out = out.header(name, value.as_bytes());
            }
        }
        let body = match response.bytes().await {
            Ok(body) => body,
            Err(error) => {
                return self.miss(
                    request,
                    format!("upstream: {error:#}"),
                    oci_error(
                        StatusCode::BAD_GATEWAY,
                        "MANIFEST_UNKNOWN",
                        "upstream failed",
                    ),
                );
            }
        };
        self.record(Event::Passthrough {
            request,
            status: status.as_u16(),
        });
        let body = if head {
            Body::empty()
        } else {
            Body::from(body)
        };
        out.body(body)
            .unwrap_or_else(|_| StatusCode::BAD_GATEWAY.into_response())
    }
}

async fn handle<S: Store>(State(proxy): State<Arc<Proxy<S>>>, request: Request) -> Response {
    let (parts, body) = request.into_parts();
    let (method, path, query) = (&parts.method, parts.uri.path(), parts.uri.query());
    if let Some(rest) = path.strip_prefix("/nix/upload/") {
        return proxy.nix_upload(rest, method, body).await;
    }
    if method != Method::GET && method != Method::HEAD {
        return StatusCode::METHOD_NOT_ALLOWED.into_response();
    }
    let head = method == Method::HEAD;
    if path == "/-/health" {
        return "ok\n".into_response();
    }
    if path == "/v2" || path == "/v2/" {
        return (
            [
                (header::CONTENT_TYPE, "application/json"),
                (
                    header::HeaderName::from_static("docker-distribution-api-version"),
                    "registry/2.0",
                ),
            ],
            "{}",
        )
            .into_response();
    }
    if let Some(rest) = path.strip_prefix("/v2/") {
        return proxy.oci(rest, query, &parts.headers, head).await;
    }
    if let Some(rest) = path.strip_prefix("/crates/") {
        let host = parts
            .headers
            .get(header::HOST)
            .and_then(|h| h.to_str().ok())
            .map(str::to_owned);
        return proxy.crates(rest, host.as_deref(), head).await;
    }
    if let Some(rest) = path.strip_prefix("/nix/") {
        return proxy.nix(rest, head).await;
    }
    if let Some(rest) = path.strip_prefix("/http/") {
        let target = match query {
            Some(query) => format!("{rest}?{query}"),
            None => rest.to_owned(),
        };
        return proxy.http(target, head).await;
    }
    StatusCode::NOT_FOUND.into_response()
}

/// Why digest-addressed content could not be served.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Unavailable {
    /// The mirror could not be read (mirror-only mode).
    MirrorDown,
    /// The mirror does not hold it (mirror-only mode).
    NotMirrored,
    /// Upstream answered with an error status.
    UpstreamRefused,
    /// Upstream could not be reached or read.
    UpstreamFailed,
    /// Upstream's content does not hash to the digest it was asked for.
    WrongDigest,
}

impl Unavailable {
    fn message(self) -> &'static str {
        match self {
            Unavailable::MirrorDown => "mirror unavailable",
            Unavailable::NotMirrored => "not in the mirror",
            Unavailable::UpstreamRefused => "upstream refused",
            Unavailable::UpstreamFailed => "upstream failed",
            Unavailable::WrongDigest => "upstream content does not match its digest",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Kind {
    Manifests,
    Blobs,
}

impl Kind {
    fn path(self) -> &'static str {
        match self {
            Kind::Manifests => "manifests",
            Kind::Blobs => "blobs",
        }
    }

    fn unknown(self) -> &'static str {
        match self {
            Kind::Manifests => "MANIFEST_UNKNOWN",
            Kind::Blobs => "BLOB_UNKNOWN",
        }
    }
}

/// `<name>/manifests/<reference>` or `<name>/blobs/<digest>`, with a valid
/// repository name.
fn parse_oci_path(rest: &str) -> Option<(&str, Kind, &str)> {
    let (name, kind, reference) = [("/manifests/", Kind::Manifests), ("/blobs/", Kind::Blobs)]
        .into_iter()
        .find_map(|(sep, kind)| {
            rest.rsplit_once(sep)
                .map(|(name, reference)| (name, kind, reference))
        })?;
    let valid_component = |c: &str| {
        !c.is_empty()
            && c.bytes()
                .all(|b| matches!(b, b'a'..=b'z' | b'0'..=b'9' | b'.' | b'_' | b'-'))
            && c.as_bytes()[0].is_ascii_alphanumeric()
            && c.as_bytes()[c.len() - 1].is_ascii_alphanumeric()
    };
    if !name.split('/').all(valid_component) || reference.is_empty() || reference.contains('/') {
        return None;
    }
    Some((name, kind, reference))
}

fn is_tag(reference: &str) -> bool {
    !reference.is_empty()
        && reference.len() <= 128
        && reference.as_bytes()[0] != b'.'
        && reference.as_bytes()[0] != b'-'
        && reference
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'.' | b'-'))
}

/// A 64-digit lowercase hex SHA-256, trimmed of surrounding whitespace.
fn parse_hex_digest(bytes: &[u8]) -> Option<String> {
    let text = std::str::from_utf8(bytes).ok()?.trim();
    (text.len() == 64 && text.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f')))
        .then(|| text.to_owned())
}

fn oci_error(status: StatusCode, code: &str, message: &str) -> Response {
    let body = serde_json::json!({ "errors": [{ "code": code, "message": message }] });
    (
        status,
        [(header::CONTENT_TYPE, "application/json")],
        body.to_string(),
    )
        .into_response()
}

async fn serve_oci(kind: Kind, content: &Spooled, head: bool) -> Response {
    let content_type = match kind {
        Kind::Manifests => manifest_media_type(content).await,
        Kind::Blobs => "application/octet-stream".to_owned(),
    };
    let digest = format!("sha256:{}", content.sha256);
    serve(content, &content_type, Some(&digest), head).await
}

/// A manifest's media type, from its own `mediaType` field or, where it has
/// none (it is optional in OCI manifests and indexes), from its shape.
async fn manifest_media_type(content: &Spooled) -> String {
    let value = match content.read(MANIFEST_LIMIT).await {
        Ok(Some(bytes)) => serde_json::from_slice::<serde_json::Value>(&bytes).ok(),
        _ => None,
    };
    let value = value.unwrap_or_default();
    if let Some(media_type) = value.get("mediaType").and_then(|v| v.as_str()) {
        return media_type.to_owned();
    }
    if value.get("manifests").is_some() {
        "application/vnd.oci.image.index.v1+json".to_owned()
    } else {
        "application/vnd.oci.image.manifest.v1+json".to_owned()
    }
}

/// How a URL's content is served, and whether its absence is a miss.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Lookup {
    /// No header that varies between servers (`ADD` keeps them); absent is a
    /// miss.
    Plain,
    /// With `ETag: "<sha256>"`, the same from upstream and from the mirror:
    /// cargo trusts a cached sparse index file offline only if it was served
    /// with one. Absent is a miss.
    Tagged,
    /// As [`Lookup::Plain`], but a URL that neither upstream nor the mirror
    /// has is an answer, not a miss: a narinfo, asked for before Nix builds
    /// what no substituter has.
    Optional,
}

impl Lookup {
    fn apply(self, content: &Spooled, mut response: Response) -> Response {
        if self == Lookup::Tagged
            && response.status() == StatusCode::OK
            && let Ok(value) = header::HeaderValue::from_str(&format!("\"{}\"", content.sha256))
        {
            response.headers_mut().insert(header::ETAG, value);
        }
        response
    }
}

/// Serves spooled content. Deliberately without `Last-Modified`, `ETag` or
/// `Content-Disposition`: BuildKit takes an `ADD`ed file's name and time from
/// those, and a response from the mirror must not differ from one from
/// upstream in anything but where it came from.
async fn serve(
    content: &Spooled,
    content_type: &str,
    digest: Option<&str>,
    head: bool,
) -> Response {
    let mut response = Response::builder()
        .status(StatusCode::OK)
        .header(header::CONTENT_TYPE, content_type)
        .header(header::CONTENT_LENGTH, content.len);
    if let Some(digest) = digest {
        response = response.header("docker-content-digest", digest);
    }
    let body = if head {
        Body::empty()
    } else {
        Body::from_stream(content.stream())
    };
    response
        .body(body)
        .unwrap_or_else(|_| StatusCode::INTERNAL_SERVER_ERROR.into_response())
}

/// Uploads in flight, and each key's upload by this process, so requests for
/// one input upload it once.
#[derive(Default)]
struct Uploads {
    pending: AtomicUsize,
    idle: Notify,
    claimed: std::sync::Mutex<HashMap<String, Arc<OnceCell<bool>>>>,
}

impl Uploads {
    fn spawn(self: &Arc<Self>, upload: impl Future<Output = ()> + Send + 'static) {
        self.pending.fetch_add(1, Ordering::SeqCst);
        let this = self.clone();
        tokio::spawn(async move {
            upload.await;
            if this.pending.fetch_sub(1, Ordering::SeqCst) == 1 {
                this.idle.notify_waiters();
            }
        });
    }

    async fn wait(&self) {
        loop {
            let idle = self.idle.notified();
            tokio::pin!(idle);
            idle.as_mut().enable();
            if self.pending.load(Ordering::SeqCst) == 0 {
                return;
            }
            idle.await;
        }
    }

    /// Runs `upload` for `key` unless this process already has: a request
    /// while it runs waits for it, and every request shares its result. A
    /// failed upload releases `key`, so a later request tries again.
    async fn once<F>(&self, key: &str, upload: impl FnOnce() -> F) -> bool
    where
        F: Future<Output = bool>,
    {
        let cell = self
            .claimed
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .entry(key.to_owned())
            .or_default()
            .clone();
        let done = *cell.get_or_init(upload).await;
        if !done {
            let mut claimed = self.claimed.lock().unwrap_or_else(|e| e.into_inner());
            if claimed
                .get(key)
                .is_some_and(|held| Arc::ptr_eq(held, &cell))
            {
                claimed.remove(key);
            }
        }
        done
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_oci_paths() {
        assert_eq!(
            parse_oci_path("stagex/pallet-rust/manifests/sha256:ab"),
            Some(("stagex/pallet-rust", Kind::Manifests, "sha256:ab"))
        );
        assert_eq!(
            parse_oci_path("library/rust/blobs/sha256:cd"),
            Some(("library/rust", Kind::Blobs, "sha256:cd"))
        );
        assert_eq!(parse_oci_path("../x/manifests/latest"), None);
        assert_eq!(parse_oci_path("Upper/manifests/latest"), None);
        assert_eq!(parse_oci_path("x/tags/list"), None);
        assert!(is_tag("sx2026.09.0"));
        assert!(!is_tag("-x"));
    }

    #[tokio::test]
    async fn an_upload_runs_once_and_a_failed_one_runs_again() {
        let uploads = Uploads::default();
        let runs = AtomicUsize::new(0);
        let run = |result: bool| {
            let runs = &runs;
            move || async move {
                runs.fetch_add(1, Ordering::SeqCst);
                tokio::task::yield_now().await;
                result
            }
        };
        assert!(!uploads.once("k", run(false)).await);
        // The failure released the key: the retry runs, and its success holds.
        assert!(uploads.once("k", run(true)).await);
        assert!(uploads.once("k", run(false)).await);
        assert_eq!(runs.load(Ordering::SeqCst), 2);
        // Concurrent requests share one run and its result.
        let (a, b) = tokio::join!(uploads.once("j", run(false)), uploads.once("j", run(true)));
        assert_eq!((a, b), (false, false));
        assert_eq!(runs.load(Ordering::SeqCst), 3);
    }
}
