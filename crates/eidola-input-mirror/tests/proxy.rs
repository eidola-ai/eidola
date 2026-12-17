//! The proxy against in-process upstreams: a file server, a registry with the
//! bearer-token flow, and an S3-compatible bucket that checks signatures.
//!
//! Every upstream here listens on loopback, which the proxy's destination
//! policy refuses; the proxies under test are allowed exactly the addresses of
//! the upstreams these tests start ([`listen`]), and nothing else.

use std::collections::HashMap;
use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use axum::Router;
use axum::body::Bytes;
use axum::extract::{Request, State};
use axum::http::{HeaderMap, Method, StatusCode, header};
use axum::response::{IntoResponse, Response};
use eidola_input_mirror::pins::Pins;
use eidola_input_mirror::record::{Event, Recorder, Source, Summary};
use eidola_input_mirror::sigv4;
use eidola_input_mirror::spool::Spool;
use eidola_input_mirror::store::{DirStore, HttpStore, S3Writer, Store};
use eidola_input_mirror::{Destinations, Mode, Proxy, UpstreamClient, Upstreams, sha256_hex};
use reqwest::Url;

/// The addresses of every upstream these tests have started: the only
/// non-public destinations a proxy under test may fetch from.
static UPSTREAMS: Mutex<Vec<SocketAddr>> = Mutex::new(Vec::new());

/// Serves `router` as an upstream the proxies under test may reach.
async fn listen(router: Router) -> SocketAddr {
    let addr = listen_unlisted(router).await;
    UPSTREAMS.lock().unwrap().push(addr);
    addr
}

/// Serves `router` at an address no proxy under test is allowed to reach
/// (nor any upstream these tests started, if the port is reused).
async fn listen_unlisted(router: Router) -> SocketAddr {
    let listener = loop {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        if !UPSTREAMS.lock().unwrap().contains(&addr) {
            break listener;
        }
    };
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move { axum::serve(listener, router).await.unwrap() });
    addr
}

/// An upstream client allowed the upstreams started so far.
fn upstream_client() -> UpstreamClient {
    UpstreamClient::new(Destinations::allowing(
        UPSTREAMS.lock().unwrap().iter().copied(),
    ))
    .unwrap()
}

fn client() -> reqwest::Client {
    eidola_input_mirror::http_client().unwrap()
}

// ── an upstream file server ─────────────────────────────────────────────────

#[derive(Default)]
struct Files {
    files: Mutex<HashMap<String, Vec<u8>>>,
    down: AtomicBool,
    hits: AtomicUsize,
}

impl Files {
    fn set(&self, path: &str, body: &[u8]) {
        self.files
            .lock()
            .unwrap()
            .insert(path.to_owned(), body.to_vec());
    }
}

async fn files_handler(State(files): State<Arc<Files>>, request: Request) -> Response {
    files.hits.fetch_add(1, Ordering::SeqCst);
    if files.down.load(Ordering::SeqCst) {
        return StatusCode::SERVICE_UNAVAILABLE.into_response();
    }
    let path = request.uri().path().to_owned();
    match files.files.lock().unwrap().get(&path) {
        Some(body) => (
            [
                (header::LAST_MODIFIED, "Tue, 01 Sep 2026 00:00:00 GMT"),
                (header::ETAG, "\"abc\""),
            ],
            body.clone(),
        )
            .into_response(),
        None => StatusCode::NOT_FOUND.into_response(),
    }
}

async fn file_server() -> (Arc<Files>, SocketAddr) {
    let files = Arc::new(Files::default());
    let addr = listen(
        Router::new()
            .fallback(files_handler)
            .with_state(files.clone()),
    )
    .await;
    (files, addr)
}

// ── an upstream registry ────────────────────────────────────────────────────

const TOKEN: &str = "test-token";

/// `(name, kind, reference)` → `(content type, body)`.
type Objects = HashMap<(String, String, String), (String, Vec<u8>)>;

#[derive(Default)]
struct Registry {
    objects: Mutex<Objects>,
    hits: AtomicUsize,
    token_requests: AtomicUsize,
    addr: Mutex<Option<SocketAddr>>,
}

impl Registry {
    fn put(&self, name: &str, kind: &str, reference: &str, content_type: &str, body: &[u8]) {
        self.objects.lock().unwrap().insert(
            (name.into(), kind.into(), reference.into()),
            (content_type.into(), body.to_vec()),
        );
    }
}

async fn registry_handler(State(registry): State<Arc<Registry>>, request: Request) -> Response {
    let path = request.uri().path().to_owned();
    if path == "/token" {
        registry.token_requests.fetch_add(1, Ordering::SeqCst);
        let query = request.uri().query().unwrap_or_default();
        assert!(query.contains("service=test-registry"), "{query}");
        assert!(query.contains("scope=repository"), "{query}");
        return axum::Json(serde_json::json!({ "token": TOKEN, "expires_in": 300 }))
            .into_response();
    }
    registry.hits.fetch_add(1, Ordering::SeqCst);
    let authorized = request
        .headers()
        .get(header::AUTHORIZATION)
        .is_some_and(|v| v == format!("Bearer {TOKEN}").as_str());
    if !authorized {
        let addr = registry.addr.lock().unwrap().unwrap();
        let name = path
            .trim_start_matches("/v2/")
            .rsplit_once('/')
            .and_then(|(rest, _)| rest.rsplit_once('/'))
            .map(|(name, _)| name.to_owned())
            .unwrap_or_default();
        return (
            StatusCode::UNAUTHORIZED,
            [(
                header::WWW_AUTHENTICATE,
                format!(
                    r#"Bearer realm="http://{addr}/token",service="test-registry",scope="repository:{name}:pull""#
                ),
            )],
        )
            .into_response();
    }
    let rest = path.trim_start_matches("/v2/");
    let found = ["manifests", "blobs"].into_iter().find_map(|kind| {
        let (name, reference) = rest.rsplit_once(&format!("/{kind}/"))?;
        registry
            .objects
            .lock()
            .unwrap()
            .get(&(name.to_owned(), kind.to_owned(), reference.to_owned()))
            .cloned()
    });
    match found {
        Some((content_type, body)) => {
            let digest = format!("sha256:{}", sha256_hex(&body));
            let headers = [
                (header::CONTENT_TYPE, content_type),
                (
                    header::HeaderName::from_static("docker-content-digest"),
                    digest,
                ),
            ];
            if request.method() == Method::HEAD {
                (headers, [(header::CONTENT_LENGTH, body.len().to_string())]).into_response()
            } else {
                (headers, body).into_response()
            }
        }
        None => StatusCode::NOT_FOUND.into_response(),
    }
}

async fn registry_server() -> (Arc<Registry>, Url) {
    let registry = Arc::new(Registry::default());
    let addr = listen(
        Router::new()
            .fallback(registry_handler)
            .with_state(registry.clone()),
    )
    .await;
    *registry.addr.lock().unwrap() = Some(addr);
    (registry, Url::parse(&format!("http://{addr}/")).unwrap())
}

/// A registry URL nothing listens on.
fn dead_registry() -> Url {
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    drop(listener);
    Url::parse(&format!("http://{addr}/")).unwrap()
}

// ── the proxy under test ────────────────────────────────────────────────────

struct Running<S> {
    proxy: Arc<Proxy<S>>,
    base: String,
    record: PathBuf,
    _work: tempfile::TempDir,
}

async fn start<S: Store>(mode: Mode, store: S, registry: Url) -> Running<S> {
    start_with(mode, store, all_at(registry)).await
}

/// Every upstream at `url`.
fn all_at(url: Url) -> Upstreams {
    Upstreams {
        registry: url.clone(),
        crates_index: url.clone(),
        crates_download: url.clone(),
        nix_cache: url,
    }
}

async fn start_with<S: Store>(mode: Mode, store: S, upstreams: Upstreams) -> Running<S> {
    start_pinned(mode, store, upstreams, Pins::default()).await
}

async fn start_pinned<S: Store>(
    mode: Mode,
    store: S,
    upstreams: Upstreams,
    pins: Pins,
) -> Running<S> {
    let work = tempfile::tempdir().unwrap();
    let record = work.path().join("record.jsonl");
    let proxy = Arc::new(
        Proxy::new(
            mode,
            store,
            Spool::new(work.path().join("spool")).unwrap(),
            upstream_client(),
            upstreams,
            Recorder::create(&record).unwrap(),
        )
        .with_pins(pins),
    );
    let addr = listen_unlisted(proxy.clone().router()).await;
    Running {
        proxy,
        base: format!("http://{addr}"),
        record,
        _work: work,
    }
}

impl<S: Store> Running<S> {
    async fn get(&self, path: &str) -> reqwest::Response {
        client()
            .get(format!("{}{path}", self.base))
            .send()
            .await
            .unwrap()
    }

    async fn head(&self, path: &str) -> reqwest::Response {
        client()
            .head(format!("{}{path}", self.base))
            .send()
            .await
            .unwrap()
    }

    /// Records the clean shutdown a serving proxy would, and checks the record.
    fn check(&self) -> anyhow::Result<Summary> {
        self.check_nix(false)
    }

    /// [`Self::check`], requiring Nix substitution through the proxy if `nix`.
    fn check_nix(&self, nix: bool) -> anyhow::Result<Summary> {
        self.proxy.stopped();
        eidola_input_mirror::record::check(&self.record, nix)
    }

    fn events(&self) -> Vec<Event> {
        std::fs::read_to_string(&self.record)
            .unwrap()
            .lines()
            .map(|line| serde_json::from_str(line).unwrap())
            .collect()
    }
}

fn read_key(root: &Path, key: &str) -> Option<Vec<u8>> {
    std::fs::read(root.join(key)).ok()
}

fn keys(root: &Path) -> Vec<String> {
    fn walk(root: &Path, dir: &Path, out: &mut Vec<String>) {
        let Ok(entries) = std::fs::read_dir(dir) else {
            return;
        };
        for entry in entries {
            let path = entry.unwrap().path();
            if path.is_dir() {
                walk(root, &path, out);
            } else {
                out.push(
                    path.strip_prefix(root)
                        .unwrap()
                        .to_string_lossy()
                        .into_owned(),
                );
            }
        }
    }
    let mut out = Vec::new();
    walk(root, root, &mut out);
    out.sort();
    out
}

fn url_pointer(url: &str) -> String {
    format!("cache/url/{}", sha256_hex(url))
}

/// The `/http/` request for `url` pinned to the SHA-256 of `content`.
fn pinned(url: &str, content: &[u8]) -> String {
    format!("/http/sha256:{}/{url}", sha256_hex(content))
}

// ── /http/ ──────────────────────────────────────────────────────────────────

#[tokio::test]
async fn http_read_write_fills_the_mirror_and_mirror_only_replays_it() {
    let (files, addr) = file_server().await;
    files.set("/musl.tar.gz", b"musl source");
    let url = format!("http://{addr}/musl.tar.gz");
    let mirror = tempfile::tempdir().unwrap();

    let rw = start(
        Mode::ReadWrite,
        DirStore::new(mirror.path()),
        dead_registry(),
    )
    .await;
    let response = rw.get(&pinned(&url, b"musl source")).await;
    assert_eq!(response.status(), 200);
    // Nothing that would make the mirror's answer differ from upstream's.
    assert!(response.headers().get(header::LAST_MODIFIED).is_none());
    assert!(response.headers().get(header::ETAG).is_none());
    assert_eq!(response.bytes().await.unwrap(), &b"musl source"[..]);
    rw.proxy.drain().await;

    let hex = sha256_hex(b"musl source");
    assert_eq!(
        keys(mirror.path()),
        vec![format!("cache/sha256/{hex}"), url_pointer(&url)]
    );
    assert_eq!(
        read_key(mirror.path(), &url_pointer(&url)).unwrap(),
        hex.as_bytes()
    );
    assert!(matches!(
        &rw.events()[1],
        Event::Served { source: Source::Upstream, sha256, url: Some(u), .. } if *sha256 == hex && *u == url
    ));

    let hits = files.hits.load(Ordering::SeqCst);
    let mo = start(
        Mode::MirrorOnly,
        DirStore::new(mirror.path()),
        dead_registry(),
    )
    .await;
    // By its pin, and by its URL's pointer.
    for request in [pinned(&url, b"musl source"), format!("/http/{url}")] {
        let response = mo.get(&request).await;
        assert_eq!(response.status(), 200);
        assert_eq!(response.bytes().await.unwrap(), &b"musl source"[..]);
    }
    assert_eq!(
        files.hits.load(Ordering::SeqCst),
        hits,
        "mirror-only went upstream"
    );
    assert!(matches!(
        &mo.events()[1],
        Event::Served { source: Source::Mirror, key, .. } if *key == format!("cache/sha256/{hex}")
    ));
    mo.check().unwrap();
}

#[tokio::test]
async fn http_upstream_first_follows_a_repinned_url() {
    let (files, addr) = file_server().await;
    let url = format!("http://{addr}/patch");
    let mirror = tempfile::tempdir().unwrap();
    let rw = start(
        Mode::ReadWrite,
        DirStore::new(mirror.path()),
        dead_registry(),
    )
    .await;

    files.set("/patch", b"first");
    assert_eq!(
        rw.get(&pinned(&url, b"first")).await.bytes().await.unwrap(),
        &b"first"[..]
    );
    rw.proxy.drain().await;

    files.set("/patch", b"second");
    assert_eq!(
        rw.get(&pinned(&url, b"second"))
            .await
            .bytes()
            .await
            .unwrap(),
        &b"second"[..]
    );
    rw.proxy.drain().await;
    assert_eq!(
        read_key(mirror.path(), &url_pointer(&url)).unwrap(),
        sha256_hex(b"second").as_bytes()
    );

    // With upstream down, the fallback serves the URL's latest content.
    files.down.store(true, Ordering::SeqCst);
    let rt = start(
        Mode::ReadThrough,
        DirStore::new(mirror.path()),
        dead_registry(),
    )
    .await;
    let response = rt.get(&format!("/http/{url}")).await;
    assert_eq!(response.status(), 200);
    assert_eq!(response.bytes().await.unwrap(), &b"second"[..]);
}

#[tokio::test]
async fn http_read_through_falls_back_to_the_mirror_and_never_writes() {
    let (files, addr) = file_server().await;
    let mirror = tempfile::tempdir().unwrap();
    let cached = format!("http://{addr}/cached");
    let fresh = format!("http://{addr}/fresh");
    files.set("/cached", b"cached bytes");
    files.set("/fresh", b"fresh bytes");

    let rw = start(
        Mode::ReadWrite,
        DirStore::new(mirror.path()),
        dead_registry(),
    )
    .await;
    rw.get(&pinned(&cached, b"cached bytes")).await;
    rw.proxy.drain().await;
    let before = keys(mirror.path());

    let rt = start(
        Mode::ReadThrough,
        DirStore::new(mirror.path()),
        dead_registry(),
    )
    .await;
    // Upstream up: served from upstream, and not written.
    let response = rt.get(&pinned(&fresh, b"fresh bytes")).await;
    assert_eq!(response.bytes().await.unwrap(), &b"fresh bytes"[..]);
    // Upstream down: served from the mirror.
    files.down.store(true, Ordering::SeqCst);
    let response = rt.get(&format!("/http/{cached}")).await;
    assert_eq!(response.status(), 200);
    assert_eq!(response.bytes().await.unwrap(), &b"cached bytes"[..]);
    // Upstream down and not mirrored: a miss, which read-through tolerates.
    let response = rt.get(&format!("/http/{fresh}")).await;
    assert_eq!(response.status(), 502);
    rt.proxy.drain().await;

    assert_eq!(keys(mirror.path()), before);
    let summary = rt.check().unwrap();
    assert_eq!(
        (
            summary.from_upstream,
            summary.from_mirror,
            summary.misses.len(),
            summary.uploaded
        ),
        (1, 1, 1, 0)
    );
}

#[tokio::test]
async fn http_mirror_only_miss_fails_the_check() {
    let (files, addr) = file_server().await;
    files.set("/x", b"x");
    let mirror = tempfile::tempdir().unwrap();
    let mo = start(
        Mode::MirrorOnly,
        DirStore::new(mirror.path()),
        dead_registry(),
    )
    .await;
    let response = mo.get(&format!("/http/http://{addr}/x")).await;
    assert_eq!(response.status(), 404);
    assert_eq!(files.hits.load(Ordering::SeqCst), 0);
    assert!(matches!(&mo.events()[1], Event::Miss { .. }));
    let error = mo.check().unwrap_err();
    assert!(error.to_string().contains("not in the mirror"), "{error}");
}

#[tokio::test]
async fn http_mirror_content_not_matching_its_pointer_is_not_served() {
    let mirror = tempfile::tempdir().unwrap();
    let url = "http://127.0.0.1:9/gone";
    let claimed = sha256_hex(b"genuine");
    std::fs::create_dir_all(mirror.path().join("cache/url")).unwrap();
    std::fs::create_dir_all(mirror.path().join("cache/sha256")).unwrap();
    std::fs::write(mirror.path().join(url_pointer(url)), &claimed).unwrap();
    std::fs::write(
        mirror.path().join(format!("cache/sha256/{claimed}")),
        b"tampered",
    )
    .unwrap();

    let mo = start(
        Mode::MirrorOnly,
        DirStore::new(mirror.path()),
        dead_registry(),
    )
    .await;
    assert_eq!(mo.get(&format!("/http/{url}")).await.status(), 404);
}

#[tokio::test]
async fn release_tier_is_read_before_cache() {
    let mirror = tempfile::tempdir().unwrap();
    let url = "http://127.0.0.1:9/pinned";
    let released = sha256_hex(b"released");
    let cached = sha256_hex(b"cached");
    for (tier, hex, body) in [
        ("release", &released, &b"released"[..]),
        ("cache", &cached, b"cached"),
    ] {
        std::fs::create_dir_all(mirror.path().join(format!("{tier}/url"))).unwrap();
        std::fs::create_dir_all(mirror.path().join(format!("{tier}/sha256"))).unwrap();
        std::fs::write(
            mirror
                .path()
                .join(format!("{tier}/url/{}", sha256_hex(url))),
            hex,
        )
        .unwrap();
        std::fs::write(mirror.path().join(format!("{tier}/sha256/{hex}")), body).unwrap();
    }
    let mo = start(
        Mode::MirrorOnly,
        DirStore::new(mirror.path()),
        dead_registry(),
    )
    .await;
    let response = mo.get(&format!("/http/{url}")).await;
    assert_eq!(response.bytes().await.unwrap(), &b"released"[..]);
}

// ── upstream destinations ───────────────────────────────────────────────────

/// An upstream that redirects every request to `to`.
async fn redirector(to: String) -> SocketAddr {
    listen(
        Router::new()
            .fallback(|State(to): State<Arc<String>>| async move {
                (
                    StatusCode::FOUND,
                    [(header::LOCATION, to.as_str().to_owned())],
                )
            })
            .with_state(Arc::new(to)),
    )
    .await
}

/// A file server on the machine's own network that no upstream is meant to
/// reach.
async fn local_service() -> (Arc<Files>, SocketAddr) {
    let files = Arc::new(Files::default());
    files.set("/secret", b"local only");
    let addr = listen_unlisted(
        Router::new()
            .fallback(files_handler)
            .with_state(files.clone()),
    )
    .await;
    (files, addr)
}

#[tokio::test]
async fn http_never_fetches_from_or_publishes_the_local_network() {
    let (service, service_addr) = local_service().await;
    let by_address = format!("http://{service_addr}/secret");
    let by_name = format!("http://localhost:{}/secret", service_addr.port());
    let redirect_to_address = redirector(by_address.clone()).await;
    let redirect_to_name = redirector(by_name.clone()).await;
    let mirror = tempfile::tempdir().unwrap();
    let rw = start(
        Mode::ReadWrite,
        DirStore::new(mirror.path()),
        dead_registry(),
    )
    .await;

    for url in [
        by_address,
        by_name,
        format!("http://{redirect_to_address}/file"),
        format!("http://{redirect_to_name}/file"),
    ] {
        let response = rw.get(&format!("/http/{url}")).await;
        assert_eq!(response.status(), 502, "{url}");
    }
    rw.proxy.drain().await;
    assert_eq!(service.hits.load(Ordering::SeqCst), 0);
    assert_eq!(keys(mirror.path()), Vec::<String>::new());
    assert_eq!(rw.check().unwrap().misses.len(), 4);
}

#[tokio::test]
async fn http_follows_redirects_between_permitted_upstreams() {
    let (files, files_addr) = file_server().await;
    files.set("/cdn/file", b"from the CDN");
    let origin = redirector(format!("http://{files_addr}/cdn/file")).await;
    let url = format!("http://{origin}/file");
    let mirror = tempfile::tempdir().unwrap();
    let rw = start(
        Mode::ReadWrite,
        DirStore::new(mirror.path()),
        dead_registry(),
    )
    .await;

    let response = rw.get(&pinned(&url, b"from the CDN")).await;
    assert_eq!(response.status(), 200);
    assert_eq!(response.bytes().await.unwrap(), &b"from the CDN"[..]);
    rw.proxy.drain().await;
    let hex = sha256_hex(b"from the CDN");
    assert_eq!(
        keys(mirror.path()),
        vec![format!("cache/sha256/{hex}"), url_pointer(&url)]
    );
}

// ── /http/ pins ─────────────────────────────────────────────────────────────

#[tokio::test]
async fn http_unpinned_content_is_served_but_never_published() {
    let (files, addr) = file_server().await;
    files.set("/x", b"whatever upstream says");
    let url = format!("http://{addr}/x");
    let mirror = tempfile::tempdir().unwrap();
    let rw = start(
        Mode::ReadWrite,
        DirStore::new(mirror.path()),
        dead_registry(),
    )
    .await;
    let response = rw.get(&format!("/http/{url}")).await;
    assert_eq!(response.status(), 200);
    assert_eq!(
        response.bytes().await.unwrap(),
        &b"whatever upstream says"[..]
    );
    rw.proxy.drain().await;
    assert_eq!(keys(mirror.path()), Vec::<String>::new());
    let summary = rw.check().unwrap();
    assert_eq!(summary.unpinned, [format!("/http/{url}")]);
    assert_eq!(summary.uploaded, 0);
}

#[tokio::test]
async fn http_content_not_matching_its_pin_is_neither_served_nor_published() {
    let (files, addr) = file_server().await;
    files.set("/x", b"substituted");
    let url = format!("http://{addr}/x");
    let request = pinned(&url, b"genuine");
    let mirror = tempfile::tempdir().unwrap();
    let rw = start(
        Mode::ReadWrite,
        DirStore::new(mirror.path()),
        dead_registry(),
    )
    .await;

    // Not in the mirror either: a miss.
    assert_eq!(rw.get(&request).await.status(), 502);
    rw.proxy.drain().await;
    assert_eq!(keys(mirror.path()), Vec::<String>::new());

    // The mirror holds the pinned content (under no pointer): served from it.
    let hex = sha256_hex(b"genuine");
    std::fs::create_dir_all(mirror.path().join("cache/sha256")).unwrap();
    std::fs::write(
        mirror.path().join(format!("cache/sha256/{hex}")),
        b"genuine",
    )
    .unwrap();
    let response = rw.get(&request).await;
    assert_eq!(response.status(), 200);
    assert_eq!(response.bytes().await.unwrap(), &b"genuine"[..]);
    rw.proxy.drain().await;
    assert_eq!(keys(mirror.path()), [format!("cache/sha256/{hex}")]);

    let summary = rw.check().unwrap();
    let substituted = sha256_hex(b"substituted");
    assert_eq!(
        summary.mismatches,
        [
            (request.clone(), substituted.clone()),
            (request, substituted)
        ]
    );
    assert_eq!((summary.from_upstream, summary.from_mirror), (0, 1));
}

#[tokio::test]
async fn http_mirror_only_serves_a_pin_and_never_a_pointer_to_other_content() {
    let (files, addr) = file_server().await;
    let url = format!("http://{addr}/x");
    let mirror = tempfile::tempdir().unwrap();
    let rw = start(
        Mode::ReadWrite,
        DirStore::new(mirror.path()),
        dead_registry(),
    )
    .await;
    files.set("/x", b"old");
    rw.get(&pinned(&url, b"old")).await;
    rw.proxy.drain().await;
    files.set("/x", b"new");
    rw.get(&pinned(&url, b"new")).await;
    rw.proxy.drain().await;

    // The pointer names the newer content, and either pin finds its own.
    let mo = start(
        Mode::MirrorOnly,
        DirStore::new(mirror.path()),
        dead_registry(),
    )
    .await;
    for content in [&b"old"[..], b"new"] {
        let response = mo.get(&pinned(&url, content)).await;
        assert_eq!(response.status(), 200);
        assert_eq!(response.bytes().await.unwrap(), content);
    }
    // A pin the mirror does not hold is a miss, whatever the pointer names.
    assert_eq!(mo.get(&pinned(&url, b"other")).await.status(), 404);
    let error = mo.check().unwrap_err().to_string();
    assert!(error.contains("not in the mirror"), "{error}");
}

#[tokio::test]
async fn http_pins_file_pins_urls_requested_without_one() {
    let (files, addr) = file_server().await;
    files.set("/a.tar.gz", b"pinned source");
    files.set("/b.tar.gz", b"changed source");
    let a = format!("http://{addr}/a.tar.gz");
    let b = format!("http://{addr}/b.tar.gz");
    let pins = Pins::parse(&format!(
        "{} {a}\n{} {b}\n",
        sha256_hex(b"pinned source"),
        sha256_hex(b"original source")
    ))
    .unwrap();
    let mirror = tempfile::tempdir().unwrap();
    let rw = start_pinned(
        Mode::ReadWrite,
        DirStore::new(mirror.path()),
        all_at(dead_registry()),
        pins,
    )
    .await;

    let response = rw.get(&format!("/http/{a}")).await;
    assert_eq!(response.status(), 200);
    assert_eq!(rw.get(&format!("/http/{b}")).await.status(), 502);
    rw.proxy.drain().await;
    let hex = sha256_hex(b"pinned source");
    assert_eq!(
        keys(mirror.path()),
        vec![format!("cache/sha256/{hex}"), url_pointer(&a)]
    );
    let summary = rw.check().unwrap();
    assert!(summary.unpinned.is_empty());
    assert_eq!(summary.mismatches.len(), 1);
}

#[tokio::test]
async fn http_malformed_pins_are_refused() {
    let mirror = tempfile::tempdir().unwrap();
    let rw = start(
        Mode::ReadWrite,
        DirStore::new(mirror.path()),
        dead_registry(),
    )
    .await;
    for request in [
        "/http/sha256:abc/https://example.org/x".to_owned(),
        format!("/http/sha256:{}/https://example.org/x", "A".repeat(64)),
        format!("/http/sha256:{}", "a".repeat(64)),
    ] {
        assert_eq!(rw.get(&request).await.status(), 400, "{request}");
    }
}

// ── /crates/ ────────────────────────────────────────────────────────────────

fn crates_upstreams(addr: SocketAddr) -> Upstreams {
    Upstreams {
        registry: dead_registry(),
        crates_index: Url::parse(&format!("http://{addr}/index/")).unwrap(),
        crates_download: Url::parse(&format!("http://{addr}/crates/")).unwrap(),
        nix_cache: dead_registry(),
    }
}

#[tokio::test]
async fn crates_read_write_fills_the_mirror_and_mirror_only_replays_it() {
    let (files, addr) = file_server().await;
    let index = br#"{"name":"itoa","vers":"1.0.19","cksum":"..."}"#;
    let package = b"itoa package bytes";
    let hex = sha256_hex(package);
    files.set("/index/it/oa/itoa", index);
    files.set("/crates/itoa/itoa-1.0.19.crate", package);
    let mirror = tempfile::tempdir().unwrap();

    let rw = start_with(
        Mode::ReadWrite,
        DirStore::new(mirror.path()),
        crates_upstreams(addr),
    )
    .await;
    // The download template names this proxy, whatever host it was reached at.
    let config: serde_json::Value =
        serde_json::from_slice(&rw.get("/crates/config.json").await.bytes().await.unwrap())
            .unwrap();
    let host = rw.base.trim_start_matches("http://");
    assert_eq!(
        config["dl"],
        format!("http://{host}/crates/download/{{crate}}/{{version}}/{{sha256-checksum}}")
    );
    // Index files carry their content's hash as their ETag, from upstream
    // and from the mirror alike: cargo uses a cached index file offline only
    // if it had one.
    let index_etag = format!("\"{}\"", sha256_hex(index));
    let response = rw.get("/crates/it/oa/itoa").await;
    assert_eq!(response.status(), 200);
    assert_eq!(response.headers()["etag"], index_etag.as_str());
    assert_eq!(response.bytes().await.unwrap(), &index[..]);
    let response = rw.get(&format!("/crates/download/itoa/1.0.19/{hex}")).await;
    assert_eq!(response.status(), 200);
    assert_eq!(response.bytes().await.unwrap(), &package[..]);
    rw.proxy.drain().await;

    let index_url = format!("http://{addr}/index/it/oa/itoa");
    let index_hex = sha256_hex(index);
    let mut expected = vec![
        format!("cache/sha256/{hex}"),
        format!("cache/sha256/{index_hex}"),
        url_pointer(&index_url),
    ];
    expected.sort();
    assert_eq!(keys(mirror.path()), expected);
    assert!(rw.events().iter().any(|event| matches!(
        event,
        Event::Served { source: Source::Upstream, sha256, url: Some(u), .. }
            if *sha256 == hex && *u == format!("http://{addr}/crates/itoa/itoa-1.0.19.crate")
    )));

    let hits = files.hits.load(Ordering::SeqCst);
    let mo = start_with(
        Mode::MirrorOnly,
        DirStore::new(mirror.path()),
        crates_upstreams(addr),
    )
    .await;
    let response = mo.get("/crates/it/oa/itoa").await;
    assert_eq!(response.headers()["etag"], index_etag.as_str());
    assert_eq!(response.bytes().await.unwrap(), &index[..]);
    assert_eq!(
        mo.get(&format!("/crates/download/itoa/1.0.19/{hex}"))
            .await
            .bytes()
            .await
            .unwrap(),
        &package[..]
    );
    assert_eq!(
        files.hits.load(Ordering::SeqCst),
        hits,
        "mirror-only went upstream"
    );
    mo.check().unwrap();
}

#[tokio::test]
async fn crates_packages_are_held_to_their_digest() {
    let (files, addr) = file_server().await;
    files.set("/crates/itoa/itoa-1.0.19.crate", b"tampered");
    let claimed = sha256_hex(b"genuine");
    let mirror = tempfile::tempdir().unwrap();
    let rw = start_with(
        Mode::ReadWrite,
        DirStore::new(mirror.path()),
        crates_upstreams(addr),
    )
    .await;
    let response = rw
        .get(&format!("/crates/download/itoa/1.0.19/{claimed}"))
        .await;
    assert_eq!(response.status(), 502);
    rw.proxy.drain().await;
    assert!(keys(mirror.path()).is_empty());
    assert!(matches!(&rw.events()[1], Event::Miss { reason, .. } if reason.contains("hashes to")));
}

#[tokio::test]
async fn crates_unknown_names_are_not_found_and_mirror_only_misses_fail() {
    let (_files, addr) = file_server().await;
    let mirror = tempfile::tempdir().unwrap();
    // A name crates.io does not have is a 404 cargo understands, not a 502.
    let rt = start_with(
        Mode::ReadThrough,
        DirStore::new(mirror.path()),
        crates_upstreams(addr),
    )
    .await;
    assert_eq!(rt.get("/crates/no/ne/nonesuch").await.status(), 404);
    assert_eq!(rt.get("/crates/download/x/1.0.0/abc").await.status(), 404);

    let mo = start_with(
        Mode::MirrorOnly,
        DirStore::new(mirror.path()),
        crates_upstreams(addr),
    )
    .await;
    assert_eq!(mo.get("/crates/it/oa/itoa").await.status(), 404);
    let hex = sha256_hex(b"x");
    assert_eq!(
        mo.get(&format!("/crates/download/itoa/1.0.19/{hex}"))
            .await
            .status(),
        404
    );
    let error = mo.check().unwrap_err();
    assert!(error.to_string().contains("2 inputs"), "{error}");
}

// ── /nix/ ───────────────────────────────────────────────────────────────────

fn nix_upstreams(addr: SocketAddr) -> Upstreams {
    Upstreams {
        registry: dead_registry(),
        crates_index: dead_registry(),
        crates_download: dead_registry(),
        nix_cache: Url::parse(&format!("http://{addr}/cache/")).unwrap(),
    }
}

/// `bytes`' SHA-256 in Nix's base 32.
fn nix32_sha256(bytes: &[u8]) -> String {
    use sha2::Digest as _;
    let hash = sha2::Sha256::digest(bytes);
    const ALPHABET: &[u8] = b"0123456789abcdfghijklmnpqrsvwxyz";
    (0..52)
        .rev()
        .map(|n| {
            let (i, j) = (n * 5 / 8, n * 5 % 8);
            let low = u16::from(hash[i]) >> j;
            let high = hash.get(i + 1).map_or(0, |b| u16::from(*b) << (8 - j));
            ALPHABET[usize::from((low | high) & 0x1f)] as char
        })
        .collect()
}

const STORE_HASH: &str = "184as4ansdrqycvrial4bzlpkc3942wi";

/// A narinfo for `STORE_HASH` naming `nar` by its hash, with `extra` lines.
fn narinfo(nar: &[u8], extra: &str) -> (String, String) {
    let name = nix32_sha256(nar);
    (
        format!(
            "StorePath: /nix/store/{STORE_HASH}-src\nURL: nar/{name}.nar\nCompression: none\nFileHash: sha256:{name}\n{extra}"
        ),
        name,
    )
}

#[tokio::test]
async fn nix_read_write_fills_the_mirror_and_mirror_only_replays_it() {
    let (files, addr) = file_server().await;
    let nar = b"a signed NAR";
    let (info, name) = narinfo(nar, "Sig: cache.nixos.org-1:abc\n");
    files.set(&format!("/cache/{STORE_HASH}.narinfo"), info.as_bytes());
    files.set(&format!("/cache/nar/{name}.nar"), nar);
    let mirror = tempfile::tempdir().unwrap();

    let rw = start_with(
        Mode::ReadWrite,
        DirStore::new(mirror.path()),
        nix_upstreams(addr),
    )
    .await;
    let cache_info = rw.get("/nix/nix-cache-info").await.text().await.unwrap();
    assert!(
        cache_info.contains("StoreDir: /nix/store\n"),
        "{cache_info}"
    );
    let response = rw.get(&format!("/nix/{STORE_HASH}.narinfo")).await;
    assert_eq!(response.text().await.unwrap(), info);
    let response = rw.get(&format!("/nix/nar/{name}.nar")).await;
    assert_eq!(response.bytes().await.unwrap(), &nar[..]);
    // A path no source has is an answer, not a miss.
    let absent = "00000000000000000000000000000000";
    assert_eq!(
        rw.get(&format!("/nix/{absent}.narinfo")).await.status(),
        404
    );
    rw.proxy.drain().await;
    let summary = rw.check_nix(true).unwrap();
    assert_eq!((summary.absent, summary.misses.len()), (1, 0));
    assert_eq!(summary.nix_requests, 3);

    files.down.store(true, Ordering::SeqCst);
    let mo = start_with(
        Mode::MirrorOnly,
        DirStore::new(mirror.path()),
        nix_upstreams(addr),
    )
    .await;
    let hits = files.hits.load(Ordering::SeqCst);
    let response = mo.get(&format!("/nix/{STORE_HASH}.narinfo")).await;
    assert_eq!(response.text().await.unwrap(), info);
    let response = mo.get(&format!("/nix/nar/{name}.nar")).await;
    assert_eq!(response.bytes().await.unwrap(), &nar[..]);
    assert_eq!(
        mo.get(&format!("/nix/{absent}.narinfo")).await.status(),
        404
    );
    assert_eq!(files.hits.load(Ordering::SeqCst), hits);
    let summary = mo.check().unwrap();
    assert_eq!(
        (summary.from_mirror, summary.absent, summary.misses.len()),
        (2, 1, 0)
    );
}

#[tokio::test]
async fn nix_nars_are_served_by_their_urls_and_missing_ones_are_misses() {
    let (files, addr) = file_server().await;
    // cache.nixos.org names a NAR by the hash of what it decompresses to,
    // which the proxy cannot check: Nix does.
    let name = nix32_sha256(b"the NAR inside");
    files.set(&format!("/cache/nar/{name}.nar.zst"), b"compressed");
    let mirror = tempfile::tempdir().unwrap();
    let rw = start_with(
        Mode::ReadWrite,
        DirStore::new(mirror.path()),
        nix_upstreams(addr),
    )
    .await;
    let response = rw.get(&format!("/nix/nar/{name}.nar.zst")).await;
    assert_eq!(response.bytes().await.unwrap(), &b"compressed"[..]);
    assert_eq!(
        rw.get(&format!("/nix/nar/{name}.nar.xz")).await.status(),
        404
    );
    rw.proxy.drain().await;

    files.down.store(true, Ordering::SeqCst);
    let mo = start_with(
        Mode::MirrorOnly,
        DirStore::new(mirror.path()),
        nix_upstreams(addr),
    )
    .await;
    let response = mo.get(&format!("/nix/nar/{name}.nar.zst")).await;
    assert_eq!(response.bytes().await.unwrap(), &b"compressed"[..]);
    // A missing NAR, unlike a missing narinfo, is a miss.
    assert_eq!(
        mo.get(&format!("/nix/nar/{name}.nar.xz")).await.status(),
        404
    );
    let error = mo.check().unwrap_err();
    assert!(error.to_string().contains("1 inputs"), "{error}");
}

#[tokio::test]
async fn a_nix_job_whose_builds_bypassed_the_proxy_fails_its_check() {
    let (_files, addr) = file_server().await;
    let mirror = tempfile::tempdir().unwrap();
    let rw = start_with(
        Mode::ReadWrite,
        DirStore::new(mirror.path()),
        nix_upstreams(addr),
    )
    .await;
    // Uploads and the cache info are not substitution.
    assert_eq!(rw.get("/nix/nix-cache-info").await.status(), 200);
    assert_eq!(
        rw.get(&format!("/nix/upload/{STORE_HASH}.narinfo"))
            .await
            .status(),
        404
    );
    rw.proxy.drain().await;
    let error = rw.check_nix(true).unwrap_err().to_string();
    assert!(error.contains("asked the proxy for nothing"), "{error}");
    assert_eq!(rw.check_nix(false).unwrap().nix_requests, 0);
}

#[tokio::test]
async fn nix_uploads_hold_what_cache_nixos_org_does_not() {
    let (_files, addr) = file_server().await;
    let mirror = tempfile::tempdir().unwrap();
    let rw = start_with(
        Mode::ReadWrite,
        DirStore::new(mirror.path()),
        nix_upstreams(addr),
    )
    .await;
    let put = |path: String, body: Vec<u8>| {
        let url = format!("{}{path}", rw.base);
        async move { client().put(url).body(body).send().await.unwrap().status() }
    };
    let nar = b"a fetched source".to_vec();
    let (info, name) = narinfo(
        &nar,
        "CA: fixed:r:sha256:0addczm9fjxkwraq3rf9z66ndy1w8scg7pi05xdyf4rjpl2h73gj\n",
    );
    let upload = format!("/nix/upload/{STORE_HASH}.narinfo");

    assert_eq!(rw.get("/nix/upload/nix-cache-info").await.status(), 200);
    assert_eq!(rw.head(&upload).await.status(), 404);
    // A narinfo before its NAR, a NAR not named by its hash, a narinfo for
    // another path or that Nix could not check: all refused.
    assert_eq!(put(upload.clone(), info.clone().into_bytes()).await, 400);
    assert_eq!(
        put(format!("/nix/upload/nar/{name}.nar"), b"other".to_vec()).await,
        400
    );
    assert_eq!(
        put(format!("/nix/upload/nar/{name}.nar"), nar.clone()).await,
        200
    );
    let other = "0".repeat(32);
    assert_eq!(
        put(
            format!("/nix/upload/{other}.narinfo"),
            info.clone().into_bytes()
        )
        .await,
        400
    );
    let (unsigned, _) = narinfo(&nar, "");
    assert_eq!(put(upload.clone(), unsigned.into_bytes()).await, 400);
    assert_eq!(put("/nix/upload/log/x".into(), b"log".to_vec()).await, 400);
    assert_eq!(rw.head(&upload).await.status(), 404);

    assert_eq!(put(upload.clone(), info.clone().into_bytes()).await, 200);
    assert_eq!(rw.head(&upload).await.status(), 200);
    // cache.nixos.org does not have it; the substituter serves the mirror's.
    let response = rw.get(&format!("/nix/{STORE_HASH}.narinfo")).await;
    assert_eq!(response.text().await.unwrap(), info);

    let rt = start_with(
        Mode::ReadThrough,
        DirStore::new(mirror.path()),
        nix_upstreams(addr),
    )
    .await;
    let response = client()
        .put(format!("{}/nix/upload/nar/{name}.nar", rt.base))
        .body(nar.clone())
        .send()
        .await
        .unwrap();
    assert_eq!(response.status(), 403);
    assert_eq!(rt.head(&upload).await.status(), 200);

    // A NAR whose pointer outlived its content is not held, and neither is
    // the narinfo naming it.
    std::fs::remove_file(
        mirror
            .path()
            .join(format!("cache/sha256/{}", sha256_hex(&nar))),
    )
    .unwrap();
    assert_eq!(rt.head(&upload).await.status(), 404);
}

// ── /v2/ ────────────────────────────────────────────────────────────────────

const INDEX_TYPE: &str = "application/vnd.oci.image.index.v1+json";
const MANIFEST_TYPE: &str = "application/vnd.oci.image.manifest.v1+json";

struct Image {
    manifest: Vec<u8>,
    manifest_digest: String,
    index: Vec<u8>,
    index_digest: String,
    layer: Vec<u8>,
    layer_digest: String,
}

fn image(registry: &Registry, name: &str) -> Image {
    let layer = b"layer bytes".repeat(1000);
    let layer_digest = format!("sha256:{}", sha256_hex(&layer));
    let manifest = serde_json::to_vec(&serde_json::json!({
        "schemaVersion": 2,
        "mediaType": MANIFEST_TYPE,
        "layers": [{ "mediaType": "application/vnd.oci.image.layer.v1.tar+gzip", "digest": layer_digest, "size": layer.len() }],
    }))
    .unwrap();
    let manifest_digest = format!("sha256:{}", sha256_hex(&manifest));
    // An index without `mediaType`, which OCI allows.
    let index = serde_json::to_vec(&serde_json::json!({
        "schemaVersion": 2,
        "manifests": [{ "mediaType": MANIFEST_TYPE, "digest": manifest_digest, "size": manifest.len() }],
    }))
    .unwrap();
    let index_digest = format!("sha256:{}", sha256_hex(&index));
    registry.put(
        name,
        "manifests",
        &manifest_digest,
        MANIFEST_TYPE,
        &manifest,
    );
    registry.put(name, "manifests", &index_digest, INDEX_TYPE, &index);
    registry.put(name, "manifests", "v1", INDEX_TYPE, &index);
    registry.put(
        name,
        "blobs",
        &layer_digest,
        "application/octet-stream",
        &layer,
    );
    Image {
        manifest,
        manifest_digest,
        index,
        index_digest,
        layer,
        layer_digest,
    }
}

#[tokio::test]
async fn oci_read_write_fills_the_mirror_and_mirror_only_replays_it() {
    let (registry, registry_url) = registry_server().await;
    let img = image(&registry, "stagex/pallet-rust");
    let mirror = tempfile::tempdir().unwrap();
    let rw = start(Mode::ReadWrite, DirStore::new(mirror.path()), registry_url).await;
    let ns = "?ns=docker.io";

    assert_eq!(rw.get("/v2/").await.status(), 200);

    let head = rw
        .head(&format!(
            "/v2/stagex/pallet-rust/manifests/{}{ns}",
            img.manifest_digest
        ))
        .await;
    assert_eq!(head.status(), 200);
    assert_eq!(head.headers()[header::CONTENT_TYPE], MANIFEST_TYPE);
    assert_eq!(
        head.headers()[header::CONTENT_LENGTH],
        img.manifest.len().to_string().as_str()
    );
    assert_eq!(
        head.headers()["docker-content-digest"],
        img.manifest_digest.as_str()
    );

    let index = rw
        .get(&format!(
            "/v2/stagex/pallet-rust/manifests/{}{ns}",
            img.index_digest
        ))
        .await;
    assert_eq!(index.headers()[header::CONTENT_TYPE], INDEX_TYPE);
    assert_eq!(index.bytes().await.unwrap(), img.index);

    let layer = rw
        .get(&format!(
            "/v2/stagex/pallet-rust/blobs/{}{ns}",
            img.layer_digest
        ))
        .await;
    assert_eq!(layer.status(), 200);
    assert_eq!(
        layer.headers()["docker-content-digest"],
        img.layer_digest.as_str()
    );
    assert_eq!(layer.bytes().await.unwrap(), img.layer);
    rw.proxy.drain().await;

    // One anonymous token served the whole repository.
    assert_eq!(registry.token_requests.load(Ordering::SeqCst), 1);
    let mut expected: Vec<String> = [&img.manifest_digest, &img.index_digest, &img.layer_digest]
        .iter()
        .map(|d| format!("cache/sha256/{}", d.trim_start_matches("sha256:")))
        .collect();
    expected.sort();
    assert_eq!(keys(mirror.path()), expected);

    // Mirror-only, with no upstream at all.
    let mo = start(
        Mode::MirrorOnly,
        DirStore::new(mirror.path()),
        dead_registry(),
    )
    .await;
    let manifest = mo
        .get(&format!(
            "/v2/stagex/pallet-rust/manifests/{}{ns}",
            img.manifest_digest
        ))
        .await;
    assert_eq!(manifest.status(), 200);
    assert_eq!(manifest.headers()[header::CONTENT_TYPE], MANIFEST_TYPE);
    assert_eq!(manifest.bytes().await.unwrap(), img.manifest);
    let index = mo
        .head(&format!(
            "/v2/stagex/pallet-rust/manifests/{}{ns}",
            img.index_digest
        ))
        .await;
    assert_eq!(index.status(), 200);
    assert_eq!(index.headers()[header::CONTENT_TYPE], INDEX_TYPE);
    let layer = mo
        .get(&format!(
            "/v2/stagex/pallet-rust/blobs/{}{ns}",
            img.layer_digest
        ))
        .await;
    assert_eq!(layer.bytes().await.unwrap(), img.layer);
    let summary = mo.check().unwrap();
    assert_eq!((summary.from_mirror, summary.misses.len()), (3, 0));
}

#[tokio::test]
async fn oci_content_not_matching_its_digest_is_refused_and_not_uploaded() {
    let (registry, registry_url) = registry_server().await;
    let claimed = format!("sha256:{}", sha256_hex(b"genuine layer"));
    registry.put(
        "stagex/core-make",
        "blobs",
        &claimed,
        "application/octet-stream",
        b"evil layer",
    );
    let mirror = tempfile::tempdir().unwrap();
    let rw = start(Mode::ReadWrite, DirStore::new(mirror.path()), registry_url).await;

    let response = rw
        .get(&format!("/v2/stagex/core-make/blobs/{claimed}"))
        .await;
    assert_eq!(response.status(), 502);
    rw.proxy.drain().await;
    assert!(keys(mirror.path()).is_empty());
    assert!(matches!(&rw.events()[1], Event::Miss { reason, .. } if reason.contains("hashes to")));
}

#[tokio::test]
async fn oci_corrupt_mirror_content_falls_back_upstream_or_misses() {
    let (registry, registry_url) = registry_server().await;
    let img = image(&registry, "nixos/nix");
    let mirror = tempfile::tempdir().unwrap();
    let hex = img.layer_digest.trim_start_matches("sha256:");
    std::fs::create_dir_all(mirror.path().join("cache/sha256")).unwrap();
    std::fs::write(mirror.path().join(format!("cache/sha256/{hex}")), b"rot").unwrap();
    let path = format!("/v2/nixos/nix/blobs/{}", img.layer_digest);

    let rt = start(
        Mode::ReadThrough,
        DirStore::new(mirror.path()),
        registry_url,
    )
    .await;
    assert_eq!(rt.get(&path).await.bytes().await.unwrap(), img.layer);

    let mo = start(
        Mode::MirrorOnly,
        DirStore::new(mirror.path()),
        dead_registry(),
    )
    .await;
    assert_eq!(mo.get(&path).await.status(), 404);
    assert!(mo.check().is_err());
}

#[tokio::test]
async fn oci_read_write_replaces_corrupt_mirror_content() {
    let (registry, registry_url) = registry_server().await;
    let img = image(&registry, "nixos/nix");
    let mirror = tempfile::tempdir().unwrap();
    let hex = img.layer_digest.trim_start_matches("sha256:");
    let key = format!("cache/sha256/{hex}");
    std::fs::create_dir_all(mirror.path().join("cache/sha256")).unwrap();
    std::fs::write(mirror.path().join(&key), b"rot").unwrap();
    let path = format!("/v2/nixos/nix/blobs/{}", img.layer_digest);

    let rw = start(Mode::ReadWrite, DirStore::new(mirror.path()), registry_url).await;
    assert_eq!(rw.get(&path).await.bytes().await.unwrap(), img.layer);
    rw.proxy.drain().await;
    assert_eq!(read_key(mirror.path(), &key).unwrap(), img.layer);
    assert!(
        rw.events()
            .iter()
            .any(|e| matches!(e, Event::Uploaded { key: k } if *k == key))
    );

    let mo = start(
        Mode::MirrorOnly,
        DirStore::new(mirror.path()),
        dead_registry(),
    )
    .await;
    let response = mo.get(&path).await;
    assert_eq!(response.status(), 200);
    assert_eq!(response.bytes().await.unwrap(), img.layer);
    mo.check().unwrap();
}

#[tokio::test]
async fn http_read_write_replaces_corrupt_mirror_content() {
    let (files, addr) = file_server().await;
    files.set("/musl.tar.gz", b"musl source");
    let url = format!("http://{addr}/musl.tar.gz");
    let hex = sha256_hex(b"musl source");
    let key = format!("cache/sha256/{hex}");
    let mirror = tempfile::tempdir().unwrap();
    std::fs::create_dir_all(mirror.path().join("cache/sha256")).unwrap();
    std::fs::write(mirror.path().join(&key), b"rot").unwrap();

    let rw = start(
        Mode::ReadWrite,
        DirStore::new(mirror.path()),
        dead_registry(),
    )
    .await;
    let response = rw.get(&pinned(&url, b"musl source")).await;
    assert_eq!(response.bytes().await.unwrap(), &b"musl source"[..]);
    rw.proxy.drain().await;
    assert_eq!(read_key(mirror.path(), &key).unwrap(), b"musl source");
    assert_eq!(
        read_key(mirror.path(), &url_pointer(&url)).unwrap(),
        hex.as_bytes()
    );

    files.down.store(true, Ordering::SeqCst);
    let mo = start(
        Mode::MirrorOnly,
        DirStore::new(mirror.path()),
        dead_registry(),
    )
    .await;
    let response = mo.get(&format!("/http/{url}")).await;
    assert_eq!(response.status(), 200);
    assert_eq!(response.bytes().await.unwrap(), &b"musl source"[..]);
    mo.check().unwrap();
}

#[tokio::test]
async fn oci_tags_pass_through_unstored_except_in_mirror_only() {
    let (registry, registry_url) = registry_server().await;
    let img = image(&registry, "library/rust");
    let mirror = tempfile::tempdir().unwrap();

    let rw = start(Mode::ReadWrite, DirStore::new(mirror.path()), registry_url).await;
    let response = rw.get("/v2/library/rust/manifests/v1").await;
    assert_eq!(response.status(), 200);
    assert_eq!(response.headers()[header::CONTENT_TYPE], INDEX_TYPE);
    assert_eq!(
        response.headers()["docker-content-digest"],
        img.index_digest.as_str()
    );
    assert_eq!(response.bytes().await.unwrap(), img.index);
    rw.proxy.drain().await;
    assert!(keys(mirror.path()).is_empty());
    assert!(matches!(
        &rw.events()[1],
        Event::Passthrough { status: 200, .. }
    ));

    let mo = start(
        Mode::MirrorOnly,
        DirStore::new(mirror.path()),
        dead_registry(),
    )
    .await;
    assert_eq!(mo.get("/v2/library/rust/manifests/v1").await.status(), 404);
    assert!(mo.check().is_err());
}

#[tokio::test]
async fn oci_other_registries_are_not_mirrored() {
    let mirror = tempfile::tempdir().unwrap();
    let rt = start(
        Mode::ReadThrough,
        DirStore::new(mirror.path()),
        dead_registry(),
    )
    .await;
    let digest = format!("sha256:{}", sha256_hex(b"x"));
    let response = rt
        .get(&format!("/v2/foo/bar/manifests/{digest}?ns=quay.io"))
        .await;
    assert_eq!(response.status(), 404);
    assert_eq!(rt.get("/v2/../etc/manifests/latest").await.status(), 404);
}

// ── the R2 store over HTTP and S3 ───────────────────────────────────────────

const BUCKET: &str = "inputs";

fn s3_credentials() -> sigv4::Credentials {
    sigv4::Credentials {
        access_key_id: "test-key".into(),
        secret_access_key: "test-secret".into(),
    }
}

#[derive(Default)]
struct Bucket {
    objects: Mutex<HashMap<String, (Vec<u8>, String)>>,
}

/// Public reads at `/<bucket>/<key>`; S3 `PUT`s at the same path, refused
/// unless signed with [`s3_credentials`] over the body's hash.
async fn bucket_handler(
    State(bucket): State<Arc<Bucket>>,
    method: Method,
    headers: HeaderMap,
    uri: axum::http::Uri,
    body: Bytes,
) -> Response {
    let Some(key) = uri.path().strip_prefix(&format!("/{BUCKET}/")) else {
        return StatusCode::NOT_FOUND.into_response();
    };
    let key = key.to_owned();
    match method {
        Method::PUT => {
            let header = |name: &str| headers[name].to_str().unwrap().to_owned();
            let content_sha256 = header("x-amz-content-sha256");
            if content_sha256 != sha256_hex(&body) {
                return (StatusCode::BAD_REQUEST, "XAmzContentSHA256Mismatch").into_response();
            }
            if header("content-length") != body.len().to_string() {
                return StatusCode::LENGTH_REQUIRED.into_response();
            }
            let amz_date = header("x-amz-date");
            let host = header("host");
            let expected = sigv4::authorization(
                &sigv4::Request {
                    method: "PUT",
                    path: uri.path(),
                    query: "",
                    headers: &[
                        ("host", &host),
                        ("x-amz-content-sha256", &content_sha256),
                        ("x-amz-date", &amz_date),
                    ],
                    payload_sha256: &content_sha256,
                },
                &sigv4::Scope {
                    amz_date: &amz_date,
                    region: "auto",
                    service: "s3",
                },
                &s3_credentials(),
            );
            if header("authorization") != expected {
                return (StatusCode::FORBIDDEN, "SignatureDoesNotMatch").into_response();
            }
            bucket
                .objects
                .lock()
                .unwrap()
                .insert(key, (body.to_vec(), header("cache-control")));
            StatusCode::OK.into_response()
        }
        Method::GET | Method::HEAD => match bucket.objects.lock().unwrap().get(&key) {
            Some((body, _)) => body.clone().into_response(),
            None => StatusCode::NOT_FOUND.into_response(),
        },
        _ => StatusCode::METHOD_NOT_ALLOWED.into_response(),
    }
}

#[tokio::test]
async fn r2_store_reads_publicly_and_writes_signed_puts() {
    let bucket = Arc::new(Bucket::default());
    let addr = listen(
        Router::new()
            .fallback(bucket_handler)
            .with_state(bucket.clone()),
    )
    .await;
    let public = Url::parse(&format!("http://{addr}/{BUCKET}")).unwrap();
    let writer = S3Writer {
        endpoint: Url::parse(&format!("http://{addr}")).unwrap(),
        bucket: BUCKET.into(),
        region: "auto".into(),
        credentials: s3_credentials(),
    };
    let (files, files_addr) = file_server().await;
    files.set("/openssl.tar.gz", b"openssl source");
    let url = format!("http://{files_addr}/openssl.tar.gz");

    let rw = start(
        Mode::ReadWrite,
        HttpStore::new(public.clone(), client(), Some(writer)),
        dead_registry(),
    )
    .await;
    assert_eq!(rw.proxy.mode(), Mode::ReadWrite);
    rw.get(&pinned(&url, b"openssl source")).await;
    rw.proxy.drain().await;
    let hex = sha256_hex(b"openssl source");
    {
        let objects = bucket.objects.lock().unwrap();
        let (blob, blob_cache) = &objects[&format!("cache/sha256/{hex}")];
        assert_eq!(blob, b"openssl source");
        assert!(blob_cache.contains("immutable"));
        let (pointer, pointer_cache) = &objects[&url_pointer(&url)];
        assert_eq!(pointer, hex.as_bytes());
        assert_eq!(pointer_cache, "no-cache");
    }
    let summary = Summary::read(&rw.record).unwrap();
    assert_eq!((summary.uploaded, summary.upload_failures.len()), (2, 0));

    // Read back anonymously, mirror-only.
    files.down.store(true, Ordering::SeqCst);
    let mo = start(
        Mode::MirrorOnly,
        HttpStore::new(public.clone(), client(), None),
        dead_registry(),
    )
    .await;
    let response = mo.get(&format!("/http/{url}")).await;
    assert_eq!(response.status(), 200);
    assert_eq!(response.bytes().await.unwrap(), &b"openssl source"[..]);

    // Wrong credentials: served anyway, the failure recorded.
    files.down.store(false, Ordering::SeqCst);
    files.set("/other", b"other");
    let bad = S3Writer {
        endpoint: Url::parse(&format!("http://{addr}")).unwrap(),
        bucket: BUCKET.into(),
        region: "auto".into(),
        credentials: sigv4::Credentials {
            access_key_id: "test-key".into(),
            secret_access_key: "wrong".into(),
        },
    };
    let rw = start(
        Mode::ReadWrite,
        HttpStore::new(public, client(), Some(bad)),
        dead_registry(),
    )
    .await;
    let response = rw
        .get(&pinned(&format!("http://{files_addr}/other"), b"other"))
        .await;
    assert_eq!(response.bytes().await.unwrap(), &b"other"[..]);
    rw.proxy.drain().await;
    let summary = Summary::read(&rw.record).unwrap();
    assert_eq!(summary.upload_failures.len(), 1);
    assert!(
        summary.upload_failures[0].1.contains("403"),
        "{:?}",
        summary.upload_failures
    );
}

#[tokio::test]
async fn read_write_without_credentials_runs_read_through() {
    let rw = start(
        Mode::ReadWrite,
        HttpStore::new(dead_registry(), client(), None),
        dead_registry(),
    )
    .await;
    assert_eq!(rw.proxy.mode(), Mode::ReadThrough);
    assert_eq!(
        rw.events()[0],
        Event::Started {
            mode: Mode::ReadThrough,
            requested: Mode::ReadWrite
        }
    );
}
