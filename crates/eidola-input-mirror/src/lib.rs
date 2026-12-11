//! A local caching proxy between BuildKit and the upstream hosts the release
//! images' pinned inputs come from, backed by a content-addressed mirror.
//!
//! Every input an image build fetches is pinned in the source tree: a
//! Containerfile `ADD` by `--checksum=sha256:…`, a base image by
//! `FROM …@sha256:…`. The mirror is therefore an availability store and
//! nothing more. It is not trusted: BuildKit verifies the `ADD` checksum and
//! every image manifest and blob digest itself, and this proxy additionally
//! refuses to serve or upload digest-addressed content whose bytes do not hash
//! to the digest it was requested by, and publishes a URL's content only when
//! it matches one of the URL's [`pins`].
//!
//! The proxy listens on `127.0.0.1` only, fetches upstream only from public
//! addresses ([`destinations`]), and serves four interfaces:
//!
//! - `/http/<absolute URL>`, for Containerfile `ADD`s written as
//!   `ADD --checksum=… ${FETCH}https://…`, and `/http/sha256:<hex>/<URL>`
//!   for downloads that name their pin;
//! - the OCI distribution pull API (`/v2/…`), as a registry mirror for
//!   `docker.io` that BuildKit is configured to try first;
//! - crates.io's sparse registry (`/crates/…`), which the image builds fetch
//!   their `Cargo.lock` through (`oci/cargo-fetch.sh`): packages by the
//!   SHA-256 the lockfile pins, index files like `/http/` URLs;
//! - Nix binary caches (`/nix/…`): a substituter in front of cache.nixos.org,
//!   and `/nix/upload/`, which takes the content-addressed paths a Nix build
//!   fetched itself (`proxy::nix`).
//!
//! # Mirror layout
//!
//! The store is a flat key space (an R2 bucket served over public HTTPS, or a
//! directory for tests and local runs):
//!
//! - `cache/sha256/<hex>`: content, keyed by its SHA-256;
//! - `cache/url/<hex of SHA-256 of the URL>`: a pointer whose body is the hex
//!   SHA-256 of the content last fetched from that URL;
//! - `release/…`: the same layout, for inputs a release pins. Reads try
//!   `release/` before `cache/`; this proxy never writes `release/`.
//!
//! # Modes
//!
//! - [`Mode::ReadWrite`]: misses are fetched upstream, verified, served and
//!   uploaded to `cache/`.
//! - [`Mode::ReadThrough`]: as read-write, but nothing is ever written.
//! - [`Mode::MirrorOnly`]: nothing is fetched upstream; a miss is an error.
//!
//! Digest-addressed content (image manifests and blobs, crates.io packages)
//! and Nix's archives, whose URLs never change what they serve, are looked
//! up in the mirror first. A `/http/` URL, a crates.io index file or a
//! narinfo is fetched upstream first (outside mirror-only), so the URL
//! pointer follows the URL's current content and a URL re-pinned to new bytes
//! never serves the old ones; the mirror is the fallback when upstream
//! fails.
//!
//! # Records
//!
//! Every request's outcome is appended to a JSON-lines record ([`record`]):
//! what was served and from where, every miss, every upload. A registry mirror
//! that fails is silently bypassed by BuildKit, so in mirror-only mode the
//! record, not the build's success, is what shows that nothing came from
//! upstream ([`record::check`]). The `served` events carry each input's digest
//! (and URL), which is everything a later step needs to copy a release's
//! inputs from `cache/` into `release/`.

pub mod destinations;
pub mod nix_uploads;
pub mod pins;
pub mod proxy;
pub mod record;
pub mod registry;
pub mod sigv4;
pub mod spool;
pub mod store;

pub use destinations::{Destinations, UpstreamClient};
pub use proxy::{Mode, Proxy, Upstreams};

/// The hex SHA-256 of `data`.
pub fn sha256_hex(data: impl AsRef<[u8]>) -> String {
    use sha2::Digest;
    hex::encode(sha2::Sha256::digest(data.as_ref()))
}

/// The HTTP client the mirror's store is read and written with. Upstream
/// requests use [`destinations::UpstreamClient`], which adds a destination
/// policy to the same settings.
pub fn http_client() -> anyhow::Result<reqwest::Client> {
    Ok(client_builder()?.build()?)
}

/// Settings every client shares: rustls over Eidola's RustCrypto provider and
/// the Mozilla roots, bounded connect and per-read timeouts (a stalled
/// upstream is abandoned for the mirror rather than waited on), and no
/// overall timeout, since layers are large.
fn client_builder() -> anyhow::Result<reqwest::ClientBuilder> {
    let mut roots = rustls::RootCertStore::empty();
    roots.extend(webpki_roots::TLS_SERVER_ROOTS.iter().cloned());
    let tls =
        rustls::ClientConfig::builder_with_provider(std::sync::Arc::new(eidola_tls::provider()))
            .with_safe_default_protocol_versions()?
            .with_root_certificates(roots)
            .with_no_client_auth();
    Ok(reqwest::Client::builder()
        .tls_backend_preconfigured(tls)
        .connect_timeout(std::time::Duration::from_secs(20))
        .read_timeout(std::time::Duration::from_secs(60))
        .user_agent(concat!("eidola-input-mirror/", env!("CARGO_PKG_VERSION"))))
}
