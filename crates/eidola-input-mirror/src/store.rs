//! The object stores the mirror can live in.
//!
//! [`HttpStore`] is the real one: an R2 bucket read anonymously over its
//! public HTTPS URL and written through R2's S3 API with SigV4 (a hand-rolled
//! signer, [`crate::sigv4`], rather than an SDK). [`DirStore`] keeps the same
//! layout in a local directory, for tests and local runs.
//!
//! A store is a flat key space and knows nothing of the layout; the proxy
//! decides which keys to read and write.

use std::future::Future;
use std::path::PathBuf;
use std::time::Duration;

use anyhow::{Context as _, bail};
use futures_util::StreamExt as _;
use reqwest::{StatusCode, Url};
use tokio::io::AsyncWriteExt as _;

use crate::sigv4;
use crate::spool::{Spool, Spooled};

/// A key-value object store.
pub trait Store: Send + Sync + 'static {
    /// The object at `key`, spooled to local disk, or `None` when absent.
    fn fetch(
        &self,
        key: &str,
        spool: &Spool,
    ) -> impl Future<Output = anyhow::Result<Option<Spooled>>> + Send;

    /// Writes `content` at `key`.
    fn put(&self, key: &str, content: &Spooled) -> impl Future<Output = anyhow::Result<()>> + Send;

    /// Whether an object is at `key`, without reading it.
    fn exists(&self, key: &str) -> impl Future<Output = anyhow::Result<bool>> + Send;

    /// Whether [`Store::put`] can succeed at all (a public-read store without
    /// write credentials cannot).
    fn writable(&self) -> bool;
}

/// Attempts at a mirror request before it is reported as failed.
const ATTEMPTS: u32 = 3;

/// A mirror served over public HTTPS (reads) and, given credentials, written
/// through the S3 API.
pub struct HttpStore {
    base: Url,
    client: reqwest::Client,
    writer: Option<S3Writer>,
}

impl HttpStore {
    /// `base` is the public URL the keys are served under.
    pub fn new(base: Url, client: reqwest::Client, writer: Option<S3Writer>) -> Self {
        let mut base = base;
        if !base.path().ends_with('/') {
            base.set_path(&format!("{}/", base.path()));
        }
        Self {
            base,
            client,
            writer,
        }
    }

    fn url(&self, key: &str) -> anyhow::Result<Url> {
        Ok(self.base.join(key)?)
    }

    async fn request(
        &self,
        method: reqwest::Method,
        key: &str,
    ) -> anyhow::Result<reqwest::Response> {
        let url = self.url(key)?;
        let mut last_error = None;
        for attempt in 0..ATTEMPTS {
            if attempt > 0 {
                tokio::time::sleep(Duration::from_secs(1 << attempt)).await;
            }
            match self
                .client
                .request(method.clone(), url.clone())
                .send()
                .await
            {
                Ok(response) if response.status().is_server_error() => {
                    last_error = Some(anyhow::anyhow!("{method} {url}: {}", response.status()));
                }
                Ok(response) => return Ok(response),
                Err(error) => last_error = Some(anyhow::Error::from(error)),
            }
        }
        Err(last_error.expect("at least one attempt"))
    }
}

impl Store for HttpStore {
    async fn fetch(&self, key: &str, spool: &Spool) -> anyhow::Result<Option<Spooled>> {
        let response = self.request(reqwest::Method::GET, key).await?;
        match response.status() {
            StatusCode::OK => Ok(Some(spool.from_stream(response.bytes_stream()).await?)),
            StatusCode::NOT_FOUND => Ok(None),
            status => bail!("GET {key} from the mirror: {status}"),
        }
    }

    async fn put(&self, key: &str, content: &Spooled) -> anyhow::Result<()> {
        let Some(writer) = &self.writer else {
            bail!("the mirror has no write credentials");
        };
        writer.put(&self.client, key, content).await
    }

    async fn exists(&self, key: &str) -> anyhow::Result<bool> {
        let response = self.request(reqwest::Method::HEAD, key).await?;
        match response.status() {
            StatusCode::OK => Ok(true),
            StatusCode::NOT_FOUND => Ok(false),
            status => bail!("HEAD {key} on the mirror: {status}"),
        }
    }

    fn writable(&self) -> bool {
        self.writer.is_some()
    }
}

/// Where and as whom the mirror is written: an S3-compatible endpoint
/// (`https://<account>.r2.cloudflarestorage.com` for R2), addressed
/// path-style.
pub struct S3Writer {
    pub endpoint: Url,
    pub bucket: String,
    pub region: String,
    pub credentials: sigv4::Credentials,
}

impl S3Writer {
    async fn put(
        &self,
        client: &reqwest::Client,
        key: &str,
        content: &Spooled,
    ) -> anyhow::Result<()> {
        let path = sigv4::encode_path(&format!(
            "{}/{}/{}",
            self.endpoint.path().trim_end_matches('/'),
            self.bucket,
            key
        ));
        let mut url = self.endpoint.clone();
        url.set_path(&path);
        let host = match url.port() {
            Some(port) => format!("{}:{port}", url.host_str().context("endpoint host")?),
            None => url.host_str().context("endpoint host")?.to_owned(),
        };
        // Content never changes under its key; a URL pointer is rewritten
        // whenever the URL's content does, so it must not be cached.
        let cache_control = if key.contains("/url/") {
            "no-cache"
        } else {
            "public, max-age=31536000, immutable"
        };

        let mut last_error = None;
        for attempt in 0..ATTEMPTS {
            if attempt > 0 {
                tokio::time::sleep(Duration::from_secs(1 << attempt)).await;
            }
            let now = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)?
                .as_secs();
            let amz_date = sigv4::amz_date(now);
            let authorization = sigv4::authorization(
                &sigv4::Request {
                    method: "PUT",
                    path: &path,
                    query: "",
                    headers: &[
                        ("host", &host),
                        ("x-amz-content-sha256", &content.sha256),
                        ("x-amz-date", &amz_date),
                    ],
                    payload_sha256: &content.sha256,
                },
                &sigv4::Scope {
                    amz_date: &amz_date,
                    region: &self.region,
                    service: "s3",
                },
                &self.credentials,
            );
            let body = reqwest::Body::wrap_stream(content.stream());
            let result = client
                .put(url.clone())
                .header("authorization", authorization)
                .header("x-amz-content-sha256", &content.sha256)
                .header("x-amz-date", &amz_date)
                .header("content-length", content.len)
                .header("content-type", "application/octet-stream")
                .header("cache-control", cache_control)
                .body(body)
                .send()
                .await;
            match result {
                Ok(response) if response.status().is_success() => return Ok(()),
                Ok(response) => {
                    let status = response.status();
                    let text = response.text().await.unwrap_or_default();
                    let error = anyhow::anyhow!("PUT {key}: {status}: {}", text.trim());
                    if !status.is_server_error() && status != StatusCode::TOO_MANY_REQUESTS {
                        return Err(error);
                    }
                    last_error = Some(error);
                }
                Err(error) => last_error = Some(error.into()),
            }
        }
        Err(last_error.expect("at least one attempt"))
    }
}

/// The mirror's layout in a local directory: key `a/b/c` is the file
/// `<root>/a/b/c`.
pub struct DirStore {
    root: PathBuf,
}

impl DirStore {
    pub fn new(root: impl Into<PathBuf>) -> Self {
        Self { root: root.into() }
    }

    fn path(&self, key: &str) -> anyhow::Result<PathBuf> {
        if key
            .split('/')
            .any(|part| part.is_empty() || part == "." || part == "..")
        {
            bail!("invalid key {key:?}");
        }
        Ok(self.root.join(key))
    }
}

impl Store for DirStore {
    async fn fetch(&self, key: &str, spool: &Spool) -> anyhow::Result<Option<Spooled>> {
        let path = self.path(key)?;
        if !tokio::fs::try_exists(&path).await? {
            return Ok(None);
        }
        Ok(Some(spool.from_file(&path).await?))
    }

    async fn put(&self, key: &str, content: &Spooled) -> anyhow::Result<()> {
        let path = self.path(key)?;
        let dir = path.parent().context("key has a directory")?;
        tokio::fs::create_dir_all(dir).await?;
        let (file, staged) = tempfile::Builder::new()
            .prefix(".put-")
            .tempfile_in(dir)?
            .into_parts();
        let mut file = tokio::fs::File::from_std(file);
        let mut stream = content.stream();
        while let Some(chunk) = stream.next().await {
            file.write_all(&chunk?).await?;
        }
        file.flush().await?;
        drop(file);
        staged.persist(&path)?;
        Ok(())
    }

    async fn exists(&self, key: &str) -> anyhow::Result<bool> {
        Ok(tokio::fs::try_exists(self.path(key)?).await?)
    }

    fn writable(&self) -> bool {
        true
    }
}
