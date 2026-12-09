//! Content held on local disk while it is verified, served and uploaded.
//!
//! Every body the proxy handles, from upstream or from the mirror, is written
//! to a temporary file and hashed on the way in. Nothing is served before its
//! hash is known, so digest-addressed content is checked before a byte
//! reaches BuildKit or the mirror, and a layer of any size costs disk rather
//! than memory. The file is removed once the last holder (the response being
//! streamed, an upload) drops it.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use anyhow::Context as _;
use bytes::Bytes;
use futures_util::{Stream, StreamExt as _};
use sha2::Digest as _;
use tempfile::TempPath;
use tokio::io::{AsyncReadExt as _, AsyncWriteExt as _};

/// Where spooled content is written.
#[derive(Clone, Debug)]
pub struct Spool {
    dir: PathBuf,
}

/// Content on local disk, with its SHA-256 and length.
#[derive(Clone, Debug)]
pub struct Spooled {
    path: Arc<TempPath>,
    /// Lowercase hex SHA-256 of the content.
    pub sha256: String,
    pub len: u64,
}

impl Spool {
    pub fn new(dir: impl Into<PathBuf>) -> anyhow::Result<Self> {
        let dir = dir.into();
        std::fs::create_dir_all(&dir)
            .with_context(|| format!("creating the spool directory {}", dir.display()))?;
        Ok(Self { dir })
    }

    /// Writes a body stream to a new spooled file.
    pub async fn from_stream<S, E>(&self, mut stream: S) -> anyhow::Result<Spooled>
    where
        S: Stream<Item = Result<Bytes, E>> + Unpin,
        E: Into<anyhow::Error>,
    {
        let (file, path) = tempfile::Builder::new()
            .prefix("spool-")
            .tempfile_in(&self.dir)?
            .into_parts();
        let mut file = tokio::fs::File::from_std(file);
        let mut hasher = sha2::Sha256::new();
        let mut len = 0u64;
        while let Some(chunk) = stream.next().await {
            let chunk = chunk.map_err(Into::into)?;
            hasher.update(&chunk);
            len += chunk.len() as u64;
            file.write_all(&chunk).await?;
        }
        file.flush().await?;
        file.sync_all().await?;
        Ok(Spooled {
            path: Arc::new(path),
            sha256: hex::encode(hasher.finalize()),
            len,
        })
    }

    /// Spools a body held in memory.
    pub async fn from_bytes(&self, bytes: impl Into<Bytes>) -> anyhow::Result<Spooled> {
        let bytes = bytes.into();
        self.from_stream(futures_util::stream::iter([Ok::<_, std::io::Error>(bytes)]))
            .await
    }

    /// Spools a copy of a local file.
    pub async fn from_file(&self, path: &Path) -> anyhow::Result<Spooled> {
        let file = tokio::fs::File::open(path).await?;
        self.from_stream(file_stream(file, ())).await
    }
}

impl Spooled {
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// The content as a stream; the spooled file lives at least as long as it.
    pub async fn stream(
        &self,
    ) -> std::io::Result<impl Stream<Item = std::io::Result<Bytes>> + Send + Unpin + 'static> {
        let file = tokio::fs::File::open(self.path()).await?;
        Ok(file_stream(file, self.path.clone()))
    }

    /// The content in memory, if it is no longer than `limit` bytes.
    pub async fn read(&self, limit: u64) -> anyhow::Result<Option<Vec<u8>>> {
        if self.len > limit {
            return Ok(None);
        }
        Ok(Some(tokio::fs::read(self.path()).await?))
    }
}

/// Reads `file` in chunks, holding `keep` until the stream is dropped.
fn file_stream<K: Send + Unpin + 'static>(
    file: tokio::fs::File,
    keep: K,
) -> impl Stream<Item = std::io::Result<Bytes>> + Send + Unpin + 'static {
    Box::pin(futures_util::stream::try_unfold(
        (file, keep),
        |(mut file, keep)| async move {
            let mut buf = vec![0u8; 256 * 1024];
            let n = file.read(&mut buf).await?;
            if n == 0 {
                return Ok(None);
            }
            buf.truncate(n);
            Ok(Some((Bytes::from(buf), (file, keep))))
        },
    ))
}
