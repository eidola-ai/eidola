//! Content held on local disk while it is verified, served and uploaded.
//!
//! Every body the proxy handles, from upstream or from the mirror, is written
//! to a temporary file and hashed on the way in. Nothing is served before its
//! hash is known, so digest-addressed content is checked before a byte
//! reaches BuildKit or the mirror, and a layer of any size costs disk rather
//! than memory. The file is removed once the last holder (the response being
//! streamed, an upload) drops it.
//!
//! What is served and uploaded is read from the file handle the content was
//! hashed through, never by opening its path again, and the directory the
//! files live in is private to the user the proxy runs as.

use std::fs::File;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use anyhow::{Context as _, bail};
use bytes::Bytes;
use futures_util::{Stream, StreamExt as _};
use sha2::Digest as _;
use tempfile::{TempDir, TempPath};
use tokio::io::{AsyncReadExt as _, AsyncWriteExt as _};

/// Bytes read per chunk of a stream.
const CHUNK: u64 = 256 * 1024;

/// Where spooled content is written.
#[derive(Clone, Debug)]
pub struct Spool {
    dir: Arc<Dir>,
}

#[derive(Debug)]
enum Dir {
    /// A directory the caller named that already existed; it outlives the
    /// spool, and only the spool's own files are removed from it.
    Given(PathBuf),
    /// A directory the caller named that the spool created; removed with the
    /// last clone of the spool.
    Created(PathBuf),
    /// A new private directory, removed with the last clone of the spool.
    Private(TempDir),
}

impl Dir {
    fn path(&self) -> &Path {
        match self {
            Dir::Given(path) | Dir::Created(path) => path,
            Dir::Private(dir) => dir.path(),
        }
    }
}

impl Drop for Dir {
    fn drop(&mut self) {
        if let Dir::Created(path) = self
            && let Err(error) = std::fs::remove_dir_all(&*path)
        {
            tracing::warn!(path = %path.display(), %error, "removing the spool directory");
        }
    }
}

/// Content on local disk, with its SHA-256 and length.
#[derive(Clone, Debug)]
pub struct Spooled {
    file: Arc<SpoolFile>,
    /// Lowercase hex SHA-256 of the content.
    pub sha256: String,
    pub len: u64,
}

/// The open file content was written and hashed through, and its path, which
/// is removed when this is dropped and is otherwise never used again.
#[derive(Debug)]
struct SpoolFile {
    file: File,
    _path: TempPath,
}

impl Spool {
    /// A spool in a new directory under the system temporary directory,
    /// created atomically under a random name and accessible only to this
    /// user.
    pub fn private() -> anyhow::Result<Self> {
        use std::os::unix::fs::PermissionsExt as _;
        let dir = tempfile::Builder::new()
            .prefix("eidola-input-mirror-")
            .permissions(std::fs::Permissions::from_mode(0o700))
            .tempdir()
            .context("creating a private spool directory")?;
        Ok(Self {
            dir: Arc::new(Dir::Private(dir)),
        })
    }

    /// A spool in `dir`, which is created, accessible only to this user, if
    /// it does not exist, and then removed with the last clone of the spool.
    /// An existing `dir` must be a directory (not a link to one) owned by this
    /// user and writable by no other, and is left in place.
    pub fn new(dir: impl Into<PathBuf>) -> anyhow::Result<Self> {
        use std::os::unix::fs::{DirBuilderExt as _, MetadataExt as _};
        let dir = dir.into();
        let existed = std::fs::symlink_metadata(&dir).is_ok();
        std::fs::DirBuilder::new()
            .recursive(true)
            .mode(0o700)
            .create(&dir)
            .with_context(|| format!("creating the spool directory {}", dir.display()))?;
        let metadata = std::fs::symlink_metadata(&dir)
            .with_context(|| format!("reading the spool directory {}", dir.display()))?;
        if !metadata.is_dir() {
            bail!("the spool directory {} is not a directory", dir.display());
        }
        if metadata.uid() != rustix::process::geteuid().as_raw() {
            bail!(
                "the spool directory {} is owned by another user",
                dir.display()
            );
        }
        if metadata.mode() & 0o022 != 0 {
            bail!(
                "the spool directory {} is writable by other users",
                dir.display()
            );
        }
        Ok(Self {
            dir: Arc::new(if existed {
                Dir::Given(dir)
            } else {
                Dir::Created(dir)
            }),
        })
    }

    /// The directory spooled files are written to.
    pub fn dir(&self) -> &Path {
        self.dir.path()
    }

    /// Writes a body stream to a new spooled file.
    pub async fn from_stream<S, E>(&self, mut stream: S) -> anyhow::Result<Spooled>
    where
        S: Stream<Item = Result<Bytes, E>> + Unpin,
        E: Into<anyhow::Error>,
    {
        let (file, path) = tempfile::Builder::new()
            .prefix("spool-")
            .tempfile_in(self.dir())?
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
            file: Arc::new(SpoolFile {
                file: file.into_std().await,
                _path: path,
            }),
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
        self.from_stream(Box::pin(futures_util::stream::try_unfold(
            file,
            |mut file| async move {
                let mut buf = vec![0u8; CHUNK as usize];
                let n = file.read(&mut buf).await?;
                if n == 0 {
                    return Ok::<_, std::io::Error>(None);
                }
                buf.truncate(n);
                Ok(Some((Bytes::from(buf), file)))
            },
        )))
        .await
    }
}

impl Spooled {
    /// The content as a stream: the `len` bytes that were hashed, read from
    /// the handle they were written through. The spooled file lives at least
    /// as long as the stream.
    pub fn stream(&self) -> impl Stream<Item = std::io::Result<Bytes>> + Send + Unpin + 'static {
        let (file, len) = (self.file.clone(), self.len);
        Box::pin(futures_util::stream::try_unfold(0u64, move |offset| {
            let file = file.clone();
            async move {
                if offset >= len {
                    return Ok(None);
                }
                let n = (len - offset).min(CHUNK);
                let chunk = read_at(file, offset, n).await?;
                Ok(Some((Bytes::from(chunk), offset + n)))
            }
        }))
    }

    /// The content in memory, if it is no longer than `limit` bytes.
    pub async fn read(&self, limit: u64) -> anyhow::Result<Option<Vec<u8>>> {
        if self.len > limit {
            return Ok(None);
        }
        Ok(Some(read_at(self.file.clone(), 0, self.len).await?))
    }
}

/// `len` bytes of `file` from `offset`. Positional, so concurrent readers of
/// one file (a response and an upload) do not move each other's place.
async fn read_at(file: Arc<SpoolFile>, offset: u64, len: u64) -> std::io::Result<Vec<u8>> {
    use std::os::unix::fs::FileExt as _;
    tokio::task::spawn_blocking(move || {
        let mut buf = vec![0u8; len as usize];
        file.file.read_exact_at(&mut buf, offset)?;
        Ok(buf)
    })
    .await
    .map_err(std::io::Error::other)?
}

#[cfg(test)]
mod tests {
    use std::os::unix::fs::{MetadataExt as _, PermissionsExt as _};

    use futures_util::TryStreamExt as _;

    use super::*;

    async fn collect(content: &Spooled) -> Vec<u8> {
        let chunks: Vec<Bytes> = content.stream().try_collect().await.unwrap();
        chunks.concat()
    }

    fn mode(path: &Path) -> u32 {
        std::fs::symlink_metadata(path).unwrap().mode() & 0o777
    }

    #[test]
    fn private_directories_are_new_and_private() {
        let (a, b) = (Spool::private().unwrap(), Spool::private().unwrap());
        assert_ne!(a.dir(), b.dir());
        assert_eq!(mode(a.dir()), 0o700);
        let path = a.dir().to_owned();
        drop(a);
        assert!(!path.exists(), "the last clone removes the directory");
    }

    #[test]
    fn named_directories_are_created_private() {
        let root = tempfile::tempdir().unwrap();
        let dir = root.path().join("a/work");
        let spool = Spool::new(&dir).unwrap();
        assert_eq!(spool.dir(), dir);
        assert_eq!(mode(&dir), 0o700);
        drop(spool);
        assert!(!dir.exists(), "a directory the spool created goes with it");
        assert!(root.path().join("a").exists(), "its parents stay");
    }

    #[tokio::test]
    async fn existing_named_directories_are_left_in_place() {
        let root = tempfile::tempdir().unwrap();
        let dir = root.path().join("work");
        std::fs::create_dir(&dir).unwrap();
        std::fs::write(dir.join("keep"), b"not the spool's").unwrap();
        let spool = Spool::new(&dir).unwrap();
        let content = spool.from_bytes(&b"spooled"[..]).await.unwrap();
        drop((spool, content));
        let left: Vec<_> = std::fs::read_dir(&dir)
            .unwrap()
            .map(|entry| entry.unwrap().file_name())
            .collect();
        assert_eq!(left, ["keep"], "only the spool's own files are removed");
    }

    #[test]
    fn unsafe_named_directories_are_refused() {
        let root = tempfile::tempdir().unwrap();

        let shared = root.path().join("shared");
        std::fs::create_dir(&shared).unwrap();
        std::fs::set_permissions(&shared, std::fs::Permissions::from_mode(0o777)).unwrap();
        let error = Spool::new(&shared).unwrap_err().to_string();
        assert!(error.contains("writable by other users"), "{error}");
        std::fs::set_permissions(&shared, std::fs::Permissions::from_mode(0o775)).unwrap();
        assert!(Spool::new(&shared).is_err());

        let private = root.path().join("private");
        std::fs::create_dir(&private).unwrap();
        let link = root.path().join("link");
        std::os::unix::fs::symlink(&private, &link).unwrap();
        let error = Spool::new(&link).unwrap_err().to_string();
        assert!(error.contains("not a directory"), "{error}");

        let file = root.path().join("file");
        std::fs::write(&file, b"").unwrap();
        assert!(Spool::new(&file).is_err());

        // Another user's directory (unless the tests run as root, who owns
        // it).
        if rustix::process::geteuid().as_raw() != 0 {
            let error = Spool::new("/").unwrap_err().to_string();
            assert!(error.contains("owned by another user"), "{error}");
        }
    }

    #[tokio::test]
    async fn serves_the_file_it_hashed_whatever_its_path_names_later() {
        let spool = Spool::private().unwrap();
        let content = spool.from_bytes(&b"hashed bytes"[..]).await.unwrap();
        assert_eq!(content.sha256, crate::sha256_hex(b"hashed bytes"));

        // Replace the spooled file's directory entry with another file.
        let other = spool.dir().join("other");
        std::fs::write(&other, b"substitute!!").unwrap();
        std::fs::rename(&other, &content.file._path).unwrap();

        assert_eq!(collect(&content).await, b"hashed bytes");
        assert_eq!(content.read(64).await.unwrap().unwrap(), b"hashed bytes");
    }

    #[tokio::test]
    async fn concurrent_streams_each_read_everything() {
        let spool = Spool::private().unwrap();
        let body: Vec<u8> = (0..(CHUNK * 2 + 17)).map(|i| i as u8).collect();
        let content = spool.from_bytes(body.clone()).await.unwrap();
        let (mut a, mut b) = (content.stream(), content.stream());
        let (mut got_a, mut got_b) = (Vec::new(), Vec::new());
        loop {
            let (x, y) = (a.next().await, b.next().await);
            if x.is_none() && y.is_none() {
                break;
            }
            got_a.extend_from_slice(&x.transpose().unwrap().unwrap_or_default());
            got_b.extend_from_slice(&y.transpose().unwrap().unwrap_or_default());
        }
        assert_eq!(got_a, body);
        assert_eq!(got_b, body);
    }
}
