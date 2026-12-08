//! The proxy's JSON-lines record of what it served, missed and uploaded.
//!
//! One [`Event`] per line, flushed as it happens, so the record is complete
//! up to the moment the proxy stops however it stops. [`check`] reads it back:
//! a record whose proxy ran mirror-only fails on any miss, because BuildKit
//! falls back to the upstream registry on its own when a mirror fails, and the
//! build succeeding says nothing about where its inputs came from.

use std::io::{BufRead as _, Write as _};
use std::path::Path;
use std::sync::Mutex;

use anyhow::Context as _;
use serde::{Deserialize, Serialize};

use crate::Mode;

/// Where served content came from.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum Source {
    Mirror,
    Upstream,
}

/// One line of the record.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "event", rename_all = "kebab-case")]
pub enum Event {
    /// The proxy started. `requested` differs from `mode` when read-write was
    /// asked for without write credentials.
    Started { mode: Mode, requested: Mode },
    /// Content served in full. `key` is the mirror key it was read from, or
    /// (from upstream) the content key it is stored under; `url` is the
    /// upstream URL of a `/http/` request.
    Served {
        request: String,
        source: Source,
        sha256: String,
        size: u64,
        key: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        url: Option<String>,
    },
    /// A tag (not digest) manifest passed through from upstream, unstored.
    Passthrough { request: String, status: u16 },
    /// A request the proxy could not serve.
    Miss { request: String, reason: String },
    /// An object written to the mirror.
    Uploaded { key: String },
    /// An object the mirror refused or could not be reached for.
    UploadFailed { key: String, error: String },
}

/// Appends events to the record file.
pub struct Recorder {
    file: Mutex<std::fs::File>,
}

impl Recorder {
    /// Opens (creating or truncating) the record at `path`.
    pub fn create(path: &Path) -> anyhow::Result<Self> {
        let file = std::fs::File::create(path)
            .with_context(|| format!("creating the record {}", path.display()))?;
        Ok(Self {
            file: Mutex::new(file),
        })
    }

    pub fn record(&self, event: &Event) {
        let mut line = serde_json::to_vec(event).expect("events serialize");
        line.push(b'\n');
        let mut file = self.file.lock().unwrap_or_else(|e| e.into_inner());
        if let Err(error) = file.write_all(&line).and_then(|()| file.flush()) {
            tracing::error!(%error, "writing the record");
        }
    }
}

/// What a record holds, summarized.
#[derive(Debug, Default)]
pub struct Summary {
    pub mode: Option<Mode>,
    pub requested: Option<Mode>,
    pub from_mirror: usize,
    pub from_upstream: usize,
    pub passthrough: usize,
    pub uploaded: usize,
    pub misses: Vec<(String, String)>,
    pub upload_failures: Vec<(String, String)>,
}

impl Summary {
    pub fn read(path: &Path) -> anyhow::Result<Self> {
        let file = std::fs::File::open(path)
            .with_context(|| format!("opening the record {}", path.display()))?;
        let mut summary = Self::default();
        for (n, line) in std::io::BufReader::new(file).lines().enumerate() {
            let line = line?;
            if line.trim().is_empty() {
                continue;
            }
            let event: Event = serde_json::from_str(&line)
                .with_context(|| format!("{}:{}: not a record event", path.display(), n + 1))?;
            match event {
                Event::Started { mode, requested } => {
                    summary.mode = Some(mode);
                    summary.requested = Some(requested);
                }
                Event::Served { source, .. } => match source {
                    Source::Mirror => summary.from_mirror += 1,
                    Source::Upstream => summary.from_upstream += 1,
                },
                Event::Passthrough { .. } => summary.passthrough += 1,
                Event::Miss { request, reason } => summary.misses.push((request, reason)),
                Event::Uploaded { .. } => summary.uploaded += 1,
                Event::UploadFailed { key, error } => summary.upload_failures.push((key, error)),
            }
        }
        Ok(summary)
    }
}

/// Reads the record at `path`, prints a summary to stderr, and fails if the
/// proxy ran mirror-only and missed anything (or the record does not say how
/// it ran).
pub fn check(path: &Path) -> anyhow::Result<Summary> {
    let summary = Summary::read(path)?;
    let Some(mode) = summary.mode else {
        anyhow::bail!("{} records no start event", path.display());
    };
    eprintln!(
        "input mirror ({mode}): {} served from the mirror, {} from upstream, {} passed through, {} uploaded, {} upload failures, {} misses",
        summary.from_mirror,
        summary.from_upstream,
        summary.passthrough,
        summary.uploaded,
        summary.upload_failures.len(),
        summary.misses.len(),
    );
    if summary.requested != summary.mode {
        eprintln!(
            "warning: {} was requested; the proxy ran {mode}",
            summary.requested.map(|m| m.to_string()).unwrap_or_default()
        );
    }
    for (key, error) in &summary.upload_failures {
        eprintln!("warning: upload of {key} failed: {error}");
    }
    for (request, reason) in &summary.misses {
        eprintln!("miss: {request}: {reason}");
    }
    if mode == Mode::MirrorOnly && !summary.misses.is_empty() {
        anyhow::bail!(
            "{} inputs were not in the mirror; a mirror-only build may fetch nothing upstream",
            summary.misses.len()
        );
    }
    Ok(summary)
}
