//! The proxy's JSON-lines record of what it served, missed and uploaded.
//!
//! One [`Event`] per line, flushed as it happens, so the record is complete
//! up to the moment the proxy stops however it stops. [`check`] reads it back:
//! a record whose proxy ran mirror-only fails on any miss, because BuildKit
//! falls back to the upstream registry on its own when a mirror fails, and the
//! build succeeding says nothing about where its inputs came from. For the
//! same reason a job whose Nix builds were to substitute through the proxy
//! fails if they asked it for nothing: Nix configured to use other caches
//! builds just as well.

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
    /// (from upstream) the content key it is stored under when it is
    /// published; `url` is the upstream URL of a `/http/` request.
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
    /// `/http/` content served from upstream for a URL pinned to nothing, and
    /// so not published.
    Unpinned { request: String },
    /// `/http/` content upstream answered with that matches none of its URL's
    /// pins: neither served nor published.
    Mismatch { request: String, sha256: String },
    /// A request the proxy could not serve.
    Miss { request: String, reason: String },
    /// A narinfo no source has: an answer, not a miss (Nix asks for every
    /// store path before it builds it).
    Absent { request: String },
    /// An object written to the mirror.
    Uploaded { key: String },
    /// An object the mirror refused or could not be reached for.
    UploadFailed { key: String, error: String },
    /// The proxy shut down cleanly, every upload finished. A record without
    /// it is incomplete: the proxy died while the build may have gone on
    /// without it.
    Stopped,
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
    pub absent: usize,
    /// Requests of the `/nix/` substituter (not `/nix/upload/`): what Nix
    /// asked the proxy for.
    pub nix_requests: usize,
    pub unpinned: Vec<String>,
    pub mismatches: Vec<(String, String)>,
    pub uploaded: usize,
    pub misses: Vec<(String, String)>,
    pub upload_failures: Vec<(String, String)>,
    pub stopped: bool,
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
            if let Event::Served { request, .. }
            | Event::Absent { request }
            | Event::Miss { request, .. } = &event
                && request.starts_with("/nix/")
                && !request.starts_with("/nix/upload/")
            {
                summary.nix_requests += 1;
            }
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
                Event::Absent { .. } => summary.absent += 1,
                Event::Unpinned { request } => summary.unpinned.push(request),
                Event::Mismatch { request, sha256 } => summary.mismatches.push((request, sha256)),
                Event::Miss { request, reason } => summary.misses.push((request, reason)),
                Event::Uploaded { .. } => summary.uploaded += 1,
                Event::UploadFailed { key, error } => summary.upload_failures.push((key, error)),
                Event::Stopped => summary.stopped = true,
            }
        }
        Ok(summary)
    }
}

/// Reads the record at `path`, prints a summary to stderr, and fails if the
/// proxy ran mirror-only and missed anything, or if the record does not show
/// the proxy starting and shutting down cleanly: a proxy that died partway
/// leaves BuildKit pulling from docker.io unrecorded. With `nix`, the job's
/// Nix builds were to substitute through the proxy, and it fails too if they
/// asked it for nothing.
pub fn check(path: &Path, nix: bool) -> anyhow::Result<Summary> {
    let summary = Summary::read(path)?;
    let Some(mode) = summary.mode else {
        anyhow::bail!("{} records no start event", path.display());
    };
    eprintln!(
        "input mirror ({mode}): {} served from the mirror, {} from upstream ({} unpinned), {} passed through, {} absent, {} Nix substituter requests, {} not matching their pins, {} uploaded, {} upload failures, {} misses",
        summary.from_mirror,
        summary.from_upstream,
        summary.unpinned.len(),
        summary.passthrough,
        summary.absent,
        summary.nix_requests,
        summary.mismatches.len(),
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
    for request in &summary.unpinned {
        eprintln!("unpinned (served, not published): {request}");
    }
    for (request, sha256) in &summary.mismatches {
        eprintln!(
            "warning: upstream answered {request} with {sha256}, which matches none of its pins"
        );
    }
    for (request, reason) in &summary.misses {
        eprintln!("miss: {request}: {reason}");
    }
    if !summary.stopped {
        anyhow::bail!(
            "{} records no clean shutdown: the proxy stopped early, and what the build fetched after that is unknown",
            path.display()
        );
    }
    if nix && summary.nix_requests == 0 {
        anyhow::bail!(
            "{}: Nix asked the proxy for nothing; the builds did not substitute through it",
            path.display()
        );
    }
    if mode == Mode::MirrorOnly && !summary.misses.is_empty() {
        anyhow::bail!(
            "{} inputs were not in the mirror; a mirror-only build may fetch nothing upstream",
            summary.misses.len()
        );
    }
    Ok(summary)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn record(events: &[Event]) -> tempfile::NamedTempFile {
        let file = tempfile::NamedTempFile::new().unwrap();
        let recorder = Recorder::create(file.path()).unwrap();
        for event in events {
            recorder.record(event);
        }
        file
    }

    fn started(mode: Mode) -> Event {
        Event::Started {
            mode,
            requested: mode,
        }
    }

    fn miss() -> Event {
        Event::Miss {
            request: "/v2/stagex/core-make/blobs/sha256:00".into(),
            reason: "not in the mirror".into(),
        }
    }

    #[test]
    fn a_clean_record_passes_in_every_mode() {
        for mode in [Mode::ReadWrite, Mode::ReadThrough, Mode::MirrorOnly] {
            let file = record(&[started(mode), Event::Stopped]);
            assert!(check(file.path(), false).is_ok(), "{mode}");
        }
    }

    #[test]
    fn misses_fail_only_mirror_only() {
        for mode in [Mode::ReadWrite, Mode::ReadThrough] {
            let file = record(&[started(mode), miss(), Event::Stopped]);
            assert!(check(file.path(), false).is_ok(), "{mode}");
        }
        let file = record(&[started(Mode::MirrorOnly), miss(), Event::Stopped]);
        let error = check(file.path(), false).unwrap_err().to_string();
        assert!(error.contains("not in the mirror"), "{error}");
    }

    #[test]
    fn a_record_without_a_clean_shutdown_fails() {
        for mode in [Mode::ReadWrite, Mode::ReadThrough, Mode::MirrorOnly] {
            let file = record(&[started(mode)]);
            let error = check(file.path(), false).unwrap_err().to_string();
            assert!(error.contains("no clean shutdown"), "{mode}: {error}");
        }
    }

    #[test]
    fn a_record_without_a_start_or_at_all_fails() {
        let file = record(&[Event::Stopped]);
        assert!(check(file.path(), false).is_err());
        let file = record(&[]);
        assert!(check(file.path(), false).is_err());
        assert!(check(Path::new("/nonexistent/record.jsonl"), false).is_err());
    }
}
