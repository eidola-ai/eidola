//! What went wrong with a local model's download or engine, as data: the
//! surface showing it words it, and quotes what the system or the engine said.
//! `Display` is the English a log, the CLI and an API caller read.

use std::fmt;

use serde::{Deserialize, Serialize};

/// Why a model's last download or load ended
/// ([`LocalModelInfo::failure`](super::LocalModelInfo::failure)).
///
/// Every `detail` and `output` is text from the system, the server or the
/// engine, to be quoted and never translated.
/// **Serialized by the local control protocol** ([`crate::ipc`]): a rename
/// here is a wire change.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum LocalModelFailure {
    /// The request never got an answer.
    DownloadFailed { detail: String },
    /// The server answered with an error status.
    DownloadRefused { status: u16 },
    /// The connection broke partway through.
    DownloadInterrupted { detail: String },
    /// The server stopped sending for this long.
    DownloadStalled { seconds: u64 },
    /// What arrived could not be kept on disk.
    DownloadNotSaved { step: SaveStep, detail: String },
    /// A file of the download's name turned up while it was under way.
    DownloadNameTaken { file_name: String },
    /// The file is complete, but its row could not be written.
    DownloadNotAdded { detail: String },
    /// The engine program did not start.
    EngineNotStarted { detail: String },
    /// The engine ended before it was ready.
    EngineExitedLoading { status: Option<i32>, output: String },
    /// The engine was still not ready after this long.
    EngineTimedOut { seconds: u64, output: String },
    /// The engine ended while it was serving.
    EngineExited { status: Option<i32>, output: String },
    /// The engine served a request that carried no key.
    EngineUnguarded { status: String },
    /// The engine refused the key it was started with.
    EngineRefusedKey { status: String },
    /// The load was called off before the engine was ready: an unload, an
    /// eviction, a quit. `message` is the English for a log, never quoted to a
    /// reader.
    EngineLoadStopped { message: String },
    /// Another caller's load of the same model was still not ready after this
    /// long.
    EngineStillLoading { seconds: u64 },
    /// A failure this build has no kind for: `last_error` says what it was.
    #[serde(other)]
    Other,
}

/// The step at which a download could not be kept on disk.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SaveStep {
    CreateFolder,
    CreateFile,
    Write,
    Flush,
    Finalize,
    /// A step this build has no name for.
    #[serde(other)]
    Other,
}

impl fmt::Display for LocalModelFailure {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        const LEAD: &str = "local model error: ";
        match self {
            Self::DownloadFailed { detail } => write!(f, "{LEAD}download failed: {detail}"),
            Self::DownloadRefused { status } => write!(f, "{LEAD}download failed: HTTP {status}"),
            Self::DownloadInterrupted { detail } => {
                write!(f, "{LEAD}download interrupted: {detail}")
            }
            Self::DownloadStalled { seconds } => {
                write!(f, "{LEAD}download stalled: nothing received for {seconds}s")
            }
            Self::DownloadNotSaved { step, detail } => {
                let step = match step {
                    SaveStep::CreateFolder => "create models directory",
                    SaveStep::CreateFile => "create file",
                    SaveStep::Write => "write file",
                    SaveStep::Flush => "flush file",
                    SaveStep::Finalize => "finalize download",
                    SaveStep::Other => "save download",
                };
                write!(f, "{LEAD}failed to {step}: {detail}")
            }
            Self::DownloadNameTaken { file_name } => write!(
                f,
                "{LEAD}`{file_name}` appeared in the models directory while it downloaded — it \
                 was left as it is"
            ),
            Self::DownloadNotAdded { detail } => {
                write!(f, "downloaded, but could not be added: {detail}")
            }
            Self::EngineNotStarted { detail } => {
                write!(f, "failed to start llama-server: {detail}")
            }
            Self::EngineExitedLoading { status, output } => write!(
                f,
                "llama-server exited during load (status {status:?}). Last output:\n{output}"
            ),
            Self::EngineTimedOut { seconds, output } => write!(
                f,
                "llama-server did not become ready within {seconds}s. Last output:\n{output}"
            ),
            Self::EngineExited { status, output } => write!(
                f,
                "llama-server exited unexpectedly (status {status:?}). Last output:\n{output}"
            ),
            Self::EngineUnguarded { status } => write!(
                f,
                "llama-server answered a request without its API key (status {status}); not \
                 serving from an engine other accounts on this machine could use"
            ),
            Self::EngineRefusedKey { status } => write!(
                f,
                "llama-server refused the API key it was started with (status {status})"
            ),
            Self::EngineLoadStopped { message } => f.write_str(message),
            Self::EngineStillLoading { seconds } => {
                write!(f, "engine did not become ready within {seconds}s")
            }
            Self::Other => write!(f, "{LEAD}unknown failure"),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::{LocalModelInfo, LocalModelOrigin, LocalModelStatus};
    use super::*;

    #[test]
    fn the_english_names_what_failed_and_ends_with_what_was_said() {
        let refused = LocalModelFailure::DownloadRefused { status: 404 };
        assert_eq!(
            refused.to_string(),
            "local model error: download failed: HTTP 404"
        );
        let unsaved = LocalModelFailure::DownloadNotSaved {
            step: SaveStep::Write,
            detail: "disk full".into(),
        };
        assert_eq!(
            unsaved.to_string(),
            "local model error: failed to write file: disk full"
        );
        let exited = LocalModelFailure::EngineExitedLoading {
            status: Some(1),
            output: "bad magic".into(),
        };
        assert_eq!(
            exited.to_string(),
            "llama-server exited during load (status Some(1)). Last output:\nbad magic"
        );
    }

    /// A peer that sends only the English, or a failure or a step of one this
    /// build has no kind for, is still understood.
    #[test]
    fn a_row_whose_failure_is_not_known_here_still_reads() {
        let mut row = serde_json::to_value(LocalModelInfo {
            id: "a@local".into(),
            slug: "a".into(),
            display_name: "A".into(),
            file_name: "a.gguf".into(),
            size_bytes: None,
            source_url: None,
            status: LocalModelStatus::Available,
            last_error: Some("HTTP 500".into()),
            failure: None,
            on_disk: false,
            spec: None,
            origin: LocalModelOrigin::Managed,
            path: None,
            sha256: None,
            integrity: None,
        })
        .unwrap();
        let mut read = |failure: Option<serde_json::Value>| -> LocalModelInfo {
            let fields = row.as_object_mut().unwrap();
            fields.remove("failure");
            if let Some(failure) = failure {
                fields.insert("failure".into(), failure);
            }
            serde_json::from_value(row.clone()).unwrap()
        };
        let bare = read(None);
        assert_eq!(bare.last_error.as_deref(), Some("HTTP 500"));
        assert_eq!(bare.failure, None);
        let newer = read(Some(serde_json::json!({ "kind": "melted", "degrees": 90 })));
        assert_eq!(newer.last_error.as_deref(), Some("HTTP 500"));
        assert_eq!(newer.failure, Some(LocalModelFailure::Other));
        let step = serde_json::json!({
            "kind": "download_not_saved", "step": "polish", "detail": "disk full",
        });
        assert_eq!(
            read(Some(step)).failure,
            Some(LocalModelFailure::DownloadNotSaved {
                step: SaveStep::Other,
                detail: "disk full".into(),
            })
        );
        for known in [
            LocalModelFailure::DownloadRefused { status: 404 },
            LocalModelFailure::EngineExited {
                status: Some(1),
                output: "bad magic".into(),
            },
        ] {
            let sent = serde_json::to_value(&known).unwrap();
            assert_eq!(read(Some(sent)).failure, Some(known));
        }
    }
}
