//! The words for an [`AppError`], in the reader's language, for every surface
//! of the desktop and mobile apps (`locales/*/errors.ftl`).
//!
//! `eidola-app-core` is locale-free: it reports a typed error, a store holds
//! that error, and this module chooses the sentence **at render**, so a
//! language change repaints a failure already on screen. A pane calls
//! [`text`].
//!
//! **Every variant is matched by name**, and so is every refusal nested in
//! one, so a failure added to app-core does not compile here until it has
//! words. Where a sentence already exists for a surface of its own (a
//! transport's, a conversation's, a proxy setting's) it is used rather than
//! written twice.
//!
//! **Free text is quoted, never the message.** Several variants carry a string
//! a server, the system or a library wrote. The reader gets a sentence in
//! their own language saying what failed, and that string after it as quoted
//! detail. Two such strings are fixed sentences of app-core's own, and have
//! translations ([`AppError::attestation_refusal`]).

use eidola_app_core::error::{AppError, AttestationRefusal, IssuerKeyRefusal};
use eidola_app_core::subspaces::SpawnRefusal;
use eidola_app_core::updates::CheckFailure;
use eidola_app_core::{LoadRefusal, LocalModelFailure};
use gpui::{App, SharedString};

use crate::i18n::fmt::{ByteUnits, rules};
use crate::i18n::msg_in;
use crate::network_copy;
use crate::stores::spaces::{SpaceRefusal, is_discarded};

/// An error's words, in two parts.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ErrorCopy {
    /// What failed: a whole sentence in the reader's language.
    pub sentence: SharedString,
    /// What a server, the system or a library reported, as it came.
    pub detail: Option<SharedString>,
}

impl ErrorCopy {
    fn plain(sentence: SharedString) -> Self {
        Self {
            sentence,
            detail: None,
        }
    }

    fn detailed(sentence: SharedString, detail: &str) -> Self {
        let detail = detail.trim();
        Self {
            sentence,
            detail: (!detail.is_empty()).then(|| SharedString::from(detail.to_string())),
        }
    }
}

/// The error in the reader's active language: the sentence, then any detail in
/// quotation marks.
pub fn text(error: &AppError, cx: &App) -> SharedString {
    text_in(error, crate::i18n::active_locale(cx))
}

/// [`text`] in a named locale, for a surface raised before there is an [`App`].
pub fn text_in(error: &AppError, tag: &str) -> SharedString {
    joined(parts_in(error, tag), tag)
}

/// The words for a local model's failed download or load, in the active
/// language.
pub fn local_model_failure(failure: &LocalModelFailure, cx: &App) -> SharedString {
    let tag = crate::i18n::active_locale(cx);
    joined(local_model_parts(failure, tag), tag)
}

fn joined(ErrorCopy { sentence, detail }: ErrorCopy, tag: &str) -> SharedString {
    match detail {
        Some(detail) => msg_in::error_with_detail(tag, sentence.to_string(), detail.to_string()),
        None => sentence,
    }
}

/// An error's accessible name where it stands under the thing it is about: a
/// screen reader meets the alert without the row above it.
pub fn about(
    subject: impl Into<SharedString>,
    message: impl Into<SharedString>,
    cx: &App,
) -> SharedString {
    crate::i18n::msg::error_about(cx, subject.into().to_string(), message.into().to_string())
}

/// The words for a refused change to the Library, in the active language.
pub fn space_refusal(refusal: &SpaceRefusal, cx: &App) -> SharedString {
    use crate::i18n::msg;
    match refusal {
        SpaceRefusal::Create(e) => msg::error_space_create(cx, text(e, cx).to_string()),
        SpaceRefusal::Rename(e) => msg::error_space_rename(cx, text(e, cx).to_string()),
        SpaceRefusal::Archive(e) => msg::error_space_archive(cx, text(e, cx).to_string()),
        SpaceRefusal::AlreadyArchived => msg::error_space_already_archived(cx),
    }
}

/// The error's sentence and its detail apart, for a surface that sets the
/// detail in a line of its own.
pub fn parts_in(error: &AppError, tag: &str) -> ErrorCopy {
    let plain = ErrorCopy::plain;
    let detailed = ErrorCopy::detailed;
    match error {
        AppError::NotConfigured { .. } if is_discarded(error) => {
            plain(msg_in::error_space_discarded(tag))
        }
        AppError::NotConfigured { message } => detailed(msg_in::error_not_configured(tag), message),
        AppError::SpaceArchived { .. } => plain(msg_in::space_error_archived(tag)),
        AppError::NotJoined { .. } => plain(msg_in::space_error_not_joined(tag)),
        AppError::DrivenConversation { .. } => plain(msg_in::error_driven_conversation(tag)),
        AppError::WrongPostKind { message } => {
            detailed(msg_in::error_wrong_post_kind(tag), message)
        }
        AppError::SpawnRefused { refusal } => plain(spawn_refusal(refusal, tag)),
        #[cfg(feature = "desktop")]
        AppError::ProxyRefused { refusal } => plain(proxy_refusal(refusal, tag)),
        #[cfg(feature = "desktop")]
        AppError::UnsupportedRequest { refusal } => {
            use eidola_app_core::proxy::contract::RefusalKind;
            let kind = match refusal.kind {
                RefusalKind::Unsupported => "unsupported",
                RefusalKind::Invalid => "invalid",
                RefusalKind::TooLarge => "too-large",
            };
            detailed(msg_in::error_request_refused(tag, kind), &refusal.message)
        }
        AppError::Network { message } => detailed(msg_in::error_network(tag), message),
        AppError::Attestation { message } => match error.attestation_refusal() {
            Some(AttestationRefusal::UntrustedMeasurement) => {
                plain(msg_in::error_attestation_untrusted(tag))
            }
            Some(AttestationRefusal::CertificateMismatch) => {
                plain(msg_in::error_attestation_certificate(tag))
            }
            None => detailed(msg_in::error_attestation(tag), message),
        },
        AppError::Tor { failure } => plain(network_copy::tor_error_in(failure, tag)),
        AppError::Socks { failure } => plain(network_copy::socks_error_in(failure, tag)),
        AppError::TransportUnsupported { transport } => {
            plain(network_copy::unsupported_in(transport, tag))
        }
        AppError::TransportTargetRefused { transport, refusal } => {
            plain(network_copy::target_refused_in(transport, refusal, tag))
        }
        #[cfg(target_family = "wasm")]
        AppError::NoTransport => plain(msg_in::error_no_transport(tag)),
        AppError::Server {
            status, message, ..
        } => detailed(msg_in::error_server(tag, status.to_string()), message),
        AppError::Credential { message } => detailed(msg_in::error_credential(tag), message),
        // The server's issuer key failed a check this client makes for
        // itself. Worded as what the reader needs: they were protected,
        // nothing was charged, held credits still work, and (for a second
        // key) waiting for the next epoch is what clears it.
        AppError::IssuerKeyRefused { refusal } => plain(match refusal {
            IssuerKeyRefusal::NotOnCalendar => msg_in::space_error_issuer_key_off_calendar(tag),
            IssuerKeyRefusal::SecondKeyForEpoch { .. } => {
                msg_in::space_error_issuer_key_second_for_epoch(tag)
            }
            IssuerKeyRefusal::OneKeyForSeveralEpochs { .. } => {
                msg_in::space_error_issuer_key_reused(tag)
            }
        }),
        AppError::NoAccount => plain(msg_in::error_no_account(tag)),
        AppError::InsufficientBalance { .. } => plain(msg_in::error_insufficient_balance(tag)),
        // Not a balance problem, and the copy must not send the reader to buy
        // credit that would not help: what lifts it is a smaller request.
        AppError::HoldExceedsDenomination { .. } => {
            plain(msg_in::space_error_hold_exceeds_denomination(tag))
        }
        AppError::ProvisioningTimeout { message } => {
            detailed(msg_in::error_provisioning_timeout(tag), message)
        }
        AppError::UncachedRetryUnfunded => plain(msg_in::space_error_uncached_retry_unfunded(tag)),
        // The account service's terms gate, met at a conversion this request
        // needed: only the owner can lift it, and the Account pane is where.
        AppError::TermsAcceptanceRequired { .. } => plain(msg_in::space_error_terms_required(tag)),
        AppError::NotAParticipant { .. } => plain(msg_in::error_not_a_participant(tag)),
        AppError::Database { message } => detailed(msg_in::error_database(tag), message),
        AppError::DatabaseInUse { message, .. } => {
            detailed(msg_in::error_database_in_use(tag), message)
        }
        AppError::Config { message } => detailed(msg_in::error_config(tag), message),
        // The account carries the only copy of its secret. The id is all of it
        // that belongs in a sentence.
        AppError::AccountNotSaved { account, reason } => detailed(
            msg_in::error_account_not_saved(tag, account.account_id.clone()),
            reason,
        ),
        AppError::BackendDisabled { backend } => {
            plain(msg_in::backends_refused_disabled(tag, backend.clone()))
        }
        AppError::BackendHeld { backend, .. } => {
            plain(msg_in::error_backend_held(tag, backend.clone()))
        }
        AppError::BackendRestorable { backend, .. } => {
            plain(msg_in::error_backend_restorable(tag, backend.clone()))
        }
        AppError::ModelNoticeStale { .. } => plain(msg_in::error_model_notice_stale(tag)),
        AppError::Internal { message } => detailed(msg_in::error_internal(tag), message),
        AppError::LocalModel { message } => detailed(msg_in::error_local_model(tag), message),
        AppError::LocalEngine { failure } => local_model_parts(failure, tag),
        // An on-device model this profile has not added, one whose file went
        // away, and one whose file changed: each says what is true now and
        // that nothing was sent.
        AppError::LocalModelNotDownloaded { model } => plain(
            msg_in::space_error_local_model_not_added(tag, model.clone()),
        ),
        AppError::LocalModelMissing { model, path } => plain(
            msg_in::space_error_local_model_missing(tag, model.clone(), path.clone()),
        ),
        AppError::LocalModelChanged { model, .. } => {
            plain(msg_in::space_error_local_model_changed(tag, model.clone()))
        }
        AppError::Update { message } => detailed(msg_in::error_update(tag), message),
        AppError::ToolLoop { message } => detailed(msg_in::error_tool_loop(tag), message),
        // The model this turn would have used has left its backend's catalog.
        // It is named, because the reader's only way out is to change it, and
        // nothing answered in its place.
        AppError::ModelUnavailable { model } => {
            plain(msg_in::space_error_model_unavailable(tag, model.clone()))
        }
        // Still listed, with nothing serving it now: waiting is a way out as
        // well as choosing another model.
        AppError::ModelNotServing { model } => {
            plain(msg_in::space_error_model_not_serving(tag, model.clone()))
        }
        // A direct engine that refused the turn, or whose answer this app
        // refused: what happened, that nothing was answered, and where in
        // Settings the reader can act on it.
        AppError::EngineRefused { backend, refusal } => {
            plain(network_copy::engine_refused_in(backend, refusal, tag))
        }
        AppError::RegenerationInFlight { .. } => plain(msg_in::space_regenerating_elsewhere(tag)),
        // Without this crate's `desktop` feature the local proxy's refusals
        // have no words here and none can be raised, but another crate in the
        // same build can still turn them on in app-core. The desktop build has
        // no such arm, which is what keeps the match exhaustive.
        #[cfg(not(feature = "desktop"))]
        #[allow(unreachable_patterns)]
        other => detailed(msg_in::error_internal(tag), &other.to_string()),
    }
}

#[cfg(feature = "desktop")]
fn proxy_refusal(refusal: &eidola_app_core::proxy::ProxyRefusal, tag: &str) -> SharedString {
    use eidola_app_core::proxy::ProxyRefusal;
    match refusal {
        ProxyRefusal::NotAnAddress { value } => {
            msg_in::proxy_error_not_an_address(tag, value.clone())
        }
        ProxyRefusal::NoPort => msg_in::proxy_error_no_port(tag),
        ProxyRefusal::NotAPort { value } => msg_in::proxy_error_not_a_port(tag, value.clone()),
        ProxyRefusal::KeyNeedsName => msg_in::proxy_error_key_needs_name(tag),
        ProxyRefusal::CannotListen { address, reason } => {
            msg_in::proxy_error_cannot_listen(tag, address.clone(), reason.clone())
        }
    }
}

/// What went wrong with a local model's download or engine. Of an engine's
/// output, the detail is its last line.
fn local_model_parts(failure: &LocalModelFailure, tag: &str) -> ErrorCopy {
    use LocalModelFailure as F;
    let plain = ErrorCopy::plain;
    let detailed = ErrorCopy::detailed;
    let last_line = |output: &str| {
        let line = output.lines().rev().find(|line| !line.trim().is_empty());
        line.unwrap_or_default().to_string()
    };
    match failure {
        F::DownloadFailed { detail } => {
            detailed(msg_in::backends_local_failure_download(tag), detail)
        }
        F::DownloadRefused { status } => plain(msg_in::backends_local_failure_status(
            tag,
            status.to_string(),
        )),
        F::DownloadInterrupted { detail } => {
            detailed(msg_in::backends_local_failure_interrupted(tag), detail)
        }
        F::DownloadStalled { seconds } => {
            plain(msg_in::backends_local_failure_stalled(tag, *seconds as i64))
        }
        F::DownloadPartRefused { file_name, status } => plain(
            msg_in::backends_local_failure_part_refused(tag, status.to_string(), file_name.clone()),
        ),
        F::DownloadPartWrong { file_name } => plain(msg_in::backends_local_failure_part_wrong(
            tag,
            file_name.clone(),
        )),
        F::DownloadTooLarge { needed, available } => {
            plain(msg_in::backends_local_failure_disk_space(
                tag,
                rules::bytes(tag, *needed, ByteUnits::Decimal),
                rules::bytes(tag, *available, ByteUnits::Decimal),
            ))
        }
        F::DownloadNotSaved { detail, .. } => {
            detailed(msg_in::backends_local_failure_save(tag), detail)
        }
        F::DownloadNameTaken { file_name } => plain(msg_in::backends_local_failure_name_taken(
            tag,
            file_name.clone(),
        )),
        F::DownloadNotAdded { detail } => {
            detailed(msg_in::backends_local_failure_not_added(tag), detail)
        }
        F::EngineNotStarted { detail } => {
            detailed(msg_in::backends_local_failure_start(tag), detail)
        }
        F::EngineExitedLoading { output, .. } => detailed(
            msg_in::backends_local_failure_exited_loading(tag),
            &last_line(output),
        ),
        F::EngineTimedOut { seconds, output } => detailed(
            msg_in::backends_local_failure_timeout(tag, *seconds as i64),
            &last_line(output),
        ),
        F::EngineExited { output, .. } => detailed(
            msg_in::backends_local_failure_exited(tag),
            &last_line(output),
        ),
        F::EngineUnguarded { .. } => plain(msg_in::backends_local_failure_unguarded(tag)),
        F::EngineRefusedKey { .. } => plain(msg_in::backends_local_failure_key(tag)),
        F::EngineLoadStopped { .. } => plain(msg_in::backends_local_failure_stopped(tag)),
        F::EngineStillLoading { seconds } => {
            plain(msg_in::backends_local_failure_timeout(tag, *seconds as i64))
        }
        F::EngineLoadRefused { refusal, .. } => load_refusal_parts(refusal, tag),
        F::Other => detailed(msg_in::error_local_model(tag), &failure.to_string()),
    }
}

/// Why no engine was started for a load.
fn load_refusal_parts(refusal: &LoadRefusal, tag: &str) -> ErrorCopy {
    use LoadRefusal as R;
    let plain = ErrorCopy::plain;
    let detailed = ErrorCopy::detailed;
    let size = |bytes: u64| rules::bytes(tag, bytes, ByteUnits::Decimal);
    match refusal {
        R::Unsupported => plain(msg_in::backends_load_refused_unsupported(tag)),
        R::NoEngine => plain(msg_in::backends_load_refused_no_engine(tag)),
        R::WrongBackend { backend } => plain(msg_in::backends_load_refused_wrong_backend(
            tag,
            backend.clone(),
        )),
        R::BackendChanged { backend } => plain(msg_in::backends_load_refused_backend_changed(
            tag,
            backend.clone(),
        )),
        R::ModelChanged { model } => plain(msg_in::backends_load_refused_model_changed(
            tag,
            model.clone(),
        )),
        R::Unreadable { file, detail } => detailed(
            msg_in::backends_load_refused_unreadable(tag, file.clone()),
            detail,
        ),
        R::TooLarge { needed, budget } => plain(msg_in::backends_load_refused_too_large(
            tag,
            size(*needed),
            size(*budget),
        )),
        R::NoRoom { needed, held } => plain(msg_in::backends_load_refused_no_room(
            tag,
            size(*needed),
            size(*held),
        )),
        R::NoPort { detail } => detailed(
            msg_in::backends_load_refused_no_port(tag),
            detail.as_deref().unwrap_or_default(),
        ),
        R::KeyNotWritten { detail } => {
            detailed(msg_in::backends_load_refused_key_file(tag), detail)
        }
        R::Quitting => plain(msg_in::backends_load_refused_quitting(tag)),
        R::Other => plain(msg_in::error_local_model(tag)),
    }
}

/// Why a check for updates reached no verdict, in the active language, with
/// what the system said quoted. `None` for a cause this build has no words
/// for: the English that came with it is then all there is to quote.
pub fn update_check_failure(cause: &CheckFailure, cx: &App) -> Option<SharedString> {
    let tag = crate::i18n::active_locale(cx);
    let plain = ErrorCopy::plain;
    let detailed = ErrorCopy::detailed;
    let parts = match cause {
        CheckFailure::Unreachable { reason } => {
            detailed(msg_in::error_update_check_unreachable(tag), reason)
        }
        CheckFailure::Silent { seconds } => {
            plain(msg_in::error_update_check_silent(tag, *seconds as i64))
        }
        CheckFailure::Status { status } => {
            plain(msg_in::error_update_check_status(tag, status.to_string()))
        }
        CheckFailure::Unreadable => plain(msg_in::error_update_check_unreadable(tag)),
        CheckFailure::TorSetup { reason } => {
            detailed(msg_in::error_update_check_tor_setup(tag), reason)
        }
        CheckFailure::NoProxies => plain(msg_in::error_update_check_no_proxies(tag)),
        CheckFailure::Setup { reason } => detailed(msg_in::error_update_check_setup(tag), reason),
        CheckFailure::Other => return None,
    };
    Some(joined(parts, tag))
}

/// Why an agent could not open a conversation of its own.
fn spawn_refusal(refusal: &SpawnRefusal, tag: &str) -> SharedString {
    // A participant without a label is named by its id.
    fn named<'a>(id: &'a str, label: &'a Option<String>) -> &'a str {
        label
            .as_deref()
            .map(str::trim)
            .filter(|label| !label.is_empty())
            .unwrap_or(id)
    }
    // The message's selector, the name it holds, and its two figures.
    let (kind, name, count, limit): (&str, &str, String, String) = match refusal {
        SpawnRefusal::EmptyBrief => ("empty-brief", "", String::new(), String::new()),
        SpawnRefusal::UnknownParent { .. } => ("unknown-parent", "", String::new(), String::new()),
        SpawnRefusal::ParentArchived { .. } => {
            ("parent-archived", "", String::new(), String::new())
        }
        SpawnRefusal::SpawnerNotEligible { participant_id } => {
            ("spawner", participant_id, String::new(), String::new())
        }
        SpawnRefusal::TooDeep { depth, limit } => {
            ("too-deep", "", depth.to_string(), limit.to_string())
        }
        SpawnRefusal::TooManyLiveSubspaces { live, limit } => {
            ("too-many-open", "", live.to_string(), limit.to_string())
        }
        SpawnRefusal::TooManySubagents { requested, limit } => (
            "too-many-agents",
            "",
            requested.to_string(),
            limit.to_string(),
        ),
        SpawnRefusal::NoModelConfigured {
            participant_id,
            label,
        } => (
            "no-model",
            named(participant_id, label),
            String::new(),
            String::new(),
        ),
        SpawnRefusal::CapabilityNotHeld { name } => {
            ("capability", name, String::new(), String::new())
        }
        SpawnRefusal::ParticipantNotEligible {
            participant_id,
            label,
        } => (
            "not-eligible",
            named(participant_id, label),
            String::new(),
            String::new(),
        ),
        SpawnRefusal::ParticipantHasLeft {
            participant_id,
            label,
        } => (
            "has-left",
            named(participant_id, label),
            String::new(),
            String::new(),
        ),
        SpawnRefusal::AnchorNotInParent { .. } => ("anchor", "", String::new(), String::new()),
        SpawnRefusal::NothingToReportTo => {
            ("nothing-to-report-to", "", String::new(), String::new())
        }
    };
    msg_in::error_delegation(tag, kind, name.to_string(), count, limit)
}
