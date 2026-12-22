//! The words for how requests reach the network — a transport's name, the Tor
//! client's status, and every typed refusal a transport can answer with — for
//! every surface that shows one (`locales/*/network.ftl`).
//!
//! **Typed values in, words out, at render** (the localization doctrine's
//! "state holds the value, render chooses the words"): app-core hands over
//! `AppError::Tor { failure }`, `AppError::Socks { failure }`,
//! `AppError::TransportUnsupported` and `AppError::TransportTargetRefused`,
//! each carrying data rather than prose, and nothing here is ever cached. A
//! surface holding any `AppError` asks [`crate::error_copy`], which uses these
//! sentences for the four.
//!
//! **The caller names the voice**, as `plans::PlanLabels` does: a fully
//! localized surface (Settings ▸ Network, the conversation window, onboarding)
//! asks for the reader's language, and one still English around these words
//! (Settings ▸ Backends, Account, Wallet) pins the source locale — a translated
//! row inside an English page is the failure the wholesale-menu rule names.
//! There is still exactly one definition of each sentence; a pane's extraction
//! swaps its [`Voice`] and nothing else.

use eidola_app_core::EngineRefusal;
use eidola_app_core::error::AppError;
use eidola_app_core::{
    BackendTransport, SocksFailure, TorBlockReason, TorFailure, TorState, TransportTargetRefusal,
};
use gpui::{App, SharedString};

use crate::error_copy;
use crate::i18n::msg_in;
use crate::stores::network::{InputRefusal, NetworkError};

/// Which language a host wants these words in.
#[derive(Clone, Copy, Debug)]
pub enum Voice {
    /// The reader's active locale, asked for at render.
    Active,
    /// One locale, named — for a host still English around these words.
    Fixed(&'static str),
}

impl Voice {
    /// The source locale, for a host whose page is still English.
    pub fn english() -> Self {
        Voice::Fixed(crate::i18n::SOURCE_LOCALE)
    }

    /// The locale to format in, **read at render** — never captured, so a
    /// locale change repaints everything said in the active voice.
    pub fn tag(self, cx: &App) -> &'static str {
        match self {
            Voice::Active => crate::i18n::active_locale(cx),
            Voice::Fixed(tag) => tag,
        }
    }
}

/// The token a message selects on for a transport. Never shown.
pub fn token(transport: &BackendTransport) -> &'static str {
    transport.as_str()
}

/// A transport's name, as a reader chooses it ("Tor", "SOCKS proxies").
pub fn name(transport: &BackendTransport, voice: Voice, cx: &App) -> SharedString {
    msg_in::network_name(voice.tag(cx), token(transport))
}

/// How a request travels, as a phrase inside a sentence ("over Tor").
pub fn route(transport: &BackendTransport, voice: Voice, cx: &App) -> SharedString {
    msg_in::network_route(voice.tag(cx), token(transport))
}

/// Tor's status, as one sentence.
pub fn tor_status(state: Option<&TorState>, voice: Voice, cx: &App) -> SharedString {
    let tag = voice.tag(cx);
    let status = |kind: &str| msg_in::network_tor_status(tag, kind, 0);
    match state {
        None => status("loading"),
        Some(TorState::Off) => status("off"),
        Some(TorState::NotStarted) => status("not-started"),
        Some(TorState::Bootstrapping { percent }) => {
            msg_in::network_tor_status(tag, "starting", *percent)
        }
        Some(TorState::Ready) => status("ready"),
        Some(TorState::Blocked {
            reason, percent, ..
        }) => msg_in::network_tor_blocked(tag, block_token(reason), *percent),
        Some(TorState::Failed { .. }) => status("failed"),
        Some(TorState::UpdateRequired) => status("update-required"),
        // A state this build does not know yet: said as plainly as possible
        // rather than as something it is not.
        Some(_) => status("loading"),
    }
}

fn block_token(reason: &TorBlockReason) -> &'static str {
    match reason {
        TorBlockReason::Offline => "offline",
        TorBlockReason::Filtered => "filtered",
        TorBlockReason::CantReachTor => "cant-reach",
        TorBlockReason::ClockSkewed => "clock",
        TorBlockReason::CantBootstrap => "directory",
        TorBlockReason::CacheInUse => "cache-in-use",
        _ => "other",
    }
}

/// Why Tor could not carry a request, as a clause.
fn tor_why(failure: &TorFailure, tag: &str) -> SharedString {
    let (kind, progress) = match failure {
        TorFailure::UpdateRequired => ("update-required", 0),
        TorFailure::NotBootstrapped { .. } => ("not-started", 0),
        TorFailure::Bootstrapping { percent } => ("starting", *percent),
        TorFailure::Blocked { .. } => ("blocked", 0),
        TorFailure::TimedOut => ("timed-out", 0),
        TorFailure::Refused => ("refused", 0),
        TorFailure::HostNotFound => ("host-not-found", 0),
        TorFailure::InvalidTarget => ("invalid-target", 0),
        TorFailure::Setup { .. } => ("setup", 0),
        TorFailure::Network { .. } => ("network", 0),
    };
    msg_in::network_tor_why(tag, kind, progress)
}

/// Why the SOCKS pool could not carry a request, as a clause.
fn socks_why(failure: &SocksFailure, tag: &str) -> SharedString {
    let (kind, proxy, code) = match failure {
        SocksFailure::EmptyPool => ("empty", String::new(), 0),
        SocksFailure::Unreachable { proxy, .. } => ("unreachable", proxy.clone(), 0),
        SocksFailure::AuthRefused { proxy } => ("auth", proxy.clone(), 0),
        SocksFailure::Refused { proxy, code } => ("refused", proxy.clone(), *code),
        SocksFailure::TimedOut => ("timed-out", String::new(), 0),
        SocksFailure::Protocol { proxy, .. } => ("protocol", proxy.clone(), 0),
        SocksFailure::InvalidTarget => ("invalid-target", String::new(), 0),
    };
    msg_in::network_socks_why(tag, kind, proxy, code)
}

fn refusal_token(refusal: &TransportTargetRefusal) -> &'static str {
    match refusal {
        TransportTargetRefusal::NotHttps => "not-https",
        TransportTargetRefusal::LocalHost => "local-host",
        TransportTargetRefusal::NoUrl => "no-url",
    }
}

/// The sentence for a request Tor could not carry.
pub(crate) fn tor_error_in(failure: &TorFailure, tag: &str) -> SharedString {
    msg_in::network_error_tor(tag, tor_why(failure, tag).to_string())
}

/// The sentence for a request the SOCKS pool could not carry.
pub(crate) fn socks_error_in(failure: &SocksFailure, tag: &str) -> SharedString {
    msg_in::network_error_socks(tag, socks_why(failure, tag).to_string())
}

/// The sentence for a transport this build does not have.
pub(crate) fn unsupported_in(transport: &BackendTransport, tag: &str) -> SharedString {
    msg_in::network_error_unsupported(
        tag,
        msg_in::network_route(tag, token(transport)).to_string(),
    )
}

/// The sentence for an external server its transport cannot reach.
pub(crate) fn target_refused_in(
    transport: &BackendTransport,
    refusal: &TransportTargetRefusal,
    tag: &str,
) -> SharedString {
    msg_in::network_error_target(
        tag,
        refusal_token(refusal),
        msg_in::network_route(tag, token(transport)).to_string(),
    )
}

/// A refusal standing under one of the Network pane's controls.
pub fn network_error(error: &NetworkError, voice: Voice, cx: &App) -> SharedString {
    let tag = voice.tag(cx);
    match error {
        NetworkError::Core(e) => error_copy::text_as(e, voice, cx),
        NetworkError::Input(refusal) => match refusal {
            InputRefusal::NotAProxyAddress { value } => {
                msg_in::network_error_not_an_address(tag, value.clone())
            }
            InputRefusal::HalfCredentials => msg_in::network_error_half_credentials(tag),
            InputRefusal::CredentialTooLong => msg_in::network_error_credential_too_long(tag),
            InputRefusal::NotACountry { value } => {
                msg_in::network_error_not_a_country(tag, value.clone())
            }
        },
    }
}

/// A warm-up's failure, for the one case the status cannot say itself: the
/// client could not be set up at all, so the status still reads "not
/// started". Every other failure is the status's own (blocked, starting, an
/// update required), and saying it twice would only disagree with it later.
pub fn warm_error(
    error: &AppError,
    state: Option<&TorState>,
    voice: Voice,
    cx: &App,
) -> Option<SharedString> {
    match error {
        AppError::Tor {
            failure: TorFailure::Setup { message },
        } => Some(msg_in::network_error_setup(voice.tag(cx), message.clone())),
        AppError::Tor { .. } => None,
        other if !matches!(state, Some(TorState::Ready)) => {
            Some(error_copy::text_as(other, voice, cx))
        }
        _ => None,
    }
}

/// What a message about a direct engine's refusal selects on, with the hash and
/// the engine's own words it may hold.
fn engine_token(refusal: &EngineRefusal) -> (&'static str, String, String) {
    let none = String::new;
    let short = |sha256: &str| format!("sha256:{}…", &sha256[..12.min(sha256.len())]);
    match refusal {
        EngineRefusal::NoToken => ("no-token", none(), none()),
        EngineRefusal::InfoUnreadable => ("info-unreadable", none(), none()),
        EngineRefusal::UnknownWeights { sha256 } => ("unknown-weights", short(sha256), none()),
        EngineRefusal::UnpinnedModelName | EngineRefusal::UnverifiedWeights => {
            ("unverified", none(), none())
        }
        EngineRefusal::UnboundPin { sha256 } => ("unbound-pin", short(sha256), none()),
        EngineRefusal::Misconfigured { status: 401, .. } => ("wrong-token", none(), none()),
        EngineRefusal::Misconfigured {
            status: 412 | 428, ..
        } => ("weights-mismatch", none(), none()),
        EngineRefusal::Misconfigured { .. } => ("no-model", none(), none()),
        EngineRefusal::Overloaded => ("overloaded", none(), none()),
        EngineRefusal::Failed { error_type } => ("failed", none(), error_type.clone()),
        EngineRefusal::Unresponsive => ("unresponsive", none(), none()),
    }
}

/// The same for any error met while asking a direct engine something, or
/// `None` for one with no sentence about an engine.
pub fn engine_refusal_token(error: &AppError) -> Option<(&'static str, String, String)> {
    let none = String::new;
    Some(match error {
        AppError::EngineRefused { refusal, .. } => engine_token(refusal),
        AppError::BackendDisabled { .. } => ("disabled", none(), none()),
        AppError::Network { message } => ("unreachable", none(), message.clone()),
        AppError::Attestation { message } => ("attestation", none(), message.clone()),
        _ => return None,
    })
}

/// The sentence for a turn a direct engine refused, or whose answer this app
/// refused.
pub(crate) fn engine_refused_in(backend: &str, refusal: &EngineRefusal, tag: &str) -> SharedString {
    let (token, hash, words) = engine_token(refusal);
    msg_in::space_error_engine(tag, token, backend.to_string(), hash, words)
}

/// The sentence for a turn that asked a direct engine that is turned off. An
/// engine holds no account or wallet, so the gateway's sentence about them is
/// not its own.
pub fn engine_disabled(backend: &str, cx: &App) -> SharedString {
    crate::i18n::msg::space_error_engine(
        cx,
        "disabled",
        backend.to_string(),
        String::new(),
        String::new(),
    )
}
