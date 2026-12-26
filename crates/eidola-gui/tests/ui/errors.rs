//! What a reader is told when something fails (`eidola_gui::error_copy`):
//! every failure app-core can report has words in every shipped language, and
//! one already on screen follows a language change.

use eidola_app_core::error::{AccountSecret, AppError, IssuerKeyRefusal, UnsavedAccount};
use eidola_app_core::proxy::ProxyRefusal;
use eidola_app_core::proxy::contract::{RefusalKind, RequestRefusal};
use eidola_app_core::subspaces::SpawnRefusal;
use eidola_app_core::{
    BackendHoldings, BackendTransport, EngineRefusal, GlobalAgentInfo, LoadRefusal,
    LocalModelFailure, SocksFailure, TorBlockReason, TorFailure, TransportTargetRefusal,
};
use eidola_gui::agents_settings::AgentsSettingsView;
use eidola_gui::error_copy;
use eidola_gui::i18n::{self, msg_in};
use eidola_gui::probe;
use eidola_gui::record::{RecordError, RecordView, record_error_copy};
use eidola_gui::stores::spaces::SpaceRefusal;
use eidola_gui::stores::{Stores, StoresStub};
use gpui::{AnyWindowHandle, AppContext as _, Entity, TestAppContext};
use gpui_component::Root;

const TRANSLATED: [&str; 4] = ["es", "fr", "zh-Hans", "zh-Hant"];
const SECRET: &str = "the-only-copy-of-this-secret";
/// What a server or a library is made to say in these errors.
const RAW: &str = "raw words from elsewhere";

fn raw() -> String {
    RAW.into()
}

fn holdings() -> BackendHoldings {
    BackendHoldings {
        account: true,
        active_credits: 5,
        spending: 0,
        pending_issuances: 0,
        wallet_rows: 1,
    }
}

/// Every variant, and every refusal nested in one. `error_copy::parts_in` is
/// what makes a new one a compile error; this is what reads the words.
fn every_error() -> Vec<AppError> {
    let mut all = vec![
        AppError::NotConfigured { message: raw() },
        AppError::SpaceArchived {
            space_id: "s".into(),
        },
        AppError::NotJoined {
            space_id: "s".into(),
        },
        AppError::DrivenConversation {
            space_id: "s".into(),
        },
        AppError::WrongPostKind { message: raw() },
        AppError::Network { message: raw() },
        AppError::Attestation { message: raw() },
        AppError::TransportUnsupported {
            transport: BackendTransport::Tor,
        },
        AppError::Server {
            status: 503,
            message: raw(),
        },
        AppError::Credential { message: raw() },
        AppError::NoAccount,
        AppError::InsufficientBalance {
            available: 1,
            required: 2,
        },
        AppError::HoldExceedsDenomination {
            hold: 2,
            denomination: 1,
        },
        AppError::ProvisioningTimeout { message: raw() },
        AppError::UncachedRetryUnfunded,
        AppError::TermsAcceptanceRequired { message: raw() },
        AppError::NotAParticipant {
            participant_id: "p".into(),
            action_id: "a".into(),
        },
        AppError::Database { message: raw() },
        AppError::DatabaseInUse {
            pid: Some(4321),
            message: raw(),
        },
        AppError::Config { message: raw() },
        AppError::AccountNotSaved {
            account: Box::new(UnsavedAccount {
                account_id: "account-1".into(),
                secret: AccountSecret::new(SECRET.into()),
                terms: eidola_app_core::TermsAcceptance::Complete,
                recovery_file: None,
            }),
            reason: raw(),
        },
        AppError::BackendDisabled {
            backend: "my-box".into(),
        },
        AppError::BackendHeld {
            backend: "my-box".into(),
            holdings: holdings(),
        },
        AppError::BackendRestorable {
            backend: "my-box".into(),
            holdings: holdings(),
        },
        AppError::ModelNoticeStale {
            participant_id: "p".into(),
        },
        AppError::Internal { message: raw() },
        AppError::LocalModel { message: raw() },
        AppError::LocalEngine {
            failure: LocalModelFailure::EngineNotStarted { detail: raw() },
        },
        AppError::LocalEngine {
            failure: LocalModelFailure::EngineExitedLoading {
                status: Some(1),
                output: format!("loading\n{}\n", raw()),
            },
        },
        AppError::LocalEngine {
            failure: LocalModelFailure::EngineLoadStopped {
                message: "load cancelled".into(),
            },
        },
        AppError::LocalEngine {
            failure: LocalModelFailure::EngineStillLoading { seconds: 60 },
        },
        AppError::LocalModelNotDownloaded {
            model: "wisp@local".into(),
        },
        AppError::LocalModelMissing {
            model: "wisp@local".into(),
            path: "/models/wisp.gguf".into(),
        },
        AppError::LocalModelChanged {
            model: "wisp@local".into(),
            accepted_sha256: "aa".into(),
            found_sha256: "bb".into(),
        },
        AppError::Update { message: raw() },
        AppError::ToolLoop { message: raw() },
        AppError::ModelUnavailable {
            model: "wisp".into(),
        },
        AppError::ModelNotServing {
            model: "wisp".into(),
        },
        AppError::RegenerationInFlight {
            item_id: "i".into(),
        },
    ];
    all.extend(
        [
            LoadRefusal::Unsupported,
            LoadRefusal::NoEngine,
            LoadRefusal::WrongBackend {
                backend: "my-box".into(),
            },
            LoadRefusal::BackendChanged {
                backend: "local".into(),
            },
            LoadRefusal::ModelChanged {
                model: "wisp@local".into(),
            },
            LoadRefusal::Unreadable {
                file: "wisp.gguf".into(),
                detail: raw(),
            },
            LoadRefusal::TooLarge {
                needed: 20_000_000_000,
                budget: 12_500_000_000,
            },
            LoadRefusal::NoRoom {
                needed: 8_000_000_000,
                held: 9_000_000_000,
            },
            LoadRefusal::NoPort { detail: None },
            LoadRefusal::NoPort {
                detail: Some(raw()),
            },
            LoadRefusal::KeyNotWritten { detail: raw() },
            LoadRefusal::Quitting,
        ]
        .map(|refusal| AppError::LocalEngine {
            failure: LocalModelFailure::EngineLoadRefused {
                model: None,
                refusal,
            },
        }),
    );
    all.extend(
        [
            SpawnRefusal::EmptyBrief,
            SpawnRefusal::UnknownParent {
                space_id: "s".into(),
            },
            SpawnRefusal::ParentArchived {
                space_id: "s".into(),
            },
            SpawnRefusal::SpawnerNotEligible {
                participant_id: "p".into(),
            },
            SpawnRefusal::TooDeep { depth: 4, limit: 3 },
            SpawnRefusal::TooManyLiveSubspaces { live: 9, limit: 8 },
            SpawnRefusal::TooManySubagents {
                requested: 7,
                limit: 6,
            },
            SpawnRefusal::NoModelConfigured {
                participant_id: "p".into(),
                label: Some("Ada".into()),
            },
            SpawnRefusal::CapabilityNotHeld {
                name: "web_search".into(),
            },
            SpawnRefusal::ParticipantNotEligible {
                participant_id: "p".into(),
                label: Some("Ada".into()),
            },
            SpawnRefusal::ParticipantHasLeft {
                participant_id: "p".into(),
                label: Some("Ada".into()),
            },
            SpawnRefusal::AnchorNotInParent {
                action_id: "a".into(),
            },
            SpawnRefusal::NothingToReportTo,
        ]
        .map(|refusal| AppError::SpawnRefused { refusal }),
    );
    all.extend(
        [
            ProxyRefusal::NotAnAddress {
                value: "localhost".into(),
            },
            ProxyRefusal::NoPort,
            ProxyRefusal::NotAPort { value: "x".into() },
            ProxyRefusal::KeyNeedsName,
            ProxyRefusal::CannotListen {
                address: "127.0.0.1:1".into(),
                reason: raw(),
            },
        ]
        .map(|refusal| AppError::ProxyRefused { refusal }),
    );
    all.extend(
        [
            RefusalKind::Unsupported,
            RefusalKind::Invalid,
            RefusalKind::TooLarge,
        ]
        .map(|kind| AppError::UnsupportedRequest {
            refusal: RequestRefusal {
                param: "tools".into(),
                kind,
                message: raw(),
            },
        }),
    );
    all.extend(
        [
            TorFailure::UpdateRequired,
            TorFailure::NotBootstrapped { message: raw() },
            TorFailure::Bootstrapping { percent: 40 },
            TorFailure::Blocked {
                reason: TorBlockReason::Offline,
                message: raw(),
            },
            TorFailure::TimedOut,
            TorFailure::Refused,
            TorFailure::HostNotFound,
            TorFailure::InvalidTarget,
            TorFailure::Network { message: raw() },
            TorFailure::Setup { message: raw() },
        ]
        .map(|failure| AppError::Tor { failure }),
    );
    let proxy = || "10.64.0.1:1080".to_string();
    all.extend(
        [
            SocksFailure::EmptyPool,
            SocksFailure::Unreachable {
                proxy: proxy(),
                message: raw(),
            },
            SocksFailure::AuthRefused { proxy: proxy() },
            SocksFailure::Refused {
                proxy: proxy(),
                code: 5,
            },
            SocksFailure::TimedOut,
            SocksFailure::Protocol {
                proxy: proxy(),
                message: raw(),
            },
            SocksFailure::InvalidTarget,
        ]
        .map(|failure| AppError::Socks { failure }),
    );
    all.extend(
        [
            TransportTargetRefusal::NotHttps,
            TransportTargetRefusal::LocalHost,
            TransportTargetRefusal::NoUrl,
        ]
        .map(|refusal| AppError::TransportTargetRefused {
            transport: BackendTransport::Tor,
            refusal,
        }),
    );
    all.extend(
        [
            IssuerKeyRefusal::NotOnCalendar,
            IssuerKeyRefusal::SecondKeyForEpoch { epoch: 1 },
            IssuerKeyRefusal::OneKeyForSeveralEpochs { epoch: 1 },
        ]
        .map(|refusal| AppError::IssuerKeyRefused { refusal }),
    );
    all.extend(
        [
            EngineRefusal::NoToken,
            EngineRefusal::Overloaded,
            EngineRefusal::Unresponsive,
            EngineRefusal::Failed { error_type: raw() },
        ]
        .map(|refusal| AppError::EngineRefused {
            backend: "node".into(),
            refusal,
        }),
    );
    all
}

#[test]
fn every_failure_has_words_in_every_language() {
    for error in every_error() {
        let english = error_copy::parts_in(&error, "en");
        assert!(!english.sentence.is_empty(), "{error:?}");
        for tag in TRANSLATED {
            let words = error_copy::parts_in(&error, tag);
            assert_ne!(
                words.sentence, english.sentence,
                "{error:?} reads in English in {tag}"
            );
            assert_eq!(
                words.detail, english.detail,
                "{error:?}: the raw detail is the same in {tag}"
            );
        }
        for tag in TRANSLATED.into_iter().chain(["en"]) {
            let text = error_copy::text_in(&error, tag);
            assert!(!text.contains(['{', '}']), "{error:?} in {tag}: {text}");
            assert!(!text.contains(SECRET), "the secret is shown in {tag}");
        }
    }
}

/// An engine that did not come up is worded wherever its failure turns up, and
/// this app's own English about it is never quoted.
#[test]
fn an_engine_that_did_not_start_is_worded() {
    let said = |failure| error_copy::parts_in(&AppError::LocalEngine { failure }, "fr");
    let exited = said(LocalModelFailure::EngineExitedLoading {
        status: Some(1),
        output: "loading\nbad magic\n".into(),
    });
    assert_eq!(
        exited.sentence,
        msg_in::backends_local_failure_exited_loading("fr")
    );
    assert_eq!(exited.detail.as_deref(), Some("bad magic"));
    let stopped = said(LocalModelFailure::EngineLoadStopped {
        message: "load cancelled".into(),
    });
    assert_eq!(
        stopped.sentence,
        msg_in::backends_local_failure_stopped("fr")
    );
    assert_eq!(stopped.detail, None);
}

/// The memory a refused load names is written as the reader's language writes
/// sizes.
#[test]
fn a_refused_loads_figures_follow_the_language() {
    let error = AppError::LocalEngine {
        failure: LocalModelFailure::EngineLoadRefused {
            model: Some("wisp@local".into()),
            refusal: LoadRefusal::TooLarge {
                needed: 20_000_000_000,
                budget: 12_500_000_000,
            },
        },
    };
    for (tag, needed, budget) in [
        ("en", "20.00 GB", "12.50 GB"),
        ("fr", "20,00\u{a0}Go", "12,50\u{a0}Go"),
    ] {
        let text = error_copy::text_in(&error, tag);
        assert!(text.contains(needed) && text.contains(budget), "{text}");
    }
}

/// A string nobody here wrote never stands as the message: it is quoted, after
/// a sentence that says what failed.
#[test]
fn what_a_server_or_a_library_said_is_quoted_as_detail() {
    let error = AppError::Network { message: raw() };
    for (tag, expected) in [
        (
            "en",
            "A network request failed. Details: “raw words from elsewhere”",
        ),
        (
            "es",
            "Falló una solicitud de red. Detalles: «raw words from elsewhere»",
        ),
        (
            "fr",
            "Une requête réseau a échoué. Détails\u{a0}: «\u{a0}raw words from elsewhere\u{a0}»",
        ),
        ("zh-Hans", "网络请求失败。详情：“raw words from elsewhere”"),
        (
            "zh-Hant",
            "網路請求失敗。詳細資訊：「raw words from elsewhere」",
        ),
    ] {
        assert_eq!(error_copy::text_in(&error, tag), expected);
    }
    // Nothing to quote, so no empty quotation marks.
    let silent = AppError::Network {
        message: " ".into(),
    };
    assert_eq!(
        error_copy::text_in(&silent, "en"),
        "A network request failed."
    );
}

/// The two attestation failures with a translation say what the English says,
/// named by the setting and the certificate they are about.
#[test]
fn a_named_attestation_refusal_is_said_whole_in_every_language() {
    use eidola_app_core::error::AttestationRefusal;
    for (message, refusal, about) in [
        (
            "the server's enclave measurement is not in your trusted_measurements list. The \
             running server version is not trusted by this client.",
            AttestationRefusal::UntrustedMeasurement,
            "trusted_measurements",
        ),
        (
            "TLS certificate does not match the attested enclave",
            AttestationRefusal::CertificateMismatch,
            "TLS",
        ),
    ] {
        let error = AppError::Attestation {
            message: message.into(),
        };
        assert_eq!(error.attestation_refusal(), Some(refusal));
        let english = error_copy::parts_in(&error, "en");
        assert!(english.detail.is_none());
        for tag in TRANSLATED {
            let words = error_copy::parts_in(&error, tag);
            assert_ne!(words.sentence, english.sentence, "{tag}");
            assert!(words.sentence.contains(about), "{tag}: {}", words.sentence);
            assert!(words.detail.is_none(), "{tag}: no English left over");
        }
    }
}

fn stub_stores(cx: &mut TestAppContext, setup: impl FnOnce(&mut StoresStub)) -> Stores {
    cx.update(|cx| {
        let mut fixture = StoresStub::default();
        setup(&mut fixture);
        Stores::stub_with(fixture, cx)
    })
}

fn open_view<V: gpui::Render + 'static>(
    cx: &mut TestAppContext,
    build: impl FnOnce(&mut gpui::Window, &mut gpui::App) -> Entity<V>,
) -> AnyWindowHandle {
    cx.update(|cx| {
        gpui_component::init(cx);
        eidola_gui::theme::install(cx);
        eidola_gui::install_host_services(cx);
    });
    // The size a default window takes on the test display.
    cx.open_window(
        gpui::size(gpui::px(1536.), gpui::px(1080.)),
        |window, cx| {
            let view = build(window, cx);
            Root::new(view, window, cx)
        },
    )
    .into()
}

/// The role and accessible name of one probe, drawn afresh.
fn probed(cx: &mut TestAppContext, window: AnyWindowHandle, name: &str) -> (gpui::Role, String) {
    let id = window.window_id().as_u64();
    probe::clear_window(id);
    cx.update_window(window, |_, window, _| window.refresh())
        .unwrap();
    cx.run_until_parked();
    let entries = probe::window_entries(id);
    let Some((_, entry)) = entries.iter().find(|(n, _)| n == name) else {
        let names: Vec<_> = entries.iter().map(|(n, _)| n).collect();
        panic!("probe {name:?} missing; recorded: {names:?}");
    };
    (entry.role, entry.label.to_string())
}

/// One test for both windows: the probe registry is process-global.
#[gpui::test]
fn a_refusal_on_screen_is_an_alert_that_follows_the_language(cx: &mut TestAppContext) {
    let _guard = crate::panes::probes_on();

    let stores = stub_stores(cx, |s| {
        s.agents = Some(vec![GlobalAgentInfo {
            id: "ada".into(),
            label: "Ada".into(),
            model_ref: None,
            system_prompt: None,
            notify_policy: "explicit".into(),
            notebook_space_id: None,
            reasoning_effort: None,
            seed: None,
        }]);
    });
    stores.agents.update(cx, |s, _| {
        s.set_op_error_for_test("ada", AppError::Database { message: raw() })
    });
    let agents = {
        let stores = stores.clone();
        open_view(cx, |window, cx| {
            cx.new(|cx| AgentsSettingsView::new(stores, window, cx))
        })
    };
    for (tag, expected) in [
        (
            "en",
            "Ada: The local database reported an error. Details: “raw words from elsewhere”",
        ),
        (
            "fr",
            "Ada\u{a0}: La base de données locale a signalé une erreur. Détails\u{a0}: «\u{a0}raw words from \
             elsewhere\u{a0}»",
        ),
    ] {
        cx.update(|cx| i18n::apply(tag, cx));
        assert_eq!(
            probed(cx, agents, "settings/agents/ada/error"),
            (gpui::Role::Alert, expected.to_string())
        );
    }

    cx.update(|cx| i18n::apply("en", cx));
    let mut record = None;
    let window = open_view(cx, |window, cx| {
        let view = cx.new(|cx| RecordView::new(stores, window, cx));
        record = Some(view.clone());
        view
    });
    record.unwrap().update(cx, |v, cx| {
        v.set_error_for_test(RecordError::NoRequest { id: "req-1".into() }, cx)
    });
    for (tag, expected) in [
        ("en", "The Record has no request req-1."),
        ("es", "El Registro no tiene la solicitud req-1."),
    ] {
        cx.update(|cx| i18n::apply(tag, cx));
        assert_eq!(
            probed(cx, window, "record/error"),
            (gpui::Role::Alert, expected.to_string())
        );
    }

    probe::set_probes_enabled(false);
}

#[gpui::test]
fn a_refused_library_change_names_the_change_and_the_reason(cx: &mut TestAppContext) {
    cx.update(|cx| {
        let failed = || AppError::Database { message: raw() };
        for tag in TRANSLATED {
            for refusal in [
                SpaceRefusal::Create(failed()),
                SpaceRefusal::Rename(failed()),
                SpaceRefusal::Archive(failed()),
                SpaceRefusal::AlreadyArchived,
            ] {
                i18n::apply("en", cx);
                let english = error_copy::space_refusal(&refusal, cx);
                i18n::apply(tag, cx);
                let words = error_copy::space_refusal(&refusal, cx);
                assert_ne!(words, english, "{refusal:?} in {tag}");
                if !matches!(refusal, SpaceRefusal::AlreadyArchived) {
                    assert!(words.contains(&*error_copy::text(&failed(), cx)), "{words}");
                }
            }
            let missing = RecordError::NoAttestation {
                hash: "abc123".into(),
            };
            assert!(record_error_copy(&missing, cx).contains("abc123"), "{tag}");
        }
    });
}
