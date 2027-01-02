//! The app around the conversation — menus, window chrome, Settings and its
//! panes, Updates, About, onboarding — in more than one language: what each
//! says, what a screen reader is given of it, and where the keyboard goes.

use crate::backing;
use crate::panes;
use crate::tab;

use std::sync::Arc;

use eidola_app_core::proxy::{LocalExposure, ProxyKeyInfo, ProxySettings};
use eidola_app_core::updates::{
    CheckFailure, InstallFailure, InstallRefusal, InstallStatus, ReleaseAttestant,
    UpdateCheckResult, UpdateCheckSnapshot, VerifiedRelease,
};
use eidola_app_core::{
    AppCore, BackendInfo, BackendKind, BackendTransport, ConfigState, EidolaRole, EidolaTrust,
    LaunchIdentity, LocalModelFailure, LocalModelInfo, LocalModelIntegrity, LocalModelOrigin,
    LocalModelStatus, LocalModelsState, SocksPoolInfo, TorState, TransportSetting,
};
use eidola_gui::about::AboutView;
use eidola_gui::actions::{About, GetStarted, NewSpace, OpenLibrary, OpenRecord, OpenSettings};
use eidola_gui::chrome::ChromeRoot;
use eidola_gui::i18n::{self, msg_in};
use eidola_gui::onboarding::OnboardingView;
use eidola_gui::settings::{SettingsPane, SettingsView};
use eidola_gui::stores::{Stores, StoresStub};
use eidola_gui::updates::UpdatesView;
use gpui::{
    Action, AnyWindowHandle, AppContext as _, Entity, InteractiveElement as _, IntoElement,
    MenuItem, ParentElement as _, Role, Styled as _, TestAppContext, VisualTestContext, div, px,
    size,
};

use panes::*;

/// English, and one language each screen is read in besides.
const READ_IN: [&str; 2] = ["en", "fr"];

/// The sentences to look for on a page, from anything readable as text.
macro_rules! said {
    ($($words:expr),* $(,)?) => {
        vec![$($words.to_string()),*]
    };
}

/// [`assert_reads`] in every language of [`READ_IN`].
#[track_caller]
fn assert_reads_everywhere(
    cx: &mut TestAppContext,
    window: AnyWindowHandle,
    sentences: impl Fn(&'static str) -> Vec<String>,
) {
    for tag in READ_IN {
        let sentences = sentences(tag);
        let sentences: Vec<&str> = sentences.iter().map(String::as_str).collect();
        assert_reads(cx, window, tag, &sentences);
    }
}

fn config() -> ConfigState {
    ConfigState {
        default_template: "00000000-0000-7000-8000-000000000010".into(),
        has_account: true,
        has_account_secret: true,
        account_id: Some("00000000-0000-7000-8000-000000000111".into()),
        account_secret: Some("a-secret".into()),
        domain_separator: "ACT-v1:eidola:inference:production:2027-01-01".into(),
        appearance: eidola_app_core::config::AppearanceSetting::System,
        time_of_day_tint: eidola_app_core::config::TimeOfDayTint::On,
        light_character: eidola_app_core::config::LightCharacter::Neutral,
        font_scale: 1.0,
        language: None,
    }
}

fn trust() -> EidolaTrust {
    EidolaTrust {
        base_url: "https://eidola.example/v1".into(),
        base_url_pin: "https://eidola.example/v1".into(),
        base_url_is_override: false,
        trusted_measurements: Vec::new(),
        trusted_measurements_are_override: false,
        pinned_measurement: LaunchIdentity::SevSnp {
            measurement: "11223344".repeat(12),
            host_data: "aabbccdd".repeat(8),
            guest_policy: "0x30133".into(),
        },
        has_hardware_root_ca: false,
        hardware_root_ca_pem: None,
        has_hardware_intermediate_ca: false,
        hardware_intermediate_ca_pem: None,
    }
}

fn backend(id: &str, kind: BackendKind, name: &str, url: Option<&str>) -> BackendInfo {
    BackendInfo {
        id: id.into(),
        role: (kind == BackendKind::Eidola).then_some(EidolaRole::Gateway),
        kind,
        display_name: name.into(),
        enabled: true,
        base_url: url.map(Into::into),
        has_api_key: false,
        model_overrides: None,
        transport: TransportSetting::DIRECT,
        resolved_transport: BackendTransport::Direct,
        created_at: 0,
    }
}

fn furnished(s: &mut StoresStub) {
    s.config_state = Some(config());
    s.eidola_trust = Some(trust());
    s.backends = vec![
        backend("eidola", BackendKind::Eidola, "Eidola", None),
        backend("local", BackendKind::Local, "Local", None),
        backend(
            "my-box",
            BackendKind::OpenAi,
            "My box",
            Some("http://192.168.1.20:8000"),
        ),
    ];
    s.local_models = Some(LocalModelsState {
        engine_path: Some("/opt/llama-server".into()),
        models: vec![LocalModelInfo {
            id: "tiny-a@local".into(),
            slug: "tiny-a".into(),
            display_name: "Tiny A".into(),
            file_name: "tiny-a.gguf".into(),
            size_bytes: Some(3_000_000_000),
            source_url: None,
            status: LocalModelStatus::Available,
            last_error: None,
            failure: None,
            on_disk: true,
            spec: None,
            origin: LocalModelOrigin::Managed,
            path: None,
            sha256: None,
            integrity: Some(LocalModelIntegrity::Intact),
        }],
        folders: Vec::new(),
    });
    s.transport_default = Some(BackendTransport::Tor);
    s.socks_pool = Some(SocksPoolInfo {
        proxies: Vec::new(),
        preset: None,
        refreshed_at: None,
    });
    s.tor_state = Some(TorState::NotStarted);
    s.proxy_settings = Some(ProxySettings {
        enabled: false,
        bind_address: "127.0.0.1".into(),
        bind_port: 11437,
        local_exposure: LocalExposure::Loaded,
        backends: vec!["eidola".into()],
        exposed_ids: vec!["eidola".into()],
        live_key_count: 1,
    });
    s.proxy_keys = vec![ProxyKeyInfo {
        id: "k-live".into(),
        label: "My editor".into(),
        prefix: "eid-Ab3xQ9".into(),
        created_at: 0,
        last_used_at: None,
        revoked_at: None,
        auto_prompt_cache: false,
        strict_fields: false,
    }];
}

fn settings(
    cx: &mut TestAppContext,
    pane: SettingsPane,
) -> (AnyWindowHandle, Entity<SettingsView>, Stores) {
    let stores = stub_stores(cx, furnished);
    let (window, view) = open_view(cx, |window, cx| {
        cx.new(|cx| SettingsView::new(stores.clone(), window, cx))
    });
    view.update(cx, |v, cx| v.select(pane, cx));
    (window, view, stores)
}

// ---------------------------------------------------------------------------
// Menus
// ---------------------------------------------------------------------------

#[gpui::test]
fn the_menus_are_in_the_readers_language(cx: &mut TestAppContext) {
    cx.update(|cx| {
        i18n::install(cx);
        let names = |cx: &gpui::App| -> Vec<String> {
            eidola_gui::app_menus(cx)
                .iter()
                .map(|menu| menu.name.to_string())
                .collect()
        };
        let dock = |cx: &gpui::App| -> Vec<String> {
            eidola_gui::dock_menu(cx)
                .iter()
                .filter_map(|item| match item {
                    MenuItem::Action { name, .. } => Some(name.to_string()),
                    _ => None,
                })
                .collect()
        };
        assert_eq!(names(cx), ["Eidola", "Space", "Edit", "View", "Window"]);
        assert_eq!(dock(cx), ["New Space", "Library…"]);
        i18n::apply("fr", cx);
        assert_eq!(
            names(cx),
            ["Eidola", "Espace", "Édition", "Présentation", "Fenêtre"]
        );
        assert_eq!(dock(cx), ["Nouvel espace", "Bibliothèque…"]);
        i18n::apply("zh-Hans", cx);
        assert_eq!(names(cx)[4], "窗口");
    });
}

// ---------------------------------------------------------------------------
// Settings
// ---------------------------------------------------------------------------

#[gpui::test]
fn the_settings_nav_is_one_tab_stop_moved_by_the_arrow_keys(cx: &mut TestAppContext) {
    let _guard = probes_on();
    let (window, view, _stores) = settings(cx, SettingsPane::General);

    let tree = assert_reads(cx, window, "fr", &["Général", "Réseau", "Portefeuille"]);
    let general = tree.probed("settings/nav/general");
    assert!(general.is(Role::Tab));
    assert_eq!(general.aria["selected"], true);
    let general = general.clone();
    a11y::click(cx, window, &general);

    press(cx, window, "down");
    assert_eq!(
        view.read_with(cx, |v, _| v.selected()),
        SettingsPane::Backends
    );
    let tree = a11y::tree(cx, window);
    assert_eq!(
        tree.focused().and_then(|n| n.probe.as_deref()),
        Some("settings/nav/backends"),
        "the focus follows the selection"
    );
    press(cx, window, "end");
    assert_eq!(
        view.read_with(cx, |v, _| v.selected()),
        SettingsPane::Wallet
    );
    press(cx, window, "home");
    assert_eq!(
        view.read_with(cx, |v, _| v.selected()),
        SettingsPane::General
    );
}

#[gpui::test]
fn every_language_is_offered_under_its_own_name(cx: &mut TestAppContext) {
    let _guard = probes_on();
    let (window, _view, _stores) = settings(cx, SettingsPane::General);
    let tree = assert_reads(cx, window, "fr", &[&msg_in::general_language_note("fr")]);
    let system = tree.probed("settings/general/language/system");
    assert_eq!(system.aria["toggled"], "True", "nothing chosen follows it");
    for (tag, own_name) in [
        ("en", "English"),
        ("es", "Español"),
        ("fr", "Français"),
        ("zh-Hans", "简体中文"),
        ("zh-Hant", "繁體中文"),
    ] {
        let node = tree.probed(&format!("settings/general/language/{tag}"));
        assert_eq!(
            node.label.as_deref(),
            Some(&*msg_in::general_language_choice("fr", own_name))
        );
        assert_eq!(node.aria["toggled"], "False");
    }
}

#[gpui::test]
fn the_general_pane_can_be_read(cx: &mut TestAppContext) {
    let _guard = probes_on();
    let (window, _view, _stores) = settings(cx, SettingsPane::General);
    assert_reads_everywhere(cx, window, |tag| {
        said![
            msg_in::general_appearance(tag),
            msg_in::general_day_night_note(tag),
            msg_in::general_time_of_day_note(tag),
            msg_in::general_text_size_note(tag),
            msg_in::general_language_note(tag),
            msg_in::general_startup(tag),
        ]
    });
}

#[gpui::test]
fn the_network_pane_can_be_read(cx: &mut TestAppContext) {
    let _guard = probes_on();
    let (window, _view, _stores) = settings(cx, SettingsPane::Network);
    assert_reads_everywhere(cx, window, |tag| {
        said![
            msg_in::network_lead(tag),
            msg_in::network_note_tor(tag),
            msg_in::network_follows(tag),
            msg_in::network_follows_note(tag),
            msg_in::network_tor(tag),
        ]
    });
}

#[gpui::test]
fn the_proxy_pane_can_be_read(cx: &mut TestAppContext) {
    let _guard = probes_on();
    let (window, _view, _stores) = settings(cx, SettingsPane::Proxy);
    assert_reads_everywhere(cx, window, |tag| {
        said![
            msg_in::proxy_lead(tag),
            msg_in::proxy_stopped(tag),
            msg_in::proxy_backends_note(tag),
            msg_in::proxy_exposure_note(tag),
            msg_in::proxy_keys(tag),
            msg_in::proxy_keys_note(tag),
        ]
    });
}

#[gpui::test]
fn the_backends_pane_and_each_backend_can_be_read(cx: &mut TestAppContext) {
    let _guard = probes_on();
    let (window, view, _stores) = settings(cx, SettingsPane::Backends);
    assert_reads_everywhere(cx, window, |tag| {
        said![msg_in::backends_lead(tag), "Eidola", "My box"]
    });
    let pane = view.read_with(cx, |v, _| v.backends_pane());

    pane.update(cx, |v, cx| v.open_backend("eidola", cx));
    assert_reads_everywhere(cx, window, |tag| {
        said![msg_in::backends_eidola_subtitle(tag)]
    });

    pane.update(cx, |v, cx| v.open_backend("local", cx));
    assert_reads_everywhere(cx, window, |tag| {
        said![
            msg_in::backends_local_engine(tag, "/opt/llama-server"),
            "Tiny A",
            i18n::fmt::rules::bytes(tag, 3_000_000_000, i18n::fmt::ByteUnits::Decimal),
        ]
    });

    pane.update(cx, |v, cx| v.open_backend("my-box", cx));
    assert_reads_everywhere(cx, window, |_| said!["My box"]);
}

// ---------------------------------------------------------------------------
// About and Updates
// ---------------------------------------------------------------------------

#[gpui::test]
fn about_can_be_read(cx: &mut TestAppContext) {
    let _guard = probes_on();
    let (window, _view) = open_view(cx, |window, cx| cx.new(|cx| AboutView::new(window, cx)));
    assert_reads_everywhere(cx, window, |tag| {
        said![
            msg_in::about_purpose_lead(tag),
            msg_in::about_purpose_attestation(tag),
            msg_in::about_source_note(tag),
        ]
    });
}

fn available_release() -> VerifiedRelease {
    VerifiedRelease {
        skipped_versions: Vec::new(),
        checkpoint: false,
        version: "0.2.0".into(),
        tag: "v0.2.0".into(),
        git_commit: "0".repeat(40),
        release_url: Some("https://example.invalid/v0.2.0".into()),
        published_at: None,
        ci_identity: "ci".into(),
        rekor_log_index: 1,
        attestants: vec![ReleaseAttestant {
            name: "Ada".into(),
            jurisdiction: "California".into(),
            rekor_log_index: 2,
        }],
        manifest_sha256: "ab".repeat(32),
        review: None,
        claims_accepted: false,
    }
}

fn updates(cx: &mut TestAppContext, result: UpdateCheckResult) -> (AnyWindowHandle, Stores) {
    let stores = stub_stores(cx, |s| {
        s.update_check = Some(UpdateCheckSnapshot {
            checked_at_ms: eidola_app_core::now_ms(),
            result,
        });
    });
    let (window, _view) = open_view(cx, |window, cx| {
        cx.new(|cx| UpdatesView::new(stores.clone(), window, cx))
    });
    (window, stores)
}

#[gpui::test]
fn an_update_and_what_stopped_it_can_be_read(cx: &mut TestAppContext) {
    let _guard = probes_on();
    let (window, stores) = updates(
        cx,
        UpdateCheckResult::UpdateAvailable {
            release: available_release(),
        },
    );
    assert_reads_everywhere(cx, window, |tag| {
        said![
            msg_in::updates_available(tag, "0.2.0"),
            msg_in::updates_install(tag),
        ]
    });

    let stands = |cx: &mut TestAppContext, status: InstallStatus| {
        stores
            .update
            .update(cx, |s, cx| s.set_install_status_for_test(status, cx));
        let entries = painted(cx, window, "fr");
        entry(&entries, "updates/install-note").clone()
    };
    let failed = stands(
        cx,
        InstallStatus::Failed {
            version: Some("0.2.0".into()),
            cause: InstallFailure::Storage,
            message: "No space left on device".into(),
        },
    );
    assert_eq!(failed.role, Role::Alert, "a failure interrupts");
    let words = format!("{} {}", failed.label, failed.value.unwrap_or_default());
    assert!(
        words.contains(&*msg_in::updates_failed_storage("fr")),
        "{words}"
    );
    assert!(
        words.contains("No space left on device"),
        "the system's own words stay: {words}"
    );
    // A condition this app found is worded, and only the system is quoted.
    for (cause, sentence, quoted) in [
        (
            InstallFailure::Missing {
                path: "/Applications/Eidola.app".into(),
            },
            msg_in::updates_failed_missing("fr", "/Applications/Eidola.app"),
            None,
        ),
        (
            InstallFailure::NoProxies,
            msg_in::updates_failed_no_proxies("fr"),
            None,
        ),
        (
            InstallFailure::TorSetup {
                reason: "permission denied".into(),
            },
            msg_in::updates_failed_tor_setup("fr"),
            Some("permission denied"),
        ),
    ] {
        let failed = stands(
            cx,
            InstallStatus::Failed {
                version: Some("0.2.0".into()),
                cause,
                message: "the English of it".into(),
            },
        );
        let words = format!("{} {}", failed.label, failed.value.unwrap_or_default());
        assert!(words.contains(&*sentence), "{words}");
        assert!(!words.contains("the English of it"), "{words}");
        assert!(quoted.is_none_or(|said| words.contains(said)), "{words}");
    }
    let refused = stands(
        cx,
        InstallStatus::NotInstallable {
            refusal: InstallRefusal::Nix,
            reason: "installed with Nix".into(),
        },
    );
    let words = format!("{} {}", refused.label, refused.value.unwrap_or_default());
    assert!(
        words.contains(&*msg_in::updates_refused_nix("fr")),
        "{words}"
    );
}

#[gpui::test]
fn a_release_that_does_not_verify_warns_in_every_language(cx: &mut TestAppContext) {
    let _guard = probes_on();
    let (window, _stores) = updates(
        cx,
        UpdateCheckResult::Unverifiable {
            review: None,
            version: "0.2.0".into(),
            tag: "v0.2.0".into(),
            reason: "no Rekor entry".into(),
        },
    );
    for tag in ["en", "es", "fr", "zh-Hans", "zh-Hant"] {
        let entries = painted(cx, window, tag);
        let warning = entry(&entries, "updates/security-warning");
        assert_eq!(warning.role, Role::Alert);
        let words = format!(
            "{} {}",
            warning.label,
            warning.value.clone().unwrap_or_default()
        );
        assert!(
            words.contains(&*msg_in::updates_unverifiable(tag, "0.2.0")),
            "{tag}: {words}"
        );
        assert!(!has(&entries, "updates/install"));
    }
    assert_reads_everywhere(cx, window, |tag| {
        said![msg_in::updates_unverifiable_consequence(tag)]
    });
}

// ---------------------------------------------------------------------------
// Onboarding
// ---------------------------------------------------------------------------

#[gpui::test]
fn each_onboarding_step_takes_the_focus_and_says_which_it_is(cx: &mut TestAppContext) {
    let _guard = probes_on();
    let stores = stub_stores(cx, |_| {});
    let (window, _view) = open_view(cx, |window, cx| {
        cx.new(|cx| OnboardingView::new(stores.clone(), window, cx))
    });
    // Without motion a step is in place at once.
    cx.update(|cx| cx.set_reduce_motion(true));
    assert_reads_everywhere(cx, window, |tag| said![msg_in::onboarding_cta_pause(tag)]);

    let tree = a11y::tree(cx, window);
    let first = tree.focused().expect("the first step has the focus");
    assert_eq!(first.probe.as_deref(), Some("onboarding/slide/0"));
    let label = first.label.clone().unwrap();
    assert!(label.starts_with("Étape 1\u{a0}: "), "{label}");

    let go = tree
        .named(Role::Button, &msg_in::onboarding_cta_pause("fr"))
        .clone();
    a11y::click(cx, window, &go);
    cx.run_until_parked();
    let tree = a11y::tree(cx, window);
    let second = tree.focused().expect("the next step has the focus");
    assert_eq!(second.probe.as_deref(), Some("onboarding/slide/1"));
    assert!(
        second
            .label
            .as_deref()
            .unwrap()
            .starts_with("Étape 2\u{a0}: ")
    );

    // The next stop is this step's own, not the first step's again.
    press(cx, window, "tab");
    let tree = a11y::tree(cx, window);
    let stop = tree.focused().expect("a control").id;
    assert!(
        tree.probed("onboarding/slide/1")
            .walk()
            .iter()
            .any(|n| n.id == stop),
        "Tab left the step:\n{tree}"
    );
}

/// A step's words are read once, by the document in it, as they are shown.
#[gpui::test]
fn each_onboarding_steps_words_are_read_once(cx: &mut TestAppContext) {
    use eidola_gui::onboarding::Slide;

    let started = [
        Slide::Pause,
        Slide::Tool,
        Slide::Control,
        Slide::Responsibility,
        Slide::GetStarted,
    ];
    let branches: [&[Slide]; 2] = [
        &[Slide::CreateAccount, Slide::NewAccount, Slide::Purchase],
        &[Slide::ExistingAccount],
    ];
    let _guard = probes_on();
    let stores = stub_stores(cx, |_| {});
    let (window, view) = open_view(cx, |window, cx| {
        cx.new(|cx| OnboardingView::new(stores.clone(), window, cx))
    });
    for branch in branches {
        let steps = [&started[..], branch].concat();
        for pair in steps.windows(2) {
            view.update(cx, |v, cx| v.reveal(pair[0], pair[1], cx));
        }
        for tag in ["en", "zh-Hant"] {
            painted(cx, window, tag);
            let tree = a11y::tree(cx, window);
            for (index, slide) in steps.iter().enumerate() {
                let step = tree.probed(&format!("onboarding/slide/{index}"));
                let documents: Vec<_> = step
                    .walk()
                    .into_iter()
                    .filter(|n| n.is(Role::Document))
                    .collect();
                let [document] = documents[..] else {
                    panic!("{slide:?} in {tag} is not one document:\n{tree}");
                };
                // The step is named by the heading the document opens with.
                let heading = document.children[0].label.as_deref().unwrap();
                assert!(step.label.as_deref().unwrap().ends_with(heading));
                let said = |node: &a11y::Node| -> Vec<String> {
                    node.walk()
                        .into_iter()
                        .flat_map(|n| [n.label.clone(), n.value.clone()])
                        .flatten()
                        .collect()
                };
                let words = said(document);
                assert!(words.len() > 1, "{slide:?} in {tag}:\n{tree}");
                let everything = said(&tree.root);
                for text in &words {
                    assert!(
                        !text.contains(['#', '*']) && !text.contains("]("),
                        "a markdown mark is read: {text:?}"
                    );
                    let times = everything.iter().filter(|other| *other == text).count();
                    assert_eq!(times, 1, "{slide:?} in {tag}: {text:?} in\n{tree}");
                }
            }
        }
    }
}

/// The controls that wait for something say so, and are out of the tab order.
#[gpui::test]
fn a_control_that_does_nothing_now_says_it_is_unavailable(cx: &mut TestAppContext) {
    let _guard = probes_on();
    let stores = stub_stores(cx, |s| {
        furnished(s);
        s.config_state = Some(ConfigState {
            font_scale: eidola_app_core::config::FONT_SCALE_MIN,
            ..config()
        });
        s.update_checking = true;
    });
    let (window, _view) = open_view(cx, |window, cx| {
        cx.new(|cx| SettingsView::new(stores.clone(), window, cx))
    });
    let tree = a11y::tree(cx, window);
    assert!(tree.probed("settings/general/text-size/smaller").disabled);
    assert!(!tree.probed("settings/general/text-size/larger").disabled);
    // A test binary is not an app macOS can open at login.
    assert!(
        tree.named(Role::Switch, &msg_in::general_login_item_name("en"))
            .disabled
    );

    let (window, _view) = open_view(cx, |window, cx| {
        cx.new(|cx| UpdatesView::new(stores.clone(), window, cx))
    });
    assert!(a11y::tree(cx, window).probed("updates/check").disabled);

    let (window, _view) = open_view(cx, |window, cx| {
        cx.new(|cx| OnboardingView::new(stores.clone(), window, cx))
    });
    cx.update(|cx| cx.set_reduce_motion(true));
    for cta in ["pause", "tool", "control", "responsibility", "new-account"] {
        click(cx, window, &format!("onboarding/cta/{cta}"));
    }
    let tree = a11y::tree(cx, window);
    assert!(
        tree.probed("onboarding/agree").disabled,
        "there is no document yet to agree to"
    );
    assert!(tree.probed("onboarding/cta/create").disabled);
}

// ---------------------------------------------------------------------------
// Window chrome
// ---------------------------------------------------------------------------

#[gpui::test]
fn the_primary_menu_holds_the_keyboard_and_gives_it_back(cx: &mut TestAppContext) {
    let _guard = probes_on();
    let mut about = None;
    let (window, _chrome) = open_view(cx, |window, cx| {
        let view = cx.new(|cx| AboutView::new(window, cx));
        about = Some(view.clone());
        let chrome = ChromeRoot::always(view.into(), cx);
        chrome.downcast::<ChromeRoot>().expect("the chrome")
    });
    let before = about.unwrap().read_with(cx, |v, _| v.focus_handle());
    assert!(is_focused(cx, window, &before));

    click(cx, window, "chrome/menu");
    let tree = assert_reads(cx, window, "fr", &["Menu d’Eidola"]);
    let first = tree.focused().expect("an item has the focus").clone();
    assert!(first.is(Role::MenuItem), "{first:?}");
    assert_eq!(first.label.as_deref(), Some("Nouvel espace"));
    assert_eq!(first.aria["position_in_set"], 0);
    assert_eq!(tree.probed("chrome/menu").aria["expanded"], true);

    press(cx, window, "down");
    let tree = a11y::tree(cx, window);
    let second = tree.focused().expect("an item has the focus");
    assert!(second.is(Role::MenuItem));
    assert_ne!(second.label, first.label);

    press(cx, window, "escape");
    let entries = painted(cx, window, "fr");
    assert!(!has(&entries, "chrome/menu/panel"));
    assert!(
        is_focused(cx, window, &before),
        "the focus went back to where it was"
    );
}

/// A picked item does what it says to the window the keyboard came from.
#[gpui::test]
fn a_menu_item_is_picked_with_the_keyboard(cx: &mut TestAppContext) {
    struct Page {
        focus: gpui::FocusHandle,
        new_spaces: usize,
    }
    impl gpui::Render for Page {
        fn render(
            &mut self,
            _: &mut gpui::Window,
            cx: &mut gpui::Context<Self>,
        ) -> impl IntoElement {
            div()
                .size_full()
                .track_focus(&self.focus)
                .on_action(cx.listener(|this, _: &NewSpace, _, _| this.new_spaces += 1))
                .child("page") // not localized: a test page
        }
    }

    let _guard = probes_on();
    let mut page = None;
    let (window, _chrome) = open_view(cx, |window, cx| {
        let focus = cx.focus_handle();
        focus.focus(window, cx);
        let view = cx.new(|_| Page {
            focus,
            new_spaces: 0,
        });
        page = Some(view.clone());
        let chrome = ChromeRoot::always(view.into(), cx);
        chrome.downcast::<ChromeRoot>().expect("the chrome")
    });
    let page = page.unwrap();
    let before = page.read_with(cx, |page, _| page.focus.clone());

    click(cx, window, "chrome/menu");
    let tree = a11y::tree(cx, window);
    let item = tree.focused().expect("an item has the focus");
    assert_eq!(item.probe.as_deref(), Some("chrome/menu/new-space"));
    press(cx, window, "enter");

    assert_eq!(page.read_with(cx, |page, _| page.new_spaces), 1);
    let entries = painted(cx, window, "en");
    assert!(!has(&entries, "chrome/menu/panel"), "the menu closed");
    assert!(is_focused(cx, window, &before));
}

// ---------------------------------------------------------------------------
// The chosen language
// ---------------------------------------------------------------------------

/// Picking a language writes it to the profile and renames every open window.
#[gpui::test]
fn a_picked_language_is_kept_and_renames_the_open_windows(cx: &mut TestAppContext) {
    let _guard = probes_on();
    cx.executor().allow_parking();
    let _ = rustls::crypto::CryptoProvider::install_default(eidola_tls::provider());
    let dir = tempfile::tempdir().unwrap();
    let (config, data) = (dir.path().to_path_buf(), dir.path().join("data"));
    let core = Arc::new(AppCore::new(config.clone(), data).expect("core"));
    let stores = cx.update(|cx| {
        cx.set_quit_mode(gpui::QuitMode::Explicit);
        gpui_component::init(cx);
        eidola_gui::theme::install(cx);
        gpui_markdown_editor::init(cx);
        Stores::for_test(core.clone(), cx)
    });
    let backing = backing::Backing::with_app(core.clone(), dir, cx);
    cx.update(|cx| {
        i18n::install(cx);
        core.set_language(Some("en".into())).unwrap();
        stores.config.update(cx, |config, cx| config.refresh(cx));
        i18n::wire_config(&stores.config, cx);
        eidola_gui::install_windows_for_test(&stores, Vec::new(), cx);
    });
    backing.settle();

    let open = |action: &dyn Action| {
        cx.update(|cx| cx.dispatch_action(action));
        cx.run_until_parked();
        cx.update(|cx| *cx.windows().last().expect("a window"))
    };
    let windows = [
        (open(&About), msg_in::about_window_title as fn(&str) -> _),
        (open(&GetStarted), msg_in::onboarding_window_title),
        (open(&OpenLibrary), msg_in::window_title_library),
        (open(&OpenRecord), msg_in::window_title_record),
        (open(&OpenSettings), msg_in::window_title_settings),
    ];
    let titled = |tag: &str, cx: &mut TestAppContext| {
        for (window, title) in &windows {
            let shown = VisualTestContext::from_window(*window, cx).window_title();
            assert_eq!(shown.as_deref(), Some(&*title(tag)));
        }
    };
    titled("en", cx);

    let settings = windows[4].0;
    click(cx, settings, "settings/general/language/fr");
    backing.settle();
    assert_eq!(core.config_state().language.as_deref(), Some("fr"));
    assert_eq!(cx.update(|cx| i18n::active_locale(cx)), "fr");
    titled("fr", cx);

    // The next launch reads the same choice.
    let next = AppCore::new(config.clone(), config.join("other-data")).expect("core");
    assert_eq!(next.config_state().language.as_deref(), Some("fr"));
}

// ---------------------------------------------------------------------------
// Following the keyboard
// ---------------------------------------------------------------------------

/// [`tab::tab_through`] a window too short for its page, whose first `top` is
/// painted over.
#[track_caller]
fn tab_through(
    cx: &mut TestAppContext,
    window: AnyWindowHandle,
    prefix: &str,
    top: gpui::Pixels,
) -> usize {
    const HEIGHT: gpui::Pixels = px(300.);
    cx.simulate_window_resize(window, size(px(760.), HEIGHT));
    tab::tab_through(cx, window, prefix, &[], |_, bounds| {
        bounds.top() >= top && bounds.bottom() <= HEIGHT
    })
    .len()
}

#[gpui::test]
fn settings_scrolls_to_where_the_keyboard_goes(cx: &mut TestAppContext) {
    let _guard = probes_on();
    for (pane, prefix, controls) in [
        (SettingsPane::General, "settings/general/", 6),
        (SettingsPane::Network, "settings/network/", 3),
        (SettingsPane::Proxy, "settings/proxy/", 4),
        (SettingsPane::Backends, "settings/backends/", 4),
        (SettingsPane::Templates, "settings/templates/", 1),
        (SettingsPane::Agents, "settings/agents/", 0),
        (SettingsPane::Account, "settings/account/", 4),
    ] {
        let (window, _view, _stores) = settings(cx, pane);
        let seen = tab_through(cx, window, prefix, eidola_gui::titlebar::DRAG_BAND_HEIGHT);
        assert!(seen >= controls, "{prefix}: only {seen} controls had focus");
    }
    let (window, view, _stores) = settings(cx, SettingsPane::Backends);
    let pane = view.read_with(cx, |v, _| v.backends_pane());
    pane.update(cx, |v, cx| v.open_backend("eidola", cx));
    let bar = eidola_gui::titlebar::DRAG_BAND_HEIGHT;
    let seen = tab_through(cx, window, "settings/backends/", bar);
    assert!(
        seen >= 6,
        "a backend's page: only {seen} controls had focus"
    );
}

#[gpui::test]
fn updates_scrolls_to_where_the_keyboard_goes(cx: &mut TestAppContext) {
    let _guard = probes_on();
    let (window, _stores) = updates(
        cx,
        UpdateCheckResult::UpdateAvailable {
            release: available_release(),
        },
    );
    let seen = tab_through(cx, window, "updates/", px(0.));
    assert!(seen >= 2, "only {seen} controls had focus");
}

#[gpui::test]
fn onboarding_scrolls_to_where_the_keyboard_goes(cx: &mut TestAppContext) {
    let _guard = probes_on();
    let stores = stub_stores(cx, |_| {});
    let (window, _view) = open_view(cx, |window, cx| {
        cx.new(|cx| OnboardingView::new(stores.clone(), window, cx))
    });
    cx.update(|cx| cx.set_reduce_motion(true));
    for cta in ["pause", "tool", "control", "responsibility"] {
        click(cx, window, &format!("onboarding/cta/{cta}"));
    }
    let seen = tab_through(cx, window, "onboarding/cta/", px(0.));
    assert!(seen >= 3, "only {seen} controls had focus");
}

// ---------------------------------------------------------------------------
// On-device models
// ---------------------------------------------------------------------------

/// What failed is said in the reader's language, with the system's or the
/// engine's own words quoted.
#[gpui::test]
fn a_failed_download_or_load_is_worded_and_quotes_the_rest(cx: &mut TestAppContext) {
    use eidola_gui_common::i18n::fmt::{ByteUnits, rules};
    let _guard = probes_on();
    let row = |slug: &str, failure: Option<LocalModelFailure>, last_error: &str| LocalModelInfo {
        id: format!("{slug}@local"),
        slug: slug.into(),
        display_name: slug.into(),
        file_name: format!("{slug}.gguf"),
        size_bytes: None,
        source_url: None,
        status: LocalModelStatus::Available,
        last_error: Some(last_error.into()),
        failure,
        on_disk: false,
        spec: None,
        origin: LocalModelOrigin::Managed,
        path: None,
        sha256: None,
        integrity: None,
    };
    let typed = |slug: &str, failure: LocalModelFailure| {
        let english = failure.to_string();
        row(slug, Some(failure), &english)
    };
    let stores = stub_stores(cx, |s| {
        furnished(s);
        s.local_models.as_mut().unwrap().models = vec![
            typed(
                "reset",
                LocalModelFailure::DownloadInterrupted {
                    detail: "connection reset by peer".into(),
                },
            ),
            typed("gone", LocalModelFailure::DownloadRefused { status: 404 }),
            typed(
                "part",
                LocalModelFailure::DownloadPartRefused {
                    file_name: "big-00002-of-00003.gguf".into(),
                    status: 404,
                },
            ),
            typed(
                "wrong",
                LocalModelFailure::DownloadPartWrong {
                    file_name: "big-00003-of-00003.gguf".into(),
                },
            ),
            typed(
                "large",
                LocalModelFailure::DownloadTooLarge {
                    needed: 31_000_000_000,
                    available: 2_000_000_000,
                },
            ),
            typed(
                "crashed",
                LocalModelFailure::EngineExited {
                    status: Some(1),
                    output: "loading\nout of memory\n".into(),
                },
            ),
            row("untyped", None, "HTTP 500"),
            row("newer", Some(LocalModelFailure::Other), "HTTP 500"),
        ];
    });
    let (window, view) = open_view(cx, |window, cx| {
        cx.new(|cx| SettingsView::new(stores.clone(), window, cx))
    });
    view.update(cx, |v, cx| v.select(SettingsPane::Backends, cx));
    let pane = view.read_with(cx, |v, _| v.backends_pane());
    pane.update(cx, |v, cx| v.open_backend("local", cx));
    for tag in ["en", "fr", "zh-Hant"] {
        let entries = painted(cx, window, tag);
        let quoted = |sentence: gpui::SharedString, detail: &str| {
            msg_in::error_with_detail(tag, sentence.to_string(), detail).to_string()
        };
        for (row, (slug, said)) in [
            (
                "reset",
                quoted(
                    msg_in::backends_local_failure_interrupted(tag),
                    "connection reset by peer",
                ),
            ),
            (
                "gone",
                msg_in::backends_local_failure_status(tag, "404").to_string(),
            ),
            (
                "part",
                msg_in::backends_local_failure_part_refused(tag, "404", "big-00002-of-00003.gguf")
                    .to_string(),
            ),
            (
                "wrong",
                msg_in::backends_local_failure_part_wrong(tag, "big-00003-of-00003.gguf")
                    .to_string(),
            ),
            (
                "large",
                msg_in::backends_local_failure_disk_space(
                    tag,
                    rules::bytes(tag, 31_000_000_000, ByteUnits::Decimal),
                    rules::bytes(tag, 2_000_000_000, ByteUnits::Decimal),
                )
                .to_string(),
            ),
            (
                "crashed",
                quoted(msg_in::backends_local_failure_exited(tag), "out of memory"),
            ),
            (
                "untyped",
                quoted(msg_in::error_local_model(tag), "HTTP 500"),
            ),
            ("newer", quoted(msg_in::error_local_model(tag), "HTTP 500")),
        ]
        .into_iter()
        .enumerate()
        {
            let name = format!("settings/backends/local/installed/{row}/error");
            let alert = entry(&entries, &name);
            assert_eq!(alert.role, Role::Alert);
            assert_eq!(alert.label.as_ref(), said, "{tag}: {slug}");
        }
    }
}

/// Two scrolling surfaces side by side, each ten buttons in a 200-point window.
struct Beside {
    scrolls: [gpui::ScrollHandle; 2],
}

impl gpui::Render for Beside {
    fn render(
        &mut self,
        _: &mut gpui::Window,
        _: &mut gpui::Context<Self>,
    ) -> impl gpui::IntoElement {
        use eidola_gui_common::probe::Probe as _;
        use gpui::{
            InteractiveElement as _, ParentElement as _, StatefulInteractiveElement as _,
            Styled as _, div,
        };
        let column = |side: usize| {
            let rows = (0..10usize).map(move |ix| {
                div()
                    .id(("row", ix))
                    .probe(format!("beside/{side}/{ix}"), Role::Button, "Row")
                    .flex_none()
                    .h(px(40.))
            });
            eidola_gui_common::reveal::follow_focus(div(), &self.scrolls[side], px(0.), |_, _| {})
                .id(("side", side))
                .track_scroll(&self.scrolls[side])
                .overflow_y_scroll()
                .h(px(200.))
                .w(px(100.))
                .flex()
                .flex_col()
                .children(rows)
        };
        div().flex().child(column(0)).child(column(1))
    }
}

/// A move of the focus scrolls once, just far enough, however many surfaces of
/// the window follow it.
#[gpui::test]
fn two_scrolling_surfaces_answer_one_move_of_the_focus_once(cx: &mut TestAppContext) {
    let _guard = probes_on();
    let scrolls = [gpui::ScrollHandle::new(), gpui::ScrollHandle::new()];
    let (window, _view) = open_view(cx, |_, cx| {
        cx.new(|_| Beside {
            scrolls: scrolls.clone(),
        })
    });
    // Row 4 ends at the fold, so it moves by the margin alone; each later one
    // by its own height.
    for (presses, offset) in [(4, 0.), (1, -24.), (1, -64.), (1, -104.)] {
        for _ in 0..presses {
            cx.simulate_keystrokes(window, "tab");
        }
        cx.run_until_parked();
        assert_eq!(scrolls[0].offset().y, px(offset));
        assert_eq!(scrolls[1].offset().y, px(0.));
    }
}

/// A step chosen with the keyboard is glided to: the focus going ahead to it
/// does not cut the glide short.
#[gpui::test]
fn a_step_chosen_with_the_keyboard_is_glided_to(cx: &mut TestAppContext) {
    let _guard = probes_on();
    let stores = stub_stores(cx, |_| {});
    let (window, view) = open_view(cx, |window, cx| {
        cx.new(|cx| OnboardingView::new(stores.clone(), window, cx))
    });
    cx.update(|cx| assert!(!cx.reduce_motion()));
    let on = |cx: &mut TestAppContext| {
        a11y::tree(cx, window)
            .focused()
            .and_then(|n| n.probe.clone())
    };
    while on(cx).as_deref() != Some("onboarding/cta/pause") {
        press(cx, window, "tab");
    }
    press(cx, window, "enter");
    assert_eq!(on(cx).as_deref(), Some("onboarding/slide/1"));
    painted(cx, window, "en");
    let top = cx
        .update_window(window, |_, window, cx| {
            view.read(cx).slide_tops_for_test(window)[1]
        })
        .unwrap();
    assert_eq!(
        view.read_with(cx, |v, _| v.pinned_y_for_test()),
        Some(-top),
        "the glide still owns the page and is bound for the step"
    );
}

/// A check made days ago says how many, in every language.
#[gpui::test]
fn an_old_check_never_reads_as_just_now(cx: &mut TestAppContext) {
    let _guard = probes_on();
    const DAY: i64 = 24 * 60 * 60 * 1000;
    for days in [1, 3, 45, 400] {
        for failed in [false, true] {
            let result = if failed {
                UpdateCheckResult::CheckFailed {
                    message: "offline".into(),
                    cause: CheckFailure::default(),
                }
            } else {
                UpdateCheckResult::UpToDate {
                    latest_version: None,
                }
            };
            let stores = stub_stores(cx, |s| {
                s.update_check = Some(UpdateCheckSnapshot {
                    checked_at_ms: eidola_app_core::now_ms() - days * DAY,
                    result,
                });
            });
            let (window, _view) = open_view(cx, |window, cx| {
                cx.new(|cx| UpdatesView::new(stores.clone(), window, cx))
            });
            for tag in ["en", "es", "fr", "zh-Hans", "zh-Hant"] {
                let line = |unit, count| {
                    if failed {
                        msg_in::updates_last_attempt(tag, unit, count)
                    } else {
                        msg_in::updates_last_checked(tag, unit, count)
                    }
                };
                assert_ne!(line("days", days), line("now", 0));
                assert_reads(cx, window, tag, &[line("days", days).as_ref()]);
            }
        }
    }
}

/// The wordmark is the page's heading, on whatever platform it is read.
#[gpui::test]
fn abouts_wordmark_is_a_heading(cx: &mut TestAppContext) {
    let _guard = probes_on();
    let (window, _view) = open_view(cx, |window, cx| cx.new(|cx| AboutView::new(window, cx)));
    assert_heading(&a11y::tree(cx, window), "about/title", "Eidola");
}

/// Why a check failed is worded in the reader's language, and only the system
/// is quoted; a cause this build does not know falls back to the English.
#[gpui::test]
fn a_failed_check_says_why_in_every_language(cx: &mut TestAppContext) {
    let _guard = probes_on();
    const ENGLISH: &str = "release.json: the English of it";
    for cause in [
        CheckFailure::Unreachable {
            reason: "connection refused".into(),
        },
        CheckFailure::Silent { seconds: 60 },
        CheckFailure::Status { status: 503 },
        CheckFailure::Unreadable,
        CheckFailure::NoProxies,
        CheckFailure::Other,
    ] {
        let (window, _stores) = updates(
            cx,
            UpdateCheckResult::CheckFailed {
                message: ENGLISH.into(),
                cause: cause.clone(),
            },
        );
        for tag in ["en", "es", "fr", "zh-Hans", "zh-Hant"] {
            let quoting = |sentence: gpui::SharedString, said: &str| {
                msg_in::error_with_detail(tag, sentence.to_string(), said)
            };
            let why = match &cause {
                CheckFailure::Unreachable { reason } => {
                    quoting(msg_in::error_update_check_unreachable(tag), reason)
                }
                CheckFailure::Silent { .. } => msg_in::error_update_check_silent(tag, 60),
                CheckFailure::Status { .. } => msg_in::error_update_check_status(tag, "503"),
                CheckFailure::Unreadable => msg_in::error_update_check_unreadable(tag),
                CheckFailure::NoProxies => msg_in::error_update_check_no_proxies(tag),
                _ => msg_in::updates_reported(tag, ENGLISH),
            };
            assert_reads(cx, window, tag, &[why.as_ref()]);
        }
    }
}
