//! What the phone's screens tell assistive technology, in the reader's
//! language: the app boots over a real core, is driven by taps, and is read
//! back through the accessibility tree a screen reader gets (gpui itself
//! panics here on a tree no platform could take) and through its focus.

use crate::a11y;
use crate::tab;

use std::rc::Rc;
use std::sync::{Mutex, MutexGuard};

use eidola_app_core::{AppCore, PriceAmount, PriceCadence, PriceInfo, ReferenceSpec};
use eidola_gui_common::loadable::Loadable;
use eidola_gui_common::probe::{ProbeEntry, clear_window, set_probes_enabled, window_entries};
use eidola_mobile::protocol::Hello;
use eidola_mobile::ui::about::LICENCES_PATH;
use eidola_mobile::ui::app::{AppView, Booted};
use eidola_mobile::ui::host::{Page, ShellHost};
use eidola_mobile::ui::i18n::{msg, shared};
use eidola_mobile::ui::theme;
use eidola_mobile::ui::widgets::screen_focus;
use gpui::{
    App, AppContext as _, Entity, Modifiers, Role, SharedString, TestAppContext, VisualTestContext,
    px, size,
};

struct NoShell;

impl eidola_mobile::client::Transport for NoShell {
    fn call(
        &self,
        _: u64,
        _: String,
    ) -> futures_util::future::BoxFuture<'static, Result<String, String>> {
        Box::pin(async { Err("no shell in this test".into()) })
    }
}

/// One of the app's messages, in the language it speaks.
type Sentence = fn(&App) -> SharedString;

/// The profile the app opens.
#[derive(Clone, Copy, PartialEq)]
enum Profile {
    /// New: the first run opens.
    New,
    /// The reader went on without an account: the Library opens.
    NoAccount,
    /// An account whose server does not answer.
    Account,
    /// No account, and two conversations: "Tides", whose second post
    /// quotes its first, and one titled by its first words.
    Conversations,
    /// No account, more conversations than a screen holds, and a bundle that
    /// has its licences file.
    ManyConversations,
}

/// The bundle's `licences.json`, with more components than a screen holds.
fn licences() -> String {
    let components: Vec<_> = (0..20)
        .map(|n| {
            serde_json::json!({
                "name": format!("component-{n}"),
                "version": "1.0.0",
                "licence": "MIT",
                "kind": "crate",
                "texts": [0],
            })
        })
        .collect();
    serde_json::json!({ "texts": ["The licence."], "components": components }).to_string()
}

/// Held by each test: the probes of every thread share one registry, keyed by
/// window ids that each test numbers from the same start.
static PROBES: Mutex<()> = Mutex::new(());

struct Phone {
    cx: VisualTestContext,
    app: Entity<AppView>,
    _probes: MutexGuard<'static, ()>,
    _profile: tempfile::TempDir,
}

impl Phone {
    /// The app on `profile`, its first screen up.
    fn start(cx: &mut TestAppContext, languages: &[&str], profile: Profile) -> Self {
        // The core's runtime is real: declare it to the test scheduler.
        cx.executor().allow_parking();
        let _ = rustls::crypto::CryptoProvider::install_default(eidola_tls::provider());
        cx.update(eidola_mobile::ui::init);
        let probes = PROBES.lock().unwrap_or_else(|e| e.into_inner());
        set_probes_enabled(true);
        let dir = tempfile::tempdir().unwrap();
        let core = AppCore::new(dir.path().into(), dir.path().join("data")).unwrap();
        let long = matches!(profile, Profile::ManyConversations);
        core.runtime().block_on(async {
            // Nothing answers here.
            core.set_base_url("eidola", "https://127.0.0.1:1".into())
                .await
                .unwrap();
            match profile {
                Profile::New => {}
                Profile::NoAccount => core
                    .set_backend_enabled("eidola".into(), false)
                    .await
                    .unwrap(),
                Profile::Conversations => {
                    core.set_backend_enabled("eidola".into(), false)
                        .await
                        .unwrap();
                    let titled = core.create_space(Some("Tides".into())).await.unwrap();
                    let other = core.create_space(None).await.unwrap();
                    for space in [&titled, &other] {
                        core.post("words".into(), Some(space.id.clone()))
                            .await
                            .unwrap();
                    }
                    let posts = core.get_space_tree(titled.id.clone()).await.unwrap();
                    let quoted = ReferenceSpec {
                        antecedent_action_id: posts[0].action_id.clone(),
                        content_block_id: Some(posts[0].blocks[0].id.clone()),
                        range_start: Some(0),
                        range_end: Some(5),
                        annotation: None,
                    };
                    core.post_with_references(
                        "quoting".into(),
                        Some(titled.id),
                        Some(posts[0].action_id.clone()),
                        vec![quoted],
                    )
                    .await
                    .unwrap();
                }
                Profile::ManyConversations => {
                    core.set_backend_enabled("eidola".into(), false)
                        .await
                        .unwrap();
                    for n in 0..20 {
                        let space = core.create_space(Some(format!("Tides {n}"))).await.unwrap();
                        core.post("words".into(), Some(space.id)).await.unwrap();
                    }
                }
                Profile::Account => core
                    .set_account_credentials("eidola", "acct_test".into(), "s3cret".into())
                    .await
                    .unwrap(),
            }
        });
        let host = Rc::new(ShellHost::new(
            eidola_mobile::client::ShellClient::new(NoShell),
            Hello {
                contract: 2,
                platform: "test".into(),
                shell: "none".into(),
                methods: vec![],
            },
            Page {
                reload: Box::new(|| {}),
                fetch_text: Box::new(move |path| {
                    Box::pin(async move {
                        match path {
                            LICENCES_PATH if long => Ok(licences()),
                            _ => Err("no bundle".into()),
                        }
                    })
                }),
            },
        ));
        let boot = Box::pin(async move {
            Ok(Booted {
                core,
                host,
                confirm: Box::new(|| Box::pin(async { Ok(()) })),
            })
        });
        let languages = languages.iter().map(|l| l.to_string()).collect();
        let mut app = None;
        let window = cx.add_window(|window, cx| {
            let view = cx.new(|cx| AppView::new(boot, languages, window, cx));
            app = Some(view.clone());
            gpui_component::Root::new(view, window, cx)
        });
        let cx = VisualTestContext::from_window(window.into(), cx);
        cx.simulate_resize(size(px(390.), px(1600.)));
        let mut phone = Self {
            cx,
            app: app.unwrap(),
            _probes: probes,
            _profile: dir,
        };
        let first = if profile == Profile::New {
            "onboarding/title"
        } else {
            "library/title"
        };
        phone.wait_for(first);
        phone
    }

    fn entries(&mut self) -> Vec<(String, ProbeEntry)> {
        self.cx.run_until_parked();
        // Only what the next frame paints: the registry keeps what left the
        // screen, and what an earlier test drew.
        let id = self.cx.update(|window, _| {
            let id = window.window_handle().window_id().as_u64();
            clear_window(id);
            window.refresh();
            id
        });
        self.cx.run_until_parked();
        window_entries(id)
    }

    fn find(&mut self, name: &str) -> Option<ProbeEntry> {
        self.entries()
            .into_iter()
            .find_map(|(n, entry)| (n == name).then_some(entry))
    }

    fn wait_for(&mut self, name: &str) -> ProbeEntry {
        for _ in 0..400 {
            if let Some(entry) = self.find(name) {
                return entry;
            }
            std::thread::sleep(std::time::Duration::from_millis(25));
        }
        let names: Vec<_> = self.entries().into_iter().map(|(n, _)| n).collect();
        panic!("{name} never appeared among {names:?}");
    }

    fn tap(&mut self, name: &str) {
        let entry = self.wait_for(name);
        self.cx
            .simulate_click(entry.bounds.center(), Modifiers::default());
        self.cx.run_until_parked();
    }

    fn tree(&mut self) -> a11y::Tree {
        let window = self.cx.update(|window, _| window.window_handle());
        a11y::tree(&mut self.cx, window)
    }

    /// The screen on show, checked whole: `sentences` are in its tree, every
    /// control has a name, and none says its own words twice.
    fn read(&mut self, screen: &str, sentences: &[Sentence]) {
        self.wait_for(&format!("{screen}/title"));
        let mut tree = self.tree();
        for sentence in sentences {
            let sentence = self.cx.update(|_, cx| sentence(cx));
            // What the core is still reading arrives in its own time.
            for _ in 0..200 {
                if says(&tree, &sentence) {
                    break;
                }
                std::thread::sleep(std::time::Duration::from_millis(25));
                tree = self.tree();
            }
            assert!(
                says(&tree, &sentence),
                "{screen} does not say {sentence:?}:\n{tree}"
            );
        }
        let controls = [
            Role::Button,
            Role::RadioButton,
            Role::CheckBox,
            Role::Link,
            Role::TextInput,
        ];
        for node in tree.root.walk() {
            if !controls.iter().any(|role| node.is(*role)) {
                continue;
            }
            assert!(
                node.label.as_ref().is_some_and(|l| !l.is_empty()),
                "a control on {screen} has no name:\n{tree}"
            );
            assert!(
                !node.children.iter().any(|child| child.is(Role::Label)),
                "{:?} on {screen} is said twice:\n{tree}",
                node.label
            );
        }
    }

    /// Whether focus is on what the screen on show gives it to.
    fn screen_has_focus(&mut self) -> bool {
        self.cx
            .update(|window, cx| screen_focus(cx).is_some_and(|f| f.is_focused(window)))
    }
}

fn says(tree: &a11y::Tree, sentence: &str) -> bool {
    tree.root.walk().iter().any(|node| {
        [&node.label, &node.value]
            .into_iter()
            .flatten()
            .any(|words| words == sentence)
    })
}

#[gpui::test]
fn a_new_screen_takes_focus_to_its_title(cx: &mut TestAppContext) {
    let mut phone = Phone::start(cx, &["en"], Profile::NoAccount);
    assert!(phone.screen_has_focus());

    for (tap, title, words) in [
        ("library/settings", "settings/title", "Settings"),
        ("settings/appearance", "appearance/title", "Appearance"),
    ] {
        phone.cx.update(|window, cx| window.blur(cx));
        phone.tap(tap);
        let entry = phone.wait_for(title);
        assert_eq!((entry.role, entry.label.as_ref()), (Role::Label, words));
        assert!(phone.screen_has_focus(), "{title}");
    }

    phone.cx.update(|window, cx| window.blur(cx));
    phone.tap("appearance/back");
    phone.wait_for("settings/title");
    assert!(phone.screen_has_focus(), "back to Settings");
}

/// The screens reached below, whole: nothing is left in English.
#[gpui::test]
fn choosing_a_language_changes_every_label(cx: &mut TestAppContext) {
    let mut phone = Phone::start(cx, &["de", "es-MX"], Profile::NoAccount);
    assert_eq!(
        phone.wait_for("library/settings").label.as_ref(),
        "Ajustes",
        "the first of the phone's languages the app speaks"
    );
    phone.tap("library/settings");
    phone.tap("settings/appearance");
    let group = phone.wait_for("appearance/language");
    assert_eq!(
        (group.role, group.label.as_ref()),
        (Role::RadioGroup, "Idioma")
    );
    let system = phone.wait_for("appearance/language/system");
    assert_eq!(
        (system.role, system.label.as_ref()),
        (Role::RadioButton, "Seguir el sistema")
    );

    phone.tap("appearance/language/zh-Hant");
    for _ in 0..200 {
        if phone.wait_for("appearance/language").label != group.label {
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(25));
    }
    assert_eq!(phone.wait_for("appearance/language").label.as_ref(), "語言");
    // Every language keeps its own name, whichever the app speaks.
    assert_eq!(
        phone.wait_for("appearance/language/fr").label.as_ref(),
        "Français"
    );
    assert_eq!(
        phone.wait_for("appearance/text-size").label.as_ref(),
        "100%"
    );
}

#[gpui::test]
fn turning_a_page_of_the_first_run_moves_focus_to_its_words(cx: &mut TestAppContext) {
    let mut phone = Phone::start(cx, &["fr"], Profile::New);
    let about = phone.wait_for("onboarding/page/about");
    assert_eq!((about.role, about.value), (Role::Article, None));
    assert!(phone.screen_has_focus());

    // The page is named by its first heading, and read by the document in it.
    let tree = phone.tree();
    let page = tree.probed("onboarding/page/about");
    let [document] = &page.children[..] else {
        panic!("one document:\n{tree}");
    };
    assert!(document.is(Role::Document) && document.label.is_none());
    let parts = document.walk();
    assert_eq!(parts[1].label.as_deref(), Some(about.label.as_ref()));
    let said: Vec<&str> = parts
        .iter()
        .flat_map(|node| [node.label.as_deref(), node.value.as_deref()])
        .flatten()
        .collect();
    assert!(said.len() > 3, "{tree}");
    for (at, text) in said.iter().enumerate() {
        assert!(
            !text.contains(['#', '*']),
            "a markdown mark is read: {text}"
        );
        assert!(!said[..at].contains(text), "{text:?} is read twice");
    }

    phone.cx.update(|window, cx| window.blur(cx));
    phone.tap("onboarding/cta/understood");
    let next = phone.wait_for("onboarding/page/responsibility");
    assert_ne!(next.label, about.label);
    assert!(phone.screen_has_focus());
}

#[gpui::test]
fn every_control_on_the_first_screens_is_named_and_large_enough(cx: &mut TestAppContext) {
    let mut phone = Phone::start(cx, &["fr"], Profile::NoAccount);
    let mut seen = 0;
    let mut check = |phone: &mut Phone| {
        for (name, entry) in phone.entries() {
            assert!(!entry.label.is_empty(), "{name} has no name");
            if matches!(
                entry.role,
                Role::Button | Role::RadioButton | Role::CheckBox | Role::Link
            ) {
                seen += 1;
                let least = entry.bounds.size.width.min(entry.bounds.size.height);
                assert!(least >= px(48.), "{name} is {:?}", entry.bounds.size);
            }
        }
    };
    check(&mut phone);
    phone.tap("library/settings");
    phone.wait_for("settings/title");
    check(&mut phone);
    phone.tap("settings/appearance");
    phone.wait_for("appearance/title");
    check(&mut phone);
    assert!(seen > 15, "only {seen} controls were looked at");
}

/// Every sentence a reader sees is one a screen reader finds.
fn read_every_screen(cx: &mut TestAppContext, language: &str) {
    let mut phone = Phone::start(cx, &[language], Profile::NoAccount);
    phone.read(
        "library",
        &[|cx| msg::library_title(cx), |cx| msg::library_empty(cx)],
    );
    phone.tap("library/settings");
    phone.read("settings", &[|cx| shared::window_title_settings(cx)]);
    let screens: [(&str, &[Sentence]); 5] = [
        (
            "appearance",
            &[
                |cx| shared::general_day_night(cx),
                |cx| shared::general_language(cx),
                |cx| msg::appearance_language_note(cx),
            ],
        ),
        (
            "updates",
            &[
                |cx| shared::updates_check_failed(cx),
                |cx| msg::updates_section_running(cx),
            ],
        ),
        ("account", &[|cx| msg::account_none(cx)]),
        (
            "wallet",
            &[
                |cx| shared::wallet_pane_note(cx),
                |cx| shared::wallet_pane_empty(cx),
            ],
        ),
        (
            "about",
            &[
                |cx| msg::about_name(cx),
                |cx| shared::about_purpose_lead(cx),
                |cx| msg::about_sheet_pointer(cx),
            ],
        ),
    ];
    for (screen, sentences) in screens {
        phone.tap(&format!("settings/{screen}"));
        phone.read(screen, sentences);
        if screen == "about" {
            phone.tap("about/licences");
            phone.read("licences", &[|cx| msg::licences_title(cx)]);
        } else {
            phone.tap(&format!("{screen}/back"));
        }
    }
}

#[gpui::test]
fn every_screen_reads_whole_in_english(cx: &mut TestAppContext) {
    read_every_screen(cx, "en");
}

#[gpui::test]
fn every_screen_reads_whole_in_traditional_chinese(cx: &mut TestAppContext) {
    read_every_screen(cx, "zh-TW");
}

/// The wallet's deadlines are told in the reader's language: the warning is an
/// alert of its own, and the rest is one text under its heading.
#[gpui::test]
fn what_expires_is_told_in_the_readers_language(cx: &mut TestAppContext) {
    use eidola_app_core::wallet_expiry::{KeyValue, WalletExpiry};
    use eidola_gui_common::i18n::fmt;
    const DAY: i64 = 86_400_000;
    let mut phone = Phone::start(cx, &["zh-CN"], Profile::NoAccount);
    phone.tap("library/settings");
    phone.tap("settings/wallet");
    // The screen's own read is over, so it cannot replace what is seated here.
    phone.read("wallet", &[|cx| shared::wallet_pane_empty(cx)]);

    let app = phone.app.clone();
    let soon = eidola_app_core::now_ms() + 2 * DAY + DAY / 2;
    let when = phone.cx.update(|_, cx| {
        let stores = app.read(cx).stores_for_test().unwrap();
        let key = KeyValue {
            issuer_key_id: "soon".into(),
            spend_until: soon,
            unspent: 700_000,
            settling: 150_000,
            converting: 0,
        };
        stores.wallet.update(cx, |wallet, cx| {
            wallet.set_expiry_for_test(
                "eidola",
                Loadable::loaded(WalletExpiry { keys: vec![key] }),
                cx,
            )
        });
        fmt::date_time_utc(cx, soon)
    });
    let notice = phone.wait_for("wallet/expiry/notice");
    assert_eq!(notice.role, Role::Alert);
    assert_eq!(
        notice.label.as_ref(),
        format!("850,000 点额度将在 7 天内到期，最早一笔在 {when}。截止时未使用的额度将会失效。")
    );
    let tree = phone.tree();
    let summary = format!(
        "到期\n850,000 点额度 · 请在 {when} 前使用（2 天后过期）\n其中至少 150,000 点额度仍在结算中"
    );
    assert!(says(&tree, &summary), "{summary:?} is not in:\n{tree}");
}

/// The form's error reaches the fields it is about, not only the line below.
#[gpui::test]
fn a_field_that_was_left_empty_says_what_is_wrong(cx: &mut TestAppContext) {
    let mut phone = Phone::start(cx, &["es"], Profile::New);
    phone.tap("onboarding/cta/understood");
    phone.tap("onboarding/cta/understood");
    phone.tap("onboarding/cta/existing-account");
    phone.wait_for("onboarding/page/existing-account");
    phone.tap("onboarding/cta/verify");
    phone.wait_for("onboarding/error/verify");
    phone.read("onboarding", &[]);
    let wrong = phone
        .cx
        .update(|_, cx| shared::onboarding_verify_missing_credentials(cx));
    let tree = phone.tree();
    for field in [
        "onboarding/input/account-id",
        "onboarding/input/account-secret",
    ] {
        let node = tree.probed(field);
        assert_eq!(node.aria["invalid"], "True", "{field}");
        assert_eq!(node.aria["description"], wrong.as_ref(), "{field}");
    }
}

/// A control with nothing left to do keeps its name and says it is disabled.
#[gpui::test]
fn the_smallest_text_size_disables_smaller(cx: &mut TestAppContext) {
    let mut phone = Phone::start(cx, &["en"], Profile::Account);
    phone.tap("library/settings");
    phone.tap("settings/appearance");
    let smaller = "appearance/text-size/smaller";
    phone.wait_for(smaller);
    assert!(!phone.tree().probed(smaller).disabled);
    for _ in 0..30 {
        if phone.tree().probed(smaller).disabled {
            break;
        }
        phone.tap(smaller);
    }
    let tree = phone.tree();
    assert!(tree.probed(smaller).disabled, "{tree}");
    assert!(tree.probed(smaller).is(Role::Button));
    assert!(!tree.probed("appearance/text-size/larger").disabled);
}

/// The secret is masked to a screen reader as to the eye, and copying it says
/// so without saying it.
#[gpui::test]
fn an_accounts_screens_read_whole_and_keep_its_secret(cx: &mut TestAppContext) {
    let mut phone = Phone::start(cx, &["fr"], Profile::Account);
    phone.tap("library/settings");
    phone.tap("settings/account");
    phone.read(
        "account",
        &[
            |cx| msg::account_section_credentials(cx),
            |cx| msg::account_secret_note(cx),
            |cx| msg::account_subscription_failed(cx),
        ],
    );
    let tree = phone.tree();
    let secret = tree.probed("account/secret/value");
    assert_eq!(secret.name(), Some("Secret du compte\u{a0}: masqué"));
    phone.tap("account/secret/copy");
    let copied = phone.wait_for("account/secret/copied");
    assert_eq!(
        (copied.role, copied.label.as_ref()),
        (Role::Status, "Copié")
    );
    assert!(!phone.tree().root.walk().iter().any(|node| {
        [&node.label, &node.value]
            .into_iter()
            .flatten()
            .any(|words| words.contains("s3cret"))
    }));

    phone.tap("account/purchase");
    phone.read(
        "purchase",
        &[
            |cx| msg::purchase_intro(cx),
            |cx| msg::purchase_checkout_note(cx),
            |cx| shared::plans_list(cx),
        ],
    );
    phone.wait_for("purchase/error");
}

/// A conversation puts a screen reader on it, by name, when it is opened from
/// the Library and when the reader comes back to it.
#[gpui::test]
fn an_opened_conversation_says_which_it_is(cx: &mut TestAppContext) {
    let mut phone = Phone::start(cx, &["fr"], Profile::Conversations);
    let mut names = Vec::new();
    for row in ["library/row/0", "library/row/1"] {
        phone.tap(row);
        phone.wait_for("space/post/0");
        let tree = phone.tree();
        let page = tree.focused().unwrap_or_else(|| panic!("{tree}"));
        assert_eq!(page.probe.as_deref(), Some("space/view"), "{tree}");
        assert!(page.is(Role::Group), "{tree}");
        assert_eq!(page.value, None, "its posts are read as posts");
        assert_eq!(
            page.label.as_deref(),
            tree.probed("conversation/title").name()
        );
        names.extend(page.label.clone());
        phone.tap("conversation/back");
        phone.wait_for("library/title");
    }
    names.sort();
    assert_eq!(names, ["Tides", "words"]);

    phone.tap("library/new");
    phone.wait_for("space/view");
    let tree = phone.tree();
    let untitled = phone.cx.update(|_, cx| msg::conversation_untitled(cx));
    for name in ["conversation/title", "space/view"] {
        assert_eq!(tree.probed(name).name(), Some(untitled.as_ref()));
    }
}

/// A narrow phone.
const WIDTH: f32 = 360.;

/// Everything named on the screen is within its width, and has room.
fn fits(phone: &mut Phone, screen: &str) {
    phone.wait_for(&format!("{screen}/title"));
    for (name, entry) in phone.entries() {
        let bounds = entry.bounds;
        assert!(
            bounds.left() >= px(0.) && bounds.right() <= px(WIDTH + 0.5),
            "{name} on {screen} leaves the screen: {bounds:?}"
        );
        assert!(
            bounds.size.width > px(0.) && bounds.size.height > px(0.),
            "{name} on {screen} has no room: {bounds:?}"
        );
        if entry.role == Role::Button {
            let least = bounds.size.width.min(bounds.size.height);
            assert!(least >= px(48.), "{name} on {screen} shrank: {bounds:?}");
        }
    }
}

/// The largest text either setting gives, on a narrow phone, in the language
/// with the longest words: everything named stays on the screen's width, and
/// what the device adds is not written to the profile.
#[gpui::test]
fn every_screen_lays_out_at_the_devices_largest_text(cx: &mut TestAppContext) {
    let enlarge = |phone: &mut Phone| {
        phone.cx.simulate_resize(size(px(WIDTH), px(1600.)));
        phone
            .cx
            .update(|_, cx| theme::set_system_text_size(53., cx));
        let scale = phone.cx.update(|_, cx| theme::font_scale(cx));
        assert_eq!(scale, eidola_app_core::config::FONT_SCALE_MAX);
    };

    let mut phone = Phone::start(cx, &["fr"], Profile::Account);
    let small = phone.wait_for("library/line").bounds.size.height;
    enlarge(&mut phone);
    let large = phone.wait_for("library/line").bounds.size.height;
    assert!(large >= small * 1.9, "{small:?} grew only to {large:?}");
    fits(&mut phone, "library");
    phone.tap("library/settings");
    fits(&mut phone, "settings");
    phone.tap("settings/appearance");
    fits(&mut phone, "appearance");
    // The app's own setting is still the reader's.
    assert_eq!(
        phone.wait_for("appearance/text-size").label.as_ref(),
        "100\u{a0}%"
    );
    phone.tap("appearance/back");
    for screen in ["updates", "wallet", "about"] {
        phone.tap(&format!("settings/{screen}"));
        fits(&mut phone, screen);
        phone.tap(&format!("{screen}/back"));
    }
    phone.tap("settings/account");
    fits(&mut phone, "account");
    phone.tap("account/purchase");
    fits(&mut phone, "purchase");
}

#[gpui::test]
fn the_first_run_lays_out_at_the_devices_largest_text(cx: &mut TestAppContext) {
    let mut phone = Phone::start(cx, &["fr"], Profile::New);
    phone.cx.simulate_resize(size(px(WIDTH), px(1600.)));
    phone
        .cx
        .update(|_, cx| theme::set_system_text_size(53., cx));
    for page in ["about", "responsibility"] {
        phone.wait_for(&format!("onboarding/page/{page}"));
        fits(&mut phone, "onboarding");
        phone.tap("onboarding/cta/understood");
    }
    phone.wait_for("onboarding/page/get-started");
    fits(&mut phone, "onboarding");
    // A line longer than the screen wraps rather than running off it.
    let link = phone.wait_for("onboarding/link/unlinkability").bounds;
    assert!(link.size.height > px(60.), "{link:?}");
    phone.tap("onboarding/cta/existing-account");
    phone.wait_for("onboarding/page/existing-account");
    fits(&mut phone, "onboarding");
}

/// The posts quoting a post are reached from the menu a screen reader opens on
/// it, with no highlighted passage to tap.
#[gpui::test]
fn the_posts_quoting_a_post_are_reached_from_its_menu(cx: &mut TestAppContext) {
    use gpui::accesskit::Action;
    let mut phone = Phone::start(cx, &["es"], Profile::Conversations);
    let window = phone.cx.update(|window, _| window.window_handle());
    let tides = ["library/row/0", "library/row/1"]
        .into_iter()
        .find(|row| phone.wait_for(row).label.contains("Tides"))
        .unwrap();
    phone.tap(tides);
    phone.wait_for("space/post/1");

    // The index of quotes is read once the post is on show.
    let mut offered = None;
    for _ in 0..200 {
        let post = phone.tree().probed("space/post/0").id;
        phone
            .cx
            .simulate_accessibility_action(post, Action::ShowContextMenu, None);
        phone.cx.run_until_parked();
        offered = phone.find("space/context-menu/quoted-by");
        if offered.is_some() {
            break;
        }
        phone.cx.simulate_keystrokes("escape");
        std::thread::sleep(std::time::Duration::from_millis(25));
    }
    let offered = offered.expect("the post is quoted");
    assert_eq!(
        (offered.role, offered.label.as_ref()),
        (Role::MenuItem, "Citado por…")
    );

    let tree = phone.tree();
    a11y::click(
        &mut phone.cx,
        window,
        tree.probed("space/context-menu/quoted-by"),
    );
    phone.cx.run_until_parked();
    let tree = phone.tree();
    let row = tree.probed("space/highlight/picker/0");
    assert_eq!(tree.focused().map(|n| n.id), Some(row.id), "{tree}");
    assert_eq!(
        tree.probed("space/highlight/picker").label.as_deref(),
        Some("Mensajes que citan este pasaje")
    );
    let bounds = phone.wait_for("space/highlight/picker/0").bounds;
    assert!(
        bounds.left() >= px(0.) && bounds.right() <= px(390.),
        "{bounds:?}"
    );

    a11y::click(&mut phone.cx, window, row);
    phone.cx.run_until_parked();
    let tree = phone.tree();
    assert_eq!(
        tree.focused().and_then(|n| n.probe.as_deref()),
        Some("space/post/1"),
        "{tree}"
    );
}

/// The two account fields hold what is typed, and say what is wrong with them.
#[gpui::test]
fn the_account_fields_hold_what_is_written(cx: &mut TestAppContext) {
    for (language, id, wrong) in [
        ("en", "Account ID", "Enter both an account ID and secret."),
        ("zh-Hant", "帳戶 ID", "請同時填寫帳戶 ID 與金鑰。"),
    ] {
        let mut phone = Phone::start(cx, &[language], Profile::New);
        for cta in ["understood", "understood", "existing-account"] {
            phone.tap(&format!("onboarding/cta/{cta}"));
        }
        phone.tap("onboarding/input/account-id");
        phone.cx.simulate_input("acct_1");
        let tree = phone.tree();
        let field = tree.named(Role::TextInput, id);
        assert_eq!(field.value.as_deref(), Some("acct_1"));
        assert_eq!(tree.focused().map(|n| n.id), Some(field.id));

        phone.tap("onboarding/cta/verify");
        let tree = phone.tree();
        let secret = tree.probed("onboarding/input/account-secret");
        assert!(secret.is(Role::TextInput), "{tree}");
        assert_eq!(
            secret.aria["description"].as_str(),
            Some(wrong),
            "{:?}",
            secret.aria
        );
    }
}

/// Tab through `screen` on a phone too short for it: below the bar with its
/// title, and above whatever stands at the bottom.
fn tab_through(phone: &mut Phone, screen: &str, controls: usize) {
    const HEIGHT: gpui::Pixels = px(360.);
    phone.wait_for(&format!("{screen}/title"));
    phone.cx.simulate_resize(size(px(390.), HEIGHT));
    let bar = phone.wait_for(&format!("{screen}/title")).bounds.bottom();
    let window = phone.cx.update(|window, _| window.window_handle());
    let in_bar = [
        format!("{screen}/back"),
        format!("{screen}/settings"),
        format!("{screen}/new"),
        format!("{screen}/refresh"),
    ];
    let seen = tab::tab_through(
        &mut phone.cx,
        window,
        &format!("{screen}/"),
        &[],
        |name, bounds| {
            let top = if in_bar.iter().any(|own| own == name) {
                px(0.)
            } else {
                bar
            };
            bounds.top() >= top && bounds.bottom() <= HEIGHT
        },
    );
    assert!(seen.len() >= controls, "{screen}: only {seen:?}");
    phone.cx.simulate_resize(size(px(390.), px(1600.)));
}

#[gpui::test]
fn settings_scrolls_to_where_the_keyboard_goes(cx: &mut TestAppContext) {
    let mut phone = Phone::start(cx, &["en"], Profile::Account);
    tab_through(&mut phone, "library", 2);
    phone.tap("library/settings");
    tab_through(&mut phone, "settings", 5);
    for (screen, controls) in [
        ("appearance", 10),
        ("updates", 1),
        ("wallet", 1),
        ("about", 2),
    ] {
        phone.tap(&format!("settings/{screen}"));
        tab_through(&mut phone, screen, controls);
        phone.tap(&format!("{screen}/back"));
    }
}

#[gpui::test]
fn the_account_scrolls_to_where_the_keyboard_goes(cx: &mut TestAppContext) {
    let mut phone = Phone::start(cx, &["en"], Profile::Account);
    phone.tap("library/settings");
    phone.tap("settings/account");
    // The refused read adds its Retry, which moves what is below it.
    phone.wait_for("account/balance/retry");
    tab_through(&mut phone, "account", 4);
    phone.tap("account/purchase");
    phone.wait_for("purchase/error");
    let plans = (0..6)
        .map(|n| PriceInfo {
            id: format!("price-{n}"),
            product_name: format!("Plan {n}"),
            product_description: Some("Credits to spend as you go.".into()),
            amount_display: "$5".into(),
            recurrence: String::new(),
            amount: Some(PriceAmount {
                minor_units: 500,
                currency: "USD".into(),
            }),
            cadence: PriceCadence::OneTime,
            credits: 5_000_000,
        })
        .collect();
    let app = phone.app.clone();
    phone.cx.update(|_, cx| {
        let account = app.read(cx).account_for_test().expect("an open profile");
        account.update(cx, |account, cx| {
            account.set_prices_for_test("eidola", plans, cx)
        });
    });
    phone.wait_for("purchase/plan/0");
    tab_through(&mut phone, "purchase", 7);
}

#[gpui::test]
fn the_first_run_scrolls_to_where_the_keyboard_goes(cx: &mut TestAppContext) {
    let mut phone = Phone::start(cx, &["en"], Profile::New);
    for page in ["about", "responsibility"] {
        phone.wait_for(&format!("onboarding/page/{page}"));
        tab_through(&mut phone, "onboarding", 1);
        phone.tap("onboarding/cta/understood");
    }
    phone.wait_for("onboarding/page/get-started");
    tab_through(&mut phone, "onboarding", 3);
    phone.tap("onboarding/cta/existing-account");
    phone.wait_for("onboarding/page/existing-account");
    tab_through(&mut phone, "onboarding", 3);
}

#[gpui::test]
fn the_long_lists_scroll_to_where_the_keyboard_goes(cx: &mut TestAppContext) {
    let mut phone = Phone::start(cx, &["en"], Profile::ManyConversations);
    phone.wait_for("library/row/0");
    tab_through(&mut phone, "library", 22);
    for name in ["library/settings", "settings/about", "about/licences"] {
        phone.tap(name);
    }
    phone.wait_for("licences/row/0");
    tab_through(&mut phone, "licences", 21);
}

/// The first run's form for an account the reader already has.
fn existing_account(cx: &mut TestAppContext) -> Phone {
    let mut phone = Phone::start(cx, &["en"], Profile::New);
    phone.tap("onboarding/cta/understood");
    phone.tap("onboarding/cta/understood");
    phone.tap("onboarding/cta/existing-account");
    phone.wait_for("onboarding/page/existing-account");
    phone
}

#[gpui::test]
fn a_hardware_keyboard_reaches_both_account_fields(cx: &mut TestAppContext) {
    let mut phone = existing_account(cx);
    let (id, secret) = (
        "onboarding/input/account-id",
        "onboarding/input/account-secret",
    );
    let focused = |phone: &mut Phone| {
        let tree = phone.tree();
        tree.focused().and_then(|node| node.probe.clone())
    };
    phone.tap(id);
    assert_eq!(focused(&mut phone).as_deref(), Some(id));
    for (key, reached) in [
        ("tab", secret),
        ("tab", "onboarding/cta/verify"),
        ("shift-tab", secret),
        ("shift-tab", id),
    ] {
        phone.cx.simulate_keystrokes(key);
        assert_eq!(focused(&mut phone).as_deref(), Some(reached), "{key}");
    }
}

/// The form leaves the screen once its account is verified, and the focus
/// it held goes to the page.
#[gpui::test]
fn verifying_an_account_leaves_focus_on_the_page(cx: &mut TestAppContext) {
    let mut phone = existing_account(cx);
    for (field, words) in [
        ("onboarding/input/account-id", "acct_test"),
        ("onboarding/input/account-secret", "s3cret"),
    ] {
        phone.tap(field);
        phone.cx.simulate_input(words);
    }
    phone.tap("onboarding/cta/verify");
    let stores = phone.cx.update(|window, cx| {
        let root = window.root::<gpui_component::Root>().unwrap().unwrap();
        let app = root.read(cx).view().clone().downcast::<AppView>().unwrap();
        app.read(cx).stores_for_test().unwrap()
    });
    stores.account_flow.update(&mut phone.cx, |account, cx| {
        account.land_link_for_test(
            Ok(eidola_app_core::BalancesResult {
                available: 10,
                pools: Vec::new(),
                terms_outstanding: Vec::new(),
                terms_upcoming: Vec::new(),
            }),
            cx,
        )
    });
    phone.wait_for("onboarding/verified");
    assert!(phone.find("onboarding/input/account-secret").is_none());
    assert!(phone.screen_has_focus());
}

/// A list is one only while it has rows: a failure is not an entry of it.
#[gpui::test]
fn licences_that_cannot_be_read_are_no_list(cx: &mut TestAppContext) {
    let mut phone = Phone::start(cx, &["en"], Profile::NoAccount);
    for name in ["library/settings", "settings/about", "about/licences"] {
        phone.tap(name);
    }
    phone.wait_for("licences/error");
    let tree = phone.tree();
    assert!(
        !tree.root.walk().iter().any(|node| node.is(Role::List)),
        "{tree}"
    );
}
