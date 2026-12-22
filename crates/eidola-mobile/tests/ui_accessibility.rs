//! What the phone's screens tell assistive technology, in the reader's
//! language: the app boots over a real core, is driven by taps, and is read
//! back through its probes (role, accessible name, value) and its focus.

use std::rc::Rc;

use eidola_app_core::AppCore;
use eidola_gui_common::probe::{ProbeEntry, set_probes_enabled, window_entries};
use eidola_mobile::protocol::Hello;
use eidola_mobile::ui::app::{AppView, Booted};
use eidola_mobile::ui::host::{Page, ShellHost};
use eidola_mobile::ui::widgets::screen_focus;
use gpui::{AppContext as _, Modifiers, Role, TestAppContext, VisualTestContext, px, size};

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

struct Phone {
    cx: VisualTestContext,
    _profile: tempfile::TempDir,
}

impl Phone {
    /// The app on a new profile, its first screen up. `account_steps`: with
    /// Eidola's own service enabled and no account, which opens the first run.
    fn start(cx: &mut TestAppContext, languages: &[&str], account_steps: bool) -> Self {
        // The core's runtime is real: declare it to the test scheduler.
        cx.executor().allow_parking();
        let _ = rustls::crypto::CryptoProvider::install_default(eidola_tls::provider());
        cx.update(eidola_mobile::ui::init);
        set_probes_enabled(true);
        let dir = tempfile::tempdir().unwrap();
        let core = AppCore::new(dir.path().into(), dir.path().join("data")).unwrap();
        if !account_steps {
            core.runtime()
                .block_on(core.set_backend_enabled("eidola".into(), false))
                .unwrap();
        }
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
                fetch_text: Box::new(|_| Box::pin(async { Err("no bundle".into()) })),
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
        let window = cx.add_window(|window, cx| {
            let view = cx.new(|cx| AppView::new(boot, languages, window, cx));
            gpui_component::Root::new(view, window, cx)
        });
        let mut cx = VisualTestContext::from_window(window.into(), cx);
        cx.simulate_resize(size(px(390.), px(1600.)));
        let mut phone = Self { cx, _profile: dir };
        let first = if account_steps {
            "onboarding/title"
        } else {
            "library/title"
        };
        phone.wait_for(first);
        phone
    }

    fn entries(&mut self) -> Vec<(String, ProbeEntry)> {
        self.cx.run_until_parked();
        let id = self.cx.update(|window, _| {
            window.refresh();
            window.window_handle().window_id().as_u64()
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

    /// Whether focus is on what the screen on show gives it to.
    fn screen_has_focus(&mut self) -> bool {
        self.cx
            .update(|window, cx| screen_focus(cx).is_some_and(|f| f.is_focused(window)))
    }
}

#[gpui::test]
fn a_new_screen_takes_focus_to_its_title(cx: &mut TestAppContext) {
    let mut phone = Phone::start(cx, &["en"], false);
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
    let mut phone = Phone::start(cx, &["de", "es-MX"], false);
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
    let mut phone = Phone::start(cx, &["fr"], true);
    let about = phone.wait_for("onboarding/page/about");
    assert_eq!(about.role, Role::Article);
    let words = about.value.unwrap();
    assert!(!about.label.is_empty() && !words.is_empty());
    for text in [&about.label, &words] {
        assert!(
            !text.contains(['#', '*']),
            "a markdown mark is read: {text}"
        );
    }
    assert!(phone.screen_has_focus());

    phone.cx.update(|window, cx| window.blur(cx));
    phone.tap("onboarding/cta/understood");
    let next = phone.wait_for("onboarding/page/responsibility");
    assert_ne!(next.label, about.label);
    assert!(phone.screen_has_focus());
}

#[gpui::test]
fn every_control_on_the_first_screens_is_named_and_large_enough(cx: &mut TestAppContext) {
    let mut phone = Phone::start(cx, &["fr"], false);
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
