//! What the tests of one window's rendering share: a window over stub stores,
//! and what it records in the probe registry — the names, roles, labels and
//! values assistive technology is given.
#![allow(dead_code)] // each test binary uses its own part of this

use std::sync::{Mutex, MutexGuard};

use eidola_gui::i18n;
use eidola_gui::probe::{self, ProbeEntry};
use eidola_gui::stores::{Stores, StoresStub};
use gpui::{
    AnyWindowHandle, AppContext as _, Entity, Modifiers, Role, TestAppContext, VisualTestContext,
    WindowOptions,
};
use gpui_component::Root;

/// The registry and its flag are global to the process, so tests take turns.
static LOCK: Mutex<()> = Mutex::new(());

pub fn probes_on() -> MutexGuard<'static, ()> {
    let guard = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    probe::set_probes_enabled(true);
    guard
}

pub fn stub_stores(cx: &mut TestAppContext, setup: impl FnOnce(&mut StoresStub)) -> Stores {
    cx.update(|cx| {
        let mut fixture = StoresStub::default();
        setup(&mut fixture);
        Stores::stub_with(fixture, cx)
    })
}

pub fn open_view<V: gpui::Render + 'static>(
    cx: &mut TestAppContext,
    build: impl FnOnce(&mut gpui::Window, &mut gpui::App) -> Entity<V>,
) -> (AnyWindowHandle, Entity<V>) {
    cx.update(|cx| {
        gpui_component::init(cx);
        eidola_gui::theme::install(cx);
        eidola_gui::install_host_services(cx);
        i18n::install(cx);
        let mut inner = None;
        let window = cx
            .open_window(WindowOptions::default(), |window, cx| {
                let view = build(window, cx);
                inner = Some(view.clone());
                cx.new(|cx| Root::new(view, window, cx))
            })
            .expect("open test window");
        (window.into(), inner.expect("a view"))
    })
}

/// What a freshly painted frame records, in `tag`.
pub fn painted(
    cx: &mut TestAppContext,
    window: AnyWindowHandle,
    tag: &str,
) -> Vec<(String, ProbeEntry)> {
    cx.update(|cx| i18n::apply(tag, cx));
    let id = window.window_id().as_u64();
    for _ in 0..2 {
        // Twice: a frame can move the focus, and the next shows where to.
        probe::clear_window(id);
        cx.update_window(window, |_, window, _| window.refresh())
            .unwrap();
        cx.run_until_parked();
    }
    probe::window_entries(id)
}

pub fn has(entries: &[(String, ProbeEntry)], name: &str) -> bool {
    entries.iter().any(|(n, _)| n == name)
}

#[track_caller]
pub fn entry<'a>(entries: &'a [(String, ProbeEntry)], name: &str) -> &'a ProbeEntry {
    entries
        .iter()
        .find(|(n, _)| n == name)
        .map(|(_, e)| e)
        .unwrap_or_else(|| {
            let names: Vec<&String> = entries.iter().map(|(n, _)| n).collect();
            panic!("{name:?} was not painted; these were: {names:?}")
        })
}

/// `name` was painted with this role, label and value (none, if it has none).
#[track_caller]
pub fn assert_node(
    entries: &[(String, ProbeEntry)],
    name: &str,
    role: Role,
    label: &str,
    value: Option<&str>,
) {
    let entry = entry(entries, name);
    assert_eq!(entry.role, role, "{name}: role");
    assert_eq!(entry.label.as_ref(), label, "{name}: label");
    assert_eq!(entry.value.as_deref(), value, "{name}: value");
}

/// Click the middle of what `name` painted.
#[track_caller]
pub fn click(cx: &mut TestAppContext, window: AnyWindowHandle, name: &str) {
    let tag = cx.update(|cx| i18n::active_locale(cx));
    let at = entry(&painted(cx, window, tag), name).bounds.center();
    let mut cx = VisualTestContext::from_window(window, cx);
    cx.simulate_click(at, Modifiers::default());
    cx.run_until_parked();
}

/// Press a key in the window and let it go: a control is activated on the way
/// up, which `simulate_keystrokes` alone never sends.
pub fn press(cx: &mut TestAppContext, window: AnyWindowHandle, key: &'static str) {
    let mut cx = VisualTestContext::from_window(window, cx);
    cx.simulate_keystrokes(key);
    cx.simulate_event(gpui::KeyUpEvent {
        keystroke: gpui::Keystroke::parse(key).expect("a key"),
    });
    cx.run_until_parked();
}

/// Whether the keyboard is on `handle`.
pub fn is_focused(
    cx: &mut TestAppContext,
    window: AnyWindowHandle,
    handle: &gpui::FocusHandle,
) -> bool {
    cx.update_window(window, |_, window, _| handle.is_focused(window))
        .unwrap()
}
