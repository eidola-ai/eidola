//! What the tests of one window's rendering share: a window over stub stores,
//! and what it records in the probe registry — the names, roles, labels and
//! values assistive technology is given.
#![allow(dead_code)] // each test binary uses its own part of this

pub(crate) use super::a11y;

use std::sync::{Mutex, MutexGuard};

use eidola_gui::i18n;
use eidola_gui::probe::{self, ProbeEntry};
use eidola_gui::stores::{Stores, StoresStub};
use gpui::{
    AnyWindowHandle, AppContext as _, Entity, Modifiers, Role, TestAppContext, VisualTestContext,
    WindowOptions,
};
use gpui_component::Root;

/// The probe registry and the component library's language are the process's,
/// so every test that reads or sets either takes this one lock.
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

/// Read the page as a screen reader does, in `tag`, and hold it to what every
/// page owes: each of `sentences` is said by some node, every node that does
/// something has a name, and no control says its own words twice.
#[track_caller]
pub fn assert_reads(
    cx: &mut TestAppContext,
    window: AnyWindowHandle,
    tag: &str,
    sentences: &[&str],
) -> a11y::Tree {
    cx.update(|cx| i18n::apply(tag, cx));
    let tree = a11y::tree(cx, window);
    let nodes = tree.root.walk();
    for sentence in sentences {
        let said = nodes.iter().any(|n| {
            [
                n.label.as_deref(),
                n.value.as_deref(),
                n.aria["description"].as_str(),
            ]
            .into_iter()
            .flatten()
            // A text's name and its content are one value, a line each.
            .any(|words| words == *sentence || words.lines().any(|line| line == *sentence))
        });
        assert!(said, "{tag}: nothing says {sentence:?}:\n{tree}");
    }
    for node in &nodes {
        let named = node.label.as_deref().is_some_and(|l| !l.trim().is_empty());
        let acts = [Role::Button, Role::Link, Role::Tab, Role::TextInput]
            .iter()
            .any(|role| node.is(*role))
            || node.aria["on_action"]
                .as_array()
                .is_some_and(|actions| actions.iter().any(|a| a == "Click"));
        assert!(named || !acts, "{tag}: a control has no name: {node:?}");
        if !acts {
            continue;
        }
        for inner in node.walk().into_iter().skip(1) {
            let words = inner.label.as_deref().or(inner.value.as_deref());
            assert!(
                !inner.is(Role::Label) || words != node.label.as_deref(),
                "{tag}: {:?} says its own words twice:\n{tree}",
                node.label
            );
        }
    }
    tree
}

/// `name` is a live region of this role whose name is the whole of `sentence`,
/// which is all of it that is spoken.
#[track_caller]
pub fn assert_says(entries: &[(String, ProbeEntry)], name: &str, role: Role, sentence: &str) {
    assert_node(entries, name, role, sentence, None);
}

/// The node probed as `name` is a first-level heading saying `words`.
#[track_caller]
pub fn assert_heading(tree: &a11y::Tree, name: &str, words: &str) {
    use gpui_markdown_editor::accessibility::roles::HEADING;
    let node = tree.probed(name);
    assert!(node.is(HEADING), "{name} is a {}", node.role);
    assert_eq!(node.label.as_deref(), Some(words));
    assert_eq!(node.aria["level"].as_u64(), Some(1));
    if HEADING != Role::Heading {
        // Where the role is a stand-in, the level is read from the value.
        assert_eq!(node.aria["numeric_value"].as_f64(), Some(1.));
    }
}
