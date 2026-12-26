//! What a screen reader is given of the notepad's windows.

#[path = "../../eidola-gui/tests/support/a11y.rs"]
mod a11y;

use a11y::Tree;
use eidola_notepad::recent::RecentDocuments;
use gpui::{AnyWindowHandle, Role, TestAppContext};

fn start(cx: &mut TestAppContext, dir: &std::path::Path) {
    let recent = RecentDocuments::load_from(dir.join("recent.txt"));
    cx.update(|cx| eidola_notepad::install(recent, cx));
}

/// Every sentence the tree says, in reading order.
fn said(tree: &Tree) -> Vec<String> {
    tree.root
        .walk()
        .into_iter()
        .flat_map(|node| [node.label.clone(), node.value.clone()])
        .flatten()
        .collect()
}

#[track_caller]
fn assert_actions_are_named(tree: &Tree) {
    for node in tree.root.walk() {
        let acts =
            ["Button", "Link", "TextInput", "MultilineTextInput"].contains(&node.role.as_str());
        let named = node.label.as_deref().is_some_and(|label| !label.is_empty());
        assert!(!acts || named, "{node:?} has no name");
    }
}

fn the_window(cx: &mut TestAppContext) -> AnyWindowHandle {
    let windows = cx.windows();
    let [window] = windows[..] else {
        panic!("{} windows are open", windows.len());
    };
    window
}

#[gpui::test]
fn a_document_is_a_focused_field_and_says_when_it_is_edited(cx: &mut TestAppContext) {
    let dir = tempfile::tempdir().unwrap();
    start(cx, dir.path());
    let path = dir.path().join("a.md");
    std::fs::write(&path, "# A *title*\n\nBody\n").unwrap();
    cx.update(|cx| eidola_notepad::open_paths(vec![path], cx));
    cx.run_until_parked();
    let window = the_window(cx);

    let tree = a11y::tree(cx, window);
    let field = tree.named(Role::MultilineTextInput, "a.md");
    assert_eq!(tree.focused().map(|node| node.id), Some(field.id));
    let text = field.value.as_deref().unwrap();
    assert!(text.contains("Body"), "{text:?}");
    assert_actions_are_named(&tree);
    assert!(!said(&tree).iter().any(|text| text.contains("Edited")));

    let doc = cx.update(|cx| eidola_notepad::documents(cx)[0].clone());
    cx.update(|cx| {
        let editor = doc.read(cx).editor().clone();
        editor.update(cx, |editor, cx| editor.append_at_end(" more", cx));
    });
    cx.run_until_parked();
    let tree = a11y::tree(cx, window);
    let said = said(&tree);
    assert!(said.contains(&"a.md — Edited".to_owned()), "{said:?}");
    let field = tree.named(Role::MultilineTextInput, "a.md");
    assert!(field.value.as_deref().unwrap().ends_with("Body more"));
}

#[gpui::test]
fn the_about_window_says_everything_it_shows(cx: &mut TestAppContext) {
    let dir = tempfile::tempdir().unwrap();
    start(cx, dir.path());
    cx.update(eidola_notepad::open_about);
    cx.run_until_parked();
    let window = the_window(cx);
    let tree = a11y::tree(cx, window);
    let about = tree.named(Role::Document, "About Eidola Notepad");
    assert_eq!(tree.focused().map(|node| node.id), Some(about.id));
    let said = said(&tree);
    for shown in [
        "Eidola Notepad",
        &format!("Version {}", env!("CARGO_PKG_VERSION")),
        "Markdown files, written on Eidola’s writing surface.",
    ] {
        let times = said.iter().filter(|text| *text == shown).count();
        assert_eq!(times, 1, "{shown:?} in {said:?}");
    }
}
