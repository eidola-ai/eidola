//! The accessibility tree a window gives a screen reader, and what the app
//! does with the actions that come back.

#[path = "support/a11y.rs"]
mod a11y;

use eidola_app_core::SpaceInfo;
use eidola_app_core::error::AppError;
use eidola_gui::library::LibraryView;
use eidola_gui::stores::spaces::SpaceRefusal;
use eidola_gui::stores::{Stores, StoresStub};
use gpui::{AnyWindowHandle, AppContext, Role, TestAppContext, WindowOptions};
use gpui_component::Root;

/// The refused-rename banner: announced as an alert, and dismissed by a screen
/// reader's own activation of its button.
#[gpui::test]
fn a_screen_reader_can_dismiss_the_librarys_error(cx: &mut TestAppContext) {
    let spaces = vec![space("s1", "Tides and the moon"), space("s2", "Lifetimes")];
    let refusal = "Couldn't rename this space. Something this needs is missing or isn't set up. \
                   Details: “space not found: s1”";
    let stores = cx.update(|cx| {
        let stub = StoresStub {
            spaces: spaces.clone(),
            ..StoresStub::default()
        };
        Stores::stub_with(stub, cx)
    });
    stores.spaces.update(cx, |store, cx| {
        let refused = SpaceRefusal::Rename(AppError::NotConfigured {
            message: "space not found: s1".into(),
        });
        store.settle_for_test(Some("s1".into()), Ok(spaces), Some(refused), cx)
    });
    let window: AnyWindowHandle = cx
        .update(|cx| {
            gpui_component::init(cx);
            eidola_gui::theme::install(cx);
            eidola_gui::install_host_services(cx);
            cx.open_window(WindowOptions::default(), |window, cx| {
                let library = cx.new(|cx| LibraryView::new(stores, window, cx));
                cx.new(|cx| Root::new(library, window, cx))
            })
        })
        .expect("open test window")
        .into();

    let tree = a11y::tree(cx, window);
    let rows = &tree.named(Role::List, "Spaces").children;
    let places: Vec<_> = rows
        .iter()
        .map(|row| {
            (
                row.label.as_deref(),
                row.aria["position_in_set"].as_u64(),
                row.aria["size_of_set"].as_u64(),
            )
        })
        .collect();
    assert_eq!(
        places,
        [
            (Some("Tides and the moon"), Some(0), Some(2)),
            (Some("Lifetimes"), Some(1), Some(2)),
        ]
    );
    tree.named(Role::Alert, refusal);

    a11y::click(cx, window, tree.named(Role::Button, "Dismiss"));
    let tree = a11y::tree(cx, window);
    assert!(
        !tree.root.walk().iter().any(|node| node.is(Role::Alert)),
        "the alert is still there:\n{tree}"
    );
}

fn space(id: &str, title: &str) -> SpaceInfo {
    let now = eidola_app_core::now_ms();
    SpaceInfo {
        id: id.into(),
        title: Some(title.into()),
        snippet: None,
        created_at: now,
        last_activity_at: now,
        message_count: 4,
        archived_at: None,
        parent: None,
    }
}
