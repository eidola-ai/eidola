//! The accessibility tree a window gives a screen reader, and what the app
//! does with the actions that come back.

use crate::a11y;

use eidola_app_core::SpaceInfo;
use eidola_app_core::error::AppError;
use eidola_gui::library::LibraryView;
use eidola_gui::stores::spaces::SpaceRefusal;
use eidola_gui::stores::{Stores, StoresStub};
use eidola_gui_common::probe::Probe;
use gpui::{
    AnyWindowHandle, AppContext, Context, InteractiveElement, IntoElement, ParentElement, Render,
    Role, SharedString, TestAppContext, Window, div,
};
use gpui_component::Root;

/// The refused-rename banner: announced as an alert, and dismissed by a screen
/// reader's own activation of its button.
#[gpui::test]
fn a_screen_reader_can_dismiss_the_librarys_error(cx: &mut TestAppContext) {
    let spaces = vec![space("s1", "Tides and the moon"), space("s2", "Lifetimes")];
    let stores = cx.update(|cx| {
        let stub = StoresStub {
            spaces: spaces.clone(),
            ..StoresStub::default()
        };
        Stores::stub_with(stub, cx)
    });
    stores.spaces.update(cx, |store, cx| {
        store.settle_for_test(Some("s1".into()), Ok(spaces), Some(refused()), cx)
    });
    cx.update(|cx| {
        gpui_component::init(cx);
        eidola_gui::theme::install(cx);
        eidola_gui::install_host_services(cx);
    });
    // The size a default window takes on the test display.
    let window: AnyWindowHandle = cx
        .open_window(
            gpui::size(gpui::px(1536.), gpui::px(1080.)),
            |window, cx| {
                let library = cx.new(|cx| LibraryView::new(stores, window, cx));
                Root::new(library, window, cx)
            },
        )
        .into();

    let refusal = cx.update(|cx| eidola_gui::error_copy::space_refusal(&refused(), cx));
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
    let alert = tree.named(Role::Alert, &refusal);
    assert_eq!(alert.live(), Some("Assertive"));
    let dismiss = tree.named(Role::Button, "Dismiss");
    assert_eq!(dismiss.live(), Some("Off"));

    a11y::click(cx, window, dismiss);
    let tree = a11y::tree(cx, window);
    assert!(
        !tree.root.walk().iter().any(|node| node.is(Role::Alert)),
        "the alert is still there:\n{tree}"
    );
}

/// Live regions of each shape, with what they contain.
struct Notices {
    failure: SharedString,
}

impl Render for Notices {
    fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
        div()
            .child(
                div()
                    .id("failure")
                    .probe_value(
                        "failure",
                        Role::Alert,
                        "Request failed",
                        self.failure.clone(),
                    )
                    .child(div().id("detail").probe("detail", Role::Label, "Detail"))
                    .child(div().child(div().id("retry").probe("retry", Role::Button, "Retry"))),
            )
            .child(div().id("paused").probe_value(
                "paused",
                Role::Alert,
                "Replies paused",
                "Replies paused at the limit.",
            ))
            .child(div().id("saved").probe("saved", Role::Status, "Saved"))
            .child(
                div()
                    .id("balance")
                    .probe_value("balance", Role::Label, "Balance", "12"),
            )
    }
}

/// An alert or a status is a live region, and all it says is in its label: the
/// only part of a live region that platforms announce.
#[gpui::test]
fn alerts_and_statuses_are_announced_once(cx: &mut TestAppContext) {
    let window = cx.add_window(|_, _| Notices {
        failure: "The network is down.".into(),
    });
    let tree = a11y::tree(cx, window.into());

    let failure = tree.named(Role::Alert, "Request failed\nThe network is down.");
    assert_eq!(failure.live(), Some("Assertive"));
    assert_eq!(failure.value, None);
    // Named by the alert already, so not announced beside it.
    assert_eq!(tree.named(Role::Label, "Detail").live(), Some("Off"));
    assert_eq!(tree.named(Role::Button, "Retry").live(), Some("Off"));

    // The value repeats the label, and is said alone.
    let paused = tree.named(Role::Alert, "Replies paused at the limit.");
    assert_eq!(paused.live(), Some("Assertive"));
    assert_eq!(tree.named(Role::Status, "Saved").live(), Some("Polite"));

    // Plain text is its value alone: macOS says a label in place of a value,
    // and Linux and Windows the reverse.
    let balance = tree.named(Role::Label, "Balance\n12");
    assert_eq!(balance.live(), None);
    assert_eq!(balance.label, None);

    // A new message is a new label, which is announced again.
    window
        .update(cx, |notices, _, cx| {
            notices.failure = "Timed out.".into();
            cx.notify();
        })
        .unwrap();
    let updated = a11y::tree(cx, window.into());
    let changed = updated.named(Role::Alert, "Request failed\nTimed out.");
    assert_eq!(changed.id, failure.id);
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

fn refused() -> SpaceRefusal {
    SpaceRefusal::Rename(AppError::NotConfigured {
        message: "space not found: s1".into(),
    })
}
