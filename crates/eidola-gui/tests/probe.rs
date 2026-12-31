//! Behavior tests for the QA probe registry (`eidola_gui::probe`) — the
//! annotation layer that feeds both the AccessKit tree and the UI driver
//! (`examples/driver.rs`).
//!
//! Probes record during prepaint into a process-global registry, so these
//! tests serialize on a local mutex: parallel libtest threads would otherwise
//! collide on window ids (each `TestAppContext` numbers its windows from zero).
//! This file is its own test binary, so the lock never blocks other suites.

use std::sync::{Mutex, MutexGuard};

#[path = "support/a11y.rs"]
mod a11y;
#[path = "support/backing.rs"]
mod backing;
#[path = "support/fixtures.rs"]
mod fixtures;
use backing::Backing;
use fixtures::{network_backends_fixture, stub_stores};

use eidola_app_core::error::AppError;
use eidola_app_core::{
    AttestationInfo, BalancesResult, ConfigState, ModelCapabilities, ModelInfo, PostBlock,
    PostNode, PostParticipant, PriceInfo, RequestInfo, SpendTrailEntry,
};
use eidola_app_core::{
    ParticipantInfo, ParticipantReference, SpaceTemplateInfo, TemplateParticipantInfo,
};
use eidola_gui::agents_settings::AgentsSettingsView;
use eidola_gui::general::GeneralView;
use eidola_gui::library::LibraryView;
use eidola_gui::onboarding::{OnboardingView, Slide};
use eidola_gui::probe;
use eidola_gui::record::{RecordSection, RecordView};
use eidola_gui::space_view::SpaceView;
use eidola_gui::stores::Stores;
use eidola_gui::templates_settings::TemplatesSettingsView;
use eidola_gui::wallet::WalletView;
use eidola_gui::window_input::WindowInput;
use gpui::{AnyWindowHandle, AppContext, Entity, TestAppContext};
use gpui_component::Root;

static LOCK: Mutex<()> = Mutex::new(());

/// Serialize the test and leave probes enabled for its duration.
fn probes_on() -> MutexGuard<'static, ()> {
    let guard = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    probe::set_probes_enabled(true);
    guard
}

#[gpui::test]
fn library_rows_probe_with_indexed_names(cx: &mut TestAppContext) {
    let _guard = probes_on();

    let stores = stub_stores(cx, |s| {
        s.spaces = vec![
            space_info("s1", Some("Tides and the moon")),
            space_info("s2", Some("Borrow checker, closures, and lifetimes")),
        ];
    });
    let (window, _view) = open_view(cx, |window, cx| {
        cx.new(|cx| LibraryView::new(stores, window, cx))
    });
    draw(cx, window);

    let entries = probe::window_entries(window.window_id().as_u64());
    let row0 = entries.iter().find(|(n, _)| n == "library/row/0");
    assert!(
        row0.is_some(),
        "library row probe missing; recorded: {:?}",
        entries.iter().map(|(n, _)| n).collect::<Vec<_>>()
    );
    assert_eq!(row0.unwrap().1.label.as_ref(), "Tides and the moon");

    probe::set_probes_enabled(false);
}

// ---------------------------------------------------------------------------
// Landmarks — the containers that give the tree a shape.
//
// Before these, every affordance hung directly off the window root (role-less
// containers collapse, so children attach to the nearest role-bearing
// ancestor). Each test asserts the container's *role*, which is what the
// macOS adapter turns into an `AXLandmark*` / `AXList` a screen reader can
// navigate by.
// ---------------------------------------------------------------------------

#[gpui::test]
fn library_listing_is_a_named_list(cx: &mut TestAppContext) {
    let _guard = probes_on();

    let stores = stub_stores(cx, |s| {
        s.spaces = vec![space_info("s1", Some("Tides and the moon"))];
    });
    let (window, _view) = open_view(cx, |window, cx| {
        cx.new(|cx| LibraryView::new(stores, window, cx))
    });

    let entries = fresh_entries(cx, window);
    assert_probe(&entries, "library/list", gpui::Role::List, "Spaces");
    assert_probe(
        &entries,
        "library/row/0",
        gpui::Role::ListItem,
        "Tides and the moon",
    );

    probe::set_probes_enabled(false);
}

/// The Library's one op-error banner: a refused create / rename / archive is an
/// `Alert` whose label is the sentence itself, which is what is announced and
/// what a reader lands on, beside a real Dismiss button.
#[gpui::test]
fn library_op_error_banner_is_an_alert_with_a_dismiss(cx: &mut TestAppContext) {
    let _guard = probes_on();

    let stores = stub_stores(cx, |s| {
        s.spaces = vec![space_info("s1", Some("Tides and the moon"))];
    });
    stores.spaces.update(cx, |s, cx| {
        s.settle_for_test(
            Some("s1".into()),
            Ok(vec![space_info("s1", Some("Tides and the moon"))]),
            Some(eidola_gui::stores::spaces::SpaceRefusal::Rename(
                eidola_app_core::error::AppError::NotConfigured {
                    message: "space not found: s1".into(),
                },
            )),
            cx,
        )
    });
    let stores_for_view = stores.clone();
    let (window, _view) = open_view(cx, |window, cx| {
        cx.new(|cx| LibraryView::new(stores_for_view, window, cx))
    });

    let entries = fresh_entries(cx, window);
    assert_probe(
        &entries,
        "library/op-error",
        gpui::Role::Alert,
        "Couldn't rename this space. Something this needs is missing or isn't set up. Details: “space not found: s1”",
    );
    assert_probe(
        &entries,
        "library/op-error/dismiss",
        gpui::Role::Button,
        "Dismiss",
    );

    // Dismissing is the store's, so the banner leaves every window at once.
    stores.spaces.update(cx, |s, cx| s.clear_op_error(cx));
    let entries = fresh_entries(cx, window);
    assert!(
        !entries.iter().any(|(n, _)| n == "library/op-error"),
        "a dismissed refusal leaves no banner behind"
    );

    probe::set_probes_enabled(false);
}

/// **"Failed is not empty" for the Library.** A failed *initial* read leaves
/// `list()` answering `&[]` exactly as a genuinely empty Library does, so the
/// page used to render "Nothing here yet — ⌘N starts a new space": a read error
/// stated as a fact about the reader's spaces, with no error, no retry, and ⌘N
/// as the only way forward. The shared `load_error_panel` is the house answer.
#[gpui::test]
fn library_failed_initial_load_offers_a_retry_not_an_empty_page(cx: &mut TestAppContext) {
    let _guard = probes_on();

    let stores = stub_stores(cx, |_| {});
    stores.spaces.update(cx, |s, cx| {
        s.settle_for_test(None, Err("database is locked"), None, cx)
    });
    let (window, _view) = open_view(cx, |window, cx| {
        cx.new(|cx| LibraryView::new(stores, window, cx))
    });

    let entries = fresh_entries(cx, window);
    assert_probe(&entries, "library/retry", gpui::Role::Button, "Retry");
    assert!(
        !entries.iter().any(|(n, _)| n == "library/list"),
        "a failed initial read renders no listing to be mistaken for an empty one"
    );

    probe::set_probes_enabled(false);
}

/// The other half: a failed *refresh* over a listing we still hold keeps the
/// rows (never a blank page over a page we had) and adds the quiet retry — the
/// state a write's unconditional re-list reaches when the write lands and the
/// read behind it does not.
#[gpui::test]
fn library_failed_refresh_keeps_its_rows_and_offers_a_retry(cx: &mut TestAppContext) {
    let _guard = probes_on();

    let stores = stub_stores(cx, |s| {
        s.spaces = vec![space_info("s1", Some("Tides and the moon"))];
    });
    stores.spaces.update(cx, |s, cx| {
        s.settle_for_test(None, Err("database is locked"), None, cx)
    });
    let (window, _view) = open_view(cx, |window, cx| {
        cx.new(|cx| LibraryView::new(stores, window, cx))
    });

    let entries = fresh_entries(cx, window);
    assert_probe(
        &entries,
        "library/row/0",
        gpui::Role::ListItem,
        "Tides and the moon",
    );
    assert_probe(
        &entries,
        "library/retry",
        gpui::Role::Button,
        "Couldn't refresh — retry",
    );

    probe::set_probes_enabled(false);
}

#[gpui::test]
fn settings_nav_and_content_are_landmarks(cx: &mut TestAppContext) {
    use eidola_gui::settings::{SettingsPane, SettingsView};

    let _guard = probes_on();

    let stores = ready_stores(cx);
    let (window, view) = open_view(cx, |window, cx| {
        cx.new(|cx| SettingsView::new(stores.clone(), window, cx))
    });

    let entries = fresh_entries(cx, window);
    assert_probe(
        &entries,
        "settings/nav",
        gpui::Role::TabList,
        "Settings sections",
    );
    // The content landmark is named for the pane it holds, so switching panes
    // renames it rather than leaving one anonymous "Main".
    assert_probe(
        &entries,
        "settings/content",
        gpui::Role::Main,
        "General settings",
    );

    view.update(cx, |v, cx| v.select(SettingsPane::Backends, cx));
    stores.backends.update(cx, |b, _| {
        b.set_state_for_test(eidola_gui::loadable::Loadable::loaded(backends_fixture()))
    });
    let entries = fresh_entries(cx, window);
    assert_probe(
        &entries,
        "settings/content",
        gpui::Role::Main,
        "Backends settings",
    );
    assert_probe(
        &entries,
        "settings/backends/list",
        gpui::Role::List,
        "Backends",
    );

    probe::set_probes_enabled(false);
}

#[gpui::test]
fn record_strip_and_body_are_landmarks(cx: &mut TestAppContext) {
    let _guard = probes_on();

    let stores = ready_stores(cx);
    let (window, view) = open_view(cx, |window, cx| {
        cx.new(|cx| RecordView::new(stores, window, cx))
    });

    // Empty section: the body is a named region, not a list of nothing.
    let entries = fresh_entries(cx, window);
    assert_probe(
        &entries,
        "record/sections",
        gpui::Role::TabList,
        "Record sections",
    );
    assert_probe(&entries, "record/body", gpui::Role::Region, "Attestations");

    // Populated: the body becomes the `List` parent the rows belong to.
    view.update(cx, |v, _| {
        v.set_attestations_for_test(vec![stub_attestation("att-hash-1")], false);
    });
    let entries = fresh_entries(cx, window);
    assert_probe(&entries, "record/body", gpui::Role::List, "Attestations");

    probe::set_probes_enabled(false);
}

#[gpui::test]
fn space_window_landmarks_name_conversation_and_map(cx: &mut TestAppContext) {
    let _guard = probes_on();

    let stores = ready_stores(cx);
    let (window, _view) = open_view(cx, |window, cx| {
        cx.new(|cx| SpaceView::new(stores, None, WindowInput::new(cx), window, cx))
    });

    let entries = fresh_entries(cx, window);
    assert_probe(
        &entries,
        "space/conversation",
        gpui::Role::Main,
        "Conversation",
    );
    // The minimap is the window's table of contents — a navigation landmark,
    // so its position at the end of the reading order is reachable rather
    // than a burial. (The literal child reorder is blocked by the composer's
    // paint-order dependency; see AGENTS.md → Accessibility.)
    assert_probe(
        &entries,
        "space/minimap",
        gpui::Role::Navigation,
        "Conversation map",
    );
    assert_probe(
        &entries,
        "space/composer",
        gpui::Role::MultilineTextInput,
        "Message composer",
    );

    probe::set_probes_enabled(false);
}

// ---------------------------------------------------------------------------
// Label quality — a probe's label is what a screen reader says, so these
// assert the *wording*, not just that a probe exists. Every case below is a
// finding from the task-12a audit (§S8).
// ---------------------------------------------------------------------------

#[gpui::test]
fn row_verbs_name_the_row_they_act_on(cx: &mut TestAppContext) {
    let _guard = probes_on();

    let stores = stub_stores(cx, |s| {
        s.spaces = vec![
            space_info("s1", Some("Tides and the moon")),
            space_info("s2", Some("Borrow checker")),
        ];
    });
    let (window, view) = open_view(cx, |window, cx| {
        cx.new(|cx| LibraryView::new(stores, window, cx))
    });
    // The verbs are hover-revealed; force the hover the snapshot tests use.
    view.update(cx, |v, _| v.set_hovered_for_test(Some(1)));

    let entries = fresh_entries(cx, window);
    assert_probe(
        &entries,
        "library/row/1/rename",
        gpui::Role::Button,
        "Rename Borrow checker",
    );
    assert_probe(
        &entries,
        "library/row/1/archive",
        gpui::Role::Button,
        "Archive Borrow checker",
    );

    probe::set_probes_enabled(false);
}

#[gpui::test]
fn participant_row_verbs_name_the_participant(cx: &mut TestAppContext) {
    let _guard = probes_on();

    let (window, view) = open_participants_inspector(cx);

    // The row is the disclosure, so it is named by the member it opens.
    let entries = fresh_entries(cx, window);
    assert_probe(
        &entries,
        "space/inspector/participants/agent-1",
        gpui::Role::Button,
        "Assistant",
    );

    // Repeated "Remove" with nothing to distinguish it is exactly the audit's
    // context-free-label finding; the row's subject supplies it.
    cx.update_window(window, |_, window, cx| {
        view.update(cx, |v, cx| {
            v.inspector_toggle_participant("agent-1", window, cx)
        });
    })
    .unwrap();
    let entries = fresh_entries(cx, window);
    assert_probe(
        &entries,
        "space/inspector/participants/agent-1/remove",
        gpui::Role::Button,
        "Remove Assistant",
    );

    probe::set_probes_enabled(false);
}

#[gpui::test]
fn appearance_and_text_size_chips_carry_their_group(cx: &mut TestAppContext) {
    let _guard = probes_on();

    let stores = ready_stores(cx);
    let (window, _view) = open_view(cx, |window, cx| {
        cx.new(|cx| GeneralView::new(stores.config.clone(), window, cx))
    });

    let entries = fresh_entries(cx, window);
    // "Auto" / "System" / "Day" / "Night" say nothing on their own — the
    // group label they sit beside is a node-less `div`.
    assert_probe(
        &entries,
        "settings/general/appearance/auto",
        gpui::Role::Button,
        "Day & night: Auto",
    );
    assert_probe(
        &entries,
        "settings/general/time-of-day/on",
        gpui::Role::Button,
        "Time of day: On",
    );
    // The current scale is likewise invisible to AT, so the chips carry it.
    assert_probe(
        &entries,
        "settings/general/text-size/larger",
        gpui::Role::Button,
        "Larger text, currently 100%",
    );
    // The login-item `Switch` is its own node (the wrapper is bounds-only),
    // and its name has to be self-contained (the "Open at login" field label
    // is a node-less `div`).
    assert_probe(
        &entries,
        "settings/general/login-item",
        gpui::Role::Switch,
        "Open Eidola at login",
    );

    probe::set_probes_enabled(false);
}

#[gpui::test]
fn minimap_labels_read_as_prose_not_markdown(cx: &mut TestAppContext) {
    // The minimap cells are the only place a post's *text* reaches assistive
    // technology today, and they used to carry raw markdown and raw
    // `{{ embed N }}` wire syntax cut mid-word at 56 characters.
    let _guard = probes_on();

    let stores = ready_stores(cx);
    let (window, view) = open_view(cx, |window, cx| {
        cx.new(|cx| SpaceView::new(stores, None, WindowInput::new(cx), window, cx))
    });
    let space = view.read_with(cx, |v, _| v.space().clone());
    cx.update(|cx| {
        space.update(cx, |s, cx| {
            s.set_post_tree_for_test(
                vec![probe_post(
                    "a1",
                    "**This week: the shepherd's bargain.** In *Republic* I, the argument turns.",
                )],
                cx,
            )
        });
    });

    let entries = fresh_entries(cx, window);
    let (_, cell) = entries
        .iter()
        .find(|(n, _)| n == "space/minimap/cell/0/0")
        .unwrap_or_else(|| {
            let names: Vec<&String> = entries.iter().map(|(n, _)| n).collect();
            panic!("minimap cell probe missing; recorded: {names:?}");
        });
    assert!(
        !cell.label.contains('*'),
        "minimap label still carries markdown: {:?}",
        cell.label
    );
    assert!(
        cell.label.contains("This week: the shepherd’s bargain."),
        "minimap label lost the prose: {:?}",
        cell.label
    );
    // Truncated on a word boundary, with an ellipsis — never mid-word.
    assert!(
        cell.label.ends_with('…'),
        "minimap label should be truncated here: {:?}",
        cell.label
    );

    probe::set_probes_enabled(false);
}

// ---------------------------------------------------------------------------
// Content exposure (wave C) — the tree stops being affordances-only.
//
// Everything here asserts the **value** channel as well as the role and name,
// because the content is the point: a post whose text is absent, a balance
// nobody can hear, an alert with no message. The audit's §4 rule bounds it —
// a value may only be bound to text that has settled.
// ---------------------------------------------------------------------------

#[gpui::test]
fn settled_posts_are_articles_carrying_their_text(cx: &mut TestAppContext) {
    let _guard = probes_on();

    let stores = ready_stores(cx);
    let (window, view) = open_view(cx, |window, cx| {
        cx.new(|cx| SpaceView::new(stores, Some("s".into()), WindowInput::new(cx), window, cx))
    });
    let space = view.read_with(cx, |v, _| v.space().clone());

    let mut timed = probe_post("a2", "*Republic* I, where the argument turns.");
    timed.parent_action_id = Some("a1".into());
    // 9:05 AM UTC — `fmt_clock` is timezone-free, so the byline time is
    // deterministic on every machine.
    timed.created_at = 9 * 3_600_000 + 5 * 60_000;
    cx.update(|cx| {
        space.update(cx, |s, cx| {
            s.set_post_tree_for_test(vec![probe_post("a1", "the quick brown fox"), timed], cx)
        });
    });

    let entries = fresh_entries(cx, window);
    // An untimed row names its author alone.
    assert_probe(&entries, "space/post/0", gpui::Role::Article, "You");
    // Byline and time on one line — the gutter's stacked, node-less text.
    assert_probe(
        &entries,
        "space/post/1",
        gpui::Role::Article,
        "You · 9:05 AM",
    );
    // The text is under the article, as it is shown, and only there.
    let tree = a11y::tree(cx, window);
    for (post, text) in [
        ("space/post/0", "the quick brown fox"),
        ("space/post/1", "Republic I, where the argument turns."),
    ] {
        let article = tree.probed(post);
        assert_eq!(article.value, None);
        let said = article
            .walk()
            .into_iter()
            .filter(|node| node.value.as_deref() == Some(text))
            .count();
        assert_eq!(said, 1, "{text:?} in\n{tree}");
    }

    probe::set_probes_enabled(false);
}

/// A conversation whose **initial** transcript read failed is the one page in
/// this window with no composer to act from — `sync_tail_drafts` has no tree to
/// attach one to — so the reading column carries the way back itself, as the
/// centred panel.
///
/// A failed *refresh* keeps its posts (never a blank page over a page we had)
/// and takes the Library's quiet strip instead: the reader can still act, but
/// what they are reading is silently as of the last successful read, and the
/// composer is not a way to re-run a *read*.
#[gpui::test]
fn a_failed_initial_transcript_load_offers_a_retry(cx: &mut TestAppContext) {
    let _guard = probes_on();

    let stores = ready_stores(cx);
    let (window, view) = open_view(cx, |window, cx| {
        cx.new(|cx| SpaceView::new(stores, Some("s".into()), WindowInput::new(cx), window, cx))
    });
    let space = view.read_with(cx, |v, _| v.space().clone());

    cx.update(|cx| {
        space.update(cx, |s, cx| s.fail_initial_transcript_load_for_test(cx));
    });
    let entries = fresh_entries(cx, window);
    assert_probe(
        &entries,
        "space/transcript/retry",
        gpui::Role::Button,
        "Retry",
    );
    let names: Vec<String> = entries.iter().map(|(name, _)| name.clone()).collect();
    assert!(
        !names.contains(&"space/transcript/refresh-retry".to_string()),
        "with nothing on screen the panel is the surface, not the strip: {names:?}"
    );

    // The same failure over posts we still hold: the posts stay, and the quiet
    // strip says the last read is no longer the last word.
    cx.update(|cx| {
        space.update(cx, |s, cx| {
            s.set_post_tree_for_test(vec![probe_post("a1", "the question")], cx);
            s.fail_transcript_refresh_for_test(cx);
        });
    });
    let entries = fresh_entries(cx, window);
    assert_probe(
        &entries,
        "space/transcript/refresh-retry",
        gpui::Role::Button,
        "Retry loading this conversation",
    );
    let names: Vec<String> = entries.iter().map(|(name, _)| name.clone()).collect();
    assert!(
        names.contains(&"space/post/0".to_string()),
        "a failed refresh never blanks the page it had: {names:?}"
    );
    assert!(
        !names.contains(&"space/transcript/retry".to_string()),
        "and it is not the centred panel — there is nothing empty to fill: {names:?}"
    );

    probe::set_probes_enabled(false);
}

/// **The stale-read line has to be where the reader is.** A conversation opens
/// at its tail and follows it, so the top of the document is the one place they
/// reliably are not — in the page, the line was off-screen in the common case
/// and the page was silently stale with its only cure scrolled away.
///
/// The property is asserted as the thing that was wrong: the strip paints at the
/// same window position no matter where the page is scrolled to, and inside the
/// viewport. The page really moves underneath it — the same scroll takes the
/// first post's own probe off-screen (or out of the frame entirely, which
/// virtualization does for a post far above the fold).
#[gpui::test]
fn a_stale_transcript_says_so_where_the_reader_is(cx: &mut TestAppContext) {
    let _guard = probes_on();

    let stores = ready_stores(cx);
    let (window, view) = open_view(cx, |window, cx| {
        cx.new(|cx| SpaceView::new(stores, Some("s".into()), WindowInput::new(cx), window, cx))
    });
    let space = view.read_with(cx, |v, _| v.space().clone());

    // A conversation far taller than the window, with a failed refresh over it.
    let paragraph = "Sunlight is a fairly even mix across the visible spectrum. As it \
         crosses the atmosphere it meets molecules far smaller than its wavelength, and \
         those scatter short (blue) wavelengths far more strongly than long (red) ones. "
        .repeat(12);
    let posts: Vec<_> = (0..6)
        .map(|i| {
            let mut p = probe_post(&format!("a{i}"), &paragraph);
            if i > 0 {
                p.parent_action_id = Some(format!("a{}", i - 1));
            }
            p
        })
        .collect();
    cx.update(|cx| {
        space.update(cx, |s, cx| {
            s.set_post_tree_for_test(posts, cx);
            s.fail_transcript_refresh_for_test(cx);
        });
    });

    let at_top = fresh_entries(cx, window);
    let strip_at_top = at_top
        .iter()
        .find(|(n, _)| n == "space/transcript/refresh-retry")
        .map(|(_, e)| e.bounds)
        .expect("the strip paints over a stale transcript");
    let first_post_at_top = at_top
        .iter()
        .find(|(n, _)| n == "space/post/0")
        .map(|(_, e)| e.bounds.origin.y);

    // Park the reader at the document floor, where a conversation lives.
    view.update(cx, |v, _| v.set_page_scroll_for_test(-100_000.0));

    let at_tail = fresh_entries(cx, window);
    let strip_at_tail = at_tail
        .iter()
        .find(|(n, _)| n == "space/transcript/refresh-retry")
        .map(|(_, e)| e.bounds)
        .expect("the strip is still on screen at the tail");
    assert_eq!(
        strip_at_tail.origin.y, strip_at_top.origin.y,
        "the strip is chrome over the page, so scrolling must not move it"
    );

    let viewport = cx
        .update_window(window, |_, window, _| window.viewport_size())
        .expect("viewport");
    assert!(
        strip_at_tail.origin.y >= gpui::px(0.)
            && strip_at_tail.bottom() <= viewport.height
            && strip_at_tail.bottom() > gpui::px(0.),
        "the strip must be inside the viewport at the tail: {strip_at_tail:?} in {viewport:?}"
    );

    // ...and the page genuinely moved under it.
    let first_post_at_tail = at_tail
        .iter()
        .find(|(n, _)| n == "space/post/0")
        .map(|(_, e)| e.bounds.origin.y);
    match (first_post_at_top, first_post_at_tail) {
        (Some(top), Some(tail)) => assert!(
            tail < top,
            "the first post should have travelled up the window: {top:?} → {tail:?}"
        ),
        (Some(_), None) => {}
        (None, _) => panic!("the first post never painted, so the scroll proves nothing"),
    }

    probe::set_probes_enabled(false);
}

/// Two pieces of chrome over the document's top must not stand in the same
/// place. The stale-read strip is painted *after* the find bar, so overlapping
/// it would not merely look wrong — the strip's centred pill wins the hit test
/// over the query field beneath it, leaving part of the find controls
/// unclickable for a reader who just asked to search.
#[gpui::test]
fn a_stale_read_strip_stands_clear_of_the_find_bar(cx: &mut TestAppContext) {
    let _guard = probes_on();

    let stores = ready_stores(cx);
    let (window, view) = open_view(cx, |window, cx| {
        cx.new(|cx| SpaceView::new(stores, Some("s".into()), WindowInput::new(cx), window, cx))
    });
    let space = view.read_with(cx, |v, _| v.space().clone());
    let mut a2 = probe_post("a2", "a kestrel hovers over the verge");
    a2.parent_action_id = Some("a1".into());
    cx.update(|cx| {
        space.update(cx, |s, cx| {
            s.set_post_tree_for_test(vec![probe_post("a1", "about the kestrel"), a2], cx);
            s.fail_transcript_refresh_for_test(cx);
        });
    });
    draw(cx, window);

    let before = fresh_entries(cx, window)
        .iter()
        .find(|(n, _)| n == "space/transcript/refresh-retry")
        .map(|(_, e)| e.bounds)
        .expect("the strip paints over a stale transcript");

    let focus = view.read_with(cx, |v, _| v.focus_handle());
    cx.update_window(window, |_, window, cx| {
        focus.dispatch_action(&eidola_gui::actions::FindInSpace, window, cx);
    })
    .unwrap();
    cx.run_until_parked();
    draw(cx, window);

    let entries = fresh_entries(cx, window);
    let strip = entries
        .iter()
        .find(|(n, _)| n == "space/transcript/refresh-retry")
        .map(|(_, e)| e.bounds)
        .expect("the strip is still standing");
    let field = entries
        .iter()
        .find(|(n, _)| n == "space/find/field")
        .map(|(_, e)| e.bounds)
        .expect("the find field paints");

    assert!(
        strip.origin.y > before.origin.y,
        "the strip moved down by the bar the reserve grew: {before:?} → {strip:?}"
    );
    assert!(
        strip.origin.y >= field.bottom(),
        "the strip must begin below the find controls: strip {strip:?}, field {field:?}"
    );

    probe::set_probes_enabled(false);
}

#[gpui::test]
fn a_streaming_reply_is_not_an_article(cx: &mut TestAppContext) {
    // The §4 trap: a value bound to streaming text makes assistive technology
    // restart the whole reply on every token. A stream is therefore a
    // group named for its author, with no value, until it settles into a post.
    let _guard = probes_on();

    let stores = ready_stores(cx);
    let (window, view) = open_view(cx, |window, cx| {
        cx.new(|cx| SpaceView::new(stores, Some("s".into()), WindowInput::new(cx), window, cx))
    });
    let space = view.read_with(cx, |v, _| v.space().clone());
    cx.update_window(window, |_, _, cx| {
        space.update(cx, |s, cx| {
            s.set_post_tree_for_test(vec![probe_post("a1", "the question")], cx);
            s.push_streaming_turn_for_test(
                Some("agent-b".into()),
                Some("a1".into()),
                Default::default(),
                cx,
            );
        });
    })
    .unwrap();
    cx.run_until_parked();
    space.read_with(cx, |s, _| {
        assert_eq!(s.streams().len(), 1, "a turn really is in flight");
    });

    let entries = fresh_entries(cx, window);
    let articles: Vec<&String> = entries
        .iter()
        .filter(|(_, e)| e.role == gpui::Role::Article)
        .map(|(n, _)| n)
        .collect();
    assert_eq!(
        articles,
        vec!["space/post/0"],
        "only the settled post is an article while a reply streams"
    );
    let (_, stream) = entries
        .iter()
        .find(|(n, _)| n == "space/streaming/1")
        .expect("the reply in progress is in the tree");
    assert_eq!(stream.role, gpui::Role::Group);
    assert!(
        stream.value.is_none(),
        "and its text is not re-read per token"
    );

    probe::set_probes_enabled(false);
}

#[gpui::test]
fn space_failure_and_cascade_notices_are_alerts(cx: &mut TestAppContext) {
    // Both notices used to be three unexplained buttons — the message itself
    // was a node-less div. The message is the **value**, which an alert
    // announces along with its label.
    let _guard = probes_on();

    let stores = ready_stores(cx);
    let (window, view) = open_view(cx, |window, cx| {
        cx.new(|cx| SpaceView::new(stores, Some("s".into()), WindowInput::new(cx), window, cx))
    });
    let space = view.read_with(cx, |v, _| v.space().clone());

    cx.update_window(window, |_, _, cx| {
        space.update(cx, |s, cx| {
            s.set_post_tree_for_test(vec![probe_post("a1", "the question")], cx);
            s.emit_cascade_paused_for_test(4, 4, "a1".into(), cx);
        });
    })
    .unwrap();
    cx.run_until_parked();
    let entries = fresh_entries(cx, window);
    assert_probe_value(
        &entries,
        "space/cascade",
        gpui::Role::Alert,
        "Replies paused",
        "Replies paused — the conversation reached its cascade limit (4). \
         Ask to continue.",
    );

    // A failure outranks the pause (both bottom-anchor; an error is more
    // urgent), so only the failure notice is in the tree afterwards.
    cx.update_window(window, |_, _, cx| {
        space.update(cx, |s, cx| {
            s.push_streaming_turn_for_test(
                Some("agent-b".into()),
                Some("a1".into()),
                Default::default(),
                cx,
            );
            s.apply_turn_failure_for_test(
                "agent-b",
                "a1",
                eidola_app_core::error::AppError::Network {
                    message: "connection reset".into(),
                },
                cx,
            );
        });
    })
    .unwrap();
    cx.run_until_parked();
    let entries = fresh_entries(cx, window);
    assert_probe_value(
        &entries,
        "space/error",
        gpui::Role::Alert,
        "Request failed",
        "A network request failed. Details: “connection reset”",
    );
    assert!(
        !entries.iter().any(|(n, _)| n == "space/cascade"),
        "the failure notice replaces the pause notice"
    );

    probe::set_probes_enabled(false);
}

#[gpui::test]
fn account_balance_pools_and_plan_sublines_carry_their_values(cx: &mut TestAppContext) {
    use eidola_gui::account::AccountView;

    let _guard = probes_on();

    let stores = stub_stores(cx, |s| {
        s.config_state = Some(probe_config_state());
        s.eidola_trust = Some(probe_eidola_trust());
        s.balances = Some(BalancesResult {
            available: 4_200_000,
            pools: vec![eidola_app_core::BalancePoolInfo {
                amount: 1_000_000,
                source: "purchase".into(),
                // No expiry: `humanize_expiry` reads the real clock, and its
                // buckets have their own unit tests.
                expires_at: None,
            }],
            terms_outstanding: Vec::new(),
            terms_upcoming: Vec::new(),
        });
        s.prices = vec![PriceInfo {
            id: "price_once".into(),
            product_name: "One-time".into(),
            product_description: None,
            amount_display: "$5".into(),
            recurrence: "".into(),
            amount: Some(eidola_app_core::PriceAmount {
                minor_units: 500,
                currency: "USD".into(),
            }),
            cadence: eidola_app_core::PriceCadence::OneTime,
            credits: 5_000_000,
        }];
        s.backends = backends_fixture();
    });
    let (window, _view) = open_view(cx, |window, cx| {
        cx.new(|cx| AccountView::new(stores, window, cx))
    });

    let entries = fresh_entries(cx, window);
    assert_probe_value(
        &entries,
        "settings/account/balance",
        gpui::Role::Label,
        "Balance",
        "4,200,000 credits available",
    );
    assert_probe_value(
        &entries,
        "settings/account/pool/0",
        gpui::Role::Label,
        "Credit pool 1",
        "purchase — 1,000,000 credits",
    );
    // The plan row keeps its name/price name; the subline — credits and the
    // expiry disclosure that must stay visible at the point of purchase — is
    // the value.
    assert_probe_value(
        &entries,
        "settings/account/plan/0",
        gpui::Role::ListBoxOption,
        "One-time — $5",
        "5,000,000 credits, expire one year after purchase",
    );

    probe::set_probes_enabled(false);
}

/// **Outstanding terms are announced under the balance, with the documents
/// and the control that accepts exactly them.** The notice is an alert, each
/// document a link named with its version, and the control's name is the
/// sentence affirmed. With nothing outstanding there is no notice.
#[gpui::test]
fn outstanding_terms_are_announced_with_the_documents_to_accept(cx: &mut TestAppContext) {
    use eidola_gui::account::AccountView;

    let _guard = probes_on();

    let stores = stub_stores(cx, |s| {
        s.config_state = Some(probe_config_state());
        s.eidola_trust = Some(probe_eidola_trust());
        s.balances = Some(BalancesResult {
            available: 4_200_000,
            pools: Vec::new(),
            terms_outstanding: vec!["terms_of_service".into()],
            terms_upcoming: Vec::new(),
        });
        s.backends = backends_fixture();
    });
    stores.account.update(cx, |s, cx| {
        s.set_terms_for_test(
            eidola_app_core::EIDOLA_BACKEND_ID,
            eidola_gui::loadable::Loadable::loaded(vec![eidola_app_core::TermsDocument {
                document: "terms_of_service".into(),
                version: 3,
                url: "https://example.invalid/terms/".into(),
                sha256: "c".repeat(64),
            }]),
            cx,
        );
    });
    let account = stores.account.clone();
    let (window, _view) = open_view(cx, |window, cx| {
        cx.new(|cx| AccountView::new(stores, window, cx))
    });

    let entries = fresh_entries(cx, window);
    assert_probe(
        &entries,
        "settings/account/terms",
        gpui::Role::Status,
        "The Terms of Service or Privacy Policy changed. Credits you already hold keep \
         working, but no more can be converted or bought until you review and accept the \
         current version.",
    );
    let link = entries
        .iter()
        .find(|(n, _)| n == "settings/account/terms/link/terms-of-service")
        .map(|(_, e)| e)
        .expect("the document is linked");
    assert_eq!(link.role, gpui::Role::Link);
    assert!(
        link.label.contains('3'),
        "named with its version: {:?}",
        link.label
    );
    assert_probe(
        &entries,
        "settings/account/terms/accept",
        gpui::Role::Button,
        "I agree to the Terms of Service and Privacy Policy.",
    );

    cx.update(|cx| {
        account.update(cx, |s, cx| {
            s.set_balances_for_test(
                eidola_app_core::EIDOLA_BACKEND_ID,
                BalancesResult {
                    available: 4_200_000,
                    pools: Vec::new(),
                    terms_outstanding: Vec::new(),
                    terms_upcoming: Vec::new(),
                },
                cx,
            )
        })
    });
    let entries = fresh_entries(cx, window);
    assert!(
        !entries
            .iter()
            .any(|(n, _)| n.starts_with("settings/account/terms")),
        "nothing outstanding, no notice"
    );

    probe::set_probes_enabled(false);
}

/// A balance read naming `outstanding` and `upcoming` terms.
fn balances_with_terms(outstanding: &[&str], upcoming: &[(&str, i64, &str)]) -> BalancesResult {
    BalancesResult {
        available: 4_200_000,
        pools: Vec::new(),
        terms_outstanding: outstanding.iter().map(|d| (*d).to_string()).collect(),
        terms_upcoming: upcoming
            .iter()
            .map(|(document, version, date)| eidola_app_core::UpcomingTerms {
                document: (*document).into(),
                version: *version,
                required_at: eidola_app_core::iso_to_ms(&format!("{date}T12:00:00Z")).unwrap(),
            })
            .collect(),
    }
}

/// **Terms not required yet are a quiet note with the date, and the same
/// documents and control as outstanding ones.** No alert is raised, since
/// nothing is refused; the date is the published one. With another document
/// already outstanding the alert stands beside the note, over one control.
#[gpui::test]
fn upcoming_terms_are_a_note_with_the_date_and_the_same_control(cx: &mut TestAppContext) {
    use eidola_gui::account::AccountView;

    let _guard = probes_on();

    let stores = stub_stores(cx, |s| {
        s.config_state = Some(probe_config_state());
        s.eidola_trust = Some(probe_eidola_trust());
        s.balances = Some(balances_with_terms(
            &[],
            &[("terms_of_service", 5, "2027-01-15")],
        ));
        s.backends = backends_fixture();
    });
    let document = |document: &str, version| eidola_app_core::TermsDocument {
        document: document.into(),
        version,
        url: "https://example.invalid/".into(),
        sha256: "c".repeat(64),
    };
    stores.account.update(cx, |s, cx| {
        s.set_terms_for_test(
            eidola_app_core::EIDOLA_BACKEND_ID,
            eidola_gui::loadable::Loadable::loaded(vec![
                document("terms_of_service", 5),
                document("privacy_policy", 3),
            ]),
            cx,
        );
    });
    let account = stores.account.clone();
    let (window, _view) = open_view(cx, |window, cx| {
        cx.new(|cx| AccountView::new(stores, window, cx))
    });

    let entries = fresh_entries(cx, window);
    assert!(
        !entries.iter().any(|(_, e)| e.role == gpui::Role::Alert),
        "nothing is refused, so nothing alerts"
    );
    assert_probe(
        &entries,
        "settings/account/terms/upcoming",
        gpui::Role::Label,
        "A new version of a document you accepted is published. Nothing changes for your \
         account before its date, and you can review and accept it now.",
    );
    assert_probe(
        &entries,
        "settings/account/terms/upcoming/terms-of-service",
        gpui::Role::Label,
        "Terms of Service (version 5): acceptance required from Jan 15, 2027",
    );
    for link in ["terms-of-service", "privacy-policy"] {
        assert!(
            entries
                .iter()
                .any(|(n, _)| *n == format!("settings/account/terms/link/{link}")),
            "{link} is linked"
        );
    }
    assert_probe(
        &entries,
        "settings/account/terms/accept",
        gpui::Role::Button,
        "I agree to the Terms of Service and Privacy Policy.",
    );

    account.update(cx, |s, cx| {
        s.set_balances_for_test(
            eidola_app_core::EIDOLA_BACKEND_ID,
            balances_with_terms(
                &["privacy_policy"],
                &[("terms_of_service", 5, "2027-01-15")],
            ),
            cx,
        )
    });
    let entries = fresh_entries(cx, window);
    let count = |name: &str| entries.iter().filter(|(n, _)| n == name).count();
    assert_eq!(count("settings/account/terms"), 1, "the refusal");
    assert_eq!(count("settings/account/terms/upcoming"), 1, "and the note");
    assert_eq!(
        count("settings/account/terms/accept"),
        1,
        "over one control"
    );

    // Named by a background read, whose documents nothing has asked for: the
    // note stands alone, and offers nothing to agree to.
    account.update(cx, |s, cx| {
        s.set_balances_for_test(
            eidola_app_core::EIDOLA_BACKEND_ID,
            balances_with_terms(&[], &[("terms_of_service", 5, "2027-01-15")]),
            cx,
        );
        s.set_terms_for_test(
            eidola_app_core::EIDOLA_BACKEND_ID,
            eidola_gui::loadable::Loadable::NotLoaded,
            cx,
        );
    });
    let entries = fresh_entries(cx, window);
    let shown = |name: &str| entries.iter().any(|(n, _)| n == name);
    assert!(shown("settings/account/terms/upcoming"));
    assert!(!shown("settings/account/terms/loading"));
    assert!(!shown("settings/account/terms/accept"));

    probe::set_probes_enabled(false);
}

/// **The Library says there are terms to accept, from the balance the app
/// already read.** It names the earliest date while nothing is refused, says
/// so once conversions are, never alerts, and goes when a balance read names
/// nothing. An account at a gateway that is off is not spoken for.
#[gpui::test]
fn the_library_says_when_there_are_terms_to_accept(cx: &mut TestAppContext) {
    let _guard = probes_on();

    let stores = stub_stores(cx, |s| {
        s.spaces = vec![space_info("s1", Some("Tides and the moon"))];
        let mut backends = gateways_fixture();
        backends
            .iter_mut()
            .find(|b| b.id == "staging")
            .expect("staging")
            .enabled = false;
        s.backends = backends;
    });
    let account = stores.account.clone();
    let (window, _view) = open_view(cx, |window, cx| {
        cx.new(|cx| LibraryView::new(stores, window, cx))
    });
    let mut read = |backend: &str, balances: BalancesResult| {
        let terms = eidola_app_core::AccountTerms {
            required: !balances.terms_outstanding.is_empty(),
            upcoming: balances.terms_upcoming,
        };
        account.update(cx, |s, cx| s.set_account_terms_for_test(backend, terms, cx));
        fresh_entries(cx, window)
    };
    let silent = |entries: &[(String, probe::ProbeEntry)]| {
        !entries.iter().any(|(n, _)| n.starts_with("library/terms"))
    };

    assert!(silent(&read("eidola", balances_with_terms(&[], &[]))));
    assert!(
        silent(&read(
            "staging",
            balances_with_terms(&["terms_of_service"], &[])
        )),
        "a gateway that is off"
    );

    let entries = read(
        "eidola",
        balances_with_terms(
            &[],
            &[
                ("privacy_policy", 3, "2027-03-01"),
                ("terms_of_service", 5, "2027-01-15"),
            ],
        ),
    );
    assert_probe(
        &entries,
        "library/terms",
        gpui::Role::Label,
        "The Terms of Service or Privacy Policy changed. Accept the new version before \
         Jan 15, 2027 to keep converting and buying credits.",
    );
    assert_probe(
        &entries,
        "library/terms/review",
        gpui::Role::Button,
        "Review in Settings ▸ Account",
    );

    let entries = read("eidola", balances_with_terms(&["terms_of_service"], &[]));
    assert_probe(
        &entries,
        "library/terms",
        gpui::Role::Label,
        "The Terms of Service or Privacy Policy changed. No more credits can be converted or \
         bought until you accept the new version.",
    );

    assert!(silent(&read("eidola", balances_with_terms(&[], &[]))));

    probe::set_probes_enabled(false);
}

#[gpui::test]
fn the_build_version_is_readable_in_about_and_updates(cx: &mut TestAppContext) {
    use eidola_gui::about::AboutView;
    use eidola_gui::updates::UpdatesView;

    let _guard = probes_on();

    let version = env!("CARGO_PKG_VERSION");
    let (about, _view) = open_view(cx, |window, cx| cx.new(|cx| AboutView::new(window, cx)));
    let entries = fresh_entries(cx, about);
    assert_probe_value(
        &entries,
        "about/version",
        gpui::Role::Label,
        "Version",
        &format!("v{version}"),
    );

    let stores = ready_stores(cx);
    let (updates, _view) = open_view(cx, |window, cx| {
        cx.new(|cx| UpdatesView::new(stores, window, cx))
    });
    let entries = fresh_entries(cx, updates);
    assert_probe_value(
        &entries,
        "updates/version",
        gpui::Role::Label,
        "This build",
        &format!("Eidola {version}"),
    );

    probe::set_probes_enabled(false);
}

#[gpui::test]
fn a_verified_update_offers_to_install_and_restart(cx: &mut TestAppContext) {
    use eidola_app_core::updates::{UpdateCheckResult, UpdateCheckSnapshot, VerifiedRelease};
    use eidola_gui::updates::UpdatesView;

    let _guard = probes_on();
    let stores = stub_stores(cx, |c| {
        c.update_check = Some(UpdateCheckSnapshot {
            checked_at_ms: eidola_app_core::now_ms(),
            result: UpdateCheckResult::UpdateAvailable {
                release: VerifiedRelease {
                    skipped_versions: Vec::new(),
                    checkpoint: false,
                    version: "0.2.0".into(),
                    tag: "v0.2.0".into(),
                    git_commit: "0".repeat(40),
                    release_url: Some("https://example.invalid/v0.2.0".into()),
                    published_at: None,
                    ci_identity: "ci".into(),
                    rekor_log_index: 1,
                    attestants: vec![eidola_app_core::updates::ReleaseAttestant {
                        name: "Ada".into(),
                        jurisdiction: "California".into(),
                        rekor_log_index: 2,
                    }],
                    manifest_sha256: "ab".repeat(32),
                    review: None,
                    claims_accepted: false,
                },
            },
        });
    });
    let (window, _view) = open_view(cx, |window, cx| {
        cx.new(|cx| UpdatesView::new(stores, window, cx))
    });
    let entries = fresh_entries(cx, window);
    assert_probe(
        &entries,
        "updates/install",
        gpui::Role::Button,
        "Install and Restart",
    );
    assert_probe(
        &entries,
        "updates/view-release",
        gpui::Role::Button,
        "View Release…",
    );

    assert_probe(
        &entries,
        "updates/attestations",
        gpui::Role::Button,
        "Attestation details",
    );
    assert_probe(
        &entries,
        "updates/ci",
        gpui::Role::Button,
        "GitHub Actions signature",
    );
    assert!(!entries.iter().any(|(id, _)| id.starts_with("updates/ci/")));

    click_probe(cx, window, "updates/ci");
    let entries = fresh_entries(cx, window);
    assert_probe_value(
        &entries,
        "updates/ci/0",
        gpui::Role::Label,
        "Details",
        "Manifest signed by\nci",
    );
    assert_probe_value(
        &entries,
        "updates/ci/1",
        gpui::Role::Label,
        "Details",
        "Rekor #1",
    );
    assert_probe_value(
        &entries,
        "updates/ci/2",
        gpui::Role::Label,
        "Details",
        &format!("Artifact manifest SHA-256\n{}", "ab".repeat(32)),
    );
    click_probe(cx, window, "updates/ci");
    click_probe(cx, window, "updates/attestations");
    let entries = fresh_entries(cx, window);
    assert!(!entries.iter().any(|(id, _)| id.starts_with("updates/ci/")));
    assert_probe_value(
        &entries,
        "updates/attestations/1",
        gpui::Role::Label,
        "Details",
        "Ada · California\nRekor #2",
    );

    click_probe(cx, window, "updates/source");
    let entries = fresh_entries(cx, window);
    assert_probe(
        &entries,
        "updates/source/link/0",
        gpui::Role::Button,
        "View source",
    );
    // Several sections can remain open while comparing the evidence.
    assert!(entries.iter().any(|(id, _)| id == "updates/attestations/1"));
    probe::set_probes_enabled(false);
}

#[gpui::test]
fn a_rejected_update_never_links_or_installs_and_its_reason_is_selectable(cx: &mut TestAppContext) {
    use eidola_app_core::updates::{UpdateCheckResult, UpdateCheckSnapshot};
    use eidola_gui::updates::UpdatesView;
    use gpui::{Modifiers, MouseButton, VisualTestContext, point, px};

    let _guard = probes_on();
    let reason = "Untrusted [release](https://example.invalid)";
    let stores = stub_stores(cx, |c| {
        c.update_check = Some(UpdateCheckSnapshot {
            checked_at_ms: eidola_app_core::now_ms(),
            result: UpdateCheckResult::Unverifiable {
                review: None,
                version: "0.2.0".into(),
                tag: "v0.2.0".into(),
                reason: reason.into(),
            },
        });
    });
    let (window, _view) = open_view(cx, |window, cx| {
        cx.new(|cx| UpdatesView::new(stores, window, cx))
    });
    let entries = fresh_entries(cx, window);
    assert!(
        entries
            .iter()
            .any(|(id, entry)| id == "updates/security-warning" && entry.role == gpui::Role::Alert)
    );
    click_probe(cx, window, "updates/diagnostic");
    let entries = fresh_entries(cx, window);
    assert_probe_value(
        &entries,
        "updates/diagnostic/0",
        gpui::Role::Label,
        "Details",
        reason,
    );
    assert!(!entries.iter().any(|(id, _)| matches!(
        id.as_str(),
        "updates/install" | "updates/view-release" | "updates/accept-claims"
    ) || id.contains("/link/")));

    // Ordinary selection exposes the original plain text to the window's
    // copy handler. A Markdown renderer would lose the link destination.
    let bounds = entries
        .iter()
        .find(|(id, _)| id == "updates/diagnostic/0")
        .unwrap()
        .1
        .bounds;
    let from = point(bounds.left() + px(1.), bounds.center().y);
    let to = point(bounds.right() - px(1.), bounds.center().y);
    let mut vcx = VisualTestContext::from_window(window, cx);
    vcx.simulate_mouse_down(from, MouseButton::Left, Modifiers::default());
    vcx.simulate_mouse_move(to, MouseButton::Left, Modifiers::default());
    vcx.simulate_mouse_up(to, MouseButton::Left, Modifiers::default());
    vcx.run_until_parked();
    draw(cx, window);
    let selection = cx
        .update_window(window, |_, window, cx| {
            gpui_base::TextSelection::selected_text(window, cx)
        })
        .unwrap();
    assert_eq!(selection, reason);
    probe::set_probes_enabled(false);
}

#[gpui::test]
fn hash_labels_are_short_enough_to_hear(cx: &mut TestAppContext) {
    let _guard = probes_on();

    let stores = ready_stores(cx);
    let (window, view) = open_view(cx, |window, cx| {
        cx.new(|cx| RecordView::new(stores, window, cx))
    });
    view.update(cx, |v, _| {
        v.set_attestations_for_test(
            vec![stub_attestation(
                "1122334455667788112233445566778811223344556677881122334455667788",
            )],
            false,
        );
    });

    let entries = fresh_entries(cx, window);
    assert_probe(
        &entries,
        "record/attestation/0",
        gpui::Role::ListItem,
        "Attestation 11223344…",
    );

    probe::set_probes_enabled(false);
}

#[gpui::test]
fn disabled_probes_record_nothing(cx: &mut TestAppContext) {
    let _guard = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    probe::set_probes_enabled(false);

    let stores = ready_stores(cx);
    let (window, _view) = open_view(cx, |window, cx| {
        cx.new(|cx| SpaceView::new(stores, None, WindowInput::new(cx), window, cx))
    });
    // Window ids restart per TestAppContext, so an earlier (enabled) test in
    // this process may have recorded under the same id — clear first, then
    // prove a disabled draw records nothing.
    probe::clear_window(window.window_id().as_u64());
    draw(cx, window);

    let entries = probe::window_entries(window.window_id().as_u64());
    assert!(
        entries.is_empty(),
        "probes disabled must record nothing, got {:?}",
        entries.iter().map(|(n, _)| n).collect::<Vec<_>>()
    );
}

// ---------------------------------------------------------------------------
// Helpers (mirroring tests/behavior.rs)
// ---------------------------------------------------------------------------

/// Clear → redraw → read: the same staleness dance the driver's `elements`
/// command performs.
fn fresh_names(cx: &mut TestAppContext, window: AnyWindowHandle) -> Vec<String> {
    probe::clear_window(window.window_id().as_u64());
    draw(cx, window);
    probe::window_entries(window.window_id().as_u64())
        .into_iter()
        .map(|(n, _)| n)
        .collect()
}

/// Like [`fresh_names`], but keeping each recorded entry so a test can assert
/// the **role** and **label** a probe applied — not merely that it exists.
///
/// The registry enumerates the probed nodes with their roles, names and
/// **values**. It says nothing of tree *shape*, node parentage, or the aria
/// attributes that don't pass through `.probe()` / `.probe_value()` —
/// `aria_position_in_set`, `aria_size_of_set`, `aria_selected`. A test of those
/// reads the accessibility tree itself (`tests/support/a11y.rs`).
fn fresh_entries(
    cx: &mut TestAppContext,
    window: AnyWindowHandle,
) -> Vec<(String, probe::ProbeEntry)> {
    probe::clear_window(window.window_id().as_u64());
    draw(cx, window);
    probe::window_entries(window.window_id().as_u64())
}

/// Assert that `name` was recorded with the given role and label.
#[track_caller]
fn assert_probe(
    entries: &[(String, probe::ProbeEntry)],
    name: &str,
    role: gpui::Role,
    label: &str,
) {
    let Some((_, entry)) = entries.iter().find(|(n, _)| n == name) else {
        let names: Vec<&String> = entries.iter().map(|(n, _)| n).collect();
        panic!("probe {name:?} missing; recorded: {names:?}");
    };
    assert_eq!(entry.role, role, "probe {name:?} role");
    assert_eq!(entry.label.as_ref(), label, "probe {name:?} label");
}

/// Assert role, label **and** accessible value — the content channel wave C
/// added (`aria_value`). A `None` value here means the call site used the plain
/// `probe`, i.e. the content never reaches assistive technology.
#[track_caller]
fn assert_probe_value(
    entries: &[(String, probe::ProbeEntry)],
    name: &str,
    role: gpui::Role,
    label: &str,
    value: &str,
) {
    assert_probe(entries, name, role, label);
    let (_, entry) = entries.iter().find(|(n, _)| n == name).unwrap();
    assert_eq!(
        entry.value.as_ref().map(|v| v.as_ref()),
        Some(value),
        "probe {name:?} value"
    );
}

/// Force a frame on a test window. `window.refresh()` marks it dirty; the
/// parked dispatcher then runs the scheduled draw.
fn draw(cx: &mut TestAppContext, window: AnyWindowHandle) {
    cx.update_window(window, |_, window, _| window.refresh())
        .unwrap();
    cx.run_until_parked();
}

fn probe_config_state() -> ConfigState {
    ConfigState {
        default_template: "00000000-0000-7000-8000-000000000010".into(),
        has_account: true,
        has_account_secret: true,
        account_id: Some("00000000-0000-7000-8000-000000000111".into()),
        account_secret: Some("probe-account-secret".into()),
        domain_separator: "ACT-v1:eidola:inference:production:2026-03-05".into(),
        appearance: eidola_app_core::config::AppearanceSetting::System,
        time_of_day_tint: eidola_app_core::config::TimeOfDayTint::On,
        light_character: eidola_app_core::config::LightCharacter::Neutral,
        font_scale: 1.0,
        language: None,
    }
}

fn probe_eidola_trust() -> eidola_app_core::EidolaTrust {
    eidola_app_core::EidolaTrust {
        base_url: "https://eidola.example/v1".into(),
        base_url_pin: "https://eidola.example/v1".into(),
        base_url_is_override: false,
        trusted_measurements: Vec::new(),
        trusted_measurements_are_override: false,
        pinned_measurement: eidola_app_core::LaunchIdentity::SevSnp {
            measurement: "112233445566778811223344556677881122334455667788112233445566778811223344556677881122334455667788".into(),
            host_data: "aabbccddeeff00112233445566778899aabbccddeeff00112233445566778899".into(),
            guest_policy: "0x30133".into(),
        },
        has_hardware_root_ca: false,
        hardware_root_ca_pem: None,
        has_hardware_intermediate_ca: false,
        hardware_intermediate_ca_pem: None,
    }
}

fn ready_stores(cx: &mut TestAppContext) -> Stores {
    stub_stores(cx, |s| {
        s.config_state = Some(probe_config_state());
        s.eidola_trust = Some(probe_eidola_trust());
        s.balances = Some(BalancesResult {
            available: 4_200_000,
            pools: Vec::new(),
            terms_outstanding: Vec::new(),
            terms_upcoming: Vec::new(),
        });
        s.models = vec![
            ModelInfo {
                id: "gemma4-31b".into(),
                sha256: None,
                tags: Vec::new(),
                context_length: 131_072,
                max_output_tokens: None,
                output_budget_class: None,
                capabilities: ModelCapabilities::default(),
                prompt_tiers: Vec::new(),
                prompt_credits_per_token: 0.53,
                completion_credits_per_token: 1.5,
                request_credits: None,
                availability: eidola_app_core::ModelAvailability::Available,
                architecture: None,
            },
            ModelInfo {
                id: "kimi-k2-6".into(),
                sha256: None,
                tags: Vec::new(),
                context_length: 262_144,
                max_output_tokens: None,
                output_budget_class: None,
                capabilities: ModelCapabilities::default(),
                prompt_tiers: Vec::new(),
                prompt_credits_per_token: 3.0,
                completion_credits_per_token: 9.0,
                request_credits: None,
                availability: eidola_app_core::ModelAvailability::Available,
                architecture: None,
            },
            ModelInfo {
                id: "qwen3-coder-watt".into(),
                sha256: None,
                tags: Vec::new(),
                context_length: 131_072,
                max_output_tokens: None,
                output_budget_class: None,
                capabilities: ModelCapabilities::default(),
                prompt_tiers: Vec::new(),
                prompt_credits_per_token: 1.05,
                completion_credits_per_token: 5.25,
                request_credits: None,
                availability: eidola_app_core::ModelAvailability::Available,
                architecture: None,
            },
        ];
        s.prices = vec![
            PriceInfo {
                id: "price_month".into(),
                product_name: "Monthly".into(),
                product_description: Some("Recurring top-up".into()),
                amount_display: "$10".into(),
                recurrence: "/month".into(),
                amount: Some(eidola_app_core::PriceAmount {
                    minor_units: 1000,
                    currency: "USD".into(),
                }),
                cadence: eidola_app_core::PriceCadence::Every {
                    interval: "month".into(),
                    count: 1,
                },
                credits: 10_000_000,
            },
            PriceInfo {
                id: "price_once".into(),
                product_name: "One-time".into(),
                product_description: None,
                amount_display: "$5".into(),
                recurrence: "".into(),
                amount: Some(eidola_app_core::PriceAmount {
                    minor_units: 500,
                    currency: "USD".into(),
                }),
                cadence: eidola_app_core::PriceCadence::OneTime,
                credits: 5_000_000,
            },
        ];
    })
}

fn space_info(id: &str, title: Option<&str>) -> eidola_app_core::SpaceInfo {
    let ts = eidola_app_core::now_ms();
    eidola_app_core::SpaceInfo {
        id: id.into(),
        title: title.map(String::from),
        snippet: None,
        created_at: ts,
        last_activity_at: ts,
        message_count: 4,
        archived_at: None,
        parent: None,
    }
}

/// A listing row for a conversation an agent opened from another one.
fn delegated_space_info(
    id: &str,
    title: &str,
    parent_id: &str,
    parent_title: Option<&str>,
) -> eidola_app_core::SpaceInfo {
    eidola_app_core::SpaceInfo {
        parent: Some(eidola_app_core::SpaceParent {
            space_id: parent_id.into(),
            title: parent_title.map(String::from),
        }),
        ..space_info(id, Some(title))
    }
}

fn open_view<V: gpui::Render + 'static>(
    cx: &mut TestAppContext,
    build: impl FnOnce(&mut gpui::Window, &mut gpui::App) -> Entity<V>,
) -> (AnyWindowHandle, Entity<V>) {
    cx.update(|cx| {
        gpui_component::init(cx);
        eidola_gui::theme::install(cx);
        eidola_gui::install_host_services(cx);
    });
    let mut inner: Option<Entity<V>> = None;
    // The size a default window takes on the test display.
    let window = cx.open_window(
        gpui::size(gpui::px(1536.), gpui::px(1080.)),
        |window, cx| {
            let view = build(window, cx);
            inner = Some(view.clone());
            Root::new(view, window, cx)
        },
    );
    let handle: AnyWindowHandle = window.into();
    {
        // The probe registry is a process-global keyed by numeric window id
        // (`probe::REGISTRY`), and fresh `TestAppContext`s recycle those ids —
        // so a *previous* probe test's window may have left entries under this
        // id (e.g. the ⌥-revealed `space/composer/post-quiet` recorded by
        // `space_composer_alt_reveals_post_quiet_probe`). Drop them here so each
        // test's window starts clean and `window_entries` reflects only what
        // *this* scene renders — otherwise a scene asserting an affordance is
        // *absent* could inherit it from an earlier test, a leak that surfaces
        // only under a particular test-scheduling order (green on macOS locally,
        // red on Linux CI). Every test draws (directly or via `fresh_names`)
        // before reading, so this window's real probes are re-recorded after.
        probe::clear_window(handle.window_id().as_u64());
    }
    (handle, inner.expect("build closure produced a view"))
}

#[gpui::test]
fn space_probes_record_composer_and_band(cx: &mut TestAppContext) {
    let _guard = probes_on();

    let stores = ready_stores(cx);
    let (window, view) = open_view(cx, |window, cx| {
        cx.new(|cx| SpaceView::new(stores, None, WindowInput::new(cx), window, cx))
    });
    // Seed a post with a committed reply (a1 → a2) so a1's band carries the
    // fork "+" (a leaf has no "+" — its tail draft is the reply affordance). The
    // blank space's active root draft provides the floating composer probe.
    let space = view.read_with(cx, |v, _| v.space().clone());
    let mut a2 = probe_post("a2", "a committed reply");
    a2.parent_action_id = Some("a1".into());
    cx.update(|cx| {
        space.update(cx, |s, cx| {
            s.set_post_tree_for_test(vec![probe_post("a1", "a seeded root post"), a2], cx)
        });
    });
    // Give the active draft content so the action gutter's Post verb reveals.
    let editor = view
        .read_with(cx, |v, _| v.composer_state_for_test())
        .expect("blank space opens with the composer");
    cx.update(|cx| {
        editor.update(cx, |e, cx| e.set_value("a draft".to_string(), cx));
    });
    draw(cx, window);

    let entries = probe::window_entries(window.window_id().as_u64());
    let names: Vec<&str> = entries.iter().map(|(n, _)| n.as_str()).collect();
    assert!(
        names.contains(&"space/composer"),
        "composer probe missing; recorded: {names:?}"
    );
    assert!(
        names.contains(&"space/band/add"),
        "band reply affordance probe missing; recorded: {names:?}"
    );
    // The action gutter: Post (the composer's one CTA — the model picker and
    // request panel are gone; who answers is Participants configuration).
    assert!(
        names.contains(&"space/composer/post"),
        "Post affordance probe missing; recorded: {names:?}"
    );
    assert!(
        !names.contains(&"space/composer/post-quiet"),
        "Post quietly is ⌥-revealed only; recorded: {names:?}"
    );
    assert!(
        !names
            .iter()
            .any(|n| n.starts_with("space/request-panel") || *n == "space/composer/model"),
        "the retired model picker must record no probes; recorded: {names:?}"
    );
    // The floating composer's separator doubles as its resize handle (this
    // scene's root draft floats off-path over the seeded branch).
    assert!(
        names.contains(&"space/composer/resize"),
        "floating composer resize-handle probe missing; recorded: {names:?}"
    );
    // The minimap is a navigable table of contents: a labelled Group of
    // per-node Buttons.
    assert!(
        names.contains(&"space/minimap"),
        "minimap group probe missing; recorded: {names:?}"
    );
    let map = entries.iter().find(|(n, _)| n == "space/minimap").unwrap();
    assert_eq!(map.1.label.as_ref(), "Conversation map");
    assert!(
        names.iter().any(|n| n.starts_with("space/minimap/cell/")),
        "minimap column probes missing; recorded: {names:?}"
    );

    let composer = &entries
        .iter()
        .find(|(n, _)| n == "space/composer")
        .unwrap()
        .1;
    assert_eq!(format!("{:?}", composer.role), "MultilineTextInput");
    assert_eq!(composer.label.as_ref(), "Message composer");

    probe::set_probes_enabled(false);
}

/// Task 28: the post context menu is a menu in the a11y tree, and every row
/// it offers is a probed, driver-clickable `MenuItem`.
#[gpui::test]
fn space_context_menu_probes_its_rows(cx: &mut TestAppContext) {
    let _guard = probes_on();

    let stores = ready_stores(cx);
    let (window, view) = open_view(cx, |window, cx| {
        cx.new(|cx| {
            SpaceView::new(
                stores,
                Some("demo".into()),
                WindowInput::new(cx),
                window,
                cx,
            )
        })
    });
    let space = view.read_with(cx, |v, _| v.space().clone());
    cx.update(|cx| {
        space.update(cx, |s, cx| {
            s.set_post_tree_for_test(vec![probe_post("a1", "the quick brown fox")], cx)
        });
    });
    draw(cx, window);

    // Open the menu over the post with its whole body selected, so it offers
    // the read-only set in full.
    cx.update_window(window, |_, window, cx| {
        view.update(cx, |v, cx| {
            let len = v
                .post_body_editor_for_test("a1")
                .map(|e| e.read(cx).value().len())
                .unwrap_or(0);
            v.select_in_post_for_test("a1", 0..len, cx);
            v.open_context_menu_for_test("a1", window, cx);
        });
    })
    .unwrap();
    cx.run_until_parked();

    let entries = fresh_entries(cx, window);
    assert_probe(
        &entries,
        "space/context-menu",
        gpui::Role::Menu,
        "Post menu",
    );
    for (slug, label) in [
        ("copy", "Copy"),
        ("quote", "Quote"),
        ("quote-in-reply", "Quote in Reply"),
        ("select-all", "Select All"),
    ] {
        assert_probe(
            &entries,
            &format!("space/context-menu/{slug}"),
            gpui::Role::MenuItem,
            label,
        );
    }

    probe::set_probes_enabled(false);
}

/// Task 29: while a turn waits for its **engine** to warm, the streaming leaf
/// leads with "Loading model…" — the same quiet line, in the same slot, as
/// "Thinking…". It is a readout (`Role::Label`), not a control, and it is
/// keyed on the *correlation*, not on "some model somewhere is loading": the
/// responding participant's effective model must be the one warming.
#[gpui::test]
fn space_streaming_turn_reads_loading_model_while_its_engine_warms(cx: &mut TestAppContext) {
    let _guard = probes_on();

    let warming = |status: eidola_app_core::LocalModelStatus| eidola_app_core::LocalModelsState {
        engine_path: Some("/opt/eidola/llama-server".into()),
        folders: Vec::new(),
        models: vec![eidola_app_core::LocalModelInfo {
            id: "gemma-4-E4B_q4_0-it@local".into(),
            slug: "gemma-4-E4B_q4_0-it".into(),
            display_name: "Gemma 4 E4B".into(),
            file_name: "gemma-4-E4B_q4_0-it.gguf".into(),
            size_bytes: Some(5_154_939_136),
            source_url: None,
            status,
            last_error: None,
            failure: None,
            on_disk: true,
            spec: None,
            origin: eidola_app_core::LocalModelOrigin::Managed,
            path: None,
            sha256: None,
            integrity: Some(eidola_app_core::LocalModelIntegrity::Intact),
        }],
    };
    let scene = |cx: &mut TestAppContext, status: eidola_app_core::LocalModelStatus| {
        let stores = stub_stores(cx, |s| {
            s.config_state = Some(probe_config_state());
            s.local_models = Some(warming(status));
            let (space_id, mut people) = probe_participants();
            // The responding agent runs the engine-served model above.
            if let Some(agent) = people
                .iter_mut()
                .find(|p| p.kind == eidola_app_core::ParticipantKind::Agent)
            {
                agent.model_ref = Some("gemma-4-E4B_q4_0-it@local".into());
            }
            s.participants = Some((space_id, people));
        });
        let (window, view) = open_view(cx, |window, cx| {
            cx.new(|cx| {
                SpaceView::new(
                    stores,
                    Some("demo".into()),
                    WindowInput::new(cx),
                    window,
                    cx,
                )
            })
        });
        let space = view.read_with(cx, |v, _| v.space().clone());
        cx.update(|cx| {
            space.update(cx, |s, cx| {
                s.set_post_tree_for_test(vec![probe_post("a1", "a seeded root post")], cx);
                s.push_streaming_turn_for_test(
                    Some("agent-1".into()),
                    Some("a1".into()),
                    Default::default(),
                    cx,
                );
            });
        });
        window
    };

    let window = scene(cx, eidola_app_core::LocalModelStatus::Loading);
    let entries = fresh_entries(cx, window);
    assert_probe(
        &entries,
        "space/streaming/1/loading",
        gpui::Role::Label,
        "Loading model…",
    );

    // Once the engine is serving, the readout is gone — the silence is the
    // model thinking, and saying otherwise would be a lie.
    let window = scene(
        cx,
        eidola_app_core::LocalModelStatus::Loaded {
            port: 51_432,
            context_tokens: 8192,
            pinned: false,
        },
    );
    let names = fresh_names(cx, window);
    assert!(
        !names.iter().any(|n| n.ends_with("/loading")),
        "a loaded engine must show no loading readout; recorded: {names:?}"
    );

    probe::set_probes_enabled(false);
}

#[gpui::test]
fn space_composer_alt_reveals_post_quiet_probe(cx: &mut TestAppContext) {
    // Holding ⌥ reveals the quiet verb (post without notifying anyone) beside
    // Post — the "Option reveals power" expansion, now model-free.
    let _guard = probes_on();

    let stores = ready_stores(cx);
    let (window, _view) = open_view(cx, |window, cx| {
        let wi = WindowInput::new(cx);
        wi.update(cx, |w, cx| w.set_alt_for_test(true, cx));
        cx.new(|cx| SpaceView::new(stores, None, wi, window, cx))
    });
    draw(cx, window);

    let names = fresh_names(cx, window);
    assert!(
        names.contains(&"space/composer/post".to_string()),
        "Post probe missing under ⌥; recorded: {names:?}"
    );
    assert!(
        names.contains(&"space/composer/post-quiet".to_string()),
        "⌥ must reveal Post quietly; recorded: {names:?}"
    );
    // This scene's blank-space composer is docked (page geometry, not a
    // floating pane), so it offers no resize handle.
    assert!(
        !names.contains(&"space/composer/resize".to_string()),
        "a docked composer must offer no resize handle; recorded: {names:?}"
    );

    probe::set_probes_enabled(false);
}

#[gpui::test]
fn space_error_notice_exposes_recovery_probes(cx: &mut TestAppContext) {
    // After a failed ask, the recovery notice exposes its three affordances
    // (Retry / Copy / Dismiss) as probes — the driver click targets and the
    // AccessKit annotations.
    let _guard = probes_on();

    let stores = ready_stores(cx);
    let (window, view) = open_view(cx, |window, cx| {
        cx.new(|cx| SpaceView::new(stores, None, WindowInput::new(cx), window, cx))
    });

    // Seed a saved user post, then drive one turn's failure (which records
    // the failed turn — who was asked, about what — so Retry renders alongside
    // Copy / Dismiss).
    let space = view.read_with(cx, |v, _| v.space().clone());
    cx.update(|cx| {
        space.update(cx, |s, cx| {
            s.set_post_tree_for_test(vec![probe_post("a1", "Hello, what is your name?")], cx)
        });
        space.update(cx, |s, cx| {
            s.apply_turn_failure_for_test(
                "agent-1",
                "a1",
                eidola_app_core::error::AppError::Network {
                    message: "dns error".into(),
                },
                cx,
            )
        });
    });
    draw(cx, window);

    let entries = probe::window_entries(window.window_id().as_u64());
    let names: Vec<&str> = entries.iter().map(|(n, _)| n.as_str()).collect();
    for expected in [
        "space/error/dismiss",
        "space/error/copy",
        "space/error/retry",
    ] {
        assert!(
            names.contains(&expected),
            "{expected} probe missing; recorded: {names:?}"
        );
    }

    probe::set_probes_enabled(false);
}

fn probe_post(action_id: &str, text: &str) -> PostNode {
    PostNode {
        action_id: action_id.into(),
        item_id: format!("item-{action_id}"),
        parent_action_id: None,
        participant: PostParticipant {
            kind: eidola_app_core::ParticipantKind::Human,
            label: "user".into(),
        },
        action_type: eidola_app_core::ActionType::UserInput,
        generation: 0,
        generation_count: 1,
        is_current: true,
        model: None,
        credits_consumed: None,
        relation: None,
        depth: 0,
        is_branch: false,
        blocks: vec![PostBlock {
            id: String::new(),
            block_type: "text".into(),
            text: Some(text.into()),
            tool_name: None,
            tool_call_id: None,
            data: None,
        }],
        references: Vec::new(),
        created_at: 0,
        truncated: false,
        continuable: false,
    }
}

#[gpui::test]
fn onboarding_probes_record_ctas_and_inputs(cx: &mut TestAppContext) {
    let _guard = probes_on();

    let stores = ready_stores(cx);
    let (window, view) = open_view(cx, |window, cx| {
        cx.new(|cx| OnboardingView::new(stores, window, cx))
    });
    draw(cx, window);

    // The first slide's call-to-action is probed for AT + the driver.
    let entries = probe::window_entries(window.window_id().as_u64());
    let names: Vec<&str> = entries.iter().map(|(n, _)| n.as_str()).collect();
    assert!(
        names.contains(&"onboarding/cta/pause"),
        "first-slide CTA probe missing; recorded: {names:?}"
    );

    // Walk to the existing-account branch, which reveals the credential inputs
    // and the verify CTA.
    view.update(cx, |v, cx| {
        v.reveal(Slide::Pause, Slide::Tool, cx);
        v.reveal(Slide::Tool, Slide::Control, cx);
        v.reveal(Slide::Control, Slide::Responsibility, cx);
        v.reveal(Slide::Responsibility, Slide::GetStarted, cx);
        v.reveal(Slide::GetStarted, Slide::ExistingAccount, cx);
    });
    draw(cx, window);

    let entries = probe::window_entries(window.window_id().as_u64());
    let names: Vec<&str> = entries.iter().map(|(n, _)| n.as_str()).collect();
    for expected in [
        "onboarding/input/account-id",
        "onboarding/input/account-secret",
        "onboarding/cta/verify",
    ] {
        assert!(
            names.contains(&expected),
            "existing-account probe {expected:?} missing; recorded: {names:?}"
        );
    }
    // Every revealed slide past the first carries a "back" affordance (the
    // visible up-arrow alternative to the scroll-back gesture); the first slide
    // (index 0) does not.
    assert!(
        names.iter().any(|n| n.starts_with("onboarding/back/")),
        "back-arrow probe missing on a non-first slide; recorded: {names:?}"
    );
    assert!(
        !names.contains(&"onboarding/back/0"),
        "the first slide must not carry a back arrow; recorded: {names:?}"
    );

    // Re-choose the new-account branch: the create slide carries the required
    // agreement checkbox and the (checkbox-gated) create CTA.
    view.update(cx, |v, cx| {
        v.reveal(Slide::GetStarted, Slide::CreateAccount, cx);
    });
    draw(cx, window);

    let entries = probe::window_entries(window.window_id().as_u64());
    let names: Vec<&str> = entries.iter().map(|(n, _)| n.as_str()).collect();
    for expected in ["onboarding/agree", "onboarding/cta/create"] {
        assert!(
            names.contains(&expected),
            "create-account probe {expected:?} missing; recorded: {names:?}"
        );
    }
    // The Control slide's repository link is scoped per-label (the former
    // shared `onboarding/link` name collided across every link).
    assert!(
        names
            .iter()
            .any(|n| n.starts_with("onboarding/link/") && n.contains("repository")),
        "scoped repository link probe missing; recorded: {names:?}"
    );

    // Walk to the Purchase slide (via the existing-account branch) and assert
    // the shared plans component annotates each row under the onboarding scope.
    view.update(cx, |v, cx| {
        v.reveal(Slide::GetStarted, Slide::ExistingAccount, cx);
        v.reveal(Slide::ExistingAccount, Slide::Purchase, cx);
    });
    draw(cx, window);

    let entries = probe::window_entries(window.window_id().as_u64());
    let names: Vec<&str> = entries.iter().map(|(n, _)| n.as_str()).collect();
    assert!(
        names.contains(&"onboarding/plans"),
        "onboarding plans listbox probe missing; recorded: {names:?}"
    );
    assert!(
        names.contains(&"onboarding/plan/0"),
        "onboarding plan-row probe missing; recorded: {names:?}"
    );
}

#[gpui::test]
fn onboarding_consent_slide_links_the_documents_it_will_submit(cx: &mut TestAppContext) {
    // The consent slide's links are the *server's* current snapshot, not
    // constants: creation submits exactly those `(document, sha256)` pairs, so
    // a link that named a different document than the one being agreed to
    // would be the whole defect. The probe name comes from the document key
    // (stable), the label carries the version (which moves).
    let _guard = probes_on();

    let stores = ready_stores(cx);
    stores.account.update(cx, |s, cx| {
        s.set_terms_for_test(
            eidola_app_core::EIDOLA_BACKEND_ID,
            eidola_gui::loadable::Loadable::loaded(vec![eidola_app_core::TermsDocument {
                document: "privacy_policy".into(),
                version: 7,
                url: "https://example.invalid/privacy/".into(),
                sha256: "b".repeat(64),
            }]),
            cx,
        );
    });
    let (window, view) = open_view(cx, |window, cx| {
        cx.new(|cx| OnboardingView::new(stores, window, cx))
    });
    view.update(cx, |v, cx| {
        v.reveal(Slide::Pause, Slide::Tool, cx);
        v.reveal(Slide::Tool, Slide::Control, cx);
        v.reveal(Slide::Control, Slide::Responsibility, cx);
        v.reveal(Slide::Responsibility, Slide::GetStarted, cx);
        v.reveal(Slide::GetStarted, Slide::CreateAccount, cx);
    });
    draw(cx, window);

    let entries = probe::window_entries(window.window_id().as_u64());
    let link = entries
        .iter()
        .find(|(n, _)| n == "onboarding/link/privacy-policy")
        .unwrap_or_else(|| {
            let names: Vec<&str> = entries.iter().map(|(n, _)| n.as_str()).collect();
            panic!("the required document's link probe is missing; recorded: {names:?}")
        });
    assert!(
        link.1.label.contains("Privacy Policy") && link.1.label.contains("version 7"),
        "the link must name the exact version acceptance will be recorded for; got {:?}",
        link.1.label
    );
}

/// **The consent surface speaks the reader's language — labels included.**
///
/// This is the one screen in the app where somebody affirms something, and the
/// accessible name *is* the localized string: an English literal beside a
/// translated accessor is invisible in English and audible everywhere else.
/// So the locale is switched with nothing re-emitted and the recorded labels
/// are read again.
///
/// The two document titles deliberately do **not** move: they are the published
/// names of the texts being agreed to, and the name a reader will find at the
/// other end of the link. Only the sentence around them localizes.
#[gpui::test]
fn the_consent_surface_speaks_the_readers_language(cx: &mut TestAppContext) {
    let _guard = probes_on();

    let stores = ready_stores(cx);
    stores.account.update(cx, |s, cx| {
        s.set_terms_for_test(
            eidola_app_core::EIDOLA_BACKEND_ID,
            eidola_gui::loadable::Loadable::loaded(vec![eidola_app_core::TermsDocument {
                document: "privacy_policy".into(),
                version: 7,
                url: "https://example.invalid/privacy/".into(),
                sha256: "b".repeat(64),
            }]),
            cx,
        );
    });
    let (window, view) = open_view(cx, |window, cx| {
        cx.new(|cx| OnboardingView::new(stores, window, cx))
    });
    view.update(cx, |v, cx| {
        v.reveal(Slide::Pause, Slide::Tool, cx);
        v.reveal(Slide::Tool, Slide::Control, cx);
        v.reveal(Slide::Control, Slide::Responsibility, cx);
        v.reveal(Slide::Responsibility, Slide::GetStarted, cx);
        v.reveal(Slide::GetStarted, Slide::CreateAccount, cx);
    });

    for (tag, consent, create, document) in [
        (
            "en",
            "I agree to the Terms of Service and Privacy Policy.",
            "Create a new account.",
            "Privacy Policy (version 7)",
        ),
        (
            "fr",
            "J’accepte les Terms of Service et la Privacy Policy.",
            "Créer un nouveau compte.",
            "Privacy Policy (version 7)",
        ),
        (
            "zh-Hant",
            "我同意 Terms of Service 與 Privacy Policy。",
            "建立一個新帳戶。",
            "Privacy Policy（版本 7）",
        ),
        (
            "en",
            "I agree to the Terms of Service and Privacy Policy.",
            "Create a new account.",
            "Privacy Policy (version 7)",
        ),
    ] {
        cx.update(|cx| eidola_gui::i18n::apply(tag, cx));
        let entries = fresh_entries(cx, window);
        assert_probe(&entries, "onboarding/agree", gpui::Role::CheckBox, consent);
        assert_probe(
            &entries,
            "onboarding/cta/create",
            gpui::Role::Button,
            create,
        );
        assert_probe(
            &entries,
            "onboarding/link/privacy-policy",
            gpui::Role::Link,
            document,
        );
    }
}

/// **A localized slide localizes the shared component inside it.**
///
/// The Purchase slide's payment choices come from `plans::plan_rows`, which
/// used to hard-code its list name, its in-flight price line and both expiry
/// disclosures — so a reader who had just read four French slides met English
/// where the money is. The rows now take the locale their host names, read
/// again after a switch with nothing re-emitted.
#[gpui::test]
fn the_purchase_slides_plans_speak_the_readers_language(cx: &mut TestAppContext) {
    let _guard = probes_on();

    let stores = ready_stores(cx);
    let (window, view) = open_view(cx, |window, cx| {
        cx.new(|cx| OnboardingView::new(stores, window, cx))
    });
    view.update(cx, |v, cx| {
        v.reveal(Slide::Pause, Slide::Tool, cx);
        v.reveal(Slide::Tool, Slide::Control, cx);
        v.reveal(Slide::Control, Slide::Responsibility, cx);
        v.reveal(Slide::Responsibility, Slide::GetStarted, cx);
        v.reveal(Slide::GetStarted, Slide::ExistingAccount, cx);
        v.reveal(Slide::ExistingAccount, Slide::Purchase, cx);
    });

    // Each row: the list's name, the recurring row's own name (the cadence,
    // which app-core hands over as data and this layer words) and subline, and
    // the one-time row's subline.
    for (tag, list, recurring_name, recurring, one_time) in [
        (
            "en",
            "Available plans",
            "Monthly — $10/month",
            "10,000,000 credits, expire at the end of each billing period — Recurring top-up",
            "5,000,000 credits, expire one year after purchase",
        ),
        (
            "fr",
            "Formules disponibles",
            "Monthly — $10/mois",
            "10\u{a0}000\u{a0}000 crédits, expirent à la fin de chaque période de facturation — Recurring \
             top-up",
            "5\u{a0}000\u{a0}000 crédits, expirent un an après l’achat",
        ),
        (
            "zh-Hans",
            "可选方案",
            "Monthly — $10/月",
            "10,000,000 点额度，在每个计费周期结束时过期——Recurring top-up",
            "5,000,000 点额度，自购买之日起一年后过期",
        ),
        (
            "en",
            "Available plans",
            "Monthly — $10/month",
            "10,000,000 credits, expire at the end of each billing period — Recurring top-up",
            "5,000,000 credits, expire one year after purchase",
        ),
    ] {
        cx.update(|cx| eidola_gui::i18n::apply(tag, cx));
        let entries = fresh_entries(cx, window);
        assert_probe(&entries, "onboarding/plans", gpui::Role::ListBox, list);
        // The rows are ordered as the fixture lists them: the recurring plan,
        // then the one-time top-up.
        assert_probe_value(
            &entries,
            "onboarding/plan/0",
            gpui::Role::ListBoxOption,
            recurring_name,
            recurring,
        );
        assert_probe_value(
            &entries,
            "onboarding/plan/1",
            gpui::Role::ListBoxOption,
            // A one-time price has no cadence to say, so its line is the
            // amount alone — the same in every locale.
            "One-time — $5",
            one_time,
        );
    }
}

/// **The cadence is data across the boundary and words on this side.**
///
/// `PriceInfo::recurrence` is English composed in app-core (`/month`), so every
/// recurring row ended in English inside a fully localized slide. The typed
/// `PriceCadence` crosses instead and this layer words it — including a free
/// price, whose amount app-core spells as the word "free", and a cadence this
/// build has never seen, which still has to say something.
#[gpui::test]
fn the_plan_cadence_and_the_free_price_speak_the_readers_language(cx: &mut TestAppContext) {
    let _guard = probes_on();

    let stores = stub_stores(cx, |s| {
        s.config_state = Some(probe_config_state());
        s.prices = vec![
            eidola_app_core::PriceInfo {
                id: "price_quarterly".into(),
                product_name: "Quarterly".into(),
                product_description: None,
                amount_display: "27.00 USD".into(),
                recurrence: "/3xmonth".into(),
                credits: 30_000_000,
                amount: Some(eidola_app_core::PriceAmount {
                    minor_units: 2_700,
                    currency: "USD".into(),
                }),
                cadence: eidola_app_core::PriceCadence::Every {
                    interval: "month".into(),
                    count: 3,
                },
            },
            eidola_app_core::PriceInfo {
                id: "price_free".into(),
                product_name: "Sampler".into(),
                product_description: None,
                // What app-core spells for a price with no amount.
                amount_display: "free".into(),
                recurrence: String::new(),
                credits: 1_000,
                amount: None,
                cadence: eidola_app_core::PriceCadence::OneTime,
            },
            eidola_app_core::PriceInfo {
                id: "price_odd".into(),
                product_name: "Fortnightly".into(),
                product_description: None,
                amount_display: "4.00 USD".into(),
                recurrence: "/fortnight".into(),
                credits: 4_000,
                // An interval name this build has never heard of: the reader is
                // still owed a cadence, so the catch-all says it with the
                // upstream's own word.
                amount: Some(eidola_app_core::PriceAmount {
                    minor_units: 400,
                    currency: "USD".into(),
                }),
                cadence: eidola_app_core::PriceCadence::Every {
                    interval: "fortnight".into(),
                    count: 1,
                },
            },
        ];
    });
    let (window, view) = open_view(cx, |window, cx| {
        cx.new(|cx| OnboardingView::new(stores, window, cx))
    });
    view.update(cx, |v, cx| {
        v.reveal(Slide::Pause, Slide::Tool, cx);
        v.reveal(Slide::Tool, Slide::Control, cx);
        v.reveal(Slide::Control, Slide::Responsibility, cx);
        v.reveal(Slide::Responsibility, Slide::GetStarted, cx);
        v.reveal(Slide::GetStarted, Slide::ExistingAccount, cx);
        v.reveal(Slide::ExistingAccount, Slide::Purchase, cx);
    });

    for (tag, quarterly, free, odd) in [
        (
            "en",
            "Quarterly — 27.00 USD every 3 months",
            "Sampler — Free",
            "Fortnightly — 4.00 USD/fortnight",
        ),
        (
            "fr",
            "Quarterly — 27.00 USD tous les 3 mois",
            "Sampler — Gratuit",
            "Fortnightly — 4.00 USD/fortnight",
        ),
        (
            "zh-Hans",
            "Quarterly — 每 3 个月 27.00 USD",
            "Sampler — 免费",
            "Fortnightly — 4.00 USD/fortnight",
        ),
        (
            "en",
            "Quarterly — 27.00 USD every 3 months",
            "Sampler — Free",
            "Fortnightly — 4.00 USD/fortnight",
        ),
    ] {
        cx.update(|cx| eidola_gui::i18n::apply(tag, cx));
        let entries = fresh_entries(cx, window);
        for (name, expected) in [
            ("onboarding/plan/0", quarterly),
            ("onboarding/plan/1", free),
            ("onboarding/plan/2", odd),
        ] {
            let (_, entry) = entries
                .iter()
                .find(|(n, _)| n == name)
                .unwrap_or_else(|| panic!("{name} missing"));
            assert_eq!(
                entry.label.as_ref(),
                expected,
                "{tag}: {name} must say what it costs and how often"
            );
        }
    }
}

/// **One credit is one credit, and a request in flight says so.**
///
/// The credits line used to be a number with `" credits, "` and an expiry
/// clause appended, which reads "1 credits" and cannot inflect in any other
/// language; it is one sentence per plan kind now, agreeing with the count.
/// The pending price line is the other string the shared component used to
/// hard-code.
#[gpui::test]
fn a_single_credit_reads_as_one_and_a_pending_plan_says_it_is_opening(cx: &mut TestAppContext) {
    let _guard = probes_on();

    let stores = stub_stores(cx, |s| {
        s.config_state = Some(probe_config_state());
        s.prices = vec![
            eidola_app_core::PriceInfo {
                id: "price_one".into(),
                product_name: "A single credit".into(),
                product_description: None,
                amount_display: "$0.01".into(),
                recurrence: String::new(),
                amount: Some(eidola_app_core::PriceAmount {
                    minor_units: 1,
                    currency: "USD".into(),
                }),
                cadence: eidola_app_core::PriceCadence::OneTime,
                credits: 1,
            },
            eidola_app_core::PriceInfo {
                id: "price_many".into(),
                product_name: "Many".into(),
                product_description: None,
                amount_display: "$5".into(),
                recurrence: String::new(),
                amount: Some(eidola_app_core::PriceAmount {
                    minor_units: 500,
                    currency: "USD".into(),
                }),
                cadence: eidola_app_core::PriceCadence::OneTime,
                credits: 2,
            },
        ];
    });
    let (window, view) = open_view(cx, |window, cx| {
        cx.new(|cx| OnboardingView::new(stores, window, cx))
    });
    view.update(cx, |v, cx| {
        v.reveal(Slide::Pause, Slide::Tool, cx);
        v.reveal(Slide::Tool, Slide::Control, cx);
        v.reveal(Slide::Control, Slide::Responsibility, cx);
        v.reveal(Slide::Responsibility, Slide::GetStarted, cx);
        v.reveal(Slide::GetStarted, Slide::ExistingAccount, cx);
        v.reveal(Slide::ExistingAccount, Slide::Purchase, cx);
    });

    let entries = fresh_entries(cx, window);
    assert_probe_value(
        &entries,
        "onboarding/plan/0",
        gpui::Role::ListBoxOption,
        "A single credit — $0.01",
        "1 credit, expires one year after purchase",
    );
    assert_probe_value(
        &entries,
        "onboarding/plan/1",
        gpui::Role::ListBoxOption,
        "Many — $5",
        "2 credits, expire one year after purchase",
    );

    // A checkout request is out for the first plan: its price line says so, in
    // the reader's language, and the other row is untouched.
    view.update(cx, |v, cx| v.begin_checkout("price_one".into(), cx));
    cx.update(|cx| eidola_gui::i18n::apply("fr", cx));
    let entries = fresh_entries(cx, window);
    assert_probe_value(
        &entries,
        "onboarding/plan/0",
        gpui::Role::ListBoxOption,
        "A single credit — Ouverture du paiement…",
        "1 crédit, expire un an après l’achat",
    );
    assert_probe_value(
        &entries,
        "onboarding/plan/1",
        gpui::Role::ListBoxOption,
        "Many — $5",
        "2 crédits, expirent un an après l’achat",
    );
}

/// **A probe name is a selector, so it does not move with the reader.**
///
/// The credential rows used to derive both their probe names and their element
/// ids from their labels, which was harmless while the labels were `&'static
/// str` and a defect the moment they localized: a driver selector translated
/// per locale, and a per-element identity — hence an accessibility node id —
/// reminted on a language change. The names are keyed by the row now; only the
/// labels follow the reader.
#[gpui::test]
fn the_credential_rows_keep_their_names_and_localize_their_labels(cx: &mut TestAppContext) {
    let _guard = probes_on();

    let stores = ready_stores(cx);
    let (window, view) = open_view(cx, |window, cx| {
        cx.new(|cx| OnboardingView::new(stores, window, cx))
    });
    view.update(cx, |v, cx| {
        v.reveal(Slide::Pause, Slide::Tool, cx);
        v.reveal(Slide::Tool, Slide::Control, cx);
        v.reveal(Slide::Control, Slide::Responsibility, cx);
        v.reveal(Slide::Responsibility, Slide::GetStarted, cx);
        v.reveal(Slide::GetStarted, Slide::CreateAccount, cx);
        v.reveal(Slide::CreateAccount, Slide::NewAccount, cx);
    });

    for (tag, id_copy, secret_copy) in [
        ("en", "Copy Account ID", "Copy Account Secret"),
        (
            "fr",
            "Copier Identifiant du compte",
            "Copier Secret du compte",
        ),
        ("en", "Copy Account ID", "Copy Account Secret"),
    ] {
        cx.update(|cx| eidola_gui::i18n::apply(tag, cx));
        let entries = fresh_entries(cx, window);
        assert_probe(
            &entries,
            "onboarding/copy/account-id",
            gpui::Role::Button,
            id_copy,
        );
        assert_probe(
            &entries,
            "onboarding/copy/account-secret",
            gpui::Role::Button,
            secret_copy,
        );
        // And the input rows on the other branch, whose element ids used to
        // carry a label too.
        assert!(
            entries
                .iter()
                .all(|(name, _)| name.is_ascii() && !name.contains(' ')),
            "{tag}: a probe name must stay a stable slash-scoped selector; recorded: {:?}",
            entries.iter().map(|(n, _)| n).collect::<Vec<_>>()
        );
    }
}

/// **The quiet third choice says one thing, once.** Its visible sentence and
/// its accessible name used to differ by a full stop — the failure the a11y
/// rule names, invisible in English. One message serves both, and the label
/// follows the reader.
#[gpui::test]
fn the_account_free_choice_reads_the_same_to_everyone(cx: &mut TestAppContext) {
    let _guard = probes_on();

    let stores = ready_stores(cx);
    let (window, view) = open_view(cx, |window, cx| {
        cx.new(|cx| OnboardingView::new(stores, window, cx))
    });
    view.update(cx, |v, cx| {
        v.reveal(Slide::Pause, Slide::Tool, cx);
        v.reveal(Slide::Tool, Slide::Control, cx);
        v.reveal(Slide::Control, Slide::Responsibility, cx);
        v.reveal(Slide::Responsibility, Slide::GetStarted, cx);
    });

    for (tag, label) in [
        ("en", "Continue without an account — on-device models only."),
        (
            "fr",
            "Continuer sans compte — modèles sur l’appareil uniquement.",
        ),
    ] {
        cx.update(|cx| eidola_gui::i18n::apply(tag, cx));
        let entries = fresh_entries(cx, window);
        assert_probe(
            &entries,
            "onboarding/cta/skip-account",
            gpui::Role::Button,
            label,
        );
        assert_probe(&entries, "onboarding/back/1", gpui::Role::Button, {
            if tag == "en" {
                "Go to the previous slide"
            } else {
                "Revenir à l’étape précédente"
            }
        });
    }
}

// ---------------------------------------------------------------------------
// Record window — the raw local trail. Listing rows, section tabs, refresh,
// and the load-more affordance are all probed (indexed row names so a driver
// can address "the third attestation" precisely).
// ---------------------------------------------------------------------------

fn stub_attestation(hash: &str) -> AttestationInfo {
    AttestationInfo {
        hash: hash.into(),
        pcr_digest: Some("pcr-abc".into()),
        created_at: 1_000,
        doc_bytes: 2_048,
        connection_count: 3,
    }
}

fn stub_request(id: &str) -> RequestInfo {
    RequestInfo {
        id: id.into(),
        method: "POST".into(),
        path: "/v1/chat/completions".into(),
        response_status: Some(200),
        duration_ms: Some(742),
        request_at: 1_000,
        error: None,
        attempt_number: 1,
        credential_nonce: Some("nonce-1".into()),
        transport: Some("clearnet".into()),
        base_url: Some("https://eidola.example".into()),
        attestation_hash: Some("att-1".into()),
    }
}

fn stub_spend(request_id: &str) -> SpendTrailEntry {
    SpendTrailEntry {
        credential_nonce: "nonce-1".into(),
        spend_amount: Some(1_000),
        credential_state: "spent".into(),
        request_id: request_id.into(),
        method: "POST".into(),
        path: "/v1/chat/completions".into(),
        request_at: 1_000,
        duration_ms: Some(742),
        attempt_number: 1,
        action_id: Some("act-1".into()),
        action_type: Some(eidola_app_core::ActionType::Inference),
        model: Some("gemma4-31b".into()),
        credits_consumed: Some(950),
        intent: Some("chat".into()),
        space_id: Some("space-1".into()),
        space_title: Some("A space".into()),
        linkability: None,
    }
}

#[gpui::test]
fn listing_rows_are_positioned_among_data_rows_only(cx: &mut TestAppContext) {
    // `aria_position_in_set` / `aria_size_of_set` don't pass through `.probe()`,
    // so the view exposes what it would report. The trap this guards: the
    // display model interleaves spending group headers and a trailing
    // load-more row, so positioning by *display* index announces the first
    // spending entry as "2 of N" and counts the button as an extra item.
    let _guard = probes_on();

    let stores = ready_stores(cx);
    let (_window, view) = open_view(cx, |window, cx| {
        cx.new(|cx| RecordView::new(stores, window, cx))
    });

    // Attestations with `has_more`: the load-more row must not inflate the set.
    view.update(cx, |v, _| {
        v.set_attestations_for_test(
            vec![stub_attestation("att-1"), stub_attestation("att-2")],
            true,
        );
    });
    view.read_with(cx, |v, _| {
        assert_eq!(v.row_set_metadata_for_test(), vec![(0, 2), (1, 2)]);
    });

    // Spending groups by credential: two nonces means two interleaved headers,
    // and the data rows must still be numbered contiguously.
    view.update(cx, |v, cx| {
        v.select_section(RecordSection::Spending, cx);
        let mut second = stub_spend("req-2");
        second.credential_nonce = "nonce-2".into();
        let mut third = stub_spend("req-3");
        third.credential_nonce = "nonce-2".into();
        v.set_spending_for_test(vec![stub_spend("req-1"), second, third], true);
    });
    view.read_with(cx, |v, _| {
        assert_eq!(v.row_set_metadata_for_test(), vec![(0, 3), (1, 3), (2, 3)]);
    });

    probe::set_probes_enabled(false);
}

#[gpui::test]
fn record_probes_cover_rows_tabs_and_chrome(cx: &mut TestAppContext) {
    let _guard = probes_on();

    let stores = ready_stores(cx);
    let (window, view) = open_view(cx, |window, cx| {
        cx.new(|cx| RecordView::new(stores, window, cx))
    });

    // Attestations section: rows have `has_more` so the load-more affordance
    // renders too.
    view.update(cx, |v, _| {
        v.set_attestations_for_test(vec![stub_attestation("att-hash-1")], true);
    });
    let names = fresh_names(cx, window);
    for expected in [
        "record/section/attestations",
        "record/section/requests",
        "record/section/spending",
        "record/refresh",
        "record/attestation/0",
        "record/load-more",
    ] {
        assert!(
            names.contains(&expected.to_string()),
            "record probe {expected:?} missing; recorded: {names:?}"
        );
    }

    // Requests section.
    view.update(cx, |v, cx| {
        v.select_section(RecordSection::Requests, cx);
        v.set_requests_for_test(vec![stub_request("req-1")], false);
    });
    let names = fresh_names(cx, window);
    assert!(
        names.contains(&"record/request/0".to_string()),
        "record request-row probe missing; recorded: {names:?}"
    );

    // Spending section.
    view.update(cx, |v, cx| {
        v.select_section(RecordSection::Spending, cx);
        v.set_spending_for_test(vec![stub_spend("req-1")], false);
    });
    let names = fresh_names(cx, window);
    assert!(
        names.contains(&"record/spend/0".to_string()),
        "record spend-row probe missing; recorded: {names:?}"
    );

    probe::set_probes_enabled(false);
}

// ---------------------------------------------------------------------------
// Settings cluster — the Account and Wallet panes and General's affordances.
// ---------------------------------------------------------------------------

#[gpui::test]
fn account_pane_probes_cover_controls_and_plans(cx: &mut TestAppContext) {
    use eidola_gui::account::AccountView;

    let _guard = probes_on();

    // Account is a top-level Settings pane again (shown while the eidola
    // backend is enabled). Its `settings/account/*` probes stay stable.
    let stores = account_backends_stores(cx);
    let (window, _view) = open_view(cx, |window, cx| {
        cx.new(|cx| AccountView::new(stores, window, cx))
    });

    let names = fresh_names(cx, window);
    for expected in [
        "settings/account/reset",
        "settings/account/refresh-balances",
        // The shared plans component, scoped to the Account host.
        "settings/account/plans",
        "settings/account/plan/0",
    ] {
        assert!(
            names.contains(&expected.to_string()),
            "account pane probe {expected:?} missing; recorded: {names:?}"
        );
    }

    probe::set_probes_enabled(false);
}

#[gpui::test]
fn the_credential_fields_and_their_suffix_controls_are_each_one_node(cx: &mut TestAppContext) {
    use eidola_gui::account::AccountView;

    // The two credential fields follow the focus-bearing-editor regime — the
    // `Input` carries the label and is the node, its wrapper is bounds-only —
    // and the controls sitting in the secret field's suffix follow the hoist:
    // a probed wrapper is the control, so each is a named, reachable node
    // rather than a presentational widget nobody can get to.
    // `.role(RoleOverride::Presentational)` on the widgets alone would satisfy the source scan while deleting these
    // from the tree, which is precisely what this test refuses.
    let _guard = probes_on();

    let stores = account_backends_stores(cx);
    let (window, view) = open_view(cx, |window, cx| {
        cx.new(|cx| AccountView::new(stores, window, cx))
    });

    let entries = fresh_entries(cx, window);
    assert_probe(
        &entries,
        "settings/account/id",
        gpui::Role::TextInput,
        "Account ID",
    );
    assert_probe(
        &entries,
        "settings/account/secret",
        gpui::Role::TextInput,
        "Account Secret",
    );
    assert_probe(
        &entries,
        "settings/account/id/copy",
        gpui::Role::Button,
        "Copy Account ID",
    );
    assert_probe(
        &entries,
        "settings/account/secret/copy",
        gpui::Role::Button,
        "Copy Account Secret",
    );
    assert_probe(
        &entries,
        "settings/account/secret/reveal",
        gpui::Role::Button,
        "Show account secret",
    );
    // The component paints twice and derives every name and element id from
    // its prefix, so the two copies are distinct nodes — and only the secret
    // has anything to reveal.
    assert!(
        !entries
            .iter()
            .any(|(n, _)| n == "settings/account/id/reveal"),
        "the account id is never masked; recorded: {:?}",
        entries.iter().map(|(n, _)| n).collect::<Vec<_>>()
    );

    // Revealed, the control says what it would now do.
    cx.update_window(window, |_, window, cx| {
        view.update(cx, |v, cx| v.toggle_account_secret_revealed(window, cx));
    })
    .unwrap();
    let entries = fresh_entries(cx, window);
    assert_probe(
        &entries,
        "settings/account/secret/reveal",
        gpui::Role::Button,
        "Hide account secret",
    );

    probe::set_probes_enabled(false);
}

#[gpui::test]
fn a_lapsed_account_is_offered_its_billing_and_every_plan(cx: &mut TestAppContext) {
    use eidola_gui::account::AccountView;

    // A customer with nothing in force still has a payment relationship —
    // a saved card, invoices, receipts — so the portal door stays, worded
    // for what is actually behind it rather than for a subscription that
    // does not exist. Every plan stays offered: there is nothing to
    // double-subscribe over.
    let _guard = probes_on();

    let stores = account_backends_stores(cx);
    stores.account.update(cx, |s, cx| {
        s.set_subscription_for_test(
            eidola_app_core::EIDOLA_BACKEND_ID,
            eidola_gui::loadable::Loadable::loaded(eidola_app_core::SubscriptionInfo {
                state: eidola_app_core::SubscriptionState::Inactive,
                status: None,
                current_period_end: None,
            }),
            cx,
        );
    });
    let (window, _view) = open_view(cx, |window, cx| {
        cx.new(|cx| AccountView::new(stores, window, cx))
    });

    let names = fresh_names(cx, window);
    for expected in [
        "settings/account/subscription",
        "settings/account/billing-portal",
        "settings/account/subscription-retry",
        "settings/account/plan/0",
        "settings/account/plan/1",
    ] {
        assert!(
            names.contains(&expected.to_string()),
            "lapsed account probe {expected:?} missing; recorded: {names:?}"
        );
    }
    assert!(
        !names.contains(&"settings/account/manage-subscription".to_string()),
        "there is no subscription to manage; recorded: {names:?}"
    );

    probe::set_probes_enabled(false);
}

#[gpui::test]
fn an_account_that_never_transacted_is_shown_no_billing_door(cx: &mut TestAppContext) {
    use eidola_gui::account::AccountView;

    // No payment customer means no relationship to be let into — a portal
    // session minted for someone money has never moved for would be a door
    // onto an empty room. The *answer* is still owed, and so is the way to
    // ask again: a reader who completes their first checkout is in exactly
    // this state with this pane already open in front of them.
    let _guard = probes_on();

    let stores = account_backends_stores(cx);
    stores.account.update(cx, |s, cx| {
        s.set_subscription_for_test(
            eidola_app_core::EIDOLA_BACKEND_ID,
            eidola_gui::loadable::Loadable::loaded(eidola_app_core::SubscriptionInfo {
                state: eidola_app_core::SubscriptionState::NoCustomer,
                status: None,
                current_period_end: None,
            }),
            cx,
        );
    });
    let (window, _view) = open_view(cx, |window, cx| {
        cx.new(|cx| AccountView::new(stores, window, cx))
    });

    let names = fresh_names(cx, window);
    // The answer, and the door back to it.
    for expected in [
        "settings/account/subscription",
        "settings/account/subscription-retry",
    ] {
        assert!(
            names.contains(&expected.to_string()),
            "an account with no payment customer is still owed {expected:?}; \
             recorded: {names:?}"
        );
    }
    // But no billing door of either wording.
    for absent in [
        "settings/account/billing-portal",
        "settings/account/manage-subscription",
    ] {
        assert!(
            !names.contains(&absent.to_string()),
            "an account with no payment customer must show no {absent:?}; \
             recorded: {names:?}"
        );
    }
    // The plans are the whole surface for someone who has never transacted.
    for expected in ["settings/account/plan/0", "settings/account/plan/1"] {
        assert!(
            names.contains(&expected.to_string()),
            "plan probe {expected:?} missing; recorded: {names:?}"
        );
    }

    probe::set_probes_enabled(false);
}

#[gpui::test]
fn a_known_subscription_can_always_be_re_checked(cx: &mut TestAppContext) {
    use eidola_gui::account::AccountView;

    // The reader changes their subscription in a browser window this app
    // never hears about and comes back to a Settings window that never
    // closed. Nothing on the bus can invalidate the cell, so a re-check
    // offered only after a *failed* read is a door that opens only once it
    // is already too late.
    let _guard = probes_on();

    let stores = account_backends_stores(cx);
    stores.account.update(cx, |s, cx| {
        s.set_subscription_for_test(
            eidola_app_core::EIDOLA_BACKEND_ID,
            eidola_gui::loadable::Loadable::loaded(eidola_app_core::SubscriptionInfo {
                state: eidola_app_core::SubscriptionState::Active,
                status: Some("active".into()),
                current_period_end: None,
            }),
            cx,
        );
    });
    let (window, _view) = open_view(cx, |window, cx| {
        cx.new(|cx| AccountView::new(stores, window, cx))
    });

    let names = fresh_names(cx, window);
    assert!(
        names.contains(&"settings/account/subscription-retry".to_string()),
        "a successfully read subscription must still offer a re-check; \
         recorded: {names:?}"
    );

    probe::set_probes_enabled(false);
}

#[gpui::test]
fn a_subscribed_account_is_offered_management_and_only_one_time_plans(cx: &mut TestAppContext) {
    use eidola_gui::account::AccountView;

    let _guard = probes_on();

    let stores = account_backends_stores(cx);
    stores.account.update(cx, |s, cx| {
        s.set_subscription_for_test(
            eidola_app_core::EIDOLA_BACKEND_ID,
            eidola_gui::loadable::Loadable::loaded(eidola_app_core::SubscriptionInfo {
                state: eidola_app_core::SubscriptionState::Active,
                status: Some("active".into()),
                current_period_end: None,
            }),
            cx,
        );
    });
    let (window, _view) = open_view(cx, |window, cx| {
        cx.new(|cx| AccountView::new(stores, window, cx))
    });

    let names = fresh_names(cx, window);
    for expected in [
        "settings/account/subscription",
        "settings/account/manage-subscription",
        // One-time top-ups stay purchasable alongside the subscription.
        "settings/account/plan/0",
    ] {
        assert!(
            names.contains(&expected.to_string()),
            "subscribed account probe {expected:?} missing; recorded: {names:?}"
        );
    }
    assert!(
        !names.contains(&"settings/account/plan/1".to_string()),
        "the recurring plan should be gone — the server refuses a second \
         subscription; recorded: {names:?}"
    );

    probe::set_probes_enabled(false);
}

#[gpui::test]
fn a_failed_subscription_read_offers_a_retry_and_withholds_no_plans(cx: &mut TestAppContext) {
    use eidola_gui::account::AccountView;

    let _guard = probes_on();

    let stores = account_backends_stores(cx);
    stores.account.update(cx, |s, cx| {
        s.set_subscription_for_test(
            eidola_app_core::EIDOLA_BACKEND_ID,
            eidola_gui::loadable::Loadable::Failed {
                error: AppError::Network {
                    message: "connection reset".into(),
                },
                prior: None,
            },
            cx,
        );
    });
    let (window, _view) = open_view(cx, |window, cx| {
        cx.new(|cx| AccountView::new(stores, window, cx))
    });

    let names = fresh_names(cx, window);
    assert!(
        names.contains(&"settings/account/subscription-retry".to_string()),
        "a failed read must offer its way back; recorded: {names:?}"
    );
    // Not knowing is not knowing: every plan stays offered, and the server
    // refuses honestly if one of them is not allowed.
    for expected in ["settings/account/plan/0", "settings/account/plan/1"] {
        assert!(
            names.contains(&expected.to_string()),
            "plan probe {expected:?} missing; recorded: {names:?}"
        );
    }

    probe::set_probes_enabled(false);
}

#[gpui::test]
fn a_failed_re_read_keeps_the_subscription_it_already_knew(cx: &mut TestAppContext) {
    use eidola_gui::account::AccountView;

    let _guard = probes_on();

    let stores = account_backends_stores(cx);
    stores.account.update(cx, |s, cx| {
        s.set_subscription_for_test(
            eidola_app_core::EIDOLA_BACKEND_ID,
            eidola_gui::loadable::Loadable::Failed {
                error: AppError::Network {
                    message: "connection reset".into(),
                },
                prior: Some(eidola_app_core::SubscriptionInfo {
                    state: eidola_app_core::SubscriptionState::Active,
                    status: Some("active".into()),
                    current_period_end: None,
                }),
            },
            cx,
        );
    });
    let (window, _view) = open_view(cx, |window, cx| {
        cx.new(|cx| AccountView::new(stores, window, cx))
    });

    let names = fresh_names(cx, window);
    // The known answer stays on screen — a failed refresh never blanks a
    // cell that has data — with the quiet way to ask again beside it.
    for expected in [
        "settings/account/subscription",
        "settings/account/manage-subscription",
        "settings/account/subscription-retry",
    ] {
        assert!(
            names.contains(&expected.to_string()),
            "stale-subscription probe {expected:?} missing; recorded: {names:?}"
        );
    }
    assert!(
        !names.contains(&"settings/account/plan/1".to_string()),
        "the stale answer still governs what is offered; recorded: {names:?}"
    );

    probe::set_probes_enabled(false);
}

/// Stores with a linked account (balance + plans) *and* an eidola-enabled
/// registry.
fn account_backends_stores(cx: &mut TestAppContext) -> Stores {
    stub_stores(cx, |s| {
        s.config_state = Some(probe_config_state());
        s.eidola_trust = Some(probe_eidola_trust());
        s.balances = Some(BalancesResult {
            available: 4_200_000,
            pools: Vec::new(),
            terms_outstanding: Vec::new(),
            terms_upcoming: Vec::new(),
        });
        s.prices = vec![
            PriceInfo {
                id: "price_month".into(),
                product_name: "Monthly".into(),
                product_description: Some("Recurring top-up".into()),
                amount_display: "$10".into(),
                recurrence: "/month".into(),
                amount: Some(eidola_app_core::PriceAmount {
                    minor_units: 1000,
                    currency: "USD".into(),
                }),
                cadence: eidola_app_core::PriceCadence::Every {
                    interval: "month".into(),
                    count: 1,
                },
                credits: 10_000_000,
            },
            PriceInfo {
                id: "price_once".into(),
                product_name: "One-time".into(),
                product_description: None,
                amount_display: "$5".into(),
                recurrence: "".into(),
                amount: Some(eidola_app_core::PriceAmount {
                    minor_units: 500,
                    currency: "USD".into(),
                }),
                cadence: eidola_app_core::PriceCadence::OneTime,
                credits: 5_000_000,
            },
        ];
        s.backends = backends_fixture();
    })
}

#[gpui::test]
fn wallet_pane_probes_cover_refresh(cx: &mut TestAppContext) {
    let _guard = probes_on();

    let stores = ready_stores(cx);
    let (window, _view) = open_view(cx, |window, cx| {
        cx.new(|cx| WalletView::new(stores, window, cx))
    });

    let names = fresh_names(cx, window);
    assert!(
        names.contains(&"settings/wallet/refresh".to_string()),
        "wallet refresh probe missing; recorded: {names:?}"
    );

    probe::set_probes_enabled(false);
}

/// The wallet pane's expiry summary: a notice for a meaningful amount within
/// three days of its deadline, each deadline still ahead with what it holds
/// (change still settling and unanswered conversions said apart), and what
/// already expired unspent. A pane left open past a deadline is notified by
/// the store's tick and moves that value from "spend by" to "expired".
#[gpui::test]
fn wallet_pane_shows_expiring_and_expired_value(cx: &mut TestAppContext) {
    use eidola_app_core::wallet_expiry::{KeyValue, WalletExpiry};
    use eidola_gui::loadable::Loadable;
    const DAY: i64 = 86_400_000;
    let utc =
        |cx: &mut TestAppContext, ms| cx.update(|cx| eidola_gui::i18n::fmt::date_time_utc(cx, ms));
    let _guard = probes_on();

    let stores = ready_stores(cx);
    let (window, _view) = open_view(cx, |window, cx| {
        cx.new(|cx| WalletView::new(stores.clone(), window, cx))
    });
    let now = eidola_app_core::now_ms();
    let soon = now + 2 * DAY + DAY / 2;
    let later = now + 9 * DAY + DAY / 2;
    let lost = now - DAY;
    // Lands a moment from now, so the tick has something to move.
    let imminent = now + 1_500;
    let key = |id: &str, spend_until, unspent, settling, converting| KeyValue {
        issuer_key_id: id.into(),
        spend_until,
        unspent,
        settling,
        converting,
    };
    let expiry = WalletExpiry {
        keys: vec![
            key("lost", lost, 120_000, 3_000, 1_000_000),
            key("imminent", imminent, 7, 0, 0),
            key("soon", soon, 700_000, 150_000, 0),
            key("later", later, 1_000_000, 0, 1_000_000),
        ],
    };
    stores.wallet.update(cx, |w, cx| {
        w.set_expiry_for_test(
            eidola_app_core::EIDOLA_BACKEND_ID,
            Loadable::loaded(expiry),
            cx,
        )
    });

    let entries = fresh_entries(cx, window);
    assert_probe(
        &entries,
        "settings/wallet/expiry/notice",
        gpui::Role::Alert,
        &format!(
            "850,007 credits expire within 3 days, the first on {}. \
             Credit unspent at its deadline is lost.",
            utc(cx, imminent)
        ),
    );
    assert_probe(
        &entries,
        "settings/wallet/expiry/1",
        gpui::Role::Label,
        &format!(
            "850,000 credits · spend by {} (in 2 days)\n\
             including at least 150,000 credits still settling",
            utc(cx, soon)
        ),
    );
    assert_probe(
        &entries,
        "settings/wallet/expiry/2",
        gpui::Role::Label,
        &format!(
            "1,000,000 credits · spend by {} (in 9 days)\n\
             plus 1,000,000 credits if a conversion awaiting its answer went through",
            utc(cx, later)
        ),
    );
    assert_probe(
        &entries,
        "settings/wallet/expired",
        gpui::Role::Label,
        &format!(
            "123,000 credits expired unspent, most recently on {}.\n\
             Up to 1,000,000 more credits were in conversions still unanswered at their deadline.",
            utc(cx, lost)
        ),
    );

    // Past the imminent deadline, the store's tick notifies the pane without
    // a read, and the value moves into what expired.
    let notified = std::rc::Rc::new(std::cell::Cell::new(0));
    let _watch = cx.update(|cx| {
        let notified = notified.clone();
        cx.observe(&stores.wallet, move |_, _| notified.set(notified.get() + 1))
    });
    std::thread::sleep(std::time::Duration::from_millis(1_600));
    cx.executor()
        .advance_clock(std::time::Duration::from_millis(1_600));
    cx.run_until_parked();
    assert!(notified.get() > 0, "the deadline passed without a notify");
    let entries = fresh_entries(cx, window);
    assert!(
        !entries.iter().any(|(n, _)| n == "settings/wallet/expiry/2"),
        "the lapsed deadline is still listed as ahead"
    );
    assert_probe(
        &entries,
        "settings/wallet/expired",
        gpui::Role::Label,
        &format!(
            "123,007 credits expired unspent, most recently on {}.\n\
             Up to 1,000,000 more credits were in conversions still unanswered at their deadline.",
            utc(cx, imminent)
        ),
    );

    probe::set_probes_enabled(false);
}

#[gpui::test]
fn general_pane_probes_cover_appearance_and_startup(cx: &mut TestAppContext) {
    let _guard = probes_on();

    let stores = ready_stores(cx);
    let (window, _view) = open_view(cx, move |window, cx| {
        cx.new(|cx| GeneralView::new(stores.config.clone(), window, cx))
    });

    // The pane is the appearance chips plus the one startup row — every
    // trust / connection affordance lives in Backends → Eidola now.
    let names = fresh_names(cx, window);
    for expected in [
        "settings/general/appearance/system",
        "settings/general/time-of-day/on",
        "settings/general/login-item",
    ] {
        assert!(
            names.contains(&expected.to_string()),
            "general probe {expected:?} missing; recorded: {names:?}"
        );
    }
    for absent in [
        // The base-URL editor and the trust summaries moved to Backends →
        // Eidola; the Advanced disclosure is gone entirely.
        "settings/general/change",
        "settings/general/advanced/toggle",
        "settings/general/open-record",
    ] {
        assert!(
            !names.contains(&absent.to_string()),
            "General must carry no trust/connection affordance: {absent:?} in {names:?}"
        );
    }

    probe::set_probes_enabled(false);
}

#[gpui::test]
fn band_menu_probes_appear_on_open_and_clear_on_dismiss(cx: &mut TestAppContext) {
    // The separator band's Reply-or-Ask menu (the request panel's successor):
    // opening a band's "+" mounts the menu probes — Reply (a post with a
    // committed reply) and one Ask per agent participant — and dismissing
    // clears them (stale entries would be ghost click targets for the driver).
    let _guard = probes_on();

    let stores = stub_stores(cx, |s| {
        s.config_state = Some(probe_config_state());
        s.eidola_trust = Some(probe_eidola_trust());
        s.participants = Some(probe_participants());
    });
    let (window, view) = open_view(cx, |window, cx| {
        cx.new(|cx| {
            SpaceView::new(
                stores,
                Some("demo".into()),
                WindowInput::new(cx),
                window,
                cx,
            )
        })
    });
    // a1 has a committed reply (a2), so its band offers Reply *and* Ask.
    let space = view.read_with(cx, |v, _| v.space().clone());
    let mut a2 = probe_post("a2", "a committed reply");
    a2.parent_action_id = Some("a1".into());
    cx.update(|cx| {
        space.update(cx, |s, cx| {
            s.set_post_tree_for_test(vec![probe_post("a1", "a seeded root post"), a2], cx)
        });
    });

    // Closed: no menu probes; the band's "+" advertises both verbs.
    draw(cx, window);
    let names = fresh_names(cx, window);
    assert!(
        !names.iter().any(|n| n.starts_with("space/band/menu")),
        "menu probes before opening: {names:?}"
    );
    assert!(
        names.contains(&"space/band/add".to_string()),
        "band + affordance missing: {names:?}"
    );

    // Open a1's menu.
    cx.update(|cx| {
        view.update(cx, |v, cx| v.set_band_menu_for_test(Some("a1"), cx));
    });
    let names = fresh_names(cx, window);
    assert!(
        names.contains(&"space/band/menu".to_string()),
        "menu probe missing after open: {names:?}"
    );
    assert!(
        names.contains(&"space/band/menu/reply".to_string()),
        "Reply probe missing (a1 has a committed reply): {names:?}"
    );
    assert!(
        names.contains(&"space/band/menu/ask/0".to_string()),
        "per-agent Ask probe missing: {names:?}"
    );

    // Dismiss: the clear-then-redraw dance must drop the unmounted menu.
    cx.update(|cx| {
        view.update(cx, |v, cx| v.set_band_menu_for_test(None, cx));
    });
    let names = fresh_names(cx, window);
    assert!(
        !names.iter().any(|n| n.starts_with("space/band/menu")),
        "menu probes must clear after dismiss: {names:?}"
    );
    assert!(
        names.contains(&"space/band/add".to_string()),
        "still-mounted probes must survive the refresh: {names:?}"
    );
}

#[gpui::test]
fn cascade_notice_probes_expose_ask_and_dismiss(cx: &mut TestAppContext) {
    // The cascade-paused notice: quiet, dismissible, with one "Ask <agent>"
    // chip per agent participant — all probed for the driver + AccessKit.
    let _guard = probes_on();

    let stores = stub_stores(cx, |s| {
        s.config_state = Some(probe_config_state());
        s.eidola_trust = Some(probe_eidola_trust());
        s.participants = Some(probe_participants());
    });
    let (window, view) = open_view(cx, |window, cx| {
        cx.new(|cx| {
            SpaceView::new(
                stores,
                Some("demo".into()),
                WindowInput::new(cx),
                window,
                cx,
            )
        })
    });
    let space = view.read_with(cx, |v, _| v.space().clone());
    cx.update(|cx| {
        space.update(cx, |s, cx| {
            s.set_post_tree_for_test(vec![probe_post("a1", "the question")], cx);
            s.emit_cascade_paused_for_test(4, 4, "a1".into(), cx);
        });
    });
    draw(cx, window);

    let entries = probe::window_entries(window.window_id().as_u64());
    let names: Vec<&str> = entries.iter().map(|(n, _)| n.as_str()).collect();
    assert!(
        names.contains(&"space/cascade/dismiss"),
        "cascade dismiss probe missing; recorded: {names:?}"
    );
    assert!(
        names.contains(&"space/cascade/ask/0"),
        "cascade per-agent ask probe missing; recorded: {names:?}"
    );
    let ask = entries
        .iter()
        .find(|(n, _)| n == "space/cascade/ask/0")
        .unwrap();
    assert_eq!(ask.1.label.as_ref(), "Ask Assistant to continue");

    probe::set_probes_enabled(false);
}

/// Linux window chrome: `ChromeRoot` wraps every production window and hosts
/// the primary menu (the macOS app/Space-menu replacement). The wordmark
/// affordance must probe at rest; toggling the menu (the F10 action path)
/// must mount the panel + item probes; toggling again must clear them (no
/// ghost targets). macOS is excluded because `ChromeRoot::wrap` is an
/// identity there — there is no chrome layer to probe.
#[cfg(not(target_os = "macos"))]
#[gpui::test]
fn chrome_menu_probes_and_toggle(cx: &mut TestAppContext) {
    use eidola_gui::chrome::{ChromeRoot, TogglePrimaryMenu};

    let _guard = probes_on();

    let stores = ready_stores(cx);
    let mut inner: Option<Entity<SpaceView>> = None;
    cx.update(|cx| {
        gpui_component::init(cx);
        eidola_gui::theme::install(cx);
    });
    // The size a default window takes on the test display.
    let window: AnyWindowHandle = cx
        .open_window(
            gpui::size(gpui::px(1536.), gpui::px(1080.)),
            |window, cx| {
                let view = cx.new(|cx| {
                    SpaceView::new(stores.clone(), None, WindowInput::new(cx), window, cx)
                });
                inner = Some(view.clone());
                let chrome = ChromeRoot::wrap(view.into(), cx);
                Root::new(chrome, window, cx)
            },
        )
        .into();
    let view = inner.expect("built view");

    // At rest: the wordmark affordance probes; the panel does not.
    let names = fresh_names(cx, window);
    assert!(
        names.contains(&"chrome/menu".to_string()),
        "menu wordmark probe missing: {names:?}"
    );
    assert!(
        !names.iter().any(|n| n.starts_with("chrome/menu/")),
        "menu panel probes before opening: {names:?}"
    );

    // Toggle open via the real action dispatch path (what F10 does). The
    // handler lives on ChromeRoot's wrapper div — an ancestor of the focused
    // view — so dispatching through the view's focus handle exercises the
    // production dispatch route.
    let focus = view.read_with(cx, |v, _| v.focus_handle());
    cx.update_window(window, |_, window, cx| {
        focus.dispatch_action(&TogglePrimaryMenu, window, cx);
    })
    .unwrap();
    cx.run_until_parked();

    let names = fresh_names(cx, window);
    assert!(
        names.contains(&"chrome/menu/panel".to_string()),
        "menu panel probe missing after toggle: {names:?}"
    );
    for item in [
        "chrome/menu/new-space",
        "chrome/menu/library",
        "chrome/menu/record",
        "chrome/menu/settings",
        "chrome/menu/updates",
        "chrome/menu/about",
        "chrome/menu/quit",
    ] {
        assert!(
            names.contains(&item.to_string()),
            "menu item probe {item} missing: {names:?}"
        );
    }

    // Toggle closed: panel probes must clear.
    cx.update_window(window, |_, window, cx| {
        focus.dispatch_action(&TogglePrimaryMenu, window, cx);
    })
    .unwrap();
    cx.run_until_parked();

    let names = fresh_names(cx, window);
    assert!(
        !names.iter().any(|n| n.starts_with("chrome/menu/")),
        "menu panel probes must clear after dismiss: {names:?}"
    );
}

/// The F10 *keystroke* (not just the action) must open the primary menu:
/// exercises the global `f10 → TogglePrimaryMenu` binding through the real
/// keymap + dispatch path with the composer focused, as a user would hit it.
#[cfg(not(target_os = "macos"))]
#[gpui::test]
fn chrome_menu_opens_on_f10_keystroke(cx: &mut TestAppContext) {
    use eidola_gui::chrome::ChromeRoot;

    let _guard = probes_on();

    let stores = ready_stores(cx);
    cx.update(|cx| {
        gpui_component::init(cx);
        eidola_gui::theme::install(cx);
        eidola_gui::install_keybindings(cx);
    });
    // The size a default window takes on the test display.
    let window: AnyWindowHandle = cx
        .open_window(
            gpui::size(gpui::px(1536.), gpui::px(1080.)),
            |window, cx| {
                let view = cx.new(|cx| {
                    SpaceView::new(stores.clone(), None, WindowInput::new(cx), window, cx)
                });
                let chrome = ChromeRoot::wrap(view.into(), cx);
                Root::new(chrome, window, cx)
            },
        )
        .into();
    draw(cx, window);

    cx.simulate_keystrokes(window, "f10");
    cx.run_until_parked();

    let names = fresh_names(cx, window);
    assert!(
        names.contains(&"chrome/menu/panel".to_string()),
        "F10 keystroke must open the primary menu: {names:?}"
    );
}

/// The View → zoom *keystrokes* must resolve through the production keymap to
/// their actions with the composer focused, as a user would hit them. Guards
/// the `secondary-0 / secondary-= / secondary-+ / secondary--` binding strings
/// end to end: an invalid keystroke string would either panic
/// `install_keybindings` (run in setup) or silently bind nothing (the
/// assertions below would then fail). macOS-only because the chords are ⌘-based.
#[cfg(target_os = "macos")]
#[gpui::test]
fn zoom_keystrokes_resolve_to_actions(cx: &mut TestAppContext) {
    use eidola_gui::actions::{ActualSize, ZoomIn, ZoomOut};
    use std::cell::RefCell;
    use std::rc::Rc;

    let _guard = probes_on();

    let fired: Rc<RefCell<Vec<&'static str>>> = Rc::new(RefCell::new(Vec::new()));
    let stores = ready_stores(cx);
    cx.update(|cx| {
        gpui_component::init(cx);
        eidola_gui::theme::install(cx);
        eidola_gui::install_keybindings(cx);
        // Global test handlers standing in for the production ones (which need
        // `AppGlobal`); they only record which action each keystroke dispatched.
        {
            let f = fired.clone();
            cx.on_action(move |_: &ActualSize, _| f.borrow_mut().push("actual"));
        }
        {
            let f = fired.clone();
            cx.on_action(move |_: &ZoomIn, _| f.borrow_mut().push("in"));
        }
        {
            let f = fired.clone();
            cx.on_action(move |_: &ZoomOut, _| f.borrow_mut().push("out"));
        }
    });
    // The size a default window takes on the test display.
    let window: AnyWindowHandle = cx
        .open_window(
            gpui::size(gpui::px(1536.), gpui::px(1080.)),
            |window, cx| {
                let view = cx.new(|cx| {
                    SpaceView::new(stores.clone(), None, WindowInput::new(cx), window, cx)
                });
                Root::new(view, window, cx)
            },
        )
        .into();
    draw(cx, window);

    cx.simulate_keystrokes(window, "cmd-0");
    cx.simulate_keystrokes(window, "cmd-=");
    cx.simulate_keystrokes(window, "cmd-+");
    cx.simulate_keystrokes(window, "cmd--");
    cx.run_until_parked();

    assert_eq!(
        *fired.borrow(),
        vec!["actual", "in", "in", "out"],
        "⌘0/⌘=/⌘+/⌘- must dispatch Actual Size / Zoom In (×2) / Zoom Out"
    );
}

/// A real pointer click on the wordmark (down+up at its painted bounds) must
/// toggle the primary menu — guards the deferred-hitbox + press-swallow
/// interplay that action-level dispatch can't see.
#[cfg(not(target_os = "macos"))]
#[gpui::test]
fn chrome_menu_opens_on_wordmark_click(cx: &mut TestAppContext) {
    use eidola_gui::chrome::ChromeRoot;
    use gpui::{Modifiers, VisualTestContext, px};

    let _guard = probes_on();

    let stores = ready_stores(cx);
    cx.update(|cx| {
        gpui_component::init(cx);
        eidola_gui::theme::install(cx);
    });
    // The size a default window takes on the test display.
    let window: AnyWindowHandle = cx
        .open_window(
            gpui::size(gpui::px(1536.), gpui::px(1080.)),
            |window, cx| {
                let view = cx.new(|cx| {
                    SpaceView::new(stores.clone(), None, WindowInput::new(cx), window, cx)
                });
                let chrome = ChromeRoot::wrap(view.into(), cx);
                Root::new(chrome, window, cx)
            },
        )
        .into();

    let mut vcx = VisualTestContext::from_window(window, cx);
    vcx.simulate_resize(gpui::size(px(800.), px(600.)));
    vcx.run_until_parked();

    let entries = probe::window_entries(window.window_id().as_u64());
    let (_, wordmark) = entries
        .iter()
        .find(|(n, _)| n == "chrome/menu")
        .expect("wordmark probe painted");
    let center = wordmark.bounds.center();

    vcx.simulate_click(center, Modifiers::default());
    vcx.run_until_parked();

    let names: Vec<String> = {
        probe::clear_window(window.window_id().as_u64());
        vcx.update(|window, _| window.refresh());
        vcx.run_until_parked();
        probe::window_entries(window.window_id().as_u64())
            .into_iter()
            .map(|(n, _)| n)
            .collect()
    };
    assert!(
        names.contains(&"chrome/menu/panel".to_string()),
        "clicking the wordmark must open the primary menu: {names:?}"
    );
}

// ---------------------------------------------------------------------------
// Local models — the Settings Models pane and the request panel's
// on-this-device group.
// ---------------------------------------------------------------------------

fn local_models_fixture() -> eidola_app_core::LocalModelsState {
    use eidola_app_core::{LocalModelInfo, LocalModelStatus, LocalModelsState};
    LocalModelsState {
        engine_path: Some("/opt/homebrew/bin/llama-server".into()),
        models: vec![
            LocalModelInfo {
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
                origin: eidola_app_core::LocalModelOrigin::Managed,
                path: None,
                sha256: None,
                integrity: Some(eidola_app_core::LocalModelIntegrity::Intact),
            },
            LocalModelInfo {
                id: "tiny-b@local".into(),
                slug: "tiny-b".into(),
                display_name: "Tiny B".into(),
                file_name: "tiny-b.gguf".into(),
                size_bytes: Some(5_000_000_000),
                source_url: None,
                status: LocalModelStatus::Loaded {
                    port: 4242,
                    context_tokens: 8192,
                    pinned: false,
                },
                last_error: None,
                failure: None,
                on_disk: true,
                spec: None,
                origin: eidola_app_core::LocalModelOrigin::Managed,
                path: None,
                sha256: None,
                integrity: Some(eidola_app_core::LocalModelIntegrity::Intact),
            },
        ],
        folders: Vec::new(),
    }
}

/// A registry fixture: the two singletons plus one OpenAI-compatible server.
fn backends_fixture() -> Vec<eidola_app_core::BackendInfo> {
    use eidola_app_core::{BackendInfo, BackendKind};
    vec![
        BackendInfo {
            id: "eidola".into(),
            kind: BackendKind::Eidola,
            role: Some(eidola_app_core::EidolaRole::Gateway),
            display_name: "Eidola".into(),
            enabled: true,
            base_url: None,
            has_api_key: false,
            model_overrides: None,
            transport: eidola_app_core::TransportSetting::DIRECT,
            resolved_transport: eidola_app_core::BackendTransport::Direct,
            created_at: 0,
        },
        BackendInfo {
            id: "local".into(),
            kind: BackendKind::Local,
            role: None,
            display_name: "Local".into(),
            enabled: true,
            base_url: None,
            has_api_key: false,
            model_overrides: None,
            transport: eidola_app_core::TransportSetting::DIRECT,
            resolved_transport: eidola_app_core::BackendTransport::Direct,
            created_at: 0,
        },
        BackendInfo {
            id: "my-box".into(),
            kind: BackendKind::OpenAi,
            role: None,
            display_name: "My box".into(),
            enabled: true,
            base_url: Some("http://192.168.1.20:8000".into()),
            has_api_key: false,
            model_overrides: None,
            transport: eidola_app_core::TransportSetting::DIRECT,
            resolved_transport: eidola_app_core::BackendTransport::Direct,
            created_at: 1,
        },
    ]
}

#[gpui::test]
fn backends_pane_probes_cover_added_found_and_url(cx: &mut TestAppContext) {
    use eidola_gui::backends_settings::BackendsSettingsView;

    let _guard = probes_on();

    let stores = stub_stores(cx, |s| {
        s.config_state = Some(probe_config_state());
        s.eidola_trust = Some(probe_eidola_trust());
        s.backends = backends_fixture();
        s.local_models = Some(local_models_fixture());
    });
    let (window, view) = open_view(cx, |window, cx| {
        cx.new(|cx| BackendsSettingsView::new(stores, window, cx))
    });

    // The list: one row per backend (each a button opening its detail, its
    // kind and state as its value), and Add backend… beneath. No detail's
    // controls are painted while the list stands.
    let names = fresh_names(cx, window);
    for expected in [
        "settings/backends/list",
        "settings/backends/row/eidola",
        "settings/backends/row/local",
        "settings/backends/row/my-box",
        "settings/backends/add",
    ] {
        assert!(
            names.contains(&expected.to_string()),
            "list probe {expected:?} missing; recorded: {names:?}"
        );
    }
    assert!(
        !names.contains(&"settings/backends/eidola/toggle".to_string()),
        "a detail's controls wait for its row to be opened: {names:?}"
    );
    let entries = probe::window_entries(window.window_id().as_u64());
    assert_probe_value(
        &entries,
        "settings/backends/row/local",
        gpui::Role::Button,
        "Local",
        "On this computer · 2 models, 1 loaded",
    );

    // The Eidola detail: its toggle plus the connection + trust surface, and
    // the way back.
    view.update(cx, |v, cx| v.open_backend("eidola", cx));
    let names = fresh_names(cx, window);
    for expected in [
        "settings/backends/back",
        "settings/backends/page",
        "settings/backends/eidola/toggle",
        "settings/backends/eidola/url/change",
    ] {
        assert!(
            names.contains(&expected.to_string()),
            "eidola probe {expected:?} missing; recorded: {names:?}"
        );
    }
    // No overrides in this fixture: the danger warning band must be absent.
    assert!(
        !names.contains(&"settings/backends/eidola/trust-warning".to_string()),
        "no override → no warning band: {names:?}"
    );
    assert!(
        !names.contains(&"settings/backends/row/eidola".to_string()),
        "the detail stands in the list's place: {names:?}"
    );

    // The Local detail: the singleton toggle, added-model verbs, the Find
    // verb, the folders and the paste-a-URL row.
    view.update(cx, |v, cx| v.open_backend("local", cx));
    let names = fresh_names(cx, window);
    for expected in [
        "settings/backends/local/toggle",
        // The available model affords load + verify + delete + forget; the
        // loaded one, pin + unload.
        "settings/backends/local/installed/0/load",
        "settings/backends/local/installed/0/verify",
        "settings/backends/local/installed/0/delete",
        "settings/backends/local/installed/0/forget",
        "settings/backends/local/installed/0/state",
        "settings/backends/local/installed/1/pin",
        "settings/backends/local/installed/1/unload",
        // Detection runs only when asked.
        "settings/backends/local/find",
        "settings/backends/local/folders/path",
        "settings/backends/local/folders/add",
        // The paste-a-URL affordances.
        "settings/backends/local/url",
        "settings/backends/local/url/download",
    ] {
        assert!(
            names.contains(&expected.to_string()),
            "local probe {expected:?} missing; recorded: {names:?}"
        );
    }
    // A loaded model cannot be forgotten or deleted under its engine.
    for absent in [
        "settings/backends/local/installed/1/forget",
        "settings/backends/local/installed/1/delete",
    ] {
        assert!(!names.contains(&absent.to_string()), "{absent}: {names:?}");
    }

    // An added server: its toggle and remove.
    view.update(cx, |v, cx| v.open_backend("my-box", cx));
    let names = fresh_names(cx, window);
    for expected in [
        "settings/backends/my-box/toggle",
        "settings/backends/my-box/remove",
        "settings/backends/openai/connection/status",
        "settings/backends/openai/connection/change",
    ] {
        assert!(
            names.contains(&expected.to_string()),
            "openai probe {expected:?} missing; recorded: {names:?}"
        );
    }

    probe::set_probes_enabled(false);
}

/// `backends_fixture` plus a second Eidola gateway, `staging`, at its own
/// address.
fn gateways_fixture() -> Vec<eidola_app_core::BackendInfo> {
    let mut list = backends_fixture();
    list.insert(
        2,
        eidola_app_core::BackendInfo {
            id: "staging".into(),
            kind: eidola_app_core::BackendKind::Eidola,
            role: Some(eidola_app_core::EidolaRole::Gateway),
            display_name: "staging".into(),
            enabled: true,
            base_url: Some("https://staging.eidola.example/v1".into()),
            has_api_key: false,
            model_overrides: None,
            transport: eidola_app_core::TransportSetting::Default,
            resolved_transport: eidola_app_core::BackendTransport::Direct,
            created_at: 1,
        },
    );
    list
}

/// **Each Eidola gateway is its own row and its own detail**: an added one
/// names its kind and address on its row and carries Remove in its detail,
/// with the trust surface of its own; the seeded gateway carries none, since
/// it can only be disabled.
#[gpui::test]
fn each_gateway_is_its_own_row_and_only_an_added_one_can_be_removed(cx: &mut TestAppContext) {
    use eidola_gui::backends_settings::BackendsSettingsView;

    let _guard = probes_on();
    let stores = stub_stores(cx, |s| {
        s.config_state = Some(probe_config_state());
        s.eidola_trust = Some(probe_eidola_trust());
        s.backends = gateways_fixture();
    });
    cx.update(|cx| {
        stores.config.update(cx, |c, _| {
            let mut trust = probe_eidola_trust();
            trust.base_url = "https://staging.eidola.example/v1".into();
            trust.base_url_is_override = true;
            c.set_gateway_trust_for_test("staging", Some(trust))
        })
    });
    let (window, view) = open_view(cx, |window, cx| {
        cx.new(|cx| BackendsSettingsView::new(stores, window, cx))
    });

    let entries = fresh_entries(cx, window);
    assert_probe_value(
        &entries,
        "settings/backends/row/staging",
        gpui::Role::Button,
        "staging",
        "Eidola gateway · https://staging.eidola.example/v1",
    );

    view.update(cx, |v, cx| v.open_backend("eidola", cx));
    let names = fresh_names(cx, window);
    assert!(names.contains(&"settings/backends/eidola/toggle".to_string()));
    assert!(
        !names.contains(&"settings/backends/eidola/remove".to_string()),
        "the seeded gateway is disabled, never removed: {names:?}"
    );

    view.update(cx, |v, cx| v.open_backend("staging", cx));
    let names = fresh_names(cx, window);
    for expected in [
        "settings/backends/staging/toggle",
        "settings/backends/staging/remove",
        // Its own trust surface, written to its own row.
        "settings/backends/eidola/url/change",
        "settings/backends/eidola/measurements/pin/copy",
    ] {
        assert!(
            names.contains(&expected.to_string()),
            "{expected}: {names:?}"
        );
    }
    // Its own address is what it was added for: no danger band, and no way
    // "back" to Eidola's address.
    for absent in [
        "settings/backends/eidola/trust-warning",
        "settings/backends/eidola/url/revert-to-pin",
    ] {
        assert!(!names.contains(&absent.to_string()), "{absent}: {names:?}");
    }
}

/// **Removing a gateway that holds something does not remove it.** Remove
/// asks what it holds; the answer is shown in the reader's words with the
/// recovery file on offer, and only the second, distinct action removes —
/// keeping them. A gateway holding nothing goes as any backend does, and a
/// holdings read for a gateway whose removal is no longer the one under way
/// lands nowhere.
#[gpui::test]
fn removing_a_gateway_that_holds_something_shows_what_stays_and_asks_again(
    cx: &mut TestAppContext,
) {
    use eidola_app_core::BackendHoldings;
    use eidola_gui::backends_settings::{BackendsSettingsView, RemovalState};

    let _guard = probes_on();
    let stores = stub_stores(cx, |s| {
        s.config_state = Some(probe_config_state());
        s.eidola_trust = Some(probe_eidola_trust());
        s.backends = gateways_fixture();
    });
    let (window, view) = open_view(cx, |window, cx| {
        cx.new(|cx| BackendsSettingsView::new(stores.clone(), window, cx))
    });
    view.update(cx, |v, cx| v.open_backend("staging", cx));

    let held = BackendHoldings {
        account: true,
        active_credits: 1_250_000,
        spending: 2,
        pending_issuances: 0,
        wallet_rows: 9,
    };
    cx.update_window(window, |_, window, cx| {
        view.update(cx, |v, cx| {
            v.remove_backend("staging".into(), window, cx);
            // Another gateway's answer is not this removal's.
            v.land_holdings("my-box", Ok(held.clone()), window, cx);
        })
    })
    .unwrap();
    view.read_with(cx, |v, _| {
        assert!(matches!(
            v.removal_state(),
            Some(("staging", RemovalState::Checking))
        ))
    });
    cx.update_window(window, |_, window, cx| {
        view.update(cx, |v, cx| {
            v.land_holdings("staging", Ok(held.clone()), window, cx)
        })
    })
    .unwrap();

    let entries = fresh_entries(cx, window);
    for (i, phrase) in [
        "An account",
        "1,250,000 credits",
        "2 requests in flight or refunds still to come",
        "The history of 9 credentials",
    ]
    .into_iter()
    .enumerate()
    {
        assert_probe(
            &entries,
            &format!("settings/backends/staging/removal/holding/{i}"),
            gpui::Role::Label,
            phrase,
        );
    }
    for name in [
        "settings/backends/staging/removal/export",
        "settings/backends/staging/removal/confirm",
        "settings/backends/staging/removal/cancel",
    ] {
        assert!(entries.iter().any(|(n, _)| n == name), "{name} offered");
    }
    // Still there: nothing has been removed.
    stores
        .backends
        .read_with(cx, |b, _| assert!(b.get("staging").is_some()));

    // The second action removes, keeping them.
    cx.update_window(window, |_, window, cx| {
        view.update(cx, |v, cx| v.confirm_removal_keeping_holdings(window, cx))
    })
    .unwrap();
    stores
        .backends
        .read_with(cx, |b, _| assert!(b.get("staging").is_none()));
    view.read_with(cx, |v, _| {
        assert_eq!(v.open_backend_id(), None);
        assert!(v.removal_state().is_none());
    });

    // A gateway holding nothing goes at once.
    let stores = stub_stores(cx, |s| {
        s.config_state = Some(probe_config_state());
        s.backends = gateways_fixture();
    });
    let (window, view) = open_view(cx, |window, cx| {
        cx.new(|cx| BackendsSettingsView::new(stores.clone(), window, cx))
    });
    view.update(cx, |v, cx| v.open_backend("staging", cx));
    cx.update_window(window, |_, window, cx| {
        view.update(cx, |v, cx| {
            v.remove_backend("staging".into(), window, cx);
            v.land_holdings("staging", Ok(BackendHoldings::default()), window, cx);
        })
    })
    .unwrap();
    stores
        .backends
        .read_with(cx, |b, _| assert!(b.get("staging").is_none()));
}

/// The credits a gateway holds agree with their count in the reader's
/// language, and the figure is grouped as that language groups it.
#[gpui::test]
fn the_credits_a_gateway_holds_agree_with_their_count(cx: &mut TestAppContext) {
    use eidola_app_core::BackendHoldings;
    use eidola_gui::backends_settings::BackendsSettingsView;

    let _guard = probes_on();
    for (credits, expected) in [
        (
            1,
            [
                ("en", "1 credit"),
                ("es", "1 crédito"),
                ("fr", "1 crédit"),
                ("zh-Hans", "1 点额度"),
                ("zh-Hant", "1 點額度"),
            ],
        ),
        (
            12_500,
            [
                ("en", "12,500 credits"),
                ("es", "12.500 créditos"),
                ("fr", "12\u{a0}500 crédits"),
                ("zh-Hans", "12,500 点额度"),
                ("zh-Hant", "12,500 點額度"),
            ],
        ),
    ] {
        let stores = stub_stores(cx, |s| {
            s.config_state = Some(probe_config_state());
            s.backends = gateways_fixture();
        });
        let (window, view) = open_view(cx, |window, cx| {
            cx.new(|cx| BackendsSettingsView::new(stores, window, cx))
        });
        view.update(cx, |v, cx| v.open_backend("staging", cx));
        cx.update_window(window, |_, window, cx| {
            view.update(cx, |v, cx| {
                v.remove_backend("staging".into(), window, cx);
                let held = BackendHoldings {
                    active_credits: credits,
                    wallet_rows: 1,
                    ..BackendHoldings::default()
                };
                v.land_holdings("staging", Ok(held), window, cx);
            })
        })
        .unwrap();
        for (tag, phrase) in expected {
            cx.update(|cx| eidola_gui::i18n::apply(tag, cx));
            assert_probe(
                &fresh_entries(cx, window),
                "settings/backends/staging/removal/holding/0",
                gpui::Role::Label,
                phrase,
            );
        }
        cx.update(|cx| eidola_gui::i18n::apply("en", cx));
    }
}

/// **The add flow offers an Eidola gateway as a kind**, with its address
/// optional and a sentence saying everything else follows this build.
#[gpui::test]
fn the_add_flow_offers_an_eidola_gateway(cx: &mut TestAppContext) {
    use eidola_gui::backends_settings::{AddKind, BackendsSettingsView};

    let _guard = probes_on();
    let stores = stub_stores(cx, |s| s.backends = backends_fixture());
    let (window, view) = open_view(cx, |window, cx| {
        cx.new(|cx| BackendsSettingsView::new(stores, window, cx))
    });
    cx.update_window(window, |_, window, cx| {
        view.update(cx, |v, cx| v.begin_add(AddKind::OpenAi, window, cx))
    })
    .unwrap();
    let names = fresh_names(cx, window);
    for name in [
        "settings/backends/add/kind/openai",
        "settings/backends/add/kind/eidola",
        "settings/backends/add/key",
    ] {
        assert!(names.contains(&name.to_string()), "{name}: {names:?}");
    }
    cx.update_window(window, |_, window, cx| {
        view.update(cx, |v, cx| v.begin_add(AddKind::EidolaGateway, window, cx))
    })
    .unwrap();
    let names = fresh_names(cx, window);
    assert!(names.contains(&"settings/backends/add/url".to_string()));
    assert!(
        !names.contains(&"settings/backends/add/key".to_string()),
        "a gateway takes no API key: {names:?}"
    );
    view.read_with(cx, |v, _| {
        assert_eq!(v.adding(), Some(AddKind::EidolaGateway))
    });
}

/// **The Account and Wallet panes look as they always have with one gateway,
/// and choose among several with a quiet switcher at the top.** The choice is
/// each pane's own; an added gateway without an account says where one is
/// made, since Get Started is about the seeded gateway.
#[gpui::test]
fn account_and_wallet_choose_a_gateway_only_when_there_is_a_choice(cx: &mut TestAppContext) {
    use eidola_gui::account::AccountView;

    let _guard = probes_on();
    let one = stub_stores(cx, |s| {
        s.config_state = Some(probe_config_state());
        s.backends = backends_fixture();
    });
    let (window, _view) = open_view(cx, |window, cx| {
        cx.new(|cx| AccountView::new(one.clone(), window, cx))
    });
    let names = fresh_names(cx, window);
    assert!(
        !names
            .iter()
            .any(|n| n.starts_with("settings/account/gateway")),
        "one gateway, nothing to choose: {names:?}"
    );

    let two = stub_stores(cx, |s| {
        s.config_state = Some(probe_config_state());
        s.backends = gateways_fixture();
    });
    let (window, view) = open_view(cx, |window, cx| {
        cx.new(|cx| AccountView::new(two.clone(), window, cx))
    });
    let entries = fresh_entries(cx, window);
    assert_probe(
        &entries,
        "settings/account/gateway/staging",
        gpui::Role::Button,
        "Show the account on staging",
    );
    view.update(cx, |v, cx| v.select_gateway("staging", cx));
    let entries = fresh_entries(cx, window);
    assert_probe(
        &entries,
        "settings/account/gateway-none",
        gpui::Role::Label,
        "No account on staging yet. Create one with `eidola account create --backend staging`, or link one with `eidola account configure --backend staging`.",
    );
    assert!(
        !entries.iter().any(|(n, _)| n == "settings/account/create"),
        "Get Started is the seeded gateway's door"
    );

    let (window, view) = open_view(cx, |window, cx| {
        cx.new(|cx| WalletView::new(two.clone(), window, cx))
    });
    let names = fresh_names(cx, window);
    for name in [
        "settings/wallet/gateway/eidola",
        "settings/wallet/gateway/staging",
    ] {
        assert!(names.contains(&name.to_string()), "{name}: {names:?}");
    }
    view.update(cx, |v, cx| v.select_gateway("staging", cx));
    view.read_with(cx, |v, cx| assert_eq!(v.backend(cx), "staging"));
}

/// **The gateway switcher is reached and used from the keyboard**: each
/// choice is a tab stop (a probed `Role::Button`, as the add form's kind is),
/// Tab walks from one to the next, and Enter chooses the one it stands on —
/// in the Wallet pane and the Account pane alike.
#[gpui::test]
fn the_gateway_switcher_is_reached_and_used_from_the_keyboard(cx: &mut TestAppContext) {
    use eidola_gui::account::AccountView;

    let _guard = probes_on();
    let stores = stub_stores(cx, |s| {
        s.config_state = Some(probe_config_state());
        s.backends = gateways_fixture();
    });
    let (window, view) = open_view(cx, |window, cx| {
        cx.new(|cx| WalletView::new(stores.clone(), window, cx))
    });
    draw(cx, window);
    let (_, staging) = view.read_with(cx, |v, _| v.focus_for_test("staging"));
    let (_, seeded) = view.read_with(cx, |v, _| v.focus_for_test("eidola"));
    let (staging, seeded) = (
        staging.expect("the staging choice painted"),
        seeded.expect("the seeded choice painted"),
    );
    let focused = |cx: &mut TestAppContext, h: &gpui::FocusHandle| {
        cx.update_window(window, |_, window, _| h.is_focused(window))
            .unwrap()
    };
    let mut tabs = 0;
    while !focused(cx, &seeded) {
        tabs += 1;
        assert!(tabs < 12, "Tab never reached the first choice");
        cx.update_window(window, |_, window, cx| window.focus_next(cx))
            .unwrap();
    }
    cx.update_window(window, |_, window, cx| window.focus_next(cx))
        .unwrap();
    assert!(
        focused(cx, &staging),
        "the next Tab stands on the next choice"
    );
    press_enter(cx, window);
    view.read_with(cx, |v, cx| assert_eq!(v.backend(cx), "staging"));

    let (window, view) = open_view(cx, |window, cx| {
        cx.new(|cx| AccountView::new(stores.clone(), window, cx))
    });
    draw(cx, window);
    let (_, staging) = view.read_with(cx, |v, _| v.focus_for_test("staging"));
    let staging = staging.expect("the staging choice painted");
    cx.update_window(window, |_, window, cx| window.focus(&staging, cx))
        .unwrap();
    press_enter(cx, window);
    view.read_with(cx, |v, cx| assert_eq!(v.backend(cx), "staging"));
}

/// **A switcher choice that goes away under the keyboard hands it to its
/// pane**: the gateway it named disabled elsewhere, and the whole row once
/// one gateway is left.
#[gpui::test]
fn a_switcher_choice_that_goes_away_hands_the_keyboard_to_its_pane(cx: &mut TestAppContext) {
    use eidola_gui::account::AccountView;
    use eidola_gui::loadable::Loadable;

    let _guard = probes_on();
    for pane in ["wallet", "account"] {
        let stores = stub_stores(cx, |s| {
            s.config_state = Some(probe_config_state());
            s.backends = gateways_fixture();
        });
        let (window, focus) = if pane == "wallet" {
            let (window, view) = open_view(cx, |window, cx| {
                cx.new(|cx| WalletView::new(stores.clone(), window, cx))
            });
            draw(cx, window);
            let focus = view.read_with(cx, |v, _| v.focus_for_test("staging"));
            (window, focus)
        } else {
            let (window, view) = open_view(cx, |window, cx| {
                cx.new(|cx| AccountView::new(stores.clone(), window, cx))
            });
            draw(cx, window);
            let focus = view.read_with(cx, |v, _| v.focus_for_test("staging"));
            (window, focus)
        };
        let (home, staging) = focus;
        let staging = staging.expect("the staging choice painted");
        cx.update_window(window, |_, window, cx| window.focus(&staging, cx))
            .unwrap();
        let mut list = gateways_fixture();
        for b in &mut list {
            if b.id == "staging" {
                b.enabled = false;
            }
        }
        stores.backends.update(cx, |s, cx| {
            s.set_state_for_test(Loadable::loaded(list));
            cx.notify();
        });
        cx.run_until_parked();
        assert!(
            cx.update_window(window, |_, window, _| home.is_focused(window))
                .unwrap(),
            "{pane}: the choice went with its gateway, and the pane took the keyboard"
        );
    }
}

/// **A late answer for the gateway the Account pane has left never reaches
/// it.** Reads land in the gateway's own cell, so a balance arriving for the
/// seeded gateway after the switch is not shown on the added one's page; and
/// a checkout minted before the switch is refused by the selection's
/// generation, its pending marker gone with the switch.
#[gpui::test]
fn a_late_answer_for_the_previous_gateway_never_lands_on_the_account_pane(cx: &mut TestAppContext) {
    use eidola_app_core::{BalancesResult, CheckoutMint};
    use eidola_gui::account::AccountView;

    let _guard = probes_on();
    let stores = stub_stores(cx, |s| {
        s.config_state = Some(probe_config_state());
        s.backends = gateways_fixture();
    });
    cx.update(|cx| {
        stores.config.update(cx, |c, _| {
            c.set_gateway_account_for_test(
                "staging",
                eidola_gui::stores::GatewayAccount {
                    account_id: Some("acct-staging".into()),
                    account_secret: Some("secret-staging".into()),
                    domain_separator: "ds".into(),
                },
            )
        })
    });
    let (window, view) = open_view(cx, |window, cx| {
        cx.new(|cx| AccountView::new(stores.clone(), window, cx))
    });
    view.update(cx, |v, cx| v.begin_checkout("price_1".into(), cx));
    let before = view.read_with(cx, |v, _| v.selection_generation_for_test());
    view.update(cx, |v, cx| v.select_gateway("staging", cx));
    view.read_with(cx, |v, _| {
        assert_eq!(
            v.checkout_pending(),
            None,
            "the switch drops the pending checkout"
        );
        assert!(v.selection_generation_for_test() > before);
    });

    // The seeded gateway's balance lands after the switch.
    cx.update(|cx| {
        stores.account.update(cx, |s, cx| {
            s.set_balances_for_test(
                eidola_app_core::EIDOLA_BACKEND_ID,
                BalancesResult {
                    available: 9_999_999,
                    pools: Vec::new(),
                    terms_outstanding: Vec::new(),
                    terms_upcoming: Vec::new(),
                },
                cx,
            )
        })
    });
    // And the checkout minted before the switch.
    view.update(cx, |v, cx| {
        v.land_checkout(
            before,
            Ok(CheckoutMint {
                url: "https://pay.example/old".into(),
                minted_for: "whoever".into(),
            }),
            cx,
        )
    });
    view.read_with(cx, |v, _| {
        assert!(v.checkout_error().is_none(), "it landed nowhere")
    });
    let entries = fresh_entries(cx, window);
    let balance = entries
        .iter()
        .find(|(n, _)| n == "settings/account/balance")
        .and_then(|(_, e)| e.value.clone())
        .map(|v| v.to_string())
        .unwrap_or_default();
    assert!(
        !balance.contains("9,999,999"),
        "the previous gateway's balance is not this page's: {balance:?}"
    );
}

/// **A gateway's models are grouped under it by name** — "Via <gateway>" —
/// in the shared picker, and pins are qualified with that gateway.
#[gpui::test]
fn each_gateways_models_are_grouped_under_its_name(cx: &mut TestAppContext) {
    use eidola_gui::loadable::Loadable;
    use eidola_gui::stores::BackendCatalog;

    let _guard = probes_on();
    let list = gateways_fixture();
    let model = |id: &str| ModelInfo {
        id: id.into(),
        sha256: None,
        tags: Vec::new(),
        context_length: 131_072,
        max_output_tokens: None,
        output_budget_class: None,
        capabilities: ModelCapabilities::default(),
        prompt_tiers: Vec::new(),
        prompt_credits_per_token: 0.53,
        completion_credits_per_token: 1.5,
        request_credits: None,
        availability: eidola_app_core::ModelAvailability::Available,
        architecture: None,
    };
    let catalogs = vec![
        BackendCatalog {
            backend: list[0].clone(),
            models: Loadable::loaded(vec![model("gemma4-31b")]),
        },
        BackendCatalog {
            backend: list[2].clone(),
            models: Loadable::loaded(vec![model("gemma4-31b@staging")]),
        },
    ];
    let stores = stub_stores(cx, |s| {
        s.config_state = Some(probe_config_state());
        s.backends = list.clone();
        s.backend_catalogs = Some(catalogs);
        s.templates = probe_templates();
        s.participants = Some(probe_participants());
    });
    let (window, view) = open_view(cx, |window, cx| {
        cx.new(|cx| TemplatesSettingsView::new(stores.clone(), window, cx))
    });
    cx.update_window(window, |_, window, cx| {
        view.update(cx, |v, cx| v.begin_edit("tmpl-research", window, cx));
    })
    .unwrap();
    view.update(cx, |v, cx| v.toggle_router_picker(cx));
    let entries = fresh_entries(cx, window);
    let labels: Vec<String> = entries
        .iter()
        .filter(|(n, _)| n.starts_with("settings/templates/editor/router/option/"))
        .map(|(_, e)| e.label.to_string())
        .collect();
    assert!(
        labels.iter().any(|l| l.ends_with("· Via Eidola")),
        "{labels:?}"
    );
    assert!(
        labels.iter().any(|l| l.ends_with("· Via staging")),
        "{labels:?}"
    );
}

/// A model that is not Eidola's file affords Forget and never Delete, and a
/// changed one affords Accept and nothing that would load it.
#[gpui::test]
fn an_external_or_changed_model_affords_only_what_it_can_do(cx: &mut TestAppContext) {
    use eidola_gui::backends_settings::BackendsSettingsView;

    let _guard = probes_on();
    let mut state = local_models_fixture();
    state.models.truncate(1);
    state.models[0].origin = eidola_app_core::LocalModelOrigin::External;
    let mut changed = state.models[0].clone();
    changed.id = "tiny-c@local".into();
    changed.slug = "tiny-c".into();
    changed.display_name = "Tiny C".into();
    changed.integrity = Some(eidola_app_core::LocalModelIntegrity::Changed {
        found_sha256: "b".repeat(64),
    });
    state.models.push(changed);
    let stores = stub_stores(cx, |s| {
        s.config_state = Some(probe_config_state());
        s.eidola_trust = Some(probe_eidola_trust());
        s.backends = backends_fixture();
        s.local_models = Some(state);
    });
    let (window, view) = open_view(cx, |window, cx| {
        cx.new(|cx| BackendsSettingsView::new(stores, window, cx))
    });
    view.update(cx, |v, cx| v.open_backend("local", cx));
    let names = fresh_names(cx, window);
    for (present, name) in [
        (true, "settings/backends/local/installed/0/load"),
        (true, "settings/backends/local/installed/0/forget"),
        (false, "settings/backends/local/installed/0/delete"),
        (true, "settings/backends/local/installed/1/accept"),
        (true, "settings/backends/local/installed/1/forget"),
        (false, "settings/backends/local/installed/1/load"),
    ] {
        assert_eq!(
            names.contains(&name.to_string()),
            present,
            "{name}: {names:?}"
        );
    }
    probe::set_probes_enabled(false);
}

/// **The Local detail says each added model's state and offers what that
/// state allows**: a changed file shows the hash it was accepted with and the
/// one found now (short in the name, whole in the value) beside Accept; what
/// detection found is grouped by where it was found, each with Add; the
/// folders detection also reads carry Remove. A refusal stands under the row
/// it was about, worded in the reader's language.
#[gpui::test]
fn the_local_detail_shows_states_hashes_detection_and_refusals(cx: &mut TestAppContext) {
    use eidola_app_core::error::AppError;
    use eidola_app_core::{
        DetectedLocalModel, LocalModelIntegrity, LocalModelSource, LocalModelSpec,
    };
    use eidola_gui::backends_settings::BackendsSettingsView;
    use eidola_gui::stores::LocalOp;

    let _guard = probes_on();
    let mut state = local_models_fixture();
    state.models[0].sha256 = Some("a".repeat(64));
    state.models[0].integrity = Some(LocalModelIntegrity::Changed {
        found_sha256: "b".repeat(64),
    });
    state.folders = vec!["/Users/reader/models".into()];
    let found = |source, locator: &str, name: &str| DetectedLocalModel {
        spec: LocalModelSpec {
            source,
            root: None,
            locator: locator.into(),
        },
        path: format!("/somewhere/{locator}"),
        parts: 1,
        size_bytes: 1_000_000_000,
        display_name: name.into(),
        architecture: Some("llama".into()),
        quantization: Some("Q4_K_M".into()),
        added_as: None,
    };
    let detected = vec![
        found(LocalModelSource::Folder, "f.gguf", "In a folder"),
        found(LocalModelSource::Ollama, "llama3:latest", "From Ollama"),
    ];
    let stores = stub_stores(cx, |s| {
        s.config_state = Some(probe_config_state());
        s.backends = backends_fixture();
        s.local_models = Some(state);
        s.detected_local_models = Some(detected);
    });
    let (window, view) = open_view(cx, |window, cx| {
        cx.new(|cx| BackendsSettingsView::new(stores.clone(), window, cx))
    });
    view.update(cx, |v, cx| v.open_backend("local", cx));

    let entries = fresh_entries(cx, window);
    let names: Vec<&String> = entries.iter().map(|(n, _)| n).collect();
    for (present, name) in [
        (true, "settings/backends/local/installed/0/accept"),
        (true, "settings/backends/local/installed/0/verify"),
        (true, "settings/backends/local/installed/0/forget"),
        (false, "settings/backends/local/installed/0/load"),
        (true, "settings/backends/local/found/0/add"),
        (true, "settings/backends/local/found/1/add"),
        (true, "settings/backends/local/folders/0/remove"),
    ] {
        assert_eq!(
            names.iter().any(|n| *n == name),
            present,
            "{name}: {names:?}"
        );
    }
    assert_probe_value(
        &entries,
        "settings/backends/local/installed/0/accepted",
        gpui::Role::Label,
        "Accepted: sha256:aaaaaaaaaaaa…",
        &"a".repeat(64),
    );
    assert_probe_value(
        &entries,
        "settings/backends/local/installed/0/found",
        gpui::Role::Label,
        "Found now: sha256:bbbbbbbbbbbb…",
        &"b".repeat(64),
    );
    // Grouped by where it was found, Ollama ahead of the reader's folders,
    // while each probe keeps the index detection gave it.
    let y = |name: &str| {
        entries
            .iter()
            .find(|(n, _)| n == name)
            .unwrap_or_else(|| panic!("{name} painted"))
            .1
            .bounds
            .origin
            .y
    };
    assert!(
        y("settings/backends/local/found/1/add") < y("settings/backends/local/found/0/add"),
        "Ollama's group is listed before the folders'"
    );

    // A refused accept stands under its row, in the reader's language.
    cx.update(|cx| {
        stores.local_models.update(cx, |s, cx| {
            s.set_op_error_for_test(
                LocalOp::Model("tiny-a@local".into()),
                AppError::LocalModelChanged {
                    model: "tiny-a@local".into(),
                    accepted_sha256: "b".repeat(64),
                    found_sha256: "c".repeat(64),
                },
                cx,
            )
        })
    });
    cx.update(|cx| eidola_gui::i18n::apply("fr", cx));
    let entries = fresh_entries(cx, window);
    assert_probe(
        &entries,
        "settings/backends/local/installed/0/refused",
        gpui::Role::Alert,
        "Tiny A\u{a0}: Le fichier contient désormais sha256:cccccccccccc…, et non sha256:bbbbbbbbbbbb…, qui avait été accepté. Acceptez le nouveau fichier pour l’utiliser.",
    );
    cx.update(|cx| eidola_gui::i18n::apply("en", cx));

    // Dismissed, it is gone.
    cx.update_window(window, |_, window, cx| {
        view.update(cx, |v, cx| {
            v.dismiss_local_error(&LocalOp::Model("tiny-a@local".into()), window, cx)
        })
    })
    .unwrap();
    let names = fresh_names(cx, window);
    assert!(
        !names.contains(&"settings/backends/local/installed/0/refused".to_string()),
        "a dismissed refusal goes: {names:?}"
    );
}

/// **Refusals that stand together each stand under a name of their own.** A
/// band's probe name is its element id, and its × derives its own from it, so
/// two bands under one name are one element to gpui (shared interaction state,
/// so one × can go inert) and one node to AT. Two refused downloads no row
/// remembers each stand under the URL row, and a failed row can carry a
/// refused verb and a refused re-download at once: four bands, four names,
/// and each × dismisses its own.
#[gpui::test]
fn local_refusals_that_stand_together_each_have_a_name_of_their_own(cx: &mut TestAppContext) {
    use eidola_app_core::{LocalModelInfo, LocalModelStatus, LocalModelsState};
    use eidola_gui::backends_settings::BackendsSettingsView;
    use eidola_gui::stores::{LocalModelsStore, LocalOp};

    let _guard = probes_on();
    let url = "https://example.com/wisp.gguf";
    let failed = LocalModelInfo {
        id: "wisp@local".into(),
        slug: "wisp".into(),
        display_name: "Wisp".into(),
        file_name: "wisp.gguf".into(),
        size_bytes: None,
        source_url: Some(url.into()),
        status: LocalModelStatus::Available,
        last_error: Some("HTTP 500".into()),
        failure: None,
        on_disk: false,
        spec: None,
        origin: eidola_app_core::LocalModelOrigin::Managed,
        path: None,
        sha256: None,
        integrity: None,
    };
    let stores = stub_stores(cx, |s| {
        s.config_state = Some(probe_config_state());
        s.backends = backends_fixture();
        s.local_models = Some(LocalModelsState {
            engine_path: None,
            models: vec![failed],
            folders: Vec::new(),
        });
    });
    let (window, view) = open_view(cx, |window, cx| {
        cx.new(|cx| BackendsSettingsView::new(stores.clone(), window, cx))
    });
    view.update(cx, |v, cx| v.open_backend("local", cx));
    let refusal = |what: &str| AppError::LocalModel {
        message: format!("{what} was refused"),
    };
    // Listed in the store's order, which is by transfer identity.
    let unclaimed = [
        LocalOp::Download(LocalModelsStore::download_key("nor this")),
        LocalOp::Download(LocalModelsStore::download_key("not a url")),
    ];
    cx.update(|cx| {
        stores.local_models.update(cx, |s, cx| {
            s.set_op_error_for_test(LocalOp::Model("wisp@local".into()), refusal("Dismiss"), cx);
            s.set_op_error_for_test(
                LocalOp::Download(LocalModelsStore::download_key(url)),
                refusal("Retry"),
                cx,
            );
            for op in &unclaimed {
                s.set_op_error_for_test(op.clone(), refusal("A download"), cx);
            }
        })
    });

    let entries = fresh_entries(cx, window);
    let alerts: Vec<&String> = entries
        .iter()
        .filter(|(n, e)| e.role == gpui::Role::Alert && n.contains("/refused"))
        .map(|(n, _)| n)
        .collect();
    assert_eq!(
        alerts,
        [
            "settings/backends/local/installed/0/download/refused",
            "settings/backends/local/installed/0/refused",
            "settings/backends/local/url/refused/0",
            "settings/backends/local/url/refused/1",
        ],
        "every band that stands has a name, and so an element, of its own"
    );
    let dismissals = entries
        .iter()
        .filter(|(n, _)| n.contains("/refused") && n.ends_with("/dismiss"))
        .count();
    assert_eq!(dismissals, 4, "and so does each band's ×");
    // Two refused downloads stand under one heading, so each says which
    // paste it was for — in the band and on its ×.
    for (i, pasted) in ["nor this", "not a url"].iter().enumerate() {
        assert_probe(
            &entries,
            &format!("settings/backends/local/url/refused/{i}/dismiss"),
            gpui::Role::Button,
            &format!("Dismiss the message about {pasted}"),
        );
        let (_, band) = entries
            .iter()
            .find(|(n, _)| *n == format!("settings/backends/local/url/refused/{i}"))
            .expect("the band");
        assert!(
            band.label.starts_with(&format!("{pasted}: ")),
            "the band is named for its paste: {:?}",
            band.label
        );
    }

    // Each × dismisses its own band, and only its own.
    click_probe(cx, window, "settings/backends/local/url/refused/1/dismiss");
    stores.local_models.read_with(cx, |s, _| {
        assert!(s.op_error(&unclaimed[0]).is_some(), "the other band stands");
        assert!(
            s.op_error(&unclaimed[1]).is_none(),
            "the second band's × dismissed the second band"
        );
    });
    click_probe(cx, window, "settings/backends/local/url/refused/0/dismiss");
    stores.local_models.read_with(cx, |s, _| {
        assert!(
            s.op_error(&unclaimed[0]).is_none(),
            "and the first's, the first"
        );
    });
    click_probe(
        cx,
        window,
        "settings/backends/local/installed/0/download/refused/dismiss",
    );
    stores.local_models.read_with(cx, |s, _| {
        assert!(
            s.op_error(&LocalOp::Download(LocalModelsStore::download_key(url)))
                .is_none(),
            "the row's download band goes"
        );
        assert!(
            s.op_error(&LocalOp::Model("wisp@local".into())).is_some(),
            "and its verb's band stands"
        );
    });
}

/// **What a backends surface paints as a warning or a state, it also says.**
/// A list row is one control, so its accessible value carries the note that
/// asks a sighted reader to open it (trust overrides on Eidola, models that
/// need attention on Local). And a state painted beside controls whose names
/// do not carry it is a node of its own: each Eidola trust row's status (the
/// base URL's naming the URL in use), the dropped build pin's "not trusted",
/// and a detected file's facts and what it was added as.
#[gpui::test]
fn what_the_backends_pane_paints_as_a_warning_it_also_says(cx: &mut TestAppContext) {
    use eidola_app_core::{
        DetectedLocalModel, LocalModelIntegrity, LocalModelSource, LocalModelSpec,
    };
    use eidola_gui::backends_settings::BackendsSettingsView;

    let _guard = probes_on();
    let mut trust = probe_eidola_trust();
    trust.base_url = "https://staging.eidola.example/v1".into();
    trust.base_url_is_override = true;
    trust.trusted_measurements = vec![eidola_app_core::LaunchIdentity::SevSnp {
        measurement: "9".repeat(96),
        host_data: "0".repeat(64),
        guest_policy: "0x30133".into(),
    }];
    trust.trusted_measurements_are_override = true;
    trust.has_hardware_root_ca = true;
    trust.hardware_root_ca_pem =
        Some("-----BEGIN CERTIFICATE-----\nMIIBcustomroot\n-----END CERTIFICATE-----".into());
    let pin_summary = {
        // The line's own short form: launch digest and HOST_DATA, each
        // middle-truncated.
        let (image, config) = trust.pinned_measurement.digests();
        let short = |h: &str| format!("{}…{}", &h[..6], &h[h.len() - 6..]);
        format!("{} · {}", short(image), short(config))
    };
    let mut state = local_models_fixture();
    state.models[0].sha256 = Some("a".repeat(64));
    state.models[0].integrity = Some(LocalModelIntegrity::Changed {
        found_sha256: "b".repeat(64),
    });
    let detected = vec![
        DetectedLocalModel {
            spec: LocalModelSpec {
                source: LocalModelSource::Folder,
                root: Some("/Users/reader/models".into()),
                locator: "f.gguf".into(),
            },
            path: "/Users/reader/models/f.gguf".into(),
            parts: 1,
            size_bytes: 1_000_000_000,
            display_name: "In a folder".into(),
            architecture: Some("llama".into()),
            quantization: Some("Q4_K_M".into()),
            added_as: None,
        },
        DetectedLocalModel {
            spec: LocalModelSpec {
                source: LocalModelSource::File,
                root: None,
                locator: "/tmp/g.gguf".into(),
            },
            path: "/tmp/g.gguf".into(),
            parts: 1,
            size_bytes: 2_000_000_000,
            display_name: "A file".into(),
            architecture: None,
            quantization: None,
            added_as: Some("g@local".into()),
        },
    ];
    let stores = stub_stores(cx, |s| {
        s.config_state = Some(probe_config_state());
        s.eidola_trust = Some(trust);
        s.backends = backends_fixture();
        s.local_models = Some(state);
        s.detected_local_models = Some(detected);
    });
    let (window, view) = open_view(cx, |window, cx| {
        cx.new(|cx| BackendsSettingsView::new(stores, window, cx))
    });

    let entries = fresh_entries(cx, window);
    assert_probe_value(
        &entries,
        "settings/backends/row/eidola",
        gpui::Role::Button,
        "Eidola",
        "Eidola service · On · Trust overrides active",
    );
    assert_probe_value(
        &entries,
        "settings/backends/row/local",
        gpui::Role::Button,
        "Local",
        "On this computer · 2 models, 1 loaded · 1 needs attention",
    );
    assert_probe_value(
        &entries,
        "settings/backends/row/my-box",
        gpui::Role::Button,
        "My box",
        "OpenAI-compatible server · http://192.168.1.20:8000",
    );

    view.update(cx, |v, cx| v.open_backend("eidola", cx));
    let entries = fresh_entries(cx, window);
    assert_probe_value(
        &entries,
        "settings/backends/eidola/url/status",
        gpui::Role::Label,
        "Base URL: Override — the built-in pin is https://eidola.example/v1.",
        "https://staging.eidola.example/v1",
    );
    assert_probe(
        &entries,
        "settings/backends/eidola/measurements/status",
        gpui::Role::Label,
        "Trusted measurements: 1 user-trusted measurement — overriding the pin.",
    );
    assert_probe(
        &entries,
        "settings/backends/eidola/measurements/pin/status",
        gpui::Role::Label,
        &format!("{pin_summary}: pin — not trusted"),
    );
    assert_probe(
        &entries,
        "settings/backends/eidola/ca/root/status",
        gpui::Role::Label,
        "Hardware root CA: Custom certificate — overriding the AMD/Intel vendor chain.",
    );
    assert_probe(
        &entries,
        "settings/backends/eidola/ca/intermediate/status",
        gpui::Role::Label,
        "Intermediate CA: Built-in AMD/Intel vendor chain.",
    );

    view.update(cx, |v, cx| v.open_backend("local", cx));
    let entries = fresh_entries(cx, window);
    assert_probe_value(
        &entries,
        "settings/backends/local/found/0/file",
        gpui::Role::Label,
        "In a folder",
        "1.00 GB · Q4_K_M · llama · /Users/reader/models/f.gguf",
    );
    assert_probe_value(
        &entries,
        "settings/backends/local/found/1/file",
        gpui::Role::Label,
        "A file",
        "2.00 GB · /tmp/g.gguf",
    );
    assert_probe(
        &entries,
        "settings/backends/local/found/1/added",
        gpui::Role::Label,
        "Added as g@local",
    );
}

/// **A detected file's add is keyed by the whole spec, its root included.**
/// The same relative file in two of the reader's folders is two files: each
/// keeps its own Add, and a refusal of one stands under that one alone.
#[gpui::test]
fn the_same_file_name_in_two_folders_is_two_adds(cx: &mut TestAppContext) {
    use eidola_app_core::error::AppError;
    use eidola_app_core::{DetectedLocalModel, LocalModelSource, LocalModelSpec};
    use eidola_gui::backends_settings::BackendsSettingsView;
    use eidola_gui::stores::{LocalModelsStore, LocalOp};

    let _guard = probes_on();
    let in_folder = |root: &str| DetectedLocalModel {
        spec: LocalModelSpec {
            source: LocalModelSource::Folder,
            root: Some(root.into()),
            locator: "model.gguf".into(),
        },
        path: format!("{root}/model.gguf"),
        parts: 1,
        size_bytes: 1_000_000_000,
        display_name: "Model".into(),
        architecture: None,
        quantization: None,
        added_as: None,
    };
    let detected = vec![in_folder("/Users/reader/a"), in_folder("/Users/reader/b")];
    let (first, second) = (detected[0].spec.clone(), detected[1].spec.clone());
    assert_ne!(
        LocalModelsStore::add_key(&first),
        LocalModelsStore::add_key(&second),
        "two roots, two operations"
    );
    let stores = stub_stores(cx, |s| {
        s.config_state = Some(probe_config_state());
        s.backends = backends_fixture();
        s.local_models = Some(local_models_fixture());
        s.detected_local_models = Some(detected);
    });
    let (window, view) = open_view(cx, |window, cx| {
        cx.new(|cx| BackendsSettingsView::new(stores.clone(), window, cx))
    });
    view.update(cx, |v, cx| v.open_backend("local", cx));
    cx.update(|cx| {
        stores.local_models.update(cx, |s, cx| {
            s.set_op_error_for_test(
                LocalOp::Add(LocalModelsStore::add_key(&second)),
                AppError::LocalModel {
                    message: "unreadable".into(),
                },
                cx,
            )
        })
    });
    let names = fresh_names(cx, window);
    for (present, name) in [
        (true, "settings/backends/local/found/0/add"),
        (true, "settings/backends/local/found/1/add"),
        (false, "settings/backends/local/found/0/refused"),
        (true, "settings/backends/local/found/1/refused"),
    ] {
        assert_eq!(
            names.iter().any(|n| n == name),
            present,
            "{name}: {names:?}"
        );
    }
}

/// **Nothing added is said, not shown as a blank**, and the Local detail
/// still offers every way to add one.
#[gpui::test]
fn an_empty_local_detail_says_so_and_offers_every_way_in(cx: &mut TestAppContext) {
    use eidola_gui::backends_settings::BackendsSettingsView;

    let _guard = probes_on();
    let mut state = local_models_fixture();
    state.models.clear();
    let stores = stub_stores(cx, |s| {
        s.config_state = Some(probe_config_state());
        s.backends = backends_fixture();
        s.local_models = Some(state);
    });
    let (window, view) = open_view(cx, |window, cx| {
        cx.new(|cx| BackendsSettingsView::new(stores, window, cx))
    });
    view.update(cx, |v, cx| v.open_backend("local", cx));
    let entries = fresh_entries(cx, window);
    assert_probe(
        &entries,
        "settings/backends/local/none",
        gpui::Role::Label,
        "No models added yet. Add one found on this computer, or download one from a URL.",
    );
    for name in [
        "settings/backends/local/find",
        "settings/backends/local/folders/add",
        "settings/backends/local/url/download",
    ] {
        assert!(entries.iter().any(|(n, _)| n == name), "{name} offered");
    }
}

/// **The list speaks the reader's language**: each row's kind and state, and
/// the way into the add flow.
#[gpui::test]
fn the_backends_list_speaks_the_readers_language(cx: &mut TestAppContext) {
    use eidola_gui::backends_settings::BackendsSettingsView;

    let _guard = probes_on();
    let stores = stub_stores(cx, |s| {
        s.config_state = Some(probe_config_state());
        s.backends = backends_fixture();
        s.local_models = Some(local_models_fixture());
    });
    let (window, _view) = open_view(cx, |window, cx| {
        cx.new(|cx| BackendsSettingsView::new(stores, window, cx))
    });
    cx.update(|cx| eidola_gui::i18n::apply("fr", cx));
    let entries = fresh_entries(cx, window);
    assert_probe_value(
        &entries,
        "settings/backends/row/local",
        gpui::Role::Button,
        "Local",
        "Sur cet ordinateur · 2 modèles, 1 chargé",
    );
    assert_probe(
        &entries,
        "settings/backends/add",
        gpui::Role::Button,
        "Ajouter un backend",
    );
    cx.update(|cx| eidola_gui::i18n::apply("en", cx));
}

/// The installed row for a failed download is a report, not a model: Load has
/// no file to open and Delete has no file to remove. It affords **Retry** (the
/// download the row remembers) and **Dismiss** (the report acknowledged) — and
/// where the row remembers no URL, only Dismiss, because a Retry with nothing
/// to re-run is the defect one door over.
#[gpui::test]
fn a_failed_download_row_affords_retry_and_dismiss(cx: &mut TestAppContext) {
    use eidola_gui::backends_settings::BackendsSettingsView;

    let _guard = probes_on();

    let failed = |source_url: Option<&str>| eidola_app_core::LocalModelInfo {
        id: "wisp@local".into(),
        slug: "wisp".into(),
        display_name: "Wisp".into(),
        file_name: "wisp.gguf".into(),
        size_bytes: None,
        source_url: source_url.map(str::to_string),
        status: eidola_app_core::LocalModelStatus::Available,
        last_error: Some("HTTP 500".into()),
        failure: None,
        on_disk: false,
        spec: None,
        origin: eidola_app_core::LocalModelOrigin::Managed,
        path: None,
        sha256: None,
        integrity: None,
    };

    let open = |cx: &mut TestAppContext, row: eidola_app_core::LocalModelInfo| {
        let mut state = local_models_fixture();
        state.models = vec![row];
        let stores = stub_stores(cx, |s| {
            s.config_state = Some(probe_config_state());
            s.eidola_trust = Some(probe_eidola_trust());
            s.backends = backends_fixture();
            s.local_models = Some(state);
        });
        let (window, view) = open_view(cx, |window, cx| {
            cx.new(|cx| BackendsSettingsView::new(stores, window, cx))
        });
        view.update(cx, |v, cx| v.open_backend("local", cx));
        fresh_names(cx, window)
    };

    let names = open(cx, failed(Some("https://example.com/wisp.gguf")));
    for expected in [
        "settings/backends/local/installed/0/retry",
        "settings/backends/local/installed/0/dismiss",
        // The error itself still stands beside them.
        "settings/backends/local/installed/0/error",
    ] {
        assert!(
            names.contains(&expected.to_string()),
            "failed-download probe {expected:?} missing; recorded: {names:?}"
        );
    }
    for absent in [
        "settings/backends/local/installed/0/load",
        "settings/backends/local/installed/0/delete",
    ] {
        assert!(
            !names.contains(&absent.to_string()),
            "{absent:?} can only fail on a row with no file: {names:?}"
        );
    }

    // No remembered URL, no Retry — the way out is still offered.
    let names = open(cx, failed(None));
    assert!(
        !names.contains(&"settings/backends/local/installed/0/retry".to_string()),
        "a row that remembers no download must not offer to re-run one: {names:?}"
    );
    assert!(
        names.contains(&"settings/backends/local/installed/0/dismiss".to_string()),
        "the report must always be dismissible: {names:?}"
    );

    probe::set_probes_enabled(false);
}

#[gpui::test]
fn eidola_trust_surface_probes_cover_editor_and_overrides(cx: &mut TestAppContext) {
    use eidola_gui::backends_settings::BackendsSettingsView;

    let _guard = probes_on();

    // An overridden trust bundle so the revert affordances render.
    let mut trust = probe_eidola_trust();
    trust.base_url = "https://staging.eidola.example/v1".into();
    trust.base_url_is_override = true;
    trust.trusted_measurements = vec![eidola_app_core::LaunchIdentity::SevSnp {
        measurement: "9d2bb3ef58af1e7c0c12f3b4a5d6e7f8901a2b3c4d5e6f708192a3b4c5d6e7f89d2bb3ef58af1e7c0c12f3b4a5d6e7f8".into(),
        host_data: "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef".into(),
        guest_policy: "0x30133".into(),
    }];
    trust.trusted_measurements_are_override = true;
    // Root CA overridden (with a viewable PEM) so the view/copy + Clear verbs
    // render; intermediate left at the pin (only the Set textarea shows there).
    trust.has_hardware_root_ca = true;
    trust.hardware_root_ca_pem =
        Some("-----BEGIN CERTIFICATE-----\nMIIBcustomroot\n-----END CERTIFICATE-----".into());

    let stores = stub_stores(cx, |s| {
        s.config_state = Some(probe_config_state());
        s.eidola_trust = Some(trust);
        s.backends = backends_fixture();
    });
    let (window, view) = open_view(cx, move |window, cx| {
        cx.new(|cx| BackendsSettingsView::new(stores, window, cx))
    });

    view.update(cx, |v, cx| v.open_backend("eidola", cx));

    // At rest with an active override: the warning band, the base-URL Change
    // affordance, both revert-to-pin verbs, and every trust row's resting
    // affordances — nothing hides behind a disclosure. The *inputs* (add
    // field, CA textareas) stay out of the tree until revealed on demand.
    let names = fresh_names(cx, window);
    for expected in [
        "settings/backends/eidola/trust-warning",
        "settings/backends/eidola/url/change",
        "settings/backends/eidola/url/revert-to-pin",
        "settings/backends/eidola/measurements/revert",
        // The override measurement line: copyable (full triple) + untrustable.
        "settings/backends/eidola/measurements/0/copy",
        "settings/backends/eidola/measurements/0/untrust",
        // The build pin (dropped by the override): auditable + re-addable.
        "settings/backends/eidola/measurements/pin/copy",
        "settings/backends/eidola/measurements/pin/trust",
        // The add-input reveal + the Record cross-link.
        "settings/backends/eidola/measurements/trust-new",
        "settings/backends/eidola/open-record",
        // Root CA override: copyable, replaceable, clearable.
        "settings/backends/eidola/ca/root/copy",
        "settings/backends/eidola/ca/root/change",
        "settings/backends/eidola/ca/root/clear",
        // Intermediate CA at the pin: just the set-custom reveal.
        "settings/backends/eidola/ca/intermediate/change",
    ] {
        assert!(
            names.contains(&expected.to_string()),
            "eidola trust-surface probe {expected:?} missing: {names:?}"
        );
    }
    for absent in [
        // The inputs reveal on demand — not in the tree at rest.
        "settings/backends/eidola/measurements/add",
        "settings/backends/eidola/measurements/add/submit",
        "settings/backends/eidola/ca/root/input",
        "settings/backends/eidola/ca/root/set",
        "settings/backends/eidola/ca/intermediate/input",
        // Pinned intermediate CA: nothing to copy or clear.
        "settings/backends/eidola/ca/intermediate/copy",
        "settings/backends/eidola/ca/intermediate/clear",
        // No raw PEM dump in Settings (the Copy verb carries it).
        "settings/backends/eidola/ca/root/current",
        // The disclosure is gone.
        "settings/backends/eidola/advanced/toggle",
    ] {
        assert!(
            !names.contains(&absent.to_string()),
            "{absent:?} must not render at rest: {names:?}"
        );
    }

    // The warning band (role Alert) names exactly which values are overridden.
    let entries = probe::window_entries(window.window_id().as_u64());
    let band = entries
        .iter()
        .find(|(n, _)| n == "settings/backends/eidola/trust-warning")
        .expect("trust warning band recorded");
    assert_eq!(band.1.role, gpui::Role::Alert);
    let label = band.1.label.to_string();
    for named in ["base URL", "trusted measurements", "hardware root CA"] {
        assert!(
            label.contains(named),
            "warning band must name {named:?}; label: {label:?}"
        );
    }

    // Revealing the add input swaps in the field + submit/cancel and retires
    // the reveal verb (edit-in-place).
    cx.update_window(window, |_, window, cx| {
        view.update(cx, |v, cx| v.begin_add_measurement(window, cx));
    })
    .unwrap();
    let names = fresh_names(cx, window);
    for expected in [
        "settings/backends/eidola/measurements/add",
        "settings/backends/eidola/measurements/add/submit",
        "settings/backends/eidola/measurements/add/cancel",
    ] {
        assert!(
            names.contains(&expected.to_string()),
            "revealed add-measurement probe {expected:?} missing: {names:?}"
        );
    }
    assert!(
        !names.contains(&"settings/backends/eidola/measurements/trust-new".to_string()),
        "the reveal verb retires while the input is open: {names:?}"
    );
    view.update(cx, |v, cx| v.cancel_add_measurement(cx));

    // Revealing a CA editor swaps in that row's textarea + Set/Cancel; the
    // other CA row is untouched.
    cx.update_window(window, |_, window, cx| {
        view.update(cx, |v, cx| {
            v.begin_edit_ca(eidola_gui::backends_settings::CaKind::Root, window, cx)
        });
    })
    .unwrap();
    let names = fresh_names(cx, window);
    for expected in [
        "settings/backends/eidola/ca/root/input",
        "settings/backends/eidola/ca/root/set",
        "settings/backends/eidola/ca/root/cancel",
    ] {
        assert!(
            names.contains(&expected.to_string()),
            "revealed CA editor probe {expected:?} missing: {names:?}"
        );
    }
    assert!(
        !names.contains(&"settings/backends/eidola/ca/intermediate/input".to_string()),
        "editing one CA must not reveal the other's textarea: {names:?}"
    );
    view.update(cx, |v, cx| v.cancel_edit_ca(cx));

    // Entering the base-URL editor swaps in the input + save/cancel.
    cx.update_window(window, |_, window, cx| {
        view.update(cx, |v, cx| v.begin_edit_base_url(window, cx));
    })
    .unwrap();
    let names = fresh_names(cx, window);
    for expected in [
        "settings/backends/eidola/url/base-url",
        "settings/backends/eidola/url/save",
        "settings/backends/eidola/url/cancel",
    ] {
        assert!(
            names.contains(&expected.to_string()),
            "eidola url-editor probe {expected:?} missing: {names:?}"
        );
    }

    probe::set_probes_enabled(false);
}

/// The pinned (no-override) measurement is auditable — its full value is
/// copyable — but **not** untrustable (removing the build root is meaningless;
/// this was the no-op "Untrust" bug). The pin-not-trusted line's Trust verb
/// only appears when an override has actually dropped the pin.
#[gpui::test]
fn eidola_pinned_measurement_copyable_not_untrustable(cx: &mut TestAppContext) {
    use eidola_gui::backends_settings::BackendsSettingsView;

    let _guard = probes_on();

    // Non-override trust: the resolved set is the single build pin.
    let stores = stub_stores(cx, |s| {
        s.config_state = Some(probe_config_state());
        s.eidola_trust = Some(probe_eidola_trust());
        s.backends = backends_fixture();
    });
    let (window, view) = open_view(cx, move |window, cx| {
        cx.new(|cx| BackendsSettingsView::new(stores, window, cx))
    });

    view.update(cx, |v, cx| v.open_backend("eidola", cx));

    // The measurement lines are always visible — no disclosure to expand.
    let names = fresh_names(cx, window);

    assert!(
        names.contains(&"settings/backends/eidola/measurements/pin/copy".to_string()),
        "the pinned measurement must be copyable for audit: {names:?}"
    );
    for absent in [
        // No Untrust anywhere — not on the pin card, not on a phantom index.
        "settings/backends/eidola/measurements/pin/untrust",
        "settings/backends/eidola/measurements/0/untrust",
        // Trust (re-add) only shows when an override dropped the pin.
        "settings/backends/eidola/measurements/pin/trust",
    ] {
        assert!(
            !names.contains(&absent.to_string()),
            "pinned measurement must not carry {absent:?}: {names:?}"
        );
    }

    probe::set_probes_enabled(false);
}

#[gpui::test]
fn backends_pane_add_form_probes_appear_per_kind(cx: &mut TestAppContext) {
    use eidola_gui::backends_settings::{AddKind, BackendsSettingsView};

    let _guard = probes_on();

    let stores = stub_stores(cx, |s| {
        s.backends = backends_fixture();
    });
    let (window, view) = open_view(cx, |window, cx| {
        cx.new(|cx| BackendsSettingsView::new(stores, window, cx))
    });

    // Open the OpenAI form: id + url + key inputs plus submit/cancel.
    cx.update_window(window, |_, window, cx| {
        view.update(cx, |v, cx| v.begin_add(AddKind::OpenAi, window, cx));
    })
    .unwrap();
    let names = fresh_names(cx, window);
    for expected in [
        "settings/backends/add/id",
        "settings/backends/add/url",
        "settings/backends/add/key",
        "settings/backends/add/submit",
        "settings/backends/add/cancel",
    ] {
        assert!(
            names.contains(&expected.to_string()),
            "openai add-form probe {expected:?} missing: {names:?}"
        );
    }

    probe::set_probes_enabled(false);
}

// ---------------------------------------------------------------------------
// Participants view + Space Templates pane probes
// ---------------------------------------------------------------------------

fn probe_participants() -> (String, Vec<ParticipantInfo>) {
    let you = ParticipantInfo {
        id: eidola_app_core::HUMAN_PARTICIPANT_ID.into(),
        scope: "global".into(),
        source: eidola_app_core::ParticipantSource::Referenced,
        kind: eidola_app_core::ParticipantKind::Human,
        // The **wire** label task 64 seeds — every surface that shows this row
        // must map it back to "You" through the shared presentation rule.
        label: "User".into(),
        model_ref: None,
        model_notices: Vec::new(),
        system_prompt: None,
        notify_policy: "explicit".into(),
        role: "member".into(),
        seed: None,
        reference: Some(ParticipantReference {
            base_label: "User".into(),
            base_model_ref: None,
            base_system_prompt: None,
            base_notify_policy: "explicit".into(),
            override_label: None,
            override_model_ref: None,
            override_system_prompt: None,
            override_notify_policy: None,
        }),
        reasoning_effort: None,
    };
    let agent = ParticipantInfo {
        id: "agent-1".into(),
        scope: "space".into(),
        source: eidola_app_core::ParticipantSource::Owned,
        kind: eidola_app_core::ParticipantKind::Agent,
        label: "Assistant".into(),
        model_ref: Some("gemma4-31b".into()),
        model_notices: Vec::new(),
        system_prompt: Some("Be concise.".into()),
        notify_policy: "human".into(),
        role: "member".into(),
        seed: None,
        reference: None,
        reasoning_effort: None,
    };
    ("demo".into(), vec![you, agent])
}

/// Open a space window with the inspector open over a space whose membership is
/// the fixture above — the Participants section's home since wave 26.3.
fn open_participants_inspector(
    cx: &mut TestAppContext,
) -> (AnyWindowHandle, Entity<eidola_gui::space_view::SpaceView>) {
    let stores = participants_inspector_stores(cx);
    open_participants_inspector_with(cx, stores)
}

/// **A model choice's notices sit on the participant's row**, closed or
/// open, each as a labelled line: a followed tag that moved, a pin with newer
/// weights, a retirement announced or passed, retired weights. A notice found
/// only by opening an editor is not given.
#[gpui::test]
fn space_inspector_a_participants_model_notices_are_on_its_row(cx: &mut TestAppContext) {
    use eidola_app_core::model_catalog::ModelNotice;
    let _guard = probes_on();
    let (space, mut roster) = probe_participants();
    roster[1].model_notices = vec![
        ModelNotice::Updated {
            tag: "gemma4-31b".into(),
            previous_sha256: "1".repeat(64),
            current_sha256: "2".repeat(64),
        },
        ModelNotice::NewerAvailable {
            tag: "gemma4-31b".into(),
            newer_sha256: "3".repeat(64),
        },
        ModelNotice::Retiring {
            retire_after: "2027-06-01".into(),
            past: false,
        },
        ModelNotice::Retiring {
            retire_after: "2026-01-01".into(),
            past: true,
        },
        ModelNotice::Retired,
    ];
    let stores = stub_stores(cx, |s| {
        s.config_state = Some(probe_config_state());
        s.participants = Some((space, roster));
    });
    let (window, _view) = open_participants_inspector_with(cx, stores);
    let entries = fresh_entries(cx, window);
    for (i, label) in [
        "Model updated: gemma4-31b now names newer weights.",
        "Newer weights are available as gemma4-31b. This agent stays on the ones it is pinned to.",
        "These weights retire after Jun 1, 2027.",
        "These weights were due to retire on Jan 1, 2026. Choose another model.",
        "These weights are retired. Choose another model.",
    ]
    .into_iter()
    .enumerate()
    {
        assert_probe(
            &entries,
            &format!("space/inspector/participants/agent-1/notice/{i}"),
            gpui::Role::Label,
            label,
        );
    }
    // A participant with nothing to be told gets no line.
    assert!(
        !entries.iter().any(|(n, _)| n.starts_with(&format!(
            "space/inspector/participants/{}/notice/",
            eidola_app_core::HUMAN_PARTICIPANT_ID
        ))),
        "the human has no model and no notice"
    );
}

/// **An on-device model's one notice says what moved: its file.** A local
/// participant whose last answer came from other bytes than the file its row
/// accepts now is told so on its row, in the reader's language, with Dismiss
/// beside it — the same door an Eidola tag's update is dismissed through.
#[gpui::test]
fn space_inspector_a_local_models_updated_notice_names_its_file(cx: &mut TestAppContext) {
    use eidola_app_core::model_catalog::ModelNotice;
    let _guard = probes_on();
    let (space, mut roster) = probe_participants();
    roster[1].model_ref = Some("llama3:latest@local".into());
    roster[1].model_notices = vec![ModelNotice::Updated {
        tag: "llama3:latest".into(),
        previous_sha256: "1".repeat(64),
        current_sha256: "2".repeat(64),
    }];
    let stores = stub_stores(cx, |s| {
        s.config_state = Some(probe_config_state());
        s.participants = Some((space, roster));
    });
    let (window, _view) = open_participants_inspector_with(cx, stores);
    let entries = fresh_entries(cx, window);
    assert_probe(
        &entries,
        "space/inspector/participants/agent-1/notice/0",
        gpui::Role::Label,
        "Model updated: llama3:latest is a different file from the one this agent last answered with.",
    );
    assert!(
        entries
            .iter()
            .any(|(n, _)| n == "space/inspector/participants/agent-1/notice/0/dismiss"),
        "the notice is dismissible"
    );

    cx.update(|cx| eidola_gui::i18n::apply("fr", cx));
    let entries = fresh_entries(cx, window);
    assert_probe(
        &entries,
        "space/inspector/participants/agent-1/notice/0",
        gpui::Role::Label,
        "Modèle mis à jour\u{a0}: llama3:latest est un autre fichier que celui de la dernière réponse de cet agent.",
    );
    cx.update(|cx| eidola_gui::i18n::apply("en", cx));
}

/// **A notebook's owner carries no Remove** (task 36; Codex review, PR #279).
///
/// A notebook is a real space, so opening one renders its owner as an ordinary
/// referenced participant. Its membership is structural, though — the space
/// exists only for that agent and is where its `core` memory lives — so
/// app-core refuses to end it, and an affordance that could only be refused has
/// no business on the row. The space's own settings are what say which
/// participant that is.
#[gpui::test]
fn space_inspector_a_notebooks_owner_is_not_removable(cx: &mut TestAppContext) {
    let _guard = probes_on();
    let stores = stub_stores(cx, |s| {
        s.config_state = Some(probe_config_state());
        s.participants = Some(probe_participants());
        s.space_settings = Some((
            "demo".into(),
            eidola_app_core::SpaceSettings {
                notebook_owner_participant_id: Some("agent-1".into()),
                ..Default::default()
            },
        ));
    });
    let (window, view) = open_participants_inspector_with(cx, stores);

    cx.update_window(window, |_, window, cx| {
        view.update(cx, |v, cx| {
            v.inspector_toggle_participant("agent-1", window, cx)
        });
    })
    .unwrap();
    let names = fresh_names(cx, window);
    assert!(
        names.contains(&"space/inspector/participants/editor/save".to_string()),
        "the row is still an editor: {names:?}"
    );
    assert!(
        !names.contains(&"space/inspector/participants/agent-1/remove".to_string()),
        "a notebook's owner must not be offered removal from its own notebook: {names:?}"
    );
}

/// **A sub-space's owner carries no Remove either** — the other structural
/// membership, suppressed the same way and for the same shape of reason.
///
/// The owner row records who is answerable for the delegation, whose live-room
/// quota it counts against and who its report goes to; nothing can end it and
/// nothing can grant it back, so app-core refuses. An affordance that could
/// only be refused has no business on the row — and the space's own settings
/// are what say which participant that is, exactly as they do for a notebook.
///
/// Both arms, so this proves suppression rather than an empty roster: the
/// owner has no Remove, and an ordinary member of the same room keeps one.
#[gpui::test]
fn space_inspector_a_sub_spaces_owner_is_not_removable(cx: &mut TestAppContext) {
    let _guard = probes_on();
    let stores = stub_stores(cx, |s| {
        s.config_state = Some(probe_config_state());
        s.participants = Some(probe_participants());
        s.space_settings = Some((
            "demo".into(),
            eidola_app_core::SpaceSettings {
                subspace_owner_participant_id: Some("agent-1".into()),
                ..Default::default()
            },
        ));
    });
    let (window, view) = open_participants_inspector_with(cx, stores);

    cx.update_window(window, |_, window, cx| {
        view.update(cx, |v, cx| {
            v.inspector_toggle_participant("agent-1", window, cx)
        });
    })
    .unwrap();
    let names = fresh_names(cx, window);
    assert!(
        names.contains(&"space/inspector/participants/editor/save".to_string()),
        "the row is still an editor: {names:?}"
    );
    assert!(
        !names.contains(&"space/inspector/participants/agent-1/remove".to_string()),
        "a sub-space's owner must not be offered removal from the room it opened: {names:?}"
    );

    // The same roster, with the ownership pointing elsewhere: this agent is an
    // ordinary member of a delegated room, and keeps its Remove.
    let stores = stub_stores(cx, |s| {
        s.config_state = Some(probe_config_state());
        s.participants = Some(probe_participants());
        s.space_settings = Some((
            "demo".into(),
            eidola_app_core::SpaceSettings {
                subspace_owner_participant_id: Some("some-other-agent".into()),
                ..Default::default()
            },
        ));
    });
    let (window, view) = open_participants_inspector_with(cx, stores);
    cx.update_window(window, |_, window, cx| {
        view.update(cx, |v, cx| {
            v.inspector_toggle_participant("agent-1", window, cx)
        });
    })
    .unwrap();
    let names = fresh_names(cx, window);
    assert!(
        names.contains(&"space/inspector/participants/agent-1/remove".to_string()),
        "an ordinary member of a sub-space is removable like anyone else: {names:?}"
    );
}

fn participants_inspector_stores(cx: &mut TestAppContext) -> Stores {
    stub_stores(cx, |s| {
        s.config_state = Some(probe_config_state());
        s.participants = Some(probe_participants());
        s.space_settings = Some(("demo".into(), eidola_app_core::SpaceSettings::default()));
    })
}

fn open_participants_inspector_with(
    cx: &mut TestAppContext,
    stores: Stores,
) -> (AnyWindowHandle, Entity<eidola_gui::space_view::SpaceView>) {
    let (window, view) = open_view(cx, |window, cx| {
        cx.new(|cx| {
            SpaceView::new(
                stores,
                Some("demo".into()),
                WindowInput::new(cx),
                window,
                cx,
            )
        })
    });
    cx.update_window(window, |_, window, cx| {
        view.update(cx, |v, cx| v.set_inspector_open_for_test(true, window, cx))
    })
    .unwrap();
    cx.run_until_parked();
    (window, view)
}

#[gpui::test]
fn space_inspector_participants_probes_cover_rows_editor_and_add(cx: &mut TestAppContext) {
    let _guard = probes_on();
    let (window, view) = open_participants_inspector(cx);

    // The resting rows are the disclosures, plus the two links below them.
    let names = fresh_names(cx, window);
    let you = eidola_app_core::HUMAN_PARTICIPANT_ID;
    for expected in [
        format!("space/inspector/participants/{you}"),
        "space/inspector/participants/agent-1".to_string(),
        "space/inspector/participants/add".to_string(),
        "space/inspector/participants/template".to_string(),
    ] {
        assert!(
            names.contains(&expected),
            "row probe {expected:?} missing: {names:?}"
        );
    }
    // A closed row shows no verbs — Remove lives inside the disclosure.
    assert!(
        !names.contains(&"space/inspector/participants/agent-1/remove".to_string()),
        "a resting row carries no verbs: {names:?}"
    );

    // **The roster names the human the way every other surface does.** Task 64
    // renamed the seeded human's stored label to `User` so a model is never
    // told the other participant is "you"; that is a wire representation, and
    // a surface printing it raw would show the rename to the reader (Codex
    // review, PR #294).
    assert_probe(
        &fresh_entries(cx, window),
        &format!("space/inspector/participants/{you}"),
        gpui::Role::Button,
        "You",
    );

    // Opening You surfaces the edit-everywhere-vs-override-here fork, and the
    // shared human is not removable.
    cx.update_window(window, |_, window, cx| {
        view.update(cx, |v, cx| v.inspector_toggle_participant(you, window, cx));
    })
    .unwrap();
    let names = fresh_names(cx, window);
    for expected in [
        "space/inspector/participants/editor/mode/everywhere",
        "space/inspector/participants/editor/mode/override",
        "space/inspector/participants/editor/name",
        "space/inspector/participants/editor/cancel",
        "space/inspector/participants/editor/save",
    ] {
        assert!(
            names.contains(&expected.to_string()),
            "editor probe {expected:?} missing: {names:?}"
        );
    }
    assert!(
        !names.contains(&format!("space/inspector/participants/{you}/remove")),
        "the shared human must not be removable: {names:?}"
    );
    // The human editor shows only the mode toggle + name (no model/prompt).
    assert!(!names.contains(&"space/inspector/participants/editor/model".to_string()));
    // Nothing offers to share what is already shared — promotion is one-way, so
    // no surface here may imply its inverse either.
    assert!(
        !names.contains(&format!("space/inspector/participants/{you}/share")),
        "a referenced global carries no share verb: {names:?}"
    );

    // An agent's disclosure adds the model field, the prompt and notify chips.
    cx.update_window(window, |_, window, cx| {
        view.update(cx, |v, cx| {
            v.inspector_toggle_participant("agent-1", window, cx)
        });
    })
    .unwrap();
    let names = fresh_names(cx, window);
    for expected in [
        "space/inspector/participants/editor/model",
        "space/inspector/participants/editor/system-prompt",
        "space/inspector/participants/editor/notify/human",
        "space/inspector/participants/agent-1/remove",
        // A space-owned agent is the one that can be shared (task 36).
        "space/inspector/participants/agent-1/share",
    ] {
        assert!(
            names.contains(&expected.to_string()),
            "agent editor probe {expected:?} missing: {names:?}"
        );
    }
    // An owned agent's seed is a labelled field with what it does beneath it.
    let entries = fresh_entries(cx, window);
    assert_probe(
        &entries,
        "space/inspector/participants/editor/seed",
        gpui::Role::TextInput,
        "Seed",
    );
    assert_probe(
        &entries,
        "space/inspector/participants/editor/seed/help",
        gpui::Role::Label,
        "With a seed, this agent gives the same answer to the same conversation on the same model, so regenerating repeats it. Leave it empty for a new answer each time.",
    );

    // The share asks first — the verb is replaced by its confirmation, which
    // carries the reassurance as a readable node rather than only as pixels.
    cx.update_window(window, |_, window, cx| {
        view.update(cx, |v, cx| v.inspector_begin_promote(window, cx));
    })
    .unwrap();
    let names = fresh_names(cx, window);
    for expected in [
        "space/inspector/participants/agent-1/share/note",
        "space/inspector/participants/agent-1/share/confirm",
        "space/inspector/participants/agent-1/share/cancel",
    ] {
        assert!(
            names.contains(&expected.to_string()),
            "share-confirm probe {expected:?} missing: {names:?}"
        );
    }
    assert!(
        !names.contains(&"space/inspector/participants/agent-1/share".to_string()),
        "the armed confirmation replaces the verb: {names:?}"
    );
    cx.update_window(window, |_, window, cx| {
        view.update(cx, |v, cx| v.inspector_cancel_promote(window, cx));
    })
    .unwrap();

    // The add form.
    cx.update_window(window, |_, window, cx| {
        view.update(cx, |v, cx| v.inspector_begin_add_participant(window, cx));
    })
    .unwrap();
    let names = fresh_names(cx, window);
    for expected in [
        "space/inspector/participants/add/name",
        "space/inspector/participants/add/model",
        "space/inspector/participants/add/system-prompt",
        "space/inspector/participants/add/notify/human",
        "space/inspector/participants/add/submit",
        "space/inspector/participants/add/cancel",
    ] {
        assert!(
            names.contains(&expected.to_string()),
            "add-form probe {expected:?} missing: {names:?}"
        );
    }

    // The save-as-template form.
    cx.update_window(window, |_, window, cx| {
        view.update(cx, |v, cx| v.inspector_begin_template(window, cx));
    })
    .unwrap();
    let names = fresh_names(cx, window);
    for expected in [
        "space/inspector/participants/template/title",
        "space/inspector/participants/template/save",
        "space/inspector/participants/template/cancel",
    ] {
        assert!(
            names.contains(&expected.to_string()),
            "template-form probe {expected:?} missing: {names:?}"
        );
    }

    probe::set_probes_enabled(false);
}

fn probe_templates() -> Vec<SpaceTemplateInfo> {
    vec![
        SpaceTemplateInfo {
            id: eidola_app_core::DEFAULT_TEMPLATE_ID.into(),
            title: "Default".into(),
            cascade_limit: 4,
            // A remote router — the case whose backend the resting row has to
            // name (it bills per post).
            router_model: Some("gemma4-31b".into()),
            participants: vec![TemplateParticipantInfo {
                id: "t-1".into(),
                label: "Assistant".into(),
                model_ref: Some("gemma4-31b".into()),
                system_prompt: None,
                notify_policy: "human".into(),
                reasoning_effort: None,
            }],
            referenced: Vec::new(),
        },
        SpaceTemplateInfo {
            id: "tmpl-research".into(),
            title: "Research".into(),
            cascade_limit: 6,
            router_model: None,
            participants: Vec::new(),
            // A template saved from a space carries the shared "You" by
            // reference — the read-only half of the editor's participant list.
            referenced: vec![eidola_app_core::TemplateReferencedParticipant {
                id: eidola_app_core::HUMAN_PARTICIPANT_ID.into(),
                kind: eidola_app_core::ParticipantKind::Human,
                // The wire label (task 64); the row must read "You".
                label: "User".into(),
                model_ref: None,
                system_prompt: Some("Keep me honest.".into()),
                notify_policy: "explicit".into(),
                reasoning_effort: None,
            }],
        },
    ]
}

#[gpui::test]
fn templates_pane_probes_cover_rows_and_editor(cx: &mut TestAppContext) {
    let _guard = probes_on();
    let stores = stub_stores(cx, |s| {
        s.config_state = Some(probe_config_state());
        s.templates = probe_templates();
    });
    let (window, view) = open_view(cx, |window, cx| {
        cx.new(|cx| TemplatesSettingsView::new(stores.clone(), window, cx))
    });

    let names = fresh_names(cx, window);
    for expected in [
        "settings/templates/new",
        "settings/templates/tmpl-research/edit",
        "settings/templates/tmpl-research/set-default",
        "settings/templates/tmpl-research/remove",
    ] {
        assert!(
            names.contains(&expected.to_string()),
            "template row probe {expected:?} missing: {names:?}"
        );
    }
    // The built-in Default is the default → no set-default; it's built-in → no remove.
    let default_id = eidola_app_core::DEFAULT_TEMPLATE_ID;
    assert!(!names.contains(&format!("settings/templates/{default_id}/set-default")));
    assert!(!names.contains(&format!("settings/templates/{default_id}/remove")));

    // The create editor.
    cx.update_window(window, |_, window, cx| {
        view.update(cx, |v, cx| v.begin_create(window, cx));
    })
    .unwrap();
    let names = fresh_names(cx, window);
    for expected in [
        "settings/templates/editor/title",
        "settings/templates/editor/cascade/inc",
        "settings/templates/editor/cascade/dec",
        "settings/templates/editor/add-participant",
        "settings/templates/editor/save",
        "settings/templates/editor/cancel",
        "settings/templates/participant/0/name",
        "settings/templates/participant/0/model",
        "settings/templates/participant/0/system-prompt",
        "settings/templates/participant/0/notify/human",
        "settings/templates/participant/0/remove",
    ] {
        assert!(
            names.contains(&expected.to_string()),
            "template editor probe {expected:?} missing: {names:?}"
        );
    }

    probe::set_probes_enabled(false);
}

fn probe_agents() -> Vec<eidola_app_core::GlobalAgentInfo> {
    vec![
        eidola_app_core::GlobalAgentInfo {
            id: "agent-ada".into(),
            label: "Ada".into(),
            model_ref: Some("gemma4-31b".into()),
            system_prompt: Some("Be concise.".into()),
            notify_policy: "human".into(),
            notebook_space_id: Some("nb-ada".into()),
            reasoning_effort: None,
            seed: None,
        },
        // A shared agent with no notebook is representable (only promotion
        // makes one), and the row must simply not offer the door.
        eidola_app_core::GlobalAgentInfo {
            id: "agent-bo".into(),
            label: "Bo".into(),
            model_ref: None,
            system_prompt: None,
            notify_policy: "explicit".into(),
            notebook_space_id: None,
            reasoning_effort: None,
            seed: None,
        },
    ]
}

#[gpui::test]
fn agents_pane_probes_cover_rows_editor_and_retire(cx: &mut TestAppContext) {
    let _guard = probes_on();
    let stores = stub_stores(cx, |s| {
        s.config_state = Some(probe_config_state());
        s.agents = Some(probe_agents());
    });
    let (window, view) = open_view(cx, |window, cx| {
        cx.new(|cx| AgentsSettingsView::new(stores.clone(), window, cx))
    });

    // A resting row: its content is what it answers with and when.
    let entries = fresh_entries(cx, window);
    assert_probe_value(
        &entries,
        "settings/agents/agent-ada",
        gpui::Role::ListItem,
        "Ada",
        "gemma4-31b · Eidola · responds to people",
    );
    let names: Vec<String> = entries.iter().map(|(name, _)| name.clone()).collect();
    for expected in [
        "settings/agents/agent-ada/notebook",
        "settings/agents/agent-ada/edit",
        "settings/agents/agent-ada/retire",
        "settings/agents/agent-bo/edit",
    ] {
        assert!(
            names.contains(&expected.to_string()),
            "agent row probe {expected:?} missing: {names:?}"
        );
    }
    // No notebook, no door.
    assert!(
        !names.contains(&"settings/agents/agent-bo/notebook".to_string()),
        "an agent without a notebook offers no notebook verb: {names:?}"
    );

    // The editor.
    cx.update_window(window, |_, window, cx| {
        view.update(cx, |v, cx| v.toggle_edit("agent-ada", window, cx));
    })
    .unwrap();
    let names = fresh_names(cx, window);
    for expected in [
        "settings/agents/editor/name",
        "settings/agents/editor/model",
        "settings/agents/editor/system-prompt",
        "settings/agents/editor/notify/human",
        "settings/agents/editor/save",
        "settings/agents/editor/cancel",
    ] {
        assert!(
            names.contains(&expected.to_string()),
            "agent editor probe {expected:?} missing: {names:?}"
        );
    }
    assert_probe(
        &fresh_entries(cx, window),
        "settings/agents/editor/seed",
        gpui::Role::TextInput,
        "Seed",
    );

    // A refused write stands **under its own row**, keyed like the store's slot,
    // so two of them can be told apart — and its accessible name carries the
    // agent's, which the row above it cannot supply to a screen reader.
    cx.update_window(window, |_, window, cx| {
        view.update(cx, |v, cx| v.cancel_edit(window, cx));
    })
    .unwrap();
    stores.agents.update(cx, |s, _| {
        s.set_op_error_for_test(
            "agent-ada",
            eidola_app_core::error::AppError::Config {
                message: "notify policy must be explicit, human or all".into(),
            },
        )
    });
    let entries = fresh_entries(cx, window);
    assert_probe(
        &entries,
        "settings/agents/agent-ada/error",
        gpui::Role::Alert,
        "Ada: There's a problem with a setting or a value. Details: “notify policy must be \
         explicit, human or all”",
    );
    assert_probe(
        &entries,
        "settings/agents/agent-ada/error/dismiss",
        gpui::Role::Button,
        "Dismiss the message about Ada",
    );
    let names: Vec<String> = entries.iter().map(|(name, _)| name.clone()).collect();
    assert!(
        !names.contains(&"settings/agents/agent-bo/error".to_string()),
        "another agent's row carries no band: {names:?}"
    );

    // The retire confirmation — its note is a readable node, not only pixels.
    cx.update_window(window, |_, window, cx| {
        view.update(cx, |v, cx| v.arm_retire("agent-ada", window, cx));
    })
    .unwrap();
    let names = fresh_names(cx, window);
    for expected in [
        "settings/agents/agent-ada/retire/note",
        "settings/agents/agent-ada/retire/confirm",
        "settings/agents/agent-ada/retire/cancel",
    ] {
        assert!(
            names.contains(&expected.to_string()),
            "retire-confirm probe {expected:?} missing: {names:?}"
        );
    }

    probe::set_probes_enabled(false);
}

/// **The inspector offers the Reasoning field where its write reaches the
/// participant's own row**: for an agent the space owns, and for a shared one
/// only when editing it everywhere — no membership overrides the setting.
#[gpui::test]
fn space_inspector_offers_reasoning_where_it_edits_the_row_itself(cx: &mut TestAppContext) {
    let _guard = probes_on();
    let (_, mut participants) = probe_participants();
    participants[1].model_ref = Some("qwen3.8-27b".into());
    let shared_model = Some("qwen3.8-27b".to_string());
    participants.push(ParticipantInfo {
        id: "agent-g".into(),
        scope: "global".into(),
        source: eidola_app_core::ParticipantSource::Referenced,
        kind: eidola_app_core::ParticipantKind::Agent,
        label: "Ada".into(),
        model_ref: shared_model.clone(),
        model_notices: Vec::new(),
        system_prompt: None,
        notify_policy: "human".into(),
        role: "member".into(),
        reference: Some(ParticipantReference {
            base_label: "Ada".into(),
            base_model_ref: shared_model,
            base_system_prompt: None,
            base_notify_policy: "human".into(),
            override_label: None,
            override_model_ref: None,
            override_system_prompt: None,
            override_notify_policy: None,
        }),
        reasoning_effort: Some(eidola_app_core::ReasoningEffort::Low),
        seed: None,
    });
    let stores = stub_stores(cx, |s| {
        s.config_state = Some(probe_config_state());
        s.participants = Some(("demo".into(), participants));
        s.space_settings = Some(("demo".into(), eidola_app_core::SpaceSettings::default()));
        s.models = vec![ModelInfo {
            id: "qwen3.8-27b".into(),
            sha256: None,
            tags: Vec::new(),
            context_length: 131_072,
            max_output_tokens: None,
            output_budget_class: None,
            capabilities: ModelCapabilities::default(),
            prompt_tiers: Vec::new(),
            prompt_credits_per_token: 1.0,
            completion_credits_per_token: 1.0,
            request_credits: None,
            availability: eidola_app_core::ModelAvailability::Available,
            architecture: Some("Qwen38Dense27B".into()),
        }];
    });
    let (window, view) = open_participants_inspector_with(cx, stores);
    let reasoning = "space/inspector/participants/editor/reasoning";

    cx.update_window(window, |_, window, cx| {
        view.update(cx, |v, cx| {
            v.inspector_toggle_participant("agent-1", window, cx)
        });
    })
    .unwrap();
    assert!(
        fresh_names(cx, window).contains(&reasoning.to_string()),
        "an owned agent's editor offers it"
    );

    cx.update_window(window, |_, window, cx| {
        view.update(cx, |v, cx| {
            v.inspector_toggle_participant("agent-g", window, cx)
        });
    })
    .unwrap();
    let names = fresh_names(cx, window);
    assert!(
        names.iter().all(|n| !n.contains("/reasoning")),
        "an override here does not reach it: {names:?}"
    );
    cx.update_window(window, |_, window, cx| {
        view.update(cx, |v, cx| {
            v.inspector_set_edit_mode(eidola_gui::participants::EditMode::Everywhere, window, cx)
        });
    })
    .unwrap();
    assert!(
        fresh_names(cx, window).contains(&reasoning.to_string()),
        "editing the shared agent everywhere does"
    );

    probe::set_probes_enabled(false);
}

/// **The Reasoning field is offered for a model whose levels are known**, as a
/// named group of choices — Default, then the model's own levels by name —
/// and not at all for a model whose levels are not.
#[gpui::test]
fn agents_editor_offers_reasoning_only_for_a_model_with_known_levels(cx: &mut TestAppContext) {
    let _guard = probes_on();
    let model = |id: &str, architecture: Option<&str>| ModelInfo {
        id: id.into(),
        sha256: None,
        tags: Vec::new(),
        context_length: 131_072,
        max_output_tokens: None,
        output_budget_class: None,
        capabilities: ModelCapabilities::default(),
        prompt_tiers: Vec::new(),
        prompt_credits_per_token: 1.0,
        completion_credits_per_token: 1.0,
        request_credits: None,
        availability: eidola_app_core::ModelAvailability::Available,
        architecture: architecture.map(str::to_string),
    };
    let stores = stub_stores(cx, |s| {
        s.config_state = Some(probe_config_state());
        s.models = vec![
            model("gemma4-31b", None),
            model("qwen3.8-27b", Some("Qwen38Dense27B")),
        ];
        s.agents = Some(vec![
            eidola_app_core::GlobalAgentInfo {
                id: "agent-ada".into(),
                label: "Ada".into(),
                model_ref: Some("gemma4-31b".into()),
                system_prompt: None,
                notify_policy: "human".into(),
                notebook_space_id: None,
                reasoning_effort: None,
                seed: None,
            },
            eidola_app_core::GlobalAgentInfo {
                id: "agent-cy".into(),
                label: "Cy".into(),
                model_ref: Some("qwen3.8-27b".into()),
                system_prompt: None,
                notify_policy: "human".into(),
                notebook_space_id: None,
                reasoning_effort: Some(eidola_app_core::ReasoningEffort::High),
                seed: None,
            },
        ]);
    });
    let (window, view) = open_view(cx, |window, cx| {
        cx.new(|cx| AgentsSettingsView::new(stores.clone(), window, cx))
    });

    cx.update_window(window, |_, window, cx| {
        view.update(cx, |v, cx| v.toggle_edit("agent-ada", window, cx));
    })
    .unwrap();
    let names = fresh_names(cx, window);
    assert!(
        names.iter().all(|n| !n.contains("/reasoning")),
        "no levels are known for this model: {names:?}"
    );

    cx.update_window(window, |_, window, cx| {
        view.update(cx, |v, cx| v.toggle_edit("agent-cy", window, cx));
    })
    .unwrap();
    let entries = fresh_entries(cx, window);
    assert_probe(
        &entries,
        "settings/agents/editor/reasoning",
        gpui::Role::Group,
        "Reasoning",
    );
    let chips: Vec<(String, String)> = entries
        .iter()
        .filter(|(n, _)| n.starts_with("settings/agents/editor/reasoning/"))
        .map(|(n, e)| (n.clone(), e.label.to_string()))
        .collect();
    let expected: Vec<(String, String)> = [
        ("default", "Default"),
        ("none", "Off"),
        ("low", "Low"),
        ("medium", "Medium"),
        ("xhigh", "Extra high"),
    ]
    .into_iter()
    .map(|(k, l)| {
        (
            format!("settings/agents/editor/reasoning/{k}"),
            l.to_string(),
        )
    })
    .collect();
    let mut sorted = chips.clone();
    sorted.sort();
    let mut want = expected.clone();
    want.sort();
    assert_eq!(sorted, want, "Default, then Qwen3.8's own levels");

    probe::set_probes_enabled(false);
}

/// The third state the other two are measured against: a cell that **has not
/// answered**. `Loadable`'s rule is that it says nothing — so rendering the
/// "share one from a space" invitation over it tells a cold-opening reader their
/// shared agents are gone (Codex review, PR #279).
#[gpui::test]
fn agents_pane_unread_library_is_not_an_empty_one(cx: &mut TestAppContext) {
    let _guard = probes_on();
    let stores = stub_stores(cx, |s| {
        s.config_state = Some(probe_config_state());
        // No fixture: the stub store stays `NotLoaded` and never answers.
        s.agents = None;
    });
    let (window, _view) = open_view(cx, |window, cx| {
        cx.new(|cx| AgentsSettingsView::new(stores.clone(), window, cx))
    });
    let names = fresh_names(cx, window);
    assert!(
        names.contains(&"settings/agents/loading".to_string()),
        "an unread library says it is unread: {names:?}"
    );
    assert!(
        !names.contains(&"settings/agents/empty".to_string()),
        "and must not read as an empty one: {names:?}"
    );

    probe::set_probes_enabled(false);
}

/// An empty library says so, and a failed *initial* read says something else —
/// "Failed is not empty", over the pane that would otherwise invite the reader
/// to share an agent they may already have.
#[gpui::test]
fn agents_pane_failed_load_shows_retry_not_an_empty_library(cx: &mut TestAppContext) {
    let _guard = probes_on();
    let stores = stub_stores(cx, |s| {
        s.config_state = Some(probe_config_state());
        s.agents = Some(Vec::new());
    });
    let (window, _view) = open_view(cx, |window, cx| {
        cx.new(|cx| AgentsSettingsView::new(stores.clone(), window, cx))
    });
    let names = fresh_names(cx, window);
    assert!(
        names.contains(&"settings/agents/empty".to_string()),
        "an empty library names its door: {names:?}"
    );

    stores
        .agents
        .update(cx, |s, _| s.set_failed_for_test("boom"));
    let names = fresh_names(cx, window);
    assert!(
        names.contains(&"settings/agents/retry".to_string()),
        "a failed load must offer Retry: {names:?}"
    );
    assert!(
        !names.contains(&"settings/agents/empty".to_string()),
        "a failed load must not read as an empty library: {names:?}"
    );
    let entries = fresh_entries(cx, window);
    let (_, said) = entries
        .iter()
        .find(|(n, _)| n == "settings/agents/retry/message")
        .expect("the failure is said, not only drawn");
    assert_eq!(said.role, gpui::Role::Alert);
    assert_eq!(said.label.as_ref(), "Couldn't load your shared agents.");
    assert!(said.value.is_some(), "with what went wrong");

    probe::set_probes_enabled(false);
}

/// The router row's probes, and the cost note's exact condition: it is present
/// for a **remote** (eidola) reference and absent for Off and for a local one.
/// Both directions, because a cost warning that never disappears teaches
/// nothing and one that never appears is the whole failure this copy exists to
/// prevent.
#[gpui::test]
fn templates_pane_router_probes_and_remote_cost_note(cx: &mut TestAppContext) {
    let _guard = probes_on();
    let stores = stub_stores(cx, |s| {
        s.config_state = Some(probe_config_state());
        s.backends = backends_fixture();
        s.templates = probe_templates();
    });
    let (window, view) = open_view(cx, |window, cx| {
        cx.new(|cx| TemplatesSettingsView::new(stores.clone(), window, cx))
    });
    cx.update_window(window, |_, window, cx| {
        view.update(cx, |v, cx| v.begin_edit("tmpl-research", window, cx));
    })
    .unwrap();

    // Off (the default): the picker is there, the cost note is not.
    let entries = fresh_entries(cx, window);
    assert_probe(
        &entries,
        "settings/templates/editor/router",
        gpui::Role::Button,
        "Router model",
    );
    // The referenced global this template carries is listed read-only — named,
    // with its config as the content (its effective system prompt included, so
    // a real charter is neither hidden nor silently dropped), and no verbs.
    assert_probe_value(
        &entries,
        "settings/templates/editor/referenced/0",
        gpui::Role::Label,
        "You — shared participant",
        "Responds when asked · Keep me honest.",
    );
    assert!(
        !entries
            .iter()
            .any(|(n, _)| n == "settings/templates/editor/router/cost"),
        "Off must carry no cost note"
    );

    // Opening the picker offers Off as a first-class option.
    view.update(cx, |v, cx| v.toggle_router_picker(cx));
    let entries = fresh_entries(cx, window);
    assert_probe(
        &entries,
        "settings/templates/editor/router/menu",
        gpui::Role::ListBox,
        "Router models",
    );
    assert_probe(
        &entries,
        "settings/templates/editor/router/option/off",
        gpui::Role::ListBoxOption,
        "Off",
    );

    // A remote (eidola) reference: the note is visible, in full, always.
    view.update(cx, |v, cx| v.set_router_model(Some("gemma4-31b"), cx));
    let entries = fresh_entries(cx, window);
    assert_probe(
        &entries,
        "settings/templates/editor/router/cost",
        gpui::Role::Label,
        "Every post in spaces from this template is routed through this model, billed per call. \
         Local models route free.",
    );

    // A local reference routes free — no note.
    view.update(cx, |v, cx| {
        v.set_router_model(Some("gemma-4-e2b@local"), cx)
    });
    let entries = fresh_entries(cx, window);
    assert!(
        !entries
            .iter()
            .any(|(n, _)| n == "settings/templates/editor/router/cost"),
        "a local router routes free — no per-call cost note"
    );

    probe::set_probes_enabled(false);
}

/// A resting row summarizes its template, and the router is named there because
/// it bills per post — which makes the **backend** the load-bearing half:
/// `gemma4-31b@eidola` charges an inference on every post in every space the
/// template makes, where an identically-named on-device model is free, and the
/// model name alone cannot tell those apart. The summary is also the row's
/// spoken content (settled — it moves only when the registry is refetched), so
/// a screen reader hears the same distinction.
#[gpui::test]
fn a_template_row_names_its_routers_backend(cx: &mut TestAppContext) {
    let _guard = probes_on();
    let stores = stub_stores(cx, |s| {
        s.config_state = Some(probe_config_state());
        s.backends = backends_fixture();
        s.templates = probe_templates();
    });
    let (window, _view) = open_view(cx, |window, cx| {
        cx.new(|cx| TemplatesSettingsView::new(stores.clone(), window, cx))
    });

    let entries = fresh_entries(cx, window);
    assert_probe_value(
        &entries,
        &format!(
            "settings/templates/{}",
            eidola_app_core::DEFAULT_TEMPLATE_ID
        ),
        gpui::Role::ListItem,
        "Default — the default template",
        "cascade 4 · router gemma4-31b · Eidola · Assistant",
    );
    // Off is the default and says nothing; the row is otherwise the same shape.
    assert_probe_value(
        &entries,
        "settings/templates/tmpl-research",
        gpui::Role::ListItem,
        "Research",
        "cascade 6 · You",
    );

    probe::set_probes_enabled(false);
}

/// The editor's referenced-globals list is read-only display of config that
/// lives on the **shared** participant, so an "edit everywhere" landing while
/// the editor is open — from the Participants window, another window, or the
/// CLI — must show through. The draft carries only what the editor edits;
/// these rows resolve against the live registry every frame.
#[gpui::test]
fn templates_editor_referenced_rows_follow_the_live_registry(cx: &mut TestAppContext) {
    let _guard = probes_on();
    let stores = stub_stores(cx, |s| {
        s.config_state = Some(probe_config_state());
        s.templates = probe_templates();
    });
    let (window, view) = open_view(cx, |window, cx| {
        cx.new(|cx| TemplatesSettingsView::new(stores.clone(), window, cx))
    });
    cx.update_window(window, |_, window, cx| {
        view.update(cx, |v, cx| v.begin_edit("tmpl-research", window, cx));
    })
    .unwrap();
    let entries = fresh_entries(cx, window);
    assert_probe_value(
        &entries,
        "settings/templates/editor/referenced/0",
        gpui::Role::Label,
        "You — shared participant",
        "Responds when asked · Keep me honest.",
    );

    // The shared global is edited everywhere: `Change::Participants` refreshes
    // this store (a `SpaceTemplateInfo` embeds its referenced globals'
    // effective config), and the snapshot it hands back carries the new values.
    let mut edited = probe_templates();
    let referenced = &mut edited[1].referenced[0];
    referenced.label = "Myself".into();
    referenced.system_prompt = Some("Keep me sharp.".into());
    referenced.notify_policy = "all".into();
    stores
        .templates
        .update(cx, |s, cx| s.set_templates_for_test(edited, cx));

    // The editor is still open, and it shows the edit — not the values it
    // opened with.
    let entries = fresh_entries(cx, window);
    assert!(
        view.read_with(cx, |v, _| v.is_editing()),
        "the editor must still be open — otherwise this proves nothing"
    );
    assert_probe_value(
        &entries,
        "settings/templates/editor/referenced/0",
        gpui::Role::Label,
        "Myself — shared participant",
        "Responds to everything · Keep me sharp.",
    );

    probe::set_probes_enabled(false);
}

/// A local model whose display name is a hosted model's id — two rows a
/// picker shows with the same text, under two backends.
fn same_name_on_two_backends() -> eidola_app_core::LocalModelsState {
    use eidola_app_core::{LocalModelInfo, LocalModelStatus, LocalModelsState};
    LocalModelsState {
        engine_path: Some("/opt/homebrew/bin/llama-server".into()),
        models: vec![LocalModelInfo {
            id: "gemma4-31b@local".into(),
            slug: "gemma4-31b".into(),
            display_name: "gemma4-31b".into(),
            file_name: "gemma4-31b.gguf".into(),
            size_bytes: Some(3_000_000_000),
            source_url: None,
            status: LocalModelStatus::Available,
            last_error: None,
            failure: None,
            on_disk: true,
            spec: None,
            origin: eidola_app_core::LocalModelOrigin::Managed,
            path: None,
            sha256: None,
            integrity: Some(eidola_app_core::LocalModelIntegrity::Intact),
        }],
        folders: Vec::new(),
    }
}

/// **A dropdown option has to name its own backend.** The visible row shows
/// only the model name because the group header above it supplies the backend —
/// but that header is a role-less `div`, so it never reaches the accessibility
/// tree, and two backends serving the same model name give a screen reader two
/// rows it cannot tell apart. On the router picker that ambiguity is also the
/// billing difference. One helper serves both pickers, so this pins both.
/// The Eidola model fixture the identity and pin probes read: one tag that
/// has moved onto newer weights.
const PICKER_HASH: &str = "2222222222222222222222222222222222222222222222222222222222222222";
const PICKER_FILES: &[eidola_app_core::model_catalog::WeightsFile] =
    &[eidola_app_core::model_catalog::WeightsFile {
        path: "model.safetensors",
        size: 9,
        sha256: "5555555555555555555555555555555555555555555555555555555555555555",
    }];
const PICKER_CATALOG: &[eidola_app_core::model_catalog::CatalogRow] =
    &[eidola_app_core::model_catalog::CatalogRow {
        sha256: PICKER_HASH,
        tags: &["gemma4-31b"],
        name: "Gemma 4 31B",
        repo: "example/fixture",
        revision: "6666666666666666666666666666666666666666",
        files: PICKER_FILES,
        lifecycle: eidola_app_core::model_catalog::Lifecycle::Current,
    }];

/// **The picker can pin, and says what it pins to.** Beside following an
/// Eidola tag, each model the catalog publishes a hash for is offered pinned
/// to those weights (stored `tag@sha256:<hex>@eidola`, shown with the start
/// of the hash); and the field shows the chosen model's weights hash, its
/// source and where to check it. A notice with an action carries its button
/// on the row.
#[gpui::test]
fn the_model_picker_offers_a_pin_and_shows_the_weights(cx: &mut TestAppContext) {
    use eidola_app_core::model_catalog::ModelNotice;
    let _guard = probes_on();
    let (space, mut roster) = probe_participants();
    roster[1].model_notices = vec![
        ModelNotice::NewerAvailable {
            tag: "gemma4-31b".into(),
            newer_sha256: PICKER_HASH.into(),
        },
        ModelNotice::Updated {
            tag: "gemma4-31b".into(),
            previous_sha256: "1".repeat(64),
            current_sha256: PICKER_HASH.into(),
        },
    ];
    let stores = stub_stores(cx, |s| {
        s.config_state = Some(probe_config_state());
        s.participants = Some((space, roster));
        s.space_settings = Some(("demo".into(), eidola_app_core::SpaceSettings::default()));
        s.model_catalog = PICKER_CATALOG;
        s.models = vec![
            ModelInfo {
                id: format!("sha256:{}", "3".repeat(64)),
                sha256: Some("3".repeat(64)),
                tags: Vec::new(),
                context_length: 131_072,
                max_output_tokens: None,
                output_budget_class: None,
                capabilities: ModelCapabilities::default(),
                prompt_tiers: Vec::new(),
                prompt_credits_per_token: 0.53,
                completion_credits_per_token: 1.5,
                request_credits: None,
                availability: eidola_app_core::ModelAvailability::Available,
                architecture: None,
            },
            ModelInfo {
                id: "gemma4-31b".into(),
                sha256: Some(PICKER_HASH.into()),
                tags: vec!["gemma4-31b".into()],
                context_length: 131_072,
                max_output_tokens: None,
                output_budget_class: None,
                capabilities: ModelCapabilities::default(),
                prompt_tiers: Vec::new(),
                prompt_credits_per_token: 0.53,
                completion_credits_per_token: 1.5,
                request_credits: None,
                availability: eidola_app_core::ModelAvailability::Available,
                architecture: None,
            },
        ];
    });
    let (window, view) = open_participants_inspector_with(cx, stores);

    // The notices' actions sit on the row.
    let entries = fresh_entries(cx, window);
    assert_probe(
        &entries,
        "space/inspector/participants/agent-1/notice/0/switch",
        gpui::Role::Button,
        "Switch Assistant to the newer weights",
    );
    assert_probe(
        &entries,
        "space/inspector/participants/agent-1/notice/1/dismiss",
        gpui::Role::Button,
        "Dismiss the model update for Assistant",
    );

    // The add form's picker: follow, or pin to these weights.
    cx.update_window(window, |_, window, cx| {
        view.update(cx, |v, cx| {
            v.inspector_begin_add_participant(window, cx);
            v.inspector_open_add_picker_for_test(cx);
        });
    })
    .unwrap();
    let entries = fresh_entries(cx, window);
    let options: Vec<String> = entries
        .iter()
        .filter(|(n, _)| n.starts_with("space/inspector/participants/add/model/option/"))
        .map(|(_, e)| e.label.to_string())
        .collect();
    assert!(
        options.iter().any(|l| l.starts_with("gemma4-31b · ")),
        "following the tag is offered: {options:?}"
    );
    assert!(
        options
            .iter()
            .any(|l| l.starts_with("gemma4-31b, pinned to 222222222222… · ")),
        "pinning those weights is offered: {options:?}"
    );
    // A model listed by its hash alone is offered as itself, never as a
    // second, unparseable pin of the hash.
    assert!(
        !options
            .iter()
            .any(|l| l.starts_with("sha256:") && l.contains("pinned")),
        "no pin of a hash-only listing: {options:?}"
    );
    assert_eq!(
        options.len(),
        3,
        "the hash-only model, the tag, and the tag's pin: {options:?}"
    );
    // Following the tag shows the weights it resolves to.
    cx.update_window(window, |_, _, cx| {
        view.update(cx, |v, cx| {
            v.inspector_select_participant_model("gemma4-31b", cx)
        });
    })
    .unwrap();
    let entries = fresh_entries(cx, window);
    assert_probe(
        &entries,
        "space/inspector/participants/add/model/weights",
        gpui::Role::Label,
        "Weights 222222222222… from example/fixture@6666666",
    );
    assert_probe(
        &entries,
        "space/inspector/participants/add/model/verify",
        gpui::Role::Label,
        "Check these weights yourself: https://www.eidola.ai/docs/model-identity/",
    );

    probe::set_probes_enabled(false);
}

/// The pin a switch of `gemma4-31b` to [`PICKER_HASH`] writes.
fn switched_pin() -> String {
    format!("gemma4-31b@sha256:{PICKER_HASH}@eidola")
}

/// **An open editor follows a switch to newer weights, once it has landed.**
/// The editor holds its own working model; left on the old pin, a Save of any
/// other field would write it back over the switch. Pressing Switch changes
/// nothing in the editor until the roster shows the participant on the newer
/// pin; then the editor's selection moves to it. A switch the roster never
/// shows (refused, or overtaken by another window's write) leaves the editor
/// as it was, and another participant's switch sent meanwhile never discards
/// this one's.
#[gpui::test]
fn an_open_editor_follows_a_switch_to_newer_weights(cx: &mut TestAppContext) {
    use eidola_app_core::model_catalog::ModelNotice;
    let _guard = probes_on();
    let (space, mut roster) = probe_participants();
    let notice = ModelNotice::NewerAvailable {
        tag: "gemma4-31b".into(),
        newer_sha256: PICKER_HASH.into(),
    };
    roster[1].model_notices = vec![notice.clone()];
    let mut second = roster[1].clone();
    second.id = "agent-2".into();
    second.label = "Second".into();
    roster.push(second);
    let seeded = roster.clone();
    let stores = stub_stores(cx, |s| {
        s.config_state = Some(probe_config_state());
        s.participants = Some((space.clone(), roster));
        s.space_settings = Some(("demo".into(), eidola_app_core::SpaceSettings::default()));
    });
    let participants = stores.participants.clone();
    let (window, view) = open_participants_inspector_with(cx, stores);
    let editor_value = |cx: &mut TestAppContext| {
        let entries = fresh_entries(cx, window);
        entries
            .iter()
            .find(|(n, _)| n == "space/inspector/participants/editor/model")
            .and_then(|(_, e)| e.value.clone())
            .map(|v| v.to_string())
    };
    let switch_for = |cx: &mut TestAppContext, participant_id: &str| {
        cx.update_window(window, |_, window, cx| {
            view.update(cx, |v, cx| {
                v.inspector_act_on_model_notice(participant_id, &notice, window, cx);
            });
        })
        .unwrap();
    };
    let switch = |cx: &mut TestAppContext| switch_for(cx, "agent-1");
    cx.update_window(window, |_, window, cx| {
        view.update(cx, |v, cx| {
            v.inspector_toggle_participant("agent-1", window, cx)
        });
    })
    .unwrap();

    // Sent, not landed: nothing moves.
    switch(cx);
    assert_eq!(editor_value(cx).as_deref(), Some("gemma4-31b · Eidola"));

    // Overtaken by another write: the pending switch is dropped untouched.
    let mut other = seeded.clone();
    other[1].model_ref = Some("kimi-k2-6".into());
    other[1].model_notices.clear();
    participants.update(cx, |p, _| p.seed_for_test(&space, other));
    assert_eq!(editor_value(cx).as_deref(), Some("gemma4-31b · Eidola"));
    // …and a later roster on the newer pin does not revive it.
    let mut landed = seeded.clone();
    landed[1].model_ref = Some(switched_pin());
    landed[1].model_notices.clear();
    participants.update(cx, |p, _| p.seed_for_test(&space, landed.clone()));
    assert_eq!(editor_value(cx).as_deref(), Some("gemma4-31b · Eidola"));

    // A switch that lands, with another row's switch sent behind it: the
    // editor follows its own.
    participants.update(cx, |p, _| p.seed_for_test(&space, seeded.clone()));
    switch(cx);
    switch_for(cx, "agent-2");
    participants.update(cx, |p, _| p.seed_for_test(&space, landed));
    assert_eq!(
        editor_value(cx).as_deref(),
        Some("gemma4-31b, pinned to 222222222222… · Eidola")
    );

    probe::set_probes_enabled(false);
}

/// **A shared agent's "Everyone" draft does not follow a per-space switch.**
/// The switch writes this space's override; the Everyone draft is the agent's
/// global config, and adopting the pin there would publish it to every space
/// on the next Save. Toggling to "This space" afterwards shows the newer pin,
/// because the per-space source the fork re-seeds from carries the switch.
#[gpui::test]
fn an_everyone_draft_keeps_its_model_through_a_per_space_switch(cx: &mut TestAppContext) {
    use eidola_app_core::model_catalog::ModelNotice;
    use eidola_gui::participants::EditMode;
    let _guard = probes_on();
    let (space, mut roster) = probe_participants();
    let notice = ModelNotice::NewerAvailable {
        tag: "gemma4-31b".into(),
        newer_sha256: PICKER_HASH.into(),
    };
    roster[1].scope = "global".into();
    roster[1].source = eidola_app_core::ParticipantSource::Referenced;
    roster[1].model_notices = vec![notice.clone()];
    roster[1].reference = Some(ParticipantReference {
        base_label: "Assistant".into(),
        base_model_ref: Some("gemma4-31b".into()),
        base_system_prompt: Some("Be concise.".into()),
        base_notify_policy: "human".into(),
        override_label: None,
        override_model_ref: None,
        override_system_prompt: None,
        override_notify_policy: None,
    });
    let mut landed = roster.clone();
    landed[1].model_ref = Some(switched_pin());
    landed[1].model_notices.clear();
    if let Some(r) = landed[1].reference.as_mut() {
        r.override_model_ref = Some(switched_pin());
    }
    let stores = stub_stores(cx, |s| {
        s.config_state = Some(probe_config_state());
        s.participants = Some((space.clone(), roster));
        s.space_settings = Some(("demo".into(), eidola_app_core::SpaceSettings::default()));
    });
    let participants = stores.participants.clone();
    let (window, view) = open_participants_inspector_with(cx, stores);
    cx.update_window(window, |_, window, cx| {
        view.update(cx, |v, cx| {
            v.inspector_toggle_participant("agent-1", window, cx);
            v.inspector_set_edit_mode(EditMode::Everywhere, window, cx);
            v.inspector_act_on_model_notice("agent-1", &notice, window, cx);
        });
    })
    .unwrap();
    participants.update(cx, |p, _| p.seed_for_test(&space, landed));
    let entries = fresh_entries(cx, window);
    assert_probe_value(
        &entries,
        "space/inspector/participants/editor/model",
        gpui::Role::Button,
        "Model",
        "gemma4-31b · Eidola",
    );

    // Toggling to "This space" re-seeds from the per-space source, which
    // carries the switch: the newer pin, not the old one.
    cx.update_window(window, |_, window, cx| {
        view.update(cx, |v, cx| {
            v.inspector_set_edit_mode(EditMode::OverrideHere, window, cx);
        });
    })
    .unwrap();
    let entries = fresh_entries(cx, window);
    assert_probe_value(
        &entries,
        "space/inspector/participants/editor/model",
        gpui::Role::Button,
        "Model",
        "gemma4-31b, pinned to 222222222222… · Eidola",
    );

    probe::set_probes_enabled(false);
}

#[gpui::test]
fn model_picker_options_name_their_backend(cx: &mut TestAppContext) {
    let _guard = probes_on();
    let stores = stub_stores(cx, |s| {
        s.config_state = Some(probe_config_state());
        s.backends = backends_fixture();
        s.local_models = Some(same_name_on_two_backends());
        s.models = vec![ModelInfo {
            id: "gemma4-31b".into(),
            sha256: None,
            tags: Vec::new(),
            context_length: 131_072,
            max_output_tokens: None,
            output_budget_class: None,
            capabilities: ModelCapabilities::default(),
            prompt_tiers: Vec::new(),
            prompt_credits_per_token: 0.53,
            completion_credits_per_token: 1.5,
            request_credits: None,
            availability: eidola_app_core::ModelAvailability::Available,
            architecture: None,
        }];
        s.templates = probe_templates();
        s.participants = Some(probe_participants());
    });

    // The Templates pane's router picker.
    let (window, view) = open_view(cx, |window, cx| {
        cx.new(|cx| TemplatesSettingsView::new(stores.clone(), window, cx))
    });
    cx.update_window(window, |_, window, cx| {
        view.update(cx, |v, cx| v.begin_edit("tmpl-research", window, cx));
    })
    .unwrap();
    view.update(cx, |v, cx| v.toggle_router_picker(cx));
    let entries = fresh_entries(cx, window);
    assert_probe(
        &entries,
        "settings/templates/editor/router/option/0/0",
        gpui::Role::ListBoxOption,
        "gemma4-31b · Local",
    );
    assert_probe(
        &entries,
        "settings/templates/editor/router/option/1/0",
        gpui::Role::ListBoxOption,
        "gemma4-31b · Via Eidola",
    );

    // The participant model field — the same shared widget, the same shape.
    let (p_window, p_view) = open_participants_inspector_with(cx, stores.clone());
    cx.update_window(p_window, |_, window, cx| {
        p_view.update(cx, |v, cx| {
            v.inspector_begin_add_participant(window, cx);
            v.inspector_open_add_picker_for_test(cx);
        });
    })
    .unwrap();
    let entries = fresh_entries(cx, p_window);
    assert_probe(
        &entries,
        "space/inspector/participants/add/model/option/0/0",
        gpui::Role::ListBoxOption,
        "gemma4-31b · Local",
    );
    assert_probe(
        &entries,
        "space/inspector/participants/add/model/option/1/0",
        gpui::Role::ListBoxOption,
        "gemma4-31b · Via Eidola",
    );

    probe::set_probes_enabled(false);
}

/// A picker's label names it ("Model", "Router model"); *which* model is chosen
/// is its content, and rides `aria_value` — settled by construction, since it
/// moves only on a click. Both pickers take the same shape from one helper: a
/// screen reader otherwise hears the same word whether a space routes on-device,
/// bills per post, or has no model selected at all.
#[gpui::test]
fn model_pickers_announce_their_selection(cx: &mut TestAppContext) {
    let _guard = probes_on();
    let stores = stub_stores(cx, |s| {
        s.config_state = Some(probe_config_state());
        s.backends = backends_fixture();
        s.templates = probe_templates();
        s.participants = Some(probe_participants());
    });

    // The Templates pane's router picker: Off (the default) is a real choice
    // and says so; a chosen reference names itself and its backend.
    let (window, view) = open_view(cx, |window, cx| {
        cx.new(|cx| TemplatesSettingsView::new(stores.clone(), window, cx))
    });
    cx.update_window(window, |_, window, cx| {
        view.update(cx, |v, cx| v.begin_edit("tmpl-research", window, cx));
    })
    .unwrap();
    let entries = fresh_entries(cx, window);
    assert_probe_value(
        &entries,
        "settings/templates/editor/router",
        gpui::Role::Button,
        "Router model",
        "Off",
    );
    view.update(cx, |v, cx| v.set_router_model(Some("gemma4-31b"), cx));
    let entries = fresh_entries(cx, window);
    assert_probe_value(
        &entries,
        "settings/templates/editor/router",
        gpui::Role::Button,
        "Router model",
        "gemma4-31b · Eidola",
    );

    // The participant model field — the shared widget the Templates pane's own
    // agent rows use too — takes the identical shape.
    let (p_window, p_view) = open_participants_inspector_with(cx, stores.clone());
    cx.update_window(p_window, |_, window, cx| {
        p_view.update(cx, |v, cx| {
            v.inspector_toggle_participant("agent-1", window, cx)
        });
    })
    .unwrap();
    let entries = fresh_entries(cx, p_window);
    assert_probe_value(
        &entries,
        "space/inspector/participants/editor/model",
        gpui::Role::Button,
        "Model",
        "gemma4-31b · Eidola",
    );

    probe::set_probes_enabled(false);
}

#[gpui::test]
fn space_inspector_participants_failed_load_shows_retry_not_controls(cx: &mut TestAppContext) {
    let _guard = probes_on();
    let stores = participants_inspector_stores(cx);
    let (window, _view) = open_participants_inspector_with(cx, stores.clone());
    // A failed *initial* load: no prior data, no live roster.
    stores
        .participants
        .update(cx, |s, _| s.set_failed_for_test("demo", "boom"));

    let names = fresh_names(cx, window);
    assert!(
        names.contains(&"space/inspector/participants/retry".to_string()),
        "failed load must offer Retry: {names:?}"
    );
    for absent in [
        "space/inspector/participants/add",
        "space/inspector/participants/template",
    ] {
        assert!(
            !names.contains(&absent.to_string()),
            "a failed load must not show live controls ({absent:?}): {names:?}"
        );
    }
    probe::set_probes_enabled(false);
}

#[gpui::test]
fn templates_pane_failed_load_shows_retry(cx: &mut TestAppContext) {
    let _guard = probes_on();
    let stores = stub_stores(cx, |s| {
        s.config_state = Some(probe_config_state());
    });
    let (window, view) = open_view(cx, |window, cx| {
        cx.new(|cx| TemplatesSettingsView::new(stores.clone(), window, cx))
    });
    stores
        .templates
        .update(cx, |s, _| s.set_failed_for_test("boom"));
    let _ = view;

    let names = fresh_names(cx, window);
    assert!(
        names.contains(&"settings/templates/retry".to_string()),
        "failed template load must offer Retry: {names:?}"
    );
    assert!(
        !names.contains(&"settings/templates/new".to_string()),
        "a failed registry load must not read as an empty registry with New: {names:?}"
    );
    probe::set_probes_enabled(false);
}

#[gpui::test]
fn space_probes_record_footnote_rail_and_highlight_picker(cx: &mut TestAppContext) {
    // Every quoted-reference affordance is a probe target: the footnote rows
    // on a post and on a draft, their removal chips, and the multi-referencer
    // picker. (The highlight *wash* itself is a decoration, not an
    // affordance — the editor owns its hit-test, so it carries no probe.)
    let _guard = probes_on();

    let stores = ready_stores(cx);
    let (window, view) = open_view(cx, |window, cx| {
        cx.new(|cx| SpaceView::new(stores, Some("s".into()), WindowInput::new(cx), window, cx))
    });
    let space = view.read_with(cx, |v, _| v.space().clone());

    let mut post = probe_post("a1", "the quick brown fox");
    post.blocks[0].id = "b1".into();
    post.references = vec![
        eidola_app_core::PostReference {
            antecedent_action_id: "x1".into(),
            ordinal: 1,
            content_block_id: Some("bx".into()),
            range_start: Some(0),
            range_end: Some(4),
            annotation: None,
            delegation_end: None,
            snippet: Some("an earlier passage".into()),
            antecedent_author_label: "Ada".into(),
            antecedent_author_kind: eidola_app_core::ParticipantKind::Agent,
        },
        eidola_app_core::PostReference {
            antecedent_action_id: "x2".into(),
            ordinal: 2,
            content_block_id: Some("by".into()),
            range_start: Some(0),
            range_end: Some(4),
            annotation: None,
            delegation_end: None,
            snippet: None, // the honest "quoted an earlier version" row
            antecedent_author_label: "Ada".into(),
            antecedent_author_kind: eidola_app_core::ParticipantKind::Agent,
        },
    ];
    cx.update(|cx| {
        space.update(cx, |s, cx| s.set_post_tree_for_test(vec![post], cx));
    });
    draw(cx, window);

    let names = fresh_names(cx, window);
    assert!(
        names.contains(&"space/post/0/footnote/1".to_string()),
        "the post's footnote rows are probed: {names:?}"
    );
    assert!(
        names.contains(&"space/post/0/footnote/2".to_string()),
        "including the unresolvable-range row: {names:?}"
    );
    assert!(
        !names.contains(&"space/post/0/footnote/1/remove".to_string()),
        "removal chips appear only inside an Edit session: {names:?}"
    );

    // Inside an Edit session each row grows its removal chip.
    cx.update_window(window, |_, window, cx| {
        view.update(cx, |v, cx| v.begin_edit("a1".into(), window, cx));
    })
    .unwrap();
    let names = fresh_names(cx, window);
    assert!(
        names.contains(&"space/post/0/footnote/1/remove".to_string()),
        "the edit session reveals removal chips: {names:?}"
    );

    // Cancel out, then quote into the tail draft: the draft rail probes.
    cx.update_window(window, |_, window, cx| {
        view.update(cx, |v, cx| v.cancel_edit(window, cx));
        view.update(cx, |v, cx| v.select_in_post_for_test("a1", 4..15, cx));
        view.update(cx, |v, cx| v.quote(&eidola_gui::actions::Quote, window, cx));
    })
    .unwrap();
    let names = fresh_names(cx, window);
    assert!(
        names.contains(&"space/draft/footnote/1".to_string()),
        "the draft's pending quote is a footnote row: {names:?}"
    );
    assert!(
        names.contains(&"space/draft/footnote/1/remove".to_string()),
        "a pending quote is always removable: {names:?}"
    );
    assert!(
        !names.contains(&"space/draft/footnote/1/embed".to_string()),
        "the marker is in the body, so there is nothing to re-embed: {names:?}"
    );

    // Drop the marker (as a Backspace over the quote block would) and the
    // rail grows its "embed" affordance — the way back.
    let composer = view
        .read_with(cx, |v, _| v.composer_state_for_test())
        .expect("the draft's editor");
    cx.update_window(window, |_, _, cx| {
        composer.update(cx, |e, cx| e.set_value("prose only", cx));
    })
    .unwrap();
    let names = fresh_names(cx, window);
    assert!(
        names.contains(&"space/draft/footnote/1/embed".to_string()),
        "a quote with no marker offers to re-embed: {names:?}"
    );

    // The multi-referencer picker.
    let incoming = |action: &str| eidola_app_core::IncomingReference {
        action_id: action.into(),
        item_id: format!("item-of-{}", action),
        space_id: "s".into(),
        ordinal: 1,
        content_block_id: Some("b1".into()),
        range_start: Some(4),
        range_end: Some(15),
        annotation: None,
        created_at: 0,
        author_label: "Sofia".into(),
        author_kind: eidola_app_core::ParticipantKind::Agent,
        space_title: None,
    };
    cx.update(|cx| {
        space.update(cx, |s, _| {
            s.seed_incoming_references_for_test("a1", vec![incoming("z1"), incoming("z2")]);
        });
    });
    cx.update_window(window, |_, window, cx| {
        view.update(cx, |v, cx| {
            v.click_highlight_for_test("a1", &[0, 1], window, cx)
        });
    })
    .unwrap();
    let names = fresh_names(cx, window);
    assert!(
        names.contains(&"space/highlight/picker".to_string()),
        "the picker group is probed: {names:?}"
    );
    assert!(
        names.contains(&"space/highlight/picker/0".to_string())
            && names.contains(&"space/highlight/picker/1".to_string()),
        "each candidate is a probed choice: {names:?}"
    );
}

/// REGRESSION (task 68 + Codex review, PR #292): a footnote row's byline was
/// resolved *only* against this space's posts, so a cross-space quote — the one
/// case a reference exists for — lost its author the moment the post persisted.
/// The draft rail had the name (the picker handed it over), and submitting
/// replaced it with the literal "another space".
///
/// The rail reads the author from the first source that has one, and this
/// asserts every arm at once on one post:
///
/// 1. the in-space post's own **gutter byline**, which is *not* the effective
///    label the edge carries — a human participant labelled `user` reads "You"
///    in the gutter, and two names for one person inside one window would be
///    worse than the bug;
/// 2. the edge's carried identity, **by name**, for a conversation this window
///    never loaded;
/// 3. the edge's carried identity where the label is blank (the schema's
///    "override to empty"): the *kind* still names them — "You" for the one
///    human, "Eidola" for an unnamed agent — which is the second half of the
///    same defect. Composing that quote showed the source window's rendered
///    byline, so a raw label would have flipped "You" to "another space" at the
///    durability boundary, exactly as before, one layer down;
/// 4. `ELSEWHERE` only where nothing names anyone at all.
#[gpui::test]
fn space_footnote_rail_names_a_cross_space_author(cx: &mut TestAppContext) {
    let _guard = probes_on();

    let stores = ready_stores(cx);
    let (window, view) = open_view(cx, |window, cx| {
        cx.new(|cx| SpaceView::new(stores, Some("s".into()), WindowInput::new(cx), window, cx))
    });
    let space = view.read_with(cx, |v, _| v.space().clone());

    let reference = |antecedent: &str,
                     ordinal: i64,
                     kind: eidola_app_core::ParticipantKind,
                     label: &str,
                     snippet: &str| {
        eidola_app_core::PostReference {
            antecedent_action_id: antecedent.into(),
            ordinal,
            content_block_id: Some("bx".into()),
            range_start: Some(0),
            range_end: Some(4),
            annotation: None,
            delegation_end: None,
            snippet: Some(snippet.into()),
            antecedent_author_label: label.into(),
            antecedent_author_kind: kind,
        }
    };

    // The quoted post that *is* in this space — a human participant, so its
    // gutter byline is "You" while the edge carries the label "user".
    let quoted = probe_post("a1", "the sentence everything else hangs off");
    let mut post = probe_post("a2", "one post, every way of naming a quoted author");
    post.parent_action_id = Some("a1".into());
    post.relation = Some("reply".into());
    post.references = vec![
        reference(
            "a1",
            1,
            eidola_app_core::ParticipantKind::Human,
            "user",
            "everything else hangs off",
        ),
        // Quoted out of a conversation this window never loaded: only the
        // edge's own identity can name Sofia.
        reference(
            "x1",
            2,
            eidola_app_core::ParticipantKind::Agent,
            "Sofia",
            "a passage from another conversation",
        ),
        // …and from a space that overrode the label to empty. The kind is what
        // is left, and it is enough: this is the reader's own passage.
        reference(
            "x2",
            3,
            eidola_app_core::ParticipantKind::Human,
            "",
            "a passage of my own from elsewhere",
        ),
        // The same, for an agent nobody named.
        reference(
            "x3",
            4,
            eidola_app_core::ParticipantKind::Agent,
            "  ",
            "a passage by an agent nobody named",
        ),
        // Nothing names anyone: no label, and a kind with no name of its own.
        reference(
            "x4",
            5,
            eidola_app_core::ParticipantKind::Tool,
            "",
            "a passage from a space that names no one",
        ),
    ];
    cx.update(|cx| {
        space.update(cx, |s, cx| s.set_post_tree_for_test(vec![quoted, post], cx));
    });

    let entries = fresh_entries(cx, window);
    for (index, expected) in [
        (1, "You — everything else hangs off"),
        (2, "Sofia — a passage from another conversation"),
        (3, "You — a passage of my own from elsewhere"),
        (4, "Eidola — a passage by an agent nobody named"),
        (
            5,
            "another space — a passage from a space that names no one",
        ),
    ] {
        assert_probe(
            &entries,
            &format!("space/post/1/footnote/{index}"),
            gpui::Role::Link,
            &format!("Reference {index}: {expected}"),
        );
    }

    probe::set_probes_enabled(false);
}

/// REGRESSION (Codex review, PR #292, round 2): the rail's cross-space
/// fallback renders the carried identity through the gutter's **whole**
/// rendering, not only its first pass.
///
/// The gutter is two passes — `space::Author` resolves the identity
/// pair, then an assistant row's byline is resolved *again* through
/// `SpaceView::model_display` — and both the post gutter and the **draft** rail
/// read the same `PostData::byline`, so both already show the second pass. A
/// participant label that parses as a model selector therefore composed as
/// "Gemma 4 E4B" and persisted as `gemma-4-E4B_q4_0-it@local`: the attribution
/// changing at the durability boundary, which is the defect this whole PR is
/// about, one layer down. Nothing mints such a label — `db::default_agent_label`
/// strips the `@backend` suffix and title-cases — but a reader can type one.
#[gpui::test]
fn space_footnote_rail_names_a_cross_space_author_the_way_the_gutter_would(
    cx: &mut TestAppContext,
) {
    let _guard = probes_on();

    let stores = stub_stores(cx, |s| {
        s.config_state = Some(probe_config_state());
        s.local_models = Some(eidola_app_core::LocalModelsState {
            engine_path: Some("/opt/eidola/llama-server".into()),
            folders: Vec::new(),
            models: vec![eidola_app_core::LocalModelInfo {
                id: "gemma-4-E4B_q4_0-it@local".into(),
                slug: "gemma-4-E4B_q4_0-it".into(),
                display_name: "Gemma 4 E4B".into(),
                file_name: "gemma-4-E4B_q4_0-it.gguf".into(),
                size_bytes: Some(5_154_939_136),
                source_url: None,
                status: eidola_app_core::LocalModelStatus::Available,
                last_error: None,
                failure: None,
                on_disk: true,
                spec: None,
                origin: eidola_app_core::LocalModelOrigin::Managed,
                path: None,
                sha256: None,
                integrity: Some(eidola_app_core::LocalModelIntegrity::Intact),
            }],
        });
    });
    let (window, view) = open_view(cx, |window, cx| {
        cx.new(|cx| SpaceView::new(stores, Some("s".into()), WindowInput::new(cx), window, cx))
    });
    let space = view.read_with(cx, |v, _| v.space().clone());

    // A passage quoted out of a conversation this window never loaded, whose
    // author a reader named after the model it answers with.
    let mut post = probe_post("a1", "the post that carries the quote");
    post.references = vec![eidola_app_core::PostReference {
        antecedent_action_id: "x1".into(),
        ordinal: 1,
        content_block_id: Some("bx".into()),
        range_start: Some(0),
        range_end: Some(4),
        annotation: None,
        delegation_end: None,
        snippet: Some("a passage from another conversation".into()),
        antecedent_author_label: "gemma-4-E4B_q4_0-it@local".into(),
        antecedent_author_kind: eidola_app_core::ParticipantKind::Agent,
    }];
    cx.update(|cx| {
        space.update(cx, |s, cx| s.set_post_tree_for_test(vec![post], cx));
    });

    let entries = fresh_entries(cx, window);
    assert_probe(
        &entries,
        "space/post/0/footnote/1",
        gpui::Role::Link,
        "Reference 1: Gemma 4 E4B — a passage from another conversation",
    );

    probe::set_probes_enabled(false);
}

/// **A delegation's ending reaches the reader, in their own language.** The
/// edge carries a value — app-core persists a token, because a persisted
/// sentence is read as-is everywhere — so the words are the presentation
/// layer's, and a reader who cannot see the row hears them too.
#[gpui::test]
fn space_footnote_rail_says_how_a_delegated_conversation_stopped(cx: &mut TestAppContext) {
    let _guard = probes_on();

    let stores = stub_stores(cx, |s| {
        s.config_state = Some(probe_config_state());
    });
    let (window, view) = open_view(cx, |window, cx| {
        cx.new(|cx| SpaceView::new(stores, Some("s".into()), WindowInput::new(cx), window, cx))
    });
    let space = view.read_with(cx, |v, _| v.space().clone());

    let mut report = probe_post("a1", "Both came back the same way.");
    report.references = vec![
        eidola_app_core::PostReference {
            antecedent_action_id: "s1".into(),
            ordinal: 1,
            content_block_id: Some("b1".into()),
            range_start: Some(0),
            range_end: Some(4),
            annotation: None,
            delegation_end: Some(eidola_app_core::DelegationEnd::Paused {
                depth: 2,
                limit: 2,
                truncated: false,
            }),
            snippet: Some("the evening one is the spring".into()),
            antecedent_author_label: "Surveyor".into(),
            antecedent_author_kind: eidola_app_core::ParticipantKind::Agent,
        },
        eidola_app_core::PostReference {
            antecedent_action_id: "s2".into(),
            ordinal: 2,
            content_block_id: Some("b2".into()),
            range_start: Some(0),
            range_end: Some(4),
            annotation: None,
            delegation_end: Some(eidola_app_core::DelegationEnd::TurnFailed {
                reason: eidola_app_core::DelegationFailure::Upstream,
            }),
            snippet: Some("we would be crossing the bar on the ebb".into()),
            antecedent_author_label: "Pilot".into(),
            antecedent_author_kind: eidola_app_core::ParticipantKind::Agent,
        },
    ];
    cx.update(|cx| {
        space.update(cx, |s, cx| s.set_post_tree_for_test(vec![report], cx));
    });

    let entries = fresh_entries(cx, window);
    assert_probe(
        &entries,
        "space/post/0/footnote/1",
        gpui::Role::Link,
        "Reference 1: Surveyor — reached its reply limit (2 of 2) — the evening one is the spring",
    );
    assert_probe(
        &entries,
        "space/post/0/footnote/2",
        gpui::Role::Link,
        "Reference 2: Pilot — stopped: the model could not be reached — we would be crossing the \
         bar on the ebb",
    );

    probe::set_probes_enabled(false);
}

/// REGRESSION (Codex review, PR #292): a participant label has no maximum
/// length and the rail's byline sits `flex_none` beside the passage, so a long
/// one could squeeze the quoted text out of the row it is there to attribute.
/// It is now bounded — and the bound is **visual only**: the row's accessible
/// name is built from the whole byline, so a screen reader still hears who
/// wrote the passage. That is the half a test can see; the elision itself is
/// the driver scene `space_cross_space_quote`.
#[gpui::test]
fn space_footnote_rail_speaks_a_long_byline_in_full(cx: &mut TestAppContext) {
    let _guard = probes_on();

    let stores = ready_stores(cx);
    let (window, view) = open_view(cx, |window, cx| {
        cx.new(|cx| SpaceView::new(stores, Some("s".into()), WindowInput::new(cx), window, cx))
    });
    let space = view.read_with(cx, |v, _| v.space().clone());

    let long = "Republic Book I Close-Reading Group (Tuesdays, in the long room)";
    let mut post = probe_post("a1", "a quote from a very long-named colleague");
    post.references = vec![eidola_app_core::PostReference {
        antecedent_action_id: "x1".into(),
        ordinal: 1,
        content_block_id: Some("bx".into()),
        range_start: Some(0),
        range_end: Some(4),
        annotation: None,
        delegation_end: None,
        snippet: Some("the passage itself".into()),
        antecedent_author_label: long.into(),
        antecedent_author_kind: eidola_app_core::ParticipantKind::Agent,
    }];
    cx.update(|cx| {
        space.update(cx, |s, cx| s.set_post_tree_for_test(vec![post], cx));
    });

    let entries = fresh_entries(cx, window);
    assert_probe(
        &entries,
        "space/post/0/footnote/1",
        gpui::Role::Link,
        &format!("Reference 1: {long} — the passage itself"),
    );

    probe::set_probes_enabled(false);
}

/// REGRESSION: the Settings window's drag band reserved 44px while every other
/// window used 36 — purely to fake the top padding the Backends pane lacked.
/// Once the band began *blocking* the mouse (task 32), that extra strip sat
/// over the pane's first controls and they stopped being clickable. The band
/// is now the shared `DRAG_BAND_HEIGHT` everywhere and the pane carries its
/// own title (or, on a detail, its back verb in the title's place), so the
/// list's rows and a detail's way back both paint clear of it.
#[gpui::test]
fn settings_backends_rows_paint_clear_of_the_drag_band(cx: &mut TestAppContext) {
    use eidola_gui::settings::{SettingsPane, SettingsView};

    let _guard = probes_on();

    let stores = ready_stores(cx);
    stores.backends.update(cx, |b, _| {
        b.set_state_for_test(eidola_gui::loadable::Loadable::loaded(backends_fixture()))
    });
    let (window, view) = open_view(cx, |window, cx| {
        cx.new(|cx| SettingsView::new(stores, window, cx))
    });
    view.update(cx, |v, cx| v.select(SettingsPane::Backends, cx));

    // The band's own hitbox spans the window's full width from y=0, so a
    // control whose top is inside it is a control the band swallows.
    let band = eidola_gui::titlebar::DRAG_BAND_HEIGHT.as_f32();
    let top_of = |entries: &[(String, probe::ProbeEntry)], name: &str| {
        let (_, entry) = entries
            .iter()
            .find(|(n, _)| n == name)
            .unwrap_or_else(|| panic!("probe {name:?} missing"));
        entry.bounds.origin.y.as_f32()
    };
    let entries = fresh_entries(cx, window);
    for id in ["eidola", "local"] {
        let top = top_of(&entries, &format!("settings/backends/row/{id}"));
        assert!(
            top >= band,
            "row {id:?} paints at y={top}, inside the {band}px drag band that blocks the mouse"
        );
    }

    let pane = view.read_with(cx, |v, _| v.backends_pane());
    pane.update(cx, |p, cx| p.open_backend("local", cx));
    let entries = fresh_entries(cx, window);
    let top = top_of(&entries, "settings/backends/back");
    assert!(
        top >= band,
        "the way back paints at y={top}, inside the {band}px drag band"
    );

    probe::set_probes_enabled(false);
}

#[gpui::test]
fn space_probes_record_the_trace_disclosure(cx: &mut TestAppContext) {
    // The trace disclosure is an affordance, so it is a probe target — and the
    // annotation is also the driver's selector, so the labels have to say what
    // the click does and what each round was.
    let _guard = probes_on();

    let stores = ready_stores(cx);
    let (window, view) = open_view(cx, |window, cx| {
        cx.new(|cx| SpaceView::new(stores, Some("s".into()), WindowInput::new(cx), window, cx))
    });
    let space = view.read_with(cx, |v, _| v.space().clone());

    let ask = probe_post("a1", "which branch settled it?");
    cx.update(|cx| {
        space.update(cx, |s, cx| {
            s.set_post_tree_for_test(vec![ask], cx);
            s.seed_traces_for_test(vec![eidola_app_core::PostTrace {
                id: "t1".into(),
                anchor_action_id: "a1".into(),
                participant_label: "Mara".into(),
                unanswered: true,
                entries: vec![
                    eidola_app_core::TraceEntry::Tool {
                        action_id: "tc1".into(),
                        request_id: Some("req-1".into()),
                        call_id: "c1".into(),
                        name: "read_thread".into(),
                        arguments: "{\"handle\":\"h1\"}".into(),
                        result: Some("8 posts".into()),
                    },
                    eidola_app_core::TraceEntry::Declined {
                        action_id: "d1".into(),
                        reason: Some("nothing to add".into()),
                    },
                ],
            }]);
        });
    });

    // Collapsed: the toggle is there, its rows are not.
    let entries = fresh_entries(cx, window);
    assert_probe_value(
        &entries,
        "space/post/0/trace/0",
        gpui::Role::Button,
        "Show what this turn did",
        "Mara — declined to respond · 1 tool call",
    );
    assert!(
        !entries
            .iter()
            .any(|(n, _)| n == "space/post/0/trace/0/round/1"),
        "a collapsed disclosure reveals no rows"
    );

    // Expansion is keyed on the turn, not on the post it hangs under.
    cx.update(|cx| {
        space.update(cx, |s, cx| s.toggle_trace("t1", cx));
    });
    let entries = fresh_entries(cx, window);
    assert_probe(
        &entries,
        "space/post/0/trace/0",
        gpui::Role::Button,
        "Hide what this turn did",
    );
    // A round with a recorded exchange is a Link (it opens the Record); a
    // decision has no exchange of its own, so it is a plain list item.
    assert_probe(
        &entries,
        "space/post/0/trace/0/round/1",
        gpui::Role::Link,
        "Round 1: read_thread — {\"handle\":\"h1\"} → 8 posts",
    );
    assert_probe(
        &entries,
        "space/post/0/trace/0/round/2",
        gpui::Role::ListItem,
        "Round 2: declined — nothing to add",
    );

    probe::set_probes_enabled(false);
}

#[gpui::test]
fn space_probes_record_a_disclosure_per_turn(cx: &mut TestAppContext) {
    // A fan-out puts several turns under one post, and a post can be declined
    // twice by one agent. Each turn is its own quiet line, named for the
    // participant that ran it — one aggregated line would credit everybody's
    // activity to whichever turn happened to sort first.
    let _guard = probes_on();

    let stores = ready_stores(cx);
    let (window, view) = open_view(cx, |window, cx| {
        cx.new(|cx| SpaceView::new(stores, Some("s".into()), WindowInput::new(cx), window, cx))
    });
    let space = view.read_with(cx, |v, _| v.space().clone());

    let declined = |id: &str, label: &str, reason: &str| eidola_app_core::PostTrace {
        id: id.into(),
        anchor_action_id: "a1".into(),
        participant_label: label.into(),
        unanswered: true,
        entries: vec![
            eidola_app_core::TraceEntry::Tool {
                action_id: format!("{id}-tc"),
                request_id: Some(format!("{id}-req")),
                call_id: "c1".into(),
                name: "decline".into(),
                arguments: "{}".into(),
                result: Some("Declined.".into()),
            },
            eidola_app_core::TraceEntry::Declined {
                action_id: format!("{id}-d"),
                reason: Some(reason.into()),
            },
        ],
    };

    cx.update(|cx| {
        space.update(cx, |s, cx| {
            s.set_post_tree_for_test(vec![probe_post("a1", "which branch settled it?")], cx);
            s.seed_traces_for_test(vec![
                declined("t-mara", "Mara", "not my area"),
                declined("t-ferris", "Ferris", "Mara covered it"),
            ]);
        });
    });

    let entries = fresh_entries(cx, window);
    assert_probe_value(
        &entries,
        "space/post/0/trace/0",
        gpui::Role::Button,
        "Show what this turn did",
        "Mara — declined to respond · 1 tool call",
    );
    assert_probe_value(
        &entries,
        "space/post/0/trace/1",
        gpui::Role::Button,
        "Show what this turn did",
        "Ferris — declined to respond · 1 tool call",
    );

    // Each opens on its own, and its rounds are its own.
    cx.update(|cx| {
        space.update(cx, |s, cx| s.toggle_trace("t-ferris", cx));
    });
    let entries = fresh_entries(cx, window);
    assert_probe(
        &entries,
        "space/post/0/trace/0",
        gpui::Role::Button,
        "Show what this turn did",
    );
    assert_probe(
        &entries,
        "space/post/0/trace/1",
        gpui::Role::Button,
        "Hide what this turn did",
    );
    assert!(
        !entries
            .iter()
            .any(|(n, _)| n == "space/post/0/trace/0/round/1"),
        "the turn that was not opened reveals nothing"
    );
    assert_probe(
        &entries,
        "space/post/0/trace/1/round/2",
        gpui::Role::ListItem,
        "Round 2: declined — Mara covered it",
    );

    probe::set_probes_enabled(false);
}

#[gpui::test]
fn keyboard_focus_reveals_a_posts_hover_gated_verbs(cx: &mut TestAppContext) {
    // Wave B / audit S7. The Edit and Regenerate verbs are hover-gated, and
    // gpui suppresses hover entirely while the input modality is keyboard — so
    // without a focus-within reveal they are unreachable by exactly the user
    // the keyboard model exists for. Asserted through the probe registry: the
    // verb is *rendered*, not merely conceptually revealed.
    let _guard = probes_on();

    let stores = ready_stores(cx);
    let (window, view) = open_view(cx, |window, cx| {
        cx.new(|cx| SpaceView::new(stores, Some("s".into()), WindowInput::new(cx), window, cx))
    });
    let space = view.read_with(cx, |v, _| v.space().clone());
    cx.update(|cx| {
        space.update(cx, |s, cx| {
            s.set_post_tree_for_test(vec![probe_post("a1", "the quick brown fox")], cx)
        });
    });

    let entries = fresh_entries(cx, window);
    assert!(
        !entries.iter().any(|(n, _)| n == "space/post/0/edit"),
        "the verb is hidden at rest"
    );

    cx.update_window(window, |_, window, cx| {
        view.update(cx, |v, cx| v.focus_post("a1".into(), window, cx));
    })
    .unwrap();
    let entries = fresh_entries(cx, window);
    assert_probe(
        &entries,
        "space/post/0/edit",
        gpui::Role::Button,
        "Edit this post",
    );
}

#[gpui::test]
fn compact_actionable_post_keeps_its_height_when_actions_reveal(cx: &mut TestAppContext) {
    use gpui::{VisualTestContext, px};

    let _guard = probes_on();
    let stores = ready_stores(cx);
    let (window, view) = open_view(cx, |window, cx| {
        cx.new(|cx| SpaceView::new(stores, Some("s".into()), WindowInput::new(cx), window, cx))
    });
    let space = view.read_with(cx, |v, _| v.space().clone());
    cx.update(|cx| {
        space.update(cx, |s, cx| {
            s.set_post_tree_for_test(vec![probe_post("a1", "the quick brown fox")], cx)
        });
    });
    let vcx = VisualTestContext::from_window(window, cx);
    vcx.simulate_resize(gpui::size(px(760.), px(560.)));
    vcx.run_until_parked();

    let resting = fresh_entries(cx, window);
    let resting_height = resting
        .iter()
        .find(|(name, _)| name == "space/post/0")
        .expect("post probe at rest")
        .1
        .bounds
        .size
        .height;
    assert!(
        !resting.iter().any(|(name, _)| name == "space/post/0/edit"),
        "the reserved row remains visually empty at rest"
    );

    cx.update_window(window, |_, window, cx| {
        view.update(cx, |v, cx| v.focus_post("a1".into(), window, cx));
    })
    .unwrap();
    let focused = fresh_entries(cx, window);
    let focused_height = focused
        .iter()
        .find(|(name, _)| name == "space/post/0")
        .expect("focused post probe")
        .1
        .bounds
        .size
        .height;
    assert!(
        (resting_height - focused_height).abs() < px(0.5),
        "revealing compact actions must not resize the post ({resting_height:?} -> {focused_height:?})"
    );
    assert_probe(
        &focused,
        "space/post/0/edit",
        gpui::Role::Button,
        "Edit this post",
    );
}

#[gpui::test]
fn compact_settled_post_keeps_its_action_height_while_another_turn_streams(
    cx: &mut TestAppContext,
) {
    use gpui::{VisualTestContext, px};

    let _guard = probes_on();
    let stores = ready_stores(cx);
    let (window, view) = open_view(cx, |window, cx| {
        cx.new(|cx| SpaceView::new(stores, Some("s".into()), WindowInput::new(cx), window, cx))
    });
    let space = view.read_with(cx, |v, _| v.space().clone());
    cx.update(|cx| {
        space.update(cx, |s, cx| {
            s.set_post_tree_for_test(vec![probe_post("a1", "the quick brown fox")], cx)
        });
    });
    let vcx = VisualTestContext::from_window(window, cx);
    vcx.simulate_resize(gpui::size(px(760.), px(560.)));
    vcx.run_until_parked();

    let settled_height = fresh_entries(cx, window)
        .iter()
        .find(|(name, _)| name == "space/post/0")
        .expect("settled post probe")
        .1
        .bounds
        .size
        .height;

    cx.update(|cx| {
        space.update(cx, |s, cx| {
            s.push_streaming_turn_for_test(None, Some("a1".into()), Default::default(), cx);
        });
    });
    vcx.run_until_parked();

    let streaming_entries = fresh_entries(cx, window);
    let streaming_height = streaming_entries
        .iter()
        .find(|(name, _)| name == "space/post/0")
        .expect("settled post probe while its reply streams")
        .1
        .bounds
        .size
        .height;
    assert!(
        (settled_height - streaming_height).abs() < px(0.5),
        "a settled actionable post must keep its compact action allocation while a reply streams \
         ({settled_height:?} -> {streaming_height:?})"
    );
    assert!(
        !streaming_entries
            .iter()
            .any(|(name, _)| name == "space/post/0/edit"),
        "the unavailable verb stays hidden while streaming"
    );
}

#[gpui::test]
fn compact_post_metadata_stays_inside_its_row_at_large_type(cx: &mut TestAppContext) {
    use gpui::{VisualTestContext, px};

    let _guard = probes_on();
    let stores = ready_stores(cx);
    let (window, view) = open_view(cx, |window, cx| {
        cx.new(|cx| SpaceView::new(stores, Some("s".into()), WindowInput::new(cx), window, cx))
    });
    let author = "A deliberately descriptive participant identity that remains recognizable";
    let backend = "private-inference-workstation-in-the-west-studio";
    let selection = format!("{author}@{backend}");
    let mut post = probe_post("a1", "the metadata must not paint into this prose");
    post.participant = PostParticipant {
        kind: eidola_app_core::ParticipantKind::Agent,
        label: selection.clone(),
    };
    post.action_type = eidola_app_core::ActionType::Inference;
    post.model = Some(selection);
    post.created_at = 1_700_000_000;
    let space = view.read_with(cx, |v, _| v.space().clone());
    cx.update(|cx| {
        space.update(cx, |s, cx| s.set_post_tree_for_test(vec![post], cx));
    });
    cx.update(|cx| gpui_component::Theme::global_mut(cx).font_size = px(24.));
    let vcx = VisualTestContext::from_window(window, cx);
    vcx.simulate_resize(gpui::size(px(760.), px(560.)));
    vcx.run_until_parked();

    let entries = fresh_entries(cx, window);
    let entry = |name: &str| {
        &entries
            .iter()
            .find(|(candidate, _)| candidate == name)
            .unwrap_or_else(|| panic!("missing {name}"))
            .1
    };
    let row = entry("space/post/a1/metadata");
    assert!(
        row.bounds.size.height > px(25.),
        "the probe exercises increased type scale"
    );
    for name in [
        "space/post/a1/metadata/author",
        "space/post/a1/metadata/backend",
        "space/post/a1/metadata/time",
    ] {
        let segment = entry(name);
        assert!(
            segment.bounds.left() >= row.bounds.left()
                && segment.bounds.right() <= row.bounds.right(),
            "{name} must stay inside the compact metadata row: {:?} vs {:?}",
            segment.bounds,
            row.bounds
        );
        assert!(
            segment.bounds.size.width > px(0.),
            "{name} retains a visible allocation"
        );
    }

    let article = entry("space/post/0");
    assert!(
        article.label.contains(author) && article.label.contains(backend),
        "visual truncation must not shorten the accessible byline: {:?}",
        article.label
    );

    probe::set_probes_enabled(false);
}

#[gpui::test]
fn compact_composer_gutters_hold_post_parity_and_the_bottom_bar(cx: &mut TestAppContext) {
    use gpui::{VisualTestContext, px};

    let _guard = probes_on();
    let stores = ready_stores(cx);
    let (window, view) = open_view(cx, |window, cx| {
        cx.new(|cx| SpaceView::new(stores, Some("s".into()), WindowInput::new(cx), window, cx))
    });
    let space = view.read_with(cx, |v, _| v.space().clone());
    let body = "A paragraph long enough that the conversation overflows the window. ".repeat(30);
    cx.update(|cx| {
        space.update(cx, |s, cx| {
            s.set_post_tree_for_test(vec![probe_post("a1", &body)], cx)
        });
    });
    let mut vcx = VisualTestContext::from_window(window, cx);
    const WIN: f32 = 560.0;
    vcx.simulate_resize(gpui::size(px(760.), px(WIN)));
    vcx.run_until_parked();
    // Activate the branch's own auto-minted tail draft (a seeded sibling
    // would sit off-path and float forever) and give it a line so the
    // actions reveal.
    let parents = view.read_with(&vcx, |v, _| v.draft_parents_for_test());
    let tail = parents
        .iter()
        .position(|parent| parent.as_deref() == Some("a1"))
        .expect("the leaf's tail draft exists");
    view.update(&mut vcx, |v, cx| v.activate_draft_for_test(tail, cx));
    vcx.run_until_parked();
    let editor = view
        .read_with(&vcx, |v, _| v.composer_state_for_test())
        .expect("the tail draft is active");
    editor.update(&mut vcx, |editor, cx| editor.set_value("a short draft", cx));
    vcx.run_until_parked();

    // Docked at the document floor: the quad fills the window exactly, the
    // byline sits a full post pad below the slot top (where a post's metadata
    // row sits), and the verbs ride the bottom action bar with real clearance
    // from the window edge.
    // Re-assert the floor each frame while estimated heights converge to
    // measured ones (the floor deepens as they settle).
    for _ in 0..4 {
        view.read_with(&vcx, |v, _| v.scroll_page_to_end_for_test());
        vcx.update(|window, _| window.refresh());
        vcx.run_until_parked();
    }
    let rem_size = vcx.update(|window, _| window.rem_size().as_f32());
    let bar_h = view.read_with(&vcx, |v, _| {
        v.compact_action_occupancy_for_test(760.0, rem_size)
    });
    let entries = fresh_entries(cx, window);
    let entry = |name: &str| {
        &entries
            .iter()
            .find(|(candidate, _)| candidate == name)
            .unwrap_or_else(|| panic!("missing {name}"))
            .1
    };
    let quad = entry("space/composer").bounds;
    assert!(
        quad.origin.y.abs() < px(0.5) && (quad.size.height - px(WIN)).abs() < px(0.5),
        "at the floor the docked quad fills the window exactly: {quad:?}"
    );
    let byline = entry("space/composer/byline").bounds;
    assert!(
        (byline.origin.y - quad.origin.y - px(40.)).abs() < px(1.0),
        "the docked byline sits POST_PAD_Y below the slot top, where a post's \
         metadata row sits (byline {byline:?}, quad {quad:?})"
    );
    let post = entry("space/composer/post").bounds;
    assert!(
        post.origin.y >= px(WIN - bar_h) && post.origin.y + post.size.height <= px(WIN - 8.),
        "Post rides the bottom action bar with clearance from the window edge \
         (post {post:?}, bar {}..{WIN})",
        WIN - bar_h
    );

    // Deactivated at the floor: the bottom bar survives the editor losing
    // its session — rendered by the inactive-tail path, fading in with the
    // slot — so Post meets the reader without a click into the editor first.
    vcx.update(|window, cx| {
        use gpui::Focusable as _;
        let focus = editor.read(cx).focus_handle(cx);
        window.focus(&focus, cx);
    });
    vcx.run_until_parked();
    vcx.simulate_keystrokes("escape");
    vcx.run_until_parked();
    let entries = fresh_entries(cx, window);
    assert!(
        !entries.iter().any(|(name, _)| name == "space/composer"),
        "escape retired the active composer overlay"
    );
    let post = entries
        .iter()
        .find(|(name, _)| name == "space/composer/post")
        .expect("the inactive tail draft keeps its bottom action bar")
        .1
        .bounds;
    assert!(
        post.origin.y >= px(WIN - bar_h) && post.origin.y + post.size.height <= px(WIN - 8.),
        "the inactive bar anchors to the same bottom allocation (post {post:?})"
    );

    // Floating: the byline is not part of the bar (its probe never paints),
    // while the verbs stay on the bottom bar and See in context joins them.
    view.update(&mut vcx, |v, cx| v.activate_draft_for_test(tail, cx));
    vcx.run_until_parked();
    view.read_with(&vcx, |v, _| v.set_page_scroll_for_test(0.0));
    vcx.run_until_parked();
    for _ in 0..2 {
        vcx.update(|window, _| window.refresh());
        vcx.run_until_parked();
    }
    let entries = fresh_entries(cx, window);
    assert!(
        view.read_with(&vcx, |v, _| v.composer_overlayed_for_test()),
        "scrolled to the top, the composer floats"
    );
    assert!(
        !entries
            .iter()
            .any(|(name, _)| name == "space/composer/byline"),
        "the floating bar carries no byline"
    );
    let post = entries
        .iter()
        .find(|(name, _)| name == "space/composer/post")
        .expect("Post stays on the bottom bar while floating")
        .1
        .bounds;
    assert!(
        post.origin.y >= px(WIN - bar_h) && post.origin.y + post.size.height <= px(WIN - 8.),
        "the floating bar keeps its verbs on the bottom action bar (post {post:?})"
    );
    assert_probe(
        &entries,
        "space/composer/home",
        gpui::Role::Button,
        "See in context",
    );

    // Large type: the settled byline anchor derives from the editor's offset,
    // not the separator height, so post parity (POST_PAD_Y under the slot
    // top) holds at every scale — and the taller action bar still keeps its
    // verbs inside the window with clearance.
    cx.update(|cx| gpui_component::Theme::global_mut(cx).font_size = px(24.));
    for _ in 0..4 {
        view.read_with(&vcx, |v, _| v.scroll_page_to_end_for_test());
        vcx.update(|window, _| window.refresh());
        vcx.run_until_parked();
    }
    let rem_size = vcx.update(|window, _| window.rem_size().as_f32());
    assert!(
        rem_size > 20.0,
        "precondition: the window rem follows the enlarged theme ({rem_size})"
    );
    let bar_h = view.read_with(&vcx, |v, _| {
        v.compact_action_occupancy_for_test(760.0, rem_size)
    });
    let entries = fresh_entries(cx, window);
    let entry = |name: &str| {
        &entries
            .iter()
            .find(|(candidate, _)| candidate == name)
            .unwrap_or_else(|| panic!("missing {name}"))
            .1
    };
    let quad = entry("space/composer").bounds;
    let byline = entry("space/composer/byline").bounds;
    assert!(
        (byline.origin.y - quad.origin.y - px(40.)).abs() < px(1.0),
        "at 24px rem the docked byline still tops out POST_PAD_Y under the \
         slot top (byline {byline:?}, quad {quad:?})"
    );
    let post = entry("space/composer/post").bounds;
    assert!(
        post.origin.y >= px(WIN - bar_h) && post.origin.y + post.size.height <= px(WIN - 8.),
        "the scaled bar still holds its verbs clear of the edge (post {post:?})"
    );
}

#[gpui::test]
fn entering_compact_affordances_reveals_an_oversized_posts_action(cx: &mut TestAppContext) {
    use gpui::{VisualTestContext, px};

    let _guard = probes_on();
    let stores = ready_stores(cx);
    let (window, view) = open_view(cx, |window, cx| {
        cx.new(|cx| SpaceView::new(stores, Some("s".into()), WindowInput::new(cx), window, cx))
    });
    let space = view.read_with(cx, |v, _| v.space().clone());
    let body =
        "A long paragraph that keeps wrapping through the compact reading column. ".repeat(90);
    cx.update(|cx| {
        space.update(cx, |s, cx| {
            s.set_post_tree_for_test(vec![probe_post("a1", &body)], cx)
        });
    });
    let mut vcx = VisualTestContext::from_window(window, cx);
    vcx.simulate_resize(gpui::size(px(760.), px(560.)));
    vcx.run_until_parked();

    vcx.simulate_keystrokes("down");
    vcx.run_until_parked();
    let before = fresh_entries(cx, window);
    let action = before
        .iter()
        .find(|(name, _)| name == "space/post/0/edit")
        .expect("focus reveals Edit on the oversized post")
        .1
        .bounds;
    assert!(
        action.origin.y + action.size.height > px(560.),
        "precondition: post-level focus aligns the oversized post's top and leaves its action below the window"
    );
    let before_offset = view.read_with(&vcx, |v, _| v.page_scroll_offset_y_for_test());

    vcx.simulate_keystrokes("enter");
    vcx.run_until_parked();
    let after = fresh_entries(cx, window);
    let action = after
        .iter()
        .find(|(name, _)| name == "space/post/0/edit")
        .expect("entered Edit affordance remains rendered")
        .1
        .bounds;
    assert!(
        action.origin.y >= px(0.) && action.origin.y + action.size.height <= px(560.),
        "the focused compact action is inside the window: {action:?}"
    );
    view.read_with(&vcx, |v, _| {
        assert!(
            v.page_scroll_offset_y_for_test() < before_offset,
            "entering the action row minimally advances the page"
        );
    });
}

#[gpui::test]
fn keyboard_focus_reveals_a_library_rows_verbs(cx: &mut TestAppContext) {
    // The Library's half of audit S7 — the same rule as a post's action gutter:
    // hover-gated verbs must also answer to keyboard focus, because gpui
    // suppresses hover outright while the input modality is keyboard.
    let _guard = probes_on();

    let stores = stub_stores(cx, |s| {
        s.spaces = vec![
            space_info("s1", Some("Tides and the moon")),
            space_info("s2", Some("Borrow checker")),
        ];
    });
    let (window, _view) = open_view(cx, |window, cx| {
        cx.new(|cx| LibraryView::new(stores, window, cx))
    });

    let entries = fresh_entries(cx, window);
    assert!(
        !entries.iter().any(|(n, _)| n == "library/row/0/rename"),
        "the verbs are hidden at rest"
    );

    // Tab into the listing: the first stop is the first row.
    cx.update_window(window, |_, window, cx| window.focus_next(cx))
        .unwrap();
    let entries = fresh_entries(cx, window);
    assert_probe(
        &entries,
        "library/row/0/rename",
        gpui::Role::Button,
        "Rename Tides and the moon",
    );
}

/// A delegated conversation names the one it was opened from — always — and
/// becomes a link to it exactly where the row's other verbs become live.
///
/// The two halves are one rule: the fact belongs on every row (a delegated row
/// is a conversation the reader never started, and at rest it would otherwise
/// stand there unexplained), while the affordance belongs to the revealed row
/// only, because a virtualized listing is one tab stop with a roving cursor and
/// a stop per row would describe an order that omits whatever nobody scrolled
/// to. So the badge says which it is.
#[gpui::test]
fn a_delegated_library_row_names_the_conversation_it_came_from(cx: &mut TestAppContext) {
    let _guard = probes_on();

    let stores = stub_stores(cx, |s| {
        s.spaces = vec![
            delegated_space_info(
                "s1a",
                "Check Friday's tide tables",
                "s1",
                Some("Tides and the moon"),
            ),
            space_info("s1", Some("Tides and the moon")),
            delegated_space_info("s2a", "Second opinion", "s2", None),
        ];
    });
    let (window, _view) = open_view(cx, |window, cx| {
        cx.new(|cx| LibraryView::new(stores, window, cx))
    });

    // At rest: a caption on the delegated rows, nothing on the ordinary one.
    let entries = fresh_entries(cx, window);
    assert_probe(
        &entries,
        "library/row/0/parent",
        gpui::Role::Label,
        "From Tides and the moon",
    );
    assert!(
        !entries.iter().any(|(n, _)| n == "library/row/1/parent"),
        "an ordinary conversation came from nowhere and says nothing"
    );
    // A parent nobody named still names its row's provenance, in the reader's
    // language rather than in a title app-core would have had to invent.
    assert_probe(
        &entries,
        "library/row/2/parent",
        gpui::Role::Label,
        "From an untitled conversation",
    );

    // Revealed — here by the keyboard cursor, the half hover cannot answer for:
    // the badge becomes a link, and says what activating it opens.
    cx.update_window(window, |_, window, cx| window.focus_next(cx))
        .unwrap();
    let entries = fresh_entries(cx, window);
    assert_probe(
        &entries,
        "library/row/0/parent",
        gpui::Role::Link,
        "Open Tides and the moon, the conversation this was delegated from",
    );
    assert_probe(
        &entries,
        "library/row/2/parent",
        gpui::Role::Label,
        "From an untitled conversation",
    );

    // **The badge's label is its own text**, so it is pinned in a locale where
    // an English literal beside the accessor would still read as English: the
    // sighted reader would see the message and a screen reader would hear the
    // literal, in every language but the source one.
    cx.update(|cx| eidola_gui::i18n::apply("fr", cx));
    let entries = fresh_entries(cx, window);
    assert_probe(
        &entries,
        "library/row/0/parent",
        gpui::Role::Link,
        "Ouvrir Tides and the moon, la conversation depuis laquelle celle-ci a été déléguée",
    );
    assert_probe(
        &entries,
        "library/row/2/parent",
        gpui::Role::Label,
        "Depuis une conversation sans titre",
    );
    cx.update(|cx| eidola_gui::i18n::apply("en", cx));
    probe::set_probes_enabled(false);
}

/// Send one key **down** — what a view's own key listener reads (navigation,
/// Escape). Activation of a focused control needs the up too; see
/// [`press_enter`].
fn press_key(cx: &mut TestAppContext, window: AnyWindowHandle, key: &'static str) {
    let ks = gpui::Keystroke::parse(key).unwrap();
    cx.update_window(window, |_, window, cx| {
        window.dispatch_event(
            gpui::PlatformInput::KeyDown(gpui::KeyDownEvent {
                keystroke: ks,
                is_held: false,
                prefer_character_input: false,
            }),
            cx,
        );
    })
    .unwrap();
    cx.run_until_parked();
}

/// Press Enter as a real keyboard activation: gpui maps it on **key up** (the
/// key-down only records the pending activation), and `TestAppContext`'s
/// `dispatch_keystroke` sends the down alone.
fn press_enter(cx: &mut TestAppContext, window: AnyWindowHandle) {
    activate_with(cx, window, "enter");
}

/// [`press_enter`] for any key: a key-down and its key-up.
fn activate_with(cx: &mut TestAppContext, window: AnyWindowHandle, key: &'static str) {
    let ks = gpui::Keystroke::parse(key).unwrap();
    cx.update_window(window, |_, window, cx| {
        window.dispatch_event(
            gpui::PlatformInput::KeyDown(gpui::KeyDownEvent {
                keystroke: ks.clone(),
                is_held: false,
                prefer_character_input: false,
            }),
            cx,
        );
        window.dispatch_event(
            gpui::PlatformInput::KeyUp(gpui::KeyUpEvent { keystroke: ks }),
            cx,
        );
    })
    .unwrap();
    cx.run_until_parked();
}

#[gpui::test]
fn tab_reaches_a_control_that_enter_actually_activates(cx: &mut TestAppContext) {
    // The P1 the focus model had to answer: gpui's Enter/Space activation runs
    // **only the focused element's own click listeners** (and registers the
    // whole keyboard-click block only when it has some), so a probed *wrapper*
    // around a `gpui_component::Button` is a tab stop that can never fire —
    // it rings, eats a Tab, and does nothing, with the working control one Tab
    // further on. `probe_delegating` takes the wrapper out of the tab order so
    // Tab lands on the button that owns the handler.
    //
    // Driven end to end: Tab into the listing, Tab to the focused row's verbs,
    // press Enter, and the space is archived.
    let _guard = probes_on();

    let stores = stub_stores(cx, |s| {
        s.spaces = vec![
            space_info("s1", Some("Tides and the moon")),
            space_info("s2", Some("Borrow checker")),
        ];
    });
    let spaces = stores.spaces.clone();
    let (window, _view) = open_view(cx, |window, cx| {
        cx.new(|cx| LibraryView::new(stores, window, cx))
    });

    // Stop 1: the listing itself (one tab stop, roving cursor on row 0), which
    // is what reveals that row's verbs.
    cx.update_window(window, |_, window, cx| window.focus_next(cx))
        .unwrap();
    let entries = fresh_entries(cx, window);
    assert_probe(
        &entries,
        "library/row/0/archive",
        gpui::Role::Button,
        "Archive Tides and the moon",
    );

    // Stops 2 and 3: the focused row's Rename then Archive. Exactly two — a
    // probed wrapper before each would make it four, and the second press
    // would land on the dead rename wrapper instead.
    cx.update_window(window, |_, window, cx| {
        window.focus_next(cx);
        window.focus_next(cx);
    })
    .unwrap();
    press_enter(cx, window);

    let titles: Vec<String> = spaces.read_with(cx, |s, _| {
        s.list().iter().filter_map(|s| s.title.clone()).collect()
    });
    assert_eq!(
        titles,
        vec!["Borrow checker".to_string()],
        "Enter on the focused Archive verb archived the space"
    );
}

#[gpui::test]
fn library_arrows_rove_the_listing_and_enter_opens_a_space(cx: &mut TestAppContext) {
    // `uniform_list` materializes only the visible window, so a tab stop per
    // row is a tab order that cannot contain the rows you haven't scrolled to
    // — Tab simply walked off the end of the visible slice and left the
    // library. The listing is therefore one tab stop with a roving cursor (the
    // shape the space tree already ships): ↑/↓/Home/End move the cursor, the
    // focused row reveals its verbs, and Enter opens it.
    let _guard = probes_on();

    let stores = stub_stores(cx, |s| {
        s.spaces = vec![
            space_info("s1", Some("Tides and the moon")),
            space_info("s2", Some("Borrow checker")),
            space_info("s3", Some("Sourdough")),
        ];
    });
    let (window, view) = open_view(cx, |window, cx| {
        cx.new(|cx| LibraryView::new(stores, window, cx))
    });

    cx.update_window(window, |_, window, cx| window.focus_next(cx))
        .unwrap();
    let entries = fresh_entries(cx, window);
    view.read_with(cx, |v, cx| assert_eq!(v.focused_row_for_test(cx), Some(0)));
    assert!(
        entries.iter().any(|(n, _)| n == "library/row/0/rename")
            && !entries.iter().any(|(n, _)| n == "library/row/1/rename"),
        "only the cursor's row reveals its verbs"
    );

    cx.simulate_keystrokes(window, "down");
    let entries = fresh_entries(cx, window);
    view.read_with(cx, |v, cx| assert_eq!(v.focused_row_for_test(cx), Some(1)));
    assert_probe(
        &entries,
        "library/row/1/rename",
        gpui::Role::Button,
        "Rename Borrow checker",
    );
    assert!(
        !entries.iter().any(|(n, _)| n == "library/row/0/rename"),
        "the cursor moved, so row 0's verbs went with it"
    );

    cx.simulate_keystrokes(window, "end");
    view.read_with(cx, |v, cx| assert_eq!(v.focused_row_for_test(cx), Some(2)));
    cx.simulate_keystrokes(window, "down");
    view.read_with(cx, |v, cx| {
        assert_eq!(
            v.focused_row_for_test(cx),
            Some(2),
            "the last row is the end"
        )
    });
    cx.simulate_keystrokes(window, "home");
    view.read_with(cx, |v, cx| assert_eq!(v.focused_row_for_test(cx), Some(0)));
    cx.simulate_keystrokes(window, "up");
    view.read_with(cx, |v, cx| {
        assert_eq!(
            v.focused_row_for_test(cx),
            Some(0),
            "the first row is the top"
        )
    });

    cx.simulate_keystrokes(window, "down enter");
    view.read_with(cx, |v, _| {
        assert_eq!(
            v.open_space_requests_for_test(),
            1,
            "Enter opened the row the cursor was on"
        );
    });
}

/// Walk the window's whole Tab cycle and return how many distinct stops it
/// contains. `focus_next` wraps, so a repeat ends the walk — and it is a no-op
/// when there is nothing to reach, so an *unchanged* focus ends it too (the
/// window's root handle is tracked but is not itself a stop, and would
/// otherwise be miscounted as one).
fn tab_stop_count(cx: &mut TestAppContext, window: AnyWindowHandle) -> usize {
    draw(cx, window);
    let focused = |cx: &mut TestAppContext| {
        cx.update_window(window, |_, window, cx| {
            window.focused(cx).map(|h| format!("{h:?}"))
        })
        .unwrap()
    };
    let mut seen: Vec<String> = Vec::new();
    let mut prev = focused(cx);
    for _ in 0..200 {
        cx.update_window(window, |_, window, cx| window.focus_next(cx))
            .unwrap();
        let id = focused(cx);
        if id == prev {
            break;
        }
        let Some(id) = id else { break };
        if seen.contains(&id) {
            break;
        }
        seen.push(id.clone());
        prev = Some(id);
    }
    seen.len()
}

#[gpui::test]
fn a_listing_contributes_one_tab_stop_regardless_of_row_count(cx: &mut TestAppContext) {
    // The classification cure for `Role::ListItem`. `listitem` is a
    // *structural* role, and treating it as interactive handed a tab stop to
    // every static row (a declined trace round, a footnote with nowhere to
    // navigate) while the clickable rows it was meant for live in
    // `uniform_list`s, where a per-row stop can only ever reach the
    // materialized window. Both listings rove instead — so the window's tab
    // order does not grow with the data.
    let _guard = probes_on();

    let stores = stub_stores(cx, |_| {});
    let (window, view) = open_view(cx, |window, cx| {
        cx.new(|cx| RecordView::new(stores, window, cx))
    });
    view.update(cx, |v, cx| {
        v.select_section(RecordSection::Requests, cx);
        v.set_requests_for_test(vec![stub_request("req-1")], false);
    });
    let one = tab_stop_count(cx, window);

    view.update(cx, |v, _| {
        v.set_requests_for_test(
            (1..=5).map(|i| stub_request(&format!("req-{i}"))).collect(),
            false,
        );
    });
    let five = tab_stop_count(cx, window);

    assert_eq!(
        one, five,
        "five rows must contribute exactly what one row does: the listing's own stop"
    );
}

#[gpui::test]
fn record_arrows_rove_the_listing_and_enter_opens_a_detail(cx: &mut TestAppContext) {
    // The Record's listings are virtualized too, so they take the Library's
    // shape: one tab stop, a roving cursor, Enter opens the row it sits on.
    let _guard = probes_on();

    let stores = stub_stores(cx, |_| {});
    let (window, view) = open_view(cx, |window, cx| {
        cx.new(|cx| RecordView::new(stores, window, cx))
    });
    view.update(cx, |v, cx| {
        v.select_section(RecordSection::Requests, cx);
        v.set_requests_for_test(
            (1..=3).map(|i| stub_request(&format!("req-{i}"))).collect(),
            false,
        );
    });
    draw(cx, window);
    cx.update_window(window, |_, window, cx| {
        view.update(cx, |v, cx| v.focus_listing_for_test(window, cx));
    })
    .unwrap();
    view.read_with(cx, |v, _| assert_eq!(v.focused_row_for_test(), Some(0)));

    cx.simulate_keystrokes(window, "down");
    view.read_with(cx, |v, _| assert_eq!(v.focused_row_for_test(), Some(1)));
    cx.simulate_keystrokes(window, "end");
    view.read_with(cx, |v, _| assert_eq!(v.focused_row_for_test(), Some(2)));
    cx.simulate_keystrokes(window, "home");
    view.read_with(cx, |v, _| assert_eq!(v.focused_row_for_test(), Some(0)));

    cx.simulate_keystrokes(window, "down enter");
    view.read_with(cx, |v, _| {
        assert_eq!(
            v.detail_pending(),
            Some("req-2"),
            "Enter opened the detail of the row the cursor was on"
        );
    });
}

#[gpui::test]
fn library_cursor_clamps_when_its_row_disappears(cx: &mut TestAppContext) {
    // Rows come and go under a roving cursor — archive the one it sits on and
    // a stored index points one past the end, where Enter is dead and no row
    // draws the ring. The effective cursor is clamped on read instead, so it
    // lands on the new last row and stays live.
    let _guard = probes_on();

    let stores = stub_stores(cx, |s| {
        s.spaces = vec![
            space_info("s1", Some("Tides and the moon")),
            space_info("s2", Some("Borrow checker")),
        ];
    });
    let (window, view) = open_view(cx, |window, cx| {
        cx.new(|cx| LibraryView::new(stores, window, cx))
    });

    cx.update_window(window, |_, window, cx| window.focus_next(cx))
        .unwrap();
    cx.simulate_keystrokes(window, "end");
    view.read_with(cx, |v, cx| assert_eq!(v.focused_row_for_test(cx), Some(1)));

    view.update(cx, |v, cx| v.archive("s2".into(), cx));
    view.read_with(cx, |v, cx| {
        assert_eq!(
            v.focused_row_for_test(cx),
            Some(0),
            "the cursor lands on the new last row rather than past the end"
        );
    });

    // …and it is still live: the row it now sits on opens.
    let entries = fresh_entries(cx, window);
    assert_probe(
        &entries,
        "library/row/0/rename",
        gpui::Role::Button,
        "Rename Tides and the moon",
    );
    cx.simulate_keystrokes(window, "enter");
    view.read_with(cx, |v, _| {
        assert_eq!(v.open_space_requests_for_test(), 1, "Enter still opens");
    });
}

#[gpui::test]
fn a_disabled_control_is_not_a_tab_stop(cx: &mut TestAppContext) {
    use eidola_gui::updates::UpdatesView;
    // The hazard the activation hoist introduces: with the handler on the
    // probed wrapper, the widget's own disabled state no longer guards the
    // keyboard. (A *pointer* press is still refused inside the widget, which
    // stops propagation on mouse-down while disabled, so the wrapper never
    // arms.) So the wrapper mirrors it: disabled means no tab stop.
    let _guard = probes_on();

    let idle = stub_stores(cx, |s| s.update_checking = false);
    let (idle_window, _v) = open_view(cx, |window, cx| {
        cx.new(|cx| UpdatesView::new(idle, window, cx))
    });
    let entries = fresh_entries(cx, idle_window);
    assert_probe(&entries, "updates/check", gpui::Role::Button, "Check Now");
    let idle_stops = tab_stop_count(cx, idle_window);

    let busy = stub_stores(cx, |s| s.update_checking = true);
    let (busy_window, _v) = open_view(cx, |window, cx| {
        cx.new(|cx| UpdatesView::new(busy, window, cx))
    });
    let entries = fresh_entries(cx, busy_window);
    assert_probe(&entries, "updates/check", gpui::Role::Button, "Checking…");
    let busy_stops = tab_stop_count(cx, busy_window);

    assert_eq!(
        busy_stops,
        idle_stops - 1,
        "the check affordance is still announced, but leaves the tab order while \
         it cannot be actioned"
    );
}

#[gpui::test]
fn library_cursor_yields_to_a_verb_it_tabs_into(cx: &mut TestAppContext) {
    // Two questions, two predicates. Tab from the listing into the cursor row's
    // Rename verb makes the *verb* the focused element — it paints its own ring
    // — so the row must stop claiming the cursor, or one focus is indicated
    // twice and AT is told a row is focused while a button inside it really is.
    // The verbs must nevertheless stay revealed: they are what the Tab reached.
    let _guard = probes_on();

    let stores = stub_stores(cx, |s| {
        s.spaces = vec![
            space_info("s1", Some("Tides and the moon")),
            space_info("s2", Some("Borrow checker")),
        ];
    });
    let (window, view) = open_view(cx, |window, cx| {
        cx.new(|cx| LibraryView::new(stores, window, cx))
    });

    cx.update_window(window, |_, window, cx| window.focus_next(cx))
        .unwrap();
    let entries = fresh_entries(cx, window);
    assert!(entries.iter().any(|(n, _)| n == "library/row/0/rename"));
    let (cursor, revealed) = cx
        .update_window(window, |_, window, cx| {
            view.read_with(cx, |v, cx| v.cursor_and_reveal_for_test(window, cx))
        })
        .unwrap();
    assert_eq!(
        (cursor, revealed),
        (Some(0), Some(0)),
        "the listing itself holds focus: it is both the cursor and the reveal"
    );

    // Tab on to the row's Rename verb.
    cx.update_window(window, |_, window, cx| window.focus_next(cx))
        .unwrap();
    let entries = fresh_entries(cx, window);
    let (cursor, revealed) = cx
        .update_window(window, |_, window, cx| {
            view.read_with(cx, |v, cx| v.cursor_and_reveal_for_test(window, cx))
        })
        .unwrap();
    assert_eq!(cursor, None, "the verb owns the focus indication now");
    assert_eq!(revealed, Some(0), "…and its row keeps showing the verbs");
    assert!(
        entries.iter().any(|(n, _)| n == "library/row/0/archive"),
        "including the one Tab has not reached yet"
    );
}

#[gpui::test]
fn a_faded_minimap_contributes_no_tab_stops(cx: &mut TestAppContext) {
    // The minimap's cells take their press handler only while the strip is up
    // (a faded 36px strip must contain nothing), so at rest each is a
    // `Role::Button` with no click listener of its own — and gpui's Enter/Space
    // runs only the focused element's own listeners. Left as stops they were N
    // dead ones at the end of every space window's tab order.
    let _guard = probes_on();

    let stores = ready_stores(cx);
    let (window, view) = open_view(cx, |window, cx| {
        cx.new(|cx| SpaceView::new(stores, Some("s".into()), WindowInput::new(cx), window, cx))
    });
    let space = view.read_with(cx, |v, _| v.space().clone());
    cx.update(|cx| {
        space.update(cx, |s, cx| {
            s.set_post_tree_for_test(
                vec![
                    probe_post("a1", "the root post"),
                    probe_post("a2", "the reply"),
                ],
                cx,
            )
        });
    });

    let entries = fresh_entries(cx, window);
    let cells = entries
        .iter()
        .filter(|(n, _)| n.starts_with("space/minimap/cell/"))
        .count();
    assert!(cells > 0, "the fixture really does render minimap cells");
    let faded = tab_stop_count(cx, window);

    view.update(cx, |v, cx| v.set_minimap_visible_for_test(true, cx));
    let live = tab_stop_count(cx, window);

    assert_eq!(
        faded + cells,
        live,
        "every cell is a stop while the map is up and none while it is faded"
    );
}

#[gpui::test]
fn record_spend_group_header_is_a_readable_node(cx: &mut TestAppContext) {
    // The roving cursor walks display rows, and a spending group header is one
    // of them — navigable, not activatable. `aria_active_descendant` resolves
    // through the a11y *node* tree, and gpui pushes a node only for an element
    // carrying a role, so without one the pointer at a header is silently
    // dropped. `Label` gives it a node and keeps it out of the tab order.
    let _guard = probes_on();

    let stores = stub_stores(cx, |_| {});
    let (window, view) = open_view(cx, |window, cx| {
        cx.new(|cx| RecordView::new(stores, window, cx))
    });
    view.update(cx, |v, cx| {
        v.select_section(RecordSection::Spending, cx);
        v.set_spending_for_test(vec![stub_spend("req-1")], false);
    });

    let entries = fresh_entries(cx, window);
    let (_, header) = entries
        .iter()
        .find(|(n, _)| n == "record/spend/header/0")
        .expect("the group header carries an a11y node");
    assert_eq!(header.role, gpui::Role::Label);
    assert!(
        header.label.contains("credential"),
        "and reads as what it captions: {:?}",
        header.label
    );
}

/// Two regimes for `gpui-component` widgets that self-annotate for AccessKit,
/// each enforced **immediately after the constructor** (the placement is what
/// makes this source scan reliable):
///
/// - **Hoisted controls** (`Button`, `Checkbox`): the probed wrapper is the
///   accessible control (role, label, focus, activation), so the widget is
///   made presentational via `.role(RoleOverride::Presentational)` — without
///   it AT sees two nodes for one control.
/// - **Focus-bearing controls** (`Input`, `Textarea`, `Switch`): the widget
///   owns the tracked focus handle, so *it* must be the node or AT reports
///   focus on the window root — it carries its label builder (`.aria_label(..)`;
///   `Switch`: `.accessibility_label(..)`) and the wrapper is a bounds-only
///   probe (`probe_bounds`, no node).
///
/// The scan covers every call site, whether or not a test renders it.
#[test]
fn self_annotating_widgets_opt_out_of_their_own_a11y_nodes() {
    let crate_root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
    let mut offenders = Vec::new();
    let mut stack = vec![
        crate_root.join("src"),
        crate_root.join("../eidola-gui-common/src"),
    ];
    let mut seen = 0usize;
    while let Some(dir) = stack.pop() {
        for entry in std::fs::read_dir(&dir).unwrap() {
            let path = entry.unwrap().path();
            if path.is_dir() {
                stack.push(path);
                continue;
            }
            if path.extension().and_then(|e| e.to_str()) != Some("rs") {
                continue;
            }
            let text = std::fs::read_to_string(&path).unwrap();
            for needle in [
                "Button::new(",
                "Input::new(",
                "Textarea::new(",
                "Checkbox::new(",
                "Switch::new(",
            ] {
                let mut from = 0;
                while let Some(pos) = text[from..].find(needle) {
                    let start = from + pos;
                    // Skip matches that are part of a longer path segment
                    // (e.g. `WindowInput::new`): require a non-identifier
                    // character before the widget name.
                    let named_ok = text[..start]
                        .chars()
                        .next_back()
                        .is_none_or(|c| !c.is_alphanumeric() && c != '_');
                    // Walk to the constructor's matching close paren, then
                    // require the opt-out as the next builder call.
                    let open = start + needle.len() - 1;
                    let mut depth = 0usize;
                    let mut end = None;
                    for (i, c) in text[open..].char_indices() {
                        match c {
                            '(' => depth += 1,
                            ')' => {
                                depth -= 1;
                                if depth == 0 {
                                    end = Some(open + i + 1);
                                    break;
                                }
                            }
                            _ => {}
                        }
                    }
                    if named_ok {
                        seen += 1;
                        let rest = &text[end.expect("unbalanced parens")..];
                        let rest: String = rest.chars().filter(|c| !c.is_whitespace()).collect();
                        let required = match needle {
                            "Input::new(" | "Textarea::new(" => ".aria_label(",
                            "Switch::new(" => ".accessibility_label(",
                            _ => ".role(RoleOverride::Presentational)",
                        };
                        if !rest.starts_with(required) {
                            let line = text[..start].matches('\n').count() + 1;
                            offenders.push(format!(
                                "{}:{line} (wants `{required}..` first)",
                                path.display()
                            ));
                        }
                    }
                    from = start + needle.len();
                }
            }
        }
    }
    assert!(
        seen >= 30,
        "the scan found only {seen} widget constructors — the needle set or \
         src layout changed; fix the scan rather than losing the gate"
    );
    assert!(
        offenders.is_empty(),
        "self-annotating widgets missing their regime's annotation \
         immediately after the constructor (Button/Checkbox: \
         `.role(RoleOverride::Presentational)`, the wrapper is the control; \
         Input/Textarea: `.aria_label(..)`, Switch: `.accessibility_label(..)`, \
         the widget is the node — see AGENTS.md → Accessibility & QA probes):\n{}",
        offenders.join("\n")
    );
}

// ---------------------------------------------------------------------------
// The space inspector (task 26.2) — the per-space settings panel. Its rows are
// ordinary probed affordances; the one that has to be exactly right is the
// router's cost note, which is what discloses per-post billing.
// ---------------------------------------------------------------------------

fn inspector_stores(cx: &mut TestAppContext, settings: eidola_app_core::SpaceSettings) -> Stores {
    stub_stores(cx, |s| {
        s.config_state = Some(probe_config_state());
        s.space_settings = Some(("s".into(), settings));
    })
}

fn open_inspector(
    cx: &mut TestAppContext,
    settings: eidola_app_core::SpaceSettings,
) -> (AnyWindowHandle, Entity<SpaceView>) {
    let stores = inspector_stores(cx, settings);
    let (window, view) = open_view(cx, |window, cx| {
        cx.new(|cx| SpaceView::new(stores, Some("s".into()), WindowInput::new(cx), window, cx))
    });
    cx.update_window(window, |_, window, cx| {
        view.update(cx, |v, cx| v.set_inspector_open_for_test(true, window, cx))
    })
    .unwrap();
    cx.run_until_parked();
    (window, view)
}

#[gpui::test]
fn space_inspector_probes_its_rows(cx: &mut TestAppContext) {
    let _guard = probes_on();

    let (window, _view) = open_inspector(cx, eidola_app_core::SpaceSettings::default());
    let entries = fresh_entries(cx, window);

    // The panel is a complementary landmark: settings *about* the conversation.
    assert_probe(
        &entries,
        "space/inspector",
        gpui::Role::Complementary,
        "Inspector",
    );
    // The title field's node is the `Input` itself (the two-regime rule), so
    // the wrapper is bounds-only — role and label describe it for the driver.
    assert_probe(
        &entries,
        "space/inspector/title",
        gpui::Role::TextInput,
        "Space title",
    );
    // The number is the thing a reader most wants from a stepper, so it rides
    // its own settled `Label` node rather than living in a node-less div.
    assert_probe_value(
        &entries,
        "space/inspector/cascade",
        gpui::Role::Label,
        "Cascade limit",
        "4",
    );
    assert_probe(
        &entries,
        "space/inspector/cascade/dec",
        gpui::Role::Button,
        "Decrease cascade limit",
    );
    assert_probe(
        &entries,
        "space/inspector/cascade/inc",
        gpui::Role::Button,
        "Increase cascade limit",
    );
    // The picker announces its selection — "Off" is a normal choice, and the
    // label alone would say nothing about whether this space bills per post.
    assert_probe_value(
        &entries,
        "space/inspector/router",
        gpui::Role::Button,
        "Router model",
        "Off",
    );

    probe::set_probes_enabled(false);
}

#[gpui::test]
fn space_inspector_router_cost_note_is_exactly_remote_conditional(cx: &mut TestAppContext) {
    let _guard = probes_on();

    // A local (engine-served) router is genuinely free — no cost copy.
    let (window, _view) = open_inspector(
        cx,
        eidola_app_core::SpaceSettings {
            cascade_limit: 4,
            router_model: Some("tiny@local".into()),
            ..Default::default()
        },
    );
    let entries = fresh_entries(cx, window);
    assert!(
        !entries
            .iter()
            .any(|(n, _)| n == "space/inspector/router/cost"),
        "a local router must not claim a per-call cost"
    );

    // A remote one bills an inference on every post, and says so inline.
    let (window, _view) = open_inspector(
        cx,
        eidola_app_core::SpaceSettings {
            cascade_limit: 4,
            router_model: Some("gemma4-31b@eidola".into()),
            ..Default::default()
        },
    );
    let entries = fresh_entries(cx, window);
    assert_probe(
        &entries,
        "space/inspector/router/cost",
        gpui::Role::Label,
        "Every post in this space is routed through this model, billed per call. Local models \
         route free.",
    );

    probe::set_probes_enabled(false);
}

#[gpui::test]
fn space_inspector_failed_settings_read_offers_a_retry_not_a_default(cx: &mut TestAppContext) {
    // "Failed is not empty": a failed read must not render as cascade 4 /
    // router Off with live controls that would write over settings we never
    // managed to read.
    let _guard = probes_on();

    let stores = inspector_stores(cx, eidola_app_core::SpaceSettings::default());
    let settings_store = stores.space_settings.clone();
    cx.update(|cx| {
        settings_store.update(cx, |s, _| s.set_failed_for_test("s", "database is locked"))
    });
    let (window, view) = open_view(cx, |window, cx| {
        cx.new(|cx| SpaceView::new(stores, Some("s".into()), WindowInput::new(cx), window, cx))
    });
    cx.update_window(window, |_, window, cx| {
        view.update(cx, |v, cx| v.set_inspector_open_for_test(true, window, cx))
    })
    .unwrap();
    cx.run_until_parked();

    let entries = fresh_entries(cx, window);
    assert_probe(
        &entries,
        "space/inspector/retry",
        gpui::Role::Button,
        "Retry",
    );
    assert!(
        !entries.iter().any(|(n, _)| n == "space/inspector/cascade"),
        "a failed read shows no plausible default"
    );

    probe::set_probes_enabled(false);
}

/// **Two failed sections, and each Retry has to be its own control.** The Space
/// section and the Participants section read different stores and fail
/// independently, so both `load_error_panel`s can stand in one panel — and the
/// shared helper used to hard-code its button's element id (`load-retry`) while
/// neither section root carries an id of its own, so the two buttons resolved to
/// the *same* `GlobalElementId`. gpui keys per-element state on that id (and
/// derives each AccessKit node id from its hash), so the pair shared one
/// `pending_mouse_down`: mouse-up dispatches its capture phase in paint order,
/// the Space panel's handler ran first, found the press the *Participants*
/// button had armed, saw its own hitbox unhovered and swallowed it — leaving the
/// second Retry inert in the one state where Retry is the only way forward
/// (`ensure` declines once a `Failed` cell exists). Codex review, PR #278.
///
/// Driven against a real core, because the proof is that the click *lands*: the
/// retry has to have something to succeed at.
#[gpui::test]
fn each_failed_section_gets_a_retry_of_its_own(cx: &mut TestAppContext) {
    use gpui::{Modifiers, VisualTestContext, px};

    let _guard = probes_on();
    cx.executor().allow_parking();
    let _ = rustls::crypto::CryptoProvider::install_default(eidola_tls::provider());
    let dir = tempfile::tempdir().unwrap();
    let core = std::sync::Arc::new(
        eidola_app_core::AppCore::new(dir.path().to_path_buf(), dir.path().join("data"))
            .expect("open core"),
    );
    core.runtime()
        .block_on(core.set_base_url("eidola", "https://127.0.0.1:1/v1".into()))
        .unwrap();
    let space = core
        .runtime()
        .block_on(core.create_space(None))
        .expect("create space")
        .id;
    let stores = cx.update(|cx| Stores::for_test(core.clone(), cx));
    let backing = Backing::with_app(core, dir, cx);

    let (window, view) = open_view(cx, |window, cx| {
        cx.new(|cx| {
            SpaceView::new(
                stores.clone(),
                Some(space.clone()),
                WindowInput::new(cx),
                window,
                cx,
            )
        })
    });
    cx.update_window(window, |_, window, cx| {
        view.update(cx, |v, cx| v.set_inspector_open_for_test(true, window, cx))
    })
    .unwrap();
    // Wide enough that the panel splits the window rather than floating over it.
    let vcx = VisualTestContext::from_window(window, cx);
    vcx.simulate_resize(gpui::size(px(900.), px(700.)));
    vcx.run_until_parked();
    poll_until(cx, "both sections load", |cx| {
        stores
            .participants
            .read_with(cx, |s, _| !s.list(&space).is_empty())
            && stores
                .space_settings
                .read_with(cx, |s, _| s.settings(&space).has_value())
    });
    // Nothing either section asked for may still be travelling: a read that
    // landed after the staging below would replace the failure with its
    // answer, taking a panel (and its Retry) away before the press.
    backing.settle();

    // Both reads fail — two panels, two Retrys.
    cx.update(|cx| {
        stores
            .participants
            .update(cx, |s, _| s.set_failed_for_test(&space, "boom"));
        stores
            .space_settings
            .update(cx, |s, _| s.set_failed_for_test(&space, "boom"));
    });
    let entries = fresh_entries(cx, window);
    let bounds = |name: &str| {
        entries
            .iter()
            .find(|(n, _)| n == name)
            .unwrap_or_else(|| panic!("{name} painted"))
            .1
            .bounds
    };
    let space_retry = bounds("space/inspector/retry");
    let participants_retry = bounds("space/inspector/participants/retry");
    assert_ne!(
        space_retry.center(),
        participants_retry.center(),
        "precondition: the two panels stand side by side"
    );

    // The real gesture, on the *second* panel's button.
    let mut vcx = VisualTestContext::from_window(window, cx);
    vcx.simulate_click(participants_retry.center(), Modifiers::default());
    vcx.run_until_parked();

    poll_until(cx, "the participants read is retried", |cx| {
        stores
            .participants
            .read_with(cx, |s, _| s.participants(&space).has_value())
    });
    // A wrongly retried Space read would land on its own schedule; once
    // everything has settled, it has.
    backing.settle();
    assert!(
        stores
            .space_settings
            .read_with(cx, |s, _| s.settings(&space).error().is_some()),
        "and the press belonged to the button it landed on — the Space section's \
         read was never retried"
    );

    probe::set_probes_enabled(false);
}

/// Poll `run_until_parked` until `pred` holds — a real-core read round-trips
/// through the tokio runtime, which `run_until_parked` alone can return before.
fn poll_until(
    cx: &mut TestAppContext,
    what: &str,
    mut pred: impl FnMut(&mut TestAppContext) -> bool,
) {
    for _ in 0..400 {
        cx.run_until_parked();
        if pred(cx) {
            return;
        }
        std::thread::sleep(std::time::Duration::from_millis(25));
    }
    panic!("timed out waiting until {what}");
}

/// **Neither refusal may stand in for the other.** The panel writes to two
/// stores — the title goes through `SpacesStore` (the Library index), the rows
/// through `SpaceSettingsStore` — and while one band chose between them, an
/// older settings refusal shadowed a newer rename refusal: the title field
/// snapped back to the stored name with nothing on screen to say why, and
/// nothing ever cleared the settings refusal to reveal it. Both bands render,
/// the title's first, and each carries its own dismiss.
#[gpui::test]
fn space_inspector_shows_a_title_refusal_beside_a_standing_settings_one(cx: &mut TestAppContext) {
    let _guard = probes_on();

    let stores = stub_stores(cx, |s| {
        s.config_state = Some(probe_config_state());
        s.space_settings = Some(("s".into(), eidola_app_core::SpaceSettings::default()));
        s.spaces = vec![space_info("s", Some("Tides"))];
    });
    // An older settings refusal, standing (nothing has cleared it)…
    stores.space_settings.update(cx, |s, _| {
        s.set_op_error_for_test(
            "s",
            eidola_app_core::error::AppError::Config {
                message: "cascade limit below the floor".into(),
            },
        )
    });
    // …and then a rename this space refused, which is what the reader just
    // watched undo itself in the title field.
    stores.spaces.update(cx, |s, cx| {
        s.settle_for_test(
            Some("s".into()),
            Ok(vec![space_info("s", Some("Tides"))]),
            Some(eidola_gui::stores::spaces::SpaceRefusal::Rename(
                eidola_app_core::error::AppError::NotConfigured {
                    message: "space not found: s".into(),
                },
            )),
            cx,
        )
    });

    let view_stores = stores.clone();
    let (window, view) = open_view(cx, |window, cx| {
        cx.new(|cx| {
            SpaceView::new(
                view_stores,
                Some("s".into()),
                WindowInput::new(cx),
                window,
                cx,
            )
        })
    });
    cx.update_window(window, |_, window, cx| {
        view.update(cx, |v, cx| v.set_inspector_open_for_test(true, window, cx))
    })
    .unwrap();
    cx.run_until_parked();

    let entries = fresh_entries(cx, window);
    assert_probe(
        &entries,
        "space/inspector/title-error",
        gpui::Role::Alert,
        "Couldn't rename this space. Something this needs is missing or isn't set up. Details: “space not found: s”",
    );
    assert_probe(
        &entries,
        "space/inspector/error",
        gpui::Role::Alert,
        "There's a problem with a setting or a value. Details: “cascade limit below the floor”",
    );
    // Each is acknowledged on its own — the × says "I have read this", and the
    // other fact stays on screen.
    assert_probe(
        &entries,
        "space/inspector/title-error/dismiss",
        gpui::Role::Button,
        "Dismiss",
    );
    assert_probe(
        &entries,
        "space/inspector/error/dismiss",
        gpui::Role::Button,
        "Dismiss",
    );

    stores
        .spaces
        .update(cx, |s, cx| s.dismiss_op_error_for("s", cx));
    let entries = fresh_entries(cx, window);
    assert!(
        !entries
            .iter()
            .any(|(n, _)| n == "space/inspector/title-error"),
        "the dismissed refusal leaves"
    );
    assert_probe(
        &entries,
        "space/inspector/error",
        gpui::Role::Alert,
        "There's a problem with a setting or a value. Details: “cascade limit below the floor”",
    );

    probe::set_probes_enabled(false);
}

/// **The destination list is bounded *and* virtualized.** An unbounded column
/// inside a popover clipped its own overflow, putting the far conversations out
/// of reach; a capped height alone fixed the reach and left the cost, building
/// an element — hover style, click closure, probe — for every conversation the
/// reader has ever had, on every frame the picker stood open (Codex review, PR
/// #280). The Library is a history, not a menu, so this takes the shape the
/// doctrine already names for fixed-height lists: `uniform_list` renders the
/// visible window and nothing else.
#[gpui::test]
fn space_quote_destination_list_is_bounded(cx: &mut TestAppContext) {
    let _guard = probes_on();

    let many: Vec<_> = (0..60)
        .map(|i| space_info(&format!("s{i}"), Some(&format!("Conversation {i}"))))
        .collect();
    let stores = stub_stores(cx, |s| {
        s.config_state = Some(probe_config_state());
        s.eidola_trust = Some(probe_eidola_trust());
        s.spaces = many;
    });
    let (window, view) = open_view(cx, |window, cx| {
        cx.new(|cx| SpaceView::new(stores, Some("s0".into()), WindowInput::new(cx), window, cx))
    });
    let space = view.read_with(cx, |v, _| v.space().clone());
    let mut post = probe_post("a1", "the quick brown fox");
    post.blocks[0].id = "b1".into();
    cx.update(|cx| {
        space.update(cx, |s, cx| s.set_post_tree_for_test(vec![post], cx));
    });
    draw(cx, window);
    cx.update_window(window, |_, window, cx| {
        view.update(cx, |v, cx| v.select_in_post_for_test("a1", 4..15, cx));
        view.update(cx, |v, cx| {
            v.quote_elsewhere(&eidola_gui::actions::QuoteElsewhere, window, cx)
        });
    })
    .unwrap();

    let entries = fresh_entries(cx, window);
    let (_, picker) = entries
        .iter()
        .find(|(n, _)| n == "space/quote-destination")
        .expect("the picker painted");
    assert!(
        picker.bounds.size.height <= gpui::px(400.),
        "59 destinations must not grow the popover past a popover's height: {:?}",
        picker.bounds.size.height
    );
    // Only the visible window materializes. The count is what the frame paid
    // for: 59 candidates, a 220px cap, 22px rows — a dozen or so, never the
    // whole Library.
    let rows = entries
        .iter()
        .filter(|(n, _)| {
            n.starts_with("space/quote-destination/") && n[24..].parse::<u32>().is_ok()
        })
        .count();
    assert!(
        rows > 0 && rows <= 16,
        "the list renders its visible window, not all 59 destinations: {rows}"
    );
    assert!(
        entries
            .iter()
            .any(|(n, _)| n == "space/quote-destination/0"),
        "starting at the top"
    );
    // And the list itself is the `List` landmark, since `uniform_list` cannot
    // carry a role.
    assert_probe(
        &entries,
        "space/quote-destination/list",
        gpui::Role::List,
        "Conversations",
    );
    assert!(
        !entries
            .iter()
            .any(|(n, _)| n == "space/quote-destination/58"),
        "the far end of the index is not materialized at rest"
    );

    // **The arc the single tab stop exists for.** The list holds the keyboard,
    // End moves the cursor to the last destination, and `scroll_to_item`
    // materializes it — so a row no tab order could have contained is now
    // painted, readable, and the one Enter would arm.
    cx.simulate_keystrokes(window, "end");
    let entries = fresh_entries(cx, window);
    let (_, last) = entries
        .iter()
        .find(|(n, _)| n == "space/quote-destination/58")
        .expect("the cursor scrolled the last destination into being");
    assert_eq!(last.role, gpui::Role::ListItem, "a managed descendant");
    assert!(
        !entries
            .iter()
            .any(|(n, _)| n == "space/quote-destination/0"),
        "…and the window moved: the first row is gone from the slice"
    );

    probe::set_probes_enabled(false);
}

/// **The index has three states, and the picker reads all of them** (Codex
/// review, PR #280). `list()` answers `&[]` for a read that failed exactly as
/// it does for a genuinely empty Library, so collapsing them told the reader
/// "no other conversations" about a failure — with nothing to press, and
/// nothing else in a space window that ever re-reads the index.
#[gpui::test]
fn space_quote_destination_reads_the_index_states_apart(cx: &mut TestAppContext) {
    let _guard = probes_on();

    // An index that has not answered: `stub` leaves an empty seed `NotLoaded`.
    let stores = stub_stores(cx, |s| {
        s.config_state = Some(probe_config_state());
        s.eidola_trust = Some(probe_eidola_trust());
    });
    let spaces = stores.spaces.clone();
    let (window, view) = open_view(cx, |window, cx| {
        cx.new(|cx| SpaceView::new(stores, Some("s".into()), WindowInput::new(cx), window, cx))
    });
    let space = view.read_with(cx, |v, _| v.space().clone());
    let mut post = probe_post("a1", "the quick brown fox");
    post.blocks[0].id = "b1".into();
    cx.update(|cx| {
        space.update(cx, |s, cx| s.set_post_tree_for_test(vec![post], cx));
    });
    draw(cx, window);
    cx.update_window(window, |_, window, cx| {
        view.update(cx, |v, cx| v.select_in_post_for_test("a1", 4..15, cx));
        view.update(cx, |v, cx| {
            v.quote_elsewhere(&eidola_gui::actions::QuoteElsewhere, window, cx)
        });
    })
    .unwrap();

    let unanswered = fresh_entries(cx, window);
    assert_probe_value(
        &unanswered,
        "space/quote-destination/empty",
        gpui::Role::Status,
        "Conversations",
        "Loading…",
    );
    assert!(
        !unanswered
            .iter()
            .any(|(n, _)| n == "space/quote-destination/retry"),
        "a read in flight is not a failure, so there is nothing to retry yet"
    );

    // A failed *initial* read: say so, and offer the door back — the only one
    // there is, since nothing else in this window re-reads the index.
    cx.update(|cx| {
        spaces.update(cx, |s, cx| {
            s.settle_for_test(None, Err("database is locked"), None, cx)
        });
    });
    let failed = fresh_entries(cx, window);
    assert_probe_value(
        &failed,
        "space/quote-destination/empty",
        gpui::Role::Status,
        "Conversations",
        "Couldn't load your conversations.",
    );
    assert_probe(
        &failed,
        "space/quote-destination/retry",
        gpui::Role::Button,
        "Retry",
    );

    // And a genuinely empty Library keeps the honest sentence, with nothing to
    // retry — a reader with one conversation has nowhere else to quote into.
    cx.update(|cx| {
        spaces.update(cx, |s, cx| {
            s.settle_for_test(None, Ok(Vec::new()), None, cx)
        });
    });
    let empty = fresh_entries(cx, window);
    assert_probe_value(
        &empty,
        "space/quote-destination/empty",
        gpui::Role::Status,
        "Conversations",
        "No other conversations yet.",
    );
    assert!(
        !empty
            .iter()
            .any(|(n, _)| n == "space/quote-destination/retry"),
        "nothing failed, so nothing offers a retry"
    );

    probe::set_probes_enabled(false);
}

/// The cross-space creation UI and the denied-follow notice (task 37): the
/// destination picker's rows, the statement the reader must be shown, its two
/// verbs, and the notice's own dismiss — every one a driver target and an
/// AccessKit node.
#[gpui::test]
fn space_probes_record_the_quote_destination_and_denied_follow(cx: &mut TestAppContext) {
    let _guard = probes_on();

    let stores = stub_stores(cx, |s| {
        s.config_state = Some(probe_config_state());
        s.eidola_trust = Some(probe_eidola_trust());
        s.spaces = vec![
            space_info("s", Some("Here")),
            space_info("other", Some("Tides")),
        ];
    });
    let (window, view) = open_view(cx, |window, cx| {
        cx.new(|cx| SpaceView::new(stores, Some("s".into()), WindowInput::new(cx), window, cx))
    });
    let space = view.read_with(cx, |v, _| v.space().clone());
    let mut post = probe_post("a1", "the quick brown fox");
    post.blocks[0].id = "b1".into();
    cx.update(|cx| {
        space.update(cx, |s, cx| s.set_post_tree_for_test(vec![post], cx));
    });
    draw(cx, window);

    cx.update_window(window, |_, window, cx| {
        view.update(cx, |v, cx| v.select_in_post_for_test("a1", 4..15, cx));
        view.update(cx, |v, cx| {
            v.quote_elsewhere(&eidola_gui::actions::QuoteElsewhere, window, cx)
        });
    })
    .unwrap();
    let names = fresh_names(cx, window);
    assert!(
        names.contains(&"space/quote-destination".to_string())
            && names.contains(&"space/quote-destination/0".to_string()),
        "the destination picker and its rows are probed: {names:?}"
    );

    // Arming one grows the statement — carried as the node's **value**, the
    // channel a screen reader reads, because it is the content of the surface
    // rather than its name.
    cx.update_window(window, |_, window, cx| {
        view.update(cx, |v, cx| {
            v.arm_quote_destination_for_test("other", "Tides", window, cx)
        });
    })
    .unwrap();
    draw(cx, window);
    let entries = probe::window_entries(window.window_id().as_u64());
    let note = entries
        .iter()
        .find(|(n, _)| n == "space/quote-destination/note")
        .expect("the visibility statement is probed");
    assert!(
        note.1
            .value
            .as_ref()
            .is_some_and(|v| v.contains("visible to everyone in Tides")),
        "the statement names the destination: {:?}",
        note.1.value
    );
    let names: Vec<String> = entries.iter().map(|(n, _)| n.to_string()).collect();
    assert!(
        names.contains(&"space/quote-destination/confirm".to_string())
            && names.contains(&"space/quote-destination/cancel".to_string()),
        "both verbs are probed: {names:?}"
    );

    // The denied follow's quiet notice: an Alert carrying its sentence, plus a
    // dismiss.
    cx.update_window(window, |_, window, cx| {
        view.update(cx, |v, cx| {
            v.close_quote_destination(window, cx);
            v.report_navigation_failure_for_test(
                eidola_app_core::error::AppError::NotAParticipant {
                    participant_id: "p1".into(),
                    action_id: "a-private".into(),
                },
                cx,
            );
        });
    })
    .unwrap();
    draw(cx, window);
    let entries = probe::window_entries(window.window_id().as_u64());
    let notice = entries
        .iter()
        .find(|(n, _)| n == "space/reference-notice")
        .expect("the denial notice is probed");
    assert_eq!(notice.1.role, gpui::Role::Alert);
    let said = notice.1.value.clone().unwrap_or_default();
    assert!(
        said.contains("don't take part in"),
        "the sentence rides as the value: {said}"
    );
    assert!(
        !said.contains("a-private") && !said.contains("p1"),
        "and it names nothing about the refused conversation: {said}"
    );
    let names: Vec<String> = entries.iter().map(|(n, _)| n.to_string()).collect();
    assert!(
        names.contains(&"space/reference-notice/dismiss".to_string()),
        "the notice is dismissible: {names:?}"
    );

    probe::set_probes_enabled(false);
}

/// **The candidate list is bounded and virtualized.** The picker offers every
/// live agent the reader could add, and a seeded space owns an agent — so this
/// list grows with their *conversations*, exactly as the Library does (Codex
/// review, PR #280). The panel around it scrolls, which the virtualized-list
/// doctrine warns about; the warning's mechanism is `Auto` sizing collapsing
/// with no parent height to fill, and this list's height is explicit, so the
/// question is settled here rather than argued: the rows paint, and only the
/// visible ones do.
#[gpui::test]
fn space_inspector_invite_list_is_bounded(cx: &mut TestAppContext) {
    let _guard = probes_on();
    let (window, view) = open_participants_inspector(cx);
    cx.update_window(window, |_, window, cx| {
        view.update(cx, |v, cx| v.inspector_begin_invite(window, cx));
        view.update(cx, |v, cx| {
            v.seed_invite_candidates_for_test(
                (0..60)
                    .map(|i| eidola_app_core::GrantableAgent {
                        id: format!("agent-{i}"),
                        label: format!("Agent {i}"),
                        shared: true,
                        home_space_title: None,
                    })
                    .collect(),
                cx,
            )
        });
    })
    .unwrap();

    let entries = fresh_entries(cx, window);
    let rows = entries
        .iter()
        .filter(|(n, _)| {
            n.starts_with("space/inspector/participants/invite/")
                && n.rsplit('/')
                    .next()
                    .is_some_and(|t| t.parse::<u32>().is_ok())
        })
        .count();
    assert!(
        rows > 0,
        "the list renders inside the panel's own scroller — it does not collapse: {:?}",
        entries.iter().map(|(n, _)| n).collect::<Vec<_>>()
    );
    assert!(
        rows <= 14,
        "…and only its visible window, never all 60 candidates: {rows}"
    );
    assert_probe(
        &entries,
        "space/inspector/participants/invite/list",
        gpui::Role::List,
        "Agents you can invite",
    );
    assert!(
        !entries
            .iter()
            .any(|(n, _)| n == "space/inspector/participants/invite/59"),
        "the far end is not materialized at rest"
    );

    // The same arc: the list is the tab stop, End moves the cursor to the last
    // candidate, and `scroll_to_item` materializes it.
    let list = view
        .read_with(cx, |v, _| v.invite_list_focus_handle())
        .expect("the form is open");
    cx.update_window(window, |_, window, cx| window.focus(&list, cx))
        .unwrap();
    cx.simulate_keystrokes(window, "end");
    let entries = fresh_entries(cx, window);
    let (_, last) = entries
        .iter()
        .find(|(n, _)| n == "space/inspector/participants/invite/59")
        .expect("the cursor scrolled the last candidate into being");
    assert_eq!(last.role, gpui::Role::ListItem, "a managed descendant");

    // **Reopening starts at the top.** The scroll handle is a view field, so it
    // outlives the form: a reopened list left showing the far end while its
    // fresh cursor sat on candidate 0 would arm someone nobody could see
    // (Codex review, PR #280).
    cx.update_window(window, |_, window, cx| {
        view.update(cx, |v, cx| v.inspector_cancel_invite(window, cx));
        view.update(cx, |v, cx| v.inspector_begin_invite(window, cx));
        view.update(cx, |v, cx| {
            v.seed_invite_candidates_for_test(
                (0..60)
                    .map(|i| eidola_app_core::GrantableAgent {
                        id: format!("agent-{i}"),
                        label: format!("Agent {i}"),
                        shared: true,
                        home_space_title: None,
                    })
                    .collect(),
                cx,
            )
        });
    })
    .unwrap();
    let entries = fresh_entries(cx, window);
    assert!(
        entries
            .iter()
            .any(|(n, _)| n == "space/inspector/participants/invite/0"),
        "the reopened list shows the candidate its cursor is on"
    );
    assert!(
        !entries
            .iter()
            .any(|(n, _)| n == "space/inspector/participants/invite/59"),
        "…and not where the last one was left"
    );

    probe::set_probes_enabled(false);
}

/// The grant door (task 37): "Invite an agent…" beside Add, and the form it
/// opens — whose exit is probed in every state, including the one where the
/// stub has no backend to list candidates from.
#[gpui::test]
fn space_inspector_invite_probes_its_door_and_its_form(cx: &mut TestAppContext) {
    let _guard = probes_on();
    let (window, view) = open_participants_inspector(cx);

    let names = fresh_names(cx, window);
    assert!(
        names.contains(&"space/inspector/participants/invite".to_string()),
        "the grant door sits with the roster's other verbs: {names:?}"
    );

    cx.update_window(window, |_, window, cx| {
        view.update(cx, |v, cx| v.inspector_begin_invite(window, cx));
    })
    .unwrap();
    let names = fresh_names(cx, window);
    assert!(
        names.contains(&"space/inspector/participants/invite/form".to_string()),
        "the form is a named group: {names:?}"
    );
    assert!(
        names.contains(&"space/inspector/participants/invite/cancel".to_string()),
        "and its way out is offered even with nothing to list: {names:?}"
    );
    assert!(
        !names.contains(&"space/inspector/participants/invite".to_string()),
        "the door is replaced by the form it opened: {names:?}"
    );

    probe::set_probes_enabled(false);
}

/// **An affordance may not offer what the core refuses.**
///
/// A `brief` — the post an agent writes to open a delegated conversation —
/// renders in the assistant column, because its author *is* an agent and the
/// byline and the column are right. What it is not is a *response*: nothing was
/// inferred, so there is no attempt to repeat, and `regenerate` refuses it
/// (`AppError::WrongPostKind`). The role alone cannot tell the two apart, so
/// the row carries the fact and the gutter reads it.
///
/// Edit is checked from the other side: it is offered on `role == eidola_app_core::PostRole::User`,
/// which is exactly the `user_input` the core allows, so a brief never had that
/// ghost — asserted here so it stays that way.
#[gpui::test]
fn a_brief_offers_no_regenerate_and_an_answer_still_does(cx: &mut TestAppContext) {
    let _guard = probes_on();

    let stores = ready_stores(cx);
    let (window, view) = open_view(cx, |window, cx| {
        cx.new(|cx| SpaceView::new(stores, Some("s".into()), WindowInput::new(cx), window, cx))
    });
    let space = view.read_with(cx, |v, _| v.space().clone());

    let mut brief = probe_post("a1", "Check the tide tables for Friday.");
    brief.action_type = eidola_app_core::ActionType::Brief;
    brief.participant = PostParticipant {
        kind: eidola_app_core::ParticipantKind::Agent,
        label: "Navigator".into(),
    };
    let mut answer = probe_post("a2", "Low water at 06:12 and 18:41.");
    answer.action_type = eidola_app_core::ActionType::Inference;
    answer.parent_action_id = Some("a1".into());
    answer.participant = PostParticipant {
        kind: eidola_app_core::ParticipantKind::Agent,
        label: "Surveyor".into(),
    };
    cx.update(|cx| {
        space.update(cx, |s, cx| {
            s.set_post_tree_for_test(vec![brief, answer], cx)
        });
    });
    draw(cx, window);

    // One gutter at a time (hover is a single row), so an absent verb is absent
    // rather than merely unrevealed.
    cx.update(|cx| {
        view.update(cx, |v, cx| v.reveal_post_affordances_for_test("a1", cx));
    });
    let names = fresh_names(cx, window);
    assert!(
        !names.contains(&"space/post/0/regenerate".to_string()),
        "a brief was never inferred, so there is nothing to regenerate: {names:?}"
    );
    assert!(
        !names.contains(&"space/post/0/edit".to_string()),
        "and it is not the reader's post to edit either: {names:?}"
    );

    // The agent's actual answer keeps the verb — this is the half that fails if
    // the rule were "no assistant post may be regenerated".
    cx.update(|cx| {
        view.update(cx, |v, cx| v.reveal_post_affordances_for_test("a2", cx));
    });
    let names = fresh_names(cx, window);
    assert!(
        names.contains(&"space/post/1/regenerate".to_string()),
        "an inferred answer is still regenerable: {names:?}"
    );

    probe::set_probes_enabled(false);
}

/// **A window onto a room you only watch offers no verb that would be
/// refused.**
///
/// The human can open any conversation their agents opened between themselves,
/// and what opens is an ordinary window. App-core refuses every acting verb
/// there (`AppError::NotJoined`) and that refusal is the guarantee; this is the
/// window declining to offer what it knows would be refused. Both facts have
/// to be known before it does: the roster has answered and does not carry the
/// human, and the settings have answered that this is not an agent's
/// **notebook** — which the human is also not a member of, and may nonetheless
/// write in.
#[gpui::test]
fn a_room_the_reader_only_watches_offers_no_regenerate(cx: &mut TestAppContext) {
    let _guard = probes_on();

    let agent_only = vec![eidola_app_core::ParticipantInfo {
        id: "agent-a".into(),
        scope: "global".into(),
        source: eidola_app_core::ParticipantSource::Referenced,
        kind: eidola_app_core::ParticipantKind::Agent,
        label: "Surveyor".into(),
        model_ref: Some("gemma4-31b".into()),
        model_notices: Vec::new(),
        system_prompt: None,
        notify_policy: "all".into(),
        role: "member".into(),
        seed: None,
        reference: None,
        reasoning_effort: None,
    }];
    let stores = stub_stores(cx, |s| {
        s.config_state = Some(probe_config_state());
        s.eidola_trust = Some(probe_eidola_trust());
        // The roster has answered, and the reader is not in it.
        s.participants = Some(("s".to_string(), agent_only));
        // …and this is not a notebook, so the refusal really applies.
        s.space_settings = Some((
            "s".to_string(),
            eidola_app_core::SpaceSettings {
                notebook_owner_participant_id: None,
                ..Default::default()
            },
        ));
    });
    let (window, view) = open_view(cx, |window, cx| {
        cx.new(|cx| SpaceView::new(stores, Some("s".into()), WindowInput::new(cx), window, cx))
    });
    let space = view.read_with(cx, |v, _| v.space().clone());

    let mut answer = probe_post("a1", "Low water at 06:12.");
    answer.action_type = eidola_app_core::ActionType::Inference;
    answer.participant = PostParticipant {
        kind: eidola_app_core::ParticipantKind::Agent,
        label: "Surveyor".into(),
    };
    cx.update(|cx| {
        space.update(cx, |s, cx| s.set_post_tree_for_test(vec![answer], cx));
    });
    draw(cx, window);
    cx.update(|cx| {
        view.update(cx, |v, cx| v.reveal_post_affordances_for_test("a1", cx));
    });

    let names = fresh_names(cx, window);
    assert!(
        !names.contains(&"space/post/0/regenerate".to_string()),
        "an inferred answer is regenerable in general — but not by someone who has not joined \
         the conversation, because the core refuses it: {names:?}"
    );

    // **No door into acting, anywhere on the surface.** The band's `+` opens
    // Reply and Ask together, so it is gone; Ask is the sharp one, because it
    // is the single acting verb app-core cannot refuse on the reader's behalf
    // (it drives `respond_stream_as`, which names the agent it acts as and is
    // the door a turn driver uses) — an Ask chip that renders is a billed
    // inference that will run.
    for probe_name in ["space/band/add", "space/band/menu"] {
        assert!(
            !names.contains(&probe_name.to_string()),
            "{probe_name} opens Reply and Ask, which a watching reader may not do: {names:?}"
        );
    }
    assert!(
        !names
            .iter()
            .any(|n| n.starts_with("space/band/menu/ask/") || n.starts_with("space/cascade/ask/")),
        "and no Ask reaches the surface by any route: {names:?}"
    );

    probe::set_probes_enabled(false);
}

/// The same conversation, read by a **member** — every affordance the test
/// above finds absent is present here, so that one is proving suppression
/// rather than an empty fixture.
#[gpui::test]
fn a_room_the_reader_belongs_to_keeps_its_verbs(cx: &mut TestAppContext) {
    let _guard = probes_on();

    let roster = vec![
        eidola_app_core::ParticipantInfo {
            id: eidola_app_core::HUMAN_PARTICIPANT_ID.into(),
            scope: "global".into(),
            source: eidola_app_core::ParticipantSource::Referenced,
            kind: eidola_app_core::ParticipantKind::Human,
            label: "User".into(),
            model_ref: None,
            model_notices: Vec::new(),
            system_prompt: None,
            notify_policy: "explicit".into(),
            role: "owner".into(),
            seed: None,
            reference: None,
            reasoning_effort: None,
        },
        eidola_app_core::ParticipantInfo {
            id: "agent-a".into(),
            scope: "global".into(),
            source: eidola_app_core::ParticipantSource::Referenced,
            kind: eidola_app_core::ParticipantKind::Agent,
            label: "Surveyor".into(),
            model_ref: Some("gemma4-31b".into()),
            model_notices: Vec::new(),
            system_prompt: None,
            notify_policy: "all".into(),
            role: "member".into(),
            seed: None,
            reference: None,
            reasoning_effort: None,
        },
    ];
    let stores = stub_stores(cx, |s| {
        s.config_state = Some(probe_config_state());
        s.eidola_trust = Some(probe_eidola_trust());
        s.participants = Some(("s".to_string(), roster));
        s.space_settings = Some((
            "s".to_string(),
            eidola_app_core::SpaceSettings {
                notebook_owner_participant_id: None,
                ..Default::default()
            },
        ));
    });
    let (window, view) = open_view(cx, |window, cx| {
        cx.new(|cx| SpaceView::new(stores, Some("s".into()), WindowInput::new(cx), window, cx))
    });
    let space = view.read_with(cx, |v, _| v.space().clone());

    let mut answer = probe_post("a1", "Low water at 06:12.");
    answer.action_type = eidola_app_core::ActionType::Inference;
    answer.participant = PostParticipant {
        kind: eidola_app_core::ParticipantKind::Agent,
        label: "Surveyor".into(),
    };
    cx.update(|cx| {
        space.update(cx, |s, cx| s.set_post_tree_for_test(vec![answer], cx));
    });
    draw(cx, window);
    cx.update(|cx| {
        view.update(cx, |v, cx| v.reveal_post_affordances_for_test("a1", cx));
    });

    let names = fresh_names(cx, window);
    assert!(
        names.contains(&"space/post/0/regenerate".to_string()),
        "a member may regenerate an inferred answer: {names:?}"
    );
    assert!(
        names.contains(&"space/band/add".to_string()),
        "and reach Reply and Ask: {names:?}"
    );

    probe::set_probes_enabled(false);
}

/// **The gate has to converge, and its interim must not be the open one.**
///
/// The verdict reads two cells that land asynchronously, and the roster's
/// arrival is what asks for the second. Two failures live there, and this
/// walks the ordering that finds both: the observers must *re-drive* the
/// request rather than merely repaint (otherwise the notebook cell is never
/// asked for, and the gate sits on "unknown" for the life of the window), and
/// "unknown" must not mean "may act" once the roster has answered without the
/// reader in it — that window is exactly where an Ask nobody downstream will
/// refuse would be a billed inference.
///
/// The cost is a notebook's verbs for as long as one cell takes to answer.
/// That they come back is asserted here rather than assumed.
#[gpui::test]
fn the_acting_gate_converges_and_its_interim_withholds(cx: &mut TestAppContext) {
    let _guard = probes_on();

    // Nothing seeded: neither cell has answered.
    let stores = stub_stores(cx, |s| {
        s.config_state = Some(probe_config_state());
        s.eidola_trust = Some(probe_eidola_trust());
    });
    let participants = stores.participants.clone();
    let settings = stores.space_settings.clone();
    let (window, view) = open_view(cx, |window, cx| {
        cx.new(|cx| SpaceView::new(stores, Some("s".into()), WindowInput::new(cx), window, cx))
    });
    let space = view.read_with(cx, |v, _| v.space().clone());

    let mut answer = probe_post("a1", "Low water at 06:12.");
    answer.action_type = eidola_app_core::ActionType::Inference;
    answer.model = Some("gemma4-31b".into());
    answer.participant = PostParticipant {
        kind: eidola_app_core::ParticipantKind::Agent,
        label: "Surveyor".into(),
    };
    cx.update(|cx| {
        space.update(cx, |s, cx| s.set_post_tree_for_test(vec![answer], cx));
    });
    draw(cx, window);
    cx.update(|cx| {
        view.update(cx, |v, cx| v.reveal_post_affordances_for_test("a1", cx));
    });

    // **Roster unanswered: the verbs are there.** An ordinary conversation —
    // where the reader is always a member — must not flicker on the way in,
    // and until the roster speaks there is nothing to suspect.
    let names = fresh_names(cx, window);
    assert!(
        names.contains(&"space/post/0/regenerate".to_string()),
        "an unanswered roster must not cost an ordinary room its verbs: {names:?}"
    );

    // **The roster answers without the reader.** This is the whole window the
    // second cell exists to close, and until it answers the verbs go.
    cx.update(|cx| {
        participants.update(cx, |p, cx| {
            p.seed_for_test(
                "s",
                vec![eidola_app_core::ParticipantInfo {
                    id: "agent-a".into(),
                    scope: "global".into(),
                    source: eidola_app_core::ParticipantSource::Referenced,
                    kind: eidola_app_core::ParticipantKind::Agent,
                    label: "Surveyor".into(),
                    model_ref: Some("gemma4-31b".into()),
                    model_notices: Vec::new(),
                    system_prompt: None,
                    notify_policy: "all".into(),
                    role: "member".into(),
                    seed: None,
                    reference: None,
                    reasoning_effort: None,
                }],
            );
            cx.notify();
        });
    });
    let names = fresh_names(cx, window);
    assert!(
        !names.contains(&"space/post/0/regenerate".to_string()),
        "provably not a member, and nothing yet says this is a notebook: {names:?}"
    );
    assert!(
        !names.contains(&"space/band/add".to_string()),
        "and no door into Reply or the billed Ask: {names:?}"
    );

    // **The notebook cell answers, and the verbs come back.** A notebook
    // legitimately lacks the human and legitimately allows writing, so the
    // suppression above has to be an interim rather than a verdict.
    cx.update(|cx| {
        settings.update(cx, |s, cx| {
            s.seed_for_test(
                "s",
                eidola_app_core::SpaceSettings {
                    notebook_owner_participant_id: Some("agent-a".into()),
                    ..Default::default()
                },
            );
            cx.notify();
        });
    });
    let names = fresh_names(cx, window);
    assert!(
        names.contains(&"space/post/0/regenerate".to_string()),
        "a notebook's reader gets its verbs back once the cell answers: {names:?}"
    );
    assert!(
        names.contains(&"space/band/add".to_string()),
        "including the door into Reply and Ask: {names:?}"
    );

    probe::set_probes_enabled(false);
}

/// **Chrome belongs to a post that made a request.**
///
/// A `brief` renders in the assistant column because its author is an agent,
/// but nothing was requested for it: no model, no backend, no spend. Reading
/// its byline as a model reference named a serving backend that never served
/// it — and `parse_model_ref` takes any label, so the author's own name became
/// one. The accessible label folds the same pair, so both follow one fix.
#[gpui::test]
fn a_brief_wears_no_backend_and_an_answer_still_does(cx: &mut TestAppContext) {
    let _guard = probes_on();

    let stores = ready_stores(cx);
    let (window, view) = open_view(cx, |window, cx| {
        cx.new(|cx| SpaceView::new(stores, Some("s".into()), WindowInput::new(cx), window, cx))
    });
    let space = view.read_with(cx, |v, _| v.space().clone());

    let mut brief = probe_post("a1", "Check the tide tables for Friday.");
    brief.action_type = eidola_app_core::ActionType::Brief;
    brief.model = None;
    brief.participant = PostParticipant {
        kind: eidola_app_core::ParticipantKind::Agent,
        label: "Navigator".into(),
    };
    let mut answer = probe_post("a2", "Low water at 06:12.");
    answer.action_type = eidola_app_core::ActionType::Inference;
    answer.parent_action_id = Some("a1".into());
    answer.model = Some("gemma4-31b".into());
    answer.participant = PostParticipant {
        kind: eidola_app_core::ParticipantKind::Agent,
        label: "Surveyor".into(),
    };
    cx.update(|cx| {
        space.update(cx, |s, cx| {
            s.set_post_tree_for_test(vec![brief, answer], cx)
        });
    });
    draw(cx, window);

    let entries = fresh_entries(cx, window);
    let names: Vec<String> = entries.iter().map(|(n, _)| n.clone()).collect();
    assert!(
        !names.contains(&"space/post/a1/metadata/backend".to_string()),
        "a brief made no request, so it wears no serving backend: {names:?}"
    );
    assert!(
        names.contains(&"space/post/a2/metadata/backend".to_string()),
        "an inference keeps its chrome: {names:?}"
    );

    // The accessible label folds the same byline pair, so it is where the
    // claim was actually spoken: "Navigator · Eidola" for a post that reached
    // no backend. It now names the author and stops.
    let label_of = |name: &str| {
        entries
            .iter()
            .find(|(n, _)| n == name)
            .unwrap_or_else(|| panic!("{name} is probed: {entries:?}"))
            .1
            .label
            .clone()
    };
    assert_eq!(
        label_of("space/post/0"),
        "Navigator",
        "the brief's spoken label is its author, not a model name parsed out of it"
    );
    assert!(
        label_of("space/post/1").contains("Eidola"),
        "an inference still says where it was served: {:?}",
        label_of("space/post/1")
    );

    probe::set_probes_enabled(false);
}

/// **The gate's loading is re-driven by the cells it waits on.**
///
/// `viewer_may_act` reads two cells; `ensure_viewer_gate` asks for the second
/// only once the first has answered without the reader in it. Nothing else in
/// this window rebuilds on either store, so if their observers merely repaint,
/// that request is never made and the gate waits forever — which, before the
/// interim was made to fail closed, meant the billed Ask stayed exposed for the
/// life of the window.
///
/// Asserted lexically because it cannot be asserted otherwise here: a stubbed
/// store has no `AppCore`, so its `refresh` completes nothing and the request
/// leaves no trace to observe. What is checkable is that the trigger is wired,
/// and that is the half that was missing.
#[test]
fn the_acting_gates_cells_re_drive_its_loading() {
    let source = include_str!("../../eidola-gui-common/src/space_view/mod.rs");
    for store in ["stores.participants", "stores.space_settings"] {
        let at = source
            .find(&format!("cx.observe(&{store},"))
            .unwrap_or_else(|| panic!("{store} is observed by SpaceView"));
        // The observer's own body — up to the next observer registration.
        let body_end = source[at..]
            .find("cx.observe")
            .map(|i| at + i)
            .and_then(|start| {
                source[start + 10..]
                    .find("cx.observe")
                    .map(|i| start + 10 + i)
            })
            .unwrap_or(source.len());
        assert!(
            source[at..body_end].contains("ensure_viewer_gate"),
            "{store}'s observer must re-drive ensure_viewer_gate, not merely repaint: its \
             arrival is what asks for the acting gate's other cell, and nothing else here \
             rebuilds"
        );
    }
}

/// **A cell that is answered and failing is still answered.**
///
/// A refresh that fails over a good snapshot resolves to `Failed { prior }`,
/// and every consumer goes on showing the prior — `ParticipantsStore::list`,
/// which is what the Ask chips render from, reads through `Loadable::value()`
/// for exactly that reason. A gate that asked instead for `Loaded` called that
/// state unknown, and the roster's unknown means "may act": so a failed
/// refresh handed the verbs back *over the very roster that proves the reader
/// is not a member*, with the chips drawn from that same retained list.
///
/// The cure is that both sides ask `value()`, so they cannot disagree about
/// whether the roster is known. This walks it on both cells, in both
/// directions.
#[gpui::test]
fn a_retained_roster_still_answers_the_acting_gate(cx: &mut TestAppContext) {
    let _guard = probes_on();

    let stores = stub_stores(cx, |s| {
        s.config_state = Some(probe_config_state());
        s.eidola_trust = Some(probe_eidola_trust());
    });
    let participants = stores.participants.clone();
    let settings = stores.space_settings.clone();
    let (window, view) = open_view(cx, |window, cx| {
        cx.new(|cx| SpaceView::new(stores, Some("s".into()), WindowInput::new(cx), window, cx))
    });
    let space = view.read_with(cx, |v, _| v.space().clone());

    let mut answer = probe_post("a1", "Low water at 06:12.");
    answer.action_type = eidola_app_core::ActionType::Inference;
    answer.model = Some("gemma4-31b".into());
    answer.participant = PostParticipant {
        kind: eidola_app_core::ParticipantKind::Agent,
        label: "Surveyor".into(),
    };
    cx.update(|cx| {
        space.update(cx, |s, cx| s.set_post_tree_for_test(vec![answer], cx));
    });
    draw(cx, window);
    cx.update(|cx| {
        view.update(cx, |v, cx| v.reveal_post_affordances_for_test("a1", cx));
    });

    let agent_roster = vec![eidola_app_core::ParticipantInfo {
        id: "agent-a".into(),
        scope: "global".into(),
        source: eidola_app_core::ParticipantSource::Referenced,
        kind: eidola_app_core::ParticipantKind::Agent,
        label: "Surveyor".into(),
        model_ref: Some("gemma4-31b".into()),
        model_notices: Vec::new(),
        system_prompt: None,
        notify_policy: "all".into(),
        role: "member".into(),
        seed: None,
        reference: None,
        reasoning_effort: None,
    }];

    // A roster without the reader, and an answered second cell: suppressed.
    cx.update(|cx| {
        participants.update(cx, |p, cx| {
            p.seed_for_test("s", agent_roster.clone());
            cx.notify();
        });
        settings.update(cx, |s, cx| {
            s.seed_for_test("s", eidola_app_core::SpaceSettings::default());
            cx.notify();
        });
    });
    let names = fresh_names(cx, window);
    assert!(
        !names.contains(&"space/band/add".to_string()),
        "precondition: a watching reader has no door into Reply or Ask: {names:?}"
    );

    // **The roster's refresh now fails over that snapshot.** The chips would
    // render from the retained list, so the gate has to keep reading it too.
    cx.update(|cx| {
        participants.update(cx, |p, cx| {
            p.fail_refresh_for_test("s", "network");
            cx.notify();
        });
    });
    let names = fresh_names(cx, window);
    assert!(
        !names.contains(&"space/band/add".to_string()),
        "a roster kept through a failed refresh still proves the reader is not a member: {names:?}"
    );
    assert!(
        !names.contains(&"space/post/0/regenerate".to_string()),
        "and the per-post verbs stay with it: {names:?}"
    );

    // **The same rule on the other cell, in the other direction.** A notebook
    // whose settings refresh fails keeps a prior that says "notebook" — and
    // reading only `Loaded` there would suppress on it, which is wrong in the
    // safe direction rather than the dangerous one, but wrong all the same.
    cx.update(|cx| {
        settings.update(cx, |s, cx| {
            s.seed_for_test(
                "s",
                eidola_app_core::SpaceSettings {
                    notebook_owner_participant_id: Some("agent-a".into()),
                    ..Default::default()
                },
            );
            s.fail_refresh_for_test("s", "network");
            cx.notify();
        });
    });
    let names = fresh_names(cx, window);
    assert!(
        names.contains(&"space/band/add".to_string()),
        "a notebook's retained settings still say notebook: {names:?}"
    );

    // And an ordinary room with a retained roster keeps everything.
    cx.update(|cx| {
        participants.update(cx, |p, cx| {
            let mut with_human = agent_roster.clone();
            with_human.push(eidola_app_core::ParticipantInfo {
                id: eidola_app_core::HUMAN_PARTICIPANT_ID.into(),
                scope: "global".into(),
                source: eidola_app_core::ParticipantSource::Referenced,
                kind: eidola_app_core::ParticipantKind::Human,
                label: "User".into(),
                model_ref: None,
                model_notices: Vec::new(),
                system_prompt: None,
                notify_policy: "explicit".into(),
                role: "owner".into(),
                seed: None,
                reference: None,
                reasoning_effort: None,
            });
            p.seed_for_test("s", with_human);
            p.fail_refresh_for_test("s", "network");
            cx.notify();
        });
    });
    let names = fresh_names(cx, window);
    assert!(
        names.contains(&"space/post/0/regenerate".to_string())
            && names.contains(&"space/band/add".to_string()),
        "a member's verbs survive a failed refresh of the roster that names them: {names:?}"
    );

    probe::set_probes_enabled(false);
}

/// **The label a screen reader hears is the message a sighted reader sees.**
///
/// A conversation's three in-place turn states are readouts, so their accessible
/// name *is* their text — and pinning that in English would have passed against
/// a literal beside the accessor. The assertion is made in a non-English locale
/// for the same reason `an_archived_conversations_refusal_is_localized` is: only
/// there do the two spellings differ. The probe **names** are asserted from the
/// same entries, unchanged by the locale — they are selectors, not prose.
#[gpui::test]
fn a_conversations_turn_states_speak_the_readers_language(cx: &mut TestAppContext) {
    let _guard = probes_on();

    let stores = ready_stores(cx);
    let (window, view) = open_view(cx, |window, cx| {
        cx.new(|cx| SpaceView::new(stores, Some("s".into()), WindowInput::new(cx), window, cx))
    });
    let space = view.read_with(cx, |v, _| v.space().clone());

    let mut answer = probe_post("a1", "Low water at 06:12 and 18:41.");
    answer.action_type = eidola_app_core::ActionType::Inference;
    answer.participant = PostParticipant {
        kind: eidola_app_core::ParticipantKind::Agent,
        label: "Surveyor".into(),
    };
    let mut second = probe_post("a2", "And high water at 12:26.");
    second.action_type = eidola_app_core::ActionType::Inference;
    second.parent_action_id = Some("a1".into());
    second.participant = PostParticipant {
        kind: eidola_app_core::ParticipantKind::Agent,
        label: "Surveyor".into(),
    };
    let mut third = probe_post("a3", "Springs run through to Sunday, and the range");
    third.action_type = eidola_app_core::ActionType::Inference;
    third.parent_action_id = Some("a2".into());
    third.participant = PostParticipant {
        kind: eidola_app_core::ParticipantKind::Agent,
        label: "Surveyor".into(),
    };
    cx.update(|cx| {
        space.update(cx, |s, cx| {
            s.set_post_tree_for_test(vec![answer, second, third], cx)
        });
    });

    // Three states, one on each answer: a live regeneration pending in the
    // first's place, a collision on the second, and a third that stopped at its
    // length allowance. One per post because a pending revision draws over the
    // whole body it replaces, marks included.
    // The collision mark is staged on the view rather than through the
    // entity's gates: a standing collision now withholds the next
    // regeneration, which is the point of that gate and would leave the live
    // revision below unstarted.
    cx.update(|cx| {
        view.update(cx, |v, cx| {
            v.note_truncated_turn_for_test("a3", cx);
            v.note_regeneration_elsewhere_for_test("a2", cx);
        });
        space.update(cx, |s, cx| {
            s.regenerate_post("a1".into(), "kimi-k2".into(), cx);
        });
    });
    let seq = space.read_with(cx, |s, _| s.revising_seq("a1").expect("pending"));

    cx.update(|cx| eidola_gui::i18n::apply("fr", cx));
    let entries = fresh_entries(cx, window);
    assert_probe(
        &entries,
        "space/post/2/cut-off",
        gpui::Role::Label,
        "Cette réponse s’est arrêtée à sa limite de longueur.",
    );
    assert_probe(
        &entries,
        "space/post/1/regenerating-elsewhere",
        gpui::Role::Label,
        "Cette réponse est déjà en cours de régénération.",
    );
    assert_probe(
        &entries,
        &format!("space/streaming/{seq}/regenerating"),
        gpui::Role::Label,
        "Régénération…",
    );
    probe::set_probes_enabled(false);
}

/// REGRESSION: the highlight picker said "A post in another space" for every
/// **incoming** reference it did not hold, so two cross-space referrers were
/// indistinguishable — the one thing a chooser must never be.
///
/// The picker is exactly where a cross-space backlink shows up (a same-space
/// referrer is already on the page with its byline), and it names one the same
/// way the footnote rail names an outgoing quote's author: this window's own
/// gutter byline where it has the post, otherwise the edge's carried identity
/// — `(author_kind, author_label)`, as the *referring* space names them — read
/// through `space::Author::of`. Every arm on one passage:
///
/// 1. a referrer this window holds: its gutter byline plus what it says, which
///    is **not** the edge's raw label (a human labelled `user` reads "You");
/// 2. a referrer from a conversation this window never loaded, by name **and
///    by conversation** — an author does not identify a post, so two rows from
///    one participant (rows 1 and 2 here) are told apart by where they lead,
///    which is the whole job of a chooser (Codex review, PR #327);
/// 3. the same where the label is blank (the schema's "override to empty") —
///    the kind is what is left, and it is enough;
/// 4. "another space" where the conversation was never named;
/// 5. the original sentence, surviving only where nothing names anyone **and**
///    nothing names the place;
/// 6. and, because a title is neither unique nor required, a **collision
///    ordinal** wherever two rows would still read alike — rows 2/7 share a
///    title, rows 8/9 share the absence of one (Codex review, PR #327).
///
/// Rows 10-12 are the round-3 shape: a duplicated title beside a conversation
/// literally named what numbering that duplicate produces. The property
/// assertion below had been passing throughout without covering it, which is
/// the honest lesson — **a property test is only as strong as its inputs**, so
/// the adversarial input is now one of them and `disambiguate`'s own
/// `debug_assert` states the invariant at the site where it is established.
#[gpui::test]
fn space_highlight_picker_names_a_cross_space_referencer(cx: &mut TestAppContext) {
    let _guard = probes_on();

    let stores = ready_stores(cx);
    let (window, view) = open_view(cx, |window, cx| {
        cx.new(|cx| SpaceView::new(stores, Some("s".into()), WindowInput::new(cx), window, cx))
    });
    let space = view.read_with(cx, |v, _| v.space().clone());

    let quoted = probe_post("a1", "the sentence everything else hangs off");
    let mut here = probe_post("a2", "quoted right here");
    here.parent_action_id = Some("a1".into());
    here.relation = Some("reply".into());
    cx.update(|cx| {
        space.update(cx, |s, cx| s.set_post_tree_for_test(vec![quoted, here], cx));
    });

    const LONG_TITLE: &str = "Everything we worked out about spring tides, the moon's declination, and \
         why the harbour empties twice";
    let incoming =
        |action: &str, kind: eidola_app_core::ParticipantKind, label: &str, title: Option<&str>| {
            eidola_app_core::IncomingReference {
                action_id: action.into(),
                item_id: format!("item-of-{}", action),
                space_id: format!("space-of-{action}"),
                ordinal: 1,
                content_block_id: Some("b1".into()),
                range_start: Some(4),
                range_end: Some(15),
                annotation: None,
                created_at: 0,
                author_label: label.into(),
                author_kind: kind,
                space_title: title.map(str::to_string),
            }
        };
    cx.update(|cx| {
        space.update(cx, |s, _| {
            s.seed_incoming_references_for_test(
                "a1",
                vec![
                    incoming(
                        "a2",
                        eidola_app_core::ParticipantKind::Human,
                        "user",
                        Some("Here"),
                    ),
                    incoming(
                        "x1",
                        eidola_app_core::ParticipantKind::Agent,
                        "Sofia",
                        Some("Tides and the moon"),
                    ),
                    // The finding: the **same author**, quoting the same
                    // passage from a second conversation. Named by the author
                    // alone these two rows read alike and open different
                    // windows.
                    incoming(
                        "x2",
                        eidola_app_core::ParticipantKind::Agent,
                        "Sofia",
                        Some("Spring tides"),
                    ),
                    incoming(
                        "x3",
                        eidola_app_core::ParticipantKind::Human,
                        "",
                        Some("A note to myself"),
                    ),
                    incoming("x4", eidola_app_core::ParticipantKind::Human, "", None),
                    incoming(
                        "x5",
                        eidola_app_core::ParticipantKind::Tool,
                        "  ",
                        Some("Harness output"),
                    ),
                    incoming("x6", eidola_app_core::ParticipantKind::Tool, "  ", None),
                    // The discriminator is itself non-unique: a title is
                    // neither required nor unique, so one author can reach
                    // this picker from two conversations that share a name —
                    // and from two that have none.
                    incoming(
                        "x7",
                        eidola_app_core::ParticipantKind::Agent,
                        "Sofia",
                        Some("Spring tides"),
                    ),
                    incoming("x8", eidola_app_core::ParticipantKind::Agent, "Mara", None),
                    incoming("x9", eidola_app_core::ParticipantKind::Agent, "Mara", None),
                    // And the shape that beat the first numbering pass: a
                    // duplicated title beside a conversation *literally
                    // named* what numbering the duplicate would produce.
                    // Numbering the pair alone turns the first of them into
                    // "…, in Ebb (1)" — the third row's own text.
                    incoming(
                        "y1",
                        eidola_app_core::ParticipantKind::Agent,
                        "Iris",
                        Some("Ebb"),
                    ),
                    incoming(
                        "y2",
                        eidola_app_core::ParticipantKind::Agent,
                        "Iris",
                        Some("Ebb"),
                    ),
                    incoming(
                        "y3",
                        eidola_app_core::ParticipantKind::Agent,
                        "Iris",
                        Some("Ebb (1)"),
                    ),
                    // And a collision whose shared prefix is longer than the
                    // row: the number is what tells these apart, and a number
                    // inside the truncating text tells nobody anything.
                    incoming(
                        "z1",
                        eidola_app_core::ParticipantKind::Agent,
                        "Wren",
                        Some(LONG_TITLE),
                    ),
                    incoming(
                        "z2",
                        eidola_app_core::ParticipantKind::Agent,
                        "Wren",
                        Some(LONG_TITLE),
                    ),
                    // And the round-5 shape: two conversations whose names
                    // are *different strings* that part company only past the
                    // row's cutoff. Numbering keyed on the full label finds
                    // nothing to number and paints two identical rows.
                    incoming(
                        "w1",
                        eidola_app_core::ParticipantKind::Agent,
                        "Bede",
                        Some(&format!("{LONG_TITLE}, part one")),
                    ),
                    incoming(
                        "w2",
                        eidola_app_core::ParticipantKind::Agent,
                        "Bede",
                        Some(&format!("{LONG_TITLE}, part two")),
                    ),
                ],
            );
        });
    });
    cx.update_window(window, |_, window, cx| {
        view.update(cx, |v, cx| {
            v.click_highlight_for_test(
                "a1",
                &[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16],
                window,
                cx,
            )
        });
    })
    .unwrap();

    let entries = fresh_entries(cx, window);
    for (index, expected) in [
        (0, "You: quoted right here"),
        (1, "Sofia, in Tides and the moon"),
        // Rows 2 and 7 share a title, and rows 8 and 9 share the absence of
        // one — each collision group is numbered in the index's own order.
        (2, "Sofia, in Spring tides (1)"),
        (3, "You, in A note to myself"),
        (4, "You, in another space"),
        (5, "A post in Harness output"),
        (6, "A post in another space"),
        (7, "Sofia, in Spring tides (2)"),
        (8, "Mara, in another space (1)"),
        (9, "Mara, in another space (2)"),
        // The number is chosen against what the picker will *show*: "(1)" is
        // spoken for by row 12, which keeps its own name because a row that is
        // already unique must not be renamed to tidy its neighbours.
        (10, "Iris, in Ebb (2)"),
        (11, "Iris, in Ebb (3)"),
        (12, "Iris, in Ebb (1)"),
    ] {
        assert_probe(
            &entries,
            &format!("space/highlight/picker/{index}"),
            gpui::Role::Button,
            expected,
        );
    }

    // The property the rows are for, asserted as a property: whatever the
    // fixture happens to contain, no two buttons in this picker read alike.
    let rows = cx
        .update_window(window, |_, window, cx| {
            view.read(cx).highlight_picker_for_test(window, cx)
        })
        .unwrap()
        .expect("the picker is open");
    let labels: Vec<&String> = rows.iter().map(|(_, label, _)| label).collect();
    let unique: std::collections::BTreeSet<&&String> = labels.iter().collect();
    assert_eq!(
        unique.len(),
        labels.len(),
        "a chooser whose rows read alike cannot say which button goes where: {labels:?}"
    );

    // **And the discriminator has to survive the row.** A picker row is 280px
    // and its sentence truncates, so a number living at the end of that
    // sentence is the first thing thrown away — two long rows would ellipsize
    // to the same prefix with only their accessible names differing, which is
    // no help at all to the reader looking at them (Codex review, PR #327).
    // The ordinal is reported separately because it is *painted* separately,
    // outside the truncating text, so this is the property that fixes it.
    // **Distinct strings that paint the same row.** These two conversation
    // names part company only past the cutoff, so the labels differ and the
    // rows do not — numbering keyed on the full string found nothing to number
    // and left the reader two identical buttons (Codex review, PR #327).
    let past_the_cutoff: Vec<&(String, String, Option<i64>)> = rows
        .iter()
        .filter(|(_, label, _)| label.starts_with("Bede, in "))
        .collect();
    assert_eq!(past_the_cutoff.len(), 2, "the pair: {past_the_cutoff:?}");
    assert_ne!(
        past_the_cutoff[0].1, past_the_cutoff[1].1,
        "their full sentences really are different — which is why the full string cannot be \
         what a collision is decided on"
    );
    assert_eq!(
        past_the_cutoff
            .iter()
            .map(|(_, _, n)| *n)
            .collect::<Vec<_>>(),
        vec![Some(1), Some(2)],
        "and they are numbered anyway, because what they *paint* is the same: {past_the_cutoff:?}"
    );

    let long_indices: Vec<(usize, &String)> = rows
        .iter()
        .enumerate()
        .filter(|(_, (_, label, _))| label.starts_with("Wren, in "))
        .map(|(i, (_, label, _))| (i, label))
        .collect();
    let long = rows
        .iter()
        .filter(|(_, label, _)| label.starts_with("Wren, in "))
        .collect::<Vec<_>>();
    assert_eq!(long.len(), 2, "the long-title collision pair: {long:?}");
    assert_eq!(
        long.iter().map(|(_, _, n)| *n).collect::<Vec<_>>(),
        vec![Some(1), Some(2)],
        "each is numbered: {long:?}"
    );
    // And the numbers are *painted* outside it — their own elements, which is
    // what surviving the truncation means. `entries` is the frame that was
    // just drawn, so an entry here is a thing on the screen.
    let ordinals: Vec<&String> = entries
        .iter()
        .map(|(name, _)| name)
        .filter(|name| name.ends_with("/ordinal"))
        .collect();
    assert_eq!(
        ordinals.len(),
        10,
        "one painted ordinal per numbered row — the four collision groups, and \
         notably *not* row 12, whose \"(1)\" is its conversation's real name: {ordinals:?}"
    );
    for (index, _) in &long_indices {
        let name = format!("space/highlight/picker/{index}/ordinal");
        let entry = entries
            .iter()
            .find(|(n, _)| n == &name)
            .unwrap_or_else(|| panic!("the long row's number is painted on its own: {name}"));
        assert!(
            entry.1.bounds.size.width > gpui::px(0.),
            "and it takes real room beside the text that gives way: {entry:?}"
        );
    }

    probe::set_probes_enabled(false);
}

/// **A post being regenerated keeps its node; only its text goes quiet.**
///
/// The keyboard hands focus back to the post when Regenerate takes its own row
/// away (`release_affordance_focus`), and the row keeps `track_focus` for the
/// whole regeneration. gpui builds an AccessKit node only for an element with a
/// role, so dropping the article while still tracking the handle left focus on
/// a handle with no node — AccessKit falls back to the window root and the
/// reader loses their place until the turn commits, which on a reasoning model
/// is minutes.
///
/// The **text** must not stream: a screen reader is told of every change. Name
/// and role do not stream — byline, backend and time all come from the
/// generation being replaced — so they stay.
#[gpui::test]
fn a_post_being_regenerated_keeps_its_node_and_loses_only_its_text(cx: &mut TestAppContext) {
    let _guard = probes_on();

    let stores = ready_stores(cx);
    let (window, view) = open_view(cx, |window, cx| {
        cx.new(|cx| SpaceView::new(stores, Some("s".into()), WindowInput::new(cx), window, cx))
    });
    let space = view.read_with(cx, |v, _| v.space().clone());

    let mut answer = probe_post("a1", "Low water at 06:12 and 18:41.");
    answer.action_type = eidola_app_core::ActionType::Inference;
    answer.participant = PostParticipant {
        kind: eidola_app_core::ParticipantKind::Agent,
        label: "Surveyor".into(),
    };
    cx.update(|cx| {
        space.update(cx, |s, cx| s.set_post_tree_for_test(vec![answer], cx));
    });
    draw(cx, window);

    // Settled: role, name, and the text beneath them.
    let entries = fresh_entries(cx, window);
    let settled_label = entries
        .iter()
        .find(|(n, _)| n == "space/post/0")
        .map(|(_, e)| e.label.to_string())
        .expect("the settled post is an article");
    let text = "Low water at 06:12 and 18:41.";
    let tree = a11y::tree(cx, window);
    let article = tree.probed("space/post/0");
    assert!(
        article
            .walk()
            .iter()
            .any(|node| node.value.as_deref() == Some(text))
    );

    // Enter the post, then activate Regenerate the way a keyboard user does.
    press_key(cx, window, "down");
    press_key(cx, window, "enter");
    press_enter(cx, window);

    space.read_with(cx, |s, _| {
        assert!(
            s.revising_seq("a1").is_some(),
            "the press was accepted — this is the frame the value goes quiet in"
        );
    });

    let entries = fresh_entries(cx, window);
    // The node is still there, under the same name…
    assert_probe(
        &entries,
        "space/post/0",
        gpui::Role::Article,
        &settled_label,
    );
    // …and it is the *text* that is withheld, not the node.
    let tree = a11y::tree(cx, window);
    let article = tree.probed("space/post/0");
    assert_eq!(article.value, None);
    assert!(
        !article
            .walk()
            .iter()
            .any(|node| node.is(gpui::Role::Document)),
        "a streaming revision must not be described:\n{tree}"
    );
}

/// The find bar's accessible surface: its field is the labelled editor (the
/// two-regime rule — the `Input` owns the focus handle, so the *widget* is the
/// node and the wrapper is bounds-only), its verbs say what their click does,
/// and the index readout is a `Label` whose **label and value are the same
/// short sentence** — found by review, and spoken when it changes.
#[gpui::test]
fn space_find_bar_probes_its_field_verbs_and_readout(cx: &mut TestAppContext) {
    let _guard = probes_on();

    let stores = ready_stores(cx);
    let (window, view) = open_view(cx, |window, cx| {
        cx.new(|cx| {
            SpaceView::new(
                stores,
                Some("demo".into()),
                WindowInput::new(cx),
                window,
                cx,
            )
        })
    });
    let space = view.read_with(cx, |v, _| v.space().clone());
    let mut a2 = probe_post("a2", "another kestrel, and a kestrel again");
    a2.parent_action_id = Some("a1".into());
    cx.update(|cx| {
        space.update(cx, |s, cx| {
            s.set_post_tree_for_test(vec![probe_post("a1", "a kestrel hovers"), a2], cx)
        });
    });
    draw(cx, window);

    // Open the bar and type — the production path, and the only one that emits
    // the `InputEvent::Change` the search is driven by.
    let focus = view.read_with(cx, |v, _| v.focus_handle());
    cx.update_window(window, |_, window, cx| {
        focus.dispatch_action(&eidola_gui::actions::FindInSpace, window, cx);
    })
    .unwrap();
    cx.run_until_parked();
    cx.update_window(window, |_, window, cx| {
        for key in ["k", "e", "s", "t", "r", "e", "l"] {
            window.dispatch_keystroke(gpui::Keystroke::parse(key).unwrap(), cx);
        }
    })
    .unwrap();
    cx.run_until_parked();
    draw(cx, window);

    let entries = fresh_entries(cx, window);
    assert_probe(
        &entries,
        "space/find/close",
        gpui::Role::Button,
        "Close find",
    );
    assert_probe(
        &entries,
        "space/find/previous",
        gpui::Role::Button,
        "Previous match",
    );
    assert_probe(
        &entries,
        "space/find/next",
        gpui::Role::Button,
        "Next match",
    );
    // The field's probe is registry-only (no AccessKit attributes) — the
    // labelled `Input` inside it is the node.
    assert_probe(&entries, "space/find/field", gpui::Role::TextInput, "Find");
    assert_probe_value(
        &entries,
        "space/find/count",
        gpui::Role::Label,
        "1 of 3",
        "1 of 3",
    );
    // The cross-branch total, beside the index. One node, one sentence, label
    // and value alike — the readout's own shape. Here the whole space *is* the
    // visible branch, so it agrees with the index's denominator; what it says
    // is that it was counted, not that it is the same question.
    assert_probe_value(
        &entries,
        "space/find/total",
        gpui::Role::Label,
        "3 total",
        "3 total",
    );
    // Its disclosure is a real control now, because it opens the Find-all
    // overlay — the role tracks whether a handler attaches, and its name says
    // what the click does rather than naming the chevron.
    assert_probe(
        &entries,
        "space/find/total/disclosure",
        gpui::Role::Button,
        "Show every result",
    );

    probe::set_probes_enabled(false);
}

/// The Find-all overlay's accessible surface: a named landmark, a `Group` of
/// map nodes whose role tracks whether pressing one does anything, and the
/// results as **one** list with its rows as managed descendants.
#[gpui::test]
fn the_find_overlay_probes_its_map_and_its_results(cx: &mut TestAppContext) {
    let _guard = probes_on();

    let stores = ready_stores(cx);
    let (window, view) = open_view(cx, |window, cx| {
        cx.new(|cx| SpaceView::new(stores, Some("s".into()), WindowInput::new(cx), window, cx))
    });
    let space = view.read_with(cx, |v, _| v.space().clone());
    // Two posts, one of which holds nothing — so the map has a node of each
    // kind and the role difference is a fact about this fixture rather than a
    // fact about an empty one.
    let mut a2 = probe_post("a2", "nothing to see in this one");
    a2.parent_action_id = Some("a1".into());
    cx.update(|cx| {
        space.update(cx, |s, cx| {
            s.set_post_tree_for_test(vec![probe_post("a1", "a kestrel hovers"), a2], cx)
        });
    });
    draw(cx, window);

    let focus = view.read_with(cx, |v, _| v.focus_handle());
    cx.update_window(window, |_, window, cx| {
        focus.dispatch_action(&eidola_gui::actions::FindInSpace, window, cx);
    })
    .unwrap();
    cx.run_until_parked();
    cx.update_window(window, |_, window, cx| {
        for key in ["k", "e", "s", "t", "r", "e", "l"] {
            window.dispatch_keystroke(gpui::Keystroke::parse(key).unwrap(), cx);
        }
    })
    .unwrap();
    cx.run_until_parked();
    draw(cx, window);

    // Open it through the disclosure the reader would press.
    cx.update_window(window, |_, window, cx| {
        view.update(cx, |v, cx| v.toggle_find_overlay(window, cx));
    })
    .unwrap();
    cx.run_until_parked();
    draw(cx, window);

    let entries = fresh_entries(cx, window);
    assert_probe(
        &entries,
        "space/find/overlay",
        gpui::Role::Region,
        "Every result",
    );
    assert_probe(
        &entries,
        "space/find/map",
        gpui::Role::Group,
        "Conversation map",
    );
    assert_probe(&entries, "space/find/results", gpui::Role::List, "Results");
    // The map's first node holds the match and is pressable; the second holds
    // nothing, so it is a `Label` — the role tracks whether a handler
    // attaches, exactly as the bar's step arrows do.
    assert_probe(
        &entries,
        "space/find/map/0",
        gpui::Role::Button,
        "You — has matches",
    );
    assert_probe(&entries, "space/find/map/1", gpui::Role::Label, "You");
    // **The circle is the mark; the cell is the control.** The handler used to
    // ride the 9px visual, which is the whole pointer target for the surface's
    // only navigation verb — hard with a mouse, harder with an unsteady hand.
    // The interactive element is sized to the room the map's own strides leave,
    // with the circle drawn inside it, so what a reader aims at is bigger than
    // what they see without the dot moving a pixel.
    let dot = entries
        .iter()
        .find(|(name, _)| name == "space/find/map/0")
        .map(|(_, e)| e.bounds)
        .expect("the map's first dot painted");
    assert!(
        dot.size.height.as_f32() > 9.0 && dot.size.width.as_f32() > 9.0,
        "the hit cell is larger than the circle it holds: {:?}",
        dot.size
    );
    // One result, and it is a managed descendant of the list rather than a tab
    // stop of its own — a card per stop would describe an order that does not
    // contain the results nobody scrolled to. **Its name carries the
    // attribution**, because the group header above it is a sibling `Label`: a
    // reader meeting the card as the list's active descendant would otherwise
    // hear the snippet with nobody's name on it, and could not tell two
    // similar results by two participants apart.
    assert_probe(
        &entries,
        "space/find/result/0",
        gpui::Role::ListItem,
        "You: a kestrel hovers",
    );

    // **And the join between the two is the translation's to choose.** Its
    // parts are data, but the punctuation and the order are not — the Chinese
    // locales set a full-width colon — so a hard-coded `": "` is the
    // concatenation the localization doctrine bans however few English words it
    // contains, and it is invisible in English, which is why this is pinned in
    // a locale where the two spellings differ.
    cx.update(|cx| eidola_gui::i18n::apply("zh-Hans", cx));
    let entries = fresh_entries(cx, window);
    assert_probe(
        &entries,
        "space/find/result/0",
        gpui::Role::ListItem,
        "你：a kestrel hovers",
    );
    cx.update(|cx| eidola_gui::i18n::apply("en", cx));

    // **And the list is a real tab stop.** `Role::List` is deliberately not in
    // the focusable set the probe derives, so the element carrying it takes
    // focus only because the handle says so: without that the list could be
    // focused once — opening the overlay does exactly that — and never again,
    // so a reader who tabbed onto a map node had no way back to the results
    // cursor but to close the surface and reopen it.
    let list = view
        .read_with(cx, |v, _| v.find_results_focus_for_test())
        .expect("the overlay is open");
    let wanted = format!("{list:?}");
    let mut reached = false;
    let mut prev = cx
        .update_window(window, |_, window, cx| {
            window.focused(cx).map(|h| format!("{h:?}"))
        })
        .unwrap();
    let mut seen: Vec<String> = Vec::new();
    for _ in 0..200 {
        cx.update_window(window, |_, window, cx| window.focus_next(cx))
            .unwrap();
        let id = cx
            .update_window(window, |_, window, cx| {
                window.focused(cx).map(|h| format!("{h:?}"))
            })
            .unwrap();
        if id == prev {
            break;
        }
        let Some(id) = id else { break };
        if seen.contains(&id) {
            break;
        }
        reached |= id == wanted;
        seen.push(id.clone());
        prev = Some(id);
    }
    assert!(
        reached,
        "Tab reaches the results list ({wanted}); the cycle held {seen:?}"
    );

    probe::set_probes_enabled(false);
}

/// The bar's controls stop where the map begins. The minimap is painted after
/// the find bar, so anything under it is covered — and the bar opens exactly
/// when the new total readout appears, which is when a flat right inset would
/// have put that readout behind the strip.
#[gpui::test]
fn the_find_bars_controls_stand_clear_of_the_map(cx: &mut TestAppContext) {
    let _guard = probes_on();

    let stores = ready_stores(cx);
    let (window, view) = open_view(cx, |window, cx| {
        cx.new(|cx| SpaceView::new(stores, Some("s".into()), WindowInput::new(cx), window, cx))
    });
    let space = view.read_with(cx, |v, _| v.space().clone());
    cx.update(|cx| {
        space.update(cx, |s, cx| {
            s.set_post_tree_for_test(vec![probe_post("a1", "a kestrel hovers")], cx)
        });
    });
    draw(cx, window);

    let focus = view.read_with(cx, |v, _| v.focus_handle());
    cx.update_window(window, |_, window, cx| {
        focus.dispatch_action(&eidola_gui::actions::FindInSpace, window, cx);
    })
    .unwrap();
    cx.run_until_parked();
    cx.update_window(window, |_, window, cx| {
        for key in ["k", "e", "s", "t", "r", "e", "l"] {
            window.dispatch_keystroke(gpui::Keystroke::parse(key).unwrap(), cx);
        }
    })
    .unwrap();
    cx.run_until_parked();

    let entries = fresh_entries(cx, window);
    let map = entries
        .iter()
        .find(|(n, _)| n == "space/minimap")
        .map(|(_, e)| e.bounds)
        .expect("the map paints beside the conversation");
    let total = entries
        .iter()
        .find(|(n, _)| n == "space/find/total")
        .map(|(_, e)| e.bounds)
        .expect("the cross-branch total paints");

    assert!(
        total.right() <= map.origin.x,
        "the readout the map would cover stands clear of it: total {total:?}, map {map:?}"
    );
    // …and the strip is the resting one, measured from what actually painted.
    // This space has no branches, so there is no sibling column for the bar to
    // make room for: opening it changes no pixels at all.
    let strip_w = map.right() - map.origin.x;
    assert_eq!(
        strip_w.as_f32(),
        36.0,
        "an unthreaded map keeps the resting width with the bar open"
    );

    probe::set_probes_enabled(false);
}

/// **An empty branch beside a space that is not empty says which it means.**
/// "No results" standing next to "1 total" is a contradiction on its face, and
/// the two are separate `Label` nodes, so a screen reader meets them one after
/// the other with nothing placing them in one breath.
#[gpui::test]
fn the_find_bar_qualifies_an_empty_branch_when_the_space_is_not(cx: &mut TestAppContext) {
    let _guard = probes_on();

    let stores = ready_stores(cx);
    let (window, view) = open_view(cx, |window, cx| {
        cx.new(|cx| SpaceView::new(stores, Some("s".into()), WindowInput::new(cx), window, cx))
    });
    let space = view.read_with(cx, |v, _| v.space().clone());
    // The selected branch (a1 → a2, the first child) holds nothing; the fork
    // beside it does.
    let mut a2 = probe_post("a2", "still nothing to see on this fork");
    a2.parent_action_id = Some("a1".into());
    let mut a3 = probe_post("a3", "a kestrel over on the other fork");
    a3.parent_action_id = Some("a1".into());
    cx.update(|cx| {
        space.update(cx, |s, cx| {
            s.set_post_tree_for_test(vec![probe_post("a1", "the opening question"), a2, a3], cx)
        });
    });
    draw(cx, window);

    let focus = view.read_with(cx, |v, _| v.focus_handle());
    cx.update_window(window, |_, window, cx| {
        focus.dispatch_action(&eidola_gui::actions::FindInSpace, window, cx);
    })
    .unwrap();
    cx.run_until_parked();
    let type_query = |cx: &mut TestAppContext, keys: &[&'static str]| {
        cx.update_window(window, |_, window, cx| {
            for key in keys {
                window.dispatch_keystroke(gpui::Keystroke::parse(key).unwrap(), cx);
            }
        })
        .unwrap();
        cx.run_until_parked();
    };
    type_query(cx, &["k", "e", "s", "t", "r", "e", "l"]);

    let entries = fresh_entries(cx, window);
    assert_probe_value(
        &entries,
        "space/find/count",
        gpui::Role::Label,
        "None on this branch",
        "None on this branch",
    );
    assert_probe_value(
        &entries,
        "space/find/total",
        gpui::Role::Label,
        "1 total",
        "1 total",
    );

    // …and the unqualified sentence stays for what it is true of: a query
    // nothing anywhere matches, which shows no total beside it either.
    type_query(cx, &["backspace"; 7]);
    type_query(cx, &["w", "r", "e", "n"]);
    let entries = fresh_entries(cx, window);
    assert_probe_value(
        &entries,
        "space/find/count",
        gpui::Role::Label,
        "No results",
        "No results",
    );
    assert!(
        !entries.iter().any(|(n, _)| n == "space/find/total"),
        "a settled zero shows no total at all"
    );

    probe::set_probes_enabled(false);
}

/// **The cross-branch counts, where a reader meets them.** A sibling column of
/// the map carries the matches reachable only by taking that branch — its own
/// and its whole subtree's — and carries the *exact* number in its accessible
/// name whether or not the numeral fits in the cell.
#[gpui::test]
fn a_find_sibling_column_says_how_many_matches_that_branch_holds(cx: &mut TestAppContext) {
    let _guard = probes_on();

    let stores = ready_stores(cx);
    let (window, view) = open_view(cx, |window, cx| {
        cx.new(|cx| {
            SpaceView::new(
                stores,
                Some("demo".into()),
                WindowInput::new(cx),
                window,
                cx,
            )
        })
    });
    let space = view.read_with(cx, |v, _| v.space().clone());
    // a1 forks into a2 (nothing) and a3 (one), with a4 under a3 (two more).
    let mut a2 = probe_post("a2", "nothing to see on this fork");
    a2.parent_action_id = Some("a1".into());
    let mut a3 = probe_post("a3", "a kestrel on the far fork");
    a3.parent_action_id = Some("a1".into());
    let mut a4 = probe_post("a4", "a kestrel, and one more kestrel");
    a4.parent_action_id = Some("a3".into());
    cx.update(|cx| {
        space.update(cx, |s, cx| {
            s.set_post_tree_for_test(
                vec![probe_post("a1", "a kestrel at the root"), a2, a3, a4],
                cx,
            )
        });
    });
    draw(cx, window);

    let focus = view.read_with(cx, |v, _| v.focus_handle());
    cx.update_window(window, |_, window, cx| {
        focus.dispatch_action(&eidola_gui::actions::FindInSpace, window, cx);
    })
    .unwrap();
    cx.run_until_parked();
    cx.update_window(window, |_, window, cx| {
        for key in ["k", "e", "s", "t", "r", "e", "l"] {
            window.dispatch_keystroke(gpui::Keystroke::parse(key).unwrap(), cx);
        }
    })
    .unwrap();
    cx.run_until_parked();
    draw(cx, window);

    let entries = fresh_entries(cx, window);
    let label = |name: &str| {
        entries
            .iter()
            .find(|(n, _)| n == name)
            .map(|(_, e)| e.label.to_string())
            .unwrap_or_else(|| {
                let names: Vec<&String> = entries.iter().map(|(n, _)| n).collect();
                panic!("probe {name:?} missing; recorded: {names:?}")
            })
    };
    // Level 1 is a1's children: [a2, a3], the first selected. The far fork's
    // cell speaks its whole subtree — one on a3 plus two on a4.
    let far = label("space/minimap/cell/1/1");
    assert!(
        far.ends_with("3 more in this branch"),
        "the inactive sibling names the matches only it can reach: {far:?}"
    );
    // A branch with nothing in it says nothing rather than "0 more".
    let near = label("space/minimap/cell/1/0");
    assert!(
        !near.contains("more in this branch"),
        "the branch the reader is on is not a place to go: {near:?}"
    );
    // …and neither does one whose subtree the query never reached, which is
    // what makes the clause a fact rather than decoration.
    let root = label("space/minimap/cell/0/0");
    assert!(
        !root.contains("more in this branch"),
        "the selected column carries ticks, not a count: {root:?}"
    );

    probe::set_probes_enabled(false);
}

/// A query that matches nothing says so, rather than reading "0 of 0" — a
/// position that does not exist — and withholds the step arrows, which is one
/// predicate deciding both their tab-stopness and their activation.
#[gpui::test]
fn space_find_with_no_results_says_so_and_offers_no_steps(cx: &mut TestAppContext) {
    let _guard = probes_on();

    let stores = ready_stores(cx);
    let (window, view) = open_view(cx, |window, cx| {
        cx.new(|cx| {
            SpaceView::new(
                stores,
                Some("demo".into()),
                WindowInput::new(cx),
                window,
                cx,
            )
        })
    });
    let space = view.read_with(cx, |v, _| v.space().clone());
    cx.update(|cx| {
        space.update(cx, |s, cx| {
            s.set_post_tree_for_test(vec![probe_post("a1", "a kestrel hovers")], cx)
        });
    });
    draw(cx, window);

    let focus = view.read_with(cx, |v, _| v.focus_handle());
    cx.update_window(window, |_, window, cx| {
        focus.dispatch_action(&eidola_gui::actions::FindInSpace, window, cx);
    })
    .unwrap();
    cx.run_until_parked();
    cx.update_window(window, |_, window, cx| {
        for key in ["o", "s", "p", "r", "e", "y"] {
            window.dispatch_keystroke(gpui::Keystroke::parse(key).unwrap(), cx);
        }
    })
    .unwrap();
    cx.run_until_parked();
    draw(cx, window);

    let entries = fresh_entries(cx, window);
    assert_probe_value(
        &entries,
        "space/find/count",
        gpui::Role::Label,
        "No results",
        "No results",
    );
    // The arrows still paint (a bar losing controls under the reader's hand is
    // worse than inert ones), and say that they are disabled.
    let steps = |cx: &mut TestAppContext, disabled| {
        let tree = a11y::tree(cx, window);
        for (name, label) in [
            ("space/find/previous", "Previous match"),
            ("space/find/next", "Next match"),
        ] {
            let step = tree.probed(name);
            assert!(step.is(gpui::Role::Button), "{name}");
            assert_eq!(step.label.as_deref(), Some(label));
            assert_eq!(step.disabled, disabled, "{name}");
        }
    };
    steps(cx, true);

    // And a query that matches gives the buttons back.
    cx.update_window(window, |_, window, cx| {
        for _ in 0..6 {
            window.dispatch_keystroke(gpui::Keystroke::parse("backspace").unwrap(), cx);
        }
        for key in ["k", "e", "s", "t", "r", "e", "l"] {
            window.dispatch_keystroke(gpui::Keystroke::parse(key).unwrap(), cx);
        }
    })
    .unwrap();
    cx.run_until_parked();
    steps(cx, false);

    probe::set_probes_enabled(false);
}

/// The find bar's own strings are its accessible names, so they are pinned in a
/// **non-English** locale: an English literal beside the accessor is invisible
/// in the source language and would leave a screen-reader reader hearing it in
/// every other one.
#[gpui::test]
fn the_find_bars_readout_and_verbs_speak_the_readers_language(cx: &mut TestAppContext) {
    let _guard = probes_on();

    let stores = ready_stores(cx);
    let (window, view) = open_view(cx, |window, cx| {
        cx.new(|cx| SpaceView::new(stores, Some("s".into()), WindowInput::new(cx), window, cx))
    });
    let space = view.read_with(cx, |v, _| v.space().clone());
    cx.update(|cx| {
        space.update(cx, |s, cx| {
            s.set_post_tree_for_test(vec![probe_post("a1", "un faucon crécerelle")], cx)
        });
    });
    draw(cx, window);

    let focus = view.read_with(cx, |v, _| v.focus_handle());
    cx.update_window(window, |_, window, cx| {
        focus.dispatch_action(&eidola_gui::actions::FindInSpace, window, cx);
    })
    .unwrap();
    cx.run_until_parked();
    cx.update_window(window, |_, window, cx| {
        for key in ["f", "a", "u", "c", "o", "n"] {
            window.dispatch_keystroke(gpui::Keystroke::parse(key).unwrap(), cx);
        }
    })
    .unwrap();
    cx.run_until_parked();

    cx.update(|cx| eidola_gui::i18n::apply("fr", cx));
    let entries = fresh_entries(cx, window);
    assert_probe(
        &entries,
        "space/find/next",
        gpui::Role::Button,
        "Occurrence suivante",
    );
    assert_probe_value(
        &entries,
        "space/find/count",
        gpui::Role::Label,
        "1 sur 1",
        "1 sur 1",
    );
    // The cross-branch total speaks it too — a readout whose label is its own
    // text is exactly where an English literal beside the accessor hides, and
    // it hides in English.
    assert_probe_value(
        &entries,
        "space/find/total",
        gpui::Role::Label,
        "1 au total",
        "1 au total",
    );
    cx.update(|cx| eidola_gui::i18n::apply("en", cx));
    probe::set_probes_enabled(false);
}
/// **A surface that covers the window takes the tab order with it.** gpui
/// builds the frame's tab map from what painted, and painting on top removes
/// nothing — so with the Find-all overlay expanded, Tab walked out of it into
/// the conversation underneath: a band's `+`, a docked draft's row, the
/// composer's own verbs, each reachable and activatable while the reader could
/// not see any of them. `crate::focus::Covered` is the cure, applied where a
/// role becomes a stop.
#[gpui::test]
fn the_find_overlay_keeps_the_tab_order_to_itself(cx: &mut TestAppContext) {
    let _guard = probes_on();

    let stores = ready_stores(cx);
    let (window, view) = open_view(cx, |window, cx| {
        cx.new(|cx| SpaceView::new(stores, Some("s".into()), WindowInput::new(cx), window, cx))
    });
    let space = view.read_with(cx, |v, _| v.space().clone());
    let mut a2 = probe_post("a2", "another kestrel here");
    a2.parent_action_id = Some("a1".into());
    cx.update(|cx| {
        space.update(cx, |s, cx| {
            s.set_post_tree_for_test(vec![probe_post("a1", "a kestrel hovers"), a2], cx)
        });
    });
    draw(cx, window);

    let focus = view.read_with(cx, |v, _| v.focus_handle());
    cx.update_window(window, |_, window, cx| {
        focus.dispatch_action(&eidola_gui::actions::FindInSpace, window, cx);
    })
    .unwrap();
    cx.run_until_parked();
    cx.update_window(window, |_, window, cx| {
        for key in ["k", "e", "s", "t", "r", "e", "l"] {
            window.dispatch_keystroke(gpui::Keystroke::parse(key).unwrap(), cx);
        }
    })
    .unwrap();
    cx.run_until_parked();
    draw(cx, window);

    // The find surface's own stops, counted from what actually painted rather
    // than written down: every probed control in it whose role derives a stop,
    // plus the two that are stops without being probed controls — the query
    // `Input`, which owns its own focus handle (the two-regime rule), and the
    // results list, whose handle carries the stop because `Role::List` does
    // not.
    let find_probe_stops = |cx: &mut TestAppContext| {
        fresh_entries(cx, window)
            .iter()
            .filter(|(name, e)| {
                name.starts_with("space/find/") && eidola_gui::focus::is_tab_stop(e.role)
            })
            .count()
    };

    // With the overlay closed the conversation contributes stops of its own —
    // which is what makes the assertion below a claim about suppression rather
    // than about an empty page.
    let closed = tab_stop_count(cx, window);
    let bar_only = find_probe_stops(cx) + 2;
    assert!(
        closed > bar_only,
        "precondition: the covered conversation really does hold tab stops \
         ({closed} reachable, {bar_only} of them the bar's own)"
    );

    // Put the reader on a post's action gutter — *after* the count above, whose
    // traversal would move focus straight off it. That verb is the one tab stop
    // under the overlay riding a **tracked** handle rather than a probe-derived
    // one, and gpui reads a tracked handle's own `tab_stop`, so the guard —
    // which acts where a *role* becomes a stop — cannot reach it: the verb
    // stayed reachable behind the surface covering it. The level survives the
    // open because `sync_tree_focus` parks its observation while a transient
    // overlay stands.
    cx.update_window(window, |_, window, cx| {
        view.update(cx, |v, cx| v.focus_affordance_for_test("a1", 0, window, cx));
    })
    .unwrap();
    cx.run_until_parked();
    draw(cx, window);

    cx.update_window(window, |_, window, cx| {
        view.update(cx, |v, cx| v.toggle_find_overlay(window, cx));
    })
    .unwrap();
    cx.run_until_parked();
    draw(cx, window);
    assert!(
        fresh_entries(cx, window)
            .iter()
            .any(|(name, _)| name == "space/post/0/edit"),
        "precondition: the covered post's verb really is still painted"
    );

    let expected = find_probe_stops(cx) + 2;
    let reachable = tab_stop_count(cx, window);
    assert_eq!(
        reachable, expected,
        "every reachable stop belongs to the find surface — nothing under the \
         overlay is in the tab order"
    );

    probe::set_probes_enabled(false);
}

/// REGRESSION: **a registry that has not answered is not "no backends".**
///
/// `BackendsStore::list` answers `&[]` for a read in flight and for a failed
/// one exactly as it does for a registry that is really empty, so the pane said
/// "No backends are configured yet" over a proxy whose own settings may name
/// several exposed ones it is serving this minute — hiding what is reachable
/// and offering nothing that could cause a second read. The registry's read is
/// independent of the proxy's, so it fails independently too.
#[gpui::test]
fn the_proxy_panes_backend_cell_reads_its_states_apart(cx: &mut TestAppContext) {
    use eidola_gui::loadable::Loadable;
    use eidola_gui::proxy_settings::ProxySettingsView;

    let _guard = probes_on();
    let stores = stub_stores(cx, |s| {
        s.config_state = Some(probe_config_state());
        s.proxy_settings = Some(proxy_settings_fixture(true, "127.0.0.1"));
        s.backends = backends_fixture();
    });
    let (window, _view) = open_view(cx, |window, cx| {
        cx.new(|cx| ProxySettingsView::new(stores.clone(), window, cx))
    });

    // A read in flight.
    stores.backends.update(cx, |s, _| {
        s.set_state_for_test(Loadable::Loading);
    });
    let names = fresh_names(cx, window);
    assert!(
        names.contains(&"settings/proxy/backends/loading".to_string()),
        "a read in flight says so: {names:?}"
    );
    assert!(
        !names.contains(&"settings/proxy/backends/empty".to_string()),
        "and does not describe the reader's registry: {names:?}"
    );

    // A failed initial read: the way back is a retry, not a sentence about
    // backends nobody has read.
    stores.backends.update(cx, |s, _| {
        s.set_state_for_test(Loadable::Failed {
            error: eidola_app_core::error::AppError::Config {
                message: "the database went away".into(),
            },
            prior: None,
        });
    });
    let names = fresh_names(cx, window);
    assert!(
        names.contains(&"settings/proxy/backends/retry".to_string()),
        "a failed read offers the only thing that can cause another: {names:?}"
    );
    assert!(
        !names.contains(&"settings/proxy/backends/empty".to_string()),
        "'Failed is not empty': {names:?}"
    );

    // A failed refresh over rows we hold: the checkboxes stay, and the line
    // says they are as of the last successful read.
    stores.backends.update(cx, |s, _| {
        s.set_state_for_test(Loadable::Failed {
            error: eidola_app_core::error::AppError::Config {
                message: "the database went away".into(),
            },
            prior: Some(backends_fixture()),
        });
    });
    let names = fresh_names(cx, window);
    assert!(
        names.contains(&"settings/proxy/backends/eidola".to_string()),
        "a re-fetch never blanks a page: {names:?}"
    );
    assert!(
        names.contains(&"settings/proxy/backends/stale".to_string()),
        "and says what it is showing: {names:?}"
    );

    // Only an answered, empty registry is the sentence.
    stores.backends.update(cx, |s, _| {
        s.set_state_for_test(Loadable::loaded(Vec::new()));
    });
    let names = fresh_names(cx, window);
    assert!(
        names.contains(&"settings/proxy/backends/empty".to_string()),
        "an answered empty registry is the one state that says there are none: {names:?}"
    );
    assert!(
        !names.contains(&"settings/proxy/backends/loading".to_string()),
        "and it is not still loading: {names:?}"
    );

    probe::set_probes_enabled(false);
}

/// A proxy configured the way a reader who has just set it up would have it:
/// on, loopback, one backend ticked, one key live and one revoked.
fn proxy_settings_fixture(enabled: bool, address: &str) -> eidola_app_core::proxy::ProxySettings {
    eidola_app_core::proxy::ProxySettings {
        enabled,
        bind_address: address.into(),
        bind_port: 11437,
        local_exposure: eidola_app_core::proxy::LocalExposure::Loaded,
        backends: vec!["eidola".into()],
        exposed_ids: vec!["eidola".into()],
        live_key_count: 1,
    }
}

fn proxy_keys_fixture() -> Vec<eidola_app_core::proxy::ProxyKeyInfo> {
    vec![
        eidola_app_core::proxy::ProxyKeyInfo {
            id: "k-live".into(),
            label: "My editor".into(),
            prefix: "eid-Ab3xQ9".into(),
            created_at: 0,
            last_used_at: None,
            revoked_at: None,
            auto_prompt_cache: false,
            strict_fields: false,
        },
        eidola_app_core::proxy::ProxyKeyInfo {
            id: "k-dead".into(),
            label: "An old script".into(),
            prefix: "eid-Zz00Kk".into(),
            created_at: 0,
            last_used_at: Some(1),
            revoked_at: Some(2),
            auto_prompt_cache: false,
            strict_fields: false,
        },
    ]
}

/// REGRESSION: **a proxy refusal speaks the reader's language, and keeps
/// speaking it through a locale change.**
///
/// The store cached `AppError`'s English `Display`, so a reader in any other
/// locale met this crate's English in the middle of a localized pane — and a
/// cached sentence cannot follow a locale change. The store now holds the typed
/// error and the pane chooses the words at render; switching locale **without
/// re-emitting the failure** is what tells the two apart (a test that re-failed
/// after each switch would pass against a cache).
#[gpui::test]
fn a_proxy_refusal_is_localized_and_follows_the_locale(cx: &mut TestAppContext) {
    use eidola_app_core::error::AppError;
    use eidola_app_core::proxy::ProxyRefusal;
    use eidola_gui::proxy_settings::ProxySettingsView;

    let _guard = probes_on();
    let stores = stub_stores(cx, |s| {
        s.config_state = Some(probe_config_state());
        s.backends = backends_fixture();
        s.proxy_settings = Some(proxy_settings_fixture(true, "127.0.0.1"));
        s.proxy_keys = proxy_keys_fixture();
    });
    let (window, _view) = open_view(cx, |window, cx| {
        cx.new(|cx| ProxySettingsView::new(stores.clone(), window, cx))
    });
    cx.update(|cx| {
        stores.proxy.update(cx, |s, cx| {
            s.set_op_error_for_test(
                eidola_gui::stores::proxy::ProxyOp::Binding,
                AppError::ProxyRefused {
                    refusal: ProxyRefusal::NoPort,
                },
                cx,
            );
            s.set_listen_error_for_test(
                AppError::ProxyRefused {
                    refusal: ProxyRefusal::CannotListen {
                        address: "127.0.0.1:11437".into(),
                        reason: "Address already in use".into(),
                    },
                },
                cx,
            );
        })
    });

    let labels = |cx: &mut TestAppContext| {
        let entries = fresh_entries(cx, window);
        let label = |name: &str| {
            entries
                .iter()
                .find(|(n, _)| n == name)
                .unwrap_or_else(|| panic!("{name} painted"))
                .1
                .label
                .to_string()
        };
        (
            label("settings/proxy/binding/error"),
            label("settings/proxy/listen-error"),
        )
    };

    let (refusal, listen) = labels(cx);
    assert!(
        refusal.starts_with("Address: The proxy needs a port."),
        "the pane's own words, not the error's Display: {refusal}"
    );
    assert!(!refusal.contains("config error"), "{refusal}");
    assert_eq!(
        listen,
        "Couldn't listen on 127.0.0.1:11437 — “Address already in use”"
    );

    // Nothing is re-emitted between these — only the locale changes.
    for (tag, refusal_starts, listen_expected) in [
        (
            "fr",
            "Adresse\u{a0}: Le proxy a besoin d’un port.",
            "Impossible d’écouter sur 127.0.0.1:11437 — «\u{a0}Address already in use\u{a0}»",
        ),
        (
            "zh-Hans",
            "地址：代理需要一个端口。",
            "无法在 127.0.0.1:11437 上监听——“Address already in use”",
        ),
        (
            "en",
            "Address: The proxy needs a port.",
            "Couldn't listen on 127.0.0.1:11437 — “Address already in use”",
        ),
    ] {
        cx.update(|cx| eidola_gui::i18n::apply(tag, cx));
        cx.run_until_parked();
        let (refusal, listen) = labels(cx);
        assert!(
            refusal.starts_with(refusal_starts),
            "{tag} repaints the refusal already on screen: {refusal}"
        );
        assert_eq!(listen, listen_expected, "{tag}");
    }
}

/// REGRESSION: **each refused control's report stands under that control,
/// and goes when that one is dismissed.**
///
/// The store kept one refusal slot for the whole pane, so a refused exposure
/// checkbox and a refused switch could not both be on screen — the later one
/// erased the earlier — and the single band at the foot of the pane said
/// nothing about which control it was about. Keyed by control, each refusal is
/// drawn beneath its own control, its accessible name says which, and its
/// dismiss takes back that one alone.
#[gpui::test]
fn proxy_refusals_stand_under_their_own_controls_and_dismiss_apart(cx: &mut TestAppContext) {
    use eidola_app_core::error::AppError;
    use eidola_app_core::proxy::ProxyRefusal;
    use eidola_gui::proxy_settings::ProxySettingsView;
    use eidola_gui::stores::proxy::ProxyOp;

    let _guard = probes_on();
    let stores = stub_stores(cx, |s| {
        s.config_state = Some(probe_config_state());
        s.backends = backends_fixture();
        s.proxy_settings = Some(proxy_settings_fixture(true, "127.0.0.1"));
        s.proxy_keys = proxy_keys_fixture();
    });
    let (window, view) = open_view(cx, |window, cx| {
        cx.new(|cx| ProxySettingsView::new(stores.clone(), window, cx))
    });
    let refusal = || AppError::ProxyRefused {
        refusal: ProxyRefusal::NoPort,
    };
    cx.update(|cx| {
        stores.proxy.update(cx, |s, cx| {
            s.set_op_error_for_test(ProxyOp::Enabled, refusal(), cx);
            s.set_op_error_for_test(ProxyOp::Backend("my-box".into()), refusal(), cx);
            // A refusal about a backend the registry has answered without is
            // about nothing on this pane, so it is forgotten, not drawn.
            s.set_op_error_for_test(ProxyOp::Backend("removed".into()), refusal(), cx);
        })
    });

    let entries = fresh_entries(cx, window);
    let find = |name: &str| {
        entries
            .iter()
            .find(|(n, _)| n == name)
            .map(|(_, e)| e.clone())
    };
    let serve_band = find("settings/proxy/serve/error").expect("the switch's refusal painted");
    let backend_band =
        find("settings/proxy/backends/my-box/error").expect("the checkbox's refusal painted");
    assert_eq!(serve_band.role, gpui::Role::Alert);
    assert!(
        serve_band
            .label
            .starts_with("Serve requests: The proxy needs a port."),
        "the alert says which control it is about: {}",
        serve_band.label
    );
    assert!(
        backend_band
            .label
            .starts_with("My box: The proxy needs a port."),
        "{}",
        backend_band.label
    );
    assert!(
        find("settings/proxy/error").is_none(),
        "no pane-wide band stands in for the per-control ones"
    );
    assert!(
        cx.update(|cx| {
            stores
                .proxy
                .read(cx)
                .op_error(&ProxyOp::Backend("removed".into()))
                .is_none()
        }),
        "a refusal with no control left to stand under is forgotten"
    );

    // **Where its control is**: each band sits directly below the control it
    // is about and above the row that follows.
    let y = |name: &str| {
        find(name)
            .unwrap_or_else(|| panic!("{name} painted"))
            .bounds
            .origin
            .y
    };
    assert!(y("settings/proxy/serve") < y("settings/proxy/serve/error"));
    assert!(y("settings/proxy/serve/error") < y("settings/proxy/binding/change"));
    assert!(y("settings/proxy/backends/my-box") < y("settings/proxy/backends/my-box/error"));
    assert!(y("settings/proxy/backends/local") < y("settings/proxy/backends/my-box"));
    assert_probe(
        &entries,
        "settings/proxy/serve/error/dismiss",
        gpui::Role::Button,
        "Dismiss the message about Serve requests",
    );

    // Dismissing one leaves the other standing.
    cx.update_window(window, |_, window, cx| {
        view.update(cx, |v, cx| {
            v.dismiss_refusal(ProxyOp::Enabled, "settings/proxy/serve/error", window, cx)
        });
    })
    .unwrap();
    let entries = fresh_entries(cx, window);
    let names: Vec<&String> = entries.iter().map(|(n, _)| n).collect();
    assert!(
        !names.iter().any(|n| *n == "settings/proxy/serve/error"),
        "the dismissed refusal is gone: {names:?}"
    );
    assert!(
        names
            .iter()
            .any(|n| *n == "settings/proxy/backends/my-box/error"),
        "the other control's refusal still stands: {names:?}"
    );
}

/// REGRESSION: **a port that is not one is refused out loud, and the editor
/// stays open with what was typed.**
///
/// Save returned without a word on text that did not parse as a `u16` — a
/// letter, or a number past 65535 — so the button looked broken and nothing
/// said what to correct. The refusal is app-core's typed one
/// (`parse_bind_port`), filed under the binding's key, so it renders in the
/// band beneath the row exactly as a refused write there does; `0` answers
/// with the same sentence the write itself gives it.
#[gpui::test]
fn a_port_that_is_not_one_is_refused_where_it_was_typed(cx: &mut TestAppContext) {
    use eidola_gui::proxy_settings::ProxySettingsView;

    let _guard = probes_on();
    let stores = stub_stores(cx, |s| {
        s.config_state = Some(probe_config_state());
        s.backends = backends_fixture();
        s.proxy_settings = Some(proxy_settings_fixture(false, "127.0.0.1"));
        s.proxy_keys = proxy_keys_fixture();
    });
    let (window, view) = open_view(cx, |window, cx| {
        cx.new(|cx| ProxySettingsView::new(stores.clone(), window, cx))
    });
    cx.update_window(window, |_, window, cx| {
        view.update(cx, |v, cx| v.begin_binding_edit(window, cx));
    })
    .unwrap();

    for (typed, expected) in [
        ("abc", "abc is not a port."),
        ("70000", "70000 is not a port."),
        ("0", "The proxy needs a port."),
    ] {
        cx.update_window(window, |_, window, cx| {
            view.update(cx, |v, cx| {
                v.set_binding_port_for_test(typed, window, cx);
                v.commit_binding_edit(window, cx);
            });
        })
        .unwrap();
        assert!(
            view.read_with(cx, |v, _| v.is_editing_binding()),
            "{typed:?}: the editor stays open with what was typed"
        );
        let entries = fresh_entries(cx, window);
        let band = entries
            .iter()
            .find(|(n, _)| n == "settings/proxy/binding/error")
            .unwrap_or_else(|| panic!("{typed:?}: the refusal is shown"));
        assert_eq!(band.1.role, gpui::Role::Alert);
        assert!(
            band.1.label.starts_with(&format!("Address: {expected}")),
            "{typed:?}: {}",
            band.1.label
        );
    }

    // A port that is one goes through, and the write clears the refusal.
    cx.update_window(window, |_, window, cx| {
        view.update(cx, |v, cx| {
            v.set_binding_port_for_test("11438", window, cx);
            v.commit_binding_edit(window, cx);
        });
    })
    .unwrap();
    assert!(!view.read_with(cx, |v, _| v.is_editing_binding()));
    let entries = fresh_entries(cx, window);
    assert!(
        !entries
            .iter()
            .any(|(n, _)| n == "settings/proxy/binding/error"),
        "the next write clears the binding's refusal"
    );
}

/// REGRESSION: **the binding row spells an IPv6 endpoint the way a client
/// parses it.**
///
/// The row joined host and port, so `::1` read `::1:11437` — not an address
/// any client accepts — while the status line beside it, spelled by
/// `SocketAddr`, read `[::1]:11437`. One pane, two spellings of one binding,
/// and the one a reader copies into a tool was the invalid one.
#[gpui::test]
fn the_binding_row_brackets_an_ipv6_endpoint(cx: &mut TestAppContext) {
    use eidola_gui::proxy_settings::ProxySettingsView;

    let _guard = probes_on();
    for (address, expected) in [("::1", "[::1]:11437"), ("127.0.0.1", "127.0.0.1:11437")] {
        let stores = stub_stores(cx, |s| {
            s.config_state = Some(probe_config_state());
            s.backends = backends_fixture();
            s.proxy_settings = Some(proxy_settings_fixture(false, address));
            s.proxy_keys = proxy_keys_fixture();
        });
        let (window, _view) = open_view(cx, |window, cx| {
            cx.new(|cx| ProxySettingsView::new(stores.clone(), window, cx))
        });
        let entries = fresh_entries(cx, window);
        assert_probe_value(
            &entries,
            "settings/proxy/binding/value",
            gpui::Role::Label,
            expected,
            expected,
        );
    }
}

/// Press the centre of the switch probed as `probe_name` and return what
/// `state` read before and after — the press aimed at the widget itself, the
/// primary pointer target, never at the wrapper's padding.
fn press_proxy_switch(
    cx: &mut TestAppContext,
    probe_name: &str,
    state: impl Fn(&eidola_app_core::proxy::ProxySettings) -> bool,
) -> (bool, bool) {
    use eidola_gui::proxy_settings::ProxySettingsView;
    use gpui::{Modifiers, VisualTestContext};

    let stores = stub_stores(cx, |s| {
        s.config_state = Some(probe_config_state());
        s.backends = backends_fixture();
        s.proxy_settings = Some(proxy_settings_fixture(true, "127.0.0.1"));
        s.proxy_keys = proxy_keys_fixture();
    });
    let (window, _view) = open_view(cx, |window, cx| {
        cx.new(|cx| ProxySettingsView::new(stores.clone(), window, cx))
    });
    let entries = fresh_entries(cx, window);
    let (_, control) = entries
        .iter()
        .find(|(n, _)| n == probe_name)
        .unwrap_or_else(|| panic!("{probe_name} painted"));
    // The wrapper holds the widget and nothing else, so its centre is the
    // switch track — a small `Switch` is 28×16.
    assert!(
        control.bounds.size.width <= gpui::px(30.) && control.bounds.size.height <= gpui::px(18.),
        "the press lands on the widget, not on padding around it: {:?}",
        control.bounds
    );
    let centre = control.bounds.center();
    let read = |cx: &mut TestAppContext| {
        cx.update(|cx| state(stores.proxy.read(cx).settings().value().expect("settings")))
    };
    let before = read(cx);
    let mut vcx = VisualTestContext::from_window(window, cx);
    vcx.simulate_click(centre, Modifiers::default());
    vcx.run_until_parked();
    (before, read(cx))
}

/// **A pointer press on a backend's switch changes that backend's exposure —
/// exactly once.** "Not at all" is the pressed-and-eaten failure (a widget that
/// takes the press and has no handler); "twice" is the double-fire one (wrapper
/// and widget both answering), which reads as no change. Both fail here.
#[gpui::test]
fn proxy_pane_backend_switch_answers_a_pointer_press(cx: &mut TestAppContext) {
    let _guard = probes_on();
    let (before, after) = press_proxy_switch(cx, "settings/proxy/backends/eidola", |s| {
        s.exposed_ids.contains(&"eidola".to_string())
    });
    assert!(before, "precondition: the backend starts exposed");
    assert!(
        !after,
        "one press on the switch takes the exposure away, once"
    );
}

/// The Serve switch, held to the same rule by the same press.
#[gpui::test]
fn proxy_pane_serve_switch_answers_a_pointer_press(cx: &mut TestAppContext) {
    let _guard = probes_on();
    let (before, after) = press_proxy_switch(cx, "settings/proxy/serve", |s| s.enabled);
    assert!(before, "precondition: serving");
    assert!(!after, "one press on the switch stops serving, once");
}

/// **The keyboard reaches the `Switch` itself, and each Space or Enter
/// toggles it exactly once.** The widget is the focus-bearing node, so the
/// keyboard path is the widget's own: a press focuses it, then each key is one
/// activation. A wrapper handler left beside the widget's would double every
/// key into no change; a widget left out of focus would ignore them.
#[gpui::test]
fn proxy_pane_serve_switch_answers_space_and_enter_once_each(cx: &mut TestAppContext) {
    use eidola_gui::proxy_settings::ProxySettingsView;
    use gpui::{Modifiers, VisualTestContext};

    let _guard = probes_on();
    let stores = stub_stores(cx, |s| {
        s.config_state = Some(probe_config_state());
        s.backends = backends_fixture();
        s.proxy_settings = Some(proxy_settings_fixture(true, "127.0.0.1"));
        s.proxy_keys = proxy_keys_fixture();
    });
    let (window, _view) = open_view(cx, |window, cx| {
        cx.new(|cx| ProxySettingsView::new(stores.clone(), window, cx))
    });
    let entries = fresh_entries(cx, window);
    let (_, control) = entries
        .iter()
        .find(|(n, _)| n == "settings/proxy/serve")
        .expect("the serve switch painted");
    let centre = control.bounds.center();
    let serving = |cx: &mut TestAppContext| {
        cx.update(|cx| {
            stores
                .proxy
                .read(cx)
                .settings()
                .value()
                .expect("settings")
                .enabled
        })
    };
    let mut vcx = VisualTestContext::from_window(window, cx);
    vcx.simulate_click(centre, Modifiers::default());
    vcx.run_until_parked();
    assert!(
        !serving(cx),
        "the press toggled once and left the widget focused"
    );

    activate_with(cx, window, "space");
    assert!(serving(cx), "Space toggles the focused switch exactly once");

    press_enter(cx, window);
    assert!(
        !serving(cx),
        "Enter toggles the focused switch exactly once"
    );
}

#[gpui::test]
fn proxy_pane_probes_its_switch_binding_backends_and_keys(cx: &mut TestAppContext) {
    use eidola_gui::proxy_settings::ProxySettingsView;

    let _guard = probes_on();
    let stores = stub_stores(cx, |s| {
        s.config_state = Some(probe_config_state());
        s.backends = backends_fixture();
        s.proxy_settings = Some(proxy_settings_fixture(true, "127.0.0.1"));
        s.proxy_keys = proxy_keys_fixture();
    });
    let (window, view) = open_view(cx, |window, cx| {
        cx.new(|cx| ProxySettingsView::new(stores.clone(), window, cx))
    });

    let entries = fresh_entries(cx, window);
    let names: Vec<String> = entries.iter().map(|(name, _)| name.clone()).collect();
    for expected in [
        "settings/proxy/pane",
        "settings/proxy/serve",
        "settings/proxy/status",
        "settings/proxy/binding/change",
        "settings/proxy/backends/eidola",
        "settings/proxy/backends/local",
        "settings/proxy/backends/my-box",
        "settings/proxy/exposure/loaded",
        "settings/proxy/exposure/downloaded",
        "settings/proxy/keys/0",
        "settings/proxy/keys/0/revoke",
        "settings/proxy/keys/1",
        "settings/proxy/keys/label",
        "settings/proxy/keys/create",
    ] {
        assert!(
            names.contains(&expected.to_string()),
            "proxy pane probe {expected:?} missing: {names:?}"
        );
    }

    // **The status reads the listener, not the setting.** A stub store binds
    // nothing, so a pane whose settings say "enabled" still says it is not
    // listening — which is the honest answer and the whole reason the two are
    // read apart.
    assert_probe_value(
        &entries,
        "settings/proxy/status",
        gpui::Role::Label,
        "Not listening",
        "Not listening",
    );

    // A revoked key keeps its row — the label is what tells a reader which
    // tool lost access — and loses only its verb.
    assert!(
        !names.contains(&"settings/proxy/keys/1/revoke".to_string()),
        "a revoked key offers no second revocation: {names:?}"
    );
    let live = entries
        .iter()
        .find(|(n, _)| n == "settings/proxy/keys/0")
        .expect("the live key's row");
    assert!(
        live.1
            .value
            .as_ref()
            .is_some_and(|v| v.contains("eid-Ab3xQ9")),
        "the row shows enough of the key to tell rows apart: {:?}",
        live.1.value
    );
    assert!(
        !names.iter().any(|n| n == "settings/proxy/keys/minted"),
        "nothing is revealed until a key is generated: {names:?}"
    );

    // The binding row is display-then-editor: the value stands until a verb
    // swaps the fields in.
    cx.update_window(window, |_, window, cx| {
        view.update(cx, |v, cx| v.begin_binding_edit(window, cx));
    })
    .unwrap();
    let names = fresh_names(cx, window);
    for expected in [
        "settings/proxy/binding/address",
        "settings/proxy/binding/port",
        "settings/proxy/binding/save",
        "settings/proxy/binding/cancel",
    ] {
        assert!(
            names.contains(&expected.to_string()),
            "binding editor probe {expected:?} missing: {names:?}"
        );
    }
    assert!(
        !names.contains(&"settings/proxy/binding/change".to_string()),
        "the verb the editor replaced is gone while it stands: {names:?}"
    );

    probe::set_probes_enabled(false);
}

/// REGRESSION: **a key cell that has not answered is not "no keys".**
///
/// `key_list` answers `&[]` for a read in flight and for a failed one exactly
/// as it does for a proxy that really has no keys, so one sentence covered all
/// three — and it is the worst of the three to be wrong about: "No keys yet —
/// nothing can reach the proxy until you make one" invites a reader whose keys
/// are perfectly alive to generate another, and a failed read left nothing on
/// the page that could ever cause a second one.
///
/// Four states, four readings: in flight says so, a failed *initial* read says
/// so and offers the retry, a failed *refresh* keeps the rows it has and adds
/// the quiet line, and only an answered empty listing is the invitation.
#[gpui::test]
fn the_proxy_panes_key_cell_reads_its_states_apart(cx: &mut TestAppContext) {
    use eidola_gui::loadable::Loadable;
    use eidola_gui::proxy_settings::ProxySettingsView;

    let _guard = probes_on();
    let stores = stub_stores(cx, |s| {
        s.config_state = Some(probe_config_state());
        s.proxy_settings = Some(proxy_settings_fixture(true, "127.0.0.1"));
    });
    let (window, _view) = open_view(cx, |window, cx| {
        cx.new(|cx| ProxySettingsView::new(stores.clone(), window, cx))
    });

    // A read in flight.
    stores.proxy.update(cx, |s, _| {
        s.set_keys_for_test(Loadable::Loading);
    });
    let names = fresh_names(cx, window);
    assert!(
        names.contains(&"settings/proxy/keys/loading".to_string()),
        "a read in flight says so: {names:?}"
    );
    assert!(
        !names.contains(&"settings/proxy/keys/empty".to_string()),
        "and does not claim the proxy has no keys: {names:?}"
    );

    // A failed initial read: the way back is a retry, not an invitation.
    stores.proxy.update(cx, |s, _| {
        s.set_keys_for_test(Loadable::Failed {
            error: eidola_app_core::error::AppError::Config {
                message: "the database went away".into(),
            },
            prior: None,
        });
    });
    let names = fresh_names(cx, window);
    assert!(
        names.contains(&"settings/proxy/keys/retry".to_string()),
        "a failed read offers the only thing that can cause another: {names:?}"
    );
    assert!(
        !names.contains(&"settings/proxy/keys/empty".to_string()),
        "'Failed is not empty': {names:?}"
    );

    // A failed refresh over rows we hold: the rows stay, and the line says they
    // are as of the last successful read.
    stores.proxy.update(cx, |s, _| {
        s.set_keys_for_test(Loadable::Failed {
            error: eidola_app_core::error::AppError::Config {
                message: "the database went away".into(),
            },
            prior: Some(proxy_keys_fixture()),
        });
    });
    let names = fresh_names(cx, window);
    assert!(
        names.contains(&"settings/proxy/keys/0".to_string()),
        "a re-fetch never blanks a page: {names:?}"
    );
    for expected in [
        "settings/proxy/keys/stale",
        "settings/proxy/keys/stale-retry",
    ] {
        assert!(
            names.contains(&expected.to_string()),
            "the stale strip and its way back: {expected:?} missing from {names:?}"
        );
    }

    // And only an answered, empty listing is the invitation.
    stores.proxy.update(cx, |s, _| {
        s.set_keys_for_test(Loadable::loaded(Vec::new()));
    });
    let names = fresh_names(cx, window);
    assert!(
        names.contains(&"settings/proxy/keys/empty".to_string()),
        "an answered empty listing is the one state that says there are no keys: {names:?}"
    );
    assert!(
        !names.contains(&"settings/proxy/keys/loading".to_string()),
        "and it is not still loading: {names:?}"
    );

    // The settings cell takes the same reading: a failed refresh keeps the
    // values on screen and says they may be stale.
    stores.proxy.update(cx, |s, _| {
        s.set_settings_for_test(Loadable::Failed {
            error: eidola_app_core::error::AppError::Config {
                message: "the database went away".into(),
            },
            prior: Some(proxy_settings_fixture(true, "127.0.0.1")),
        });
    });
    let names = fresh_names(cx, window);
    assert!(
        names.contains(&"settings/proxy/serve".to_string()),
        "the rows a stale read still describes stay on screen: {names:?}"
    );
    assert!(
        names.contains(&"settings/proxy/stale".to_string()),
        "with the line that says so: {names:?}"
    );

    probe::set_probes_enabled(false);
}

/// REGRESSION: **no live row whose secret was never shown.**
///
/// A key exists in full for exactly one render. While one stands unread — or
/// while a generation is still travelling — a second press would insert a live
/// credential the banner never showed, and the pane would go on offering the
/// verb that does it. The control is therefore not merely refused but not
/// painted: one predicate decides the press and the painting, so an offered
/// verb and an accepted press cannot disagree.
#[gpui::test]
fn a_key_waiting_to_be_read_withholds_the_verb_that_would_replace_it(cx: &mut TestAppContext) {
    use eidola_gui::proxy_settings::ProxySettingsView;

    let _guard = probes_on();
    let stores = stub_stores(cx, |s| {
        s.config_state = Some(probe_config_state());
        s.proxy_settings = Some(proxy_settings_fixture(true, "127.0.0.1"));
        s.proxy_keys = proxy_keys_fixture();
    });
    let (window, _view) = open_view(cx, |window, cx| {
        cx.new(|cx| ProxySettingsView::new(stores.clone(), window, cx))
    });
    let names = fresh_names(cx, window);
    assert!(
        names.contains(&"settings/proxy/keys/create".to_string()),
        "with nothing standing, the verb is offered: {names:?}"
    );

    stores.proxy.update(cx, |s, _| {
        s.set_minted_for_test(eidola_app_core::proxy::MintedProxyKey {
            info: eidola_app_core::proxy::ProxyKeyInfo {
                id: "k-new".into(),
                label: "A new tool".into(),
                prefix: "eid-Qq11Ww".into(),
                created_at: 0,
                last_used_at: None,
                revoked_at: None,
                auto_prompt_cache: false,
                strict_fields: false,
            },
            key: "eid-Qq11Ww-the-whole-secret".into(),
        });
    });
    let names = fresh_names(cx, window);
    assert!(
        names.contains(&"settings/proxy/keys/minted".to_string()),
        "the key is on screen: {names:?}"
    );
    assert!(
        !names.contains(&"settings/proxy/keys/create".to_string()),
        "and the verb that would replace it is not a control while it stands: {names:?}"
    );

    probe::set_probes_enabled(false);
}

#[gpui::test]
fn a_proxy_bound_off_loopback_says_what_that_costs(cx: &mut TestAppContext) {
    use eidola_gui::proxy_settings::ProxySettingsView;

    let _guard = probes_on();

    // Loopback: nothing to warn about.
    let stores = stub_stores(cx, |s| {
        s.config_state = Some(probe_config_state());
        s.proxy_settings = Some(proxy_settings_fixture(true, "127.0.0.1"));
    });
    let (window, _view) = open_view(cx, |window, cx| {
        cx.new(|cx| ProxySettingsView::new(stores.clone(), window, cx))
    });
    let names = fresh_names(cx, window);
    assert!(
        !names.contains(&"settings/proxy/exposed-warning".to_string()),
        "a loopback bind is the shape this is safe in: {names:?}"
    );

    // A routable address is a plaintext inference endpoint on the network, and
    // nothing underneath refuses it — this band *is* the honesty.
    let stores = stub_stores(cx, |s| {
        s.config_state = Some(probe_config_state());
        s.proxy_settings = Some(proxy_settings_fixture(true, "0.0.0.0"));
    });
    let (window, _view) = open_view(cx, |window, cx| {
        cx.new(|cx| ProxySettingsView::new(stores.clone(), window, cx))
    });
    let entries = fresh_entries(cx, window);
    let warning = entries
        .iter()
        .find(|(n, _)| n == "settings/proxy/exposed-warning")
        .expect("the danger band");
    assert_eq!(warning.1.role, gpui::Role::Alert);
    assert!(
        warning.1.label.contains("in the clear"),
        "the band names what it costs: {:?}",
        warning.1.label
    );

    probe::set_probes_enabled(false);
}

/// **A cut-off answer offers Continue exactly where it can be continued.** The
/// verb rides the cut-off mark as a real button whose accessible name is the
/// action in full, in the reader's language; an answer that stopped short but
/// cannot be continued (its model is not one of Eidola's) carries the mark
/// alone. An accepted press starts the continuation in place — "Continuing…"
/// over the answer it extends — and the verb goes with the mutation it started,
/// so nothing is left looking live.
#[gpui::test]
fn a_cut_off_answer_offers_continue_where_it_can_be_continued(cx: &mut TestAppContext) {
    let _guard = probes_on();

    let stores = ready_stores(cx);
    let (window, view) = open_view(cx, |window, cx| {
        cx.new(|cx| SpaceView::new(stores, Some("s".into()), WindowInput::new(cx), window, cx))
    });
    let space = view.read_with(cx, |v, _| v.space().clone());

    let agent = || PostParticipant {
        kind: eidola_app_core::ParticipantKind::Agent,
        label: "Surveyor".into(),
    };
    let mut continuable = probe_post("a1", "The tides are driven by");
    continuable.action_type = eidola_app_core::ActionType::Inference;
    continuable.participant = agent();
    continuable.truncated = true;
    continuable.continuable = true;
    let mut local = probe_post("a2", "A local model's answer that ran out of");
    local.action_type = eidola_app_core::ActionType::Inference;
    local.parent_action_id = Some("a1".into());
    local.participant = agent();
    local.truncated = true;
    cx.update(|cx| {
        space.update(cx, |s, cx| {
            s.set_post_tree_for_test(vec![continuable, local], cx)
        });
    });

    let entries = fresh_entries(cx, window);
    assert_probe(
        &entries,
        "space/post/0/continue",
        gpui::Role::Button,
        "Continue this answer from where it stopped",
    );
    assert_probe(
        &entries,
        "space/post/0/cut-off",
        gpui::Role::Label,
        "This answer stopped at its length limit.",
    );
    assert!(
        entries.iter().any(|(n, _)| n == "space/post/1/cut-off"),
        "the uncontinuable answer is still marked"
    );
    assert!(
        !entries.iter().any(|(n, _)| n == "space/post/1/continue"),
        "but offers no verb that could only be refused"
    );

    cx.update(|cx| eidola_gui::i18n::apply("fr", cx));
    let entries = fresh_entries(cx, window);
    assert_probe(
        &entries,
        "space/post/0/continue",
        gpui::Role::Button,
        "Poursuivre cette réponse là où elle s’est arrêtée",
    );

    cx.update_window(window, |_, window, cx| {
        view.update(cx, |v, cx| {
            v.continue_answer(&"a1".into(), &"a1".into(), window, cx)
        });
    })
    .unwrap();
    let seq = space.read_with(cx, |s, _| {
        let seq = s
            .revising_seq("a1")
            .expect("the continuation is pending on its post");
        assert!(
            s.streams()
                .iter()
                .any(|t| t.seq == seq && t.revising && t.continuing),
            "a revision that continues"
        );
        assert!(!s.accepts_mutation());
        seq
    });
    let entries = fresh_entries(cx, window);
    assert_probe(
        &entries,
        &format!("space/streaming/{seq}/continuing"),
        gpui::Role::Label,
        "Poursuite de la réponse…",
    );
    assert!(
        !entries.iter().any(|(n, _)| n.ends_with("/continue")),
        "the verb is gone while its continuation runs"
    );
    probe::set_probes_enabled(false);
}

/// An account the server created but this profile could not keep: the create
/// slide's alert says so, and the credential is on screen with its copy
/// verbs — the server holds only the secret's hash, so these rows are the
/// only copy there is.
#[gpui::test]
fn an_unsaved_account_shows_its_credential_to_copy(cx: &mut TestAppContext) {
    let _guard = probes_on();

    let stores = ready_stores(cx);
    let (window, view) = open_view(cx, |window, cx| {
        cx.new(|cx| OnboardingView::new(stores, window, cx))
    });
    view.update(cx, |v, cx| {
        v.reveal(Slide::Pause, Slide::Tool, cx);
        v.reveal(Slide::Tool, Slide::Control, cx);
        v.reveal(Slide::Control, Slide::Responsibility, cx);
        v.reveal(Slide::Responsibility, Slide::GetStarted, cx);
        v.reveal(Slide::GetStarted, Slide::CreateAccount, cx);
        v.set_create_error_for_test(
            AppError::AccountNotSaved {
                account: Box::new(eidola_app_core::error::UnsavedAccount {
                    account_id: "00000000-0000-0000-0000-00000000000c".into(),
                    secret: eidola_app_core::error::AccountSecret::new("only-copy".into()),
                    terms: eidola_app_core::TermsAcceptance::Complete,
                    recovery_file: None,
                }),
                reason: "config error: unreadable".into(),
            },
            cx,
        );
    });
    draw(cx, window);

    let entries = probe::window_entries(window.window_id().as_u64());
    let names: Vec<&str> = entries.iter().map(|(n, _)| n.as_str()).collect();
    for expected in [
        "onboarding/error/create",
        "onboarding/copy/unsaved-account-id",
        "onboarding/copy/unsaved-account-secret",
    ] {
        assert!(
            names.contains(&expected),
            "unsaved-account probe {expected:?} missing; recorded: {names:?}"
        );
    }
    // No file was written, so none is named.
    assert!(
        !names.contains(&"onboarding/create/recovery-file"),
        "a recovery file is named that does not exist; recorded: {names:?}"
    );
}

/// When the credential was also written beside the profile, the create slide
/// names that file under the credential rows, as the CLI does — the reader
/// is the one who removes it.
#[gpui::test]
fn an_unsaved_account_names_the_file_it_was_also_written_to(cx: &mut TestAppContext) {
    let _guard = probes_on();

    let stores = ready_stores(cx);
    let (window, view) = open_view(cx, |window, cx| {
        cx.new(|cx| OnboardingView::new(stores, window, cx))
    });
    let path = "/profile/account-recovery-00000000-0000-0000-0000-00000000000c.toml";
    view.update(cx, |v, cx| {
        v.reveal(Slide::Pause, Slide::Tool, cx);
        v.reveal(Slide::Tool, Slide::Control, cx);
        v.reveal(Slide::Control, Slide::Responsibility, cx);
        v.reveal(Slide::Responsibility, Slide::GetStarted, cx);
        v.reveal(Slide::GetStarted, Slide::CreateAccount, cx);
        v.set_create_error_for_test(
            AppError::AccountNotSaved {
                account: Box::new(eidola_app_core::error::UnsavedAccount {
                    account_id: "00000000-0000-0000-0000-00000000000c".into(),
                    secret: eidola_app_core::error::AccountSecret::new("only-copy".into()),
                    terms: eidola_app_core::TermsAcceptance::Complete,
                    recovery_file: Some(path.into()),
                }),
                reason: "config error: unreadable".into(),
            },
            cx,
        );
    });
    draw(cx, window);

    let entries = probe::window_entries(window.window_id().as_u64());
    let line = entries
        .iter()
        .find(|(n, _)| n == "onboarding/create/recovery-file")
        .map(|(_, e)| e.label.to_string())
        .unwrap_or_else(|| {
            let names: Vec<&str> = entries.iter().map(|(n, _)| n.as_str()).collect();
            panic!("the recovery file is not named; recorded: {names:?}")
        });
    assert!(
        line.contains(path),
        "the line does not name the file: {line}"
    );
}

/// A temporary directory for the command-line row's tests — never
/// `/usr/local/bin`. Removed on drop.
struct CliScratch(std::path::PathBuf);

impl CliScratch {
    fn new(tag: &str) -> Self {
        let dir = std::env::temp_dir().join(format!("eidola-gui-cli-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        Self(std::fs::canonicalize(&dir).unwrap())
    }

    /// A bundle with a main binary and a CLI under `name`; returns the main
    /// binary.
    fn bundle(&self, name: &str) -> std::path::PathBuf {
        let macos = self.0.join(name).join("Contents/MacOS");
        std::fs::create_dir_all(&macos).unwrap();
        std::fs::write(macos.join("Eidola"), b"").unwrap();
        std::fs::write(macos.join("eidola-cli"), b"").unwrap();
        macos.join("Eidola")
    }
}

impl Drop for CliScratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

#[gpui::test]
fn the_command_line_row_says_what_is_at_the_link_and_offers_only_what_is_safe(
    cx: &mut TestAppContext,
) {
    let _guard = probes_on();
    let scratch = CliScratch::new("states");
    let exe = scratch.bundle("Eidola.app");
    let dir = scratch.0.join("bin");
    let link = dir.join("eidola");
    let shown_dir = dir.display().to_string();
    let shown_link = link.display().to_string();

    let stores = ready_stores(cx);
    let (window, view) = open_view(cx, |window, cx| {
        cx.new(|cx| GeneralView::new(stores.config.clone(), window, cx))
    });
    let stage = |cx: &mut TestAppContext, exe: &std::path::Path| {
        cx.update(|cx| {
            view.update(cx, |v, cx| v.stage_cli_link_for_test(exe, &dir, cx));
        });
        fresh_entries(cx, window)
    };
    let label_of = |entries: &[(String, probe::ProbeEntry)], name: &str| {
        entries
            .iter()
            .find(|(n, _)| n == name)
            .map(|(_, e)| e.label.to_string())
    };

    // Nothing there yet: the verb installs into the named directory.
    let entries = stage(cx, &exe);
    assert_probe(
        &entries,
        "settings/general/cli/status",
        gpui::Role::Label,
        &format!(
            "Not installed. Installing puts an `eidola` command in {shown_dir}, linked to this \
             copy of Eidola, so you can run it from Terminal."
        ),
    );
    assert_probe(
        &entries,
        "settings/general/cli/install",
        gpui::Role::Button,
        &format!("Install the eidola command in {shown_dir}"),
    );
    // The pane is a destination for the keyboard a verb hands back.
    assert_probe(
        &entries,
        "settings/general/pane",
        gpui::Role::Region,
        "General",
    );

    // A regular file — the reader's own build, the standalone download — is
    // named and never offered for replacement.
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(&link, b"mine").unwrap();
    let entries = stage(cx, &exe);
    assert_eq!(
        label_of(&entries, "settings/general/cli/status").as_deref(),
        Some(
            format!(
                "{shown_link} is already a file Eidola didn't put there, so Eidola won't \
                 replace it. If you no longer want it, move or delete it yourself, then install."
            )
            .as_str()
        )
    );
    for verb in [
        "settings/general/cli/install",
        "settings/general/cli/update",
    ] {
        assert!(
            label_of(&entries, verb).is_none(),
            "{verb} offered over a file"
        );
    }

    // A link left by a copy of the app that has since moved: dangling, and the
    // verb updates it.
    std::fs::remove_file(&link).unwrap();
    let gone = scratch.0.join("Gone/Eidola.app/Contents/MacOS/eidola-cli");
    std::os::unix::fs::symlink(&gone, &link).unwrap();
    let entries = stage(cx, &exe);
    let status = label_of(&entries, "settings/general/cli/status").unwrap();
    assert!(
        status.contains("is no longer there") && status.contains(&gone.display().to_string()),
        "{status}"
    );
    assert_probe(
        &entries,
        "settings/general/cli/update",
        gpui::Role::Button,
        &format!("Point {shown_link} at this copy of Eidola"),
    );

    // Pressing it replaces the link — the real write, into the temporary
    // directory — and the row reads the result back: installed, no verb. The
    // write runs `/bin/sh` on a thread of its own, so the scheduler is allowed
    // to park while it does; it runs on macOS only (the feature's platform,
    // and a Nix build sandbox has no `/bin/ln`), and elsewhere the link is
    // laid down by hand so the rest of the row is still read.
    if cfg!(target_os = "macos") {
        cx.executor().allow_parking();
        cx.update_window(window, |_, window, cx| {
            view.update(cx, |v, cx| v.install_cli(window, cx));
        })
        .unwrap();
        for _ in 0..500 {
            cx.run_until_parked();
            if !view.read_with(cx, |v, _| v.cli_install_pending()) {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
    } else {
        std::fs::remove_file(&link).unwrap();
        std::os::unix::fs::symlink(exe.with_file_name("eidola-cli"), &link).unwrap();
        cx.update(|cx| view.update(cx, |v, cx| v.pane_activated(cx)));
    }
    assert_eq!(
        std::fs::canonicalize(&link).unwrap(),
        exe.with_file_name("eidola-cli")
    );
    let entries = fresh_entries(cx, window);
    assert_eq!(
        label_of(&entries, "settings/general/cli/status").as_deref(),
        Some(
            format!(
                "Installed — `eidola` in Terminal runs this copy of Eidola, through {shown_link}."
            )
            .as_str()
        )
    );
    for verb in [
        "settings/general/cli/install",
        "settings/general/cli/update",
    ] {
        assert!(
            label_of(&entries, verb).is_none(),
            "{verb} offered when installed"
        );
    }

    // The words follow the reader; the probe names do not.
    cx.update(|cx| eidola_gui::i18n::apply("fr", cx));
    cx.run_until_parked();
    let entries = fresh_entries(cx, window);
    assert_eq!(
        label_of(&entries, "settings/general/cli/status").as_deref(),
        Some(
            format!("Installée — `eidola` dans le Terminal lance cette copie d’Eidola, via {shown_link}.")
                .as_str()
        )
    );
    cx.update(|cx| eidola_gui::i18n::apply("en", cx));

    // An executable outside any bundle offers nothing at all.
    let entries = stage(cx, &scratch.0.join("eidola-gui"));
    assert_eq!(
        label_of(&entries, "settings/general/cli/status").as_deref(),
        Some("Available only when Eidola runs as an installed app.")
    );
    for verb in [
        "settings/general/cli/install",
        "settings/general/cli/update",
    ] {
        assert!(
            label_of(&entries, verb).is_none(),
            "{verb} offered outside a bundle"
        );
    }

    probe::set_probes_enabled(false);
}

#[gpui::test]
fn a_failed_install_offers_the_terminal_command_in_the_readers_language(cx: &mut TestAppContext) {
    let _guard = probes_on();
    let scratch = CliScratch::new("failed");
    let exe = scratch.bundle("It's Eidola.app");
    let dir = scratch.0.join("bin");
    let source = exe.with_file_name("eidola-cli");

    let stores = ready_stores(cx);
    let (window, view) = open_view(cx, |window, cx| {
        cx.new(|cx| GeneralView::new(stores.config.clone(), window, cx))
    });
    cx.update(|cx| {
        view.update(cx, |v, cx| {
            v.stage_cli_link_for_test(&exe, &dir, cx);
            // Lands here exactly as the install task lands it.
            let failure = eidola_gui::cli_link::InstallFailure::Failed("disk full".into());
            v.finish_cli_install(Err(failure), cx);
        })
    });
    // The command creates the missing directory and quotes the bundle path,
    // apostrophe included.
    let command = format!(
        "mkdir -p {} && ln -s {} {}",
        eidola_gui::cli_link::shell_quote(&dir.display().to_string()),
        eidola_gui::cli_link::shell_quote(&source.display().to_string()),
        eidola_gui::cli_link::shell_quote(&dir.join("eidola").display().to_string()),
    );
    let entries = fresh_entries(cx, window);
    assert_probe(
        &entries,
        "settings/general/cli/error",
        gpui::Role::Alert,
        "Couldn't install the command — “disk full”",
    );
    assert_probe_value(
        &entries,
        "settings/general/cli/manual",
        gpui::Role::Label,
        "To install it yourself, run this in Terminal:",
        &command,
    );
    assert_probe(
        &entries,
        "settings/general/cli/manual/copy",
        gpui::Role::Button,
        "Copy the install command",
    );
    cx.update(|cx| eidola_gui::i18n::apply("zh-Hant", cx));
    cx.run_until_parked();
    let entries = fresh_entries(cx, window);
    assert_probe_value(
        &entries,
        "settings/general/cli/manual",
        gpui::Role::Label,
        "若要自行安裝，請在「終端機」中執行：",
        &command,
    );
    cx.update(|cx| eidola_gui::i18n::apply("en", cx));

    probe::set_probes_enabled(false);
}

/// Where only an administrator can write, the app offers no verb and never asks
/// for a password: the row shows the `sudo` command, and reads the link again
/// when the reader comes back from running it.
#[gpui::test]
fn a_locked_directory_offers_only_the_terminal_command(cx: &mut TestAppContext) {
    use std::os::unix::fs::PermissionsExt as _;
    let _guard = probes_on();
    let scratch = CliScratch::new("locked");
    let exe = scratch.bundle("Eidola.app");
    let source = exe.with_file_name("eidola-cli");
    let dir = scratch.0.join("bin");
    let link = dir.join("eidola");
    let lock = |mode| {
        std::fs::set_permissions(&dir, std::fs::Permissions::from_mode(mode)).unwrap();
    };
    std::fs::create_dir_all(&dir).unwrap();
    lock(0o555);

    let stores = ready_stores(cx);
    let (window, view) = open_view(cx, |window, cx| {
        cx.new(|cx| GeneralView::new(stores.config.clone(), window, cx))
    });
    cx.update_window(window, |_, window, cx| {
        window.activate_window();
        view.update(cx, |v, cx| v.stage_cli_link_for_test(&exe, &dir, cx));
    })
    .unwrap();
    cx.run_until_parked();

    let entries = fresh_entries(cx, window);
    let command = format!(
        "sudo ln -s {} {}",
        eidola_gui::cli_link::shell_quote(&source.display().to_string()),
        eidola_gui::cli_link::shell_quote(&link.display().to_string()),
    );
    assert_probe_value(
        &entries,
        "settings/general/cli/manual",
        gpui::Role::Label,
        &format!(
            "Only an administrator can change {}, so run this in Terminal. It will ask for your \
             password:",
            dir.display()
        ),
        &command,
    );
    let shown = |entries: &[(String, probe::ProbeEntry)], name: &str| {
        entries.iter().any(|(n, _)| n == name)
    };
    for absent in [
        "settings/general/cli/install",
        "settings/general/cli/update",
        "settings/general/cli/error",
    ] {
        assert!(!shown(&entries, absent), "{absent} shown");
    }
    // Asked anyway, the app does not try.
    cx.update_window(window, |_, window, cx| {
        view.update(cx, |v, cx| v.install_cli(window, cx));
    })
    .unwrap();
    assert!(!view.read_with(cx, |v, _| v.cli_install_pending()));

    click_probe(cx, window, "settings/general/cli/manual/copy");
    assert_eq!(
        cx.read_from_clipboard().and_then(|item| item.text()),
        Some(command)
    );
    // The keyboard is on Copy when the reader leaves for Terminal.
    let copy = "Copy the install command";
    let on_copy = (0..100).any(|_| {
        cx.update_window(window, |_, window, cx| window.focus_next(cx))
            .unwrap();
        a11y::tree(cx, window).focused().and_then(|n| n.name()) == Some(copy)
    });
    assert!(on_copy, "Tab reaches Copy");
    gpui::VisualTestContext::from_window(window, cx).deactivate_window();
    lock(0o755);
    std::os::unix::fs::symlink(&source, &link).unwrap();
    cx.update_window(window, |_, window, _| window.activate_window())
        .unwrap();
    cx.run_until_parked();

    let entries = fresh_entries(cx, window);
    let status = &entries
        .iter()
        .find(|(n, _)| n == "settings/general/cli/status")
        .unwrap()
        .1
        .label;
    assert!(status.starts_with("Installed — "), "{status}");
    assert!(!shown(&entries, "settings/general/cli/manual"));
    // Copy is gone, so the pane holds the keyboard.
    assert_eq!(
        a11y::tree(cx, window).focused().and_then(|n| n.name()),
        Some("General")
    );

    probe::set_probes_enabled(false);
}

// ---------------------------------------------------------------------------
// Settings ▸ Network, and each backend's own transport in Settings ▸ Backends
// ---------------------------------------------------------------------------

fn socks_row(host: &str, username: Option<&str>, mullvad: bool) -> eidola_app_core::SocksProxyInfo {
    eidola_app_core::SocksProxyInfo {
        endpoint: eidola_app_core::SocksEndpoint {
            host: host.into(),
            port: 1080,
        },
        username: username.map(Into::into),
        provider: mullvad.then_some(eidola_app_core::SocksProvider::Mullvad),
    }
}

fn network_stores(
    cx: &mut TestAppContext,
    default: eidola_app_core::BackendTransport,
    proxies: Vec<eidola_app_core::SocksProxyInfo>,
    tor: eidola_app_core::TorState,
) -> Stores {
    stub_stores(cx, |s| {
        s.config_state = Some(probe_config_state());
        s.backends = network_backends_fixture();
        s.transport_default = Some(default);
        s.socks_pool = Some(eidola_app_core::SocksPoolInfo {
            proxies,
            preset: None,
            refreshed_at: None,
        });
        s.tor_state = Some(tor);
    })
}

/// Press a probed control with the pointer, at its centre.
fn click_probe(cx: &mut TestAppContext, window: AnyWindowHandle, name: &str) {
    use gpui::{Modifiers, VisualTestContext};
    let entries = fresh_entries(cx, window);
    let (_, control) = entries
        .iter()
        .find(|(n, _)| n == name)
        .unwrap_or_else(|| panic!("{name} painted"));
    let centre = control.bounds.center();
    let mut vcx = VisualTestContext::from_window(window, cx);
    vcx.simulate_click(centre, Modifiers::default());
    vcx.run_until_parked();
}

/// **The pane offers the three defaults, says what uses the default, shows
/// Tor only where something resolves to it, and keeps the pool's controls in
/// reach whatever is chosen.** Each choice's accessible name carries the
/// group it belongs to, because the group's label is a node-less line; a
/// press moves the choice (a stub store keeps the edit, as the real one does
/// until the write answers).
#[gpui::test]
fn the_network_pane_offers_each_transport_and_says_what_follows_it(cx: &mut TestAppContext) {
    use eidola_app_core::{BackendTransport, TorState};
    use eidola_gui::network_settings::NetworkSettingsView;

    let _guard = probes_on();
    let stores = network_stores(cx, BackendTransport::Direct, Vec::new(), TorState::Off);
    let (window, _view) = open_view(cx, |window, cx| {
        cx.new(|cx| NetworkSettingsView::new(stores.clone(), window, cx))
    });
    let entries = fresh_entries(cx, window);
    assert_probe(
        &entries,
        "settings/network/pane",
        gpui::Role::Region,
        "Network",
    );
    for (token, name) in [
        ("direct", "Default transport: Direct"),
        ("tor", "Default transport: Tor"),
        ("socks5h", "Default transport: SOCKS proxies"),
    ] {
        assert_probe(
            &entries,
            &format!("settings/network/default/{token}"),
            gpui::Role::Button,
            name,
        );
    }
    assert_probe_value(
        &entries,
        "settings/network/follows/0",
        gpui::Role::Label,
        "Eidola follows the default, so its requests go directly.",
        "Eidola follows the default, so its requests go directly.",
    );
    assert_probe_value(
        &entries,
        "settings/network/follows/1",
        gpui::Role::Label,
        "My server has its own setting: its requests go directly.",
        "My server has its own setting: its requests go directly.",
    );
    let names: Vec<&String> = entries.iter().map(|(n, _)| n).collect();
    assert!(
        !names.iter().any(|n| n.starts_with("settings/network/tor/")),
        "nothing resolves to Tor, so there is no Tor section: {names:?}"
    );
    for name in [
        "settings/network/socks/add/address",
        "settings/network/socks/add/username",
        "settings/network/socks/add/password",
        "settings/network/socks/add",
        "settings/network/mullvad",
        "settings/network/mullvad/countries",
    ] {
        assert!(
            names.iter().any(|n| *n == name),
            "{name} offered: {names:?}"
        );
    }
    assert!(
        !names
            .iter()
            .any(|n| *n == "settings/network/socks/empty-warning"),
        "an empty pool nothing uses is not a warning"
    );

    // Choosing Tor moves the default, every follower with it, and brings in
    // Tor's status.
    click_probe(cx, window, "settings/network/default/tor");
    assert_eq!(
        cx.update(|cx| stores.network.read(cx).default_transport().value().cloned()),
        Some(BackendTransport::Tor)
    );
    cx.update(|cx| {
        stores.network.update(cx, |s, cx| {
            s.land_tor_read_for_test(Ok(TorState::Bootstrapping { percent: 40 }), cx)
        })
    });
    let entries = fresh_entries(cx, window);
    assert_probe_value(
        &entries,
        "settings/network/follows/0",
        gpui::Role::Label,
        "Eidola follows the default, so its requests go over Tor.",
        "Eidola follows the default, so its requests go over Tor.",
    );
    assert_probe_value(
        &entries,
        "settings/network/follows/1",
        gpui::Role::Label,
        "My server has its own setting: its requests go directly.",
        "My server has its own setting: its requests go directly.",
    );
    assert_probe_value(
        &entries,
        "settings/network/tor/status",
        gpui::Role::Label,
        "Tor is starting (40%).",
        "Tor is starting (40%).",
    );
}

/// **Tor's status reads live, each state in its own words** — and the verb
/// that starts it is offered only where pressing it can start something.
#[gpui::test]
fn the_network_pane_reads_tors_status_as_it_moves(cx: &mut TestAppContext) {
    use eidola_app_core::{BackendTransport, TorBlockReason, TorState};
    use eidola_gui::network_settings::NetworkSettingsView;

    let _guard = probes_on();
    let stores = network_stores(cx, BackendTransport::Tor, Vec::new(), TorState::NotStarted);
    let (window, _view) = open_view(cx, |window, cx| {
        cx.new(|cx| NetworkSettingsView::new(stores.clone(), window, cx))
    });
    for (state, line, verb) in [
        (
            TorState::NotStarted,
            "Tor isn't running yet. It starts with the first request that needs it.",
            Some("Start Tor now"),
        ),
        (
            TorState::Bootstrapping { percent: 70 },
            "Tor is starting (70%).",
            None,
        ),
        (
            TorState::Blocked {
                reason: TorBlockReason::ClockSkewed,
                percent: 10,
                message: "clock skew".into(),
            },
            "Tor isn't making progress (10%): this computer's clock seems to be wrong, and Tor needs it to be right. It keeps trying.",
            None,
        ),
        (TorState::Ready, "Tor is connected.", None),
        (
            TorState::Failed {
                message: "no".into(),
            },
            "Tor couldn't start. The next request that needs it tries again.",
            Some("Try starting Tor again"),
        ),
        (
            TorState::UpdateRequired,
            "The Tor network no longer supports this version of Eidola. Update Eidola to use Tor.",
            None,
        ),
    ] {
        cx.update(|cx| {
            stores
                .network
                .update(cx, |s, cx| s.land_tor_read_for_test(Ok(state.clone()), cx))
        });
        let entries = fresh_entries(cx, window);
        assert_probe_value(
            &entries,
            "settings/network/tor/status",
            gpui::Role::Label,
            line,
            line,
        );
        let start = entries
            .iter()
            .find(|(n, _)| n == "settings/network/tor/start");
        match verb {
            Some(name) => assert_eq!(
                start.map(|(_, e)| e.label.to_string()).as_deref(),
                Some(name),
                "{state:?}"
            ),
            None => assert!(start.is_none(), "{state:?} offers nothing to start"),
        }
    }
}

/// REGRESSION: **a Tor status read that failed says so** ("Failed is not
/// empty"). With no status before it, the section is a load-error panel and
/// a Retry — not "Checking Tor…" with nothing behind it; over a status it
/// already had, that status stays, marked as the last answer, with a retry of
/// its own. Both in the reader's language.
#[gpui::test]
fn a_failed_tor_status_read_offers_a_retry(cx: &mut TestAppContext) {
    use eidola_app_core::error::AppError;
    use eidola_app_core::{BackendTransport, TorState};
    use eidola_gui::loadable::Loadable;
    use eidola_gui::network_settings::NetworkSettingsView;

    let _guard = probes_on();
    let stores = network_stores(cx, BackendTransport::Tor, Vec::new(), TorState::NotStarted);
    let (window, _view) = open_view(cx, |window, cx| {
        cx.new(|cx| NetworkSettingsView::new(stores.clone(), window, cx))
    });
    let failed = || AppError::Network {
        message: "the status could not be read".into(),
    };
    cx.update(|cx| {
        stores.network.update(cx, |s, cx| {
            let pool = s.pool().clone();
            s.set_cells_for_test(
                Loadable::loaded(BackendTransport::Tor),
                pool,
                Loadable::Failed {
                    error: failed(),
                    prior: None,
                },
                cx,
            )
        })
    });
    let entries = fresh_entries(cx, window);
    assert_probe(
        &entries,
        "settings/network/tor/retry",
        gpui::Role::Button,
        "Retry",
    );
    assert!(
        !entries
            .iter()
            .any(|(n, _)| n == "settings/network/tor/status"),
        "no status line claims to be checking"
    );
    cx.update(|cx| eidola_gui::i18n::apply("fr", cx));
    assert_probe(
        &fresh_entries(cx, window),
        "settings/network/tor/retry",
        gpui::Role::Button,
        "Réessayer",
    );
    cx.update(|cx| eidola_gui::i18n::apply("en", cx));

    // A read that answers clears the panel.
    cx.update(|cx| {
        stores.network.update(cx, |s, cx| {
            s.land_tor_read_for_test(Ok(TorState::Ready), cx)
        })
    });
    let entries = fresh_entries(cx, window);
    assert!(
        !entries
            .iter()
            .any(|(n, _)| n == "settings/network/tor/retry")
    );
    assert!(
        !entries
            .iter()
            .any(|(n, _)| n == "settings/network/tor/stale")
    );

    // A re-read that fails keeps the status, marked as the last answer.
    cx.update(|cx| {
        stores
            .network
            .update(cx, |s, cx| s.land_tor_read_for_test(Err(failed()), cx))
    });
    let entries = fresh_entries(cx, window);
    assert_probe_value(
        &entries,
        "settings/network/tor/status",
        gpui::Role::Label,
        "Tor is connected.",
        "Tor is connected.",
    );
    assert_probe(
        &entries,
        "settings/network/tor/stale",
        gpui::Role::Label,
        "Couldn't refresh — showing the last answer.",
    );
    assert_probe(
        &entries,
        "settings/network/tor/stale-retry",
        gpui::Role::Button,
        "Retry",
    );
    cx.update(|cx| eidola_gui::i18n::apply("fr", cx));
    assert_probe(
        &fresh_entries(cx, window),
        "settings/network/tor/stale",
        gpui::Role::Label,
        "Actualisation impossible — la dernière réponse est affichée.",
    );
    cx.update(|cx| eidola_gui::i18n::apply("en", cx));
}

/// REGRESSION GATE: **"What uses it" is the registry's read, and says when
/// that read failed** ("Failed is not empty"). A failed first read is a
/// Retry, not a section that silently names no backend; a failed re-read
/// keeps the rows it last had, marked as the last answer, with a retry of its
/// own; a read in flight says so. The updater's line, which follows the
/// default whatever the registry says, stands throughout.
#[gpui::test]
fn a_failed_registry_read_under_what_uses_it_offers_a_retry(cx: &mut TestAppContext) {
    use eidola_app_core::error::AppError;
    use eidola_app_core::{BackendTransport, TorState};
    use eidola_gui::loadable::Loadable;
    use eidola_gui::network_settings::NetworkSettingsView;

    let _guard = probes_on();
    let stores = network_stores(cx, BackendTransport::Direct, Vec::new(), TorState::Off);
    let (window, _view) = open_view(cx, |window, cx| {
        cx.new(|cx| NetworkSettingsView::new(stores.clone(), window, cx))
    });
    let failed = || AppError::Database {
        message: "the registry could not be read".into(),
    };
    let names = |entries: &[(String, probe::ProbeEntry)]| -> Vec<String> {
        entries.iter().map(|(n, _)| n.clone()).collect()
    };
    let updates = "Checking for and downloading updates follow the default, so they go directly.";

    // A failed first read.
    cx.update(|cx| {
        stores.backends.update(cx, |s, cx| {
            s.set_state_for_test(Loadable::Failed {
                error: failed(),
                prior: None,
            });
            cx.notify();
        })
    });
    let entries = fresh_entries(cx, window);
    assert_probe(
        &entries,
        "settings/network/follows/retry",
        gpui::Role::Button,
        "Retry",
    );
    assert!(
        !names(&entries).contains(&"settings/network/follows/0".to_string()),
        "no backend is described from a read that failed: {:?}",
        names(&entries)
    );
    assert_probe_value(
        &entries,
        "settings/network/follows/updates",
        gpui::Role::Label,
        updates,
        updates,
    );
    cx.update(|cx| eidola_gui::i18n::apply("fr", cx));
    assert_probe(
        &fresh_entries(cx, window),
        "settings/network/follows/retry",
        gpui::Role::Button,
        "Réessayer",
    );
    cx.update(|cx| eidola_gui::i18n::apply("en", cx));

    // A read in flight, with nothing before it.
    cx.update(|cx| {
        stores.backends.update(cx, |s, cx| {
            s.set_state_for_test(Loadable::Loading);
            cx.notify();
        })
    });
    let entries = fresh_entries(cx, window);
    assert_probe(
        &entries,
        "settings/network/follows/loading",
        gpui::Role::Label,
        "Loading…",
    );
    assert!(!names(&entries).contains(&"settings/network/follows/retry".to_string()));

    // A failed re-read over rows already shown: the rows stay, marked.
    cx.update(|cx| {
        stores.backends.update(cx, |s, cx| {
            s.set_state_for_test(Loadable::Failed {
                error: failed(),
                prior: Some(network_backends_fixture()),
            });
            cx.notify();
        })
    });
    let entries = fresh_entries(cx, window);
    assert_probe_value(
        &entries,
        "settings/network/follows/0",
        gpui::Role::Label,
        "Eidola follows the default, so its requests go directly.",
        "Eidola follows the default, so its requests go directly.",
    );
    assert_probe(
        &entries,
        "settings/network/follows/stale",
        gpui::Role::Label,
        "Couldn't refresh — showing the last answer.",
    );
    assert_probe(
        &entries,
        "settings/network/follows/stale-retry",
        gpui::Role::Button,
        "Retry",
    );
    assert!(!names(&entries).contains(&"settings/network/follows/retry".to_string()));
    cx.update(|cx| eidola_gui::i18n::apply("fr", cx));
    assert_probe(
        &fresh_entries(cx, window),
        "settings/network/follows/stale",
        gpui::Role::Label,
        "Actualisation impossible — la dernière réponse est affichée.",
    );
    cx.update(|cx| eidola_gui::i18n::apply("en", cx));

    // A read that answers clears both.
    cx.update(|cx| {
        stores.backends.update(cx, |s, cx| {
            s.set_state_for_test(Loadable::loaded(network_backends_fixture()));
            cx.notify();
        })
    });
    let entries = fresh_entries(cx, window);
    for gone in [
        "settings/network/follows/retry",
        "settings/network/follows/stale",
        "settings/network/follows/loading",
    ] {
        assert!(!names(&entries).contains(&gone.to_string()), "{gone}");
    }
    assert!(names(&entries).contains(&"settings/network/follows/0".to_string()));
}

/// REGRESSION GATE: **each refusal stands under its own control, in the
/// reader's language, and follows a locale change without being emitted
/// again.** The store holds typed values (an `AppError`, or the pane's own
/// refusal of what was typed); the words are chosen at render.
#[gpui::test]
fn network_refusals_stand_under_their_own_controls_in_the_readers_language(
    cx: &mut TestAppContext,
) {
    use eidola_app_core::error::AppError;
    use eidola_app_core::{BackendTransport, SocksFailure, TorState};
    use eidola_gui::network_settings::NetworkSettingsView;
    use eidola_gui::stores::network::{InputRefusal, NetworkOp};

    let _guard = probes_on();
    let stores = network_stores(
        cx,
        BackendTransport::Socks5h,
        vec![socks_row("10.8.0.1", None, false)],
        TorState::Off,
    );
    let (window, _view) = open_view(cx, |window, cx| {
        cx.new(|cx| NetworkSettingsView::new(stores.clone(), window, cx))
    });
    let endpoint = eidola_app_core::SocksEndpoint {
        host: "10.8.0.1".into(),
        port: 1080,
    };
    cx.update(|cx| {
        stores.network.update(cx, |s, cx| {
            s.set_op_error_for_test(
                NetworkOp::Default,
                AppError::TransportUnsupported {
                    transport: BackendTransport::Tor,
                },
                cx,
            );
            s.set_op_error_for_test(
                NetworkOp::RemoveProxy(endpoint.clone()),
                AppError::Socks {
                    failure: SocksFailure::EmptyPool,
                },
                cx,
            );
            s.refuse(
                NetworkOp::AddProxy,
                InputRefusal::NotAProxyAddress {
                    value: "nope".into(),
                },
                cx,
            );
        })
    });

    let label = |cx: &mut TestAppContext, name: &str| {
        let entries = fresh_entries(cx, window);
        let (_, entry) = entries
            .iter()
            .find(|(n, _)| n == name)
            .unwrap_or_else(|| panic!("{name} painted"));
        assert_eq!(entry.role, gpui::Role::Alert, "{name}");
        entry.label.to_string()
    };
    assert_eq!(
        label(cx, "settings/network/default/error"),
        "Default: This build of Eidola can't send requests over Tor."
    );
    assert_eq!(
        label(cx, "settings/network/socks/add/error"),
        "Add a proxy: nope isn't a proxy address. Write it as host:port."
    );
    assert!(
        label(cx, "settings/network/socks/0/error").starts_with(
            "10.8.0.1:1080: The SOCKS proxy couldn't carry this request: there are no proxies in the pool"
        )
    );

    // **Under its control**: each band sits beneath the control it is about.
    let entries = fresh_entries(cx, window);
    let y = |name: &str| {
        entries
            .iter()
            .find(|(n, _)| n == name)
            .unwrap_or_else(|| panic!("{name} painted"))
            .1
            .bounds
            .origin
            .y
    };
    assert!(y("settings/network/default/socks5h") < y("settings/network/default/error"));
    assert!(y("settings/network/default/error") < y("settings/network/follows/0"));
    assert!(y("settings/network/socks/0/remove") < y("settings/network/socks/0/error"));
    assert!(y("settings/network/socks/add") < y("settings/network/socks/add/error"));
    assert!(y("settings/network/socks/add/error") < y("settings/network/mullvad"));

    // The reader's language, with nothing emitted again.
    cx.update(|cx| eidola_gui::i18n::apply("fr", cx));
    assert_eq!(
        label(cx, "settings/network/default/error"),
        "Par défaut\u{a0}: Cette version d’Eidola ne peut pas envoyer de requêtes par Tor."
    );
    assert_eq!(
        label(cx, "settings/network/socks/add/error"),
        "Ajouter un proxy\u{a0}: nope n’est pas l’adresse d’un proxy. Écrivez-la sous la forme hôte:port."
    );
    cx.update(|cx| eidola_gui::i18n::apply("zh-Hans", cx));
    assert_eq!(
        label(cx, "settings/network/default/error"),
        "默认：这个版本的 Eidola 无法经由 Tor 网络发送请求。"
    );
    cx.update(|cx| eidola_gui::i18n::apply("en", cx));

    // Dismissing one leaves the others standing.
    click_probe(cx, window, "settings/network/default/error/dismiss");
    let entries = fresh_entries(cx, window);
    let names: Vec<&String> = entries.iter().map(|(n, _)| n).collect();
    assert!(!names.iter().any(|n| *n == "settings/network/default/error"));
    assert!(
        names
            .iter()
            .any(|n| *n == "settings/network/socks/add/error")
    );
    assert!(names.iter().any(|n| *n == "settings/network/socks/0/error"));
}

/// **What could not be sent is refused where it was typed, and the fields
/// keep it.** An address that is not `host:port` and half a credential each
/// stand in the band under the form; nothing reaches the pool.
#[gpui::test]
fn the_add_form_refuses_what_could_not_be_sent_and_keeps_it(cx: &mut TestAppContext) {
    use eidola_app_core::{BackendTransport, TorState};
    use eidola_gui::network_settings::NetworkSettingsView;

    let _guard = probes_on();
    let stores = network_stores(cx, BackendTransport::Direct, Vec::new(), TorState::Off);
    let (window, view) = open_view(cx, |window, cx| {
        cx.new(|cx| NetworkSettingsView::new(stores.clone(), window, cx))
    });
    for (address, username, password, message) in [
        (
            "nope",
            "",
            "",
            "Add a proxy: nope isn't a proxy address. Write it as host:port.",
        ),
        (
            "10.8.0.1:1080",
            "reader",
            "",
            "Add a proxy: Give both a username and a password, or neither.",
        ),
    ] {
        cx.update_window(window, |_, window, cx| {
            view.update(cx, |v, cx| {
                v.fill_add_form_for_test(address, username, password, window, cx)
            })
        })
        .unwrap();
        click_probe(cx, window, "settings/network/socks/add");
        let entries = fresh_entries(cx, window);
        assert_probe(
            &entries,
            "settings/network/socks/add/error",
            gpui::Role::Alert,
            message,
        );
        assert_eq!(
            cx.update(|cx| view.read(cx).add_form_for_test(cx)),
            (address.to_string(), username.to_string(), String::new()),
            "the fields keep what was typed"
        );
        assert!(
            cx.update(|cx| stores
                .network
                .read(cx)
                .pool()
                .value()
                .unwrap()
                .proxies
                .is_empty()),
            "nothing reached the pool"
        );
    }

    // An address that is one goes, the band with it, and the form clears.
    cx.update_window(window, |_, window, cx| {
        view.update(cx, |v, cx| {
            v.fill_add_form_for_test("10.8.0.1:1080", "reader", "hunter2", window, cx)
        })
    })
    .unwrap();
    click_probe(cx, window, "settings/network/socks/add");
    let entries = fresh_entries(cx, window);
    assert!(
        !entries
            .iter()
            .any(|(n, _)| n == "settings/network/socks/add/error")
    );
    assert_probe_value(
        &entries,
        "settings/network/socks/0",
        gpui::Role::ListItem,
        "10.8.0.1:1080 · username reader",
        "10.8.0.1:1080 · username reader",
    );
    assert_eq!(
        cx.update(|cx| view.read(cx).add_form_for_test(cx)),
        (String::new(), String::new(), String::new()),
        "nothing of the credential is kept once it is handed over"
    );
}

/// **An empty pool is a warning only while something uses it**, and Mullvad's
/// list is summarised rather than listed — a provider's list can run to
/// hundreds of rows, and only the hand-entered ones carry a verb.
#[gpui::test]
fn the_pool_warns_when_empty_and_in_use_and_summarises_mullvads_list(cx: &mut TestAppContext) {
    use eidola_app_core::{BackendTransport, SocksPreset, SocksProvider, TorState};
    use eidola_gui::network_settings::NetworkSettingsView;

    let _guard = probes_on();
    let stores = network_stores(cx, BackendTransport::Socks5h, Vec::new(), TorState::Off);
    let (window, _view) = open_view(cx, |window, cx| {
        cx.new(|cx| NetworkSettingsView::new(stores.clone(), window, cx))
    });
    let entries = fresh_entries(cx, window);
    assert_probe(
        &entries,
        "settings/network/socks/empty-warning",
        gpui::Role::Alert,
        "SOCKS proxies are chosen, but the pool is empty: every request that uses them fails until you add a proxy.",
    );

    let now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_millis() as i64;
    cx.update(|cx| {
        stores.network.update(cx, |s, cx| {
            s.land_pool_read_for_test(
                Ok(eidola_app_core::SocksPoolInfo {
                    proxies: vec![
                        socks_row("a.relays.mullvad.net", None, true),
                        socks_row("b.relays.mullvad.net", None, true),
                        socks_row("10.8.0.1", None, false),
                    ],
                    preset: Some(SocksPreset {
                        provider: SocksProvider::Mullvad,
                        countries: vec!["se".into()],
                    }),
                    refreshed_at: Some(now - 3 * 3_600_000),
                }),
                cx,
            )
        })
    });
    let entries = fresh_entries(cx, window);
    let names: Vec<&String> = entries.iter().map(|(n, _)| n).collect();
    assert!(
        !names
            .iter()
            .any(|n| *n == "settings/network/socks/empty-warning")
    );
    assert!(
        names
            .iter()
            .any(|n| *n == "settings/network/socks/0/remove")
    );
    assert!(
        !names.iter().any(|n| *n == "settings/network/socks/1"),
        "the list's rows are not listed one by one: {names:?}"
    );
    assert_probe_value(
        &entries,
        "settings/network/mullvad/status",
        gpui::Role::Label,
        "2 proxies from Mullvad's list. Fetched 3 hours ago.",
        "2 proxies from Mullvad's list. Fetched 3 hours ago.",
    );
    assert_probe(
        &entries,
        "settings/network/mullvad/refresh",
        gpui::Role::Button,
        "Fetch Mullvad's server list again",
    );
}

/// **Each backend whose transport can be chosen carries the choice in its
/// detail in Settings ▸ Backends, says what it resolves to, and keeps its
/// refusal under its own row — in the reader's language, with the rest of
/// that page.** The on-device engine carries no choice at all.
#[gpui::test]
fn each_backend_offers_its_own_transport_and_its_refusal_stands_under_it(cx: &mut TestAppContext) {
    use eidola_app_core::error::AppError;
    use eidola_app_core::{BackendTransport, TorState, TransportTargetRefusal};
    use eidola_gui::backends_settings::BackendsSettingsView;

    let _guard = probes_on();
    let stores = network_stores(cx, BackendTransport::Tor, Vec::new(), TorState::NotStarted);
    let (window, view) = open_view(cx, |window, cx| {
        cx.new(|cx| BackendsSettingsView::new(stores.clone(), window, cx))
    });
    view.update(cx, |v, cx| v.open_backend("eidola", cx));
    let entries = fresh_entries(cx, window);
    assert_probe(
        &entries,
        "settings/backends/eidola/transport/default",
        gpui::Role::Button,
        "Use the default transport, now Tor, for Eidola",
    );
    assert_probe(
        &entries,
        "settings/backends/eidola/transport/socks5h",
        gpui::Role::Button,
        "Reach Eidola through your SOCKS proxies",
    );
    assert_probe_value(
        &entries,
        "settings/backends/eidola/transport/resolves",
        gpui::Role::Label,
        "Requests to Eidola go over Tor.",
        "Requests to Eidola go over Tor.",
    );

    // The local detail offers none.
    view.update(cx, |v, cx| v.open_backend("local", cx));
    let names = fresh_names(cx, window);
    assert!(
        !names
            .iter()
            .any(|n| n.starts_with("settings/backends/local/transport")),
        "an on-device engine offers no transport"
    );

    view.update(cx, |v, cx| v.open_backend("my-server", cx));
    cx.update(|cx| {
        stores.backends.update(cx, |s, cx| {
            s.set_transport_error_for_test(
                "my-server",
                AppError::TransportTargetRefused {
                    transport: BackendTransport::Tor,
                    refusal: TransportTargetRefusal::LocalHost,
                },
                cx,
            )
        })
    });
    cx.update(|cx| eidola_gui::i18n::apply("fr", cx));
    let entries = fresh_entries(cx, window);
    let band = entries
        .iter()
        .find(|(n, _)| n == "settings/backends/my-server/transport/error")
        .expect("the refusal stands under its row");
    assert_eq!(band.1.role, gpui::Role::Alert);
    let label = band.1.label.to_string();
    assert!(
        label.starts_with("My server · Réseau\u{a0}: ") && !label.contains("Requests can't"),
        "the refusal speaks the reader's language: {label:?}"
    );
    let y = |name: &str| {
        entries
            .iter()
            .find(|(n, _)| n == name)
            .unwrap_or_else(|| panic!("{name} painted"))
            .1
            .bounds
            .origin
            .y
    };
    assert!(
        y("settings/backends/my-server/transport/resolves")
            < y("settings/backends/my-server/transport/error")
    );
    cx.update(|cx| eidola_gui::i18n::apply("en", cx));

    // A press moves the row's own setting.
    click_probe(cx, window, "settings/backends/my-server/transport/default");
    let row = cx.update(|cx| stores.backends.read(cx).get("my-server").cloned().unwrap());
    assert_eq!(row.transport, eidola_app_core::TransportSetting::Default);
    assert_eq!(row.resolved_transport, BackendTransport::Tor);
    assert!(
        cx.update(|cx| stores
            .backends
            .read(cx)
            .transport_error("my-server")
            .is_none()),
        "a new choice clears the row's standing refusal"
    );
}

// ---------------------------------------------------------------------------
// A direct engine: the reader's own Eidola inference node
// ---------------------------------------------------------------------------

/// A direct engine's registry row.
fn engine_row(id: &str, url: &str) -> eidola_app_core::BackendInfo {
    eidola_app_core::BackendInfo {
        id: id.into(),
        kind: eidola_app_core::BackendKind::Eidola,
        role: Some(eidola_app_core::EidolaRole::Engine),
        display_name: id.into(),
        enabled: true,
        base_url: Some(url.into()),
        has_api_key: false,
        model_overrides: None,
        transport: eidola_app_core::TransportSetting::Default,
        resolved_transport: eidola_app_core::BackendTransport::Direct,
        created_at: 5,
    }
}

/// The weights hash of the compiled catalog row a tag names.
fn catalog_sha(tag: &str) -> &'static str {
    eidola_app_core::model_catalog::CATALOG
        .iter()
        .find(|r| r.tags.contains(&tag))
        .map(|r| r.sha256)
        .expect("the catalog names the tag")
}

fn engine_pin(m: &str, h: &str, weights: Option<&str>) -> eidola_app_core::EnginePinInfo {
    eidola_app_core::EnginePinInfo {
        measurement: eidola_app_core::LaunchIdentity::SevSnp {
            measurement: m.repeat(96 / m.len()),
            host_data: h.repeat(64 / h.len()),
            guest_policy: "0x30133".into(),
        },
        expected_gpus: None,
        pin_json: format!("{{\"pin\":\"{m}\"}}"),
        weights_sha256: weights.map(str::to_string),
    }
}

/// An engine's trust bundle: this build's two pins, or one of the reader's
/// own (and a custom root CA) in their place.
fn engine_trust_fixture(has_token: bool, own: bool) -> eidola_app_core::EngineTrust {
    let compiled = vec![
        engine_pin("a1b2c3", "d4e5f6", Some(catalog_sha("qwen3.5-2b"))),
        engine_pin("0f1e2d", "3c4b5a", Some(catalog_sha("qwen3.8-27b"))),
    ];
    eidola_app_core::EngineTrust {
        base_url: "https://node.lan:8443".into(),
        has_token,
        trusted_pins: if own {
            vec![engine_pin("77aa55", "cc33ee", None)]
        } else {
            compiled.clone()
        },
        pins_are_override: own,
        compiled_pins: compiled,
        has_hardware_root_ca: own,
        hardware_root_ca_pem: own.then(|| "-----BEGIN CERTIFICATE-----".into()),
        has_hardware_intermediate_ca: false,
        hardware_intermediate_ca_pem: None,
    }
}

fn engine_model(id: &str) -> ModelInfo {
    ModelInfo {
        id: format!("qwen3.5-2b@{id}"),
        sha256: Some(catalog_sha("qwen3.5-2b").into()),
        tags: vec!["qwen3.5-2b".into()],
        context_length: 32_768,
        max_output_tokens: Some(8_192),
        output_budget_class: None,
        capabilities: ModelCapabilities::default(),
        prompt_tiers: Vec::new(),
        prompt_credits_per_token: 0.0,
        completion_credits_per_token: 0.0,
        request_credits: None,
        availability: eidola_app_core::ModelAvailability::Available,
        architecture: None,
    }
}

/// Stub stores with the Backends fixture plus engines at `engines`, each
/// with the bundle `trust` and nothing checked yet.
fn engine_stores(
    cx: &mut TestAppContext,
    engines: &[(&str, &str)],
    trust: eidola_app_core::EngineTrust,
) -> Stores {
    let mut list = backends_fixture();
    for (id, url) in engines {
        list.push(engine_row(id, url));
    }
    let stores = stub_stores(cx, |s| {
        s.config_state = Some(probe_config_state());
        s.backends = list.clone();
        s.templates = probe_templates();
        s.participants = Some(probe_participants());
    });
    stores.config.update(cx, |c, _| {
        for (id, _) in engines {
            c.set_engine_trust_for_test(id, Some(trust.clone()));
        }
    });
    stores
        .models
        .update(cx, |m, cx| m.reconcile_for_test(list, cx));
    stores
}

/// Land a check of `id` as its completion would.
fn land_check(
    cx: &mut TestAppContext,
    stores: &Stores,
    id: &str,
    result: Result<Vec<ModelInfo>, AppError>,
) {
    stores.models.update(cx, |m, cx| {
        let generation = m
            .begin_engine_check_for_test(id, cx)
            .expect("an engine cell");
        assert!(m.land_engine_check_for_test(id, generation, result, cx));
    });
}

/// **The add flow offers an Eidola engine**: the kind, the line that says
/// what it is, a required address and a token field that is a secret to
/// assistive technology too.
#[gpui::test]
fn the_add_flow_offers_an_eidola_engine(cx: &mut TestAppContext) {
    use eidola_gui::backends_settings::{AddKind, BackendsSettingsView};

    let _guard = probes_on();
    let stores = stub_stores(cx, |s| s.backends = backends_fixture());
    let (window, view) = open_view(cx, |window, cx| {
        cx.new(|cx| BackendsSettingsView::new(stores, window, cx))
    });
    cx.update_window(window, |_, window, cx| {
        view.update(cx, |v, cx| v.begin_add(AddKind::EidolaEngine, window, cx))
    })
    .unwrap();
    let entries = fresh_entries(cx, window);
    assert_probe(
        &entries,
        "settings/backends/add/kind/engine",
        gpui::Role::Button,
        "Add a backend: Eidola engine",
    );
    assert_probe(
        &entries,
        "settings/backends/add/token",
        gpui::Role::TextInput,
        "Token",
    );
    assert_probe(
        &entries,
        "settings/backends/add/url",
        gpui::Role::TextInput,
        // One word for an engine's address, here and in its detail.
        "Address",
    );
    assert!(
        !entries
            .iter()
            .any(|(n, _)| n == "settings/backends/add/key"),
        "an engine takes a token, not an API key"
    );
    view.read_with(cx, |v, _| {
        assert_eq!(v.adding(), Some(AddKind::EidolaEngine))
    });
}

/// **An engine's row says its own kind, where it is, and what wants the
/// reader's attention** — no token, and trust overrides — in what it paints
/// and what it speaks alike.
#[gpui::test]
fn an_engines_row_says_its_kind_address_and_what_wants_attention(cx: &mut TestAppContext) {
    use eidola_gui::backends_settings::BackendsSettingsView;

    let _guard = probes_on();
    let stores = engine_stores(
        cx,
        &[("my-node", "https://node.lan:8443")],
        engine_trust_fixture(false, false),
    );
    let (window, _view) = open_view(cx, |window, cx| {
        cx.new(|cx| BackendsSettingsView::new(stores.clone(), window, cx))
    });
    let entries = fresh_entries(cx, window);
    assert_probe_value(
        &entries,
        "settings/backends/row/my-node",
        gpui::Role::Button,
        "my-node",
        "Eidola engine · https://node.lan:8443 · No token set",
    );

    stores.config.update(cx, |c, _| {
        c.set_engine_trust_for_test("my-node", Some(engine_trust_fixture(false, true)))
    });
    let entries = fresh_entries(cx, window);
    assert_probe_value(
        &entries,
        "settings/backends/row/my-node",
        gpui::Role::Button,
        "my-node",
        "Eidola engine · https://node.lan:8443 · Trust overrides active · No token set",
    );

    stores.config.update(cx, |c, _| {
        c.set_engine_trust_for_test("my-node", Some(engine_trust_fixture(true, false)))
    });
    let entries = fresh_entries(cx, window);
    assert_probe_value(
        &entries,
        "settings/backends/row/my-node",
        gpui::Role::Button,
        "my-node",
        "Eidola engine · https://node.lan:8443",
    );
}

/// **The engine detail says each row's state in a node of its own and offers
/// what that state allows**: no token and nothing checked; then this build's
/// pins replaced by one of the reader's own, which raises the danger band and
/// offers Untrust on it and Trust on each of this build's.
#[gpui::test]
fn the_engine_detail_says_each_rows_state_and_offers_its_verbs(cx: &mut TestAppContext) {
    use eidola_gui::backends_settings::BackendsSettingsView;

    let _guard = probes_on();
    let stores = engine_stores(
        cx,
        &[("my-node", "https://node.lan:8443")],
        engine_trust_fixture(false, false),
    );
    let (window, view) = open_view(cx, |window, cx| {
        cx.new(|cx| BackendsSettingsView::new(stores.clone(), window, cx))
    });
    view.update(cx, |v, cx| v.open_backend("my-node", cx));
    let entries = fresh_entries(cx, window);
    assert_probe_value(
        &entries,
        "settings/backends/engine/url/status",
        gpui::Role::Label,
        "Address: Your node's address. Every connection checks its attestation first.",
        "https://node.lan:8443",
    );
    assert_probe(
        &entries,
        "settings/backends/engine/token/status",
        gpui::Role::Label,
        "Token: Not set: nothing is sent to the engine until it is.",
    );
    assert_probe(
        &entries,
        "settings/backends/engine/token/set",
        gpui::Role::Button,
        "Set the engine's token",
    );
    assert!(
        !entries
            .iter()
            .any(|(n, _)| n == "settings/backends/engine/token/clear"),
        "no token, nothing to clear"
    );
    assert_probe(
        &entries,
        "settings/backends/engine/model/status",
        gpui::Role::Label,
        "Model: Not checked yet. Check asks the engine which model it serves; nothing is asked until you do.",
    );
    assert_probe_value(
        &entries,
        "settings/backends/engine/model/check",
        gpui::Role::Button,
        "Ask my-node which model it serves",
        "Check",
    );
    assert_probe(
        &entries,
        "settings/backends/engine/pins/status",
        gpui::Role::Label,
        "Trusted measurements: 2 measurements, built into this version of the app.",
    );
    assert!(
        entries
            .iter()
            .any(|(n, _)| n == "settings/backends/engine/pins/1/copy")
    );
    assert!(
        !entries.iter().any(|(n, _)| n.ends_with("/untrust")),
        "this build's own pins are never untrusted one by one"
    );
    assert!(
        !entries
            .iter()
            .any(|(n, _)| n == "settings/backends/engine/trust-warning"),
        "nothing overridden, no band"
    );
    // The CA rows are the gateway detail's own, under the engine's names.
    assert!(
        entries
            .iter()
            .any(|(n, _)| n == "settings/backends/engine/ca/root/status")
    );

    stores.config.update(cx, |c, _| {
        c.set_engine_trust_for_test("my-node", Some(engine_trust_fixture(true, true)))
    });
    let entries = fresh_entries(cx, window);
    assert_probe(
        &entries,
        "settings/backends/engine/trust-warning",
        gpui::Role::Alert,
        "Overridden: trusted measurements, hardware root CA. This engine is no longer checked against the measurements built into this version of the app.",
    );
    assert!(
        entries
            .iter()
            .any(|(n, _)| n == "settings/backends/engine/pins/0/untrust")
    );
    for j in 0..2 {
        assert!(
            entries
                .iter()
                .any(|(n, _)| n == &format!("settings/backends/engine/pins/build/{j}/trust")),
            "this build's pin {j} can be trusted again"
        );
    }
    assert_probe(
        &entries,
        "settings/backends/engine/pins/build/0/status",
        gpui::Role::Label,
        "a1b2c3…a1b2c3 · d4e5f6…d4e5f6: this build's — not trusted",
    );
    assert!(
        entries
            .iter()
            .any(|(n, _)| n == "settings/backends/engine/pins/revert")
    );
    assert_probe(
        &entries,
        "settings/backends/engine/token/set",
        gpui::Role::Button,
        "Replace the engine's token",
    );
    assert!(
        entries
            .iter()
            .any(|(n, _)| n == "settings/backends/engine/token/clear")
    );
}

/// **A check's answer is worded by what happened, and Try again is offered
/// only where trying again can help**: a busy engine is worth asking again; a
/// token it refused is not, until the reader changes it. The model it found
/// reads as its name and short weights hash, whole in the value. The words
/// follow the reader's language.
#[gpui::test]
fn an_engines_check_is_worded_and_retry_offered_only_when_it_helps(cx: &mut TestAppContext) {
    use eidola_app_core::EngineRefusal;
    use eidola_gui::backends_settings::BackendsSettingsView;

    let _guard = probes_on();
    let stores = engine_stores(
        cx,
        &[("my-node", "https://node.lan:8443")],
        engine_trust_fixture(true, false),
    );
    let (window, view) = open_view(cx, |window, cx| {
        cx.new(|cx| BackendsSettingsView::new(stores.clone(), window, cx))
    });
    view.update(cx, |v, cx| v.open_backend("my-node", cx));
    let refused = |refusal| AppError::EngineRefused {
        backend: "my-node".into(),
        refusal,
    };

    land_check(
        cx,
        &stores,
        "my-node",
        Err(refused(EngineRefusal::Overloaded)),
    );
    let entries = fresh_entries(cx, window);
    // An engine's failed check is its Model row's, never the failed-catalog
    // band and Retry a gateway's or server's detail carries.
    assert!(
        !entries
            .iter()
            .any(|(n, _)| n.starts_with("settings/backends/my-node/models/")),
        "no catalog Retry on an engine"
    );
    assert_probe(
        &entries,
        "settings/backends/engine/model/error",
        gpui::Role::Alert,
        "Model: The engine is busy with other requests.",
    );
    assert_probe_value(
        &entries,
        "settings/backends/engine/model/check",
        gpui::Role::Button,
        "Ask my-node which model it serves",
        "Try again",
    );

    land_check(
        cx,
        &stores,
        "my-node",
        Err(refused(EngineRefusal::Misconfigured {
            status: 401,
            error_type: "authentication_error".into(),
        })),
    );
    let entries = fresh_entries(cx, window);
    assert_probe(
        &entries,
        "settings/backends/engine/model/error",
        gpui::Role::Alert,
        "Model: The engine didn't accept the token. Replace it, then check again.",
    );
    assert_probe_value(
        &entries,
        "settings/backends/engine/model/check",
        gpui::Role::Button,
        "Ask my-node which model it serves",
        "Check again",
    );

    // Turned off between the press and the answer: nothing was asked, and
    // the words are the engine's own, not a gateway's about its account.
    land_check(
        cx,
        &stores,
        "my-node",
        Err(AppError::BackendDisabled {
            backend: "my-node".into(),
        }),
    );
    let entries = fresh_entries(cx, window);
    assert_probe(
        &entries,
        "settings/backends/engine/model/error",
        gpui::Role::Alert,
        "Model: The engine is off, so nothing was asked. Turn it on, then check again.",
    );
    assert_probe_value(
        &entries,
        "settings/backends/engine/model/check",
        gpui::Role::Button,
        "Ask my-node which model it serves",
        "Check again",
    );

    let sha = catalog_sha("qwen3.5-2b");
    land_check(
        cx,
        &stores,
        "my-node",
        Err(refused(EngineRefusal::UnboundPin { sha256: sha.into() })),
    );
    let entries = fresh_entries(cx, window);
    let (_, alert) = entries
        .iter()
        .find(|(n, _)| n == "settings/backends/engine/model/error")
        .expect("the refusal stands");
    assert!(
        alert.label.contains(&format!("sha256:{}…", &sha[..12])),
        "{}",
        alert.label
    );

    cx.update(|cx| eidola_gui::i18n::apply("fr", cx));
    let entries = fresh_entries(cx, window);
    let (_, alert) = entries
        .iter()
        .find(|(n, _)| n == "settings/backends/engine/model/error")
        .expect("the refusal stands");
    assert!(
        alert.label.contains("L’attestation du moteur"),
        "the refusal follows the locale: {}",
        alert.label
    );
    cx.update(|cx| eidola_gui::i18n::apply("en", cx));

    land_check(cx, &stores, "my-node", Ok(vec![engine_model("my-node")]));
    let entries = fresh_entries(cx, window);
    assert_probe_value(
        &entries,
        "settings/backends/engine/model/status",
        gpui::Role::Label,
        &format!(
            "Model: Qwen3.5-2B (qwen3.5-2b) · weights sha256:{}…",
            &sha[..12]
        ),
        sha,
    );
    assert!(
        !entries
            .iter()
            .any(|(n, _)| n == "settings/backends/engine/model/error")
    );
}

/// **A check lands only on the engine it asked, as that engine stood when it
/// asked.** A late answer for one engine never lands on another's detail, and
/// one for an engine whose address has since moved lands nowhere.
#[gpui::test]
fn a_late_check_never_lands_on_another_engine_or_a_moved_one(cx: &mut TestAppContext) {
    use eidola_gui::backends_settings::BackendsSettingsView;
    use eidola_gui::loadable::Loadable;

    let _guard = probes_on();
    let stores = engine_stores(
        cx,
        &[
            ("node-a", "https://a.lan:8443"),
            ("node-b", "https://b.lan:8443"),
        ],
        engine_trust_fixture(true, false),
    );
    let (window, view) = open_view(cx, |window, cx| {
        cx.new(|cx| BackendsSettingsView::new(stores.clone(), window, cx))
    });
    // A check of A is under way while the reader looks at B.
    let first = stores
        .models
        .update(cx, |m, cx| m.begin_engine_check_for_test("node-a", cx))
        .unwrap();
    view.update(cx, |v, cx| v.open_backend("node-b", cx));
    stores.models.update(cx, |m, cx| {
        assert!(m.land_engine_check_for_test("node-a", first, Ok(vec![engine_model("node-a")]), cx))
    });
    let entries = fresh_entries(cx, window);
    let (_, status) = entries
        .iter()
        .find(|(n, _)| n == "settings/backends/engine/model/status")
        .unwrap();
    assert!(
        status.label.contains("Not checked yet"),
        "B's detail shows B's cell: {}",
        status.label
    );
    stores.models.read_with(cx, |m, _| {
        assert!(matches!(m.catalog("node-b"), Loadable::NotLoaded));
        assert!(m.catalog("node-a").value().is_some());
    });

    // A check of A, then A moves before it answers: the answer is A's old
    // address's, and lands nowhere.
    let second = stores
        .models
        .update(cx, |m, cx| m.begin_engine_check_for_test("node-a", cx))
        .unwrap();
    let mut moved = stores.backends.read_with(cx, |b, _| b.list().to_vec());
    moved
        .iter_mut()
        .find(|b| b.id == "node-a")
        .unwrap()
        .base_url = Some("https://elsewhere.lan:8443".into());
    stores
        .models
        .update(cx, |m, cx| m.reconcile_for_test(moved, cx));
    stores.models.update(cx, |m, cx| {
        assert!(
            !m.land_engine_check_for_test("node-a", second, Ok(vec![engine_model("node-a")]), cx),
            "an answer about the old address does not land"
        );
        assert!(matches!(m.catalog("node-a"), Loadable::NotLoaded));
    });
}

/// **An engine's model is offered once a check found it, and not before**:
/// the picker learns it from the last check the store holds, never by asking
/// the engine itself. It is grouped "Via <engine>" like a gateway's.
#[gpui::test]
fn an_engines_model_is_offered_only_once_a_check_found_it(cx: &mut TestAppContext) {
    let _guard = probes_on();
    let stores = engine_stores(
        cx,
        &[("my-node", "https://node.lan:8443")],
        engine_trust_fixture(true, false),
    );
    let (window, view) = open_view(cx, |window, cx| {
        cx.new(|cx| TemplatesSettingsView::new(stores.clone(), window, cx))
    });
    cx.update_window(window, |_, window, cx| {
        view.update(cx, |v, cx| v.begin_edit("tmpl-research", window, cx));
    })
    .unwrap();
    view.update(cx, |v, cx| v.toggle_router_picker(cx));
    let labels = |cx: &mut TestAppContext| -> Vec<String> {
        fresh_entries(cx, window)
            .iter()
            .filter(|(n, _)| n.starts_with("settings/templates/editor/router/option/"))
            .map(|(_, e)| e.label.to_string())
            .collect()
    };
    let before = labels(cx);
    assert!(
        !before.iter().any(|l| l.contains("my-node")),
        "nothing checked, nothing offered: {before:?}"
    );
    land_check(cx, &stores, "my-node", Ok(vec![engine_model("my-node")]));
    let after = labels(cx);
    assert!(
        after.contains(&"qwen3.5-2b@my-node · Via my-node".to_string()),
        "{after:?}"
    );
}

/// **An engine is never offered as an account or a wallet**: with two
/// gateways and an engine, the Account and Wallet panes choose between the
/// gateways alone.
#[gpui::test]
fn an_engine_is_never_offered_as_an_account_or_a_wallet(cx: &mut TestAppContext) {
    use eidola_gui::account::AccountView;
    use eidola_gui::wallet::WalletView;

    let _guard = probes_on();
    let mut list = gateways_fixture();
    list.push(engine_row("my-node", "https://node.lan:8443"));
    let stores = stub_stores(cx, |s| {
        s.config_state = Some(probe_config_state());
        s.backends = list;
    });
    let (window, _view) = open_view(cx, |window, cx| {
        cx.new(|cx| AccountView::new(stores.clone(), window, cx))
    });
    let names = fresh_names(cx, window);
    assert!(
        names.contains(&"settings/account/gateway/staging".to_string()),
        "{names:?}"
    );
    assert!(
        !names.iter().any(|n| n.contains("my-node")),
        "an engine holds no account: {names:?}"
    );
    let (window, _view) = open_view(cx, |window, cx| {
        cx.new(|cx| WalletView::new(stores.clone(), window, cx))
    });
    let names = fresh_names(cx, window);
    assert!(
        names.contains(&"settings/wallet/gateway/staging".to_string()),
        "{names:?}"
    );
    assert!(
        !names.iter().any(|n| n.contains("my-node")),
        "an engine holds no wallet: {names:?}"
    );
}

/// **The Network and Proxy panes name an engine as the reader's own**, so it
/// is not taken for a gateway beside them.
#[gpui::test]
fn the_network_and_proxy_panes_name_an_engine_as_yours(cx: &mut TestAppContext) {
    use eidola_gui::network_settings::NetworkSettingsView;
    use eidola_gui::proxy_settings::ProxySettingsView;

    let _guard = probes_on();
    let mut list = network_backends_fixture();
    list.push(engine_row("my-node", "https://node.lan:8443"));
    let stores = stub_stores(cx, |s| {
        s.config_state = Some(probe_config_state());
        s.backends = list;
        s.transport_default = Some(eidola_app_core::BackendTransport::Direct);
        s.proxy_settings = Some(proxy_settings_fixture(true, "127.0.0.1"));
    });
    let (window, _view) = open_view(cx, |window, cx| {
        cx.new(|cx| NetworkSettingsView::new(stores.clone(), window, cx))
    });
    let entries = fresh_entries(cx, window);
    assert!(
        entries
            .iter()
            .any(|(n, e)| n.starts_with("settings/network/follows/")
                && e.label
                    .starts_with("my-node (your engine) follows the default")),
        "{:?}",
        entries
            .iter()
            .map(|(_, e)| e.label.to_string())
            .collect::<Vec<_>>()
    );
    let (window, _view) = open_view(cx, |window, cx| {
        cx.new(|cx| ProxySettingsView::new(stores.clone(), window, cx))
    });
    let entries = fresh_entries(cx, window);
    assert_probe(
        &entries,
        "settings/proxy/backends/my-node",
        gpui::Role::Switch,
        "Offer my-node (your engine) through the proxy",
    );
}
