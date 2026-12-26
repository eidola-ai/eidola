//! Windows that come back: after ⌘Q's retirement to the background, and after
//! the process itself has gone.

#[path = "support/backing.rs"]
mod backing;
use backing::Backing;

use std::sync::Arc;
use std::time::Duration;

use eidola_app_core::AppCore;
use eidola_app_core::open_windows::{OpenWindow, WindowContent, WindowFrame, WindowState};
use eidola_gui::actions::{NewSpace, OpenLibrary, OpenRecord, OpenSettings};
use eidola_gui::open_windows::{listed_for_test, set_aside};
use eidola_gui::stores::Stores;
use gpui::{Action, AnyWindowHandle, AppContext, TestAppContext};

struct Scene {
    stores: Stores,
    core: Arc<AppCore>,
    backing: Backing,
}

fn scene(cx: &mut TestAppContext) -> Scene {
    cx.executor().allow_parking();
    let _ = rustls::crypto::CryptoProvider::install_default(eidola_tls::provider());
    let dir = tempfile::tempdir().unwrap();
    let core =
        Arc::new(AppCore::new(dir.path().to_path_buf(), dir.path().join("data")).expect("core"));
    let stores = cx.update(|cx| {
        cx.set_quit_mode(gpui::QuitMode::Explicit);
        gpui_component::init(cx);
        eidola_gui::theme::install(cx);
        gpui_markdown_editor::init(cx);
        Stores::for_test(core.clone(), cx)
    });
    let backing = Backing::with_app(core.clone(), dir, cx);
    Scene {
        stores,
        core,
        backing,
    }
}

impl Scene {
    fn install(&self, saved: Vec<OpenWindow>, cx: &mut TestAppContext) {
        cx.update(|cx| eidola_gui::install_windows_for_test(&self.stores, saved, cx));
    }

    fn space_exists(&self, id: &str) -> bool {
        self.core
            .runtime()
            .block_on(self.core.list_spaces(true))
            .unwrap()
            .iter()
            .any(|s| s.id == id)
    }

    fn saved(&self) -> Vec<OpenWindow> {
        self.core
            .runtime()
            .block_on(self.core.open_windows())
            .unwrap()
    }

    fn drafts(&self, id: &str) -> Vec<String> {
        self.core
            .runtime()
            .block_on(self.core.space_drafts(id.into()))
            .unwrap()
            .into_iter()
            .map(|d| d.body)
            .collect()
    }
}

fn wait_until(
    cx: &mut TestAppContext,
    what: &str,
    mut pred: impl FnMut(&mut TestAppContext) -> bool,
) {
    for _ in 0..400 {
        cx.run_until_parked();
        if pred(cx) {
            return;
        }
        std::thread::sleep(Duration::from_millis(25));
    }
    panic!("timed out waiting until {what}");
}

fn dispatch(cx: &mut TestAppContext, action: impl Action) {
    cx.update(|cx| cx.dispatch_action(&action));
    cx.run_until_parked();
}

fn on_screen(cx: &mut TestAppContext) -> Vec<OpenWindow> {
    cx.update(|cx| listed_for_test(cx).0)
}

fn contents(windows: &[OpenWindow]) -> Vec<WindowContent> {
    windows.iter().map(|w| w.kind.clone()).collect()
}

fn space_of(window: &OpenWindow) -> String {
    match &window.kind {
        WindowContent::Space(id) => id.clone(),
        other => panic!("not a space window: {other:?}"),
    }
}

fn front(cx: &mut TestAppContext) -> AnyWindowHandle {
    cx.update(|cx| *cx.windows().last().expect("a window"))
}

/// ⌘Q behind a status item, as `status_item::quit_or_retire` carries it out.
fn go_away(cx: &mut gpui::App) {
    eidola_gui::abandon_window_opens(cx);
    set_aside(cx);
    eidola_gui::lifecycle::close_all_windows(cx);
}

fn retire(cx: &mut TestAppContext) {
    cx.update(go_away);
    cx.run_until_parked();
    assert!(cx.update(|cx| cx.windows().is_empty()));
}

/// A window the last run left, `x` from the display's left edge.
fn saved_at(kind: WindowContent, x: f64) -> OpenWindow {
    OpenWindow {
        kind,
        display: None,
        frame: WindowFrame {
            x,
            y: 40.,
            width: 640.,
            height: 480.,
        },
        state: WindowState::Windowed,
        active_draft_id: None,
        inspector_open: false,
    }
}

/// Run the app's tasks one at a time until `pred` holds.
fn step_until(
    cx: &mut TestAppContext,
    what: &str,
    mut pred: impl FnMut(&mut TestAppContext) -> bool,
) {
    while !pred(cx) {
        assert!(cx.executor().tick(), "ran out of work before {what}");
    }
}

fn record_section(cx: &mut TestAppContext) -> eidola_gui::record::RecordSection {
    let view = cx
        .update(eidola_gui::record_view_for_test)
        .expect("the Record is open");
    view.read_with(cx, |view, _| view.section())
}

/// ⌘N, some typing, ⌘Q, and back in: the same space — which nobody has posted
/// in — with the same draft, still being written. Closing that window is then
/// the person's own act, and discards both.
#[gpui::test]
fn coming_back_from_the_background_reopens_an_unposted_draft(cx: &mut TestAppContext) {
    let scene = scene(cx);
    scene.install(Vec::new(), cx);
    dispatch(cx, NewSpace);
    let space = space_of(&on_screen(cx)[0]);
    wait_until(cx, "the space's row commits", |_| {
        scene.space_exists(&space)
    });
    let window = front(cx);
    cx.simulate_input(window, "The tide");
    cx.run_until_parked();
    let draft = on_screen(cx)[0].active_draft_id.clone();
    assert!(draft.is_some(), "the window is writing a shared draft");

    retire(cx);
    scene.backing.settle();
    assert!(scene.space_exists(&space), "going away is not closing it");
    assert_eq!(scene.drafts(&space), ["The tide"]);

    cx.update(eidola_gui::reactivate_app);
    wait_until(cx, "the window is back on its draft", |cx| {
        let open = on_screen(cx);
        open.len() == 1 && open[0].active_draft_id == draft
    });
    assert_eq!(space_of(&on_screen(cx)[0]), space);
    // Once the space has been read, the keyboard is back in it.
    scene.backing.settle();
    let window = front(cx);
    cx.simulate_input(window, " is late");
    cx.executor().advance_clock(Duration::from_secs(1));
    wait_until(cx, "it goes on being saved", |_| {
        scene.drafts(&space)[0].contains("is late")
    });

    cx.update_window(window, |_, window, _| window.remove_window())
        .unwrap();
    wait_until(cx, "closing it discards the space", |_| {
        !scene.space_exists(&space)
    });
    assert!(on_screen(cx).is_empty());
}

/// Any door back in brings the windows with it, in their order, and the window
/// asked for is the one among them rather than a second.
#[gpui::test]
fn every_door_back_in_reopens_the_windows_once(cx: &mut TestAppContext) {
    let scene = scene(cx);
    scene.install(Vec::new(), cx);
    dispatch(cx, OpenLibrary);
    dispatch(cx, NewSpace);
    dispatch(cx, OpenSettings);
    let before = contents(&on_screen(cx));
    assert_eq!(before[0], WindowContent::Settings, "frontmost first");
    assert_eq!(before.len(), 3);

    retire(cx);
    cx.update(eidola_gui::reactivate_app);
    cx.run_until_parked();
    assert_eq!(contents(&on_screen(cx)), before);

    retire(cx);
    dispatch(cx, NewSpace);
    let all = contents(&on_screen(cx));
    assert_eq!(all.len(), 4, "the new space beside the old windows");
    assert!(
        matches!(&all[0], WindowContent::Space(_)) && !before.contains(&all[0]),
        "and in front of them: {all:?}"
    );

    retire(cx);
    dispatch(cx, OpenLibrary);
    let mut after = contents(&on_screen(cx));
    assert_eq!(after.len(), 4, "no second Library: {after:?}");
    after.sort_by_key(|k| format!("{k:?}"));
    let mut same = all;
    same.sort_by_key(|k| format!("{k:?}"));
    assert_eq!(after, same);
}

/// A quit saves the list and the drafts, and discards nothing.
#[gpui::test]
fn a_quit_leaves_its_windows_to_the_next_launch(cx: &mut TestAppContext) {
    let scene = scene(cx);
    scene.install(Vec::new(), cx);
    cx.update(|cx| {
        let bridge = eidola_gui::stores::install_bus_bridge(&scene.stores, cx);
        eidola_gui::lifecycle::install_shutdown(&scene.stores, bridge, || {}, cx);
    });
    let mut backing = scene.backing;
    backing.excuse_ownerless_tasks(1);
    let scene = Scene { backing, ..scene };
    dispatch(cx, NewSpace);
    let space = space_of(&on_screen(cx)[0]);
    wait_until(cx, "the space's row commits", |_| {
        scene.space_exists(&space)
    });
    let window = front(cx);
    cx.simulate_input(window, "Half a tho");
    cx.run_until_parked();

    cx.update(|cx| cx.shutdown());
    let listed = || {
        let saved = scene.saved();
        saved.len() == 1 && space_of(&saved[0]) == space && saved[0].active_draft_id.is_some()
    };
    for _ in 0..200 {
        if listed() && scene.drafts(&space) == ["Half a tho"] {
            break;
        }
        std::thread::sleep(Duration::from_millis(10));
    }
    assert!(listed(), "{:?}", scene.saved());
    assert_eq!(scene.drafts(&space), ["Half a tho"]);
    assert!(scene.space_exists(&space));
}

/// The list is saved as it changes, so a crash loses nothing either — and a
/// window the person closes is not reopened.
#[gpui::test]
fn the_list_is_saved_as_windows_open_and_close(cx: &mut TestAppContext) {
    let scene = scene(cx);
    scene.install(Vec::new(), cx);
    dispatch(cx, OpenLibrary);
    let library = front(cx);
    dispatch(cx, OpenSettings);
    let saved_is = |cx: &mut TestAppContext, what: &str, expected: &[WindowContent]| {
        cx.executor().advance_clock(Duration::from_secs(1));
        wait_until(cx, what, |_| contents(&scene.saved()) == expected);
    };
    saved_is(
        cx,
        "both are listed",
        &[WindowContent::Settings, WindowContent::Library],
    );
    cx.update_window(library, |_, window, _| window.remove_window())
        .unwrap();
    saved_is(cx, "the closed one is not", &[WindowContent::Settings]);
}

/// A process that shows no window keeps the list for the next that does.
#[gpui::test]
fn a_launch_with_no_window_keeps_the_list(cx: &mut TestAppContext) {
    let scene = scene(cx);
    let library = OpenWindow {
        kind: WindowContent::Library,
        display: None,
        frame: WindowFrame {
            x: 40.,
            y: 60.,
            width: 520.,
            height: 620.,
        },
        state: WindowState::Windowed,
        active_draft_id: None,
        inspector_open: false,
    };
    scene
        .core
        .runtime()
        .block_on(scene.core.save_open_windows(vec![library.clone()], 1))
        .unwrap();
    scene.install(scene.saved(), cx);
    cx.executor().advance_clock(Duration::from_secs(5));
    scene.backing.settle();
    assert!(cx.update(|cx| cx.windows().is_empty()));
    assert_eq!(scene.saved(), std::slice::from_ref(&library));

    // Asked for a window, it comes back where it was.
    cx.update(eidola_gui::reactivate_app);
    cx.run_until_parked();
    let open = on_screen(cx);
    assert_eq!(contents(&open), [WindowContent::Library]);
    assert_eq!(open[0].frame, library.frame);
}

/// Restarting into an update ends this process, so it waits for the saves and
/// does not go ahead without them.
#[gpui::test]
fn an_update_does_not_restart_over_a_failed_save(cx: &mut TestAppContext) {
    use eidola_app_core::error::AppError;
    use eidola_app_core::updates::InstallStatus;
    use eidola_gui_common::host::HostServices;

    let scene = scene(cx);
    scene.install(Vec::new(), cx);
    dispatch(cx, OpenLibrary);
    cx.update(|cx| {
        let mut host = cx.global::<HostServices>().clone();
        host.save_all = std::rc::Rc::new(|_| {
            Box::pin(async {
                Err(AppError::Internal {
                    message: "disk full".into(),
                })
            })
        });
        cx.set_global(host);
        scene
            .stores
            .update
            .update(cx, |update, cx| update.installed_for_test(cx));
    });
    cx.run_until_parked();
    cx.update(|cx| {
        match scene.stores.update.read(cx).install_status() {
            InstallStatus::Failed { message, .. } => assert!(message.contains("disk full")),
            other => panic!("the failure is not shown: {other:?}"),
        }
        assert_eq!(cx.windows().len(), 1, "still running, still on screen");
    });
}

/// What a reopened window is about to take up counts as taken up: going away
/// again before its space has been read forgets nothing.
#[gpui::test]
fn going_away_again_at_once_keeps_the_draft_being_written(cx: &mut TestAppContext) {
    let scene = scene(cx);
    scene.install(Vec::new(), cx);
    dispatch(cx, NewSpace);
    let window = front(cx);
    cx.simulate_input(window, "The tide");
    cx.run_until_parked();
    let draft = on_screen(cx)[0].active_draft_id.clone();
    assert!(draft.is_some());
    retire(cx);
    let aside = cx.update(|cx| {
        eidola_gui::reactivate_app(cx);
        set_aside(cx);
        listed_for_test(cx).1
    });
    assert_eq!(aside.len(), 1);
    assert_eq!(aside[0].active_draft_id, draft);
}

/// The command line can archive a space while the app has no window — even one
/// whose window the stored list has yet to hear of.
#[gpui::test]
fn a_space_archived_in_the_background_is_not_reopened(cx: &mut TestAppContext) {
    let scene = scene(cx);
    scene.install(Vec::new(), cx);
    dispatch(cx, OpenLibrary);
    dispatch(cx, NewSpace);
    let space = space_of(&on_screen(cx)[0]);
    wait_until(cx, "the space's row commits", |_| {
        scene.space_exists(&space)
    });
    retire(cx);
    assert!(scene.saved().is_empty(), "the list is not stored yet");
    scene
        .core
        .runtime()
        .block_on(scene.core.archive_space(space))
        .unwrap();
    cx.update(eidola_gui::reactivate_app);
    cx.run_until_parked();
    assert_eq!(contents(&on_screen(cx)), [WindowContent::Library]);
}

/// A save already on its way is not a save that landed: asking again waits for
/// the answer, and one whose space had no row yet is tried until it has.
#[gpui::test]
fn saving_now_answers_for_everything_unsaved(cx: &mut TestAppContext) {
    let scene = scene(cx);
    scene.install(Vec::new(), cx);
    dispatch(cx, NewSpace);
    let space = space_of(&on_screen(cx)[0]);
    let (first, second) = cx.update(|cx| {
        (
            eidola_gui::open_windows::save_now(cx),
            eidola_gui::open_windows::save_now(cx),
        )
    });
    drop(first.expect("something to save"));
    let second = second.expect("not known to have landed");
    let saved = cx.update(|cx| cx.spawn(async move |_| second.await));
    let mut saved = Box::pin(saved);
    wait_until(cx, "the save answers", |cx| {
        cx.executor().advance_clock(Duration::from_millis(60));
        futures_ready(&mut saved).is_some_and(|r| r.is_ok())
    });
    assert_eq!(scene.saved().len(), 1);
    assert_eq!(space_of(&scene.saved()[0]), space);
}

/// Text in a space that never reaches storage is an error, so that an update
/// does not restart over it. Clearing the text leaves nothing to lose.
#[gpui::test]
fn text_whose_space_is_not_stored_is_not_called_saved(cx: &mut TestAppContext) {
    let scene = scene(cx);
    let drafts = scene.stores.drafts.clone();
    let space = "no-such-space";
    let answer = |cx: &mut TestAppContext| {
        let saving = cx
            .update(|cx| drafts.read(cx).save_all(cx))
            .expect("something to save");
        let mut saving = Box::pin(cx.update(|cx| cx.spawn(async move |_| saving.await)));
        let mut answer = None;
        wait_until(cx, "the save answers", |cx| {
            cx.executor().advance_clock(Duration::from_millis(60));
            answer = futures_ready(&mut saving);
            answer.is_some()
        });
        answer.unwrap()
    };
    let id = drafts
        .update(cx, |d, cx| {
            d.acquire(space, cx);
            d.write_for_test(space, None, "The tide", cx)
        })
        .expect("a draft");
    assert!(answer(cx).is_err());
    drafts.update(cx, |d, cx| d.write_for_test(space, Some(&id), "", cx));
    assert!(answer(cx).is_ok());
}

/// ⌘Q can come before a new space's own row does. Its text is held until there
/// is a space to save it in.
#[gpui::test]
fn a_draft_set_aside_before_its_space_is_stored_is_kept(cx: &mut TestAppContext) {
    let scene = scene(cx);
    let space = "01900000-0000-7000-8000-000000000001".to_string();
    scene.install(
        vec![OpenWindow {
            kind: WindowContent::Space(space.clone()),
            display: None,
            frame: WindowFrame {
                x: 0.,
                y: 0.,
                width: 640.,
                height: 480.,
            },
            state: WindowState::Windowed,
            active_draft_id: None,
            inspector_open: false,
        }],
        cx,
    );
    let drafts = scene.stores.drafts.clone();
    drafts.update(cx, |d, cx| {
        d.acquire(&space, cx);
        d.write_for_test(&space, None, "The tide", cx);
        d.release(&space, cx);
    });
    let pending = |cx: &mut TestAppContext| cx.update(|cx| drafts.read(cx).save_all(cx).is_some());
    for _ in 0..3 {
        cx.run_until_parked();
        cx.executor().advance_clock(Duration::from_millis(600));
        std::thread::sleep(Duration::from_millis(25));
    }
    cx.run_until_parked();
    assert!(pending(cx), "the text is still held");
    scene
        .core
        .runtime()
        .block_on(scene.core.create_space_with_id(space.clone(), None))
        .unwrap();
    wait_until(cx, "the text is saved, and let go", |cx| {
        cx.executor().advance_clock(Duration::from_millis(600));
        scene.drafts(&space) == ["The tide"] && !pending(cx)
    });
}

fn futures_ready<T: 'static>(task: &mut std::pin::Pin<Box<gpui::Task<T>>>) -> Option<T> {
    let mut cx = std::task::Context::from_waker(std::task::Waker::noop());
    match task.as_mut().poll(&mut cx) {
        std::task::Poll::Ready(value) => Some(value),
        std::task::Poll::Pending => None,
    }
}

/// Going away while windows are on their way back builds none of them, and
/// keeps every one of them for the next time.
#[gpui::test]
fn going_away_while_windows_come_back_builds_none_of_them(cx: &mut TestAppContext) {
    let scene = scene(cx);
    let saved = vec![
        saved_at(WindowContent::Settings, 300.),
        saved_at(WindowContent::Library, 0.),
    ];
    scene.install(saved.clone(), cx);
    let closed = std::rc::Rc::new(std::cell::Cell::new(0));
    let count = closed.clone();
    let _closing = cx.update(|cx| cx.on_window_closed(move |_, _| count.set(count.get() + 1)));
    cx.update(|cx| {
        eidola_gui::reactivate_app(cx);
        go_away(cx);
    });
    cx.run_until_parked();
    assert!(cx.update(|cx| cx.windows().is_empty()));
    assert_eq!(closed.get(), 0, "no window was built to be closed again");
    assert_eq!(cx.update(|cx| listed_for_test(cx).1), saved);

    cx.update(eidola_gui::reactivate_app);
    cx.run_until_parked();
    assert_eq!(contents(&on_screen(cx)), contents(&saved));
}

/// A window asked for again after going away opens, though the first ask
/// never got as far as a window.
#[gpui::test]
fn a_window_asked_for_again_after_going_away_opens(cx: &mut TestAppContext) {
    let scene = scene(cx);
    scene.install(Vec::new(), cx);
    cx.update(|cx| {
        cx.dispatch_action(&OpenSettings);
        go_away(cx);
        cx.dispatch_action(&OpenSettings);
    });
    cx.run_until_parked();
    assert_eq!(contents(&on_screen(cx)), [WindowContent::Settings]);
}

/// The window asked for comes back in front of the others coming back with
/// it, wherever it was in the stack.
#[gpui::test]
fn the_window_asked_for_comes_back_in_front(cx: &mut TestAppContext) {
    let scene = scene(cx);
    scene.install(
        vec![
            saved_at(WindowContent::Settings, 300.),
            saved_at(WindowContent::Library, 0.),
        ],
        cx,
    );
    dispatch(cx, OpenLibrary);
    assert_eq!(
        contents(&on_screen(cx)),
        [WindowContent::Library, WindowContent::Settings]
    );
}

/// Asked twice while the windows are still coming back, the app opens none of
/// its own beside them.
#[gpui::test]
fn asking_again_while_windows_come_back_opens_nothing_else(cx: &mut TestAppContext) {
    let scene = scene(cx);
    scene.install(vec![saved_at(WindowContent::Settings, 0.)], cx);
    cx.update(|cx| {
        eidola_gui::reactivate_app(cx);
        eidola_gui::reactivate_app(cx);
    });
    cx.run_until_parked();
    assert_eq!(contents(&on_screen(cx)), [WindowContent::Settings]);
}

/// Going away halfway back keeps each window as it was and where it was in
/// the stack, two windows on one space among them.
#[gpui::test]
fn going_away_halfway_back_keeps_every_window_in_its_place(cx: &mut TestAppContext) {
    let scene = scene(cx);
    let space = WindowContent::Space("01900000-0000-7000-8000-000000000002".into());
    let saved = vec![saved_at(space.clone(), 300.), saved_at(space, 0.)];
    scene.install(saved.clone(), cx);
    cx.update(eidola_gui::reactivate_app);
    step_until(cx, "the back window is built", |cx| {
        cx.update(|cx| !cx.windows().is_empty())
    });
    assert_eq!(cx.update(|cx| cx.windows().len()), 1);
    let aside = cx.update(|cx| {
        go_away(cx);
        listed_for_test(cx).1
    });
    let frames = |list: &[OpenWindow]| list.iter().map(|w| w.frame.x).collect::<Vec<_>>();
    assert_eq!(frames(&aside), frames(&saved));
}

/// A link into the Record that comes as the window opens is shown in it,
/// whether it comes before the window is built or in the turn after.
#[gpui::test]
fn a_link_into_the_record_as_it_opens_is_shown(cx: &mut TestAppContext) {
    use eidola_gui::record::RecordSection;
    let scene = scene(cx);
    scene.install(Vec::new(), cx);
    cx.update(|cx| {
        cx.dispatch_action(&OpenRecord);
        eidola_gui::open_record_request(cx, "req-1".into());
    });
    step_until(cx, "the Record's view exists", |cx| {
        cx.update(eidola_gui::record_view_for_test).is_some()
    });
    assert_eq!(record_section(cx), RecordSection::Requests);
    let view = cx.update(eidola_gui::record_view_for_test).unwrap();
    assert_eq!(
        view.read_with(cx, |v, _| v.detail_pending().map(str::to_owned)),
        Some("req-1".to_owned())
    );
    cx.run_until_parked();

    cx.update(|cx| {
        let window = *cx.windows().last().unwrap();
        window.update(cx, |_, w, _| w.remove_window()).unwrap();
    });
    cx.run_until_parked();
    cx.update(|cx| cx.dispatch_action(&OpenRecord));
    step_until(cx, "the Record's view exists", |cx| {
        cx.update(eidola_gui::record_view_for_test).is_some()
    });
    cx.update(|cx| eidola_gui::open_record_request(cx, "req-2".into()));
    cx.run_until_parked();
    assert_eq!(record_section(cx), RecordSection::Requests);
}

/// A link into a Record that never opened is not followed by the next Record
/// that does.
#[gpui::test]
fn a_link_into_a_record_that_never_opened_is_forgotten(cx: &mut TestAppContext) {
    use eidola_gui::record::RecordSection;
    let scene = scene(cx);
    scene.install(Vec::new(), cx);
    cx.update(|cx| {
        eidola_gui::open_record_request(cx, "req-1".into());
        go_away(cx);
    });
    cx.run_until_parked();
    dispatch(cx, OpenRecord);
    assert_eq!(record_section(cx), RecordSection::Attestations);
    let view = cx.update(eidola_gui::record_view_for_test).unwrap();
    assert_eq!(
        view.read_with(cx, |v, _| v.detail_pending().map(str::to_owned)),
        None
    );
}

/// The Library's way to an account, taken as Settings opens, shows that
/// account's pane; taken for a Settings that never opened, it is not followed
/// by the next one that does.
#[gpui::test]
fn a_link_to_an_account_is_shown_by_the_settings_it_opens(cx: &mut TestAppContext) {
    use eidola_gui::settings::SettingsPane;
    let scene = scene(cx);
    scene.install(Vec::new(), cx);
    let selected = |cx: &mut TestAppContext| {
        step_until(cx, "the Settings view exists", |cx| {
            cx.update(eidola_gui::settings_view_for_test).is_some()
        });
        cx.run_until_parked();
        let view = cx.update(eidola_gui::settings_view_for_test).unwrap();
        view.read_with(cx, |v, _| v.selected())
    };
    cx.update(|cx| {
        eidola_gui::open_account_settings(cx, "eidola");
        go_away(cx);
    });
    cx.run_until_parked();
    cx.update(|cx| cx.dispatch_action(&OpenSettings));
    assert_ne!(selected(cx), SettingsPane::Account);
    cx.update(|cx| {
        let window = *cx.windows().last().unwrap();
        window.update(cx, |_, w, _| w.remove_window()).unwrap();
    });
    cx.run_until_parked();

    cx.update(|cx| eidola_gui::open_account_settings(cx, "eidola"));
    assert_eq!(selected(cx), SettingsPane::Account);
}

/// A window asked for in the same turn as going away, just before it, is not
/// built behind the app's back.
#[gpui::test]
fn a_window_asked_for_just_before_going_away_is_not_built(cx: &mut TestAppContext) {
    let scene = scene(cx);
    scene.install(Vec::new(), cx);
    cx.update(|cx| {
        cx.defer(|cx| cx.dispatch_action(&OpenSettings));
        eidola_gui::retire_windows(cx, |_| {});
    });
    cx.run_until_parked();
    assert!(cx.update(|cx| cx.windows().is_empty()));
}
