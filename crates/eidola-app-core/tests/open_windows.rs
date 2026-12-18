//! The windows to reopen: what comes back after a restart, and what being on
//! the list does — and does not — mean for an untouched space.

use eidola_app_core::AppCore;
use eidola_app_core::open_windows::{OpenWindow, WindowContent, WindowFrame, WindowState};

fn make_core_in(dir: &std::path::Path) -> AppCore {
    let _ = rustls::crypto::CryptoProvider::install_default(eidola_tls::provider());
    AppCore::new(dir.to_path_buf(), dir.join("data")).expect("open core")
}

fn with_core(f: impl FnOnce(AppCore, &std::path::Path) + Send + 'static) {
    std::thread::spawn(move || {
        let dir = tempfile::tempdir().unwrap();
        f(make_core_in(dir.path()), dir.path());
    })
    .join()
    .unwrap();
}

fn space(core: &AppCore) -> String {
    core.runtime()
        .block_on(core.create_space(None))
        .expect("create space")
        .id
}

fn window(kind: WindowContent) -> OpenWindow {
    OpenWindow {
        kind,
        display: Some("8d1c".into()),
        frame: WindowFrame {
            x: -12.5,
            y: 40.0,
            width: 760.0,
            height: 620.0,
        },
        state: WindowState::Windowed,
        active_draft_id: None,
        inspector_open: false,
    }
}

fn save(core: &AppCore, windows: &[OpenWindow], revision: u64) -> bool {
    core.runtime()
        .block_on(core.save_open_windows(windows.to_vec(), revision))
        .expect("save")
}

fn listed(core: &AppCore) -> Vec<OpenWindow> {
    core.runtime().block_on(core.open_windows()).expect("list")
}

fn exists(core: &AppCore, space: &str) -> bool {
    core.runtime()
        .block_on(core.list_spaces(true))
        .unwrap()
        .iter()
        .any(|s| s.id == space)
}

#[test]
fn the_list_comes_back_in_order_after_a_restart() {
    with_core(|core, dir| {
        let windows = vec![
            OpenWindow {
                state: WindowState::Fullscreen,
                active_draft_id: Some("a-draft".into()),
                inspector_open: true,
                ..window(WindowContent::Space(space(&core)))
            },
            window(WindowContent::Library),
            OpenWindow {
                display: None,
                state: WindowState::Maximized,
                ..window(WindowContent::Settings)
            },
            window(WindowContent::Record),
        ];
        let mut rx = core.subscribe_changes();
        assert!(save(&core, &windows, 2));
        assert!(rx.try_recv().is_err(), "nothing reads this but its writer");
        assert!(
            save(&core, &windows[..1], 1),
            "an overtaken save is dropped"
        );
        drop(core);
        assert_eq!(listed(&make_core_in(dir)), windows);
    });
}

#[test]
fn an_untouched_space_with_a_window_survives_a_restart_and_one_without_does_not() {
    with_core(|core, dir| {
        let (open, left_behind) = (space(&core), space(&core));
        save(&core, &[window(WindowContent::Space(open.clone()))], 1);
        drop(core);

        let core = make_core_in(dir);
        assert_eq!(listed(&core).len(), 1);
        assert!(exists(&core, &open), "it is about to be reopened");
        assert!(!exists(&core, &left_behind));

        // Its last window closing still discards it.
        assert!(
            core.runtime()
                .block_on(core.discard_if_pristine(open.clone()))
                .unwrap()
        );
        assert!(!exists(&core, &open));
        assert!(listed(&core).is_empty());
    });
}

#[test]
fn a_window_whose_space_is_not_there_is_left_out() {
    with_core(|core, _| {
        let windows = [
            window(WindowContent::Space("no-such-space".into())),
            window(WindowContent::Library),
        ];
        assert!(!save(&core, &windows, 1));
        assert_eq!(listed(&core), windows[1..]);
    });
}

#[test]
fn an_archived_space_is_not_reopened() {
    with_core(|core, _| {
        let space = space(&core);
        save(&core, &[window(WindowContent::Space(space.clone()))], 1);
        core.runtime().block_on(core.archive_space(space)).unwrap();
        assert!(listed(&core).is_empty());
    });
}
