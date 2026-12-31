//! Eidola GUI library — exposes views and state used by the binary entry
//! point in `main.rs` and by snapshot tests in `tests/visual.rs`.

pub mod about;
pub mod account;
pub use eidola_gui_common::actions;
pub mod agents_settings;
pub mod backends_settings;
pub use eidola_gui_common::bridge;
pub mod chrome;
pub mod cli_link;
mod copied;
pub use eidola_gui_common::error_copy;
pub use eidola_gui_common::focus;
pub mod gateway_switch;
pub mod general;
mod heading;
pub use eidola_gui_common::i18n;
/// The local control socket. Unix-only: the transport is a Unix domain socket,
/// and the platforms this app ships on are macOS and Linux (a Windows port
/// would answer on a named pipe with a DACL, which is a different door).
#[cfg(unix)]
pub mod ipc;
pub mod library;
pub mod lifecycle;
pub use eidola_gui_common::loadable;
pub mod login_item;
pub use eidola_gui_common::network_copy;
mod motion;
pub mod network_settings;
pub mod onboarding;
pub mod open_windows;
pub use eidola_gui_common::overlay;
pub use eidola_gui_common::participants;
mod plans;
pub use eidola_gui_common::probe;
/// The local inference proxy's listener — the second door this process opens.
/// TCP rather than a Unix socket, because the point is that another tool
/// reaches it the way it reaches any OpenAI-compatible server.
pub use eidola_gui_common::proxy;
pub use eidola_gui_common::reveal;
pub mod proxy_settings;
pub mod record;
pub use eidola_gui_common::scrollbar;
pub mod settings;
mod settings_kit;
pub mod solar;
pub use eidola_gui_common::space;
pub use eidola_gui_common::space_view;
pub mod startup;
pub mod status_item;
pub use eidola_gui_common::stores;
pub mod templates_settings;
pub mod theme;
pub use eidola_gui_common::titlebar;
pub mod updates;
pub mod wallet;
pub use eidola_gui_common::window_input;

use gpui::{
    App, AppContext, Bounds, KeyBinding, Menu, MenuItem, OsAction, TitlebarOptions, Unbind,
    WindowBounds, WindowHandle, WindowKind, WindowOptions, point, px, size,
};
use gpui_component::Root;
use gpui_kit_assets::Assets;
use gpui_markdown_editor::secondary_key_binding;

use eidola_app_core::open_windows::{OpenWindow, WindowContent};

use crate::about::AboutView;
use crate::actions::{
    About, ActualSize, CheckForUpdates, CloseWindow, FindInSpace, GetStarted, Hide, HideOthers,
    Minimize, NewSpace, NewSpaceFromTemplate, OpenLibrary, OpenRecord, OpenSettings, Quit, QuitApp,
    Quote, QuoteElsewhere, QuoteInReply, ShowAll, ToggleElementInspector, ToggleInspector,
    ToggleProxy, Zoom, ZoomIn, ZoomOut,
};
use crate::library::LibraryView;
use crate::lifecycle::LaunchOptions;
use crate::onboarding::OnboardingView;
use crate::record::RecordView;
use crate::settings::SettingsView;
use crate::space_view::SpaceView;
use crate::stores::Stores;
use crate::updates::UpdatesView;
use crate::window_input::WindowInput;

/// Application-scoped state. Stored as a gpui global so action handlers
/// (which only get `&mut App`) can reach it.
struct AppGlobal {
    stores: Stores,
    /// The single About window. Same singleton discipline as
    /// `settings_window`.
    about_window: Singleton,
    /// The single Settings window. Used to enforce the macOS-typical
    /// singleton: re-invoking `OpenSettings` raises the existing window
    /// instead of opening another. We don't actively clear this on close —
    /// `try_focus_existing_singleton` checks the cached id against
    /// `cx.windows()` each time and self-heals a stale handle.
    settings_window: Singleton,
    /// The open Settings window's view, weakly, for the same reason as
    /// `record_view`: [`open_account_settings`] has to reach the pane.
    settings_view: Option<gpui::WeakEntity<SettingsView>>,
    /// The gateway whose account [`open_account_settings`] was asked for while
    /// the Settings window was still opening; its opening shows it.
    settings_request: Option<String>,
    /// The single Library window. Same singleton discipline as
    /// `settings_window`.
    library_window: Singleton,
    /// The single Updates window. Same singleton discipline as
    /// `settings_window`.
    updates_window: Singleton,
    /// The single Record window. Same singleton discipline as
    /// `settings_window`.
    record_window: Singleton,
    /// The open Record window's view, weakly. Held beside the handle because
    /// every window's root is a `gpui_component::Root` (see
    /// [`try_focus_existing_singleton`]), so the view can't be recovered by
    /// downcasting the handle — and a deep link into a *specific* raw exchange
    /// (a space's trace row, task 34) has to reach the view, not just the
    /// window.
    record_view: Option<gpui::WeakEntity<RecordView>>,
    /// The raw exchange a deep link asked the Record window for while that
    /// window was still opening; shown as soon as it is open.
    record_request: Option<String>,
    /// The single onboarding ("Get Started") window. Same singleton
    /// discipline as `settings_window`.
    onboarding_window: Singleton,
}

impl gpui::Global for AppGlobal {}

/// One of [`AppGlobal`]'s singleton windows.
///
/// gpui builds a window on a later turn of the app's loop, so between the
/// request and the window there is `Opening`: a second request meanwhile
/// (a fast second click) is already answered by the first, and must not open
/// another.
#[derive(Default)]
enum Singleton {
    #[default]
    Closed,
    /// The window is on its way; dropping the opening cancels it.
    Opening {
        _opening: WindowOpening,
    },
    Open(WindowHandle<Root>),
}

/// The window opens on their way that no [`Singleton`] holds: space windows,
/// which there can be any number of. Each is struck off as its window is built
/// or fails to be.
#[derive(Default)]
struct Openings {
    next: u64,
    tasks: std::collections::HashMap<u64, WindowOpening>,
}

/// A window on its way. Dropping it before the window is built cancels the
/// window: the task building it is never run.
struct WindowOpening {
    _window: gpui::Task<gpui::Result<WindowHandle<Root>>>,
    _failure: gpui::Task<()>,
}

impl gpui::Global for Openings {}

impl Singleton {
    fn handle(&self) -> Option<WindowHandle<Root>> {
        match self {
            Singleton::Open(handle) => Some(*handle),
            Singleton::Closed | Singleton::Opening { .. } => None,
        }
    }
}

impl AppGlobal {
    fn singletons(&mut self) -> [&mut Singleton; 6] {
        [
            &mut self.about_window,
            &mut self.settings_window,
            &mut self.library_window,
            &mut self.updates_window,
            &mut self.record_window,
            &mut self.onboarding_window,
        ]
    }

    fn new(stores: Stores) -> Self {
        Self {
            stores,
            about_window: Singleton::Closed,
            settings_window: Singleton::Closed,
            library_window: Singleton::Closed,
            updates_window: Singleton::Closed,
            record_window: Singleton::Closed,
            settings_view: None,
            settings_request: None,
            record_view: None,
            record_request: None,
            onboarding_window: Singleton::Closed,
        }
    }
}

/// Test seam: what [`run_with`] installs for its windows and the actions that
/// open them, with the list the last run left.
#[doc(hidden)]
pub fn install_windows_for_test(stores: &Stores, saved: Vec<OpenWindow>, cx: &mut App) {
    install_host_services(cx);
    cx.set_global(AppGlobal::new(stores.clone()));
    install_action_handlers(cx);
    follow_language(cx);
    open_windows::install(stores, saved, cx);
}

/// Drop every window open still on its way, so none of them is built. ⌘Q's
/// retire calls it the moment it is pressed: what was on its way back from an
/// earlier retire is set aside again with the windows on screen.
pub fn abandon_window_opens(cx: &mut App) {
    lifecycle::abandon_pending_opens(cx);
    let others = cx
        .has_global::<Openings>()
        .then(|| std::mem::take(&mut cx.global_mut::<Openings>().tasks));
    let mut singletons = Vec::new();
    if cx.has_global::<AppGlobal>() {
        let global = cx.global_mut::<AppGlobal>();
        for slot in global.singletons() {
            if let Singleton::Opening { .. } = slot {
                singletons.push(std::mem::take(slot));
            }
        }
        global.record_request = None;
        global.settings_request = None;
    }
    drop((others, singletons));
}

/// ⌘Q's retire to the background: every window open on its way is dropped,
/// and once the update it came in has unwound, the windows are set aside and
/// closed, then `then` runs.
///
/// The opens are dropped twice. At once, so nothing on its way can still be
/// built or ticketed as wanted; and again in the sweep, for an open that a
/// `cx.defer` queued earlier in this same update set going on its way after
/// the first drop.
pub fn retire_windows(cx: &mut App, then: impl FnOnce(&mut App) + 'static) {
    abandon_window_opens(cx);
    cx.defer(|cx| {
        abandon_window_opens(cx);
        open_windows::set_aside(cx);
        lifecycle::close_all_windows(cx);
        then(cx);
    });
}

/// Whether a window open is on its way.
fn windows_opening(cx: &App) -> bool {
    cx.try_global::<Openings>()
        .is_some_and(|o| !o.tasks.is_empty())
        || cx.try_global::<AppGlobal>().is_some_and(|g| {
            [
                &g.about_window,
                &g.settings_window,
                &g.library_window,
                &g.updates_window,
                &g.record_window,
                &g.onboarding_window,
            ]
            .into_iter()
            .any(|slot| matches!(slot, Singleton::Opening { .. }))
        })
}

/// The open Settings window's view, if there is one.
#[doc(hidden)]
pub fn settings_view_for_test(cx: &mut App) -> Option<gpui::Entity<SettingsView>> {
    cx.try_global::<AppGlobal>()?
        .settings_view
        .as_ref()?
        .upgrade()
}

/// The open Record window's view, if there is one.
#[doc(hidden)]
pub fn record_view_for_test(cx: &mut App) -> Option<gpui::Entity<RecordView>> {
    cx.try_global::<AppGlobal>()?
        .record_view
        .as_ref()?
        .upgrade()
}

/// Run the GUI application with default (windowed) launch options.
pub fn run() {
    run_with(LaunchOptions::default());
}

/// Run the GUI application. The binary's `fn main()` is a thin shim around
/// this; tests do not call this — they use `tests/visual.rs` instead.
///
/// **The process outlives its windows** (task 17 wave 2) — see
/// [`crate::lifecycle`] for the seams and the per-platform rules. On macOS
/// ⌘Q retires it to the background behind the status item rather than ending
/// it (wave 3b, [`crate::status_item`]); the full shutdown is the status
/// menu's own Quit.
pub fn run_with(opts: LaunchOptions) {
    // The one fallible startup step, taken before anything gpui-shaped exists.
    // It has to happen here rather than inside `run`'s closure: that closure is
    // driven from AppKit's `applicationDidFinishLaunching:`, an `extern "C"`
    // frame a panic cannot unwind through, so a refusal the app understands
    // perfectly well (`DatabaseInUse`) ended as SIGABRT and a macOS crash
    // report. See [`crate::startup`].
    let dirs = eidola_app_core::config::ProfileDirs::resolve(opts.profile_dir.as_deref())
        .unwrap_or_else(|e| startup::report_and_exit(startup::locale(None), &e));
    let app_core = stores::open_app_core(&dirs)
        .unwrap_or_else(|e| startup::report_and_exit(startup::locale(Some(&dirs.config)), &e));
    // The windows the last run went away with. Read before the first window
    // opens, because they are the first windows.
    let saved_windows = app_core
        .runtime()
        .block_on(app_core.open_windows())
        .unwrap_or_else(|e| {
            eprintln!("eidola-gui: the windows to reopen could not be read: {e}");
            Vec::new()
        });
    let relaunch_args = opts.relaunch_args(dirs.root);

    let application = gpui_platform::application()
        .with_assets(Assets)
        // Named explicitly rather than inherited from `QuitMode::Default`'s
        // `cfg!`: on Linux this is a launch-mode decision (a `--windowless`
        // service must survive a visiting window closing), which no upstream
        // default can make for us.
        .with_quit_mode(lifecycle::quit_mode(&opts));

    // macOS reactivation (Dock icon, Spotlight relaunch of the running app,
    // a second `open -a Eidola`): focus a window, or open the Library when
    // there is none. Without this, closing the last window leaves the app
    // running but unreachable. `on_reopen` is on the `Application` builder
    // (registered before launch), not on `App`, and returns `&Self` rather
    // than `Self` so we can't chain it before `run()` (which consumes by
    // value). On Linux gpui stores the callback and nothing ever fires it —
    // there is no platform mechanism; that door is the wave-4 socket.
    application.on_reopen(|cx: &mut App| reactivate_app(cx));

    application.run(move |cx: &mut App| {
        gpui_component::init(cx);
        install_host_services_with_args(cx, relaunch_args);
        // `chrome.rs` draws this app's client-side decorations; gpui-component's
        // window border would stack a second set under them. On a
        // server-decorated window (every macOS window) that border is a
        // pass-through, so the opt-out needs no platform gate.
        gpui_component::set_window_border_enabled(false, cx);
        theme::install(cx);
        motion::install(cx);
        // The source locale until `i18n::wire_config` below resolves the real
        // one — the same install-then-wire shape the theme uses.
        i18n::install(cx);

        let stores = Stores::new(app_core, cx);

        // The single app-lifetime bus bridge: forwards every app-core
        // `Change` into a gpui main-thread loop that dispatches to the
        // stores (the only place tokio receivers touch gpui). Install it
        // before the startup refreshes so nothing committed during them is
        // missed.
        let bus_bridge = stores::install_bus_bridge(&stores, cx);

        // Point the Circadian theme at the persisted settings (day/night
        // axis + time-of-day tint), re-applying on config changes and on
        // the clock's ~4h slot boundaries. `theme::install` above applied
        // the neutral defaults; this turns the circadian machinery on.
        theme::wire_config(&stores.config, cx);

        // Resolve the display language: the persisted `language` preference if
        // the reader set one, otherwise the OS's preferred languages negotiated
        // against the locales this binary ships.
        i18n::wire_config(&stores.config, cx);

        // Startup refreshes — each in its own store task slot, no shared
        // busy flag, so none can starve another (the wave-2 launch-order
        // bug is fixed structurally: the model list refresh cannot be
        // dropped by an in-flight wallet recovery).
        stores.backends.update(cx, |s, cx| s.refresh(cx));
        stores.models.update(cx, |s, cx| s.refresh(cx));
        stores.local_models.update(cx, |s, cx| s.refresh(cx));
        stores.spaces.update(cx, |s, cx| s.refresh(cx));
        stores.templates.update(cx, |s, cx| s.refresh(cx));
        // The proxy's own refresh **is** what starts it: the store reconciles
        // its listener against whatever the settings say, so a profile that
        // left the proxy on comes back listening without a second mechanism.
        stores.proxy.update(cx, |s, cx| s.refresh(cx));
        // The default transport, the SOCKS pool and Tor's status. Reading the
        // status starts nothing: a profile already on Tor starts its client at
        // the first request that needs it, as app-core intends.
        stores.network.update(cx, |s, cx| s.refresh(cx));

        // The seeded gateway's wallet listing (a local read). Recovering
        // holds left in flight by a previous run is each gateway's
        // provisioner loop's, on that gateway's own random schedule: asking
        // every gateway here, at launch, would line them up in time.
        stores.wallet.update(cx, |s, cx| {
            s.refresh(eidola_app_core::EIDOLA_BACKEND_ID, cx)
        });

        cx.set_global(AppGlobal::new(stores.clone()));

        // Verified update-notification polling: one check at launch, then
        // every ~6h while running (tokio task on the core's runtime). A
        // result that lands while no Updates window is open is reflected
        // the next time one opens — no banners in chat windows.
        stores.update.read(cx).start_polling();

        // The door another process knocks on. Bound in both launch modes and
        // deliberately not tied to windows: ⌘Q retires the app and keeps this
        // socket answering, because a process that still holds the database
        // lock is exactly the process a command-line invocation needs to
        // reach. A bind failure is a diagnostic, not a startup failure — see
        // `crate::ipc`.
        //
        // **Closing it is not registered here.** It is the first step of the
        // full shutdown, and the order between it and the engine teardown is a
        // correctness property, so both live in one hook rather than in the
        // sequence of two calls on this page (`lifecycle::install_shutdown`).
        // **Both doors close together**, in the one closure the shutdown hook
        // runs first. The proxy is the second thing in this process a peer can
        // reach, and it can start billed work exactly as the control socket
        // can, so "everything after this is teardown" has to be true of both.
        //
        // Shared with the windowless signal path, which closes both before it
        // waits for the proxy to drain; closing again here is a no-op.
        let proxy_door = stores.proxy.read(cx).handle();
        let proxy_cut = proxy_door.clone();
        #[cfg(unix)]
        let close_door: std::rc::Rc<dyn Fn()> = {
            let socket = ipc::bind(&stores);
            std::rc::Rc::new(move || {
                if let Some(socket) = &socket {
                    socket.close();
                }
                proxy_door.retire();
            })
        };
        #[cfg(not(unix))]
        let close_door: std::rc::Rc<dyn Fn()> = std::rc::Rc::new(move || proxy_door.retire());

        // The *full* shutdown drains the engines — and on macOS this hook
        // is the only thing that delivers it. ⌘Q no longer reaches it (it
        // retires the app instead, keeping the engines up, which is the
        // point); the status menu's Quit and a windowless SIGTERM do. See
        // `lifecycle::install_shutdown`.
        lifecycle::install_shutdown(
            &stores,
            bus_bridge,
            {
                // The quit cuts what the doors' graceful close left open:
                // by now any drain has ended or been given up.
                let close_door = close_door.clone();
                move || {
                    close_door();
                    proxy_cut.cut_retired_connections();
                }
            },
            cx,
        );

        // Order matters: `cx.set_menus` snapshots the keymap when it builds
        // NSMenuItems and attaches each item's `keyEquivalent` from
        // `keymap.bindings_for_action(action)`. If we set menus before
        // binding keys, the keymap is empty at lookup time, no keystroke is
        // attached, and macOS can't intercept the shortcut at the menu
        // level — which then breaks ⌘N / ⌘Q etc. when no window has key
        // focus (the only path that *requires* the menu-level intercept;
        // with a window focused, gpui's per-window binding dispatch
        // handles it independently). Diagnostic signal: items appear in
        // the menu without their shortcut text on the right side.
        install_keybindings(cx);
        install_menus(cx);
        install_action_handlers(cx);

        // Rebuild the menus whenever the template registry changes, so the
        // Space → "New Space from Template ▸" submenu tracks templates
        // created / renamed / removed in Settings. App-lifetime observation
        // (the sanctioned detach); `install_menus` is idempotent.
        cx.observe(&stores.templates, |_, cx| install_menus(cx))
            .detach();

        follow_language(cx);

        // The menu-bar face — and, because it exists, the thing ⌘Q retires
        // *into* (task 17 waves 3/3b). After the action handlers, because
        // the status menu dispatches them; before any window opens, because
        // `base_window_options` asks it to assert `Regular`. A windowless
        // macOS launch gets one too — that is exactly the toolbar-app shape.
        status_item::install(&stores, &opts, cx);

        // Before any window opens, and before the windowless return: a process
        // that shows none keeps the list for the next that does.
        open_windows::install(&stores, saved_windows, cx);

        // Windowless: the process *is* the app — no window at launch, no
        // foreground activation, and (per `lifecycle::quit_mode`) nothing
        // that closes later can stop it. Everything above still runs: the
        // stores, the bus bridge, update polling and any engine loaded
        // through them belong to the process, which is the whole point.
        // The only way out is an explicit quit, which a service manager
        // delivers as a signal.
        if opts.windowless {
            #[cfg(unix)]
            lifecycle::install_signal_quit(&stores, move || close_door(), cx).detach();
            return;
        }

        // Bring the app to the foreground at launch. Mirrors Zed; ensures
        // macOS treats us as the active app from frame 0 so the menu bar
        // / key-equivalent dispatch is fully wired before the user
        // interacts with anything.
        cx.activate(true);

        // What was open last time, if anything was. Otherwise — and for a
        // person with no account, as well — the first window is decided below.
        let restored = open_windows::restore(cx);

        // First-run onboarding: with no account configured, open the "Get
        // Started" window *instead of* a blank space — onboarding is the
        // door, and a blank space behind it is both premature (there's
        // nothing to ask yet) and noise to close. A configured account — or
        // a deliberately *disabled* eidola backend (the "no account,
        // on-device only" choice, recorded in the DB) — opens straight into
        // a space (onboarding is then only reachable via the Eidola menu).
        // Leaving onboarding opens the space it stood in for; see
        // `OnboardingView::leave`.
        //
        // The account bit reads synchronously from the ConfigStore snapshot;
        // the backend bit needs a DB read, so in that case the decision —
        // and with it the first window — is one spawned read behind launch.
        let needs_account = stores
            .config
            .read(cx)
            .state()
            .map(|s| !s.has_account || !s.has_account_secret)
            .unwrap_or(false);
        match stores.app_core().filter(|_| needs_account) {
            Some(core) => {
                // A cold start can be slow enough to ⌘Q through; see
                // `lifecycle::OpenIntent`.
                let intent = lifecycle::intend_to_open(cx);
                let task: gpui::Task<()> = cx.spawn(async move |cx: &mut gpui::AsyncApp| {
                    let backends =
                        crate::bridge::bridge(core, |c| async move { c.list_backends().await })
                            .await;
                    let eidola_enabled = backends
                        .ok()
                        .and_then(|list| list.iter().find(|b| b.id == "eidola").map(|b| b.enabled))
                        // On a read failure, err toward showing onboarding —
                        // the window is dismissible; a silent skip is not.
                        .unwrap_or(true);
                    cx.update(|cx| {
                        if !intent.still_wanted(cx) {
                            return;
                        }
                        if eidola_enabled {
                            open_onboarding_window(cx);
                        } else if !restored {
                            open_main_window(cx);
                        }
                    });
                });
                // Startup-scoped one-shot with nothing to own it; the
                // sanctioned app-lifetime detach pattern (see
                // stores::install_bus_bridge).
                task.detach();
            }
            None if restored => {}
            None => open_main_window(cx),
        }
    });
}

/// The app's door back in when it has been running without a face: bring back
/// the windows it went away with, else focus a window, or open the Library when
/// there is none.
///
/// Shared by `Application::on_reopen` (Dock click, Spotlight, a second
/// `open -a Eidola`) and the status menu's "Open Eidola" — one behaviour, so
/// the two can never drift.
pub fn reactivate_app(cx: &mut App) {
    if open_windows::restore(cx) {
        // Stacked as they were; the last one opened is in front.
        cx.activate(true);
        return;
    }
    lifecycle::reactivate(cx, |cx| {
        // A reopen can in principle arrive before launch finishes, and a
        // window on its way answers it.
        if cx.has_global::<AppGlobal>() && !windows_opening(cx) {
            open_library_window(cx, None);
        }
    });
}

/// The menu bar, dock menu and Window-menu registration, in the active locale.
///
/// Idempotent, and called again whenever something the menus show moves (the
/// templates, the locale). Keybindings must be installed first: each build
/// snapshots the key equivalents from the keymap.
fn install_menus(cx: &mut App) {
    cx.set_menus(app_menus(cx));
    register_window_menu();
    cx.set_dock_menu(dock_menu(cx));
}

/// Where [`app_menus`] puts the Window menu.
const WINDOW_MENU_INDEX: usize = 4;

/// Tell AppKit which menu is the Window menu.
///
/// gpui does this itself, but finds the menu by the literal name "Window", so a
/// translated one would lose the list of open windows and AppKit would treat
/// the app as only partly wired up — which matters for key equivalents with no
/// key window, or on ⌘Tab back to the app. This registers it by position, in
/// every language. A no-op with no main menu (tests).
#[cfg(target_os = "macos")]
fn register_window_menu() {
    let Some(mtm) = objc2::MainThreadMarker::new() else {
        return;
    };
    let app = objc2_app_kit::NSApplication::sharedApplication(mtm);
    if let Some(menu) = app.mainMenu().and_then(|bar| window_menu(&bar)) {
        app.setWindowsMenu(Some(&menu));
    }
}

/// The Window menu of `bar`, if the bar reaches that far.
#[cfg(target_os = "macos")]
fn window_menu(bar: &objc2_app_kit::NSMenu) -> Option<objc2::rc::Retained<objc2_app_kit::NSMenu>> {
    let index = WINDOW_MENU_INDEX as isize;
    // AppKit raises on an index past the last item, which would end the app.
    if index >= bar.numberOfItems() {
        return None;
    }
    bar.itemAtIndex(index)?.submenu()
}

#[cfg(not(target_os = "macos"))]
fn register_window_menu() {}

/// The menu bar in the active locale. Public so tests can read it: gpui's test
/// platform keeps no menus.
#[doc(hidden)]
pub fn app_menus(cx: &App) -> Vec<Menu> {
    use i18n::msg;
    let menus = vec![
        Menu {
            name: "Eidola".into(),
            items: vec![
                MenuItem::action(msg::menu_about(cx), About),
                MenuItem::action(msg::menu_check_updates(cx), CheckForUpdates),
                MenuItem::Separator,
                MenuItem::action(msg::menu_get_started(cx), GetStarted),
                MenuItem::action(msg::menu_settings(cx), OpenSettings),
                MenuItem::Separator,
                MenuItem::action(msg::menu_library(cx), OpenLibrary),
                MenuItem::action(msg::menu_record(cx), OpenRecord),
                MenuItem::separator(),
                MenuItem::action(msg::menu_proxy(cx), ToggleProxy),
                MenuItem::Separator,
                MenuItem::action(msg::menu_hide(cx), Hide),
                MenuItem::action(msg::menu_hide_others(cx), HideOthers),
                MenuItem::action(msg::menu_show_all(cx), ShowAll),
                MenuItem::Separator,
                MenuItem::action(msg::menu_quit(cx), Quit),
            ],
            disabled: false,
        },
        // "Space" is the space-centric replacement for the conventional
        // "File" menu — the space (conversation) is our unit of work. "New
        // Space" keeps the File-menu New idiom; Library/Record moved up into
        // the Eidola app menu. Future space-scoped items (space settings,
        // export, …) land here.
        Menu {
            name: msg::menu_space(cx),
            items: vec![
                MenuItem::action(msg::menu_new_space(cx), NewSpace),
                new_space_from_template_submenu(cx),
                MenuItem::Separator,
                // The inspector's only doors are this item and its ⌥⌘I
                // equivalent — the space carries no visual toggle (Mike,
                // 2026-08-01). The label states both directions because
                // `cx.set_menus` builds a static bar: gpui rebuilds it only
                // when we ask it to, and the answer would differ per window.
                MenuItem::action(msg::menu_inspector(cx), ToggleInspector),
                MenuItem::Separator,
                MenuItem::action(msg::menu_close_window(cx), CloseWindow),
            ],
            disabled: false,
        },
        // `os_action` ties Edit-menu items to the standard macOS selectors
        // (cut:, copy:, paste:, selectAll:), so the OS routes them through
        // the responder chain to whatever has focus — including system
        // textfields in save panels and the like. Undo/Redo are kept on
        // `handleGPUIMenuItem:` because gpui-macos disables the OS undo:/redo:
        // selectors when there's no NSTextView/NSTextField responder.
        Menu {
            name: msg::menu_edit(cx),
            items: vec![
                MenuItem::action(msg::menu_undo(cx), gpui_component::input::Undo),
                MenuItem::action(msg::menu_redo(cx), gpui_component::input::Redo),
                MenuItem::Separator,
                MenuItem::os_action(msg::menu_cut(cx), gpui_component::input::Cut, OsAction::Cut),
                MenuItem::os_action(
                    msg::menu_copy(cx),
                    gpui_component::input::Copy,
                    OsAction::Copy,
                ),
                MenuItem::os_action(
                    msg::menu_paste(cx),
                    gpui_component::input::Paste,
                    OsAction::Paste,
                ),
                MenuItem::Separator,
                MenuItem::os_action(
                    msg::menu_select_all(cx),
                    gpui_component::input::SelectAll,
                    OsAction::SelectAll,
                ),
                MenuItem::Separator,
                // Find acts on the focused conversation, like the standard
                // Edit-menu Find of any document app. Registered
                // per-`SpaceView`, so macOS greys it with no space window.
                MenuItem::action(msg::menu_find(cx), FindInSpace),
                MenuItem::Separator,
                // Quoting is an Edit-menu verb because it acts on the
                // *selection*, like Cut/Copy. Both handlers are registered
                // per-`SpaceView` and only while a quotable post selection
                // exists, so macOS greys them the rest of the time.
                MenuItem::action(msg::menu_quote(cx), Quote),
                MenuItem::action(msg::menu_quote_in_reply(cx), QuoteInReply),
                MenuItem::action(msg::menu_quote_elsewhere(cx), QuoteElsewhere),
            ],
            disabled: false,
        },
        // The View menu carries the standard macOS type-size trio (Actual
        // Size / Zoom In / Zoom Out). Kept deliberately minimal and scoped to
        // just these items so it doesn't collide with the concurrent File/app
        // menu restructuring — this file only ever adds a View menu.
        Menu {
            name: msg::menu_view(cx),
            items: vec![
                MenuItem::action(msg::menu_actual_size(cx), ActualSize),
                MenuItem::action(msg::menu_zoom_in(cx), ZoomIn),
                MenuItem::action(msg::menu_zoom_out(cx), ZoomOut),
            ],
            disabled: false,
        },
        // `register_window_menu` makes this AppKit's own Window menu, which
        // fills in the open windows.
        Menu {
            name: msg::menu_window(cx),
            items: vec![
                MenuItem::action(msg::menu_minimize(cx), Minimize),
                MenuItem::action(msg::menu_zoom(cx), Zoom),
            ],
            disabled: false,
        },
    ];
    debug_assert_eq!(menus[WINDOW_MENU_INDEX].name, msg::menu_window(cx));
    menus
}

/// The dock icon's menu: "New Space" / "Library…".
#[doc(hidden)]
pub fn dock_menu(cx: &App) -> Vec<MenuItem> {
    vec![
        MenuItem::action(i18n::msg::menu_new_space(cx), NewSpace),
        MenuItem::action(i18n::msg::menu_library(cx), OpenLibrary),
    ]
}

/// The "New Space from Template ▸" submenu, built from the live template
/// registry (`TemplatesStore` snapshot). `New Space` (⌘N) already instantiates
/// the *default* template; this submenu lets a user pick a specific one. It is
/// rebuilt whenever `Change::Templates` fires (see the observer in `run()`), so
/// a template created/renamed/removed in Settings is reflected here. Empty until
/// the registry loads (it re-lists at launch), at which point the seeded
/// "Default" always appears.
fn new_space_from_template_submenu(cx: &App) -> MenuItem {
    let templates = cx
        .try_global::<AppGlobal>()
        .map(|g| g.stores.templates.read(cx).list().to_vec())
        .unwrap_or_default();
    let items: Vec<MenuItem> = templates
        .into_iter()
        .map(|t| {
            MenuItem::action(
                t.title.clone(),
                NewSpaceFromTemplate {
                    template_id: t.id.clone(),
                },
            )
        })
        .collect();
    MenuItem::Submenu(Menu {
        name: i18n::msg::menu_new_space_from_template(cx),
        items,
        disabled: false,
    })
}

/// Public because the UI driver (`examples/driver.rs`) installs the same
/// keymap as the real app so simulated keystrokes resolve identically.
pub fn install_keybindings(cx: &mut App) {
    // Chord-style commands bind with gpui's `secondary-` alias (⌘ on macOS,
    // Ctrl on Linux/Windows) so one table serves both platforms: Ctrl+N /
    // Ctrl+Q / Ctrl+, etc. are the Linux idiom. Window-management chords
    // (Hide/Minimize) are macOS concepts — on Wayland the compositor owns
    // window management (Super+H etc.), so they are bound only on macOS.
    cx.bind_keys([
        secondary_key_binding("secondary-,", OpenSettings, None, cx),
        secondary_key_binding("secondary-n", NewSpace, None, cx),
        secondary_key_binding("secondary-l", OpenLibrary, None, cx),
        secondary_key_binding("secondary-shift-l", OpenRecord, None, cx),
        secondary_key_binding("secondary-w", CloseWindow, None, cx),
        secondary_key_binding("secondary-q", Quit, None, cx),
        // gpui-component installs its development inspector on ⌘⌥I (macOS)
        // and Ctrl+Shift+I (Linux). Remove both defaults first: otherwise the
        // upstream action still claims a chord that the space inspector needs.
        KeyBinding::new(
            "cmd-alt-i",
            Unbind("inspector::ToggleInspector".into()),
            None,
        ),
        KeyBinding::new(
            "ctrl-shift-i",
            Unbind("inspector::ToggleInspector".into()),
            None,
        ),
        // ⌥⌘I shows/hides the space window's inspector (Xcode/Finder); the
        // development overlay uses the shifted variant instead.
        secondary_key_binding("secondary-alt-i", ToggleInspector, None, cx),
        // ⌘F opens the conversation's find bar (unclaimed by the editor's own
        // keymap, so nothing has to give it up).
        secondary_key_binding("secondary-f", FindInSpace, None, cx),
        secondary_key_binding("secondary-alt-shift-i", ToggleElementInspector, None, cx),
        // View → type size. ⌘0 / Ctrl+0 resets; ⌘=/⌘+ zooms in (both the bare
        // `=` and the shifted `+` that shares the key, so either keypress
        // works); ⌘-/Ctrl+- zooms out. Global (no context) so they fire even
        // with the composer focused — the editor keymap binds none of these.
        secondary_key_binding("secondary-0", ActualSize, None, cx),
        secondary_key_binding("secondary-=", ZoomIn, None, cx),
        secondary_key_binding("secondary-+", ZoomIn, None, cx),
        secondary_key_binding("secondary--", ZoomOut, None, cx),
        // ⌘↩ (Post) and ⌘⇧↩ (post quietly) are *not* bound here. The
        // composer owns those chords — `gpui_markdown_editor::init` binds them
        // in the `MarkdownEditor` context to `Enter { secondary: true, .. }`,
        // whose handler emits `PressEnter`; the draft's subscription (see
        // `space_view::composer::create_draft_node`) routes that to
        // `Send`/`PostOnly`. Binding them here too would shadow the editor
        // (the composer is the inner focus) and break the inversion.
        // The former ⌥⌘M (`ToggleModelPicker`) is gone with the request
        // panel: the composer no longer carries a model choice — who answers
        // (and with what model) is Participants configuration (the
        // inspector's Participants section), and explicit asks live on the
        // separator bands. Esc
        // routes through the composer's own key handler (band menu first, then
        // draft deactivation), so no Esc binding here.
    ]);

    // macOS window/app management — no Linux analogue (hide is an AppKit
    // concept; minimize belongs to the compositor on Wayland).
    #[cfg(target_os = "macos")]
    cx.bind_keys([
        KeyBinding::new("cmd-h", Hide, None),
        KeyBinding::new("alt-cmd-h", HideOthers, None),
        KeyBinding::new("cmd-m", Minimize, None),
    ]);

    // Linux: F10 toggles the primary menu (the desktop-standard key for the
    // header-bar menu). Handled by `chrome::ChromeRoot`, an ancestor of
    // every focused element, so a global binding always reaches it.
    #[cfg(not(target_os = "macos"))]
    cx.bind_keys([KeyBinding::new(
        "f10",
        crate::chrome::TogglePrimaryMenu,
        None,
    )]);

    // The composer's own keymap (motion, editing, clipboard, and the submit
    // chords) is self-contained in the editor crate, scoped to the
    // `MarkdownEditor` context — installed here like `gpui_component::init`
    // installs the `Input` keymap.
    gpui_markdown_editor::init(cx);
}

fn install_action_handlers(cx: &mut App) {
    // ⌘Q is now two-tier (task 17 wave 3b). Where a background layer exists —
    // macOS with a status item standing — it retires into it: windows close,
    // the Dock indicator goes, the process and its loaded engines stay. Where
    // one does not (no status item; every non-macOS build, whose background
    // layer is the systemd user service, not a tray), it is the full shutdown
    // it has always been. Ending the process deliberately is `QuitApp`, which
    // the status menu's "Quit Eidola" raises.
    cx.on_action(|_: &Quit, cx: &mut App| status_item::quit_or_retire(cx));

    cx.on_action(|_: &QuitApp, cx: &mut App| lifecycle::save_and_quit(cx));

    cx.on_action(|_: &About, cx: &mut App| {
        // Singleton: raise the existing About window if alive.
        if try_focus_existing_about(cx) {
            return;
        }
        open_about_window(cx);
    });

    cx.on_action(|_: &OpenSettings, cx: &mut App| {
        // Singleton: raise the existing window if it's still alive,
        // otherwise open a fresh one. We do this *synchronously* so the
        // handle is stored before the action handler returns — earlier
        // we used `cx.spawn` for this and a fast second click could fire
        // the next handler before the spawned task had stored the handle,
        // producing two windows.
        if try_focus_existing_settings(cx) {
            return;
        }
        open_settings_window(cx, None);
    });

    cx.on_action(|_: &CheckForUpdates, cx: &mut App| {
        // Singleton, like Settings. Opening (or raising) the window is
        // the manual-check gesture: the view triggers a fresh check on
        // construction, and raising an existing window re-checks here so
        // the user always gets a live answer.
        if try_focus_existing_updates(cx) {
            let update = cx.global::<AppGlobal>().stores.update.clone();
            update.update(cx, |s, cx| s.check_now(cx));
            return;
        }
        open_updates_window(cx);
    });

    cx.on_action(|_: &NewSpace, cx: &mut App| {
        open_main_window(cx);
    });

    // New Space from a specific template (Space menu submenu). Routed through
    // `SpacesStore` so the create-and-open op is **owned** in an entity task
    // slot (STATE.md — never `.detach()` domain work): the store keys each
    // activation independently so a committed space always gets its window, and
    // surfaces a failure in the store's `op_error` (Library banner) instead of
    // silently discarding it.
    cx.on_action(|action: &NewSpaceFromTemplate, cx: &mut App| {
        let stores = cx.global::<AppGlobal>().stores.clone();
        let template_id = action.template_id.clone();
        stores.spaces.clone().update(cx, |s, cx| {
            s.create_from_template(template_id, stores.clone(), cx);
        });
    });

    cx.on_action(|_: &GetStarted, cx: &mut App| {
        // Singleton, like Settings: raise the existing onboarding window if
        // it's still alive, otherwise open a fresh one.
        if try_focus_existing_onboarding(cx) {
            return;
        }
        open_onboarding_window(cx);
    });

    cx.on_action(|_: &OpenLibrary, cx: &mut App| {
        // The listing may be stale (exchanges happen while the singleton
        // stays open), so refresh it on every invocation — whether we're
        // raising the existing window or opening a fresh one (which also
        // fetches on construction; the refresh is idempotent).
        let spaces = cx.global::<AppGlobal>().stores.spaces.clone();
        spaces.update(cx, |s, cx| s.refresh(cx));

        if try_focus_existing_library(cx) {
            return;
        }
        open_library_window(cx, None);
    });

    // Start/Stop Proxy. **A toggle over stored intent, never over the socket.**
    // The listener is reconciled against the settings wherever they moved, so
    // this writes the same `enabled` the pane's switch writes and every window
    // — and every surface — sees one answer.
    cx.on_action(|_: &ToggleProxy, cx: &mut App| {
        let proxy = cx.global::<AppGlobal>().stores.proxy.clone();
        proxy.update(cx, |s, cx| {
            // A settings read that has not answered says nothing about what
            // the reader wants, so the press is a no-op rather than a guess.
            let Some(enabled) = s.settings().value().map(|v| v.enabled) else {
                return;
            };
            s.set_enabled(!enabled, cx);
        });
    });

    cx.on_action(|_: &OpenRecord, cx: &mut App| {
        // Singleton like Settings/Library. The view re-queries the local
        // database on construction and exposes its own Refresh affordance,
        // so raising the existing window needs no extra fetch here.
        if try_focus_existing_record(cx) {
            return;
        }
        open_record_window(cx, None);
    });

    // View → type size. Global handlers that write the `font_scale` config
    // override through the shared `ConfigStore`; the write emits
    // `Change::Config`, which `theme::wire_config`'s observer turns into a
    // re-apply on every window. Reading the current scale off the store's
    // snapshot means the ladder works from any window (or none focused).
    cx.on_action(|_: &ActualSize, cx: &mut App| {
        let config = cx.global::<AppGlobal>().stores.config.clone();
        config.update(cx, |s, cx| s.reset_zoom(cx));
    });
    cx.on_action(|_: &ZoomIn, cx: &mut App| {
        let config = cx.global::<AppGlobal>().stores.config.clone();
        config.update(cx, |s, cx| s.zoom_in(cx));
    });
    cx.on_action(|_: &ZoomOut, cx: &mut App| {
        let config = cx.global::<AppGlobal>().stores.config.clone();
        config.update(cx, |s, cx| s.zoom_out(cx));
    });

    // macOS standard App-menu actions. Without these registered, AppKit
    // may treat the app menu as incomplete in the no-window-focused state
    // and skip menu-equivalent dispatch.
    cx.on_action(|_: &Hide, cx: &mut App| cx.hide());
    cx.on_action(|_: &HideOthers, cx: &mut App| cx.hide_other_apps());
    cx.on_action(|_: &ShowAll, cx: &mut App| cx.unhide_other_apps());

    // Window menu standards. Both need a focused window — `cx.defer` so we
    // run after the current dispatch's window-update completes; without
    // it, `handle.update(cx, ...)` on the same window we were dispatched
    // inside fails (slot is taken) and `.ok()` silently swallows the Err.
    cx.on_action(|_: &Minimize, cx: &mut App| {
        let Some(handle) = cx.active_window() else {
            return;
        };
        cx.defer(move |cx| {
            handle
                .update(cx, |_, window, _| window.minimize_window())
                .ok();
        });
    });
    cx.on_action(|_: &Zoom, cx: &mut App| {
        let Some(handle) = cx.active_window() else {
            return;
        };
        cx.defer(move |cx| {
            handle.update(cx, |_, window, _| window.zoom_window()).ok();
        });
    });

    // Toggle gpui's *element* inspector (development) on the active window.
    // The product's space inspector is `ToggleInspector`, registered per-view.
    // Same `cx.defer`
    // pattern as `Minimize`/`Zoom` — `Window::toggle_inspector` requires
    // `&mut Window`, and dispatching directly on the same window we were
    // invoked from would fail (slot already taken). `gpui-component`'s
    // inspector::init also binds the same action under its own
    // `inspector::ToggleInspector` namespace; ours coexists because the
    // action types are distinct, and gives us an explicit binding in our
    // own keymap regardless of whether gpui-component's inspector is
    // initialized in this build.
    cx.on_action(|_: &ToggleElementInspector, cx: &mut App| {
        let Some(handle) = cx.active_window() else {
            return;
        };
        cx.defer(move |cx| {
            handle
                .update(cx, |_, window, cx| window.toggle_inspector(cx))
                .ok();
        });
    });

    // `CloseWindow` is intentionally NOT registered as a global handler.
    // Each view registers its own listener via `.on_action(cx.listener(…))`
    // (see `space_view::SpaceView` and `settings::SettingsView`). With per-view
    // registration, `is_action_available` returns true only when a window
    // with the listener is alive — so macOS auto-greys "Close Window" in
    // the menu when no window is open, which is the correct behavior.
}

/// Try to bring an existing singleton window (Settings, Library) forward.
/// Returns `true` if a live window was raised, `false` otherwise.
///
/// The liveness check matches the cached id against `cx.windows()` — the
/// authoritative list of live windows. (We can't use the cleaner Zed-style
/// `cx.windows().find_map(downcast::<SettingsView>)` because all of our
/// windows wrap their views in `gpui_component::Root`, which is required by
/// `Root::read` calls inside the `Input` widget — so they're not
/// distinguishable by root view type.) A stale id self-heals here: if the
/// cached window was closed, the containment check fails and we clear the
/// cache.
///
/// A window still opening counts as existing: it comes up key on its own.
fn try_focus_existing_singleton(
    cx: &mut App,
    kind: Option<WindowContent>,
    slot: impl Fn(&mut AppGlobal) -> &mut Singleton,
) -> bool {
    // Coming back from the background brings every window back, and the one
    // asked for may be among them: it comes back in front.
    open_windows::restore_with_in_front(cx, kind.as_ref());
    let handle = match slot(cx.global_mut::<AppGlobal>()) {
        Singleton::Closed => return false,
        Singleton::Opening { .. } => return true,
        Singleton::Open(handle) => *handle,
    };
    let alive = cx
        .windows()
        .iter()
        .any(|w| w.window_id() == handle.window_id());
    if !alive {
        *slot(cx.global_mut::<AppGlobal>()) = Singleton::Closed;
        return false;
    }
    handle
        .update(cx, |_, window, _| window.activate_window())
        .ok();
    true
}

fn try_focus_existing_about(cx: &mut App) -> bool {
    try_focus_existing_singleton(cx, None, |g| &mut g.about_window)
}

fn try_focus_existing_settings(cx: &mut App) -> bool {
    try_focus_existing_singleton(cx, Some(WindowContent::Settings), |g| {
        &mut g.settings_window
    })
}

fn try_focus_existing_library(cx: &mut App) -> bool {
    try_focus_existing_singleton(cx, Some(WindowContent::Library), |g| &mut g.library_window)
}

fn try_focus_existing_updates(cx: &mut App) -> bool {
    try_focus_existing_singleton(cx, None, |g| &mut g.updates_window)
}

fn try_focus_existing_record(cx: &mut App) -> bool {
    try_focus_existing_singleton(cx, Some(WindowContent::Record), |g| &mut g.record_window)
}

fn try_focus_existing_onboarding(cx: &mut App) -> bool {
    try_focus_existing_singleton(cx, None, |g| &mut g.onboarding_window)
}

/// Edge-to-edge titlebar: macOS extends the content view under the
/// traffic-light buttons and stops painting a separate titlebar background.
/// Each view is responsible for leaving room at the top so the lights don't
/// land on real UI — see `space_view::TITLE_BAR_RESERVE` (vertical reserve + fade
/// gradient), `settings::NAV_TOP_RESERVE` (the lights sit over the nav
/// band), and `record::STRIP_LEFT_PAD` (the section strip doubles as the
/// title bar).
///
/// `title: None` here only means "no title at creation" — every
/// `open_*_window` calls `Window::set_window_title` anyway, which names the
/// window for the macOS Window menu, the window switcher, and (the reason it
/// was added) VoiceOver's window chooser, *and* labels the accessibility
/// tree's otherwise-anonymous root node. It paints nothing: gpui_macos pairs
/// `titlebarAppearsTransparent` with `NSWindowTitleHidden`, so the string
/// never reaches the title bar.
pub fn transparent_titlebar() -> TitlebarOptions {
    TitlebarOptions {
        title: None,
        appears_transparent: true,
        // Vertically centered in the 36px title-bar reserve, tuned by eye to
        // match macOS-native lift (centers the ~12px buttons around y≈17).
        traffic_light_position: Some(point(px(14.), px(11.))),
    }
}

fn centered_window_bounds(cx: &mut App, w: f32, h: f32) -> Option<WindowBounds> {
    let display = cx.primary_display()?;
    let center = display.bounds().center();
    Some(WindowBounds::Windowed(Bounds::centered_at(
        center,
        size(px(w), px(h)),
    )))
}

/// The shared window options for every Eidola window: the transparent
/// titlebar (macOS), and on Linux the client-side-decoration request plus a
/// transparent surface (so the CSD shadow/rounded-corner padding drawn by
/// `chrome::ChromeRoot` is actually see-through) and the Wayland `app_id`
/// (matching the shipped `.desktop` file so the shell can associate windows
/// with the app's identity and icon).
///
/// **It is also the one choke point every window open passes through**, and
/// therefore the single door out of the retired-to-the-background state
/// (`status_item::window_will_open`, which asserts `Regular`) — an
/// `Accessory` app has no menu bar, so a window opened without it would
/// appear under someone else's. Taking `cx` for a side effect is deliberate:
/// putting the call here rather than in each `open_*_window` makes "open a
/// window while `Accessory`" unrepresentable, and it covers every reopen path
/// at once (the status menu, Spotlight, `open -a`, `on_reopen`).
fn base_window_options(
    cx: &mut App,
    bounds: Option<WindowBounds>,
    min_w: f32,
    min_h: f32,
) -> WindowOptions {
    status_item::window_will_open(cx);
    WindowOptions {
        window_bounds: bounds,
        titlebar: Some(transparent_titlebar()),
        kind: WindowKind::Normal,
        window_min_size: Some(size(px(min_w), px(min_h))),
        #[cfg(not(target_os = "macos"))]
        window_decorations: Some(gpui::WindowDecorations::Client),
        #[cfg(not(target_os = "macos"))]
        window_background: gpui::WindowBackgroundAppearance::Transparent,
        #[cfg(not(target_os = "macos"))]
        app_id: Some(APP_ID.into()),
        ..Default::default()
    }
}

/// Wayland application id — must equal the basename of the shipped
/// `.desktop` file (`releases/linux/ai.eidola.app.desktop`) for the shell
/// to resolve the window to its launcher entry (name, icon, pinning).
#[cfg(not(target_os = "macos"))]
const APP_ID: &str = "ai.eidola.app";

/// Rebuild the menus and re-apply the OS window titles when the active locale
/// moves. Both are handed to the system once and live outside any view's
/// render — so unlike everything a view draws, they do not follow a locale
/// change on their own. `i18n::apply` is the single path a locale changes
/// through and it replaces the global, so observing the global catches every
/// change without this file knowing how one is decided. App-lifetime
/// observation (the sanctioned detach).
fn follow_language(cx: &mut App) {
    cx.observe_global::<i18n::Localization>(|cx| {
        install_menus(cx);
        retitle_windows(cx);
    })
    .detach();
}

/// Re-apply the OS window titles of the open singleton windows.
///
/// A window that is not open is skipped: the next open reads its title from
/// the accessor. A space window names itself after its space.
fn retitle_windows(cx: &mut App) {
    let Some(global) = cx.try_global::<AppGlobal>() else {
        return;
    };
    let titles = [
        (
            global.about_window.handle(),
            i18n::msg::about_window_title(cx),
        ),
        (
            global.onboarding_window.handle(),
            i18n::msg::onboarding_window_title(cx),
        ),
        (
            global.library_window.handle(),
            i18n::msg::window_title_library(cx),
        ),
        (
            global.record_window.handle(),
            i18n::msg::window_title_record(cx),
        ),
        (
            global.settings_window.handle(),
            i18n::msg::window_title_settings(cx),
        ),
        (
            global.updates_window.handle(),
            i18n::msg::window_title_updates(cx),
        ),
    ];
    for (handle, title) in titles {
        if let Some(handle) = handle {
            handle
                .update(cx, |_, window, _| window.set_window_title(&title))
                .ok();
        }
    }
}

/// Open the About window — a small singleton (~360×420). Shows the wordmark,
/// version, a quiet purpose copy (echoing the welcome page's voice), the
/// license note, and a "View on GitHub" link.
fn open_about_window(cx: &mut App) {
    let bounds = centered_window_bounds(cx, 360., 420.);
    let opts = base_window_options(cx, bounds, 300., 340.);

    open_singleton(
        cx,
        |g| &mut g.about_window,
        opts,
        |window, cx| {
            theme::observe_window_appearance(window);
            window.set_window_title(&i18n::msg::about_window_title(cx));
            let view = cx.new(|cx| AboutView::new(window, cx));
            let view = chrome::ChromeRoot::wrap(view.into(), cx);
            cx.new(|cx| chrome::themed_root(view, window, cx))
        },
        |_, cx| cx.activate(true),
        |_| {},
    );
}

/// Open a window. `opened` runs as soon as it is built, in the same turn, and
/// `failed` if the platform refuses it. Dropping the returned opening before
/// the window is built cancels it, and then neither runs.
///
/// gpui builds a window on a later turn of the app's loop. Every open on its
/// way is held by what it opens, a singleton's slot or [`Openings`], and ⌘Q's
/// retire drops them all ([`abandon_window_opens`]).
fn open_then(
    cx: &mut App,
    options: WindowOptions,
    build: impl FnOnce(&mut gpui::Window, &mut App) -> gpui::Entity<Root> + 'static,
    opened: impl FnOnce(WindowHandle<Root>, &mut App) + 'static,
    failed: impl FnOnce(&mut App) + 'static,
) -> WindowOpening {
    let (built, not_built) = tokio::sync::oneshot::channel::<()>();
    let window = cx.open_window(options, move |window, cx| {
        let _ = built.send(());
        let root = build(window, cx);
        let handle = window
            .window_handle()
            .downcast::<Root>()
            .expect("the window was opened on a Root");
        // Deferred to the end of this update, by which time the window is
        // among the app's.
        cx.defer(move |cx| opened(handle, cx));
        root
    });
    // The build is dropped unrun when the platform refuses the window (and
    // when the window is cancelled, but this goes with it then).
    let failure = cx.spawn(async move |cx: &mut gpui::AsyncApp| {
        if not_built.await.is_err() {
            eprintln!("eidola-gui: a window did not open");
            cx.update(failed);
        }
    });
    WindowOpening {
        _window: window,
        _failure: failure,
    }
}

/// Open one of [`AppGlobal`]'s singleton windows into its `slot`, which holds
/// the opening until the window exists. `failed` runs after the slot is
/// emptied.
fn open_singleton(
    cx: &mut App,
    slot: fn(&mut AppGlobal) -> &mut Singleton,
    options: WindowOptions,
    build: impl FnOnce(&mut gpui::Window, &mut App) -> gpui::Entity<Root> + 'static,
    opened: impl FnOnce(WindowHandle<Root>, &mut App) + 'static,
    failed: impl FnOnce(&mut App) + 'static,
) {
    let opening = open_then(
        cx,
        options,
        build,
        move |handle, cx| {
            *slot(cx.global_mut::<AppGlobal>()) = Singleton::Open(handle);
            opened(handle, cx);
        },
        move |cx| {
            *slot(cx.global_mut::<AppGlobal>()) = Singleton::Closed;
            failed(cx);
        },
    );
    *slot(cx.global_mut::<AppGlobal>()) = Singleton::Opening { _opening: opening };
}

fn open_main_window(cx: &mut App) {
    let stores = cx.global::<AppGlobal>().stores.clone();
    open_new_space_window(cx, stores);
}

/// Open a chat window onto an existing space. Public-to-the-crate entry
/// used by the Library; takes the stores explicitly (instead of reading
/// `AppGlobal`) so view code and tests can call it without the global
/// installed.
pub fn open_space_window(cx: &mut App, stores: Stores, space_id: String) {
    open_chat_window(cx, stores, Some(space_id), None, |_| {});
}

/// Open a window on a space where `saved` left one, with the draft being
/// written and the inspector as they were.
pub(crate) fn reopen_space_window(
    cx: &mut App,
    stores: Stores,
    space_id: String,
    saved: &open_windows::Reopen,
) {
    open_chat_window(cx, stores, Some(space_id), Some(saved), |_| {});
}

/// Bring an already-open space window to the front. Returns whether it was
/// still there to raise — a caller that addressed work to it (task 37's quote
/// handoff) has to know, since a `false` means it must open one instead.
///
/// Space windows are non-singleton by design, so there is no `AppGlobal` slot
/// to raise from: the handle comes from the `Space` entity's own list of the
/// windows drawing it. `cx.activate` follows the raise for the same reason
/// [`open_chat_window`] calls it — being made key within our app is not being
/// brought forward from another one.
pub fn raise_space_window(cx: &mut App, handle: gpui::AnyWindowHandle) -> bool {
    let raised = handle
        .update(cx, |_, window, _| window.activate_window())
        .is_ok();
    if raised {
        cx.activate(true);
    }
    raised
}

/// Open a chat window onto a **new** space (⌘N): the id is minted and the row
/// committed by `SpacesStore::create`, so the window is addressed by a real
/// space from its first frame. Takes the stores explicitly for the same reason
/// [`open_space_window`] does: onboarding opens one on its way out, and its
/// stub-store tests run without `AppGlobal` installed.
pub fn open_new_space_window(cx: &mut App, stores: Stores) {
    open_chat_window(cx, stores, None, None, |_| {});
}

/// [`open_new_space_window`], then `then` once the window is open or has
/// failed to open.
pub(crate) fn open_new_space_window_then(
    cx: &mut App,
    stores: Stores,
    then: impl FnOnce(&mut App) + 'static,
) {
    open_chat_window(cx, stores, None, None, then);
}

/// The default size of the "writing surface" windows — the space (chat) window
/// and the onboarding window, which is sized to match.
///
/// The **width is derived, not chosen**: the narrowest page that gives the
/// reading column its full measure
/// ([`space_view::layout::full_measure_page_width`]) plus the decoration inset
/// sitting outside the content box, so prose in a fresh window never wraps
/// short of the measure. Nothing else is subtracted from the page at open: the
/// inspector starts closed and the minimap overlays the right gutter.
///
/// The **height** is 90% of the smaller display dimension, capped at 840px so
/// the page isn't lost in the middle of a 4K display. Both fall back to fixed
/// values with no primary display (rare; offscreen render contexts), and the
/// width yields to a display too narrow to show it.
pub fn writing_surface_size(cx: &mut App) -> (f32, f32) {
    let width = (space_view::layout::full_measure_page_width()
        + chrome::opening_content_inset() * 2.)
        .as_f32();
    match cx.primary_display() {
        Some(d) => {
            let s = d.bounds().size;
            let smaller = f32::min(s.width.as_f32(), s.height.as_f32());
            (
                width.min(s.width.as_f32() * 0.9),
                (smaller * 0.9).min(840.0),
            )
        }
        None => (width, 820.0),
    }
}

fn open_chat_window(
    cx: &mut App,
    stores: Stores,
    space_id: Option<String>,
    saved: Option<&open_windows::Reopen>,
    then: impl FnOnce(&mut App) + 'static,
) {
    let reopen = saved.map(|r| r.token);
    let saved = saved.map(|r| &r.window);
    let resume = saved.map(|saved| (saved.active_draft_id.clone(), saved.inspector_open));
    open_windows::restore(cx);
    // A sheet of paper at its full measure, not a wide chat pane.
    let (w, h) = writing_surface_size(cx);
    let bounds = centered_window_bounds(cx, w, h);
    let opts = base_window_options(cx, bounds, 480., 360.);
    let opts = open_windows::placed(opts, saved, cx);

    let id = {
        let openings = cx.default_global::<Openings>();
        openings.next += 1;
        openings.next
    };
    let then = std::rc::Rc::new(std::cell::RefCell::new(Some(then)));
    let then_failed = then.clone();
    let opening = open_then(
        cx,
        opts,
        move |window, cx| {
            theme::observe_window_appearance(window);
            let wi = WindowInput::new(cx);
            let view = cx.new(|cx| SpaceView::new(stores, space_id, wi, window, cx));
            if let Some((draft, inspector_open)) = resume {
                view.update(cx, |view, cx| {
                    view.resume(draft, inspector_open, window, cx);
                });
            }
            let id = view.read(cx).space().read(cx).id().to_string();
            open_windows::track(WindowContent::Space(id), Some(&view), reopen, window, cx);
            let view = chrome::ChromeRoot::wrap(view.into(), cx);
            cx.new(|cx| chrome::themed_root(view, window, cx))
        },
        // Bring the app forward so the new window comes to the front, even
        // when the action originated from another app's context (e.g. the
        // dock right-click menu while a different app is foreground).
        // `focus: true` in WindowOptions makes the window key within our app,
        // but doesn't by itself activate the app vs other apps.
        move |_, cx| {
            cx.default_global::<Openings>().tasks.remove(&id);
            cx.activate(true);
            if let Some(then) = then.borrow_mut().take() {
                then(cx);
            }
        },
        move |cx| {
            cx.default_global::<Openings>().tasks.remove(&id);
            open_windows::not_reopened(reopen, cx);
            if let Some(then) = then_failed.borrow_mut().take() {
                then(cx);
            }
        },
    );
    cx.default_global::<Openings>().tasks.insert(id, opening);
}

/// Open the Library window — a singleton like Settings. Sized as a tall,
/// narrow page: a table of contents, not a browser.
fn open_library_window(cx: &mut App, saved: Option<&open_windows::Reopen>) {
    let stores = cx.global::<AppGlobal>().stores.clone();
    let bounds = centered_window_bounds(cx, 520., 620.);
    let opts = base_window_options(cx, bounds, 380., 320.);
    let opts = open_windows::placed(opts, saved.map(|r| &r.window), cx);
    let reopen = saved.map(|r| r.token);

    open_singleton(
        cx,
        |g| &mut g.library_window,
        opts,
        move |window, cx| {
            theme::observe_window_appearance(window);
            open_windows::track(WindowContent::Library, None, reopen, window, cx);
            window.set_window_title(&i18n::msg::window_title_library(cx));
            let view = cx.new(|cx| LibraryView::new(stores, window, cx));
            let view = chrome::ChromeRoot::wrap(view.into(), cx);
            cx.new(|cx| chrome::themed_root(view, window, cx))
        },
        |_, cx| cx.activate(true),
        move |cx| open_windows::not_reopened(reopen, cx),
    );
}

/// Open the Updates window — a small singleton (Eidola menu → "Check for
/// Updates…", standard macOS placement under "About Eidola").
fn open_updates_window(cx: &mut App) {
    let stores = cx.global::<AppGlobal>().stores.clone();
    let bounds = centered_window_bounds(cx, 520., 520.);
    let opts = base_window_options(cx, bounds, 420., 300.);

    open_singleton(
        cx,
        |g| &mut g.updates_window,
        opts,
        move |window, cx| {
            theme::observe_window_appearance(window);
            window.set_window_title(&i18n::msg::window_title_updates(cx));
            let view = cx.new(|cx| UpdatesView::new(stores, window, cx));
            let view = chrome::ChromeRoot::wrap(view.into(), cx);
            cx.new(|cx| chrome::themed_root(view, window, cx))
        },
        |_, cx| cx.activate(true),
        |_| {},
    );
}

/// Open the Record window — the trust door's raw local trail (attestations,
/// requests, spending). Singleton like Settings/Library; sized wide because
/// its rows are mono request lines, not prose.
fn open_record_window(cx: &mut App, saved: Option<&open_windows::Reopen>) {
    let stores = cx.global::<AppGlobal>().stores.clone();
    let bounds = centered_window_bounds(cx, 860., 640.);
    let opts = base_window_options(cx, bounds, 560., 400.);
    let opts = open_windows::placed(opts, saved.map(|r| &r.window), cx);
    let reopen = saved.map(|r| r.token);

    // The view is minted inside the window builder; capture it on the way out
    // so a deep link can reach it later (see `AppGlobal::record_view`).
    let captured: std::rc::Rc<std::cell::RefCell<Option<gpui::WeakEntity<RecordView>>>> =
        Default::default();
    // A request left by an open that never got as far as a window is not this
    // one's to show.
    cx.global_mut::<AppGlobal>().record_request = None;
    let sink = captured.clone();
    open_singleton(
        cx,
        |g| &mut g.record_window,
        opts,
        move |window, cx| {
            theme::observe_window_appearance(window);
            open_windows::track(WindowContent::Record, None, reopen, window, cx);
            window.set_window_title(&i18n::msg::window_title_record(cx));
            let view = cx.new(|cx| RecordView::new(stores, window, cx));
            *sink.borrow_mut() = Some(view.downgrade());
            let view = chrome::ChromeRoot::wrap(view.into(), cx);
            cx.new(|cx| chrome::themed_root(view, window, cx))
        },
        move |_, cx| {
            let view = captured.borrow().clone();
            let global = cx.global_mut::<AppGlobal>();
            global.record_view = view.clone();
            let request = global.record_request.take();
            if let (Some(request), Some(view)) = (request, view.and_then(|w| w.upgrade())) {
                view.update(cx, |view, cx| view.show_request(request, cx));
            }
            cx.activate(true);
        },
        move |cx| open_windows::not_reopened(reopen, cx),
    );
}

/// Open the Record on one specific raw exchange — the deep link behind a
/// space's trace rows (task 34). Raises the existing Record window when there
/// is one (the singleton discipline) and opens it otherwise, then drives the
/// view straight to that request's detail.
///
/// A no-op without `AppGlobal` (stub-store tests, the driver), which is why
/// the caller records the request id before calling.
pub fn open_record_request(cx: &mut App, request_id: String) {
    if !cx.has_global::<AppGlobal>() {
        return;
    }
    if !try_focus_existing_record(cx) {
        open_record_window(cx, None);
    }
    let global = cx.global_mut::<AppGlobal>();
    if let Singleton::Opening { .. } = global.record_window {
        // Shown by the window as it opens.
        global.record_request = Some(request_id);
        return;
    }
    let view = global.record_view.clone().and_then(|w| w.upgrade());
    if let Some(view) = view {
        view.update(cx, |view, cx| view.show_request(request_id, cx));
    }
}

/// Open the onboarding window — the from-scratch "Get Started" flow, a
/// singleton like Settings. Sized to match a new space window (the same writing
/// surface) so onboarding feels like the same page it leads into.
fn open_onboarding_window(cx: &mut App) {
    let stores = cx.global::<AppGlobal>().stores.clone();
    let (w, h) = writing_surface_size(cx);
    let bounds = centered_window_bounds(cx, w, h);
    let opts = base_window_options(cx, bounds, 480., 360.);

    open_singleton(
        cx,
        |g| &mut g.onboarding_window,
        opts,
        move |window, cx| {
            theme::observe_window_appearance(window);
            window.set_window_title(&i18n::msg::onboarding_window_title(cx));
            let view = cx.new(|cx| OnboardingView::new(stores, window, cx));
            let view = chrome::ChromeRoot::wrap(view.into(), cx);
            cx.new(|cx| chrome::themed_root(view, window, cx))
        },
        |_, cx| cx.activate(true),
        |_| {},
    );
}

fn open_settings_window(cx: &mut App, saved: Option<&open_windows::Reopen>) {
    let stores = cx.global::<AppGlobal>().stores.clone();
    let bounds = centered_window_bounds(cx, 620., 520.);
    let opts = base_window_options(cx, bounds, 420., 320.);
    let opts = open_windows::placed(opts, saved.map(|r| &r.window), cx);
    let reopen = saved.map(|r| r.token);

    // Captured on the way out so a notice elsewhere can reach the view (see
    // `AppGlobal::settings_view`).
    let captured: std::rc::Rc<std::cell::RefCell<Option<gpui::WeakEntity<SettingsView>>>> =
        Default::default();
    // An account left by an open that never got as far as a window is not
    // this one's to show.
    cx.global_mut::<AppGlobal>().settings_request = None;
    let sink = captured.clone();
    open_singleton(
        cx,
        |g| &mut g.settings_window,
        opts,
        move |window, cx| {
            theme::observe_window_appearance(window);
            open_windows::track(WindowContent::Settings, None, reopen, window, cx);
            window.set_window_title(&i18n::msg::window_title_settings(cx));
            let view = cx.new(|cx| SettingsView::new(stores, window, cx));
            *sink.borrow_mut() = Some(view.downgrade());
            let view = chrome::ChromeRoot::wrap(view.into(), cx);
            cx.new(|cx| chrome::themed_root(view, window, cx))
        },
        move |_, cx| {
            let view = captured.borrow().clone();
            let global = cx.global_mut::<AppGlobal>();
            global.settings_view = view.clone();
            let request = global.settings_request.take();
            if let (Some(gateway), Some(view)) = (request, view.and_then(|w| w.upgrade())) {
                view.update(cx, |view, cx| view.show_account(&gateway, cx));
            }
        },
        move |cx| open_windows::not_reopened(reopen, cx),
    );
}

/// Open Settings ▸ Account on `gateway`'s account: where the Library's terms
/// notice leads. Raises the existing Settings window when there is one.
pub fn open_account_settings(cx: &mut App, gateway: &str) {
    if !cx.has_global::<AppGlobal>() {
        return;
    }
    if !try_focus_existing_settings(cx) {
        open_settings_window(cx, None);
    }
    let global = cx.global_mut::<AppGlobal>();
    if let Singleton::Opening { .. } = global.settings_window {
        // Shown by the window as it opens.
        global.settings_request = Some(gateway.to_string());
        return;
    }
    let view = global.settings_view.clone().and_then(|w| w.upgrade());
    if let Some(view) = view {
        view.update(cx, |view, cx| view.show_account(gateway, cx));
    }
}

/// Install desktop navigation for the shared space UI (also used by UI harnesses).
pub fn install_host_services(cx: &mut App) {
    install_host_services_with_args(cx, Vec::new());
}

fn install_host_services_with_args(cx: &mut App, relaunch_args: Vec<String>) {
    cx.set_global(eidola_gui_common::host::HostServices {
        open_space: std::rc::Rc::new(open_space_window),
        raise_space: std::rc::Rc::new(raise_space_window),
        open_record: std::rc::Rc::new(open_record_request),
        open_url: std::rc::Rc::new(|cx, url| cx.open_url(&url)),
        relaunch_args: std::rc::Rc::new(move || relaunch_args.clone()),
        keeps_space: std::rc::Rc::new(open_windows::keeps_space),
        save_all: std::rc::Rc::new(lifecycle::save_all),
    });
}

#[cfg(all(test, target_os = "macos"))]
mod window_menu_tests {
    use objc2::MainThreadMarker;
    use objc2_app_kit::{NSMenu, NSMenuItem};

    use super::{WINDOW_MENU_INDEX, window_menu};

    /// AppKit raises, which ends the process, on an index past the last item.
    #[test]
    fn a_menu_bar_too_short_for_a_window_menu_has_none() {
        // SAFETY: these menus belong to this test alone and are never installed
        // or shown, so no other thread can reach them.
        let mtm = unsafe { MainThreadMarker::new_unchecked() };
        let bar = NSMenu::new(mtm);
        for _ in 0..WINDOW_MENU_INDEX {
            assert!(window_menu(&bar).is_none());
            bar.addItem(&NSMenuItem::new(mtm));
        }
        assert!(window_menu(&bar).is_none());
        let item = NSMenuItem::new(mtm);
        item.setSubmenu(Some(&NSMenu::new(mtm)));
        bar.addItem(&item);
        assert!(window_menu(&bar).is_some());
    }
}
