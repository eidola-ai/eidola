//! The windows to reopen: at the next launch, and when the app comes back from
//! the background it retired to.
//!
//! [`OpenWindows`] follows every space, Library, Settings and Record window —
//! where it is, which is in front, and for a space which draft is being written
//! and whether the inspector is open — and saves the list as it changes. The
//! text of the drafts is not here: it is the space's own
//! (`eidola_gui_common::stores::DraftsStore`).
//!
//! **Closing a window and the app going away are different things**, and gpui
//! reports both as a window closing. Whatever takes every window away at once
//! calls [`set_aside`] first; the windows then belong to the list rather than
//! the screen, where a window that closes is simply struck off. While one is
//! set aside its space is kept, touched or not (`host::keeps_space`).
//!
//! **Any way back in restores them.** [`restore`] runs at launch, and first
//! thing in every door that opens a window, so the Dock, the status menu and
//! ⌘N from the background all come back to what was there.

use std::rc::Rc;
use std::sync::Arc;
use std::time::Duration;

use eidola_app_core::AppCore;
use eidola_app_core::error::AppError;
use eidola_app_core::open_windows::{OpenWindow, WindowContent, WindowFrame, WindowState};
use gpui::{
    App, AppContext, Bounds, Context, DisplayId, Entity, Global, Pixels, PlatformDisplay,
    Subscription, Task, Window, WindowBounds, WindowId, WindowOptions, point, px, size,
};

use crate::space_view::SpaceView;
use crate::stores::Stores;

/// How long a change waits for others before the list is saved.
const SAVE_PAUSE: Duration = Duration::from_millis(500);
/// How many saves may find a window's space not written yet.
const MISSING_SPACE_TRIES: u8 = 10;
/// How long a save that cannot wait for [`SAVE_PAUSE`] leaves between them.
const MISSING_SPACE_PAUSE: Duration = Duration::from_millis(50);
/// A window's frame until the platform has given it one.
const UNPLACED: WindowFrame = WindowFrame {
    x: 0.,
    y: 0.,
    width: 760.,
    height: 620.,
};

/// A save under way: `false` when a window's space has no row.
type Save = std::pin::Pin<Box<dyn Future<Output = Result<bool, AppError>>>>;

struct OpenWindowsGlobal(Entity<OpenWindows>);

impl Global for OpenWindowsGlobal {}

/// A window [`restore`] asked back, until it is built or fails to be.
#[derive(Clone)]
pub(crate) struct Reopen {
    /// Which ask this is: two windows can show the same space.
    pub(crate) token: u64,
    pub(crate) window: OpenWindow,
}

struct Tracked {
    window: WindowId,
    record: OpenWindow,
    _subs: Vec<Subscription>,
}

struct OpenWindows {
    stores: Stores,
    app_core: Option<Arc<AppCore>>,
    /// On screen, frontmost first.
    open: Vec<Tracked>,
    /// Set aside to be reopened, frontmost first. Empty while any is open.
    aside: Vec<OpenWindow>,
    /// Asked back by [`restore`] and not built yet, frontmost first: gpui
    /// builds a window on a later turn of the app's loop. Until then they
    /// count as open, in front of those already built (which came back
    /// first), so [`set_aside`] keeps them and a save lists them.
    reopening: Vec<Reopen>,
    next_token: u64,
    /// Rises with every change to the list.
    revision: u64,
    /// The newest revision known to be stored.
    saved: u64,
    missing_tries: u8,
    saving: Option<Task<()>>,
}

/// Follow the app's windows from here on. `saved` is the list the last run
/// left, which nothing reopens until [`restore`].
pub fn install(stores: &Stores, saved: Vec<OpenWindow>, cx: &mut App) {
    let windows = cx.new(|_| OpenWindows {
        stores: stores.clone(),
        app_core: stores.app_core(),
        open: Vec::new(),
        aside: saved,
        reopening: Vec::new(),
        next_token: 0,
        revision: 0,
        saved: 0,
        missing_tries: 0,
        saving: None,
    });
    let closed = windows.downgrade();
    // App-lifetime observation (the sanctioned detach).
    cx.on_window_closed(move |cx, id| {
        let _ = closed.update(cx, |this, cx| this.closed(id, cx));
    })
    .detach();
    cx.set_global(OpenWindowsGlobal(windows));
}

fn installed(cx: &App) -> Option<Entity<OpenWindows>> {
    cx.try_global::<OpenWindowsGlobal>().map(|g| g.0.clone())
}

/// Follow a window being built, which `reopen` names when [`restore`] asked
/// for it. A no-op where nothing is installed (view tests, the driver).
pub(crate) fn track(
    kind: WindowContent,
    view: Option<&Entity<SpaceView>>,
    reopen: Option<u64>,
    window: &mut Window,
    cx: &mut App,
) {
    if let Some(windows) = installed(cx) {
        windows.update(cx, |this, cx| {
            this.not_reopened(reopen);
            this.track(kind, view, window, cx);
        });
    }
}

/// A window [`restore`] asked for could not be opened: it is not coming back.
pub(crate) fn not_reopened(reopen: Option<u64>, cx: &mut App) {
    if let Some(windows) = installed(cx) {
        windows.update(cx, |this, cx| {
            if this.not_reopened(reopen) {
                this.save_soon(cx);
            }
        });
    }
}

/// The app is about to take every window away: keep them for [`restore`].
pub fn set_aside(cx: &mut App) {
    if let Some(windows) = installed(cx) {
        windows.update(cx, |this, _| {
            let reopening = std::mem::take(&mut this.reopening);
            let open = std::mem::take(&mut this.open);
            this.aside.extend(reopening.into_iter().map(|r| r.window));
            this.aside.extend(open.into_iter().map(|w| w.record));
        });
    }
}

/// Whether a window on this space is set aside, or on its way back.
pub fn keeps_space(cx: &App, space_id: &str) -> bool {
    installed(cx).is_some_and(|windows| {
        let this = windows.read(cx);
        this.aside
            .iter()
            .chain(this.reopening.iter().map(|r| &r.window))
            .any(|w| matches!(&w.kind, WindowContent::Space(id) if id == space_id))
    })
}

/// Reopen what was set aside, in the order it was stacked. Returns whether
/// there was anything; does nothing the second time.
pub fn restore(cx: &mut App) -> bool {
    restore_with_in_front(cx, None)
}

/// [`restore`], with the first window showing `front` brought to the front.
pub(crate) fn restore_with_in_front(cx: &mut App, front: Option<&WindowContent>) -> bool {
    let Some(windows) = installed(cx) else {
        return false;
    };
    let (mut aside, stores) = windows.update(cx, |this, _| {
        (std::mem::take(&mut this.aside), this.stores.clone())
    });
    // A space archived while the app was in the background.
    let spaces: Vec<String> = aside
        .iter()
        .filter_map(|w| match &w.kind {
            WindowContent::Space(id) => Some(id.clone()),
            _ => None,
        })
        .collect();
    if !spaces.is_empty()
        && let Some(core) = stores.app_core()
    {
        let archived = core
            .runtime()
            .block_on(core.archived_among(spaces))
            .unwrap_or_default();
        aside.retain(|w| !matches!(&w.kind, WindowContent::Space(id) if archived.contains(id)));
    }
    if let Some(at) = front.and_then(|front| aside.iter().position(|w| &w.kind == front)) {
        let window = aside.remove(at);
        aside.insert(0, window);
    }
    let any = !aside.is_empty();
    let asked = windows.update(cx, |this, _| {
        let asked: Vec<Reopen> = aside
            .into_iter()
            .map(|window| {
                this.next_token += 1;
                Reopen {
                    token: this.next_token,
                    window,
                }
            })
            .collect();
        this.reopening.extend(asked.iter().cloned());
        asked
    });
    // Backmost first, so the last one opened is in front.
    for reopen in asked.iter().rev() {
        match &reopen.window.kind {
            WindowContent::Space(id) => {
                crate::reopen_space_window(cx, stores.clone(), id.clone(), reopen)
            }
            WindowContent::Library => crate::open_library_window(cx, Some(reopen)),
            WindowContent::Settings => crate::open_settings_window(cx, Some(reopen)),
            WindowContent::Record => crate::open_record_window(cx, Some(reopen)),
        }
    }
    any
}

/// Save the list, unless the last save is known to have landed. The save is on
/// its way when this returns, and the answer covers any sent before it.
///
/// A window whose space never gets a row is left off the list without an error:
/// it has nothing to come back to. Text written in it is the drafts' to answer
/// for (`DraftsStore::save_all`).
pub fn save_now(cx: &mut App) -> Option<impl Future<Output = Result<(), AppError>> + use<>> {
    let windows = installed(cx)?;
    let save = windows.read(cx).save()?;
    let executor = cx.background_executor().clone();
    // Nothing here may reach back into the app: the quit hook waits on this
    // from inside it.
    let mut saved = save();
    Some(async move {
        for _ in 1..MISSING_SPACE_TRIES {
            if saved.await? {
                return Ok(());
            }
            // A new space's own row is still on its way.
            executor.timer(MISSING_SPACE_PAUSE).await;
            saved = save();
        }
        saved.await.map(|_| ())
    })
}

/// `opts`, placed where `saved` was — on the display it was on if that is still
/// connected, and always within reach.
pub(crate) fn placed(
    mut opts: WindowOptions,
    saved: Option<&OpenWindow>,
    cx: &App,
) -> WindowOptions {
    let Some(saved) = saved else {
        return opts;
    };
    let display = cx
        .displays()
        .into_iter()
        .find(|d| saved.display.is_some() && display_key(d) == saved.display)
        .or_else(|| cx.primary_display());
    let mut frame = Bounds::new(
        point(px(saved.frame.x as f32), px(saved.frame.y as f32)),
        size(px(saved.frame.width as f32), px(saved.frame.height as f32)),
    );
    if let Some(display) = display {
        frame = within_reach(frame, display.visible_bounds());
        opts.display_id = Some(display.id()) as Option<DisplayId>;
    }
    opts.window_bounds = Some(match saved.state {
        WindowState::Windowed => WindowBounds::Windowed(frame),
        WindowState::Maximized => WindowBounds::Maximized(frame),
        WindowState::Fullscreen => WindowBounds::Fullscreen(frame),
    });
    opts
}

fn display_key(display: &Rc<dyn PlatformDisplay>) -> Option<String> {
    display.uuid().ok().map(|id| id.to_string())
}

/// How much of a window's top edge has to be on the display to take hold of.
const GRIP: Pixels = px(100.);

/// `frame`, no larger than `display`, and moved onto it if its title bar could
/// not be reached. A window left hanging off an edge on purpose stays there.
fn within_reach(frame: Bounds<Pixels>, display: Bounds<Pixels>) -> Bounds<Pixels> {
    let size = size(
        frame.size.width.min(display.size.width),
        frame.size.height.min(display.size.height),
    );
    let frame = Bounds::new(frame.origin, size);
    let grip = GRIP.min(size.width);
    let reachable = frame.top() >= display.top()
        && frame.top() + GRIP <= display.bottom()
        && frame.left() + grip <= display.right()
        && frame.right() - grip >= display.left();
    if reachable {
        return frame;
    }
    Bounds::new(
        point(
            frame
                .left()
                .min(display.right() - size.width)
                .max(display.left()),
            frame
                .top()
                .min(display.bottom() - size.height)
                .max(display.top()),
        ),
        size,
    )
}

impl OpenWindows {
    fn track(
        &mut self,
        kind: WindowContent,
        view: Option<&Entity<SpaceView>>,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        let id = window.window_handle().window_id();
        let mut record = OpenWindow {
            kind,
            display: None,
            frame: UNPLACED,
            state: WindowState::default(),
            active_draft_id: None,
            inspector_open: false,
        };
        place_record(&mut record, window, cx);
        let mut subs = vec![
            cx.observe_window_bounds(window, move |this, window, cx| {
                this.change(id, cx, |record, cx| place_record(record, window, cx));
            }),
            cx.observe_window_activation(window, move |this, window, cx| {
                if window.is_window_active() {
                    this.bring_forward(id, cx);
                }
            }),
        ];
        if let Some(view) = view {
            view_record(&mut record, view, cx);
            subs.push(cx.observe(view, move |this, view, cx| {
                this.change(id, cx, |record, cx| view_record(record, &view, cx));
            }));
        }
        self.open.insert(
            0,
            Tracked {
                window: id,
                record,
                _subs: subs,
            },
        );
        self.save_soon(cx);
    }

    /// Strike off the window `restore` asked for as `reopen`. Returns whether
    /// it was still listed.
    fn not_reopened(&mut self, reopen: Option<u64>) -> bool {
        let at = reopen.and_then(|token| self.reopening.iter().position(|r| r.token == token));
        at.map(|at| self.reopening.remove(at)).is_some()
    }

    fn change(
        &mut self,
        id: WindowId,
        cx: &mut Context<Self>,
        apply: impl FnOnce(&mut OpenWindow, &App),
    ) {
        let Some(tracked) = self.open.iter_mut().find(|w| w.window == id) else {
            return;
        };
        let before = tracked.record.clone();
        apply(&mut tracked.record, cx);
        if tracked.record != before {
            self.save_soon(cx);
        }
    }

    fn bring_forward(&mut self, id: WindowId, cx: &mut Context<Self>) {
        match self.open.iter().position(|w| w.window == id) {
            None | Some(0) => {}
            Some(at) => {
                self.open[..=at].rotate_right(1);
                self.save_soon(cx);
            }
        }
    }

    fn closed(&mut self, id: WindowId, cx: &mut Context<Self>) {
        let before = self.open.len();
        self.open.retain(|w| w.window != id);
        if self.open.len() != before {
            self.save_soon(cx);
        }
    }

    /// Save the list within [`SAVE_PAUSE`], with whatever else changes by then.
    fn save_soon(&mut self, cx: &mut Context<Self>) {
        self.revision += 1;
        self.missing_tries = 0;
        if self.saving.is_some() || self.app_core.is_none() {
            return;
        }
        self.saving = Some(cx.spawn(async move |this, cx| {
            loop {
                cx.background_executor().timer(SAVE_PAUSE).await;
                let Ok((revision, save)) = this.update(cx, |this, _| (this.revision, this.save()))
                else {
                    return;
                };
                let outcome = match save {
                    Some(save) => save().await,
                    None => Ok(true),
                };
                let more = this.update(cx, |this, _| {
                    let again = match outcome {
                        Ok(true) => {
                            this.saved = this.saved.max(revision);
                            this.saved < this.revision
                        }
                        Ok(false) => {
                            this.missing_tries += 1;
                            this.missing_tries < MISSING_SPACE_TRIES
                        }
                        // Nothing on screen depends on it. The next change
                        // tries again, and so does a quit.
                        Err(e) => {
                            eprintln!("eidola-gui: open windows not saved: {e}");
                            false
                        }
                    };
                    if !again {
                        this.saving = None;
                    }
                    again
                });
                if !matches!(more, Ok(true)) {
                    return;
                }
            }
        }));
    }

    /// What saves the list as it stands, however often it is called, or `None`
    /// when it is known to be stored.
    fn save(&self) -> Option<impl Fn() -> Save + use<>> {
        let core = self.app_core.clone()?;
        let revision = self.revision;
        if self.saved >= revision {
            return None;
        }
        let windows: Vec<OpenWindow> = self
            .reopening
            .iter()
            .map(|r| &r.window)
            .chain(self.open.iter().map(|w| &w.record))
            .chain(&self.aside)
            .cloned()
            .collect();
        Some(move || -> Save {
            let saved = crate::bridge::save_open_windows(core.clone(), windows.clone(), revision);
            Box::pin(async move {
                saved.await.unwrap_or_else(|_| {
                    Err(AppError::Internal {
                        message: "open windows save task cancelled".into(),
                    })
                })
            })
        })
    }
}

fn view_record(record: &mut OpenWindow, view: &Entity<SpaceView>, cx: &App) {
    let view = view.read(cx);
    record.active_draft_id = view.active_shared_draft();
    record.inspector_open = view.inspector_is_open();
}

fn place_record(record: &mut OpenWindow, window: &Window, cx: &App) {
    let bounds = window.window_bounds();
    record.state = match bounds {
        WindowBounds::Windowed(_) => WindowState::Windowed,
        WindowBounds::Maximized(_) => WindowState::Maximized,
        WindowBounds::Fullscreen(_) => WindowState::Fullscreen,
    };
    let bounds = bounds.get_bounds();
    // A window mid-transition can report no size; its last one still stands.
    if bounds.size.width > px(0.) && bounds.size.height > px(0.) {
        record.frame = WindowFrame {
            x: bounds.origin.x.as_f32().into(),
            y: bounds.origin.y.as_f32().into(),
            width: bounds.size.width.as_f32().into(),
            height: bounds.size.height.as_f32().into(),
        };
    }
    record.display = window.display(cx).as_ref().and_then(display_key);
}

/// The space ids and kinds of the windows followed, frontmost first, then those
/// set aside.
#[doc(hidden)]
pub fn listed_for_test(cx: &App) -> (Vec<OpenWindow>, Vec<OpenWindow>) {
    installed(cx).map_or_else(Default::default, |windows| {
        let this = windows.read(cx);
        (
            this.open.iter().map(|w| w.record.clone()).collect(),
            this.aside.clone(),
        )
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rect(x: f32, y: f32, w: f32, h: f32) -> Bounds<Pixels> {
        Bounds::new(point(px(x), px(y)), size(px(w), px(h)))
    }

    #[test]
    fn a_window_within_reach_stays_where_it_was() {
        let display = rect(0., 25., 1440., 875.);
        for frame in [
            rect(100., 100., 760., 620.),
            // Hanging off an edge, with enough of the title bar left to hold.
            rect(-600., 100., 760., 620.),
            rect(1300., 700., 760., 620.),
        ] {
            assert_eq!(within_reach(frame, display), frame);
        }
    }

    #[test]
    fn a_window_out_of_reach_comes_onto_the_display() {
        let display = rect(0., 25., 1440., 875.);
        // Left on a display that is gone, under the menu bar, below the edge.
        assert_eq!(
            within_reach(rect(2600., 100., 760., 620.), display),
            rect(680., 100., 760., 620.)
        );
        assert_eq!(
            within_reach(rect(100., 0., 760., 620.), display),
            rect(100., 25., 760., 620.)
        );
        assert_eq!(
            within_reach(rect(100., 1200., 760., 620.), display),
            rect(100., 280., 760., 620.)
        );
        // Larger than the display it lands on.
        assert_eq!(
            within_reach(rect(-400., -200., 2000., 1200.), display),
            rect(0., 25., 1440., 875.)
        );
    }
}
