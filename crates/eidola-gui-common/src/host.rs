//! Navigation supplied by the embedding app; views never open platform windows directly.
use gpui::App;
/// How many times the app has retired to the background this session.
///
/// Only ever read through [`intend_to_open`] / [`OpenIntent::still_wanted`].
#[derive(Default)]
struct RetireGeneration(u64);

impl gpui::Global for RetireGeneration {}

/// A claim on opening a window, taken where the user asks for it and checked
/// where the window is finally opened (task 17 wave 3b).
///
/// **The gap between the two is the problem.** Several window opens are set in
/// motion by a click but completed by an `await` — the launch-time onboarding
/// branch waits on a backend read, "New Space from Template" waits on a
/// durable write, a cross-space reference waits on an action lookup. A ⌘Q
/// landing inside that gap retires the app, and then the awaited work opens
/// its window anyway: the app comes back to the front and un-retires itself,
/// having been told to go away. The user's last instruction wins instead.
///
/// **`cx.defer`d opens need no ticket.** gpui flushes effects FIFO within one
/// cycle and the retire's own sweep is deferred too, so a defer queued before
/// it runs before it and the sweep drops the open it set going; a defer queued
/// after it belongs to a later instruction. Only work that crosses an `await` can land after
/// the sweep has finished.
///
/// **A missed site degrades to the old behaviour, never to a broken one.**
/// `status_item::window_will_open` still asserts `Regular` from the
/// `base_window_options` choke point, so an unticketed stale open is an
/// unwanted window — not a window with no menu bar. That is why the ticket is
/// an opt-in at the async sites rather than a veto at the choke point: a veto
/// would have to *refuse* opens, and a refusal at a door we failed to sanction
/// means a user clicking "Open Eidola" and getting nothing.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct OpenIntent(u64);

/// Take a ticket for a window open that is about to cross an `await`.
pub fn intend_to_open(cx: &App) -> OpenIntent {
    OpenIntent(cx.try_global::<RetireGeneration>().map_or(0, |g| g.0))
}

impl OpenIntent {
    /// Whether the app has retired since this ticket was taken.
    pub fn still_wanted(self, cx: &App) -> bool {
        self.0 == cx.try_global::<RetireGeneration>().map_or(0, |g| g.0)
    }
}

/// Invalidate every outstanding [`OpenIntent`]. Called synchronously by ⌘Q's
/// retire — the instant the user asks the app to go away, work already in
/// flight toward a window is stale, whatever it does next.
pub fn abandon_pending_opens(cx: &mut App) {
    let next = cx.try_global::<RetireGeneration>().map_or(0, |g| g.0) + 1;
    cx.set_global(RetireGeneration(next));
}

use crate::stores::Stores;
use gpui::AnyWindowHandle;
use std::rc::Rc;

type OpenSpace = Rc<dyn Fn(&mut App, Stores, String)>;
type RaiseSpace = Rc<dyn Fn(&mut App, AnyWindowHandle) -> bool>;
type OpenRecord = Rc<dyn Fn(&mut App, String)>;
type OpenUrl = Rc<dyn Fn(&mut App, String)>;
type KeepsSpace = Rc<dyn Fn(&App, &str) -> bool>;
/// Saves under way, and how they ended.
pub type Saving =
    std::pin::Pin<Box<dyn Future<Output = Result<(), eidola_app_core::error::AppError>>>>;
type SaveAll = Rc<dyn Fn(&mut App) -> Saving>;

/// App-specific destinations for actions emitted by shared views. Desktop opens
/// windows; mobile changes its navigation stack. Install once before opening views.
#[derive(Clone)]
pub struct HostServices {
    pub open_space: OpenSpace,
    pub raise_space: RaiseSpace,
    pub open_record: OpenRecord,
    pub open_url: OpenUrl,
    pub relaunch_args: Rc<dyn Fn() -> Vec<String>>,
    /// Whether the host means to show this space again though no window does.
    pub keeps_space: KeepsSpace,
    /// Save everything a person would miss if the process ended here.
    pub save_all: SaveAll,
}
impl gpui::Global for HostServices {}
impl Default for HostServices {
    fn default() -> Self {
        Self {
            open_space: Rc::new(|_, _, _| {}),
            raise_space: Rc::new(|_, _| false),
            open_record: Rc::new(|_, _| {}),
            open_url: Rc::new(|cx, url| cx.open_url(&url)),
            relaunch_args: Rc::new(Vec::new),
            keeps_space: Rc::new(|_, _| false),
            save_all: Rc::new(|_| Box::pin(async { Ok(()) })),
        }
    }
}
pub fn open_space(cx: &mut App, stores: Stores, id: String) {
    if let Some(host) = cx.try_global::<HostServices>().cloned() {
        (host.open_space)(cx, stores, id);
    }
}
pub fn raise_space(cx: &mut App, handle: AnyWindowHandle) -> bool {
    cx.try_global::<HostServices>()
        .cloned()
        .is_some_and(|host| (host.raise_space)(cx, handle))
}
pub fn open_record(cx: &mut App, id: String) {
    if let Some(host) = cx.try_global::<HostServices>().cloned() {
        (host.open_record)(cx, id);
    }
}
// Only the desktop updater uses process launch arguments.
pub fn relaunch_args(cx: &App) -> Vec<String> {
    cx.try_global::<HostServices>()
        .map_or_else(Vec::new, |host| (host.relaunch_args)())
}

pub fn keeps_space(cx: &App, space_id: &str) -> bool {
    cx.try_global::<HostServices>()
        .is_some_and(|host| (host.keeps_space)(cx, space_id))
}
/// Start saving everything a person would miss if the process ended here.
pub fn save_all(cx: &mut App) -> Saving {
    match cx.try_global::<HostServices>().cloned() {
        Some(host) => (host.save_all)(cx),
        None => Box::pin(async { Ok(()) }),
    }
}

/// Open a link using the embedding host's browser handoff.
pub fn open_url(cx: &mut App, url: String) {
    if let Some(host) = cx.try_global::<HostServices>().cloned() {
        (host.open_url)(cx, url);
    } else {
        cx.open_url(&url);
    }
}
