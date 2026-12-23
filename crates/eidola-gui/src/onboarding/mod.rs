//! The onboarding window — a standalone singleton that walks a new user from
//! zero to a usable, funded account.
//!
//! Unlike the retired chat-window empty states (which this replaces), onboarding
//! is its own window: **one continuous scrolling page** of stacked slides. Only
//! the first slide is present initially; each slide's call-to-action reveals the
//! next slide and animate-scrolls to it. Already-revealed slides can be scrolled
//! back and forth freely.
//!
//! Each slide is sized **by its content**, with a `min_h` of one window so a
//! short slide still reads as a full page and a long one grows and scrolls
//! rather than clipping — its call-to-action sits in normal flow *after* the
//! prose, so it can never overlap the narrative on a small window. (This
//! replaced the previous fixed-window-height slides, whose vertically-centered
//! prose overflowed onto the CTAs and whose mandatory whole-window snap made the
//! overflow unreachable.)
//!
//! **Snapping is proximity, not mandatory** — the behavior of CSS
//! `scroll-snap-type: y proximity`. A *user* gesture that comes to rest **near**
//! a slide boundary glides onto it; one that ends **mid-content** (reading a
//! long slide) stays exactly where the reader left it. The decision is made at
//! finger-lift by [`crate::space_view::nav::proximity_snap_target`] over the
//! live slide-top offsets: a "near" (or a flick beside a boundary) result is
//! driven home by our **own** decaying ease-out glide with the trailing OS
//! momentum **suppressed** (in this gpui pin macOS momentum arrives as `Moved`
//! events with no end signal, so — as in the space view's horizontal branch
//! snap — we re-assert our glide position on each trailing step); a "far" result
//! simply **releases** to the native momentum so the page rests in the content.
//! Programmatic **reveal** and **back** glides always land exactly on their
//! target slide (proximity governs only user gestures).
//!
//! The flow **branches** at "Get started": a new-account path (create → show the
//! id/secret → add credit) or an existing-account path (enter id/secret → verify
//! → add credit). Choosing a different branch upstream truncates and replaces the
//! downstream slides, so the visible flow always reflects the current choice.
//!
//! Styling borrows heavily from the space view: the same Newsreader prose column
//! ([`crate::space_view::prose_style`]) rendered through a disabled
//! `MarkdownEditor`, left-aligned in a centered reading column, with ghost-button
//! CTAs in normal flow beneath the prose.
//!
//! Structure: this module owns the *state* — the reveal machine, the scroll/snap
//! physics, and the async account operations. Each slide's *presentation* (its
//! prose, extras, and CTAs) is a self-contained [`RenderOnce`](gpui::RenderOnce)
//! component in [`slides`], constructed each frame by the [`render_slide`]
//! router with props + callbacks — the gpui analogue of React functional
//! components under a stateful parent.
//!
//! [`render_slide`]: OnboardingView::render_slide

use std::rc::Rc;
use std::time::{Duration, Instant};

use eidola_app_core::error::AppError;
use eidola_app_core::{CheckoutMint, SubscriptionState, TermsDocument};
use gpui::prelude::FluentBuilder as _;
use gpui::{
    AnyElement, App, AppContext, Context, Entity, FocusHandle, Focusable, InteractiveElement,
    IntoElement, IsZero, ParentElement, Pixels, Render, ScrollHandle, SharedString,
    StatefulInteractiveElement, Styled, Subscription, Task, TouchPhase, Window, div, point, px,
};
use gpui_component::{
    ActiveTheme,
    input::InputState,
    scroll::{Scrollbar, ScrollbarMode},
};

use gpui_markdown_editor::MarkdownEditorState;

use crate::actions::CloseWindow;
use crate::plans;
use crate::probe::Probe as _;
use crate::space_view::TITLE_BAR_RESERVE;
use crate::space_view::nav::{ease_out_cubic, proximity_snap_target, snap_duration};
use crate::stores::Stores;
use crate::titlebar;

/// Onboarding is about the seeded gateway: its account is the one Get
/// Started creates or links.
const GATEWAY: &str = eidola_app_core::EIDOLA_BACKEND_ID;

mod slides;

/// The identity of a terms snapshot **for consent purposes**: every document
/// paired with the SHA-256 of the exact text linked for it, sorted so a
/// reordered listing of the same texts stays the same thing to agree to.
///
/// Version numbers are deliberately not part of it — the hash *is* the text,
/// and it is also the half the server matches on when acceptance is
/// submitted, so agreeing and recording are keyed to the same value.
fn consent_fingerprint(documents: &[TermsDocument]) -> Vec<(String, String)> {
    let mut fingerprint: Vec<(String, String)> = documents
        .iter()
        .map(|d| (d.document.clone(), d.sha256.clone()))
        .collect();
    fingerprint.sort();
    fingerprint
}

/// Fraction of the window's content height within which a *released* scroll
/// gesture counts as "near" a slide boundary and snaps onto it (proximity
/// snapping). Beyond this band the page stays where the reader left it, so a
/// long slide can be read without being yanked to the next one. Scales with the
/// window so the feel is consistent across sizes.
const SNAP_PROXIMITY_FRACTION: f32 = 0.25;

/// One page of the onboarding flow. The set that is *visible* is
/// [`OnboardingView::revealed`]; conditional slides only appear once the
/// upstream choice that leads to them is made.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Slide {
    /// "Pause here" — Eidola is not the same as the hosted assistants.
    Pause,
    /// "Eidola is your tool" — the CD-era sovereignty analogy.
    Tool,
    /// "Your control" — no operator can read, retain, or change it.
    Control,
    /// "Your responsibility" — models are fallible; effects are yours.
    Responsibility,
    /// "Get started" — the branch point (new vs. existing account).
    GetStarted,
    /// New-account branch: agree to terms, create an anonymous account.
    CreateAccount,
    /// New-account branch: the freshly-minted id + secret to save.
    NewAccount,
    /// Existing-account branch: enter id + secret, check the balance.
    ExistingAccount,
    /// Either branch: choose a plan / add credit.
    Purchase,
}

/// Why a credential check could not confirm an account.
///
/// **A value, not a sentence.** `i18n::apply` refreshes every window, so a
/// formatted string held here would repaint in the old language until
/// something else replaced it — the rule the space window's typed `AppError`
/// already states (`AGENTS.md` → Localization). The words are chosen at render
/// by [`verify_error_copy`].
#[derive(Clone, Debug)]
pub enum VerifyFailure {
    /// One of the two fields was left blank. Refused here, before any request:
    /// half a credential can confirm nothing.
    MissingCredentials,
    /// The request was made and the account was not confirmed.
    Refused(AppError),
}

/// Why a checkout link was not opened. Same rule as [`VerifyFailure`]: the view
/// holds what happened and [`checkout_error_copy`] chooses the words.
#[derive(Clone, Debug)]
pub enum CheckoutFailure {
    /// The link came back minted for credentials this profile no longer holds,
    /// so it was discarded rather than opened — funding an account the reader
    /// has walked away from is the outcome that prevents.
    StaleMint,
    /// The mint itself failed.
    Refused(AppError),
}

/// An in-flight vertical snap glide of the page toward a slide boundary.
#[derive(Clone, Debug)]
struct VSnap {
    from_y: f32,
    to_y: f32,
    start: Instant,
    duration: Duration,
}

pub struct OnboardingView {
    stores: Stores,
    focus_handle: FocusHandle,
    _subs: Vec<Subscription>,
    /// The flow has been left and waits for the space it hands off to.
    leaving: bool,

    /// Revealed slides, in order. Always starts as `[Slide::Pause]`.
    revealed: Vec<Slide>,
    /// One prose editor per revealed slide, minted, kept current and pruned by
    /// [`OnboardingView::sync_prose`].
    ///
    /// **View-owned, because the body is localized.** It used to be
    /// element-owned (`use_keyed_state` inside the slide component), which is
    /// the right shape for text that never moves — but `use_keyed_state` seeds
    /// once and `i18n::apply` replaces no state, so a locale change would leave
    /// every slide reading in the language the window opened in. This module's
    /// own rule already covers it: state the view has to *write* is lifted.
    prose: std::collections::HashMap<Slide, Entity<MarkdownEditorState>>,

    // -- Account creation (new-account branch) ----------------------------
    /// The documents this reader affirmatively agreed to, as the
    /// `(document, sha256)` pairs that were on screen when the agreement box
    /// was checked. `None` = not checked.
    ///
    /// **Deliberately not a `bool`.** "The box is checked" is a claim about
    /// *particular text*, and a bare flag outlives the snapshot it was
    /// checked for: step back to "Get started", return to this slide while a
    /// new version has been published, and the refreshed snapshot would be
    /// created against consent given for the previous one. Holding what was
    /// agreed to makes that state unrepresentable rather than something each
    /// future refresh site has to remember to clear — the box reads as
    /// checked exactly while this still matches the snapshot in hand, and
    /// [`OnboardingView::consented_terms`] is the only way to obtain the
    /// value creation submits.
    agreed_to: Option<Vec<(String, String)>>,
    creating: bool,
    /// The freshly created (id, secret) to present on [`Slide::NewAccount`].
    created: Option<(SharedString, SharedString)>,
    /// Why creation was refused, as the typed error itself — the words are
    /// chosen at render, never frozen here (see [`VerifyFailure`]).
    create_error: Option<AppError>,
    create_task: Option<Task<()>>,

    // -- Existing-account verification ------------------------------------
    id_input: Entity<InputState>,
    secret_input: Entity<InputState>,
    /// The placeholders the two fields were last seeded with. They live inside
    /// the field's own state rather than being chosen at render, so a locale
    /// change has to push new ones in — the find bar's rule.
    seeded_placeholders: Option<(SharedString, SharedString)>,
    verifying: bool,
    /// `Ok(available_credits)` once verified, or why it could not be.
    verify_result: Option<Result<i64, VerifyFailure>>,
    verify_task: Option<Task<()>>,

    // -- Checkout (purchase slide) ----------------------------------------
    checkout_pending: Option<String>,
    checkout_error: Option<CheckoutFailure>,
    checkout_task: Option<Task<()>>,

    // -- Scroll + snap -----------------------------------------------------
    /// Each revealed slide's own focus, taken when the reader is brought to
    /// it, so a screen reader reads the new slide and Tab starts within it.
    slide_focus: std::collections::HashMap<Slide, FocusHandle>,
    page_scroll: ScrollHandle,
    /// The in-flight decaying glide to a slide boundary — our *own* momentum
    /// curve (an ease-out from the release position), started at finger-lift or
    /// on a reveal. `None` while the page is free under the user's finger.
    snap: Option<VSnap>,
    /// True from finger-lift (`TouchPhase::Ended`) until the next gesture starts:
    /// we own the scroll. In this gpui pin the OS delivers post-lift **momentum**
    /// as `Moved` events with no end signal, and would otherwise drift the page
    /// off the target — so while owning we **suppress** it, re-asserting our
    /// glide/pin position on every trailing momentum step (mirrors the space
    /// view's `reassert_horizontal`). A fresh `Started` releases ownership.
    owning: bool,
    /// The resting offset the current glide lands on, held after the glide
    /// completes so trailing momentum can't nudge the page off the slide.
    pinned_y: Option<f32>,
    /// The last finger-drag step (px) — the release velocity for the flick
    /// decision at lift.
    last_dy: Pixels,
    /// A slide index to bring the reader to on the next render (set when a slide
    /// is revealed; consumed in render where `window` is available).
    pending_scroll: Option<usize>,
}

impl OnboardingView {
    pub fn new(stores: Stores, window: &mut Window, cx: &mut Context<Self>) -> Self {
        let focus_handle = cx.focus_handle();
        let placeholders = (
            crate::i18n::msg::onboarding_account_id_placeholder(cx),
            crate::i18n::msg::onboarding_account_secret_placeholder(cx),
        );
        let id_input = cx.new(|cx| InputState::new(window, cx).placeholder(placeholders.0.clone()));
        let secret_input =
            cx.new(|cx| InputState::new(window, cx).placeholder(placeholders.1.clone()));

        // Closing the window, however it closes, leaves the account setup
        // its steps entered: a gateway they turned on goes off again unless
        // an account came of them.
        cx.on_release(|this: &mut Self, cx| {
            this.stores.account.read(cx).leave_account_setup(GATEWAY);
        })
        .detach();
        let _subs = vec![
            cx.observe(&stores.account, |_, _, cx| cx.notify()),
            cx.observe(&stores.config, |_, _, cx| cx.notify()),
        ];

        let first = cx.focus_handle();
        window.focus(&first, cx);

        Self {
            stores,
            focus_handle,
            _subs,
            leaving: false,
            revealed: vec![Slide::Pause],
            prose: std::collections::HashMap::new(),
            agreed_to: None,
            creating: false,
            created: None,
            create_error: None,
            create_task: None,
            id_input,
            secret_input,
            seeded_placeholders: Some(placeholders),
            verifying: false,
            verify_result: None,
            verify_task: None,
            checkout_pending: None,
            checkout_error: None,
            checkout_task: None,
            slide_focus: [(Slide::Pause, first)].into(),
            page_scroll: ScrollHandle::new(),
            snap: None,
            owning: false,
            pinned_y: None,
            last_dy: px(0.),
            pending_scroll: None,
        }
    }

    // -- Test seams --------------------------------------------------------

    /// The view's focus handle (behavior tests dispatch actions through it).
    pub fn focus_handle(&self) -> FocusHandle {
        self.focus_handle.clone()
    }

    /// The currently revealed slides, in order.
    pub fn revealed(&self) -> Vec<Slide> {
        self.revealed.clone()
    }

    /// Glide the page to a revealed slide by index — the back arrow's action.
    /// Public so behavior tests can drive the same path the arrow's click takes.
    #[doc(hidden)]
    pub fn scroll_to_slide(&mut self, index: usize, window: &mut Window, cx: &mut Context<Self>) {
        self.go_to(index, window, cx);
    }

    /// Bring the reader to a slide: the page glides to it and the keyboard goes
    /// with it.
    fn go_to(&mut self, index: usize, window: &mut Window, cx: &mut Context<Self>) {
        self.glide_to_index(index, window, cx);
        if let Some(slide) = self.revealed.get(index) {
            let focus = self
                .slide_focus
                .entry(*slide)
                .or_insert_with(|| cx.focus_handle());
            window.focus(focus, cx);
        }
    }

    /// The resting offset the current glide lands on (test seam for the snap).
    #[doc(hidden)]
    pub fn pinned_y_for_test(&self) -> Option<f32> {
        self.pinned_y
    }

    /// The measured content-space top of each revealed slide (test seam for the
    /// size-to-content / min-height-and-grow contract). Requires a prior paint
    /// so the child bounds are populated.
    #[doc(hidden)]
    pub fn slide_tops_for_test(&self, window: &Window) -> Vec<f32> {
        self.slide_tops(window)
    }

    /// Whether an account-create request is in flight — on a stub store the
    /// request stops at the no-core guard, so this marker is what says the
    /// view decided to create at all.
    #[doc(hidden)]
    pub fn creating_for_test(&self) -> bool {
        self.creating
    }

    /// Whether the agreement box reads as checked — i.e. whether this
    /// reader's consent still covers the snapshot in hand.
    #[doc(hidden)]
    pub fn agreed_for_test(&self, cx: &App) -> bool {
        self.consented_terms(cx).is_some()
    }

    /// The freshly-created account id + secret, if account creation succeeded.
    #[doc(hidden)]
    pub fn created_for_test(&self) -> Option<(String, String)> {
        self.created
            .as_ref()
            .map(|(id, secret)| (id.to_string(), secret.to_string()))
    }

    /// The last verification result (Ok(balance) / why not), if any.
    #[doc(hidden)]
    pub fn verify_result_for_test(&self) -> Option<Result<i64, VerifyFailure>> {
        self.verify_result.clone()
    }

    /// What the reader is told about the last credential check, in the active
    /// locale — the render's own reading, so a test that switches locale
    /// without re-emitting the failure proves nothing was cached.
    #[doc(hidden)]
    pub fn verify_message_for_test(&self, cx: &App) -> Option<SharedString> {
        match self.verify_result.as_ref()? {
            Ok(available) => Some(crate::i18n::msg::onboarding_verified_balance(
                cx,
                *available,
                plans::format_credits(cx, *available),
            )),
            Err(failure) => Some(verify_error_copy(failure, cx)),
        }
    }

    /// What the reader is told about the last refused checkout, in the active
    /// locale.
    #[doc(hidden)]
    pub fn checkout_message_for_test(&self, cx: &App) -> Option<SharedString> {
        Some(checkout_error_copy(self.checkout_error.as_ref()?, cx))
    }

    /// What the reader is told about a refused account creation, in the active
    /// locale — the same call the render makes. The typed error's own English
    /// text for every variant but one: [`AppError::AccountNotSaved`] has a
    /// sentence of its own, because it carries the only copy of a secret.
    #[doc(hidden)]
    pub fn create_message_for_test(&self, cx: &App) -> Option<String> {
        self.create_error.as_ref().map(|e| create_error_copy(e, cx))
    }

    /// Where an unsaved account's credential was also written, in the active
    /// locale — the same call the render makes.
    #[doc(hidden)]
    pub fn create_recovery_file_for_test(&self, cx: &App) -> Option<SharedString> {
        self.create_error
            .as_ref()
            .and_then(|e| create_recovery_file_copy(e, cx))
    }

    /// The prose a slide carries, in the active locale — the same call the
    /// render makes, so the two cannot disagree about which message a slide
    /// shows.
    #[doc(hidden)]
    pub fn slide_body_for_test(slide: Slide, cx: &App) -> SharedString {
        slides::slide_body(slide, cx)
    }

    /// What a revealed slide's editor is actually holding — the buffer the
    /// reader sees, not the message it should be showing. The two agree only
    /// while `sync_prose` keeps pushing.
    #[doc(hidden)]
    pub fn slide_prose_for_test(&self, slide: Slide, cx: &App) -> Option<String> {
        Some(self.prose.get(&slide)?.read(cx).value().to_string())
    }

    /// Record a refused creation without a backend, so a test can watch what
    /// the reader is told about it.
    #[doc(hidden)]
    pub fn set_create_error_for_test(&mut self, error: AppError, cx: &mut Context<Self>) {
        self.create_error = Some(error);
        cx.notify();
    }

    /// The existing-account input editors (tests set their values directly).
    #[doc(hidden)]
    pub fn existing_inputs_for_test(&self) -> (Entity<InputState>, Entity<InputState>) {
        (self.id_input.clone(), self.secret_input.clone())
    }

    // -- Reveal / snap state machine --------------------------------------

    /// Reveal `next` immediately after `after`, truncating any slides that were
    /// revealed past `after` for a *different* choice — so re-choosing a branch
    /// upstream replaces the stale downstream slides. Idempotent when `next`
    /// already follows `after` (just re-scrolls to it). Animate-scrolls to the
    /// revealed slide.
    pub fn reveal(&mut self, after: Slide, next: Slide, cx: &mut Context<Self>) {
        let Some(pos) = self.revealed.iter().position(|s| *s == after) else {
            return;
        };
        let target = pos + 1;
        if self.revealed.get(target) != Some(&next) {
            self.revealed.truncate(target);
            self.revealed.push(next);
        }
        // Reaching the plans is the moment this window needs to know whether
        // the account already subscribes — the "existing account" branch can
        // arrive here with one, and the server refuses a second. Nothing on
        // the bus carries this (it is a live read that persists nothing), so
        // the reveal is where it is asked for.
        if next == Slide::Purchase {
            self.stores
                .account
                .update(cx, |s, cx| s.refresh_subscription(GATEWAY, cx));
        }
        // The consent slide must show the versions creation will submit, so
        // the snapshot is fetched when the slide is revealed rather than held
        // from launch — the fresher it is, the less chance the server refuses
        // it as stale on the way back out.
        if next == Slide::CreateAccount {
            self.stores
                .account
                .update(cx, |s, cx| s.refresh_terms(GATEWAY, cx));
        }
        self.pending_scroll = Some(target);
        cx.notify();
    }

    /// The content-space y of each revealed slide's top (ascending, `[0] == 0`),
    /// read from the live child bounds of the scroll container — so it copes
    /// with slides taller than the window and with variable heights. Falls back
    /// per-slide to the previous slide's bottom (a just-revealed slide whose own
    /// bounds haven't painted yet inherits its predecessor's measured bottom),
    /// and finally to a one-window stride before the first paint.
    fn slide_tops(&self, window: &Window) -> Vec<f32> {
        let content_h = crate::chrome::content_size(window).height.as_f32();
        let base = self.page_scroll.bounds().top().as_f32();
        let mut tops = Vec::with_capacity(self.revealed.len());
        for i in 0..self.revealed.len() {
            let t = if let Some(b) = self.page_scroll.bounds_for_item(i) {
                b.top().as_f32() - base
            } else if i == 0 {
                0.0
            } else {
                // Not yet painted (freshly revealed): its top is the previous
                // slide's bottom, or one stride past the previous top.
                self.page_scroll
                    .bounds_for_item(i - 1)
                    .map(|b| b.bottom().as_f32() - base)
                    .unwrap_or_else(|| tops[i - 1] + content_h)
            };
            tops.push(t);
        }
        tops
    }

    /// Take over the scroll and drive our own decaying glide to slide `index`:
    /// mark ownership (so trailing OS momentum is suppressed), pin the resting
    /// offset, and start the ease-out. Used for a reveal and for the back arrow
    /// (programmatic, always exact), and for a proximity finger-lift settle.
    fn glide_to_index(&mut self, index: usize, window: &mut Window, cx: &mut Context<Self>) {
        let content_h = crate::chrome::content_size(window).height.as_f32();
        if content_h <= 0.0 {
            return;
        }
        let tops = self.slide_tops(window);
        let to_y = -tops.get(index).copied().unwrap_or(index as f32 * content_h);
        let from_y = self.page_scroll.offset().y.as_f32();
        self.owning = true;
        self.pinned_y = Some(to_y);
        let dist = (to_y - from_y).abs();
        if dist < 0.5 || cx.reduce_motion() {
            let off = self.page_scroll.offset();
            self.page_scroll.set_offset(point(off.x, px(to_y)));
            self.snap = None;
            cx.notify();
            return;
        }
        self.snap = Some(VSnap {
            from_y,
            to_y,
            start: Instant::now(),
            duration: snap_duration(dist, content_h),
        });
        self.drive_snap(window, cx);
    }

    /// One frame of the active glide: ease the offset toward the target and, if
    /// not yet arrived, schedule the next frame.
    fn drive_snap(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let Some(a) = self.snap.clone() else { return };
        let t = (a.start.elapsed().as_secs_f32() / a.duration.as_secs_f32().max(f32::EPSILON))
            .clamp(0.0, 1.0);
        let y = a.from_y + (a.to_y - a.from_y) * ease_out_cubic(t);
        let off = self.page_scroll.offset();
        self.page_scroll.set_offset(point(off.x, px(y)));
        if t >= 1.0 {
            self.snap = None;
        } else {
            let entity = cx.entity();
            window.on_next_frame(move |window, cx| {
                entity.update(cx, |this, cx| this.drive_snap(window, cx));
            });
        }
        cx.notify();
    }

    /// While we own the scroll, re-assert our authoritative position (the live
    /// glide point, or the settled pin) over whatever the OS momentum just
    /// applied to the handle — so the trailing momentum can't drift the page off
    /// the target. Mirrors the space view's `reassert_horizontal`.
    fn reassert_scroll(&self) {
        let y = if let Some(a) = self.snap.as_ref() {
            let t = (a.start.elapsed().as_secs_f32() / a.duration.as_secs_f32().max(f32::EPSILON))
                .clamp(0.0, 1.0);
            a.from_y + (a.to_y - a.from_y) * ease_out_cubic(t)
        } else if let Some(p) = self.pinned_y {
            p
        } else {
            return;
        };
        let off = self.page_scroll.offset();
        self.page_scroll.set_offset(point(off.x, px(y)));
    }

    // -- Account operations ------------------------------------------------

    /// Leave onboarding through one of its deliberate exits (skip / done /
    /// later), landing the user in the app.
    ///
    /// At launch onboarding opens *instead of* a blank space (see `run`), so
    /// the exit has to open the space it stood in for — otherwise a finished
    /// flow leaves no window at all: macOS would linger dock-only, and Linux
    /// quits outright the moment the last window closes (gpui's own
    /// `QuitMode::Default`, plus `run`'s `on_window_closed`). Only when this
    /// *is* the last window, though — opened from the Eidola menu there's
    /// already a window behind it, and a surprise second blank space is not
    /// what "Later" means.
    ///
    /// Order is load-bearing: open first, close second. gpui runs the
    /// quit-on-empty check as a window is torn down, and builds a new window
    /// on a later turn, so onboarding closes only once the space window is
    /// among the app's. Until then it stays, and asking to leave again does
    /// nothing.
    fn leave(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        if self.leaving {
            return;
        }
        if cx.windows().len() <= 1 {
            self.leaving = true;
            let onboarding = window.window_handle();
            crate::open_new_space_window_then(cx, self.stores.clone(), move |cx| {
                onboarding
                    .update(cx, |_, window, _| window.remove_window())
                    .ok();
            });
            return;
        }
        window.remove_window();
    }

    /// The account-free path: disable the `eidola` backend (recorded in the
    /// DB, so launch stops auto-opening onboarding) and leave. Asks then
    /// route only to on-device / self-configured backends; the choice
    /// reverses any time in Settings → Backends (or by walking this flow
    /// again from the Eidola menu).
    pub fn skip_account(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        self.stores
            .backends
            .update(cx, |s, cx| s.set_enabled("eidola".into(), false, cx));
        self.leave(window, cx);
    }

    /// Record or withdraw agreement to the documents **currently on screen**.
    ///
    /// Checking the box binds consent to that snapshot; any later snapshot it
    /// does not match leaves the box unchecked, because agreement to one text
    /// is not agreement to another. Checking with nothing loaded records
    /// nothing — there is no text to have agreed to, which is why the
    /// checkbox is inert in that state rather than storing an empty consent.
    pub fn set_agreement(&mut self, checked: bool, cx: &mut Context<Self>) {
        let fingerprint = if checked {
            self.stores
                .account
                .read(cx)
                .terms(GATEWAY)
                .value()
                .map(|docs| consent_fingerprint(docs))
        } else {
            None
        };
        self.agreed_to = fingerprint;
        cx.notify();
    }

    /// The documents this reader agreed to **and that are still the ones in
    /// hand** — `None` when no snapshot is loaded, the box is unchecked, or
    /// the snapshot moved since it was checked.
    ///
    /// One predicate, two readers: the CTA's enabled state and
    /// [`OnboardingView::begin_create`] both go through it, so "the button
    /// is live" and "there is something to submit" cannot disagree, and
    /// stale consent lands in the same disabled state as no consent at all.
    /// It is re-evaluated at the click, not cached from the render, so a
    /// refresh landing between the two is caught too.
    fn consented_terms(&self, cx: &App) -> Option<Vec<TermsDocument>> {
        let documents = self.stores.account.read(cx).terms(GATEWAY).value()?.clone();
        let agreed_to = self.agreed_to.as_ref()?;
        (*agreed_to == consent_fingerprint(&documents)).then_some(documents)
    }

    /// Create an anonymous account (new-account branch). On success, store the
    /// id/secret, refresh config + balances, and reveal the "Your new account"
    /// slide; on failure, surface the error inline.
    ///
    /// Creation carries **the snapshot this reader agreed to**, and gets it
    /// from `consented_terms` — the same predicate that lit the button — so
    /// there is no path that submits documents the agreement did not cover.
    pub fn begin_create(&mut self, cx: &mut Context<Self>) {
        // An account created but not saved is on screen with the only copy of
        // its secret; another attempt would replace that with its own result.
        if self.creating || matches!(self.create_error, Some(AppError::AccountNotSaved { .. })) {
            return;
        }
        let Some(accepted_terms) = self.consented_terms(cx) else {
            return;
        };
        self.creating = true;
        self.create_error = None;
        cx.notify();

        let Some(rx) = self
            .stores
            .account
            .read(cx)
            .request_account_create(GATEWAY, accepted_terms)
        else {
            // Stub / no backend: the in-flight marker is the observable state.
            return;
        };
        self.create_task = Some(cx.spawn(async move |this, cx| {
            let res = rx.await.unwrap_or_else(|_| {
                Err(AppError::Internal {
                    message: "account creation task cancelled".into(),
                })
            });
            let _ = this.update(cx, |this, cx| {
                this.creating = false;
                this.create_task = None;
                match res {
                    Ok(created) => {
                        this.created = Some((created.id.into(), created.secret.into()));
                        this.stores.config.update(cx, |c, cx| c.refresh(cx));
                        this.forget_account_scoped_view_state();
                        this.stores.account.update(cx, |s, cx| {
                            s.refresh_prices(GATEWAY, cx);
                            s.refresh_balances(GATEWAY, cx);
                            // The account this machine speaks for has just
                            // changed — drop what the last one owned and read
                            // the new one's standing.
                            s.account_identity_changed(GATEWAY, cx);
                        });
                        this.reveal(Slide::CreateAccount, Slide::NewAccount, cx);
                    }
                    Err(e) => this.create_error = Some(e),
                }
                cx.notify();
            });
        }));
    }

    /// Verify the entered existing-account credentials (existing-account branch).
    /// On success the credentials are linked and the balance is shown; on failure
    /// the config is left untouched (the store rolls the write back) and an
    /// honest message is shown.
    pub fn begin_verify(&mut self, cx: &mut Context<Self>) {
        if self.verifying {
            return;
        }
        let id = self.id_input.read(cx).value().trim().to_string();
        let secret = self.secret_input.read(cx).value().trim().to_string();
        if id.is_empty() || secret.is_empty() {
            self.verify_result = Some(Err(VerifyFailure::MissingCredentials));
            cx.notify();
            return;
        }
        self.verifying = true;
        self.verify_result = None;
        cx.notify();

        let Some(rx) = self
            .stores
            .account
            .read(cx)
            .request_verify_account(GATEWAY, id, secret)
        else {
            return;
        };
        self.verify_task = Some(cx.spawn(async move |this, cx| {
            let res = rx.await.unwrap_or_else(|_| {
                Err(AppError::Internal {
                    message: "verification task cancelled".into(),
                })
            });
            let _ = this.update(cx, |this, cx| this.finish_verify(res, cx));
        }));
    }

    /// Land a credential check. Public so behavior tests drive the same path
    /// the request's own task does.
    pub fn finish_verify(
        &mut self,
        res: Result<eidola_app_core::BalancesResult, AppError>,
        cx: &mut Context<Self>,
    ) {
        self.verifying = false;
        self.verify_task = None;
        match res {
            Ok(balances) => {
                let available = balances.available;
                self.stores.config.update(cx, |c, cx| c.refresh(cx));
                self.forget_account_scoped_view_state();
                self.stores.account.update(cx, |s, cx| {
                    s.set_balances(GATEWAY, balances, cx);
                    s.refresh_prices(GATEWAY, cx);
                    // Linking a *different* account changes whose
                    // subscription this is, and an Account pane already on
                    // screen has no other trigger to re-read: nothing on the
                    // bus invalidates that cell and activation only fires on
                    // a pane change.
                    s.account_identity_changed(GATEWAY, cx);
                });
                self.verify_result = Some(Ok(available));
            }
            Err(e) => self.verify_result = Some(Err(VerifyFailure::Refused(e))),
        }
        cx.notify();
    }

    /// Open a Stripe checkout for `price_id` in the browser (purchase slide).
    pub fn begin_checkout(&mut self, price_id: String, cx: &mut Context<Self>) {
        if self.checkout_pending.is_some() {
            return;
        }
        self.checkout_pending = Some(price_id.clone());
        self.checkout_error = None;
        cx.notify();

        // The reader can go back from the Purchase slide and link a different
        // account while the request is in flight, so which credentials the
        // mint actually ran under is checked against this profile when the
        // link lands — see `mint_is_current`.
        let Some(rx) = self
            .stores
            .account
            .read(cx)
            .request_checkout(GATEWAY, price_id)
        else {
            return;
        };
        self.checkout_task = Some(cx.spawn(async move |this, cx| {
            let res = rx.await.unwrap_or_else(|_| {
                Err(AppError::Internal {
                    message: "checkout task cancelled".into(),
                })
            });
            let _ = this.update(cx, |this, cx| this.finish_checkout(res, cx));
        }));
    }

    /// Land a checkout mint. Public so behavior tests drive the same path the
    /// request's own task does.
    pub fn finish_checkout(&mut self, res: Result<CheckoutMint, AppError>, cx: &mut Context<Self>) {
        self.checkout_pending = None;
        self.checkout_task = None;
        match res {
            Ok(mint) => {
                if self.mint_is_current(&mint.minted_for, cx) {
                    cx.open_url(&mint.url);
                } else {
                    self.checkout_error = Some(CheckoutFailure::StaleMint);
                }
            }
            Err(e) => self.checkout_error = Some(CheckoutFailure::Refused(e)),
        }
        cx.notify();
    }

    pub fn checkout_error(&self) -> Option<&CheckoutFailure> {
        self.checkout_error.as_ref()
    }

    pub fn checkout_pending(&self) -> Option<&str> {
        self.checkout_pending.as_deref()
    }

    /// Drop the checkout state started for the account being replaced — the
    /// Account pane's rule (see `AccountView::forget_account_scoped_view_state`)
    /// on the surface that owns the other half of it.
    ///
    /// Here the **event** hook is enough where the pane's could not be: this
    /// view is the sole author of an identity change during onboarding (there
    /// is no reset slide), so creating and linking are the whole set. A reader
    /// who pressed a plan, went back, and linked a different account must not
    /// return to a Purchase slide whose row still reads as in flight for the
    /// account they walked away from.
    fn forget_account_scoped_view_state(&mut self) {
        self.checkout_pending = None;
        self.checkout_task = None;
        self.checkout_error = None;
    }

    fn cached_credentials(&self, cx: &App) -> Option<(String, String)> {
        let config = self.stores.config.read(cx);
        let state = config.state()?;
        Some((state.account_id.clone()?, state.account_secret.clone()?))
    }

    /// Mint, refresh and prune the revealed slides' prose editors.
    ///
    /// **The body is pushed on every frame, never seeded once.** A slide's text
    /// is a localized string held in an editor's buffer, and `i18n::apply`
    /// refreshes every window without replacing a byte of view state — so the
    /// comparison here is the whole of what makes a locale change reach the
    /// page. The editors are disabled, so nothing else can move a buffer and an
    /// unchanged locale costs one string comparison per revealed slide.
    ///
    /// Pruning is what the framework used to do for us: re-choosing a branch
    /// truncates `revealed`, and an editor for a slide nobody renders is dead
    /// weight that would also be handed back, stale, if that branch returned.
    fn sync_prose(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        self.prose.retain(|slide, _| self.revealed.contains(slide));
        for slide in self.revealed.clone() {
            let body = slides::slide_body(slide, cx);
            match self.prose.get(&slide) {
                Some(state) => {
                    if state.read(cx).value() != body.as_ref() {
                        state.update(cx, |s, cx| s.set_value(body.to_string(), cx));
                    }
                }
                None => {
                    let state = cx.new(|cx| {
                        let mut s = MarkdownEditorState::new(window, cx);
                        s.set_value(body.to_string(), cx);
                        s
                    });
                    self.prose.insert(slide, state);
                }
            }
        }
    }

    /// Re-seed the credential fields' placeholders when the wording moves. A
    /// placeholder lives inside the field's own state rather than being chosen
    /// at render, so a locale change — which refreshes every window but
    /// replaces no state — would otherwise leave both fields prompting in the
    /// language the window opened in. The find bar's `sync_find_placeholder`
    /// is the same fix on the same shape.
    fn sync_placeholders(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let fresh = (
            crate::i18n::msg::onboarding_account_id_placeholder(cx),
            crate::i18n::msg::onboarding_account_secret_placeholder(cx),
        );
        if self.seeded_placeholders.as_ref() == Some(&fresh) {
            return;
        }
        self.seeded_placeholders = Some(fresh.clone());
        let (id_input, secret_input) = (self.id_input.clone(), self.secret_input.clone());
        id_input.update(cx, |s, cx| s.set_placeholder(fresh.0, window, cx));
        secret_input.update(cx, |s, cx| s.set_placeholder(fresh.1, window, cx));
    }

    /// The Account pane's guard, on the slide that makes the same money
    /// decision (`AccountView::mint_is_current` carries the reasoning): the
    /// mint says which credentials it signed with, and that is compared
    /// against a fingerprint of the config read fresh here, past the
    /// `ConfigStore` cache.
    fn mint_is_current(&self, minted_for: &str, cx: &App) -> bool {
        let fallback = self.cached_credentials(cx);
        self.stores.account.read(cx).mint_is_current(
            GATEWAY,
            minted_for,
            fallback.as_ref().map(|(i, s)| (i.as_str(), s.as_str())),
        )
    }
}

impl Focusable for OnboardingView {
    fn focus_handle(&self, _cx: &gpui::App) -> FocusHandle {
        self.focus_handle.clone()
    }
}

impl Render for OnboardingView {
    fn render(&mut self, window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let theme = cx.theme();
        let bg = theme.background;
        let fg = theme.foreground;
        let font_family = theme.font_family.clone();

        self.sync_placeholders(window, cx);
        self.sync_prose(window, cx);

        // Kick off the animate-scroll to a freshly-revealed slide now that we
        // have `window` (the reveal itself just recorded the target index).
        if let Some(idx) = self.pending_scroll.take() {
            self.go_to(idx, window, cx);
        }

        let revealed = self.revealed.clone();
        let slides = revealed.into_iter().enumerate().map(|(idx, slide)| {
            let inner = self.render_slide(slide, cx);
            let step = crate::i18n::msg::onboarding_step(
                cx,
                (idx + 1) as i64,
                slides::slide_title(slide, cx),
            );
            let region = div()
                .id(("onboarding-slide", idx))
                .when_some(self.slide_focus.get(&slide), |el, focus| {
                    el.track_focus(focus)
                })
                .probe(format!("onboarding/slide/{idx}"), gpui::Role::Region, step)
                .relative()
                .w_full()
                .flex_none();
            // Every slide past the first carries a visible up-chevron "back"
            // affordance (a discoverable alternative to the scroll-back
            // gesture) that glides to the previous slide. Flow sequencing —
            // forward *and* back — lives with the parent, so the back wiring
            // is here rather than on the stateless slide components.
            if idx == 0 {
                region.child(inner)
            } else {
                let on_back: slides::OnClick = Box::new(cx.listener(move |this, _, window, cx| {
                    this.go_to(idx - 1, window, cx);
                }));
                region
                    .child(inner)
                    .child(slides::back_button(idx, on_back, cx))
            }
        });

        // Round all four corners to the CSD frame on Linux (no-op on
        // macOS/SSD) — the same treatment every other window root gets.
        crate::chrome::round_client_corners(div(), window)
            .track_focus(&self.focus_handle)
            .key_context("OnboardingView")
            .on_action(cx.listener(|_, _: &CloseWindow, window, _| {
                window.remove_window();
            }))
            .relative()
            .size_full()
            .bg(bg)
            .font_family(font_family)
            .text_color(fg)
            .child(
                // The scroll container *is* the slide column: the slides are its
                // direct children so `page_scroll` tracks a per-slide child
                // bound (the boundary offsets the proximity snap reads).
                crate::reveal::follow_focus(
                    div(),
                    &self.page_scroll,
                    TITLE_BAR_RESERVE,
                    // The page rests where the keyboard took it, so nothing
                    // may pull it back to a slide's edge.
                    {
                        let view = cx.entity().downgrade();
                        move |_, cx| {
                            view.update(cx, |this, cx| {
                                this.owning = false;
                                this.pinned_y = None;
                                this.snap = None;
                                cx.notify();
                            })
                            .ok();
                        }
                    },
                )
                .id("onboarding-scroll")
                .size_full()
                .flex()
                .flex_col()
                .items_stretch()
                .overflow_y_scroll()
                .track_scroll(&self.page_scroll)
                // While the finger is down the page scrolls natively; at
                // lift we make a *proximity* decision: a rest near a slide
                // boundary (or a flick beside one) is driven home by our own
                // decaying glide with the trailing OS momentum suppressed
                // (each momentum `Moved` re-asserted back onto the glide so
                // it can't drift the page); a rest deep in a slide's content
                // simply releases to the native momentum so the reader keeps
                // their place. A fresh `Started` releases ownership.
                .on_scroll(cx.listener(|this, ev: &gpui::ScrollEvent, window, cx| {
                    match ev.touch_phase {
                        TouchPhase::Started => {
                            this.owning = false;
                            this.pinned_y = None;
                            this.snap = None;
                            this.last_dy = px(0.);
                        }
                        TouchPhase::Moved => {
                            if this.owning {
                                // Post-lift momentum after a *snap* — keep the
                                // page on our glide/pin instead of drifting.
                                cx.stop_propagation();
                                this.reassert_scroll();
                            } else {
                                // Active finger drag (or momentum after a
                                // *release*): let it scroll, and remember the
                                // release velocity for the flick decision.
                                let dy = ev.delta.pixel_delta(window.line_height()).y;
                                if !dy.is_zero() {
                                    this.last_dy = dy;
                                }
                            }
                        }
                        TouchPhase::Ended => {
                            // Finger lifted: proximity decision. Near a
                            // boundary (or a flick beside one) → glide onto
                            // it, owning the scroll to suppress OS momentum;
                            // deep in content → release, leaving the page to
                            // rest under native momentum where the reader is.
                            let content_h = crate::chrome::content_size(window).height.as_f32();
                            if content_h > 0.0 {
                                let tops = this.slide_tops(window);
                                let viewport_top = -this.page_scroll.offset().y.as_f32();
                                let proximity = content_h * SNAP_PROXIMITY_FRACTION;
                                match proximity_snap_target(
                                    &tops,
                                    viewport_top,
                                    this.last_dy.as_f32(),
                                    proximity,
                                ) {
                                    Some(idx) => this.glide_to_index(idx, window, cx),
                                    None => {
                                        // Stay put — release to native momentum.
                                        this.owning = false;
                                        this.pinned_y = None;
                                        this.snap = None;
                                        cx.notify();
                                    }
                                }
                            }
                        }
                        TouchPhase::Cancelled => {
                            // The system took the gesture; it never
                            // committed, so unwind rather than snap —
                            // the same release the "stay put" decision
                            // above performs, minus the proximity choice.
                            this.owning = false;
                            this.pinned_y = None;
                            this.snap = None;
                            this.last_dy = px(0.);
                            cx.notify();
                        }
                    }
                }))
                .children(slides),
            )
            // A right-edge scroll indicator that appears only while scrolling
            // (`ScrollbarMode::Scrolling`) — the built-in gpui-component
            // overlay bound to the same page scroll handle.
            .child(
                div()
                    .absolute()
                    .top_0()
                    .right_0()
                    .bottom_0()
                    .w(px(14.))
                    .child(Scrollbar::vertical(&self.page_scroll).mode(ScrollbarMode::Scrolling)),
            )
            // The titlebar drag band paints last so it wins hit-testing over the
            // slide content beneath the traffic lights.
            .child(titlebar::drag_band(
                "onboarding-titlebar",
                TITLE_BAR_RESERVE,
                window,
                cx,
            ))
    }
}

impl OnboardingView {
    /// The slide router: construct the matching [`slides`] component with its
    /// props — state snapshots plus callbacks back into this view. Flow
    /// sequencing (which slide a CTA reveals next) lives here so the branch
    /// structure is visible in one place; everything a slide *shows* lives on
    /// its component.
    fn render_slide(&self, slide: Slide, cx: &Context<Self>) -> AnyElement {
        // `sync_prose` ran at the head of this render over exactly `revealed`,
        // and the router is only ever called for a revealed slide — so the
        // editor is there.
        let prose = self
            .prose
            .get(&slide)
            .cloned()
            .expect("sync_prose mints an editor for every revealed slide");
        match slide {
            Slide::Pause => slides::Pause {
                prose,
                on_advance: Box::new(
                    cx.listener(|this, _, _, cx| this.reveal(Slide::Pause, Slide::Tool, cx)),
                ),
            }
            .into_any_element(),
            Slide::Tool => slides::Tool {
                prose,
                on_advance: Box::new(
                    cx.listener(|this, _, _, cx| this.reveal(Slide::Tool, Slide::Control, cx)),
                ),
            }
            .into_any_element(),
            Slide::Control => slides::Control {
                prose,
                on_advance: Box::new(cx.listener(|this, _, _, cx| {
                    this.reveal(Slide::Control, Slide::Responsibility, cx)
                })),
            }
            .into_any_element(),
            Slide::Responsibility => slides::Responsibility {
                prose,
                on_advance: Box::new(cx.listener(|this, _, _, cx| {
                    this.reveal(Slide::Responsibility, Slide::GetStarted, cx)
                })),
            }
            .into_any_element(),
            Slide::GetStarted => slides::GetStarted {
                prose,
                on_new_account: Box::new(cx.listener(|this, _, _, cx| {
                    this.reveal(Slide::GetStarted, Slide::CreateAccount, cx)
                })),
                on_existing_account: Box::new(cx.listener(|this, _, _, cx| {
                    this.reveal(Slide::GetStarted, Slide::ExistingAccount, cx)
                })),
                on_skip_account: Box::new(
                    cx.listener(|this, _, window, cx| this.skip_account(window, cx)),
                ),
            }
            .into_any_element(),
            Slide::CreateAccount => {
                let (documents, loading_documents, documents_error) = {
                    let terms = self.stores.account.read(cx).terms(GATEWAY);
                    (
                        terms.value().cloned(),
                        terms.is_loading(),
                        // The typed error travels; the sentence is chosen where
                        // it is drawn.
                        terms.error().cloned(),
                    )
                };
                slides::CreateAccount {
                    prose,
                    documents,
                    loading_documents,
                    documents_error,
                    // Derived, never stored: the box reads as checked only
                    // while the consent still covers the snapshot on screen.
                    agreed: self.consented_terms(cx).is_some(),
                    creating: self.creating,
                    error: self.create_error.clone(),
                    on_toggle_agree: Box::new(cx.listener(|this, checked: &bool, _, cx| {
                        this.set_agreement(*checked, cx);
                    })),
                    on_create: Box::new(cx.listener(|this, _, _, cx| this.begin_create(cx))),
                    on_retry_documents: Box::new(cx.listener(|this, _, _, cx| {
                        this.stores
                            .account
                            .update(cx, |s, cx| s.refresh_terms(GATEWAY, cx));
                    })),
                }
                .into_any_element()
            }
            Slide::NewAccount => {
                let (id, secret) = self.created.clone().unwrap_or_default();
                slides::NewAccount {
                    prose,
                    id,
                    secret,
                    on_saved: Box::new(cx.listener(|this, _, _, cx| {
                        this.reveal(Slide::NewAccount, Slide::Purchase, cx)
                    })),
                }
                .into_any_element()
            }
            Slide::ExistingAccount => slides::ExistingAccount {
                prose,
                id_input: self.id_input.clone(),
                secret_input: self.secret_input.clone(),
                verifying: self.verifying,
                verify_result: self.verify_result.clone(),
                on_verify: Box::new(cx.listener(|this, _, _, cx| this.begin_verify(cx))),
                on_purchase: Box::new(cx.listener(|this, _, _, cx| {
                    this.reveal(Slide::ExistingAccount, Slide::Purchase, cx)
                })),
                on_done: Box::new(cx.listener(|this, _, window, cx| this.leave(window, cx))),
            }
            .into_any_element(),
            Slide::Purchase => {
                let account = self.stores.account.read(cx);
                let weak = cx.entity().downgrade();
                let on_select: plans::PlanSelectHandler = Rc::new(move |price_id, _window, app| {
                    let _ = weak.update(app, |this, cx| this.begin_checkout(price_id, cx));
                });
                // Only an answered, affirmative read narrows the list; an
                // unanswered or failed one leaves every plan offered and
                // lets the server refuse, which it does honestly. Managing
                // an existing subscription is Settings' job, so this slide
                // says where rather than growing a second door.
                let subscribed = account
                    .subscription(GATEWAY)
                    .value()
                    .is_some_and(|s| s.state == SubscriptionState::Active);
                let prices = account.prices(GATEWAY).value().cloned().unwrap_or_default();
                slides::Purchase {
                    prose,
                    prices: plans::offered_plans(&prices, subscribed),
                    subscribed,
                    loading: account.is_loading(GATEWAY),
                    checkout_pending: self.checkout_pending.clone(),
                    checkout_error: self.checkout_error.clone(),
                    on_select,
                    on_later: Box::new(cx.listener(|this, _, window, cx| this.leave(window, cx))),
                }
                .into_any_element()
            }
        }
    }
}

/// Turn a credential check's failure into the sentence a reader sees.
///
/// The server collapses "no such account" and "wrong secret" into one `401`
/// (so the endpoint cannot be used to discover which account ids exist), so
/// those are indistinguishable here and share one message. Everything else is
/// worded by the shared copy ([`crate::error_copy`]).
pub(crate) fn verify_error_copy(failure: &VerifyFailure, cx: &App) -> SharedString {
    match failure {
        VerifyFailure::MissingCredentials => {
            crate::i18n::msg::onboarding_verify_missing_credentials(cx)
        }
        VerifyFailure::Refused(AppError::Server {
            status: 401 | 403, ..
        }) => crate::i18n::msg::onboarding_verify_unverifiable(cx),
        VerifyFailure::Refused(other) => crate::error_copy::text(other, cx),
    }
}

/// What a refused account creation says, in the reader's locale. An account the
/// server created but this profile could not keep gets its own sentence (the
/// rows beneath it hold the credential); every other refusal is worded by the
/// shared copy.
pub(super) fn create_error_copy(error: &AppError, cx: &App) -> String {
    match error {
        AppError::AccountNotSaved { reason, .. } => {
            crate::i18n::msg::onboarding_create_not_saved(cx, reason.as_str()).to_string()
        }
        other => crate::error_copy::text(other, cx).to_string(),
    }
}

/// Where an unsaved account's credential was also written, said in the
/// reader's locale — `None` when the error is another refusal, or when that
/// write failed too (the rows on screen are then the only copy).
pub(super) fn create_recovery_file_copy(error: &AppError, cx: &App) -> Option<SharedString> {
    let AppError::AccountNotSaved { account, .. } = error else {
        return None;
    };
    let path = account.recovery_file.as_ref()?;
    Some(crate::i18n::msg::onboarding_create_recovery_file(
        cx,
        path.display().to_string(),
    ))
}

/// Turn a refused checkout, or a refused billing portal, into the sentence a
/// reader sees. The stale mint has words of its own: it is a decision the
/// surface made rather than a failure app-core reported.
pub(crate) fn checkout_error_copy(failure: &CheckoutFailure, cx: &App) -> SharedString {
    match failure {
        CheckoutFailure::StaleMint => crate::i18n::msg::onboarding_checkout_stale_mint(cx),
        CheckoutFailure::Refused(e) => crate::error_copy::text(e, cx),
    }
}
