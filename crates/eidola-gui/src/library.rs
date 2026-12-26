//! Library window — the book's table of contents. Lists the user's spaces
//! (most recently active first), reopens one on click, and quietly reveals two
//! ghost buttons on hover: a pencil that starts an inline rename and an × that
//! archives.
//!
//! Design notes: this is deliberately *not* a chat-app sidebar. One prose
//! column, hairline `theme.border` rules between entries, no cards or
//! avatars. Each row is a title (or, for untitled spaces, a muted snippet
//! of the first message) with a right-aligned relative date in `text_sm`
//! muted. An empty library is a single quiet line.

use std::ops::Range;

use eidola_app_core::SpaceInfo;
use gpui::{
    App, AppContext, Context, Entity, FocusHandle, Focusable as _, InteractiveElement, IntoElement,
    ParentElement, Render, SharedString, StatefulInteractiveElement, Styled, Subscription,
    UniformListScrollHandle, Window, actions, div, prelude::FluentBuilder as _, px, rems,
    uniform_list,
};
use gpui_component::RoleOverride;
use gpui_component::{
    ActiveTheme, IconName, Sizable,
    button::{Button, ButtonVariants},
    h_flex,
    input::{Input, InputEvent, InputState},
    v_flex,
};

use crate::actions::CloseWindow;
use crate::error_copy;
use crate::focus::TabRegion as _;
use crate::i18n::fmt::{self, Grain};
use crate::i18n::msg;
use crate::participants::load_error_panel;
use crate::probe::Probe as _;
use crate::stores::{SpacesStore, Stores};

actions!(library, [CancelRename]);

/// Where the roving cursor stands this frame, resolved once per rendered
/// window of rows — see [`LibraryView::cursor_and_reveal`] for the two
/// predicates, and why the ring takes a third.
#[derive(Clone, Copy)]
struct RowFocus {
    /// The row that *is* the cursor: ring identity and a11y focus.
    cursor: Option<usize>,
    /// The row that *draws* the ring — the cursor under keyboard modality.
    ring: Option<usize>,
    /// The row whose hover-gated verbs are revealed.
    revealed: Option<usize>,
}

impl RowFocus {
    fn resolve(view: &LibraryView, window: &Window, cx: &App) -> Self {
        let (cursor, revealed) = view.cursor_and_reveal(window, cx);
        Self {
            cursor,
            // A *programmatic* focus must not paint a keyboard cursor for a
            // pointer user.
            ring: cursor.filter(|_| window.last_input_was_keyboard()),
            revealed,
        }
    }
}

/// Vertical reserve at the top of the window — under the macOS traffic
/// lights, or hosting the Linux CSD window controls + drag strip (same
/// pattern as `space_view::TITLE_BAR_RESERVE`; the window uses the shared
/// transparent titlebar from `lib.rs::transparent_titlebar`).
const TITLE_BAR_RESERVE: gpui::Pixels = crate::titlebar::DRAG_BAND_HEIGHT;

/// Fixed row height for the virtualized listing. Rows are single-line by
/// design (title + relative date), so `uniform_list`'s single-measure layout
/// holds. Matches the former `py_3` single-line row rhythm.
const ROW_H: gpui::Pixels = gpui::px(46.);

pub struct LibraryView {
    stores: Stores,
    spaces: Entity<SpacesStore>,
    /// Index of the row currently under the pointer, for the hover-revealed
    /// archive affordance.
    hovered: Option<usize>,
    /// When `Some`, a rename is in progress for the given space id.  The
    /// `Entity<InputState>` holds the current draft text; the `Subscription`
    /// listens for `InputEvent`s (Enter → commit, Blur → cancel).
    renaming: Option<(String, Entity<InputState>, Vec<Subscription>)>,
    /// Focus handle the root v_flex tracks, so the `CloseWindow` listener is
    /// in the dispatch path (same pattern as `SettingsView`).
    focus_handle: FocusHandle,
    /// Scroll handle for the virtualized listing.
    scroll: UniformListScrollHandle,
    /// **The listing is one tab stop with a roving cursor** — the shape the
    /// space tree already ships, and the only shape a virtualized list can
    /// have. `uniform_list` materializes only the visible window, so a tab stop
    /// per row is a tab order that literally does not contain the rows you
    /// haven't scrolled to: Tab walked off the end of the visible slice and out
    /// of the library. So the list holds focus (this handle, the sole stop of
    /// the `MAIN` region), ↑/↓/Home/End move [`Self::focused_row`] — scrolling
    /// it into view — and Enter opens it. The cursor's row wears the ring and
    /// reveals its verbs (audit S7: gpui suppresses hover entirely under
    /// keyboard modality), and those verbs are ordinary tab stops painted
    /// inside the list, so Tab from the list reaches Rename then Archive for
    /// exactly that row.
    list_focus: FocusHandle,
    /// The roving cursor: which row the keyboard is on. Read through
    /// [`Self::cursor`], never directly — rows come and go under it (an
    /// archive, a bus-driven re-list, a rename that reorders), so the stored
    /// value is clamped at every use rather than chased at every mutation
    /// site. Always meaningful once clamped; it simply isn't *shown* while the
    /// list doesn't hold focus, so entering the listing lands on the first row.
    focused_row: usize,
    /// Test-only: how many times `open_space` has been invoked. Lets the
    /// pencil-propagation regression test prove that clicking the rename pencil
    /// does NOT also trigger the row's open (`open_space` itself defers a real
    /// window open that a behavior test can't easily count).
    open_space_requests: usize,
    /// Test-only: how many times `open_parent` has been invoked — the badge's
    /// own counter, so a test can tell it apart from the row's open.
    open_parent_requests: usize,
    _subscriptions: Vec<Subscription>,
}

impl LibraryView {
    pub fn new(stores: Stores, window: &mut Window, cx: &mut Context<Self>) -> Self {
        let spaces = stores.spaces.clone();
        let _subscriptions = vec![
            cx.observe(&spaces, |_, _, cx| cx.notify()),
            // A control that went away under the keyboard (a message dismissed,
            // a retry that worked, the listing itself once its last row is
            // archived) hands it to the listing, or to the window when there is
            // no listing to stand on.
            cx.on_focus_lost(window, |this, window, cx| {
                let home = if this.cursor(cx).is_some() {
                    this.list_focus.clone()
                } else {
                    this.focus_handle.clone()
                };
                window.focus(&home, cx);
            }),
            // The terms notice reads both ([`Self::terms_to_accept`]).
            cx.observe(&stores.account, |_, _, cx| cx.notify()),
            cx.observe(&stores.backends, |_, _, cx| cx.notify()),
        ];
        spaces.update(cx, |s, cx| s.refresh(cx));

        let focus_handle = cx.focus_handle();
        focus_handle.focus(window, cx);

        Self {
            stores,
            spaces,
            hovered: None,
            renaming: None,
            focus_handle,
            scroll: UniformListScrollHandle::new(),
            list_focus: cx
                .focus_handle()
                .tab_index(crate::focus::region::MAIN)
                .tab_stop(true),
            focused_row: 0,
            open_space_requests: 0,
            open_parent_requests: 0,
            _subscriptions,
        }
    }

    /// The first enabled gateway whose account has terms to accept, and what
    /// to say of it; one already refused over them comes first.
    ///
    /// Read from what app-core last learned from any balance read, its own
    /// background ones included. This window asks the account service
    /// nothing, so opening it says nothing about when the reader is here.
    fn terms_to_accept(&self, cx: &gpui::App) -> Option<(String, SharedString)> {
        let account = self.stores.account.read(cx);
        let gateways = self.stores.backends.read(cx).enabled_gateways();
        let known = || {
            gateways
                .iter()
                .filter_map(|b| Some((&b.id, account.account_terms(&b.id)?)))
        };
        if let Some((id, _)) = known().find(|(_, t)| t.required) {
            return Some((id.clone(), msg::library_terms_outstanding(cx)));
        }
        known().find_map(|(id, t)| {
            let first = t.upcoming.iter().min_by_key(|t| t.required_at)?;
            let notice = msg::library_terms_upcoming(cx, fmt::date_utc(cx, first.required_at));
            Some((id.clone(), notice))
        })
    }

    /// The focus handle the view tracks. Exposed so behavior tests can
    /// dispatch actions through it the same way real keystrokes would.
    pub fn focus_handle(&self) -> FocusHandle {
        self.focus_handle.clone()
    }

    /// Test-only: force the hover state so snapshots can render the archive
    /// affordance.
    #[doc(hidden)]
    pub fn set_hovered_for_test(&mut self, hovered: Option<usize>) {
        self.hovered = hovered;
    }

    /// Apply a hover transition for row `idx`. On hover-true the row becomes the
    /// hovered one; on hover-false we clear **only if `idx` is still the hovered
    /// row**. gpui doesn't order `on_hover` events across rows: moving the cursor
    /// up the list, the row being *left* can fire `on_hover(false)` *after* the
    /// row being *entered* fired `on_hover(true)`, so an unconditional clear
    /// would wipe the new row's hover (the × flickering off when moving up the
    /// list). Driven by the row's `on_hover` listener; exposed for behavior
    /// tests so they can replay that out-of-order sequence directly.
    pub fn set_row_hover(&mut self, idx: usize, hovering: bool, cx: &mut Context<Self>) {
        if hovering {
            self.hovered = Some(idx);
        } else if self.hovered == Some(idx) {
            self.hovered = None;
        }
        cx.notify();
    }

    /// The row index currently hovered, if any. Exposed for behavior tests.
    pub fn hovered_row(&self) -> Option<usize> {
        self.hovered
    }

    /// The **effective** cursor: clamped into the current listing, and `None`
    /// when the library is empty. Deriving it on read is what keeps a
    /// shrinking listing honest — archive the last row while the cursor is on
    /// it and the cursor lands on the new last row, rather than pointing one
    /// past the end where Enter is dead and no row draws the ring.
    fn cursor(&self, cx: &App) -> Option<usize> {
        self.spaces
            .read(cx)
            .list()
            .len()
            .checked_sub(1)
            .map(|last| self.focused_row.min(last))
    }

    /// The listing's roving-focus key map: ↑/↓ move the cursor, Home/End take
    /// its ends, Enter opens the row it sits on. Returns `true` when it
    /// consumed the press.
    ///
    /// Gated on the **list itself** holding focus, not on containing it: once
    /// Tab has moved on to the cursor row's Rename or Archive verb, that verb
    /// owns the keyboard — gpui fires its activation on key *up*, and a
    /// listener here would otherwise also open the space on the key *down* of
    /// the very same press.
    fn handle_list_key(
        &mut self,
        ev: &gpui::KeyDownEvent,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> bool {
        if !self.list_focus.is_focused(window) || ev.keystroke.modifiers.modified() {
            return false;
        }
        let count = self.spaces.read(cx).list().len();
        let (Some(last), Some(cursor)) = (count.checked_sub(1), self.cursor(cx)) else {
            return false;
        };
        let target = match ev.keystroke.key.as_str() {
            "up" => cursor.saturating_sub(1),
            "down" => (cursor + 1).min(last),
            "home" => 0,
            "end" => last,
            "enter" => {
                let Some(space) = self.spaces.read(cx).list().get(cursor) else {
                    return false;
                };
                let id = space.id.clone();
                self.open_space(id, cx);
                return true;
            }
            _ => return false,
        };
        self.focus_row(target, cx);
        true
    }

    /// Move the roving cursor to `idx` and scroll it into view. The scroll is
    /// what makes one tab stop equivalent to a per-row one: an off-screen row
    /// is materialized by the list before it can be read.
    fn focus_row(&mut self, idx: usize, cx: &mut Context<Self>) {
        self.focused_row = idx;
        self.scroll.scroll_to_item(idx, gpui::ScrollStrategy::Top);
        cx.notify();
    }

    /// **Two questions, two predicates** — `(cursor, revealed)`, and the row
    /// render reads exactly this pair, so the rule has one statement.
    ///
    /// The *cursor* — the ring and the row's focus identity — belongs to the row
    /// only while the list **itself** holds focus: Tab moving on to that row's
    /// Rename verb makes the verb the focused element, and it paints its own
    /// ring, so keeping the row's would be two focus indications for one focus
    /// (and would report a row as focused while the real focus is a button
    /// inside it). The *reveal* stays on `contains_focused`, because the verbs
    /// must not vanish out from under the Tab that just reached them.
    fn cursor_and_reveal(&self, window: &Window, cx: &App) -> (Option<usize>, Option<usize>) {
        let cursor = self.cursor(cx);
        (
            self.list_focus
                .is_focused(window)
                .then_some(cursor)
                .flatten(),
            self.list_focus
                .contains_focused(window, cx)
                .then_some(cursor)
                .flatten(),
        )
    }

    /// Test seam: whether the listing holds the window's focus — what ending an
    /// inline rename must hand back.
    #[doc(hidden)]
    pub fn list_is_focused_for_test(&self, window: &Window) -> bool {
        self.list_focus.is_focused(window)
    }

    /// Test seam over [`Self::cursor_and_reveal`] — the same computation the
    /// rows render from, so pinning it pins the render.
    #[doc(hidden)]
    pub fn cursor_and_reveal_for_test(
        &self,
        window: &Window,
        cx: &App,
    ) -> (Option<usize>, Option<usize>) {
        self.cursor_and_reveal(window, cx)
    }

    /// Test seam: where the roving cursor effectively sits.
    #[doc(hidden)]
    pub fn focused_row_for_test(&self, cx: &App) -> Option<usize> {
        self.cursor(cx)
    }

    /// Archive a space. Called by the hover-revealed × button; public so
    /// behavior tests can exercise the same path without synthesizing mouse
    /// events.
    pub fn archive(&mut self, space_id: String, cx: &mut Context<Self>) {
        self.spaces.update(cx, |s, cx| s.archive(space_id, cx));
    }

    /// Open the given space in a new chat window. Deferred so the window
    /// opens after the current update cycle completes.
    pub fn open_space(&mut self, space_id: String, cx: &mut Context<Self>) {
        self.open_space_requests += 1;
        let stores = self.stores.clone();
        cx.defer(move |cx: &mut App| {
            crate::open_space_window(cx, stores, space_id);
        });
    }

    /// Open the conversation a delegated one was opened from — the parent
    /// badge's click. The same window-open path a row takes, counted
    /// separately so a test can tell "the badge opened the parent" from "the
    /// row opened itself".
    pub fn open_parent(&mut self, parent_space_id: String, cx: &mut Context<Self>) {
        self.open_parent_requests += 1;
        let stores = self.stores.clone();
        cx.defer(move |cx: &mut App| {
            crate::open_space_window(cx, stores, parent_space_id);
        });
    }

    /// Test-only: how many times `open_space` has fired. The pencil-rename
    /// propagation regression test asserts this stays `0` when only the rename
    /// pencil was clicked.
    #[doc(hidden)]
    pub fn open_space_requests_for_test(&self) -> usize {
        self.open_space_requests
    }

    /// Test-only: how many times `open_parent` has fired.
    #[doc(hidden)]
    pub fn open_parent_requests_for_test(&self) -> usize {
        self.open_parent_requests
    }

    /// Begin inline rename for the given space.  Creates an `InputState` seeded
    /// with the current title (or empty for untitled spaces), subscribes to its
    /// events, and triggers a re-render so the row shows the input field.
    pub fn begin_rename(
        &mut self,
        space_id: String,
        current_title: Option<String>,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        // If already renaming the same space, do nothing.
        if self
            .renaming
            .as_ref()
            .map(|(id, _, _)| id == &space_id)
            .unwrap_or(false)
        {
            return;
        }
        let initial = current_title.unwrap_or_default();
        let input_state = cx.new(|cx| InputState::new(window, cx).default_value(&initial));
        // Focus the input so the user can type immediately.
        input_state.update(cx, |s, cx| s.focus(window, cx));

        let subs = vec![cx.subscribe_in(
            &input_state,
            window,
            |this, _, ev: &InputEvent, window, cx| match ev {
                InputEvent::PressEnter { .. } => this.commit_rename(window, cx),
                InputEvent::Blur => this.cancel_rename(window, cx),
                _ => {}
            },
        )];
        self.renaming = Some((space_id, input_state, subs));
        cx.notify();
    }

    /// Commit the in-progress rename — write the new title to the store and
    /// close the input.
    pub fn commit_rename(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        if let Some((space_id, input_state, _)) = self.renaming.take() {
            let title = input_state.read(cx).value().to_string();
            let title = title.trim().to_string();
            if !title.is_empty() {
                self.spaces
                    .update(cx, |s, cx| s.rename(space_id, title, cx));
            }
            self.return_focus_to_list(&input_state, window, cx);
        }
        cx.notify();
    }

    /// Cancel an in-progress rename without persisting anything.
    pub fn cancel_rename(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        if let Some((_, input, _)) = self.renaming.take() {
            self.return_focus_to_list(&input, window, cx);
        }
        cx.notify();
    }

    /// Hand focus back to the listing after an inline rename ends — but only
    /// if the rename's input still **held** it.
    ///
    /// `begin_rename` focuses the row's input, and ending the session removes
    /// that input, so without this the window keeps a handle whose element is
    /// gone: the dispatch tree has no node for it, the roving keys reach
    /// nothing, and `focus_next` restarts the walk from the top of the window.
    /// The same cure as `RecordView::close_detail`, for the same reason.
    ///
    /// The guard is what makes it safe to call from every exit. `Blur` ends a
    /// session precisely *because* focus went somewhere else — refocusing there
    /// would drag it back out of whatever the user just clicked. Enter and
    /// Escape end it while the input still has focus, which is the case that
    /// needs rescuing.
    fn return_focus_to_list(
        &mut self,
        input: &Entity<InputState>,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        if input.read(cx).focus_handle(cx).is_focused(window) {
            window.focus(&self.list_focus, cx);
        }
    }

    /// The id of the space currently being renamed, if any. Used by
    /// `render_row` to decide whether to show the input or the static title;
    /// also exposed for behavior tests.
    pub fn renaming_space_id(&self) -> Option<&str> {
        self.renaming.as_ref().map(|(id, _, _)| id.as_str())
    }

    /// Render the visible window of listing rows. Indexer for the virtualized
    /// `uniform_list` — clones only the visible slice from the store, so the
    /// per-frame cost is O(visible), not O(loaded).
    fn render_rows(
        &mut self,
        range: Range<usize>,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> Vec<gpui::AnyElement> {
        let total = self.spaces.read(cx).list().len();
        let visible: Vec<(usize, SpaceInfo)> = self
            .spaces
            .read(cx)
            .list()
            .get(range.clone())
            .map(|slice| range.clone().zip(slice.iter().cloned()).collect())
            .unwrap_or_default();
        let focus = RowFocus::resolve(self, window, cx);
        visible
            .into_iter()
            .map(|(idx, space)| {
                self.render_row(idx, &space, total, focus, cx)
                    .into_any_element()
            })
            .collect()
    }

    fn render_row(
        &self,
        idx: usize,
        space: &SpaceInfo,
        total: usize,
        focus: RowFocus,
        cx: &mut Context<Self>,
    ) -> impl IntoElement {
        let theme = cx.theme();
        let is_keyboard_row = focus.cursor == Some(idx);
        // Hover **or** the keyboard cursor: gpui suppresses hover entirely
        // under keyboard modality, so without the second half a keyboard user
        // could reach a row and find its verbs gone (audit S7). This half uses
        // the *reveal* predicate, which survives Tab moving into the verbs.
        let hovered = self.hovered == Some(idx) || focus.revealed == Some(idx);
        let space_id = space.id.clone();
        let archive_id = space.id.clone();
        let rename_id = space.id.clone();
        let rename_title = space.title.clone();
        let is_renaming = self.renaming_space_id() == Some(space.id.as_str());
        // Accessible name for the row: the same text the title column renders.
        let row_label: SharedString = space
            .title
            .clone()
            .or_else(|| space.snippet.clone())
            .map(SharedString::from)
            .unwrap_or_else(|| msg::library_row_untitled(cx));
        let date = SharedString::from(fmt::relative_past(
            cx,
            space.last_activity_at,
            eidola_app_core::now_ms(),
            Grain::Day,
        ));

        // Title content: when this row is being renamed, show the inline
        // input; otherwise show the static title or snippet.
        let title_content: gpui::AnyElement = if is_renaming {
            if let Some((_, input_state, _)) = &self.renaming {
                // Ghost-styled inline input: no border/background chrome,
                // flex_1 so it fills the title column, same font as the row.
                // The Input's own node is the AT surface (it holds the
                // tracked focus handle; `aria_label` names it), so the
                // wrapper is a bounds-only probe for the driver; it takes
                // over the input's flex_1 slot so bounds stay honest.
                div()
                    .id("rename-input-wrap")
                    .probe_bounds(
                        "library/rename-input",
                        gpui::Role::TextInput,
                        msg::library_rename_field(cx),
                    )
                    .flex_1()
                    .flex()
                    .child(
                        Input::new(input_state)
                            .aria_label(msg::library_rename_field(cx))
                            .py(crate::theme::INPUT_PY)
                            .flex_1(),
                    )
                    .into_any_element()
            } else {
                div().flex_1().into_any_element()
            }
        } else {
            let mut title_el = div().flex_1().truncate().child(row_label.clone());
            if space.title.is_none() {
                title_el = title_el.text_color(theme.muted_foreground);
            }
            title_el.into_any_element()
        };

        // Fixed-width reveal slot for the row affordances (pencil then ×), so
        // their hover appearance doesn't shift the date column. Two quiet ghost
        // buttons: the pencil starts the inline rename, the × archives. Both are
        // revealed on hover and hidden while this row is itself being renamed.
        let rename_label = msg::library_row_rename(cx, row_label.to_string());
        let archive_label = msg::library_row_archive(cx, row_label.to_string());
        let mut reveal_slot = h_flex().w_12().gap_1().justify_end();
        if hovered && !is_renaming {
            // **Both-phase propagation block.** Each affordance is wrapped in a
            // slot div that stops propagation on *both* mouse-down and mouse-up
            // (not just the click). The button's own `on_click` already calls
            // `cx.stop_propagation()`, but that only covers the click's mouse-up
            // *bubble* phase — the row records its own `pending_mouse_down` on
            // mouse-DOWN and captures it on the mouse-up *capture* phase, both
            // before the button's bubble click runs (gpui dispatches capture
            // outer→inner, then bubble inner→outer; see gpui `div.rs` paint).
            // Blocking the down stops the row from ever arming its pending
            // click; blocking the up's capture is belt-and-suspenders. This is
            // the structural half of the "pencil both renames and opens the row"
            // race. The other half — `begin_rename` reshaping the row mid-event
            // (title → input, reveal slot hidden) so hitboxes move between down
            // and up — is closed by deferring `begin_rename` (below), so the
            // whole click sequence resolves against the pre-rename layout.
            reveal_slot = reveal_slot
                .child(
                    div()
                        .id(("rename-slot", idx))
                        .probe(
                            format!("library/row/{idx}/rename"),
                            gpui::Role::Button,
                            rename_label.clone(),
                        )
                        .on_click(cx.listener(move |_, _, window, cx| {
                            cx.stop_propagation();
                            let id = rename_id.clone();
                            let title = rename_title.clone();
                            cx.defer_in(window, move |this, window, cx| {
                                this.begin_rename(id, title, window, cx);
                            });
                        }))
                        .debug_selector(move || format!("rename-pencil-{idx}"))
                        .on_mouse_down(
                            gpui::MouseButton::Left,
                            cx.listener(|_, _, _, cx| cx.stop_propagation()),
                        )
                        .on_mouse_up(
                            gpui::MouseButton::Left,
                            cx.listener(|_, _, _, cx| cx.stop_propagation()),
                        )
                        .child(
                            Button::new(("rename-space", idx))
                                .role(RoleOverride::Presentational)
                                .ghost()
                                .xsmall()
                                // The bundled Lucide icon set has no
                                // pencil/`square-pen` glyph; `case-sensitive`
                                // ("Aa") is the quiet text-edit affordance that
                                // reads as "rename this title".
                                .icon(IconName::CaseSensitive)
                                .tooltip(rename_label)
                                .tab_stop(false),
                        ),
                )
                .child(
                    div()
                        .id(("archive-slot", idx))
                        .probe(
                            format!("library/row/{idx}/archive"),
                            gpui::Role::Button,
                            archive_label.clone(),
                        )
                        .on_click(cx.listener(move |this, _, window, cx| {
                            cx.stop_propagation();
                            // The row below takes this one's place, and its
                            // verbs this one's focus — so the keyboard goes
                            // back to the listing, on that row, rather than
                            // onto a second Archive.
                            this.focused_row = idx;
                            window.focus(&this.list_focus, cx);
                            this.archive(archive_id.clone(), cx);
                        }))
                        .debug_selector(move || format!("archive-x-{idx}"))
                        .on_mouse_down(
                            gpui::MouseButton::Left,
                            cx.listener(|_, _, _, cx| cx.stop_propagation()),
                        )
                        .on_mouse_up(
                            gpui::MouseButton::Left,
                            cx.listener(|_, _, _, cx| cx.stop_propagation()),
                        )
                        .child(
                            Button::new(("archive-space", idx))
                                .role(RoleOverride::Presentational)
                                .ghost()
                                .xsmall()
                                .icon(IconName::Close)
                                .tooltip(archive_label)
                                .tab_stop(false),
                        ),
                );
        }

        let mut row = h_flex()
            .id(("space-row", idx))
            // The list holds the keyboard and moves a cursor over its rows, so
            // a row is a *managed descendant*, never a tab stop: the probe of
            // `probe_delegating` (see [`Self::list_focus`]), with when the
            // space was last active as its value.
            .probe_inner(
                format!("library/row/{idx}"),
                gpui::Role::ListItem,
                row_label,
                Some(date.clone()),
                false,
            )
            // `uniform_list` renders only the visible window, so without the
            // set metadata AT sees "6 spaces" in a library of six hundred.
            .aria_position_in_set(idx)
            .aria_size_of_set(total)
            .aria_selected(is_keyboard_row)
            // The active-descendant half of the roving pattern: the focused
            // node is the `List` above, and this row is what AT should report
            // as focused inside it. gpui honours it only when the focused node
            // really is an ancestor of this one, which is exactly the shape
            // here (`uniform_list` contributes no node, so the row's a11y
            // parent *is* the list).
            .when(is_keyboard_row, |d| d.aria_active_descendant())
            // The cursor's ring is drawn here rather than by `focus_visible`,
            // because the focused *element* is the list; this is the row its
            // cursor is on. The modality guard is what keeps a *programmatic*
            // focus (the Record's back-out precedent) from painting a keyboard
            // cursor for a pointer user.
            .when(focus.ring == Some(idx), |d| {
                d.shadow(crate::focus::ring_shadows(crate::focus::ring_colors()))
            })
            .w_full()
            .h(ROW_H)
            .gap_3()
            .items_center()
            .cursor_pointer()
            .on_action(
                cx.listener(|this, _: &CancelRename, window, cx| this.cancel_rename(window, cx)),
            )
            .on_hover(cx.listener(move |this, hovering: &bool, _, cx| {
                this.set_row_hover(idx, *hovering, cx);
            }));

        if !is_renaming {
            // A single click opens the space. Rename is reached via the
            // hover-revealed pencil button (see `reveal_slot`), not a
            // double-click — a single click opens the row immediately, so the
            // second click of a double landed in the new window, making the old
            // double-click trigger unreachable.
            row = row.on_click(cx.listener(move |this, _, _, cx| {
                this.open_space(space_id.clone(), cx);
            }));
        }

        row = row
            .child(title_content)
            .children(self.render_parent_badge(idx, space, hovered && !is_renaming, cx))
            .child(
                div()
                    .text_sm()
                    .whitespace_nowrap()
                    .text_color(theme.muted_foreground)
                    .child(date),
            )
            .child(reveal_slot);

        // Hairline rule between entries — a rule *between*, not a box
        // around, so the first row carries no leading rule.
        if idx > 0 {
            row = row.border_t_1().border_color(theme.border);
        }
        row
    }

    /// The parent-conversation badge: on a row one of the reader's agents
    /// opened from another conversation, it names that conversation and — once
    /// the row is revealed — opens it.
    ///
    /// **The fact is always painted; the affordance is revealed**, which is why
    /// the role changes with it. A delegated row is a conversation the reader
    /// never started, so where it came from has to be readable at rest — but a
    /// tab stop on every row is exactly what a virtualized listing cannot have
    /// (only the materialized window would be in the tab order), and this
    /// listing's answer is one tab stop with a roving cursor whose row reveals
    /// its verbs. So the badge joins the rename and archive verbs in being
    /// interactive only on the revealed row (hover, or the keyboard cursor),
    /// and says which it is: a `Link` where a click will do something, a
    /// `Label` where it is a caption. The alternative — a `Link` role standing
    /// on every row with no handler behind it — is the "activatable-looking
    /// link with no listener" the footnote rail already refuses.
    fn render_parent_badge(
        &self,
        idx: usize,
        space: &SpaceInfo,
        revealed: bool,
        cx: &Context<Self>,
    ) -> Option<impl IntoElement> {
        let parent = space.parent.as_ref()?;
        let theme = cx.theme();
        // The parent's own name where it has one, and a phrase in the reader's
        // language where it has not — this crate chooses the words, because
        // app-core writes no user-facing strings and a title it did write would
        // be read as-is in every language.
        let name: String = match parent.title.as_deref().map(str::trim) {
            Some(t) if !t.is_empty() => t.to_string(),
            _ => msg::library_row_parent_untitled(cx).to_string(),
        };
        let text = msg::library_row_parent(cx, name.clone());
        let badge = div()
            .id(("parent-badge", idx))
            .flex_none()
            .max_w(rems(10.))
            .truncate()
            .text_xs()
            .text_color(theme.muted_foreground);
        Some(if revealed {
            let parent_id = parent.space_id.clone();
            badge
                .probe(
                    format!("library/row/{idx}/parent"),
                    gpui::Role::Link,
                    msg::library_row_parent_open(cx, name),
                )
                .cursor_pointer()
                .text_color(theme.foreground)
                // The both-phase propagation block the row's other affordances
                // take: the row arms its own click on mouse-*down* and captures
                // the mouse-up before any child's bubble click runs, so an
                // `on_click` that stops propagation is not enough on its own —
                // without this, opening the parent would also open this row.
                .on_click(cx.listener(move |this, _, _, cx| {
                    cx.stop_propagation();
                    this.open_parent(parent_id.clone(), cx);
                }))
                .debug_selector(move || format!("parent-badge-{idx}"))
                .on_mouse_down(
                    gpui::MouseButton::Left,
                    cx.listener(|_, _, _, cx| cx.stop_propagation()),
                )
                .on_mouse_up(
                    gpui::MouseButton::Left,
                    cx.listener(|_, _, _, cx| cx.stop_propagation()),
                )
                .child(text)
        } else {
            badge
                .probe(
                    format!("library/row/{idx}/parent"),
                    gpui::Role::Label,
                    text.clone(),
                )
                .child(text)
        })
    }
}

impl Render for LibraryView {
    fn render(&mut self, window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        // Built ahead of the chain: `drag_band` needs `&mut cx` (element-owned
        // arm state), which can't overlap the `theme` borrow below.
        let drag_band =
            crate::titlebar::drag_band("library-titlebar", TITLE_BAR_RESERVE, window, cx);
        let theme = cx.theme();
        let count = self.spaces.read(cx).list().len();
        // A refused space operation — a failed "New Space from Template", or a
        // rename/archive the database would not take — is surfaced here rather
        // than silently discarded by its owning store task. **One banner**: the
        // Library is the window over the whole index, and a second strip for a
        // second verb would only make the page shout.
        let op_error = self
            .spaces
            .read(cx)
            .op_error()
            .map(|e| error_copy::space_refusal(e, cx));
        // The *read's* error is a different question from a write's refusal
        // (STATE.md), so it gets its own two answers below rather than sharing
        // the banner: "we couldn't load your spaces" and "we couldn't refresh
        // them" are the reader's cue to retry, not to acknowledge.
        let index = self.spaces.read(cx).index();
        let load_error = index.error().map(|e| error_copy::text(e, cx));
        let has_listing = index.has_value();

        let mut root = crate::chrome::round_client_corners(v_flex(), window)
            .track_focus(&self.focus_handle)
            .on_action(cx.listener(|_, _: &CloseWindow, window, _| {
                window.remove_window();
            }))
            .relative()
            .size_full()
            .bg(theme.background)
            .text_color(theme.foreground)
            .pt(TITLE_BAR_RESERVE);

        // Chapter-style heading: a small italic label between hairline
        // rules, echoing the chat's chapter delimiters so the library reads
        // as another page of the same book.
        root = root.child(
            h_flex()
                .w_full()
                .items_center()
                .gap_4()
                .px_10()
                .pt_4()
                .pb_2()
                .child(div().h(px(1.)).flex_1().bg(theme.border))
                .child(
                    crate::heading::title(
                        div().id("library-title"),
                        "library/title",
                        msg::library_title(cx),
                    )
                    .text_sm()
                    .italic()
                    .text_color(theme.muted_foreground)
                    .child(msg::library_title(cx)),
                )
                .child(div().h(px(1.)).flex_1().bg(theme.border)),
        );

        // A refused create / rename / archive — a dismissible strip. The store
        // knows which verb was refused; the banner words it, quietly.
        if let Some(err) = op_error {
            root = root.child(
                h_flex()
                    .id("library-op-error")
                    .probe("library/op-error", gpui::Role::Alert, err.clone())
                    .mx_10()
                    .mb_2()
                    .px_3()
                    .py_2()
                    .gap_2()
                    .items_center()
                    .justify_between()
                    .rounded_md()
                    .bg(theme.danger.opacity(0.08))
                    .child(
                        div()
                            .flex_1()
                            .min_w_0()
                            .text_sm()
                            .text_color(theme.danger)
                            .child(err),
                    )
                    .child(
                        div()
                            .id("library-op-error-dismiss")
                            .probe(
                                "library/op-error/dismiss",
                                gpui::Role::Button,
                                msg::library_error_dismiss(cx),
                            )
                            .cursor_pointer()
                            .text_color(theme.muted_foreground)
                            .hover(|s| s.text_color(theme.foreground))
                            .child("×")
                            .on_click(cx.listener(|this, _, _, cx| {
                                this.spaces.update(cx, |s, cx| s.clear_op_error(cx));
                            })),
                    ),
            );
        }

        // Terms to accept, in the page's own quiet colors: it is not about
        // the listing, and nothing here waits on it. It leads to the Account
        // pane and goes once there is nothing left to accept.
        if let Some((gateway, notice)) = self.terms_to_accept(cx) {
            let review = msg::library_terms_review(cx);
            root = root.child(
                v_flex()
                    .id("library-terms")
                    .mx_10()
                    .mb_2()
                    .px_3()
                    .py_2()
                    .gap_1()
                    .text_sm()
                    .rounded_md()
                    .bg(theme.muted)
                    .child(
                        div()
                            .id("library-terms-notice")
                            .probe("library/terms", gpui::Role::Label, notice.clone())
                            .child(notice),
                    )
                    .child(
                        h_flex().child(
                            div()
                                .id("library-terms-review")
                                .probe("library/terms/review", gpui::Role::Button, review.clone())
                                .cursor_pointer()
                                .text_color(theme.link)
                                .hover(|s| s.underline())
                                .child(review)
                                .on_click(move |_, _, cx| {
                                    let gateway = gateway.clone();
                                    cx.defer(move |cx| crate::open_account_settings(cx, &gateway));
                                }),
                        ),
                    ),
            );
        }

        // "Failed is not empty" (STATE.md). A failed *initial* read has no
        // listing to stand on, and `list()` answers `&[]` for it exactly as it
        // does for a real empty Library — so without this branch a read error
        // renders as "Nothing here yet", the friendliest possible lie: it states
        // as fact the one thing we just failed to find out, and offers ⌘N as the
        // only way forward. The shared panel says what happened and offers the
        // door back (the Participants / Space Templates idiom).
        if let Some(err) = &load_error
            && !has_listing
        {
            return root.child(
                h_flex()
                    .flex_1()
                    .w_full()
                    .justify_center()
                    .items_center()
                    .child(load_error_panel(
                        "library/retry",
                        msg::library_failed(cx),
                        err,
                        msg::library_retry(cx),
                        cx,
                        cx.listener(|this, _, _, cx| {
                            this.spaces.update(cx, |s, cx| s.refresh(cx));
                        }),
                    )),
            );
        }

        // A failed *refresh* over a listing we still hold keeps the listing —
        // never a blank page over a page we had — and adds the quiet retry
        // beside it. (Also the shape of an empty-but-stale Library: the rows
        // are honest as of the last read, and the strip says the last read is
        // no longer the last word.)
        if let Some(err) = load_error {
            root = root.child(
                h_flex()
                    .id("library-refresh-error")
                    .probe(
                        "library/refresh-error",
                        gpui::Role::Alert,
                        msg::library_refresh_failed(cx, err.to_string()),
                    )
                    .w_full()
                    .px_10()
                    .pb_2()
                    .justify_center()
                    .child(
                        div()
                            .id("library-refresh-retry")
                            .probe(
                                "library/retry",
                                gpui::Role::Button,
                                msg::library_stale_retry(cx),
                            )
                            .cursor_pointer()
                            .text_xs()
                            .text_color(theme.muted_foreground)
                            .hover(|s| s.text_color(theme.foreground))
                            .child(msg::library_stale_retry(cx))
                            .on_click(cx.listener(|this, _, _, cx| {
                                this.spaces.update(cx, |s, cx| s.refresh(cx));
                            })),
                    ),
            );
        }

        if count == 0 {
            // Empty is an answer too, so it waits for one.
            let words = if has_listing {
                msg::library_empty(cx, crate::actions::primary_chord("N"))
            } else {
                msg::library_loading(cx)
            };
            return root.child(
                h_flex()
                    .flex_1()
                    .w_full()
                    .justify_center()
                    .items_center()
                    .child(
                        div()
                            .id("library-empty")
                            .probe("library/empty", gpui::Role::Label, words.clone())
                            .text_color(theme.muted_foreground)
                            .child(words),
                    ),
            );
        }

        // The listing is virtualized: `uniform_list` renders only the visible
        // window of rows, so frame work is O(visible), not O(loaded). The
        // list self-scrolls; the centering wrapper caps it at the prose
        // measure and keeps it centered like the unvirtualized layout.
        let list = uniform_list(
            "library-list",
            count,
            cx.processor(|this, range: Range<usize>, window, cx| {
                this.render_rows(range, window, cx)
            }),
        )
        .h_full()
        .w_full()
        .px_10()
        .pt_4()
        .track_scroll(&self.scroll);

        // The scroll indicator rides the *list's* right edge, not the window's:
        // a `relative` column capped at the prose measure holds the list plus
        // the overlay strip as siblings, so the indicator appears where the
        // scrollable content actually is on a wide window.
        // The drag band, over the traffic-light reserve, is appended **last**:
        // a blocking hitbox only suppresses hitboxes registered before it (see
        // `crate::overlay`), so a band painted first contains nothing. It is
        // absolute, so flow layout is unaffected either way.
        let root = root.child(drag_band);
        root.child(
            h_flex().w_full().flex_1().min_h_0().justify_center().child(
                div()
                    .id("library-list-wrap")
                    // The listing's container: `uniform_list` itself can't
                    // carry a role (it implements `InteractiveElement` but not
                    // `StatefulInteractiveElement`, where gpui's aria builders
                    // live), so the wrapper that already spans the viewport is
                    // where the `List` parent goes.
                    .probe("library/list", gpui::Role::List, msg::library_list(cx))
                    .tab_region(crate::focus::region::MAIN)
                    // **The listing's single tab stop lives on the element that
                    // carries the role.** `uniform_list` cannot take one
                    // (`InteractiveElement` but not `StatefulInteractiveElement`,
                    // where gpui's aria builders live), so a handle tracked
                    // there focuses a node the AccessKit tree does not contain
                    // — `A11y::set_focus` is a no-op for a node-less element and
                    // `TreeUpdate.focus` falls back to the window root. Tracked
                    // here, focus lands on the `List` node and the cursor row
                    // reports itself as its active descendant. The handle
                    // carries `tab_index(MAIN)` because gpui reads tab order off
                    // the *handle* once one is tracked, and the element's own
                    // `tab_region` index only opens the group.
                    .track_focus(&self.list_focus)
                    .on_key_down(cx.listener(|this, ev: &gpui::KeyDownEvent, window, cx| {
                        if this.handle_list_key(ev, window, cx) {
                            cx.stop_propagation();
                        }
                    }))
                    .relative()
                    .h_full()
                    .w_full()
                    .max_w(rems(34.))
                    .child(list)
                    .child(crate::scrollbar::vertical(
                        "library-scrollbar",
                        &self.scroll,
                        window,
                    )),
            ),
        )
    }
}
