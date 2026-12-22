//! The Record window — the trust door's engine room.
//!
//! Every request the app sends, and what came back, is recorded in the local
//! Turso database by app-core's transport; this window is the door to that
//! raw record. Three sections:
//!
//! - **Attestations** — hardware attestation documents captured per
//!   connection (`attestation` table). Detail: the full raw document,
//!   pretty-printed when it parses as JSON, hex otherwise.
//! - **Requests** — every HTTP request/response pair, with the origin and
//!   route it went to (`request`, joined with `connection` for an attested
//!   one). Detail: raw headers and bodies, selectable, capped at 64 KiB
//!   inline (Copy always yields the full payload). Nothing is withheld:
//!   credentials, tokens and keys appear as they were sent.
//! - **Spending** — the `spend_trail` view: credential → request → action →
//!   space, grouped by credential.
//!
//! Newest first, windowed fetch (`LIMIT/OFFSET` via the app-core Record
//! APIs — the window never loads a whole table). Design language: mono
//! (Menlo) for raw data, the UI font for chrome, hairline rules, no
//! boxes-in-boxes.

use std::ops::Range;

use eidola_app_core::error::AppError;
use eidola_app_core::{
    AttestationDetail, AttestationInfo, RequestDetail, RequestInfo, SpendTrailEntry,
};
use gpui::{
    App, AsyncApp, ClipboardItem, Context, Div, FocusHandle, InteractiveElement, IntoElement,
    ParentElement, Render, ScrollHandle, SharedString, StatefulInteractiveElement, StyleRefinement,
    Styled, Subscription, Task, UniformListScrollHandle, WeakEntity, Window, div,
    prelude::FluentBuilder as _, px, text, uniform_list,
};
use gpui_component::{
    ActiveTheme, StyledExt, h_flex,
    highlighter::HighlightTheme,
    text::{TextView, TextViewStyle},
    v_flex,
};

use crate::actions::CloseWindow;
use crate::bridge;
use crate::copied::{Copied, copied_line};
use crate::error_copy;
use crate::focus::TabRegion as _;
use crate::i18n::fmt::{self, ByteUnits};
use crate::i18n::msg;
use crate::probe::Probe as _;
use crate::stores::Stores;

/// Horizontal clearance for the macOS traffic lights — the section strip
/// doubles as the title bar, same pattern as the old settings tab strip
/// (matches gpui-component's `TITLE_BAR_LEFT_PADDING`).
#[cfg(target_os = "macos")]
const STRIP_LEFT_PAD: gpui::Pixels = gpui::px(80.);
#[cfg(not(target_os = "macos"))]
const STRIP_LEFT_PAD: gpui::Pixels = gpui::px(86.); // clears the chrome "Eidola" menu wordmark

/// Rows fetched per page. The fetch asks for `PAGE + 1` to learn whether a
/// further page exists without a COUNT query.
const PAGE: i64 = 50;

/// Cap on inline-rendered raw payloads. Larger payloads render their first
/// 64 KiB with an honest note; Copy always yields the full data.
const INLINE_CAP: usize = 64 * 1024;

/// Fixed row height for the virtualized listings. `uniform_list` lays every
/// row out at the height of the measured row, so all listing rows — data
/// rows, spending group headers, and the trailing load-more row — share one
/// height. Two text lines (title + subline) plus the original `py_2p5`
/// breathing room land here; the slight tightening of the formerly taller
/// spending group headers is intentional (see AGENTS.md → The Record).
const ROW_H: gpui::Pixels = gpui::px(56.);

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum RecordSection {
    Attestations,
    Requests,
    Spending,
}

impl RecordSection {
    /// Every section, in the order the strip shows them.
    const ALL: [RecordSection; 3] = [
        RecordSection::Attestations,
        RecordSection::Requests,
        RecordSection::Spending,
    ];

    /// The section's stable name, for element ids and probe names.
    fn key(self) -> &'static str {
        match self {
            RecordSection::Attestations => "attestations",
            RecordSection::Requests => "requests",
            RecordSection::Spending => "spending",
        }
    }

    fn label(self, cx: &App) -> SharedString {
        match self {
            RecordSection::Attestations => msg::record_section_attestations(cx),
            RecordSection::Requests => msg::record_section_requests(cx),
            RecordSection::Spending => msg::record_section_spending(cx),
        }
    }
}

/// Why the Record could not show what was asked of it. Held as what happened
/// and worded at render ([`record_error_copy`]).
#[derive(Clone, Debug)]
pub enum RecordError {
    /// A read failed.
    Failed(AppError),
    /// No attestation document has this hash.
    NoAttestation { hash: String },
    /// No request has this id.
    NoRequest { id: String },
}

/// The words for a [`RecordError`], in the reader's language.
pub fn record_error_copy(error: &RecordError, cx: &App) -> SharedString {
    match error {
        RecordError::Failed(error) => error_copy::text(error, cx),
        RecordError::NoAttestation { hash } => msg::error_record_no_attestation(cx, hash.clone()),
        RecordError::NoRequest { id } => msg::error_record_no_request(cx, id.clone()),
    }
}

/// An open detail view: one attestation document or one request/response
/// pair.
pub enum RecordDetail {
    Attestation(AttestationDetail),
    Request(Box<RequestDetail>),
}

/// Which raw part of an entry a payload is: what it is called, and the stable
/// `TextView` element id that lets the keyed `TextViewState` survive and skip
/// re-parsing.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum PayloadKind {
    Document,
    RequestHeaders,
    RequestBody,
    ResponseHeaders,
    ResponseBody,
}

impl PayloadKind {
    fn id(self) -> &'static str {
        match self {
            PayloadKind::Document => "attestation-doc",
            PayloadKind::RequestHeaders => "req-headers",
            PayloadKind::RequestBody => "req-body",
            PayloadKind::ResponseHeaders => "resp-headers",
            PayloadKind::ResponseBody => "resp-body",
        }
    }

    /// What the messages about a payload select on. Never shown.
    fn token(self) -> &'static str {
        match self {
            PayloadKind::Document => "document",
            PayloadKind::RequestHeaders => "request-headers",
            PayloadKind::RequestBody => "request-body",
            PayloadKind::ResponseHeaders => "response-headers",
            PayloadKind::ResponseBody => "response-body",
        }
    }
}

/// One raw payload of an open detail.
struct CachedPayload {
    kind: PayloadKind,
    text: PayloadText,
}

/// What a payload has to show.
enum PayloadText {
    /// The database recorded none.
    NotRecorded,
    /// It was recorded, and has no bytes.
    Empty,
    /// It has bytes, projected for inline display **once**, when the detail is
    /// opened — not on every frame.
    Shown {
        /// The capped text in a markdown code fence, handed to
        /// `TextView::markdown` (stable across frames, so TextView's keyed
        /// `TextViewState` parses it exactly once — see the parse-caching note
        /// in `AGENTS.md`).
        fenced: String,
        /// The complete, uncapped payload — what Copy writes to the clipboard.
        full: String,
        /// Whether `fenced` stops short of `full`, at [`INLINE_CAP`].
        capped: bool,
    },
}

/// Everything about an open detail that is expensive to recompute: the
/// projected/fenced raw payloads (JSON pretty-print, UTF-8, or hex dump,
/// then fenced + capped). Built once via [`DetailCache::build`] when a
/// detail opens; the render path only reads it.
struct DetailCache {
    detail: RecordDetail,
    payloads: Vec<CachedPayload>,
}

impl DetailCache {
    fn build(detail: RecordDetail) -> Self {
        let payloads = match &detail {
            RecordDetail::Attestation(d) => vec![CachedPayload {
                kind: PayloadKind::Document,
                text: body_text(Some(&d.doc)),
            }],
            RecordDetail::Request(d) => vec![
                CachedPayload {
                    kind: PayloadKind::RequestHeaders,
                    text: header_text(d.request_headers.as_deref()),
                },
                CachedPayload {
                    kind: PayloadKind::RequestBody,
                    text: body_text(d.request_body.as_deref()),
                },
                CachedPayload {
                    kind: PayloadKind::ResponseHeaders,
                    text: header_text(d.response_headers.as_deref()),
                },
                CachedPayload {
                    kind: PayloadKind::ResponseBody,
                    text: body_text(d.response_body.as_deref()),
                },
            ],
        };
        Self { detail, payloads }
    }
}

/// Project a raw payload string for display — done once when a detail opens,
/// never per frame.
fn payload_text(full: String) -> PayloadText {
    let shown = cap_inline(&full);
    PayloadText::Shown {
        fenced: fenced(shown),
        capped: shown.len() < full.len(),
        full,
    }
}

/// One row of a virtualized listing, after the rows have been flattened into
/// a display model. The `uniform_list` closure is a dumb indexer over a
/// `Vec<DisplayRow>` — group headers and the trailing load-more affordance
/// survive virtualization because they are precomputed rows, not render-time
/// branches the closure would have to reconstruct from a windowed range.
#[derive(Clone, Copy)]
enum DisplayRow {
    /// A spending group header; the payload is the index (into `rows`) of the
    /// first data row in the group, which carries the credential identity.
    Header(usize),
    /// A data row; the payload indexes into `rows`.
    Data(usize),
    /// The trailing "Load more…" affordance (or its in-flight variant).
    LoadMore,
}

/// Per-section listing state: the rows fetched so far, windowing flags, and
/// the precomputed flat display model the `uniform_list` closure indexes.
struct Listing<T> {
    rows: Vec<T>,
    has_more: bool,
    loaded: bool,
    loading: bool,
    /// Flattened display rows (data rows + spending group headers + an
    /// optional trailing load-more row). Rebuilt on any state change so the
    /// list closure stays O(visible).
    display: Vec<DisplayRow>,
    scroll: UniformListScrollHandle,
    /// **The listing is one tab stop with a roving cursor** — the Library's
    /// shape, and the only one a virtualized list can have (`uniform_list`
    /// materializes only the visible window, so a tab stop per row is a tab
    /// order that cannot contain the rows you haven't scrolled to). The list
    /// tracks this handle; ↑/↓/Home/End move [`Listing::cursor`] and Enter
    /// opens the row it sits on. Per section, so switching sections restores
    /// where you were.
    list_focus: Option<FocusHandle>,
    /// The roving cursor, as a **display** index (the flat model interleaves
    /// spending group headers and the load-more row, and the cursor walks what
    /// is rendered). Read through [`Listing::cursor`], never directly: rows
    /// come and go under it — a refresh, an archive, a shrinking page — so the
    /// stored value is clamped at every use rather than chased at every
    /// mutation site.
    focused_row: usize,
    /// Supersede slot for this section's page fetch. Replacing the `Listing`
    /// (refresh) drops the slot and cancels the in-flight task, so a
    /// superseded fetch can never land late and append stale or duplicate
    /// rows — replace-cancels, no generation counters
    /// (`crates/eidola-gui/STATE.md` → "Concurrency patterns").
    task: Option<Task<()>>,
}

impl<T> Default for Listing<T> {
    fn default() -> Self {
        Self {
            rows: Vec::new(),
            has_more: false,
            loaded: false,
            loading: false,
            display: Vec::new(),
            scroll: UniformListScrollHandle::new(),
            list_focus: None,
            focused_row: 0,
            task: None,
        }
    }
}

impl<T> Listing<T> {
    /// This listing before its first read, under the same focus handle: the
    /// keyboard finds the rows again when they return.
    fn emptied(&mut self) -> Self {
        Self {
            list_focus: self.list_focus.take(),
            ..Self::default()
        }
    }

    /// The **effective** cursor: clamped into the current display model, and
    /// `None` when there is nothing to point at. Deriving it on read is what
    /// keeps a shrinking listing honest without a clamp at every mutation
    /// site — archive the last row while the cursor is on it and the cursor
    /// simply lands on the new last row rather than pointing past the end
    /// (where Enter would be dead and no row would draw the ring).
    fn cursor(&self) -> Option<usize> {
        self.display
            .len()
            .checked_sub(1)
            .map(|last| self.focused_row.min(last))
    }

    /// Whether a trailing load-more row should be appended: when there are
    /// more pages, or a page fetch is currently in flight over existing rows
    /// (the in-flight row is honest — it maps to a real fetch task).
    fn wants_load_more(&self) -> bool {
        !self.rows.is_empty() && (self.has_more || self.loading)
    }

    /// Rebuild the flat display model for the simple sections (attestations,
    /// requests): one `Data` row per fetched row, plus an optional trailing
    /// load-more row.
    fn rebuild_flat_display(&mut self) {
        let mut display: Vec<DisplayRow> = (0..self.rows.len()).map(DisplayRow::Data).collect();
        if self.wants_load_more() {
            display.push(DisplayRow::LoadMore);
        }
        self.display = display;
    }
}

pub struct RecordView {
    stores: Stores,
    section: RecordSection,
    attestations: Listing<AttestationInfo>,
    requests: Listing<RequestInfo>,
    spending: Listing<SpendTrailEntry>,
    /// The open detail, with its raw payloads projected once (not per frame).
    detail: Option<DetailCache>,
    /// Identifier (hash or request id) of a detail fetch in flight.
    detail_pending: Option<String>,
    /// Supersede slot for the detail fetch — one slot for both detail kinds,
    /// so only the *latest* click's result can ever land (replace-cancels),
    /// and closing the detail cancels the fetch outright.
    detail_task: Option<Task<()>>,
    /// The bus reported new Record rows since this window's last (re)fetch.
    /// Surfaces the quiet "new entries — refresh" affordance in the strip;
    /// rows are never mutated under the user's scroll position.
    stale: bool,
    /// `RecordStore` epoch this window last refreshed at.
    seen_epoch: u64,
    /// Keeps the `RecordStore` observation alive for the window's lifetime.
    _record_observer: Subscription,
    error: Option<RecordError>,
    /// The copy button that just copied.
    copied: Copied,
    /// The section tabs' handles, in [`RecordSection::ALL`]'s order: the arrow
    /// keys move between them.
    tab_focus: [FocusHandle; 3],
    /// The body's handle while it is not a listing (an entry, a load, an empty
    /// section) — where the keyboard goes when the listing it stood on gives way
    /// to one of those.
    page_focus: FocusHandle,
    _focus_lost: Subscription,
    /// Tracks the non-virtualized body scroll (detail / pending / empty), so
    /// the right-edge overlay indicator has a handle to bind to. The
    /// virtualized listings each carry their own [`UniformListScrollHandle`].
    detail_scroll: ScrollHandle,
    focus_handle: FocusHandle,
}

impl RecordView {
    pub fn new(stores: Stores, window: &mut Window, cx: &mut Context<Self>) -> Self {
        let focus_handle = cx.focus_handle();
        focus_handle.focus(window, cx);

        // The Record is a window-scoped reader (the doctrine's "Record
        // pattern"): it owns its rows and fetch tasks, and subscribes to the
        // bus — via the RecordStore relay — only to mark itself stale.
        let seen_epoch = stores.record.read(cx).epoch();
        let record_observer = cx.observe(&stores.record, |this, store, cx| {
            if store.read(cx).epoch() > this.seen_epoch && !this.stale {
                this.stale = true;
                cx.notify();
            }
        });

        // Opening an entry, backing out of one and re-reading a section each
        // replace the body under the keyboard. It stays on whatever the body
        // became, which names itself.
        let focus_lost = cx.on_focus_lost(window, |this, window, cx| {
            let body = if this.shows_listing() {
                this.list_focus(cx)
            } else {
                this.page_focus.clone()
            };
            window.focus(&body, cx);
        });

        let mut this = Self {
            stores,
            section: RecordSection::Attestations,
            attestations: Listing::default(),
            requests: Listing::default(),
            spending: Listing::default(),
            detail: None,
            detail_pending: None,
            detail_task: None,
            stale: false,
            seen_epoch,
            _record_observer: record_observer,
            error: None,
            copied: Copied::default(),
            tab_focus: std::array::from_fn(|_| cx.focus_handle().tab_index(0).tab_stop(true)),
            page_focus: cx.focus_handle().tab_index(crate::focus::region::MAIN),
            _focus_lost: focus_lost,
            detail_scroll: ScrollHandle::new(),
            focus_handle,
        };
        this.fetch_page(RecordSection::Attestations, cx);
        this
    }

    /// The focus handle the root tracks — for behavior tests' action
    /// dispatch.
    pub fn focus_handle(&self) -> FocusHandle {
        self.focus_handle.clone()
    }

    pub fn section(&self) -> RecordSection {
        self.section
    }

    pub fn detail(&self) -> Option<&RecordDetail> {
        self.detail.as_ref().map(|c| &c.detail)
    }

    /// Rebuild the spending display model: a group header whenever the
    /// credential nonce changes (rows are time-ordered, so consecutive runs
    /// of one nonce share a header — matching reality), interleaved with the
    /// data rows, plus an optional trailing load-more row.
    fn rebuild_spending_display(&mut self) {
        let mut display: Vec<DisplayRow> = Vec::with_capacity(self.spending.rows.len() + 4);
        let mut prev_nonce: Option<&str> = None;
        for (idx, e) in self.spending.rows.iter().enumerate() {
            if prev_nonce != Some(e.credential_nonce.as_str()) {
                display.push(DisplayRow::Header(idx));
                prev_nonce = Some(e.credential_nonce.as_str());
            }
            display.push(DisplayRow::Data(idx));
        }
        if self.spending.wants_load_more() {
            display.push(DisplayRow::LoadMore);
        }
        self.spending.display = display;
    }

    /// Rebuild the flat display model for whichever section changed.
    fn rebuild_display(&mut self, section: RecordSection) {
        match section {
            RecordSection::Attestations => self.attestations.rebuild_flat_display(),
            RecordSection::Requests => self.requests.rebuild_flat_display(),
            RecordSection::Spending => self.rebuild_spending_display(),
        }
    }

    pub fn detail_pending(&self) -> Option<&str> {
        self.detail_pending.as_deref()
    }

    /// Whether the bus has reported new Record rows since this window's last
    /// (re)fetch.
    pub fn stale(&self) -> bool {
        self.stale
    }

    /// Switch sections. Closes any open detail (cancelling an in-flight
    /// detail fetch); fetches the section's first page on first visit.
    pub fn select_section(&mut self, section: RecordSection, cx: &mut Context<Self>) {
        self.detail = None;
        self.detail_pending = None;
        self.detail_task = None;
        self.error = None;
        self.section = section;
        let loaded = match section {
            RecordSection::Attestations => self.attestations.loaded || self.attestations.loading,
            RecordSection::Requests => self.requests.loaded || self.requests.loading,
            RecordSection::Spending => self.spending.loaded || self.spending.loading,
        };
        if !loaded {
            self.fetch_page(section, cx);
        }
        cx.notify();
    }

    /// Re-fetch from the top. Resets every section — a Record change can
    /// touch any of them, so the stale marker is only honest to clear if all
    /// three re-read (the current one immediately; the others on next
    /// visit). Replacing each `Listing` drops its in-flight fetch task, so a
    /// superseded fetch can never land late and append duplicate rows.
    pub fn refresh(&mut self, cx: &mut Context<Self>) {
        self.attestations = self.attestations.emptied();
        self.requests = self.requests.emptied();
        self.spending = self.spending.emptied();
        self.error = None;
        self.stale = false;
        self.seen_epoch = self.stores.record.read(cx).epoch();
        self.fetch_page(self.section, cx);
        cx.notify();
    }

    /// Fetch the next page of the current section.
    pub fn load_more(&mut self, cx: &mut Context<Self>) {
        self.fetch_page(self.section, cx);
    }

    /// The current section's listing state, by the one accessor the roving
    /// cursor needs (the three `Listing<T>`s have different row types, so the
    /// cursor's `(len, cursor, display row)` view is what gets unified).
    fn listing_shape(&self, section: RecordSection) -> (usize, Option<usize>, Option<DisplayRow>) {
        macro_rules! shape {
            ($l:expr) => {{
                let cursor = $l.cursor();
                (
                    $l.display.len(),
                    cursor,
                    cursor.and_then(|i| $l.display.get(i).copied()),
                )
            }};
        }
        match section {
            RecordSection::Attestations => shape!(self.attestations),
            RecordSection::Requests => shape!(self.requests),
            RecordSection::Spending => shape!(self.spending),
        }
    }

    /// Move the current section's roving cursor and scroll it into view — the
    /// scroll is what materializes an off-screen row, which is what makes one
    /// tab stop equivalent to a per-row one.
    fn focus_row(&mut self, idx: usize, cx: &mut Context<Self>) {
        macro_rules! go {
            ($l:expr) => {{
                $l.focused_row = idx;
                $l.scroll.scroll_to_item(idx, gpui::ScrollStrategy::Top);
            }};
        }
        match self.section {
            RecordSection::Attestations => go!(self.attestations),
            RecordSection::Requests => go!(self.requests),
            RecordSection::Spending => go!(self.spending),
        }
        cx.notify();
    }

    /// The listing's roving-focus key map: ↑/↓ move the cursor, Home/End take
    /// its ends, Enter opens the row it sits on. Returns `true` when it
    /// consumed the press.
    ///
    /// Gated on the list itself holding focus, not on containing it: the
    /// load-more row inside it is an ordinary tab stop whose own activation
    /// fires on key **up**, and a listener here would otherwise fetch a second
    /// page on the key **down** of the same press.
    fn handle_list_key(
        &mut self,
        ev: &gpui::KeyDownEvent,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> bool {
        let focused = match self.section {
            RecordSection::Attestations => &self.attestations.list_focus,
            RecordSection::Requests => &self.requests.list_focus,
            RecordSection::Spending => &self.spending.list_focus,
        };
        if !focused.as_ref().is_some_and(|h| h.is_focused(window)) {
            return false;
        }
        if ev.keystroke.modifiers.modified() {
            return false;
        }
        let (len, cursor, row) = self.listing_shape(self.section);
        let (Some(last), Some(cursor)) = (len.checked_sub(1), cursor) else {
            return false;
        };
        let target = match ev.keystroke.key.as_str() {
            "up" => cursor.saturating_sub(1),
            "down" => (cursor + 1).min(last),
            "home" => 0,
            "end" => last,
            "enter" => {
                self.activate_row(row, cx);
                return true;
            }
            _ => return false,
        };
        self.focus_row(target, cx);
        true
    }

    /// Activate the cursor's row: a data row opens its detail, the load-more
    /// row fetches the next page, a spending group header does nothing (it is
    /// a caption, and saying so by no-op is more honest than skipping over it
    /// while navigating).
    fn activate_row(&mut self, row: Option<DisplayRow>, cx: &mut Context<Self>) {
        let Some(DisplayRow::Data(i)) = row else {
            if matches!(row, Some(DisplayRow::LoadMore)) {
                self.load_more(cx);
            }
            return;
        };
        match self.section {
            RecordSection::Attestations => {
                if let Some(a) = self.attestations.rows.get(i) {
                    let hash = a.hash.clone();
                    self.open_attestation(hash, cx);
                }
            }
            RecordSection::Requests => {
                if let Some(r) = self.requests.rows.get(i) {
                    let id = r.id.clone();
                    self.open_request(id, cx);
                }
            }
            RecordSection::Spending => {
                if let Some(e) = self.spending.rows.get(i) {
                    let id = e.request_id.clone();
                    self.open_request(id, cx);
                }
            }
        }
    }

    /// Test seam: where the current section's roving cursor sits.
    #[doc(hidden)]
    pub fn focused_row_for_test(&self) -> Option<usize> {
        self.listing_shape(self.section).1
    }

    /// Test seam: whether the current section's listing holds the window's
    /// focus — what backing out of a detail restores.
    #[doc(hidden)]
    pub fn listing_is_focused_for_test(&self, window: &Window) -> bool {
        let handle = match self.section {
            RecordSection::Attestations => &self.attestations.list_focus,
            RecordSection::Requests => &self.requests.list_focus,
            RecordSection::Spending => &self.spending.list_focus,
        };
        handle.as_ref().is_some_and(|h| h.is_focused(window))
    }

    /// Test seam: put the window's focus on the current section's listing —
    /// what a Tab into the `MAIN` region does. The handle is minted lazily in
    /// `render_listing`, so this is a no-op until a listing has painted.
    #[doc(hidden)]
    pub fn focus_listing_for_test(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let handle = match self.section {
            RecordSection::Attestations => self.attestations.list_focus.clone(),
            RecordSection::Requests => self.requests.list_focus.clone(),
            RecordSection::Spending => self.spending.list_focus.clone(),
        };
        if let Some(handle) = handle {
            window.focus(&handle, cx);
        }
    }

    fn fetch_page(&mut self, section: RecordSection, cx: &mut Context<Self>) {
        let Some(app_core) = self.stores.app_core() else {
            // Stub stores (tests): rows are installed via the test setters.
            return;
        };
        macro_rules! fetch {
            ($listing:ident, $helper:ident, $section:expr) => {{
                if self.$listing.loading {
                    return;
                }
                self.$listing.loading = true;
                self.error = None;
                // Rebuild now so a fetch over existing rows shows its honest
                // in-flight load-more row (a real task is in flight).
                self.rebuild_display($section);
                let offset = self.$listing.rows.len() as i64;
                let rx = bridge::$helper(app_core, PAGE + 1, offset);
                // The listing owns its fetch (task-as-field): dropping the
                // `Listing` (refresh) cancels the task, so only a fetch
                // against the *current* listing can ever append rows.
                self.$listing.task = Some(cx.spawn(
                    async move |this: WeakEntity<Self>, cx: &mut AsyncApp| {
                        let res = rx.await.unwrap_or_else(|_| {
                            Err(AppError::Internal {
                                message: "record query cancelled".into(),
                            })
                        });
                        let _ = this.update(cx, |this, cx| {
                            this.$listing.task = None;
                            this.$listing.loading = false;
                            this.$listing.loaded = true;
                            match res {
                                Ok(mut rows) => {
                                    this.$listing.has_more = rows.len() as i64 > PAGE;
                                    rows.truncate(PAGE as usize);
                                    this.$listing.rows.extend(rows);
                                }
                                Err(e) => this.error = Some(RecordError::Failed(e)),
                            }
                            this.rebuild_display($section);
                            cx.notify();
                        });
                    },
                ));
            }};
        }
        match section {
            RecordSection::Attestations => {
                fetch!(attestations, list_attestations, RecordSection::Attestations)
            }
            RecordSection::Requests => fetch!(requests, list_requests, RecordSection::Requests),
            RecordSection::Spending => fetch!(spending, spend_trail, RecordSection::Spending),
        }
        cx.notify();
    }

    /// Open an attestation's raw document.
    pub fn open_attestation(&mut self, hash: String, cx: &mut Context<Self>) {
        self.detail_pending = Some(hash.clone());
        self.error = None;
        cx.notify();
        let Some(app_core) = self.stores.app_core() else {
            return;
        };
        let rx = bridge::attestation_detail(app_core, hash.clone());
        // Replace-cancels: assigning the slot drops any in-flight detail
        // fetch, so only the latest click's result can land — no staleness
        // check needed.
        self.detail_task = Some(cx.spawn(
            async move |this: WeakEntity<Self>, cx: &mut AsyncApp| {
                let res = rx.await.unwrap_or_else(|_| {
                    Err(AppError::Internal {
                        message: "record query cancelled".into(),
                    })
                });
                let _ = this.update(cx, |this, cx| {
                    this.detail_task = None;
                    this.detail_pending = None;
                    match res {
                        Ok(Some(d)) => {
                            this.detail = Some(DetailCache::build(RecordDetail::Attestation(d)))
                        }
                        Ok(None) => this.error = Some(RecordError::NoAttestation { hash }),
                        Err(e) => this.error = Some(RecordError::Failed(e)),
                    }
                    cx.notify();
                });
            },
        ));
    }

    /// Open a request's raw request/response pair. Reachable from both the
    /// Requests listing and the Spending trail.
    pub fn open_request(&mut self, id: String, cx: &mut Context<Self>) {
        self.detail_pending = Some(id.clone());
        self.error = None;
        cx.notify();
        let Some(app_core) = self.stores.app_core() else {
            return;
        };
        let rx = bridge::request_detail(app_core, id.clone());
        // Replace-cancels, same as `open_attestation` — one slot covers both
        // detail kinds, so the latest click always wins.
        self.detail_task = Some(cx.spawn(
            async move |this: WeakEntity<Self>, cx: &mut AsyncApp| {
                let res = rx.await.unwrap_or_else(|_| {
                    Err(AppError::Internal {
                        message: "record query cancelled".into(),
                    })
                });
                let _ = this.update(cx, |this, cx| {
                    this.detail_task = None;
                    this.detail_pending = None;
                    match res {
                        Ok(Some(d)) => {
                            this.detail =
                                Some(DetailCache::build(RecordDetail::Request(Box::new(d))))
                        }
                        Ok(None) => this.error = Some(RecordError::NoRequest { id }),
                        Err(e) => this.error = Some(RecordError::Failed(e)),
                    }
                    cx.notify();
                });
            },
        ));
    }

    /// Open a request's detail from *outside* the window — the deep link a
    /// space's trace row follows into the raw exchange behind one tool round
    /// (task 34). Selects the Requests section first, so backing out of the
    /// detail lands on the listing the request belongs to.
    pub fn show_request(&mut self, id: String, cx: &mut Context<Self>) {
        self.select_section(RecordSection::Requests, cx);
        self.open_request(id, cx);
    }

    /// Back from a detail to the section listing. Dropping the detail task
    /// cancels an in-flight fetch, so a slow detail can't reopen after the
    /// user backed out.
    ///
    /// **Focus comes back with you.** Opening a detail replaces the listing, so
    /// the element tracking the section's `list_focus` unmounts while the
    /// window's `focus` still names that handle — a *dead* handle: the dispatch
    /// tree has no node for it, so the roving keys reach nothing, and
    /// `focus_next` finds no tab node and restarts the walk from the top of the
    /// window. (The Back affordance is itself a tab stop, so arriving by
    /// keyboard leaves focus on *it*, which unmounts on the very same press.)
    /// Handing focus back to the listing is both the honest place to be and
    /// what retires the dead handle. It is only *visible* under keyboard
    /// modality — see [`Self::cursor_row`].
    pub fn close_detail(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        self.detail = None;
        self.detail_pending = None;
        self.detail_task = None;
        let handle = self.list_focus(cx);
        window.focus(&handle, cx);
        cx.notify();
    }

    // --- Test setters (stub cores can't drive the async fetches) ---------

    #[doc(hidden)]
    pub fn set_error_for_test(&mut self, error: RecordError, cx: &mut Context<Self>) {
        self.error = Some(error);
        cx.notify();
    }

    /// Test seam: the handle of `section`'s tab, and the body's own.
    #[doc(hidden)]
    pub fn focus_for_test(&self, section: RecordSection) -> (FocusHandle, FocusHandle) {
        (
            self.tab_focus[section as usize].clone(),
            self.page_focus.clone(),
        )
    }

    #[doc(hidden)]
    pub fn set_attestations_for_test(&mut self, rows: Vec<AttestationInfo>, has_more: bool) {
        self.attestations.rows = rows;
        self.attestations.has_more = has_more;
        self.attestations.loaded = true;
        self.attestations.rebuild_flat_display();
    }

    #[doc(hidden)]
    pub fn set_requests_for_test(&mut self, rows: Vec<RequestInfo>, has_more: bool) {
        self.requests.rows = rows;
        self.requests.has_more = has_more;
        self.requests.loaded = true;
        self.requests.rebuild_flat_display();
    }

    #[doc(hidden)]
    pub fn set_spending_for_test(&mut self, rows: Vec<SpendTrailEntry>, has_more: bool) {
        self.spending.rows = rows;
        self.spending.has_more = has_more;
        self.spending.loaded = true;
        self.rebuild_spending_display();
    }

    #[doc(hidden)]
    pub fn set_detail_for_test(&mut self, detail: Option<RecordDetail>) {
        self.detail = detail.map(DetailCache::build);
        self.detail_pending = None;
    }

    /// Test/perf hook: render exactly the visible window of display rows for
    /// the current section and return how many elements were produced. This
    /// is the per-frame work `uniform_list` performs (it calls the same
    /// `render_rows` indexer with the visible range), so it lets a test assert
    /// frame cost is O(visible), independent of the total loaded-row count.
    #[doc(hidden)]
    pub fn render_visible_window_for_test(
        &self,
        range: std::ops::Range<usize>,
        window: &Window,
        cx: &Context<Self>,
    ) -> usize {
        self.render_rows(self.section, range, window, cx).len()
    }

    /// Test hook: the current section's (row count, loading flag) — lets the
    /// stale-fetch replay assert that a refresh during an in-flight fetch
    /// resets the rows and starts a fresh (sole) fetch.
    #[doc(hidden)]
    pub fn listing_state_for_test(&self) -> (usize, bool) {
        match self.section {
            RecordSection::Attestations => {
                (self.attestations.rows.len(), self.attestations.loading)
            }
            RecordSection::Requests => (self.requests.rows.len(), self.requests.loading),
            RecordSection::Spending => (self.spending.rows.len(), self.spending.loading),
        }
    }

    /// Test hook: number of display rows in the current section (data rows +
    /// spending group headers + any trailing load-more row).
    #[doc(hidden)]
    pub fn display_len_for_test(&self) -> usize {
        match self.section {
            RecordSection::Attestations => self.attestations.display.len(),
            RecordSection::Requests => self.requests.display.len(),
            RecordSection::Spending => self.spending.display.len(),
        }
    }
}

// ---------------------------------------------------------------------------
// Rendering
// ---------------------------------------------------------------------------

impl Render for RecordView {
    fn render(&mut self, window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        // Copy the colors out (Hsla is Copy) so no shared borrow of `cx`
        // outlives the &mut reborrows the render helpers need.
        let (bg, fg, muted_fg) = {
            let t = cx.theme();
            (t.background, t.foreground, t.muted_foreground)
        };

        // The body falls into two shapes:
        // - Detail / pending / empty: ordinary flow content inside an
        //   `overflow_y_scroll` container (these never grow with loaded-row
        //   count, so they need no virtualization).
        // - A populated listing: a self-scrolling `uniform_list` placed
        //   directly as the `flex_1` child — its render cost is O(visible),
        //   not O(loaded).
        // Each body shape carries its own scroll handle so the right-edge
        // overlay indicator (shown only while scrolling) binds to the surface
        // the user is actually scrolling: the non-virtualized bodies share
        // `detail_scroll`; each virtualized listing carries its own.
        //
        // The body's landmark: a `List` while a listing renders (the
        // `uniform_list` itself can't carry a role — it implements
        // `InteractiveElement` but not `StatefulInteractiveElement`, where
        // gpui's aria builders live), otherwise a plain named region for the
        // detail / empty / loading shapes.
        let (body_role, body_label) = if self.detail.is_some() {
            (gpui::Role::Region, msg::record_detail(cx))
        } else if self.detail_pending.is_some() {
            (gpui::Role::Region, msg::record_detail_loading(cx))
        } else if self.current_listing_is_empty() {
            (gpui::Role::Region, self.section.label(cx))
        } else {
            (gpui::Role::List, self.section.label(cx))
        };

        // Only a real listing gets the roving handle: a detail / loading /
        // empty body is a `Region`, not a list, and has nothing to rove. It
        // tracks a handle that is no tab stop, for the keyboard to stand on when
        // a listing gives way to it.
        let roves = self.shows_listing();
        let body_focus = if roves {
            self.list_focus(cx)
        } else {
            self.page_focus.clone()
        };

        let (body, scrollbar): (gpui::AnyElement, gpui::AnyElement) = if self.detail.is_some() {
            (
                scroll_wrap(self.render_detail(cx), &self.detail_scroll).into_any_element(),
                crate::scrollbar::vertical("record-scrollbar", &self.detail_scroll, window)
                    .into_any_element(),
            )
        } else if self.detail_pending.is_some() {
            (
                scroll_wrap(
                    div()
                        .px_6()
                        .py_4()
                        .italic()
                        .text_color(muted_fg)
                        .child(msg::record_loading(cx)),
                    &self.detail_scroll,
                )
                .into_any_element(),
                crate::scrollbar::vertical("record-scrollbar", &self.detail_scroll, window)
                    .into_any_element(),
            )
        } else if self.current_listing_is_empty() {
            (
                scroll_wrap(self.render_empty(cx), &self.detail_scroll).into_any_element(),
                crate::scrollbar::vertical("record-scrollbar", &self.detail_scroll, window)
                    .into_any_element(),
            )
        } else {
            let list_scroll = match self.section {
                RecordSection::Attestations => self.attestations.scroll.clone(),
                RecordSection::Requests => self.requests.scroll.clone(),
                RecordSection::Spending => self.spending.scroll.clone(),
            };
            (
                self.render_listing(cx),
                crate::scrollbar::vertical("record-scrollbar", &list_scroll, window)
                    .into_any_element(),
            )
        };

        crate::chrome::round_client_corners(v_flex(), window)
            .track_focus(&self.focus_handle)
            .on_action(cx.listener(|_, _: &CloseWindow, window, _| {
                window.remove_window();
            }))
            .size_full()
            .bg(bg)
            .text_color(fg)
            .child(self.render_strip(window, cx))
            // A `relative` column spanning the scroll viewport holds the body
            // and the overlay indicator as siblings (the indicator must never
            // be a child of the scrolling element, or it scrolls away).
            .child(
                v_flex()
                    .id("record-body")
                    .probe("record/body", body_role, body_label)
                    .tab_region(crate::focus::region::MAIN)
                    .when(roves, |d| {
                        d.on_key_down(cx.listener(|this, ev: &gpui::KeyDownEvent, window, cx| {
                            if this.handle_list_key(ev, window, cx) {
                                cx.stop_propagation();
                            }
                        }))
                    })
                    .track_focus(&body_focus)
                    .relative()
                    .flex_1()
                    .w_full()
                    .min_h_0()
                    .children(self.error_line(cx))
                    .child(body)
                    .child(scrollbar),
            )
    }
}

/// Wrap ordinary (non-virtualized) body content in the scroll container,
/// tracking `handle` so a right-edge overlay indicator can bind to it.
fn scroll_wrap(content: impl IntoElement, handle: &ScrollHandle) -> gpui::Stateful<Div> {
    crate::reveal::follow_focus(div(), handle, px(0.), |_, _| {})
        .id("record-scroll")
        .flex_1()
        .w_full()
        .overflow_y_scroll()
        .track_scroll(handle)
        .child(content)
}

impl RecordView {
    /// Whether the body is a listing with rows, rather than an entry, a load or
    /// an empty section.
    fn shows_listing(&self) -> bool {
        self.detail.is_none() && self.detail_pending.is_none() && !self.current_listing_is_empty()
    }

    /// The tab list's keys: ←/→ choose the neighbouring section, Home/End the
    /// first and last, and the keyboard goes with the choice. Returns `true`
    /// when it consumed the press.
    fn handle_tab_key(
        &mut self,
        ev: &gpui::KeyDownEvent,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> bool {
        if ev.keystroke.modifiers.modified() {
            return false;
        }
        let Some(at) = self.tab_focus.iter().position(|h| h.is_focused(window)) else {
            return false;
        };
        let last = RecordSection::ALL.len() - 1;
        let target = match ev.keystroke.key.as_str() {
            "left" => at.checked_sub(1).unwrap_or(last),
            "right" => (at + 1) % RecordSection::ALL.len(),
            "home" => 0,
            "end" => last,
            _ => return false,
        };
        self.select_section(RecordSection::ALL[target], cx);
        window.focus(&self.tab_focus[target], cx);
        true
    }

    /// The section strip doubles as the title bar — traffic lights to its
    /// left (macOS) or the CSD window controls at its right (Linux), quiet
    /// text sections, an italic wordmark on the right.
    fn render_strip(&self, window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let theme = cx.theme();
        let mut strip = h_flex()
            .w_full()
            .flex_none()
            .h(px(36.))
            .items_center()
            .gap_5()
            .pl(STRIP_LEFT_PAD)
            .pr(px(16.) + crate::chrome::controls_reserve(window))
            .border_b_1()
            .border_color(theme.border);

        for (idx, section) in RecordSection::ALL.into_iter().enumerate() {
            let selected = self.section == section;
            // An open entry covers its section, so the strip quiets it: pressing
            // it is the way back. It is still the section one is in.
            let active = selected && self.detail.is_none();
            let mut label = div()
                .id(section.key())
                .track_focus(&self.tab_focus[idx])
                .probe(
                    format!("record/section/{}", section.key()),
                    gpui::Role::Tab,
                    section.label(cx),
                )
                .aria_selected(selected)
                .aria_position_in_set(idx)
                .aria_size_of_set(RecordSection::ALL.len())
                .text_sm()
                .cursor_pointer()
                .on_click(cx.listener(move |this, _, _, cx| this.select_section(section, cx)))
                .child(section.label(cx));
            if active {
                label = label.text_color(theme.foreground);
            } else {
                label = label
                    .text_color(theme.muted_foreground)
                    .hover(|s| s.text_color(theme.foreground));
            }
            strip = strip.child(label);
        }

        // The bus-driven stale marker surfaces here: the refresh affordance
        // quietly announces that new rows exist, instead of mutating the
        // listing under the user's scroll position (the doctrine's "new
        // entries — refresh" affordance).
        let (refresh_label, refresh_color, refresh_hover) = if self.stale {
            (msg::record_refresh_new(cx), theme.link, theme.link_hover)
        } else {
            (
                msg::record_refresh(cx),
                theme.muted_foreground,
                theme.foreground,
            )
        };
        let strip = strip
            .child(div().flex_1())
            .child(
                div()
                    .id("record-refresh")
                    .probe("record/refresh", gpui::Role::Button, refresh_label.clone())
                    .text_xs()
                    .cursor_pointer()
                    .text_color(refresh_color)
                    .hover(move |s| s.text_color(refresh_hover))
                    .child(refresh_label)
                    .on_click(cx.listener(|this, _, _, cx| this.refresh(cx))),
            )
            .child(
                div()
                    .text_sm()
                    .italic()
                    .text_color(theme.muted_foreground)
                    .child(text!(msg::record_title(cx))),
            );

        // The strip *is* the titlebar: make its empty areas (and gaps between
        // the section tabs) drag the window. The tabs/refresh keep their own
        // clicks — a plain click never arms a move.
        crate::titlebar::make_draggable(
            strip
                .id("record-strip")
                .probe(
                    "record/sections",
                    gpui::Role::TabList,
                    msg::record_sections(cx),
                )
                .on_key_down(cx.listener(|this, ev: &gpui::KeyDownEvent, window, cx| {
                    if this.handle_tab_key(ev, window, cx) {
                        cx.stop_propagation();
                    }
                }))
                .tab_region(crate::focus::region::NAV),
            "record-strip",
            window,
            cx,
        )
    }

    fn list_frame(&self) -> Div {
        v_flex().w_full().px_6().pt_2().pb_8()
    }

    /// What stands where the rows would: that none are recorded, or that they
    /// are being read.
    fn empty_line(&self, text: SharedString, cx: &Context<Self>) -> impl IntoElement {
        let theme = cx.theme();
        div()
            .id("record-empty")
            .probe("record/empty", gpui::Role::Label, text.clone())
            .py_8()
            .w_full()
            .text_color(theme.muted_foreground)
            .child(text)
    }

    /// What went wrong, above whatever the body still shows: a page that would
    /// not load leaves the rows before it standing.
    fn error_line(&self, cx: &Context<Self>) -> Option<gpui::Stateful<Div>> {
        let theme = cx.theme();
        self.error.as_ref().map(|error| {
            let words = record_error_copy(error, cx);
            div()
                .id("record-error")
                .probe_value(
                    "record/error",
                    gpui::Role::Alert,
                    words.clone(),
                    words.clone(),
                )
                .flex_none()
                .px_6()
                .pt_3()
                .text_sm()
                .text_color(theme.danger)
                .child(words)
        })
    }

    // --- Listing dispatch + virtualization --------------------------------

    /// Whether the current section has no data rows yet (so the body should
    /// render the empty/loading state rather than the virtualized list).
    fn current_listing_is_empty(&self) -> bool {
        match self.section {
            RecordSection::Attestations => self.attestations.rows.is_empty(),
            RecordSection::Requests => self.requests.rows.is_empty(),
            RecordSection::Spending => self.spending.rows.is_empty(),
        }
    }

    /// The empty/loading column for the current section (rendered when there
    /// are no rows yet — the populated path is the virtualized list).
    fn render_empty(&self, cx: &Context<Self>) -> Div {
        let (loading, empty) = match self.section {
            RecordSection::Attestations => (
                self.attestations.loading,
                msg::record_empty_attestations(cx),
            ),
            RecordSection::Requests => (self.requests.loading, msg::record_empty_requests(cx)),
            RecordSection::Spending => (self.spending.loading, msg::record_empty_spending(cx)),
        };
        let col = self.list_frame();
        if loading {
            return col.child(self.empty_line(msg::record_loading(cx), cx));
        }
        // "None recorded" is an answer; a read that failed gave none, and the
        // line above this one says so.
        if self.error.is_some() {
            return col;
        }
        col.child(self.empty_line(empty, cx))
    }

    /// Build the virtualized listing for the current section. The
    /// `uniform_list` closure is a dumb indexer over the precomputed
    /// `display` model: it renders only the visible window of rows, so frame
    /// work is O(visible) rather than O(loaded) (the wave-2 bug-3 fix).
    /// The current section's roving-focus handle, minted on demand so
    /// `Listing::default()` stays context-free. It is tracked by the **body
    /// wrapper**, the element that carries the `List` role: `uniform_list`
    /// cannot take a role (`InteractiveElement` but not
    /// `StatefulInteractiveElement`), and a handle tracked on a node-less
    /// element leaves `TreeUpdate.focus` falling back to the window root.
    /// `tab_index(MAIN)` rides the handle because gpui reads tab order off the
    /// handle once one is tracked.
    fn list_focus(&mut self, cx: &mut Context<Self>) -> FocusHandle {
        let slot = match self.section {
            RecordSection::Attestations => &mut self.attestations.list_focus,
            RecordSection::Requests => &mut self.requests.list_focus,
            RecordSection::Spending => &mut self.spending.list_focus,
        };
        slot.get_or_insert_with(|| {
            cx.focus_handle()
                .tab_index(crate::focus::region::MAIN)
                .tab_stop(true)
        })
        .clone()
    }

    fn render_listing(&mut self, cx: &mut Context<Self>) -> gpui::AnyElement {
        let count = match self.section {
            RecordSection::Attestations => self.attestations.display.len(),
            RecordSection::Requests => self.requests.display.len(),
            RecordSection::Spending => self.spending.display.len(),
        };
        let scroll = match self.section {
            RecordSection::Attestations => self.attestations.scroll.clone(),
            RecordSection::Requests => self.requests.scroll.clone(),
            RecordSection::Spending => self.spending.scroll.clone(),
        };
        let section = self.section;

        uniform_list(
            ("record-list", section as usize),
            count,
            cx.processor(move |this, range: Range<usize>, window, cx| {
                this.render_rows(section, range, window, cx)
            }),
        )
        .flex_1()
        .w_full()
        .px_6()
        .pt_2()
        .track_scroll(&scroll)
        .into_any_element()
    }

    /// Mark the row the roving cursor sits on — **applied to the row's own
    /// role-bearing element**, never to a wrapper around it.
    ///
    /// `aria_active_descendant` resolves through the a11y node tree, and gpui
    /// pushes a node only for an element that carries a **role**
    /// (`Element::prepaint`), so a role-less wrapper is invisible there:
    /// `A11y::set_active_descendant`'s `has_node` guard silently drops the
    /// pointer and `TreeUpdate.focus` falls back to the focused list. (The
    /// wrapper did *not* corrupt the ancestry — a node-less element is simply
    /// absent from the a11y stack, so the row's `List` parent was always
    /// correct — but it did give the row a different `GlobalElementId`, and so
    /// a different AccessKit node id, on the frames it was the cursor.)
    ///
    /// The **ring** additionally waits for keyboard modality, because focus can
    /// now reach the listing programmatically (backing out of a detail), and a
    /// pointer user who never asked for a keyboard cursor should not be shown
    /// one. The a11y state is not gated: assistive technology wants to know
    /// where focus is regardless of how it got there.
    fn cursor_row<E>(el: E, cursor: bool, window: &Window) -> E
    where
        E: StatefulInteractiveElement + Styled + Sized,
    {
        if !cursor {
            return el;
        }
        let el = el.aria_active_descendant().aria_selected(true);
        if window.last_input_was_keyboard() {
            el.shadow(crate::focus::ring_shadows(crate::focus::ring_colors()))
        } else {
            el
        }
    }

    /// Render the visible window of display rows for `section`. Each returned
    /// element is exactly [`ROW_H`] tall so `uniform_list`'s single-measure
    /// layout holds.
    fn render_rows(
        &self,
        section: RecordSection,
        range: Range<usize>,
        window: &Window,
        cx: &Context<Self>,
    ) -> Vec<gpui::AnyElement> {
        // The cursor is shown while the **listing itself** holds focus —
        // `is_focused`, not `contains_focused`: Tab moving on to the load-more
        // button inside the list would otherwise leave the row's ring painted
        // beside the button's own, two focus indications for one focus.
        let list_focus = match section {
            RecordSection::Attestations => &self.attestations.list_focus,
            RecordSection::Requests => &self.requests.list_focus,
            RecordSection::Spending => &self.spending.list_focus,
        };
        let keyboard_row = list_focus
            .as_ref()
            .filter(|h| h.is_focused(window))
            .and_then(|_| self.listing_shape(section).1);
        let display = match section {
            RecordSection::Attestations => &self.attestations.display,
            RecordSection::Requests => &self.requests.display,
            RecordSection::Spending => &self.spending.display,
        };
        range
            .filter_map(|dix| display.get(dix).copied().map(|row| (dix, row)))
            .map(|(dix, row)| {
                let cursor = keyboard_row == Some(dix);
                match (section, row) {
                    (RecordSection::Attestations, DisplayRow::Data(i)) => {
                        self.render_attestation_row(dix, i, cursor, window, cx)
                    }
                    (RecordSection::Requests, DisplayRow::Data(i)) => {
                        self.render_request_row(dix, i, cursor, window, cx)
                    }
                    (RecordSection::Spending, DisplayRow::Header(i)) => {
                        self.render_spend_header(i, cursor, window, cx)
                    }
                    (RecordSection::Spending, DisplayRow::Data(i)) => {
                        self.render_spend_row(i, cursor, window, cx)
                    }
                    (_, DisplayRow::LoadMore) => self.render_load_more_row(cursor, window, cx),
                    // No other (section, row) combinations are produced by the
                    // display builders.
                    _ => div().h(ROW_H).into_any_element(),
                }
            })
            .collect()
    }

    /// The `(position, size)` a listing row reports to assistive technology:
    /// its index among the section's **loaded data rows**, and how
    /// many of those there are.
    ///
    /// Deliberately *not* the display index or `display.len()`. The display
    /// model interleaves spending group headers and a trailing load-more
    /// affordance, so those would announce the first spending entry as "2 of
    /// N" and count the button as an extra item. Both display builders push
    /// `Data(idx)` in `rows` order, so the data index is already contiguous.
    ///
    /// `size` is the *loaded* count, not the server-side total: with
    /// `has_more` there are more rows behind the load-more affordance and
    /// gpui offers no way to say "unknown". The loaded count is what the list
    /// actually contains, which is the honest answer available.
    ///
    /// Positions count from zero, as AccessKit's do; each platform's adapter
    /// makes them one-based where that is its convention.
    fn row_set_metadata(&self, section: RecordSection, row_index: usize) -> (usize, usize) {
        let loaded = match section {
            RecordSection::Attestations => self.attestations.rows.len(),
            RecordSection::Requests => self.requests.rows.len(),
            RecordSection::Spending => self.spending.rows.len(),
        };
        (row_index, loaded)
    }

    /// Test-only: the `(position, size)` every data row of the current
    /// section would report, in display order. `aria_*` attributes don't pass
    /// through `.probe()`, so walking the real display model through the real
    /// rule is the only seam that can pin them.
    #[doc(hidden)]
    pub fn row_set_metadata_for_test(&self) -> Vec<(usize, usize)> {
        let display = match self.section {
            RecordSection::Attestations => &self.attestations.display,
            RecordSection::Requests => &self.requests.display,
            RecordSection::Spending => &self.spending.display,
        };
        display
            .iter()
            .filter_map(|row| match row {
                DisplayRow::Data(i) => Some(self.row_set_metadata(self.section, *i)),
                _ => None,
            })
            .collect()
    }

    /// One fixed-height listing row shell: the hover background, click target,
    /// hairline top rule (between rows), and `ROW_H` height shared by every
    /// row kind. `dix` is the display index (so the first *visible* row in a
    /// virtualized window still gets no top rule when it's display row 0).
    fn row_shell(
        &self,
        id: (&'static str, usize),
        dix: usize,
        cx: &Context<Self>,
    ) -> gpui::Stateful<Div> {
        let theme = cx.theme();
        let mut row = v_flex()
            .id(id)
            .w_full()
            .h(ROW_H)
            .justify_center()
            .gap_0p5()
            .cursor_pointer()
            .hover(|s| s.bg(theme.muted.opacity(0.35)));
        if dix > 0 {
            row = row.border_t_1().border_color(theme.border);
        }
        row
    }

    /// The trailing load-more row: a quiet "Load more…" affordance, or — when
    /// a page fetch is in flight — an honest "Loading more…" in-flight row
    /// (it maps to a real task).
    fn render_load_more_row(
        &self,
        cursor: bool,
        window: &Window,
        cx: &Context<Self>,
    ) -> gpui::AnyElement {
        let theme = cx.theme();
        let loading = match self.section {
            RecordSection::Attestations => self.attestations.loading,
            RecordSection::Requests => self.requests.loading,
            RecordSection::Spending => self.spending.loading,
        };
        if loading {
            return Self::cursor_row(
                div().id("loading-more").probe(
                    "record/loading-more",
                    gpui::Role::Label,
                    msg::record_loading_more(cx),
                ),
                cursor,
                window,
            )
            .w_full()
            .h(ROW_H)
            .flex()
            .items_center()
            .text_sm()
            .italic()
            .text_color(theme.muted_foreground)
            .child(msg::record_loading_more(cx))
            .into_any_element();
        }
        Self::cursor_row(
            div().id("load-more").probe(
                "record/load-more",
                gpui::Role::Button,
                msg::record_load_more(cx),
            ),
            cursor,
            window,
        )
        .w_full()
        .h(ROW_H)
        .flex()
        .items_center()
        .text_sm()
        .cursor_pointer()
        .text_color(theme.muted_foreground)
        .hover(|s| s.text_color(theme.foreground))
        .child(msg::record_load_more(cx))
        .on_click(cx.listener(|this, _, _, cx| this.load_more(cx)))
        .into_any_element()
    }

    // --- Attestations -----------------------------------------------------

    fn render_attestation_row(
        &self,
        dix: usize,
        i: usize,
        cursor: bool,
        window: &Window,
        cx: &Context<Self>,
    ) -> gpui::AnyElement {
        let theme = cx.theme();
        let a = &self.attestations.rows[i];
        let hash = a.hash.clone();
        let sub = facts(&[
            match a.pcr_digest.as_deref() {
                Some(d) => msg::record_pcr(cx, truncate_middle(d, 18)),
                None => msg::record_no_pcr(cx),
            },
            msg::record_connections(cx, a.connection_count, fmt::number(cx, a.connection_count)),
            bytes(cx, a.doc_bytes as u64),
            fmt_utc(a.created_at, false).into(),
        ]);
        let (pos, size) = self.row_set_metadata(RecordSection::Attestations, i);
        Self::cursor_row(
            self.row_shell(("attestation", dix), dix, cx)
                .aria_position_in_set(pos)
                .aria_size_of_set(size)
                .probe(
                    format!("record/attestation/{dix}"),
                    gpui::Role::ListItem,
                    msg::record_attestation_name(cx, spoken_hash(&a.hash)),
                ),
            cursor,
            window,
        )
        // The whole hash is still reachable — as the node's value, which
        // AT reads on request rather than as part of the row's name.
        .aria_value(a.hash.clone())
        .aria_description(sub.clone())
        .on_click(cx.listener(move |this, _, _, cx| this.open_attestation(hash.clone(), cx)))
        .child(
            h_flex()
                .w_full()
                .justify_between()
                .items_baseline()
                .gap_4()
                .child(mono(13.).child(SharedString::from(truncate_middle(&a.hash, 44))))
                .child(
                    div()
                        .text_xs()
                        .whitespace_nowrap()
                        .text_color(theme.muted_foreground)
                        .child(SharedString::from(fmt_utc(a.created_at, false))),
                ),
        )
        .child(
            div()
                .text_xs()
                .text_color(theme.muted_foreground)
                .child(sub),
        )
        .into_any_element()
    }

    fn render_attestation_detail(&self, d: &AttestationDetail, cx: &Context<Self>) -> Div {
        let col = self
            .list_frame()
            .child(self.back_row(cx))
            .child(kv_row(
                "hash",
                msg::record_field_hash(cx),
                d.hash.clone(),
                mono(12.),
                cx,
            ))
            .child(kv_row(
                "pcr",
                msg::record_field_pcr(cx),
                d.pcr_digest
                    .clone()
                    .map(SharedString::from)
                    .unwrap_or_else(|| msg::record_no_pcr(cx)),
                mono(12.),
                cx,
            ))
            .child(kv_row(
                "recorded",
                msg::record_field_recorded(cx),
                fmt_utc(d.created_at, true),
                div().text_sm(),
                cx,
            ))
            .child(kv_row(
                "size",
                msg::record_field_size(cx),
                bytes(cx, d.doc.len() as u64),
                div().text_sm(),
                cx,
            ));
        // The payloads are projected + fenced once in `DetailCache::build`;
        // the render path only reads them.
        col.children(self.detail_payload_sections(cx))
    }

    // --- Requests -----------------------------------------------------------

    fn render_request_row(
        &self,
        dix: usize,
        i: usize,
        cursor: bool,
        window: &Window,
        cx: &Context<Self>,
    ) -> gpui::AnyElement {
        let theme = cx.theme();
        let r = &self.requests.rows[i];
        let id = r.id.clone();

        // Status: the honest outcome — HTTP status, or the recorded error,
        // or "no response".
        let (status_text, status_color) = match (r.response_status, r.error.as_deref()) {
            (Some(s), _) if (200..400).contains(&s) => {
                (SharedString::from(s.to_string()), theme.muted_foreground)
            }
            (Some(s), _) => (SharedString::from(s.to_string()), theme.danger),
            (None, Some(_)) => (msg::record_failed(cx), theme.danger),
            (None, None) => (msg::record_no_response(cx), theme.muted_foreground),
        };

        let mut sub_parts: Vec<SharedString> = Vec::new();
        if let Some(t) = r.transport.as_deref() {
            sub_parts.push(t.to_string().into());
        }
        if let Some(d) = r.duration_ms {
            sub_parts.push(msg::record_duration(cx, fmt::number(cx, d)));
        }
        if r.attempt_number > 1 {
            sub_parts.push(msg::record_attempt(cx, fmt::number(cx, r.attempt_number)));
        }
        if let Some(n) = r.credential_nonce.as_deref() {
            sub_parts.push(msg::record_credential(cx, truncate_middle(n, 14)));
        }
        if r.attestation_hash.is_some() {
            sub_parts.push(msg::record_attested(cx));
        }
        if let Some(e) = r.error.as_deref() {
            sub_parts.push(e.to_string().into());
        }
        sub_parts.push(fmt_utc(r.request_at, false).into());
        let sub = facts(&sub_parts);

        let (pos, size) = self.row_set_metadata(RecordSection::Requests, i);
        Self::cursor_row(
            self.row_shell(("request", dix), dix, cx)
                .aria_position_in_set(pos)
                .aria_size_of_set(size)
                .probe_value(
                    format!("record/request/{dix}"),
                    gpui::Role::ListItem,
                    msg::record_request_name(
                        cx,
                        format!("{} {}", r.method, r.path),
                        status_text.to_string(),
                    ),
                    sub.clone(),
                ),
            cursor,
            window,
        )
        .on_click(cx.listener(move |this, _, _, cx| this.open_request(id.clone(), cx)))
        .child(
            h_flex()
                .w_full()
                .justify_between()
                .items_baseline()
                .gap_4()
                .child(mono(13.).child(SharedString::from(format!("{} {}", r.method, r.path))))
                .child(
                    div()
                        .text_xs()
                        .whitespace_nowrap()
                        .text_color(status_color)
                        .child(status_text),
                ),
        )
        .child(
            div()
                .text_xs()
                .text_color(theme.muted_foreground)
                .child(sub),
        )
        .into_any_element()
    }

    fn render_request_detail(&self, d: &RequestDetail, cx: &Context<Self>) -> Div {
        let theme = cx.theme();
        let mut col = self.list_frame().child(self.back_row(cx)).child(kv_row(
            "request",
            msg::record_field_request(cx),
            format!("{} {}", d.method, d.path),
            mono(12.),
            cx,
        ));

        if let Some(base) = d.base_url.as_deref() {
            col = col.child(kv_row(
                "endpoint",
                msg::record_field_endpoint(cx),
                base.to_string(),
                mono(12.),
                cx,
            ));
        }
        if let Some(t) = d.transport.as_deref() {
            col = col.child(kv_row(
                "transport",
                msg::record_field_transport(cx),
                t.to_string(),
                div().text_sm(),
                cx,
            ));
        }

        let status_line: SharedString = match (d.response_status, d.error.as_deref()) {
            (Some(s), None) => s.to_string().into(),
            (Some(s), Some(e)) => msg::record_status_error(cx, s.to_string(), e.to_string()),
            (None, Some(e)) => msg::record_status_no_response_error(cx, e.to_string()),
            (None, None) => msg::record_status_no_response(cx),
        };
        let status_color = match (d.response_status, d.error.as_deref()) {
            (Some(s), None) if (200..400).contains(&s) => theme.foreground,
            (None, None) => theme.foreground,
            _ => theme.danger,
        };
        col = col.child(kv_row(
            "status",
            msg::record_field_status(cx),
            status_line,
            div().text_sm().text_color(status_color),
            cx,
        ));

        let mut timing = vec![SharedString::from(fmt_utc(d.request_at, true))];
        if let Some(ms) = d.duration_ms {
            timing.push(msg::record_duration(cx, fmt::number(cx, ms)));
        }
        col = col.child(kv_row(
            "sent",
            msg::record_field_sent(cx),
            facts(&timing),
            div().text_sm(),
            cx,
        ));

        if let Some(hash) = d.attestation_hash.clone() {
            let hash_for_click = hash.clone();
            col = col.child(field_row(
                text!(msg::record_field_attestation(cx)),
                mono(12.)
                    .id("open-attestation")
                    .probe(
                        "record/detail/attestation-link",
                        gpui::Role::Link,
                        msg::record_open_attestation(cx, truncate_middle(&hash, 44)),
                    )
                    .cursor_pointer()
                    .text_color(theme.link)
                    .hover(|s| s.text_color(theme.link_hover))
                    .child(SharedString::from(truncate_middle(&hash, 44)))
                    .on_click(cx.listener(move |this, _, _, cx| {
                        this.open_attestation(hash_for_click.clone(), cx)
                    })),
                cx,
            ));
        }
        if let Some(n) = d.credential_nonce.as_deref() {
            col = col.child(kv_row(
                "credential",
                msg::record_field_credential(cx),
                n.to_string(),
                mono(12.),
                cx,
            ));
        }
        if d.attempt_number > 1 || d.retry_of_id.is_some() {
            let number = fmt::number(cx, d.attempt_number);
            col = col.child(kv_row(
                "retry",
                msg::record_field_retry(cx),
                match d.retry_of_id.as_deref() {
                    Some(prev) => msg::record_attempt_retry(cx, number, prev.to_string()),
                    None => msg::record_attempt(cx, number),
                },
                div().text_sm(),
                cx,
            ));
        }

        // Space cross-link: when this request belongs to a conversation, show
        // a quiet link that opens the space window.  Label is the space title
        // when one exists, the bare id otherwise — either way the user can
        // jump from the raw trail back to the conversation.
        if let (Some(space_id), space_label) = (
            d.space_id.clone(),
            d.space_title
                .clone()
                .unwrap_or_else(|| d.space_id.clone().unwrap_or_default()),
        ) {
            let stores = self.stores.clone();
            col = col.child(field_row(
                text!(msg::record_field_space(cx)),
                div()
                    .id("open-space")
                    .probe(
                        "record/detail/space-link",
                        gpui::Role::Link,
                        msg::record_open_space(cx, space_label.clone()),
                    )
                    .text_sm()
                    .cursor_pointer()
                    .text_color(theme.link)
                    .hover(|s| s.text_color(theme.link_hover))
                    .child(SharedString::from(space_label))
                    .on_click(cx.listener(move |_, _, _, cx| {
                        let stores = stores.clone();
                        let id = space_id.clone();
                        cx.defer(move |cx| {
                            crate::open_space_window(cx, stores, id);
                        });
                    })),
                cx,
            ));
        }

        // The payloads are projected + fenced once in `DetailCache::build`;
        // the render path only reads them.
        col.children(self.detail_payload_sections(cx))
    }

    // --- Spending --------------------------------------------------------

    /// A spending group header row. `i` is the index of the first data row of
    /// the group, which carries the credential identity and held/charged
    /// total. Fixed [`ROW_H`] height like every other listing row — the group
    /// rhythm is the even row spacing, not extra top padding (a minor
    /// intentional change from the unvirtualized layout; see AGENTS.md).
    fn render_spend_header(
        &self,
        i: usize,
        cursor: bool,
        window: &Window,
        cx: &Context<Self>,
    ) -> gpui::AnyElement {
        let theme = cx.theme();
        let e = &self.spending.rows[i];
        let head_line = msg::record_credential_state(
            cx,
            e.credential_state.clone(),
            truncate_middle(&e.credential_nonce, 24),
        );
        let amount = e.spend_amount.map(|amount| {
            let credits = crate::plans::format_credits(cx, amount);
            if e.credential_state == "spending" {
                msg::record_credits_held(cx, amount, credits)
            } else {
                msg::record_credits_charged(cx, amount, credits)
            }
        });
        // The caption carries a `Label` node so the roving cursor has something
        // to point `aria_active_descendant` at when it rests here (the cursor
        // walks display rows, and a header is navigable — just not activatable).
        // `Label` is a readout, so it stays out of the tab order.
        let name = format!("record/spend/header/{i}");
        let mut header = Self::cursor_row(
            h_flex()
                .id(("spend-header", i))
                .map(|el| match amount.clone() {
                    Some(amount) => {
                        el.probe_value(name, gpui::Role::Label, head_line.clone(), amount)
                    }
                    None => el.probe(name, gpui::Role::Label, head_line.clone()),
                }),
            cursor,
            window,
        )
        .w_full()
        .h(ROW_H)
        .justify_between()
        .items_end()
        .pb_1()
        .border_b_1()
        .border_color(theme.border)
        .child(
            mono(12.)
                .text_color(theme.muted_foreground)
                .child(head_line),
        );
        if let Some(amount) = amount {
            header = header.child(
                div()
                    .text_xs()
                    .whitespace_nowrap()
                    .text_color(theme.muted_foreground)
                    .child(amount),
            );
        }
        header.into_any_element()
    }

    /// A spending data row (clicks through to the request detail).
    fn render_spend_row(
        &self,
        i: usize,
        cursor: bool,
        window: &Window,
        cx: &Context<Self>,
    ) -> gpui::AnyElement {
        let theme = cx.theme();
        let (pos, size) = self.row_set_metadata(RecordSection::Spending, i);
        let e = &self.spending.rows[i];
        let id = e.request_id.clone();
        let mut sub_parts: Vec<SharedString> = Vec::new();
        if let Some(m) = e.model.as_deref() {
            sub_parts.push(m.to_string().into());
        }
        if let Some(t) = e.action_type.as_deref() {
            sub_parts.push(t.to_string().into());
        }
        match (e.space_title.as_deref(), e.space_id.as_deref()) {
            (Some(t), _) => sub_parts.push(msg::record_in_space(cx, t.to_string())),
            (None, Some(_)) => sub_parts.push(msg::record_in_untitled_space(cx)),
            (None, None) => {}
        }
        sub_parts.push(fmt_utc(e.request_at, false).into());
        let sub = facts(&sub_parts);

        let charged = match e.credits_consumed {
            Some(c) => msg::record_credits(cx, c, crate::plans::format_credits(cx, c)),
            None => SharedString::from("—"),
        };

        Self::cursor_row(
            v_flex()
                .id(("spend", i))
                .aria_position_in_set(pos)
                .aria_size_of_set(size)
                .probe_value(
                    format!("record/spend/{i}"),
                    gpui::Role::ListItem,
                    msg::record_request_name(
                        cx,
                        format!("{} {}", e.method, e.path),
                        charged.to_string(),
                    ),
                    sub.clone(),
                ),
            cursor,
            window,
        )
        .w_full()
        .h(ROW_H)
        .justify_center()
        .gap_0p5()
        .cursor_pointer()
        .hover(|s| s.bg(theme.muted.opacity(0.35)))
        .on_click(cx.listener(move |this, _, _, cx| this.open_request(id.clone(), cx)))
        .child(
            h_flex()
                .w_full()
                .justify_between()
                .items_baseline()
                .gap_4()
                .child(mono(13.).child(SharedString::from(format!("{} {}", e.method, e.path))))
                .child(
                    div()
                        .text_xs()
                        .whitespace_nowrap()
                        .text_color(theme.muted_foreground)
                        .child(charged),
                ),
        )
        .child(
            div()
                .text_xs()
                .text_color(theme.muted_foreground)
                .child(sub),
        )
        .into_any_element()
    }

    // --- Detail dispatch + cached payloads --------------------------------

    /// Render the open detail (attestation document or request/response
    /// pair). The expensive raw-payload projection is read from the cache,
    /// not recomputed.
    fn render_detail(&self, cx: &Context<Self>) -> Div {
        match self.detail.as_ref().map(|c| &c.detail) {
            Some(RecordDetail::Attestation(d)) => {
                let d = d.clone();
                self.render_attestation_detail(&d, cx)
            }
            Some(RecordDetail::Request(d)) => {
                let d = (**d).clone();
                self.render_request_detail(&d, cx)
            }
            None => self.list_frame(),
        }
    }

    /// The cached raw-payload sections for the open detail (headers/bodies or
    /// the attestation document). Each renders the fenced string computed
    /// once when the detail opened.
    fn detail_payload_sections(&self, cx: &Context<Self>) -> Vec<Div> {
        let Some(cache) = self.detail.as_ref() else {
            return Vec::new();
        };
        cache
            .payloads
            .iter()
            .map(|p| raw_section(p, self.copied.latest(p.kind.id()), cx))
            .collect()
    }

    // --- Shared chrome ------------------------------------------------------

    fn back_row(&self, cx: &Context<Self>) -> impl IntoElement {
        let section = self.section.label(cx).to_string();
        let theme = cx.theme();
        h_flex().pb_2().child(
            div()
                .id("back")
                .probe(
                    "record/detail/back",
                    gpui::Role::Button,
                    msg::record_back_name(cx, section.clone()),
                )
                .text_sm()
                .cursor_pointer()
                .text_color(theme.muted_foreground)
                .hover(|s| s.text_color(theme.foreground))
                .child(msg::record_back(cx, section))
                .on_click(cx.listener(|this, _, window, cx| this.close_detail(window, cx))),
        )
    }
}

/// Mono (Menlo) text container for raw data — never used for chrome.
fn mono(size: f32) -> Div {
    div().font_family("Menlo").text_size(px(size))
}

/// One recorded fact: its label, and its value in `style`. The pair is one node
/// to assistive technology, under the probe name `key` ends.
fn kv_row(
    key: &'static str,
    label: SharedString,
    value: impl Into<SharedString>,
    style: Div,
    cx: &Context<RecordView>,
) -> impl IntoElement {
    let value = value.into();
    field_row(label.clone(), style.child(value.clone()), cx)
        .id(key)
        .probe_value(
            format!("record/detail/field/{key}"),
            gpui::Role::Label,
            label,
            value,
        )
}

/// A labelled row. Where the value is a control with a name of its own, the
/// label is `text!`, readable beside it; where the row is one node, plain.
fn field_row(label: impl IntoElement, value: impl IntoElement, cx: &Context<RecordView>) -> Div {
    let theme = cx.theme();
    h_flex()
        .w_full()
        .gap_4()
        .py_1()
        .items_start()
        .child(
            div()
                .w(px(112.))
                .flex_none()
                .text_sm()
                .text_color(theme.muted_foreground)
                .child(label),
        )
        .child(div().flex_1().min_w_0().child(value))
}

/// Independent facts about one row, on one line.
fn facts(parts: &[SharedString]) -> SharedString {
    parts.join(" · ").into()
}

/// A recorded payload's exact size.
fn bytes(cx: &App, n: u64) -> SharedString {
    fmt::bytes(cx, n, ByteUnits::Binary).into()
}

/// A raw payload section: small header with a Copy affordance, then the
/// content in a selectable mono block. The fenced (capped) string and the
/// full payload are precomputed in [`DetailCache::build`] — this only reads
/// `CachedPayload`, never re-projects. The `TextView` element id is the
/// payload's stable `id`, so its keyed `TextViewState` survives across frames
/// and the markdown is parsed exactly once (see the parse-caching note in
/// `AGENTS.md`). A payload with nothing in it says which nothing, and offers no
/// copy of it.
fn raw_section(payload: &CachedPayload, copied: Option<usize>, cx: &Context<RecordView>) -> Div {
    let theme = cx.theme();
    let (id, token) = (payload.kind.id(), payload.kind.token());
    let title = msg::record_payload(cx, token);
    let heading = || {
        div()
            .text_sm()
            .font_medium()
            .text_color(theme.muted_foreground)
            .child(title.clone())
    };
    let content = || {
        div()
            .id(SharedString::from(format!("payload-{id}")))
            .w_full()
            .text_size(px(12.))
    };
    let name = format!("record/detail/payload/{id}");
    let absent = |name: String, words: SharedString| {
        v_flex().w_full().pt_4().gap_1().child(heading()).child(
            content()
                .probe_value(name, gpui::Role::Label, title.clone(), words.clone())
                .text_color(theme.muted_foreground)
                .child(words),
        )
    };
    let (fenced, full, capped) = match &payload.text {
        PayloadText::NotRecorded => return absent(name, msg::record_payload_none(cx)),
        PayloadText::Empty => return absent(name, msg::record_payload_empty(cx)),
        PayloadText::Shown {
            fenced,
            full,
            capped,
        } => (fenced, full.clone(), *capped),
    };
    let size = bytes(cx, full.len() as u64);

    let mut section = v_flex().w_full().pt_4().gap_1().child(
        h_flex()
            .w_full()
            .justify_between()
            .items_baseline()
            .child(heading())
            .child(
                h_flex()
                    .gap_2()
                    .items_baseline()
                    .children(copied.map(|copy| {
                        copied_line(
                            copy,
                            format!("record/detail/copied/{id}"),
                            msg::record_payload_copied(cx, token),
                            cx,
                        )
                    }))
                    .child(
                        div()
                            .id(SharedString::from(format!("copy-{id}")))
                            .probe(
                                format!("record/detail/copy/{id}"),
                                gpui::Role::Button,
                                msg::record_payload_copy_name(cx, token),
                            )
                            .text_xs()
                            .cursor_pointer()
                            .text_color(theme.muted_foreground)
                            .hover(|s| s.text_color(theme.foreground))
                            .child(msg::record_payload_copy(cx))
                            .on_click(cx.listener(move |this, _, _, cx| {
                                cx.write_to_clipboard(ClipboardItem::new_string(full.clone()));
                                this.copied.mark(id, cx, |v| &mut v.copied);
                            })),
                    ),
            ),
    );

    // Default `TextViewStyle` assumes light mode; track the active
    // Circadian mode so the code-block ground stays dark at night.
    let is_dark = theme.mode.is_dark();
    // The payload is one plain code ground: an even 12px inset, no frame, and
    // gpui's default line height. gpui-component's own code block is framed,
    // with a wider inset and a 1.6 line height.
    let code_block = StyleRefinement::default()
        .p_3()
        .border_0()
        .line_height(gpui::phi());
    let style = TextViewStyle {
        is_dark,
        highlight_theme: if is_dark {
            HighlightTheme::default_dark().clone()
        } else {
            HighlightTheme::default_light().clone()
        },
        code_block,
        ..TextViewStyle::default()
    };
    section = section.child(
        // The view inside is a document that carries its own text, so this only
        // names it.
        content()
            .probe(name, gpui::Role::Group, title.clone())
            .child(
                TextView::markdown(id, fenced.clone())
                    .style(style)
                    .selectable(true),
            ),
    );

    if capped {
        let note = msg::record_payload_capped(cx, size.to_string());
        section = section.child(
            div()
                .id(SharedString::from(format!("capped-{id}")))
                .probe(
                    format!("record/detail/capped/{id}"),
                    gpui::Role::Label,
                    note.clone(),
                )
                .text_xs()
                .italic()
                .text_color(theme.muted_foreground)
                .child(note),
        );
    }
    section
}

// ---------------------------------------------------------------------------
// Raw-data formatting
// ---------------------------------------------------------------------------

/// Wrap raw text in a markdown code fence long enough that the content can
/// never close it (verbatim rendering, mono, selectable via TextView). The
/// fence names no language: gpui-component labels a code block with its
/// language, and a payload is not code.
fn fenced(text: &str) -> String {
    let mut longest = 0usize;
    let mut run = 0usize;
    for ch in text.chars() {
        if ch == '`' {
            run += 1;
            longest = longest.max(run);
        } else {
            run = 0;
        }
    }
    let fence = "`".repeat((longest + 1).max(3));
    format!("{fence}\n{text}\n{fence}")
}

/// The part of `text` rendered inline: all of it, or its first [`INLINE_CAP`].
fn cap_inline(text: &str) -> &str {
    if text.len() <= INLINE_CAP {
        return text;
    }
    let mut end = INLINE_CAP;
    while !text.is_char_boundary(end) {
        end -= 1;
    }
    &text[..end]
}

fn header_text(headers: Option<&str>) -> PayloadText {
    match headers {
        Some(h) if !h.trim().is_empty() => payload_text(h.to_string()),
        _ => PayloadText::NotRecorded,
    }
}

fn body_text(body: Option<&[u8]>) -> PayloadText {
    match body {
        None => PayloadText::NotRecorded,
        Some([]) => PayloadText::Empty,
        Some(bytes) => payload_text(render_payload_text(bytes)),
    }
}

/// Render a raw body for display: pretty-printed JSON when it parses,
/// the UTF-8 text when it decodes, a hex dump otherwise.
fn render_payload_text(bytes: &[u8]) -> String {
    if let Ok(v) = serde_json::from_slice::<serde_json::Value>(bytes)
        && let Ok(pretty) = serde_json::to_string_pretty(&v)
    {
        return pretty;
    }
    match std::str::from_utf8(bytes) {
        Ok(s) => s.to_string(),
        Err(_) => hex_dump(bytes),
    }
}

/// Plain hex, 32 bytes (64 hex chars) per line.
fn hex_dump(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(bytes.len() * 2 + bytes.len() / 32 + 1);
    for (i, b) in bytes.iter().enumerate() {
        if i > 0 && i % 32 == 0 {
            out.push('\n');
        }
        out.push_str(&format!("{b:02x}"));
    }
    out
}

/// Middle-ellipsis truncation for hashes and nonces: keeps both ends, which
/// is what you compare when eyeballing identifiers.
/// A hash short enough to *hear*: the leading eight characters, elided. A
/// 44-character middle-truncated hex label is announced character by
/// character and is unusable as a name — the full value stays reachable as
/// the element's accessible *value* (see the attestation row).
fn spoken_hash(hash: &str) -> String {
    let head: String = hash.chars().take(8).collect();
    if head.chars().count() < hash.chars().count() {
        format!("{head}…")
    } else {
        head
    }
}

fn truncate_middle(s: &str, max: usize) -> String {
    let chars: Vec<char> = s.chars().collect();
    if chars.len() <= max {
        return s.to_string();
    }
    let keep = max.saturating_sub(1);
    let head = keep / 2 + keep % 2;
    let tail = keep / 2;
    let mut out: String = chars[..head].iter().collect();
    out.push('…');
    out.extend(&chars[chars.len() - tail..]);
    out
}

/// UTC timestamp for the engine room: precise, honest about its timezone, and
/// the same in every language — it is matched against logs and documents.
/// `seconds` includes `:ss` (detail views); the listing keeps minutes.
fn fmt_utc(ms: i64, seconds: bool) -> String {
    let secs = ms.div_euclid(1000);
    let days = secs.div_euclid(86_400);
    let tod = secs.rem_euclid(86_400);
    let (y, m, d) = civil_from_days(days);
    let (hh, mm, ss) = (tod / 3600, (tod % 3600) / 60, tod % 60);
    if seconds {
        format!("{y:04}-{m:02}-{d:02} {hh:02}:{mm:02}:{ss:02} UTC")
    } else {
        format!("{y:04}-{m:02}-{d:02} {hh:02}:{mm:02} UTC")
    }
}

/// Days-since-epoch → (year, month, day). Howard Hinnant's `civil_from_days`
/// algorithm — exact for the proleptic Gregorian calendar.
fn civil_from_days(z: i64) -> (i64, u32, u32) {
    let z = z + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = (doy - (153 * mp + 2) / 5 + 1) as u32;
    let m = if mp < 10 { mp + 3 } else { mp - 9 } as u32;
    (if m <= 2 { y + 1 } else { y }, m, d)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fmt_utc_known_instants() {
        assert_eq!(fmt_utc(0, true), "1970-01-01 00:00:00 UTC");
        // 2026-06-09 14:02:33 UTC
        assert_eq!(fmt_utc(1_781_013_753_000, true), "2026-06-09 14:02:33 UTC");
        assert_eq!(fmt_utc(1_781_013_753_000, false), "2026-06-09 14:02 UTC");
    }

    #[test]
    fn fenced_grows_past_backtick_runs() {
        assert!(fenced("plain").starts_with("```\n"));
        let tricky = "a\n````\nb";
        let f = fenced(tricky);
        assert!(f.starts_with("`````\n"), "{f}");
    }

    #[test]
    fn payload_text_modes() {
        assert_eq!(
            render_payload_text(b"{\"a\":1}"),
            "{\n  \"a\": 1\n}".to_string()
        );
        assert_eq!(render_payload_text(b"hello"), "hello");
        // 0xff can never appear in UTF-8 -> hex dump path.
        assert_eq!(render_payload_text(&[0xff, 0x00, 0xab]), "ff00ab");
    }

    #[test]
    fn truncate_middle_keeps_ends() {
        assert_eq!(truncate_middle("abcdef", 10), "abcdef");
        let t = truncate_middle("abcdefghijklmnop", 9);
        assert_eq!(t.chars().count(), 9);
        assert!(t.starts_with("abcd") && t.ends_with("mnop"));
    }

    #[test]
    fn cap_inline_notes_truncation() {
        assert_eq!(cap_inline("short"), "short");
        assert!(matches!(
            payload_text("short".into()),
            PayloadText::Shown { capped: false, .. }
        ));
        let big = "x".repeat(INLINE_CAP + 10);
        assert_eq!(cap_inline(&big).len(), INLINE_CAP);
        assert!(matches!(
            payload_text(big),
            PayloadText::Shown { capped: true, .. }
        ));
    }
}
