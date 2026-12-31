//! `DraftsStore` — the unsent drafts and unsaved post edits of every space a
//! window has open, shared by those windows and saved as they are written.
//!
//! **What is shared is the draft, not the composer.** The text, the post it
//! replies to and its quotes are one value here; each window keeps its own
//! editor over it, with its own caret, scroll and choice of active draft (see
//! `space_view::shared_drafts`, and `space_view::shared_edits` for the drafts
//! that revise a post). A composer nobody has typed in is not a draft
//! yet and never reaches this store.
//!
//! **This entity owns the save**, so a save outlives the window that asked for
//! it: [`DraftsStore::release`] writes what is still unsaved when a space's
//! last window closes, and [`DraftsStore::save_all`] when the app quits. While
//! a window is open, a save waits for a pause in typing ([`SAVE_PAUSE`]), but
//! never longer than [`SAVE_AT_LEAST`].
//!
//! Saves may overlap. Each carries the draft's revision, and app-core keeps
//! only the newest, so nothing here has to wait for an earlier save before
//! sending a later one.
//!
//! **Failure is standing state**, shown by every window on the space until a
//! retry succeeds: the words are safe while a window is open, and the person
//! should know that they are not safe past it.

use std::collections::HashMap;
use std::sync::Arc;
use std::time::Duration;
#[cfg(not(target_family = "wasm"))]
use std::time::Instant;
#[cfg(target_family = "wasm")]
use web_time::Instant;

use eidola_app_core::AppCore;
use eidola_app_core::drafts::{DraftWrite, PostEdit, SpaceDraft};
use eidola_app_core::error::AppError;
use gpui::{Context, EventEmitter, SharedString, Task};

use crate::bridge::{self, bridge};

/// How long typing must pause before a draft is saved.
const SAVE_PAUSE: Duration = Duration::from_millis(500);
/// The longest an edit waits for that pause.
const SAVE_AT_LEAST: Duration = Duration::from_secs(2);
/// How many saves may find no such space before that is reported. A new
/// space's row is written after its window opens, so the first few may.
const MISSING_SPACE_TRIES: u8 = 10;
/// How long [`DraftsStore::save_all`] leaves between them.
const MISSING_SPACE_PAUSE: Duration = Duration::from_millis(50);

/// A quoted passage attached to a draft that is not yet posted — the pre-durable
/// twin of `eidola_app_core::PostReference`.
///
/// **The ordinal is the shared key** (see the workspace `AGENTS.md`, "Quoted
/// references — the ordinal seam"): it addresses this reference in the draft
/// body's `{{ embed N }}` marker, in the editor's embed map (so the marker
/// renders as a real quote block while composing), in the footnote rail, and —
/// once posted — in the `action_antecedent` row app-core writes. Ordinals run
/// `1..` in add order and **never renumber**: removing one leaves a gap, which
/// is correct, because the embed map is a map and the surviving markers must
/// keep addressing the same references.
#[derive(Clone, Debug)]
pub(crate) struct PendingReference {
    /// This reference's ordinal within the draft (`1..`; 0 is app-core's
    /// reserved `reply` edge and is never minted here).
    pub(crate) ordinal: u64,
    /// The write-side spec handed to app-core at post time. Names the
    /// **concrete generation** quoted — references never remap to an item's
    /// current tip.
    pub(crate) spec: eidola_app_core::ReferenceSpec,
    /// The quoted post's byline ("You", an agent's label) — the footnote row's
    /// attribution.
    pub(crate) byline: SharedString,
    /// The quoted markdown itself — the embed map's value (what the marker
    /// renders as) and the footnote row's snippet.
    pub(crate) snippet: SharedString,
    /// The quoted author's `(kind, label)`, when this reference was read from
    /// storage. The window showing it resolves the byline from them by the
    /// transcript's own rule; a quote made in a window carries the byline that
    /// window rendered.
    pub(crate) author: Option<(eidola_app_core::ParticipantKind, String)>,
}

/// One draft, as every window on its space sees it.
#[derive(Clone, Debug)]
pub(crate) struct SharedDraft {
    pub(crate) id: String,
    /// The post it replies to, or `None` in a space with no posts.
    pub(crate) parent: Option<SharedString>,
    pub(crate) body: String,
    pub(crate) references: Vec<PendingReference>,
    /// Set when this is an edit of a post rather than a reply to one.
    pub(crate) edits: Option<PostEdit>,
    /// Moves with every change; what a window compares to know it is behind.
    pub(crate) revision: u64,
    /// The newest revision known to be stored.
    saved: u64,
    /// The send this draft is being posted by. No window shows it meanwhile:
    /// the optimistic post stands in its place.
    pub(crate) posting: Option<u64>,
}

impl SharedDraft {
    fn write(&self, space_id: &str) -> DraftWrite {
        DraftWrite {
            id: self.id.clone(),
            space_id: space_id.to_string(),
            parent_action_id: self.parent.as_ref().map(|p| p.to_string()),
            body: self.body.clone(),
            references: self
                .references
                .iter()
                .map(|r| (r.ordinal as i64, r.spec.clone()))
                .collect(),
            edits: self.edits.clone(),
            revision: self.revision,
        }
    }

    /// Whether storage holds this draft exactly as it is here.
    fn is_stored(&self) -> bool {
        self.saved == self.revision && self.posting.is_none()
    }

    fn holds(&self, content: &DraftContent) -> bool {
        self.parent == content.parent
            && self.body == content.body
            && self.edits == content.edits
            && self.references.len() == content.references.len()
            && self
                .references
                .iter()
                .zip(&content.references)
                .all(|(a, b)| a.ordinal == b.ordinal && a.spec == b.spec)
    }
}

/// What a window has written, as the store takes it.
struct DraftContent {
    parent: Option<SharedString>,
    body: String,
    references: Vec<PendingReference>,
    edits: Option<PostEdit>,
}

/// What a window reports while its space's drafts are not safely stored, or
/// could not be read.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DraftsFailure {
    Load,
    Save,
}

#[derive(Default)]
struct SpaceDrafts {
    /// How many views show this space.
    views: usize,
    /// The last view went with the app's windows, and is to come back.
    set_aside: bool,
    drafts: Vec<SharedDraft>,
    /// Drafts that ended here, so a read that started earlier cannot bring one
    /// back. `Some` while storage has still to be told.
    ended: HashMap<String, Option<DraftWrite>>,
    failure: Option<DraftsFailure>,
    /// When the oldest edit no save has taken was made, and the newest.
    waiting: Option<(Instant, Instant)>,
    missing_tries: u8,
    saving: Option<Task<()>>,
    closing: Option<Task<()>>,
    loading: Option<Task<()>>,
    reload: bool,
    /// A read of the stored drafts has answered, one way or the other.
    read: bool,
}

impl SpaceDrafts {
    /// Whether the space is on screen, or will be again.
    fn is_wanted(&self) -> bool {
        self.views > 0 || self.set_aside
    }

    /// Everything storage does not hold yet.
    fn unsaved(&self, space_id: &str) -> Vec<DraftWrite> {
        self.drafts
            .iter()
            .filter(|d| d.saved < d.revision)
            .map(|d| d.write(space_id))
            .chain(self.ended.values().flatten().cloned())
            .collect()
    }
}

/// The drafts of a space changed, or whether they are safely stored did.
pub struct DraftsChanged(pub String);

/// One save's outcome, by draft id and revision.
type Saved = Vec<(String, u64, Result<bool, AppError>)>;

enum SaveStep {
    Wait(Duration),
    Save(tokio::sync::oneshot::Receiver<Result<Saved, AppError>>),
    Done,
}

pub struct DraftsStore {
    app_core: Option<Arc<AppCore>>,
    spaces: HashMap<String, SpaceDrafts>,
    /// One counter for every draft, so a draft read back from storage and
    /// edited again is always newer than what this process saved before.
    revision: u64,
}

impl EventEmitter<DraftsChanged> for DraftsStore {}

impl DraftsStore {
    pub fn new(app_core: Option<Arc<AppCore>>) -> Self {
        Self {
            app_core,
            spaces: HashMap::new(),
            revision: 0,
        }
    }

    fn next_revision(&mut self) -> u64 {
        self.revision += 1;
        self.revision
    }

    /// The space's drafts, oldest first, including any being posted.
    pub(crate) fn drafts(&self, space_id: &str) -> &[SharedDraft] {
        self.spaces
            .get(space_id)
            .map(|s| s.drafts.as_slice())
            .unwrap_or(&[])
    }

    pub fn failure(&self, space_id: &str) -> Option<DraftsFailure> {
        self.spaces.get(space_id).and_then(|s| s.failure)
    }

    /// Whether the stored drafts are known, as far as they can be.
    pub(crate) fn is_read(&self, space_id: &str) -> bool {
        self.app_core.is_none() || self.spaces.get(space_id).is_some_and(|s| s.read)
    }

    // -- Views --------------------------------------------------------------

    /// A view opened on the space: read its stored drafts.
    pub fn acquire(&mut self, space_id: &str, cx: &mut Context<Self>) {
        let space = self.spaces.entry(space_id.to_string()).or_default();
        space.views += 1;
        space.set_aside = false;
        self.retry(space_id, cx);
    }

    /// A view on the space closed. The last one out saves what is unsaved and
    /// forgets the rest; a draft that cannot be saved is kept for the next
    /// window that opens here. A space the app means to show again may still be
    /// waiting for its row, so its drafts go on being saved.
    pub fn release(&mut self, space_id: &str, cx: &mut Context<Self>) {
        let set_aside = crate::host::keeps_space(cx, space_id);
        let Some(space) = self.spaces.get_mut(space_id) else {
            return;
        };
        space.views = space.views.saturating_sub(1);
        if space.views > 0 {
            return;
        }
        space.set_aside = set_aside;
        space.missing_tries = 0;
        let writes = space.unsaved(space_id);
        // Whether a post in flight lands is the database's to say from here:
        // nothing that could settle it is left.
        space.drafts.retain(|d| d.posting.is_none());
        let core = match self.app_core.clone() {
            Some(core) if !writes.is_empty() => core,
            _ => {
                self.spaces.remove(space_id);
                return;
            }
        };
        let mut saves = bridge::save_drafts(core, writes);
        let key = space_id.to_string();
        space.closing = Some(cx.spawn(async move |this, cx| {
            loop {
                let saved = saves.await;
                let Ok(true) = this.update(cx, |this, cx| this.closed(&key, saved, cx)) else {
                    return;
                };
                cx.background_executor().timer(SAVE_PAUSE).await;
                match this.update(cx, |this, _| this.save_closed(&key)) {
                    Ok(Some(again)) => saves = again,
                    _ => return,
                }
            }
        }));
    }

    /// Note what a closed space's save did. `true` when it is worth another.
    fn closed(
        &mut self,
        space_id: &str,
        saved: Result<Result<Saved, AppError>, tokio::sync::oneshot::error::RecvError>,
        cx: &mut Context<Self>,
    ) -> bool {
        self.saved(space_id, saved, cx);
        let Some(space) = self.spaces.get_mut(space_id) else {
            return false;
        };
        if space.views == 0
            && space.set_aside
            && space.failure.is_none()
            && !space.unsaved(space_id).is_empty()
        {
            return true;
        }
        space.closing = None;
        if space.views > 0 {
            self.refresh(space_id, cx);
        } else if space.failure.is_none() {
            self.spaces.remove(space_id);
        }
        false
    }

    /// Save a closed space again, unless a window has opened on it or nothing
    /// is left to save.
    fn save_closed(
        &mut self,
        space_id: &str,
    ) -> Option<tokio::sync::oneshot::Receiver<Result<Saved, AppError>>> {
        let space = self.spaces.get_mut(space_id)?;
        if space.views > 0 {
            space.closing = None;
            return None;
        }
        let writes = space.unsaved(space_id);
        match self.app_core.clone() {
            Some(core) if !writes.is_empty() => Some(bridge::save_drafts(core, writes)),
            _ => {
                self.spaces.remove(space_id);
                None
            }
        }
    }

    /// Read again, and save again, whatever failed.
    pub fn retry(&mut self, space_id: &str, cx: &mut Context<Self>) {
        let Some(space) = self.spaces.get_mut(space_id) else {
            return;
        };
        if space.failure.take().is_some() {
            space.missing_tries = 0;
            cx.emit(DraftsChanged(space_id.to_string()));
        }
        if !space.unsaved(space_id).is_empty() {
            self.save_soon(space_id, cx);
        }
        self.refresh(space_id, cx);
    }

    // -- Writing ------------------------------------------------------------

    /// Take a window's draft as it now stands. `id` is `None` until the window
    /// has written something; the answer is the draft's identity and revision,
    /// or `None` when nothing is written and there is no draft. Whitespace is
    /// nothing, as it is to app-core and to the composer.
    pub(crate) fn publish(
        &mut self,
        space_id: &str,
        id: Option<&str>,
        parent: Option<SharedString>,
        body: &str,
        references: &[PendingReference],
        cx: &mut Context<Self>,
    ) -> Option<(String, u64)> {
        let known = id.and_then(|id| self.drafts(space_id).iter().position(|d| d.id == id));
        let written = !(body.trim().is_empty() && references.is_empty());
        let content = written.then(|| DraftContent {
            parent,
            body: body.to_string(),
            references: references.to_vec(),
            edits: None,
        });
        self.write(space_id, known, content, cx)
    }

    /// Take a window's edit of a post as it now stands; `body` is `None` when
    /// the edit is given up. There is one edit of a post, whichever window
    /// writes it.
    pub(crate) fn publish_edit(
        &mut self,
        space_id: &str,
        edit: PostEdit,
        body: Option<String>,
        cx: &mut Context<Self>,
    ) -> Option<(String, u64)> {
        let known = self.drafts(space_id).iter().position(|d| {
            d.posting.is_none()
                && d.edits
                    .as_ref()
                    .is_some_and(|e| e.action_id == edit.action_id)
        });
        let content = body.map(|body| DraftContent {
            parent: None,
            body,
            references: Vec::new(),
            edits: Some(edit),
        });
        self.write(space_id, known, content, cx)
    }

    /// Replace the draft at `known`, or begin one; `None` ends it.
    fn write(
        &mut self,
        space_id: &str,
        known: Option<usize>,
        content: Option<DraftContent>,
        cx: &mut Context<Self>,
    ) -> Option<(String, u64)> {
        match (known, &content) {
            (None, None) => return None,
            (Some(i), Some(content)) => {
                let draft = &self.drafts(space_id)[i];
                if draft.holds(content) {
                    return Some((draft.id.clone(), draft.revision));
                }
            }
            _ => {}
        }
        let revision = self.next_revision();
        let space = self.spaces.entry(space_id.to_string()).or_default();
        let published = match (known, content) {
            (None, None) => None,
            (Some(i), None) => {
                let mut draft = space.drafts.remove(i);
                draft.body.clear();
                draft.references.clear();
                draft.edits = None;
                draft.revision = revision;
                space
                    .ended
                    .insert(draft.id.clone(), Some(draft.write(space_id)));
                None
            }
            (Some(i), Some(content)) => {
                let draft = &mut space.drafts[i];
                draft.parent = content.parent;
                draft.body = content.body;
                draft.references = content.references;
                draft.edits = content.edits;
                draft.revision = revision;
                Some((draft.id.clone(), revision))
            }
            (None, Some(content)) => {
                let id = eidola_app_core::drafts::new_draft_id();
                space.drafts.push(SharedDraft {
                    id: id.clone(),
                    parent: content.parent,
                    body: content.body,
                    references: content.references,
                    edits: content.edits,
                    revision,
                    saved: 0,
                    posting: None,
                });
                Some((id, revision))
            }
        };
        // An edit is also the next try at whatever could not be saved.
        if space.failure == Some(DraftsFailure::Save) {
            space.failure = None;
        }
        self.save_soon(space_id, cx);
        cx.emit(DraftsChanged(space_id.to_string()));
        published
    }

    /// `id` is being posted by the space's send `sequence`.
    pub(crate) fn begin_post(
        &mut self,
        space_id: &str,
        id: &str,
        sequence: u64,
        cx: &mut Context<Self>,
    ) {
        if let Some(draft) = self.draft_mut(space_id, |d| d.id == id) {
            draft.posting = Some(sequence);
            cx.emit(DraftsChanged(space_id.to_string()));
        }
    }

    /// The send `sequence` settled. Saved, its draft is gone; refused, it is
    /// back in every window. Every view on the space reports this, so it is
    /// true however many of them are left; only the first has any effect.
    pub(crate) fn settle_post(
        &mut self,
        space_id: &str,
        sequence: u64,
        saved: bool,
        cx: &mut Context<Self>,
    ) {
        let Some(draft) = self.draft_mut(space_id, |d| d.posting == Some(sequence)) else {
            return;
        };
        draft.posting = None;
        if saved {
            let id = draft.id.clone();
            if let Some(space) = self.spaces.get_mut(space_id) {
                space.drafts.retain(|d| d.id != id);
                space.ended.insert(id, None);
            }
        }
        cx.emit(DraftsChanged(space_id.to_string()));
    }

    fn draft_mut(
        &mut self,
        space_id: &str,
        is: impl Fn(&SharedDraft) -> bool,
    ) -> Option<&mut SharedDraft> {
        self.spaces
            .get_mut(space_id)?
            .drafts
            .iter_mut()
            .find(|d| is(d))
    }

    // -- Saving -------------------------------------------------------------

    /// Start saving everything unsaved, in every space, and answer with how it
    /// went. The saves are on their way when this returns: a caller that is
    /// quitting waits on the answer for as long as it can afford.
    ///
    /// Text whose space still has no row when the tries run out is an error:
    /// this process holds the only copy.
    pub fn save_all(
        &self,
        cx: &gpui::App,
    ) -> Option<impl Future<Output = Result<(), AppError>> + use<>> {
        let writes: Vec<_> = self
            .spaces
            .iter()
            .flat_map(|(id, space)| space.unsaved(id))
            .collect();
        // A deletion has nothing to delete in a space that is not there, and
        // with no window left or to come back such a space took its drafts with
        // it.
        let needed: Vec<String> = self
            .spaces
            .values()
            .filter(|space| space.is_wanted())
            .flat_map(|space| space.drafts.iter().map(|d| d.id.clone()))
            .collect();
        let core = self.app_core.clone().filter(|_| !writes.is_empty())?;
        let mut saves = bridge::save_drafts(core.clone(), writes.clone());
        let executor = cx.background_executor().clone();
        Some(async move {
            let mut missing = writes;
            for tries_left in (0..MISSING_SPACE_TRIES).rev() {
                let mut landed = Vec::new();
                for (id, _, saved) in settled(saves.await)? {
                    if saved? {
                        landed.push(id);
                    }
                }
                missing.retain(|w| !landed.contains(&w.id));
                if missing.is_empty() || tries_left == 0 {
                    break;
                }
                // A new space's own row is still on its way.
                executor.timer(MISSING_SPACE_PAUSE).await;
                saves = bridge::save_drafts(core.clone(), missing.clone());
            }
            if missing.iter().any(|w| needed.contains(&w.id)) {
                return Err(AppError::Internal {
                    message: "a draft was not saved: its space is not stored yet".into(),
                });
            }
            Ok(())
        })
    }

    fn save_soon(&mut self, space_id: &str, cx: &mut Context<Self>) {
        let now = cx.background_executor().now();
        let Some(space) = self.spaces.get_mut(space_id) else {
            return;
        };
        let since = space.waiting.map_or(now, |(since, _)| since);
        space.waiting = Some((since, now));
        if space.saving.is_some() || self.app_core.is_none() {
            return;
        }
        let key = space_id.to_string();
        space.saving = Some(cx.spawn(async move |this, cx| {
            loop {
                let Ok(step) = this.update(cx, |this, cx| this.next_save(&key, cx)) else {
                    return;
                };
                match step {
                    SaveStep::Wait(pause) => cx.background_executor().timer(pause).await,
                    SaveStep::Save(saves) => {
                        let saved = saves.await;
                        if this
                            .update(cx, |this, cx| this.saved(&key, saved, cx))
                            .is_err()
                        {
                            return;
                        }
                    }
                    SaveStep::Done => return,
                }
            }
        }));
    }

    fn next_save(&mut self, space_id: &str, cx: &mut Context<Self>) -> SaveStep {
        let Some(space) = self.spaces.get_mut(space_id) else {
            return SaveStep::Done;
        };
        let (Some((since, last)), Some(core)) = (space.waiting, self.app_core.clone()) else {
            space.saving = None;
            return SaveStep::Done;
        };
        let due = (last + SAVE_PAUSE).min(since + SAVE_AT_LEAST);
        let wait = due.saturating_duration_since(cx.background_executor().now());
        if !wait.is_zero() {
            return SaveStep::Wait(wait);
        }
        space.waiting = None;
        let writes = space.unsaved(space_id);
        if writes.is_empty() {
            space.saving = None;
            return SaveStep::Done;
        }
        SaveStep::Save(bridge::save_drafts(core, writes))
    }

    /// Note what a save did.
    fn saved(
        &mut self,
        space_id: &str,
        saved: Result<Result<Saved, AppError>, tokio::sync::oneshot::error::RecvError>,
        cx: &mut Context<Self>,
    ) {
        let Some(space) = self.spaces.get_mut(space_id) else {
            return;
        };
        let before = space.failure;
        let (mut failed, mut missing) = (false, false);
        match settled(saved) {
            Err(_) => failed = true,
            Ok(saved) => {
                for (id, revision, outcome) in saved {
                    match (outcome, space.ended.get_mut(&id)) {
                        (Err(_), _) => failed = true,
                        // Nothing to delete from a space that is not there. An
                        // earlier save landing is not the deletion.
                        (Ok(_), Some(ended)) => {
                            ended.take_if(|e| e.revision <= revision);
                        }
                        (Ok(true), None) => {
                            if let Some(draft) = space.drafts.iter_mut().find(|d| d.id == id) {
                                draft.saved = draft.saved.max(revision);
                            }
                        }
                        (Ok(false), None) => missing = true,
                    }
                }
            }
        }
        // With no window left or to come back, a space that is not there took
        // its drafts with it. Otherwise its row may still be on its way.
        if missing && space.is_wanted() {
            space.missing_tries += 1;
            if space.missing_tries < MISSING_SPACE_TRIES {
                let now = cx.background_executor().now();
                space.waiting.get_or_insert((now, now));
            } else {
                failed = true;
            }
        } else {
            space.missing_tries = 0;
        }
        if failed {
            space.failure = Some(DraftsFailure::Save);
        } else if space.failure == Some(DraftsFailure::Save) && space.unsaved(space_id).is_empty() {
            space.failure = None;
        }
        if space.failure != before {
            cx.emit(DraftsChanged(space_id.to_string()));
        }
    }

    // -- Reading ------------------------------------------------------------

    /// Read the space's stored drafts and reconcile: one this store has never
    /// seen is added, and one it holds unchanged that is no longer stored was
    /// posted, and goes. Drafts with edits are this process's to say.
    ///
    /// Only while a view shows the space.
    pub fn refresh(&mut self, space_id: &str, cx: &mut Context<Self>) {
        let Some(core) = self.app_core.clone() else {
            return;
        };
        let Some(space) = self.spaces.get_mut(space_id).filter(|s| s.views > 0) else {
            return;
        };
        if space.loading.is_some() {
            space.reload = true;
            return;
        }
        let stored: Vec<(String, u64)> = space
            .drafts
            .iter()
            .filter(|d| d.is_stored())
            .map(|d| (d.id.clone(), d.revision))
            .collect();
        let key = space_id.to_string();
        space.loading = Some(cx.spawn(async move |this, cx| {
            let id = key.clone();
            let read = bridge(core, move |c| async move { c.space_drafts(id).await }).await;
            let _ = this.update(cx, |this, cx| this.loaded(&key, stored, read, cx));
        }));
    }

    /// [`Self::refresh`] every open space.
    pub fn refresh_all(&mut self, cx: &mut Context<Self>) {
        let ids: Vec<_> = self.spaces.keys().cloned().collect();
        for id in ids {
            self.refresh(&id, cx);
        }
    }

    fn loaded(
        &mut self,
        space_id: &str,
        stored: Vec<(String, u64)>,
        read: Result<Vec<SpaceDraft>, AppError>,
        cx: &mut Context<Self>,
    ) {
        let mut revision = self.revision;
        let Some(space) = self.spaces.get_mut(space_id) else {
            return;
        };
        space.loading = None;
        // Announced even when it found nothing: a window may be waiting to know.
        let mut changed = !std::mem::replace(&mut space.read, true);
        let mut unsaved = false;
        match read {
            Err(_) => {
                changed |= space.failure.is_none();
                space.failure.get_or_insert(DraftsFailure::Load);
            }
            Ok(read) => {
                if space.failure == Some(DraftsFailure::Load) {
                    space.failure = None;
                    changed = true;
                }
                let before = space.drafts.len();
                space.drafts.retain(|d| {
                    let was_stored = d.is_stored()
                        && stored
                            .iter()
                            .any(|(id, revision)| *id == d.id && *revision == d.revision);
                    !was_stored || read.iter().any(|r| r.id == d.id)
                });
                changed |= space.drafts.len() != before;
                for draft in read {
                    // A post has one edit. Words written before this read
                    // answered are the newer ones, and the stored row goes.
                    let overtaken = draft.edits.as_ref().is_some_and(|edit| {
                        space.drafts.iter().any(|d| {
                            d.id != draft.id
                                && d.edits
                                    .as_ref()
                                    .is_some_and(|e| e.action_id == edit.action_id)
                        })
                    });
                    if overtaken && !space.ended.contains_key(&draft.id) {
                        revision += 1;
                        let mut gone = from_storage(draft, revision);
                        gone.body.clear();
                        gone.edits = None;
                        space
                            .ended
                            .insert(gone.id.clone(), Some(gone.write(space_id)));
                        unsaved = true;
                        continue;
                    }
                    if space.ended.contains_key(&draft.id)
                        || space.drafts.iter().any(|d| d.id == draft.id)
                    {
                        continue;
                    }
                    revision += 1;
                    space.drafts.push(from_storage(draft, revision));
                    changed = true;
                }
            }
        }
        let again = std::mem::take(&mut space.reload);
        self.revision = revision;
        if unsaved {
            self.save_soon(space_id, cx);
        }
        if changed {
            cx.emit(DraftsChanged(space_id.to_string()));
        }
        if again {
            self.refresh(space_id, cx);
        }
    }

    /// Test seam: every draft in the space as `(parent, body)`, oldest first,
    /// leaving out any being posted.
    #[doc(hidden)]
    pub fn drafts_for_test(&self, space_id: &str) -> Vec<(Option<String>, String)> {
        self.drafts(space_id)
            .iter()
            .filter(|d| d.posting.is_none() && d.edits.is_none())
            .map(|d| (d.parent.as_ref().map(|p| p.to_string()), d.body.clone()))
            .collect()
    }

    /// Test seam: write `body` in a space's draft, as a window would. Answers
    /// with the draft's id, or `None` when that ended it.
    #[doc(hidden)]
    pub fn write_for_test(
        &mut self,
        space_id: &str,
        id: Option<&str>,
        body: &str,
        cx: &mut Context<Self>,
    ) -> Option<String> {
        self.publish(space_id, id, None, body, &[], cx)
            .map(|(id, _)| id)
    }

    /// Test seam: the ids of the space's unsaved edits.
    #[doc(hidden)]
    pub fn edit_ids_for_test(&self, space_id: &str) -> Vec<String> {
        self.drafts(space_id)
            .iter()
            .filter(|d| d.edits.is_some())
            .map(|d| d.id.clone())
            .collect()
    }

    /// Test seam: a draft's save begins (`None`), or ends as `saved` says.
    #[doc(hidden)]
    pub fn settle_for_test(
        &mut self,
        space_id: &str,
        id: &str,
        saved: Option<bool>,
        cx: &mut Context<Self>,
    ) {
        match saved {
            None => self.begin_post(space_id, id, u64::MAX, cx),
            Some(saved) => self.settle_post(space_id, u64::MAX, saved, cx),
        }
    }

    /// Test seam: a read has returned and no refresh is still in flight.
    #[doc(hidden)]
    pub fn read_settled_for_test(&self, space_id: &str) -> bool {
        self.spaces
            .get(space_id)
            .is_some_and(|s| s.read && s.loading.is_none())
    }

    /// Test seam: stand the space's failure line up without a failing disk.
    #[doc(hidden)]
    pub fn fail_for_test(
        &mut self,
        space_id: &str,
        failure: DraftsFailure,
        cx: &mut Context<Self>,
    ) {
        self.spaces.entry(space_id.to_string()).or_default().failure = Some(failure);
        cx.emit(DraftsChanged(space_id.to_string()));
    }
}

fn settled(
    saved: Result<Result<Saved, AppError>, tokio::sync::oneshot::error::RecvError>,
) -> Result<Saved, AppError> {
    saved.unwrap_or_else(|_| {
        Err(AppError::Internal {
            message: "draft save task cancelled".into(),
        })
    })
}

fn from_storage(draft: SpaceDraft, revision: u64) -> SharedDraft {
    SharedDraft {
        id: draft.id,
        parent: draft.parent_action_id.map(SharedString::from),
        body: draft.body,
        references: draft
            .references
            .into_iter()
            .map(|r| PendingReference {
                ordinal: r.ordinal as u64,
                spec: r.spec,
                byline: SharedString::default(),
                snippet: r.snippet.unwrap_or_default().into(),
                author: Some((r.author_kind, r.author_label)),
            })
            .collect(),
        edits: draft.edits,
        revision,
        saved: revision,
        posting: None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use gpui::{AppContext, Entity, TestAppContext};

    const SPACE: &str = "space";

    fn store(cx: &mut TestAppContext) -> Entity<DraftsStore> {
        cx.new(|cx| {
            let mut store = DraftsStore::new(None);
            store.acquire(SPACE, cx);
            store
        })
    }

    fn write(
        store: &Entity<DraftsStore>,
        id: Option<&str>,
        body: &str,
        cx: &mut TestAppContext,
    ) -> Option<(String, u64)> {
        store.update(cx, |s, cx| s.publish(SPACE, id, None, body, &[], cx))
    }

    fn lands(
        store: &Entity<DraftsStore>,
        (id, revision): &(String, u64),
        outcome: Result<bool, AppError>,
        cx: &mut TestAppContext,
    ) {
        let saved = Ok(Ok(vec![(id.clone(), *revision, outcome)]));
        store.update(cx, |s, cx| s.saved(SPACE, saved, cx));
    }

    fn unsaved(store: &Entity<DraftsStore>, cx: &mut TestAppContext) -> Vec<String> {
        store.read_with(cx, |s, _| {
            s.spaces[SPACE]
                .unsaved(SPACE)
                .into_iter()
                .map(|w| w.body)
                .collect()
        })
    }

    /// The text is on its way to storage when it is cleared. Its arrival is not
    /// the deletion, which has still to be sent.
    #[gpui::test]
    fn an_earlier_save_landing_is_not_the_deletion(cx: &mut TestAppContext) {
        let store = store(cx);
        let draft = write(&store, None, "hello", cx).expect("a draft");
        assert_eq!(write(&store, Some(&draft.0), "", cx), None);
        lands(&store, &draft, Ok(true), cx);
        assert_eq!(unsaved(&store, cx), [""]);
        lands(&store, &(draft.0, u64::MAX), Ok(true), cx);
        assert!(unsaved(&store, cx).is_empty());
    }

    #[gpui::test]
    fn an_earlier_save_landing_does_not_hide_a_later_ones_failure(cx: &mut TestAppContext) {
        let store = store(cx);
        let older = write(&store, None, "hello", cx).expect("a draft");
        let newer = write(&store, Some(&older.0), "hello again", cx).expect("a draft");
        let refused = AppError::Internal {
            message: "disk full".into(),
        };
        lands(&store, &newer, Err(refused), cx);
        lands(&store, &older, Ok(true), cx);
        let failure = |cx: &mut TestAppContext| store.read_with(cx, |s, _| s.failure(SPACE));
        assert_eq!(failure(cx), Some(DraftsFailure::Save));
        lands(&store, &newer, Ok(true), cx);
        assert_eq!(failure(cx), None);
    }

    /// The composer takes a whitespace-only draft for an empty one, and may
    /// drop it; so must the store, or each would undo the other.
    #[gpui::test]
    fn whitespace_is_not_a_draft(cx: &mut TestAppContext) {
        let store = store(cx);
        assert_eq!(write(&store, None, " \n", cx), None);
        let draft = write(&store, None, "a", cx).expect("a draft");
        assert_eq!(write(&store, Some(&draft.0), " ", cx), None);
        store.read_with(cx, |s, _| assert!(s.drafts(SPACE).is_empty()));
    }

    /// The person edits a post before its stored edit has been read. Theirs is
    /// the post's one edit, and the stored one is deleted.
    #[gpui::test]
    fn a_post_has_one_edit(cx: &mut TestAppContext) {
        let store = store(cx);
        let edit = || PostEdit {
            action_id: "post".into(),
            removed_references: Vec::new(),
        };
        store.update(cx, |s, cx| {
            s.publish_edit(SPACE, edit(), Some("newer".into()), cx);
            let stored = SpaceDraft {
                id: "stored".into(),
                parent_action_id: None,
                body: "older".into(),
                references: Vec::new(),
                edits: Some(edit()),
            };
            s.loaded(SPACE, Vec::new(), Ok(vec![stored]), cx);
            let bodies: Vec<_> = s.drafts(SPACE).iter().map(|d| d.body.as_str()).collect();
            assert_eq!(bodies, ["newer"]);
            let gone: Vec<_> = s.spaces[SPACE]
                .unsaved(SPACE)
                .into_iter()
                .filter(|w| w.id == "stored")
                .collect();
            assert!(matches!(&gone[..], [w] if w.body.is_empty() && w.edits.is_none()));
        });
    }
}
