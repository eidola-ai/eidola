//! This window's side of a space's shared drafts ([`DraftsStore`]): its
//! editors' edits go out, and the other windows' come in.
//!
//! A draft node is **shared** once something is written in it, and then names
//! the stored draft it shows. Before that it is only this window's empty
//! composer — every window keeps one at the end of each branch — and a draft
//! begun in another window moves into it rather than standing beside it.
//!
//! The text, the parent and the quotes are shared. The editor is not, so its
//! caret, its scroll and which draft is active stay this window's own.
//!
//! [`DraftsStore`]: crate::stores::DraftsStore

use gpui::{
    AnyElement, Context, InteractiveElement, IntoElement, ParentElement, Role, SharedString,
    StatefulInteractiveElement, Styled, Window, div,
};
use gpui_component::ActiveTheme;

use super::{Draft, PendingReference, SharedLink, SpaceView};
use crate::probe::Probe;
use crate::stores::DraftsChanged;
use crate::stores::drafts::{DraftsFailure, SharedDraft};

impl Draft {
    /// Nothing written and nothing quoted.
    pub(crate) fn is_blank(&self, cx: &gpui::App) -> bool {
        self.references.is_empty() && self.editor.read(cx).is_empty()
    }
}

/// What a reopened window had active when it went away.
pub(crate) struct Resuming {
    /// The shared draft, if it was one with something in it.
    pub(crate) draft: Option<String>,
}

impl SpaceView {
    /// The space's draft being written in this window, for the window to be
    /// reopened on — or the one it is about to take up again.
    pub fn active_shared_draft(&self) -> Option<String> {
        let shared = match (&self.active_draft, self.composing_edit(), &self.resuming) {
            (Some(active), _, _) => self.draft(active)?.shared.as_ref(),
            (None, Some(edit), _) => edit.shared.as_ref(),
            (None, None, Some(resuming)) => return resuming.draft.clone(),
            (None, None, None) => None,
        };
        shared.map(|s| s.id.clone())
    }

    pub fn inspector_is_open(&self) -> bool {
        self.inspector_open
    }

    /// Take up where a window that went away left off: on the draft it was
    /// writing, or — in a space with nothing in it yet — in the empty composer
    /// a new space opens with.
    pub fn resume(
        &mut self,
        active_draft: Option<String>,
        inspector_open: bool,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        self.resuming = Some(Resuming {
            draft: active_draft,
        });
        if inspector_open {
            self.set_inspector_open(true, window, cx);
        }
    }

    /// Each frame, until there is enough on the page to decide. A reader who
    /// has started composing by then has decided already.
    pub(crate) fn resume_composing(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        if self.resuming.is_none() {
            return;
        }
        let space = self.space.read(cx);
        if !space.transcript_visible() || !self.stores.drafts.read(cx).is_read(space.id()) {
            return;
        }
        let Some(resuming) = self.resuming.take() else {
            return;
        };
        if self.active_draft.is_some() || self.composing_edit().is_some() {
            return;
        }
        if resuming.draft.is_some()
            && self
                .editing
                .as_ref()
                .and_then(|e| e.shared.as_ref())
                .map(|s| &s.id)
                == resuming.draft.as_ref()
        {
            self.take_up_edit(window, cx);
            self.notify_after_drawing(cx);
            return;
        }
        let node = match resuming.draft {
            Some(id) => self
                .drafts
                .iter()
                .find(|d| d.shared.as_ref().is_some_and(|s| s.id == id)),
            None if self.posts.is_empty() => self.drafts.iter().find(|d| d.is_blank(cx)),
            None => None,
        };
        let Some((id, focus)) =
            node.map(|d| (d.id.clone(), d.editor.read(cx).focus_handle.clone()))
        else {
            return;
        };
        self.activate_draft(id, cx);
        window.focus(&focus, cx);
        self.notify_after_drawing(cx);
    }

    /// A notification made while drawing reaches no observer, and the host
    /// follows which draft is active.
    pub(crate) fn notify_after_drawing(&self, cx: &mut Context<Self>) {
        let view = cx.entity();
        cx.defer(move |cx| view.update(cx, |_, cx| cx.notify()));
    }

    pub(crate) fn on_drafts_changed(
        &mut self,
        _: &gpui::Entity<crate::stores::DraftsStore>,
        changed: &DraftsChanged,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        if self.space.read(cx).id() == changed.0 {
            self.sync_shared_drafts(window, cx);
            cx.notify();
        }
    }

    /// Share the draft node `id` as it now stands, with the references its
    /// body has markers for again.
    pub(crate) fn publish_draft(&mut self, id: &str, cx: &mut Context<Self>) {
        let Some(index) = self.drafts.iter().position(|d| d.id == id) else {
            return;
        };
        let draft = &mut self.drafts[index];
        let body = draft.editor.read(cx).value().to_string();
        if draft.restore_removed_references(&body) {
            let embeds = draft.embed_map();
            draft.editor.update(cx, |e, cx| e.set_embeds(embeds, cx));
            cx.notify();
        }
        let draft = &self.drafts[index];
        // A reply to a post whose own save is still running has no post to
        // name yet.
        let parent = draft.parent.clone().filter(|p| self.is_post(p));
        let space_id = self.space.read(cx).id().to_string();
        let published = self.stores.drafts.update(cx, |drafts, cx| {
            drafts.publish(
                &space_id,
                draft.shared.as_ref().map(|s| s.id.as_str()),
                parent,
                &body,
                &draft.references,
                cx,
            )
        });
        self.drafts[index].shared = published.map(|(id, revision)| SharedLink { id, revision });
    }

    pub(crate) fn is_post(&self, action_id: &str) -> bool {
        self.posts
            .iter()
            .any(|p| p.action_id.as_deref() == Some(action_id))
    }

    /// Bring this window's drafts into step with the space's. Idempotent, and
    /// does nothing but compare revisions when there is nothing to do. Runs as
    /// the store announces a change, and each frame beside
    /// [`SpaceView::sync_tail_drafts`] — a draft waits here until the post it
    /// replies to has been read.
    pub(crate) fn sync_shared_drafts(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        if !self.space.read(cx).transcript_visible() {
            return;
        }
        let space_id = self.space.read(cx).id().to_string();

        // What ended elsewhere, or is being posted.
        let mut emptied: Vec<SharedString> = Vec::new();
        let mut posting: Vec<SharedString> = Vec::new();
        // What is new here, or moved on.
        let mut behind: Vec<SharedDraft> = Vec::new();
        {
            let store = self.stores.drafts.read(cx);
            let shared = store.drafts(&space_id);
            for draft in &self.drafts {
                let Some(link) = &draft.shared else { continue };
                match shared.iter().find(|s| s.id == link.id) {
                    None => emptied.push(draft.id.clone()),
                    Some(s) if s.posting.is_some() => posting.push(draft.id.clone()),
                    Some(_) => {}
                }
            }
            for s in shared.iter().filter(|s| s.edits.is_none()) {
                // One this window is sending comes back with its own editor
                // (`settle_posted_draft`).
                let sending = self
                    .posting_drafts
                    .values()
                    .any(|d| d.shared.as_ref().is_some_and(|l| l.id == s.id));
                if s.posting.is_some() || sending {
                    continue;
                }
                let here = self
                    .drafts
                    .iter()
                    .filter_map(|d| d.shared.as_ref())
                    .find(|l| l.id == s.id);
                let due = match here {
                    Some(link) => link.revision != s.revision,
                    None => s.parent.as_ref().is_none_or(|p| self.is_post(p)),
                };
                if due {
                    behind.push(s.clone());
                }
            }
        }

        for id in posting {
            self.drop_draft(&id, window, cx);
        }
        for id in emptied {
            // Back to this window's empty composer; `sync_tail_drafts` takes it
            // away if it stands where none belongs.
            if let Some(draft) = self.drafts.iter_mut().find(|d| d.id == id) {
                draft.shared = None;
                draft.references.clear();
                draft.removed_references.clear();
                draft.editor.update(cx, |e, cx| {
                    e.set_embeds(Vec::new(), cx);
                    e.sync_value("", cx);
                });
            }
        }
        for shared in behind {
            self.take_shared_draft(shared, window, cx);
        }
        self.sync_shared_edit(window, cx);
    }

    fn take_shared_draft(
        &mut self,
        shared: SharedDraft,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        let node = self
            .drafts
            .iter()
            .find(|d| d.shared.as_ref().is_some_and(|l| l.id == shared.id))
            .or_else(|| {
                self.drafts
                    .iter()
                    .find(|d| d.shared.is_none() && d.parent == shared.parent && d.is_blank(cx))
            })
            .map(|d| d.id.clone())
            .unwrap_or_else(|| self.create_draft_node(shared.parent.clone(), window, cx));
        let references: Vec<PendingReference> = shared
            .references
            .into_iter()
            .map(|r| PendingReference {
                byline: match &r.author {
                    Some((kind, label)) => {
                        self.author_byline(&r.spec.antecedent_action_id, *kind, label, cx)
                    }
                    None => r.byline.clone(),
                },
                ..r
            })
            .collect();
        // A parent this window has not read yet is one it will forward its own
        // to when it does (`rethread_drafts`).
        let parent = shared
            .parent
            .filter(|p| self.is_post(p))
            .or_else(|| self.draft(&node).and_then(|d| d.parent.clone()));
        let Some(draft) = self.drafts.iter_mut().find(|d| d.id == node) else {
            return;
        };
        draft.parent = parent;
        draft.set_references(references);
        draft.shared = Some(SharedLink {
            id: shared.id,
            revision: shared.revision,
        });
        let embeds = draft.embed_map();
        draft.editor.update(cx, |e, cx| {
            e.set_embeds(embeds, cx);
            e.sync_value(shared.body, cx);
        });
    }

    fn draft(&self, id: &str) -> Option<&Draft> {
        self.drafts.iter().find(|d| d.id == id)
    }

    /// Take a draft node off the page, with the composing session if it was in
    /// it.
    fn drop_draft(&mut self, id: &SharedString, window: &mut Window, cx: &mut Context<Self>) {
        let focused = self
            .draft(id)
            .is_some_and(|d| d.editor.read(cx).focus_handle.is_focused(window));
        if self.active_draft.as_ref() == Some(id) {
            self.active_draft = None;
            self.close_band_menu(window, cx);
            self.reset_composer_sizing();
        }
        self.delete_draft(id);
        if focused {
            window.focus(&self.focus_handle, cx);
        }
    }

    /// "Couldn't save your draft — retry", while that is so. The transcript's
    /// stale-read line and this one are the same idiom and share a stack
    /// (`render_standing_failures`).
    pub(crate) fn render_drafts_failure(&self, cx: &Context<Self>) -> Option<AnyElement> {
        let space_id = self.space.read(cx).id().to_string();
        let failure = self.stores.drafts.read(cx).failure(&space_id)?;
        let (text, label) = match failure {
            DraftsFailure::Save => (
                crate::i18n::msg::space_drafts_unsaved_retry(cx),
                crate::i18n::msg::space_drafts_unsaved_retry_label(cx),
            ),
            DraftsFailure::Load => (
                crate::i18n::msg::space_drafts_unread_retry(cx),
                crate::i18n::msg::space_drafts_unread_retry_label(cx),
            ),
        };
        let theme = cx.theme();
        Some(
            div()
                .id("space-drafts-retry")
                .probe("space/drafts/retry", Role::Button, label)
                .cursor_pointer()
                .px_2()
                .py_0p5()
                .rounded_md()
                .border_1()
                .border_color(theme.border)
                .bg(theme.background)
                .text_xs()
                .text_color(theme.muted_foreground)
                .hover(|s| s.text_color(theme.foreground))
                .child(text)
                .on_click(cx.listener(move |this, _, window, cx| {
                    let held = this.drafts_retry_focus.contains_focused(window, cx);
                    this.stores
                        .drafts
                        .update(cx, |drafts, cx| drafts.retry(&space_id, cx));
                    this.hand_back_focus(held, window, cx);
                }))
                .into_any_element(),
        )
        .map(|strip| {
            div()
                .track_focus(&self.drafts_retry_focus)
                .child(strip)
                .into_any_element()
        })
    }
}
