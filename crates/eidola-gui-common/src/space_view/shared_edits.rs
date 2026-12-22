//! This window's side of an unsaved edit of a post: a draft like any other in
//! [`DraftsStore`], but written in the post's own body.
//!
//! An edit is shared once it changes something. Every window on the space then
//! shows the post with the edit in place, and saving or cancelling it anywhere
//! ends it everywhere. **Showing one is not composing**: the keyboard, the
//! other posts' verbs and the active draft stay as they were until the reader
//! puts the caret in it ([`SpaceView::composing_edit`]).
//!
//! [`DraftsStore`]: crate::stores::DraftsStore

use eidola_app_core::drafts::PostEdit;
use gpui::{Context, Focusable, Window};

use super::{EditingPost, SharedLink, SpaceView};
use crate::stores::drafts::SharedDraft;

impl SpaceView {
    /// The edit the reader is making in this window.
    pub(crate) fn composing_edit(&self) -> Option<&EditingPost> {
        self.editing.as_ref().filter(|e| e.here)
    }

    /// Make the edit on the page the reader's composing session.
    pub(crate) fn take_up_edit(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let Some(editor) = self
            .editing
            .as_ref()
            .and_then(|e| self.bodies.get(&e.node_id))
            .cloned()
        else {
            return;
        };
        self.deactivate_active_draft(cx);
        self.band_menu = None;
        if let Some(editing) = self.editing.as_mut() {
            editing.here = true;
        }
        let focus = editor.read(cx).focus_handle(cx);
        window.focus(&focus, cx);
        cx.notify();
    }

    /// Share the edit as it now stands. One that changes nothing is not shared.
    pub(crate) fn publish_edit(&mut self, cx: &mut Context<Self>) {
        let Some(editing) = self.editing.as_ref() else {
            return;
        };
        let Some(editor) = self.bodies.get(&editing.node_id) else {
            return;
        };
        let body = editor.read(cx).value().to_string();
        let changed = body != editing.original || !editing.removed_references.is_empty();
        if !changed && editing.shared.is_none() {
            return;
        }
        let edit = editing.as_post_edit();
        let shared = self.share_edit(edit, changed.then_some(body), cx);
        if let Some(editing) = self.editing.as_mut() {
            editing.shared = shared;
        }
    }

    /// The edit is given up, in every window.
    pub(crate) fn withdraw_edit(&mut self, editing: &EditingPost, cx: &mut Context<Self>) {
        if editing.shared.is_some() {
            self.share_edit(editing.as_post_edit(), None, cx);
        }
    }

    fn share_edit(
        &self,
        edit: PostEdit,
        body: Option<String>,
        cx: &mut Context<Self>,
    ) -> Option<SharedLink> {
        let space_id = self.space.read(cx).id().to_string();
        self.stores
            .drafts
            .update(cx, |drafts, cx| {
                drafts.publish_edit(&space_id, edit, body, cx)
            })
            .map(|(id, revision)| SharedLink { id, revision })
    }

    /// Bring this window's edit into step with the space's
    /// ([`Self::sync_shared_drafts`], which runs it).
    pub(crate) fn sync_shared_edit(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let edits: Vec<SharedDraft> = self
            .stores
            .drafts
            .read(cx)
            .drafts(self.space.read(cx).id())
            .iter()
            .filter(|d| d.edits.is_some())
            .cloned()
            .collect();

        if let Some(editing) = &self.editing {
            let same = edits.iter().find(|e| match &editing.shared {
                Some(link) => link.id == e.id,
                None => e.posting.is_none() && edits_post(e, &editing.action_id),
            });
            match (same, &editing.shared) {
                (None, None) => {}
                // Given up in another window.
                (None, Some(_)) => {
                    self.close_edit(true, window, cx);
                }
                // Being saved from another window: its words are the post's
                // unless the save is refused, and then they come back here.
                (Some(e), _) if e.posting.is_some() => {
                    self.close_edit(false, window, cx);
                }
                (Some(e), Some(link)) if link.revision == e.revision => {}
                (Some(e), _) => self.take_shared_edit(e, cx),
            }
        }
        let idle = || edits.iter().filter(|e| e.posting.is_none());
        if self.editing.is_none() {
            // The one a reopened window was writing, before any older one.
            let resuming = self.resuming.as_ref().and_then(|r| r.draft.clone());
            let wanted = idle().find(|e| Some(&e.id) == resuming.as_ref());
            for edit in wanted.into_iter().chain(idle()) {
                let Some(post) = &edit.edits else { continue };
                if self.open_edit(&post.action_id.clone().into(), window, cx) {
                    self.take_shared_edit(edit, cx);
                    break;
                }
            }
        }
        // Any other waits its turn behind the post's own words. One whose save
        // was refused still has its new text in the body.
        for post in idle().filter_map(|e| e.edits.as_ref()) {
            if self.editing.as_ref().map(|e| e.action_id.as_ref()) == Some(&post.action_id) {
                continue;
            }
            let id = gpui::SharedString::from(post.action_id.clone());
            let words = self
                .posts
                .iter()
                .find(|p| p.action_id.as_ref() == Some(&id))
                .map(|p| p.content.to_string());
            if let (Some(words), Some(editor)) = (words, self.bodies.get(&id)) {
                editor.update(cx, |e, cx| e.sync_value(words, cx));
            }
        }
        // A caret that was in the post's body before the edit came to it.
        let focused = self.editing.as_ref().is_some_and(|e| {
            !e.here
                && self
                    .bodies
                    .get(&e.node_id)
                    .is_some_and(|b| b.read(cx).focus_handle(cx).is_focused(window))
        });
        if focused {
            self.take_up_edit(window, cx);
            self.notify_after_drawing(cx);
        }
    }

    fn take_shared_edit(&mut self, edit: &SharedDraft, cx: &mut Context<Self>) {
        let Some(editing) = self.editing.as_mut() else {
            return;
        };
        editing.shared = Some(SharedLink {
            id: edit.id.clone(),
            revision: edit.revision,
        });
        if let Some(post) = &edit.edits {
            editing.removed_references = post.removed_references.clone();
        }
        if let Some(editor) = self.bodies.get(&editing.node_id) {
            editor.update(cx, |e, cx| e.sync_value(edit.body.clone(), cx));
        }
    }

    /// Show the post instead of its edit, with its own words if they are still
    /// the ones to show.
    pub(crate) fn close_edit(
        &mut self,
        restore: bool,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> Option<EditingPost> {
        let editing = self.editing.take()?;
        self.release_edit_focus(&editing, window, cx);
        if let Some(editor) = self.bodies.get(&editing.node_id).cloned() {
            if restore {
                editor.update(cx, |e, cx| e.set_value(editing.original.clone(), cx));
            }
        }
        cx.notify();
        Some(editing)
    }

    /// An edit that is over takes its editor, Save and Cancel, and its footnotes'
    /// buttons off the page. A keyboard on one of them goes back to the post if
    /// it came in from there, and otherwise to the view root.
    pub(crate) fn release_edit_focus(
        &mut self,
        editing: &EditingPost,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        if self.affordance_row_holds_focus(window)
            && self.tree_focus.as_ref().map(|f| &f.node_id) == Some(&editing.node_id)
        {
            self.release_affordance_focus(window, cx);
        } else if !self.post_focus.is_focused(window)
            && (editing.row.contains_focused(window, cx)
                || self
                    .bodies
                    .get(&editing.node_id)
                    .is_some_and(|b| b.read(cx).focus_handle(cx).is_focused(window)))
        {
            window.focus(&self.focus_handle, cx);
        }
    }
}

impl EditingPost {
    fn as_post_edit(&self) -> PostEdit {
        PostEdit {
            action_id: self.action_id.to_string(),
            removed_references: self.removed_references.clone(),
        }
    }
}

fn edits_post(draft: &SharedDraft, action_id: &str) -> bool {
    draft
        .edits
        .as_ref()
        .is_some_and(|e| e.action_id == action_id)
}
