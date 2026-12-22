//! Drafts + the composer — the unsent-reply model.
//!
//! A band's "+" creates a [`Draft`](super::Draft): a local UI node with its own
//! editor, attached to the persisted tree as a leaf of the post it replies to.
//! Drafts **persist** when deselected (they keep their content and their place
//! in the tree, taking real vertical space and tinting their branch's
//! navigation dots), exactly like the `examples/eidola_space.rs` mockup.
//!
//! One draft is *active* at a time — the focused one — and adopts the
//! floating/docking composer behavior: its editor floats over the bottom, its
//! in-flow slot a placeholder. Focusing another draft (or Escape) retires the
//! current one; a retired **empty** draft is deleted, leaving no trace.
//!
//! `⌘↩` (`Send`) **posts** the active draft — the space's participants decide
//! who responds (notify policies drive one streaming turn per responder);
//! `⌘⇧↩` (`PostOnly`, the ⌥-revealed "Post quietly") persists it without
//! notifying anyone. Both consume the draft. The composer carries no model
//! picker — who answers, and with what model, is Participants configuration
//! (the inspector's Participants section); explicit asks live on the
//! separators.

use gpui::{
    AnyElement, App, AppContext, Bounds, BoxShadow, Context, Element, Entity, Focusable,
    GlobalElementId, InspectorElementId, InteractiveElement, IntoElement, KeyDownEvent, LayoutId,
    ParentElement, Pixels, ScrollEvent, SharedString, StatefulInteractiveElement, Styled,
    TouchPhase, Window, div, hsla, linear_color_stop, linear_gradient, point,
    prelude::FluentBuilder as _, px,
};
use gpui_component::{ActiveTheme, h_flex, v_flex};
use gpui_markdown_editor::{MarkdownEditor, MarkdownEditorEvent, MarkdownEditorState};

use std::collections::HashSet;

use crate::i18n::msg;
use crate::overlay::{Contain as _, Overlay};

use super::context_menu::ContextTarget;
use super::layout::{
    ComposerGutterHeights, GutterPlacement, PageLayout, composer_gutter_heights, page_layout,
};
use super::model::{self, TreeNode};

/// The floating composer's shadow casts upward over the conversation.
const SHADOW_OFFSET_Y: Pixels = px(-3.);
const SHADOW_BLUR: Pixels = px(18.);
use super::nav::ScrollOwner;
use super::{
    Draft, GUTTER_GAP, POST_PAD_Y, PendingSelect, PendingSettle, PostOnly, Send, SpaceView,
    prose_style,
};

impl SpaceView {
    pub(crate) fn sync_composer_gutters(
        &self,
        page_layout: PageLayout,
        rem_size: Pixels,
        cx: &App,
    ) {
        let actions_revealed = self.active_draft.as_ref().is_some_and(|active| {
            self.drafts
                .iter()
                .find(|draft| &draft.id == active)
                .is_some_and(|draft| {
                    !draft.editor.read(cx).is_empty() || self.window_input.read(cx).alt_held()
                })
        });
        let heights = if self.active_draft.is_some() {
            composer_gutter_heights(page_layout, rem_size, actions_revealed)
        } else {
            Default::default()
        };
        self.composer_gutters.set(heights);
    }

    /// The **docked** bar's natural height: chrome, content, and both compact
    /// gutters — the byline row the docked bar shows and the bottom action
    /// bar. This is what the runway and the dock ramp's `full_h` size against.
    pub(crate) fn composer_natural_height(&self) -> f32 {
        Self::composer_chrome()
            + self.composer_content_h.borrow().as_f32()
            + self.composer_gutters.get().total()
    }

    /// The **floating** bar's natural height: the docked one less the byline
    /// row, which never floats (the compact byline is docked-only — see the
    /// dock-reveal machinery in `render_active_draft`). In the Sides scheme
    /// the two are identical.
    pub(crate) fn composer_floating_natural_height(&self) -> f32 {
        Self::composer_chrome()
            + self.composer_content_h.borrow().as_f32()
            + self.composer_gutters.get().bottom
    }

    /// **The reader is writing, so the reader owns the page.**
    ///
    /// Arming the caret scroll-into-view is a request to move a surface for the
    /// reader — the composer's own viewport while it floats, `page_scroll` once
    /// it docks — so it is one of the reader-driven motions, and it takes the
    /// page from whatever was moving it: an in-flight page glide, and the
    /// pending find reveal that glide is phase 1 of
    /// ([`SpaceView::demote_tail_pin_for_reader`], the seam every such motion
    /// already passes through). Without it a reveal armed at an off-screen
    /// match survived the reader resuming composition, and phase 2 pulled the
    /// page back onto the match some frames later — against a caret the docked
    /// composer had just scrolled into view.
    ///
    /// Both of the editor's arming events are the reader acting: an edit is a
    /// buffer change (a live preedit keystroke included — that *is* typing),
    /// and a `SelectionChanged` is only emitted where the caret really moved.
    fn arm_composer_caret_scroll(&mut self, cx: &mut Context<Self>) {
        self.cancel_page_glide();
        self.demote_tail_pin_for_reader();
        self.composer_caret_scroll_pending.set(true);
        cx.notify();
    }

    // -- Draft lifecycle ---------------------------------------------------

    /// Mint a draft node replying to `parent`: a fresh editor wired to activate
    /// on focus and submit on the Enter chords, pushed into `drafts`. Returns its
    /// id. Shared by the focused-fork path ([`Self::create_draft`]) and the
    /// auto-ensured docked tail drafts ([`Self::sync_tail_drafts`]).
    pub(crate) fn create_draft_node(
        &mut self,
        parent: Option<gpui::SharedString>,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> gpui::SharedString {
        self.next_draft_seq += 1;
        let id = gpui::SharedString::from(format!("draft-{}", self.next_draft_seq));
        let editor = cx.new(|cx| MarkdownEditorState::new(window, cx));

        // The draft's editor drives both activation (focus) and submit
        // (`PressEnter`): focusing it makes it the active draft; the modified
        // Enter chords route to the save-vs-ask gestures.
        let sub_id = id.clone();
        let sub = cx.subscribe_in(&editor, window, move |this, _editor, event, window, cx| {
            // Whichever draft it is, what was written belongs to the
            // space.
            if matches!(event, MarkdownEditorEvent::Change) {
                this.publish_draft(&sub_id, cx);
            }
            match event {
                MarkdownEditorEvent::Focus
                    if this.active_draft.as_ref() != Some(&sub_id)
                        && this.drafts.iter().any(|draft| draft.id == sub_id) =>
                {
                    this.activate_draft(sub_id.clone(), cx);
                }
                // A buffer edit in the active draft: arm the caret
                // scroll-into-view (consumed by the composer body's
                // `caret_into_view` canvas next paint, once the post-edit
                // layout is fresh). Only the active draft renders as the
                // scrollable composer, so ignore Changes from any other.
                MarkdownEditorEvent::Change if this.active_draft.as_ref() == Some(&sub_id) => {
                    this.arm_composer_caret_scroll(cx);
                }
                // Keyboard caret movement with no buffer change (arrows,
                // Home/End, word moves) must scroll the caret into view too —
                // same arming as an edit, same active-draft guard.
                MarkdownEditorEvent::SelectionChanged
                    if this.active_draft.as_ref() == Some(&sub_id) =>
                {
                    this.arm_composer_caret_scroll(cx);
                }
                MarkdownEditorEvent::PressEnter {
                    secondary: true,
                    shift,
                } if this.active_draft.as_ref() == Some(&sub_id) => {
                    if *shift {
                        this.post_only(&PostOnly, window, cx);
                    } else {
                        this.submit(&Send, window, cx);
                    }
                }
                _ => {}
            }
        });

        self.drafts.push(Draft {
            id: id.clone(),
            parent,
            editor,
            references: Vec::new(),
            shared: None,
            _sub: sub,
        });
        id
    }

    /// Test/scene seam: mint an **active** draft already carrying a body and
    /// pending quoted references, without replaying the selection gesture.
    ///
    /// The gesture itself (`Edit > Quote`) is covered by the behavior tests;
    /// this exists for the driver's composing scene, which cannot perform it —
    /// a real quote needs the post's body editor and the branch's tail draft,
    /// both minted during `render`, and the driver's headless dispatcher does
    /// not pump `on_next_frame`. Seeding declaratively (like every other
    /// scene's `set_post_tree_for_test`) renders the same state.
    ///
    /// `quotes` are `(ordinal, byline, snippet)` triples; the body is expected
    /// to carry the matching `{{ embed N }}` markers.
    #[doc(hidden)]
    pub fn seed_draft_quote_for_test(
        &mut self,
        parent: Option<&str>,
        body: &str,
        quotes: Vec<(u64, &str, &str)>,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        let id = self.create_draft_node(parent.map(gpui::SharedString::from), window, cx);
        let Some(draft) = self.drafts.iter_mut().find(|d| d.id == id) else {
            return;
        };
        for (ordinal, byline, snippet) in quotes {
            draft.references.push(super::PendingReference {
                ordinal,
                spec: eidola_app_core::ReferenceSpec {
                    antecedent_action_id: parent.unwrap_or_default().to_string(),
                    content_block_id: Some("blk-1".into()),
                    range_start: Some(0),
                    range_end: Some(snippet.len() as i64),
                    annotation: None,
                },
                byline: byline.into(),
                snippet: snippet.into(),
                author: None,
            });
        }
        let embeds = draft.embed_map();
        let editor = draft.editor.clone();
        let body = body.to_string();
        editor.update(cx, |e, cx| {
            e.set_embeds(embeds, cx);
            e.set_value(body, cx);
        });
        self.activate_draft(id, cx);
        let focus = editor.read(cx).focus_handle(cx);
        window.focus(&focus, cx);
    }

    /// Open a draft replying to `parent` (a band's "+" / ⌘N): make it the active
    /// (floating) composer and focus it. The branch selection + page dock happen
    /// on the next render (`pending_select`), against the real tree.
    pub(crate) fn create_draft(
        &mut self,
        parent: Option<gpui::SharedString>,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        let id = self.create_draft_node(parent, window, cx);
        let focus = self.drafts.last().unwrap().editor.read(cx).focus_handle(cx);
        self.activate_draft(id.clone(), cx);
        self.pending_select = Some(PendingSelect {
            node: id,
            settle: PendingSettle::DockDraft,
        });
        window.focus(&focus, cx);
    }

    /// Ensure every branch leaf has a **tail draft** — the always-present,
    /// docked end-of-branch composer that replaces the leaf "+": a draft whose
    /// parent is a leaf (a post nothing replies to; the root `None` for a blank
    /// space). Empty tail drafts persist (docked); empty, inactive drafts whose
    /// parent is *not* a leaf (orphans, or a fork whose branch was committed) are
    /// pruned. Skipped while streaming and until the transcript has loaded (so we
    /// know the real leaves). Runs each frame in `render` (cheap + idempotent).
    pub(crate) fn sync_tail_drafts(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        if self.space.read(cx).is_streaming() {
            return;
        }
        if !self.space.read(cx).transcript_visible() {
            return;
        }

        let leaf_parents = self.tail_parents(); // leaf action ids (Some-parents)
        let want_root = self.posts.is_empty(); // blank space → root (None) tail draft

        // Ensure the blank-space root tail draft.
        if want_root && !self.drafts.iter().any(|d| d.parent.is_none()) {
            self.create_draft_node(None, window, cx);
        }
        // Ensure a docked tail draft for each leaf that lacks one.
        for parent in &leaf_parents {
            let has = self
                .drafts
                .iter()
                .any(|d| d.parent.as_deref() == Some(parent.as_ref()));
            if !has {
                self.create_draft_node(Some(parent.clone()), window, cx);
            }
        }

        // Prune empty, inactive drafts whose parent is no longer a tail parent
        // (an orphan, or a fork whose branch was committed). Compute the tail-set
        // as a local so the filter borrows no `self` method.
        let leaf_set: HashSet<&str> = leaf_parents.iter().map(|s| s.as_ref()).collect();
        let active = self.active_draft.clone();
        let stale: Vec<gpui::SharedString> = self
            .drafts
            .iter()
            .filter(|d| {
                let is_tail = match d.parent.as_deref() {
                    None => want_root,
                    Some(p) => leaf_set.contains(p),
                };
                Some(&d.id) != active.as_ref() && !is_tail && d.is_blank(cx)
            })
            .map(|d| d.id.clone())
            .collect();
        for id in stale {
            self.delete_draft(&id);
        }
    }

    /// Make `id` the active (floating) draft, retiring the previous one (which
    /// is deleted if it was an empty *fork*; an empty tail draft just docks).
    /// Resets the shared composer scroll.
    pub(crate) fn activate_draft(&mut self, id: gpui::SharedString, cx: &mut Context<Self>) {
        if self.active_draft.as_ref() != Some(&id) {
            self.retire_active_draft(cx);
        }
        // A reader who has started composing again owns the viewport: from here
        // the composer's own caret-into-view path drives the page, and the
        // post-submit pin must not race it (see `follow_streaming_tail`).
        // Through the seam, because the pin is only half of what a takeover
        // owes — writing `Inactive` alone left a find reveal still pending,
        // and a bare click into a draft types nothing, so nothing else
        // recovered it.
        self.reader_takes_the_page();
        self.tail_pin = super::TailPin::Inactive;
        // An editing session is beginning: seed the accessible value from the
        // draft as it stands. This is the seam every session passes through —
        // the band's Reply, a click on an inactive draft, the editor's own
        // `Focus` event, the quote paths — which is why it is *here* and not at
        // retirement. Without it a draft retired and re-opened (Escape, then
        // clicking back in) reports its pre-typing text forever: retirement
        // clears `active_draft` before any frame renders the composer
        // unfocused, and re-opening focuses the *same* draft, so neither of
        // `composer_aria_value`'s render-time conditions can ever fire.
        self.seed_composer_aria_value(&id, cx);
        self.active_draft = Some(id);
        self.composer_scroll.set_offset(point(px(0.), px(0.)));
        self.composer_prev_off_y = 0.0;
        self.composer_dock_runway = None;
        cx.notify();
    }

    /// Write the draft's current buffer into the accessible-value snapshot.
    /// A no-op when the id names no live draft (the caller's own guard clauses
    /// already cover that; this just refuses to invent a value).
    pub(crate) fn seed_composer_aria_value(&self, id: &gpui::SharedString, cx: &Context<Self>) {
        let Some(draft) = self.drafts.iter().find(|d| d.id == *id) else {
            return;
        };
        let text = SharedString::from(draft.editor.read(cx).value().to_string());
        *self.composer_aria_value.borrow_mut() = (id.clone(), text);
    }

    /// Re-activate a persisted (inactive) draft by index — the same call the
    /// inactive-draft click and the editor's `Focus` event make.
    #[doc(hidden)]
    pub fn activate_draft_for_test(&mut self, index: usize, cx: &mut Context<Self>) {
        if let Some(id) = self.drafts.get(index).map(|d| d.id.clone()) {
            self.activate_draft(id, cx);
        }
    }

    /// Deactivate the active draft (Escape / external request). An empty **tail**
    /// draft stays as the docked end-of-branch composer; an empty **fork** draft
    /// (a transient new branch) is deleted; a draft with content stays inline.
    pub(crate) fn deactivate_active_draft(&mut self, cx: &mut Context<Self>) {
        if self.active_draft.is_some() {
            self.retire_active_draft(cx);
            cx.notify();
        }
    }

    /// Clear the active draft; delete it only if it was an **empty fork** (an
    /// abandoned new branch). An empty tail draft is kept (docked) — it's the
    /// always-present composer at the end of its branch.
    fn retire_active_draft(&mut self, cx: &mut Context<Self>) {
        let Some(id) = self.active_draft.take() else {
            return;
        };
        // Any open band menu belongs to the retiring interaction — and so
        // does an exact-height resize: deactivating (or switching drafts)
        // reverts the sizing to the resting Max.
        self.band_menu = None;
        self.reset_composer_sizing();
        // An edit made a moment ago may not have been shared yet, and a node
        // deleted while the space still has its draft would come straight back.
        self.publish_draft(&id, cx);
        let Some(draft) = self.drafts.iter().find(|d| d.id == id) else {
            return;
        };
        let empty = draft.is_blank(cx);
        let parent = draft.parent.clone();
        if empty && !self.is_tail_parent(parent.as_deref()) {
            self.delete_draft(&id);
        }
    }

    /// Remove a draft from the tree and forget its editor/state. The parent
    /// scroller re-clamps onto a still-valid branch at render time
    /// (`active_child_index` clamps to the new child count).
    pub(crate) fn delete_draft(&mut self, id: &str) {
        self.drafts.retain(|d| d.id != id);
        self.layout.retain(&|live| live != id);
    }

    // -- Post --------------------------------------------------------------

    /// Route the composer's outward events when dispatched as actions (tests /
    /// menu). The editor's own subscription (see `create_draft`) is the
    /// production path; this keeps `Send`/`PostOnly` dispatchable.
    pub(crate) fn submit(&mut self, _: &Send, window: &mut Window, cx: &mut Context<Self>) {
        self.send_active_draft(false, window, cx);
    }

    pub(crate) fn post_only(&mut self, _: &PostOnly, window: &mut Window, cx: &mut Context<Self>) {
        self.send_active_draft(true, window, cx);
    }

    /// Persist the active draft — **Post** drives the space's notification
    /// plan (participants with matching notify policies respond, concurrently);
    /// `quiet` skips the plan (nobody is asked). Consumes the draft **only when
    /// the space accepts it**. A no-op with no active draft or on an empty
    /// draft; a rejected submit (the space is busy) leaves the draft intact and
    /// active.
    fn send_active_draft(&mut self, quiet: bool, window: &mut Window, cx: &mut Context<Self>) {
        let Some(active) = self.active_draft.clone() else {
            return;
        };
        self.publish_draft(&active, cx);
        let Some(draft) = self.drafts.iter().find(|d| d.id == active) else {
            return;
        };
        let shared = draft.shared.as_ref().map(|s| s.id.clone());
        let editor = draft.editor.clone();
        let parent = draft.parent.clone();
        let mut pending = draft.references.clone();
        pending.sort_by_key(|r| r.ordinal);
        // Compact the draft's ordinals onto `1..=N` at the durability
        // boundary. Draft ordinals may gap (removing a pending reference must
        // never renumber the survivors, whose markers already address them),
        // but app-core assigns edge ordinals `1..=N` **in supplied order** —
        // so the body's markers are rewritten to match in the same move. See
        // `compact_draft_references`.
        let (prompt, references) = compact_draft_references(editor.read(cx).value(), &pending);
        let prompt = prompt.trim().to_string();
        if prompt.is_empty() {
            return;
        }

        // The reply antecedent is the draft's parent, but only a real persisted
        // action id is valid (a `None`/synthetic parent → app-core uses the
        // tail).
        let reply_to = parent.and_then(|p| {
            self.posts
                .iter()
                .find(|post| post.action_id.as_deref() == Some(p.as_ref()))
                .and_then(|post| post.action_id.clone())
                .map(|s| s.to_string())
        });

        // Attempt the save/post FIRST, and consume the draft only if the space
        // **accepts** it. `Space::submit`/`post_only` return `false` whenever
        // the space is busy — a streaming turn *or* an in-flight save/plan whose
        // `post_runner` is occupied but which isn't streaming yet. Consuming the
        // draft up front (the previous behavior, which only checked
        // `is_streaming`) permanently lost the typed content when a Post landed
        // in that save window: the draft was deleted and the `false` ignored. A
        // rejected submit must leave the draft intact and active. Both mutations
        // and the consume below run in this one synchronous handler, so no frame
        // ever renders the draft beside the optimistic post.
        //
        // The draft's pending references ride the same accept-before-consume
        // contract: a rejected post leaves the draft **and its references**
        // exactly as they were (the compaction above is computed, never
        // written back), so nothing about the quote is lost.
        let (accepted, sequence) = self.space.update(cx, |s, cx| {
            let accepted = if quiet {
                s.post_only(prompt, reply_to, references, shared.clone(), cx)
            } else {
                s.submit(prompt, reply_to, references, shared.clone(), cx)
            };
            (accepted, s.post_sequence())
        });
        if !accepted {
            return;
        }

        // The optimistic post takes the draft's place immediately, but only
        // its own write receipt may release the editor. A later planning or
        // transcript-read error is not a failed write. Posting is a
        // deactivation, so the exact-height resize reverts with it.
        self.active_draft = None;
        self.reset_composer_sizing();
        let index = self
            .drafts
            .iter()
            .position(|d| d.id == active)
            .expect("accepted draft");
        let draft = self.drafts.remove(index);
        self.layout.retain(&|live| live != active.as_ref());
        self.posting_drafts.insert(sequence, draft);
        if let Some(shared) = shared {
            let space_id = self.space.read(cx).id().to_string();
            self.stores.drafts.update(cx, |drafts, cx| {
                drafts.begin_post(&space_id, &shared, sequence, cx)
            });
        }
        self.error = None;
        self.band_menu = None;
        self.cascade_notice = None;

        self.settle_on_new_post(window, cx);
        cx.notify();
    }

    /// The send `sequence` has its receipt. Every view passes it to the shared
    /// drafts, so the draft is settled even when the window that sent it has
    /// closed; only the sender holds the editor it was written in, and takes it
    /// back if the post was refused.
    pub(crate) fn settle_posted_draft(
        &mut self,
        sequence: u64,
        saved: bool,
        cx: &mut Context<Self>,
    ) {
        let space_id = self.space.read(cx).id().to_string();
        self.stores.drafts.update(cx, |drafts, cx| {
            drafts.settle_post(&space_id, sequence, saved, cx)
        });
        let Some(draft) = self.posting_drafts.remove(&sequence) else {
            return;
        };
        if !saved {
            // A render may have supplied a fresh empty tail while the write
            // ran. Replace that placeholder, never another draft's words.
            let placeholders: Vec<_> = self
                .drafts
                .iter()
                .filter(|other| other.parent == draft.parent && other.is_blank(cx))
                .map(|other| other.id.clone())
                .collect();
            for id in placeholders {
                self.delete_draft(&id);
            }
            let id = draft.id.clone();
            self.drafts.push(draft);
            // Keep a newer composing session where the reader put it. The
            // refused draft remains available beside it with all its words.
            if !self
                .drafts
                .iter()
                .any(|draft| self.active_draft.as_ref() == Some(&draft.id))
            {
                self.activate_draft(id, cx);
            }
            // No focus call here: a suspended mobile screen must preserve
            // its words without stealing the keyboard from the visible one.
        }
        cx.notify();
    }

    /// Land the reader on the post they just made: re-derive the snapshot so
    /// the new turn is in it, select the branch it joined, park the page at the
    /// end of that branch, and arm the tail pin.
    ///
    /// Each step is load-bearing, and the order is:
    ///
    /// - **Rebuild first.** `Space::submit`/`post_only` append the optimistic
    ///   user turn and *emit* `MessagesChanged`; gpui delivers that event after
    ///   this handler returns, so `self.posts` is still the pre-post snapshot
    ///   here and every measurement below would describe the document *before*
    ///   the post — scrolling to a "tail" a post short of the real one, which is
    ///   what left the window above the end (and tail-following disengaged).
    /// - **Then select.** The post lands where the draft was, so the branch is
    ///   usually already right — but saying so explicitly is what guarantees the
    ///   response attaches and renders where the reader is looking, the same
    ///   select-before-render rule the explicit asks follow (PR #218).
    /// - **Then scroll**, against the selected branch.
    /// - **Then pin**, because the document is not done growing: the persisted
    ///   reload re-keys the post (new node id → unmeasured → estimate, then the
    ///   warm pass measures it) and the response's own leaf follows. See
    ///   [`SpaceView::follow_streaming_tail`].
    fn settle_on_new_post(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        self.rebuild(cx);

        let page_width = self.page_width(window);
        let turns = self.stream_overlays(cx);
        let tree = self.effective_tree(page_width, &turns);
        // The optimistic turn is the last row of the fresh snapshot.
        if let Some(last) = self.posts.len().checked_sub(1) {
            let node = model::node_id(&self.posts, last);
            if model::node_ref(&tree, &node).is_some() {
                self.select_path_to(&tree, &node, page_width);
            }
        }
        self.scroll_to_tail(window, cx);
        self.tail_pin = super::TailPin::Converging;
    }

    // -- Asks --------------------------------------------------------------

    /// Route an explicit ask — a separator's `Ask ▸ <participant>`, the
    /// cascade notice's "Ask to continue", or a retry — to the shared
    /// [`Space::ask`]. Closes any open band menu + the cascade notice, applies
    /// the tail-draft rule, selects **the branch the new turn's streaming leaf
    /// lands on**, and parks the page at its end.
    ///
    /// Selecting the *target's* path is not enough: an ask on a post that has
    /// already been replied to mints a **new sibling** branch, and the target's
    /// strip stays on the branch it was resting on — the reply then streams
    /// somewhere the reader can't see (task 46, bug 3). The new leaf does not
    /// exist in this frame's tree, so the selection is deferred through
    /// [`SpaceView::pending_select`], which runs after the next frame's
    /// `sync_scrolls` has minted the strip's handle.
    ///
    /// **The tail-draft rule** (asking at the end of a branch): an **empty**
    /// draft replying to the target is discarded — the UI tracks the new tail
    /// (once the response lands, `sync_tail_drafts` docks a fresh composer
    /// under it); a draft **with content** is kept exactly as it is — it
    /// becomes its own sibling branch beside the incoming response and stays
    /// active in the composer if it was.
    pub fn ask_participant(
        &mut self,
        participant_id: String,
        target_action_id: String,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        // Whichever surface asked is about to go.
        let held = self.band_menu_focus.contains_focused(window, cx)
            || self
                .band_focus
                .iter()
                .any(|f| f.contains_focused(window, cx));
        self.band_menu = None;
        self.cascade_notice = None;
        self.error = None;
        self.hand_back_focus(held, window, cx);

        // The tail-draft rule: discard an *empty* draft on the ask's target.
        let empty_draft = self
            .drafts
            .iter()
            .find(|d| d.parent.as_deref() == Some(target_action_id.as_str()) && d.is_blank(cx))
            .map(|d| d.id.clone());
        if let Some(id) = empty_draft {
            if self.active_draft.as_ref() == Some(&id) {
                self.active_draft = None;
                self.reset_composer_sizing();
                window.focus(&self.focus_handle, cx);
            }
            self.delete_draft(&id);
        }

        let started = self.space.update(cx, |s, cx| {
            s.ask(participant_id, target_action_id.clone(), cx)
        });
        if let Some(seq) = started {
            self.select_turn_branch(seq);
        }
        cx.notify();
    }

    /// Bring the branch turn `seq`'s streaming leaf lands on onto the selected
    /// path, and park the page at its end — on the next render, where the leaf
    /// exists in the tree (see [`SpaceView::ask_participant`]).
    ///
    /// The leaf is an **ephemeral** render key, and nothing sequences a render
    /// between the ask and the turn's completion (gpui draws from the
    /// platform's frame callback; a turn completes in an ordinary foreground
    /// task). A turn that lands first is followed onto its post by
    /// [`Self::follow_completed_turn`].
    pub(crate) fn select_turn_branch(&mut self, seq: u64) {
        self.pending_select = Some(PendingSelect {
            node: model::streaming_node_id(seq),
            settle: PendingSettle::BranchEnd,
        });
    }

    /// **Selection follows the turn through its completion** — the same
    /// doctrine as `rethread_drafts` / `retarget_tree_focus` forwarding a
    /// window-local reference through *item* identity on rebuild. A turn's
    /// streaming leaf is an ephemeral render key: on `SpaceEvent::TurnEnded`
    /// the leaf is already gone and the post the turn wrote stands in its
    /// place, so whatever was aimed at the leaf is re-aimed at that post
    /// (delivered before the frame that would act on it).
    ///
    /// Two things can be aimed at the leaf, and the difference is only where
    /// the page comes to rest:
    ///
    /// - **A pending selection** (an ask/retry whose turn landed before any
    ///   frame consumed the request — see [`Self::select_turn_branch`]): the
    ///   reader has not been taken anywhere yet, so it settles at the end of
    ///   the branch (`BranchEnd`, which is the end of what was *written* there
    ///   — see [`Self::scroll_to_branch_end`]). Without this the new branch
    ///   stayed unselected — the very failure the deferral exists to prevent
    ///   (task 46, bug 3), one frame later. The request's **settle mode is
    ///   kept as it was**: only the node identity forwards, so a request that
    ///   was preserving a parked reader (below) does not become a jump.
    /// - **A reader parked on the leaf** (`selected_turn`, what the last frame
    ///   observed): branch selection is *positional* — a strip's scroll offset
    ///   resolved to a child index — and a turn's persisted response is
    ///   inserted among the target's posts, **ahead of** any still-streaming
    ///   sibling overlay. In a fan-out where the selected turn completes first,
    ///   that index then addresses another participant's stream and the view
    ///   switches away from the answer being read. Re-selecting by identity
    ///   fixes the index; the page must not move (`Stay`) — the reader is
    ///   already where they want to be.
    ///
    /// **The parked case yields to a pending request for anything else**, which
    /// is the newest-intent rule: a pending selection is an ask (or a fork
    /// draft) the reader made *after* the turn now landing, and following the
    /// older turn would quietly undo it. The pending case has no such conflict
    /// — the request being re-aimed is the reader's latest intent.
    ///
    /// A turn that wrote **no** post (a decline) has no branch to offer: a
    /// pending request is dropped rather than left naming a node that can never
    /// appear, and a parked reader is left alone (there is nothing to follow —
    /// the leaf simply collapses).
    pub(crate) fn follow_completed_turn(&mut self, seq: u64, response_action_id: Option<&str>) {
        let leaf = model::streaming_node_id(seq);
        // The settle mode a pending request carries is the **reader's**
        // situation, not the turn's: `BranchEnd` because they asked to be taken
        // to this answer, `Stay` because they are already somewhere they chose.
        // A retarget forwards the node identity and *keeps* that mode — see the
        // `match` below.
        let aimed_settle = self
            .pending_select
            .as_ref()
            .filter(|p| p.node == leaf)
            .map(|p| p.settle);
        let aimed_at_leaf = aimed_settle.is_some();
        // Something newer is already asked for: the reader's latest intent wins.
        if !aimed_at_leaf && self.pending_select.is_some() {
            return;
        }
        let parked = self.selected_turn.get();
        // Parked on a *different* turn's stream: the completing turn's post is
        // inserted ahead of every still-streaming sibling, so the reader's
        // index now addresses someone else's leaf. Same swap, same cure — hold
        // their branch by naming the leaf they are actually on.
        if !aimed_at_leaf && let Some(other) = parked.filter(|s| *s != seq) {
            self.pending_select = Some(PendingSelect {
                node: model::streaming_node_id(other),
                settle: PendingSettle::Stay,
            });
            return;
        }
        let parked = parked == Some(seq);
        if !aimed_at_leaf && !parked {
            return;
        }
        match response_action_id {
            Some(id) => {
                self.pending_select = Some(PendingSelect {
                    node: SharedString::from(id.to_string()),
                    // **A retarget never upgrades the settle.** An existing
                    // request already recorded why the reader is being moved
                    // (or not); this only changes *which node* answers it. A
                    // parked reader whose branch was preserved with `Stay` when
                    // a sibling landed must still be `Stay` when their own turn
                    // lands a moment later — otherwise the second completion
                    // scrolls them to a tail they never asked for. A request
                    // minted here, for a reader with none, is `Stay` for the
                    // same reason: they chose where they are.
                    settle: aimed_settle.unwrap_or(PendingSettle::Stay),
                })
            }
            // Only the doomed request is dropped; an unrelated one already
            // returned above.
            None if aimed_at_leaf => self.pending_select = None,
            None => {}
        }
    }

    // -- Scrolling ---------------------------------------------------------

    /// Scroll the page so the bottom of the selected branch (the composer /
    /// streaming leaf) sits at the window bottom.
    pub(crate) fn scroll_to_tail(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let viewport = self.page_size(window);
        let turns = self.stream_overlays(cx);
        let tree = self.effective_tree(viewport.width, &turns);
        self.scroll_to_branch_end(&tree, viewport.width, viewport.height);
    }

    /// The same, against a tree the caller already has (`render`'s).
    ///
    /// **"The end" is the end of what was written** (`layout::page_end_ys`),
    /// not the end of the document: by the time a settle runs,
    /// `sync_tail_drafts` may already have docked a fresh composer under the
    /// branch, and its runway is a whole window of speculative space to scroll
    /// past the last word into (task 46, bug 2 — the same rule tail-following
    /// obeys, from the same definition).
    pub(crate) fn scroll_to_branch_end(
        &self,
        roots: &[TreeNode],
        page_width: gpui::Pixels,
        window_h: gpui::Pixels,
    ) {
        self.set_page_scroll_y(self.page_end_ys(roots, page_width, window_h).content);
    }

    /// Dock the active draft at its "home": its slot top around 40% of the
    /// window, computed from the (already-selected) tree. A tall mobile bar
    /// needs a higher slot so it crosses its actual floating threshold.
    pub(crate) fn dock_active_draft(
        &self,
        roots: &[TreeNode],
        page_width: gpui::Pixels,
        window_h: gpui::Pixels,
    ) {
        let y = self.dock_active_draft_y(roots, page_width, window_h);
        self.set_page_scroll_y(y);
    }

    /// The page scroll `y` [`Self::dock_active_draft`] rests at.
    fn dock_active_draft_y(
        &self,
        roots: &[TreeNode],
        page_width: gpui::Pixels,
        window_h: gpui::Pixels,
    ) -> f32 {
        let doc_top = self.placeholder_doc_top(roots, page_width, window_h);
        let target = window_h.as_f32() * 0.4;
        let target = if self.mobile {
            // Resizing can put the float line above the usual home position.
            // Cross it by a pixel, past render_active_draft's half-pixel
            // tolerance, so "See in context" actually docks the draft.
            let float_top = window_h.as_f32() - self.composer_float_bar_h(window_h);
            target.min(float_top - 1.0)
        } else {
            target
        };
        (target - doc_top).min(0.0)
    }

    /// "See in context": dock the active draft back at its place in the branch.
    /// Glided rather than jumped — the reader asked to be taken somewhere, and
    /// the travel is what says where from (see [`super::nav::PageGlide`]).
    pub(crate) fn go_home(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let viewport = self.page_size(window);
        let turns = self.stream_overlays(cx);
        let tree = self.effective_tree(viewport.width, &turns);
        if let Some(active) = self.active_draft.clone()
            && model::node_ref(&tree, &active).is_some()
        {
            self.select_path_to(&tree, &active, viewport.width);
            let y = self.dock_active_draft_y(&tree, viewport.width, viewport.height);
            self.glide_page_to(y, window, cx);
        }
        cx.notify();
    }

    /// The pre-dock glide: ease a scrolled floating composer's internal offset
    /// toward its top as the page approaches the dock threshold, so the content
    /// sits at exactly its top the moment the composer docks — instead of
    /// docking mid-scroll and unwinding afterwards.
    ///
    /// **Zone-gated.** The glide engages only while the dock threshold sits
    /// *under* the floating bar: the draft's would-be dock top (its slot top —
    /// the same value the dock decision in [`Self::render_active_draft`]
    /// compares against the float line) between the float line and the window
    /// bottom — the last `float_bar_h` (at most half a window) of page travel
    /// before docking. Outside that zone a page
    /// scroll never moves the internal content ([`dock_runway`] saturates, so
    /// consecutive frames read equal runways and step nothing).
    ///
    /// **Robust by form, not by bookkeeping.** Each step scales the offset by
    /// the ratio of runway remaining ([`approach_glide_offset`]), and ratios
    /// telescope: any monotone descent through the zone yields the same offset
    /// at a given runway no matter where the scroll stopped and restarted, a
    /// retreat (scrolling away from the dock) deliberately leaves the offset
    /// alone — the glide never reverses — and a step that lands on (or jumps
    /// past) the threshold multiplies by zero, so the offset is **exactly**
    /// zero at dock by construction, with no accumulated error to correct. The
    /// dock ramp ([`composer_bar_h`]) remains the geometric backstop: once
    /// docked, the growing scroll viewport clamps out any residual offset from
    /// a path this glide can't see (a mid-zone resize, a document reflow).
    ///
    /// Runs once per `render`, after the frame's page offset is final and
    /// before the frozen-offset baseline (`composer_prev_off_y`) is taken — so
    /// every page-scroll source drives it (wheel anywhere in the window,
    /// minimap drag, tail-follow, programmatic docks like [`Self::go_home`]),
    /// not just wheel events over the bar, and the wheel handler's
    /// frozen-offset restore can never undo an eased step.
    pub(crate) fn glide_composer_toward_dock(
        &mut self,
        roots: &[TreeNode],
        page_width: gpui::Pixels,
        window_h: gpui::Pixels,
    ) {
        // Only an active draft on its own branch ever docks; anything else
        // resets the tracking so a stale runway can't seed a bogus first step
        // when the composer next lands on-path.
        let on_path = match self.active_draft.as_ref() {
            Some(active) => self.selected_leaf_id(roots, page_width).as_ref() == Some(active),
            None => false,
        };
        if !on_path {
            self.composer_dock_runway = None;
            return;
        }
        // A resize drag moves the float line itself: runway deltas during it
        // are the handle, not page travel toward the dock, and easing on them
        // would unwind scroll the user didn't approach with. Suspend and
        // re-baseline once the drag ends.
        if self.composer_resize.is_some() {
            self.composer_dock_runway = None;
            return;
        }

        let win = window_h.as_f32();
        let float_bar_h = self.composer_float_bar_h(window_h);
        let float_top = win - float_bar_h;
        let dock_top =
            self.placeholder_doc_top(roots, page_width, window_h) + self.clamped_scroll_y();
        let runway = dock_runway(dock_top, float_top, win);
        if let Some(prev) = self.composer_dock_runway {
            let off = self.composer_scroll.offset();
            let eased = approach_glide_offset(off.y.as_f32(), prev, runway);
            if (eased - off.y.as_f32()).abs() > 0.01 {
                self.composer_scroll.set_offset(point(off.x, px(eased)));
            }
        }
        self.composer_dock_runway = Some(runway);
    }

    // -- The separator resize handle -----------------------------------------

    /// Begin a separator-handle resize drag: snapshot the grab (pointer `y` +
    /// the bar's current height) and switch the sizing to **Exact**
    /// immediately — grabbing the handle *means* sizing the bar independent of
    /// its content, including in excess of it. The fraction snapshots the
    /// bar's *current* ratio rather than the stored cap, so nothing jumps
    /// under the grab: a Max bar resting below its cap starts the drag exactly
    /// where it rests.
    pub(crate) fn start_composer_resize(
        &mut self,
        pointer_y: f32,
        bar_h: f32,
        win: f32,
        cx: &mut Context<Self>,
    ) {
        if win <= 0.0 {
            return;
        }
        self.composer_fraction = (bar_h / win).clamp(0.01, COMPOSER_FRACTION_MAX);
        self.composer_sizing = ComposerSizing::Exact;
        self.composer_resize = Some(ComposerResizeDrag {
            start_y: pointer_y,
            start_bar_h: bar_h,
        });
        cx.notify();
    }

    /// The smallest honest Exact fraction for this window: at least
    /// [`COMPOSER_FRACTION_MIN`], raised to the share the bar's *fixed*
    /// surfaces (top chrome + the compact action bar) occupy **plus one
    /// scaled prose line of editor viewport** — the bar is a writing surface,
    /// and a minimum that seats only chrome would clip the draft and its
    /// caret entirely (resizing does not arm a caret reveal). Below the
    /// floor, stored fractions all render at the same clamped height — a
    /// dead zone where arrow steps are visually inert and the slider's
    /// reported value drifts from the handle — so every writer of the
    /// fraction, and the slider's reported range, clamps here; the
    /// render-side height clamp remains only as the backstop for a stored
    /// fraction the window shrank out from under.
    pub(crate) fn composer_min_fraction(&self, win: f32) -> f32 {
        if win <= 0.0 {
            return COMPOSER_FRACTION_MIN;
        }
        let line = super::PROSE_FONT_SIZE.as_f32() * self.layout.scale() * super::PROSE_LINE_HEIGHT;
        let fixed = (Self::composer_chrome() + self.composer_gutters.get().bottom + line).min(win);
        (fixed / win).clamp(COMPOSER_FRACTION_MIN, COMPOSER_FRACTION_MAX)
    }

    /// One motion step of the resize drag: the bar's top edge follows the
    /// pointer as a delta from the grab (up = taller), clamped to the
    /// fraction bounds. A no-op with no drag in flight, so the window-global
    /// listeners can stay registered unconditionally (the minimap pattern).
    pub(crate) fn update_composer_resize(
        &mut self,
        pointer_y: f32,
        win: f32,
        cx: &mut Context<Self>,
    ) {
        let Some(drag) = self.composer_resize else {
            return;
        };
        if win <= 0.0 {
            return;
        }
        let bar_h = drag.start_bar_h + (drag.start_y - pointer_y);
        let fraction = (bar_h / win).clamp(self.composer_min_fraction(win), COMPOSER_FRACTION_MAX);
        if (fraction - self.composer_fraction).abs() > f32::EPSILON {
            self.composer_fraction = fraction;
            cx.notify();
        }
    }

    /// Nudge the composer's height by one keyboard step — the resize handle's
    /// keyboard equivalent of a drag. `up` grows the bar (the same direction
    /// dragging its top edge upward does).
    ///
    /// A `Role::Slider` that only answers the mouse is a tab stop where the
    /// arrows do nothing, which is the dead-stop shape `crate::focus` exists to
    /// prevent — so the handle either adjusts from the keyboard or should not
    /// be focusable at all. It adjusts.
    #[doc(hidden)]
    pub fn nudge_composer_fraction(&mut self, up: bool, win: f32, cx: &mut Context<Self>) {
        let delta = if up {
            COMPOSER_FRACTION_STEP
        } else {
            -COMPOSER_FRACTION_STEP
        };
        let next = (self.composer_fraction + delta)
            .clamp(self.composer_min_fraction(win), COMPOSER_FRACTION_MAX);
        if (next - self.composer_fraction).abs() <= f32::EPSILON {
            return;
        }
        // Same switch the drag makes: an explicit size is Exact, so the bar can
        // exceed its content rather than shrink back to it.
        self.composer_fraction = next;
        self.composer_sizing = ComposerSizing::Exact;
        cx.notify();
    }

    /// End the resize drag (mouse-up, or a move with no button held). The
    /// sizing stays **Exact** — only deactivation reverts it.
    pub(crate) fn end_composer_resize(&mut self, cx: &mut Context<Self>) {
        if self.composer_resize.take().is_some() {
            cx.notify();
        }
    }

    /// Revert the sizing mode to the resting **Max** and drop any in-flight
    /// resize drag. Called whenever the composer deactivates (Escape, a post
    /// consuming the draft, an ask discarding it) or a different draft is
    /// selected. The *fraction* deliberately survives — it remains this
    /// window's cap until the window closes or the handle is dragged again;
    /// only the exact-height pin reverts.
    pub(crate) fn reset_composer_sizing(&mut self) {
        self.composer_sizing = ComposerSizing::Max;
        self.composer_resize = None;
    }

    /// The composer's accessible value, **frozen while it holds keyboard
    /// focus**.
    ///
    /// The composer is the one place in the app whose text changes on every
    /// keystroke, and assistive technology re-reads a focused control's entire
    /// value whenever it changes — so a value wired straight to the buffer
    /// would re-speak the whole draft per character. Zed's own text field
    /// freezes for exactly this reason, and the audit (§4) makes it the rule
    /// for us.
    ///
    /// So it refreshes at settled moments only. Two are decided here: a frame
    /// where the composer does **not** hold focus — precisely when a
    /// screen-reader user is reviewing the draft rather than writing it — and
    /// (as a backstop) a frame whose draft is not the one the snapshot names,
    /// for any path that makes a draft active without going through
    /// [`Self::activate_draft`]. The third and most important is decided
    /// *there*: **activation seeds the snapshot**, which is what makes a
    /// retired-and-re-opened draft report the text it actually holds.
    fn composer_aria_value(
        &self,
        draft_id: &SharedString,
        editor: &Entity<MarkdownEditorState>,
        window: &Window,
        cx: &Context<Self>,
    ) -> SharedString {
        let state = editor.read(cx);
        let mut snapshot = self.composer_aria_value.borrow_mut();
        if snapshot.0 != *draft_id || !state.focus_handle(cx).is_focused(window) {
            snapshot.0 = draft_id.clone();
            snapshot.1 = SharedString::from(state.value().to_string());
        }
        snapshot.1.clone()
    }

    /// The composer's current accessible value — the frozen snapshot
    /// [`Self::composer_aria_value`] maintains. `aria_value` reaches the
    /// emitted AccessKit tree, which is unobservable at this pin, so the freeze
    /// itself is regression-tested through the computation.
    #[doc(hidden)]
    pub fn composer_aria_value_for_test(&self) -> SharedString {
        self.composer_aria_value.borrow().1.clone()
    }

    // -- The floating composer ---------------------------------------------

    /// The active draft's editor, pinned over the bottom and styled like a post.
    /// Floats (bottom-aligned, overlaying the conversation) when its in-flow slot
    /// is below the fold or when the user has swiped to another branch while
    /// editing; docks to the slot when scrolled to on its own branch. Renders
    /// nothing when no draft is active.
    pub(crate) fn render_active_draft(
        &self,
        roots: &[TreeNode],
        page_width: gpui::Pixels,
        window_h: gpui::Pixels,
        window: &Window,
        cx: &Context<Self>,
    ) -> AnyElement {
        let Some(active) = self.active_draft.clone() else {
            return div().into_any_element();
        };
        let Some(draft) = self.drafts.iter().find(|d| d.id == active) else {
            return div().into_any_element();
        };
        let editor = draft.editor.clone();
        let draft_id = draft.id.clone();
        // Height the pending-reference rail claims from the composer bar — the
        // distance between the two flow marks that bracketed it last frame,
        // not a row-count formula. It is subtracted from the editor's runway
        // floor below so the two share the bar, and folded into the bar's
        // natural height by `record_height`, so the rail is part of what the
        // composer sizes itself to rather than something hanging below the
        // fold.
        let draft_rail_h =
            (self.composer_rail_bottom.get() - self.composer_rail_top.get()).max(0.0);
        let theme = cx.theme();
        let page_layout = page_layout(page_width);
        let bw = px(page_layout.body_width);

        // On its own branch the overlay docks to its placeholder; off it (swiped
        // to a sibling while editing) it always floats.
        let on_path = self.selected_leaf_id(roots, page_width).as_ref() == Some(&active);

        let win = window_h.as_f32();
        // The composer slot's document top — everything on the selected path
        // above it (independent of `page_scroll`). The docked caret-into-view
        // path adds the editor's content-local caret span to this to get the
        // caret's absolute document position and follows it with `page_scroll`.
        let page_slot_doc_top = self.placeholder_doc_top(roots, page_width, window_h);
        let chrome = Self::composer_chrome();
        // The top chrome's render split (see `composer_scroll_gap`): the thin
        // separator stays outside the scroll clip, the rest rides inside the
        // scroll content. Together they are exactly `chrome`, so all the
        // height/dock math below stays in terms of the total.
        let scroll_gap = composer_scroll_gap();

        // The floating bar height under the window's fraction + sizing mode
        // (the dynamic replacement for the old fixed 50% cap) — the same
        // helper the glide and the off-branch floating pad read, so the three
        // can't disagree on the bar.
        let float_bar_h = self.composer_float_bar_h(window_h);
        let float_top = win - float_bar_h;
        let slot_top = if on_path {
            Some(self.placeholder_doc_top(roots, page_width, window_h) + self.clamped_scroll_y())
        } else {
            None
        };
        // Docked, the bar's top edge *is* its slot top — the surface abuts the
        // separator band above it exactly as a post row abuts its band, and the
        // bar starts moving with the page the moment its slot reaches the float
        // line (an inset here would both open a band-to-surface gap no post
        // seam has and let the floating bar overlap its own slot's first pixels
        // before docking engaged). The whole `POST_PAD_Y` between slot top and
        // editor content is the bar's top chrome.
        let top_y = match slot_top {
            Some(s) => float_top.min(s),
            None => float_top,
        };

        let overlayed = top_y >= float_top - 0.5;
        let docked = !overlayed;
        self.composer_overlayed.set(overlayed);

        let compact_gutters = self.composer_gutters.get();
        let compact_bottom_h = compact_gutters.bottom;
        // The compact byline is **docked-only**: the floating bar carries no
        // attribution (matching the Sides bar, whose byline sits beside it),
        // and the docked bar shows "You" at a post's metadata position. The
        // reveal ramps over the first stretch of page travel past the dock
        // threshold, driving an equal dead-space inset (outside the scroll
        // clip, between separator and body) and the byline's opacity — the
        // editor slides down to its post-parity offset as the byline fades in
        // over it, the two locked a constant metadata-gap apart.
        let reveal = super::layout::dock_reveal_progress(float_top, top_y);
        let compact_inset = compact_gutters.top * reveal;
        let full_h = self.composer_natural_height().max(win);
        let bar_h = composer_bar_h(
            float_bar_h,
            full_h,
            float_top,
            top_y,
            self.doc_reserve(),
            docked,
        );
        let body_h = (bar_h - chrome).max(0.0);
        let editor_body_h = (body_h - compact_inset - compact_bottom_h).max(0.0);
        // **The visible quad is not the bar.** `bar_h` above is the composer's
        // *virtual* geometry — the scroll viewport the ramp grows so a scrolled
        // composer's internal offset eases to its top by the time it docks. The
        // painted background quad is a separate, window-clipped rectangle:
        //
        // - at the **top**, when the draft's slot scrolls above the viewport
        //   `top_y` goes negative and a quad hanging above the window top shows
        //   its square mid-section in the corner notches (its own corners are
        //   off-screen, so per-element rounding can't help) — pin the quad's
        //   top at the window edge, hang the inner content at the virtual
        //   offset, and round the quad's top corners when it owns that edge;
        // - at the **bottom**, end the quad exactly at the window edge so its
        //   rounded bottom corners align with the window's (a quad clipped
        //   mid-body by the chrome frame would show square corners there).
        //
        // Clamping `bar_h` itself instead — which is what this used to do —
        // pinned the scroll viewport to the *visible* height, so `scroll_max`
        // never reached zero and a docked composer stayed scrolled off its own
        // top by `doc_reserve + rail`, cut off at the bottom by the same
        // amount. For a floating composer all of this is an identity
        // (`win - top_y == float_bar_h`, `content_shift == 0`).
        let bar_top = top_y.max(0.0);
        let content_shift = top_y - bar_top; // ≤ 0: inner content overhang
        let quad_h = (bar_h + content_shift).min(win - bar_top).max(0.0);
        let covers_top = bar_top <= 0.5;
        // **What the quad clipped, the footer must not lose.** `bar_h` is
        // virtual (see above), and mid-dock the ramp carries the bar's *bottom*
        // past the window edge: the bar's bottom is `top_y + bar_h`, which the
        // ramp drives from exactly `win` (at the float line) to `doc_reserve +
        // full_h` (fully docked) — always ≥ `win`, by up to a `doc_reserve`.
        // The `.min()` above clips the painted quad back to the window, and the
        // footnote rail — laid out at the end of the body's flow, i.e. at the
        // end of the *virtual* runway — went with the clipped part. Hence the
        // rail vanishing on a docked composer and reappearing only once the
        // page reached the very end, where the two bottoms coincide again.
        //
        // The rail is the bar's footer, so it belongs on the bar's *visible*
        // bottom edge. Taking the clipped tail out of the editor's runway floor
        // below moves the rail up by exactly what was cut — no more, so it
        // still lands flush on that edge with its own breath beneath it. When
        // the draft's text is genuinely taller than the runway the floor
        // doesn't bind, and the rail keeps following the text below the fold
        // (where the page scroll reaches it) rather than overlaying it.
        let clipped_tail = (bar_h + content_shift - quad_h).max(0.0);
        // The composer scrolls internally only when floating *and* its content
        // exceeds the visible bar — i.e. it's capped at the window's composer
        // fraction (or pinned under it, with Exact sizing).
        // When it's floating at its natural height (content fits, incl. empty /
        // one line) the editor's `min_height` fills the bar exactly, so there's
        // nothing to scroll; letting the wheel fall through to the page (below)
        // scrolls the conversation underneath instead of trapping it. When docked
        // the page owns the scroll regardless.
        let composer_scrollable =
            overlayed && (self.composer_floating_natural_height() > bar_h + 0.5);
        self.composer_scrollable.set(composer_scrollable);
        // The internal fold shadow appears once actual *text* is cut at the
        // fold — the first `scroll_gap` of internal scroll only consumes the
        // in-content spacer, and a shadow over that still-blank strip would
        // announce a cut that hasn't happened.
        let scrolled_down = self.composer_scroll.offset().y.as_f32() < -(scroll_gap + 0.5);
        // The same reveal condition `sync_composer_gutters` reserved heights
        // from, so the bottom action bar renders exactly when
        // `compact_bottom_h` holds its room.
        let actions_revealed = !editor.read(cx).is_empty() || self.window_input.read(cx).alt_held();
        // Whether the internal scroll still has content below the fold — the
        // condition for the bottom bar's upward fold shadow. `scroll_max` is
        // the floating natural height less the bar (the same overflow
        // `composer_scrollable` reads).
        let more_below = composer_scrollable
            && self.composer_scroll.offset().y.as_f32()
                > -((self.composer_floating_natural_height() - bar_h).max(0.0)) + 0.5;

        // The Sides byline takes the scroll gap as a top margin: the h_flex
        // below pads only the separator, so without it the byline would ride
        // up by the gap — it must stay aligned with the (unscrolled) first
        // text line, exactly where a post's gutter sits. ("See in context"
        // lives with the other verbs on the action side, not here.) The
        // compact byline is not a flex child at all — see the dock-reveal
        // overlay below.
        let byline = super::post::byline_gutter(
            page_layout,
            msg::chat_author_you(cx),
            theme.info,
            Some(super::post::DRAFT_BYLINE_OPACITY),
        )
        .mt(px(scroll_gap));

        let mut body = div()
            .id("space-composer-body")
            // WebKit requires the request in the originating touch gesture;
            // focusing the shared editor alone does not summon its keyboard.
            .when(self.mobile, |d| {
                d.capture_any_mouse_down(|_, window, _| window.request_virtual_keyboard())
            })
            .w(bw)
            // The body owns the chrome's in-content share: its frame reaches up
            // to the separator (the clip fold), and the first `scroll_gap` of
            // its content is the spacer below. Viewport and content both grow
            // by the same `scroll_gap`, so `scroll_max` — and with it the
            // glide, the dock ramp, and the caret math — is untouched.
            .h(px(editor_body_h + scroll_gap))
            // Scroll tracking stays on **unconditionally**, even when the composer
            // owns no scroll session — the dock transition depends on it. A
            // scrolled floating composer's offset is walked to its top *before*
            // docking by the pre-dock glide (`glide_composer_toward_dock`, run
            // each render while the dock threshold is under the floating bar),
            // and once docked, `bar_h` (and thus `body_h`, the scroll viewport)
            // ramps up toward the full content height so gpui clamps any residual
            // offset to 0 — the backstop for paths the glide can't see. Keeping
            // `track_scroll` off while docked (an earlier version) abandoned the
            // offset the instant the composer docked and snapped the content.
            // A fit-height composer can't scroll regardless (`scroll_max == 0` once
            // the measuring canvas is pinned — see `record_height`), so always-on
            // reintroduces no phantom scroll.
            .overflow_y_scroll()
            .track_scroll(&self.composer_scroll)
            .on_scroll(cx.listener(|this, ev: &ScrollEvent, window, cx| {
                if matches!(ev.touch_phase, TouchPhase::Started) {
                    this.scroll_owner = None;
                }
                let delta_y = ev.delta.pixel_delta(window.line_height()).y.as_f32();
                if delta_y == 0.0 {
                    return;
                }
                // The composer *owns* the wheel (internal scroll, page locked out)
                // only when floating with real overflow; otherwise the page does —
                // so a floating fit-height composer scrolls the conversation
                // underneath (letting it dock), and a scrolled composer nearing
                // its dock lets the page scroll while the pre-dock glide walks
                // its frozen offset to the top (`glide_composer_toward_dock`).
                let owner = *this
                    .scroll_owner
                    .get_or_insert(if this.composer_scrollable.get() {
                        ScrollOwner::Composer
                    } else {
                        ScrollOwner::Body
                    });
                // Scrolling any surface is the reader taking the page — and
                // the Composer arm stops propagation, so the page's own
                // listener never reaches `note_scroll_activity` to do it.
                this.reader_takes_the_page();
                match owner {
                    ScrollOwner::Composer => cx.stop_propagation(),
                    ScrollOwner::Body => {
                        let off = this.composer_scroll.offset();
                        this.composer_scroll
                            .set_offset(point(off.x, px(this.composer_prev_off_y)));
                    }
                }
            }))
            // The top chrome's in-content share (`composer_scroll_gap`): an
            // in-flow spacer, so unscrolled text sits exactly `chrome` below
            // the bar top while a scrolled composer carries the gap away with
            // the content and clips at the thin separator. A child, not
            // padding on this div — padding joins gpui's scrollable extent
            // and would let a fit-height composer scroll by the gap.
            .child(div().h(px(scroll_gap)))
            // "Notes editor" affordance owned by the editor itself: `min_height`
            // grows it to fill the docked runway, and a click in the blank tail
            // below the text resolves to document end inside the editor (see
            // `MarkdownEditor::min_height` / `offset_for_position`). No overlay
            // listener — a click on the text stays a normal caret placement.
            // `body_h` already carries the half-pad breath (folded into
            // `content` by `record_height` below), so the editor's excess starts
            // right under the last line — no dead strip.
            .child({
                let menu_editor = editor.clone();
                MarkdownEditor::new(&editor)
                    // The footnote rail below shares the bar's height, so the
                    // editor's runway floor is the bar minus the rail — the
                    // rows are single-line by construction (`truncate`), so
                    // the reservation is exact rather than a guess — minus
                    // whatever the window clipped off the bar's virtual bottom
                    // (`clipped_tail`), so the rail lands on the *visible*
                    // edge instead of below it.
                    .style(prose_style(cx))
                    .min_height(px((editor_body_h
                        - draft_rail_h
                        - bottom_breath()
                        - clipped_tail)
                        .max(0.0)))
                    // The editable context menu (Cut / Copy / Paste / Select All).
                    .on_context_menu(cx.listener(
                        move |this, at: &gpui::Point<gpui::Pixels>, window, cx| {
                            this.open_context_menu(
                                *at,
                                menu_editor.clone(),
                                ContextTarget::Editable,
                                window,
                                cx,
                            );
                        },
                    ))
            })
            // The draft's pending quotes, as footnotes — the same rail a
            // posted exchange carries, right where it will be once posted.
            // The draft's pending quotes, as footnotes, bracketed by the two
            // zero-height flow marks that measure exactly how much room they
            // take (see `references::flow_mark`). With no rail the marks
            // coincide and the reservation is zero — no special case.
            .child(super::references::flow_mark(self.composer_rail_top.clone()))
            .children(self.render_draft_footnotes(&draft_id, true, cx))
            .child(super::references::flow_mark(
                self.composer_rail_bottom.clone(),
            ))
            // The bottom breath — the mirror of the top `scroll_gap` spacer, a
            // real in-flow child so a scrolled composer's content stops a
            // breath above the fold instead of pinning its last line (or the
            // rail) against it. See `bottom_breath` for how it composes with
            // the rail's own padding.
            .child(div().h(px(bottom_breath())))
            // Measure the composer body's *natural* content height — the
            // editor's own laid-out text (decoupled from the `min_height`
            // floor, so growing the editor to fill the runway doesn't feed
            // back into the height that sizes it) plus the rail's measured
            // occupancy plus the breath spacer above — a straight sum of
            // rendered elements, so the bar reserves exactly what the body
            // draws.
            .child(record_height(
                self.composer_content_h.clone(),
                self.composer_rail_top.clone(),
                self.composer_rail_bottom.clone(),
                editor.downgrade(),
                cx.entity().downgrade(),
                bottom_breath(),
            ))
            // Scroll the caret into view after an edit. Runs in the paint phase
            // (a later sibling than the editor, so this frame's post-edit
            // `last_blocks`/`last_bounds` are fresh — the same ordering
            // `record_height` relies on), gated on the `composer_caret_scroll_pending`
            // flag so it fires once per edit and never fights a manual scroll.
            // Branches on the composer configuration: a floating-with-overflow
            // composer owns `composer_scroll`; a **docked** composer (incl. the
            // blank ⌘N notebook) has no internal scroll, so bringing its caret
            // onto the window is a `page_scroll` concern — `page_slot_doc_top` is
            // the slot's document top (independent of `page_scroll`, so following
            // it converges without oscillation).
            .child(caret_into_view(
                cx.entity().downgrade(),
                editor.downgrade(),
                editor_body_h,
                docked,
                page_slot_doc_top,
                win,
                compact_gutters,
                compact_inset,
            ));
        body.style().restrict_scroll_to_axis = Some(true);

        // The composer bar is the window's bottom-most opaque surface (the
        // frame cannot clip children — see chrome.rs): round its bottom
        // corners to match the window. Floating, its bottom sits exactly on
        // the window bottom; docked, it either ends at the content bottom
        // (short branches) or extends past the visible edge, where the
        // rounding is simply out of view.
        let mut composer = crate::chrome::round_bottom_client_corners(div(), window)
            .when(covers_top, |d| {
                crate::chrome::round_top_client_corners(d, window)
            })
            .id("space-composer")
            .probe_value(
                "space/composer",
                gpui::Role::TextInput,
                msg::chat_composer(cx),
                self.composer_aria_value(&draft_id, &editor, window, cx),
            )
            .absolute()
            .left_0()
            .right_0()
            .top(px(bar_top))
            .h(px(quad_h))
            .bg(theme.background)
            // **The composer contains the mouse** (see `crate::overlay`). It is
            // an opaque surface painted over the page — and the one you type
            // into — so a press inside it is its own. Without this the press
            // also landed in the post scrolled beneath, which both selected
            // that post's text and put it into drag-selection, driving the
            // page's selection-autoscroll: dragging over your own draft
            // scrolled the window. `Scrolling`, not `Popover`, because the
            // wheel must still reach the handler below, which decides between
            // the composer's own scroll and moving the page toward the dock.
            .contain_mouse(Overlay::Scrolling)
            .on_key_down(cx.listener(|this, ev: &KeyDownEvent, window, cx| {
                if ev.keystroke.key == "escape" {
                    // An open menu absorbs the first Escape; the next
                    // deactivates the draft (deleting it if an empty fork) and
                    // moves focus off the editor to the view root, so a kept
                    // draft reads as exited (no stray cursor) until it's
                    // clicked back into. The context menu is only *yielded* to
                    // here — the view root closes it (see
                    // `context_menu_absorbs_escape`).
                    if this.context_menu_absorbs_escape() {
                        // absorbed
                    } else if this.band_menu.is_some() {
                        this.band_menu = None;
                        cx.notify();
                    } else {
                        this.deactivate_active_draft(cx);
                        window.focus(&this.focus_handle, cx);
                    }
                }
            }))
            .child({
                let columns = match page_layout.gutters {
                    GutterPlacement::Sides => {
                        h_flex().justify_center().items_start().gap(GUTTER_GAP)
                    }
                    GutterPlacement::Stacked => v_flex().items_center(),
                }
                .w(page_width)
                .mt(px(content_shift))
                .h(px(bar_h))
                // Only the separator slice of the top chrome lives outside
                // the columns; the rest is the body's in-content spacer
                // (and, in the Sides scheme, the gutters' compensating top
                // margins), so the scroll fold sits a thin, pane-separator
                // band below the bar's edge while nothing else moves.
                .pt(px(COMPOSER_SEPARATOR_H));
                match page_layout.gutters {
                    GutterPlacement::Sides => columns.child(byline).child(body).child(
                        self.render_composer_actions(&editor, page_layout, overlayed, cx)
                            .mt(px(scroll_gap)),
                    ),
                    // Compact carries neither gutter as a column: the byline
                    // is the dock-reveal overlay below and the verbs live on
                    // the bottom action bar. The in-flow inset is the dead
                    // space the reveal opens between the separator and the
                    // scroll clip — what slides the editor down to its
                    // post-parity offset as the byline fades in over it.
                    GutterPlacement::Stacked => columns
                        .child(div().h(px(compact_inset)).w_full().flex_none())
                        .child(body),
                }
            });
        if page_layout.gutters == GutterPlacement::Stacked {
            // The docked byline: "You" at a post's metadata position —
            // `POST_PAD_Y` under the slot top, a metadata-gap above the first
            // text line — fading in over the dock-reveal ramp. Absolute and
            // composer-relative, so it is never part of the floating bar's
            // layout; it rides the same inset the editor slides down by, so
            // the pair stay locked a post's metadata gap apart throughout the
            // transition.
            if reveal > 0.01 {
                // The row rides at `chrome − occupancy + inset`, derived from
                // the editor's own offset — which holds the label exactly one
                // gutter occupancy above the first prose line at **every**
                // reveal fraction and type scale, and tops it out at exactly
                // `POST_PAD_Y` under the slot top at rest. At scales where the
                // row is taller than the chrome above it, that offset starts
                // above the separator — so the row slides in from *under* it,
                // inside an overflow-clipped strip spanning the separator's
                // lower edge to the settled bottom. (Clamping the anchor at
                // the separator instead pinned a large-scale byline in place
                // while the editor kept sliding, crowding the first prose line
                // for the first half of the reveal.)
                let byline_offset =
                    chrome - compact_gutters.top + compact_inset - COMPOSER_SEPARATOR_H;
                composer = composer.child(
                    div()
                        .absolute()
                        .top(px(content_shift + COMPOSER_SEPARATOR_H))
                        .left_0()
                        .right_0()
                        .h(px(chrome - COMPOSER_SEPARATOR_H + compact_gutters.top))
                        .overflow_hidden()
                        .child(
                            div()
                                .absolute()
                                .top(px(byline_offset))
                                .left_0()
                                .right_0()
                                .flex()
                                .justify_center()
                                .opacity(reveal)
                                .child(
                                    div()
                                        .id("space-composer-byline")
                                        .probe_bounds(
                                            "space/composer/byline",
                                            gpui::Role::Label,
                                            msg::chat_author_you(cx),
                                        )
                                        .child(super::post::byline_gutter(
                                            page_layout,
                                            msg::chat_author_you(cx),
                                            theme.info,
                                            Some(super::post::DRAFT_BYLINE_OPACITY),
                                        )),
                                ),
                        ),
                );
            }
            // The bottom action bar (its own surface, anchored to the
            // window's bottom edge — the composer's quad bottom is always the
            // window bottom, floating and docked alike). Present exactly when
            // the actions are revealed, which is also when `compact_bottom_h`
            // reserves its height out of the editor's viewport.
            if actions_revealed {
                // When the internally-scrolled composer has content clipped
                // *behind* the bar, an upward fold shadow above it says so —
                // without it the cut text read as a bug (the bar's ground is
                // the same paper as the body, so the fold was invisible).
                if more_below {
                    composer = composer.child(
                        div()
                            .absolute()
                            .bottom(px(compact_bottom_h))
                            .left_0()
                            .right_0()
                            .h(px(8.))
                            .bg(linear_gradient(
                                0.,
                                linear_color_stop(hsla(0., 0., 0., 0.08), 0.),
                                linear_color_stop(hsla(0., 0., 0., 0.), 1.),
                            )),
                    );
                }
                composer = composer.child(self.render_compact_action_bar(
                    bw,
                    compact_bottom_h,
                    overlayed,
                    None,
                    window,
                    cx,
                ));
            }
        }
        if scrolled_down {
            composer = composer.child(
                div()
                    .absolute()
                    .top(px(COMPOSER_SEPARATOR_H))
                    .left_0()
                    .right_0()
                    .h(px(8.))
                    .bg(linear_gradient(
                        180.,
                        linear_color_stop(hsla(0., 0., 0., 0.08), 0.),
                        linear_color_stop(hsla(0., 0., 0., 0.), 1.),
                    )),
            );
        }
        if overlayed {
            // The separator doubles as a **resize handle** while floating: a
            // centered dot marks it, the band carries the vertical-resize
            // cursor, and a drag writes the window's composer fraction
            // directly — switching the sizing to Exact on grab so the bar can
            // be sized in excess of its content (`start_composer_resize`).
            // Docked, the bar is page geometry and offers no handle.
            let handle_fg = theme.muted_foreground.opacity(0.5);
            let grab_bar_h = float_bar_h;
            composer = composer.child(
                div()
                    .id("space-composer-resize")
                    .probe(
                        "space/composer/resize",
                        gpui::Role::Slider,
                        msg::chat_composer_resize(cx),
                    )
                    // The slider's own values, so AT can read where the handle
                    // sits rather than only that it exists.
                    .aria_orientation(gpui::Orientation::Vertical)
                    // The reported range is the *effective* one — the minimum
                    // rises with the bar's fixed surfaces, so the value AT
                    // reads always names a height the handle can actually be
                    // at (see `composer_min_fraction`).
                    .aria_min_numeric_value(self.composer_min_fraction(win) as f64)
                    .aria_max_numeric_value(COMPOSER_FRACTION_MAX as f64)
                    .aria_numeric_value(
                        self.composer_fraction.max(self.composer_min_fraction(win)) as f64
                    )
                    .aria_numeric_value_step(COMPOSER_FRACTION_STEP as f64)
                    // ↑/↓ resize. The listener is inner to the view root's, so
                    // it takes the press before the conversation's tree
                    // navigation ever sees it, and consumes it either way.
                    .on_key_down(cx.listener(|this, ev: &gpui::KeyDownEvent, window, cx| {
                        if ev.keystroke.modifiers.modified() {
                            return;
                        }
                        let win = this.page_size(window).height.as_f32();
                        match ev.keystroke.key.as_str() {
                            "up" => this.nudge_composer_fraction(true, win, cx),
                            "down" => this.nudge_composer_fraction(false, win, cx),
                            _ => return,
                        }
                        cx.stop_propagation();
                    }))
                    .absolute()
                    .top_0()
                    .left_0()
                    .right_0()
                    .h(px(if self.mobile {
                        20.0
                    } else {
                        COMPOSER_RESIZE_HIT_H
                    }))
                    .when(self.mobile, |d| {
                        d.child(crate::touch::drag_start(cx, move |this, event, _, cx| {
                            this.start_composer_resize(
                                event.start_position.y.as_f32(),
                                grab_bar_h,
                                win,
                                cx,
                            );
                        }))
                    })
                    .cursor(gpui::CursorStyle::ResizeUpDown)
                    .on_mouse_down(
                        gpui::MouseButton::Left,
                        cx.listener(move |this, ev: &gpui::MouseDownEvent, _, cx| {
                            cx.stop_propagation();
                            this.start_composer_resize(ev.position.y.as_f32(), grab_bar_h, win, cx);
                        }),
                    )
                    .child(
                        h_flex()
                            .w_full()
                            .h(px(COMPOSER_SEPARATOR_H))
                            .justify_center()
                            .child(
                                div()
                                    .size(px(COMPOSER_RESIZE_DOT))
                                    .rounded_full()
                                    .bg(handle_fg),
                            ),
                    ),
            );
        }
        // Window-global tracking for an in-flight resize drag (the minimap
        // pattern): `on_mouse_event` listeners are cleared each frame, so they
        // are re-registered every frame; they no-op unless a drag is live, and
        // registering unconditionally avoids a first-move gap. This is what
        // keeps the drag following after the cursor leaves the thin strip —
        // and what keeps it live if the bar docks mid-drag (the handle
        // unmounts; the drag doesn't).
        {
            let weak = cx.entity().downgrade();
            composer = composer.child(
                gpui::canvas(
                    |_, _, _| {},
                    move |_, _, window, _cx| {
                        let touch_weak = weak.clone();
                        window.on_mouse_event(move |event: &gpui::TouchDragEvent, phase, _, cx| {
                            if phase != gpui::DispatchPhase::Bubble {
                                return;
                            }
                            touch_weak
                                .update(cx, |this, cx| {
                                    if this.composer_resize.is_none() {
                                        return;
                                    }
                                    match event.phase {
                                        gpui::TouchPhase::Moved => this.update_composer_resize(
                                            event.position.y.as_f32(),
                                            win,
                                            cx,
                                        ),
                                        gpui::TouchPhase::Ended | gpui::TouchPhase::Cancelled => {
                                            this.end_composer_resize(cx)
                                        }
                                        gpui::TouchPhase::Started => return,
                                    }
                                    cx.stop_propagation();
                                })
                                .ok();
                        });
                        let move_weak = weak.clone();
                        window.on_mouse_event(
                            move |ev: &gpui::MouseMoveEvent, _phase, _window, cx| {
                                let Some(this) = move_weak.upgrade() else {
                                    return;
                                };
                                this.update(cx, |this, cx| {
                                    if this.composer_resize.is_none() {
                                        return;
                                    }
                                    if !ev.dragging() {
                                        // Button released without a delivered up event.
                                        this.end_composer_resize(cx);
                                        return;
                                    }
                                    cx.stop_propagation();
                                    this.update_composer_resize(ev.position.y.as_f32(), win, cx);
                                });
                            },
                        );
                        let up_weak = weak.clone();
                        window.on_mouse_event(
                            move |_: &gpui::MouseUpEvent, _phase, _window, cx| {
                                let Some(this) = up_weak.upgrade() else {
                                    return;
                                };
                                this.update(cx, |this, cx| this.end_composer_resize(cx));
                            },
                        );
                    },
                )
                .absolute()
                .top_0()
                .left_0()
                .size_full(),
            );
        }
        if overlayed {
            composer = composer.shadow(vec![
                BoxShadow::new(px(0.), SHADOW_OFFSET_Y, theme.foreground.opacity(0.18))
                    .blur_radius(SHADOW_BLUR),
            ]);
        }
        // Keep the composer and its shadow in one layer above the earlier page
        // content. GPUI derives layer bounds from the painted primitives. Staying
        // in the normal paint pass keeps the later minimap and overlays above it.
        layered(composer).into_any_element()
    }

    // -- The action gutter ---------------------------------------------------

    /// The active composer's action gutter: **Post** (⌘↩ — save the thought;
    /// the space's participants decide who responds) and, while ⌥ is held,
    /// **Post quietly** (⌘⇧↩ — save without notifying anyone) plus the
    /// keyboard hints. Renders as an empty (reserved) gutter until the draft
    /// has content or ⌥ is held — the affordance appears the moment it's
    /// actionable, and the blank page stays sacred. The composer carries no
    /// model chrome: who answers (and with what model) is Participants
    /// configuration, and explicit asks live on the separators.
    pub(crate) fn render_composer_actions(
        &self,
        editor: &gpui::Entity<MarkdownEditorState>,
        page_layout: super::layout::PageLayout,
        overlayed: bool,
        cx: &Context<Self>,
    ) -> gpui::Div {
        let alt = self.window_input.read(cx).alt_held();
        let revealed = !editor.read(cx).is_empty() || alt;

        let mut col = super::post::action_gutter(page_layout, revealed).gap_0p5();
        if !revealed {
            return col;
        }

        col = col.child(self.post_verb(alt, None, false, cx));
        if alt {
            col = col.child(self.post_quiet_verb(true, None, false, cx));
        }
        // "See in context" — the floating composer's way home — belongs with
        // the other verbs, not beside the byline (attribution says who wrote
        // this; the action gutter is where you act on it).
        if overlayed {
            col = col.child(self.home_verb(false, cx));
        }
        col
    }

    /// Post — save the thought; notify policies drive who responds. An
    /// `activate` id posts an *inactive* draft: the click adopts it as the
    /// active draft first, then submits through the same accept-before-consume
    /// door. `on_muted` flips the hover ground for a verb sitting on the
    /// separator-muted action bar (the band's own idiom: a paper chip on
    /// muted, a muted chip on paper).
    fn post_verb(
        &self,
        hint: bool,
        activate: Option<SharedString>,
        on_muted: bool,
        cx: &Context<Self>,
    ) -> gpui::Stateful<gpui::Div> {
        let theme = cx.theme();
        let fg = theme.muted_foreground;
        let fg_hover = theme.foreground;
        let bg_hover = if on_muted {
            theme.background
        } else {
            theme.muted
        };
        let hint_fg = theme.muted_foreground.opacity(0.7);
        h_flex()
            .id("space-post")
            .probe(
                "space/composer/post",
                gpui::Role::Button,
                msg::chat_composer_post(cx),
            )
            .when(self.mobile, |d| {
                d.min_w(px(44.)).min_h(px(40.)).justify_center()
            })
            .px_1()
            .ml_neg_1()
            .rounded_md()
            .cursor_pointer()
            .items_baseline()
            .gap_1p5()
            .text_sm()
            .font_weight(gpui::FontWeight::SEMIBOLD)
            .text_color(fg)
            .hover(move |s| s.text_color(fg_hover).bg(bg_hover))
            .child(msg::chat_composer_post(cx))
            // not localized: key symbols
            .when(hint && !self.mobile, |d| d.child(kbd_hint("⌘↩", hint_fg)))
            .on_click(cx.listener(move |this, _, window, cx| {
                if let Some(id) = activate.clone() {
                    this.activate_draft(id, cx);
                }
                this.submit(&Send, window, cx)
            }))
    }

    /// Post quietly — save without notifying anyone. ⌥-revealed: present when
    /// reached for, invisible in the common case. `activate`/`on_muted` as on
    /// [`Self::post_verb`].
    fn post_quiet_verb(
        &self,
        hint: bool,
        activate: Option<SharedString>,
        on_muted: bool,
        cx: &Context<Self>,
    ) -> gpui::Stateful<gpui::Div> {
        let theme = cx.theme();
        let fg = theme.muted_foreground;
        let fg_hover = theme.foreground;
        let bg_hover = if on_muted {
            theme.background
        } else {
            theme.muted
        };
        let hint_fg = theme.muted_foreground.opacity(0.7);
        h_flex()
            .id("space-post-quiet")
            .probe(
                "space/composer/post-quiet",
                gpui::Role::Button,
                msg::chat_composer_post_quiet_label(cx),
            )
            .px_1()
            .ml_neg_1()
            .rounded_md()
            .cursor_pointer()
            .items_baseline()
            .gap_1p5()
            .text_sm()
            .text_color(fg)
            .hover(move |s| s.text_color(fg_hover).bg(bg_hover))
            .child(msg::chat_composer_post_quiet(cx))
            // not localized: key symbols
            .when(hint && !self.mobile, |d| d.child(kbd_hint("⇧⌘↩", hint_fg)))
            .on_click(cx.listener(move |this, _, window, cx| {
                if let Some(id) = activate.clone() {
                    this.activate_draft(id, cx);
                }
                this.post_only(&PostOnly, window, cx)
            }))
    }

    /// "See in context" — dock the floating composer at its own slot.
    fn home_verb(&self, on_muted: bool, cx: &Context<Self>) -> gpui::Stateful<gpui::Div> {
        let theme = cx.theme();
        let home_fg = theme.muted_foreground;
        let home_fg_hover = theme.foreground;
        let home_bg_hover = if on_muted {
            theme.background
        } else {
            theme.muted
        };
        div()
            .id("space-draft-home")
            .probe(
                "space/composer/home",
                gpui::Role::Button,
                msg::chat_composer_home(cx),
            )
            .px_1()
            .ml_neg_1()
            .rounded_md()
            .text_sm()
            .text_color(home_fg)
            .cursor_pointer()
            .hover(move |s| s.text_color(home_fg_hover).bg(home_bg_hover))
            .overflow_hidden()
            .text_ellipsis()
            .child(msg::chat_composer_home(cx))
            .on_click(cx.listener(|this, _, window, cx| this.go_home(window, cx)))
    }

    /// The compact scheme's bottom action bar: the composer's verbs on their
    /// own surface, anchored to the window's bottom edge (the composer quad's
    /// bottom — always the window bottom, floating and docked alike). Post
    /// keeps the right edge, its ⌥ siblings beside it; "See in context" takes
    /// the left while floating. The bar's ground is the same paper as the
    /// body — it reads as in-flow until content scrolls behind it, where the
    /// fold shadow (drawn by the caller) marks the cut.
    fn render_compact_action_bar(
        &self,
        body_width: gpui::Pixels,
        bar_h: f32,
        overlayed: bool,
        activate: Option<SharedString>,
        window: &Window,
        cx: &Context<Self>,
    ) -> gpui::Div {
        let theme = cx.theme();
        let alt = self.window_input.read(cx).alt_held();
        // No keyboard hints on the bar: at the supported extremes (2.0 type
        // scale in a 480px window) the reading column is ~400px, and the
        // intrinsic-width verb groups must still fit — the hints stay in the
        // Sides gutter. The Post group keeps its width; "See in context"
        // yields, shrinking and truncating first.
        let mut right = h_flex().items_baseline().gap_3().flex_none();
        if alt {
            right = right.child(self.post_quiet_verb(false, activate.clone(), true, cx));
        }
        right = right.child(self.post_verb(false, activate, true, cx));
        // The bar is the window's bottom-most opaque surface, so the Linux
        // CSD corner notches are its duty (`chrome.rs` — a parent's rounded
        // quad does not mask its children); no-op on macOS/SSD/tiled.
        crate::chrome::round_bottom_client_corners(div(), window)
            .absolute()
            .bottom_0()
            .left_0()
            .right_0()
            .h(px(bar_h))
            // The separators' own ground, so the bar reads as the same family
            // of chrome as the band above every post.
            .bg(theme.muted)
            .flex()
            .justify_center()
            .child(
                h_flex()
                    .w(body_width)
                    .h_full()
                    .items_center()
                    .justify_between()
                    .gap_2()
                    .child(if overlayed {
                        div()
                            .flex_shrink_1()
                            .min_w_0()
                            .overflow_hidden()
                            .child(self.home_verb(true, cx))
                            .into_any_element()
                    } else {
                        div().into_any_element()
                    })
                    .child(right),
            )
    }

    /// The compact bottom action bar for a **docked, inactive** tail draft —
    /// the same bar the active composer anchors to the window bottom, fading
    /// in over [`super::layout::DOCK_REVEAL_SPAN`] as the draft's slot scrolls
    /// into view (the same span the docked byline reveals over when active),
    /// so the Post affordance meets the reader at the end of the branch
    /// without requiring a click into the editor first. Its verbs adopt the
    /// draft as the active one before acting. Renders nothing wherever the
    /// active composer already owns the bar, in the Sides scheme (whose verbs
    /// live in the action gutter), or while the draft has nothing to reveal.
    pub(crate) fn render_inactive_tail_action_bar(
        &self,
        roots: &[TreeNode],
        page_width: gpui::Pixels,
        window_h: gpui::Pixels,
        rem_size: Pixels,
        window: &Window,
        cx: &Context<Self>,
    ) -> AnyElement {
        let page_layout = page_layout(page_width);
        if page_layout.gutters != GutterPlacement::Stacked || self.active_draft.is_some() {
            return div().into_any_element();
        }
        let Some(leaf_id) = self.selected_leaf_id(roots, page_width) else {
            return div().into_any_element();
        };
        let Some(draft) = self.drafts.iter().find(|d| d.id == leaf_id) else {
            return div().into_any_element();
        };
        let revealed = !draft.editor.read(cx).is_empty() || self.window_input.read(cx).alt_held();
        if !revealed {
            return div().into_any_element();
        }
        // The reveal is keyed on the slot's top crossing the window's bottom
        // edge — the inactive analog of the active bar's dock threshold.
        let slot_top =
            self.placeholder_doc_top(roots, page_width, window_h) + self.clamped_scroll_y();
        let reveal = super::layout::dock_reveal_progress(window_h.as_f32(), slot_top);
        let bar_h = super::layout::compact_action_bar_h(rem_size);
        // Mount only once the bar covers no more than its own slot — until the
        // slot's top has cleared the bar's allocation, the strip would sit
        // over the post above it as a nearly-invisible surface that eats
        // clicks and contributes a phantom tab stop. The gate also floors the
        // mount opacity (`bar_h / DOCK_REVEAL_SPAN` of the reveal), so the bar
        // is plainly visible from its first interactive frame.
        if reveal <= 0.01 || slot_top > window_h.as_f32() - bar_h {
            return div().into_any_element();
        }
        // `Fade` containment: the bar owns clicks over the strip it covers
        // (the draft row's click-to-focus tail sits beneath it), while the
        // wheel keeps scrolling the page.
        self.render_compact_action_bar(
            px(page_layout.body_width),
            bar_h,
            false,
            Some(leaf_id),
            window,
            cx,
        )
        .opacity(reveal)
        .contain_mouse(Overlay::Fade)
        .into_any_element()
    }

    /// The active composer's measured geometry: `(reserved, rail, text)` — the
    /// natural content height the bar sizes itself to
    /// ([`composer_content_h`](SpaceView::composer_content_h)), the footnote
    /// rail's measured occupancy (the flow-mark span, `0.0` with no rail), and
    /// the editor's own laid-out text height. `None` with no active draft.
    ///
    /// The invariant tests read off these three: `reserved == text + rail` with
    /// a rail (which carries the bottom breath as its own padding) and
    /// `reserved == text + bottom_breath()` without one — reserved is what the
    /// body draws, and the breath is counted exactly once either way.
    #[doc(hidden)]
    pub fn composer_geometry_for_test(&self, cx: &gpui::App) -> Option<(f32, f32, f32)> {
        let active = self.active_draft.as_ref()?;
        let draft = self.drafts.iter().find(|d| &d.id == active)?;
        let reserved = self.composer_content_h.borrow().as_f32();
        let rail = (self.composer_rail_bottom.get() - self.composer_rail_top.get()).max(0.0);
        let text = draft.editor.read(cx).content_height().as_f32();
        Some((reserved, rail, text))
    }

    /// Dock the active draft at its "home" (the composer's own "See in
    /// context" verb): normally slot top around 40% of the window, which
    /// lands the bar in the *middle* of the dock ramp; tall mobile bars dock
    /// just past their floating threshold.
    #[doc(hidden)]
    pub fn dock_active_draft_for_test(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        self.go_home(window, cx);
    }

    /// Whether the composer floated (vs docked into its slot) on the last
    /// rendered frame — the precondition tests state before asserting anything
    /// about docked geometry.
    #[doc(hidden)]
    pub fn composer_overlayed_for_test(&self) -> bool {
        self.composer_overlayed.get()
    }

    /// The footnote rail's painted bottom edge in **window** coordinates (the
    /// lower flow mark's own position, so it includes the rail's bottom
    /// breath). Tests assert it stays inside the window in every composer
    /// configuration — the rail is the bar's footer, not something that hangs
    /// off the end of the virtual dock runway.
    #[doc(hidden)]
    pub fn composer_rail_bottom_for_test(&self) -> f32 {
        self.composer_rail_bottom.get()
    }
}

/// A small muted keyboard hint beside a verb (shown while ⌥ is held).
fn kbd_hint(text: &'static str, color: gpui::Hsla) -> gpui::Div {
    div().text_xs().text_color(color).child(text)
}

/// The composer bar's **bottom breath** — the mirror of the editor's top
/// spacer ([`composer_scroll_gap`]), so the last typed line keeps the same
/// distance from the bar's bottom edge that the first keeps from its top.
/// Derived, not chosen, so the symmetry holds by construction.
///
/// It is a **real in-flow spacer at the end of the scroll content** (after
/// the rail's flow marks), so a scrolled composer's content stops a breath
/// above the fold instead of pinning its last line against it, and
/// `record_height`'s sum — text + rail + breath — is exactly what the body
/// lays out. Under a footnote rail, [`rail_pad`] tops it up to a post's full
/// bottom pad.
pub fn bottom_breath() -> f32 {
    composer_scroll_gap()
}

/// The footnote rail's **own** bottom padding: what tops the shared
/// [`bottom_breath`] spacer below it up to [`rail_breath`] — a post's full
/// bottom pad. Split this way so the breath is drawn exactly once (the
/// trailing spacer exists in both rail states) while a ruled, text-bearing
/// footer still gets the page's own vertical rhythm beneath it, which the
/// bare breath alone reads as crowding.
pub(crate) fn rail_pad() -> f32 {
    (rail_breath() - bottom_breath()).max(0.0)
}

/// The total room kept below the footnote rail's rows — a post's full bottom
/// pad (`POST_PAD_Y`): the rail's own [`rail_pad`] plus the shared
/// [`bottom_breath`] spacer that follows it.
pub fn rail_breath() -> f32 {
    POST_PAD_Y.as_f32()
}

/// The slice of the composer bar's top chrome that stays **outside** the
/// scroll clip — the thin band between the bar's top edge (where the external
/// drop shadow is cast) and the scroll fold (where scrolled content clips and
/// the internal shadow paints). Deliberately thinner than the full top chrome
/// ([`SpaceView::composer_chrome`], the whole inter-post pad): on a scrolled
/// floating composer this band is dead space, and at the full chrome height it
/// read as a blank strip where a familiar pane separator was expected.
pub(crate) const COMPOSER_SEPARATOR_H: f32 = 12.0;

/// The remainder of the bar's top chrome, folded **inside** the scroll content
/// as an in-flow spacer above the editor: `composer_chrome() −`
/// [`COMPOSER_SEPARATOR_H`]. Unscrolled it sits right under the separator, so
/// the text starts exactly `composer_chrome()` below the bar top — the same
/// place as before the split (and the docked editor keeps its post-matching
/// `POST_PAD_Y` slot offset, see `caret_into_view`'s docked arm) — and it
/// scrolls away with the content, so a scrolled composer's dead band is only
/// the separator. The split is a **render concern only**: every height / dock
/// / runway computation keeps using the `composer_chrome()` total, so nothing
/// there can drift. It is a spacer child rather than container padding because
/// gpui adds padding to the scrollable extent (`scroll_max = content + padding
/// − bounds`, `div.rs`), which would mint a `scroll_gap` phantom scroll on a
/// fit-height composer; an in-flow child is covered by the origin-pinned
/// measuring canvas and leaves `scroll_max` exactly as it was.
pub(crate) fn composer_scroll_gap() -> f32 {
    (SpaceView::composer_chrome() - COMPOSER_SEPARATOR_H).max(0.0)
}

/// How the window's floating-composer fraction
/// ([`SpaceView::composer_fraction`], a ratio of the window height) applies to
/// the floating bar.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub(crate) enum ComposerSizing {
    /// The fraction is a **cap**: the bar floats at its natural content height
    /// up to `fraction · window`, then scrolls internally — the resting
    /// behavior every activation starts from (and, at the default fraction,
    /// exactly the pre-configurability behavior).
    #[default]
    Max,
    /// The fraction **is** the bar: while floating, the composer is exactly
    /// `fraction · window` tall regardless of its content — short content gets
    /// blank runway below, like the docked notebook — and it enters/leaves the
    /// floating state on that height rather than on what it happens to
    /// contain. Entered by grabbing the separator's resize handle (the whole
    /// point of the drag is sizing the bar in excess of its content); reverted
    /// to [`Self::Max`] whenever the composer deactivates or a different draft
    /// is selected ([`SpaceView::reset_composer_sizing`]).
    Exact,
}

/// An in-flight separator-handle resize drag: the pointer's window-space `y`
/// and the floating bar's height at the moment of grab. Motion applies as a
/// **delta** from these (`bar = start_bar_h + (start_y − pointer_y)`) rather
/// than as absolute window coordinates, so the math is immune to the Linux CSD
/// content insets and can never jump under the grab.
#[derive(Clone, Copy, Debug)]
pub(crate) struct ComposerResizeDrag {
    pub(crate) start_y: f32,
    pub(crate) start_bar_h: f32,
}

/// Bounds for the resize drag's fraction: enough bar left at the bottom for a
/// few lines, enough conversation left visible above it. The *stored* fraction
/// may rest below the minimum (grabbing a short Max bar snapshots its honest
/// current ratio so nothing jumps); the bounds clamp only where the user
/// drags to.
pub(crate) const COMPOSER_FRACTION_MIN: f32 = 0.1;
/// One keyboard step of the composer resize handle — 5% of the window, about a
/// line and a half of prose, so a few presses cover the useful range without
/// making the arrows feel inert.
pub(crate) const COMPOSER_FRACTION_STEP: f32 = 0.05;
pub(crate) const COMPOSER_FRACTION_MAX: f32 = 0.85;

/// The resize handle's hit band: the separator plus a few px into the body's
/// blank in-content spacer below it (the chrome.rs resize-band precedent — a
/// thin strip needs a forgiving target, and the overlap covers nothing
/// clickable), and the little dot that marks the separator as a handle.
const COMPOSER_RESIZE_HIT_H: f32 = COMPOSER_SEPARATOR_H + 4.0;
const COMPOSER_RESIZE_DOT: f32 = 4.0;

/// The pure sizing core behind [`SpaceView::composer_float_bar_h`]: the
/// floating bar's height given the natural content height (`chrome +
/// content`), the window fraction, and the sizing mode. Pure and unit-tested.
pub(crate) fn float_bar_height(
    natural: f32,
    fraction: f32,
    win: f32,
    sizing: ComposerSizing,
) -> f32 {
    let cap = fraction * win;
    match sizing {
        ComposerSizing::Max => natural.min(cap),
        ComposerSizing::Exact => cap,
    }
}

use crate::probe::Probe as _;
use std::cell::RefCell;
use std::rc::Rc;

/// Record the composer body's natural content height into `cell`, scheduling a
/// catch-up frame when it changes so the bar resizes as the content settles.
///
/// The height is the sum of what the body actually draws, term for term: the
/// editor's own laid-out text (`content_height`, read in the **paint** phase —
/// a later sibling, so the editor's blocks have painted and updated their
/// bounds this frame — and decoupled from the editor's `min_height`, so
/// growing the editor to fill the runway doesn't feed back into the height
/// that sizes the runway), plus the footnote rail's measured height (`rail`,
/// the distance between the two flow marks bracketing it — see
/// [`references::flow_mark`](super::references::flow_mark); zero with no
/// rail, since the marks then coincide), plus the trailing [`bottom_breath`]
/// spacer the body always ends with. Every term is a rendered element, so the
/// reservation equals the layout with no cases to reason through — and
/// nothing here is derived from a row count or a styling constant, so it
/// cannot drift from the rendering. (The rail's own bottom padding is
/// [`rail_pad`], deliberately *inside* the bracketed span; the shared breath
/// after it tops the pair up to a post's full bottom pad.)
///
/// **Pinned to the origin** (`top_0().left_0()`): it's a zero-visual measuring
/// probe, but as an `absolute` child with no inset taffy places it at its
/// *static* position — after the editor in flow — which folds its own height
/// into the scroll container's `content_size` (`div.rs` unions **all** child
/// bounds, absolute included). That inflated the composer body's scroll range by
/// a full `body_h`, letting a scrolled composer push its editor entirely out of
/// view. Pinning it at `(0,0)` keeps it inside the editor's extent so it adds
/// nothing to the scrollable content.
fn record_height(
    cell: Rc<RefCell<gpui::Pixels>>,
    rail_top: Rc<std::cell::Cell<f32>>,
    rail_bottom: Rc<std::cell::Cell<f32>>,
    editor: gpui::WeakEntity<MarkdownEditorState>,
    view: gpui::WeakEntity<SpaceView>,
    breath: f32,
) -> impl IntoElement {
    gpui::canvas(
        |_, _, _| {},
        move |_, _, window, cx| {
            let Some(editor) = editor.upgrade() else {
                return;
            };
            let rail = (rail_bottom.get() - rail_top.get()).max(0.0);
            let h = editor.read(cx).content_height().as_f32() + rail + breath;
            if (cell.borrow().as_f32() - h).abs() > 0.5 {
                *cell.borrow_mut() = gpui::px(h);
                let view = view.clone();
                window.on_next_frame(move |_, cx| {
                    view.update(cx, |_, cx| cx.notify()).ok();
                });
            }
        },
    )
    .absolute()
    .top_0()
    .left_0()
    .size_full()
}

/// The composer bar's **virtual** height: `float_bar_h` while floating, and,
/// once docked, a ramp from there up to `full_h` (the whole content, at least a
/// window) as the bar's top rises from the float line toward `dock_floor` —
/// the ramp's **completion anchor**: the *shallowest* resting bar top any
/// configuration comes to (a blank notebook's standalone slot puts it at the
/// document's top reserve plus the slot's own half-pad; see
/// [`SpaceView::standalone_slot_h`]). A deeper floor — a populated branch's
/// full-window slot ([`SpaceView::runway_floor`]), or a content-tall draft —
/// passes the anchor mid-descent, where `progress` clamps at 1: the bar is at
/// full height *before* the page can reach its floor, which errs exactly the
/// safe way (the internal scroll is clamped out early, never left resident).
///
/// This is the *dock ramp*. It gives the docked composer its real geometry —
/// `body_h = bar_h − chrome` is the scroll viewport, so as the bar grows
/// `scroll_max = content − body_h` shrinks to zero and the whole content is
/// laid out in flow — and it is the **backstop** for the internal scroll: a
/// scrolled floating composer's offset is normally walked to its top *before*
/// docking (the pre-dock glide, [`SpaceView::glide_composer_toward_dock`]),
/// but any residual the glide couldn't see (a mid-zone resize, a document
/// reflow) is clamped out here as the viewport grows. Reaching `full_h`
/// is what makes `scroll_max` actually reach **zero**; anything that clamps
/// this to the *visible* height (the window bottom, say) leaves a permanent
/// residual offset and the composer docks scrolled off its own top and cut off
/// at the bottom. Window clipping belongs to the painted quad, not here.
///
/// Pure so the ramp is testable without a render.
fn composer_bar_h(
    float_bar_h: f32,
    full_h: f32,
    float_top: f32,
    top_y: f32,
    dock_floor: f32,
    docked: bool,
) -> f32 {
    if !docked {
        return float_bar_h;
    }
    let denom = (float_top - dock_floor).max(1.0);
    let progress = ((float_top - top_y) / denom).clamp(0.0, 1.0);
    float_bar_h + progress * (full_h - float_bar_h)
}

/// The dock-approach runway: how much page travel remains before the floating
/// composer docks, saturated at the **approach zone**. `dock_top` is where the
/// bar's top would sit if it docked to its slot this frame (the slot top, in
/// window coordinates), `float_top` the float line (the floating bar's top),
/// `win` the window bottom. The zone is `[float_top, win]` — the
/// dock threshold sitting under the floating bar — so the runway saturates at
/// the bar's height (`win − float_top`): any page position at or below the
/// zone reads as a full runway, which is what gates the glide to the zone
/// (equal saturated runways step nothing in [`approach_glide_offset`]).
/// Pure so the zone gating is unit-testable without a render.
fn dock_runway(dock_top: f32, float_top: f32, win: f32) -> f32 {
    (dock_top - float_top).clamp(0.0, (win - float_top).max(0.0))
}

/// One step of the pre-dock glide: scale the composer's internal scroll `off`
/// (`<= 0`) by the fraction of dock runway remaining — `r_prev` last frame's
/// runway, `r_now` this frame's (both from [`dock_runway`]). Steps only on a
/// *descent* (`r_now < r_prev`); stasis and retreat return `off` unchanged
/// (the glide never reverses — scrolling away from the dock leaves the
/// composer's content where the reader put it). Consecutive descents
/// telescope (`off·(r₁/r₀)·(r₂/r₁) = off·(r₂/r₀)`), so the glide is
/// path-independent over any monotone descent — stop, restart, or jump
/// anywhere in the zone and the offset at a given runway is the same — and a
/// step landing on (or past) the threshold multiplies by zero: exactly zero
/// at dock, by construction rather than by accumulation. Pure and
/// unit-tested.
fn approach_glide_offset(off: f32, r_prev: f32, r_now: f32) -> f32 {
    if off >= 0.0 || r_prev <= 0.0 || r_now >= r_prev {
        return off;
    }
    off * (r_now / r_prev)
}

/// Breathing room kept between the caret and the composer viewport edge when
/// scrolling it into view, so the caret never lands flush against the fold.
const CARET_SCROLL_MARGIN: f32 = 8.0;

/// Given the caret's content-local vertical span (`caret_top`/`caret_bot`,
/// relative to the scroll content's top), the scroll `viewport_h`, the current
/// scroll offset `cur_off` (`<= 0`, more-negative = scrolled down), and the
/// valid scroll depth `scroll_max` (`>= 0`, `content − viewport`), return the
/// new scroll offset that brings the caret inside the viewport with
/// [`CARET_SCROLL_MARGIN`] of breath. A no-op (returns `cur_off`) when the
/// caret is already comfortably visible or when `scroll_max == 0` (a fit-height
/// composer can't scroll — the phantom-scroll invariant). Pure so the geometry
/// is unit-testable without a real render.
///
/// Shared with the find bar's composer reveal ([`SpaceView::scroll_composer_to`]):
/// bringing a *match* into the floating bar's viewport is the same geometry with
/// a different span and a different margin, and one rule is what keeps the two
/// motions from disagreeing about where the fold is.
pub(crate) fn caret_scroll_offset(
    caret_top: f32,
    caret_bot: f32,
    viewport_h: f32,
    cur_off: f32,
    scroll_max: f32,
    margin: f32,
) -> f32 {
    // Scroll-space top currently shown at the viewport's top edge.
    let view_top = -cur_off;
    let mut new_top = view_top;
    if caret_top - margin < view_top {
        // Caret is above the fold — reveal it near the top.
        new_top = caret_top - margin;
    } else if caret_bot + margin > view_top + viewport_h {
        // Caret is below the fold — reveal it near the bottom.
        new_top = caret_bot + margin - viewport_h;
    }
    new_top = new_top.clamp(0.0, scroll_max.max(0.0));
    -new_top
}

/// A zero-visual paint probe that, when [`SpaceView::composer_caret_scroll_pending`]
/// is armed (an edit just landed), scrolls the caret into view. Reads the
/// editor's caret span + natural height in the **paint** phase — as a later
/// sibling of the editor it sees this frame's post-edit layout — computes the
/// target offset with [`caret_scroll_offset`], and writes it to the scroll
/// handle that actually governs the caret's visibility, chosen by the composer's
/// configuration this frame:
///
/// - **Floating with overflow** (`composer_scrollable`): the composer owns
///   `composer_scroll`, so the caret is scrolled within the composer's own
///   viewport (`body_h`). A fit-height composer has `scroll_max == 0`, so it's
///   inherently a no-op there. `body_h` is the **editor's share** of the
///   viewport — the body's real frame is `body_h + composer_scroll_gap()`,
///   with the gap's spacer above the editor — and the caret span is
///   editor-local, so for the (common) below-the-fold reveal the gap shifts
///   the caret's content position and the viewport bottom by the same amount
///   and cancels exactly; the above-the-fold reveal just gains the gap on top
///   of [`CARET_SCROLL_MARGIN`] (over-reveals, never under).
/// - **Docked** (`!composer_overlayed` — incl. the blank ⌘N notebook, which
///   expands and grows below the window): the composer has no internal scroll
///   and sits at its slot, so bringing the caret onto the *window* is a
///   `page_scroll` concern. The caret's document position is
///   `page_slot_doc_top + caret_content_y` — both terms independent of
///   `page_scroll` — so following it with `page_scroll` (viewport = `window_h`,
///   `scroll_max = -scroll_min_y`) converges immediately (no oscillation as the
///   dock ramp smooths `bar_h`).
/// - **Floating at natural height** (overlayed but fits): the caret is already
///   within the visible bar, which floats at the window bottom rather than at
///   its slot, so neither scroll applies — just consume the flag.
///
/// One-shot per edit: it clears the flag, so a subsequent manual scroll isn't
/// yanked back.
#[allow(clippy::too_many_arguments)]
fn caret_into_view(
    view: gpui::WeakEntity<SpaceView>,
    editor: gpui::WeakEntity<MarkdownEditorState>,
    body_h: f32,
    docked: bool,
    page_slot_doc_top: f32,
    window_h: f32,
    composer_gutters: ComposerGutterHeights,
    compact_inset: f32,
) -> impl IntoElement {
    gpui::canvas(
        |_, _, _| {},
        move |_, _, window, cx| {
            let (Some(view), Some(editor)) = (view.upgrade(), editor.upgrade()) else {
                return;
            };
            if !view.read(cx).composer_caret_scroll_pending.get() {
                return;
            }
            let ed = editor.read(cx);
            let Some((top, bot)) = ed.caret_content_y() else {
                // No layout yet (or caret off any line) — leave the flag armed
                // so the next paint with a fresh layout can act.
                return;
            };
            let natural = ed.content_height().as_f32();
            let caret_top = top.as_f32();
            let caret_bot = bot.as_f32();
            // Docked vs floating is the **render's own decision this frame**,
            // passed in alongside `body_h` (frame-consistent by construction) —
            // not the `composer_overlayed`/`composer_scrollable` cells, which
            // derive from the frame-behind `composer_content_h` and read
            // inconsistently under a repaint. An earlier version re-derived it
            // here as `body_h > COMPOSER_MAX_FRACTION · window` — a proxy that
            // (a) only held while the float cap was a fixed constant, which the
            // window-local fraction retired, and (b) silently classified the
            // whole lower dock ramp as "floating", scrolling a docked bar's
            // internal offset instead of the page. When docked, the page owns
            // the caret's window visibility; when floating, `natural - body_h`
            // (fresh measures) separates a real overflow (scroll the composer's
            // own bar) from a fit-height bar (caret already visible — no-op;
            // under Exact sizing that includes content shorter than the pinned
            // bar, whose runway shows the caret by construction).
            let composer_scroll_max = (natural - body_h).max(0.0);
            let changed = if !docked && composer_scroll_max > 0.5 {
                // Floating-with-overflow: scroll the composer's own viewport.
                let scroll_max = composer_scroll_max;
                view.update(cx, |this, _cx| {
                    this.composer_caret_scroll_pending.set(false);
                    let cur = this.composer_scroll.offset().y.as_f32();
                    let next = caret_scroll_offset(
                        caret_top,
                        caret_bot,
                        body_h,
                        cur,
                        scroll_max,
                        CARET_SCROLL_MARGIN,
                    );
                    if (next - cur).abs() > 0.5 {
                        let off = this.composer_scroll.offset();
                        this.composer_scroll.set_offset(point(off.x, px(next)));
                        // Keep the wheel handler's frozen-offset bookkeeping in
                        // sync so a following `ScrollOwner::Body` wheel doesn't
                        // snap the composer back to its pre-edit offset.
                        this.composer_prev_off_y = next;
                        true
                    } else {
                        false
                    }
                })
            } else if docked {
                // Docked (incl. blank ⌘N): follow the caret with the page. The
                // caret's document position is the slot's document top, PLUS the
                // editor content's offset within the slot, plus its content-local
                // span; all `page_scroll`-independent, so this converges.
                // `scroll_max = -scroll_min_y` (the page's valid depth,
                // set each frame in `render`). The page wheel handler
                // (`ScrollOwner::Body`) restores no frozen offset, so a following
                // wheel won't fight this programmatic scroll — no bookkeeping.
                //
                // **The editor-top offset (`POST_PAD_Y`).** The composer's editor
                // body does not begin at `page_slot_doc_top` (the slot block top):
                // the docked composer's `top_y` *is* the slot top, and the bar's
                // top chrome — the separator on the inner columns plus the body's
                // in-content spacer, together `composer_chrome() = POST_PAD_Y`
                // (see `composer_scroll_gap`; docked, the internal scroll is zero
                // so the spacer is fully in place) — precedes the editor, so the
                // editor content (where `caret_content_y` measures from y=0)
                // starts `POST_PAD_Y` below the slot top (exactly aligning with
                // where a post's body sits under its `POST_PAD_Y` top pad).
                // Omitting this term put every docked caret target one pad-height
                // too high — scrolling down never fully revealed the line,
                // scrolling up over-revealed it. Compact adds the frame's
                // dock-reveal inset — the dead space the docked byline occupies
                // ahead of the editor, at its full `gutters.top` on any settled
                // docked frame.
                let editor_top_offset = POST_PAD_Y.as_f32() + compact_inset;
                let caret_doc_top = page_slot_doc_top + editor_top_offset + caret_top;
                let caret_doc_bot = page_slot_doc_top + editor_top_offset + caret_bot;
                // The page's scroll depth, computed from the editor's **fresh**
                // content height rather than `scroll_min_y`. `scroll_min_y` is
                // derived (in `render`) from `composer_content_h`, which
                // `record_height` records a frame *behind* — so on the edit frame
                // it can still reflect the pre-edit height and clamp the caret
                // target back to the current offset. This rebuilds the runway by
                // the same contract `runway_height` computes it — the shared
                // `runway_floor` under `chrome + content + rail + breath +
                // gutters` (`record_height`'s formula, over the fresh content) —
                // and the doc ends at `page_slot_doc_top + runway` (the slot is
                // the on-path leaf, no trailing band / floating pad), so this
                // reproduces exactly the `scroll_min_y` the *next* frame will
                // settle to — letting the scroll land in one frame, the way the
                // floating branch uses the fresh `natural` height. Reading the
                // shared floor (never restating it) is load-bearing: a restated
                // floor leaves the reveal short by the floors' difference
                // wherever they diverge — a populated branch's floor is a full
                // window where a standalone slot is a titlebar short of one.
                let (floor, rail) = {
                    let v = view.read(cx);
                    let rail = (v.composer_rail_bottom.get() - v.composer_rail_top.get()).max(0.0);
                    (v.runway_floor(px(window_h)), rail)
                };
                let runway = floor.max(
                    SpaceView::composer_chrome()
                        + natural
                        + rail
                        + bottom_breath()
                        + composer_gutters.total(),
                );
                let scroll_max = (page_slot_doc_top + runway - window_h).max(0.0);
                view.update(cx, |this, _cx| {
                    this.composer_caret_scroll_pending.set(false);
                    let cur = this.page_scroll.offset().y.as_f32();
                    let next = caret_scroll_offset(
                        caret_doc_top,
                        caret_doc_bot,
                        window_h,
                        cur,
                        scroll_max,
                        CARET_SCROLL_MARGIN,
                    );
                    // Record the slot-relative offset the branch folded into the
                    // caret's document position (`page_slot_doc_top +
                    // editor_top_offset`) so a test can assert the editor-top
                    // offset is included — frame-independent, unlike the final
                    // `next` (gpui-clamped) or a cross-frame content read (lags).
                    this.docked_caret_slot_offset.set(caret_doc_bot - caret_bot);
                    if (next - cur).abs() > 0.5 {
                        this.set_page_scroll_y(next);
                        true
                    } else {
                        false
                    }
                })
            } else {
                // Floating at natural height: the caret is already visible in the
                // bar (which floats at the window bottom, not at its slot), so
                // neither scroll applies — just consume the flag.
                view.update(cx, |this, _cx| {
                    this.composer_caret_scroll_pending.set(false);
                    false
                })
            };
            // The offset is consumed by the scroll container at layout time, so
            // a value written during this frame's paint applies next frame —
            // schedule a repaint (mirrors `record_height`).
            if changed {
                let view = view.downgrade();
                window.on_next_frame(move |_, cx| {
                    view.update(cx, |_, cx| cx.notify()).ok();
                });
            }
        },
    )
    .absolute()
    .top_0()
    .left_0()
    .size_full()
}

/// Keep the child's primitives together when GPUI batches the scene.
fn layered(child: impl IntoElement) -> Layered {
    Layered {
        child: Some(child.into_any_element()),
    }
}

struct Layered {
    child: Option<AnyElement>,
}

impl Element for Layered {
    type RequestLayoutState = ();
    type PrepaintState = ();

    fn id(&self) -> Option<gpui::ElementId> {
        None
    }

    fn source_location(&self) -> Option<&'static std::panic::Location<'static>> {
        None
    }

    fn request_layout(
        &mut self,
        _id: Option<&GlobalElementId>,
        _inspector_id: Option<&InspectorElementId>,
        window: &mut Window,
        cx: &mut App,
    ) -> (LayoutId, ()) {
        (self.child.as_mut().unwrap().request_layout(window, cx), ())
    }

    fn prepaint(
        &mut self,
        _id: Option<&GlobalElementId>,
        _inspector_id: Option<&InspectorElementId>,
        _bounds: Bounds<Pixels>,
        _state: &mut Self::RequestLayoutState,
        window: &mut Window,
        cx: &mut App,
    ) {
        self.child.as_mut().unwrap().prepaint(window, cx);
    }

    fn paint(
        &mut self,
        _id: Option<&GlobalElementId>,
        _inspector_id: Option<&InspectorElementId>,
        _bounds: Bounds<Pixels>,
        _state: &mut Self::RequestLayoutState,
        _prepaint: &mut Self::PrepaintState,
        window: &mut Window,
        cx: &mut App,
    ) {
        let child = self.child.as_mut().unwrap();
        window.paint_layer(|window| child.paint(window, cx));
    }
}

/// Compact a draft's pending references onto app-core's `1..=N` ordinals at
/// the moment of posting, rewriting the body's `{{ embed N }}` markers to
/// match. Pure — the caller posts the returned pair and writes neither back,
/// so a **rejected** post leaves the draft untouched.
///
/// Why this exists: draft ordinals may gap. Removing a pending reference must
/// not renumber the survivors — their markers already address them, and the
/// wave-1 seam's rule is that ordinals are stable and gaps are fine. But
/// `AppCore::post_with_references` assigns edge ordinals `1..=N` **in supplied
/// order**, so the durable ordinals and the body's markers would disagree
/// after any removal. Compacting here reconciles the two exactly once, at the
/// boundary where the ordinals become durable.
///
/// Only **recognized** markers are rewritten — the editor's own
/// `embed_blocks` scan over the draft's embed map, i.e. exactly the markers
/// the composer is rendering as quote blocks (and, by the crate's lockstep
/// corpus test, exactly the set app-core expands upstream). A marker the
/// author defused inside a fence, or one addressing an ordinal the draft
/// carries no reference for, is left verbatim — it is literal text on every
/// other surface too.
fn compact_draft_references(
    body: &str,
    references: &[super::PendingReference],
) -> (String, Vec<eidola_app_core::ReferenceSpec>) {
    if references.is_empty() {
        return (body.to_string(), Vec::new());
    }
    // `references` arrives in ordinal order; position `i` becomes ordinal
    // `i + 1`.
    let remap: std::collections::HashMap<u64, u64> = references
        .iter()
        .enumerate()
        .map(|(i, r)| (r.ordinal, i as u64 + 1))
        .collect();
    let specs = references.iter().map(|r| r.spec.clone()).collect();

    let embeds = gpui_markdown_editor::EmbedMap::new(
        references
            .iter()
            .map(|r| (r.ordinal, r.snippet.to_string())),
    );
    let mut out = body.to_string();
    // Rewrite back-to-front so earlier spans keep their offsets as later ones
    // change length (`{{ embed 10 }}` → `{{ embed 2 }}`).
    for block in gpui_markdown_editor::embed::embed_blocks(body, &embeds)
        .into_iter()
        .rev()
    {
        let Some(&new) = remap.get(&block.ordinal) else {
            continue; // unmapped marker — literal text everywhere, left alone
        };
        if new == block.ordinal {
            continue;
        }
        out.replace_range(block.range, &gpui_markdown_editor::embed_marker(new));
    }
    (out, specs)
}

#[cfg(test)]
mod tests {
    use super::{
        CARET_SCROLL_MARGIN, approach_glide_offset, caret_scroll_offset, composer_bar_h,
        dock_runway,
    };

    const M: f32 = CARET_SCROLL_MARGIN;

    // -- The pre-dock glide (`glide_composer_toward_dock`'s pure core) -------
    //
    // Scene for all glide tests: an 800-tall window with a 400-tall floating
    // bar (the 50% cap), so the float line is at 400 and the approach zone is
    // the 400px where the slot's dock top sits under the bar.
    const WIN: f32 = 800.0;
    const FLOAT_TOP: f32 = 400.0;

    #[test]
    fn glide_lands_exactly_zero_at_the_threshold() {
        // A descent that reaches the threshold multiplies by zero — exact, not
        // an accumulation that drifts.
        let r0 = dock_runway(700.0, FLOAT_TOP, WIN); // mid-zone
        let r1 = dock_runway(FLOAT_TOP, FLOAT_TOP, WIN); // at the threshold
        assert_eq!(approach_glide_offset(-317.4, r0, r1), 0.0);
        // …including a single step that jumps clean past it (one large wheel
        // delta, a programmatic dock like go_home / scroll-to-tail).
        let below = dock_runway(1500.0, FLOAT_TOP, WIN); // slot below the zone
        let past = dock_runway(250.0, FLOAT_TOP, WIN); // docked, past the line
        assert_eq!(approach_glide_offset(-1234.5, below, past), 0.0);
    }

    #[test]
    fn glide_is_path_independent_over_any_monotone_descent() {
        // Stopping and restarting anywhere must not change where the offset
        // sits at a given runway: chained steps telescope to the direct step.
        let stops = [780.0, 655.0, 610.5, 512.0, 431.0];
        let mut off = -300.0;
        let mut r_prev = dock_runway(stops[0], FLOAT_TOP, WIN);
        for s in &stops[1..] {
            let r = dock_runway(*s, FLOAT_TOP, WIN);
            off = approach_glide_offset(off, r_prev, r);
            r_prev = r;
        }
        let direct = approach_glide_offset(
            -300.0,
            dock_runway(stops[0], FLOAT_TOP, WIN),
            dock_runway(431.0, FLOAT_TOP, WIN),
        );
        assert!(
            (off - direct).abs() < 0.01,
            "chained {off} vs direct {direct}"
        );
    }

    #[test]
    fn glide_ignores_retreat_and_still_lands_zero() {
        // Scrolling away from the dock leaves the offset alone…
        let r_mid = dock_runway(600.0, FLOAT_TOP, WIN);
        let r_back = dock_runway(750.0, FLOAT_TOP, WIN);
        assert_eq!(approach_glide_offset(-200.0, r_mid, r_back), -200.0);
        // …and a later descent from the retreated position still reaches
        // exactly zero at the threshold (scaled over the larger runway).
        let part = approach_glide_offset(-200.0, r_back, r_mid);
        assert!(part > -200.0 && part < 0.0, "part={part}");
        assert_eq!(
            approach_glide_offset(part, r_mid, dock_runway(FLOAT_TOP, FLOAT_TOP, WIN)),
            0.0
        );
    }

    #[test]
    fn glide_is_inert_outside_the_zone() {
        // With the slot anywhere below the zone the runway saturates at the
        // bar height, so consecutive frames read equal runways and a page
        // scroll moves nothing — the composer's content only ever eases while
        // the dock threshold is under the floating bar.
        let deep = dock_runway(2000.0, FLOAT_TOP, WIN);
        let nearer = dock_runway(900.0, FLOAT_TOP, WIN);
        assert_eq!(deep, WIN - FLOAT_TOP);
        assert_eq!(deep, nearer);
        assert_eq!(approach_glide_offset(-500.0, deep, nearer), -500.0);
    }

    #[test]
    fn float_bar_height_caps_under_max_and_pins_under_exact() {
        use super::{ComposerSizing, float_bar_height};
        // Max: the fraction is a cap — natural height wins below it.
        assert_eq!(
            float_bar_height(200.0, 0.5, 800.0, ComposerSizing::Max),
            200.0
        );
        assert_eq!(
            float_bar_height(600.0, 0.5, 800.0, ComposerSizing::Max),
            400.0
        );
        // Exact: the fraction is the bar, whichever side the content is on —
        // this is what lets a drag size the bar in excess of its content, and
        // what keeps a floating bar's height fixed as its content shrinks.
        assert_eq!(
            float_bar_height(200.0, 0.5, 800.0, ComposerSizing::Exact),
            400.0
        );
        assert_eq!(
            float_bar_height(600.0, 0.5, 800.0, ComposerSizing::Exact),
            400.0
        );
        // The resting mode is Max — every activation starts there.
        assert_eq!(ComposerSizing::default(), ComposerSizing::Max);
    }

    #[test]
    fn top_chrome_split_preserves_the_text_position() {
        // The separator (outside the scroll clip) plus the in-content scroll
        // gap must sum to the bar's total top chrome — the invariant that
        // keeps unscrolled text exactly where it sat before the split, keeps
        // the docked editor at its post-matching `POST_PAD_Y` slot offset
        // (which `caret_into_view`'s docked arm bakes in), and keeps every
        // height/dock computation honest about using the total.
        use super::{COMPOSER_SEPARATOR_H, SpaceView, composer_scroll_gap};
        assert!(
            COMPOSER_SEPARATOR_H > 0.0 && COMPOSER_SEPARATOR_H < SpaceView::composer_chrome(),
            "the separator is a thin, non-empty slice of the top chrome"
        );
        assert_eq!(
            COMPOSER_SEPARATOR_H + composer_scroll_gap(),
            SpaceView::composer_chrome()
        );
    }

    #[test]
    fn glide_never_deepens_the_offset_and_noops_at_top() {
        // An unscrolled composer stays unscrolled through the whole approach…
        let r0 = dock_runway(790.0, FLOAT_TOP, WIN);
        let r1 = dock_runway(500.0, FLOAT_TOP, WIN);
        assert_eq!(approach_glide_offset(0.0, r0, r1), 0.0);
        // …and a descent step can only move a scrolled offset toward zero.
        let stepped = approach_glide_offset(-120.0, r0, r1);
        assert!((-120.0..=0.0).contains(&stepped), "stepped={stepped}");
    }

    /// The dock ramp must reach the composer's **whole** content height, so
    /// the internal scroll it eases lands at exactly zero. Regression for the
    /// `bar_h.min(win − top_y)` clamp that pinned the scroll viewport to the
    /// visible bar: the ramp then stalled a `doc_reserve`-plus-rail short of
    /// the content, and a docked composer stayed scrolled off its own top by
    /// that much (and clipped at the bottom by the same).
    #[test]
    fn dock_ramp_reaches_the_full_content_height() {
        // A 760-tall window; the composer's content is taller than the window,
        // so `full_h` is the content and the bar must ramp all the way to it.
        // The fully-docked bar top is the document's reserve plus the slot's
        // half-pad — where the standalone runway brings the slot to rest.
        let (win, chrome, doc_reserve): (f32, f32, f32) = (760.0, 20.0, 36.0);
        let dock_floor = doc_reserve + 20.0;
        let content: f32 = 1400.0;
        let full_h = (content + chrome).max(win);
        let float_bar_h = (content + chrome).min(0.5 * win);
        let float_top = win - float_bar_h;

        // Floating: the ramp is the identity.
        assert_eq!(
            composer_bar_h(float_bar_h, full_h, float_top, float_top, dock_floor, false),
            float_bar_h
        );

        // Docked at its resting position — where progress is 1.
        let bar_h = composer_bar_h(float_bar_h, full_h, float_top, dock_floor, dock_floor, true);
        assert!((bar_h - full_h).abs() < 0.01, "bar_h={bar_h}");
        // …which leaves the scroll viewport at least as tall as the content:
        // nothing left to scroll, so the eased offset clamps to the top.
        let body_h = bar_h - chrome;
        assert!(body_h >= content, "body_h={body_h} content={content}");
        // The ramp is monotone and starts at the floating height.
        let mid = composer_bar_h(
            float_bar_h,
            full_h,
            float_top,
            (float_top + dock_floor) / 2.0,
            dock_floor,
            true,
        );
        assert!(mid > float_bar_h && mid < full_h, "mid={mid}");
    }

    #[test]
    fn caret_already_visible_is_a_noop() {
        // Viewport 100 tall, scrolled to top; caret at y=40..58 sits well
        // inside with margin — offset unchanged.
        assert_eq!(caret_scroll_offset(40.0, 58.0, 100.0, 0.0, 200.0, M), 0.0);
    }

    #[test]
    fn fit_height_composer_never_scrolls() {
        // scroll_max == 0 (content fits the viewport): even a caret past the
        // bottom can't move the offset — the phantom-scroll invariant.
        assert_eq!(caret_scroll_offset(90.0, 108.0, 100.0, 0.0, 0.0, M), 0.0);
    }

    #[test]
    fn caret_below_fold_scrolls_down() {
        // Caret bottom at 300 with a 100-tall viewport at top → reveal it near
        // the bottom: new view_top = 300 + margin − 100, offset = −(that).
        let off = caret_scroll_offset(282.0, 300.0, 100.0, 0.0, 400.0, M);
        assert!((off - -(300.0 + M - 100.0)).abs() < 0.01, "off={off}");
        // And the caret is now inside the viewport.
        let view_top = -off;
        assert!(view_top <= 282.0 && 300.0 <= view_top + 100.0);
    }

    #[test]
    fn caret_above_fold_scrolls_up() {
        // Scrolled down (offset −250, so view_top 250); caret at 120..138 is
        // above the fold → reveal near the top: view_top = 120 − margin.
        let off = caret_scroll_offset(120.0, 138.0, 100.0, -250.0, 400.0, M);
        assert!((off - -(120.0 - M)).abs() < 0.01, "off={off}");
    }

    #[test]
    fn target_is_clamped_into_valid_range() {
        // A caret past content end still can't scroll beyond scroll_max.
        let off = caret_scroll_offset(1000.0, 1018.0, 100.0, 0.0, 150.0, M);
        assert_eq!(off, -150.0);
        // Nor above the top (positive offset is impossible).
        let off = caret_scroll_offset(-50.0, -32.0, 100.0, -80.0, 150.0, M);
        assert_eq!(off, 0.0);
    }
}
