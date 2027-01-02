//! Rendering one post — the byline gutter beside the reading column — and the
//! separator band that follows it (branch indicators + the "+" reply
//! affordance). Off-screen posts render as sized placeholders (the
//! virtualization), so only visible posts build the real `MarkdownEditor` and
//! shape their text.

use eidola_app_core::PostRole;
use gpui::prelude::FluentBuilder as _;
use gpui::{
    AnyElement, Context, Focusable, FontWeight, InteractiveElement, IntoElement, ParentElement,
    SharedString, StatefulInteractiveElement, Styled, WeakEntity, Window, canvas, div, px, rems,
};
use gpui_component::{ActiveTheme, h_flex, v_flex};
use gpui_markdown_editor::MarkdownEditor;

use crate::i18n::{fmt, msg};
use crate::probe::Probe as _;

use crate::overlay::{Contain as _, Overlay};

use super::context_menu::ContextTarget;
use super::layout::{
    COMPACT_GUTTER_GAP_REMS, COMPACT_GUTTER_LINE_REMS, GutterPlacement, PageLayout, page_layout,
};
use super::model::{NodeSrc, TreeNode};
use super::{
    BAND_HEIGHT, GUTTER_GAP, GUTTER_WIDTH, POST_PAD_Y, SpaceView, VIRT_MARGIN, layout::Layout,
    prose_style,
};

impl SpaceView {
    /// Render `node`'s in-flow block: the real post when it intersects the
    /// viewport (± a margin), or a sized placeholder of the cached/estimated
    /// height otherwise. This is the per-frame virtualization — only visible
    /// posts shape their markdown.
    pub(crate) fn render_post_or_placeholder(
        &self,
        node: &TreeNode,
        doc_y: f32,
        page_width: gpui::Pixels,
        window_h: gpui::Pixels,
        cx: &Context<Self>,
    ) -> AnyElement {
        let h = self.node_height(node, page_width, window_h);
        let screen_top = doc_y + self.clamped_scroll_y();
        // While warming (see `warm_remaining`), render every post real so it
        // measures into the cache up front, even off-screen.
        let visible = self.warm_remaining.get() > 0
            || (screen_top + h > -VIRT_MARGIN && screen_top < window_h.as_f32() + VIRT_MARGIN);
        if visible {
            // A post that actually renders wants its incoming-reference index
            // (the source-highlight data); the request is made from the next
            // frame's `sync_references`, where the `&mut` borrow exists.
            if matches!(node.src, NodeSrc::Msg(_)) {
                self.want_incoming_refs(&node.id);
            }
            self.render_post(node, page_width, cx).into_any_element()
        } else {
            div().w(page_width).h(px(h)).flex_none().into_any_element()
        }
    }

    /// One post: the right-aligned byline gutter (UI font) beside the centered
    /// reading column (Newsreader prose, rendered through a `disabled`
    /// `MarkdownEditor` so it's pixel-identical to the composer) and the
    /// action gutter on the right (hover-revealed Edit / Regenerate). A
    /// measuring `canvas` records the block height into the layout cache.
    fn render_post(
        &self,
        node: &TreeNode,
        page_width: gpui::Pixels,
        cx: &Context<Self>,
    ) -> impl IntoElement {
        let theme = cx.theme();
        let page_layout = page_layout(page_width);
        let bw = px(page_layout.body_width);
        let editing_this = self.editing.as_ref().map(|e| &e.node_id) == Some(&node.id);

        // A **settled** post carries its byline/backend/time as the article's
        // accessible name and its whole text as the article's value. A post
        // being revised keeps the name and drops only the value — see
        // `article` below.
        let mut article: Option<(usize, SharedString, Option<SharedString>)> = None;
        // A reply still being written is an article too, named for who is
        // writing it and with no value: its editor says the text.
        let mut streaming_leaf: Option<(u64, SharedString)> = None;

        let (byline, byline_backend, time, body): (
            SharedString,
            Option<SharedString>,
            SharedString,
            AnyElement,
        ) = match node.src {
            NodeSrc::Msg(i) => {
                let post = &self.posts[i];
                // A regeneration in flight draws **here**, over the generation
                // it is replacing: same post, same byline, new version
                // arriving. The old text stays until the new one commits, so a
                // turn that fails or is cut off leaves the answer that is
                // already there — and the reader can see, from the frame the
                // click was accepted in, that something is happening.
                let revising = post
                    .action_id
                    .as_deref()
                    .and_then(|id| self.space.read(cx).revising_seq(id));
                if let Some(seq) = revising {
                    // **The node stays; only the value goes.** The verb that
                    // started this revision may have handed the keyboard to
                    // this very post (see `release_affordance_focus`), and a
                    // row that keeps `track_focus` while losing its role has no
                    // AccessKit node at all — focus falls back to the window
                    // root and the reader loses their place for the whole
                    // regeneration. The name is safe to keep because it is not
                    // what streams: byline, backend and time all come from the
                    // generation being replaced and do not move until the new
                    // one commits. Only the *text* mutates per token, and that
                    // is exactly the value.
                    article = Some((
                        i,
                        article_label(&post.byline, post.byline_backend.as_deref(), &post.time),
                        None,
                    ));
                    // A continuation's stream opens with the text it continues,
                    // so until anything arrives the post's own body stays —
                    // the reader is still reading it.
                    let continuing = self
                        .space
                        .read(cx)
                        .streams()
                        .iter()
                        .any(|t| t.seq == seq && t.continuing);
                    let waiting =
                        continuing.then(|| self.render_post_body(i, node, bw, editing_this, cx));
                    (
                        post.byline.clone(),
                        post.byline_backend.clone(),
                        post.time.clone(),
                        self.render_revision_body(seq, bw, waiting, cx),
                    )
                } else {
                    article = Some((
                        i,
                        article_label(&post.byline, post.byline_backend.as_deref(), &post.time),
                        // The body's editor says the text itself.
                        (!self.bodies.contains_key(&node.id)).then(|| self.spoken_post(post)),
                    ));
                    (
                        post.byline.clone(),
                        post.byline_backend.clone(),
                        post.time.clone(),
                        self.render_post_body(i, node, bw, editing_this, cx),
                    )
                }
            }
            NodeSrc::Streaming(seq) => {
                // The in-flight turn's byline resolves live (the snapshot only
                // carries persisted rows): the responding participant's label.
                let participant_id = self
                    .space
                    .read(cx)
                    .streams()
                    .iter()
                    .find(|t| t.seq == seq)
                    .and_then(|t| t.participant_id.clone());
                let byline = self.participant_label(participant_id.as_deref(), cx);
                streaming_leaf = Some((seq, msg::chat_map_responding(cx, byline.to_string())));
                (
                    byline,
                    None,
                    msg::chat_time_now(cx),
                    self.render_streaming_body(seq, bw, cx),
                )
            }
            // Draft never reaches here (it renders an in-flow slot placeholder).
            NodeSrc::Draft => (
                SharedString::default(),
                None,
                SharedString::default(),
                div().into_any_element(),
            ),
        };

        // The gutter stack: author (bold), the serving backend (quiet,
        // assistant rows only — suppressed when it would just repeat the
        // author line), then the time.
        let probe_base = format!("space/post/{}/metadata", node.id);
        let mut byline_el = byline_gutter_frame(page_layout)
            .id(SharedString::from(format!(
                "space-post-{}-metadata",
                node.id
            )))
            // not localized: named in the driver's listing alone
            .probe_bounds(probe_base.clone(), gpui::Role::Label, "Post metadata row")
            .child(
                byline_label(page_layout, byline.clone(), theme.foreground, None, true)
                    .id(SharedString::from(format!(
                        "space-post-{}-metadata-author",
                        node.id
                    )))
                    .probe_bounds(
                        format!("{probe_base}/author"),
                        gpui::Role::Label,
                        // not localized: named in the driver's listing alone
                        "Post author metadata",
                    ),
            );
        if let Some(backend) = byline_backend.filter(|b| *b != byline) {
            byline_el = byline_el.child(
                div()
                    .id(SharedString::from(format!(
                        "space-post-{}-metadata-backend",
                        node.id
                    )))
                    .probe_bounds(
                        format!("{probe_base}/backend"),
                        gpui::Role::Label,
                        // not localized: named in the driver's listing alone
                        "Post backend metadata",
                    )
                    .text_xs()
                    .text_color(theme.muted_foreground)
                    .when(page_layout.gutters == GutterPlacement::Stacked, |d| {
                        d.flex_shrink_1().min_w_0().truncate()
                    })
                    .child(backend),
            );
        }
        let byline_el = byline_el.child(
            div()
                .id(SharedString::from(format!(
                    "space-post-{}-metadata-time",
                    node.id
                )))
                .probe_bounds(
                    format!("{probe_base}/time"),
                    gpui::Role::Label,
                    // not localized: named in the driver's listing alone
                    "Post time metadata",
                )
                .text_xs()
                .text_color(theme.muted_foreground)
                .when(page_layout.gutters == GutterPlacement::Stacked, |d| {
                    d.flex_shrink_0().truncate()
                })
                .child(time),
        );

        let hover_id = node.id.clone();
        let mut row = match page_layout.gutters {
            GutterPlacement::Sides => h_flex().justify_center().items_start().gap(GUTTER_GAP),
            GutterPlacement::Stacked => v_flex().items_center(),
        }
        .id(SharedString::from(format!("space-post-{}", node.id)))
        .when(self.mobile, |d| {
            d.capture_any_mouse_down(move |_, window, _| {
                if editing_this {
                    window.request_virtual_keyboard();
                } else {
                    window.dismiss_virtual_keyboard();
                }
            })
        })
        // The conversation itself, in the tree at last: each post is an
        // `Article` (`AXGroup` + `AXDocumentArticle`) named for its author and
        // time. **Its text is the editor's to say** (`render_post_body` opts
        // it in), as structure under this node; the value stands in only while
        // the post has no editor. A reply still arriving is its editor's to say
        // too, a finished block at a time (`render_streaming_body`). A post
        // being revised keeps the node and its name — the row is already on
        // screen and may hold the keyboard.
        .when_some(streaming_leaf, |d, (seq, label)| {
            d.probe_delegating(format!("space/streaming/{seq}"), gpui::Role::Group, label)
        })
        .when_some(article, |d, (i, label, value)| {
            let name = format!("space/post/{i}");
            let view = cx.entity().downgrade();
            let menu_node = node.id.clone();
            match value {
                Some(value) => d.probe_value(name, gpui::Role::Article, label, value),
                None => d.probe(name, gpui::Role::Article, label),
            }
            .on_a11y_action(
                gpui::accesskit::Action::ShowContextMenu,
                move |_, window, cx| {
                    view.update(cx, |this, cx| {
                        this.open_context_menu_on_post(&menu_node, window, cx);
                    })
                    .ok();
                },
            )
        })
        // The *focused* post row tracks the view's single post
        // focus handle. `Role::Article` already made the row focusable and
        // gave it the `:focus-visible` ring; tracking the handle is what
        // lets the arrow keys *move* focus here, and what tells gpui to
        // report this node as focused in the AccessKit tree. One handle
        // moved between rows — see `SpaceView::post_focus`.
        // Only at the *post* level: once focus enters the affordance row
        // the verb tracks its own handle, and two elements tracking one
        // handle would claim focus twice in a frame (gpui asserts on it).
        .when(self.post_row_holds_focus(&node.id), |d| {
            d.track_focus(&self.post_focus)
        })
        .when_some(
            self.editing
                .as_ref()
                .filter(|e| e.node_id == node.id && !self.post_row_holds_focus(&node.id)),
            |d, editing| d.track_focus(&editing.row),
        )
        .relative()
        .w(page_width)
        .py(POST_PAD_Y)
        .on_hover(cx.listener(move |this, hovering: &bool, _, cx| {
            this.set_post_hover(&hover_id, *hovering, cx);
        }))
        .child(byline_el)
        .child(body)
        .child(self.render_post_actions(node, page_layout, cx))
        .child(record_height(
            self.layout.clone(),
            node.id.clone(),
            cx.entity().downgrade(),
        ));
        if self.composing_edit().is_some_and(|e| e.node_id == node.id) {
            // Escape restores the pre-edit text and exits the session. The
            // row (an ancestor of the focused editor) sees the key first —
            // which is exactly why it must yield to an open context menu
            // (`context_menu_absorbs_escape`): a right-click inside the
            // session then Escape-to-dismiss would otherwise throw the
            // unsaved edit away on the same press that closed the menu. The
            // root closes it; the next Escape reaches this handler.
            // The press stops here: the root would read it as leaving the post
            // the edit has just handed the keyboard to.
            row = row.on_key_down(cx.listener(|this, ev: &gpui::KeyDownEvent, window, cx| {
                if ev.keystroke.key == "escape" && !this.context_menu_absorbs_escape() {
                    this.cancel_edit(window, cx);
                    cx.stop_propagation();
                }
            }));
        }
        row
    }

    /// A finalized post's reading column: an optional reasoning disclosure
    /// above the prose body. The reasoning is **durable** (a persisted
    /// `thinking` content block), so the disclosure is present whenever
    /// thinking exists — on a freshly-finalized turn *and* on a space reopened
    /// weeks later. Its label reads "Show thinking" / "Hide thinking" here:
    /// the stream is over, so "Thinking…" would be a lie (that state belongs
    /// to [`Self::render_streaming_body`]). The body renders read-only, or
    /// **editable in place** while this post is the active edit session.
    fn render_post_body(
        &self,
        i: usize,
        node: &TreeNode,
        bw: gpui::Pixels,
        editing: bool,
        cx: &Context<Self>,
    ) -> AnyElement {
        let theme = cx.theme();
        let post = &self.posts[i];

        let mut col = v_flex().w(bw).gap_2();
        // The focus ring, drawn here rather than by `probe`: the post
        // *row* is full-bleed, so a ring on its own bounds is two window-wide
        // rules with its sides off-screen. The reading column is what the
        // reader perceives as the post, so that is what the ring frames — same
        // hairline, same accent, a wider gap so it reads as a frame around
        // prose rather than a rule under its first line. No `:focus-visible`
        // guard is needed: tree focus is only ever set by the keyboard model.
        if self.post_row_holds_focus(&node.id) {
            let shadows = crate::focus::ring_shadows_at(
                crate::focus::ring_colors(),
                crate::focus::POST_RING_OFFSET,
            );
            col = col.rounded_sm().shadow(shadows);
        }
        if let Some(reasoning) = post.reasoning.clone() {
            let (label, aria) = thinking_labels(false, post.reasoning_expanded, cx);
            col = col.child(
                verb_button(
                    SharedString::from(format!("space-post-reasoning-{}", node.id)),
                    format!("space/post/{i}/reasoning"),
                    label,
                    aria,
                    cx,
                )
                .aria_expanded(post.reasoning_expanded)
                .track_focus(&reasoning_handle(
                    &self.reasoning_focus,
                    node.id.clone(),
                    cx,
                ))
                .on_click(cx.listener(move |this, _, _, cx| {
                    this.space
                        .update(cx, |s, cx| s.toggle_message_reasoning(i, cx));
                })),
            );
            if post.reasoning_expanded {
                col = col.child(div().text_sm().text_color(theme.muted_foreground).child(
                    gpui::text!(
                        id = SharedString::from(format!("space-post-reasoning-text-{}", node.id)),
                        reasoning
                    ),
                ));
            }
        }
        if let Some(editor) = self.bodies.get(&node.id) {
            // Source highlights: the passages other posts have quoted, painted
            // by the editor's opaque highlight plugin. The keys are indexes
            // into this post's incoming-reference list — the editor never
            // learns what they mean, and hands them back verbatim on a click.
            let node_id = node.id.clone();
            // The context menu: read-only while the post is settled (Select
            // All / Copy / the quote pair), the editable set during an Edit
            // session. The target carries the node id so Quote can resolve the
            // selection to this post's generation + block.
            let menu_node = node.id.clone();
            let menu_editor = editor.clone();
            // A settled post's links follow a click; while it is being
            // edited they are text to edit, as in the composer.
            let link_node = node.id.clone();
            // Front matter is the author's metadata, shown while the post is
            // edited and left out of the read post, as the website leaves
            // a page's out.
            let body = MarkdownEditor::new(editor)
                .style(prose_style(cx))
                .disabled(!editing)
                .hide_frontmatter(true)
                .accessible(crate::editor_words::accessibility(
                    if editing {
                        msg::editor_post_edit(cx)
                    } else {
                        msg::editor_post_body(cx)
                    },
                    cx,
                ));
            let body = if editing {
                body
            } else {
                body.on_link_click(cx.listener(
                    move |this, target: &gpui_markdown_editor::LinkTarget, window, cx| {
                        this.follow_link(Some(link_node.clone()), target, window, cx);
                    },
                ))
            };
            col = col.child(
                body.on_highlight_click(cx.listener(move |this, keys: &[u64], window, cx| {
                    this.on_highlight_click(node_id.clone(), keys, window, cx);
                }))
                .on_context_menu(cx.listener(
                    move |this, at: &gpui::Point<gpui::Pixels>, window, cx| {
                        let target = if editing {
                            ContextTarget::Editable
                        } else {
                            ContextTarget::Post {
                                node_id: Some(menu_node.clone()),
                            }
                        };
                        this.open_context_menu(*at, menu_editor.clone(), target, window, cx);
                    },
                )),
            );
        }
        // The answer stopped where it was cut off, not where the model was done
        // — said beneath the text it is about, in the quiet register, because
        // the alternative is a reader who reads a mid-sentence stop as the
        // model's own choice. Read from the post's own row first — the durable
        // fact, so a space closed and reopened still carries the mark — and
        // from the live set second, which covers the frames between the turn
        // ending and the reload that brings the row in.
        if post.truncated
            || post
                .action_id
                .as_ref()
                .is_some_and(|id| self.truncated_posts.contains(id))
        {
            // The label a screen reader hears **is** the message a sighted
            // reader sees — the probe name is the stable selector, the label is
            // never a second English copy of the sentence.
            let cut_off = crate::i18n::msg::space_answer_cut_off(cx);
            let mut mark = h_flex().gap_2().flex_wrap().child(
                div()
                    .id(SharedString::from(format!("space-cut-off-{}", node.id)))
                    .probe(
                        format!("space/post/{i}/cut-off"),
                        gpui::Role::Label,
                        cut_off.clone(),
                    )
                    .text_sm()
                    .text_color(theme.muted_foreground)
                    .child(cut_off),
            );
            // **Continue**, where it would work: the row says it can be
            // continued (the rule app-core's door applies), this reader may act
            // here, and the space would accept the mutation. Read off the
            // durable row, so the live half of the mark — the frames before the
            // reload — carries no verb until the row it acts on is in hand.
            if let Some(id) = post
                .action_id
                .clone()
                .filter(|_| post.continuable)
                .filter(|_| self.space.read(cx).accepts_mutation() && self.viewer_may_act(cx))
            {
                let label = crate::i18n::msg::space_continue_answer(cx);
                let aria = crate::i18n::msg::space_continue_answer_label(cx);
                let handle = self
                    .continue_focus
                    .borrow_mut()
                    .entry(node.id.clone())
                    .or_insert_with(|| cx.focus_handle())
                    .clone();
                let node_id = node.id.clone();
                mark = mark.child(
                    verb_button(
                        SharedString::from(format!("space-continue-{}", node.id)),
                        format!("space/post/{i}/continue"),
                        label,
                        aria,
                        cx,
                    )
                    // The covering guard, honoured by the tracked handle itself
                    // (see the action gutter's verbs).
                    .track_focus(&handle.tab_stop(!crate::focus::tab_stops_suppressed()))
                    .on_click(cx.listener(move |this, _, window, cx| {
                        this.continue_answer(&node_id, &id, window, cx)
                    })),
                );
            }
            col = col.child(mark);
        }
        // A regeneration of this generation is already running somewhere this
        // window cannot see. Said in the same quiet register, on the post it is
        // about, because that is what the sentence is about — and because a
        // notice in the recovery band would have nothing to end it: the other
        // regeneration lands as a transcript refresh, which supersedes this
        // generation and takes the mark with it (`prune_post_marks`).
        if post
            .action_id
            .as_ref()
            .is_some_and(|id| self.regenerating_elsewhere.contains(id))
        {
            let elsewhere = crate::i18n::msg::space_regenerating_elsewhere(cx);
            col = col.child(
                div()
                    .id(SharedString::from(format!(
                        "space-regenerating-elsewhere-{}",
                        node.id
                    )))
                    .probe(
                        format!("space/post/{i}/regenerating-elsewhere"),
                        gpui::Role::Label,
                        elsewhere.clone(),
                    )
                    .text_sm()
                    .text_color(theme.muted_foreground)
                    .child(elsewhere),
            );
        }
        // The footnote rail — the post's references, rendered *outside* the
        // markdown (the editor never learns what a reference is).
        if let Some(rail) = self.render_post_footnotes(i, node, editing, cx) {
            col = col.child(rail);
        }
        // The trace disclosure — what the turn actually did. Last, and last on
        // purpose: references belong to the post's own story, activity is
        // operational detail subordinate to all of it.
        if let Some(traces) = self.render_post_traces(i, node, cx) {
            col = col.child(traces);
        }
        col.into_any_element()
    }

    /// The post's action gutter: reserved empty space at rest; on hover it
    /// reveals the per-post verbs — **Edit** (your own posts; an inline edit
    /// of the post's editor, committed as a new generation) and **Regenerate**
    /// (the assistant's; a new agent generation via the current model). While
    /// this post is being edited it shows the session's Save/Cancel verbs
    /// instead. Hidden entirely while the space refuses mutations (a stream, a
    /// regeneration, a save in flight — dead verbs would lie).
    fn render_post_actions(
        &self,
        node: &TreeNode,
        page_layout: PageLayout,
        cx: &Context<Self>,
    ) -> gpui::Div {
        let empty = || action_gutter(page_layout, false).gap_0p5();
        let NodeSrc::Msg(i) = node.src else {
            return empty();
        };
        let post = &self.posts[i];
        let Some(action_id) = post.action_id.clone() else {
            return empty(); // optimistic/synthetic rows aren't actionable yet
        };
        if !matches!(post.role, PostRole::User | PostRole::Assistant) {
            return empty();
        }
        if !self.space.read(cx).accepts_mutation() {
            // This settled row remains actionable once the space is free, so
            // compact layout keeps its latent action line stable while the
            // temporarily disabled verbs stay hidden. The question is whether a
            // mutation would be *accepted*, not merely whether something is
            // streaming: a regeneration or a save in flight refuses one just as
            // firmly, and a verb offered there is a press that does nothing.
            return action_gutter(page_layout, true).gap_0p5();
        }

        // The shared quiet-verb look (see `verb_button`) — the same family the
        // reading column's thinking disclosure uses. `slot` is the verb's index
        // in this post's affordance row, and while the keyboard has entered
        // *this* post every verb tracks that slot's own handle
        // (`SpaceView::affordance_slots`, pre-grown in `render`). A handle per
        // slot rather than one for "the focused verb" is what lets
        // `sync_tree_focus` see which verb a Tab landed on and resync the
        // level's index to it. Only the level's own post tracks from the pool —
        // two elements claiming one handle report focus twice in a frame.
        let holds_level = self.post_holds_affordance_level(&node.id);
        let verb = |slot: usize,
                    id: SharedString,
                    probe: String,
                    label: SharedString,
                    aria: SharedString| {
            let b = verb_button(id, probe, label, aria, cx);
            match self.affordance_slots.get(slot).filter(|_| holds_level) {
                // **A tracked handle honours the covering guard itself.** gpui
                // reads a tracked handle's own `tab_stop` rather than the
                // element's, so [`crate::focus::Covered`] — which acts where a
                // *role* becomes a stop — cannot reach one: a reader who had
                // entered a post's verbs and then opened the Find-all overlay
                // left that verb in the tab order, behind a surface covering
                // it. It is the one tracked stop inside the covered pane (every
                // other tracked handle down here is a container), and asking
                // the same guard is what keeps the two answers from drifting.
                Some(handle) => b.track_focus(
                    &handle
                        .clone()
                        .tab_stop(!crate::focus::tab_stops_suppressed()),
                ),
                None => b,
            }
        };

        if self.editing.as_ref().map(|e| &e.node_id) == Some(&node.id) {
            return action_gutter(page_layout, true)
                .gap_0p5()
                .child(
                    verb(
                        0,
                        SharedString::from(format!("space-edit-save-{}", node.id)),
                        format!("space/post/{i}/save"),
                        msg::chat_post_save(cx),
                        msg::chat_post_save_label(cx),
                    )
                    .on_click(cx.listener(|this, _, window, cx| this.commit_edit(window, cx))),
                )
                .child(
                    verb(
                        1,
                        SharedString::from(format!("space-edit-cancel-{}", node.id)),
                        format!("space/post/{i}/cancel"),
                        msg::chat_post_cancel(cx),
                        msg::chat_post_cancel_label(cx),
                    )
                    .on_click(cx.listener(|this, _, window, cx| this.cancel_edit(window, cx))),
                );
        }

        // Revealed by hover **or by keyboard focus**: gpui
        // suppresses hover entirely while the input modality is keyboard, so a
        // hover-only gate would hide these verbs from exactly the user the
        // keyboard model exists for.
        if !self.post_affordances_revealed(&node.id) || self.composing_edit().is_some() {
            return action_gutter(page_layout, true).gap_0p5();
        }

        let col = action_gutter(page_layout, true).gap_0p5();
        match post.role {
            PostRole::User => {
                let id = node.id.clone();
                col.child(
                    verb(
                        0,
                        SharedString::from(format!("space-edit-{}", node.id)),
                        format!("space/post/{i}/edit"),
                        msg::chat_post_edit(cx),
                        msg::chat_post_edit_label(cx),
                    )
                    .on_click(cx.listener(move |this, _, window, cx| {
                        this.begin_edit(id.clone(), window, cx)
                    })),
                )
            }
            // **Only an agent's inferred answer**, which is not the same set
            // as "everything in the assistant column": an agent-authored brief
            // renders there too, and regenerating one is refused by the core
            // (it was never inferred, so there is no attempt to repeat). The
            // verb reads `post.regenerable` rather than the role so it offers
            // exactly what would work.
            PostRole::Assistant if post.regenerable && self.viewer_may_act(cx) => {
                let id = action_id.clone();
                col.child(
                    verb(
                        0,
                        SharedString::from(format!("space-regenerate-{}", node.id)),
                        format!("space/post/{i}/regenerate"),
                        msg::chat_post_regenerate(cx),
                        msg::chat_post_regenerate_label(cx),
                    )
                    .on_click(
                        cx.listener(move |this, _, window, cx| this.regenerate(&id, window, cx)),
                    ),
                )
            }
            _ => col,
        }
    }

    // -- Post affordance state ----------------------------------------------

    /// Track which post's gutter shows its hover affordances. Clearing is
    /// guarded on the id still being the hovered one — moving the cursor up
    /// the page, the row being left can fire hover-false *after* the row
    /// being entered fired hover-true (the Library's out-of-order-leave
    /// lesson).
    pub(crate) fn set_post_hover(
        &mut self,
        id: &SharedString,
        hovering: bool,
        cx: &mut Context<Self>,
    ) {
        if hovering {
            if self.hovered_post.as_ref() != Some(id) {
                self.hovered_post = Some(id.clone());
                cx.notify();
            }
        } else if self.hovered_post.as_ref() == Some(id) {
            self.hovered_post = None;
            cx.notify();
        }
    }

    /// Whether the reader may *act* in this conversation, or is only watching
    /// it — the view's half of app-core's `require_human_joined`.
    ///
    /// A human can open any conversation their agents opened between
    /// themselves, and the window that opens is an ordinary one: a composer, a
    /// per-post gutter, an Ask menu. The core refuses every one of those verbs
    /// there ([`AppError::NotJoined`]) — except **Ask**, which cannot be
    /// refused there and must not be: it drives `respond_stream_as`, which
    /// names the agent it acts as and is the door a turn driver uses. So for
    /// Ask this *is* the gate, and for the rest it keeps the window from
    /// offering what it knows would be refused.
    ///
    /// **A pure read, asked at render.** The two cells it reads land
    /// asynchronously and their store observers repaint, so a verdict cached
    /// into the render snapshot would go on offering verbs after the roster had
    /// answered. Loading is [`Self::ensure_viewer_gate`]'s job; deciding is
    /// this one's, every frame.
    ///
    /// **Known means `Loadable::value()`, the same read the rendering uses.**
    /// A refresh that fails over a good snapshot resolves to `Failed { prior }`
    /// and every consumer goes on showing the prior — `ParticipantsStore::list`,
    /// which is what `space_agents` and so the Ask chips read, resolves through
    /// `value()` for exactly that reason. A gate that instead asked for
    /// `Loaded` called that state unknown, and its unknowns are not neutral: the
    /// roster's answered "may act", so a failed refresh handed the verbs back
    /// *over the very roster that proves the reader is not a member*, with the
    /// chips rendering from that same retained list. Asking the one question
    /// both sides ask is what makes them unable to disagree. It cuts the other
    /// way on the second cell too, where the mismatch was merely wrong rather
    /// than dangerous: a notebook whose settings refresh failed kept a prior
    /// that says "notebook" and would have stayed suppressed on it.
    ///
    /// **An unknown answers whichever way costs least, and that is not the same
    /// answer twice:**
    ///
    /// * **The roster unanswered ⇒ may act.** It is the cell every window
    ///   loads, it arrives with the conversation, and until it does there is no
    ///   reason to suspect anything — an ordinary room, where the human is
    ///   always a member, must never flicker its verbs on the way in.
    /// * **The roster answered *without* the reader, the notebook cell
    ///   unanswered ⇒ may not act.** This is the suspicious window and the only
    ///   one, so it is the only place the doubt is worth paying for: the reader
    ///   is provably not a member, and the sole thing that could still make
    ///   acting legitimate is this being a notebook. Guessing "may act" here
    ///   exposes an Ask that no one downstream will refuse, which is a billed
    ///   inference; guessing "may not" costs a notebook's verbs for as long as
    ///   one cell takes to answer, after which they come back. That trade is
    ///   the whole reason the two unknowns answer differently.
    pub(crate) fn viewer_may_act(&self, cx: &gpui::App) -> bool {
        let id = self.space.read(cx).id();
        let Some(roster) = self.stores.participants.read(cx).participants(id).value() else {
            return true;
        };
        if roster
            .iter()
            .any(|p| p.id == eidola_app_core::HUMAN_PARTICIPANT_ID)
        {
            return true;
        }
        match self.stores.space_settings.read(cx).settings(id).value() {
            Some(settings) => settings.notebook_owner_participant_id.is_some(),
            None => false,
        }
    }

    /// Load what [`Self::viewer_may_act`] needs to answer with.
    ///
    /// The notebook cell is asked for **only** once the roster has answered
    /// without the reader in it, so an ordinary conversation — where the human
    /// is always a member — never loads it at all.
    pub(crate) fn ensure_viewer_gate(&mut self, cx: &mut Context<Self>) {
        let id = self.space.read(cx).id().to_string();
        // The same read the verdict takes: a roster retained through a failed
        // refresh is an answered roster, and if it lacks the reader the second
        // cell is still the thing that would settle the question.
        let Some(roster) = self.stores.participants.read(cx).participants(&id).value() else {
            return;
        };
        if roster
            .iter()
            .any(|p| p.id == eidola_app_core::HUMAN_PARTICIPANT_ID)
        {
            return;
        }
        self.stores
            .space_settings
            .update(cx, |s, cx| s.ensure(id, cx));
    }

    /// The agents this reader may **ask** to respond — [`Self::space_agents`]
    /// for a participant, nobody for someone who is only watching.
    ///
    /// Every Ask surface reads this rather than `space_agents`, which is what
    /// keeps the sweep closed: Ask is the one acting verb app-core cannot
    /// refuse on the reader's behalf, so an Ask chip that renders is a billed
    /// inference that will run. `space_agents` itself stays unfiltered — it
    /// also names streaming bylines, and who is speaking is not a permission.
    pub(crate) fn askable_agents(&self, cx: &gpui::App) -> Vec<(String, String)> {
        if self.viewer_may_act(cx) {
            self.space_agents(cx)
        } else {
            Vec::new()
        }
    }

    /// Test-only: reveal one post's action gutter, as hovering it would.
    ///
    /// Exists because an *absent* verb is only meaningful against a revealed
    /// gutter — otherwise a test asserting "no Regenerate here" would pass on a
    /// gutter that was simply not showing.
    #[doc(hidden)]
    pub fn reveal_post_affordances_for_test(&mut self, id: &str, cx: &mut Context<Self>) {
        self.set_post_hover(&SharedString::from(id.to_string()), true, cx);
    }

    /// Begin editing a persisted user post in place: retire any active draft,
    /// enable the post's own body editor, and route its `⌘↩` to
    /// [`Self::commit_edit`]. An edit of another post that is on the page only
    /// because it was begun elsewhere makes way, and stays the space's.
    pub fn begin_edit(
        &mut self,
        node_id: SharedString,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        if !self.space.read(cx).accepts_mutation() {
            return;
        }
        if self.editing.as_ref().map(|e| &e.node_id) != Some(&node_id) {
            if self.editable_post(&node_id).is_none() {
                return;
            }
            self.close_edit(true, window, cx);
            self.open_edit(&node_id, window, cx);
            // The space may hold an edit of this post that was not on the page.
            self.sync_shared_edit(window, cx);
        }
        self.take_up_edit(window, cx);
    }

    /// The post's action, words and body editor, if it is the reader's own and
    /// on the page.
    fn editable_post(
        &self,
        node_id: &SharedString,
    ) -> Option<(
        SharedString,
        String,
        gpui::Entity<gpui_markdown_editor::MarkdownEditorState>,
    )> {
        let post = self
            .posts
            .iter()
            .find(|p| p.action_id.as_deref() == Some(node_id.as_ref()))
            .filter(|p| p.role == PostRole::User)?;
        Some((
            post.action_id.clone()?,
            post.content.to_string(),
            self.bodies.get(node_id).cloned()?,
        ))
    }

    /// Put an edit of the post on the page, over the post's own words: the body
    /// editor (`sync_bodies`) becomes the edit buffer, and the pre-edit text is
    /// stashed for Escape. `false` when there is no such post of the reader's
    /// here.
    pub(crate) fn open_edit(
        &mut self,
        node_id: &SharedString,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> bool {
        let Some((action_id, original, editor)) = self.editable_post(node_id) else {
            return false;
        };
        let sub = cx.subscribe_in(&editor, window, |this, _, event, window, cx| {
            match event {
                gpui_markdown_editor::MarkdownEditorEvent::PressEnter {
                    secondary: true, ..
                } => this.commit_edit(window, cx),
                gpui_markdown_editor::MarkdownEditorEvent::Focus
                    if this.composing_edit().is_none() =>
                {
                    this.take_up_edit(window, cx)
                }
                // **Editing a post is the reader acting, so it takes the page.**
                // The composer reaches this through `arm_composer_caret_scroll`;
                // an inline edit has no caret-into-view of its own to arm, but
                // the half that is not about the caret applies unchanged — a
                // find reveal armed at an off-screen match is a motion the
                // reader has now superseded, and phase 2 would otherwise pull
                // the page onto that match while they type here.
                //
                // Both arms are the reader: an edit is a buffer change (a live
                // preedit keystroke included, which *is* typing), and
                // `SelectionChanged` is emitted only where the caret moved.
                //
                // No `notify` — the editor's own one already invalidates this
                // window, because the frame reads that entity and gpui
                // invalidates every window tracking it. That is what keeps the
                // search itself following this buffer, and it is not something
                // this subscription has to arrange.
                gpui_markdown_editor::MarkdownEditorEvent::Change
                | gpui_markdown_editor::MarkdownEditorEvent::SelectionChanged => {
                    if matches!(event, gpui_markdown_editor::MarkdownEditorEvent::Change) {
                        this.publish_edit(cx);
                    }
                    this.cancel_page_glide();
                    this.demote_tail_pin_for_reader();
                }
                _ => {}
            }
        });
        self.editing = Some(super::EditingPost {
            action_id,
            node_id: node_id.clone(),
            row: cx.focus_handle(),
            original,
            shared: None,
            here: false,
            removed_references: Vec::new(),
            _sub: sub,
        });
        true
    }

    /// Commit the in-progress edit as a new generation via [`Space::edit`]
    /// (`item_current` resolves to it; the prior generation is preserved).
    /// A no-op on an empty buffer (nothing to commit — the session stays
    /// open) or when the entity refuses (mid-stream).
    pub fn commit_edit(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        // The editor reports its last change only once this handler is done.
        self.publish_edit(cx);
        let Some(ed) = self.editing.as_ref() else {
            return;
        };
        let Some(editor) = self.bodies.get(&ed.node_id) else {
            return;
        };
        let value = editor.read(cx).value().trim().to_string();
        if value.is_empty() {
            return;
        }
        let action_id = ed.action_id.to_string();
        // Reference ordinals the session's footnote chips marked for removal.
        // `edit_post_with_removals` drops them from the **new** generation
        // only; the prior generation keeps them (history is append-only), and
        // ordinal 0 — the reply edge — can never be here.
        let removals = ed.removed_references.clone();
        // A removed footnote takes its marker with it: the edge is gone, so a
        // surviving `{{ embed N }}` would render as literal wire syntax on
        // reload and go upstream literally. Stripped from the *submitted*
        // string only — the buffer is untouched, so Cancel still restores the
        // original and a rejected (busy) submit loses nothing.
        let value = super::references::strip_removed_markers(&value, &removals);
        if value.is_empty() {
            return;
        }
        let shared = ed.shared.as_ref().map(|s| s.id.clone());
        let ed_node = ed.node_id.clone();
        let (accepted, sequence) = self.space.update(cx, |s, cx| {
            let accepted = s.edit(action_id, value, removals, cx);
            (accepted, s.post_sequence())
        });
        if accepted {
            // The shared edit stands behind the save until it settles: kept, it
            // is gone; refused, it is back in every window.
            if let Some(shared) = shared {
                let space_id = self.space.read(cx).id().to_string();
                self.stores.drafts.update(cx, |drafts, cx| {
                    drafts.begin_post(&space_id, &shared, sequence, cx)
                });
            }
            let node_id = ed_node;
            if let Some(editing) = self.editing.take() {
                self.release_edit_focus(&editing, window, cx);
            }
            self.leave_edit(node_id, window, cx);
        }
    }

    /// Abandon the edit, in every window: restore the pre-edit text into the
    /// post's editor and return focus to the view root.
    pub fn cancel_edit(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let Some(ed) = self.close_edit(true, window, cx) else {
            return;
        };
        self.withdraw_edit(&ed, cx);
        self.leave_edit(ed.node_id.clone(), window, cx);
    }

    /// The edit is over: the keyboard goes back to the conversation, unless a
    /// draft has it — to the post that was edited for a reader working from the
    /// keyboard, so the next arrow moves from there.
    fn leave_edit(&mut self, node_id: SharedString, window: &mut Window, cx: &mut Context<Self>) {
        // A draft can be docked while the keyboard was in the edited post, and
        // `release_edit_focus` put it on the view root.
        let held = self.focus_handle.is_focused(window);
        if window.last_input_was_keyboard() && (held || self.active_draft.is_none()) {
            self.tree_focus = Some(super::keyboard::TreeFocus {
                node_id,
                level: super::keyboard::FocusLevel::Post,
            });
            window.focus(&self.post_focus, cx);
        } else if self.active_draft.is_none() {
            window.focus(&self.focus_handle, cx);
        }
        cx.notify();
    }

    /// Regenerate an assistant post — a new agent generation of its item via
    /// the post's **own recorded model** (regenerating re-asks the model that
    /// answered; the config default is the fallback for rows that carry none).
    /// [`Space::regenerate_post`] refuses mid-stream.
    ///
    /// **An accepted press takes this verb off the screen**, so the keyboard
    /// leaves with it: the space stops accepting mutations, the whole action
    /// gutter is withheld, and the reader would otherwise be left standing on a
    /// slot handle tracked by nothing for the length of the regeneration (see
    /// [`SpaceView::release_affordance_focus`]). Asked **before** it acts,
    /// because the question is about the row that is about to stop being
    /// painted, and moved only on acceptance — a refusal hides nothing.
    pub fn regenerate(
        &mut self,
        action_id: &SharedString,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        let model = self
            .posts
            .iter()
            .find(|p| p.action_id.as_deref() == Some(action_id.as_ref()))
            .and_then(|p| p.model.clone())
            .map(|m| m.to_string())
            .unwrap_or_else(|| self.stores.config.read(cx).default_model());
        let id = action_id.to_string();
        let held = self.affordance_row_holds_focus(window);
        let accepted = self
            .space
            .update(cx, |s, cx| s.regenerate_post(id, model, cx));
        if !accepted {
            // A refusal is observed rather than dropped: nothing started, so
            // nothing should repaint as though it had.
            return;
        }
        if held {
            self.release_affordance_focus(window, cx);
        }
        cx.notify();
    }

    /// Drop the reasoning toggles' handles that no longer have a toggle, and
    /// move the keyboard off one that had it: to the post when the post is
    /// still here, otherwise back to the reader's place.
    pub(crate) fn sync_reasoning_focus(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let mut held = None;
        let space = self.space.read(cx);
        let live: Vec<u64> = space.streams().iter().map(|t| t.seq).collect();
        self.streaming_reasoning_focus.get_mut().retain(|seq, h| {
            let kept = live.contains(seq);
            if !kept && h.is_focused(window) {
                held = Some(None);
            }
            kept
        });
        let posts = &self.posts;
        let bodies = &self.bodies;
        self.reasoning_focus.get_mut().retain(|id, h| {
            let kept = posts
                .iter()
                .enumerate()
                .any(|(i, p)| p.reasoning.is_some() && super::model::node_id(posts, i) == *id);
            if !kept && h.is_focused(window) {
                held = Some(bodies.contains_key(id).then(|| id.clone()));
            }
            kept
        });
        match held {
            Some(Some(post)) => self.focus_post(post, window, cx),
            Some(None) => {
                let home = self.keyboard_home(cx);
                window.focus(&home, cx);
            }
            None => {}
        }
    }

    /// **Continue** a cut-off answer (`Space::continue_post`): a new generation
    /// of the post that picks up where it stopped. Like [`Self::regenerate`],
    /// an accepted press takes the verb's own row away — the space stops
    /// accepting mutations, so the mark draws no Continue — and hands the
    /// keyboard back first, asked before it acts.
    pub fn continue_answer(
        &mut self,
        node_id: &SharedString,
        action_id: &SharedString,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        let held = self
            .continue_focus
            .borrow()
            .get(node_id)
            .is_some_and(|h| h.contains_focused(window, cx));
        let id = action_id.to_string();
        let accepted = self.space.update(cx, |s, cx| s.continue_post(id, cx));
        if !accepted {
            // A refusal is observed rather than dropped: nothing started.
            return;
        }
        self.hand_back_focus(held, window, cx);
        cx.notify();
    }

    /// An *inactive* draft rendered inline: a "Draft" byline beside its editable
    /// body, taking real vertical space in the tree. Clicking it focuses the
    /// editor, which re-activates the draft (floating composer). Off-screen it
    /// renders as a sized placeholder (virtualization), like a post.
    pub(crate) fn render_inactive_draft(
        &self,
        node: &TreeNode,
        doc_y: f32,
        page_width: gpui::Pixels,
        window_h: gpui::Pixels,
        rem_size: gpui::Pixels,
        cx: &Context<Self>,
    ) -> AnyElement {
        let h = self.node_height(node, page_width, window_h);
        let screen_top = doc_y + self.clamped_scroll_y();
        let visible = self.warm_remaining.get() > 0
            || (screen_top + h > -VIRT_MARGIN && screen_top < window_h.as_f32() + VIRT_MARGIN);
        let Some(draft) = self.drafts.iter().find(|d| d.id == node.id) else {
            return div().w(page_width).h(px(h)).flex_none().into_any_element();
        };
        let editor = draft.editor.clone();
        if !visible {
            return div().w(page_width).h(px(h)).flex_none().into_any_element();
        }

        let theme = cx.theme();
        let page_layout = page_layout(page_width);
        let bw = px(page_layout.body_width);
        let focus = editor.read(cx).focus_handle(cx);
        let id = node.id.clone();
        // The editor fills the inline runway (the frame reserves a standalone
        // slot, minus its top/bottom padding), so a click in the blank space
        // below the text lands inside the editor and resolves to document end —
        // the same notes-editor affordance as the active composer, owned by the
        // editor.
        let slot_h = self.runway_floor(window_h);
        // The occupancy must resolve against the same rem the painted gutter
        // rows resolve their `rems(..)` heights against — the window's rem
        // size, threaded down from `render` (a second derivation from the
        // theme constants would silently break the inactive/active slot
        // continuity the day the two diverge).
        let compact_top = match page_layout.gutters {
            GutterPlacement::Sides => 0.0,
            GutterPlacement::Stacked => super::layout::compact_gutter_occupancy(rem_size),
        };
        // The bottom action bar overlays the window's bottom edge whenever
        // this draft has something to post (see
        // `SpaceView::render_inactive_tail_action_bar`), so the row reserves
        // its occupancy — the inactive twin of the active composer's
        // `composer_gutters.bottom` — as an in-flow tail spacer. Without it a
        // draft tall enough to fill its runway ends its last lines under the
        // bar with no scroll left to reveal them.
        let bar_reserve = match page_layout.gutters {
            GutterPlacement::Stacked if !editor.read(cx).is_empty() => {
                super::layout::compact_action_bar_h(rem_size)
            }
            _ => 0.0,
        };
        let editor_fill =
            px((slot_h - 2.0 * POST_PAD_Y.as_f32() - compact_top - bar_reserve).max(0.0));

        let byline_el = byline_gutter(
            page_layout,
            msg::chat_author_you(cx),
            theme.info,
            Some(DRAFT_BYLINE_OPACITY),
        );

        match page_layout.gutters {
            GutterPlacement::Sides => h_flex().justify_center().items_start().gap(GUTTER_GAP),
            GutterPlacement::Stacked => v_flex().items_center(),
        }
        .relative()
        .w(page_width)
        // A draft is always the end of its branch, so reserve at least a
        // trailing runway floor. Its own content can grow the row beyond this
        // through normal layout measurement; another draft's content cannot.
        .min_h(px(slot_h))
        .py(POST_PAD_Y)
        .when(self.mobile, |d| {
            d.capture_any_mouse_down(|_, window, _| window.request_virtual_keyboard())
        })
        .id(SharedString::from(format!(
            "space-draft-inactive-{}",
            node.id
        )))
        // Indexed by the draft's node id: several branches' inactive tail
        // drafts paint at once, and probe names must be unique per painted
        // element (a shared name collapses them in the driver's registry).
        .probe(
            format!("space/draft/inactive/{}", node.id),
            gpui::Role::Button,
            // The draft's words are in its name, since a control is read by
            // that alone; its quotes are read in the rail below them.
            {
                let embeds = gpui_markdown_editor::EmbedMap::new(draft.embed_map());
                let text = super::spoken::spoken_text(editor.read(cx).value(), &embeds);
                if text.is_empty() {
                    msg::chat_draft_open(cx)
                } else {
                    msg::editor_draft_open(cx, text)
                }
            },
        )
        // Re-activate on click (byline/gutter clicks that miss the editor);
        // `on_click` (mouse-up) so the focus sticks — focusing during
        // mouse-down is undone by that same event's focus pass. Clicking the
        // editor itself activates via its `Focus` event; the editor also
        // owns caret placement (text → clicked position, blank tail → end),
        // so there's no cursor-resetting overlay here.
        .on_click(cx.listener(move |this, _, window, cx| {
            this.activate_draft(id.clone(), cx);
            window.focus(&focus, cx);
        }))
        .child(byline_el)
        .child(
            div()
                .w(bw)
                .child(
                    MarkdownEditor::new(&editor)
                        .style(prose_style(cx))
                        .min_height(editor_fill),
                )
                // The draft's pending quotes, as footnotes — the same rail
                // a posted exchange carries, so composing looks like what
                // it will become.
                .children(self.render_draft_footnotes(&node.id, false, cx))
                // The bottom action bar's reservation (zero in the Sides
                // scheme and for an empty draft) — in flow, so a long draft's
                // measured height carries it and the page can scroll the last
                // lines clear of the bar.
                .child(div().h(px(bar_reserve)).w_full().flex_none()),
        )
        .child(action_gutter(page_layout, false))
        .child(record_height(
            self.layout.clone(),
            node.id.clone(),
            cx.entity().downgrade(),
        ))
        .into_any_element()
    }

    /// One streaming turn's reply body: a reasoning disclosure (clickable
    /// "Thinking…" header + the reasoning text when open) above the partial
    /// answer, rendered through that turn's editor in `streaming_bodies`
    /// (synced to the live content each frame in `render`). Several turns can
    /// render at once, each with its own editor and disclosure.
    ///
    /// A turn whose engine is still warming leads with **"Loading model…"** —
    /// the same quiet line in the same slot as "Thinking…", because it answers
    /// the same question (what is this silence?) with the honest reason. It is
    /// a readout, not a control: no click, `Role::Label`.
    /// The **pending revision** rendered in a post's own place: an immediate
    /// "Regenerating…" (or, for a continuation, "Continuing…") line, then the
    /// ordinary streaming treatment (thinking disclosure, then the answer as it
    /// comes). Until anything arrives a continuation draws `waiting` — the
    /// post's own body — beneath the line, since its stream will open with that
    /// same text and nothing should blink out in between.
    ///
    /// The label is not decoration. A reasoning model can spend its whole
    /// budget before the first content token, so for minutes at a stretch the
    /// only honest thing to draw is that the request is out.
    fn render_revision_body(
        &self,
        seq: u64,
        bw: gpui::Pixels,
        waiting: Option<AnyElement>,
        cx: &Context<Self>,
    ) -> AnyElement {
        let theme = cx.theme();
        let turn = self.space.read(cx).streams().iter().find(|t| t.seq == seq);
        let started = turn
            .is_some_and(|t| !t.response.reasoning.is_empty() || !t.response.content.is_empty());
        let (state, regenerating) = if turn.is_some_and(|t| t.continuing) {
            ("continuing", crate::i18n::msg::space_continuing(cx))
        } else {
            ("regenerating", crate::i18n::msg::space_regenerating(cx))
        };
        v_flex()
            .w(bw)
            .gap_2()
            .child(
                div()
                    .id(SharedString::from(format!("space-{state}-{seq}")))
                    .probe(
                        format!("space/streaming/{seq}/{state}"),
                        gpui::Role::Label,
                        regenerating.clone(),
                    )
                    .text_sm()
                    .text_color(theme.muted_foreground)
                    .child(regenerating),
            )
            .when(started, |d| {
                d.child(self.render_streaming_body(seq, bw, cx))
            })
            .when(!started, |d| {
                d.children(waiting)
                    .children(self.render_reconnecting(seq, cx))
            })
            .into_any_element()
    }

    /// The line under a reply whose connection was lost, while its turn goes on
    /// with it. Quiet, as the other lines of a reply under way are; what a
    /// screen reader hears is `SpaceView::render_announcements`'s.
    fn render_reconnecting(&self, seq: u64, cx: &Context<Self>) -> Option<AnyElement> {
        let space = self.space.read(cx);
        let turn = space.streams().iter().find(|t| t.seq == seq)?;
        turn.response.reconnecting.then(|| {
            div()
                .id(SharedString::from(format!("space-reconnecting-{seq}")))
                .probe(
                    format!("space/streaming/{seq}/reconnecting"),
                    gpui::Role::Label,
                    msg::chat_reconnecting(cx),
                )
                .text_sm()
                .text_color(cx.theme().muted_foreground)
                .child(msg::chat_reconnecting(cx))
                .into_any_element()
        })
    }

    fn render_streaming_body(&self, seq: u64, bw: gpui::Pixels, cx: &Context<Self>) -> AnyElement {
        let theme = cx.theme();
        let turn = self
            .space
            .read(cx)
            .streams()
            .iter()
            .find(|t| t.seq == seq)
            .cloned();
        let streaming = turn
            .as_ref()
            .map(|t| t.response.clone())
            .unwrap_or_default();
        let warming = self
            .turn_engine_is_warming(turn.as_ref().and_then(|t| t.participant_id.as_deref()), cx);

        let mut col = v_flex().w(bw).gap_2();
        if warming {
            col = col.child(
                h_flex()
                    .id(SharedString::from(format!("space-loading-model-{seq}")))
                    .probe(
                        format!("space/streaming/{seq}/loading"),
                        gpui::Role::Label,
                        msg::chat_loading_model(cx),
                    )
                    .self_start()
                    .px_1()
                    .ml_neg_1()
                    .text_sm()
                    .text_color(theme.muted_foreground)
                    .child(msg::chat_loading_model(cx)),
            );
        }
        if !streaming.reasoning.is_empty() {
            let (label, aria) = thinking_labels(true, streaming.expanded, cx);
            col = col.child(
                verb_button(
                    SharedString::from(format!("space-reasoning-toggle-{seq}")),
                    format!("space/reasoning/toggle/{seq}"),
                    label,
                    aria,
                    cx,
                )
                .aria_expanded(streaming.expanded)
                .track_focus(&reasoning_handle(&self.streaming_reasoning_focus, seq, cx))
                .on_click(cx.listener(move |this, _, _, cx| {
                    this.space
                        .update(cx, |s, cx| s.toggle_streaming_reasoning(seq, cx));
                })),
            );
            if streaming.expanded {
                col = col.child(
                    div()
                        .id(SharedString::from(format!("space-reasoning-text-{seq}")))
                        // Read by finished lines, as the reply is by finished
                        // blocks: a value changing with every token would
                        // never be read through.
                        .when_some(
                            streaming.reasoning.rfind('\n').and_then(|end| {
                                let finished = streaming.reasoning[..end].trim();
                                (!finished.is_empty())
                                    .then(|| SharedString::from(finished.to_owned()))
                            }),
                            |d, finished| d.role(gpui::Role::Label).aria_value(finished),
                        )
                        .text_sm()
                        .text_color(theme.muted_foreground)
                        .child(SharedString::from(streaming.reasoning.clone())),
                );
            }
        }
        if let Some(editor) = self.streaming_bodies.get(&seq) {
            // A streaming reply is read-only content with no persisted post
            // behind it yet, so its menu offers Select All / Copy and never
            // the quote pair (`node_id: None`).
            let menu_editor = editor.clone();
            col = col.child(
                MarkdownEditor::new(editor)
                    .style(prose_style(cx))
                    .disabled(true)
                    .hide_frontmatter(true)
                    .accessible(
                        crate::editor_words::accessibility(msg::editor_post_body(cx), cx).growing(),
                    )
                    // A streaming reply's links open as a settled post's do;
                    // with no post behind it yet there is nothing to scroll
                    // within, so an in-post target waits for the post.
                    .on_link_click(cx.listener(
                        move |this, target: &gpui_markdown_editor::LinkTarget, window, cx| {
                            this.follow_link(None, target, window, cx);
                        },
                    ))
                    .on_context_menu(cx.listener(
                        move |this, at: &gpui::Point<gpui::Pixels>, window, cx| {
                            this.open_context_menu(
                                *at,
                                menu_editor.clone(),
                                ContextTarget::Post { node_id: None },
                                window,
                                cx,
                            );
                        },
                    )),
            );
        }
        col.children(self.render_reconnecting(seq, cx))
            .into_any_element()
    }

    /// Whether `node`'s subtree contains a draft **with content** — drives the
    /// info-colored branch dots. An empty (just-docked) tail draft doesn't tint;
    /// only once the user types does its branch read as in-progress.
    fn subtree_has_draft_content(&self, node: &TreeNode, cx: &gpui::App) -> bool {
        if matches!(node.src, NodeSrc::Draft)
            && let Some(d) = self.drafts.iter().find(|d| d.id == node.id)
            && !d.editor.read(cx).is_empty()
        {
            return true;
        }
        node.children
            .iter()
            .any(|c| self.subtree_has_draft_content(c, cx))
    }

    /// The faint full-bleed separator band between a post and what follows it.
    /// With more than one branch it carries clickable branch-indicator dots
    /// (glide to that branch; active one highlighted; a branch with an
    /// in-progress draft tinted `info`). The "+" opens the band's quiet
    /// **Reply-or-Ask menu** inline: **Reply** (start a new branch here — only
    /// on a post that already has a committed reply; a leaf's tail draft is
    /// its own reply affordance) and **Ask <agent>** per agent participant (an
    /// explicit ask targeting this band's post). A tail band therefore offers
    /// Ask only, and shows no "+" at all when the space has no agents.
    pub(crate) fn render_band(
        &self,
        node: &TreeNode,
        page_width: gpui::Pixels,
        cx: &Context<Self>,
    ) -> gpui::Div {
        let theme = cx.theme();
        let band_bg = theme.muted;
        let active_color = theme.muted_foreground;
        let plus_fg = theme.muted_foreground;
        let plus_bg = theme.background.opacity(0.55);
        let plus_bg_hover = theme.background;

        let parent_id = node.id.clone();
        let info = theme.info;
        // Dots are the navigable branches — persisted siblings, drafts (a
        // draft is a branch you can navigate to), *and* in-flight streaming
        // turns: a fan-out lands concurrent replies as sibling branches, and
        // without a dot the second stream would be invisible until it
        // finalized. A streaming dot is tinted `info` (something is happening
        // on that branch), same as a content-bearing draft.
        let dot_children: Vec<&TreeNode> = node.children.iter().collect();
        let count = dot_children.len();

        let mut row = h_flex().items_center().gap_3();
        if count >= 2 {
            let active = self.active_child_index(&node.id, page_width, node.children.len());
            let dots = h_flex()
                .id(SharedString::from(format!("space-dots-{parent_id}")))
                .role(gpui::Role::Group)
                .aria_label(msg::chat_branches(cx))
                .gap_1()
                .children(dot_children.iter().enumerate().map(|(i, child)| {
                    // A branch with an in-progress (non-empty) draft or a
                    // live streaming turn is tinted `info`; the active one is
                    // full-strength, the rest dimmed.
                    let replying = matches!(child.src, NodeSrc::Streaming(_));
                    let drafted = self.subtree_has_draft_content(child, cx);
                    let base = if replying || drafted {
                        info
                    } else {
                        active_color
                    };
                    // The tint and the position are in the dot's name: neither
                    // reaches a reader who hears the row.
                    let n = fmt::number(cx, i as i64 + 1);
                    let total = fmt::number(cx, count as i64);
                    let name = if replying {
                        msg::chat_branch_replying(cx, n, total)
                    } else if drafted {
                        msg::chat_branch_draft(cx, n, total)
                    } else {
                        msg::chat_branch(cx, n, total)
                    };
                    // The branch scroller indexes *all* children, so glide to and
                    // highlight this dot by its position among them.
                    let all_idx = node
                        .children
                        .iter()
                        .position(|c| c.id == child.id)
                        .unwrap_or(i);
                    let color = if all_idx == active {
                        base
                    } else {
                        base.alpha(0.5)
                    };
                    let pid = parent_id.clone();
                    let selector = format!("space-dot-{parent_id}-{i}");
                    div()
                        .id(SharedString::from(selector.clone()))
                        .debug_selector(move || selector.clone())
                        .probe(format!("space/band/dot/{i}"), gpui::Role::Button, name)
                        .aria_selected(all_idx == active)
                        .flex_none()
                        .p(px(3.))
                        .when(self.mobile, |d| {
                            d.min_w(px(44.))
                                .min_h(px(44.))
                                .flex()
                                .items_center()
                                .justify_center()
                        })
                        .cursor_pointer()
                        .child(div().size(px(5.)).rounded_full().bg(color))
                        .on_click(cx.listener(move |this, _, window, cx| {
                            this.glide_to_branch(pid.clone(), all_idx, page_width, window, cx);
                        }))
                }));
            row = row.child(dots);
        }

        // Only a persisted post can be replied to / asked about; overlay
        // nodes (draft/streaming) carry no band affordances.
        let is_persisted = matches!(node.src, NodeSrc::Msg(_))
            && self
                .posts
                .iter()
                .any(|p| p.action_id.as_deref() == Some(parent_id.as_ref()));
        // "Reply" (a new fork) is offered only on a post that already has a
        // committed reply — a leaf's tail draft is its own reply affordance.
        let has_committed_reply = node
            .children
            .iter()
            .any(|c| matches!(c.src, NodeSrc::Msg(_)));
        // One gate for the whole band — the Ask chips *and* the Reply that
        // opens a draft — so a reader who is only watching is not handed a
        // composer whose Send is refused, nor an Ask that would spend.
        let agents = if is_persisted {
            self.askable_agents(cx)
        } else {
            Vec::new()
        };
        let offer_reply = is_persisted && has_committed_reply && self.viewer_may_act(cx);
        let offer_ask = !agents.is_empty();
        let menu_open = self.band_menu.as_ref() == Some(&parent_id);

        if menu_open {
            // The inline menu, in the band's own quiet voice: Reply, then one
            // Ask per agent. Click-out (or Escape via the composer's handler,
            // or a choice) dismisses.
            let mut menu = h_flex()
                .id(SharedString::from(format!("space-band-menu-{parent_id}")))
                .probe(
                    "space/band/menu",
                    gpui::Role::Group,
                    msg::chat_band_menu(cx),
                )
                .when(self.band_menu_home.as_ref() == Some(&parent_id), |d| {
                    d.track_focus(&self.band_menu_focus.clone().tab_stop(false))
                })
                .contain_mouse(Overlay::Popover)
                .items_center()
                .gap_1()
                .px_1()
                .rounded_md()
                .bg(theme.background.opacity(0.7))
                .on_mouse_down_out(cx.listener(|this, _, window, cx| {
                    this.close_band_menu(window, cx);
                }));
            let chip_fg = theme.muted_foreground;
            let chip_fg_hover = theme.foreground;
            let chip_bg_hover = theme.background;
            if offer_reply {
                let add_id = parent_id.clone();
                menu = menu.child(
                    h_flex()
                        .id(SharedString::from(format!("space-band-reply-{parent_id}")))
                        .probe(
                            "space/band/menu/reply",
                            gpui::Role::Button,
                            msg::chat_band_reply_label(cx),
                        )
                        .px_1p5()
                        .py_0p5()
                        .rounded_md()
                        .cursor_pointer()
                        .text_sm()
                        .text_color(chip_fg)
                        .hover(move |s| s.text_color(chip_fg_hover).bg(chip_bg_hover))
                        .child(msg::chat_band_reply(cx))
                        .on_click(cx.listener(move |this, _, window, cx| {
                            this.band_menu = None;
                            this.create_draft(Some(add_id.clone()), window, cx);
                        })),
                );
            }
            for (i, (pid, label)) in agents.iter().enumerate() {
                let pid = pid.clone();
                let target = parent_id.clone();
                menu = menu.child(
                    h_flex()
                        .id(SharedString::from(format!(
                            "space-band-ask-{parent_id}-{i}"
                        )))
                        .probe(
                            format!("space/band/menu/ask/{i}"),
                            gpui::Role::Button,
                            msg::chat_band_ask_label(cx, label.clone()),
                        )
                        .px_1p5()
                        .py_0p5()
                        .rounded_md()
                        .cursor_pointer()
                        .text_sm()
                        .text_color(chip_fg)
                        .hover(move |s| s.text_color(chip_fg_hover).bg(chip_bg_hover))
                        .child(msg::chat_ask(cx, label.clone()))
                        .on_click(cx.listener(move |this, _, window, cx| {
                            this.ask_participant(pid.clone(), target.to_string(), window, cx);
                        })),
                );
            }
            row = row.child(menu);
        } else if offer_reply || offer_ask {
            let add_id = parent_id.clone();
            row = row.child(
                div()
                    .id(SharedString::from(format!("space-add-{parent_id}")))
                    .probe(
                        "space/band/add",
                        gpui::Role::Button,
                        if offer_reply {
                            msg::chat_band_add(cx)
                        } else {
                            msg::chat_band_add_ask(cx)
                        },
                    )
                    .aria_expanded(false)
                    .when(self.band_menu_home.as_ref() == Some(&parent_id), |d| {
                        d.track_focus(
                            &self
                                .band_menu_focus
                                .clone()
                                .tab_stop(!crate::focus::tab_stops_suppressed()),
                        )
                    })
                    .size(if self.mobile { px(44.) } else { px(20.) })
                    .flex_none()
                    .rounded_full()
                    .flex()
                    .items_center()
                    .justify_center()
                    .text_color(plus_fg)
                    .bg(plus_bg)
                    .cursor_pointer()
                    .hover(move |s| s.bg(plus_bg_hover))
                    .child("+")
                    .on_click(cx.listener(move |this, _, window, cx| {
                        this.band_menu = Some(add_id.clone());
                        this.band_menu_home = Some(add_id.clone());
                        window.focus(&this.band_menu_focus, cx);
                        cx.notify();
                    })),
            );
        }

        h_flex()
            .w(page_width)
            .h(BAND_HEIGHT)
            .bg(band_bg)
            .items_center()
            .justify_center()
            .child(row)
    }
}

/// A settled post's accessible name: everything its byline gutter shows, on
/// one line — author, the serving backend when it adds something (the same
/// suppression the gutter applies), then the time. The gutter's three stacked
/// lines are node-less text, so without this the model/backend line and the
/// timestamp reach nobody.
pub(crate) fn article_label(byline: &str, backend: Option<&str>, time: &str) -> SharedString {
    let mut label = byline.to_string();
    if let Some(backend) = backend.filter(|b| *b != byline && !b.is_empty()) {
        label.push_str(" · ");
        label.push_str(backend);
    }
    if !time.is_empty() {
        label.push_str(" · ");
        label.push_str(time);
    }
    SharedString::from(label)
}

/// The label opacity for a draft's "You" byline — softened relative to a
/// committed post's byline so an unsent draft reads as tentative.
pub(crate) const DRAFT_BYLINE_OPACITY: f32 = 0.85;

/// The right-hand **action gutter** column — the symmetric mirror of the
/// byline gutter, left-aligned toward the reading column it acts on. Posts
/// fill it on hover with their per-post verbs (Edit / Regenerate — see
/// [`SpaceView::render_post_actions`]); the active composer fills it with the
/// request actions (see `request.rs`); otherwise it's reserved empty space
/// that keeps the reading column centered.
pub(crate) fn action_gutter(layout: PageLayout, occupied: bool) -> gpui::Div {
    match layout.gutters {
        GutterPlacement::Sides => v_flex().w(GUTTER_WIDTH).flex_none().items_start().pt_4(),
        GutterPlacement::Stacked => h_flex()
            .w(px(layout.body_width))
            .flex_none()
            .items_center()
            .when(occupied, |d| {
                d.h(rems(COMPACT_GUTTER_LINE_REMS))
                    .mt(rems(COMPACT_GUTTER_GAP_REMS))
            }),
    }
}

/// A **quiet verb** — the shared look of every per-post affordance: small,
/// muted at rest, lifting to full foreground on a `muted` chip when hovered,
/// hung a hair left (`ml_neg_1` cancels its own `px_1`) so its text aligns with
/// the column it sits in.
///
/// `self_start` is load-bearing for the reading-column host: a `v_flex`
/// stretches its children across the cross axis, which blew the hover chip out
/// to the full 600px measure — a wash behind the word "Show thinking" rather
/// than a chip on it. (The action gutter already sets `items_start`, so this is
/// a no-op there; carrying it on the verb makes the look independent of what
/// the host happens to do.)
///
/// Shared so the verbs can't drift: the action gutter's Edit / Regenerate /
/// Save / Cancel and the reading column's thinking disclosure are one visual
/// family, which is exactly what the disclosure previously wasn't (it was bare
/// muted text with no hover, reading as a caption rather than a control).
pub(crate) fn verb_button(
    id: impl Into<SharedString>,
    probe: String,
    label: impl Into<SharedString>,
    aria: impl Into<SharedString>,
    cx: &gpui::App,
) -> gpui::Stateful<gpui::Div> {
    let theme = cx.theme();
    let fg = theme.muted_foreground;
    let fg_hover = theme.foreground;
    let bg_hover = theme.muted;
    h_flex()
        .id(id.into())
        .probe(probe, gpui::Role::Button, aria.into())
        .self_start()
        .px_1()
        .ml_neg_1()
        .rounded_md()
        .cursor_pointer()
        .text_sm()
        .text_color(fg)
        .hover(move |s| s.text_color(fg_hover).bg(bg_hover))
        .child(label.into())
}

/// The handle a reasoning toggle tracks, minted where it is first drawn.
fn reasoning_handle<K: std::hash::Hash + Eq>(
    handles: &std::cell::RefCell<std::collections::HashMap<K, gpui::FocusHandle>>,
    key: K,
    cx: &gpui::App,
) -> gpui::FocusHandle {
    handles
        .borrow_mut()
        .entry(key)
        .or_insert_with(|| cx.focus_handle())
        .clone()
        .tab_stop(!crate::focus::tab_stops_suppressed())
}

/// The thinking disclosure's label + accessible name, for the three states the
/// control has: **live** (reasoning still arriving — "Thinking…", the state
/// that says *something is happening*), **collapsed** (finished, hidden), and
/// **expanded**. The accessible name always says what the click *does*, even
/// while the visible label narrates the stream.
pub(crate) fn thinking_labels(
    streaming: bool,
    expanded: bool,
    cx: &gpui::App,
) -> (SharedString, SharedString) {
    let does = if expanded {
        msg::chat_thinking_hide(cx)
    } else {
        msg::chat_thinking_show(cx)
    };
    if streaming && !expanded {
        (msg::chat_thinking(cx), does)
    } else {
        (does.clone(), does)
    }
}

/// The right-aligned byline gutter column that sits beside a reading column:
/// the author label in small bold `color`, geometry shared by posts, inline
/// drafts, and the floating composer — so the gutter (width, alignment, top
/// padding) can't drift between them and activating a draft never shifts its
/// byline. Callers append extras (the time line, "See in context") as further
/// children.
pub(crate) fn byline_gutter(
    layout: PageLayout,
    label: impl Into<SharedString>,
    color: gpui::Hsla,
    label_opacity: Option<f32>,
) -> gpui::Div {
    byline_gutter_frame(layout).child(byline_label(layout, label, color, label_opacity, false))
}

fn byline_gutter_frame(layout: PageLayout) -> gpui::Div {
    match layout.gutters {
        GutterPlacement::Sides => v_flex().w(GUTTER_WIDTH).items_end().pt_4(),
        GutterPlacement::Stacked => h_flex()
            .w(px(layout.body_width))
            .min_w_0()
            .overflow_hidden()
            .items_center()
            .gap_2()
            .h(rems(COMPACT_GUTTER_LINE_REMS))
            .mb(rems(COMPACT_GUTTER_GAP_REMS)),
    }
    .flex_none()
}

fn byline_label(
    layout: PageLayout,
    label: impl Into<SharedString>,
    color: gpui::Hsla,
    label_opacity: Option<f32>,
    compact_flexible: bool,
) -> gpui::Div {
    use gpui::prelude::FluentBuilder as _;
    div()
        .text_sm()
        .font_weight(FontWeight::BOLD)
        .when_some(label_opacity, |d, o| d.opacity(o))
        .text_color(color)
        .when(
            compact_flexible && layout.gutters == GutterPlacement::Stacked,
            |d| d.flex_shrink_1().min_w_0().truncate(),
        )
        .child(label.into())
}

/// An invisible, zero-layout-impact overlay that records its own painted height
/// into the layout cache under `id`, scheduling one catch-up frame when the
/// height changes (so off-screen placeholders + the minimap settle the same
/// frame the content does).
fn record_height(
    layout: Layout,
    id: SharedString,
    view: WeakEntity<SpaceView>,
) -> impl IntoElement {
    canvas(
        move |bounds, window, _| {
            if layout.record(&id, bounds.size.height.as_f32()) {
                let view = view.clone();
                window.on_next_frame(move |_, cx| {
                    view.update(cx, |_, cx| cx.notify()).ok();
                });
            }
        },
        |_, _, _, _| {},
    )
    .absolute()
    .size_full()
}

#[cfg(test)]
mod tests {
    use super::article_label;

    #[test]
    fn article_label_folds_the_whole_byline_gutter_onto_one_line() {
        // Author alone when there is nothing else (a synthetic row carries no
        // timestamp, and `fmt_clock` renders one as empty).
        assert_eq!(article_label("You", None, ""), "You");
        assert_eq!(article_label("You", None, "9:05 AM"), "You · 9:05 AM");
        // An assistant row's second gutter line is the serving backend — the
        // "model name" a screen reader otherwise never hears.
        assert_eq!(
            article_label("Gemma 4 E2B", Some("Local"), "9:05 AM"),
            "Gemma 4 E2B · Local · 9:05 AM"
        );
        // Suppressed exactly where the gutter suppresses it: when it would
        // only repeat the author, or when it is empty.
        assert_eq!(article_label("Eidola", Some("Eidola"), ""), "Eidola");
        assert_eq!(article_label("Eidola", Some(""), ""), "Eidola");
    }
}
