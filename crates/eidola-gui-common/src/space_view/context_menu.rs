//! The post context menu: the verbs that act on the text under the pointer or
//! the keyboard.
//!
//! A right-click inside any of the space's `MarkdownEditor`s opens a small
//! popover at the pointer. What it offers depends on what is under it, and on
//! nothing else:
//!
//! - **A read-only post body** (settled posts, a streaming reply): *Select All*
//!   always, and — only while that editor actually holds a selection — *Copy*,
//!   plus *Quote* / *Quote in Reply* when the selection is a quotable one, and
//!   *Quoted By…* when another post quotes this one: the list a click on a
//!   highlighted passage opens, for every passage of the post at once.
//! - **An editable editor** (the composer, an inline Edit session): *Cut*,
//!   *Copy*, *Paste*, *Select All* — Cut and Copy only while something is
//!   selected, and *Paste* only while the clipboard actually holds text. The
//!   house rule is that an affordance appears when it is actionable (the
//!   per-post verbs hide mid-stream for the same reason: "dead verbs would
//!   lie"), so every row in the menu can be chosen and none is ever disabled.
//!
//! **Nothing here is a parallel path.** The clipboard verbs run the editor's
//! own commands through the additive `MarkdownEditorState::perform` seam (the
//! same code the ⌘X/⌘C/⌘V/⌘A keymap reaches, minus the responder chain, which
//! a read-only post body isn't on), and the quote verbs call
//! [`SpaceView::quote`] / [`SpaceView::quote_in_reply`] — the very handlers the
//! Edit menu dispatches — so the two surfaces cannot drift.
//!
//! **Which rows exist comes from the same seam.** Every clipboard row is
//! gated on `MarkdownEditorState::can_perform` — `perform`'s enablement twin,
//! living beside it in the editor crate — rather than on conditions this
//! module re-derives. That is what keeps "every displayed row is actionable"
//! true by construction: a `Paste` gated on a locally-guessed condition is a
//! row that survives right up until `perform` quietly declines it, which is
//! precisely what an unconditional Paste did against an empty clipboard.
//!
//! **The quotable selection is refreshed at open time.** The editor places the
//! caret before it reports the gesture (a press outside the selection collapses
//! to it), and `SelectionChanged` is delivered *after* this callback returns —
//! so the menu re-resolves the post's selection synchronously rather than
//! reading a `post_selection` that is one event behind.
//!
//! The keyboard opens it too ([`SpaceView::open_context_menu_from_keyboard`]),
//! over the post or the editor it is in.
//!
//! **The menu takes the keyboard while it stands** and gives it back when it
//! closes, whichever way that is: click-out, Escape, or a choice.

use gpui::prelude::FluentBuilder as _;
use gpui::{
    AnyElement, App, Context, Entity, FocusHandle, InteractiveElement, IntoElement, ParentElement,
    Pixels, Point, SharedString, StatefulInteractiveElement, Styled, Window, div, px,
};
use gpui_component::{ActiveTheme, v_flex};
use gpui_markdown_editor::{EditorCommand, MarkdownEditorState};

use crate::i18n::msg;
use crate::overlay::{Contain as _, Overlay};
use crate::probe::Probe as _;

use super::SpaceView;

/// Which editor a context menu was opened over, and therefore which verbs it
/// offers. The `Post` arm carries the tree node id so the quote verbs can
/// resolve the selection back to a persisted generation + block.
#[derive(Clone)]
pub(crate) enum ContextTarget {
    /// A read-only post body. `node_id` is `None` for a streaming reply (there
    /// is no persisted post to quote yet).
    Post { node_id: Option<SharedString> },
    /// An editable editor: the composer, or an inline Edit session.
    Editable,
}

/// The open context menu: where it sits, which editor it acts on, and the
/// facts resolved at open time — the editor's own verdict on each clipboard
/// command (`MarkdownEditorState::can_perform`) plus whether the selection is
/// quotable.
#[derive(Clone)]
pub(crate) struct PostContextMenu {
    pub(crate) position: Point<Pixels>,
    pub(crate) editor: Entity<MarkdownEditorState>,
    pub(crate) target: ContextTarget,
    /// `can_perform` per clipboard command, asked once at open time — a menu
    /// is a snapshot of a moment, exactly like `quotable` below.
    pub(crate) can_cut: bool,
    pub(crate) can_copy: bool,
    pub(crate) can_paste: bool,
    pub(crate) quotable: bool,
    /// Whether another post quotes a passage that stands highlighted in this one.
    pub(crate) quoted: bool,
    /// Whether this reader may compose here at all (`viewer_may_act`), asked
    /// at open time like everything else on this snapshot. It separates the
    /// two quote rows that land a draft *in this conversation* from
    /// `Quote Elsewhere…`, which lands one wherever the reader chooses.
    pub(crate) may_act: bool,
    /// Holds the keyboard while the menu stands: the arrows move
    /// [`Self::cursor`], and Escape reaches the view root from here.
    pub(crate) focus: FocusHandle,
    /// What had the keyboard before, and gets it back.
    pub(crate) previous: Option<FocusHandle>,
    /// The row the keyboard is on. `None` until an arrow is pressed in a menu
    /// opened with the pointer, which marks no row; the first row in one opened
    /// any other way.
    pub(crate) cursor: Option<usize>,
}

/// Whether a key press asks for the context menu: the Menu key and Shift+F10,
/// and on a Mac Control-Return, the system's own chord for it. (Elsewhere
/// Control-Return posts.)
pub(crate) fn asks_for_context_menu(keystroke: &gpui::Keystroke) -> bool {
    let held = keystroke.modifiers;
    match keystroke.key.as_str() {
        "menu" => !held.modified(),
        "f10" => held == gpui::Modifiers::shift(),
        "enter" => cfg!(target_os = "macos") && held == gpui::Modifiers::control(),
        _ => false,
    }
}

/// One menu row: the message its label is, its probe slug, and what it runs.
/// Every row that is built is live — see the module docs on why nothing is
/// greyed.
struct Item {
    slug: &'static str,
    label: fn(&App) -> SharedString,
    action: ItemAction,
}

#[derive(Copy, Clone)]
enum ItemAction {
    Command(EditorCommand),
    Quote,
    QuoteInReply,
    QuoteElsewhere,
    QuotedBy,
}

/// The menu's width — wide enough for "Quote in Reply" at the UI size, narrow
/// enough to read as a menu rather than a panel.
const MENU_WIDTH: Pixels = px(184.);

impl SpaceView {
    /// Open the context menu over `editor` at `position`. Called from every
    /// editor's `on_context_menu` prop.
    ///
    /// **Deferred by one turn, and it has to be.** The editor invokes the
    /// callback from *inside* its own `update` (the right-mouse-down handler,
    /// where it has just placed the caret), so resolving the selection here
    /// would re-enter that entity and panic. By the time the deferred body
    /// runs the update has completed and the caret it placed is readable —
    /// which is also what makes the quotable-selection re-resolve honest.
    pub(crate) fn open_context_menu(
        &mut self,
        position: Point<Pixels>,
        editor: Entity<MarkdownEditorState>,
        target: ContextTarget,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        let this = cx.entity();
        window.defer(cx, move |window, cx| {
            this.update(cx, |this, cx| {
                this.open_context_menu_now(position, editor, target, false, window, cx)
            });
        });
    }

    fn open_context_menu_now(
        &mut self,
        position: Point<Pixels>,
        editor: Entity<MarkdownEditorState>,
        target: ContextTarget,
        by_keyboard: bool,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        // Any other transient popover yields to it (one open thing at a time),
        // and has given the keyboard back before anything asks who has it.
        self.close_band_menu(window, cx);
        self.close_highlight_picker(window, cx);
        // A menu opened over a standing one hands back to what the first did.
        let previous = match self.context_menu.take() {
            Some(open) => open.previous,
            None => window.focused(cx),
        };

        // Ask the editor itself what each command could do — never re-derive
        // the conditions here, or the menu will one day offer a verb the
        // editor declines (which is exactly what an unconditional Paste row
        // did against an empty clipboard).
        let can = |command| editor.read(cx).can_perform(command, cx);
        let (can_cut, can_copy, can_paste) = (
            can(EditorCommand::Cut),
            can(EditorCommand::Copy),
            can(EditorCommand::Paste),
        );
        // Re-resolve the post's quotable selection *now*: the editor just
        // moved the caret and its `SelectionChanged` has not been delivered
        // yet, so `post_selection` is a frame behind.
        let quotable = match &target {
            ContextTarget::Post {
                node_id: Some(node_id),
            } => {
                self.note_body_selection(node_id, cx);
                self.post_selection.is_some()
            }
            _ => false,
        };
        let quoted = match &target {
            ContextTarget::Post {
                node_id: Some(node_id),
            } => !self.highlights_of(node_id, cx).is_empty(),
            _ => false,
        };

        // On a phone a press leaves the editor the keyboard: taking it would put
        // the on-screen one away.
        let focus = cx.focus_handle();
        if by_keyboard || !self.mobile {
            window.focus(&focus, cx);
        }
        self.context_menu = Some(PostContextMenu {
            position,
            editor,
            target,
            can_cut,
            can_copy,
            can_paste,
            quotable,
            quoted,
            may_act: self.viewer_may_act(cx),
            focus,
            previous,
            cursor: by_keyboard.then_some(0),
        });
        cx.notify();
    }

    /// Open the menu without a pointer, over whichever of the space's editors
    /// has the keyboard, or else the post that does. Returns whether there was
    /// one; a menu already open stays as it is.
    pub(crate) fn open_context_menu_from_keyboard(
        &mut self,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> bool {
        if self.context_menu.is_some() {
            return true;
        }
        if self.transient_overlay_open(window, cx) {
            return false;
        }
        let focused = |e: &Entity<MarkdownEditorState>| e.read(cx).focus_handle.is_focused(window);
        if let Some(draft) = self.drafts.iter().find(|d| focused(&d.editor)) {
            let editor = draft.editor.clone();
            self.open_context_menu_at_caret(editor, ContextTarget::Editable, window, cx);
            return true;
        }
        if let Some(editor) = self.streaming_bodies.values().find(|e| focused(e)) {
            let editor = editor.clone();
            let target = ContextTarget::Post { node_id: None };
            self.open_context_menu_at_caret(editor, target, window, cx);
            return true;
        }
        let post = self
            .bodies
            .iter()
            .find(|(_, e)| focused(e))
            .map(|(id, _)| id.clone())
            .or_else(|| self.tree_focus.as_ref().map(|f| f.node_id.clone()));
        post.is_some_and(|id| self.open_context_menu_on_post(&id, window, cx))
    }

    /// Open the menu over post `node_id`: the editing set while it is being
    /// edited, the reading set otherwise. Returns whether the post is here.
    pub(crate) fn open_context_menu_on_post(
        &mut self,
        node_id: &SharedString,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> bool {
        let Some(editor) = self.bodies.get(node_id).cloned() else {
            return false;
        };
        let target = if self.composing_edit().is_some_and(|e| &e.node_id == node_id) {
            ContextTarget::Editable
        } else {
            ContextTarget::Post {
                node_id: Some(node_id.clone()),
            }
        };
        self.open_context_menu_at_caret(editor, target, window, cx);
        true
    }

    fn open_context_menu_at_caret(
        &mut self,
        editor: Entity<MarkdownEditorState>,
        target: ContextTarget,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        // The menu is clamped into the window when it is drawn, so a caret that
        // is scrolled away still puts it on the page.
        let at = editor.read(cx).caret_menu_anchor().unwrap_or_default();
        self.open_context_menu_now(at, editor, target, true, window, cx);
    }

    /// Whether an open menu should absorb this Escape — the one question every
    /// **inner** Escape handler asks before acting on its own behalf (the
    /// composer deactivating a draft, an inline Edit session cancelling).
    ///
    /// Key dispatch bubbles inner→outer, so those handlers all run *before*
    /// the view root's. Closing the menu is therefore the root's job alone
    /// (`SpaceView::render`); an inner handler only yields. That split is what
    /// keeps "an open menu absorbs the first Escape" a single rule with a
    /// single owner: a handler that forgets to *close* is harmless, where a
    /// handler that forgets to *yield* silently cancels an unsaved edit on the
    /// same press that dismissed the menu.
    pub(crate) fn context_menu_absorbs_escape(&self) -> bool {
        self.context_menu.is_some()
    }

    /// Close the menu if one is open, handing the keyboard back. Returns whether
    /// anything closed.
    pub(crate) fn close_context_menu(
        &mut self,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> bool {
        let Some(menu) = self.context_menu.take() else {
            return false;
        };
        self.return_menu_focus(&menu, window, cx);
        cx.notify();
        true
    }

    /// Give the keyboard back to what had it — only if the menu still does, so
    /// a press that closed the menu by landing elsewhere keeps what it took.
    ///
    /// A keyboard level inside the conversation is left to
    /// [`SpaceView::sync_tree_focus`], which returns to the post or verb it was
    /// on: `previous` is then the body the right-click landed in.
    fn return_menu_focus(
        &self,
        menu: &PostContextMenu,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        if self.tree_focus.is_none()
            && menu.focus.is_focused(window)
            && let Some(previous) = &menu.previous
        {
            window.focus(previous, cx);
        }
    }

    /// The open menu's keys: ↑/↓ and Home/End move the cursor, wrapping, and
    /// Enter or Space runs the row under it. Returns whether it took the press.
    /// Escape is the view root's.
    fn handle_context_menu_key(
        &mut self,
        ev: &gpui::KeyDownEvent,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> bool {
        let Some(menu) = self.context_menu.as_mut() else {
            return false;
        };
        if ev.keystroke.modifiers.modified() {
            return false;
        }
        let items = Self::context_menu_items(menu);
        let Some(last) = items.len().checked_sub(1) else {
            return false;
        };
        menu.cursor = Some(match (ev.keystroke.key.as_str(), menu.cursor) {
            ("down", None) | ("home", _) => 0,
            ("up", None) | ("end", _) => last,
            ("down", Some(i)) => (i + 1) % (last + 1),
            ("up", Some(i)) => i.checked_sub(1).unwrap_or(last),
            ("enter" | "space", Some(i)) => {
                let action = items[i.min(last)].action;
                self.run_context_item(action, window, cx);
                return true;
            }
            _ => return false,
        });
        cx.notify();
        true
    }

    /// The rows the open menu offers, in order.
    fn context_menu_items(menu: &PostContextMenu) -> Vec<Item> {
        let mut items = Vec::new();
        match menu.target {
            ContextTarget::Editable => {
                if menu.can_cut {
                    items.push(Item {
                        slug: "cut",
                        label: msg::chat_menu_cut,
                        action: ItemAction::Command(EditorCommand::Cut),
                    });
                }
                if menu.can_copy {
                    items.push(Item {
                        slug: "copy",
                        label: msg::chat_menu_copy,
                        action: ItemAction::Command(EditorCommand::Copy),
                    });
                }
                if menu.can_paste {
                    items.push(Item {
                        slug: "paste",
                        label: msg::chat_menu_paste,
                        action: ItemAction::Command(EditorCommand::Paste),
                    });
                }
                items.push(Item {
                    slug: "select-all",
                    label: msg::chat_menu_select_all,
                    action: ItemAction::Command(EditorCommand::SelectAll),
                });
            }
            ContextTarget::Post { .. } => {
                // Cut and Paste never appear here: `can_perform` refuses both
                // on a read-only editor, so they are structurally impossible
                // rather than merely omitted.
                if menu.can_copy {
                    items.push(Item {
                        slug: "copy",
                        label: msg::chat_menu_copy,
                        action: ItemAction::Command(EditorCommand::Copy),
                    });
                }
                if menu.quotable {
                    // **Where the draft lands decides who may ask for it.**
                    // These two open one *here*, so a reader who may not act
                    // in this conversation is not offered them — the window
                    // must not invite composition it cannot accept.
                    if menu.may_act {
                        items.push(Item {
                            slug: "quote",
                            label: msg::chat_menu_quote,
                            action: ItemAction::Quote,
                        });
                        items.push(Item {
                            slug: "quote-in-reply",
                            label: msg::chat_menu_quote_reply,
                            action: ItemAction::QuoteInReply,
                        });
                    }
                    // Quoting *elsewhere* stays: the draft lands in whichever
                    // conversation the reader picks, which is very likely one
                    // they take part in, and the passage is theirs to quote
                    // because they can read it. Refusing it here would deny a
                    // legitimate act on account of where they happened to be
                    // reading; the destination's own gate answers for the
                    // destination.
                    items.push(Item {
                        slug: "quote-elsewhere",
                        label: msg::chat_menu_quote_elsewhere,
                        action: ItemAction::QuoteElsewhere,
                    });
                }
                if menu.quoted {
                    items.push(Item {
                        slug: "quoted-by",
                        label: msg::chat_menu_quoted_by,
                        action: ItemAction::QuotedBy,
                    });
                }
                items.push(Item {
                    slug: "select-all",
                    label: msg::chat_menu_select_all,
                    action: ItemAction::Command(EditorCommand::SelectAll),
                });
            }
        }
        items
    }

    /// Run a chosen row and close the menu.
    fn run_context_item(
        &mut self,
        action: ItemAction,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        let Some(menu) = self.context_menu.take() else {
            return;
        };
        // Before the verb runs: a quote moves the keyboard to the draft it
        // lands in, and that has to be the last word.
        self.return_menu_focus(&menu, window, cx);
        match action {
            ItemAction::Command(command) => {
                menu.editor
                    .update(cx, |e, cx| e.perform(command, window, cx));
            }
            ItemAction::Quote => self.quote(&crate::actions::Quote, window, cx),
            ItemAction::QuoteInReply => {
                self.quote_in_reply(&crate::actions::QuoteInReply, window, cx)
            }
            ItemAction::QuoteElsewhere => {
                self.quote_elsewhere(&crate::actions::QuoteElsewhere, window, cx)
            }
            ItemAction::QuotedBy => {
                if let ContextTarget::Post {
                    node_id: Some(node_id),
                } = &menu.target
                {
                    // A menu worked with the pointer alone has no cursor.
                    let by_keyboard = menu.cursor.is_some();
                    self.open_quoted_by(node_id, by_keyboard, window, cx);
                }
            }
        }
        cx.notify();
    }

    /// Test seam: open the read-only menu over post `node_id` without
    /// synthesizing a pointer press (the probe suite renders headlessly).
    #[doc(hidden)]
    pub fn open_context_menu_for_test(
        &mut self,
        node_id: &str,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        let id = SharedString::from(node_id.to_string());
        let Some(editor) = self.bodies.get(&id).cloned() else {
            return;
        };
        self.open_context_menu_now(
            gpui::point(px(120.), px(160.)),
            editor,
            ContextTarget::Post { node_id: Some(id) },
            false,
            window,
            cx,
        );
    }

    /// Test seam: the labels the open menu offers, in order (`None` when no
    /// menu is open). The menu builds no dead rows, so this list *is* what the
    /// surface affords.
    #[doc(hidden)]
    pub fn context_menu_items_for_test(&self, cx: &App) -> Option<Vec<String>> {
        self.context_menu.as_ref().map(|menu| {
            Self::context_menu_items(menu)
                .into_iter()
                .map(|i| (i.label)(cx).to_string())
                .collect()
        })
    }

    /// Test seam: activate the open menu's row with probe slug `slug`, exactly
    /// as a click on it would. Returns whether such a row was offered.
    #[doc(hidden)]
    pub fn activate_context_item_for_test(
        &mut self,
        slug: &str,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> bool {
        let Some(action) = self.context_menu.as_ref().and_then(|menu| {
            Self::context_menu_items(menu)
                .into_iter()
                .find(|i| i.slug == slug)
                .map(|i| i.action)
        }) else {
            return false;
        };
        self.run_context_item(action, window, cx);
        true
    }

    /// The popover itself — the picker's quiet register (a bordered `popover`
    /// card of small rows), anchored at the pointer and clamped into the
    /// window so a right-click near an edge still shows every row.
    pub(crate) fn render_context_menu(
        &self,
        window: &Window,
        cx: &Context<Self>,
    ) -> Option<AnyElement> {
        let menu = self.context_menu.as_ref()?;
        let items = Self::context_menu_items(menu);
        if items.is_empty() {
            return None;
        }
        let theme = cx.theme();

        // Row height + the card's own padding, so the clamp knows the size
        // before layout does.
        let height = px(items.len() as f32 * 24.0 + 8.0);
        let size = self.page_size(window);
        let left = menu
            .position
            .x
            .min(size.width - MENU_WIDTH - px(8.))
            .max(px(8.));
        let top = menu
            .position
            .y
            .min(size.height - height - px(8.))
            .max(px(8.));

        let mut col = v_flex()
            .id("space-context-menu")
            .probe(
                "space/context-menu",
                gpui::Role::Menu,
                match menu.target {
                    ContextTarget::Editable => msg::chat_menu_edit(cx),
                    ContextTarget::Post { .. } => msg::chat_menu_post(cx),
                },
            )
            .track_focus(&menu.focus)
            .on_key_down(cx.listener(|this, ev: &gpui::KeyDownEvent, window, cx| {
                if this.handle_context_menu_key(ev, window, cx) {
                    cx.stop_propagation();
                }
            }))
            .contain_mouse(Overlay::Popover)
            .absolute()
            .left(left)
            .top(top)
            .w(MENU_WIDTH)
            .p_1()
            .gap_0p5()
            .rounded_md()
            .border_1()
            .border_color(theme.border)
            .bg(theme.popover)
            .on_mouse_down_out(cx.listener(|this, _, window, cx| {
                this.close_context_menu(window, cx);
            }));

        for (i, item) in items.into_iter().enumerate() {
            let action = item.action;
            let label = (item.label)(cx);
            let on_cursor = menu.cursor == Some(i);
            col = col.child(
                div()
                    .id(SharedString::from(format!(
                        "space-context-menu-{}",
                        item.slug
                    )))
                    // The menu holds the keyboard and moves a cursor over its
                    // rows, so a row is a managed descendant, not a tab stop.
                    .probe_delegating(
                        format!("space/context-menu/{}", item.slug),
                        gpui::Role::MenuItem,
                        label.clone(),
                    )
                    .when(on_cursor, |d| {
                        // The hover tint alone is too faint to find by day.
                        d.aria_active_descendant()
                            .bg(theme.muted)
                            .shadow(crate::focus::ring_shadows(crate::focus::ring_colors()))
                    })
                    .w_full()
                    .px_1p5()
                    .py_0p5()
                    .rounded_sm()
                    .text_sm()
                    .text_color(theme.popover_foreground)
                    .cursor_pointer()
                    .hover(|s| s.bg(theme.muted))
                    .on_click(cx.listener(move |this, _, window, cx| {
                        this.run_context_item(action, window, cx);
                    }))
                    .child(label),
            );
        }
        Some(col.into_any_element())
    }
}
