//! Read-only editor invariants — REGRESSION (content-dependent selection
//! failure): a `disabled` editor's selection/navigation events must never
//! rewrite the buffer.
//!
//! The editable pipeline canonicalizes the document on *every* event
//! (`enforce_invariants` — soft-break promotion, list/blockquote
//! normalization), including a bare `SetSelection` from a mouse click. Model
//! output routinely contains the non-canonical shapes (a markdown table's
//! `\n`-separated pipe rows, a heading tightly followed by its paragraph, a
//! paragraph directly followed by a blockquote), so a click on such a
//! read-only post rewrote the buffer away from the host's source of truth. In
//! the space view that divergence made `sync_bodies` re-seed the editor every
//! frame, resetting the selection to `Cursor(0)` — pointer selection on the
//! affected posts was impossible, while the autoscroll path (which re-extends
//! after each reset, later in the same render) appeared to work. The fix:
//! `dispatch` routes a disabled editor through `update::update_readonly`,
//! which applies selection events verbatim and refuses buffer mutations.

use gpui::{
    AppContext, Entity, Modifiers, MouseButton, MouseDownEvent, MouseMoveEvent, MouseUpEvent,
    TestAppContext, VisualTestContext, point, px, size,
};
use gpui_component::Root;
use gpui_markdown_editor::{
    EditorEvent, EditorState, EmbedMap, MarkdownEditor, MarkdownEditorState, Selection,
};

fn update(state: EditorState, event: EditorEvent) -> EditorState {
    gpui_markdown_editor::update::update(state, event, &EmbedMap::default())
}

fn update_readonly(state: EditorState, event: EditorEvent) -> EditorState {
    gpui_markdown_editor::update::update_readonly(state, event, &EmbedMap::default())
}

/// Markdown a model plausibly produces that the editable pipeline would
/// rewrite on the very first event: a table (lone `\n` between pipe rows), a
/// heading tightly followed by its paragraph, and a paragraph directly
/// followed by a blockquote.
const NON_CANONICAL: &str = "### heading\nbody text directly under the heading\n\n\
    **Note:**\n> a quoted line right after a paragraph\n\n\
    | left | right |\n| --- | --- |\n| cell one | cell two |";

/// Host view rendering the editor `disabled` (the read-only post surface),
/// optionally narrowed to one **fragment** of the document.
struct ReadonlyHarness {
    state: Entity<MarkdownEditorState>,
    fragment: Option<std::ops::Range<usize>>,
}

impl gpui::Render for ReadonlyHarness {
    fn render(
        &mut self,
        _: &mut gpui::Window,
        _: &mut gpui::Context<Self>,
    ) -> impl gpui::IntoElement {
        let editor = MarkdownEditor::new(&self.state).disabled(true);
        match self.fragment.clone() {
            Some(range) => editor.fragment(range),
            None => editor,
        }
    }
}

fn open_readonly_editor(
    cx: &mut TestAppContext,
    markdown: &str,
) -> (VisualTestContext, Entity<MarkdownEditorState>) {
    open_readonly_fragment(cx, markdown, None)
}

fn open_readonly_fragment(
    cx: &mut TestAppContext,
    markdown: &str,
    fragment: Option<std::ops::Range<usize>>,
) -> (VisualTestContext, Entity<MarkdownEditorState>) {
    let state = EditorState::with_markdown(markdown);
    cx.update(gpui_component::init);
    let mut inner: Option<Entity<MarkdownEditorState>> = None;
    let window = cx.open_window(size(px(700.), px(600.)), |window, cx| {
        let editor = cx.new(|cx| MarkdownEditorState::with_state(state, window, cx));
        inner = Some(editor.clone());
        let harness = cx.new(|_| ReadonlyHarness {
            state: editor.clone(),
            fragment: fragment.clone(),
        });
        Root::new(harness, window, cx)
    });
    let (handle, editor) = (window.into(), inner.expect("editor built"));
    let vcx = VisualTestContext::from_window(handle, cx);
    vcx.run_until_parked();
    (vcx, editor)
}

#[gpui::test]
fn readonly_mouse_selection_sticks_and_never_rewrites_the_buffer(cx: &mut TestAppContext) {
    let (mut vcx, editor) = open_readonly_editor(cx, NON_CANONICAL);

    // Aim the drag from the painted geometry (first laid-out line), so the
    // test doesn't hardcode font metrics.
    let (x, y, h) = editor
        .read_with(&vcx, |e, _| {
            e.debug_line_geometry()
                .first()
                .and_then(|(_, lines)| lines.first().copied())
        })
        .expect("a painted first line");
    let start = point(px(x + 30.0), px(y + h.min(24.0) / 2.0));
    let end = point(px(x + 180.0), px(y + h.min(24.0) / 2.0));

    vcx.simulate_event(MouseDownEvent {
        button: MouseButton::Left,
        position: start,
        modifiers: Modifiers::default(),
        click_count: 1,
        first_mouse: false,
    });
    vcx.simulate_event(MouseMoveEvent {
        position: end,
        pressed_button: Some(MouseButton::Left),
        modifiers: Modifiers::default(),
    });
    vcx.simulate_event(MouseUpEvent {
        button: MouseButton::Left,
        position: end,
        modifiers: Modifiers::default(),
        click_count: 1,
    });
    vcx.run_until_parked();

    editor.read_with(&vcx, |e, _| {
        assert_eq!(
            e.value(),
            NON_CANONICAL,
            "a read-only editor's click/drag must not rewrite the buffer"
        );
        let sel = e.selection();
        assert!(
            sel.upper_bound() > sel.lower_bound(),
            "the drag must leave a non-collapsed selection, got {sel:?}"
        );
    });
}

#[gpui::test]
fn readonly_editor_refuses_mutating_events(cx: &mut TestAppContext) {
    let (mut vcx, editor) = open_readonly_editor(cx, NON_CANONICAL);

    // Select something, then push mutating events straight through the
    // dispatch pipeline (belt-and-braces: the element doesn't register these
    // handlers when disabled, but the state must hold the line regardless).
    vcx.update(|_, cx| {
        editor.update(cx, |e, cx| {
            e.begin_selection_for_test(0, 1, false, cx);
            e.extend_selection_for_test(10, cx);
            e.apply_event_for_test(EditorEvent::DeleteBackward, cx);
            e.apply_event_for_test(EditorEvent::InsertText("nope".into()), cx);
        });
    });
    vcx.run_until_parked();

    editor.read_with(&vcx, |e, _| {
        assert_eq!(
            e.value(),
            NON_CANONICAL,
            "mutating events on a read-only editor must be refused"
        );
    });
}

/// A post whose quotes nest thousands deep (a line of `> ` is a level per
/// two bytes) lays out like any other: past the parser's nesting budget
/// the markers read as text, so the walk stays shallow and cheap.
#[gpui::test]
fn a_post_nesting_quotes_thousands_deep_lays_out(cx: &mut TestAppContext) {
    let src = format!("{}deep\n", "> ".repeat(5_000)).repeat(2);
    let (vcx, editor) = open_readonly_editor(cx, &src);
    editor.read_with(&vcx, |e, _| {
        assert_eq!(e.value(), src);
        assert!(!e.debug_line_geometry().is_empty(), "the post laid out");
    });
}

#[test]
fn update_readonly_preserves_the_buffer_where_update_normalizes() {
    // The same SetSelection that makes the editable pipeline canonicalize a
    // soft break leaves the read-only buffer byte-identical. (This used to
    // use a pipe table as the normalized shape; tables are first-class now
    // and survive the editable pipeline too — see
    // `editable_pipeline_no_longer_rewrites_tables` — so the precondition
    // uses a heading tightly followed by its paragraph, which the editable
    // path still promotes.)
    let raw = "### heading\nbody text directly under the heading";
    let state = EditorState {
        markdown: raw.to_string(),
        selection: Selection::Cursor(0),
    };
    let editable = update(
        state.clone(),
        EditorEvent::SetSelection(Selection::Cursor(2)),
    );
    assert_ne!(
        editable.markdown, raw,
        "precondition: the editable pipeline normalizes this shape \
         (otherwise this regression test guards nothing)"
    );

    let readonly = update_readonly(state, EditorEvent::SetSelection(Selection::Cursor(2)));
    assert_eq!(readonly.markdown, raw);
    assert_eq!(readonly.selection, Selection::Cursor(2));
}

#[test]
fn editable_pipeline_no_longer_rewrites_tables() {
    // The flip side of the regression above: a table's `\n`-separated pipe
    // rows are *first-class structure* now, sacred in the editable pipeline
    // too — a bare SetSelection (or any other event) must leave a canonical
    // table byte-identical instead of promoting its row separators to
    // paragraph breaks.
    let raw = "| a | b |\n| --- | --- |\n| c | d |\n";
    let state = EditorState {
        markdown: raw.to_string(),
        selection: Selection::Cursor(0),
    };
    let editable = update(
        state.clone(),
        EditorEvent::SetSelection(Selection::Cursor(2)),
    );
    assert_eq!(
        editable.markdown, raw,
        "the editable canonicalizer must preserve a canonical table"
    );
}

#[test]
fn update_readonly_refuses_document_mutations_wholesale() {
    let raw = "some plain text";
    let state = EditorState {
        markdown: raw.to_string(),
        selection: Selection::Range { anchor: 0, head: 4 },
    };
    let next = update_readonly(state, EditorEvent::DeleteBackward);
    assert_eq!(next.markdown, raw);
    assert_eq!(next.selection, Selection::Range { anchor: 0, head: 4 });
}

/// A block that scrolls horizontally instead of wrapping can hide a source
/// offset off to one side, however well its *row* has been revealed — the case
/// a host's find bar meets when a match lands past the right edge of a wide
/// fenced block. The reveal seam is the horizontal twin of
/// `content_y_for_offset`, and it moves the band only when it has to.
#[gpui::test]
fn a_wide_code_block_reveals_an_offset_outside_its_clip(cx: &mut TestAppContext) {
    // One code row far wider than the 700px window, with the word to find at
    // the far end of it.
    let filler = "abcdefghij ".repeat(30);
    let markdown = format!("```\n{filler}kestrel\n```");
    let far = markdown
        .find("kestrel")
        .expect("the token is in the source");
    let near = markdown
        .find("abcdefghij")
        .expect("the opening is in the source");

    let (mut vcx, editor) = open_readonly_editor(cx, &markdown);
    assert_eq!(
        editor.read_with(&vcx, |e, _| e.horizontal_scroll_for_test(0)),
        0.0,
        "the block starts unscrolled"
    );

    // An offset already inside the band moves nothing — the reader's own
    // horizontal scroll is not something a reveal may tidy up.
    let moved = editor.update(&mut vcx, |e, cx| {
        e.reveal_range_horizontally(&(near..near + 3), cx)
    });
    assert!(!moved, "an offset in plain view is already revealed");
    assert_eq!(
        editor.read_with(&vcx, |e, _| e.horizontal_scroll_for_test(0)),
        0.0,
        "…and the band did not move for it"
    );

    // One beyond the clip brings the band to it.
    let moved = editor.update(&mut vcx, |e, cx| {
        e.reveal_range_horizontally(&(far..far + 7), cx)
    });
    assert!(moved, "the offset past the right edge needed revealing");
    let scrolled = editor.read_with(&vcx, |e, _| e.horizontal_scroll_for_test(0));
    assert!(
        scrolled > 0.0,
        "the block scrolled to reach it (offset {scrolled})"
    );

    // Its own postcondition: having revealed it, the seam has nothing left to
    // do for that offset.
    vcx.run_until_parked();
    let again = editor.update(&mut vcx, |e, cx| {
        e.reveal_range_horizontally(&(far..far + 7), cx)
    });
    assert!(!again, "the revealed offset is now inside the band");
    assert_eq!(
        editor.read_with(&vcx, |e, _| e.horizontal_scroll_for_test(0)),
        scrolled,
        "…and nothing moved again"
    );
}

/// The scroll belongs to the block, wherever the document's other blocks put
/// it, and not to whichever block comes to stand in its place.
#[gpui::test]
fn a_blocks_horizontal_scroll_goes_where_the_block_goes(cx: &mut TestAppContext) {
    let code = |word: &str| format!("```\n{}{word}\n```", "abcdefghij ".repeat(30));
    let (first, second) = (code("kestrel"), code("merlin"));
    let markdown = format!("{first}\n\n{second}");
    let (mut vcx, editor) = open_readonly_editor(cx, &markdown);
    let at = markdown.find("merlin").unwrap();
    editor.update(&mut vcx, |e, cx| {
        assert!(e.reveal_range_horizontally(&(at..at + 6), cx));
    });
    vcx.run_until_parked();
    let start = markdown.rfind("```\nabc").unwrap();
    let scrolled = editor.read_with(&vcx, |e, _| e.horizontal_scroll_for_test(start));
    assert!(scrolled > 0.0);

    // A paragraph goes in above both.
    let with_intro = format!("An introduction.\n\n{markdown}");
    editor.update(&mut vcx, |e, cx| e.set_value(with_intro.clone(), cx));
    vcx.run_until_parked();
    let intro = with_intro.len() - markdown.len();
    editor.read_with(&vcx, |e, _| {
        assert_eq!(e.horizontal_scroll_for_test(intro + start), scrolled);
        assert_eq!(e.horizontal_scroll_for_test(intro), 0.0);
    });

    // The first block goes, and the second takes its place.
    editor.update(&mut vcx, |e, cx| e.set_value(second.clone(), cx));
    vcx.run_until_parked();
    editor.read_with(&vcx, |e, _| {
        assert_eq!(e.horizontal_scroll_for_test(0), scrolled);
    });

    // The scrolled block goes, and the first is where it always was.
    editor.update(&mut vcx, |e, cx| e.set_value(markdown.clone(), cx));
    vcx.run_until_parked();
    editor.update(&mut vcx, |e, cx| e.set_value(first.clone(), cx));
    vcx.run_until_parked();
    editor.read_with(&vcx, |e, _| {
        assert_eq!(e.horizontal_scroll_for_test(0), 0.0);
    });
}

/// What has to end up inside the clip is the match's **last** glyph. A target
/// computed from the start alone parks the first character at the clip edge and
/// leaves the rest running off the far side — and then reports it revealed.
#[gpui::test]
fn a_wide_code_block_reveals_the_whole_match_not_its_first_glyph(cx: &mut TestAppContext) {
    let filler = "abcdefghij ".repeat(30);
    let markdown = format!("```\n{filler}kestrel and a longer tail\n```");
    let far = markdown
        .find("kestrel")
        .expect("the token is in the source");

    // Two editors over one document, revealed from the same start offset: one
    // a short span, one running further right. Revealing only the start would
    // scroll both identically.
    let (mut short_cx, short) = open_readonly_editor(cx, &markdown);
    let moved = short.update(&mut short_cx, |e, cx| {
        e.reveal_range_horizontally(&(far..far + 7), cx)
    });
    assert!(moved, "the short span was outside the clip");
    let short_scroll = short.read_with(&short_cx, |e, _| e.horizontal_scroll_for_test(0));

    let (mut long_cx, long) = open_readonly_editor(cx, &markdown);
    let moved = long.update(&mut long_cx, |e, cx| {
        e.reveal_range_horizontally(&(far..far + 25), cx)
    });
    assert!(moved, "the long span was outside the clip too");
    let long_scroll = long.read_with(&long_cx, |e, _| e.horizontal_scroll_for_test(0));

    assert!(
        long_scroll > short_scroll,
        "a span reaching further right has to scroll further \
         (short {short_scroll}, long {long_scroll})"
    );
}

/// Row ranges are end-inclusive, so an offset where one row ends and the next
/// begins is claimed by both. The vertical seam resolves that downstream — the
/// row a reader would say the offset is on — and the horizontal one has to give
/// the same answer, or the two seams reveal a match into different rows.
#[gpui::test]
fn a_match_at_a_row_boundary_is_revealed_on_the_row_it_starts(cx: &mut TestAppContext) {
    // A very wide first row, then a short second row whose first token is the
    // match. Resolved upstream the offset is the *end* of the wide row, far off
    // to the right, and the block scrolls; resolved downstream it is the start
    // of the short row, already in view, and nothing moves.
    let wide = "abcdefghij ".repeat(40);
    let markdown = format!("```\n{wide}\nkestrel\n```");
    let at = markdown
        .find("kestrel")
        .expect("the token is in the source");

    let (mut vcx, editor) = open_readonly_editor(cx, &markdown);
    let moved = editor.update(&mut vcx, |e, cx| {
        e.reveal_range_horizontally(&(at..at + 7), cx)
    });
    assert!(
        !moved,
        "the match begins its own row at the content edge — it is already in view"
    );
    assert_eq!(
        editor.read_with(&vcx, |e, _| e.horizontal_scroll_for_test(0)),
        0.0,
        "…so the block never scrolled to the previous row's far end"
    );
}

/// A block that wraps has no horizontal viewport to speak of, so the seam
/// answers for it without arithmetic — which is what keeps every ordinary
/// paragraph out of the reveal path entirely.
#[gpui::test]
fn a_wrapping_paragraph_has_no_horizontal_reveal(cx: &mut TestAppContext) {
    let markdown = "a plain paragraph ".repeat(40);
    let far = markdown.len() - 10;
    let (mut vcx, editor) = open_readonly_editor(cx, &markdown);

    let moved = editor.update(&mut vcx, |e, cx| {
        e.reveal_range_horizontally(&(far..far + 7), cx)
    });
    assert!(!moved, "a wrapping block never scrolls sideways");
}

/// A **fragment** lays out only the blocks intersecting its range, and each one
/// keeps the chrome its container chain earns — which is the whole reason a
/// host filters the document's own render rather than re-parsing the block on
/// its own. The standalone path has no source ranges at all, so a fragment
/// through it takes no highlight quads; here the offsets are still the
/// document's, which is what a highlight and a per-offset geometry need.
#[gpui::test]
fn a_fragment_lays_out_only_its_blocks_and_keeps_their_containers(cx: &mut TestAppContext) {
    let markdown = "an opening paragraph\n\n\
        - a list item\n\n  > a quote inside the item\n\n\
        a closing paragraph";
    let quote = markdown
        .find("a quote inside the item")
        .expect("the passage is in the source");

    // The whole document first: every block is laid out, and the nested one
    // sits indented under the two containers above it.
    let (vcx, editor) = open_readonly_editor(cx, markdown);
    let whole = editor.read_with(&vcx, |e, _| e.debug_line_source_geometry());
    assert!(
        whole.len() >= 4,
        "the document lays out every block ({} lines)",
        whole.len()
    );
    let nested_x = whole
        .iter()
        .find(|(start, end, ..)| *start <= quote && *end >= quote)
        .map(|(_, _, x, ..)| *x)
        .unwrap_or_else(|| panic!("the nested paragraph is laid out: {whole:?}"));
    let opening_x = whole
        .first()
        .map(|(_, _, x, ..)| *x)
        .expect("the opening paragraph is laid out");
    assert!(
        nested_x > opening_x,
        "precondition: the container chain indents it ({nested_x} vs {opening_x})"
    );
    drop(vcx);

    // Now the same document narrowed to that one block. It is the only thing
    // laid out — and it is laid out at the same indent, because the block still
    // carries its own container chain.
    let (vcx, editor) = open_readonly_fragment(cx, markdown, Some(quote..quote + 4));
    let fragment = editor.read_with(&vcx, |e, _| e.debug_line_source_geometry());
    assert_eq!(
        fragment.len(),
        1,
        "only the block the range names is laid out ({fragment:?})"
    );
    let (start, end, x, ..) = fragment[0];
    assert!(
        start <= quote && end >= quote,
        "…and it is the block that holds the passage ({start}..{end})"
    );
    assert_eq!(
        x, nested_x,
        "…still inside its blockquote inside its list item"
    );
    // The offsets are the *document's*, which is what makes a highlight over a
    // source range land — the property the standalone render path loses.
    assert!(
        start > 0,
        "the fragment's own line still addresses the whole document ({start})"
    );
}

/// **The painted range is the whole document as far as this surface claims.**
/// Filtering the layout alone left the *selection* addressing everything: Select
/// All selected `0..markdown.len()`, so a Copy from a result card put every
/// unpainted block of the post on the clipboard, and a shift-navigation or a
/// drag past the fragment's edge reached text the reader cannot see.
#[gpui::test]
fn a_fragment_selects_only_what_it_paints(cx: &mut TestAppContext) {
    let markdown = "an opening paragraph\n\n\
        the middle one, which is the fragment\n\n\
        a closing paragraph";
    let middle = markdown
        .find("the middle one")
        .expect("the passage is in the source");
    let fragment = middle..middle + "the middle one, which is the fragment".len();

    let (mut vcx, editor) = open_readonly_fragment(cx, markdown, Some(fragment.clone()));

    // Select All, the command the context menu and ⌘A both reach.
    vcx.update(|window, cx| {
        editor.update(cx, |e, cx| {
            e.perform(gpui_markdown_editor::EditorCommand::SelectAll, window, cx)
        });
    });
    let selected = editor.read_with(&vcx, |e, _| e.selection().selection_range());
    assert_eq!(
        selected, fragment,
        "Select All selects the fragment, not the document behind it"
    );
    assert_eq!(
        &markdown[selected.clone()],
        "the middle one, which is the fragment",
        "…so a copy carries exactly what the card paints"
    );

    // And a caret sent to the document's end — the event a document-end
    // navigation, a shift-extension or a drag past the last painted line all
    // arrive as — stops at the fragment's own end rather than in text this
    // surface never drew.
    vcx.update(|_, cx| {
        editor.update(cx, |e, cx| e.append_at_end("", cx));
    });
    assert_eq!(
        editor.read_with(&vcx, |e, _| e.selection().head()),
        fragment.end,
        "the document's end is the fragment's end"
    );
}

/// A paragraph wrapped in its source reads as one paragraph, as the website
/// joins it: one laid-out line, its rows wherever the width breaks them, a
/// space where the source broke, and a hard break still a break.
#[gpui::test]
fn a_soft_wrapped_paragraph_reads_as_one_line(cx: &mut TestAppContext) {
    let markdown = "first half of a sentence \n   and its second half\n\n\
        > quoted first half\n> quoted second half\n\n\
        a hard  \nbreak";
    let (vcx, editor) = open_readonly_editor(cx, markdown);
    let lines = editor.read_with(&vcx, |e, _| e.debug_line_source_geometry());
    let line_of = |needle: &str| {
        let at = markdown.find(needle).expect("in the source");
        lines
            .iter()
            .position(|(s, en, ..)| *s <= at && at < *en)
            .expect("laid out")
    };
    assert_eq!(line_of("first half"), line_of("its second half"));
    assert_eq!(line_of("quoted first"), line_of("quoted second"));
    assert_ne!(
        line_of("a hard"),
        line_of("break"),
        "a hard break still breaks"
    );
}

/// A task in a loose list (items a blank line apart) is still a task:
/// pulldown reports its marker inside the item's paragraph rather than
/// directly in the item.
#[test]
fn a_loose_task_item_is_a_task() {
    let markdown = "- [ ] one\n\n- [x] two\n";
    let state = EditorState::with_markdown(markdown);
    let tree = gpui_markdown_editor::parse(&state.markdown);
    let tasks: Vec<Option<bool>> = tree[0]
        .children
        .iter()
        .filter_map(|n| match n.kind {
            gpui_markdown_editor::NodeKind::ListItem { task, .. } => Some(task),
            _ => None,
        })
        .collect();
    assert_eq!(tasks, vec![Some(false), Some(true)]);
    // …and its `[ ] ` bytes are the checkbox, not text.
    let spec = gpui_markdown_editor::render::render_readonly(
        &state,
        &tree,
        &EmbedMap::default(),
        gpui_markdown_editor::render::FrontMatter::Show,
    );
    let one = markdown.find("one").unwrap();
    let block = spec
        .blocks
        .iter()
        .find(|b| b.source_range.contains(&one))
        .expect("the item's block");
    let bracket = markdown.find("[ ]").unwrap();
    assert!(block.has_hidden_range(bracket..bracket + 4), "{block:?}");
}

#[gpui::test]
fn a_block_stays_scrolled_as_its_end_moves_and_beside_a_copy(cx: &mut TestAppContext) {
    let wide = format!("```\n{}kestrel\n", "abcdefghij ".repeat(30));
    let open = format!("{wide}abc");
    let (mut vcx, editor) = open_readonly_editor(cx, &open);
    let at = open.find("kestrel").unwrap();
    editor.update(&mut vcx, |e, cx| {
        assert!(e.reveal_range_horizontally(&(at..at + 7), cx));
    });
    vcx.run_until_parked();
    let scrolled = editor.read_with(&vcx, |e, _| e.horizontal_scroll_for_test(0));
    assert!(scrolled > 0.0);

    // The unclosed block grows at its end, and is then cut back past where
    // it used to end.
    let closed = format!("{wide}```");
    for text in [format!("{open}def"), wide.clone(), closed.clone()] {
        editor.update(&mut vcx, |e, cx| e.set_value(text.clone(), cx));
        vcx.run_until_parked();
        let now = editor.read_with(&vcx, |e, _| e.horizontal_scroll_for_test(0));
        assert_eq!(now, scrolled, "after {:?}", &text[wide.len()..]);
    }

    editor.update(&mut vcx, |e, cx| {
        e.set_value(format!("{closed}\n\n{closed}"), cx)
    });
    vcx.run_until_parked();
    editor.read_with(&vcx, |e, _| {
        assert_eq!(e.horizontal_scroll_for_test(0), scrolled);
        assert_eq!(e.horizontal_scroll_for_test(closed.len() + 2), 0.0);
    });
}
