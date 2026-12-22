//! Pure state transitions: `update(state, event) -> state`.
//!
//! # Invariants the buffer always satisfies
//!
//! Every state we produce passes through `enforce_invariants` at the end of
//! `update`, so callers don't have to think about these — they just hold:
//!
//! 1. **No soft breaks.** A `\n` in the middle of content is *always* part
//!    of a paragraph break (`\n\n+` run), a hard line break (`  \n` /
//!    `\\\n`), or sits at the document edge (leading / trailing). A lone
//!    mid-content `\n` would render as a space in CommonMark and as a line
//!    break in the editor — that ambiguity breaks pixel fidelity with the
//!    chat transcript renderer, so it's not allowed to exist. If any code
//!    path produces one (typed text, paste, deletion that leaves one
//!    behind), `enforce_invariants` rewrites it into `\n\n`.
//!
//! 2. **Selection offsets sit on UTF-8 char boundaries.** `set_selection`
//!    and `move_` both snap; promotion only inserts ASCII `\n` so it
//!    can't break this.
//!
//! 3. **No cursor inside a structural `\n\n` pair.** The interior byte of
//!    a paragraph-break / empty-paragraph pair is unreachable visually
//!    (the pair renders as one row, not two) and typing there would split
//!    the pair into a stray odd-length run. After every transition,
//!    `avoid_forbidden_positions` snaps any cursor or selection endpoint
//!    that lands on the interior of a structural pair *away* from the
//!    pre-event position: forward if the cursor moved forward (or didn't
//!    move), backward if it moved back. So Right at the end of `p1` in
//!    `p1\n\np2` skips from byte 2 straight to 4 (start of p2), and Left
//!    from byte 4 jumps back to 2. Hard-break `\n`s are exempt — they're
//!    in-paragraph content, not part of a structural pair.
//!
//! # Pairs model
//!
//! The buffer treats `\n\n` as the atomic structural unit. Each Enter
//! inserts exactly `\n\n`; each empty paragraph is rendered from a pair
//! of `\n`s; smart-delete removes pairs. With this discipline the source
//! always carries an even count of `\n`s in any structural run, and the
//! "typing on a trailing empty loses a row" asymmetry disappears for
//! free: typing X at the end of `p1\n\n\n\n` (2 trailing empties)
//! produces `p1\n\n\n\nX`, which the renderer reads as paragraph break +
//! 1 empty + X — same row count as before typing.
//!
//! Hard breaks (`  \n`, `\\\n`) are exempt from the pairs discipline —
//! they're a deliberate single `\n` in mid-paragraph.
//!
//! # Implication for editing actions
//!
//! Most actions don't have to know about either invariant — they just
//! produce whatever markdown they think makes sense, and the post-pass
//! cleans up soft breaks. The only special case is `delete_backward` /
//! `delete_forward`: a generic "delete one byte" at a paragraph break
//! would leave a soft break that the post-pass would immediately
//! re-promote, so the keypress would feel like a no-op. Both handlers
//! detect "I'm in a `\n` run" and delete a *pair* (collapsing the break
//! to merge paragraphs, or removing one empty paragraph from a longer
//! run).

use unicode_segmentation::UnicodeSegmentation;

use crate::analysis::{
    self, RangeIndex, count_line_markers, is_soft_break, line_depth_ending_at, pair_at_end,
    pair_at_start,
};
use crate::event::EditorEvent;
use crate::state::{EditorState, Selection};
use crate::table;

pub fn update(state: EditorState, event: EditorEvent) -> EditorState {
    update_guarded(state, event, &mut TableGuard::default())
}

/// Session-scoped recoverability state for a table broken mid-edit:
/// the byte range of the block that **was a parser-confirmed table
/// until an edit broke it**, carried forward by the editor entity
/// across events. While the guard holds (and while the caret stays
/// engaged with that block), the canonicalizer's soft-break promotion
/// leaves the block's internal newlines alone — so a damaged table
/// degrades to one multi-line text block whose lines are preserved,
/// and repairing the shape restores the table in place.
///
/// The authority is always the **real parser**, never a shape
/// heuristic: the guard activates when the pre-event parse had a
/// table at the selection and the post-event parse doesn't (the
/// breaking edit itself is protected by that same pre-event fact,
/// even through the guard-less [`update`] wrapper), persists by
/// block-range overlap while the caret stays in the block, and
/// clears the moment the block parses as a table again — or the
/// caret moves on, after which the block is ordinary text and the
/// documented recovery is undo. Deliberately transient (a document
/// saved broken reloads as ordinary text).
#[derive(Debug, Clone, Default)]
pub struct TableGuard {
    /// The guarded block's range in the *current* buffer (refreshed
    /// from the post-event parse each time the guard persists).
    range: Option<std::ops::Range<usize>>,
}

impl TableGuard {
    pub fn is_active(&self) -> bool {
        self.range.is_some()
    }
}

/// [`update`] with cross-event table-breakage protection — the
/// production dispatch path (the editor entity owns the
/// [`TableGuard`]). The guard-less [`update`] wrapper protects the
/// breaking event itself (that protection derives from the pre-event
/// parse, not the guard) but forgets by the next event; tests that
/// model a whole editing session thread a guard through.
pub fn update_guarded(
    state: EditorState,
    event: EditorEvent,
    guard: &mut TableGuard,
) -> EditorState {
    let prev_anchor = match state.selection {
        Selection::Cursor(p) => p,
        Selection::Range { anchor, .. } => anchor,
    };
    let prev_head = state.selection.head();

    // Was the selection engaged with a parser-confirmed table before
    // this event? (Cheap: `table_context` prefilters on a pipe near
    // the caret before parsing.) This single pre-event fact is what
    // makes the *breaking* edit itself non-destructive.
    let lo = state.selection.lower_bound();
    let hi = state.selection.upper_bound();
    let was_table_pre = table_context(&state.markdown, lo).is_some()
        || (hi != lo && table_context(&state.markdown, hi).is_some());

    let next = apply_event(state, event);
    let next = enforce_invariants_impl(next, was_table_pre || guard.is_active());
    let out = avoid_forbidden_positions(next, prev_anchor, prev_head);
    refresh_table_guard(&out, guard, was_table_pre);
    out
}

/// Post-event guard maintenance. Runs off the **final** buffer +
/// selection:
///
/// * caret in a parsing table → clear (healthy, or repaired);
/// * `was_table_pre` and no table now → the table broke under this
///   very event: guard the caret's enclosing top-level block;
/// * guard active and the caret's block still overlaps the stored
///   range → refresh the range from the fresh parse (block-range
///   overlap, not exact offsets, so the block growing under typing
///   never sheds its guard);
/// * otherwise → clear (the caret moved on; the block is ordinary
///   text from here and undo is the recovery story).
fn refresh_table_guard(state: &EditorState, guard: &mut TableGuard, was_table_pre: bool) {
    if !was_table_pre && !guard.is_active() {
        return; // fast path: nothing to maintain
    }
    let caret = state.selection.head();
    let tree = crate::parser::parse(&state.markdown);
    if table::table_at(&state.markdown, &tree, caret).is_some() {
        guard.range = None;
        return;
    }
    let caret_block = tree
        .iter()
        .find(|n| caret >= n.range.start && caret <= n.range.end)
        .map(|n| n.range.clone());
    let keep = was_table_pre
        || match (&guard.range, &caret_block) {
            (Some(stored), Some(block)) => stored.start < block.end && block.start < stored.end,
            _ => false,
        };
    guard.range = if keep { caret_block } else { None };
}

/// Like [`update`], but for a **read-only** (disabled) editor: selection and
/// navigation events apply, and the buffer is never rewritten. A read-only
/// editor renders the persisted document verbatim, so the canonicalization
/// passes ([`enforce_invariants`] — soft-break promotion, list/blockquote
/// normalization) must not run: they belong to *editing*, and rewriting a
/// document the host owns on a mere click makes the buffer diverge from the
/// host's source of truth. (In the space view that divergence made
/// `sync_bodies` re-seed the editor every frame, resetting the selection to a
/// collapsed cursor — pointer selection on any non-canonical post was
/// impossible, while the autoscroll path re-extended after each reset and so
/// appeared to work. See `space_view`.)
///
/// If a document-mutating event reaches a read-only editor anyway, it is
/// refused wholesale (the state is returned unchanged) rather than half
/// applied.
pub fn update_readonly(state: EditorState, event: EditorEvent) -> EditorState {
    let prev_anchor = match state.selection {
        Selection::Cursor(p) => p,
        Selection::Range { anchor, .. } => anchor,
    };
    let prev_head = state.selection.head();
    let before_markdown = state.markdown.clone();

    let before_selection = state.selection;
    let next = apply_event(state, event);
    if next.markdown != before_markdown {
        // A mutating event on a read-only editor: refuse it wholesale.
        return EditorState {
            markdown: before_markdown,
            selection: before_selection,
            embeds: next.embeds,
        };
    }
    avoid_forbidden_positions(next, prev_anchor, prev_head)
}

/// Apply one [`EditorEvent`] to the state — the shared event match, with no
/// invariant enforcement. Callers layer the appropriate post-passes:
/// [`update`] canonicalizes the buffer, [`update_readonly`] preserves it.
fn apply_event(state: EditorState, event: EditorEvent) -> EditorState {
    match event {
        EditorEvent::InsertText(text) => insert_text(state, &text),
        EditorEvent::Paste { text, internal } => paste(state, &text, internal),
        EditorEvent::PastePlain { text } => plain_paste(state, &text),
        EditorEvent::InsertNewline => insert_newline(state),
        EditorEvent::InsertLineBreak => insert_line_break(state),

        EditorEvent::DeleteBackward => delete_backward(state),
        EditorEvent::DeleteForward => delete_forward(state),
        EditorEvent::ToggleInlineFormat(format) => crate::formatting::toggle(state, format),

        EditorEvent::SetSelection(sel) => set_selection(state, sel),

        EditorEvent::IncreaseListDepth => increase_list_depth(state),
        EditorEvent::DecreaseListDepth => decrease_list_depth(state),

        EditorEvent::MoveLeft => move_(state, Move::Left, false),
        EditorEvent::MoveRight => move_(state, Move::Right, false),
        EditorEvent::MoveUp => move_(state, Move::Up, false),
        EditorEvent::MoveDown => move_(state, Move::Down, false),
        EditorEvent::MoveLineStart => move_(state, Move::LineStart, false),
        EditorEvent::MoveLineEnd => move_(state, Move::LineEnd, false),
        EditorEvent::MoveDocumentStart => move_(state, Move::DocStart, false),
        EditorEvent::MoveDocumentEnd => move_(state, Move::DocEnd, false),
        EditorEvent::MoveWordLeft => move_(state, Move::WordLeft, false),
        EditorEvent::MoveWordRight => move_(state, Move::WordRight, false),

        EditorEvent::ExtendLeft => move_(state, Move::Left, true),
        EditorEvent::ExtendRight => move_(state, Move::Right, true),
        EditorEvent::ExtendUp => move_(state, Move::Up, true),
        EditorEvent::ExtendDown => move_(state, Move::Down, true),
        EditorEvent::ExtendLineStart => move_(state, Move::LineStart, true),
        EditorEvent::ExtendLineEnd => move_(state, Move::LineEnd, true),
        EditorEvent::ExtendDocumentStart => move_(state, Move::DocStart, true),
        EditorEvent::ExtendDocumentEnd => move_(state, Move::DocEnd, true),
        EditorEvent::ExtendWordLeft => move_(state, Move::WordLeft, true),
        EditorEvent::ExtendWordRight => move_(state, Move::WordRight, true),

        EditorEvent::DeleteWordBackward => delete_word_backward(state),
        EditorEvent::DeleteWordForward => delete_word_forward(state),
        EditorEvent::DeleteToLineStart => delete_to_line_start(state),
        EditorEvent::DeleteToLineEnd => delete_to_line_end(state),
    }
}

/// Promote any lone, mid-content `\n` into `\n\n` so the buffer never
/// contains a soft break, normalize every blockquote `>` marker to
/// `> `, canonicalize list source (tight separators, hard-break
/// continuations, marker-width indent on continuation lines), and
/// collapse two consecutive hard breaks into a paragraph break.
/// Idempotent and cheap on already-clean states.
pub fn enforce_invariants(state: EditorState) -> EditorState {
    enforce_invariants_impl(state, false)
}

/// [`enforce_invariants`] with the table-breakage protection flag:
/// when `protect_caret_block` is set (the pre-event parse had a table
/// at the selection, or the entity's [`TableGuard`] is active), the
/// soft-break promotion pass leaves the internal newlines of the
/// caret's enclosing top-level block alone. See [`TableGuard`].
fn enforce_invariants_impl(state: EditorState, protect_caret_block: bool) -> EditorState {
    // Pass order:
    //
    // 1. `collapse_consecutive_hard_breaks` first, because a
    //    user-produced "Shift+Enter Shift+Enter" reaches its
    //    canonical paragraph-break form (`\n\n`) here. The list
    //    normalizer then sees the clean shape, not a paragraph
    //    break to be re-promoted as a hard break.
    //
    // 2. `promote_soft_breaks` *before* `normalize_lists`. A lone
    //    mid-content `\n` at a paragraph→list (or list→paragraph,
    //    or paragraph→paragraph) boundary needs to become `\n\n`
    //    before pulldown's parse will reflect the structural
    //    separation correctly. Running normalize_lists first on
    //    the un-promoted buffer produces a parse where the
    //    boundary block is misclassified (e.g. a list that should
    //    be standalone is folded into the prior paragraph as
    //    lazy continuation), so the list normalizer's per-list
    //    rules — including the split-orphan renumber heuristic —
    //    don't fire on the right structure.
    //
    // 3. `normalize_lists` last among list-affecting passes, on
    //    the canonicalized buffer.
    //
    // 4. `normalize_blockquote_prefixes` is independent and runs
    //    after the others.
    //
    // **Parse-tree cache.** Each pass that needs the parse tree
    // calls `cache.tree(&state.markdown)`; passes that mutate the
    // buffer call `cache.invalidate()` so the next pass parses
    // fresh. Without this cache, the canonical (no-mutation) path
    // re-parses the buffer four times per keystroke, and
    // `promote_soft_breaks`'s per-byte `enclosing_containers_at`
    // call inside fence content can re-parse hundreds of times per
    // keystroke. The cache collapses both to a single parse on the
    // common path.
    let mut cache = ParseCache::new();
    let state = collapse_consecutive_hard_breaks(state); // doesn't parse
    let state = dedupe_orphan_fence_closer(state, &mut cache);
    let state = unify_fence_chain(state, &mut cache);
    let state = promote_soft_breaks(state, &mut cache, protect_caret_block);
    let state = inject_unordered_marker_space(state, &mut cache);
    let state = normalize_lists(state, &mut cache);
    let state = normalize_tables(state, &mut cache);
    normalize_blockquote_prefixes(state, &mut cache)
}

/// Canonicalize every **top-level** table: rows the caret isn't on are
/// rewritten to minimal canonical GFM (`| a | b |` single-space
/// padding, short rows padded with empty cells up to the table's
/// column count, delimiter row regenerated from its alignments at the
/// header's width). The caret's own row is deliberately left alone —
/// rewriting the bytes under an active edit would fight every
/// keystroke (the same cursor-guard discipline as
/// [`inject_unordered_marker_space`] and
/// [`normalize_blockquote_prefixes`]); the row snaps to canonical
/// form on the first event that moves the caret off it. Idempotent
/// and cheap on already-canonical tables. See `crate::table` for the
/// v1 top-level-only gate.
fn normalize_tables(state: EditorState, cache: &mut ParseCache) -> EditorState {
    let edits: Vec<analysis::SourceEdit> = {
        let tree = cache.tree(&state.markdown);
        let head = state.selection.head();
        let mut all = Vec::new();
        for node in tree {
            if let crate::syntax::NodeKind::Table { alignments } = &node.kind {
                let geo =
                    table::geometry_from_range(&state.markdown, node.range.clone(), alignments);
                all.extend(table::normalize_edits(&geo, &state.markdown, head));
            }
        }
        all
    };
    if edits.is_empty() {
        return state;
    }
    cache.invalidate();
    apply_edits(state, &edits)
}

/// Apply a computed [`table::TableEdit`]: splice its source edits and
/// take its explicit post-edit caret / selection (structural table
/// ops know exactly where the caret should land — e.g. the first
/// cell of a freshly-inserted row — which the generic remap can't
/// infer).
fn apply_table_edit(state: EditorState, te: table::TableEdit) -> EditorState {
    let state = apply_edits(state, &te.edits);
    let selection = match te.anchor {
        Some(a) if a != te.cursor => Selection::Range {
            anchor: a,
            head: te.cursor,
        },
        _ => Selection::Cursor(te.cursor),
    };
    EditorState {
        markdown: state.markdown,
        selection,
        embeds: state.embeds,
    }
}

/// The table containing `cursor`, when table editing rules apply
/// (top-level tables only — see `crate::table`).
fn table_context(markdown: &str, cursor: usize) -> Option<table::TableGeometry> {
    // Cheap prefilter: table rules can only apply when the cursor's
    // line (or the one above, for a line-start cursor) carries a
    // pipe. Skips the parse on the vast majority of keystrokes.
    let bytes = markdown.as_bytes();
    let p = cursor.min(markdown.len());
    let line_start = markdown[..p].rfind('\n').map(|i| i + 1).unwrap_or(0);
    let line_end = markdown[p..]
        .find('\n')
        .map(|i| p + i)
        .unwrap_or(markdown.len());
    let prev_line_start = if line_start >= 2 {
        markdown[..line_start - 1]
            .rfind('\n')
            .map(|i| i + 1)
            .unwrap_or(0)
    } else {
        line_start
    };
    if !bytes[prev_line_start..line_end].contains(&b'|') {
        return None;
    }
    let tree = crate::parser::parse(markdown);
    table::table_at(markdown, &tree, cursor)
}

/// Inject a space after a bare unordered list marker (`-`, `+`) when
/// the next byte is non-space, non-newline, and not a repeat of the
/// marker character.
///
/// Rationale: CommonMark requires `<marker><space>` to open a list,
/// but typing `-foo` is a clear list intent that the editor can
/// salvage by injecting the missing space. The repeat-character
/// exception preserves thematic-break candidates (`---`) from being
/// prematurely converted into list items.
///
/// **`*` is deliberately not a trigger.** It is an emphasis
/// delimiter as much as a bullet, and the two are indistinguishable
/// from the prefix this pass sees: `*I` is the live prefix of both
/// `*Italic*` and a would-be `* Italic` bullet, and injection fires
/// on the *second* keystroke — long before a closing `*` could
/// disambiguate, so no lookahead heuristic can rescue it. Emphasis
/// opening a paragraph is far more common than a `*` bullet typed
/// without its space, so `*` keeps its literal bytes; `* ` opens a
/// bullet the ordinary way, and `-`/`+` are unambiguous and keep the
/// injection. (`_` was never a trigger — it isn't a list marker.)
///
/// Cursor guard: skip injection when the cursor would land at the
/// would-be insertion point (the user is mid-typing — either they
/// just typed the marker and are about to continue, or they're
/// editing the gap directly). Without this, every `-` keystroke
/// would race the next keystroke for the cursor's column.
///
/// Scope guards:
///
/// - Lines whose chain has a `ListItem` are skipped — they're
///   continuation / content of an existing item, where `-foo`
///   means literal text rather than a sibling marker.
/// - Lines inside a verbatim region (fenced code or block-level
///   `$$..$$` math) are skipped — verbatim content is literal source.
/// - Lines starting with extra leading whitespace beyond the chain
///   prefix are skipped — pulldown would see them as code-block
///   indent or lazy continuation, not a fresh list opener.
///
/// The pass runs *before* `normalize_lists` so the canonicalization
/// step sees the just-injected space as part of a regular list.
fn inject_unordered_marker_space(state: EditorState, cache: &mut ParseCache) -> EditorState {
    let inserts: Vec<usize> = {
        let bytes = state.markdown.as_bytes();
        let cursor_head = state.selection.head();
        let cursor_anchor = state.selection.anchor();
        let tree = cache.tree(&state.markdown);
        let verbatim = analysis::verbatim_interior_index(
            &analysis::fenced_code_blocks_in_tree(tree, bytes),
            &analysis::display_math_blocks_in_tree(tree, bytes),
        );
        let mut out = Vec::new();
        let mut p = 0usize;
        while p <= bytes.len() {
            let line_start = p;
            // Find the chain at this line's start byte. An empty
            // chain means top-level. A chain containing `ListItem`
            // means we're inside an existing item's source range —
            // skip injection (it'd flip a continuation line into a
            // nested list opener).
            let chain = analysis::enclosing_containers_at_in_tree(tree, bytes, line_start);
            let in_li = chain
                .iter()
                .any(|c| matches!(c, analysis::EnclosingContainer::ListItem(_)));
            if !in_li {
                let prefix_len = analysis::chain_continuation_prefix_bytes(&chain);
                let content_start = line_start + prefix_len;
                if content_start < bytes.len() && !verbatim.contains(content_start) {
                    let c = bytes[content_start];
                    if matches!(c, b'-' | b'+') {
                        let next = content_start + 1;
                        if next < bytes.len() {
                            let nb = bytes[next];
                            let cursor_at_gap = cursor_head == next || cursor_anchor == next;
                            if nb != b' ' && nb != b'\n' && nb != c && !cursor_at_gap {
                                out.push(next);
                            }
                        }
                    }
                }
            }
            // Advance to the next line.
            while p < bytes.len() && bytes[p] != b'\n' {
                p += 1;
            }
            if p < bytes.len() {
                p += 1;
            } else {
                break;
            }
        }
        out
    };

    if inserts.is_empty() {
        return state;
    }
    cache.invalidate();
    let mut new_md = String::with_capacity(state.markdown.len() + inserts.len());
    let mut last = 0;
    for &pos in &inserts {
        new_md.push_str(&state.markdown[last..pos]);
        new_md.push(' ');
        last = pos;
    }
    new_md.push_str(&state.markdown[last..]);
    let map = |off: usize| -> usize {
        let shift = inserts.iter().filter(|&&pos| pos <= off).count();
        off + shift
    };
    let new_sel = match state.selection {
        Selection::Cursor(p) => Selection::Cursor(map(p)),
        Selection::Range { anchor, head } => Selection::Range {
            anchor: map(anchor),
            head: map(head),
        },
    };
    EditorState {
        markdown: new_md,
        selection: new_sel,
        embeds: state.embeds,
    }
}

/// Propagate a fence's opener-line chain to its body and closer lines.
///
/// When the user types a chain marker (e.g. `>` or `> `) at the start
/// of a fence's opener line, pulldown sometimes reads the opener as
/// being in a deeper chain than the body and closer — the body lacks
/// the BQ marker and parses as either lazy continuation or a separate
/// top-level construct. This pass detects two adjacent unterminated
/// fences with matching fence chars where the first sits in a BQ
/// chain and the second doesn't, and inserts the missing chain prefix
/// on every line between them so the two halves merge into a single
/// terminated BQ-wrapped fence.
///
/// Mirrors the user-rule "context changes to the first line of the
/// code block apply to the entire code block" — applied during
/// `enforce_invariants` so the user sees the fully-nested fence
/// immediately after one keystroke.
fn unify_fence_chain(state: EditorState, cache: &mut ParseCache) -> EditorState {
    let inserts = {
        let tree = cache.tree(&state.markdown);
        let mut blocks: Vec<&crate::syntax::SyntaxNode> = Vec::new();
        collect_code_blocks(tree, &mut blocks);
        let bytes = state.markdown.as_bytes();
        let mut inserts: Vec<(usize, String)> = Vec::new();
        for pair in blocks.windows(2) {
            let (first, second) = (pair[0], pair[1]);
            let (first_delims, _) = match &first.kind {
                crate::syntax::NodeKind::CodeBlock {
                    delimiter_ranges,
                    info_string_range,
                    ..
                } => (delimiter_ranges, info_string_range.as_ref()),
                _ => continue,
            };
            let (second_delims, second_info) = match &second.kind {
                crate::syntax::NodeKind::CodeBlock {
                    delimiter_ranges,
                    info_string_range,
                    ..
                } => (delimiter_ranges, info_string_range.as_ref()),
                _ => continue,
            };
            // Both must be unterminated (1 delimiter range each).
            if first_delims.len() != 1 || second_delims.len() != 1 {
                continue;
            }
            // Second must have no info string (it's the closer the
            // first was waiting for, just at the wrong scope).
            if second_info.is_some() {
                continue;
            }
            // Matching fence chars and length.
            let first_d = &first_delims[0];
            let second_d = &second_delims[0];
            let len_match = first_d.end - first_d.start == second_d.end - second_d.start;
            let chars_match = bytes.get(first_d.start) == bytes.get(second_d.start)
                && matches!(bytes.get(first_d.start), Some(b'`' | b'~'));
            if !len_match || !chars_match {
                continue;
            }
            // First's chain must be deeper than second's at the
            // opener bytes — propagate the difference.
            let first_chain = analysis::enclosing_containers_at_in_tree(tree, bytes, first_d.start);
            let second_chain =
                analysis::enclosing_containers_at_in_tree(tree, bytes, second_d.start);
            if first_chain.len() <= second_chain.len() {
                continue;
            }
            // Build the prefix to add on each in-between line: the
            // chain segment that's in `first` but not in `second`.
            // For the common case `[BQ]` vs `[]`, that's `> `.
            //
            // Conservative implementation: only handle the case where
            // the difference is BQ-only. (LI continuation indents on
            // the body lines would interact with `> ` insertion in
            // ways the simple per-line prepend doesn't get right.)
            let extra_chain = &first_chain[second_chain.len()..];
            if !extra_chain
                .iter()
                .all(|c| matches!(c, analysis::EnclosingContainer::BlockQuote { .. }))
            {
                continue;
            }
            let prefix = analysis::chain_continuation_prefix(extra_chain);
            // Walk lines from `first.range.end` through `second.range.end`,
            // inserting `prefix` at each line's start.
            let mut p = first.range.end;
            let limit = second.range.end;
            while p < limit {
                let line_start = p;
                // Skip blank-only line (no content) — pulldown
                // wouldn't re-classify it anyway, so the chain
                // continuation isn't observably needed there.
                inserts.push((line_start, prefix.clone()));
                while p < bytes.len() && bytes[p] != b'\n' {
                    p += 1;
                }
                if p < bytes.len() {
                    p += 1;
                }
            }
            // One pair per pass — the apply step rebuilds and
            // re-parses, so subsequent passes pick up the next
            // pair if any.
            break;
        }
        inserts
    };

    if inserts.is_empty() {
        return state;
    }
    cache.invalidate();
    let total_added: usize = inserts.iter().map(|(_, s)| s.len()).sum();
    let mut new_md = String::with_capacity(state.markdown.len() + total_added);
    let mut last = 0;
    for (pos, ins) in &inserts {
        new_md.push_str(&state.markdown[last..*pos]);
        new_md.push_str(ins);
        last = *pos;
    }
    new_md.push_str(&state.markdown[last..]);
    let map = |off: usize| -> usize {
        let mut shift = 0usize;
        for (pos, ins) in &inserts {
            if *pos < off {
                shift += ins.len();
            }
        }
        off + shift
    };
    let new_sel = match state.selection {
        Selection::Cursor(p) => Selection::Cursor(map(p)),
        Selection::Range { anchor, head } => Selection::Range {
            anchor: map(anchor),
            head: map(head),
        },
    };
    EditorState {
        markdown: new_md,
        selection: new_sel,
        embeds: state.embeds,
    }
}

/// Lazy parse-tree cache shared across `enforce_invariants` passes.
/// Each pass calls [`tree`](Self::tree) on the cache, parses the
/// current buffer if the cache is empty, and returns the cached
/// tree on every subsequent call. A pass that mutates the buffer
/// calls [`invalidate`](Self::invalidate) so the next pass parses
/// the new buffer.
struct ParseCache {
    tree: Option<Vec<crate::syntax::SyntaxNode>>,
}

impl ParseCache {
    fn new() -> Self {
        Self { tree: None }
    }

    fn tree(&mut self, markdown: &str) -> &[crate::syntax::SyntaxNode] {
        self.tree
            .get_or_insert_with(|| crate::parser::parse(markdown))
    }

    fn invalidate(&mut self) {
        self.tree = None;
    }
}

/// Collapse a `[terminated fence] + [identical-line unterminated fence]`
/// pair into a single terminated fence.
///
/// The shape we detect is the artifact of `auto_close_fence_edit`
/// followed by the user typing their own closing fence themselves: the
/// auto-close left a closer one line below the user's body row, the
/// user's typed `\`\`\`` closed the *original* opener, and the
/// auto-close's row became an unterminated *opener* on the line
/// immediately after. Both lines have identical content (same prefix,
/// same fence char, same length).
///
/// This pass deletes the orphan opener line so the construct ends
/// cleanly. Without it, every Backspace through the orphan triggers
/// missing-prefix-repair against an ever-deepening BQ chain (see
/// `bugs.md::backspace_oscillates_inside_corrupted_chain_in_fenced_code`),
/// because pulldown counts each `>` on the orphan-rich tail as opening
/// another BQ scope.
///
/// Restricted to the *exact* shape:
///
/// - First range terminated, second range unterminated.
/// - Second range starts immediately after the first's trailing `\n`
///   (no bytes between).
/// - Second range covers exactly one line (no embedded `\n`) — i.e.
///   the orphan opener has no body. This is the only case where
///   removing it is safe; if the user has typed body content under
///   the orphan, the construct is no longer "just an artifact" and
///   we leave it alone.
/// - The two delimiter lines have the *same fence character and same
///   fence length* and the orphan opener carries no info string. The
///   leading prefix on each line (BQ markers, LI continuation indent)
///   is allowed to differ — `enforce_invariants`'s normalize passes
///   sometimes rewrite an auto-close orphan's prefix to a shallower
///   chain depth than the user's manually-typed closer, so a
///   byte-for-byte match misses the deeper-chain case (see
///   `bugs.md::auto_close_fence_orphan_after_user_typed_closer`).
fn dedupe_orphan_fence_closer(state: EditorState, cache: &mut ParseCache) -> EditorState {
    let bytes = state.markdown.as_bytes();
    // Walk pulldown's parse tree (not the byte scanner) so we see fences
    // that sit inside LI continuation indent — `count_line_markers` only
    // tolerates 3 spaces between consecutive `>` markers, so a fence at
    // chain `[BQ, LI, LI, BQ]` (with 5+ spaces of LI indent before the
    // inner `> `) is invisible to the scanner but visible to pulldown.
    let tree = cache.tree(&state.markdown);
    let mut code_blocks: Vec<&crate::syntax::SyntaxNode> = Vec::new();
    collect_code_blocks(tree, &mut code_blocks);

    let mut delete_range: Option<std::ops::Range<usize>> = None;
    for pair in code_blocks.windows(2) {
        let (first, second) = (pair[0], pair[1]);
        let (first_delims, _) = match &first.kind {
            crate::syntax::NodeKind::CodeBlock {
                delimiter_ranges,
                info_string_range,
                ..
            } => (delimiter_ranges, info_string_range.as_ref()),
            _ => continue,
        };
        let (second_delims, second_info, second_content) = match &second.kind {
            crate::syntax::NodeKind::CodeBlock {
                delimiter_ranges,
                info_string_range,
                content_range,
                ..
            } => (delimiter_ranges, info_string_range.as_ref(), content_range),
            _ => continue,
        };
        // First must be terminated (opener + closer = two delimiters);
        // second must be unterminated (opener only).
        if first_delims.len() != 2 || second_delims.len() != 1 {
            continue;
        }
        // Second must have no info string (otherwise the user intended
        // a *new* code block with that language tag — not a duplicate
        // of the previous closer).
        if second_info.is_some() {
            continue;
        }
        // No body under the orphan: pulldown's `content_range` covers
        // any inner code lines between the opener and closer (or, for
        // an unterminated fence, between the opener and EOF). An
        // empty content_range means the orphan is just a delimiter
        // line — safe to delete. Anything inside it would be user
        // content we shouldn't silently lose.
        if second_content.start != second_content.end {
            continue;
        }
        // Line-based adjacency: the orphan's line must be the line
        // immediately after the first's closer line. We compare by
        // byte position of the `\n` that ends the closer and the
        // `\n` (or buffer start) right before the orphan.
        let first_closer = &first_delims[1];
        let closer_line_end = first_closer.end; // expected `\n` (or EOF)
        let mut orphan_line_start = second.range.start;
        while orphan_line_start > 0 && bytes[orphan_line_start - 1] != b'\n' {
            orphan_line_start -= 1;
        }
        // Adjacency: closer_line_end is the `\n` ending the closer
        // line; orphan_line_start is the byte right after that `\n`.
        if closer_line_end >= bytes.len() || bytes[closer_line_end] != b'\n' {
            continue;
        }
        if orphan_line_start != closer_line_end + 1 {
            continue;
        }
        // Same fence char + length on both delimiter ranges.
        let first_fence_char = bytes.get(first_closer.end - 1).copied();
        let second_fence_char = bytes.get(second_delims[0].start).copied();
        if first_fence_char != second_fence_char || !matches!(first_fence_char, Some(b'`' | b'~')) {
            continue;
        }
        // Count fence chars in the closer (`first_delims[1]` covers
        // leading indent + fence chars).
        let mut first_fence_len = 0usize;
        let mut p = first_closer.end;
        while p > first_closer.start && bytes[p - 1] == first_fence_char.unwrap() {
            first_fence_len += 1;
            p -= 1;
        }
        let second_fence_len = second_delims[0].end - second_delims[0].start;
        if first_fence_len != second_fence_len {
            continue;
        }
        // Delete from the leading `\n` of the orphan line through to
        // the orphan line's end (inclusive of any trailing `\n`).
        let mut orphan_line_end = second.range.end;
        while orphan_line_end < bytes.len() && bytes[orphan_line_end] != b'\n' {
            orphan_line_end += 1;
        }
        if orphan_line_end < bytes.len() && bytes[orphan_line_end] == b'\n' {
            orphan_line_end += 1;
        }
        delete_range = Some((closer_line_end + 1)..orphan_line_end);
        break;
    }
    let Some(range) = delete_range else {
        return state;
    };
    cache.invalidate();
    let mut new_md = String::with_capacity(state.markdown.len() - (range.end - range.start));
    new_md.push_str(&state.markdown[..range.start]);
    new_md.push_str(&state.markdown[range.end..]);
    let map = |off: usize| -> usize {
        if off <= range.start {
            off
        } else if off < range.end {
            range.start
        } else {
            off - (range.end - range.start)
        }
    };
    let new_sel = match state.selection {
        Selection::Cursor(p) => Selection::Cursor(map(p)),
        Selection::Range { anchor, head } => Selection::Range {
            anchor: map(anchor),
            head: map(head),
        },
    };
    EditorState {
        markdown: new_md,
        selection: new_sel,
        embeds: state.embeds,
    }
}

/// Apply the list-canonicalization edits computed by
/// [`analysis::list_normalization_edits`] in a single sweep, remapping
/// the cursor through every splice. Threads the live cursor positions
/// in so per-rule guards (don't strip extra-marker-spacing while
/// the user is mid-typing in the gap, …) can fire correctly.
fn normalize_lists(state: EditorState, cache: &mut ParseCache) -> EditorState {
    let cursors: Vec<usize> = match state.selection {
        Selection::Cursor(p) => vec![p],
        Selection::Range { anchor, head } => vec![anchor, head],
    };
    let edits = {
        let tree = cache.tree(&state.markdown);
        analysis::list_normalization_edits_in_tree(tree, state.markdown.as_bytes(), &cursors)
    };
    if edits.is_empty() {
        return state;
    }
    cache.invalidate();
    apply_edits(state, &edits)
}

fn collapse_consecutive_hard_breaks(state: EditorState) -> EditorState {
    let cursors: Vec<usize> = match state.selection {
        Selection::Cursor(p) => vec![p],
        Selection::Range { anchor, head } => vec![anchor, head],
    };
    let edits = analysis::consecutive_hard_break_edits(&state.markdown, &cursors);
    if edits.is_empty() {
        return state;
    }
    apply_edits(state, &edits)
}

fn apply_edits(state: EditorState, edits: &[analysis::SourceEdit]) -> EditorState {
    // Caller-supplied invariant: edits are ordered by `range.start`
    // ascending, with insertions (zero-length ranges) preceding
    // replacements at the same start. The walker below relies on
    // this — `last` only ever moves forward — and a producer that
    // skips the sort would panic the slice operation below with
    // an unhelpful "begin <= end" message. Catch it here instead.
    // Invariant: edits are non-overlapping and ordered such that
    // each edit's range.end <= the next's range.start. Equality is
    // allowed (an insertion at position N can immediately precede a
    // replacement starting at N).
    debug_assert!(
        edits
            .windows(2)
            .all(|w| { w[0].range.end <= w[1].range.start }),
        "edits passed to apply_edits must be non-overlapping and \
         sorted such that each edit's range.end <= the next's range.start; got {:?}",
        edits,
    );

    // Edits are sorted by range.start. Rebuild the buffer
    // interleaving original slices with replacements; the cursor
    // remap walks the same edit sequence and accumulates the byte
    // delta past every prior splice.
    let total_delta: isize = edits
        .iter()
        .map(|e| e.replacement.len() as isize - (e.range.end - e.range.start) as isize)
        .sum();
    let new_len = (state.markdown.len() as isize + total_delta).max(0) as usize;
    let mut new_md = String::with_capacity(new_len);
    let mut last = 0;
    for e in edits {
        new_md.push_str(&state.markdown[last..e.range.start]);
        new_md.push_str(&e.replacement);
        last = e.range.end;
    }
    new_md.push_str(&state.markdown[last..]);

    let map = |off: usize| -> usize {
        let mut shift: isize = 0;
        for e in edits {
            if e.range.end <= off {
                shift += e.replacement.len() as isize - (e.range.end - e.range.start) as isize;
            } else if e.range.start < off && off < e.range.end {
                // Cursor was inside the spliced range — pin to the
                // end of the replacement.
                let new_pos = (e.range.start as isize + shift) + e.replacement.len() as isize;
                return new_pos.max(0) as usize;
            } else {
                break;
            }
        }
        ((off as isize) + shift).max(0) as usize
    };
    let new_sel = match state.selection {
        Selection::Cursor(p) => Selection::Cursor(map(p)),
        Selection::Range { anchor, head } => {
            let a = map(anchor);
            let h = map(head);
            if a == h {
                Selection::Cursor(h)
            } else {
                Selection::Range { anchor: a, head: h }
            }
        }
    };
    EditorState {
        markdown: new_md,
        selection: new_sel,
        embeds: state.embeds,
    }
}

/// Defensive cap on the chain depth at which `promote_soft_breaks`'s
/// missing-prefix-repair fires. With refactor A's tree-based fence
/// detection in place, the repair only fires when pulldown classifies
/// the line as fence body — so the runaway divergence the cap was
/// originally protecting against (byte scanner missing fences and
/// counting their `>`s as BQ markers, growing the chain on each
/// re-parse) can no longer produce ever-deeper chains. The cap stays
/// as defense-in-depth: 16 `>` markers around a paragraph is well
/// past any human nesting, so capping there is a no-op for legit
/// docs and a guardrail for genuinely corrupted buffers.
const MAX_REPAIR_DEPTH: usize = 16;

/// Recursively gather every `CodeBlock` node in document order.
fn collect_code_blocks<'a>(
    nodes: &'a [crate::syntax::SyntaxNode],
    out: &mut Vec<&'a crate::syntax::SyntaxNode>,
) {
    for node in nodes {
        if matches!(node.kind, crate::syntax::NodeKind::CodeBlock { .. }) {
            out.push(node);
        }
        collect_code_blocks(&node.children, out);
    }
}

fn promote_soft_breaks(
    state: EditorState,
    cache: &mut ParseCache,
    protect_caret_block: bool,
) -> EditorState {
    let bytes = state.markdown.as_bytes();
    // Two scopes special-case the soft-break promotion rule:
    //
    //   * Fenced code-block content. A single mid-content `\n` inside
    //     ```/~~~ fences is a literal line separator, not the
    //     ambiguous CommonMark soft break — so we never inflate it
    //     to a paragraph-break pair. But the BQ scope wrapping the
    //     fence (if any) still demands `> ` prefix continuation on
    //     each new line; if the line after the `\n` is missing some
    //     of those markers (a freshly-typed continuation), we splice
    //     in just the missing prefix bytes — no pair, no extra `\n`.
    //   * List ranges. Inside a list pulldown handles line structure
    //     (item separators, marker continuation, indented paragraphs,
    //     lazy continuations). Promoting `\n` to `\n\n` between two
    //     items would split the list.
    let tree = cache.tree(&state.markdown);
    let code_ranges = RangeIndex::new(analysis::fenced_code_ranges_in_tree(tree, bytes));
    let math_ranges = RangeIndex::new(analysis::display_math_block_ranges_in_tree(tree, bytes));
    let list_ranges = RangeIndex::new(analysis::list_content_ranges_in_tree(tree, bytes));
    // A table's internal row separators: any `\n` in its range but the
    // final byte.
    let table_internal = RangeIndex::new(
        table::table_ranges_in_tree(tree)
            .into_iter()
            .map(|r| r.start..r.end.saturating_sub(1)),
    );
    // Table-breakage protection (see `TableGuard`): when the
    // selection was engaged with a parser-confirmed table one event
    // ago (or the entity's guard is active), the caret's enclosing
    // top-level block keeps its internal newlines. This is what lets
    // a table broken mid-edit degrade to one multi-line text block —
    // repairable in place — instead of exploding into paragraphs.
    // The block is found in the *real* parse tree; there is no
    // shape-based table recognition anywhere.
    let protected_block: Option<std::ops::Range<usize>> = if protect_caret_block {
        let caret = state.selection.head();
        tree.iter()
            .find(|n| caret >= n.range.start && caret <= n.range.end)
            .map(|n| n.range.clone())
    } else {
        None
    };

    // Each entry: (insertion_position, inserted_string). Computed in a
    // single forward scan over the *original* buffer so offsets line
    // up with the input — the apply step later remaps cursor offsets
    // exactly once.
    let mut inserts: Vec<(usize, String)> = Vec::new();
    for p in 0..bytes.len() {
        let in_code = code_ranges.contains(p);
        let in_math = math_ranges.contains(p);
        let in_list = list_ranges.contains(p);
        // A table's internal row separators are structural single
        // `\n`s — GFM's own shape. Promoting one to `\n\n` splits the
        // table in half (the bug that forced the readonly path to
        // skip canonicalization entirely; see `update_readonly`).
        // The table's *final* `\n` (its boundary with the next block)
        // is not internal and still promotes, mirroring the list
        // trailing-newline rule. Applies at any nesting depth.
        if bytes[p] == b'\n' && table_internal.contains(p) {
            continue;
        }
        // Table-breakage protection: internal newlines of the guarded
        // block (see above) stay put.
        if bytes[p] == b'\n'
            && let Some(r) = &protected_block
            && p >= r.start
            && p + 1 < r.end
        {
            continue;
        }
        // **Verbatim-opener-boundary exemption.** If `p` is a `\n`
        // whose next byte starts a fenced code or block-math
        // construct, skip the soft-break promotion. The pair-shape
        // `\n[prefix]\n[prefix]` is appropriate between two regular
        // content lines, but right before a verbatim opener it would
        // inject a stray prefix-only line that the user can never
        // delete via Backspace — `delete_backward`'s "eat the line
        // above" path removes it, this pass re-adds it, and the
        // cycle traps the buffer at a fixed point well above zero.
        let next_starts_verbatim = bytes[p] == b'\n'
            && p + 1 < bytes.len()
            && (code_ranges.starts_at(p + 1) || math_ranges.starts_at(p + 1));
        if next_starts_verbatim && !in_code && !in_math {
            continue;
        }
        // Verbatim content (fenced code + block-level `$$..$$` math) is
        // exempt from soft-break-to-pair promotion — the `\n` is a
        // literal line separator, not a soft break. But a verbatim
        // block sitting inside a BQ still demands each new line carry
        // the surrounding `> ` markers, and a verbatim block inside
        // an LI demands the LI's continuation indent. We compute the
        // missing-prefix repair in both list and non-list cases here
        // so the LI-wrapping case isn't silently skipped by the
        // list_ranges short-circuit. Code and math share the same
        // shape (literal `\n`s with chain prefix on each continuation
        // line) so the repair is identical for both.
        if in_code || in_math {
            if bytes[p] != b'\n' || p + 1 >= bytes.len() {
                continue;
            }
            // Build the *full* chain-aware continuation prefix the
            // line ending at `p` carries, so a missing prefix on the
            // next line is repaired in shape (LI indent + BQ marker,
            // alternating). The chain query takes the cursor at `p`
            // (end of the line) so the parser sees this line's
            // surrounding scope.
            let chain_at = analysis::enclosing_containers_at_in_tree(tree, bytes, p);
            let expected_prefix = analysis::chain_continuation_prefix(&chain_at);
            if expected_prefix.is_empty() {
                continue;
            }
            // What the next line already has (literal leading bytes
            // that form a valid prefix). Compare prefix-wise so we
            // only splice in the missing tail.
            let next_line = &bytes[p + 1..];
            let mut have = 0usize;
            let exp_bytes = expected_prefix.as_bytes();
            while have < exp_bytes.len()
                && have < next_line.len()
                && next_line[have] == exp_bytes[have]
            {
                have += 1;
            }
            if have >= expected_prefix.len() {
                continue;
            }
            // **Anti-runaway guard.** Real documents nest at most a
            // handful of BQ / LI containers; a chain of 16+ entries is
            // a sign the buffer has accumulated phantom markers
            // (typically through repeated re-parsing of an
            // ill-formed-but-tolerated state — e.g. orphan auto-close
            // fences chaining `> > > > >` runs together). At that
            // depth the missing-prefix tail would be huge, which
            // *grows* the buffer on every keystroke, which produces
            // even deeper chains on the next re-parse, which grows
            // the buffer further. Cap the repair: if pulldown reports
            // a chain deeper than [`MAX_REPAIR_DEPTH`], let pulldown's
            // own re-parse pick up whatever scope the bytes actually
            // open instead of forcing an ever-deeper prefix back in.
            //
            // The cap protects against the divergence; legitimate
            // docs with a few levels of nesting are well below it.
            if chain_at.len() > MAX_REPAIR_DEPTH {
                continue;
            }
            let missing = &expected_prefix[have..];
            // Skip the repair when the missing tail consists only of
            // *prefix bytes* (BQ markers, spaces, tabs) AND the rest
            // of the next line is empty / whitespace. Two cases roll
            // up here:
            //
            // 1. Trailing whitespace tail (`" "` or `"   "`): the
            //    space at the end of `chain_continuation_prefix` is
            //    cosmetic on a content-empty row — pulldown parses
            //    both `>` and `> ` as valid BQ continuation when
            //    nothing follows.
            // 2. Missing `> ` markers (`"> "`, `" >"`, `"> > "`, …):
            //    on a prefix-only continuation line the user is
            //    *deleting* the prefix when they Backspace.
            //    Re-injecting the markers undoes their keystroke and
            //    traps the buffer in the trailing-prefix oscillation
            //    documented in
            //    `bugs.md::backspace_oscillates_inside_corrupted_chain_in_fenced_code`.
            //
            // The guard is conservative: we only skip when the next
            // line carries *no* content past the partial prefix. A
            // line with actual content after a partial prefix needs
            // the repair so the BQ scope holds and the content stays
            // inside the code body.
            let next_line_end = next_line
                .iter()
                .position(|&b| b == b'\n')
                .unwrap_or(next_line.len());
            let trailing_only_whitespace_line = next_line[have..next_line_end]
                .iter()
                .all(|&b| b == b' ' || b == b'\t');
            let missing_only_prefix_bytes = missing
                .bytes()
                .all(|b| b == b' ' || b == b'\t' || b == b'>');
            if missing_only_prefix_bytes && trailing_only_whitespace_line {
                continue;
            }
            if !missing.is_empty() {
                // Insert the missing tail *after* whatever prefix the
                // next line already has. Inserting at `p + 1` (before
                // the matched bytes) corrupts the prefix: e.g.
                // expected `"> "`, next line starts with `">"`, missing
                // is `" "` — inserting at `p + 1` produces `" >"` (the
                // bytes swap), which is *not* a valid BQ marker. Insert
                // at `p + 1 + have` instead so the line reads
                // `[matched][missing][rest]`.
                inserts.push((p + 1 + have, missing.to_string()));
            }
            continue;
        }

        if in_list {
            // List structure normalization is `normalize_lists`'s job.
            continue;
        }

        if !is_soft_break(bytes, p) {
            continue;
        }

        // Promotion shape: turn the stray `\n` at p into a complete
        // depth-D pair `\n[prefix]\n[prefix]`. D is the depth of the
        // line ending at `p`; whatever markers already exist on the
        // *next* line are kept in place so we never duplicate them.
        let depth = line_depth_ending_at(bytes, p);
        let (existing_markers, _) = count_line_markers(bytes, p + 1);
        let prefix = "> ".repeat(depth);

        let (insert_at, inserted) = if existing_markers >= depth {
            // The next line already opens with at least the line-
            // before's depth. Splice in `[prefix]\n` right *after*
            // the existing `\n`; the existing markers naturally
            // become the second `[prefix]` of the pair.
            (p + 1, format!("{prefix}\n"))
        } else {
            // Lazy continuation (next line lacks at least one of the
            // markers we'd expect). Insert the full `[prefix]\n
            // [prefix]` so the continuation line gains the missing
            // markers and the pair structure is complete.
            (p + 1, format!("{prefix}\n{prefix}"))
        };

        if inserted.is_empty() {
            continue; // depth 0 + existing_markers >= 0 → nothing to do
        }
        inserts.push((insert_at, inserted));
    }

    if inserts.is_empty() {
        return state;
    }
    cache.invalidate();

    // Apply inserts in order. Each `inserts[i].0` is in *original*
    // coordinates, so we rebuild the buffer by interleaving original
    // slices with inserted strings.
    let total_added: usize = inserts.iter().map(|(_, s)| s.len()).sum();
    let mut new_md = String::with_capacity(state.markdown.len() + total_added);
    let mut last = 0;
    for (pos, ins) in &inserts {
        new_md.push_str(&state.markdown[last..*pos]);
        new_md.push_str(ins);
        last = *pos;
    }
    new_md.push_str(&state.markdown[last..]);

    let map = |off: usize| -> usize {
        let mut shift = 0;
        for (pos, ins) in &inserts {
            if *pos < off {
                shift += ins.len();
            } else if *pos == off {
                // Convention: an offset exactly at an insertion point
                // shifts forward, so the cursor stays "with" the
                // content it sat against. (For Enter-from-soft-break
                // the cursor is typically left-of the broken `\n`,
                // so this branch rarely fires; it's the safe default.)
                shift += ins.len();
            }
        }
        off + shift
    };
    let new_sel = match state.selection {
        Selection::Cursor(p) => Selection::Cursor(map(p)),
        Selection::Range { anchor, head } => Selection::Range {
            anchor: map(anchor),
            head: map(head),
        },
    };

    EditorState {
        markdown: new_md,
        selection: new_sel,
        embeds: state.embeds,
    }
}

/// Insert a space after every blockquote `>` marker that isn't already
/// followed by one — *unless* the cursor (or selection anchor / head)
/// is exactly the byte right after the `>`. Mid-typing the user might
/// have just pressed `>` and intends to type a space themselves; we
/// don't second-guess them. Once the cursor moves away, the next
/// `update` call's post-pass normalizes the marker so the parsed
/// shape stays predictable for the renderer.
///
/// Skips `>` bytes that fall inside a verbatim region (fenced code or
/// block-level `$$..$$` math) — those are literal `>` characters, not
/// blockquote markers.
fn normalize_blockquote_prefixes(state: EditorState, cache: &mut ParseCache) -> EditorState {
    let bytes = state.markdown.as_bytes();
    let tree = cache.tree(&state.markdown);
    let verbatim = RangeIndex::new(
        analysis::fenced_code_ranges_in_tree(tree, bytes)
            .into_iter()
            .chain(analysis::display_math_block_ranges_in_tree(tree, bytes)),
    );
    let (cursor_head, cursor_anchor) = match state.selection {
        Selection::Cursor(p) => (p, p),
        Selection::Range { anchor, head } => (head, anchor),
    };

    let mut insert_at: Vec<usize> = Vec::new();
    let mut p = 0;
    while p < bytes.len() {
        let line_start = p;
        let mut line_end = p;
        while line_end < bytes.len() && bytes[line_end] != b'\n' {
            line_end += 1;
        }
        let mut q = line_start;
        loop {
            let mut indent = 0;
            while q < line_end && bytes[q] == b' ' && indent < 3 {
                q += 1;
                indent += 1;
            }
            if q < line_end && bytes[q] == b'>' && !verbatim.contains(q) {
                let after_gt = q + 1;
                let needs_space =
                    after_gt < line_end && bytes[after_gt] != b' ' && bytes[after_gt] != b'\n';
                if needs_space && after_gt != cursor_head && after_gt != cursor_anchor {
                    insert_at.push(after_gt);
                }
                q = after_gt;
                if q < line_end && bytes[q] == b' ' {
                    q += 1;
                }
                continue;
            }
            break;
        }
        p = line_end + 1;
    }

    if insert_at.is_empty() {
        return state;
    }
    cache.invalidate();

    let mut new_md = String::with_capacity(state.markdown.len() + insert_at.len());
    let mut last = 0;
    for &pos in &insert_at {
        new_md.push_str(&state.markdown[last..pos]);
        new_md.push(' ');
        last = pos;
    }
    new_md.push_str(&state.markdown[last..]);

    let map = |off: usize| -> usize { off + insert_at.iter().filter(|&&p| p < off).count() };
    let new_sel = match state.selection {
        Selection::Cursor(p) => Selection::Cursor(map(p)),
        Selection::Range { anchor, head } => Selection::Range {
            anchor: map(anchor),
            head: map(head),
        },
    };

    EditorState {
        markdown: new_md,
        selection: new_sel,
        embeds: state.embeds,
    }
}

/// Snap any cursor or selection endpoint that landed at a forbidden
/// position (interior of a structural `\n\n` pair) away from where it
/// came from. Forward if the cursor moved forward (or didn't move),
/// backward if it moved back. See module docs for the rationale.
fn avoid_forbidden_positions(
    state: EditorState,
    prev_anchor: usize,
    prev_head: usize,
) -> EditorState {
    let rules = analysis::CursorRules::new(&state.markdown, &state.embeds);
    let new_sel = match state.selection {
        Selection::Cursor(p) => Selection::Cursor(snap_off_forbidden(&rules, p, prev_head)),
        Selection::Range { anchor, head } => {
            let a = snap_off_forbidden(&rules, anchor, prev_anchor);
            let h = snap_off_forbidden(&rules, head, prev_head);
            if a == h {
                Selection::Cursor(h)
            } else {
                Selection::Range { anchor: a, head: h }
            }
        }
    };
    EditorState {
        selection: new_sel,
        ..state
    }
}

fn snap_off_forbidden(rules: &analysis::CursorRules, pos: usize, prev: usize) -> usize {
    if !rules.is_forbidden(pos) {
        return pos;
    }
    if pos < prev {
        rules.prev_allowed(pos)
    } else {
        rules.next_allowed(pos)
    }
}

/// Re-exported for behavior tests that look up depth via `update::blockquote_depth_at`.
/// New callers should import directly from [`crate::analysis`].
pub use crate::analysis::blockquote_depth_at;

// `EditorEvent::InsertNewline` / `InsertLineBreak` route through
// `analysis::enter_insertion` / `line_break_insertion`, which know about
// every container kind and emit the right source string for the cursor's
// position. The shell stays a router so keyboard, IME, paste-derived, and
// programmatic dispatch all share one rule.

fn insert_newline(state: EditorState) -> EditorState {
    let cursor = state.selection.head();
    // Table Enter: a new row below the caret's row (header inserts
    // at the first body position); Enter on the last body row with
    // all cells empty exits the table into a fresh paragraph — the
    // table analog of the empty-item / empty-BQ Enter outdent below.
    if let Some(geo) = table_context(&state.markdown, cursor)
        && let Some(te) = table::enter_edit(&geo, &state.markdown, cursor)
    {
        return apply_table_edit(state, te);
    }
    // The scaffold: Enter at the end of a pipe-shaped paragraph line
    // (`| a | b |` — starts and ends with a pipe, at least one
    // non-empty cell) grows it into a table by inserting the
    // delimiter row and an empty body row, caret in the first body
    // cell. Only fires on plain top-level lines: inside a verbatim
    // region the bytes are literal source, and inside a BQ/LI chain
    // the v1 table rules don't apply.
    if state.selection.is_collapsed()
        && let Some(te) = table::scaffold_edit(&state.markdown, cursor)
        && !analysis::is_in_verbatim_region(&state.markdown, cursor)
        && analysis::enclosing_containers_at(&state.markdown, cursor).is_empty()
    {
        return apply_table_edit(state, te);
    }
    // Empty-item Enter decreases the item's nesting depth by one
    // (analogous to blockquote outdent). This subsumes the
    // "double-Enter exits a list" UX without a dedicated state flag.
    if let Some(edit) = analysis::empty_item_exit_edit(&state.markdown, cursor) {
        return apply_replace(&state, edit);
    }
    // Empty-BQ-paragraph Enter is the analog for blockquotes — drops
    // the innermost BQ scope on the trailing row. Without this, every
    // Enter on an empty `> ` row just adds another empty `> ` pair,
    // and the user has no Enter-only gesture to leave a BQ.
    if let Some(edit) = analysis::empty_bq_paragraph_exit_edit(&state.markdown, cursor) {
        return apply_replace(&state, edit);
    }
    // Auto-close-fence: any Enter inside an unterminated fenced code
    // block injects a matching closer below the cursor, with the
    // cursor on a fresh body row in between. After this fires the
    // construct is terminated, so subsequent rules (in-fence
    // continuation, BQ-prefix normalize, soft-break exemption) have a
    // single unambiguous truth to read off `is_in_fenced_code`.
    if let Some(edit) = analysis::auto_close_fence_edit(&state.markdown, cursor) {
        return apply_replace(&state, edit);
    }
    // Auto-close-math: same shape as auto-close-fence but for an
    // unterminated block-level `$$..$$` construct. Fires on the first
    // Enter after the user types `$$` (or any state where pulldown
    // sees an open math block without a closer), so subsequent rules
    // can rely on the math block being terminated and verbatim from
    // here on.
    if let Some(edit) = analysis::auto_close_math_edit(&state.markdown, cursor) {
        return apply_replace(&state, edit);
    }
    let insertion = analysis::enter_insertion(&state.markdown, cursor);
    insert_text(state, &insertion)
}

fn insert_line_break(state: EditorState) -> EditorState {
    let insertion = analysis::line_break_insertion(&state.markdown, state.selection.head());
    insert_text(state, &insertion)
}

fn increase_list_depth(state: EditorState) -> EditorState {
    let cursor = state.selection.head();
    // Table Tab: move to the next cell (selecting its content), or
    // append a fresh row past the last cell. Never a literal tab or
    // a list indent inside a table. Tab on the delimiter row is a
    // deliberate no-op (the row is skipped in the navigation order).
    if let Some(geo) = table_context(&state.markdown, cursor) {
        if let Some(te) = table::tab_move(&geo, cursor, true) {
            return apply_table_edit(state, te);
        }
        return state;
    }
    if let Some(edits) = analysis::list_item_indent_edits(&state.markdown, cursor) {
        return apply_edits(state, &edits);
    }
    // Fallback: when the indent path doesn't apply (no list item at
    // cursor, or cursor inside a verbatim body where the construct's
    // rules win), Tab inserts a literal `\t`. This is what users
    // expect inside a fence or block-math body — same behavior as any
    // plain text editor, the body is verbatim.
    if analysis::is_in_verbatim_region(&state.markdown, cursor) {
        return insert_text(state, "\t");
    }
    state
}

fn decrease_list_depth(state: EditorState) -> EditorState {
    let cursor = state.selection.head();
    // Table Shift-Tab: previous cell (no-op at the very first cell).
    if let Some(geo) = table_context(&state.markdown, cursor) {
        if let Some(te) = table::tab_move(&geo, cursor, false) {
            return apply_table_edit(state, te);
        }
        return state;
    }
    let Some(edits) = analysis::list_item_dedent_edits(&state.markdown, cursor) else {
        return state;
    };
    apply_edits(state, &edits)
}

fn apply_replace(state: &EditorState, edit: analysis::DepthDecreaseEdit) -> EditorState {
    let markdown = &state.markdown;
    let mut buf = String::with_capacity(
        markdown.len() - (edit.range.end - edit.range.start) + edit.replacement.len(),
    );
    buf.push_str(&markdown[..edit.range.start]);
    buf.push_str(&edit.replacement);
    buf.push_str(&markdown[edit.range.end..]);
    EditorState {
        markdown: buf,
        selection: Selection::Cursor(edit.cursor),
        embeds: state.embeds.clone(),
    }
}

fn clamp(pos: usize, len: usize) -> usize {
    pos.min(len)
}

fn delete_selection(state: &EditorState) -> (String, usize) {
    let len = state.markdown.len();
    match state.selection {
        Selection::Cursor(p) => (state.markdown.clone(), clamp(p, len)),
        Selection::Range { anchor, head } => {
            let start = clamp(anchor.min(head), len);
            let end = clamp(anchor.max(head), len);
            let mut out = String::with_capacity(len - (end - start));
            out.push_str(&state.markdown[..start]);
            out.push_str(&state.markdown[end..]);
            (out, start)
        }
    }
}

/// Keep a mapped `{{ embed N }}` marker on a line of its own when a splice
/// lands on one of its edges — **the whole line is the block**.
///
/// A marker only parses as a marker when it is a paragraph's entire content,
/// so a character typed (or pasted) at either edge would otherwise land on the
/// marker's line and silently degrade the rendered block back to literal text.
/// The honest reading of "type here" at a block's edge is "type in a new
/// paragraph beside it", so this splices exactly the paragraph separator the
/// incoming bytes are missing and hands the caller the position to splice at:
///
/// * at the **trailing** edge the separator goes *before* the text (the caller
///   splices past it, so the typed bytes open a fresh paragraph below);
/// * at the **leading** edge it goes *after* (the caller splices at the same
///   position, so the typed bytes open a fresh paragraph above).
///
/// Newlines the incoming text already carries count toward the separator, so
/// a host call that pads its own insertion ([`MarkdownEditorState::insert_embed_marker`])
/// is not padded twice. Empty text (the deletion path) and embed-free buffers
/// are untouched.
///
/// [`MarkdownEditorState::insert_embed_marker`]: crate::MarkdownEditorState::insert_embed_marker
fn protect_embed_line(
    markdown: String,
    cursor: usize,
    embeds: &crate::embed::EmbedMap,
    text: &str,
) -> (String, usize) {
    if text.is_empty() || embeds.is_empty() || !markdown.contains("{{") {
        return (markdown, cursor);
    }
    let blocks = crate::embed::embed_blocks(&markdown, embeds);
    let mut markdown = markdown;
    // A marker is ≥ 13 bytes, so no position is both an end and a start.
    if blocks.iter().any(|b| b.range.end == cursor) {
        let have = text.bytes().take_while(|&b| b == b'\n').count().min(2);
        if have < 2 {
            let sep = "\n".repeat(2 - have);
            markdown.insert_str(cursor, &sep);
            return (markdown, cursor + sep.len());
        }
    } else if blocks.iter().any(|b| b.range.start == cursor) {
        let have = text
            .bytes()
            .rev()
            .take_while(|&b| b == b'\n')
            .count()
            .min(2);
        if have < 2 {
            let sep = "\n".repeat(2 - have);
            markdown.insert_str(cursor, &sep);
            return (markdown, cursor);
        }
    }
    (markdown, cursor)
}

fn insert_text(state: EditorState, text: &str) -> EditorState {
    // Typing `|` inside a table cell inserts a **column boundary at
    // the caret, table-wide**: the caret's cell splits, the header
    // and delimiter rows gain a matching cell in the same event (a
    // width mismatch between those two dissolves the table), and the
    // canonicalizer pads the remaining body rows on the same
    // keystroke. `\|` (backslash then pipe) bypasses the structural
    // meaning and types a literal pipe, exactly as in raw GFM.
    // Backspace at the fresh cell's start is the exact inverse, so
    // `|` + Backspace round-trips.
    if text == "|" {
        if state.selection.is_collapsed() {
            let cursor = state.selection.head();
            // Odd-parity escape test: `\|` is literal, `\\|` is a
            // boundary (the backslashes escape each other) — must
            // agree with the cell scanner's classification or the
            // handler and the parse diverge and the table dissolves.
            let escaped = table::is_escaped_at(state.markdown.as_bytes(), cursor);
            if !escaped
                && let Some(geo) = table_context(&state.markdown, cursor)
                && let Some(te) = table::pipe_insert_edit(&geo, &state.markdown, cursor)
            {
                return apply_table_edit(state, te);
            }
        } else {
            // Typing `|` over a selection that lives inside one table
            // cell (the Tab-selected-cell case): a generic replace
            // would splice an unescaped pipe into the cell, giving
            // that row an extra boundary without the header/delimiter
            // sync — a header selection dissolves the table. Route
            // structurally: drop the selection first, then the same
            // column-boundary insertion at the collapsed caret.
            let lo = state.selection.lower_bound();
            let hi = state.selection.upper_bound();
            let same_cell = table_context(&state.markdown, lo)
                .and_then(|geo| {
                    let (r1, c1) = geo.cell_at(lo)?;
                    let (r2, c2) = geo.cell_at(hi)?;
                    let cell = &geo.rows[r1].cells[c1];
                    Some((r1, c1) == (r2, c2) && lo >= cell.start && hi <= cell.end)
                })
                .unwrap_or(false);
            if same_cell {
                let (md, cursor) = delete_selection(&state);
                let mid = EditorState {
                    markdown: md,
                    selection: Selection::Cursor(cursor),
                    embeds: state.embeds.clone(),
                };
                if !table::is_escaped_at(mid.markdown.as_bytes(), cursor)
                    && let Some(geo) = table_context(&mid.markdown, cursor)
                    && let Some(te) = table::pipe_insert_edit(&geo, &mid.markdown, cursor)
                {
                    return apply_table_edit(mid, te);
                }
                return insert_text(mid, text);
            }
        }
    }
    let (buf, cursor) = delete_selection(&state);
    // The whole marker line is the block: a splice at either edge opens a
    // fresh paragraph beside it rather than dissolving it (see
    // `protect_embed_line`).
    let (mut buf, cursor) = protect_embed_line(buf, cursor, &state.embeds, text);
    buf.insert_str(cursor, text);
    EditorState {
        markdown: buf,
        selection: Selection::Cursor(cursor + text.len()),
        embeds: state.embeds,
    }
}

/// Route a paste through the appropriate transform:
///
/// 1. Drop any active selection first so chain / verbatim analysis runs
///    on the post-deletion buffer — the buffer the splice actually
///    lands into.
/// 2. If the cursor sits inside a verbatim region (fenced code or
///    block-level `$$..$$` math), apply [`verbatim_paste`]: inject the
///    chain continuation prefix at every embedded `\n` so nested
///    content stays inside the enclosing BQ / LI scope, and widen the
///    enclosing fence if pasted bytes would form a valid closer line.
/// 3. Otherwise, apply [`markdown_paste`]: parse the pasted text,
///    collapse paragraph-internal soft breaks to spaces (matching
///    CommonMark's rendering rather than the editor's
///    "always-canonical paragraph-break" invariant), pad with `\n\n`
///    when the paste's first/last block can't merge with the
///    surrounding line, and inject the chain continuation prefix on
///    every embedded `\n` so the paste stays nested inside any
///    enclosing BQ / LI scope.
///
/// `internal` short-circuits the canonicalization step — bytes from
/// this editor's own copy / cut are already canonical, so re-parsing
/// them risks rounding their structure.
fn paste(state: EditorState, text: &str, internal: bool) -> EditorState {
    let (md, cursor) = delete_selection(&state);
    // Same embed-line protection typing gets (see `protect_embed_line`): a
    // paste at a marker's edge opens its own paragraph beside the block.
    // `markdown_paste`'s own block padding sees the fresh boundary this
    // leaves and does not pad again.
    let (md, cursor) = protect_embed_line(md, cursor, &state.embeds, text);
    let mid = EditorState {
        markdown: md,
        selection: Selection::Cursor(cursor),
        embeds: state.embeds.clone(),
    };
    if table_context(&mid.markdown, cursor).is_some() {
        return insert_text(mid, &table_cell_paste_text(text));
    }
    if analysis::is_in_verbatim_region(&mid.markdown, cursor) {
        return verbatim_paste(mid, cursor, text);
    }
    markdown_paste(mid, cursor, text, internal)
}

/// Transform pasted bytes for a splice **inside a table cell**: GFM
/// cells are single-line and pipe-delimited, so newlines collapse to
/// spaces and unescaped pipes are escaped (`\|`). Anything richer
/// (pasting a whole table, multi-cell paste) is deliberately out of
/// v1 — the transform keeps the table well-formed and the pasted
/// text intact inside one cell.
fn table_cell_paste_text(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut chars = text.chars().peekable();
    while let Some(c) = chars.next() {
        match c {
            '\n' => out.push(' '),
            '\\' => {
                out.push('\\');
                if let Some(n) = chars.next() {
                    if n == '\n' {
                        out.push(' ');
                    } else {
                        out.push(n);
                    }
                }
            }
            '|' => {
                out.push('\\');
                out.push('|');
            }
            _ => out.push(c),
        }
    }
    out
}

/// Plain-text paste: user explicitly bypassed the markdown
/// canonicalization (Cmd+Shift+V on macOS by convention). Bytes are
/// spliced raw — every `\n` survives the splice and gets promoted to
/// `\n\n` (paragraph break) by `enforce_invariants`'s chain-aware
/// `promote_soft_breaks` pass, so each pasted line becomes its own
/// paragraph in the cursor's scope.
///
/// Inside a verbatim region (fenced code, block math) the plain
/// semantics reduce to verbatim semantics — literal `\n`s as line
/// separators with chain prefix injected. The cursor explicitly chose
/// plain, and inside a fence "plain" is "literal." Route through the
/// same [`verbatim_paste`] helper Phase 1 uses so fence-widening still
/// applies if the pasted bytes would close the construct.
///
/// Markdown markers (`#`, `*`, `` ` ``, etc.) are *not* pre-escaped.
/// The contract is "splice raw"; downstream interpretation depends on
/// what the pasted bytes happen to parse as. If users want literal
/// rendering they can backslash-escape at the source — a separate
/// "paste as literal text" mode that escapes every CommonMark marker
/// is a follow-up we haven't built.
fn plain_paste(state: EditorState, text: &str) -> EditorState {
    let (md, cursor) = delete_selection(&state);
    let mid = EditorState {
        markdown: md,
        selection: Selection::Cursor(cursor),
        embeds: state.embeds.clone(),
    };
    if table_context(&mid.markdown, cursor).is_some() {
        // Inside a table cell "plain" still means "stay one cell" —
        // a raw splice with newlines/pipes would shatter the table.
        return insert_text(mid, &table_cell_paste_text(text));
    }
    if analysis::is_in_verbatim_region(&mid.markdown, cursor) {
        return verbatim_paste(mid, cursor, text);
    }
    insert_text(mid, text)
}

/// Phase-1 verbatim paste: splice `text` at `cursor` inside a code
/// fence or block math construct, preserving line structure exactly.
///
/// Two transforms apply:
///
/// - **Chain-prefix injection.** Each embedded `\n` is followed by the
///   cursor's [`chain_continuation_prefix`] so every continuation line
///   carries the outer BQ / LI markers. Without this, pasting `a\nb`
///   into a fence at depth 1 inside a blockquote would land `a\nb`
///   instead of `a\n> b`, breaking the construct's scope.
/// - **Fence widening.** If the pasted bytes contain a run of the
///   enclosing fence's char (`` ` `` or `~`) of length ≥
///   `fence.fence_len`, the opener and closer are both widened to
///   `max_run + 1` so the pasted content can't accidentally close the
///   fence. Display-math `$$` has no longer form, so the widening
///   doesn't apply there — the splice lands verbatim and the user
///   sees / fixes any break.
///
/// The widening edits and the splice are composed into one
/// [`SourceEdit`] batch so [`apply_edits`] handles cursor remapping in
/// one pass.
///
/// [`chain_continuation_prefix`]: analysis::chain_continuation_prefix
fn verbatim_paste(state: EditorState, cursor: usize, text: &str) -> EditorState {
    let chain = analysis::enclosing_containers_at(&state.markdown, cursor);
    let chain_prefix = analysis::chain_continuation_prefix(&chain);
    let insertion = inject_chain_prefix_on_newlines(text, &chain_prefix);

    let mut edits = analysis::SourceEditList::new();
    if let Some(fence) = analysis::fence_with_delimiters_at(&state.markdown, cursor)
        && let Some(new_len) = fence_widen_target(&fence, &insertion, &chain_prefix)
    {
        let widened: String = std::iter::repeat_n(fence.fence_char as char, new_len).collect();
        edits.push(analysis::SourceEdit {
            range: fence.opener_range,
            replacement: widened.clone(),
        });
        if let Some(closer_range) = fence.closer_range {
            edits.push(analysis::SourceEdit {
                range: closer_range,
                replacement: widened,
            });
        }
    }
    edits.push(analysis::SourceEdit {
        range: cursor..cursor,
        replacement: insertion,
    });
    apply_edits(state, &edits.finish())
}

/// Insert `prefix` after every `\n` in `text`. No-op when `prefix` is
/// empty (top-level paste).
///
/// The transform is intentionally unconditional: every `\n` gets the
/// prefix, even if `text` already had bytes that look like the prefix
/// at the corresponding position. Pre-existing prefix-shaped bytes are
/// the user's content (e.g. they pasted "> hello" verbatim) and stay as
/// literal text inside the verbatim region — they just happen to land
/// after our injected prefix, producing e.g. `> > hello` on that line.
fn inject_chain_prefix_on_newlines(text: &str, prefix: &str) -> String {
    if prefix.is_empty() {
        return text.to_string();
    }
    let newlines = text.bytes().filter(|&b| b == b'\n').count();
    let mut out = String::with_capacity(text.len() + newlines * prefix.len());
    for chunk in text.split_inclusive('\n') {
        out.push_str(chunk);
        if chunk.ends_with('\n') {
            out.push_str(prefix);
        }
    }
    out
}

/// Decide whether `fence` needs to widen its delimiter run to safely
/// host `insertion` as body content. Returns the new (longer)
/// delimiter length, or `None` when no widening is needed.
///
/// The rule: scan every `\n`-separated segment of `insertion` (after
/// chain-prefix injection has already happened); strip the chain
/// prefix the same way pulldown would when checking for a closing
/// fence; check whether the remaining bytes match the closing-fence
/// pattern `<≤3 spaces><fence_char run ≥ fence.fence_len><optional
/// whitespace><end of line>`. Widen to the longest matching run + 1
/// so the construct's opener stays strictly longer than anything in
/// the body.
///
/// Display-math fences (`$$`) don't have a longer form — widening
/// isn't possible — so the function returns `None` for any
/// non-`` ` `` / non-`~` fence char. Display math is handled by
/// `is_in_verbatim_region` being a `FencedCodeBlock`-vs-`DisplayMathBlock`
/// disjunction: when the paste lands in display math, `fence_at` returns
/// `None` and this function is never called.
///
/// The heuristic over-widens in two boundary cases:
///
/// 1. The first segment of `insertion` is concatenated with pre-cursor
///    content on the same line, so a standalone segment that looks
///    like a closer might not actually be a complete line.
/// 2. The last segment of `insertion` is concatenated with post-cursor
///    content, with the same caveat.
///
/// Both cases produce over-widening, never under-widening, so the
/// fence stays correctly scoped — at worst the user sees a fence with
/// one extra backtick than strictly needed.
fn fence_widen_target(
    fence: &analysis::FenceWithDelimiters,
    insertion: &str,
    chain_prefix: &str,
) -> Option<usize> {
    if fence.fence_char != b'`' && fence.fence_char != b'~' {
        return None;
    }
    let mut max_run = 0;
    for segment in insertion.split('\n') {
        let stripped = segment.strip_prefix(chain_prefix).unwrap_or(segment);
        if let Some(run) = closer_run_len(stripped, fence.fence_char, fence.fence_len)
            && run > max_run
        {
            max_run = run;
        }
    }
    if max_run >= fence.fence_len {
        Some(max_run + 1)
    } else {
        None
    }
}

/// `Some(run_len)` when `line` matches the closing-fence pattern:
/// `<≤3 spaces><fence_char run ≥ min_run><optional trailing
/// whitespace><end of string>`. Mirrors CommonMark's closing-fence
/// rule with one simplification — we treat end-of-string as
/// end-of-line, since the caller already split `insertion` on `\n`.
fn closer_run_len(line: &str, fence_char: u8, min_run: usize) -> Option<usize> {
    let bytes = line.as_bytes();
    let mut i = 0;
    while i < 3 && i < bytes.len() && bytes[i] == b' ' {
        i += 1;
    }
    let run_start = i;
    while i < bytes.len() && bytes[i] == fence_char {
        i += 1;
    }
    let run_len = i - run_start;
    if run_len < min_run {
        return None;
    }
    while i < bytes.len() && (bytes[i] == b' ' || bytes[i] == b'\t') {
        i += 1;
    }
    if i == bytes.len() {
        Some(run_len)
    } else {
        None
    }
}

/// Phase-2 markdown paste: splice `text` at `cursor` outside any
/// verbatim region.
///
/// Three transforms apply, in order:
///
/// 1. **Canonicalize** (skipped when `internal` is true). Parse `text`
///    as markdown; for every Paragraph node, collapse internal soft-
///    break `\n`s — and the chain-continuation prefix that follows
///    each one — to a single space. Hard breaks (`  \n` / `\\\n`) and
///    block boundaries are preserved as-is. This produces the
///    CommonMark *rendering* of paragraph text (soft break = space),
///    not the editor's invariant form (no soft breaks → all `\n`s are
///    structural). Without this step a hard-wrapped paragraph
///    explodes into one paragraph per source line after
///    `enforce_invariants` promotes every soft `\n` to `\n\n`.
///
/// 2. **Block-boundary padding.** Parse the canonical paste; if its
///    first / last top-level block is non-Paragraph (heading, list,
///    fence, blockquote, …), prepend / append `\n\n` so the construct
///    starts and ends on its own line. The check inspects the
///    cursor's surrounding bytes to avoid double-padding when the
///    splice site already has a fresh block boundary.
///
/// 3. **Chain-prefix injection.** Same helper as
///    [`verbatim_paste`] — every `\n` in the post-padding bytes is
///    followed by the cursor's [`chain_continuation_prefix`]. Nested
///    inside a blockquote, a top-level pasted heading lands as a
///    BQ-wrapped heading rather than escaping the scope.
///
/// [`chain_continuation_prefix`]: analysis::chain_continuation_prefix
#[cfg(test)]
mod fence_indented_code_tests {
    use super::fence_indented_code;

    #[test]
    fn an_indented_block_becomes_a_fenced_one() {
        assert_eq!(
            fence_indented_code("Run this:\n\n    cargo build\n    cargo test\n\nThen go.\n"),
            "Run this:\n\n```\ncargo build\ncargo test\n```\n\nThen go.\n"
        );
    }

    #[test]
    fn the_fence_outruns_the_codes_backticks() {
        assert_eq!(
            fence_indented_code("x\n\n    a ```` b\n"),
            "x\n\n`````\na ```` b\n`````\n"
        );
    }

    #[test]
    fn indented_text_in_a_list_is_not_code() {
        let list = "- item\n\n    continued paragraph\n";
        assert_eq!(fence_indented_code(list), list);
    }

    #[test]
    fn frontmatter_is_metadata_not_code() {
        let yaml = "---\n    title: Hello\n---\n\nBody\n";
        assert_eq!(fence_indented_code(yaml), yaml);
        let toml = "+++\n# a comment\n\n    title = \"Hello\"\n+++\n\nBody\n";
        assert_eq!(fence_indented_code(toml), toml);
        // The body after it is still read.
        assert_eq!(
            fence_indented_code("---\na: b\n---\n\n    code\n"),
            "---\na: b\n---\n\n```\ncode\n```\n"
        );
    }
}

fn markdown_paste(state: EditorState, cursor: usize, text: &str, internal: bool) -> EditorState {
    let canonical = if internal {
        text.to_string()
    } else {
        canonicalize_paste_markdown(text)
    };

    let canonical_tree = crate::parser::parse(&canonical);
    let leading_pad = leading_block_pad(&state.markdown, cursor, &canonical_tree);
    let trailing_pad = trailing_block_pad(&state.markdown, cursor, &canonical_tree);

    let mut padded =
        String::with_capacity(leading_pad.len() + canonical.len() + trailing_pad.len());
    padded.push_str(leading_pad);
    padded.push_str(&canonical);
    padded.push_str(trailing_pad);

    let chain = analysis::enclosing_containers_at(&state.markdown, cursor);
    let chain_prefix = analysis::chain_continuation_prefix(&chain);
    let injected = inject_chain_prefix_on_newlines(&padded, &chain_prefix);

    insert_text(state, &injected)
}

/// Rewrite each top-level indented code block in pasted markdown as a
/// fenced one. The editor renders indented code as a paragraph, so pasted
/// code would otherwise read as prose in the body face; fenced, it is the
/// code block the website would show. The fence outruns any backtick run
/// in the code, so the code cannot close it.
fn fence_indented_code(text: &str) -> String {
    let blocks = crate::parser::indented_code_blocks(text);
    if blocks.is_empty() {
        return text.to_string();
    }
    let mut out = String::with_capacity(text.len() + blocks.len() * 8);
    let mut at = 0;
    for (range, code) in blocks {
        // From the start of the first line: the block's range begins after
        // that line's indent.
        let line_start = text[..range.start].rfind('\n').map_or(0, |i| i + 1);
        out.push_str(&text[at..line_start]);
        let longest_run = code.split(|c| c != '`').map(str::len).max().unwrap_or(0);
        let fence = "`".repeat((longest_run + 1).max(3));
        out.push_str(&fence);
        out.push('\n');
        out.push_str(&code);
        if !code.ends_with('\n') {
            out.push('\n');
        }
        out.push_str(&fence);
        if text[range.clone()].ends_with('\n') {
            out.push('\n');
        }
        at = range.end;
    }
    out.push_str(&text[at..]);
    out
}

/// Parse `text` and replace every paragraph-internal soft-break `\n`
/// (plus the chain continuation prefix that follows it) with a single
/// space. Hard breaks (`  \n` / `\\\n`) survive verbatim. Block
/// boundaries survive verbatim. Verbatim regions (fenced code, block
/// math) survive verbatim.
///
/// Implementation pivots on a pulldown guarantee: `Event::SoftBreak`
/// fires *only* for in-paragraph soft breaks — the `\n` between two
/// content lines of the same Paragraph or tight ListItem. It does
/// *not* fire between sibling list items, between blocks, inside
/// verbatim regions, or for hard breaks (those get
/// `Event::HardBreak`). Our parser lifts SoftBreak events to
/// `NodeKind::SoftBreak` leaves whose range is the `\n` byte. Walking
/// SoftBreak nodes is therefore an exact, parser-blessed enumeration
/// of every soft break in the paste — no byte-level disambiguation
/// needed (and no false positives like collapsing the sibling
/// boundary in `- item 1\n- item 2`).
///
/// For each SoftBreak node, the edit replaces `node.range` (the `\n`)
/// plus the chain continuation prefix immediately after it — `> ` for
/// a BQ paragraph, `  ` for a list item, the alternating composition
/// for nested chains — with a single space. Stripping the prefix is
/// what turns `foo\n> bar` into `foo bar` rather than `foo > bar`
/// (which would leave a literal `>` mid-content). The strip is
/// best-effort: if the bytes after the `\n` don't match the expected
/// prefix (e.g. a lazy continuation), we collapse the `\n` alone and
/// let `enforce_invariants` fix the rest post-splice.
fn canonicalize_paste_markdown(text: &str) -> String {
    let fenced = fence_indented_code(text);
    let text = fenced.as_str();
    let tree = crate::parser::parse(text);
    let bytes = text.as_bytes();
    let mut edits = analysis::SourceEditList::new();
    collect_soft_break_edits(&tree, bytes, text, &mut edits);
    let edits = edits.finish();
    if edits.is_empty() {
        return text.to_string();
    }
    apply_text_edits(text, &edits)
}

fn collect_soft_break_edits(
    nodes: &[crate::syntax::SyntaxNode],
    bytes: &[u8],
    text: &str,
    edits: &mut analysis::SourceEditList,
) {
    for node in nodes {
        if matches!(node.kind, crate::syntax::NodeKind::SoftBreak) {
            let chain = analysis::enclosing_containers_at(text, node.range.start);
            let prefix = analysis::chain_continuation_prefix(&chain);
            let prefix_bytes = prefix.as_bytes();
            let mut end = node.range.end;
            if !prefix_bytes.is_empty()
                && end + prefix_bytes.len() <= bytes.len()
                && &bytes[end..end + prefix_bytes.len()] == prefix_bytes
            {
                end += prefix_bytes.len();
            }
            edits.push(analysis::SourceEdit {
                range: node.range.start..end,
                replacement: " ".to_string(),
            });
        }
        collect_soft_break_edits(&node.children, bytes, text, edits);
    }
}

fn apply_text_edits(text: &str, edits: &[analysis::SourceEdit]) -> String {
    let total_delta: isize = edits
        .iter()
        .map(|e| e.replacement.len() as isize - (e.range.end - e.range.start) as isize)
        .sum();
    let new_len = (text.len() as isize + total_delta).max(0) as usize;
    let mut out = String::with_capacity(new_len);
    let mut last = 0;
    for e in edits {
        out.push_str(&text[last..e.range.start]);
        out.push_str(&e.replacement);
        last = e.range.end;
    }
    out.push_str(&text[last..]);
    out
}

/// Padding bytes to prepend to a canonical paste when its first
/// top-level block is non-Paragraph (heading, list, fence, blockquote,
/// thematic break, display math) and the cursor isn't already at a
/// fresh block boundary.
///
/// Returns `"\n\n"` (full paragraph break), `"\n"` (cursor at end of a
/// non-blank line — needs one more `\n`), or `""` (cursor already at a
/// fresh blank line, or paste starts with a Paragraph that can merge
/// into surrounding content).
fn leading_block_pad(
    buffer: &str,
    cursor: usize,
    canonical_tree: &[crate::syntax::SyntaxNode],
) -> &'static str {
    if !first_top_level_is_block(canonical_tree) {
        return "";
    }
    block_pad_before(buffer.as_bytes(), cursor)
}

/// Symmetric to [`leading_block_pad`] for the trailing edge. Returns
/// the bytes to append after the canonical paste so a trailing
/// non-Paragraph block (e.g. a heading) doesn't fuse into post-cursor
/// content on the same line.
fn trailing_block_pad(
    buffer: &str,
    cursor: usize,
    canonical_tree: &[crate::syntax::SyntaxNode],
) -> &'static str {
    if !last_top_level_is_block(canonical_tree) {
        return "";
    }
    block_pad_after(buffer.as_bytes(), cursor)
}

fn block_pad_before(bytes: &[u8], cursor: usize) -> &'static str {
    if cursor == 0 {
        return "";
    }
    let mut p = cursor;
    let mut newlines = 0;
    while p > 0 && bytes[p - 1] == b'\n' {
        newlines += 1;
        p -= 1;
    }
    if p == 0 {
        // The buffer up to the cursor is entirely `\n`s — treat as a
        // fresh boundary.
        return "";
    }
    match newlines {
        0 => "\n\n",
        1 => "\n",
        _ => "",
    }
}

fn block_pad_after(bytes: &[u8], cursor: usize) -> &'static str {
    if cursor == bytes.len() {
        return "";
    }
    let mut p = cursor;
    let mut newlines = 0;
    while p < bytes.len() && bytes[p] == b'\n' {
        newlines += 1;
        p += 1;
    }
    if p == bytes.len() {
        return "";
    }
    match newlines {
        0 => "\n\n",
        1 => "\n",
        _ => "",
    }
}

/// `true` when the first top-level node in `tree` is a block-level
/// construct that can't merge with a preceding paragraph (heading,
/// list, fence, blockquote, thematic break, display math, image).
fn first_top_level_is_block(tree: &[crate::syntax::SyntaxNode]) -> bool {
    tree.first().is_some_and(is_block_level)
}

/// Symmetric to [`first_top_level_is_block`].
fn last_top_level_is_block(tree: &[crate::syntax::SyntaxNode]) -> bool {
    tree.last().is_some_and(is_block_level)
}

fn is_block_level(node: &crate::syntax::SyntaxNode) -> bool {
    use crate::syntax::NodeKind;
    !matches!(node.kind, NodeKind::Paragraph)
}

fn delete_backward(state: EditorState) -> EditorState {
    if !state.selection.is_collapsed() {
        let (buf, cursor) = delete_selection(&state);
        return EditorState {
            markdown: buf,
            selection: Selection::Cursor(cursor),
            embeds: state.embeds,
        };
    }
    let cursor = state.selection.head();
    if cursor == 0 {
        return state;
    }

    // Embed delete-as-unit: the caret at a mapped `{{ embed N }}` block's
    // trailing edge deletes the whole marker in one step — the block is
    // atomic (its interior is caret-forbidden), so the edge is the only place
    // a delete can address it. Word-delete takes the same one-unit rule.
    if let Some(block) = crate::embed::embed_ending_at(&state.markdown, &state.embeds, cursor) {
        return splice(&state, cursor, block.range.start, block.range.end);
    }

    // Table Backspace at a structural point: an empty body row is
    // deleted; the start of cell k > 0 removes column boundary k
    // table-wide (the exact inverse of typing `|`, so the two
    // round-trip); the start of a body row's first cell hops to the
    // previous row's last cell without deleting (structure
    // protection, like the chain-prefix clamps). Mid-cell positions
    // return `None` and fall through to the generic grapheme delete;
    // the header row's first cell also falls through, so merging the
    // table into the preceding block stays an honest, ordinary edit.
    if let Some(geo) = table_context(&state.markdown, cursor) {
        if let Some(te) = table::backspace_edit(&geo, &state.markdown, cursor) {
            return apply_table_edit(state, te);
        }
        // Delimiter dash floor: deleting the last hyphen of a
        // delimiter cell would silently dissolve the whole table —
        // refuse the grapheme delete (colons stay deletable, so
        // alignment editing is unaffected). Dissolving a table is an
        // explicit act (delete the delimiter row's line), never a
        // keystroke accident.
        let del_start = prev_grapheme_offset(&state.markdown, cursor);
        if table::delimiter_dash_floor(&geo, &state.markdown, &(del_start..cursor)) {
            return state;
        }
    }

    // List-item depth decrease: Backspace right after a marker
    // takes the same path as Shift+Tab — for a top-level item
    // it becomes a paragraph (with the surrounding scope's
    // canonical break ahead of it), and for a nested item it
    // becomes a sibling of its parent. The two gestures share
    // semantics; see `analysis::list_item_dedent_edits`.
    if analysis::cursor_at_item_marker_end(&state.markdown, cursor)
        && let Some(edits) = analysis::list_item_dedent_edits(&state.markdown, cursor)
    {
        return apply_edits(state, &edits);
    }

    // Fence BQ-outdent: Backspace at the byte right before a
    // fenced code block's opener chars unwraps the innermost BQ
    // around the whole fence in one keystroke (rule: "context
    // changes to the first line of the code block apply to the
    // entire code block"). The LI variant is covered by
    // `list_item_dedent_edits` above when the cursor coincides
    // with the LI's marker_end byte.
    if let Some(edits) = analysis::fence_bq_outdent_edits(&state.markdown, cursor) {
        return apply_edits(state, &edits);
    }

    // At a structural boundary, Backspace has two specialized rules.
    // Both first snap forward over any pair interior — that's where a
    // direct cursor placement (e.g. a click on the visually-collapsed
    // paragraph_gap, or a programmatic SetSelection) might land — then
    // inspect the structure ending at the snapped position. Inside a
    // verbatim region (fenced code or block math), `\n`s are literal
    // line separators — fall through to the regular grapheme-delete
    // path instead.
    let bytes = state.markdown.as_bytes();
    if !analysis::is_in_verbatim_region(&state.markdown, cursor) {
        let snapped = analysis::next_allowed_position_with(&state.markdown, &state.embeds, cursor);
        // Blockquote outdent: at the start of a non-first paragraph
        // inside a BQ, Backspace pops one level of nesting from
        // *both halves* of the preceding `\n[prefix]\n[prefix]` pair
        // instead of merging the paragraph with the previous one.
        // Outdenting both halves keeps the pair invariant (depth-D
        // → depth-(D-1) is still a clean balanced pair, and a
        // depth-1 pair becomes a depth-0 `\n\n` break) so the result
        // is never an asymmetric pair the rest of the rules would
        // have to special-case. When the paragraph reaches depth 0
        // the outdent detector returns `None` and the next Backspace
        // falls through to the depth-0 atomic pair delete below,
        // which merges into the previous paragraph as before.
        if let Some((above, below)) = analysis::bq_paragraph_outdent(bytes, snapped) {
            // Apply right-to-left so the earlier range's offsets
            // don't need to be remapped.
            let after_below = splice(&state, cursor, below.start, below.end);
            return splice(
                &after_below,
                after_below.selection.head(),
                above.start,
                above.end,
            );
        }
        // Atomic pair delete at depth 0: when the cursor sits at a
        // top-level `\n\n` paragraph break, Backspace removes the
        // whole pair in one step, merging the two paragraphs.
        if let Some(pair_start) = pair_at_end(bytes, snapped) {
            return splice(&state, cursor, pair_start, snapped);
        }
        // Chain-aware BQ outdent: the BQ-only walker above
        // (`bq_paragraph_outdent`) doesn't see pairs whose prefix
        // includes a list-item continuation indent (e.g.
        // `\n   > \n   > ` for a depth-1 BQ pair inside a `1. `
        // item, or the alternating-chain shape
        // `\n   > \n   >    > ` for `[LI, BQ, LI, BQ]`). Compute the
        // cursor's container chain, build the canonical pair shape
        // for it via [`chain_pair_shape`], and try matching it
        // exactly. When the cursor sits at the end of a chain-aware
        // pair whose chain ends in a `BlockQuote`, drop the innermost
        // BQ scope on the trailing row only — replace the pair with
        // the canonical paragraph-break shape for the *new* chain
        // (chain minus the trailing BQ), which derives from the
        // three-branch [`chain_pair_shape`] rule:
        //
        // - New chain ends in BQ → symmetric `\n[full]\n[full]`
        //   (depth-(D-1) pair; the existing pure-BQ depth-N tests).
        // - New chain has BQ but trails LIs (alternating chain) →
        //   asymmetric `\n[blank]\n[content]` where `blank` is the
        //   prefix through the last BQ and `content` is the full
        //   prefix. This keeps the still-open BQs' markers on the
        //   blank line so pulldown doesn't close intermediate
        //   list-item scopes.
        // - New chain has no BQ (pure LI or empty) → `\n\n[content]`
        //   (top-level paragraph break, LI continuation indent on
        //   the new row only — Path B from
        //   `bugs.md::backspace_on_empty_bq_paragraph_in_li_eats_hidden_chars`).
        let chain = analysis::enclosing_containers_at(&state.markdown, snapped);
        if matches!(
            chain.last(),
            Some(analysis::EnclosingContainer::BlockQuote { .. })
        ) && let Some(pair_start) = analysis::pair_at_end_for_chain(bytes, snapped, &chain)
        {
            let new_chain = &chain[..chain.len() - 1];
            let (blank_prefix, content_prefix) = analysis::chain_pair_shape(new_chain);
            let replacement = format!("\n{blank_prefix}\n{content_prefix}");
            let mut buf = String::with_capacity(
                state.markdown.len() - (snapped - pair_start) + replacement.len(),
            );
            buf.push_str(&state.markdown[..pair_start]);
            buf.push_str(&replacement);
            buf.push_str(&state.markdown[snapped..]);
            let new_cursor = pair_start + replacement.len();
            return EditorState {
                markdown: buf,
                selection: Selection::Cursor(new_cursor),
                embeds: state.embeds,
            };
        }
        // LI-trailing pair (no BQ at the chain's end but possibly BQs
        // earlier): atomic-delete the whole shape so the user doesn't
        // eat hidden prefix bytes one at a time. The forbidden-position
        // predicate (`is_forbidden_position` → `is_list_indent_interior`
        // / `is_chain_pair_interior`) already treats these bytes as
        // pair-interior for navigation; this matches that behavior on
        // the delete path.
        if matches!(
            chain.last(),
            Some(analysis::EnclosingContainer::ListItem(_))
        ) && let Some(pair_start) = analysis::pair_at_end_for_chain(bytes, snapped, &chain)
        {
            return splice(&state, cursor, pair_start, snapped);
        }
    }

    // **Anti-oscillation: in-verbatim "eat the line above" when
    // grapheme-delete would just strip a `\n` between two prefix-only
    // lines.**
    //
    // Inside a deeply-nested verbatim body (fenced code or block-level
    // `$$..$$` math), the cursor often lands right after a `\n` on a
    // line whose content is just BQ markers (the previous repair
    // filled them in). A bare grapheme-delete there removes the `\n`,
    // the line below merges into the line above, `enforce_invariants`
    // re-parses the merged line as a deeper-BQ opener,
    // `normalize_blockquote_prefixes` re-spaces it, and the buffer
    // ends up the same length. The user's keystroke appears to do
    // nothing.
    //
    // When that pattern is detected (cursor inside a verbatim region,
    // sitting at byte `\n+1`, and the *previous* line consists only
    // of BQ markers + whitespace — no content), delete the whole
    // previous line including its `\n`. Forward progress is
    // guaranteed: the line above can't reappear from any normalize
    // pass because its content was empty to begin with.
    if analysis::is_in_verbatim_region(&state.markdown, cursor)
        && cursor > 0
        && bytes[cursor - 1] == b'\n'
    {
        let cursor_line_end = cursor - 1;
        let mut prev_line_start = cursor_line_end;
        while prev_line_start > 0 && bytes[prev_line_start - 1] != b'\n' {
            prev_line_start -= 1;
        }
        if is_prefix_only_line(bytes, prev_line_start, cursor_line_end) {
            return splice(&state, cursor, prev_line_start, cursor);
        }
    }

    // **In-verbatim "delete the prefix-only line" gesture.**
    //
    // When the cursor sits anywhere on a prefix-only line inside a
    // verbatim body (fenced code or block-level `$$..$$` math), the
    // line is purely chain prefix — BQ markers, LI continuation
    // indent — with no content; Backspace removes the entire line
    // including its leading `\n`. Without this, the user has to press
    // Backspace once per byte of hidden prefix to remove an empty
    // body row that to them looks like one keystroke worth of content
    // (the user-reported "deleting invisible, forbidden characters"
    // case in `bugs.md`).
    if analysis::is_in_verbatim_region(&state.markdown, cursor) && cursor > 0 {
        let mut line_start = cursor;
        while line_start > 0 && bytes[line_start - 1] != b'\n' {
            line_start -= 1;
        }
        let mut line_end = cursor;
        while line_end < bytes.len() && bytes[line_end] != b'\n' {
            line_end += 1;
        }
        if line_start > 0
            && line_start < line_end
            && is_prefix_only_line(bytes, line_start, line_end)
        {
            return splice(&state, cursor, line_start - 1, cursor);
        }
    }

    let prev = prev_grapheme_offset(&state.markdown, cursor);
    splice(&state, cursor, prev, cursor)
}

/// `true` when the byte range `[start, end)` consists only of BQ
/// markers (`>`), spaces, and tabs — i.e. the line carries chain
/// continuation prefix and nothing else. A line that ends in any other
/// byte (including fence chars or code body content) is *not*
/// prefix-only; this is conservative on purpose so the in-code
/// "eat the line above" path never deletes user-typed content.
fn is_prefix_only_line(bytes: &[u8], start: usize, end: usize) -> bool {
    if start >= end {
        return false;
    }
    bytes[start..end]
        .iter()
        .all(|&b| b == b'>' || b == b' ' || b == b'\t')
}

fn delete_forward(state: EditorState) -> EditorState {
    if !state.selection.is_collapsed() {
        let (buf, cursor) = delete_selection(&state);
        return EditorState {
            markdown: buf,
            selection: Selection::Cursor(cursor),
            embeds: state.embeds,
        };
    }
    let cursor = state.selection.head();
    if cursor >= state.markdown.len() {
        return state;
    }
    // Embed delete-as-unit (forward twin — see delete_backward).
    if let Some(block) = crate::embed::embed_starting_at(&state.markdown, &state.embeds, cursor) {
        return splice(&state, cursor, block.range.start, block.range.end);
    }

    // Table delete-forward at a cell's content end hops to the next
    // cell's start without deleting — the forward mirror of the
    // protected first-cell Backspace. Mid-cell falls through to the
    // generic grapheme delete, except across the delimiter dash
    // floor (see `delete_backward`).
    if let Some(geo) = table_context(&state.markdown, cursor) {
        if let Some(te) = table::delete_forward_hop(&geo, cursor) {
            return apply_table_edit(state, te);
        }
        let del_end = next_grapheme_offset(&state.markdown, cursor);
        if table::delimiter_dash_floor(&geo, &state.markdown, &(cursor..del_end)) {
            return state;
        }
    }

    let bytes = state.markdown.as_bytes();
    if !analysis::is_in_verbatim_region(&state.markdown, cursor) {
        let snapped = analysis::prev_allowed_position_with(&state.markdown, &state.embeds, cursor);
        if let Some(pair_end) = pair_at_start(bytes, snapped) {
            return splice(&state, cursor, snapped, pair_end);
        }
        // Chain-aware atomic pair delete (forward analog of the
        // backward path in `delete_backward`). See the comment there
        // for why the BQ-only walker above misses LI-wrapped pair
        // shapes.
        let chain = analysis::enclosing_containers_at(&state.markdown, snapped);
        if !chain.is_empty()
            && let Some(pair_end) = analysis::pair_at_start_for_chain(bytes, snapped, &chain)
        {
            return splice(&state, cursor, snapped, pair_end);
        }
    }

    let next = next_grapheme_offset(&state.markdown, cursor);
    splice(&state, cursor, cursor, next)
}

/// Delete from the start of the previous word through the cursor.
/// With a non-collapsed selection, falls through to the normal range
/// delete (matches every other deletion's "selection wins" rule).
///
/// **Chain-prefix floor.** When the cursor's line carries a structural
/// chain prefix (`> ` per BQ level, `- ` / `1. ` / etc on a list-item
/// marker line, marker-width spaces on a list-item continuation line),
/// the word-target is clamped to the line's
/// [`analysis::line_chain_prefix_end`]. Without this clamp,
/// `prev_word_offset` at the start of a BQ paragraph would scan past
/// the `> ` (neither `>` nor space contains alphanumeric, so the
/// word walker treats them as separator and walks past them to the
/// previous word on a previous line) and the splice would delete the
/// BQ marker along with content. Top-level lines have no chain
/// prefix, so the clamp is a no-op there and word-delete crosses
/// `\n` naturally — matching plain-text editor behavior.
fn delete_word_backward(state: EditorState) -> EditorState {
    if !state.selection.is_collapsed() {
        let (buf, cursor) = delete_selection(&state);
        return EditorState {
            markdown: buf,
            selection: Selection::Cursor(cursor),
            embeds: state.embeds,
        };
    }
    let cursor = state.selection.head();
    if cursor == 0 {
        return state;
    }
    // Embed delete-as-unit: the caret at a mapped `{{ embed N }}` block's
    // trailing edge deletes the whole marker in one step — the block is
    // atomic (its interior is caret-forbidden), so the edge is the only place
    // a delete can address it. Word-delete takes the same one-unit rule.
    if let Some(block) = crate::embed::embed_ending_at(&state.markdown, &state.embeds, cursor) {
        return splice(&state, cursor, block.range.start, block.range.end);
    }
    let mut target = prev_word_offset(&state.markdown, cursor);
    let prefix_end = analysis::line_chain_prefix_end(&state.markdown, cursor);
    let line_start = line_start_offset(&state.markdown, cursor);
    if prefix_end > line_start && target < prefix_end {
        target = prefix_end;
    }
    // Table floor: word-delete never crosses the cursor's cell —
    // the between-cell chrome is structure, not words (the cell
    // analog of the chain-prefix floor above) — and never crosses
    // the delimiter dash floor (see `delete_backward`).
    if let Some(geo) = table_context(&state.markdown, cursor) {
        if let Some((r, c)) = geo.cell_at(cursor) {
            let cell_start = geo.rows[r].cells[c].start;
            if cursor >= cell_start && target < cell_start {
                target = cell_start;
            }
        }
        if table::delimiter_dash_floor(&geo, &state.markdown, &(target..cursor)) {
            return state;
        }
    }
    if target >= cursor {
        return state;
    }
    splice(&state, cursor, target, cursor)
}

/// Forward analog of [`delete_word_backward`] — delete from the cursor
/// through the end of the next word.
///
/// **Next-line chain-prefix floor.** When the word-target lies past
/// the cursor's line end *and* the next line carries a chain prefix,
/// the target is clamped to the cursor's line end so the splice
/// doesn't eat the next line's `> ` / `- ` / continuation indent.
/// Top-level next lines have no chain prefix, so word-delete crosses
/// `\n` and devours the next line's word naturally.
fn delete_word_forward(state: EditorState) -> EditorState {
    if !state.selection.is_collapsed() {
        let (buf, cursor) = delete_selection(&state);
        return EditorState {
            markdown: buf,
            selection: Selection::Cursor(cursor),
            embeds: state.embeds,
        };
    }
    let cursor = state.selection.head();
    if cursor >= state.markdown.len() {
        return state;
    }
    // Embed delete-as-unit (forward twin — see delete_backward).
    if let Some(block) = crate::embed::embed_starting_at(&state.markdown, &state.embeds, cursor) {
        return splice(&state, cursor, block.range.start, block.range.end);
    }
    let mut target = next_word_offset(&state.markdown, cursor);
    let cursor_line_end = line_end_offset(&state.markdown, cursor);
    if target > cursor_line_end {
        let next_line_start = cursor_line_end + 1;
        if next_line_start <= state.markdown.len() {
            let next_prefix_end = analysis::line_chain_prefix_end(&state.markdown, next_line_start);
            if next_prefix_end > next_line_start {
                target = cursor_line_end;
            }
        }
    }
    // Table ceiling: word-delete never crosses the cursor's cell
    // (forward mirror of the floor in `delete_word_backward`), nor
    // the delimiter dash floor.
    if let Some(geo) = table_context(&state.markdown, cursor) {
        if let Some((r, c)) = geo.cell_at(cursor) {
            let cell_end = geo.rows[r].cells[c].end;
            if cursor <= cell_end && target > cell_end {
                target = cell_end;
            }
        }
        if table::delimiter_dash_floor(&geo, &state.markdown, &(cursor..target)) {
            return state;
        }
    }
    if target <= cursor {
        return state;
    }
    splice(&state, cursor, cursor, target)
}

/// Delete from the cursor back to the *visible content edge* of the
/// current line — past every byte the renderer treats as chain chrome
/// (BQ `> ` markers, list-item markers on the marker line,
/// list-continuation indent on continuation lines) but before any byte
/// the user thinks of as content.
///
/// At top level (no chain) the floor degenerates to the raw line
/// start, matching the macOS plain-text Cmd+Backspace convention.
/// Inside a BQ paragraph, list item, or nested combination, the chain
/// prefix survives and only the user's content disappears — see
/// [`analysis::line_chain_prefix_end`] for the per-container rules.
///
/// No-op when the cursor already sits at the content edge.
fn delete_to_line_start(state: EditorState) -> EditorState {
    if !state.selection.is_collapsed() {
        let (buf, cursor) = delete_selection(&state);
        return EditorState {
            markdown: buf,
            selection: Selection::Cursor(cursor),
            embeds: state.embeds,
        };
    }
    let cursor = state.selection.head();
    let prefix_end = analysis::line_chain_prefix_end(&state.markdown, cursor);
    if prefix_end >= cursor {
        return state;
    }
    splice(&state, cursor, prefix_end, cursor)
}

/// Delete from the cursor forward to the end of the current line
/// (the byte right before its terminating `\n`, if any). Forward
/// analog of [`delete_to_line_start`]; the line `\n` itself is left
/// in place so the surrounding block structure stays intact.
///
/// No chain-prefix concerns: the deletion is bounded by `\n` and
/// therefore never reaches into the next line's prefix bytes.
fn delete_to_line_end(state: EditorState) -> EditorState {
    if !state.selection.is_collapsed() {
        let (buf, cursor) = delete_selection(&state);
        return EditorState {
            markdown: buf,
            selection: Selection::Cursor(cursor),
            embeds: state.embeds,
        };
    }
    let cursor = state.selection.head();
    let target = line_end_offset(&state.markdown, cursor);
    if target <= cursor {
        return state;
    }
    splice(&state, cursor, cursor, target)
}

/// Splice out `[del_start, del_end)` from `markdown` and re-anchor the
/// cursor relative to the deletion. Caller-supplied `cursor` is the
/// current head; the returned state collapses any range selection to a
/// cursor (which is fine for our delete callers — they all operate on
/// collapsed selections after the range-delete-and-return early exit).
fn splice(state: &EditorState, cursor: usize, del_start: usize, del_end: usize) -> EditorState {
    let markdown = &state.markdown;
    let mut buf = String::with_capacity(markdown.len() - (del_end - del_start));
    buf.push_str(&markdown[..del_start]);
    buf.push_str(&markdown[del_end..]);
    let new_cursor = if cursor <= del_start {
        cursor
    } else if cursor < del_end {
        del_start
    } else {
        cursor - (del_end - del_start)
    };
    EditorState {
        markdown: buf,
        selection: Selection::Cursor(new_cursor),
        embeds: state.embeds.clone(),
    }
}

fn set_selection(state: EditorState, sel: Selection) -> EditorState {
    let len = state.markdown.len();
    let normalized = match sel {
        Selection::Cursor(p) => Selection::Cursor(clamp(p, len)),
        Selection::Range { anchor, head } => {
            let a = clamp(anchor, len);
            let h = clamp(head, len);
            if a == h {
                Selection::Cursor(h)
            } else {
                Selection::Range { anchor: a, head: h }
            }
        }
    };
    let on_boundaries = snap_selection_to_char_boundaries(&state.markdown, normalized);
    // Mouse clicks and host SetSelection calls feed offsets that may
    // land on a forbidden pair interior — most often a synthetic empty
    // paragraph between two real blocks, whose `display_to_source`
    // anchors at the block's source-range start (which is the pair
    // interior). Using the prev-comparison rule here would flip the
    // cursor between two adjacent allowed positions every time a
    // `MouseMoveEvent` re-feeds the same offset, because each call
    // sees the previously-snapped position as `prev`. Nearest-allowed
    // is idempotent: same input → same output.
    let final_sel = match on_boundaries {
        Selection::Cursor(p) => Selection::Cursor(analysis::nearest_allowed_position_with(
            &state.markdown,
            &state.embeds,
            p,
        )),
        Selection::Range { anchor, head } => {
            let a = analysis::nearest_allowed_position_with(&state.markdown, &state.embeds, anchor);
            let h = analysis::nearest_allowed_position_with(&state.markdown, &state.embeds, head);
            if a == h {
                Selection::Cursor(h)
            } else {
                Selection::Range { anchor: a, head: h }
            }
        }
    };
    EditorState {
        selection: final_sel,
        ..state
    }
}

#[derive(Debug, Clone, Copy)]
enum Move {
    Left,
    Right,
    Up,
    Down,
    LineStart,
    LineEnd,
    DocStart,
    DocEnd,
    /// Cursor jumps to the start of the previous word (Unicode word
    /// boundary segments containing at least one alphanumeric char).
    WordLeft,
    /// Cursor jumps to the end of the next word. Symmetric with
    /// [`Move::WordLeft`].
    WordRight,
}

fn move_(state: EditorState, direction: Move, extending: bool) -> EditorState {
    let head = state.selection.head();
    let new_head = match direction {
        Move::Left => prev_grapheme_offset(&state.markdown, head),
        Move::Right => next_grapheme_offset(&state.markdown, head),
        Move::Up => move_vertical(&state.markdown, head, -1),
        Move::Down => move_vertical(&state.markdown, head, 1),
        // Home is content-edge biased: when the raw line-start is a
        // forbidden position (cursor sits inside the line's hidden
        // continuation prefix — the leading `> > ` / list indent), we
        // search *forward* to the visible content edge of the same
        // line rather than letting the post-move forbidden-snap walk
        // backward across the previous `\n`. The forward scan stops at
        // the first allowed byte, which by construction is at most
        // `line_end` (line-end is always allowed); so a line composed
        // entirely of hidden prefix bytes lands at the line terminus
        // and Home never crosses a `\n`.
        Move::LineStart => analysis::next_allowed_position_with(
            &state.markdown,
            &state.embeds,
            line_start_offset(&state.markdown, head),
        ),
        Move::LineEnd => line_end_offset(&state.markdown, head),
        Move::DocStart => 0,
        Move::DocEnd => state.markdown.len(),
        Move::WordLeft => prev_word_offset(&state.markdown, head),
        Move::WordRight => next_word_offset(&state.markdown, head),
    };

    let new_sel = if extending {
        let anchor = match state.selection {
            Selection::Cursor(p) => p,
            Selection::Range { anchor, .. } => anchor,
        };
        if anchor == new_head {
            Selection::Cursor(new_head)
        } else {
            Selection::Range {
                anchor,
                head: new_head,
            }
        }
    } else if !state.selection.is_collapsed() {
        // Collapse to the appropriate edge (the natural direction the user
        // is moving toward) instead of jumping past the selection.
        match direction {
            Move::Left | Move::WordLeft | Move::Up | Move::LineStart | Move::DocStart => {
                Selection::Cursor(state.selection.lower_bound())
            }
            Move::Right | Move::WordRight | Move::Down | Move::LineEnd | Move::DocEnd => {
                Selection::Cursor(state.selection.upper_bound())
            }
        }
    } else {
        Selection::Cursor(new_head)
    };

    EditorState {
        selection: snap_selection_to_char_boundaries(&state.markdown, new_sel),
        ..state
    }
}

fn snap_to_char_boundary(text: &str, pos: usize) -> usize {
    let len = text.len();
    if pos >= len {
        return len;
    }
    let mut p = pos;
    while p > 0 && !text.is_char_boundary(p) {
        p -= 1;
    }
    p
}

fn snap_selection_to_char_boundaries(text: &str, sel: Selection) -> Selection {
    match sel {
        Selection::Cursor(p) => Selection::Cursor(snap_to_char_boundary(text, p)),
        Selection::Range { anchor, head } => Selection::Range {
            anchor: snap_to_char_boundary(text, anchor),
            head: snap_to_char_boundary(text, head),
        },
    }
}

fn prev_grapheme_offset(text: &str, pos: usize) -> usize {
    if pos == 0 {
        return 0;
    }
    let mut last = 0usize;
    for (idx, _) in text[..pos.min(text.len())].grapheme_indices(true) {
        last = idx;
    }
    last
}

fn next_grapheme_offset(text: &str, pos: usize) -> usize {
    let len = text.len();
    if pos >= len {
        return len;
    }
    let mut iter = text[pos..].grapheme_indices(true);
    iter.next();
    if let Some((idx, _)) = iter.next() {
        pos + idx
    } else {
        len
    }
}

/// Byte position of the start of the previous "word" relative to `pos`,
/// per Unicode word-boundary segmentation (UAX #29 via
/// `unicode-segmentation`). The "previous word" is the most recent
/// segment ending at or before `pos` that contains at least one
/// alphanumeric char; intervening punctuation / whitespace segments
/// are skipped so a cursor sitting after `"foo,  "` jumps back to the
/// `f` of `foo`, not into the comma or one of the spaces.
///
/// Returns `0` when `pos` is at start of buffer or the entire prefix
/// is non-word content (Option+Left from the start of a leading
/// whitespace / punctuation run lands at byte 0).
fn prev_word_offset(text: &str, pos: usize) -> usize {
    let pos = pos.min(text.len());
    if pos == 0 {
        return 0;
    }
    let mut last_word_start = 0;
    for (idx, seg) in text[..pos].split_word_bound_indices() {
        if seg.chars().any(|c| c.is_alphanumeric()) {
            last_word_start = idx;
        }
    }
    last_word_start
}

/// Byte position of the end of the next "word" relative to `pos`,
/// symmetric to [`prev_word_offset`]. Skips any non-word segments
/// (whitespace, punctuation) starting at `pos` and lands at the end
/// of the next segment that contains at least one alphanumeric char.
///
/// Returns `text.len()` when `pos` is at end of buffer or no word-ish
/// segment follows the cursor.
fn next_word_offset(text: &str, pos: usize) -> usize {
    let pos = pos.min(text.len());
    if pos >= text.len() {
        return text.len();
    }
    for (idx, seg) in text[pos..].split_word_bound_indices() {
        if seg.chars().any(|c| c.is_alphanumeric()) {
            return pos + idx + seg.len();
        }
    }
    text.len()
}

fn line_start_offset(text: &str, pos: usize) -> usize {
    let bytes = text.as_bytes();
    let pos = pos.min(text.len());
    let mut start = pos;
    while start > 0 && bytes[start - 1] != b'\n' {
        start -= 1;
    }
    start
}

fn line_end_offset(text: &str, pos: usize) -> usize {
    let bytes = text.as_bytes();
    let len = bytes.len();
    let mut end = pos.min(len);
    while end < len && bytes[end] != b'\n' {
        end += 1;
    }
    end
}

/// Vertical navigation, aware of phantom `\n`-bounded segments.
///
/// `line_start_offset` slices the buffer at every `\n`, so a structural
/// `\n\n` pair shows up as two adjacent zero-length "lines" with the
/// pair interior as the start of the second. That position is forbidden
/// (no visible row to land on), and `text.split('\n')` doesn't know it.
/// We test specifically for [`line_is_phantom`] rather than the general
/// `is_forbidden_position` so we *only* skip phantom no-row segments
/// — list-item line-start bytes are also forbidden (they collapse onto
/// the line's content edge), but the line itself is a real visible row
/// and Up/Down should land on it.
fn move_vertical(text: &str, pos: usize, direction: i32) -> usize {
    let bytes = text.as_bytes();
    let line_start = line_start_offset(text, pos);
    let column = pos - line_start;
    if direction < 0 {
        let mut probe = line_start;
        loop {
            if probe == 0 {
                return 0;
            }
            let prev_line_end = probe - 1;
            let prev_line_start = line_start_offset(text, prev_line_end);
            if line_is_phantom(bytes, prev_line_start) {
                probe = prev_line_start;
                continue;
            }
            let prev_line_len = prev_line_end - prev_line_start;
            let target = prev_line_start + column.min(prev_line_len);
            return snap_within_line(text, target, prev_line_start, prev_line_end);
        }
    } else {
        let mut probe = line_end_offset(text, pos);
        loop {
            if probe >= text.len() {
                return text.len();
            }
            let next_line_start = probe + 1;
            if line_is_phantom(bytes, next_line_start) {
                probe = line_end_offset(text, next_line_start);
                continue;
            }
            let next_line_end = line_end_offset(text, next_line_start);
            let next_line_len = next_line_end - next_line_start;
            let target = next_line_start + column.min(next_line_len);
            return snap_within_line(text, target, next_line_start, next_line_end);
        }
    }
}

/// Snap a `move_vertical` target byte to the nearest cursor-allowed
/// position inside the row `[line_start, line_end]`. The raw target is
/// `line_start + source-byte column`, which on a BQ / list line lands
/// inside the hidden chain prefix bytes (forbidden positions). Naively
/// returning the raw target would defer to `avoid_forbidden_positions`,
/// which uses the *direction of motion* to pick prev- vs next-allowed
/// — and Up arrow's "moving backward" direction snaps backward across
/// the line boundary into a row above, undoing the move. Snapping
/// within the current line keeps the cursor on the row the user
/// arrowed onto and picks the closest visible column instead.
///
/// Forward-first preference: prefer walking toward `line_end` over
/// `line_start`. The row's content edge typically sits at or after the
/// raw target (chain prefix is to the left, content to the right), so
/// forward-first lands at the natural visible column. If forward
/// search exhausts the line without finding an allowed byte, walk
/// backward as a fallback. The final fallback is `line_start`
/// (returned even if forbidden) so the function is always total —
/// `avoid_forbidden_positions` will then resolve the unreachable case
/// via the standard direction rule.
fn snap_within_line(text: &str, target: usize, line_start: usize, line_end: usize) -> usize {
    let target = snap_to_char_boundary(text, target);
    let rules = analysis::CursorRules::new(text, &crate::embed::EmbedMap::default());
    for p in target..=line_end {
        if !rules.is_forbidden(p) {
            return p;
        }
    }
    let mut p = target;
    while p > line_start {
        p -= 1;
        if !rules.is_forbidden(p) {
            return p;
        }
    }
    line_start
}

/// `true` when the line containing `line_start` is a phantom (no
/// rendered row in the editor's output). Used by [`move_vertical`] to
/// skip past `\n\n`-pair interiors in both top-level and chain-aware
/// (BQ / LI-wrapped-BQ) configurations.
///
/// **Why check the line terminator, not the line start.** At top level
/// a phantom line is a zero-length line, so `line_start == line_end`
/// and the two checks agree. Inside a BQ pair-run, though, every
/// prefix-only `> ` line has an interior `line_start` — including the
/// SYNTHETIC empty paragraph that the renderer paints as a visible
/// row between two paragraph breaks. The line's terminator (`\n` at
/// `line_end`, or end-of-buffer for the last line) is the canonical
/// pair boundary that *is* allowed for that synth row, and is the
/// cursor's natural resting position at "end of empty BQ line".
/// Testing the terminator means a synth row gets recognized as
/// visible and Up/Down correctly stops on it.
///
/// Phantom rows in a multi-pair run still have interior terminators
/// (the `\n` at offset 3, 9, … inside `> a\n> \n> \n> \n> b`), so this
/// rule cleanly distinguishes "row that visually exists" from "row
/// pulldown emits but the renderer collapses into a paragraph_gap".
fn line_is_phantom(bytes: &[u8], line_start: usize) -> bool {
    let len = bytes.len();
    let mut line_end = line_start.min(len);
    while line_end < len && bytes[line_end] != b'\n' {
        line_end += 1;
    }
    analysis::is_paragraph_break_interior(bytes, line_end)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn st(s: &str, cursor: usize) -> EditorState {
        EditorState {
            markdown: s.into(),
            selection: Selection::Cursor(cursor),
            ..Default::default()
        }
    }

    /// A keystroke canonicalizes the whole document, so its cost grows
    /// with the document, but no faster: 64 times the blocks may take at
    /// most eight times 64 the time, where a cost growing with the square of
    /// the document takes 4,096. The margin is wide because a loaded machine
    /// slows work on a large document more than on a small one (shared
    /// caches, slower cores); the sizes are far apart so a square still
    /// lands far beyond it.
    #[test]
    fn a_keystroke_costs_time_linear_in_the_document() {
        // A short edit can fit between preemptions while every long edit
        // gets interrupted. Charge this synchronous update only for CPU
        // time on this thread, excluding other tests running in parallel.
        #[cfg(any(target_os = "linux", target_os = "macos"))]
        let now = || {
            use rustix::time::{ClockId, clock_gettime};
            let time = clock_gettime(ClockId::ThreadCPUTime);
            std::time::Duration::new(time.tv_sec as u64, time.tv_nsec as u32)
        };
        #[cfg(not(any(target_os = "linux", target_os = "macos")))]
        let now = std::time::Instant::now;

        type Shape = fn(usize) -> String;
        let shapes: [(&str, Shape); 6] = [
            ("fenced code", |n| "```\ncode\n```\n\n".repeat(n)),
            ("block math", |n| "$$\nx\n$$\n\n".repeat(n)),
            ("a list", |n| "1. item\n".repeat(n)),
            ("a quoted list", |n| "> - a\n".repeat(n)),
            ("blank quote lines", |n| {
                format!("> a\n{}> b\n", "> \n".repeat(4 * n))
            }),
            ("footnotes", |n| {
                (0..n).map(|i| format!("[^{i}]\n\n[^{i}]: n\n\n")).collect()
            }),
        ];
        for (name, shape) in shapes {
            let states = [250, 16_000].map(|n| {
                let src = shape(n);
                st(&src, src.len() / 2)
            });
            // The fastest of each, measured in turn so a slow stretch
            // reaches both sizes alike.
            let mut fastest = [std::time::Duration::MAX; 2];
            for _ in 0..3 {
                for (state, fastest) in states.iter().zip(&mut fastest) {
                    let start = now();
                    update(state.clone(), EditorEvent::InsertText("x".into()));
                    *fastest = (*fastest).min(now() - start);
                }
            }
            let [small, large] = fastest;
            assert!(
                large < small * 8 * 64,
                "{name}: {small:?} for 250 blocks, {large:?} for 16,000"
            );
        }
    }

    #[test]
    fn insert_text_at_cursor() {
        let s = update(st("ab", 1), EditorEvent::InsertText("X".into()));
        assert_eq!(s.markdown, "aXb");
        assert_eq!(s.selection, Selection::Cursor(2));
    }

    #[test]
    fn frontmatter_edits_verbatim_and_keeps_its_lines() {
        let source = "---\na: 1\nb: 2\n---\n\nBody";

        let s = update(
            st(source, source.len()),
            EditorEvent::InsertText("!".into()),
        );
        assert_eq!(s.markdown, "---\na: 1\nb: 2\n---\n\nBody!");

        // Enter on a key's line is a literal newline, with nothing promoted.
        let s = update(st(source, 8), EditorEvent::InsertNewline);
        assert_eq!(s.markdown, "---\na: 1\n\nb: 2\n---\n\nBody");
        assert_eq!(s.selection, Selection::Cursor(9));
        let s = update(s, EditorEvent::InsertText("c: 3".into()));
        assert_eq!(s.markdown, "---\na: 1\nc: 3\nb: 2\n---\n\nBody");

        // Markdown syntax typed inside stays text.
        let s = update(st(source, 8), EditorEvent::InsertText(" # **x**".into()));
        assert_eq!(s.markdown, "---\na: 1 # **x**\nb: 2\n---\n\nBody");
    }

    #[test]
    fn insert_newline_promotes_to_paragraph_break() {
        // Enter in the middle of a paragraph creates a paragraph break, not a
        // soft break — the post-pass enforces the invariant.
        let s = update(st("abc", 1), EditorEvent::InsertNewline);
        assert_eq!(s.markdown, "a\n\nbc");
        // Cursor was at 2 in "a\nbc"; the inserted second `\n` shifts it to 3
        // so it stays "right after the break, before 'b'".
        assert_eq!(s.selection, Selection::Cursor(3));
    }

    #[test]
    fn insert_text_replaces_selection() {
        let initial = EditorState {
            markdown: "abcdef".into(),
            selection: Selection::range(1, 4),
            ..Default::default()
        };
        let s = update(initial, EditorEvent::InsertText("XX".into()));
        assert_eq!(s.markdown, "aXXef");
        assert_eq!(s.selection, Selection::Cursor(3));
    }

    #[test]
    fn delete_backward_removes_one_grapheme() {
        let s = update(st("abc", 2), EditorEvent::DeleteBackward);
        assert_eq!(s.markdown, "ac");
        assert_eq!(s.selection, Selection::Cursor(1));
    }

    #[test]
    fn delete_backward_handles_multibyte() {
        let s = update(st("héllo", 3), EditorEvent::DeleteBackward);
        assert_eq!(s.markdown, "hllo");
        assert_eq!(s.selection, Selection::Cursor(1));
    }

    #[test]
    fn delete_forward_removes_one_grapheme() {
        let s = update(st("abc", 1), EditorEvent::DeleteForward);
        assert_eq!(s.markdown, "ac");
        assert_eq!(s.selection, Selection::Cursor(1));
    }

    #[test]
    fn delete_at_start_is_a_noop() {
        let s = update(st("abc", 0), EditorEvent::DeleteBackward);
        assert_eq!(s.markdown, "abc");
        assert_eq!(s.selection, Selection::Cursor(0));
    }

    #[test]
    fn move_left_steps_one_grapheme() {
        let s = update(st("ab", 2), EditorEvent::MoveLeft);
        assert_eq!(s.selection, Selection::Cursor(1));
    }

    #[test]
    fn move_right_at_end_clamps() {
        let s = update(st("ab", 2), EditorEvent::MoveRight);
        assert_eq!(s.selection, Selection::Cursor(2));
    }

    #[test]
    fn move_left_with_selection_collapses_to_lower_bound() {
        let initial = EditorState {
            markdown: "abcdef".into(),
            selection: Selection::range(1, 4),
            ..Default::default()
        };
        let s = update(initial, EditorEvent::MoveLeft);
        assert_eq!(s.selection, Selection::Cursor(1));
    }

    #[test]
    fn extend_right_grows_selection() {
        let s = update(st("abcd", 1), EditorEvent::ExtendRight);
        assert_eq!(s.selection, Selection::range(1, 2));
    }

    #[test]
    fn line_start_and_end() {
        // Use already-normalized markdown so move geometry isn't perturbed
        // by the post-pass promoting a soft break.
        let text = "abc\n\ndef";
        let s = update(st(text, 6), EditorEvent::MoveLineStart);
        assert_eq!(s.selection, Selection::Cursor(5));
        let s = update(st(text, 6), EditorEvent::MoveLineEnd);
        assert_eq!(s.selection, Selection::Cursor(8));
    }

    #[test]
    fn move_up_preserves_column_when_possible() {
        // Two soft-wrapped lines coupled by a hard break. MoveUp from
        // column 2 of "ghij" lands on column 2 of "abcdef" → 'c' at offset
        // 2. (Paragraph-break-separated lines are tested separately —
        // crossing the empty inter-paragraph line is its own concern.)
        let text = "abcdef  \nghij";
        let s = update(st(text, 11), EditorEvent::MoveUp);
        assert_eq!(s.selection, Selection::Cursor(2));
    }

    #[test]
    fn document_start_and_end() {
        let text = "abc\n\ndef";
        let s = update(st(text, 6), EditorEvent::MoveDocumentStart);
        assert_eq!(s.selection, Selection::Cursor(0));
        let s = update(st(text, 0), EditorEvent::MoveDocumentEnd);
        assert_eq!(s.selection, Selection::Cursor(8));
    }

    #[test]
    fn set_selection_clamps_oob() {
        let s = update(
            st("abc", 0),
            EditorEvent::SetSelection(Selection::Cursor(99)),
        );
        assert_eq!(s.selection, Selection::Cursor(3));
    }
}

// ---------------------------------------------------------------------------
// Invariant tests — the no-soft-breaks rule + the smart-delete UX layered on
// top of it. If you're tempted to add a special-case check somewhere in the
// editor, write it as a test here first; the post-pass should be doing the
// work.
// ---------------------------------------------------------------------------

#[cfg(test)]
mod invariant_tests {
    use super::*;

    fn st(s: &str, cursor: usize) -> EditorState {
        EditorState {
            markdown: s.into(),
            selection: Selection::Cursor(cursor),
            ..Default::default()
        }
    }

    fn assert_no_soft_breaks(md: &str) {
        let bytes = md.as_bytes();
        for p in 0..bytes.len() {
            assert!(
                !is_soft_break(bytes, p),
                "soft break at byte {} in {:?}",
                p,
                md
            );
        }
    }

    // ---- Direct enforce_invariants tests --------------------------------------

    #[test]
    fn lone_newline_between_words_is_promoted() {
        let s = enforce_invariants(st("ab\ncd", 0));
        assert_eq!(s.markdown, "ab\n\ncd");
        assert_no_soft_breaks(&s.markdown);
    }

    #[test]
    fn paragraph_break_already_in_source_is_unchanged() {
        let original = st("ab\n\ncd", 4);
        let s = enforce_invariants(original.clone());
        assert_eq!(s, original);
    }

    #[test]
    fn long_newline_run_is_unchanged() {
        // Paragraph break + 2 empty paragraphs.
        let original = st("ab\n\n\n\ncd", 0);
        let s = enforce_invariants(original.clone());
        assert_eq!(s, original);
    }

    #[test]
    fn leading_newline_left_alone() {
        // CommonMark trims leading whitespace; a single leading `\n` is
        // benign and shouldn't surprise the user with a structural change.
        let s = enforce_invariants(st("\nab", 0));
        assert_eq!(s.markdown, "\nab");
    }

    #[test]
    fn trailing_newline_left_alone() {
        let s = enforce_invariants(st("ab\n", 3));
        assert_eq!(s.markdown, "ab\n");
    }

    #[test]
    fn hard_break_with_trailing_spaces_is_left_alone() {
        let s = enforce_invariants(st("ab  \ncd", 0));
        assert_eq!(s.markdown, "ab  \ncd");
    }

    #[test]
    fn hard_break_with_backslash_is_left_alone() {
        let s = enforce_invariants(st("ab\\\ncd", 0));
        assert_eq!(s.markdown, "ab\\\ncd");
    }

    #[test]
    fn multiple_lone_newlines_all_promoted_in_one_pass() {
        let s = enforce_invariants(st("a\nb\nc\nd", 0));
        assert_eq!(s.markdown, "a\n\nb\n\nc\n\nd");
        assert_no_soft_breaks(&s.markdown);
    }

    #[test]
    fn cursor_at_promotion_site_shifts_with_following_content() {
        // Cursor was right before 'c' in "ab\ncd"; after promotion it
        // should still be right before 'c' (not stranded mid-break).
        let s = enforce_invariants(st("ab\ncd", 3));
        assert_eq!(s.markdown, "ab\n\ncd");
        assert_eq!(s.selection, Selection::Cursor(4));
    }

    #[test]
    fn cursor_before_promotion_site_unchanged() {
        // Cursor before the soft break shouldn't move.
        let s = enforce_invariants(st("ab\ncd", 1));
        assert_eq!(s.selection, Selection::Cursor(1));
    }

    #[test]
    fn range_selection_endpoints_both_remapped() {
        let s = enforce_invariants(EditorState {
            markdown: "ab\ncd".into(),
            selection: Selection::range(0, 5),
            ..Default::default()
        });
        assert_eq!(s.markdown, "ab\n\ncd");
        assert_eq!(s.selection, Selection::range(0, 6));
    }

    // ---- Insert / paste flows --------------------------------------------------

    #[test]
    fn second_enter_at_paragraph_boundary_adds_another_pair() {
        // Pairs model: each Enter inserts `\n\n`. Two Enters mid-content
        // gives 4 `\n`s between content = paragraph break + 1 empty.
        let s1 = update(st("abcd", 2), EditorEvent::InsertNewline);
        assert_eq!(s1.markdown, "ab\n\ncd");
        assert_eq!(s1.selection, Selection::Cursor(4));

        let s2 = update(s1, EditorEvent::InsertNewline);
        assert_eq!(s2.markdown, "ab\n\n\n\ncd");
        assert_no_soft_breaks(&s2.markdown);
    }

    #[test]
    fn paste_with_lone_newlines_normalizes_to_paragraphs() {
        let s = update(
            st("", 0),
            EditorEvent::InsertText("line1\nline2\nline3".into()),
        );
        assert_eq!(s.markdown, "line1\n\nline2\n\nline3");
        assert_no_soft_breaks(&s.markdown);
    }

    #[test]
    fn paste_with_existing_paragraph_breaks_preserved() {
        let s = update(st("", 0), EditorEvent::InsertText("a\n\nb\n\nc".into()));
        assert_eq!(s.markdown, "a\n\nb\n\nc");
    }

    #[test]
    fn paste_with_mixed_content_normalized() {
        let s = update(st("", 0), EditorEvent::InsertText("a\nb\n\nc\nd".into()));
        assert_eq!(s.markdown, "a\n\nb\n\nc\n\nd");
        assert_no_soft_breaks(&s.markdown);
    }

    #[test]
    fn paste_preserving_trailing_newline() {
        // README-style content often ends with a `\n`. Don't surprise the
        // user with an extra empty paragraph at the bottom.
        let s = update(st("", 0), EditorEvent::InsertText("hello\n".into()));
        assert_eq!(s.markdown, "hello\n");
    }

    // ---- Phase 1: verbatim paste (Scenario 1 from AGENTS.md paste design) -----
    //
    // Cursor sits inside a fenced code block or block `$$..$$` math.
    // Paste must preserve `\n`s verbatim (no soft-break promotion),
    // inject the cursor's chain continuation prefix on each `\n`, and
    // widen the enclosing fence if the pasted bytes contain a run of
    // fence chars that would otherwise close it.

    fn paste(text: &str) -> EditorEvent {
        EditorEvent::Paste {
            text: text.into(),
            internal: false,
        }
    }

    #[test]
    fn paste_into_top_level_fence_preserves_newlines() {
        // Pasted `\n`s are line separators inside the fence, not
        // paragraph-break candidates — the normalize pass must not
        // promote them.
        let s = update(st("```\n\n```", 4), paste("a\nb\nc"));
        assert_eq!(s.markdown, "```\na\nb\nc\n```");
        // Cursor lands at the end of the inserted bytes.
        assert_eq!(s.selection, Selection::Cursor(9));
    }

    #[test]
    fn paste_into_top_level_fence_replaces_selection() {
        // Selection inside the fence body is dropped first, then the
        // verbatim splice lands at the deletion site.
        let init = EditorState {
            markdown: "```\nABCD\n```".into(),
            selection: Selection::range(5, 7),
            ..Default::default()
        };
        let s = update(init, paste("X\nY"));
        assert_eq!(s.markdown, "```\nAX\nYD\n```");
        assert_eq!(s.selection, Selection::Cursor(8));
    }

    #[test]
    fn paste_into_fence_widens_when_pasted_run_matches() {
        // Pasted `` ``` `` would close the enclosing triple-backtick
        // fence. Widen opener and closer to 4 backticks so the pasted
        // run lives in the body as literal text.
        let s = update(st("```\n\n```", 4), paste("```"));
        assert_eq!(s.markdown, "````\n```\n````");
    }

    #[test]
    fn paste_into_fence_widens_to_max_run_plus_one() {
        // Pasted bytes contain a 5-backtick run. Widen to 6 so the
        // pasted run can't terminate the fence.
        let s = update(st("```\n\n```", 4), paste("`````"));
        assert_eq!(s.markdown, "``````\n`````\n``````");
    }

    #[test]
    fn paste_into_fence_no_widen_for_shorter_run() {
        // 2-backtick run inside a 3-backtick fence is just body text.
        let s = update(st("```\n\n```", 4), paste("``"));
        assert_eq!(s.markdown, "```\n``\n```");
    }

    #[test]
    fn paste_into_fence_no_widen_for_unterminated_closer_pattern() {
        // 3-backtick run followed by non-whitespace on the same line
        // isn't a valid closer (closer line must be only fence chars +
        // optional trailing whitespace). Don't widen.
        let s = update(st("```\n\n```", 4), paste("```rust"));
        assert_eq!(s.markdown, "```\n```rust\n```");
    }

    #[test]
    fn paste_into_tilde_fence_widens_only_tilde_runs() {
        // Tilde fences widen against `~`, not against `` ` ``.
        let s = update(st("~~~\n\n~~~", 4), paste("~~~"));
        assert_eq!(s.markdown, "~~~~\n~~~\n~~~~");
        // Backticks inside a tilde fence are unrelated to the
        // delimiter and never trigger widening.
        let s = update(st("~~~\n\n~~~", 4), paste("```"));
        assert_eq!(s.markdown, "~~~\n```\n~~~");
    }

    #[test]
    fn paste_into_unterminated_fence_widens_opener_only() {
        // Unterminated fence has only an opener delimiter — widen it
        // alone. The fence body still extends to EOF.
        let s = update(st("```\n", 4), paste("```"));
        assert_eq!(s.markdown, "````\n```");
    }

    #[test]
    fn paste_into_bq_wrapped_fence_injects_chain_prefix() {
        // Depth-1 blockquote-wrapped fence. Every `\n` in pasted bytes
        // needs a `"> "` prefix so continuation lines stay inside the
        // BQ scope. Without this, line 2 of the pasted content would
        // escape the blockquote.
        let s = update(st("> ```\n> \n> ```", 8), paste("a\nb"));
        assert_eq!(s.markdown, "> ```\n> a\n> b\n> ```");
    }

    #[test]
    fn paste_into_bq_wrapped_fence_widens_chain_prefixed() {
        // The closer check strips the chain prefix before measuring
        // the fence-char run, matching what pulldown does. A pasted
        // line of `"```"` inside a BQ fence at depth 1 lands as
        // `"> ```"` after injection — pulldown would see that as a
        // valid closer line (chain prefix stripped first), so we
        // widen.
        let s = update(st("> ```\n> \n> ```", 8), paste("```"));
        assert_eq!(s.markdown, "> ````\n> ```\n> ````");
    }

    #[test]
    fn paste_into_li_wrapped_fence_injects_marker_indent() {
        // List-item-wrapped fence at top-level item: each `\n` in
        // pasted bytes carries the LI's continuation indent (two
        // spaces for `- `) so the body stays inside the item.
        let init = EditorState {
            markdown: "- ```\n  \n  ```".into(),
            selection: Selection::Cursor(8),
            ..Default::default()
        };
        let s = update(init, paste("a\nb"));
        assert_eq!(s.markdown, "- ```\n  a\n  b\n  ```");
    }

    #[test]
    fn paste_into_display_math_preserves_newlines_no_widen() {
        // Block `$$..$$` math is verbatim like a fence, but `$$` has
        // no longer form — no widening, just inject chain prefix on
        // `\n` and splice verbatim.
        let s = update(st("$$\n\n$$", 3), paste("a\nb"));
        assert_eq!(s.markdown, "$$\na\nb\n$$");
    }

    // ---- Phase 2: markdown paste (Scenario 2 from AGENTS.md paste design) ----
    //
    // Cursor is outside any verbatim region. Pasted text is parsed
    // and canonicalized: paragraph-internal soft breaks collapse to
    // spaces (CommonMark rendering), hard breaks survive, block
    // boundaries get `\n\n` padding when needed, and the cursor's
    // chain continuation prefix is injected on every `\n` so the
    // paste stays inside any enclosing BQ / LI scope.

    #[test]
    fn paste_hard_wrapped_paragraph_collapses_to_one_paragraph() {
        // The canonical case: a paragraph hard-wrapped at 80 columns
        // shouldn't explode into N paragraphs. CommonMark renders
        // each internal `\n` as a space; the editor's paste path
        // matches.
        let s = update(st("", 0), paste("line1\nline2\nline3"));
        assert_eq!(s.markdown, "line1 line2 line3");
    }

    #[test]
    fn paste_preserves_existing_paragraph_breaks() {
        let s = update(st("", 0), paste("a\n\nb\n\nc"));
        assert_eq!(s.markdown, "a\n\nb\n\nc");
    }

    #[test]
    fn paste_preserves_hard_breaks() {
        // `  \n` and `\\\n` are deliberate in-paragraph line breaks
        // and must survive the canonicalize pass.
        let s = update(st("", 0), paste("foo  \nbar"));
        assert_eq!(s.markdown, "foo  \nbar");
    }

    #[test]
    fn paste_heading_mid_paragraph_splits_paragraph() {
        // Cursor mid-paragraph; paste starts with a heading. The
        // leading-pad pass prepends `\n\n` so the heading lands on
        // its own line. The trailing-pad pass appends `\n\n` so the
        // post-cursor content doesn't fuse into the heading text.
        let s = update(st("before after", 7), paste("# heading"));
        assert_eq!(s.markdown, "before \n\n# heading\n\nafter");
    }

    #[test]
    fn paste_paragraph_mid_paragraph_merges() {
        // Pasting a plain paragraph into the middle of another
        // paragraph just splices the text — the soft-break-to-space
        // canonicalization is the merge mechanism.
        let s = update(st("before after", 7), paste("middle"));
        assert_eq!(s.markdown, "before middleafter");
    }

    #[test]
    fn paste_into_blockquote_keeps_content_in_scope() {
        // Top-level paste into a depth-1 BQ. The pasted plain
        // paragraph inherits the BQ's chain prefix on its trailing
        // edge (none here — no embedded `\n`s — so the splice is a
        // raw concat).
        let init = EditorState {
            markdown: "> existing".into(),
            selection: Selection::Cursor(10),
            ..Default::default()
        };
        let s = update(init, paste("more"));
        assert_eq!(s.markdown, "> existingmore");
    }

    #[test]
    fn paste_blockquote_into_blockquote_nests() {
        // The user pastes `"> quoted"` while sitting inside another
        // blockquote. The pasted BQ gets nested one level deeper.
        // The leading pad gives the nested BQ its own block break;
        // chain-prefix injection adds the outer `"> "` on every
        // continuation row of the paste.
        let init = EditorState {
            markdown: "> outer".into(),
            selection: Selection::Cursor(7),
            ..Default::default()
        };
        let s = update(init, paste("> quoted"));
        assert_eq!(s.markdown, "> outer\n> \n> > quoted");
    }

    #[test]
    fn paste_nested_list_into_list_item_nests_deeper() {
        // Cursor is at the end of a top-level list item; paste is
        // itself a list. The pasted list gets nested under the
        // cursor's item via chain-prefix injection.
        let init = EditorState {
            markdown: "- outer".into(),
            selection: Selection::Cursor(7),
            ..Default::default()
        };
        let s = update(init, paste("- inner"));
        assert_eq!(s.markdown, "- outer\n\n  - inner");
    }

    #[test]
    fn paste_internal_skips_canonicalization() {
        // `internal: true` (clipboard sentinel match) keeps the bytes
        // verbatim — they're already canonical, so re-parsing would
        // round the structure. Paragraphs separated by `\n\n` round
        // trip exactly.
        let s = update(
            st("", 0),
            EditorEvent::Paste {
                text: "foo\n\nbar".into(),
                internal: true,
            },
        );
        assert_eq!(s.markdown, "foo\n\nbar");
    }

    #[test]
    fn paste_internal_does_not_collapse_lone_newlines() {
        // External pastes collapse `line1\nline2` to "line1 line2"
        // (CommonMark soft-break rule). Internal pastes assume the
        // bytes are already canonical, so a lone `\n` survives —
        // `enforce_invariants` then promotes it to `\n\n` because
        // the internal flag *skips canonicalization*, not the
        // post-invariants. This is the deliberate divergence: the
        // sentinel says "trust these bytes," but the global
        // no-soft-breaks invariant still applies post-splice.
        let s = update(
            st("", 0),
            EditorEvent::Paste {
                text: "line1\nline2".into(),
                internal: true,
            },
        );
        assert_eq!(s.markdown, "line1\n\nline2");
    }

    #[test]
    fn paste_preserves_backslash_escapes() {
        // `\*literal-asterisk\*` is a CommonMark escape — the bytes
        // must survive canonicalization byte-for-byte so the editor's
        // escape-resolver can dim / reveal them per cursor position.
        let s = update(st("", 0), paste("hello \\*world\\*"));
        assert_eq!(s.markdown, "hello \\*world\\*");
    }

    #[test]
    fn paste_preserves_entity_references() {
        // Same survival requirement for HTML entity references.
        let s = update(st("", 0), paste("foo &copy; bar"));
        assert_eq!(s.markdown, "foo &copy; bar");
    }

    #[test]
    fn paste_bq_paragraph_into_top_level_collapses_continuation() {
        // The pasted `"> foo\n> bar"` is one BQ paragraph in
        // CommonMark — soft break between content lines. Canonicalize
        // strips the `\n> ` between them and emits a single-line BQ
        // paragraph.
        let s = update(st("", 0), paste("> foo\n> bar"));
        assert_eq!(s.markdown, "> foo bar");
    }

    #[test]
    fn paste_sibling_list_items_stay_separate() {
        // Regression: pulldown emits `\n` between two ListItem nodes
        // as a sibling boundary, *not* as a SoftBreak event. The
        // SoftBreak-node walk only collapses true in-paragraph soft
        // breaks, so the inter-item `\n` survives and the two items
        // remain distinct.
        let s = update(st("", 0), paste("- item 1\n- item 2"));
        assert_eq!(s.markdown, "- item 1\n- item 2");
    }

    #[test]
    fn paste_sibling_paragraphs_in_blockquote_stay_separate() {
        // Same shape inside a BQ: two paragraphs separated by the
        // chain-aware blank-line pair are sibling blocks, not one
        // soft-broken paragraph.
        let s = update(st("", 0), paste("> para1\n>\n> para2"));
        assert_eq!(s.markdown, "> para1\n>\n> para2");
    }

    #[test]
    fn paste_list_item_lazy_continuation_collapses() {
        // Pasted `"- foo\n  bar"` is one list item; `  bar` is the
        // continuation. Canonicalize emits `- foo bar`.
        let s = update(st("", 0), paste("- foo\n  bar"));
        assert_eq!(s.markdown, "- foo bar");
    }

    // ---- Phase 3a: paste-as-plain-text (Scenario 3a from AGENTS.md
    //      paste design) -----------------------------------------------------
    //
    // User-triggered alternative to the markdown-canonicalize path.
    // Bytes splice raw: no parse, no soft-break collapse, no block
    // padding. `\n` becomes a paragraph break (chain-aware,
    // post-`enforce_invariants`). Inside a verbatim region the plain
    // semantics reduce to verbatim semantics.

    fn paste_plain(text: &str) -> EditorEvent {
        EditorEvent::PastePlain { text: text.into() }
    }

    #[test]
    fn paste_plain_promotes_newlines_to_paragraph_breaks() {
        // The marquee Phase 3a behavior: lines stay as separate
        // paragraphs instead of being collapsed onto one row. This is
        // exactly the opposite of Phase 2's
        // `paste_hard_wrapped_paragraph_collapses_to_one_paragraph`.
        let s = update(st("", 0), paste_plain("line1\nline2\nline3"));
        assert_eq!(s.markdown, "line1\n\nline2\n\nline3");
    }

    #[test]
    fn paste_plain_does_not_collapse_soft_breaks() {
        // Even content pulldown would parse as one Paragraph with two
        // SoftBreaks (the Phase 2 collapse case) stays as three
        // paragraphs under PastePlain.
        let s = update(st("", 0), paste_plain("hard\nwrapped\nparagraph"));
        assert_eq!(s.markdown, "hard\n\nwrapped\n\nparagraph");
    }

    #[test]
    fn paste_plain_preserves_existing_paragraph_breaks() {
        // Idempotent on already-canonical input.
        let s = update(st("", 0), paste_plain("a\n\nb\n\nc"));
        assert_eq!(s.markdown, "a\n\nb\n\nc");
    }

    #[test]
    fn paste_plain_into_blockquote_keeps_content_in_scope() {
        // Inside a BQ, `enforce_invariants`'s chain-aware
        // `promote_soft_breaks` lifts each lone `\n` into the depth-1
        // pair shape `\n> \n> ` so the new paragraphs stay inside the
        // BQ.
        let init = EditorState {
            markdown: "> existing".into(),
            selection: Selection::Cursor(10),
            ..Default::default()
        };
        let s = update(init, paste_plain("\nmore"));
        assert_eq!(s.markdown, "> existing\n> \n> more");
    }

    #[test]
    fn paste_plain_inside_fence_falls_through_to_verbatim() {
        // Plain semantics inside a fence reduce to verbatim — literal
        // `\n` separators, chain prefix injected. Same shape as
        // regular Paste inside a fence.
        let s = update(st("```\n\n```", 4), paste_plain("a\nb"));
        assert_eq!(s.markdown, "```\na\nb\n```");
    }

    #[test]
    fn paste_plain_inside_fence_widens_on_conflicting_run() {
        // Phase-1's fence widening applies via the verbatim_paste
        // fall-through — PastePlain inside a fence still bumps the
        // enclosing delimiter if pasted bytes would close it.
        let s = update(st("```\n\n```", 4), paste_plain("```"));
        assert_eq!(s.markdown, "````\n```\n````");
    }

    #[test]
    fn paste_plain_does_not_pre_escape_markdown_markers() {
        // PastePlain splices raw — markdown markers in the pasted
        // bytes are *not* escaped. Pasting `"# heading"` lands as
        // literal source `"# heading"`, which pulldown will then
        // parse as a heading. The contract is "splice raw," not
        // "render as literal text." Users who want literal rendering
        // can escape at the source.
        let s = update(st("", 0), paste_plain("# heading"));
        assert_eq!(s.markdown, "# heading");
    }

    #[test]
    fn paste_plain_ignores_clipboard_sentinel() {
        // Regular Paste with internal=true would skip canonicalization
        // but still apply Phase 2 padding. PastePlain ignores the
        // metadata entirely — the user-triggered plain semantics win.
        // The event-level shape doesn't carry an `internal` flag, so
        // there's nothing to ignore *in routing* — but verify that
        // PastePlain output matches regardless of whether the same
        // bytes would have come from an internal copy.
        let s = update(st("", 0), paste_plain("foo\nbar"));
        assert_eq!(s.markdown, "foo\n\nbar");
    }

    #[test]
    fn paste_plain_replaces_active_selection() {
        let init = EditorState {
            markdown: "before MIDDLE after".into(),
            selection: Selection::range(7, 13),
            ..Default::default()
        };
        let s = update(init, paste_plain("X\nY"));
        assert_eq!(s.markdown, "before X\n\nY after");
    }

    #[test]
    fn paste_code_fence_preserves_internal_newlines() {
        // The pasted text contains a fenced code block. Its body's
        // `\n`s are literal line separators, not soft breaks. The
        // walker only touches Paragraph nodes, so the fence body is
        // untouched.
        let s = update(st("", 0), paste("```\na\nb\nc\n```"));
        assert_eq!(s.markdown, "```\na\nb\nc\n```");
    }

    #[test]
    fn shift_enter_emits_hard_break_in_middle() {
        let s = update(st("abcd", 2), EditorEvent::InsertLineBreak);
        assert_eq!(s.markdown, "ab  \ncd");
        assert_no_soft_breaks(&s.markdown);
    }

    // ---- Pairs model: Enter inserts `\n\n`, typing on trailing empty
    //      preserves visible empty count without any prepend trick ----------

    #[test]
    fn enter_inserts_two_newlines_at_end_of_paragraph() {
        let s = update(st("p1", 2), EditorEvent::InsertNewline);
        assert_eq!(s.markdown, "p1\n\n");
        assert_eq!(s.selection, Selection::Cursor(4));
    }

    #[test]
    fn second_enter_at_end_of_paragraph_grows_to_two_pairs() {
        let s = update(st("p1", 2), EditorEvent::InsertNewline);
        let s = update(s, EditorEvent::InsertNewline);
        // Two Enters from end: source is two `\n\n` units → 2 trailing
        // empties when rendered (`T / 2 = 2`).
        assert_eq!(s.markdown, "p1\n\n\n\n");
        assert_eq!(s.selection, Selection::Cursor(6));
    }

    #[test]
    fn typing_at_end_of_two_enter_run_preserves_visible_empty() {
        // 2 Enters from "p1" → `p1\n\n\n\n` (3 rows: p1 + 2 empties).
        // Typing X → `p1\n\n\n\nX`, which renders as p1 + 1 inter empty
        // + X = 3 rows. Visible-row count preserved without any
        // editor-side prepend.
        let mut s = st("p1", 2);
        s = update(s, EditorEvent::InsertNewline);
        s = update(s, EditorEvent::InsertNewline);
        s = update(s, EditorEvent::InsertText("X".into()));
        assert_eq!(s.markdown, "p1\n\n\n\nX");
    }

    #[test]
    fn typing_at_single_trailing_newline_promotes_via_enforce() {
        // A *single* trailing `\n` (anomalous in the pairs model — not
        // produced by Enter — but possible via paste of "p1\n").
        // Typing X gives `p1\nX`; the soft `\n` is then promoted to
        // `\n\n` by `enforce_invariants`. The user sees 0 empties → 0
        // empties. Stable.
        let s = update(st("p1\n", 3), EditorEvent::InsertText("X".into()));
        assert_eq!(s.markdown, "p1\n\nX");
    }

    #[test]
    fn typing_after_trailing_hard_break_fills_the_continuation_line() {
        // After Shift+Enter from end of "ab", source is "ab  \n" with a
        // hard break. The renderer shows that as a paragraph with two
        // visible lines (content + empty trailing). Typing X just fills
        // the continuation line — no extra paragraph injected.
        let s = update(st("ab  \n", 5), EditorEvent::InsertText("X".into()));
        assert_eq!(s.markdown, "ab  \nX");
    }

    #[test]
    fn enter_at_trailing_empty_adds_one_more_pair() {
        // Pressing Enter from a trailing-empty position extends the run
        // by one pair (one more visible empty).
        let s = update(st("p1\n\n", 4), EditorEvent::InsertNewline);
        assert_eq!(s.markdown, "p1\n\n\n\n");
    }

    #[test]
    fn shift_enter_inserts_a_hard_break_not_a_pair() {
        // Shift+Enter is the *line-break* keystroke (in-paragraph), not
        // a paragraph break, so it stays at one `\n`.
        let s = update(st("p1\n\n", 4), EditorEvent::InsertLineBreak);
        assert_eq!(s.markdown, "p1\n\n  \n");
    }

    #[test]
    fn typing_at_end_of_doc_without_trailing_newlines_appends_directly() {
        let s = update(st("p1", 2), EditorEvent::InsertText("X".into()));
        assert_eq!(s.markdown, "p1X");
    }

    #[test]
    fn typing_in_doc_of_only_newlines_does_not_promote() {
        // No content before the trailing run, so this is leading-only.
        // Inserting X gives `\n\nX` — the leading pair is L=2 → 1 leading
        // empty above X.
        let s = update(st("\n\n", 2), EditorEvent::InsertText("X".into()));
        assert_eq!(s.markdown, "\n\nX");
    }

    // ---- Backspace at paragraph boundaries ------------------------------------

    #[test]
    fn backspace_at_start_of_second_paragraph_merges() {
        // Cursor right before 'c' in "ab\n\ncd" — pressing backspace at the
        // start of the "cd" paragraph collapses the break.
        let s = update(st("ab\n\ncd", 4), EditorEvent::DeleteBackward);
        assert_eq!(s.markdown, "abcd");
        assert_eq!(s.selection, Selection::Cursor(2));
    }

    #[test]
    fn backspace_inside_two_newline_run_merges() {
        // Cursor sat between the two `\n`s of a paragraph break (a position
        // a click could land on). Backspace still merges the paragraphs in
        // one keystroke rather than feeling like a no-op.
        let s = update(st("ab\n\ncd", 3), EditorEvent::DeleteBackward);
        assert_eq!(s.markdown, "abcd");
        assert_eq!(s.selection, Selection::Cursor(2));
    }

    #[test]
    fn backspace_through_odd_run_normalizes_via_pair_delete_plus_promotion() {
        // Source `ab\n\n\ncd` is anomalous in the pairs model (3 `\n`s,
        // odd). Backspace removes a pair, leaving `ab\ncd` — one stray
        // `\n` mid-content. `enforce_invariants` promotes that to
        // `\n\n`. Net effect: ends up as a regular paragraph break.
        let s = update(st("ab\n\n\ncd", 5), EditorEvent::DeleteBackward);
        assert_eq!(s.markdown, "ab\n\ncd");
        assert_no_soft_breaks(&s.markdown);
    }

    #[test]
    fn backspace_through_empty_paragraphs_drops_one_pair_at_a_time() {
        // Pairs model: source `ab\n\n\n\ncd` is paragraph break + 1 empty.
        // Each backspace deletes a pair (= one paragraph "unit"). First
        // press removes the empty; second press collapses the break.
        let s = update(st("ab\n\n\n\ncd", 6), EditorEvent::DeleteBackward);
        assert_eq!(s.markdown, "ab\n\ncd");
        let s = update(s, EditorEvent::DeleteBackward);
        assert_eq!(s.markdown, "abcd");
    }

    #[test]
    fn backspace_through_three_empty_paragraphs_drops_one_pair_at_a_time() {
        // Source `ab\n\n\n\n\n\ncd` is paragraph break + 2 empties.
        let s = update(st("ab\n\n\n\n\n\ncd", 8), EditorEvent::DeleteBackward);
        assert_eq!(s.markdown, "ab\n\n\n\ncd");
        let s = update(s, EditorEvent::DeleteBackward);
        assert_eq!(s.markdown, "ab\n\ncd");
        let s = update(s, EditorEvent::DeleteBackward);
        assert_eq!(s.markdown, "abcd");
    }

    #[test]
    fn backspace_at_trailing_newline_drops_one() {
        let s = update(st("ab\n", 3), EditorEvent::DeleteBackward);
        assert_eq!(s.markdown, "ab");
        assert_eq!(s.selection, Selection::Cursor(2));
    }

    #[test]
    fn backspace_at_leading_paragraph_break_removes_a_pair() {
        // Pairs model: a leading run of 2 `\n`s is one leading empty.
        // Backspace at the start of the first content paragraph removes
        // the entire pair (the empty above it).
        let s = update(st("\n\nab", 2), EditorEvent::DeleteBackward);
        assert_eq!(s.markdown, "ab");
        assert_no_soft_breaks(&s.markdown);
    }

    // ---- Delete-forward symmetric -------------------------------------------

    #[test]
    fn delete_forward_at_end_of_first_paragraph_merges() {
        let s = update(st("ab\n\ncd", 2), EditorEvent::DeleteForward);
        assert_eq!(s.markdown, "abcd");
        assert_eq!(s.selection, Selection::Cursor(2));
    }

    #[test]
    fn delete_forward_inside_two_newline_run_merges() {
        let s = update(st("ab\n\ncd", 3), EditorEvent::DeleteForward);
        assert_eq!(s.markdown, "abcd");
        assert_eq!(s.selection, Selection::Cursor(2));
    }

    #[test]
    fn delete_forward_through_empty_paragraph_drops_one() {
        let s = update(st("ab\n\n\ncd", 2), EditorEvent::DeleteForward);
        assert_eq!(s.markdown, "ab\n\ncd");
        // Cursor stayed in place; deletion happened to the right.
        assert_eq!(s.selection, Selection::Cursor(2));
    }

    // ---- Range selection deletion -------------------------------------------

    #[test]
    fn selection_replacing_paragraph_break_with_text() {
        let initial = EditorState {
            markdown: "ab\n\ncd".into(),
            selection: Selection::range(1, 5),
            ..Default::default()
        };
        let s = update(initial, EditorEvent::InsertText("X".into()));
        assert_eq!(s.markdown, "aXd");
    }

    #[test]
    fn selection_deleting_one_newline_of_break_repromotes() {
        // The user selected exactly one `\n` of a `\n\n` break and pressed
        // delete. The post-pass promotes the lone `\n` back, so the doc is
        // unchanged but the cursor is somewhere sensible. (UX could be
        // smarter here, but consistency-of-source is the load-bearing
        // property; we won't ship a doc with a soft break in it.)
        let initial = EditorState {
            markdown: "ab\n\ncd".into(),
            selection: Selection::range(2, 3),
            ..Default::default()
        };
        let s = update(initial, EditorEvent::DeleteForward);
        assert_eq!(s.markdown, "ab\n\ncd");
        assert_no_soft_breaks(&s.markdown);
    }

    // ---- Hard breaks --------------------------------------------------------

    #[test]
    fn hard_break_with_typed_content_after_stays_intact() {
        let s1 = update(st("ab", 2), EditorEvent::InsertLineBreak);
        assert_eq!(s1.markdown, "ab  \n");
        let s2 = update(s1, EditorEvent::InsertText("X".into()));
        assert_eq!(s2.markdown, "ab  \nX");
        assert_no_soft_breaks(&s2.markdown);
    }

    #[test]
    fn deleting_one_trailing_space_of_hard_break_promotes_to_paragraph_break() {
        // The user backspaced over one of the trailing spaces, so the
        // sequence is no longer a hard break. The lone `\n` becomes a soft
        // break, and the post-pass turns the break into a paragraph break.
        // This is a deliberate, documented behavior: we never silently
        // ship a soft break.
        let s = update(st("ab  \nX", 4), EditorEvent::DeleteBackward);
        assert_eq!(s.markdown, "ab \n\nX");
        assert_no_soft_breaks(&s.markdown);
    }

    // ---- Movement doesn't introduce soft breaks ----------------------------

    #[test]
    fn navigation_events_preserve_already_clean_markdown() {
        let starts = [
            "ab\n\ncd",
            "ab\n\n\ncd",
            "ab  \ncd",
            "ab\\\ncd",
            "\n\nab",
            "ab\n",
        ];
        for src in starts {
            for evt in [
                EditorEvent::MoveLeft,
                EditorEvent::MoveRight,
                EditorEvent::MoveLineStart,
                EditorEvent::MoveLineEnd,
                EditorEvent::MoveDocumentStart,
                EditorEvent::MoveDocumentEnd,
            ] {
                let s = update(st(src, src.len() / 2), evt);
                assert_eq!(s.markdown, src, "navigation altered markdown {src:?}");
                assert_no_soft_breaks(&s.markdown);
            }
        }
    }

    // ---- Stress / fuzz-ish ---------------------------------------------------

    #[test]
    fn typing_pause_typing_preserves_invariant() {
        // Insert "a" → Enter → "b" → Enter → "c". Each step's output is
        // re-validated.
        let mut s = st("", 0);
        let steps: &[EditorEvent] = &[
            EditorEvent::InsertText("a".into()),
            EditorEvent::InsertNewline,
            EditorEvent::InsertText("b".into()),
            EditorEvent::InsertNewline,
            EditorEvent::InsertText("c".into()),
        ];
        for evt in steps {
            s = update(s, evt.clone());
            assert_no_soft_breaks(&s.markdown);
        }
        assert_eq!(s.markdown, "a\n\nb\n\nc");
    }

    #[test]
    fn alternating_insert_and_delete_preserves_invariant() {
        let mut s = st("hello world", 5);
        let steps = [
            EditorEvent::InsertNewline,
            EditorEvent::DeleteBackward,
            EditorEvent::InsertNewline,
            EditorEvent::InsertNewline,
            EditorEvent::DeleteBackward,
            EditorEvent::DeleteForward,
        ];
        for evt in steps {
            s = update(s, evt);
            assert_no_soft_breaks(&s.markdown);
        }
    }
}

// ---------------------------------------------------------------------------
// Forbidden-position invariant — the cursor must never sit inside a
// structural `\n\n` pair. Pair interiors are visually unreachable (the
// pair renders as one row), and typing there would split the pair into a
// stray odd-length newline run. Every state transition in `update()` runs
// the post-pass that snaps offending cursors away, with the snap
// direction determined by where the cursor came from.
// ---------------------------------------------------------------------------

#[cfg(test)]
mod forbidden_position_tests {
    use super::*;
    use crate::analysis::is_forbidden_position;

    fn st(s: &str, cursor: usize) -> EditorState {
        EditorState {
            markdown: s.into(),
            selection: Selection::Cursor(cursor),
            embeds: crate::embed::EmbedMap::default(),
        }
    }

    fn assert_no_forbidden(state: &EditorState) {
        let positions: Vec<usize> = match state.selection {
            Selection::Cursor(p) => vec![p],
            Selection::Range { anchor, head } => vec![anchor, head],
        };
        for p in positions {
            assert!(
                !is_forbidden_position(&state.markdown, p),
                "selection endpoint {p} is forbidden in {:?}",
                state.markdown
            );
        }
    }

    // ---- The detector itself -----------------------------------------

    #[test]
    fn paragraph_break_interior_is_forbidden() {
        let src = "p1\n\np2";
        assert!(is_forbidden_position(src, 3));
        assert!(!is_forbidden_position(src, 0));
        assert!(!is_forbidden_position(src, 2));
        assert!(!is_forbidden_position(src, 4));
        assert!(!is_forbidden_position(src, 6));
    }

    #[test]
    fn between_two_pairs_is_allowed() {
        // `p1\n\n\n\np2`: 4-newline run = 2 pairs. Position 4 is the
        // boundary between the two pairs (allowed), positions 3 and 5
        // are pair interiors (forbidden).
        let src = "p1\n\n\n\np2";
        assert!(is_forbidden_position(src, 3));
        assert!(!is_forbidden_position(src, 4));
        assert!(is_forbidden_position(src, 5));
    }

    #[test]
    fn six_newline_run_alternates_forbidden_and_allowed() {
        let src = "p1\n\n\n\n\n\np2";
        assert!(is_forbidden_position(src, 3));
        assert!(!is_forbidden_position(src, 4));
        assert!(is_forbidden_position(src, 5));
        assert!(!is_forbidden_position(src, 6));
        assert!(is_forbidden_position(src, 7));
        assert!(!is_forbidden_position(src, 8)); // start of p2
    }

    #[test]
    fn leading_pair_interior_is_forbidden() {
        let src = "\n\nab";
        assert!(is_forbidden_position(src, 1));
        assert!(!is_forbidden_position(src, 0));
        assert!(!is_forbidden_position(src, 2));
    }

    #[test]
    fn hard_break_alone_has_no_forbidden_positions() {
        // `ab  \n` — single hard break, no structural pair.
        let src = "ab  \n";
        for p in 0..=src.len() {
            assert!(
                !is_forbidden_position(src, p),
                "p={p} unexpectedly forbidden"
            );
        }
    }

    #[test]
    fn hard_break_followed_by_structural_pair_only_marks_pair_interior() {
        // `ab  \n\n\ncd` — hard break (\n at 4) + 2 structural \n's
        // (positions 5, 6). The structural pair is [5, 7). Position 6
        // is the pair interior (forbidden); the hard-break \n doesn't
        // pull position 5 into being forbidden because the back-walk
        // stops at the hard-break terminator.
        let src = "ab  \n\n\ncd";
        assert!(!is_forbidden_position(src, 5));
        assert!(is_forbidden_position(src, 6));
        assert!(!is_forbidden_position(src, 7));
    }

    #[test]
    fn backslash_hard_break_treated_same() {
        // `ab\\\n\n\ncd` — backslash + \n is a hard break; same shape.
        let src = "ab\\\n\n\ncd";
        // bytes: a(0) b(1) \\(2) \n(3) \n(4) \n(5) c(6) d(7)
        // Hard-break \n at 3 (preceded by \\ at 2). Structural pair
        // [4, 6); interior is 5.
        assert!(!is_forbidden_position(src, 4));
        assert!(is_forbidden_position(src, 5));
        assert!(!is_forbidden_position(src, 6));
    }

    #[test]
    fn doc_edges_are_never_forbidden() {
        let src = "\n\n";
        assert!(!is_forbidden_position(src, 0));
        assert!(!is_forbidden_position(src, src.len()));
    }

    // ---- Movement directional snapping --------------------------------

    #[test]
    fn right_arrow_skips_paragraph_break_interior() {
        let s = update(st("p1\n\np2", 2), EditorEvent::MoveRight);
        assert_eq!(s.selection, Selection::Cursor(4));
        assert_no_forbidden(&s);
    }

    #[test]
    fn left_arrow_skips_paragraph_break_interior() {
        let s = update(st("p1\n\np2", 4), EditorEvent::MoveLeft);
        assert_eq!(s.selection, Selection::Cursor(2));
        assert_no_forbidden(&s);
    }

    #[test]
    fn right_arrow_through_extra_pair_lands_at_inter_pair_boundary() {
        // `p1\n\n\n\np2` — Right from end of p1 (byte 2) skips byte 3
        // (forbidden) and lands at byte 4 (between the two pairs,
        // allowed; visually on the empty row).
        let s = update(st("p1\n\n\n\np2", 2), EditorEvent::MoveRight);
        assert_eq!(s.selection, Selection::Cursor(4));
        assert_no_forbidden(&s);
    }

    #[test]
    fn left_arrow_through_extra_pair_lands_at_inter_pair_boundary() {
        let s = update(st("p1\n\n\n\np2", 6), EditorEvent::MoveLeft);
        assert_eq!(s.selection, Selection::Cursor(4));
        assert_no_forbidden(&s);
    }

    #[test]
    fn right_arrow_off_inter_pair_boundary_lands_at_next_real_block() {
        // From the inter-pair boundary (byte 4), Right would land at
        // byte 5 (forbidden, interior of pair 2). Snap forward → 6
        // (start of p2).
        let s = update(st("p1\n\n\n\np2", 4), EditorEvent::MoveRight);
        assert_eq!(s.selection, Selection::Cursor(6));
        assert_no_forbidden(&s);
    }

    #[test]
    fn left_arrow_off_inter_pair_boundary_lands_at_prev_real_block() {
        let s = update(st("p1\n\n\n\np2", 4), EditorEvent::MoveLeft);
        assert_eq!(s.selection, Selection::Cursor(2));
        assert_no_forbidden(&s);
    }

    #[test]
    fn down_from_first_paragraph_skips_break_to_second() {
        // `p1\n\np2` MoveDown from byte 0: target byte 3 (forbidden).
        // Snap forward → byte 4 (start of p2).
        let s = update(st("p1\n\np2", 0), EditorEvent::MoveDown);
        assert_eq!(s.selection, Selection::Cursor(4));
        assert_no_forbidden(&s);
    }

    #[test]
    fn up_from_second_paragraph_skips_break_to_first() {
        // `move_vertical` skips the phantom (forbidden) line between
        // paragraphs and preserves column 0, so Up from start of p2
        // lands at start of p1, not at end-of-p1 like a simple
        // post-snap would produce.
        let s = update(st("p1\n\np2", 4), EditorEvent::MoveUp);
        assert_eq!(s.selection, Selection::Cursor(0));
        assert_no_forbidden(&s);
    }

    #[test]
    fn down_from_first_paragraph_lands_on_visible_empty_row() {
        // `p1\n\n\n\np2` MoveDown from p1@0: target → 3 (forbidden) →
        // snap forward to 4. Byte 4 is on the empty row (synthetic
        // empty has range 3..5).
        let s = update(st("p1\n\n\n\np2", 0), EditorEvent::MoveDown);
        assert_eq!(s.selection, Selection::Cursor(4));
        assert_no_forbidden(&s);
    }

    #[test]
    fn up_from_p2_in_long_run_lands_on_empty_row() {
        let s = update(st("p1\n\n\n\np2", 6), EditorEvent::MoveUp);
        assert_eq!(s.selection, Selection::Cursor(4));
        assert_no_forbidden(&s);
    }

    // ---- ExtendLeft / ExtendRight (range selections) ------------------

    #[test]
    fn extend_right_skips_forbidden_interior() {
        // From cursor at byte 2 in `p1\n\np2`, Shift+Right should extend
        // the selection past the forbidden byte 3 to end at byte 4.
        let s = update(st("p1\n\np2", 2), EditorEvent::ExtendRight);
        assert_eq!(s.selection, Selection::range(2, 4));
        assert_no_forbidden(&s);
    }

    #[test]
    fn extend_left_skips_forbidden_interior() {
        let s = update(st("p1\n\np2", 4), EditorEvent::ExtendLeft);
        assert_eq!(s.selection, Selection::range(4, 2));
        assert_no_forbidden(&s);
    }

    // ---- SetSelection (the host API) ----------------------------------
    //
    // SetSelection uses *nearest-allowed* (idempotent), not prev-comparison.
    // That keeps mouse-drag stable: every `mouse_move` fires another
    // `SetSelection` with the same offset, and each must produce the
    // same result regardless of where the previously-snapped cursor
    // ended up. See the comment at the top of `set_selection`.

    #[test]
    fn set_selection_to_forbidden_snaps_to_nearest_allowed() {
        // pos=3 in `p1\n\np2`: equidistant between allowed 2 and 4.
        // Forward wins ties, matching the post-pass default. Same
        // result regardless of where the cursor was before — that's
        // the load-bearing idempotence property.
        for prev in [0, 1, 2, 3, 4, 5, 6] {
            let s = update(
                st("p1\n\np2", prev),
                EditorEvent::SetSelection(Selection::Cursor(3)),
            );
            assert_eq!(
                s.selection,
                Selection::Cursor(4),
                "prev={prev} gave {:?}",
                s.selection
            );
        }
    }

    #[test]
    fn repeated_set_selection_at_forbidden_offset_is_stable() {
        // Regression for the mouse-drag flicker: a `MouseMoveEvent`
        // re-fires `SetSelection` at the same offset on every frame.
        // Under prev-comparison the cursor would oscillate between the
        // two adjacent allowed positions (2 and 4) because each call
        // saw the previous snap as `prev`. Nearest-allowed makes it
        // converge in one step.
        let mut s = st("p1\n\np2", 0);
        for _ in 0..5 {
            s = update(s, EditorEvent::SetSelection(Selection::Cursor(3)));
            assert_eq!(s.selection, Selection::Cursor(4));
        }
    }

    #[test]
    fn set_selection_inside_inter_block_pair_lands_on_visible_empty_row() {
        // The user-reported case: clicking on a synthetic empty row
        // between paragraphs. The renderer's `display_to_source` for
        // the empty maps clicks to the pair interior (forbidden);
        // nearest-allowed snaps to the inter-pair boundary, which is
        // visually the same row.
        let s = update(
            st("p1\n\n\n\np2", 0),
            EditorEvent::SetSelection(Selection::Cursor(3)),
        );
        // Interior of pair 1; equidistant between 2 (end of p1) and 4
        // (visible empty row). Forward wins → 4.
        assert_eq!(s.selection, Selection::Cursor(4));
    }

    // ---- Range endpoints snap independently ---------------------------

    #[test]
    fn range_anchor_and_head_snap_independently() {
        // Both endpoints land on forbidden interiors of pair 1 / pair
        // 2. nearest-allowed snaps each independently — anchor 3 is
        // tied between 2 and 4 (forward → 4); head 5 is tied between
        // 4 and 6 (forward → 6). Result: a real range, not a collapse.
        let initial = EditorState {
            markdown: "p1\n\n\n\np2".into(),
            selection: Selection::Cursor(0),
            ..Default::default()
        };
        let s = update(
            initial,
            EditorEvent::SetSelection(Selection::Range { anchor: 3, head: 5 }),
        );
        assert_eq!(s.selection, Selection::range(4, 6));
    }

    // ---- Hard breaks pass through unchanged --------------------------

    #[test]
    fn navigation_around_hard_break_is_unaffected() {
        // `ab  \nX` cursor right after the hard-break \n. Right arrow
        // moves to byte 6 (after X). No forbidden positions in this doc.
        let s = update(st("ab  \nX", 5), EditorEvent::MoveRight);
        assert_eq!(s.selection, Selection::Cursor(6));
        assert_no_forbidden(&s);
    }

    // ---- Empty-row navigation round-trip ------------------------------

    // ---- Trailing-empty typing semantics ------------------------------
    //
    // The trailing-empty layout shifts each pair by 1 inside the gap so
    // the cursor's resting position when on row N is the typing position
    // that creates content for row N. With offset 0, "cursor on empty
    // row" and "cursor at end of paragraph" share a source offset, and
    // typing extends the paragraph instead.

    #[test]
    fn enter_at_end_of_paragraph_then_type_creates_new_paragraph_for_empty_row() {
        // The user-flow regression. Enter from end of `paragraph` puts
        // the cursor on the empty row below. Typing X must create a new
        // "X" paragraph on that row, not extend "paragraph" to
        // "paragraphX".
        let mut s = st("paragraph", 9);
        s = update(s, EditorEvent::InsertNewline);
        assert_eq!(s.markdown, "paragraph\n\n");
        assert_eq!(s.selection, Selection::Cursor(11));
        s = update(s, EditorEvent::InsertText("X".into()));
        assert_eq!(s.markdown, "paragraph\n\nX");
    }

    #[test]
    fn right_arrow_from_end_of_paragraph_into_trailing_empty_then_type() {
        // Cursor at end of paragraph, Right lands on the empty row, X
        // creates a new paragraph for it.
        let mut s = st("paragraph\n\n\n\n\n\n", 9);
        s = update(s, EditorEvent::MoveRight);
        assert_eq!(s.selection, Selection::Cursor(11));
        s = update(s, EditorEvent::InsertText("X".into()));
        assert_eq!(s.markdown, "paragraph\n\nX\n\n\n\n");
        assert_no_forbidden(&s);
    }

    #[test]
    fn click_offset_at_trailing_empty_anchor_snaps_to_typing_position() {
        // Trailing empties have `display_to_source = [block.start]`,
        // and `block.start` is the *forbidden* interior of the
        // structural pair. Clicking on the empty row therefore feeds
        // `SetSelection(block.start)` through `update`, which uses
        // nearest-allowed and lands at the empty's strict-interior
        // typing position.
        let s = update(
            st("paragraph\n\n\n\n\n\n", 0),
            EditorEvent::SetSelection(Selection::Cursor(10)),
        );
        // Empty 1 is range 10..12; click anchor is 10 (forbidden).
        // Nearest allowed: prev=9 (end of paragraph) and next=11
        // (typing position). Forward wins → 11.
        assert_eq!(s.selection, Selection::Cursor(11));
    }

    #[test]
    fn arrow_round_trip_stays_clear_of_forbidden() {
        // Walk Right from the start of `p1\n\n\n\n\n\np2` and back
        // again; every step must produce an allowed cursor.
        let mut s = st("p1\n\n\n\n\n\np2", 0);
        let path = [
            EditorEvent::MoveRight, // 0 → 1
            EditorEvent::MoveRight, // 1 → 2
            EditorEvent::MoveRight, // 2 → skip 3 → 4
            EditorEvent::MoveRight, // 4 → skip 5 → 6
            EditorEvent::MoveRight, // 6 → skip 7 → 8 (start of p2)
            EditorEvent::MoveRight, // 8 → 9
            EditorEvent::MoveRight, // 9 → 10
        ];
        let expected = [1usize, 2, 4, 6, 8, 9, 10];
        for (evt, want) in path.into_iter().zip(expected) {
            s = update(s, evt);
            assert_eq!(s.selection, Selection::Cursor(want));
            assert_no_forbidden(&s);
        }
        // Walk back to the start.
        let back = [
            EditorEvent::MoveLeft, // 10 → 9
            EditorEvent::MoveLeft, // 9 → 8
            EditorEvent::MoveLeft, // 8 → skip 7 → 6
            EditorEvent::MoveLeft, // 6 → skip 5 → 4
            EditorEvent::MoveLeft, // 4 → skip 3 → 2
            EditorEvent::MoveLeft, // 2 → 1
            EditorEvent::MoveLeft, // 1 → 0
        ];
        let expected = [9usize, 8, 6, 4, 2, 1, 0];
        for (evt, want) in back.into_iter().zip(expected) {
            s = update(s, evt);
            assert_eq!(s.selection, Selection::Cursor(want));
            assert_no_forbidden(&s);
        }
    }
}
