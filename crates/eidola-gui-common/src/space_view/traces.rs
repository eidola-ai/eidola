//! **Trace visibility** (task 34) — the quiet, subordinate disclosure that
//! lets a reader audit what a turn actually did without leaving the space.
//!
//! Tool rounds ([task 20]), navigation-tool descents (task 21) and decline
//! decisions (task 22) are persisted as `tool_call` / `tool_result` /
//! `decision` actions that the post tree deliberately collapses out — they are
//! not posts. `AppCore::space_traces` is the parallel read that puts them back,
//! each **anchored to a post the tree already renders**, which is what keeps
//! `PostNode` and its virtualization untouched.
//!
//! Two anchors, and the difference is the point:
//!
//! - a turn that **answered** anchors on its own inference (attribution is the
//!   turn's context assembly — see task 33), so the disclosure sits under the
//!   post it explains;
//! - a turn that produced **no post at all** — a decline, a round-cap exit, a
//!   failed loop — anchors on the post it answered. That is the *gap*: the
//!   audit value of a decline is precisely that a non-event is visible.
//!
//! **One disclosure per turn, not per post.** Several turns routinely land on
//! one post — a fan-out where two agents both bow out, a reader asking the same
//! agent again after a decline, an answer that a third participant then
//! declines to follow. Each gets its own line, keyed on `PostTrace::id` (the
//! turn's durable identity), so a byline always names the agent whose activity
//! the line reports and opening one turn never opens its neighbour.
//!
//! Design register (the footnote rail is the precedent, `references.rs`):
//! collapsed by default to a single quiet line per turn in the reading column;
//! expanded to a ruled rail of one line per round — tool name, terse argument,
//! terse result. **Disclosure, not duplication**: raw payloads stay in the
//! Record, and each round's line links straight through to its own raw
//! exchange there. Nothing floats, so the overlay-containment doctrine has
//! nothing to contain.

use eidola_app_core::{PostTrace, TraceEntry};
use gpui::prelude::FluentBuilder as _;
use gpui::{
    AnyElement, Context, InteractiveElement, IntoElement, ParentElement, SharedString,
    StatefulInteractiveElement, Styled, div, px,
};
use gpui_component::{ActiveTheme, h_flex, v_flex};

use crate::i18n::{active_locale, fmt::rules, msg, msg_in};
use crate::probe::Probe as _;

use super::SpaceView;
use super::model::TreeNode;

/// Longest argument/result summary rendered inline. Past this the line is
/// elided and the Record is one click away — the disclosure summarizes, it
/// never re-renders a payload.
const SUMMARY_CHARS: usize = 120;

impl SpaceView {
    /// Ask the space for its trace index once (idempotent; the entity owns the
    /// fetch slot). Called at the head of `render` beside `sync_references`.
    pub(crate) fn sync_traces(&mut self, cx: &mut Context<Self>) {
        self.space.update(cx, |space, cx| space.ensure_traces(cx));
    }

    /// The trace disclosures for post `i`, if that post anchors any activity —
    /// **one per turn**, stacked.
    ///
    /// Several turns can land on one post and routinely do: a fan-out where
    /// two agents both bow out, or a reader asking the same agent again after
    /// a decline, or an answer that another participant then declines to
    /// follow. One aggregated line would have to pick a single byline for all
    /// of them, crediting everybody's activity to one agent — so each turn
    /// gets its own line and opens on its own.
    ///
    /// Collapsed: one quiet line each ("3 tool calls", or "Gemma — declined to
    /// respond" where the turn left no post to carry the byline). Expanded: a
    /// ruled rail of one line per round, each linking into the Record.
    pub(crate) fn render_post_traces(
        &self,
        i: usize,
        node: &TreeNode,
        cx: &Context<Self>,
    ) -> Option<AnyElement> {
        let action_id = self.posts.get(i)?.action_id.clone()?;
        let traces = self.space.read(cx).traces_for(&action_id);
        if traces.is_empty() {
            return None;
        }
        let mut col = v_flex().mt_2().gap_1p5();
        for (t, trace) in traces.iter().enumerate() {
            col = col.child(self.render_post_trace(i, node, t, trace, cx));
        }
        Some(col.into_any_element())
    }

    /// One turn's disclosure: its summary line, and — while open — its own
    /// rounds. Expansion is keyed on the turn's durable id (`PostTrace::id`),
    /// not on the post they hang under, so opening one turn's disclosure never
    /// opens a sibling's.
    fn render_post_trace(
        &self,
        i: usize,
        node: &TreeNode,
        t: usize,
        trace: &PostTrace,
        cx: &Context<Self>,
    ) -> AnyElement {
        let expanded = self.space.read(cx).trace_expanded(&trace.id);
        let theme = cx.theme();
        let (fg, fg_hover, bg_hover, rule) = (
            theme.muted_foreground,
            theme.foreground,
            theme.muted,
            theme.border,
        );

        let toggle_target = trace.id.clone();
        let summary = summary_line(active_locale(cx), trace);
        let mut col = v_flex().gap_1().child(
            h_flex()
                .id(SharedString::from(format!("space-trace-{}-{t}", node.id)))
                .probe_value(
                    format!("space/post/{i}/trace/{t}"),
                    gpui::Role::Button,
                    if expanded {
                        msg::chat_trace_hide(cx)
                    } else {
                        msg::chat_trace_show(cx)
                    },
                    // The line itself is the content, and it has settled — the
                    // index is refetched wholesale on `Change::Space`, never
                    // mutated under the reader.
                    summary.clone(),
                )
                .aria_expanded(expanded)
                .self_start()
                .px_1()
                .ml_neg_1()
                .rounded_md()
                .cursor_pointer()
                .text_xs()
                .text_color(fg)
                .hover(move |s| s.text_color(fg_hover).bg(bg_hover))
                .child(summary)
                .on_click(cx.listener(move |this, _, _, cx| {
                    let target = toggle_target.clone();
                    this.space
                        .update(cx, |space, cx| space.toggle_trace(&target, cx));
                })),
        );

        if expanded {
            let mut rail = v_flex().pt_1p5().gap_0p5().border_t_1().border_color(rule);
            for (n, entry) in trace.entries.iter().enumerate() {
                rail = rail.child(self.trace_row(i, node, t, n + 1, entry, cx));
            }
            col = col.child(rail);
        }
        col.into_any_element()
    }

    /// One line of a turn's expanded rail: index, what ran, what came back.
    ///
    /// A tool round is a link — clicking opens the Record on that round's own
    /// raw request/response pair, which is where the full payloads live. A
    /// decision has no exchange of its own to open, so it is plain text.
    fn trace_row(
        &self,
        post: usize,
        node: &TreeNode,
        t: usize,
        n: usize,
        entry: &TraceEntry,
        cx: &Context<Self>,
    ) -> AnyElement {
        let theme = cx.theme();
        let (name, detail, quiet, request_id) = match entry {
            TraceEntry::Tool {
                request_id,
                name,
                arguments,
                result,
                ..
            } => (
                if name.is_empty() {
                    msg::chat_trace_unnamed(cx)
                } else {
                    SharedString::from(name.clone())
                },
                tool_detail(active_locale(cx), arguments, result.as_deref()),
                result.is_none(),
                request_id.clone(),
            ),
            TraceEntry::Declined { reason, .. } => (
                msg::chat_trace_round_declined(cx),
                match reason {
                    Some(r) => SharedString::from(summarize(r)),
                    None => msg::chat_trace_no_reason(cx),
                },
                reason.is_none(),
                None,
            ),
        };

        let place = rules::number(active_locale(cx), n as i64);
        let aria = if detail.is_empty() {
            msg::chat_trace_round_bare(cx, place, name.to_string())
        } else {
            msg::chat_trace_round(cx, place, name.to_string(), detail.to_string())
        };
        // Mobile has no raw Record screen yet; keep the trace readable without a dead link.
        let request_id = request_id.filter(|_| !self.mobile);
        let linked = request_id.is_some();
        let row = h_flex()
            // Keyed on the round index, not the action id: one `tool_call`
            // action can carry several parallel calls, and sibling element ids
            // must be unique.
            .id(SharedString::from(format!(
                "space-trace-row-{}-{t}-{n}",
                node.id
            )))
            .probe(
                format!("space/post/{post}/trace/{t}/round/{n}"),
                if linked {
                    gpui::Role::Link
                } else {
                    gpui::Role::ListItem
                },
                aria,
            )
            .w_full()
            .items_baseline()
            .gap_1p5()
            .text_xs()
            .when(linked, |d| d.cursor_pointer())
            .child(
                div()
                    .flex_none()
                    .w(px(14.))
                    .text_color(theme.muted_foreground)
                    .child(format!("{n}.")),
            )
            .child(
                div()
                    .flex_none()
                    .text_color(theme.muted_foreground)
                    .child(name),
            )
            .child(
                div()
                    .flex_1()
                    .min_w_0()
                    .truncate()
                    .text_color(if quiet {
                        theme.muted_foreground.opacity(0.75)
                    } else {
                        theme.muted_foreground
                    })
                    .child(detail),
            );
        match request_id {
            Some(id) => row
                .on_click(cx.listener(move |this, _, _, cx| {
                    this.open_in_record(id.clone(), cx);
                }))
                .into_any_element(),
            None => row.into_any_element(),
        }
    }

    /// Open the Record window on a round's raw exchange. The id is recorded
    /// first so behavior tests (which run without `AppGlobal`) can assert the
    /// deep link without a real window — the `last_record_request` seam
    /// mirrors `Space::last_submitted_model`.
    pub fn open_in_record(&mut self, request_id: String, cx: &mut Context<Self>) {
        self.last_record_request = Some(request_id.clone());
        cx.notify();
        // Deferred so the window opens after this update cycle completes (the
        // Library's / the Record's own cross-window idiom).
        cx.defer(move |cx: &mut gpui::App| crate::host::open_record(cx, request_id));
    }
}

/// One turn's collapsed line: what happened, in as few words as stay honest.
///
/// A turn that answered needs no byline — the post above carries it. A turn
/// that left **no** post does, because the disclosure is then hanging under
/// somebody else's post and "declined" with no name would be a riddle.
fn summary_line(tag: &str, trace: &PostTrace) -> SharedString {
    let calls: usize = trace
        .entries
        .iter()
        .filter(|e| matches!(e, TraceEntry::Tool { .. }))
        .count();
    let declined = trace
        .entries
        .iter()
        .any(|e| matches!(e, TraceEntry::Declined { .. }));

    let figure = || rules::number(tag, calls as i64);
    let unanswered = trace.unanswered && !declined;
    let summary = match (declined, calls > 0, unanswered) {
        (true, true, _) => msg_in::chat_trace_declined_calls(tag, calls, figure()),
        (true, false, _) => msg_in::chat_trace_declined(tag),
        (false, true, true) => msg_in::chat_trace_unanswered_calls(tag, calls, figure()),
        (false, true, false) => msg_in::chat_trace_calls(tag, calls, figure()),
        (false, false, true) => msg_in::chat_trace_unanswered(tag),
        (false, false, false) => msg_in::chat_trace_activity(tag),
    };

    let label = trace.participant_label.trim();
    if trace.unanswered && !label.is_empty() {
        msg_in::chat_trace_by(tag, label, summary.to_string())
    } else {
        summary
    }
}

/// A round's one-line detail: the arguments it was called with and what came
/// back, both flattened and elided. Neither is a payload — the Record is.
fn tool_detail(tag: &str, arguments: &str, result: Option<&str>) -> SharedString {
    let args = match summarize(arguments).as_str() {
        // A no-argument call ("{}") says nothing; printing it is noise in a
        // line whose whole job is to be scannable.
        "{}" | "" => String::new(),
        s => s.to_string(),
    };
    match result {
        // A round the loop never executed (the cap withholds a capped round's
        // tools) says so rather than showing a blank result.
        None => {
            if args.is_empty() {
                msg_in::chat_trace_not_run(tag)
            } else {
                msg_in::chat_trace_args_not_run(tag, args)
            }
        }
        Some(r) => {
            let out = summarize(r);
            match (args.is_empty(), out.is_empty()) {
                (true, true) => SharedString::default(),
                // The arrow stays even with nothing to its left, so every row
                // in the rail reads the same way: what went in, what came back.
                (true, false) => format!("→ {out}").into(),
                (false, true) => args.into(),
                (false, false) => format!("{args} → {out}").into(),
            }
        }
    }
}

/// Flatten a payload to one line and elide it. Whitespace runs collapse (a
/// JSON blob or a multi-paragraph tool result must not smear the rail), and
/// truncation is char-boundary safe.
pub(crate) fn summarize(text: &str) -> String {
    let flat: String = {
        let mut out = String::with_capacity(text.len().min(SUMMARY_CHARS * 2));
        let mut in_space = false;
        for ch in text.chars() {
            if ch.is_whitespace() {
                in_space = true;
                continue;
            }
            if in_space && !out.is_empty() {
                out.push(' ');
            }
            in_space = false;
            out.push(ch);
            if out.chars().count() > SUMMARY_CHARS {
                break;
            }
        }
        out
    };
    if flat.chars().count() > SUMMARY_CHARS {
        let cut = flat
            .char_indices()
            .nth(SUMMARY_CHARS)
            .map(|(i, _)| i)
            .unwrap_or(flat.len());
        format!("{}…", &flat[..cut])
    } else {
        flat
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tool(name: &str, args: &str, result: Option<&str>) -> TraceEntry {
        TraceEntry::Tool {
            action_id: "a".into(),
            request_id: Some("r".into()),
            call_id: "c".into(),
            name: name.into(),
            arguments: args.into(),
            result: result.map(str::to_string),
        }
    }

    fn trace(unanswered: bool, label: &str, entries: Vec<TraceEntry>) -> PostTrace {
        PostTrace {
            id: format!("turn-{label}"),
            anchor_action_id: "anchor".into(),
            participant_label: label.into(),
            unanswered,
            entries,
        }
    }

    #[test]
    fn an_answered_turn_summarizes_its_rounds_without_a_byline() {
        let t = trace(
            false,
            "Gemma",
            vec![
                tool("read_thread", "{}", Some("4 posts")),
                tool("list_branches", "{}", Some("2 branches")),
            ],
        );
        assert_eq!(summary_line("en", &t), "2 tool calls");
    }

    #[test]
    fn one_call_is_singular() {
        let t = trace(false, "Gemma", vec![tool("echo", "{}", Some("hi"))]);
        assert_eq!(summary_line("en", &t), "1 tool call");
    }

    #[test]
    fn a_decline_names_the_agent_that_declined() {
        // The gap case: the disclosure hangs under somebody else's post, so
        // the line has to say whose non-event it is.
        let t = trace(
            true,
            "Gemma",
            vec![TraceEntry::Declined {
                action_id: "d".into(),
                reason: Some("not my area".into()),
            }],
        );
        assert_eq!(summary_line("en", &t), "Gemma — declined to respond");
    }

    #[test]
    fn a_turn_that_ran_tools_and_left_no_post_says_so() {
        let t = trace(true, "Gemma", vec![tool("read_post", "{}", Some("ok"))]);
        assert_eq!(summary_line("en", &t), "Gemma — 1 tool call · no response");
    }

    #[test]
    fn each_turn_summarizes_only_its_own_rounds() {
        // Two agents bowed out under one post. Summarizing the pair together
        // would have to pick one byline and would total the other's rounds
        // into it — the misattribution the per-turn line exists to prevent.
        let mara = trace(
            true,
            "Mara",
            vec![
                tool("read_thread", "{}", Some("8 posts")),
                TraceEntry::Declined {
                    action_id: "d1".into(),
                    reason: Some("not my area".into()),
                },
            ],
        );
        let ferris = trace(
            true,
            "Ferris",
            vec![TraceEntry::Declined {
                action_id: "d2".into(),
                reason: None,
            }],
        );
        assert_eq!(
            summary_line("en", &mara),
            "Mara — declined to respond · 1 tool call"
        );
        assert_eq!(summary_line("en", &ferris), "Ferris — declined to respond");
    }

    #[test]
    fn an_unexecuted_round_reads_as_not_run() {
        assert_eq!(tool_detail("en", "{\"a\":1}", None), "{\"a\":1} — not run");
        assert_eq!(tool_detail("en", "", None), "not run");
    }

    #[test]
    fn a_round_shows_arguments_then_result() {
        assert_eq!(
            tool_detail("en", "{\"h\":\"x\"}", Some("4 posts")),
            "{\"h\":\"x\"} → 4 posts"
        );
    }

    #[test]
    fn a_no_argument_call_prints_only_its_result() {
        assert_eq!(tool_detail("en", "{}", Some("2 branches")), "→ 2 branches");
        assert_eq!(tool_detail("en", "  {} ", None), "not run");
    }

    #[test]
    fn summaries_flatten_and_elide() {
        assert_eq!(summarize("a\n\n  b\tc"), "a b c");
        let long = "x".repeat(400);
        let s = summarize(&long);
        assert!(s.ends_with('…'));
        assert_eq!(s.chars().count(), SUMMARY_CHARS + 1);
        // Char-boundary safe on multi-byte input.
        let wide = "é".repeat(400);
        assert!(summarize(&wide).ends_with('…'));
    }
}
