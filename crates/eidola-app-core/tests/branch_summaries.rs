//! LLM-written branch summaries (task 21's checkpoint 3), on the in-process
//! mock-upstream harness (`chat_harness`). The summarizer is scripted by a
//! `SummaryBehavior` arm that recognizes a summary request by its system
//! prompt, so one mock serves the turns and the chore in one test.
//!
//! What is pinned here:
//!
//! * **Structural fallback** — an unset (or unresolvable) utility model
//!   generates nothing, makes no request, and leaves the map exactly as it was.
//! * **Rendering** — a generated summary appears on its own indented line under
//!   the branch's structural entry, in the trailing map's exact bytes.
//! * **The cache** — keyed on the branch's tip action id: a second pass over an
//!   unchanged branch makes no call, and growth regenerates as a **new
//!   generation** of the same item (the prior summary survives in the Record).
//!   An edit **anywhere** in the branch — including a non-tip post — moves that
//!   key, because the key is read off the resolved tip generations.
//! * **The slice** — an over-cap branch sends its opening *and* its newest
//!   posts, so a long branch's summary describes where it got to and two
//!   refreshes of a growing branch never send the same prompt twice.
//! * **Cost** — a remote (`eidola`) utility model summarizes and spends through
//!   the same machinery the may-decline router uses.
//! * **Degradation** — a failed or unusable generation leaves the structural
//!   entry alone and writes nothing.
//! * **The cache doctrine** — a summary appearing changes only the trailing map
//!   message; every conversation byte above it is untouched.
//! * **Scheduling** — a post into a space with summaries off leaves no task
//!   waiting out the debounce; with them on, the debounced pass is waiting.
//! * **Emissions** — a committed summary emits `Change::Space` (the row in
//!   `tests/bus.rs`'s exit-point table).
//!
//! Every test drives the pass through `test_refresh_branch_summaries` — the
//! same function production spawns. The production trigger is debounced by
//! twenty seconds, so the passes a fixture's own posts and turns queue up are
//! still waiting when the test ends: what is asserted here is the pass itself,
//! not the timer.

mod chat_harness;

use chat_harness::{
    ChatBehavior, HUMAN_LABEL, MODEL, MockConfig, MockServer, SUMMARY_PROMPT_HEAD, SummaryBehavior,
    flat_messages, map_entry, map_entry_summarized, thread_map, with_account,
};
use eidola_app_core::changes::{Change, ChangeEvent};
use eidola_app_core::{AppCore, ChatStreamEvent, post_handle};
use std::time::{Duration, Instant};

const SUMMARY: &str = "They dig into spring tides and settle on the sun-moon alignment.";

fn run<F>(f: F)
where
    F: FnOnce() + Send + 'static,
{
    std::thread::spawn(f).join().unwrap();
}

/// One streaming turn, optionally branching at `reply_to`.
fn turn(
    core: &AppCore,
    prompt: &str,
    space: Option<String>,
    reply_to: Option<String>,
) -> eidola_app_core::ChatResult {
    let (tx, _rx) = tokio::sync::mpsc::unbounded_channel::<ChatStreamEvent>();
    core.runtime()
        .block_on(core.chat_stream_reply(prompt.to_string(), MODEL.into(), space, reply_to, tx))
        .unwrap_or_else(|e| panic!("turn {prompt:?} failed: {e}"))
}

/// Point the space's utility model at a model reference. `local` engine
/// registration is what makes the mock answer as that engine.
fn use_utility_model(core: &AppCore, mock: &MockServer, space: &str, model: &str) {
    chat_harness::local_engine(core, chat_harness::ROUTER_SLUG, mock.port());
    core.runtime()
        .block_on(core.set_space_router_model(space.to_string(), Some(model.to_string())))
        .expect("set utility model");
}

/// Run one summary pass to completion (production spawns exactly this).
fn summarize(core: &AppCore, space: &str) {
    core.runtime()
        .block_on(core.test_refresh_branch_summaries(space.to_string()))
        .expect("summary pass");
}

/// The chat requests the mock saw that were *summary* calls.
fn summary_calls(mock: &MockServer) -> Vec<serde_json::Value> {
    mock.chat_bodies()
        .into_iter()
        .filter(|b| {
            b["messages"][0]["content"]
                .as_str()
                .is_some_and(|c| c.starts_with(SUMMARY_PROMPT_HEAD))
        })
        .collect()
}

/// Every persisted branch-summary action, oldest first: `(id, text)`.
fn summary_actions(core: &AppCore, space: &str) -> Vec<(String, String)> {
    core.runtime()
        .block_on(core.test_space_actions(space.to_string()))
        .expect("actions")
        .into_iter()
        .filter(|a| a.action_type == eidola_app_core::ActionType::Checkpoint)
        .map(|a| {
            let text = a
                .blocks
                .iter()
                .find(|b| b.block_type == "text")
                .and_then(|b| b.text_content.clone())
                .unwrap_or_default();
            (a.id, text)
        })
        .collect()
}

fn drain(rx: &mut tokio::sync::broadcast::Receiver<ChangeEvent>) -> Vec<Change> {
    let mut out = Vec::new();
    while let Ok(c) = rx.try_recv() {
        out.push(c.change);
    }
    out
}

/// A branched space:
///
/// ```text
/// u1 → i1 ─┬─ u2                  (a 1-post branch: nothing to summarize)
///          └─ b1 → b2             (a 2-post branch, worth a précis)
/// ```
///
/// The asymmetry is deliberate: exactly one branch is long enough to be
/// summarized, so a pass costs exactly one call.
struct Fixture {
    space: String,
    /// Item id of the 2-post branch's opening post.
    branch_item: String,
    /// Action id of that branch's newest post — where growth attaches.
    branch_tail: String,
    /// The 1-post branch — the post a spine turn answers.
    spine_post: String,
    /// Item id of the fork point (i1).
    fork_item: String,
}

fn branched_space(core: &AppCore) -> Fixture {
    let first = turn(core, "How do tides work?", None, None);
    let space = first.space_id.clone();
    let i1 = first.response_action_id.clone().expect("an answer");

    // A bare post off i1: one post, no answer.
    let spine_post = core
        .runtime()
        .block_on(core.post_reply(
            "And why two per day?".into(),
            Some(space.clone()),
            Some(i1.clone()),
        ))
        .expect("post")
        .action_id;

    // The other branch: an ask off i1 and the answer it drew.
    let branch = turn(
        core,
        "What about spring tides?",
        Some(space.clone()),
        Some(i1.clone()),
    );
    let branch_tail = branch.response_action_id.clone().expect("an answer");

    Fixture {
        branch_item: item_id_of(core, &space, "What about spring tides?"),
        fork_item: item_of_action(core, &space, &i1),
        branch_tail,
        spine_post,
        space,
    }
}

/// The item id of an action already in the tree.
fn item_of_action(core: &AppCore, space: &str, action_id: &str) -> String {
    core.runtime()
        .block_on(core.get_space_tree(space.to_string()))
        .expect("tree")
        .into_iter()
        .find(|n| n.action_id == action_id)
        .expect("the action is a post in this space")
        .item_id
}

/// The item id of the post whose text is `text`.
fn item_id_of(core: &AppCore, space: &str, text: &str) -> String {
    core.runtime()
        .block_on(core.get_space_tree(space.to_string()))
        .expect("tree")
        .into_iter()
        .find(|n| n.blocks.iter().any(|b| b.text.as_deref() == Some(text)))
        .unwrap_or_else(|| panic!("no post with text {text:?}"))
        .item_id
}

/// Answer an already-persisted post (no new post of our own) — the comparison
/// that isolates what a turn's request bytes depend on.
fn respond(core: &AppCore, space: &str, target: &str) {
    let (tx, _rx) = tokio::sync::mpsc::unbounded_channel::<ChatStreamEvent>();
    core.runtime()
        .block_on(core.respond_stream(space.to_string(), MODEL.into(), target.to_string(), tx))
        .expect("respond");
}

/// A branch grown past the summarizer's slice: the 2-post branch of
/// [`branched_space`] plus `extra` human follow-ups. Returns the fixture and
/// the branch's posts as `(author, text)`, oldest first.
fn over_cap_branch(core: &AppCore, extra: usize) -> (Fixture, Vec<(String, String)>) {
    let fx = branched_space(core);
    let mut posts = vec![
        (
            HUMAN_LABEL.to_string(),
            "What about spring tides?".to_string(),
        ),
        (
            chat_harness::DEFAULT_AGENT_LABEL.to_string(),
            chat_harness::STREAM_CONTENT.to_string(),
        ),
    ];
    let mut tail = fx.branch_tail.clone();
    for i in 1..=extra {
        let text = format!("follow-up {i}");
        tail = core
            .runtime()
            .block_on(core.post_reply(text.clone(), Some(fx.space.clone()), Some(tail)))
            .expect("post")
            .action_id;
        posts.push((HUMAN_LABEL.to_string(), text));
    }
    (fx, posts)
}

/// The action id of the post whose text is `text`.
fn branch_tail_action(core: &AppCore, space: &str, text: &str) -> String {
    core.runtime()
        .block_on(core.get_space_tree(space.to_string()))
        .expect("tree")
        .into_iter()
        .find(|n| n.blocks.iter().any(|b| b.text.as_deref() == Some(text)))
        .unwrap_or_else(|| panic!("no post with text {text:?}"))
        .action_id
}

/// The trailing map of the most recent turn request.
/// The `<thread-map>` block of the last request's trailing message.
///
/// The trailing block also carries the task-64 roster ahead of the map — pinned
/// in `chat_path` and `participants_orchestration`, where it is the subject.
/// Here the map is, so this trims to it.
fn last_map(mock: &MockServer) -> String {
    let trailing = flat_messages(mock.chat_bodies().last().expect("a request"))
        .last()
        .expect("a message")
        .1
        .clone();
    let at = trailing
        .find("<thread-map>")
        .expect("a map in the trailing block");
    let end = trailing.find("</thread-map>").expect("a closed map") + "</thread-map>".len();
    trailing[at..end].to_string()
}

// ===========================================================================
// Structural fallback
// ===========================================================================

/// No utility model (the default) ⇒ no generation, no request, and the map is
/// exactly the structural one. The whole feature is opt-in.
#[test]
fn without_a_utility_model_the_map_stays_structural() {
    run(|| {
        let (mock, core, _dir) = chat_harness::core_for(MockConfig {
            chat: ChatBehavior::OkStreaming,
            summary: SummaryBehavior::Reply(SUMMARY.into()),
            ..MockConfig::default()
        });
        with_account(&core);
        let fx = branched_space(&core);

        summarize(&core, &fx.space);
        assert!(
            summary_calls(&mock).is_empty(),
            "summaries are off by default"
        );
        assert!(summary_actions(&core, &fx.space).is_empty());

        respond(&core, &fx.space, &fx.spine_post);
        let map = last_map(&mock);
        assert!(map.contains(&map_entry(
            &fx.branch_item,
            HUMAN_LABEL,
            "2 posts",
            "just now",
            // The branch's answer is this responder's own post.
            Some("1 post"),
            "What about spring tides?",
        )));
        assert!(
            !map.contains(SUMMARY),
            "nothing was generated, so nothing is rendered: {map}"
        );
    });
}

/// After a bare post into `space`: whether its summary trigger is still waiting
/// out the debounce once `settle` has passed. The trigger's stamp is per space,
/// so other tasks starting or ending meanwhile cannot change the answer.
fn post_leaves_pending_trigger(
    core: &AppCore,
    space: &str,
    reply_to: &str,
    settle: Duration,
) -> bool {
    core.runtime()
        .block_on(core.post_reply(
            "One more thought.".into(),
            Some(space.to_string()),
            Some(reply_to.to_string()),
        ))
        .expect("post");
    let deadline = Instant::now() + settle;
    while Instant::now() < deadline {
        if !core.test_summary_trigger_pending(space) {
            return false;
        }
        std::thread::sleep(Duration::from_millis(10));
    }
    core.test_summary_trigger_pending(space)
}

/// A space with summaries off has no pass to debounce, so a post into it leaves
/// no trigger waiting: its stamp is gone as soon as the router model is read,
/// well within the debounce. With a utility model set, the same post leaves its
/// trigger waiting, which is what shows this test can see the trigger at all.
#[test]
fn a_post_with_summaries_off_schedules_no_pass() {
    run(|| {
        let (mock, core, _dir) = chat_harness::core_for(MockConfig {
            chat: ChatBehavior::OkStreaming,
            summary: SummaryBehavior::Reply(SUMMARY.into()),
            ..MockConfig::default()
        });
        with_account(&core);
        let fx = branched_space(&core);
        assert!(
            !post_leaves_pending_trigger(&core, &fx.space, &fx.branch_tail, Duration::from_secs(5)),
            "summaries are off, yet the post left its trigger waiting"
        );

        use_utility_model(&core, &mock, &fx.space, chat_harness::ROUTER_MODEL);
        assert!(
            post_leaves_pending_trigger(&core, &fx.space, &fx.branch_tail, Duration::from_secs(1)),
            "summaries are on, so the post leaves its debounced pass waiting"
        );
    });
}

/// An unresolvable utility model degrades exactly like an unset one — a
/// diagnostic, no request, no rows.
#[test]
fn an_unresolvable_utility_model_generates_nothing() {
    run(|| {
        let (mock, core, _dir) = chat_harness::core_for(MockConfig {
            chat: ChatBehavior::OkStreaming,
            summary: SummaryBehavior::Reply(SUMMARY.into()),
            ..MockConfig::default()
        });
        with_account(&core);
        let fx = branched_space(&core);
        use_utility_model(&core, &mock, &fx.space, chat_harness::ROUTER_MODEL);
        // Disabling the backend the utility model names makes it unresolvable
        // *after* it was configured — the honest shape of a broken setting.
        core.runtime()
            .block_on(core.set_backend_enabled("local".into(), false))
            .expect("disable local");

        summarize(&core, &fx.space);
        assert!(summary_calls(&mock).is_empty());
        assert!(summary_actions(&core, &fx.space).is_empty());
    });
}

/// **An archived space is not summarized.** A pass is scheduled by a write and
/// waits out its debounce, so an archival can land before it runs; a closed
/// conversation takes no turns, so no map will ever carry what it would write,
/// and on a remote model it would bill for nothing.
#[test]
fn an_archived_space_is_not_summarized() {
    run(|| {
        let (mock, core, _dir) = chat_harness::core_for(MockConfig {
            chat: ChatBehavior::OkStreaming,
            summary: SummaryBehavior::Reply(SUMMARY.into()),
            ..MockConfig::default()
        });
        with_account(&core);
        let fx = branched_space(&core);
        use_utility_model(&core, &mock, &fx.space, chat_harness::ROUTER_MODEL);
        core.runtime()
            .block_on(core.archive_space(fx.space.clone()))
            .expect("archive");

        summarize(&core, &fx.space);
        assert!(summary_calls(&mock).is_empty());
        assert!(summary_actions(&core, &fx.space).is_empty());
    });
}

/// Archival during response reading settles the admitted spend, drops its
/// summary, and refuses every remaining branch, including after an empty reply.
#[test]
fn archival_during_a_summary_stops_further_requests_and_writes() {
    for reply in [SUMMARY, ""] {
        run(move || archive_during_summary(true, reply));
    }
}

/// Route setup can await before request admission, so its initial space
/// snapshot cannot authorize a spend after archival.
#[test]
fn archival_before_summary_admission_starts_no_paid_request() {
    run(|| archive_during_summary(false, SUMMARY));
}

/// A peer withholding headers cannot keep an unrelated archival and a walk
/// behind it waiting forever. The paid request recovers after releasing them.
#[test]
fn stalled_summary_headers_release_archival_and_a_queued_walk() {
    run(|| {
        let (mock, core, _dir) = chat_harness::core_for(MockConfig {
            chat: ChatBehavior::OkStreaming,
            summary: SummaryBehavior::StallHeaders,
            ..MockConfig::default()
        });
        with_account(&core);
        let fx = branched_space(&core);
        core.test_set_summary_headers_timeout(Duration::from_secs(5));
        core.runtime().block_on(async {
            let unrelated = core.create_space(None).await.unwrap().id;
            let parent = core.create_space(None).await.unwrap().id;
            core.post("Check the tides.".into(), Some(parent.clone()))
                .await
                .unwrap();
            let owner = core
                .add_space_participant(
                    parent.clone(),
                    eidola_app_core::NewParticipant {
                        label: "Navigator".into(),
                        model_ref: Some(MODEL.into()),
                        system_prompt: None,
                        notify_policy: "human".into(),
                        reasoning_effort: None,
                    },
                )
                .await
                .unwrap()
                .id;
            core.promote_participant(owner.clone(), None, None)
                .await
                .unwrap();
            let room = core
                .spawn_subspace(
                    parent,
                    owner,
                    "Check the tide tables.".into(),
                    vec![],
                    vec![],
                    None,
                    None,
                    None,
                )
                .await
                .unwrap()
                .space
                .id;
            core.set_space_router_model(
                fx.space.clone(),
                Some(chat_harness::ROUTER_REMOTE_MODEL.into()),
            )
            .await
            .unwrap();
            core.test_take_summary_triggers();
            let mut responses =
                core.test_open_window(eidola_app_core::test_seams::Window::SummaryResponse);
            let mut pass = std::pin::pin!(core.test_refresh_branch_summaries(fx.space.clone()));
            assert!(futures_util::poll!(&mut pass).is_pending());
            tokio::time::timeout(Duration::from_secs(10), async {
                while summary_calls(&mock).is_empty() {
                    tokio::time::sleep(Duration::from_millis(5)).await;
                }
            })
            .await
            .expect("peer accepts the complete summary request");
            assert!(mock.chat_spends().last().unwrap().is_some());
            let held = core.wallet_lifecycle("eidola").await.unwrap();
            let nonce = held
                .iter()
                .find(|c| c.state == "spending")
                .unwrap()
                .nonce
                .clone();
            let started = Instant::now();
            let mut archive = std::pin::pin!(core.archive_space(unrelated));
            assert!(futures_util::poll!(&mut archive).is_pending());
            tokio::time::timeout(Duration::from_secs(2), async {
                while !core.test_space_lifecycle_read_blocked() {
                    tokio::time::sleep(Duration::from_millis(5)).await;
                }
            })
            .await
            .expect("archival queues behind the summary reader");
            let mut entries = core.test_open_window(eidola_app_core::test_seams::Window::Entry);
            let mut walk = std::pin::pin!(core.test_drive_subspace(room.clone()));
            assert!(futures_util::poll!(&mut walk).is_pending());
            let enter = tokio::time::timeout(Duration::from_secs(2), entries.recv())
                .await
                .unwrap()
                .unwrap();
            drop(entries);
            enter.send(()).unwrap();
            assert!(core.test_walk_rooms().is_empty());
            assert!(futures_util::poll!(&mut archive).is_pending());
            assert!(futures_util::poll!(&mut walk).is_pending());

            tokio::time::timeout(Duration::from_secs(10), async {
                archive.await.expect("unrelated archival completes");
                walk.await.expect("queued walk completes");
            })
            .await
            .expect("the header deadline releases the lifecycle queue");
            eprintln!(
                "summary lifecycle queue released after {:?}",
                started.elapsed()
            );
            assert!(
                core.test_walk_rooms().contains(&room),
                "the walk claimed its room"
            );
            let resume = responses.recv().await.unwrap();
            drop(responses);
            let held = core.wallet_lifecycle("eidola").await.unwrap();
            assert!(
                held.iter()
                    .any(|c| c.nonce == nonce && c.state == "spending"),
                "the summary's settlement is still paused"
            );
            let refunds_before = mock.refund_hits();
            resume.send(()).unwrap();
            tokio::time::timeout(Duration::from_secs(10), pass)
                .await
                .expect("summary recovers")
                .unwrap();
            assert!(
                mock.refund_hits() > refunds_before,
                "timeout requires recovery"
            );
            let settled = core.wallet_lifecycle("eidola").await.unwrap();
            assert!(
                settled
                    .iter()
                    .any(|c| c.nonce == nonce && c.state == "spent")
            );
            assert!(!settled.iter().any(|c| c.state == "spending"));
        });
        assert_eq!(summary_calls(&mock).len(), 1);
        assert!(summary_actions(&core, &fx.space).is_empty());
    });
}

fn archive_during_summary(response: bool, reply: &str) {
    let (mock, core, _dir) = chat_harness::core_for(MockConfig {
        chat: ChatBehavior::OkStreaming,
        summary: SummaryBehavior::Reply(reply.into()),
        ..MockConfig::default()
    });
    with_account(&core);
    let fx = branched_space(&core);
    core.runtime()
        .block_on(core.post_reply(
            "Is the interval always the same?".into(),
            Some(fx.space.clone()),
            Some(fx.spine_post.clone()),
        ))
        .expect("second eligible branch");
    core.runtime()
        .block_on(core.set_space_router_model(
            fx.space.clone(),
            Some(chat_harness::ROUTER_REMOTE_MODEL.into()),
        ))
        .expect("remote utility");
    core.test_take_summary_triggers();
    let mut window = core.test_open_window(if response {
        eidola_app_core::test_seams::Window::SummaryResponse
    } else {
        eidola_app_core::test_seams::Window::SummaryRequest
    });
    std::thread::scope(|scope| {
        let pass = scope.spawn(|| summarize(&core, &fx.space));
        let resume = core
            .runtime()
            .block_on(async { tokio::time::timeout(Duration::from_secs(10), window.recv()).await })
            .expect("summary reaches window")
            .expect("pause handle");
        drop(window);
        assert_eq!(summary_calls(&mock).len(), usize::from(response));
        if response {
            let lifecycle = core
                .runtime()
                .block_on(core.wallet_lifecycle("eidola"))
                .unwrap();
            assert!(
                lifecycle.iter().any(|c| c.state == "spending"),
                "response is unsettled"
            );
        }
        core.runtime()
            .block_on(core.archive_space(fx.space.clone()))
            .expect("archive");
        let mut changes = core.subscribe_changes();
        resume.send(()).expect("resume summary");
        pass.join().expect("summary finishes");
        assert!(
            summary_actions(&core, &fx.space).is_empty(),
            "archived spaces receive no summaries"
        );
        assert_eq!(
            summary_calls(&mock).len(),
            usize::from(response),
            "no request starts after archival"
        );
        assert!(
            !drain(&mut changes)
                .iter()
                .any(|change| matches!(change, Change::Space(_))),
            "no summary commit is announced"
        );
    });
    let lifecycle = core
        .runtime()
        .block_on(core.wallet_lifecycle("eidola"))
        .unwrap();
    assert!(
        !lifecycle.iter().any(|c| c.state == "spending"),
        "every admitted spend settles"
    );
}

/// The summary calls' bodies exactly as the mock received them.
fn summary_calls_sent(mock: &MockServer) -> Vec<Vec<u8>> {
    mock.chat_sent_bodies()
        .into_iter()
        .filter(|b| {
            let text = String::from_utf8_lossy(b);
            text.contains(SUMMARY_PROMPT_HEAD)
        })
        .collect()
}

/// **A chore sent to Eidola's gateway is padded to its size bucket, as a turn
/// is** (privacy guarantees §3.8): a summary call carries the branch it
/// summarizes, so its size is that branch's. One sent to an engine is sent as
/// it is.
#[test]
fn a_chore_is_padded_on_its_way_to_the_gateway_and_only_there() {
    for (utility, to_gateway) in [(MODEL, true), (chat_harness::ROUTER_MODEL, false)] {
        run(move || {
            let (mock, core, _dir) = chat_harness::core_for(MockConfig {
                chat: ChatBehavior::OkStreaming,
                summary: SummaryBehavior::Reply(SUMMARY.into()),
                ..MockConfig::default()
            });
            with_account(&core);
            let fx = branched_space(&core);
            use_utility_model(&core, &mock, &fx.space, utility);
            summarize(&core, &fx.space);

            let sent = summary_calls_sent(&mock);
            assert!(!sent.is_empty(), "{utility}: a summary call");
            for body in sent {
                let unpadded = eidola_common::stream_shape::unpadded(&body);
                let expected = if to_gateway {
                    eidola_common::stream_shape::request_bucket(
                        unpadded.len(),
                        eidola_common::engine_protocol::GATEWAY_MAX_REQUEST_BODY_BYTES,
                    )
                } else {
                    unpadded.len()
                };
                assert_eq!(body.len(), expected, "{utility}");
            }
        });
    }
}

// ===========================================================================
// Generation and rendering
// ===========================================================================

/// The generated précis renders on its own indented line under the branch's
/// structural entry — which is unchanged. Pinned as exact map bytes.
#[test]
fn a_generated_summary_renders_under_the_structural_entry() {
    run(|| {
        let (mock, core, _dir) = chat_harness::core_for(MockConfig {
            chat: ChatBehavior::OkStreaming,
            summary: SummaryBehavior::Reply(SUMMARY.into()),
            ..MockConfig::default()
        });
        with_account(&core);
        let fx = branched_space(&core);
        use_utility_model(&core, &mock, &fx.space, chat_harness::ROUTER_MODEL);

        summarize(&core, &fx.space);
        assert_eq!(
            summary_calls(&mock).len(),
            1,
            "one call: the 2-post branch. The 1-post spine branch is not worth a précis"
        );

        respond(&core, &fx.space, &fx.spine_post);

        assert_eq!(
            last_map(&mock),
            thread_map(&[(
                format!("at #{}", post_handle(&fx.fork_item)),
                vec![map_entry_summarized(
                    &fx.branch_item,
                    HUMAN_LABEL,
                    "2 posts",
                    "just now",
                    Some("1 post"),
                    "What about spring tides?",
                    SUMMARY,
                )],
            )],),
        );
    });
}

/// The prompt is the branch, not the space: only the branch's own posts are
/// sent to the summarizer.
#[test]
fn the_summarizer_reads_only_its_branch() {
    run(|| {
        let (mock, core, _dir) = chat_harness::core_for(MockConfig {
            chat: ChatBehavior::OkStreaming,
            summary: SummaryBehavior::Reply(SUMMARY.into()),
            ..MockConfig::default()
        });
        with_account(&core);
        let fx = branched_space(&core);
        use_utility_model(&core, &mock, &fx.space, chat_harness::ROUTER_MODEL);
        summarize(&core, &fx.space);

        let call = summary_calls(&mock).remove(0);
        let prompt = call["messages"][1]["content"]
            .as_str()
            .expect("user message");
        assert!(prompt.contains("What about spring tides?"), "{prompt}");
        assert!(
            !prompt.contains("How do tides work?"),
            "the trunk is not the branch: {prompt}"
        );
    });
}

/// The summarizer **reads** the branch, so its posts arrive in the one
/// model-facing rendering (`render_post_for_model`) — quoted passages
/// attributed and spliced in at their markers — rather than as the literal
/// `{{ embed N }}` the map's own opening line elides. A branch whose point is
/// the passage it quotes would otherwise be summarized as though the passage
/// were not there, and that summary is written down and read for as long as the
/// branch lives.
#[test]
fn the_summarizer_reads_quoted_passages_not_their_markers() {
    run(|| {
        let (mock, core, _dir) = chat_harness::core_for(MockConfig {
            chat: ChatBehavior::OkStreaming,
            summary: SummaryBehavior::Reply(SUMMARY.into()),
            ..MockConfig::default()
        });
        with_account(&core);
        let fx = branched_space(&core);
        use_utility_model(&core, &mock, &fx.space, chat_harness::ROUTER_MODEL);

        // Grow the summarized branch with a post that is nothing but a quote of
        // the trunk's opening and a bare follow-up: elided, it says nothing.
        let tree = core
            .runtime()
            .block_on(core.get_space_tree(fx.space.clone()))
            .expect("tree");
        let trunk = tree
            .iter()
            .find(|n| {
                n.blocks
                    .iter()
                    .any(|b| b.text.as_deref() == Some("How do tides work?"))
            })
            .expect("the trunk's opening post");
        let quoting = core
            .runtime()
            .block_on(core.post_with_references(
                "{{ embed 1 }}\n\nStill true?".into(),
                Some(fx.space.clone()),
                Some(fx.branch_tail.clone()),
                vec![eidola_app_core::ReferenceSpec {
                    antecedent_action_id: trunk.action_id.clone(),
                    content_block_id: Some(trunk.blocks[0].id.clone()),
                    range_start: Some(7),
                    range_end: Some(12), // "tides"
                    annotation: None,
                }],
            ))
            .expect("post with a reference");
        core.runtime()
            .block_on(core.post_reply(
                "Ask the tide agent.".into(),
                Some(fx.space.clone()),
                Some(quoting.action_id.clone()),
            ))
            .expect("grow the branch");

        summarize(&core, &fx.space);
        let prompts: Vec<String> = summary_calls(&mock)
            .iter()
            .map(|c| c["messages"][1]["content"].as_str().unwrap().to_string())
            .collect();
        let quoted = format!(
            "[1] #{} · {HUMAN_LABEL}\n> tides",
            post_handle(&trunk.item_id)
        );
        assert!(
            prompts.iter().any(|p| p.contains(&quoted)),
            "the passage reaches the summarizer attributed; got {prompts:?}"
        );
        assert!(
            prompts.iter().all(|p| !p.contains("{{ embed")),
            "no literal marker survives; got {prompts:?}"
        );
    });
}

// ===========================================================================
// The cache: keyed on the branch tip
// ===========================================================================

/// A second pass over an unchanged branch makes no call at all; growth
/// regenerates, and the regeneration is a **new generation** of the same item —
/// the prior summary is superseded, not overwritten.
#[test]
fn an_unchanged_branch_is_not_resummarized_and_growth_supersedes() {
    run(|| {
        let (mock, core, _dir) = chat_harness::core_for(MockConfig {
            chat: ChatBehavior::OkStreaming,
            summary: SummaryBehavior::Reply(SUMMARY.into()),
            ..MockConfig::default()
        });
        with_account(&core);
        let fx = branched_space(&core);
        use_utility_model(&core, &mock, &fx.space, chat_harness::ROUTER_MODEL);

        summarize(&core, &fx.space);
        summarize(&core, &fx.space);
        assert_eq!(
            summary_calls(&mock).len(),
            1,
            "the cache is keyed on the branch tip: nothing grew, nothing regenerates"
        );
        let first = summary_actions(&core, &fx.space);
        assert_eq!(first.len(), 1);

        // Grow the branch: a new tip ⇒ a new cache key.
        turn(
            &core,
            "Go on.",
            Some(fx.space.clone()),
            Some(fx.branch_tail.clone()),
        );

        summarize(&core, &fx.space);
        assert_eq!(summary_calls(&mock).len(), 2, "growth regenerates once");

        let both = summary_actions(&core, &fx.space);
        assert_eq!(
            both.len(),
            2,
            "append-only: the prior summary is still there"
        );
        assert_eq!(both[0].0, first[0].0, "the first generation is untouched");

        // The map renders the current generation only.
        let tree = core
            .runtime()
            .block_on(core.get_space_tree(fx.space.clone()))
            .expect("tree");
        assert!(
            tree.iter()
                .all(|n| n.action_type != eidola_app_core::ActionType::Checkpoint),
            "a summary is not a post: it collapses out of the render"
        );
    });
}

/// A branch longer than the slice sends its **opening and its newest posts**,
/// with the elided middle stated. Pinned as exact prompt bytes: an oldest-N
/// slice would describe the branch's opening forever, however far it moved.
#[test]
fn an_over_cap_branch_keeps_its_opening_and_its_newest_posts() {
    run(|| {
        let (mock, core, _dir) = chat_harness::core_for(MockConfig {
            chat: ChatBehavior::OkStreaming,
            summary: SummaryBehavior::Reply(SUMMARY.into()),
            ..MockConfig::default()
        });
        with_account(&core);
        let (fx, posts) = over_cap_branch(&core, 13);
        use_utility_model(&core, &mock, &fx.space, chat_harness::ROUTER_MODEL);

        summarize(&core, &fx.space);
        let call = summary_calls(&mock).remove(0);
        let prompt = call["messages"][1]["content"]
            .as_str()
            .expect("user message");

        // 15 posts, a 4-post opening and the 8 newest: 3 elided in between.
        let mut expected = String::from("BRANCH (oldest first):\n");
        for (author, text) in &posts[..4] {
            expected.push_str(&format!("{author}: {text}\n"));
        }
        expected.push_str("(… 3 posts omitted …)\n");
        for (author, text) in &posts[posts.len() - 8..] {
            expected.push_str(&format!("{author}: {text}\n"));
        }
        expected.push_str("\nSummarize this branch in one or two sentences.");
        assert_eq!(prompt, expected);
    });
}

/// Two refreshes of a *growing* over-cap branch send different prompts. The
/// billing-thoughtfulness half of the same bug: a fixed oldest-N slice would
/// re-send identical bytes on every growth.
#[test]
fn successive_refreshes_of_a_growing_over_cap_branch_differ() {
    run(|| {
        let (mock, core, _dir) = chat_harness::core_for(MockConfig {
            chat: ChatBehavior::OkStreaming,
            summary: SummaryBehavior::Reply(SUMMARY.into()),
            ..MockConfig::default()
        });
        with_account(&core);
        let (fx, _) = over_cap_branch(&core, 13);
        use_utility_model(&core, &mock, &fx.space, chat_harness::ROUTER_MODEL);
        summarize(&core, &fx.space);

        let tail = branch_tail_action(&core, &fx.space, "follow-up 13");
        core.runtime()
            .block_on(core.post_reply("follow-up 14".into(), Some(fx.space.clone()), Some(tail)))
            .expect("post");
        summarize(&core, &fx.space);

        let calls = summary_calls(&mock);
        assert_eq!(calls.len(), 2, "growth regenerates");
        let first = calls[0]["messages"][1]["content"].as_str().expect("prompt");
        let second = calls[1]["messages"][1]["content"].as_str().expect("prompt");
        assert_ne!(first, second, "a grown branch is not the same prompt");
        assert!(
            second.contains("follow-up 14") && !first.contains("follow-up 14"),
            "the newest post is what changed"
        );
    });
}

// ===========================================================================
// Edits
// ===========================================================================

/// Editing a post **anywhere** in a branch — here its opening, not its tip —
/// moves the cache key, so the next pass regenerates against the edited text.
/// The key is read off the branch's resolved tip generations, and an edit is a
/// new generation, so a non-tip edit is not invisible to it.
#[test]
fn editing_a_non_tip_branch_post_invalidates_the_cache() {
    run(|| {
        let (mock, core, _dir) = chat_harness::core_for(MockConfig {
            chat: ChatBehavior::OkStreaming,
            summary: SummaryBehavior::Reply(SUMMARY.into()),
            ..MockConfig::default()
        });
        with_account(&core);
        let fx = branched_space(&core);
        use_utility_model(&core, &mock, &fx.space, chat_harness::ROUTER_MODEL);
        summarize(&core, &fx.space);
        assert_eq!(summary_calls(&mock).len(), 1);

        // The branch's opening post — its *root*, not its tip.
        let opening = branch_tail_action(&core, &fx.space, "What about spring tides?");
        core.runtime()
            .block_on(core.edit_post(opening, "What about neap tides?".into()))
            .expect("edit");

        summarize(&core, &fx.space);
        let calls = summary_calls(&mock);
        assert_eq!(calls.len(), 2, "the edit moved the branch's cache key");
        let prompt = calls[1]["messages"][1]["content"].as_str().expect("prompt");
        assert!(prompt.contains("What about neap tides?"), "{prompt}");
        assert!(!prompt.contains("What about spring tides?"), "{prompt}");
    });
}

/// An edit **schedules** a pass, like a post or a turn does. Without the hook
/// an edited branch keeps its stale summary until some unrelated later write
/// happens to trigger a refresh.
#[test]
fn every_write_that_moves_a_branch_schedules_a_pass() {
    run(|| {
        let (mock, core, _dir) = chat_harness::core_for(MockConfig {
            chat: ChatBehavior::OkStreaming,
            summary: SummaryBehavior::Reply(SUMMARY.into()),
            ..MockConfig::default()
        });
        with_account(&core);
        let fx = branched_space(&core);
        use_utility_model(&core, &mock, &fx.space, chat_harness::ROUTER_MODEL);

        let opening = branch_tail_action(&core, &fx.space, "What about spring tides?");
        for (what, write) in [
            (
                "post",
                Box::new(|| {
                    core.runtime()
                        .block_on(core.post_reply(
                            "another".into(),
                            Some(fx.space.clone()),
                            Some(fx.branch_tail.clone()),
                        ))
                        .expect("post");
                }) as Box<dyn Fn()>,
            ),
            (
                "turn",
                Box::new(|| respond(&core, &fx.space, &fx.spine_post)),
            ),
            (
                "edit",
                Box::new(|| {
                    core.runtime()
                        .block_on(core.edit_post(opening.clone(), "edited".into()))
                        .expect("edit");
                }),
            ),
        ] {
            core.test_take_summary_triggers();
            write();
            assert_eq!(
                core.test_take_summary_triggers(),
                vec![fx.space.clone()],
                "a {what} must schedule a summary pass"
            );
        }
    });
}

// ===========================================================================
// Cost
// ===========================================================================

/// A remote utility model summarizes through the same chore runner the router
/// uses: it spends a real credential and settles its refund. Configured
/// behavior, bounded by the tip cache rather than by a policy gate.
#[test]
fn a_remote_utility_model_summarizes_and_spends() {
    run(|| {
        let (mock, core, _dir) = chat_harness::core_for(MockConfig {
            chat: ChatBehavior::OkStreaming,
            summary: SummaryBehavior::Reply(SUMMARY.into()),
            ..MockConfig::default()
        });
        with_account(&core);
        let fx = branched_space(&core);
        core.runtime()
            .block_on(core.set_space_router_model(
                fx.space.clone(),
                Some(chat_harness::ROUTER_REMOTE_MODEL.into()),
            ))
            .expect("set remote utility model");

        summarize(&core, &fx.space);

        let calls = summary_calls(&mock);
        assert_eq!(calls.len(), 1, "the remote model is used like any other");
        assert_eq!(calls[0]["model"], chat_harness::ROUTER_REMOTE_MODEL);
        // The Eidola gateway serves only streams: the chore asked for one and
        // read the summary assembled from it.
        assert_eq!(calls[0]["stream"], true);
        assert_eq!(mock.blocking_asks(), 0);
        assert_eq!(summary_actions(&core, &fx.space).len(), 1);

        let spends = mock.chat_spends();
        assert!(
            spends.last().expect("a spend slot").is_some(),
            "a remote summary call carries a spend token"
        );
        let lifecycle = core
            .runtime()
            .block_on(core.wallet_lifecycle("eidola"))
            .expect("wallet lifecycle");
        assert!(
            !lifecycle.iter().any(|c| c.state == "spending"),
            "the hold is settled, not stranded: {lifecycle:?}"
        );
    });
}

/// **A chore names the weights it was priced against.** The gateway resolves
/// an unpinned tag again when the request arrives, so a release moving the tag
/// after the catalog read would answer the chore with other weights.
#[test]
fn a_remote_utility_model_is_pinned_to_the_weights_the_catalog_names() {
    run(|| {
        let sha256 = "a".repeat(64);
        let config = MockConfig {
            chat: ChatBehavior::OkStreaming,
            ..MockConfig::default()
        };
        *config.published_sha256.lock().unwrap() = Some(sha256.clone());
        let (mock, core, _dir) = chat_harness::core_for(config);
        with_account(&core);
        let fx = branched_space(&core);
        core.runtime()
            .block_on(core.set_space_router_model(fx.space.clone(), Some(MODEL.into())))
            .expect("set remote utility model");

        summarize(&core, &fx.space);

        let calls = summary_calls(&mock);
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0]["model"], format!("{MODEL}@sha256:{sha256}"));
    });
}

/// **A reasoning model is given room to think before it answers.** A chore's
/// own ceiling is sized for its answer — one or two sentences — and a model
/// that thinks first spends that on thinking and answers nothing, so the call
/// is paid for and the chore always degrades. A model whose catalog row
/// declares the reasoning budget class is asked for the first rung of the
/// turn ladder, within its declared output limit (this row declares none, so
/// the limit is the fallback ceiling); any other keeps the chore's own.
#[test]
fn a_reasoning_utility_model_is_given_room_to_think() {
    // The summarizer's own ceiling, and the ceiling the mock's reasoning row
    // allows (the fallback limit, under its 8192-token window).
    for (reasons, ceiling) in [(false, 160u64), (true, 4096)] {
        run(move || {
            let (mock, core, _dir) = chat_harness::core_for(MockConfig {
                chat: ChatBehavior::OkStreaming,
                summary: SummaryBehavior::Reply(SUMMARY.into()),
                router_reasons: reasons,
                ..MockConfig::default()
            });
            with_account(&core);
            let fx = branched_space(&core);
            core.runtime()
                .block_on(core.set_space_router_model(
                    fx.space.clone(),
                    Some(chat_harness::ROUTER_REMOTE_MODEL.into()),
                ))
                .expect("set remote utility model");

            summarize(&core, &fx.space);
            let calls = summary_calls(&mock);
            assert_eq!(calls.len(), 1);
            assert_eq!(
                calls[0]["max_completion_tokens"], ceiling,
                "reasoning declared: {reasons}"
            );
        });
    }
}

// ===========================================================================
// Degradation
// ===========================================================================

/// A refusing summarizer, and one that answers with nothing usable, both leave
/// the structural entry alone and write nothing.
#[test]
fn a_failed_or_unusable_generation_degrades_silently() {
    for behavior in [
        SummaryBehavior::Fail(500),
        SummaryBehavior::Reply(String::new()),
    ] {
        run(move || {
            let (mock, core, _dir) = chat_harness::core_for(MockConfig {
                chat: ChatBehavior::OkStreaming,
                summary: behavior,
                ..MockConfig::default()
            });
            with_account(&core);
            let fx = branched_space(&core);
            use_utility_model(&core, &mock, &fx.space, chat_harness::ROUTER_MODEL);

            summarize(&core, &fx.space);
            assert_eq!(summary_calls(&mock).len(), 1, "it was attempted");
            assert!(
                summary_actions(&core, &fx.space).is_empty(),
                "and nothing was written"
            );

            respond(&core, &fx.space, &fx.spine_post);
            assert!(last_map(&mock).contains(&map_entry(
                &fx.branch_item,
                HUMAN_LABEL,
                "2 posts",
                "just now",
                Some("1 post"),
                "What about spring tides?",
            )));
        });
    }
}

/// **A failed attempt is not repeated until the branch grows.** The branch is
/// still unsummarized at the same tip, and every write in the space schedules
/// a pass; asking again would send the identical prompt — billed, on a remote
/// model — on every one of them. Growth is a new tip and a different prompt,
/// and gets one more attempt.
#[test]
fn a_failed_attempt_is_not_repeated_until_the_branch_grows() {
    for behavior in [
        SummaryBehavior::Fail(500),
        SummaryBehavior::Reply(String::new()),
    ] {
        run(move || {
            let (mock, core, _dir) = chat_harness::core_for(MockConfig {
                chat: ChatBehavior::OkStreaming,
                summary: behavior,
                ..MockConfig::default()
            });
            with_account(&core);
            let fx = branched_space(&core);
            use_utility_model(&core, &mock, &fx.space, chat_harness::ROUTER_MODEL);

            summarize(&core, &fx.space);
            summarize(&core, &fx.space);
            assert_eq!(
                summary_calls(&mock).len(),
                1,
                "an unchanged branch is attempted once"
            );

            core.runtime()
                .block_on(core.post_reply(
                    "And neap tides?".into(),
                    Some(fx.space.clone()),
                    Some(fx.branch_tail.clone()),
                ))
                .expect("grow the branch");
            summarize(&core, &fx.space);
            assert_eq!(
                summary_calls(&mock).len(),
                2,
                "growth earns another attempt"
            );
            assert!(summary_actions(&core, &fx.space).is_empty());
        });
    }
}

// ===========================================================================
// Cache doctrine + emissions
// ===========================================================================

/// A summary appearing changes **only** the trailing map message. Every
/// conversation byte above it — the system message included — is identical
/// before and after, so no upstream prefix cache is disturbed by a chore.
#[test]
fn a_summary_changes_only_the_map() {
    run(|| {
        let (mock, core, _dir) = chat_harness::core_for(MockConfig {
            chat: ChatBehavior::OkStreaming,
            summary: SummaryBehavior::Reply(SUMMARY.into()),
            ..MockConfig::default()
        });
        with_account(&core);
        let fx = branched_space(&core);
        use_utility_model(&core, &mock, &fx.space, chat_harness::ROUTER_MODEL);

        // The same turn — the same post answered twice — before and after the
        // branch has a summary.
        respond(&core, &fx.space, &fx.spine_post);
        let before = flat_messages(mock.chat_bodies().last().expect("a request"));

        summarize(&core, &fx.space);
        respond(&core, &fx.space, &fx.spine_post);
        let after = flat_messages(mock.chat_bodies().last().expect("a request"));

        assert_eq!(
            &before[..before.len() - 1],
            &after[..after.len() - 1],
            "the conversation above the map is byte-identical"
        );
        assert!(!before.last().expect("a map").1.contains(SUMMARY));
        assert!(after.last().expect("a map").1.contains(SUMMARY));
    });
}

/// A summary is invisible where posts are counted: the Library listing's
/// message count and last-activity are unmoved by one.
#[test]
fn a_summary_does_not_show_up_in_the_library_listing() {
    run(|| {
        let (mock, core, _dir) = chat_harness::core_for(MockConfig {
            chat: ChatBehavior::OkStreaming,
            summary: SummaryBehavior::Reply(SUMMARY.into()),
            ..MockConfig::default()
        });
        with_account(&core);
        let fx = branched_space(&core);
        use_utility_model(&core, &mock, &fx.space, chat_harness::ROUTER_MODEL);

        let before = core
            .runtime()
            .block_on(core.list_spaces(false))
            .expect("spaces");
        summarize(&core, &fx.space);
        assert_eq!(summary_actions(&core, &fx.space).len(), 1);
        let after = core
            .runtime()
            .block_on(core.list_spaces(false))
            .expect("spaces");

        assert_eq!(before[0].message_count, after[0].message_count);
        assert_eq!(before[0].last_activity_at, after[0].last_activity_at);
    });
}

/// The durable commit's emission (the `tests/bus.rs` exit-point row): a
/// committed summary emits `Change::Space` and, for the summary's request,
/// `Change::Record` — nothing was posted, so the library listing is
/// untouched.
#[test]
fn a_committed_summary_emits_space() {
    run(|| {
        let (mock, core, _dir) = chat_harness::core_for(MockConfig {
            chat: ChatBehavior::OkStreaming,
            summary: SummaryBehavior::Reply(SUMMARY.into()),
            ..MockConfig::default()
        });
        with_account(&core);
        let fx = branched_space(&core);
        use_utility_model(&core, &mock, &fx.space, chat_harness::ROUTER_MODEL);

        let mut rx = core.subscribe_changes();
        summarize(&core, &fx.space);
        let changes = drain(&mut rx);
        assert_eq!(
            changes
                .iter()
                .filter(|c| **c != Change::Record)
                .collect::<Vec<_>>(),
            vec![&Change::Space(fx.space.clone())],
            "one durable commit, one Space emission — no SpaceIndex"
        );
        assert!(changes.contains(&Change::Record), "{changes:?}");

        // A pass that commits nothing emits nothing.
        let mut rx = core.subscribe_changes();
        summarize(&core, &fx.space);
        assert!(drain(&mut rx).is_empty(), "a cache hit is silent");
    });
}

/// REGRESSION: **a truncated answer is not a smaller answer.**
///
/// `read_bounded` reports `over_ceiling`, and a caller that reads the bytes and
/// drops that flag gets the worst of both: most oversized JSON truncates into
/// nothing and parses as `Null` — a silent degradation reported as success —
/// while the dangerous minority is a *complete* object followed by padding,
/// where the cut lands in the padding and the object parses perfectly. That is
/// what this mock sends a blocking ask, so the chore accepted a partial answer
/// as a whole one and wrote a summary from a body it never finished reading.
/// The remote model here is answered with a stream whose data passes the
/// ceiling, which the assembled read refuses the same way.
#[test]
fn a_summary_answer_past_the_ceiling_is_refused_rather_than_parsed() {
    run(|| {
        let (_mock, core, _dir) = chat_harness::core_for(MockConfig {
            chat: ChatBehavior::OkStreaming,
            summary: SummaryBehavior::ReplyPaddedPastCeiling(SUMMARY.into()),
            ..MockConfig::default()
        });
        with_account(&core);
        let fx = branched_space(&core);
        core.runtime()
            .block_on(core.set_space_router_model(
                fx.space.clone(),
                Some(chat_harness::ROUTER_REMOTE_MODEL.into()),
            ))
            .expect("set remote utility model");

        summarize(&core, &fx.space);

        assert!(
            summary_actions(&core, &fx.space).is_empty(),
            "nothing is written from a body this app never finished reading"
        );
        // And the hold settles on that exit like every other one.
        let lifecycle = core
            .runtime()
            .block_on(core.wallet_lifecycle("eidola"))
            .expect("wallet lifecycle");
        assert!(
            !lifecycle.iter().any(|c| c.state == "spending"),
            "the hold is settled, not stranded: {lifecycle:?}"
        );
    });
}
