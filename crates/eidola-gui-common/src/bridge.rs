//! Core-to-GPUI bridge helpers.
//!
//! Native work runs on `AppCore`'s tokio runtime; browser work runs on its
//! single event loop. Channels carry results to the GPUI task owned by the
//! requesting store. Dropping that receiver never cancels a committed write
//! or a turn in the core.
//!
//! This module keeps the small set of *non-store* bridges that the doctrine
//! schedules to become entities in step 3 (the per-`Space` entity owns chat
//! streaming + transcript loads; window-scoped reader entities own the Record
//! fetches). For now they live here as plain free functions taking an
//! `Arc<AppCore>`, with no `Core` god-object wrapper — the views that use them
//! pull the `Arc<AppCore>` out of their store bundle and own the resulting
//! gpui `Task` themselves.

use std::sync::Arc;

use eidola_app_core::error::AppError;
use eidola_app_core::{
    AppCore, AttestationDetail, AttestationInfo, ChatResult, ChatStreamEvent, IncomingReference,
    NotificationPlan, PostNode, PostResult, PostTrace, ReferenceSpec, RequestDetail, RequestInfo,
    SpendTrailEntry,
};
use tokio::sync::{mpsc, oneshot};

/// Futures crossing into the core runtime are Send on native targets; browser
/// futures stay on the one wasm event loop.
#[cfg(not(target_family = "wasm"))]
pub trait MaybeSend: Send {}
#[cfg(not(target_family = "wasm"))]
impl<T: Send + ?Sized> MaybeSend for T {}
#[cfg(target_family = "wasm")]
pub trait MaybeSend {}
#[cfg(target_family = "wasm")]
impl<T: ?Sized> MaybeSend for T {}

#[cfg(not(target_family = "wasm"))]
pub type BoxFuture<T> = std::pin::Pin<Box<dyn std::future::Future<Output = T> + Send>>;
#[cfg(target_family = "wasm")]
pub type BoxFuture<T> = std::pin::Pin<Box<dyn std::future::Future<Output = T>>>;

/// Core work outlives the view awaiting its result on both targets.
pub fn spawn(
    core: Arc<AppCore>,
    future: impl std::future::Future<Output = ()> + MaybeSend + 'static,
) {
    #[cfg(not(target_family = "wasm"))]
    core.runtime().spawn(future);
    #[cfg(target_family = "wasm")]
    {
        let _ = core;
        wasm_bindgen_futures::spawn_local(future);
    }
}

/// Run a future on `AppCore`'s tokio runtime and await its result from gpui.
///
/// The future is produced by `make_fut` (so it can capture an
/// `Arc<AppCore>` and `.await` core methods) and spawned on the runtime; the
/// returned future resolves on the caller's (gpui) executor when the oneshot
/// fires. Cancelling the gpui `Task` that holds this future drops the
/// receiver — the core-side work runs to completion regardless (see the
/// atomicity rules in `crates/eidola-gui/STATE.md`).
pub async fn bridge<MakeFut, Fut, T>(core: Arc<AppCore>, make_fut: MakeFut) -> Result<T, AppError>
where
    MakeFut: FnOnce(Arc<AppCore>) -> Fut + crate::bridge::MaybeSend + 'static,
    Fut: std::future::Future<Output = Result<T, AppError>> + crate::bridge::MaybeSend + 'static,
    T: crate::bridge::MaybeSend + 'static,
{
    let (tx, rx) = oneshot::channel();
    crate::bridge::spawn(core.clone(), async move {
        let _ = tx.send(make_fut(core).await);
    });
    rx.await.unwrap_or_else(|_| {
        Err(AppError::Internal {
            message: "background task cancelled".into(),
        })
    })
}

// ---------------------------------------------------------------------------
// Chat streaming (becomes the `Space` entity in step 3).
// ---------------------------------------------------------------------------

/// Streaming chat. Spawns the streaming call on the core's tokio runtime and
/// returns an `mpsc` receiver of incremental deltas (closes when the stream
/// ends) plus a `oneshot` receiver for the terminal `ChatResult`. Both are
/// drained from gpui's main thread by the `Space` entity's submit runner. `reply_to`,
/// when set, branches the new turn off that post (vs the linear tail).
pub fn chat_stream(
    core: Arc<AppCore>,
    prompt: String,
    model: String,
    space_id: Option<String>,
    reply_to: Option<String>,
) -> (
    mpsc::UnboundedReceiver<ChatStreamEvent>,
    oneshot::Receiver<Result<ChatResult, AppError>>,
) {
    let (event_tx, event_rx) = mpsc::unbounded_channel();
    let (done_tx, done_rx) = oneshot::channel();
    crate::bridge::spawn(core.clone(), async move {
        let res = core
            .chat_stream_reply(prompt, model, space_id, reply_to, event_tx)
            .await;
        let _ = done_tx.send(res);
    });
    (event_rx, done_rx)
}

/// Streaming turn **as a participant**: request a response to an
/// already-persisted post from a specific space participant (its effective
/// model + system prompt), without posting a new user turn. This is both the
/// fan-out driver (one call per [`eidola_app_core::PlannedTurn`] a submit
/// returned) and the explicit-ask / retry entry point — explicit asks bypass
/// the cascade guard by construction. Same channels as [`chat_stream`].
pub fn respond_stream_as(
    core: Arc<AppCore>,
    space_id: String,
    participant_id: String,
    target_action_id: String,
) -> (
    mpsc::UnboundedReceiver<ChatStreamEvent>,
    oneshot::Receiver<Result<ChatResult, AppError>>,
) {
    let (event_tx, event_rx) = mpsc::unbounded_channel();
    let (done_tx, done_rx) = oneshot::channel();
    crate::bridge::spawn(core.clone(), async move {
        let res = core
            .respond_stream_as(space_id, participant_id, target_action_id, event_tx)
            .await;
        let _ = done_tx.send(res);
    });
    (event_rx, done_rx)
}

/// Compute the auto-response plan for an already-persisted post, after the
/// initial save and after each driven turn. Commits nothing. Keeping this
/// separate from [`post`] lets the view acknowledge persistence before a
/// later planning error, without restoring an already-saved draft.
///
/// `AppCore::plan_notifications` is the plan **+ may-decline-router
/// refinement** entry point, so every hop of a cascade is refined. It can
/// involve one small-model call when
/// the space has a router model configured (none by default), which is why
/// this runs on the core runtime like any other async read; a router failure
/// degrades to the mechanical set rather than failing the plan.
pub fn plan_notifications(
    core: Arc<AppCore>,
    space_id: String,
    post_action_id: String,
) -> oneshot::Receiver<Result<NotificationPlan, AppError>> {
    spawn_oneshot(core, move |core| async move {
        core.plan_notifications(space_id, post_action_id).await
    })
}

/// Save a post without requesting a response (the save side of save-vs-request:
/// `⌘⇧↩`). Needs no credential. `reply_to`, when set, branches off that post
/// (vs the linear tail). `draft`, when set, is the saved draft it was written
/// in, deleted by the same write.
pub fn post(
    core: Arc<AppCore>,
    prompt: String,
    space_id: String,
    reply_to: Option<String>,
    references: Vec<ReferenceSpec>,
    draft: Option<String>,
) -> oneshot::Receiver<Result<PostResult, AppError>> {
    spawn_oneshot(core, move |core| async move {
        match draft {
            Some(draft) => {
                core.post_draft(draft, prompt, space_id, reply_to, references)
                    .await
            }
            None => {
                core.post_with_references(prompt, Some(space_id), reply_to, references)
                    .await
            }
        }
    })
}

/// Save drafts, answering for each by id and revision. The saves are running
/// when this returns, whatever becomes of the receiver.
#[allow(clippy::type_complexity)]
pub fn save_drafts(
    core: Arc<AppCore>,
    drafts: Vec<eidola_app_core::drafts::DraftWrite>,
) -> oneshot::Receiver<Result<Vec<(String, u64, Result<bool, AppError>)>, AppError>> {
    spawn_oneshot(core, move |core| async move {
        let mut saved = Vec::with_capacity(drafts.len());
        for draft in drafts {
            let (id, revision) = (draft.id.clone(), draft.revision);
            saved.push((id, revision, core.save_draft(draft).await));
        }
        Ok(saved)
    })
}

/// Save the windows to reopen. The save is running when this returns, whatever
/// becomes of the receiver.
#[cfg(feature = "desktop")]
pub fn save_open_windows(
    core: Arc<AppCore>,
    windows: Vec<eidola_app_core::open_windows::OpenWindow>,
    revision: u64,
) -> oneshot::Receiver<Result<bool, AppError>> {
    spawn_oneshot(core, move |core| async move {
        core.save_open_windows(windows, revision).await
    })
}

/// Edit a post in place — append a new human generation of its item (the
/// inline-edit commit). No credential, no model call.
pub fn edit_post(
    core: Arc<AppCore>,
    action_id: String,
    new_prompt: String,
    remove_references: Vec<i64>,
) -> oneshot::Receiver<Result<PostResult, AppError>> {
    spawn_oneshot(core, move |core| async move {
        core.edit_post_with_removals(action_id, new_prompt, remove_references)
            .await
    })
}

/// Every post referencing `action_id` **that this reader could follow** — the
/// reverse index behind source-post highlights, filtered per viewer (task 37's
/// inbound-exposure decision: "you can see it" and "you can open it" are the
/// same set, so the app never paints a backlink whose click it would refuse).
/// Same-space backlinks are unaffected, since the reader takes part in the
/// space they are reading. Pure read.
pub fn references_to(
    core: Arc<AppCore>,
    action_id: String,
) -> oneshot::Receiver<Result<Vec<IncomingReference>, AppError>> {
    spawn_oneshot(core, move |core| async move {
        core.references_to_visible_to(action_id, eidola_app_core::HUMAN_PARTICIPANT_ID.to_string())
            .await
    })
}

/// The agents a reader could grant membership of a space — task 37's grant
/// picker. Viewer-scoped in app-core (a space-owned agent is listed only where
/// the viewer takes part in the space that owns it), so this passes the shared
/// human, the reader every GUI window acts as. Pure read.
pub fn list_grantable_agents(
    core: Arc<AppCore>,
    space_id: String,
) -> oneshot::Receiver<Result<Vec<eidola_app_core::GrantableAgent>, AppError>> {
    spawn_oneshot(core, move |core| async move {
        core.list_grantable_agents(space_id, eidola_app_core::HUMAN_PARTICIPANT_ID.to_string())
            .await
    })
}

/// Every turn's operational trace in a space — the tool rounds and decline
/// decisions the post tree collapses out, each anchored to a post the tree
/// does render (task 34). Pure read.
pub fn space_traces(
    core: Arc<AppCore>,
    space_id: String,
) -> oneshot::Receiver<Result<Vec<PostTrace>, AppError>> {
    spawn_oneshot(core, move |core| async move {
        core.space_traces(space_id).await
    })
}

/// The `(item_id, space_id)` of a persisted action (`None` if unknown) —
/// resolves where a quoted post lives before navigating a footnote: its item
/// finds the tip that superseded an edited generation in *this* space, its
/// space opens the window for a genuinely cross-space reference.
///
/// **Membership-gated** (task 37 rule 4): the reader is the shared human, and a
/// reference into a space they take no part in — an agent's notebook is the one
/// that exists — refuses with `AppError::NotAParticipant`, which the view
/// renders as its own notice. The gate lives in app-core, on the read itself,
/// so the click path and the agent's tool call answer to one rule.
pub fn action_location(
    core: Arc<AppCore>,
    action_id: String,
) -> oneshot::Receiver<Result<Option<(String, String)>, AppError>> {
    spawn_oneshot(core, move |core| async move {
        core.action_location(eidola_app_core::HUMAN_PARTICIPANT_ID.to_string(), action_id)
            .await
    })
}

/// Regenerate an inference — append a new agent generation of its item,
/// **streaming**. Same event/completion pair as [`respond_stream_as`]: deltas
/// arrive on the first channel, the finished turn on the second.
///
/// The streaming door is the one a window uses. A regeneration can run for many
/// minutes on a reasoning model, and the blocking twin shows nothing at all
/// until it lands — indistinguishable, from the reader's side, from a button
/// that did nothing.
pub fn regenerate_stream(
    core: Arc<AppCore>,
    action_id: String,
    model: String,
) -> (
    mpsc::UnboundedReceiver<ChatStreamEvent>,
    oneshot::Receiver<Result<ChatResult, AppError>>,
) {
    let (event_tx, event_rx) = mpsc::unbounded_channel();
    let (done_tx, done_rx) = oneshot::channel();
    crate::bridge::spawn(core.clone(), async move {
        let res = core.regenerate_stream(action_id, model, event_tx).await;
        let _ = done_tx.send(res);
    });
    (event_rx, done_rx)
}

/// Continue an answer that stopped at its length limit
/// (`AppCore::continue_stream`): deltas on the first channel — opening with the
/// text being continued — and the finished turn on the second.
pub fn continue_stream(
    core: Arc<AppCore>,
    action_id: String,
) -> (
    mpsc::UnboundedReceiver<ChatStreamEvent>,
    oneshot::Receiver<Result<ChatResult, AppError>>,
) {
    let (event_tx, event_rx) = mpsc::unbounded_channel();
    let (done_tx, done_rx) = oneshot::channel();
    crate::bridge::spawn(core.clone(), async move {
        let res = core.continue_stream(action_id, event_tx).await;
        let _ = done_tx.send(res);
    });
    (event_rx, done_rx)
}

/// **When the regeneration running against `item_id` ends** — however it ends.
/// Resolves at once when nothing is running against it.
///
/// The other half of the claim a refused `regenerate_stream` reports. A surface
/// that was refused has to be able to stop saying so, and a regeneration that
/// *fails* writes no successor for a transcript refresh to notice — so the end
/// is published from the one place that knows it rather than inferred from the
/// tree.
pub fn regeneration_settled(core: Arc<AppCore>, item_id: String) -> oneshot::Receiver<()> {
    let (tx, rx) = oneshot::channel();
    crate::bridge::spawn(core.clone(), async move {
        core.regeneration_settled(item_id).await;
        let _ = tx.send(());
    });
    rx
}

/// Load a space's threaded-post render tree (the reopened-space initial load
/// and the post-stream reload). The flattened `PostNode` list the transcript
/// renders from — see `AppCore::get_space_tree` — **and the change-bus
/// watermark this read may claim to cover**.
///
/// The watermark is sampled here rather than at the four call sites, and it is
/// sampled *before* the read: an invalidation numbered below it announced a
/// write that had already committed when this read began, so this read saw it;
/// one numbered at or above may have landed while the read was running, and
/// only that one still has to be replayed. Taking it beside the read is what
/// keeps the pairing honest — a caller cannot sample it late, or forget to.
pub fn get_space_tree(
    core: Arc<AppCore>,
    space_id: String,
) -> oneshot::Receiver<Result<(Vec<PostNode>, u64), AppError>> {
    spawn_oneshot(core, move |core| async move {
        let covers_through = core.change_seq();
        core.get_space_tree(space_id)
            .await
            .map(|nodes| (nodes, covers_through))
    })
}

// ---------------------------------------------------------------------------
// The Record — windowed read-only queries (becomes a window-scoped reader
// entity in step 3).
// ---------------------------------------------------------------------------

pub fn list_attestations(
    core: Arc<AppCore>,
    limit: i64,
    offset: i64,
) -> oneshot::Receiver<Result<Vec<AttestationInfo>, AppError>> {
    spawn_oneshot(core, move |core| async move {
        core.list_attestations(limit, offset).await
    })
}

pub fn attestation_detail(
    core: Arc<AppCore>,
    hash: String,
) -> oneshot::Receiver<Result<Option<AttestationDetail>, AppError>> {
    spawn_oneshot(core, move |core| async move {
        core.attestation_detail(hash).await
    })
}

pub fn list_requests(
    core: Arc<AppCore>,
    limit: i64,
    offset: i64,
) -> oneshot::Receiver<Result<Vec<RequestInfo>, AppError>> {
    spawn_oneshot(core, move |core| async move {
        core.list_requests(limit, offset).await
    })
}

pub fn request_detail(
    core: Arc<AppCore>,
    id: String,
) -> oneshot::Receiver<Result<Option<RequestDetail>, AppError>> {
    spawn_oneshot(
        core,
        move |core| async move { core.request_detail(id).await },
    )
}

pub fn spend_trail(
    core: Arc<AppCore>,
    limit: i64,
    offset: i64,
) -> oneshot::Receiver<Result<Vec<SpendTrailEntry>, AppError>> {
    spawn_oneshot(core, move |core| async move {
        core.spend_trail(limit, offset).await
    })
}

/// Spawn `make_fut` on the core runtime and hand back a oneshot receiver for
/// its result. The shared spine of the Record + space-message bridges, which
/// own their gpui `Task` directly (they await this receiver inside it).
fn spawn_oneshot<MakeFut, Fut, T>(
    core: Arc<AppCore>,
    make_fut: MakeFut,
) -> oneshot::Receiver<Result<T, AppError>>
where
    MakeFut: FnOnce(Arc<AppCore>) -> Fut + crate::bridge::MaybeSend + 'static,
    Fut: std::future::Future<Output = Result<T, AppError>> + crate::bridge::MaybeSend + 'static,
    T: crate::bridge::MaybeSend + 'static,
{
    let (tx, rx) = oneshot::channel();
    crate::bridge::spawn(core.clone(), async move {
        let _ = tx.send(make_fut(core).await);
    });
    rx
}
