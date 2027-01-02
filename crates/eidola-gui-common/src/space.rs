//! `Space` — the per-conversation domain entity.
//!
//! Per `crates/eidola-gui/STATE.md` ("Space entities — shared, registried"),
//! a `Space` is a long-lived gpui entity owning *everything* about one
//! conversation: the transcript (`Loadable<Vec<ChatMessageView>>`), the live
//! streaming turns, and the space id — which it has from birth, because a
//! space is created durably when its window opens. It is created and shared
//! through [`crate::stores::SpacesStore`]'s registry, so **two windows on the
//! same space hold the same entity** — a submit/stream in one window appears in the
//! other, structurally.
//!
//! Tasks-as-fields, per the doctrine:
//!
//! - `post_runner` is the **exclusive mutation slot** (`Option<Task<()>>`) for
//!   the save-side operations — submit (post + notification plan), post-only,
//!   edit, regenerate. A mutation while one is in flight is a no-op.
//! - `turn_runners` is the **keyed slot map** (`HashMap<u64, Task<()>>`) for
//!   streaming response turns — STATE.md's "independent per-key work" pattern.
//!   A submit's notification plan can fan out to several participants at once
//!   (Participants v1), and each turn owns its own runner + streaming buffers,
//!   so concurrent turns stream side by side and one turn's failure never
//!   disturbs its siblings.
//! - `load_task` owns the reopened-space initial transcript load (supersede
//!   slot).
//!
//! No `.detach()`: every async operation lives in an owned field on the
//! entity and dies with it.
//!
//! `Space` is an [`EventEmitter`] of [`SpaceEvent`] so window-local views can
//! react *semantically* (e.g. tail-scroll only on `StreamDelta`) on top of the
//! plain `cx.observe` re-render path.

use eidola_app_core::{ParticipantKind, PostRole};
use std::collections::HashMap;
use std::sync::Arc;

use eidola_app_core::changes::ChangeOrigin;
use eidola_app_core::error::AppError;
use eidola_app_core::{
    ActionType, AppCore, ChatResult, ChatStreamEvent, IncomingReference, NotificationPlan,
    PostNode, PostReference, PostTrace, ReferenceSpec, SpaceMessage,
};
use gpui::{AnyWindowHandle, App, Context, EventEmitter, SharedString, Task, WindowId};
use tokio::sync::oneshot;

use crate::bridge;
use crate::i18n::msg;
use crate::loadable::Loadable;

/// One in-flight assistant response's buffers. `reasoning` and `content` grow
/// as deltas arrive; on completion the captured reasoning is moved onto the
/// just-finalized assistant entry in the transcript so the disclosure remains
/// available after the stream ends.
#[derive(Default, Clone)]
pub struct StreamingResponse {
    pub reasoning: String,
    pub content: String,
    /// Whether the reasoning disclosure is open. Independent of whether
    /// reasoning has any content yet.
    pub expanded: bool,
    /// In-stream error: the stream produced something the user should see,
    /// but the request as a whole has not necessarily failed.
    pub error: Option<String>,
    /// The answer's connection was lost and the turn is going on with it
    /// ([`ChatStreamEvent::Reconnecting`]). It ends with the turn, whatever
    /// the turn ends in, since this is the turn's.
    pub reconnecting: bool,
}

impl StreamingResponse {
    /// Take in the turn's next event.
    fn take(&mut self, event: &ChatStreamEvent) {
        if let ChatStreamEvent::Reconnecting(reconnecting) = event {
            self.reconnecting = *reconnecting;
        }
        event.apply(&mut self.content, &mut self.reasoning);
    }
}

/// One in-flight **turn** — a streaming response from one participant to one
/// post. Several can run concurrently (a submit's notification fan-out); each
/// renders as its own synthetic streaming leaf attached at its target, in
/// `seq` (start-time) order, so concurrent replies land as timestamp-ordered
/// sibling branches.
#[derive(Clone)]
pub struct StreamingTurn {
    /// Monotonic per-space turn sequence — the stable render key.
    pub seq: u64,
    /// The responding participant (`None` for a stub-mode synthetic turn,
    /// where no plan was computable).
    pub participant_id: Option<String>,
    /// The post being answered (`None` for a stub-mode synthetic turn on a
    /// not-yet-persisted post — the view attaches it at the selected leaf).
    pub target_action_id: Option<String>,
    /// The live buffers.
    pub response: StreamingResponse,
    /// Whether this turn **replaces** `target_action_id`'s post rather than
    /// replying to it — a regeneration in flight.
    ///
    /// It changes where the turn renders, and that is the whole reason it is
    /// carried: a reply grows a new leaf under its target, while a
    /// regeneration is a new version of the target itself. Drawn as a leaf it
    /// would read as an answer to the post it is about to become — a branch
    /// that never existed — and the reader would watch a conversation gain a
    /// turn it is not gaining.
    pub revising: bool,
    /// A revising turn that **continues** its target rather than replacing it
    /// ([`Space::continue_post`]): its stream opens with the target's own text,
    /// so until anything arrives the render keeps the target's body on screen
    /// beneath the pending line, instead of the blank a regeneration starts
    /// from.
    pub continuing: bool,
}

/// Whether a failure is worth offering **Retry** for — i.e. whether re-asking
/// could plausibly succeed *given the affordances this app has*.
///
/// That last clause is why the question is answered here and not in app-core:
/// the core ships typed variants and no opinion about what a reader can do
/// next, and retryability is exactly such an opinion. It is also why the
/// default is `true` — a network blip recovers, credits get topped up, a
/// missing model gets configured, so almost every refusal is worth another
/// press, and a new variant should keep that behaviour until somebody decides
/// otherwise rather than silently losing its recovery path.
///
/// The exception is a refusal nothing in the app can lift.
/// [`AppError::SpaceArchived`] is the first: archival is what closes a
/// conversation, and there is **no unarchive door anywhere in this
/// application** — the Library lists only live spaces and offers Archive, and
/// nothing offers the reverse. So a Retry there could only ever re-hit the
/// same guard, and an affordance that cannot succeed is worse than none: it
/// invites the reader to keep pressing while the explanation stays put.
///
/// The explanation itself is not affected — see
/// `SpaceView::render_error_band`. What goes is the button, not the sentence.
pub(crate) fn is_retryable(e: &AppError) -> bool {
    !matches!(e, AppError::SpaceArchived { .. })
}

/// The turn a failed ask leaves behind — who was asked, about what — so the
/// recovery notice's Retry can re-ask the *same* participant without
/// disturbing any sibling turns still streaming.
///
/// **Only a retryable failure leaves one** ([`is_retryable`]): the record *is*
/// what arms Retry ([`Space::can_retry`]), so a permanent refusal recording one
/// would offer a button whose only possible outcome is the same refusal again.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FailedTurn {
    pub participant_id: String,
    pub target_action_id: String,
}

/// One content block's span within a post's concatenated body text — the
/// mapping a selection quote needs. The body a post's editor renders is the
/// blocks' texts joined with no separator, so a selection's editor-buffer
/// byte range maps to (`block_id`, block-relative range) by subtracting the
/// span start; a selection crossing block boundaries names no single block
/// and is not quotable.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PostBlockSpan {
    /// The content block's id (`PostBlock.id`) — what a `ReferenceSpec` names.
    pub block_id: String,
    /// This block's byte range within the concatenated content.
    pub range: std::ops::Range<usize>,
}

/// A single rendered chat row: the persisted post plus the author identity
/// shown in its gutter, and any reasoning captured for it during streaming.
///
/// The post tree feeds this from [`PostNode`]
/// (`AppCore::get_space_tree`): the `author` is who the gutter names, and
/// `action_id` / `item_id` carry the stable post identity the hover
/// affordances (reply / edit / regenerate) wire to. `message` (role +
/// concatenated text) is retained for the body render and the test API.
/// Synthetic rows (the optimistic user turn, test fixtures) come through
/// [`Self::new`], which derives the author from the role and leaves the ids
/// `None`.
///
/// Reasoning is **durable**: an inference's captured thinking is persisted as
/// a `thinking` content block beside its `text` block, so a re-loaded space
/// still shows the disclosure. [`Self::from_post`] splits the two — `text`
/// blocks are the readable body (and the only quotable ones), the `thinking`
/// block is the disclosure. The in-flight capture on `StreamingResponse` is
/// still attached at finalize so the disclosure never blinks out in the frame
/// between the stream ending and the reload landing.
#[derive(Clone)]
pub struct ChatMessageView {
    pub message: SpaceMessage,
    /// Who the gutter attributes this row to.
    pub author: Author,
    /// The post's current-generation action id, when this row came from the
    /// post tree (`None` for synthetic/optimistic/test rows). The hover
    /// affordances key off this.
    pub action_id: Option<String>,
    /// The post's stable item id (see `action_id`).
    pub item_id: Option<String>,
    /// The structural reply antecedent — the action this post replies to
    /// (`None` for a root). The space-tree view relinks the flat transcript
    /// into a navigable tree through this edge.
    pub parent_action_id: Option<String>,
    /// The model that produced an inference row (`None` for human/synthetic
    /// rows). Regenerate re-uses the post's own recorded model.
    pub model: Option<String>,
    /// Wall-clock creation time (unix seconds) of the post, for the gutter
    /// time byline. `0` for synthetic rows with no persisted timestamp.
    pub created_at: i64,
    /// Thread depth from the flattener: `0` is the spine, `> 0` an indented
    /// branch. Drives the branch indent + margin rail in the render.
    pub depth: usize,
    /// `true` when this post is a non-first reply to its parent (a branch head).
    pub is_branch: bool,
    /// Total generations of this item (`>= 1`); `> 1` means the post has been
    /// edited/regenerated and a generation switcher applies.
    pub generation_count: i64,
    /// Non-structural antecedent links (`reference` edges) — the post's quoted
    /// references. The body's `{{ embed N }}` markers materialize from these
    /// (via the embed map) and the footnote rail lists them below the body.
    pub references: Vec<PostReference>,
    /// The content blocks' spans within `message.content` (see
    /// [`PostBlockSpan`]) — what maps a selection to a quotable block range.
    pub blocks: Vec<PostBlockSpan>,
    pub reasoning: Option<String>,
    pub reasoning_expanded: bool,
    /// Whether **Regenerate** applies to this post — true only for an agent's
    /// *inferred* answer.
    ///
    /// Carried rather than derived from [`Self::message`]'s role, because the
    /// role cannot answer it: an agent-authored `brief` renders in the same
    /// `assistant` slot (it is that agent's own words, so the byline and the
    /// column are right) and regenerating one is refused by the core —
    /// `AppError::WrongPostKind`, since a brief was never inferred and there is
    /// no attempt to repeat. Offering a verb whose only outcome is that refusal
    /// is the affordance lying about what it does, so the fact travels from
    /// where the action type is known and the gutter reads it.
    pub regenerable: bool,
    /// This generation stopped at the model's completion ceiling — the durable
    /// half of the cut-off mark, carried from the post's own row so a space
    /// that was closed and reopened still says it.
    pub truncated: bool,
    /// It can be continued (`PostNode::continuable`, the rule app-core's door
    /// applies), so the cut-off mark offers **Continue**.
    pub continuable: bool,
}

impl ChatMessageView {
    /// A synthetic row from a role/content message (the optimistic user turn
    /// and test fixtures). The author is derived from the role; the post ids
    /// are unknown until the row is reloaded from the tree.
    pub fn new(message: SpaceMessage) -> Self {
        let author = Author::of_role(message.role);
        Self {
            message,
            author,
            action_id: None,
            item_id: None,
            parent_action_id: None,
            model: None,
            created_at: 0,
            depth: 0,
            is_branch: false,
            generation_count: 1,
            references: Vec::new(),
            blocks: Vec::new(),
            reasoning: None,
            reasoning_expanded: false,
            // A synthetic row has no persisted action to regenerate.
            regenerable: false,
            // …and no persisted row that could have recorded a ceiling.
            truncated: false,
            continuable: false,
        }
    }

    /// A row from the persisted post tree: the body is the post's concatenated
    /// **text** blocks, the author is its participant identity, and the post
    /// ids are carried for hover wiring. A `thinking` block (the model's own
    /// reasoning, persisted by `TurnPrep::persist_turn`) is lifted out of the
    /// body into [`Self::reasoning`] — it is a disclosure, not prose: it must
    /// not join the reading column, and it must not be quotable (the block
    /// spans that back a selection→quote carry only text blocks).
    pub fn from_post(node: PostNode) -> Self {
        let role = match node.action_type {
            ActionType::UserInput => PostRole::User,
            ActionType::Inference => PostRole::Assistant,
            ActionType::Error => PostRole::Error,
            // An agent-authored post that was not inferred — today the `brief`
            // that opens a delegated conversation. Its author is an agent, so
            // it belongs in the same column under the same byline; what it is
            // not is a *response*, which `regenerable` below is what records.
            _ => PostRole::Assistant,
        };
        // Mirrors the core's own rule for `regenerate` (an `inference` tip), so
        // the affordance and the refusal cannot disagree.
        let regenerable = node.action_type == ActionType::Inference;
        // Concatenate the text blocks, recording each block's span within the
        // joined content (the selection→quote mapping); collect the thinking
        // blocks separately as the disclosure.
        let mut content = String::new();
        let mut blocks = Vec::new();
        let mut reasoning = String::new();
        for b in &node.blocks {
            let Some(text) = b.text.as_deref() else {
                continue;
            };
            match b.block_type.as_str() {
                "text" => {
                    let start = content.len();
                    content.push_str(text);
                    blocks.push(PostBlockSpan {
                        block_id: b.id.clone(),
                        range: start..content.len(),
                    });
                }
                "thinking" => reasoning.push_str(text),
                // Other typed blocks (tool_use/…) have no v1 render.
                _ => {}
            }
        }
        let author = Author::of(node.participant.kind, &node.participant.label);
        Self {
            message: SpaceMessage { role, content },
            author,
            action_id: Some(node.action_id),
            item_id: Some(node.item_id),
            parent_action_id: node.parent_action_id,
            model: node.model,
            created_at: node.created_at,
            depth: node.depth,
            is_branch: node.is_branch,
            generation_count: node.generation_count,
            references: node.references,
            blocks,
            reasoning: (!reasoning.is_empty()).then_some(reasoning),
            reasoning_expanded: false,
            regenerable,
            truncated: node.truncated,
            continuable: node.continuable,
        }
    }
}

/// Who a row is attributed to: an identity, worded only when it is shown, so
/// the name follows the reader's language.
///
/// **The `(kind, label)` pair is the unit, and [`Author::of`] is the only place
/// it is read.** The *local* human (the generic "user" participant) reads as
/// "You"; any other human reads by name (multi-party spaces); an agent's byline
/// is its label, or "Eidola" where its space named none; the harness is
/// "System". A label alone is not renderable: the schema's non-NULL "override to
/// empty" makes a blank effective label a real state, and what to say instead
/// depends entirely on the kind. So the post gutter and the footnote rail
/// ([`crate::space_view::references`], which sees only what a reference edge
/// carries) both come through here, and one author has one name in a window.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Author {
    /// The reader.
    You,
    /// An agent its space gave no name.
    Eidola,
    /// The app itself.
    System,
    /// A row that stands for a failure rather than for anyone's words.
    Error,
    /// A participant by its own label, which is never translated.
    Named(String),
    /// An identity that names nobody: a kind with no fallback of its own and no
    /// label to fall back on. Each surface has its own word for that (the
    /// gutter's dash, the rail's "another space").
    Nobody,
}

impl Author {
    /// The author a participant's `(kind, label)` pair names.
    pub fn of(kind: ParticipantKind, label: &str) -> Self {
        let label = label.trim();
        match kind {
            ParticipantKind::Human if label.is_empty() || label.eq_ignore_ascii_case("user") => {
                Self::You
            }
            ParticipantKind::Agent if label.is_empty() => Self::Eidola,
            ParticipantKind::System => Self::System,
            _ if !label.is_empty() => Self::Named(label.to_string()),
            _ => Self::Nobody,
        }
    }

    /// The author of a synthetic row, from its chat role.
    fn of_role(role: PostRole) -> Self {
        match role {
            PostRole::User => Self::You,
            PostRole::Assistant => Self::Eidola,
            PostRole::Error => Self::Error,
        }
    }

    /// The name a reader sees, or `None` for [`Self::Nobody`].
    pub fn name(&self, cx: &App) -> Option<SharedString> {
        Some(match self {
            Self::You => msg::chat_author_you(cx),
            Self::Eidola => "Eidola".into(),
            Self::System => msg::chat_author_system(cx),
            Self::Error => msg::chat_author_error(cx),
            Self::Named(label) => label.clone().into(),
            Self::Nobody => return None,
        })
    }

    /// The post gutter's byline: the name, or a dash where nobody is named.
    pub fn byline(&self, cx: &App) -> SharedString {
        self.name(cx).unwrap_or_else(|| "—".into())
    }
}

/// [`Author`] for a surface that is *naming a participant row* rather than
/// attributing a post — a roster entry, a verb's accessible name, a
/// confirmation sentence, an error line.
///
/// Same rule, one fallback: a roster row always has a row to name, so an
/// identity the rule declines to name falls back to its own label. **The rule,
/// not the raw label**, because the label is the *wire* representation: the
/// seeded human's is `User`, so a model is never told the other participant is
/// "you", and a surface printing `p.label` directly would show the reader that.
///
/// **Not for an editor's field.** A Name input edits the stored label and its
/// value is written back, so seeding it from the presentation rule would rename
/// the participant to its own display name on the next Save.
pub fn display_name_for_participant(kind: ParticipantKind, label: &str, cx: &App) -> String {
    Author::of(kind, label)
        .name(cx)
        .map_or_else(|| label.trim().to_string(), |name| name.to_string())
}

/// Map a freshly-loaded post tree into render rows.
fn views_from_nodes(nodes: Vec<PostNode>) -> Vec<ChatMessageView> {
    nodes.into_iter().map(ChatMessageView::from_post).collect()
}

/// The optimistic user turn a save appends before its post is durable.
///
/// **It carries `reply_to` as its structural parent.** Without it the row is
/// unparented, and `space_view::model::build_tree` chains an unparented row
/// onto the previous row in the flat list — which is the *tail of the
/// transcript*, not the post being replied to. Posting into a **branch** then
/// momentarily emptied that branch of everything but its first sibling; gpui
/// clamps the parent strip's scroll offset to the single remaining page, and
/// the branch selection was gone by the time the reload restored the second
/// child. Carrying the parent keeps the new post in the very slot the draft
/// occupied, so the selected branch survives the save with no re-selection
/// dance and no visible flash.
fn optimistic_user_turn(prompt: &str, reply_to: Option<&str>) -> ChatMessageView {
    let mut view = ChatMessageView::new(SpaceMessage {
        role: PostRole::User,
        content: prompt.to_string(),
    });
    view.parent_action_id = reply_to.map(str::to_string);
    view
}

/// Semantic events a `Space` emits. `cx.observe` covers plain re-render; these
/// let a view react to *what* happened (tail-scroll only on `StreamDelta`, a
/// failure band on `Failed`, etc.).
#[derive(Clone, Debug)]
pub enum SpaceEvent {
    /// The transcript message list changed (a reload landed, or a submit
    /// appended the user's turn / finalized an assistant's).
    MessagesChanged,
    /// A streaming delta arrived (reasoning or content). The tail-scroll
    /// policy keys off this.
    StreamDelta,
    /// A turn finished (success): its response is finalized into the
    /// transcript and its streaming buffers have been cleared. Also emitted
    /// when a plain post persists — either way the space now has a durable id,
    /// which is what the registry's blank-space adoption keys off.
    StreamEnded,
    /// A **keyed turn** finished successfully, naming itself by the `seq`
    /// [`Space::ask`] handed back and by the post it wrote (`None` for a
    /// decline — the turn produced no post). Emitted beside `StreamEnded`,
    /// which says only *that* an exchange settled.
    ///
    /// It exists because a turn's streaming leaf is an ephemeral render key:
    /// the moment the turn lands, the leaf is gone and the persisted response
    /// takes its place. Anything that deferred work onto the leaf — the view's
    /// branch selection ([`crate::space_view::SpaceView::select_turn_branch`])
    /// — must be able to follow the turn across that swap, which needs both
    /// halves of the identity in one event.
    TurnEnded {
        seq: u64,
        response_action_id: Option<String>,
        /// This turn's answer was **cut off**, at its length allowance or by a
        /// lost connection, rather than ending because the model was finished —
        /// with answer text or before any. The live half of the cut-off mark:
        /// the post's own row carries the durable half (`PostData::truncated`),
        /// and this marks the generation in the frames before the reload that
        /// brings the row in.
        truncated: bool,
    },
    /// A mutation or turn failed with a typed error. The view routes
    /// onboarding-degraded states (`InsufficientBalance`) off this; a failed
    /// *turn* additionally records [`Space::failed_turn`] so the notice's
    /// Retry can re-ask the same participant.
    Failed(AppError),
    /// The durable write of one accepted composer post has settled. This
    /// precedes notification planning and transcript reloads: failures in
    /// either of those later steps must never turn a saved post back into a
    /// draft. Only the sending view holds the editor for this sequence.
    PostSettled {
        sequence: u64,
        result: Result<(), AppError>,
    },
    /// A regeneration was refused because one is **already running against that
    /// generation** somewhere this window cannot see (the process-wide claim —
    /// `AppError::RegenerationInFlight`). Nothing failed and nothing is lost:
    /// the work is finishing elsewhere and its result arrives here on the bus.
    ///
    /// It is deliberately not a [`Self::Failed`]: the recovery notice has no
    /// end to this state to key on — the completion arrives as a transcript
    /// refresh, never as a `StreamEnded` — so a notice would stand saying the
    /// answer is being regenerated long after the regenerated answer had
    /// arrived. Naming the **generation** instead lets the surface hold it in
    /// state the completion itself removes: the regeneration supersedes that
    /// action id, and the mark goes with the post it was about.
    RegenerationCollided { action_id: String },
    /// The regeneration a [`Self::RegenerationCollided`] met has **ended**,
    /// however it ended — the process-wide claim was released.
    ///
    /// Supersession is only half an ending. A regeneration that succeeds leaves
    /// a new generation, and the mark goes with the one it replaced; a
    /// regeneration that *fails* writes no successor at all — no action row,
    /// and for a ceiling truncation only a Record entry attached to nothing —
    /// so a surface waiting on the transcript alone would go on saying the
    /// answer was being regenerated for the life of the window. The claim's
    /// release is the fact that ends it, and app-core publishes it
    /// ([`eidola_app_core::AppCore::regeneration_settled`]) rather than leaving
    /// it to be inferred from a tree that never changed.
    RegenerationSettled { action_id: String },
    /// A submit's (or a driven turn's) notification plan hit the space's
    /// cascade limit at `target_action_id` — the resumable paused state. The
    /// view renders a quiet, dismissible "cascade limit reached — ask to
    /// continue" notice whose action is an explicit ask (which bypasses the
    /// guard by construction).
    CascadePaused {
        depth: i64,
        limit: i64,
        target_action_id: String,
    },
}

pub struct Space {
    app_core: Option<Arc<AppCore>>,
    /// The space id. Always present: a new space's row is committed when its
    /// window opens, so the registry holds the entity under this key from the
    /// first frame (see [`crate::stores::SpacesStore`]).
    id: String,
    /// The conversation transcript.
    transcript: Loadable<Vec<ChatMessageView>>,
    /// The in-flight streaming turns, in start order (`seq` ascending) — the
    /// timestamp order concurrent sibling replies land in.
    streams: Vec<StreamingTurn>,
    /// Monotonic source for [`StreamingTurn::seq`].
    next_turn_seq: u64,
    /// The model handed to the most recent regenerate (set before the backend
    /// guard). Behavior tests assert against this to prove what a real
    /// regenerate would use.
    last_submitted_model: Option<String>,
    /// The quoted references handed to the most recent accepted post, and the
    /// reference ordinals handed to the most recent accepted edit — both
    /// recorded **before** the backend guard, exactly like
    /// `last_submitted_model`, so behavior tests can assert what a real post
    /// or edit would carry without a live core.
    last_submitted_references: Vec<ReferenceSpec>,
    last_edit_removals: Vec<i64>,
    last_edit_text: String,
    /// The exclusive mutation slot: submit's post phase, post-only, edit,
    /// regenerate. While `Some`, another mutation is a no-op.
    post_runner: Option<Task<()>>,
    /// Identity of the latest accepted composer post, shared across windows.
    post_sequence: u64,
    /// One runner per in-flight streaming turn, keyed by `seq` — the doctrine's
    /// keyed-slot pattern. Removing an entry cancels that turn only.
    turn_runners: HashMap<u64, Task<()>>,
    /// One waiter per standing regeneration **collision**, keyed by the
    /// generation the refused press named — each awaiting the end of the
    /// regeneration it collided with (see [`Self::collide_revision`]).
    ///
    /// Deliberately **not** counted by [`Self::is_busy`]: nothing of this
    /// space's is running. A waiter is doing exactly one thing — listening for
    /// somebody else's turn to finish — and a space that refused to accept a
    /// post while it listened would be busy on another window's behalf.
    collision_waiters: HashMap<String, Task<()>>,
    /// The turn a failed ask leaves behind (who + what), for Retry.
    failed_turn: Option<FailedTurn>,
    /// Supersede slot for the reopened-space initial transcript load.
    load_task: Option<Task<()>>,
    /// A transcript invalidation that arrived while this space owned the
    /// transcript's truth, deferred rather than dropped — see
    /// [`Self::invalidate_transcript`] and [`Self::settle_transcript_debt`].
    ///
    /// This one is the *undecidable* debt: a rename, a lagged bus, anything
    /// that arrives without a place in the write stream. It is always replayed.
    pending_transcript_refresh: bool,
    /// The highest `ChangeEvent::seq` deferred while busy, `0` for none — the
    /// *decidable* debt (see [`Self::settle_transcript_debt`]).
    pending_transcript_seq: u64,
    /// The change-bus watermark the transcript in hand was read at: every write
    /// numbered below it had committed before that read began, so the read
    /// contains it. `0` until the first read lands.
    transcript_covers_through: u64,
    /// **Incoming references**, keyed by the quoted post's action id: every
    /// current-generation post quoting a range of that post
    /// (`AppCore::references_to`). This is the data behind the source-post
    /// highlights ("this passage was quoted") and their click-to-navigate.
    ///
    /// It lives here, on the shared per-space entity, rather than in a window:
    /// it is durable, queryable, per-space domain data, so two windows on one
    /// space must paint identical highlights and a `Change::Space` must
    /// refresh both (STATE.md — "views never own domain data"). It is loaded
    /// **lazily per post** (`ensure_incoming_references`, keyed fetch slots —
    /// STATE.md's "independent per-key work") rather than eagerly with the
    /// transcript, so the cost is one query per *rendered* post, not one per
    /// transcript row.
    incoming_refs: HashMap<String, Loadable<Vec<IncomingReference>>>,
    /// Per-key fetch slots for `incoming_refs`. Replacing an entry cancels
    /// that post's in-flight fetch and nothing else.
    incoming_ref_tasks: HashMap<String, Task<()>>,
    /// **Trace disclosures**, keyed by the post they hang under: every turn's
    /// tool rounds and decline decisions (`AppCore::space_traces`) — the
    /// actions the post tree deliberately collapses out.
    ///
    /// Space-wide rather than per-post (unlike `incoming_refs`): one query
    /// answers the whole space, and a turn's trace is by construction local to
    /// the space that ran it. It lives on the shared entity for the same
    /// reason the reverse index does — two windows on one space must disclose
    /// the same activity, and `Change::Space` must refresh both.
    traces: Loadable<HashMap<String, Vec<PostTrace>>>,
    /// Supersede slot for the trace fetch.
    traces_task: Option<Task<()>>,
    /// Which disclosures are open, by **turn** (`PostTrace::id`) — several
    /// turns can hang under one post, so the anchor is not an identity. Pure
    /// view state, but held here (as `ChatMessageView::reasoning_expanded` is)
    /// so a reload — or the other window on the same space — can't collapse one
    /// under the reader.
    traces_expanded: std::collections::HashSet<String>,
    /// Quotes handed to this space from **other windows** — a
    /// cross-space quote creation, in flight.
    ///
    /// A draft is window-local by design (STATE.md: two windows on one space
    /// are two cursors), so a quote made in space A's window cannot be written
    /// into space B's composer directly: the two windows share nothing but this
    /// entity. So the entity is the courier — a **queue** the receiving view
    /// drains, after which each offer is an ordinary pending reference and
    /// nothing durable happens until the draft is posted (accept-before-consume,
    /// exactly as an in-space quote).
    ///
    /// **A queue, not a slot** (Codex review, PR #280). Each entry is a
    /// confirmed act over a passage the reader chose, and quotes *compose* — a
    /// draft carries as many references as it is given. A slot dropped the
    /// first of two confirms silently whenever the destination had not redrawn
    /// in between, which a minimised window makes ordinary. Order is the order
    /// they were confirmed in, and that is the order their ordinals take.
    ///
    /// Entries are **addressed** (see [`PendingOffer::to`]) because "which
    /// window" has to mean "the one the reader is looking at".
    offered_quotes: std::collections::VecDeque<PendingOffer>,
    /// Whether this id is known to name a row — see [`RowState`]. `None` for
    /// all but a few frames of a space's life.
    ///
    /// Its purpose is to **order this window's own calls against whatever is
    /// deciding the row**, in both directions. After ⌘N that is the insert:
    /// the two are independent work on one runtime, so without it a Send
    /// pressed in the frames after ⌘N can reach `post`'s space-existence check
    /// first and be refused for a space that then exists perfectly well — and
    /// the failure completion's reload takes the thought the reader had
    /// already typed off the screen with it. On a space reopened out of the
    /// Library it is the **disposal**: a window that opens while an untouched
    /// space is being judged must not read or write against it until the
    /// verdict is in, or it will offer a composer over a conversation that is
    /// about to stop existing. Only *calls* wait; the first frame never does,
    /// which is what keeps the page instant either way.
    row: Option<RowState>,
    /// The windows currently drawing this space, in the order they opened.
    ///
    /// A space is *not* a singleton on screen (see the GUI AGENTS.md window
    /// model), and the entity is the only thing its windows share — so a
    /// cross-window handoff that must land somewhere the reader can see has to
    /// ask *here* whether this conversation is already open. Weakly, in effect:
    /// a handle whose window has gone is dropped by [`Space::open_windows`],
    /// the only reader, which answers against `cx.windows()`.
    windows: Vec<AnyWindowHandle>,
}

/// Whether the row an entity's id names is **settled**. `None` on the entity
/// means it is — the ordinary case, and the one every space is in for all but
/// a few frames of its life.
///
/// Two writes can leave it unsettled, and they are mirror images: the insert
/// behind ⌘N, deciding whether the row will exist, and the disposal of an
/// untouched space, deciding whether it still does. One gate serves both
/// because the question is the same — *may I read from, or write to, this id
/// yet?* — and because a second gate would be a second thing every call has to
/// remember to consult.
enum RowState {
    /// A write that decides the row is in flight. Each entry is a read or a
    /// save-side mutation that started before it settled and is waiting it out.
    Deciding(Vec<oneshot::Sender<Result<(), AppError>>>),
    /// Settled, negatively: this id names no row and never will — the insert
    /// was refused, or a disposal found nothing worth keeping and took it.
    Gone(AppError),
}

/// A quote waiting in the mailbox, and the window it is waiting *for*.
struct PendingOffer {
    quote: OfferedQuote,
    /// The window the sender presented to the reader — the only one allowed to
    /// take this offer. `None` addresses no one in particular: the sender found
    /// no window on this space and opened one, which does not exist yet at
    /// offer time, so the next view to draw this space takes it.
    ///
    /// Without the address the mailbox is first-render-wins among *all* windows
    /// on the space, which is a coin flip between the window that was raised
    /// and any other one sharing this entity — the reader then looks at an
    /// empty composer while the passage sits in a window behind it (Codex
    /// review, PR #280).
    to: Option<WindowId>,
}

/// A quote travelling between windows (see [`Space::offer_quote`]): the write
/// spec app-core validates, plus the two strings the receiving draft's footnote
/// row needs. It carries **no** node or space of the source window — the
/// reference names a concrete generation and nothing else survives the trip.
#[derive(Clone, Debug)]
pub struct OfferedQuote {
    pub spec: eidola_app_core::ReferenceSpec,
    pub byline: gpui::SharedString,
    pub snippet: gpui::SharedString,
}

impl EventEmitter<SpaceEvent> for Space {}

impl Space {
    /// Construct the entity for a space **this client is creating** (⌘N): the
    /// id is already minted, the row is being inserted behind us, and there is
    /// by construction nothing durable to read — so the transcript starts
    /// answered-and-empty and the page is instant (STATE.md).
    ///
    /// The insert's outcome comes back through [`Self::row_committed`] /
    /// [`Self::row_is_gone`]: the first releases the mutations that were
    /// waiting it out, the second replaces the empty answer with the error, so
    /// the window says so instead of offering a composer that would write
    /// nowhere.
    pub fn created(app_core: Option<Arc<AppCore>>, id: String) -> Self {
        Self {
            app_core,
            id,
            row: Some(RowState::Deciding(Vec::new())),
            transcript: Loadable::loaded(Vec::new()),
            streams: Vec::new(),
            next_turn_seq: 0,
            last_submitted_model: None,
            last_submitted_references: Vec::new(),
            last_edit_removals: Vec::new(),
            last_edit_text: String::new(),
            post_runner: None,
            post_sequence: 0,
            turn_runners: HashMap::new(),
            collision_waiters: HashMap::new(),
            failed_turn: None,
            load_task: None,
            pending_transcript_refresh: false,
            pending_transcript_seq: 0,
            transcript_covers_through: 0,
            incoming_refs: HashMap::new(),
            incoming_ref_tasks: HashMap::new(),
            traces: Loadable::NotLoaded,
            traces_task: None,
            traces_expanded: std::collections::HashSet::new(),
            offered_quotes: std::collections::VecDeque::new(),
            windows: Vec::new(),
        }
    }

    /// The insert behind a [`Self::created`] space committed: the row exists,
    /// so every mutation that was waiting it out is released.
    pub fn row_committed(&mut self, cx: &mut Context<Self>) {
        self.settle_row(Ok(()));
        self.row = None;
        cx.notify();
    }

    /// The insert behind a [`Self::created`] space failed: the id names no
    /// row, so there is no conversation to show and nothing a composer could
    /// write into.
    ///
    /// The failure lands in the transcript cell — the same door a failed
    /// *read* of an existing space lands in — so the whole window reads it
    /// with no second mechanism: `transcript_visible` goes false (no tail
    /// composer minted against a space that does not exist), and the `Failed`
    /// event raises the window's error band with what went wrong. Any mutation
    /// waiting on the insert is released with the same error, so a Send that
    /// raced it fails for the reason it actually failed.
    pub fn row_is_gone(&mut self, error: AppError, cx: &mut Context<Self>) {
        self.settle_row(Err(error.clone()));
        self.row = Some(RowState::Gone(error.clone()));
        self.transcript = Loadable::Failed {
            error: error.clone(),
            prior: None,
        };
        cx.emit(SpaceEvent::Failed(error));
        cx.notify();
    }

    /// Hand the insert's outcome to everything waiting on it. A receiver whose
    /// mutation has since been dropped is simply gone.
    fn settle_row(&mut self, outcome: Result<(), AppError>) {
        if let Some(RowState::Deciding(waiters)) = self.row.take() {
            for tx in waiters {
                let _ = tx.send(outcome.clone());
            }
        }
    }

    /// What a save-side mutation must wait on before its own write leaves —
    /// `None` when the row already exists, which is every case but the frames
    /// between ⌘N and its insert committing.
    ///
    /// A **refused** creation answers immediately with the refusal, so a
    /// mutation against a space that was never created fails at once rather
    /// than waiting forever on a settle that has already happened.
    fn row_wait(&mut self) -> Option<oneshot::Receiver<Result<(), AppError>>> {
        match self.row.as_mut()? {
            RowState::Deciding(waiters) => {
                let (tx, rx) = oneshot::channel();
                waiters.push(tx);
                Some(rx)
            }
            RowState::Gone(error) => {
                let (tx, rx) = oneshot::channel();
                let _ = tx.send(Err(error.clone()));
                Some(rx)
            }
        }
    }

    /// Test seam: whether the row this id names is still undecided — a
    /// disposal judging it, or an insert still landing. Its whole effect is
    /// invisible until something waits on it, so a regression about the gate
    /// has to be able to see the gate.
    #[doc(hidden)]
    pub fn row_undecided_for_test(&self) -> bool {
        matches!(self.row, Some(RowState::Deciding(_)))
    }

    /// Await what [`Self::row_wait`] handed back, inside the mutation's
    /// own task — never on the frame.
    async fn await_row(
        wait: Option<oneshot::Receiver<Result<(), AppError>>>,
    ) -> Result<(), AppError> {
        let Some(rx) = wait else {
            return Ok(());
        };
        rx.await.unwrap_or_else(|_| {
            Err(AppError::Internal {
                message: "the space's creation task was dropped before it settled".into(),
            })
        })
    }

    /// Construct a space bound to an existing id and kick off the initial
    /// transcript load. The load lands via [`Self::apply_loaded_transcript`]
    /// inside the entity, so it serializes against any submit that races it.
    ///
    /// `being_decided` is for the one case where an existing id is **not**
    /// known to name a row: a disposal of this space has already been issued
    /// and its verdict has not come back. The entity is constructed normally —
    /// the window opens on the frame the reader clicked — but its reads and its
    /// writes queue behind that verdict rather than racing it, so no window can
    /// issue a call against a space something is still judging. The store
    /// settles it (see `SpacesStore::open`).
    pub fn existing(
        app_core: Option<Arc<AppCore>>,
        id: String,
        being_decided: bool,
        cx: &mut Context<Self>,
    ) -> Self {
        let mut space = Self {
            app_core: app_core.clone(),
            id,
            row: being_decided.then(|| RowState::Deciding(Vec::new())),
            transcript: Loadable::NotLoaded,
            streams: Vec::new(),
            next_turn_seq: 0,
            last_submitted_model: None,
            last_submitted_references: Vec::new(),
            last_edit_removals: Vec::new(),
            last_edit_text: String::new(),
            post_runner: None,
            post_sequence: 0,
            turn_runners: HashMap::new(),
            collision_waiters: HashMap::new(),
            failed_turn: None,
            load_task: None,
            pending_transcript_refresh: false,
            pending_transcript_seq: 0,
            transcript_covers_through: 0,
            incoming_refs: HashMap::new(),
            incoming_ref_tasks: HashMap::new(),
            traces: Loadable::NotLoaded,
            traces_task: None,
            traces_expanded: std::collections::HashSet::new(),
            offered_quotes: std::collections::VecDeque::new(),
            windows: Vec::new(),
        };
        space.load_transcript(cx);
        space
    }

    // -- Readers -----------------------------------------------------------

    /// This space's id.
    pub fn id(&self) -> &str {
        &self.id
    }

    /// The transcript cell.
    pub fn transcript(&self) -> &Loadable<Vec<ChatMessageView>> {
        &self.transcript
    }

    /// Whether the transcript has **answered** — the precondition for anything
    /// that attaches itself to the post tree.
    ///
    /// A window opened on an existing conversation draws several frames before
    /// its first read lands, and in those frames the tree is not "empty", it is
    /// *unknown*: `sync_tail_drafts` mints no tail composer, and anything that
    /// picks a parent from what it can see picks the root (see
    /// `SpaceView::adopt_offered_quote`). One predicate, so the two cannot
    /// drift.
    ///
    /// **A retained value is an answer.** The question is "is there a tree on
    /// screen to attach to", and `Failed { prior: Some(..) }` — a *refresh*
    /// that failed over a listing we still hold — is exactly that: `messages()`
    /// reads through `Loadable::value`, so those posts are what the reader is
    /// looking at and what the tail composer already hangs off. Asking only for
    /// `Loaded` left a quote sent to such a window waiting in the mailbox
    /// indefinitely, with a usable tail draft in plain sight (Codex review, PR
    /// #280). What still waits is a load with **no** value behind it —
    /// `NotLoaded`, `Loading`, and a failed *initial* read — which is the state
    /// the gate was introduced for.
    pub fn transcript_visible(&self) -> bool {
        self.transcript.value().is_some()
    }

    /// A failed **initial** read — the window's dead end, and the state the
    /// centred error panel answers.
    ///
    /// With no posts there is no composer either ([`Self::transcript_visible`]
    /// is false, so `sync_tail_drafts` mints nothing), so nothing the reader can
    /// do re-runs the load: the page is not merely wrong, it is inert. That is
    /// what makes a Retry the *only* affordance the surface can carry, and why
    /// this one gets the full panel rather than the quiet line below.
    ///
    /// A settled-negative row ([`Self::row_is_gone`]) answers `None` — see
    /// [`Self::transcript_failure_is_retryable`], the rule both readers share.
    pub fn transcript_load_failure(&self) -> Option<&AppError> {
        if !self.transcript_failure_is_retryable() {
            return None;
        }
        match &self.transcript {
            Loadable::Failed { error, prior: None } => Some(error),
            _ => None,
        }
    }

    /// A failed **refresh** over posts this window still holds — the state the
    /// quiet "couldn't refresh" strip answers.
    ///
    /// `Failed { prior: Some(..) }` renders as a perfectly ordinary
    /// conversation: `messages()` reads through `Loadable::value`, so the posts
    /// stay on screen and the tail composer hangs off them, which is exactly
    /// right ("Failed is not empty" — a re-fetch must never blank a page). What
    /// is *not* right is saying nothing: those posts are then silently as of the
    /// last successful read, and nothing here re-reads on its own — the cell
    /// moves again only on another writer's `Change::Space` or at a mutation's
    /// exit. **The composer is not the recovery path**: retrying a read must not
    /// require writing a message, and a reader with nothing to say has no way to
    /// ask again at all. So the surface owes the doctrine's other half — keep
    /// the value, add a quiet retry — which is the Library's strip, not the
    /// panel: there is nothing empty here to fill.
    ///
    /// Same settled-negative exclusion, for the same reason.
    pub fn transcript_refresh_failure(&self) -> Option<&AppError> {
        if !self.transcript_failure_is_retryable() {
            return None;
        }
        match &self.transcript {
            Loadable::Failed {
                error,
                prior: Some(_),
            } => Some(error),
            _ => None,
        }
    }

    /// Whether a failure in the transcript cell is one a later read could learn
    /// something from — the exclusion both failure surfaces share, stated once
    /// so the two cannot drift.
    ///
    /// A settled-negative row ([`Self::row_is_gone`]) is the case that fails it:
    /// the space does not exist, [`Self::load_transcript`] declines to start a
    /// read for exactly that reason, and the window already says so through its
    /// error band (`SpaceEvent::Failed` carries the refusal). A Retry there
    /// would be a second, false door onto the same fact.
    fn transcript_failure_is_retryable(&self) -> bool {
        !matches!(self.row, Some(RowState::Gone(_)))
    }

    /// Re-run the transcript load — the reader pressed Retry, on either surface.
    ///
    /// An explicit user action is precisely the case the settled-negative rule
    /// carves out ("a debt-driven reload owes its restart only where a later
    /// read could learn something"), and the gate inside
    /// [`Self::load_transcript`] still holds the other side: a row known to be
    /// gone starts nothing, so a Retry could never flip a terminal failure into
    /// a permanent spinner. The affordance is not offered there in the first
    /// place ([`Self::transcript_failure_is_retryable`]).
    ///
    /// Over retained posts the retry keeps them: `Failed { prior: Some(..) }`
    /// `to_loading()`s to `Loaded { stale: true }`, never `Loading`, so the page
    /// does not blank and the strip simply stands down while the read is in
    /// flight — returning if it fails again.
    pub fn retry_transcript_load(&mut self, cx: &mut Context<Self>) {
        self.load_transcript(cx);
    }

    /// The transcript as a slice (empty if not loaded).
    pub fn messages(&self) -> &[ChatMessageView] {
        self.transcript.value().map(|v| v.as_slice()).unwrap_or(&[])
    }

    /// The in-flight streaming turns, in start (`seq`) order.
    pub fn streams(&self) -> &[StreamingTurn] {
        &self.streams
    }

    // -- The windows drawing this space ------------------------------------

    /// Record that a window has opened onto this space. Called once per
    /// `SpaceView`, at construction — the view's whole life is its window's.
    pub fn attach_window(&mut self, window: AnyWindowHandle) {
        self.windows.push(window);
    }

    /// The windows drawing this space right now, oldest first — dead handles
    /// dropped in passing, since nothing tells the entity when a window closes.
    ///
    /// Deriving liveness from `cx.windows()` rather than tracking closes is the
    /// same self-healing shape the singleton raise uses
    /// (`try_focus_existing_singleton`): a stale id is simply not in the list.
    pub fn open_windows(&mut self, cx: &gpui::App) -> &[AnyWindowHandle] {
        let live: Vec<_> = cx.windows().iter().map(|w| w.window_id()).collect();
        self.windows.retain(|h| live.contains(&h.window_id()));
        &self.windows
    }

    /// Whether any window **other than** `closing` still draws this space.
    ///
    /// The close hook's question, and it names the window it is about rather
    /// than reading [`Self::open_windows`] alone: a view is released during the
    /// same effect flush that removes its window, so whether `cx.windows()` has
    /// caught up yet is not something the caller should have to know. Excluding
    /// it by id makes the answer the same either way.
    pub fn has_other_open_window(&self, closing: WindowId, cx: &gpui::App) -> bool {
        self.live_window_ids(cx).iter().any(|id| *id != closing)
    }

    // -- Cross-space quote handoff -----------------------------------------

    /// Hand this space a quote made in another window,
    /// addressed to the window the sender is presenting (`to`); `None` when the
    /// sender is opening one and there is no window to name yet.
    ///
    /// It is deliberately **not** merged with anything: a second offer replaces
    /// the first, because an undelivered offer means the addressed window has
    /// not drawn yet and the newer one is what the reader just asked for.
    /// Nothing durable happens here — the receiving view attaches it to a
    /// draft, and the draft is what a post consumes.
    pub fn offer_quote(
        &mut self,
        quote: OfferedQuote,
        to: Option<WindowId>,
        cx: &mut Context<Self>,
    ) {
        self.offered_quotes.push_back(PendingOffer { quote, to });
        cx.notify();
    }

    /// Take every offer that is `window`'s to take, oldest first — **the whole
    /// batch in one drain**, not one per frame, because two confirms are two
    /// references on one draft and a reader who made them both should see them
    /// both at once.
    ///
    /// Three kinds are `window`'s: those **addressed** to it (so the window the
    /// reader was just shown is the one that receives them), those addressed to
    /// **no one** (the sender found no window and opened one; the next view to
    /// draw this space takes them), and those **orphaned** — addressed to a
    /// window that has since closed. An orphan has no better claimant than a
    /// live window on the same conversation, and the alternative is a confirmed
    /// passage stranded in an entity nobody drains. *Which* live window takes
    /// an orphan is a race, deliberately: its addressee is gone, so any window
    /// the reader can see beats none.
    pub fn take_offered_quotes(&mut self, window: WindowId, cx: &gpui::App) -> Vec<OfferedQuote> {
        let live = self.live_window_ids(cx);
        let mut taken = Vec::new();
        let mut kept = std::collections::VecDeque::with_capacity(self.offered_quotes.len());
        for offer in std::mem::take(&mut self.offered_quotes) {
            match offer.to {
                // Unaddressed, mine, or orphaned — see the doc above.
                None => taken.push(offer.quote),
                Some(to) if to == window || !live.contains(&to) => taken.push(offer.quote),
                Some(_) => kept.push_back(offer),
            }
        }
        self.offered_quotes = kept;
        taken
    }

    /// Re-address **every** offer waiting for `window` to no one in particular
    /// — the sender's recovery when the window it addressed turned out to be
    /// gone by the time it went to raise it. Unaddressed offers are taken by
    /// the next view to draw this space, which is the window the sender opens
    /// instead. All of them, because a failed raise says nothing about how many
    /// passages were waiting on it.
    pub fn readdress_offers_to_any_window(&mut self, window: WindowId, cx: &mut Context<Self>) {
        let mut moved = false;
        for offer in self.offered_quotes.iter_mut() {
            if offer.to == Some(window) {
                offer.to = None;
                moved = true;
            }
        }
        if moved {
            cx.notify();
        }
    }

    /// Whether any offer is waiting for `window` (the `&self` render path's
    /// question, asked before the `&mut` drain — the same three kinds).
    pub fn has_offered_quote_for(&self, window: WindowId, cx: &gpui::App) -> bool {
        let live = self.live_window_ids(cx);
        self.offered_quotes
            .iter()
            .any(|o| o.to.is_none_or(|to| to == window || !live.contains(&to)))
    }

    /// Whether any offer is waiting at all, addressed or not (tests, and the
    /// sender's own "is it still standing" question).
    pub fn has_offered_quote(&self) -> bool {
        !self.offered_quotes.is_empty()
    }

    /// The ids of the windows drawing this space that still exist — read-only,
    /// because the drain's question is asked from a `&self` path too (the
    /// pruning half lives in [`Self::open_windows`]).
    fn live_window_ids(&self, cx: &gpui::App) -> Vec<WindowId> {
        let open: Vec<WindowId> = cx.windows().iter().map(|w| w.window_id()).collect();
        self.windows
            .iter()
            .map(|h| h.window_id())
            .filter(|id| open.contains(id))
            .collect()
    }

    // -- Incoming references (source highlights) ---------------------------

    /// The posts quoting `action_id`, if that post's reverse index has been
    /// loaded. Empty slice while it hasn't — highlights are decoration, so a
    /// not-yet-loaded index simply paints nothing rather than a spinner.
    pub fn incoming_references(&self, action_id: &str) -> &[IncomingReference] {
        self.incoming_refs
            .get(action_id)
            .and_then(|l| l.value())
            .map(|v| v.as_slice())
            .unwrap_or(&[])
    }

    /// Whether an **answer** about `action_id`'s reverse index is still
    /// outstanding: never requested, or requested and in flight.
    ///
    /// [`Self::incoming_references`] flattens this away — a cleared cache and
    /// a post nothing quotes both read as an empty slice, which is right for
    /// painting highlights (there is nothing to paint either way) and wrong
    /// for any decision that turns on *why* it is empty. The highlight picker
    /// is such a decision: an invalidation clears every live space's index on
    /// any change to any space, and a picker that read that transient miss as
    /// "my referrers were deleted" would dismiss itself in the moment the
    /// reload was about to repair it (Codex review, PR #327).
    ///
    /// `Failed` is **not** pending: no further answer is coming (a failed
    /// decoration deliberately does not re-request), so a caller waiting on
    /// one would wait forever.
    pub fn incoming_references_pending(&self, action_id: &str) -> bool {
        matches!(
            self.incoming_refs.get(action_id),
            None | Some(Loadable::NotLoaded) | Some(Loadable::Loading)
        )
    }

    /// Test seam: put a post's reverse index into the in-flight state, which
    /// is what an invalidation followed by a re-request leaves behind. Stub
    /// mode answers `ensure_incoming_references` immediately with an empty
    /// index, so it is the one real state a backend-less test cannot otherwise
    /// reach.
    #[doc(hidden)]
    pub fn seed_incoming_references_loading_for_test(&mut self, action_id: impl Into<String>) {
        self.incoming_refs
            .insert(action_id.into(), Loadable::Loading);
    }

    /// Load `action_id`'s reverse index if it hasn't been requested yet — the
    /// lazy, per-post fetch the view calls for each post it actually renders.
    /// Idempotent: a cell that is loading, loaded, or failed is left alone (a
    /// failed decoration must not re-request every frame).
    pub fn ensure_incoming_references(&mut self, action_id: &str, cx: &mut Context<Self>) {
        if self.incoming_refs.contains_key(action_id) {
            return;
        }
        let Some(app_core) = self.app_core.clone() else {
            // Stub mode: record an empty cell so we don't re-enter each frame.
            self.incoming_refs
                .insert(action_id.to_string(), Loadable::loaded(Vec::new()));
            return;
        };
        self.incoming_refs
            .insert(action_id.to_string(), Loadable::Loading);
        let key = action_id.to_string();
        let rx = bridge::references_to(app_core, key.clone());
        let task = cx.spawn(async move |this, cx| {
            let result = rx.await.unwrap_or_else(|_| {
                Err(AppError::Internal {
                    message: "reference lookup cancelled".into(),
                })
            });
            this.update(cx, |this, cx| {
                let prior = this.incoming_refs.remove(&key).unwrap_or(Loadable::Loading);
                this.incoming_refs
                    .insert(key.clone(), prior.resolve(result));
                this.incoming_ref_tasks.remove(&key);
                cx.notify();
            })
            .ok();
        });
        self.incoming_ref_tasks.insert(action_id.to_string(), task);
    }

    /// Drop every cached reverse index (and cancel its in-flight fetch), so
    /// the next render re-requests the ones it still needs.
    ///
    /// Called for **any** `Change::Space`, not just this space's: a reference
    /// created in space B changes what space A's posts should highlight, and
    /// the bus carries only the *written* space's id. Since the fetch is lazy
    /// per rendered post, a blanket invalidation costs at most one query per
    /// visible post rather than a whole-transcript sweep.
    pub fn invalidate_incoming_references(&mut self, cx: &mut Context<Self>) {
        if self.incoming_refs.is_empty() {
            return;
        }
        self.incoming_refs.clear();
        self.incoming_ref_tasks.clear();
        cx.notify();
    }

    /// Test seam: seed a post's reverse index without a backend, so behavior
    /// tests can drive the highlight surfaces against stub stores.
    #[doc(hidden)]
    pub fn seed_incoming_references_for_test(
        &mut self,
        action_id: impl Into<String>,
        refs: Vec<IncomingReference>,
    ) {
        self.incoming_refs
            .insert(action_id.into(), Loadable::loaded(refs));
    }

    // -- Trace disclosures (what the turn actually did) --------------------

    /// The traces anchored to `action_id`, if the space's trace index has been
    /// loaded. Empty slice while it hasn't — like the source highlights, a
    /// disclosure that isn't there yet simply doesn't render (never a spinner
    /// in the reading column).
    pub fn traces_for(&self, action_id: &str) -> &[PostTrace] {
        self.traces
            .value()
            .and_then(|m| m.get(action_id))
            .map(|v| v.as_slice())
            .unwrap_or(&[])
    }

    /// Whether the turn `trace_id`'s ([`PostTrace::id`]) disclosure is open.
    pub fn trace_expanded(&self, trace_id: &str) -> bool {
        self.traces_expanded.contains(trace_id)
    }

    /// Open/close one turn's trace disclosure. Keyed on the turn, not the post
    /// it hangs under: a post can carry several turns' disclosures, and opening
    /// one must not open the rest.
    pub fn toggle_trace(&mut self, trace_id: &str, cx: &mut Context<Self>) {
        if !self.traces_expanded.remove(trace_id) {
            self.traces_expanded.insert(trace_id.to_string());
        }
        cx.notify();
    }

    /// Load the space's trace index if it hasn't been requested yet — the
    /// lazy, idempotent fetch the view calls once per frame. A cell that is
    /// loading, loaded, or failed is left alone (a failed disclosure must not
    /// re-request every frame; the next `Change::Space` invalidates it).
    pub fn ensure_traces(&mut self, cx: &mut Context<Self>) {
        if !matches!(self.traces, Loadable::NotLoaded) {
            return;
        }
        let id = self.id.clone();
        let Some(app_core) = self.app_core.clone() else {
            // Stub mode: record an empty index so we don't re-enter each frame
            // (a seeded fixture has already replaced it).
            self.traces = Loadable::loaded(HashMap::new());
            return;
        };
        self.traces = Loadable::Loading;
        let rx = bridge::space_traces(app_core, id);
        self.traces_task = Some(cx.spawn(async move |this, cx| {
            let result = rx.await.unwrap_or_else(|_| {
                Err(AppError::Internal {
                    message: "trace lookup cancelled".into(),
                })
            });
            this.update(cx, |this, cx| {
                let indexed = result.map(|traces| {
                    let mut index: HashMap<String, Vec<PostTrace>> = HashMap::new();
                    for trace in traces {
                        index
                            .entry(trace.anchor_action_id.clone())
                            .or_default()
                            .push(trace);
                    }
                    index
                });
                this.traces = std::mem::take(&mut this.traces).resolve(indexed);
                this.traces_task = None;
                cx.notify();
            })
            .ok();
        }));
    }

    /// Drop the cached trace index (and cancel its in-flight fetch) so the next
    /// render re-requests it. Unlike the reverse index this is scoped to *this*
    /// space: a turn's rounds are written in the space that ran them.
    pub fn invalidate_traces(&mut self, cx: &mut Context<Self>) {
        if matches!(self.traces, Loadable::NotLoaded) {
            return;
        }
        self.traces = Loadable::NotLoaded;
        self.traces_task = None;
        cx.notify();
    }

    /// Test seam: seed the trace index without a backend, so behavior tests can
    /// drive the disclosure against stub stores.
    #[doc(hidden)]
    pub fn seed_traces_for_test(&mut self, traces: Vec<PostTrace>) {
        let mut index: HashMap<String, Vec<PostTrace>> = HashMap::new();
        for trace in traces {
            index
                .entry(trace.anchor_action_id.clone())
                .or_default()
                .push(trace);
        }
        self.traces = Loadable::loaded(index);
    }

    /// Whether any response turn is currently streaming.
    pub fn is_streaming(&self) -> bool {
        !self.streams.is_empty()
    }

    /// Whether any operation that will re-establish the transcript itself is
    /// in flight (the exclusive mutation, or any turn). While busy, a
    /// completed transcript load is stale by construction — the in-flight
    /// operation's own reload is authoritative — so
    /// [`Self::apply_loaded_transcript`] drops it and
    /// [`Self::on_space_changed`] defers to the operation's reload.
    ///
    /// Public because it is also the honest answer to "has this exchange
    /// settled?", which is what bounds the space view's post-submit tail pin
    /// (`space_view::follow_streaming_tail`): between the save landing and the
    /// response streaming there is no stream to observe, but the document is
    /// still the exchange's to grow.
    pub fn is_busy(&self) -> bool {
        self.post_runner.is_some() || !self.streams.is_empty() || !self.turn_runners.is_empty()
    }

    /// Whether the space will accept a **post-level mutation** right now — the
    /// honest answer behind every Edit / Regenerate affordance.
    ///
    /// It is [`Self::is_busy`], not [`Self::is_streaming`], and the difference
    /// is the whole point: the exclusive slot and the keyed turn runners refuse
    /// a mutation just as firmly as a live stream does, so a surface that asked
    /// only about streams would keep drawing verbs whose handler is already
    /// certain to say no. A button that cannot act must not look like one that
    /// can.
    /// **A standing collision withholds them too** (Codex review, PR #330).
    /// The waiter is deliberately outside [`Self::is_busy`] — nothing of this
    /// space's is running, and a space that refused a *post* while listening
    /// for another window's turn would be busy on its behalf — so the gutter
    /// remounted Regenerate beside the "already being regenerated" mark, and
    /// every press before the settlement started a runner certain to meet the
    /// claim again. Edit and Regenerate both supersede a generation, which is
    /// exactly the question [`Self::mutation_in_flight`] asks.
    pub fn accepts_mutation(&self) -> bool {
        !self.is_busy() && !self.mutation_in_flight()
    }

    /// Whether **this generation** is being replaced right now — by a revision
    /// streaming here, or by one running elsewhere that this window holds a
    /// standing collision for.
    ///
    /// The per-target question, for the writes that have a target. A durable
    /// edge naming a generation about to be superseded is the whole harm:
    /// reply threading follows item identity, so the write comes back rendered
    /// beneath an answer it was never written against. A write whose antecedent
    /// is *not* being replaced takes no such risk, and refusing it would take
    /// the conversation away from a reader for the length of somebody else's
    /// turn.
    pub fn revision_targets(&self, action_id: &str) -> bool {
        self.streams
            .iter()
            .any(|s| s.revising && s.target_action_id.as_deref() == Some(action_id))
            || self.collision_waiters.contains_key(action_id)
    }

    /// Whether a **post-level mutation** is running right now — one that
    /// supersedes a generation rather than adding a turn beside it.
    ///
    /// The exclusive slot (a post, an edit's save) *or* a revising stream: a
    /// regeneration is one of these, and the fact that it streams is a choice
    /// of transport, not a change in what it does to the post. This is the
    /// question [`Self::ask`] means — an ask is written against a generation,
    /// so one may not start while that generation is being replaced — where
    /// reading the slot alone only happened to answer it while every mutation
    /// lived there.
    ///
    /// Deliberately narrower than [`Self::is_busy`]: ordinary fan-out turns
    /// supersede nothing, and asking several participants at once is the point
    /// of the fan-out.
    ///
    /// **A standing collision counts too**, and it is the case a local reading
    /// alone cannot see. When this window's Regenerate meets the process-wide
    /// claim, [`Self::collide_revision`] takes the revising stream back out —
    /// nothing of *ours* is running — but the answer is still being replaced,
    /// somewhere this window has no stream for. The waiter is the proof: it is
    /// armed at the refusal and lives exactly until the claim releases, so a
    /// non-empty map is the same fact the revising stream carries, held on
    /// behalf of a regeneration running elsewhere.
    pub fn mutation_in_flight(&self) -> bool {
        self.post_runner.is_some()
            || self.streams.iter().any(|s| s.revising)
            || !self.collision_waiters.is_empty()
    }

    /// The in-flight **regeneration** of `action_id`'s post, if one is running
    /// — the seq whose live buffers render in that post's place.
    pub fn revising_seq(&self, action_id: &str) -> Option<u64> {
        self.streams
            .iter()
            .find(|s| s.revising && s.target_action_id.as_deref() == Some(action_id))
            .map(|s| s.seq)
    }

    /// The model id handed to the most recent regenerate (see field docs).
    pub fn last_submitted_model(&self) -> Option<&str> {
        self.last_submitted_model.as_deref()
    }

    /// The quoted references the most recent accepted post carried (see the
    /// field docs).
    pub fn last_submitted_references(&self) -> &[ReferenceSpec] {
        &self.last_submitted_references
    }

    /// The reference ordinals the most recent accepted edit asked to remove.
    pub fn last_edit_removals(&self) -> &[i64] {
        &self.last_edit_removals
    }

    /// The body text the most recent accepted edit submitted. The view strips
    /// a removed reference's `{{ embed N }}` marker out of the submission, so
    /// this is what proves the marker left with its edge.
    pub fn last_edit_text(&self) -> &str {
        &self.last_edit_text
    }

    /// The turn a failed ask left behind, if any (drives the notice's Retry).
    pub fn failed_turn(&self) -> Option<&FailedTurn> {
        self.failed_turn.as_ref()
    }

    // -- Streaming disclosure ----------------------------------------------

    /// Toggle the reasoning disclosure on the in-flight turn `seq`.
    pub fn toggle_streaming_reasoning(&mut self, seq: u64, cx: &mut Context<Self>) {
        if let Some(s) = self.streams.iter_mut().find(|s| s.seq == seq) {
            s.response.expanded = !s.response.expanded;
            cx.notify();
        }
    }

    /// Toggle the reasoning disclosure on a finalized message at `idx`.
    pub fn toggle_message_reasoning(&mut self, idx: usize, cx: &mut Context<Self>) {
        if let Loadable::Loaded { value, .. } = &mut self.transcript
            && let Some(entry) = value.get_mut(idx)
        {
            entry.reasoning_expanded = !entry.reasoning_expanded;
            cx.notify();
        }
    }

    // -- Bus integration ---------------------------------------------------

    /// React to a `Change::Space(id)` for *this* space's id — refresh the
    /// transcript (this is how a CLI write to the same space appears, in
    /// process). A no-op if the id doesn't match, or while an operation owning
    /// the transcript's truth is in flight: each turn/mutation reloads at its
    /// own completion. Routed through the bus-bridge dispatch in
    /// `stores::dispatch_change`.
    ///
    /// **Nothing is dropped while busy; what differs is what it costs.** This
    /// fires on every post, and almost every one is this space's own write,
    /// already contained in the operation's exit reload — replaying those would
    /// buy a redundant whole-tree re-read at the end of every turn, which is
    /// the property worth keeping. But the exit reload is several reads, so a
    /// write committing *while they run* is caught by none of them, and
    /// dropping its signal loses it until something unrelated re-reads.
    ///
    /// **`Caller` was the wrong test for which of the two a signal is.** It
    /// says a call is outstanding, never that the call is *this* entity's — so
    /// another window archiving the conversation this one is streaming in, or
    /// posting into it, was dropped as if some read of ours covered it, and
    /// nothing did. Ownership was only ever a proxy for the question that
    /// matters, and it is wrong in both directions: a write of somebody else's
    /// that landed before our read *is* covered, and one of our own that landed
    /// during it is not.
    ///
    /// So the debt is recorded either way and the question is asked at the
    /// discharge, against the read the operation actually took (see
    /// [`Self::settle_transcript_debt`]): a `Caller` signal carries its place
    /// in the write stream (`ChangeEvent::seq`) and is discharged silently when
    /// the exit read covered it; an `Unattended` one — a background chore, or
    /// the driver posting a delegation's report here — takes the unconditional
    /// path [`Self::invalidate_transcript`] takes, because nobody is waiting on
    /// it and there is nothing to weigh a re-read against.
    pub fn on_space_changed(
        &mut self,
        changed_id: &str,
        origin: ChangeOrigin,
        seq: u64,
        cx: &mut Context<Self>,
    ) {
        if self.id != changed_id {
            return;
        }
        if self.is_busy() {
            match origin {
                ChangeOrigin::Unattended => self.pending_transcript_refresh = true,
                ChangeOrigin::Caller => {
                    self.pending_transcript_seq = self.pending_transcript_seq.max(seq)
                }
            }
            return;
        }
        self.load_transcript(cx);
    }

    /// A participant was renamed, added, removed or re-shared somewhere — or a
    /// lagged bus dropped changes we can no longer name. The transcript
    /// resolved every author's name when it was read (see
    /// [`crate::stores::SpacesStore::notify_participants_changed`]), so re-read
    /// it — same supersede slot, same busy gate as any other invalidation.
    ///
    /// **Busy defers it; it does not discard it** (Codex review, PR #292). The
    /// operation in flight does reload the transcript at its own exit, but that
    /// is not synchronization: `get_space_tree` is several reads, so a rename
    /// committing while they run is captured by none of them, and the event
    /// announcing it arrives — and used to be dropped — while this space was
    /// still busy. The reload then landed *after* the ignored event carrying
    /// pre-rename labels, and nothing was left to correct it: every gutter,
    /// minimap label and footnote rail in the window kept the old name until an
    /// unrelated change or a reopen. So the invalidation is recorded and
    /// replayed by [`Self::settle_transcript_debt`] once the last mutation or
    /// turn settles.
    pub fn invalidate_transcript(&mut self, cx: &mut Context<Self>) {
        if self.is_busy() {
            self.pending_transcript_refresh = true;
            return;
        }
        self.load_transcript(cx);
    }

    /// Replay a transcript invalidation that arrived while this space owned the
    /// transcript's truth. Called from every exit that can clear
    /// [`Self::is_busy`] — the same debt-at-every-exit rule the superseded load
    /// obeys, one invalidation over.
    ///
    /// A no-op while anything is still in flight (a fan-out's sibling turn):
    /// the debt stands, and the *last* runner to settle discharges it. The
    /// failure exits need no call of their own — each already restarts the load
    /// ([`Self::fail_mutation`] / [`Self::fail_turn`]), and a read issued while
    /// nothing is in flight discharges the debt by construction, which is what
    /// [`Self::load_transcript`] records.
    ///
    /// **The decidable debt is discharged by comparison, not by re-reading.**
    /// A `Caller` signal deferred while busy carries its place in the write
    /// stream, and the operation that has just settled took its own read at a
    /// known place ([`Self::transcript_covers_through`]) — so a write announced
    /// *below* that mark had committed before the read began and is already on
    /// screen. That is the common case and it costs nothing, which is the whole
    /// point of asking: an own write is answered by the operation's own exit
    /// reload, exactly as it always was. What is left is a write that landed
    /// while those reads ran — from this entity or from any other window — and
    /// that one is re-read, because nothing else will.
    fn settle_transcript_debt(&mut self, cx: &mut Context<Self>) {
        if self.is_busy() {
            return;
        }
        let uncovered = self.pending_transcript_seq >= self.transcript_covers_through
            && self.pending_transcript_seq > 0;
        if !self.pending_transcript_refresh && !uncovered {
            self.pending_transcript_seq = 0;
            return;
        }
        self.load_transcript(cx);
    }

    /// Apply a freshly read transcript — **unless it is older than what is
    /// already on screen.** Answers whether it applied.
    ///
    /// **The invariant is that the watermark answers for exactly what is
    /// visible**, and this is the one place that can hold it. Two reads in
    /// flight at once (a fan-out settles two turns; a load races an exit
    /// reload) can land in either order, and `merge_from_db` *replaces* the
    /// transcript — it carries disclosure state across by position, but the
    /// content is whatever it was handed. So an older snapshot landing last
    /// takes the newer response off the screen, and taking the higher mark
    /// anyway makes the watermark describe a transcript nobody is looking at:
    /// a deferred invalidation between the two marks then discharges as
    /// "already covered" while the write it announced is absent.
    ///
    /// Rejecting the older read is the cure that holds both halves at once —
    /// the visible transcript never goes backwards, and the mark never claims
    /// more than the transcript contains. The alternative (apply it and lower
    /// the mark to match) keeps the watermark honest by letting the reader
    /// watch a response disappear and come back, which is a worse thing to
    /// show and no cheaper to reason about. Nothing is lost by refusing: the
    /// snapshot that *is* on screen was read later, so it contains everything
    /// this one did.
    ///
    /// Equal marks apply: two reads that began at the same point describe the
    /// same writes, and the later one is free to carry the streamed reasoning
    /// its caller captured.
    fn apply_transcript_read(
        &mut self,
        messages: Vec<ChatMessageView>,
        covers_through: u64,
        new_reasoning: Option<(Option<String>, String)>,
    ) -> bool {
        if covers_through < self.transcript_covers_through {
            return false;
        }
        self.merge_from_db(messages, new_reasoning);
        self.transcript_covers_through = covers_through;
        true
    }

    // -- Transcript loading ------------------------------------------------

    /// (Re)load the transcript from the DB. Supersede slot. The completion
    /// re-enters the entity via [`Self::apply_loaded_transcript`], so even a
    /// slow load that finishes after a local submit cannot clobber it — the
    /// merge preserves what's already present by position.
    ///
    /// **A read issued while nothing is in flight discharges the deferred
    /// invalidation** ([`Self::invalidate_transcript`]): the bus emits a
    /// `Change` only after its commit is durable and delivers it on this
    /// thread, so a read starting now observes every change already announced.
    /// A read issued *mid-operation* promises nothing of the kind, which is
    /// exactly why the debt exists.
    fn load_transcript(&mut self, cx: &mut Context<Self>) {
        if !self.is_busy() {
            self.pending_transcript_refresh = false;
            self.pending_transcript_seq = 0;
        }
        let Some(app_core) = self.app_core.clone() else {
            return;
        };
        // **A window on a space that is known not to exist says so, and never
        // spins.** Once the row is settled-negative there is nothing to read
        // and nothing a later read could learn, and [`Self::row_is_gone`] has
        // already put the reason in the transcript cell — which is the *whole*
        // of what the window shows about a dead space. Starting a load here
        // would take that terminal failure and flip the cell to `Loading`
        // (`Failed { prior: None }.to_loading()` is `Loading`), and the load's
        // own gate then refuses before anything can resolve it: a permanent
        // spinner, with the real error destroyed on the way. The path is
        // ordinary — a Send that beat its space's insert (or its disposal's
        // verdict) fails, and every failure completion restarts the load.
        if matches!(self.row, Some(RowState::Gone(_))) {
            return;
        }
        let id = self.id.clone();
        self.transcript = std::mem::take(&mut self.transcript).to_loading();
        // **A read waits out whatever is deciding this id, exactly as a write
        // does.** For all but a few frames of a space's life there is nothing
        // to wait for and this resolves inside the task's first poll. The
        // frames that matter are the ones where a disposal has been issued and
        // its verdict has not returned: answering a read in there would hand
        // the window a loaded-and-empty transcript, which mints a composer over
        // a conversation that may stop existing a millisecond later. A
        // settled-negative row has already put its reason in the transcript
        // cell ([`Self::row_is_gone`]), so that arm adds nothing to it.
        let wait = self.row_wait();
        self.load_task = Some(cx.spawn(async move |this, cx| {
            if Self::await_row(wait).await.is_err() {
                let _ = this.update(cx, |this, _| this.load_task = None);
                return;
            }
            let result = bridge::get_space_tree(app_core, id)
                .await
                .unwrap_or_else(|_| {
                    Err(AppError::Internal {
                        message: "fetch space tree task cancelled".into(),
                    })
                })
                .map(|(nodes, covers_through)| (views_from_nodes(nodes), covers_through));
            let _ = this.update(cx, |this, cx| {
                let _ = this.apply_loaded_transcript(result, cx);
                this.load_task = None;
            });
        }));
        cx.notify();
    }

    /// Apply a completed transcript load. On success, merge into the existing
    /// transcript (preserving reasoning by position); on failure, retain the
    /// prior snapshot via `Loadable::Failed { prior }`.
    ///
    /// **The load-vs-mutation race is serialized here**: if an operation that
    /// owns the transcript's truth is in flight ([`Self::is_busy`] — the
    /// exclusive mutation, or any streaming turn), the load result is *stale*
    /// and dropped — the operation's own post-commit reload is authoritative
    /// and would otherwise be clobbered (e.g. the just-appended optimistic
    /// user turn). (Every mutation also cancels the load task via
    /// [`Self::supersede_load_for_mutation`], so this guard is defense in
    /// depth.) Returns whether the load was applied.
    fn apply_loaded_transcript(
        &mut self,
        result: Result<(Vec<ChatMessageView>, u64), AppError>,
        cx: &mut Context<Self>,
    ) -> bool {
        if self.is_busy() {
            // An operation raced ahead of this load; its reload wins.
            return false;
        }
        match result {
            Ok((messages, covers_through)) => {
                // A load that began before what is already on screen is stale
                // twice over — see [`Self::apply_transcript_read`].
                if !self.apply_transcript_read(messages, covers_through, None) {
                    return false;
                }
                cx.emit(SpaceEvent::MessagesChanged);
            }
            Err(error) => {
                self.transcript = std::mem::take(&mut self.transcript).resolve(Err(error));
            }
        }
        cx.notify();
        true
    }

    /// Merge a fresh post-tree render list into the transcript, carrying the
    /// **disclosure state** forward by index (we only ever append, so positions
    /// are stable) and attaching just-captured streaming reasoning to its
    /// finalized post. `new_reasoning` is `(action_id, reasoning)` — attached
    /// to the row with that action id (the turn's persisted response), falling
    /// back to the last assistant entry when the id is unknown.
    ///
    /// The reasoning **text** now comes from the DB (a persisted `thinking`
    /// block), so the prior snapshot is only a *fallback* for it: it fills a
    /// row whose reasoning the tree didn't carry (the frame between a stream
    /// ending and its reload landing, or a build whose upstream emitted no
    /// thinking). It must never overwrite what the tree supplied — that would
    /// blank a reloaded space's disclosure with a stale `None`. `expanded`, by
    /// contrast, is pure view state and is always carried forward, so a reload
    /// doesn't collapse an open disclosure under the reader.
    /// Apply a completed turn's outcome: drop its stream buffers, adopt the
    /// space id, and merge the reloaded tree — attaching the reasoning the
    /// turn streamed to the response it produced.
    ///
    /// A **declined** turn (the agent-side decline checkpoint) produced no
    /// post: `response_action_id` is `None`, and `merge_from_db`'s
    /// `None`-action fallback would attach the captured reasoning to the last
    /// assistant message in the transcript — i.e. put this agent's private
    /// thinking under *another* agent's post. So a decline drops the capture
    /// instead. (Rendering the decision itself is a follow-up; `get_space_tree`
    /// keeps only post-bearing action types, so nothing shows today.)
    fn apply_turn_success(
        &mut self,
        seq: u64,
        result: &ChatResult,
        msgs: Result<(Vec<ChatMessageView>, u64), AppError>,
        cx: &mut Context<Self>,
    ) {
        let captured = self
            .streams
            .iter()
            .find(|s| s.seq == seq)
            .map(|s| s.response.reasoning.clone());
        self.streams.retain(|s| s.seq != seq);
        match msgs {
            Ok((messages, covers)) => {
                let attach = captured
                    .filter(|r| !r.is_empty())
                    .filter(|_| result.declined.is_none())
                    .map(|r| (result.response_action_id.clone(), r));
                // A sibling turn's later read may already be on screen; this
                // one does not take it back off (see
                // [`Self::apply_transcript_read`]). The reasoning it captured
                // goes with it, which costs nothing — the snapshot that *is*
                // showing was read later, so it carries the same `thinking`
                // block from the row.
                self.apply_transcript_read(messages, covers, attach);
                cx.emit(SpaceEvent::MessagesChanged);
                cx.emit(SpaceEvent::StreamEnded);
            }
            Err(e) => {
                self.transcript = std::mem::take(&mut self.transcript).resolve(Err(e.clone()));
                cx.emit(SpaceEvent::Failed(e));
            }
        }
        // The turn names itself on the way out: its streaming leaf no longer
        // exists, and anything the view deferred onto that leaf has to follow
        // the turn onto the post it wrote (`SpaceEvent::TurnEnded`). Emitted on
        // both arms — a failed *reload* still ended the turn, and a listener
        // that can't find the post simply drops the request.
        cx.emit(SpaceEvent::TurnEnded {
            seq,
            response_action_id: result.response_action_id.clone(),
            truncated: result.truncated,
        });
        cx.notify();
    }

    fn merge_from_db(
        &mut self,
        mut next: Vec<ChatMessageView>,
        new_reasoning: Option<(Option<String>, String)>,
    ) {
        let prior = self.transcript.value().cloned();
        for (idx, entry) in next.iter_mut().enumerate() {
            let prior_entry = prior.as_ref().and_then(|p| p.get(idx));
            let same_position = prior_entry.is_some_and(|p| {
                p.message.role == entry.message.role && p.message.content == entry.message.content
            });
            if same_position {
                if entry.reasoning.is_none() {
                    entry.reasoning = prior_entry.and_then(|p| p.reasoning.clone());
                }
                entry.reasoning_expanded = prior_entry.is_some_and(|p| p.reasoning_expanded);
            }
        }

        if let Some((action_id, reasoning)) = new_reasoning
            && !reasoning.is_empty()
        {
            let target = match action_id {
                Some(aid) => next
                    .iter_mut()
                    .find(|e| e.action_id.as_deref() == Some(aid.as_str())),
                None => next
                    .iter_mut()
                    .rev()
                    .find(|e| e.message.role == PostRole::Assistant),
            };
            if let Some(entry) = target {
                entry.reasoning = Some(reasoning);
            }
        }

        self.transcript = Loadable::loaded(next);
    }

    // -- Mutations ---------------------------------------------------------

    /// Prologue shared by every transcript-mutating operation (submit /
    /// post-only / edit / regenerate / ask), called at the moment the
    /// operation is accepted: cancel any in-flight transcript load by dropping
    /// its task. The operation's own post-commit reload is now the
    /// authoritative truth, and a superseded load must never land late around
    /// it — the same stale-fetch class as the Record listing race from PR
    /// #179; the fix is the same replace-cancels idiom
    /// (`crates/eidola-gui/STATE.md` → "Concurrency patterns"). If the
    /// cancelled load was an *initial* one (`Loading`, nothing kept visible),
    /// the cell steps back to `NotLoaded` so no spinner outlives its task
    /// ("every spinner maps to a live task"); a re-fetch over data stays
    /// `Loaded { stale: true }` until the operation's reload resolves it.
    ///
    /// **Cancelling here creates a debt**: the cancelled load may have carried
    /// another writer's change (a bus-driven refresh), so the operation must
    /// re-establish the durable truth at *every* exit — the success arms
    /// reload inline, and every failure arm goes through
    /// [`Self::fail_mutation`] / [`Self::fail_turn`], which restart the load.
    fn supersede_load_for_mutation(&mut self) {
        self.load_task = None;
        if self.transcript.is_loading() {
            self.transcript = Loadable::NotLoaded;
        }
    }

    /// Shared failure completion for the exclusive mutation runner (submit's
    /// post phase / post-only / edit / regenerate): clear the runner slot,
    /// drop any synthetic streams, **restart the transcript load**, and emit
    /// `Failed` so the view's error routing sees it.
    ///
    /// The reload is load-bearing, not defensive: accepting the mutation
    /// cancelled any in-flight transcript load
    /// ([`Self::supersede_load_for_mutation`]) on the promise that the
    /// mutation's own post-commit reload would re-establish the durable
    /// truth. The success arms keep that promise inline; this keeps it on
    /// failure — otherwise a cancelled bus-driven refresh (another writer's
    /// change) is silently lost, and durable rows committed by the failed
    /// mutation itself (whose `Change::Space` the [`Self::on_space_changed`]
    /// guard dropped while the operation was in flight) never render until
    /// the next unrelated invalidation (the codex finding on PR #206).
    fn fail_mutation(&mut self, e: AppError, cx: &mut Context<Self>) {
        self.streams.clear();
        self.post_runner = None;
        self.load_transcript(cx);
        cx.emit(SpaceEvent::Failed(e));
        cx.notify();
    }

    /// Failure completion for one streaming **turn**: remove that turn's
    /// buffers + runner (sibling turns keep streaming untouched), record the
    /// [`FailedTurn`] so Retry can re-ask the same participant, restart the
    /// transcript load (the same cancelled-load debt as
    /// [`Self::fail_mutation`]; while siblings still stream the restarted load
    /// is dropped as stale and their completions re-establish the truth
    /// instead), and emit `Failed`.
    fn fail_turn(
        &mut self,
        seq: u64,
        participant_id: Option<String>,
        target_action_id: Option<String>,
        e: AppError,
        cx: &mut Context<Self>,
    ) {
        self.streams.retain(|s| s.seq != seq);
        self.turn_runners.remove(&seq);
        // A permanent refusal records nothing **and ends whatever recovery was
        // already standing**: the record is what arms Retry, and Retry on a
        // closed conversation can only re-hit the guard that closed it (see
        // [`is_retryable`]). Not clearing is the subtler half — an earlier
        // retryable failure leaves a record behind, and the band would then
        // explain the refusal while Retry re-asked on the *old* record's
        // behalf, into a room that cannot reopen. One refusal that stands
        // supersedes any recovery it stands in front of. The notice still
        // explains itself either way — `SpaceEvent::Failed` carries the error.
        // **The record is total, so the notice and the recovery it offers can
        // only ever describe one event.** A failure that brings its own re-ask
        // records it; every other failure *ends* whatever recovery was standing
        // — including one carrying no re-ask of its own, which is a
        // regeneration (nothing was written, and Retry re-*asks* a participant,
        // a different verb with a different bill). Leaving the old record there
        // was the subtler half twice over: the band explains the newer failure
        // while Retry acts on the older one's behalf, so a regeneration's
        // notice — which deliberately offers no Retry — stood over a live
        // Retry for an unrelated earlier ask.
        match (is_retryable(&e), participant_id, target_action_id) {
            (true, Some(p), Some(t)) => {
                self.failed_turn = Some(FailedTurn {
                    participant_id: p,
                    target_action_id: t,
                });
            }
            _ => self.failed_turn = None,
        }
        self.load_transcript(cx);
        cx.emit(SpaceEvent::Failed(e));
        cx.notify();
    }

    /// Identity of the latest accepted post or edit. The sending view keeps
    /// a post's original editor until the matching `PostSettled` result arrives.
    pub fn post_sequence(&self) -> u64 {
        self.post_sequence
    }

    fn settle_post(&mut self, sequence: u64, result: Result<(), AppError>, cx: &mut Context<Self>) {
        cx.emit(SpaceEvent::PostSettled { sequence, result });
    }

    /// **Post** — save the prompt and drive its notification plan (the
    /// composer CTA). The post itself needs no credential and no model; the
    /// space's participants decide who responds (notify policies), and one
    /// streaming turn per planned responder is driven concurrently via
    /// [`Self::start_turn`]. When the plan pauses at the cascade limit,
    /// [`SpaceEvent::CascadePaused`] surfaces the resumable state instead.
    ///
    /// A mutation while anything is in flight is a no-op (the current UX).
    /// Returns `true` if accepted (a turn was appended), `false` if a no-op
    /// (empty prompt or busy).
    /// `references` are the draft's pending quoted references (specs in
    /// ordinal order, matching the body's `{{ embed N }}` markers); empty for
    /// a plain post. `draft` is the saved draft this was written in, deleted
    /// by the write that makes it a post.
    pub fn submit(
        &mut self,
        prompt: String,
        reply_to: Option<String>,
        references: Vec<ReferenceSpec>,
        draft: Option<String>,
        cx: &mut Context<Self>,
    ) -> bool {
        if self.is_busy() {
            return false;
        }
        // **A post keeps its freedom; its antecedent is what it may not name.**
        // Posting supersedes nothing, so a revision running elsewhere must not
        // close the conversation for the length of it (`is_busy` deliberately
        // excludes a standing collision for exactly that reason). But a reply
        // edge naming the generation being replaced is durable, and item
        // threading resolves it onto the new tip — so the post would come back
        // beneath an answer nobody wrote it against. Only that reply is
        // refused, and only while its antecedent is the one being replaced.
        if reply_to
            .as_deref()
            .is_some_and(|t| self.revision_targets(t))
        {
            return false;
        }
        let prompt = prompt.trim().to_string();
        if prompt.is_empty() {
            return false;
        }

        self.post_sequence += 1;
        let post_sequence = self.post_sequence;
        self.last_submitted_references = references.clone();

        // Cancel any in-flight transcript load: the submit's own post-commit
        // reload is now the authoritative truth (the `apply_loaded_transcript`
        // guard also enforces this, but dropping the task frees the slot
        // eagerly).
        self.supersede_load_for_mutation();

        // Append the user's turn locally, **under its reply antecedent** (see
        // `optimistic_user_turn` — this is what keeps a branch reply on its own
        // branch across the save). This mutation is what a submit-vs-load race
        // must not clobber; since the same entity owns the load, the guard
        // drops the stale result.
        let mut messages = self.transcript.value().cloned().unwrap_or_default();
        messages.push(optimistic_user_turn(&prompt, reply_to.as_deref()));
        self.transcript = Loadable::loaded(messages);
        cx.emit(SpaceEvent::MessagesChanged);
        cx.notify();

        let Some(app_core) = self.app_core.clone() else {
            // Stub stores (behavior tests): the local append above has
            // happened; without a backend no plan is computable. Enter a
            // synthetic streaming turn (the observable "a response was
            // requested" state, and the busy guard the stale-load replay
            // asserts) without occupying any runner slot.
            let seq = self.mint_turn_seq();
            self.streams.push(StreamingTurn {
                seq,
                participant_id: None,
                target_action_id: None,
                response: StreamingResponse::default(),
                revising: false,
                continuing: false,
            });
            self.settle_post(post_sequence, Ok(()), cx);
            return true;
        };

        let space_id = self.id.clone();
        let wait = self.row_wait();
        self.post_runner = Some(cx.spawn(async move |this, cx| {
            // The row this posts into may still be committing (⌘N, then Send).
            // Waiting here rather than at the call site is what keeps the page
            // instant: the draft was accepted on the frame, and only the write
            // is ordered behind the insert.
            if let Err(e) = Self::await_row(wait).await {
                let _ = this.update(cx, |this, cx| {
                    this.settle_post(post_sequence, Err(e.clone()), cx);
                    this.fail_mutation(e, cx);
                });
                return;
            }
            let outcome = bridge::post(
                app_core.clone(),
                prompt,
                space_id,
                reply_to,
                references,
                draft,
            )
            .await
            .unwrap_or_else(|_| {
                Err(AppError::Internal {
                    message: "submit task cancelled".into(),
                })
            });
            match outcome {
                Ok(post) => {
                    let _ = this.update(cx, |this, cx| this.settle_post(post_sequence, Ok(()), cx));
                    // AppCore's combined submit may fail *after* saving, while
                    // planning reads the roster. Keeping these existing core
                    // operations separate gives the draft an honest receipt.
                    let plan = bridge::plan_notifications(
                        app_core.clone(),
                        post.space_id.clone(),
                        post.action_id.clone(),
                    )
                    .await
                    .unwrap_or_else(|_| {
                        Err(AppError::Internal {
                            message: "notification planning task cancelled".into(),
                        })
                    });
                    let space_id = post.space_id.clone();
                    let msgs = bridge::get_space_tree(app_core, space_id)
                        .await
                        .unwrap_or_else(|_| {
                            Err(AppError::Internal {
                                message: "fetch space tree task cancelled".into(),
                            })
                        })
                        .map(|(nodes, covers)| (views_from_nodes(nodes), covers));
                    let _ = this.update(cx, |this, cx| {
                        this.post_runner = None;
                        match msgs {
                            Ok((messages, covers)) => {
                                this.apply_transcript_read(messages, covers, None);
                                cx.emit(SpaceEvent::MessagesChanged);
                                // A plain post ends no stream, but it is the
                                // same "this space settled" announcement the
                                // view's tail-following reads.
                                cx.emit(SpaceEvent::StreamEnded);
                            }
                            Err(e) => {
                                this.transcript =
                                    std::mem::take(&mut this.transcript).resolve(Err(e.clone()));
                                cx.emit(SpaceEvent::Failed(e));
                            }
                        }
                        // Drive the plan: one concurrent turn per planned
                        // responder, or surface the paused cascade.
                        match plan {
                            Ok(NotificationPlan::Turns(turns)) => {
                                for t in turns {
                                    this.start_turn(t.participant_id, t.target_action_id, cx);
                                }
                            }
                            Ok(NotificationPlan::Paused { depth, limit }) => {
                                cx.emit(SpaceEvent::CascadePaused {
                                    depth,
                                    limit,
                                    target_action_id: post.action_id.clone(),
                                });
                            }
                            Err(e) => cx.emit(SpaceEvent::Failed(e)),
                        }
                        this.settle_transcript_debt(cx);
                        cx.notify();
                    });
                }
                Err(e) => {
                    let _ = this.update(cx, |this, cx| {
                        this.settle_post(post_sequence, Err(e.clone()), cx);
                        this.fail_mutation(e, cx);
                    });
                }
            }
        }));
        true
    }

    /// Save a post **quietly** — no notification plan, nobody is asked to
    /// respond (`⌘⇧↩` / the ⌥-revealed "Post quietly"). Appends the user's
    /// turn and persists it via `AppCore::post`; on completion the transcript
    /// reloads from the tree. Returns `true` if accepted, `false` if a no-op
    /// (empty / busy).
    /// `references`, `draft`: see [`Self::submit`].
    pub fn post_only(
        &mut self,
        prompt: String,
        reply_to: Option<String>,
        references: Vec<ReferenceSpec>,
        draft: Option<String>,
        cx: &mut Context<Self>,
    ) -> bool {
        if self.is_busy() {
            return false;
        }
        // The same rule as `submit`: the post is free, its antecedent is not.
        if reply_to
            .as_deref()
            .is_some_and(|t| self.revision_targets(t))
        {
            return false;
        }
        let prompt = prompt.trim().to_string();
        if prompt.is_empty() {
            return false;
        }

        self.post_sequence += 1;
        let post_sequence = self.post_sequence;
        self.last_submitted_references = references.clone();
        self.supersede_load_for_mutation();

        // Optimistically append the user's turn under its reply antecedent (no
        // streaming state — this path requests nothing).
        let mut messages = self.transcript.value().cloned().unwrap_or_default();
        messages.push(optimistic_user_turn(&prompt, reply_to.as_deref()));
        self.transcript = Loadable::loaded(messages);
        cx.emit(SpaceEvent::MessagesChanged);
        cx.notify();

        let Some(app_core) = self.app_core.clone() else {
            // Stub stores (behavior tests): the local append above is the
            // observable effect; no backend to persist to.
            self.settle_post(post_sequence, Ok(()), cx);
            return true;
        };
        let space_id = self.id.clone();
        let wait = self.row_wait();
        self.post_runner = Some(cx.spawn(async move |this, cx| {
            if let Err(e) = Self::await_row(wait).await {
                let _ = this.update(cx, |this, cx| {
                    this.settle_post(post_sequence, Err(e.clone()), cx);
                    this.fail_mutation(e, cx);
                });
                return;
            }
            let outcome = bridge::post(
                app_core.clone(),
                prompt,
                space_id,
                reply_to,
                references,
                draft,
            )
            .await
            .unwrap_or_else(|_| {
                Err(AppError::Internal {
                    message: "post task cancelled".into(),
                })
            });
            let receipt = outcome.as_ref().map(|_| ()).map_err(Clone::clone);
            let _ = this.update(cx, |this, cx| this.settle_post(post_sequence, receipt, cx));
            Self::finish_reload(this, cx, app_core, outcome.map(|r| r.space_id)).await;
        }));
        true
    }

    /// Commit an inline edit — append a new human generation of `action_id`'s
    /// item via `AppCore::edit_post`, then reload the tree (the edited post
    /// replaces its prior generation in place). No credential, no model call.
    /// `remove_references` names reference **ordinals** to drop from the new
    /// generation (`edit_post_with_removals`; ordinal 0 — the reply edge — is
    /// never removable and is refused core-side). Empty = a plain edit.
    pub fn edit(
        &mut self,
        action_id: String,
        new_prompt: String,
        remove_references: Vec<i64>,
        cx: &mut Context<Self>,
    ) -> bool {
        // The same predicate the verb is drawn from — an edit supersedes a
        // generation, so it asks the mutation question, not merely whether
        // anything is running. Its twin `regenerate_post` was moved here for
        // exactly this reason; `begin_edit` and `post_verb_count` already gate
        // on it, so leaving this one on `is_busy` was a door the surface no
        // longer offered but that answered differently if reached.
        if !self.accepts_mutation() {
            return false;
        }
        let new_prompt = new_prompt.trim().to_string();
        if new_prompt.is_empty() {
            return false;
        }
        self.last_edit_removals = remove_references.clone();
        self.last_edit_text = new_prompt.clone();
        self.post_sequence += 1;
        let sequence = self.post_sequence;
        self.supersede_load_for_mutation();
        let Some(app_core) = self.app_core.clone() else {
            self.settle_post(sequence, Ok(()), cx);
            return true; // stub: no backend
        };
        let wait = self.row_wait();
        self.post_runner = Some(cx.spawn(async move |this, cx| {
            if let Err(e) = Self::await_row(wait).await {
                let _ = this.update(cx, |this, cx| {
                    this.settle_post(sequence, Err(e.clone()), cx);
                    this.fail_mutation(e, cx);
                });
                return;
            }
            let outcome =
                bridge::edit_post(app_core.clone(), action_id, new_prompt, remove_references)
                    .await
                    .unwrap_or_else(|_| {
                        Err(AppError::Internal {
                            message: "edit task cancelled".into(),
                        })
                    });
            let result = outcome.as_ref().map(|_| ()).map_err(Clone::clone);
            let _ = this.update(cx, |this, cx| this.settle_post(sequence, result, cx));
            Self::finish_reload(this, cx, app_core, outcome.map(|r| r.space_id)).await;
        }));
        true
    }

    /// Regenerate an inference — append a new agent generation of `action_id`'s
    /// item via `AppCore::regenerate_stream` (spends credits), rendering the
    /// arriving reasoning and answer **in place on the post being replaced**
    /// and reloading the tree when it commits. `model` is resolved by the
    /// caller from the post's own recorded model (regenerating re-asks the
    /// model that answered), falling back to the configured default.
    ///
    /// It runs as a keyed turn rather than in the exclusive mutation slot,
    /// because that is what it is: one streaming model request, with buffers to
    /// show while it runs. The exclusivity is unchanged — [`Self::is_busy`]
    /// counts streams, so nothing else starts while it does.
    ///
    /// Returns whether the regeneration was **accepted**. A refusal is not a
    /// quiet no-op the caller may ignore: the verb it came from has to stop
    /// looking live, or the reader presses a button that is already busy and
    /// nothing at all happens.
    pub fn regenerate_post(
        &mut self,
        action_id: String,
        model: String,
        cx: &mut Context<Self>,
    ) -> bool {
        // The same predicate the verb is drawn from, so an accepted press and
        // an offered verb can never disagree — and a press during a standing
        // collision is refused here rather than starting a runner the
        // process-wide claim is certain to refuse.
        if !self.accepts_mutation() {
            return false;
        }
        self.last_submitted_model = Some(model.clone());
        self.supersede_load_for_mutation();
        let seq = self.mint_turn_seq();
        self.streams.push(StreamingTurn {
            seq,
            participant_id: None,
            target_action_id: Some(action_id.clone()),
            response: StreamingResponse::default(),
            revising: true,
            continuing: false,
        });
        // Pushed **before** the backend is consulted, so the pending state is
        // on screen in the frame that accepted the click — including in stub
        // stores, where it is the whole observable effect.
        if let Some(app_core) = self.app_core.clone() {
            let stream = bridge::regenerate_stream(app_core, action_id, model);
            let runner = self.spawn_revision_runner(seq, stream, cx);
            self.turn_runners.insert(seq, runner);
        }
        cx.emit(SpaceEvent::MessagesChanged);
        cx.notify();
        true
    }

    /// Continue an answer that was cut off — a new generation of `action_id`'s
    /// post via `AppCore::continue_stream` (spends credits), written by the
    /// participant and model that wrote it and picking up where it stopped. It
    /// is a regeneration in everything but its context, so it takes the
    /// regeneration's place exactly: a keyed revising turn drawn in place on
    /// the post, the same runner, the same claim collision, the same
    /// completion. The stream opens with the text being continued, so the
    /// buffers the render draws are the whole generation as it grows.
    ///
    /// Returns whether the continuation was **accepted**, for the reason
    /// [`Self::regenerate_post`] does.
    pub fn continue_post(&mut self, action_id: String, cx: &mut Context<Self>) -> bool {
        if !self.accepts_mutation() {
            return false;
        }
        self.supersede_load_for_mutation();
        let seq = self.mint_turn_seq();
        self.streams.push(StreamingTurn {
            seq,
            participant_id: None,
            target_action_id: Some(action_id.clone()),
            response: StreamingResponse::default(),
            revising: true,
            continuing: true,
        });
        if let Some(app_core) = self.app_core.clone() {
            let stream = bridge::continue_stream(app_core, action_id);
            let runner = self.spawn_revision_runner(seq, stream, cx);
            self.turn_runners.insert(seq, runner);
        }
        cx.emit(SpaceEvent::MessagesChanged);
        cx.notify();
        true
    }

    /// The revision runner: pump the regeneration's deltas onto its in-place
    /// pending state, then finalize.
    ///
    /// Success reloads the tree through [`Self::apply_turn_success`] — the same
    /// arm an ordinary turn takes, so the captured reasoning lands on the new
    /// generation and the branch a view was following still gets its
    /// `TurnEnded`. Failure goes through [`Self::fail_turn`] with **no**
    /// recorded [`FailedTurn`]: nothing was written, so the generation being
    /// replaced is still there to read, and Retry re-*asks* a participant,
    /// which is not what a regeneration does. The notice explains itself from
    /// the error either way.
    ///
    /// A regeneration deliberately does **not** re-plan the cascade its reply
    /// twin does: re-wording an existing answer is not a new post for the room
    /// to respond to, and treating it as one would bill a round of replies for
    /// every press.
    fn spawn_revision_runner(
        &mut self,
        seq: u64,
        mut stream: bridge::TurnStream,
        cx: &mut Context<Self>,
    ) -> Task<()> {
        let app_core = self.app_core.clone();
        cx.spawn(async move |this, cx| {
            while let Some(event) = stream.events.recv().await {
                let _ = this.update(cx, |this, cx| {
                    if let Some(s) = this.streams.iter_mut().find(|s| s.seq == seq) {
                        s.response.take(&event);
                        cx.emit(SpaceEvent::StreamDelta);
                        cx.notify();
                    }
                });
            }

            let outcome = stream.done.await.unwrap_or_else(|_| {
                Err(AppError::Internal {
                    message: "regenerate task cancelled".into(),
                })
            });

            match (outcome, app_core) {
                (Ok(result), Some(app_core)) => {
                    let msgs = bridge::get_space_tree(app_core, result.space_id.clone())
                        .await
                        .unwrap_or_else(|_| {
                            Err(AppError::Internal {
                                message: "fetch space tree task cancelled".into(),
                            })
                        })
                        .map(|(nodes, covers)| (views_from_nodes(nodes), covers));
                    let _ = this.update(cx, |this, cx| {
                        this.apply_turn_success(seq, &result, msgs, cx);
                        this.turn_runners.remove(&seq);
                        this.settle_transcript_debt(cx);
                        cx.notify();
                    });
                }
                (Ok(_), None) => {
                    let _ = this.update(cx, |this, cx| {
                        this.streams.retain(|s| s.seq != seq);
                        this.turn_runners.remove(&seq);
                        this.settle_transcript_debt(cx);
                        cx.notify();
                    });
                }
                (Err(AppError::RegenerationInFlight { item_id }), _) => {
                    let _ = this.update(cx, |this, cx| this.collide_revision(seq, item_id, cx));
                }
                (Err(e), _) => {
                    let _ = this.update(cx, |this, cx| this.fail_turn(seq, None, None, e, cx));
                }
            }
        })
    }

    /// End a revision that was refused because one is already running against
    /// the same generation — the process-wide claim, from a regeneration this
    /// window cannot see (the one it started before it was closed and
    /// reopened, or a CLI's).
    ///
    /// Deliberately **not** [`Self::fail_turn`]: nothing failed, and the state
    /// is transient by construction — the claim refuses precisely because the
    /// work is finishing elsewhere. The transcript load restarts (the debt
    /// every removed operation owes), and the collision travels as
    /// [`SpaceEvent::RegenerationCollided`] naming the generation it collided
    /// on, so the surface can hold it in something that completion removes.
    ///
    /// **And its end is waited for, not inferred.** Supersession answers only
    /// the regeneration that succeeds; one that fails leaves the transcript
    /// exactly as it found it, so a mark keyed to the tree alone would stand
    /// for the life of the window. A waiter is armed on the item app-core's
    /// claim is keyed by — the id the refusal itself carries — and emits
    /// [`SpaceEvent::RegenerationSettled`] naming the same generation the mark
    /// does, so the two are the same key from both directions.
    fn collide_revision(&mut self, seq: u64, item_id: String, cx: &mut Context<Self>) {
        let target = self
            .streams
            .iter()
            .find(|s| s.seq == seq)
            .and_then(|s| s.target_action_id.clone());
        self.streams.retain(|s| s.seq != seq);
        self.turn_runners.remove(&seq);
        self.load_transcript(cx);
        if let Some(action_id) = target {
            self.await_regeneration_settled(action_id.clone(), item_id, cx);
            cx.emit(SpaceEvent::RegenerationCollided { action_id });
        }
        cx.notify();
    }

    /// Arm the waiter that ends a collision mark: hold until app-core says no
    /// regeneration is running against `item_id`, then announce it against
    /// `action_id` — the generation the refused press named.
    ///
    /// Keyed by the generation rather than the item so a second collision on a
    /// later generation of the same post gets its own waiter, and so the slot
    /// map reads the way the mark does. A repeat press on the *same* generation
    /// replaces the waiter it already has, which is right: they are waiting on
    /// the same claim, and the newer one was armed after it.
    fn await_regeneration_settled(
        &mut self,
        action_id: String,
        item_id: String,
        cx: &mut Context<Self>,
    ) {
        let app_core = self.app_core.clone();
        let key = action_id.clone();
        let task = cx.spawn(async move |this, cx| {
            // Without a core there is nobody to ask, so nothing can ever
            // announce a settlement and the collision stands until it is ended
            // explicitly. A real window always has one; a stub store is driven
            // by the test that made the collision.
            let Some(app_core) = app_core else {
                return;
            };
            let _ = bridge::regeneration_settled(app_core, item_id).await;
            let _ = this.update(cx, |this, cx| {
                // **Removed before the announcement, in one body**, so the gate
                // this entry holds shut and the mark it holds on screen end
                // together. Nothing has to keep two facts in step because there
                // is only one.
                this.collision_waiters.remove(&key);
                cx.emit(SpaceEvent::RegenerationSettled {
                    action_id: key.clone(),
                });
                cx.notify();
            });
        });
        // Recorded whether or not there was a core to wait on: the entry *is*
        // the standing collision, and [`Self::mutation_in_flight`] reads it.
        self.collision_waiters.insert(action_id, task);
    }

    /// Shared completion for post-only/edit/regenerate: on success reload the
    /// tree from the resulting space id (adopting it if the space was blank)
    /// and emit `StreamEnded`; on failure [`Self::fail_mutation`] surfaces
    /// `Failed` and restarts the transcript load. Clears the runner slot
    /// either way.
    async fn finish_reload(
        this: gpui::WeakEntity<Self>,
        cx: &mut gpui::AsyncApp,
        app_core: Arc<AppCore>,
        outcome: Result<String, AppError>,
    ) {
        match outcome {
            Ok(space_id) => {
                let msgs = bridge::get_space_tree(app_core, space_id)
                    .await
                    .unwrap_or_else(|_| {
                        Err(AppError::Internal {
                            message: "fetch space tree task cancelled".into(),
                        })
                    })
                    .map(|(nodes, covers)| (views_from_nodes(nodes), covers));
                let _ = this.update(cx, |this, cx| {
                    this.post_runner = None;
                    match msgs {
                        Ok((messages, covers)) => {
                            this.apply_transcript_read(messages, covers, None);
                            cx.emit(SpaceEvent::MessagesChanged);
                            cx.emit(SpaceEvent::StreamEnded);
                        }
                        Err(e) => {
                            this.transcript =
                                std::mem::take(&mut this.transcript).resolve(Err(e.clone()));
                            cx.emit(SpaceEvent::Failed(e));
                        }
                    }
                    this.settle_transcript_debt(cx);
                    cx.notify();
                });
            }
            Err(e) => {
                let _ = this.update(cx, |this, cx| this.fail_mutation(e, cx));
            }
        }
    }

    // -- Asks (streaming turns) --------------------------------------------

    /// **Explicit ask** — request a streaming response from `participant_id`
    /// to the persisted post `target_action_id` (a separator's Ask, the
    /// cascade-paused "ask to continue", and the failure notice's Retry all
    /// route here). Explicit asks bypass the cascade guard by construction
    /// (`AppCore::respond_stream_as`). Runs as an independent keyed turn, so
    /// asking is legal while other turns still stream; a duplicate ask (same
    /// participant, same target, already in flight) and an ask while a
    /// **post-level mutation** is in flight are no-ops. Returns the **seq of the turn that
    /// started** — the render key of the streaming leaf the answer will grow
    /// in, so the view can select *that branch* (a new sibling of whatever the
    /// target already replied with) rather than merely the target's path.
    /// `None` when nothing started (a refusal).
    pub fn ask(
        &mut self,
        participant_id: String,
        target_action_id: String,
        cx: &mut Context<Self>,
    ) -> Option<u64> {
        // **An ask is written against a generation**, so it may not start while
        // that generation is being replaced. A regeneration is a post-level
        // mutation that happens to stream, and moving it out of the exclusive
        // slot moved it out of this gate with it: the ask was accepted, spent,
        // and — because reply threading follows item identity — came back
        // threaded beneath the answer it was never written against. The
        // duplicate check below cannot stand in, either: a revising turn
        // carries no `participant_id`, so it matches nothing.
        if self.mutation_in_flight() {
            return None;
        }
        let duplicate = self.streams.iter().any(|s| {
            s.participant_id.as_deref() == Some(participant_id.as_str())
                && s.target_action_id.as_deref() == Some(target_action_id.as_str())
        });
        if duplicate {
            return None;
        }
        // Re-asking the *failed turn itself* (same participant **and** same
        // target) is the Retry; clear the recorded failure so `can_retry` reads
        // honestly while it streams. Matching the participant alone would let an
        // explicit ask of P about a *different* post orphan a failure recorded
        // for P about the post that actually failed — so both must match.
        if self.failed_turn.as_ref().is_some_and(|f| {
            f.participant_id == participant_id && f.target_action_id == target_action_id
        }) {
            self.failed_turn = None;
        }
        self.supersede_load_for_mutation();

        if self.app_core.is_none() {
            // Stub stores (behavior tests): the observable effect is the
            // synthetic streaming turn carrying who was asked about what.
            let seq = self.mint_turn_seq();
            self.streams.push(StreamingTurn {
                seq,
                participant_id: Some(participant_id),
                target_action_id: Some(target_action_id),
                response: StreamingResponse::default(),
                revising: false,
                continuing: false,
            });
            cx.emit(SpaceEvent::MessagesChanged);
            cx.notify();
            return Some(seq);
        }
        let seq = self.start_turn(participant_id, target_action_id, cx);
        cx.emit(SpaceEvent::MessagesChanged);
        cx.notify();
        seq
    }

    fn mint_turn_seq(&mut self) -> u64 {
        self.next_turn_seq += 1;
        self.next_turn_seq
    }

    /// Start one streaming response turn (`respond_stream_as`) inside its own
    /// keyed runner slot. Each turn owns its buffers and its completion:
    /// pump deltas → reload the tree (attaching the captured reasoning to the
    /// persisted response) → **re-plan the cascade** on the fresh post
    /// (`plan_notifications`), driving any follow-on turns or surfacing the
    /// paused state. A turn failure routes through [`Self::fail_turn`],
    /// leaving sibling turns untouched.
    fn start_turn(
        &mut self,
        participant_id: String,
        target_action_id: String,
        cx: &mut Context<Self>,
    ) -> Option<u64> {
        let app_core = self.app_core.clone()?;
        let space_id = self.id.clone();
        let seq = self.mint_turn_seq();
        self.streams.push(StreamingTurn {
            seq,
            participant_id: Some(participant_id.clone()),
            target_action_id: Some(target_action_id.clone()),
            response: StreamingResponse::default(),
            revising: false,
            continuing: false,
        });

        let stream = bridge::respond_stream_as(
            app_core.clone(),
            space_id.clone(),
            participant_id.clone(),
            target_action_id.clone(),
        );
        let runner = self.spawn_turn_runner(
            seq,
            participant_id,
            target_action_id,
            app_core,
            space_id,
            stream,
            cx,
        );
        self.turn_runners.insert(seq, runner);
        cx.notify();
        Some(seq)
    }

    /// The keyed turn runner: pump this turn's deltas, then finalize —
    /// success reloads the tree and continues the cascade; failure routes
    /// through [`Self::fail_turn`]. The runner's own map entry is removed only
    /// at the very end (removing it earlier would drop — and cancel — the
    /// running task at its next await).
    #[allow(clippy::too_many_arguments)]
    fn spawn_turn_runner(
        &mut self,
        seq: u64,
        participant_id: String,
        target_action_id: String,
        app_core: Arc<AppCore>,
        space_id: String,
        mut stream: bridge::TurnStream,
        cx: &mut Context<Self>,
    ) -> Task<()> {
        cx.spawn(async move |this, cx| {
            while let Some(event) = stream.events.recv().await {
                let _ = this.update(cx, |this, cx| {
                    if let Some(s) = this.streams.iter_mut().find(|s| s.seq == seq) {
                        s.response.take(&event);
                        cx.emit(SpaceEvent::StreamDelta);
                        cx.notify();
                    }
                });
            }

            let outcome = stream.done.await.unwrap_or_else(|_| {
                Err(AppError::Internal {
                    message: "turn task cancelled".into(),
                })
            });

            match outcome {
                Ok(result) => {
                    let msgs = bridge::get_space_tree(app_core.clone(), result.space_id.clone())
                        .await
                        .unwrap_or_else(|_| {
                            Err(AppError::Internal {
                                message: "fetch space tree task cancelled".into(),
                            })
                        })
                        .map(|(nodes, covers)| (views_from_nodes(nodes), covers));
                    let _ = this.update(cx, |this, cx| {
                        this.apply_turn_success(seq, &result, msgs, cx)
                    });

                    // Continue the cascade on the fresh **post**: the
                    // responding participant's reply may itself notify others
                    // (`all` policies), bounded by the data-derived cascade
                    // guard and filtered by the space's may-decline router
                    // (`plan_notifications` refines). Best-effort — a failed
                    // *plan* read is not a failed turn. A declined turn wrote
                    // no post, so `response_action_id` is `None` and the
                    // cascade simply ends here.
                    if let Some(response_id) = result.response_action_id.clone() {
                        let plan =
                            bridge::plan_notifications(app_core, space_id, response_id.clone())
                                .await
                                .unwrap_or_else(|_| {
                                    Err(AppError::Internal {
                                        message: "plan task cancelled".into(),
                                    })
                                });
                        let _ = this.update(cx, |this, cx| {
                            match plan {
                                Ok(NotificationPlan::Turns(turns)) => {
                                    for t in turns {
                                        this.start_turn(t.participant_id, t.target_action_id, cx);
                                    }
                                }
                                Ok(NotificationPlan::Paused { depth, limit }) => {
                                    cx.emit(SpaceEvent::CascadePaused {
                                        depth,
                                        limit,
                                        target_action_id: response_id,
                                    });
                                }
                                Err(_) => {}
                            }
                            this.turn_runners.remove(&seq);
                            this.settle_transcript_debt(cx);
                            cx.notify();
                        });
                    } else {
                        let _ = this.update(cx, |this, cx| {
                            this.turn_runners.remove(&seq);
                            this.settle_transcript_debt(cx);
                            cx.notify();
                        });
                    }
                }
                Err(e) => {
                    let _ = this.update(cx, |this, cx| {
                        this.fail_turn(seq, Some(participant_id), Some(target_action_id), e, cx)
                    });
                }
            }
        })
    }

    /// Whether the failed turn can be **re-asked**: a failure is recorded and
    /// nothing exclusive is in flight ([`Self::ask`] itself refuses a
    /// duplicate of a turn already streaming). Sibling turns streaming do
    /// *not* block a retry — per-turn recovery is independent by design.
    /// **Retry re-asks, so it is withheld wherever an ask would be refused**
    /// (Codex review, PR #330). [`Self::retry`] routes through [`Self::ask`],
    /// which refuses while a post-level mutation is in flight — an ask is
    /// written against a generation, and one may not start while that
    /// generation is being replaced. Asking only about the exclusive slot left
    /// the button live through a regeneration and through a standing collision,
    /// where the press could only be refused. A sibling *stream* still does not
    /// block it: that is the fan-out, and re-asking beside one is the point.
    pub fn can_retry(&self) -> bool {
        self.failed_turn.is_some() && !self.mutation_in_flight()
    }

    /// Forget the recorded failed turn (the recovery notice was **explicitly
    /// dismissed**). The recovery notice's lifetime is owned by this record —
    /// it persists across sibling turns finishing until the turn is retried or
    /// the user dismisses it — so ending the recovery clears the record here,
    /// after which [`Self::can_retry`] reads `false`. The saved user post is
    /// untouched (Edit / a fresh ask remain available).
    pub fn clear_failed_turn(&mut self, cx: &mut Context<Self>) {
        if self.failed_turn.take().is_some() {
            cx.notify();
        }
    }

    /// Re-ask the failed turn's participant about the same post — **without**
    /// re-posting anything (the post is already durable; the ask bypasses the
    /// cascade guard). Returns the retried turn's **seq** (so the view can
    /// select the branch its streaming leaf lands on before it renders — PR
    /// #218 review), or `None` if nothing is retryable.
    pub fn retry(&mut self, cx: &mut Context<Self>) -> Option<u64> {
        let failed = self.failed_turn.clone()?;
        self.ask(
            failed.participant_id.clone(),
            failed.target_action_id.clone(),
            cx,
        )
    }

    // -- Test seams --------------------------------------------------------

    /// Test-only: replace the transcript with a fixture list (snapshot tests).
    #[doc(hidden)]
    pub fn set_messages_for_test(&mut self, messages: Vec<SpaceMessage>, cx: &mut Context<Self>) {
        self.transcript =
            Loadable::loaded(messages.into_iter().map(ChatMessageView::new).collect());
        cx.notify();
    }

    /// Test-only: replace the transcript with a fixture post tree, preserving
    /// each post's depth/branch/generation metadata — so snapshot cases can
    /// render threaded branches and the generation switcher without a backend.
    #[doc(hidden)]
    pub fn set_post_tree_for_test(&mut self, nodes: Vec<PostNode>, cx: &mut Context<Self>) {
        self.transcript = Loadable::loaded(views_from_nodes(nodes));
        cx.notify();
    }

    /// Test-only: fail the transcript's *refresh*, keeping the posts already
    /// loaded — `Failed { prior: Some(..) }`, the state a bus-driven reload
    /// lands in when the read behind it fails. The reader still sees the
    /// conversation; only its freshness is in doubt.
    #[doc(hidden)]
    pub fn fail_transcript_refresh_for_test(&mut self, cx: &mut Context<Self>) {
        self.transcript = std::mem::take(&mut self.transcript).resolve(Err(AppError::Internal {
            message: "database is locked".into(),
        }));
        cx.notify();
    }

    /// Test-only: fail the transcript's **initial** load —
    /// `Failed { prior: None }`, the state a window opened on a conversation it
    /// could not read lands in. No posts, no composer: the dead end
    /// [`Self::transcript_load_failure`] is the way out of.
    #[doc(hidden)]
    pub fn fail_initial_transcript_load_for_test(&mut self, cx: &mut Context<Self>) {
        self.transcript = Loadable::Failed {
            error: AppError::Database {
                message: "database is locked".into(),
            },
            prior: None,
        };
        cx.notify();
    }

    /// Test-only: attach reasoning to the message at `idx`.
    #[doc(hidden)]
    pub fn set_reasoning_for_test(
        &mut self,
        idx: usize,
        reasoning: String,
        expanded: bool,
        cx: &mut Context<Self>,
    ) {
        if let Loadable::Loaded { value, .. } = &mut self.transcript
            && let Some(entry) = value.get_mut(idx)
        {
            entry.reasoning = Some(reasoning);
            entry.reasoning_expanded = expanded;
        }
        cx.notify();
    }

    /// Test-only: replace the streaming state with zero or one synthetic
    /// turn (snapshot tests that render a single in-flight response).
    #[doc(hidden)]
    pub fn set_streaming_for_test(
        &mut self,
        streaming: Option<StreamingResponse>,
        cx: &mut Context<Self>,
    ) {
        self.streams.clear();
        if let Some(response) = streaming {
            let seq = self.mint_turn_seq();
            self.streams.push(StreamingTurn {
                seq,
                participant_id: None,
                target_action_id: None,
                response,
                revising: false,
                continuing: false,
            });
        }
        cx.notify();
    }

    /// Test-only: fail an in-flight **regeneration** exactly as its runner's
    /// error arm does — the pending state goes, the transcript load restarts,
    /// and `Failed` carries the reason. No [`FailedTurn`] is recorded: nothing
    /// was written, and Retry re-asks a participant rather than regenerating.
    #[doc(hidden)]
    pub fn fail_revision_for_test(&mut self, seq: u64, error: AppError, cx: &mut Context<Self>) {
        self.fail_turn(seq, None, None, error, cx);
    }

    /// Test-only: end an in-flight regeneration the way the claim's refusal
    /// ends it — the pending state goes and the collision names the generation
    /// it collided on. No `Failed`, no [`FailedTurn`]: nothing broke.
    #[doc(hidden)]
    pub fn collide_revision_for_test(&mut self, seq: u64, cx: &mut Context<Self>) {
        self.collide_revision(seq, "item-under-test".into(), cx);
    }

    /// Test-only: announce that the regeneration `action_id`'s press collided
    /// with has ended — what the waiter emits when app-core's claim releases,
    /// without a core to release one.
    #[doc(hidden)]
    pub fn settle_collision_for_test(&mut self, action_id: &str, cx: &mut Context<Self>) {
        self.collision_waiters.remove(action_id);
        cx.emit(SpaceEvent::RegenerationSettled {
            action_id: action_id.to_string(),
        });
        cx.notify();
    }

    /// Test-only: push one synthetic in-flight turn (multi-stream scenes).
    #[doc(hidden)]
    pub fn push_streaming_turn_for_test(
        &mut self,
        participant_id: Option<String>,
        target_action_id: Option<String>,
        response: StreamingResponse,
        cx: &mut Context<Self>,
    ) -> u64 {
        let seq = self.mint_turn_seq();
        self.streams.push(StreamingTurn {
            seq,
            participant_id,
            target_action_id,
            response,
            revising: false,
            continuing: false,
        });
        cx.notify();
        seq
    }

    /// Test-only: push a content delta into turn `seq`'s live buffer and emit
    /// `StreamDelta`, exactly as the real turn runner does. Drives the
    /// two-window sync test (both lenses observe the same entity, so both see
    /// the delta) without a backend.
    #[doc(hidden)]
    pub fn push_content_delta_for_test(&mut self, seq: u64, delta: &str, cx: &mut Context<Self>) {
        if let Some(s) = self.streams.iter_mut().find(|s| s.seq == seq) {
            s.response.content.push_str(delta);
            cx.emit(SpaceEvent::StreamDelta);
            cx.notify();
        }
    }

    /// Test-only: give turn `seq` one event of its stream, as the real turn
    /// runner does.
    #[doc(hidden)]
    pub fn take_stream_event_for_test(
        &mut self,
        seq: u64,
        event: &ChatStreamEvent,
        cx: &mut Context<Self>,
    ) {
        if let Some(s) = self.streams.iter_mut().find(|s| s.seq == seq) {
            s.response.take(event);
            cx.emit(SpaceEvent::StreamDelta);
            cx.notify();
        }
    }

    /// Test-only: push a reasoning delta into turn `seq`'s live buffer, the
    /// twin of [`Self::push_content_delta_for_test`]. A regeneration's first
    /// minutes are often reasoning and nothing else, which is exactly the
    /// frame a pending state has to be legible in.
    #[doc(hidden)]
    pub fn push_reasoning_delta_for_test(&mut self, seq: u64, delta: &str, cx: &mut Context<Self>) {
        if let Some(s) = self.streams.iter_mut().find(|s| s.seq == seq) {
            s.response.reasoning.push_str(delta);
            s.response.expanded = true;
            cx.emit(SpaceEvent::StreamDelta);
            cx.notify();
        }
    }

    /// Test-only: the first in-flight turn's seq (single-stream tests).
    #[doc(hidden)]
    pub fn first_stream_seq_for_test(&self) -> Option<u64> {
        self.streams.first().map(|s| s.seq)
    }

    /// Test-only: arm a never-completing task in the load slot, standing in
    /// for an in-flight transcript load on a stub space (where
    /// `load_transcript` early-returns without a backend). Drives the
    /// mutation-supersedes-load replay tests.
    #[doc(hidden)]
    pub fn arm_load_for_test(&mut self, cx: &mut Context<Self>) {
        self.load_task = Some(cx.spawn(async move |_, _| std::future::pending::<()>().await));
    }

    /// Test-only: occupy the **exclusive mutation slot** with a never-completing
    /// task, standing in for an in-flight save/plan (`submit`/`post_only`/edit/
    /// regenerate) whose `post_runner` is busy but which is **not yet
    /// streaming**. That is the window a second Post must be rejected in (so its
    /// draft is preserved, not consumed-then-dropped) — the composer's
    /// accept-before-consume gate. While armed, `is_busy` is `true` and
    /// `submit`/`post_only` return `false`.
    #[doc(hidden)]
    pub fn arm_post_runner_for_test(&mut self, cx: &mut Context<Self>) {
        self.post_runner = Some(cx.spawn(async move |_, _| std::future::pending::<()>().await));
    }

    /// Test-only: release the exclusive mutation slot armed above, so the next
    /// mutation is accepted — the stand-in for a mutation's own exit, so it
    /// discharges the deferred-invalidation debt exactly as the real exits do
    /// ([`Self::settle_transcript_debt`]).
    #[doc(hidden)]
    pub fn clear_post_runner_for_test(&mut self, cx: &mut Context<Self>) {
        self.post_runner = None;
        self.settle_transcript_debt(cx);
        cx.notify();
    }

    /// Test-only: complete a save exactly as [`Self::finish_reload`]'s success
    /// arm does — release the exclusive slot, announce the end, and discharge
    /// the deferred-invalidation debt.
    ///
    /// The DB reload the real arm performs between those steps is the caller's
    /// to stage (a fixture tree stands in for the one the operation's own
    /// multi-read query captured). What this seam exists to drive is the part
    /// no other seam reaches: an invalidation recorded while the space was
    /// busy has to be replayed by the exit that clears the busy gate. The
    /// failure arms need no equivalent — [`Self::fail_mutation`] restarts the
    /// load unconditionally.
    #[doc(hidden)]
    pub fn finish_save_for_test(&mut self, cx: &mut Context<Self>) {
        self.post_runner = None;
        cx.emit(SpaceEvent::StreamEnded);
        self.settle_transcript_debt(cx);
        cx.notify();
    }

    /// Test-only: complete one streaming turn **successfully** — drop its stream
    /// entry and emit `MessagesChanged` + `StreamEnded`, as a real turn
    /// runner's success arm does (minus the DB reload a stub can't perform,
    /// and minus `TurnEnded`: there is no reloaded post to name).
    /// Drives the sibling-success-keeps-the-failed-turn-notice regression: a
    /// sibling of a fan-out finishing must not hide a still-recorded failed
    /// turn's recovery notice.
    #[doc(hidden)]
    pub fn finish_streaming_turn_for_test(&mut self, seq: u64, cx: &mut Context<Self>) {
        self.streams.retain(|s| s.seq != seq);
        self.turn_runners.remove(&seq);
        self.settle_transcript_debt(cx);
        cx.emit(SpaceEvent::MessagesChanged);
        cx.emit(SpaceEvent::StreamEnded);
        cx.notify();
    }

    /// Test-only: drive one streaming turn's **success** completion exactly as
    /// the real runner's success arm does ([`Self::apply_turn_success`]),
    /// with the reloaded tree supplied by the caller. `declined` stands in for
    /// a turn that ended at the agent-side decline checkpoint (no post, so
    /// `response_action_id` is `None`). Drives the regression that a decline's
    /// captured reasoning must not be attached to another agent's post.
    #[doc(hidden)]
    pub fn apply_turn_success_for_test(
        &mut self,
        seq: u64,
        nodes: Vec<PostNode>,
        declined: bool,
        cx: &mut Context<Self>,
    ) {
        let result = ChatResult {
            space_id: self.id.clone(),
            content: String::new(),
            model: String::new(),
            input_tokens: None,
            output_tokens: None,
            reasoning_tokens: None,
            credits_charged: 0,
            response_action_id: if declined {
                None
            } else {
                nodes.last().map(|n| n.action_id.clone())
            },
            declined: declined.then(|| eidola_app_core::DeclineOutcome {
                reason: "nothing to add".into(),
                action_id: "decision-1".into(),
            }),
            truncated: false,
            continuable: false,
        };
        // The synthetic read covers everything announced so far, which is
        // what a real exit reload's watermark says (`bridge::get_space_tree`
        // samples it beside the read).
        let covers = self.app_core.as_ref().map_or(u64::MAX, |c| c.change_seq());
        self.apply_turn_success(seq, &result, Ok((views_from_nodes(nodes), covers)), cx);
    }

    /// Test-only: whether a transcript load is in flight (the load slot is
    /// occupied).
    #[doc(hidden)]
    pub fn has_pending_load_for_test(&self) -> bool {
        self.load_task.is_some()
    }

    /// Test-only: simulate completion of a transcript load (the race-replay
    /// test). Returns whether the load was applied — `false` when a mutation
    /// has raced ahead (a turn is streaming), proving a slow initial load that
    /// finishes after a local submit cannot clobber the submitted prompt.
    #[doc(hidden)]
    pub fn apply_loaded_transcript_for_test(
        &mut self,
        messages: Vec<SpaceMessage>,
        cx: &mut Context<Self>,
    ) -> bool {
        let covers = self.app_core.as_ref().map_or(u64::MAX, |c| c.change_seq());
        self.apply_loaded_transcript_at_for_test(messages, covers, cx)
    }

    /// [`Self::apply_loaded_transcript_for_test`] naming the change-bus
    /// watermark the read began at — the seam for staging two reads that land
    /// out of order, which is not something a test can arrange from outside
    /// (both reads sample the mark inside the bridge, in the order they are
    /// issued).
    #[doc(hidden)]
    pub fn apply_loaded_transcript_at_for_test(
        &mut self,
        messages: Vec<SpaceMessage>,
        covers_through: u64,
        cx: &mut Context<Self>,
    ) -> bool {
        let views: Vec<ChatMessageView> = messages.into_iter().map(ChatMessageView::new).collect();
        self.apply_loaded_transcript(Ok((views, covers_through)), cx)
    }

    /// Test-only: the change-bus watermark the transcript on screen was read
    /// at — the claim [`Self::apply_transcript_read`] keeps honest.
    #[doc(hidden)]
    pub fn transcript_covers_through_for_test(&self) -> u64 {
        self.transcript_covers_through
    }

    /// Test-only: drive the exclusive-mutation failure completion exactly as
    /// the post/edit/regenerate runners' error arms do (they delegate to the
    /// same [`Self::fail_mutation`]): clear synthetic streams, restart the
    /// transcript load, and emit `Failed`. Drives the
    /// failure-restarts-the-superseded-load regression.
    #[doc(hidden)]
    pub fn apply_chat_failure_for_test(&mut self, error: AppError, cx: &mut Context<Self>) {
        self.fail_mutation(error, cx);
    }

    /// Test-only: drive one turn's failure completion exactly as a real turn
    /// runner's error arm does ([`Self::fail_turn`]): the failed turn's
    /// buffers are dropped (siblings untouched), the participant + target are
    /// recorded for Retry, and `Failed` is emitted with the unwrapped source.
    /// When a synthetic turn matching the pair is in flight its seq is used;
    /// otherwise a fresh seq stands in for an already-collapsed turn.
    #[doc(hidden)]
    pub fn apply_turn_failure_for_test(
        &mut self,
        participant_id: &str,
        target_action_id: &str,
        error: AppError,
        cx: &mut Context<Self>,
    ) {
        let seq = self
            .streams
            .iter()
            .find(|s| {
                s.participant_id.as_deref() == Some(participant_id)
                    && s.target_action_id.as_deref() == Some(target_action_id)
            })
            .map(|s| s.seq)
            .unwrap_or_else(|| self.mint_turn_seq());
        self.fail_turn(
            seq,
            Some(participant_id.to_string()),
            Some(target_action_id.to_string()),
            error,
            cx,
        );
    }

    /// Test-only: emit the cascade-paused event (stub scenes can't compute a
    /// real plan).
    #[doc(hidden)]
    pub fn emit_cascade_paused_for_test(
        &mut self,
        depth: i64,
        limit: i64,
        target_action_id: String,
        cx: &mut Context<Self>,
    ) {
        cx.emit(SpaceEvent::CascadePaused {
            depth,
            limit,
            target_action_id,
        });
        cx.notify();
    }
}
