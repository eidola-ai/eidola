//! `AgentsStore` — the shared **agent library** (Settings → Agents), task 36.
//!
//! Per `crates/eidola-gui/STATE.md`: one gpui entity owning the
//! `Loadable<Vec<GlobalAgentInfo>>` snapshot, a refresh slot plus a
//! [`WriteQueue`] keyed by agent, its subscription to
//! `Change::Participants` (routed in `stores::dispatch_change`), and all
//! mutations of the global-agent domain.
//!
//! **Why not `ParticipantsStore`.** That store is keyed **per space** all the
//! way down — its snapshots, its refresh slots, its mutation slots and its
//! `op_error` are `HashMap<SpaceId, _>`, and its bus response (`refresh_all`)
//! means "re-list every cached space". A global agent belongs to no space, so it
//! has no key: it would have to arrive either under a sentinel key (a lie the
//! op-error map would then report under) or as a second, unkeyed set of fields
//! inside a store whose whole shape is the key. They are two domains that happen
//! to share one invalidation signal, which the bus dispatcher fans out to both
//! at no cost.
//!
//! The library's **edits** deliberately do *not* live here: editing a shared
//! agent is `AppCore::update_space_participant` — "edit everywhere" — the same
//! call the space inspector's Everyone mode makes, so both surfaces write the
//! same row through the same door. What is unique to the library is what only it
//! can do: **retire** an agent, and **open its notebook**.

use std::collections::HashMap;
use std::sync::Arc;

use eidola_app_core::error::AppError;
use eidola_app_core::{AppCore, GlobalAgentInfo, ParticipantUpdate};
use gpui::{Context, Task};

use super::write_queue::{Landing, WriteQueue};
use crate::bridge::{MaybeSend, bridge};
use crate::loadable::Loadable;

pub struct AgentsStore {
    app_core: Option<Arc<AppCore>>,
    agents: Loadable<Vec<GlobalAgentInfo>>,
    /// Supersede slot for the **list refresh** (launch, the pane's Retry, and
    /// every bus-driven `Change::Participants`).
    refresh_task: Option<Task<()>>,
    /// The roster offers both verbs on every row at once, so writes are keyed
    /// by agent.
    writes: WriteQueue<String>,
    /// The last write error **per agent** — keyed exactly as the slots are,
    /// because a per-row band reading a store-wide slot could not tell "no
    /// refusal" from "another agent's refusal replaced mine".
    op_errors: HashMap<String, AppError>,
}

impl AgentsStore {
    pub fn new(app_core: Option<Arc<AppCore>>) -> Self {
        Self {
            app_core,
            agents: Loadable::NotLoaded,
            refresh_task: None,
            writes: WriteQueue::default(),
            op_errors: HashMap::new(),
        }
    }

    /// A stub store with a fixture roster (tests).
    pub fn stub(agents: Option<Vec<GlobalAgentInfo>>) -> Self {
        Self {
            app_core: None,
            agents: match agents {
                Some(list) => Loadable::loaded(list),
                None => Loadable::NotLoaded,
            },
            refresh_task: None,
            writes: WriteQueue::default(),
            op_errors: HashMap::new(),
        }
    }

    pub fn agents(&self) -> &Loadable<Vec<GlobalAgentInfo>> {
        &self.agents
    }

    pub fn list(&self) -> &[GlobalAgentInfo] {
        self.agents.value().map(|v| v.as_slice()).unwrap_or(&[])
    }

    /// Test-only: force the roster into `Failed` (no prior) to exercise the
    /// failed-initial-load rendering.
    #[doc(hidden)]
    pub fn set_failed_for_test(&mut self, error: &str) {
        self.agents = Loadable::Failed {
            error: AppError::Config {
                message: error.to_string(),
            },
            prior: None,
        };
    }

    /// Test-only: stand a refusal against one agent, the way a refused write
    /// leaves one — the stub stores have no backend, so this is how a view test
    /// reaches the per-row band (`SpacesStore::settle_for_test`'s reason).
    #[doc(hidden)]
    pub fn set_op_error_for_test(&mut self, participant_id: &str, error: AppError) {
        self.op_errors.insert(participant_id.to_string(), error);
    }

    /// The standing refusal for one agent's last write, if any.
    pub fn op_error(&self, participant_id: &str) -> Option<&AppError> {
        self.op_errors.get(participant_id)
    }

    /// Whether any refusal stands (the pane's cheap "is there a band anywhere"
    /// question — it renders each under its own row).
    pub fn has_op_error(&self) -> bool {
        !self.op_errors.is_empty()
    }

    pub fn clear_op_error(&mut self, participant_id: &str, cx: &mut Context<Self>) {
        if self.op_errors.remove(participant_id).is_some() {
            cx.notify();
        }
    }

    /// Drop the refusals of agents the roster no longer carries. A refusal about
    /// an agent that has since been retired (here or in another window) has no
    /// row left to render under, and the fact it reported is moot — the agent is
    /// gone. Called by the pane's own roster reconciliation, so nothing is
    /// dropped on a listing that has not answered.
    pub fn forget_op_errors_absent_from(&mut self, present: &[String]) {
        self.op_errors
            .retain(|id, _| present.iter().any(|p| p == id));
    }

    /// Refresh the roster. Dropped while a write is in flight: the last write
    /// of the batch issues the read (see [`super::write_queue`]).
    pub fn refresh(&mut self, cx: &mut Context<Self>) {
        let Some(core) = self.app_core.clone() else {
            return;
        };
        if !self.writes.is_empty() {
            return;
        }
        self.agents = std::mem::take(&mut self.agents).to_loading();
        self.refresh_task = Some(cx.spawn(async move |this, cx| {
            let result = bridge(core, |c| async move { c.list_global_agents().await }).await;
            let _ = this.update(cx, |this, cx| {
                this.agents = std::mem::take(&mut this.agents).resolve(result);
                this.refresh_task = None;
                cx.notify();
            });
        }));
        cx.notify();
    }

    /// Start a fetch if the roster has never been loaded (the pane calls this on
    /// open). A no-op once a snapshot — or a `Failed` cell — exists; the pane's
    /// Retry is the way back from the latter.
    pub fn ensure(&mut self, cx: &mut Context<Self>) {
        if matches!(self.agents, Loadable::NotLoaded) {
            self.refresh(cx);
        }
    }

    /// Run `op` in that agent's slot and report its refusal under the same key.
    ///
    /// Nothing here edits the cached listing before the write returns, so a
    /// refused write has nothing to take back: a rename or a retirement shows
    /// when the re-list says so.
    fn write<Fut>(
        &mut self,
        participant_id: String,
        cx: &mut Context<Self>,
        op: impl FnOnce(Arc<AppCore>) -> Fut + MaybeSend + 'static,
    ) where
        Fut: Future<Output = Result<(), AppError>> + MaybeSend + 'static,
    {
        let Some(core) = self.app_core.clone() else {
            return;
        };
        self.op_errors.remove(&participant_id);
        self.refresh_task = None;
        self.writes.push(
            participant_id.clone(),
            |this| &mut this.writes,
            cx,
            bridge(core, op),
            move |this, landing, result, cx| {
                if landing == Landing::Superseded {
                    return;
                }
                if let Err(error) = result {
                    this.op_errors.insert(participant_id, error);
                }
                if this.writes.is_empty() {
                    this.refresh(cx);
                }
                cx.notify();
            },
        );
        cx.notify();
    }

    /// Edit a shared agent's own config — **"edit everywhere"**, the same write
    /// the space inspector's Everyone mode makes (`update_space_participant`
    /// takes a participant id and edits the row itself). A space that overrode a
    /// field keeps its override; the rest follow.
    pub fn update_agent(
        &mut self,
        participant_id: String,
        update: ParticipantUpdate,
        cx: &mut Context<Self>,
    ) {
        self.write(participant_id.clone(), cx, move |c| async move {
            // The library edits a shared identity by definition; a row that is
            // not one is not this pane's to write.
            c.update_space_participant(
                participant_id,
                update,
                eidola_app_core::ExpectedScope::Global,
            )
            .await
        });
    }

    /// Retire a shared agent — the library soft-remove, which also archives its
    /// notebook (one core transaction). **Not a demotion**: the row, its id and
    /// its authorship survive; there is no un-retire here because app-core
    /// offers none.
    pub fn retire(&mut self, participant_id: String, cx: &mut Context<Self>) {
        self.write(participant_id.clone(), cx, move |c| async move {
            c.retire_participant(participant_id).await
        });
    }
}
