//! `ModelsStore` — the per-backend model catalogs, read at launch, and on
//! `Change::Config` and `Change::Backends` for **the backends whose route
//! moved and no other**: a new row, or one whose address, transport,
//! overrides or trust changed, is fetched again; every other catalog stands.
//! A catalog fetch is a request to that backend's server, and a write about
//! one backend answered at every backend would line them up in time. A key
//! replaced from this app is the one change no snapshot shows, so
//! `BackendsStore` says so ([`super::backends::RowWritten`]) and that row
//! alone is fetched again.
//!
//! One [`BackendCatalog`] per enabled *fetch-based* backend (kinds `eidola`
//! and `openai` — the ones whose model lists come over HTTP). The `local`
//! backend doesn't fetch a catalog; its selectable models are the added
//! ones, which live in `LocalModelsStore`.
//!
//! Each catalog is its own `Loadable` with its own fetch slot, so one
//! backend's dead server never blanks another's list — the request panel
//! renders per-backend retry/refresh from exactly this state.
//!
//! This store still owns the fix for wave-2 bug 1 *structurally*: every
//! fetch lives in its own supersede task slot with no shared busy flag, so
//! nothing else in flight (a wallet recovery, say) can starve
//! the first window's model list.

use std::collections::HashMap;
use std::sync::Arc;

use eidola_app_core::{AppCore, BackendInfo, BackendKind, ModelInfo};
use gpui::{Context, Task};

use crate::bridge::bridge;
use crate::loadable::Loadable;

/// One fetch-based backend's model catalog.
#[derive(Clone)]
pub struct BackendCatalog {
    pub backend: BackendInfo,
    pub models: Loadable<Vec<ModelInfo>>,
}

/// The empty cell handed out when a requested catalog doesn't exist.
static NOT_LOADED: Loadable<Vec<ModelInfo>> = Loadable::NotLoaded;

/// A stub `BackendInfo` for the eidola singleton (fixtures + the synchronous
/// placeholder before the first registry read lands).
pub fn eidola_backend_stub() -> BackendInfo {
    BackendInfo {
        id: eidola_app_core::EIDOLA_BACKEND_ID.into(),
        kind: BackendKind::Eidola,
        display_name: "Eidola".into(),
        enabled: true,
        base_url: None,
        has_api_key: false,
        model_overrides: None,
        transport: eidola_app_core::TransportSetting::Default,
        resolved_transport: eidola_app_core::BackendTransport::Direct,
        created_at: 0,
    }
}

pub struct ModelsStore {
    app_core: Option<Arc<AppCore>>,
    /// Per-backend catalogs in presentation order (eidola first, then
    /// external openai backends in creation order).
    catalogs: Vec<BackendCatalog>,
    /// Supersede slot for the registry read that drives a full refresh.
    list_task: Option<Task<()>>,
    /// Per-backend model-fetch slots, keyed by backend id —
    /// replace-cancels per key, so a retry supersedes its predecessor
    /// without touching the other backends' fetches.
    fetch_tasks: HashMap<String, Task<()>>,
    /// The route each standing catalog was fetched under (its row's
    /// route-bearing columns and its trust, [`route_of`]), by backend id.
    routes: HashMap<String, String>,
    /// Whether the registry has been reconciled before: the first
    /// reconciliation is the launch's, where the added gateways' fetches are
    /// spread out (see [`Self::reconcile_and_fetch`]).
    reconciled_once: bool,
    /// Every catalog fetch this store has issued, by backend id (test seam:
    /// which gateways a signal reached).
    fetches_issued: HashMap<String, u32>,
}

impl ModelsStore {
    pub fn new(app_core: Option<Arc<AppCore>>) -> Self {
        Self {
            app_core,
            catalogs: Vec::new(),
            list_task: None,
            fetch_tasks: HashMap::new(),
            routes: HashMap::new(),
            reconciled_once: false,
            fetches_issued: HashMap::new(),
        }
    }

    /// A stub store with a fixture eidola model list (tests).
    pub fn stub(models: Vec<ModelInfo>) -> Self {
        let catalogs = if models.is_empty() {
            Vec::new()
        } else {
            vec![BackendCatalog {
                backend: eidola_backend_stub(),
                models: Loadable::loaded(models),
            }]
        };
        Self::stub_catalogs(catalogs)
    }

    /// A stub store with explicit per-backend catalogs (multi-backend
    /// scenes).
    pub fn stub_catalogs(catalogs: Vec<BackendCatalog>) -> Self {
        Self {
            app_core: None,
            catalogs,
            list_task: None,
            fetch_tasks: HashMap::new(),
            routes: HashMap::new(),
            reconciled_once: false,
            fetches_issued: HashMap::new(),
        }
    }

    /// Test seam: how many catalog fetches this store has issued at `id`.
    #[doc(hidden)]
    pub fn fetches_issued_for_test(&self, id: &str) -> u32 {
        self.fetches_issued.get(id).copied().unwrap_or(0)
    }

    /// Every fetch-based backend's catalog, in presentation order.
    pub fn catalogs(&self) -> &[BackendCatalog] {
        &self.catalogs
    }

    /// One backend's catalog cell ([`Loadable::NotLoaded`] if absent).
    pub fn catalog(&self, backend_id: &str) -> &Loadable<Vec<ModelInfo>> {
        self.catalogs
            .iter()
            .find(|c| c.backend.id == backend_id)
            .map(|c| &c.models)
            .unwrap_or(&NOT_LOADED)
    }

    /// The eidola catalog's snapshot — the pre-backends compatibility view.
    pub fn models(&self) -> &Loadable<Vec<ModelInfo>> {
        self.catalog(eidola_app_core::EIDOLA_BACKEND_ID)
    }

    /// The eidola model list as a slice (empty unless loaded).
    pub fn list(&self) -> &[ModelInfo] {
        self.models().value().map(|v| v.as_slice()).unwrap_or(&[])
    }

    /// Test seam: force the eidola catalog into a failed state, modelling an
    /// offline/unreachable upstream. Lets the request-panel tests exercise
    /// the retry footer without a live (failing) backend.
    #[doc(hidden)]
    pub fn set_failed_for_test(&mut self, message: &str, cx: &mut Context<Self>) {
        let error = eidola_app_core::error::AppError::Internal {
            message: message.to_string(),
        };
        match self
            .catalogs
            .iter_mut()
            .find(|c| c.backend.id == eidola_app_core::EIDOLA_BACKEND_ID)
        {
            Some(cat) => {
                cat.models = Loadable::Failed {
                    error,
                    prior: cat.models.value().cloned(),
                };
            }
            None => self.catalogs.insert(
                0,
                BackendCatalog {
                    backend: eidola_backend_stub(),
                    models: Loadable::Failed { error, prior: None },
                },
            ),
        }
        cx.notify();
    }

    /// Full refresh: re-read the backend registry (a local read), reconcile
    /// the catalog set (dropping disabled/removed backends), and fetch the
    /// catalogs of the backends that are new or whose route changed — and
    /// only those. A signal about one backend (a write to its row, an
    /// account written at it) never becomes a fetch at another: the fetch is
    /// a request to that backend's server, and one backend's event answered
    /// at every backend lines them up in time. Fire-and-notify; the store
    /// owns every slot.
    pub fn refresh(&mut self, cx: &mut Context<Self>) {
        let Some(core) = self.app_core.clone() else {
            return;
        };
        // Ensure the eidola cell exists so the very first refresh renders an
        // honest `Loading` rather than nothing.
        if self.catalogs.is_empty() {
            self.catalogs.push(BackendCatalog {
                backend: eidola_backend_stub(),
                models: Loadable::Loading,
            });
        }

        // Stage 1: the registry read. Its completion reconciles the catalog
        // set and spawns the per-backend fetches (stage 2).
        self.list_task = Some(cx.spawn(async move |this, cx| {
            // The registry and each gateway's trust: local reads, the route
            // a fetch is made under.
            let result = bridge(core, |c| async move {
                let backends = c.list_backends().await?;
                let mut routes = HashMap::new();
                for b in &backends {
                    let trust = match b.kind {
                        BackendKind::Eidola if b.enabled => Some(c.eidola_trust(&b.id).await?),
                        _ => None,
                    };
                    routes.insert(b.id.clone(), route_of(b, trust.as_ref()));
                }
                Ok((backends, routes))
            })
            .await;
            let _ = this.update(cx, |this, cx| {
                this.list_task = None;
                match result {
                    Ok((backends, routes)) => this.reconcile_and_fetch(backends, routes, cx),
                    Err(error) => {
                        // The registry itself failed (local DB error —
                        // rare). Surface it on every standing catalog.
                        for cat in &mut this.catalogs {
                            let prior = cat.models.value().cloned();
                            cat.models = Loadable::Failed {
                                error: error.clone(),
                                prior,
                            };
                        }
                    }
                }
                cx.notify();
            });
        }));
        cx.notify();
    }

    /// Re-fetch one backend's catalog (the panel's per-backend retry /
    /// refresh affordance). No-op for a backend without a standing catalog.
    pub fn refresh_backend(&mut self, backend_id: String, cx: &mut Context<Self>) {
        if self.app_core.is_none() {
            return;
        }
        let Some(cat) = self
            .catalogs
            .iter_mut()
            .find(|c| c.backend.id == backend_id)
        else {
            return;
        };
        cat.models = std::mem::take(&mut cat.models).to_loading();
        self.spawn_fetch(backend_id, cx);
        cx.notify();
    }

    /// Rebuild the catalog list from a fresh registry read. A surviving
    /// backend whose route is unchanged keeps its cell and is not asked
    /// again; a new one, or one whose route moved, is fetched.
    ///
    /// **At launch the added gateways' fetches are spread out**: each waits
    /// an independent random delay, so the gateways do not see this client
    /// arrive in the same instant. The seeded gateway's is at once — the
    /// pickers need it, and a delay on one request alone hides nothing.
    fn reconcile_and_fetch(
        &mut self,
        backends: Vec<BackendInfo>,
        mut routes: HashMap<String, String>,
        cx: &mut Context<Self>,
    ) {
        let launch = !self.reconciled_once;
        self.reconciled_once = true;
        let mut old: HashMap<String, BackendCatalog> = self
            .catalogs
            .drain(..)
            .map(|c| (c.backend.id.clone(), c))
            .collect();
        for backend in backends {
            if !backend.enabled
                || !matches!(backend.kind, BackendKind::Eidola | BackendKind::OpenAi)
            {
                continue;
            }
            let id = backend.id.clone();
            let previous = old.remove(&id);
            let route = routes.remove(&id).unwrap_or_default();
            // A placeholder (before the first read) is not an answer.
            let fetch = match &previous {
                Some(prev) if self.reconciled_answered(prev) => {
                    self.routes.get(&id) != Some(&route)
                }
                _ => true,
            };
            self.routes.insert(id.clone(), route);
            let models = match previous {
                Some(prev) if !fetch => prev.models,
                Some(prev) => prev.models.to_loading(),
                None => Loadable::Loading,
            };
            self.catalogs.push(BackendCatalog { backend, models });
            if fetch {
                if launch && kind_is_added_gateway(&self.catalogs, &id) {
                    self.spawn_fetch_after(id, launch_spread(), cx);
                } else {
                    self.spawn_fetch(id, cx);
                }
            }
        }
        // Dropped backends' fetch slots die here too (removed from the map
        // via retain), cancelling any in-flight fetch for them.
        let live: Vec<String> = self.catalogs.iter().map(|c| c.backend.id.clone()).collect();
        self.fetch_tasks.retain(|id, _| live.contains(id));
        self.routes.retain(|id, _| live.contains(id));
    }

    /// Whether a surviving catalog cell is an answer (or a fetch for one is
    /// on its way) rather than the placeholder or a stub.
    fn reconciled_answered(&self, prev: &BackendCatalog) -> bool {
        prev.models.has_value()
            || prev.models.error().is_some()
            || self.fetch_tasks.contains_key(&prev.backend.id)
    }

    /// Spawn (replace-cancels) the model fetch for one backend id.
    fn spawn_fetch(&mut self, backend_id: String, cx: &mut Context<Self>) {
        self.spawn_fetch_after(backend_id, std::time::Duration::ZERO, cx);
    }

    /// The fetch for one backend id after `delay` (replace-cancels; the
    /// delay is part of the slot, so a newer fetch replaces a waiting one).
    fn spawn_fetch_after(
        &mut self,
        backend_id: String,
        delay: std::time::Duration,
        cx: &mut Context<Self>,
    ) {
        let Some(core) = self.app_core.clone() else {
            return;
        };
        *self.fetches_issued.entry(backend_id.clone()).or_default() += 1;
        let slot_key = backend_id.clone();
        let task = cx.spawn(async move |this, cx| {
            if !delay.is_zero() {
                cx.background_executor().timer(delay).await;
            }
            let id = backend_id.clone();
            let result = bridge(core, move |c| async move { c.backend_models(id).await }).await;
            let _ = this.update(cx, |this, cx| {
                if let Some(cat) = this
                    .catalogs
                    .iter_mut()
                    .find(|c| c.backend.id == backend_id)
                {
                    cat.models = std::mem::take(&mut cat.models).resolve(result);
                }
                this.fetch_tasks.remove(&backend_id);
                cx.notify();
            });
        });
        self.fetch_tasks.insert(slot_key, task);
    }
}

/// The route a fetch of `backend`'s catalog is made under: every column of
/// its row that moves where or how it is reached, and a gateway's whole
/// trust snapshot. Two equal routes are answered by one fetch.
fn route_of(backend: &BackendInfo, trust: Option<&eidola_app_core::EidolaTrust>) -> String {
    format!(
        "{:?}|{:?}|{}|{:?}|{:?}|{:?}|{:?}",
        backend.kind,
        backend.base_url,
        backend.has_api_key,
        backend.model_overrides,
        backend.transport,
        backend.resolved_transport,
        trust,
    )
}

/// Whether `id` names an added Eidola gateway among `catalogs`.
fn kind_is_added_gateway(catalogs: &[BackendCatalog], id: &str) -> bool {
    id != eidola_app_core::EIDOLA_BACKEND_ID
        && catalogs
            .iter()
            .any(|c| c.backend.id == id && c.backend.kind == BackendKind::Eidola)
}

/// An independent random delay, one to fifteen seconds, for one added
/// gateway's first fetch at launch.
fn launch_spread() -> std::time::Duration {
    use rand_core::RngCore as _;
    let ms = 1_000 + rand_core::OsRng.next_u64() % 14_000;
    std::time::Duration::from_millis(ms)
}
