//! `ModelsStore` — the per-backend model catalogs, read at launch, and on
//! `Change::Config` and `Change::Backends` for **the backends whose route
//! moved and no other**: a new row, or one whose route changed, is fetched
//! again; every other catalog stands. The route is app-core's
//! (`AppCore::catalog_route`): for a gateway, the identity its prefix-cache
//! keys are bound to — its address, its trust, and what it is carried over,
//! the SOCKS pool's digest included when that is how — so "the route moved"
//! means the same here as there. A catalog that failed stands failed until
//! its route moves or the reader asks again for that one backend (the Retry
//! in its detail, [`ModelsStore::refresh_backend`]).
//! A catalog fetch is a request to that backend's server, and a write about
//! one backend answered at every backend would line them up in time. A key
//! replaced from this app is the one change no snapshot shows, so
//! `BackendsStore` says so ([`super::backends::RowWritten`]) and that row
//! alone is fetched again. So is a gateway whose listing refused new work
//! for a model with nothing serving it (`Change::Catalog`,
//! [`ModelsStore::on_catalog_refused`]): the catalog shown may still offer
//! that model as served.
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
//! No shared busy flag gates a fetch: each lives in its own supersede slot,
//! so nothing else in flight (a wallet recovery, say) can drop or delay the
//! first window's model list.
//!
//! **A direct engine's cell is never fetched by this store on its own.**
//! Asking an engine what it serves is a request to the reader's own node, so
//! it happens only when the reader asks for it ([`ModelsStore::discover_engine`],
//! the engine detail's Check): never at launch, never on a bus signal, and
//! never because another backend changed. The cell holds the last check's
//! answer, which is what a model picker offers; it is kept across registry
//! reads while the engine's address stays the same and dropped when the
//! address moves or the engine is disabled or removed. Each check carries a
//! generation, so a late answer for an engine whose address has since moved
//! (or that was removed and added again) lands nowhere.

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
        role: Some(eidola_app_core::EidolaRole::Gateway),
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
    /// without touching the other backends' fetches. A direct engine's check
    /// takes its slot here too.
    fetch_tasks: HashMap<String, Task<()>>,
    /// The route each standing catalog was fetched under (its row's
    /// route, `AppCore::catalog_route`), by backend id.
    routes: HashMap<String, String>,
    /// Whether the registry has been reconciled before: the first
    /// reconciliation is the launch's, where the added gateways' fetches are
    /// spread out (see [`Self::reconcile_and_fetch`]).
    reconciled_once: bool,
    /// Every catalog fetch this store has issued, by backend id (test seam:
    /// which gateways a signal reached).
    fetches_issued: HashMap<String, u32>,
    /// Each direct engine cell's generation: moved by every check and by
    /// every change of what the cell describes (the engine's address, its
    /// leaving the catalog set). A check lands only on its own generation.
    engine_generation: HashMap<String, u64>,
    next_generation: u64,
}

/// Whether a backend is a direct engine.
pub fn is_engine(backend: &BackendInfo) -> bool {
    backend.kind == BackendKind::Eidola && backend.role == Some(eidola_app_core::EidolaRole::Engine)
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
            engine_generation: HashMap::new(),
            next_generation: 0,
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
            engine_generation: HashMap::new(),
            next_generation: 0,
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
                    if b.enabled && matches!(b.kind, BackendKind::Eidola | BackendKind::OpenAi) {
                        routes.insert(b.id.clone(), c.catalog_route(b.id.clone()).await?);
                    }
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
                        for cat in this.catalogs.iter_mut().filter(|c| !is_engine(&c.backend)) {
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
    /// refresh affordance). No-op for a backend without a standing catalog,
    /// and for a direct engine, which only [`Self::discover_engine`] asks.
    pub fn refresh_backend(&mut self, backend_id: String, cx: &mut Context<Self>) {
        if self.app_core.is_none() {
            return;
        }
        let Some(cat) = self
            .catalogs
            .iter_mut()
            .find(|c| c.backend.id == backend_id && !is_engine(&c.backend))
        else {
            return;
        };
        cat.models = std::mem::take(&mut cat.models).to_loading();
        self.spawn_fetch(backend_id, cx);
        cx.notify();
    }

    /// **Work at `backend_id` was refused for a model its listing says
    /// nothing serves** (`Change::Catalog`): this catalog may offer the model
    /// as served, so it is read again, through the same fetch as every other.
    /// A fetch for it already on its way answers for this one too, so a burst
    /// of refusals asks once. A direct engine is never asked from here.
    pub fn on_catalog_refused(&mut self, backend_id: String, cx: &mut Context<Self>) {
        if self.fetch_tasks.contains_key(&backend_id) {
            return;
        }
        self.refresh_backend(backend_id, cx);
    }

    /// Rebuild the catalog list from a fresh registry read. A surviving
    /// backend whose route is unchanged keeps its cell and is not asked
    /// again; a new one, or one whose route moved, is fetched. A direct
    /// engine is never fetched here: its cell is kept while its address
    /// stands and is filled only by [`Self::discover_engine`].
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
            if is_engine(&backend) {
                // Never fetched; what a check found is kept while the
                // engine's route (its address, trust and transport, app-core's
                // `catalog_route`) stands, and dropped once it moves.
                let route = routes.remove(&id).unwrap_or_default();
                let unmoved = self.routes.get(&id) == Some(&route);
                self.routes.insert(id.clone(), route);
                let models = match old.remove(&id) {
                    Some(prev) if is_engine(&prev.backend) && unmoved => prev.models,
                    _ => {
                        self.forget_engine_check(&id);
                        Loadable::NotLoaded
                    }
                };
                self.catalogs.push(BackendCatalog { backend, models });
                continue;
            }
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
        // An engine that left the set takes its check with it.
        for (id, prev) in old {
            if is_engine(&prev.backend) {
                self.forget_engine_check(&id);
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

    /// Move an engine cell's generation and drop any check in flight for it:
    /// what the cell describes has changed.
    fn forget_engine_check(&mut self, id: &str) {
        self.next_generation += 1;
        self.engine_generation
            .insert(id.to_string(), self.next_generation);
        self.fetch_tasks.remove(id);
    }

    /// Whether a check of direct engine `id` is in flight.
    pub fn engine_checking(&self, id: &str) -> bool {
        self.fetch_tasks.contains_key(id)
            && self
                .catalogs
                .iter()
                .any(|c| c.backend.id == id && is_engine(&c.backend))
    }

    /// **Ask direct engine `id` what it serves** — the engine detail's Check,
    /// and the only way this store contacts an engine. A no-op for a backend
    /// that is not an enabled engine. A check that succeeds is what a model
    /// picker offers; one that fails leaves the refusal and no model, since
    /// the engine just said it cannot serve one.
    pub fn discover_engine(&mut self, id: String, cx: &mut Context<Self>) {
        let Some(core) = self.app_core.clone() else {
            return;
        };
        let Some(generation) = self.begin_engine_check(&id) else {
            return;
        };
        let key = id.clone();
        let task = cx.spawn(async move |this, cx| {
            let ask = id.clone();
            let result = bridge(core, move |c| async move { c.backend_models(ask).await }).await;
            let _ = this.update(cx, |this, cx| {
                if this.land_engine_check(&id, generation, result) {
                    this.fetch_tasks.remove(&id);
                }
                cx.notify();
            });
        });
        self.fetch_tasks.insert(key, task);
        cx.notify();
    }

    /// Open a check of engine `id`: its cell shows it in flight, and the
    /// generation it must land on. `None` when `id` is not an engine cell.
    fn begin_engine_check(&mut self, id: &str) -> Option<u64> {
        let cat = self
            .catalogs
            .iter_mut()
            .find(|c| c.backend.id == id && is_engine(&c.backend))?;
        cat.models = match std::mem::take(&mut cat.models) {
            Loadable::Loaded { value, .. } => Loadable::Loaded { value, stale: true },
            _ => Loadable::Loading,
        };
        self.next_generation += 1;
        self.engine_generation
            .insert(id.to_string(), self.next_generation);
        Some(self.next_generation)
    }

    /// Land a check of engine `id`, if `generation` is still the cell's.
    /// Answers whether it landed.
    fn land_engine_check(
        &mut self,
        id: &str,
        generation: u64,
        result: Result<Vec<ModelInfo>, eidola_app_core::error::AppError>,
    ) -> bool {
        if self.engine_generation.get(id) != Some(&generation) {
            return false;
        }
        let Some(cat) = self
            .catalogs
            .iter_mut()
            .find(|c| c.backend.id == id && is_engine(&c.backend))
        else {
            return false;
        };
        cat.models = match result {
            Ok(models) => Loadable::loaded(models),
            Err(error) => Loadable::Failed { error, prior: None },
        };
        true
    }

    /// Test seam: open a check of engine `id` with no request behind it;
    /// answers the generation it must land on.
    #[doc(hidden)]
    pub fn begin_engine_check_for_test(&mut self, id: &str, cx: &mut Context<Self>) -> Option<u64> {
        let generation = self.begin_engine_check(id);
        cx.notify();
        generation
    }

    /// Test seam: land a check as its completion would.
    #[doc(hidden)]
    pub fn land_engine_check_for_test(
        &mut self,
        id: &str,
        generation: u64,
        result: Result<Vec<ModelInfo>, eidola_app_core::error::AppError>,
        cx: &mut Context<Self>,
    ) -> bool {
        let landed = self.land_engine_check(id, generation, result);
        cx.notify();
        landed
    }

    /// Test seam: reconcile the catalog set with a registry read, as a
    /// refresh's first stage would (fetching nothing on a stub).
    #[doc(hidden)]
    pub fn reconcile_for_test(&mut self, backends: Vec<BackendInfo>, cx: &mut Context<Self>) {
        let routes = backends
            .iter()
            .map(|b| (b.id.clone(), test_route(b)))
            .collect();
        self.reconcile_and_fetch(backends, routes, cx);
        cx.notify();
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

/// A stand-in for app-core's route on a stub store, which has no core to
/// ask: a backend's address and transport.
fn test_route(backend: &BackendInfo) -> String {
    format!("{:?}|{:?}", backend.base_url, backend.transport)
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
    let draw = getrandom::u64().expect("the operating system supplies randomness");
    let ms = 1_000 + draw % 14_000;
    std::time::Duration::from_millis(ms)
}
