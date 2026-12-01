//! `BackendsStore` — the backend registry: which inference destinations are
//! configured (the eidola and local singletons plus user-added
//! OpenAI-compatible / llama.cpp servers), refreshed at launch and on every
//! `Change::Backends`.
//!
//! Operations (add/enable/update/remove) write through app-core; results
//! land via the bus → `refresh`. A refused one stands as the typed error
//! under the control that made it ([`BackendOp`]), worded at render (honest
//! states — a button must never silently do nothing), and an optimistic edit
//! it made is taken back before the resolving read.
//!
//! **A backend's transport is the exception, and takes the keyed, chained
//! shape** ([`BackendsStore::set_transport`]): the Backends pane offers the
//! choice on several rows at once, a refusal belongs under the row it refused
//! (and is typed, so its words are chosen at render), and the choice is an
//! optimistic edit whose failure exit takes back its own row's setting and
//! nothing else.

use std::collections::HashMap;
use std::sync::Arc;

use eidola_app_core::error::AppError;
use eidola_app_core::{
    AppCore, BackendHoldings, BackendInfo, BackendKind, BackendTransport, BackendUpdate,
    NewBackend, TransportSetting,
};
use gpui::{Context, Task};
use tokio::sync::oneshot;

use crate::bridge::bridge;
use crate::loadable::Loadable;

/// This store's own write replaced the API key of the backend named — the
/// one change to a row no snapshot of it shows (`has_api_key` stays `true`),
/// so the model catalog fetched under the old key is fetched again, for that
/// backend alone. Emitted once the write has committed.
#[derive(Clone, Debug)]
pub struct RowWritten(pub String);

impl gpui::EventEmitter<RowWritten> for BackendsStore {}

/// The control a refused registry write is reported under.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum BackendOp {
    /// The add form, whatever id it named.
    Add,
    /// One backend's enable/disable switch.
    Enable(String),
    /// One backend's configuration.
    Update(String),
    /// One backend's Remove.
    Remove(String),
}

pub struct BackendsStore {
    app_core: Option<Arc<AppCore>>,
    backends: Loadable<Vec<BackendInfo>>,
    /// Supersede slot for the snapshot refresh.
    task: Option<Task<()>>,
    /// Keyed per-operation slots — independent per backend id,
    /// replace-cancels per key.
    op_tasks: HashMap<String, Task<()>>,
    /// Refusals, typed, keyed by the control that made them. An operation's
    /// opening clears only its own key's.
    op_errors: HashMap<BackendOp, AppError>,
    /// Transport writes, keyed by backend id and **chained** per key (the
    /// `ProxyStore::start_op` rule): the pane offers the choice on every row
    /// at once, so two rows' writes are independent, and two presses on one
    /// row land in the order they were made.
    transport_tasks: HashMap<String, (u64, Task<()>)>,
    next_transport_gen: u64,
    /// One refusal per backend — **the typed error**, worded at render
    /// (`network_copy`), under the row it was about.
    transport_errors: HashMap<String, AppError>,
    /// What each row's transport columns hold as far as the database is known
    /// to agree, while a chain of writes on that row is in flight.
    transport_restore: HashMap<String, (TransportSetting, BackendTransport)>,
}

impl BackendsStore {
    pub fn new(app_core: Option<Arc<AppCore>>) -> Self {
        Self {
            app_core,
            backends: Loadable::NotLoaded,
            task: None,
            op_tasks: HashMap::new(),
            op_errors: HashMap::new(),
            transport_tasks: HashMap::new(),
            next_transport_gen: 0,
            transport_errors: HashMap::new(),
            transport_restore: HashMap::new(),
        }
    }

    /// A stub store with a fixture backend list (tests).
    pub fn stub(backends: Vec<BackendInfo>) -> Self {
        Self {
            app_core: None,
            backends: if backends.is_empty() {
                Loadable::NotLoaded
            } else {
                Loadable::loaded(backends)
            },
            task: None,
            op_tasks: HashMap::new(),
            op_errors: HashMap::new(),
            transport_tasks: HashMap::new(),
            next_transport_gen: 0,
            transport_errors: HashMap::new(),
            transport_restore: HashMap::new(),
        }
    }

    /// The current snapshot.
    pub fn state(&self) -> &Loadable<Vec<BackendInfo>> {
        &self.backends
    }

    /// Test-only: install a fixture snapshot in any state. `stub` can only
    /// produce the two an answered read makes, and what a surface says about
    /// a registry read that failed is exactly what wants pinning.
    #[doc(hidden)]
    pub fn set_state_for_test(&mut self, backends: Loadable<Vec<BackendInfo>>) {
        self.backends = backends;
    }

    /// The Eidola gateways in registry order: the seeded one first.
    pub fn gateways(&self) -> Vec<&BackendInfo> {
        self.list()
            .iter()
            .filter(|b| {
                b.kind == BackendKind::Eidola && b.role != Some(eidola_app_core::EidolaRole::Engine)
            })
            .collect()
    }

    /// The enabled Eidola gateways, in registry order — the ones an account
    /// and a wallet can be shown for.
    pub fn enabled_gateways(&self) -> Vec<&BackendInfo> {
        self.gateways().into_iter().filter(|b| b.enabled).collect()
    }

    /// Whether any Eidola gateway is enabled. Optimistic (`true`) until the
    /// registry has answered, like [`Self::is_enabled`], so launch-time
    /// gating does not flicker.
    pub fn any_gateway_enabled(&self) -> bool {
        if !self.backends.has_value() {
            return true;
        }
        !self.enabled_gateways().is_empty()
    }

    /// The backend list as a slice (empty unless loaded).
    pub fn list(&self) -> &[BackendInfo] {
        self.backends.value().map(|v| v.as_slice()).unwrap_or(&[])
    }

    /// One backend by id, if present in the snapshot.
    pub fn get(&self, id: &str) -> Option<&BackendInfo> {
        self.list().iter().find(|b| b.id == id)
    }

    /// Whether a backend is present and enabled. Defaults to `true` for the
    /// singletons while the snapshot hasn't loaded — the optimistic answer
    /// keeps launch-time gating (onboarding auto-open) from flickering.
    pub fn is_enabled(&self, id: &str) -> bool {
        match self.get(id) {
            Some(b) => b.enabled,
            None => !self.backends.has_value(),
        }
    }

    /// The refusal standing under one control.
    pub fn op_error(&self, op: &BackendOp) -> Option<&AppError> {
        self.op_errors.get(op)
    }

    /// Whether any refusal stands anywhere.
    pub fn has_op_errors(&self) -> bool {
        !self.op_errors.is_empty()
    }

    /// Acknowledge one control's refusal.
    pub fn clear_op_error(&mut self, op: &BackendOp, cx: &mut Context<Self>) {
        if self.op_errors.remove(op).is_some() {
            cx.notify();
        }
    }

    /// Test seam: stand a refusal under one control.
    #[doc(hidden)]
    pub fn set_op_error_for_test(
        &mut self,
        op: BackendOp,
        error: AppError,
        cx: &mut Context<Self>,
    ) {
        self.op_errors.insert(op, error);
        cx.notify();
    }

    /// Whether an add is in flight.
    pub fn add_pending(&self) -> bool {
        self.op_tasks.keys().any(|k| k.starts_with("add:"))
    }

    /// Refresh the snapshot. Fire-and-notify; the store owns the slot.
    ///
    /// **Deferred while a transport write is in flight**: each one emits its
    /// own `Change::Backends`, so a read issued between two of them would land
    /// after the second with the first's value — the choice the reader took
    /// back. The last transport write of a batch issues the read itself.
    pub fn refresh(&mut self, cx: &mut Context<Self>) {
        let Some(core) = self.app_core.clone() else {
            return;
        };
        if !self.transport_tasks.is_empty() {
            return;
        }
        self.backends = std::mem::take(&mut self.backends).to_loading();
        self.task = Some(cx.spawn(async move |this, cx| {
            let result = bridge(core, |c| async move { c.list_backends().await }).await;
            let _ = this.update(cx, |this, cx| {
                this.backends = std::mem::take(&mut this.backends).resolve(result);
                this.task = None;
                cx.notify();
            });
        }));
        cx.notify();
    }

    /// Add an external backend. The bus-driven refresh carries the new row.
    pub fn add(&mut self, new: NewBackend, cx: &mut Context<Self>) {
        let key = format!("add:{}", new.id);
        self.run_op(key, BackendOp::Add, None, cx, move |c| async move {
            c.add_backend(new).await.map(|_| ())
        });
    }

    /// Add a direct engine, and set its token when one was given — one
    /// operation, reported under the add form. The token travels into the
    /// write and nowhere else; a refusal never carries it.
    pub fn add_engine(
        &mut self,
        new: eidola_app_core::NewEngineBackend,
        token: Option<String>,
        cx: &mut Context<Self>,
    ) {
        let key = format!("add:{}", new.id);
        self.run_op(key, BackendOp::Add, None, cx, move |c| async move {
            let id = new.id.clone();
            c.add_engine_backend(new).await?;
            if let Some(token) = token {
                c.set_engine_token(&id, token).await?;
            }
            Ok(())
        });
    }

    /// Bring back a removed backend that still holds an account or a wallet,
    /// as it was. Reported under the add form, the door it is offered from.
    pub fn restore(&mut self, id: String, cx: &mut Context<Self>) {
        let key = format!("add:{id}");
        self.run_op(key, BackendOp::Add, None, cx, move |c| async move {
            c.restore_backend(id).await.map(|_| ())
        });
    }

    /// What a removal of `id` would put out of reach: its account and its
    /// wallet. The caller awaits the answer in its own slot. `None` on a stub.
    pub fn request_holdings(
        &self,
        id: String,
    ) -> Option<oneshot::Receiver<Result<BackendHoldings, AppError>>> {
        let core = self.app_core.clone()?;
        let (tx, rx) = oneshot::channel();
        crate::bridge::spawn(core.clone(), async move {
            let _ = tx.send(core.backend_holdings(id).await);
        });
        Some(rx)
    }

    /// Write `id`'s linked account to a recovery file beside the profile's
    /// config, owner-only; answers where. The caller awaits in its own slot.
    /// `None` on a stub.
    #[cfg(feature = "desktop")]
    pub fn request_export_account(
        &self,
        id: String,
    ) -> Option<oneshot::Receiver<Result<std::path::PathBuf, AppError>>> {
        let core = self.app_core.clone()?;
        let (tx, rx) = oneshot::channel();
        crate::bridge::spawn(core.clone(), async move {
            let _ = tx.send(core.export_account(&id, None).await);
        });
        Some(rx)
    }

    /// Enable/disable a backend (singletons included).
    pub fn set_enabled(&mut self, id: String, enabled: bool, cx: &mut Context<Self>) {
        // Optimistic flip so the toggle answers immediately; the bus-driven
        // refresh reconciles, and a refusal sets it back first.
        let mut undo = None;
        if let Some(list) = self.backends.value_mut()
            && let Some(b) = list.iter_mut().find(|b| b.id == id)
        {
            let was = b.enabled;
            b.enabled = enabled;
            let target = id.clone();
            undo = Some(Undo::Enabled(target, was));
        }
        let key = format!("enable:{id}");
        let op = BackendOp::Enable(id.clone());
        self.run_op(key, op, undo, cx, move |c| async move {
            c.set_backend_enabled(id, enabled).await
        });
    }

    /// Update an external backend's configuration.
    pub fn update_config(&mut self, id: String, update: BackendUpdate, cx: &mut Context<Self>) {
        let key = format!("update:{id}");
        let op = BackendOp::Update(id.clone());
        let written = update.api_key.is_some().then(|| RowWritten(id.clone()));
        self.run_op_announcing(key, op, None, written, cx, move |c| async move {
            c.update_backend(id, update).await
        });
    }

    /// Soft-remove an external backend.
    pub fn remove(&mut self, id: String, cx: &mut Context<Self>) {
        // Optimistic removal from the cached list; the bus refresh confirms,
        // and a refusal puts the row back first.
        let mut undo = None;
        if let Some(list) = self.backends.value_mut()
            && let Some(at) = list.iter().position(|b| b.id == id)
        {
            undo = Some(Undo::Removed(Box::new(list.remove(at))));
        }
        let key = format!("remove:{id}");
        let op = BackendOp::Remove(id.clone());
        self.run_op(key, op, undo, cx, move |c| async move {
            c.remove_backend(id).await
        });
    }

    /// Remove a gateway **keeping what it holds**: the soft removal whose
    /// account and wallet come back if it is added again under the same name.
    /// The explicit door, reached only after the reader has been shown what
    /// stays; reported under the row's Remove like the plain one.
    pub fn remove_keeping_holdings(&mut self, id: String, cx: &mut Context<Self>) {
        let mut undo = None;
        if let Some(list) = self.backends.value_mut()
            && let Some(at) = list.iter().position(|b| b.id == id)
        {
            undo = Some(Undo::Removed(Box::new(list.remove(at))));
        }
        let key = format!("remove:{id}");
        let op = BackendOp::Remove(id.clone());
        self.run_op(key, op, undo, cx, move |c| async move {
            c.remove_backend_keeping_holdings(id).await
        });
    }

    /// The refusal standing under one backend's transport choice.
    pub fn transport_error(&self, id: &str) -> Option<&AppError> {
        self.transport_errors.get(id)
    }

    /// Acknowledge one backend's transport refusal.
    pub fn clear_transport_error(&mut self, id: &str, cx: &mut Context<Self>) {
        if self.transport_errors.remove(id).is_some() {
            cx.notify();
        }
    }

    /// Whether any transport write is still in flight.
    pub fn transport_writing(&self) -> bool {
        !self.transport_tasks.is_empty()
    }

    /// Test seam: stand a transport refusal under one row.
    #[doc(hidden)]
    pub fn set_transport_error_for_test(
        &mut self,
        id: &str,
        error: AppError,
        cx: &mut Context<Self>,
    ) {
        self.transport_errors.insert(id.to_string(), error);
        cx.notify();
    }

    /// Choose what one backend's requests are carried over.
    ///
    /// `follows` is what [`TransportSetting::Default`] resolves to right now —
    /// the profile's default as the caller sees it — so the row's resolution
    /// advances with its setting. A row set to its own transport resolves to
    /// that whatever the default.
    ///
    /// **The edit advances the cached row as the write leaves** and is taken
    /// back, on a refusal, to what the database is known to hold for *this
    /// row's* transport columns — captured once per chain and advanced when a
    /// superseded write in the chain lands accepted (`ProxyStore`'s rule) —
    /// before the resolving read, which can fail and would then keep the
    /// refused choice on screen as `Failed { prior }`.
    pub fn set_transport(
        &mut self,
        id: String,
        setting: TransportSetting,
        follows: BackendTransport,
        cx: &mut Context<Self>,
    ) {
        self.transport_errors.remove(&id);
        let resolved = setting.resolve(&follows);
        if let Some(list) = self.backends.value_mut()
            && let Some(b) = list.iter_mut().find(|b| b.id == id)
        {
            self.transport_restore
                .entry(id.clone())
                .or_insert_with(|| (b.transport.clone(), b.resolved_transport.clone()));
            b.transport = setting.clone();
            b.resolved_transport = resolved.clone();
        }
        let Some(core) = self.app_core.clone() else {
            self.transport_restore.remove(&id);
            cx.notify();
            return;
        };
        // Take over the read: one already travelling would land after this
        // write with a row from before it. A read dropped over nothing leaves
        // `Loading` with no task, which goes back to `NotLoaded`; the
        // batch-end read resolves either.
        self.task = None;
        if matches!(self.backends, Loadable::Loading) {
            self.backends = Loadable::NotLoaded;
        }
        self.next_transport_gen += 1;
        let generation = self.next_transport_gen;
        let previous = self.transport_tasks.remove(&id).map(|(_, task)| task);
        let key = id.clone();
        let edit = (setting.clone(), resolved);
        let task = cx.spawn(async move |this, cx| {
            if let Some(previous) = previous {
                previous.await;
            }
            let write_id = key.clone();
            let result = bridge(core, move |c| async move {
                c.set_backend_transport(write_id, setting).await
            })
            .await;
            let _ = this.update(cx, |this, cx| {
                let current = this.transport_tasks.get(&key).map(|(g, _)| *g) == Some(generation);
                if current {
                    this.transport_tasks.remove(&key);
                }
                this.settle_transport(&key, edit, current, result);
                if current && this.transport_tasks.is_empty() {
                    this.refresh(cx);
                }
                cx.notify();
            });
        });
        self.transport_tasks.insert(id, (generation, task));
        cx.notify();
    }

    /// A transport write's landing: accepted ends the chain's restore point,
    /// refused takes this row's columns back to it and reports under the row,
    /// and a superseded write reports nothing — but, accepted, becomes what a
    /// refused successor restores to.
    fn settle_transport(
        &mut self,
        id: &str,
        edit: (TransportSetting, BackendTransport),
        current: bool,
        result: Result<(), AppError>,
    ) {
        match (current, result) {
            (false, Ok(())) => {
                if let Some(confirmed) = self.transport_restore.get_mut(id) {
                    *confirmed = edit;
                }
            }
            (false, Err(_)) => {}
            (true, Ok(())) => {
                self.transport_restore.remove(id);
            }
            (true, Err(e)) => {
                if let Some((setting, resolved)) = self.transport_restore.remove(id)
                    && let Some(list) = self.backends.value_mut()
                    && let Some(b) = list.iter_mut().find(|b| b.id == id)
                {
                    b.transport = setting;
                    b.resolved_transport = resolved;
                }
                self.transport_errors.insert(id.to_string(), e);
            }
        }
    }

    /// Test seam: make a transport edit leave without a write behind it.
    #[doc(hidden)]
    pub fn begin_transport_edit_for_test(
        &mut self,
        id: &str,
        setting: TransportSetting,
        follows: BackendTransport,
    ) {
        let resolved = setting.resolve(&follows);
        if let Some(list) = self.backends.value_mut()
            && let Some(b) = list.iter_mut().find(|b| b.id == id)
        {
            self.transport_restore
                .entry(id.to_string())
                .or_insert_with(|| (b.transport.clone(), b.resolved_transport.clone()));
            b.transport = setting;
            b.resolved_transport = resolved;
        }
    }

    /// Test seam: land a staged transport write as its completion would.
    #[doc(hidden)]
    pub fn settle_transport_for_test(
        &mut self,
        id: &str,
        setting: TransportSetting,
        follows: BackendTransport,
        current: bool,
        result: Result<(), AppError>,
        cx: &mut Context<Self>,
    ) {
        let resolved = setting.resolve(&follows);
        self.settle_transport(id, (setting, resolved), current, result);
        cx.notify();
    }

    /// Test seam: land a registry read as `refresh` would — the way a
    /// *failed* resolving read is staged.
    #[doc(hidden)]
    pub fn land_read_for_test(
        &mut self,
        result: Result<Vec<BackendInfo>, AppError>,
        cx: &mut Context<Self>,
    ) {
        self.backends = std::mem::take(&mut self.backends).resolve(result);
        cx.notify();
    }

    /// Shared operation shape (mirrors `LocalModelsStore::run_op`): clear
    /// the refusal standing under this operation's control, run the
    /// initiating core call in its keyed slot, and on a refusal file it under
    /// that control. Success needs no local action — the bus-driven refresh
    /// carries the new state. A refusal also takes its own optimistic edit
    /// back (by id, never a snapshot of the list) and then re-reads the
    /// registry: a refused write emits no `Change::Backends`, and a re-read
    /// that failed too would otherwise keep the refused edit on screen as
    /// `Failed { prior }`.
    fn run_op<F, Fut>(
        &mut self,
        key: String,
        op: BackendOp,
        undo: Option<Undo>,
        cx: &mut Context<Self>,
        f: F,
    ) where
        F: FnOnce(Arc<AppCore>) -> Fut + crate::bridge::MaybeSend + 'static,
        Fut: Future<Output = Result<(), AppError>> + crate::bridge::MaybeSend + 'static,
    {
        self.run_op_announcing(key, op, undo, None, cx, f);
    }

    /// [`Self::run_op`], emitting `written` once the write has committed.
    fn run_op_announcing<F, Fut>(
        &mut self,
        key: String,
        op: BackendOp,
        undo: Option<Undo>,
        written: Option<RowWritten>,
        cx: &mut Context<Self>,
        f: F,
    ) where
        F: FnOnce(Arc<AppCore>) -> Fut + crate::bridge::MaybeSend + 'static,
        Fut: Future<Output = Result<(), AppError>> + crate::bridge::MaybeSend + 'static,
    {
        self.op_errors.remove(&op);
        cx.notify();
        let Some(core) = self.app_core.clone() else {
            return;
        };
        let slot_key = key.clone();
        let task = cx.spawn(async move |this, cx| {
            let result = bridge(core, f).await;
            let _ = this.update(cx, |this, cx| {
                match result {
                    Err(e) => {
                        if let Some(undo) = undo {
                            this.take_back(undo);
                        }
                        this.op_errors.insert(op, e);
                        this.refresh(cx);
                    }
                    Ok(()) => {
                        if let Some(written) = written {
                            cx.emit(written);
                        }
                    }
                }
                this.op_tasks.remove(&slot_key);
                cx.notify();
            });
        });
        self.op_tasks.insert(key, task);
    }

    /// Take a refused write's own edit back. A removed row is seated by the
    /// registry's own order (kind, then `created_at`, then id), so the
    /// inverse stores no position.
    fn take_back(&mut self, undo: Undo) {
        let Some(list) = self.backends.value_mut() else {
            return;
        };
        match undo {
            Undo::Enabled(id, was) => {
                if let Some(b) = list.iter_mut().find(|b| b.id == id) {
                    b.enabled = was;
                }
            }
            Undo::Removed(row) => {
                if list.iter().all(|b| b.id != row.id) {
                    let key = registry_order(&row);
                    let at = list
                        .iter()
                        .position(|b| registry_order(b) > key)
                        .unwrap_or(list.len());
                    list.insert(at, *row);
                }
            }
        }
    }

    /// Test seam: a refused Remove landing as its completion would — the row
    /// its optimistic edit took out (staged by the caller through `remove` on
    /// a stub store) put back, and the refusal filed under the row.
    #[doc(hidden)]
    pub fn refuse_remove_for_test(
        &mut self,
        removed: BackendInfo,
        error: AppError,
        cx: &mut Context<Self>,
    ) {
        let op = BackendOp::Remove(removed.id.clone());
        self.take_back(Undo::Removed(Box::new(removed)));
        self.op_errors.insert(op, error);
        cx.notify();
    }
}

/// What a refused registry write puts back.
enum Undo {
    /// A backend's enabled flag, as it was.
    Enabled(String, bool),
    /// A removed backend's row.
    Removed(Box<BackendInfo>),
}

/// `list_backends`' order: the Eidola service, then the local backend, then
/// every other by when it was added.
fn registry_order(b: &BackendInfo) -> (u8, i64, String) {
    let rank = match b.kind {
        eidola_app_core::BackendKind::Eidola => 0,
        eidola_app_core::BackendKind::Local => 1,
        _ => 2,
    };
    (rank, b.created_at, b.id.clone())
}
