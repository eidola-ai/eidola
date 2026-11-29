//! `BackendsStore` — the backend registry: which inference destinations are
//! configured (the eidola and local singletons plus user-added
//! OpenAI-compatible / llama.cpp servers), refreshed at launch and on every
//! `Change::Backends`.
//!
//! Operations (add/enable/update/remove) write through app-core; results
//! land via the bus → `refresh`. A failed initiation surfaces in
//! `op_error` (honest states — a button must never silently do nothing).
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
    AppCore, BackendInfo, BackendTransport, BackendUpdate, NewBackend, TransportSetting,
};
use gpui::{Context, Task};

use crate::bridge::bridge;
use crate::loadable::Loadable;

pub struct BackendsStore {
    app_core: Option<Arc<AppCore>>,
    backends: Loadable<Vec<BackendInfo>>,
    /// Supersede slot for the snapshot refresh.
    task: Option<Task<()>>,
    /// Keyed per-operation slots — independent per backend id,
    /// replace-cancels per key.
    op_tasks: HashMap<String, Task<()>>,
    /// The most recent failed operation's message. Cleared when any new
    /// operation begins.
    op_error: Option<String>,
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
            op_error: None,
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
            op_error: None,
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

    /// The last failed operation's message, until the next operation.
    pub fn op_error(&self) -> Option<&str> {
        self.op_error.as_deref()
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
        self.run_op(key, cx, move |c| async move {
            c.add_backend(new).await.map(|_| ())
        });
    }

    /// Enable/disable a backend (singletons included).
    pub fn set_enabled(&mut self, id: String, enabled: bool, cx: &mut Context<Self>) {
        // Optimistic flip so the toggle answers immediately; the bus-driven
        // refresh reconciles.
        if let Some(list) = self.backends.value_mut()
            && let Some(b) = list.iter_mut().find(|b| b.id == id)
        {
            b.enabled = enabled;
        }
        let key = format!("enable:{id}");
        self.run_op(key, cx, move |c| async move {
            c.set_backend_enabled(id, enabled).await
        });
    }

    /// Update an external backend's configuration.
    pub fn update_config(&mut self, id: String, update: BackendUpdate, cx: &mut Context<Self>) {
        let key = format!("update:{id}");
        self.run_op(key, cx, move |c| async move {
            c.update_backend(id, update).await
        });
    }

    /// Flip a `llamacpp` backend's request-triggered auto-start. Optimistic
    /// like `set_enabled`, so the toggle answers immediately; the bus-driven
    /// refresh reconciles.
    pub fn set_auto_start(&mut self, id: String, auto_start: bool, cx: &mut Context<Self>) {
        if let Some(list) = self.backends.value_mut()
            && let Some(b) = list.iter_mut().find(|b| b.id == id)
        {
            b.auto_start = auto_start;
        }
        let key = format!("autostart:{id}");
        let update = BackendUpdate {
            auto_start: Some(auto_start),
            ..Default::default()
        };
        self.run_op(key, cx, move |c| async move {
            c.update_backend(id, update).await
        });
    }

    /// Soft-remove an external backend.
    pub fn remove(&mut self, id: String, cx: &mut Context<Self>) {
        // Optimistic removal from the cached list; the bus refresh confirms.
        if let Some(list) = self.backends.value_mut() {
            list.retain(|b| b.id != id);
        }
        let key = format!("remove:{id}");
        self.run_op(key, cx, move |c| async move { c.remove_backend(id).await });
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
    /// the standing error, run the initiating core call in this operation's
    /// keyed slot, and surface a failure in `op_error`. Success needs no
    /// local action — the bus-driven refresh carries the new state. Failure
    /// additionally re-fetches the registry: a failed write emits no
    /// `Change::Backends`, so any optimistic edit (enable/auto-start flip,
    /// removal) would otherwise keep showing durably-false state.
    fn run_op<F, Fut>(&mut self, key: String, cx: &mut Context<Self>, f: F)
    where
        F: FnOnce(Arc<AppCore>) -> Fut + Send + 'static,
        Fut: Future<Output = Result<(), eidola_app_core::error::AppError>> + Send + 'static,
    {
        self.op_error = None;
        cx.notify();
        let Some(core) = self.app_core.clone() else {
            return;
        };
        let slot_key = key.clone();
        let task = cx.spawn(async move |this, cx| {
            let result = bridge(core, f).await;
            let _ = this.update(cx, |this, cx| {
                if let Err(e) = result {
                    this.op_error = Some(e.to_string());
                    this.refresh(cx);
                }
                this.op_tasks.remove(&slot_key);
                cx.notify();
            });
        });
        self.op_tasks.insert(key, task);
    }
}
