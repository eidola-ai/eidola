//! `LocalModelsStore` — the local-inference domain: the added models (and
//! the downloads and adds that are becoming one), running llama.cpp engines,
//! the resolved engine binary, and the models detection found on this
//! machine.
//! Refreshed at launch and on every `Change::LocalModels` (download
//! progress, engine lifecycle transitions — app-core emits them all).
//!
//! Operations (download/cancel/delete/load/unload/add/forget/accept) write
//! through app-core;
//! the work itself is **core-owned** (transfer tasks and engine supervisors
//! live on the core tokio runtime, surviving any window), so the store's
//! per-operation task slots hold only the thin *initiating* call. Results
//! land via the bus → `refresh`; a refused initiation stands as the typed
//! error under the control that made it ([`LocalOp`]), worded at render
//! (honest states — a button must never silently do nothing).

use std::collections::HashMap;
use std::sync::Arc;

use eidola_app_core::error::AppError;
use eidola_app_core::{
    AppCore, DetectedLocalModel, LocalModelInfo, LocalModelSpec, LocalModelStatus, LocalModelsState,
};
use gpui::Context;
#[cfg(feature = "desktop")]
use gpui::Task;

#[cfg(feature = "desktop")]
use crate::bridge::bridge;
use crate::loadable::Loadable;

/// The control a refused operation is reported under. A row's verbs are one
/// control (the row), so a refusal stands beneath the row it was about and a
/// new verb on that row clears it; each other surface is its own.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum LocalOp {
    /// A verb on one model row (load, unload, pin, verify, forget, accept,
    /// delete, cancel, dismiss), by the row's id.
    Model(String),
    /// A download, by its transfer identity ([`LocalModelsStore::download_key`]).
    Download(String),
    /// Adding one detected model, by its spec ([`LocalModelsStore::add_key`]).
    Add(String),
    /// Adding or removing a folder detection looks in.
    Folders,
}

pub struct LocalModelsStore {
    #[cfg(feature = "desktop")]
    app_core: Option<Arc<AppCore>>,
    state: Loadable<LocalModelsState>,
    /// Supersede slot for the snapshot refresh.
    #[cfg(feature = "desktop")]
    task: Option<Task<()>>,
    /// What detection found on this machine, read when the reader asks
    /// (detection is on demand, never in the background).
    detected: Loadable<Vec<DetectedLocalModel>>,
    /// Supersede slot for the detection read.
    #[cfg(feature = "desktop")]
    scan_task: Option<Task<()>>,
    /// Keyed per-model operation slots (download/cancel/delete/load/unload
    /// initiations) — independent per model id, replace-cancels per key.
    #[cfg(feature = "desktop")]
    op_tasks: HashMap<String, Task<()>>,
    /// Accepted downloads whose slot stays occupied until a snapshot read at
    /// or after the acceptance lands: slot key → the generation of the read
    /// issued for it.
    #[cfg(feature = "desktop")]
    awaiting_read: HashMap<String, u64>,
    /// The generation of the most recently issued snapshot read.
    #[cfg(feature = "desktop")]
    read_generation: u64,
    /// Refusals, typed, keyed by the control that made them. An operation's
    /// opening clears only its own key's.
    op_errors: HashMap<LocalOp, AppError>,
}

impl LocalModelsStore {
    pub fn new(app_core: Option<Arc<AppCore>>) -> Self {
        #[cfg(not(feature = "desktop"))]
        let _ = app_core;
        Self {
            #[cfg(feature = "desktop")]
            app_core,
            state: Loadable::NotLoaded,
            #[cfg(feature = "desktop")]
            task: None,
            detected: Loadable::NotLoaded,
            #[cfg(feature = "desktop")]
            scan_task: None,
            #[cfg(feature = "desktop")]
            op_tasks: HashMap::new(),
            #[cfg(feature = "desktop")]
            awaiting_read: HashMap::new(),
            #[cfg(feature = "desktop")]
            read_generation: 0,
            op_errors: HashMap::new(),
        }
    }

    /// This host has no local engine service. The shared model picker sees
    /// its empty local projection alongside the remote catalogs.
    #[cfg(not(feature = "desktop"))]
    pub fn refresh(&mut self, _cx: &mut Context<Self>) {}

    /// A stub store with a fixture snapshot (tests).
    pub fn stub(state: Option<LocalModelsState>) -> Self {
        Self {
            #[cfg(feature = "desktop")]
            app_core: None,
            state: match state {
                Some(s) => Loadable::loaded(s),
                None => Loadable::NotLoaded,
            },
            #[cfg(feature = "desktop")]
            task: None,
            detected: Loadable::NotLoaded,
            #[cfg(feature = "desktop")]
            scan_task: None,
            #[cfg(feature = "desktop")]
            op_tasks: HashMap::new(),
            #[cfg(feature = "desktop")]
            awaiting_read: HashMap::new(),
            #[cfg(feature = "desktop")]
            read_generation: 0,
            op_errors: HashMap::new(),
        }
    }

    /// Test seam: seat a snapshot on a **backend-backed** store, so a test can
    /// put a row on screen and still exercise the real op slots. (A stub store
    /// takes its fixture through `LocalModelsStore::stub`, but that one starts
    /// no tasks, which is exactly what a pending-operation test needs.)
    #[doc(hidden)]
    pub fn set_state_for_test(&mut self, state: LocalModelsState) {
        self.state = Loadable::loaded(state);
    }

    /// The current snapshot.
    pub fn state(&self) -> &Loadable<LocalModelsState> {
        &self.state
    }

    /// The local model list (empty unless loaded).
    pub fn models(&self) -> &[LocalModelInfo] {
        self.state
            .value()
            .map(|s| s.models.as_slice())
            .unwrap_or(&[])
    }

    /// Models currently loaded (ready to serve) in the managed local store.
    pub fn loaded_models(&self) -> Vec<LocalModelInfo> {
        self.models()
            .iter()
            .filter(|m| matches!(m.status, LocalModelStatus::Loaded { .. }))
            .cloned()
            .collect()
    }

    /// The *selectable* local models — the added ones whose file is present
    /// and whose hash stands (loaded, warming, or not-yet-loaded; a request
    /// loads on demand). The "On this device" group of the model picker.
    ///
    /// `LocalModelInfo::selectable` is the whole test, app-core's own: a row
    /// is not always an added model with its file. One still downloading has
    /// only a `.part`, a failed download leaves a row carrying nothing but
    /// its error, and a changed model waits for its new hash to be accepted
    /// — picking any of them could only fail at load time. They stay in
    /// [`Self::models`], where Settings shows the progress, the error or the
    /// change.
    pub fn selectable_models(&self) -> Vec<LocalModelInfo> {
        self.models()
            .iter()
            .filter(|m| m.selectable())
            .cloned()
            .collect()
    }

    /// What detection last found on this machine.
    pub fn detected(&self) -> &Loadable<Vec<DetectedLocalModel>> {
        &self.detected
    }

    /// Look for models on this machine (Ollama, LM Studio, the Hugging Face
    /// cache, llama.cpp's cache, the models directory, the added folders).
    /// Fire-and-notify; the store owns the slot.
    #[cfg(feature = "desktop")]
    pub fn scan(&mut self, cx: &mut Context<Self>) {
        let Some(core) = self.app_core.clone() else {
            return;
        };
        self.detected = std::mem::take(&mut self.detected).to_loading();
        self.scan_task = Some(cx.spawn(async move |this, cx| {
            let result = bridge(core, |c| async move { c.detect_local_models().await }).await;
            let _ = this.update(cx, |this, cx| {
                this.detected = std::mem::take(&mut this.detected).resolve(result);
                this.scan_task = None;
                cx.notify();
            });
        }));
        cx.notify();
    }

    /// The resolved `llama-server` path, if one was found.
    pub fn engine_path(&self) -> Option<String> {
        self.state.value().and_then(|s| s.engine_path.clone())
    }

    /// The refusal standing under one control.
    pub fn op_error(&self, op: &LocalOp) -> Option<&AppError> {
        self.op_errors.get(op)
    }

    /// The transfers whose download was refused, by transfer identity.
    #[cfg(feature = "desktop")]
    pub fn download_refusals(&self) -> Vec<String> {
        let mut keys: Vec<String> = self
            .op_errors
            .keys()
            .filter_map(|op| match op {
                LocalOp::Download(key) => Some(key.clone()),
                _ => None,
            })
            .collect();
        keys.sort();
        keys
    }

    /// Whether any refusal stands anywhere.
    #[cfg(feature = "desktop")]
    pub fn has_op_errors(&self) -> bool {
        !self.op_errors.is_empty()
    }

    /// Acknowledge one control's refusal.
    #[cfg(feature = "desktop")]
    pub fn clear_op_error(&mut self, op: &LocalOp, cx: &mut Context<Self>) {
        if self.op_errors.remove(op).is_some() {
            cx.notify();
        }
    }

    /// Test seam: stand a refusal under one control.
    #[doc(hidden)]
    #[cfg(feature = "desktop")]
    pub fn set_op_error_for_test(&mut self, op: LocalOp, error: AppError, cx: &mut Context<Self>) {
        self.op_errors.insert(op, error);
        cx.notify();
    }

    /// Test seam: seat what detection found (a stub store's scan starts
    /// nothing, so a scene puts the result there itself).
    #[doc(hidden)]
    pub fn set_detected_for_test(&mut self, detected: Loadable<Vec<DetectedLocalModel>>) {
        self.detected = detected;
    }

    /// Refresh the snapshot. Fire-and-notify; the store owns the slot.
    ///
    /// The only writer of the cell outside the test seams, and ordered by its
    /// supersede slot: issuing a read drops the one in flight, so the read that
    /// lands is always the newest issued. Each read carries a generation, and
    /// a successful landing releases the download slots waiting on a read no
    /// older than it (see [`Self::download`]).
    #[cfg(feature = "desktop")]
    pub fn refresh(&mut self, cx: &mut Context<Self>) {
        let Some(core) = self.app_core.clone() else {
            return;
        };
        self.read_generation += 1;
        let generation = self.read_generation;
        self.state = std::mem::take(&mut self.state).to_loading();
        self.task = Some(cx.spawn(async move |this, cx| {
            let result = bridge(core, |c| async move { c.local_models_state().await }).await;
            let _ = this.update(cx, |this, cx| {
                let read = result.is_ok();
                this.state = std::mem::take(&mut this.state).resolve(result);
                this.task = None;
                if read {
                    let released: Vec<String> = this
                        .awaiting_read
                        .iter()
                        .filter(|(_, waits_on)| **waits_on <= generation)
                        .map(|(key, _)| key.clone())
                        .collect();
                    for key in released {
                        this.awaiting_read.remove(&key);
                        this.op_tasks.remove(&key);
                    }
                }
                cx.notify();
            });
        }));
        cx.notify();
    }

    /// Whether this URL's download is **being started** right now — the keyed
    /// op slot, which is what "in flight" means here (STATE.md: no shared busy
    /// flags; in-flight is the presence of the task).
    ///
    /// It covers the initiating call and, once app-core has accepted the
    /// transfer, the read that shows it: the snapshot's own row carries it from
    /// there on (`Downloading`, with Cancel), and the slot clears in the update
    /// that installs that snapshot, so no frame sees neither (see
    /// [`Self::download`]).
    #[cfg(feature = "desktop")]
    pub fn download_pending(&self, url: &str) -> bool {
        self.op_tasks.contains_key(&Self::download_key(url))
    }

    /// The pending slot's key for a download URL.
    ///
    /// **It is the identity app-core deduplicates on, never the spelling a
    /// door happened to hold** — `resolve_model_download` maps every
    /// equivalent spelling of one model (a Hugging Face `/blob/` page and its
    /// `/resolve/` object, a `?download=true` suffix, any two URLs naming the
    /// same file) onto the one slug app-core keys its transfer map by. The two
    /// **must** agree: a key that separates what app-core joins lets a second
    /// door miss the pending lookup, reach app-core, and publish its
    /// "already downloading" refusal over the transfer that is working —
    /// exactly the race [`Self::download`]'s non-reentrancy exists to prevent.
    /// Every read and write of the slot goes through here, so there is one
    /// derivation and no place for a raw URL to slip back in.
    ///
    /// A URL app-core would reject (not a `.gguf`, not http) has no transfer
    /// identity to key on, so the trimmed text stands in — enough to make a
    /// repeat of that very paste a no-op while the first is being refused, and
    /// the refusal is what the reader wants either way. The `?` prefix cannot
    /// collide with a slug, whose characters app-core restricts.
    pub fn download_key(url: &str) -> String {
        match eidola_app_core::resolve_model_download(url) {
            Ok(target) => format!("download:{}", target.slug),
            Err(_) => format!("download:?{}", url.trim()),
        }
    }

    /// What a transfer identity names, for a reader: the model's slug for a
    /// URL app-core resolves, the pasted text for one it does not. Two keys
    /// are two transfers, so two subjects are two things a reader can tell
    /// apart.
    #[cfg(feature = "desktop")]
    pub fn download_subject(key: &str) -> &str {
        let rest = key.strip_prefix("download:").unwrap_or(key);
        rest.strip_prefix('?').unwrap_or(rest)
    }

    /// Start a model download (a pasted URL, or a failed row's Retry). The transfer
    /// itself is core-owned; progress arrives via `Change::LocalModels`.
    ///
    /// **Not re-entrant for a transfer that is already being started**
    /// ([`Self::download_key`] decides what "the same transfer" means, and
    /// answers as app-core does). Several surfaces open onto this one
    /// operation — a failed row's Retry and the paste-a-URL row — and they
    /// all ask for the *same* thing, so a second
    /// call is one request twice rather than a newer intent. [`Self::run_op`]'s keep-newest
    /// supersede is the wrong shape for that: the second `op_tasks.insert`
    /// drops the first continuation while the core call it issued runs on, and
    /// app-core then refuses the duplicate ("already downloading") — a failure
    /// published over a transfer that is working, and a slot that clears while
    /// the real transfer is still being started.
    ///
    /// Re-entry is therefore a **no-op**, which is the shape this codebase
    /// already takes wherever an operation has exactly one meaning
    /// (`UpdateStore::check_now`'s `checking` flag; `Space`'s exclusive
    /// `post_runner`). The chained last-wins of the keyed *edit* slots
    /// (`AgentsStore`, `ParticipantsStore`) is for the opposite case — there a
    /// successor carries a newer value that must win, and here there is no
    /// newer value to carry.
    ///
    /// **The slot hands over to the snapshot without a gap.** Once it clears,
    /// the snapshot's own `Downloading` row (with Cancel) is what stands in the
    /// way of a second press — so the slot clears only in the update that
    /// installs a snapshot read after app-core accepted the transfer. The
    /// initiating call's answer is not that moment: the read a
    /// `Change::LocalModels` drives is a second round trip behind it, and the
    /// frames between would paint the failed row's Retry as a live control over a transfer app-core is already running
    /// — a press there publishing "already downloading" over it. So an accepted
    /// download keeps its slot, issues [`Self::refresh`] and records that
    /// read's generation in `awaiting_read`; the refresh that lands clears
    /// every slot waiting on a read issued no later than itself.
    ///
    /// **Every snapshot the cell installs comes through `refresh`**, never from
    /// an operation, because `refresh` is the one ordering there is: a newer
    /// read replaces the older one's task, so an older read never lands at all,
    /// let alone over a newer one. An operation carrying its own snapshot would
    /// be a second, unordered writer — two downloads started together could
    /// each land a whole list, the earlier-sampled one last, taking away the
    /// other's accepted row after its slot had cleared.
    ///
    /// A refused download leaves the cell alone and clears its slot: app-core
    /// wrote nothing, so there is nothing for a read to show. A read that fails
    /// clears nothing — the slot waits for the next read that succeeds (every
    /// change to the transfer emits a `Change::LocalModels`, which issues one),
    /// so it never clears over a snapshot that predates the acceptance.
    #[cfg(feature = "desktop")]
    pub fn download(&mut self, url: String, cx: &mut Context<Self>) {
        if self.download_pending(&url) {
            return;
        }
        let key = Self::download_key(&url);
        self.op_errors.remove(&LocalOp::Download(key.clone()));
        let Some(core) = self.app_core.clone() else {
            cx.notify();
            return;
        };
        let slot_key = key.clone();
        let task = cx.spawn(async move |this, cx| {
            let result = bridge(
                core,
                move |c| async move { c.download_local_model(url).await },
            )
            .await;
            let _ = this.update(cx, |this, cx| {
                match result {
                    Err(e) => {
                        this.op_errors
                            .insert(LocalOp::Download(slot_key.clone()), e);
                        this.op_tasks.remove(&slot_key);
                    }
                    Ok(_) => {
                        this.refresh(cx);
                        this.awaiting_read.insert(slot_key, this.read_generation);
                    }
                }
                cx.notify();
            });
        });
        // Occupied before the notify, for `run_op`'s reason.
        self.op_tasks.insert(key, task);
        cx.notify();
    }

    /// Cancel an in-flight download.
    #[cfg(feature = "desktop")]
    pub fn cancel_download(&mut self, id: String, cx: &mut Context<Self>) {
        let key = format!("cancel:{id}");
        self.run_op(key, LocalOp::Model(id.clone()), cx, move |c| async move {
            c.cancel_local_model_download(id).await
        });
    }

    /// Delete a model Eidola keeps (a download, or a file in its models
    /// directory): its file and its row.
    #[cfg(feature = "desktop")]
    pub fn delete(&mut self, id: String, cx: &mut Context<Self>) {
        let key = format!("delete:{id}");
        let op = LocalOp::Model(id.clone());
        self.run_op(key, op, cx, move |c| async move {
            c.delete_local_model(id).await
        });
    }

    /// Forget a standing download/load failure. Clears the report, nothing
    /// else — where the failure is all that is left of a download, the row it
    /// synthesizes goes with it.
    #[cfg(feature = "desktop")]
    pub fn dismiss_failure(&mut self, id: String, cx: &mut Context<Self>) {
        let key = format!("dismiss:{id}");
        let op = LocalOp::Model(id.clone());
        self.run_op(key, op, cx, move |c| async move {
            c.dismiss_local_model_failure(id).await
        });
    }

    /// Load a model (spawns its engine; resolves when ready or failed).
    /// Intermediate `Loading` state arrives via the bus.
    #[cfg(feature = "desktop")]
    pub fn load(&mut self, id: String, cx: &mut Context<Self>) {
        let key = format!("load:{id}");
        let op = LocalOp::Model(id.clone());
        self.run_op(
            key,
            op,
            cx,
            move |c| async move { c.load_local_model(id).await },
        );
    }

    /// Unload a model, stopping its engine.
    #[cfg(feature = "desktop")]
    pub fn unload(&mut self, id: String, cx: &mut Context<Self>) {
        let key = format!("unload:{id}");
        let op = LocalOp::Model(id.clone());
        self.run_op(key, op, cx, move |c| async move {
            c.unload_local_model(id).await
        });
    }

    /// Whether this detected model is being added right now.
    #[cfg(feature = "desktop")]
    pub fn add_pending(&self, spec: &LocalModelSpec) -> bool {
        self.op_tasks.contains_key(&Self::add_key(spec))
    }

    /// The whole spec, root included: what a row is unique by.
    pub fn add_key(spec: &LocalModelSpec) -> String {
        format!("add:{spec:?}")
    }

    /// Add a detected model: its file is hashed and its row written (progress
    /// on the bus). A finished add re-reads what detection found, so the row
    /// says it is added.
    #[cfg(feature = "desktop")]
    pub fn add(&mut self, spec: LocalModelSpec, cx: &mut Context<Self>) {
        if self.add_pending(&spec) {
            return;
        }
        let key = Self::add_key(&spec);
        let op = LocalOp::Add(key.clone());
        self.op_errors.remove(&op);
        let Some(core) = self.app_core.clone() else {
            cx.notify();
            return;
        };
        let slot_key = key.clone();
        let task = cx.spawn(async move |this, cx| {
            let result = bridge(core, move |c| async move { c.add_local_model(spec).await }).await;
            let _ = this.update(cx, |this, cx| {
                if let Err(e) = result {
                    this.op_errors.insert(op, e);
                }
                this.op_tasks.remove(&slot_key);
                if this.detected.value().is_some() {
                    this.scan(cx);
                }
                cx.notify();
            });
        });
        self.op_tasks.insert(key, task);
        cx.notify();
    }

    /// Forget an added model; its file stays where it is.
    #[cfg(feature = "desktop")]
    pub fn forget(&mut self, id: String, cx: &mut Context<Self>) {
        let key = format!("forget:{id}");
        let op = LocalOp::Model(id.clone());
        self.run_op(key, op, cx, move |c| async move {
            c.forget_local_model(id).await
        });
    }

    /// Accept a changed model's new file.
    #[cfg(feature = "desktop")]
    pub fn accept_change(&mut self, id: String, cx: &mut Context<Self>) {
        let key = format!("accept:{id}");
        let op = LocalOp::Model(id.clone());
        self.run_op(key, op, cx, move |c| async move {
            c.accept_local_model_change(id).await
        });
    }

    /// Rehash an added model's file whatever its stat says; another hash
    /// marks it changed. Progress arrives as `Hashing` on the bus.
    #[cfg(feature = "desktop")]
    pub fn verify(&mut self, id: String, cx: &mut Context<Self>) {
        let key = format!("verify:{id}");
        let op = LocalOp::Model(id.clone());
        self.run_op(key, op, cx, move |c| async move {
            c.verify_local_model(id).await
        });
    }

    /// Add a folder detection looks in. A detection already shown is read
    /// again once the folder is recorded, so its models appear.
    #[cfg(feature = "desktop")]
    pub fn add_folder(&mut self, path: String, cx: &mut Context<Self>) {
        let key = format!("folder-add:{path}");
        self.run_folder_op(key, cx, move |c| async move {
            c.add_local_model_folder(path).await
        });
    }

    /// Stop looking in a folder; models added from it stay added.
    #[cfg(feature = "desktop")]
    pub fn remove_folder(&mut self, path: String, cx: &mut Context<Self>) {
        let key = format!("folder-remove:{path}");
        self.run_folder_op(key, cx, move |c| async move {
            c.remove_local_model_folder(path).await
        });
    }

    /// Whether a folder write is in flight.
    #[cfg(feature = "desktop")]
    pub fn folder_op_pending(&self) -> bool {
        self.op_tasks.keys().any(|k| k.starts_with("folder-"))
    }

    /// A folder write, and — accepted, with detection already on screen — a
    /// fresh detection, since what it finds is a function of the folders.
    #[cfg(feature = "desktop")]
    fn run_folder_op<F, Fut>(&mut self, key: String, cx: &mut Context<Self>, f: F)
    where
        F: FnOnce(Arc<AppCore>) -> Fut + crate::bridge::MaybeSend + 'static,
        Fut: Future<Output = Result<(), AppError>> + crate::bridge::MaybeSend + 'static,
    {
        self.op_errors.remove(&LocalOp::Folders);
        let Some(core) = self.app_core.clone() else {
            cx.notify();
            return;
        };
        let slot_key = key.clone();
        let task = cx.spawn(async move |this, cx| {
            let result = bridge(core, f).await;
            let _ = this.update(cx, |this, cx| {
                let accepted = result.is_ok();
                if let Err(e) = result {
                    this.op_errors.insert(LocalOp::Folders, e);
                }
                this.op_tasks.remove(&slot_key);
                if accepted && this.detected.value().is_some() {
                    this.scan(cx);
                }
                cx.notify();
            });
        });
        self.op_tasks.insert(key, task);
        cx.notify();
    }

    /// Pin/unpin a loaded model's engine (protection from automatic LRU
    /// unloading; manual unload still applies).
    #[cfg(feature = "desktop")]
    pub fn set_pinned(&mut self, id: String, pinned: bool, cx: &mut Context<Self>) {
        let key = format!("pin:{id}");
        let op = LocalOp::Model(id.clone());
        self.run_op(key, op, cx, move |c| async move {
            c.set_local_model_pinned(id, pinned).await
        });
    }

    /// Shared operation shape: clear the refusal standing under this
    /// operation's control, run the initiating core call in its keyed slot,
    /// and file a refusal under that control. Success needs no local action
    /// — the bus-driven refresh carries the new state.
    ///
    /// **Notify after the slot is occupied**, not before. A paint that runs
    /// off the notify must see `download_pending` (and its siblings) as true,
    /// or a failed row's Retry is still in the tree for a second press.
    #[cfg(feature = "desktop")]
    fn run_op<F, Fut>(&mut self, key: String, op: LocalOp, cx: &mut Context<Self>, f: F)
    where
        F: FnOnce(Arc<AppCore>) -> Fut + crate::bridge::MaybeSend + 'static,
        Fut: Future<Output = Result<(), AppError>> + crate::bridge::MaybeSend + 'static,
    {
        self.op_errors.remove(&op);
        let Some(core) = self.app_core.clone() else {
            cx.notify();
            return;
        };
        let slot_key = key.clone();
        let task = cx.spawn(async move |this, cx| {
            let result = bridge(core, f).await;
            let _ = this.update(cx, |this, cx| {
                if let Err(e) = result {
                    this.op_errors.insert(op, e);
                }
                this.op_tasks.remove(&slot_key);
                cx.notify();
            });
        });
        self.op_tasks.insert(key, task);
        cx.notify();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Two detected models alike but for their root (one name in two
    /// folders) are two adds, each with its own slot.
    #[test]
    fn an_add_is_keyed_by_its_whole_spec() {
        let spec = |root: &str| LocalModelSpec {
            source: eidola_app_core::LocalModelSource::Folder,
            root: Some(root.into()),
            locator: "model.gguf".into(),
        };
        assert_ne!(
            LocalModelsStore::add_key(&spec("/a")),
            LocalModelsStore::add_key(&spec("/b"))
        );
    }
}
