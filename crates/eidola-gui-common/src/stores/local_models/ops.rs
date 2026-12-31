//! What only a host that runs engines can do: read the local-inference state
//! from app-core, and change it. A host without them ([`super`]) has the store's
//! projection, which stays empty.

use std::collections::HashMap;
use std::sync::Arc;

use eidola_app_core::error::AppError;
use eidola_app_core::{AppCore, LocalModelSpec};
use gpui::{Context, Task};

use super::{LocalModelsStore, LocalOp};
use crate::bridge::bridge;

/// The work in flight, and the core it runs on (`None` on a stub).
#[derive(Default)]
pub(super) struct Ops {
    app_core: Option<Arc<AppCore>>,
    /// Supersede slot for the snapshot refresh.
    task: Option<Task<()>>,
    /// Supersede slot for the detection read.
    scan_task: Option<Task<()>>,
    /// Keyed per-model operation slots (download/cancel/delete/load/unload
    /// initiations) — independent per model id, replace-cancels per key.
    op_tasks: HashMap<String, Task<()>>,
    /// Accepted downloads whose slot stays occupied until a snapshot read at
    /// or after the acceptance lands: slot key → the generation of the read
    /// issued for it.
    awaiting_read: HashMap<String, u64>,
    /// The generation of the most recently issued snapshot read.
    read_generation: u64,
}

impl Ops {
    pub(super) fn new(app_core: Option<Arc<AppCore>>) -> Self {
        Self {
            app_core,
            ..Default::default()
        }
    }
}

impl LocalModelsStore {
    /// Look for models on this machine (Ollama, LM Studio, the Hugging Face
    /// cache, llama.cpp's cache, the models directory, the added folders).
    /// Fire-and-notify; the store owns the slot.
    pub fn scan(&mut self, cx: &mut Context<Self>) {
        let Some(core) = self.ops.app_core.clone() else {
            return;
        };
        self.detected = std::mem::take(&mut self.detected).to_loading();
        self.ops.scan_task = Some(cx.spawn(async move |this, cx| {
            let result = bridge(core, |c| async move { c.detect_local_models().await }).await;
            let _ = this.update(cx, |this, cx| {
                this.detected = std::mem::take(&mut this.detected).resolve(result);
                this.ops.scan_task = None;
                cx.notify();
            });
        }));
        cx.notify();
    }

    /// The transfers whose download was refused, by transfer identity.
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
    pub fn has_op_errors(&self) -> bool {
        !self.op_errors.is_empty()
    }

    /// Acknowledge one control's refusal.
    pub fn clear_op_error(&mut self, op: &LocalOp, cx: &mut Context<Self>) {
        if self.op_errors.remove(op).is_some() {
            cx.notify();
        }
    }

    /// Test seam: stand a refusal under one control.
    #[doc(hidden)]
    pub fn set_op_error_for_test(&mut self, op: LocalOp, error: AppError, cx: &mut Context<Self>) {
        self.op_errors.insert(op, error);
        cx.notify();
    }

    /// Refresh the snapshot. Fire-and-notify; the store owns the slot.
    ///
    /// The only writer of the cell outside the test seams, and ordered by its
    /// supersede slot: issuing a read drops the one in flight, so the read that
    /// lands is always the newest issued. Each read carries a generation, and
    /// a successful landing releases the download slots waiting on a read no
    /// older than it (see [`Self::download`]).
    pub fn refresh(&mut self, cx: &mut Context<Self>) {
        let Some(core) = self.ops.app_core.clone() else {
            return;
        };
        self.ops.read_generation += 1;
        let generation = self.ops.read_generation;
        self.state = std::mem::take(&mut self.state).to_loading();
        self.ops.task = Some(cx.spawn(async move |this, cx| {
            let result = bridge(core, |c| async move { c.local_models_state().await }).await;
            let _ = this.update(cx, |this, cx| {
                let read = result.is_ok();
                this.state = std::mem::take(&mut this.state).resolve(result);
                this.ops.task = None;
                if read {
                    let released: Vec<String> = this
                        .ops
                        .awaiting_read
                        .iter()
                        .filter(|(_, waits_on)| **waits_on <= generation)
                        .map(|(key, _)| key.clone())
                        .collect();
                    for key in released {
                        this.ops.awaiting_read.remove(&key);
                        this.ops.op_tasks.remove(&key);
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
    pub fn download_pending(&self, url: &str) -> bool {
        self.ops.op_tasks.contains_key(&Self::download_key(url))
    }

    /// What a transfer identity names, for a reader: the model's slug for a
    /// URL app-core resolves, the pasted text for one it does not. Two keys
    /// are two transfers, so two subjects are two things a reader can tell
    /// apart.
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
    pub fn download(&mut self, url: String, cx: &mut Context<Self>) {
        if self.download_pending(&url) {
            return;
        }
        let key = Self::download_key(&url);
        self.op_errors.remove(&LocalOp::Download(key.clone()));
        let Some(core) = self.ops.app_core.clone() else {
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
                        this.ops.op_tasks.remove(&slot_key);
                    }
                    Ok(_) => {
                        this.refresh(cx);
                        this.ops
                            .awaiting_read
                            .insert(slot_key, this.ops.read_generation);
                    }
                }
                cx.notify();
            });
        });
        // Occupied before the notify, for `run_op`'s reason.
        self.ops.op_tasks.insert(key, task);
        cx.notify();
    }

    /// Cancel an in-flight download.
    pub fn cancel_download(&mut self, id: String, cx: &mut Context<Self>) {
        let key = format!("cancel:{id}");
        self.run_op(key, LocalOp::Model(id.clone()), cx, move |c| async move {
            c.cancel_local_model_download(id).await
        });
    }

    /// Delete a model Eidola keeps (a download, or a file in its models
    /// directory): its file and its row.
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
    pub fn dismiss_failure(&mut self, id: String, cx: &mut Context<Self>) {
        let key = format!("dismiss:{id}");
        let op = LocalOp::Model(id.clone());
        self.run_op(key, op, cx, move |c| async move {
            c.dismiss_local_model_failure(id).await
        });
    }

    /// Load a model (spawns its engine; resolves when ready or failed).
    /// Intermediate `Loading` state arrives via the bus.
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
    pub fn unload(&mut self, id: String, cx: &mut Context<Self>) {
        let key = format!("unload:{id}");
        let op = LocalOp::Model(id.clone());
        self.run_op(key, op, cx, move |c| async move {
            c.unload_local_model(id).await
        });
    }

    /// Whether this detected model is being added right now.
    pub fn add_pending(&self, spec: &LocalModelSpec) -> bool {
        self.ops.op_tasks.contains_key(&Self::add_key(spec))
    }

    /// Add a detected model: its file is hashed and its row written (progress
    /// on the bus). A finished add re-reads what detection found, so the row
    /// says it is added.
    pub fn add(&mut self, spec: LocalModelSpec, cx: &mut Context<Self>) {
        if self.add_pending(&spec) {
            return;
        }
        let key = Self::add_key(&spec);
        let op = LocalOp::Add(key.clone());
        self.op_errors.remove(&op);
        let Some(core) = self.ops.app_core.clone() else {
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
                this.ops.op_tasks.remove(&slot_key);
                if this.detected.value().is_some() {
                    this.scan(cx);
                }
                cx.notify();
            });
        });
        self.ops.op_tasks.insert(key, task);
        cx.notify();
    }

    /// Forget an added model; its file stays where it is.
    pub fn forget(&mut self, id: String, cx: &mut Context<Self>) {
        let key = format!("forget:{id}");
        let op = LocalOp::Model(id.clone());
        self.run_op(key, op, cx, move |c| async move {
            c.forget_local_model(id).await
        });
    }

    /// Accept a changed model's new file.
    pub fn accept_change(&mut self, id: String, cx: &mut Context<Self>) {
        let key = format!("accept:{id}");
        let op = LocalOp::Model(id.clone());
        self.run_op(key, op, cx, move |c| async move {
            c.accept_local_model_change(id).await
        });
    }

    /// Rehash an added model's file whatever its stat says; another hash
    /// marks it changed. Progress arrives as `Hashing` on the bus.
    pub fn verify(&mut self, id: String, cx: &mut Context<Self>) {
        let key = format!("verify:{id}");
        let op = LocalOp::Model(id.clone());
        self.run_op(key, op, cx, move |c| async move {
            c.verify_local_model(id).await
        });
    }

    /// Add a folder detection looks in. A detection already shown is read
    /// again once the folder is recorded, so its models appear.
    pub fn add_folder(&mut self, path: String, cx: &mut Context<Self>) {
        let key = format!("folder-add:{path}");
        self.run_folder_op(key, cx, move |c| async move {
            c.add_local_model_folder(path).await
        });
    }

    /// Stop looking in a folder; models added from it stay added.
    pub fn remove_folder(&mut self, path: String, cx: &mut Context<Self>) {
        let key = format!("folder-remove:{path}");
        self.run_folder_op(key, cx, move |c| async move {
            c.remove_local_model_folder(path).await
        });
    }

    /// Whether a folder write is in flight.
    pub fn folder_op_pending(&self) -> bool {
        self.ops.op_tasks.keys().any(|k| k.starts_with("folder-"))
    }

    /// A folder write, and — accepted, with detection already on screen — a
    /// fresh detection, since what it finds is a function of the folders.
    fn run_folder_op<F, Fut>(&mut self, key: String, cx: &mut Context<Self>, f: F)
    where
        F: FnOnce(Arc<AppCore>) -> Fut + crate::bridge::MaybeSend + 'static,
        Fut: Future<Output = Result<(), AppError>> + crate::bridge::MaybeSend + 'static,
    {
        self.op_errors.remove(&LocalOp::Folders);
        let Some(core) = self.ops.app_core.clone() else {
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
                this.ops.op_tasks.remove(&slot_key);
                if accepted && this.detected.value().is_some() {
                    this.scan(cx);
                }
                cx.notify();
            });
        });
        self.ops.op_tasks.insert(key, task);
        cx.notify();
    }

    /// Pin/unpin a loaded model's engine (protection from automatic LRU
    /// unloading; manual unload still applies).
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
    fn run_op<F, Fut>(&mut self, key: String, op: LocalOp, cx: &mut Context<Self>, f: F)
    where
        F: FnOnce(Arc<AppCore>) -> Fut + crate::bridge::MaybeSend + 'static,
        Fut: Future<Output = Result<(), AppError>> + crate::bridge::MaybeSend + 'static,
    {
        self.op_errors.remove(&op);
        let Some(core) = self.ops.app_core.clone() else {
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
                this.ops.op_tasks.remove(&slot_key);
                cx.notify();
            });
        });
        self.ops.op_tasks.insert(key, task);
        cx.notify();
    }
}
