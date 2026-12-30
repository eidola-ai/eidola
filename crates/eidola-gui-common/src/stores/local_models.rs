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

#[cfg(feature = "desktop")]
mod ops;

use std::collections::HashMap;
use std::sync::Arc;

use crate::loadable::Loadable;
use eidola_app_core::error::AppError;
use eidola_app_core::{
    AppCore, DetectedLocalModel, LocalModelInfo, LocalModelSpec, LocalModelStatus, LocalModelsState,
};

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
    state: Loadable<LocalModelsState>,
    /// What detection found on this machine, read when the reader asks
    /// (detection is on demand, never in the background).
    detected: Loadable<Vec<DetectedLocalModel>>,
    /// Refusals, typed, keyed by the control that made them. An operation's
    /// opening clears only its own key's.
    op_errors: HashMap<LocalOp, AppError>,
    #[cfg(feature = "desktop")]
    ops: ops::Ops,
}

impl LocalModelsStore {
    pub fn new(app_core: Option<Arc<AppCore>>) -> Self {
        #[cfg(not(feature = "desktop"))]
        let _ = app_core;
        Self {
            state: Loadable::NotLoaded,
            detected: Loadable::NotLoaded,
            op_errors: HashMap::new(),
            #[cfg(feature = "desktop")]
            ops: ops::Ops::new(app_core),
        }
    }

    /// This host has no local engine service. The shared model picker sees
    /// its empty local projection alongside the remote catalogs.
    #[cfg(not(feature = "desktop"))]
    pub fn refresh(&mut self, _cx: &mut gpui::Context<Self>) {}

    /// A stub store with a fixture snapshot (tests).
    pub fn stub(state: Option<LocalModelsState>) -> Self {
        let mut stub = Self::new(None);
        if let Some(state) = state {
            stub.state = Loadable::loaded(state);
        }
        stub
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

    /// The resolved `llama-server` path, if one was found.
    pub fn engine_path(&self) -> Option<String> {
        self.state.value().and_then(|s| s.engine_path.clone())
    }

    /// The refusal standing under one control.
    pub fn op_error(&self, op: &LocalOp) -> Option<&AppError> {
        self.op_errors.get(op)
    }

    /// Test seam: seat what detection found (a stub store's scan starts
    /// nothing, so a scene puts the result there itself).
    #[doc(hidden)]
    pub fn set_detected_for_test(&mut self, detected: Loadable<Vec<DetectedLocalModel>>) {
        self.detected = detected;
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

    /// The whole spec, root included: what a row is unique by.
    pub fn add_key(spec: &LocalModelSpec) -> String {
        format!("add:{spec:?}")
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
