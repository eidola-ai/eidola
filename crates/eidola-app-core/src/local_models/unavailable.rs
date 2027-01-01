//! Local models in a build without the `desktop` feature: there are no
//! engines and no files to read. Nothing is ever registered (outside
//! `test-support`), so a lease finds nothing, a load is refused with
//! [`AppError::LocalModel`] before anything is touched, the snapshot is
//! empty, and there is nothing to retire. A turn still reads the
//! model's row, as the desktop's gate does, short of the file.

use super::{LeasedEngine, LocalModelsState, Retirement, engine_model_id, rows};
use crate::Inner;
use crate::error::AppError;

/// What a turn holds while it uses an engine: nothing, since none is leased.
pub(crate) struct EngineLease;

/// The engine registry, empty but for what a test registers.
#[derive(Default)]
pub(crate) struct LocalRuntime {
    /// Engines a test marked loaded (`AppCore::test_register_loaded_local_model`),
    /// by slug, with their port, the weights hash they serve, their key and
    /// their context window: the shared engine route's own tests run in this
    /// build too, against a mock upstream.
    #[cfg(feature = "test-support")]
    #[allow(clippy::type_complexity)]
    test_engines: std::sync::Mutex<
        std::collections::HashMap<String, (u16, String, super::EngineSecret, u32)>,
    >,
}

impl LocalRuntime {
    pub(crate) fn lease_engine(&self, _slug: &str) -> Option<LeasedEngine> {
        #[cfg(feature = "test-support")]
        if let Some((port, sha256, secret, context_tokens)) = self
            .test_engines
            .lock()
            .expect("test engines lock")
            .get(_slug)
        {
            return Some(LeasedEngine {
                url: format!("http://127.0.0.1:{port}"),
                context_tokens: *context_tokens,
                sha256: sha256.clone(),
                secret: secret.clone(),
                lease: EngineLease,
            });
        }
        None
    }

    #[cfg(feature = "test-support")]
    pub(crate) fn register_for_test(&self, slug: &str, port: u16, sha256: &str) -> String {
        let secret = super::EngineSecret::generate();
        let key = secret.expose().to_string();
        let engine = (port, sha256.to_string(), secret, super::SMALLEST_CONTEXT);
        self.test_engines
            .lock()
            .expect("test engines lock")
            .insert(slug.to_string(), engine);
        key
    }

    #[cfg(feature = "test-support")]
    pub(crate) fn set_context_for_test(&self, slug: &str, tokens: u32) {
        let mut engines = self.test_engines.lock().expect("test engines lock");
        engines.get_mut(slug).expect("registered").3 = tokens;
    }
}

impl Inner {
    pub(crate) async fn load_local_model(&self, _id: &str) -> Result<(), AppError> {
        Err(super::load_refused(None, super::LoadRefusal::Unsupported))
    }

    pub(crate) async fn local_models_state(&self) -> Result<LocalModelsState, AppError> {
        Ok(LocalModelsState {
            engine_path: None,
            models: Vec::new(),
            folders: Vec::new(),
        })
    }

    /// The change gate a local turn passes, short of the file: the model
    /// must be added and carry no change waiting to be accepted.
    pub(crate) async fn gate_local_model_for_turn(&self, slug: &str) -> Result<(), AppError> {
        let model = engine_model_id(crate::backends::LOCAL_BACKEND_ID, slug);
        let conn = self.db_conn().await?;
        let row = rows::get_local_model(&conn, slug).await?.ok_or_else(|| {
            AppError::LocalModelNotDownloaded {
                model: model.clone(),
            }
        })?;
        if let Some(seen) = row.seen {
            return Err(AppError::LocalModelChanged {
                model,
                accepted_sha256: row.accepted.sha256,
                found_sha256: seen.sha256,
            });
        }
        Ok(())
    }

    pub(crate) fn retire_local_engines(&self) -> Retirement {
        Retirement::default()
    }
}
