//! Local models in a build without the `desktop` feature: there are no
//! engines and no files to read. Nothing is ever registered (outside
//! `test-support`), so a lease finds nothing, a load is refused with
//! [`AppError::LocalModel`] before anything is touched, the snapshot is
//! empty, and retiring a backend has nothing to stop. A turn still reads the
//! model's row, as the desktop's gate does, short of the file.

use super::{LocalModelsState, Retirement, engine_model_id, rows};
use crate::Inner;
use crate::error::AppError;

/// What a turn holds while it uses an engine: nothing, since none is leased.
pub(crate) type EngineLease = ();

/// The engine registry, empty but for what a test registers.
#[derive(Default)]
pub(crate) struct LocalRuntime {
    /// Engines a test marked loaded (`AppCore::test_register_loaded_local_model`),
    /// by `(backend_id, slug)`: the shared engine route's own tests run in
    /// this build too, against a mock upstream.
    #[cfg(feature = "test-support")]
    test_engines: std::sync::Mutex<std::collections::HashMap<(String, String), u16>>,
}

impl LocalRuntime {
    pub(crate) fn lease_engine(
        &self,
        _backend_id: &str,
        _slug: &str,
    ) -> Option<(String, u32, EngineLease)> {
        #[cfg(feature = "test-support")]
        if let Some(port) = self
            .test_engines
            .lock()
            .expect("test engines lock")
            .get(&(_backend_id.to_string(), _slug.to_string()))
        {
            return Some((
                format!("http://127.0.0.1:{port}"),
                super::LOCAL_CONTEXT_TOKENS,
                (),
            ));
        }
        None
    }

    #[cfg(feature = "test-support")]
    pub(crate) fn register_for_test(&self, backend_id: &str, slug: &str, port: u16) {
        self.test_engines
            .lock()
            .expect("test engines lock")
            .insert((backend_id.to_string(), slug.to_string()), port);
    }
}

impl Inner {
    pub(crate) async fn load_local_model(&self, _id: &str) -> Result<(), AppError> {
        Err(AppError::LocalModel {
            message: "local models are not available in this build".to_string(),
        })
    }

    pub(crate) async fn local_models_state(&self) -> Result<LocalModelsState, AppError> {
        Ok(LocalModelsState {
            engine_path: None,
            models: Vec::new(),
            folders: Vec::new(),
        })
    }

    /// The weights hash a local turn answers from: the row's accepted
    /// SHA-256, refused as the desktop's gate refuses an unadded or changed
    /// model. There is no file here to stat.
    pub(crate) async fn local_model_for_turn(&self, slug: &str) -> Result<String, AppError> {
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
        Ok(row.accepted.sha256)
    }

    pub(crate) fn retire_backend_engines(&self, _backend_id: &str) -> Retirement {
        Retirement::default()
    }
}
