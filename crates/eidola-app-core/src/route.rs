//! What an Eidola backend serves, read once and acted on by everything that
//! sends it a completion: a turn, a harness chore ([`crate::utility`]) and a
//! proxied request (`crate::proxy`).

use std::sync::Arc;

use crate::direct_engine::EngineRoute;
use crate::error::AppError;
use crate::{
    ChargePricing, EidolaResolved, Inner, ModelListEntry, ModelsResponseInfo, backends,
    fetch_models,
};

/// An Eidola backend's catalog, as one client read it.
pub(crate) struct Catalog {
    pub(crate) models: Arc<ModelsResponseInfo>,
    /// A direct engine's route, which every request to it takes. `None` for
    /// a gateway.
    pub(crate) engine: Option<Arc<EngineRoute>>,
}

/// The catalog row new work was judged by, and what a request names so that
/// it is answered by the weights of that row.
pub(crate) struct Selected<'a> {
    pub(crate) entry: &'a ModelListEntry,
    /// The weights hash, when the row publishes one.
    pub(crate) sha256: Option<String>,
    /// The request's `model`: a node by its weights, bare; a gateway by the
    /// reference pinned to the row's weights (`tag@sha256:<hex>`), or as
    /// given when the row publishes none.
    ///
    /// The row is what the request is priced by, and an unpinned tag is
    /// resolved again at the gateway: a release moving it between the read
    /// and the completion would have the request answered by other weights.
    pub(crate) wire_model: String,
    /// The row's price. `None` for a direct engine, which bills nothing.
    pub(crate) pricing: Option<ChargePricing>,
}

impl Inner {
    /// The catalog of exactly the configuration handed in, asked over
    /// `client`: a gateway lists what it serves; a direct engine says which
    /// weights it serves, and they are listed from this build's catalog as
    /// its gateway would list them.
    pub(crate) async fn read_catalog(
        &self,
        eidola: &EidolaResolved,
        client: &crate::transport::Client,
    ) -> Result<Catalog, AppError> {
        match eidola.role {
            backends::EidolaRole::Gateway => Ok(Catalog {
                models: Arc::new(fetch_models(client, &eidola.base_url).await?),
                engine: None,
            }),
            backends::EidolaRole::Engine => {
                let (route, _) = self.open_engine_route(eidola, client).await?;
                Ok(Catalog {
                    models: Arc::new(self.engine_listing(&route)),
                    engine: Some(Arc::new(route)),
                })
            }
        }
    }

    /// The row `reference` names for new work at `backend`, pinned. Refused
    /// as [`Inner::catalog_entry_for_new_work`] refuses, with `canonical`
    /// naming the selection.
    pub(crate) fn select_model<'a>(
        &self,
        catalog: &'a Catalog,
        backend: &str,
        reference: &str,
        canonical: &str,
    ) -> Result<Selected<'a>, AppError> {
        use eidola_common::model_reference::{ModelReference, is_digest_hex, pinned};

        let entry =
            self.catalog_entry_for_new_work(backend, &catalog.models.data, reference, canonical)?;
        if let Some(route) = &catalog.engine {
            return Ok(Selected {
                entry,
                sha256: Some(route.sha256.clone()),
                wire_model: route.sha256.clone(),
                pricing: None,
            });
        }
        let sha256 = entry.sha256.clone().filter(|hex| is_digest_hex(hex));
        let wire_model = match (&sha256, ModelReference::parse(reference)) {
            (Some(sha256), Ok(reference)) => pinned(reference.tag(), sha256),
            _ => reference.to_string(),
        };
        Ok(Selected {
            entry,
            sha256,
            wire_model,
            pricing: Some(ChargePricing::from_catalog(
                &entry.pricing,
                entry.context_length,
            )),
        })
    }
}
