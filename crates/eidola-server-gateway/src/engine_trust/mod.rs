//! The Eidola-hosted inference engines this gateway build accepts.
//!
//! `releases/trust/engine-enclaves.json` is a build input: per weights hash
//! (a model's identity, `crate::models`), the engine deployments (`eidola-server-engine` in a confidential VM) a gateway
//! built from this tree will talk to. `build.rs` checks it against the
//! committed deployment configs it names (`manifest.rs`) and embeds it, so
//! what this module exposes is a function of the gateway's own measured
//! source:
//!
//! - [`PINNED_MODELS`] — each pinned model's weights (the engine's weights
//!   hash, their architecture and their `repo@revision` provenance) and
//!   prompt-cache retention, as the deployments' measured configs and
//!   sidecars set them. The catalog (`models::MODEL_CATALOG`) is bound to
//!   this list by `build.rs`: a served row without a pin, or a pin without a
//!   served row, does not build.
//! - [`allowed_measurements`] / [`accepted_deployments`] — the attestation
//!   pins for one model's deployments, in `tinfoil-verifier`'s shape, and the
//!   config hash each deployment is named by.
//! - [`protocol`] — the headers and body the gateway sends a node.
//!
//! **Same-sha pinning.** A gateway build accepts exactly the engine
//! deployments committed in its own tree: there is no list of previous
//! measurements and nothing that widens the set at runtime. Rolling an engine
//! forward is therefore ordered: new engines deploy beside the old, a gateway
//! pinning the new ones ships, the client pinning that gateway ships, traffic
//! shifts, and only then do the old engines retire.
//!
//! **Weights are compiled in.** The weights hash the gateway sends a node, and
//! the one it publishes to clients, come from [`PINNED_MODELS`] and nowhere
//! else: placement data (which node serves which model) can choose a node,
//! never what it must be serving.

use eidola_common::architecture::Architecture;
use tinfoil_verifier::measurement::AllowedMeasurement;

/// The file's typed parse, shared with the client's build
/// (`tinfoil_verifier::engine_pins`).
pub(crate) use tinfoil_verifier::engine_pins as file;
#[cfg(test)]
pub(crate) mod manifest;
pub mod protocol;

include!(concat!(env!("OUT_DIR"), "/engine_enclaves.gen.rs"));

/// A model this gateway build pins, with what its deployments' configs fix.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PinnedModel {
    id: &'static str,
    architecture: Architecture,
    weights: PinnedWeights,
    prompt_cache: PromptCachePolicy,
    deployments: &'static [&'static str],
}

/// A pinned model's weights.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PinnedWeights {
    /// The engine's weights hash (`eidola-server-engine` → The weights hash),
    /// lowercase hex.
    pub sha256: &'static str,
    /// The repository the weights were taken from (`<owner>/<name>`).
    pub repo: &'static str,
    /// The repository revision (a 40-hex-digit commit).
    pub revision: &'static str,
}

/// A pinned model's prompt-cache retention, as its measured configs set it
/// (`PREFIX_CACHE`, `CACHE_IDLE_TTL_SECS`, `CACHE_MAX_AGE_SECS`, under the
/// config's prefix).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PromptCachePolicy {
    pub enabled: bool,
    pub idle_ttl_secs: u64,
    pub max_age_secs: u64,
}

impl PinnedModel {
    /// The model's identity: its weights hash (lowercase hex), which the
    /// catalog keys its row by and the node is named by
    /// (`MODEL_ID`).
    pub const fn id(&self) -> &'static str {
        self.id
    }

    /// The architecture of the weights.
    pub const fn architecture(&self) -> Architecture {
        self.architecture
    }

    /// The weights every deployment of this model serves.
    pub const fn weights(&self) -> &PinnedWeights {
        &self.weights
    }

    /// The prompt-cache retention every deployment of this model applies.
    pub const fn prompt_cache(&self) -> &PromptCachePolicy {
        &self.prompt_cache
    }

    /// The committed config of every accepted deployment.
    pub const fn deployments(&self) -> &'static [&'static str] {
        self.deployments
    }

    /// A pin that is not in the compiled-in list, for tests of what consumes
    /// one.
    #[cfg(test)]
    pub(crate) const fn fixture(
        id: &'static str,
        weights: PinnedWeights,
        prompt_cache: PromptCachePolicy,
    ) -> Self {
        Self {
            id,
            architecture: Architecture::MimoV26Flash,
            weights,
            prompt_cache,
            deployments: &[],
        }
    }
}

/// The compiled-in pin for the weights hash `model_id`, if this build pins
/// it.
pub fn pinned_model(model_id: &str) -> Option<&'static PinnedModel> {
    PINNED_MODELS.iter().find(|m| m.id == model_id)
}

/// One accepted deployment of a pinned model: its identity and its pin.
#[derive(Debug, Clone)]
pub struct AcceptedDeployment {
    /// The deployment's committed config, by its workspace path
    /// (`deploy/engine/<name>/<variant>/tinfoil-config.yml`, which the build
    /// holds pins to).
    pub config: String,
    /// SHA-256 of the measured form of the deployment's committed
    /// `tinfoil-config.yml` (`eidola_common::platform_config`; lowercase
    /// hex): what placement data names a deployment by, and the hash its
    /// launch carries (MRCONFIGID on TDX, HOST_DATA on SEV-SNP).
    pub config_sha256: String,
    /// The attestation pin, in `tinfoil-verifier`'s shape.
    pub pin: AllowedMeasurement,
}

/// The attestation pins for every accepted deployment of `model_id`, in
/// `tinfoil-verifier`'s shape. Empty when this build pins no such model.
///
/// The file was checked when the gateway was built, so a failure here means
/// a pin `tinfoil-verifier` cannot read even though its shape passed: the
/// returned error names the model.
pub fn allowed_measurements(model_id: &str) -> Result<Vec<AllowedMeasurement>, String> {
    Ok(accepted_deployments(model_id)?
        .into_iter()
        .map(|d| d.pin)
        .collect())
}

/// Every accepted deployment of `model_id`, with its pin. Empty when this
/// build pins no such model.
pub fn accepted_deployments(model_id: &str) -> Result<Vec<AcceptedDeployment>, String> {
    accepted_deployments_in(ENGINE_ENCLAVES_JSON, model_id)
}

#[cfg(test)]
fn allowed_measurements_in(json: &str, model_id: &str) -> Result<Vec<AllowedMeasurement>, String> {
    Ok(accepted_deployments_in(json, model_id)?
        .into_iter()
        .map(|d| d.pin)
        .collect())
}

fn accepted_deployments_in(json: &str, model_id: &str) -> Result<Vec<AcceptedDeployment>, String> {
    // The parse the build check also runs first, so a file the build accepted
    // reads here.
    let file = file::parse(json.as_bytes())?;
    Ok(file
        .models
        .into_iter()
        .filter(|(id, _)| id == model_id)
        .flat_map(|(_, deployments)| {
            deployments.into_iter().map(|d| AcceptedDeployment {
                config: d.config,
                config_sha256: d.config_sha256,
                pin: d.pin,
            })
        })
        .collect())
}

#[cfg(test)]
mod tests;
