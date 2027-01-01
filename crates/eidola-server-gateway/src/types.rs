//! API types: the model list, and the error body.

#![allow(dead_code)]

use serde::{Deserialize, Serialize};
use utoipa::ToSchema;

/// A list of available models.
#[derive(Debug, Clone, Serialize, Deserialize, ToSchema)]
pub struct ModelsResponse {
    /// The list of models.
    pub data: Vec<ListedModel>,
}

/// A catalog model as `/v1/models` lists it: what the model is, and whether
/// this gateway can route a request for it at the moment it answered.
#[derive(Debug, Clone, Serialize, Deserialize, ToSchema)]
pub struct ListedModel {
    #[serde(flatten)]
    pub model: Model,

    /// Whether an engine serving these weights is taking traffic now. Read
    /// from this gateway process's routing state when the listing is built,
    /// and advisory: it can change before a request arrives, and a request
    /// is routed (or refused) by the state it finds then. A listed model is
    /// still the model its references resolve to whatever this says.
    pub availability: ModelAvailability,
}

/// Whether a listed model can be served now.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, ToSchema)]
#[serde(rename_all = "snake_case")]
pub enum ModelAvailability {
    /// At least one of its engines has passed its checks and is taking
    /// traffic.
    Available,
    /// None of its engines is taking traffic: a request for it now would be
    /// refused as unavailable, charged the request fee.
    Unavailable,
}

/// A model descriptor.
#[derive(Debug, Clone, Serialize, Deserialize, ToSchema)]
pub struct Model {
    /// The id to request the model by: its first tag, which follows the tag
    /// (`tag`), or `sha256:<hex>` when it has none. A request may also name
    /// `tag@sha256:<hex>` (the tag, asserted to resolve to this hash) or
    /// `sha256:<hex>` (these weights, under any tag).
    pub id: String,

    /// The model's identity: its weights hash, lowercase hex
    /// (`docs/model-identity.md`).
    pub sha256: String,

    /// Every tag that resolves to this hash. Each tag names exactly one hash.
    pub tags: Vec<String>,

    /// The model architecture (`MimoV26Flash`, …).
    pub architecture: String,

    /// Where the weights come from, and every file the hash covers.
    pub weights: WeightsProvenance,

    /// Whether the model is current or deprecated, and when it retires.
    pub lifecycle: ModelLifecycle,

    /// The engine deployments that serve these weights: each config's hash
    /// and the attestation measurement this gateway holds it to.
    pub deployments: Vec<EngineDeploymentPin>,

    /// Human-readable display name.
    pub name: String,

    /// Short description of the model's capabilities.
    pub description: String,

    /// Maximum context window size in tokens.
    pub context_length: u64,

    /// The largest completion this model may be asked for.
    ///
    /// Separate from `context_length` on purpose: a context window is what a
    /// request may *contain*, not what one response may *be*. `null` means
    /// undeclared — a client must treat that as "unknown" and keep whatever
    /// default it already applies, never as zero.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_output_tokens: Option<u64>,

    /// Which public output-budget ladder this model draws from.
    pub output_budget_class: OutputBudgetClass,

    /// What this model can do.
    pub capabilities: ModelCapabilities,

    /// Pricing in scaled integer credits per token (or per request).
    pub pricing: ModelPricing,
}

/// Where a model's weights come from, and every file its hash covers.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, ToSchema)]
pub struct WeightsProvenance {
    /// The source repository, `<owner>/<name>` (on Hugging Face).
    pub repo: String,
    /// The source repository's revision (a 40-hex-digit commit).
    pub revision: String,
    /// Every file the weights hash covers, sorted by path. The hash is the
    /// SHA-256 of `<sha256>␠␠<path>\n` over these, in this order.
    pub files: Vec<WeightsFileEntry>,
}

/// One file the weights hash covers.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, ToSchema)]
pub struct WeightsFileEntry {
    /// The file's name, in the weights directory and in the repository.
    pub path: String,
    /// Its size in bytes.
    pub size: u64,
    /// Its SHA-256, lowercase hex.
    pub sha256: String,
}

/// A model's place in its lifecycle.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, ToSchema)]
pub struct ModelLifecycle {
    /// `current` or `deprecated` (a retired model is not listed).
    pub status: LifecycleStatus,
    /// For a deprecated model, the announced retirement date, `YYYY-MM-DD`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub retire_after: Option<String>,
}

/// A listed model's lifecycle status.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, ToSchema)]
#[serde(rename_all = "snake_case")]
pub enum LifecycleStatus {
    Current,
    Deprecated,
}

/// One engine deployment that serves a model.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, ToSchema)]
pub struct EngineDeploymentPin {
    /// SHA-256 of the deployment's committed `tinfoil-config.yml`, lowercase
    /// hex (on Intel TDX, its MRCONFIGID).
    pub config_sha256: String,
    /// The attestation measurement every connection to the deployment is
    /// held to, in `tinfoil-verifier`'s pin shape.
    #[schema(value_type = Object)]
    pub measurement: serde_json::Value,
}

/// One capability leaf.
///
/// An object rather than a bare boolean, so a capability can grow a sibling
/// key later — an effort ladder, a weights measurement — without a type change
/// breaking a client already deployed against this shape.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, ToSchema)]
pub struct Capability {
    /// Whether the model supports it.
    pub supported: bool,
}

impl Capability {
    /// A leaf carrying `supported`.
    pub const fn new(supported: bool) -> Self {
        Self { supported }
    }
}

/// Prompt-cache reuse across requests.
///
/// `supported` means requests to this model may carry a `cache_key`, and that
/// requests carrying the same key can reuse each other's computed prompt
/// prefix. The two bounds are the serving deployments' measured retention:
/// a prefix nothing has used for `idle_ttl_secs`, or any prefix older than
/// `max_age_secs`, is never reused and is zeroed. Both are absent when
/// `supported` is false.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, ToSchema)]
pub struct PromptCacheCapability {
    /// Whether requests may carry a `cache_key`.
    pub supported: bool,
    /// Longest a cached prefix stays reusable without being used, in seconds.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub idle_ttl_secs: Option<u64>,
    /// Longest a cached prefix stays reusable at all, in seconds.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_age_secs: Option<u64>,
}

impl PromptCacheCapability {
    /// No prompt-cache reuse.
    pub const fn unsupported() -> Self {
        Self {
            supported: false,
            idle_ttl_secs: None,
            max_age_secs: None,
        }
    }
}

/// The exact weights a model is served from, when this gateway pins them.
///
/// `supported` means this gateway build accepts only deployments serving the
/// weights hashed here, and tells each one so on every request. `sha256` is
/// the engine's weights hash (a SHA-256 over the manifest of every file the
/// engine reads from its weights directory); `repo` and `revision` say where
/// those files were taken from. All three are absent when `supported` is
/// false.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, ToSchema)]
pub struct PinnedWeightsCapability {
    /// Whether the weights are pinned by this gateway.
    pub supported: bool,
    /// The weights hash, lowercase hex.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sha256: Option<String>,
    /// The source repository, `<owner>/<name>`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub repo: Option<String>,
    /// The source repository's revision.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub revision: Option<String>,
}

/// A kind of content a model accepts or produces.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, ToSchema)]
#[serde(rename_all = "snake_case")]
pub enum Modality {
    Text,
    Image,
    Audio,
}

/// Which public output-budget ladder a model draws from.
///
/// A *class*, not a number: the ladder's rungs are policy that can move
/// without the catalog moving, and keeping the selection public and
/// per-model is what keeps an output budget from becoming a per-user value.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, ToSchema)]
#[serde(rename_all = "snake_case")]
pub enum OutputBudgetClass {
    /// A model that answers directly; the budget covers the answer alone.
    Standard,
    /// A model that thinks before it answers, so the same answer needs a
    /// materially larger budget — spend the whole of a standard one on
    /// reasoning and the response carries no answer at all.
    Reasoning,
}

/// What a model can do, as the catalog declares it.
///
/// Only axes that actually vary across the models this server sells are
/// carried. An axis every model shares tells a client nothing and is one more
/// assertion that has to stay true. `prompt_cache` and `pinned_weights` are
/// what each model's engine pin fixes.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, ToSchema)]
pub struct ModelCapabilities {
    /// Whether the model accepts a `tools` request field.
    ///
    /// Named after the wire rather than after an adjective: the question a
    /// client actually has is "will this request be accepted", and a field
    /// name answers it where "supports tool use" does not.
    pub tool_calling: Capability,

    /// Whether the model supports reasoning before its answer (by default or opt-in).
    pub reasoning: Capability,

    /// The content kinds the model accepts.
    pub input_modalities: Vec<Modality>,

    /// The content kinds the model produces.
    pub output_modalities: Vec<Modality>,

    /// Whether, and for how long, requests may reuse each other's prompt
    /// prefix (`cache_key`).
    pub prompt_cache: PromptCacheCapability,

    /// The weights this gateway pins for the model, and where they came from.
    pub pinned_weights: PinnedWeightsCapability,
}

/// Pricing for a model in scaled integer credits per token (or per request).
#[derive(Debug, Clone, Serialize, Deserialize, ToSchema)]
pub struct ModelPricing {
    /// A prompt token the engine computes.
    pub per_prompt_token: ScaledPrice,
    /// A completion token.
    pub per_completion_token: ScaledPrice,
    /// A prompt token a request declares cached (its `cached_prefix`), for a
    /// model that sells one; absent when it sells none, and a request to it
    /// may then declare no cached prefix. Never above `per_prompt_token`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub per_cached_prompt_token: Option<ScaledPrice>,
    /// Per-request pricing, for a model that charges per request rather than
    /// per token. When present, `per_prompt_token` and `per_completion_token`
    /// are zero.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub per_request: Option<ScaledPrice>,
    /// At most two whole-request rate replacements, in increasing inclusive
    /// real-prompt-token order, as counted by the engine. Holds cover the
    /// base and all tiers reachable within the request's prompt bound;
    /// settlement selects by the reported count capped at that bound.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    #[schema(max_items = 2)]
    pub prompt_tiers: Vec<PromptPriceTier>,
}

/// Whole-request rates at an inclusive real-prompt-token threshold. Cached
/// pricing is present exactly when the base price sells it.
#[derive(Debug, Clone, Serialize, Deserialize, ToSchema)]
pub struct PromptPriceTier {
    #[schema(minimum = 1)]
    pub prompt_tokens_gte: u64,
    pub per_prompt_token: ScaledPrice,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub per_cached_prompt_token: Option<ScaledPrice>,
    pub per_completion_token: ScaledPrice,
}

impl ModelPricing {
    /// The published integer prices in the shared request-pricing contract.
    pub(crate) fn token_pricing(&self) -> Option<eidola_common::pricing::TokenPricing> {
        use eidola_common::pricing::{PromptTier, TokenPricing, TokenRates};
        let base = TokenRates {
            prompt: self.per_prompt_token.value,
            cached_prompt: self.per_cached_prompt_token.as_ref().map(|p| p.value),
            completion: self.per_completion_token.value,
        };
        let tiers: Vec<_> = self
            .prompt_tiers
            .iter()
            .map(|tier| PromptTier {
                prompt_tokens_gte: tier.prompt_tokens_gte,
                rates: TokenRates {
                    prompt: tier.per_prompt_token.value,
                    cached_prompt: tier.per_cached_prompt_token.as_ref().map(|p| p.value),
                    completion: tier.per_completion_token.value,
                },
            })
            .collect();
        TokenPricing::new(base, &tiers)
    }
}

/// A price expressed as an integer value with a fixed scale factor.
///
/// Actual credits per unit = `value / scale_factor`.
#[derive(Debug, Clone, Serialize, Deserialize, ToSchema)]
pub struct ScaledPrice {
    pub value: u64,
    pub scale_factor: u64,
}

/// An error response in OpenAI format, optionally including a refund token.
#[derive(Debug, Clone, Serialize, Deserialize, ToSchema)]
pub struct ErrorResponse {
    pub error: ErrorDetail,

    /// One refund per spend, in the order the request presented them
    /// (present when an error occurs after the spends' nullifiers were
    /// recorded).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub refunds: Vec<serde_json::Value>,
}

#[derive(Debug, Clone, Serialize, Deserialize, ToSchema)]
pub struct ErrorDetail {
    pub message: String,
    #[serde(rename = "type")]
    pub error_type: String,
    pub code: Option<String>,
}

impl ErrorResponse {
    pub fn new(message: impl Into<String>, error_type: impl Into<String>) -> Self {
        Self {
            error: ErrorDetail {
                message: message.into(),
                error_type: error_type.into(),
                code: None,
            },
            refunds: Vec::new(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_serialize_error_response() {
        let error = ErrorResponse::new("Something went wrong", "internal_error");

        let json = serde_json::to_string(&error).unwrap();
        assert!(json.contains("\"message\":\"Something went wrong\""));
        assert!(json.contains("\"type\":\"internal_error\""));
    }
}
