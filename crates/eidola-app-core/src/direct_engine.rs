//! Talking to an Eidola inference node directly: a **direct engine**, an
//! Eidola backend whose role is [`crate::backends::EidolaRole::Engine`].
//!
//! A person running their own `eidola-server-engine` for private use points
//! the client straight at it. There is no gateway, no account and nothing is
//! billed: the node's bearer token authenticates, and the client does itself
//! what a gateway would do for it — verify the node's enclave on every TLS
//! handshake against pins, name the weights it expects on every request, send
//! a body in the node's strict subset, and read the node's framed stream
//! strictly, within liveness bounds of its own.
//!
//! **What may be served this way is the compiled catalog.** The engine pins
//! compiled into this build (`releases/trust/engine-enclaves.json`, read with
//! the gateway's own parse, `tinfoil_verifier::engine_pins`) are an engine's
//! default trust; a backend may replace them with pins of its own. Either
//! way the model is discovered from the node (`GET /v1/engine/info`) and must
//! be weights this build's catalog serves. Under the compiled pins the pin the
//! connection's handshake satisfied must also be one bound to those weights,
//! asked of every response ([`EngineRoute::check_response`]); under
//! overridden pins the reader vouches for the deployment, and only the
//! catalog is asked.
//!
//! [`EngineCatalog`] is what a core reads: the compiled one, replaced only by
//! the `test-support` seam `AppCore::test_set_engine_catalog`, so a test can
//! stand a development node's weights (which no catalog serves) behind pins
//! of its own.

use std::sync::{Arc, OnceLock};

use serde::{Deserialize, Serialize};
use tinfoil_verifier::{AllowedMeasurement, MatchedMeasurement, PlatformMeasurement};

use crate::backends::EngineToken;
use crate::error::AppError;

include!(concat!(env!("OUT_DIR"), "/engine_pins.gen.rs"));

/// What a catalog row says a model can do, for a request sent to an engine
/// directly: what the gateway would publish of it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EngineModel {
    /// The weights hash, lowercase hex.
    pub sha256: &'static str,
    /// The architecture, as the catalog spells it.
    pub architecture: &'static str,
    pub context_length: u64,
    pub max_output_tokens: Option<u64>,
    /// `standard` or `reasoning`.
    pub output_budget_class: &'static str,
    pub tool_calling: bool,
    pub reasoning: bool,
    pub input_modalities: &'static [&'static str],
    pub output_modalities: &'static [&'static str],
    /// The prompt-cache retention its deployments apply; `None` where they
    /// keep no prefix cache.
    pub prompt_cache: Option<EnginePromptCache>,
}

/// A model's prompt-cache retention, as its measured deployments set it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EnginePromptCache {
    pub idle_ttl_secs: u64,
    pub max_age_secs: u64,
}

impl EngineModel {
    /// The model as the gateway's `GET /v1/models` would list it (one row of
    /// it), so a direct turn reads its numbers with the reader a gateway
    /// turn reads them with. No price: nothing is billed.
    pub(crate) fn listing(&self, id: &str, tags: &[&str]) -> serde_json::Value {
        let prompt_cache = match self.prompt_cache {
            Some(cache) => serde_json::json!({
                "supported": true,
                "idle_ttl_secs": cache.idle_ttl_secs,
                "max_age_secs": cache.max_age_secs,
            }),
            None => serde_json::json!({ "supported": false }),
        };
        let zero = serde_json::json!({ "value": 0, "scale_factor": 1 });
        serde_json::json!({
            "id": id,
            "sha256": self.sha256,
            "tags": tags,
            "architecture": self.architecture,
            "context_length": self.context_length,
            "max_output_tokens": self.max_output_tokens,
            "output_budget_class": self.output_budget_class,
            "capabilities": {
                "tool_calling": { "supported": self.tool_calling },
                "reasoning": { "supported": self.reasoning },
                "input_modalities": self.input_modalities,
                "output_modalities": self.output_modalities,
                "prompt_cache": prompt_cache,
            },
            "pricing": {
                "per_prompt_token": zero,
                "per_completion_token": zero,
            },
        })
    }
}

/// One accepted engine deployment's pin and the weights it is bound to.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EnginePin {
    pub weights_sha256: String,
    pub pin: AllowedMeasurement,
}

/// The engines a core may talk to directly: the models it may be served
/// (every catalog row still served, with its capabilities) and the pins
/// bound to them.
#[derive(Clone, Debug, Default)]
pub struct EngineCatalog {
    pub models: Vec<EngineModel>,
    pub pins: Vec<EnginePin>,
}

impl EngineCatalog {
    /// The catalog compiled into this build. The file was checked when the
    /// build ran (`build.rs`, the same parse), so it reads.
    pub fn compiled() -> Arc<EngineCatalog> {
        static COMPILED: OnceLock<Arc<EngineCatalog>> = OnceLock::new();
        COMPILED
            .get_or_init(|| {
                let file = tinfoil_verifier::engine_pins::parse(ENGINE_ENCLAVES_JSON.as_bytes())
                    .expect("the engine pins compiled into this build parse");
                Arc::new(EngineCatalog {
                    models: ENGINE_MODELS.to_vec(),
                    pins: file
                        .models
                        .into_iter()
                        .flat_map(|(sha256, deployments)| {
                            deployments.into_iter().map(move |d| EnginePin {
                                weights_sha256: sha256.clone(),
                                pin: d.pin,
                            })
                        })
                        .collect(),
                })
            })
            .clone()
    }

    /// The model with weights `sha256`, if this catalog serves it.
    pub fn model(&self, sha256: &str) -> Option<&EngineModel> {
        self.models.iter().find(|m| m.sha256 == sha256)
    }

    /// Every pin, in the file's order: a direct engine's default trust.
    pub fn all_pins(&self) -> Vec<AllowedMeasurement> {
        self.pins.iter().map(|p| p.pin.clone()).collect()
    }

    /// The pins bound to weights `sha256`.
    pub fn bound_pins(&self, sha256: &str) -> impl Iterator<Item = &AllowedMeasurement> {
        self.pins
            .iter()
            .filter(move |p| p.weights_sha256 == sha256)
            .map(|p| &p.pin)
    }
}

/// The liveness bounds this client holds every request to a direct engine
/// to, as a gateway holds its request to a node: the wait for the response's
/// head (plus a route's allowance for opening a connection), silence on its
/// open stream, and the whole exchange, its body included. One value, carried
/// by every route ([`EngineRoute::liveness`]) and applied only through
/// [`EngineLiveness::bound`], [`EngineLiveness::head`] and the strict stream
/// reader, so no engine request can be sent with one of them missing.
///
/// **Idle means silence, as the gateway's relay reads it**
/// (`engine_router::STREAM_IDLE_LIMIT`: "not even a padding frame"): a node
/// writes a frame on every tick whatever its engine is doing, so a padding
/// frame is proof of a live node and a live path, and a node that keeps
/// padding without progress is bounded by the whole-exchange deadline, which
/// is the gateway's request deadline.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EngineLiveness {
    pub headers: std::time::Duration,
    pub idle: std::time::Duration,
    pub request: std::time::Duration,
}

impl Default for EngineLiveness {
    fn default() -> Self {
        EngineLiveness {
            headers: HEADERS_LIMIT,
            idle: STREAM_IDLE_LIMIT,
            request: REQUEST_LIMIT,
        }
    }
}

impl EngineLiveness {
    /// `request` bounded as a whole. Set before the request is built, the
    /// bound covers reading its body — a stream's whole life — on either
    /// transport.
    pub(crate) fn bound(
        &self,
        request: crate::transport::RequestBuilder,
    ) -> crate::transport::RequestBuilder {
        request.timeout(self.request)
    }

    /// `sent` — a request's head on its way — within the headers bound and
    /// `allowance` (the route's time to open a connection).
    pub(crate) async fn head<T>(
        &self,
        allowance: std::time::Duration,
        sent: impl std::future::Future<Output = T>,
    ) -> Result<T, EngineRefusal> {
        crate::rt::timeout(self.headers + allowance, sent)
            .await
            .map_err(|_| EngineRefusal::Unresponsive)
    }
}

/// A request to a direct engine that failed before its answer was read.
pub(crate) enum EngineSendError {
    /// The transport failed it.
    Transport(crate::transport::Error),
    /// This client refused it: no head in time, or an answer over a
    /// connection not bound to the weights.
    Refused(EngineRefusal),
}

impl EngineSendError {
    /// Whether nothing of the request left this process.
    pub(crate) fn never_left(&self) -> bool {
        match self {
            EngineSendError::Transport(e) => e.never_left(),
            EngineSendError::Refused(_) => false,
        }
    }

    /// The failure as this crate's error, for engine `backend`.
    pub(crate) fn into_app_error(self, backend: &str) -> AppError {
        match self {
            // The request's whole-exchange bound ended it.
            EngineSendError::Transport(e) if e.is_timeout() => {
                refused(backend, EngineRefusal::Unresponsive)
            }
            EngineSendError::Transport(e) => AppError::from_request(e),
            EngineSendError::Refused(r) => refused(backend, r),
        }
    }
}

/// How long a request to a direct engine waits for its response's head: a
/// new connection's dial and attestation, the body's upload and the node's
/// parse, render and tokenization of it, as the gateway allows a node. The
/// route's own allowance for opening a connection is added.
pub(crate) const HEADERS_LIMIT: std::time::Duration = std::time::Duration::from_secs(60);

/// How long an engine's open stream may deliver nothing at all before it is
/// ended as a failure: the node writes a frame every
/// `engine_protocol::STREAM_CADENCE` tick from the moment it answers, so
/// silence is a node or a path that stopped, not a slow model. Longer than
/// the gateway's own bound, since this hop may cross Tor.
pub(crate) const STREAM_IDLE_LIMIT: std::time::Duration = std::time::Duration::from_secs(30);

/// The most one request to a direct engine may take, its stream's whole life
/// included: the gateway's own deadline on a request.
pub(crate) const REQUEST_LIMIT: std::time::Duration = std::time::Duration::from_secs(30 * 60);

/// Why a direct engine's answer was not an answer: what the node refused, or
/// what the client refused of the node. **Serialized by the local control
/// protocol** (inside [`AppError::EngineRefused`]): a variant rename is a wire
/// change.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum EngineRefusal {
    /// No token is set for the engine: nothing was sent.
    NoToken,
    /// The node's `GET /v1/engine/info` could not be read.
    InfoUnreadable,
    /// The node serves weights this build's catalog does not serve.
    UnknownWeights { sha256: String },
    /// The node names its model other than by its weights hash, as a pinned
    /// node does.
    UnpinnedModelName,
    /// The node's weights are not on the verified read-only storage a pinned
    /// deployment serves them from.
    UnverifiedWeights,
    /// The connection's attestation satisfied a pin that is not bound to the
    /// weights the node serves.
    UnboundPin { sha256: String },
    /// The node refused the request before admitting it because it does not
    /// serve what it was asked for: the token, the weights or the model.
    Misconfigured { status: u16, error_type: String },
    /// The node takes no new request now: every one of its admission slots is
    /// taken, or it is shutting down. Worth trying again.
    Overloaded,
    /// The node's stream failed partway (`event: error`).
    Failed { error_type: String },
    /// The node did not answer within the client's bound, or its stream went
    /// silent.
    Unresponsive,
}

impl std::fmt::Display for EngineRefusal {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            EngineRefusal::NoToken => f.write_str("no token is set for this engine"),
            EngineRefusal::InfoUnreadable => {
                f.write_str("the engine's description of what it serves could not be read")
            }
            EngineRefusal::UnknownWeights { sha256 } => write!(
                f,
                "the engine serves weights sha256:{sha256}, which this build's model catalog \
                 does not serve"
            ),
            EngineRefusal::UnpinnedModelName => {
                f.write_str("the engine names its model other than by its weights hash")
            }
            EngineRefusal::UnverifiedWeights => {
                f.write_str("the engine's weights are not on verified read-only storage")
            }
            EngineRefusal::UnboundPin { sha256 } => write!(
                f,
                "the engine's attestation matched a pin that is not one of the pins of the \
                 weights it serves (sha256:{sha256})"
            ),
            EngineRefusal::Misconfigured { status, error_type } => write!(
                f,
                "the engine refused the request ({status} {error_type}): its token, weights or \
                 model is not what this client asked for"
            ),
            EngineRefusal::Overloaded => f.write_str("the engine takes no new requests now"),
            EngineRefusal::Failed { error_type } => {
                write!(f, "the engine's stream failed ({error_type})")
            }
            EngineRefusal::Unresponsive => f.write_str("the engine stopped answering"),
        }
    }
}

impl EngineRefusal {
    /// Whether the same request may succeed if asked again later.
    pub fn is_retryable(&self) -> bool {
        matches!(
            self,
            EngineRefusal::Overloaded | EngineRefusal::Unresponsive | EngineRefusal::Failed { .. }
        )
    }
}

/// A launch identity as an exact, platform-tagged key: what a pin selects a
/// report by (the SEV-SNP launch digest and HOST_DATA, the TDX MRTD and
/// MRCONFIGID), lowercase.
fn pin_key(pin: &AllowedMeasurement) -> String {
    match &pin.platform {
        PlatformMeasurement::SevSnp(snp) => format!(
            "sev_snp:{}:{}",
            snp.measurement.to_ascii_lowercase(),
            snp.host_data.to_ascii_lowercase()
        ),
        PlatformMeasurement::Tdx(tdx) => format!(
            "tdx:{}:{}",
            tdx.mrtd.to_ascii_lowercase(),
            tdx.mrconfigid.to_ascii_lowercase()
        ),
    }
}

/// The key of the launch identity a handshake matched.
fn matched_key(matched: &MatchedMeasurement) -> String {
    match matched {
        MatchedMeasurement::SevSnp(snp) => format!(
            "sev_snp:{}:{}",
            snp.measurement.to_ascii_lowercase(),
            snp.host_data.to_ascii_lowercase()
        ),
        MatchedMeasurement::Tdx(tdx) => format!(
            "tdx:{}:{}",
            tdx.mrtd.to_ascii_lowercase(),
            tdx.mrconfigid.to_ascii_lowercase()
        ),
    }
}

/// A direct engine as one operation reaches it: the weights it serves, as
/// discovered and checked, the token every request carries, and what a
/// response's connection must have attested.
pub(crate) struct EngineRoute {
    /// The weights hash the node serves: its model id, and the value of the
    /// weights header every request carries.
    pub(crate) sha256: String,
    /// What a catalog row says of those weights.
    pub(crate) model: EngineModel,
    token: EngineToken,
    /// On the compiled pins, the launch identities bound to `sha256`: every
    /// response must name a connection that attested one of them. `None`
    /// under overridden pins, which the reader vouches for.
    bound: Option<Vec<String>>,
    /// A core whose clients are a test's plain-HTTP override has no
    /// attestation to ask about.
    unattested_allowed: bool,
    /// The bounds every request on this route is held to.
    pub(crate) liveness: EngineLiveness,
    /// The route's allowance for opening a connection, beside the headers
    /// bound.
    allowance: std::time::Duration,
}

impl std::fmt::Debug for EngineRoute {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("EngineRoute")
            .field("sha256", &self.sha256)
            .field("token", &self.token)
            .finish_non_exhaustive()
    }
}

/// `info` (the node's `GET /v1/engine/info` answer) as the weights it serves,
/// checked against `catalog`, and the route a request to it takes.
///
/// `overridden` says the backend's pins are its own; otherwise the connection
/// the answer came over must have attested a pin bound to those weights.
/// `token` is the one read with the configuration the request was resolved
/// from, never read again by the backend's id.
#[allow(clippy::too_many_arguments)]
pub(crate) fn route_from_info(
    info: &serde_json::Value,
    connection: Option<&crate::transport::ConnectionInfo>,
    catalog: &EngineCatalog,
    overridden: bool,
    token: EngineToken,
    unattested_allowed: bool,
    liveness: EngineLiveness,
    allowance: std::time::Duration,
) -> Result<EngineRoute, EngineRefusal> {
    let member = |name: &str| info.get(name).and_then(serde_json::Value::as_str);
    let sha256 = member("weights_sha256")
        .filter(|s| eidola_common::model_reference::is_digest_hex(s))
        .ok_or(EngineRefusal::InfoUnreadable)?
        .to_string();
    let model = *catalog
        .model(&sha256)
        .ok_or_else(|| EngineRefusal::UnknownWeights {
            sha256: sha256.clone(),
        })?;
    if member("model") != Some(sha256.as_str()) {
        return Err(EngineRefusal::UnpinnedModelName);
    }
    let bound = if overridden {
        None
    } else {
        if member("weights_storage") != Some("verified-readonly") {
            return Err(EngineRefusal::UnverifiedWeights);
        }
        Some(catalog.bound_pins(&sha256).map(pin_key).collect())
    };
    let route = EngineRoute {
        sha256,
        model,
        token,
        bound,
        unattested_allowed,
        liveness,
        allowance,
    };
    route.check_connection(connection)?;
    Ok(route)
}

impl EngineRoute {
    /// Refuse a response unless the connection that carried it attested a
    /// pin bound to the route's weights (on the compiled pins).
    pub(crate) fn check_response(
        &self,
        response: &crate::transport::Response,
    ) -> Result<(), EngineRefusal> {
        self.check_connection(response.connection().as_ref())
    }

    fn check_connection(
        &self,
        connection: Option<&crate::transport::ConnectionInfo>,
    ) -> Result<(), EngineRefusal> {
        let Some(bound) = &self.bound else {
            return Ok(());
        };
        match connection.and_then(|c| c.attestation.as_ref()) {
            Some(attestation) => {
                let key = matched_key(&attestation.matched_measurement);
                if bound.contains(&key) {
                    Ok(())
                } else {
                    Err(EngineRefusal::UnboundPin {
                        sha256: self.sha256.clone(),
                    })
                }
            }
            None if self.unattested_allowed => Ok(()),
            None => Err(EngineRefusal::UnboundPin {
                sha256: self.sha256.clone(),
            }),
        }
    }

    /// The token as an `Authorization` value, for a caller that sets its
    /// headers from an allowlist (the local proxy's), which marks it
    /// sensitive and records only its scheme.
    #[cfg(feature = "desktop")]
    pub(crate) fn bearer(&self) -> String {
        format!("Bearer {}", self.token.expose())
    }

    /// **Every request to the node, prepared**: the two headers it carries
    /// (its bearer token, marked sensitive, and the weights it must serve)
    /// and the whole-exchange bound ([`EngineLiveness::bound`]).
    pub(crate) fn prepare(
        &self,
        request: crate::transport::RequestBuilder,
    ) -> crate::transport::RequestBuilder {
        self.liveness
            .bound(authorize(request, &self.token, Some(&self.sha256)))
    }

    /// **Every request to the node, sent**: `sent` (its execution) within
    /// the headers bound, and its answer refused unless the connection that
    /// carried it attested a pin bound to the weights
    /// ([`Self::check_response`]).
    pub(crate) async fn exchange(
        &self,
        sent: impl std::future::Future<
            Output = Result<crate::transport::Response, crate::transport::Error>,
        >,
    ) -> Result<crate::transport::Response, EngineSendError> {
        let response = self
            .liveness
            .head(self.allowance, sent)
            .await
            .map_err(EngineSendError::Refused)?
            .map_err(EngineSendError::Transport)?;
        self.check_response(&response)
            .map_err(EngineSendError::Refused)?;
        Ok(response)
    }
}

/// `request` with `token` as its bearer and, when given, `sha256` in the
/// weights header.
pub(crate) fn authorize(
    request: crate::transport::RequestBuilder,
    token: &EngineToken,
    sha256: Option<&str>,
) -> crate::transport::RequestBuilder {
    let request = request.bearer_auth(token.expose());
    match sha256 {
        Some(sha256) => request.header(eidola_common::engine_protocol::WEIGHTS_HEADER, sha256),
        None => request,
    }
}

/// A node's refusal of a request, from its status and error document, as the
/// client reads it: a refusal made before admission by its exact pair
/// (`engine_protocol::refused_before_admission`), or `None` for every other
/// answer, which the turn reports as the server's.
pub(crate) fn refusal_of(status: u16, body: &str) -> Option<EngineRefusal> {
    use eidola_common::engine_protocol::{PreAdmission, refused_before_admission};
    let error_type = serde_json::from_str::<serde_json::Value>(body)
        .ok()?
        .get("error")?
        .get("type")?
        .as_str()?
        .to_string();
    match refused_before_admission(status, &error_type)? {
        PreAdmission::Misconfigured => Some(EngineRefusal::Misconfigured { status, error_type }),
        PreAdmission::Overloaded | PreAdmission::Draining => Some(EngineRefusal::Overloaded),
    }
}

/// The error type an `event: error` block's JSON names, or `unknown`.
pub(crate) fn stream_error_type(data: &str) -> String {
    serde_json::from_str::<serde_json::Value>(data)
        .ok()
        .and_then(|v| v.get("error")?.get("type")?.as_str().map(str::to_string))
        .unwrap_or_else(|| "unknown".to_string())
}

/// The refusal as this crate's error, for engine `backend`.
pub(crate) fn refused(backend: &str, refusal: EngineRefusal) -> AppError {
    AppError::EngineRefused {
        backend: backend.to_string(),
        refusal,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_compiled_pins_bind_every_served_row() {
        let catalog = EngineCatalog::compiled();
        assert!(!catalog.pins.is_empty());
        for pin in &catalog.pins {
            assert!(
                catalog.model(&pin.weights_sha256).is_some(),
                "a pin of weights no served row describes"
            );
        }
        for model in &catalog.models {
            assert!(
                catalog.bound_pins(model.sha256).next().is_some(),
                "{} is served with no pin",
                model.sha256
            );
        }
        tinfoil_verifier::validate_pins(&catalog.all_pins()).expect("the pins compile");

        let qwen35 = catalog
            .models
            .iter()
            .find(|m| m.architecture == "Qwen35Dense2B")
            .expect("Qwen3.5-2B is in the compiled direct-engine catalog");
        assert!(qwen35.reasoning);
        assert_eq!(qwen35.output_budget_class, "standard");
        let listed = qwen35.listing("qwen3.5-2b", &["qwen3.5-2b"]);
        assert_eq!(listed["capabilities"]["reasoning"]["supported"], true);
        assert_eq!(listed["output_budget_class"], "standard");
        let parsed: crate::ModelListEntry =
            serde_json::from_value(listed).expect("synthesized listing parses");
        assert_eq!(parsed.declared_capabilities().reasoning, Some(true));
        assert_eq!(
            parsed.declared_budget_class(),
            Some(crate::OutputBudgetClass::Standard)
        );
    }

    #[test]
    fn a_pre_admission_refusal_is_classified_by_its_exact_pair() {
        let body = |t: &str| format!(r#"{{"error":{{"message":"m","type":"{t}","code":null}}}}"#);
        assert_eq!(
            refusal_of(503, &body("overloaded")),
            Some(EngineRefusal::Overloaded)
        );
        assert_eq!(
            refusal_of(503, &body("draining")),
            Some(EngineRefusal::Overloaded)
        );
        assert!(matches!(
            refusal_of(401, &body("authentication_error")),
            Some(EngineRefusal::Misconfigured { status: 401, .. })
        ));
        assert!(matches!(
            refusal_of(412, &body("weights_hash_mismatch")),
            Some(EngineRefusal::Misconfigured { status: 412, .. })
        ));
        assert_eq!(refusal_of(503, &body("engine_unavailable")), None);
        assert_eq!(refusal_of(500, "not json"), None);
    }

    #[test]
    fn a_token_never_prints() {
        let token = EngineToken::new("a-secret-engine-token-0123456789".into()).unwrap();
        assert_eq!(format!("{token:?}"), "EngineToken(<redacted>)");
        assert!(EngineToken::new("short".into()).is_err());
        assert!(EngineToken::new("has a space in it, which is not allowed".into()).is_err());
    }
}
