//! Routing requests for Eidola-hosted models to the engine deployments this
//! gateway pins.
//!
//! The pieces, and where trust comes from in each:
//!
//! - **Which engines exist** — `placement`: operator-edited rows in the
//!   gateway's Postgres, refreshed periodically and filtered to the
//!   deployments this build pins. Availability only, never trust.
//! - **Whether an engine is the one it claims to be** — the attesting client:
//!   every upstream's `reqwest::Client` is `tinfoil_verifier`'s, built over
//!   its model's compiled-in pins (`engine_trust::accepted_deployments`, each
//!   on its deployment's TEE, with `expected_gpus` for a GPU deployment, so
//!   the verifier also requires exactly that many NVIDIA GPU evidence items
//!   bound to each handshake's nonce). Every
//!   new connection is attested; requests on a pooled connection ride on its
//!   attestation, and every GPU-enclave handshake makes the node collect fresh
//!   SPDM reports, so keep-alive pooling is what keeps handshakes rare. One
//!   client per upstream, not one shared by the model's upstreams, because the
//!   verifier addresses its inline attestation request to the host of the base
//!   URL it was built with.
//! - **Whether an engine serves the pinned weights** — a probe before it takes
//!   traffic, and again periodically: `/healthz` must answer `ok` and
//!   `/v1/engine/info` must report the pinned model id and weights hash on
//!   `verified-readonly` storage. Every chat request also carries the pinned
//!   hash, which the node checks before reading the body.
//! - **Whether an engine is well** — `breaker`, local to this process. A node
//!   that is shutting down says so, by its probe or a `draining` refusal, and
//!   is withdrawn from placement at once, without opening.
//! - **Which engine a request goes to** — `rendezvous`: the client's cache key
//!   when it sent one (so a conversation stays on the engine holding its
//!   prefix cache), the least-loaded engine otherwise.
//! - **What a request may be** — `subset`: the node's accepted subset, checked
//!   before anything is sent.
//!
//! A request is tried on at most [`RouterConfig::request_attempts`] engines,
//! in rank order (an engine that admits nothing when its turn comes, or has
//! no route for the request, is passed over, and is not one of them), moving on only when the engine gave no response (no
//! attested connection, a connection that closed under the request, or
//! response headers not within [`STREAM_HEADERS_LIMIT`]; for a request that
//! declares a cached prefix, which waits for its engine's admission, its
//! engine's breaker opening while it waits) or
//! refused it before admission, by the node's exact status and error type
//! (`eidola_common::engine_protocol::refused_before_admission`: a
//! misconfiguration, `overloaded`, or `draining`). Any other answer, an error included,
//! may come after the engine ran the request, and is returned; so is a
//! refusal of a declared cached prefix (`declared_prefix_refusal`), which
//! another engine, not holding the prefix, could only repeat.
//! Every request is a stream to the engine, as every chat request to the
//! gateway is: it comes back as `BackendStreamEvent`s, which the handler
//! forwards to its client and billing settles: usage → charge.

use std::collections::BTreeMap;
use std::future::Future;
use std::pin::Pin;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use arc_swap::ArcSwap;
use futures_util::StreamExt;
use reqwest::header::{CONTENT_TYPE, HeaderMap};
use tinfoil_verifier::AllowedMeasurement;
use tokio::sync::mpsc;
use tracing::{error, info, warn};

use crate::answer::{Reading, Unread};
use crate::backend::{BackendMeta, BackendStreamEvent};
use crate::db::EnginePlacementRow;
use crate::engine_trust::protocol::{
    EngineToken, Validated, engine_request_headers, engine_wire_body,
};
use crate::engine_trust::{self, PinnedModel};
use crate::error::ServerError;
use crate::request::PaidRequest;
use crate::types::ErrorResponse;
use eidola_common::engine_deployment::NODE_ROUTES;
use eidola_common::engine_protocol::{
    DeclaredPrefixRefusal, HEALTH_DRAINING, INFO_DRAINING, PreAdmission, declared_prefix_refusal,
    refused_before_admission,
};
use eidola_common::stream_shape::{StreamEvent, StreamReader, Unreadable, unpadded};

mod breaker;
mod labels;
#[cfg(feature = "local-dev")]
pub mod local;
pub mod placement;
mod rendezvous;
pub mod subset;

pub use breaker::BreakerConfig;
use breaker::{Breaker, Probed};
use labels::NodeLabels;
use placement::PlacementSource;

/// A pinned model as the router serves it.
pub struct EngineModel {
    // Set only by the explicitly built local_gateway example's constructor.
    #[cfg(feature = "local-dev")]
    development: bool,
    pinned: PinnedModel,
    deployments: Vec<ModelDeployment>,
}

/// One accepted deployment of a model.
struct ModelDeployment {
    config_sha256: String,
    /// Its `deployment` log label ([`labels::deployment_label`]).
    label: String,
    /// One of the pins each upstream's client attests against.
    pin: AllowedMeasurement,
}

impl EngineModel {
    /// Every model this build pins, with its deployments.
    pub fn compiled() -> Result<Vec<Self>, String> {
        engine_trust::PINNED_MODELS
            .iter()
            .map(|pinned| {
                let accepted = engine_trust::accepted_deployments(pinned.id())?;
                if accepted.is_empty() {
                    return Err(format!("{} is pinned without a deployment", pinned.id()));
                }
                Ok(Self {
                    #[cfg(feature = "local-dev")]
                    development: false,
                    pinned: *pinned,
                    deployments: accepted
                        .into_iter()
                        .map(|d| ModelDeployment {
                            label: labels::deployment_label(Some(&d.config), &d.config_sha256),
                            config_sha256: d.config_sha256,
                            pin: d.pin,
                        })
                        .collect(),
                })
            })
            .collect()
    }

    /// A model with explicit deployments, for tests of the router.
    #[cfg(test)]
    pub(crate) fn fixture(
        pinned: PinnedModel,
        deployments: Vec<(String, AllowedMeasurement)>,
    ) -> Self {
        Self {
            #[cfg(feature = "local-dev")]
            development: false,
            pinned,
            deployments: deployments
                .into_iter()
                .map(|(config_sha256, pin)| ModelDeployment {
                    label: labels::deployment_label(None, &config_sha256),
                    config_sha256,
                    pin,
                })
                .collect(),
        }
    }

    fn expected_health(&self) -> &'static [u8] {
        #[cfg(feature = "local-dev")]
        if self.development {
            return b"ok; weights-storage=dev-writable";
        }
        b"ok"
    }

    fn expected_storage(&self) -> &'static str {
        #[cfg(feature = "local-dev")]
        if self.development {
            return "dev-writable";
        }
        "verified-readonly"
    }

    /// The `deployment` log label of the accepted deployment whose config
    /// hashes to `config_sha256`.
    fn deployment_label(&self, config_sha256: &str) -> String {
        self.deployments
            .iter()
            .find(|d| d.config_sha256 == config_sha256)
            .map_or_else(
                || labels::deployment_label(None, config_sha256),
                |d| d.label.clone(),
            )
    }
}

/// What a client for one upstream is built from.
pub struct ClientSpec {
    /// The upstream's model's pins.
    pub pins: Vec<AllowedMeasurement>,
    /// The upstream's base URL.
    pub base_url: String,
}

/// Builds the client for one upstream.
pub type ClientFactory = Arc<
    dyn Fn(ClientSpec) -> Pin<Box<dyn Future<Output = Result<reqwest::Client, String>> + Send>>
        + Send
        + Sync,
>;

/// The roots an attesting client verifies an engine against.
pub struct AttestationRoots {
    /// TLS roots for the engine's certificate (the bundled WebPKI roots in
    /// production).
    pub tls_roots: rustls::RootCertStore,
    /// SEV-SNP chain overrides; `None` in production. TDX quotes always
    /// verify to the built-in Intel root.
    pub trusted_ark_der: Option<Vec<u8>>,
    pub trusted_ask_der: Option<Vec<u8>>,
}

/// The factory production uses: `tinfoil_verifier::attesting_client` over the
/// upstream's model's pins, addressed to the upstream.
pub fn attesting_client_factory(roots: AttestationRoots) -> ClientFactory {
    let roots = Arc::new(roots);
    Arc::new(move |spec: ClientSpec| {
        let roots = roots.clone();
        Box::pin(async move {
            tinfoil_verifier::attesting_client(tinfoil_verifier::AttestingClientConfig {
                allowed_measurements: &spec.pins,
                inference_base_url: &spec.base_url,
                trusted_ark_der: roots.trusted_ark_der.as_deref(),
                trusted_ask_der: roots.trusted_ask_der.as_deref(),
                tls_roots: roots.tls_roots.clone(),
            })
            .await
            .map_err(|e| e.to_string())
        })
    })
}

/// How long a request that declares no cached prefix waits for an engine's
/// response headers before it counts as no response (the next engine is
/// tried, and the breaker counts a failure).
///
/// A node answers such a stream once its engine has accepted the request,
/// before it queues for admission and before prefill: what comes first is a
/// new connection (its connect timeout and attestation deadline, 10 s each),
/// the body (up to 32 MiB over the network between the enclaves), and the
/// node's parse, render and tokenization of it. Sixty seconds is several
/// times that for the largest request, so only a node that has stopped
/// answering reaches it; the cost of a lower value is a large prompt refused
/// by every engine in turn. Nothing reached the client, so the request is
/// charged only the request fee if no engine answers, as for any request no
/// engine took.
///
/// **A request that declares a cached prefix is not held to it.** Its node
/// opens the response only once the engine has admitted the request, so that
/// a refusal of the declaration is a plain `409`, and admission waits for
/// every request ahead of it in the engine's queue, which no fixed bound
/// covers: a busy node is not a dead one, and no other engine holds the
/// prefix. Such a request waits for its headers as long as the gateway's
/// deadline allows (reached unadmitted, it is charged the request fee), and
/// is given up on sooner only when its engine stops answering at all: its
/// connection fails (TCP keepalive notices a peer that vanished within a
/// minute), or its breaker opens while it waits (a failed probe, or failed
/// requests), checked every [`ADMISSION_WAIT_CHECK`]. Then the next engine
/// is tried, as for any engine that gave no response.
pub const STREAM_HEADERS_LIMIT: Duration = Duration::from_secs(60);

/// How often a request that declares a cached prefix, waiting for its
/// engine's admission, checks whether that engine's breaker has opened since
/// the request was sent ([`STREAM_HEADERS_LIMIT`]). A probe that finds the
/// engine dead runs every [`RouterConfig::probe_interval`] (ten seconds by
/// default), so a second adds little to how long a dead engine holds the
/// request.
pub const ADMISSION_WAIT_CHECK: Duration = Duration::from_secs(1);

/// How long an open stream from an engine may deliver nothing at all before
/// the relay ends it as a failure of that engine.
///
/// A node writes a frame every [`STREAM_CADENCE`] tick from the moment it
/// answers, whatever its engine is doing, so silence is a node process or a
/// network path that has stopped, not a slow model. Ten seconds is five
/// hundred ticks: far past a scheduling hiccup or several TCP retransmissions
/// between the enclaves, and the most a dead node holds a stream rather than
/// the request's deadline. It ends as an engine failure, settled on what the
/// engine generated by its last chunk (`charge::early_cost`). A node whose
/// runtime is alive keeps writing frames while its engine thread is stuck,
/// which this does not see.
///
/// [`STREAM_CADENCE`]: eidola_common::engine_protocol::STREAM_CADENCE
pub const STREAM_IDLE_LIMIT: Duration = Duration::from_secs(10);

const _: () = assert!(
    STREAM_IDLE_LIMIT.as_millis()
        >= 100
            * eidola_common::engine_protocol::STREAM_CADENCE
                .tick()
                .as_millis()
);

/// The most bytes of one event of an engine's stream the relay holds before
/// that event has ended; past it, the relay ends the stream as a failure of
/// that engine.
///
/// The largest event a node writes is the chunk giving out a closed tool
/// call, its arguments whole. The node's host sizing bounds everything a
/// live response's output holds, that chunk included, at
/// `eidola_common::architecture::Shape::output_bytes_per_token` (992 bytes
/// for every architecture) a token of output; at the catalog's largest
/// output ceiling (65,536 tokens) that is under 62 MiB, which this covers
/// (checked over the catalog by a test). Without it, a node writing one event
/// that never ends, its frames still arriving on their tick so the idle bound
/// never fires, would grow the gateway's buffer to the request's deadline. It
/// ends as an engine failure, settled on what the engine generated by its
/// last chunk (`charge::early_cost`), as [`STREAM_IDLE_LIMIT`]'s does.
pub const MAX_STREAM_EVENT_BYTES: usize = 64 << 20;

/// The router's tuning.
#[derive(Debug, Clone, Copy)]
pub struct RouterConfig {
    pub breaker: BreakerConfig,
    /// How often placement is re-read.
    pub placement_refresh: Duration,
    /// How often upstreams are probed (an open one only once its backoff has
    /// passed).
    pub probe_interval: Duration,
    /// How long a probe may take.
    pub probe_timeout: Duration,
    /// How many engines one request may be tried on.
    pub request_attempts: usize,
    /// See [`STREAM_HEADERS_LIMIT`].
    pub stream_headers_limit: Duration,
    /// See [`STREAM_IDLE_LIMIT`].
    pub stream_idle_limit: Duration,
    /// See [`MAX_STREAM_EVENT_BYTES`].
    pub stream_event_limit: usize,
}

impl Default for RouterConfig {
    fn default() -> Self {
        Self {
            breaker: BreakerConfig {
                failure_threshold: 3,
                initial_backoff: Duration::from_secs(5),
                max_backoff: Duration::from_secs(300),
            },
            placement_refresh: Duration::from_secs(30),
            probe_interval: eidola_common::engine_protocol::PROBE_INTERVAL,
            probe_timeout: eidola_common::engine_protocol::PROBE_TIMEOUT,
            request_attempts: 3,
            stream_headers_limit: STREAM_HEADERS_LIMIT,
            stream_idle_limit: STREAM_IDLE_LIMIT,
            stream_event_limit: MAX_STREAM_EVENT_BYTES,
        }
    }
}

/// One engine a model's requests can go to.
pub struct Upstream {
    pub(crate) base_url: String,
    deployment: String,
    client: reqwest::Client,
    in_flight: AtomicUsize,
    breaker: std::sync::Mutex<Breaker>,
    /// Held for one probe. Cancellation releases the slot even if the
    /// future never runs to completion.
    probing: tokio::sync::Mutex<()>,
    /// What its log lines are labelled by, besides the model.
    labels: NodeLabels,
    /// The node's `instance_id` as its last passing probe read it: a new one
    /// is a restart.
    instance: std::sync::Mutex<Option<String>>,
    /// Why its last probe failed, while its probes fail: a failure is logged when it
    /// starts or its reason changes, not on every probe.
    probe_failure: std::sync::Mutex<Option<String>>,
}

impl Upstream {
    fn new(
        placement: placement::Placement,
        deployment_label: String,
        client: reqwest::Client,
    ) -> Self {
        Self {
            labels: NodeLabels::new(deployment_label, &placement.base_url),
            base_url: placement.base_url,
            deployment: placement.deployment,
            client,
            in_flight: AtomicUsize::new(0),
            breaker: std::sync::Mutex::new(Breaker::new()),
            probing: tokio::sync::Mutex::new(()),
            instance: std::sync::Mutex::new(None),
            probe_failure: std::sync::Mutex::new(None),
        }
    }

    /// The node's `instance_id` as its last passing probe read it.
    pub(crate) fn instance(&self) -> Option<String> {
        self.instance
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
    }

    /// An upstream with a plain client, for tests of ranking.
    #[cfg(test)]
    pub(crate) fn fixture(base_url: &str) -> Self {
        let _ = rustls::crypto::CryptoProvider::install_default(eidola_tls::provider());
        Self::new(
            placement::Placement {
                deployment: String::new(),
                base_url: base_url.to_string(),
            },
            String::new(),
            reqwest::Client::new(),
        )
    }

    /// Requests in flight.
    pub(crate) fn in_flight(&self) -> usize {
        self.in_flight.load(Ordering::Relaxed)
    }

    /// Admit a request to this upstream now, and count it in flight until
    /// the returned guard drops; `None` when its breaker admits nothing now
    /// (it opened, or its half-open slot is taken). Admission and the count
    /// are one step under the breaker's lock, taken at each attempt.
    pub(crate) fn admit(self: &Arc<Self>) -> Option<InFlight> {
        let mut breaker = self.breaker();
        let admitted = breaker.admit()?;
        self.in_flight.fetch_add(1, Ordering::Relaxed);
        drop(breaker);
        Some(InFlight {
            upstream: self.clone(),
            admitted: Some(admitted),
        })
    }

    /// Count a request in flight, admitted or not: for tests of ranking.
    #[cfg(test)]
    pub(crate) fn begin(self: &Arc<Self>) -> InFlight {
        self.in_flight.fetch_add(1, Ordering::Relaxed);
        InFlight {
            upstream: self.clone(),
            admitted: None,
        }
    }

    fn breaker(&self) -> std::sync::MutexGuard<'_, Breaker> {
        self.breaker.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Whether a request could be admitted now (ranking's filter, not the
    /// gate: [`Upstream::admit`] is).
    fn routable(&self) -> bool {
        self.breaker().routable()
    }

    fn url(&self, path: &str) -> String {
        format!("{}{path}", self.base_url)
    }

    /// Said once, when it begins draining (`model` is the pinned weights hash).
    fn log_draining(&self, model: &str) {
        info!(
            model = %model,
            deployment = %self.labels.deployment,
            node = %self.labels.node,
            upstream = %self.base_url,
            "engine upstream is draining; no new traffic until a later probe passes"
        );
    }
}

/// A request in flight on an upstream: its admission is given back when it
/// drops, however the request ended.
pub(crate) struct InFlight {
    upstream: Arc<Upstream>,
    admitted: Option<breaker::Admitted>,
}

impl InFlight {
    /// The upstream served this request.
    fn served(&self) {
        if let Some(admitted) = self.admitted {
            self.upstream.breaker().on_success(admitted);
        }
    }

    /// The upstream failed this request. If that opened its breaker, the
    /// operator is told once, for the change of state; the failures
    /// themselves are counted, never logged.
    fn failed(&self, config: &BreakerConfig) {
        if let Some(admitted) = self.admitted {
            let opened = self
                .upstream
                .breaker()
                .on_failure(admitted, Instant::now(), config);
            if opened {
                warn!(
                    upstream = %self.upstream.base_url,
                    "engine upstream opened after failing requests; no traffic until a later probe passes"
                );
            }
        }
    }
}

impl Drop for InFlight {
    fn drop(&mut self) {
        let mut breaker = self.upstream.breaker();
        self.upstream.in_flight.fetch_sub(1, Ordering::Relaxed);
        if let Some(admitted) = self.admitted {
            breaker.release(admitted);
        }
    }
}

/// Routes requests for Eidola-hosted models. Cheap to clone.
#[derive(Clone)]
pub struct EngineRouter {
    inner: Arc<Inner>,
}

struct Inner {
    models: BTreeMap<String, EngineModel>,
    upstreams: ArcSwap<BTreeMap<String, Vec<Arc<Upstream>>>>,
    token: EngineToken,
    factory: ClientFactory,
    config: RouterConfig,
    rotation: AtomicUsize,
    /// Serializes placement, and holds what the operator has been told
    /// about it.
    placement: tokio::sync::Mutex<placement::PlacementReport>,
    /// The last refresh's rows by reason, for the `engine.placement.rows`
    /// gauge, which is read outside the placement lock.
    placement_rows: std::sync::Mutex<Vec<(&'static str, u64)>>,
}

/// Where a request goes and what it carries.
struct Plan<'a> {
    model: &'a EngineModel,
    /// The upstreams to try, in order.
    upstreams: Vec<Arc<Upstream>>,
    headers: HeaderMap,
    body: bytes::Bytes,
}

/// What one attempt on one upstream came to.
enum Attempt {
    /// A successful response, its body unread.
    Response(reqwest::Response),
    /// The engine did not run the request; try the next. The label is the
    /// attempt's `engine.dispatch.attempts` outcome.
    Next(&'static str),
    /// The engine has no route for the request; try the next. It is not one
    /// of the engines the request is tried on: engines that have the route
    /// may be ranked behind any number that do not. The model's engines and
    /// the request's deadline bound how many are asked.
    NotServed,
    /// The request failed in a way another engine would not change.
    Fail(ServerError),
}

impl Attempt {
    /// The attempt's `engine.dispatch.attempts` outcome.
    fn outcome(&self) -> &'static str {
        match self {
            Attempt::Response(_) => "response",
            Attempt::Next(outcome) => outcome,
            Attempt::NotServed => "not_served",
            Attempt::Fail(_) => "refused",
        }
    }
}

/// Count one dispatch outcome for `model` (a pinned weights hash).
fn count_dispatch(model: &str, outcome: &'static str) {
    crate::telemetry::metrics::ENGINE_DISPATCH_ATTEMPTS.add(
        1,
        &[
            opentelemetry::KeyValue::new("model", model.to_string()),
            opentelemetry::KeyValue::new("outcome", outcome),
        ],
    );
}

impl EngineRouter {
    /// A router over `models`, with no upstreams until placement is applied.
    pub fn new(
        models: Vec<EngineModel>,
        token: EngineToken,
        factory: ClientFactory,
        config: RouterConfig,
    ) -> Self {
        Self {
            inner: Arc::new(Inner {
                models: models
                    .into_iter()
                    .map(|m| (m.pinned.id().to_string(), m))
                    .collect(),
                upstreams: ArcSwap::from_pointee(BTreeMap::new()),
                token,
                factory,
                config,
                rotation: AtomicUsize::new(0),
                placement: tokio::sync::Mutex::new(placement::PlacementReport::default()),
                placement_rows: std::sync::Mutex::new(Vec::new()),
            }),
        }
    }

    /// Replace the upstreams with what `rows` admits. An upstream already
    /// known (same model, base URL and deployment) is kept with its client,
    /// pooled connections and health; a new one gets a fresh client and takes
    /// no traffic until a probe passes.
    ///
    /// The operator is told what changed, once per change: a row skipped,
    /// with its reason (`warn`), and a pinned model left with no usable row
    /// (`error`, since every request for it is then refused), or given one
    /// again. Rows by reason are the `engine.placement.rows` gauge.
    pub async fn apply_placement(&self, rows: &[EnginePlacementRow]) {
        let mut report = self.inner.placement.lock().await;
        let (candidates, mut skipped) = placement::admissible(rows, |model, deployment| {
            let model = self.inner.models.get(model)?;
            Some(
                model
                    .deployments
                    .iter()
                    .any(|d| d.config_sha256 == deployment),
            )
        });
        let current = self.inner.upstreams.load_full();
        let mut next: BTreeMap<String, Vec<Arc<Upstream>>> = BTreeMap::new();
        for (model_id, placements) in candidates {
            let model = &self.inner.models[&model_id];
            let mut list = Vec::with_capacity(placements.len());
            for placement in placements {
                let known = current.get(&model_id).and_then(|known| {
                    known
                        .iter()
                        .find(|u| {
                            u.base_url == placement.base_url && u.deployment == placement.deployment
                        })
                        .cloned()
                });
                if let Some(upstream) = known {
                    list.push(upstream);
                    continue;
                }
                let spec = ClientSpec {
                    pins: model.deployments.iter().map(|d| d.pin.clone()).collect(),
                    base_url: placement.base_url.clone(),
                };
                match (self.inner.factory)(spec).await {
                    Ok(client) => {
                        info!(
                            model = %model_id,
                            upstream = %placement.base_url,
                            "engine placement: new upstream, probing before traffic"
                        );
                        let label = model.deployment_label(&placement.deployment);
                        list.push(Arc::new(Upstream::new(placement, label, client)));
                    }
                    Err(e) => {
                        tracing::debug!(
                            model = %model_id,
                            upstream = %placement.base_url,
                            "engine placement: no client for upstream: {e}"
                        );
                        skipped.push(placement::SkippedRow {
                            model: model_id.clone(),
                            deployment: placement.deployment,
                            reason: placement::Skipped::ClientError,
                        });
                    }
                }
            }
            next.insert(model_id, list);
        }

        // Count clients in the completed snapshot. Cancelling a refresh
        // during client construction leaves the previous report intact.
        let changes = report.update(&next, &skipped, self.inner.models.keys());
        *self
            .inner
            .placement_rows
            .lock()
            .unwrap_or_else(|e| e.into_inner()) = report.rows();
        for row in changes.newly_skipped {
            warn!(
                model = %operator_text(&row.model),
                deployment = %operator_text(&row.deployment),
                reason = row.reason.label(),
                "engine placement: row not used: {}",
                row.reason.reason()
            );
        }
        for model in changes.newly_unplaced {
            error!(
                model = %model,
                "engine placement: no usable row for a pinned model; every request for it is refused"
            );
        }
        for model in changes.placed_again {
            info!(model = %model, "engine placement: pinned model has a usable row again");
        }
        self.inner.upstreams.store(Arc::new(next));
    }

    /// The last placement refresh's rows by `reason` (`usable`, `disabled`,
    /// `unpinned_model`, `unpinned_deployment`, `invalid_url`, `duplicate`,
    /// `client_error`) for the `engine.placement.rows` gauge. A usable row
    /// has a client and may still be waiting for a passing probe.
    pub fn placement_rows(&self) -> Vec<(&'static str, u64)> {
        self.inner
            .placement_rows
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
    }

    /// Each pinned model's upstreams as `(model, routable, unroutable)`, for
    /// the `engine.upstreams` gauge. Every pinned model is listed, with
    /// zeros when placement gives it no upstream.
    pub fn upstream_states(&self) -> Vec<(String, u64, u64)> {
        let snapshot = self.inner.upstreams.load();
        self.inner
            .models
            .keys()
            .map(|model| {
                let list = snapshot.get(model).map(Vec::as_slice).unwrap_or_default();
                let routable = list.iter().filter(|u| u.routable()).count() as u64;
                (model.clone(), routable, list.len() as u64 - routable)
            })
            .collect()
    }

    /// Whether pinned model `model` (a weights hash) has an upstream taking
    /// traffic now ([`Breaker::serving`]): what `/v1/models` publishes as its
    /// availability. One bit per model, never which or how many upstreams.
    /// A request is still routed by the state it finds when it arrives.
    pub fn serving(&self, model: &str) -> bool {
        self.inner
            .upstreams
            .load()
            .get(model)
            .is_some_and(|list| list.iter().any(|u| u.breaker().serving()))
    }

    /// Read placement from `source` and apply it, then probe what is due. A
    /// failed read keeps the current placement.
    pub async fn refresh(&self, source: &dyn PlacementSource) {
        match source.load().await {
            Ok(rows) => self.apply_placement(&rows).await,
            Err(e) => warn!("engine placement: read failed, keeping the current placement: {e}"),
        }
        self.probe_due().await;
    }

    /// Probe every upstream whose probe is due, concurrently.
    pub async fn probe_due(&self) {
        let now = Instant::now();
        let snapshot = self.inner.upstreams.load_full();
        let mut probes = Vec::new();
        for (model_id, list) in snapshot.iter() {
            let model = &self.inner.models[model_id];
            for upstream in list {
                if let Ok(slot) = upstream.probing.try_lock()
                    && upstream.breaker().probe_due(now)
                {
                    probes.push(self.probe_and_record(model, upstream, slot));
                }
            }
        }
        futures_util::future::join_all(probes).await;
    }

    async fn probe_and_record(
        &self,
        model: &EngineModel,
        upstream: &Upstream,
        _slot: tokio::sync::MutexGuard<'_, ()>,
    ) {
        // Noted before the probe is sent: a result that comes back after the
        // breaker opened or began draining is about an upstream from before that.
        let begun = upstream.breaker().probe_begun();
        let outcome = match tokio::time::timeout(
            self.inner.config.probe_timeout,
            self.probe(model, upstream),
        )
        .await
        {
            Ok(outcome) => outcome,
            Err(_) => Err("the probe timed out".to_string()),
        };
        let (takes_traffic, began_draining) = {
            let mut breaker = upstream.breaker();
            let was_draining = breaker.draining();
            let takes_traffic = breaker.on_probe(
                outcome.as_ref().map_or(Probed::Failed, |probed| *probed),
                begun,
                Instant::now(),
                &self.inner.config.breaker,
            );
            (takes_traffic, !was_draining && breaker.draining())
        };
        // Each change is said once, with the upstream's labels and its node's
        // instance, which names the series the node exports.
        let labels = &upstream.labels;
        let instance = upstream.instance().unwrap_or_default();
        let previous_failure = {
            let mut failure = upstream
                .probe_failure
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            std::mem::replace(&mut *failure, outcome.as_ref().err().cloned())
        };
        if began_draining {
            upstream.log_draining(model.pinned.id());
        }
        match outcome {
            Ok(_) if takes_traffic => info!(
                model = %model.pinned.id(),
                deployment = %labels.deployment,
                node = %labels.node,
                instance = %instance,
                upstream = %upstream.base_url,
                "engine upstream verified; taking traffic"
            ),
            Ok(_) => {}
            Err(reason) if previous_failure.as_deref() != Some(reason.as_str()) => warn!(
                model = %model.pinned.id(),
                deployment = %labels.deployment,
                node = %labels.node,
                upstream = %upstream.base_url,
                "engine upstream failed its probe; no traffic until a later probe passes: {reason}"
            ),
            Err(_) => {}
        }
    }

    /// `/healthz` answers `ok`, and `/v1/engine/info` reports the pinned model
    /// and weights on verified read-only storage. Both over the upstream's
    /// attesting client, so the connection they use is attested too. An info
    /// answer that passes also names the node's process ([`labels::instance_id`]),
    /// which decides nothing: a new one is said once, as a restart. A node
    /// that says it is draining, by either answer, is [`Probed::Draining`].
    async fn probe(&self, model: &EngineModel, upstream: &Upstream) -> Result<Probed, String> {
        let health = upstream
            .client
            .get(upstream.url("/healthz"))
            .send()
            .await
            .map_err(|e| format!("unreachable: {}", error_chain(&e)))?;
        let status = health.status();
        let body = read_small_body(health)
            .await
            .map_err(|e| format!("health body: {e}"))?;
        // A node pads its body to a size bucket; a development node answers
        // `ok; weights-storage=dev-writable`.
        if status == reqwest::StatusCode::SERVICE_UNAVAILABLE
            && unpadded(&body) == HEALTH_DRAINING.as_bytes()
        {
            return Ok(Probed::Draining);
        }
        if !status.is_success() || unpadded(&body) != model.expected_health() {
            return Err(format!("unhealthy ({status})"));
        }

        let response = upstream
            .client
            .get(upstream.url("/v1/engine/info"))
            .headers(engine_request_headers(&self.inner.token, &model.pinned))
            .send()
            .await
            .map_err(|e| format!("unreachable: {}", error_chain(&e)))?;
        if !response.status().is_success() {
            return Err(format!("engine info refused ({})", response.status()));
        }
        let body = read_small_body(response)
            .await
            .map_err(|e| format!("engine info body: {e}"))?;
        let info: serde_json::Value =
            serde_json::from_slice(&body).map_err(|_| "engine info unreadable".to_string())?;
        let member = |name: &str| {
            info.get(name)
                .and_then(serde_json::Value::as_str)
                .ok_or_else(|| "engine info unreadable".to_string())
        };
        if member("model")? != model.pinned.id() {
            return Err("it serves another model".to_string());
        }
        if !member("weights_sha256")?.eq_ignore_ascii_case(model.pinned.weights().sha256) {
            return Err("it serves weights other than the pinned ones".to_string());
        }
        if member("weights_storage")? != model.expected_storage() {
            return Err("its weights storage does not match the deployment".to_string());
        }
        let instance = labels::instance_id(&info);
        let previous = std::mem::replace(
            &mut *upstream.instance.lock().unwrap_or_else(|e| e.into_inner()),
            instance.clone(),
        );
        if let (Some(previous), Some(instance)) = (previous, &instance)
            && previous != *instance
        {
            warn!(
                model = %model.pinned.id(),
                deployment = %upstream.labels.deployment,
                node = %upstream.labels.node,
                instance = %instance,
                previous_instance = %previous,
                "engine node restarted: it answers as a new instance"
            );
        }
        if info.get(INFO_DRAINING).and_then(serde_json::Value::as_bool) == Some(true) {
            return Ok(Probed::Draining);
        }
        Ok(Probed::Serving)
    }

    /// Re-read placement and probe on their periods, until the process ends.
    pub fn spawn(&self, source: Arc<dyn PlacementSource>) -> tokio::task::JoinHandle<()> {
        let router = self.clone();
        tokio::spawn(async move {
            let config = router.inner.config;
            let mut placement = tokio::time::interval(config.placement_refresh);
            let mut probes = tokio::time::interval(config.probe_interval);
            placement.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
            probes.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
            loop {
                tokio::select! {
                    _ = placement.tick() => router.refresh(source.as_ref()).await,
                    _ = probes.tick() => router.probe_due().await,
                }
            }
        })
    }

    /// The upstreams a request tries, in order, with the headers and body it
    /// sends. The subset check comes first, so a request a node would refuse
    /// is refused here whether or not an engine is available.
    fn plan<R: PaidRequest>(&self, request: &Validated<R>) -> Result<Plan<'_>, ServerError> {
        R::check(request)?;
        let parsed = request.request();
        let model = self.inner.models.get(parsed.model()).ok_or_else(|| {
            ServerError::ServiceUnavailable("model is not served by an engine".to_string())
        })?;
        let snapshot = self.inner.upstreams.load();
        let routable: Vec<Arc<Upstream>> = snapshot
            .get(parsed.model())
            .into_iter()
            .flatten()
            .filter(|u| u.routable())
            .cloned()
            .collect();
        // Every routable upstream, in rank order: how many are tried is
        // counted at admission (`dispatch`), since one routable now may admit
        // nothing when its turn comes.
        let ranked = match parsed.cache_key() {
            Some(key) => rendezvous::rank_by_key(key, routable),
            None => rendezvous::rank_by_load(
                routable,
                self.inner.rotation.fetch_add(1, Ordering::Relaxed),
            ),
        };
        if ranked.is_empty() {
            count_dispatch(model.pinned.id(), "none_available");
            return Err(no_engine());
        }
        let headers = engine_request_headers(&self.inner.token, &model.pinned);
        // Padded to its bucket; the canonical body it is copied from is
        // scrubbed (`engine_wire_body`).
        let body = engine_wire_body(request);
        Ok(Plan {
            model,
            upstreams: ranked,
            headers,
            body,
        })
    }

    /// Send `request` to one upstream and classify the outcome, recording it
    /// on the upstream's breaker. Response headers that take longer than the
    /// headers limit are no response, unless the request `declared` a cached
    /// prefix: then they are waited for until the upstream's breaker opens
    /// ([`STREAM_HEADERS_LIMIT`]).
    async fn attempt<R: PaidRequest>(
        &self,
        model_id: &str,
        upstream: &Upstream,
        in_flight: &InFlight,
        headers: &HeaderMap,
        body: &bytes::Bytes,
        declared: bool,
    ) -> Attempt {
        let config = &self.inner.config.breaker;
        let sent = upstream
            .client
            .post(upstream.url(R::NODE_PATH))
            .headers(headers.clone())
            .header(CONTENT_TYPE, "application/json")
            .body(body.clone())
            .send();
        let sent = if declared {
            // Waiting for admission in a queue is no sign of ill health and
            // counts nothing against the upstream; one that opened in the
            // meantime has already been counted.
            let opened = upstream.breaker().opened();
            tokio::select! {
                sent = sent => sent,
                () = opened_since(upstream, opened) => return Attempt::Next("opened_while_waiting"),
            }
        } else {
            match tokio::time::timeout(self.inner.config.stream_headers_limit, sent).await {
                Ok(sent) => sent,
                // Dropping the request closes its connection, which ends
                // whatever the node had begun; nothing reached the client.
                Err(_) => {
                    in_flight.failed(config);
                    return Attempt::Next("no_headers");
                }
            }
        };
        let response = match sent {
            Ok(response) => response,
            // No response at all: no attested connection could be made, or a
            // pooled one closed under the request (an engine restarting, say).
            // Nothing reached the client and only a response's usage settles
            // a charge, so whatever the engine did, another may run it; the
            // cost of a repeat is the engine's compute, never the client's.
            Err(_) => {
                in_flight.failed(config);
                return Attempt::Next("no_response");
            }
        };
        let status = response.status();
        if status.is_success() {
            return Attempt::Response(response);
        }
        // An answer whose error body does not arrive whole, within bounds,
        // and as the node's error shape is a broken response: a failure of
        // the upstream, and returned rather than retried, since nothing says
        // the engine refused it before admission.
        let body = read_error_body(response, self.inner.config.stream_idle_limit).await;
        let refusal = body
            .as_deref()
            .and_then(|body| serde_json::from_slice::<ErrorResponse>(body).ok());
        let Some(e) = refusal else {
            // A route no pinned engine has to serve (`NODE_ROUTES`), refused
            // by what stands in front of the node's handlers, in a body that
            // came whole: this engine has no such path. Nothing read the
            // request, and it is as healthy as it was.
            if body.is_some()
                && !NODE_ROUTES.contains(&R::NODE_PATH)
                && matches!(status.as_u16(), 403..=405)
            {
                return Attempt::NotServed;
            }
            in_flight.failed(config);
            return Attempt::Fail(ServerError::Backend {
                status: status.as_u16(),
                error_type: "unknown".to_string(),
                message: "the engine refused the request".to_string(),
            });
        };
        let (error_type, message) = (e.error.error_type, e.error.message);
        // A refusal of the request's declared cached prefix is returned to
        // the client as the node made it, never tried elsewhere: the cache a
        // declaration names is on the engine its key routes to, and another
        // engine holds less of it. It is no sign of ill health. The message is
        // the gateway's own, so nothing the node wrote about the prompt
        // travels on.
        if let Some(refusal) = declared_prefix_refusal(status.as_u16(), &error_type) {
            return Attempt::Fail(ServerError::Backend {
                status: DeclaredPrefixRefusal::STATUS,
                error_type: refusal.error_type().to_string(),
                message: match refusal {
                    DeclaredPrefixRefusal::Missing => {
                        "the engine does not hold the declared cached prefix"
                    }
                    DeclaredPrefixRefusal::OverBudget => {
                        "the prompt is longer than its declared cached prefix allows"
                    }
                }
                .to_string(),
            });
        }
        // Only a refusal the node makes before admitting the request, read by
        // its exact status and error type (`refused_before_admission`, the
        // rule the node holds itself to), may go to another engine. Any other
        // answer, an `engine_unavailable` 503 included, may come after the
        // engine ran the request, and is returned.
        match refused_before_admission(status.as_u16(), &error_type) {
            // The gateway's token, the pinned weights or the model are not
            // what this upstream serves: misconfigured; open it and move on.
            // The operator is told once, when it opens.
            Some(PreAdmission::Misconfigured) => {
                if upstream.breaker().trip(Instant::now(), config) {
                    warn!(
                        upstream = %upstream.base_url,
                        status = status.as_u16(),
                        "engine upstream refused the gateway's token, weights or model; opened"
                    );
                }
                Attempt::Next("misconfigured")
            }
            // At capacity is load, not ill health.
            Some(PreAdmission::Overloaded) => Attempt::Next("overloaded"),
            // Shutting down: it takes nothing new, so nothing more is placed
            // on it, here or by its probes.
            Some(PreAdmission::Draining) => {
                if upstream.breaker().drain() {
                    upstream.log_draining(model_id);
                }
                Attempt::Next("draining")
            }
            None => {
                if status.is_server_error() {
                    in_flight.failed(config);
                }
                Attempt::Fail(ServerError::Backend {
                    status: status.as_u16(),
                    error_type,
                    message,
                })
            }
        }
    }

    /// A request, as a stream: chunks as the engine sends them, then `Done`
    /// with the usage the engine reported. The body asks the engine for a
    /// stream with its usage (`protocol::engine_request_body`). Every attempt is
    /// counted by its outcome (`engine.dispatch.attempts`), and a request no
    /// engine took as `none_available`.
    pub async fn send_stream<R: PaidRequest>(
        &self,
        request: &Validated<R>,
    ) -> Result<mpsc::Receiver<Result<BackendStreamEvent, ServerError>>, ServerError> {
        let span = tracing::info_span!(
            "engine.chat_stream",
            otel.status_code = tracing::field::Empty
        );
        eidola_telemetry::trace::in_span(span, self.dispatch(request)).await
    }

    async fn dispatch<R: PaidRequest>(
        &self,
        request: &Validated<R>,
    ) -> Result<mpsc::Receiver<Result<BackendStreamEvent, ServerError>>, ServerError> {
        let Plan {
            model,
            upstreams,
            headers,
            body,
        } = self.plan(request)?;
        let model_id = model.pinned.id();
        let declared = request.request().cached_prefix().is_some();
        let mut attempts = 0;
        for upstream in upstreams {
            if attempts == self.inner.config.request_attempts.max(1) {
                break;
            }
            // The plan's ranking is from before any attempt; whether this
            // upstream takes the request is decided now. One that admits
            // nothing is passed over, and is not an attempt.
            let Some(in_flight) = upstream.admit() else {
                continue;
            };
            let attempt = self
                .attempt::<R>(model_id, &upstream, &in_flight, &headers, &body, declared)
                .await;
            count_dispatch(model_id, attempt.outcome());
            attempts += usize::from(!matches!(attempt, Attempt::NotServed));
            let response = match attempt {
                Attempt::Response(response) => response,
                Attempt::Next(_) | Attempt::NotServed => continue,
                Attempt::Fail(e) => return Err(e),
            };
            let (tx, rx) = mpsc::channel(32);
            tokio::spawn(relay_stream(
                response,
                in_flight,
                model.pinned.id().to_string(),
                self.inner.config,
                R::reading(),
                tx,
            ));
            return Ok(rx);
        }
        count_dispatch(model_id, "none_available");
        Err(no_engine())
    }
}

/// Probe and error replies are small, padded to a size bucket starting
/// at 4 KiB. Cap the bytes including padding, even without Content-Length.
/// Callers bound the whole probe or the error body read with a timeout.
const MAX_SMALL_BODY_BYTES: usize = 64 << 10;

async fn read_small_body(mut response: reqwest::Response) -> Result<Vec<u8>, String> {
    let mut body = Vec::new();
    while let Some(chunk) = response.chunk().await.map_err(|e| error_chain(&e))? {
        if chunk.len() > MAX_SMALL_BODY_BYTES - body.len() {
            return Err("response exceeds the size limit".to_string());
        }
        body.extend_from_slice(&chunk);
    }
    Ok(body)
}

/// The body of an engine's non-2xx answer, read whole within `limit` and at
/// most [`MAX_SMALL_BODY_BYTES`]; `None` when it is not (it stalled, its
/// connection broke, or it ran past the cap). The node writes its error body
/// at once, so `limit` (the idle bound of a stream) is only reached by a
/// node or a path that has stopped; without it a stalled body would hold the
/// request, and its upstream's admission, to the request's deadline.
async fn read_error_body(response: reqwest::Response, limit: Duration) -> Option<Vec<u8>> {
    tokio::time::timeout(limit, read_small_body(response))
        .await
        .ok()?
        .ok()
}

/// Completes once `upstream`'s breaker has opened since it had opened
/// `opened` times, checked every [`ADMISSION_WAIT_CHECK`].
async fn opened_since(upstream: &Upstream, opened: u64) {
    let mut checks = tokio::time::interval(ADMISSION_WAIT_CHECK);
    checks.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
    loop {
        checks.tick().await;
        if upstream.breaker().opened() != opened {
            return;
        }
    }
}

/// The refusal when no engine could take a request.
fn no_engine() -> ServerError {
    ServerError::ServiceUnavailable("no engine is available for this model".to_string())
}

/// Text the placement table holds, for an operator log line: the table is
/// outside the enclave and may hold anything, so a value is escaped and cut
/// to the length of a config hash.
fn operator_text(text: &str) -> String {
    let mut out: String = text.chars().take(64).flat_map(char::escape_debug).collect();
    if text.chars().nth(64).is_some() {
        out.push('…');
    }
    out
}

/// An error and its sources, for an operator log line. Engine URLs and
/// attestation failures are operator data; nothing here is request content.
fn error_chain(e: &reqwest::Error) -> String {
    let mut text = e.to_string();
    let mut source = std::error::Error::source(e);
    while let Some(s) = source {
        text.push_str(": ");
        text.push_str(&s.to_string());
        source = s.source();
    }
    text
}

/// Relay an engine's SSE stream as backend events, read out of the node's
/// frames by `stream_shape`'s reader (the padding dispatches nothing). Every
/// way the stream can go wrong ends it with an error (silence for
/// `stream_idle_limit`, and an event that runs past `stream_event_limit` bytes, among
/// them), counted against the upstream's health, and
/// the handler settles it as a failed stream: the node's `event: error` frame,
/// an end without `[DONE]`, a broken connection, an event that does not parse
/// or is not where a node writes it ([`Reading::read`]), a block that is not
/// UTF-8, or an event type the node does not send. Nothing is skipped. Each failure is counted by its reason
/// (`engine.stream.failures`), under `model`, the pinned weights hash. A
/// stream that completes reports the engine's usage in `Done`.
async fn relay_stream(
    response: reqwest::Response,
    in_flight: InFlight,
    model: String,
    config: RouterConfig,
    mut reading: Reading,
    tx: mpsc::Sender<Result<BackendStreamEvent, ServerError>>,
) {
    let mut stream = std::pin::pin!(response.bytes_stream());
    let mut reader = StreamReader::new();
    let mut chat_id: Option<String> = None;
    let mut usage = None;
    let fail = |reason: &'static str, e: ServerError| -> Result<BackendStreamEvent, ServerError> {
        crate::telemetry::metrics::ENGINE_STREAM_FAILURES.add(
            1,
            &[
                opentelemetry::KeyValue::new("model", model.clone()),
                opentelemetry::KeyValue::new("reason", reason),
            ],
        );
        in_flight.failed(&config.breaker);
        Err(e)
    };
    loop {
        // The handler dropping its receiver (the client went away, or the
        // request reached its deadline) ends the relay at once, even while
        // the engine is still sending nothing but padding (a long prefill):
        // dropping the response closes the connection, which cancels the
        // node's request.
        let read = tokio::select! {
            biased;
            () = tx.closed() => return,
            read = tokio::time::timeout(config.stream_idle_limit, stream.next()) => read,
        };
        let Ok(read) = read else {
            // Not even a padding frame: the node or the path to it stopped.
            let _ = tx
                .send(fail(
                    "silent",
                    ServerError::Network("the engine's stream went silent".to_string()),
                ))
                .await;
            return;
        };
        let Some(read) = read else { break };
        let bytes = match read {
            Ok(bytes) => bytes,
            Err(e) => {
                let _ = tx
                    .send(fail(
                        "read",
                        ServerError::Network(e.without_url().to_string()),
                    ))
                    .await;
                return;
            }
        };
        // One stamp per socket read, before any send can wait on the client.
        let received_at = Instant::now();
        reader.push(&bytes);
        loop {
            let event = match reader.next_event() {
                Ok(Some(event)) => event,
                Ok(None) => break,
                Err(unreadable) => {
                    let (reason, message) = match unreadable {
                        Unreadable::NotUtf8 => ("not_utf8", "the engine's stream was not UTF-8"),
                        // Nothing else is in the node's stream: an event this
                        // relay does not know ends it rather than being
                        // passed over.
                        Unreadable::UnknownEvent => {
                            ("unknown_event", "the engine sent an unknown stream event")
                        }
                    };
                    let _ = tx
                        .send(fail(reason, ServerError::Parse(message.to_string())))
                        .await;
                    return;
                }
            };
            let data = match event {
                StreamEvent::Json(data) => data,
                StreamEvent::Error(data) => {
                    let (error_type, message) = match serde_json::from_str::<ErrorResponse>(&data) {
                        Ok(e) => (e.error.error_type, e.error.message),
                        Err(_) => ("unknown".to_string(), "the engine failed".to_string()),
                    };
                    let _ = tx
                        .send(fail(
                            "error_event",
                            ServerError::Backend {
                                status: 502,
                                error_type,
                                message,
                            },
                        ))
                        .await;
                    return;
                }
                StreamEvent::Done => {
                    if let Err(Unread { reason, error }) = reading.done() {
                        let _ = tx.send(fail(reason, error)).await;
                        return;
                    }
                    let ended_at = Instant::now();
                    // Finished: no longer counted against the upstream's load.
                    in_flight.served();
                    drop(in_flight);
                    // The body read to its end (the frame carrying `[DONE]`
                    // is its last) before the handler hears of it, so the
                    // attested connection is back in the pool for whatever
                    // the handler sends next; one dropped unread is closed,
                    // and the next request pays a new handshake.
                    let _ = tokio::time::timeout(config.stream_idle_limit, async {
                        while let Some(Ok(_)) = stream.next().await {}
                    })
                    .await;
                    let meta = BackendMeta { chat_id, usage };
                    let _ = tx.send(Ok(BackendStreamEvent::Done(meta, ended_at))).await;
                    return;
                }
            };
            let chunk = match reading.read(&data) {
                Ok(chunk) => chunk,
                Err(Unread { reason, error }) => {
                    let _ = tx.send(fail(reason, error)).await;
                    return;
                }
            };
            if chat_id.is_none() {
                chat_id = chunk.id().map(str::to_owned);
            }
            if let Some(count) = chunk.count() {
                usage = Some(count.clone());
            }
            if tx
                .send(Ok(BackendStreamEvent::Chunk(chunk, received_at)))
                .await
                .is_err()
            {
                // The client went away; dropping the response closes the
                // connection, which cancels the node's request.
                return;
            }
        }
        // Every whole event is out; what is left is the start of the next.
        if reader.pending() > config.stream_event_limit {
            let _ = tx
                .send(fail(
                    "oversized_event",
                    ServerError::Parse("the engine's stream event was too large".to_string()),
                ))
                .await;
            return;
        }
    }
    let _ = tx
        .send(fail(
            "incomplete",
            ServerError::Network("the engine's stream ended before it completed".to_string()),
        ))
        .await;
}

#[cfg(test)]
mod tests;
