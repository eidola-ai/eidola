//! Where a completion goes, opened once for everything that sends one: a turn,
//! a harness chore ([`crate::utility`]) and a proxied request (`crate::proxy`).
//!
//! A caller names its [`Target`], [`Inner::open_route`] does what that kind of
//! backend needs before it can be asked anything, and the [`Route`] it returns
//! says what the backend is ([`Upstream`]), so nothing later works the kind out
//! again. What a caller does with a route (its preflight, its hold, its key) is
//! its own.

use std::sync::Arc;

use crate::client_pool::{self, TurnClient};
use crate::direct_engine::EngineRoute;
use crate::error::AppError;
use crate::transport::Purpose;
use crate::turn_items::Wire;
use crate::whole_answer::WholeAnswer;
use crate::{
    ChargePricing, EidolaResolved, Inner, ModelListEntry, ModelsResponseInfo, Padding, backends,
    db, fetch_models, local_models, prefix_cache,
};

/// A model selection resolved to the backend row it is asked of.
///
/// **The row is held, not named.** An id can come to mean another backend
/// between two reads, so [`Inner::open_route`] acts on this row alone and
/// reads none by its id: the address, the pins and the key a request goes out
/// with are the ones its caller resolved, and for the proxy authorized.
pub(crate) struct Target {
    pub(crate) backend: db::BackendRow,
    pub(crate) kind: backends::BackendKind,
    /// The model as the backend's own API names it.
    pub(crate) model: String,
    /// The canonical `<model>@<backend>` selection string.
    pub(crate) canonical: String,
}

impl Target {
    pub(crate) fn new(backend: db::BackendRow, mref: backends::ModelRef) -> Result<Self, AppError> {
        let kind =
            backends::BackendKind::parse(&backend.kind).ok_or_else(|| AppError::Database {
                message: format!("unknown backend kind `{}`", backend.kind),
            })?;
        Ok(Self {
            canonical: backends::qualified_model_id(&mref.model, &backend.id),
            backend,
            kind,
            model: mref.model,
        })
    }
}

/// On whose behalf a route is opened.
#[derive(Clone, Copy)]
pub(crate) enum Requester {
    /// The app: a turn or a chore.
    App,
    /// A downstream tool, whose permission was read with the row under this
    /// epoch: a local engine is leased and started only while it stands
    /// (`Inner::lease_for_proxy`), and a catalog is waited for only so long
    /// (`Inner::catalog_for_proxy`).
    #[cfg(feature = "desktop")]
    Proxy(local_models::EngineEpoch),
}

impl Requester {
    /// What a client to a backend no enclave vouches for is built as.
    fn purpose(self) -> Purpose {
        match self {
            Requester::App => Purpose::Completion,
            #[cfg(feature = "desktop")]
            Requester::Proxy(_) => Purpose::Proxy,
        }
    }
}

/// How a route is opened, where callers differ.
pub(crate) struct Opening<'a> {
    pub(crate) by: Requester,
    /// The prefix-cache lineage the request belongs to: an Eidola route is
    /// opened on its pooled client when it has one ([`client_pool`]). `None`
    /// opens on a client of its own.
    pub(crate) lineage: Option<&'a client_pool::Lineage>,
}

/// An opened route. The client its requests go out on is returned beside it,
/// because a caller may have to replace that and never this.
pub(crate) struct Route {
    pub(crate) backend_id: String,
    /// The canonical selection string ([`Target::canonical`]).
    pub(crate) canonical: String,
    pub(crate) base_url: String,
    /// The request's `model`.
    pub(crate) wire_model: String,
    /// The weights that answer: a leased engine's, or an Eidola selection's
    /// where its catalog publishes them.
    pub(crate) sha256: Option<String>,
    /// The API its requests are written for.
    pub(crate) wire: Wire,
    pub(crate) upstream: Upstream,
}

/// What a route's backend is, with what only that kind has.
pub(crate) enum Upstream {
    /// A local engine.
    Local {
        /// Held for the route's life, so the engine is not unloaded under it.
        #[allow(dead_code)]
        lease: local_models::EngineLease,
        secret: local_models::EngineSecret,
        context_tokens: u32,
    },
    /// An OpenAI-compatible backend the reader added.
    OpenAi { api_key: Option<String> },
    /// Eidola's gateway, the one route that bills.
    Gateway {
        listed: Box<Listed>,
        pricing: ChargePricing,
    },
    /// One Eidola inference node, reached directly.
    Engine {
        listed: Box<Listed>,
        node: Arc<EngineRoute>,
    },
}

/// An Eidola backend and the catalog row its request was judged by.
pub(crate) struct Listed {
    pub(crate) eidola: EidolaResolved,
    pub(crate) entry: ModelListEntry,
}

impl Upstream {
    pub(crate) fn listed(&self) -> Option<&Listed> {
        match self {
            Upstream::Gateway { listed, .. } | Upstream::Engine { listed, .. } => Some(listed),
            Upstream::Local { .. } | Upstream::OpenAi { .. } => None,
        }
    }

    pub(crate) fn node(&self) -> Option<&EngineRoute> {
        match self {
            Upstream::Engine { node, .. } => Some(node),
            _ => None,
        }
    }

    /// The price of a route that bills.
    pub(crate) fn pricing(&self) -> Option<ChargePricing> {
        match self {
            Upstream::Gateway { pricing, .. } => Some(*pricing),
            _ => None,
        }
    }

    /// The `Authorization` a request to a backend no enclave vouches for
    /// carries. A gateway's spend travels in the body, and a node's token is
    /// set by its own route ([`EngineRoute::prepare`]).
    pub(crate) fn plain_authorization(&self) -> Option<String> {
        match self {
            Upstream::Local { secret, .. } => Some(secret.bearer()),
            Upstream::OpenAi { api_key } => api_key.as_ref().map(|key| format!("Bearer {key}")),
            Upstream::Gateway { .. } | Upstream::Engine { .. } => None,
        }
    }

    pub(crate) fn padding(&self) -> Padding {
        match self {
            Upstream::Local { .. } | Upstream::OpenAi { .. } => Padding::None,
            Upstream::Gateway { .. } => Padding::Gateway,
            Upstream::Engine { .. } => Padding::Node,
        }
    }

    /// How a completion that is wanted whole is asked for and read.
    pub(crate) fn whole_answer(&self) -> WholeAnswer {
        match self {
            Upstream::Local { .. } | Upstream::OpenAi { .. } => WholeAnswer::Body,
            Upstream::Gateway { .. } => WholeAnswer::Assembled,
            Upstream::Engine { node, .. } => WholeAnswer::Node(node.liveness.idle),
        }
    }
}

/// The longest the Eidola gateway's stream may say nothing at all before the
/// read gives up on it, whether or not anyone is still waiting for the answer.
///
/// The gateway writes a frame on every tick from the moment it answers
/// (`eidola-server-gateway`'s `padding::TICK`, fifty milliseconds), whatever
/// its engine is doing, so silence is a gateway or a path that has stopped,
/// never a slow model or a long prompt. A request still queued has no answer
/// yet: that wait is for the response's head, which this does not bound. The
/// bound a direct engine's padded stream is held to
/// ([`crate::direct_engine::STREAM_IDLE_LIMIT`]), for the same reason. A read
/// it ends is a read that failed: the hold settles from whatever refunds
/// arrived, and through recovery for their absence, as for any cut stream.
pub(crate) const GATEWAY_STREAM_IDLE: std::time::Duration = crate::direct_engine::STREAM_IDLE_LIMIT;

/// The longest answer an on-device model is asked for. A small model can go on
/// for as long as it is let, and nothing else ends such an answer while nobody
/// is watching it.
const LOCAL_MAX_OUTPUT: u32 = 32_768;

impl Route {
    /// The architecture an Eidola route's catalog row names, when this build
    /// knows it.
    pub(crate) fn architecture(&self) -> Option<eidola_common::architecture::Architecture> {
        self.upstream.listed()?.entry.architecture()
    }

    /// The prompt format of [`Self::architecture`].
    pub(crate) fn prompt_format(&self) -> Option<eidola_common::prompt_rules::PromptFormat> {
        self.architecture()
            .map(eidola_common::architecture::Architecture::prompt_format)
    }

    /// The largest completion the catalog says the model may be asked for;
    /// `None` where nothing was declared, which is never read as a zero.
    pub(crate) fn max_output(&self) -> Option<u64> {
        self.upstream.listed()?.entry.max_output_tokens
    }

    /// The most tokens one answer may be asked for where the request names no
    /// fewer: what the catalog declares ([`crate::completion_ceiling`]), and
    /// of an on-device engine, for whose model nothing is declared, half of its
    /// window, so that a prompt of the other half is always answered in full,
    /// and at most [`LOCAL_MAX_OUTPUT`].
    pub(crate) fn output_limit(&self) -> u32 {
        let declared = match &self.upstream {
            Upstream::Local { context_tokens, .. } => {
                Some(u64::from((*context_tokens / 2).min(LOCAL_MAX_OUTPUT)))
            }
            _ => self.max_output(),
        };
        crate::completion_ceiling(declared, self.context_length())
    }

    /// Whether the backend is given a model's own reasoning back for the rest
    /// of the turn it was thought in ([`turn_items::sent_on`]): Eidola's
    /// engines and this machine's, which read it. An external backend may
    /// refuse a request that carries the member.
    pub(crate) fn reads_reasoning(&self) -> bool {
        !matches!(self.upstream, Upstream::OpenAi { .. })
    }

    /// The model's context window, `0` where it is not known.
    pub(crate) fn context_length(&self) -> u64 {
        match &self.upstream {
            Upstream::Local { context_tokens, .. } => u64::from(*context_tokens),
            Upstream::OpenAi { .. } => 0,
            Upstream::Gateway { listed, .. } | Upstream::Engine { listed, .. } => {
                listed.entry.context_length
            }
        }
    }

    /// The scope of the prefix-cache key a request here carries: whether the
    /// model's engine reuses a prompt prefix, for how long, and the trust
    /// domain it is reached in. `None` for a model that is sent no key.
    ///
    /// Read whoever's catalog this is: it shapes the request and vouches for
    /// nothing, and the server it describes already reads every prompt a key
    /// would link.
    pub(crate) fn cache_scope(&self) -> Option<prefix_cache::CacheScope> {
        let Listed { eidola, entry } = self.upstream.listed()?;
        Some(prefix_cache::CacheScope {
            policy: entry.declared_prompt_cache()?,
            trust_domain: eidola.cache_trust_domain(),
            backend_id: eidola.backend_id.clone(),
        })
    }

    /// The model a prefix-cache key is bound to: these weights, so a followed
    /// tag that moves is another model to its key.
    pub(crate) fn key_model(&self) -> String {
        prefix_cache::key_model(&self.canonical, self.sha256.as_deref())
    }

    /// The failure a non-2xx answer is: a direct engine's refusal before
    /// admission by its exact pair ([`crate::direct_engine::refusal_of`]), and
    /// the server's status, message and [code](Self::answered_code) otherwise.
    pub(crate) fn answered_error(&self, status: u16, text: &str) -> AppError {
        if self.upstream.node().is_some()
            && let Some(refusal) = crate::direct_engine::refusal_of(status, text)
        {
            return crate::direct_engine::refused(&self.backend_id, refusal);
        }
        AppError::Server {
            status,
            message: crate::parse_server_error_message(text),
            code: self.answered_code(status, text),
        }
    }

    /// The code of a non-2xx answer that a caller may be told: one about the
    /// caller's own request.
    ///
    /// Eidola's gateway and engines put theirs in `error.type`, beside others
    /// about the payment and the declared cache prefix, which are this
    /// client's business. So only the ones named here are carried, and one
    /// added to the server is not until it is named here too.
    ///
    /// Any other server's is its `error.code`, unless the refusal is of this
    /// machine's key to that server, which a caller would read as a refusal of
    /// its own. A context overflow named in `error.type` alone (as llama.cpp
    /// does, whose `code` is the status) is given the code OpenAI has for it.
    fn answered_code(&self, status: u16, text: &str) -> Option<String> {
        const OVERFLOW: &str = "context_length_exceeded";
        let body: serde_json::Value = serde_json::from_str(text).ok()?;
        let error = body.get("error")?;
        let kind = error.get("type").and_then(|kind| kind.as_str());
        if self.upstream.listed().is_some() {
            return kind
                .filter(|kind| {
                    matches!(
                        *kind,
                        OVERFLOW
                            | "request_too_large"
                            | "model_not_found"
                            | "model_retired"
                            | "invalid_model_reference"
                    )
                })
                .map(str::to_string);
        }
        if matches!(status, 401 | 403) {
            return None;
        }
        if matches!(kind, Some(OVERFLOW | "exceed_context_size_error")) {
            return Some(OVERFLOW.to_string());
        }
        error
            .get("code")?
            .as_str()
            .filter(|code| {
                (1..=64).contains(&code.len())
                    && *code != "invalid_api_key"
                    && code
                        .bytes()
                        .all(|b| b.is_ascii_alphanumeric() || b"_-.".contains(&b))
            })
            .map(str::to_string)
    }
}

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
}

impl Inner {
    /// Open the route to `target`: lease or start its engine, or build its
    /// client and read what its catalog says of the model, refusing a
    /// selection that is stale or has nothing serving it **by name** rather
    /// than answering with another model. Nothing is spent.
    ///
    /// **It acts on the row it is handed and reads no backend by id**
    /// ([`Target`]). The proxy's step for an engine that is not running asks
    /// by id whether the backend is still exposed, which can only refuse.
    pub(crate) async fn open_route(
        &self,
        conn: &turso::Connection,
        target: &Target,
        opening: Opening<'_>,
    ) -> Result<(Route, Arc<TurnClient>), AppError> {
        let Target {
            backend,
            kind,
            model,
            canonical,
        } = target;
        let route = |base_url, wire_model, sha256, upstream| Route {
            backend_id: backend.id.clone(),
            canonical: canonical.clone(),
            base_url,
            wire_model,
            sha256,
            // Items are asked of Eidola's engines alone.
            wire: match kind {
                backends::BackendKind::Eidola => Wire::Items,
                _ => Wire::Chat,
            },
            upstream,
        };
        match kind {
            backends::BackendKind::Local => {
                let leased = match opening.by {
                    Requester::App => self.lease_for_app(target).await?,
                    #[cfg(feature = "desktop")]
                    Requester::Proxy(epoch) => self.lease_for_proxy(target, epoch).await?,
                };
                let client = TurnClient::plain(
                    self.next_client_serial(),
                    self.plain_client(opening.by.purpose())?,
                );
                // An engine is started under the canonical id as its alias.
                let route = route(
                    leased.url,
                    canonical.clone(),
                    Some(leased.sha256),
                    Upstream::Local {
                        lease: leased.lease,
                        secret: leased.secret,
                        context_tokens: leased.context_tokens,
                    },
                );
                Ok((route, client))
            }
            backends::BackendKind::OpenAi => {
                let base_url = backend
                    .base_url
                    .clone()
                    .ok_or_else(|| AppError::NotConfigured {
                        message: format!("backend `{}` has no base URL", backend.id),
                    })?;
                let client = self.external_client(backend, opening.by.purpose()).await?;
                let upstream = Upstream::OpenAi {
                    api_key: backend.api_key.clone(),
                };
                Ok((
                    route(base_url, model.clone(), None, upstream),
                    TurnClient::plain(self.next_client_serial(), client),
                ))
            }
            backends::BackendKind::Eidola => {
                let eidola = EidolaResolved::from_row(
                    &backend.id,
                    Some(backend),
                    &backends::network(conn).await?,
                )?;
                // The lineage's pooled client, if it has one whose key still
                // holds under this trust configuration, and otherwise a fresh
                // one. Whether the request is keyed at all is known only from
                // the catalog; one that turns out not to be gives up a pooled
                // client before it is sent, so only the catalog fetch of its
                // own lineage rides it.
                let pooled = match opening.lineage {
                    Some(lineage) => {
                        self.client_pool
                            .checkout(lineage, &self.client_identity(&eidola), conn)
                            .await
                    }
                    None => None,
                };
                let client = match pooled {
                    Some(client) => client,
                    None => self.fresh_turn_client(&eidola).await?,
                };
                let catalog = match opening.by {
                    Requester::App => self.read_catalog(&eidola, client.client()).await?,
                    #[cfg(feature = "desktop")]
                    Requester::Proxy(_) => {
                        self.catalog_for_proxy(&eidola, &client, target, opening.lineage.is_some())
                            .await?
                    }
                };
                let Selected {
                    entry,
                    sha256,
                    wire_model,
                } = self.select_model(&catalog, &backend.id, model, canonical)?;
                let entry = entry.clone();
                let base_url = eidola.base_url.clone();
                let upstream = match catalog.engine {
                    Some(node) => Upstream::Engine {
                        listed: Box::new(Listed { eidola, entry }),
                        node,
                    },
                    None => Upstream::Gateway {
                        pricing: ChargePricing::from_catalog(&entry.pricing, entry.context_length),
                        listed: Box::new(Listed { eidola, entry }),
                    },
                };
                Ok((route(base_url, wire_model, sha256, upstream), client))
            }
        }
    }

    /// Lease `target`'s engine for a turn or a chore, loading it first when
    /// it is not running: the request is the load trigger, and a warming
    /// engine is awaited.
    ///
    /// **The change gate comes first** ([`local_models`]): the model must be
    /// added, its file present, and its bytes the hash the reader accepted,
    /// whether or not an engine is already serving it. The weights a turn
    /// records are the leased engine's, the ones it was loaded from, and never
    /// a second read of the row, which an accept can move after the gate.
    async fn lease_for_app(&self, target: &Target) -> Result<local_models::LeasedEngine, AppError> {
        self.gate_local_model_for_turn(&target.model).await?;
        if let Some(leased) = self.local.lease_engine(&target.model) {
            return Ok(leased);
        }
        self.load_local_model(&target.canonical).await?;
        self.local
            .lease_engine(&target.model)
            .ok_or_else(|| engine_unloaded(target))
    }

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
        })
    }
}

/// The engine a load made ready was unloaded before it could be leased.
pub(crate) fn engine_unloaded(target: &Target) -> AppError {
    AppError::LocalEngine {
        failure: crate::LocalModelFailure::EngineLoadStopped {
            message: format!("`{}` was unloaded while starting", target.canonical),
        },
    }
}
