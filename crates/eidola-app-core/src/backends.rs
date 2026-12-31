//! The backend registry — *where an ask can be routed*.
//!
//! ## Design
//!
//! A **backend** is a configured inference destination. Three kinds exist
//! today, in decreasing expected frequency of use:
//!
//! - `eidola` — the confidential Eidola service. Attested transport. A
//!   backend row describes how to reach and trust that backend, so an
//!   eidola row owns the whole connection + trust bundle: its `base_url`,
//!   `trusted_measurements` (JSON overrides), and `hardware_root_ca` /
//!   `hardware_intermediate_ca` (PEM ARK/ASK overrides). Each is NULL by
//!   default, which means "use the pins baked into this build";
//!   `update_backend` accepts exactly this bundle (and its transport). Its
//!   **role** ([`EidolaRole`]) is fixed: a **gateway** (the seeded row and
//!   any added one: anonymous-credential billing, an attested catalog) or a
//!   **direct engine** (one inference node reached with its bearer token,
//!   no account and no credits; its URL is its own, and its default pins are
//!   the engine pins compiled into this build).
//! - `local` — on-device models (singleton): the models the reader added
//!   (downloads under `<data_dir>/models`, and files found elsewhere — Ollama,
//!   LM Studio, the Hugging Face cache, a folder; see `local_models`), served
//!   by llama.cpp engines Eidola manages. No account required.
//! - `openai` — any OpenAI-compatible HTTP server the user configures:
//!   a self-hosted vLLM/llama.cpp/Ollama box, or a conventional provider
//!   the user chooses to trust without confidential-computing guarantees.
//!   Plain HTTPS + optional bearer key; no credential spend.
//!
//! The planned self-hosted-device routing (an Eidola instance on your own
//! Mac serving your phone) slots in as a future kind: one enum variant, one
//! transport arm in `prepare_turn`, the same row shape — the registry,
//! model references, picker grouping, and forensics all already fit it.
//!
//! ## Model references
//!
//! One rule, uniformly applied: a model selection is
//! `<model>@<backend-id>`, parsed at the **last** `@` (backend ids are
//! validated to `[a-z0-9-]`, so the split is unambiguous even for
//! Ollama-style `name:tag` or HF-style `org/model` ids). The single sugar:
//! `eidola`, being the default backend, may be written bare — `<tag>`
//! means `<tag>@eidola`, and [`qualified_model_id`] keeps the bare
//! form canonical so the common case reads clean everywhere (config,
//! action rows, the CLI). Every other backend — the local singleton
//! included — always spells its models qualified (`<slug>@local`). An Eidola
//! model reference may carry a digest (`tag@sha256:<hex>`, a pin; see
//! `model_catalog`), which holds an `@` of its own: [`parse_model_ref`] never
//! reads a digest as a backend id, and [`qualified_model_id`] always spells a
//! pin qualified, `tag@sha256:<hex>@eidola`.
//!
//! ## Forensics
//!
//! `request.backend_id` records which backend serviced each request. Rows
//! are soft-removed (`removed_at`), never deleted, so that reference stays
//! resolvable forever; re-adding a backend with the same id revives the row.

use serde::{Deserialize, Serialize};

use crate::changes::Change;
use crate::db;
use crate::error::AppError;
use crate::{Inner, ModelCapabilities, ModelInfo, now_ms};

/// The reserved singleton backend ids.
pub const EIDOLA_BACKEND_ID: &str = "eidola";
pub const LOCAL_BACKEND_ID: &str = "local";

/// The kind of a configured backend. See the module docs for semantics.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BackendKind {
    /// The confidential Eidola service (singleton).
    Eidola,
    /// On-device models served by managed llama.cpp engines (singleton).
    Local,
    /// A user-configured OpenAI-compatible server.
    OpenAi,
}

impl BackendKind {
    pub fn as_str(self) -> &'static str {
        match self {
            BackendKind::Eidola => "eidola",
            BackendKind::Local => "local",
            BackendKind::OpenAi => "openai",
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "eidola" => Some(BackendKind::Eidola),
            "local" => Some(BackendKind::Local),
            "openai" => Some(BackendKind::OpenAi),
            _ => None,
        }
    }

    /// Whether this kind serves models through locally managed llama.cpp
    /// engines (vs. a remote catalog fetch).
    pub fn is_engine_backed(self) -> bool {
        matches!(self, BackendKind::Local)
    }
}

/// What an Eidola backend is: a gateway, or one inference node reached
/// directly. Fixed for the row's life (the schema's `backend_role_is_fixed`).
/// **Serialized by the local control protocol** ([`crate::ipc`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EidolaRole {
    /// An Eidola gateway: an account, a wallet of anonymous credits, and its
    /// attested catalog of models.
    Gateway,
    /// An Eidola inference node (`eidola-server-engine`) reached directly:
    /// its bearer token authenticates, nothing is billed, and the one model
    /// it serves must be a compiled catalog row.
    Engine,
}

impl EidolaRole {
    pub fn as_str(self) -> &'static str {
        match self {
            EidolaRole::Gateway => "gateway",
            EidolaRole::Engine => "engine",
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "gateway" => Some(EidolaRole::Gateway),
            "engine" => Some(EidolaRole::Engine),
            _ => None,
        }
    }

    /// The role a row states: `None` for every kind but `eidola`.
    pub(crate) fn of_row(row: &db::BackendRow) -> Result<Option<Self>, AppError> {
        match row.role.as_deref() {
            None => Ok(None),
            Some(role) => Self::parse(role)
                .map(Some)
                .ok_or_else(|| AppError::Database {
                    message: format!("unknown backend role `{role}` for `{}`", row.id),
                }),
        }
    }
}

/// A direct engine's bearer token. Secret: printed redacted, scrubbed when
/// dropped, stored beside the backend row (never on it) and never read back
/// over the control socket.
#[derive(Clone)]
pub struct EngineToken(zeroize::Zeroizing<String>);

impl EngineToken {
    /// Wrap a token, refusing one outside the shape an engine boots with
    /// (`eidola_common::engine_deployment::is_gateway_token`: visible ASCII,
    /// bounded length), without echoing it.
    pub fn new(token: String) -> Result<Self, AppError> {
        let token = zeroize::Zeroizing::new(token);
        if !eidola_common::engine_deployment::is_gateway_token(token.trim()) {
            return Err(AppError::Config {
                message: "an engine token is 16 to 1024 visible ASCII characters".into(),
            });
        }
        Ok(Self(zeroize::Zeroizing::new(token.trim().to_string())))
    }

    /// A token read back from the database, as it was stored.
    pub(crate) fn stored(token: String) -> Self {
        Self(zeroize::Zeroizing::new(token))
    }

    /// The token itself, for the one header it travels in.
    pub(crate) fn expose(&self) -> &str {
        &self.0
    }
}

impl std::fmt::Debug for EngineToken {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("EngineToken(<redacted>)")
    }
}

/// A way requests are carried to a backend: what a backend's setting
/// resolves to ([`TransportSetting::resolve`]), and what the profile's
/// transport, which a backend set to [`TransportSetting::Default`] follows,
/// is.
///
/// **A transport is all or nothing for its backend, with no fallback.** With
/// [`Self::Tor`] or [`Self::Socks5h`], every request to a backend that
/// resolves to it goes that way: for the Eidola backend a turn's, the
/// catalog's, the account's, issuance, provisioning, recovery, a chore's and
/// the local proxy's; for an external one its turns, chores, catalog and
/// proxied requests. The updater follows the profile's transport. A request
/// whose backend resolves to one can only be carried by that transport's
/// dialer: a dial it cannot complete fails the request, and nothing falls
/// back to a direct connection.
///
/// **Serialized by the local control protocol** ([`crate::ipc`]) and stored
/// by [`Self::as_str`]. [`Self::Socks5h`] carries no settings: its pool is
/// the profile's ([`crate::socks`]), one for every backend that resolves to
/// it.
#[derive(Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
#[non_exhaustive]
pub enum BackendTransport {
    /// A connection from this machine (or, on a core with a host's network,
    /// the host's socket).
    #[default]
    Direct,
    /// Tor: requests on circuits of their client's own isolation group,
    /// names resolved by the exit, no fallback. Desktop builds only: a core
    /// on a host's network, and the wasm32 build, refuse it
    /// ([`AppError::TransportUnsupported`]).
    Tor,
    /// The profile's pool of SOCKS5 proxies ([`crate::socks`]): each
    /// isolation group through one proxy of the pool, names resolved by the
    /// proxy, no fallback. Desktop builds only, as Tor.
    Socks5h,
}

impl BackendTransport {
    /// The column's spelling.
    pub fn as_str(&self) -> &'static str {
        match self {
            BackendTransport::Direct => "direct",
            BackendTransport::Tor => "tor",
            BackendTransport::Socks5h => "socks5h",
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "direct" => Some(BackendTransport::Direct),
            "tor" => Some(BackendTransport::Tor),
            "socks5h" => Some(BackendTransport::Socks5h),
            _ => None,
        }
    }

    /// Whether requests carried this way leave from this machine's own
    /// address.
    pub fn is_direct(&self) -> bool {
        matches!(self, BackendTransport::Direct)
    }

    /// The profile's transport as stored: no row is `direct`, and a value
    /// this build does not know is a database error, never read as some
    /// other transport.
    pub(crate) fn of_setting(stored: Option<&str>) -> Result<Self, AppError> {
        match stored {
            None => Ok(BackendTransport::Direct),
            Some(s) => Self::parse(s).ok_or_else(|| AppError::Database {
                message: format!("unknown transport `{s}` in the network settings"),
            }),
        }
    }
}

impl std::fmt::Display for BackendTransport {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

/// What a backend's row says its requests are carried over: the profile's
/// transport, or one of its own.
///
/// **The Eidola backend follows the profile's transport by default; an
/// external backend is reached directly by default** and follows it only
/// when it is set to [`Self::Default`]: turning Tor on for the profile never
/// moves an OpenAI-compatible server the reader configured onto Tor unasked.
/// The local engines run on this machine and are always direct. An external backend reached any way but directly must be an
/// `https` URL on a public host ([`check_external_target`]).
///
/// **Serialized by the local control protocol** ([`crate::ipc`]) and stored
/// in the row by [`Self::as_str`].
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(tag = "setting", content = "transport", rename_all = "snake_case")]
#[non_exhaustive]
pub enum TransportSetting {
    /// Follow the profile's transport (`AppCore::transport_default`).
    Default,
    /// This transport, whatever the profile's.
    Fixed(BackendTransport),
}

impl TransportSetting {
    /// Directly, whatever the profile's transport.
    pub const DIRECT: TransportSetting = TransportSetting::Fixed(BackendTransport::Direct);
    /// Over Tor, whatever the profile's transport.
    pub const TOR: TransportSetting = TransportSetting::Fixed(BackendTransport::Tor);
    /// Through the profile's SOCKS pool, whatever the profile's transport.
    pub const SOCKS5H: TransportSetting = TransportSetting::Fixed(BackendTransport::Socks5h);

    /// **The one resolution rule**: what a backend with this setting is
    /// reached over while the profile's transport is `default`.
    pub fn resolve(&self, default: &BackendTransport) -> BackendTransport {
        match self {
            TransportSetting::Default => default.clone(),
            TransportSetting::Fixed(transport) => transport.clone(),
        }
    }

    /// The row's spelling.
    pub fn as_str(&self) -> &'static str {
        match self {
            TransportSetting::Default => "default",
            TransportSetting::Fixed(transport) => transport.as_str(),
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "default" => Some(TransportSetting::Default),
            other => BackendTransport::parse(other).map(TransportSetting::Fixed),
        }
    }

    /// A row's setting, read strictly: a value this build does not know is
    /// a database error, never read as some other transport.
    pub(crate) fn of_row(row: &db::BackendRow) -> Result<Self, AppError> {
        Self::parse(&row.transport).ok_or_else(|| AppError::Database {
            message: format!(
                "unknown transport `{}` for backend `{}`",
                row.transport, row.id
            ),
        })
    }
}

impl std::fmt::Display for TransportSetting {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Why an external backend cannot be reached over a transport other than a
/// direct connection.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TransportTargetRefusal {
    /// Its URL is not `https`: the transport's exit is a party of its own,
    /// and nothing but TLS keeps the prompt and the API key from it.
    NotHttps,
    /// Its host is this machine or its local network (a loopback, private,
    /// link-local or unspecified address, `localhost` or a `.local` name):
    /// a relay cannot reach it, and asking one to would tell it what is on
    /// the reader's network.
    LocalHost,
    /// It has no URL, or one that does not parse.
    NoUrl,
}

impl std::fmt::Display for TransportTargetRefusal {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            TransportTargetRefusal::NotHttps => "its URL must be https://",
            TransportTargetRefusal::LocalHost => {
                "its host is this machine or the local network, which is reached only directly"
            }
            TransportTargetRefusal::NoUrl => "it has no valid URL",
        })
    }
}

/// Whether an external backend at `base_url` may be reached over
/// `transport`: anything may be reached directly; any other transport needs
/// an `https` URL whose host is neither this machine nor its local network.
/// Checked when a setting or a URL is written and again whenever a client is
/// built, since the profile's transport can change under a row.
pub(crate) fn check_external_target(
    transport: &BackendTransport,
    base_url: Option<&str>,
) -> Result<(), AppError> {
    if transport.is_direct() {
        return Ok(());
    }
    let refused = |refusal| AppError::TransportTargetRefused {
        transport: transport.clone(),
        refusal,
    };
    let url = base_url
        .and_then(|u| url::Url::parse(u.trim()).ok())
        .ok_or_else(|| refused(TransportTargetRefusal::NoUrl))?;
    if url.scheme() != "https" {
        return Err(refused(TransportTargetRefusal::NotHttps));
    }
    let Some(host) = url.host() else {
        return Err(refused(TransportTargetRefusal::NoUrl));
    };
    if host_is_local(host) {
        return Err(refused(TransportTargetRefusal::LocalHost));
    }
    Ok(())
}

/// An OpenAI-compatible backend always has an `http` or `https` address.
fn check_openai_url(base_url: Option<&str>) -> Result<(), AppError> {
    let url = base_url.unwrap_or("").trim();
    if url.starts_with("http://") || url.starts_with("https://") {
        return Ok(());
    }
    Err(AppError::Config {
        message: "an OpenAI-compatible backend needs a base URL (http:// or https://)".into(),
    })
}

/// Whether `host` is this machine or its local network, as
/// [`check_external_target`] judges a non-direct target: a loopback, private,
/// shared, link-local, unspecified or broadcast address (an IPv4-mapped one
/// included), `localhost`, `local` and names under either. The pipe client
/// holds every redirect hop of an external backend's non-direct client to it.
pub(crate) fn host_is_local(host: url::Host<&str>) -> bool {
    match host {
        url::Host::Domain(name) => {
            let name = name.trim_end_matches('.').to_ascii_lowercase();
            name == "localhost"
                || name.ends_with(".localhost")
                || name == "local"
                || name.ends_with(".local")
        }
        url::Host::Ipv4(ip) => ipv4_is_local(ip),
        url::Host::Ipv6(ip) => match ip.to_ipv4_mapped() {
            Some(v4) => ipv4_is_local(v4),
            None => {
                let first = ip.segments()[0];
                ip.is_loopback()
                    || ip.is_unspecified()
                    // Unique local, fc00::/7.
                    || (first & 0xfe00) == 0xfc00
                    // Link-local, fe80::/10.
                    || (first & 0xffc0) == 0xfe80
            }
        },
    }
}

/// The profile's transport, as stored ([`BackendTransport::of_setting`]).
pub(crate) async fn transport_default(
    conn: &turso::Connection,
) -> Result<BackendTransport, AppError> {
    BackendTransport::of_setting(db::get_network_transport(conn).await?.as_deref())
}

/// How the profile reaches the network: its transport, and the SOCKS pool a
/// `socks5h` resolution draws its proxies from. Read in one place
/// ([`network`]), so a client's dialer is drawn from the pool its identity
/// names.
#[derive(Clone)]
pub(crate) struct Network {
    /// The profile's transport ([`transport_default`]).
    pub(crate) transport: BackendTransport,
    /// The SOCKS pool.
    pub(crate) socks: crate::socks::SocksPool,
}

impl Network {
    /// What a connection carried over `transport` is, as one value: the
    /// transport's name, and for `socks5h` the pool's digest — part of a
    /// prefix-cache key's trust domain and of a client's identity, so a key
    /// never travels two ways or through two pools, and a client or a kept
    /// dialer made for one pool is never used for another.
    pub(crate) fn identity(&self, transport: &BackendTransport) -> String {
        match transport {
            BackendTransport::Socks5h => format!("socks5h:{}", self.socks.digest()),
            other => other.as_str().to_string(),
        }
    }
}

/// Every live Eidola backend's prefix-cache trust domain as it resolves now,
/// by id.
pub(crate) async fn eidola_domains(
    conn: &turso::Connection,
) -> Result<std::collections::BTreeMap<String, String>, AppError> {
    let network = network(conn).await?;
    let mut out = std::collections::BTreeMap::new();
    for row in crate::accounts::eidola_backends(conn).await? {
        let domain =
            crate::EidolaResolved::from_row(&row.id, Some(&row), &network)?.cache_trust_domain();
        out.insert(row.id, domain);
    }
    Ok(out)
}

/// Inside the caller's transaction, after a write to what backends resolve
/// through (the profile's transport, the SOCKS pool): forget each Eidola
/// backend's keys outside the trust domain it resolves to now. Returns how
/// many were forgotten and the backends whose domain is not the one `before`
/// recorded — the backends that resolve through what was written, whose
/// pooled clients the caller retires.
pub(crate) async fn forget_keys_outside_current_domains(
    conn: &turso::Connection,
    before: &std::collections::BTreeMap<String, String>,
) -> Result<(u64, Vec<String>), AppError> {
    let mut forgotten = 0;
    let mut moved = Vec::new();
    for (backend, domain) in eidola_domains(conn).await? {
        forgotten += db::forget_cache_keys_outside(conn, &backend, &domain).await?;
        if before.get(&backend) != Some(&domain) {
            moved.push(backend);
        }
    }
    Ok((forgotten, moved))
}

/// The profile's transport and SOCKS pool, as stored.
pub(crate) async fn network(conn: &turso::Connection) -> Result<Network, AppError> {
    Ok(Network {
        transport: transport_default(conn).await?,
        socks: socks_pool(conn).await?,
    })
}

/// The SOCKS pool, as stored: a value this build does not know is a
/// database error, never read as something else.
pub(crate) async fn socks_pool(
    conn: &turso::Connection,
) -> Result<crate::socks::SocksPool, AppError> {
    use crate::socks::{SocksCredentials, SocksEndpoint, SocksPreset, SocksProvider, SocksProxy};
    let bad = |what: String| AppError::Database {
        message: format!("the SOCKS pool holds {what}"),
    };
    let mut proxies = Vec::new();
    for row in db::list_socks_proxies(conn).await? {
        let port = u16::try_from(row.port).map_err(|_| bad(format!("port {}", row.port)))?;
        proxies.push(SocksProxy {
            endpoint: SocksEndpoint {
                host: row.host,
                port,
            },
            credentials: match (row.username, row.password) {
                (Some(username), Some(password)) => Some(SocksCredentials { username, password }),
                _ => None,
            },
        });
    }
    let stored = db::get_socks_preset(conn).await?;
    let preset = match stored.provider.as_deref() {
        None => None,
        Some(name) => Some(SocksPreset {
            provider: SocksProvider::parse(name)
                .ok_or_else(|| bad(format!("an unknown provider `{name}`")))?,
            countries: match stored.countries.as_deref() {
                Some(json) => serde_json::from_str(json)
                    .map_err(|e| bad(format!("unreadable countries: {e}")))?,
                None => Vec::new(),
            },
        }),
    };
    Ok(crate::socks::SocksPool::new(
        proxies,
        preset,
        stored.refreshed_at,
    ))
}

/// **What `row`'s requests are carried over**: its setting, resolved against
/// the profile's transport (`default`). Every client, a pooled client's
/// identity, a prefix-cache key's trust domain and the question of whether
/// Tor is in use read a backend's transport through this, and nothing reads
/// the row's column any other way.
pub(crate) fn resolved_transport(
    row: &db::BackendRow,
    default: &BackendTransport,
) -> Result<BackendTransport, AppError> {
    Ok(TransportSetting::of_row(row)?.resolve(default))
}

/// Loopback, RFC 1918 private, link-local, shared (RFC 6598, a carrier's or
/// an overlay network's), unspecified or broadcast.
fn ipv4_is_local(ip: std::net::Ipv4Addr) -> bool {
    let [a, b, ..] = ip.octets();
    ip.is_loopback()
        || ip.is_private()
        || ip.is_link_local()
        || (a == 100 && (b & 0xc0) == 64)
        || ip.is_unspecified()
        || ip.is_broadcast()
}

/// One configured backend, as surfaced to the CLI/GUI. The api key itself
/// is never carried — only whether one is set (replacing it is write-only).
/// **Serialized by the local control protocol** ([`crate::ipc`]): a field
/// rename here is a wire change.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct BackendInfo {
    pub id: String,
    pub kind: BackendKind,
    /// An Eidola backend's role; `None` for every other kind.
    #[serde(default)]
    pub role: Option<EidolaRole>,
    pub display_name: String,
    pub enabled: bool,
    pub base_url: Option<String>,
    pub has_api_key: bool,
    /// Manually pinned model list; `None` = trust the backend's listing.
    pub model_overrides: Option<Vec<String>>,
    /// What its row says its requests are carried over: the profile's
    /// transport, or one of its own.
    pub transport: TransportSetting,
    /// What that resolves to now: what its requests are carried over.
    pub resolved_transport: BackendTransport,
    pub created_at: i64,
}

impl BackendInfo {
    /// The row as surfaced, its transport resolved against the profile's
    /// (`default`).
    pub(crate) fn from_row(
        row: &db::BackendRow,
        default: &BackendTransport,
    ) -> Result<Self, AppError> {
        let kind = BackendKind::parse(&row.kind).ok_or_else(|| AppError::Database {
            message: format!("unknown backend kind `{}` for `{}`", row.kind, row.id),
        })?;
        let setting = TransportSetting::of_row(row)?;
        Ok(BackendInfo {
            id: row.id.clone(),
            kind,
            role: EidolaRole::of_row(row)?,
            display_name: row.display_name.clone(),
            enabled: row.enabled,
            base_url: row.base_url.clone(),
            has_api_key: row.api_key.is_some(),
            model_overrides: parse_overrides(row.model_overrides.as_deref())?,
            transport: setting.clone(),
            resolved_transport: setting.resolve(default),
            created_at: row.created_at,
        })
    }
}

/// What a backend holds that removing it must not lose without being told
/// ([`crate::db::backend_holdings`]): a linked account, whose secret may be
/// the only copy, and the wallet rows its gateway issued. Only an Eidola
/// backend can hold any. **Carried by [`crate::error::AppError`]'s
/// refusals, so serialized by the local control protocol**: a field rename
/// is a wire change.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct BackendHoldings {
    /// An account is linked.
    pub account: bool,
    /// Credits in credentials neither spent nor expired.
    pub active_credits: i64,
    /// Credentials whose spend has not settled: a request in flight, or a
    /// hold whose refund is still to be asked for.
    pub spending: i64,
    /// Issuances whose answer never arrived, which may already have been
    /// paid for.
    pub pending_issuances: i64,
    /// Every wallet row the backend's gateway issued or this client spent,
    /// spent and expired ones included.
    pub wallet_rows: i64,
}

impl BackendHoldings {
    /// Whether there is anything a removal would put out of reach.
    pub fn holds_anything(&self) -> bool {
        self.account || self.wallet_rows > 0
    }

    /// The holdings in a phrase, for an error's sentence: what is held,
    /// largest concern first.
    pub fn describe(&self) -> String {
        let mut parts = Vec::new();
        if self.account {
            parts.push("a linked account".to_string());
        }
        if self.active_credits > 0 {
            parts.push(format!("{} credits", self.active_credits));
        }
        if self.spending > 0 {
            parts.push(format!("{} credential(s) in flight", self.spending));
        }
        if self.pending_issuances > 0 {
            parts.push(format!("{} unanswered issuance(s)", self.pending_issuances));
        }
        if parts.len() == usize::from(self.account) && self.wallet_rows > 0 {
            parts.push("its wallet's history".to_string());
        }
        if parts.is_empty() {
            "nothing".to_string()
        } else {
            parts.join(", ")
        }
    }
}

/// What a caller removing a backend says it knows
/// ([`crate::AppCore::remove_backend_keeping_holdings`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Removal {
    /// Remove it only if it holds nothing; otherwise refuse with
    /// [`crate::error::AppError::BackendHeld`] and write nothing.
    HoldingNothing,
    /// Remove it whatever it holds. Its account and wallet stay in the
    /// database, out of reach until it is restored.
    KeepingHoldings,
}

/// A parsed model selection: which backend, and the model id the backend
/// itself understands (the *wire* model).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ModelRef {
    pub backend_id: String,
    pub model: String,
}

/// Parse a model selection string: `<model>@<backend>` splits at the last
/// `@`; a bare selection routes to `eidola` (the default backend's sugar).
/// Pure and infallible — whether the backend *exists* is the router's
/// question, not the parser's.
///
/// **A digest is never a backend.** An Eidola pin, `tag@sha256:<hex>`, holds
/// an `@` of its own; what follows the last `@` there starts with the digest
/// prefix, which no backend id can (backend ids are `[a-z0-9-]`), so a
/// selection whose tail is a digest is an Eidola model whole. Qualified,
/// `tag@sha256:<hex>@eidola`, the last `@` is the backend's as usual.
pub fn parse_model_ref(selection: &str) -> ModelRef {
    if let Some(at) = selection.rfind('@') {
        let (model, backend) = selection.split_at(at);
        let backend = &backend[1..];
        if !model.is_empty()
            && !backend.is_empty()
            && !backend.starts_with(eidola_common::model_reference::DIGEST_PREFIX)
        {
            return ModelRef {
                backend_id: backend.to_string(),
                model: model.to_string(),
            };
        }
    }
    ModelRef {
        backend_id: EIDOLA_BACKEND_ID.to_string(),
        model: selection.to_string(),
    }
}

/// The canonical selection string for a (model, backend) pair — the inverse
/// of [`parse_model_ref`]. Eidola models stay bare (the default backend's
/// sugar) unless they carry an `@` of their own: a pin, `tag@sha256:<hex>`,
/// is always spelled qualified, `tag@sha256:<hex>@eidola`, so no reader of the
/// selection has to know the digest rule to split it. Every other backend's
/// models are spelled qualified.
pub fn qualified_model_id(model: &str, backend_id: &str) -> String {
    if backend_id == EIDOLA_BACKEND_ID && !model.contains('@') {
        model.to_string()
    } else {
        format!("{model}@{backend_id}")
    }
}

/// Validate a user-chosen backend id: lowercase alphanumerics and hyphens,
/// 1–32 chars, not a reserved singleton id. The character set is what makes
/// the `@` split in [`parse_model_ref`] unambiguous.
pub fn validate_backend_id(id: &str) -> Result<(), AppError> {
    if id.is_empty() || id.len() > 32 {
        return Err(AppError::Config {
            message: "backend id must be 1–32 characters".into(),
        });
    }
    if !id
        .chars()
        .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '-')
    {
        return Err(AppError::Config {
            message: "backend id may contain only lowercase letters, digits, and hyphens".into(),
        });
    }
    if id == EIDOLA_BACKEND_ID || id == LOCAL_BACKEND_ID {
        return Err(AppError::Config {
            message: format!("`{id}` is a reserved backend id"),
        });
    }
    Ok(())
}

fn parse_overrides(raw: Option<&str>) -> Result<Option<Vec<String>>, AppError> {
    match raw {
        None => Ok(None),
        Some(text) => serde_json::from_str::<Vec<String>>(text)
            .map(Some)
            .map_err(|e| AppError::Database {
                message: format!("invalid model_overrides JSON: {e}"),
            }),
    }
}

fn overrides_to_json(overrides: Option<&[String]>) -> Option<String> {
    overrides.map(|list| serde_json::to_string(list).expect("string list serializes"))
}

/// Fields for adding (or reviving) an external backend. Kind-specific
/// requirements are validated in [`Inner::add_backend`].
#[derive(Clone, Debug)]
pub struct NewBackend {
    pub id: String,
    pub kind: BackendKind,
    /// Display name; defaults to the id when empty.
    pub display_name: String,
    pub base_url: Option<String>,
    pub api_key: Option<String>,
    pub model_overrides: Option<Vec<String>>,
}

/// Fields for adding (or reviving) a direct engine: an Eidola inference node
/// reached at `base_url`, on this build's engine pins until its trust bundle
/// is overridden. Its token is set beside it
/// ([`crate::AppCore::set_engine_token`]).
#[derive(Clone, Debug)]
pub struct NewEngineBackend {
    pub id: String,
    /// Display name; defaults to the id when empty.
    pub display_name: String,
    pub base_url: String,
}

/// Partial update of an external backend's configuration. `None` leaves the
/// field alone; `Some(None)` clears a nullable field.
#[derive(Clone, Debug, Default)]
pub struct BackendUpdate {
    pub display_name: Option<String>,
    pub base_url: Option<Option<String>>,
    pub api_key: Option<Option<String>>,
    pub model_overrides: Option<Option<Vec<String>>>,
    /// `eidola` only: set/clear the enclave-measurement override list (a JSON
    /// array of `tinfoil_verifier::AllowedMeasurement`).
    /// `Some(None)` reverts to pin.
    pub trusted_measurements: Option<Option<String>>,
    /// `eidola` only: set/clear the PEM ARK certificate override.
    pub hardware_root_ca: Option<Option<String>>,
    /// What its requests are carried over: the profile's transport, or one
    /// of its own (`eidola` and `openai` only; a local engine is always
    /// direct). For the `eidola` row, a change of what it resolves to retires
    /// every pooled client and every prefix-cache key of the backend: the
    /// transport is part of a key's trust domain.
    pub transport: Option<TransportSetting>,
    /// `eidola` only: set/clear the PEM ASK certificate override.
    pub hardware_intermediate_ca: Option<Option<String>>,
}

// ============================================================================
// Inner methods — the operations `AppCore` wraps.
// ============================================================================

impl Inner {
    /// Hold this backend's configuration gate for the whole of one
    /// configuration operation — **its database write and the cleanup that
    /// belongs to it**.
    ///
    /// Those two steps are one operation, and nothing but a critical section
    /// makes that true. Each of these methods commits and then acts on
    /// in-memory state (retiring engines and their reports), so without the
    /// gate an older operation's cleanup can arrive after a newer write has
    /// already settled the row: disable commits, enable commits over it, a
    /// load registers the engine the *final* configuration authorises, and the
    /// disable's cleanup then stops it — a load that reported success, an
    /// enabled backend, and no engine.
    ///
    /// **An in-memory generation cannot replace this.** The cleanup that
    /// should run is the one belonging to the write the database kept, and a
    /// counter bumped either side of the commit orders itself, not the
    /// commits: two operations can bump in one order and commit in the other.
    /// Ordering a generation against the commit means writing it *in* the
    /// transaction — a persisted column, which is a schema change — or
    /// serializing, which is this.
    ///
    /// Holding a lock across a load's work was refused for good reason (an
    /// engine load walks the filesystem, picks a port and spawns a child, and
    /// a configuration edit must not wait on any of that). The reasoning does
    /// not carry here: a configuration operation is one short database
    /// statement plus a synchronous sweep of two in-memory maps, it touches no
    /// filesystem and no subprocess, and the gate is per backend. Loads do not
    /// take it at all — a load that read a stale row is a different axis,
    /// closed by [`crate::local_models::EngineEpoch`].
    pub(crate) async fn lock_backend_config(&self, id: &str) -> tokio::sync::OwnedMutexGuard<()> {
        let gate = {
            let mut gates = self
                .backend_config_gates
                .lock()
                .expect("backend config gates");
            gates.entry(id.to_string()).or_default().clone()
        };
        gate.lock_owned().await
    }

    /// Hold the configuration gate of **every live Eidola backend**, for a
    /// write to what all of them resolve through (the profile's transport, the
    /// SOCKS pool): each one's trust domain moves with it, so the write and
    /// its cleanup of each one's keys and clients must not interleave a write
    /// to that backend's row. Taken in id order, the one order anything holding
    /// more than one gate takes them in, so two such writes cannot deadlock. A
    /// backend added after the list is read is not gated: its row holds no key
    /// or client yet, and the write reads it in its own transaction.
    pub(crate) async fn lock_eidola_configs(
        &self,
    ) -> Result<Vec<tokio::sync::OwnedMutexGuard<()>>, AppError> {
        let conn = self.db_conn().await?;
        let ids: std::collections::BTreeSet<String> = crate::accounts::eidola_backends(&conn)
            .await?
            .into_iter()
            .map(|row| row.id)
            .chain(std::iter::once(EIDOLA_BACKEND_ID.to_string()))
            .collect();
        let mut guards = Vec::with_capacity(ids.len());
        for id in ids {
            guards.push(self.lock_backend_config(&id).await);
        }
        Ok(guards)
    }

    pub(crate) async fn list_backends(&self) -> Result<Vec<BackendInfo>, AppError> {
        let conn = self.db_conn().await?;
        let default = transport_default(&conn).await?;
        let rows = db::list_backends(&conn).await?;
        rows.iter()
            .map(|row| BackendInfo::from_row(row, &default))
            .collect()
    }

    /// The live, *enabled* backend a turn may route through. Distinguishes
    /// the three refusals honestly: unknown, removed, disabled.
    pub(crate) async fn require_backend(
        &self,
        conn: &turso::Connection,
        id: &str,
    ) -> Result<db::BackendRow, AppError> {
        let row = db::get_backend(conn, id)
            .await?
            .ok_or_else(|| AppError::NotConfigured {
                message: format!("no backend named `{id}` is configured"),
            })?;
        if row.removed_at.is_some() {
            return Err(AppError::NotConfigured {
                message: format!("backend `{id}` was removed"),
            });
        }
        if !row.enabled {
            return Err(AppError::NotConfigured {
                message: format!("backend `{id}` is disabled"),
            });
        }
        Ok(row)
    }

    /// Add a backend — an Eidola gateway (kind `eidola`) or an
    /// OpenAI-compatible server (kind `openai`) — or revive a soft-removed
    /// row of the same id and kind that holds nothing (one that still holds
    /// an account or wallet rows is refused with
    /// [`AppError::BackendRestorable`]: [`Self::restore_backend`] brings it
    /// back as it was). Emits [`Change::Backends`].
    ///
    /// **An Eidola gateway starts on this build's pins**: every connection
    /// and trust column NULL, so the compiled-in URL, measurements and
    /// certificates, except a `base_url` given here; each is overridable on
    /// its row afterwards exactly as the seeded row's is. It follows the
    /// profile's transport (`default`), as the seeded row does, and takes no
    /// API key or pinned model list (its models are its attested catalog).
    /// Its models are spelled `<ref>@<id>`; the bare spelling stays the
    /// seeded `eidola` row's.
    pub(crate) async fn add_backend(&self, new: NewBackend) -> Result<BackendInfo, AppError> {
        validate_backend_id(&new.id)?;
        // Taken after validation, so a rejected id allocates no gate. A revive
        // is a configuration write like any other: it must not commit inside
        // another operation's write-and-cleanup.
        let _config = self.lock_backend_config(&new.id).await;
        match new.kind {
            BackendKind::Local => {
                return Err(AppError::Config {
                    message: "the local backend is built in".into(),
                });
            }
            BackendKind::Eidola => {
                if new.api_key.as_deref().is_some_and(|k| !k.trim().is_empty())
                    || new.model_overrides.is_some()
                {
                    return Err(AppError::Config {
                        message: "an Eidola gateway takes no API key or pinned model list: its \
                                  account pays, and its models are its attested catalog"
                            .into(),
                    });
                }
                if let Some(url) = new.base_url.as_deref().map(str::trim)
                    && !(url.starts_with("http://") || url.starts_with("https://"))
                {
                    return Err(AppError::Config {
                        message: "base URL must start with http:// or https://".into(),
                    });
                }
            }
            BackendKind::OpenAi => check_openai_url(new.base_url.as_deref())?,
        }

        let now = now_ms();
        let display_name = if new.display_name.trim().is_empty() {
            new.id.clone()
        } else {
            new.display_name.trim().to_string()
        };
        let row = db::BackendRow {
            id: new.id.clone(),
            kind: new.kind.as_str().to_string(),
            display_name,
            enabled: true,
            base_url: new
                .base_url
                .map(|u| u.trim().trim_end_matches('/').to_string())
                .filter(|u| !u.is_empty()),
            api_key: new.api_key.filter(|k| !k.trim().is_empty()),
            model_overrides: overrides_to_json(new.model_overrides.as_deref()),
            // An Eidola gateway starts on this build's pins and certificates;
            // an external backend never carries a trust bundle.
            trusted_measurements: None,
            hardware_root_ca: None,
            hardware_intermediate_ca: None,
            // An Eidola gateway follows the profile's transport, as the seeded
            // row does. An external backend is reached directly until the
            // reader sets otherwise: turning Tor on for the profile never
            // moves it unasked.
            transport: match new.kind {
                BackendKind::Eidola => TransportSetting::Default,
                _ => TransportSetting::DIRECT,
            }
            .as_str()
            .to_string(),
            role: (new.kind == BackendKind::Eidola)
                .then(|| EidolaRole::Gateway.as_str().to_string()),
            engine_token: None,
            created_at: now,
            updated_at: now,
            removed_at: None,
        };
        let conn = self.db_conn().await?;
        db::insert_backend(&conn, &row).await?;
        // A revived row may have been reached over Tor before its removal.
        self.forget_external_dialers(Some(&row.id));
        self.announce_backend_write(&conn).await;
        BackendInfo::from_row(&row, &transport_default(&conn).await?)
    }

    /// Add a direct engine ([`NewEngineBackend`]), or revive a soft-removed
    /// engine of the same id with this configuration (its old token goes
    /// with the old configuration). It starts on this build's engine pins and
    /// certificates (every trust column NULL), reached over the profile's
    /// transport, with no token: requests to it are refused until one is set.
    /// Its one model is spelled `<tag>@<id>`. Emits [`Change::Backends`].
    pub(crate) async fn add_engine_backend(
        &self,
        new: NewEngineBackend,
    ) -> Result<BackendInfo, AppError> {
        validate_backend_id(&new.id)?;
        let _config = self.lock_backend_config(&new.id).await;
        let base_url = new.base_url.trim().trim_end_matches('/').to_string();
        if !(base_url.starts_with("https://") || base_url.starts_with("http://")) {
            return Err(AppError::Config {
                message: "a direct engine needs its base URL (https://)".into(),
            });
        }
        let now = now_ms();
        let display_name = if new.display_name.trim().is_empty() {
            new.id.clone()
        } else {
            new.display_name.trim().to_string()
        };
        let row = db::BackendRow {
            id: new.id.clone(),
            kind: BackendKind::Eidola.as_str().to_string(),
            display_name,
            enabled: true,
            base_url: Some(base_url),
            api_key: None,
            model_overrides: None,
            trusted_measurements: None,
            hardware_root_ca: None,
            hardware_intermediate_ca: None,
            transport: TransportSetting::Default.as_str().to_string(),
            role: Some(EidolaRole::Engine.as_str().to_string()),
            engine_token: None,
            created_at: now,
            updated_at: now,
            removed_at: None,
        };
        let conn = self.db_conn().await?;
        db::insert_backend(&conn, &row).await?;
        // On the compiled pins an engine is a backend the catalog describes,
        // so adding one moves that set and tells the roster.
        self.announce_backend_write(&conn).await;
        BackendInfo::from_row(&row, &transport_default(&conn).await?)
    }

    /// Set (`Some`) or clear (`None`) direct engine `id`'s token, under its
    /// configuration gate. Refused for any backend but a live direct engine.
    /// Its pooled clients are retired: none of them may carry another token's
    /// requests. Emits [`Change::Backends`].
    pub(crate) async fn set_engine_token(
        &self,
        id: &str,
        token: Option<EngineToken>,
    ) -> Result<(), AppError> {
        let _config = self.lock_backend_config(id).await;
        let conn = self.db_conn().await?;
        let row = db::get_backend(&conn, id)
            .await?
            .filter(|r| r.removed_at.is_none())
            .ok_or_else(|| AppError::NotConfigured {
                message: format!("no backend named `{id}` is configured"),
            })?;
        if EidolaRole::of_row(&row)? != Some(EidolaRole::Engine) {
            return Err(AppError::Config {
                message: format!(
                    "backend `{id}` is not a direct engine: only an engine has a token"
                ),
            });
        }
        db::set_engine_token(&conn, id, token.as_ref(), now_ms()).await?;
        self.client_pool.retire_backend(id);
        self.announce_backend_write(&conn).await;
        Ok(())
    }

    /// Enable/disable any backend, singletons included — disabling `eidola`
    /// is exactly the "no account, on-device only" configuration.
    pub(crate) async fn set_backend_enabled(
        &self,
        id: &str,
        enabled: bool,
    ) -> Result<(), AppError> {
        let _config = self.lock_backend_config(id).await;
        let conn = self.db_conn().await?;
        if !db::set_backend_enabled(&conn, id, enabled, now_ms()).await? {
            return Err(AppError::NotConfigured {
                message: format!("no backend named `{id}` is configured"),
            });
        }
        if !enabled {
            // A disabled backend cannot serve a turn, so none of its engines
            // may keep running, and no client kept for one of its lineages
            // may stay open.
            if id == LOCAL_BACKEND_ID {
                self.retire_engines().await;
            }
            self.client_pool.retire_backend(id);
        }
        self.announce_backend_write(&conn).await;
        Ok(())
    }

    /// Update a backend's configuration. Per-kind field validation: the
    /// `eidola` row accepts exactly its connection + trust bundle
    /// (base_url / trusted_measurements / hardware CAs — each clearable back
    /// to NULL = the embedded pin) and its transport; `local` is built in and
    /// accepts nothing; `openai` accepts its own fields but never the trust
    /// bundle, and a transport, judged with its URL
    /// ([`check_external_target`]). Emits [`Change::Backends`] on success.
    pub(crate) async fn update_backend(
        &self,
        id: &str,
        update: BackendUpdate,
    ) -> Result<(), AppError> {
        // Held from the read: the validation below is against this row, and a
        // write landing between the two would be validated against neither.
        let _config = self.lock_backend_config(id).await;
        self.update_backend_locked(id, update).await
    }

    /// [`Self::update_backend`] for a caller already holding `id`'s
    /// configuration gate — one whose update was computed from a read of the
    /// row under it (the trusted-measurement list's read-modify-write).
    pub(crate) async fn update_backend_locked(
        &self,
        id: &str,
        update: BackendUpdate,
    ) -> Result<(), AppError> {
        let conn = self.db_conn().await?;
        let row = db::get_backend(&conn, id)
            .await?
            .filter(|r| r.removed_at.is_none())
            .ok_or_else(|| AppError::NotConfigured {
                message: format!("no backend named `{id}` is configured"),
            })?;
        let kind = BackendKind::parse(&row.kind).ok_or_else(|| AppError::Database {
            message: format!("unknown backend kind `{}`", row.kind),
        })?;
        let default = transport_default(&conn).await?;

        let touches_trust = update.trusted_measurements.is_some()
            || update.hardware_root_ca.is_some()
            || update.hardware_intermediate_ca.is_some();
        let touches_external = update.display_name.is_some()
            || update.api_key.is_some()
            || update.model_overrides.is_some();

        match kind {
            BackendKind::Local => {
                return Err(AppError::Config {
                    message: format!("backend `{id}` is built in — only enable/disable applies"),
                });
            }
            BackendKind::Eidola => {
                // A direct engine's URL is its own: there is no pin to clear
                // it back to.
                if EidolaRole::of_row(&row)? == Some(EidolaRole::Engine)
                    && matches!(update.base_url, Some(None))
                {
                    return Err(AppError::Config {
                        message: format!(
                            "backend `{id}` is a direct engine, whose base URL is its own: set \
                             another, or remove the backend"
                        ),
                    });
                }
                // The eidola row is the confidential service's connection +
                // trust bundle — nothing else lives on it.
                if touches_external {
                    return Err(AppError::Config {
                        message: "the eidola backend accepts only connection and trust settings \
                                  (base URL, trusted measurements, hardware CAs)"
                            .into(),
                    });
                }
                if let Some(Some(url)) = update.base_url.as_ref() {
                    let url = url.trim();
                    if !(url.starts_with("http://") || url.starts_with("https://")) {
                        return Err(AppError::Config {
                            message: "base URL must start with http:// or https://".into(),
                        });
                    }
                }
                // Refused before anything is written where this core has no
                // way to carry it, so a row never says a transport its core
                // cannot honour.
                if let Some(setting) = update.transport.as_ref() {
                    self.check_transport_supported(&setting.resolve(&default))?;
                }
            }
            BackendKind::OpenAi => {
                // The address is the server's own, with no pin to clear it
                // back to: the rule `add_backend` holds a new one to.
                if let Some(url) = update.base_url.as_ref() {
                    check_openai_url(url.as_deref())?;
                }
                // An external backend reached any way but directly needs an
                // https URL on a public host, judged against the setting and
                // the URL as they will stand after this write.
                if update.transport.is_some() || update.base_url.is_some() {
                    let setting = match update.transport.as_ref() {
                        Some(setting) => setting.clone(),
                        None => TransportSetting::of_row(&row)?,
                    };
                    let resolved = setting.resolve(&default);
                    self.check_transport_supported(&resolved)?;
                    let url = match update.base_url.as_ref() {
                        Some(url) => url.as_deref().map(|u| u.trim()),
                        None => row.base_url.as_deref(),
                    };
                    check_external_target(&resolved, url)?;
                }
                // The trust bundle is the eidola row's alone.
                if touches_trust {
                    return Err(AppError::Config {
                        message: "trusted measurements and hardware CAs apply only to the eidola \
                                  backend"
                            .into(),
                    });
                }
            }
        }

        let overrides_json = update
            .model_overrides
            .map(|o| overrides_to_json(o.as_deref()));
        // **One transaction: the configuration and the keys it invalidates.**
        // A prefix-cache key never outlives the trust domain it was minted
        // under — every key is bound to the digest of the eidola endpoint and
        // trust bundle, and a mismatch rotates it at the next claim — and this
        // is the belt to that brace: a write that changes the domain forgets
        // every key from another one in the same transaction, read back from
        // the row as written. So the configuration never commits without its
        // cleanup, and a failure in either leaves both as they were and is
        // reported with nothing to announce. A write that changed nothing
        // keeps every key.
        let (updated, forgotten) = db::write_tx(&conn, async {
            let updated = db::update_backend_config(
                &conn,
                id,
                update.display_name.as_deref(),
                update
                    .base_url
                    .as_ref()
                    .map(|o| o.as_deref().map(|u| u.trim().trim_end_matches('/'))),
                update
                    .api_key
                    .as_ref()
                    .map(|o| o.as_deref().filter(|k| !k.trim().is_empty())),
                overrides_json.as_ref().map(|o| o.as_deref()),
                update
                    .trusted_measurements
                    .as_ref()
                    .map(|o| o.as_deref().filter(|m| !m.is_empty())),
                update.hardware_root_ca.as_ref().map(|o| o.as_deref()),
                update
                    .hardware_intermediate_ca
                    .as_ref()
                    .map(|o| o.as_deref()),
                update.transport.as_ref().map(TransportSetting::as_str),
                now_ms(),
            )
            .await?;
            if !updated || kind != BackendKind::Eidola {
                return Ok((updated, 0));
            }
            #[cfg(feature = "test-support")]
            if self
                .test
                .fail_cache_key_cleanup
                .load(std::sync::atomic::Ordering::Relaxed)
            {
                return Err(AppError::Database {
                    message: "injected failure forgetting prefix-cache keys".into(),
                });
            }
            let current = db::get_backend(&conn, id).await?;
            let network = network(&conn).await?;
            let domain = crate::EidolaResolved::from_row(id, current.as_ref(), &network)?
                .cache_trust_domain();
            Ok((
                true,
                db::forget_cache_keys_outside(&conn, id, &domain).await?,
            ))
        })
        .await?;
        if !updated {
            return Err(AppError::NotConfigured {
                message: format!("no backend named `{id}` is configured"),
            });
        }
        // **No pooled client outlives the configuration it was built under**
        // (`crate::client_pool`): every client kept for one of this
        // backend's lineages was built from its row's connection + trust
        // bundle as it stood, so a write to that row retires all of them, and
        // the next request of each of those lineages opens a fresh client
        // under the row as written. Another backend's clients were built from
        // its own row and stay.
        if kind == BackendKind::Eidola {
            self.client_pool.retire_backend(id);
        }
        // An external backend's kept dialer belongs to the transport and URL
        // it was made for.
        if kind == BackendKind::OpenAi && (update.transport.is_some() || update.base_url.is_some())
        {
            self.forget_external_dialers(Some(id));
        }
        if update.transport.is_some() {
            self.transport_changed().await;
        }
        if forgotten > 0 {
            db::truncate_log_after_forgetting_keys(&conn).await;
        }
        self.announce_backend_write(&conn).await;
        Ok(())
    }

    /// Set the profile's transport: what the Eidola backend (while its row
    /// says `default`), every external backend set to follow it, and the
    /// updater are reached over.
    ///
    /// **A change is a change of every backend that follows it**, and is
    /// treated exactly as a write of each of those rows would be: in one
    /// transaction with the setting, every prefix-cache key outside its
    /// Eidola backend's trust domain as it resolves now is forgotten; every
    /// pooled client of an Eidola backend whose trust domain moved, and every
    /// external backend's kept dialer, is retired; and Tor, if nothing
    /// resolves to it any longer, is put to sleep.
    /// Nothing is refused for an external backend that follows the setting:
    /// one that cannot be reached over the new transport (an `http` or local
    /// URL) fails each request with [`AppError::TransportTargetRefused`]
    /// until it is reached directly again. Refused with
    /// [`AppError::TransportUnsupported`], before anything is written, where
    /// this core cannot carry `transport`. Emits [`Change::Backends`] when it
    /// changed: what backends resolve to moved.
    pub(crate) async fn set_transport_default(
        &self,
        transport: BackendTransport,
    ) -> Result<(), AppError> {
        self.check_transport_supported(&transport)?;
        // Every Eidola backend's gate: each one's trust domain is a function
        // of this setting as much as of its row.
        let _config = self.lock_eidola_configs().await?;
        let conn = self.db_conn().await?;
        let written = db::write_tx(&conn, async {
            if transport_default(&conn).await? == transport {
                return Ok(None);
            }
            let before = eidola_domains(&conn).await?;
            db::set_network_transport(&conn, transport.as_str(), now_ms()).await?;
            Ok(Some(
                forget_keys_outside_current_domains(&conn, &before).await?,
            ))
        })
        .await?;
        let Some((forgotten, moved)) = written else {
            return Ok(());
        };
        for backend in &moved {
            self.client_pool.retire_backend(backend);
        }
        self.forget_external_dialers(None);
        self.transport_changed().await;
        if forgotten > 0 {
            db::truncate_log_after_forgetting_keys(&conn).await;
        }
        self.bus.emit(Change::Backends);
        Ok(())
    }

    /// Soft-remove a backend the reader added (forensic rows keep their
    /// target); the seeded `eidola` and `local` rows are built in and can only
    /// be disabled.
    ///
    /// **A backend holding a linked account or wallet rows is removed only
    /// when `held` says so** ([`Removal::KeepingHoldings`]); otherwise it is
    /// refused with [`AppError::BackendHeld`], decided in the removal's own
    /// transaction, and nothing is written. Either way the account and wallet
    /// stay in the database: a removed backend resolves nothing, so nothing is
    /// sent with them, and [`Self::restore_backend`] brings all of it back.
    ///
    /// The removal takes with it, in its transaction, the backend's proxy
    /// exposure and every prefix-cache key it held (overwritten, the log
    /// emptied after); after it, its pooled clients and proxy lineages and
    /// its kept dialers are retired. Emits [`Change::Backends`]
    /// ([`Change::Participants`] too for a gateway the catalog described,
    /// [`Self::announce_backend_write`]) and [`Change::Proxy`].
    pub(crate) async fn remove_backend(&self, id: &str, held: Removal) -> Result<(), AppError> {
        let _config = self.lock_backend_config(id).await;
        if id == EIDOLA_BACKEND_ID || id == LOCAL_BACKEND_ID {
            return Err(AppError::Config {
                message: format!("backend `{id}` is built in — disable it instead"),
            });
        }
        let conn = self.db_conn().await?;
        let forgotten = match db::remove_backend(&conn, id, held, now_ms()).await? {
            db::RemovalOutcome::Removed { forgotten_keys, .. } => forgotten_keys,
            db::RemovalOutcome::NotLive => {
                return Err(AppError::NotConfigured {
                    message: format!("no backend named `{id}` is configured"),
                });
            }
            db::RemovalOutcome::Held(holdings) => {
                return Err(AppError::BackendHeld {
                    backend: id.to_string(),
                    holdings,
                });
            }
        };
        // Its lineages' clients and the proxy's lineages for it: nothing is
        // sent to a removed backend, and a restore starts each afresh.
        self.client_pool.retire_backend(id);
        self.forget_external_dialers(Some(id));
        self.transport_changed().await;
        if forgotten > 0 {
            db::truncate_log_after_forgetting_keys(&conn).await;
        }
        self.announce_backend_write(&conn).await;
        // The removal took any proxy exposure with it (`db::remove_backend`),
        // so the stored proxy settings moved and every reader of them is stale.
        self.bus.emit(Change::Proxy);
        Ok(())
    }

    /// What `id` holds that a removal would put out of reach
    /// ([`BackendHoldings`]), read now — for a surface asking before it
    /// offers the removal. The removal asks again at its write.
    pub(crate) async fn backend_holdings(&self, id: &str) -> Result<BackendHoldings, AppError> {
        let conn = self.db_conn().await?;
        if db::get_backend(&conn, id).await?.is_none() {
            return Err(AppError::NotConfigured {
                message: format!("no backend named `{id}` is configured"),
            });
        }
        db::backend_holdings(&conn, id).await
    }

    /// **The door back to a removed backend's account and wallet**: bring it
    /// back exactly as it was removed — the same configuration (endpoint,
    /// trust bundle, transport; an external backend's URL, key and models),
    /// so its account and its gateway's credentials are never handed to
    /// another one. It then resolves again: its stranded holds and lost
    /// issuances are asked for at their own gateway, by the provisioner or
    /// the recovery doors. It comes back unexposed to the proxy (the removal
    /// ended that) and with no prefix-cache key. Refused for an id that is
    /// live or unknown. Emits [`Change::Backends`], and
    /// [`Change::Participants`] for a gateway the catalog describes
    /// ([`Self::announce_backend_write`]).
    pub(crate) async fn restore_backend(&self, id: &str) -> Result<BackendInfo, AppError> {
        let _config = self.lock_backend_config(id).await;
        let conn = self.db_conn().await?;
        if !db::restore_backend(&conn, id, now_ms()).await? {
            return Err(AppError::NotConfigured {
                message: match db::get_backend(&conn, id).await? {
                    Some(_) => format!("backend `{id}` was not removed"),
                    None => format!("no backend named `{id}` was ever configured"),
                },
            });
        }
        self.forget_external_dialers(Some(id));
        self.transport_changed().await;
        self.announce_backend_write(&conn).await;
        let row = db::get_backend(&conn, id)
            .await?
            .ok_or_else(|| AppError::Database {
                message: format!("restored backend `{id}` has no row"),
            })?;
        BackendInfo::from_row(&row, &transport_default(&conn).await?)
    }

    /// Stop every engine and forget their standing reports, the `local`
    /// backend having been disabled (`Inner::retire_local_engines`).
    ///
    /// Emits [`Change::LocalModels`] when *either* of those happened, since
    /// either changes what the snapshot renders — an engine that had already
    /// failed is not there to stop and left a report to forget, and that is
    /// precisely the case a count of engines could not see. A retirement that
    /// finds nothing stays silent: an invalidation nobody needs would redraw
    /// every subscriber on every disable.
    async fn retire_engines(&self) {
        // Test seam only: widen the window between the configuration write
        // above and this cleanup. Compiled out of production builds.
        #[cfg(feature = "test-support")]
        {
            let pause = *self
                .test
                .backend_config_pause
                .lock()
                .expect("backend config pause");
            if let Some(pause) = pause {
                crate::rt::sleep(pause).await;
            }
        }
        if self.retire_local_engines().changed() {
            self.bus.emit(Change::LocalModels);
        }
    }

    /// The models a backend offers, as selectable entries whose `id` is the
    /// *qualified* selection string ([`qualified_model_id`]).
    ///
    /// - `eidola` → the attested `/models` catalog (honest pricing), each id
    ///   qualified with the backend (bare for the seeded row).
    /// - `openai` → the pinned `model_overrides` when set, else
    ///   `GET /v1/models` with the backend's key. "OpenAI-compatible" does
    ///   not guarantee that endpoint, so a failed fetch surfaces an error
    ///   that suggests pinning models manually.
    /// - `local` → the added models that can be loaded
    ///   ([`crate::LocalModelInfo::selectable`]).
    pub(crate) async fn backend_models(&self, id: &str) -> Result<Vec<ModelInfo>, AppError> {
        let conn = self.db_conn().await?;
        let row = db::get_backend(&conn, id)
            .await?
            .filter(|r| r.removed_at.is_none())
            .ok_or_else(|| AppError::NotConfigured {
                message: format!("no backend named `{id}` is configured"),
            })?;
        self.backend_models_for_row(&row).await
    }

    /// The route `id`'s catalog is fetched over, as one string: equal for two
    /// reads exactly when a fetch made under the first answers for the
    /// second. For an Eidola gateway it is its prefix-cache trust domain (its
    /// address, its whole trust bundle, and what it is carried over —
    /// [`Network::identity`]: the transport it resolves to, and the SOCKS
    /// pool's digest when that is `socks5h`), so "the route moved" means the
    /// same to a catalog as to a cache key. For an OpenAI-compatible server
    /// it is its address, its pinned models, whether it has a key, and the
    /// same network identity. A backend following the profile's transport
    /// moves with it; one set to `direct` does not move with the pool.
    ///
    /// **A direct engine's route is its trust domain too**, as a gateway's
    /// is: its address, the pins its handshakes are checked against, its
    /// hardware roots and what it is carried over — never its token, which
    /// moves nothing a reader's check found. No catalog is fetched for an
    /// engine by its route; a surface keeps the model a check found while
    /// the route stands, and drops it once it moves.
    pub(crate) async fn catalog_route(&self, id: &str) -> Result<String, AppError> {
        let conn = self.db_conn().await?;
        let row = db::get_backend(&conn, id)
            .await?
            .filter(|r| r.removed_at.is_none())
            .ok_or_else(|| AppError::NotConfigured {
                message: format!("no backend named `{id}` is configured"),
            })?;
        let network = network(&conn).await?;
        match BackendKind::parse(&row.kind) {
            // A gateway and a direct engine alike (the resolution reads the
            // role, and the trust domain is each one's own).
            Some(BackendKind::Eidola) => {
                Ok(
                    crate::EidolaResolved::from_row(&row.id, Some(&row), &network)?
                        .cache_trust_domain(),
                )
            }
            Some(BackendKind::OpenAi) => {
                let transport = resolved_transport(&row, &network.transport)?;
                Ok(serde_json::json!([
                    "openai",
                    row.base_url,
                    row.model_overrides,
                    row.api_key.is_some(),
                    network.identity(&transport),
                ])
                .to_string())
            }
            _ => Ok(String::from("local")),
        }
    }

    /// The models **exactly this row** offers — reading no backend row of its
    /// own.
    ///
    /// [`Self::backend_models`] resolves by id, which is right for a picker
    /// asking about the backend as it is now. A caller that *authorized* a row
    /// must scan that row and no other: the proxy's `/v1/models` reads the
    /// exposed row and then scans, and a remove-and-re-add between the two put
    /// a different URL and a different key behind the same id — so the catalog
    /// request went to a destination the reader never exposed, carrying the
    /// replacement's credential, and its answer went back to the caller. Every
    /// destination here comes from `row`: the Eidola configuration, an external
    /// backend's URL and key. (The `local` backend is the one exception, and an
    /// honest one: it is a built-in that cannot be removed or re-added, and its
    /// models are the `local_model` table, not row fields.)
    pub(crate) async fn backend_models_for_row(
        &self,
        row: &db::BackendRow,
    ) -> Result<Vec<ModelInfo>, AppError> {
        let id = row.id.as_str();
        let kind = BackendKind::parse(&row.kind).ok_or_else(|| AppError::Database {
            message: format!("unknown backend kind `{}`", row.kind),
        })?;

        match kind {
            BackendKind::Eidola => {
                let conn = self.db_conn().await?;
                // The gateway names its models as it serves them; a selection
                // names the backend too (bare only for the seeded row).
                Ok(self
                    .eidola_models(&crate::EidolaResolved::from_row(
                        &row.id,
                        Some(row),
                        &network(&conn).await?,
                    )?)
                    .await?
                    .into_iter()
                    .map(|m| ModelInfo {
                        id: qualified_model_id(&m.id, &row.id),
                        ..m
                    })
                    .collect())
            }
            BackendKind::OpenAi => {
                if let Some(pinned) = parse_overrides(row.model_overrides.as_deref())? {
                    return Ok(pinned
                        .into_iter()
                        .map(|m| plain_model_info(qualified_model_id(&m, &row.id)))
                        .collect());
                }
                let base_url = row.base_url.as_deref().ok_or_else(|| AppError::Config {
                    message: format!("backend `{id}` has no base URL"),
                })?;
                let client = self
                    .external_client(row, crate::transport::Purpose::Fetch)
                    .await?;
                let mut req = client.get(format!("{base_url}/v1/models"));
                if let Some(key) = &row.api_key {
                    req = req.bearer_auth(key);
                }
                let resp = req.send().await.map_err(AppError::from_request)?;
                // **Bounded as it arrives** (`peer_read`'s class rule). The
                // proxy exposes this listing to a downstream tool, and an
                // external backend chooses every byte of it: a per-request
                // deadline bounds how long it may take and not how much it may
                // send, so an enormous catalog would spend this process's
                // memory once per authenticated caller. The reader also strips
                // the URL out of any transport error, as every reqwest error in
                // this crate does.
                let (status, text) =
                    crate::peer_read::read_api_answer(resp, "the model list").await?;
                if !status.is_success() {
                    return Err(AppError::Server {
                        status: status.as_u16(),
                        message: format!(
                            "model listing failed (HTTP {}) — not every OpenAI-compatible \
                             server offers GET /v1/models; pin this backend's models manually \
                             if yours doesn't",
                            status.as_u16()
                        ),
                        code: None,
                    });
                }
                let parsed: OpenAiModelList =
                    serde_json::from_str(&text).map_err(|e| AppError::Network {
                        message: format!("failed to parse model list: {e}"),
                    })?;
                Ok(parsed
                    .data
                    .into_iter()
                    .map(|m| ModelInfo {
                        context_length: m.context_length().unwrap_or(0),
                        max_output_tokens: m.max_output_tokens(),
                        ..plain_model_info(qualified_model_id(&m.id, &row.id))
                    })
                    .collect())
            }
            BackendKind::Local => {
                // **Selectable = added**: a row of the `local_model` table whose
                // file is present and whose hash stands. A request against an
                // unloaded one loads its engine on demand. A download in flight
                // or a failed one is a row of the *listing* only, where its
                // progress or its error is the point; a changed model waits for
                // its new hash to be accepted; a file this profile never added
                // is detected, not offered. Context length is reported for a
                // running engine, 0 otherwise (honest: it is not known until the
                // engine starts).
                Ok(self
                    .local_models_state()
                    .await?
                    .models
                    .into_iter()
                    .filter(|m| m.selectable())
                    .map(|m| {
                        let context_length = match m.status {
                            crate::local_models::LocalModelStatus::Loaded {
                                context_tokens,
                                ..
                            } => context_tokens as u64,
                            _ => 0,
                        };
                        ModelInfo {
                            id: m.id,
                            sha256: None,
                            tags: Vec::new(),
                            context_length,
                            // A local model is a file someone supplied. What it
                            // can do is a property of the chat template baked
                            // into that file, which this build has never seen —
                            // so there is no declaration to make, and saying
                            // nothing is the only honest answer.
                            max_output_tokens: None,
                            output_budget_class: None,
                            capabilities: ModelCapabilities::default(),
                            prompt_tiers: Vec::new(),
                            prompt_credits_per_token: 0.0,
                            completion_credits_per_token: 0.0,
                            request_credits: None,
                            availability: crate::ModelAvailability::Available,
                            architecture: None,
                        }
                    })
                    .collect())
            }
        }
    }
}

/// A model known by its id alone: no pricing, limits or capabilities.
pub(crate) fn plain_model_info(id: String) -> ModelInfo {
    ModelInfo {
        id,
        sha256: None,
        tags: Vec::new(),
        context_length: 0,
        max_output_tokens: None,
        output_budget_class: None,
        capabilities: ModelCapabilities::default(),
        prompt_tiers: Vec::new(),
        prompt_credits_per_token: 0.0,
        completion_credits_per_token: 0.0,
        request_credits: None,
        availability: crate::ModelAvailability::Available,
        architecture: None,
    }
}

/// An OpenAI-compatible server's `GET /v1/models`. Every one names its
/// models' ids; the token limits some also publish are read where they are
/// spelled as a known server spells them ([`OpenAiModelEntry`]).
#[derive(Deserialize)]
struct OpenAiModelList {
    #[serde(default)]
    data: Vec<OpenAiModelEntry>,
}

#[derive(Deserialize)]
struct OpenAiModelEntry {
    id: String,
    #[serde(flatten)]
    rest: serde_json::Map<String, serde_json::Value>,
}

impl OpenAiModelEntry {
    /// The first of `paths` that holds a positive integer. A member of any
    /// other shape says nothing, and never makes the listing unreadable.
    fn tokens(&self, paths: &[&[&str]]) -> Option<u64> {
        paths.iter().find_map(|path| {
            let (first, inner) = path.split_first()?;
            inner
                .iter()
                .try_fold(self.rest.get(*first)?, |value, name| value.get(name))?
                .as_u64()
                .filter(|tokens| *tokens > 0)
        })
    }

    /// The context window the server serves the model with: OpenRouter's (the
    /// provider it routes to, then the model), Groq's, Mistral's, vLLM's and
    /// llama.cpp's spellings. llama.cpp's `n_ctx_train` is what the model was
    /// trained for and not what is served, so it is not read.
    fn context_length(&self) -> Option<u64> {
        self.tokens(&[
            &["top_provider", "context_length"],
            &["context_length"],
            &["context_window"],
            &["max_context_length"],
            &["max_model_len"],
            &["meta", "n_ctx"],
        ])
    }

    /// The largest completion the server says the model may be asked for.
    fn max_output_tokens(&self) -> Option<u64> {
        self.tokens(&[
            &["top_provider", "max_completion_tokens"],
            &["max_output_tokens"],
            &["max_completion_tokens"],
        ])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A listing's limits are read in each spelling a known server uses, and
    /// what is no positive integer is no limit.
    #[test]
    fn a_listed_models_limits_are_read_where_a_server_publishes_them() {
        for (row, context, output) in [
            (serde_json::json!({}), None, None),
            (
                serde_json::json!({"context_length": 200_000, "max_output_tokens": 64_000}),
                Some(200_000),
                Some(64_000),
            ),
            (
                serde_json::json!({"context_length": 200_000, "top_provider":
                    {"context_length": 128_000, "max_completion_tokens": 8_192}}),
                Some(128_000),
                Some(8_192),
            ),
            (
                serde_json::json!({"context_length": 200_000, "top_provider":
                    {"context_length": null, "max_completion_tokens": null}}),
                Some(200_000),
                None,
            ),
            (
                serde_json::json!({"context_window": 131_072, "max_completion_tokens": 32_768}),
                Some(131_072),
                Some(32_768),
            ),
            (
                serde_json::json!({"max_context_length": 32_000}),
                Some(32_000),
                None,
            ),
            (
                serde_json::json!({"max_model_len": 40_960}),
                Some(40_960),
                None,
            ),
            (
                serde_json::json!({"meta": {"n_ctx": 8_192, "n_ctx_train": 262_144}}),
                Some(8_192),
                None,
            ),
            (
                serde_json::json!({"meta": {"n_ctx_train": 262_144}}),
                None,
                None,
            ),
            (
                serde_json::json!({"context_length": 0, "max_output_tokens": -1}),
                None,
                None,
            ),
            (
                serde_json::json!({"context_length": "8192", "top_provider": "x", "meta": []}),
                None,
                None,
            ),
        ] {
            let mut listed = row.clone();
            listed["id"] = "m".into();
            let entry: OpenAiModelEntry = serde_json::from_value(listed).expect("an entry");
            assert_eq!(entry.context_length(), context, "{row}");
            assert_eq!(entry.max_output_tokens(), output, "{row}");
        }
    }

    /// **A setting resolves to its own transport, or the profile's**, and
    /// every spelling round-trips through the row and the wire.
    #[test]
    fn a_setting_resolves_to_its_own_transport_or_the_profiles() {
        for default in [
            BackendTransport::Direct,
            BackendTransport::Tor,
            BackendTransport::Socks5h,
        ] {
            assert_eq!(TransportSetting::Default.resolve(&default), default);
            assert_eq!(
                TransportSetting::DIRECT.resolve(&default),
                BackendTransport::Direct
            );
            assert_eq!(
                TransportSetting::TOR.resolve(&default),
                BackendTransport::Tor
            );
            assert_eq!(
                TransportSetting::SOCKS5H.resolve(&default),
                BackendTransport::Socks5h
            );
        }
        for setting in [
            TransportSetting::Default,
            TransportSetting::DIRECT,
            TransportSetting::TOR,
            TransportSetting::SOCKS5H,
        ] {
            assert_eq!(
                TransportSetting::parse(setting.as_str()),
                Some(setting.clone())
            );
            let wire = serde_json::to_value(&setting).unwrap();
            assert_eq!(
                serde_json::from_value::<TransportSetting>(wire).unwrap(),
                setting
            );
        }
        assert_eq!(
            serde_json::to_value(TransportSetting::TOR).unwrap(),
            serde_json::json!({ "setting": "fixed", "transport": { "kind": "tor" } })
        );
        assert_eq!(
            serde_json::to_value(TransportSetting::SOCKS5H).unwrap(),
            serde_json::json!({ "setting": "fixed", "transport": { "kind": "socks5h" } })
        );
        assert_eq!(TransportSetting::parse("socks"), None);
        assert_eq!(
            BackendTransport::of_setting(None).unwrap(),
            BackendTransport::Direct
        );
        assert!(BackendTransport::of_setting(Some("default")).is_err());
    }

    /// **What a connection is carried over names the SOCKS pool**: a
    /// `socks5h` identity changes with the pool's digest, and no other
    /// transport's does.
    #[test]
    fn a_socks_identity_names_the_pool() {
        use crate::socks::{SocksEndpoint, SocksPool, SocksProxy};
        let network = |hosts: &[&str]| Network {
            transport: BackendTransport::Direct,
            socks: SocksPool::new(
                hosts
                    .iter()
                    .map(|h| SocksProxy {
                        endpoint: SocksEndpoint {
                            host: (*h).into(),
                            port: 1080,
                        },
                        credentials: None,
                    })
                    .collect(),
                None,
                None,
            ),
        };
        let (one, two) = (network(&["a"]), network(&["a", "b"]));
        assert_ne!(
            one.identity(&BackendTransport::Socks5h),
            two.identity(&BackendTransport::Socks5h)
        );
        for other in [BackendTransport::Direct, BackendTransport::Tor] {
            assert_eq!(one.identity(&other), two.identity(&other));
            assert_eq!(one.identity(&other), other.as_str());
        }
    }

    /// **Any target may be reached directly; any other way needs https on a
    /// public host.**
    #[test]
    fn a_non_direct_target_must_be_https_on_a_public_host() {
        let tor = BackendTransport::Tor;
        let refusal = |url: &str| match check_external_target(&tor, Some(url)) {
            Ok(()) => None,
            Err(AppError::TransportTargetRefused { refusal, .. }) => Some(refusal),
            Err(other) => panic!("{url}: {other:?}"),
        };
        for url in [
            "https://api.example.com/v1",
            "https://8.8.8.8",
            "https://[2001:db8::1]:8443",
            "https://172.32.0.1",
            "https://100.128.0.1",
            "https://localhost.example.com",
        ] {
            assert_eq!(refusal(url), None, "{url}");
        }
        for url in ["http://api.example.com", "ftp://api.example.com"] {
            assert_eq!(
                refusal(url),
                Some(TransportTargetRefusal::NotHttps),
                "{url}"
            );
        }
        for url in [
            "https://localhost",
            "https://LocalHost.",
            "https://a.localhost",
            "https://nas.local",
            "https://127.0.0.2",
            "https://10.0.0.1",
            "https://172.31.255.255",
            "https://192.168.0.1",
            "https://169.254.169.254",
            "https://100.64.0.1",
            "https://100.127.255.255",
            "https://0.0.0.0",
            "https://255.255.255.255",
            "https://[::1]",
            "https://[::]",
            "https://[fc00::1]",
            "https://[fdff::1]",
            "https://[fe80::1]",
            "https://[febf::1]",
            "https://[::ffff:10.0.0.1]",
        ] {
            assert_eq!(
                refusal(url),
                Some(TransportTargetRefusal::LocalHost),
                "{url}"
            );
        }
        assert_eq!(refusal("not a url"), Some(TransportTargetRefusal::NoUrl));
        assert!(matches!(
            check_external_target(&tor, None),
            Err(AppError::TransportTargetRefused {
                refusal: TransportTargetRefusal::NoUrl,
                ..
            })
        ));
        for url in [Some("http://127.0.0.1:8080"), None] {
            assert!(check_external_target(&BackendTransport::Direct, url).is_ok());
        }
    }

    #[test]
    fn parse_bare_model_routes_to_eidola() {
        assert_eq!(
            parse_model_ref("gemma4-31b"),
            ModelRef {
                backend_id: "eidola".into(),
                model: "gemma4-31b".into()
            }
        );
    }

    #[test]
    fn parse_local_models_are_qualified_like_any_backend() {
        assert_eq!(
            parse_model_ref("gemma-4-E2B_q4_0-it@local"),
            ModelRef {
                backend_id: "local".into(),
                model: "gemma-4-E2B_q4_0-it".into()
            }
        );
    }

    #[test]
    fn parse_qualified_splits_at_last_at() {
        // Ollama-style tags and HF-style org/model survive the split.
        assert_eq!(
            parse_model_ref("llama3:8b@my-box"),
            ModelRef {
                backend_id: "my-box".into(),
                model: "llama3:8b".into()
            }
        );
        assert_eq!(
            parse_model_ref("org/model@remote"),
            ModelRef {
                backend_id: "remote".into(),
                model: "org/model".into()
            }
        );
    }

    /// Every spelling of an Eidola digest reference parses to the eidola
    /// backend and the whole reference, and a pin's canonical spelling is
    /// qualified: a digest is never read as a backend id.
    #[test]
    fn a_digest_reference_is_never_split_as_a_backend() {
        let hash = "a".repeat(64);
        let pinned = format!("mimo-v2.6-flash@sha256:{hash}");
        let unlabelled = format!("sha256:{hash}");
        for (selection, model) in [
            (format!("{pinned}@eidola"), pinned.clone()),
            (pinned.clone(), pinned.clone()),
            (unlabelled.clone(), unlabelled.clone()),
            (format!("{unlabelled}@eidola"), unlabelled.clone()),
        ] {
            assert_eq!(
                parse_model_ref(&selection),
                ModelRef {
                    backend_id: "eidola".into(),
                    model
                },
                "{selection}"
            );
        }
        assert_eq!(
            qualified_model_id(&pinned, "eidola"),
            format!("{pinned}@eidola")
        );
        assert_eq!(qualified_model_id(&unlabelled, "eidola"), unlabelled);
        assert_eq!(
            qualified_model_id("mimo-v2.6-flash", "eidola"),
            "mimo-v2.6-flash"
        );
        for model in [pinned, unlabelled, "mimo-v2.6-flash".to_string()] {
            let q = qualified_model_id(&model, "eidola");
            assert_eq!(parse_model_ref(&q).model, model, "{q}");
        }
        // No backend id can begin with the digest prefix.
        assert!(validate_backend_id("sha256:x").is_err());
    }

    #[test]
    fn parse_degenerate_at_forms_fall_through() {
        // A leading/trailing @ is not a qualification.
        assert_eq!(parse_model_ref("@x").backend_id, "eidola");
        assert_eq!(parse_model_ref("model@").backend_id, "eidola");
    }

    #[test]
    fn qualified_id_round_trips() {
        for (model, backend) in [
            ("gemma4-31b", "eidola"),
            ("tiny", "local"),
            ("qwen3-8b", "my-llama"),
            ("llama3:8b", "ollama-box"),
        ] {
            let q = qualified_model_id(model, backend);
            let parsed = parse_model_ref(&q);
            assert_eq!(parsed.backend_id, backend, "{q}");
            assert_eq!(parsed.model, model, "{q}");
        }
        // The default backend's sugar stays canonical (no redundant
        // qualifier); everything else is spelled out.
        assert_eq!(qualified_model_id("gemma4-31b", "eidola"), "gemma4-31b");
        assert_eq!(qualified_model_id("tiny", "local"), "tiny@local");
    }

    #[test]
    fn backend_id_validation() {
        assert!(validate_backend_id("my-llama").is_ok());
        assert!(validate_backend_id("box2").is_ok());
        assert!(validate_backend_id("").is_err());
        assert!(validate_backend_id("Has-Caps").is_err());
        assert!(validate_backend_id("with space").is_err());
        assert!(validate_backend_id("with@at").is_err());
        assert!(validate_backend_id("eidola").is_err());
        assert!(validate_backend_id("local").is_err());
        assert!(validate_backend_id(&"x".repeat(33)).is_err());
    }

    #[test]
    fn kind_round_trips() {
        for kind in [BackendKind::Eidola, BackendKind::Local, BackendKind::OpenAi] {
            assert_eq!(BackendKind::parse(kind.as_str()), Some(kind));
        }
        assert_eq!(BackendKind::parse("nonsense"), None);
    }
}
