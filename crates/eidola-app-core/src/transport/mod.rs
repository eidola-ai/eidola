//! Every HTTP request this crate makes goes through here.
//!
//! [`Client`] is one facade over two transports:
//!
//! - **dialed streams** ([`pipe`]): HTTP/1.1 over a stream a [`Dialer`]
//!   opens, with TLS, and for the Eidola backend the attestation check, run
//!   inside this process (`tinfoil_verifier::pipe`). **Every request to the
//!   Eidola backend goes this way, on every build**: through the embedding
//!   app's dialer when it supplies one ([`HostNetwork`], given to
//!   `AppCore::with_host_network` — how the mobile app's wasm build reaches
//!   the network: its shell moves ciphertext and decides nothing), natively
//!   through the direct one ([`TcpDialer`]), and over Tor or the SOCKS pool
//!   when the backend's transport resolves to one: a dialer of its own
//!   isolation group for every client ([`Via::Tor`], from `crate::tor`;
//!   [`Via::Socks`], from `crate::socks`) ([`Transport::eidola_route`]). So
//!   the dialer the backend resolves to is the only thing that opens a socket
//!   to the gateway, and there is no other path for such a request to fall
//!   back to. With a host's dialer every other request goes this way too;
//!   over Tor or the SOCKS pool so do the updater's ([`update_client`]) and
//!   an external backend's ([`external_dialed_client`]).
//! - **native** (`reqwest`): the plain client for engines, model downloads
//!   and external backends reached directly, and the updater's while the
//!   profile's transport is direct, over rustls with the OS trust store, on
//!   a desktop build without a host's dialer.
//!
//! wasm32 has no native transport and links no `reqwest`, so nothing there can
//! fall back to the browser's `fetch`: without a dialer every builder refuses
//! with `AppError::NoTransport`.
//!
//! **Every request is recorded** ([`record`]): each client carries its
//! transport's [`Recorder`], which writes the request's `request` row before
//! it leaves and finishes it when the exchange ends, so a request sent from
//! anywhere in the crate is in the Record without asking to be.
//!
//! Both transports call [`crate::durability::barrier`] before a request leaves
//! (in [`RequestBuilder::send`] and [`Client::execute`], the only doors out),
//! and again after a deferred body produces its bytes and before they are
//! written ([`deferred_body`]).

use std::sync::Arc;
use std::time::Duration;

use bytes::Bytes;
#[cfg(not(target_family = "wasm"))]
use futures_util::StreamExt as _;
use http::header::{self, HeaderMap, HeaderName, HeaderValue};
use http::{Method, StatusCode};

use crate::durability::Durability;
use crate::error::AppError;
pub(crate) use record::Recorder;

mod pipe;
pub(crate) mod record;
#[cfg(all(test, not(target_family = "wasm")))]
mod tests;

#[cfg(not(target_family = "wasm"))]
pub use tinfoil_verifier::pipe::TcpDialer;
pub use tinfoil_verifier::pipe::{BoxFuture, ByteStream, Dialer, PipeStream};

/// The socket an embedding app provides: every request this core makes is a
/// stream [`HostNetwork::dialer`] opens.
#[derive(Clone)]
pub struct HostNetwork {
    /// Opens raw byte streams; TLS and every trust decision stay in this
    /// process.
    pub dialer: Arc<dyn Dialer>,
    /// TLS roots trusted beside the built-in ones (the OS store natively, the
    /// Mozilla roots on wasm32) — what a developer's keychain does natively,
    /// for a development server's CA. Attestation is unaffected: it binds the
    /// attested key whatever root the certificate chains to.
    pub extra_tls_roots: Vec<rustls::pki_types::CertificateDer<'static>>,
}

/// How one core reaches the network: through its host's dialer when it has
/// one, natively otherwise.
#[derive(Clone, Default)]
pub(crate) struct Transport {
    host: Option<HostNetwork>,
    /// The barrier every client built here awaits before a request leaves.
    durability: Durability,
    /// Where every client built here records its exchanges.
    recorder: Recorder,
    /// TLS roots the native routes to the Eidola backend trust beside the
    /// platform's, so a test can reach an in-process attestation shim
    /// (`AppCore::test_trust_tls_root`). Shared by every clone of the
    /// transport, so a root added after the core is built reaches it.
    #[cfg(feature = "test-support")]
    test_roots: Arc<std::sync::Mutex<Vec<rustls::pki_types::CertificateDer<'static>>>>,
    /// The dialer the direct route opens connections with instead of
    /// [`TcpDialer`] (`AppCore::test_set_direct_dialer`): how a test proves
    /// a request resolving to Tor never dials directly. Shared by every clone.
    #[cfg(feature = "test-support")]
    test_direct: Arc<std::sync::Mutex<Option<Arc<dyn Dialer>>>>,
}

/// What a client's connections are opened by, as the transport its backend
/// (or, for the updater, the profile) resolves to says (`Inner::via`).
pub(crate) enum Via {
    /// The core's own route: its host's dialer when it has one, natively the
    /// direct one.
    Native,
    /// Tor: this dialer, an isolation group of the core's Tor client, for
    /// this client's connections.
    #[cfg(not(target_family = "wasm"))]
    Tor(Arc<dyn Dialer>),
    /// The SOCKS pool: this dialer, an isolation group through one proxy of
    /// the pool, for this client's connections.
    #[cfg(not(target_family = "wasm"))]
    Socks(Arc<dyn Dialer>),
}

/// Which way a client's connections go: what its timeouts are sized for and
/// what the Record names its connections' transport.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(target_family = "wasm", allow(dead_code))]
pub(crate) enum Route {
    /// The host's socket.
    Host,
    /// A connection from this machine.
    Direct,
    /// Tor.
    Tor,
    /// A proxy of the SOCKS pool.
    Socks,
}

impl Route {
    /// The route a client of a backend carried over `transport` takes, on a
    /// core whose network is its host's (`on_host`) or its own.
    pub(crate) fn of(transport: &crate::backends::BackendTransport, on_host: bool) -> Self {
        match (transport, on_host) {
            (crate::backends::BackendTransport::Tor, _) => Route::Tor,
            (crate::backends::BackendTransport::Socks5h, _) => Route::Socks,
            (_, true) => Route::Host,
            (_, false) => Route::Direct,
        }
    }

    /// The Record's name for a connection of this route
    /// (`connection.transport`).
    pub(crate) fn record_name(self) -> &'static str {
        match self {
            Route::Host | Route::Direct => "clearnet",
            Route::Tor => "tor",
            Route::Socks => "socks5h",
        }
    }

    /// Whether this route's far end is a party of its own (Tor's exit, a
    /// SOCKS proxy), which reads whatever TLS does not hide: such a route
    /// carries `https` URLs only, every redirect hop's included
    /// ([`pipe::PipeClient`]).
    pub(crate) fn is_relay(self) -> bool {
        match self {
            Route::Host | Route::Direct => false,
            Route::Tor | Route::Socks => true,
        }
    }

    /// This route as a backend's transport.
    fn backend_transport(self) -> crate::backends::BackendTransport {
        match self {
            Route::Host | Route::Direct => crate::backends::BackendTransport::Direct,
            Route::Tor => crate::backends::BackendTransport::Tor,
            Route::Socks => crate::backends::BackendTransport::Socks5h,
        }
    }

    /// Bounds dialing and the TLS handshake of an attested connection.
    fn attested_connect_timeout(self) -> Duration {
        match self {
            Route::Host | Route::Direct => ATTESTED_CONNECT_TIMEOUT,
            Route::Tor => crate::tor::TOR_CONNECT_TIMEOUT,
            Route::Socks => crate::socks::SOCKS_CONNECT_TIMEOUT,
        }
    }

    /// Bounds the inline attestation of a connection.
    fn attestation_deadline(self) -> Duration {
        match self {
            Route::Host | Route::Direct => tinfoil_verifier::pipe::ATTESTATION_DEADLINE,
            Route::Tor => crate::tor::TOR_ATTESTATION_DEADLINE,
            Route::Socks => crate::socks::SOCKS_ATTESTATION_DEADLINE,
        }
    }

    /// What a request's own timeout is extended by on this route: how much
    /// longer than the direct route it allows for opening and attesting a
    /// connection. A caller's timeout is sized for the exchange over a
    /// direct connection (an issuance's thirty seconds, a recovery's), and a
    /// cold Tor connection alone can take most of that.
    pub(crate) fn timeout_extension(self) -> Duration {
        match self {
            Route::Host | Route::Direct => Duration::ZERO,
            Route::Tor | Route::Socks => {
                (self.attested_connect_timeout() - ATTESTED_CONNECT_TIMEOUT)
                    + (self.attestation_deadline() - tinfoil_verifier::pipe::ATTESTATION_DEADLINE)
            }
        }
    }

    /// How long opening and attesting one connection of this route may
    /// take, at most: what a pooled client's key must still hold for beyond
    /// a request's send (`client_pool`).
    pub(crate) fn connection_budget(self) -> Duration {
        self.attested_connect_timeout() + self.attestation_deadline()
    }
}

/// How the Eidola backend is reached: the dialer every connection to it is
/// opened by, the roots its TLS certificate is checked against, and which
/// way that is.
struct EidolaRoute {
    dialer: Arc<dyn Dialer>,
    roots: rustls::RootCertStore,
    route: Route,
}

impl Transport {
    pub(crate) fn new(host: Option<HostNetwork>) -> Self {
        Self {
            host,
            ..Self::default()
        }
    }

    /// Whether this core's network is its host's.
    pub(crate) fn has_host(&self) -> bool {
        self.host.is_some()
    }

    /// Which dialer the Eidola backend is reached through under
    /// `transport`, as part of what a client to it is built from
    /// (`Inner::client_identity`): a client is never reused under another.
    pub(crate) fn eidola_dialer_identity(
        &self,
        transport: &crate::backends::BackendTransport,
    ) -> &'static str {
        match (&self.host, transport) {
            (_, crate::backends::BackendTransport::Tor) => "tor",
            (_, crate::backends::BackendTransport::Socks5h) => "socks5h",
            (Some(_), _) => "host",
            (None, _) => "direct",
        }
    }

    /// The one way a connection to the Eidola backend is opened: over Tor or
    /// the SOCKS pool through the dialer `via` carries when the backend's
    /// transport resolves to one, and otherwise the host's dialer and trust
    /// store when the core has a host, and natively the direct dialer over
    /// the platform's roots. A Tor or SOCKS route has only its own dialer,
    /// and nothing here falls back from one route to another.
    fn eidola_route(&self, via: Via) -> Result<EidolaRoute, AppError> {
        match (via, &self.host) {
            #[cfg(not(target_family = "wasm"))]
            (Via::Tor(_), Some(_)) => Err(AppError::TransportUnsupported {
                transport: crate::backends::BackendTransport::Tor,
            }),
            #[cfg(not(target_family = "wasm"))]
            (Via::Socks(_), Some(_)) => Err(AppError::TransportUnsupported {
                transport: crate::backends::BackendTransport::Socks5h,
            }),
            #[cfg(not(target_family = "wasm"))]
            (Via::Tor(dialer), None) => Ok(EidolaRoute {
                dialer,
                roots: self.native_roots(),
                route: Route::Tor,
            }),
            #[cfg(not(target_family = "wasm"))]
            (Via::Socks(dialer), None) => Ok(EidolaRoute {
                dialer,
                roots: self.native_roots(),
                route: Route::Socks,
            }),
            (Via::Native, Some(host)) => Ok(EidolaRoute {
                dialer: host.dialer.clone(),
                roots: roots_with(host),
                route: Route::Host,
            }),
            #[cfg(not(target_family = "wasm"))]
            (Via::Native, None) => Ok(EidolaRoute {
                dialer: self.direct_dialer(),
                roots: self.native_roots(),
                route: Route::Direct,
            }),
            #[cfg(target_family = "wasm")]
            (Via::Native, None) => Err(AppError::NoTransport),
        }
    }

    /// The direct dialer.
    #[cfg(not(target_family = "wasm"))]
    fn direct_dialer(&self) -> Arc<dyn Dialer> {
        #[cfg(feature = "test-support")]
        if let Some(dialer) = self
            .test_direct
            .lock()
            .expect("test direct dialer lock poisoned")
            .clone()
        {
            return dialer;
        }
        Arc::new(TcpDialer)
    }

    /// The platform's roots (and a test's, under `test-support`).
    #[cfg(not(target_family = "wasm"))]
    fn native_roots(&self) -> rustls::RootCertStore {
        #[allow(unused_mut)]
        let mut roots = native::root_store();
        #[cfg(feature = "test-support")]
        for cert in self
            .test_roots
            .lock()
            .expect("test roots lock poisoned")
            .iter()
        {
            let _ = roots.add(cert.clone());
        }
        roots
    }

    /// Open the direct route's connections with `dialer`.
    #[cfg(feature = "test-support")]
    pub(crate) fn test_set_direct_dialer(&self, dialer: Arc<dyn Dialer>) {
        *self
            .test_direct
            .lock()
            .expect("test direct dialer lock poisoned") = Some(dialer);
    }

    /// Trust `der` as a TLS root on the direct route to the Eidola backend.
    #[cfg(feature = "test-support")]
    pub(crate) fn test_trust_tls_root(&self, der: Vec<u8>) {
        self.test_roots
            .lock()
            .expect("test roots lock poisoned")
            .push(rustls::pki_types::CertificateDer::from(der));
    }

    /// The same transport, its clients waiting on `durability`'s barrier.
    pub(crate) fn with_durability(mut self, durability: Durability) -> Self {
        self.durability = durability;
        self
    }

    /// The same transport, its clients recording to `recorder`.
    pub(crate) fn with_recorder(mut self, recorder: Recorder) -> Self {
        self.recorder = recorder;
        self
    }
}

/// Whether a client follows a redirect, or hands it back as the answer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Redirects {
    Follow,
    Refuse,
}

/// Bounds the TCP connect and TLS handshake of the attested client.
const ATTESTED_CONNECT_TIMEOUT: Duration = Duration::from_secs(10);

/// Bounds the handshake of the updater's client. A whole-request timeout would
/// be wrong there: the same client fetches a small signed document and a
/// container of tens of megabytes, and the second is allowed to take as long
/// as it keeps making progress — which is what the per-read stall bound
/// measures.
const UPDATE_CONNECT_TIMEOUT: Duration = Duration::from_secs(30);

const USER_AGENT: &str = concat!("eidola-app-core/", env!("CARGO_PKG_VERSION"));

/// The client for the Eidola backend, over its one route
/// ([`Transport::eidola_route`]): every connection dialed by that route's
/// dialer and attested against `allowed_measurements` before it carries a
/// byte of a request, no redirect followed, and the client's connections kept
/// for its own later requests ([`pipe::IdlePool`]). Returns the route too,
/// which the Record and the client pool read.
pub(crate) async fn attesting_client(
    transport: &Transport,
    via: Via,
    allowed_measurements: &[tinfoil_verifier::AllowedMeasurement],
    base_url: &str,
    hardware_root_der: Option<&[u8]>,
    hardware_intermediate_der: Option<&[u8]>,
) -> Result<(Client, Route), AppError> {
    let config = |tls_roots| tinfoil_verifier::AttestingClientConfig {
        allowed_measurements,
        inference_base_url: base_url,
        trusted_ark_der: hardware_root_der,
        trusted_ask_der: hardware_intermediate_der,
        snp_min_tcb: None,
        snp_observer: None,
        attestation_observer: None,
        tls_roots,
    };
    let EidolaRoute {
        dialer,
        roots,
        route,
    } = transport.eidola_route(via)?;
    tinfoil_verifier::pipe::AttestingPipe::new(config(roots))
        .map(|tls| {
            Client::pipe(pipe::PipeClient {
                dialer,
                tls: pipe::PipeTls::Attesting(tls),
                user_agent: None,
                redirects: Redirects::Refuse,
                connect_timeout: Some(route.attested_connect_timeout()),
                attestation_deadline: route.attestation_deadline(),
                timeout_extension: route.timeout_extension(),
                route,
                idle: Some(Arc::default()),
                public_hosts_only: false,
            })
        })
        .map(|client| (client.on(transport), route))
        .map_err(|e| AppError::Attestation {
            message: format!("attestation client build failed: {e}"),
        })
}

/// The client for an Eidola backend's account service
/// (`crate::account_service`): the backend's own route
/// ([`Transport::eidola_route`], so the same dialer `via` carries, and on a
/// host its dialer and trust store) with ordinary TLS to those roots and no
/// attestation, no redirect followed, and no connection kept: every request
/// is a connection of its own, which never carries anything else.
pub(crate) fn account_service_client(transport: &Transport, via: Via) -> Result<Client, AppError> {
    let EidolaRoute {
        dialer,
        roots,
        route,
    } = transport.eidola_route(via)?;
    let client = Client::pipe(pipe::PipeClient {
        dialer,
        tls: pipe::PipeTls::Plain(tinfoil_verifier::pipe::TlsPipe::new(roots)),
        user_agent: None,
        redirects: Redirects::Refuse,
        connect_timeout: Some(route.attested_connect_timeout()),
        attestation_deadline: route.attestation_deadline(),
        timeout_extension: route.timeout_extension(),
        route,
        idle: None,
        public_hosts_only: false,
    });
    Ok(client.on(transport))
}

/// A plain (non-attesting) HTTPS-capable client, for local engines and
/// external backends (`local_models::plain_http_client` and its siblings).
pub(crate) fn plain_client(
    transport: &Transport,
    user_agent: Option<&'static str>,
    redirects: Redirects,
) -> Result<Client, AppError> {
    let client = match &transport.host {
        Some(host) => Ok(Client::pipe(pipe::PipeClient::plain(
            host, user_agent, redirects, None,
        ))),
        #[cfg(not(target_family = "wasm"))]
        None => native::plain_client(user_agent)
            .map(|client| Client::native(client).following(redirects))
            .map_err(|e| AppError::LocalModel {
                message: format!("constructing HTTP client: {e}"),
            }),
        #[cfg(target_family = "wasm")]
        None => Err(AppError::NoTransport),
    };
    client.map(|client| client.on(transport))
}

/// The updater's client (`updater::build_http_client`): follows redirects
/// (release assets are served from a CDN), with a bounded handshake. Over
/// `via`: **the profile's transport**, so with Tor or the SOCKS pool on every
/// release check, download and signature fetch goes that way too, through
/// the one dialer `via` carries (an isolation group of the updater's own),
/// its handshake bounded for its route, and to `https` URLs only, every
/// redirect hop included ([`Route::is_relay`]); and otherwise as every other
/// plain client.
pub(crate) fn update_client(transport: &Transport, via: Via) -> Result<Client, AppError> {
    #[cfg(not(target_family = "wasm"))]
    let dialed = match via {
        Via::Tor(dialer) => Some((dialer, Route::Tor)),
        Via::Socks(dialer) => Some((dialer, Route::Socks)),
        Via::Native => None,
    };
    #[cfg(not(target_family = "wasm"))]
    if let Some((dialer, route)) = dialed {
        return dialed_plain_client(
            transport,
            dialer,
            route,
            Some(USER_AGENT),
            Redirects::Follow,
            DialedFor::Updater,
        );
    }
    #[cfg(target_family = "wasm")]
    let Via::Native = via;
    let client = match &transport.host {
        Some(host) => Ok(Client::pipe(pipe::PipeClient::plain(
            host,
            Some(USER_AGENT),
            Redirects::Follow,
            Some(UPDATE_CONNECT_TIMEOUT),
        ))),
        #[cfg(not(target_family = "wasm"))]
        None => native::update_client()
            .map(|client| Client::native(client).following(Redirects::Follow))
            .map_err(|e| AppError::Update {
                message: format!("constructing HTTPS client: {e}"),
            }),
        #[cfg(target_family = "wasm")]
        None => Err(AppError::NoTransport),
    };
    client.map(|client| client.on(transport))
}

/// The plain client of an external backend reached over Tor or the SOCKS
/// pool (`Inner::external_client`): TLS to the platform's roots over
/// `dialer`, the backend's own isolation group, with the purpose's
/// `User-Agent` and redirect rule, and `route`'s connection bounds. Nothing
/// about it can reach the backend except through `dialer`, and every
/// redirect hop it follows is held to the backend's own rule
/// ([`crate::backends::check_external_target`]): `https`, on a public host.
#[cfg(not(target_family = "wasm"))]
pub(crate) fn external_dialed_client(
    transport: &Transport,
    dialer: Arc<dyn Dialer>,
    route: Route,
    user_agent: Option<&'static str>,
    redirects: Redirects,
) -> Result<Client, AppError> {
    dialed_plain_client(
        transport,
        dialer,
        route,
        user_agent,
        redirects,
        DialedFor::ExternalBackend,
    )
}

/// Whose dialed plain client one is, which sets its bounds and its host rule.
#[cfg(not(target_family = "wasm"))]
#[derive(Clone, Copy)]
enum DialedFor {
    /// The updater's: its handshake given at least the updater's own bound,
    /// and no request timeout to extend (each read is bounded instead).
    Updater,
    /// An external backend's: the route's bounds, its request timeouts
    /// extended as the Eidola backend's are, and every local host refused.
    ExternalBackend,
}

/// A plain (unattested) client whose every connection `dialer` opens, over
/// Tor or a proxy of the SOCKS pool (`route`), with TLS to the platform's
/// roots: the updater's and an external backend's on either ([`DialedFor`]),
/// the second refusing every local host (`public_hosts_only`). Refused on a
/// host's network, which carries neither.
#[cfg(not(target_family = "wasm"))]
fn dialed_plain_client(
    transport: &Transport,
    dialer: Arc<dyn Dialer>,
    route: Route,
    user_agent: Option<&'static str>,
    redirects: Redirects,
    purpose: DialedFor,
) -> Result<Client, AppError> {
    let (connect_timeout, timeout_extension, public_hosts_only) = match purpose {
        DialedFor::Updater => (
            route.attested_connect_timeout().max(UPDATE_CONNECT_TIMEOUT),
            Duration::ZERO,
            false,
        ),
        DialedFor::ExternalBackend => (
            route.attested_connect_timeout(),
            route.timeout_extension(),
            true,
        ),
    };
    if transport.host.is_some() {
        return Err(AppError::TransportUnsupported {
            transport: match route {
                Route::Socks => crate::backends::BackendTransport::Socks5h,
                _ => crate::backends::BackendTransport::Tor,
            },
        });
    }
    let client = Client::pipe(pipe::PipeClient {
        dialer,
        tls: pipe::PipeTls::Plain(tinfoil_verifier::pipe::TlsPipe::new(
            transport.native_roots(),
        )),
        user_agent,
        redirects,
        connect_timeout: Some(connect_timeout),
        attestation_deadline: route.attestation_deadline(),
        timeout_extension,
        route,
        idle: None,
        public_hosts_only,
    });
    Ok(client.on(transport))
}

/// A username and an optional password.
type Credentials = (String, Option<String>);

/// `url` without its userinfo, and the credentials it held: reqwest's rule
/// (`extract_authority`), so both transports send the same head. Userinfo
/// that is not UTF-8 once percent-decoded is left where it is, as reqwest
/// leaves it; the host-socket transport never writes userinfo out.
fn split_userinfo(url: &str) -> (Result<url::Url, url::ParseError>, Option<Credentials>) {
    let mut parsed = match url::Url::parse(url) {
        Ok(parsed) => parsed,
        Err(e) => return (Err(e), None),
    };
    let decode = |part: &str| {
        percent_encoding::percent_decode_str(part)
            .decode_utf8()
            .ok()
            .map(String::from)
    };
    if !parsed.has_authority() {
        return (Ok(parsed), None);
    }
    let Some(username) = decode(parsed.username()) else {
        return (Ok(parsed), None);
    };
    let password = parsed.password().and_then(decode);
    if username.is_empty() && password.is_none() {
        return (Ok(parsed), None);
    }
    // An authority always takes an empty userinfo.
    let _ = parsed.set_username("");
    let _ = parsed.set_password(None);
    (Ok(parsed), Some((username, password)))
}

/// The trust store a host-dialed TLS connection is checked against: the
/// built-in roots, and the host's extras.
fn roots_with(host: &HostNetwork) -> rustls::RootCertStore {
    #[cfg(not(target_family = "wasm"))]
    let mut store = native::root_store();
    #[cfg(target_family = "wasm")]
    let mut store = rustls::RootCertStore {
        roots: webpki_roots::TLS_SERVER_ROOTS.to_vec(),
    };
    for cert in &host.extra_tls_roots {
        let _ = store.add(cert.clone());
    }
    store
}

#[cfg(not(target_family = "wasm"))]
mod native {
    use super::{UPDATE_CONNECT_TIMEOUT, USER_AGENT};

    /// reqwest follows no redirect: the facade does ([`super::send`]), so
    /// that every hop is recorded.
    pub(super) fn plain_client(
        user_agent: Option<&'static str>,
    ) -> reqwest::Result<reqwest::Client> {
        let _ = rustls::crypto::CryptoProvider::install_default(eidola_tls::provider());
        let tls_config = rustls::ClientConfig::builder()
            .with_root_certificates(root_store())
            .with_no_client_auth();
        let mut builder = reqwest::Client::builder()
            .tls_backend_preconfigured(tls_config)
            .redirect(reqwest::redirect::Policy::none());
        if let Some(agent) = user_agent {
            builder = builder.user_agent(agent);
        }
        builder.build()
    }

    pub(super) fn update_client() -> reqwest::Result<reqwest::Client> {
        // Idempotent — AppCore::new normally installs this; for standalone
        // updater callers (tests, future binaries) this is the safety net.
        let _ = rustls::crypto::CryptoProvider::install_default(eidola_tls::provider());
        let tls_config = rustls::ClientConfig::builder()
            .with_root_certificates(root_store())
            .with_no_client_auth();
        reqwest::Client::builder()
            .tls_backend_preconfigured(tls_config)
            .redirect(reqwest::redirect::Policy::none())
            .user_agent(USER_AGENT)
            .connect_timeout(UPDATE_CONNECT_TIMEOUT)
            .build()
    }

    pub(super) fn root_store() -> rustls::RootCertStore {
        let mut store = rustls::RootCertStore::empty();
        let native = rustls_native_certs::load_native_certs();
        for cert in native.certs {
            let _ = store.add(cert);
        }
        store
    }
}

// ---------------------------------------------------------------------------
// The facade
// ---------------------------------------------------------------------------

/// An HTTP client, on whichever transport built it.
#[derive(Clone)]
pub struct Client {
    kind: ClientKind,
    durability: Durability,
    recorder: Recorder,
    /// Whether [`send`] follows a redirect, each hop a request of its own.
    redirects: Redirects,
}

#[derive(Clone)]
enum ClientKind {
    #[cfg(not(target_family = "wasm"))]
    Native(reqwest::Client),
    Pipe(Arc<pipe::PipeClient>),
}

#[cfg(not(target_family = "wasm"))]
impl From<reqwest::Client> for Client {
    fn from(client: reqwest::Client) -> Self {
        Self::native(client)
    }
}

impl Client {
    /// How much longer than a direct connection one of this client's may
    /// take to open and attest ([`Route::timeout_extension`]): what a
    /// caller's own bound around a whole exchange on it adds.
    pub(crate) fn connection_allowance(&self) -> Duration {
        match &self.kind {
            #[cfg(not(target_family = "wasm"))]
            ClientKind::Native(_) => Duration::ZERO,
            ClientKind::Pipe(pipe) => pipe.route.timeout_extension(),
        }
    }

    #[cfg(not(target_family = "wasm"))]
    fn native(client: reqwest::Client) -> Self {
        Self {
            kind: ClientKind::Native(client),
            durability: Durability::default(),
            recorder: Recorder::default(),
            redirects: Redirects::Refuse,
        }
    }

    fn pipe(client: pipe::PipeClient) -> Self {
        Self {
            redirects: client.redirects,
            kind: ClientKind::Pipe(Arc::new(client)),
            durability: Durability::default(),
            recorder: Recorder::default(),
        }
    }

    /// The same client, following redirects or not.
    #[cfg(not(target_family = "wasm"))]
    fn following(mut self, redirects: Redirects) -> Self {
        self.redirects = redirects;
        self
    }

    /// **Test-only seam.** A plain client over `dialer` that follows
    /// redirects, as reqwest's default client does: what a test injects to
    /// run the crate's requests over the host-socket transport against a
    /// plain-HTTP mock.
    #[doc(hidden)]
    #[cfg(feature = "test-support")]
    pub fn test_plain_over(dialer: Arc<dyn Dialer>) -> Self {
        let host = HostNetwork {
            dialer,
            extra_tls_roots: Vec::new(),
        };
        Self::pipe(pipe::PipeClient::plain(
            &host,
            None,
            Redirects::Follow,
            None,
        ))
    }

    /// The same client, its requests waiting on `transport`'s barrier and
    /// recorded to its recorder: every client a transport builds.
    pub(crate) fn on(mut self, transport: &Transport) -> Self {
        self.durability = transport.durability.clone();
        self.recorder = transport.recorder.clone();
        self
    }

    /// The Record's name for the route this client's connections take.
    fn record_name(&self) -> &'static str {
        match &self.kind {
            #[cfg(not(target_family = "wasm"))]
            ClientKind::Native(_) => Route::Direct.record_name(),
            ClientKind::Pipe(pipe) => pipe.route.record_name(),
        }
    }

    pub(crate) fn get(&self, url: impl AsRef<str>) -> RequestBuilder {
        self.request(Method::GET, url.as_ref())
    }

    pub(crate) fn post(&self, url: impl AsRef<str>) -> RequestBuilder {
        self.request(Method::POST, url.as_ref())
    }

    /// A request for `url`. Credentials in its userinfo are split off here,
    /// for both transports, as reqwest splits them: percent-decoded into a
    /// sensitive `Authorization: Basic` (appended first, so an explicit
    /// `Authorization` is appended after it, as reqwest appends), and removed
    /// from the URL, so neither transport writes them into the request target
    /// or `Host`. A redirect to another origin drops them with the header.
    fn request(&self, method: Method, url: &str) -> RequestBuilder {
        let (parsed, credentials) = split_userinfo(url);
        let kind = match &self.kind {
            #[cfg(not(target_family = "wasm"))]
            ClientKind::Native(client) => BuilderKind::Native(match parsed {
                Ok(parsed) => client.request(method, parsed),
                // reqwest refuses it in its own words.
                Err(_) => client.request(method, url),
            }),
            ClientKind::Pipe(client) => BuilderKind::Pipe {
                client: client.clone(),
                request: parsed
                    .map_err(|e| Error::builder(format!("URL: {e}")))
                    .and_then(|parsed| pipe::PipeRequest::new(method, parsed)),
            },
        };
        let builder = RequestBuilder {
            kind,
            durability: self.durability.clone(),
            draft: self.recorder.draft(self.record_name()),
            redirects: self.redirects,
        };
        match credentials {
            Some((username, password)) => builder.basic_auth(username, password),
            None => builder,
        }
    }

    /// Send a built request. A request built by another client is refused.
    pub(crate) async fn execute(&self, request: Request) -> Result<Response, Error> {
        let carrier = match &self.kind {
            #[cfg(not(target_family = "wasm"))]
            ClientKind::Native(client) => Carrier::Native(client),
            ClientKind::Pipe(client) => Carrier::Pipe(client),
        };
        send(
            carrier,
            request.kind,
            &self.durability,
            self.redirects,
            request.draft,
        )
        .await
    }
}

/// The most redirects a following client takes, as reqwest's default policy.
const MAX_REDIRECTS: usize = 10;

/// What carries one request: either transport's client.
enum Carrier<'a> {
    #[cfg(not(target_family = "wasm"))]
    Native(&'a reqwest::Client),
    Pipe(&'a pipe::PipeClient),
}

impl Carrier<'_> {
    async fn send(&self, request: RequestKind) -> Result<ResponseKind, Error> {
        match (self, request) {
            #[cfg(not(target_family = "wasm"))]
            (Carrier::Native(client), RequestKind::Native(request)) => client
                .execute(request)
                .await
                .map(ResponseKind::Native)
                .map_err(Error::from),
            (Carrier::Pipe(client), RequestKind::Pipe(request)) => {
                client.execute(request).await.map(ResponseKind::Pipe)
            }
            #[cfg(not(target_family = "wasm"))]
            _ => Err(Error::builder("the request was built by another client")),
        }
    }
}

/// **The one door out**, on both transports: a request recorded, the
/// barrier awaited, the request sent, and the exchange handed to the
/// response to finish.
///
/// A client that follows redirects follows them here, by reqwest's rules:
/// up to [`MAX_REDIRECTS`]; `301`/`302`/`303` drop the body and its headers
/// and turn anything but `GET`/`HEAD` into `GET`; `307`/`308` resend the
/// body, and are handed back as the answer when it cannot be resent (a
/// deferred body is produced once); a hop to another origin drops the
/// credentials. No `Referer` is added: it would carry the previous URL, query
/// and all, to the next host. **Every hop is a request of its own**, through
/// this same door: recorded, behind the barrier, and bounded by its own
/// timeout.
async fn send(
    carrier: Carrier<'_>,
    mut request: RequestKind,
    durability: &Durability,
    redirects: Redirects,
    mut draft: record::Draft,
) -> Result<Response, Error> {
    let mut hops = 0;
    loop {
        let follow = (redirects == Redirects::Follow).then(|| Hop {
            url: request.url().clone(),
            headers: request.headers().clone(),
            bodyless: Some(request.without_body()),
            resend: request.try_clone(),
            draft: draft.next_hop(),
        });
        let exchange = draft
            .begin(
                request.method(),
                request.url(),
                request.headers(),
                request.body_bytes(),
            )
            .await;
        let sent = match barrier(durability).await {
            Ok(()) => carrier.send(request).await,
            Err(e) => Err(e),
        };
        let response = match sent {
            Ok(kind) => Response::recorded(kind, exchange),
            Err(e) => {
                // Only the first hop's request can be one that never left:
                // once a hop has been answered, the request has been sent.
                let e = if hops > 0 { e.after_sending() } else { e };
                exchange.send_failed(&e).await;
                return Err(e);
            }
        };
        let Some(mut hop) = follow else {
            return Ok(response);
        };
        let Some(next) = hop.next(&response) else {
            return Ok(response);
        };
        response.followed().await;
        hops += 1;
        if hops > MAX_REDIRECTS {
            return Err(Error::request("too many redirects").after_sending());
        }
        request = next;
        draft = hop.draft;
    }
}

/// What following a redirect needs of the request that drew it.
struct Hop {
    url: url::Url,
    headers: HeaderMap,
    /// The request as a `301`/`302`/`303` resends it: no body, and a `GET`
    /// unless it was a `GET` or `HEAD`.
    bodyless: Option<RequestKind>,
    /// The request again, body and all, where its body can be produced again.
    resend: Option<RequestKind>,
    /// The next hop's row, recorded as this request's is.
    draft: record::Draft,
}

impl Hop {
    /// The request `response` redirects to, or `None` when it is the answer.
    fn next(&mut self, response: &Response) -> Option<RequestKind> {
        if !response.status().is_redirection() {
            return None;
        }
        let next = response
            .headers()
            .get(http::header::LOCATION)
            .and_then(|location| location.to_str().ok())
            .and_then(|location| self.url.join(location).ok())
            .filter(|next| matches!(next.scheme(), "http" | "https"))?;
        let mut headers = std::mem::take(&mut self.headers);
        let mut request = match response.status() {
            StatusCode::MOVED_PERMANENTLY | StatusCode::FOUND | StatusCode::SEE_OTHER => {
                for name in [
                    http::header::TRANSFER_ENCODING,
                    http::header::CONTENT_ENCODING,
                    http::header::CONTENT_TYPE,
                    http::header::CONTENT_LENGTH,
                ] {
                    headers.remove(name);
                }
                self.bodyless.take()?
            }
            StatusCode::TEMPORARY_REDIRECT | StatusCode::PERMANENT_REDIRECT => {
                self.resend.take()?
            }
            _ => return None,
        };
        if (next.scheme(), next.host_str(), next.port_or_known_default())
            != (
                self.url.scheme(),
                self.url.host_str(),
                self.url.port_or_known_default(),
            )
        {
            for name in [
                http::header::AUTHORIZATION,
                http::header::COOKIE,
                http::header::PROXY_AUTHORIZATION,
                http::header::WWW_AUTHENTICATE,
            ] {
                headers.remove(name);
            }
            headers.remove("cookie2");
        }
        request.set_url(next);
        *request.headers_mut() = headers;
        Some(request)
    }
}

/// A request under construction. The methods are reqwest's, and so are their
/// semantics on both transports: `header` appends, `json` sets a
/// `Content-Type` only where none is set, the auth helpers mark their header
/// sensitive, and a refused name or value fails the request at `build`/`send`.
pub(crate) struct RequestBuilder {
    kind: BuilderKind,
    durability: Durability,
    draft: record::Draft,
    redirects: Redirects,
}

enum BuilderKind {
    #[cfg(not(target_family = "wasm"))]
    Native(reqwest::RequestBuilder),
    Pipe {
        client: Arc<pipe::PipeClient>,
        request: Result<pipe::PipeRequest, Error>,
    },
}

impl RequestBuilder {
    #[cfg(not(target_family = "wasm"))]
    fn map_native(
        self,
        f: impl FnOnce(reqwest::RequestBuilder) -> reqwest::RequestBuilder,
    ) -> Self {
        match self.kind {
            BuilderKind::Native(builder) => RequestBuilder {
                kind: BuilderKind::Native(f(builder)),
                ..self
            },
            BuilderKind::Pipe { .. } => self,
        }
    }

    fn map_pipe(
        self,
        f: impl FnOnce(pipe::PipeRequest) -> Result<pipe::PipeRequest, Error>,
    ) -> Self {
        match self.kind {
            #[cfg(not(target_family = "wasm"))]
            BuilderKind::Native(_) => self,
            BuilderKind::Pipe { client, request } => RequestBuilder {
                kind: BuilderKind::Pipe {
                    client,
                    request: request.and_then(f),
                },
                ..self
            },
        }
    }

    /// Record this request as one of `backend_id`'s: the configured backend
    /// it was routed through.
    pub(crate) fn record_backend(mut self, backend_id: &str) -> Self {
        self.draft.backend_id = Some(backend_id.to_string());
        self
    }

    /// Keep this request out of the Record, for `_reason`: only a request to
    /// this machine itself that the app repeats on a timer, which a reader
    /// learns nothing from and whose rows would bury those they came to see.
    /// Everything that leaves the machine is recorded, with no exception.
    #[cfg(feature = "desktop")]
    pub(crate) fn off_record(mut self, _reason: &'static str) -> Self {
        self.draft.discard();
        self
    }

    /// Record this request as the one that spent the credential `nonce`.
    pub(crate) fn record_credential(mut self, nonce: Option<String>) -> Self {
        self.draft.credential_nonce = nonce;
        self
    }

    pub(crate) fn header<K, V>(self, name: K, value: V) -> Self
    where
        HeaderName: TryFrom<K>,
        <HeaderName as TryFrom<K>>::Error: Into<http::Error>,
        HeaderValue: TryFrom<V>,
        <HeaderValue as TryFrom<V>>::Error: Into<http::Error>,
    {
        match self.kind {
            #[cfg(not(target_family = "wasm"))]
            BuilderKind::Native(_) => self.map_native(|builder| builder.header(name, value)),
            BuilderKind::Pipe { .. } => self.map_pipe(|mut request| {
                let name = HeaderName::try_from(name)
                    .map_err(|e| Error::builder(format!("header name: {}", e.into())))?;
                let value = HeaderValue::try_from(value)
                    .map_err(|e| Error::builder(format!("header value: {}", e.into())))?;
                request.headers.append(name, value);
                Ok(request)
            }),
        }
    }

    /// Private to this module: the account service writes the one
    /// `Authorization: Basic` that carries an account's credentials
    /// (`crate::account_service`), and no client to a gateway can.
    fn basic_auth(
        self,
        username: impl std::fmt::Display,
        password: Option<impl std::fmt::Display>,
    ) -> Self {
        match self.kind {
            #[cfg(not(target_family = "wasm"))]
            BuilderKind::Native(_) => {
                self.map_native(|builder| builder.basic_auth(username, password))
            }
            BuilderKind::Pipe { .. } => {
                use base64::Engine as _;
                let credentials = match password {
                    Some(password) => format!("{username}:{password}"),
                    None => format!("{username}:"),
                };
                let encoded = base64::engine::general_purpose::STANDARD.encode(credentials);
                self.sensitive(header::AUTHORIZATION, format!("Basic {encoded}"))
            }
        }
    }

    pub(crate) fn bearer_auth(self, token: impl std::fmt::Display) -> Self {
        match self.kind {
            #[cfg(not(target_family = "wasm"))]
            BuilderKind::Native(_) => self.map_native(|builder| builder.bearer_auth(token)),
            BuilderKind::Pipe { .. } => {
                self.sensitive(header::AUTHORIZATION, format!("Bearer {token}"))
            }
        }
    }

    fn sensitive(self, name: HeaderName, value: String) -> Self {
        self.map_pipe(|mut request| {
            let mut value = HeaderValue::try_from(value)
                .map_err(|e| Error::builder(format!("header value: {e}")))?;
            value.set_sensitive(true);
            request.headers.append(name, value);
            Ok(request)
        })
    }

    pub(crate) fn json<T: serde::Serialize + ?Sized>(self, json: &T) -> Self {
        match self.kind {
            #[cfg(not(target_family = "wasm"))]
            BuilderKind::Native(_) => self.map_native(|builder| builder.json(json)),
            BuilderKind::Pipe { .. } => {
                let serialized = serde_json::to_vec(json);
                self.map_pipe(|mut request| {
                    let bytes = serialized.map_err(|e| Error::builder(format!("json: {e}")))?;
                    if !request.headers.contains_key(header::CONTENT_TYPE) {
                        request.headers.insert(
                            header::CONTENT_TYPE,
                            HeaderValue::from_static("application/json"),
                        );
                    }
                    request.body = Body::from(bytes);
                    Ok(request)
                })
            }
        }
    }

    pub(crate) fn body(mut self, body: impl Into<Body>) -> Self {
        let body = self
            .draft
            .capture(body.into().behind(self.durability.clone()));
        match self.kind {
            #[cfg(not(target_family = "wasm"))]
            BuilderKind::Native(_) => self.map_native(|builder| builder.body(body.into_native())),
            BuilderKind::Pipe { .. } => self.map_pipe(|mut request| {
                request.body = body;
                Ok(request)
            }),
        }
    }

    /// Bound the whole request, from connecting until its body has been read.
    pub(crate) fn timeout(self, timeout: Duration) -> Self {
        match self.kind {
            #[cfg(not(target_family = "wasm"))]
            BuilderKind::Native(_) => self.map_native(|builder| builder.timeout(timeout)),
            BuilderKind::Pipe { .. } => self.map_pipe(|mut request| {
                request.timeout = Some(timeout);
                Ok(request)
            }),
        }
    }

    pub(crate) fn build(self) -> Result<Request, Error> {
        let kind = match self.kind {
            #[cfg(not(target_family = "wasm"))]
            BuilderKind::Native(builder) => builder.build().map(RequestKind::Native)?,
            BuilderKind::Pipe { request, .. } => RequestKind::Pipe(request?),
        };
        Ok(Request {
            kind,
            draft: self.draft,
        })
    }

    pub(crate) async fn send(self) -> Result<Response, Error> {
        match self.kind {
            #[cfg(not(target_family = "wasm"))]
            BuilderKind::Native(builder) => {
                let (client, request) = builder.build_split();
                send(
                    Carrier::Native(&client),
                    RequestKind::Native(request?),
                    &self.durability,
                    self.redirects,
                    self.draft,
                )
                .await
            }
            BuilderKind::Pipe { client, request } => {
                send(
                    Carrier::Pipe(&client),
                    RequestKind::Pipe(request?),
                    &self.durability,
                    self.redirects,
                    self.draft,
                )
                .await
            }
        }
    }
}

/// A built request, for [`Client::execute`].
pub(crate) struct Request {
    kind: RequestKind,
    draft: record::Draft,
}

#[cfg(feature = "desktop")]
impl Request {
    /// The id of the Record row this request will have once sent, if it is
    /// recorded: for a caller that drops the send before any response, to say
    /// why on that row ([`crate::db::note_request_error`]).
    pub(crate) fn record_id(&self) -> Option<String> {
        self.draft.id().map(str::to_string)
    }
}

enum RequestKind {
    #[cfg(not(target_family = "wasm"))]
    Native(reqwest::Request),
    Pipe(pipe::PipeRequest),
}

impl RequestKind {
    fn method(&self) -> &Method {
        match self {
            #[cfg(not(target_family = "wasm"))]
            RequestKind::Native(request) => request.method(),
            RequestKind::Pipe(request) => &request.method,
        }
    }

    fn url(&self) -> &url::Url {
        match self {
            #[cfg(not(target_family = "wasm"))]
            RequestKind::Native(request) => request.url(),
            RequestKind::Pipe(request) => &request.url,
        }
    }

    fn set_url(&mut self, url: url::Url) {
        match self {
            #[cfg(not(target_family = "wasm"))]
            RequestKind::Native(request) => *request.url_mut() = url,
            RequestKind::Pipe(request) => request.url = url,
        }
    }

    fn headers(&self) -> &HeaderMap {
        match self {
            #[cfg(not(target_family = "wasm"))]
            RequestKind::Native(request) => request.headers(),
            RequestKind::Pipe(request) => &request.headers,
        }
    }

    fn headers_mut(&mut self) -> &mut HeaderMap {
        match self {
            #[cfg(not(target_family = "wasm"))]
            RequestKind::Native(request) => request.headers_mut(),
            RequestKind::Pipe(request) => &mut request.headers,
        }
    }

    /// The body, where it is known up front.
    fn body_bytes(&self) -> Option<&[u8]> {
        match self {
            #[cfg(not(target_family = "wasm"))]
            RequestKind::Native(request) => request.body().and_then(reqwest::Body::as_bytes),
            RequestKind::Pipe(request) => request.body.bytes(),
        }
    }

    /// The request again, body and all, unless its body is produced once.
    fn try_clone(&self) -> Option<Self> {
        match self {
            #[cfg(not(target_family = "wasm"))]
            RequestKind::Native(request) => request.try_clone().map(RequestKind::Native),
            RequestKind::Pipe(request) => Some(RequestKind::Pipe(pipe::PipeRequest {
                method: request.method.clone(),
                url: request.url.clone(),
                headers: request.headers.clone(),
                body: request.body.try_clone()?,
                timeout: request.timeout,
            })),
        }
    }

    /// The request as a `301`, `302` or `303` sends it on: no body, and a
    /// `GET` unless it was a `GET` or `HEAD`. Its headers are the hop's to
    /// set ([`Hop::next`]).
    fn without_body(&self) -> Self {
        let method = match self.method() {
            &Method::GET | &Method::HEAD => self.method().clone(),
            _ => Method::GET,
        };
        match self {
            #[cfg(not(target_family = "wasm"))]
            RequestKind::Native(request) => {
                let mut again = reqwest::Request::new(method, request.url().clone());
                *again.timeout_mut() = request.timeout().copied();
                RequestKind::Native(again)
            }
            RequestKind::Pipe(request) => RequestKind::Pipe(pipe::PipeRequest {
                method,
                url: request.url.clone(),
                headers: HeaderMap::new(),
                body: Body::empty(),
                timeout: request.timeout,
            }),
        }
    }
}

impl std::fmt::Debug for Request {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match &self.kind {
            #[cfg(not(target_family = "wasm"))]
            RequestKind::Native(request) => request.fmt(f),
            RequestKind::Pipe(request) => f
                .debug_struct("Request")
                .field("method", &request.method)
                .field("headers", &request.headers)
                .finish_non_exhaustive(),
        }
    }
}

impl Request {
    #[cfg(test)]
    pub(crate) fn headers(&self) -> &HeaderMap {
        match &self.kind {
            #[cfg(not(target_family = "wasm"))]
            RequestKind::Native(request) => request.headers(),
            RequestKind::Pipe(request) => &request.headers,
        }
    }

    /// The proxy replaces a built request's headers with its allowlist.
    #[cfg(feature = "desktop")]
    pub(crate) fn headers_mut(&mut self) -> &mut HeaderMap {
        match &mut self.kind {
            #[cfg(not(target_family = "wasm"))]
            RequestKind::Native(request) => request.headers_mut(),
            RequestKind::Pipe(request) => &mut request.headers,
        }
    }
}

/// A request body: bytes known up front, or one chunk produced once the
/// request's connection is open ([`deferred_body`]).
pub(crate) struct Body {
    kind: BodyKind,
}

pub(crate) type DeferredChunk = BoxFuture<'static, std::io::Result<Bytes>>;

enum BodyKind {
    Bytes(Bytes),
    Deferred(DeferredChunk),
}

impl Body {
    /// A deferred chunk followed by `durability`'s barrier; bytes as they are.
    fn behind(self, durability: Durability) -> Self {
        match self.kind {
            BodyKind::Bytes(_) => self,
            BodyKind::Deferred(chunk) => Self {
                kind: BodyKind::Deferred(Box::pin(async move {
                    let bytes = chunk.await?;
                    durability
                        .barrier()
                        .await
                        .map_err(|e| std::io::Error::other(format!("not sent: {e}")))?;
                    Ok(bytes)
                })),
            },
        }
    }

    pub(super) fn empty() -> Self {
        Self::from(Bytes::new())
    }

    /// Its bytes, when they are known up front.
    fn bytes(&self) -> Option<&[u8]> {
        match &self.kind {
            BodyKind::Bytes(bytes) => Some(bytes),
            BodyKind::Deferred(_) => None,
        }
    }

    /// Its bytes: a deferred body's produced now.
    async fn into_bytes(self) -> std::io::Result<Bytes> {
        match self.kind {
            BodyKind::Bytes(bytes) => Ok(bytes),
            BodyKind::Deferred(chunk) => chunk.await,
        }
    }

    /// The bytes again, for a redirect that resends them; a deferred body is
    /// produced once and cannot be.
    fn try_clone(&self) -> Option<Self> {
        match &self.kind {
            BodyKind::Bytes(bytes) => Some(Self::from(bytes.clone())),
            BodyKind::Deferred(_) => None,
        }
    }

    #[cfg(not(target_family = "wasm"))]
    fn into_native(self) -> reqwest::Body {
        match self.kind {
            BodyKind::Bytes(bytes) => reqwest::Body::from(bytes),
            BodyKind::Deferred(chunk) => {
                reqwest::Body::wrap_stream(futures_util::stream::once(chunk))
            }
        }
    }
}

impl From<Bytes> for Body {
    fn from(bytes: Bytes) -> Self {
        Self {
            kind: BodyKind::Bytes(bytes),
        }
    }
}

impl From<Vec<u8>> for Body {
    fn from(bytes: Vec<u8>) -> Self {
        Self::from(Bytes::from(bytes))
    }
}

impl From<String> for Body {
    fn from(text: String) -> Self {
        Self::from(Bytes::from(text))
    }
}

/// A body of one chunk that `chunk` produces once the request's connection is
/// open (and, to the Eidola backend, attested), before anything of the
/// request is written: the dialed transport awaits it there and hands its
/// connection the bytes, so what a connection holds is `Send` on every target;
/// reqwest asks for it as the body's one chunk. The sending client's
/// durability barrier runs after `chunk` and before its bytes are written
/// ([`RequestBuilder::body`]), so a commit `chunk` makes is durable before the
/// request carries what it wrote.
pub(crate) fn deferred_body<F>(chunk: F) -> Body
where
    F: std::future::Future<Output = std::io::Result<Bytes>>
        + tinfoil_verifier::pipe::MaybeSend
        + 'static,
{
    Body {
        kind: BodyKind::Deferred(Box::pin(chunk)),
    }
}

/// The connection a response arrived on, as the client that dialed it
/// identifies it: an identity unique in this process, and the attestation it
/// passed when it was opened (`None` for a connection to an endpoint that
/// carries none). Every response a connection carries names it, whichever
/// dialer opened it.
#[derive(Clone, Debug)]
pub(crate) struct ConnectionInfo {
    pub(crate) id: u64,
    pub(crate) attestation: Option<Arc<tinfoil_verifier::VerifiedAttestation>>,
    /// The Record's name for the way it went ([`Route::record_name`]).
    pub(crate) transport: &'static str,
}

/// A response: its head, and a body read as it arrives — recorded as it is
/// read ([`record::Exchange`]).
pub(crate) struct Response {
    kind: ResponseKind,
    record: record::Exchange,
}

enum ResponseKind {
    #[cfg(not(target_family = "wasm"))]
    Native(reqwest::Response),
    Pipe(pipe::PipeResponse),
}

#[cfg(not(target_family = "wasm"))]
impl From<reqwest::Response> for Response {
    fn from(response: reqwest::Response) -> Self {
        Self {
            kind: ResponseKind::Native(response),
            record: record::Exchange::none(),
        }
    }
}

/// A response body's chunks, as they arrive: `Send` natively.
#[cfg(not(target_family = "wasm"))]
pub(crate) type BodyStream =
    std::pin::Pin<Box<dyn futures_util::Stream<Item = Result<Bytes, Error>> + Send>>;
/// A response body's chunks, as they arrive: `Send` natively.
#[cfg(target_family = "wasm")]
pub(crate) type BodyStream =
    std::pin::Pin<Box<dyn futures_util::Stream<Item = Result<Bytes, Error>>>>;

impl Response {
    /// A response whose exchange `record` finishes recording.
    fn recorded(kind: ResponseKind, mut record: record::Exchange) -> Self {
        let mut response = Self {
            kind,
            record: record::Exchange::none(),
        };
        record.responded(response.status(), response.headers(), response.connection());
        response.record = record;
        response
    }

    /// A redirect this app followed: its row says so, and its body is not
    /// read.
    async fn followed(mut self) {
        std::mem::replace(&mut self.record, record::Exchange::none())
            .followed()
            .await;
    }

    /// The id of this exchange's `request` row, for a caller that attaches it
    /// to what it answered (`db::attach_requests`) or states its own verdict
    /// on it (`db::note_request_error`). `None` where nothing is recorded.
    pub(crate) fn record_id(&self) -> Option<String> {
        self.record.id().map(str::to_string)
    }

    /// The connection this response arrived on, where the transport names
    /// one: every response of a dialed stream; none from reqwest.
    pub(crate) fn connection(&self) -> Option<ConnectionInfo> {
        match &self.kind {
            #[cfg(not(target_family = "wasm"))]
            ResponseKind::Native(_) => None,
            ResponseKind::Pipe(response) => Some(response.connection.clone()),
        }
    }

    pub(crate) fn status(&self) -> StatusCode {
        match &self.kind {
            #[cfg(not(target_family = "wasm"))]
            ResponseKind::Native(response) => response.status(),
            ResponseKind::Pipe(response) => response.status,
        }
    }

    pub(crate) fn headers(&self) -> &HeaderMap {
        match &self.kind {
            #[cfg(not(target_family = "wasm"))]
            ResponseKind::Native(response) => response.headers(),
            ResponseKind::Pipe(response) => &response.headers,
        }
    }

    /// The body's length as its head declares it — the peer's claim, for an
    /// early refusal, never for when to stop reading.
    pub(crate) fn content_length(&self) -> Option<u64> {
        match &self.kind {
            #[cfg(not(target_family = "wasm"))]
            ResponseKind::Native(response) => response.content_length(),
            ResponseKind::Pipe(response) => response.content_length(),
        }
    }

    pub(crate) fn bytes_stream(self) -> BodyStream {
        let stream: BodyStream = match self.kind {
            #[cfg(not(target_family = "wasm"))]
            ResponseKind::Native(response) => Box::pin(
                response
                    .bytes_stream()
                    .map(|chunk| chunk.map_err(Error::from)),
            ),
            ResponseKind::Pipe(response) => response.into_stream(),
        };
        self.record.tee(stream)
    }
}

/// The client's durability barrier ([`Durability::barrier`]), refusing the
/// request when it fails: it has not left, and must not.
async fn barrier(durability: &Durability) -> Result<(), Error> {
    durability
        .barrier()
        .await
        .map_err(|e| Error::request(format!("not sent: {e}")).before_sending())
}

/// A transport failure.
///
/// Its text never carries the request URL (a model link's query is its
/// authorization): [`crate::error::request_error_text`] renders a native one
/// without it, and the host-socket transport never writes it.
#[derive(Debug)]
pub struct Error {
    kind: ErrorKind,
    /// Why Tor or the SOCKS pool could not carry the request, when its
    /// dialer said so or a connection over it ran out of time opening.
    /// Boxed: the common case is none, and the error stays small.
    relay: Option<Box<RelayFailure>>,
    /// The request certainly never left: it failed before any byte of it
    /// was written on any connection (no connection opened, a barrier or
    /// its body refused it first). Nothing of it reached a server.
    unsent: bool,
}

/// Why a relay (Tor, or a proxy of the SOCKS pool) could not carry a
/// request.
#[derive(Debug)]
enum RelayFailure {
    Tor(crate::tor::TorFailure),
    Socks(crate::socks::SocksFailure),
    /// The relayed route refused the request's URL before dialing anything
    /// for it: the route's transport, and why.
    Refused(
        crate::backends::BackendTransport,
        crate::backends::TransportTargetRefusal,
    ),
}

#[derive(Debug)]
enum ErrorKind {
    #[cfg(not(target_family = "wasm"))]
    Native(reqwest::Error),
    /// The request could not be built.
    Builder(String),
    /// Sending it, or reading its answer, failed.
    Request(String),
    /// The request's own deadline (`RequestBuilder::timeout`) passed before
    /// its answer, its body included, was read.
    TimedOut,
}

#[cfg(not(target_family = "wasm"))]
impl From<reqwest::Error> for Error {
    fn from(error: reqwest::Error) -> Self {
        Self {
            kind: ErrorKind::Native(error),
            relay: None,
            unsent: false,
        }
    }
}

impl Error {
    fn builder(message: impl Into<String>) -> Self {
        Self {
            kind: ErrorKind::Builder(message.into()),
            relay: None,
            // A request that could not be built was never sent.
            unsent: true,
        }
    }

    /// The request's deadline passed.
    pub(super) fn timed_out() -> Self {
        Self {
            kind: ErrorKind::TimedOut,
            relay: None,
            unsent: false,
        }
    }

    /// Whether the request's own deadline (`RequestBuilder::timeout`) ended
    /// it: on the response's head or while its body was read.
    pub(crate) fn is_timeout(&self) -> bool {
        match &self.kind {
            #[cfg(not(target_family = "wasm"))]
            ErrorKind::Native(e) => e.is_timeout(),
            ErrorKind::TimedOut => true,
            ErrorKind::Builder(_) | ErrorKind::Request(_) => false,
        }
    }

    fn request(message: impl Into<String>) -> Self {
        Self {
            kind: ErrorKind::Request(message.into()),
            relay: None,
            unsent: false,
        }
    }

    /// `route` refused to carry the request to its URL: nothing was dialed
    /// for it.
    fn refused_target(refusal: crate::backends::TransportTargetRefusal, route: Route) -> Self {
        use crate::backends::TransportTargetRefusal;
        let why = match refusal {
            TransportTargetRefusal::NotHttps => "only https URLs are sent, and this one is not",
            TransportTargetRefusal::LocalHost => {
                "a host on this machine or its local network is never asked for"
            }
            TransportTargetRefusal::NoUrl => "this URL names no host",
        };
        Self {
            relay: Some(Box::new(RelayFailure::Refused(
                route.backend_transport(),
                refusal,
            ))),
            ..Self::request(format!("refused: over {}, {why}", route.record_name()))
                .before_sending()
        }
    }

    /// The URL a relayed route refused to carry, if that is what failed:
    /// the route's transport, and why.
    pub(crate) fn target_refusal(
        &self,
    ) -> Option<(
        crate::backends::BackendTransport,
        crate::backends::TransportTargetRefusal,
    )> {
        match self.relay.as_deref() {
            Some(RelayFailure::Refused(transport, refusal)) => Some((transport.clone(), *refusal)),
            _ => None,
        }
    }

    /// The same failure, known to have happened before any byte of the
    /// request was written.
    fn before_sending(mut self) -> Self {
        self.unsent = true;
        self
    }

    /// The same failure, known to be one of the request having left: a
    /// redirect hop after the first was sent.
    fn after_sending(mut self) -> Self {
        self.unsent = false;
        self
    }

    fn with_tor(mut self, failure: Option<crate::tor::TorFailure>) -> Self {
        if let Some(failure) = failure {
            self.relay = Some(Box::new(RelayFailure::Tor(failure)));
        }
        self
    }

    /// Why Tor could not carry the request, if that is what failed.
    pub(crate) fn tor_failure(&self) -> Option<crate::tor::TorFailure> {
        match self.relay.as_deref() {
            Some(RelayFailure::Tor(failure)) => Some(failure.clone()),
            _ => None,
        }
    }

    fn with_socks(mut self, failure: Option<crate::socks::SocksFailure>) -> Self {
        if let Some(failure) = failure {
            self.relay = Some(Box::new(RelayFailure::Socks(failure)));
        }
        self
    }

    /// Why the SOCKS pool could not carry the request, if that is what
    /// failed.
    pub(crate) fn socks_failure(&self) -> Option<crate::socks::SocksFailure> {
        match self.relay.as_deref() {
            Some(RelayFailure::Socks(failure)) => Some(failure.clone()),
            _ => None,
        }
    }

    /// Whether the request certainly never left this process: it failed
    /// before any byte of it was written on any connection, so no server can
    /// have seen any of it — a spend it carried included.
    pub(crate) fn never_left(&self) -> bool {
        self.unsent
    }

    /// The request could not be built (a malformed URL, header or body).
    pub(crate) fn is_builder(&self) -> bool {
        match &self.kind {
            #[cfg(not(target_family = "wasm"))]
            ErrorKind::Native(e) => e.is_builder(),
            ErrorKind::Builder(_) => true,
            ErrorKind::Request(_) | ErrorKind::TimedOut => false,
        }
    }

    /// The error as the Record keeps it: any URL it names stands as the
    /// Record shows a request's, its query's values withheld
    /// ([`record::url_for_record`]).
    pub(crate) fn text_for_record(&self) -> String {
        let text = self.to_string();
        match &self.kind {
            #[cfg(not(target_family = "wasm"))]
            ErrorKind::Native(e) => match e.url() {
                Some(url) => text.replace(url.as_str(), &record::url_for_record(url)),
                None => text,
            },
            _ => text,
        }
    }

    /// The error as text with no request URL in it, its causes appended.
    pub(crate) fn text_without_url(self) -> String {
        match self.kind {
            #[cfg(not(target_family = "wasm"))]
            ErrorKind::Native(e) => {
                let e = e.without_url();
                let mut chain = format!("{e}");
                let mut source = std::error::Error::source(&e);
                while let Some(err) = source {
                    use std::fmt::Write;
                    let _ = write!(chain, ": {err}");
                    source = err.source();
                }
                chain
            }
            ErrorKind::Builder(message) => format!("builder error: {message}"),
            ErrorKind::Request(message) => format!("error sending request: {message}"),
            ErrorKind::TimedOut => "error sending request: operation timed out".to_string(),
        }
    }
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match &self.kind {
            #[cfg(not(target_family = "wasm"))]
            ErrorKind::Native(e) => e.fmt(f),
            ErrorKind::Builder(message) => write!(f, "builder error: {message}"),
            ErrorKind::Request(message) => write!(f, "error sending request: {message}"),
            ErrorKind::TimedOut => f.write_str("error sending request: operation timed out"),
        }
    }
}

impl std::error::Error for Error {}

impl Default for Body {
    fn default() -> Self {
        Self::empty()
    }
}
