//! A pool of SOCKS5 proxies as the transport of every backend, and of the
//! updater, whose transport resolves to [`crate::BackendTransport::Socks5h`]
//! ([`crate::TransportSetting::resolve`]).
//!
//! **The shape a VPN provider's in-tunnel proxies suggest.** A provider such
//! as Mullvad or IVPN runs a SOCKS5 proxy on each of its servers, reachable
//! only from inside its tunnel, and each proxy has one fixed exit address. A
//! request's exit varies only by which server's proxy carries it, so the pool
//! is a list of proxies, configured once for the profile, and every isolation
//! group (every dialer, made where a Tor dialer is made: one per client, and
//! one per external backend) is given one of them for its lifetime
//! ([`SocksSlot::dialer`]): chosen at random among the proxies the fewest live
//! groups hold, so concurrent groups spread across exits. A lineage's pooled
//! client keeps its proxy while its prefix-cache key holds.
//!
//! **Names are resolved by the proxy** (the `h`): every target is sent as a
//! domain name, never resolved here; an IP-literal target is sent as that
//! address. A proxy configured without credentials is also offered fresh,
//! random credentials of the group's own, which a proxy that isolates by
//! them (a Tor daemon's SOCKS port, `IsolateSOCKSAuth`) honours and a VPN's
//! proxy ignores; configured credentials are used as given.
//!
//! **No fallback.** A dial the proxy cannot complete fails the request with
//! [`crate::AppError::Socks`], whose [`SocksFailure`] says why; nothing is
//! retried on another proxy, and nothing goes directly. With the VPN off, its
//! in-tunnel proxies are unreachable, so that mistake fails closed. Nothing
//! here tells a proxy from something else answering at its address: a party
//! on the local network that impersonates one is not stopped by this.
//!
//! **A change of the pool is a change of the transport.** The pool's digest
//! ([`SocksPool::digest`]) is part of what a connection over it is
//! ([`crate::backends::Network::identity`]): of a prefix-cache key's trust
//! domain and a pooled client's identity, so a key never travels through two
//! pools, and a write that changes the pool forgets every key outside the
//! domain it leaves and retires every pooled client and kept dialer, as a
//! change of the transport does.
//!
//! The types a consumer reads are in every build; the dialer is native only,
//! and a core on a host's network (the mobile app) refuses the transport.

use serde::{Deserialize, Serialize};

use crate::error::AppError;

mod pool;
pub mod provider;

pub(crate) use pool::PoolWrite;

#[cfg(not(target_family = "wasm"))]
mod client;
#[cfg(not(target_family = "wasm"))]
pub(crate) use client::SocksSlot;

/// Bounds opening a connection through a SOCKS proxy: the TCP connection to
/// the proxy, the greeting, authentication and `CONNECT`, the proxy's own
/// connection to the destination, and the TLS handshake over it.
///
/// The proxy connects to the destination as a direct client would, so this
/// is the direct route's ten seconds plus five for the hop in front of it:
/// the greeting, the authentication and the `CONNECT` reply are three round
/// trips to a proxy inside a VPN tunnel, and five seconds covers them on a
/// slow tunnel several times over without hiding a proxy that is not there.
pub const SOCKS_CONNECT_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(15);

/// Bounds the inline attestation over a connection through a SOCKS proxy:
/// the request for the attestation document (about 80 KB) and its check.
///
/// The direct route's ten seconds, plus five for a document relayed through
/// a VPN server's proxy, whose path is longer and may be slower than this
/// machine's own.
pub const SOCKS_ATTESTATION_DEADLINE: std::time::Duration = std::time::Duration::from_secs(15);

/// Where one proxy of the pool listens: a host name or address and a port.
///
/// Spelled `host:port`, an IPv6 address in brackets (`[::1]:1080`); a host
/// name is kept lower-case.
#[derive(Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub struct SocksEndpoint {
    pub host: String,
    pub port: u16,
}

impl SocksEndpoint {
    /// `host:port`, or `[v6]:port`.
    pub fn parse(s: &str) -> Result<Self, AppError> {
        let bad = || AppError::Config {
            message: format!("`{s}` is not a proxy address: expected host:port"),
        };
        let s = s.trim();
        let (host, port) = match s.strip_prefix('[') {
            Some(rest) => {
                let (host, port) = rest.split_once("]:").ok_or_else(bad)?;
                host.parse::<std::net::Ipv6Addr>().map_err(|_| bad())?;
                (host, port)
            }
            None => {
                let (host, port) = s.rsplit_once(':').ok_or_else(bad)?;
                if host.contains(':') {
                    return Err(bad());
                }
                (host, port)
            }
        };
        let port: u16 = port.parse().map_err(|_| bad())?;
        let endpoint = Self {
            host: host.to_ascii_lowercase(),
            port,
        };
        endpoint.check().map_err(|_| bad())?;
        Ok(endpoint)
    }

    /// Refuse an endpoint the dialer could read as some other address.
    ///
    /// **The host is an IPv6 address, or a name or IPv4 address made only of
    /// letters, digits, `.`, `-` and `_`**, and the port is not 0. The
    /// direct dialer reads `host:port` as a URI authority, so anything that
    /// is a delimiter there (`@`, `/`, `?`, `#`, `%`, `[`, `]`, a stray `:`)
    /// would let one spelling be checked and another dialed:
    /// `ignored@10.64.0.1` names a host the connected-server check does not
    /// recognise and connects to 10.64.0.1. Every endpoint a pool write
    /// stores passes this, however it arrived (`parse`, a provider's list, a
    /// value over the control protocol).
    pub(crate) fn check(&self) -> Result<(), AppError> {
        let bad = || AppError::Config {
            message: format!("`{self}` is not a proxy address: expected host:port"),
        };
        if self.port == 0 || self.host.is_empty() || self.host.len() > 253 {
            return Err(bad());
        }
        if self.host.contains(':') {
            return match self.host.parse::<std::net::Ipv6Addr>() {
                Ok(_) => Ok(()),
                Err(_) => Err(bad()),
            };
        }
        let allowed = |c: char| c.is_ascii_alphanumeric() || matches!(c, '.' | '-' | '_');
        if !self.host.chars().all(allowed) {
            return Err(bad());
        }
        Ok(())
    }
}

impl std::fmt::Display for SocksEndpoint {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        if self.host.contains(':') {
            write!(f, "[{}]:{}", self.host, self.port)
        } else {
            write!(f, "{}:{}", self.host, self.port)
        }
    }
}

/// A username and password for a proxy (RFC 1929): each 1 to 255 bytes.
#[derive(Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SocksCredentials {
    pub username: String,
    pub password: String,
}

impl std::fmt::Debug for SocksCredentials {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SocksCredentials")
            .field("username", &self.username)
            .finish_non_exhaustive()
    }
}

impl SocksCredentials {
    /// Refuse credentials RFC 1929 cannot carry.
    pub(crate) fn check(&self) -> Result<(), AppError> {
        for (what, value) in [("username", &self.username), ("password", &self.password)] {
            if value.is_empty() || value.len() > 255 {
                return Err(AppError::Config {
                    message: format!("a SOCKS proxy's {what} is 1 to 255 bytes"),
                });
            }
        }
        Ok(())
    }
}

/// A provider whose server list fills the pool ([`provider`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum SocksProvider {
    /// Mullvad: the SOCKS5 proxy of every active WireGuard server.
    Mullvad,
}

impl SocksProvider {
    /// The column's spelling.
    pub fn as_str(self) -> &'static str {
        match self {
            SocksProvider::Mullvad => "mullvad",
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "mullvad" => Some(SocksProvider::Mullvad),
            _ => None,
        }
    }
}

impl std::fmt::Display for SocksProvider {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

/// A provider's list as the pool's source: which provider, and which of its
/// countries (ISO 3166 two-letter codes, lower-case; none = every one).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SocksPreset {
    pub provider: SocksProvider,
    #[serde(default)]
    pub countries: Vec<String>,
}

impl SocksPreset {
    /// The same preset, its countries lower-case, sorted and checked.
    pub(crate) fn normalized(mut self) -> Result<Self, AppError> {
        for country in &mut self.countries {
            *country = country.trim().to_ascii_lowercase();
            if country.len() != 2 || !country.bytes().all(|b| b.is_ascii_lowercase()) {
                return Err(AppError::Config {
                    message: format!("`{country}` is not a two-letter country code"),
                });
            }
        }
        self.countries.sort();
        self.countries.dedup();
        Ok(self)
    }
}

/// One proxy of the pool, as surfaced: its credentials' password is never
/// carried, only whether credentials are set.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SocksProxyInfo {
    pub endpoint: SocksEndpoint,
    /// The configured username; `None` = no credentials of its own (each
    /// isolation group offers fresh ones).
    pub username: Option<String>,
    /// The provider whose list it came from; `None` = entered by hand.
    pub provider: Option<SocksProvider>,
}

/// The pool, as surfaced (`AppCore::socks_pool`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SocksPoolInfo {
    pub proxies: Vec<SocksProxyInfo>,
    /// The provider list it is filled from, if any.
    pub preset: Option<SocksPreset>,
    /// When that list was last fetched (ms since the epoch).
    pub refreshed_at: Option<i64>,
}

/// One proxy as a dialer is drawn from it.
#[derive(Clone, PartialEq, Eq)]
pub(crate) struct SocksProxy {
    pub(crate) endpoint: SocksEndpoint,
    pub(crate) credentials: Option<SocksCredentials>,
}

/// The pool as stored: every proxy, the preset that fills it and its last
/// fetch. Cheap to clone.
#[derive(Clone, Default)]
pub(crate) struct SocksPool {
    proxies: std::sync::Arc<Vec<SocksProxy>>,
    digest: String,
    pub(crate) preset: Option<SocksPreset>,
    pub(crate) refreshed_at: Option<i64>,
}

impl SocksPool {
    pub(crate) fn new(
        mut proxies: Vec<SocksProxy>,
        preset: Option<SocksPreset>,
        refreshed_at: Option<i64>,
    ) -> Self {
        proxies.sort_by(|a, b| a.endpoint.cmp(&b.endpoint));
        let digest = digest(&proxies);
        Self {
            proxies: std::sync::Arc::new(proxies),
            digest,
            preset,
            refreshed_at,
        }
    }

    /// Every proxy, in endpoint order.
    #[cfg_attr(target_family = "wasm", allow(dead_code))]
    pub(crate) fn proxies(&self) -> &[SocksProxy] {
        &self.proxies
    }

    /// What the pool is, as one value: a digest of every proxy and its
    /// credentials, so a change to either is a change of what a connection
    /// over the pool is.
    pub(crate) fn digest(&self) -> &str {
        &self.digest
    }

    /// Whether the preset's list is due a fetch: one is set, and it was last
    /// fetched more than [`provider::REFRESH_INTERVAL`] ago.
    #[cfg_attr(target_family = "wasm", allow(dead_code))]
    pub(crate) fn preset_is_stale(&self, now_ms: i64) -> bool {
        self.preset.is_some()
            && self.refreshed_at.is_none_or(|at| {
                now_ms.saturating_sub(at) >= provider::REFRESH_INTERVAL.as_millis() as i64
            })
    }
}

/// Domain-separated and length-prefixed, so no two pools share a digest by
/// concatenation.
fn digest(proxies: &[SocksProxy]) -> String {
    use sha2::{Digest, Sha256};
    let mut h = Sha256::new();
    h.update(b"eidola/socks-pool/v1");
    let mut part = |s: Option<&str>| match s {
        Some(s) => {
            h.update([1u8]);
            h.update((s.len() as u64).to_be_bytes());
            h.update(s.as_bytes());
        }
        None => h.update([0u8]),
    };
    for proxy in proxies {
        part(Some(&proxy.endpoint.host));
        part(Some(&proxy.endpoint.port.to_string()));
        part(proxy.credentials.as_ref().map(|c| c.username.as_str()));
        part(proxy.credentials.as_ref().map(|c| c.password.as_str()));
    }
    h.finalize().iter().map(|b| format!("{b:02x}")).collect()
}

/// Why a request that resolves to `socks5h` could not be carried by the
/// pool. Nothing of the request was sent.
///
/// **Data, not prose**: the variant says what is wrong; `proxy` names the
/// proxy the request's isolation group was given, and `message` is English
/// detail for a log.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
#[non_exhaustive]
pub enum SocksFailure {
    /// The pool has no proxies.
    EmptyPool,
    /// The proxy could not be reached (with a VPN's in-tunnel proxy, most
    /// often: the VPN is not connected).
    Unreachable { proxy: String, message: String },
    /// The proxy accepted none of the authentication offered, or refused the
    /// credentials.
    AuthRefused { proxy: String },
    /// The proxy refused the connection, with its reply code (RFC 1928:
    /// 1 failure, 2 not allowed, 3 network unreachable, 4 host unreachable,
    /// 5 refused, 6 TTL expired, 7 command unsupported, 8 address type
    /// unsupported).
    Refused { proxy: String, code: u8 },
    /// Opening the connection through the proxy took too long.
    TimedOut,
    /// The proxy answered with something that is not SOCKS5.
    Protocol { proxy: String, message: String },
    /// The destination's name is longer than SOCKS5 can carry.
    InvalidTarget,
}

impl std::fmt::Display for SocksFailure {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            SocksFailure::EmptyPool => f.write_str("no SOCKS proxies are configured"),
            SocksFailure::Unreachable { proxy, message } => {
                write!(f, "the SOCKS proxy {proxy} could not be reached: {message}")
            }
            SocksFailure::AuthRefused { proxy } => {
                write!(f, "the SOCKS proxy {proxy} refused the authentication")
            }
            SocksFailure::Refused { proxy, code } => {
                let reason = match code {
                    1 => "general failure",
                    2 => "not allowed by its rules",
                    3 => "network unreachable",
                    4 => "host unreachable",
                    5 => "connection refused",
                    6 => "TTL expired",
                    7 => "command not supported",
                    8 => "address type not supported",
                    _ => "unknown reply",
                };
                write!(
                    f,
                    "the SOCKS proxy {proxy} refused the connection ({code}: {reason})"
                )
            }
            SocksFailure::TimedOut => {
                f.write_str("the connection through the SOCKS proxy timed out")
            }
            SocksFailure::Protocol { proxy, message } => {
                write!(
                    f,
                    "the SOCKS proxy {proxy} answered unexpectedly: {message}"
                )
            }
            SocksFailure::InvalidTarget => {
                f.write_str("the destination's name is too long for a SOCKS proxy")
            }
        }
    }
}

/// A [`SocksFailure`] as the source of a dial's `io::Error`: how the SOCKS
/// dialer's reason crosses `tinfoil_verifier::pipe` (whose `Error::Dial`
/// keeps the `io::Error`) to `crate::transport`, which reads it back
/// ([`SocksDialFailure::of`]).
#[derive(Debug)]
pub(crate) struct SocksDialFailure(pub(crate) SocksFailure);

impl std::fmt::Display for SocksDialFailure {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        self.0.fmt(f)
    }
}

impl std::error::Error for SocksDialFailure {}

impl SocksDialFailure {
    /// The failure a dial's error carries, if it came from the SOCKS dialer.
    pub(crate) fn of(e: &std::io::Error) -> Option<SocksFailure> {
        e.get_ref()
            .and_then(|inner| inner.downcast_ref::<SocksDialFailure>())
            .map(|failure| failure.0.clone())
    }

    /// The `io::Error` the SOCKS dialer reports `failure` as.
    #[cfg_attr(target_family = "wasm", allow(dead_code))]
    pub(crate) fn into_io(failure: SocksFailure, kind: std::io::ErrorKind) -> std::io::Error {
        std::io::Error::new(kind, SocksDialFailure(failure))
    }
}

/// **Test-only seam.** The dial error the SOCKS dialer reports for
/// `failure`, for a test's dialer to fail with.
#[doc(hidden)]
#[cfg(feature = "test-support")]
pub fn test_socks_dial_error(failure: SocksFailure) -> std::io::Error {
    SocksDialFailure::into_io(failure, std::io::ErrorKind::Other)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn proxy(host: &str, port: u16, credentials: Option<(&str, &str)>) -> SocksProxy {
        SocksProxy {
            endpoint: SocksEndpoint {
                host: host.into(),
                port,
            },
            credentials: credentials.map(|(u, p)| SocksCredentials {
                username: u.into(),
                password: p.into(),
            }),
        }
    }

    #[test]
    fn an_endpoint_parses_as_host_and_port() {
        let e = SocksEndpoint::parse("SE-Sto-WG-socks5-001.relays.mullvad.net:1080").unwrap();
        assert_eq!(e.host, "se-sto-wg-socks5-001.relays.mullvad.net");
        assert_eq!(e.port, 1080);
        assert_eq!(
            e.to_string(),
            "se-sto-wg-socks5-001.relays.mullvad.net:1080"
        );
        let v6 = SocksEndpoint::parse("[::1]:9050").unwrap();
        assert_eq!(v6.host, "::1");
        assert_eq!(v6.to_string(), "[::1]:9050");
        for bad in [
            "",
            "host",
            "host:0",
            "host:70000",
            ":1080",
            "::1:1080",
            "[nothost]:1",
            "ignored@10.64.0.1:1080",
            "user:pass@10.64.0.1:1080",
            "10.64.0.1/x:1080",
            "10.64.0.1?:1080",
            "10.64.0.1#:1080",
            "10%2e64.0.1:1080",
            "a b:1080",
            "[::1%25lo0]:1080",
        ] {
            assert!(SocksEndpoint::parse(bad).is_err(), "{bad}");
        }
    }

    /// **An endpoint that never went through `parse` is held to the same
    /// grammar**: a value over the control protocol arrives as a struct.
    #[test]
    fn an_endpoint_built_directly_is_held_to_the_host_grammar() {
        for host in ["ignored@10.64.0.1", "10.64.0.1/x", "a b", "", "::zz"] {
            let endpoint = SocksEndpoint {
                host: host.to_string(),
                port: 1080,
            };
            assert!(endpoint.check().is_err(), "{host}");
        }
        for host in [
            "10.8.0.1",
            "se-sto-wg-socks5-001.relays.mullvad.net",
            "::1",
            "my_proxy.lan",
        ] {
            let endpoint = SocksEndpoint {
                host: host.to_string(),
                port: 1080,
            };
            assert!(endpoint.check().is_ok(), "{host}");
        }
    }

    /// **The pool's digest is every proxy and its credentials**, in no
    /// particular order: a proxy added or removed, or credentials set,
    /// changed or cleared, is a new digest; the same pool listed in another
    /// order is the same one.
    #[test]
    fn a_pools_digest_names_every_proxy_and_its_credentials() {
        let a = proxy("a.example", 1080, None);
        let b = proxy("b.example", 1080, None);
        let pool = |proxies: Vec<SocksProxy>| SocksPool::new(proxies, None, None).digest;
        let base = pool(vec![a.clone(), b.clone()]);
        assert_eq!(base, pool(vec![b.clone(), a.clone()]));
        assert_ne!(base, pool(vec![a.clone()]));
        assert_ne!(
            base,
            pool(vec![a.clone(), b.clone(), proxy("c.example", 1080, None)])
        );
        assert_ne!(base, pool(vec![a.clone(), proxy("b.example", 1081, None)]));
        let with = |u, p| pool(vec![a.clone(), proxy("b.example", 1080, Some((u, p)))]);
        assert_ne!(base, with("u", "p"));
        assert_ne!(with("u", "p"), with("u", "q"));
        assert_ne!(with("u", "p"), with("v", "p"));
        assert_ne!(pool(Vec::new()), base);
    }

    #[test]
    fn a_socks_dial_failure_carries_its_reason() {
        let e = SocksDialFailure::into_io(
            SocksFailure::Refused {
                proxy: "p:1".into(),
                code: 5,
            },
            std::io::ErrorKind::ConnectionRefused,
        );
        assert!(matches!(
            SocksDialFailure::of(&e),
            Some(SocksFailure::Refused { code: 5, .. })
        ));
        let plain = std::io::Error::new(std::io::ErrorKind::ConnectionRefused, "refused");
        assert_eq!(SocksDialFailure::of(&plain), None);
    }
}
