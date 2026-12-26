//! The SOCKS5 client (RFC 1928, with RFC 1929's username and password) and
//! the pool's dialers. Native only.

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use tinfoil_verifier::pipe::{BoxFuture, Dialer, PipeStream, TcpDialer};
use tokio::io::{AsyncRead, AsyncReadExt as _, AsyncWrite, AsyncWriteExt as _};

use super::{
    SocksCredentials, SocksDialFailure, SocksEndpoint, SocksFailure, SocksPool, SocksProxy,
};
use crate::error::AppError;

const VERSION: u8 = 0x05;
const NO_AUTH: u8 = 0x00;
const USERNAME_PASSWORD: u8 = 0x02;
const NO_ACCEPTABLE: u8 = 0xff;
const CONNECT: u8 = 0x01;
const ATYP_IPV4: u8 = 0x01;
const ATYP_DOMAIN: u8 = 0x03;
const ATYP_IPV6: u8 = 0x04;

/// The pool's live isolation groups, and what the pool's dialers are drawn
/// from.
#[derive(Default)]
pub(crate) struct SocksSlot {
    /// How many live groups hold each proxy: a dialer counts while it exists.
    live: Arc<Mutex<HashMap<SocksEndpoint, usize>>>,
    /// A provider's list is being fetched in the background.
    pub(crate) refreshing: AtomicBool,
    /// When the last background fetch of a provider's list was started.
    pub(crate) last_refresh: Mutex<Option<std::time::Instant>>,
}

impl SocksSlot {
    /// A dialer of a new isolation group: one proxy of `pool` for its
    /// lifetime, chosen at random among those the fewest live groups hold, so
    /// concurrent groups spread across exits.
    pub(crate) fn dialer(&self, pool: &SocksPool) -> Result<Arc<dyn Dialer>, AppError> {
        let proxy = {
            let mut live = lock(&self.live);
            let held = |p: &SocksProxy| live.get(&p.endpoint).copied().unwrap_or(0);
            let fewest = pool
                .proxies()
                .iter()
                .map(held)
                .min()
                .ok_or(AppError::Socks {
                    failure: SocksFailure::EmptyPool,
                })?;
            let candidates: Vec<&SocksProxy> = pool
                .proxies()
                .iter()
                .filter(|p| held(p) == fewest)
                .collect();
            let proxy = candidates[random_below(candidates.len())].clone();
            *live.entry(proxy.endpoint.clone()).or_default() += 1;
            proxy
        };
        let auth = match &proxy.credentials {
            Some(given) => Auth::Given(given.clone()),
            None => Auth::Fresh(fresh_credentials()),
        };
        Ok(Arc::new(SocksDialer {
            _held: Held {
                live: Arc::clone(&self.live),
                endpoint: proxy.endpoint.clone(),
            },
            proxy: proxy.endpoint,
            auth,
        }))
    }

    /// How many live groups hold each proxy.
    #[cfg(any(test, feature = "test-support"))]
    pub(crate) fn live(&self) -> HashMap<SocksEndpoint, usize> {
        lock(&self.live).clone()
    }
}

/// A uniformly random index below `n` (`n > 0`).
fn random_below(n: usize) -> usize {
    use rand_core::Rng as _;
    let n = n as u64;
    // Rejection sampling: the largest multiple of `n` below 2^64 bounds the
    // draws taken, so every index is equally likely.
    let zone = u64::MAX - (u64::MAX % n);
    loop {
        let draw = anonymous_credits::OsRng.next_u64();
        if draw < zone {
            return (draw % n) as usize;
        }
    }
}

/// Credentials of a group's own: 128 random bits each, as hex.
fn fresh_credentials() -> SocksCredentials {
    use rand_core::Rng as _;
    let draw = || {
        let mut bytes = [0u8; 16];
        anonymous_credits::OsRng.fill_bytes(&mut bytes);
        bytes.iter().map(|b| format!("{b:02x}")).collect::<String>()
    };
    SocksCredentials {
        username: draw(),
        password: draw(),
    }
}

/// What a group authenticates with.
#[derive(Clone)]
enum Auth {
    /// The proxy's configured credentials, and nothing else.
    Given(SocksCredentials),
    /// No authentication, or these credentials of the group's own if the
    /// proxy prefers them.
    Fresh(SocksCredentials),
}

/// One isolation group's hold on its proxy, released with it.
struct Held {
    live: Arc<Mutex<HashMap<SocksEndpoint, usize>>>,
    endpoint: SocksEndpoint,
}

impl Drop for Held {
    fn drop(&mut self) {
        let mut live = lock(&self.live);
        if let Some(count) = live.get_mut(&self.endpoint) {
            *count = count.saturating_sub(1);
            if *count == 0 {
                live.remove(&self.endpoint);
            }
        }
    }
}

/// An isolation group: every connection through one proxy, with one
/// authentication.
struct SocksDialer {
    proxy: SocksEndpoint,
    auth: Auth,
    /// Released when the group ends.
    _held: Held,
}

impl Dialer for SocksDialer {
    fn dial<'a>(&'a self, host: &'a str, port: u16) -> BoxFuture<'a, std::io::Result<PipeStream>> {
        Box::pin(async move {
            let proxy = self.proxy.to_string();
            let fail = |failure: SocksFailure, kind| SocksDialFailure::into_io(failure, kind);
            let mut stream = TcpDialer
                .dial(&self.proxy.host, self.proxy.port)
                .await
                .map_err(|e| {
                    fail(
                        SocksFailure::Unreachable {
                            proxy: proxy.clone(),
                            message: e.to_string(),
                        },
                        e.kind(),
                    )
                })?;
            connect(&mut stream, &proxy, &self.auth, host, port)
                .await
                .map_err(|failure| fail(failure, std::io::ErrorKind::Other))?;
            Ok(stream)
        })
    }
}

/// The greeting, the authentication and the `CONNECT` to `host:port` over
/// `stream`, which then carries the destination's bytes.
async fn connect<S: AsyncRead + AsyncWrite + Unpin + ?Sized>(
    stream: &mut S,
    proxy: &str,
    auth: &Auth,
    host: &str,
    port: u16,
) -> Result<(), SocksFailure> {
    let request = connect_request(host, port)?;
    let protocol = |message: String| SocksFailure::Protocol {
        proxy: proxy.to_string(),
        message,
    };
    let io = |e: std::io::Error| protocol(format!("the connection failed: {e}"));

    let (offered, credentials): (&[u8], &SocksCredentials) = match auth {
        Auth::Given(c) => (&[USERNAME_PASSWORD], c),
        Auth::Fresh(c) => (&[NO_AUTH, USERNAME_PASSWORD], c),
    };
    let mut greeting = vec![VERSION, offered.len() as u8];
    greeting.extend_from_slice(offered);
    stream.write_all(&greeting).await.map_err(io)?;
    let mut chosen = [0u8; 2];
    stream.read_exact(&mut chosen).await.map_err(io)?;
    if chosen[0] != VERSION {
        return Err(protocol(format!("version {} is not SOCKS5", chosen[0])));
    }
    match chosen[1] {
        NO_ACCEPTABLE => {
            return Err(SocksFailure::AuthRefused {
                proxy: proxy.to_string(),
            });
        }
        method if !offered.contains(&method) => {
            return Err(protocol(format!(
                "it chose method {method}, which was not offered"
            )));
        }
        USERNAME_PASSWORD => {
            let mut auth = vec![0x01, credentials.username.len() as u8];
            auth.extend_from_slice(credentials.username.as_bytes());
            auth.push(credentials.password.len() as u8);
            auth.extend_from_slice(credentials.password.as_bytes());
            stream.write_all(&auth).await.map_err(io)?;
            let mut status = [0u8; 2];
            stream.read_exact(&mut status).await.map_err(io)?;
            if status[1] != 0 {
                return Err(SocksFailure::AuthRefused {
                    proxy: proxy.to_string(),
                });
            }
        }
        _ => {}
    }

    stream.write_all(&request).await.map_err(io)?;
    let mut reply = [0u8; 4];
    stream.read_exact(&mut reply).await.map_err(io)?;
    if reply[0] != VERSION {
        return Err(protocol(format!("version {} is not SOCKS5", reply[0])));
    }
    if reply[1] != 0 {
        return Err(SocksFailure::Refused {
            proxy: proxy.to_string(),
            code: reply[1],
        });
    }
    // The address the proxy bound: read past, never used.
    let bound = match reply[3] {
        ATYP_IPV4 => 4,
        ATYP_IPV6 => 16,
        ATYP_DOMAIN => {
            let mut len = [0u8; 1];
            stream.read_exact(&mut len).await.map_err(io)?;
            len[0] as usize
        }
        other => return Err(protocol(format!("address type {other} in its reply"))),
    };
    let mut rest = vec![0u8; bound + 2];
    stream.read_exact(&mut rest).await.map_err(io)?;
    stream.flush().await.map_err(io)?;
    Ok(())
}

/// The `CONNECT` request for `host:port`: **a name is sent as a name, for the
/// proxy to resolve**, and an address literal as that address.
fn connect_request(host: &str, port: u16) -> Result<Vec<u8>, SocksFailure> {
    let host = host.trim_start_matches('[').trim_end_matches(']');
    let mut request = vec![VERSION, CONNECT, 0x00];
    match host.parse::<std::net::IpAddr>() {
        Ok(std::net::IpAddr::V4(ip)) => {
            request.push(ATYP_IPV4);
            request.extend_from_slice(&ip.octets());
        }
        Ok(std::net::IpAddr::V6(ip)) => {
            request.push(ATYP_IPV6);
            request.extend_from_slice(&ip.octets());
        }
        Err(_) => {
            if host.is_empty() || host.len() > 255 {
                return Err(SocksFailure::InvalidTarget);
            }
            request.push(ATYP_DOMAIN);
            request.push(host.len() as u8);
            request.extend_from_slice(host.as_bytes());
        }
    }
    request.extend_from_slice(&port.to_be_bytes());
    Ok(request)
}

/// Lock `m`, recovering the data from a poisoned lock: every value behind
/// these locks is valid whatever a panicking holder was doing.
fn lock<T>(m: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

impl SocksSlot {
    /// Whether a provider's list may be fetched in the background now: none
    /// is being fetched, and none was started within
    /// [`super::provider::REFRESH_RETRY`]. Marks one as started when it may.
    pub(crate) fn begin_refresh(&self) -> bool {
        let mut last = lock(&self.last_refresh);
        if last.is_some_and(|at| at.elapsed() < super::provider::REFRESH_RETRY) {
            return false;
        }
        if self.refreshing.swap(true, Ordering::SeqCst) {
            return false;
        }
        *last = Some(std::time::Instant::now());
        true
    }

    /// The background fetch is over.
    pub(crate) fn end_refresh(&self) {
        self.refreshing.store(false, Ordering::SeqCst);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pool(hosts: &[&str]) -> SocksPool {
        SocksPool::new(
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
        )
    }

    /// The bytes a proxy reads, and what it answers with.
    async fn exchange(
        auth: Auth,
        answer: &[u8],
        host: &str,
    ) -> (Result<(), SocksFailure>, Vec<u8>) {
        let (mut client, mut server) = tokio::io::duplex(4096);
        let answer = answer.to_vec();
        let serve = tokio::spawn(async move {
            server.write_all(&answer).await.unwrap();
            let mut read = Vec::new();
            let mut buf = [0u8; 1024];
            loop {
                match tokio::time::timeout(
                    std::time::Duration::from_millis(200),
                    server.read(&mut buf),
                )
                .await
                {
                    Ok(Ok(n)) if n > 0 => read.extend_from_slice(&buf[..n]),
                    _ => break,
                }
            }
            read
        });
        let result = connect(&mut client, "p:1080", &auth, host, 443).await;
        drop(client);
        (result, serve.await.unwrap())
    }

    fn creds(u: &str, p: &str) -> SocksCredentials {
        SocksCredentials {
            username: u.into(),
            password: p.into(),
        }
    }

    /// **The target goes as a name, for the proxy to resolve**: a host name
    /// is `ATYP` 3 with its bytes, an address literal its own type.
    #[test]
    fn the_target_is_sent_as_a_name_and_an_address_as_an_address() {
        assert_eq!(
            connect_request("api.example", 443).unwrap(),
            [&[5, 1, 0, 3, 11][..], b"api.example", &[1, 187]].concat()
        );
        // A name this machine could resolve goes as the name all the same.
        assert_eq!(
            connect_request("localhost", 443).unwrap(),
            [&[5, 1, 0, 3, 9][..], b"localhost", &[1, 187]].concat()
        );
        assert_eq!(
            connect_request("192.0.2.1", 80).unwrap(),
            [5, 1, 0, 1, 192, 0, 2, 1, 0, 80]
        );
        let v6 = connect_request("[2001:db8::1]", 443).unwrap();
        assert_eq!(&v6[..4], [5, 1, 0, 4]);
        assert_eq!(v6.len(), 4 + 16 + 2);
        assert_eq!(
            connect_request(&"a".repeat(256), 443),
            Err(SocksFailure::InvalidTarget)
        );
    }

    /// **A proxy without credentials of its own is offered fresh ones beside
    /// no authentication**, and gets them when it prefers them; configured
    /// credentials are the only method offered.
    #[tokio::test]
    async fn fresh_credentials_are_offered_and_given_ones_used_alone() {
        let ok_connect = [5u8, 0, 0, 1, 0, 0, 0, 0, 0, 0];
        // The proxy picks username/password.
        let answer = [&[5u8, 2, 1, 0][..], &ok_connect].concat();
        let (result, read) =
            exchange(Auth::Fresh(creds("aaaa", "bbbb")), &answer, "api.example").await;
        result.unwrap();
        assert_eq!(&read[..4], [5, 2, 0, 2], "both methods offered");
        assert_eq!(
            &read[4..15],
            [&[1u8, 4][..], b"aaaa", &[4], b"bbbb"].concat()
        );
        // The proxy picks no authentication: no credentials are sent.
        let answer = [&[5u8, 0][..], &ok_connect].concat();
        let (result, read) =
            exchange(Auth::Fresh(creds("aaaa", "bbbb")), &answer, "api.example").await;
        result.unwrap();
        assert_eq!(&read[..4], [5, 2, 0, 2]);
        assert_eq!(read[4], 5, "the CONNECT follows the greeting at once");
        // Configured credentials: the only method.
        let answer = [&[5u8, 2, 1, 0][..], &ok_connect].concat();
        let (result, read) = exchange(Auth::Given(creds("me", "pw")), &answer, "api.example").await;
        result.unwrap();
        assert_eq!(&read[..3], [5, 1, 2]);
        // A proxy that picks a method not offered is refused.
        let (result, _) = exchange(Auth::Given(creds("me", "pw")), &[5, 0], "api.example").await;
        assert!(
            matches!(result, Err(SocksFailure::Protocol { .. })),
            "{result:?}"
        );
    }

    /// **Each refusal is typed**: no acceptable method, credentials refused,
    /// the `CONNECT` refused with its code, and an answer that is not SOCKS5.
    #[tokio::test]
    async fn a_proxys_refusals_are_typed() {
        let (result, _) = exchange(Auth::Fresh(creds("a", "b")), &[5, 0xff], "x.example").await;
        assert!(
            matches!(result, Err(SocksFailure::AuthRefused { .. })),
            "{result:?}"
        );
        let (result, _) = exchange(Auth::Given(creds("a", "b")), &[5, 2, 1, 1], "x.example").await;
        assert!(
            matches!(result, Err(SocksFailure::AuthRefused { .. })),
            "{result:?}"
        );
        let (result, _) = exchange(
            Auth::Fresh(creds("a", "b")),
            &[5, 0, 5, 4, 0, 1, 0, 0, 0, 0, 0, 0],
            "x.example",
        )
        .await;
        assert_eq!(
            result,
            Err(SocksFailure::Refused {
                proxy: "p:1080".into(),
                code: 4
            })
        );
        let (result, _) = exchange(Auth::Fresh(creds("a", "b")), &[4, 90], "x.example").await;
        assert!(
            matches!(result, Err(SocksFailure::Protocol { .. })),
            "{result:?}"
        );
    }

    /// **Concurrent groups spread across the pool**: while groups live, a
    /// new one takes a proxy none of them holds; once each proxy is held, the
    /// least held; a group's proxy is released with it.
    #[test]
    fn live_groups_spread_across_the_pool() {
        let slot = SocksSlot::default();
        let pool = pool(&["a", "b", "c"]);
        let groups: Vec<_> = (0..3).map(|_| slot.dialer(&pool).unwrap()).collect();
        assert_eq!(slot.live().len(), 3, "three groups, three proxies");
        assert!(slot.live().values().all(|n| *n == 1));
        let fourth = slot.dialer(&pool).unwrap();
        assert_eq!(slot.live().values().sum::<usize>(), 4);
        drop(groups);
        assert_eq!(
            slot.live().values().sum::<usize>(),
            1,
            "released with their groups"
        );
        drop(fourth);
        assert!(slot.live().is_empty());
        assert!(matches!(
            slot.dialer(&SocksPool::default()).err(),
            Some(AppError::Socks {
                failure: SocksFailure::EmptyPool
            })
        ));
    }

    #[test]
    fn a_random_index_is_in_range_and_reaches_every_value() {
        let mut seen = [false; 5];
        for _ in 0..1000 {
            seen[random_below(5)] = true;
        }
        assert!(seen.iter().all(|s| *s));
        assert_eq!(random_below(1), 0);
    }
}
