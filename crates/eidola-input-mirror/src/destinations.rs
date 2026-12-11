//! Where the proxy may fetch from upstream.
//!
//! Upstream URLs come from requests (`/http/`), from configuration, and from
//! upstream servers themselves: redirects, and a registry's token realm. A
//! server the proxy fetches from must not be able to point it into the
//! network of the machine it runs on (its loopback, a cloud metadata service
//! on a link-local address, private ranges), whose answers a read-write proxy
//! would publish to the mirror. So every upstream request is checked three
//! times: its URL before it is sent, the URL of every redirect before it is
//! followed, and every address a host name resolves to before it is
//! connected to. The last is what a URL check alone cannot cover: a public
//! name may resolve to a private address, and differently from one lookup to
//! the next. Only public unicast addresses pass, plus socket addresses that
//! are explicitly allowed ([`Destinations::allowing`]), such as a local test
//! server.
//!
//! The mirror's own store is configuration, not upstream, and is reached with
//! [`crate::http_client`].

use std::net::{IpAddr, Ipv4Addr, Ipv6Addr, SocketAddr};
use std::sync::Arc;

use anyhow::{Context as _, bail};
use reqwest::dns::{Addrs, Name, Resolve, Resolving};
use reqwest::{Method, RequestBuilder, Url, redirect};
use url::Host;

/// The destinations upstream requests may reach: public addresses, and the
/// socket addresses explicitly allowed. A host name is never allowed to
/// resolve to a non-public address: the resolver cannot see the port the
/// address is for, so an allowance names an address literally.
#[derive(Clone, Debug, Default)]
pub struct Destinations {
    allowed: Arc<[SocketAddr]>,
}

impl Destinations {
    /// Public addresses only.
    pub fn public() -> Self {
        Self::default()
    }

    /// Public addresses, and the non-public `allowed` ones, each only at its
    /// own port and only when a URL names it literally.
    pub fn allowing(allowed: impl IntoIterator<Item = SocketAddr>) -> Self {
        Self {
            allowed: allowed.into_iter().collect(),
        }
    }

    /// Whether `url` may be requested. A URL naming its host by an address
    /// is decided here; one naming it by a name is decided again by the
    /// addresses the name resolves to.
    pub fn check(&self, url: &Url) -> anyhow::Result<()> {
        if !matches!(url.scheme(), "http" | "https") {
            bail!("{url}: not an http(s) URL");
        }
        let ip = match url.host() {
            Some(Host::Domain(_)) => return Ok(()),
            Some(Host::Ipv4(ip)) => IpAddr::V4(ip),
            Some(Host::Ipv6(ip)) => IpAddr::V6(ip),
            None => bail!("{url}: no host"),
        };
        let port = url
            .port_or_known_default()
            .with_context(|| format!("{url}: no port"))?;
        if is_public(ip) || self.allowed.contains(&SocketAddr::new(ip, port)) {
            Ok(())
        } else {
            bail!("{url}: {ip} is not a public address")
        }
    }
}

/// The HTTP client upstream requests are made with: [`crate::http_client`]'s
/// TLS and timeouts, every request and redirect held to [`Destinations`],
/// names resolved only to public addresses, and no proxy (through which the
/// addresses actually connected to could not be checked).
#[derive(Clone)]
pub struct UpstreamClient {
    client: reqwest::Client,
    destinations: Destinations,
}

/// Redirects followed per request, as reqwest's default policy allows.
const MAX_REDIRECTS: usize = 10;

impl UpstreamClient {
    pub fn new(destinations: Destinations) -> anyhow::Result<Self> {
        let hops = destinations.clone();
        let limit = redirect::Policy::limited(MAX_REDIRECTS);
        let client = crate::client_builder()?
            .no_proxy()
            .dns_resolver(PublicResolver)
            .redirect(redirect::Policy::custom(move |attempt| {
                match hops.check(attempt.url()) {
                    Ok(()) => limit.redirect(attempt),
                    Err(error) => attempt.error(error),
                }
            }))
            .build()?;
        Ok(Self {
            client,
            destinations,
        })
    }

    /// A request to `url`, if [`Destinations::check`] allows it.
    pub fn request(&self, method: Method, url: Url) -> anyhow::Result<RequestBuilder> {
        self.destinations.check(&url)?;
        Ok(self.client.request(method, url))
    }

    pub fn get(&self, url: Url) -> anyhow::Result<RequestBuilder> {
        self.request(Method::GET, url)
    }
}

/// The system resolver, keeping only public addresses.
struct PublicResolver;

impl Resolve for PublicResolver {
    fn resolve(&self, name: Name) -> Resolving {
        let host = name.as_str().to_owned();
        Box::pin(async move {
            let public: Vec<SocketAddr> = tokio::net::lookup_host((host.as_str(), 0))
                .await?
                .filter(|addr| is_public(addr.ip()))
                .collect();
            if public.is_empty() {
                return Err(format!("{host} resolves to no public address").into());
            }
            Ok(Box::new(public.into_iter()) as Addrs)
        })
    }
}

/// Whether `ip` is a public unicast address: not unspecified, loopback,
/// private, shared (CGNAT), link-local, unique-local, multicast, broadcast,
/// documentation, benchmarking or otherwise reserved. An IPv6 address that
/// embeds an IPv4 one (mapped, NAT64, 6to4) is judged by that.
pub fn is_public(ip: IpAddr) -> bool {
    match ip {
        IpAddr::V4(ip) => is_public_v4(ip),
        IpAddr::V6(ip) => is_public_v6(ip),
    }
}

fn is_public_v4(ip: Ipv4Addr) -> bool {
    let [a, b, c, _] = ip.octets();
    !(a == 0 // "this network"
        || a == 10
        || (a == 100 && (64..128).contains(&b)) // shared address space
        || a == 127
        || (a == 169 && b == 254)
        || (a == 172 && (16..32).contains(&b))
        || (a == 192 && b == 0 && c == 0) // IETF protocol assignments
        || (a == 192 && b == 0 && c == 2) // documentation
        || (a == 192 && b == 168)
        || (a == 198 && (b == 18 || b == 19)) // benchmarking
        || (a == 198 && b == 51 && c == 100) // documentation
        || (a == 203 && b == 0 && c == 113) // documentation
        || a >= 224) // multicast, reserved, broadcast
}

fn is_public_v6(ip: Ipv6Addr) -> bool {
    let segments = ip.segments();
    let embedded = |high: u16, low: u16| {
        let [a, b] = high.to_be_bytes();
        let [c, d] = low.to_be_bytes();
        Ipv4Addr::new(a, b, c, d)
    };
    if let Some(v4) = ip.to_ipv4_mapped() {
        return is_public_v4(v4);
    }
    match segments {
        // NAT64's well-known prefix.
        [0x64, 0xff9b, 0, 0, 0, 0, high, low] => is_public_v4(embedded(high, low)),
        // 6to4.
        [0x2002, high, low, ..] => is_public_v4(embedded(high, low)),
        // IETF protocol assignments (Teredo among them) and documentation.
        [0x2001, second, ..] if second < 0x200 => false,
        [0x2001, 0xdb8, ..] => false,
        [first, ..] if first & 0xfff0 == 0x3ff0 => false,
        // Global unicast is 2000::/3; everything else (unspecified, loopback,
        // IPv4-compatible, discard, unique-local, link-local, multicast) is
        // not public.
        [first, ..] => first & 0xe000 == 0x2000,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn classifies_addresses() {
        for public in [
            "1.1.1.1",
            "104.16.0.1",
            "100.63.255.255",
            "100.128.0.0",
            "172.15.255.255",
            "172.32.0.0",
            "192.0.1.1",
            "198.17.0.1",
            "223.255.255.255",
            "2606:4700::1111",
            "2a04:4e42::644",
            "::ffff:8.8.8.8",
            "64:ff9b::808:808",
            "2002:808:808::1",
        ] {
            assert!(is_public(public.parse().unwrap()), "{public}");
        }
        for private in [
            "0.0.0.0",
            "0.1.2.3",
            "10.0.0.1",
            "100.64.0.1",
            "100.127.255.255",
            "127.0.0.1",
            "127.1.2.3",
            "169.254.169.254",
            "172.16.0.1",
            "172.31.255.255",
            "192.0.0.8",
            "192.0.2.1",
            "192.168.1.1",
            "198.18.0.1",
            "198.51.100.1",
            "203.0.113.1",
            "224.0.0.1",
            "240.0.0.1",
            "255.255.255.255",
            "::",
            "::1",
            "::127.0.0.1",
            "::ffff:127.0.0.1",
            "::ffff:169.254.169.254",
            "64:ff9b::a00:1",
            "64:ff9b:1::1",
            "100::1",
            "2001::1",
            "2001:db8::1",
            "2002:a00:1::1",
            "3fff::1",
            "fc00::1",
            "fd00:ec2::254",
            "fe80::1",
            "fec0::1",
            "ff02::1",
        ] {
            assert!(!is_public(private.parse().unwrap()), "{private}");
        }
    }

    #[test]
    fn checks_urls() {
        let destinations = Destinations::allowing(["127.0.0.1:8080".parse().unwrap()]);
        let ok = |url: &str| destinations.check(&Url::parse(url).unwrap()).is_ok();
        assert!(ok("https://static.crates.io/crates/serde"));
        assert!(ok("https://1.1.1.1/"));
        assert!(ok("http://[2606:4700::1111]/"));
        // Names pass here and are held to public addresses when resolved.
        assert!(ok("http://localhost/"));
        assert!(ok("http://127.0.0.1:8080/x"));
        assert!(!ok("http://127.0.0.1:8081/x"));
        assert!(!ok("http://127.0.0.1/"));
        assert!(!ok("http://169.254.169.254/latest/meta-data/"));
        assert!(!ok("http://[::1]:8080/"));
        assert!(!ok("http://[::ffff:7f00:1]:8080/"));
        // Other spellings of an address are parsed as one.
        assert!(!ok("http://2130706433/"));
        assert!(!ok("http://0x7f.1/"));
        assert!(!ok("ftp://1.1.1.1/"));
        let public = Destinations::public();
        assert!(
            public
                .check(&Url::parse("http://10.0.0.1/").unwrap())
                .is_err()
        );
    }

    #[tokio::test]
    async fn resolves_names_to_public_addresses_only() {
        let resolve = |host: &str| PublicResolver.resolve(host.parse().unwrap());
        let error = match resolve("localhost").await {
            Ok(addrs) => panic!("localhost resolved to {:?}", addrs.collect::<Vec<_>>()),
            Err(error) => error,
        };
        assert!(error.to_string().contains("no public address"), "{error}");
    }
}
