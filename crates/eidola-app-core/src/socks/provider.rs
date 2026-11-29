//! What a VPN provider publishes about its SOCKS proxies: Mullvad's server
//! list, and the addresses of the proxy on the server a VPN is connected to,
//! which the pool never holds.
//!
//! **Mullvad** publishes every WireGuard server as JSON
//! ([`MULLVAD_RELAYS_URL`]); an active server's `socks_name` and
//! `socks_port` are its proxy, reachable from inside any of Mullvad's
//! tunnels. The list is fetched by the plain client over the web's PKI: its
//! authenticity rests on Mullvad's certificate, and nothing else is checked.
//!
//! **IVPN** publishes its servers too, but no SOCKS proxy in that list: its
//! documented rule names a server's proxy `socks5.<server hostname>`, and not
//! every such name exists, so IVPN's proxies are entered by hand.
//!
//! **The connected server's proxy is never in the pool**: its exit is the
//! address every other connection through the tunnel leaves from, so it
//! would put Eidola's requests beside everything else this machine sends.
//! Mullvad's is `10.64.0.1`, IVPN's `10.1.0.1` (`socks5.gw.ivpn.net`),
//! compared as addresses, so no other spelling of either gets past it.

use std::net::{Ipv4Addr, Ipv6Addr};

use super::{SocksEndpoint, SocksProvider};
use crate::error::AppError;

/// Where Mullvad publishes its WireGuard servers.
pub const MULLVAD_RELAYS_URL: &str = "https://api.mullvad.net/www/relays/wireguard/";

/// How old a provider's list may get before it is fetched again: servers come
/// and go over days, not hours, and each fetch is a request to the provider
/// this machine makes on its own.
pub const REFRESH_INTERVAL: std::time::Duration = std::time::Duration::from_secs(24 * 60 * 60);

/// How long after a fetch that failed (the VPN off, the provider down) the
/// next is tried: soon enough that a list goes stale by hours at most, rarely
/// enough that a machine offline asks once an hour, not once a request.
pub const REFRESH_RETRY: std::time::Duration = std::time::Duration::from_secs(60 * 60);

/// The largest list a provider's answer may be: Mullvad's was about 300 KB
/// with some 560 servers.
pub(crate) const MAX_LIST_BYTES: usize = 8 << 20;

/// The addresses of the proxy on a provider's servers that answers at the
/// server a tunnel is connected to: never in the pool, whoever adds them.
const CONNECTED_SERVER_ADDRESSES: &[Ipv4Addr] =
    &[Ipv4Addr::new(10, 64, 0, 1), Ipv4Addr::new(10, 1, 0, 1)];

/// The names a provider gives that proxy.
const CONNECTED_SERVER_NAMES: &[&str] = &["socks5.gw.ivpn.net"];

/// Refuse the proxy of the server a VPN is connected to, by any spelling the
/// dialer would reach it by.
pub(crate) fn check_not_connected_server(endpoint: &SocksEndpoint) -> Result<(), AppError> {
    if is_connected_server(&endpoint.host) {
        return Err(AppError::Config {
            message: format!(
                "{endpoint} is the proxy of the VPN server you are connected to, whose exit \
                 is the address everything else you send leaves from; add the proxies of other \
                 servers instead"
            ),
        });
    }
    Ok(())
}

/// Whether `host` reaches a connected server's proxy. An address is compared
/// as the address it is, not as text: an IPv4-mapped or IPv4-compatible IPv6
/// address as its IPv4 address, and every numeric form the system's resolver
/// reads as IPv4 ([`inet_aton`]: `10.64.1`, `0xa400001`, `012.0100.0.1`).
/// A name is compared without case or a trailing dot. A name that merely
/// resolves to such an address is not caught here.
fn is_connected_server(host: &str) -> bool {
    let host = host
        .trim_start_matches('[')
        .trim_end_matches(']')
        .trim_end_matches('.');
    let address = match host.parse::<Ipv6Addr>() {
        Ok(v6) => v6.to_ipv4(),
        Err(_) => inet_aton(host),
    };
    match address {
        Some(v4) => CONNECTED_SERVER_ADDRESSES.contains(&v4),
        None => CONNECTED_SERVER_NAMES
            .iter()
            .any(|name| name.eq_ignore_ascii_case(host)),
    }
}

/// `host` as the IPv4 address the C library's `inet_aton` (and with it
/// `getaddrinfo`, which the direct dialer resolves a proxy's host through)
/// reads it as: one to four parts separated by dots, each decimal, octal
/// (a leading `0`) or hexadecimal (`0x`), the last filling the bytes the
/// others leave. `None` for a name.
fn inet_aton(host: &str) -> Option<Ipv4Addr> {
    let parts: Vec<&str> = host.split('.').collect();
    if parts.len() > 4 {
        return None;
    }
    let mut values = Vec::with_capacity(parts.len());
    for part in &parts {
        let lower = part.to_ascii_lowercase();
        let (digits, radix) = match lower.strip_prefix("0x") {
            Some(hex) => (hex.to_string(), 16),
            None if lower.len() > 1 && lower.starts_with('0') => (lower[1..].to_string(), 8),
            None => (lower, 10),
        };
        if digits.is_empty() || !digits.chars().all(|c| c.is_digit(radix)) {
            return None;
        }
        values.push(u32::from_str_radix(&digits, radix).ok()?);
    }
    let (last, leading) = values.split_last()?;
    if leading.iter().any(|v| *v > 0xff) {
        return None;
    }
    let room = 8 * (4 - leading.len() as u32);
    if room < 32 && *last >> room != 0 {
        return None;
    }
    let mut address = *last;
    for (i, v) in leading.iter().enumerate() {
        address |= v << (24 - 8 * i as u32);
    }
    Some(Ipv4Addr::from(address))
}

/// The URL a provider's list is fetched from.
pub(crate) fn list_url(provider: SocksProvider) -> &'static str {
    match provider {
        SocksProvider::Mullvad => MULLVAD_RELAYS_URL,
    }
}

/// The proxies a provider's list names, in `countries` (all, when empty).
pub(crate) fn parse(
    provider: SocksProvider,
    body: &[u8],
    countries: &[String],
) -> Result<Vec<SocksEndpoint>, AppError> {
    match provider {
        SocksProvider::Mullvad => parse_mullvad(body, countries),
    }
}

#[derive(serde::Deserialize)]
struct MullvadRelay {
    #[serde(default)]
    active: bool,
    #[serde(default)]
    country_code: String,
    socks_name: Option<String>,
    socks_port: Option<u16>,
}

/// Every active relay's proxy, in `countries`, without the connected
/// server's; refused when that leaves none, so a list that says nothing
/// useful never empties the pool.
fn parse_mullvad(body: &[u8], countries: &[String]) -> Result<Vec<SocksEndpoint>, AppError> {
    let relays: Vec<MullvadRelay> =
        serde_json::from_slice(body).map_err(|e| AppError::Network {
            message: format!("Mullvad's server list did not parse: {e}"),
        })?;
    let mut proxies: Vec<SocksEndpoint> = relays
        .into_iter()
        .filter(|r| r.active)
        .filter(|r| {
            countries.is_empty() || countries.contains(&r.country_code.to_ascii_lowercase())
        })
        .filter_map(|r| {
            let name = r.socks_name?.trim().to_ascii_lowercase();
            let port = r.socks_port.filter(|p| *p != 0)?;
            SocksEndpoint::parse(&format!("{name}:{port}")).ok()
        })
        .filter(|e| check_not_connected_server(e).is_ok())
        .collect();
    proxies.sort();
    proxies.dedup();
    if proxies.is_empty() {
        return Err(AppError::NotConfigured {
            message: if countries.is_empty() {
                "Mullvad's server list names no active SOCKS proxies".into()
            } else {
                format!(
                    "Mullvad's server list names no active SOCKS proxies in {}",
                    countries.join(", ")
                )
            },
        });
    }
    Ok(proxies)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mullvad's list as it is shaped: an array of relays, each with its
    /// country, whether it is active, and its proxy's name and port, among
    /// fields this does not read.
    const FIXTURE: &str = r#"[
      {"hostname": "se-sto-wg-001", "country_code": "se", "country_name": "Sweden",
       "city_code": "sto", "city_name": "Stockholm", "fqdn": "se-sto-wg-001.relays.mullvad.net",
       "active": true, "owned": true, "provider": "31173", "ipv4_addr_in": "192.0.2.10",
       "ipv6_addr_in": "2001:db8::10", "network_port_speed": 10, "stboot": true,
       "type": "wireguard", "status_messages": [], "pubkey": "AAAA", "multihop_port": 3001,
       "socks_name": "se-sto-wg-socks5-001.relays.mullvad.net", "socks_port": 1080, "daita": true},
      {"hostname": "se-sto-wg-002", "country_code": "se", "active": false,
       "socks_name": "se-sto-wg-socks5-002.relays.mullvad.net", "socks_port": 1080},
      {"hostname": "nl-ams-wg-001", "country_code": "nl", "active": true,
       "socks_name": "NL-AMS-WG-SOCKS5-001.relays.mullvad.net", "socks_port": 1080},
      {"hostname": "us-nyc-wg-001", "country_code": "us", "active": true,
       "socks_name": "us-nyc-wg-socks5-001.relays.mullvad.net", "socks_port": 1080},
      {"hostname": "de-fra-wg-001", "country_code": "de", "active": true},
      {"hostname": "gw", "country_code": "se", "active": true,
       "socks_name": "10.64.0.1", "socks_port": 1080}
    ]"#;

    fn names(proxies: &[SocksEndpoint]) -> Vec<String> {
        proxies.iter().map(ToString::to_string).collect()
    }

    /// **Every active relay's proxy, and nothing else**: an inactive relay,
    /// one with no proxy, and the connected server's own proxy are left out;
    /// names are lower-case, the list sorted.
    #[test]
    fn mullvads_list_gives_every_active_relays_proxy() {
        let proxies = parse(SocksProvider::Mullvad, FIXTURE.as_bytes(), &[]).unwrap();
        assert_eq!(
            names(&proxies),
            [
                "nl-ams-wg-socks5-001.relays.mullvad.net:1080",
                "se-sto-wg-socks5-001.relays.mullvad.net:1080",
                "us-nyc-wg-socks5-001.relays.mullvad.net:1080",
            ]
        );
    }

    #[test]
    fn mullvads_list_is_filtered_by_country() {
        let proxies = parse(
            SocksProvider::Mullvad,
            FIXTURE.as_bytes(),
            &["se".into(), "nl".into()],
        )
        .unwrap();
        assert_eq!(
            names(&proxies),
            [
                "nl-ams-wg-socks5-001.relays.mullvad.net:1080",
                "se-sto-wg-socks5-001.relays.mullvad.net:1080",
            ]
        );
        assert!(
            parse(SocksProvider::Mullvad, FIXTURE.as_bytes(), &["de".into()]).is_err(),
            "a filter that leaves nothing is refused, never an empty pool"
        );
        assert!(parse(SocksProvider::Mullvad, b"{\"not\": \"a list\"}", &[]).is_err());
    }

    /// **The connected server's proxy is never in the pool**, by any of the
    /// spellings a provider documents, and by every other spelling the
    /// dialer would reach the same address by: an IPv4-mapped or -compatible
    /// IPv6 address, the C library's short and numeric forms, a name's case
    /// and trailing dot.
    #[test]
    fn the_connected_servers_proxy_is_refused() {
        for host in [
            "10.64.0.1:1080",
            "10.1.0.1:1080",
            "socks5.gw.ivpn.net:1080",
            "SOCKS5.GW.IVPN.NET.:1080",
            "10.64.0.1.:1080",
            "[::ffff:10.64.0.1]:1080",
            "[::ffff:10.1.0.1]:1080",
            "[::FFFF:A40:1]:1080",
            "[0:0:0:0:0:ffff:0a01:0001]:1080",
            "[::10.64.0.1]:1080",
            "10.64.1:1080",
            "10.4194305:1080",
            "171966465:1080",
            "167837697:1080",
            "0xa400001:1080",
            "0XA.0X40.0.1:1080",
            "012.0100.0.01:1080",
            "012.1.0.1:1080",
        ] {
            let endpoint = SocksEndpoint::parse(host).unwrap();
            assert!(check_not_connected_server(&endpoint).is_err(), "{host}");
        }
        for host in [
            "socks5.nl1.wg.ivpn.net:1080",
            "10.64.0.2:1080",
            "[::ffff:10.64.0.2]:1080",
            "10.64.2:1080",
            "10.64.0.1.example:1080",
            "0x.64.0.1:1080",
            "10.64.0.1.2:1080",
            "10.64.0.256:1080",
            "09.64.0.1:1080",
        ] {
            let endpoint = SocksEndpoint::parse(host).unwrap();
            assert!(check_not_connected_server(&endpoint).is_ok(), "{host}");
        }
    }

    /// The C library's reading of a numeric host, part by part.
    #[test]
    fn a_numeric_host_reads_as_the_c_library_reads_it() {
        let v4 = |s: &str| inet_aton(s).map(|a| a.to_string());
        assert_eq!(v4("10.64.0.1").as_deref(), Some("10.64.0.1"));
        assert_eq!(v4("10.64.1").as_deref(), Some("10.64.0.1"));
        assert_eq!(v4("10.4194305").as_deref(), Some("10.64.0.1"));
        assert_eq!(v4("167837697").as_deref(), Some("10.1.0.1"));
        assert_eq!(v4("0xa400001").as_deref(), Some("10.64.0.1"));
        assert_eq!(v4("012.0100.0.01").as_deref(), Some("10.64.0.1"));
        assert_eq!(v4("0").as_deref(), Some("0.0.0.0"));
        for name in [
            "",
            "socks5.gw.ivpn.net",
            "1.2.3.4.5",
            "1.256.0.1",
            "1.2.65536",
            "08",
            "+1.2.3.4",
            "0x",
            "1..2",
        ] {
            assert_eq!(v4(name), None, "{name}");
        }
    }
}
