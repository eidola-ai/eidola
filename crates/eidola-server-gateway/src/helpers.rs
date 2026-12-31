//! Configuration parsing.

/// Validate `ACCOUNTS_BASE_URL`: an absolute `https` origin, or `http` only
/// to a loopback host (local development), with no query or fragment.
/// Returned without a trailing slash.
pub fn parse_accounts_base_url(raw: &str) -> Result<String, String> {
    let url = reqwest::Url::parse(raw.trim()).map_err(|_| "not an absolute URL".to_string())?;
    let host = url.host_str().ok_or_else(|| "names no host".to_string())?;
    let loopback = host.eq_ignore_ascii_case("localhost")
        || host
            .trim_start_matches('[')
            .trim_end_matches(']')
            .parse::<std::net::IpAddr>()
            .is_ok_and(|ip| ip.is_loopback());
    match url.scheme() {
        "https" => {}
        "http" if loopback => {}
        "http" => return Err("must be https (http only for a loopback host)".into()),
        _ => return Err("must be an https URL".into()),
    }
    if !url.username().is_empty() || url.password().is_some() {
        return Err("must not carry credentials".into());
    }
    if url.query().is_some() || url.fragment().is_some() {
        return Err("must not carry a query or fragment".into());
    }
    Ok(url.as_str().trim_end_matches('/').to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn accounts_base_url_is_https_or_loopback_http() {
        for (raw, expected) in [
            ("https://accounts.eidola.ai", "https://accounts.eidola.ai"),
            ("https://accounts.eidola.ai/", "https://accounts.eidola.ai"),
            (
                "https://example.com/billing/",
                "https://example.com/billing",
            ),
            ("http://localhost:8081", "http://localhost:8081"),
            ("http://127.0.0.1:8081/", "http://127.0.0.1:8081"),
            ("http://[::1]:8081", "http://[::1]:8081"),
        ] {
            assert_eq!(
                parse_accounts_base_url(raw).as_deref(),
                Ok(expected),
                "{raw}"
            );
        }
        for raw in [
            "http://accounts.eidola.ai",
            "http://10.0.0.1:8081",
            "ftp://accounts.eidola.ai",
            "accounts.eidola.ai",
            "https://user:pw@accounts.eidola.ai",
            "https://accounts.eidola.ai/?x=1",
            "https://accounts.eidola.ai/#f",
        ] {
            assert!(
                parse_accounts_base_url(raw).is_err(),
                "{raw} should be refused"
            );
        }
    }
}
