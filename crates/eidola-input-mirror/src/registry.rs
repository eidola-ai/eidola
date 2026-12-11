//! An anonymous pull client for the upstream registry (Docker Hub's
//! `registry-1.docker.io`), with the distribution spec's bearer-token flow:
//! a `401` names a token service in `WWW-Authenticate`, an anonymous token
//! for the repository's pull scope is fetched from it, and the request is
//! made again with it. Tokens are kept per scope until shortly before they
//! expire. Blob requests are redirected to a CDN; the client follows them and
//! drops the token when the host changes.

use std::collections::HashMap;
use std::time::{Duration, Instant};

use anyhow::{Context as _, bail};
use reqwest::header::{ACCEPT, AUTHORIZATION, HeaderValue, WWW_AUTHENTICATE};
use reqwest::{Method, StatusCode, Url};
use serde::Deserialize;
use tokio::sync::Mutex;

use crate::destinations::UpstreamClient;

/// The manifest media types asked for when the client names none.
pub const MANIFEST_ACCEPT: &str = "application/vnd.oci.image.index.v1+json, \
application/vnd.oci.image.manifest.v1+json, \
application/vnd.docker.distribution.manifest.list.v2+json, \
application/vnd.docker.distribution.manifest.v2+json";

pub struct Registry {
    base: Url,
    client: UpstreamClient,
    tokens: Mutex<HashMap<String, (String, Instant)>>,
}

#[derive(Deserialize)]
struct TokenResponse {
    #[serde(default)]
    token: Option<String>,
    #[serde(default)]
    access_token: Option<String>,
    #[serde(default)]
    expires_in: Option<u64>,
}

impl Registry {
    /// `base` is the registry's URL (`https://registry-1.docker.io`).
    pub fn new(base: Url, client: UpstreamClient) -> Self {
        Self {
            base,
            client,
            tokens: Mutex::new(HashMap::new()),
        }
    }

    /// `GET`s (or `HEAD`s) `/v2/<name>/<kind>/<reference>`.
    pub async fn request(
        &self,
        method: Method,
        name: &str,
        kind: &str,
        reference: &str,
        accept: Option<&HeaderValue>,
    ) -> anyhow::Result<reqwest::Response> {
        let url = self.base.join(&format!("v2/{name}/{kind}/{reference}"))?;
        let scope = format!("repository:{name}:pull");
        let accept = accept
            .cloned()
            .unwrap_or_else(|| HeaderValue::from_static(MANIFEST_ACCEPT));
        let send = |token: Option<String>| -> anyhow::Result<_> {
            let mut request = self
                .client
                .request(method.clone(), url.clone())?
                .header(ACCEPT, accept.clone());
            if let Some(token) = token {
                request = request.header(AUTHORIZATION, format!("Bearer {token}"));
            }
            Ok(request.send())
        };

        let response = send(self.cached_token(&scope).await)?.await?;
        if response.status() != StatusCode::UNAUTHORIZED {
            return Ok(response);
        }
        let challenge = response
            .headers()
            .get(WWW_AUTHENTICATE)
            .and_then(|v| v.to_str().ok())
            .context("401 without a WWW-Authenticate challenge")?
            .to_owned();
        let token = self.fetch_token(&challenge, &scope).await?;
        Ok(send(Some(token))?.await?)
    }

    async fn cached_token(&self, scope: &str) -> Option<String> {
        let tokens = self.tokens.lock().await;
        tokens
            .get(scope)
            .filter(|(_, expiry)| Instant::now() < *expiry)
            .map(|(token, _)| token.clone())
    }

    async fn fetch_token(&self, challenge: &str, scope: &str) -> anyhow::Result<String> {
        let params = parse_bearer_challenge(challenge)
            .with_context(|| format!("unsupported challenge {challenge:?}"))?;
        let realm = params
            .get("realm")
            .context("bearer challenge without a realm")?;
        let mut url = Url::parse(realm)?;
        {
            let mut query = url.query_pairs_mut();
            if let Some(service) = params.get("service") {
                query.append_pair("service", service);
            }
            query.append_pair(
                "scope",
                params.get("scope").map(String::as_str).unwrap_or(scope),
            );
        }
        let response = self.client.get(url)?.send().await?;
        if !response.status().is_success() {
            bail!("token service: {}", response.status());
        }
        let body: TokenResponse = serde_json::from_slice(&response.bytes().await?)?;
        let token = body
            .token
            .or(body.access_token)
            .context("token service returned no token")?;
        // Tokens without a stated lifetime last 60 seconds (distribution
        // token spec); refresh a little early.
        let lifetime = Duration::from_secs(body.expires_in.unwrap_or(60).saturating_sub(10));
        self.tokens
            .lock()
            .await
            .insert(scope.to_owned(), (token.clone(), Instant::now() + lifetime));
        Ok(token)
    }
}

/// The parameters of a `Bearer` challenge (`Bearer realm="…",service="…"`).
pub fn parse_bearer_challenge(challenge: &str) -> Option<HashMap<String, String>> {
    let rest = challenge.trim();
    let (scheme, mut rest) = rest.split_once(' ')?;
    if !scheme.eq_ignore_ascii_case("bearer") {
        return None;
    }
    let mut params = HashMap::new();
    loop {
        rest = rest.trim_start_matches([' ', ',']);
        if rest.is_empty() {
            return Some(params);
        }
        let (key, after) = rest.split_once('=')?;
        let (value, after) = if let Some(quoted) = after.strip_prefix('"') {
            let mut value = String::new();
            let mut chars = quoted.char_indices();
            let end = loop {
                match chars.next()? {
                    (i, '"') => break i,
                    (_, '\\') => value.push(chars.next()?.1),
                    (_, c) => value.push(c),
                }
            };
            (value, &quoted[end + 1..])
        } else {
            let end = after.find(',').unwrap_or(after.len());
            (after[..end].trim().to_owned(), &after[end..])
        };
        params.insert(key.trim().to_ascii_lowercase(), value);
        rest = after;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_docker_hub_challenge() {
        let params = parse_bearer_challenge(
            r#"Bearer realm="https://auth.docker.io/token",service="registry.docker.io",scope="repository:stagex/pallet-rust:pull,push""#,
        )
        .unwrap();
        assert_eq!(params["realm"], "https://auth.docker.io/token");
        assert_eq!(params["service"], "registry.docker.io");
        assert_eq!(params["scope"], "repository:stagex/pallet-rust:pull,push");
        assert!(parse_bearer_challenge(r#"Basic realm="x""#).is_none());
    }
}
