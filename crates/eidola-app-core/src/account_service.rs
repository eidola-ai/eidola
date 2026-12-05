//! An Eidola backend's account service: the account, its terms acceptance,
//! prices, checkout, subscription, billing portal and balance, and the debit
//! half of a credential issuance. It is served apart from the attested
//! gateway, at the origin the gateway names (`GET /v1/accounts`), which the
//! core asks for once per backend and configuration and keeps for the life
//! of the process, forgetting it when a request to it fails
//! ([`AccountServiceOrigins`]).
//!
//! **Reached over the backend's own route, with ordinary TLS**
//! (`transport::account_service_client`): the same dialer the backend's
//! transport resolves to (a Tor circuit or SOCKS isolation group of its own
//! per client, never a connection shared with anything else), its
//! certificate checked against the platform's roots rather than attested.
//! Only `https` origins are used, except plain `http` to this machine for a
//! development stack ([`AccountServiceOrigin::parse`]).
//!
//! **Nothing here can carry a spend, and nothing else can carry an
//! account's credentials.** A request names one of the fixed [`Endpoint`]s
//! and carries no body or one of the [`AccountBody`] types below, so no
//! anonymous credential can be handed to the account service; and the
//! `Authorization: Basic` an account signs with is written only here, so no
//! client to the gateway carries it.

use std::collections::HashMap;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use http::header::{AUTHORIZATION, HeaderValue};
use http::{Method, StatusCode};

use crate::error::AppError;
use crate::transport::{Client, RequestBuilder};

/// The origin an account service is reached at: `https`, or `http` to a
/// loopback host; no credentials, query or fragment; without a trailing `/`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct AccountServiceOrigin(String);

impl AccountServiceOrigin {
    /// `raw`, as the gateway named it, if it is an origin this client will
    /// send an account's requests to.
    pub(crate) fn parse(raw: &str) -> Result<Self, AppError> {
        let refuse = |why: &str| AppError::Network {
            message: format!(
                "the Eidola service named an account service this app will not use ({why})"
            ),
        };
        let url = url::Url::parse(raw.trim()).map_err(|_| refuse("not a URL"))?;
        let host = url.host().ok_or_else(|| refuse("no host"))?;
        match url.scheme() {
            "https" => {}
            "http" if host_is_loopback(&host) => {}
            "http" => return Err(refuse("not https")),
            _ => return Err(refuse("not https")),
        }
        if !url.username().is_empty() || url.password().is_some() {
            return Err(refuse("it carries credentials"));
        }
        if url.query().is_some() || url.fragment().is_some() {
            return Err(refuse("it carries a query or fragment"));
        }
        Ok(AccountServiceOrigin(
            url.as_str().trim_end_matches('/').to_string(),
        ))
    }

    pub(crate) fn as_str(&self) -> &str {
        &self.0
    }
}

/// This machine: `localhost` and the loopback addresses.
fn host_is_loopback(host: &url::Host<&str>) -> bool {
    match host {
        url::Host::Domain(name) => name.trim_end_matches('.').eq_ignore_ascii_case("localhost"),
        url::Host::Ipv4(ip) => ip.is_loopback(),
        url::Host::Ipv6(ip) => ip.is_loopback(),
    }
}

/// The account service origin each backend's gateway named, by the backend
/// and the configuration it was asked under: a changed URL, trust bundle or
/// transport asks again.
#[derive(Default)]
pub(crate) struct AccountServiceOrigins(Mutex<HashMap<String, AccountServiceOrigin>>);

impl AccountServiceOrigins {
    pub(crate) fn get(&self, key: &str) -> Option<AccountServiceOrigin> {
        self.lock().get(key).cloned()
    }

    pub(crate) fn put(&self, key: String, origin: AccountServiceOrigin) {
        self.lock().insert(key, origin);
    }

    pub(crate) fn forget(&self, key: &str) {
        self.lock().remove(key);
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, HashMap<String, AccountServiceOrigin>> {
        self.0.lock().unwrap_or_else(|e| e.into_inner())
    }
}

/// Every request the account service is sent.
#[derive(Clone, Copy, Debug)]
pub(crate) enum Endpoint {
    /// `GET /v1/account`.
    Account,
    /// `POST /v1/account`.
    CreateAccount,
    /// `GET /v1/terms`.
    Terms,
    /// `POST /v1/account/terms`.
    AcceptTerms,
    /// `GET /v1/prices`.
    Prices,
    /// `POST /v1/account/checkout`.
    Checkout,
    /// `GET /v1/account/subscription`.
    Subscription,
    /// `POST /v1/account/portal`.
    Portal,
    /// `GET /v1/account/balances`.
    Balances,
    /// `POST /v1/account/credentials`.
    AuthorizeIssuance,
}

impl Endpoint {
    fn method_and_path(self) -> (Method, &'static str) {
        match self {
            Endpoint::Account => (Method::GET, "/v1/account"),
            Endpoint::CreateAccount => (Method::POST, "/v1/account"),
            Endpoint::Terms => (Method::GET, "/v1/terms"),
            Endpoint::AcceptTerms => (Method::POST, "/v1/account/terms"),
            Endpoint::Prices => (Method::GET, "/v1/prices"),
            Endpoint::Checkout => (Method::POST, "/v1/account/checkout"),
            Endpoint::Subscription => (Method::GET, "/v1/account/subscription"),
            Endpoint::Portal => (Method::POST, "/v1/account/portal"),
            Endpoint::Balances => (Method::GET, "/v1/account/balances"),
            Endpoint::AuthorizeIssuance => (Method::POST, "/v1/account/credentials"),
        }
    }
}

/// An account's credentials, as a request to its account service is signed
/// with.
#[derive(Clone, Copy)]
pub(crate) struct Basic<'a> {
    id: &'a str,
    secret: &'a str,
}

impl<'a> Basic<'a> {
    pub(crate) fn new(id: &'a str, secret: &'a str) -> Self {
        Basic { id, secret }
    }

    fn header(self) -> HeaderValue {
        use base64::Engine as _;
        let encoded = base64::engine::general_purpose::STANDARD
            .encode(format!("{}:{}", self.id, self.secret));
        let mut value = HeaderValue::try_from(format!("Basic {encoded}"))
            .unwrap_or_else(|_| HeaderValue::from_static("Basic"));
        value.set_sensitive(true);
        value
    }
}

mod sealed {
    pub trait Sealed {}
}

/// A body the account service may be sent: only the types below.
pub(crate) trait AccountBody: serde::Serialize + sealed::Sealed {}

/// `POST /v1/account/terms`: one presented document.
#[derive(serde::Serialize)]
pub(crate) struct TermsSubmission<'a> {
    pub document: &'a str,
    pub sha256: &'a str,
}

/// `POST /v1/account/checkout`.
#[derive(serde::Serialize)]
pub(crate) struct CheckoutRequest<'a> {
    pub price_id: &'a str,
}

/// `POST /v1/account/credentials`: an issuance the account is asked to pay
/// for. Its `issuance_request` is the blinded request alone.
#[derive(serde::Serialize)]
pub(crate) struct IssuanceAuthorizationRequest<'a> {
    pub issuance_request: String,
    pub credits: i64,
    pub idempotency_key: String,
    pub issuer_key_id: &'a str,
}

impl sealed::Sealed for TermsSubmission<'_> {}
impl sealed::Sealed for CheckoutRequest<'_> {}
impl sealed::Sealed for IssuanceAuthorizationRequest<'_> {}
impl AccountBody for TermsSubmission<'_> {}
impl AccountBody for CheckoutRequest<'_> {}
impl AccountBody for IssuanceAuthorizationRequest<'_> {}

/// A client to one backend's account service, built for one operation.
pub(crate) struct AccountService {
    client: Client,
    origin: AccountServiceOrigin,
    origins: Arc<AccountServiceOrigins>,
    key: String,
}

impl AccountService {
    /// `client` to `origin`, which `origins` holds under `key`.
    pub(crate) fn new(
        client: Client,
        origin: AccountServiceOrigin,
        origins: Arc<AccountServiceOrigins>,
        key: String,
    ) -> Self {
        AccountService {
            client,
            origin,
            origins,
            key,
        }
    }

    /// A request to `endpoint`, signed with `auth` when given.
    pub(crate) fn request(
        &self,
        endpoint: Endpoint,
        auth: Option<Basic<'_>>,
    ) -> AccountRequest<'_> {
        let (method, path) = endpoint.method_and_path();
        let url = format!("{}{path}", self.origin.as_str());
        let mut builder = match method {
            Method::POST => self.client.post(url),
            _ => self.client.get(url),
        };
        if let Some(auth) = auth {
            builder = builder.header(AUTHORIZATION, auth.header());
        }
        AccountRequest {
            service: self,
            builder,
        }
    }
}

/// One request to the account service.
pub(crate) struct AccountRequest<'s> {
    service: &'s AccountService,
    builder: RequestBuilder,
}

impl AccountRequest<'_> {
    pub(crate) fn json<B: AccountBody>(self, body: &B) -> Self {
        AccountRequest {
            service: self.service,
            builder: self.builder.json(body),
        }
    }

    pub(crate) fn timeout(self, timeout: Duration) -> Self {
        AccountRequest {
            service: self.service,
            builder: self.builder.timeout(timeout),
        }
    }

    /// Send it and read the answer (bounded as it arrives). A request that
    /// failed, or that the origin answered as no account service would (not
    /// found, a server error), forgets the origin, so the next is sent where
    /// the gateway names then.
    pub(crate) async fn send(self) -> Result<(StatusCode, String), AppError> {
        let service = self.service;
        let answer = match self.builder.send().await {
            Ok(response) => {
                crate::peer_read::read_api_answer(response, "the account service's answer").await
            }
            Err(e) => Err(AppError::from_request(e)),
        };
        let failed = match &answer {
            Ok((status, _)) => *status == StatusCode::NOT_FOUND || status.is_server_error(),
            Err(_) => true,
        };
        if failed {
            service.origins.forget(&service.key);
        }
        answer
    }
}

/// Where a checkout or billing-portal link may send the reader: Stripe's
/// hosted pages only. Returns the link as the browser is to be given it.
pub(crate) fn payment_page(url: &str) -> Result<String, AppError> {
    const HOSTS: [&str; 2] = ["checkout.stripe.com", "billing.stripe.com"];
    let refused = || AppError::Network {
        message: "the account service returned a payment link that is not one of Stripe's \
                  hosted pages; it was not opened"
            .into(),
    };
    let parsed = url::Url::parse(url).map_err(|_| refused())?;
    let allowed = parsed.scheme() == "https"
        && parsed.port().is_none()
        && parsed.username().is_empty()
        && parsed.password().is_none()
        && matches!(parsed.host(), Some(url::Host::Domain(host)) if HOSTS.contains(&host));
    if allowed {
        Ok(parsed.into())
    } else {
        Err(refused())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_account_service_is_https_or_this_machine() {
        for ok in [
            "https://accounts.eidola.ai",
            "https://accounts.eidola.ai/",
            "https://accounts.eidola.ai:8443",
            "https://example.com/prefix/",
            "http://127.0.0.1:8080",
            "http://localhost:8080/",
            "http://[::1]:9",
        ] {
            assert!(AccountServiceOrigin::parse(ok).is_ok(), "{ok}");
        }
        assert_eq!(
            AccountServiceOrigin::parse("https://accounts.eidola.ai/")
                .unwrap()
                .as_str(),
            "https://accounts.eidola.ai"
        );
        assert_eq!(
            AccountServiceOrigin::parse("https://example.com/prefix/")
                .unwrap()
                .as_str(),
            "https://example.com/prefix"
        );
        for refused in [
            "http://accounts.eidola.ai",
            "http://10.0.2.2:8080",
            "http://192.168.1.2",
            "http://localhost.example",
            "ftp://accounts.eidola.ai",
            "https://user:pass@accounts.eidola.ai",
            "https://accounts.eidola.ai/?x=1",
            "https://accounts.eidola.ai/#x",
            "accounts.eidola.ai",
            "",
        ] {
            assert!(AccountServiceOrigin::parse(refused).is_err(), "{refused}");
        }
    }

    #[test]
    fn only_stripes_hosted_pages_are_opened() {
        for ok in [
            "https://checkout.stripe.com/c/pay/cs_test_a1#fid=x",
            "https://billing.stripe.com/p/session/test_123",
        ] {
            assert!(payment_page(ok).is_ok(), "{ok}");
        }
        for refused in [
            "http://checkout.stripe.com/c/pay/cs_test",
            "https://checkout.stripe.com:444/c/pay",
            "https://evil.example/c/pay",
            "https://checkout.stripe.com.evil.example/",
            "https://stripe.com/",
            "https://user@checkout.stripe.com/",
            "https://evil.example\\@checkout.stripe.com/",
            "javascript:alert(1)",
            "not a url",
        ] {
            assert!(payment_page(refused).is_err(), "{refused}");
        }
    }
}
