//! The client half of the paid path, without a wallet: accounts, issuance
//! through the account service and the gateway, spends, the streamed answer,
//! refunds and recovery, built on the same contract code the app uses
//! (`anonymous-credits`, `eidola_common`'s pricing, credential and stream
//! shapes). Credentials live only in memory for the run.

use std::time::{Duration, Instant};

use anonymous_credits::OsRng;
use anonymous_credits::p384::{
    CreditToken, IssuanceRequest, IssuanceResponse, Params, PreIssuance, PreRefund, PublicKey,
    Refund, SpendProof, credit_to_scalar, scalar_to_credit,
};
use base64::Engine;
use base64::engine::general_purpose::URL_SAFE_NO_PAD;
use eidola_common::pricing::{Prompt, PromptTier, TokenPricing, TokenRates};
use eidola_common::spend_credentials::{ACT_L, credentials_member};
use eidola_common::stream_shape::{StreamEvent, StreamReader};
use rand_core::Rng;
use sha2::{Digest, Sha256};

use crate::stack::Error;

/// The longest any call but a chat waits for its whole answer.
const CALL_LIMIT: Duration = Duration::from_secs(60);

const ACT_TOKEN_TYPE: u16 = 0xE5AD;
const ISSUER_NAME: &str = "eidola";
const ORIGIN_INFO: &str = "inference";

/// The SHA-256 of the one token challenge every spend presents.
fn challenge_digest() -> [u8; 32] {
    let mut buf = Vec::new();
    buf.extend_from_slice(&ACT_TOKEN_TYPE.to_be_bytes());
    buf.extend_from_slice(&(ISSUER_NAME.len() as u16).to_be_bytes());
    buf.extend_from_slice(ISSUER_NAME.as_bytes());
    buf.push(0);
    buf.extend_from_slice(&(ORIGIN_INFO.len() as u16).to_be_bytes());
    buf.extend_from_slice(ORIGIN_INFO.as_bytes());
    buf.push(0);
    Sha256::digest(&buf).into()
}

/// The current issuer key, with its parameters derived once.
pub struct IssuerKey {
    pub id: String,
    pub id_bytes: Vec<u8>,
    pub public_key: PublicKey,
    pub params: Params,
}

/// One model's prices, as a hold reads them.
#[derive(Clone, Copy, Debug)]
pub struct ModelPrice {
    per_request: Option<u128>,
    rates: Option<TokenPricing>,
    context_length: u64,
}

impl ModelPrice {
    /// The hold of a request with `messages` and `max_completion_tokens`, by
    /// the shared contract's functions: exactly what the gateway recomputes.
    pub fn hold(&self, messages: &[serde_json::Value], max_completion_tokens: u32) -> Option<u128> {
        if let Some(flat) = self.per_request {
            return Some(eidola_common::pricing::request_hold(flat));
        }
        let prompt = Prompt::counted(
            eidola_common::prompt_charge(messages, None).chargeable_prompt_tokens(),
            self.context_length,
        );
        self.rates?.hold(prompt, u64::from(max_completion_tokens))
    }
}

/// A credential held for one spend.
pub struct Credential {
    pub token: CreditToken,
    pub credits: u128,
}

/// Clients of one stack's gateway and account service.
#[derive(Clone)]
pub struct Endpoints {
    pub gateway: String,
    pub accounts: String,
    pub http: reqwest::Client,
}

/// An account and its secret.
pub struct Account {
    pub id: String,
    secret: String,
}

impl Account {
    pub fn new(id: String, secret: String) -> Self {
        Self { id, secret }
    }
}

/// What one HTTP exchange came to, for the counts.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Outcome {
    Status(u16),
    /// No answer: the connection failed or the client's own deadline passed.
    Transport,
}

impl std::fmt::Display for Outcome {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Outcome::Status(s) => write!(f, "{s}"),
            Outcome::Transport => f.write_str("no answer"),
        }
    }
}

fn b64(bytes: &[u8]) -> String {
    URL_SAFE_NO_PAD.encode(bytes)
}

fn unb64(text: &str) -> Result<Vec<u8>, Error> {
    Ok(URL_SAFE_NO_PAD.decode(text)?)
}

fn rate(price: &serde_json::Value) -> Option<u64> {
    let value = u128::from(price["value"].as_u64()?);
    let scale = u128::from(price["scale_factor"].as_u64()?);
    let scaled = value * u128::from(eidola_common::pricing::RATE_SCALE);
    (scale != 0 && scaled.is_multiple_of(scale))
        .then(|| u64::try_from(scaled / scale).ok())
        .flatten()
}

fn rates(p: &serde_json::Value) -> Option<TokenRates> {
    Some(TokenRates {
        prompt: rate(&p["per_prompt_token"])?,
        cached_prompt: match p.get("per_cached_prompt_token") {
            Some(v) if !v.is_null() => Some(rate(v)?),
            _ => None,
        },
        completion: rate(&p["per_completion_token"])?,
    })
}

impl Endpoints {
    pub fn new(gateway: &str, accounts: &str) -> Self {
        crate::install_crypto();
        Self {
            gateway: gateway.to_string(),
            accounts: accounts.to_string(),
            // Every call is bounded: a chat by its own limit, the rest by
            // this, so a server held by its database never holds the run.
            http: reqwest::Client::builder()
                .pool_max_idle_per_host(256)
                .timeout(CALL_LIMIT)
                .build()
                .expect("an HTTP client"),
        }
    }

    /// The model the gateway serves under `tag`, and its prices.
    pub async fn model(&self, tag: &str) -> Result<ModelPrice, Error> {
        let listed: serde_json::Value = self
            .http
            .get(format!("{}/v1/models", self.gateway))
            .send()
            .await?
            .error_for_status()?
            .json()
            .await?;
        let model = listed["data"]
            .as_array()
            .into_iter()
            .flatten()
            .find(|m| {
                m["tags"]
                    .as_array()
                    .is_some_and(|t| t.iter().any(|t| t == tag))
            })
            .ok_or_else(|| format!("the gateway lists no model tagged {tag}"))?;
        let pricing = &model["pricing"];
        let per_request = match pricing.get("per_request") {
            Some(p) if !p.is_null() => Some(
                u128::from(p["value"].as_u64().ok_or("per_request value")?).div_ceil(u128::from(
                    p["scale_factor"].as_u64().ok_or("per_request scale")?,
                )),
            ),
            _ => None,
        };
        let token_rates = (|| {
            let tiers = pricing["prompt_tiers"]
                .as_array()
                .map(|tiers| {
                    tiers
                        .iter()
                        .map(|t| {
                            Some(PromptTier {
                                prompt_tokens_gte: t["prompt_tokens_gte"].as_u64()?,
                                rates: rates(t)?,
                            })
                        })
                        .collect::<Option<Vec<_>>>()
                })
                .unwrap_or(Some(Vec::new()))?;
            TokenPricing::new(rates(pricing)?, &tiers)
        })();
        Ok(ModelPrice {
            per_request,
            rates: token_rates,
            context_length: model["context_length"].as_u64().unwrap_or(0),
        })
    }

    /// The key issuing now.
    pub async fn issuer_key(&self) -> Result<IssuerKey, Error> {
        let listed: serde_json::Value = self
            .http
            .get(format!("{}/v1/keys", self.gateway))
            .send()
            .await?
            .error_for_status()?
            .json()
            .await?;
        // The windows are UTC timestamps of one spelling, which order as text.
        let now = eidola_common::issuer_calendar::rfc3339_utc(
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)?
                .as_secs(),
        );
        let current = listed["data"]
            .as_array()
            .into_iter()
            .flatten()
            .find(|k| {
                let (from, until) = (k["issue_from"].as_str(), k["issue_until"].as_str());
                matches!((from, until), (Some(from), Some(until)) if from <= now.as_str() && now.as_str() < until)
            })
            .ok_or("the gateway lists no key issuing now")?;
        let public_key_cbor = unb64(current["public_key"].as_str().ok_or("public_key")?)?;
        let public_key = PublicKey::from_cbor(&public_key_cbor).map_err(|e| format!("{e}"))?;
        let id = hex::encode(Sha256::digest(&public_key_cbor));
        if current["id"].as_str() != Some(id.as_str()) {
            return Err("the key's id is not the hash of its public key".into());
        }
        let ds = current["domain_separator"]
            .as_str()
            .ok_or("domain_separator")?;
        let parts: Vec<&str> = ds.split(':').collect();
        let [_, org, service, deployment, version] = parts[..] else {
            return Err("unexpected domain separator".into());
        };
        Ok(IssuerKey {
            id_bytes: hex::decode(&id)?,
            id,
            public_key,
            params: Params::new(org, service, deployment, version),
        })
    }

    /// Create an account and accept every document the service requires.
    /// Create an account and accept every document the service requires:
    /// the outcome, the account, and how many documents it accepted.
    pub async fn register(&self) -> (Outcome, Option<Account>, usize) {
        let created = self
            .http
            .post(format!("{}/v1/account", self.accounts))
            .send()
            .await;
        let created = match created {
            Ok(r) => r,
            Err(_) => return (Outcome::Transport, None, 0),
        };
        let status = created.status().as_u16();
        if status != 201 {
            return (Outcome::Status(status), None, 0);
        }
        let Ok(body) = created.json::<serde_json::Value>().await else {
            return (Outcome::Transport, None, 0);
        };
        let account = Account {
            id: body["account_id"].as_str().unwrap_or_default().to_string(),
            secret: body["secret"].as_str().unwrap_or_default().to_string(),
        };
        let terms: serde_json::Value = match self
            .http
            .get(format!("{}/v1/terms", self.accounts))
            .send()
            .await
        {
            Ok(r) => r.json().await.unwrap_or_default(),
            Err(_) => return (Outcome::Transport, None, 0),
        };
        let mut accepted_documents = 0;
        for doc in terms["documents"].as_array().into_iter().flatten() {
            let accepted = self
                .http
                .post(format!("{}/v1/account/terms", self.accounts))
                .basic_auth(&account.id, Some(&account.secret))
                .json(&serde_json::json!({"document": doc["document"], "sha256": doc["sha256"]}))
                .send()
                .await;
            match accepted {
                Ok(r) if r.status().is_success() => accepted_documents += 1,
                Ok(r) => return (Outcome::Status(r.status().as_u16()), None, 0),
                Err(_) => return (Outcome::Transport, None, 0),
            }
        }
        (Outcome::Status(201), Some(account), accepted_documents)
    }
}

/// A blinded issuance request, kept for a retry under its idempotency key.
pub struct PendingIssuance {
    pre: PreIssuance,
    request: IssuanceRequest,
    request_b64: String,
    idempotency_key: String,
    credits: u128,
}

impl PendingIssuance {
    pub fn new(key: &IssuerKey, credits: u128) -> Self {
        let pre = PreIssuance::random(OsRng);
        let request = pre.request(&key.params, OsRng);
        let request_b64 = b64(&request.to_cbor().expect("an issuance request encodes"));
        let mut idempotency = [0u8; 32];
        OsRng.fill_bytes(&mut idempotency);
        Self {
            pre,
            request,
            request_b64,
            idempotency_key: hex::encode(idempotency),
            credits,
        }
    }
}

/// How an issuance went, each leg timed.
pub struct Issued {
    pub authorize: (Outcome, Duration),
    pub sign: Option<(Outcome, Duration)>,
    pub credential: Option<Credential>,
}

impl Endpoints {
    /// The account service's authorization, then the gateway's signature.
    pub async fn issue(
        &self,
        account: &Account,
        key: &IssuerKey,
        pending: &PendingIssuance,
    ) -> Issued {
        let started = Instant::now();
        let authorized = self
            .http
            .post(format!("{}/v1/account/credentials", self.accounts))
            .basic_auth(&account.id, Some(&account.secret))
            .json(&serde_json::json!({
                "issuance_request": pending.request_b64,
                "credits": pending.credits as i64,
                "idempotency_key": pending.idempotency_key,
                "issuer_key_id": key.id,
            }))
            .send()
            .await;
        let (outcome, body) = match authorized {
            Ok(r) => {
                let status = r.status().as_u16();
                (
                    Outcome::Status(status),
                    r.json::<serde_json::Value>().await.ok(),
                )
            }
            Err(_) => (Outcome::Transport, None),
        };
        let authorize = (outcome, started.elapsed());
        let Some(authorization) = body
            .filter(|_| outcome == Outcome::Status(200))
            .and_then(|b| b["authorization"].as_str().map(str::to_string))
        else {
            return Issued {
                authorize,
                sign: None,
                credential: None,
            };
        };
        let started = Instant::now();
        let signed = self
            .http
            .post(format!("{}/v1/credentials/issue", self.gateway))
            .json(&serde_json::json!({
                "issuance_request": pending.request_b64,
                "authorization": authorization,
            }))
            .send()
            .await;
        let (outcome, body) = match signed {
            Ok(r) => {
                let status = r.status().as_u16();
                (
                    Outcome::Status(status),
                    r.json::<serde_json::Value>().await.ok(),
                )
            }
            Err(_) => (Outcome::Transport, None),
        };
        let sign = Some((outcome, started.elapsed()));
        let credential = body
            .filter(|_| outcome == Outcome::Status(200))
            .and_then(|b| unb64(b["issuance_response"].as_str()?).ok())
            .and_then(|cbor| IssuanceResponse::from_cbor(&cbor).ok())
            .and_then(|response| {
                pending
                    .pre
                    .to_credit_token::<ACT_L>(
                        &key.params,
                        &key.public_key,
                        &pending.request,
                        &response,
                    )
                    .ok()
            })
            .map(|token| Credential {
                token,
                credits: pending.credits,
            });
        Issued {
            authorize,
            sign,
            credential,
        }
    }
}

/// One spend as presented: what the request carries, and what settling it
/// needs.
pub struct Spend {
    pub credits: u128,
    pub hold: u128,
    proof: SpendProof<ACT_L>,
    pre_refund: PreRefund,
    /// The `credentials` member's value.
    pub member: serde_json::Value,
}

impl Spend {
    pub fn new(credential: Credential, key: &IssuerKey, hold: u128) -> Result<Self, Error> {
        let charge = credit_to_scalar::<ACT_L>(hold).map_err(|e| format!("{e:?}"))?;
        let (proof, pre_refund) = credential
            .token
            .prove_spend::<ACT_L>(&key.params, charge, OsRng)
            .map_err(|e| format!("{e:?}"))?;
        let proof_cbor = proof.to_cbor().map_err(|e| format!("{e}"))?;
        let mut token = Vec::with_capacity(2 + 32 + 32 + proof_cbor.len());
        token.extend_from_slice(&ACT_TOKEN_TYPE.to_be_bytes());
        token.extend_from_slice(&challenge_digest());
        token.extend_from_slice(&key.id_bytes);
        token.extend_from_slice(&proof_cbor);
        let mut refund_key = [0u8; 32];
        OsRng.fill_bytes(&mut refund_key);
        Ok(Self {
            credits: credential.credits,
            hold,
            proof,
            pre_refund,
            member: credentials_member(&[(&token, &refund_key)]),
        })
    }

    /// The member with one response scalar of the spend proof changed
    /// (`k_bar`, by its lowest bit): well formed, under a real key, for the
    /// right hold, and refused only once the proof is verified.
    pub fn corrupted_member(&self) -> serde_json::Value {
        const PREFIX: usize = 2 + 32 + 32;
        const K_BAR: i128 = 16;
        let mut member = self.member.clone();
        let token = member[0]["token"]
            .as_str()
            .and_then(eidola_common::spend_credentials::decode_token)
            .expect("the spend's own token decodes");
        let mut proof: ciborium::Value =
            ciborium::de::from_reader(&token[PREFIX..]).expect("the spend's own proof decodes");
        if let ciborium::Value::Map(entries) = &mut proof
            && let Some((_, ciborium::Value::Bytes(scalar))) = entries
                .iter_mut()
                .find(|(k, _)| k.as_integer().is_some_and(|k| i128::from(k) == K_BAR))
            && let Some(last) = scalar.last_mut()
        {
            *last ^= 0x01;
        }
        let mut corrupted = token[..PREFIX].to_vec();
        ciborium::ser::into_writer(&proof, &mut corrupted).expect("a proof encodes");
        member[0]["token"] = eidola_common::spend_credentials::encode_token(&corrupted).into();
        member
    }

    /// What the spend was charged, given its refund: the credential's
    /// balance less its successor's.
    pub fn charged(&self, refund: &serde_json::Value, key: &IssuerKey) -> Result<u128, Error> {
        let cbor = unb64(refund["refund"].as_str().ok_or("refund member")?)?;
        let refund = Refund::from_cbor(&cbor).map_err(|e| format!("{e}"))?;
        let successor = self
            .pre_refund
            .to_credit_token::<ACT_L>(&key.params, &self.proof, &refund, &key.public_key)
            .map_err(|e| format!("{e:?}"))?;
        let left = scalar_to_credit::<ACT_L>(&successor.credits()).map_err(|e| format!("{e:?}"))?;
        Ok(self.credits.saturating_sub(left))
    }
}

/// How a paid request's answer arrived.
#[derive(Debug, Default)]
pub struct Answer {
    pub outcome: Option<Outcome>,
    /// Time to the response head, and to the first content.
    pub head: Option<Duration>,
    pub first_content: Option<Duration>,
    pub total: Duration,
    /// The refunds member, when the answer carried one.
    pub refunds: Option<serde_json::Value>,
    pub completed: bool,
    pub retry_after: bool,
    pub bytes: usize,
}

/// How a paid request reads its answer.
#[derive(Clone, Copy, Debug)]
pub enum Reader {
    /// As fast as it arrives.
    Fast,
    /// At most this many bytes a second.
    Slow(u32),
}

/// The body of a chat request: `messages`, the ceiling and the spend,
/// padded to its size bucket as shipped clients send it.
pub fn chat_body(
    model: &str,
    messages: &[serde_json::Value],
    max_completion_tokens: u32,
    credentials: serde_json::Value,
) -> Vec<u8> {
    let body = serde_json::json!({
        "model": model,
        "messages": messages,
        "stream": true,
        "max_completion_tokens": max_completion_tokens,
        "credentials": credentials,
    });
    eidola_common::stream_shape::pad_request_body(
        body.to_string().into_bytes(),
        eidola_common::engine_protocol::GATEWAY_MAX_REQUEST_BODY_BYTES,
    )
}

impl Endpoints {
    /// Send a chat request and read its answer as `reader` does, within
    /// `limit`.
    pub async fn chat(&self, body: Vec<u8>, reader: Reader, limit: Duration) -> Answer {
        let started = Instant::now();
        let mut answer = Answer::default();
        let sent = tokio::time::timeout(
            limit,
            self.http
                .post(format!("{}/v1/chat/completions", self.gateway))
                .timeout(limit)
                .header("content-type", "application/json")
                .body(body)
                .send(),
        )
        .await;
        let response = match sent {
            Ok(Ok(r)) => r,
            _ => {
                answer.outcome = Some(Outcome::Transport);
                answer.total = started.elapsed();
                return answer;
            }
        };
        answer.head = Some(started.elapsed());
        let status = response.status().as_u16();
        answer.outcome = Some(Outcome::Status(status));
        answer.retry_after = response.headers().contains_key("retry-after");
        if status != 200 {
            if let Ok(Ok(body)) =
                tokio::time::timeout(limit, response.json::<serde_json::Value>()).await
            {
                answer.refunds = body.get("refunds").cloned().filter(|r| !r.is_null());
            }
            answer.total = started.elapsed();
            return answer;
        }
        let mut stream = response.bytes_stream();
        let mut events = StreamReader::new();
        let deadline = tokio::time::Instant::now() + limit.saturating_sub(started.elapsed());
        use futures_util::StreamExt;
        'read: loop {
            let next = tokio::time::timeout_at(deadline, stream.next()).await;
            let chunk = match next {
                Ok(Some(Ok(chunk))) => chunk,
                _ => break,
            };
            answer.bytes += chunk.len();
            if let Reader::Slow(rate) = reader {
                // A slow reader takes the chunk in at its rate, within the
                // same deadline: one it cannot take in by then is not read.
                let taken = tokio::time::Instant::now()
                    + Duration::from_secs_f64(chunk.len() as f64 / f64::from(rate.max(1)));
                if taken > deadline {
                    tokio::time::sleep_until(deadline).await;
                    break;
                }
                tokio::time::sleep_until(taken).await;
            }
            events.push(&chunk);
            loop {
                match events.next_event() {
                    Ok(Some(StreamEvent::Json(data))) => {
                        let Ok(event) = serde_json::from_str::<serde_json::Value>(&data) else {
                            continue;
                        };
                        if event["object"] == "eidola.chat.completion.metadata" {
                            answer.refunds = event.get("refunds").cloned();
                        } else if answer.first_content.is_none()
                            && event["choices"][0]["delta"]["content"]
                                .as_str()
                                .is_some_and(|c| !c.is_empty())
                        {
                            answer.first_content = Some(started.elapsed());
                        }
                    }
                    Ok(Some(StreamEvent::Done)) => {
                        answer.completed = true;
                        break 'read;
                    }
                    Ok(Some(StreamEvent::Error(_))) => {}
                    Ok(None) => break,
                    Err(_) => break 'read,
                }
            }
        }
        answer.total = started.elapsed();
        answer
    }

    /// Ask the gateway for a spend's refund; `Ok(None)` while it is still
    /// provisional.
    pub async fn recover(
        &self,
        member: &serde_json::Value,
    ) -> Result<Option<serde_json::Value>, Outcome> {
        let r = self
            .http
            .post(format!("{}/v1/credentials/refund", self.gateway))
            .json(&serde_json::json!({"credentials": member}))
            .send()
            .await
            .map_err(|_| Outcome::Transport)?;
        let status = r.status().as_u16();
        if status != 200 {
            return Err(Outcome::Status(status));
        }
        let body: serde_json::Value = r.json().await.map_err(|_| Outcome::Transport)?;
        if body["provisional"] == true {
            return Ok(None);
        }
        Ok(body["refunds"][0]
            .as_object()
            .map(|o| serde_json::Value::Object(o.clone())))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A slow reader is held to the chat's deadline even when one chunk
    /// would take it far longer to take in.
    #[tokio::test]
    async fn a_slow_reader_stops_at_the_deadline() {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let app = axum::Router::new().route(
            "/v1/chat/completions",
            axum::routing::post(|| async {
                let first = Ok::<_, std::io::Error>(bytes::Bytes::from(vec![b' '; 64 * 1024]));
                let body = futures_util::StreamExt::chain(
                    futures_util::stream::iter([first]),
                    futures_util::stream::pending(),
                );
                axum::body::Body::from_stream(body)
            }),
        );
        tokio::spawn(async move { axum::serve(listener, app).await });
        let ep = Endpoints::new(&format!("http://{addr}"), "http://127.0.0.1:9");
        let started = Instant::now();
        // 64 KiB at 1 KiB/s would take a minute.
        let answer = ep
            .chat(b"{}".to_vec(), Reader::Slow(1024), Duration::from_secs(1))
            .await;
        assert!(
            started.elapsed() < Duration::from_secs(5),
            "{:?}",
            started.elapsed()
        );
        assert_eq!(answer.outcome, Some(Outcome::Status(200)));
        assert!(!answer.completed);
    }
}
