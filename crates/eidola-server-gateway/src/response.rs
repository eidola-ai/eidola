//! Eidola-specific response types with inline privacy and verification metadata.
//!
//! These types define the public API contract between the Eidola gateway and its clients.
//! They go with an answer's refunds, in its last event.

use eidola_common::items::events::{self, Event};
use serde::Serialize;
use utoipa::ToSchema;

// ---------------------------------------------------------------------------
// Privacy metadata
// ---------------------------------------------------------------------------

/// Privacy metadata describing how the request was authorized, what data is
/// visible to which parties, and transport security properties. Every
/// response states the same: the gateway takes only anonymous credentials and
/// has no upstream but Eidola's own engines.
#[derive(Debug, Clone, Serialize, ToSchema)]
pub struct PrivacyMetadata {
    /// Authorization details.
    pub authorization: AuthorizationInfo,

    /// Which parties can see which data, and under what guarantees.
    pub data_exposure: Vec<DataExposure>,

    /// Transport security between hops.
    pub transport: TransportInfo,
}

impl PrivacyMetadata {
    /// The metadata of a request an anonymous credential paid for and an
    /// Eidola engine, attested against this build's pins, served.
    pub fn engine_served() -> Self {
        Self {
            authorization: AuthorizationInfo {
                method: AuthMethod::AnonymousCredential,
                linkable: false,
            },
            data_exposure: vec![
                DataExposure {
                    party: "eidola-proxy",
                    sees: vec!["prompt", "response", "token_count"],
                    confidentiality: "process",
                    logged: "none",
                },
                DataExposure {
                    party: "eidola-engine-tee",
                    sees: vec!["prompt", "response"],
                    confidentiality: "tee",
                    logged: "none",
                },
            ],
            transport: TransportInfo {
                client_to_proxy: "tls-1.3",
                proxy_to_backend: "tls-1.3",
            },
        }
    }
}

/// Authorization information.
#[derive(Debug, Clone, Serialize, ToSchema)]
pub struct AuthorizationInfo {
    /// The authorization method used.
    pub method: AuthMethod,

    /// Whether this authorization method allows linking across requests.
    pub linkable: bool,
}

/// Supported authorization methods.
#[derive(Debug, Clone, Serialize, ToSchema)]
#[serde(rename_all = "snake_case")]
pub enum AuthMethod {
    /// Anonymous credential for privacy-preserving usage.
    AnonymousCredential,
}

/// Describes a party's visibility into request/response data.
#[derive(Debug, Clone, Serialize, ToSchema)]
pub struct DataExposure {
    /// The party: "eidola-proxy" (this gateway) or "eidola-engine-tee" (the
    /// engine that answered).
    pub party: &'static str,

    /// What data this party can see (e.g., ["prompt", "response", "token_count"]).
    pub sees: Vec<&'static str>,

    /// How confidentiality is enforced: "process" or "tee".
    pub confidentiality: &'static str,

    /// Whether this party logs requests: "none".
    pub logged: &'static str,
}

/// Transport security information.
#[derive(Debug, Clone, Serialize, ToSchema)]
pub struct TransportInfo {
    /// Transport from client to this proxy.
    pub client_to_proxy: &'static str,

    /// Transport from this proxy to the backend.
    pub proxy_to_backend: &'static str,
}

/// Verification metadata: an empty object. Nothing is attested in a response:
/// the client verifies the gateway's enclave on every TLS handshake, and the
/// gateway each engine's on its own connection to it.
#[derive(Debug, Clone, Serialize, ToSchema)]
pub struct VerificationMetadata {}

// ---------------------------------------------------------------------------
// Refund info
// ---------------------------------------------------------------------------

/// A refund token issued after spending an ACT.
#[derive(Debug, Clone, Serialize, ToSchema)]
pub struct RefundInfo {
    /// Base64url-encoded CBOR `Refund` message.
    pub refund: String,
    /// The issuer key ID that signed this refund.
    pub issuer_key_id: String,
}

/// The JSON of the event that gives a request's refunds back, for the answer
/// `id`.
pub(crate) fn refund_event(id: String, refunds: Vec<RefundInfo>) -> String {
    serde_json::to_string(&Event::Refund {
        id,
        privacy: serde_json::to_value(PrivacyMetadata::engine_served())
            .expect("the metadata serializes"),
        verification: serde_json::to_value(VerificationMetadata {})
            .expect("the metadata serializes"),
        refunds: refunds
            .into_iter()
            .map(|refund| events::Refund {
                refund: refund.refund,
                issuer_key_id: refund.issuer_key_id,
            })
            .collect(),
    })
    .expect("the refund event serializes")
}
