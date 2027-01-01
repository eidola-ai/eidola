//! What the gateway reads of a request it is paid to answer, whichever route
//! it came by.
//!
//! The two routes differ in the request's type, the node's path and the
//! events of the answer; what is checked, priced, recorded, routed, relayed
//! and refunded is one path ([`crate::handlers`], [`crate::stream`],
//! [`crate::engine_router`]), written over this trait.

use eidola_common::architecture::Architecture;
use eidola_common::chat_request::{CacheKey, Seed, TopK};
use eidola_common::engine_protocol::CachedPrefix;
use eidola_common::items::{self, events::Event};
use eidola_common::spend_credentials::CredentialWire;
use serde::de::DeserializeOwned;

use crate::answer::Reading;
use crate::engine_router::subset;
use crate::engine_trust::protocol::Validated;
use crate::error::ServerError;
use crate::response::{EidolaStreamMetadata, PrivacyMetadata, RefundInfo, VerificationMetadata};
use crate::types::ChatCompletionRequest;

/// The members written to a node from the typed request rather than as sent.
pub struct Sampling {
    pub temperature: Option<f32>,
    pub top_p: Option<f32>,
    pub min_p: Option<f32>,
    pub top_k: Option<TopK>,
    pub seed: Option<Seed>,
}

/// A request paid for with its own credentials.
pub trait PaidRequest: DeserializeOwned + Clone + Send + Sync + 'static {
    /// Where a node takes it.
    const NODE_PATH: &'static str;
    /// The member that limits the answer's length.
    const CEILING: &'static str;
    /// Whether it says it is to be streamed, and a node has to be told so.
    const SAYS_STREAM: bool;

    fn model(&self) -> &str;
    fn set_model(&mut self, model: String);
    /// What [`PaidRequest::CEILING`] says.
    fn ceiling(&self) -> Option<u32>;
    fn set_ceiling(&mut self, ceiling: u32);
    fn sampling(&self) -> Sampling;
    fn cache_key(&self) -> Option<&CacheKey>;
    fn cached_prefix(&self) -> Option<CachedPrefix>;
    fn credentials(&self) -> &[CredentialWire];
    /// Whether its answer is to be a stream, the only kind there is.
    fn streams(&self) -> bool;
    /// What its prompt is priced at without a declared cached prefix, by the
    /// function the client prices it with.
    fn prompt_tokens(&self) -> u64;

    /// Refuse a request no node serves, by the node's own rules.
    fn check(request: &Validated<Self>) -> Result<(), ServerError>;
    /// Refuse a request a node serving `architecture` does not render.
    fn check_prompt(
        request: &mut Validated<Self>,
        architecture: Architecture,
    ) -> Result<(), ServerError>;

    /// The reading of its answer's events.
    fn reading() -> Reading;
    /// The JSON of the event that gives its refunds back, for the answer
    /// `id`.
    fn refund_event(id: String, refunds: Vec<RefundInfo>) -> String;
}

impl PaidRequest for ChatCompletionRequest {
    const NODE_PATH: &'static str = "/v1/chat/completions";
    const CEILING: &'static str = "max_completion_tokens";
    const SAYS_STREAM: bool = true;

    fn model(&self) -> &str {
        &self.model
    }
    fn set_model(&mut self, model: String) {
        self.model = model;
    }
    fn ceiling(&self) -> Option<u32> {
        self.max_completion_tokens
    }
    fn set_ceiling(&mut self, ceiling: u32) {
        self.max_completion_tokens = Some(ceiling);
    }
    fn sampling(&self) -> Sampling {
        Sampling {
            temperature: self.temperature,
            top_p: self.top_p,
            min_p: self.min_p,
            top_k: self.top_k,
            seed: self.seed,
        }
    }
    fn cache_key(&self) -> Option<&CacheKey> {
        self.cache_key.as_ref()
    }
    fn cached_prefix(&self) -> Option<CachedPrefix> {
        self.cached_prefix.map(|declared| declared.0)
    }
    fn credentials(&self) -> &[CredentialWire] {
        ChatCompletionRequest::credentials(self)
    }
    fn streams(&self) -> bool {
        self.stream
    }
    fn prompt_tokens(&self) -> u64 {
        crate::charge::chargeable_prompt_tokens_for(self)
    }

    fn check(request: &Validated<Self>) -> Result<(), ServerError> {
        subset::check(request)
    }
    fn check_prompt(
        request: &mut Validated<Self>,
        architecture: Architecture,
    ) -> Result<(), ServerError> {
        subset::check_prompt(request, architecture)
    }

    fn reading() -> Reading {
        Reading::chat()
    }
    fn refund_event(id: String, refunds: Vec<RefundInfo>) -> String {
        serde_json::to_string(&EidolaStreamMetadata::new(id, refunds))
            .expect("the metadata event serializes")
    }
}

impl PaidRequest for items::Request {
    const NODE_PATH: &'static str = "/v1/responses";
    const CEILING: &'static str = "max_output_tokens";
    const SAYS_STREAM: bool = false;

    fn model(&self) -> &str {
        &self.model
    }
    fn set_model(&mut self, model: String) {
        self.model = model;
    }
    fn ceiling(&self) -> Option<u32> {
        self.max_output_tokens
    }
    fn set_ceiling(&mut self, ceiling: u32) {
        self.max_output_tokens = Some(ceiling);
    }
    fn sampling(&self) -> Sampling {
        Sampling {
            temperature: self.temperature,
            top_p: self.top_p,
            min_p: self.min_p,
            top_k: self.top_k,
            seed: self.seed,
        }
    }
    fn cache_key(&self) -> Option<&CacheKey> {
        self.cache_key.as_ref()
    }
    fn cached_prefix(&self) -> Option<CachedPrefix> {
        self.cached_prefix.map(|declared| declared.0)
    }
    fn credentials(&self) -> &[CredentialWire] {
        self.credentials.as_ref().map_or(&[], |given| &given.0)
    }
    fn streams(&self) -> bool {
        true
    }
    fn prompt_tokens(&self) -> u64 {
        items::prompt_tokens(&self.input, self.tools.as_deref())
    }

    fn check(request: &Validated<Self>) -> Result<(), ServerError> {
        subset::check_items(request).map(|_| ())
    }
    fn check_prompt(
        request: &mut Validated<Self>,
        architecture: Architecture,
    ) -> Result<(), ServerError> {
        subset::check_items_prompt(request, architecture)
    }

    fn reading() -> Reading {
        Reading::items()
    }
    fn refund_event(id: String, refunds: Vec<RefundInfo>) -> String {
        serde_json::to_string(&Event::Refund {
            id,
            privacy: serde_json::to_value(PrivacyMetadata::engine_served())
                .expect("the metadata serializes"),
            verification: serde_json::to_value(VerificationMetadata {})
                .expect("the metadata serializes"),
            refunds: refunds
                .into_iter()
                .map(|refund| items::events::Refund {
                    refund: refund.refund,
                    issuer_key_id: refund.issuer_key_id,
                })
                .collect(),
        })
        .expect("the refund event serializes")
    }
}
