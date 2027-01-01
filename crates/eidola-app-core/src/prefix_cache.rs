//! The prefix-cache key a turn sends to an Eidola-hosted engine.
//!
//! An Eidola-hosted engine reuses the computation behind a prompt prefix only
//! between requests that carry the same `cache_key`
//! ([`eidola_common::engine_protocol`]). The key therefore does two things at
//! once: it is what lets a conversation's next turn skip re-reading its
//! history, and it is an identifier that links every request carrying it. The
//! rules here keep the second no larger than the first needs:
//!
//! - **One key per lineage** — one participant answering in one space
//!   ([`crate::db::claim_prefix_cache_key`]). Never one key across spaces or
//!   across participants.
//! - **Sent only where the catalog says the engine caches**
//!   ([`PromptCachePolicy::from_catalog`]); every other model gets no key and
//!   a request body byte-for-byte the one it had before keys existed.
//! - **Rotated before the cache it unlocks is gone** ([`decide`]): idle past
//!   the engine's idle TTL, older than its maximum age, or a clock that
//!   disagrees with itself. Rotation mints a fresh random key, so a lineage's
//!   requests are linkable only within one key's window.
//! - **Never carried across a boundary**: a key is bound to the model
//!   ([`key_model`]: its weights) and to the [`trust_domain`] — the eidola
//!   endpoint and trust bundle — it was minted under, and a change of either
//!   mints a new one.
//! - **Forgotten when it can no longer be sent**
//!   ([`crate::db::forget_unsendable_cache_keys`]), overwritten before it goes.
//!   The Record keeps every request as it was sent, so a forgotten key's
//!   requests still hold it there.
//!
//! The key is secret on this side as on the server's: [`CacheKey`] prints
//! redacted and scrubs its text on drop. Out of reach: turso's own buffers for
//! the stored row and the Record, and the serialized request body inside the
//! HTTP stack.

use zeroize::Zeroizing;

use eidola_common::engine_protocol::{
    CACHE_KEY_BYTES, CACHE_KEY_TEXT_LEN, ContinueField, encode_cache_key,
};
use eidola_common::items::{self, Item};
use eidola_common::prompt_rules::{self, Follows, PromptFormat, ReasoningEffort};

use crate::turn_items::{self, Wire};

/// What a model's catalog row says about its engine's prefix cache, in the
/// units the rotation rule compares: milliseconds of this client's clock.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct PromptCachePolicy {
    /// A key idle this long since its last request is replaced.
    pub idle_ttl_ms: i64,
    /// A key this old is replaced, however busy.
    pub max_age_ms: i64,
}

impl PromptCachePolicy {
    /// Read the catalog's `capabilities.prompt_cache` leaf
    /// (`{supported, idle_ttl_secs, max_age_secs}`).
    ///
    /// **Anything short of a complete, positive declaration is no policy, and
    /// no policy means no key.** `supported` must be literally `true`, and both
    /// bounds present, integral and non-zero: a key whose lifetime this client
    /// cannot bound would be an identifier with no expiry, which is the one
    /// thing the rotation rule exists to prevent. Parsed from a raw value so a
    /// leaf of an unexpected shape degrades to "no key" rather than failing the
    /// catalog read every turn depends on.
    pub(crate) fn from_catalog(leaf: Option<&serde_json::Value>) -> Option<Self> {
        let leaf = leaf?;
        if leaf.get("supported")?.as_bool()? {
            let secs = |name: &str| {
                leaf.get(name)?
                    .as_u64()
                    .filter(|s| *s > 0)
                    .and_then(|s| i64::try_from(s).ok())
                    .map(|s| s.saturating_mul(1000))
            };
            Some(Self {
                idle_ttl_ms: secs("idle_ttl_secs")?,
                max_age_ms: secs("max_age_secs")?,
            })
        } else {
            None
        }
    }
}

/// The digest naming the trust domain a key is minted under: the Eidola
/// backend (its id), its resolved base URL, its whole trust bundle (accepted
/// measurements, hardware root and intermediate CA overrides), and the
/// transport its requests are carried over.
///
/// The backend is part of it, so no key minted for one backend is ever sent
/// to another, even one configured identically.
///
/// A key is a linking identifier, so it must never be seen by two servers
/// that answer to different trust: pointing the client at a dev stack and back
/// (`just client-local` / `client-reset`), or at any other endpoint, would
/// otherwise carry one secret into both and link the lineage across them.
/// **Nor may one key travel two ways**: a key sent over Tor and then directly
/// would link the lineage's Tor requests to the address its direct ones came
/// from, so switching the transport mints new keys too. Domain-separated and
/// length-prefixed, so no two bundles share a digest by concatenation.
pub(crate) fn trust_domain(
    backend_id: &str,
    base_url: &str,
    measurements_json: &str,
    hardware_root_ca: Option<&str>,
    hardware_intermediate_ca: Option<&str>,
    transport: &str,
) -> String {
    use sha2::{Digest, Sha256};
    let mut h = Sha256::new();
    h.update(b"eidola/prefix-cache/trust-domain/v3");
    for part in [
        Some(backend_id),
        Some(base_url),
        Some(measurements_json),
        hardware_root_ca,
        hardware_intermediate_ca,
        Some(transport),
    ] {
        match part {
            Some(s) => {
                h.update([1u8]);
                h.update((s.len() as u64).to_be_bytes());
                h.update(s.as_bytes());
            }
            None => h.update([0u8]),
        }
    }
    h.finalize().iter().map(|b| format!("{b:02x}")).collect()
}

/// What a turn's requests may be keyed under: the model's retention, the
/// Eidola backend this turn talks to and that backend's trust domain.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct CacheScope {
    pub policy: PromptCachePolicy,
    pub trust_domain: String,
    pub backend_id: String,
}

/// The model a key is bound to: **the weights hash the turn resolved to**,
/// spelled `sha256:<hex>`, so a followed tag that moves to other weights is
/// another model to its lineage's key, and a request pinned to earlier
/// weights never shares a key with one sent to the current ones. Where the
/// catalog publishes no hash, the canonical selection.
pub(crate) fn key_model(selection: &str, sha256: Option<&str>) -> String {
    match sha256 {
        Some(hex) => format!("{}{hex}", eidola_common::model_reference::DIGEST_PREFIX),
        None => selection.to_string(),
    }
}

/// A lineage's stored key, minus the key: what [`decide`] judges it by.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct StoredKeyAge {
    /// The [`key_model`] the key was minted for.
    pub model: String,
    /// The [`trust_domain`] the key was minted under.
    pub trust_domain: String,
    /// When the key was minted, by this client's clock.
    pub created_at: i64,
    /// The attempt time of the latest request known to have left with the key
    /// (its birth, until one has), by this client's clock.
    pub last_used_at: i64,
}

/// Whether a lineage keeps its key for the next request.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Claim {
    /// The stored key is still inside every bound: send it again.
    Reuse,
    /// Mint a fresh key and replace the stored one.
    Mint,
}

/// The rotation rule. Every doubt resolves to [`Claim::Mint`]: a fresh key
/// costs one cache miss, a stale one links requests past the window the
/// catalog promised.
///
/// - No stored key, or one minted for another model (a participant whose
///   model changed is answered by another engine, under another retention) or
///   under another trust domain (a key never reaches two).
/// - **The clock disagrees with itself**: `now` earlier than either stored
///   time, or a last use before the birth. The client cannot tell a clock set
///   back from a clock that was ahead, and either way it cannot measure the
///   key's age or idleness, so it does not try.
/// - Idle for `idle_ttl_ms` or more since its last request.
/// - `max_age_ms` or more since it was minted.
///
/// `now` is the instant the request's body is first asked for, after its
/// connection and attestation (`keyed_body` in `lib.rs`), and both stored times
/// are such instants: no later than any engine could see the request, so both
/// measures run at least as long as the engine's own and the key is retired no
/// later than the cache could still answer for it; and no earlier than it could
/// be observed, so idleness is measured from the last request anyone could have
/// seen and never renewed by one whose connection never opened.
pub(crate) fn decide(
    stored: Option<&StoredKeyAge>,
    model: &str,
    trust_domain: &str,
    policy: &PromptCachePolicy,
    now: i64,
) -> Claim {
    let Some(stored) = stored else {
        return Claim::Mint;
    };
    if stored.model != model
        || stored.trust_domain != trust_domain
        || now < stored.created_at
        || now < stored.last_used_at
        || stored.last_used_at < stored.created_at
    {
        return Claim::Mint;
    }
    if now - stored.last_used_at >= policy.idle_ttl_ms
        || now - stored.created_at >= policy.max_age_ms
    {
        return Claim::Mint;
    }
    Claim::Reuse
}

/// Which of a lineage's keys a request was sent with: the row's `generation`
/// and the key's birth. A lineage's resume point is written only against the
/// key that carried the request it describes, so it never outlives that key
/// or attaches to a successor.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct KeyIdentity {
    pub generation: i64,
    pub created_at: i64,
}

/// What the lineage's **anchor** left in the engine under its key: the most
/// recent answered request that asked for a new assistant turn, so that its
/// prompt ended at the template's generation prompt. It is what lets the
/// lineage's next requests declare a cached prefix
/// (`eidola_common::engine_protocol::CachedPrefix`) instead of paying for
/// their whole prompt again.
///
/// An anchor's prompt is declared, and its answer only where the engine said
/// the answer's items render to the tokens it sampled ([`ResumeAnswer`]):
/// text does not always encode to them. A request that continued an answer is
/// no anchor, and leaves the prompt as it is.
///
/// Kept beside the key on its row and cleared whenever the key is replaced
/// or forgotten, so a rotated, forgotten or re-minted key has nothing to
/// declare.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct ResumePoint {
    /// [`prompt_digest`] of the anchor's settings, `tools` and `messages`, as
    /// sent.
    pub prompt_digest: [u8; 32],
    /// How many `messages` the anchor sent.
    pub message_count: i64,
    /// The prompt tokens the engine reported for it.
    pub prompt_tokens: i64,
    /// What it was answered, where that can be declared too.
    pub answer: Option<ResumeAnswer>,
}

/// An anchor's answer whose items the engine gave a `replay` for: sent back
/// as they are, they render to the tokens generated after the anchor's prompt.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct ResumeAnswer {
    /// [`answer_digest`] of the items, with their token lengths and, where it
    /// was cut off, its last one `incomplete`.
    pub digest: [u8; 32],
    /// How many there are.
    pub items: i64,
    /// The tokens after the anchor's prompt, to the answer's end.
    pub tokens: i64,
}

/// The digest a [`ResumeAnswer`] compares items by.
pub(crate) fn answer_digest(items: &[Item]) -> [u8; 32] {
    use sha2::{Digest, Sha256};
    let mut h = Sha256::new();
    h.update(b"eidola/prefix-cache/answer/v1");
    for item in turn_items::values(items) {
        let bytes = serde_json::to_vec(&item).expect("a JSON value serializes");
        h.update((bytes.len() as u64).to_be_bytes());
        h.update(&bytes);
    }
    h.finalize().into()
}

/// What a prompt renders from besides its `tools` and `messages`: the
/// request's thinking setting, as sent. A model's template can write it
/// anywhere in the prompt (an effort instruction in the system turn), so two
/// requests with equal messages and different settings need not share a token.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct PromptSettings<'a> {
    pub enable_thinking: Option<&'a serde_json::Value>,
    pub reasoning_effort: Option<&'a serde_json::Value>,
}

impl<'a> PromptSettings<'a> {
    /// The settings a request body carries; a `null` member is one left out.
    pub(crate) fn of(body: &'a serde_json::Value) -> Self {
        let member = |name: &str| body.get(name).filter(|value| !value.is_null());
        Self {
            enable_thinking: member("enable_thinking"),
            reasoning_effort: member("reasoning_effort"),
        }
    }
}

/// The digest a [`ResumePoint`] compares a request's prompt by: its `tools`
/// and `messages`, each in its JSON serialization (members sorted), domain
/// separated and length prefixed so no two prompts share one by moving a
/// boundary, then each thinking setting it sets, tagged by a length no part
/// can have. A request that sets none digests as its tools and messages alone.
/// A request for items is digested under a name of its own, by its `tools` and
/// `input`: no anchor of one API is another's.
pub(crate) fn prompt_digest(
    wire: Wire,
    settings: PromptSettings<'_>,
    tools: &[serde_json::Value],
    messages: &[serde_json::Value],
) -> [u8; 32] {
    use sha2::{Digest, Sha256};
    let mut h = Sha256::new();
    h.update(match wire {
        Wire::Chat => b"eidola/prefix-cache/resume/v1".as_slice(),
        Wire::Items => b"eidola/prefix-cache/resume/items/v1",
    });
    h.update((tools.len() as u64).to_be_bytes());
    for part in tools.iter().chain(messages) {
        let bytes = serde_json::to_vec(part).expect("a JSON value serializes");
        h.update((bytes.len() as u64).to_be_bytes());
        h.update(&bytes);
    }
    for (tag, setting) in [
        (u64::MAX, settings.enable_thinking),
        (u64::MAX - 1, settings.reasoning_effort),
    ] {
        if let Some(value) = setting {
            let bytes = serde_json::to_vec(value).expect("a JSON value serializes");
            h.update(tag.to_be_bytes());
            h.update((bytes.len() as u64).to_be_bytes());
            h.update(&bytes);
        }
    }
    h.finalize().into()
}

/// The cached prefix a request may declare, given its lineage's anchor
/// ([`ResumePoint`]), or `None` when it can claim nothing.
///
/// One rule for every request — a new turn, a tool round, a regeneration, a
/// continuation of an answer: its thinking settings and `tools` are the
/// anchor's and its leading `messages` are exactly the anchor's `messages`. It declares the anchor's
/// prompt, and what follows is added, priced by the byte contract: the new
/// turn's messages, a tool round's call and results, or a continuation's
/// partial assistant message holding the whole answer so far.
///
/// The numbers are `engine_protocol::declared_prompt`'s, bounded by the
/// model's window (`context_length`, zero where it is not known): what is
/// added is budgeted at no more than the window leaves after the cached part.
/// Byte-for-byte equal requests render to equal tokens, so a prompt that
/// repeats an earlier one's bytes repeats its tokens; anything less and
/// nothing is declared.
pub(crate) fn declaration(
    point: &ResumePoint,
    settings: PromptSettings<'_>,
    tools: &[serde_json::Value],
    messages: &[serde_json::Value],
    context_length: u64,
) -> Option<eidola_common::engine_protocol::CachedPrefix> {
    use eidola_common::engine_protocol::declared_prompt;
    let prompt_tokens = u64::try_from(point.prompt_tokens).ok()?;
    let shared = usize::try_from(point.message_count).ok()?;
    if messages.len() < shared
        || prompt_digest(Wire::Chat, settings, tools, &messages[..shared]) != point.prompt_digest
    {
        return None;
    }
    let added = eidola_common::prompt_charge(&messages[shared..], None);
    declared_prompt(
        prompt_tokens,
        added.total_content_bytes(),
        added.message_count(),
        context_length,
    )
}

/// [`declaration`] for a request for items, which may reach past the anchor's
/// answer: where the request repeats the answer's items exactly after the
/// anchor's prompt, and `keeps_answer` says the format renders the answer as it
/// was generated, given what follows it
/// (`eidola_common::prompt_rules::keeps_answer`). Where either fails, the
/// anchor's prompt is declared, as [`declaration`] declares it.
pub(crate) fn items_declaration(
    point: &ResumePoint,
    settings: PromptSettings<'_>,
    tools: &[serde_json::Value],
    input: &[Item],
    context_length: u64,
    keeps_answer: impl Fn(Follows) -> bool,
) -> Option<eidola_common::engine_protocol::CachedPrefix> {
    let prompt_tokens = u64::try_from(point.prompt_tokens).ok()?;
    let (prompt, rest) = input.split_at_checked(usize::try_from(point.message_count).ok()?)?;
    if prompt_digest(Wire::Items, settings, tools, &turn_items::values(prompt))
        != point.prompt_digest
    {
        return None;
    }
    let past_answer = point.answer.as_ref().and_then(|answer| {
        let (items, added) = rest.split_at_checked(usize::try_from(answer.items).ok()?)?;
        let follows = items::follows(added)?;
        (answer_digest(items) == answer.digest && keeps_answer(follows))
            .then_some((u64::try_from(answer.tokens).ok()?, added))
    });
    let (answer_tokens, added) = past_answer.unwrap_or((0, rest));
    items::declared_prompt(
        prompt_tokens.checked_add(answer_tokens)?,
        added,
        context_length,
    )
}

/// Whether `format`, as a request sets it, renders an answer followed by
/// `follows` as it was generated. A model whose format is not known does not.
pub(crate) fn keeps_answer(
    format: Option<PromptFormat>,
    reasoning_effort: Option<ReasoningEffort>,
    continuation: Option<ContinueField>,
    tools: bool,
    follows: Follows,
) -> bool {
    let Some(format) = format else {
        return false;
    };
    let thinking = prompt_rules::Thinking {
        enable_thinking: None,
        reasoning_effort,
        continuation,
    };
    // What it thinks by is only asked where it would change the answer.
    let Ok(thinks) = prompt_rules::thinking(format, thinking) else {
        return false;
    };
    let thinks = thinks.unwrap_or_else(|| prompt_rules::default_thinking(format));
    prompt_rules::keeps_answer(format, thinks != prompt_rules::Thinks::Off, tools, follows)
}

/// What a claim hands the request being written.
pub(crate) enum ClaimOutcome {
    /// The lineage's key — reused, or freshly minted and stored — and which
    /// of the lineage's keys it is.
    Claimed(CacheKey, KeyIdentity),
    /// The lineage can no longer send: it was forgotten or retired after the
    /// request was prepared, or its participant answers there with another
    /// model than the request's. Nothing was stored, and the request carries
    /// no key of the lineage's.
    Unsendable,
    /// The request goes out on a client that carries one of the lineage's
    /// keys (`crate::client_pool`), and that key is no longer the one the
    /// rotation rule would send: nothing was stored or stamped, and the
    /// request carries no key of the lineage's. The lineage's next key is
    /// minted on a fresh client, so no connection carries two keys.
    Moved,
}

/// 32 fresh bytes from the operating system's CSPRNG, or `None` when it
/// cannot supply them — in which case the turn sends no key at all rather
/// than a weaker one.
pub(crate) fn mint() -> Option<Zeroizing<[u8; CACHE_KEY_BYTES]>> {
    let mut bytes = Zeroizing::new([0u8; CACHE_KEY_BYTES]);
    getrandom::fill(&mut bytes[..]).ok()?;
    Some(bytes)
}

/// A prefix-cache key in its wire spelling, held for one request.
///
/// Prints redacted; its text is scrubbed on drop. Built only from key bytes,
/// through the shared encoder, so it is always a key the gateway accepts.
pub(crate) struct CacheKey {
    text: Zeroizing<[u8; CACHE_KEY_TEXT_LEN]>,
}

impl CacheKey {
    pub(crate) fn from_bytes(bytes: &[u8; CACHE_KEY_BYTES]) -> Self {
        Self {
            text: Zeroizing::new(encode_cache_key(bytes)),
        }
    }

    /// The key as the request body's `cache_key` carries it.
    pub(crate) fn as_str(&self) -> &str {
        std::str::from_utf8(&self.text[..]).expect("the encoder writes ASCII")
    }
}

impl std::fmt::Debug for CacheKey {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("CacheKey(<redacted>)")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn continuation_message(reasoning: &str, content: &str) -> serde_json::Value {
        serde_json::json!({
            "role": "assistant",
            "reasoning_content": reasoning,
            "content": content,
        })
    }

    const POLICY: PromptCachePolicy = PromptCachePolicy {
        idle_ttl_ms: 900_000,
        max_age_ms: 7_200_000,
    };

    fn stored(model: &str, created_at: i64, last_used_at: i64) -> StoredKeyAge {
        StoredKeyAge {
            model: model.to_string(),
            trust_domain: "d".to_string(),
            created_at,
            last_used_at,
        }
    }

    fn msg(role: &str, content: &str) -> serde_json::Value {
        serde_json::json!({ "role": role, "content": content })
    }

    fn point_for(
        tools: &[serde_json::Value],
        messages: &[serde_json::Value],
        prompt_tokens: i64,
    ) -> ResumePoint {
        ResumePoint {
            prompt_digest: prompt_digest(Wire::Chat, PromptSettings::default(), tools, messages),
            message_count: messages.len() as i64,
            prompt_tokens,
            answer: None,
        }
    }

    #[test]
    fn a_request_that_extends_the_last_one_declares_its_prompt() {
        use eidola_common::engine_protocol::declared_prompt;
        let tools = vec![serde_json::json!({"type": "function", "function": {"name": "t"}})];
        let first = vec![msg("system", "s"), msg("user", "u1")];
        let point = point_for(&tools, &first, 1_000);
        let mut next = first.clone();
        next.push(msg("assistant", "a1"));
        next.push(msg("user", "u2"));
        let added = eidola_common::prompt_charge(&next[2..], None);
        assert_eq!(added.message_count(), 2);
        assert_eq!(
            declaration(&point, PromptSettings::default(), &tools, &next, 0),
            declared_prompt(1_000, added.total_content_bytes(), 2, 0)
        );
        // A regeneration repeats it whole and adds nothing.
        assert_eq!(
            declaration(&point, PromptSettings::default(), &tools, &first, 0),
            declared_prompt(1_000, 0, 0, 0)
        );
    }

    #[test]
    fn anything_but_an_exact_prefix_declares_nothing() {
        let tools = vec![serde_json::json!({"type": "function", "function": {"name": "t"}})];
        let first = vec![msg("system", "s"), msg("user", "u1")];
        let point = point_for(&tools, &first, 1_000);
        // An edited earlier message.
        let edited = vec![msg("system", "s"), msg("user", "u1!"), msg("user", "u2")];
        assert_eq!(
            declaration(&point, PromptSettings::default(), &tools, &edited, 0),
            None
        );
        // Changed tools.
        assert_eq!(
            declaration(&point, PromptSettings::default(), &[], &first, 0),
            None
        );
        // A shorter prompt.
        assert_eq!(
            declaration(&point, PromptSettings::default(), &tools, &first[..1], 0),
            None
        );
        // Too little to declare: nothing at or past a quantum boundary.
        let small = point_for(&tools, &first, 256);
        assert_eq!(
            declaration(&small, PromptSettings::default(), &tools, &first, 0),
            None
        );
    }

    #[test]
    fn a_continuation_declares_its_anchor_and_adds_the_answer() {
        use eidola_common::engine_protocol::declared_prompt;
        let first = vec![msg("system", "s"), msg("user", "u1")];
        let point = point_for(&[], &first, 1_000);
        let mut continued = first.clone();
        continued.push(continuation_message("r", "partial answer"));
        let added = eidola_common::prompt_charge(&continued[2..], None);
        assert_eq!(
            declaration(&point, PromptSettings::default(), &[], &continued, 0),
            declared_prompt(1_000, added.total_content_bytes(), 1, 0)
        );
        // A longer answer, continued again, declares the same anchor; only
        // what is added grows.
        let mut again = first.clone();
        again.push(continuation_message("r", "partial answer, and more of it"));
        let longer = eidola_common::prompt_charge(&again[2..], None);
        let first_decl =
            declaration(&point, PromptSettings::default(), &[], &continued, 0).unwrap();
        let again_decl = declaration(&point, PromptSettings::default(), &[], &again, 0).unwrap();
        assert_eq!(first_decl.cached_tokens, again_decl.cached_tokens);
        assert_eq!(
            Some(again_decl),
            declared_prompt(1_000, longer.total_content_bytes(), 1, 0)
        );
        assert!(again_decl.new_tokens > first_decl.new_tokens);
    }

    /// What a request adds is budgeted at no more than the window leaves: a
    /// large addition to a conversation that fits the window still declares
    /// its anchor, where the byte contract's count alone would pass the
    /// window.
    #[test]
    fn a_large_addition_is_budgeted_at_what_the_window_leaves() {
        let first = vec![msg("system", "s"), msg("user", "u1")];
        let point = point_for(&[], &first, 1_000);
        let mut next = first.clone();
        next.push(msg("user", &"x".repeat(30_000)));
        let free = declaration(&point, PromptSettings::default(), &[], &next, 0).unwrap();
        assert!(free.prompt_limit() > 8_192);
        let bounded = declaration(&point, PromptSettings::default(), &[], &next, 8_192).unwrap();
        assert_eq!(bounded.cached_tokens, free.cached_tokens);
        assert_eq!(bounded.prompt_limit(), 8_192);
        // An anchor the window could not have held declares nothing.
        assert_eq!(
            declaration(&point, PromptSettings::default(), &[], &next, 999),
            None
        );
    }

    #[test]
    fn a_thinking_setting_is_part_of_the_prompt() {
        let first = vec![msg("system", "s"), msg("user", "u")];
        let mut next = first.clone();
        next.push(msg("assistant", "a"));
        next.push(msg("user", "v"));
        let (low, high, on) = (
            serde_json::json!("low"),
            serde_json::json!("high"),
            serde_json::json!(true),
        );
        let effort = |value| PromptSettings {
            enable_thinking: None,
            reasoning_effort: Some(value),
        };
        let point = ResumePoint {
            prompt_digest: prompt_digest(Wire::Chat, effort(&low), &[], &first),
            message_count: 2,
            prompt_tokens: 1_000,
            answer: None,
        };
        assert!(declaration(&point, effort(&low), &[], &next, 0).is_some());
        assert_eq!(declaration(&point, effort(&high), &[], &next, 0), None);
        assert_eq!(
            declaration(&point, PromptSettings::default(), &[], &next, 0),
            None
        );
        // Each member is its own part: a value moved between them is another
        // prompt, and a body's `null` is a member left out.
        let switched = PromptSettings {
            enable_thinking: Some(&low),
            reasoning_effort: None,
        };
        assert_ne!(
            prompt_digest(Wire::Chat, switched, &[], &first),
            point.prompt_digest
        );
        let body = serde_json::json!({"enable_thinking": on, "reasoning_effort": null});
        assert_eq!(
            PromptSettings::of(&body),
            PromptSettings {
                enable_thinking: Some(&on),
                reasoning_effort: None,
            }
        );
    }

    #[test]
    fn a_prompt_digest_moves_with_any_boundary() {
        let none = PromptSettings::default();
        let a = prompt_digest(
            Wire::Chat,
            none,
            &[serde_json::json!("x")],
            &[serde_json::json!("y")],
        );
        let b = prompt_digest(
            Wire::Chat,
            none,
            &[],
            &[serde_json::json!("x"), serde_json::json!("y")],
        );
        assert_ne!(a, b, "a tool moved into the messages is another prompt");
    }

    #[test]
    fn only_a_complete_positive_declaration_is_a_policy() {
        let read = |v: serde_json::Value| PromptCachePolicy::from_catalog(Some(&v));
        assert_eq!(
            read(
                serde_json::json!({"supported": true, "idle_ttl_secs": 900, "max_age_secs": 7200})
            ),
            Some(POLICY)
        );
        assert_eq!(PromptCachePolicy::from_catalog(None), None);
        for leaf in [
            serde_json::json!({"supported": false}),
            serde_json::json!({"supported": false, "idle_ttl_secs": 900, "max_age_secs": 7200}),
            serde_json::json!({"idle_ttl_secs": 900, "max_age_secs": 7200}),
            serde_json::json!({"supported": "true", "idle_ttl_secs": 900, "max_age_secs": 7200}),
            serde_json::json!({"supported": true}),
            serde_json::json!({"supported": true, "idle_ttl_secs": 900}),
            serde_json::json!({"supported": true, "max_age_secs": 7200}),
            serde_json::json!({"supported": true, "idle_ttl_secs": 0, "max_age_secs": 7200}),
            serde_json::json!({"supported": true, "idle_ttl_secs": 900, "max_age_secs": 0}),
            serde_json::json!({"supported": true, "idle_ttl_secs": -1, "max_age_secs": 7200}),
            serde_json::json!({"supported": true, "idle_ttl_secs": 1.5, "max_age_secs": 7200}),
            serde_json::json!({"supported": true, "idle_ttl_secs": "900", "max_age_secs": 7200}),
            serde_json::json!(true),
            serde_json::json!(null),
        ] {
            assert_eq!(read(leaf.clone()), None, "{leaf}");
        }
    }

    #[test]
    fn an_enormous_bound_saturates_rather_than_wrapping() {
        let leaf = serde_json::json!({
            "supported": true, "idle_ttl_secs": u64::MAX, "max_age_secs": i64::MAX as u64
        });
        // u64::MAX does not fit i64: no policy. i64::MAX seconds saturates.
        assert_eq!(PromptCachePolicy::from_catalog(Some(&leaf)), None);
        let leaf = serde_json::json!({
            "supported": true, "idle_ttl_secs": i64::MAX as u64, "max_age_secs": i64::MAX as u64
        });
        let policy = PromptCachePolicy::from_catalog(Some(&leaf)).unwrap();
        assert_eq!(policy.idle_ttl_ms, i64::MAX);
    }

    #[test]
    fn a_key_inside_every_bound_is_reused() {
        let s = stored("m", 1_000, 2_000);
        assert_eq!(decide(Some(&s), "m", "d", &POLICY, 2_000), Claim::Reuse);
        assert_eq!(
            decide(Some(&s), "m", "d", &POLICY, 2_000 + POLICY.idle_ttl_ms - 1),
            Claim::Reuse
        );
    }

    #[test]
    fn no_key_or_another_models_key_mints() {
        assert_eq!(decide(None, "m", "d", &POLICY, 5_000), Claim::Mint);
        let s = stored("other", 1_000, 2_000);
        assert_eq!(decide(Some(&s), "m", "d", &POLICY, 2_000), Claim::Mint);
    }

    #[test]
    fn a_key_is_bound_to_the_weights_where_they_are_known() {
        let h1 = "1".repeat(64);
        let h2 = "2".repeat(64);
        assert_eq!(key_model("tag", None), "tag");
        assert_eq!(key_model("tag", Some(&h1)), format!("sha256:{h1}"));
        assert_ne!(key_model("tag", Some(&h1)), key_model("tag", Some(&h2)));
        let s = stored(&key_model("tag", Some(&h1)), 1_000, 2_000);
        let claim =
            |hash: &str| decide(Some(&s), &key_model("tag", Some(hash)), "d", &POLICY, 2_000);
        assert_eq!(claim(&h1), Claim::Reuse);
        assert_eq!(claim(&h2), Claim::Mint, "a tag that moved rotates the key");
    }

    #[test]
    fn another_trust_domains_key_mints() {
        let s = stored("m", 1_000, 2_000);
        assert_eq!(decide(Some(&s), "m", "d", &POLICY, 2_000), Claim::Reuse);
        assert_eq!(decide(Some(&s), "m", "e", &POLICY, 2_000), Claim::Mint);
    }

    #[test]
    fn a_trust_domain_names_the_whole_bundle() {
        let base = trust_domain("eidola", "https://a", "[]", None, None, "direct");
        assert_eq!(
            base,
            trust_domain("eidola", "https://a", "[]", None, None, "direct")
        );
        for other in [
            trust_domain("eidola", "https://b", "[]", None, None, "direct"),
            trust_domain("eidola", "https://a", "[1]", None, None, "direct"),
            trust_domain("eidola", "https://a", "[]", Some(""), None, "direct"),
            trust_domain("eidola", "https://a", "[]", None, Some("ask"), "direct"),
            trust_domain("eidola", "https://a", "[]", Some("ask"), None, "direct"),
            trust_domain("eidola", "https://a", "[]", None, None, "tor"),
            trust_domain("gateway-2", "https://a", "[]", None, None, "direct"),
        ] {
            assert_ne!(base, other);
        }
        // Length-prefixed: moving a boundary changes the digest.
        assert_ne!(
            trust_domain("eidola", "https://ab", "c", None, None, "direct"),
            trust_domain("eidola", "https://a", "bc", None, None, "direct")
        );
    }

    #[test]
    fn idleness_reaching_the_ttl_mints() {
        let s = stored("m", 1_000, 2_000);
        assert_eq!(
            decide(Some(&s), "m", "d", &POLICY, 2_000 + POLICY.idle_ttl_ms),
            Claim::Mint
        );
    }

    #[test]
    fn age_reaching_the_maximum_mints_however_busy() {
        // Used a moment ago, but born max_age ago.
        let now = 10_000_000;
        let s = stored("m", now - POLICY.max_age_ms, now - 1);
        assert_eq!(decide(Some(&s), "m", "d", &POLICY, now), Claim::Mint);
        let s = stored("m", now - POLICY.max_age_ms + 1, now - 1);
        assert_eq!(decide(Some(&s), "m", "d", &POLICY, now), Claim::Reuse);
    }

    #[test]
    fn a_clock_that_disagrees_with_itself_mints() {
        let s = stored("m", 1_000, 2_000);
        // Set back past the last use, and past the birth.
        assert_eq!(decide(Some(&s), "m", "d", &POLICY, 1_999), Claim::Mint);
        assert_eq!(decide(Some(&s), "m", "d", &POLICY, 999), Claim::Mint);
        // A stored row whose last use precedes its birth.
        let s = stored("m", 2_000, 1_000);
        assert_eq!(decide(Some(&s), "m", "d", &POLICY, 2_500), Claim::Mint);
    }

    #[test]
    fn minted_keys_are_fresh_and_spell_canonically() {
        let a = mint().expect("the OS supplies randomness");
        let b = mint().expect("the OS supplies randomness");
        assert_ne!(&a[..], &b[..]);
        let key = CacheKey::from_bytes(&a);
        assert!(eidola_common::engine_protocol::is_cache_key_text(
            key.as_str()
        ));
    }

    #[test]
    fn a_key_never_prints() {
        let key = CacheKey::from_bytes(&[7; CACHE_KEY_BYTES]);
        let printed = format!("{key:?}");
        assert_eq!(printed, "CacheKey(<redacted>)");
        assert!(!printed.contains(key.as_str()));
    }
}
