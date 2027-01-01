//! The prefix-cache keys the local inference proxy sends on a downstream
//! tool's behalf.
//!
//! A tool reaching Eidola through the proxy has no space and no participant,
//! so the app's own lineage (one participant answering in one space,
//! [`crate::prefix_cache`]) does not exist for it. What it has instead is a
//! request: who sent it (the proxy key the tool authenticated with), which
//! model it names, what it calls its cache (`prompt_cache_key`, the OpenAI
//! field), and how its prompt begins. A **proxy lineage** is those four
//! together ([`ProxyLineage`]):
//!
//! - **the proxy key**, so two tools never share a lineage, whatever they call
//!   their caches;
//! - **the model the caller named**, so a request to another model is another
//!   lineage, as a participant's model change is (the key is bound to the
//!   weights besides: a followed tag that moves mints a new key);
//! - **the caller's `prompt_cache_key`**, digested, or nothing when it sent
//!   none and its key permits keying such requests
//!   (`crate::proxy::ProxyCaller::auto_prompt_cache`);
//! - **the head of its prompt**: its `tools` and its first message. A cache
//!   is reused only over a true prefix, and two prompts that differ there
//!   share almost nothing an engine could reuse, so splitting them costs no
//!   reuse — and it keeps a caller that sends one cache key for everything
//!   from linking requests that could never benefit from sharing it.
//!
//! The caller's value never travels. Each lineage owns a key of 32 bytes from
//! the OS CSPRNG, as an app lineage does, judged by the same rotation rule
//! ([`crate::prefix_cache::decide`]) at the same moment — when the request's
//! body is first asked for, after its connection is open and attested — so a
//! caller that sends one value for days is linkable only within one key's
//! window, exactly as a conversation is.
//!
//! **Held in memory only.** Nothing here is written to disk: a restart costs
//! each lineage one cache miss, and there is nothing to overwrite or scrub
//! after a key is gone. The store is bounded ([`MAX_LINEAGES`],
//! [`MAX_LINEAGES_PER_KEY`]); a lineage it has to drop costs one miss, never
//! a key past its window.
//!
//! Each lineage also keeps the requests it may declare a cached prefix from
//! ([`crate::prefix_cache::ResumePoint`]: its **anchors**). An app lineage
//! keeps one; a proxy lineage keeps a few ([`MAX_ANCHORS`]), because a tool's
//! lineage is the tool's choice and may interleave conversations that share a
//! head (a coding agent's parallel sessions, its subagents), each of whose
//! last requests the engine holds under the one key.

#![cfg_attr(not(feature = "desktop"), allow(dead_code))]

use std::collections::{HashMap, VecDeque};
use std::sync::Mutex;

use serde_json::Value;
use zeroize::Zeroizing;

use eidola_common::engine_protocol::{CACHE_KEY_BYTES, CachedPrefix};

use crate::prefix_cache::{
    CacheKey, CacheScope, Claim, ClaimOutcome, KeyIdentity, ResumePoint, StoredKeyAge, decide, mint,
};

/// The most lineages the store holds at once, across every proxy key.
pub(crate) const MAX_LINEAGES: usize = 512;

/// The most lineages one proxy key holds at once.
pub(crate) const MAX_LINEAGES_PER_KEY: usize = 128;

/// The most anchors one lineage keeps.
pub(crate) const MAX_ANCHORS: usize = 8;

/// The scope a proxied request's prefix-cache key belongs to. See the module
/// documentation for why each member is here.
#[derive(Clone, PartialEq, Eq, Hash)]
pub(crate) struct ProxyLineage {
    /// The proxy key's row id.
    pub proxy_key_id: String,
    /// The backend the request was routed to.
    pub backend_id: String,
    /// The model as the caller named it, canonical (`<model>@<backend>`).
    pub model: String,
    /// [`caller_key_digest`] of the caller's `prompt_cache_key`; `None` for
    /// a request that sent none.
    pub caller_key: Option<[u8; 32]>,
    /// [`head_digest`] of the request's `tools` and first message.
    pub head: [u8; 32],
}

impl std::fmt::Debug for ProxyLineage {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ProxyLineage")
            .field("proxy_key_id", &self.proxy_key_id)
            .field("backend_id", &self.backend_id)
            .field("model", &self.model)
            .field("caller_key", &self.caller_key.is_some())
            .finish_non_exhaustive()
    }
}

impl ProxyLineage {
    /// The lineage of a request authenticated by the proxy key
    /// `proxy_key_id` to `model` on `backend_id`, or `None` when the request
    /// is not keyed: it sent no `prompt_cache_key` (or an empty one) and its
    /// proxy key does not key such requests (`auto_prompt_cache`).
    pub(crate) fn of(
        proxy_key_id: &str,
        auto_prompt_cache: bool,
        backend_id: &str,
        model: &str,
        prompt_cache_key: Option<&str>,
        tools: &[Value],
        messages: &[Value],
    ) -> Option<Self> {
        let caller_key = prompt_cache_key.filter(|k| !k.is_empty());
        if caller_key.is_none() && !auto_prompt_cache {
            return None;
        }
        Some(Self {
            proxy_key_id: proxy_key_id.to_string(),
            backend_id: backend_id.to_string(),
            model: model.to_string(),
            caller_key: caller_key.map(caller_key_digest),
            head: head_digest(tools, messages),
        })
    }
}

/// A caller's `prompt_cache_key`, as the store indexes it: a domain-separated,
/// length-prefixed SHA-256, so a value of any length costs the same and the
/// caller's text is not what the store holds.
pub(crate) fn caller_key_digest(key: &str) -> [u8; 32] {
    use sha2::{Digest, Sha256};
    let mut h = Sha256::new();
    h.update(b"eidola/proxy/prompt-cache-key/v1");
    h.update((key.len() as u64).to_be_bytes());
    h.update(key.as_bytes());
    h.finalize().into()
}

/// The head of a request's prompt: its `tools` and its first message, each in
/// its JSON serialization, domain-separated and length-prefixed. A request
/// with no messages has a head of its tools alone.
pub(crate) fn head_digest(tools: &[Value], messages: &[Value]) -> [u8; 32] {
    use sha2::{Digest, Sha256};
    let mut h = Sha256::new();
    h.update(b"eidola/proxy/lineage-head/v1");
    h.update((tools.len() as u64).to_be_bytes());
    for part in tools.iter().chain(messages.first()) {
        let bytes = serde_json::to_vec(part).expect("a JSON value serializes");
        h.update((bytes.len() as u64).to_be_bytes());
        h.update(&bytes);
    }
    h.finalize().into()
}

/// One lineage's key and what it may declare.
struct Entry {
    key: Zeroizing<[u8; CACHE_KEY_BYTES]>,
    age: StoredKeyAge,
    identity: KeyIdentity,
    policy: crate::prefix_cache::PromptCachePolicy,
    /// Most recent first.
    anchors: VecDeque<ResumePoint>,
}

impl Entry {
    /// Whether the rotation rule keeps this entry's key at `at`, for
    /// `key_model` under `scope`.
    fn holds(&self, key_model: &str, scope: &CacheScope, at: i64) -> bool {
        decide(
            Some(&self.age),
            key_model,
            &scope.trust_domain,
            &scope.policy,
            at,
        ) == Claim::Reuse
    }

    /// Whether the key has passed its own bounds at `now`, whatever request
    /// asks: what the store sweeps by.
    fn expired(&self, now: i64) -> bool {
        decide(
            Some(&self.age),
            &self.age.model,
            &self.age.trust_domain,
            &self.policy,
            now,
        ) != Claim::Reuse
    }
}

#[derive(Default)]
struct State {
    entries: HashMap<ProxyLineage, Entry>,
    /// Moved by every forget, so a request prepared before one claims
    /// nothing after it ([`ClaimOutcome::Unsendable`]).
    epoch: u64,
    /// The last key generation handed out, across the store: a key's
    /// identity is never reused.
    generation: i64,
}

/// Every proxy lineage's key, in memory.
#[derive(Default)]
pub(crate) struct ProxyCacheStore {
    state: Mutex<State>,
}

impl ProxyCacheStore {
    fn state(&self) -> std::sync::MutexGuard<'_, State> {
        self.state.lock().expect("proxy cache store lock poisoned")
    }

    /// The store's epoch, read when a request is prepared and handed back to
    /// its claim.
    pub(crate) fn epoch(&self) -> u64 {
        self.state().epoch
    }

    /// Claim `lineage`'s key for a request sent now: the rotation rule, the
    /// app's claim ([`crate::db::claim_prefix_cache_key`]) in memory.
    ///
    /// A request prepared at an earlier `epoch` than the store's gets nothing
    /// ([`ClaimOutcome::Unsendable`]). A request on a client that carries one
    /// of the lineage's keys (`carrying`) is handed that key or nothing
    /// ([`ClaimOutcome::Moved`]). Otherwise the stored key is reused while the
    /// rotation rule keeps it, and a fresh one minted when it does not —
    /// clearing every anchor, since nothing the old key left is reachable
    /// under the new one. **The claim is the use**: it stamps the key's last
    /// use at `now`. `None` only when a fresh key was due and the OS supplied
    /// no randomness.
    pub(crate) fn claim(
        &self,
        lineage: &ProxyLineage,
        key_model: &str,
        scope: &CacheScope,
        epoch: u64,
        carrying: Option<KeyIdentity>,
        now: i64,
    ) -> Option<ClaimOutcome> {
        let mut state = self.state();
        if state.epoch != epoch {
            return Some(ClaimOutcome::Unsendable);
        }
        state.entries.retain(|_, entry| !entry.expired(now));
        let held = state
            .entries
            .get(lineage)
            .filter(|entry| entry.holds(key_model, scope, now))
            .map(|entry| entry.identity);
        if let Some(carrying) = carrying
            && held != Some(carrying)
        {
            return Some(ClaimOutcome::Moved);
        }
        if held.is_some() {
            let entry = state.entries.get_mut(lineage).expect("held above");
            entry.age.last_used_at = now;
            return Some(ClaimOutcome::Claimed(
                CacheKey::from_bytes(&entry.key),
                entry.identity,
            ));
        }
        let key = mint()?;
        state.generation = state.generation.saturating_add(1);
        let identity = KeyIdentity {
            generation: state.generation,
            created_at: now,
        };
        if !state.entries.contains_key(lineage) {
            make_room(&mut state.entries, &lineage.proxy_key_id);
        }
        let claimed = CacheKey::from_bytes(&key);
        state.entries.insert(
            lineage.clone(),
            Entry {
                key,
                age: StoredKeyAge {
                    model: key_model.to_string(),
                    trust_domain: scope.trust_domain.clone(),
                    created_at: now,
                    last_used_at: now,
                },
                identity,
                policy: scope.policy,
                anchors: VecDeque::new(),
            },
        );
        Some(ClaimOutcome::Claimed(claimed, identity))
    }

    /// Whether `identity` is still `lineage`'s key and the rotation rule
    /// would keep it for a request at `at`: what a pooled client
    /// ([`crate::client_pool`]) is held to.
    pub(crate) fn holds(
        &self,
        lineage: &ProxyLineage,
        identity: KeyIdentity,
        key_model: &str,
        scope: &CacheScope,
        at: i64,
    ) -> bool {
        self.state()
            .entries
            .get(lineage)
            .is_some_and(|entry| entry.identity == identity && entry.holds(key_model, scope, at))
    }

    /// The cached prefix a request of `lineage` over `settings`, `tools` and
    /// `messages` may declare, or `None`: the lineage's key must still hold at `now`
    /// (the caller's clock, advanced by its client's send margin), and
    /// the request must begin with exactly one of its anchors' prompts
    /// ([`crate::prefix_cache::declaration`]). Of several that it begins
    /// with, the one that declares the most.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn declaration(
        &self,
        lineage: &ProxyLineage,
        key_model: &str,
        scope: &CacheScope,
        now: i64,
        settings: crate::prefix_cache::PromptSettings<'_>,
        tools: &[Value],
        messages: &[Value],
        context_length: u64,
    ) -> Option<CachedPrefix> {
        let state = self.state();
        let entry = state
            .entries
            .get(lineage)
            .filter(|entry| entry.holds(key_model, scope, now))?;
        entry
            .anchors
            .iter()
            .filter_map(|point| {
                crate::prefix_cache::declaration(point, settings, tools, messages, context_length)
            })
            .max_by_key(|prefix| prefix.cached_tokens)
    }

    /// Keep `point` as one of `lineage`'s anchors, **against the key that
    /// carried the request it describes**: a no-op when `identity` is no
    /// longer the lineage's key. The most recent first; an anchor with the
    /// same prompt is replaced, and the oldest past [`MAX_ANCHORS`] dropped.
    pub(crate) fn note_answered(
        &self,
        lineage: &ProxyLineage,
        identity: KeyIdentity,
        point: ResumePoint,
    ) {
        let mut state = self.state();
        let Some(entry) = state
            .entries
            .get_mut(lineage)
            .filter(|entry| entry.identity == identity)
        else {
            return;
        };
        entry
            .anchors
            .retain(|kept| kept.prompt_digest != point.prompt_digest);
        entry.anchors.push_front(point);
        entry.anchors.truncate(MAX_ANCHORS);
    }

    /// Forget every anchor of `lineage`: the engine refused a declaration
    /// made from one, so none of them is known to be held any more.
    pub(crate) fn forget_anchors(&self, lineage: &ProxyLineage) {
        if let Some(entry) = self.state().entries.get_mut(lineage) {
            entry.anchors.clear();
        }
    }

    /// Forget every lineage `which` names, and move the epoch, so a request
    /// prepared before the forget claims nothing after it. The keys are
    /// zeroed as they drop.
    pub(crate) fn forget(&self, which: impl Fn(&ProxyLineage) -> bool) {
        let mut state = self.state();
        state.entries.retain(|lineage, _| !which(lineage));
        state.epoch = state.epoch.wrapping_add(1);
    }

    /// How many lineages hold a key now.
    #[cfg(any(test, feature = "test-support"))]
    pub(crate) fn len(&self) -> usize {
        self.state().entries.len()
    }
}

/// Make room for one more lineage of `proxy_key_id`: drop that key's least
/// recently used lineage when it holds [`MAX_LINEAGES_PER_KEY`], and the
/// store's when it holds [`MAX_LINEAGES`]. A dropped lineage's next request
/// mints a fresh key, which costs one cache miss.
fn make_room(entries: &mut HashMap<ProxyLineage, Entry>, proxy_key_id: &str) {
    let least_recent = |entries: &HashMap<ProxyLineage, Entry>, own_key_only: bool| {
        entries
            .iter()
            .filter(|(lineage, _)| !own_key_only || lineage.proxy_key_id == proxy_key_id)
            .min_by_key(|(_, entry)| entry.age.last_used_at)
            .map(|(lineage, _)| lineage.clone())
    };
    let own = entries
        .keys()
        .filter(|lineage| lineage.proxy_key_id == proxy_key_id)
        .count();
    if own >= MAX_LINEAGES_PER_KEY
        && let Some(lineage) = least_recent(entries, true)
    {
        entries.remove(&lineage);
    }
    if entries.len() >= MAX_LINEAGES
        && let Some(lineage) = least_recent(entries, false)
    {
        entries.remove(&lineage);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::prefix_cache::{PromptCachePolicy, PromptSettings, prompt_digest};

    const POLICY: PromptCachePolicy = PromptCachePolicy {
        idle_ttl_ms: 900_000,
        max_age_ms: 7_200_000,
    };

    fn scope() -> CacheScope {
        CacheScope {
            policy: POLICY,
            trust_domain: "d".into(),
            backend_id: "eidola".into(),
        }
    }

    fn msg(role: &str, content: &str) -> Value {
        serde_json::json!({ "role": role, "content": content })
    }

    fn lineage(key: Option<&str>, first: &str) -> ProxyLineage {
        ProxyLineage::of("k", true, "eidola", "m", key, &[], &[msg("system", first)])
            .expect("keyed")
    }

    fn claimed(claim: Option<ClaimOutcome>) -> (String, KeyIdentity) {
        match claim {
            Some(ClaimOutcome::Claimed(key, identity)) => (key.as_str().to_string(), identity),
            _ => panic!("expected a claimed key"),
        }
    }

    #[test]
    fn a_request_without_a_cache_key_is_keyed_only_where_its_proxy_key_says() {
        let messages = [msg("system", "s")];
        assert!(ProxyLineage::of("k", false, "eidola", "m", None, &[], &messages).is_none());
        assert!(ProxyLineage::of("k", false, "eidola", "m", Some(""), &[], &messages).is_none());
        assert!(ProxyLineage::of("k", false, "eidola", "m", Some("c"), &[], &messages).is_some());
        assert!(ProxyLineage::of("k", true, "eidola", "m", None, &[], &messages).is_some());
    }

    #[test]
    fn a_lineage_is_split_by_every_member() {
        let base = lineage(Some("c"), "s");
        assert_eq!(base, lineage(Some("c"), "s"));
        assert_ne!(base, lineage(Some("other"), "s"), "another cache key");
        assert_ne!(base, lineage(None, "s"), "no cache key");
        assert_ne!(base, lineage(Some("c"), "another head"), "another head");
        let mut other_key = base.clone();
        other_key.proxy_key_id = "k2".into();
        assert_ne!(base, other_key, "another proxy key");
        // What follows the first message is not the head.
        let longer = ProxyLineage::of(
            "k",
            true,
            "eidola",
            "m",
            Some("c"),
            &[],
            &[msg("system", "s"), msg("user", "u")],
        )
        .unwrap();
        assert_eq!(base, longer);
        // Tools are.
        let tooled = ProxyLineage::of(
            "k",
            true,
            "eidola",
            "m",
            Some("c"),
            &[serde_json::json!({"type": "function"})],
            &[msg("system", "s")],
        )
        .unwrap();
        assert_ne!(base, tooled);
    }

    #[test]
    fn a_lineage_never_prints_its_digests() {
        let printed = format!("{:?}", lineage(Some("secretive"), "s"));
        assert!(!printed.contains("secretive"));
        assert!(!printed.contains("head"), "{printed}");
    }

    #[test]
    fn a_key_is_reused_within_its_bounds_and_rotated_past_them() {
        let store = ProxyCacheStore::default();
        let l = lineage(Some("c"), "s");
        let epoch = store.epoch();
        let (first, id1) = claimed(store.claim(&l, "w", &scope(), epoch, None, 1_000));
        let (again, id2) = claimed(store.claim(&l, "w", &scope(), epoch, None, 2_000));
        assert_eq!(first, again);
        assert_eq!(id1, id2);
        // Idle past the TTL.
        let (rotated, id3) =
            claimed(store.claim(&l, "w", &scope(), epoch, None, 2_000 + POLICY.idle_ttl_ms));
        assert_ne!(first, rotated);
        assert_ne!(id1, id3);
        // Other weights, another trust domain.
        let (moved, _) = claimed(store.claim(
            &l,
            "w2",
            &scope(),
            epoch,
            None,
            2_000 + POLICY.idle_ttl_ms + 1,
        ));
        assert_ne!(rotated, moved);
        let other = CacheScope {
            trust_domain: "e".into(),
            ..scope()
        };
        let (crossed, _) = claimed(store.claim(
            &l,
            "w2",
            &other,
            epoch,
            None,
            2_000 + POLICY.idle_ttl_ms + 2,
        ));
        assert_ne!(moved, crossed);
    }

    #[test]
    fn a_key_is_retired_at_its_maximum_age_however_busy() {
        let store = ProxyCacheStore::default();
        let l = lineage(Some("c"), "s");
        let epoch = store.epoch();
        let (first, _) = claimed(store.claim(&l, "w", &scope(), epoch, None, 0));
        let mut now = 0;
        while now + 60_000 < POLICY.max_age_ms {
            now += 60_000;
            let (k, _) = claimed(store.claim(&l, "w", &scope(), epoch, None, now));
            assert_eq!(k, first);
        }
        let (last, _) = claimed(store.claim(&l, "w", &scope(), epoch, None, POLICY.max_age_ms));
        assert_ne!(last, first);
    }

    #[test]
    fn a_client_carrying_another_key_is_handed_none() {
        let store = ProxyCacheStore::default();
        let l = lineage(Some("c"), "s");
        let epoch = store.epoch();
        let (_, id) = claimed(store.claim(&l, "w", &scope(), epoch, None, 1_000));
        assert!(matches!(
            store.claim(&l, "w", &scope(), epoch, Some(id), 2_000),
            Some(ClaimOutcome::Claimed(..))
        ));
        // The key rotates; a client still carrying the old one gets nothing.
        let late = 2_000 + POLICY.idle_ttl_ms;
        assert!(matches!(
            store.claim(&l, "w", &scope(), epoch, Some(id), late),
            Some(ClaimOutcome::Moved)
        ));
        assert!(!store.holds(&l, id, "w", &scope(), late));
    }

    #[test]
    fn a_forget_retires_its_lineages_and_every_claim_prepared_before_it() {
        let store = ProxyCacheStore::default();
        let a = lineage(Some("a"), "s");
        let b = lineage(Some("b"), "s");
        let epoch = store.epoch();
        let (_, ida) = claimed(store.claim(&a, "w", &scope(), epoch, None, 1_000));
        let (_, idb) = claimed(store.claim(&b, "w", &scope(), epoch, None, 1_000));
        store.forget(|l| l.caller_key == a.caller_key);
        assert!(!store.holds(&a, ida, "w", &scope(), 1_001));
        assert!(store.holds(&b, idb, "w", &scope(), 1_001));
        assert!(matches!(
            store.claim(&b, "w", &scope(), epoch, None, 1_002),
            Some(ClaimOutcome::Unsendable)
        ));
        assert!(matches!(
            store.claim(&b, "w", &scope(), store.epoch(), None, 1_002),
            Some(ClaimOutcome::Claimed(..))
        ));
    }

    #[test]
    fn a_lineage_declares_from_whichever_anchor_its_prompt_extends() {
        let store = ProxyCacheStore::default();
        let l = lineage(None, "s");
        let (_, id) = claimed(store.claim(&l, "w", &scope(), store.epoch(), None, 1_000));
        let one = vec![msg("system", "s"), msg("user", "first session")];
        let two = vec![msg("system", "s"), msg("user", "second session")];
        for (messages, tokens) in [(&one, 1_000), (&two, 2_000)] {
            store.note_answered(
                &l,
                id,
                ResumePoint {
                    prompt_digest: prompt_digest(
                        crate::turn_items::Wire::Chat,
                        PromptSettings::default(),
                        &[],
                        messages,
                    ),
                    message_count: messages.len() as i64,
                    prompt_tokens: tokens,
                    answer: None,
                },
            );
        }
        let extend = |base: &Vec<Value>| {
            let mut next = base.clone();
            next.push(msg("assistant", "a"));
            next.push(msg("user", "more"));
            next
        };
        let first = store
            .declaration(
                &l,
                "w",
                &scope(),
                1_001,
                PromptSettings::default(),
                &[],
                &extend(&one),
                0,
            )
            .expect("the first session's anchor");
        let second = store
            .declaration(
                &l,
                "w",
                &scope(),
                1_001,
                PromptSettings::default(),
                &[],
                &extend(&two),
                0,
            )
            .expect("the second session's anchor");
        assert!(second.cached_tokens > first.cached_tokens);
        assert!(
            store
                .declaration(
                    &l,
                    "w",
                    &scope(),
                    1_001,
                    PromptSettings::default(),
                    &[],
                    &[msg("system", "s")],
                    0
                )
                .is_none(),
            "a prompt extending no anchor declares nothing"
        );
        // Past the key's window nothing is declared.
        assert!(
            store
                .declaration(
                    &l,
                    "w",
                    &scope(),
                    1_000 + POLICY.idle_ttl_ms,
                    PromptSettings::default(),
                    &[],
                    &extend(&one),
                    0
                )
                .is_none()
        );
        store.forget_anchors(&l);
        assert!(
            store
                .declaration(
                    &l,
                    "w",
                    &scope(),
                    1_001,
                    PromptSettings::default(),
                    &[],
                    &extend(&one),
                    0
                )
                .is_none()
        );
    }

    #[test]
    fn an_anchor_is_kept_only_against_the_key_that_carried_it() {
        let store = ProxyCacheStore::default();
        let l = lineage(None, "s");
        let (_, old) = claimed(store.claim(&l, "w", &scope(), store.epoch(), None, 1_000));
        let late = 1_000 + POLICY.idle_ttl_ms;
        let (_, new) = claimed(store.claim(&l, "w", &scope(), store.epoch(), None, late));
        let messages = vec![msg("system", "s"), msg("user", "u")];
        let point = ResumePoint {
            prompt_digest: prompt_digest(
                crate::turn_items::Wire::Chat,
                PromptSettings::default(),
                &[],
                &messages,
            ),
            message_count: 2,
            prompt_tokens: 1_000,
            answer: None,
        };
        store.note_answered(&l, old, point.clone());
        let mut next = messages.clone();
        next.push(msg("user", "more"));
        assert!(
            store
                .declaration(
                    &l,
                    "w",
                    &scope(),
                    late + 1,
                    PromptSettings::default(),
                    &[],
                    &next,
                    0
                )
                .is_none(),
            "an answer under the retired key is no anchor for its successor"
        );
        store.note_answered(&l, new, point);
        assert!(
            store
                .declaration(
                    &l,
                    "w",
                    &scope(),
                    late + 1,
                    PromptSettings::default(),
                    &[],
                    &next,
                    0
                )
                .is_some()
        );
    }

    #[test]
    fn anchors_are_bounded_and_most_recent_first() {
        let store = ProxyCacheStore::default();
        let l = lineage(None, "s");
        let (_, id) = claimed(store.claim(&l, "w", &scope(), store.epoch(), None, 1_000));
        let sessions: Vec<Vec<Value>> = (0..MAX_ANCHORS + 2)
            .map(|i| vec![msg("system", "s"), msg("user", &format!("session {i}"))])
            .collect();
        for messages in &sessions {
            store.note_answered(
                &l,
                id,
                ResumePoint {
                    prompt_digest: prompt_digest(
                        crate::turn_items::Wire::Chat,
                        PromptSettings::default(),
                        &[],
                        messages,
                    ),
                    message_count: 2,
                    prompt_tokens: 1_000,
                    answer: None,
                },
            );
        }
        let declares = |messages: &Vec<Value>| {
            let mut next = messages.clone();
            next.push(msg("user", "more"));
            store
                .declaration(
                    &l,
                    "w",
                    &scope(),
                    1_001,
                    PromptSettings::default(),
                    &[],
                    &next,
                    0,
                )
                .is_some()
        };
        assert!(!declares(&sessions[0]), "the oldest was dropped");
        assert!(!declares(&sessions[1]));
        assert!(declares(&sessions[2]));
        assert!(declares(&sessions[MAX_ANCHORS + 1]));
    }

    #[test]
    fn the_store_is_bounded_per_key_and_overall() {
        let store = ProxyCacheStore::default();
        let epoch = store.epoch();
        for i in 0..MAX_LINEAGES_PER_KEY + 5 {
            let l = lineage(Some(&format!("c{i}")), "s");
            claimed(store.claim(&l, "w", &scope(), epoch, None, 1_000 + i as i64));
        }
        assert_eq!(store.len(), MAX_LINEAGES_PER_KEY);
        // The least recently used went first.
        let first = lineage(Some("c0"), "s");
        let state = store.state();
        assert!(!state.entries.contains_key(&first));
        drop(state);
        for k in 0..MAX_LINEAGES / MAX_LINEAGES_PER_KEY + 1 {
            let key_id = format!("key{k}");
            for i in 0..MAX_LINEAGES_PER_KEY {
                let l = ProxyLineage::of(
                    &key_id,
                    true,
                    "eidola",
                    "m",
                    Some(&format!("c{i}")),
                    &[],
                    &[msg("system", "s")],
                )
                .unwrap();
                // The clock only moves forward: an entry last used "later"
                // than now is one the rotation rule retires.
                let now = 10_000 + (k * MAX_LINEAGES_PER_KEY + i) as i64;
                claimed(store.claim(&l, "w", &scope(), epoch, None, now));
            }
        }
        assert_eq!(store.len(), MAX_LINEAGES);
    }

    #[test]
    fn an_expired_lineage_is_swept_at_the_next_claim() {
        let store = ProxyCacheStore::default();
        let epoch = store.epoch();
        claimed(store.claim(&lineage(Some("a"), "s"), "w", &scope(), epoch, None, 1_000));
        assert_eq!(store.len(), 1);
        claimed(store.claim(
            &lineage(Some("b"), "s"),
            "w",
            &scope(),
            epoch,
            None,
            1_000 + POLICY.idle_ttl_ms,
        ));
        assert_eq!(store.len(), 1, "the idle lineage's key is gone");
    }
}
