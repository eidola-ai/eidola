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
//! - **the head of its prompt**: its `tools` and its first item. A cache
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
//!
//! An anchor also keeps the **token lengths** of its prompt's and its answer's
//! items ([`eidola_common::items::TokenLengths`]), which an engine gives with an
//! answer whose text alone does not encode to the tokens it generated. No API a
//! tool speaks has a place for them, so they are put back here where the tool
//! sends the same items again ([`ProxyCacheStore::restore`]): the model is then
//! shown its answer as it wrote it, and the request may declare a prefix that
//! reaches past it. So are a call's `arguments`, which a tool that reads them
//! may send back as the same JSON written its own way: the anchor keeps the
//! model's own text of them. Both live as long as the anchor does, and all of
//! them together are bounded ([`MAX_KEPT_GENERATED`]).

#![cfg_attr(not(feature = "desktop"), allow(dead_code))]

use std::collections::{HashMap, VecDeque};
use std::sync::Mutex;

use serde_json::Value;
use zeroize::Zeroizing;

use eidola_common::engine_protocol::{CACHE_KEY_BYTES, CachedPrefix};
use eidola_common::items::{Item, TokenLengths};

use crate::prefix_cache::{
    CacheKey, CacheScope, Claim, ClaimOutcome, KeyIdentity, ResumePoint, StoredKeyAge, decide, mint,
};
use crate::turn_items::{set_incomplete, set_tokens};

/// The most lineages the store holds at once, across every proxy key.
pub(crate) const MAX_LINEAGES: usize = 512;

/// The most lineages one proxy key holds at once.
pub(crate) const MAX_LINEAGES_PER_KEY: usize = 128;

/// The most anchors one lineage keeps.
pub(crate) const MAX_ANCHORS: usize = 8;

/// The most bytes the store keeps of token lengths and arguments, and of the
/// entries that hold them, across every lineage: lengths are about a byte for
/// each token of an answer that has any.
pub(crate) const MAX_KEPT_GENERATED: usize = 16 << 20;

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
    /// [`head_digest`] of the request's `tools` and first item.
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
        first: Option<&Value>,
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
            head: head_digest(tools, first),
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

/// The head of a request's prompt: its `tools` and its `first` item, each in
/// its JSON serialization, domain-separated and length-prefixed.
pub(crate) fn head_digest(tools: &[Value], first: Option<&Value>) -> [u8; 32] {
    use sha2::{Digest, Sha256};
    let mut h = Sha256::new();
    h.update(b"eidola/proxy/lineage-head/v1");
    h.update((tools.len() as u64).to_be_bytes());
    for part in tools.iter().chain(first) {
        let bytes = serde_json::to_vec(part).expect("a JSON value serializes");
        h.update((bytes.len() as u64).to_be_bytes());
        h.update(&bytes);
    }
    h.finalize().into()
}

/// One request a lineage may declare a prefix from, and its items as they were
/// generated.
pub(crate) struct Anchor {
    pub point: ResumePoint,
    pub generated: Generated,
}

/// What a caller does not send back of a conversation's items as it was
/// generated, and what the conversation is known by without it.
pub(crate) struct Generated {
    /// The digests of the prompt's items and of those and the answer's, as a
    /// caller sends them ([`bare_digests`]), each with how many they are.
    conversations: [(usize, [u8; 32]); 2],
    /// The token lengths of each item that has any, by its index.
    lengths: Vec<(usize, TokenLengths)>,
    /// The `arguments` of each call whose are JSON, by its index: a caller may
    /// write any JSON otherwise, whatever form the model wrote it in.
    arguments: Vec<(usize, String)>,
}

impl Generated {
    /// Of the items `input` and its `answer`.
    pub(crate) fn of(input: &[Item], answer: &[Item]) -> Self {
        let all: Vec<Item> = input.iter().chain(answer).cloned().collect();
        let digests = bare_digests(&all);
        let items = || all.iter().enumerate();
        Self {
            conversations: [input.len(), all.len()].map(|n| (n, digests[n])),
            lengths: items()
                .filter_map(|(i, item)| Some((i, item.tokens()?.clone())))
                .collect(),
            arguments: items()
                .filter_map(|(i, item)| match item {
                    Item::FunctionCall { arguments, .. } if compact(arguments).is_some() => {
                        Some((i, arguments.clone()))
                    }
                    _ => None,
                })
                .collect(),
        }
    }

    /// What keeping these takes: each text and its entry, which is most of it
    /// where the texts are short.
    fn bytes(&self) -> usize {
        fn entries<T>(of: &[(usize, T)], len: impl Fn(&T) -> usize) -> usize {
            of.iter()
                .map(|(_, t)| size_of::<(usize, T)>() + len(t))
                .sum()
        }
        entries(&self.lengths, |t| t.as_str().len()) + entries(&self.arguments, String::len)
    }

    /// Write the first `items` of this conversation into `input` as they were
    /// generated.
    fn put_back(&self, items: usize, input: &mut [Item]) {
        for (i, tokens) in self.lengths.iter().filter(|(i, _)| *i < items) {
            set_tokens(&mut input[*i], Some(tokens.clone()));
        }
        for (i, text) in self.arguments.iter().filter(|(i, _)| *i < items) {
            if let Item::FunctionCall { arguments, .. } = &mut input[*i] {
                arguments.clone_from(text);
            }
        }
    }
}

/// The JSON `arguments` are, written one way: without spaces, an object's
/// members by name, since a caller may hold them in an order of its own, and a
/// whole number without the fraction or exponent a caller that reads numbers
/// as JavaScript does leaves off. `None` where they are no JSON.
fn compact(arguments: &str) -> Option<String> {
    /// The largest whole number every integer below is one of, as a double.
    const EXACT: f64 = 9_007_199_254_740_992.0;
    fn whole(value: &mut Value) {
        match value {
            Value::Number(number) if number.is_f64() => {
                if let Some(n) = number
                    .as_f64()
                    .filter(|n| n.fract() == 0.0 && n.abs() < EXACT)
                {
                    *value = Value::from(n as i64);
                }
            }
            Value::Array(values) => values.iter_mut().for_each(whole),
            Value::Object(values) => values.values_mut().for_each(whole),
            _ => {}
        }
    }
    let mut value: Value = serde_json::from_str(arguments).ok()?;
    whole(&mut value);
    value.sort_all_objects();
    Some(value.to_string())
}

/// The digest of each run of `items` from the first, from none of them to all,
/// without what a caller does not give back as it was: token lengths, whether
/// the last was cut off, and how a call's arguments are written ([`compact`]).
fn bare_digests(items: &[Item]) -> Vec<[u8; 32]> {
    use sha2::{Digest, Sha256};
    let mut digests = vec![[0u8; 32]];
    for item in items {
        let mut item = item.clone();
        set_tokens(&mut item, None);
        set_incomplete(std::slice::from_mut(&mut item), false);
        if let Item::FunctionCall { arguments, .. } = &mut item
            && let Some(text) = compact(arguments)
        {
            *arguments = text;
        }
        let mut h = Sha256::new();
        h.update(b"eidola/proxy/conversation/v1");
        h.update(digests[digests.len() - 1]);
        h.update(serde_json::to_vec(&item).expect("an item serializes"));
        digests.push(h.finalize().into());
    }
    digests
}

/// One lineage's key and what it may declare.
struct Entry {
    key: Zeroizing<[u8; CACHE_KEY_BYTES]>,
    age: StoredKeyAge,
    identity: KeyIdentity,
    policy: crate::prefix_cache::PromptCachePolicy,
    /// Most recent first.
    anchors: VecDeque<Anchor>,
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

    /// Put back what was generated of the items `input` begins with, where
    /// `lineage` keeps it ([`Generated`]): of the longest conversation of its anchors that
    /// `input` repeats, while its key holds at `now` for the same weights.
    pub(crate) fn restore(
        &self,
        lineage: &ProxyLineage,
        key_model: &str,
        scope: &CacheScope,
        now: i64,
        input: &mut [Item],
    ) {
        let state = self.state();
        let Some(entry) = state
            .entries
            .get(lineage)
            .filter(|entry| entry.holds(key_model, scope, now))
            .filter(|entry| entry.anchors.iter().any(|a| a.generated.bytes() > 0))
        else {
            return;
        };
        let sent = bare_digests(input);
        let repeated = entry
            .anchors
            .iter()
            .flat_map(|anchor| {
                let generated = &anchor.generated;
                generated.conversations.iter().map(move |c| (c, generated))
            })
            .filter(|((n, digest), _)| sent.get(*n) == Some(digest))
            .max_by_key(|((n, _), _)| *n);
        if let Some(((n, _), generated)) = repeated {
            generated.put_back(*n, input);
        }
    }

    /// The cached prefix a request of `lineage` may declare, or `None`: the
    /// lineage's key must still hold at `now` (the caller's clock, advanced by
    /// its client's send margin), and `declare` say what the request can claim
    /// of one of its anchors ([`crate::prefix_cache::declaration`],
    /// [`crate::prefix_cache::declaration`]). Of several, the one that
    /// declares the most.
    pub(crate) fn declaration(
        &self,
        lineage: &ProxyLineage,
        key_model: &str,
        scope: &CacheScope,
        now: i64,
        declare: impl Fn(&ResumePoint) -> Option<CachedPrefix>,
    ) -> Option<CachedPrefix> {
        let state = self.state();
        let entry = state
            .entries
            .get(lineage)
            .filter(|entry| entry.holds(key_model, scope, now))?;
        entry
            .anchors
            .iter()
            .filter_map(|anchor| declare(&anchor.point))
            .max_by_key(|prefix| prefix.cached_tokens)
    }

    /// Keep `anchor` as one of `lineage`'s anchors, **against the key that
    /// carried the request it describes**: a no-op when `identity` is no
    /// longer the lineage's key. The most recent first; an anchor with the
    /// same prompt is replaced, and the oldest past [`MAX_ANCHORS`] dropped.
    /// Anchors that keep anything as it was generated are dropped, the least
    /// recently used lineage's first, while the store keeps more than
    /// [`MAX_KEPT_GENERATED`] of it.
    pub(crate) fn note_answered(
        &self,
        lineage: &ProxyLineage,
        identity: KeyIdentity,
        anchor: Anchor,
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
            .retain(|kept| kept.point.prompt_digest != anchor.point.prompt_digest);
        entry.anchors.push_front(anchor);
        entry.anchors.truncate(MAX_ANCHORS);
        bound_generated(&mut state.entries, MAX_KEPT_GENERATED);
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

/// Drop anchors that keep [`Generated`] bytes until the store's are at most `limit`:
/// the least recently used lineage's first, its oldest first.
fn bound_generated(entries: &mut HashMap<ProxyLineage, Entry>, limit: usize) {
    let bytes =
        |entry: &Entry| -> usize { entry.anchors.iter().map(|a| a.generated.bytes()).sum() };
    let mut kept: usize = entries.values().map(bytes).sum();
    while kept > limit {
        let Some(entry) = entries
            .values_mut()
            .filter(|entry| bytes(entry) > 0)
            .min_by_key(|entry| entry.age.last_used_at)
        else {
            return;
        };
        if let Some(oldest) = entry
            .anchors
            .iter()
            .rposition(|anchor| anchor.generated.bytes() > 0)
            && let Some(dropped) = entry.anchors.remove(oldest)
        {
            kept -= dropped.generated.bytes();
        }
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
        ProxyLineage::of(
            "k",
            true,
            "eidola",
            "m",
            key,
            &[],
            Some(&msg("system", first)),
        )
        .expect("keyed")
    }

    fn claimed(claim: Option<ClaimOutcome>) -> (String, KeyIdentity) {
        match claim {
            Some(ClaimOutcome::Claimed(key, identity)) => (key.as_str().to_string(), identity),
            _ => panic!("expected a claimed key"),
        }
    }

    fn anchor(point: ResumePoint) -> Anchor {
        Anchor {
            point,
            generated: Generated::of(&[], &[]),
        }
    }

    fn says(role: eidola_common::items::Role, text: &str) -> Item {
        crate::turn_items::message(role, text)
    }

    /// A conversation opened by `text`.
    fn session(text: &str) -> Vec<Item> {
        use eidola_common::items::Role;
        vec![says(Role::System, "s"), says(Role::User, text)]
    }

    /// `input`, and what is asked after it.
    fn extended(input: &[Item]) -> Vec<Item> {
        use eidola_common::items::Role;
        let more = [says(Role::Assistant, "a"), says(Role::User, "more")];
        [input, &more].concat()
    }

    /// The anchor of a request for `input` that read `prompt_tokens`.
    fn point(input: &[Item], prompt_tokens: i64) -> Anchor {
        anchor(ResumePoint {
            prompt_digest: prompt_digest(
                PromptSettings::default(),
                &[],
                &crate::turn_items::values(input),
            ),
            message_count: input.len() as i64,
            prompt_tokens,
            answer: None,
        })
    }

    /// What `input` may declare of a prompt it extends.
    fn extends(input: &[Item]) -> impl Fn(&ResumePoint) -> Option<CachedPrefix> {
        |point| {
            let settings = PromptSettings::default();
            crate::prefix_cache::declaration(point, settings, &[], input, 0, |_| false)
        }
    }

    /// A model's message of `lengths`, and the same as a caller sends it back.
    fn answered(text: &str, lengths: &[usize]) -> Item {
        let mut item = crate::turn_items::message(eidola_common::items::Role::Assistant, text);
        set_tokens(
            &mut item,
            TokenLengths::from_lengths(lengths.iter().copied()),
        );
        item
    }

    #[test]
    fn token_lengths_are_put_back_on_the_items_they_were_given_with() {
        use eidola_common::items::Role;
        let store = ProxyCacheStore::default();
        let l = lineage(None, "s");
        let (_, id) = claimed(store.claim(&l, "w", &scope(), store.epoch(), None, 1_000));
        let ask = crate::turn_items::message(Role::User, "q");
        let given = answered("one", &[1, 2]);
        assert!(given.tokens().is_some());
        let keep = |input: &[Item], answer: &[Item]| {
            let Anchor { point, .. } = anchor(ResumePoint {
                prompt_digest: [input.len() as u8; 32],
                message_count: 1,
                prompt_tokens: 1_000,
                answer: None,
            });
            let generated = Generated::of(input, answer);
            store.note_answered(&l, id, Anchor { point, generated });
        };
        keep(std::slice::from_ref(&ask), std::slice::from_ref(&given));
        let bare = answered("one", &[]);
        assert!(bare.tokens().is_none());
        let sent = |last: &Item| vec![ask.clone(), last.clone(), ask.clone()];

        let restored = |mut input: Vec<Item>, now: i64, weights: &str| {
            store.restore(&l, weights, &scope(), now, &mut input);
            input
        };
        assert_eq!(restored(sent(&bare), 1_001, "w"), sent(&given));
        // Another text, other weights, and a key past its window.
        let other = answered("two", &[]);
        assert_eq!(restored(sent(&other), 1_001, "w"), sent(&other));
        assert_eq!(restored(sent(&bare), 1_001, "w2"), sent(&bare));
        let late = 1_000 + POLICY.idle_ttl_ms;
        assert_eq!(restored(sent(&bare), late, "w"), sent(&bare));
        // The longest conversation repeated is the one whose lengths are put
        // back, and the whole of it.
        let second = answered("two", &[3]);
        keep(&sent(&given), std::slice::from_ref(&second));
        let mut longer = sent(&bare);
        longer.push(other);
        let mut whole = sent(&given);
        whole.push(second);
        assert_eq!(restored(longer, 1_001, "w"), whole);
    }

    /// A call a tool sends back as the same JSON written another way is the
    /// model's own; one that says anything else is the tool's.
    #[test]
    fn a_calls_arguments_are_put_back_as_the_model_wrote_them() {
        let store = ProxyCacheStore::default();
        let l = lineage(None, "s");
        let (_, id) = claimed(store.claim(&l, "w", &scope(), store.epoch(), None, 1_000));
        let call = |arguments: &str| -> Vec<Item> {
            serde_json::from_value(serde_json::json!([
                {"type": "function_call", "call_id": "c", "name": "n", "arguments": arguments}
            ]))
            .unwrap()
        };
        let restored = |arguments: &str| {
            let mut input = call(arguments);
            store.restore(&l, "w", &scope(), 1_001, &mut input);
            input
        };
        let wrote = r#"{"path": "a.txt", "lines": [1, 2], "in": [{"b": 1, "a": 2}]}"#;
        let point = ResumePoint {
            prompt_digest: [0; 32],
            message_count: 0,
            prompt_tokens: 1_000,
            answer: None,
        };
        let generated = Generated::of(&[], &call(wrote));
        store.note_answered(
            &l,
            id,
            Anchor {
                point: point.clone(),
                generated,
            },
        );
        for same in [
            wrote,
            r#"{"path":"a.txt","lines":[1,2],"in":[{"b":1,"a":2}]}"#,
            r#"{"in":[{"a":2,"b":1}],"lines":[1,2],"path":"a.txt"}"#,
        ] {
            assert_eq!(restored(same), call(wrote));
        }
        for other in [
            r#"{"path":"b.txt","lines":[1,2],"in":[{"b":1,"a":2}]}"#,
            r#"{"path":"a.txt","lines":[2,1],"in":[{"b":1,"a":2}]}"#,
            r#"{"path": "a.txt""#,
        ] {
            assert_eq!(restored(other), call(other));
        }
        // Whatever form the model wrote, already the compared one included.
        for (i, (wrote, sent)) in [
            (r#"{"a":1,"b":2}"#, r#"{"b":2,"a":1}"#),
            (r#"{"a":1}"#, r#"{"a": 1.0}"#),
            (r#"{"a":"é"}"#, r#"{"a":"\u00e9"}"#),
            ("{}", "{ }"),
        ]
        .into_iter()
        .enumerate()
        {
            let l = lineage(Some(&i.to_string()), "s");
            let (_, id) = claimed(store.claim(&l, "w", &scope(), store.epoch(), None, 1_000));
            let generated = Generated::of(&[], &call(wrote));
            store.note_answered(
                &l,
                id,
                Anchor {
                    point: point.clone(),
                    generated,
                },
            );
            let mut input = call(sent);
            store.restore(&l, "w", &scope(), 1_001, &mut input);
            assert_eq!(input, call(wrote), "{sent}");
        }
        for (one, other, same) in [
            ("[1.0, -2.50, 1e5]", "[1,-2.5,100000]", true),
            ("[1.5]", "[1]", false),
            // Past what a double holds exactly.
            ("[9007199254740993]", "[9007199254740992]", false),
            ("[9007199254740994.0]", "[9007199254740994]", false),
            ("[1e300]", "[1]", false),
        ] {
            assert_eq!(compact(one) == compact(other), same, "{one} {other}");
        }
    }

    /// A kept text counts for its entry too, so many short ones are bounded.
    #[test]
    fn a_short_kept_text_counts_for_its_entry() {
        let calls: Vec<Item> = serde_json::from_value(serde_json::json!(vec![
            serde_json::json!({"type": "function_call", "call_id": "c", "name": "n", "arguments": "{}"});
            100
        ]))
        .unwrap();
        let kept = Generated::of(&calls, &[]);
        assert_eq!(kept.arguments.len(), 100);
        assert_eq!(kept.bytes(), 100 * (size_of::<(usize, String)>() + 2));
        assert!(kept.bytes() >= size_of_val(&kept.arguments[..]));
    }

    /// The store's token lengths are bounded together, the least recently used
    /// lineage's dropped first.
    #[test]
    fn kept_token_lengths_are_bounded() {
        let store = ProxyCacheStore::default();
        for (i, name) in ["a", "b"].into_iter().enumerate() {
            let l = lineage(Some(name), "s");
            let (_, id) =
                claimed(store.claim(&l, "w", &scope(), store.epoch(), None, 1_000 + i as i64));
            let mut anchor = anchor(ResumePoint {
                prompt_digest: [0; 32],
                message_count: 1,
                prompt_tokens: 1_000,
                answer: None,
            });
            anchor.generated = Generated::of(&[], &[answered("four", &[1, 1, 1, 1])]);
            store.note_answered(&l, id, anchor);
        }
        let mut state = store.state();
        let kept = |state: &State, name: &str| {
            state.entries[&lineage(Some(name), "s")]
                .anchors
                .iter()
                .map(|a| a.generated.bytes())
                .sum::<usize>()
        };
        let each = kept(&state, "a");
        assert!(each > 0);
        bound_generated(&mut state.entries, 2 * each);
        assert_eq!((kept(&state, "a"), kept(&state, "b")), (each, each));
        bound_generated(&mut state.entries, 2 * each - 1);
        assert_eq!((kept(&state, "a"), kept(&state, "b")), (0, each));
    }

    #[test]
    fn a_request_without_a_cache_key_is_keyed_only_where_its_proxy_key_says() {
        let messages = [msg("system", "s")];
        assert!(ProxyLineage::of("k", false, "eidola", "m", None, &[], messages.first()).is_none());
        assert!(
            ProxyLineage::of("k", false, "eidola", "m", Some(""), &[], messages.first()).is_none()
        );
        assert!(
            ProxyLineage::of("k", false, "eidola", "m", Some("c"), &[], messages.first()).is_some()
        );
        assert!(ProxyLineage::of("k", true, "eidola", "m", None, &[], messages.first()).is_some());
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
        // Its tools are of the head.
        let tooled = ProxyLineage::of(
            "k",
            true,
            "eidola",
            "m",
            Some("c"),
            &[serde_json::json!({"type": "function"})],
            Some(&msg("system", "s")),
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
        let one = session("first session");
        let two = session("second session");
        for (messages, tokens) in [(&one, 1_000), (&two, 2_000)] {
            store.note_answered(&l, id, point(messages, tokens));
        }
        let first = store
            .declaration(&l, "w", &scope(), 1_001, extends(&extended(&one)))
            .expect("the first session's anchor");
        let second = store
            .declaration(&l, "w", &scope(), 1_001, extends(&extended(&two)))
            .expect("the second session's anchor");
        assert!(second.cached_tokens > first.cached_tokens);
        assert!(
            store
                .declaration(&l, "w", &scope(), 1_001, extends(&session("")[..1]))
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
                    extends(&extended(&one))
                )
                .is_none()
        );
        store.forget_anchors(&l);
        assert!(
            store
                .declaration(&l, "w", &scope(), 1_001, extends(&extended(&one)))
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
        let asked = session("u");
        store.note_answered(&l, old, point(&asked, 1_000));
        let next = extended(&asked);
        assert!(
            store
                .declaration(&l, "w", &scope(), late + 1, extends(&next))
                .is_none(),
            "an answer under the retired key is no anchor for its successor"
        );
        store.note_answered(&l, new, point(&asked, 1_000));
        assert!(
            store
                .declaration(&l, "w", &scope(), late + 1, extends(&next))
                .is_some()
        );
    }

    #[test]
    fn anchors_are_bounded_and_most_recent_first() {
        let store = ProxyCacheStore::default();
        let l = lineage(None, "s");
        let (_, id) = claimed(store.claim(&l, "w", &scope(), store.epoch(), None, 1_000));
        let sessions: Vec<Vec<Item>> = (0..MAX_ANCHORS + 2)
            .map(|i| session(&format!("session {i}")))
            .collect();
        for messages in &sessions {
            store.note_answered(&l, id, point(messages, 1_000));
        }
        let declares = |messages: &[Item]| {
            store
                .declaration(&l, "w", &scope(), 1_001, extends(&extended(messages)))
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
                    Some(&msg("system", "s")),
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
