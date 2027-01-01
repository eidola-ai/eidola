//! The attested clients a chat turn's requests go out on, and which of them
//! are kept for the lineage's next turn.
//!
//! Every new connection to the Eidola gateway costs a TCP and TLS handshake
//! and an inline attestation, so reusing one across requests is worth having.
//! But requests that share a connection are linkable to anyone who can see the
//! connection, so a connection may carry only requests that are already linked
//! by something else. **The prefix-cache key is that something**: requests
//! under one lineage's key are linked through the key itself, and through the
//! engine affinity it creates ([`crate::prefix_cache`]). So:
//!
//! - **A client is shared only within one key's life.** Requests of one
//!   lineage (one participant answering in one space) may share a client, and
//!   its pooled connections, while they carry the same key. The client is
//!   *bound* to the key its first keyed request claims ([`Binding`]), and from
//!   then on every request it sends must carry that key or none of the
//!   lineage's: when the key is replaced (rotation, the idle limit, the maximum
//!   age, a forget), the client is retired, and the lineage's next request
//!   opens a fresh one, which binds to the next key. No client outlives or
//!   straddles two keys ([`crate::db::ClaimOutcome::Moved`] is the claim's half
//!   of that).
//! - **A proxied request under a prefix-cache key is held to the same rule**:
//!   its lineage is a proxy lineage ([`crate::proxy_cache::ProxyLineage`]),
//!   whose key the proxy holds in memory, and its client is bound, pooled and
//!   retired exactly as a turn's is.
//! - **Everything else gets a fresh client per operation**: a turn on a model
//!   with no prefix cache, the chores, stranded-spend recovery, credential
//!   issuance, an unkeyed proxied request and every account call build their
//!   own and never see this pool. A turn's public requests (its catalog fetch,
//!   its refund recovery) go out on that turn's client.
//! - **A client never outlives the configuration it was built with**: each
//!   carries the identity of its Eidola backend's configuration it was built
//!   under ([`crate::Inner::client_identity`]: everything a client is built
//!   from — the backend, the endpoint, the trust bundle and the dialer its
//!   connections are opened by), a checkout under another one finds nothing,
//!   and any write to a backend's row retires every pooled client of that
//!   backend ([`ClientPool::retire_backend`]).
//!
//! The connections themselves are kept by the client's transport
//! (`crate::transport`'s pipe client keeps an attested client's connections
//! for that client's own later requests), so sharing a client is what shares
//! its connections, and nothing else can.
//!
//! The Record stays exact through the sharing: every response names the
//! connection that carried it, by the identity the transport gave the
//! connection when it dialed it and the attestation it passed then
//! (`crate::transport::ConnectionInfo`), and the transport's recorder writes
//! each connection's `connection` row once and names it on every request it
//! carried (`crate::transport::record`). A turn that reuses a connection an
//! earlier turn opened therefore names that earlier turn's connection row,
//! which is where the attestation its request relied on is recorded.

use std::collections::HashMap;
use std::sync::{Arc, Mutex, Weak};

use crate::changes::{BroadcastSource, ChangeSource};
use crate::prefix_cache::{CacheKey, CacheScope, Claim, ClaimOutcome, KeyIdentity, decide};
use crate::{CacheClock, db};

/// How much longer than its client's connection budget a pooled client's key
/// must still hold before a request is sent on it.
///
/// The margin a key must hold for is the client's own: longer than its route
/// allows for opening and attesting a connection
/// (`crate::transport::Route::connection_budget`: a ten-second connect
/// timeout and a ten-second attestation deadline directly, a minute and half
/// a minute over Tor), plus this, so a key that holds at the check still holds
/// when the request's body is written and its key claimed. A key due to
/// rotate within the margin is sent on a fresh client instead, which costs one
/// connection and never a straddle; a request delayed past it anyway (a
/// process suspended mid-send) meets the claim's own guard.
const SEND_SLACK_MS: i64 = 10_000;

/// How often the pool looks for clients whose key has gone stale with no
/// request to notice it: the idle limit passing is not a write, so no change
/// event announces it.
const SWEEP_INTERVAL: std::time::Duration = std::time::Duration::from_secs(30);

/// The scope a prefix-cache key, and so a pooled client, belongs to.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) enum Lineage {
    /// One participant answering in one space, whose key is stored in the
    /// local database ([`crate::db::claim_prefix_cache_key`]).
    Space {
        space_id: String,
        participant_id: String,
    },
    /// A downstream tool's requests through the local inference proxy, whose
    /// key the proxy holds in memory ([`crate::proxy_cache`]). Only the
    /// desktop's proxy makes one.
    #[cfg_attr(not(feature = "desktop"), allow(dead_code))]
    Proxy(crate::proxy_cache::ProxyLineage),
}

/// The key a pooled client's requests carry, fixed when its first keyed
/// request claims one.
#[derive(Clone, Debug)]
pub(crate) struct Binding {
    pub lineage: Lineage,
    pub key: KeyIdentity,
    /// The model the key is bound to ([`crate::prefix_cache::key_model`]).
    pub key_model: String,
    pub scope: CacheScope,
}

enum State {
    /// Built for one operation and not (yet) carrying a lineage's key.
    Unbound,
    /// Carrying this key; shared with the lineage's later requests while the
    /// key holds.
    Bound(Binding),
    /// Its key is gone, or its trust configuration was changed: no new
    /// request is sent on it. It still remembers the key it carried, if any,
    /// because a request already in its transport when it was retired claims
    /// its key after, and must be held to that key like any other request on
    /// it.
    Retired(Option<Binding>),
}

/// A client a turn's requests go out on.
pub(crate) struct TurnClient {
    /// Which client this is, for the test seam that observes sharing.
    #[cfg_attr(not(feature = "test-support"), allow(dead_code))]
    serial: u64,
    client: crate::transport::Client,
    /// The configuration it was built under ([`crate::Inner::client_identity`]);
    /// `None` for a plain route's client, which is never pooled.
    built_under: Option<String>,
    /// How far ahead of a send its key must hold ([`SEND_SLACK_MS`]).
    send_margin_ms: i64,
    state: Mutex<State>,
    /// The gateway catalog this client last fetched, with the clock reading
    /// it was fetched at ([`TurnClient::kept_catalog`]). Only the desktop's
    /// proxy keeps one.
    #[cfg_attr(not(feature = "desktop"), allow(dead_code))]
    catalog: Mutex<Option<(Arc<crate::ModelsResponseInfo>, i64)>>,
}

impl TurnClient {
    /// An attested client built under `built_under`, whose route may take
    /// up to `connection_budget` to open and attest a connection.
    pub(crate) fn attested(
        serial: u64,
        client: crate::transport::Client,
        built_under: String,
        connection_budget: std::time::Duration,
    ) -> Arc<Self> {
        let budget_ms = i64::try_from(connection_budget.as_millis()).unwrap_or(i64::MAX);
        Arc::new(Self {
            serial,
            client,
            built_under: Some(built_under),
            send_margin_ms: budget_ms.saturating_add(SEND_SLACK_MS),
            state: Mutex::new(State::Unbound),
            catalog: Mutex::new(None),
        })
    }

    /// A plain route's client (an engine, an external backend): no enclave,
    /// never pooled.
    pub(crate) fn plain(serial: u64, client: crate::transport::Client) -> Arc<Self> {
        Arc::new(Self {
            serial,
            client,
            built_under: None,
            send_margin_ms: SEND_SLACK_MS,
            state: Mutex::new(State::Unbound),
            catalog: Mutex::new(None),
        })
    }

    pub(crate) fn client(&self) -> &crate::transport::Client {
        &self.client
    }

    /// How far ahead of a send on this client a key must hold
    /// ([`SEND_SLACK_MS`]): what a declaration of the key's cached prefix is
    /// judged at too, so a key this pool would not trust to last until the
    /// request is written is not declared against either.
    pub(crate) fn send_margin_ms(&self) -> i64 {
        self.send_margin_ms
    }

    /// The catalog this client fetched less than `kept_for_ms` before `now`,
    /// for a later request of its own to be priced and pinned by instead of
    /// fetching it again; `None` once it is older, if the clock reads earlier
    /// than the fetch, or once the client is retired.
    ///
    /// **Kept on the client, so it is shared exactly as the client is**: only
    /// by requests of one proxy lineage under one key, which the key and the
    /// connection already link. Whether a request fetched the catalog first
    /// says nothing about any request outside that lineage, and the catalog
    /// goes with the client when the key is replaced or the configuration it
    /// was built under changes.
    #[cfg_attr(not(feature = "desktop"), allow(dead_code))]
    pub(crate) fn kept_catalog(
        &self,
        now: i64,
        kept_for_ms: i64,
    ) -> Option<Arc<crate::ModelsResponseInfo>> {
        if matches!(*self.state(), State::Retired(_)) {
            return None;
        }
        let kept = self.catalog.lock().expect("catalog lock poisoned");
        let (models, fetched_at) = kept.as_ref()?;
        let age = now.checked_sub(*fetched_at)?;
        (0..kept_for_ms).contains(&age).then(|| Arc::clone(models))
    }

    /// Keep `models`, fetched on this client at clock reading `fetched_at`.
    #[cfg_attr(not(feature = "desktop"), allow(dead_code))]
    pub(crate) fn keep_catalog(&self, models: Arc<crate::ModelsResponseInfo>, fetched_at: i64) {
        *self.catalog.lock().expect("catalog lock poisoned") = Some((models, fetched_at));
    }

    /// Drop the kept catalog: the gateway refused something priced or pinned
    /// by it, so the next request fetches it again.
    #[cfg_attr(not(feature = "desktop"), allow(dead_code))]
    pub(crate) fn forget_catalog(&self) {
        *self.catalog.lock().expect("catalog lock poisoned") = None;
    }

    fn state(&self) -> std::sync::MutexGuard<'_, State> {
        self.state.lock().expect("client state lock poisoned")
    }

    /// The key this client's requests carry, once one has been claimed on it
    /// — retired or not: a client that has carried a key never carries
    /// another.
    pub(crate) fn carrying(&self) -> Option<KeyIdentity> {
        match &*self.state() {
            State::Bound(binding) | State::Retired(Some(binding)) => Some(binding.key),
            State::Unbound | State::Retired(None) => None,
        }
    }

    /// The key a live client is bound to; `None` for an unbound or retired
    /// one.
    fn binding(&self) -> Option<Binding> {
        match &*self.state() {
            State::Bound(binding) => Some(binding.clone()),
            State::Unbound | State::Retired(_) => None,
        }
    }

    /// Bind an unbound client to the key its first keyed request claimed.
    /// Returns whether it was bound (a retired or already bound client is
    /// left as it is).
    pub(crate) fn bind(&self, binding: Binding) -> bool {
        let mut state = self.state();
        if matches!(*state, State::Unbound) {
            *state = State::Bound(binding);
            true
        } else {
            false
        }
    }

    fn retire(&self) {
        let mut state = self.state();
        let carried = match std::mem::replace(&mut *state, State::Retired(None)) {
            State::Bound(binding) => Some(binding),
            State::Retired(carried) => carried,
            State::Unbound => None,
        };
        *state = State::Retired(carried);
    }
}

#[cfg(feature = "test-support")]
impl Lineage {
    /// The two names the test seams give a lineage.
    fn seam_names(&self) -> (String, String) {
        match self {
            Lineage::Space {
                space_id,
                participant_id,
            } => (space_id.clone(), participant_id.clone()),
            Lineage::Proxy(lineage) => ("proxy".to_string(), lineage.proxy_key_id.clone()),
        }
    }
}

#[derive(Default)]
struct Entries {
    by_lineage: HashMap<Lineage, Arc<TurnClient>>,
    /// Whether a sweep task is running; it ends when the pool empties.
    sweeping: bool,
}

/// The pooled clients, one per lineage at most.
pub(crate) struct ClientPool {
    entries: Mutex<Entries>,
    bus: BroadcastSource,
    clock: CacheClock,
    /// Where the sweep opens a database connection of its own: a turn's
    /// connection is the turn's, and a read on it while the turn holds a
    /// write transaction there is refused.
    core: Weak<crate::Inner>,
    /// The proxy's keys, which a proxy lineage's binding is held to.
    proxy_keys: Arc<crate::proxy_cache::ProxyCacheStore>,
    /// Every request a turn sent, as `(lineage, client serial)`: the seam a
    /// test observes sharing through.
    #[cfg(feature = "test-support")]
    sends: Mutex<Vec<(Lineage, u64)>>,
}

impl ClientPool {
    pub(crate) fn new(
        bus: BroadcastSource,
        clock: CacheClock,
        core: Weak<crate::Inner>,
        proxy_keys: Arc<crate::proxy_cache::ProxyCacheStore>,
    ) -> Arc<Self> {
        Arc::new(Self {
            entries: Mutex::new(Entries::default()),
            bus,
            clock,
            core,
            proxy_keys,
            #[cfg(feature = "test-support")]
            sends: Mutex::new(Vec::new()),
        })
    }

    fn entries(&self) -> std::sync::MutexGuard<'_, Entries> {
        self.entries.lock().expect("client pool lock poisoned")
    }

    /// The key a request being written on `client` carries, given what its
    /// claim answered: `carrying` is the key the client carried when the claim
    /// was made, and `outcome` is `None` when the claim itself failed.
    ///
    /// **The claim is what binds a client to a key.** A client carrying none
    /// is bound to the key it was handed ([`Binding`], from `binding`) and
    /// kept for the lineage's later requests. A client already bound is only
    /// ever handed that key, and is retired once the key has moved or the
    /// lineage can no longer send, so the next key is claimed on a fresh one.
    ///
    /// A request handed no key of the lineage's carries a fresh random one,
    /// stored nowhere and used once: as unlinkable as none, and the same
    /// length. An error only if the OS supplies no randomness at all.
    pub(crate) fn key_to_send(
        self: &Arc<Self>,
        client: &Arc<TurnClient>,
        carrying: Option<KeyIdentity>,
        outcome: Option<ClaimOutcome>,
        claimed: &Mutex<Option<KeyIdentity>>,
        binding: impl FnOnce(KeyIdentity) -> Binding,
    ) -> Result<CacheKey, std::io::Error> {
        match outcome {
            Some(ClaimOutcome::Claimed(key, identity)) => {
                *claimed.lock().expect("claimed key lock poisoned") = Some(identity);
                if carrying.is_none() && client.bind(binding(identity)) {
                    self.adopt(client);
                }
                return Ok(key);
            }
            Some(ClaimOutcome::Unsendable | ClaimOutcome::Moved) if carrying.is_some() => {
                self.evict(client);
            }
            Some(ClaimOutcome::Unsendable | ClaimOutcome::Moved) | None => {}
        }
        crate::prefix_cache::mint()
            .map(|bytes| CacheKey::from_bytes(&bytes))
            .ok_or_else(|| std::io::Error::other("the operating system supplied no randomness"))
    }

    /// Whether `client` may carry the next request of `lineage` keyed under
    /// `scope` and `key_model` (`scope` is `None` for a request that sends no
    /// key).
    ///
    /// An unbound client is the request's own and always may. A bound one
    /// may only for its own lineage, model and scope, and only while its key
    /// is still the lineage's current key and the rotation rule would keep it
    /// its send margin ([`SEND_SLACK_MS`]) from now. A retired one never may.
    /// A read that fails is a no: every doubt resolves to a fresh client.
    pub(crate) async fn may_carry(
        &self,
        client: &TurnClient,
        conn: &turso::Connection,
        lineage: &Lineage,
        scope: Option<&CacheScope>,
        key_model: &str,
        now: i64,
    ) -> bool {
        let binding = match &*client.state() {
            State::Unbound => return true,
            State::Retired(_) => return false,
            State::Bound(binding) => binding.clone(),
        };
        binding.lineage == *lineage
            && scope == Some(&binding.scope)
            && binding.key_model == key_model
            && self
                .key_holds(Some(conn), &binding, now, client.send_margin_ms)
                .await
    }

    /// Whether a binding's key is still its lineage's current key and would
    /// be kept for a request `margin_ms` from `now`: the stored row for a
    /// space's lineage (a read that fails, or no `conn`, is a no), the
    /// proxy's store for a proxy lineage.
    async fn key_holds(
        &self,
        conn: Option<&turso::Connection>,
        binding: &Binding,
        now: i64,
        margin_ms: i64,
    ) -> bool {
        let at = now.saturating_add(margin_ms);
        match &binding.lineage {
            Lineage::Proxy(lineage) => {
                self.proxy_keys
                    .holds(lineage, binding.key, &binding.key_model, &binding.scope, at)
            }
            Lineage::Space {
                space_id,
                participant_id,
            } => {
                let Some(conn) = conn else {
                    return false;
                };
                let Ok(Some((age, identity, _))) =
                    db::prefix_cache_resume(conn, space_id, participant_id).await
                else {
                    return false;
                };
                identity == binding.key
                    && decide(
                        Some(&age),
                        &binding.key_model,
                        &binding.scope.trust_domain,
                        &binding.scope.policy,
                        at,
                    ) == Claim::Reuse
            }
        }
    }

    /// The lineage's pooled client, if it has one built under the
    /// configuration `client_identity` names
    /// ([`crate::EidolaResolved::client_identity`]) whose key still holds. A
    /// pooled client that fails either is retired and removed.
    pub(crate) async fn checkout(
        &self,
        lineage: &Lineage,
        client_identity: &str,
        conn: &turso::Connection,
    ) -> Option<Arc<TurnClient>> {
        let pooled = self.entries().by_lineage.get(lineage).cloned()?;
        let holds = match pooled.binding() {
            Some(binding) => {
                pooled.built_under.as_deref() == Some(client_identity)
                    && self
                        .key_holds(
                            Some(conn),
                            &binding,
                            self.clock.now_ms(),
                            pooled.send_margin_ms,
                        )
                        .await
            }
            None => false,
        };
        if holds {
            Some(pooled)
        } else {
            self.evict(&pooled);
            None
        }
    }

    /// Keep a client that has just been bound for its lineage's later
    /// requests. Its key is the one just claimed, so it is the lineage's
    /// current key: a pooled client carrying the same key is kept instead (two
    /// turns of the lineage that each opened a client, and the first kept
    /// serves the rest), and one carrying any other key is retired.
    pub(crate) fn adopt(self: &Arc<Self>, client: &Arc<TurnClient>) {
        let Some(binding) = client.binding() else {
            return;
        };
        if client.built_under.is_none() {
            return;
        }
        let mut entries = self.entries();
        let kept = entries
            .by_lineage
            .get(&binding.lineage)
            .is_some_and(|pooled| pooled.carrying() == Some(binding.key));
        if !kept
            && let Some(stale) = entries
                .by_lineage
                .insert(binding.lineage.clone(), Arc::clone(client))
        {
            stale.retire();
        }
        if !entries.sweeping {
            entries.sweeping = true;
            let pool = Arc::downgrade(self);
            let changes = self.bus.subscribe();
            crate::rt::spawn(sweep(pool, changes));
        }
    }

    /// Retire `client` and remove it from the pool if it is the lineage's
    /// pooled client. No new request is sent on it; a turn holding it opens a
    /// fresh one before its next send.
    pub(crate) fn evict(&self, client: &Arc<TurnClient>) {
        client.retire();
        let mut entries = self.entries();
        entries
            .by_lineage
            .retain(|_, pooled| !Arc::ptr_eq(pooled, client));
    }

    /// Retire every pooled client of Eidola backend `backend`: its row was
    /// written (its endpoint, trust bundle, or anything else a client is
    /// built from), or something it resolves through moved, and no client may
    /// carry a request under a configuration other than the one it was built
    /// with. Another backend's clients were built from its own row and stay.
    ///
    /// **The proxy's keys for it go with them.** A proxy lineage's key lives
    /// only in memory, beside the client that carries it, and was minted
    /// under the configuration being replaced; its next request mints under
    /// the one as written, as an app lineage's would under another trust
    /// domain.
    pub(crate) fn retire_backend(&self, backend: &str) {
        let mut entries = self.entries();
        entries.by_lineage.retain(|_, client| {
            let of_backend = match &*client.state() {
                State::Bound(binding) | State::Retired(Some(binding)) => {
                    binding.scope.backend_id == backend
                }
                State::Unbound | State::Retired(None) => false,
            };
            if of_backend {
                client.retire();
            }
            !of_backend
        });
        drop(entries);
        self.proxy_keys
            .forget(|lineage| lineage.backend_id == backend);
    }

    /// Note that a turn of `lineage` sent a request on `client`.
    #[cfg(feature = "test-support")]
    pub(crate) fn note_send(&self, lineage: &Lineage, client: &TurnClient) {
        self.sends
            .lock()
            .expect("send log lock poisoned")
            .push((lineage.clone(), client.serial));
    }

    /// Every request a turn sent, as `(space, participant, client serial)`;
    /// a proxied request as `("proxy", proxy key id, client serial)`.
    #[cfg(feature = "test-support")]
    pub(crate) fn sends(&self) -> Vec<(String, String, u64)> {
        self.sends
            .lock()
            .expect("send log lock poisoned")
            .iter()
            .map(|(l, serial)| {
                let (a, b) = l.seam_names();
                (a, b, *serial)
            })
            .collect()
    }

    /// The lineages that hold a pooled client now, named as [`Self::sends`]
    /// names them.
    #[cfg(feature = "test-support")]
    pub(crate) fn pooled(&self) -> Vec<(String, String, u64)> {
        let mut out: Vec<_> = self
            .entries()
            .by_lineage
            .iter()
            .map(|(l, c)| {
                let (a, b) = l.seam_names();
                (a, b, c.serial)
            })
            .collect();
        out.sort();
        out
    }
}

/// Retire pooled clients whose key no longer holds, as soon as that is
/// knowable: after any change (every write that forgets a key — an archival,
/// a departure, a retirement, a model change — emits one) and on a timer (the
/// idle limit passing is no write). Ends when the pool is empty or gone.
async fn sweep(
    pool: Weak<ClientPool>,
    mut changes: tokio::sync::broadcast::Receiver<crate::changes::ChangeEvent>,
) {
    use tokio::sync::broadcast::error::RecvError;
    loop {
        tokio::select! {
            received = changes.recv() => {
                if matches!(received, Err(RecvError::Closed)) {
                    return;
                }
                // A burst of changes is one sweep.
                while changes.try_recv().is_ok() {}
            }
            _ = crate::rt::sleep(SWEEP_INTERVAL) => {}
        }
        let Some(pool) = pool.upgrade() else {
            return;
        };
        let Some(core) = pool.core.upgrade() else {
            return;
        };
        let conn = core.db_conn().await;
        drop(core);
        let pooled: Vec<_> = pool.entries().by_lineage.values().cloned().collect();
        for client in pooled {
            // A sweep that cannot read retires nothing: the checks at checkout
            // and at each send still hold every request to its key.
            let holds = match (&conn, client.binding()) {
                (Ok(conn), Some(binding)) => {
                    pool.key_holds(
                        Some(conn),
                        &binding,
                        pool.clock.now_ms(),
                        client.send_margin_ms,
                    )
                    .await
                }
                (Err(_), Some(binding)) => match binding.lineage {
                    Lineage::Proxy(_) => {
                        pool.key_holds(None, &binding, pool.clock.now_ms(), client.send_margin_ms)
                            .await
                    }
                    Lineage::Space { .. } => true,
                },
                (_, None) => false,
            };
            if !holds {
                pool.evict(&client);
            }
        }
        let mut entries = pool.entries();
        if entries.by_lineage.is_empty() {
            entries.sweeping = false;
            return;
        }
    }
}

#[cfg(all(test, not(target_family = "wasm")))]
mod tests {
    use super::*;
    use crate::prefix_cache::PromptCachePolicy;

    fn lineage() -> Lineage {
        Lineage::Space {
            space_id: "s".into(),
            participant_id: "p".into(),
        }
    }

    /// **A pooled client is never handed out under another configuration**:
    /// one built over the direct dialer, whose key holds, is handed out under
    /// its own configuration and retired at a checkout whose configuration
    /// names another dialer — or another endpoint or trust bundle.
    #[tokio::test]
    async fn a_client_built_under_another_dialer_is_retired_at_checkout() {
        let _ = rustls::crypto::CryptoProvider::install_default(eidola_tls::provider());
        let db = turso::Builder::new_local(":memory:").build().await.unwrap();
        let conn = db.connect().unwrap();
        // The lineage's stored key, as a claim leaves it (the table's own
        // columns; nothing else of the schema is read here).
        conn.execute(
            "CREATE TABLE prefix_cache_key (space_id TEXT, participant_id TEXT, model TEXT, \
             trust_domain TEXT, generation INTEGER, key_bytes BLOB, created_at INTEGER, \
             last_used_at INTEGER, resume_prompt_digest BLOB, resume_message_count INTEGER, \
             resume_prompt_tokens INTEGER, resume_answer_digest BLOB, \
             resume_answer_items INTEGER, resume_answer_tokens INTEGER)",
            (),
        )
        .await
        .unwrap();
        let now = crate::now_ms();
        conn.execute(
            "INSERT INTO prefix_cache_key VALUES ('s', 'p', 'm', 'domain', 1, zeroblob(32), ?1, ?1, \
             NULL, NULL, NULL, NULL, NULL, NULL)",
            [now],
        )
        .await
        .unwrap();
        let pool = ClientPool::new(
            BroadcastSource::new(),
            CacheClock::default(),
            Weak::new(),
            Arc::default(),
        );
        let pooled = || {
            let client = TurnClient::attested(
                1,
                crate::transport::Client::from(reqwest::Client::new()),
                "domain/direct".into(),
                std::time::Duration::from_secs(20),
            );
            assert!(client.bind(Binding {
                lineage: lineage(),
                key: KeyIdentity {
                    generation: 1,
                    created_at: now,
                },
                key_model: "m".into(),
                scope: CacheScope {
                    policy: PromptCachePolicy {
                        idle_ttl_ms: 900_000,
                        max_age_ms: 7_200_000,
                    },
                    trust_domain: "domain".into(),
                    backend_id: "eidola".into(),
                },
            }));
            pool.entries()
                .by_lineage
                .insert(lineage(), Arc::clone(&client));
            client
        };

        let client = pooled();
        assert!(
            pool.checkout(&lineage(), "domain/direct", &conn)
                .await
                .is_some(),
            "its own configuration, its key holding: handed out"
        );
        assert!(
            pool.checkout(&lineage(), "domain/host", &conn)
                .await
                .is_none(),
            "another dialer's configuration is another client"
        );
        assert!(pool.entries().by_lineage.is_empty(), "and it left the pool");
        assert!(
            client.carrying().is_some() && client.binding().is_none(),
            "retired, still holding the key it carried"
        );
    }
}
