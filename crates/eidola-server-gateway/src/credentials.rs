//! Credential issuance: key management and credential endpoints.
//!
//! The gateway holds the issuer keys and signs, and keeps no account data:
//! an issuance arrives with an authorization from the account service
//! (`POST /v1/credentials/issue`), which did the debiting.

use std::collections::HashMap;
use std::sync::{Arc, LazyLock};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use aes_gcm::aead::{Aead, Payload};
use aes_gcm::{Aes256Gcm, KeyInit, Nonce};
use anonymous_credits::OsRng;
use anonymous_credits::p384::{
    IssuanceRequest, Params, PrivateKey, Scalar, credit_to_scalar, scalar_from_digest,
};
use axum::Json;
use axum::extract::State;
use base64::Engine;
use base64::engine::general_purpose::URL_SAFE_NO_PAD;
use rand_core::Rng;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use tokio::sync::RwLock;
use tracing::{info, warn};
use utoipa::ToSchema;

use crate::AppState;
use crate::auth::RefundKey;
use crate::db;
use crate::error::ServerError;
use crate::response::RefundInfo;
use eidola_common::issuance_authorization::{
    AuthorizationError, IssuanceAuthorization, decode_issuance_request,
};
use eidola_common::issuer_calendar::{
    EpochWindows, ISSUER_CALENDAR, RETENTION_PAST_ACCEPT_SECS, rfc3339_utc,
};
use eidola_common::spend_credentials::{ACT_L, DOMAIN_SEPARATOR};

// ---------------------------------------------------------------------------
// Key cache types
// ---------------------------------------------------------------------------

/// A decrypted issuer key held in memory.
pub struct DecryptedIssuerKey {
    pub secret_key: PrivateKey,
    pub key_hash: [u8; 32],
    /// The key's public half (CBOR), as `GET /v1/keys` serves it.
    pub public_key: Vec<u8>,
    pub request_context_scalar: Scalar,
    /// The calendar epoch this key issues in. Every cached key's windows are
    /// exactly this epoch's (see [`canonical_epoch`]).
    pub epoch: u64,
    pub issue_from: SystemTime,
    pub issue_until: SystemTime,
    /// End of acceptance (exclusive): no spend under this key is accepted
    /// at or after this instant.
    pub accept_until: SystemTime,
}

/// Decrypted issuer keys, keyed by SHA-256(pkI). Each is shared, so a proof
/// is verified under its key without holding the cache's lock.
pub type IssuerKeys = HashMap<[u8; 32], Arc<DecryptedIssuerKey>>;

/// Thread-safe cache of decrypted issuer keys ([`IssuerKeys`]).
pub type KeyCache = Arc<RwLock<IssuerKeys>>;

// ---------------------------------------------------------------------------
// Key deadlines
// ---------------------------------------------------------------------------

/// How long past a key's `accept_until` the gateway keeps the key, and every
/// nullifier recorded under it.
///
/// A spend accepted just before `accept_until` still has to finish: its
/// refund is signed when the response completes, and the stored refund token
/// answers `POST /v1/credentials/refund`. The key stays usable for that work
/// until `accept_until + RETENTION_PAST_ACCEPT`, and the gateway prunes a
/// key's nullifiers (`prune_retired_nullifiers`, the only caller of
/// `db::prune_nullifier_batch`) only after that same instant. So no nullifier
/// is pruned while its key could still accept a spend, with this whole margin
/// to spare against clock skew between gateway instances and the database.
///
/// The client stops starting spends `CREDENTIAL_SPEND_MARGIN` (10 min) before
/// `accept_until` and stops recovering at `accept_until`, so its useful
/// window ends inside this one. A refund signed after `accept_until` carries
/// no spendable value (it is a credential under the same, now-refusing key);
/// signing it only keeps a response that began in time well-formed.
pub const RETENTION_PAST_ACCEPT: Duration = Duration::from_secs(RETENTION_PAST_ACCEPT_SECS);

const _: () = assert!(
    RETENTION_PAST_ACCEPT.as_secs() > 2 * db::MAX_CLOCK_SKEW.as_secs(),
    "the retention margin must exceed the clock skew two instances can disagree by"
);

/// What a key is being used for, each with its own deadline.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KeyUse {
    /// Accepting a spend: verifying a proof and recording a fresh nullifier.
    /// Allowed while `now < accept_until`.
    Spend,
    /// Finishing a spend already accepted: signing its refund or returning
    /// its stored refund token. Allowed while `now < retain_until`.
    Refund,
}

/// The instant from which a key does nothing at all, and its nullifiers may
/// be pruned.
pub fn retain_until(accept_until: SystemTime) -> SystemTime {
    accept_until + RETENTION_PAST_ACCEPT
}

/// Whether a key whose acceptance deadline is `accept_until` may be used for
/// `key_use` at `now`.
pub fn key_usable(accept_until: SystemTime, key_use: KeyUse, now: SystemTime) -> bool {
    match key_use {
        KeyUse::Spend => now < accept_until,
        KeyUse::Refund => now < retain_until(accept_until),
    }
}

/// Whether a key's nullifiers may be pruned at `now`: only once nothing can
/// use the key any more. `db::PRUNE_NULLIFIER_BATCH` states it in SQL, given a
/// cutoff `RETENTION_PAST_ACCEPT` before a pass's reading of the clock.
pub fn nullifiers_prunable(accept_until: SystemTime, now: SystemTime) -> bool {
    now >= retain_until(accept_until)
}

/// The cached key for `key_hash`, if it may be used for `key_use` at `now`.
///
/// Every read of the cache that acts on a presented credential goes through
/// here, so a key past its deadline is refused whether or not it is cached.
pub fn usable_key<'a>(
    cache: &'a IssuerKeys,
    key_hash: &[u8; 32],
    key_use: KeyUse,
    now: SystemTime,
) -> Result<&'a Arc<DecryptedIssuerKey>, ServerError> {
    match cache.get(key_hash) {
        Some(key) if key_usable(key.accept_until, key_use, now) => Ok(key),
        _ => Err(expired_key()),
    }
}

fn expired_key() -> ServerError {
    ServerError::Unauthorized {
        message: "unknown or expired issuer key".to_string(),
    }
}

/// Drop every cached key past its retention deadline. Returns how many were
/// dropped.
pub fn evict_retired_keys(cache: &mut IssuerKeys, now: SystemTime) -> usize {
    let before = cache.len();
    cache.retain(|_, key| key_usable(key.accept_until, KeyUse::Refund, now));
    before - cache.len()
}

// ---------------------------------------------------------------------------
// Key windows: the public calendar
// ---------------------------------------------------------------------------

/// Unix seconds of `t`, if it is a whole second at or after the Unix epoch.
/// Every instant on the calendar is; anything else is not a key window.
fn whole_unix_secs(t: SystemTime) -> Option<u64> {
    let d = t.duration_since(UNIX_EPOCH).ok()?;
    (d.subsec_nanos() == 0).then_some(d.as_secs())
}

/// The calendar's windows as stored and served.
fn calendar_windows(
    issue_from: SystemTime,
    issue_until: SystemTime,
    accept_until: SystemTime,
) -> Option<EpochWindows> {
    Some(EpochWindows {
        issue_from: whole_unix_secs(issue_from)?,
        issue_until: whole_unix_secs(issue_until)?,
        accept_until: whole_unix_secs(accept_until)?,
    })
}

/// An instant as `GET /v1/keys` spells it ([`rfc3339_utc`]).
fn wire_instant(t: SystemTime) -> String {
    rfc3339_utc(whole_unix_secs(t).unwrap_or(0))
}

/// The epoch a key with these windows belongs to, or `None` if they are not
/// exactly one epoch's windows on the public calendar
/// ([`ISSUER_CALENDAR`]). A key that answers `None` is never used.
pub fn canonical_epoch(
    issue_from: SystemTime,
    issue_until: SystemTime,
    accept_until: SystemTime,
) -> Option<u64> {
    ISSUER_CALENDAR.epoch_of(calendar_windows(issue_from, issue_until, accept_until)?)
}

/// The epoch `now` falls in.
fn epoch_at(now: SystemTime) -> Result<u64, ServerError> {
    now.duration_since(UNIX_EPOCH)
        .ok()
        .and_then(|d| ISSUER_CALENDAR.epoch_at(d.as_secs()))
        .ok_or_else(|| ServerError::Internal("clock is before the issuer calendar".to_string()))
}

/// Epoch `epoch`'s three instants.
fn epoch_instants(epoch: u64) -> Result<(SystemTime, SystemTime, SystemTime), ServerError> {
    let w = ISSUER_CALENDAR
        .windows(epoch)
        .ok_or_else(|| ServerError::Internal("issuer epoch out of range".to_string()))?;
    let at = |secs: u64| UNIX_EPOCH + Duration::from_secs(secs);
    Ok((at(w.issue_from), at(w.issue_until), at(w.accept_until)))
}

/// The one refusal for a key record this gateway will not use: windows off
/// the calendar, a foreign domain separator, an id that is not its key's
/// hash, or a private key that does not decrypt under the record as it
/// stands. Logged without anything from the record.
fn refused_key_record() -> ServerError {
    warn!("refusing an issuer key record that does not authenticate");
    ServerError::Internal("issuer key record refused".to_string())
}

// ---------------------------------------------------------------------------
// Key encryption / decryption
// ---------------------------------------------------------------------------

/// HKDF info for the issuer-key wrapping key. `v2` is the format whose
/// associated data binds the record (see [`issuer_key_aad`]).
const ISSUER_KEY_WRAP_INFO: &[u8] = b"eidola-issuer-key-v2";

/// Domain separator at the head of an issuer key's associated data.
const ISSUER_KEY_AAD_LABEL: &[u8] = b"eidola/issuer-key/v2";

/// The associated data an issuer private key is encrypted under: everything
/// the gateway reads from the key's row besides the ciphertext.
///
/// `label ‖ len(id) ‖ id ‖ len(public_key) ‖ public_key ‖ len(ds) ‖ ds ‖
/// issue_from ‖ issue_until ‖ accept_until`, each length and instant a
/// big-endian `u64` (instants in Unix seconds). So a row whose id, public
/// key, domain separator or any of its three windows was edited no longer
/// decrypts, and the key is refused. Postgres holds these columns in the
/// clear; this is what makes them the enclave's statement rather than the
/// database's.
fn issuer_key_aad(
    id: &str,
    public_key: &[u8],
    domain_separator: &str,
    windows: EpochWindows,
) -> Vec<u8> {
    let mut aad = Vec::with_capacity(
        ISSUER_KEY_AAD_LABEL.len()
            + 3 * 8
            + id.len()
            + public_key.len()
            + domain_separator.len()
            + 3 * 8,
    );
    aad.extend_from_slice(ISSUER_KEY_AAD_LABEL);
    for field in [id.as_bytes(), public_key, domain_separator.as_bytes()] {
        aad.extend_from_slice(&(field.len() as u64).to_be_bytes());
        aad.extend_from_slice(field);
    }
    for instant in [
        windows.issue_from,
        windows.issue_until,
        windows.accept_until,
    ] {
        aad.extend_from_slice(&instant.to_be_bytes());
    }
    aad
}

/// Derive a per-key AES-256-GCM key from the master key using HKDF-SHA256.
fn derive_key_encryption_key(master_key: &[u8; 32], key_id: &str) -> [u8; 32] {
    let hk = hkdf::Hkdf::<Sha256>::new(Some(key_id.as_bytes()), master_key);
    let mut okm = [0u8; 32];
    hk.expand(ISSUER_KEY_WRAP_INFO, &mut okm)
        .expect("32 bytes is a valid HKDF-SHA256 output length");
    okm
}

/// Encrypt a private key with AES-256-GCM under associated data `aad`.
/// Output format: `nonce (12 bytes) || ciphertext+tag`.
fn encrypt_private_key(
    master_key: &[u8; 32],
    key_id: &str,
    aad: &[u8],
    plaintext: &[u8],
) -> Result<Vec<u8>, ServerError> {
    let aes_key = derive_key_encryption_key(master_key, key_id);
    let cipher = Aes256Gcm::new_from_slice(&aes_key)
        .map_err(|e| ServerError::Internal(format!("AES key init failed: {}", e)))?;

    let mut nonce_bytes = [0u8; 12];
    anonymous_credits::OsRng.fill_bytes(&mut nonce_bytes);
    let nonce = Nonce::from(nonce_bytes);

    let ciphertext = cipher
        .encrypt(
            &nonce,
            Payload {
                msg: plaintext,
                aad,
            },
        )
        .map_err(|e| ServerError::Internal(format!("AES encryption failed: {}", e)))?;

    let mut out = Vec::with_capacity(12 + ciphertext.len());
    out.extend_from_slice(&nonce_bytes);
    out.extend_from_slice(&ciphertext);
    Ok(out)
}

/// Decrypt a private key from the `nonce || ciphertext+tag` format, under the
/// same associated data it was encrypted with.
fn decrypt_private_key(
    master_key: &[u8; 32],
    key_id: &str,
    aad: &[u8],
    encrypted: &[u8],
) -> Result<Vec<u8>, ServerError> {
    if encrypted.len() < 12 {
        return Err(ServerError::Internal("encrypted key too short".to_string()));
    }
    let (nonce_bytes, ciphertext) = encrypted.split_at(12);
    let aes_key = derive_key_encryption_key(master_key, key_id);
    let cipher = Aes256Gcm::new_from_slice(&aes_key)
        .map_err(|e| ServerError::Internal(format!("AES key init failed: {}", e)))?;
    let nonce = Nonce::try_from(nonce_bytes)
        .map_err(|e| ServerError::Internal(format!("invalid nonce length: {}", e)))?;

    cipher
        .decrypt(
            &nonce,
            Payload {
                msg: ciphertext,
                aad,
            },
        )
        .map_err(|e| ServerError::Internal(format!("AES decryption failed: {}", e)))
}

// ---------------------------------------------------------------------------
// Refund-token sealing
// ---------------------------------------------------------------------------

/// HKDF info for the refund-token key, domain-separated from the issuer-key
/// wrapping key's (`eidola-issuer-key-v2`).
const REFUND_TOKEN_KEY_INFO: &[u8] = b"eidola-refund-token-v1";

/// First byte of every sealed refund token. A CBOR `RefundMsg` (a five-entry
/// map) begins with `0xa5`, so a bare token is told apart by this byte as
/// well as by failing to open.
const SEALED_REFUND_VERSION: u8 = 0x03;

/// Whether a stored refund is the one a spend will finally get.
///
/// Recording a spend's nullifier stores, in the same statement, a refund that
/// returns nothing (`t = 0`): a crash before settlement then costs the spend
/// its hold, never the credential's untouched balance `c − s`. Settlement
/// overwrites it with the final refund. Both successors of one spend share a
/// nullifier (it is fixed by the commitment inside the spend proof, which
/// every refund of that proof signs), so a client can spend only one of them;
/// recovery says which this is, so a client never spends the provisional one
/// while the final one may still come.
///
/// The stage is the sealed plaintext's first byte, so the database sees only
/// that the row was written again, which it already did; only the client's
/// key opens it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RefundStage {
    /// Stored when the nullifier was recorded; the request had not ended.
    Provisional,
    /// Stored when the request ended, or declared by recovery once no
    /// request was serving the spend.
    Final,
}

/// Length of the stage prefix of a sealed refund's plaintext.
const REFUND_STAGE_LEN: usize = 1;

impl RefundStage {
    fn encode(self) -> [u8; REFUND_STAGE_LEN] {
        match self {
            RefundStage::Provisional => [0x00],
            RefundStage::Final => [0x01],
        }
    }

    fn decode(bytes: &[u8]) -> Option<Self> {
        match bytes {
            [0x00] => Some(RefundStage::Provisional),
            [0x01] => Some(RefundStage::Final),
            _ => None,
        }
    }
}

/// The spends this gateway process is serving right now, by issuer key id and
/// nullifier: what lets recovery tell a provisional refund whose request is
/// still running from one a crash or a restart left behind.
///
/// A spend enters before its nullifier is recorded and leaves when the last
/// holder of its [`LiveSpend`] lets go, which is after its request's final
/// refund has been written, or its write attempted, whatever the outcome. So
/// when recovery finds a provisional refund and this set does not hold its
/// spend, no request in this process can still settle it, and recovery
/// declares it final at once (by a compare-and-swap, so a final refund from
/// anywhere that wins the row first is what the client gets instead).
///
/// The set is per process and in memory, never in the database (which is
/// outside the enclave and would learn when each request ran), and counted,
/// so two requests presenting one nullifier (a double spend, refused at
/// recording) do not end each other's entry.
///
/// **Shutting down** ([`LiveSpends::drain`]) closes the set: no spend enters
/// it again, so no nullifier is recorded from then on, and the process exits
/// only once every spend in it has left, or at a deadline past which those
/// left are a crash's, settled by recovery.
pub struct LiveSpends {
    serving: std::sync::Mutex<Serving>,
    /// Woken each time the set empties.
    emptied: tokio::sync::Notify,
    /// Set once every request still served is to end at once.
    ending: tokio::sync::watch::Sender<bool>,
}

#[derive(Default)]
struct Serving {
    spends: HashMap<(String, Vec<u8>), usize>,
    /// No spend enters once set.
    closed: bool,
}

impl Default for LiveSpends {
    fn default() -> Self {
        Self {
            serving: Default::default(),
            emptied: tokio::sync::Notify::new(),
            ending: tokio::sync::watch::Sender::new(false),
        }
    }
}

impl LiveSpends {
    /// Mark `act` as being served by this process until the returned guard,
    /// and every clone of the `Arc` it is held in, is dropped; refused (`503`)
    /// once the process is shutting down, before anything is recorded.
    pub fn serve(self: &Arc<Self>, act: &crate::auth::ActSpend) -> Result<LiveSpend, ServerError> {
        let entry = (
            hex::encode(act.issuer_key_hash),
            act.spend_proof.nullifier().to_bytes().to_vec(),
        );
        let mut serving = self.serving.lock().expect("live spends lock");
        if serving.closed {
            return Err(ServerError::ServiceUnavailable(
                "the gateway is shutting down and takes no new paid requests".to_string(),
            ));
        }
        *serving.spends.entry(entry.clone()).or_default() += 1;
        Ok(LiveSpend {
            set: Arc::clone(self),
            entry,
        })
    }

    /// Whether this process is serving the spend `(issuer_key_id, nullifier)`.
    pub fn is_live(&self, issuer_key_id: &str, nullifier: &[u8]) -> bool {
        self.serving
            .lock()
            .expect("live spends lock")
            .spends
            .contains_key(&(issuer_key_id.to_string(), nullifier.to_vec()))
    }

    /// How many spends this process is serving.
    pub fn count(&self) -> usize {
        self.serving.lock().expect("live spends lock").spends.len()
    }

    /// Stop serving, for a process that is shutting down: take no spend from
    /// now on, let the requests being served end on their own until `end_at`,
    /// end every one still running then, as early as it can be
    /// (`stream::RequestLimit`), and wait for the last to leave, after its
    /// final refund's write, until `give_up_at`. Returns how many spends were
    /// still served then: each is left with the provisional refund recorded
    /// with it, which recovery in the next process declares final, as after
    /// a crash.
    pub async fn drain(
        &self,
        end_at: tokio::time::Instant,
        give_up_at: tokio::time::Instant,
    ) -> usize {
        self.serving.lock().expect("live spends lock").closed = true;
        if tokio::time::timeout_at(end_at, self.emptied())
            .await
            .is_err()
        {
            self.ending.send_replace(true);
            let _ = tokio::time::timeout_at(give_up_at, self.emptied()).await;
        }
        self.count()
    }

    /// Resolves once every request still served is to end at once
    /// ([`LiveSpends::drain`]).
    pub(crate) async fn ending(&self) {
        let mut ending = self.ending.subscribe();
        // The sender is `self`, so the wait ends only when it is set.
        let _ = ending.wait_for(|ending| *ending).await;
    }

    /// Whether every request still served is to end at once.
    pub(crate) fn is_ending(&self) -> bool {
        *self.ending.borrow()
    }

    /// Resolves once no spend is served.
    async fn emptied(&self) {
        loop {
            let emptied = self.emptied.notified();
            tokio::pin!(emptied);
            emptied.as_mut().enable();
            if self.count() == 0 {
                return;
            }
            emptied.await;
        }
    }
}

/// One entry in [`LiveSpends`], held for exactly as long as the request it
/// names may still write its final refund.
pub struct LiveSpend {
    set: Arc<LiveSpends>,
    entry: (String, Vec<u8>),
}

impl Drop for LiveSpend {
    fn drop(&mut self) {
        let mut serving = self.set.serving.lock().expect("live spends lock");
        if let Some(count) = serving.spends.get_mut(&self.entry) {
            *count -= 1;
            if *count == 0 {
                serving.spends.remove(&self.entry);
            }
        }
        if serving.spends.is_empty() {
            self.set.emptied.notify_waiters();
        }
    }
}

/// A spend whose proof verified and which nothing has recorded yet
/// (`settlement::check_presented_spends`).
pub(crate) struct VerifiedSpend {
    pub(crate) act: crate::auth::ActSpend,
    /// What it pays, in credits.
    pub(crate) share: u128,
    /// The refund its verification signed (`t = 0`), to record with it.
    pub(crate) provisional: SignedRefund,
}

/// A spend this gateway recorded and has yet to settle.
#[derive(Clone)]
pub(crate) struct RecordedSpend {
    pub(crate) act: crate::auth::ActSpend,
    /// What it pays, in credits.
    pub(crate) share: u128,
    /// The sealed provisional refund on its row: what the final refund
    /// replaces, and the only thing it may replace ([`store_sealed_refund`]).
    pub(crate) provisional: Arc<SealedRefundToken>,
    /// Its entry in [`LiveSpends`], shared by every clone, so the entry leaves
    /// only when the last holder (the handler, or the stream task that writes
    /// the final refund) is done.
    pub(crate) _live: Arc<LiveSpend>,
}

const SEALED_REFUND_NONCE_LEN: usize = 12;

/// A refund token as it is stored in `nullifier.refund_token`: AES-256-GCM
/// under a key derived from the client's refund recovery key alone, bound to
/// its row.
///
/// The CBOR `RefundMsg` carries the refund amount `t` as a plain scalar, and
/// `t` is the hold minus the actual charge: a function of the request's
/// content lengths. Postgres is outside the enclave and assumed adversarial,
/// so the token is never written there in the clear, and what it is sealed
/// under is not something the gateway keeps: the client's key arrives with
/// the spend and again with a recovery, and lives only in enclave memory in
/// between. The database layer accepts and returns only this type, and
/// [`seal_refund_token`] is the only way to make one from a token.
///
/// Layout: `version (1) || nonce (12) || ciphertext || tag (16)`, the
/// plaintext being `stage (1) || CBOR` ([`RefundStage`]). The ciphertext is
/// exactly as long as that, and the CBOR is fixed-size (four 48-byte scalars
/// and a 49-byte point), so the length says nothing, and a provisional token
/// and a final one are the same length.
pub struct SealedRefundToken(Vec<u8>);

impl SealedRefundToken {
    /// Wrap bytes read back from the database. Nothing is checked here:
    /// [`open_refund_token`] is what decides whether they are a sealed token.
    pub(crate) fn from_stored(bytes: Vec<u8>) -> Self {
        Self(bytes)
    }

    pub(crate) fn as_bytes(&self) -> &[u8] {
        &self.0
    }
}

/// The key one spend's refund is sealed under: HKDF-SHA256 with the client's
/// refund recovery key as the input key material, salted with the issuer key
/// id.
///
/// The client's key alone: it is what keeps the stored amount from anyone
/// without the client, and nothing the operator holds is mixed in, because
/// an operator-provided secret (`CREDENTIAL_MASTER_KEY`) protects nothing
/// against the operator. Each spend's client key is its own, so the
/// random-nonce count under any one AES key is one or two.
fn derive_refund_token_key(
    refund_key: &RefundKey,
    issuer_key_id: &str,
) -> zeroize::Zeroizing<[u8; 32]> {
    let hk = hkdf::Hkdf::<Sha256>::new(Some(issuer_key_id.as_bytes()), refund_key.as_bytes());
    let mut okm = zeroize::Zeroizing::new([0u8; 32]);
    hk.expand(REFUND_TOKEN_KEY_INFO, okm.as_mut())
        .expect("32 bytes is a valid HKDF-SHA256 output length");
    okm
}

/// Associated data binding a sealed token to its row: the format version,
/// then the issuer key id (length-prefixed), then the nullifier. A token
/// copied onto another row (another nullifier, or another key's) fails to
/// open there.
fn refund_token_aad(issuer_key_id: &str, nullifier: &[u8]) -> Vec<u8> {
    let id = issuer_key_id.as_bytes();
    let mut aad = Vec::with_capacity(1 + 2 + id.len() + nullifier.len());
    aad.push(SEALED_REFUND_VERSION);
    aad.extend_from_slice(&(id.len() as u16).to_be_bytes());
    aad.extend_from_slice(id);
    aad.extend_from_slice(nullifier);
    aad
}

/// Seal a CBOR refund token, at `stage`, for storage on the nullifier row
/// `(issuer_key_id, nullifier)`.
///
/// The nonce is random rather than derived from the nullifier: a spend's row
/// is written twice (provisional, then final), and a derived nonce would
/// repeat under one key.
pub fn seal_refund_token(
    refund_key: &RefundKey,
    issuer_key_id: &str,
    nullifier: &[u8],
    stage: RefundStage,
    refund_cbor: &[u8],
) -> Result<SealedRefundToken, ServerError> {
    let key = derive_refund_token_key(refund_key, issuer_key_id);
    let cipher = Aes256Gcm::new_from_slice(key.as_ref())
        .map_err(|e| ServerError::Internal(format!("AES key init failed: {}", e)))?;

    let mut nonce_bytes = [0u8; SEALED_REFUND_NONCE_LEN];
    anonymous_credits::OsRng.fill_bytes(&mut nonce_bytes);
    let nonce = Nonce::from(nonce_bytes);
    let aad = refund_token_aad(issuer_key_id, nullifier);
    let mut plaintext =
        zeroize::Zeroizing::new(Vec::with_capacity(REFUND_STAGE_LEN + refund_cbor.len()));
    plaintext.extend_from_slice(&stage.encode());
    plaintext.extend_from_slice(refund_cbor);

    let ciphertext = cipher
        .encrypt(
            &nonce,
            Payload {
                msg: &plaintext,
                aad: &aad,
            },
        )
        .map_err(|_| ServerError::Internal("refund token sealing failed".to_string()))?;

    let mut out = Vec::with_capacity(1 + SEALED_REFUND_NONCE_LEN + ciphertext.len());
    out.push(SEALED_REFUND_VERSION);
    out.extend_from_slice(&nonce_bytes);
    out.extend_from_slice(&ciphertext);
    Ok(SealedRefundToken(out))
}

/// Open a stored refund token for the row `(issuer_key_id, nullifier)`: its
/// stage and its CBOR.
///
/// `None` for anything that is not a token sealed for this row under this
/// client key: a recovery presenting another key, a
/// token moved from another row, a bare token, or tampered bytes. The caller
/// treats that exactly as a row with no token stored.
pub fn open_refund_token(
    refund_key: &RefundKey,
    issuer_key_id: &str,
    nullifier: &[u8],
    sealed: &SealedRefundToken,
) -> Option<(RefundStage, Vec<u8>)> {
    let bytes = sealed.as_bytes();
    let (&version, rest) = bytes.split_first()?;
    if version != SEALED_REFUND_VERSION || rest.len() < SEALED_REFUND_NONCE_LEN {
        return None;
    }
    let (nonce_bytes, ciphertext) = rest.split_at(SEALED_REFUND_NONCE_LEN);
    let nonce = Nonce::try_from(nonce_bytes).ok()?;
    let key = derive_refund_token_key(refund_key, issuer_key_id);
    let cipher = Aes256Gcm::new_from_slice(key.as_ref()).ok()?;
    let aad = refund_token_aad(issuer_key_id, nullifier);
    let plaintext = cipher
        .decrypt(
            &nonce,
            Payload {
                msg: ciphertext,
                aad: &aad,
            },
        )
        .ok()?;
    if plaintext.len() < REFUND_STAGE_LEN {
        return None;
    }
    let (stage, cbor) = plaintext.split_at(REFUND_STAGE_LEN);
    Some((RefundStage::decode(stage)?, cbor.to_vec()))
}

/// Seal a spend's final refund under its client's refund recovery key and
/// store it over the provisional one on the spend's nullifier row: what every
/// ending of a request writes ([`sign_refund`]).
///
/// **Only over the provisional refund this gateway recorded**
/// ([`RecordedSpend::provisional`]): the write is a compare-and-swap, so once recovery has
/// declared the provisional refund final (by rewriting the row) a final
/// refund still in flight changes nothing, and an answer recovery gave is
/// never contradicted. Then nothing is written, and the refund reaches the
/// client only in the response.
pub(crate) async fn store_sealed_refund(
    state: &AppState,
    spend: &RecordedSpend,
    issuer_key_id: &str,
    refund_cbor: &[u8],
) -> Result<(), ServerError> {
    let act = &spend.act;
    let nullifier = act.spend_proof.nullifier().to_bytes().to_vec();
    let sealed = seal_refund_token(
        &act.refund_key,
        issuer_key_id,
        &nullifier,
        RefundStage::Final,
        refund_cbor,
    )?;
    if db::replace_refund_token(
        &state.db_pool,
        issuer_key_id,
        &nullifier,
        &spend.provisional,
        &sealed,
    )
    .await?
    {
        Ok(())
    } else {
        Err(ServerError::Internal(
            "the spend's stored refund is no longer its provisional one".to_string(),
        ))
    }
}

/// Record a spend's nullifier with `refund` stored on its row, sealed at
/// `stage`, in one statement: the sealed token stored if this call recorded
/// it, `None` if it was already recorded (and nothing was written).
///
/// Recovery of a spend that never arrived records with the final, full
/// refund; a request records its inputs together through [`record_spends`].
/// Either way no row is ever without a refund, so a crash after recording
/// loses at most the spend's hold.
pub async fn record_spend(
    state: &AppState,
    act: &crate::auth::ActSpend,
    stage: RefundStage,
    refund: &SignedRefund,
) -> Result<Option<SealedRefundToken>, ServerError> {
    Ok(record_spends(state, &[(act, refund)], stage)
        .await?
        .map(|mut sealed| sealed.remove(0)))
}

/// Record every input of one request, each nullifier with its `refund`
/// sealed at `stage` under that input's own refund recovery key, **all or
/// none** ([`db::record_nullifiers`]): the sealed tokens stored, in input
/// order, if every nullifier was recorded by this call; `None` if any was
/// already recorded, in which case nothing was written and every other input
/// is still unrecorded, so its holder recovers it (charged only the request
/// fee, [`recover_refund`]).
///
/// The chat spend records each input with its provisional refund (`t = 0`,
/// the one its pre-flight verification signed).
pub async fn record_spends(
    state: &AppState,
    inputs: &[(&crate::auth::ActSpend, &SignedRefund)],
    stage: RefundStage,
) -> Result<Option<Vec<SealedRefundToken>>, ServerError> {
    let nullifiers: Vec<Vec<u8>> = inputs
        .iter()
        .map(|(act, _)| act.spend_proof.nullifier().to_bytes().to_vec())
        .collect();
    let sealed = inputs
        .iter()
        .zip(&nullifiers)
        .map(|((act, refund), nullifier)| {
            seal_refund_token(
                &act.refund_key,
                &refund.issuer_key_id,
                nullifier,
                stage,
                &refund.cbor,
            )
        })
        .collect::<Result<Vec<_>, _>>()?;
    let rows: Vec<db::NullifierRecord<'_>> = inputs
        .iter()
        .zip(&nullifiers)
        .zip(&sealed)
        .map(|(((_, refund), nullifier), sealed)| db::NullifierRecord {
            issuer_key_id: &refund.issuer_key_id,
            value: nullifier,
            refund_token: sealed,
        })
        .collect();
    let recorded = match db::record_nullifiers(&state.db_pool, &rows).await {
        Ok(recorded) => recorded,
        // The insert's outcome is unknown: a commit can succeed while its
        // acknowledgement is lost. Read the rows back before giving up, so a
        // request whose inputs were in fact recorded goes on to settle them.
        Err(e) => {
            let mut stored = Vec::with_capacity(rows.len());
            for row in &rows {
                match db::get_refund_token(&state.db_pool, row.issuer_key_id, row.value).await {
                    Ok(token) => stored.push(token),
                    Err(_) => return Err(e),
                }
            }
            if !recorded_by_this_call(&stored, &sealed) {
                return Err(e);
            }
            true
        }
    };
    Ok(recorded.then_some(sealed))
}

/// Whether the rows read back after a recording whose outcome was unknown
/// (`stored`, in input order) are the ones that recording wrote: every row
/// present and holding exactly the token sealed for it (`sealed`). A seal's
/// nonce is random, so a row another request recorded (a replay, a recovery)
/// never holds this call's token. The insert is all or none, so anything
/// short of every row is not this call's.
fn recorded_by_this_call(
    stored: &[Option<SealedRefundToken>],
    sealed: &[SealedRefundToken],
) -> bool {
    stored.len() == sealed.len()
        && stored.iter().zip(sealed).all(|(stored, sealed)| {
            stored
                .as_ref()
                .is_some_and(|stored| stored.as_bytes() == sealed.as_bytes())
        })
}

// ---------------------------------------------------------------------------
// Issuance parameters
// ---------------------------------------------------------------------------

/// This deployment's issuance parameters, derived from its domain separator
/// ([`DOMAIN_SEPARATOR`]): built once per process, when [`AppState::new`]
/// forces them, and shared by every key, verification and signing.
pub fn params() -> &'static Params {
    static PARAMS: LazyLock<Params> = LazyLock::new(|| {
        Params::from_domain_separator(DOMAIN_SEPARATOR)
            .expect("the deployment's domain separator is well formed")
    });
    &PARAMS
}

// ---------------------------------------------------------------------------
// Issuer key ID and request context (ACT Privacy Pass spec)
// ---------------------------------------------------------------------------

/// ACT token type (provisional, pending IANA assignment).
pub const ACT_TOKEN_TYPE: u16 = 0xE5AD;

/// Issuer name used in TokenChallenge and request_context construction.
const ISSUER_NAME: &str = "eidola";

/// Origin info used in TokenChallenge and request_context construction.
const ORIGIN_INFO: &str = "inference";

/// Compute the issuer key ID as SHA-256(pkI_serialized).
///
/// Per draft-schlesinger-privacypass-act-01, Section 6.
pub fn compute_key_hash(public_key_bytes: &[u8]) -> [u8; 32] {
    Sha256::digest(public_key_bytes).into()
}

/// Compute the request_context bytes.
///
/// Per draft-schlesinger-privacypass-act-01, Section 9.2:
/// `request_context = concat(issuer_name, origin_info, credential_context, issuer_key_id)`
///
/// We use empty `credential_context` (key rotation handles expiration).
pub fn compute_request_context(key_hash: &[u8; 32]) -> Vec<u8> {
    let mut ctx = Vec::new();
    ctx.extend_from_slice(ISSUER_NAME.as_bytes());
    ctx.extend_from_slice(ORIGIN_INFO.as_bytes());
    // credential_context is empty
    ctx.extend_from_slice(key_hash);
    ctx
}

/// The `ctx` scalar of ACT operations under a key: the SHA-256 digest of its
/// request_context bytes, read as a big-endian integer (always below the
/// P-384 group order, so distinct digests give distinct scalars).
pub fn request_context_to_scalar(request_context: &[u8]) -> Scalar {
    scalar_from_digest(&Sha256::digest(request_context).into())
}

/// Serialize a TokenChallenge structure.
///
/// Per draft-schlesinger-privacypass-act-01, Section 7:
/// ```text
/// struct {
///     uint16_t token_type = 0xE5AD;
///     opaque issuer_name<1..2^16-1>;
///     opaque redemption_context<0..32>;
///     opaque origin_info<0..2^16-1>;
///     opaque credential_context<0..32>;
/// } TokenChallenge;
/// ```
///
/// We use empty `redemption_context` and `credential_context` (no per-request
/// freshness needed since we have nullifiers, and key rotation handles expiration).
pub fn serialize_token_challenge() -> Vec<u8> {
    let mut buf = Vec::new();
    // token_type (2 bytes, big-endian)
    buf.extend_from_slice(&ACT_TOKEN_TYPE.to_be_bytes());
    // issuer_name with 2-byte length prefix
    buf.extend_from_slice(&(ISSUER_NAME.len() as u16).to_be_bytes());
    buf.extend_from_slice(ISSUER_NAME.as_bytes());
    // redemption_context with 1-byte length prefix (empty)
    buf.push(0);
    // origin_info with 2-byte length prefix
    buf.extend_from_slice(&(ORIGIN_INFO.len() as u16).to_be_bytes());
    buf.extend_from_slice(ORIGIN_INFO.as_bytes());
    // credential_context with 1-byte length prefix (empty)
    buf.push(0);
    buf
}

/// Compute the expected challenge_digest = SHA-256(TokenChallenge).
pub fn compute_challenge_digest() -> [u8; 32] {
    Sha256::digest(serialize_token_challenge()).into()
}

// ---------------------------------------------------------------------------
// Key lifecycle
// ---------------------------------------------------------------------------

/// Authenticate an issuer key row and insert it into the cache. Returns the
/// key hash.
///
/// The row is used only if its windows are exactly one epoch's on the public
/// calendar, its domain separator is this deployment's, its id is the hash
/// of its public key, and its private key decrypts under associated data
/// binding all of them ([`issuer_key_aad`]). Anything else is refused
/// ([`refused_key_record`]): Postgres can edit a plain column, but not one
/// that is bound into the ciphertext.
fn cache_key(
    cache: &mut IssuerKeys,
    master_key: &[u8; 32],
    row: &db::IssuerKeyRow,
) -> Result<[u8; 32], ServerError> {
    let key_hash = compute_key_hash(&row.public_key);
    if cache.contains_key(&key_hash) {
        return Ok(key_hash);
    }
    if row.id != hex::encode(key_hash) || row.domain_separator != DOMAIN_SEPARATOR {
        return Err(refused_key_record());
    }
    let (Some(windows), Some(epoch)) = (
        calendar_windows(row.issue_from, row.issue_until, row.accept_until),
        canonical_epoch(row.issue_from, row.issue_until, row.accept_until),
    ) else {
        return Err(refused_key_record());
    };
    let aad = issuer_key_aad(&row.id, &row.public_key, &row.domain_separator, windows);
    let plaintext = decrypt_private_key(master_key, &row.id, &aad, &row.private_key_enc)
        .map_err(|_| refused_key_record())?;
    let secret_key = PrivateKey::from_cbor(&plaintext).map_err(|_| refused_key_record())?;
    let request_context = compute_request_context(&key_hash);
    let request_context_scalar = request_context_to_scalar(&request_context);
    cache.insert(
        key_hash,
        Arc::new(DecryptedIssuerKey {
            secret_key,
            key_hash,
            public_key: row.public_key.clone(),
            request_context_scalar,
            epoch,
            issue_from: row.issue_from,
            issue_until: row.issue_until,
            accept_until: row.accept_until,
        }),
    );
    Ok(key_hash)
}

/// Generate a new issuer key pair for calendar epoch `epoch` and build a row
/// ready for insertion. Its windows are the epoch's and nothing else, and
/// they are bound into the encryption of its private key.
fn generate_key(master_key: &[u8; 32], epoch: u64) -> Result<db::IssuerKeyRow, ServerError> {
    let secret_key = PrivateKey::random(OsRng);
    let public_key_cbor = secret_key
        .public()
        .to_cbor()
        .map_err(|e| ServerError::Internal(format!("failed to encode public key: {}", e)))?;
    let id = hex::encode(compute_key_hash(&public_key_cbor));
    let private_key_cbor = secret_key
        .to_cbor()
        .map_err(|e| ServerError::Internal(format!("failed to encode private key: {}", e)))?;

    let (issue_from, issue_until, accept_until) = epoch_instants(epoch)?;
    let windows = calendar_windows(issue_from, issue_until, accept_until)
        .ok_or_else(|| ServerError::Internal("issuer epoch out of range".to_string()))?;
    let aad = issuer_key_aad(&id, &public_key_cbor, DOMAIN_SEPARATOR, windows);
    let encrypted = encrypt_private_key(master_key, &id, &aad, &private_key_cbor)?;

    Ok(db::IssuerKeyRow {
        id,
        private_key_enc: encrypted,
        public_key: public_key_cbor,
        domain_separator: DOMAIN_SEPARATOR.to_string(),
        issue_from,
        issue_until,
        accept_until,
    })
}

/// The one cached key for `epoch`: `Ok(None)` if there is none, and a refusal
/// if there is more than one. An honest gateway holds exactly one key per
/// epoch, so two can only mean a database that hid one key from some
/// instance until it minted another; issuing under either would put the
/// clients who got it in a smaller set than the epoch's, so neither is used
/// for issuance. (Both still accept spends: each is genuinely this
/// deployment's key, and tokens already issued under it were paid for.)
fn sole_key_for_epoch(cache: &IssuerKeys, epoch: u64) -> Result<Option<[u8; 32]>, ServerError> {
    let mut keys = cache.values().filter(|k| k.epoch == epoch);
    match (keys.next(), keys.next()) {
        (None, _) => Ok(None),
        (Some(k), None) => Ok(Some(k.key_hash)),
        (Some(_), Some(_)) => {
            warn!("more than one issuer key for the current epoch; refusing to issue under either");
            Err(ServerError::Internal(
                "more than one issuer key for one epoch".to_string(),
            ))
        }
    }
}

/// Which epoch's key to mint, given the epochs among the current and the
/// next that the database shows a key for (`present`), the current epoch,
/// and the epochs this gateway already holds keys for. `Ok(None)` when both
/// keys exist.
///
/// The current key first, then the next one, so a client can see the next
/// epoch's key a whole epoch before it issues. Never a key for an epoch this
/// gateway already holds one for: a database that stopped showing a key this
/// instance has cached is refused rather than answered with a second key for
/// that epoch, which is how a hidden row would otherwise split the epoch's
/// anonymity set.
fn epoch_to_mint(
    present: &std::collections::HashSet<u64>,
    current: u64,
    held: &std::collections::HashSet<u64>,
) -> Result<Option<u64>, ServerError> {
    let Some(wanted) = [current, current + 1]
        .into_iter()
        .find(|e| !present.contains(e))
    else {
        return Ok(None);
    };
    if held.contains(&wanted) {
        warn!(
            "the database shows no issuer key for an epoch this gateway holds one for; \
             refusing to mint a second"
        );
        return Err(ServerError::Internal(
            "issuer key missing from the database".to_string(),
        ));
    }
    Ok(Some(wanted))
}

/// Most passes [`ensure_keys`] makes over the database before it loads what
/// is there: two can each mint a key, and the rest are for races lost to
/// another instance.
const MINT_ATTEMPTS: u32 = 8;

/// The pause before the first retry of a lost race; each later one waits one
/// more.
const MINT_RETRY_PAUSE: Duration = Duration::from_millis(50);

/// Ensure that the current epoch's key and the next epoch's key exist in the
/// database and are cached in memory. Returns the current key's hash (for
/// issuance).
///
/// Keys sit on the public calendar ([`ISSUER_CALENDAR`]): epoch `n`'s key is
/// the one whose windows are epoch `n`'s, whenever and by whichever instance
/// it was minted, so a restart or a late rotation cannot shift a boundary.
/// One key per epoch: a gateway never mints a key for an epoch it already
/// holds one for, even when the database no longer shows it.
///
/// Race safety: uses a serializable transaction (and the table's one key
/// per separator and `issue_from`) so concurrent server instances cannot create duplicate keys.
pub async fn ensure_keys(
    key_cache: &KeyCache,
    master_key: &[u8; 32],
    pool: &deadpool_postgres::Pool,
) -> Result<[u8; 32], ServerError> {
    let current = epoch_at(SystemTime::now())?;

    // Fast path: the current key and the next are already cached.
    {
        let cache = key_cache.read().await;
        if let Some(hash) = sole_key_for_epoch(&cache, current)?
            && cache.values().any(|k| k.epoch == current + 1)
        {
            return Ok(hash);
        }
    }

    // Slow path: check the database and provision any missing keys.
    // We may need to create up to 2 keys (current + next), or just the next one.
    for attempt in 0..MINT_ATTEMPTS {
        let mk = *master_key;
        let held: std::collections::HashSet<u64> =
            key_cache.read().await.values().map(|k| k.epoch).collect();
        let current = epoch_at(SystemTime::now())?;
        let wanted = [epoch_instants(current)?.0, epoch_instants(current + 1)?.0];

        let result = db::insert_issuer_key_checked(pool, DOMAIN_SEPARATOR, &wanted, move |rows| {
            // A row occupies its epoch's slot (unique per separator and
            // `issue_from`) whether or not it authenticates; one that does
            // not is refused when it is loaded, below.
            let present = rows
                .iter()
                .filter_map(|r| {
                    let secs = whole_unix_secs(r.issue_from)?;
                    ISSUER_CALENDAR.epoch_at(secs)
                })
                .collect();
            match epoch_to_mint(&present, current, &held)? {
                Some(epoch) => Ok(Some(generate_key(&mk, epoch)?)),
                None => Ok(None),
            }
        })
        .await;

        match result {
            Ok(Some(inserted)) => {
                info!(
                    "provisioned issuer key {} (issue_from={})",
                    inserted.id,
                    wire_instant(inserted.issue_from)
                );
                // Cache it and loop to check if we need another key.
                let mut cache = key_cache.write().await;
                cache_key(&mut cache, master_key, &inserted)?;
                continue;
            }
            Ok(None) => {
                // No key needed — break out and load from DB.
                break;
            }
            // Another instance raced us: read again, and mint only what is
            // still missing.
            Err(db::MintError::LostRace(_)) if attempt + 1 < MINT_ATTEMPTS => {
                info!("key provisioning conflict, retrying");
                tokio::time::sleep(MINT_RETRY_PAUSE * (attempt + 1)).await;
            }
            Err(db::MintError::LostRace(e) | db::MintError::Failed(e)) => return Err(e),
        }
    }

    // Load all valid keys from DB into cache, authenticating each; a row that
    // does not authenticate is refused (and logged) and the rest still load.
    // Re-read the epoch: the provisioning round-trips may have crossed a
    // boundary.
    let rows = db::get_valid_issuer_keys(pool, DOMAIN_SEPARATOR).await?;
    let mut cache = key_cache.write().await;
    for row in &rows {
        let _ = cache_key(&mut cache, master_key, row);
    }
    let current = epoch_at(SystemTime::now())?;
    sole_key_for_epoch(&cache, current)?.ok_or_else(|| {
        ServerError::Internal("no current issuer key found after provisioning".to_string())
    })
}

/// Make sure the issuer key for `key_hash` is cached and usable for
/// `key_use`, checking the cache first and then the database.
///
/// The deadline is checked on both paths: a cached key past it is refused
/// (and dropped once past retention), never answered from memory. A key
/// read from the database is authenticated ([`cache_key`]) before its
/// deadline is read, so the deadline checked is the one bound to the key.
pub async fn load_key(
    key_cache: &KeyCache,
    master_key: &[u8; 32],
    pool: &deadpool_postgres::Pool,
    key_hash: &[u8; 32],
    key_use: KeyUse,
) -> Result<(), ServerError> {
    let now = SystemTime::now();

    // Fast path: already in cache.
    {
        let cache = key_cache.read().await;
        if let Some(key) = cache.get(key_hash) {
            if key_usable(key.accept_until, key_use, now) {
                return Ok(());
            }
            let retired = !key_usable(key.accept_until, KeyUse::Refund, now);
            drop(cache);
            if retired {
                key_cache.write().await.remove(key_hash);
            }
            return Err(expired_key());
        }
    }

    // Slow path: load from DB by key hash. The query returns any key still
    // retained; the deadline for this use is checked here, on our clock,
    // against the authenticated record.
    let row = db::get_issuer_key_by_hash(pool, key_hash, RETENTION_PAST_ACCEPT)
        .await?
        .ok_or_else(expired_key)?;
    if !key_usable(row.accept_until, KeyUse::Refund, now) {
        return Err(expired_key());
    }

    let mut cache = key_cache.write().await;
    let hash = cache_key(&mut cache, master_key, &row).map_err(|_| expired_key())?;
    let accept_until = cache[&hash].accept_until;
    if !key_usable(accept_until, key_use, now) {
        return Err(expired_key());
    }
    Ok(())
}

/// Verify `act`'s spend proof under `key` and, only if it verifies, sign a
/// refund returning `t` credits.
///
/// This is the gateway's one call into the ACT spend verifier. The crate has
/// no verify-only operation for a spend, whose verification needs the
/// issuer's private key: `PrivateKey::refund` verifies the proof and then signs, and the refund it
/// signs commits to `t` (both its signature and its proof of correctness are
/// computed over it), so a refund signed for one `t` cannot be turned into
/// one for another. A caller that does not yet know its final `t` therefore
/// verifies here and discards the refund, and verifies again when it signs:
/// the chat spend does, since its `t` is known only once the response is
/// settled (`settlement::check_presented_spends`, then [`sign_refund`]). Recovery
/// knows its `t` (the share less the request fee) before it reads the
/// database, so it verifies once ([`verify_and_sign_refused_refund`]).
///
/// Every verification passes through here, which is what the
/// `verification_count` seam counts in tests.
fn verify_and_refund(
    key: &DecryptedIssuerKey,
    act: &crate::auth::ActSpend,
    t: Scalar,
) -> Result<anonymous_credits::p384::Refund, anonymous_credits::p384::ErrorCode> {
    #[cfg(test)]
    verification_count::record(&act.spend_proof);
    key.secret_key
        .refund::<ACT_L>(params(), &act.spend_proof, t, OsRng)
}

/// The refusal for a presented spend whose request context is not `key`'s.
pub(crate) fn check_presented_context(
    key: &DecryptedIssuerKey,
    act: &crate::auth::ActSpend,
) -> Result<(), ServerError> {
    if act.spend_proof.context() != key.request_context_scalar {
        return Err(ServerError::Unauthorized {
            message: "invalid request_context in spend proof".to_string(),
        });
    }
    Ok(())
}

/// The share a presented spend pays, in credits: its proof's charge, which
/// must fit the credential's `ACT_L` bits and be at least one credit.
///
/// A zero share pays for nothing (the request fee is capped at the share), so
/// a spend presenting one would have the gateway verify, record and sign for
/// free, and is a degree of freedom a client could be recognised by. The chat
/// spend and recovery both refuse it here, before the proof is verified and
/// before anything about the spend is read or recorded.
pub(crate) fn presented_share(act: &crate::auth::ActSpend) -> Result<u128, ServerError> {
    let share = anonymous_credits::p384::scalar_to_credit::<ACT_L>(&act.spend_proof.charge())
        .map_err(|_| ServerError::BadRequest {
            message: "invalid charge amount in spend proof".to_string(),
        })?;
    if share == 0 {
        return Err(ServerError::BadRequest {
            message: "a spend's share must be at least one credit".to_string(),
        });
    }
    Ok(share)
}

fn invalid_spend_proof() -> ServerError {
    ServerError::Unauthorized {
        message: "invalid spend proof".to_string(),
    }
}

/// Check a presented spend proof against the key it names: its request
/// context must be this key's, and the proof must verify under this key.
///
/// Nothing is recorded. The refund the one verification signs, for `t = 0`
/// (see [`verify_and_refund`] on why it signs one), is returned: it is the
/// spend's provisional refund, stored with its nullifier ([`record_spend`])
/// so a crash before settlement still leaves the credential's untouched
/// balance recoverable. The chat spend calls this before it records the
/// nullifier, so a proof that does not verify never reaches the database.
/// Recovery, which knows its refund already, verifies with
/// [`verify_and_sign_refused_refund`] instead.
pub fn verify_presented_spend(
    key: &DecryptedIssuerKey,
    act: &crate::auth::ActSpend,
) -> Result<SignedRefund, ServerError> {
    check_presented_context(key, act)?;
    let refund = verify_and_refund(key, act, Scalar::ZERO).map_err(|_| invalid_spend_proof())?;
    SignedRefund::encode(act, refund)
}

/// A refund signed for a spend, CBOR-encoded, with the id of the key that
/// signed it: the spent credential's own key.
pub struct SignedRefund {
    pub cbor: Vec<u8>,
    pub issuer_key_id: String,
}

impl SignedRefund {
    fn encode(
        act: &crate::auth::ActSpend,
        refund: anonymous_credits::p384::Refund,
    ) -> Result<Self, ServerError> {
        let cbor = refund
            .to_cbor()
            .map_err(|e| ServerError::Internal(format!("refund CBOR encoding failed: {e:?}")))?;
        Ok(Self {
            cbor,
            issuer_key_id: hex::encode(act.issuer_key_hash),
        })
    }
}

/// Check a presented spend proof as [`verify_presented_spend`] does, and
/// keep the refund that one verification signs: the refund of a request that
/// was refused before an engine produced anything, returning the share `s`
/// ([`presented_share`]) less the request fee
/// (`s − eidola_common::pricing::refused_charge(s)`). The proof is verified
/// exactly once.
///
/// `key` is the one `act` names ([`spent_key`]). Nothing is recorded: a
/// refund signed here leaves the gateway only if the caller goes on to record
/// the spend's nullifier, so signing it before the database is read changes
/// nothing anyone sees.
pub fn verify_and_sign_refused_refund(
    key: &DecryptedIssuerKey,
    act: &crate::auth::ActSpend,
    share: u128,
) -> Result<SignedRefund, ServerError> {
    check_spent_key(key, act)?;
    check_presented_context(key, act)?;
    let t = credit_to_scalar::<ACT_L>(share - eidola_common::pricing::refused_charge(share))
        .map_err(|_| invalid_spend_proof())?;
    // Any refusal is the proof's: `0 <= t <= s` by construction.
    let refund = verify_and_refund(key, act, t).map_err(|_| invalid_spend_proof())?;
    SignedRefund::encode(act, refund)
}

/// The key a refund for `act` is signed under: the one the spent credential
/// names (`act.issuer_key_hash`), never the current issuing key, while it is
/// still usable for [`KeyUse::Refund`] at `now`. A refund is a credential
/// under the same key as the one it replaces, so it lapses at that key's
/// `accept_until`, and a spend near the end of an epoch cannot carry value
/// into a later one.
///
/// Shared, so the cache's lock is not held while the proof is verified.
pub fn spent_key(
    cache: &IssuerKeys,
    act: &crate::auth::ActSpend,
    now: SystemTime,
) -> Result<Arc<DecryptedIssuerKey>, ServerError> {
    usable_key(cache, &act.issuer_key_hash, KeyUse::Refund, now).cloned()
}

/// Refuse to sign for `act` under any key but its own ([`spent_key`]).
fn check_spent_key(
    key: &DecryptedIssuerKey,
    act: &crate::auth::ActSpend,
) -> Result<(), ServerError> {
    if key.key_hash != act.issuer_key_hash {
        return Err(ServerError::Internal(
            "a refund is signed only under the spent credential's own key".to_string(),
        ));
    }
    Ok(())
}

/// Sign the refund for a spent credential under `key`, its own
/// ([`spent_key`]), returning its CBOR encoding and the id of the key that
/// signed it.
///
/// Signing verifies the proof again ([`verify_and_refund`]): the chat spend's
/// second verification, which the crate does not let it skip.
pub fn sign_refund_under(
    key: &DecryptedIssuerKey,
    act: &crate::auth::ActSpend,
    refund_credits: u128,
) -> Result<(Vec<u8>, String), ServerError> {
    check_spent_key(key, act)?;
    let t = credit_to_scalar::<ACT_L>(refund_credits)
        .map_err(|e| ServerError::Internal(format!("invalid refund amount: {e:?}")))?;
    let refund = verify_and_refund(key, act, t)
        .map_err(|e| ServerError::Internal(format!("refund issuance failed: {e:?}")))?;
    let signed = SignedRefund::encode(act, refund)?;
    Ok((signed.cbor, signed.issuer_key_id))
}

/// [`sign_refund_under`] the key [`spent_key`] finds in `cache` at `now`.
pub fn sign_refund(
    cache: &IssuerKeys,
    act: &crate::auth::ActSpend,
    refund_credits: u128,
    now: SystemTime,
) -> Result<(Vec<u8>, String), ServerError> {
    let key = spent_key(cache, act, now)?;
    sign_refund_under(&key, act, refund_credits)
}

/// How many times each spend proof has been through the verifier, keyed by
/// its nullifier (unique to the proof), so tests running in parallel count
/// their own proofs only. A clone of a spend counts as the same spend.
#[cfg(test)]
pub(crate) mod verification_count {
    use std::collections::HashMap;
    use std::sync::{Mutex, OnceLock};

    use anonymous_credits::p384::SpendProof;

    fn counts() -> &'static Mutex<HashMap<Vec<u8>, usize>> {
        static COUNTS: OnceLock<Mutex<HashMap<Vec<u8>, usize>>> = OnceLock::new();
        COUNTS.get_or_init(Default::default)
    }

    pub(crate) fn record(proof: &SpendProof<{ super::ACT_L }>) {
        *counts()
            .lock()
            .unwrap()
            .entry(proof.nullifier().to_bytes().to_vec())
            .or_default() += 1;
    }

    /// How many times `proof` has been verified so far.
    pub(crate) fn of(proof: &SpendProof<{ super::ACT_L }>) -> usize {
        counts()
            .lock()
            .unwrap()
            .get(proof.nullifier().to_bytes().as_slice())
            .copied()
            .unwrap_or(0)
    }
}

/// Periodic key rotation check interval: 1 hour.
const KEY_CHECK_INTERVAL: Duration = Duration::from_secs(3600);

/// Maximum random jitter added to the check interval.
const KEY_CHECK_JITTER: Duration = Duration::from_secs(300);

/// Heap blocks one pruning batch walks: about 8 MiB of the nullifier table,
/// so one batch's transaction, and the WAL it writes, stay small however
/// large the cohort a key retires with.
const PRUNE_BATCH_BLOCKS: std::num::NonZeroU32 = std::num::NonZeroU32::new(1000).unwrap();

/// Pause between pruning batches, spreading a pass's writes out.
const PRUNE_BATCH_PAUSE: Duration = Duration::from_millis(100);

/// Prune the nullifiers of every key past its retention at `now`
/// (`retain_until(accept_until) < now`), one batch of `blocks` heap blocks at
/// a time with `pause` between batches. Returns how many were pruned.
///
/// `now` is the reading `db::check_clock_skew` validated against both clocks,
/// and the whole pass prunes against it: a clock that jumps after the check
/// cannot bring a key still in its window into the pass.
///
/// A pass that finds another gateway holding the pruning lock at its first
/// batch gives way: that one is pruning the same rows. Later in the pass the
/// lock may belong to a pass that has just started, so the batch waits a
/// pause and tries the same blocks again. Each batch commits on its own, so
/// the future may be dropped at any point; the next pass starts over and
/// finds only what is left.
pub(crate) async fn prune_retired_nullifiers(
    pool: &deadpool_postgres::Pool,
    now: SystemTime,
    blocks: std::num::NonZeroU32,
    pause: Duration,
) -> Result<i64, ServerError> {
    let Some(retired_before) = now.checked_sub(RETENTION_PAST_ACCEPT) else {
        return Ok(0);
    };
    let mut total = 0;
    let mut from_block = 0;
    loop {
        match db::prune_nullifier_batch(pool, retired_before, from_block, blocks).await? {
            db::PruneBatch::Busy if from_block == 0 => return Ok(total),
            db::PruneBatch::Busy => {}
            db::PruneBatch::Pruned { pruned, next_block } => {
                total += pruned;
                let Some(next_block) = next_block else {
                    return Ok(total);
                };
                from_block = next_block;
            }
        }
        tokio::time::sleep(pause).await;
    }
}

/// Spawn a background task that periodically ensures keys are provisioned.
pub fn spawn_key_rotation_task(
    key_cache: KeyCache,
    master_key: [u8; 32],
    pool: deadpool_postgres::Pool,
) {
    tokio::spawn(async move {
        loop {
            // Sleep with jitter.
            let jitter_secs = OsRng.next_u64() % KEY_CHECK_JITTER.as_secs();
            let sleep_dur = KEY_CHECK_INTERVAL + Duration::from_secs(jitter_secs);
            tokio::time::sleep(sleep_dur).await;

            // Re-verify clock agreement before each rotation iteration.
            // Drift can develop during a long process lifetime (NTP
            // hiccups, hypervisor migration, etc.); skipping the
            // iteration is safer than provisioning a key with a bogus
            // issuance window. The next iteration will retry. The reading
            // the check validated serves eviction and pruning.
            let now = match db::check_clock_skew(&pool, db::MAX_CLOCK_SKEW).await {
                Ok(now) => now,
                Err(e) => {
                    warn!("skipping key rotation iteration: {}", e);
                    continue;
                }
            };
            let evicted = evict_retired_keys(&mut *key_cache.write().await, now);
            if evicted > 0 {
                info!("evicted {evicted} retired issuer key(s) from the cache");
            }

            match ensure_keys(&key_cache, &master_key, &pool).await {
                Ok(key_hash) => {
                    info!("periodic key check: current key {}", hex::encode(key_hash));
                }
                Err(e) => {
                    warn!("periodic key check failed: {}", e);
                }
            }

            // Same deadline as the eviction above: a key's nullifiers go
            // only once nothing can use the key.
            match prune_retired_nullifiers(&pool, now, PRUNE_BATCH_BLOCKS, PRUNE_BATCH_PAUSE).await
            {
                Ok(0) => {}
                Ok(n) => info!("pruned {n} nullifier(s) of retired issuer keys"),
                Err(e) => warn!("nullifier pruning failed: {}", e),
            }
        }
    });
}

// ---------------------------------------------------------------------------
// Request / response types
// ---------------------------------------------------------------------------

/// A single issuer public key in the `GET /v1/keys` response.
#[derive(Serialize, ToSchema)]
pub struct IssuerKeyResponse {
    /// Issuer key ID: hex-encoded SHA-256(pkI_serialized).
    pub id: String,
    /// Base64url-encoded CBOR public key (compressed SEC1 P-384 point).
    pub public_key: String,
    /// Domain separator used for parameter generation.
    pub domain_separator: String,
    /// Start of the issuance window (ISO 8601).
    pub issue_from: String,
    /// End of the issuance window (ISO 8601).
    pub issue_until: String,
    /// End of the acceptance window (ISO 8601).
    pub accept_until: String,
}

/// Response for `GET /v1/keys`.
#[derive(Serialize, ToSchema)]
pub struct ListKeysResponse {
    pub data: Vec<IssuerKeyResponse>,
}

/// Request body for `POST /v1/credentials/issue`.
#[derive(Deserialize, ToSchema)]
#[serde(deny_unknown_fields)]
pub struct IssueCredentialsRequest {
    /// Base64url-encoded (unpadded) CBOR `IssuanceRequest`: the blinded
    /// request, exactly as it was sent to the account service.
    pub issuance_request: String,
    /// The account service's issuance authorization for this request
    /// (unpadded base64url), as it returned it.
    pub authorization: String,
}

/// Response for `POST /v1/credentials/issue`.
#[derive(Serialize, ToSchema)]
pub struct IssueCredentialsResponse {
    /// Base64url-encoded (unpadded) CBOR `IssuanceResponse`.
    pub issuance_response: String,
    /// Issuer key identifier: hex-encoded SHA-256(pkI_serialized).
    pub issuer_key_id: String,
    /// Number of credits issued.
    pub credits: i64,
}

// ---------------------------------------------------------------------------
// Handlers
// ---------------------------------------------------------------------------

/// `GET /v1/keys` — list valid issuer public keys (unauthenticated).
#[utoipa::path(
    get,
    path = "/v1/keys",
    tag = "Public",
    responses(
        (status = 200, description = "Valid issuer public keys", body = ListKeysResponse),
    )
)]
pub async fn list_keys(
    State(state): State<AppState>,
) -> Result<Json<ListKeysResponse>, ServerError> {
    // Served from the cache, never straight from Postgres: every cached key
    // was authenticated against its own record when it was loaded, so what a
    // client is told about a key's windows is what the enclave bound to it.
    // A failure here (say, two keys for the current epoch) still lists what
    // is held, so a client can see it and refuse.
    if let Err(e) = ensure_keys(
        &state.credential_key_cache,
        &state.credential_master_key,
        &state.db_pool,
    )
    .await
    {
        warn!("issuer key check before listing failed: {}", e);
    }
    let now = SystemTime::now();
    let cache = state.credential_key_cache.read().await;
    let mut keys: Vec<&Arc<DecryptedIssuerKey>> = cache
        .values()
        .filter(|k| key_usable(k.accept_until, KeyUse::Spend, now))
        .collect();
    keys.sort_by_key(|k| (k.issue_from, k.key_hash));

    let data: Vec<IssuerKeyResponse> = keys
        .into_iter()
        .map(|k| IssuerKeyResponse {
            id: hex::encode(k.key_hash),
            public_key: URL_SAFE_NO_PAD.encode(&k.public_key),
            domain_separator: DOMAIN_SEPARATOR.to_string(),
            // The calendar's one spelling, which the client compares
            // byte for byte. Every cached key's instants are whole seconds.
            issue_from: wire_instant(k.issue_from),
            issue_until: wire_instant(k.issue_until),
            accept_until: wire_instant(k.accept_until),
        })
        .collect();

    Ok(Json(ListKeysResponse { data }))
}

/// `POST /v1/credentials/issue` — sign a blinded issuance request the
/// account service authorized.
///
/// The account service authenticates the account, applies its checks and
/// debits it, then authenticates an authorization over the issuer key, the
/// credits and the digest of the blinded request with HMAC-SHA256
/// (`eidola_common::issuance_authorization`). This endpoint checks the tag
/// under the one of `ISSUANCE_AUTHORIZATION_KEYS` the authorization names,
/// recomputes the digest from the request presented, and signs under the
/// named key while it still accepts spends. Nothing is stored: a replay of
/// one authorization can only be answered for the same commitment, so it
/// yields a credential with the same nullifier, which spends once.
#[utoipa::path(
    post,
    path = "/v1/credentials/issue",
    tag = "Linked",
    request_body = IssueCredentialsRequest,
    responses(
        (status = 200, description = "Credential issued", body = IssueCredentialsResponse),
        (status = 400, description = "Malformed request or authorization", body = crate::types::ErrorResponse),
        (status = 401, description = "The authorization is not made under an accepted key for this request", body = crate::types::ErrorResponse),
        (status = 409, description = "The named issuer key no longer accepts spends", body = crate::types::ErrorResponse),
        (status = 408, description = "The request body did not arrive within the gateway's read deadline", body = crate::types::ErrorResponse),
        (status = 503, description = "Issuance is not configured, the named issuer key does not issue yet, or the gateway is at capacity reading request bodies or signing (with `Retry-After`); try again", body = crate::types::ErrorResponse, headers(("Retry-After" = u32, description = "Seconds to wait before trying again, sent when the gateway refused for load"))),
    )
)]
pub async fn issue_credentials(
    State(state): State<AppState>,
    crate::body::LoggedJson(request): crate::body::LoggedJson<IssueCredentialsRequest>,
) -> Result<Json<IssueCredentialsResponse>, ServerError> {
    // Counted, never logged: a timestamped line per issuance could be matched
    // by time against the anonymous spends that follow.
    let mut outcome = "invalid";
    let result = issue(&state, request, &mut outcome).await;
    crate::telemetry::metrics::CREDENTIAL_ISSUANCE
        .add(1, &[opentelemetry::KeyValue::new("outcome", outcome)]);
    if let Ok(Json(issued)) = &result {
        crate::telemetry::metrics::CREDENTIAL_ISSUED_CREDITS.add(issued.credits as u64, &[]);
    }
    result
}

/// [`issue_credentials`] for one request, setting `outcome` to the
/// `credentials.issuance` label its answer is counted under.
async fn issue(
    state: &AppState,
    request: IssueCredentialsRequest,
    outcome: &mut &'static str,
) -> Result<Json<IssueCredentialsResponse>, ServerError> {
    let Some(keys) = state.issuance_keys.as_ref() else {
        *outcome = "unconfigured";
        return Err(ServerError::ServiceUnavailable(
            "credential issuance is not configured".to_string(),
        ));
    };

    // Bounded before it is decoded, and authorized before it is parsed: a
    // request nobody paid for costs one HMAC over at most
    // `MAX_ISSUANCE_REQUEST_LEN` bytes. Decode errors are discarded, not
    // interpolated: their Display quotes the offending byte, its offset and
    // the input length, all derived from the client-supplied blob.
    let issuance_cbor = decode_issuance_request(&request.issuance_request).ok_or_else(|| {
        ServerError::BadRequest {
            message: "issuance_request is not a bounded base64url string".to_string(),
        }
    })?;
    let authorization = IssuanceAuthorization::decode(&request.authorization).map_err(|_| {
        ServerError::BadRequest {
            message: "malformed issuance authorization".to_string(),
        }
    })?;

    authorization
        .verify(keys, &issuance_cbor)
        .map_err(|e| match e {
            AuthorizationError::Malformed => ServerError::BadRequest {
                message: "malformed issuance authorization".to_string(),
            },
            AuthorizationError::UnknownKey | AuthorizationError::BadTag => {
                *outcome = "unauthorized";
                ServerError::Unauthorized {
                    message: "issuance authorization does not cover this request".to_string(),
                }
            }
        })?;
    let issuance_request =
        IssuanceRequest::from_cbor(&issuance_cbor).map_err(|_| ServerError::BadRequest {
            message: "invalid CBOR issuance request".to_string(),
        })?;

    let credits = authorization.credits();
    let credit_scalar =
        credit_to_scalar::<ACT_L>(credits as u128).map_err(|_| ServerError::BadRequest {
            message: "invalid credit amount".to_string(),
        })?;
    *outcome = "failed";

    let key_hash = authorization.issuer_key_id();
    hold_issuing_key(state, &key_hash, outcome).await?;

    // Signed off the async workers and outside the cache's lock, admitted
    // like any unpaid verification (`verification::ProofVerifier::unpaid`):
    // an authorization can be relayed again at no cost, and a refusal for
    // load leaves the issuance pending for its client to ask again.
    let key = issuing_key(state, &key_hash, outcome).await?;
    let issuance_response = state
        .proof_verifier
        .unpaid(move || {
            key.secret_key.issue::<ACT_L>(
                params(),
                &issuance_request,
                credit_scalar,
                key.request_context_scalar,
                OsRng,
            )
        })
        .await
        .inspect_err(|e| {
            if matches!(e, ServerError::Overloaded(_)) {
                *outcome = "overloaded";
            }
        })?
        .map_err(|_| {
            *outcome = "invalid";
            ServerError::BadRequest {
                message: "issuance failed".to_string(),
            }
        })?;
    // Checked again once signed, as it leaves: a key that stopped accepting
    // spends, or came to share its epoch, while this waited or was signed
    // issues nothing.
    issuing_key(state, &key_hash, outcome).await?;
    let response_cbor = issuance_response
        .to_cbor()
        .map_err(|e| ServerError::Internal(format!("failed to encode issuance response: {}", e)))?;

    *outcome = "issued";
    Ok(Json(IssueCredentialsResponse {
        issuance_response: URL_SAFE_NO_PAD.encode(&response_cbor),
        issuer_key_id: hex::encode(key_hash),
        credits,
    }))
}

/// The cached key `key_hash` names, if it may sign an issuance now: it still
/// accepts spends, its issue window has opened, and it is its epoch's only
/// key. Shared out of the cache, so the cache's lock is not held while it
/// signs.
async fn issuing_key(
    state: &AppState,
    key_hash: &[u8; 32],
    outcome: &mut &'static str,
) -> Result<Arc<DecryptedIssuerKey>, ServerError> {
    let now = SystemTime::now();
    let cache = state.credential_key_cache.read().await;
    let key = usable_key(&cache, key_hash, KeyUse::Spend, now).map_err(|_| {
        *outcome = "key_retired";
        key_no_longer_accepts_spends()
    })?;
    // Only a key whose issue window has opened: the account service checks
    // that on the database clock before it debits, and the gateway holds the
    // next epoch's key, listed a whole epoch early, which signing under would
    // give a credential spendable for that much longer. Past the window is
    // allowed, so a retry that crosses into the next epoch still completes
    // what was paid for.
    if now + db::MAX_CLOCK_SKEW < key.issue_from {
        *outcome = "key_pending";
        return Err(ServerError::ServiceUnavailable(
            "the named issuer key does not issue yet".to_string(),
        ));
    }
    // Never a key that shares its epoch with another: see
    // `sole_key_for_epoch`.
    if sole_key_for_epoch(&cache, key.epoch)? != Some(*key_hash) {
        *outcome = "failed";
        return Err(ServerError::Internal(
            "the named issuer key is not its epoch's only key".to_string(),
        ));
    }
    Ok(key.clone())
}

fn key_no_longer_accepts_spends() -> ServerError {
    ServerError::Conflict {
        message: "the named issuer key no longer accepts spends".to_string(),
    }
}

/// Make sure the key an authorization names is cached here and still accepts
/// spends: from the cache, or else read from the database and authenticated
/// ([`cache_key`]) before its deadline is read. A key the database does not
/// hold has been pruned (the account service authorizes only keys it reads
/// there, and pruning comes only after a key stops accepting spends), so it is
/// refused as retired.
async fn hold_issuing_key(
    state: &AppState,
    key_hash: &[u8; 32],
    outcome: &mut &'static str,
) -> Result<(), ServerError> {
    let now = SystemTime::now();
    let accept_until = {
        let cache = state.credential_key_cache.read().await;
        cache.get(key_hash).map(|key| key.accept_until)
    };
    let accept_until = match accept_until {
        Some(accept_until) => accept_until,
        None => {
            let Some(row) =
                db::get_issuer_key_by_hash(&state.db_pool, key_hash, RETENTION_PAST_ACCEPT).await?
            else {
                *outcome = "key_retired";
                return Err(key_no_longer_accepts_spends());
            };
            let mut cache = state.credential_key_cache.write().await;
            let hash = cache_key(&mut cache, &state.credential_master_key, &row)?;
            cache[&hash].accept_until
        }
    };
    if !key_usable(accept_until, KeyUse::Spend, now) {
        *outcome = "key_retired";
        return Err(key_no_longer_accepts_spends());
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Refund recovery
// ---------------------------------------------------------------------------

/// Body of the refund recovery endpoint: the spend to recover, in the same
/// `credentials` form it was presented in.
#[derive(Debug, Deserialize, ToSchema)]
#[serde(deny_unknown_fields)]
pub struct RefundRecoveryRequest {
    /// Exactly one spend: its Token and its refund recovery key.
    #[schema(value_type = Vec<eidola_common::items::SpendCredential>, min_items = 1, max_items = 1)]
    pub credentials: eidola_common::items::Credentials,
}

/// Response from the refund recovery endpoint.
#[derive(Debug, Serialize, ToSchema)]
pub struct RefundRecoveryResponse {
    /// The spend's refund: an array of one, mirroring `credentials`.
    pub refunds: Vec<RefundInfo>,
    /// Whether the refund is the provisional one stored when the spend was
    /// recorded (`t = 0`) and its request is still being served, so it may
    /// end with a larger one. A client keeps the spend pending and asks again,
    /// since the final refund's successor shares its nullifier and spending
    /// either destroys the other. `false` once the stored refund is the
    /// spend's last word: a final refund, or a provisional one no request is
    /// serving any more (a crash or a restart left it), which recovery then
    /// rewrites as final, so no later write can change it.
    pub provisional: bool,
}

impl RefundRecoveryResponse {
    fn new(refund_cbor: &[u8], issuer_key_id: String, stage: RefundStage) -> Json<Self> {
        Json(Self {
            refunds: vec![RefundInfo {
                refund: URL_SAFE_NO_PAD.encode(refund_cbor),
                issuer_key_id,
            }],
            provisional: stage != RefundStage::Final,
        })
    }
}

/// Recover a refund token for a previously spent ACT.
///
/// If the ACT's nullifier was already recorded (the server received the
/// original request), the refund stored with it is returned: the final one
/// if the request has ended, or the provisional one (`t = 0`, marked
/// `provisional`) if it is still being served.
///
/// If the nullifier was NOT recorded (the original request never arrived),
/// the server verifies the spend proof, records the nullifier with the refund
/// of a refused request stored beside it (the share returned less the request
/// fee, or nothing where the share is smaller than the fee), and returns that
/// refund.
///
/// In both cases, the client gets a refund token it can combine with its
/// local `PreRefund` state to reconstruct a credential. A spend whose share
/// is zero is refused first, as the chat spend refuses it: no request records
/// one, so there is nothing to return and nothing to record.
///
/// The stored token is sealed under the refund recovery key the client sent
/// with the spend, so recovery must present the same key: a different one
/// opens nothing and is answered as no token stored (404).
#[utoipa::path(
    post,
    path = "/v1/credentials/refund",
    tag = "Unlinked",
    request_body = RefundRecoveryRequest,
    responses(
        (status = 200, description = "Refund token recovered or issued", body = RefundRecoveryResponse),
        (status = 400, description = "A malformed refund recovery key, more than one credential, a credential in a header, or a share of zero (no request records one, and recovery records none)", body = crate::types::ErrorResponse),
        (status = 401, description = "Missing credential, or an invalid spend proof", body = crate::types::ErrorResponse),
        (status = 404, description = "Nullifier found but no refund token is available for this key", body = crate::types::ErrorResponse),
        (status = 408, description = "The request body did not arrive within the gateway's read deadline", body = crate::types::ErrorResponse),
        (status = 500, description = "Internal error", body = crate::types::ErrorResponse),
        (status = 503, description = "The gateway is at capacity reading request bodies or verifying credentials; nothing was verified, read or recorded. Ask again after `Retry-After`", body = crate::types::ErrorResponse, headers(("Retry-After" = u32, description = "Seconds to wait before trying again, sent when the gateway refused for load")))
    )
)]
pub async fn recover_refund(
    State(state): State<AppState>,
    headers: axum::http::HeaderMap,
    crate::body::LoggedJson(body): crate::body::LoggedJson<RefundRecoveryRequest>,
) -> Result<Json<RefundRecoveryResponse>, ServerError> {
    crate::auth::refuse_header_credentials(&headers)?;
    let act = crate::auth::presented_spend(&body.credentials.0)?;
    recover_presented_refund(&state, &act).await
}

/// Refuse a spend made for another challenge than this gateway's.
pub(crate) fn check_challenge(act: &crate::auth::ActSpend) -> Result<(), ServerError> {
    if act.challenge_digest != compute_challenge_digest() {
        return Err(ServerError::Unauthorized {
            message: "invalid challenge_digest in token".to_string(),
        });
    }
    Ok(())
}

/// [`recover_refund`] for one parsed spend.
pub(crate) async fn recover_presented_refund(
    state: &AppState,
    act: &crate::auth::ActSpend,
) -> Result<Json<RefundRecoveryResponse>, ServerError> {
    let master_key = &state.credential_master_key;

    check_challenge(act)?;

    // A share of at least one credit, before anything is verified or read:
    // no request could have recorded a spend with less, and recording one
    // here would accept a spend that pays nothing.
    let share = presented_share(act)?;

    // Load the issuer key. Returning a stored refund token finishes a spend
    // already accepted, so it is allowed until the key's retention deadline.
    load_key(
        &state.credential_key_cache,
        master_key,
        &state.db_pool,
        &act.issuer_key_hash,
        KeyUse::Refund,
    )
    .await?;

    // The proof must verify before anything about its nullifier is read or
    // written. Recording an unverified nullifier would let anyone holding a
    // public key id write rows, and answering 200 or 404 for one would let
    // anyone who knows a nullifier ask what became of its spend.
    //
    // The one verification also signs the refund the never-arrived branch
    // returns (the verifier cannot verify without signing). It leaves the
    // gateway only if that branch records the nullifier; otherwise it is
    // dropped. It runs off the async workers, admitted like any unpaid
    // verification (`verification::ProofVerifier`), with the key shared out
    // of the cache rather than the cache's lock held.
    let key = {
        let cache = state.credential_key_cache.read().await;
        let key = spent_key(&cache, act, SystemTime::now())?;
        check_presented_context(&key, act)?;
        key
    };
    let verifying = act.clone();
    let refused_refund = state
        .proof_verifier
        .unpaid(move || verify_and_sign_refused_refund(&key, &verifying, share))
        .await??;

    let key_id = hex::encode(act.issuer_key_hash);
    let nullifier_bytes = act.spend_proof.nullifier().to_bytes().to_vec();

    // Check if the nullifier was already recorded (original request arrived).
    if let Some(sealed) = db::get_refund_token(&state.db_pool, &key_id, &nullifier_bytes).await? {
        // Nullifier exists and has a stored refund token — return it, with
        // its stage. A token that does not open for this row under the
        // presented refund key (another key, moved from another row, or
        // altered) is no token: the row exists, so this is the same
        // permanent 404 a client gets when nothing was stored, and the client
        // settles the hold the way it does then.
        let Some((stage, refund_cbor)) =
            open_refund_token(&act.refund_key, &key_id, &nullifier_bytes, &sealed)
        else {
            crate::telemetry::metrics::REFUND_RECOVERY_UNOPENED.add(1, &[]);
            return Err(ServerError::NotFound {
                message: "no refund token is stored for this credential".to_string(),
            });
        };
        if stage == RefundStage::Final || state.live_spends.is_live(&key_id, &nullifier_bytes) {
            return Ok(RefundRecoveryResponse::new(&refund_cbor, key_id, stage));
        }
        // A provisional refund no request in this process is serving: a
        // crash or a restart left it, so it is the spend's last word.
        // Declared by rewriting the row as final, a compare-and-swap on
        // exactly what was read: a final refund that a request elsewhere
        // writes after this can then change nothing, and one written before
        // it fails this swap, and is what the client gets.
        let declared = seal_refund_token(
            &act.refund_key,
            &key_id,
            &nullifier_bytes,
            RefundStage::Final,
            &refund_cbor,
        )?;
        if db::replace_refund_token(
            &state.db_pool,
            &key_id,
            &nullifier_bytes,
            &sealed,
            &declared,
        )
        .await?
        {
            return Ok(RefundRecoveryResponse::new(
                &refund_cbor,
                key_id,
                RefundStage::Final,
            ));
        }
        let reread = db::get_refund_token(&state.db_pool, &key_id, &nullifier_bytes)
            .await?
            .and_then(|sealed| {
                open_refund_token(&act.refund_key, &key_id, &nullifier_bytes, &sealed)
            });
        return match reread {
            Some((RefundStage::Final, refund_cbor)) => Ok(RefundRecoveryResponse::new(
                &refund_cbor,
                key_id,
                RefundStage::Final,
            )),
            _ => Err(ServerError::NotFound {
                message: "the stored refund changed while it was read; retry shortly".to_string(),
            }),
        };
    }

    // Anything past here may record a fresh nullifier, which is accepting a
    // spend: only before the key's acceptance deadline, like any spend.
    {
        let cache = state.credential_key_cache.read().await;
        usable_key(
            &cache,
            &act.issuer_key_hash,
            KeyUse::Spend,
            SystemTime::now(),
        )?;
    }

    // The nullifier has no stored token: it was never recorded (the request
    // never arrived), or a spend recorded it a moment ago. Record it with the
    // refund of a refused request (the share less the request fee: the spend
    // was accepted, and no engine did any work) stored beside it, in one
    // statement; if that wins, the spend is ours.
    let recorded = record_spend(state, act, RefundStage::Final, &refused_refund).await?;

    if recorded.is_none() {
        // Recorded by someone else between the read and the insert: the
        // original request, arriving now. The client should retry shortly.
        return Err(ServerError::NotFound {
            message: "nullifier recorded but refund token not yet available — \
                      the original request may still be in flight, retry shortly"
                .to_string(),
        });
    }

    let SignedRefund {
        cbor: refund_cbor,
        issuer_key_id: key_id,
    } = refused_refund;
    Ok(RefundRecoveryResponse::new(
        &refund_cbor,
        key_id,
        RefundStage::Final,
    ))
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    #[test]
    fn test_encrypt_decrypt_roundtrip() {
        let master_key = [42u8; 32];
        let key_id = "550e8400-e29b-41d4-a716-446655440000";
        let plaintext = b"test private key material";
        let encrypted = encrypt_private_key(&master_key, key_id, b"aad", plaintext).unwrap();
        let decrypted = decrypt_private_key(&master_key, key_id, b"aad", &encrypted).unwrap();
        assert_eq!(plaintext.as_slice(), &decrypted);
    }

    #[test]
    fn test_decrypt_wrong_key_id_fails() {
        let master_key = [42u8; 32];
        let encrypted = encrypt_private_key(
            &master_key,
            "550e8400-e29b-41d4-a716-446655440000",
            b"aad",
            b"secret",
        )
        .unwrap();
        let result = decrypt_private_key(
            &master_key,
            "660e8400-e29b-41d4-a716-446655440000",
            b"aad",
            &encrypted,
        );
        assert!(result.is_err());
    }

    // --- Key records bound to their windows ---

    use eidola_common::issuer_calendar::EPOCH_SECS;

    fn current_epoch() -> u64 {
        epoch_at(SystemTime::now()).unwrap()
    }

    /// Every field the associated data covers is load-bearing: a private key
    /// encrypted under one record's fields decrypts under no other's.
    #[test]
    fn an_issuer_key_decrypts_only_under_its_own_record() {
        let master_key = [7u8; 32];
        let row = generate_key(&master_key, current_epoch()).unwrap();
        let windows = calendar_windows(row.issue_from, row.issue_until, row.accept_until).unwrap();
        let aad = |id: &str, pk: &[u8], ds: &str, w: EpochWindows| issuer_key_aad(id, pk, ds, w);
        let open =
            |aad: Vec<u8>| decrypt_private_key(&master_key, &row.id, &aad, &row.private_key_enc);

        assert!(
            open(aad(
                &row.id,
                &row.public_key,
                &row.domain_separator,
                windows
            ))
            .is_ok()
        );

        let mut other_pk = row.public_key.clone();
        other_pk[0] ^= 1;
        let other_id = hex::encode([0xAB; 32]);
        let edits = [
            (
                "id",
                aad(&other_id, &row.public_key, &row.domain_separator, windows),
            ),
            (
                "public key",
                aad(&row.id, &other_pk, &row.domain_separator, windows),
            ),
            (
                "domain separator",
                aad(
                    &row.id,
                    &row.public_key,
                    "ACT-v1:eidola:inference:production:2099-01-01",
                    windows,
                ),
            ),
            (
                "issue_from",
                aad(
                    &row.id,
                    &row.public_key,
                    &row.domain_separator,
                    EpochWindows {
                        issue_from: windows.issue_from + 1,
                        ..windows
                    },
                ),
            ),
            (
                "issue_until",
                aad(
                    &row.id,
                    &row.public_key,
                    &row.domain_separator,
                    EpochWindows {
                        issue_until: windows.issue_until + EPOCH_SECS,
                        ..windows
                    },
                ),
            ),
            (
                "accept_until",
                aad(
                    &row.id,
                    &row.public_key,
                    &row.domain_separator,
                    EpochWindows {
                        accept_until: windows.accept_until + EPOCH_SECS,
                        ..windows
                    },
                ),
            ),
        ];
        for (field, edited) in edits {
            assert!(open(edited).is_err(), "an edited {field} still decrypts");
        }
        // Without associated data (the old format's shape) it does not open.
        assert!(open(Vec::new()).is_err());
    }

    /// The same, through the path every key takes into use: a row whose
    /// plain columns were edited is refused, including the edit that keeps
    /// the windows on the calendar — relabelling an old key as the current
    /// epoch's.
    #[test]
    fn an_edited_key_row_is_refused() {
        let master_key = [7u8; 32];
        let n = current_epoch();
        let row = generate_key(&master_key, n).unwrap();
        let mut cache = Cache::new();
        let hash = cache_key(&mut cache, &master_key, &row).unwrap();
        assert_eq!(cache[&hash].epoch, n);

        let length = Duration::from_secs(EPOCH_SECS);
        let other = generate_key(&master_key, n).unwrap();
        type Edit = fn(&mut db::IssuerKeyRow, &db::IssuerKeyRow, Duration);
        let edits: [(&str, Edit); 8] = [
            ("issue_from", |r, _, _| {
                r.issue_from += Duration::from_secs(1)
            }),
            ("issue_until", |r, _, w| r.issue_until += w),
            ("accept_until", |r, _, w| r.accept_until += w),
            ("a whole epoch later", |r, _, w| {
                r.issue_from += w;
                r.issue_until += w;
                r.accept_until += w;
            }),
            ("a whole epoch earlier", |r, _, w| {
                r.issue_from -= w;
                r.issue_until -= w;
                r.accept_until -= w;
            }),
            ("domain separator", |r, _, _| {
                r.domain_separator = "ACT-v1:eidola:inference:production:2099-01-01".into()
            }),
            ("id and public key", |r, o, _| {
                r.id = o.id.clone();
                r.public_key = o.public_key.clone();
            }),
            ("ciphertext", |r, _, _| {
                let last = r.private_key_enc.len() - 1;
                r.private_key_enc[last] ^= 1;
            }),
        ];
        for (field, edit) in edits {
            let mut edited = db::IssuerKeyRow {
                id: row.id.clone(),
                private_key_enc: row.private_key_enc.clone(),
                public_key: row.public_key.clone(),
                domain_separator: row.domain_separator.clone(),
                issue_from: row.issue_from,
                issue_until: row.issue_until,
                accept_until: row.accept_until,
            };
            edit(&mut edited, &other, length);
            let mut fresh = Cache::new();
            assert!(
                cache_key(&mut fresh, &master_key, &edited).is_err(),
                "a row with an edited {field} was used"
            );
            assert!(fresh.is_empty());
        }
    }

    /// A key whose windows are off the calendar is refused even when its
    /// record authenticates: the gateway uses no key a client could not check.
    #[test]
    fn a_key_off_the_calendar_is_refused_even_when_it_authenticates() {
        let master_key = [7u8; 32];
        let secret_key = PrivateKey::random(OsRng);
        let public_key = secret_key.public().to_cbor().unwrap();
        let id = hex::encode(compute_key_hash(&public_key));
        let (issue_from, _, _) = epoch_instants(current_epoch()).unwrap();
        // The pre-calendar shape: a window starting at an arbitrary instant.
        let issue_from = issue_from + Duration::from_secs(3_600);
        let issue_until = issue_from + Duration::from_secs(EPOCH_SECS);
        let accept_until = issue_until + Duration::from_secs(EPOCH_SECS);
        let windows = calendar_windows(issue_from, issue_until, accept_until).unwrap();
        let aad = issuer_key_aad(&id, &public_key, DOMAIN_SEPARATOR, windows);
        let row = db::IssuerKeyRow {
            private_key_enc: encrypt_private_key(
                &master_key,
                &id,
                &aad,
                &secret_key.to_cbor().unwrap(),
            )
            .unwrap(),
            id,
            public_key,
            domain_separator: DOMAIN_SEPARATOR.to_string(),
            issue_from,
            issue_until,
            accept_until,
        };
        let mut cache = Cache::new();
        assert!(cache_key(&mut cache, &master_key, &row).is_err());
        assert!(cache.is_empty());
    }

    #[test]
    fn generated_keys_sit_exactly_on_the_calendar() {
        let master_key = [7u8; 32];
        // One reading of the clock: the epoch and the instant it must cover
        // are the same moment, whichever side of a boundary the test runs on.
        let now = SystemTime::now();
        let n = epoch_at(now).unwrap();
        for epoch in [n, n + 1] {
            let row = generate_key(&master_key, epoch).unwrap();
            let secs = |t: SystemTime| t.duration_since(UNIX_EPOCH).unwrap().as_secs();
            assert_eq!(
                secs(row.issue_from) % EPOCH_SECS,
                0,
                "a boundary is a multiple of the epoch's length"
            );
            assert_eq!(secs(row.issue_until), secs(row.issue_from) + EPOCH_SECS);
            assert_eq!(secs(row.accept_until), secs(row.issue_until) + EPOCH_SECS);
            assert_eq!(
                canonical_epoch(row.issue_from, row.issue_until, row.accept_until),
                Some(epoch)
            );
        }
        let (from, until, _) = epoch_instants(n).unwrap();
        assert!(from <= now && now < until, "the current epoch covers now");
        // Sub-second instants are never on the calendar.
        let (f, u, a) = epoch_instants(n).unwrap();
        let nudge = Duration::from_millis(1);
        assert_eq!(canonical_epoch(f + nudge, u + nudge, a + nudge), None);
    }

    #[test]
    fn a_gateway_mints_the_current_key_then_the_next_and_never_a_second() {
        use std::collections::HashSet;
        let n = 100;
        let none = HashSet::new();
        let shows = |epochs: &[u64]| epochs.iter().copied().collect::<HashSet<u64>>();
        assert_eq!(epoch_to_mint(&shows(&[]), n, &none).unwrap(), Some(n));
        assert_eq!(epoch_to_mint(&shows(&[n + 1]), n, &none).unwrap(), Some(n));
        assert_eq!(epoch_to_mint(&shows(&[n]), n, &none).unwrap(), Some(n + 1));
        assert_eq!(epoch_to_mint(&shows(&[n, n + 1]), n, &none).unwrap(), None);

        // A database that hides the current key (or every key) from an
        // instance that holds it does not get a second key for the epoch.
        let held: HashSet<u64> = [n].into();
        assert!(epoch_to_mint(&shows(&[]), n, &held).is_err());
        assert!(epoch_to_mint(&shows(&[n + 1]), n, &held).is_err());
        let held: HashSet<u64> = [n, n + 1].into();
        assert!(epoch_to_mint(&shows(&[n]), n, &held).is_err());
        assert_eq!(epoch_to_mint(&shows(&[n, n + 1]), n, &held).unwrap(), None);
    }

    #[test]
    fn two_keys_for_one_epoch_issue_under_neither() {
        let master_key = [7u8; 32];
        let n = current_epoch();
        let mut cache = Cache::new();
        assert_eq!(sole_key_for_epoch(&cache, n).unwrap(), None);
        let first = cache_key(
            &mut cache,
            &master_key,
            &generate_key(&master_key, n).unwrap(),
        )
        .unwrap();
        assert_eq!(sole_key_for_epoch(&cache, n).unwrap(), Some(first));
        cache_key(
            &mut cache,
            &master_key,
            &generate_key(&master_key, n + 1).unwrap(),
        )
        .unwrap();
        assert_eq!(sole_key_for_epoch(&cache, n).unwrap(), Some(first));
        cache_key(
            &mut cache,
            &master_key,
            &generate_key(&master_key, n).unwrap(),
        )
        .unwrap();
        assert!(sole_key_for_epoch(&cache, n).is_err());
    }

    #[test]
    fn test_domain_separator_is_stable() {
        // The domain separator must never change between key rotations.
        assert_eq!(
            DOMAIN_SEPARATOR,
            "ACT-v1:eidola:inference:production:2027-01-01"
        );
    }

    #[test]
    fn test_compute_key_hash_deterministic() {
        let pk_bytes = b"test public key bytes";
        let h1 = compute_key_hash(pk_bytes);
        let h2 = compute_key_hash(pk_bytes);
        assert_eq!(h1, h2);
        assert_eq!(h1.len(), 32);
    }

    #[test]
    fn test_request_context_includes_key_hash() {
        let key_hash = [42u8; 32];
        let ctx = compute_request_context(&key_hash);
        // Should contain issuer_name + origin_info + key_hash
        assert!(ctx.starts_with(b"eidola"));
        assert!(ctx.ends_with(&key_hash));
        assert_eq!(ctx.len(), "eidola".len() + "inference".len() + 32);
    }

    #[test]
    fn test_request_context_scalar_deterministic() {
        let key_hash = [42u8; 32];
        let ctx = compute_request_context(&key_hash);
        let s1 = request_context_to_scalar(&ctx);
        let s2 = request_context_to_scalar(&ctx);
        assert_eq!(s1, s2);
    }

    #[test]
    fn test_different_key_hashes_give_different_contexts() {
        let ctx1 = request_context_to_scalar(&compute_request_context(&[1u8; 32]));
        let ctx2 = request_context_to_scalar(&compute_request_context(&[2u8; 32]));
        assert_ne!(ctx1, ctx2);
    }

    #[test]
    fn test_token_challenge_serialization() {
        let challenge = serialize_token_challenge();
        let expected_len = 2 + 2 + ISSUER_NAME.len() + 1 + 2 + ORIGIN_INFO.len() + 1;
        assert_eq!(challenge.len(), expected_len);
        // Starts with 0xE5AD
        assert_eq!(challenge[0], 0xE5);
        assert_eq!(challenge[1], 0xAD);
    }

    #[test]
    fn test_challenge_digest_is_stable() {
        let d1 = compute_challenge_digest();
        let d2 = compute_challenge_digest();
        assert_eq!(d1, d2);
        assert_eq!(d1.len(), 32);
    }

    #[test]
    fn test_params_does_not_panic() {
        // The deployment's separator has the form parameters are built from.
        params();
    }

    // --- Key deadlines ---

    use anonymous_credits::p384::{CreditToken, PreIssuance, PublicKey, scalar_to_credit};

    const HOUR: Duration = Duration::from_secs(3600);
    pub(crate) const DAY: Duration = Duration::from_secs(86400);

    pub(crate) type Cache = IssuerKeys;

    /// Cache a fresh key whose acceptance window ends at `accept_until`,
    /// returning its hash.
    pub(crate) fn add_key(cache: &mut Cache, accept_until: SystemTime) -> [u8; 32] {
        let secret_key = PrivateKey::random(OsRng);
        let public_key = secret_key.public().to_cbor().unwrap();
        let key_hash = compute_key_hash(&public_key);
        cache.insert(
            key_hash,
            Arc::new(DecryptedIssuerKey {
                secret_key,
                key_hash,
                public_key,
                request_context_scalar: request_context_to_scalar(&compute_request_context(
                    &key_hash,
                )),
                // These tests are about deadlines, not the calendar; no two
                // of them ask which key is an epoch's.
                epoch: 0,
                issue_from: accept_until - 14 * DAY,
                issue_until: accept_until - 7 * DAY,
                accept_until,
            }),
        );
        key_hash
    }

    /// A credential of `credits` issued under `key`, as the client holds it.
    fn credential(key: &DecryptedIssuerKey, credits: u128) -> CreditToken {
        let pre = PreIssuance::random(OsRng);
        let request = pre.request(params(), OsRng);
        let response = key
            .secret_key
            .issue::<ACT_L>(
                params(),
                &request,
                credit_to_scalar::<ACT_L>(credits).unwrap(),
                key.request_context_scalar,
                OsRng,
            )
            .unwrap();
        pre.to_credit_token::<ACT_L>(params(), key.secret_key.public(), &request, &response)
            .unwrap()
    }

    /// Spend `charge` of a fresh credential under `key`, returning the token
    /// the server sees and the client's pre-refund state.
    pub(crate) fn spend(
        key: &DecryptedIssuerKey,
        credits: u128,
        charge: u128,
    ) -> (crate::auth::ActSpend, anonymous_credits::p384::PreRefund) {
        let token = credential(key, credits);
        let (spend_proof, pre_refund) = token
            .prove_spend::<ACT_L>(params(), credit_to_scalar::<ACT_L>(charge).unwrap(), OsRng)
            .unwrap();
        let act = crate::auth::ActSpend {
            challenge_digest: compute_challenge_digest(),
            issuer_key_hash: key.key_hash,
            spend_proof,
            refund_key: RefundKey::from_bytes([0x11; 32]),
        };
        (act, pre_refund)
    }

    #[test]
    fn a_cached_key_past_accept_until_refuses_a_spend() {
        let accept_until = SystemTime::now() + DAY;
        let mut cache = Cache::new();
        let hash = add_key(&mut cache, accept_until);
        let second = Duration::from_secs(1);

        assert!(usable_key(&cache, &hash, KeyUse::Spend, accept_until - second).is_ok());
        for now in [accept_until, accept_until + second, accept_until + HOUR] {
            assert!(matches!(
                usable_key(&cache, &hash, KeyUse::Spend, now),
                Err(ServerError::Unauthorized { .. })
            ));
        }
    }

    #[test]
    fn a_spend_accepted_in_time_still_gets_its_refund_after_the_deadline() {
        let accept_until = SystemTime::now() + DAY;
        let mut cache = Cache::new();
        let hash = add_key(&mut cache, accept_until);
        let just_after = accept_until + Duration::from_secs(30);
        let retired = retain_until(accept_until);

        assert!(usable_key(&cache, &hash, KeyUse::Spend, just_after).is_err());
        assert!(usable_key(&cache, &hash, KeyUse::Refund, just_after).is_ok());
        assert!(
            usable_key(
                &cache,
                &hash,
                KeyUse::Refund,
                retired - Duration::from_secs(1)
            )
            .is_ok()
        );
        assert!(usable_key(&cache, &hash, KeyUse::Refund, retired).is_err());
    }

    #[tokio::test]
    async fn load_key_refuses_a_cached_key_past_its_deadline_without_the_database() {
        // An unreachable database: reaching the slow path would answer with a
        // pool error, never the refusal asserted here.
        let pool = eidola_postgres::create_pool(
            "postgres://nobody@127.0.0.1:1/none?sslmode=verify-full",
            None,
            None,
            eidola_common::env::DEFAULT_DATABASE_POOL_SIZE,
        )
        .unwrap();
        let master_key = [0u8; 32];
        let now = SystemTime::now();

        // Past acceptance, still retained: refused for a spend, kept cached
        // for the refund of a spend already accepted.
        let mut keys = Cache::new();
        let lapsing_hash = add_key(&mut keys, now - Duration::from_secs(60));
        // Past retention: refused for everything, and dropped from the cache.
        let retired_hash = add_key(&mut keys, now - RETENTION_PAST_ACCEPT - HOUR);
        // Live: accepted from the cache.
        let live_hash = add_key(&mut keys, now + DAY);
        let cache: KeyCache = Arc::new(RwLock::new(keys));

        let load = |hash: [u8; 32], key_use| {
            let cache = cache.clone();
            let pool = pool.clone();
            async move { load_key(&cache, &master_key, &pool, &hash, key_use).await }
        };

        assert!(load(live_hash, KeyUse::Spend).await.is_ok());
        assert!(matches!(
            load(lapsing_hash, KeyUse::Spend).await,
            Err(ServerError::Unauthorized { .. })
        ));
        assert!(load(lapsing_hash, KeyUse::Refund).await.is_ok());
        assert!(cache.read().await.contains_key(&lapsing_hash));
        assert!(matches!(
            load(retired_hash, KeyUse::Refund).await,
            Err(ServerError::Unauthorized { .. })
        ));
        assert!(!cache.read().await.contains_key(&retired_hash));
    }

    #[test]
    fn eviction_drops_only_keys_past_retention() {
        let now = SystemTime::now();
        let mut cache = Cache::new();
        let live_hash = add_key(&mut cache, now + DAY);
        let lapsing_hash = add_key(&mut cache, now - Duration::from_secs(60));
        let retired_hash = add_key(&mut cache, now - RETENTION_PAST_ACCEPT);

        assert_eq!(evict_retired_keys(&mut cache, now), 1);
        assert!(cache.contains_key(&live_hash));
        assert!(cache.contains_key(&lapsing_hash));
        assert!(!cache.contains_key(&retired_hash));
    }

    /// The invariant: no nullifier is pruned while its key could still accept
    /// a spend — not on this instance's clock, and not on any instance's
    /// clock within the skew the gateway tolerates against the database's.
    #[test]
    fn no_nullifier_is_pruned_while_its_key_could_accept_a_spend() {
        let accept_until = SystemTime::now() + DAY;
        let skew = db::MAX_CLOCK_SKEW;
        let step = Duration::from_secs(5);
        let mut t = accept_until - HOUR;
        while t < retain_until(accept_until) + HOUR {
            let prunable = nullifiers_prunable(accept_until, t);
            for instance_clock in [t - skew, t, t + skew] {
                if prunable {
                    assert!(
                        !key_usable(accept_until, KeyUse::Spend, instance_clock),
                        "nullifiers prunable while a spend could be accepted"
                    );
                }
            }
            // Pruning starts exactly where every use of the key ends.
            assert_eq!(prunable, !key_usable(accept_until, KeyUse::Refund, t));
            t += step;
        }
        assert!(RETENTION_PAST_ACCEPT > 2 * skew);
    }

    /// The query prunes a key only where `nullifiers_prunable` allows it:
    /// a pass's cutoff is `RETENTION_PAST_ACCEPT` before its reading, and the
    /// query takes the keys whose `accept_until` is before the cutoff.
    #[test]
    fn pruning_uses_the_shared_deadline() {
        assert!(db::PRUNE_NULLIFIER_BATCH.contains("WHERE accept_until < $1"));
        assert!(db::PRUNE_NULLIFIER_BATCH.contains("WHERE k.accept_until < $1"));
        let now = SystemTime::now();
        let cutoff = now - RETENTION_PAST_ACCEPT;
        let second = Duration::from_secs(1);
        for (accept_until, pruned) in [
            (cutoff - second, true),
            (cutoff, false),
            (cutoff + second, false),
        ] {
            assert_eq!(accept_until < cutoff, pruned);
            assert!(!pruned || nullifiers_prunable(accept_until, now));
            assert!(pruned || !nullifiers_prunable(accept_until, now - second));
        }
    }

    /// A refund is signed under the spent credential's own key, never the
    /// current issuing key, so a spend near the end of an epoch cannot carry
    /// value into a later one.
    #[test]
    fn a_refund_is_signed_under_the_spent_credentials_key() {
        let now = SystemTime::now();
        // The spent credential's key has stopped issuing and lapses in an hour;
        // a newer key is the one currently issuing.
        let mut cache = Cache::new();
        let old_hash = add_key(&mut cache, now + HOUR);
        let current_hash = add_key(&mut cache, now + 8 * DAY);
        let old_public: PublicKey = cache[&old_hash].secret_key.public().clone();
        let current_public: PublicKey = cache[&current_hash].secret_key.public().clone();
        let (act, pre_refund) = spend(&cache[&old_hash], 100, 10);

        for at in [now, now + HOUR + Duration::from_secs(60)] {
            let (refund_cbor, key_id) = sign_refund(&cache, &act, 7, at).unwrap();
            assert_eq!(key_id, hex::encode(old_hash));
            let refund = anonymous_credits::p384::Refund::from_cbor(&refund_cbor).unwrap();
            let params = params();
            let token = pre_refund
                .to_credit_token::<ACT_L>(params, &act.spend_proof, &refund, &old_public)
                .expect("refund completes under the spent credential's key");
            assert_eq!(
                scalar_to_credit::<ACT_L>(&token.credits()).unwrap(),
                100 - 10 + 7
            );
            assert!(
                pre_refund
                    .to_credit_token::<ACT_L>(params, &act.spend_proof, &refund, &current_public)
                    .is_err(),
                "a refund must not complete under any other key"
            );
        }

        // Past retention the spent credential's key signs nothing, and no
        // other key stands in for it.
        assert!(matches!(
            sign_refund(&cache, &act, 7, retain_until(now + HOUR)),
            Err(ServerError::Unauthorized { .. })
        ));
    }

    /// The database's own filters against the shared deadline: a key retained
    /// past `accept_until` is still found, and pruning spares its nullifiers
    /// until retention ends. Needs `DATABASE_URL` with `schema.sql` applied.
    #[tokio::test]
    #[ignore]
    async fn pruning_and_lookup_honour_the_retention_margin() {
        let url = std::env::var("DATABASE_URL").expect("DATABASE_URL must be set");
        let pool = eidola_postgres::create_pool(
            &url,
            None,
            eidola_postgres::test_support::ssl_cert().as_deref(),
            eidola_common::env::DEFAULT_DATABASE_POOL_SIZE,
        )
        .unwrap();
        let master_key = [0u8; 32];
        let now = SystemTime::now();
        // This exercises the database's own filters, which read the plain
        // columns; the rows are placed off the calendar so their deadlines can
        // sit minutes from now (the gateway would never use them).
        let row_ending_at = |accept_until: SystemTime| {
            let mut row = generate_key(&master_key, 0).unwrap();
            row.issue_from = accept_until - 14 * DAY;
            row.issue_until = accept_until - 7 * DAY;
            row.accept_until = accept_until;
            row
        };

        // accept_until passed 10 minutes ago: retained.
        let lapsing = row_ending_at(now - Duration::from_secs(600));
        // accept_until passed past the retention margin: retired.
        let retired = row_ending_at(now - RETENTION_PAST_ACCEPT - HOUR);

        let client = pool.get().await.unwrap();
        for key in [&lapsing, &retired] {
            client
                .execute(
                    "INSERT INTO issuer_key (id, private_key_enc, public_key, domain_separator, \
                     issue_from, issue_until, accept_until) VALUES ($1,$2,$3,$4,$5,$6,$7)",
                    &[
                        &key.id,
                        &key.private_key_enc,
                        &key.public_key,
                        &key.domain_separator,
                        &key.issue_from,
                        &key.issue_until,
                        &key.accept_until,
                    ],
                )
                .await
                .unwrap();
            assert!(
                db::record_nullifier(&pool, &key.id, &[7u8; 32], &any_sealed_token())
                    .await
                    .unwrap()
            );
        }

        let lapsing_hash = compute_key_hash(&lapsing.public_key);
        let retired_hash = compute_key_hash(&retired.public_key);
        assert!(
            db::get_issuer_key_by_hash(&pool, &lapsing_hash, RETENTION_PAST_ACCEPT)
                .await
                .unwrap()
                .is_some()
        );
        assert!(
            db::get_issuer_key_by_hash(&pool, &retired_hash, RETENTION_PAST_ACCEPT)
                .await
                .unwrap()
                .is_none()
        );

        prune_retired_nullifiers(&pool, SystemTime::now(), PRUNE_BATCH_BLOCKS, Duration::ZERO)
            .await
            .unwrap();
        // The lapsing key's nullifier survives: recording it again is refused
        // as a duplicate. The retired key's is gone.
        assert!(
            !db::record_nullifier(&pool, &lapsing.id, &[7u8; 32], &any_sealed_token())
                .await
                .unwrap()
        );
        assert!(
            db::record_nullifier(&pool, &retired.id, &[7u8; 32], &any_sealed_token())
                .await
                .unwrap()
        );

        // A straggler recorded under a retired key goes on the next pass.
        prune_retired_nullifiers(&pool, SystemTime::now(), PRUNE_BATCH_BLOCKS, Duration::ZERO)
            .await
            .unwrap();
        assert!(
            db::record_nullifier(&pool, &retired.id, &[7u8; 32], &any_sealed_token())
                .await
                .unwrap()
        );
        prune_retired_nullifiers(&pool, SystemTime::now(), PRUNE_BATCH_BLOCKS, Duration::ZERO)
            .await
            .unwrap();
    }

    /// Pruning walks the table in batches of a bounded number of heap blocks,
    /// sparing live keys' rows, and one gateway at a time: while another
    /// session holds the pruning lock, a pass does nothing. Prunes as a role
    /// granted only what the gateway's pruning needs (`SELECT` on `issuer_key`,
    /// `SELECT` and `DELETE` on `nullifier`). Runs in a schema of its own, so
    /// nothing else retires or records nullifiers beside it. Needs
    /// `DATABASE_URL`, as a role that can create roles.
    #[tokio::test]
    #[ignore]
    async fn pruning_runs_in_bounded_batches_one_gateway_at_a_time() {
        let url = std::env::var("DATABASE_URL").expect("DATABASE_URL must be set");
        let cert = eidola_postgres::test_support::ssl_cert();
        let admin = eidola_postgres::create_pool(
            &url,
            None,
            cert.as_deref(),
            eidola_common::env::DEFAULT_DATABASE_POOL_SIZE,
        )
        .unwrap();
        let schema = format!("gateway_prune_{:016x}", OsRng.next_u64());
        let admin = admin.get().await.unwrap();
        admin
            .batch_execute(&format!(
                "CREATE EXTENSION IF NOT EXISTS pgcrypto WITH SCHEMA public; CREATE SCHEMA {schema}"
            ))
            .await
            .unwrap();
        let separator = if url.contains('?') { '&' } else { '?' };
        let scoped = format!("{url}{separator}options=-c%20search_path%3D{schema},public");
        let pool = eidola_postgres::create_pool(
            &scoped,
            None,
            cert.as_deref(),
            eidola_common::env::DEFAULT_DATABASE_POOL_SIZE,
        )
        .unwrap();
        pool.get()
            .await
            .unwrap()
            .batch_execute(eidola_schema::SCHEMA)
            .await
            .unwrap();
        let role = format!("{schema}_gateway");
        admin
            .batch_execute(&format!(
                "CREATE ROLE {role} NOLOGIN; \
                 GRANT {role} TO CURRENT_USER; \
                 GRANT USAGE ON SCHEMA {schema}, public TO {role}; \
                 GRANT SELECT ON {schema}.issuer_key TO {role}; \
                 GRANT SELECT, DELETE ON {schema}.nullifier TO {role}"
            ))
            .await
            .unwrap();
        let as_gateway = format!("{scoped}%20-c%20role%3D{role}");
        let gateway = eidola_postgres::create_pool(
            &as_gateway,
            None,
            cert.as_deref(),
            eidola_common::env::DEFAULT_DATABASE_POOL_SIZE,
        )
        .unwrap();

        let master_key = [0u8; 32];
        let now = SystemTime::now();
        let row_ending_at = |accept_until: SystemTime| {
            let mut row = generate_key(&master_key, 0).unwrap();
            row.issue_from = accept_until - 14 * DAY;
            row.issue_until = accept_until - 7 * DAY;
            row.accept_until = accept_until;
            row
        };
        let retired = row_ending_at(now - RETENTION_PAST_ACCEPT - HOUR);
        let live = row_ending_at(now + DAY);
        let client = pool.get().await.unwrap();
        for key in [&retired, &live] {
            client
                .execute(
                    "INSERT INTO issuer_key (id, private_key_enc, public_key, domain_separator, \
                     issue_from, issue_until, accept_until) VALUES ($1,$2,$3,$4,$5,$6,$7)",
                    &[
                        &key.id,
                        &key.private_key_enc,
                        &key.public_key,
                        &key.domain_separator,
                        &key.issue_from,
                        &key.issue_until,
                        &key.accept_until,
                    ],
                )
                .await
                .unwrap();
        }
        // The two keys' spends interleave, as they do across a rollover.
        const PER_KEY: i64 = 300;
        for i in 0..PER_KEY {
            for key in [&retired, &live] {
                let value = Sha256::digest(i.to_be_bytes());
                assert!(
                    db::record_nullifier(&pool, &key.id, value.as_slice(), &any_sealed_token())
                        .await
                        .unwrap()
                );
            }
        }
        async fn count(client: &deadpool_postgres::Client, key_id: &str) -> i64 {
            client
                .query_one(
                    "SELECT count(*) FROM nullifier WHERE issuer_key_id = $1",
                    &[&key_id],
                )
                .await
                .unwrap()
                .get(0)
        }

        const ONE: std::num::NonZeroU32 = std::num::NonZeroU32::MIN;
        let retired_before = now - RETENTION_PAST_ACCEPT;

        // While another session holds the lock, neither a batch nor a pass
        // touches anything.
        let mut holder = pool.get().await.unwrap();
        let held = holder.transaction().await.unwrap();
        held.execute(
            "SELECT pg_advisory_xact_lock(hashtext('eidola-nullifier-prune'), \
             'nullifier'::regclass::oid::INTEGER)",
            &[],
        )
        .await
        .unwrap();
        assert_eq!(
            db::prune_nullifier_batch(&gateway, retired_before, 0, ONE)
                .await
                .unwrap(),
            db::PruneBatch::Busy
        );
        assert_eq!(
            prune_retired_nullifiers(&gateway, now, ONE, Duration::ZERO)
                .await
                .unwrap(),
            0
        );
        assert_eq!(count(&client, &retired.id).await, PER_KEY);
        held.rollback().await.unwrap();

        // One block at a time: every batch prunes only part of the retired
        // cohort, and the pass ends once it reaches the end of the table.
        let mut batches = Vec::new();
        let mut from_block = 0;
        loop {
            match db::prune_nullifier_batch(&gateway, retired_before, from_block, ONE)
                .await
                .unwrap()
            {
                db::PruneBatch::Busy => panic!("nothing else holds the lock"),
                db::PruneBatch::Pruned { pruned, next_block } => {
                    batches.push(pruned);
                    match next_block {
                        Some(next) => {
                            assert_eq!(next, from_block + 1);
                            from_block = next;
                        }
                        None => break,
                    }
                }
            }
        }
        assert!(batches.len() > 1);
        assert!(batches.iter().all(|&pruned| pruned < PER_KEY));
        assert_eq!(batches.iter().sum::<i64>(), PER_KEY);
        assert_eq!(count(&client, &retired.id).await, 0);
        assert_eq!(count(&client, &live.id).await, PER_KEY);

        // A pass that meets the lock after its first batch waits and carries
        // on from where it was: another session takes the lock once the pass
        // has pruned some but not all of the cohort, and holds it across
        // several of the pass's pauses. The pass deletes nothing meanwhile,
        // and is still running when the lock is released.
        for i in PER_KEY..2 * PER_KEY {
            for key in [&retired, &live] {
                let value = Sha256::digest(i.to_be_bytes());
                assert!(
                    db::record_nullifier(&pool, &key.id, value.as_slice(), &any_sealed_token())
                        .await
                        .unwrap()
                );
            }
        }
        let pass = tokio::spawn({
            let gateway = gateway.clone();
            async move { prune_retired_nullifiers(&gateway, now, ONE, Duration::from_millis(200)).await }
        });
        let contend = async {
            while count(&client, &retired.id).await == PER_KEY {
                if pass.is_finished() {
                    return;
                }
                tokio::time::sleep(Duration::from_millis(2)).await;
            }
            let held = holder.transaction().await.unwrap();
            held.execute(
                "SELECT pg_advisory_xact_lock(hashtext('eidola-nullifier-prune'), \
                 'nullifier'::regclass::oid::INTEGER)",
                &[],
            )
            .await
            .unwrap();
            let remaining = count(&client, &retired.id).await;
            assert!(remaining > 0, "the lock was taken before the pass ended");
            tokio::time::sleep(Duration::from_millis(700)).await;
            assert_eq!(count(&client, &retired.id).await, remaining);
            assert!(!pass.is_finished(), "a pass waits out a busy batch");
            held.rollback().await.unwrap();
        };
        contend.await;
        assert_eq!(pass.await.unwrap().unwrap(), PER_KEY);
        assert_eq!(count(&client, &retired.id).await, 0);
        assert_eq!(count(&client, &live.id).await, 2 * PER_KEY);

        // With nothing left to prune, a pass ends at its first batch.
        assert_eq!(
            db::prune_nullifier_batch(&gateway, retired_before, 0, ONE)
                .await
                .unwrap(),
            db::PruneBatch::Pruned {
                pruned: 0,
                next_block: None
            }
        );

        drop(client);
        drop(holder);
        gateway.close();
        pool.close();
        admin
            .batch_execute(&format!(
                "DROP SCHEMA {schema} CASCADE; DROP OWNED BY {role}; DROP ROLE {role}"
            ))
            .await
            .unwrap();
    }

    // --- Refund-token sealing ---

    use anonymous_credits::p384::{PreRefund, Refund, SpendProof};

    /// A real refund for a real spend: a credential of `credits`, spending
    /// `charge` and refunding `t`. Returns what the client holds (the spend
    /// proof, its `PreRefund`) and the issuer's CBOR refund message.
    fn refund_fixture(
        credits: u128,
        charge: u128,
        t: u128,
    ) -> (
        PrivateKey,
        &'static Params,
        SpendProof<ACT_L>,
        PreRefund,
        Vec<u8>,
    ) {
        let params = params();
        let sk = PrivateKey::random(OsRng);
        let pre = PreIssuance::random(OsRng);
        let request = pre.request(params, OsRng);
        let response = sk
            .issue::<ACT_L>(
                params,
                &request,
                credit_to_scalar::<ACT_L>(credits).unwrap(),
                Scalar::ZERO,
                OsRng,
            )
            .unwrap();
        let token = pre
            .to_credit_token::<ACT_L>(params, sk.public(), &request, &response)
            .unwrap();
        let (proof, prerefund) = token
            .prove_spend::<ACT_L>(params, credit_to_scalar::<ACT_L>(charge).unwrap(), OsRng)
            .unwrap();
        let refund = sk
            .refund(params, &proof, credit_to_scalar::<ACT_L>(t).unwrap(), OsRng)
            .unwrap();
        let cbor = refund.to_cbor().unwrap();
        (sk, params, proof, prerefund, cbor)
    }

    const KEY_ID: &str = "4f1c0d5e2a7b9c3d6e8f0a1b2c3d4e5f6a7b8c9d0e1f2a3b4c5d6e7f8a9b0c1d";

    /// A sealed token to record a nullifier with, where the token itself is
    /// beside the point.
    fn any_sealed_token() -> SealedRefundToken {
        seal_refund_token(
            &RefundKey::from_bytes([1; 32]),
            KEY_ID,
            &[7u8; 32],
            RefundStage::Provisional,
            b"refund",
        )
        .unwrap()
    }

    fn contains(haystack: &[u8], needle: &[u8]) -> bool {
        haystack.windows(needle.len()).any(|w| w == needle)
    }

    fn client_key(fill: u8) -> RefundKey {
        RefundKey::from_bytes([fill; 32])
    }

    #[test]
    fn a_sealed_refund_token_opens_to_the_token_the_client_completes() {
        let ck = client_key(7);
        let (sk, params, proof, prerefund, cbor) = refund_fixture(1000, 300, 117);
        let nullifier = proof.nullifier().to_bytes().to_vec();

        let sealed = seal_refund_token(&ck, KEY_ID, &nullifier, RefundStage::Final, &cbor).unwrap();
        let (stage, opened) = open_refund_token(&ck, KEY_ID, &nullifier, &sealed).unwrap();
        assert_eq!(stage, RefundStage::Final);
        assert_eq!(opened, cbor);

        // What recovery hands back still completes the client's credential.
        let refund = Refund::from_cbor(&opened).unwrap();
        let next = prerefund
            .to_credit_token(params, &proof, &refund, sk.public())
            .unwrap();
        assert_eq!(
            scalar_to_credit::<ACT_L>(&next.credits()).unwrap(),
            1000 - 300 + 117
        );
    }

    #[test]
    fn a_sealed_refund_token_opens_only_on_its_own_row() {
        let ck = client_key(7);
        let (_, _, proof, _, cbor) = refund_fixture(1000, 300, 117);
        let nullifier = proof.nullifier().to_bytes().to_vec();
        let sealed = seal_refund_token(&ck, KEY_ID, &nullifier, RefundStage::Final, &cbor).unwrap();

        // Moved to another nullifier under the same key.
        let (_, _, other_proof, _, _) = refund_fixture(1000, 300, 117);
        let other_nullifier = other_proof.nullifier().to_bytes().to_vec();
        assert!(open_refund_token(&ck, KEY_ID, &other_nullifier, &sealed).is_none());

        // Moved to the same nullifier value under another issuer key.
        let other_key = "0".repeat(64);
        assert!(open_refund_token(&ck, &other_key, &nullifier, &sealed).is_none());

        // Any single altered byte.
        for i in 0..sealed.as_bytes().len() {
            let mut bytes = sealed.as_bytes().to_vec();
            bytes[i] ^= 0x01;
            let altered = SealedRefundToken::from_stored(bytes);
            assert!(
                open_refund_token(&ck, KEY_ID, &nullifier, &altered).is_none(),
                "byte {i} altered and the token still opened"
            );
        }

        // A row written before tokens were sealed holds the bare CBOR.
        assert_eq!(cbor[0], 0xa5);
        let legacy = SealedRefundToken::from_stored(cbor.clone());
        assert!(open_refund_token(&ck, KEY_ID, &nullifier, &legacy).is_none());
        let empty = SealedRefundToken::from_stored(Vec::new());
        assert!(open_refund_token(&ck, KEY_ID, &nullifier, &empty).is_none());
    }

    #[test]
    fn a_sealed_refund_token_carries_no_plaintext_amount() {
        let ck = client_key(7);
        // As wide an amount as `L` allows, so its bytes are distinctive.
        let t: u128 = 0x89ab_cdef;
        let (_, _, proof, _, cbor) = refund_fixture((1 << ACT_L) - 1, t, t);
        let nullifier = proof.nullifier().to_bytes().to_vec();
        let t_bytes = credit_to_scalar::<ACT_L>(t).unwrap().to_bytes();
        // The bare token does carry the amount: that is what is being hidden.
        assert!(contains(&cbor, &t_bytes));

        let sealed = seal_refund_token(&ck, KEY_ID, &nullifier, RefundStage::Final, &cbor).unwrap();
        let bytes = sealed.as_bytes();
        assert!(!contains(bytes, &t_bytes));
        // Nor the amount's own bytes, nor any run of the CBOR.
        assert!(!contains(bytes, &(t as u32).to_le_bytes()));
        assert!(!cbor.windows(12).any(|w| contains(bytes, w)));

        // And the length is the same whatever the amount.
        let (_, _, p0, _, c0) = refund_fixture(1000, 300, 0);
        let s0 = seal_refund_token(
            &ck,
            KEY_ID,
            &p0.nullifier().to_bytes(),
            RefundStage::Final,
            &c0,
        )
        .unwrap();
        assert_eq!(s0.as_bytes().len(), bytes.len());
        assert_eq!(bytes.len(), 1 + 12 + REFUND_STAGE_LEN + cbor.len() + 16);
    }

    #[test]
    fn the_refund_token_key_is_its_own() {
        let ck = client_key(7);
        // Not the issuer-key wrapping key's derivation over the same bytes...
        assert_ne!(
            *derive_refund_token_key(&ck, KEY_ID),
            derive_key_encryption_key(ck.as_bytes(), KEY_ID)
        );
        // ...and not another issuer key's refund-token key...
        assert_ne!(
            *derive_refund_token_key(&ck, KEY_ID),
            *derive_refund_token_key(&ck, &"0".repeat(64))
        );
        // ...and not another client's.
        assert_ne!(
            *derive_refund_token_key(&ck, KEY_ID),
            *derive_refund_token_key(&client_key(8), KEY_ID)
        );
    }

    #[test]
    fn a_sealed_refund_token_opens_only_with_its_clients_key() {
        let ck = client_key(7);
        let (_, _, proof, _, cbor) = refund_fixture(1000, 300, 117);
        let nullifier = proof.nullifier().to_bytes().to_vec();
        let sealed = seal_refund_token(&ck, KEY_ID, &nullifier, RefundStage::Final, &cbor).unwrap();

        // A recovery presenting any other key opens nothing.
        for other in [client_key(8), client_key(0)] {
            assert!(open_refund_token(&other, KEY_ID, &nullifier, &sealed).is_none());
        }
        let mut near = [7u8; 32];
        near[31] ^= 0x01;
        assert!(
            open_refund_token(&RefundKey::from_bytes(near), KEY_ID, &nullifier, &sealed).is_none()
        );
    }

    /// A stored refund says whether it is provisional inside the seal: a
    /// provisional token and a final one of the same spend are the same
    /// length, and each opens to its own stage.
    #[test]
    fn a_refunds_stage_travels_inside_the_seal() {
        let ck = client_key(7);
        let (_, _, proof, _, cbor) = refund_fixture(1000, 300, 117);
        let nullifier = proof.nullifier().to_bytes().to_vec();
        let provisional =
            seal_refund_token(&ck, KEY_ID, &nullifier, RefundStage::Provisional, &cbor).unwrap();
        let final_ = seal_refund_token(&ck, KEY_ID, &nullifier, RefundStage::Final, &cbor).unwrap();
        assert_eq!(provisional.as_bytes().len(), final_.as_bytes().len());
        assert_eq!(
            open_refund_token(&ck, KEY_ID, &nullifier, &provisional).map(|(stage, _)| stage),
            Some(RefundStage::Provisional)
        );
        assert_eq!(
            open_refund_token(&ck, KEY_ID, &nullifier, &final_).map(|(stage, _)| stage),
            Some(RefundStage::Final)
        );
    }

    /// **The live set is held exactly as long as some holder serves the
    /// spend**: counted, so a second request presenting the same nullifier
    /// (a double spend, refused at recording) does not end the first one's
    /// entry when it goes away.
    #[test]
    fn a_spend_is_live_until_its_last_holder_lets_go() {
        let mut keys = Cache::new();
        let hash = add_key(&mut keys, SystemTime::now() + DAY);
        let (act, _) = spend(&keys[&hash], 1000, 300);
        let key_id = hex::encode(act.issuer_key_hash);
        let nullifier = act.spend_proof.nullifier().to_bytes().to_vec();
        let live = Arc::new(LiveSpends::default());
        assert!(!live.is_live(&key_id, &nullifier));
        let first = Arc::new(live.serve(&act).unwrap());
        let task_copy = Arc::clone(&first);
        let duplicate = live.serve(&act).unwrap();
        drop(duplicate);
        assert!(
            live.is_live(&key_id, &nullifier),
            "the duplicate ended nothing"
        );
        drop(first);
        assert!(
            live.is_live(&key_id, &nullifier),
            "the stream task still holds it"
        );
        drop(task_copy);
        assert!(!live.is_live(&key_id, &nullifier));
    }

    /// **A shutdown records no spend and waits for the ones it serves.**
    /// Draining closes the set at once: a spend presented after that is
    /// refused (`503`) before anything could record it, while every spend
    /// already served stays live. The drain lets them end on their own until
    /// its first bound, ends the rest then (each request's
    /// `LiveSpends::ending` resolves), and returns as soon as the last one
    /// leaves; past its second bound it gives up and says how many were
    /// left.
    #[tokio::test(start_paused = true)]
    async fn a_drain_takes_no_spend_and_waits_for_the_served_ones() {
        let mut keys = Cache::new();
        let hash = add_key(&mut keys, SystemTime::now() + DAY);
        let (quick, _) = spend(&keys[&hash], 1000, 300);
        let (slow, _) = spend(&keys[&hash], 1000, 300);
        let (stuck, _) = spend(&keys[&hash], 1000, 300);
        let (late, _) = spend(&keys[&hash], 1000, 300);
        let start = tokio::time::Instant::now();
        let (end_at, give_up_at) = (
            start + Duration::from_secs(5),
            start + Duration::from_secs(8),
        );

        // Settles on its own, inside the first bound.
        let live = Arc::new(LiveSpends::default());
        let quick = live.serve(&quick).unwrap();
        let ended_quick = tokio::spawn(async move {
            tokio::time::sleep(Duration::from_secs(1)).await;
            drop(quick);
        });
        // Settles once ended.
        let slow = live.serve(&slow).unwrap();
        let ended_slow = tokio::spawn({
            let live = live.clone();
            async move {
                live.ending().await;
                assert_eq!(
                    tokio::time::Instant::now(),
                    end_at,
                    "ended at the first bound"
                );
                tokio::time::sleep(Duration::from_millis(100)).await;
                drop(slow);
            }
        });
        let drained = tokio::spawn({
            let live = live.clone();
            async move { live.drain(end_at, give_up_at).await }
        });
        tokio::task::yield_now().await;
        match live.serve(&late) {
            Err(ServerError::ServiceUnavailable(_)) => {}
            Err(e) => panic!("expected 503, got {e:?}"),
            Ok(_) => panic!("a draining process took a new spend"),
        }
        assert_eq!(drained.await.unwrap(), 0, "both settled");
        assert_eq!(
            tokio::time::Instant::now(),
            end_at + Duration::from_millis(100),
            "the drain ends when the last spend leaves"
        );
        ended_quick.await.unwrap();
        ended_slow.await.unwrap();

        // One that never leaves: the drain gives up at its second bound.
        let live = Arc::new(LiveSpends::default());
        let start = tokio::time::Instant::now();
        let stuck = live.serve(&stuck).unwrap();
        assert_eq!(
            live.drain(
                start + Duration::from_secs(5),
                start + Duration::from_secs(8)
            )
            .await,
            1
        );
        assert_eq!(tokio::time::Instant::now(), start + Duration::from_secs(8));
        drop(stuck);
        assert_eq!(live.count(), 0);
    }

    /// **No forks.** A spend can be answered by two refunds: the provisional
    /// one (`t = 0`) stored with its nullifier, and the final one stored at
    /// settlement (or, after a lost response, either of them through
    /// recovery). Both complete, but to successors with one nullifier, fixed
    /// by the commitment inside the spend proof that every refund of it
    /// signs: spending either records that nullifier, and the other is then
    /// refused as a double spend. So however many refunds a spend gets, at
    /// most one successor is ever spendable, and no value is created.
    #[test]
    fn the_provisional_and_final_successors_of_one_spend_cannot_both_be_spent() {
        let mut keys = Cache::new();
        let hash = add_key(&mut keys, SystemTime::now() + DAY);
        let key = &keys[&hash];
        let (act, prerefund) = spend(key, 1000, 300);

        // Both refunds, as the chat path signs them: `t = 0` at pre-flight,
        // the settled `t` at the end.
        let provisional = verify_presented_spend(key, &act).unwrap();
        let (final_cbor, _) = sign_refund(&keys, &act, 117, SystemTime::now()).unwrap();
        let complete = |cbor: &[u8]| {
            prerefund
                .to_credit_token(
                    params(),
                    &act.spend_proof,
                    &Refund::from_cbor(cbor).unwrap(),
                    key.secret_key.public(),
                )
                .unwrap()
        };
        let from_provisional = complete(&provisional.cbor);
        let from_final = complete(&final_cbor);
        assert_eq!(
            scalar_to_credit::<ACT_L>(&from_provisional.credits()).unwrap(),
            1000 - 300
        );
        assert_eq!(
            scalar_to_credit::<ACT_L>(&from_final.credits()).unwrap(),
            1000 - 300 + 117
        );

        // Each successor's next spend reveals the same nullifier...
        let next = |token: &anonymous_credits::p384::CreditToken| {
            token
                .prove_spend::<ACT_L>(params(), credit_to_scalar::<ACT_L>(10).unwrap(), OsRng)
                .unwrap()
                .0
                .nullifier()
        };
        assert_eq!(next(&from_provisional), next(&from_final));
        // ...which is what the nullifier table refuses the second time
        // (`db::record_nullifier`: the `(issuer_key_id, value)` primary key).
        let mut recorded = std::collections::HashSet::new();
        assert!(recorded.insert(next(&from_final).to_bytes().to_vec()));
        assert!(!recorded.insert(next(&from_provisional).to_bytes().to_vec()));
    }

    /// **No forks, for every input.** Each input of a two-input request is
    /// its own spend under its own key, and every refund of it, the
    /// provisional one and the final one alike, signs the commitment inside
    /// that input's proof. So each input's provisional and final successors
    /// share one nullifier, and the two inputs' successors share none: one
    /// spendable successor per input, under that input's key. Here the inputs
    /// are under two keys (an older key's residual drained, a newer key's
    /// credential filling), charged 4,000 across a drain of 3,000 and a fill
    /// of 3,200, in input order.
    #[test]
    fn each_input_of_a_two_input_request_has_exactly_one_successor_nullifier() {
        let mut keys = Cache::new();
        let old = add_key(&mut keys, SystemTime::now() + DAY);
        let new = add_key(&mut keys, SystemTime::now() + 8 * DAY);
        let (drain, drain_pre) = spend(&keys[&old], 3_000, 3_000);
        let (fill, fill_pre) = spend(&keys[&new], 10_000, 3_200);
        let returns =
            eidola_common::spend_credentials::partial_returns(&[3_000, 3_200], 4_000).unwrap();
        assert_eq!(returns, [0, 2_200]);

        let mut seen = std::collections::HashSet::new();
        for ((act, pre, key_hash), (t, settled)) in
            [(&drain, &drain_pre, old), (&fill, &fill_pre, new)]
                .into_iter()
                .zip([(returns[0], 0), (returns[1], 9_000)])
        {
            let key = &keys[&key_hash];
            let provisional = verify_presented_spend(key, act).unwrap();
            let (final_cbor, final_key) = sign_refund(&keys, act, t, SystemTime::now()).unwrap();
            assert_eq!(
                final_key,
                hex::encode(key_hash),
                "each refund under its own key"
            );
            let complete = |cbor: &[u8], under: &DecryptedIssuerKey| {
                pre.to_credit_token(
                    params(),
                    &act.spend_proof,
                    &Refund::from_cbor(cbor).unwrap(),
                    under.secret_key.public(),
                )
            };
            let from_provisional = complete(&provisional.cbor, key).unwrap();
            let from_final = complete(&final_cbor, key).unwrap();
            assert_eq!(
                scalar_to_credit::<ACT_L>(&from_final.credits()).unwrap(),
                settled
            );
            // The refund completes only under its input's own key.
            let other = &keys[if key_hash == old { &new } else { &old }];
            assert!(complete(&final_cbor, other).is_err());
            // The two successors of this input share one nullifier, which no
            // other input's successor has.
            let next = |token: &anonymous_credits::p384::CreditToken| {
                token
                    .prove_spend::<ACT_L>(params(), Scalar::ZERO, OsRng)
                    .unwrap()
                    .0
                    .nullifier()
                    .to_bytes()
                    .to_vec()
            };
            assert_eq!(next(&from_provisional), next(&from_final));
            assert!(seen.insert(next(&from_final)), "distinct across inputs");
        }
    }

    /// The pre-flight of a request with several inputs, against an
    /// unreachable database (nothing is recorded here): a repeated credential
    /// and a share of zero are refused before any proof is verified, and two
    /// inputs under two keys verify, each under its own.
    #[test]
    fn several_inputs_are_checked_before_any_is_verified() {
        std::thread::Builder::new()
            .stack_size(64 << 20)
            .spawn(|| {
                tokio::runtime::Builder::new_current_thread()
                    .enable_all()
                    .build()
                    .unwrap()
                    .block_on(several_inputs_are_checked())
            })
            .unwrap()
            .join()
            .unwrap();
    }

    async fn several_inputs_are_checked() {
        let mut keys = Cache::new();
        let old = add_key(&mut keys, SystemTime::now() + DAY);
        let new = add_key(&mut keys, SystemTime::now() + 8 * DAY);
        // One credential spent twice in one request, with two shares: the
        // fork nullifiers exist to stop.
        let token = credential(&keys[&old], 1_000);
        let twice: Vec<crate::auth::ActSpend> = [300u128, 400]
            .into_iter()
            .map(|charge| crate::auth::ActSpend {
                challenge_digest: compute_challenge_digest(),
                issuer_key_hash: old,
                spend_proof: token
                    .prove_spend::<ACT_L>(
                        params(),
                        credit_to_scalar::<ACT_L>(charge).unwrap(),
                        OsRng,
                    )
                    .unwrap()
                    .0,
                refund_key: RefundKey::from_bytes([0x22; 32]),
            })
            .collect();
        let (zero, _) = spend(&keys[&old], 1_000, 0);
        let (drain, _) = spend(&keys[&old], 1_000, 1_000);
        let (fill, _) = spend(&keys[&new], 1_000, 500);
        let state = unreachable_state(keys);

        let err = crate::settlement::check_presented_spends(&state, twice.clone())
            .await
            .err()
            .expect("one credential twice is refused");
        assert!(matches!(err, ServerError::BadRequest { .. }), "{err:?}");
        assert!(
            twice
                .iter()
                .all(|a| verification_count::of(&a.spend_proof) == 0)
        );

        let with_zero = vec![drain.clone(), zero.clone()];
        let err = crate::settlement::check_presented_spends(&state, with_zero)
            .await
            .err()
            .expect("a zero share is refused");
        assert!(matches!(err, ServerError::BadRequest { .. }), "{err:?}");
        assert_eq!(verification_count::of(&drain.spend_proof), 0);

        let verified =
            crate::settlement::check_presented_spends(&state, vec![drain.clone(), fill.clone()])
                .await
                .unwrap();
        assert_eq!(verified[0].share, 1_000);
        assert_eq!(verified[1].share, 500);
        assert_eq!(verified[0].provisional.issuer_key_id, hex::encode(old));
        assert_eq!(verified[1].provisional.issuer_key_id, hex::encode(new));
        assert_eq!(verification_count::of(&drain.spend_proof), 1);
        assert_eq!(verification_count::of(&fill.spend_proof), 1);
    }

    /// Settlement across two inputs under two keys, against an unreachable
    /// database (storing is best-effort): the refunds come back in input
    /// order, each under its own input's key, and complete to the in-order
    /// allocation of the charge. A charge of the whole hold returns each
    /// input's untouched balance; a charge of nothing returns every share.
    #[test]
    fn a_two_input_request_settles_each_input_under_its_own_key() {
        std::thread::Builder::new()
            .stack_size(64 << 20)
            .spawn(|| {
                tokio::runtime::Builder::new_current_thread()
                    .enable_all()
                    .build()
                    .unwrap()
                    .block_on(two_inputs_settle())
            })
            .unwrap()
            .join()
            .unwrap();
    }

    async fn two_inputs_settle() {
        let mut keys = Cache::new();
        let old = add_key(&mut keys, SystemTime::now() + DAY);
        let new = add_key(&mut keys, SystemTime::now() + 8 * DAY);
        let (drain, drain_pre) = spend(&keys[&old], 3_000, 3_000);
        let (fill, fill_pre) = spend(&keys[&new], 10_000, 3_200);
        let params = params().clone();
        let publics = [
            keys[&old].secret_key.public().clone(),
            keys[&new].secret_key.public().clone(),
        ];
        let state = unreachable_state(keys);
        let inputs = crate::settlement::tests::paid_inputs(
            &state,
            vec![drain.clone(), fill.clone()],
            vec![3_000, 3_200],
        );

        for (charge, expected) in [
            (500u128, [2_500u128, 10_000]),
            (4_000, [0, 9_000]),
            (6_200, [0, 6_800]),
            (0, [3_000, 10_000]),
        ] {
            let refunds = crate::settlement::settle_inputs(&state, &inputs, charge).await;
            assert_eq!(refunds.len(), 2, "one refund per input, in input order");
            assert_eq!(refunds[0].issuer_key_id, hex::encode(old));
            assert_eq!(refunds[1].issuer_key_id, hex::encode(new));
            for (i, (act, pre)) in [(&drain, &drain_pre), (&fill, &fill_pre)]
                .into_iter()
                .enumerate()
            {
                let refund =
                    Refund::from_cbor(&URL_SAFE_NO_PAD.decode(&refunds[i].refund).unwrap())
                        .unwrap();
                let next = pre
                    .to_credit_token(&params, &act.spend_proof, &refund, &publics[i])
                    .unwrap();
                assert_eq!(
                    scalar_to_credit::<ACT_L>(&next.credits()).unwrap(),
                    expected[i],
                    "input {i} charged {charge}"
                );
            }
        }
    }

    /// A request refused after its nullifier is recorded is settled with its
    /// final refund even when its handler is dropped first (the client went
    /// away): the settlement runs in the request's own task. Held at the key
    /// cache so the handler is dropped while the settlement is still waiting.
    #[test]
    fn a_refused_request_is_settled_after_its_handler_is_dropped() {
        std::thread::Builder::new()
            .stack_size(64 << 20)
            .spawn(|| {
                tokio::runtime::Builder::new_current_thread()
                    .enable_all()
                    .build()
                    .unwrap()
                    .block_on(a_refused_request_is_settled_without_its_handler())
            })
            .unwrap()
            .join()
            .unwrap();
    }

    async fn a_refused_request_is_settled_without_its_handler() {
        let mut keys = Cache::new();
        let hash = add_key(&mut keys, SystemTime::now() + DAY);
        let (act, _) = spend(&keys[&hash], 100, 10);
        let proof = act.spend_proof.clone();
        let state = unreachable_state(keys);
        crate::settlement::check_presented_spends(&state, vec![act.clone()])
            .await
            .unwrap();
        assert_eq!(verification_count::of(&proof), 1);

        let validated =
            crate::engine_trust::protocol::ValidatedRequest::from_bytes(bytes::Bytes::from_static(
                br#"{"model":"unknown","input":[{"type":"message","role":"user","content":"hi"}]}"#,
            ))
            .unwrap();
        let inputs = crate::settlement::tests::paid_inputs(&state, vec![act], vec![10]);
        let recording = async move { Ok(inputs) };

        let settling = state.credential_key_cache.clone().write_owned().await;
        let mut handler = Box::pin(crate::handlers::run_paid_request(
            state.clone(),
            validated,
            Err(crate::models::ModelRefError::Unknown),
            recording,
        ));
        for _ in 0..10 {
            assert!(futures_util::poll!(&mut handler).is_pending());
            tokio::task::yield_now().await;
        }
        drop(handler);
        drop(settling);

        let key_id = hex::encode(hash);
        let nullifier = proof.nullifier().to_bytes().to_vec();
        let until = std::time::Instant::now() + Duration::from_secs(10);
        while verification_count::of(&proof) < 2 || state.live_spends.is_live(&key_id, &nullifier) {
            assert!(
                std::time::Instant::now() < until,
                "the request was never settled"
            );
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    }

    /// A mint refused by a serialization failure or by the one-key-per-epoch
    /// constraint lost a race; one refused for anything else did not.
    #[tokio::test(flavor = "multi_thread")]
    #[ignore = "needs a disposable BILLING_TEST_DATABASE_URL"]
    async fn a_mint_that_lost_a_race_is_recognised() {
        use db::{MintError, insert_issuer_key_checked};

        let database =
            eidola_postgres::test_support::TestDatabase::new(eidola_schema::SCHEMA).await;
        let pool = &database.pool;
        let n = current_epoch();
        let wanted = [
            epoch_instants(n).unwrap().0,
            epoch_instants(n + 1).unwrap().0,
        ];
        let key = |epoch| generate_key(&[7; 32], epoch).unwrap();

        // Two instances that each saw neither key: the second to commit
        // cannot be serialized after the first, though their rows differ.
        let raced = insert_issuer_key_checked(pool, DOMAIN_SEPARATOR, &wanted, |present| {
            assert!(present.is_empty());
            let other = insert_issuer_key_checked(pool, DOMAIN_SEPARATOR, &wanted, |_| {
                Ok(Some(key(n + 1)))
            });
            let other =
                tokio::task::block_in_place(|| tokio::runtime::Handle::current().block_on(other));
            assert!(other.unwrap().is_some());
            Ok(Some(key(n)))
        })
        .await;
        assert!(matches!(raced, Err(MintError::LostRace(_))));

        let taken =
            insert_issuer_key_checked(pool, DOMAIN_SEPARATOR, &wanted, |_| Ok(Some(key(n + 1))))
                .await;
        assert!(matches!(taken, Err(MintError::LostRace(_))));

        let refused = insert_issuer_key_checked(pool, DOMAIN_SEPARATOR, &wanted, |_| {
            let mut backwards = key(n);
            std::mem::swap(&mut backwards.issue_from, &mut backwards.issue_until);
            Ok(Some(backwards))
        })
        .await;
        assert!(matches!(refused, Err(MintError::Failed(_))));
    }

    /// **Another separator's key takes no epoch's place.** The calendar v0.1.0
    /// kept had 7-day epochs under another separator, and some of its keys
    /// begin exactly where this calendar's do: the gateway mints its own beside
    /// them, lists only those, and refuses a spend under the other.
    #[tokio::test]
    #[ignore = "needs a disposable BILLING_TEST_DATABASE_URL"]
    async fn a_key_of_another_separator_does_not_stand_in_an_epochs_place() {
        let database =
            eidola_postgres::test_support::TestDatabase::new(eidola_schema::SCHEMA).await;
        let pool = &database.pool;
        let n = current_epoch();
        let week = Duration::from_secs(7 * 86_400);
        let mut older = Vec::new();
        for epoch in [n, n + 1] {
            let from = epoch_instants(epoch).unwrap().0;
            let mut row = generate_key(&[7; 32], epoch).unwrap();
            row.domain_separator = "ACT-v1:eidola:inference:production:2026-03-05".into();
            // Long accepted, so the gateway cannot pass over it as expired.
            (row.issue_until, row.accept_until) = (from + week, from + 20 * week);
            older.push(compute_key_hash(&row.public_key));
            let separator = row.domain_separator.clone();
            db::insert_issuer_key_checked(pool, &separator, &[from], |present| {
                assert!(present.is_empty());
                Ok(Some(row))
            })
            .await
            .unwrap();
        }

        let cache = KeyCache::default();
        let current = ensure_keys(&cache, &[7; 32], pool).await.unwrap();
        assert!(!older.contains(&current));
        let listed = db::get_valid_issuer_keys(pool, DOMAIN_SEPARATOR)
            .await
            .unwrap();
        let listed: Vec<_> = listed
            .iter()
            .map(|r| canonical_epoch(r.issue_from, r.issue_until, r.accept_until))
            .collect();
        assert_eq!(listed, [Some(n), Some(n + 1)]);
        assert_eq!(cache.read().await.len(), 2);
        for key in &older {
            let spending = load_key(&cache, &[7; 32], pool, key, KeyUse::Spend).await;
            assert!(spending.is_err(), "a spend under another separator's key");
        }
    }

    /// A recording whose outcome was unknown is this call's only when every
    /// row read back holds exactly the token this call sealed for it.
    #[test]
    fn an_unacknowledged_recording_is_recognised_by_its_own_tokens() {
        let token = |b: u8| SealedRefundToken::from_stored(vec![b; 8]);
        let sealed = [token(1), token(2)];
        assert!(recorded_by_this_call(
            &[Some(token(1)), Some(token(2))],
            &sealed
        ));
        // Not recorded, recorded in part, or recorded by another request.
        assert!(!recorded_by_this_call(&[None, None], &sealed));
        assert!(!recorded_by_this_call(&[Some(token(1)), None], &sealed));
        assert!(!recorded_by_this_call(
            &[Some(token(1)), Some(token(3))],
            &sealed
        ));
        assert!(!recorded_by_this_call(&[Some(token(1))], &sealed));
    }

    /// A request's inputs are recorded all or none, against Postgres: an
    /// input already recorded (a replay, or a recovery that raced the
    /// request) leaves the other unrecorded, and its recovery is then a full
    /// refund; the same credential twice records nothing; two requests sharing
    /// inputs in opposite orders record one of them and never deadlock; and a
    /// two-input request under two keys, settled across its inputs, stores
    /// each input's final refund over its own provisional one, under its own
    /// key. Needs `DATABASE_URL` with `schema.sql` applied; run with
    /// `--test-threads=1` beside the other database tests.
    #[test]
    #[ignore]
    fn a_requests_inputs_are_recorded_all_or_none() {
        std::thread::Builder::new()
            .stack_size(64 << 20)
            .spawn(|| {
                tokio::runtime::Builder::new_current_thread()
                    .enable_all()
                    .build()
                    .unwrap()
                    .block_on(inputs_recorded_all_or_none())
            })
            .unwrap()
            .join()
            .unwrap();
    }

    async fn inputs_recorded_all_or_none() {
        use crate::auth::ActSpend;
        use crate::backend::Catalog;

        let _ = rustls::crypto::CryptoProvider::install_default(eidola_tls::provider());
        let pool = eidola_postgres::create_pool(
            &std::env::var("DATABASE_URL").expect("DATABASE_URL must be set"),
            None,
            eidola_postgres::test_support::ssl_cert().as_deref(),
            eidola_common::env::DEFAULT_DATABASE_POOL_SIZE,
        )
        .unwrap();
        let master_key: [u8; 32] =
            hex::decode(std::env::var("CREDENTIAL_MASTER_KEY").unwrap_or_else(|_| "00".repeat(32)))
                .unwrap()
                .try_into()
                .unwrap();
        let cache: KeyCache = Arc::new(RwLock::new(HashMap::new()));
        let current = ensure_keys(&cache, &master_key, &pool).await.unwrap();
        // The next epoch's key accepts spends too: two keys to mix.
        let next = {
            let keys = cache.read().await;
            let epoch = keys[&current].epoch;
            *keys
                .iter()
                .find(|(_, k)| k.epoch == epoch + 1)
                .expect("the next epoch's key is minted with the current one")
                .0
        };
        let state = AppState::new(
            Catalog::new(None).unwrap(),
            None,
            pool.clone(),
            master_key,
            cache.clone(),
            None,
            None,
        );
        let input = |key_hash: [u8; 32], credits: u128, charge: u128, fill: u8| {
            let cache = cache.clone();
            async move {
                let keys = cache.read().await;
                let (act, pre) = spend(&keys[&key_hash], credits, charge);
                (
                    ActSpend {
                        refund_key: client_key(fill),
                        ..act
                    },
                    pre,
                )
            }
        };
        let client = pool.get().await.unwrap();
        let recorded = async |act: &ActSpend| -> bool {
            client
                .query_opt(
                    "SELECT 1 FROM nullifier WHERE issuer_key_id = $1 AND value = $2",
                    &[
                        &hex::encode(act.issuer_key_hash),
                        &act.spend_proof.nullifier().to_bytes().to_vec(),
                    ],
                )
                .await
                .unwrap()
                .is_some()
        };
        let provisional_of = |act: &ActSpend| {
            let cache = cache.clone();
            let act = act.clone();
            async move {
                let keys = cache.read().await;
                verify_presented_spend(&keys[&act.issuer_key_hash], &act).unwrap()
            }
        };
        let stage = RefundStage::Provisional;

        // An input already recorded refuses the request, and records nothing
        // of the other input.
        let (drain, drain_pre) = input(current, 3_000, 3_000, 1).await;
        let (fill, _) = input(next, 5_000, 2_000, 2).await;
        let (p_drain, p_fill) = (provisional_of(&drain).await, provisional_of(&fill).await);
        assert!(
            record_spend(&state, &fill, stage, &p_fill)
                .await
                .unwrap()
                .is_some()
        );
        let refused = record_spends(&state, &[(&drain, &p_drain), (&fill, &p_fill)], stage)
            .await
            .unwrap();
        assert!(refused.is_none(), "a recorded input refuses the request");
        assert!(
            !recorded(&drain).await,
            "and the other input is not recorded"
        );
        // The unrecorded input is still its holder's: recovered as a request
        // that never arrived, charged the request fee and nothing more.
        let Json(answer) = recover_presented_refund(&state, &drain).await.unwrap();
        assert!(!answer.provisional);
        let recovered = {
            let keys = cache.read().await;
            let key = &keys[&current];
            drain_pre
                .to_credit_token(
                    params(),
                    &drain.spend_proof,
                    &Refund::from_cbor(&URL_SAFE_NO_PAD.decode(&answer.refunds[0].refund).unwrap())
                        .unwrap(),
                    key.secret_key.public(),
                )
                .unwrap()
        };
        assert_eq!(
            scalar_to_credit::<ACT_L>(&recovered.credits()).unwrap(),
            3_000 - eidola_common::pricing::REQUEST_FEE_CREDITS as u128
        );

        // The same credential twice in one request records nothing.
        let (twice, _) = input(current, 1_000, 300, 3).await;
        let p_twice = provisional_of(&twice).await;
        assert!(
            record_spends(&state, &[(&twice, &p_twice), (&twice, &p_twice)], stage)
                .await
                .unwrap()
                .is_none()
        );
        assert!(!recorded(&twice).await);

        // Two requests sharing both inputs, in opposite orders, at once:
        // exactly one records them, and neither deadlocks.
        for round in 0..20u8 {
            let (a, _) = input(current, 1_000, 100, 10 + round).await;
            let (b, _) = input(next, 1_000, 100, 40 + round).await;
            let (pa, pb) = (provisional_of(&a).await, provisional_of(&b).await);
            let forward = [(&a, &pa), (&b, &pb)];
            let backward = [(&b, &pb), (&a, &pa)];
            let (one, two) = tokio::join!(
                record_spends(&state, &forward, stage),
                record_spends(&state, &backward, stage),
            );
            let wins = [one.unwrap(), two.unwrap()]
                .iter()
                .filter(|r| r.is_some())
                .count();
            assert_eq!(wins, 1, "round {round}: exactly one request records");
            assert!(recorded(&a).await && recorded(&b).await);
        }

        // A two-input request under two keys, served by this process from
        // before it is recorded: recovery calls each input's refund
        // provisional while it is served. Settled at a charge of 1,500 across
        // a drain of 1,000 and a fill of 2,000, each final refund replaces its
        // own provisional one, under its own key.
        let (drain, drain_pre) = input(current, 1_000, 1_000, 90).await;
        let (fill, fill_pre) = input(next, 5_000, 2_000, 91).await;
        let (p_drain, p_fill) = (provisional_of(&drain).await, provisional_of(&fill).await);
        let inputs = crate::settlement::record_inputs(
            state.clone(),
            vec![
                VerifiedSpend {
                    act: drain.clone(),
                    share: 1_000,
                    provisional: p_drain,
                },
                VerifiedSpend {
                    act: fill.clone(),
                    share: 2_000,
                    provisional: p_fill,
                },
            ],
        )
        .await
        .expect("both inputs record");
        for act in [&drain, &fill] {
            let Json(answer) = recover_presented_refund(&state, act).await.unwrap();
            assert!(answer.provisional, "each input is provisional while served");
        }
        let refunds = crate::settlement::settle_inputs(&state, &inputs, 1_500).await;
        assert_eq!(refunds.len(), 2);
        // The request is over: neither input is served any more.
        drop(inputs);
        for ((act, pre, key_hash), expected) in
            [(&drain, &drain_pre, current), (&fill, &fill_pre, next)]
                .into_iter()
                .zip([0u128, 4_500])
        {
            let Json(answer) = recover_presented_refund(&state, act).await.unwrap();
            assert!(!answer.provisional, "settled: the final refund is stored");
            assert_eq!(answer.refunds[0].issuer_key_id, hex::encode(key_hash));
            let keys = cache.read().await;
            let key = &keys[&key_hash];
            let next_token = pre
                .to_credit_token(
                    params(),
                    &act.spend_proof,
                    &Refund::from_cbor(&URL_SAFE_NO_PAD.decode(&answer.refunds[0].refund).unwrap())
                        .unwrap(),
                    key.secret_key.public(),
                )
                .unwrap();
            assert_eq!(
                scalar_to_credit::<ACT_L>(&next_token.credits()).unwrap(),
                expected
            );
        }
    }

    impl RecordedSpend {
        /// `act` as if recorded and served, with nothing on any row: storing
        /// its final refund always fails.
        pub(crate) fn unrecorded(
            serving: &Arc<LiveSpends>,
            act: crate::auth::ActSpend,
            share: u128,
        ) -> Self {
            Self {
                _live: Arc::new(serving.serve(&act).unwrap()),
                act,
                share,
                provisional: Arc::new(SealedRefundToken::from_stored(Vec::new())),
            }
        }
    }

    /// An `AppState` holding `keys`, whose database is unreachable.
    pub(crate) fn unreachable_state(keys: Cache) -> AppState {
        let pool = eidola_postgres::create_pool(
            "postgres://nobody@127.0.0.1:1/none?sslmode=verify-full",
            None,
            None,
            eidola_common::env::DEFAULT_DATABASE_POOL_SIZE,
        )
        .unwrap();
        AppState::new(
            crate::backend::Catalog::new(None).unwrap(),
            None,
            pool,
            [0u8; 32],
            Arc::new(RwLock::new(keys)),
            None,
            None,
        )
    }

    /// The body form of one spend, from `act`'s Token bytes, with `refund_key`
    /// as given.
    fn credential_wire(
        token: &[u8],
        refund_key: &str,
    ) -> eidola_common::spend_credentials::CredentialWire {
        eidola_common::spend_credentials::CredentialWire::from_parts(
            eidola_common::spend_credentials::encode_token(token),
            refund_key.to_string(),
        )
    }

    fn token_bytes(proof: &SpendProof<ACT_L>) -> Vec<u8> {
        let mut token = Vec::new();
        token.extend_from_slice(&ACT_TOKEN_TYPE.to_be_bytes());
        token.extend_from_slice(&compute_challenge_digest());
        token.extend_from_slice(&[9u8; 32]);
        token.extend_from_slice(&proof.to_cbor().unwrap());
        token
    }

    /// A spend arrives with its refund recovery key or is refused, before the
    /// handler records anything.
    #[test]
    fn a_spend_without_its_refund_key_is_refused_before_it_is_taken() {
        use crate::auth::presented_spend;
        use eidola_common::refund_key::encode_refund_key;

        let (_, _, proof, _, _) = refund_fixture(1000, 300, 0);
        let token = token_bytes(&proof);
        let key = [0x5au8; 32];
        let good = encode_refund_key(&key);
        let good = std::str::from_utf8(&good).unwrap().to_string();

        for refused in [
            String::new(),
            good.to_ascii_uppercase(),
            good[..63].to_string(),
            format!("{good}0"),
        ] {
            match presented_spend(&[credential_wire(&token, &refused)]) {
                Err(ServerError::BadRequest { .. }) => {}
                Err(e) => panic!("expected 400, got {e:?}"),
                Ok(_) => panic!("a spend without a well-formed refund key was accepted"),
            }
        }
        let act = presented_spend(&[credential_wire(&token, &good)]).unwrap();
        assert_eq!(act.refund_key.as_bytes(), &key);
        assert_eq!(format!("{:?}", act.refund_key), "RefundKey(<redacted>)");
    }

    /// A spend's token is read only in the one spelling the client writes:
    /// padded base64url. The same Token without its padding, or with bytes
    /// after its spend proof, is refused as unauthenticated; no spend at all
    /// is unauthenticated too, and more than one is refused before any is
    /// decoded.
    #[test]
    fn a_spend_token_is_accepted_only_as_padded_base64url() {
        use crate::auth::presented_spend;
        use base64::engine::general_purpose::URL_SAFE;
        use eidola_common::refund_key::encode_refund_key;
        use eidola_common::spend_credentials::CredentialWire;

        let (_, _, proof, _, _) = refund_fixture(1000, 300, 0);
        let token = token_bytes(&proof);
        // The fixture's Token needs padding, so the two spellings differ.
        assert_ne!(token.len() % 3, 0);
        let refund_key = encode_refund_key(&[0x5au8; 32]);
        let refund_key = std::str::from_utf8(&refund_key).unwrap().to_string();

        assert_eq!(
            eidola_common::spend_credentials::encode_token(&token),
            URL_SAFE.encode(&token)
        );
        let act = presented_spend(&[credential_wire(&token, &refund_key)]).unwrap();
        assert_eq!(act.spend_proof.nullifier(), proof.nullifier());

        let unpadded =
            CredentialWire::from_parts(URL_SAFE_NO_PAD.encode(&token), refund_key.clone());
        let mut trailing = token.clone();
        trailing.push(0);
        for (name, wires) in [
            ("unpadded", vec![unpadded]),
            (
                "trailing bytes",
                vec![credential_wire(&trailing, &refund_key)],
            ),
            ("none", vec![]),
        ] {
            match presented_spend(&wires) {
                Err(ServerError::Unauthorized { .. }) => {}
                Err(e) => panic!("{name}: expected 401, got {e:?}"),
                Ok(_) => panic!("{name}: accepted"),
            }
        }
        let two = vec![
            credential_wire(&token, &refund_key),
            credential_wire(&token, &refund_key),
        ];
        assert!(matches!(
            presented_spend(&two),
            Err(ServerError::BadRequest { .. })
        ));
    }

    /// A credential travels in the body and nowhere else: a spend request
    /// carrying one in a header (the RFC 9577 `Authorization` header, or a
    /// refund-key header) is refused before its body is read.
    #[test]
    fn a_credential_in_a_header_is_refused() {
        use crate::auth::refuse_header_credentials;
        use axum::http::{HeaderMap, HeaderValue};

        let mut clean = HeaderMap::new();
        clean.insert("content-type", HeaderValue::from_static("application/json"));
        assert!(refuse_header_credentials(&clean).is_ok());
        for (name, value) in [
            ("authorization", "PrivateToken token=\"-_-_5a0=\""),
            ("Authorization", "Bearer x"),
            ("x-eidola-refund-key", "ab"),
        ] {
            let mut headers = clean.clone();
            headers.insert(
                axum::http::HeaderName::from_bytes(name.as_bytes()).unwrap(),
                HeaderValue::from_static(value),
            );
            assert!(
                matches!(
                    refuse_header_credentials(&headers),
                    Err(ServerError::BadRequest { .. })
                ),
                "{name}"
            );
        }
    }

    /// What anyone holds without the client: the stored row (version, nonce,
    /// ciphertext) and the public facts that address it (the issuer key id,
    /// the nullifier). The key is derived from the client's key alone, so
    /// nothing built from those opens the row; only the client's key does.
    #[test]
    fn the_stored_row_alone_without_the_client_key_opens_nothing() {
        let random_key = || {
            let mut bytes = [0u8; 32];
            OsRng.fill_bytes(&mut bytes);
            RefundKey::from_bytes(bytes)
        };
        let ck = random_key();
        let (_, _, proof, _, cbor) = refund_fixture(1000, 300, 117);
        let nullifier = proof.nullifier().to_bytes().to_vec();
        let sealed = seal_refund_token(&ck, KEY_ID, &nullifier, RefundStage::Final, &cbor).unwrap();
        let row = sealed.as_bytes();

        let as_key = |bytes: &[u8]| {
            let mut key = [0u8; 32];
            key.copy_from_slice(&Sha256::digest(bytes));
            RefundKey::from_bytes(key)
        };
        let guesses = [
            random_key(),
            as_key(&nullifier),
            as_key(KEY_ID.as_bytes()),
            as_key(&row[1..1 + SEALED_REFUND_NONCE_LEN]),
            as_key(row),
        ];
        for guess in &guesses {
            assert!(open_refund_token(guess, KEY_ID, &nullifier, &sealed).is_none());
        }
        assert_eq!(
            open_refund_token(&ck, KEY_ID, &nullifier, &sealed).map(|(_, cbor)| cbor),
            Some(cbor)
        );
    }

    /// The recovery endpoint end to end against Postgres: it stores only a
    /// sealed token, returns the same token on the next ask with the same
    /// client key, and answers another client key, a token moved from another
    /// row, or a bare token, as no token at all.
    ///
    /// `DATABASE_URL` and `CREDENTIAL_MASTER_KEY` as `just test-integration`
    /// sets them. Run on a thread with a larger stack: an unoptimized build
    /// holds several 128-bit spend proofs in the handler's future at once,
    /// which overflows a test thread's default 2 MiB.
    #[test]
    #[ignore]
    fn recovery_stores_only_sealed_tokens_and_still_returns_the_refund() {
        std::thread::Builder::new()
            .stack_size(16 << 20)
            .spawn(|| {
                tokio::runtime::Builder::new_current_thread()
                    .enable_all()
                    .build()
                    .unwrap()
                    .block_on(recovery_stores_only_sealed_tokens())
            })
            .unwrap()
            .join()
            .unwrap();
    }

    async fn recovery_stores_only_sealed_tokens() {
        use crate::auth::ActSpend;
        use crate::backend::Catalog;

        let _ = rustls::crypto::CryptoProvider::install_default(eidola_tls::provider());
        let pool = eidola_postgres::create_pool(
            &std::env::var("DATABASE_URL").expect("DATABASE_URL must be set"),
            None,
            eidola_postgres::test_support::ssl_cert().as_deref(),
            eidola_common::env::DEFAULT_DATABASE_POOL_SIZE,
        )
        .unwrap();
        let master_key: [u8; 32] =
            hex::decode(std::env::var("CREDENTIAL_MASTER_KEY").unwrap_or_else(|_| "00".repeat(32)))
                .unwrap()
                .try_into()
                .unwrap();
        let cache: KeyCache = Arc::new(RwLock::new(HashMap::new()));
        let key_hash = ensure_keys(&cache, &master_key, &pool).await.unwrap();
        let state = AppState::new(
            Catalog::new(None).unwrap(),
            None,
            pool.clone(),
            master_key,
            cache.clone(),
            None,
            None,
        );
        let key_id = hex::encode(key_hash);

        // A client's credential under the current key, and a spend of it.
        let spend = |credits: u128, charge: u128| {
            let cache = cache.clone();
            async move {
                let cache = cache.read().await;
                let key = cache.get(&key_hash).unwrap();
                let pre = PreIssuance::random(OsRng);
                let request = pre.request(params(), OsRng);
                let response = key
                    .secret_key
                    .issue::<ACT_L>(
                        params(),
                        &request,
                        credit_to_scalar::<ACT_L>(credits).unwrap(),
                        key.request_context_scalar,
                        OsRng,
                    )
                    .unwrap();
                let token = pre
                    .to_credit_token::<ACT_L>(
                        params(),
                        key.secret_key.public(),
                        &request,
                        &response,
                    )
                    .unwrap();
                token
                    .prove_spend::<ACT_L>(
                        params(),
                        credit_to_scalar::<ACT_L>(charge).unwrap(),
                        OsRng,
                    )
                    .unwrap()
            }
        };
        let act_of = |proof: SpendProof<ACT_L>, refund_key: RefundKey| ActSpend {
            challenge_digest: compute_challenge_digest(),
            issuer_key_hash: key_hash,
            spend_proof: proof,
            refund_key,
        };
        let answer = |proof: SpendProof<ACT_L>, refund_key: RefundKey| {
            let state = state.clone();
            async move {
                recover_presented_refund(&state, &act_of(proof, refund_key))
                    .await
                    .map(|Json(r)| {
                        assert_eq!(r.refunds.len(), 1, "an array of one, mirroring credentials");
                        (r.refunds[0].refund.clone(), r.provisional)
                    })
            }
        };
        let recover = |proof: SpendProof<ACT_L>, refund_key: RefundKey| {
            let answer = &answer;
            async move { answer(proof, refund_key).await.map(|(refund, _)| refund) }
        };
        let nullifier_of = |proof: &SpendProof<ACT_L>| proof.nullifier().to_bytes().to_vec();
        let client = pool.get().await.unwrap();
        let stored_row = async |nullifier: &[u8]| -> Vec<u8> {
            client
                .query_one(
                    "SELECT refund_token FROM nullifier \
                     WHERE issuer_key_id = $1 AND value = $2",
                    &[&key_id, &nullifier],
                )
                .await
                .unwrap()
                .get::<_, Option<Vec<u8>>>("refund_token")
                .unwrap()
        };

        let (proof, prerefund) = spend(5_000, 3_000).await;
        let nullifier = proof.nullifier().to_bytes().to_vec();
        let ck = client_key(7);

        // The original request never arrived: the refund of a refused request
        // (the share less the request fee) is issued, its proof verified
        // once...
        let first = recover(proof.clone(), ck.clone()).await.unwrap();
        assert_eq!(verification_count::of(&proof), 1);
        let first_cbor = URL_SAFE_NO_PAD.decode(&first).unwrap();
        // ...and what Postgres holds is the sealed token, not the CBOR.
        let row = stored_row(&nullifier).await;
        assert_eq!(row[0], SEALED_REFUND_VERSION);
        let t_bytes =
            credit_to_scalar::<ACT_L>(3_000 - eidola_common::pricing::REQUEST_FEE_CREDITS as u128)
                .unwrap()
                .to_bytes();
        assert!(contains(&first_cbor, &t_bytes));
        assert!(!contains(&row, &t_bytes));
        assert!(!first_cbor.windows(12).any(|w| contains(&row, w)));

        // Asked with another key, nothing comes back, and the row is untouched.
        match recover(proof.clone(), client_key(8)).await {
            Err(ServerError::NotFound { .. }) => {}
            Err(e) => panic!("expected 404, got {e:?}"),
            Ok(_) => panic!("a stored token opened under another client's key"),
        }
        assert_eq!(stored_row(&nullifier).await, row);
        assert_eq!(verification_count::of(&proof), 2, "one per ask");

        // Asked again with its own key, the stored token comes back and
        // completes the credential.
        let second = recover(proof.clone(), ck.clone()).await.unwrap();
        assert_eq!(second, first);
        assert_eq!(verification_count::of(&proof), 3, "one per ask");
        let refund = Refund::from_cbor(&URL_SAFE_NO_PAD.decode(&second).unwrap()).unwrap();
        let next = {
            let cache = cache.read().await;
            let key = cache.get(&key_hash).unwrap();
            prerefund
                .to_credit_token(params(), &proof, &refund, key.secret_key.public())
                .unwrap()
        };
        assert_eq!(
            scalar_to_credit::<ACT_L>(&next.credits()).unwrap(),
            5_000 - eidola_common::pricing::REQUEST_FEE_CREDITS as u128
        );

        // A spend of nothing never arrived with a request (none records one),
        // and recovery refuses it unverified, recording nothing.
        let (zero, _) = spend(5_000, 0).await;
        match recover(zero.clone(), ck.clone()).await {
            Err(ServerError::BadRequest { .. }) => {}
            Err(e) => panic!("expected 400, got {e:?}"),
            Ok(_) => panic!("a zero share was recovered"),
        }
        assert_eq!(verification_count::of(&zero), 0);
        assert!(
            client
                .query_opt(
                    "SELECT 1 FROM nullifier WHERE issuer_key_id = $1 AND value = $2",
                    &[&key_id, &nullifier_of(&zero)],
                )
                .await
                .unwrap()
                .is_none(),
            "a zero share's nullifier is recorded"
        );

        // A spend the chat path is serving: it is in this process's live set
        // before its nullifier is recorded, its row holds the provisional
        // refund (`t = 0`) from the moment it is recorded, and recovery says
        // so; once the request settles, the final one replaces it.
        let (in_flight, in_flight_pre) = spend(1000, 300).await;
        let in_flight_act = act_of(in_flight.clone(), ck.clone());
        let serving = Arc::new(state.live_spends.serve(&in_flight_act).unwrap());
        let provisional = {
            let cache = cache.read().await;
            verify_presented_spend(cache.get(&key_hash).unwrap(), &in_flight_act).unwrap()
        };
        let recorded = record_spend(
            &state,
            &in_flight_act,
            RefundStage::Provisional,
            &provisional,
        )
        .await
        .unwrap()
        .expect("recorded");
        assert!(
            record_spend(
                &state,
                &in_flight_act,
                RefundStage::Provisional,
                &provisional
            )
            .await
            .unwrap()
            .is_none(),
            "a nullifier is recorded once"
        );
        let in_flight_spend = RecordedSpend {
            act: in_flight_act,
            share: 300,
            provisional: Arc::new(recorded),
            _live: serving,
        };
        let (refund, is_provisional) = answer(in_flight.clone(), ck.clone()).await.unwrap();
        assert!(is_provisional, "provisional while this process serves it");
        assert_eq!(URL_SAFE_NO_PAD.decode(&refund).unwrap(), provisional.cbor);
        let (_, is_provisional) = answer(in_flight.clone(), ck.clone()).await.unwrap();
        assert!(is_provisional, "and on every ask while it does");
        let settled = {
            let cache = cache.read().await;
            sign_refund(&cache, &in_flight_spend.act, 117, SystemTime::now()).unwrap()
        };
        store_sealed_refund(&state, &in_flight_spend, &key_id, &settled.0)
            .await
            .unwrap();
        drop(in_flight_spend);
        let (refund, is_provisional) = answer(in_flight.clone(), ck.clone()).await.unwrap();
        assert!(!is_provisional);
        let refund = Refund::from_cbor(&URL_SAFE_NO_PAD.decode(&refund).unwrap()).unwrap();
        let next = {
            let cache = cache.read().await;
            let key = cache.get(&key_hash).unwrap();
            in_flight_pre
                .to_credit_token(params(), &in_flight, &refund, key.secret_key.public())
                .unwrap()
        };
        assert_eq!(
            scalar_to_credit::<ACT_L>(&next.credits()).unwrap(),
            1000 - 300 + 117
        );

        // A spend no request in this process is serving (its gateway crashed,
        // or restarted): the provisional refund is its last word, and
        // recovery declares it so at once.
        let (crashed, _) = spend(1000, 300).await;
        let crashed_act = act_of(crashed.clone(), ck.clone());
        let crashed_refund = {
            let cache = cache.read().await;
            verify_presented_spend(cache.get(&key_hash).unwrap(), &crashed_act).unwrap()
        };
        let crashed_recorded = record_spend(
            &state,
            &crashed_act,
            RefundStage::Provisional,
            &crashed_refund,
        )
        .await
        .unwrap()
        .expect("recorded");
        let (refund, is_provisional) = answer(crashed.clone(), ck.clone()).await.unwrap();
        assert!(
            !is_provisional,
            "nothing serves it, so the provisional refund is final"
        );
        assert_eq!(
            URL_SAFE_NO_PAD.decode(&refund).unwrap(),
            crashed_refund.cbor
        );
        // Recovery rewrote the row as final, so a final refund that a request
        // elsewhere writes now (a compare-and-swap on the provisional refund
        // it recorded) loses the swap and changes nothing.
        assert_ne!(
            stored_row(&nullifier_of(&crashed)).await,
            crashed_recorded.as_bytes()
        );
        let elsewhere = Arc::new(LiveSpends::default());
        let late = RecordedSpend {
            _live: Arc::new(elsewhere.serve(&crashed_act).unwrap()),
            act: crashed_act.clone(),
            share: 300,
            provisional: Arc::new(crashed_recorded),
        };
        let signed = {
            let cache = cache.read().await;
            sign_refund(&cache, &late.act, 117, SystemTime::now()).unwrap()
        };
        assert!(
            store_sealed_refund(&state, &late, &key_id, &signed.0)
                .await
                .is_err()
        );
        let (refund, _) = answer(crashed.clone(), ck.clone()).await.unwrap();
        assert_eq!(
            URL_SAFE_NO_PAD.decode(&refund).unwrap(),
            crashed_refund.cbor
        );

        // Another spend whose row exists: the first row's sealed token copied
        // onto it, or a plaintext token, recovers nothing.
        let (other, _) = spend(1000, 50).await;
        let other_nullifier = other.nullifier().to_bytes().to_vec();
        let placeholder = seal_refund_token(
            &client_key(9),
            &key_id,
            &other_nullifier,
            RefundStage::Provisional,
            &first_cbor,
        )
        .unwrap();
        assert!(
            db::record_nullifier(&pool, &key_id, &other_nullifier, &placeholder)
                .await
                .unwrap()
        );
        for planted in [row.clone(), first_cbor.clone()] {
            client
                .execute(
                    "UPDATE nullifier SET refund_token = $3 \
                     WHERE issuer_key_id = $1 AND value = $2",
                    &[&key_id, &other_nullifier, &planted],
                )
                .await
                .unwrap();
            match recover(other.clone(), ck.clone()).await {
                Err(ServerError::NotFound { .. }) => {}
                Err(e) => panic!("expected 404, got {e:?}"),
                Ok(_) => panic!("a token planted on another row was returned"),
            }
        }
    }

    /// **A shutdown writes the final refunds it can, records nothing new,
    /// and leaves the rest to recovery**, against Postgres. Two paid
    /// requests are being settled by their own tasks when the drain starts:
    /// one settles once the drain ends what is left, and its final refund is
    /// stored before the drain returns; the other cannot settle before the
    /// drain gives up, and its row keeps its provisional refund. A spend
    /// presented once the drain has started is refused, its nullifier
    /// unrecorded. In the next process (a state of its own, serving
    /// nothing), recovery answers the first with its final refund and
    /// declares the second's provisional one final, as after a crash; the
    /// second's settlement, writing late, then changes nothing, and asked
    /// again recovery gives the same answer.
    ///
    /// `DATABASE_URL` and `CREDENTIAL_MASTER_KEY` as `just test-integration`
    /// sets them.
    #[test]
    #[ignore]
    fn a_shutdown_settles_what_it_can_and_recovery_the_rest() {
        std::thread::Builder::new()
            .stack_size(64 << 20)
            .spawn(|| {
                tokio::runtime::Builder::new_current_thread()
                    .enable_all()
                    .build()
                    .unwrap()
                    .block_on(a_shutdown_settles_what_it_can())
            })
            .unwrap()
            .join()
            .unwrap();
    }

    async fn a_shutdown_settles_what_it_can() {
        use crate::auth::ActSpend;
        use crate::backend::Catalog;
        use crate::settlement::{record_inputs, settle_inputs};

        let _ = rustls::crypto::CryptoProvider::install_default(eidola_tls::provider());
        let pool = eidola_postgres::create_pool(
            &std::env::var("DATABASE_URL").expect("DATABASE_URL must be set"),
            None,
            eidola_postgres::test_support::ssl_cert().as_deref(),
            eidola_common::env::DEFAULT_DATABASE_POOL_SIZE,
        )
        .unwrap();
        let master_key: [u8; 32] =
            hex::decode(std::env::var("CREDENTIAL_MASTER_KEY").unwrap_or_else(|_| "00".repeat(32)))
                .unwrap()
                .try_into()
                .unwrap();
        let cache: KeyCache = Arc::new(RwLock::new(HashMap::new()));
        let key_hash = ensure_keys(&cache, &master_key, &pool).await.unwrap();
        let key_id = hex::encode(key_hash);
        let process = || {
            AppState::new(
                Catalog::new(None).unwrap(),
                None,
                pool.clone(),
                master_key,
                cache.clone(),
                None,
                None,
            )
        };
        let state = process();
        let ck = client_key(7);

        // A spend of `share` from a credential of 1,000, with its
        // provisional refund.
        let spend = async |share: u128| {
            let cache = cache.read().await;
            let key = cache.get(&key_hash).unwrap();
            let pre = PreIssuance::random(OsRng);
            let request = pre.request(params(), OsRng);
            let response = key
                .secret_key
                .issue::<ACT_L>(
                    params(),
                    &request,
                    credit_to_scalar::<ACT_L>(1000).unwrap(),
                    key.request_context_scalar,
                    OsRng,
                )
                .unwrap();
            let (proof, _) = pre
                .to_credit_token::<ACT_L>(params(), key.secret_key.public(), &request, &response)
                .unwrap()
                .prove_spend::<ACT_L>(params(), credit_to_scalar::<ACT_L>(share).unwrap(), OsRng)
                .unwrap();
            let act = ActSpend {
                challenge_digest: compute_challenge_digest(),
                issuer_key_hash: key_hash,
                spend_proof: proof,
                refund_key: ck.clone(),
            };
            let provisional = verify_presented_spend(key, &act).unwrap();
            (act, provisional)
        };
        let recover = async |state: &AppState, act: &ActSpend| {
            let Json(r) = recover_presented_refund(state, act).await.unwrap();
            (r.refunds[0].refund.clone(), r.provisional)
        };

        // Two requests recorded and being served, each settled by a task of
        // its own: the first once the drain ends it, the second only once
        // let go, after the drain.
        let (settles, settles_provisional) = spend(300).await;
        let (stays, stays_provisional) = spend(300).await;
        let (refused, refused_provisional) = spend(300).await;
        let stays_provisional_cbor = stays_provisional.cbor.clone();
        let record = async |act: &ActSpend, provisional: SignedRefund| {
            record_inputs(
                state.clone(),
                vec![VerifiedSpend {
                    act: act.clone(),
                    share: 300,
                    provisional,
                }],
            )
            .await
        };
        let settling = record(&settles, settles_provisional).await.unwrap();
        let settled = tokio::spawn({
            let state = state.clone();
            async move {
                state.live_spends.ending().await;
                settle_inputs(&state, &settling, 100).await
            }
        });
        let staying = record(&stays, stays_provisional).await.unwrap();
        let (let_go, held) = tokio::sync::oneshot::channel::<()>();
        let late = tokio::spawn({
            let state = state.clone();
            async move {
                let _ = held.await;
                settle_inputs(&state, &staying, 100).await
            }
        });

        let now = tokio::time::Instant::now();
        let drain = tokio::spawn({
            let live = state.live_spends.clone();
            async move {
                live.drain(
                    now + Duration::from_millis(200),
                    now + Duration::from_secs(2),
                )
                .await
            }
        });
        tokio::task::yield_now().await;
        match record(&refused, refused_provisional).await {
            Err(ServerError::ServiceUnavailable(_)) => {}
            Err(e) => panic!("expected 503, got {e:?}"),
            Ok(_) => panic!("a draining process recorded a spend"),
        }
        assert!(
            db::get_refund_token(&pool, &key_id, &refused.spend_proof.nullifier().to_bytes())
                .await
                .unwrap()
                .is_none(),
            "a refused spend's nullifier is not recorded"
        );
        assert_eq!(drain.await.unwrap(), 1, "one request was left unsettled");
        let settled = settled.await.unwrap();
        assert_eq!(settled.len(), 1);

        // In this process, the unsettled one is still served: provisional.
        let (_, provisional) = recover(&state, &stays).await;
        assert!(provisional, "served by this process, so still provisional");

        // The next process.
        let next = process();
        let (refund, provisional) = recover(&next, &settles).await;
        assert!(!provisional, "settled before the exit");
        assert_eq!(refund, settled[0].refund, "its final refund was stored");
        let (declared, provisional) = recover(&next, &stays).await;
        assert!(
            !provisional,
            "nothing serves it, so its provisional refund is final"
        );
        assert_eq!(
            URL_SAFE_NO_PAD.decode(&declared).unwrap(),
            stays_provisional_cbor
        );
        let _ = let_go.send(());
        let in_band = late.await.unwrap();
        assert_ne!(
            in_band[0].refund, declared,
            "the late settlement signed another refund"
        );
        assert_eq!(
            recover(&next, &stays).await,
            (declared, false),
            "and stored none of it"
        );
    }

    /// **A spend whose database work stalls ends within the time limits, and
    /// takes the path of any database error**, against Postgres: recording
    /// it, held by a lock past the statement limit or by a database that has
    /// stopped answering past the checkout limit, fails with nothing
    /// recorded and the spend no longer served, and its recovery is then the
    /// share less the request fee; and settling one whose final refund's
    /// write is held past the statement limit still answers with that refund.
    ///
    /// `DATABASE_URL` and `CREDENTIAL_MASTER_KEY` as `just test-integration`
    /// sets them. It locks the nullifier table for a moment, so run it with
    /// `--test-threads=1` beside the other database tests.
    #[test]
    #[ignore]
    fn a_stalled_spend_ends_within_the_limits_and_recovery_settles_it() {
        std::thread::Builder::new()
            .stack_size(64 << 20)
            .spawn(|| {
                tokio::runtime::Builder::new_current_thread()
                    .enable_all()
                    .build()
                    .unwrap()
                    .block_on(a_stalled_spend_ends_within_the_limits())
            })
            .unwrap()
            .join()
            .unwrap();
    }

    async fn a_stalled_spend_ends_within_the_limits() {
        use crate::auth::ActSpend;
        use crate::backend::Catalog;
        use crate::settlement::{record_inputs, settle_inputs};
        use anonymous_credits::p384::PreRefund;
        use eidola_common::pricing::REQUEST_FEE_CREDITS;
        use eidola_postgres::{CHECKOUT_TIMEOUT, STATEMENT_TIMEOUT};

        let _ = rustls::crypto::CryptoProvider::install_default(eidola_tls::provider());
        let url = std::env::var("DATABASE_URL").expect("DATABASE_URL must be set");
        let proxy = eidola_postgres::test_support::HoldingProxy::start(&url).await;
        let pool = eidola_postgres::create_pool(
            &proxy.url(),
            None,
            eidola_postgres::test_support::ssl_cert().as_deref(),
            eidola_common::env::DEFAULT_DATABASE_POOL_SIZE,
        )
        .unwrap();
        // Direct, past the proxy, for the locks that stall the gateway.
        let direct = eidola_postgres::create_pool(
            &url,
            None,
            eidola_postgres::test_support::ssl_cert().as_deref(),
            eidola_common::env::DEFAULT_DATABASE_POOL_SIZE,
        )
        .unwrap();
        let master_key: [u8; 32] =
            hex::decode(std::env::var("CREDENTIAL_MASTER_KEY").unwrap_or_else(|_| "00".repeat(32)))
                .unwrap()
                .try_into()
                .unwrap();
        let cache: KeyCache = Arc::new(RwLock::new(HashMap::new()));
        let key_hash = ensure_keys(&cache, &master_key, &pool).await.unwrap();
        let key_id = hex::encode(key_hash);
        let state = AppState::new(
            Catalog::new(None).unwrap(),
            None,
            pool.clone(),
            master_key,
            cache.clone(),
            None,
            None,
        );
        let ck = client_key(7);
        let margin = Duration::from_secs(3);

        // A spend of 3,000 from a credential of 10,000, with its provisional
        // refund and what completes the credential from a refund.
        let spend = async || {
            let cache = cache.read().await;
            let key = cache.get(&key_hash).unwrap();
            let pre = PreIssuance::random(OsRng);
            let request = pre.request(params(), OsRng);
            let response = key
                .secret_key
                .issue::<ACT_L>(
                    params(),
                    &request,
                    credit_to_scalar::<ACT_L>(10_000).unwrap(),
                    key.request_context_scalar,
                    OsRng,
                )
                .unwrap();
            let (proof, pre_refund) = pre
                .to_credit_token::<ACT_L>(params(), key.secret_key.public(), &request, &response)
                .unwrap()
                .prove_spend::<ACT_L>(params(), credit_to_scalar::<ACT_L>(3_000).unwrap(), OsRng)
                .unwrap();
            let act = ActSpend {
                challenge_digest: compute_challenge_digest(),
                issuer_key_hash: key_hash,
                spend_proof: proof,
                refund_key: ck.clone(),
            };
            let provisional = verify_presented_spend(key, &act).unwrap();
            (act, provisional, pre_refund)
        };
        let record = async |act: &ActSpend, provisional: SignedRefund, limit: Duration| {
            tokio::time::timeout(
                limit,
                record_inputs(
                    state.clone(),
                    vec![VerifiedSpend {
                        act: act.clone(),
                        share: 3_000,
                        provisional,
                    }],
                ),
            )
            .await
            .expect("recording waited past its limit")
        };
        let credits = async |act: &ActSpend, pre_refund: &PreRefund, refund: &str| {
            let refund = Refund::from_cbor(&URL_SAFE_NO_PAD.decode(refund).unwrap()).unwrap();
            let cache = cache.read().await;
            let key = cache.get(&key_hash).unwrap();
            let next = pre_refund
                .to_credit_token(params(), &act.spend_proof, &refund, key.secret_key.public())
                .unwrap();
            scalar_to_credit::<ACT_L>(&next.credits()).unwrap()
        };
        // A spend whose recording failed: nothing recorded, nothing served,
        // and recovery records it as a refused request.
        let recovered_as_refused = async |act: &ActSpend, pre_refund: &PreRefund| {
            let nullifier = act.spend_proof.nullifier().to_bytes();
            assert!(!state.live_spends.is_live(&key_id, &nullifier));
            assert!(
                db::get_refund_token(&pool, &key_id, &nullifier)
                    .await
                    .unwrap()
                    .is_none(),
                "a failed recording recorded the nullifier"
            );
            let Json(r) = recover_presented_refund(&state, act).await.unwrap();
            assert!(!r.provisional);
            assert_eq!(
                credits(act, pre_refund, &r.refunds[0].refund).await,
                10_000 - REQUEST_FEE_CREDITS as u128
            );
        };

        // The nullifier table locked past the statement limit: the server
        // cancels the insert.
        let (act, provisional, pre_refund) = spend().await;
        let mut locker = direct.get().await.unwrap();
        let lock = locker.transaction().await.unwrap();
        lock.batch_execute("LOCK TABLE nullifier IN EXCLUSIVE MODE")
            .await
            .unwrap();
        match record(&act, provisional, STATEMENT_TIMEOUT + margin).await {
            Err(ServerError::Internal(_)) => {}
            Err(e) => panic!("expected a database error, got {e:?}"),
            Ok(_) => panic!("recorded under a lock"),
        }
        lock.rollback().await.unwrap();
        recovered_as_refused(&act, &pre_refund).await;

        // A recorded spend whose row is locked past the statement limit when
        // it settles: the final refund is not stored, and is answered.
        let (act, provisional, pre_refund) = spend().await;
        let inputs = record(&act, provisional, margin).await.unwrap();
        let lock = locker.transaction().await.unwrap();
        lock.execute(
            "SELECT 1 FROM nullifier WHERE issuer_key_id = $1 AND value = $2 FOR UPDATE",
            &[&key_id, &act.spend_proof.nullifier().to_bytes().as_slice()],
        )
        .await
        .unwrap();
        let refunds = tokio::time::timeout(
            STATEMENT_TIMEOUT + margin,
            settle_inputs(&state, &inputs, 1_500),
        )
        .await
        .expect("settlement waited past the statement limit");
        lock.rollback().await.unwrap();
        assert_eq!(refunds.len(), 1);
        assert_eq!(
            credits(&act, &pre_refund, &refunds[0].refund).await,
            10_000 - 1_500
        );
        drop(inputs);

        // A database that has stopped answering: recording fails at the
        // checkout limit, and its read-back at the same limit again.
        let (act, provisional, pre_refund) = spend().await;
        proxy.hold(true);
        match record(&act, provisional, 2 * CHECKOUT_TIMEOUT + margin).await {
            Err(ServerError::Internal(_)) => {}
            Err(e) => panic!("expected a database error, got {e:?}"),
            Ok(_) => panic!("recorded through a held database"),
        }
        proxy.hold(false);
        recovered_as_refused(&act, &pre_refund).await;
    }

    /// **Recovery refuses a share of zero before it verifies or reads
    /// anything**, as the chat spend does: a valid proof of a zero charge,
    /// under a key that accepts spends, is answered 400 without reaching the
    /// verifier or the database (unreachable here, so reaching it would answer
    /// otherwise), and so records nothing. A share of one goes on to both.
    #[test]
    fn recovery_refuses_a_zero_share_before_verifying_or_recording() {
        std::thread::Builder::new()
            .stack_size(64 << 20)
            .spawn(|| {
                tokio::runtime::Builder::new_current_thread()
                    .enable_all()
                    .build()
                    .unwrap()
                    .block_on(recovery_refuses_a_zero_share())
            })
            .unwrap()
            .join()
            .unwrap();
    }

    async fn recovery_refuses_a_zero_share() {
        let mut keys = Cache::new();
        let hash = add_key(&mut keys, SystemTime::now() + DAY);
        let (zero, _) = spend(&keys[&hash], 100, 0);
        let (one, _) = spend(&keys[&hash], 100, 1);
        let state = unreachable_state(keys);

        match recover_presented_refund(&state, &zero).await {
            Err(ServerError::BadRequest { message }) => {
                assert!(message.contains("at least one credit"), "{message}")
            }
            Err(e) => panic!("expected 400, got {e:?}"),
            Ok(_) => panic!("a zero share was recovered"),
        }
        assert_eq!(verification_count::of(&zero.spend_proof), 0);

        match recover_presented_refund(&state, &one).await {
            Err(ServerError::BadRequest { .. } | ServerError::Unauthorized { .. }) => {
                panic!("a share of one was refused before the database")
            }
            Err(_) => {}
            Ok(_) => panic!("an unreachable database answered"),
        }
        assert_eq!(verification_count::of(&one.spend_proof), 1);
    }

    /// Refund recovery verifies the presented proof before it reads or writes
    /// anything about its nullifier. The database here is unreachable, so a
    /// request that got as far as the nullifier row would fail with a pool
    /// error rather than the refusal asserted; a valid proof getting that pool
    /// error is what shows the database is where the check sits in front of.
    #[test]
    fn recovery_refuses_an_unverified_proof_before_the_database() {
        // `Params` is large, and this holds several: an unoptimized test's
        // default stack is too small.
        std::thread::Builder::new()
            .stack_size(64 << 20)
            .spawn(|| {
                tokio::runtime::Builder::new_current_thread()
                    .enable_all()
                    .build()
                    .unwrap()
                    .block_on(recovery_refuses_an_unverified_proof())
            })
            .unwrap()
            .join()
            .unwrap();
    }

    async fn recovery_refuses_an_unverified_proof() {
        let pool = eidola_postgres::create_pool(
            "postgres://nobody@127.0.0.1:1/none?sslmode=verify-full",
            None,
            None,
            eidola_common::env::DEFAULT_DATABASE_POOL_SIZE,
        )
        .unwrap();
        let mut keys = Cache::new();
        let hash = add_key(&mut keys, SystemTime::now() + DAY);
        let (valid, _) = spend(&keys[&hash], 100, 10);

        // A credential from another secret key, issued with this key's own
        // request context: its proof passes the context check and fails only
        // the cryptographic verification.
        let forged = {
            let mut other = Cache::new();
            let other_hash = add_key(&mut other, SystemTime::now() + DAY);
            let other_key = Arc::get_mut(other.get_mut(&other_hash).unwrap()).unwrap();
            other_key.request_context_scalar = keys[&hash].request_context_scalar;
            let (mut act, _) = spend(other_key, 100, 10);
            act.issuer_key_hash = hash;
            act
        };
        // A proof under another key's context, presented under this key.
        let wrong_context = {
            let mut other = Cache::new();
            let other_hash = add_key(&mut other, SystemTime::now() + DAY);
            let (mut act, _) = spend(&other[&other_hash], 100, 10);
            act.issuer_key_hash = hash;
            act
        };

        let cache: KeyCache = Arc::new(RwLock::new(keys));
        let state = AppState::new(
            crate::backend::Catalog::new(None).unwrap(),
            None,
            pool,
            [0u8; 32],
            cache,
            None,
            None,
        );
        let recover = |act: crate::auth::ActSpend| {
            let state = state.clone();
            async move { recover_presented_refund(&state, &act).await }
        };

        // The forged proof reaches the verifier once; a proof under another
        // context is refused before it.
        for (name, act, verified) in [("forged", forged, 1), ("wrong context", wrong_context, 0)] {
            let proof = act.spend_proof.clone();
            match recover(act).await {
                Err(ServerError::Unauthorized { .. }) => {}
                Err(e) => panic!("{name}: reached the database before verifying: {e}"),
                Ok(_) => panic!("{name}: an unverified proof was answered"),
            }
            assert_eq!(verification_count::of(&proof), verified, "{name}");
        }
        let proof = valid.spend_proof.clone();
        match recover(valid).await {
            Err(ServerError::Unauthorized { .. }) => {
                panic!("a valid proof was refused")
            }
            Err(_) => {}
            Ok(_) => panic!("an unreachable database answered"),
        }
        assert_eq!(verification_count::of(&proof), 1);
    }

    /// **Unpaid proofs cannot starve the async workers.** With one worker
    /// thread and one verification thread, a burst of proofs that pass every
    /// cheap check and fail only verification, through recovery and the chat
    /// spend alike, is verified a bounded number at a time and the rest
    /// refused at once (503), while a task on the worker keeps its schedule:
    /// it is never held up for as long as one verification takes, which is
    /// what it would wait were a proof verified on the worker.
    #[test]
    fn unpaid_proofs_are_bounded_and_do_not_starve_the_workers() {
        std::thread::Builder::new()
            .stack_size(64 << 20)
            .spawn(|| {
                tokio::runtime::Builder::new_multi_thread()
                    .worker_threads(1)
                    .enable_all()
                    .build()
                    .unwrap()
                    .block_on(unpaid_proofs_under_load())
            })
            .unwrap()
            .join()
            .unwrap();
    }

    async fn unpaid_proofs_under_load() {
        use std::sync::atomic::{AtomicBool, Ordering};
        use std::time::Instant;

        let mut keys = Cache::new();
        let hash = add_key(&mut keys, SystemTime::now() + DAY);
        let forged = {
            let mut other = Cache::new();
            let other_hash = add_key(&mut other, SystemTime::now() + DAY);
            let other_key = Arc::get_mut(other.get_mut(&other_hash).unwrap()).unwrap();
            other_key.request_context_scalar = keys[&hash].request_context_scalar;
            let (mut act, _) = spend(other_key, 100, 10);
            act.issuer_key_hash = hash;
            act
        };
        // How long one verification holds the thread it runs on.
        let one = {
            let at = Instant::now();
            assert!(verify_presented_spend(&keys[&hash], &forged).is_err());
            at.elapsed()
        };
        let state = unreachable_state(keys).with_proof_verifier(
            crate::verification::ProofVerifier::new(std::num::NonZeroUsize::MIN),
        );

        let done = Arc::new(AtomicBool::new(false));
        let tick = Duration::from_millis(2);
        let ticker = tokio::spawn({
            let done = done.clone();
            async move {
                let mut worst = Duration::ZERO;
                let mut last = Instant::now();
                while !done.load(Ordering::Relaxed) {
                    tokio::time::sleep(tick).await;
                    let now = Instant::now();
                    worst = worst.max(now.saturating_duration_since(last + tick));
                    last = now;
                }
                worst
            }
        });

        let burst = 4 * (1 + crate::verification::QUEUED_PER_THREAD);
        let answers: Vec<_> = (0..burst)
            .map(|i| {
                let state = state.clone();
                let act = forged.clone();
                tokio::spawn(async move {
                    if i % 2 == 0 {
                        recover_presented_refund(&state, &act).await.map(|_| ())
                    } else {
                        crate::settlement::check_presented_spends(&state, vec![act.clone()])
                            .await
                            .map(|_| ())
                    }
                })
            })
            .collect();
        let (mut verified, mut refused) = (0, 0);
        for answer in answers {
            match answer.await.unwrap() {
                Err(ServerError::Unauthorized { .. }) => verified += 1,
                Err(ServerError::Overloaded(_)) => refused += 1,
                Err(e) => panic!("unexpected refusal: {e:?}"),
                Ok(()) => panic!("a forged proof was accepted"),
            }
        }
        done.store(true, Ordering::Relaxed);
        let worst = ticker.await.unwrap();

        assert!(
            worst < one,
            "a task on the worker waited {worst:?}; one verification takes {one:?}"
        );
        assert!(verified >= 1, "nothing was verified");
        assert!(refused >= 1, "nothing was refused under load");
        // The burst's verifications, and the one timed above.
        assert_eq!(verification_count::of(&forged.spend_proof), verified + 1);
    }

    /// **The gateway calls the ACT verifier in one place.** The crate's only
    /// verifier is `PrivateKey::refund`, so every call to it, outside tests,
    /// must be `verify_and_refund`'s: that is what makes the
    /// `verification_count` seam count every verification of a spend proof.
    #[test]
    fn the_verifier_is_called_only_through_its_counting_seam() {
        fn sources(dir: &std::path::Path, out: &mut Vec<(String, String)>) {
            for entry in std::fs::read_dir(dir).unwrap() {
                let path = entry.unwrap().path();
                if path.is_dir() {
                    sources(&path, out);
                } else if path.extension().is_some_and(|e| e == "rs") {
                    let text = std::fs::read_to_string(&path).unwrap();
                    out.push((path.display().to_string(), text));
                }
            }
        }
        let mut files = Vec::new();
        sources(
            &std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src"),
            &mut files,
        );
        assert!(files.len() > 10, "the scan reads the crate's sources");
        let mut calls = Vec::new();
        for (path, text) in &files {
            let shipped = text
                .find("\n#[cfg(test)]\npub(crate) mod tests")
                .map_or(text.as_str(), |end| &text[..end]);
            for pattern in [".refund(", ".refund::<", "::refund(", "::refund::<"] {
                for (at, _) in shipped.match_indices(pattern) {
                    calls.push((path.clone(), at));
                }
            }
        }
        assert_eq!(calls.len(), 1, "{calls:?}");
        let (path, at) = &calls[0];
        assert!(path.ends_with("credentials.rs"), "{path}");
        let source = include_str!("credentials.rs");
        let seam = source.find("fn verify_and_refund(").unwrap();
        let seam_end = seam + source[seam..].find("\n}\n").unwrap();
        assert!(
            (seam..seam_end).contains(at),
            "the call is verify_and_refund's"
        );
        assert!(source[seam..seam_end].contains("verification_count::record("));
    }

    /// **A chat spend's proof is verified at pre-flight and once more when
    /// its refund is signed, and no more**, whether the refund is signed for
    /// the spend itself or for a clone of it (the one moved into the stream's
    /// task). Two is the floor the crate allows: it verifies only while
    /// signing a refund for a fixed amount, and a chat spend's amount is not
    /// known at pre-flight (`verify_and_refund`). Against an unreachable
    /// database: the key is cached, and storing the refund is best-effort.
    #[test]
    fn a_chat_spend_is_verified_at_preflight_and_once_to_sign_its_refund() {
        std::thread::Builder::new()
            .stack_size(64 << 20)
            .spawn(|| {
                tokio::runtime::Builder::new_current_thread()
                    .enable_all()
                    .build()
                    .unwrap()
                    .block_on(a_chat_spend_is_verified_twice())
            })
            .unwrap()
            .join()
            .unwrap();
    }

    async fn a_chat_spend_is_verified_twice() {
        let pool = eidola_postgres::create_pool(
            "postgres://nobody@127.0.0.1:1/none?sslmode=verify-full",
            None,
            None,
            eidola_common::env::DEFAULT_DATABASE_POOL_SIZE,
        )
        .unwrap();
        let mut keys = Cache::new();
        let hash = add_key(&mut keys, SystemTime::now() + DAY);
        let (own, _) = spend(&keys[&hash], 100, 10);
        let (streaming, _) = spend(&keys[&hash], 100, 10);
        let state = AppState::new(
            crate::backend::Catalog::new(None).unwrap(),
            None,
            pool,
            [0u8; 32],
            Arc::new(RwLock::new(keys)),
            None,
            None,
        );

        let recorded = |act: &crate::auth::ActSpend| {
            RecordedSpend::unrecorded(&state.live_spends, act.clone(), 10)
        };
        crate::settlement::check_presented_spends(&state, vec![own.clone()])
            .await
            .unwrap();
        assert_eq!(verification_count::of(&own.spend_proof), 1);
        crate::settlement::issue_refund_async(&state, &recorded(&own), 4)
            .await
            .unwrap();
        assert_eq!(verification_count::of(&own.spend_proof), 2);

        crate::settlement::check_presented_spends(&state, vec![streaming.clone()])
            .await
            .unwrap();
        let spent = recorded(&streaming).clone();
        crate::settlement::issue_refund_async(&state, &spent, 4)
            .await
            .unwrap();
        assert_eq!(verification_count::of(&streaming.spend_proof), 2);
    }

    /// Recovery's one verification signs the refund it returns: the refund
    /// verifies for the client and returns the share less the request fee,
    /// or nothing of a share smaller than the fee.
    #[test]
    fn the_refused_refund_signed_by_verification_completes_the_credential() {
        let mut keys = Cache::new();
        let hash = add_key(&mut keys, SystemTime::now() + DAY);
        let key = &keys[&hash];
        let fee = eidola_common::pricing::REQUEST_FEE_CREDITS as u128;
        for (credits, share, after) in [
            (10_000, 3_000, 10_000 - fee),
            (10_000, fee, 10_000 - fee),
            (100, 30, 70),
        ] {
            let (act, pre_refund) = spend(key, credits, share);
            let signed = verify_and_sign_refused_refund(key, &act, share).unwrap();
            assert_eq!(verification_count::of(&act.spend_proof), 1);
            assert_eq!(signed.issuer_key_id, hex::encode(hash));
            let refund = anonymous_credits::p384::Refund::from_cbor(&signed.cbor).unwrap();
            let next = pre_refund
                .to_credit_token(params(), &act.spend_proof, &refund, key.secret_key.public())
                .unwrap();
            assert_eq!(
                scalar_to_credit::<ACT_L>(&next.credits()).unwrap(),
                after,
                "a share of {share}"
            );
        }
    }

    /// Keys land on the calendar however often the gateway restarts, one per
    /// epoch, and a row whose windows the database edits stops being a key
    /// until it is put back. Needs `DATABASE_URL` with `schema.sql` applied;
    /// run with `--test-threads=1` beside the other database tests, since it
    /// edits the current key's row for a moment.
    #[tokio::test]
    #[ignore]
    async fn keys_stay_on_the_calendar_across_restarts_and_an_edited_row_is_refused() {
        let url = std::env::var("DATABASE_URL").expect("DATABASE_URL must be set");
        let pool = eidola_postgres::create_pool(
            &url,
            None,
            eidola_postgres::test_support::ssl_cert().as_deref(),
            eidola_common::env::DEFAULT_DATABASE_POOL_SIZE,
        )
        .unwrap();
        let master_key: [u8; 32] =
            hex::decode(std::env::var("CREDENTIAL_MASTER_KEY").unwrap_or_else(|_| "00".repeat(32)))
                .unwrap()
                .try_into()
                .unwrap();
        let n = current_epoch();

        // Every restart (a fresh cache) finds the same current key and mints
        // nothing new.
        let first = ensure_keys(&KeyCache::default(), &master_key, &pool)
            .await
            .unwrap();
        for _ in 0..3 {
            let restarted = ensure_keys(&KeyCache::default(), &master_key, &pool)
                .await
                .unwrap();
            assert_eq!(restarted, first, "a restart moved the current key");
        }
        let client = pool.get().await.unwrap();
        for epoch in [n, n + 1] {
            let (from, until, accept) = epoch_instants(epoch).unwrap();
            let rows = client
                .query(
                    "SELECT issue_until, accept_until FROM issuer_key WHERE issue_from = $1",
                    &[&from],
                )
                .await
                .unwrap();
            assert_eq!(rows.len(), 1, "epoch {epoch} has exactly one key");
            assert_eq!(rows[0].get::<_, SystemTime>(0), until);
            assert_eq!(rows[0].get::<_, SystemTime>(1), accept);
        }

        // Stretch the current key's acceptance in the database: a gateway
        // loading it refuses it, for issuance and for spends.
        let id = hex::encode(first);
        let stretch = |sign: &'static str| {
            let pool = pool.clone();
            let id = id.clone();
            async move {
                pool.get()
                    .await
                    .unwrap()
                    .execute(
                        &format!(
                            "UPDATE issuer_key SET accept_until = accept_until {sign} \
                             interval '7 days' WHERE id = $1"
                        ),
                        &[&id],
                    )
                    .await
                    .unwrap()
            }
        };
        assert_eq!(stretch("+").await, 1);
        let cache = KeyCache::default();
        let issuing = ensure_keys(&cache, &master_key, &pool).await;
        let spending = load_key(&cache, &master_key, &pool, &first, KeyUse::Spend).await;
        assert_eq!(stretch("-").await, 1);
        assert!(
            issuing.is_err(),
            "issued under a key whose window was edited"
        );
        assert!(
            spending.is_err(),
            "accepted a spend under a key whose window was edited"
        );
        assert!(!cache.read().await.contains_key(&first));

        // Put back, it authenticates again.
        assert_eq!(
            ensure_keys(&KeyCache::default(), &master_key, &pool)
                .await
                .unwrap(),
            first
        );
    }

    // --- Issuance relayed with an authorization ---

    use eidola_common::issuance_authorization::{
        AuthorizationKey, AuthorizationKeys, MAX_ISSUANCE_REQUEST_LEN, issuance_request_digest,
    };

    /// A gateway state holding `keys` that accepts authorizations made under
    /// `accepted`, whose database is unreachable: issuance under a cached
    /// key must not need it.
    fn issuing_state(keys: Cache, accepted: Option<&AuthorizationKey>) -> AppState {
        let pool = eidola_postgres::create_pool(
            "postgres://nobody@127.0.0.1:1/none?sslmode=verify-full",
            None,
            None,
            eidola_common::env::DEFAULT_DATABASE_POOL_SIZE,
        )
        .unwrap();
        AppState::new(
            crate::backend::Catalog::new(None).unwrap(),
            None,
            pool,
            [0u8; 32],
            Arc::new(RwLock::new(keys)),
            None,
            accepted.map(|key| AuthorizationKeys::from(key.clone())),
        )
    }

    /// A client's blinded request, and its encoded CBOR.
    fn blinded_request() -> (PreIssuance, IssuanceRequest, Vec<u8>) {
        let pre = PreIssuance::random(OsRng);
        let request = pre.request(params(), OsRng);
        let cbor = request.to_cbor().unwrap();
        (pre, request, cbor)
    }

    /// What the account service returns for `cbor`: `authorization_key`'s authorization
    /// of `credits` under `key_hash`.
    fn authorize(
        authorization_key: &AuthorizationKey,
        key_hash: [u8; 32],
        credits: i64,
        cbor: &[u8],
    ) -> String {
        let digest = issuance_request_digest(cbor, credits, &hex::encode(key_hash));
        authorization_key
            .authorize(key_hash, credits, digest)
            .unwrap()
            .encode()
    }

    /// Run `test` on a thread whose stack holds the issuer key's `Params`.
    fn run_on_large_stack<F, Fut>(test: F)
    where
        F: FnOnce() -> Fut + Send + 'static,
        Fut: std::future::Future<Output = ()>,
    {
        std::thread::Builder::new()
            .stack_size(64 << 20)
            .spawn(|| {
                tokio::runtime::Builder::new_current_thread()
                    .enable_all()
                    .build()
                    .unwrap()
                    .block_on(test())
            })
            .unwrap()
            .join()
            .unwrap();
    }

    fn relay(cbor: &[u8], authorization: String) -> IssueCredentialsRequest {
        IssueCredentialsRequest {
            issuance_request: URL_SAFE_NO_PAD.encode(cbor),
            authorization,
        }
    }

    async fn relayed(
        state: &AppState,
        request: IssueCredentialsRequest,
    ) -> (Result<IssueCredentialsResponse, ServerError>, &'static str) {
        let mut outcome = "invalid";
        let result = issue(state, request, &mut outcome).await.map(|Json(r)| r);
        (result, outcome)
    }

    #[test]
    fn an_authorized_request_completes_to_the_credential_the_client_asked_for() {
        run_on_large_stack(|| async {
            let authorization_key = AuthorizationKey::from_bytes([7; 32]);
            let mut keys = Cache::new();
            let key_hash = add_key(&mut keys, SystemTime::now() + DAY);
            let (pre, request, cbor) = blinded_request();
            let params = params();
            let public = PublicKey::from_cbor(&keys[&key_hash].public_key).unwrap();
            let state = issuing_state(keys, Some(&authorization_key));

            let (result, outcome) = relayed(
                &state,
                relay(&cbor, authorize(&authorization_key, key_hash, 250, &cbor)),
            )
            .await;
            let response = result.unwrap();
            assert_eq!(outcome, "issued");
            assert_eq!(response.issuer_key_id, hex::encode(key_hash));
            assert_eq!(response.credits, 250);

            let issuance = anonymous_credits::p384::IssuanceResponse::from_cbor(
                &URL_SAFE_NO_PAD.decode(&response.issuance_response).unwrap(),
            )
            .unwrap();
            let token = pre
                .to_credit_token::<ACT_L>(params, &public, &request, &issuance)
                .expect("the client verifies the issuer's signature");
            assert_eq!(scalar_to_credit::<ACT_L>(&token.credits()).unwrap(), 250);
        });
    }

    #[test]
    fn a_replayed_authorization_yields_a_credential_with_the_same_nullifier() {
        run_on_large_stack(|| async {
            let authorization_key = AuthorizationKey::from_bytes([7; 32]);
            let mut keys = Cache::new();
            let key_hash = add_key(&mut keys, SystemTime::now() + DAY);
            let (pre, request, cbor) = blinded_request();
            let params = params();
            let public = PublicKey::from_cbor(&keys[&key_hash].public_key).unwrap();
            let state = issuing_state(keys, Some(&authorization_key));
            let authorization = authorize(&authorization_key, key_hash, 100, &cbor);

            let mut nullifiers = Vec::new();
            for _ in 0..2 {
                let (result, _) = relayed(&state, relay(&cbor, authorization.clone())).await;
                let issuance = anonymous_credits::p384::IssuanceResponse::from_cbor(
                    &URL_SAFE_NO_PAD
                        .decode(result.unwrap().issuance_response)
                        .unwrap(),
                )
                .unwrap();
                let token = pre
                    .to_credit_token::<ACT_L>(params, &public, &request, &issuance)
                    .unwrap();
                nullifiers.push(token.nullifier());
            }
            // The commitment fixes the nullifier: the second credential spends
            // only if the first never did, so a replay adds no value.
            assert_eq!(nullifiers[0], nullifiers[1]);
        });
    }

    #[test]
    fn an_authorization_for_another_request_is_refused() {
        run_on_large_stack(|| async {
            let authorization_key = AuthorizationKey::from_bytes([7; 32]);
            let mut keys = Cache::new();
            let key_hash = add_key(&mut keys, SystemTime::now() + DAY);
            let (_, _, paid_for) = blinded_request();
            let (_, _, presented) = blinded_request();
            let state = issuing_state(keys, Some(&authorization_key));

            let (result, outcome) = relayed(
                &state,
                relay(
                    &presented,
                    authorize(&authorization_key, key_hash, 100, &paid_for),
                ),
            )
            .await;
            assert!(matches!(result, Err(ServerError::Unauthorized { .. })));
            assert_eq!(outcome, "unauthorized");
        });
    }

    #[test]
    fn an_authorization_under_an_unknown_key_is_refused() {
        run_on_large_stack(|| async {
            let accepted_key = AuthorizationKey::from_bytes([7; 32]);
            let unknown_key = AuthorizationKey::from_bytes([8; 32]);
            let mut keys = Cache::new();
            let key_hash = add_key(&mut keys, SystemTime::now() + DAY);
            let (_, _, cbor) = blinded_request();
            let state = issuing_state(keys, Some(&accepted_key));

            let (result, outcome) = relayed(
                &state,
                relay(&cbor, authorize(&unknown_key, key_hash, 100, &cbor)),
            )
            .await;
            assert!(matches!(result, Err(ServerError::Unauthorized { .. })));
            assert_eq!(outcome, "unauthorized");
        });
    }

    #[test]
    fn a_key_that_no_longer_accepts_spends_issues_nothing() {
        run_on_large_stack(|| async {
            let authorization_key = AuthorizationKey::from_bytes([7; 32]);
            let mut keys = Cache::new();
            // Past accept_until, still inside retention: held, but a
            // credential signed under it could never be spent.
            let key_hash = add_key(&mut keys, SystemTime::now() - Duration::from_secs(60));
            let (_, _, cbor) = blinded_request();
            let state = issuing_state(keys, Some(&authorization_key));

            let (result, outcome) = relayed(
                &state,
                relay(&cbor, authorize(&authorization_key, key_hash, 100, &cbor)),
            )
            .await;
            assert!(matches!(result, Err(ServerError::Conflict { .. })));
            assert_eq!(outcome, "key_retired");
        });
    }

    #[test]
    fn a_key_whose_issue_window_has_not_opened_issues_nothing() {
        run_on_large_stack(|| async {
            let authorization_key = AuthorizationKey::from_bytes([7; 32]);
            let mut keys = Cache::new();
            // The next epoch's key, listed and held a whole epoch early.
            let key_hash = add_key(&mut keys, SystemTime::now() + 21 * DAY);
            let (_, _, cbor) = blinded_request();
            let state = issuing_state(keys, Some(&authorization_key));

            let (result, outcome) = relayed(
                &state,
                relay(&cbor, authorize(&authorization_key, key_hash, 100, &cbor)),
            )
            .await;
            assert!(matches!(result, Err(ServerError::ServiceUnavailable(_))));
            assert_eq!(outcome, "key_pending");
        });
    }

    #[test]
    fn a_key_sharing_its_epoch_with_another_issues_nothing() {
        run_on_large_stack(|| async {
            let authorization_key = AuthorizationKey::from_bytes([7; 32]);
            let mut keys = Cache::new();
            let key_hash = add_key(&mut keys, SystemTime::now() + DAY);
            // A second key for the same epoch: a database that hid one key
            // from some instance until it minted another.
            add_key(&mut keys, SystemTime::now() + DAY);
            let (_, _, cbor) = blinded_request();
            let state = issuing_state(keys, Some(&authorization_key));

            let (result, outcome) = relayed(
                &state,
                relay(&cbor, authorize(&authorization_key, key_hash, 100, &cbor)),
            )
            .await;
            assert!(matches!(result, Err(ServerError::Internal(_))));
            assert_eq!(outcome, "failed");
        });
    }

    /// Hold `state`'s one verifier thread until the returned sender is sent
    /// to (or dropped).
    async fn occupy_the_verifier(state: &AppState) -> std::sync::mpsc::Sender<()> {
        let (started, on_start) = std::sync::mpsc::channel();
        let (release, on_release) = std::sync::mpsc::channel::<()>();
        let verifier = state.proof_verifier.clone();
        tokio::spawn(async move {
            verifier
                .paid(move || {
                    started.send(()).unwrap();
                    let _ = on_release.recv();
                })
                .await
        });
        tokio::task::spawn_blocking(move || on_start.recv().unwrap())
            .await
            .unwrap();
        release
    }

    /// **Signing an issuance is admitted like any unpaid verification.**
    /// With the verifier's one thread busy and no thread freeing within the
    /// wait, an authorized issuance is refused for load (`503` with
    /// `Retry-After`, which its client keeps pending), not signed on an
    /// async worker.
    #[test]
    fn an_issuance_is_refused_for_load_when_the_verifier_is_busy() {
        run_on_large_stack(|| async {
            let authorization_key = AuthorizationKey::from_bytes([7; 32]);
            let mut keys = Cache::new();
            let key_hash = add_key(&mut keys, SystemTime::now() + DAY);
            let (_, _, cbor) = blinded_request();
            let state = issuing_state(keys, Some(&authorization_key)).with_proof_verifier(
                crate::verification::ProofVerifier::with_wait(
                    std::num::NonZeroUsize::MIN,
                    Duration::from_millis(100),
                ),
            );
            let release = occupy_the_verifier(&state).await;

            let (result, outcome) = relayed(
                &state,
                relay(&cbor, authorize(&authorization_key, key_hash, 100, &cbor)),
            )
            .await;
            assert!(matches!(result, Err(ServerError::Overloaded(_))));
            assert_eq!(outcome, "overloaded");

            release.send(()).unwrap();
        });
    }

    /// **An issuance waiting to be signed holds no lock, and its key is
    /// checked again once signed.** While it waits for the verifier, the key
    /// cache can be written; and a key that stops accepting spends meanwhile
    /// issues nothing (`409`), though it accepted them when the issuance
    /// arrived.
    #[test]
    fn a_key_that_lapses_while_an_issuance_waits_issues_nothing() {
        run_on_large_stack(|| async {
            let authorization_key = AuthorizationKey::from_bytes([7; 32]);
            let mut keys = Cache::new();
            let lapses_in = Duration::from_millis(500);
            let key_hash = add_key(&mut keys, SystemTime::now() + lapses_in);
            let (_, _, cbor) = blinded_request();
            let state = issuing_state(keys, Some(&authorization_key)).with_proof_verifier(
                crate::verification::ProofVerifier::with_wait(
                    std::num::NonZeroUsize::MIN,
                    Duration::from_secs(30),
                ),
            );
            let release = occupy_the_verifier(&state).await;

            let issuing = tokio::spawn({
                let state = state.clone();
                let request = relay(&cbor, authorize(&authorization_key, key_hash, 100, &cbor));
                async move { relayed(&state, request).await }
            });
            // Past every check before signing, and waiting for a thread.
            state.proof_verifier.until_waiting(0, 1).await;
            let written =
                tokio::time::timeout(Duration::from_secs(5), state.credential_key_cache.write())
                    .await
                    .expect("the key cache is not locked while an issuance waits");
            drop(written);

            tokio::time::sleep(lapses_in).await;
            release.send(()).unwrap();
            let (result, outcome) = issuing.await.unwrap();
            assert!(matches!(result, Err(ServerError::Conflict { .. })));
            assert_eq!(outcome, "key_retired");
        });
    }

    #[test]
    fn an_oversized_request_is_refused_before_it_is_read() {
        run_on_large_stack(|| async {
            let authorization_key = AuthorizationKey::from_bytes([7; 32]);
            let mut keys = Cache::new();
            let key_hash = add_key(&mut keys, SystemTime::now() + DAY);
            let state = issuing_state(keys, Some(&authorization_key));
            // Authorized, even: the bound comes first.
            let oversized = vec![0u8; MAX_ISSUANCE_REQUEST_LEN + 1];

            let (result, outcome) = relayed(
                &state,
                relay(
                    &oversized,
                    authorize(&authorization_key, key_hash, 100, &oversized),
                ),
            )
            .await;
            assert!(matches!(result, Err(ServerError::BadRequest { .. })));
            assert_eq!(outcome, "invalid");
        });
    }

    /// A key the database does not hold has been pruned (or never existed):
    /// the gateway answers that it no longer accepts spends, which settles
    /// the issuance, rather than leaving it pending until its client gives
    /// up. Needs `DATABASE_URL` with `schema.sql` applied.
    #[test]
    #[ignore]
    fn a_key_the_database_does_not_hold_is_retired() {
        run_on_large_stack(|| async {
            let url = std::env::var("DATABASE_URL").expect("DATABASE_URL must be set");
            let pool = eidola_postgres::create_pool(
                &url,
                None,
                eidola_postgres::test_support::ssl_cert().as_deref(),
                eidola_common::env::DEFAULT_DATABASE_POOL_SIZE,
            )
            .unwrap();
            let authorization_key = AuthorizationKey::from_bytes([7; 32]);
            let (_, _, cbor) = blinded_request();
            let state = AppState::new(
                crate::backend::Catalog::new(None).unwrap(),
                None,
                pool,
                [0u8; 32],
                Arc::new(RwLock::new(Cache::new())),
                None,
                Some(AuthorizationKeys::from(authorization_key.clone())),
            );
            let mut unheld = [0u8; 32];
            OsRng.fill_bytes(&mut unheld);

            let (result, outcome) = relayed(
                &state,
                relay(&cbor, authorize(&authorization_key, unheld, 100, &cbor)),
            )
            .await;
            assert!(matches!(result, Err(ServerError::Conflict { .. })));
            assert_eq!(outcome, "key_retired");
        });
    }

    #[test]
    fn issuance_without_authorization_keys_is_unavailable() {
        run_on_large_stack(|| async {
            let authorization_key = AuthorizationKey::from_bytes([7; 32]);
            let mut keys = Cache::new();
            let key_hash = add_key(&mut keys, SystemTime::now() + DAY);
            let (_, _, cbor) = blinded_request();
            let state = issuing_state(keys, None);

            let (result, outcome) = relayed(
                &state,
                relay(&cbor, authorize(&authorization_key, key_hash, 100, &cbor)),
            )
            .await;
            assert!(matches!(result, Err(ServerError::ServiceUnavailable(_))));
            assert_eq!(outcome, "unconfigured");
        });
    }

    #[test]
    fn the_relayed_body_admits_no_other_member() {
        let refused = serde_json::from_str::<IssueCredentialsRequest>(
            r#"{"issuance_request":"","authorization":"","credits":5}"#,
        );
        assert!(refused.is_err());
    }
}
