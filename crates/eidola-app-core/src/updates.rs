//! Update *notification* flow — "a verified newer release exists; here's
//! the door to it."
//!
//! This module answers one question at launch and about once an hour after:
//! **is there a newer release of Eidola, and can this binary prove it's
//! real?** It never downloads or installs anything; installing is
//! [`crate::updater`]'s job.
//!
//! ## What "verified" means here
//!
//! Exactly what it means to the installer. A release is announced only after
//! [`crate::updater::verify_release`] accepts it: CI's signature over
//! `artifact-manifest.json`, under the pinned workflow identity and bound to
//! this release's tag, **and** at least `MIN_HUMAN_ATTESTATIONS` independent
//! human attestations, each signed by a pinned attestant key, logged in
//! Rekor, re-rendered character for character from the pinned templates, and
//! naming the sha256 of that same manifest. A release that passes CI's
//! check alone is `Unverifiable`. CI is one party that can be compromised,
//! and the attestation exists for that case (`docs/releases.md`).
//!
//! All of it is anchored in the trust root compiled into this build
//! ([`crate::trust_root`]): the Sigstore roots, the CI identity and issuer,
//! the attestant keys, the threshold, the templates, and the schemas this
//! build reads. No trust anchor is fetched from the network.
//!
//! ## Where releases are found
//!
//! `<releases>/latest/download/release.json`, where `<releases>` is the
//! trust root's `UPDATE_RELEASES_URL` (or the `update_feed` override in
//! dev). That is the `release.json` of the GitHub release marked `latest`.
//! The marker is a pointer, not evidence. Anyone who can edit the release
//! listing can move it, and that changes only *which* release goes through
//! the checks above. A 404 means nothing is marked latest, or the latest
//! release has no `release.json`. Neither is an update, and no client
//! check can tell either one from a withheld release.
//!
//! These are GitHub's download redirects, not its REST API. The API allows
//! sixty unauthenticated requests an hour per address, shared by every
//! client behind one NAT. The redirects have no such limit.
//!
//! **The version is read before anything is verified**
//! ([`crate::updater::gate_release`]). A release that is not newer is not
//! judged at all, so a current release this build cannot parse never turns
//! into a warning just by being current. Once a release claims to be newer,
//! every failure to verify it is a security state.
//!
//! ## Failure-mode matrix (product decisions — encoded in [`UpdateCheckResult`])
//!
//! | State | Meaning | Behavior |
//! |---|---|---|
//! | [`UpdateCheckResult::CheckFailed`] | Nothing could be fetched (offline, a server error, a rate limit), or the `release.json` found was unreadable before it claimed any version — not a security signal | Quiet. "Couldn't check (offline?)" in the Updates window; retry next cycle. Never alarms. A standing `Unverifiable`/`ClaimsChanged` state is **not** overwritten by a later `CheckFailed` (see [`UpdateState::absorb`]). |
//! | [`UpdateCheckResult::UpToDate`] | No newer `latest` release | Includes "no release is marked latest" (HTTP 404) and "latest is older/equal". |
//! | [`UpdateCheckResult::UpdateAvailable`] | `latest` is newer and passes every check `crate::updater::verify_release` makes | "Eidola vX.Y.Z is available", with who attested it. One action: open the release page. |
//! | [`UpdateCheckResult::Unverifiable`] | A newer `latest` fails verification: a missing or bad signature, the wrong identity, CI's identity bound to another tag, a missing, untrusted, malformed or unbound human attestation, too few of them, or an index that does not hold to its schema or continue from the running version | **Possible fake / channel compromise.** Hard, visible security state — never silent, never offers the artifact. `reason` states exactly what failed. Persists until a later check finds a verifiable `latest`. |
//! | [`UpdateCheckResult::ClaimsChanged`] | Verifies cryptographically, but the attested claims differ structurally from what this build expects | **Authentic, but the threat model changed.** Surfaces a side-by-side of expected vs attested claims; default NOT trusted. An explicit "treat as update" action ([`crate::AppCore::accept_changed_claims`]) records the user's choice. |

use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use crate::error::AppError;
use crate::updater;
pub use crate::updater::claims::{
    Claim, ClaimDelta, ClaimsComparison, ExpectedClaim, expected_claims,
};
pub use crate::updater::{CheckFailure, ManifestSignature, ReleaseReview};

/// How often, on average, the background poll re-checks while the app is
/// running.
pub const POLL_INTERVAL: std::time::Duration = std::time::Duration::from_secs(60 * 60);

/// The wait before the next background check: [`POLL_INTERVAL`], moved by up
/// to a quarter of it either way, drawn fresh each time.
///
/// Every request to the releases host reveals that an Eidola client is
/// running at an address. A fixed hour would also let that host line the
/// requests up into a launch time and a run length per address. Drawn
/// waits don't, and the jitter keeps clients that start together from
/// staying in step.
pub fn next_poll_delay(rng: &mut impl rand_core::Rng) -> std::time::Duration {
    let base = POLL_INTERVAL.as_millis() as u64;
    let spread = base / 2;
    std::time::Duration::from_millis(base - spread / 2 + rng.next_u64() % (spread + 1))
}

// ---------------------------------------------------------------------------
// Result types — the typed mirror of the failure-mode matrix
// ---------------------------------------------------------------------------

/// Outcome of one update check. See the module docs for the matrix each
/// variant encodes. Serializable so the last check persists across runs.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum UpdateCheckResult {
    /// No newer `latest` release: either the marked-latest release is our
    /// version or older, or no release is marked `latest` at all
    /// (`latest_version: None`).
    UpToDate { latest_version: Option<String> },
    /// A newer `latest` release exists and every cryptographic check
    /// passed against the embedded trust root. The one action is opening
    /// `release.release_url` in the browser.
    UpdateAvailable { release: VerifiedRelease },
    /// A newer release failed verification or lacks complete quorum.
    /// Only an authenticated incomplete attestation can carry a signed review.
    /// `reason` states exactly what failed. The UI must surface this
    /// loudly and must never link to the artifact.
    Unverifiable {
        version: String,
        tag: String,
        reason: String,
        /// Only present for an authenticated release with an incomplete attestation
        /// leaving fewer complete attestations than the installed policy requires.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        review: Option<Box<ReleaseReview>>,
    },
    /// The release has complete quorum but includes an incomplete attestation
    /// or differs structurally from this build's expectations. The user makes
    /// the trust call from the side-by-side; default is NOT trusted.
    ClaimsChanged {
        release: VerifiedRelease,
        comparison: ClaimsComparison,
    },
    /// The check itself failed (network, API, malformed feed). Not a
    /// security signal — shown quietly, retried next cycle.
    CheckFailed {
        /// What happened, in English.
        message: String,
        #[serde(default)]
        cause: CheckFailure,
    },
}

/// A release that passed every check [`crate::updater::verify_release`]
/// makes — CI's signature bound to its tag, and the human attestations the
/// embedded policy requires.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VerifiedRelease {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub review: Option<Box<ReleaseReview>>,
    /// Semver, without the leading `v`.
    pub version: String,
    /// The git tag (e.g. `v0.0.9`), cross-checked against the Fulcio
    /// cert's `@refs/tags/…` identity suffix.
    pub tag: String,
    /// The commit the release was built from, as its attestations name it.
    pub git_commit: String,
    /// The release page, derived from the releases location and the tag.
    pub release_url: Option<String>,
    /// When the release says it was cut (`release.json`'s `released_at`).
    pub published_at: Option<String>,
    /// The Fulcio cert SAN identity CI's manifest signature verified under.
    pub ci_identity: String,
    /// Rekor transparency-log index of CI's manifest signature, for
    /// independent lookup.
    pub rekor_log_index: u64,
    /// Every human attestation that verified, in the order the release
    /// lists them.
    pub attestants: Vec<ReleaseAttestant>,
    /// Hex SHA-256 of the verified manifest bytes.
    pub manifest_sha256: String,
    /// True after explicit acceptance of this exact release statement
    /// (or manifest for releases before authenticated inventories).
    pub claims_accepted: bool,
    #[serde(default)]
    pub skipped_versions: Vec<String>,
    #[serde(default)]
    pub checkpoint: bool,
}

impl VerifiedRelease {
    pub fn approval_digest(&self) -> &str {
        self.review
            .as_ref()
            .map_or(&self.manifest_sha256, |r| &r.digest)
    }
}

/// Who attested a release, as their verified attestation states it.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReleaseAttestant {
    /// The attestant's name, from the signed preamble.
    pub name: String,
    /// The jurisdiction whose perjury laws they signed under.
    pub jurisdiction: String,
    /// Rekor log index of their signature, for independent lookup.
    pub rekor_log_index: u64,
}

/// One completed check with its wall-clock time, persisted and surfaced
/// to UIs ("last checked 2h ago").
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct UpdateCheckSnapshot {
    pub checked_at_ms: i64,
    pub result: UpdateCheckResult,
}

/// The user's recorded decision for one exact offer. The historical
/// manifest_sha256 field holds the statement digest for schema 6.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AcceptedClaims {
    pub version: String,
    pub manifest_sha256: String,
    pub accepted_at_ms: i64,
}

// ---------------------------------------------------------------------------
// Persisted state — last check + accepted claims choice
// ---------------------------------------------------------------------------

/// The rules a persisted verdict was reached under. A verdict is only as
/// good as the checks behind it, so state written under any other rules is
/// discarded on load ([`load_state`]) rather than shown, held against a
/// later failure, or promoted by an acceptance. Raise this whenever what
/// "verified" means for a release changes. A change to what it is judged
/// *against* (the CI identity, the attestant keys, the threshold, the
/// templates, the Sigstore roots) needs no edit here: the state is also
/// stamped with [`crate::trust_root::RELEASE_TRUST_SHA256`], which every
/// such change moves.
///
/// `1`: CI's signature bound to the release's tag, **and** the human
/// attestations the embedded policy requires ([`crate::updater::verify_release`]).
/// State with no stamp predates that and holds verdicts reached on CI's
/// signature alone.
// Rule 2 requires signed predecessor versions and policy checkpoints.
// Rule 3 refuses a release that names a pre-release version.
// Rule 4 requires CI's signature to be a P-384 Fulcio leaf over SHA-384.
// Rule 5 counts an attestant signature only as a P-384 + ML-DSA-87 pair.
// Rule 6 requires a GitHub-hosted manifest signer at the release commit.
// Rule 7 authenticates the inventory and binds consent to its statement.
// Rule 8 derives unaffirmed claims from the pinned template and validates optional notes.
// Rule 9 reads manifest schema 7 alone.
pub const VERDICT_RULES: u32 = 9;

/// Why this install is not one the updater replaces. A surface that speaks the
/// reader's language words these; the status carries the English beside it.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum InstallRefusal {
    /// macOS runs the app from a temporary location (App Translocation).
    Translocated,
    /// A Nix profile installed it.
    Nix,
    /// The mobile app's web bundle.
    MobileBundle,
    /// A development build or an unpacked archive.
    Unmanaged,
    /// No release is published for this processor architecture.
    Architecture { arch: String },
    /// The release publishes nothing for this kind of install.
    Unpublished { version: String },
    /// A reason this build has no kind for.
    #[default]
    #[serde(other)]
    Other,
}

/// What stopped an install, for a surface that speaks the reader's language to
/// word. What the system or the verifier reported is the status's `message`.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum InstallFailure {
    /// The last check offers no verified update.
    NothingOffered,
    /// The release found now is not the one the last check offered.
    OfferChanged { found: String, offered: String },
    /// This install cannot take the release.
    Refused { refusal: InstallRefusal },
    /// The release could not be fetched. Not a security signal.
    Unreachable,
    /// The release did not verify.
    Rejected,
    /// A file of the release could not be downloaded.
    Download,
    /// What was downloaded is not what the release records, or does not
    /// reconstruct the signed app.
    Unsound,
    /// The download could not be written to this computer.
    Storage,
    /// It needs an administrator's password, and none was given. `command`
    /// does the same from a terminal.
    Declined { command: Option<String> },
    /// It needs an administrator, and there is no `pkexec` to ask for one.
    NoAuthorizer { command: String },
    /// This user may not write in the directory the program is in. `url` is
    /// the file to put there by hand.
    NotWritable { directory: String, url: String },
    /// Tor carries this app's requests and could not be set up, for the
    /// system's `reason`, so the release was never asked for.
    TorSetup { reason: String },
    /// The SOCKS pool carries this app's requests and holds no proxy.
    NoProxies,
    /// The client that fetches a release could not be made ready, for the
    /// system's `reason`.
    Setup { reason: String },
    /// Nothing is installed at `path` any more, so there was nothing to
    /// replace.
    Missing { path: String },
    /// The update is a macOS app, and this is not macOS.
    WrongPlatform,
    /// The verified update could not be put in place, for the system's
    /// `reason`, in its own words. `command` installs it from a terminal.
    NotReplaced {
        reason: String,
        command: Option<String>,
    },
    /// The task ended without an answer.
    Interrupted,
    /// The update is in place, but this process could not restart into it.
    Restart,
    /// Anything else, in the words of `message`.
    #[default]
    #[serde(other)]
    Other,
}

#[cfg(feature = "desktop")]
impl InstallFailure {
    /// What kept the updater's client from being made ready
    /// (`Inner::update_client`).
    pub(crate) fn of_client(error: &crate::error::AppError) -> Self {
        match CheckFailure::of_client(error) {
            CheckFailure::TorSetup { reason } => Self::TorSetup { reason },
            CheckFailure::NoProxies => Self::NoProxies,
            CheckFailure::Setup { reason } => Self::Setup { reason },
            _ => Self::Other,
        }
    }
}

/// Where installing the offered update stands, in this process.
///
/// Held in memory by the process that downloads and installs (the app, or a
/// CLI with no app running), never persisted: a download belongs to the
/// process that checked it, and a restart starts from a fresh check.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "state", rename_all = "snake_case")]
pub enum InstallStatus {
    /// Nothing downloaded and nothing under way.
    Idle,
    /// This install is not one the updater replaces (a Nix profile, a
    /// development build, an app macOS is running from a temporary location).
    NotInstallable {
        #[serde(default)]
        refusal: InstallRefusal,
        /// The refusal in English.
        reason: String,
    },
    Downloading {
        version: String,
    },
    /// Downloaded and checked; installing it is one step away.
    Ready {
        version: String,
    },
    Installing {
        version: String,
    },
    /// In place. `restart` is whether the running app has to be restarted
    /// to run it.
    Installed {
        version: String,
        restart: bool,
    },
    Failed {
        version: Option<String>,
        #[serde(default)]
        cause: InstallFailure,
        /// What happened, in English.
        message: String,
    },
}

/// On-disk update-check state (`<data_dir>/update-state.json`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct UpdateState {
    /// The [`VERDICT_RULES`] `last` and `accepted` were reached under;
    /// absent (0) in state written before the stamp existed.
    #[serde(default)]
    pub verdict_rules: u32,
    /// The [`crate::trust_root::RELEASE_TRUST_SHA256`] of the build that
    /// reached them: the pins they were judged against.
    #[serde(default)]
    pub release_trust_sha256: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last: Option<UpdateCheckSnapshot>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub accepted: Option<AcceptedClaims>,
}

impl Default for UpdateState {
    fn default() -> Self {
        Self {
            verdict_rules: VERDICT_RULES,
            release_trust_sha256: crate::trust_root::RELEASE_TRUST_SHA256.to_string(),
            last: None,
            accepted: None,
        }
    }
}

impl UpdateState {
    /// Fold a fresh check result into the state. The one non-trivial rule:
    /// a `CheckFailed` does **not** overwrite a standing `Unverifiable` or
    /// `ClaimsChanged` — those persist until a later check actually
    /// *completes* (silence or an offline blip must not clear the one
    /// signal that matters).
    pub fn absorb(&mut self, snapshot: UpdateCheckSnapshot) {
        let standing_alert = matches!(
            self.last.as_ref().map(|s| &s.result),
            Some(UpdateCheckResult::Unverifiable { .. })
                | Some(UpdateCheckResult::ClaimsChanged { .. })
        );
        if standing_alert && matches!(snapshot.result, UpdateCheckResult::CheckFailed { .. }) {
            return;
        }
        self.last = Some(snapshot);
    }
}

/// Path of the persisted update state inside the app data directory.
pub fn state_path(data_dir: &Path) -> PathBuf {
    data_dir.join("update-state.json")
}

/// Load persisted state. Missing or corrupt files, and state reached under
/// rules other than [`VERDICT_RULES`] or against another build's pins
/// ([`crate::trust_root::RELEASE_TRUST_SHA256`]), yield the default: the
/// next check reaches a fresh verdict, and nothing is shown or accepted
/// before it.
pub fn load_state(data_dir: &Path) -> UpdateState {
    let Ok(bytes) = std::fs::read(state_path(data_dir)) else {
        return UpdateState::default();
    };
    state_from_bytes(&bytes)
}

/// [`load_state`]'s reading of the file's bytes.
pub(crate) fn state_from_bytes(bytes: &[u8]) -> UpdateState {
    match serde_json::from_slice::<UpdateState>(bytes) {
        Ok(state)
            if state.verdict_rules == VERDICT_RULES
                && state.release_trust_sha256 == crate::trust_root::RELEASE_TRUST_SHA256 =>
        {
            state
        }
        _ => UpdateState::default(),
    }
}

/// The file's bytes.
pub(crate) fn state_to_bytes(state: &UpdateState) -> Result<Vec<u8>, AppError> {
    serde_json::to_vec_pretty(state).map_err(|e| AppError::Update {
        message: format!("serializing update state: {e}"),
    })
}

/// Persist the state, creating the data dir as needed.
pub fn save_state(data_dir: &Path, state: &UpdateState) -> Result<(), AppError> {
    std::fs::create_dir_all(data_dir).map_err(|e| AppError::Update {
        message: format!("creating data dir for update state: {e}"),
    })?;
    let bytes = state_to_bytes(state)?;
    std::fs::write(state_path(data_dir), bytes).map_err(|e| AppError::Update {
        message: format!("writing update state: {e}"),
    })
}

// ---------------------------------------------------------------------------
// Check context — trust pins resolved once, injectable for fixture tests
// ---------------------------------------------------------------------------

/// Everything one check needs besides the HTTP client. Production callers
/// use [`CheckContext::new`], which resolves every pin from the embedded
/// trust root; tests override individual fields to drive specific matrix
/// rows (the crypto still runs for real — only the pins move).
#[derive(Debug, Clone)]
pub struct CheckContext {
    /// The releases location (`<url>/latest/download/release.json` is the
    /// latest release's index). Resolved from
    /// `Config::update_releases_url()`.
    pub releases_url: String,
    /// The running binary's semver.
    pub installed_version: String,
    /// The trust pins every check runs against.
    pub pins: updater::ReleasePins,
    /// The expected structural claim set (see module docs).
    pub expected_claims: Vec<ExpectedClaim>,
}

/// What a completed check found, **before** any decision that depends on
/// persisted state.
///
/// A check is a network round trip and a pile of cryptography, and the user
/// can act during it: "treat as update" may land while the request that will
/// report on that very manifest is still in the air. Deciding acceptance
/// inside the check means deciding it against the state as it was when the
/// request went out, and a check that then reports `ClaimsChanged` for a
/// manifest the user has just accepted puts the warning and the button back
/// while the acceptance sits recorded beside it. So the network phase ends
/// here, holding what it *found*, and [`classify`] turns that into a verdict
/// against the acceptance that exists when it lands.
#[derive(Debug, Clone, PartialEq)]
pub enum CheckOutcome {
    /// A verdict no acceptance can change: nothing to update to, nothing
    /// verifiable, or nothing reached at all.
    Settled(UpdateCheckResult),
    /// The release verified and its claims were compared. Whether that
    /// comparison is *tolerated* is the only open question, and it is a
    /// question about persisted state.
    Compared {
        release: VerifiedRelease,
        comparison: ClaimsComparison,
    },
}

/// Turn what a check found into the verdict to show, given the acceptance on
/// record **now**.
///
/// Pure, and deliberately so: this is the whole decision that depends on
/// state, it needs nothing async, and keeping it out of the network phase is
/// what lets a caller hold it until it has the current state in hand. An
/// empty diff is an ordinary update regardless of acceptance; a non-empty one
/// is tolerated only by an acceptance naming this exact version *and*
/// manifest hash.
pub fn classify(outcome: CheckOutcome, accepted: Option<&AcceptedClaims>) -> UpdateCheckResult {
    let (mut release, comparison) = match outcome {
        CheckOutcome::Settled(result) => return result,
        CheckOutcome::Compared {
            release,
            comparison,
        } => (release, comparison),
    };
    release.claims_accepted = !comparison.deltas.is_empty()
        && accepted.is_some_and(|a| {
            a.version == release.version
                && a.manifest_sha256
                    .eq_ignore_ascii_case(release.approval_digest())
        });
    if comparison.deltas.is_empty() || release.claims_accepted {
        UpdateCheckResult::UpdateAvailable { release }
    } else {
        UpdateCheckResult::ClaimsChanged {
            release,
            comparison,
        }
    }
}

impl CheckContext {
    /// Production context: every pin from the embedded trust root, claims
    /// from [`expected_claims`].
    pub fn new(releases_url: impl Into<String>, installed_version: impl Into<String>) -> Self {
        Self {
            releases_url: releases_url.into(),
            installed_version: installed_version.into(),
            pins: updater::ReleasePins::embedded(),
            expected_claims: expected_claims(),
        }
    }
}

// ---------------------------------------------------------------------------
// The check
// ---------------------------------------------------------------------------

/// Run one check and classify it against `accepted` — [`check_outcome`] and
/// [`classify`] in one step, for a caller with nothing to reconcile against.
/// Infallible by design: every failure mode maps to an
/// [`UpdateCheckResult`] variant per the matrix in the module docs.
///
/// A caller that persists state should use the two halves instead and take
/// the acceptance from the state it is about to write, since anything read
/// before the round trip is a fact about a moment the user may have moved on
/// from. See `Inner::run_update_check`.
pub async fn check_for_update(
    client: &crate::transport::Client,
    ctx: &CheckContext,
    accepted: Option<&AcceptedClaims>,
) -> UpdateCheckResult {
    classify(check_outcome(client, ctx).await, accepted)
}

pub async fn check_outcome(client: &crate::transport::Client, ctx: &CheckContext) -> CheckOutcome {
    let settled = CheckOutcome::Settled;
    let fetcher = updater::Fetcher::Network(client.clone());

    // ── discover: the release marked `latest`, and the one to offer ─────
    // Every skipped release is verified; stop at the first checkpoint.
    let (evidence, comparison) = match updater::discover_next_release(
        &fetcher,
        &ctx.releases_url,
        &ctx.installed_version,
        &ctx.pins,
        &ctx.expected_claims,
    )
    .await
    {
        Ok(updater::Discovery::NothingMarked) => {
            return settled(UpdateCheckResult::UpToDate {
                latest_version: None,
            });
        }
        Ok(updater::Discovery::NotNewer { version }) => {
            return settled(UpdateCheckResult::UpToDate {
                latest_version: Some(version),
            });
        }
        Ok(updater::Discovery::Next {
            evidence, claims, ..
        }) => (*evidence, claims),
        // Nothing claimed an update, or what failed was the network: no
        // security state either way. A body over the bound is the one
        // `Rejected` discovery can produce before a version is read, and it
        // carries no version.
        Err(updater::DiscoveryError {
            newer_version: None,
            error,
        })
        | Err(updater::DiscoveryError {
            error:
                error @ (updater::ReleaseCheckError::Unreachable(_)
                | updater::ReleaseCheckError::Unanswered { .. }),
            ..
        }) => {
            return settled(UpdateCheckResult::CheckFailed {
                message: error.message().to_string(),
                cause: error.check_failure(),
            });
        }
        Err(updater::DiscoveryError {
            newer_version: Some(_),
            error:
                updater::ReleaseCheckError::Insufficient {
                    version,
                    reason,
                    review,
                },
        }) => {
            return settled(UpdateCheckResult::Unverifiable {
                tag: format!("v{version}"),
                version,
                reason,
                review: Some(review),
            });
        }
        Err(updater::DiscoveryError {
            newer_version: Some(version),
            error: updater::ReleaseCheckError::Rejected(reason),
        }) => {
            return settled(UpdateCheckResult::Unverifiable {
                tag: format!("v{version}"),
                version,
                reason,
                review: None,
            });
        }
    };

    let summary = evidence.summary;
    let release = VerifiedRelease {
        review: summary.review,
        release_url: Some(updater::release_page_url(
            &ctx.releases_url,
            &summary.git_tag,
        )),
        skipped_versions: summary.skipped_versions,
        checkpoint: summary.checkpoint,
        version: summary.version,
        tag: summary.git_tag,
        git_commit: summary.git_commit,
        published_at: Some(summary.released_at),
        ci_identity: evidence.ci_identity,
        rekor_log_index: evidence.ci_rekor_log_index,
        attestants: summary
            .attestations
            .iter()
            .map(|a| ReleaseAttestant {
                name: a.attestant_name.clone(),
                jurisdiction: a.jurisdiction.clone(),
                rekor_log_index: a.rekor_log_index,
            })
            .collect(),
        manifest_sha256: evidence.manifest_sha256,
        // Not yet knowable here: acceptance is a fact about persisted state,
        // and this function is the half that must not read it. `classify`
        // fills it in.
        claims_accepted: false,
    };

    CheckOutcome::Compared {
        release,
        comparison,
    }
}

// ---------------------------------------------------------------------------
// Tests — state persistence. The full
// matrix (network + crypto) is exercised in `tests/updates_check.rs`
// against wiremock-served fixture release feeds.
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    /// An RNG that always draws the same word, so the delay's arithmetic can
    /// be read at its ends.
    struct Fixed(u64);

    impl rand_core::TryRng for Fixed {
        type Error = std::convert::Infallible;

        fn try_next_u32(&mut self) -> Result<u32, Self::Error> {
            Ok(self.0 as u32)
        }
        fn try_next_u64(&mut self) -> Result<u64, Self::Error> {
            Ok(self.0)
        }
        fn try_fill_bytes(&mut self, dest: &mut [u8]) -> Result<(), Self::Error> {
            dest.fill(0);
            Ok(())
        }
    }

    #[test]
    fn the_poll_delay_stays_within_a_quarter_of_the_interval() {
        let interval = POLL_INTERVAL.as_millis() as u64;
        let spread = interval / 2;
        let shortest = next_poll_delay(&mut Fixed(0)).as_millis() as u64;
        let longest = next_poll_delay(&mut Fixed(spread)).as_millis() as u64;
        assert_eq!(shortest, interval - interval / 4);
        assert_eq!(longest, interval + interval / 4);
        for word in [1, spread / 2, spread + 1, u64::MAX] {
            let ms = next_poll_delay(&mut Fixed(word)).as_millis() as u64;
            assert!((shortest..=longest).contains(&ms), "{word} drew {ms}ms");
        }
    }

    #[test]
    fn update_state_round_trips_through_disk() {
        let dir = tempfile::tempdir().unwrap();
        let mut state = UpdateState::default();
        state.absorb(UpdateCheckSnapshot {
            checked_at_ms: 1234,
            result: UpdateCheckResult::UpToDate {
                latest_version: Some("0.0.8".into()),
            },
        });
        state.accepted = Some(AcceptedClaims {
            version: "0.2.0".into(),
            manifest_sha256: "ab".repeat(32),
            accepted_at_ms: 5678,
        });
        save_state(dir.path(), &state).unwrap();
        let loaded = load_state(dir.path());
        assert_eq!(loaded, state);
    }

    /// A standing claims-changed verdict with an acceptance recorded for
    /// it — the state that can promote itself to an available update.
    fn state_with_accepted_claims_change() -> UpdateState {
        let release = VerifiedRelease {
            review: None,
            skipped_versions: Vec::new(),
            checkpoint: false,
            version: "9.9.9".into(),
            tag: "v9.9.9".into(),
            git_commit: "c".repeat(40),
            release_url: None,
            published_at: None,
            ci_identity: "x".into(),
            rekor_log_index: 1,
            attestants: vec![ReleaseAttestant {
                name: "Ada Example".into(),
                jurisdiction: "Somewhere".into(),
                rekor_log_index: 2,
            }],
            manifest_sha256: "ab".repeat(32),
            claims_accepted: false,
        };
        UpdateState {
            last: Some(UpdateCheckSnapshot {
                checked_at_ms: 1,
                result: UpdateCheckResult::ClaimsChanged {
                    release,
                    comparison: ClaimsComparison {
                        expected: vec![],
                        attested: vec![],
                        deltas: vec![ClaimDelta {
                            key: "x".into(),
                            expected: Some("a".into()),
                            attested: None,
                        }],
                    },
                },
            }),
            accepted: Some(AcceptedClaims {
                version: "9.9.9".into(),
                manifest_sha256: "ab".repeat(32),
                accepted_at_ms: 2,
            }),
            ..UpdateState::default()
        }
    }

    #[test]
    fn state_reached_under_the_current_rules_loads() {
        let dir = tempfile::tempdir().unwrap();
        let state = state_with_accepted_claims_change();
        save_state(dir.path(), &state).unwrap();
        assert_eq!(load_state(dir.path()), state);
    }

    /// State written before verdicts required a human attestation holds
    /// releases CI's signature alone vouched for. None of it may be shown,
    /// held against a later failure, or promoted by its acceptance.
    #[test]
    fn state_from_before_human_attestation_is_discarded() {
        let dir = tempfile::tempdir().unwrap();
        let mut legacy = serde_json::to_value(state_with_accepted_claims_change()).unwrap();
        let object = legacy.as_object_mut().unwrap();
        object.remove("verdict_rules").unwrap();
        let release = object["last"]["result"]["release"].as_object_mut().unwrap();
        release.remove("attestants").unwrap();
        release.remove("git_commit").unwrap();
        std::fs::write(state_path(dir.path()), serde_json::to_vec(&legacy).unwrap()).unwrap();
        assert_eq!(load_state(dir.path()), UpdateState::default());
    }

    /// A verdict reached against other pins is discarded too: a build that
    /// moves the CI identity, an attestant key or the threshold must not
    /// show a release its predecessor verified under the old ones.
    #[test]
    fn state_judged_against_other_pins_is_discarded() {
        let dir = tempfile::tempdir().unwrap();
        for stamp in [String::new(), "0".repeat(64)] {
            let state = UpdateState {
                release_trust_sha256: stamp.clone(),
                ..state_with_accepted_claims_change()
            };
            save_state(dir.path(), &state).unwrap();
            assert_eq!(load_state(dir.path()), UpdateState::default(), "{stamp:?}");
        }
    }

    /// The stamp alone decides it: a release shaped like today's, under
    /// rules other than today's, is still discarded.
    #[test]
    fn state_stamped_with_other_rules_is_discarded() {
        let dir = tempfile::tempdir().unwrap();
        for rules in [0, VERDICT_RULES + 1] {
            let state = UpdateState {
                verdict_rules: rules,
                ..state_with_accepted_claims_change()
            };
            save_state(dir.path(), &state).unwrap();
            assert_eq!(load_state(dir.path()), UpdateState::default(), "{rules}");
        }
    }

    #[test]
    fn load_state_defaults_on_missing_or_corrupt() {
        let dir = tempfile::tempdir().unwrap();
        assert_eq!(load_state(dir.path()), UpdateState::default());
        std::fs::write(state_path(dir.path()), b"{{{not json").unwrap();
        assert_eq!(load_state(dir.path()), UpdateState::default());
    }

    #[test]
    fn check_failed_does_not_clear_standing_unverifiable() {
        let mut state = UpdateState::default();
        let alert = UpdateCheckSnapshot {
            checked_at_ms: 1,
            result: UpdateCheckResult::Unverifiable {
                review: None,
                version: "9.9.9".into(),
                tag: "v9.9.9".into(),
                reason: "signature not from the pinned release identity".into(),
            },
        };
        state.absorb(alert.clone());
        state.absorb(UpdateCheckSnapshot {
            checked_at_ms: 2,
            result: UpdateCheckResult::CheckFailed {
                message: "offline".into(),
                cause: CheckFailure::default(),
            },
        });
        assert_eq!(
            state.last,
            Some(alert),
            "offline blip must not clear the alert"
        );

        // A *completed* later check does clear it.
        let ok = UpdateCheckSnapshot {
            checked_at_ms: 3,
            result: UpdateCheckResult::UpToDate {
                latest_version: Some("9.9.9".into()),
            },
        };
        state.absorb(ok.clone());
        assert_eq!(state.last, Some(ok));
    }

    #[test]
    fn check_failed_does_not_clear_standing_claims_changed() {
        let mut state = UpdateState::default();
        let release = VerifiedRelease {
            review: None,
            skipped_versions: Vec::new(),
            checkpoint: false,
            version: "9.9.9".into(),
            tag: "v9.9.9".into(),
            git_commit: "c".repeat(40),
            release_url: None,
            published_at: None,
            ci_identity: "x".into(),
            rekor_log_index: 1,
            attestants: vec![],
            manifest_sha256: "ab".repeat(32),
            claims_accepted: false,
        };
        let alert = UpdateCheckSnapshot {
            checked_at_ms: 1,
            result: UpdateCheckResult::ClaimsChanged {
                release,
                comparison: ClaimsComparison {
                    expected: vec![],
                    attested: vec![],
                    deltas: vec![ClaimDelta {
                        key: "x".into(),
                        expected: Some("a".into()),
                        attested: None,
                    }],
                },
            },
        };
        state.absorb(alert.clone());
        state.absorb(UpdateCheckSnapshot {
            checked_at_ms: 2,
            result: UpdateCheckResult::CheckFailed {
                message: "offline".into(),
                cause: CheckFailure::default(),
            },
        });
        assert_eq!(state.last, Some(alert));
    }

    #[test]
    fn check_failed_overwrites_benign_states() {
        let mut state = UpdateState::default();
        state.absorb(UpdateCheckSnapshot {
            checked_at_ms: 1,
            result: UpdateCheckResult::UpToDate {
                latest_version: None,
            },
        });
        let failed = UpdateCheckSnapshot {
            checked_at_ms: 2,
            result: UpdateCheckResult::CheckFailed {
                message: "offline".into(),
                cause: CheckFailure::default(),
            },
        };
        state.absorb(failed.clone());
        assert_eq!(state.last, Some(failed));
    }

    #[test]
    fn result_serde_round_trip() {
        let result = UpdateCheckResult::Unverifiable {
            review: None,
            version: "1.2.3".into(),
            tag: "v1.2.3".into(),
            reason: "bad".into(),
        };
        let json = serde_json::to_string(&result).unwrap();
        let parsed: UpdateCheckResult = serde_json::from_str(&json).unwrap();
        assert_eq!(parsed, result);
    }

    /// What kept the updater's client from being made ready keeps its kind, and
    /// only what the system said is left to quote.
    #[cfg(feature = "desktop")]
    #[test]
    fn a_client_that_was_not_made_ready_says_why() {
        use crate::error::AppError;
        let of = |error| InstallFailure::of_client(&error);
        assert_eq!(
            of(AppError::Tor {
                failure: crate::tor::TorFailure::Setup {
                    message: "permission denied".into()
                }
            }),
            InstallFailure::TorSetup {
                reason: "permission denied".into()
            }
        );
        assert_eq!(
            of(AppError::Socks {
                failure: crate::socks::SocksFailure::EmptyPool
            }),
            InstallFailure::NoProxies
        );
        assert_eq!(
            of(AppError::Database {
                message: "disk full".into()
            }),
            InstallFailure::Setup {
                reason: "disk full".into()
            }
        );
    }

    /// A check saved before its cause was recorded, or by a build that knows
    /// more causes, still reads, with its English.
    #[test]
    fn a_failed_check_reads_without_a_cause_known_here() {
        let read = |cause: Option<serde_json::Value>| -> UpdateCheckResult {
            let mut value = serde_json::json!({ "kind": "check_failed", "message": "offline" });
            if let Some(cause) = cause {
                value["cause"] = cause;
            }
            serde_json::from_value(value).unwrap()
        };
        let plain = UpdateCheckResult::CheckFailed {
            message: "offline".into(),
            cause: CheckFailure::Other,
        };
        assert_eq!(read(None), plain);
        assert_eq!(
            read(Some(serde_json::json!({ "kind": "eclipse", "moon": 1 }))),
            plain
        );
        let status = CheckFailure::Status { status: 503 };
        assert_eq!(
            read(Some(serde_json::to_value(&status).unwrap())),
            UpdateCheckResult::CheckFailed {
                message: "offline".into(),
                cause: status,
            }
        );
    }
}
