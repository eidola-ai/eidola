//! Self-update verifier — fetches the latest `release.json` from the
//! releases location pinned in the trust root (`UPDATE_RELEASES_URL`),
//! validates every signed artifact it references against the embedded trust
//! root, and surfaces the attestation prose to the user for approval before
//! swapping the running binary.
//!
//! ## Pipeline
//!
//! ```text
//!   discover    → GET <releases>/latest/download/release.json (404 = nothing marked latest)
//!   version     → release.version > installed, read before anything else
//!   schema      → release.json.schema_version supported, shape held to it
//!   continuity  → signed predecessors reach the running version, in strictly increasing order
//!   fetch       → artifact-manifest.json + its bundle + each attestation + its bundle
//!   verify-ci   → Fulcio chain, pinned identity, Rekor; identity bound to this release's tag
//!   verify-human→ cosign-signed hashedrekord (PKIX SPKI in body) per attestation
//!   templates   → render each template; require character-exact match
//!   cross-check → resolved substitution values match release.x.y paths
//!   bind        → every attestation names the sha256 of the manifest fetched
//!   policy      → independent attestations and release signatures meet the installed threshold
//!   checkpoint  → stop before adopting a different update policy
//!   present     → return ReleaseSummary to the UI for user approval
//!   install     → `install::stage` downloads and hashes; promotion is separate
//! ```
//!
//! [`verify_release`] is the stages from `fetch` to `policy`, and it is the
//! only definition of "this release is real" in the client: the update
//! notification (`crate::updates`) and the install path both run it, so a
//! release can never be announced on less evidence than installing it
//! requires.
//!
//! **Where the latest release is found is not a trust decision.** The
//! `latest` marker and the URLs in `release.json` are unsigned. The release
//! identity, predecessor and transition are authenticated by release signatures. What they can do with that is limited to pointing at a different
//! release, which then has to pass every stage above, or pointing at
//! nothing. Withholding an update is the one thing a discovery channel can
//! always do, and no client-side check can tell a withheld release from no
//! release.
//!
//! Discovery uses GitHub's download redirects rather than its REST API:
//! the API allows sixty unauthenticated requests an hour per address, which
//! every client behind one NAT shares, and the redirects carry no such limit.
//!
//! The minimum-attestation threshold lives in the *embedded* trust root
//! ([`trust_root::MIN_HUMAN_ATTESTATIONS`]), **not** in `release.json` —
//! otherwise an adversary who produced a single forged attestation could
//! also forge a `release.json` that lowered the threshold to 1.

use crate::rt::Instant;
use std::path::{Path, PathBuf};

use sha2::Digest;

use crate::error::AppError;
use crate::trust_root;

pub use eidola_attestation::attestant_keys::AttestantKeys;
pub use eidola_attestation::{
    ArtifactManifestRef, HumanAttestationRef, PreviousRelease, ReleaseIndex, TrustedAttestant,
};

pub mod ci_sigstore;
pub mod human_attestation;
#[cfg(feature = "desktop")]
pub mod install;
pub mod install_kind;
mod merkle;
pub mod mobile;
mod rekor_verify;
pub mod sigstore_bundle;
pub mod trust;

// ---------------------------------------------------------------------------
// Fetcher abstraction — production fetches from GitHub, dev fetches from disk
// ---------------------------------------------------------------------------

/// Where the verifier reads release bytes from.
///
/// `Network` is the production path: hit GitHub releases for `release.json`,
/// then fetch each referenced asset over HTTPS. `Fixtures` is a dev-only
/// loop-tightener: read the same byte sequence from a local directory, so
/// the verifier can be re-run against captured release bytes without
/// re-tagging on GitHub each iteration.
///
/// The crypto stages are identical in both modes — only the byte source
/// differs. Specifically, the `Fixtures` path does not skip any signature,
/// Rekor, or inclusion-proof verification; the whole point is that the
/// fixtures path exercises the same verifier code.
pub enum Fetcher {
    Network(crate::transport::Client),
    Fixtures(PathBuf),
}

impl Fetcher {
    /// Construct a network fetcher outside any core: a direct connection
    /// from this machine (rustls + native roots). It reads no profile, so it
    /// does not follow the profile's transport; a core's own fetcher does ([`crate::AppCore::update_fetcher`]).
    pub fn network() -> Result<Self, AppError> {
        Ok(Fetcher::Network(build_http_client(
            &crate::transport::Transport::default(),
            crate::transport::Via::Native,
        )?))
    }

    /// Read release bytes from the given directory. URLs in `release.json`
    /// are mapped to filenames by taking the URL's last path component, so
    /// captured downloads can be dropped in unrenamed.
    pub fn fixtures(dir: impl Into<PathBuf>) -> Self {
        Fetcher::Fixtures(dir.into())
    }

    /// Fetch the `release.json` of the release marked latest under
    /// `releases_url` (`<releases_url>/latest/download/release.json`).
    /// `Ok(None)` when there is none to fetch: GitHub answers 404 both when
    /// nothing is marked latest and when the release marked latest has no
    /// `release.json`, and neither is an update. In `Fixtures` mode it reads
    /// `<dir>/release.json`, and a missing file is likewise `None`.
    pub async fn fetch_latest_release_json(
        &self,
        releases_url: &str,
    ) -> Result<Option<Vec<u8>>, ReleaseCheckError> {
        let result = match self {
            Fetcher::Network(client) => {
                let url = latest_release_json_url(releases_url);
                fetch_url_network(client, &url, "release.json", MAX_DOCUMENT_BYTES).await
            }
            Fetcher::Fixtures(dir) => read_fixture(dir, "release.json"),
        };
        match result {
            Ok(bytes) => Ok(Some(bytes)),
            Err(FetchFailure::Missing(_)) => Ok(None),
            Err(other) => Err(other.into()),
        }
    }

    /// Fetch the `release.json` of the release tagged `tag` under
    /// `releases_url` (`<releases_url>/download/<tag>/release.json`), the
    /// way [`discover_next_release`] walks a release's history. In
    /// `Fixtures` mode it reads `<dir>/<tag>/release.json`. A missing file
    /// is a refusal: the release that named this one said it was there.
    pub async fn fetch_release_json(
        &self,
        releases_url: &str,
        tag: &str,
    ) -> Result<Vec<u8>, ReleaseCheckError> {
        let result = match self {
            Fetcher::Network(client) => {
                let url = release_json_url(releases_url, tag);
                fetch_url_network(client, &url, "release.json", MAX_DOCUMENT_BYTES).await
            }
            Fetcher::Fixtures(dir) => read_fixture(&dir.join(tag), "release.json"),
        };
        result.map_err(ReleaseCheckError::from)
    }

    /// Fetch a referenced asset by URL.
    ///
    /// Bounded at [`MAX_DOCUMENT_BYTES`]: every URL reached this way comes
    /// out of `release.json`, which is unsigned and therefore chosen by
    /// whoever served it.
    async fn fetch_url(&self, url: &str, label: &str) -> Result<Vec<u8>, ReleaseCheckError> {
        self.fetch_url_bounded(url, label, MAX_DOCUMENT_BYTES).await
    }

    /// Fetch a referenced asset with an explicit ceiling, for callers whose
    /// artifacts are larger than a signed document.
    pub async fn fetch_url_bounded(
        &self,
        url: &str,
        label: &str,
        max_bytes: u64,
    ) -> Result<Vec<u8>, ReleaseCheckError> {
        let result = match self {
            Fetcher::Network(client) => fetch_url_network(client, url, label, max_bytes).await,
            Fetcher::Fixtures(dir) => match url_to_filename(url) {
                Some(name) => read_fixture(dir, &name),
                None => Err(FetchFailure::Refused(format!(
                    "fixtures mode: could not extract filename from URL `{url}` (for {label})"
                ))),
            },
        };
        result.map_err(ReleaseCheckError::from)
    }
}

/// Where the `release.json` of the release marked latest is downloaded
/// from, under a releases location.
pub fn latest_release_json_url(releases_url: &str) -> String {
    format!(
        "{}/latest/download/release.json",
        releases_url.trim_end_matches('/')
    )
}

/// Where the `release.json` of the release tagged `tag` is downloaded from,
/// under a releases location.
pub fn release_json_url(releases_url: &str, tag: &str) -> String {
    format!(
        "{}/download/{tag}/release.json",
        releases_url.trim_end_matches('/')
    )
}

/// The human-readable page for one release tag, under a releases location.
pub fn release_page_url(releases_url: &str, tag: &str) -> String {
    format!("{}/tag/{tag}", releases_url.trim_end_matches('/'))
}

/// Why a release could not be read or could not be believed.
///
/// The two are different facts and a caller has to be able to tell them
/// apart. A release that could not be *reached* says nothing about whether
/// it is real: the network was down, a server failed, a rate limit applied,
/// and the right response is to try again later without alarm. A release
/// whose bytes arrived and failed a check, or that names a file which is not
/// there, is evidence: either the release is broken or someone has
/// tampered with it, and a client that has been told an update exists must
/// say so.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ReleaseCheckError {
    /// The bytes could not be fetched, for a reason only in words. Not a
    /// security signal.
    Unreachable(String),
    /// The bytes could not be fetched, and `cause` says why as data. Not a
    /// security signal.
    Unanswered {
        cause: crate::updates::CheckFailure,
        message: String,
    },
    /// The bytes were fetched, or were missing where the release said they
    /// would be, and the release does not verify.
    Rejected(String),
    /// All evidence authenticated, but there are too few complete attestations.
    /// Keep the signers' reasons available without returning installable evidence.
    Insufficient {
        version: String,
        reason: String,
        review: Box<crate::updates::ReleaseReview>,
    },
}

impl ReleaseCheckError {
    pub fn message(&self) -> &str {
        match self {
            ReleaseCheckError::Unreachable(m)
            | ReleaseCheckError::Rejected(m)
            | Self::Unanswered { message: m, .. }
            | Self::Insufficient { reason: m, .. } => m,
        }
    }

    /// Why a check this error ended reached no verdict.
    pub fn check_failure(&self) -> crate::updates::CheckFailure {
        use crate::updates::CheckFailure;
        match self {
            Self::Unanswered { cause, .. } => cause.clone(),
            Self::Unreachable(_) => CheckFailure::Other,
            Self::Rejected(_) | Self::Insufficient { .. } => CheckFailure::Unreadable,
        }
    }
}

impl std::fmt::Display for ReleaseCheckError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.message())
    }
}

impl From<ReleaseCheckError> for AppError {
    fn from(e: ReleaseCheckError) -> Self {
        AppError::Update {
            message: e.message().to_string(),
        }
    }
}

/// Every verification stage reports through `AppError::Update`, and every
/// one of them is a judgement about bytes that arrived. Only the fetch layer
/// can say a failure was the network's, and it says so through
/// [`FetchFailure`] instead of this conversion.
impl From<AppError> for ReleaseCheckError {
    fn from(e: AppError) -> Self {
        match e {
            AppError::Update { message } => ReleaseCheckError::Rejected(message),
            other => ReleaseCheckError::Rejected(other.to_string()),
        }
    }
}

/// How one fetch failed, before a caller decides what that means.
///
/// `Missing` is kept apart from `Unanswered` because the two callers read it
/// differently: for discovery, a missing `release.json` means nothing is
/// marked latest; for a file a release names, a missing file is a release
/// that does not hold together.
#[derive(Debug)]
pub(crate) enum FetchFailure {
    /// The file could not be read at all (a fixture's).
    Unreachable(String),
    /// Transport failure, a timeout, or a status that says the server could
    /// not answer (a 5xx, a rate limit, an authorization wall).
    Unanswered {
        cause: crate::updates::CheckFailure,
        message: String,
    },
    /// The server answered that there is no such file (404 or 410).
    Missing(String),
    /// The server answered with something this will not read: a body over
    /// the bound, a request that could not be formed, or a URL (a redirect's
    /// included) that its route will not carry — a plain one over Tor.
    Refused(String),
}

impl FetchFailure {
    fn message(&self) -> &str {
        match self {
            FetchFailure::Unreachable(m)
            | FetchFailure::Unanswered { message: m, .. }
            | FetchFailure::Missing(m)
            | FetchFailure::Refused(m) => m,
        }
    }
}

impl std::fmt::Display for FetchFailure {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.message())
    }
}

impl From<FetchFailure> for ReleaseCheckError {
    fn from(f: FetchFailure) -> Self {
        match f {
            FetchFailure::Unreachable(m) => ReleaseCheckError::Unreachable(m),
            FetchFailure::Unanswered { cause, message } => {
                ReleaseCheckError::Unanswered { cause, message }
            }
            FetchFailure::Missing(m) | FetchFailure::Refused(m) => ReleaseCheckError::Rejected(m),
        }
    }
}

impl From<FetchFailure> for AppError {
    fn from(f: FetchFailure) -> Self {
        AppError::Update {
            message: f.message().to_string(),
        }
    }
}

/// The trust pins one verification runs against.
///
/// Production uses [`ReleasePins::embedded`], every value from the trust
/// root compiled into this build. The struct exists so tests can move a pin
/// and watch the real cryptography refuse — the verification code is the
/// same either way, and nothing outside a test constructs anything else.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ReleasePins {
    /// Fulcio SAN identity glob CI's manifest signature must match.
    pub ci_identity_pattern: String,
    /// OIDC issuer the Fulcio certificate must record.
    pub ci_issuer: String,
    /// The attestants whose signatures count. Each signs with both keys.
    pub trusted_attestants: Vec<eidola_attestation::attestant_keys::AttestantKeys>,
    /// How many independent attestants a release needs.
    pub min_human_attestations: u32,
    /// Identity of this binary's update policy.
    pub update_policy_sha256: String,
    /// Additional log key for locally signed fixture evidence only.
    #[cfg(feature = "test-support")]
    #[doc(hidden)]
    pub test_rekor_key: Option<Vec<u8>>,
    /// Additional self-signed Fulcio root (DER), tried before the embedded
    /// ones, for locally signed CI fixture evidence only.
    #[cfg(feature = "test-support")]
    #[doc(hidden)]
    pub test_fulcio_root: Option<Vec<u8>>,
}

impl ReleasePins {
    pub fn embedded() -> Self {
        Self {
            ci_identity_pattern: trust_root::EXPECTED_CI_IDENTITY_PATTERN.to_string(),
            ci_issuer: trust_root::EXPECTED_CI_ISSUER.to_string(),
            trusted_attestants: trust_root::trusted_attestants(),
            min_human_attestations: trust_root::MIN_HUMAN_ATTESTATIONS,
            update_policy_sha256: trust_root::UPDATE_POLICY_SHA256.to_string(),
            #[cfg(feature = "test-support")]
            test_rekor_key: None,
            #[cfg(feature = "test-support")]
            test_fulcio_root: None,
        }
    }
}

fn url_to_filename(url: &str) -> Option<String> {
    // Strip query/fragment, then take the last `/`-separated segment.
    let no_query = url.split('?').next().unwrap_or(url);
    let no_frag = no_query.split('#').next().unwrap_or(no_query);
    let last = no_frag.rsplit('/').next()?;
    if last.is_empty() {
        None
    } else {
        Some(last.to_string())
    }
}

fn read_fixture(dir: &Path, name: &str) -> Result<Vec<u8>, FetchFailure> {
    let path = dir.join(name);
    std::fs::read(&path).map_err(|e| {
        let message = format!("reading fixture {}: {e}", path.display());
        if e.kind() == std::io::ErrorKind::NotFound {
            FetchFailure::Missing(message)
        } else {
            FetchFailure::Unreachable(message)
        }
    })
}

// ---------------------------------------------------------------------------
// Verbose tracing — diagnostic eprintln! at each pipeline stage
// ---------------------------------------------------------------------------

/// Options that flow through the verifier independently of the byte source.
#[derive(Debug, Clone, Copy, Default)]
pub struct VerifyOptions {
    /// When set, emit one `eprintln!` per pipeline stage with a millisecond
    /// timestamp relative to verifier start. Intended for the `eidola
    /// update --verbose` dev loop — see module docs.
    pub verbose: bool,
}

struct Tracer {
    enabled: bool,
    start: Instant,
}

impl Tracer {
    fn new(verbose: bool) -> Self {
        Self {
            enabled: verbose,
            start: Instant::now(),
        }
    }

    fn log(&self, stage: &str, msg: impl AsRef<str>) {
        if !self.enabled {
            return;
        }
        let ms = self.start.elapsed().as_millis();
        eprintln!("[{:>5}ms] {}: {}", ms, stage, msg.as_ref());
    }
}

// ---------------------------------------------------------------------------
// release.json types are defined in `eidola-attestation::trust_shapes` and
// re-exported above so both the signing side (release-tool) and the
// verifier side share one source of truth for the on-disk shape.
// ---------------------------------------------------------------------------
// Verifier output — what the UI displays to the user before install
// ---------------------------------------------------------------------------

/// What [`check_for_update`] returns once verification succeeds. The UI
/// shows the user the prose in `attestations` and waits for approval
/// before invoking install.
#[derive(Debug, Clone)]
pub struct ReleaseSummary {
    pub review: Option<Box<crate::updates::ReleaseReview>>,
    pub version: String,
    pub git_commit: String,
    pub git_tag: String,
    pub released_at: String,
    pub previous_release: Option<PreviousRelease>,
    pub attestations: Vec<VerifiedAttestation>,
    /// Verified intermediate versions whose binaries will not be installed.
    pub skipped_versions: Vec<String>,
    /// This release must run before verification can continue to the latest.
    pub checkpoint: bool,
}

impl ReleaseSummary {
    pub fn has_omissions(&self) -> bool {
        self.attestations.iter().any(|a| !a.unaffirmed.is_empty())
    }

    pub fn approval_digest<'a>(&'a self, manifest: &'a str) -> &'a str {
        self.review.as_ref().map_or(manifest, |r| &r.digest)
    }

    pub fn omission_deltas(&self) -> impl Iterator<Item = crate::updates::ClaimDelta> + '_ {
        self.attestations.iter().flat_map(|att| {
            att.unaffirmed
                .iter()
                .map(move |claim| crate::updates::ClaimDelta {
                    key: format!("unaffirmed/{}/{}", att.fingerprint_hex, claim.claim_id),
                    expected: Some(claim.statement.clone()),
                    attested: claim.note.clone(),
                })
        })
    }
}

/// One verified human attestation, ready to render. The verifier guarantees:
///
/// - The attestation bytes carry both signatures of one pinned attestant:
///   the cosign-emitted ECDSA-P384 signature over their SHA-384, and the
///   detached ML-DSA-87 signature. `fingerprint_hex` is
///   `sha256(PKIX SubjectPublicKeyInfo DER)` of the P-384 key.
/// - The P-384 signature was logged in Sigstore Rekor (`rekor_log_index`,
///   SET-signed by a pinned Rekor key, with a valid inclusion proof). The
///   ML-DSA-87 signature is not logged.
/// - The attestation's `release_version` / `git_commit` /
///   `previous_release_git_commit` match the release index's
///   corresponding fields (so this attestation actually pertains to
///   *this* release, not a different one).
/// - Every `statement` in `claims` is character-for-character equal to
///   the rendered output of its pinned template, with every declared
///   `cross_check` field also equal to the corresponding `release.x.y`
///   path.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct VerifiedAttestation {
    pub attestant_id: String,
    pub attestant_name: String,
    pub jurisdiction: String,
    /// The manifest hash the attestant swore to inside the signed prose.
    /// The updater binds this to the sha256 of the manifest it actually
    /// fetched (see `verify_release`) — the template `cross_checks` only
    /// bind prose values to `release.json`, which is unsigned.
    pub artifact_manifest_sha256: String,
    pub fingerprint_hex: String,
    pub rekor_log_index: u64,
    pub attested_at: String,
    pub attestant_statement: String,
    pub claims: Vec<VerifiedClaim>,
    pub unaffirmed: Vec<UnaffirmedClaim>,
    pub privacy_guarantees_doc_sha256: String,
}

#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct UnaffirmedClaim {
    pub claim_id: String,
    pub statement: String,
    /// Optional signed note. The absence of a claim alone says nothing about why.
    pub note: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct VerifiedClaim {
    pub claim_id: String,
    pub statement: String,
}

// ---------------------------------------------------------------------------
// Entry points
// ---------------------------------------------------------------------------

/// Fetch the latest release index, run the verification pipeline, and
/// return a [`ReleaseSummary`] ready for the UI to display.
///
/// Returns `Ok(None)` if no update is available (nothing is marked latest,
/// or the latest release matches or is older than the installed version).
/// Returns `Err` if the latest release fails any pipeline stage — the UI
/// surfaces the error and the installed version stays put.
///
/// Production callers should use this entry point — it constructs the
/// default network `Fetcher` and emits no diagnostics. The dev loop uses
/// [`check_for_update_with`] with a `Fetcher::Fixtures` and/or
/// `VerifyOptions { verbose: true }`.
pub async fn check_for_update(installed_version: &str) -> Result<Option<ReleaseSummary>, AppError> {
    check_for_update_with(
        &Fetcher::network()?,
        VerifyOptions::default(),
        installed_version,
    )
    .await
}

/// Check the authenticated release chain with an explicit byte source.
pub async fn check_for_update_with(
    fetcher: &Fetcher,
    opts: VerifyOptions,
    installed_version: &str,
) -> Result<Option<ReleaseSummary>, AppError> {
    let tracer = Tracer::new(opts.verbose);
    tracer.log("discover", "verifying the release chain");
    match discover_next_release_traced(
        fetcher,
        trust_root::UPDATE_RELEASES_URL,
        installed_version,
        &ReleasePins::embedded(),
        &crate::updates::expected_claims(),
        &tracer,
    )
    .await
    .map_err(|e| AppError::from(e.error))?
    {
        Discovery::Next { evidence, .. } => {
            tracer.log(
                "present",
                format!(
                    "release {} verified; skipped {:?}",
                    evidence.summary.version, evidence.summary.skipped_versions
                ),
            );
            Ok(Some(evidence.summary))
        }
        Discovery::NothingMarked | Discovery::NotNewer { .. } => Ok(None),
    }
}

/// What reading a `release.json` against the installed version found,
/// before any signed material is fetched.
#[derive(Debug)]
pub enum ReleaseGate {
    /// The release is not newer than the one installed. Nothing about it is
    /// checked: a client has no business judging a release it would not
    /// install, and a release this build cannot parse (a schema from after
    /// it) must not turn into a warning merely by being current.
    NotNewer { version: String },
    /// A newer release whose index parsed, holds to the schema it declares,
    /// names the tag its version implies, and continues from the installed
    /// commit when one is known. Its signed material is still unchecked.
    Newer(Box<ReleaseIndex>),
}

/// Why a `release.json` could not be gated.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GateError {
    /// The version the document claims, when it was readable and newer than
    /// the installed one. `None` means the document never got that far, and
    /// so never claimed an update.
    pub newer_version: Option<String>,
    pub reason: String,
}

/// Read a `release.json` against the installed version.
///
/// **The version is read first, and alone.** Whether a release is newer is
/// the only question worth asking of a release that is not, so the
/// document's own schema, shape and continuity are checked only once it
/// claims to be an update. From that point every refusal names the version,
/// because a document that claims an update and does not hold together is
/// the thing a client must surface.
pub fn gate_release(
    release_json_bytes: &[u8],
    installed_version: &str,
) -> Result<ReleaseGate, GateError> {
    let (value, version) = match read_version(release_json_bytes, installed_version)? {
        (_, version, VersionCompare::OlderOrEqual) => {
            return Ok(ReleaseGate::NotNewer { version });
        }
        (value, version, VersionCompare::Newer) => (value, version),
    };

    let refuse = |reason: String| GateError {
        newer_version: Some(version.clone()),
        reason,
    };

    // The declared schema is read before the document is parsed as one, so
    // a schema from after this build is refused as that rather than as
    // whatever field its shape adds.
    let declared = value.get("schema_version").and_then(|v| v.as_u64());
    if !declared.is_some_and(|v| {
        u32::try_from(v).is_ok_and(|v| trust_root::SUPPORTED_RELEASE_SCHEMA_VERSIONS.contains(&v))
    }) {
        return Err(refuse(format!(
            "release.json schema_version `{}` is not in the supported set {:?} \
             — this client cannot parse the release safely; install a newer client.",
            value
                .get("schema_version")
                .map_or_else(|| "missing".to_string(), ToString::to_string),
            trust_root::SUPPORTED_RELEASE_SCHEMA_VERSIONS,
        )));
    }

    let release: ReleaseIndex = serde_json::from_slice(release_json_bytes)
        .map_err(|e| refuse(format!("release.json failed to parse: {e}")))?;
    check_schema_shape(&release).map_err(|e| refuse(update_message(e)))?;

    // The tag is what CI's signing identity is bound to, so the version a
    // client is told about and the tag it checks must be one fact.
    let expected_tag = format!("v{}", release.version);
    if release.git_tag != expected_tag {
        return Err(refuse(format!(
            "release.json names version `{}` but tag `{}`; a release's tag is `{expected_tag}`",
            release.version, release.git_tag
        )));
    }

    check_continuity(&release, installed_version).map_err(|e| refuse(update_message(e)))?;

    Ok(ReleaseGate::Newer(Box::new(release)))
}

/// A `release.json`'s `version`, read alone and compared with the installed
/// one. The refusal carries no version: a document that cannot say what it
/// is has not claimed to be an update.
fn read_version(
    release_json_bytes: &[u8],
    installed_version: &str,
) -> Result<(serde_json::Value, String, VersionCompare), GateError> {
    let unreadable = |reason: String| GateError {
        newer_version: None,
        reason,
    };
    let value: serde_json::Value = serde_json::from_slice(release_json_bytes)
        .map_err(|e| unreadable(format!("release.json failed to parse: {e}")))?;
    let version = value
        .get("version")
        .and_then(|v| v.as_str())
        .ok_or_else(|| unreadable("release.json has no string `version`".to_string()))?
        .to_string();
    let compared =
        compare_versions(&version, installed_version).map_err(|e| unreadable(update_message(e)))?;
    Ok((value, version, compared))
}

/// The verified update to present. Discovery metadata alone never produces an offer.
#[derive(Debug)]
pub enum Discovery {
    NothingMarked,
    NotNewer {
        version: String,
    },
    Next {
        release: Box<ReleaseIndex>,
        evidence: Box<ReleaseEvidence>,
        latest_version: String,
    },
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DiscoveryError {
    pub newer_version: Option<String>,
    pub error: ReleaseCheckError,
}

/// Bound untrusted discovery work and memory. Covers years of daily releases.
pub const MAX_RELEASE_HOPS: usize = 4096;
const MAX_CHAIN_BYTES: usize = 32 * 1024 * 1024;

/// Find the installed version backwards through discovery hints, then verify
/// each transition forwards. Skip a binary only when it embeds exactly this
/// client's update policy. Never adopt remote policy.
/// A checkpoint is offered before applying any later release's schema or
/// verification policy; future schemas beyond it do not strand an old client.
pub async fn discover_next_release(
    fetcher: &Fetcher,
    releases_url: &str,
    installed_version: &str,
    pins: &ReleasePins,
    expected_claims: &[crate::updates::ExpectedClaim],
) -> Result<Discovery, DiscoveryError> {
    discover_next_release_traced(
        fetcher,
        releases_url,
        installed_version,
        pins,
        expected_claims,
        &Tracer::new(false),
    )
    .await
}

async fn discover_next_release_traced(
    fetcher: &Fetcher,
    releases_url: &str,
    installed_version: &str,
    pins: &ReleasePins,
    expected_claims: &[crate::updates::ExpectedClaim],
    tracer: &Tracer,
) -> Result<Discovery, DiscoveryError> {
    let latest_bytes = match fetcher.fetch_latest_release_json(releases_url).await {
        Ok(Some(bytes)) => bytes,
        Ok(None) => return Ok(Discovery::NothingMarked),
        Err(error) => {
            return Err(DiscoveryError {
                newer_version: None,
                error,
            });
        }
    };
    let latest_version = match read_version(&latest_bytes, installed_version) {
        Ok((_, version, VersionCompare::OlderOrEqual)) => {
            return Ok(Discovery::NotNewer { version });
        }
        Ok((_, version, VersionCompare::Newer)) => version,
        Err(GateError {
            newer_version,
            reason,
        }) => {
            return Err(DiscoveryError {
                newer_version,
                error: ReleaseCheckError::Rejected(reason),
            });
        }
    };
    let claimed = |error| DiscoveryError {
        newer_version: Some(latest_version.clone()),
        error,
    };
    let refuse = |reason| claimed(ReleaseCheckError::Rejected(reason));
    let mut chain = Vec::new();
    let mut bytes = latest_bytes;
    let mut total_bytes = 0usize;
    loop {
        total_bytes = total_bytes.saturating_add(bytes.len());
        if chain.len() >= MAX_RELEASE_HOPS || total_bytes > MAX_CHAIN_BYTES {
            return Err(refuse(
                "release history exceeds the bounded update check".into(),
            ));
        }
        let link = ReleaseLink::read(&bytes).map_err(&refuse)?;
        let Some((previous_version, previous_commit)) = link.previous else {
            return Err(refuse(
                "continuity failure: release declares no previous release".into(),
            ));
        };
        if !matches!(
            compare_versions(&link.version, &previous_version)
                .map_err(|e| refuse(update_message(e)))?,
            VersionCompare::Newer
        ) {
            return Err(refuse(
                "continuity failure: predecessor is not strictly older".into(),
            ));
        }
        chain.push(bytes);
        if previous_version == installed_version {
            break;
        }
        if !matches!(
            compare_versions(&previous_version, installed_version)
                .map_err(|e| refuse(update_message(e)))?,
            VersionCompare::Newer
        ) {
            return Err(refuse(format!(
                "continuity failure: history does not reach installed version {installed_version}"
            )));
        }
        bytes = fetcher
            .fetch_release_json(releases_url, &format!("v{previous_version}"))
            .await
            .map_err(&claimed)?;
        let found = ReleaseLink::read(&bytes).map_err(&refuse)?;
        if found.version != previous_version
            || !found.git_commit.eq_ignore_ascii_case(&previous_commit)
        {
            return Err(refuse(
                "continuity failure: predecessor version or commit differs from its release.json"
                    .into(),
            ));
        }
    }

    let (release, evidence) = verify_chain(
        chain,
        installed_version,
        &pins.update_policy_sha256,
        expected_claims,
        |release| async move { verify_release_traced(fetcher, &release, pins, tracer).await },
    )
    .await
    .map_err(&claimed)?;
    Ok(Discovery::Next {
        release,
        evidence: Box::new(evidence),
        latest_version,
    })
}

/// Traverse only with the installed verifier. The callback boundary keeps
/// discovery/selection testable without replacing cryptographic checks in
/// production or exposing a verification bypass through the public API.
async fn verify_chain<
    Fut: std::future::Future<Output = Result<ReleaseEvidence, ReleaseCheckError>>,
>(
    chain: Vec<Vec<u8>>,
    installed_version: &str,
    policy_sha256: &str,
    expected_claims: &[crate::updates::ExpectedClaim],
    verify: impl Fn(ReleaseIndex) -> Fut,
) -> Result<(Box<ReleaseIndex>, ReleaseEvidence), ReleaseCheckError> {
    let refuse = ReleaseCheckError::Rejected;
    let mut previous_version = installed_version.to_string();
    let mut previous_commit: Option<String> = None;
    let mut installed_commit = None;
    let mut skipped_versions = Vec::new();
    let mut remaining = chain.into_iter().rev().peekable();
    while let Some(bytes) = remaining.next() {
        let release = match gate_release(&bytes, &previous_version).map_err(|e| refuse(e.reason))? {
            ReleaseGate::Newer(release) => release,
            ReleaseGate::NotNewer { .. } => {
                return Err(refuse("release chain does not advance".into()));
            }
        };
        if let Some(commit) = &previous_commit
            && !release
                .previous_release
                .as_ref()
                .is_some_and(|p| p.git_commit.eq_ignore_ascii_case(commit))
        {
            return Err(refuse(
                "continuity failure: signed predecessor commit differs".into(),
            ));
        }
        let transition = release.transition.as_ref().ok_or_else(|| {
            refuse(
                "release has no authenticated transition; cannot establish version continuity"
                    .into(),
            )
        })?;
        if transition.required_policy_sha256 != policy_sha256 {
            return Err(refuse(
                "release requires another update policy; a checkpoint is missing".into(),
            ));
        }
        let mut evidence = verify((*release).clone()).await?;
        // Only verified evidence may decide whether to skip this binary.
        let checkpoint = transition.installed_policy_sha256 != policy_sha256;
        // A structural manifest change must also be presented, never hidden
        // inside a skipped release. Existing explicit-acceptance UI handles it.
        let manifest: serde_json::Value = serde_json::from_slice(&evidence.manifest_bytes)
            .map_err(|e| refuse(format!("artifact manifest failed to parse: {e}")))?;
        let changes = crate::updates::compare_claims(
            expected_claims,
            &crate::updates::attested_claims(&manifest),
        );
        if installed_commit.is_none() {
            installed_commit = release
                .previous_release
                .as_ref()
                .map(|p| p.git_commit.clone());
        }
        if checkpoint
            || !changes.is_empty()
            || evidence.summary.has_omissions()
            || remaining.peek().is_none()
        {
            if let Some(review) = &mut evidence.summary.review {
                review.previous_commit = installed_commit;
            }
            evidence.summary.skipped_versions = skipped_versions;
            evidence.summary.checkpoint = checkpoint;
            return Ok((release, evidence));
        }
        previous_version = release.version.clone();
        previous_commit = Some(release.git_commit.clone());
        skipped_versions.push(release.version.clone());
    }
    unreachable!("discovery includes at least one newer release")
}

/// The fields of a `release.json` that place it in a history, read without
/// holding the document to any schema.
struct ReleaseLink {
    version: String,
    git_commit: String,
    previous: Option<(String, String)>,
}

impl ReleaseLink {
    fn read(bytes: &[u8]) -> Result<Self, String> {
        let value: serde_json::Value = serde_json::from_slice(bytes)
            .map_err(|e| format!("release.json failed to parse: {e}"))?;
        let string = |v: &serde_json::Value, name: &str| -> Result<String, String> {
            v.get(name)
                .and_then(|s| s.as_str())
                .map(str::to_string)
                .ok_or_else(|| format!("release.json has no string `{name}`"))
        };
        let previous = match value.get("previous_release") {
            None | Some(serde_json::Value::Null) => None,
            Some(prev) => Some((string(prev, "version")?, string(prev, "git_commit")?)),
        };
        Ok(Self {
            version: string(&value, "version")?,
            git_commit: string(&value, "git_commit")?,
            previous,
        })
    }
}

/// What a release that verified is made of: the summary a person approves,
/// and the signed manifest that every artifact hash comes from.
#[derive(Debug, Clone)]
pub struct ReleaseEvidence {
    pub summary: ReleaseSummary,
    /// The CI-signed `artifact-manifest.json`, exactly as fetched.
    pub manifest_bytes: Vec<u8>,
    /// Lowercase hex sha256 of `manifest_bytes`, which every counted
    /// attestation names.
    pub manifest_sha256: String,
    /// The Fulcio SAN identity CI's signature verified under, bound to this
    /// release's tag.
    pub ci_identity: String,
    /// Rekor log index of CI's manifest signature.
    pub ci_rekor_log_index: u64,
}

/// Verify a gated release: CI's signature over the manifest, bound to the
/// release's tag, and at least `pins.min_human_attestations` independent
/// human attestations over that same manifest.
///
/// This is the whole of what makes a release real to this client. Both the
/// update notification and the install path call it, and neither adds a
/// shortcut around it.
pub async fn verify_release(
    fetcher: &Fetcher,
    release: &ReleaseIndex,
    pins: &ReleasePins,
) -> Result<ReleaseEvidence, ReleaseCheckError> {
    check_schema_shape(release)?;
    verify_release_traced(fetcher, release, pins, &Tracer::new(false)).await
}

/// Check publication authority and every supplied document. An incomplete
/// attestation may make a release publishable yet ineligible for self-update.
/// Deliberately return only the display summary, never installable evidence.
pub async fn verify_for_publication(
    fetcher: &Fetcher,
    release: &ReleaseIndex,
    pins: &ReleasePins,
) -> Result<ReleaseSummary, ReleaseCheckError> {
    check_schema_shape(release)?;
    Ok(
        authenticate_release(fetcher, release, pins, &Tracer::new(false))
            .await?
            .summary,
    )
}

async fn verify_release_traced(
    fetcher: &Fetcher,
    release: &ReleaseIndex,
    pins: &ReleasePins,
    tracer: &Tracer,
) -> Result<ReleaseEvidence, ReleaseCheckError> {
    let evidence = authenticate_release(fetcher, release, pins, tracer).await?;
    if let Some(review) = &evidence.summary.review
        && review.complete() < review.required as usize
    {
        return Err(ReleaseCheckError::Insufficient {
            version: release.version.clone(),
            reason: review.blocked_reason(),
            review: review.clone(),
        });
    }
    Ok(evidence)
}

async fn authenticate_release(
    fetcher: &Fetcher,
    release: &ReleaseIndex,
    pins: &ReleasePins,
    tracer: &Tracer,
) -> Result<ReleaseEvidence, ReleaseCheckError> {
    #[allow(unused_mut)]
    let mut trust = trust::load()?;
    #[cfg(feature = "test-support")]
    if let Some(spki_der) = &pins.test_rekor_key {
        trust.rekor_keys.push(trust::RekorKey {
            log_id: sha2::Sha256::digest(spki_der).into(),
            spki_der: spki_der.clone(),
            key_details: trust::KeyDetails::Ed25519,
            valid_from: 0,
            valid_until: None,
        });
    }
    #[cfg(feature = "test-support")]
    if let Some(root_der) = &pins.test_fulcio_root {
        trust.fulcio_cas.insert(
            0,
            trust::FulcioCa {
                cert_chain_der: vec![root_der.clone()],
                valid_from: 0,
                valid_until: None,
            },
        );
    }
    tracer.log("trust", "embedded Sigstore trust root loaded");

    // ── verify CI side ───────────────────────────────────────────────────
    tracer.log(
        "fetch",
        format!(
            "artifact-manifest.json <- {}",
            release.artifact_manifest.url
        ),
    );
    let manifest_bytes = fetcher
        .fetch_url(&release.artifact_manifest.url, "artifact-manifest.json")
        .await?;
    tracer.log(
        "fetch",
        format!("artifact-manifest.json ({} bytes)", manifest_bytes.len()),
    );
    tracer.log(
        "fetch",
        format!(
            "artifact-manifest.json.sigstore <- {}",
            release.artifact_manifest.sigstore_bundle_url
        ),
    );
    let bundle_bytes = fetcher
        .fetch_url(
            &release.artifact_manifest.sigstore_bundle_url,
            "artifact-manifest.json.sigstore",
        )
        .await?;
    tracer.log(
        "fetch",
        format!(
            "artifact-manifest.json.sigstore ({} bytes)",
            bundle_bytes.len()
        ),
    );

    tracer.log(
        "verify-ci",
        "verifying Fulcio chain + Rekor SET + inclusion",
    );
    let verified_ci = ci_sigstore::verify_ci_signature_with(
        &manifest_bytes,
        &bundle_bytes,
        &trust,
        &pins.ci_identity_pattern,
        &pins.ci_issuer,
        &release.git_commit,
    )?;

    // The Fulcio SAN ends in `@refs/tags/<tag>`. Requiring that tag to be
    // this release's stops an authentic manifest from an older release
    // being offered under a newer one.
    match verified_ci.ci_identity.rsplit_once("@refs/tags/") {
        Some((_, signed_tag)) if signed_tag == release.git_tag => {}
        Some((_, signed_tag)) => {
            return Err(ReleaseCheckError::Rejected(format!(
                "the manifest signature is from the pinned release identity, but for tag \
                 `{signed_tag}`, not this release's tag `{}` — an authentic file appears \
                 to have been replayed under a different release",
                release.git_tag
            )));
        }
        None => {
            return Err(ReleaseCheckError::Rejected(format!(
                "the signing identity `{}` is not bound to a release tag (`@refs/tags/…`)",
                verified_ci.ci_identity
            )));
        }
    }
    tracer.log(
        "verify-ci",
        format!(
            "ok ({}, bound to {})",
            verified_ci.ci_identity, release.git_tag
        ),
    );

    let manifest_sha256_hex = human_attestation::hex_encode(&sha2::Sha256::digest(&manifest_bytes));

    // ── verify each human attestation (signature + content) ─────────────
    let mut verified_attestations: Vec<VerifiedAttestation> =
        Vec::with_capacity(release.human_attestations.len());
    let mut inventory = release
        .release_notes
        .as_deref()
        .map(eidola_attestation::trust_shapes::ReleaseContents::new)
        .transpose()
        .map_err(|e| ReleaseCheckError::Rejected(e.to_string()))?;
    for human in &release.human_attestations {
        let att_label = format!("attestation-{}.json", human.attestant_id);
        tracer.log("fetch", format!("{att_label} <- {}", human.url));
        let attestation_bytes = fetcher.fetch_url(&human.url, &att_label).await?;
        tracer.log(
            "fetch",
            format!("{att_label} ({} bytes)", attestation_bytes.len()),
        );

        let bundle_label = format!("attestation-{}.bundle.json", human.attestant_id);
        tracer.log("fetch", format!("{bundle_label} <- {}", human.bundle_url));
        let bundle_bytes = fetcher.fetch_url(&human.bundle_url, &bundle_label).await?;
        tracer.log(
            "fetch",
            format!("{bundle_label} ({} bytes)", bundle_bytes.len()),
        );

        let ml_dsa_label = format!("attestation-{}.ml-dsa-87.sig", human.attestant_id);
        let ml_dsa_url = human.ml_dsa_87_signature_url.as_deref().ok_or_else(|| {
            ReleaseCheckError::Rejected(format!(
                "attestation `{}` has no ML-DSA-87 signature",
                human.attestant_id
            ))
        })?;
        tracer.log("fetch", format!("{ml_dsa_label} <- {ml_dsa_url}"));
        let ml_dsa_signature = fetcher.fetch_url(ml_dsa_url, &ml_dsa_label).await?;

        tracer.log(
            "verify-human",
            format!(
                "verifying {} (ECDSA-P384 + Rekor, ML-DSA-87, templates)",
                human.attestant_id
            ),
        );
        let verified = human_attestation::verify_human_attestation_with(
            &attestation_bytes,
            &bundle_bytes,
            &ml_dsa_signature,
            release,
            &trust,
            &pins.trusted_attestants,
        )?;
        // The attestant_id in release.json must match what the
        // attestation prose says — defends against a release manifest
        // listing one attestant_id but pointing to a different person's
        // signed prose.
        if verified.attestant_id != human.attestant_id {
            return Err(ReleaseCheckError::Rejected(format!(
                "release.human_attestations[].attestant_id `{}` ≠ attestation prose \
                 attestant.id `{}`",
                human.attestant_id, verified.attestant_id
            )));
        }
        // The attestant swears to a specific manifest hash inside the
        // signed prose; bind it to the manifest actually fetched and
        // CI-verified above, so a compromised pipeline can't pair a
        // legitimate human attestation with a *different* CI-signed
        // manifest for the same version and commit.
        if !verified
            .artifact_manifest_sha256
            .eq_ignore_ascii_case(&manifest_sha256_hex)
        {
            return Err(ReleaseCheckError::Rejected(format!(
                "attestation `{}` attests artifact-manifest.json sha256 `{}`, but the \
                 fetched manifest hashes to `{}`",
                verified.attestant_id, verified.artifact_manifest_sha256, manifest_sha256_hex
            )));
        }
        tracer.log(
            "verify-human",
            format!(
                "{} ok (fingerprint sha256:{}, rekor logIndex={})",
                verified.attestant_id, verified.fingerprint_hex, verified.rekor_log_index
            ),
        );
        if let Some(contents) = &mut inventory {
            contents
                .record(&human.attestant_id, &attestation_bytes)
                .map_err(|e| ReleaseCheckError::Rejected(e.to_string()))?;
        }
        verified_attestations.push(verified);
    }

    // Independence: each counted attestation must be signed by a distinct
    // hardware key. `release.json` is unsigned and attacker-suppliable, so
    // without this check an index listing the same attestation twice (or
    // one key signing under two attestant ids) would count twice toward
    // the threshold below.
    let mut seen_fingerprints = std::collections::HashSet::new();
    for att in &verified_attestations {
        if !seen_fingerprints.insert(att.fingerprint_hex.to_ascii_lowercase()) {
            return Err(ReleaseCheckError::Rejected(format!(
                "release lists multiple attestations signed by the same key \
                 (fingerprint sha256:{}); attestations must be independent",
                att.fingerprint_hex
            )));
        }
    }

    // Policy: minimum number of independently-verified attestations. The
    // threshold is pinned in the *embedded* trust root rather than in
    // `release.json` so an adversary who controls the index can't lower
    // the bar — see module docs and `docs/releases.md`.
    if (verified_attestations.len() as u32) < pins.min_human_attestations {
        return Err(ReleaseCheckError::Rejected(format!(
            "release verified only {} human attestation(s); embedded policy requires ≥{}",
            verified_attestations.len(),
            pins.min_human_attestations,
        )));
    }
    tracer.log(
        "policy",
        format!(
            "{} attestation(s) verified (>= {} required)",
            verified_attestations.len(),
            pins.min_human_attestations
        ),
    );

    let mut review = None;
    if let Some(transition) = &release.transition {
        if inventory != transition.contents {
            return Err(ReleaseCheckError::Rejected(
                "attestation set differs from the signed inventory".into(),
            ));
        }
        if transition.artifact_manifest_sha256 != manifest_sha256_hex {
            return Err(ReleaseCheckError::Rejected(
                "release transition names another artifact manifest".into(),
            ));
        }
        let statement = eidola_attestation::update_policy::release_statement(release)
            .map_err(|e| ReleaseCheckError::Rejected(e.to_string()))?;
        let mut signers = std::collections::HashSet::new();
        for reference in release.release_signatures.as_deref().unwrap_or_default() {
            let bundle = fetcher
                .fetch_url(&reference.url, "release signature")
                .await?;
            let ml_dsa_url = reference
                .ml_dsa_87_signature_url
                .as_deref()
                .ok_or_else(|| {
                    ReleaseCheckError::Rejected(
                        "a release signature has no ML-DSA-87 signature".into(),
                    )
                })?;
            let ml_dsa_signature = fetcher
                .fetch_url(ml_dsa_url, "release ML-DSA-87 signature")
                .await?;
            let (signer, _) = human_attestation::verify_signed_blob(
                &statement,
                &bundle,
                &ml_dsa_signature,
                eidola_attestation::attestant_keys::RELEASE_STATEMENT_CONTEXT,
                &trust,
                &pins.trusted_attestants,
            )?;
            if !signers.insert(signer.ecdsa_p384_fingerprint()) {
                return Err(ReleaseCheckError::Rejected(
                    "release signatures repeat a signing key".into(),
                ));
            }
        }
        if signers.len() < pins.min_human_attestations as usize {
            return Err(ReleaseCheckError::Rejected(
                "release signatures do not meet the installed threshold".into(),
            ));
        }
        if let Some(notes) = &release.release_notes {
            let manifest: serde_json::Value = serde_json::from_slice(&manifest_bytes)
                .map_err(|e| ReleaseCheckError::Rejected(format!("invalid manifest: {e}")))?;
            let privacy_sha256 = manifest
                .get("privacy_guarantees_sha256")
                .and_then(|v| v.as_str())
                .filter(|hash| hash.len() == 64 && hash.bytes().all(|b| b.is_ascii_hexdigit()))
                .ok_or_else(|| {
                    ReleaseCheckError::Rejected(
                        "manifest has no valid privacy document digest".into(),
                    )
                })?;
            if verified_attestations
                .iter()
                .any(|a| a.privacy_guarantees_doc_sha256 != privacy_sha256)
            {
                return Err(ReleaseCheckError::Rejected(
                    "privacy document digest differs from the manifest".into(),
                ));
            }
            let mut release_signers: Vec<_> = signers.into_iter().collect();
            release_signers.sort();
            review = Some(Box::new(crate::updates::ReleaseReview {
                ci: crate::updates::ManifestSignature {
                    identity: verified_ci.ci_identity.clone(),
                    issuer: verified_ci.ci_issuer,
                    source_commit: verified_ci.source_repository_digest,
                    environment: verified_ci.runner_environment,
                    invocation: verified_ci.run_invocation_uri,
                    rekor_log_index: verified_ci.rekor_log_index,
                    manifest_sha256: manifest_sha256_hex.clone(),
                },
                attestations: verified_attestations.clone(),
                eligible: pins
                    .trusted_attestants
                    .iter()
                    .map(AttestantKeys::ecdsa_p384_fingerprint)
                    .collect(),
                required: pins.min_human_attestations,
                release_signers,
                notes: notes.clone(),
                privacy_sha256: privacy_sha256.to_string(),
                previous_commit: release
                    .previous_release
                    .as_ref()
                    .map(|p| p.git_commit.clone()),
                digest: human_attestation::hex_encode(&sha2::Sha256::digest(&statement)),
            }));
        }
    }

    // Turning "manifest authentic" into "downloaded bytes authentic" is
    // [`install::stage`]'s job, not this function's: it hashes each
    // downloaded artifact against what the manifest here declares, and
    // the natural place to do that is where the bytes are being fetched
    // anyway. This function stops at verified evidence because the user
    // approves a release *before* anything is downloaded.

    Ok(ReleaseEvidence {
        summary: ReleaseSummary {
            review,
            skipped_versions: Vec::new(),
            checkpoint: false,
            version: release.version.clone(),
            git_commit: release.git_commit.clone(),
            git_tag: release.git_tag.clone(),
            released_at: release.released_at.clone(),
            previous_release: release.previous_release.clone(),
            attestations: verified_attestations,
        },
        manifest_bytes,
        manifest_sha256: manifest_sha256_hex,
        ci_identity: verified_ci.ci_identity,
        ci_rekor_log_index: verified_ci.rekor_log_index,
    })
}

/// The text of an `AppError` from one of the gate's checks, without the
/// variant's own prefix.
fn update_message(e: AppError) -> String {
    match e {
        AppError::Update { message } => message,
        other => other.to_string(),
    }
}

/// The gate's answer in the shape the unit tests below read: a release to
/// verify, "no update", or a refusal.
#[cfg(test)]
#[derive(Debug)]
enum NoUpdateOrError {
    NoUpdate,
    Error(AppError),
}

#[cfg(test)]
fn parse_and_gate_release(
    release_json_bytes: &[u8],
    installed_version: &str,
) -> Result<ReleaseIndex, NoUpdateOrError> {
    match gate_release(release_json_bytes, installed_version) {
        Ok(ReleaseGate::Newer(release)) => Ok(*release),
        Ok(ReleaseGate::NotNewer { .. }) => Err(NoUpdateOrError::NoUpdate),
        Err(e) => Err(NoUpdateOrError::Error(AppError::Update {
            message: e.reason,
        })),
    }
}

/// The schema a release document *declares* is the shape it is held to.
///
/// Both directions matter, and for the same reason a manifest is held to
/// its own declared schema (`releases/README.md`, and `crate::updates`):
/// a rotation ships acceptance one release before emission, so between
/// those releases this client reads the old shape and the new one as
/// equally authentic — but a document that declares the old version while
/// carrying the new fields, or declares the new one and omits what it
/// promises, is not a shape either release ever produced. Tolerating
/// either would make the version number decorative.
///
/// Public for the release tooling, which holds a `release.json` to this
/// before publishing the first release of a chain, the one [`gate_release`]
/// has no installed version to gate against.
pub fn check_schema_shape(release: &ReleaseIndex) -> Result<(), AppError> {
    const ARTIFACT_INDEX_SINCE: u32 = 2;
    const CHAINED_SINCE: u32 = 3;
    const POST_QUANTUM_SINCE: u32 = 4;
    const APPLE_HASHES_SINCE: u32 = 5;

    let refuse = |message: String| AppError::Update { message };

    if release.schema_version < ARTIFACT_INDEX_SINCE {
        if release.artifacts.is_some() {
            return Err(refuse(format!(
                "release.json declares schema_version `{}` but carries an `artifacts` \
                 index, which releases record only from schema {ARTIFACT_INDEX_SINCE} on",
                release.schema_version,
            )));
        }
        if release.apple_signature_bundle.is_some() {
            return Err(refuse(format!(
                "release.json declares schema_version `{}` but carries \
                 `apple_signature_bundle`, which releases record only from schema \
                 {ARTIFACT_INDEX_SINCE} on",
                release.schema_version,
            )));
        }
    } else if release.artifacts.is_none() {
        // The Apple entries stay optional: a release with no signed macOS
        // app publishes none.
        return Err(refuse(format!(
            "release.json declares schema_version `{}` but carries no `artifacts` \
             index, which every release from schema {ARTIFACT_INDEX_SINCE} on records",
            release.schema_version,
        )));
    }
    if release.schema_version < APPLE_HASHES_SINCE && release.apple_shipped_artifact.is_some() {
        return Err(refuse(format!(
            "release.json declares schema_version `{}` but carries `apple_shipped_artifact`, \
             which releases record only from schema {APPLE_HASHES_SINCE} on",
            release.schema_version,
        )));
    }
    for (name, entry) in [
        ("apple_signature_bundle", &release.apple_signature_bundle),
        ("apple_shipped_artifact", &release.apple_shipped_artifact),
    ] {
        if let Some(entry) = entry
            && (entry.sha256.len() != 64
                || !entry
                    .sha256
                    .bytes()
                    .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b)))
        {
            return Err(refuse(format!(
                "release.json's `{name}.sha256` is not a lowercase hex SHA-256"
            )));
        }
    }

    let chained = release.schema_version >= CHAINED_SINCE;
    if chained != release.transition.is_some() || chained != release.release_signatures.is_some() {
        return Err(refuse(format!(
            "release transition and signatures must be present exactly from schema {CHAINED_SINCE}"
        )));
    }
    // Each signer's detached ML-DSA-87 signature, beside every P-384 bundle.
    let post_quantum = release.schema_version >= POST_QUANTUM_SINCE;
    let attestation_urls = release
        .human_attestations
        .iter()
        .map(|a| a.ml_dsa_87_signature_url.is_some());
    let statement_urls = release
        .release_signatures
        .iter()
        .flatten()
        .map(|r| r.ml_dsa_87_signature_url.is_some());
    if attestation_urls
        .chain(statement_urls)
        .any(|has| has != post_quantum)
    {
        return Err(refuse(format!(
            "every signature carries an ML-DSA-87 signature exactly from schema \
             {POST_QUANTUM_SINCE}"
        )));
    }
    if chained {
        eidola_attestation::update_policy::release_statement(release)
            .map_err(|e| refuse(e.to_string()))?;
    }

    Ok(())
}

enum VersionCompare {
    Newer,
    OlderOrEqual,
}

fn compare_versions(latest: &str, installed: &str) -> Result<VersionCompare, AppError> {
    let latest_v = semver::Version::parse(latest).map_err(|e| AppError::Update {
        message: format!("release.json `version` is not valid semver ({latest}): {e}"),
    })?;
    let installed_v = semver::Version::parse(installed).map_err(|e| AppError::Update {
        message: format!("installed version is not valid semver ({installed}): {e}"),
    })?;
    if !latest_v.build.is_empty() || !installed_v.build.is_empty() {
        return Err(AppError::Update {
            message: "release versions may not carry build metadata".into(),
        });
    }
    // Pre-releases are built and CI-signed but never attested or offered,
    // so a release document naming one is never followed. An installed
    // pre-release build may still compare against a final release.
    if !latest_v.pre.is_empty() {
        return Err(AppError::Update {
            message: format!("release.json names a pre-release ({latest}), which is never offered"),
        });
    }
    Ok(if latest_v > installed_v {
        VersionCompare::Newer
    } else {
        VersionCompare::OlderOrEqual
    })
}

fn check_continuity(release: &ReleaseIndex, installed_version: &str) -> Result<(), AppError> {
    if !release
        .previous_release
        .as_ref()
        .is_some_and(|p| p.version == installed_version)
    {
        return Err(AppError::Update {
            message: format!(
                "continuity failure: release must name installed version {installed_version} as its predecessor"
            ),
        });
    }
    Ok(())
}

/// Fetch a single URL's body bytes. Errors carry the file label so the
/// caller doesn't have to reformat them.
/// As much of a failed response as is worth repeating back.
///
/// An error body is a diagnostic, and a hostile one is whatever the server
/// felt like sending — up to the ceiling the read allows. Interpolating it
/// whole would allocate a second copy of it, and a lossy conversion of
/// invalid UTF-8 grows: every bad byte becomes a three-byte replacement.
/// So it is cut first, on a character boundary, and cut again if the
/// conversion inflates it.
const ERROR_BODY_EXCERPT: usize = 1024;

fn excerpt(bytes: &[u8]) -> String {
    let head = &bytes[..bytes.len().min(ERROR_BODY_EXCERPT)];
    let mut text = String::from_utf8_lossy(head).trim().to_string();
    if text.len() > ERROR_BODY_EXCERPT {
        // The lossy conversion inflated it; cut on a character boundary.
        let mut end = ERROR_BODY_EXCERPT;
        while end > 0 && !text.is_char_boundary(end) {
            end -= 1;
        }
        text.truncate(end);
    }
    if bytes.len() > head.len() {
        text.push('…');
    }
    text
}

/// How long a transfer may say nothing before it counts as dead.
///
/// Shorter than the model downloader's equivalent because these fetches
/// sit behind something a person is waiting on, and because the bodies are
/// small enough that a live connection has no reason to go quiet this long.
pub(crate) const FETCH_STALL_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(60);

/// The most any signed release document may be. Manifests and
/// attestations are kilobytes; this is a ceiling, not a size.
pub(crate) const MAX_DOCUMENT_BYTES: u64 = 16 * 1024 * 1024;

/// Fetch a URL, refusing a body larger than `max_bytes`.
///
/// The bound is applied while reading rather than after: `Content-Length`
/// is a claim by the same server that supplies the body, so it is used
/// only to refuse early, never to decide when to stop. Every URL that
/// reaches here came from an unsigned index, so a hostile one is in scope.
///
/// No error text here carries the URL. `reqwest` attaches it to the error
/// it returns and prints it in `Display`, and a redirect can leave a
/// credential in it, so errors go through `request_error_text` — the one
/// path a `crate::transport::Error` becomes text through in this crate.
async fn fetch_url_network(
    client: &crate::transport::Client,
    url: &str,
    label: &str,
    max_bytes: u64,
) -> Result<Vec<u8>, FetchFailure> {
    fetch_url_network_with(
        client,
        url,
        "application/octet-stream",
        label,
        max_bytes,
        FETCH_STALL_TIMEOUT,
    )
    .await
}

/// The body of [`fetch_url_network`], with the silence bound supplied —
/// which is how a test drives it in milliseconds rather than minutes.
async fn fetch_url_network_with(
    client: &crate::transport::Client,
    url: &str,
    accept: &str,
    label: &str,
    max_bytes: u64,
    stall: std::time::Duration,
) -> Result<Vec<u8>, FetchFailure> {
    use crate::updates::CheckFailure;
    use futures_util::StreamExt;

    // Connecting is bounded on the client and each body read is bounded
    // below, which leaves the gap between them: a server can complete the
    // handshake and then never send a status line. `send()` resolves when
    // the *headers* arrive, so that wait needs the same silence bound —
    // and not a whole-request timeout, which would cut off a large
    // container that is still arriving. That wait includes opening the
    // connection, which over Tor may take longer than the bound allows a
    // direct one.
    let headers_within = stall + client.connection_allowance();
    let resp = match crate::rt::timeout(
        headers_within,
        client.get(url).header("Accept", accept).send(),
    )
    .await
    {
        Ok(sent) => sent.map_err(|e| {
            let malformed = e.is_builder() || e.target_refusal().is_some();
            let reason = crate::error::request_error_text(e);
            let message = format!("GET {label}: {reason}");
            if malformed {
                FetchFailure::Refused(message)
            } else {
                FetchFailure::Unanswered {
                    cause: CheckFailure::Unreachable { reason },
                    message,
                }
            }
        })?,
        Err(_) => {
            return Err(FetchFailure::Unanswered {
                cause: CheckFailure::Silent {
                    seconds: headers_within.as_secs(),
                },
                message: format!("{label} sent no response headers within {headers_within:?}"),
            });
        }
    };
    let status = resp.status();

    if let Some(claimed) = resp.content_length()
        && claimed > max_bytes
    {
        return Err(FetchFailure::Refused(format!(
            "{label} is {claimed} bytes, more than the {max_bytes} this will read"
        )));
    }

    let mut bytes: Vec<u8> = Vec::new();
    let mut stream = resp.bytes_stream();
    loop {
        // A server that accepts the connection and then says nothing is
        // indistinguishable from a slow one, right up until it never
        // finishes. The bound is per read rather than overall: a large
        // container on a slow link keeps arriving, and only silence is
        // grounds to give up.
        let next = match crate::rt::timeout(stall, stream.next()).await {
            Ok(next) => next,
            Err(_) => {
                return Err(FetchFailure::Unanswered {
                    cause: CheckFailure::Silent {
                        seconds: stall.as_secs(),
                    },
                    message: format!("{label} stopped sending for {stall:?}"),
                });
            }
        };
        let Some(chunk) = next else { break };
        let chunk = chunk.map_err(|e| {
            let reason = crate::error::request_error_text(e);
            FetchFailure::Unanswered {
                message: format!("reading {label} body: {reason}"),
                cause: CheckFailure::Unreachable { reason },
            }
        })?;
        if bytes.len() as u64 + chunk.len() as u64 > max_bytes {
            return Err(FetchFailure::Refused(format!(
                "{label} is larger than the {max_bytes} bytes this will read"
            )));
        }
        bytes.extend_from_slice(&chunk);
    }

    if !status.is_success() {
        let message = format!("{label} returned HTTP {} ({})", status, excerpt(&bytes));
        // A 404 or 410 is the server answering that the file is not there.
        // Anything else is the server failing to answer — an outage, a rate
        // limit, a wall in front of it — which says nothing about the file.
        return Err(
            if status == http::StatusCode::NOT_FOUND || status == http::StatusCode::GONE {
                FetchFailure::Missing(message)
            } else {
                FetchFailure::Unanswered {
                    cause: CheckFailure::Status {
                        status: status.as_u16(),
                    },
                    message,
                }
            },
        );
    }
    Ok(bytes)
}

pub(crate) fn build_http_client(
    transport: &crate::transport::Transport,
    via: crate::transport::Via,
) -> Result<crate::transport::Client, AppError> {
    crate::transport::update_client(transport, via)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn unwrap_err(r: Result<ReleaseIndex, NoUpdateOrError>) -> AppError {
        match r {
            Err(NoUpdateOrError::Error(e)) => e,
            Err(NoUpdateOrError::NoUpdate) => panic!("expected Error, got NoUpdate"),
            Ok(_) => panic!("expected Error, got Ok"),
        }
    }

    fn is_no_update(r: &Result<ReleaseIndex, NoUpdateOrError>) -> bool {
        matches!(r, Err(NoUpdateOrError::NoUpdate))
    }

    fn release_json(version: &str, previous_commit: Option<&str>) -> Vec<u8> {
        let prev = match previous_commit {
            Some(c) => {
                format!(r#""previous_release": {{"version": "1.0.0", "git_commit": "{c}"}},"#)
            }
            None => String::new(),
        };
        let schema = 5;
        let hash = "a".repeat(64);
        format!(
            r#"{{
                "schema_version": {schema},
                "version": "{version}",
                "git_commit": "9c3a000000000000000000000000000000000001",
                "git_tag": "v{version}",
                "released_at": "2026-05-26T17:00:00Z",
                {prev}
                "artifact_manifest": {{
                    "url": "https://example/m.json",
                    "sigstore_bundle_url": "https://example/m.json.sigstore"
                }},
                "human_attestations": [{{
                    "attestant_id": "mike-prince",
                    "url": "https://example/a.json",
                    "bundle_url": "https://example/a.bundle.json",
                    "ml_dsa_87_signature_url": "https://example/a.ml-dsa-87.sig"
                }}],
                "artifacts": {{}},
                "transition": {{
                    "artifact_manifest_sha256": "{hash}",
                    "required_policy_sha256": "{hash}",
                    "installed_policy_sha256": "{hash}"
                }},
                "release_signatures": [{{
                    "url": "https://example/r.bundle.json",
                    "ml_dsa_87_signature_url": "https://example/r.ml-dsa-87.sig"
                }}]
            }}"#
        )
        .into_bytes()
    }

    #[test]
    fn no_update_when_latest_equals_installed() {
        let bytes = release_json("1.0.0", None);
        let r = parse_and_gate_release(&bytes, "1.0.0");
        assert!(is_no_update(&r));
    }

    #[test]
    fn no_update_when_latest_older_than_installed() {
        let bytes = release_json("0.9.0", None);
        let r = parse_and_gate_release(&bytes, "1.0.0");
        assert!(is_no_update(&r));
    }

    /// A schema the build does not accept is refused for its schema, before
    /// the document is read as any shape: an older schema's release as
    /// much as a newer one's.
    #[test]
    fn a_release_of_another_schema_is_refused_by_its_declared_schema() {
        for schema in [4, 7] {
            let mut value: serde_json::Value = serde_json::from_slice(&release_json(
                "1.1.0",
                Some("aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"),
            ))
            .unwrap();
            value["schema_version"] = schema.into();
            value["a_field_no_schema_defines"] = true.into();
            let err = unwrap_err(parse_and_gate_release(
                &serde_json::to_vec(&value).unwrap(),
                "1.0.0",
            ));
            assert!(
                err.to_string().contains("not in the supported set"),
                "{schema}: {err}"
            );
        }
    }

    #[test]
    fn rejects_unsupported_schema_version() {
        let bytes = br#"{
            "schema_version": 99,
            "version": "1.1.0",
            "git_commit": "9c3a000000000000000000000000000000000001",
            "git_tag": "v1.1.0",
            "released_at": "2026-05-26T17:00:00Z",
            "artifact_manifest": {"url":"x","sigstore_bundle_url":"x"},
            "human_attestations": [{"attestant_id":"x","url":"x","bundle_url":"x"}]
        }"#
        .to_vec();
        let err = unwrap_err(parse_and_gate_release(&bytes, "1.0.0"));
        let msg = format!("{err}");
        assert!(msg.contains("schema_version"), "got: {msg}");
    }

    /// The fetch path, against the threat model it actually has: every URL
    /// it is given comes out of an unsigned index, so "hostile" is the
    /// ordinary case rather than the exotic one.
    mod fetching {
        use super::*;

        #[tokio::test(flavor = "multi_thread")]
        async fn refuses_a_body_larger_than_the_ceiling() {
            let server = wiremock::MockServer::start().await;
            wiremock::Mock::given(wiremock::matchers::any())
                .respond_with(wiremock::ResponseTemplate::new(200).set_body_bytes(vec![0u8; 4096]))
                .mount(&server)
                .await;

            let client = build_http_client(
                &crate::transport::Transport::default(),
                crate::transport::Via::Native,
            )
            .unwrap();
            let err = fetch_url_network(&client, &format!("{}/big", server.uri()), "a payload", 64)
                .await
                .expect_err("an oversized body must be refused");
            let msg = format!("{err}");
            assert!(
                msg.contains("larger than") || msg.contains("more than"),
                "got: {msg}"
            );
        }

        #[tokio::test(flavor = "multi_thread")]
        async fn refuses_an_oversized_body_before_reading_it() {
            // The claim is the server's, so it is only ever grounds to
            // refuse early — never grounds to stop counting.
            let server = wiremock::MockServer::start().await;
            wiremock::Mock::given(wiremock::matchers::any())
                .respond_with(wiremock::ResponseTemplate::new(200).set_body_bytes(vec![0u8; 4096]))
                .mount(&server)
                .await;

            let client = build_http_client(
                &crate::transport::Transport::default(),
                crate::transport::Via::Native,
            )
            .unwrap();
            let err =
                fetch_url_network(&client, &format!("{}/big", server.uri()), "a payload", 100)
                    .await
                    .expect_err("an oversized body must be refused");
            assert!(format!("{err}").contains("4096") || format!("{err}").contains("100"));
        }

        #[tokio::test(flavor = "multi_thread")]
        async fn a_credential_in_the_url_stays_out_of_the_error() {
            let server = wiremock::MockServer::start().await;
            wiremock::Mock::given(wiremock::matchers::any())
                .respond_with(wiremock::ResponseTemplate::new(404).set_body_string("nope"))
                .mount(&server)
                .await;

            let url = format!(
                "{}/asset.zip?X-Amz-Signature=SUPERSECRETTOKEN",
                server.uri()
            );
            let err = fetch_url_network(&client_for_test(), &url, "a payload", 1024)
                .await
                .expect_err("a 404 is an error");
            let msg = format!("{err}");
            assert!(
                !msg.contains("SUPERSECRETTOKEN"),
                "a redirect can leave a credential in a URL, and this text is rendered: {msg}"
            );
        }

        #[tokio::test(flavor = "multi_thread")]
        async fn a_credential_stays_out_of_a_transport_error_too() {
            // Nothing listening: the failure comes from reqwest itself,
            // which attaches the URL to its own `Display`.
            let url = "http://127.0.0.1:1/asset.zip?X-Amz-Signature=SUPERSECRETTOKEN";
            let err = fetch_url_network(&client_for_test(), url, "a payload", 1024)
                .await
                .expect_err("a closed port is an error");
            let msg = format!("{err}");
            assert!(!msg.contains("SUPERSECRETTOKEN"), "got: {msg}");
            assert!(!msg.contains("127.0.0.1"), "got: {msg}");
        }

        /// A body with **no** `Content-Length`, which is the case the
        /// running count exists for: the early check is a courtesy the
        /// server may decline to make possible, so the bound that matters
        /// is the one applied while reading.
        #[tokio::test(flavor = "multi_thread")]
        async fn refuses_an_unbounded_chunked_body() {
            use tokio::io::AsyncWriteExt;

            let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
            let addr = listener.local_addr().unwrap();
            tokio::spawn(async move {
                if let Ok((mut socket, _)) = listener.accept().await {
                    // Read the request first; hyper will not accept a
                    // response that arrives before it has sent one.
                    use tokio::io::AsyncReadExt;
                    let mut scratch = [0u8; 2048];
                    let _ = socket.read(&mut scratch).await;
                    let _ = socket
                        .write_all(b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n")
                        .await;
                    // Keep sending; a reader without a bound never stops.
                    let chunk = format!("{:x}\r\n{}\r\n", 4096, "A".repeat(4096));
                    for _ in 0..64 {
                        if socket.write_all(chunk.as_bytes()).await.is_err() {
                            return;
                        }
                    }
                }
            });

            let url = format!("http://{addr}/asset.zip");
            let err = fetch_url_network(&client_for_test(), &url, "a payload", 1024)
                .await
                .expect_err("a chunked body past the ceiling must be refused");
            let msg = format!("{err}");
            assert!(msg.contains("larger than"), "got: {msg}");
        }

        /// Accept the connection, then say nothing. Without a bound this
        /// never returns — the failure mode is a hang, so the assertion
        /// that matters is that it comes back at all.
        #[tokio::test(flavor = "multi_thread")]
        async fn refuses_a_transfer_that_goes_quiet() {
            use tokio::io::AsyncWriteExt;

            let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
            let addr = listener.local_addr().unwrap();
            tokio::spawn(async move {
                if let Ok((mut socket, _)) = listener.accept().await {
                    use tokio::io::AsyncReadExt;
                    let mut scratch = [0u8; 2048];
                    let _ = socket.read(&mut scratch).await;
                    let _ = socket
                        .write_all(b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n")
                        .await;
                    // Headers, then silence.
                    std::future::pending::<()>().await;
                }
            });

            // The one bound covers the headers' arrival as well as the body's
            // silence, so it leaves a loaded machine room to connect and read
            // the peer's headers: only the silence after them runs it out.
            let url = format!("http://{addr}/asset.zip");
            let err = fetch_url_network_with(
                &client_for_test(),
                &url,
                "application/octet-stream",
                "a payload",
                1024,
                std::time::Duration::from_secs(2),
            )
            .await
            .expect_err("a silent transfer must not be waited on forever");
            assert!(format!("{err}").contains("stopped sending"), "got: {err}");
        }

        /// Headers that never arrive. The handshake completes, so the
        /// connect bound is satisfied and the body bound never gets a
        /// chance to apply — this is the gap between the two.
        #[tokio::test(flavor = "multi_thread")]
        async fn refuses_a_server_that_never_sends_headers() {
            let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
            let addr = listener.local_addr().unwrap();
            tokio::spawn(async move {
                if let Ok((socket, _)) = listener.accept().await {
                    // Accept, read nothing, answer nothing, hold it open.
                    let _held = socket;
                    std::future::pending::<()>().await;
                }
            });

            let url = format!("http://{addr}/asset.zip");
            let err = fetch_url_network_with(
                &client_for_test(),
                &url,
                "application/octet-stream",
                "a payload",
                1024,
                std::time::Duration::from_millis(200),
            )
            .await
            .expect_err("a server that never answers must not be waited on forever");
            assert!(
                format!("{err}").contains("no response headers"),
                "got: {err}"
            );
        }

        /// A failed response is a diagnostic. Repeating a hostile one back
        /// whole is a second allocation of whatever it felt like sending —
        /// and invalid UTF-8 grows on the way.
        #[tokio::test(flavor = "multi_thread")]
        async fn quotes_only_an_excerpt_of_a_failure_body() {
            let server = wiremock::MockServer::start().await;
            wiremock::Mock::given(wiremock::matchers::any())
                .respond_with(
                    wiremock::ResponseTemplate::new(500).set_body_bytes(vec![0xffu8; 200_000]),
                )
                .mount(&server)
                .await;

            let err = fetch_url_network_with(
                &client_for_test(),
                &format!("{}/asset.zip", server.uri()),
                "application/octet-stream",
                "a payload",
                1_000_000,
                std::time::Duration::from_secs(5),
            )
            .await
            .expect_err("HTTP 500 is an error");
            let msg = format!("{err}");
            assert!(msg.contains("500"), "got: {msg}");
            assert!(
                msg.len() < 4096,
                "a failure message must not carry the body back: {} bytes",
                msg.len()
            );
        }

        fn client_for_test() -> crate::transport::Client {
            build_http_client(
                &crate::transport::Transport::default(),
                crate::transport::Via::Native,
            )
            .unwrap()
        }
    }

    /// Both halves of the artifact-index rotation, on the shape a release
    /// declares rather than on the shape this build would prefer.
    ///
    /// Between the release that accepts schema 2 and the release that
    /// emits it, both shapes are authentic — but a document that declares
    /// one and carries the other is neither, and reading it as whichever
    /// it resembles would make the version number decorative.
    mod artifact_index_rotation {
        use super::*;

        fn release(schema: u32, extra: &str) -> Vec<u8> {
            format!(
                r#"{{
                    "schema_version": {schema},
                    "version": "1.1.0",
                    "git_commit": "9c3a000000000000000000000000000000000001",
                    "git_tag": "v1.1.0",
                    "previous_release": {{"version": "1.0.0", "git_commit": "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"}},
                    "released_at": "2026-05-26T17:00:00Z",
                    "artifact_manifest": {{"url":"x","sigstore_bundle_url":"x"}},
                    "human_attestations": [{{"attestant_id":"x","url":"x","bundle_url":"x"}}]
                    {extra}
                }}"#
            )
            .into_bytes()
        }

        /// The shape rules alone: this build supports none of these
        /// schemas, so the gate refuses them before their shape is read.
        fn shape(bytes: &[u8]) -> Result<ReleaseIndex, AppError> {
            let release: ReleaseIndex = serde_json::from_slice(bytes).unwrap();
            check_schema_shape(&release).map(|()| release)
        }

        const INDEX: &str = r#", "artifacts": {"eidola-gui-macos-universal-zip": {"url": "https://example.com/p.zip"}}"#;

        #[test]
        fn schema_1_without_an_index_is_the_shape_releases_emit_today() {
            let release =
                shape(&release(1, "")).expect("today's emitted shape must keep verifying");
            assert!(release.artifacts.is_none());
        }

        #[test]
        fn schema_2_with_an_index_is_accepted_before_anything_emits_it() {
            let release = shape(&release(2, INDEX))
                .expect("the shape the next rotation emits must already verify");
            assert_eq!(release.artifacts.unwrap().len(), 1);
        }

        #[test]
        fn schema_1_carrying_an_index_is_refused() {
            let err = shape(&release(1, INDEX)).unwrap_err();
            let msg = format!("{err}");
            assert!(msg.contains("only from schema 2 on"), "got: {msg}");
        }

        #[test]
        fn schema_2_without_an_index_is_refused() {
            let err = shape(&release(2, "")).unwrap_err();
            let msg = format!("{err}");
            assert!(msg.contains("carries no `artifacts`"), "got: {msg}");
        }

        #[test]
        fn schema_1_carrying_signature_material_is_refused() {
            let extra = format!(
                r#", "apple_signature_bundle": {{"url": "https://example.com/s.zip", "sha256": "{}"}}"#,
                "a".repeat(64)
            );
            let err = shape(&release(1, &extra)).unwrap_err();
            let msg = format!("{err}");
            assert!(msg.contains("apple_signature_bundle"), "got: {msg}");
        }

        #[test]
        fn schema_2_may_omit_signature_material() {
            // A release with no signed macOS installable publishes none;
            // that is an absence, not an omission.
            shape(&release(2, INDEX)).expect("a release without an envelope must still verify");
        }

        /// The signed-zip entry and the hashes beside both Apple entries
        /// belong to schema 5; a hash that is not a SHA-256 is refused
        /// rather than compared.
        #[test]
        fn the_apple_entries_carry_a_sha256_from_schema_5() {
            let entries = |hash: &str| {
                format!(
                    r#"{INDEX}, "apple_signature_bundle": {{"url": "b", "sha256": "{hash}"}},
                    "apple_shipped_artifact": {{"url": "s", "sha256": "{hash}"}}"#
                )
            };
            let unchained = |release: &mut ReleaseIndex| {
                release.transition = None;
                release.release_signatures = None;
            };
            let mut five: ReleaseIndex =
                serde_json::from_slice(&release(5, &entries(&"a".repeat(64)))).unwrap();
            unchained(&mut five);
            // Only the chain rules object to this unchained document.
            let err = check_schema_shape(&five).unwrap_err();
            assert!(err.to_string().contains("transition"), "got: {err}");

            let mut two: ReleaseIndex =
                serde_json::from_slice(&release(2, &entries(&"a".repeat(64)))).unwrap();
            unchained(&mut two);
            let err = check_schema_shape(&two).unwrap_err();
            assert!(
                err.to_string().contains("apple_shipped_artifact"),
                "got: {err}"
            );

            for bad in [
                "A".repeat(64),
                "a".repeat(63),
                format!("sha256:{}", "a".repeat(57)),
            ] {
                let release: ReleaseIndex =
                    serde_json::from_slice(&release(5, &entries(&bad))).unwrap();
                let err = check_schema_shape(&release).unwrap_err();
                assert!(err.to_string().contains("lowercase hex"), "{bad}: {err}");
            }
        }
    }

    #[test]
    fn rejects_invalid_semver_in_release() {
        let bytes = release_json("not.semver.at.all", None);
        let err = unwrap_err(parse_and_gate_release(&bytes, "1.0.0"));
        let msg = format!("{err}");
        assert!(msg.contains("semver"), "got: {msg}");
    }

    #[test]
    fn rejects_a_pre_release() {
        let bytes = release_json("1.1.0-rc.1", None);
        let err = unwrap_err(parse_and_gate_release(&bytes, "1.0.0"));
        assert!(err.to_string().contains("pre-release"), "got: {err}");
    }

    #[test]
    fn continuity_anchors_on_version_without_an_installed_commit() {
        let bytes = release_json("1.1.0", Some("aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"));
        let release = parse_and_gate_release(&bytes, "1.0.0").unwrap();
        assert_eq!(release.version, "1.1.0");
    }

    #[test]
    fn continuity_requires_the_exact_previous_version() {
        let bytes = release_json("1.1.0", Some("aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"));
        let err = unwrap_err(parse_and_gate_release(&bytes, "1.0.1"));
        assert!(err.to_string().contains("continuity failure"));
    }

    #[test]
    fn continuity_requires_a_predecessor_even_on_first_install() {
        let err = unwrap_err(parse_and_gate_release(
            &release_json("1.1.0", None),
            "1.0.0",
        ));
        assert!(err.to_string().contains("continuity failure"));
    }

    #[test]
    fn release_index_deserializes_minimal_form() {
        let bytes = release_json("0.5.0", None);
        let parsed: ReleaseIndex = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(parsed.schema_version, 5);
        assert_eq!(parsed.version, "0.5.0");
        assert!(parsed.previous_release.is_none());
        assert_eq!(parsed.human_attestations.len(), 1);
    }

    #[test]
    fn min_human_attestations_lives_in_embedded_trust_root() {
        // Threshold is pinned at build time from trust-constants.json, not
        // read from release.json — so a forged release index cannot lower
        // it. The current pin is 1; bumping it is a release-gated event.
        // (Static `const`-block assertion would compile-fail; a runtime
        // check keeps the lint quiet while still pinning the invariant.)
        let pinned = trust_root::MIN_HUMAN_ATTESTATIONS;
        assert!(pinned >= 1, "MIN_HUMAN_ATTESTATIONS must be ≥1");
    }

    #[test]
    fn release_index_with_previous_release() {
        let bytes = release_json("0.5.0", Some("5e1f000000000000000000000000000000000002"));
        let parsed: ReleaseIndex = serde_json::from_slice(&bytes).unwrap();
        let prev = parsed.previous_release.expect("expected previous_release");
        assert_eq!(prev.git_commit, "5e1f000000000000000000000000000000000002");
    }
}

#[cfg(test)]
mod chain_tests;
