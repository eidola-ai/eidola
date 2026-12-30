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
//!
//! ## Expected claims — the concrete set
//!
//! "Expected claims" are made concrete by [`expected_claims`]: claim
//! *types and structure*, never values (digests and measurements
//! legitimately change every release). Derived from the embedded trust
//! root plus the `artifact-manifest.json` schema this build was built
//! against:
//!
//! | Claim key | Expected value | Derivation |
//! |---|---|---|
//! | `manifest.schema_version` | `2 or 3 or 4 or 5 or 6 or 7` | [`SUPPORTED_MANIFEST_SCHEMA_VERSIONS`] — the manifest shapes this module's parser understands; a jump outside the set is a release-gated trust event (`docs/trust-root.md`) |
//! | `enclave.cvm_version` | `platform release with its manifest pinned (VERSION@sha256)` | the embedded trust root pins the paired server's launch identity in the IGVM launch model (`trust_root::server_pin`), which is the launch of one release image |
//! | `enclave.igvm_sha256` | `IGVM image hash (32-byte hex)` | ditto: the image the launch measurement is computed over |
//! | `enclave.platform` | `sev_snp or tdx` | the TEE the server runs in: exactly one of the `sev_snp` and `tdx` blocks, either of which a release may state (the IGVM releases publish every image for both). Derived from which blocks the manifest carries, never from a member of its own |
//! | `enclave.sev_snp.measurement` | `SEV-SNP launch measurement (48-byte hex) or absent` | the `sev_snp` block, whole when present: the launch digest (`trust_root::SERVER_LAUNCH_MEASUREMENT` on an SEV-SNP build) |
//! | `enclave.sev_snp.host_data` | `SEV-SNP HOST_DATA, the config hash (32-byte hex) or absent` | ditto: what binds the server's config, since the digest is the same for every deployment of an image |
//! | `enclave.sev_snp.guest_policy` | `SEV-SNP guest policy (0x-prefixed hex) or absent` | ditto |
//! | `enclave.tdx.mrtd` | `TDX MRTD (48-byte hex) or absent` | the `tdx` block, whole when present: the image's MRTD |
//! | `enclave.tdx.mrconfigid` | `TDX MRCONFIGID, the config hash and 16 zero bytes (48-byte hex) or absent` | ditto: what binds the server's config |
//! | `enclave.tdx.policy` | `TDX machine policy the attesting client compiles or absent` | ditto: the machine policy, held to the verifier's own pin compiler (`tinfoil_verifier::validate_pins`) with the block's MRTD and MRCONFIGID |
//! | `artifacts.eidola-cli` | `oci (linux/amd64)` | [`EXPECTED_ARTIFACTS`] — the artifact set every accepted schema records |
//! | `artifacts.eidola-gui-macos-universal` | `nix (darwin/universal)` | ditto |
//! | `artifacts.eidola-postgres` | `oci (linux/amd64)` | ditto |
//! | `artifacts.eidola-server` | `oci (linux/amd64)` | ditto |
//! | `artifacts.eidola-gui-linux-amd64` | `nix (linux/amd64) or absent` | [`EXPECTED_ARTIFACTS_THROUGH_SCHEMA_2`] — the Linux Nix installable's schema-2 key. Schema 3 records it as `…-nix-amd64` instead, so a manifest declaring 3 must *not* carry it |
//! | `artifacts.eidola-cli-macos-universal` | `nix (darwin/universal) or absent` | [`EXPECTED_ARTIFACTS_THROUGH_SCHEMA_4`] — the standalone macOS CLI archive, recorded through schema 4. Every GUI payload carries the CLI built beside it, so schema 5 records no separate macOS CLI and a manifest declaring 5 must *not* carry it |
//! | `artifacts.eidola-gui-linux-deb-amd64` | `file (linux/amd64) or absent` | [`EXPECTED_ARTIFACTS_SINCE_SCHEMA_3`] — the Debian package a user installs with `apt install ./…`; the `.deb` itself is the hashed byte stream |
//! | `artifacts.eidola-gui-linux-deb-arm64` | `file (linux/arm64) or absent` | ditto, 64-bit ARM |
//! | `artifacts.eidola-gui-linux-nix-amd64` | `nix (linux/amd64) or absent` | ditto — the Linux Nix installable under the name schema 3 gives it |
//! | `artifacts.eidola-gui-macos-universal-zip` | `file (darwin/universal) or absent` | ditto — the macOS unsigned shipping zip |
//! | `artifacts.eidola-server-engine` | `oci (linux/amd64) or absent` | [`EXPECTED_ARTIFACTS_SINCE_SCHEMA_4`] — the inference node's image, the one every Eidola-hosted engine deployment pins by digest |
//! | `artifacts.eidola-cli-linux-static-amd64` | `file (linux/amd64) or absent` | [`EXPECTED_ARTIFACTS_SINCE_SCHEMA_5`] — the static Linux CLI binary, the one file of the `eidola-cli` image, published on its own so a host binary needs no container runtime |
//! | `artifacts.eidola-cli-linux-static-arm64` | `file (linux/arm64) or absent` | ditto, 64-bit ARM: the same client cross-compiled for `aarch64-unknown-linux-musl` by StageX's toolchain, taken out of the image that build produces |
//! | `artifacts.eidola-billing` | `oci (linux/amd64) or absent` | [`EXPECTED_BILLING_IMAGE_SINCE_SCHEMA_5`] — the billing image of schemas 5 and 6, which carried the account service and worker together; outside the attested boundary and recorded so its digest is tied to a reproducible build of the release's source. Bounded on both sides: schema 7 records the two images it splits into instead |
//! | `artifacts.eidola-mobile-android-apk` | `file (android/universal) or absent` | [`EXPECTED_ARTIFACTS_SINCE_SCHEMA_6`] — the Android shell's APK, unsigned: a function of source, which a published signed APK reduces to once its signature is stripped. The signed APK's hash and identity belong in the human attestation |
//! | `artifacts.eidola-mobile-bundle` | `bundle (webview/wasm32) or absent` | ditto — the mobile app bundle: its container's `sha256`, its bundle `digest` (what the shell shows), and every file's path, `size` and `sha256`, read by the one reader the mobile updater uses ([`crate::updater::mobile::row`]) |
//! | `artifacts.eidola-billing-worker` | `oci (linux/amd64) or absent` | [`EXPECTED_ARTIFACTS_SINCE_SCHEMA_7`] — the billing worker's image (with the private support commands), one image per billing binary |
//! | `artifacts.eidola-server-accounts` | `oci (linux/amd64) or absent` | ditto — the account service's image: the account API and the Stripe webhook receiver |
//!
//! The `or absent` rows are the schema-conditional half: absent from the
//! older manifests this build also accepts, required of any manifest
//! declaring the schema that introduced them — and, for the retiring row,
//! the reverse. The
//! retiring row is bounded on both sides, because a row that stops being
//! recorded also started somewhere: below the oldest schema this build
//! accepts it gets no verdict at all, since the artifact set of a shape
//! this module never understood is not something it can report on.
//!
//! An attested manifest produces its own claim list via
//! [`attested_claims`]: a claim disappears when the field is absent, gains
//! a `present but malformed …` value when its shape is wrong, and
//! unrecognized manifest fields / artifact entries / artifact types /
//! artifact-row fields surface as extra claims. Row fields are an exact
//! set per type, never a minimum — an added per-row field is a claim
//! nobody reviewed. Any delta between the two lists — missing,
//! extra, or changed — is `ClaimsChanged`.
//!
//! Whether a field or a whole row is *required* can depend on the schema
//! the manifest declares. `archiveSha256` arrived with schema 2 and is
//! mandatory from there on — it is the only artifact hash a user can check
//! without Nix, so a schema-2 manifest that drops it has weakened the claim
//! and reads as `ClaimsChanged`. Schema-1 rows legitimately have none. Whole
//! rows arrive the same way with schema 3 — and one *leaves* the same way,
//! because schema 3 renames the Linux Nix installable's key rather than
//! adding to it. A rename is two schema-conditional rows, one arriving and
//! one retiring, so that each spelling is expected exactly under the schema
//! that records it. Schema 5 moves the command-line client the same way
//! without a rename: the standalone macOS CLI archive, which every GUI
//! payload makes redundant, retires, and the static Linux CLI arrives as a
//! file of its own for each architecture — one retiring row and two
//! arriving rows, each held to the schema a manifest declares. The billing
//! image arrives at schema 5 too, as a slice of its own. Schema 6 adds the
//! mobile app's two rows, one of them of a type of its own (`bundle`), whose
//! nested file listing is held to an exact shape like every row's fields.
//! Schema 7 splits the billing image in two, one image per binary: its row
//! retires and two arrive. The retiring row also arrived at a schema this
//! build accepts, so it is held to both bounds at once.
//!
//! That two-sided tolerance is the shape of every manifest schema rotation:
//! a build **accepts** the new schema one release before any release
//! **emits** it (`releases/README.md`), so between those releases this
//! module must read the old and the new shape as equally authentic — while
//! still refusing a manifest that declares the new schema and omits what
//! that schema promises, *or* records a row the schema it declares does
//! not have yet. Tolerance runs in one direction only: the shape a
//! manifest announces is the shape it is held to.

use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use crate::error::AppError;
use crate::trust_root;
use crate::updater;

/// `artifact-manifest.json` `schema_version` values this build can parse
/// structurally. Distinct from `trust_root::SUPPORTED_RELEASE_SCHEMA_VERSIONS`
/// (which pins `release.json`, the install pipeline's index); this pins the
/// manifest shape [`attested_claims`] walks. A version outside this set is a
/// *claims change* (authentic but unintelligible to this build), not a
/// verification failure.
pub const SUPPORTED_MANIFEST_SCHEMA_VERSIONS: &[u32] = &[2, 3, 4, 5, 6, 7];

/// The schema the current artifact set was introduced at:
/// [`EXPECTED_ARTIFACTS_SINCE_SCHEMA_3`] rows become required at it, and
/// [`EXPECTED_ARTIFACTS_THROUGH_SCHEMA_2`] rows retire at it. Named once so
/// requirement, retirement and tolerance cannot drift apart.
const ARTIFACT_SET_SCHEMA: u64 = 3;

/// The schema the inference node's image arrives at:
/// [`EXPECTED_ARTIFACTS_SINCE_SCHEMA_4`] rows become required at it.
const ENGINE_IMAGE_SCHEMA: u64 = 4;

/// The schema the command-line client's artifact set takes its current shape
/// at: [`EXPECTED_ARTIFACTS_SINCE_SCHEMA_5`] rows become required at it, and
/// [`EXPECTED_ARTIFACTS_THROUGH_SCHEMA_4`] rows retire at it.
const CLI_ARTIFACT_SET_SCHEMA: u64 = 5;

/// The schema the billing image arrives at:
/// [`EXPECTED_BILLING_IMAGE_SINCE_SCHEMA_5`] rows become required at it.
/// Its own name although it equals [`CLI_ARTIFACT_SET_SCHEMA`]: the two
/// slices share a schema, not a reason.
const BILLING_IMAGE_SCHEMA: u64 = 5;

/// The schema the billing image splits at, one image per binary:
/// [`EXPECTED_ARTIFACTS_SINCE_SCHEMA_7`] rows become required at it, and
/// [`EXPECTED_BILLING_IMAGE_SINCE_SCHEMA_5`] rows retire at it.
const BILLING_SPLIT_SCHEMA: u64 = 7;

/// The schema the mobile app's artifacts arrive at:
/// [`EXPECTED_ARTIFACTS_SINCE_SCHEMA_6`] rows become required at it. The
/// mobile updater reads the bundle row from a manifest declaring it or later
/// (`crate::updater::mobile`).
pub(crate) const MOBILE_ARTIFACT_SET_SCHEMA: u64 = 6;

/// The artifact entries every accepted `artifact-manifest.json` records, as
/// `(name, type, platform)`. Structure only — digests / narHashes /
/// archiveSha256 are values and legitimately change every release.
pub const EXPECTED_ARTIFACTS: &[(&str, &str, &str)] = &[
    ("eidola-cli", "oci", "linux/amd64"),
    ("eidola-gui-macos-universal", "nix", "darwin/universal"),
    ("eidola-postgres", "oci", "linux/amd64"),
    // The gateway image (`ghcr.io/eidola-ai/eidola-server-gateway`). The key
    // is deliberately not the crate's name: changing it is an artifact-set
    // rotation like the Linux Nix row's, not a rename in place.
    ("eidola-server", "oci", "linux/amd64"),
];

/// Artifact entries schema 3 adds:
///
/// * the macOS unsigned shipping zip, whose `sha256` is the identity of the
///   container a signed release is built from;
/// * the Linux Nix installable under its narrowed name — `eidola-gui-linux-nix-amd64`
///   rather than `eidola-gui-linux-amd64`, which used to imply "the Linux
///   GUI" and is now one of two Linux installables (the schema-2 spelling
///   retires in [`EXPECTED_ARTIFACTS_THROUGH_SCHEMA_2`]);
/// * the Debian packages, one per architecture. Each is `type: "file"`
///   because the `.deb` a user downloads *is* the byte stream its hash
///   covers — no Nix and no unpacking between the download and
///   `sha256sum` — the same reading the shipping zip gets.
///
/// Kept separate from [`EXPECTED_ARTIFACTS`] because this build accepts both
/// schemas: a schema-2 manifest legitimately has none of these rows, and only
/// a manifest declaring schema 3 or later is required to carry them. When 2
/// leaves [`SUPPORTED_MANIFEST_SCHEMA_VERSIONS`] they become unconditionally
/// required, with no further edit here.
pub const EXPECTED_ARTIFACTS_SINCE_SCHEMA_3: &[(&str, &str, &str)] = &[
    ("eidola-gui-linux-deb-amd64", "file", "linux/amd64"),
    ("eidola-gui-linux-deb-arm64", "file", "linux/arm64"),
    ("eidola-gui-linux-nix-amd64", "nix", "linux/amd64"),
    ("eidola-gui-macos-universal-zip", "file", "darwin/universal"),
];

/// Artifact entries schema 3 *retires*: the Linux Nix installable's old key,
/// which schema 3 records as `eidola-gui-linux-nix-amd64` instead.
///
/// The mirror image of [`EXPECTED_ARTIFACTS_SINCE_SCHEMA_3`], and it exists
/// for the same reason: a rename is not an addition, so accepting both
/// schemas means accepting both spellings — each only under the schema that
/// records it. A schema-2 manifest without this row has dropped an artifact;
/// a schema-3 manifest carrying it has recorded one its own schema does not
/// have. Symmetric self-tightening: the row disappears from the expected set
/// entirely once 2 leaves [`SUPPORTED_MANIFEST_SCHEMA_VERSIONS`], with no
/// further edit here.
pub const EXPECTED_ARTIFACTS_THROUGH_SCHEMA_2: &[(&str, &str, &str)] =
    &[("eidola-gui-linux-amd64", "nix", "linux/amd64")];

/// Artifact entries schema 4 adds: the inference node's OCI image
/// (`ghcr.io/eidola-ai/eidola-server-engine`), the image every Eidola-hosted
/// engine deployment pins by digest in its measured config. The gateway's
/// own measurement already binds those pins; this row is what ties the
/// digest to a reproducible build of the release's source, the way
/// `eidola-server` does for the gateway.
///
/// The same tolerance as [`EXPECTED_ARTIFACTS_SINCE_SCHEMA_3`], one schema
/// later: absent from every manifest declaring an older schema, required
/// of any declaring 4 or later, and unconditional once no older schema is
/// accepted.
pub const EXPECTED_ARTIFACTS_SINCE_SCHEMA_4: &[(&str, &str, &str)] =
    &[("eidola-server-engine", "oci", "linux/amd64")];

/// Artifact entries schema 5 adds: the static Linux CLI, published as the
/// one file it is, for each architecture. The amd64 binary is the one the
/// `eidola-cli` image carries; the arm64 binary is the same client
/// cross-compiled by the same StageX toolchain into an image of its own
/// that is never published (`oci/eidola-cli-arm64/Containerfile`). Each is
/// extracted from its image and hashed (`scripts/artifact-manifest.sh
/// extract-cli --arch …`), so a user installing a host binary needs neither
/// a container runtime nor a registry. `type: "file"` for the reason the
/// `.deb` is: the download *is* the byte stream its hash covers. The keys
/// say `static` because the CLI also ships inside every Linux GUI payload,
/// and an unqualified `eidola-cli-linux-<arch>` would imply it ships once.
///
/// The same tolerance as [`EXPECTED_ARTIFACTS_SINCE_SCHEMA_3`], two schemas
/// later.
pub const EXPECTED_ARTIFACTS_SINCE_SCHEMA_5: &[(&str, &str, &str)] = &[
    ("eidola-cli-linux-static-amd64", "file", "linux/amd64"),
    ("eidola-cli-linux-static-arm64", "file", "linux/arm64"),
];

/// Artifact entries schema 5 *retires*: the standalone macOS CLI archive.
/// Every GUI payload carries the CLI built from the same source as the app
/// (`Contents/MacOS/eidola-cli` in the macOS `.app`), so a separate macOS
/// build is a further copy of the same client that could only drift from
/// it.
///
/// The same two-sided reading as [`EXPECTED_ARTIFACTS_THROUGH_SCHEMA_2`]: a
/// manifest declaring schema 2, 3 or 4 without this row has dropped an
/// artifact, one declaring 5 with it has recorded an artifact its schema
/// does not have, and the row leaves the expected set once 4 leaves
/// [`SUPPORTED_MANIFEST_SCHEMA_VERSIONS`].
pub const EXPECTED_ARTIFACTS_THROUGH_SCHEMA_4: &[(&str, &str, &str)] =
    &[("eidola-cli-macos-universal", "nix", "darwin/universal")];

/// The other slice schema 5 adds: the billing image
/// (`ghcr.io/eidola-ai/eidola-billing`), which carries the account service and
/// the billing worker together. It runs outside the attested boundary and
/// nothing pins it; the row is what ties a published digest to a
/// reproducible build of the release's source, the way `eidola-server` does
/// for the gateway.
///
/// The same tolerance as [`EXPECTED_ARTIFACTS_SINCE_SCHEMA_5`], at the same
/// schema, and the retirement [`EXPECTED_ARTIFACTS_THROUGH_SCHEMA_4`] has, at
/// [`BILLING_SPLIT_SCHEMA`]: recorded by schemas 5 and 6 only, so it sits in
/// both [`ARRIVING_ARTIFACTS`] and [`RETIRING_ARTIFACTS`].
pub const EXPECTED_BILLING_IMAGE_SINCE_SCHEMA_5: &[(&str, &str, &str)] =
    &[("eidola-billing", "oci", "linux/amd64")];

/// Artifact entries schema 6 adds: the mobile app.
///
/// * The app bundle the shells boot (`eidola-mobile` for wasm32, with its
///   page), `type: "bundle"`: the sha256 of the container it is published
///   in, the bundle digest the shell shows in its own sheet, and every file
///   with its length and sha256 (`crate::updater::mobile::row`). The mobile
///   updater checks every byte it hands the shell against that listing.
/// * The Android shell's APK, **unsigned**, `type: "file"`: a function of
///   the source, the bundle and the pinned build tools
///   (`mobile/android/repro.sh`). The APK a user installs is signed, and the
///   signature depends on a key, so its hash and signing identity belong in
///   the human attestation, as the macOS envelope's do; stripping the
///   signature (`mobile/android/tools/strip_apk_signature.py`) gives back
///   exactly these bytes. `android/universal`: it carries no native code.
///
/// The iOS shell has no row: Apple re-signs and encrypts what the App Store
/// distributes, so no installed binary can be compared with a build.
///
/// The same tolerance as [`EXPECTED_ARTIFACTS_SINCE_SCHEMA_3`], three
/// schemas later.
pub const EXPECTED_ARTIFACTS_SINCE_SCHEMA_6: &[(&str, &str, &str)] = &[
    ("eidola-mobile-android-apk", "file", "android/universal"),
    (
        crate::updater::mobile::row::BUNDLE_KEY,
        crate::updater::mobile::row::BUNDLE_TYPE,
        crate::updater::mobile::row::BUNDLE_PLATFORM,
    ),
];

/// Artifact entries schema 7 adds: the billing image split in two, one image
/// per binary, as the gateway and the engine node each have their own. The
/// account service's (`ghcr.io/eidola-ai/eidola-server-accounts`: the account
/// API and the Stripe webhook receiver) and the billing worker's
/// (`ghcr.io/eidola-ai/eidola-billing-worker`, which also carries the private
/// support commands). Like the image they replace, both run outside the
/// attested boundary and nothing pins them.
///
/// The same tolerance as [`EXPECTED_ARTIFACTS_SINCE_SCHEMA_3`], four schemas
/// later.
pub const EXPECTED_ARTIFACTS_SINCE_SCHEMA_7: &[(&str, &str, &str)] = &[
    ("eidola-billing-worker", "oci", "linux/amd64"),
    ("eidola-server-accounts", "oci", "linux/amd64"),
];

/// One slice of the artifact set, as `(name, type, platform)` rows.
type ArtifactRows = &'static [(&'static str, &'static str, &'static str)];

/// Every arriving slice of the artifact set, with the schema it is recorded
/// from. One table, so the expected side and the attested side cannot
/// disagree about where a row starts.
const ARRIVING_ARTIFACTS: &[(u64, ArtifactRows)] = &[
    (ARTIFACT_SET_SCHEMA, EXPECTED_ARTIFACTS_SINCE_SCHEMA_3),
    (ENGINE_IMAGE_SCHEMA, EXPECTED_ARTIFACTS_SINCE_SCHEMA_4),
    (CLI_ARTIFACT_SET_SCHEMA, EXPECTED_ARTIFACTS_SINCE_SCHEMA_5),
    (BILLING_IMAGE_SCHEMA, EXPECTED_BILLING_IMAGE_SINCE_SCHEMA_5),
    (
        MOBILE_ARTIFACT_SET_SCHEMA,
        EXPECTED_ARTIFACTS_SINCE_SCHEMA_6,
    ),
    (BILLING_SPLIT_SCHEMA, EXPECTED_ARTIFACTS_SINCE_SCHEMA_7),
];

/// Every retiring slice, with the first schema that no longer records it.
/// A slice that also arrives ([`ARRIVING_ARTIFACTS`]) is recorded from its
/// arrival up to its retirement ([`recorded_range`]).
const RETIRING_ARTIFACTS: &[(u64, ArtifactRows)] = &[
    (ARTIFACT_SET_SCHEMA, EXPECTED_ARTIFACTS_THROUGH_SCHEMA_2),
    (CLI_ARTIFACT_SET_SCHEMA, EXPECTED_ARTIFACTS_THROUGH_SCHEMA_4),
    (BILLING_SPLIT_SCHEMA, EXPECTED_BILLING_IMAGE_SINCE_SCHEMA_5),
];

/// The schema a conditional row arrives at, if it arrives in
/// [`ARRIVING_ARTIFACTS`].
fn arrival(name: &str) -> Option<u64> {
    boundary(ARRIVING_ARTIFACTS, name)
}

/// The first schema that no longer records a conditional row, if it retires
/// in [`RETIRING_ARTIFACTS`].
fn retirement(name: &str) -> Option<u64> {
    boundary(RETIRING_ARTIFACTS, name)
}

fn boundary(table: &[(u64, ArtifactRows)], name: &str) -> Option<u64> {
    table
        .iter()
        .find(|(_, rows)| rows.iter().any(|(n, _, _)| *n == name))
        .map(|(schema, _)| *schema)
}

/// Whether schema `v` records the conditional row `name`: from its arrival
/// (if any) up to, not including, its retirement (if any).
fn recorded_range(name: &str, v: u64) -> bool {
    arrival(name).is_none_or(|since| v >= since) && retirement(name).is_none_or(|until| v < until)
}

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

/// Why a check reached no verdict, for a surface that speaks the reader's
/// language to word. Every `reason` is the system's own, to be quoted.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum CheckFailure {
    /// The request got no answer, or its answer broke off.
    Unreachable { reason: String },
    /// The server was silent for this long.
    Silent { seconds: u64 },
    /// The server answered with an error status.
    Status { status: u16 },
    /// What answered is not a release feed this build can read.
    Unreadable,
    /// Tor carries this app's requests and could not be set up.
    TorSetup { reason: String },
    /// The SOCKS pool carries this app's requests and holds no proxy.
    NoProxies,
    /// The client that asks could not be made ready.
    Setup { reason: String },
    /// Anything else, in the words of the result's `message`.
    #[default]
    #[serde(other)]
    Other,
}

impl CheckFailure {
    /// What kept the updater's client from being made ready
    /// (`Inner::update_client`).
    pub(crate) fn of_client(error: &crate::error::AppError) -> Self {
        use crate::error::AppError;
        match error {
            AppError::Tor { failure } => Self::TorSetup {
                reason: match failure {
                    crate::tor::TorFailure::Setup { message } => message.clone(),
                    other => other.to_string(),
                },
            },
            AppError::Socks {
                failure: crate::socks::SocksFailure::EmptyPool,
            } => Self::NoProxies,
            AppError::Database { message } | AppError::Update { message } => Self::Setup {
                reason: message.clone(),
            },
            other => Self::Setup {
                reason: other.to_string(),
            },
        }
    }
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

/// Display data for a fully authenticated release inventory. The verifier
/// also returns this on insufficient complete claims, without an install path.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReleaseReview {
    pub ci: ManifestSignature,
    pub attestations: Vec<crate::updater::VerifiedAttestation>,
    pub required: u32,
    pub eligible: Vec<String>,
    pub release_signers: Vec<String>,
    pub notes: String,
    pub privacy_sha256: String,
    pub previous_commit: Option<String>,
    /// SHA-256 of the exact signed release statement including the inventory.
    pub digest: String,
}

/// Verified signing context. A manifest signature says nothing about
/// which machine built the artifacts or whether CI reproduced them.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ManifestSignature {
    pub identity: String,
    pub issuer: String,
    pub source_commit: String,
    pub environment: String,
    pub invocation: Option<String>,
    pub rekor_log_index: u64,
    pub manifest_sha256: String,
}

impl ReleaseReview {
    pub fn complete(&self) -> usize {
        self.attestations
            .iter()
            .filter(|a| a.unaffirmed.is_empty())
            .count()
    }

    pub(crate) fn blocked_reason(&self) -> String {
        let mut message = format!(
            "Self-update blocked. Only {} of {} required complete attestations.\n{}",
            self.complete(),
            self.required,
            self.notes
        );
        for att in &self.attestations {
            for claim in &att.unaffirmed {
                message.push_str(&format!(
                    "\nKey {} did not affirm {}. ",
                    att.fingerprint_hex, claim.claim_id,
                ));
                if let Some(note) = &claim.note {
                    message.push_str("Signed note\n");
                    message.push_str(note);
                } else {
                    message.push_str("No note provided.");
                }
            }
        }
        message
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

/// One structural claim — `key` identifies it, `value` describes its
/// type/shape (never a digest or measurement value).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Claim {
    pub key: String,
    pub value: String,
}

/// Side-by-side material for the claims-changed state: the full expected
/// and attested claim lists plus the computed differences.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ClaimsComparison {
    pub expected: Vec<Claim>,
    pub attested: Vec<Claim>,
    /// Rows where the two sides differ. Empty deltas never reach the UI —
    /// an empty diff is `UpdateAvailable`.
    pub deltas: Vec<ClaimDelta>,
}

/// A differing manifest row has `None` on a side where a field is absent.
/// An `unaffirmed/<key>/<claim>` row records an omitted claim. Its
/// `attested` field contains the signer's note, if any.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ClaimDelta {
    pub key: String,
    pub expected: Option<String>,
    pub attested: Option<String>,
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
pub const VERDICT_RULES: u32 = 8;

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
    pub expected_claims: Vec<Claim>,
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
    let evidence = match updater::discover_next_release(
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
        Ok(updater::Discovery::Next { evidence, .. }) => *evidence,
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

    // ── claims: structural comparison against the expected set ──────────
    let manifest_value: serde_json::Value =
        serde_json::from_slice(&evidence.manifest_bytes).unwrap_or(serde_json::Value::Null);
    let attested = attested_claims(&manifest_value);
    let mut deltas = compare_claims(&ctx.expected_claims, &attested);
    deltas.extend(evidence.summary.omission_deltas());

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
        comparison: ClaimsComparison {
            expected: ctx.expected_claims.clone(),
            attested,
            deltas,
        },
    }
}

// ---------------------------------------------------------------------------
// Claims — expected set, attested extraction, comparison
// ---------------------------------------------------------------------------

/// Rendered as an alternative in an expected claim's value when a row is
/// legitimately missing from an older manifest schema this build still
/// accepts. [`compare_claims`] reads it on the attested side's absence.
const ABSENT_CLAIM: &str = "absent";

const CVM_VERSION_CLAIM_VALUE: &str = "platform release with its manifest pinned (VERSION@sha256)";
const IGVM_CLAIM_VALUE: &str = "IGVM image hash (32-byte hex)";
const PLATFORM_CLAIM_VALUE: &str = "sev_snp or tdx";
const SNP_CLAIM_VALUE: &str = "SEV-SNP launch measurement (48-byte hex)";
const HOST_DATA_CLAIM_VALUE: &str = "SEV-SNP HOST_DATA, the config hash (32-byte hex)";
const GUEST_POLICY_CLAIM_VALUE: &str = "SEV-SNP guest policy (0x-prefixed hex)";
const MRTD_CLAIM_VALUE: &str = "TDX MRTD (48-byte hex)";
const MRCONFIGID_CLAIM_VALUE: &str =
    "TDX MRCONFIGID, the config hash and 16 zero bytes (48-byte hex)";
const TDX_POLICY_CLAIM_VALUE: &str = "TDX machine policy the attesting client compiles";
/// What a member of a platform block that is present but lacks it says: a
/// block is whole or absent.
const MISSING_CLAIM: &str = "missing from the block";

/// The enclave block's claims about what names the server's image, and
/// which TEE it runs in. `(key, value)` in the order they are listed.
const ENCLAVE_CLAIMS: &[(&str, &str)] = &[
    ("enclave.cvm_version", CVM_VERSION_CLAIM_VALUE),
    ("enclave.igvm_sha256", IGVM_CLAIM_VALUE),
    ("enclave.platform", PLATFORM_CLAIM_VALUE),
];

/// Each TEE's launch identity block: its key and its members' claims. A
/// manifest carries exactly one of them (`enclave.platform`), whole, so each
/// member is expected as its claim or absent.
const PLATFORM_BLOCKS: &[(&str, &[(&str, &str)])] = &[
    (
        "sev_snp",
        &[
            ("measurement", SNP_CLAIM_VALUE),
            ("host_data", HOST_DATA_CLAIM_VALUE),
            ("guest_policy", GUEST_POLICY_CLAIM_VALUE),
        ],
    ),
    (
        "tdx",
        &[
            ("mrtd", MRTD_CLAIM_VALUE),
            ("mrconfigid", MRCONFIGID_CLAIM_VALUE),
            ("policy", TDX_POLICY_CLAIM_VALUE),
        ],
    ),
];

/// The structural claim set this build expects an authentic release
/// manifest to carry. See the module docs for the full table and the
/// derivation of each row.
pub fn expected_claims() -> Vec<Claim> {
    expected_claims_for(SUPPORTED_MANIFEST_SCHEMA_VERSIONS)
}

/// Does this build accept any manifest schema satisfying `pred`?
fn accepts_schema(supported: &[u32], pred: impl Fn(u64) -> bool) -> bool {
    supported.iter().any(|v| pred(u64::from(*v)))
}

/// The oldest manifest schema this build accepts — the lower bound of the
/// range every retiring row ([`RETIRING_ARTIFACTS`]) is recorded in.
fn oldest_supported_schema() -> u64 {
    SUPPORTED_MANIFEST_SCHEMA_VERSIONS
        .iter()
        .map(|v| u64::from(*v))
        .min()
        .unwrap_or(0)
}

/// [`expected_claims`] over an arbitrary supported-schema set, so the
/// self-tightening the two schema-conditional artifact lists promise is
/// testable at the sets this build will actually reach.
fn expected_claims_for(supported: &[u32]) -> Vec<Claim> {
    let mut claims = Vec::new();
    claims.push(Claim {
        key: "manifest.schema_version".into(),
        value: supported
            .iter()
            .map(|v| v.to_string())
            .collect::<Vec<_>>()
            .join(" or "),
    });
    // Enclave claims, derived from the embedded trust root: this build pins
    // the paired server's launch identity in the IGVM launch model (the
    // launch measurement, the config hash, the policy, and the release image
    // they come from), on one TEE, so an authentic future manifest is
    // expected to keep stating exactly that, on either TEE: the server may
    // move between them, and its next release's client pins the one it
    // moves to. A different launch model, a block stated in part, or a field
    // disappearing is the "threat model changed" signal the claims
    // comparison exists to catch.
    if !trust_root::SERVER_LAUNCH_MEASUREMENT.is_empty() {
        for (key, value) in ENCLAVE_CLAIMS {
            claims.push(Claim {
                key: (*key).into(),
                value: (*value).into(),
            });
        }
        for (block, members) in PLATFORM_BLOCKS {
            for (member, value) in *members {
                claims.push(Claim {
                    key: format!("enclave.{block}.{member}"),
                    value: format!("{value} or {ABSENT_CLAIM}"),
                });
            }
        }
    }
    for (name, ty, platform) in EXPECTED_ARTIFACTS {
        claims.push(Claim {
            key: format!("artifacts.{name}"),
            value: format!("{ty} ({platform})"),
        });
    }
    // The two schema-conditional halves of the artifact set, and the one
    // rule they share: a row is *expected* only while some accepted schema
    // records it, and *tolerated absent* while some accepted schema does
    // not. `" or absent"` is what makes acceptance real — without it every
    // release emitting the other schema would read as a claims change on
    // that row.
    let mut push_conditional = |rows: &[(&str, &str, &str)], recorded: bool, tolerated: bool| {
        if !recorded {
            return;
        }
        for (name, ty, platform) in rows {
            let value = format!("{ty} ({platform})");
            claims.push(Claim {
                key: format!("artifacts.{name}"),
                value: if tolerated {
                    format!("{value} or {ABSENT_CLAIM}")
                } else {
                    value
                },
            });
        }
    };
    // Each conditional row once: expected while some accepted schema records
    // it, tolerated absent while some does not. Retiring rows leave the
    // expected set outright once no accepted schema records them; arriving
    // rows, the mirror, are tolerated absent while an older accepted schema
    // still lacks them. A row that does both is pushed with the arriving
    // rows and held to both bounds.
    let mut push_row = |row: &(&str, &str, &str)| {
        let name = row.0;
        push_conditional(
            std::slice::from_ref(row),
            accepts_schema(supported, |v| recorded_range(name, v)),
            accepts_schema(supported, |v| !recorded_range(name, v)),
        );
    };
    for (_, rows) in RETIRING_ARTIFACTS {
        for row in rows.iter().filter(|(name, _, _)| arrival(name).is_none()) {
            push_row(row);
        }
    }
    for (_, rows) in ARRIVING_ARTIFACTS {
        rows.iter().for_each(&mut push_row);
    }
    claims
}

/// Extract the structural claims an attested manifest actually makes.
/// Values describe shape, never content; unknown fields and unrecognized
/// artifact types surface as extra claims so they show up in the diff.
pub fn attested_claims(manifest: &serde_json::Value) -> Vec<Claim> {
    let Some(obj) = manifest.as_object() else {
        return vec![Claim {
            key: "manifest".into(),
            value: "not a JSON object".into(),
        }];
    };

    let mut claims = Vec::new();

    // Captured before the artifact walk: from schema 2 on, `archiveSha256`
    // is a *required* field on Nix rows, and whether its absence is a
    // claims change depends on which schema the manifest declares.
    let schema_version = obj.get("schema_version").and_then(|v| v.as_u64());

    if let Some(v) = obj.get("schema_version") {
        claims.push(Claim {
            key: "manifest.schema_version".into(),
            value: match v.as_u64() {
                Some(n) => n.to_string(),
                None => "present but not an integer".into(),
            },
        });
    }

    if let Some(enclave) = obj.get("enclave") {
        if let Some(enclave_obj) = enclave.as_object() {
            if let Some(v) = enclave_obj.get("cvm_version") {
                claims.push(Claim {
                    key: "enclave.cvm_version".into(),
                    value: describe_cvm_version(v),
                });
            }
            if let Some(v) = enclave_obj.get("igvm_sha256") {
                claims.push(Claim {
                    key: "enclave.igvm_sha256".into(),
                    value: describe_hex(v, 32, IGVM_CLAIM_VALUE),
                });
            }
            let blocks: Vec<&str> = PLATFORM_BLOCKS
                .iter()
                .map(|(block, _)| *block)
                .filter(|block| enclave_obj.contains_key(*block))
                .collect();
            if !blocks.is_empty() {
                claims.push(Claim {
                    key: "enclave.platform".into(),
                    value: blocks.join(" and "),
                });
            }
            if let Some(snp) = enclave_obj.get("sev_snp") {
                claims.extend(describe_platform_block(
                    "sev_snp",
                    snp,
                    |member, v| match member {
                        "measurement" => describe_hex(v, 48, SNP_CLAIM_VALUE),
                        "host_data" => describe_hex(v, 32, HOST_DATA_CLAIM_VALUE),
                        _ => match v.as_str() {
                            Some(s)
                                if s.len() > 2
                                    && s.starts_with("0x")
                                    && s[2..].chars().all(|c| c.is_ascii_hexdigit()) =>
                            {
                                GUEST_POLICY_CLAIM_VALUE.into()
                            }
                            Some(_) => "present but malformed (expected 0x-prefixed hex)".into(),
                            None => "present but not a string".into(),
                        },
                    },
                ));
            }
            if let Some(tdx) = enclave_obj.get("tdx") {
                claims.extend(describe_platform_block("tdx", tdx, |member, v| {
                    match member {
                        "mrtd" => describe_hex(v, 48, MRTD_CLAIM_VALUE),
                        "mrconfigid" => match describe_hex(v, 48, MRCONFIGID_CLAIM_VALUE) {
                            ok if ok == MRCONFIGID_CLAIM_VALUE
                                && !v.as_str().is_some_and(|s| s.ends_with(&"0".repeat(32))) =>
                            {
                                "present but malformed (expected the config hash and 16 zero \
                                 bytes)"
                                    .into()
                            }
                            described => described,
                        },
                        _ => {
                            // The whole block as the attesting client would
                            // read and compile it.
                            let pin =
                                serde_json::from_value::<tinfoil_verifier::TdxPin>(tdx.clone());
                            match pin {
                                Ok(pin) => match tinfoil_verifier::validate_pins(&[
                                    tinfoil_verifier::AllowedMeasurement::tdx(pin),
                                ]) {
                                    Ok(_) => TDX_POLICY_CLAIM_VALUE.into(),
                                    Err(_) => "present but refused by the pin compiler".into(),
                                },
                                Err(_) => "present but malformed (not a TDX pin)".into(),
                            }
                        }
                    }
                }));
            }
            for key in enclave_obj.keys() {
                if !matches!(
                    key.as_str(),
                    "cvm_version" | "igvm_sha256" | "sev_snp" | "tdx"
                ) {
                    claims.push(Claim {
                        key: format!("enclave.{key}"),
                        value: "unrecognized field".into(),
                    });
                }
            }
        } else {
            claims.push(Claim {
                key: "enclave".into(),
                value: "present but not an object".into(),
            });
        }
    }

    if let Some(artifacts) = obj.get("artifacts") {
        if let Some(artifacts_obj) = artifacts.as_object() {
            // A manifest with no `schema_version` at all is held to the
            // newest shape: the field's absence is already a delta of its
            // own, and reading the rest under the *older* shape would let a
            // manifest escape a requirement by dropping the field.
            let records_from = |since: u64| schema_version.is_none_or(|v| v >= since);
            // The retiring rows are bounded on *both* sides, unlike the
            // arriving ones: a row that stops being recorded also started
            // being recorded somewhere. Below the oldest schema this build
            // accepts, this module does not know what the artifact set was
            // — the captured schema-1 release predates the Linux GUI
            // entirely — so it says so once, on `manifest.schema_version`,
            // rather than reporting a row missing from a shape it never
            // understood.
            let records_through = |retired_at: u64| {
                schema_version.is_some_and(|v| v >= oldest_supported_schema() && v < retired_at)
            };
            let declared =
                || schema_version.map_or_else(|| "«missing»".into(), |v: u64| v.to_string());
            for (name, entry) in artifacts_obj {
                let arrives = arrival(name);
                let retires = retirement(name);
                claims.push(Claim {
                    key: format!("artifacts.{name}"),
                    // A row the declared schema does not record is a claim
                    // made outside the shape it was announced under —
                    // whether the row arrived too early or outlived its
                    // schema. Tolerating either would make the rotation
                    // one-sided: a release could start emitting the new
                    // shape without bumping the version, and neither the
                    // gate on the committed manifest nor this verifier
                    // would say a word.
                    value: if let Some(since) = arrives.filter(|since| !records_from(*since)) {
                        format!(
                            "present, but schema {} records it only from \
                             schema {since} on",
                            declared()
                        )
                    // `records_from`, not `!records_through`: the row is a
                    // claim out of shape once its schema has *retired* it,
                    // which is not the same as any schema that does not
                    // record it — a schema older than this build accepts
                    // does neither, and gets no verdict here.
                    } else if let Some(retired_at) =
                        retires.filter(|retired_at| records_from(*retired_at))
                    {
                        format!(
                            "present, but schema {} records it only through \
                             schema {}",
                            declared(),
                            retired_at - 1
                        )
                    } else {
                        describe_artifact(entry, schema_version)
                    },
                });
            }
            // A row a manifest's own declared schema requires but does not
            // carry is a claim it *stopped* making — so it has to appear in
            // the attested list, or the expected side's "or absent"
            // tolerance would silently excuse it.
            let mut note_missing = |rows: &[(&str, &str, &str)], recorded: bool, note: String| {
                if !recorded {
                    return;
                }
                for (name, _, _) in rows {
                    if !artifacts_obj.contains_key(*name) {
                        claims.push(Claim {
                            key: format!("artifacts.{name}"),
                            value: note.clone(),
                        });
                    }
                }
            };
            // A row that arrives and later retires is required only between
            // the two, and noted once, under the bound it is missing within.
            for (since, rows) in ARRIVING_ARTIFACTS {
                for row @ (name, _, _) in *rows {
                    let recorded = match retirement(name) {
                        Some(until) => records_from(*since) && records_through(until),
                        None => records_from(*since),
                    };
                    let note = match retirement(name) {
                        Some(until) => format!(
                            "missing (recorded from schema {since} through schema {})",
                            until - 1
                        ),
                        None => format!("missing (recorded from schema {since} on)"),
                    };
                    note_missing(std::slice::from_ref(row), recorded, note);
                }
            }
            for (retired_at, rows) in RETIRING_ARTIFACTS {
                for row in rows.iter().filter(|(name, _, _)| arrival(name).is_none()) {
                    note_missing(
                        std::slice::from_ref(row),
                        records_through(*retired_at),
                        format!("missing (recorded through schema {})", retired_at - 1),
                    );
                }
            }
        } else {
            claims.push(Claim {
                key: "artifacts".into(),
                value: "present but not an object".into(),
            });
        }
    }

    // The release fields place the release in its chain and name its
    // policy. They are read by the release tool and checked by the chain
    // walk's transitions, and they move with every release, so they are
    // not claims a person is asked to accept.
    for key in obj.keys() {
        if !matches!(
            key.as_str(),
            "schema_version"
                | "enclave"
                | "artifacts"
                | "previous_release"
                | "privacy_guarantees_sha256"
                | "update_policy_sha256"
        ) {
            claims.push(Claim {
                key: format!("manifest.{key}"),
                value: "unrecognized field".into(),
            });
        }
    }

    claims
}

/// The claims of one platform block (`block`, its value `value`): each
/// member it should have, described by `describe` or [`MISSING_CLAIM`], and
/// each it should not, unrecognized. A block that is not an object is one
/// claim saying so.
fn describe_platform_block(
    block: &str,
    value: &serde_json::Value,
    describe: impl Fn(&str, &serde_json::Value) -> String,
) -> Vec<Claim> {
    let Some(obj) = value.as_object() else {
        return vec![Claim {
            key: format!("enclave.{block}"),
            value: "present but not an object".into(),
        }];
    };
    let members = PLATFORM_BLOCKS
        .iter()
        .find(|(b, _)| *b == block)
        .map_or(&[][..], |(_, members)| *members);
    let mut claims: Vec<Claim> = members
        .iter()
        .map(|(member, _)| Claim {
            key: format!("enclave.{block}.{member}"),
            value: obj
                .get(*member)
                .map_or_else(|| MISSING_CLAIM.into(), |v| describe(member, v)),
        })
        .collect();
    for key in obj.keys() {
        if !members.iter().any(|(member, _)| member == key) {
            claims.push(Claim {
                key: format!("enclave.{block}.{key}"),
                value: "unrecognized field".into(),
            });
        }
    }
    claims
}

fn describe_hex(v: &serde_json::Value, bytes: usize, ok: &str) -> String {
    match v.as_str() {
        Some(s) if s.len() == bytes * 2 && s.chars().all(|c| c.is_ascii_hexdigit()) => ok.into(),
        Some(_) => format!("present but malformed (expected {} hex chars)", bytes * 2),
        None => "present but not a string".into(),
    }
}

fn describe_cvm_version(v: &serde_json::Value) -> String {
    match v.as_str() {
        Some(s) => match s.split_once("@sha256:") {
            Some((version, pin))
                if !version.is_empty()
                    && pin.len() == 64
                    && pin.chars().all(|c| c.is_ascii_hexdigit()) =>
            {
                CVM_VERSION_CLAIM_VALUE.into()
            }
            _ => "present but malformed (expected VERSION@sha256:<64 hex>)".into(),
        },
        None => "present but not a string".into(),
    }
}

/// Describe one artifact entry's *shape*. `schema_version` is the version
/// the enclosing manifest declares, which decides whether a field that only
/// exists from a given schema on is required or merely absent.
///
/// A row's fields are an exact set, not a minimum. An unrecognized field is
/// a structural change to what the release is claiming — the same reading
/// this module already gives an unrecognized top-level or enclave field,
/// and the same rule `scripts/check-manifest-determinism.sh` enforces on
/// the committed manifest. A verifier that accepted extras would let an
/// authentic release grow a per-row claim (an Apple hash, a Team ID) that
/// no user ever reviewed.
fn describe_artifact(entry: &serde_json::Value, schema_version: Option<u64>) -> String {
    let Some(obj) = entry.as_object() else {
        return "present but not an object".into();
    };
    let platform = obj
        .get("platform")
        .and_then(|p| p.as_str())
        .unwrap_or("missing platform");
    let described = describe_artifact_fields(obj, platform, schema_version);
    // `archiveSha256` is the one field whose presence is legitimate in some
    // accepted schemas and absent in others, so it is allowed on any `nix`
    // row; requiredness is judged above, by schema.
    let allowed: &[&str] = match obj.get("type").and_then(|t| t.as_str()) {
        Some("oci") => &["type", "platform", "digest"],
        Some("nix") => &["type", "platform", "narHash", "archiveSha256"],
        Some("file") => &["type", "platform", "sha256"],
        Some("bundle") => &["type", "platform", "sha256", "digest", "files"],
        _ => return described,
    };
    let extra: Vec<&str> = obj
        .keys()
        .map(String::as_str)
        .filter(|k| !allowed.contains(k))
        .collect();
    if extra.is_empty() {
        described
    } else {
        format!("{described} — unrecognized field(s): {}", extra.join(", "))
    }
}

/// The per-type field checks: what each artifact type must carry, and in
/// what shape. Split from the key-set check above so each reads on its own.
fn describe_artifact_fields(
    obj: &serde_json::Map<String, serde_json::Value>,
    platform: &str,
    schema_version: Option<u64>,
) -> String {
    match obj.get("type").and_then(|t| t.as_str()) {
        Some("oci") => {
            let digest_ok = obj
                .get("digest")
                .and_then(|d| d.as_str())
                .is_some_and(|d| d.starts_with("sha256:"));
            if digest_ok {
                format!("oci ({platform})")
            } else {
                format!("oci ({platform}) — malformed: missing sha256 digest")
            }
        }
        Some("nix") => {
            let nar_ok = obj
                .get("narHash")
                .and_then(|d| d.as_str())
                .is_some_and(|d| d.starts_with("sha256-"));
            // `archiveSha256` arrived with schema 2 and is mandatory there:
            // it is the *only* hash a user can check without Nix, so a
            // schema-2 manifest that silently drops it has weakened the
            // claim and must surface as a claims change. Schema-1 rows
            // (the captured v0.0.8 fixture) legitimately have none, so
            // absence is only a defect from schema 2 on.
            let archive_required = schema_version.is_none_or(|v| v >= 2);
            let archive_ok = if obj.contains_key("archiveSha256") {
                is_sha256_hex(obj.get("archiveSha256"))
            } else {
                !archive_required
            };
            if nar_ok && archive_ok {
                format!("nix ({platform})")
            } else if !nar_ok {
                format!("nix ({platform}) — malformed: missing narHash")
            } else {
                format!("nix ({platform}) — malformed: expected sha256: hex archiveSha256")
            }
        }
        // One published file, identified by the hash of its bytes — no Nix
        // and no unpacking between the download and the check. The macOS
        // unsigned shipping zip is the first.
        Some("file") => {
            if is_sha256_hex(obj.get("sha256")) {
                format!("file ({platform})")
            } else {
                format!("file ({platform}) — malformed: expected sha256: hex sha256")
            }
        }
        // The mobile app bundle: its container, its digest and every file.
        // One reader for the shape, shared with the installer, so a row
        // this calls well formed is one the installer can act on. Its key
        // set is checked above like every type's; a malformed nested
        // listing reads here.
        Some("bundle") => match crate::updater::mobile::row::BundleRow::from_value(
            &serde_json::Value::Object(obj.clone()),
        ) {
            Ok(_) => format!("bundle ({platform})"),
            Err(reason) => format!("bundle ({platform}) — malformed: {reason}"),
        },
        Some(other) => format!("unrecognized type `{other}` ({platform})"),
        None => "missing type".into(),
    }
}

/// `sha256:` + 64 lowercase hex, the form every file hash in the manifest
/// takes.
fn is_sha256_hex(v: Option<&serde_json::Value>) -> bool {
    v.and_then(|d| d.as_str()).is_some_and(|s| {
        s.starts_with("sha256:")
            && s.len() == "sha256:".len() + 64
            && s["sha256:".len()..].chars().all(|c| c.is_ascii_hexdigit())
    })
}

/// Does an attested claim value satisfy an expected one?
///
/// Expected values are usually a single literal shape, but a few are a set
/// of acceptable alternatives rendered as `"a or b"` — today only
/// `manifest.schema_version`, built from
/// [`SUPPORTED_MANIFEST_SCHEMA_VERSIONS`]. Splitting on `" or "` is what
/// makes that set real: under plain equality a list of length > 1 could
/// never match anything, so every release would report `ClaimsChanged` on
/// that row forever. A single-element expected value has no `" or "` and
/// falls through to exact equality unchanged.
fn claim_matches(expected: &str, attested: &str) -> bool {
    expected == attested || expected.split(" or ").any(|alt| alt == attested)
}

/// Diff two claim lists by key. Rows appear in expected order first, then
/// extra attested claims in their manifest order.
pub fn compare_claims(expected: &[Claim], attested: &[Claim]) -> Vec<ClaimDelta> {
    let mut deltas = Vec::new();
    for exp in expected {
        let att = attested.iter().find(|a| a.key == exp.key);
        match att {
            Some(a) if claim_matches(&exp.value, &a.value) => {}
            Some(a) => deltas.push(ClaimDelta {
                key: exp.key.clone(),
                expected: Some(exp.value.clone()),
                attested: Some(a.value.clone()),
            }),
            // An expected value may list `absent` as an alternative — a row
            // a newer manifest schema introduced, which an older schema this
            // build still accepts does not carry. Nothing else may go
            // missing silently.
            None if claim_matches(&exp.value, ABSENT_CLAIM) => {}
            None => deltas.push(ClaimDelta {
                key: exp.key.clone(),
                expected: Some(exp.value.clone()),
                attested: None,
            }),
        }
    }
    for att in attested {
        if !expected.iter().any(|e| e.key == att.key) {
            deltas.push(ClaimDelta {
                key: att.key.clone(),
                expected: None,
                attested: Some(att.value.clone()),
            });
        }
    }
    deltas
}

// ---------------------------------------------------------------------------
// Tests — claim extraction/comparison and state persistence. The full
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

    fn current_manifest() -> serde_json::Value {
        serde_json::json!({
            "artifacts": {
                "eidola-cli": {"digest": "sha256:aa", "platform": "linux/amd64", "type": "oci"},
                "eidola-cli-macos-universal": {
                    "archiveSha256": "sha256:aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
                    "narHash": "sha256-aa",
                    "platform": "darwin/universal",
                    "type": "nix"
                },
                "eidola-gui-linux-amd64": {
                    "archiveSha256": "sha256:cccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccc",
                    "narHash": "sha256-cc",
                    "platform": "linux/amd64",
                    "type": "nix"
                },
                "eidola-gui-macos-universal": {
                    "archiveSha256": "sha256:bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb",
                    "narHash": "sha256-bb",
                    "platform": "darwin/universal",
                    "type": "nix"
                },
                "eidola-postgres": {"digest": "sha256:bb", "platform": "linux/amd64", "type": "oci"},
                "eidola-server": {"digest": "sha256:cc", "platform": "linux/amd64", "type": "oci"}
            },
            "enclave": {
                "cvm_version": format!("0.15.3-rc.1@sha256:{}", "d".repeat(64)),
                "igvm_sha256": "e".repeat(64),
                "sev_snp": {
                    "guest_policy": "0x30133",
                    "host_data": "b".repeat(64),
                    "measurement": "a".repeat(96)
                }
            },
            "schema_version": 2
        })
    }

    #[test]
    fn expected_claims_documented_set() {
        let claims = expected_claims();
        let keys: Vec<&str> = claims.iter().map(|c| c.key.as_str()).collect();
        assert_eq!(
            keys,
            [
                "manifest.schema_version",
                "enclave.cvm_version",
                "enclave.igvm_sha256",
                "enclave.platform",
                "enclave.sev_snp.measurement",
                "enclave.sev_snp.host_data",
                "enclave.sev_snp.guest_policy",
                "enclave.tdx.mrtd",
                "enclave.tdx.mrconfigid",
                "enclave.tdx.policy",
                "artifacts.eidola-cli",
                "artifacts.eidola-gui-macos-universal",
                "artifacts.eidola-postgres",
                "artifacts.eidola-server",
                "artifacts.eidola-gui-linux-amd64",
                "artifacts.eidola-cli-macos-universal",
                "artifacts.eidola-gui-linux-deb-amd64",
                "artifacts.eidola-gui-linux-deb-arm64",
                "artifacts.eidola-gui-linux-nix-amd64",
                "artifacts.eidola-gui-macos-universal-zip",
                "artifacts.eidola-server-engine",
                "artifacts.eidola-cli-linux-static-amd64",
                "artifacts.eidola-cli-linux-static-arm64",
                "artifacts.eidola-billing",
                "artifacts.eidola-mobile-android-apk",
                "artifacts.eidola-mobile-bundle",
                "artifacts.eidola-billing-worker",
                "artifacts.eidola-server-accounts",
            ]
        );
    }

    #[test]
    fn schema_conditional_rows_tighten_when_a_schema_leaves_the_supported_set() {
        // The property both conditional lists promise: no edit here when a
        // version is dropped. Accepting only schema 3 must make its rows
        // unconditional and must drop the retired key outright — a client
        // that no longer reads schema 2 has no business expecting a row
        // only schema 2 records.
        let only_3 = expected_claims_for(&[3]);
        let value = |claims: &[Claim], key: &str| {
            claims
                .iter()
                .find(|c| c.key == key)
                .map(|c| c.value.clone())
        };
        assert_eq!(
            value(&only_3, "artifacts.eidola-gui-linux-nix-amd64").as_deref(),
            Some("nix (linux/amd64)")
        );
        assert_eq!(
            value(&only_3, "artifacts.eidola-gui-linux-deb-arm64").as_deref(),
            Some("file (linux/arm64)")
        );
        assert_eq!(value(&only_3, "artifacts.eidola-gui-linux-amd64"), None);

        // And the far side of the same rotation, for completeness: a build
        // that accepted only schema 2 expects only the old spelling.
        let only_2 = expected_claims_for(&[2]);
        assert_eq!(
            value(&only_2, "artifacts.eidola-gui-linux-amd64").as_deref(),
            Some("nix (linux/amd64)")
        );
        assert_eq!(value(&only_2, "artifacts.eidola-gui-linux-nix-amd64"), None);
        assert_eq!(
            value(&only_2, "artifacts.eidola-gui-macos-universal-zip"),
            None
        );
        assert_eq!(value(&only_2, "artifacts.eidola-server-engine"), None);

        // The engine image's own boundary, one schema later: a build that
        // accepts only schema 3 does not expect it, one that accepts 3 and 4
        // tolerates its absence, and one that accepts only 4 requires it.
        assert_eq!(value(&only_3, "artifacts.eidola-server-engine"), None);
        assert_eq!(
            value(
                &expected_claims_for(&[3, 4]),
                "artifacts.eidola-server-engine"
            )
            .as_deref(),
            Some("oci (linux/amd64) or absent")
        );
        let only_4 = expected_claims_for(&[4]);
        assert_eq!(
            value(&only_4, "artifacts.eidola-server-engine").as_deref(),
            Some("oci (linux/amd64)")
        );
        assert_eq!(
            value(&only_4, "artifacts.eidola-gui-linux-nix-amd64").as_deref(),
            Some("nix (linux/amd64)")
        );
        assert_eq!(value(&only_4, "artifacts.eidola-gui-linux-amd64"), None);

        // The command-line client's boundary, at schema 5: one row retires
        // and two arrive there, so each tightens from its own side.
        assert_eq!(
            value(&only_4, "artifacts.eidola-cli-macos-universal").as_deref(),
            Some("nix (darwin/universal)")
        );
        let four_and_five = expected_claims_for(&[4, 5]);
        assert_eq!(
            value(&four_and_five, "artifacts.eidola-cli-macos-universal").as_deref(),
            Some("nix (darwin/universal) or absent")
        );
        let only_5 = expected_claims_for(&[5]);
        assert_eq!(value(&only_5, "artifacts.eidola-cli-macos-universal"), None);
        for (key, platform) in [
            ("artifacts.eidola-cli-linux-static-amd64", "linux/amd64"),
            ("artifacts.eidola-cli-linux-static-arm64", "linux/arm64"),
        ] {
            assert_eq!(value(&only_4, key), None, "{key}");
            assert_eq!(
                value(&four_and_five, key).as_deref(),
                Some(format!("file ({platform}) or absent").as_str()),
                "{key}"
            );
            assert_eq!(
                value(&only_5, key).as_deref(),
                Some(format!("file ({platform})").as_str()),
                "{key}"
            );
        }
        assert_eq!(
            value(&only_5, "artifacts.eidola-server-engine").as_deref(),
            Some("oci (linux/amd64)")
        );
        assert_eq!(
            value(&only_5, "artifacts.eidola-cli").as_deref(),
            Some("oci (linux/amd64)")
        );

        // The billing image arrives at the same boundary, from its own side.
        assert_eq!(value(&only_4, "artifacts.eidola-billing"), None);
        assert_eq!(
            value(&four_and_five, "artifacts.eidola-billing").as_deref(),
            Some("oci (linux/amd64) or absent")
        );
        assert_eq!(
            value(&only_5, "artifacts.eidola-billing").as_deref(),
            Some("oci (linux/amd64)")
        );
    }

    /// A schema-3 manifest — the shape a later release will emit. It adds
    /// the macOS unsigned shipping zip and both Debian packages, and moves
    /// the Linux Nix installable to its narrowed key; it must read as a
    /// clean update, not a claims change.
    fn schema_3_manifest() -> serde_json::Value {
        let mut manifest = current_manifest();
        manifest["schema_version"] = serde_json::json!(3);
        let artifacts = manifest["artifacts"].as_object_mut().unwrap();
        artifacts.remove("eidola-gui-linux-amd64");
        artifacts.insert(
            "eidola-gui-linux-nix-amd64".into(),
            serde_json::json!({
                "archiveSha256": "sha256:cccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccc",
                "narHash": "sha256-cc",
                "platform": "linux/amd64",
                "type": "nix"
            }),
        );
        for (key, platform, hash) in [
            ("eidola-gui-linux-deb-amd64", "linux/amd64", "e"),
            ("eidola-gui-linux-deb-arm64", "linux/arm64", "f"),
        ] {
            artifacts.insert(
                key.into(),
                serde_json::json!({
                    "platform": platform,
                    "sha256": format!("sha256:{}", hash.repeat(64)),
                    "type": "file"
                }),
            );
        }
        artifacts.insert(
            "eidola-gui-macos-universal-zip".into(),
            serde_json::json!({
                "platform": "darwin/universal",
                "sha256": "sha256:dddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddd",
                "type": "file"
            }),
        );
        manifest
    }

    /// A schema-4 manifest: schema 3's shape plus the inference node's image.
    fn schema_4_manifest() -> serde_json::Value {
        let mut manifest = schema_3_manifest();
        manifest["schema_version"] = serde_json::json!(4);
        manifest["artifacts"]["eidola-server-engine"] =
            serde_json::json!({"digest": "sha256:dd", "platform": "linux/amd64", "type": "oci"});
        manifest
    }

    /// A schema-5 manifest: schema 4's shape without the standalone macOS
    /// CLI archive, with the static Linux CLI, for each architecture, as a
    /// file of its own, and with the billing image.
    fn schema_5_manifest() -> serde_json::Value {
        let mut manifest = schema_4_manifest();
        manifest["schema_version"] = serde_json::json!(5);
        let artifacts = manifest["artifacts"].as_object_mut().unwrap();
        artifacts.remove("eidola-cli-macos-universal");
        artifacts.insert(
            "eidola-billing".into(),
            serde_json::json!({"digest": "sha256:ee", "platform": "linux/amd64", "type": "oci"}),
        );
        for (key, platform) in [
            ("eidola-cli-linux-static-amd64", "linux/amd64"),
            ("eidola-cli-linux-static-arm64", "linux/arm64"),
        ] {
            artifacts.insert(
                key.into(),
                serde_json::json!({
                    "platform": platform,
                    "sha256": format!("sha256:{}", "9".repeat(64)),
                    "type": "file"
                }),
            );
        }
        manifest
    }

    /// A well-formed bundle row: three files, the digest of their listing,
    /// and a container hash.
    fn bundle_row() -> serde_json::Value {
        use sha2::Digest as _;
        let files: [(&str, &[u8]); 3] = [
            ("boot.js", b"import init from './eidola_mobile.js';"),
            ("eidola_mobile_bg.wasm", b"\0asm"),
            ("index.html", b"<!doctype html>"),
        ];
        let hex = |bytes: &[u8]| {
            crate::updater::human_attestation::hex_encode(&sha2::Sha256::digest(bytes))
        };
        let hashes: Vec<(String, String)> = files
            .iter()
            .map(|(path, bytes)| (path.to_string(), hex(bytes)))
            .collect();
        let digest = crate::updater::mobile::row::bundle_digest(
            hashes.iter().map(|(p, h)| (p.as_str(), h.as_str())),
        );
        serde_json::json!({
            "type": "bundle",
            "platform": "webview/wasm32",
            "sha256": format!("sha256:{}", "7".repeat(64)),
            "digest": format!("sha256:{digest}"),
            "files": files
                .iter()
                .map(|(path, bytes)| serde_json::json!({
                    "path": path,
                    "size": bytes.len(),
                    "sha256": format!("sha256:{}", hex(bytes)),
                }))
                .collect::<Vec<_>>(),
        })
    }

    /// A schema-6 manifest: schema 5's shape with the mobile app's rows.
    fn schema_6_manifest() -> serde_json::Value {
        let mut manifest = schema_5_manifest();
        manifest["schema_version"] = serde_json::json!(6);
        manifest["artifacts"]["eidola-mobile-android-apk"] = serde_json::json!({
            "platform": "android/universal",
            "sha256": format!("sha256:{}", "8".repeat(64)),
            "type": "file"
        });
        manifest["artifacts"]["eidola-mobile-bundle"] = bundle_row();
        manifest
    }

    fn mobile_keys() -> impl Iterator<Item = &'static str> {
        EXPECTED_ARTIFACTS_SINCE_SCHEMA_6
            .iter()
            .map(|(key, _, _)| *key)
    }

    #[test]
    fn schema_6_adds_the_mobile_app() {
        assert_eq!(
            EXPECTED_ARTIFACTS_SINCE_SCHEMA_6,
            [
                ("eidola-mobile-android-apk", "file", "android/universal"),
                ("eidola-mobile-bundle", "bundle", "webview/wasm32"),
            ]
        );
    }

    #[test]
    fn schema_6_manifest_with_its_own_rows_is_not_a_claims_change() {
        let deltas = compare_claims(&expected_claims(), &attested_claims(&schema_6_manifest()));
        assert!(deltas.is_empty(), "unexpected deltas: {deltas:#?}");
    }

    /// The manifest the emitter composed at `MANIFEST_SCHEMA_VERSION` 6,
    /// from its real producers over fixture inputs: the shape every release
    /// emitting schema 6 has.
    #[test]
    fn the_emitter_s_schema_6_manifest_is_not_a_claims_change() {
        let bytes = include_bytes!(
            "../../../scripts/fixtures/manifest-determinism/good-schema-6-emitted.json"
        );
        let manifest: serde_json::Value = serde_json::from_slice(bytes).unwrap();
        assert_eq!(manifest["schema_version"], 6);
        let deltas = compare_claims(&expected_claims(), &attested_claims(&manifest));
        assert!(deltas.is_empty(), "unexpected deltas: {deltas:#?}");
        crate::updater::mobile::row::BundleRow::from_value(
            &manifest["artifacts"]["eidola-mobile-bundle"],
        )
        .expect("the emitted bundle row is one the mobile updater reads");
    }

    /// The manifest the emitter composes once `MANIFEST_SCHEMA_VERSION` is
    /// 7 (`scripts/test-manifest-schema-flip.sh` holds this file to the
    /// bytes its producers write): the release that first emits schema 7
    /// meets a client that has already read it.
    #[test]
    fn the_emitter_s_schema_7_manifest_is_not_a_claims_change() {
        let bytes = include_bytes!(
            "../../../scripts/fixtures/manifest-determinism/good-schema-7-emitted.json"
        );
        let manifest: serde_json::Value = serde_json::from_slice(bytes).unwrap();
        assert_eq!(manifest["schema_version"], 7);
        let deltas = compare_claims(&expected_claims(), &attested_claims(&manifest));
        assert!(deltas.is_empty(), "unexpected deltas: {deltas:#?}");
    }

    #[test]
    fn every_older_manifest_stays_clean_with_schema_6_accepted() {
        // The accept side alone must not turn any release still emitting an
        // older schema into a claims change.
        for (manifest, declared) in [
            (current_manifest(), 2),
            (schema_3_manifest(), 3),
            (schema_4_manifest(), 4),
            (schema_5_manifest(), 5),
        ] {
            let deltas = compare_claims(&expected_claims(), &attested_claims(&manifest));
            assert!(deltas.is_empty(), "schema {declared}: {deltas:#?}");
        }
    }

    #[test]
    fn schema_6_manifest_missing_a_mobile_row_is_a_delta() {
        for key in mobile_keys() {
            let mut manifest = schema_6_manifest();
            manifest["artifacts"].as_object_mut().unwrap().remove(key);
            let deltas = compare_claims(&expected_claims(), &attested_claims(&manifest));
            assert_eq!(deltas.len(), 1, "{key}: unexpected deltas: {deltas:#?}");
            assert_eq!(deltas[0].key, format!("artifacts.{key}"));
            assert_eq!(
                deltas[0].attested.as_deref(),
                Some("missing (recorded from schema 6 on)"),
                "{key}"
            );
        }
    }

    #[test]
    fn a_mobile_row_before_schema_6_is_a_delta() {
        for key in mobile_keys() {
            for (mut manifest, declared) in [
                (current_manifest(), 2),
                (schema_3_manifest(), 3),
                (schema_4_manifest(), 4),
                (schema_5_manifest(), 5),
            ] {
                manifest["artifacts"][key] = schema_6_manifest()["artifacts"][key].clone();
                let deltas = compare_claims(&expected_claims(), &attested_claims(&manifest));
                assert_eq!(deltas.len(), 1, "{key}, schema {declared}: {deltas:#?}");
                assert_eq!(
                    deltas[0].attested.as_deref(),
                    Some(
                        format!("present, but schema {declared} records it only from schema 6 on")
                            .as_str()
                    ),
                    "{key}"
                );
            }
        }
    }

    #[test]
    fn schema_6_manifest_missing_an_older_arriving_row_is_a_delta() {
        for (since, rows) in [
            (3, EXPECTED_ARTIFACTS_SINCE_SCHEMA_3),
            (4, EXPECTED_ARTIFACTS_SINCE_SCHEMA_4),
            (5, EXPECTED_ARTIFACTS_SINCE_SCHEMA_5),
        ] {
            for (row, _, _) in rows {
                let mut manifest = schema_6_manifest();
                manifest["artifacts"].as_object_mut().unwrap().remove(*row);
                let deltas = compare_claims(&expected_claims(), &attested_claims(&manifest));
                assert_eq!(deltas.len(), 1, "{row}: unexpected deltas: {deltas:#?}");
                assert_eq!(
                    deltas[0].attested.as_deref(),
                    Some(format!("missing (recorded from schema {since} on)").as_str()),
                    "{row}"
                );
            }
        }
        // The billing image arrived at 5 and retires at 7: missing from a
        // schema it is recorded in, it is noted once, under both bounds.
        let mut manifest = schema_6_manifest();
        manifest["artifacts"]
            .as_object_mut()
            .unwrap()
            .remove("eidola-billing");
        let deltas = compare_claims(&expected_claims(), &attested_claims(&manifest));
        assert_eq!(deltas.len(), 1, "unexpected deltas: {deltas:#?}");
        assert_eq!(
            deltas[0].attested.as_deref(),
            Some("missing (recorded from schema 5 through schema 6)")
        );
    }

    /// A schema-7 manifest: schema 6's shape with the billing image split
    /// into the account service's and the billing worker's.
    fn schema_7_manifest() -> serde_json::Value {
        let mut manifest = schema_6_manifest();
        manifest["schema_version"] = serde_json::json!(7);
        let artifacts = manifest["artifacts"].as_object_mut().unwrap();
        artifacts.remove("eidola-billing");
        for (key, digest) in [
            ("eidola-billing-worker", "sha256:e1"),
            ("eidola-server-accounts", "sha256:e2"),
        ] {
            artifacts.insert(
                key.into(),
                serde_json::json!({"digest": digest, "platform": "linux/amd64", "type": "oci"}),
            );
        }
        manifest
    }

    fn split_billing_keys() -> impl Iterator<Item = &'static str> {
        EXPECTED_ARTIFACTS_SINCE_SCHEMA_7
            .iter()
            .map(|(key, _, _)| *key)
    }

    #[test]
    fn schema_7_splits_the_billing_image() {
        assert_eq!(
            EXPECTED_ARTIFACTS_SINCE_SCHEMA_7,
            [
                ("eidola-billing-worker", "oci", "linux/amd64"),
                ("eidola-server-accounts", "oci", "linux/amd64"),
            ]
        );
        assert_eq!(arrival("eidola-billing"), Some(5));
        assert_eq!(retirement("eidola-billing"), Some(7));
    }

    #[test]
    fn every_accepted_schema_s_own_manifest_is_not_a_claims_change() {
        for (manifest, declared) in [
            (current_manifest(), 2),
            (schema_3_manifest(), 3),
            (schema_4_manifest(), 4),
            (schema_5_manifest(), 5),
            (schema_6_manifest(), 6),
            (schema_7_manifest(), 7),
        ] {
            let deltas = compare_claims(&expected_claims(), &attested_claims(&manifest));
            assert!(deltas.is_empty(), "schema {declared}: {deltas:#?}");
        }
    }

    #[test]
    fn schema_7_manifest_missing_a_split_billing_row_is_a_delta() {
        for key in split_billing_keys() {
            let mut manifest = schema_7_manifest();
            manifest["artifacts"].as_object_mut().unwrap().remove(key);
            let deltas = compare_claims(&expected_claims(), &attested_claims(&manifest));
            assert_eq!(deltas.len(), 1, "{key}: unexpected deltas: {deltas:#?}");
            assert_eq!(
                deltas[0].attested.as_deref(),
                Some("missing (recorded from schema 7 on)"),
                "{key}"
            );
        }
    }

    #[test]
    fn a_split_billing_row_before_schema_7_is_a_delta() {
        for key in split_billing_keys() {
            let mut manifest = schema_6_manifest();
            manifest["artifacts"][key] = schema_7_manifest()["artifacts"][key].clone();
            let deltas = compare_claims(&expected_claims(), &attested_claims(&manifest));
            assert_eq!(deltas.len(), 1, "{key}: {deltas:#?}");
            assert_eq!(
                deltas[0].attested.as_deref(),
                Some("present, but schema 6 records it only from schema 7 on"),
                "{key}"
            );
        }
    }

    #[test]
    fn the_combined_billing_image_is_recorded_only_by_schemas_5_and_6() {
        // Kept past its retirement, it is a claim the declared schema does
        // not have.
        let mut manifest = schema_7_manifest();
        manifest["artifacts"]["eidola-billing"] =
            schema_6_manifest()["artifacts"]["eidola-billing"].clone();
        let deltas = compare_claims(&expected_claims(), &attested_claims(&manifest));
        assert_eq!(deltas.len(), 1, "{deltas:#?}");
        assert_eq!(deltas[0].key, "artifacts.eidola-billing");
        assert_eq!(
            deltas[0].attested.as_deref(),
            Some("present, but schema 7 records it only through schema 6")
        );
        // Below its arrival, a schema that never recorded it is not asked
        // for it.
        let deltas = compare_claims(&expected_claims(), &attested_claims(&schema_4_manifest()));
        assert!(deltas.is_empty(), "{deltas:#?}");
        // The expected side follows the accepted set at both bounds.
        let value = |claims: &[Claim]| {
            claims
                .iter()
                .find(|c| c.key == "artifacts.eidola-billing")
                .map(|c| c.value.clone())
        };
        assert_eq!(value(&expected_claims_for(&[4])), None);
        assert_eq!(value(&expected_claims_for(&[7])), None);
        assert_eq!(
            value(&expected_claims_for(&[5, 6])).as_deref(),
            Some("oci (linux/amd64)")
        );
        assert_eq!(
            value(&expected_claims_for(&[6, 7])).as_deref(),
            Some("oci (linux/amd64) or absent")
        );
        assert_eq!(
            value(&expected_claims_for(&[4, 5])).as_deref(),
            Some("oci (linux/amd64) or absent")
        );
    }

    type Mutation = (&'static str, Box<dyn Fn(&mut serde_json::Value)>);

    #[test]
    fn a_malformed_bundle_row_is_a_delta() {
        let cases: Vec<Mutation> = vec![
            (
                "a digest that is not its listing's",
                Box::new(|row| row["digest"] = format!("sha256:{}", "0".repeat(64)).into()),
            ),
            (
                "a container hash that is not a hash",
                Box::new(|row| row["sha256"] = "sha256:nope".into()),
            ),
            (
                "a field added to a file",
                Box::new(|row| row["files"][0]["mode"] = 420.into()),
            ),
            (
                "a path outside the bundle",
                Box::new(|row| row["files"][0]["path"] = "../x".into()),
            ),
            (
                "a field added to the row",
                Box::new(|row| row["signature"] = "x".into()),
            ),
            (
                "another platform",
                Box::new(|row| row["platform"] = "ios/arm64".into()),
            ),
        ];
        for (what, mutate) in cases {
            let mut manifest = schema_6_manifest();
            mutate(&mut manifest["artifacts"]["eidola-mobile-bundle"]);
            let deltas = compare_claims(&expected_claims(), &attested_claims(&manifest));
            assert_eq!(deltas.len(), 1, "{what}: {deltas:#?}");
            assert_eq!(deltas[0].key, "artifacts.eidola-mobile-bundle", "{what}");
        }
    }

    #[test]
    fn the_apk_under_another_platform_is_a_delta() {
        let mut manifest = schema_6_manifest();
        manifest["artifacts"]["eidola-mobile-android-apk"]["platform"] =
            serde_json::json!("android/arm64");
        let deltas = compare_claims(&expected_claims(), &attested_claims(&manifest));
        assert_eq!(deltas.len(), 1, "unexpected deltas: {deltas:#?}");
        assert_eq!(deltas[0].key, "artifacts.eidola-mobile-android-apk");
    }

    /// The command-line client's rows as a schema-4 and a schema-5 manifest
    /// record them, for the tests that move one across the boundary.
    fn macos_cli_row() -> serde_json::Value {
        schema_4_manifest()["artifacts"]["eidola-cli-macos-universal"].clone()
    }

    fn static_cli_row(key: &str) -> serde_json::Value {
        schema_5_manifest()["artifacts"][key].clone()
    }

    /// The static Linux CLI keys schema 5 adds, one per architecture.
    fn static_cli_keys() -> impl Iterator<Item = &'static str> {
        EXPECTED_ARTIFACTS_SINCE_SCHEMA_5
            .iter()
            .map(|(key, _, _)| *key)
    }

    #[test]
    fn schema_5_adds_a_static_cli_for_each_architecture() {
        assert_eq!(
            EXPECTED_ARTIFACTS_SINCE_SCHEMA_5,
            [
                ("eidola-cli-linux-static-amd64", "file", "linux/amd64"),
                ("eidola-cli-linux-static-arm64", "file", "linux/arm64"),
            ]
        );
    }

    #[test]
    fn schema_5_manifest_with_its_own_rows_is_not_a_claims_change() {
        let deltas = compare_claims(&expected_claims(), &attested_claims(&schema_5_manifest()));
        assert!(deltas.is_empty(), "unexpected deltas: {deltas:#?}");
    }

    #[test]
    fn schema_5_manifest_missing_a_static_cli_is_a_delta() {
        // Each architecture's binary is promised on its own: the other one
        // being present does not cover for it.
        for key in static_cli_keys() {
            let mut manifest = schema_5_manifest();
            manifest["artifacts"].as_object_mut().unwrap().remove(key);
            let deltas = compare_claims(&expected_claims(), &attested_claims(&manifest));
            assert_eq!(deltas.len(), 1, "{key}: unexpected deltas: {deltas:#?}");
            assert_eq!(deltas[0].key, format!("artifacts.{key}"));
            assert_eq!(
                deltas[0].attested.as_deref(),
                Some("missing (recorded from schema 5 on)"),
                "{key}"
            );
        }
    }

    #[test]
    fn a_static_cli_before_schema_5_is_a_delta() {
        // Emission without the bump, at every older schema this build reads,
        // for each architecture's binary.
        for key in static_cli_keys() {
            for (mut manifest, declared) in [
                (current_manifest(), 2),
                (schema_3_manifest(), 3),
                (schema_4_manifest(), 4),
            ] {
                manifest["artifacts"][key] = static_cli_row(key);
                let deltas = compare_claims(&expected_claims(), &attested_claims(&manifest));
                assert_eq!(deltas.len(), 1, "{key}, schema {declared}: {deltas:#?}");
                assert_eq!(deltas[0].key, format!("artifacts.{key}"));
                assert_eq!(
                    deltas[0].attested.as_deref(),
                    Some(
                        format!("present, but schema {declared} records it only from schema 5 on")
                            .as_str()
                    ),
                    "{key}"
                );
            }
        }
    }

    #[test]
    fn a_static_cli_under_the_other_architecture_is_a_delta() {
        // The platform is part of the claim: an arm64 key recording an
        // amd64 binary is not the row schema 5 promises.
        let mut manifest = schema_5_manifest();
        manifest["artifacts"]["eidola-cli-linux-static-arm64"]["platform"] =
            serde_json::json!("linux/amd64");
        let deltas = compare_claims(&expected_claims(), &attested_claims(&manifest));
        assert_eq!(deltas.len(), 1, "unexpected deltas: {deltas:#?}");
        assert_eq!(deltas[0].key, "artifacts.eidola-cli-linux-static-arm64");
    }

    #[test]
    fn the_macos_cli_at_schema_5_is_a_delta() {
        // Schema 5 retires the row, so a manifest declaring 5 that still
        // carries it has recorded an artifact its own schema does not have —
        // and the static Linux CLI beside it does not excuse it.
        let mut manifest = schema_5_manifest();
        manifest["artifacts"]["eidola-cli-macos-universal"] = macos_cli_row();
        let deltas = compare_claims(&expected_claims(), &attested_claims(&manifest));
        assert_eq!(deltas.len(), 1, "unexpected deltas: {deltas:#?}");
        assert_eq!(deltas[0].key, "artifacts.eidola-cli-macos-universal");
        assert_eq!(
            deltas[0].attested.as_deref(),
            Some("present, but schema 5 records it only through schema 4")
        );
    }

    #[test]
    fn a_manifest_before_schema_5_missing_the_macos_cli_is_a_delta() {
        // The "or absent" on the expected side covers schema 5 having
        // retired the row, not an older schema having lost it.
        for (mut manifest, declared) in [
            (current_manifest(), 2),
            (schema_3_manifest(), 3),
            (schema_4_manifest(), 4),
        ] {
            manifest["artifacts"]
                .as_object_mut()
                .unwrap()
                .remove("eidola-cli-macos-universal");
            let deltas = compare_claims(&expected_claims(), &attested_claims(&manifest));
            assert_eq!(deltas.len(), 1, "schema {declared}: deltas {deltas:#?}");
            assert_eq!(deltas[0].key, "artifacts.eidola-cli-macos-universal");
            assert_eq!(
                deltas[0].attested.as_deref(),
                Some("missing (recorded through schema 4)"),
                "schema {declared}"
            );
        }
    }

    #[test]
    fn schema_5_manifest_missing_an_older_arriving_row_is_a_delta() {
        // Schema 5 is schema 4's set with the CLI rows moved, not instead of
        // it: every row that arrived earlier is still promised.
        for (since, rows) in [
            (3, EXPECTED_ARTIFACTS_SINCE_SCHEMA_3),
            (4, EXPECTED_ARTIFACTS_SINCE_SCHEMA_4),
        ] {
            for (row, _, _) in rows {
                let mut manifest = schema_5_manifest();
                manifest["artifacts"].as_object_mut().unwrap().remove(*row);
                let deltas = compare_claims(&expected_claims(), &attested_claims(&manifest));
                assert_eq!(deltas.len(), 1, "{row}: unexpected deltas: {deltas:#?}");
                assert_eq!(
                    deltas[0].attested.as_deref(),
                    Some(format!("missing (recorded from schema {since} on)").as_str()),
                    "{row}"
                );
            }
        }
    }

    #[test]
    fn the_schema_5_rows_without_the_bump_are_each_a_delta() {
        // The whole schema-5 artifact set under schema 4's number: the
        // retirement and each arrival read as a claim out of shape, so no
        // part of the rotation can be emitted alone.
        let mut manifest = schema_5_manifest();
        manifest["schema_version"] = serde_json::json!(4);
        let deltas = compare_claims(&expected_claims(), &attested_claims(&manifest));
        let mut got: Vec<(&str, Option<&str>)> = deltas
            .iter()
            .map(|d| (d.key.as_str(), d.attested.as_deref()))
            .collect();
        got.sort();
        assert_eq!(
            got,
            [
                (
                    "artifacts.eidola-billing",
                    Some("present, but schema 4 records it only from schema 5 on")
                ),
                (
                    "artifacts.eidola-cli-linux-static-amd64",
                    Some("present, but schema 4 records it only from schema 5 on")
                ),
                (
                    "artifacts.eidola-cli-linux-static-arm64",
                    Some("present, but schema 4 records it only from schema 5 on")
                ),
                (
                    "artifacts.eidola-cli-macos-universal",
                    Some("missing (recorded through schema 4)")
                ),
            ]
        );
    }

    #[test]
    fn schema_5_manifest_missing_the_billing_image_is_a_delta() {
        let mut manifest = schema_5_manifest();
        manifest["artifacts"]
            .as_object_mut()
            .unwrap()
            .remove("eidola-billing");
        let deltas = compare_claims(&expected_claims(), &attested_claims(&manifest));
        assert_eq!(deltas.len(), 1, "unexpected deltas: {deltas:#?}");
        assert_eq!(deltas[0].key, "artifacts.eidola-billing");
        assert_eq!(
            deltas[0].attested.as_deref(),
            Some("missing (recorded from schema 5 through schema 6)")
        );
    }

    #[test]
    fn the_billing_image_before_schema_5_is_a_delta() {
        // Emission without the bump, at every older schema this build reads.
        for (mut manifest, declared) in [
            (current_manifest(), 2),
            (schema_3_manifest(), 3),
            (schema_4_manifest(), 4),
        ] {
            manifest["artifacts"]["eidola-billing"] =
                schema_5_manifest()["artifacts"]["eidola-billing"].clone();
            let deltas = compare_claims(&expected_claims(), &attested_claims(&manifest));
            assert_eq!(deltas.len(), 1, "schema {declared}: deltas {deltas:#?}");
            assert_eq!(deltas[0].key, "artifacts.eidola-billing");
            assert_eq!(
                deltas[0].attested.as_deref(),
                Some(
                    format!("present, but schema {declared} records it only from schema 5 on")
                        .as_str()
                )
            );
        }
    }

    #[test]
    fn schema_4_manifest_with_its_own_rows_is_not_a_claims_change() {
        let deltas = compare_claims(&expected_claims(), &attested_claims(&schema_4_manifest()));
        assert!(deltas.is_empty(), "unexpected deltas: {deltas:#?}");
    }

    #[test]
    fn schema_4_manifest_missing_the_engine_image_is_a_delta() {
        let mut manifest = schema_4_manifest();
        manifest["artifacts"]
            .as_object_mut()
            .unwrap()
            .remove("eidola-server-engine");
        let deltas = compare_claims(&expected_claims(), &attested_claims(&manifest));
        assert_eq!(deltas.len(), 1, "unexpected deltas: {deltas:#?}");
        assert_eq!(deltas[0].key, "artifacts.eidola-server-engine");
        assert_eq!(
            deltas[0].attested.as_deref(),
            Some("missing (recorded from schema 4 on)")
        );
    }

    #[test]
    fn the_engine_image_before_schema_4_is_a_delta() {
        // Emission without the bump, at both older schemas this build reads.
        for (mut manifest, declared) in [(current_manifest(), 2), (schema_3_manifest(), 3)] {
            manifest["artifacts"]["eidola-server-engine"] =
                schema_4_manifest()["artifacts"]["eidola-server-engine"].clone();
            let deltas = compare_claims(&expected_claims(), &attested_claims(&manifest));
            assert_eq!(deltas.len(), 1, "schema {declared}: deltas {deltas:#?}");
            assert_eq!(deltas[0].key, "artifacts.eidola-server-engine");
            assert_eq!(
                deltas[0].attested.as_deref(),
                Some(
                    format!("present, but schema {declared} records it only from schema 4 on")
                        .as_str()
                )
            );
        }
    }

    #[test]
    fn schema_4_manifest_missing_a_schema_3_row_is_a_delta() {
        // Schema 4 is schema 3 plus a row, not instead of it.
        for (row, _, _) in EXPECTED_ARTIFACTS_SINCE_SCHEMA_3 {
            let mut manifest = schema_4_manifest();
            manifest["artifacts"].as_object_mut().unwrap().remove(*row);
            let deltas = compare_claims(&expected_claims(), &attested_claims(&manifest));
            assert_eq!(deltas.len(), 1, "{row}: unexpected deltas: {deltas:#?}");
            assert_eq!(
                deltas[0].attested.as_deref(),
                Some("missing (recorded from schema 3 on)"),
                "{row}"
            );
        }
    }

    #[test]
    fn schema_3_manifest_with_its_own_rows_is_not_a_claims_change() {
        let deltas = compare_claims(&expected_claims(), &attested_claims(&schema_3_manifest()));
        assert!(deltas.is_empty(), "unexpected deltas: {deltas:#?}");
    }

    #[test]
    fn schema_2_manifest_without_the_schema_3_rows_is_not_a_claims_change() {
        // Accept-before-emit: this build accepts schema 3, while releases
        // keep emitting schema 2 until the release after. If the new row
        // were required unconditionally, every release in that window would
        // read as ClaimsChanged — the failure mode the rotation exists to
        // avoid.
        let manifest = current_manifest();
        assert_eq!(manifest["schema_version"], serde_json::json!(2));
        let deltas = compare_claims(&expected_claims(), &attested_claims(&manifest));
        assert!(deltas.is_empty(), "unexpected deltas: {deltas:#?}");
    }

    #[test]
    fn schema_3_manifest_missing_a_schema_3_row_is_a_delta() {
        // The other half of the tolerance: a manifest that declares schema 3
        // has promised each row, so dropping one is a weakened claim rather
        // than an older shape.
        for (row, _, _) in EXPECTED_ARTIFACTS_SINCE_SCHEMA_3 {
            let mut manifest = schema_3_manifest();
            manifest["artifacts"].as_object_mut().unwrap().remove(*row);
            let deltas = compare_claims(&expected_claims(), &attested_claims(&manifest));
            assert_eq!(deltas.len(), 1, "{row}: unexpected deltas: {deltas:#?}");
            assert_eq!(deltas[0].key, format!("artifacts.{row}"));
            assert_eq!(
                deltas[0].attested.as_deref(),
                Some("missing (recorded from schema 3 on)"),
                "{row}"
            );
        }
    }

    #[test]
    fn schema_3_rows_present_before_schema_3_are_deltas() {
        // The other side of the rotation. Accept-before-emit means a
        // release must not start recording a row until the version says
        // so — emission without the bump has to be as loud as the bump
        // without emission, or "accepted but not yet emitted" is a claim
        // nothing enforces.
        for (row, _, _) in EXPECTED_ARTIFACTS_SINCE_SCHEMA_3 {
            let mut manifest = current_manifest();
            manifest["artifacts"][*row] = schema_3_manifest()["artifacts"][*row].clone();
            let deltas = compare_claims(&expected_claims(), &attested_claims(&manifest));
            assert_eq!(deltas.len(), 1, "{row}: unexpected deltas: {deltas:#?}");
            assert_eq!(deltas[0].key, format!("artifacts.{row}"));
            assert_eq!(
                deltas[0].attested.as_deref(),
                Some("present, but schema 2 records it only from schema 3 on"),
                "{row}"
            );
        }
    }

    #[test]
    fn the_retired_linux_key_at_schema_3_is_a_delta() {
        // The rename's own accept-before-emit edge, and the reason the
        // retiring row exists at all: schema 3 records the Linux Nix
        // installable as `…-nix-amd64`, so a manifest declaring 3 that
        // still carries the old key has recorded an artifact its own schema
        // does not have. Without this the rename would be readable as a
        // pure addition, and a manifest could quietly claim both.
        let mut manifest = schema_3_manifest();
        manifest["artifacts"]["eidola-gui-linux-amd64"] = serde_json::json!({
            "archiveSha256": "sha256:cccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccc",
            "narHash": "sha256-cc",
            "platform": "linux/amd64",
            "type": "nix"
        });
        let deltas = compare_claims(&expected_claims(), &attested_claims(&manifest));
        assert_eq!(deltas.len(), 1, "unexpected deltas: {deltas:#?}");
        assert_eq!(deltas[0].key, "artifacts.eidola-gui-linux-amd64");
        assert_eq!(
            deltas[0].attested.as_deref(),
            Some("present, but schema 3 records it only through schema 2")
        );
    }

    #[test]
    fn retired_keys_get_no_verdict_below_the_oldest_accepted_schema() {
        // A retiring row is bounded on both sides. The captured schema-1
        // release predates the Linux GUI entirely, so neither its absence
        // nor its presence there says anything about the rename — and the
        // same holds for the macOS CLI row schema 5 retires. The only
        // honest complaint about such a manifest is its schema version, and
        // piling row verdicts on top would make every captured old release
        // read as several problems instead of one.
        for present in [false, true] {
            let mut manifest = current_manifest();
            manifest["schema_version"] = serde_json::json!(1);
            if !present {
                let artifacts = manifest["artifacts"].as_object_mut().unwrap();
                artifacts.remove("eidola-gui-linux-amd64");
                artifacts.remove("eidola-cli-macos-universal");
            }
            let deltas = compare_claims(&expected_claims(), &attested_claims(&manifest));
            assert_eq!(deltas.len(), 1, "present={present}: deltas {deltas:#?}");
            assert_eq!(deltas[0].key, "manifest.schema_version");
        }
    }

    #[test]
    fn schema_2_manifest_missing_the_retired_linux_key_is_a_delta() {
        // And its mirror: while schema 2 is still accepted, a schema-2
        // manifest that drops the row has dropped an artifact. The "or
        // absent" tolerance covers schema 3 having renamed it, not schema 2
        // having lost it.
        let mut manifest = current_manifest();
        manifest["artifacts"]
            .as_object_mut()
            .unwrap()
            .remove("eidola-gui-linux-amd64");
        let deltas = compare_claims(&expected_claims(), &attested_claims(&manifest));
        assert_eq!(deltas.len(), 1, "unexpected deltas: {deltas:#?}");
        assert_eq!(deltas[0].key, "artifacts.eidola-gui-linux-amd64");
        assert_eq!(
            deltas[0].attested.as_deref(),
            Some("missing (recorded through schema 2)")
        );
    }

    #[test]
    fn unrecognized_field_on_any_artifact_row_is_a_delta() {
        // Rows are exact key sets on this side too, for every type — the
        // rule the determinism gate applies to the committed manifest. An
        // extra per-row field is how an unreviewed claim would arrive.
        for (row, field, expected) in [
            (
                "eidola-gui-macos-universal-zip",
                "appleTeamId",
                "file (darwin/universal) — unrecognized field(s): appleTeamId",
            ),
            (
                "eidola-gui-macos-universal",
                "appleSignatureSha256",
                "nix (darwin/universal) — unrecognized field(s): appleSignatureSha256",
            ),
            (
                "eidola-server",
                "notarizationTicket",
                "oci (linux/amd64) — unrecognized field(s): notarizationTicket",
            ),
        ] {
            let mut manifest = schema_3_manifest();
            manifest["artifacts"][row][field] = serde_json::json!("x");
            let deltas = compare_claims(&expected_claims(), &attested_claims(&manifest));
            assert_eq!(deltas.len(), 1, "{row}: unexpected deltas: {deltas:#?}");
            assert_eq!(deltas[0].key, format!("artifacts.{row}"));
            assert_eq!(deltas[0].attested.as_deref(), Some(expected), "{row}");
        }
    }

    #[test]
    fn malformed_file_sha256_is_a_delta() {
        // Every `file` row's whole claim is one hash of one published byte
        // stream — the shipping zip and both Debian packages alike — so a
        // hash that isn't one is the row saying nothing.
        for (row, ty, _) in EXPECTED_ARTIFACTS_SINCE_SCHEMA_3
            .iter()
            .chain(EXPECTED_ARTIFACTS_SINCE_SCHEMA_5)
        {
            if *ty != "file" {
                continue;
            }
            let mut manifest = schema_5_manifest();
            manifest["artifacts"][*row]["sha256"] = serde_json::json!("sha256:nope");
            let deltas = compare_claims(&expected_claims(), &attested_claims(&manifest));
            assert_eq!(deltas.len(), 1, "{row}: unexpected deltas: {deltas:#?}");
            assert_eq!(deltas[0].key, format!("artifacts.{row}"));
            assert!(
                deltas[0].attested.as_deref().unwrap().contains("malformed"),
                "{row}: got {deltas:?}"
            );
        }
    }

    #[test]
    fn current_manifest_shape_matches_expected_claims() {
        let attested = attested_claims(&current_manifest());
        let deltas = compare_claims(&expected_claims(), &attested);
        assert!(deltas.is_empty(), "unexpected deltas: {deltas:#?}");
    }

    #[test]
    fn committed_workspace_manifest_matches_expected_claims() {
        // The real artifact-manifest.json at the workspace root must match
        // the expected claim set — if this fails, either the manifest
        // schema moved without updating `expected_claims`, or vice versa.
        let bytes = include_bytes!("../../../artifact-manifest.json");
        let manifest: serde_json::Value = serde_json::from_slice(bytes).unwrap();
        let deltas = compare_claims(&expected_claims(), &attested_claims(&manifest));
        assert!(deltas.is_empty(), "unexpected deltas: {deltas:#?}");
    }

    #[test]
    fn schema_version_jump_is_a_delta() {
        // Built on the newest shape this build knows, so the schema row is
        // the only thing that can differ.
        let mut manifest = schema_7_manifest();
        manifest["schema_version"] = serde_json::json!(99);
        let deltas = compare_claims(&expected_claims(), &attested_claims(&manifest));
        assert_eq!(deltas.len(), 1);
        assert_eq!(deltas[0].key, "manifest.schema_version");
        assert_eq!(
            deltas[0].expected.as_deref(),
            Some("2 or 3 or 4 or 5 or 6 or 7")
        );
        assert_eq!(deltas[0].attested.as_deref(), Some("99"));
    }

    #[test]
    fn missing_archive_sha256_is_still_nix_on_schema_1() {
        // Schema-1 manifests predate archiveSha256, so its absence there is
        // not a defect: a captured old release must not read as a claims
        // change on that axis.
        let mut manifest = current_manifest();
        manifest["schema_version"] = serde_json::json!(1);
        manifest["artifacts"]["eidola-gui-macos-universal"]
            .as_object_mut()
            .unwrap()
            .remove("archiveSha256");
        // Only the schema_version row differs from this build's expectation.
        let deltas = compare_claims(&expected_claims(), &attested_claims(&manifest));
        assert_eq!(deltas.len(), 1, "unexpected deltas: {deltas:#?}");
        assert_eq!(deltas[0].key, "manifest.schema_version");
    }

    #[test]
    fn missing_archive_sha256_is_a_delta_on_schema_2() {
        // From schema 2 on, archiveSha256 is the only hash a user can check
        // without Nix. A manifest that drops it has weakened the claim and
        // must not pass silently.
        let mut manifest = current_manifest();
        manifest["artifacts"]["eidola-gui-macos-universal"]
            .as_object_mut()
            .unwrap()
            .remove("archiveSha256");
        let deltas = compare_claims(&expected_claims(), &attested_claims(&manifest));
        assert_eq!(deltas.len(), 1, "unexpected deltas: {deltas:#?}");
        assert_eq!(deltas[0].key, "artifacts.eidola-gui-macos-universal");
        assert!(
            deltas[0]
                .attested
                .as_deref()
                .unwrap()
                .contains("archiveSha256"),
            "got: {deltas:?}"
        );
    }

    #[test]
    fn multi_version_schema_support_matches_any_listed_version() {
        // `expected_claims` renders SUPPORTED_MANIFEST_SCHEMA_VERSIONS as
        // "a or b". That set is only real if the comparison honors it —
        // under plain equality a list of length > 1 would make
        // manifest.schema_version a permanent ClaimsChanged for every
        // release. Guarding the comparison directly keeps the affordance
        // usable the next time a version is added.
        assert!(claim_matches("1 or 2", "1"));
        assert!(claim_matches("1 or 2", "2"));
        assert!(!claim_matches("1 or 2", "3"));
        assert!(claim_matches("2", "2"));
        assert!(!claim_matches("2", "1"));
    }

    #[test]
    fn malformed_archive_sha256_is_a_delta() {
        let mut manifest = current_manifest();
        manifest["artifacts"]["eidola-gui-macos-universal"]["archiveSha256"] =
            serde_json::json!("not-a-digest");
        let deltas = compare_claims(&expected_claims(), &attested_claims(&manifest));
        assert_eq!(deltas.len(), 1);
        assert_eq!(deltas[0].key, "artifacts.eidola-gui-macos-universal");
        assert!(
            deltas[0]
                .attested
                .as_deref()
                .unwrap()
                .contains("archiveSha256"),
            "got: {deltas:?}"
        );
    }

    #[test]
    fn disappearing_enclave_platform_is_a_delta() {
        let mut manifest = current_manifest();
        manifest["enclave"]
            .as_object_mut()
            .unwrap()
            .remove("sev_snp");
        let deltas = compare_claims(&expected_claims(), &attested_claims(&manifest));
        let keys: Vec<&str> = deltas.iter().map(|d| d.key.as_str()).collect();
        assert_eq!(keys, ["enclave.platform"]);
        assert!(
            deltas.iter().all(|d| d.attested.is_none()),
            "claims should be absent"
        );
    }

    /// A TDX machine policy the attesting client compiles: the committed
    /// MiMo engine deployment's.
    fn tdx_block() -> serde_json::Value {
        serde_json::json!({
            "mrtd": "5d4ccd0da195adf465c058a101a9c1330550a6b0bb18461a4dd3d124bfcb07326a7217bb2957f07c9b0f3641eb784de5",
            "mrconfigid": format!("{}{}", "b".repeat(64), "0".repeat(32)),
            "policy": {
                "cached_keys": "true",
                "dynamic_platform": "true",
                "minimum_tcb_evaluation_data_number": 19,
                "minimum_tee_tcb_svn": "03010200000000000000000000000000",
                "mr_seam": ["aef4ed3e686fe6cf44c9a8d1cc63105443b558ac4f40c282abf78271e9a4586c50408c8584c7b43fd21edb736700ba5f"],
                "ppids": ["9e2d1e4f1e26f3347d5d7ddd3841f9f4"],
                "qe_vendor_id": "939a7233f79c4ca9940a0db3957f0607",
                "smt_enabled": "false",
                "td_attributes": "0000001000000000",
                "xfam": "e702060000000000"
            }
        })
    }

    /// The server may run in either TEE: a release stating a whole `tdx`
    /// block in place of the `sev_snp` one is no change in the claims, at
    /// every manifest schema this build reads.
    #[test]
    fn a_server_on_tdx_is_the_same_claims() {
        for schema in SUPPORTED_MANIFEST_SCHEMA_VERSIONS {
            let mut manifest = current_manifest();
            let enclave = manifest["enclave"].as_object_mut().unwrap();
            enclave.remove("sev_snp");
            enclave.insert("tdx".into(), tdx_block());
            manifest["schema_version"] = (*schema).into();
            let attested = attested_claims(&manifest);
            let enclave_deltas: Vec<ClaimDelta> = compare_claims(&expected_claims(), &attested)
                .into_iter()
                .filter(|d| d.key.starts_with("enclave."))
                .collect();
            assert!(
                enclave_deltas.is_empty(),
                "schema {schema}: {enclave_deltas:?}"
            );
        }
    }

    /// A platform block is whole or absent, there is exactly one, and a TDX
    /// block is one the attesting client compiles: anything else is a
    /// changed threat model.
    #[test]
    fn a_platform_block_in_part_twice_or_unsafe_is_a_delta() {
        let deltas_of = |edit: &dyn Fn(&mut serde_json::Map<String, serde_json::Value>)| {
            let mut manifest = current_manifest();
            edit(manifest["enclave"].as_object_mut().unwrap());
            compare_claims(&expected_claims(), &attested_claims(&manifest))
        };
        let tdx = |enclave: &mut serde_json::Map<String, serde_json::Value>| {
            enclave.remove("sev_snp");
            enclave.insert("tdx".into(), tdx_block());
        };
        let keys = |deltas: Vec<ClaimDelta>| -> Vec<String> {
            deltas.into_iter().map(|d| d.key).collect()
        };
        // Both blocks.
        let both = deltas_of(&|e| {
            e.insert("tdx".into(), tdx_block());
        });
        assert_eq!(keys(both), ["enclave.platform"]);
        // An SEV-SNP block missing its HOST_DATA, and a TDX block missing its
        // policy.
        let partial = deltas_of(&|e| {
            e["sev_snp"].as_object_mut().unwrap().remove("host_data");
        });
        assert_eq!(keys(partial), ["enclave.sev_snp.host_data"]);
        let partial = deltas_of(&|e| {
            tdx(e);
            e["tdx"].as_object_mut().unwrap().remove("policy");
        });
        assert_eq!(keys(partial), ["enclave.tdx.policy"]);
        // A TDX policy allowing DEBUG, one naming no machine, an MRCONFIGID
        // that is not a config hash, and an unknown member.
        for (edit, key) in [
            (
                &(|e: &mut serde_json::Map<String, serde_json::Value>| {
                    e["tdx"]["policy"]["td_attributes"] = "0100001000000000".into();
                }) as &dyn Fn(&mut serde_json::Map<String, serde_json::Value>),
                "enclave.tdx.policy",
            ),
            (
                &|e: &mut serde_json::Map<String, serde_json::Value>| {
                    e["tdx"]["policy"]["ppids"] = serde_json::json!([]);
                },
                "enclave.tdx.policy",
            ),
            (
                &|e: &mut serde_json::Map<String, serde_json::Value>| {
                    e["tdx"]["mrconfigid"] = "b".repeat(96).into();
                },
                "enclave.tdx.mrconfigid",
            ),
            (
                &|e: &mut serde_json::Map<String, serde_json::Value>| {
                    e["tdx"]["rtmr0"] = "0".repeat(96).into();
                },
                "enclave.tdx.rtmr0",
            ),
        ] {
            let deltas = deltas_of(&|e| {
                tdx(e);
                edit(e);
            });
            assert!(
                keys(deltas.clone()).contains(&key.to_string()),
                "{key}: {deltas:?}"
            );
        }
    }

    /// A manifest from before the IGVM launch model (the captured v0.0.8
    /// release's enclave block) states a different server identity: every
    /// field it carries is unrecognized and every field this build pins is
    /// missing, which is the "threat model changed" answer, not an update.
    #[test]
    fn a_kernel_cmdline_enclave_block_is_a_changed_threat_model() {
        let mut manifest = current_manifest();
        manifest["enclave"] = serde_json::json!({
            "cmdline": "readonly=on root=/dev/mapper/root",
            "snp_measurement": "a".repeat(96),
            "tdx_measurement": {"rtmr1": "b".repeat(96), "rtmr2": "c".repeat(96)}
        });
        let deltas = compare_claims(&expected_claims(), &attested_claims(&manifest));
        for key in ["enclave.cvm_version", "enclave.platform"] {
            assert!(
                deltas.iter().any(|d| d.key == key && d.attested.is_none()),
                "{key}: {deltas:?}"
            );
        }
        for key in [
            "enclave.cmdline",
            "enclave.snp_measurement",
            "enclave.tdx_measurement",
        ] {
            assert!(
                deltas.iter().any(|d| d.key == key && d.expected.is_none()),
                "{key}: {deltas:?}"
            );
        }
    }

    #[test]
    fn an_unrecognized_sev_snp_field_is_a_delta() {
        let mut manifest = current_manifest();
        manifest["enclave"]["sev_snp"]["vmpl"] = serde_json::json!(0);
        let deltas = compare_claims(&expected_claims(), &attested_claims(&manifest));
        assert_eq!(deltas.len(), 1);
        assert_eq!(deltas[0].key, "enclave.sev_snp.vmpl");
    }

    #[test]
    fn unrecognized_artifact_type_is_a_delta() {
        let mut manifest = current_manifest();
        manifest["artifacts"]["eidola-server"]["type"] = serde_json::json!("flatpak");
        let deltas = compare_claims(&expected_claims(), &attested_claims(&manifest));
        assert_eq!(deltas.len(), 1);
        assert_eq!(deltas[0].key, "artifacts.eidola-server");
        assert!(
            deltas[0].attested.as_deref().unwrap().contains("flatpak"),
            "got: {deltas:?}"
        );
    }

    #[test]
    fn extra_artifact_entry_is_a_delta() {
        let mut manifest = current_manifest();
        manifest["artifacts"]["eidola-android"] = serde_json::json!({
            "digest": "sha256:dd", "platform": "android/arm64", "type": "oci"
        });
        let deltas = compare_claims(&expected_claims(), &attested_claims(&manifest));
        assert_eq!(deltas.len(), 1);
        assert_eq!(deltas[0].key, "artifacts.eidola-android");
        assert!(deltas[0].expected.is_none());
    }

    #[test]
    fn unrecognized_top_level_field_is_a_delta() {
        let mut manifest = current_manifest();
        manifest["install_hooks"] = serde_json::json!(["curl | sh"]);
        let deltas = compare_claims(&expected_claims(), &attested_claims(&manifest));
        assert_eq!(deltas.len(), 1);
        assert_eq!(deltas[0].key, "manifest.install_hooks");
        assert_eq!(deltas[0].attested.as_deref(), Some("unrecognized field"));
    }

    #[test]
    fn malformed_measurement_is_a_delta() {
        for (field, value) in [
            ("measurement", serde_json::json!("deadbeef")),
            ("host_data", serde_json::json!("a".repeat(96))),
            ("guest_policy", serde_json::json!("196915")),
        ] {
            let mut manifest = current_manifest();
            manifest["enclave"]["sev_snp"][field] = value;
            let deltas = compare_claims(&expected_claims(), &attested_claims(&manifest));
            assert_eq!(deltas.len(), 1, "{field}");
            assert!(
                deltas[0].attested.as_deref().unwrap().contains("malformed"),
                "{field}: {deltas:?}"
            );
        }
        let mut manifest = current_manifest();
        manifest["enclave"]["cvm_version"] = serde_json::json!("0.15.3-rc.1");
        let deltas = compare_claims(&expected_claims(), &attested_claims(&manifest));
        assert_eq!(deltas.len(), 1);
        assert!(deltas[0].attested.as_deref().unwrap().contains("malformed"));
    }

    #[test]
    fn non_object_manifest_is_all_deltas() {
        let attested = attested_claims(&serde_json::json!("just a string"));
        assert_eq!(attested.len(), 1);
        assert_eq!(attested[0].key, "manifest");
        let deltas = compare_claims(&expected_claims(), &attested);
        // Every expected claim missing — except the rows whose absence an
        // older accepted schema makes legitimate — plus the one "not a JSON
        // object" extra.
        let tolerated = expected_claims()
            .iter()
            .filter(|c| c.value.ends_with(ABSENT_CLAIM))
            .count();
        assert_eq!(deltas.len(), expected_claims().len() - tolerated + 1);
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
