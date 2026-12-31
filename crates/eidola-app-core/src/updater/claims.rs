//! What this build expects an authentic release manifest to state, what a
//! manifest does state, and the difference.
//!
//! "Expected claims" are made concrete by [`expected_claims`]: claim
//! *types and structure*, never values (digests and measurements
//! legitimately change every release). Derived from the embedded trust
//! root plus the `artifact-manifest.json` schema this build was built
//! against:
//!
//! | Claim key | Expected value | Derivation |
//! |---|---|---|
//! | `manifest.schema_version` | `7` | [`SUPPORTED_MANIFEST_SCHEMA_VERSIONS`] — the manifest shapes this module's parser understands; a jump outside the set is a release-gated trust event (`docs/trust-root.md`) |
//! | `enclave.cvm_version` | `platform release with its manifest pinned (VERSION@sha256)` | the embedded trust root pins the paired server's launch identity in the IGVM launch model (`trust_root::server_pin`), which is the launch of one release image |
//! | `enclave.igvm_sha256` | `IGVM image hash (32-byte hex)` | ditto: the image the launch measurement is computed over |
//! | `enclave.platform` | `sev_snp or tdx` | the TEE the server runs in: exactly one of the `sev_snp` and `tdx` blocks, either of which a release may state (the IGVM releases publish every image for both). Derived from which blocks the manifest carries, never from a member of its own |
//! | `enclave.sev_snp.measurement` | `SEV-SNP launch measurement (48-byte hex) or absent` | the `sev_snp` block, whole when present: the launch digest (`trust_root::SERVER_LAUNCH_MEASUREMENT` on an SEV-SNP build) |
//! | `enclave.sev_snp.host_data` | `SEV-SNP HOST_DATA, the config hash (32-byte hex) or absent` | ditto: what binds the server's config, since the digest is the same for every deployment of an image |
//! | `enclave.sev_snp.guest_policy` | `SEV-SNP guest policy (0x-prefixed hex) or absent` | ditto |
//! | `enclave.tdx.mrtd` | `TDX MRTD (48-byte hex) or absent` | the `tdx` block, whole when present: the image's MRTD |
//! | `enclave.tdx.mrconfigid` | `TDX MRCONFIGID, the config hash and 16 zero bytes (48-byte hex) or absent` | ditto: what binds the server's config |
//! | `enclave.tdx.policy` | `TDX machine policy the attesting client compiles or absent` | ditto: the machine policy, held to the verifier's own pin compiler (`tinfoil_verifier::validate_pins`) with the block's MRTD and MRCONFIGID |
//! | `artifacts.<name>` | `<type> (<platform>)` | [`ARTIFACTS`]: one row for each artifact the manifest records |
//!
//! While a rotation is under way, a row that only some accepted schemas
//! record reads `… or absent`, and each manifest is held to the schema it
//! declares.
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
//! `archiveSha256` is mandatory on a `nix` row: it is the only artifact hash
//! a user can check without Nix.
//!
//! A build **accepts** a new manifest schema one release before any release
//! **emits** it (`releases/README.md`), so between those releases this module
//! reads the old and the new shape as equally authentic, while still refusing
//! a manifest that declares the new schema and omits what that schema
//! promises, *or* records a row the schema it declares does not have.
//! Tolerance runs in one direction only: the shape a manifest announces is
//! the shape it is held to.

use serde::{Deserialize, Serialize};

use crate::trust_root;

/// `artifact-manifest.json` `schema_version` values this build can parse
/// structurally. Distinct from `trust_root::SUPPORTED_RELEASE_SCHEMA_VERSIONS`
/// (which pins `release.json`, the install pipeline's index); this pins the
/// manifest shape [`attested_claims`] walks. A version outside this set is a
/// *claims change* (authentic but unintelligible to this build), not a
/// verification failure.
pub const SUPPORTED_MANIFEST_SCHEMA_VERSIONS: &[u32] = &[7];

/// One artifact the manifest records. Structure only: digests are values and
/// legitimately change every release.
struct ArtifactRow {
    name: &'static str,
    ty: &'static str,
    platform: &'static str,
    /// The first schema that records it; 0 when every accepted schema does.
    since: u64,
    /// The first schema that no longer records it.
    until: Option<u64>,
}

impl ArtifactRow {
    /// A row every accepted schema records.
    const fn always(name: &'static str, ty: &'static str, platform: &'static str) -> Self {
        Self {
            name,
            ty,
            platform,
            since: 0,
            until: None,
        }
    }

    fn recorded_in(&self, schema: u64) -> bool {
        schema >= self.since && self.until.is_none_or(|until| schema < until)
    }

    /// The schemas that record it, for a manifest that disagrees.
    fn range(&self) -> String {
        match (self.since, self.until) {
            (0, None) => "by every schema".into(),
            (since, None) => format!("from schema {since} on"),
            (0, Some(until)) => format!("through schema {}", until - 1),
            (since, Some(until)) => format!("from schema {since} through schema {}", until - 1),
        }
    }
}

/// The artifacts an accepted manifest records (`releases/README.md` says what
/// each is). A name is part of the schema: changing one is a rotation, with
/// the old name retiring and the new one arriving at the same number.
const ARTIFACTS: &[ArtifactRow] = &[
    ArtifactRow::always("eidola-cli", "oci", "linux/amd64"),
    ArtifactRow::always("eidola-gui-macos-universal", "nix", "darwin/universal"),
    ArtifactRow::always("eidola-postgres", "oci", "linux/amd64"),
    ArtifactRow::always("eidola-server", "oci", "linux/amd64"),
    ArtifactRow::always("eidola-gui-linux-deb-amd64", "file", "linux/amd64"),
    ArtifactRow::always("eidola-gui-linux-deb-arm64", "file", "linux/arm64"),
    ArtifactRow::always("eidola-gui-linux-nix-amd64", "nix", "linux/amd64"),
    ArtifactRow::always("eidola-gui-macos-universal-zip", "file", "darwin/universal"),
    ArtifactRow::always("eidola-server-engine", "oci", "linux/amd64"),
    ArtifactRow::always("eidola-cli-linux-static-amd64", "file", "linux/amd64"),
    ArtifactRow::always("eidola-cli-linux-static-arm64", "file", "linux/arm64"),
    // Unsigned: a function of source, which a published signed APK reduces to
    // once its signature is stripped.
    ArtifactRow::always("eidola-mobile-android-apk", "file", "android/universal"),
    ArtifactRow::always(
        super::mobile::row::BUNDLE_KEY,
        super::mobile::row::BUNDLE_TYPE,
        super::mobile::row::BUNDLE_PLATFORM,
    ),
    ArtifactRow::always("eidola-billing-worker", "oci", "linux/amd64"),
    ArtifactRow::always("eidola-server-accounts", "oci", "linux/amd64"),
];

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

impl ClaimsComparison {
    /// Compare what `manifest` states with what this build expects, and add
    /// each claim one of its `attestations` leaves out.
    pub fn new(
        expected: &[ExpectedClaim],
        manifest: &serde_json::Value,
        attestations: &[super::VerifiedAttestation],
    ) -> Self {
        let attested = attested_claims(manifest);
        let mut deltas = compare_claims(expected, &attested);
        deltas.extend(attestations.iter().flat_map(|att| {
            att.unaffirmed.iter().map(|claim| ClaimDelta {
                key: format!("unaffirmed/{}/{}", att.fingerprint_hex, claim.claim_id),
                expected: Some(claim.statement.clone()),
                attested: claim.note.clone(),
            })
        }));
        Self {
            expected: expected.iter().map(Claim::from).collect(),
            attested,
            deltas,
        }
    }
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

/// What this build expects of one claim: the values it accepts, and whether
/// the claim may be missing.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExpectedClaim {
    pub key: String,
    pub accepted: Vec<String>,
    /// The claim may be absent: a platform block for the other TEE, or a row
    /// some accepted schema does not record.
    pub optional: bool,
}

impl ExpectedClaim {
    fn one(key: impl Into<String>, value: impl Into<String>) -> Self {
        Self {
            key: key.into(),
            accepted: vec![value.into()],
            optional: false,
        }
    }

    fn matches(&self, attested: Option<&str>) -> bool {
        match attested {
            Some(value) => self.accepted.iter().any(|accepted| accepted == value),
            None => self.optional,
        }
    }
}

/// The value as a reader sees it: `a or b`, `a or absent`.
impl std::fmt::Display for ExpectedClaim {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.accepted.join(" or "))?;
        if self.optional {
            f.write_str(" or absent")?;
        }
        Ok(())
    }
}

/// Exactly this claim.
impl From<Claim> for ExpectedClaim {
    fn from(claim: Claim) -> Self {
        Self::one(claim.key, claim.value)
    }
}

/// The claim as it is shown and stored.
impl From<&ExpectedClaim> for Claim {
    fn from(expected: &ExpectedClaim) -> Self {
        Self {
            key: expected.key.clone(),
            value: expected.to_string(),
        }
    }
}

const CVM_VERSION_CLAIM_VALUE: &str = "platform release with its manifest pinned (VERSION@sha256)";
const IGVM_CLAIM_VALUE: &str = "IGVM image hash (32-byte hex)";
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
pub fn expected_claims() -> Vec<ExpectedClaim> {
    expected_claims_for(SUPPORTED_MANIFEST_SCHEMA_VERSIONS, ARTIFACTS)
}

/// [`expected_claims`] over given schemas and rows, so a rotation is testable
/// at sets this build does not have.
fn expected_claims_for(supported: &[u32], artifacts: &[ArtifactRow]) -> Vec<ExpectedClaim> {
    let mut claims = vec![ExpectedClaim {
        key: "manifest.schema_version".into(),
        accepted: supported.iter().map(u32::to_string).collect(),
        optional: false,
    }];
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
        claims.push(ExpectedClaim::one(
            "enclave.cvm_version",
            CVM_VERSION_CLAIM_VALUE,
        ));
        claims.push(ExpectedClaim::one("enclave.igvm_sha256", IGVM_CLAIM_VALUE));
        claims.push(ExpectedClaim {
            key: "enclave.platform".into(),
            accepted: PLATFORM_BLOCKS
                .iter()
                .map(|(block, _)| (*block).into())
                .collect(),
            optional: false,
        });
        for (block, members) in PLATFORM_BLOCKS {
            for (member, value) in *members {
                claims.push(ExpectedClaim {
                    optional: true,
                    ..ExpectedClaim::one(format!("enclave.{block}.{member}"), *value)
                });
            }
        }
    }
    // A row is expected while some accepted schema records it, and may be
    // absent while some accepted schema does not.
    for row in artifacts {
        let recorded = |v: &u32| row.recorded_in(u64::from(*v));
        if supported.iter().any(recorded) {
            claims.push(ExpectedClaim {
                optional: !supported.iter().all(recorded),
                ..ExpectedClaim::one(
                    format!("artifacts.{}", row.name),
                    format!("{} ({})", row.ty, row.platform),
                )
            });
        }
    }
    claims
}

/// Extract the structural claims an attested manifest actually makes.
/// Values describe shape, never content; unknown fields and unrecognized
/// artifact types surface as extra claims so they show up in the diff.
pub fn attested_claims(manifest: &serde_json::Value) -> Vec<Claim> {
    attested_claims_for(manifest, ARTIFACTS)
}

fn attested_claims_for(manifest: &serde_json::Value, rows: &[ArtifactRow]) -> Vec<Claim> {
    let Some(obj) = manifest.as_object() else {
        return vec![Claim {
            key: "manifest".into(),
            value: "not a JSON object".into(),
        }];
    };

    let mut claims = Vec::new();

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
            // The rows are held to the schema the manifest declares. One that
            // declares none is held to the newest: the field's absence is a
            // delta of its own, and an older reading would let a manifest
            // escape a requirement by dropping the field.
            let declared = obj.get("schema_version").and_then(|v| v.as_u64());
            let recorded = |row: &ArtifactRow| row.recorded_in(declared.unwrap_or(u64::MAX));
            for (name, entry) in artifacts_obj {
                let row = rows.iter().find(|row| row.name == name);
                claims.push(Claim {
                    key: format!("artifacts.{name}"),
                    // A row the declared schema does not record is a claim
                    // made outside the shape it was announced under, whether
                    // it arrived too early or outlived its schema.
                    value: match row.filter(|row| !recorded(row)) {
                        Some(row) => format!(
                            "present, but schema {} does not record it (recorded {})",
                            declared.map_or_else(|| "«missing»".into(), |v| v.to_string()),
                            row.range()
                        ),
                        None => describe_artifact(entry),
                    },
                });
            }
            // A row the declared schema requires and the manifest lacks is a
            // claim it stopped making, so it is stated: the expected side may
            // allow the row to be absent under another schema.
            for row in rows {
                if recorded(row) && !artifacts_obj.contains_key(row.name) {
                    claims.push(Claim {
                        key: format!("artifacts.{}", row.name),
                        value: format!("missing (recorded {})", row.range()),
                    });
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

/// Describe one artifact entry's *shape*.
///
/// A row's fields are an exact set, not a minimum. An unrecognized field is
/// a structural change to what the release is claiming — the same reading
/// this module already gives an unrecognized top-level or enclave field,
/// and the same rule `scripts/check-manifest-determinism.py` enforces on
/// the committed manifest. A verifier that accepted extras would let an
/// authentic release grow a per-row claim (an Apple hash, a Team ID) that
/// no user ever reviewed.
fn describe_artifact(entry: &serde_json::Value) -> String {
    let Some(obj) = entry.as_object() else {
        return "present but not an object".into();
    };
    let platform = obj
        .get("platform")
        .and_then(|p| p.as_str())
        .unwrap_or("missing platform");
    let described = describe_artifact_fields(obj, platform);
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
            // The only hash of the row a user can check without Nix.
            let archive_ok = is_sha256_hex(obj.get("archiveSha256"));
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

/// Diff two claim lists by key. Rows appear in expected order first, then
/// extra attested claims in their manifest order.
pub fn compare_claims(expected: &[ExpectedClaim], attested: &[Claim]) -> Vec<ClaimDelta> {
    let mut deltas = Vec::new();
    for exp in expected {
        let value = attested
            .iter()
            .find(|a| a.key == exp.key)
            .map(|a| a.value.as_str());
        if !exp.matches(value) {
            deltas.push(ClaimDelta {
                key: exp.key.clone(),
                expected: Some(exp.to_string()),
                attested: value.map(Into::into),
            });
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

#[cfg(test)]
mod tests {
    use super::*;

    /// The manifest the emitter composes from its real producers over fixture
    /// inputs (`scripts/test-manifest-composition.sh` holds the file to them).
    fn current_manifest() -> serde_json::Value {
        serde_json::from_slice(include_bytes!(
            "../../../../scripts/fixtures/manifest-determinism/good-schema-7-emitted.json"
        ))
        .unwrap()
    }

    fn deltas_of(manifest: &serde_json::Value) -> Vec<ClaimDelta> {
        compare_claims(&expected_claims(), &attested_claims(manifest))
    }

    /// The client's table is written on its own, so a row dropped from the
    /// generator's is a disagreement here and not a row nobody expects.
    #[test]
    fn the_generator_s_table_of_artifacts_is_this_one() {
        let table: Vec<serde_json::Value> =
            serde_json::from_slice(include_bytes!("../../../../releases/artifacts.json")).unwrap();
        let mut generated: Vec<_> = table
            .iter()
            .map(|row| ["key", "type", "platform"].map(|field| row[field].as_str().unwrap()))
            .collect();
        let schema = current_manifest()["schema_version"].as_u64().unwrap();
        let mut expected: Vec<_> = ARTIFACTS
            .iter()
            .filter(|row| row.recorded_in(schema))
            .map(|row| [row.name, row.ty, row.platform])
            .collect();
        generated.sort_unstable();
        expected.sort_unstable();
        assert_eq!(generated, expected);
    }

    #[test]
    fn expected_claims_documented_set() {
        let claims: Vec<(String, String)> = expected_claims()
            .iter()
            .map(|c| (c.key.clone(), c.to_string()))
            .collect();
        let claims: Vec<(&str, &str)> = claims
            .iter()
            .map(|(key, value)| (key.as_str(), value.as_str()))
            .collect();
        assert_eq!(
            claims,
            [
                ("manifest.schema_version", "7"),
                (
                    "enclave.cvm_version",
                    "platform release with its manifest pinned (VERSION@sha256)"
                ),
                ("enclave.igvm_sha256", "IGVM image hash (32-byte hex)"),
                ("enclave.platform", "sev_snp or tdx"),
                (
                    "enclave.sev_snp.measurement",
                    "SEV-SNP launch measurement (48-byte hex) or absent"
                ),
                (
                    "enclave.sev_snp.host_data",
                    "SEV-SNP HOST_DATA, the config hash (32-byte hex) or absent"
                ),
                (
                    "enclave.sev_snp.guest_policy",
                    "SEV-SNP guest policy (0x-prefixed hex) or absent"
                ),
                ("enclave.tdx.mrtd", "TDX MRTD (48-byte hex) or absent"),
                (
                    "enclave.tdx.mrconfigid",
                    "TDX MRCONFIGID, the config hash and 16 zero bytes (48-byte hex) or absent"
                ),
                (
                    "enclave.tdx.policy",
                    "TDX machine policy the attesting client compiles or absent"
                ),
                ("artifacts.eidola-cli", "oci (linux/amd64)"),
                (
                    "artifacts.eidola-gui-macos-universal",
                    "nix (darwin/universal)"
                ),
                ("artifacts.eidola-postgres", "oci (linux/amd64)"),
                ("artifacts.eidola-server", "oci (linux/amd64)"),
                ("artifacts.eidola-gui-linux-deb-amd64", "file (linux/amd64)"),
                ("artifacts.eidola-gui-linux-deb-arm64", "file (linux/arm64)"),
                ("artifacts.eidola-gui-linux-nix-amd64", "nix (linux/amd64)"),
                (
                    "artifacts.eidola-gui-macos-universal-zip",
                    "file (darwin/universal)"
                ),
                ("artifacts.eidola-server-engine", "oci (linux/amd64)"),
                (
                    "artifacts.eidola-cli-linux-static-amd64",
                    "file (linux/amd64)"
                ),
                (
                    "artifacts.eidola-cli-linux-static-arm64",
                    "file (linux/arm64)"
                ),
                (
                    "artifacts.eidola-mobile-android-apk",
                    "file (android/universal)"
                ),
                ("artifacts.eidola-mobile-bundle", "bundle (webview/wasm32)"),
                ("artifacts.eidola-billing-worker", "oci (linux/amd64)"),
                ("artifacts.eidola-server-accounts", "oci (linux/amd64)"),
            ]
        );
    }

    #[test]
    fn the_emitter_s_manifest_is_not_a_claims_change() {
        let deltas = deltas_of(&current_manifest());
        assert!(deltas.is_empty(), "unexpected deltas: {deltas:#?}");
        crate::updater::mobile::row::BundleRow::from_value(
            &current_manifest()["artifacts"]["eidola-mobile-bundle"],
        )
        .expect("the emitted bundle row is one the mobile updater reads");
    }

    #[test]
    fn a_missing_artifact_is_a_delta() {
        for row in ARTIFACTS {
            let mut manifest = current_manifest();
            manifest["artifacts"]
                .as_object_mut()
                .unwrap()
                .remove(row.name)
                .expect("the emitted manifest records every row");
            let deltas = deltas_of(&manifest);
            assert_eq!(deltas.len(), 1, "{}: {deltas:#?}", row.name);
            assert_eq!(deltas[0].key, format!("artifacts.{}", row.name));
            assert_eq!(
                deltas[0].attested.as_deref(),
                Some("missing (recorded by every schema)")
            );
        }
    }

    /// A rotation from schema 7 to 8, while both are accepted: `old` retires
    /// and `new` arrives. `brief` is recorded by schema 8 alone.
    const ROTATION: &[ArtifactRow] = &[
        ArtifactRow::always("kept", "oci", "linux/amd64"),
        ArtifactRow {
            until: Some(8),
            ..ArtifactRow::always("old", "oci", "linux/amd64")
        },
        ArtifactRow {
            since: 8,
            ..ArtifactRow::always("new", "oci", "linux/amd64")
        },
        ArtifactRow {
            since: 8,
            until: Some(9),
            ..ArtifactRow::always("brief", "oci", "linux/amd64")
        },
    ];

    /// What differs under `supported`, as `(name, attested)`, for a manifest
    /// recording `names` and declaring `schema`.
    fn rotation_deltas(
        supported: &[u32],
        schema: Option<u64>,
        names: &[&str],
    ) -> Vec<(String, Option<String>)> {
        let mut manifest = serde_json::json!({"artifacts": {}});
        if let Some(schema) = schema {
            manifest["schema_version"] = schema.into();
        }
        for name in names {
            manifest["artifacts"][*name] = serde_json::json!({
                "digest": "sha256:aa", "platform": "linux/amd64", "type": "oci"
            });
        }
        compare_claims(
            &expected_claims_for(supported, ROTATION),
            &attested_claims_for(&manifest, ROTATION),
        )
        .into_iter()
        .filter(|d| !d.key.starts_with("enclave."))
        .map(|d| (d.key.replace("artifacts.", ""), d.attested))
        .collect()
    }

    #[test]
    fn a_rotation_reads_the_old_and_the_new_shape_and_nothing_between() {
        let both = &[7, 8];
        let delta = |name: &str, attested: &str| (name.to_string(), Some(attested.to_string()));

        assert_eq!(rotation_deltas(both, Some(7), &["kept", "old"]), []);
        assert_eq!(
            rotation_deltas(both, Some(8), &["kept", "new", "brief"]),
            []
        );

        // Each shape without its own row.
        assert_eq!(
            rotation_deltas(both, Some(7), &["kept"]),
            [delta("old", "missing (recorded through schema 7)")]
        );
        assert_eq!(
            rotation_deltas(both, Some(8), &["kept"]),
            [
                delta("new", "missing (recorded from schema 8 on)"),
                delta("brief", "missing (recorded from schema 8 through schema 8)"),
            ]
        );
        // Each with the other's.
        assert_eq!(
            rotation_deltas(both, Some(7), &["kept", "old", "new"]),
            [delta(
                "new",
                "present, but schema 7 does not record it (recorded from schema 8 on)"
            )]
        );
        assert_eq!(
            rotation_deltas(both, Some(8), &["kept", "old", "new", "brief"]),
            [delta(
                "old",
                "present, but schema 8 does not record it (recorded through schema 7)"
            )]
        );
        // A manifest declaring no schema is held to the newest shape.
        assert_eq!(
            rotation_deltas(both, None, &["kept", "old"]),
            [
                ("manifest.schema_version".to_string(), None),
                delta(
                    "old",
                    "present, but schema «missing» does not record it (recorded through schema 7)"
                ),
                delta("new", "missing (recorded from schema 8 on)"),
            ]
        );
    }

    #[test]
    fn a_rotation_ends_by_dropping_the_old_schema() {
        let shown = |supported: &[u32]| -> Vec<(String, String)> {
            expected_claims_for(supported, ROTATION)
                .iter()
                .filter(|c| !c.key.starts_with("enclave."))
                .map(|c| (c.key.replace("artifacts.", ""), c.to_string()))
                .collect()
        };
        let row = |name: &str, value: &str| (name.to_string(), value.to_string());
        assert_eq!(
            shown(&[7]),
            [
                row("manifest.schema_version", "7"),
                row("kept", "oci (linux/amd64)"),
                row("old", "oci (linux/amd64)"),
            ]
        );
        assert_eq!(
            shown(&[7, 8]),
            [
                row("manifest.schema_version", "7 or 8"),
                row("kept", "oci (linux/amd64)"),
                row("old", "oci (linux/amd64) or absent"),
                row("new", "oci (linux/amd64) or absent"),
                row("brief", "oci (linux/amd64) or absent"),
            ]
        );
        assert_eq!(
            shown(&[8]),
            [
                row("manifest.schema_version", "8"),
                row("kept", "oci (linux/amd64)"),
                row("new", "oci (linux/amd64)"),
                row("brief", "oci (linux/amd64)"),
            ]
        );
    }

    #[test]
    fn an_accepted_value_containing_or_is_one_value() {
        let expected = [ExpectedClaim::one("k", "a or b")];
        let attested = |value: &str| {
            vec![Claim {
                key: "k".into(),
                value: value.into(),
            }]
        };
        assert!(compare_claims(&expected, &attested("a or b")).is_empty());
        assert_eq!(compare_claims(&expected, &attested("a")).len(), 1);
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
            let mut manifest = current_manifest();
            mutate(&mut manifest["artifacts"]["eidola-mobile-bundle"]);
            let deltas = compare_claims(&expected_claims(), &attested_claims(&manifest));
            assert_eq!(deltas.len(), 1, "{what}: {deltas:#?}");
            assert_eq!(deltas[0].key, "artifacts.eidola-mobile-bundle", "{what}");
        }
    }

    #[test]
    fn the_apk_under_another_platform_is_a_delta() {
        let mut manifest = current_manifest();
        manifest["artifacts"]["eidola-mobile-android-apk"]["platform"] =
            serde_json::json!("android/arm64");
        let deltas = compare_claims(&expected_claims(), &attested_claims(&manifest));
        assert_eq!(deltas.len(), 1, "unexpected deltas: {deltas:#?}");
        assert_eq!(deltas[0].key, "artifacts.eidola-mobile-android-apk");
    }

    #[test]
    fn a_static_cli_under_the_other_architecture_is_a_delta() {
        // The platform is part of the claim: an arm64 key recording an
        // amd64 binary is not the row the schema promises.
        let mut manifest = current_manifest();
        manifest["artifacts"]["eidola-cli-linux-static-arm64"]["platform"] =
            serde_json::json!("linux/amd64");
        let deltas = compare_claims(&expected_claims(), &attested_claims(&manifest));
        assert_eq!(deltas.len(), 1, "unexpected deltas: {deltas:#?}");
        assert_eq!(deltas[0].key, "artifacts.eidola-cli-linux-static-arm64");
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
            let mut manifest = current_manifest();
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
        for row in ARTIFACTS.iter().filter(|row| row.ty == "file") {
            let row = row.name;
            let mut manifest = current_manifest();
            manifest["artifacts"][row]["sha256"] = serde_json::json!("sha256:nope");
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
    fn committed_workspace_manifest_matches_expected_claims() {
        // The real artifact-manifest.json at the workspace root must match
        // the expected claim set — if this fails, either the manifest
        // schema moved without updating `expected_claims`, or vice versa.
        let bytes = include_bytes!("../../../../artifact-manifest.json");
        let manifest: serde_json::Value = serde_json::from_slice(bytes).unwrap();
        let deltas = compare_claims(&expected_claims(), &attested_claims(&manifest));
        assert!(deltas.is_empty(), "unexpected deltas: {deltas:#?}");
    }

    #[test]
    fn schema_version_jump_is_a_delta() {
        let mut manifest = current_manifest();
        manifest["schema_version"] = serde_json::json!(99);
        let deltas = compare_claims(&expected_claims(), &attested_claims(&manifest));
        assert_eq!(deltas.len(), 1);
        assert_eq!(deltas[0].key, "manifest.schema_version");
        assert_eq!(deltas[0].expected.as_deref(), Some("7"));
        assert_eq!(deltas[0].attested.as_deref(), Some("99"));
    }

    #[test]
    fn missing_archive_sha256_is_a_delta() {
        // archiveSha256 is the only hash a user can check without Nix. A
        // manifest that drops it has weakened the claim and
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
    /// block in place of the `sev_snp` one is no change in the claims.
    #[test]
    fn a_server_on_tdx_is_the_same_claims() {
        let mut manifest = current_manifest();
        let enclave = manifest["enclave"].as_object_mut().unwrap();
        enclave.remove("sev_snp");
        enclave.insert("tdx".into(), tdx_block());
        let deltas = deltas_of(&manifest);
        assert!(deltas.is_empty(), "{deltas:?}");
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
        // Every expected claim missing, except those that may be absent, plus
        // the one "not a JSON object" extra.
        let required = expected_claims().iter().filter(|c| !c.optional).count();
        assert_eq!(deltas.len(), required + 1);
    }
}
