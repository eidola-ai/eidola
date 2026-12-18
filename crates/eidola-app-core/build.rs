//! Generates `$OUT_DIR/trust_root.gen.rs` with the pinned trust-root constants
//! the client embeds at build time.
//!
//! Inputs (read from the workspace root):
//!   * `releases/trust/server-enclave.json` — the paired-server enclave
//!     measurement, isolated from `artifact-manifest.json` so the per-artifact
//!     digests (including this crate's own) can't cache-bust the build.
//!   * `releases/trust/trust-constants.json` — non-derivable trust values
//!     (attestant fingerprints, CI identity, schema version pins, update
//!     discovery URLs, server URL template).
//!   * `releases/trust/attestant-labels.json` — installed display names by
//!     P-384 fingerprint, including attestants absent from an offered release.
//!   * `docs/privacy-guarantees.md` — the exact bytes hashed for the
//!     installed release's privacy baseline.
//!   * `releases/trust/sigstore-trusted-root.json` — pinned Sigstore tlog /
//!     Fulcio / CT log keys (snapshot of the upstream TrustedRoot).
//!   * `releases/schema/attestation-templates.json` — pinned claim
//!     templates the verifier re-renders during equality checks.
//!
//!   * `models/<family>/<label>.toml` — the model catalog the gateway
//!     serves, read by the gateway's own reader
//!     (`eidola_common::model_catalog`) and compiled in as
//!     `$OUT_DIR/model_catalog.gen.rs`, so the client can say what a model
//!     choice resolves to, when a tag has moved, and when a model retires,
//!     without asking anyone.
//!
//!   * `releases/trust/engine-enclaves.json` — the Eidola inference-engine
//!     deployments this build accepts, per weights hash: read with the
//!     gateway's own typed parse (`tinfoil_verifier::engine_pins`), every
//!     pin compiled by the attesting client's pin compiler, bound to the
//!     catalog rows one to one by hash, and embedded with each served row's
//!     capabilities as `$OUT_DIR/engine_pins.gen.rs`, so a client can talk
//!     to an engine directly under the pins its gateway would.
//!
//! Each input is rerun-watched. The server URL is derived as
//! `template.replace("{hash}", sha256(launch_measurement_bytes ||
//! config_hash_bytes)[..hash_length_hex_chars])`: on SEV-SNP the launch
//! digest and HOST_DATA, on TDX MRTD and the config hash MRCONFIGID carries.

use std::env;
use std::fs;
use std::path::{Path, PathBuf};

use sha2::{Digest, Sha256};

fn main() {
    let manifest_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR"));
    let workspace_root = manifest_dir
        .parent()
        .and_then(Path::parent)
        .expect("workspace root above crates/eidola-app-core")
        .to_path_buf();

    let server_enclave_path = workspace_root.join("releases/trust/server-enclave.json");
    let trust_constants_path = workspace_root.join("releases/trust/trust-constants.json");
    let attestant_labels_path = workspace_root.join("releases/trust/attestant-labels.json");
    let privacy_guarantees_path = workspace_root.join("docs/privacy-guarantees.md");
    let sigstore_trusted_root_path =
        workspace_root.join("releases/trust/sigstore-trusted-root.json");
    let attestation_templates_path =
        workspace_root.join("releases/schema/attestation-templates.json");

    for p in [
        &server_enclave_path,
        &trust_constants_path,
        &attestant_labels_path,
        &privacy_guarantees_path,
        &sigstore_trusted_root_path,
        &attestation_templates_path,
    ] {
        println!("cargo:rerun-if-changed={}", p.display());
    }
    println!("cargo:rerun-if-changed=build.rs");

    let server_enclave = read_json(&server_enclave_path);
    let trust_constants = read_json(&trust_constants_path);

    // Validate sibling JSON files parse, but include the raw bytes verbatim
    // so the on-disk file is the canonical form (no re-serialization drift).
    let _ = read_json(&sigstore_trusted_root_path);

    // The templates file must load through the same code the verifier
    // uses at runtime — schema_version pin, deny_unknown_fields, all of
    // it — so a file/loader mismatch fails this build instead of every
    // release verification.
    let templates_json = fs::read_to_string(&attestation_templates_path)
        .unwrap_or_else(|e| panic!("read {}: {e}", attestation_templates_path.display()));
    eidola_attestation::load_from_str(&templates_json).unwrap_or_else(|e| {
        panic!(
            "{} is not loadable by the pinned verifier: {e:#}",
            attestation_templates_path.display()
        )
    });

    let enclave_schema_version = get_u32(&server_enclave, "schema_version");
    if enclave_schema_version != 2 {
        panic!(
            "server-enclave.json schema_version `{enclave_schema_version}` is not supported by this build.rs (expected `2`)"
        );
    }
    // The gateway's launch identity on the TEE it runs in: exactly one of
    // `sev_snp` and `tdx`, each in the attesting client's pin shape
    // (`tinfoil_verifier::SevSnpPin`, `TdxPin`), whose pin compiler checks it
    // when the client builds its pins (and `trust_root`'s tests check it).
    let platform = match (server_enclave.get("sev_snp"), server_enclave.get("tdx")) {
        (Some(_), None) => "sev_snp",
        (None, Some(_)) => "tdx",
        _ => panic!("server-enclave.json must have exactly one of `sev_snp` and `tdx`"),
    };
    let mut members = ["cvm_version", "igvm_sha256", platform, "schema_version"];
    members.sort_unstable();
    exact_keys(&server_enclave, &members, "server-enclave.json");
    let cvm_version = get_str(&server_enclave, "cvm_version");
    if cvm_version
        .split_once("@sha256:")
        .is_none_or(|(version, pin)| {
            version.is_empty() || version.contains('+') || !is_lower_hex(pin, 64)
        })
    {
        panic!(
            "server-enclave.json `cvm_version` must be a CPU image release with its manifest \
             pinned (VERSION@sha256:<64 lowercase hex>), got {cvm_version:?}"
        );
    }
    let igvm_sha256 = get_hex_str(&server_enclave, "igvm_sha256", 64);
    let identity = &server_enclave[platform];
    // The launch measurement (which image) and the config hash (which
    // deployment of it), on either TEE.
    let (launch_measurement, config_hash) = match platform {
        "sev_snp" => {
            exact_keys(
                identity,
                &["guest_policy", "host_data", "measurement"],
                "server-enclave.json sev_snp",
            );
            // Its spelling and safety bits are checked by the verifier's pin
            // compiler when the client builds its pins; here, only that it is
            // one.
            if !get_str(identity, "guest_policy").starts_with("0x") {
                panic!("server-enclave.json sev_snp.guest_policy must be 0x-prefixed hex");
            }
            (
                get_hex_str(identity, "measurement", 96),
                get_hex_str(identity, "host_data", 64),
            )
        }
        _ => {
            exact_keys(
                identity,
                &["mrconfigid", "mrtd", "policy"],
                "server-enclave.json tdx",
            );
            // The machine policy's widths and safety bits are the verifier's
            // pin compiler's to check; here, that it names every member.
            exact_keys(
                &identity["policy"],
                &[
                    "cached_keys",
                    "dynamic_platform",
                    "minimum_tcb_evaluation_data_number",
                    "minimum_tee_tcb_svn",
                    "mr_seam",
                    "ppids",
                    "qe_vendor_id",
                    "smt_enabled",
                    "td_attributes",
                    "xfam",
                ],
                "server-enclave.json tdx.policy",
            );
            let mrconfigid = get_hex_str(identity, "mrconfigid", 96);
            // MRCONFIGID is the measured config's SHA-256 and sixteen zero bytes.
            let (hash, rest) = mrconfigid.split_at(64);
            if rest != "0".repeat(32) {
                panic!(
                    "server-enclave.json tdx.mrconfigid must be a config hash and 16 zero bytes"
                );
            }
            (get_hex_str(identity, "mrtd", 96), hash.to_string())
        }
    };
    let mut pin = serde_json::Map::new();
    pin.insert(platform.to_string(), identity.clone());
    let pin_json = serde_json::Value::Object(pin).to_string();

    let url_template = get_str(&trust_constants, "server_url_template");
    let url_hash_length = trust_constants
        .get("server_url_hash_length")
        .and_then(|v| v.as_u64())
        .expect("server_url_hash_length missing or not a number")
        as usize;
    if !url_template.contains("{hash}") {
        panic!("server_url_template must contain `{{hash}}` placeholder");
    }
    let server_url_hash = derive_url_hash(&launch_measurement, &config_hash, url_hash_length);
    let server_url = url_template.replace("{hash}", &server_url_hash);

    let expected_ci_identity_pattern = get_str(&trust_constants, "expected_ci_identity_pattern");
    let expected_ci_issuer = get_str(&trust_constants, "expected_ci_issuer");
    let update_releases_url = get_str(&trust_constants, "update_releases_url");
    if !update_releases_url.starts_with("https://") || update_releases_url.ends_with('/') {
        panic!(
            "update_releases_url must be an https URL with no trailing slash: {update_releases_url:?}"
        );
    }

    let policy_constants: eidola_attestation::TrustConstants =
        serde_json::from_value(trust_constants.clone()).expect("trust constants shape");
    if policy_constants.schema_version != 3 {
        panic!(
            "trust-constants.json schema_version `{}` is not supported by this build.rs \
             (expected `3`)",
            policy_constants.schema_version
        );
    }
    check_apple_signature_policy(&policy_constants.apple_signature_policy);
    let min_human_attestations = policy_constants.min_human_attestations;
    let attestants = eidola_attestation::attestant_keys::attestant_policy(
        &policy_constants.trusted_attestants,
        min_human_attestations,
    )
    .unwrap_or_else(|e| panic!("trust-constants.json attestant policy: {e:#}"));
    if attestants.is_empty() {
        println!(
            "cargo:warning=trust-constants.json pins no attestant: this build verifies no release"
        );
    }
    let supported_release_schema_versions =
        get_u32_array(&trust_constants, "supported_release_schema_versions");
    let supported_attestation_schema_versions =
        get_u32_array(&trust_constants, "supported_attestation_schema_versions");
    let update_policy_sha256 = eidola_attestation::update_policy::digest(
        &(&policy_constants).into(),
        templates_json.as_bytes(),
        &fs::read(&sigstore_trusted_root_path).expect("Sigstore root"),
    )
    .expect("update policy");

    let mut out = String::new();
    out.push_str("// @generated by build.rs — do not edit.\n\n");

    // Display inputs belong to the installed build. They never participate in
    // the update policy or depend on the manifest that records this binary.
    let privacy = fs::read(&privacy_guarantees_path).expect("read docs/privacy-guarantees.md");
    push_str_const(
        &mut out,
        "PRIVACY_GUARANTEES_SHA256",
        &digest_hex(&Sha256::digest(privacy)),
    );
    push_attestant_labels(&mut out, &attestants, &attestant_labels_path);

    push_str_const(&mut out, "UPDATE_POLICY_SHA256", &update_policy_sha256);
    push_str_const(&mut out, "SERVER_URL", &server_url);
    push_str_const(&mut out, "SERVER_URL_HASH", &server_url_hash);
    push_str_const(&mut out, "SERVER_CVM_VERSION", cvm_version);
    push_str_const(&mut out, "SERVER_IGVM_SHA256", &igvm_sha256);
    push_str_const(&mut out, "SERVER_PLATFORM", platform);
    push_str_const(&mut out, "SERVER_LAUNCH_MEASUREMENT", &launch_measurement);
    push_str_const(&mut out, "SERVER_CONFIG_HASH", &config_hash);
    push_str_const(&mut out, "SERVER_PIN_JSON", &pin_json);
    push_str_const(
        &mut out,
        "EXPECTED_CI_IDENTITY_PATTERN",
        expected_ci_identity_pattern,
    );
    push_str_const(&mut out, "EXPECTED_CI_ISSUER", expected_ci_issuer);
    push_str_const(&mut out, "UPDATE_RELEASES_URL", update_releases_url);

    out.push_str("pub const TRUSTED_ATTESTANTS: &[(&str, &str)] = &[");
    for attestant in &policy_constants.trusted_attestants {
        out.push_str(&format!(
            "({:?}, {:?}), ",
            attestant.ecdsa_p384_spki, attestant.ml_dsa_87_spki
        ));
    }
    out.push_str("];\n");
    out.push_str(&format!(
        "pub const MIN_HUMAN_ATTESTATIONS: u32 = {min_human_attestations};\n"
    ));
    push_u32_slice_const(
        &mut out,
        "SUPPORTED_RELEASE_SCHEMA_VERSIONS",
        &supported_release_schema_versions,
    );
    push_u32_slice_const(
        &mut out,
        "SUPPORTED_ATTESTATION_SCHEMA_VERSIONS",
        &supported_attestation_schema_versions,
    );
    let apple = &policy_constants.apple_signature_policy;
    push_str_const(
        &mut out,
        "APPLE_SIGNING_IDENTIFIER",
        &apple.signing_identifier,
    );
    out.push_str("pub const APPLE_ACCEPTED_TEAM_IDS: &[&str] = &[");
    for team in &apple.accepted_team_ids {
        out.push_str(&format!("{team:?}, "));
    }
    out.push_str("];\n");
    push_str_const(
        &mut out,
        "APPLE_ENTITLEMENTS_JSON",
        &serde_json::to_string(&apple.entitlements).expect("entitlements serialize"),
    );
    push_str_const(
        &mut out,
        "APPLE_DESIGNATED_REQUIREMENT",
        &apple.designated_requirement,
    );

    push_str_const(
        &mut out,
        "RELEASE_TRUST_SHA256",
        &release_trust_sha256(&[
            &trust_constants_path,
            &attestant_labels_path,
            &privacy_guarantees_path,
            &sigstore_trusted_root_path,
            &attestation_templates_path,
        ]),
    );

    out.push_str(&format!(
        "pub const ATTESTATION_TEMPLATES_JSON: &str = include_str!({:?});\n",
        attestation_templates_path
    ));
    out.push_str(&format!(
        "pub const SIGSTORE_TRUSTED_ROOT_JSON: &str = include_str!({:?});\n",
        sigstore_trusted_root_path
    ));

    let out_dir = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR"));
    fs::write(out_dir.join("trust_root.gen.rs"), out).expect("write trust_root.gen.rs");
    let (catalog_rs, rows) = model_catalog(&workspace_root);
    fs::write(out_dir.join("model_catalog.gen.rs"), catalog_rs)
        .expect("write model_catalog.gen.rs");
    fs::write(
        out_dir.join("engine_pins.gen.rs"),
        engine_pins(&workspace_root, &rows),
    )
    .expect("write engine_pins.gen.rs");
}

/// The engine pins under `releases/trust/engine-enclaves.json`, read by the
/// gateway's own parse and checked as its build checks the binding: every
/// pin compiles under the attesting client's rules, every served catalog row
/// has a pin of its weights and every pin a served row, agreeing on the
/// weights' source, and every deployment of one model applies one
/// prompt-cache policy. Rendered as the file itself (`ENGINE_ENCLAVES_JSON`,
/// read again at run time with the same parse) and each served row's
/// capabilities (`ENGINE_MODELS`). The checks against the committed
/// deployment configs are the gateway build's, which runs on every tree.
fn engine_pins(workspace_root: &Path, rows: &[eidola_common::model_catalog::Row]) -> String {
    use eidola_common::model_catalog as catalog;
    use std::fmt::Write as _;

    let path = workspace_root.join("releases/trust/engine-enclaves.json");
    println!("cargo:rerun-if-changed={}", path.display());
    let bytes = fs::read(&path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
    let file = tinfoil_verifier::engine_pins::parse(&bytes)
        .unwrap_or_else(|e| panic!("the engine pins are not valid: {e}"));
    if file.schema_version != 1 {
        panic!(
            "engine-enclaves.json schema_version `{}` is not supported by this build.rs \
             (expected `1`)",
            file.schema_version
        );
    }
    for (sha256, deployments) in &file.models {
        let pins: Vec<_> = deployments.iter().map(|d| d.pin.clone()).collect();
        tinfoil_verifier::validate_pins(&pins)
            .unwrap_or_else(|e| panic!("engine-enclaves.json pins of {sha256}: {e}"));
        let Some(first) = deployments.first() else {
            panic!("engine-enclaves.json lists {sha256} with no deployment");
        };
        for d in deployments {
            if d.weights.sha256 != *sha256 {
                panic!(
                    "engine-enclaves.json lists {} under {sha256}",
                    d.weights.sha256
                );
            }
            if d.weights.repo != first.weights.repo
                || d.weights.revision != first.weights.revision
                || d.prompt_cache.enabled != first.prompt_cache.enabled
                || d.prompt_cache.idle_ttl_secs != first.prompt_cache.idle_ttl_secs
                || d.prompt_cache.max_age_secs != first.prompt_cache.max_age_secs
            {
                panic!("engine-enclaves.json's deployments of {sha256} disagree");
            }
        }
    }
    let pins: Vec<catalog::PinView<'_>> = file
        .models
        .iter()
        .map(|(sha256, deployments)| {
            let row = rows.iter().find(|r| r.sha256 == *sha256);
            catalog::PinView {
                sha256,
                // The architecture a deployment states is its sidecar's, which
                // the gateway's build compares with the row; this side binds
                // the hash and the source.
                architecture: row.map_or(
                    eidola_common::architecture::Architecture::MimoV26Flash,
                    |r| r.architecture,
                ),
                repo: &deployments[0].weights.repo,
                revision: &deployments[0].weights.revision,
                prompt_cache: deployments[0].prompt_cache.enabled,
            }
        })
        .collect();
    catalog::check_binding(rows, &pins)
        .unwrap_or_else(|e| panic!("the model catalog and the engine pins disagree: {e}"));

    let mut out = String::from(
        "// @generated by build.rs from releases/trust/engine-enclaves.json and models/ — do not \
         edit.\n",
    );
    writeln!(
        out,
        "pub const ENGINE_ENCLAVES_JSON: &str = include_str!({:?});",
        path
    )
    .unwrap();
    out.push_str("pub const ENGINE_MODELS: &[EngineModel] = &[\n");
    for row in rows.iter().filter(|r| !r.lifecycle.is_retired()) {
        let cache = &file.models[&row.sha256][0].prompt_cache;
        let prompt_cache = if cache.enabled {
            format!(
                "Some(EnginePromptCache {{ idle_ttl_secs: {}, max_age_secs: {} }})",
                cache.idle_ttl_secs, cache.max_age_secs
            )
        } else {
            "None".to_string()
        };
        writeln!(
            out,
            "    EngineModel {{ sha256: {:?}, architecture: {:?}, context_length: {}, \
             max_output_tokens: {:?}, output_budget_class: {:?}, tool_calling: {}, reasoning: {}, \
             input_modalities: &{:?}, output_modalities: &{:?}, prompt_cache: {} }},",
            row.sha256,
            row.architecture.name(),
            row.context_length,
            row.max_output_tokens,
            row.output_budget_class,
            row.tool_calling,
            row.reasoning,
            row.input_modalities,
            row.output_modalities,
            prompt_cache,
        )
        .unwrap();
    }
    out.push_str("];\n");
    out
}

fn read_json(path: &Path) -> serde_json::Value {
    let bytes = fs::read(path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
    serde_json::from_slice(&bytes).unwrap_or_else(|e| panic!("parse {}: {e}", path.display()))
}

fn get_str<'a>(value: &'a serde_json::Value, key: &str) -> &'a str {
    value
        .get(key)
        .and_then(|v| v.as_str())
        .unwrap_or_else(|| panic!("missing string field `{key}`"))
}

fn get_u32(value: &serde_json::Value, key: &str) -> u32 {
    value
        .get(key)
        .and_then(|v| v.as_u64())
        .and_then(|n| u32::try_from(n).ok())
        .unwrap_or_else(|| panic!("missing or out-of-range u32 field `{key}`"))
}

fn get_u32_array(value: &serde_json::Value, key: &str) -> Vec<u32> {
    value
        .get(key)
        .and_then(|v| v.as_array())
        .unwrap_or_else(|| panic!("missing array field `{key}`"))
        .iter()
        .map(|v| {
            v.as_u64()
                .and_then(|n| u32::try_from(n).ok())
                .unwrap_or_else(|| panic!("`{key}` entries must be u32 integers"))
        })
        .collect()
}

fn get_hex_str(value: &serde_json::Value, key: &str, expected_len: usize) -> String {
    let s = get_str(value, key).to_ascii_lowercase();
    if s.len() != expected_len || !s.chars().all(|c| c.is_ascii_hexdigit()) {
        panic!("`{key}` must be {expected_len} lowercase hex chars, got {s:?}");
    }
    s
}

fn is_lower_hex(s: &str, len: usize) -> bool {
    s.len() == len && s.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}

/// Refuse a member this build does not read: an unread field of the trust
/// root is a claim nobody enforces.
fn exact_keys(value: &serde_json::Value, keys: &[&str], at: &str) {
    let object = value
        .as_object()
        .unwrap_or_else(|| panic!("{at} must be an object"));
    let mut found: Vec<&str> = object.keys().map(String::as_str).collect();
    found.sort_unstable();
    if found != keys {
        panic!("{at} must have exactly the members {keys:?}, found {found:?}");
    }
}

/// Match labels to the validated key pairs by fingerprint. Emit them in pin
/// order so reordering the roster cannot change which label a key gets.
fn push_attestant_labels(
    out: &mut String,
    attestants: &[eidola_attestation::attestant_keys::AttestantKeys],
    path: &Path,
) {
    let roster = read_json(path);
    let rows = roster
        .as_array()
        .expect("attestant-labels.json must be an array");
    let mut labels = std::collections::BTreeMap::new();
    for row in rows {
        exact_keys(
            row,
            &["fingerprint", "label"],
            "attestant-labels.json entry",
        );
        let fingerprint = get_str(row, "fingerprint");
        let label = get_str(row, "label");
        assert!(
            is_lower_hex(fingerprint, 64),
            "invalid attestant fingerprint {fingerprint:?}"
        );
        assert!(
            !label.is_empty() && label.trim() == label && !label.chars().any(char::is_control),
            "invalid attestant label for {fingerprint}"
        );
        assert!(
            labels.insert(fingerprint, label).is_none(),
            "duplicate attestant label for {fingerprint}"
        );
    }
    out.push_str("const ATTESTANT_LABELS: &[(&str, &str)] = &[");
    for key in attestants {
        let fingerprint = key.ecdsa_p384_fingerprint();
        let label = labels.remove(fingerprint.as_str()).unwrap_or_else(|| {
            panic!("attestant-labels.json has no label for pinned key {fingerprint}")
        });
        out.push_str(&format!("({fingerprint:?}, {label:?}), "));
    }
    assert!(
        labels.is_empty(),
        "attestant-labels.json contains unpinned keys: {:?}",
        labels.keys()
    );
    out.push_str("];\n");
}

/// Local cache stamp over the inputs to a persisted release verdict and its
/// presentation. Prefix each file with its length to keep boundaries distinct.
fn release_trust_sha256(paths: &[&Path]) -> String {
    let mut hasher = Sha256::new();
    for path in paths {
        let bytes = fs::read(path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
        hasher.update((bytes.len() as u64).to_be_bytes());
        hasher.update(&bytes);
    }
    digest_hex(&hasher.finalize())
}

fn digest_hex(digest: &[u8]) -> String {
    let mut hex = String::with_capacity(digest.len() * 2);
    for b in digest {
        use std::fmt::Write;
        write!(hex, "{b:02x}").unwrap();
    }
    hex
}

/// The URL hash: the launch measurement says which image, the config hash
/// which deployment of it (the measurement alone is the same for every
/// deployment of a release).
fn derive_url_hash(launch_measurement: &str, config_hash: &str, hash_len: usize) -> String {
    let mut hasher = Sha256::new();
    hasher.update(decode_hex(launch_measurement));
    hasher.update(decode_hex(config_hash));
    let mut hex = digest_hex(&hasher.finalize());
    hex.truncate(hash_len);
    hex
}

fn decode_hex(s: &str) -> Vec<u8> {
    (0..s.len())
        .step_by(2)
        .map(|i| u8::from_str_radix(&s[i..i + 2], 16).expect("valid hex"))
        .collect()
}

/// The pinned macOS signature policy, held to the shapes its checks assume:
/// a plain bundle identifier, Apple's ten-character Team IDs, and a
/// designated requirement naming both through its two placeholders and
/// nothing else in braces.
fn check_apple_signature_policy(policy: &eidola_attestation::AppleSignaturePolicy) {
    let identifier = &policy.signing_identifier;
    if identifier.is_empty()
        || !identifier
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || c == '.' || c == '-')
    {
        panic!(
            "apple_signature_policy.signing_identifier is not a bundle identifier: {identifier:?}"
        );
    }
    if policy.accepted_team_ids.is_empty() {
        panic!("apple_signature_policy.accepted_team_ids is empty: no macOS update would install");
    }
    let mut seen = std::collections::BTreeSet::new();
    for team in &policy.accepted_team_ids {
        if team.len() != 10
            || !team
                .chars()
                .all(|c| c.is_ascii_uppercase() || c.is_ascii_digit())
        {
            panic!("apple_signature_policy.accepted_team_ids: {team:?} is not a Team ID");
        }
        if !seen.insert(team) {
            panic!("apple_signature_policy.accepted_team_ids lists {team:?} twice");
        }
    }
    let requirement = &policy.designated_requirement;
    let rest = requirement
        .replace("{identifier}", "")
        .replace("{team_id}", "");
    if !requirement.contains("{identifier}")
        || !requirement.contains("{team_id}")
        || rest.contains('{')
        || rest.contains('}')
    {
        panic!(
            "apple_signature_policy.designated_requirement must name `{{identifier}}` and \
             `{{team_id}}` and no other placeholder: {requirement:?}"
        );
    }
}

fn push_str_const(out: &mut String, name: &str, value: &str) {
    out.push_str(&format!("pub const {name}: &str = {value:?};\n"));
}

fn push_u32_slice_const(out: &mut String, name: &str, values: &[u32]) {
    out.push_str(&format!("pub const {name}: &[u32] = &["));
    for (i, v) in values.iter().enumerate() {
        if i > 0 {
            out.push_str(", ");
        }
        out.push_str(&format!("{v}"));
    }
    out.push_str("];\n");
}

/// The model catalog under `models/`, read and checked by the gateway's own
/// reader, rendered as `CATALOG: &[CatalogRow]` (the types live in
/// `src/model_catalog.rs`). Only what the client shows and reasons about is
/// compiled in: identity, tags, display name, provenance and manifest, and
/// lifecycle. The rows are bound to the engine pins by [`engine_pins`].
fn model_catalog(workspace_root: &Path) -> (String, Vec<eidola_common::model_catalog::Row>) {
    use eidola_common::model_catalog::{self as catalog, Lifecycle};
    use std::fmt::Write as _;

    let root = workspace_root.join(catalog::MODELS_ROOT);
    println!("cargo:rerun-if-changed={}", root.display());
    let sorted = |dir: &Path| -> Vec<fs::DirEntry> {
        let Ok(read) = fs::read_dir(dir) else {
            return Vec::new();
        };
        let mut list: Vec<fs::DirEntry> = read
            .map(|e| e.unwrap_or_else(|e| panic!("list {}: {e}", dir.display())))
            .collect();
        list.sort_by_key(|e| e.file_name());
        list
    };
    let name = |e: &fs::DirEntry| {
        e.file_name()
            .into_string()
            .unwrap_or_else(|n| panic!("{n:?} under models/ is not UTF-8"))
    };
    let mut rows = Vec::new();
    for family in sorted(&root) {
        let family_name = name(&family);
        if !family.path().is_dir() {
            continue;
        }
        println!("cargo:rerun-if-changed={}", family.path().display());
        for file in sorted(&family.path()) {
            let relative = format!("{}/{family_name}/{}", catalog::MODELS_ROOT, name(&file));
            println!("cargo:rerun-if-changed={}", file.path().display());
            let bytes = fs::read(file.path()).unwrap_or_else(|e| panic!("read {relative}: {e}"));
            rows.push(
                catalog::parse(&relative, &bytes)
                    .unwrap_or_else(|e| panic!("the model catalog is not valid: {e}")),
            );
        }
    }
    catalog::check_catalog(&rows).unwrap_or_else(|e| panic!("the model catalog is not valid: {e}"));

    let mut out = String::from("// @generated by build.rs from models/ — do not edit.\n");
    out.push_str("pub const CATALOG: &[CatalogRow] = &[\n");
    for row in &rows {
        let lifecycle = match &row.lifecycle {
            Lifecycle::Current => "Lifecycle::Current".to_string(),
            Lifecycle::Deprecated { retire_after } => {
                format!("Lifecycle::Deprecated {{ retire_after: {retire_after:?} }}")
            }
            Lifecycle::Retired { retire_after } => {
                format!("Lifecycle::Retired {{ retire_after: {retire_after:?} }}")
            }
        };
        let files: Vec<String> = row
            .files
            .iter()
            .map(|f| {
                format!(
                    "WeightsFile {{ path: {:?}, size: {}, sha256: {:?} }}",
                    f.path, f.size, f.sha256
                )
            })
            .collect();
        writeln!(
            out,
            "    CatalogRow {{ sha256: {:?}, tags: &{:?}, name: {:?}, repo: {:?}, \
             revision: {:?}, files: &[{}], lifecycle: {} }},",
            row.sha256,
            row.tags,
            row.name,
            row.repo,
            row.revision,
            files.join(", "),
            lifecycle,
        )
        .unwrap();
    }
    out.push_str("];\n");
    (out, rows)
}
