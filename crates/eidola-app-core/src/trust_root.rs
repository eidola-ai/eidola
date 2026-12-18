//! Pinned trust root for verifying Eidola releases and the paired server
//! enclave.
//!
//! The constants below are generated at build time by `build.rs` from
//! the JSON files under `releases/trust/` and `releases/schema/`, plus
//! the installed privacy baseline from `docs/privacy-guarantees.md`.
//! The generated source is at `$OUT_DIR/trust_root.gen.rs`.
//!
//! This is the *default* trust root for the binary. `Config` overrides
//! (`base_url`, `trusted_measurements`) take precedence at runtime so
//! developers can point a build at a local server or alternate enclave.

include!(concat!(env!("OUT_DIR"), "/trust_root.gen.rs"));

use tinfoil_verifier::{AllowedMeasurement, PlatformMeasurement};

/// The pinned server enclave launch identity this client release verifies,
/// on the TEE the release's server runs in (`SERVER_PLATFORM`): on SEV-SNP the
/// launch digest of the release image the server's config names
/// (`SERVER_CVM_VERSION`, image `SERVER_IGVM_SHA256`), the config's hash as
/// HOST_DATA and the image's guest policy; on TDX the image's MRTD, the
/// config's hash in MRCONFIGID and the machine policy. The client pins one
/// TEE: a presentation of the server on the other is refused before it is
/// authenticated.
pub fn server_pin() -> AllowedMeasurement {
    let platform: PlatformMeasurement = serde_json::from_str(SERVER_PIN_JSON)
        .expect("build.rs wrote a pin in the verifier's shape");
    AllowedMeasurement {
        platform,
        expected_gpus: None,
    }
}

/// Installed display label for a pinned key's lowercase P-384 SPKI SHA-256
/// fingerprint. This identifies an eligible signer even when a release omits
/// their attestation. The label carries no signing authority.
pub fn attestant_label(fingerprint: &str) -> Option<&'static str> {
    ATTESTANT_LABELS
        .iter()
        .find_map(|&(key, label)| (key == fingerprint).then_some(label))
}

/// The attestants this build pins: each an ECDSA P-384 and an ML-DSA-87
/// key, both of which must sign anything an attestant signs.
pub fn trusted_attestants() -> Vec<eidola_attestation::attestant_keys::AttestantKeys> {
    TRUSTED_ATTESTANTS
        .iter()
        .map(|(ecdsa_p384_spki, ml_dsa_87_spki)| {
            eidola_attestation::attestant_keys::AttestantKeys::from_entry(
                &eidola_attestation::TrustedAttestant {
                    ecdsa_p384_spki: (*ecdsa_p384_spki).to_string(),
                    ml_dsa_87_spki: (*ml_dsa_87_spki).to_string(),
                },
            )
            .expect("build.rs checked every pinned attestant key")
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn privacy_baseline_hashes_the_document_bytes_without_normalization() {
        use sha2::{Digest, Sha256};
        let document = include_bytes!("../../../docs/privacy-guarantees.md");
        assert_eq!(
            PRIVACY_GUARANTEES_SHA256,
            hex::encode(Sha256::digest(document))
        );
    }

    #[test]
    fn only_installed_attestant_fingerprints_have_labels() {
        let roster: serde_json::Value = serde_json::from_str(include_str!(
            "../../../releases/trust/attestant-labels.json"
        ))
        .unwrap();
        let keys = trusted_attestants();
        assert_eq!(roster.as_array().unwrap().len(), keys.len());
        for key in keys {
            let fingerprint = key.ecdsa_p384_fingerprint();
            let entry = roster
                .as_array()
                .unwrap()
                .iter()
                .find(|row| row["fingerprint"] == fingerprint)
                .expect("each pinned key has its own label");
            assert_eq!(attestant_label(&fingerprint), entry["label"].as_str());
            assert!(attestant_label(&key.ml_dsa_87_fingerprint()).is_none());
        }
        assert_eq!(attestant_label(""), None);
    }

    /// The compiled-in pin is one the attesting client's pin compiler accepts,
    /// on the TEE the release names, and its launch measurement and config
    /// hash are the ones the server URL is derived from.
    #[test]
    fn the_server_pin_compiles_and_names_the_urls_identity() {
        let pin = server_pin();
        tinfoil_verifier::validate_pins(std::slice::from_ref(&pin)).unwrap();
        match &pin.platform {
            PlatformMeasurement::SevSnp(snp) => {
                assert_eq!(SERVER_PLATFORM, "sev_snp");
                assert_eq!(snp.measurement, SERVER_LAUNCH_MEASUREMENT);
                assert_eq!(snp.host_data, SERVER_CONFIG_HASH);
            }
            PlatformMeasurement::Tdx(tdx) => {
                assert_eq!(SERVER_PLATFORM, "tdx");
                assert_eq!(tdx.mrtd, SERVER_LAUNCH_MEASUREMENT);
                assert_eq!(
                    tdx.mrconfigid,
                    format!("{SERVER_CONFIG_HASH}{}", "0".repeat(32))
                );
            }
        }
        assert!(SERVER_URL.contains(SERVER_URL_HASH));
    }

    /// The macOS app's bundle identifier and the signing identifier the
    /// updater requires are one value, written twice: the GUI's
    /// `Info.plist` is not an input every build of this crate has.
    #[test]
    fn the_pinned_signing_identifier_is_the_gui_bundle_identifier() {
        let plist = include_str!("../../eidola-gui/Support/Info.plist");
        let after_key = plist
            .split_once("<key>CFBundleIdentifier</key>")
            .expect("Info.plist names a CFBundleIdentifier")
            .1;
        let identifier = after_key
            .trim_start()
            .strip_prefix("<string>")
            .and_then(|rest| rest.split_once("</string>"))
            .expect("CFBundleIdentifier is a string")
            .0;
        assert_eq!(identifier, APPLE_SIGNING_IDENTIFIER);
    }
}
