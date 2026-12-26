//! Tinfoil shim mock — emulates the Tinfoil Container shim for local development.
//!
//! Generates a mock SEV-SNP attestation chain using the exact same algorithms
//! as production hardware:
//!
//! - **Certificate chain:** ARK → ASK → VCEK, all signed with RSA-PSS SHA-384
//! - **Report signature:** ECDSA P-384 with SHA-384 (VCEK signs the report)
//! - **Fresh, nonce-bound attestation:** each `?nonce=<hex>` request serializes
//!   the endorsed crypto/device sections once and builds a fresh report whose
//!   `REPORT_DATA` binds their hashes plus the nonce. The response carries its
//!   VCEK chain and ARK-signed CRL, matching Tinfoil's self-contained v3
//!   envelope.
//! - **VCEK binding:** the VCEK carries the AMD KDS SPL and hwID extensions
//!   for the TCB and chip every report claims ([`MOCK_TCB`], [`MOCK_CHIP_ID`]),
//!   because the verifier refuses a report its VCEK was not endorsed for.
//!
//! This exercises the complete verification path in `tinfoil-verifier` with
//! no escape hatches — the `sev` crate's `Verifiable` trait verifies every
//! signature in the chain.
//!
//! Three persistent identities live in `.dev-certs/`:
//!
//! - **ARK + ASK** (RSA-PSS SHA-384): the SEV-SNP attestation chain root and
//!   intermediate. The `sev` crate's `Verifiable` trait requires PSS, so these
//!   stay PSS. They are *only* consumed by the verifier via the
//!   `--hardware-root-ca` / `--hardware-intermediate-ca` config flags.
//! - **TLS-CA** (RSA PKCS#1 v1.5 SHA-384): a separate self-signed root used
//!   *only* to sign the TLS leaf. Apple's Security framework does not support
//!   RSA-PSS in chain validation (verified empirically), so the TLS path
//!   cannot share an identity with the SEV-SNP chain. Developers trust this
//!   cert in their OS keychain, not the ARK.
//!
//! **Private keys are written 0600, and an existing key found more permissive
//! is tightened in place with a warning.** These are CA signing keys, and
//! developers are told to trust the TLS-CA root machine-wide: a key any other
//! local account can read is a certificate for *any* hostname that machine
//! will then accept. Certificates keep default modes — they are public.
//!
//! On boot the shim loads any existing key+cert files unchanged and only
//! generates fresh material for files that are missing — the trust root never
//! flows from the shim's API, only from the filesystem. The VCEK and the TLS
//! leaf are ephemeral and regenerated on every startup.
//!
//! The binary (`src/main.rs`) configures one shim from its environment; this
//! library is what it runs, and lets a test run shims in process ([`start`]),
//! each fronting its own upstream with its own measurement and, optionally,
//! NVIDIA GPU evidence items bound to each handshake's nonce
//! ([`ShimConfig::gpus`]). Nothing NVIDIA-signed is produced: the verifier
//! only counts the items and checks their nonces.

use std::fs;
use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::str::FromStr;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use arc_swap::ArcSwap;
use axum::Router;
use axum::body::Body;
use axum::extract::{Query, State};
use axum::http::{HeaderMap, Method, StatusCode, Uri};
use axum::response::{IntoResponse, Response};
use axum::routing::get;
use base64::Engine;
use der::{Decode, Encode, asn1::BitString};
use hyper_util::rt::{TokioExecutor, TokioIo};
use hyper_util::server::conn::auto::Builder as AutoBuilder;
use p384::elliptic_curve::Generate;
use rsa::sha2 as rsa_sha2;
use rsa::signature::{RandomizedSigner, SignatureEncoding};
use rustls::server::{ClientHello, ResolvesServerCert};
use rustls::sign::CertifiedKey;
use sha2::{Digest, Sha256};
use spki::{AlgorithmIdentifierOwned, ObjectIdentifier, SubjectPublicKeyInfoOwned};
use tokio::net::TcpListener;
use tower_service::Service;
use tracing::{debug, info, warn};
use x509_cert::Version;
use x509_cert::crl::{CertificateList, TbsCertList};
use x509_cert::serial_number::SerialNumber;
use x509_cert::time::{Time, Validity};

/// RSA-PSS OID (1.2.840.113549.1.1.10) — required by the `sev` crate's chain verifier.
const RSA_PSS_OID: ObjectIdentifier = ObjectIdentifier::new_unwrap("1.2.840.113549.1.1.10");

/// DER-encoded RSASSA-PSS-params (RFC 4055 §3.1) for SHA-384 / MGF1-SHA-384 /
/// salt length 48 / default trailerField. Strict X.509 implementations
/// (notably macOS Security framework and OpenSSL) refuse to honor an RSA-PSS
/// AlgorithmIdentifier whose `parameters` field is absent or unparseable, so
/// these explicit bytes are required for the cert to be usable as a trust
/// anchor. The `sev` crate is more lenient and only checks the OID, but it
/// happily verifies a properly-parameterised cert too.
#[rustfmt::skip]
const RSA_PSS_SHA384_PARAMS: &[u8] = &[
    0x30, 0x34,
    // [0] HashAlgorithm = sha-384 (NULL params)
    0xa0, 0x0f,
        0x30, 0x0d,
            0x06, 0x09, 0x60, 0x86, 0x48, 0x01, 0x65, 0x03, 0x04, 0x02, 0x02,
            0x05, 0x00,
    // [1] MaskGenAlgorithm = mgf1 with sha-384
    0xa1, 0x1c,
        0x30, 0x1a,
            0x06, 0x09, 0x2a, 0x86, 0x48, 0x86, 0xf7, 0x0d, 0x01, 0x01, 0x08,
            0x30, 0x0d,
                0x06, 0x09, 0x60, 0x86, 0x48, 0x01, 0x65, 0x03, 0x04, 0x02, 0x02,
                0x05, 0x00,
    // [2] saltLength = 48
    0xa2, 0x03,
        0x02, 0x01, 0x30,
];

/// RSA key size for the mock CA chain. 2048-bit for fast generation.
const RSA_KEY_BITS: usize = 2048;

// ── Report byte offsets (AMD SEV-SNP ABI, V3 Genoa layout) ──────────────
const OFF_VERSION: usize = 0x000; // u32 LE
const OFF_POLICY: usize = 0x008; // u64 LE guest policy
const OFF_SIG_ALGO: usize = 0x034; // u32 LE (1 = ECDSA P-384 SHA-384)
const OFF_CURRENT_TCB: usize = 0x038; // 8 bytes (legacy: [bl, tee, 0,0,0,0, snp, ucode])
const OFF_REPORT_DATA: usize = 0x050; // 64 bytes
const OFF_MEASUREMENT: usize = 0x090; // 48 bytes
const OFF_HOST_DATA: usize = 0x0C0; // 32 bytes
const OFF_REPORTED_TCB: usize = 0x180; // 8 bytes
const OFF_CPUID_FAM: usize = 0x188; // 3 bytes: family, model, stepping (V3+)
const OFF_CHIP_ID: usize = 0x1A0; // 64 bytes
const OFF_COMMITTED_TCB: usize = 0x1E0; // 8 bytes
const OFF_LAUNCH_TCB: usize = 0x1F0; // 8 bytes
const OFF_SIGNATURE: usize = 0x2A0; // 512 bytes (72 R + 72 S + 368 reserved)
const REPORT_SIZE: usize = 0x4A0; // 1184 bytes

/// The guest policy every mock report carries: the one the platform's IGVM
/// images ask for, which a verifier's SEV-SNP pin names.
pub const MOCK_GUEST_POLICY: u64 = 0x30133;

/// The TCB `(bl, tee, snp, ucode)` every TCB field of a mock report claims,
/// and the one the mock VCEK is endorsed for. Must pass the verifier's
/// minimum policy (bl=0x07, snp=0x0E, ucode=0x48).
const MOCK_TCB: (u8, u8, u8, u8) = (0x07, 0x00, 0x0E, 0x48);

/// The mock chip identity: `CHIP_ID` in every report and `hwID` in the VCEK.
/// A stable non-zero value (V3 generation detection runs off the CPUID
/// fields, not the chip_id shape).
const MOCK_CHIP_ID: [u8; 64] = {
    let mut id = [0u8; 64];
    id[0] = 0xDE;
    id[1] = 0xAD;
    id[8] = 0x01;
    id
};

/// AMD KDS VCEK extension OIDs: the four SPL fields of the endorsed TCB and
/// the 64-byte hardware ID (AMD GHCB/KDS spec §4, OID arc 1.3.6.1.4.1.3704).
const OID_BL_SPL: &str = "1.3.6.1.4.1.3704.1.3.1";
const OID_TEE_SPL: &str = "1.3.6.1.4.1.3704.1.3.2";
const OID_SNP_SPL: &str = "1.3.6.1.4.1.3704.1.3.3";
const OID_UCODE_SPL: &str = "1.3.6.1.4.1.3704.1.3.8";
const OID_HWID: &str = "1.3.6.1.4.1.3704.1.4";

fn tls_config() -> rustls::ClientConfig {
    let mut root_store = rustls::RootCertStore::empty();
    root_store.extend(webpki_roots::TLS_SERVER_ROOTS.iter().cloned());
    rustls::ClientConfig::builder()
        .with_root_certificates(root_store)
        .with_no_client_auth()
}

#[derive(Clone)]
struct AppState {
    fresh: Arc<FreshBuilder>,
    upstream_url: String,
    proxy_client: reqwest::Client,
    /// Attestation documents served, for a test to count handshakes.
    attestations: Arc<AtomicUsize>,
}

/// Query string for the attestation endpoint: `?nonce=<64 hex chars>`.
#[derive(serde::Deserialize)]
struct NonceQuery {
    nonce: Option<String>,
}

/// Everything needed to assemble a fresh, nonce-bound attestation document on
/// each request, mirroring the production endpoint. Built once at boot from the
/// ephemeral per-boot key material; the only per-request input is the nonce.
struct FreshBuilder {
    measurement: Vec<u8>,
    host_data: [u8; 32],
    /// SHA-256 of the TLS leaf SPKI — the document's `tls_key_fp`.
    tls_key_fp: [u8; 32],
    /// Mock HPKE key (random per boot); real shims publish a meaningful one.
    hpke_key: [u8; 32],
    /// VCEK key that signs the SEV-SNP report.
    vcek_signing_key: p384::ecdsa::SigningKey,
    /// VCEK certificate carried as untrusted endorsement collateral.
    vcek_der: Vec<u8>,
    /// ASK + ARK chain carried with the VCEK.
    cert_chain_pem: String,
    /// Empty, ARK-signed CRL with a bounded validity window.
    crl_der: Vec<u8>,
    /// NVIDIA GPU evidence items to carry, each bound to the nonce.
    gpus: u32,
    misbind: Option<Misbinding>,
}

/// A binding the shim breaks on purpose, so a verifier's refusal of it can be
/// tested against an otherwise genuine document.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Misbinding {
    /// The document endorses a TLS key the shim does not serve with: what a
    /// relay holding another endpoint's document presents.
    TlsKey,
    /// The signed report's `REPORT_DATA` commits to another nonce than the
    /// document's own challenge.
    ReportData,
}

impl FreshBuilder {
    /// Assemble a fresh self-contained v3 document for `nonce`.
    fn build(&self, nonce: &[u8; 32]) -> Result<String, Box<dyn std::error::Error + Send + Sync>> {
        let crypto_material = serde_json::to_vec(&serde_json::json!({
            "format": "https://tinfoil.sh/crypto-material/v1",
            "items": [
                {
                    "id": "tls",
                    "format": "https://tinfoil.sh/key/spki-fp-sha256/v1",
                    "data": hex::encode(match self.misbind {
                        Some(Misbinding::TlsKey) => Sha256::digest(self.tls_key_fp).into(),
                        _ => self.tls_key_fp,
                    }),
                },
                {
                    "id": "hpke",
                    "format": "https://tinfoil.sh/key/x25519-hpke/v1",
                    "data": hex::encode(self.hpke_key),
                },
            ],
        }))?;
        let gpus: Vec<serde_json::Value> = (0..self.gpus)
            .map(|i| {
                serde_json::json!({
                    "id": format!("gpu{i}"),
                    "kind": "gpu",
                    "vendor": "nvidia",
                    "format": "https://tinfoil.sh/format/nvidia-gpu-evidence/v1",
                    "evidence": {
                        "arch": "MOCK",
                        "certificate": "",
                        "evidence": "",
                        "nonce": hex::encode(nonce),
                    },
                })
            })
            .collect();
        let device_evidence = serde_json::to_vec(&serde_json::json!({
            "format": "https://tinfoil.sh/device-evidence/v1",
            "items": gpus,
        }))?;
        let crypto_material_hash: [u8; 32] = Sha256::digest(&crypto_material).into();
        let device_evidence_hash: [u8; 32] = Sha256::digest(&device_evidence).into();

        // REPORT_DATA v1 is domain-separated and binds the exact decoded
        // section bytes, not a verifier-side re-serialization.
        let mut h = Sha256::new();
        h.update(b"https://tinfoil.sh/report-data/v1");
        h.update(nonce);
        h.update(crypto_material_hash);
        h.update(device_evidence_hash);
        let report_data_prefix: [u8; 32] = h.finalize().into();

        let signed_report_data = match self.misbind {
            Some(Misbinding::ReportData) => {
                let mut h = Sha256::new();
                h.update(b"https://tinfoil.sh/report-data/v1");
                h.update([0u8; 32]);
                h.update(crypto_material_hash);
                h.update(device_evidence_hash);
                h.finalize().into()
            }
            _ => report_data_prefix,
        };
        let mut report = build_report(&self.measurement, &self.host_data, &signed_report_data);
        sign_report(&mut report, &self.vcek_signing_key);

        let b64 = &base64::engine::general_purpose::STANDARD;

        let doc = serde_json::json!({
            "format": "https://tinfoil.sh/predicate/attestation/v3",
            "challenge": {
                "nonce": hex::encode(nonce),
                "report_data": hex::encode(report_data_prefix) + &"00".repeat(32),
                "report_data_algorithm": "https://tinfoil.sh/report-data/v1",
            },
            "cpu_evidence": {
                "format": "https://tinfoil.sh/format/sev-snp-report/v1",
                "report_base64": b64.encode(report),
                "endorsed": {
                    "crypto_material_hash": hex::encode(crypto_material_hash),
                    "device_evidence_hash": hex::encode(device_evidence_hash),
                },
            },
            "crypto_material": b64.encode(crypto_material),
            "device_evidence": b64.encode(device_evidence),
            // The collateral profile the pinned platform release serves. The
            // mock carries only the CPU endorsements, not the release's
            // reference values, which the verifier does not consult.
            "collateral_format": "https://tinfoil.sh/predicate/attestation-collaterals/v3",
            "collateral": [
                {
                    "id": "cpu-endorsement",
                    "role": "endorsement",
                    "format": "https://tinfoil.sh/collateral/amd-vcek/v1",
                    "subjects": ["cpu"],
                    "data": {
                        "vcek_der_base64": b64.encode(&self.vcek_der),
                        "cert_chain_pem": self.cert_chain_pem,
                    },
                },
                {
                    "id": "cpu-crl",
                    "role": "endorsement",
                    "format": "https://tinfoil.sh/collateral/amd-crl/v1",
                    "subjects": ["cpu"],
                    "data": {
                        "crl_der_base64": b64.encode(&self.crl_der),
                    },
                },
            ],
        });
        Ok(serde_json::to_string(&doc)?)
    }
}

// ── Certificate construction ────────────────────────────────────────────

/// RSA-PSS SHA-384 AlgorithmIdentifier with proper RFC 4055 parameters.
fn rsa_pss_alg_id() -> Result<AlgorithmIdentifierOwned, der::Error> {
    Ok(AlgorithmIdentifierOwned {
        oid: RSA_PSS_OID,
        parameters: Some(der::Any::from_der(RSA_PSS_SHA384_PARAMS)?),
    })
}

/// PKCS#1 v1.5 SHA-384 OID (sha384WithRSAEncryption).
const RSA_PKCS1_SHA384_OID: ObjectIdentifier =
    ObjectIdentifier::new_unwrap("1.2.840.113549.1.1.12");

/// RSA PKCS#1 v1.5 SHA-384 AlgorithmIdentifier. Per RFC 4055 §5 the
/// `parameters` field MUST be present and encoded as ASN.1 NULL.
fn rsa_pkcs1_sha384_alg_id() -> Result<AlgorithmIdentifierOwned, der::Error> {
    Ok(AlgorithmIdentifierOwned {
        oid: RSA_PKCS1_SHA384_OID,
        parameters: Some(der::Any::from_der(&[0x05, 0x00])?),
    })
}

/// Build a `Validity` window ending `duration` from now, encoded as
/// `UtcTime`. `not_before` is back-dated by one hour so minor clock skew
/// between dev machines doesn't cause "not yet valid" rejections. Valid for
/// any `not_after` before 2050-01-01 (the upper bound of `UtcTime`).
fn validity_from_now(
    duration: Duration,
) -> Result<Validity, Box<dyn std::error::Error + Send + Sync>> {
    let now = SystemTime::now().duration_since(UNIX_EPOCH)?;
    let backdate = Duration::from_secs(60 * 60);
    let nb = now.saturating_sub(backdate);
    let na = now + duration;
    let nb_dt = der::DateTime::from_unix_duration(nb)?;
    let na_dt = der::DateTime::from_unix_duration(na)?;
    Ok(Validity::new(
        Time::UtcTime(der::asn1::UtcTime::from_date_time(nb_dt)?),
        Time::UtcTime(der::asn1::UtcTime::from_date_time(na_dt)?),
    ))
}

/// Build an empty, complete v2 CRL signed by the mock ARK. Its AKI and CRL
/// number mirror AMD's production profile so the verifier exercises the same
/// identity, signature-parameter, completeness, validity, and serial checks.
fn build_empty_crl(ark: &PersistedCa) -> Result<Vec<u8>, Box<dyn std::error::Error + Send + Sync>> {
    let validity = validity_from_now(Duration::from_secs(365 * 24 * 60 * 60))?;
    let algorithm = rsa_pss_alg_id()?;
    let crl_extensions = vec![authority_key_id_ext(&ark.key_id)?, crl_number_ext(1)?];
    let tbs: TbsCertList = TbsCertList {
        version: Version::V2,
        signature: algorithm.clone(),
        issuer: ark.subject.clone(),
        this_update: validity.not_before,
        next_update: Some(validity.not_after),
        revoked_certificates: None,
        crl_extensions: Some(crl_extensions),
    };
    let signature = ark.signer.sign_with_rng(&mut os_rng(), &tbs.to_der()?);
    CertificateList {
        tbs_cert_list: tbs,
        signature_algorithm: algorithm,
        signature: BitString::from_bytes(&signature.to_bytes())?,
    }
    .to_der()
    .map_err(Into::into)
}

/// The operating system's generator; a failure panics.
fn os_rng() -> rand_core::UnwrapErr<getrandom::SysRng> {
    rand_core::UnwrapErr(getrandom::SysRng)
}

/// RFC 5280 `TBSCertificate`, for encoding. `x509_cert`'s own type is
/// read-only outside its builder, which picks the algorithm identifiers
/// itself; these certificates state exact ones.
#[derive(der::Sequence)]
struct Tbs {
    #[asn1(context_specific = "0", tag_mode = "EXPLICIT")]
    version: Version,
    serial_number: SerialNumber,
    signature: AlgorithmIdentifierOwned,
    issuer: x509_cert::name::Name,
    validity: Validity,
    subject: x509_cert::name::Name,
    subject_public_key_info: SubjectPublicKeyInfoOwned,
    #[asn1(context_specific = "3", tag_mode = "EXPLICIT", optional = "true")]
    extensions: Option<x509_cert::ext::Extensions>,
}

/// RFC 5280 `Certificate`, for encoding.
#[derive(der::Sequence)]
struct SignedCertificate {
    tbs_certificate: Tbs,
    signature_algorithm: AlgorithmIdentifierOwned,
    signature: BitString,
}

/// Build an X.509 certificate signed with RSA PKCS#1 v1.5 SHA-384. Used for
/// the TLS-CA and TLS leaf certificates because Apple's Security framework
/// does not support RSA-PSS in chain validation.
fn build_rsa_pkcs1_cert(
    serial: u8,
    issuer: &x509_cert::name::Name,
    subject: &x509_cert::name::Name,
    spki: SubjectPublicKeyInfoOwned,
    signer: &rsa::pkcs1v15::SigningKey<rsa_sha2::Sha384>,
    validity: Validity,
    extensions: Option<x509_cert::ext::Extensions>,
) -> Result<Vec<u8>, Box<dyn std::error::Error + Send + Sync>> {
    use rsa::signature::Signer;

    let sig_alg = rsa_pkcs1_sha384_alg_id()?;

    let tbs = Tbs {
        version: x509_cert::Version::V3,
        serial_number: SerialNumber::new(&[serial])?,
        signature: sig_alg.clone(),
        issuer: issuer.clone(),
        validity,
        subject: subject.clone(),
        subject_public_key_info: spki,
        extensions,
    };

    let tbs_der = tbs.to_der()?;
    // PKCS#1 v1.5 is deterministic — no RNG needed.
    let signature: rsa::pkcs1v15::Signature = signer.sign(&tbs_der);
    let sig_bytes = signature.to_vec();

    let cert = SignedCertificate {
        tbs_certificate: tbs,
        signature_algorithm: sig_alg,
        signature: BitString::from_bytes(&sig_bytes)?,
    };

    Ok(cert.to_der()?)
}

/// Build an X.509 certificate signed with RSA-PSS SHA-384.
///
/// The certificate's `signatureAlgorithm` and TBS `signature` fields both use
/// the RSA-PSS OID, matching what the `sev` crate's `Verifiable` trait expects.
fn build_rsa_pss_cert(
    serial: u8,
    issuer: &x509_cert::name::Name,
    subject: &x509_cert::name::Name,
    spki: SubjectPublicKeyInfoOwned,
    signer: &rsa::pss::SigningKey<rsa_sha2::Sha384>,
    validity: Validity,
    extensions: Option<x509_cert::ext::Extensions>,
) -> Result<Vec<u8>, Box<dyn std::error::Error + Send + Sync>> {
    let sig_alg = rsa_pss_alg_id()?;

    let tbs = Tbs {
        version: x509_cert::Version::V3,
        serial_number: SerialNumber::new(&[serial])?,
        signature: sig_alg.clone(),
        issuer: issuer.clone(),
        validity,
        subject: subject.clone(),
        subject_public_key_info: spki,
        extensions,
    };

    let tbs_der = tbs.to_der()?;

    let signature: rsa::pss::Signature = signer.sign_with_rng(&mut os_rng(), &tbs_der);
    let sig_bytes = signature.to_vec();

    let cert = SignedCertificate {
        tbs_certificate: tbs,
        signature_algorithm: sig_alg,
        signature: BitString::from_bytes(&sig_bytes)?,
    };

    Ok(cert.to_der()?)
}

/// Compute a 20-byte key identifier from an SPKI by hashing the
/// `subjectPublicKey` BIT STRING contents. RFC 5280 §4.2.1.2 method 1
/// specifies SHA-1, but the spec also explicitly permits "other methods …
/// for generating unique numbers"; we use truncated SHA-256 so we can stay
/// on the workspace's existing `sha2` dependency. Apple's chain builder
/// matches AKI/SKI by byte equality and doesn't re-hash anything, so any
/// stable function over the SPKI produces compatible identifiers as long
/// as we use the same one everywhere.
fn key_id_from_spki(spki: &SubjectPublicKeyInfoOwned) -> Vec<u8> {
    let pk_bits = spki.subject_public_key.raw_bytes();
    let hash: [u8; 32] = Sha256::digest(pk_bits).into();
    hash[..20].to_vec()
}

/// Build a SubjectKeyIdentifier extension wrapping the given identifier.
fn subject_key_id_ext(
    key_id: &[u8],
) -> Result<x509_cert::ext::Extension, Box<dyn std::error::Error + Send + Sync>> {
    let ski =
        x509_cert::ext::pkix::SubjectKeyIdentifier(der::asn1::OctetString::new(key_id.to_vec())?);
    Ok(x509_cert::ext::Extension {
        extn_id: ObjectIdentifier::new_unwrap("2.5.29.14"),
        critical: false,
        extn_value: der::asn1::OctetString::new(ski.to_der()?)?,
    })
}

/// Build an AuthorityKeyIdentifier extension whose `keyIdentifier` field
/// references the given parent key identifier.
fn authority_key_id_ext(
    issuer_key_id: &[u8],
) -> Result<x509_cert::ext::Extension, Box<dyn std::error::Error + Send + Sync>> {
    let aki = x509_cert::ext::pkix::AuthorityKeyIdentifier {
        key_identifier: Some(der::asn1::OctetString::new(issuer_key_id.to_vec())?),
        authority_cert_issuer: None,
        authority_cert_serial_number: None,
    };
    Ok(x509_cert::ext::Extension {
        extn_id: ObjectIdentifier::new_unwrap("2.5.29.35"),
        critical: false,
        extn_value: der::asn1::OctetString::new(aki.to_der()?)?,
    })
}

/// Build the AMD KDS extensions that bind a VCEK to one TCB and one chip,
/// encoded as the KDS encodes them: each SPL a DER INTEGER, the hwID 64
/// untagged bytes. The verifier compares a report's `reported_tcb` and
/// `CHIP_ID` against these, so they carry exactly what `build_report`
/// writes.
fn vcek_binding_extensions()
-> Result<Vec<x509_cert::ext::Extension>, Box<dyn std::error::Error + Send + Sync>> {
    let kds = |oid: &str, value: Vec<u8>| {
        Ok::<_, Box<dyn std::error::Error + Send + Sync>>(x509_cert::ext::Extension {
            extn_id: ObjectIdentifier::new_unwrap(oid),
            critical: false,
            extn_value: der::asn1::OctetString::new(value)?,
        })
    };
    let (bl, tee, snp, ucode) = MOCK_TCB;
    Ok(vec![
        kds(OID_BL_SPL, bl.to_der()?)?,
        kds(OID_TEE_SPL, tee.to_der()?)?,
        kds(OID_SNP_SPL, snp.to_der()?)?,
        kds(OID_UCODE_SPL, ucode.to_der()?)?,
        kds(OID_HWID, MOCK_CHIP_ID.to_vec())?,
    ])
}

/// Build the non-critical CRL number extension required for a complete v2
/// CRL. The mock has one freshly generated CRL per process, so its sequence
/// starts at one each time.
fn crl_number_ext(
    number: u8,
) -> Result<x509_cert::ext::Extension, Box<dyn std::error::Error + Send + Sync>> {
    let number = x509_cert::ext::pkix::CrlNumber(der::asn1::Uint::new(&[number])?);
    Ok(x509_cert::ext::Extension {
        extn_id: ObjectIdentifier::new_unwrap("2.5.29.20"),
        critical: false,
        extn_value: der::asn1::OctetString::new(number.to_der()?)?,
    })
}

/// Build the extensions for a CA cert (ARK / ASK):
///   * BasicConstraints CA:TRUE (critical)
///   * KeyUsage keyCertSign + cRLSign (critical)
///   * SubjectKeyIdentifier from `own_key_id`
///   * AuthorityKeyIdentifier from `issuer_key_id` (for a self-signed root,
///     pass the same value as `own_key_id`)
///
/// macOS's chain builder requires both SKI on the parent and AKI on the
/// child to construct a chain — without them it refuses to fall back to
/// DN matching, even when subject/issuer DNs are byte-identical. RFC 5280
/// §4.2.1.1 / §4.2.1.2 list these as MUST for conforming CAs.
fn ca_extensions(
    own_key_id: &[u8],
    issuer_key_id: &[u8],
) -> Result<x509_cert::ext::Extensions, Box<dyn std::error::Error + Send + Sync>> {
    use x509_cert::ext::pkix::{KeyUsage, KeyUsages};

    let bc = x509_cert::ext::pkix::BasicConstraints {
        ca: true,
        path_len_constraint: None,
    };
    let bc_ext = x509_cert::ext::Extension {
        extn_id: ObjectIdentifier::new_unwrap("2.5.29.19"),
        critical: true,
        extn_value: der::asn1::OctetString::new(bc.to_der()?)?,
    };

    let ku = KeyUsage(KeyUsages::KeyCertSign | KeyUsages::CRLSign);
    let ku_ext = x509_cert::ext::Extension {
        extn_id: ObjectIdentifier::new_unwrap("2.5.29.15"),
        critical: true,
        extn_value: der::asn1::OctetString::new(ku.to_der()?)?,
    };

    Ok(vec![
        bc_ext,
        ku_ext,
        subject_key_id_ext(own_key_id)?,
        authority_key_id_ext(issuer_key_id)?,
    ])
}

/// Build the extensions for an end-entity TLS server cert:
///   * BasicConstraints CA:FALSE (critical)
///   * KeyUsage digitalSignature + keyEncipherment (critical)
///   * ExtendedKeyUsage serverAuth (required by macOS for TLS server certs)
///   * SubjectKeyIdentifier from `own_key_id`
///   * AuthorityKeyIdentifier from `issuer_key_id`
///   * SubjectAltName listing each name: an IP literal as an address, anything
///     else as a DNS name
fn tls_leaf_extensions(
    dns_names: &[&str],
    own_key_id: &[u8],
    issuer_key_id: &[u8],
) -> Result<x509_cert::ext::Extensions, Box<dyn std::error::Error + Send + Sync>> {
    use der::asn1::Ia5String;
    use x509_cert::ext::pkix::name::GeneralName;
    use x509_cert::ext::pkix::{KeyUsage, KeyUsages};

    let bc = x509_cert::ext::pkix::BasicConstraints {
        ca: false,
        path_len_constraint: None,
    };
    let bc_ext = x509_cert::ext::Extension {
        extn_id: ObjectIdentifier::new_unwrap("2.5.29.19"),
        critical: true,
        extn_value: der::asn1::OctetString::new(bc.to_der()?)?,
    };

    let ku = KeyUsage(KeyUsages::DigitalSignature | KeyUsages::KeyEncipherment);
    let ku_ext = x509_cert::ext::Extension {
        extn_id: ObjectIdentifier::new_unwrap("2.5.29.15"),
        critical: true,
        extn_value: der::asn1::OctetString::new(ku.to_der()?)?,
    };

    // ExtendedKeyUsage = serverAuth (1.3.6.1.5.5.7.3.1)
    let eku = x509_cert::ext::pkix::ExtendedKeyUsage(vec![ObjectIdentifier::new_unwrap(
        "1.3.6.1.5.5.7.3.1",
    )]);
    let eku_ext = x509_cert::ext::Extension {
        extn_id: ObjectIdentifier::new_unwrap("2.5.29.37"),
        critical: false,
        extn_value: der::asn1::OctetString::new(eku.to_der()?)?,
    };

    let mut general_names: Vec<GeneralName> = dns_names
        .iter()
        .map(|n| match n.parse::<std::net::IpAddr>() {
            Ok(std::net::IpAddr::V4(ip)) => Ok::<_, der::Error>(GeneralName::IpAddress(
                der::asn1::OctetString::new(ip.octets().to_vec())?,
            )),
            Ok(std::net::IpAddr::V6(ip)) => Ok(GeneralName::IpAddress(
                der::asn1::OctetString::new(ip.octets().to_vec())?,
            )),
            Err(_) => Ok(GeneralName::DnsName(Ia5String::new(*n)?)),
        })
        .collect::<Result<_, _>>()?;
    // The IPv4 loopback too, so a client can reach an in-process shim
    // without resolving a name (a build sandbox may have no resolver).
    general_names.push(GeneralName::IpAddress(der::asn1::OctetString::new(
        [127u8, 0, 0, 1].to_vec(),
    )?));
    let san = x509_cert::ext::pkix::SubjectAltName(general_names);
    let san_ext = x509_cert::ext::Extension {
        extn_id: ObjectIdentifier::new_unwrap("2.5.29.17"),
        critical: false,
        extn_value: der::asn1::OctetString::new(san.to_der()?)?,
    };

    Ok(vec![
        bc_ext,
        ku_ext,
        eku_ext,
        subject_key_id_ext(own_key_id)?,
        authority_key_id_ext(issuer_key_id)?,
        san_ext,
    ])
}

// ── Report construction ─────────────────────────────────────────────────

/// Write a TcbVersion in legacy Genoa format: [bl, tee, 0, 0, 0, 0, snp, ucode]
fn write_tcb(report: &mut [u8], offset: usize, (bl, tee, snp, ucode): (u8, u8, u8, u8)) {
    report[offset] = bl;
    report[offset + 1] = tee;
    report[offset + 6] = snp;
    report[offset + 7] = ucode;
}

/// Build a mock SEV-SNP attestation report (AMD report version 3, Genoa
/// layout — matching what production firmware 1.55+ emits and what the
/// verifier's hygiene checks require).
///
/// `report_data_prefix` is written into the first 32 bytes of `REPORT_DATA`
/// (the remaining 32 stay zero). For the fresh nonce-bound flow this is
/// the domain-separated v1 envelope digest.
fn build_report(
    measurement: &[u8],
    host_data: &[u8; 32],
    report_data_prefix: &[u8; 32],
) -> [u8; REPORT_SIZE] {
    let mut report = [0u8; REPORT_SIZE];

    // HOST_DATA: what a real host passes at launch (the config's SHA-256).
    report[OFF_HOST_DATA..OFF_HOST_DATA + 32].copy_from_slice(host_data);

    // Version = 3 (V3 report, adds the CPUID family/model/stepping fields)
    report[OFF_VERSION..OFF_VERSION + 4].copy_from_slice(&3u32.to_le_bytes());

    // Guest policy: the platform's IGVM images' (`0x30133`: firmware ABI
    // 1.51, SMT allowed, the reserved must-be-one bit; DEBUG and MIGRATE_MA
    // clear).
    report[OFF_POLICY..OFF_POLICY + 8].copy_from_slice(&MOCK_GUEST_POLICY.to_le_bytes());

    // sig_algo = 1 (ECDSA P-384 SHA-384)
    report[OFF_SIG_ALGO..OFF_SIG_ALGO + 4].copy_from_slice(&1u32.to_le_bytes());

    // CPUID family/model/stepping: Genoa (family 0x19, model 0x11). In V3
    // reports these drive the parser's generation detection.
    report[OFF_CPUID_FAM] = 0x19;
    report[OFF_CPUID_FAM + 1] = 0x11;
    report[OFF_CPUID_FAM + 2] = 0x01;

    // TCB values: the TCB the VCEK is endorsed for (`vcek_binding_extensions`).
    write_tcb(&mut report, OFF_CURRENT_TCB, MOCK_TCB);
    write_tcb(&mut report, OFF_REPORTED_TCB, MOCK_TCB);
    write_tcb(&mut report, OFF_COMMITTED_TCB, MOCK_TCB);
    write_tcb(&mut report, OFF_LAUNCH_TCB, MOCK_TCB);

    // report_data[0..32] = the v1 envelope digest; the rest stays zero.
    report[OFF_REPORT_DATA..OFF_REPORT_DATA + 32].copy_from_slice(report_data_prefix);

    // measurement (48 bytes)
    let len = measurement.len().min(48);
    report[OFF_MEASUREMENT..OFF_MEASUREMENT + len].copy_from_slice(&measurement[..len]);

    // chip_id — the hwID the VCEK is endorsed for.
    report[OFF_CHIP_ID..OFF_CHIP_ID + 64].copy_from_slice(&MOCK_CHIP_ID);

    report
}

/// Sign the report body with ECDSA P-384 SHA-384 and write the signature
/// at offset 0x2A0. The `sev` crate expects 72-byte R and S fields containing
/// 48-byte little-endian scalars, zero-padded to 72 bytes.
fn sign_report(report: &mut [u8; REPORT_SIZE], key: &p384::ecdsa::SigningKey) {
    use p384::ecdsa::signature::Signer;

    let sig: p384::ecdsa::Signature = key.sign(&report[..OFF_SIGNATURE]);
    let (r, s) = sig.split_bytes();

    // R: 48 bytes big-endian → little-endian in first 48 bytes of 72-byte field
    let mut r_le: Vec<u8> = r.to_vec();
    r_le.reverse();
    report[OFF_SIGNATURE..OFF_SIGNATURE + 48].copy_from_slice(&r_le);

    // S: same layout, at offset +72
    let mut s_le: Vec<u8> = s.to_vec();
    s_le.reverse();
    report[OFF_SIGNATURE + 72..OFF_SIGNATURE + 72 + 48].copy_from_slice(&s_le);
}

// ── Key/cert persistence ────────────────────────────────────────────────

/// Load an RSA private key from disk, or generate and persist a new one.
fn load_or_generate_rsa_key(
    path: impl AsRef<Path>,
    label: &str,
) -> Result<rsa::PrivateKey, Box<dyn std::error::Error + Send + Sync>> {
    let path = path.as_ref();
    if path.exists() {
        info!("Loading persistent {label} key from {}", path.display());
        let pem = fs::read_to_string(path)?;
        tighten_key_permissions(path);
        Ok(<rsa::PrivateKey as rsa::pkcs8::DecodePrivateKey>::from_pkcs8_pem(&pem)?)
    } else {
        info!("Generating new {RSA_KEY_BITS}-bit {label} key...");
        let key = rsa::PrivateKey::new(&mut os_rng(), RSA_KEY_BITS)?;
        let pem = rsa::pkcs8::EncodePrivateKey::to_pkcs8_pem(&key, rsa::pkcs8::LineEnding::LF)?;
        write_private_key_pem(path, pem.as_bytes())?;
        Ok(key)
    }
}

/// Persist private key material owner-only (0600).
///
/// Every key this file mints is a **CA signing key**, and `tls-ca.key` is the
/// sharp one: developers are told to trust its root in the OS store, so
/// whoever can read it can mint a certificate for *any* hostname that machine
/// will then accept. That is a local MITM primitive for every other account
/// on the box, not something scoped to the shim — so it does not get the
/// 0644 a plain `fs::write` leaves under the usual umask. Certificates are
/// public material and keep default modes.
fn write_private_key_pem(
    path: &Path,
    bytes: &[u8],
) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    #[cfg(unix)]
    {
        use std::io::Write;
        use std::os::unix::fs::OpenOptionsExt;
        // `mode` applies at creation, which is the only case here (the caller
        // writes solely when the path does not exist).
        let mut file = fs::OpenOptions::new()
            .write(true)
            .create(true)
            .truncate(true)
            .mode(0o600)
            .open(path)?;
        file.write_all(bytes)?;
    }
    #[cfg(not(unix))]
    fs::write(path, bytes)?;
    Ok(())
}

/// Narrow an existing key file to 0600 when it is more permissive.
///
/// A `.dev-certs/` minted before the 0600 write above is exactly the exposure
/// this closes, and the shim already opens these files on every boot — so the
/// cheapest way to fix existing checkouts is to fix them in place, loudly.
/// Best-effort by design: a bind mount whose backing filesystem or uid
/// mapping refuses `chmod` must not stop the shim from starting.
#[cfg(unix)]
fn tighten_key_permissions(path: &Path) {
    use std::os::unix::fs::PermissionsExt;
    let Ok(meta) = fs::metadata(path) else {
        return;
    };
    let mode = meta.permissions().mode() & 0o777;
    if mode & 0o077 == 0 {
        return;
    }
    match fs::set_permissions(path, fs::Permissions::from_mode(0o600)) {
        Ok(()) => warn!(
            "Tightened {} from {mode:o} to 600 — a private key readable by \
             other accounts can mint certs for any host this machine trusts",
            path.display()
        ),
        Err(e) => warn!(
            "{} is mode {mode:o} (group/world readable) and could not be \
             tightened: {e}. Anyone who can read it can mint certs for any \
             host this machine trusts.",
            path.display()
        ),
    }
}

#[cfg(not(unix))]
fn tighten_key_permissions(_path: &Path) {}

/// A persisted PSS CA (ARK / ASK): signing key, cert DER, parsed subject,
/// and the key identifier used by downstream certs to populate AKI.
struct PersistedCa {
    signer: rsa::pss::SigningKey<rsa_sha2::Sha384>,
    cert_der: Vec<u8>,
    subject: x509_cert::name::Name,
    key_id: Vec<u8>,
}

/// A persisted PKCS#1 v1.5 CA (TLS-CA): the TLS chain's trust anchor. The
/// TLS leaf is sent on the wire alone, with the developer's keychain (or an
/// in-process caller's root store, [`RunningShim::tls_ca_der`]) providing
/// the root.
struct PersistedTlsCa {
    signer: rsa::pkcs1v15::SigningKey<rsa_sha2::Sha384>,
    cert_der: Vec<u8>,
    subject: x509_cert::name::Name,
    key_id: Vec<u8>,
}

/// Encode a DER cert as PEM and write it to `path`.
fn write_cert_pem_atomic(
    der: &[u8],
    path: &Path,
) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    use der::pem::LineEnding;
    let cert = x509_cert::Certificate::from_der(der)?;
    let pem = der::EncodePem::to_pem(&cert, LineEnding::LF)?;
    fs::write(path, &pem)?;
    Ok(())
}

/// Load `cert_path` if it exists and verify its SPKI matches `pub_spki_der`,
/// otherwise call `build` to create a fresh cert and persist it.
///
/// The on-disk pair `(key_path, cert_path)` is the source of trust: the shim
/// only writes when nothing is there, never overwrites, and refuses to start
/// if a cert is found that doesn't match its companion key (the developer
/// must manually delete `.dev-certs/` to recover).
fn load_or_create_pem<F>(
    label: &str,
    cert_path: &Path,
    pub_spki_der: &[u8],
    build: F,
) -> Result<Vec<u8>, Box<dyn std::error::Error + Send + Sync>>
where
    F: FnOnce() -> Result<Vec<u8>, Box<dyn std::error::Error + Send + Sync>>,
{
    if cert_path.exists() {
        info!(
            "Loading persistent {label} cert from {}",
            cert_path.display()
        );
        let pem = fs::read_to_string(cert_path)?;
        let cert = <x509_cert::Certificate as der::DecodePem>::from_pem(&pem)?;
        let cert_spki_der = cert.tbs_certificate().subject_public_key_info().to_der()?;
        if cert_spki_der != pub_spki_der {
            return Err(format!(
                "{label} cert at {} does not match its companion key on disk; \
                 delete the .dev-certs/ directory to regenerate the chain",
                cert_path.display(),
            )
            .into());
        }
        Ok(cert.to_der()?)
    } else {
        info!("Generating new {label} cert");
        let cert_der = build()?;
        write_cert_pem_atomic(&cert_der, cert_path)?;
        info!("{label} cert written to {}", cert_path.display());
        Ok(cert_der)
    }
}

/// Load or generate the persistent ARK (self-signed root). Bundles the
/// signing key, the resulting cert DER, and parsed metadata for downstream use.
fn load_or_create_ark(
    cert_dir: &Path,
) -> Result<PersistedCa, Box<dyn std::error::Error + Send + Sync>> {
    let key_path = cert_dir.join("ark.key");
    let cert_path = cert_dir.join("ark.pem");

    let key = load_or_generate_rsa_key(&key_path, "ARK")?;
    let signer = rsa::pss::SigningKey::<rsa_sha2::Sha384>::new(key.clone());

    let pub_spki_der = rsa::pkcs8::EncodePublicKey::to_public_key_der(&key.to_public_key())?
        .as_bytes()
        .to_vec();
    let spki = SubjectPublicKeyInfoOwned::from_der(&pub_spki_der)?;

    let subject = x509_cert::name::Name::from_str("CN=Local Dev Root CA")?;
    let key_id = key_id_from_spki(&spki);

    let subject_for_build = subject.clone();
    let spki_for_build = spki.clone();
    let signer_for_build = signer.clone();
    let key_id_for_build = key_id.clone();
    let cert_der = load_or_create_pem("ARK", &cert_path, &pub_spki_der, move || {
        // 10-year window pinned at generation time. Stays inside UtcTime range
        // (≤2049) until late 2039; that's longer than this dev tool will live.
        let validity = validity_from_now(Duration::from_secs(10 * 365 * 24 * 60 * 60))?;
        // Self-signed root: AKI references our own SKI.
        let extensions = ca_extensions(&key_id_for_build, &key_id_for_build)?;
        build_rsa_pss_cert(
            1,
            &subject_for_build,
            &subject_for_build,
            spki_for_build,
            &signer_for_build,
            validity,
            Some(extensions),
        )
    })?;

    Ok(PersistedCa {
        signer,
        cert_der,
        subject,
        key_id,
    })
}

/// Load or generate the persistent ASK (signed by ARK).
fn load_or_create_ask(
    cert_dir: &Path,
    ark: &PersistedCa,
) -> Result<PersistedCa, Box<dyn std::error::Error + Send + Sync>> {
    let key_path = cert_dir.join("ask.key");
    let cert_path = cert_dir.join("ask.pem");

    let key = load_or_generate_rsa_key(&key_path, "ASK")?;
    let signer = rsa::pss::SigningKey::<rsa_sha2::Sha384>::new(key.clone());

    let pub_spki_der = rsa::pkcs8::EncodePublicKey::to_public_key_der(&key.to_public_key())?
        .as_bytes()
        .to_vec();
    let spki = SubjectPublicKeyInfoOwned::from_der(&pub_spki_der)?;

    // ASK uses the same DN as ARK (the `sev` crate's chain verifier doesn't
    // check names, and matching them keeps the chain visually simple).
    let subject = ark.subject.clone();
    let key_id = key_id_from_spki(&spki);

    let ark_subject = ark.subject.clone();
    let subject_for_build = subject.clone();
    let spki_for_build = spki.clone();
    let ark_signer = ark.signer.clone();
    let ark_key_id = ark.key_id.clone();
    let key_id_for_build = key_id.clone();
    let cert_der = load_or_create_pem("ASK", &cert_path, &pub_spki_der, move || {
        let validity = validity_from_now(Duration::from_secs(10 * 365 * 24 * 60 * 60))?;
        let extensions = ca_extensions(&key_id_for_build, &ark_key_id)?;
        build_rsa_pss_cert(
            2,
            &ark_subject,
            &subject_for_build,
            spki_for_build,
            &ark_signer,
            validity,
            Some(extensions),
        )
    })?;

    Ok(PersistedCa {
        signer,
        cert_der,
        subject,
        key_id,
    })
}

/// Load or generate the persistent TLS-CA — a self-signed PKCS#1 v1.5 root
/// used *only* to sign the ephemeral TLS leaf. This is what developers trust
/// in their OS keychain. It is intentionally unrelated to the ARK so the SEV
/// chain (which the `sev` crate requires to be PSS) doesn't drag PSS into
/// the TLS path, where Apple's Security framework refuses to handle it.
fn load_or_create_tls_ca(
    cert_dir: &Path,
) -> Result<PersistedTlsCa, Box<dyn std::error::Error + Send + Sync>> {
    let key_path = cert_dir.join("tls-ca.key");
    let cert_path = cert_dir.join("tls-ca.pem");

    let key = load_or_generate_rsa_key(&key_path, "TLS-CA")?;
    let signer = rsa::pkcs1v15::SigningKey::<rsa_sha2::Sha384>::new(key.clone());

    let pub_spki_der = rsa::pkcs8::EncodePublicKey::to_public_key_der(&key.to_public_key())?
        .as_bytes()
        .to_vec();
    let spki = SubjectPublicKeyInfoOwned::from_der(&pub_spki_der)?;

    let subject = x509_cert::name::Name::from_str("CN=Local Dev TLS Root")?;
    let key_id = key_id_from_spki(&spki);

    let subject_for_build = subject.clone();
    let spki_for_build = spki.clone();
    let signer_for_build = signer.clone();
    let key_id_for_build = key_id.clone();
    let cert_der = load_or_create_pem("TLS-CA", &cert_path, &pub_spki_der, move || {
        // 10-year window pinned at generation time. Roots are exempt from
        // Apple's 398-day cap on leaves, so a long window is fine.
        let validity = validity_from_now(Duration::from_secs(10 * 365 * 24 * 60 * 60))?;
        let extensions = ca_extensions(&key_id_for_build, &key_id_for_build)?;
        build_rsa_pkcs1_cert(
            10,
            &subject_for_build,
            &subject_for_build,
            spki_for_build,
            &signer_for_build,
            validity,
            Some(extensions),
        )
    })?;

    Ok(PersistedTlsCa {
        signer,
        cert_der,
        subject,
        key_id,
    })
}

/// Generate an ephemeral TLS leaf signed by the TLS-CA using RSA PKCS#1 v1.5
/// SHA-384. Returns `(leaf_der, leaf_private_key_der)`. The leaf's SPKI is a
/// fresh ECDSA key on `curve`, generated for this boot only.
fn build_tls_leaf(
    tls_ca: &PersistedTlsCa,
    dns_names: &[&str],
    curve: LeafCurve,
) -> Result<
    (Vec<u8>, rustls::pki_types::PrivateKeyDer<'static>),
    Box<dyn std::error::Error + Send + Sync>,
> {
    let (tls_spki_der, pkcs8) = match curve {
        LeafCurve::P384 => {
            let key = p384::ecdsa::SigningKey::generate_from_rng(&mut os_rng());
            (
                p384::pkcs8::EncodePublicKey::to_public_key_der(key.verifying_key())?,
                p384::pkcs8::EncodePrivateKey::to_pkcs8_der(&key)?,
            )
        }
        LeafCurve::P256 => {
            let key = p256::ecdsa::SigningKey::generate_from_rng(&mut os_rng());
            (
                p256::pkcs8::EncodePublicKey::to_public_key_der(key.verifying_key())?,
                p256::pkcs8::EncodePrivateKey::to_pkcs8_der(&key)?,
            )
        }
    };
    let tls_spki = SubjectPublicKeyInfoOwned::from_der(tls_spki_der.as_bytes())?;

    let leaf_subject = x509_cert::name::Name::from_str("CN=tinfoil-shim-mock")?;
    let leaf_key_id = key_id_from_spki(&tls_spki);

    // 365 days — well under Apple's 398-day cap on TLS server certs.
    let validity = validity_from_now(Duration::from_secs(365 * 24 * 60 * 60))?;
    let cert_der = build_rsa_pkcs1_cert(
        11,
        &tls_ca.subject,
        &leaf_subject,
        tls_spki,
        &tls_ca.signer,
        validity,
        Some(tls_leaf_extensions(
            dns_names,
            &leaf_key_id,
            &tls_ca.key_id,
        )?),
    )?;

    let key_der = rustls::pki_types::PrivateKeyDer::Pkcs8(
        rustls::pki_types::PrivatePkcs8KeyDer::from(pkcs8.as_bytes().to_vec()),
    );

    Ok((cert_der, key_der))
}

// ── Running a shim ──────────────────────────────────────────────────────

/// Errors from building or running a shim.
pub type BoxError = Box<dyn std::error::Error + Send + Sync>;

/// One shim: what it fronts and what it attests to.
pub struct ShimConfig {
    /// The upstream every non-attestation request is proxied to.
    pub upstream_url: String,
    /// Where to listen (port 0 for any free port).
    pub listen_addr: SocketAddr,
    /// The launch measurement the mock SEV-SNP report carries (48 bytes).
    pub measurement: Vec<u8>,
    /// The HOST_DATA the mock SEV-SNP report carries.
    pub host_data: [u8; 32],
    /// Where the persistent ARK, ASK and TLS-CA live (created if missing).
    pub cert_dir: PathBuf,
    /// NVIDIA GPU evidence items each attestation carries, every one bound to
    /// that handshake's nonce.
    pub gpus: u32,
    /// Names the TLS leaf is issued for beside `localhost`, `server`, `shim`
    /// and `127.0.0.1`: DNS names, or IP literals (issued as addresses), such
    /// as the LAN address a phone reaches a development machine's shim at.
    pub extra_tls_names: Vec<String>,
    /// Break one binding in every document served (tests of refusals).
    pub misbind: Option<Misbinding>,
}

/// The TLS server a shim runs, for tests of what a client refuses. The
/// default is the production shim's shape: a P-384 leaf, TLS 1.2 and 1.3,
/// and every key-exchange group the process-default provider has.
#[derive(Clone, Debug, Default)]
pub struct ServerTls {
    /// The leaf key's curve.
    pub leaf: LeafCurve,
    /// Key-exchange groups to offer; `None` keeps the provider's.
    pub kx_groups: Option<Vec<rustls::NamedGroup>>,
    /// Serve TLS 1.2 only.
    pub tls12_only: bool,
}

/// The curve of a shim's TLS leaf key.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum LeafCurve {
    #[default]
    P384,
    P256,
}

/// A shim serving in this process. Dropping it stops the listener and every
/// connection it accepted.
pub struct RunningShim {
    /// The bound address.
    pub local_addr: SocketAddr,
    /// The mock AMD root and intermediate, for a verifier's
    /// `trusted_ark_der` / `trusted_ask_der`.
    pub ark_der: Vec<u8>,
    pub ask_der: Vec<u8>,
    /// The root the TLS leaf chains to, for a client's TLS root store.
    pub tls_ca_der: Vec<u8>,
    attestations: Arc<AtomicUsize>,
    task: tokio::task::JoinHandle<()>,
}

impl RunningShim {
    /// Attestation documents served so far: one per attested handshake.
    pub fn attestations(&self) -> usize {
        self.attestations.load(Ordering::Relaxed)
    }

    /// Serve until the listener fails.
    pub async fn wait(mut self) {
        let task = std::mem::replace(&mut self.task, tokio::spawn(async {}));
        let _ = task.await;
    }
}

impl Drop for RunningShim {
    fn drop(&mut self) {
        self.task.abort();
    }
}

/// Create the persistent ARK, ASK and TLS-CA under `cert_dir` if any is
/// missing, and leave existing ones unchanged. [`start`] does the same; a
/// caller starting several shims over one directory at once calls this first,
/// so they never race to create it.
pub fn ensure_persistent_material(cert_dir: &Path) -> Result<(), BoxError> {
    fs::create_dir_all(cert_dir)?;
    let ark = load_or_create_ark(cert_dir)?;
    load_or_create_ask(cert_dir, &ark)?;
    load_or_create_tls_ca(cert_dir)?;
    Ok(())
}

/// Build a shim's attestation material and start serving it.
pub async fn start(config: ShimConfig) -> Result<RunningShim, BoxError> {
    start_with_tls(config, ServerTls::default()).await
}

/// [`start`], with the TLS server shaped by `server_tls`.
pub async fn start_with_tls(
    config: ShimConfig,
    server_tls: ServerTls,
) -> Result<RunningShim, BoxError> {
    let ShimConfig {
        upstream_url,
        listen_addr,
        measurement,
        host_data,
        cert_dir,
        gpus,
        extra_tls_names,
        misbind,
    } = config;

    // ── 1. Load or generate the persistent ARK + ASK ────────────────────
    //
    // The on-disk pair under `cert_dir` is the source of trust. If it
    // already exists we load it unchanged so the developer's keychain trust
    // (or `--hardware-root-ca` config) survives restarts. The shim never
    // overwrites existing files.

    fs::create_dir_all(&cert_dir)?;
    let cert_dir_path = cert_dir.as_path();
    let ark = load_or_create_ark(cert_dir_path)?;
    let ask = load_or_create_ask(cert_dir_path, &ark)?;
    let tls_ca = load_or_create_tls_ca(cert_dir_path)?;

    // ── 2. Generate the ephemeral VCEK (signed by ASK) ──────────────────

    let vcek_signing_key = p384::ecdsa::SigningKey::generate_from_rng(&mut os_rng());
    let vcek_pub_key = p384::PublicKey::from(vcek_signing_key.verifying_key());
    let vcek_pub_spki_der = p384::pkcs8::EncodePublicKey::to_public_key_der(&vcek_pub_key)?;
    let vcek_spki = SubjectPublicKeyInfoOwned::from_der(vcek_pub_spki_der.as_ref())?;

    // VCEK is ephemeral and only used in the SEV chain (the `sev` crate
    // doesn't enforce strict validity policy), so a generous 5-year window
    // from boot is fine. We give it an AKI referencing ASK so chain
    // builders that follow SKI/AKI links work end-to-end, and the KDS
    // SPL/hwID extensions the verifier binds every report to.
    let vcek_validity = validity_from_now(Duration::from_secs(5 * 365 * 24 * 60 * 60))?;
    let mut vcek_extensions = vec![authority_key_id_ext(&ask.key_id)?];
    vcek_extensions.extend(vcek_binding_extensions()?);
    let vcek_der = build_rsa_pss_cert(
        3,
        &ask.subject,
        &ask.subject,
        vcek_spki,
        &ask.signer,
        vcek_validity,
        Some(vcek_extensions),
    )?;

    // ── 3. Self-check: verify the ARK → ASK → VCEK chain ────────────────

    {
        use sev::certs::snp::{Certificate as SevCert, Chain, Verifiable, ca};

        let sev_ark = SevCert::from_der(&ark.cert_der).expect("self-check: failed to parse ARK");
        let sev_ask = SevCert::from_der(&ask.cert_der).expect("self-check: failed to parse ASK");
        let sev_vcek = SevCert::from_der(&vcek_der).expect("self-check: failed to parse VCEK");

        let chain = Chain {
            ca: ca::Chain {
                ark: sev_ark,
                ask: sev_ask,
            },
            vek: sev_vcek,
        };
        (&chain)
            .verify()
            .expect("self-check: certificate chain verification failed");
        info!("Self-check: certificate chain verified (ARK → ASK → VCEK)");
    }

    // ── 4. Build the ephemeral TLS leaf, signed by TLS-CA (PKCS#1 v1.5) ─
    //
    // The leaf is rooted in the persistent TLS-CA, so a developer who has
    // trusted `tls-ca.pem` in their OS keychain doesn't need to do anything
    // when the shim restarts and rotates the leaf. ARK is *not* used for
    // TLS — Apple's Security framework refuses to handle PSS in chain
    // validation, so we keep the SEV-SNP and TLS chains fully separate.

    let mut tls_names = vec!["localhost", "server", "shim"];
    tls_names.extend(extra_tls_names.iter().map(String::as_str));
    let (tls_cert_der, tls_key_der) = build_tls_leaf(&tls_ca, &tls_names, server_tls.leaf)?;
    if !extra_tls_names.is_empty() {
        info!("TLS leaf also issued for: {}", extra_tls_names.join(", "));
    }
    let cert_der = rustls::pki_types::CertificateDer::from(tls_cert_der.clone());
    let key_der = tls_key_der;

    // ── 5. Compute TLS fingerprint ──────────────────────────────────────

    let parsed_tls = x509_cert::Certificate::from_der(&tls_cert_der)?;
    let tls_spki_der = parsed_tls
        .tbs_certificate()
        .subject_public_key_info()
        .to_der()?;
    let tls_fingerprint: [u8; 32] = Sha256::digest(&tls_spki_der).into();

    info!("TLS fingerprint: {}", hex::encode(tls_fingerprint));
    info!("Measurement: {}", hex::encode(&measurement));

    // ── 6. Assemble the fresh-attestation builder ───────────────────────
    //
    // Reports are now built per request (each nonce yields fresh REPORT_DATA),
    // so we stash the per-boot key material in a `FreshBuilder` rather than
    // pre-serializing a static document. The document carries the VCEK,
    // ASK/ARK chain, and CRL as untrusted transport. The verifier requires the
    // carried chain to equal its separately configured mock ARK/ASK anchors.

    let mut hpke_key = [0u8; 32];
    rand_core::Rng::fill_bytes(&mut os_rng(), &mut hpke_key);
    let cert_chain_pem = format!(
        "{}{}",
        der_to_pem_cert(&ask.cert_der),
        der_to_pem_cert(&ark.cert_der)
    );
    let crl_der = build_empty_crl(&ark)?;

    let fresh = Arc::new(FreshBuilder {
        measurement,
        host_data,
        tls_key_fp: tls_fingerprint,
        hpke_key,
        vcek_signing_key,
        vcek_der,
        cert_chain_pem,
        crl_der,
        gpus,
        misbind,
    });

    let attestations = Arc::new(AtomicUsize::new(0));
    let state = AppState {
        fresh,
        upstream_url: upstream_url.clone(),
        proxy_client: reqwest::Client::builder()
            .redirect(reqwest::redirect::Policy::none())
            .tls_backend_preconfigured(tls_config())
            .build()?,
        attestations: attestations.clone(),
    };

    let app = Router::new()
        .route("/.well-known/tinfoil-attestation", get(handle_attestation))
        .fallback(handle_proxy)
        .with_state(state);

    let mut provider = rustls::crypto::CryptoProvider::get_default()
        .ok_or("no rustls crypto provider is installed")?
        .as_ref()
        .clone();
    if let Some(groups) = &server_tls.kx_groups {
        provider.kx_groups.retain(|g| groups.contains(&g.name()));
    }
    let signing_key = provider.key_provider.load_private_key(key_der)?;

    let certified_key = CertifiedKey::new(vec![cert_der], signing_key);
    let resolver = DevCertResolver(ArcSwap::new(Arc::new(certified_key)));

    let versions: &[&rustls::SupportedProtocolVersion] = if server_tls.tls12_only {
        &[&rustls::version::TLS12]
    } else {
        rustls::DEFAULT_VERSIONS
    };
    let tls_config = rustls::ServerConfig::builder_with_provider(Arc::new(provider))
        .with_protocol_versions(versions)?
        .with_no_client_auth()
        .with_cert_resolver(Arc::new(resolver));

    let tls_acceptor = tokio_rustls::TlsAcceptor::from(Arc::new(tls_config));

    let listener = TcpListener::bind(listen_addr).await?;
    let local_addr = listener.local_addr()?;
    info!("Dev shim listening on https://{local_addr}");
    info!("Proxying to {upstream_url}");

    let task = tokio::spawn(async move {
        // Connections live in this set, so stopping the listener's task stops
        // them too.
        let mut connections = tokio::task::JoinSet::new();
        loop {
            let (tcp_stream, remote_addr) = match listener.accept().await {
                Ok(accepted) => accepted,
                Err(e) => {
                    warn!("accept failed: {e}");
                    return;
                }
            };
            while connections.try_join_next().is_some() {}
            let tls_acceptor = tls_acceptor.clone();
            let app = app.clone();

            connections.spawn(async move {
                let tls_stream = match tls_acceptor.accept(tcp_stream).await {
                    Ok(s) => s,
                    Err(e) => {
                        info!("{remote_addr}: TLS handshake failed: {e}");
                        return;
                    }
                };
                info!("{remote_addr}: TLS established");

                let io = TokioIo::new(tls_stream);
                let service = hyper::service::service_fn(move |req| {
                    let mut app = app.clone();
                    async move { app.call(req).await }
                });

                if let Err(e) = AutoBuilder::new(TokioExecutor::new())
                    .serve_connection(io, service)
                    .await
                {
                    debug!("Connection error from {remote_addr}: {e}");
                }
                debug!("{remote_addr}: closed");
            });
        }
    });

    Ok(RunningShim {
        local_addr,
        ark_der: ark.cert_der.clone(),
        ask_der: ask.cert_der.clone(),
        tls_ca_der: tls_ca.cert_der.clone(),
        attestations,
        task,
    })
}

// ── TLS cert resolver ───────────────────────────────────────────────────

#[derive(Debug)]
struct DevCertResolver(ArcSwap<CertifiedKey>);

impl ResolvesServerCert for DevCertResolver {
    fn resolve(&self, _client_hello: ClientHello<'_>) -> Option<Arc<CertifiedKey>> {
        Some(self.0.load_full())
    }
}

// ── HTTP handlers ───────────────────────────────────────────────────────

async fn handle_attestation(
    State(state): State<AppState>,
    Query(query): Query<NonceQuery>,
) -> Response {
    // Mirror the production endpoint: a nonce is required to build a fresh,
    // replay-proof attestation. The verifier always sends one.
    let Some(nonce_hex) = query.nonce else {
        return (
            StatusCode::BAD_REQUEST,
            "missing nonce: GET /.well-known/tinfoil-attestation?nonce=<64 hex chars>",
        )
            .into_response();
    };
    let nonce = match hex::decode(&nonce_hex) {
        Ok(n) if n.len() == 32 => n,
        _ => {
            return (
                StatusCode::BAD_REQUEST,
                "invalid nonce: must be exactly 32 bytes (64 hex chars)",
            )
                .into_response();
        }
    };
    let mut nonce32 = [0u8; 32];
    nonce32.copy_from_slice(&nonce);

    match state.fresh.build(&nonce32) {
        Ok(json) => {
            let served = state.attestations.fetch_add(1, Ordering::Relaxed) + 1;
            info!("attestation #{served} served (nonce {}…)", &nonce_hex[..16]);
            (StatusCode::OK, [("content-type", "application/json")], json).into_response()
        }
        Err(e) => {
            debug!("attestation build failed: {e}");
            (
                StatusCode::INTERNAL_SERVER_ERROR,
                "failed to build attestation",
            )
                .into_response()
        }
    }
}

/// Encode a DER certificate as a PEM string (`-----BEGIN CERTIFICATE-----`).
fn der_to_pem_cert(der: &[u8]) -> String {
    let b64 = base64::engine::general_purpose::STANDARD.encode(der);
    let mut out = String::from("-----BEGIN CERTIFICATE-----\n");
    for chunk in b64.as_bytes().chunks(64) {
        out.push_str(std::str::from_utf8(chunk).expect("base64 is ASCII"));
        out.push('\n');
    }
    out.push_str("-----END CERTIFICATE-----\n");
    out
}

async fn handle_proxy(
    State(state): State<AppState>,
    method: Method,
    uri: Uri,
    headers: HeaderMap,
    body: Body,
) -> Response {
    let path_and_query = uri.path_and_query().map(|p| p.as_str()).unwrap_or("/");
    let target_url = format!("{}{}", state.upstream_url, path_and_query);

    let body_bytes = match axum::body::to_bytes(body, 10 * 1024 * 1024).await {
        Ok(b) => b,
        Err(e) => {
            return (StatusCode::BAD_REQUEST, format!("failed to read body: {e}")).into_response();
        }
    };

    let mut req = state.proxy_client.request(method.clone(), &target_url);
    for (name, value) in &headers {
        if name == "host" || name == "transfer-encoding" {
            continue;
        }
        req = req.header(name, value);
    }
    req = req.body(body_bytes);

    match req.send().await {
        Ok(resp) => {
            let status = resp.status();
            info!("{method} {} → {status}", uri.path());
            let resp_headers = resp.headers().clone();

            // Forward the upstream body as a *stream*. We previously
            // collected `resp.bytes().await` into a single buffer, which
            // worked for short JSON responses but broke streaming
            // (`text/event-stream`) traffic — the shim would wait until
            // the upstream's stream ended before sending a single byte
            // to the client. On a long generation the client's TCP
            // connection would die waiting and report "connection closed
            // before message completed", with no eidola-server-gateway log
            // entry because the server was happily emitting chunks the
            // shim never forwarded.
            let body = Body::from_stream(resp.bytes_stream());

            let mut response = (status, body).into_response();
            // `Body::from_stream` is chunked transfer encoding by the
            // time it reaches the client; drop any upstream
            // content-length / transfer-encoding headers so axum's
            // body layer sets them correctly for the streamed body.
            // The other hop-by-hop headers describe the upstream
            // connection, not the client's (RFC 9110 §7.6.1): an upstream
            // that closes after every answer must not make the client close
            // its attested connection too.
            for (name, value) in &resp_headers {
                if matches!(
                    name.as_str(),
                    "content-length"
                        | "transfer-encoding"
                        | "connection"
                        | "keep-alive"
                        | "proxy-connection"
                        | "te"
                        | "trailer"
                        | "upgrade"
                ) {
                    continue;
                }
                response.headers_mut().insert(name, value.clone());
            }
            response
        }
        Err(e) => {
            info!("{method} {} → proxy error: {e}", uri.path());
            (StatusCode::BAD_GATEWAY, format!("proxy error: {e}")).into_response()
        }
    }
}
