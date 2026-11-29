use thiserror::Error;

use crate::bundle::Platform;
use crate::measurement::MatchedMeasurement;

#[derive(Debug, Error)]
pub enum Error {
    #[cfg(not(target_family = "wasm"))]
    #[error("failed to fetch attestation document: {0}")]
    Fetch(#[from] reqwest::Error),

    #[error("invalid attestation document: {0}")]
    Bundle(String),

    #[error("invalid SEV-SNP report: {0}")]
    Report(String),

    /// The evidence came from a platform the caller pinned no measurement
    /// for. Raised before the evidence is authenticated: the document's
    /// author chooses the platform, so an unpinned platform is never a
    /// branch the verifier will take.
    #[error(
        "{platform} attestation refused: no {platform} measurement is pinned for this \
         endpoint (only pinned platforms are accepted; see docs/gaps.md § TDX acceptance)"
    )]
    PlatformNotPinned { platform: Platform },

    /// An allowed-measurement entry is malformed or unsafe.
    #[error("invalid allowed measurement: {0}")]
    InvalidPin(String),

    /// Intel TDX quote or collateral verification failed.
    #[error("TDX quote verification failed: {0}")]
    Quote(String),

    /// An authenticated TDX quote does not satisfy the pinned policy.
    #[error("TDX policy violation: {0}")]
    TdxPolicy(String),

    /// A platform endorsements release, or its Sigstore attestation, did
    /// not verify, or does not define what a pin asks of it.
    #[error("platform endorsements refused: {0}")]
    PlatformEndorsements(String),

    /// Device evidence does not satisfy the pinned entry's requirement.
    #[error("device evidence rejected: {0}")]
    DeviceEvidence(String),

    #[error("VCEK certificate chain verification failed: {0}")]
    CertChain(String),

    #[error("report signature verification failed: {0}")]
    Signature(String),

    #[error("attestation nonce mismatch: sent {sent}, enclave echoed {echoed}")]
    NonceMismatch { sent: String, echoed: String },

    #[error("report_data mismatch: expected {expected}, observed {observed}")]
    ReportDataMismatch { expected: String, observed: String },

    #[error("TCB policy violation: {0}")]
    TcbPolicy(String),

    #[error(
        "measurement mismatch: observed {observed} is not in the allowed list ({allowed_count} entries)"
    )]
    MeasurementMismatch {
        observed: MatchedMeasurement,
        allowed_count: usize,
    },

    #[error("TLS fingerprint mismatch: attested={attested}, peer={peer}")]
    FingerprintMismatch { attested: String, peer: String },

    #[error("certificate parse error: {0}")]
    CertParse(String),

    #[error("TLS configuration error: {0}")]
    Tls(String),

    /// The dialer could not open a stream (`pipe`): nothing was sent and
    /// nothing was attested. The dialer's own error is kept as the source, so
    /// a caller can read a dialer's typed reason out of it
    /// (`source.get_ref()` and a downcast to the dialer's error type).
    #[error("connection failed: dial {target}: {source}")]
    Dial {
        /// `host:port`, as dialed.
        target: String,
        #[source]
        source: std::io::Error,
    },

    /// The TLS handshake over a dialed stream failed (`pipe`): nothing was
    /// attested.
    #[error("connection failed: {0}")]
    Connect(String),

    /// Catch-all for failures that happen inside the per-handshake attesting
    /// connector layer: HTTP/1.1 framing errors, EOF, missing TLS info on the
    /// freshly-handshaken connection, JSON parse failures on the attestation
    /// document body, and similar.
    #[error("attestation connector error: {0}")]
    Connector(String),

    /// The inline attestation fetch did not complete within the configured
    /// per-handshake deadline. The TLS handshake itself succeeded, but either
    /// the upstream stalled before serving the well-known document or the
    /// HTTP response was being streamed unusually slowly.
    #[error("inline attestation fetch timed out after {seconds}s")]
    AttestationTimeout { seconds: u64 },
}
