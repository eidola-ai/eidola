# tinfoil-verifier — Agent Development Guide

Pure-Rust enclave attestation verifier exposing `attesting_client()` (native `reqwest::Client`) and `pipe` (`AttestingPipe` over any `Dialer`, including `wasm32`). No network I/O at construction and no verified-fingerprint cache: every new TCP+TLS handshake re-attests independently before traffic flows.

## Transports & per-handshake flow

- **One check (`attest.rs`):** `AttestationCheck::attest_stream(io, peer_cert_der, now)` is shared by `attesting_client.rs` and `pipe.rs` (`now` passed in; no clock reads in core). ALPN pins HTTP/1.1; native/`TcpDialer` sockets set explicit TCP keepalive; TLS roots stay separate from hardware roots. `read_http1_response` uses overflow-safe remaining-room bounds and refuses trailing bytes/trailers. Core check, `pipe`, SEV-SNP/TDX appraisal, and `engine_pins` compile on `wasm32-unknown-unknown`.
- **Attested TLS (`tls.rs`):** Attested connections never use the process-default provider: TLS 1.3 only, secp384r1 only, and `WebPkiSupportedAlgorithms::mapping` (CertificateVerify) restricted to ECDSA-P384-SHA384, while `all` (chain) keeps RSA because the WebPKI issuer of enclave leaves signs with RSA. Never widen `mapping` to make a test pass; `tinfoil-shim-mock`'s leaf is P-384 like the real shim's. `TlsPipe` (unattested) uses the process default.
- **Strict v3 envelope (`bundle.rs`):** After TLS, send `GET /.well-known/tinfoil-attestation?nonce=<hex>` on the same connection. Reject unknown/duplicate JSON keys recursively, require canonical hex/base64 and v3 `collateral_format` (refuse v2/Sigstore collateral), with zero KDS/PCS/ATC network fallback.
- **Pin-driven acceptance (never document-driven):** Read platform from `cpu_evidence.format` and refuse immediately (`Error::PlatformNotPinned`) if `allowed_measurements` has no entry for it — before any platform parser runs. `validate_pins` compiles pins identically at author/build time.
- **Binding:** Hash exact base64-decoded `crypto_material` and `device_evidence`, verify `REPORT_DATA[0:32]`, and match `tls` SPKI SHA-256 to the leaf cert. Non-endorsement collateral is shape-checked only (carried `tinfoil-config` bytes, the measured form, if present, hash to `HOST_DATA`/`MRCONFIGID`).

## SEV-SNP, TDX & device appraisal

- **SEV-SNP (`sevsnp.rs`):** Exact 1184 B report with hygiene (v≥3, `DEBUG=0`, `MIGRATE_MA=0`, VCEK-signed, `MASK_CHIP_KEY=0`, no ID-block, VMPL 0). Read generation (`Genoa`/`Turin` only) from signed CPUID to fix ARK/ASK chain, TCB layout/FMC, hwID width, and TCB floors (never try chains blindly; overrides replace built-ins). Bind `reported_tcb` and `CHIP_ID` to VCEK extensions, verify direct v2 CRL offline (`thisUpdate <= now < nextUpdate`), and match **both** launch digest and `HOST_DATA` plus exact `guest_policy` (higher ABI min allowed).
- **TDX (`tdx.rs`):** IGVM only (v4 quotes; refuse RTMR1/2 and v5/TD 1.5). `authenticate` runs `dcap-qvl` (`default-features = false`; keep `std` off so `serde_json/preserve_order` stays off) against pinned `src/intel_sgx_root_ca.der`, exact-URL `intel-pcs/v1` raw signed bytes, and `thisUpdate <= now < nextUpdate` on both CRLs. **Any `dcap-qvl` bump must re-diff `dcap-qvl-webpki` against upstream `rustls-webpki`.** `appraise` checks `MRTD`+`MRCONFIGID`, zero `RTMR0–3`/`MROWNER*`/`MR_SERVICETD`, exact `TD_ATTRIBUTES` (no `DEBUG`, `SEPT_VE_DISABLE` set) and `XFAM`, `MR_SEAM`, TCB/eval floors, `UpToDate` statuses, non-empty `ppids`, and explicit `PckFlag` fields (no defaults).
- **Devices (`device.rs`):** After `REPORT_DATA` auth, `expected_gpus: Some(n)` requires exactly `n` nonce-matched `nvidia-gpu-evidence/v1` items (refusing other GPU formats; NVIDIA signatures not appraised).

## Engine pins, endorsements & security invariants

- **`engine_pins`:** Single strict typed parser of `releases/trust/engine-enclaves.json` shared by gateway build/runtime and app-core build.
- **`platform-endorsements` feature (build/measure time only):** Offline Sigstore verification of vendored `platform-vX.Y.Z` endorsements (`tinfoilsh/cvmimage`) into `TdxPolicy`. Enable only in `measure-enclave`, gateway `build.rs`, and tests — never link into runtime gateway or client binaries.
- **Threat model & redirects:** Nonce + quote authenticate long-lived TLS SPKI, not the live TLS session (no TLS exporter binding in v3; `docs/threat-model.md`, `docs/gaps.md`). `attesting_client()` sets `redirect::Policy::none()` (no same-origin exception) so requests, bodies, and headers never replay to another host/enclave.
