//! The server must start with an HTTPS OTLP endpoint and no system trust store.
//!
//! Production runs `FROM scratch` — there is no CA bundle anywhere in the image
//! — and production points `OTEL_EXPORTER_OTLP_ENDPOINT` at an HTTPS
//! collector. Left to their default client, the OTLP exporters verify against
//! the platform store, cannot build a client over an empty one, and panic
//! inside `telemetry::init()` before configuration is even read.
//!
//! The image's missing store is reproduced on any host by pointing
//! `SSL_CERT_FILE`/`SSL_CERT_DIR` at nothing: when either is set,
//! `rustls-native-certs` loads only from them. (macOS's platform verifier does
//! not read them, so there the test passes without exercising the empty store.)

use std::process::Command;

#[test]
fn starts_with_an_https_otlp_endpoint_and_no_system_trust_store() {
    let dir = std::env::temp_dir().join(format!("eidola-otlp-startup-{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("create temp dir");
    let empty_bundle = dir.join("empty.pem");
    std::fs::write(&empty_bundle, b"").expect("write empty CA bundle");

    let output = Command::new(env!("CARGO_BIN_EXE_eidola-server-gateway"))
        .env_clear()
        .env("SSL_CERT_FILE", &empty_bundle)
        .env("SSL_CERT_DIR", &dir)
        // A closed local port: the exporters are built, and whatever they flush
        // on the way out is refused at once rather than leaving the machine.
        .env("OTEL_EXPORTER_OTLP_ENDPOINT", "https://127.0.0.1:9/otlp")
        .output()
        .expect("run eidola-server-gateway");
    let _ = std::fs::remove_dir_all(&dir);

    let stderr = String::from_utf8_lossy(&output.stderr);
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(
        !stderr.contains("panicked"),
        "telemetry init panicked without a system trust store:\n{stderr}"
    );
    // Telemetry came up, and startup went on to stop at the first missing
    // piece of configuration — the expected exit for an empty environment.
    assert!(
        stdout.contains("Configuration error") || stderr.contains("Configuration error"),
        "expected startup to reach configuration loading:\nstdout:\n{stdout}\nstderr:\n{stderr}"
    );
}

/// A failed start sends the log line saying why before the process exits.
#[test]
fn a_failed_start_is_exported() {
    use std::io::{Read as _, Write as _};

    let collector = std::net::TcpListener::bind("127.0.0.1:0").expect("bind a collector");
    let endpoint = format!("http://{}", collector.local_addr().unwrap());
    let (sent, received) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        for stream in collector.incoming() {
            let mut stream = stream.expect("accept");
            let sent = sent.clone();
            std::thread::spawn(move || {
                stream
                    .set_read_timeout(Some(std::time::Duration::from_millis(500)))
                    .unwrap();
                let mut request = Vec::new();
                let mut chunk = [0; 4096];
                while let Ok(n @ 1..) = stream.read(&mut chunk) {
                    request.extend_from_slice(&chunk[..n]);
                }
                let _ = stream.write_all(b"HTTP/1.1 200 OK\r\ncontent-length: 0\r\n\r\n");
                let _ = sent.send(request);
            });
        }
    });

    let output = Command::new(env!("CARGO_BIN_EXE_eidola-server-gateway"))
        .env_clear()
        .env("OTEL_EXPORTER_OTLP_ENDPOINT", endpoint)
        .env("OTEL_EXPORTER_OTLP_COMPRESSION", "none")
        .output()
        .expect("run eidola-server-gateway");
    assert!(!output.status.success());

    let mut exported = Vec::new();
    while let Ok(request) = received.recv_timeout(std::time::Duration::from_secs(2)) {
        exported.extend(request);
    }
    let reason = b"DATABASE_URL environment variable is required";
    assert!(
        exported
            .windows(reason.len())
            .any(|window| window == reason),
        "the reason for the failed start was not exported"
    );
}
