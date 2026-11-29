//! The live Tor network, end to end. Ignored, and gated on `EIDOLA_TOR_LIVE=1`:
//!
//! ```sh
//! EIDOLA_TOR_LIVE=1 cargo test -p eidola-tor --test live -- --ignored --nocapture
//! ```
//!
//! From empty directories, a client bootstraps through the Turso directory
//! store, dials `check.torproject.org:443` through a `TorDialer`, runs TLS
//! over it with `tinfoil_verifier::pipe::TlsPipe` and the system's roots, and
//! is told it is using Tor. One dialer carries two streams, and two dialers exit
//! from different addresses. Then a new runtime and client on the same
//! directories (a restart) bootstraps from the cache and dials again.

use std::path::Path;
use std::time::{Duration, Instant};

use eidola_tor::{Tor, TorDialer, TorStatus};
use tinfoil_verifier::pipe::TlsPipe;
use tokio::io::{AsyncReadExt as _, AsyncWriteExt as _};

const HOST: &str = "check.torproject.org";

fn live() -> bool {
    std::env::var("EIDOLA_TOR_LIVE").as_deref() == Ok("1")
}

fn roots() -> rustls::RootCertStore {
    let mut roots = rustls::RootCertStore::empty();
    let native = rustls_native_certs::load_native_certs();
    let (added, _) = roots.add_parsable_certificates(native.certs);
    assert!(added > 0, "no system TLS roots: {:?}", native.errors);
    roots
}

/// Ask check.torproject.org over `dialer` whether we are using Tor; return
/// the exit address it saw.
async fn exit_ip(tls: &TlsPipe, dialer: &TorDialer) -> String {
    let mut stream = tls.connect(dialer, HOST, 443).await.expect("TLS over Tor");
    let request = format!(
        "GET /api/ip HTTP/1.0\r\nHost: {HOST}\r\nUser-Agent: eidola-tor-test\r\nAccept: application/json\r\n\r\n"
    );
    stream.write_all(request.as_bytes()).await.unwrap();
    stream.flush().await.unwrap();
    let mut response = Vec::new();
    // The server may close without a TLS close_notify: keep what arrived.
    let _ = tokio::time::timeout(Duration::from_secs(60), stream.read_to_end(&mut response)).await;
    let response = String::from_utf8_lossy(&response);
    let body = response
        .split_once("\r\n\r\n")
        .map(|(_, body)| body)
        .unwrap_or_else(|| panic!("no HTTP body in {response:?}"));
    let json: serde_json::Value =
        serde_json::from_str(body.trim()).unwrap_or_else(|e| panic!("{e}: {body:?}"));
    assert_eq!(json["IsTor"], serde_json::Value::Bool(true), "{json}");
    json["IP"].as_str().expect("an IP").to_owned()
}

/// Bootstrap a client on `state` and `cache` and dial through it; return the
/// bootstrap and first-stream times.
fn run_once(state: &Path, cache: &Path, check_isolation: bool) -> (Duration, Duration) {
    let rt = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
        .unwrap();
    let times = rt.block_on(async {
        let started = Instant::now();
        let tor = Tor::new(state, cache).unwrap();
        assert_eq!(*tor.status().borrow(), TorStatus::NotStarted);
        tor.bootstrap().await.expect("bootstrap");
        let bootstrapped = started.elapsed();
        // From a warm cache the directory is usable before any connection
        // to the network exists, and the status says so until one does.
        assert!(matches!(
            *tor.status().borrow(),
            TorStatus::Ready | TorStatus::Bootstrapping { .. }
        ));

        let tls = TlsPipe::new(roots());
        let a = tor.dialer();
        let started = Instant::now();
        let ip_a = exit_ip(&tls, &a).await;
        let first_stream = started.elapsed();
        assert_eq!(*tor.status().borrow(), TorStatus::Ready);

        if check_isolation {
            // One dialer carries a second stream. Arti may put it on another
            // circuit (any open circuit its isolation allows, an unused
            // preemptive one included), so its exit is not asserted.
            exit_ip(&tls, &a).await;
            // Another dialer never shares a circuit with the first. Exits
            // are chosen at random, so two isolated circuits can still meet
            // at one exit by chance; a shared circuit would meet every time.
            let mut distinct = false;
            for _ in 0..3 {
                let b = tor.dialer();
                if exit_ip(&tls, &b).await != ip_a {
                    distinct = true;
                    break;
                }
            }
            assert!(distinct, "two dialers kept exiting from {ip_a}");
        }
        (bootstrapped, first_stream)
    });
    // Shutting the runtime down ends Arti's tasks, and with them its hold on
    // the state and the directory cache: the next client starts as a fresh
    // process would.
    drop(rt);
    times
}

#[test]
#[ignore = "uses the live Tor network; run with EIDOLA_TOR_LIVE=1"]
fn bootstraps_dials_and_restarts_warm() {
    if !live() {
        eprintln!("skipped: set EIDOLA_TOR_LIVE=1 to run");
        return;
    }
    let dir = tempfile::tempdir().unwrap();
    let (state, cache) = (dir.path().join("state"), dir.path().join("cache"));

    let (cold, cold_stream) = run_once(&state, &cache, true);
    eprintln!("cold: bootstrap {cold:?}, first stream (dial + TLS + response) {cold_stream:?}");
    let (warm, warm_stream) = run_once(&state, &cache, false);
    eprintln!("warm: bootstrap {warm:?}, first stream (dial + TLS + response) {warm_stream:?}");
    assert!(cache.join("dir-store.db").exists());
}
