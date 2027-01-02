//! Integration tests for the local-inference domain: the added models
//! (detection, adding, the change gate, accept, verify, forget, delete),
//! model downloads (over a wiremock HTTP fixture), and — via the chat
//! harness — routing `<slug>@local` turns to a loopback engine with **no
//! credential spend, no ACT header, and no Wallet emissions**, recording the
//! accepted hash as the weights that answered. The engine itself is faked
//! through the `test_register_loaded_local_model` seam; the real
//! `llama-server` subprocess lifecycle is exercised manually / end-to-end (it
//! needs the binary and a multi-GB model, neither of which belongs in CI).

mod chat_harness;

use chat_harness::{ChatBehavior, MockConfig, with_account};
use eidola_app_core::changes::{Change, ChangeEvent};
use eidola_app_core::error::AppError;
use eidola_app_core::{
    AppCore, ChatStreamEvent, LoadRefusal, LocalModelFailure, LocalModelIntegrity,
    LocalModelSource, LocalModelSpec, LocalModelStatus,
};

fn run<F>(f: F)
where
    F: FnOnce() + Send + 'static,
{
    std::thread::spawn(f).join().unwrap();
}

/// Drain all currently-available bus messages (non-blocking).
fn drain(rx: &mut tokio::sync::broadcast::Receiver<ChangeEvent>) -> Vec<Change> {
    let mut out = Vec::new();
    loop {
        match rx.try_recv() {
            Ok(c) => out.push(c.change),
            Err(tokio::sync::broadcast::error::TryRecvError::Empty) => break,
            Err(tokio::sync::broadcast::error::TryRecvError::Closed) => break,
            Err(tokio::sync::broadcast::error::TryRecvError::Lagged(n)) => {
                panic!("test receiver lagged by {n}");
            }
        }
    }
    out
}

/// A bare core (no chat mock) with a plain HTTP client for download tests.
fn bare_core() -> (AppCore, tempfile::TempDir) {
    let _ = rustls::crypto::CryptoProvider::install_default(eidola_tls::provider());
    let dir = tempfile::tempdir().expect("tempdir");
    let config_dir = dir.path().to_path_buf();
    let data_dir = dir.path().join("data");
    let client = reqwest::Client::builder().build().expect("client");
    (
        AppCore::with_test_http_client(config_dir, data_dir, client).expect("open core"),
        dir,
    )
}

/// The smallest GGUF a reader accepts: the magic, version 3, no tensors and
/// no metadata — then `tail`, so two files can differ.
fn gguf(tail: &[u8]) -> Vec<u8> {
    let mut bytes = b"GGUF\x03\0\0\0".to_vec();
    bytes.extend_from_slice(&[0u8; 16]);
    bytes.extend_from_slice(tail);
    bytes
}

/// Write `name` into this profile's models directory and add it, as a file
/// found there is added. Returns its id.
fn store_model(core: &AppCore, models_dir: &std::path::Path, name: &str) -> String {
    std::fs::create_dir_all(models_dir).unwrap();
    std::fs::write(models_dir.join(name), gguf(name.as_bytes())).unwrap();
    core.runtime()
        .block_on(core.add_local_model(LocalModelSpec {
            source: LocalModelSource::Store,
            root: Some(models_dir.display().to_string()),
            locator: name.to_string(),
        }))
        .expect("add the store's file")
}

fn sha256_hex(bytes: &[u8]) -> String {
    use sha2::Digest;
    sha2::Sha256::digest(bytes)
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect()
}

/// Poll `local_models_state` until `pred` holds (or panic after ~10s).
fn wait_for_state(
    core: &AppCore,
    pred: impl Fn(&eidola_app_core::LocalModelsState) -> bool,
) -> eidola_app_core::LocalModelsState {
    for _ in 0..200 {
        let state = core
            .runtime()
            .block_on(core.local_models_state())
            .expect("state");
        if pred(&state) {
            return state;
        }
        std::thread::sleep(std::time::Duration::from_millis(50));
    }
    panic!("local_models_state never reached the expected condition");
}

// ===========================================================================
// Downloads
// ===========================================================================

/// A direct model link's query is its authorization — signed S3/CDN links
/// carry `?token=…` — so the request must go out with it. Only the *path*
/// decides what the file is called and which transfer it identifies, which is
/// why the query can be stripped for inspection and still ride along to the
/// fetch.
#[test]
fn a_signed_download_url_is_fetched_with_its_authorization() {
    run(|| {
        let (core, dir) = bare_core();
        let mock = core.runtime().block_on(async {
            let mock = wiremock::MockServer::start().await;
            // The object is served *only* to a request that presents the
            // token; anything else is the 403 a stripped signature earns.
            wiremock::Mock::given(wiremock::matchers::method("GET"))
                .and(wiremock::matchers::path("/models/signed-model.gguf"))
                .and(wiremock::matchers::query_param("token", "s3cret"))
                .respond_with(
                    wiremock::ResponseTemplate::new(200).set_body_bytes(vec![0x47u8; 2048]),
                )
                .mount(&mock)
                .await;
            wiremock::Mock::given(wiremock::matchers::method("GET"))
                .respond_with(wiremock::ResponseTemplate::new(403))
                .mount(&mock)
                .await;
            mock
        });

        let url = format!("{}/models/signed-model.gguf?token=s3cret", mock.uri());
        core.runtime()
            .block_on(core.download_local_model(url))
            .expect("download starts");

        let state = wait_for_state(&core, |s| {
            s.models
                .iter()
                .any(|m| m.slug == "signed-model" && m.status == LocalModelStatus::Available)
        });
        let model = state
            .models
            .iter()
            .find(|m| m.slug == "signed-model")
            .unwrap();
        assert_eq!(model.last_error, None, "the signed URL downloads");
        assert_eq!(model.size_bytes, Some(2048));
        // What the model's row records is provenance, not a credential: the
        // token is short-lived, says nothing about where the model came from,
        // and has no business on disk.
        assert_eq!(
            model.source_url.as_deref(),
            Some(format!("{}/models/signed-model.gguf", mock.uri()).as_str()),
            "the row records the URL without its query"
        );
        let written: Vec<String> = std::fs::read_dir(dir.path().join("data/models"))
            .unwrap()
            .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
            .collect();
        assert_eq!(
            written,
            ["signed-model.gguf"],
            "nothing but the model is written beside it"
        );
        // The Record shows the request as it was sent, query and all.
        let rows = recorded(&core);
        assert!(
            rows.iter()
                .any(|r| r.path == "/models/signed-model.gguf?token=s3cret"),
            "{rows:?}"
        );
    });
}

/// The Record's rows, newest first.
fn recorded(core: &AppCore) -> Vec<eidola_app_core::RequestInfo> {
    core.runtime()
        .block_on(core.list_requests(50, 0))
        .expect("the Record")
}

/// **A redirect's every hop is a row of its own.** A signed link that sends
/// the download on to a CDN is two requests, to two places: the Record shows
/// both, the redirect as the redirect it was.
#[test]
fn a_redirected_download_records_each_hop() {
    run(|| {
        // A client the facade follows redirects for, as every client the app
        // builds is: a raw reqwest client follows them out of its sight.
        let _ = rustls::crypto::CryptoProvider::install_default(eidola_tls::provider());
        let dir = tempfile::tempdir().expect("tempdir");
        let client = eidola_app_core::transport::Client::test_plain_over(std::sync::Arc::new(
            eidola_app_core::transport::TcpDialer,
        ));
        let core = AppCore::with_test_http_client(
            dir.path().to_path_buf(),
            dir.path().join("data"),
            client,
        )
        .expect("open core");
        let mock = core.runtime().block_on(async {
            let mock = wiremock::MockServer::start().await;
            wiremock::Mock::given(wiremock::matchers::method("GET"))
                .and(wiremock::matchers::path("/models/hop-model.gguf"))
                .respond_with(
                    wiremock::ResponseTemplate::new(302)
                        .insert_header("location", "/cdn/hop-model.gguf?sig=cdn-s3cret"),
                )
                .mount(&mock)
                .await;
            wiremock::Mock::given(wiremock::matchers::method("GET"))
                .and(wiremock::matchers::path("/cdn/hop-model.gguf"))
                .respond_with(
                    wiremock::ResponseTemplate::new(200).set_body_bytes(vec![0x47u8; 2048]),
                )
                .mount(&mock)
                .await;
            mock
        });

        let url = format!("{}/models/hop-model.gguf?token=s3cret", mock.uri());
        core.runtime()
            .block_on(core.download_local_model(url))
            .expect("download starts");
        wait_for_state(&core, |s| {
            s.models
                .iter()
                .any(|m| m.slug == "hop-model" && m.status == LocalModelStatus::Available)
        });

        let mut hops: Vec<(String, Option<i64>)> = recorded(&core)
            .into_iter()
            .map(|r| (r.path, r.response_status))
            .collect();
        hops.reverse();
        assert_eq!(
            hops,
            vec![
                ("/models/hop-model.gguf?token=s3cret".to_string(), Some(302)),
                ("/cdn/hop-model.gguf?sig=cdn-s3cret".to_string(), Some(200)),
            ]
        );
    });
}

/// A failure report may not carry the credential the URL carried.
///
/// `reqwest` attaches the request URL to every request-phase error and prints
/// it in `Display` ("error sending request for url (…)"), so formatting one
/// into a message copies whatever that URL holds — and a signed model link
/// holds an authorization token. The message becomes `last_error`, which is
/// rendered wherever a failed model row is shown; the URL kept for Retry is a
/// different field, is never displayed, and never reaches disk.
#[test]
fn a_failed_signed_download_keeps_its_token_out_of_the_error() {
    run(|| {
        let (core, dir) = bare_core();
        // A port with nothing listening: the send fails during connect, which
        // is exactly when reqwest has a URL to attach. Port 1 is privileged,
        // so no other test can be listening on it, as one could on a port
        // freed by a listener bound and dropped here.
        let url = "http://127.0.0.1:1/models/secret-model.gguf?token=s3cret".to_string();

        core.runtime()
            .block_on(core.download_local_model(url))
            .expect("download starts");

        let state = wait_for_state(&core, |s| {
            s.models
                .iter()
                .any(|m| m.slug == "secret-model" && m.last_error.is_some())
        });
        let model = state
            .models
            .iter()
            .find(|m| m.slug == "secret-model")
            .unwrap();
        let error = model.last_error.as_deref().unwrap();
        assert!(
            !error.contains("s3cret"),
            "a credential may not reach the error a person is shown: {error}"
        );
        assert!(
            error.contains("download failed") && error.contains("Connection refused"),
            "the cause a reader needs is still there: {error}"
        );
        // Retry still works: the URL the row remembers is the one that was
        // asked for, credential included. It is an argument, not a display —
        // no surface renders it, and nothing writes it down.
        assert!(
            model
                .source_url
                .as_deref()
                .is_some_and(|u| u.contains("token=s3cret")),
            "the retry URL keeps what a retry needs: {:?}",
            model.source_url
        );
        assert!(
            !dir.path()
                .join("data/models")
                .join("secret-model.gguf")
                .exists(),
            "a failed download leaves no file"
        );
        // The Record keeps the failure as it happened.
        let rows = recorded(&core);
        assert!(
            rows.iter().any(|r| r.error.is_some()),
            "the failed send is recorded: {rows:?}"
        );
    });
}

/// A server that answers with a `Content-Length` it never satisfies: headers,
/// a first chunk, then silence with the socket held open — the shape of a
/// transfer that dies mid-response. Returns its port.
fn stalling_download_server(rt: &tokio::runtime::Runtime) -> u16 {
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    let listener = rt
        .block_on(tokio::net::TcpListener::bind("127.0.0.1:0"))
        .unwrap();
    let port = listener.local_addr().unwrap().port();
    rt.spawn(async move {
        let mut held = Vec::new();
        while let Ok((mut sock, _)) = listener.accept().await {
            let mut buf = [0u8; 2048];
            let _ = sock.read(&mut buf).await;
            let _ = sock
                .write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 1048576\r\n\r\n")
                .await;
            let _ = sock.write_all(&[0x47u8; 1024]).await;
            let _ = sock.flush().await;
            // Held, and silent from here.
            held.push(sock);
        }
    });
    port
}

/// Cancel must reach a transfer that is blocked on the network.
///
/// The shared HTTP client sets no request timeout, so a server that stops
/// talking mid-response leaves the read pending indefinitely. A cancellation
/// that is only *checked between chunks* never runs: the partial file stays,
/// the entry stays in the download map, and every retry is refused as already
/// downloading — the transfer becomes unstoppable and unrepeatable at once.
#[test]
fn cancelling_a_stalled_download_interrupts_the_blocked_read() {
    run(|| {
        let (core, dir) = bare_core();
        let port = stalling_download_server(core.runtime());
        let url = format!("http://127.0.0.1:{port}/stalled.gguf");

        core.runtime()
            .block_on(core.download_local_model(url.clone()))
            .expect("download starts");
        // Bytes have arrived and the next read is blocked on a silent server.
        wait_for_state(&core, |s| {
            s.models.iter().any(|m| {
                m.slug == "stalled"
                    && matches!(m.status, LocalModelStatus::Downloading { received, .. }
                        if received > 0)
            })
        });

        core.runtime()
            .block_on(core.cancel_local_model_download("stalled@local".into()))
            .expect("cancel");

        // The transfer actually ends: no row, no partial file, and no
        // failure — a cancellation is not an error.
        wait_for_state(&core, |s| !s.models.iter().any(|m| m.slug == "stalled"));
        assert!(
            !dir.path().join("data/models/stalled.gguf.part").exists(),
            "the partial file is removed"
        );

        // And the slug is free again, so the user can try once more.
        core.runtime()
            .block_on(core.download_local_model(url))
            .expect("a cancelled download can be retried");
        core.runtime()
            .block_on(core.cancel_local_model_download("stalled@local".into()))
            .expect("cancel the retry too");
    });
}

#[test]
fn download_persists_model_and_emits() {
    run(|| {
        let (core, dir) = bare_core();
        let mut rx = core.subscribe_changes();

        let gguf_bytes = vec![0x47u8; 64 * 1024]; // arbitrary payload
        let mock = core.runtime().block_on(async {
            let mock = wiremock::MockServer::start().await;
            wiremock::Mock::given(wiremock::matchers::method("GET"))
                .and(wiremock::matchers::path("/repo/tiny-test-model.gguf"))
                .respond_with(
                    wiremock::ResponseTemplate::new(200).set_body_bytes(gguf_bytes.clone()),
                )
                .mount(&mock)
                .await;
            mock
        });

        let id = core
            .runtime()
            .block_on(
                core.download_local_model(format!("{}/repo/tiny-test-model.gguf", mock.uri())),
            )
            .expect("download starts");
        assert_eq!(id, "tiny-test-model@local");

        let state = wait_for_state(&core, |s| {
            s.models
                .iter()
                .any(|m| m.slug == "tiny-test-model" && m.status == LocalModelStatus::Available)
        });
        let model = state
            .models
            .iter()
            .find(|m| m.slug == "tiny-test-model")
            .unwrap();
        assert_eq!(model.id, "tiny-test-model@local");
        assert_eq!(model.size_bytes, Some(64 * 1024));
        assert_eq!(model.last_error, None);
        assert!(
            model
                .source_url
                .as_deref()
                .is_some_and(|u| u.ends_with("/repo/tiny-test-model.gguf")),
            "the row records the source URL: {:?}",
            model.source_url
        );
        // The finished download added its own row, hashed as it streamed.
        assert_eq!(
            model.sha256.as_deref(),
            Some(sha256_hex(&gguf_bytes).as_str())
        );
        assert_eq!(model.integrity, Some(LocalModelIntegrity::Intact));
        assert_eq!(model.origin, eidola_app_core::LocalModelOrigin::Managed);
        assert!(model.selectable(), "a finished download is selectable");

        // The file landed under <data_dir>/models, and no .part file remains.
        let models_dir = dir.path().join("data").join("models");
        assert!(models_dir.join("tiny-test-model.gguf").is_file());
        assert!(!models_dir.join("tiny-test-model.gguf.part").exists());

        // Start + completion each emitted LocalModels; nothing else moved. The
        // completion is announced after the row it announces is readable, so
        // wait for it rather than take what has arrived so far.
        let mut changes = drain(&mut rx);
        while changes
            .iter()
            .filter(|c| **c == Change::LocalModels)
            .count()
            < 2
        {
            let next = core.runtime().block_on(async {
                tokio::time::timeout(std::time::Duration::from_secs(10), rx.recv()).await
            });
            changes.push(
                next.expect("the completion is announced")
                    .expect("the bus is open")
                    .change,
            );
        }
        changes.extend(drain(&mut rx));
        assert!(
            changes
                .iter()
                .filter(|c| **c == Change::LocalModels)
                .count()
                >= 2,
            "got {changes:?}"
        );
        assert!(
            changes
                .iter()
                .all(|c| matches!(c, Change::LocalModels | Change::Record)),
            "downloads touch no other domain than the Record of their request: {changes:?}"
        );
    });
}

#[test]
fn failed_download_surfaces_error_and_cleans_up() {
    run(|| {
        let (core, dir) = bare_core();

        let mock = core.runtime().block_on(async {
            let mock = wiremock::MockServer::start().await;
            wiremock::Mock::given(wiremock::matchers::method("GET"))
                .respond_with(wiremock::ResponseTemplate::new(404))
                .mount(&mock)
                .await;
            mock
        });

        core.runtime()
            .block_on(core.download_local_model(format!("{}/gone.gguf", mock.uri())))
            .expect("download starts");

        let state = wait_for_state(&core, |s| {
            s.models
                .iter()
                .any(|m| m.slug == "gone" && m.last_error.is_some())
        });
        let model = state.models.iter().find(|m| m.slug == "gone").unwrap();
        assert!(
            model.last_error.as_deref().unwrap().contains("HTTP 404"),
            "got {:?}",
            model.last_error
        );

        let models_dir = dir.path().join("data").join("models");
        assert!(!models_dir.join("gone.gguf").exists());
        assert!(!models_dir.join("gone.gguf.part").exists());
    });
}

/// A failed download leaves a row standing for an error, not for a file:
/// the listing must keep it (the error is the point) while the *selectable*
/// surface must not offer an id whose only possible outcome is a load
/// failure. Its status is `Available` — the same status an added idle file
/// carries — so `on_disk` is what has to be read.
#[test]
fn a_failed_download_is_listed_but_never_selectable() {
    run(|| {
        let (core, _dir) = bare_core();

        let mock = core.runtime().block_on(async {
            let mock = wiremock::MockServer::start().await;
            wiremock::Mock::given(wiremock::matchers::method("GET"))
                .respond_with(wiremock::ResponseTemplate::new(500))
                .mount(&mock)
                .await;
            mock
        });

        core.runtime()
            .block_on(core.download_local_model(format!("{}/ghost.gguf", mock.uri())))
            .expect("download starts");

        let state = wait_for_state(&core, |s| {
            s.models
                .iter()
                .any(|m| m.slug == "ghost" && m.last_error.is_some())
        });
        let row = state.models.iter().find(|m| m.slug == "ghost").unwrap();
        assert!(!row.on_disk, "nothing was ever written for this row");
        assert_eq!(
            row.status,
            LocalModelStatus::Available,
            "status alone would read as a usable file"
        );

        let offered = core
            .runtime()
            .block_on(core.backend_models("local".into()))
            .expect("local backend lists");
        assert!(
            !offered.iter().any(|m| m.id == "ghost@local"),
            "a row with no file behind it must not be offered: {offered:?}"
        );
    });
}

/// The row a failed download leaves behind is the *only* thing that remembers
/// where it was fetching from, so it has to carry it: with no file and no URL
/// the surface showing it has nothing to offer but the error text. And
/// dismissing the report is its own verb — it forgets the failure, and the
/// synthesized row goes with it.
#[test]
fn a_failed_download_remembers_its_url_and_can_be_dismissed() {
    run(|| {
        let (core, _dir) = bare_core();

        let mock = core.runtime().block_on(async {
            let mock = wiremock::MockServer::start().await;
            wiremock::Mock::given(wiremock::matchers::method("GET"))
                .respond_with(wiremock::ResponseTemplate::new(500))
                .mount(&mock)
                .await;
            mock
        });
        let url = format!("{}/wisp.gguf", mock.uri());

        core.runtime()
            .block_on(core.download_local_model(url.clone()))
            .expect("download starts");

        let state = wait_for_state(&core, |s| {
            s.models
                .iter()
                .any(|m| m.slug == "wisp" && m.last_error.is_some())
        });
        let row = state.models.iter().find(|m| m.slug == "wisp").unwrap();
        assert!(!row.on_disk, "nothing was ever written for this row");
        assert_eq!(
            row.source_url.as_deref(),
            Some(url.as_str()),
            "the row must carry what a retry re-runs"
        );

        // Dismissing forgets the report; the row was only ever the report.
        core.runtime()
            .block_on(core.dismiss_local_model_failure("wisp@local".into()))
            .expect("dismiss");
        let state = wait_for_state(&core, |s| !s.models.iter().any(|m| m.slug == "wisp"));
        assert!(
            !state.models.iter().any(|m| m.slug == "wisp"),
            "the dismissed failure left a row behind: {:?}",
            state.models
        );

        // Idempotent: a second window dismissing the same report is not an
        // error.
        core.runtime()
            .block_on(core.dismiss_local_model_failure("wisp@local".into()))
            .expect("dismissing nothing is not a failure");
    });
}

#[test]
fn download_rejects_bad_urls_and_duplicates() {
    run(|| {
        let (core, dir) = bare_core();

        // Non-.gguf and non-http are typed LocalModel errors.
        for bad in ["https://example.com/model.bin", "not a url", ""] {
            let err = core
                .runtime()
                .block_on(core.download_local_model(bad.into()))
                .expect_err("must reject");
            assert!(matches!(err, AppError::LocalModel { .. }), "got {err:?}");
        }

        // A file already in the models directory refuses a download over it.
        let models_dir = dir.path().join("data").join("models");
        std::fs::create_dir_all(&models_dir).unwrap();
        std::fs::write(models_dir.join("dupe.gguf"), b"not added").unwrap();
        let err = core
            .runtime()
            .block_on(core.download_local_model("https://example.com/dupe.gguf".into()))
            .expect_err("must reject duplicate");
        assert!(
            err.to_string().contains("already in the models directory"),
            "got {err}"
        );
        // And an added model's slug refuses one too.
        store_model(&core, &models_dir, "kept.gguf");
        let err = core
            .runtime()
            .block_on(core.download_local_model("https://example.com/other/kept.gguf".into()))
            .expect_err("must reject an added slug");
        assert!(err.to_string().contains("already added"), "got {err}");
    });
}

// ===========================================================================
// Delete
// ===========================================================================

#[test]
fn delete_removes_files_and_emits() {
    run(|| {
        let (core, dir) = bare_core();
        let models_dir = dir.path().join("data").join("models");
        store_model(&core, &models_dir, "doomed.gguf");

        let state = core
            .runtime()
            .block_on(core.local_models_state())
            .expect("state");
        assert!(state.models.iter().any(|m| m.slug == "doomed"));

        let mut rx = core.subscribe_changes();
        core.runtime()
            .block_on(core.delete_local_model("doomed@local".into()))
            .expect("delete");

        assert!(!models_dir.join("doomed.gguf").exists());
        let state = core
            .runtime()
            .block_on(core.local_models_state())
            .expect("state");
        assert!(
            !state.models.iter().any(|m| m.slug == "doomed"),
            "the row went with the file"
        );
        let changes = drain(&mut rx);
        assert_eq!(changes, vec![Change::LocalModels, Change::Participants]);

        // Deleting a loaded model is refused.
        store_model(&core, &models_dir, "held.gguf");
        core.test_register_loaded_local_model("held", 1, chat_harness::ANY_WEIGHTS);
        let err = core
            .runtime()
            .block_on(core.delete_local_model("held".into()))
            .expect_err("refuse while loaded");
        assert!(err.to_string().contains("unload"), "got {err}");
    });
}

/// Two adds of one file running together leave one row, whether they name
/// it by the same spec or by two: the file is claimed before the rows are
/// read and held until the row is written.
#[test]
fn concurrent_adds_of_one_file_add_it_once() {
    run(|| {
        let (core, dir) = bare_core();
        let core = std::sync::Arc::new(core);
        let models_dir = dir.path().join("data").join("models");
        std::fs::create_dir_all(&models_dir).unwrap();
        // Large enough that each add is still hashing when the other starts.
        let mut weights = gguf(b"big");
        weights.resize(64 << 20, 0);
        std::fs::write(models_dir.join("big.gguf"), &weights).unwrap();
        let store = LocalModelSpec {
            source: LocalModelSource::Store,
            root: Some(models_dir.display().to_string()),
            locator: "big.gguf".into(),
        };
        let file = LocalModelSpec {
            source: LocalModelSource::File,
            root: None,
            locator: models_dir.join("big.gguf").display().to_string(),
        };

        for (first, second) in [(store.clone(), store.clone()), (store.clone(), file)] {
            let add = |spec: LocalModelSpec| {
                let adding = core.clone();
                core.runtime()
                    .spawn(async move { adding.add_local_model(spec).await })
            };
            let (a, b) = (add(first), add(second));
            let outcomes = core
                .runtime()
                .block_on(async { [a.await.expect("join"), b.await.expect("join")] });
            assert_eq!(
                outcomes.iter().filter(|o| o.is_ok()).count(),
                1,
                "one add wins: {outcomes:?}"
            );
            let added: Vec<String> = core
                .runtime()
                .block_on(core.local_models_state())
                .expect("state")
                .models
                .into_iter()
                .filter(|m| m.on_disk)
                .map(|m| m.id)
                .collect();
            assert_eq!(added.len(), 1, "one row for the file: {added:?}");
            let id = added[0].clone();
            core.runtime()
                .block_on(core.forget_local_model(id))
                .expect("forget");
        }
    });
}

fn store_spec(models_dir: &std::path::Path, locator: &str) -> LocalModelSpec {
    LocalModelSpec {
        source: LocalModelSource::Store,
        root: Some(models_dir.display().to_string()),
        locator: locator.into(),
    }
}

/// Delete removes nothing outside the store, however the store's paths have
/// been rearranged since the add: a directory that became a link out of it
/// refuses the delete, and a file that became a link is removed as the link,
/// never as what it leads to.
#[test]
#[cfg(unix)]
fn delete_never_follows_a_link_out_of_the_store() {
    run(|| {
        let (core, dir) = bare_core();
        let models_dir = dir.path().join("data").join("models");
        let outside = dir.path().join("outside");
        std::fs::create_dir_all(models_dir.join("pack")).unwrap();
        std::fs::create_dir_all(&outside).unwrap();
        std::fs::write(models_dir.join("pack/model.gguf"), gguf(b"packed")).unwrap();
        let id = core
            .runtime()
            .block_on(core.add_local_model(store_spec(&models_dir, "pack/model.gguf")))
            .expect("add");
        std::fs::rename(models_dir.join("pack"), outside.join("pack")).unwrap();
        std::os::unix::fs::symlink(outside.join("pack"), models_dir.join("pack")).unwrap();
        let err = core
            .runtime()
            .block_on(core.delete_local_model(id.clone()))
            .expect_err("the file is no longer the store's");
        assert!(err.to_string().contains("forget"), "got {err}");
        assert!(
            outside.join("pack/model.gguf").is_file(),
            "a file outside the store was removed"
        );
        assert!(local_ids(&core).contains(&id), "the row stays");

        std::fs::write(models_dir.join("m.gguf"), gguf(b"m")).unwrap();
        let id = core
            .runtime()
            .block_on(core.add_local_model(store_spec(&models_dir, "m.gguf")))
            .expect("add");
        std::fs::write(outside.join("victim.gguf"), gguf(b"victim")).unwrap();
        std::fs::remove_file(models_dir.join("m.gguf")).unwrap();
        std::os::unix::fs::symlink(outside.join("victim.gguf"), models_dir.join("m.gguf")).unwrap();
        core.runtime()
            .block_on(core.delete_local_model(id))
            .expect("a link in the store is the store's to remove");
        assert!(std::fs::symlink_metadata(models_dir.join("m.gguf")).is_err());
        assert!(outside.join("victim.gguf").is_file(), "its target stays");
    });
}

/// A file found in the store but reached through a link out of it is not
/// the store's: adding it as a managed model is refused, whether the link is
/// the file or a directory on the way to it.
#[test]
#[cfg(unix)]
fn a_store_path_that_leads_out_of_the_store_is_not_managed() {
    run(|| {
        let (core, dir) = bare_core();
        let models_dir = dir.path().join("data").join("models");
        let outside = dir.path().join("outside");
        std::fs::create_dir_all(&models_dir).unwrap();
        std::fs::create_dir_all(&outside).unwrap();
        std::fs::write(outside.join("real.gguf"), gguf(b"real")).unwrap();
        std::os::unix::fs::symlink(outside.join("real.gguf"), models_dir.join("link.gguf"))
            .unwrap();
        std::os::unix::fs::symlink(&outside, models_dir.join("dirlink")).unwrap();
        for locator in ["link.gguf", "dirlink/real.gguf"] {
            let err = core
                .runtime()
                .block_on(core.add_local_model(store_spec(&models_dir, locator)))
                .expect_err("not the store's file");
            assert!(err.to_string().contains("leads out"), "{locator}: {err}");
        }
        assert!(local_ids(&core).is_empty());
    });
}

/// A download writes its partial file as a new file, never through a link
/// that sits where it would go.
#[test]
#[cfg(unix)]
fn a_download_never_writes_through_a_link() {
    run(|| {
        let (core, dir) = bare_core();
        let models_dir = dir.path().join("data").join("models");
        let outside = dir.path().join("outside");
        std::fs::create_dir_all(&models_dir).unwrap();
        std::fs::create_dir_all(&outside).unwrap();
        std::fs::write(outside.join("victim"), b"victim").unwrap();
        std::os::unix::fs::symlink(outside.join("victim"), models_dir.join("tiny.gguf.part"))
            .unwrap();
        let body = gguf(b"downloaded");
        let mock = core.runtime().block_on(async {
            let mock = wiremock::MockServer::start().await;
            wiremock::Mock::given(wiremock::matchers::path("/tiny.gguf"))
                .respond_with(wiremock::ResponseTemplate::new(200).set_body_bytes(body.clone()))
                .mount(&mock)
                .await;
            mock
        });
        core.runtime()
            .block_on(core.download_local_model(format!("{}/tiny.gguf", mock.uri())))
            .expect("download starts");
        wait_for_state(&core, |s| {
            s.models
                .iter()
                .any(|m| m.slug == "tiny" && m.status == LocalModelStatus::Available)
        });
        assert_eq!(std::fs::read(outside.join("victim")).unwrap(), b"victim");
        assert_eq!(std::fs::read(models_dir.join("tiny.gguf")).unwrap(), body);
    });
}

/// A download holds the file it will become as an add holds its file: an add
/// of a file of that name in the store, meanwhile, is refused, and a file
/// that appeared there is left as it is rather than replaced.
#[test]
fn a_download_and_an_add_of_one_file_write_one_row() {
    run(|| {
        let (core, dir) = bare_core();
        let models_dir = dir.path().join("data").join("models");
        let mock = core.runtime().block_on(async {
            let mock = wiremock::MockServer::start().await;
            wiremock::Mock::given(wiremock::matchers::path("/tiny.gguf"))
                .respond_with(
                    wiremock::ResponseTemplate::new(200)
                        .set_body_bytes(gguf(b"downloaded"))
                        .set_delay(std::time::Duration::from_millis(1500)),
                )
                .mount(&mock)
                .await;
            mock
        });
        core.runtime()
            .block_on(core.download_local_model(format!("{}/tiny.gguf", mock.uri())))
            .expect("download starts");
        let mine = gguf(b"mine");
        std::fs::write(models_dir.join("tiny.gguf"), &mine).unwrap();
        let err = core
            .runtime()
            .block_on(core.add_local_model(store_spec(&models_dir, "tiny.gguf")))
            .expect_err("the download holds the file");
        assert!(err.to_string().contains("being added"), "got {err}");

        let state = wait_for_state(&core, |s| {
            s.models
                .iter()
                .any(|m| m.slug == "tiny" && m.last_error.is_some())
        });
        let failure = state.models.iter().find(|m| m.slug == "tiny").unwrap();
        assert!(
            failure
                .last_error
                .as_deref()
                .is_some_and(|e| e.contains("appeared")),
            "got {:?}",
            failure.last_error
        );
        assert_eq!(std::fs::read(models_dir.join("tiny.gguf")).unwrap(), mine);
        assert!(local_ids(&core).is_empty(), "no row");
    });
}

/// Deleting a downloaded split set with a part gone removes the parts still
/// there: a set that cannot load is still the store's to clear.
#[test]
fn delete_removes_the_surviving_parts_of_a_broken_split_set() {
    run(|| {
        let (core, dir) = bare_core();
        let models_dir = dir.path().join("data").join("models");
        let first = models_dir.join("big-00001-of-00003.gguf");
        let second = models_dir.join("big-00002-of-00003.gguf");
        let third = models_dir.join("big-00003-of-00003.gguf");
        std::fs::create_dir_all(&models_dir).unwrap();
        std::fs::write(&first, gguf(b"part one")).unwrap();
        std::fs::write(&second, b"part two").unwrap();
        std::fs::write(&third, b"part three").unwrap();
        core.runtime()
            .block_on(core.add_local_model(LocalModelSpec {
                source: LocalModelSource::Store,
                root: Some(models_dir.display().to_string()),
                locator: "big-00001-of-00003.gguf".into(),
            }))
            .expect("add the split set");
        std::fs::remove_file(&second).unwrap();
        assert_eq!(
            model_row(&core, "big").integrity,
            Some(LocalModelIntegrity::Missing)
        );

        core.runtime()
            .block_on(core.delete_local_model("big@local".into()))
            .expect("delete");
        assert!(!first.exists(), "the first part was removed");
        assert!(!third.exists(), "the last part was removed");
        assert!(
            !core
                .runtime()
                .block_on(core.local_models_state())
                .expect("state")
                .models
                .iter()
                .any(|m| m.slug == "big"),
            "the row went"
        );
    });
}

/// Detection accepts any case variant of `.gguf`, and the row keeps the
/// file's own name — on a case-sensitive filesystem a synthesized lowercase
/// `Mixed.gguf` would name nothing, and the model could be advertised but
/// never loaded or deleted.
#[test]
fn mixed_case_extension_adds_and_deletes() {
    run(|| {
        let (core, dir) = bare_core();
        let models_dir = dir.path().join("data").join("models");
        store_model(&core, &models_dir, "Mixed.GgUf");

        let state = core
            .runtime()
            .block_on(core.local_models_state())
            .expect("state");
        let model = state
            .models
            .iter()
            .find(|m| m.slug == "Mixed")
            .expect("a mixed-case file is added under its stripped slug");
        assert_eq!(model.id, "Mixed@local");
        assert_eq!(model.file_name, "Mixed.GgUf");

        core.runtime()
            .block_on(core.delete_local_model("Mixed@local".into()))
            .expect("delete resolves the actual file name");
        assert!(!models_dir.join("Mixed.GgUf").exists());
    });
}

// ===========================================================================
// Pinning + the on-demand load's eviction pass
// ===========================================================================

const GIB: u64 = 1 << 30;

#[test]
fn pin_state_round_trips_and_requires_a_loaded_engine() {
    run(|| {
        let (core, _dir) = bare_core();
        let models_dir = _dir.path().join("data").join("models");
        std::fs::create_dir_all(&models_dir).unwrap();
        store_model(&core, &models_dir, "tiny.gguf");
        core.test_register_loaded_local_model("tiny", 1, chat_harness::ANY_WEIGHTS);
        let mut rx = core.subscribe_changes();

        core.runtime()
            .block_on(core.set_local_model_pinned("tiny@local".into(), true))
            .expect("pin");
        assert_eq!(drain(&mut rx), vec![Change::LocalModels]);
        let state = core
            .runtime()
            .block_on(core.local_models_state())
            .expect("state");
        assert!(matches!(
            state.models[0].status,
            eidola_app_core::LocalModelStatus::Loaded { pinned: true, .. }
        ));

        core.runtime()
            .block_on(core.set_local_model_pinned("tiny@local".into(), false))
            .expect("unpin");
        let state = core
            .runtime()
            .block_on(core.local_models_state())
            .expect("state");
        assert!(matches!(
            state.models[0].status,
            eidola_app_core::LocalModelStatus::Loaded { pinned: false, .. }
        ));

        // Pinning an engine that isn't loaded is refused honestly.
        let err = core
            .runtime()
            .block_on(core.set_local_model_pinned("absent@local".into(), true))
            .expect_err("must refuse");
        assert!(err.to_string().contains("not loaded"), "got {err}");
    });
}

/// The on-demand load evicts LRU idle engines to make room — and never
/// touches pinned ones. The load itself is pointed at `/usr/bin/false`
/// (spawns, exits immediately) so the test exercises the eviction pass on
/// any machine without a real llama-server; the load's failure is expected
/// and honest.
#[test]
fn on_demand_load_evicts_lru_idle_but_not_pinned() {
    run(|| {
        let (core, _dir) = bare_core();
        let models_dir = _dir.path().join("data").join("models");
        std::fs::create_dir_all(&models_dir).unwrap();
        // A "5 GiB" model by declared footprint; the file itself is tiny,
        // so pin the budget + register fixtures with explicit footprints.
        store_model(&core, &models_dir, "wanted.gguf");
        // Added models, so the listing shows the fake engines'.
        store_model(&core, &models_dir, "pinned-old.gguf");
        store_model(&core, &models_dir, "idle-new.gguf");
        core.set_llama_server_path(Some("/usr/bin/false".into()))
            .unwrap();
        core.test_set_memory_budget(8 * GIB);
        // Loaded pool: an old pinned engine (4 GiB) + a newer idle one
        // (3 GiB). The new model (~1 GiB overhead + tiny file) needs the
        // idle engine's memory; the pinned one must survive despite being
        // the better LRU candidate.
        core.test_register_engine("pinned-old", 1, 4 * GIB, true, 100);
        core.test_register_engine("idle-new", 2, 3 * GIB, false, 900);

        let err = core
            .runtime()
            .block_on(core.load_local_model("wanted@local".into()))
            .expect_err("/usr/bin/false exits — the load fails after eviction");
        assert!(err.to_string().contains("exited during load"), "got {err}");
        assert!(
            matches!(
                err,
                AppError::LocalEngine {
                    failure: LocalModelFailure::EngineExitedLoading { .. }
                }
            ),
            "got {err:?}"
        );

        let state = core
            .runtime()
            .block_on(core.local_models_state())
            .expect("state");
        let status_of = |slug: &str| {
            state
                .models
                .iter()
                .find(|m| m.slug == slug)
                .map(|m| m.status.clone())
        };
        // The idle engine was LRU-evicted (back to Available); the pinned
        // one survived despite being older.
        assert!(
            matches!(
                status_of("idle-new"),
                Some(eidola_app_core::LocalModelStatus::Available)
            ),
            "the idle engine must have been LRU-evicted: {state:?}"
        );
        assert!(
            matches!(
                status_of("pinned-old"),
                Some(eidola_app_core::LocalModelStatus::Loaded { pinned: true, .. })
            ),
            "the pinned engine must survive eviction: {state:?}"
        );
    });
}

/// When even evicting every idle engine can't make room, the load is
/// refused *without unloading anything* — a pointless eviction would
/// punish the user twice.
#[test]
fn on_demand_load_refuses_without_evicting_when_pins_hold_the_memory() {
    run(|| {
        let (core, _dir) = bare_core();
        let models_dir = _dir.path().join("data").join("models");
        std::fs::create_dir_all(&models_dir).unwrap();
        store_model(&core, &models_dir, "wanted.gguf");
        store_model(&core, &models_dir, "idle-small.gguf");
        core.set_llama_server_path(Some("/usr/bin/false".into()))
            .unwrap();
        core.test_set_memory_budget(8 * GIB);
        // 7.5 GiB pinned + idle 0.2 GiB: evicting the idle engine still
        // can't fit the ~1 GiB requirement.
        core.test_register_engine("pinned-big", 1, 7 * GIB + GIB / 2, true, 100);
        core.test_register_engine("idle-small", 2, GIB / 5, false, 900);

        let err = core
            .runtime()
            .block_on(core.load_local_model("wanted@local".into()))
            .expect_err("must refuse");
        assert!(err.to_string().contains("pinned or in-use"), "got {err}");
        assert!(
            matches!(
                err,
                AppError::LocalEngine {
                    failure: LocalModelFailure::EngineLoadRefused {
                        refusal: LoadRefusal::NoRoom { .. },
                        ..
                    }
                }
            ),
            "got {err:?}"
        );
        // Nothing was unloaded: the idle engine still serves.
        let state = core
            .runtime()
            .block_on(core.local_models_state())
            .expect("state");
        assert!(
            state.models.iter().any(|m| m.slug == "idle-small"
                && matches!(m.status, eidola_app_core::LocalModelStatus::Loaded { .. })),
            "a refused load must not evict anyone: {state:?}"
        );
    });
}

// ===========================================================================
// Local chat turns — the credential-free path through run_turn
// ===========================================================================

#[test]
fn local_blocking_chat_has_no_spend_no_wallet_and_carries_the_engine_key() {
    run(|| {
        let (mock, core, _dir) = chat_harness::core_for(MockConfig::default());
        // NOTE: no `with_account` — local inference must work with zero
        // onboarding (no account, no balance, no credentials).
        let engine_key = chat_harness::local_engine(&core, "test-model", mock.port());
        let mut rx = core.subscribe_changes();

        let result = core
            .runtime()
            .block_on(core.chat("Hello local".into(), "test-model@local".into(), None))
            .expect("local chat succeeds");

        assert_eq!(result.content, "Hello from the mock.");
        assert_eq!(result.model, "test-model@local");
        assert_eq!(result.credits_charged, 0);

        // The upstream request carried the engine's own key and no spend,
        // and the refund endpoint was never consulted.
        assert_eq!(mock.chat_hits(), 1);
        assert_eq!(
            mock.chat_auth_values(),
            [Some(format!("Bearer {engine_key}"))]
        );
        assert_eq!(mock.chat_spends(), [None]);
        assert_eq!(mock.refund_hits(), 0);
        // The request body carried the local model id.
        assert_eq!(
            mock.chat_bodies()[0]["model"],
            serde_json::json!("test-model@local")
        );

        // Emissions: post's SpaceIndex + Space, then run_turn's Space +
        // Record. Never Wallet, never LocalModels.
        let changes = drain(&mut rx);
        assert!(changes.contains(&Change::SpaceIndex), "got {changes:?}");
        assert!(
            changes.contains(&Change::Space(result.space_id.clone())),
            "got {changes:?}"
        );
        assert!(changes.contains(&Change::Record), "got {changes:?}");
        assert!(
            !changes.iter().any(|c| matches!(c, Change::Wallet(_))),
            "local turns must not touch the wallet: {changes:?}"
        );

        // Persistence: the inference action records the local model id and
        // no consumed credits (None, not zero).
        let tree = core
            .runtime()
            .block_on(core.get_space_tree(result.space_id.clone()))
            .expect("tree");
        let inference = tree
            .iter()
            .find(|n| n.action_type == eidola_app_core::ActionType::Inference)
            .expect("inference node");
        assert_eq!(inference.model.as_deref(), Some("test-model@local"));
        assert_eq!(inference.credits_consumed, None);

        // The request row exists with no credential nonce (Record stays
        // honest about the free turn).
        let requests = core
            .runtime()
            .block_on(core.list_requests(10, 0))
            .expect("requests");
        assert_eq!(requests.len(), 1);
        assert_eq!(requests[0].response_status, Some(200));
    });
}

#[test]
fn local_streaming_chat_streams_and_persists_without_wallet() {
    run(|| {
        let (mock, core, _dir) = chat_harness::core_for(MockConfig {
            chat: ChatBehavior::OkStreaming,
            ..MockConfig::default()
        });
        let engine_key = chat_harness::local_engine(&core, "test-model", mock.port());
        let mut rx = core.subscribe_changes();

        let (tx, mut events_rx) = tokio::sync::mpsc::unbounded_channel::<ChatStreamEvent>();
        let result = core
            .runtime()
            .block_on(core.chat_stream("Stream local".into(), "test-model@local".into(), None, tx))
            .expect("local chat_stream succeeds");

        assert_eq!(result.content, "Hello from the stream.");
        assert_eq!(result.credits_charged, 0);

        let mut got_content_delta = false;
        while let Ok(ev) = events_rx.try_recv() {
            if matches!(ev, ChatStreamEvent::ContentDelta(_)) {
                got_content_delta = true;
            }
        }
        assert!(got_content_delta, "content deltas must be forwarded");

        assert_eq!(
            mock.chat_auth_values(),
            [Some(format!("Bearer {engine_key}"))]
        );
        assert_eq!(mock.refund_hits(), 0, "SSE recovery must not run locally");

        let changes = drain(&mut rx);
        assert!(changes.contains(&Change::Record), "got {changes:?}");
        assert!(
            !changes.iter().any(|c| matches!(c, Change::Wallet(_))),
            "local turns must not touch the wallet: {changes:?}"
        );
    });
}

#[test]
fn local_chat_with_missing_model_is_typed_error() {
    run(|| {
        let (_mock, core, _dir) = chat_harness::core_for(MockConfig::default());
        with_account(&core);

        // A request against an unloaded model *auto-loads* it; here no such
        // model was ever added, so the turn's gate refuses before anything.
        let err = core
            .runtime()
            .block_on(core.chat("Hi".into(), "never-loaded@local".into(), None))
            .expect_err("must fail");
        assert!(
            matches!(
                &err,
                AppError::LocalModelNotDownloaded { model } if model == "never-loaded@local"
            ),
            "got {err:?}"
        );

        // The post persisted before routing failed — the saved thought
        // survives (post-first contract), with no inference row.
        let spaces = core
            .runtime()
            .block_on(core.list_spaces(false))
            .expect("spaces");
        assert_eq!(spaces.len(), 1);
        let messages = core
            .runtime()
            .block_on(core.get_space_messages(spaces[0].id.clone()))
            .expect("messages");
        assert_eq!(messages.len(), 1);
        assert_eq!(messages[0].role, eidola_app_core::PostRole::User);
    });
}

/// Quit-time teardown must reach every **live** engine, including one the
/// model snapshot cannot see.
///
/// `local_models_state` is built from the added models' rows and consults the
/// engine map only to decorate a row it already has — so an engine whose row
/// is gone is absent from that snapshot while its subprocess is still
/// running. A teardown written as a loop over the snapshot would silently
/// leave it behind, which on macOS means orphaning it to launchd for good.
#[test]
fn shutdown_reaches_an_engine_the_model_scan_cannot_see() {
    run(|| {
        let (core, _dir) = bare_core();
        let models_dir = _dir.path().join("data").join("models");
        std::fs::create_dir_all(&models_dir).unwrap();
        // A loaded engine with no row behind it.
        core.test_register_engine("ghost", 1, GIB, false, 100);

        let state = core
            .runtime()
            .block_on(core.local_models_state())
            .expect("state");
        assert!(
            !state.models.iter().any(|m| m.slug == "ghost"),
            "precondition: the row-based snapshot cannot see this engine"
        );

        assert_eq!(
            core.shutdown_engines(),
            1,
            "the registry-based teardown signals it anyway"
        );
        assert_eq!(
            core.shutdown_engines(),
            0,
            "the registry is drained, so teardown is idempotent"
        );
    });
}

/// The read-only sibling of the test above, and the same defect class.
///
/// Any surface that *reports* running engines has the problem the teardown
/// had: `local_models_state` reads the rows, so an engine whose row is gone
/// reads as "nothing running" while the subprocess holds its memory.
/// `running_engines` is the registry read that answers honestly, and it
/// carries enough identity (`id`, `slug`, `port`) to name the engine even
/// though the display name went with the row.
#[test]
fn running_engines_reports_an_engine_the_model_scan_cannot_see() {
    run(|| {
        let (core, _dir) = bare_core();
        let models_dir = _dir.path().join("data").join("models");
        std::fs::create_dir_all(&models_dir).unwrap();
        core.test_register_engine("ghost", 4321, GIB, false, 100);

        let state = core
            .runtime()
            .block_on(core.local_models_state())
            .expect("state");
        assert!(
            !state.models.iter().any(|m| m.slug == "ghost"),
            "precondition: the row-based snapshot cannot see this engine"
        );

        let running = core.running_engines();
        assert_eq!(running.len(), 1, "the registry sees it");
        let engine = &running[0];
        assert_eq!(engine.id, "ghost@local", "the join key against the listing");
        assert_eq!(engine.slug, "ghost", "the name that survives the file");
        assert_eq!(engine.backend_id, "local");
        assert_eq!(engine.port, 4321);
        assert!(engine.ready);

        // And it is genuinely read-only: asking twice changes nothing, unlike
        // the draining teardown next door.
        assert_eq!(core.running_engines().len(), 1);
        assert_eq!(core.shutdown_engines(), 1);
        assert!(core.running_engines().is_empty(), "drained");
    });
}

/// The registry read is ordered, because the menu it feeds is re-read every
/// time the user opens it. A `HashMap`'s iteration order changes between
/// runs, which would reshuffle a readout that had not changed.
#[test]
fn running_engines_is_ordered_by_id() {
    run(|| {
        let (core, _dir) = bare_core();
        for slug in ["zeta", "alpha", "mid"] {
            core.test_register_engine(slug, 1, GIB, false, 100);
        }

        let ids: Vec<String> = core.running_engines().into_iter().map(|e| e.id).collect();
        assert_eq!(
            ids,
            vec!["alpha@local", "mid@local", "zeta@local"],
            "stable across runs"
        );
    });
}

/// The quit-time drain must stay **silent** on the invalidation bus.
///
/// Every other engine transition emits `Change::LocalModels` because
/// something is watching. Here nothing is: the process is exiting. Worse,
/// the GUI's app-lifetime bus bridge is a foreground task gpui keeps driving
/// through its bounded shutdown block — *after* `App::shutdown` sets
/// `quitting` — so a dispatch would reach `LocalModelsStore::refresh` →
/// `cx.spawn` → gpui's "Can't spawn on main thread after on_app_quit" panic,
/// turning a clean quit into a crash on exactly the machines that have an
/// engine loaded.
#[test]
fn the_shutdown_drain_emits_nothing() {
    run(|| {
        let (core, _dir) = bare_core();
        core.test_register_engine("loaded", 1, GIB, false, 100);
        let mut rx = core.subscribe_changes();

        assert_eq!(core.shutdown_engines(), 1, "an engine was signalled");
        assert!(
            drain(&mut rx).is_empty(),
            "the drain must not emit — nobody can render it, and the GUI \
             bridge would dispatch it into gpui's quitting state"
        );
    });
}

/// A load that arrives after the quit-time drain must not spawn.
///
/// `load_local_model` does real async work before it reserves — backend
/// lookup, port pick, `fs::metadata` — so a quit landing mid-load would
/// otherwise let the load resume *past* a drain that saw an empty registry,
/// reserve, and spawn a subprocess into a process about to `exit()`. The
/// shutdown latch is set inside the same lock the reservation takes, so the
/// refusal happens at the write point rather than on captured state.
#[test]
fn a_load_after_the_shutdown_drain_is_refused_and_spawns_nothing() {
    run(|| {
        let (core, _dir) = bare_core();
        let models_dir = _dir.path().join("data").join("models");
        std::fs::create_dir_all(&models_dir).unwrap();
        store_model(&core, &models_dir, "wanted.gguf");
        // `/usr/bin/false` exits immediately, so a load that *did* get past
        // the latch would fail with the engine's own message — which is what
        // distinguishes "refused before spawning" from "spawned and died".
        core.set_llama_server_path(Some("/usr/bin/false".into()))
            .unwrap();

        assert_eq!(core.shutdown_engines(), 0, "nothing is loaded yet");

        let err = core
            .runtime()
            .block_on(core.load_local_model("wanted@local".into()))
            .expect_err("a load after the drain must be refused");
        assert!(err.to_string().contains("shutting down"), "got {err}");

        // Nothing was reserved, so nothing is there to tear down or to
        // leave behind as a warming entry.
        assert_eq!(core.shutdown_engines(), 0);
        let state = core
            .runtime()
            .block_on(core.local_models_state())
            .expect("state");
        let wanted = state
            .models
            .iter()
            .find(|m| m.slug == "wanted")
            .expect("the model is still added");
        assert!(
            matches!(wanted.status, LocalModelStatus::Available),
            "no engine entry was created: {:?}",
            wanted.status
        );
    });
}

/// A fake `llama-server` that ignores its arguments and stays alive, so a
/// load stays in its warming loop for the duration of a test.
fn write_sleeping_engine(dir: &std::path::Path) -> String {
    let path = dir.join("fake-llama-server");
    std::fs::write(&path, b"#!/bin/sh\nexec sleep 30\n").unwrap();
    use std::os::unix::fs::PermissionsExt;
    std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o755)).unwrap();
    path.to_string_lossy().into_owned()
}

/// A GGUF header of a model with 32 layers that take 32 KiB a token between
/// them, trained for `trained` tokens; `state` recurrent layers more keep
/// 1 MiB each for a conversation.
fn gguf_of_a_model(trained: u32, state: u32) -> Vec<u8> {
    let mut out = b"GGUF\x03\0\0\0".to_vec();
    out.extend_from_slice(&0u64.to_le_bytes());
    let string = |out: &mut Vec<u8>, text: &str| {
        out.extend_from_slice(&(text.len() as u64).to_le_bytes());
        out.extend_from_slice(text.as_bytes());
    };
    let mut numbers = vec![
        ("toy.block_count", 32 + state),
        ("toy.context_length", trained),
        ("toy.embedding_length", 1024),
        ("toy.attention.head_count", 4),
    ];
    if state > 0 {
        numbers.push(("toy.ssm.state_size", 64));
        numbers.push(("toy.ssm.inner_size", 4096));
    }
    out.extend_from_slice(&(numbers.len() as u64 + 2).to_le_bytes());
    string(&mut out, "general.architecture");
    out.extend_from_slice(&8u32.to_le_bytes());
    string(&mut out, "toy");
    for (key, number) in numbers {
        string(&mut out, key);
        out.extend_from_slice(&4u32.to_le_bytes());
        out.extend_from_slice(&number.to_le_bytes());
    }
    // A layer without heads of keys and values is a recurrent one.
    string(&mut out, "toy.attention.head_count_kv");
    out.extend_from_slice(&9u32.to_le_bytes());
    out.extend_from_slice(&4u32.to_le_bytes());
    out.extend_from_slice(&u64::from(32 + state).to_le_bytes());
    for layer in 0..32 + state {
        out.extend_from_slice(&u32::from(layer < 32).to_le_bytes());
    }
    out
}

/// **An engine is started with the window its model and this machine have
/// room for**, is listed with it, and counts for the memory that takes.
#[test]
fn an_engine_is_started_with_the_window_that_fits() {
    use std::os::unix::fs::PermissionsExt;
    // 32 layers, a 256-wide key and value each, two bytes an element.
    const PER_TOKEN: u64 = 32 * 1024;
    let run_on = |machine: u64, trained: u32, state: u32, window: u32, slots: u64| {
        let (core, dir) = bare_core();
        let core = std::sync::Arc::new(core);
        let models = dir.path().join("models");
        std::fs::create_dir_all(&models).unwrap();
        let file = models.join("toy.gguf");
        std::fs::write(&file, gguf_of_a_model(trained, state)).unwrap();
        core.runtime()
            .block_on(core.add_local_model(LocalModelSpec {
                source: LocalModelSource::File,
                root: None,
                locator: file.display().to_string(),
            }))
            .expect("add");
        let args = dir.path().join("args");
        let engine = dir.path().join("fake-llama-server");
        let script = format!(
            "#!/bin/sh\nprintf '%s\\n' \"$@\" > '{0}.part'\nmv '{0}.part' '{0}'\nexec sleep 30\n",
            args.display()
        );
        std::fs::write(&engine, script).unwrap();
        std::fs::set_permissions(&engine, std::fs::Permissions::from_mode(0o755)).unwrap();
        core.set_llama_server_path(Some(engine.display().to_string()))
            .unwrap();
        core.test_set_machine_memory(machine);

        // What it counts for: a pool of nothing refuses it by its size.
        core.test_set_memory_budget(0);
        let refused = core
            .runtime()
            .block_on(core.load_local_model("toy@local".into()))
            .expect_err("no room");
        let AppError::LocalEngine {
            failure:
                LocalModelFailure::EngineLoadRefused {
                    refusal: LoadRefusal::TooLarge { needed, .. },
                    ..
                },
        } = refused
        else {
            panic!("got {refused:?}");
        };
        let size = std::fs::metadata(&file).unwrap().len();
        // Two copies for each request of a turn at its longest.
        let checkpoints = 2 * eidola_app_core::MAX_TURN_ROUNDS as u64;
        let states = u64::from(state) * (checkpoints + 1) * (1 << 20);
        // The window, half a gibibyte and 2 KiB a token to compute in, each
        // slot's state with its copies, and one conversation that fills the
        // window set aside with its own.
        let held = size + GIB / 2 + u64::from(window) * (PER_TOKEN + 2048) + slots * states;
        let saved = u64::from(window) * PER_TOKEN + states;
        assert_eq!(needed, held + saved);

        core.test_set_memory_budget(64 * GIB);
        let load = core.runtime().spawn({
            let core = core.clone();
            async move { core.load_local_model("toy@local".into()).await }
        });
        for _ in 0..200 {
            if args.exists() {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(50));
        }
        let running = core.running_engines();
        assert_eq!(running.len(), 1);
        assert_eq!(running[0].context_tokens, window);
        let args = std::fs::read_to_string(&args).expect("the engine started");
        let args: Vec<&str> = args.lines().collect();
        let after = |name: &str| {
            let at = args.iter().position(|a| *a == name).expect(name);
            args[at + 1].to_string()
        };
        assert_eq!(after("-c"), window.to_string());
        assert_eq!(after("--parallel"), slots.to_string());
        assert!(args.contains(&"--kv-unified"), "{args:?}");
        assert_eq!(after("--ctx-checkpoints"), checkpoints.to_string());
        assert_eq!(after("--cache-ram"), (saved >> 20).to_string());
        core.shutdown_engines();
        let _ = core.runtime().block_on(load);
    };
    run(move || {
        run_on(8 * GIB, 131_072, 0, 8_192, 4);
        run_on(32 * GIB, 131_072, 0, 45_056, 4);
        run_on(128 * GIB, 131_072, 0, 131_072, 4);
        run_on(128 * GIB, 4_096, 0, 4_096, 4);
        // 64 MiB of state, and so 1,088 MiB a slot of at most 3 GiB.
        run_on(32 * GIB, 131_072, 64, 45_056, 2);
    });
}

/// The supervisor's own shutdown arm must be silent during a quit, exactly
/// like the drain that signalled it.
///
/// Silencing `shutdown_all_engines` alone left this second emitter wide open:
/// the drain only *signals*, and the supervisor emits right after killing its
/// child — into the same window that panics. The GUI's bus bridge is a
/// foreground task gpui keeps driving through its bounded shutdown block
/// *after* `App::shutdown` sets `quitting`, so that dispatch reaches
/// `cx.spawn` → "Can't spawn on main thread after on_app_quit".
#[test]
fn the_supervisors_shutdown_arm_emits_nothing() {
    run(|| {
        let (core, _dir) = bare_core();
        let core = std::sync::Arc::new(core);
        let models_dir = _dir.path().join("data").join("models");
        std::fs::create_dir_all(&models_dir).unwrap();
        store_model(&core, &models_dir, "sleeper.gguf");
        core.set_llama_server_path(Some(write_sleeping_engine(_dir.path())))
            .unwrap();

        let handle = core.runtime().spawn({
            let core = core.clone();
            async move { core.load_local_model("sleeper@local".into()).await }
        });
        // Loading becomes visible at reservation, before the load emits
        // LocalModels. The supervisor reaches spawn only after that emit.
        wait_for_state(&core, |s| {
            core.test_engine_spawn_count() == 1
                && s.models
                    .iter()
                    .any(|m| m.slug == "sleeper" && matches!(m.status, LocalModelStatus::Loading))
        });
        let mut rx = core.subscribe_changes();
        assert_eq!(
            core.shutdown_engines(),
            1,
            "the warming engine is signalled"
        );

        // Let the supervisor run its shutdown arm to completion.
        let outcome = core
            .runtime()
            .block_on(async {
                tokio::time::timeout(std::time::Duration::from_secs(5), handle).await
            })
            .expect("the supervisor must finish promptly")
            .expect("join");
        assert!(outcome.is_err(), "a cancelled load reports failure");

        assert!(
            drain(&mut rx).is_empty(),
            "no path in the supervisor may emit once the shutdown latch is set"
        );
    });
}

/// A warming engine's in-flight `/health` probe must not swallow the
/// shutdown signal.
///
/// The probe used to be awaited *outside* the supervisor's `select!`, so the
/// oneshot was simply not polled for its duration — and warming is exactly
/// when `/health` can hang rather than refuse (the socket is accepted while a
/// multi-gigabyte model loads, and this client sets no request timeout). A
/// quit landing in that window sent its signal into a receiver nobody was
/// watching, the drain's grace expired, `exit()` followed, and the child
/// outlived the process.
///
/// The hang is reproduced deterministically by pointing the injected HTTP
/// client at a proxy that accepts connections and never answers.
/// A core whose HTTP client is pointed at a proxy that accepts connections
/// and never answers, with a sleeping fake engine already configured: every
/// `/health` probe hangs for as long as the test cares to watch.
///
/// The returned runtime owns the proxy and must outlive the core. The
/// receiver reports when a probe has actually reached this proxy.
fn core_with_a_hanging_health_endpoint(
    dir: &std::path::Path,
) -> (
    std::sync::Arc<AppCore>,
    tokio::runtime::Runtime,
    std::sync::mpsc::Receiver<()>,
) {
    let _ = rustls::crypto::CryptoProvider::install_default(eidola_tls::provider());

    // A listener that accepts and never responds. Sockets are held so the
    // connection stays open rather than being closed under the client.
    let rt = tokio::runtime::Runtime::new().unwrap();
    let listener = rt
        .block_on(tokio::net::TcpListener::bind("127.0.0.1:0"))
        .unwrap();
    let proxy_port = listener.local_addr().unwrap().port();
    let (accepted, probes) = std::sync::mpsc::channel();
    rt.spawn(async move {
        let mut held = Vec::new();
        while let Ok((sock, _)) = listener.accept().await {
            held.push(sock);
            let _ = accepted.send(());
        }
    });

    let client = reqwest::Client::builder()
        .proxy(reqwest::Proxy::http(format!("http://127.0.0.1:{proxy_port}")).unwrap())
        .build()
        .expect("client");
    let core =
        AppCore::with_test_http_client(dir.to_path_buf(), dir.join("data"), client).expect("core");

    let models_dir = dir.join("data").join("models");
    std::fs::create_dir_all(&models_dir).unwrap();
    store_model(&core, &models_dir, "sleeper.gguf");
    core.set_llama_server_path(Some(write_sleeping_engine(dir)))
        .unwrap();
    (std::sync::Arc::new(core), rt, probes)
}

#[test]
fn a_hanging_health_probe_does_not_swallow_the_shutdown_signal() {
    run(|| {
        let dir = tempfile::tempdir().expect("tempdir");
        let (core, rt, probes) = core_with_a_hanging_health_endpoint(dir.path());

        let handle = core.runtime().spawn({
            let core = core.clone();
            async move { core.load_local_model("sleeper@local".into()).await }
        });
        probes
            .recv_timeout(std::time::Duration::from_secs(10))
            .expect("the supervisor must be inside the hanging probe before shutdown");

        assert_eq!(core.shutdown_engines(), 1);
        let outcome = core
            .runtime()
            .block_on(async {
                tokio::time::timeout(std::time::Duration::from_secs(5), handle).await
            })
            .expect("the signal must be observed even mid-probe")
            .expect("join");
        assert!(outcome.is_err(), "a cancelled load reports failure");

        drop(core);
        rt.shutdown_background();
    });
}

/// The five-minute readiness budget must bind **each probe**, not merely the
/// gaps between them.
///
/// A `/health` endpoint that accepts the request and never answers is exactly
/// what a warming engine can look like (the socket is accepted while a
/// multi-gigabyte model loads, and this client sets no request timeout). With
/// the deadline checked only at the top of the loop, such a probe left the
/// supervisor waiting on the shutdown signal alone: the documented budget
/// never expired, the load never failed, and every caller joining the warming
/// engine waited for a load that would never end.
#[test]
fn a_hanging_health_probe_still_hits_the_readiness_deadline() {
    run(|| {
        let dir = tempfile::tempdir().expect("tempdir");
        let (core, rt, _probes) = core_with_a_hanging_health_endpoint(dir.path());
        core.test_set_engine_ready_timeout(std::time::Duration::from_millis(1500));

        let handle = core.runtime().spawn({
            let core = core.clone();
            async move { core.load_local_model("sleeper@local".into()).await }
        });
        let err = core
            .runtime()
            .block_on(async {
                tokio::time::timeout(std::time::Duration::from_secs(20), handle).await
            })
            .expect("the readiness deadline must fire even inside a probe")
            .expect("join")
            .expect_err("a load that never became ready must fail");
        assert!(
            err.to_string().contains("did not become ready within 1s"),
            "got {err}"
        );
        assert!(
            core.running_engines().is_empty(),
            "the timed-out load leaves no entry behind"
        );

        drop(core);
        rt.shutdown_background();
    });
}

/// A retirement must bind a load that is already in flight.
///
/// `load_local_model` reads its backend's configuration and then awaits —
/// model-file lookup, engine resolution, port pick, `fs::metadata` — before it
/// reserves. A retirement landing in that window sweeps an engine map the load
/// has not written to yet, so sweeping alone guarantees nothing: the load
/// resumes, registers, and later turns lease an engine spawned from the
/// configuration that was just retired. The load therefore carries the epoch
/// it read its configuration under and the reservation validates it, under the
/// same lock the sweep takes.
///
/// Driven here through disabling the `local` singleton.
#[test]
fn a_load_in_flight_when_its_backend_is_retired_registers_nothing() {
    run(|| {
        let (core, dir) = bare_core();
        let core = std::sync::Arc::new(core);
        let models_dir = dir.path().join("data").join("models");
        std::fs::create_dir_all(&models_dir).unwrap();
        store_model(&core, &models_dir, "sleeper.gguf");
        // A fake engine that stays alive keeps a registration visible: an
        // engine that exited would tidy itself away and hide the defect.
        core.set_llama_server_path(Some(write_sleeping_engine(dir.path())))
            .unwrap();
        core.test_set_engine_ready_timeout(std::time::Duration::from_millis(1500));
        // Widen the window the retirement has to race; the race itself is
        // real, this only makes it reachable on purpose. Wide enough that a
        // load first run late on a loaded machine has reached the pause by
        // the time the retirement lands, and is still in it.
        core.test_pause_at_load_checkpoints(std::time::Duration::from_secs(3));

        let handle = core.runtime().spawn({
            let core = core.clone();
            async move { core.load_local_model("sleeper@local".into()).await }
        });
        // The load has read its configuration and is inside the pause.
        std::thread::sleep(std::time::Duration::from_secs(1));
        core.runtime()
            .block_on(core.set_backend_enabled("local".into(), false))
            .expect("disable");

        // From the moment the retirement returns, no engine for that backend
        // may ever appear — including one reserved by a load that read the
        // old configuration.
        for _ in 0..50 {
            let running = core.running_engines();
            assert!(
                running.is_empty(),
                "a retired backend must never acquire an engine: {running:?}"
            );
            std::thread::sleep(std::time::Duration::from_millis(50));
        }

        let outcome = core
            .runtime()
            .block_on(async {
                tokio::time::timeout(std::time::Duration::from_secs(5), handle).await
            })
            .expect("the load must settle")
            .expect("join");
        let err = outcome.expect_err("the load must be refused, not silently registered");
        assert!(err.to_string().contains("changed while"), "got {err}");
    });
}

/// A retired backend may not **start** a process.
///
/// The epoch closes the window before a load reserves; this is the window
/// after it. A retirement that lands there removes the entry and signals the
/// supervisor, but the supervisor had already been handed its command — so it
/// spawned the child first and only noticed the signal on the next poll,
/// which is a `llama-server` executed from a configuration that no longer
/// exists. Killing it a moment later is not the same as never starting it: a
/// model is mmapped and gigabytes are touched on the way up, and on a
/// repointed backend the binary itself may be one the user just replaced.
///
/// The witness is a spawn count, because a child killed microseconds after
/// `fork` leaves nothing outside the parent to observe — not even a file it
/// had time to touch (measured: the kill wins that race nearly every time,
/// which bounds the harm but does not remove it).
#[test]
fn a_retired_backend_never_starts_a_process() {
    run(|| {
        let (core, dir) = bare_core();
        let core = std::sync::Arc::new(core);
        let models_dir = dir.path().join("data").join("models");
        std::fs::create_dir_all(&models_dir).unwrap();
        store_model(&core, &models_dir, "sleeper.gguf");
        core.set_llama_server_path(Some(write_sleeping_engine(dir.path())))
            .unwrap();
        core.test_set_engine_ready_timeout(std::time::Duration::from_millis(1500));
        // Widen both hand-off points so the retirement can be aimed at the
        // second one; the race is real, this only makes it reachable.
        core.test_pause_at_load_checkpoints(std::time::Duration::from_millis(600));

        let handle = core.runtime().spawn({
            let core = core.clone();
            async move { core.load_local_model("sleeper@local".into()).await }
        });

        // Wait for the reservation itself to appear: past the epoch check,
        // before the spawn. That is the window under test, and waiting for
        // the entry is what puts the retirement inside it rather than before.
        let mut reserved = false;
        for _ in 0..100 {
            if !core.running_engines().is_empty() {
                reserved = true;
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(20));
        }
        assert!(reserved, "the load must reach its reservation");
        assert_eq!(
            core.test_engine_spawn_count(),
            0,
            "precondition: the reservation exists but no process has started"
        );

        core.runtime()
            .block_on(core.set_backend_enabled("local".into(), false))
            .expect("disable");

        let outcome = core
            .runtime()
            .block_on(async {
                tokio::time::timeout(std::time::Duration::from_secs(5), handle).await
            })
            .expect("the load must settle")
            .expect("join");
        let err = outcome.expect_err("a retired load cannot succeed");
        assert!(
            err.to_string().contains("before the engine started"),
            "got {err}"
        );
        assert_eq!(
            core.test_engine_spawn_count(),
            0,
            "a retired backend must never start a `llama-server`"
        );
        assert!(core.running_engines().is_empty());
    });
}

/// A load's engine is registered under the hash its gate passed, and nothing
/// may move the model's file state in between: a change found while a load
/// is between its gate and its reservation is recorded after the
/// reservation, and retires it. Otherwise the load registers an engine named
/// for the accepted hash that starts from bytes the reader never accepted.
#[test]
fn a_change_found_while_a_load_is_in_flight_retires_that_load() {
    run(|| {
        let (core, dir) = bare_core();
        let core = std::sync::Arc::new(core);
        let models_dir = dir.path().join("data").join("models");
        let id = store_model(&core, &models_dir, "sleeper.gguf");
        core.set_llama_server_path(Some(write_sleeping_engine(dir.path())))
            .unwrap();
        core.test_set_engine_ready_timeout(std::time::Duration::from_millis(1500));
        core.test_pause_at_load_checkpoints(std::time::Duration::from_millis(800));

        let handle = core.runtime().spawn({
            let core = core.clone();
            let id = id.clone();
            async move { core.load_local_model(id).await }
        });
        // The load has passed its gate and is inside the pause.
        std::thread::sleep(std::time::Duration::from_millis(200));
        std::fs::write(models_dir.join("sleeper.gguf"), gguf(b"other weights")).unwrap();
        let err = core
            .runtime()
            .block_on(core.verify_local_model(id))
            .expect_err("the bytes changed");
        assert!(
            matches!(err, AppError::LocalModelChanged { .. }),
            "got {err:?}"
        );

        // From the moment the change is recorded, nothing serves the model.
        for _ in 0..50 {
            let running = core.running_engines();
            assert!(
                running.is_empty(),
                "a changed model must not acquire an engine: {running:?}"
            );
            std::thread::sleep(std::time::Duration::from_millis(20));
        }
        let outcome = core
            .runtime()
            .block_on(async {
                tokio::time::timeout(std::time::Duration::from_secs(5), handle).await
            })
            .expect("the load must settle")
            .expect("join");
        outcome.expect_err("the load must be refused, not registered");
        assert_eq!(core.test_engine_spawn_count(), 0, "no engine started");
    });
}

/// Accepting a change retires whatever engine serves the model: the accepted
/// hash moved, and an engine answers to the hash it was loaded under.
#[test]
fn accepting_a_change_retires_the_engine_serving_the_model() {
    run(|| {
        let (core, dir) = detecting_core();
        let models_dir = dir.path().join("data/models");
        let id = store_model(&core, &models_dir, "m.gguf");
        std::fs::write(models_dir.join("m.gguf"), gguf(b"replaced")).unwrap();
        let _ = core.runtime().block_on(core.verify_local_model(id.clone()));
        // An engine under the old hash, however it came to be registered.
        core.test_register_loaded_local_model("m", 1, chat_harness::ANY_WEIGHTS);
        core.runtime()
            .block_on(core.accept_local_model_change(id))
            .expect("accept");
        assert!(core.running_engines().is_empty(), "the engine was retired");
    });
}

// ===========================================================================
// Added models: detection, adding, the change gate
// ===========================================================================

/// A bare core whose detection sees `home` and nothing of this machine.
fn detecting_core() -> (AppCore, tempfile::TempDir) {
    let (core, dir) = bare_core();
    let home = dir.path().join("home");
    std::fs::create_dir_all(&home).unwrap();
    core.test_set_detection_home(home);
    (core, dir)
}

/// An Ollama tag in `root` naming a blob of `weights`: the manifest, and the
/// blob named by its hash. Re-run with other weights to move the tag.
fn ollama_tag(root: &std::path::Path, model: &str, tag: &str, weights: &[u8]) {
    let digest = sha256_hex(weights);
    let blobs = root.join("blobs");
    std::fs::create_dir_all(&blobs).unwrap();
    std::fs::write(blobs.join(format!("sha256-{digest}")), weights).unwrap();
    let manifest = root
        .join("manifests/registry.ollama.ai/library")
        .join(model);
    std::fs::create_dir_all(&manifest).unwrap();
    std::fs::write(
        manifest.join(tag),
        serde_json::json!({
            "layers": [{
                "mediaType": "application/vnd.ollama.image.model",
                "digest": format!("sha256:{digest}"),
            }],
        })
        .to_string(),
    )
    .unwrap();
}

fn local_ids(core: &AppCore) -> Vec<String> {
    core.runtime()
        .block_on(core.backend_models("local".into()))
        .expect("local models")
        .into_iter()
        .map(|m| m.id)
        .collect()
}

fn model_row(core: &AppCore, slug: &str) -> eidola_app_core::LocalModelInfo {
    core.runtime()
        .block_on(core.local_models_state())
        .expect("state")
        .models
        .into_iter()
        .find(|m| m.slug == slug)
        .unwrap_or_else(|| panic!("no row for {slug}"))
}

/// **Selectable = added.** A GGUF file in this profile's own models
/// directory, or in Ollama's, is *detected* — listed by the scan, offered for
/// adding — and offered by no picker until it is added; adding hashes it and
/// writes its row, and the scan then says which added model it is.
#[test]
fn a_detected_model_is_selectable_only_once_added() {
    run(|| {
        let (core, dir) = detecting_core();
        let models_dir = dir.path().join("data/models");
        std::fs::create_dir_all(&models_dir).unwrap();
        std::fs::write(models_dir.join("dropped.gguf"), gguf(b"dropped")).unwrap();
        let ollama = dir.path().join("home/.ollama/models");
        ollama_tag(&ollama, "llama3", "latest", &gguf(b"llama"));

        let scanned = core
            .runtime()
            .block_on(core.detect_local_models())
            .expect("scan");
        let found: Vec<(LocalModelSource, &str, Option<&str>)> = scanned
            .iter()
            .map(|d| {
                (
                    d.spec.source,
                    d.spec.locator.as_str(),
                    d.added_as.as_deref(),
                )
            })
            .collect();
        assert_eq!(
            found,
            [
                (LocalModelSource::Store, "dropped.gguf", None),
                (LocalModelSource::Ollama, "llama3:latest", None),
            ]
        );
        assert!(local_ids(&core).is_empty(), "nothing detected is offered");
        assert!(
            core.runtime()
                .block_on(core.local_models_state())
                .unwrap()
                .models
                .is_empty(),
            "nor listed as a model"
        );

        let mut rx = core.subscribe_changes();
        let id = core
            .runtime()
            .block_on(core.add_local_model(scanned[1].spec.clone()))
            .expect("add the Ollama model");
        assert_eq!(id, "llama3:latest@local");
        assert!(drain(&mut rx).contains(&Change::LocalModels));
        assert_eq!(local_ids(&core), ["llama3:latest@local"]);
        let row = model_row(&core, "llama3:latest");
        assert_eq!(
            row.sha256.as_deref(),
            Some(sha256_hex(&gguf(b"llama")).as_str())
        );
        assert_eq!(row.origin, eidola_app_core::LocalModelOrigin::External);
        assert_eq!(row.integrity, Some(LocalModelIntegrity::Intact));

        let scanned = core
            .runtime()
            .block_on(core.detect_local_models())
            .expect("scan");
        assert_eq!(
            scanned[1].added_as.as_deref(),
            Some("llama3:latest@local"),
            "the scan says which added model a file is"
        );

        // The same file, however it is named, is added once.
        let err = core
            .runtime()
            .block_on(core.add_local_model(scanned[1].spec.clone()))
            .expect_err("added twice");
        assert!(err.to_string().contains("already added"), "got {err}");
        let blob = row.path.clone().unwrap();
        let err = core
            .runtime()
            .block_on(core.add_local_model(LocalModelSpec {
                source: LocalModelSource::File,
                root: None,
                locator: blob,
            }))
            .expect_err("the blob by path is the same file");
        assert!(err.to_string().contains("already added"), "got {err}");
    });
}

/// A file that is not a GGUF language model is not added, and a managed
/// source names this profile's store and nothing else (Delete removes a
/// managed model's file).
#[test]
fn only_a_gguf_model_is_added_and_only_the_store_is_managed() {
    run(|| {
        let (core, dir) = detecting_core();
        let elsewhere = dir.path().join("elsewhere");
        std::fs::create_dir_all(&elsewhere).unwrap();
        std::fs::write(elsewhere.join("notes.gguf"), b"not a model").unwrap();
        std::fs::write(elsewhere.join("real.gguf"), gguf(b"real")).unwrap();
        let file = |name: &str| LocalModelSpec {
            source: LocalModelSource::File,
            root: None,
            locator: elsewhere.join(name).display().to_string(),
        };
        let err = core
            .runtime()
            .block_on(core.add_local_model(file("notes.gguf")))
            .expect_err("not GGUF");
        assert!(matches!(err, AppError::LocalModel { .. }), "got {err:?}");
        let err = core
            .runtime()
            .block_on(core.add_local_model(LocalModelSpec {
                source: LocalModelSource::Store,
                root: Some(elsewhere.display().to_string()),
                locator: "real.gguf".into(),
            }))
            .expect_err("a store elsewhere");
        assert!(matches!(err, AppError::LocalModel { .. }), "got {err:?}");

        let id = core
            .runtime()
            .block_on(core.add_local_model(file("real.gguf")))
            .expect("a single file");
        assert_eq!(id, "real@local");
        // Delete is for this app's own files; Forget leaves the file be.
        let err = core
            .runtime()
            .block_on(core.delete_local_model(id.clone()))
            .expect_err("not Eidola's file");
        assert!(err.to_string().contains("forget"), "got {err}");
        core.runtime()
            .block_on(core.forget_local_model(id.clone()))
            .expect("forget");
        assert!(elsewhere.join("real.gguf").is_file(), "the file stays");
        assert!(local_ids(&core).is_empty());
        let err = core
            .runtime()
            .block_on(core.forget_local_model(id))
            .expect_err("nothing to forget");
        assert!(
            matches!(err, AppError::LocalModelNotDownloaded { .. }),
            "got {err:?}"
        );
    });
}

/// **A changed file blocks until its new hash is accepted** — here an Ollama
/// tag moved to other weights, the case a re-resolved locator exists for.
/// The load refuses with both hashes, nothing offers the model, the snapshot
/// says changed, and accepting the found hash is what makes it selectable
/// (and loadable) again.
#[test]
fn an_ollama_tag_that_moved_blocks_until_its_new_weights_are_accepted() {
    run(|| {
        let (core, dir) = detecting_core();
        core.set_llama_server_path(Some("/usr/bin/false".into()))
            .unwrap();
        let ollama = dir.path().join("ollama");
        let (first, second) = (gguf(b"first weights"), gguf(b"second weights"));
        ollama_tag(&ollama, "llama3", "latest", &first);
        let id = core
            .runtime()
            .block_on(core.add_local_model(LocalModelSpec {
                source: LocalModelSource::Ollama,
                root: Some(ollama.display().to_string()),
                locator: "llama3:latest".into(),
            }))
            .expect("add");

        ollama_tag(&ollama, "llama3", "latest", &second);
        // A stat moved, but nothing has hashed it yet: still offered, its
        // load will check.
        assert_eq!(
            model_row(&core, "llama3:latest").integrity,
            Some(LocalModelIntegrity::Unverified)
        );
        let err = core
            .runtime()
            .block_on(core.load_local_model(id.clone()))
            .expect_err("changed");
        match &err {
            AppError::LocalModelChanged {
                model,
                accepted_sha256,
                found_sha256,
            } => {
                assert_eq!(model, &id);
                assert_eq!(accepted_sha256, &sha256_hex(&first));
                assert_eq!(found_sha256, &sha256_hex(&second));
            }
            other => panic!("expected LocalModelChanged, got {other:?}"),
        }
        assert_eq!(
            model_row(&core, "llama3:latest").integrity,
            Some(LocalModelIntegrity::Changed {
                found_sha256: sha256_hex(&second)
            })
        );
        assert!(
            local_ids(&core).is_empty(),
            "a changed model is not offered"
        );
        // Refused again at once: the same file seen again needs no hash.
        assert!(matches!(
            core.runtime().block_on(core.load_local_model(id.clone())),
            Err(AppError::LocalModelChanged { .. })
        ));
        assert_eq!(core.test_engine_spawn_count(), 0, "nothing was started");

        let mut rx = core.subscribe_changes();
        core.runtime()
            .block_on(core.accept_local_model_change(id.clone()))
            .expect("accept");
        let emitted = drain(&mut rx);
        assert!(emitted.contains(&Change::LocalModels), "{emitted:?}");
        assert!(emitted.contains(&Change::Participants), "{emitted:?}");
        let row = model_row(&core, "llama3:latest");
        assert_eq!(row.sha256, Some(sha256_hex(&second)));
        assert_eq!(row.integrity, Some(LocalModelIntegrity::Intact));
        assert_eq!(local_ids(&core), std::slice::from_ref(&id));
        let err = core
            .runtime()
            .block_on(core.load_local_model(id.clone()))
            .expect_err("/usr/bin/false exits during load");
        assert!(err.to_string().contains("exited during load"), "got {err}");
        let err = core
            .runtime()
            .block_on(core.accept_local_model_change(id))
            .expect_err("nothing left to accept");
        assert!(err.to_string().contains("no change"), "got {err}");
    });
}

/// A file rewritten in place changes too, a file only touched does not, and
/// a missing file is missing — not changed: it blocks without a hash to
/// accept, and comes back when the file does.
#[test]
fn a_rewritten_file_is_changed_a_touched_one_is_not_and_a_missing_one_is_missing() {
    run(|| {
        let (core, dir) = detecting_core();
        let models_dir = dir.path().join("data/models");
        let id = store_model(&core, &models_dir, "m.gguf");
        let path = models_dir.join("m.gguf");
        let original = std::fs::read(&path).unwrap();

        // Touched: a new mtime, the same bytes. The gate rehashes, finds the
        // accepted hash, and records the new stat.
        let file = std::fs::File::options().write(true).open(&path).unwrap();
        file.set_modified(std::time::SystemTime::now() + std::time::Duration::from_secs(60))
            .unwrap();
        drop(file);
        assert_eq!(
            model_row(&core, "m").integrity,
            Some(LocalModelIntegrity::Unverified)
        );
        core.runtime()
            .block_on(core.verify_local_model(id.clone()))
            .expect("the same bytes stand");
        assert_eq!(
            model_row(&core, "m").integrity,
            Some(LocalModelIntegrity::Intact)
        );

        // Missing.
        std::fs::remove_file(&path).unwrap();
        assert_eq!(
            model_row(&core, "m").integrity,
            Some(LocalModelIntegrity::Missing)
        );
        assert!(!model_row(&core, "m").on_disk);
        assert!(
            local_ids(&core).is_empty(),
            "a missing model is not offered"
        );
        let err = core
            .runtime()
            .block_on(core.load_local_model(id.clone()))
            .expect_err("missing");
        assert!(
            matches!(err, AppError::LocalModelMissing { .. }),
            "got {err:?}"
        );
        std::fs::write(&path, &original).unwrap();
        core.runtime()
            .block_on(core.verify_local_model(id.clone()))
            .expect("back");
        assert_eq!(local_ids(&core), std::slice::from_ref(&id));

        // Rewritten: other bytes.
        std::fs::write(&path, gguf(b"something else entirely")).unwrap();
        let err = core
            .runtime()
            .block_on(core.verify_local_model(id.clone()))
            .expect_err("changed");
        assert!(
            matches!(err, AppError::LocalModelChanged { .. }),
            "got {err:?}"
        );
        assert!(local_ids(&core).is_empty());
    });
}

/// **Verify sees what no stat can**: a rewrite that keeps the size and the
/// modification time passes the gate (the honest limit of a stat check) and
/// is caught by the verify verb, which hashes whatever the stat says.
#[test]
fn verify_catches_a_rewrite_that_keeps_size_and_mtime() {
    run(|| {
        let (core, dir) = detecting_core();
        let models_dir = dir.path().join("data/models");
        let id = store_model(&core, &models_dir, "m.gguf");
        let path = models_dir.join("m.gguf");
        let mtime = std::fs::metadata(&path).unwrap().modified().unwrap();
        let mut bytes = std::fs::read(&path).unwrap();
        let last = bytes.len() - 1;
        bytes[last] ^= 0xff;
        std::fs::write(&path, &bytes).unwrap();
        let file = std::fs::File::options().write(true).open(&path).unwrap();
        file.set_modified(mtime).unwrap();
        drop(file);

        assert_eq!(
            model_row(&core, "m").integrity,
            Some(LocalModelIntegrity::Intact),
            "a stat cannot see it"
        );
        let err = core
            .runtime()
            .block_on(core.verify_local_model(id.clone()))
            .expect_err("verify hashes the bytes");
        assert!(
            matches!(err, AppError::LocalModelChanged { .. }),
            "got {err:?}"
        );

        // What verify found holds, though the file's stat is the accepted
        // one's: the snapshot and the gate both answer changed.
        let found = sha256_hex(&bytes);
        assert_eq!(
            model_row(&core, "m").integrity,
            Some(LocalModelIntegrity::Changed {
                found_sha256: found.clone()
            }),
        );
        let err = core
            .runtime()
            .block_on(core.load_local_model(id.clone()))
            .expect_err("the gate refuses the unaccepted bytes");
        assert!(
            matches!(&err, AppError::LocalModelChanged { found_sha256, .. } if *found_sha256 == found),
            "got {err:?}"
        );
        assert_eq!(
            model_row(&core, "m").integrity,
            Some(LocalModelIntegrity::Changed {
                found_sha256: found.clone()
            }),
            "the gate did not clear the change"
        );

        // Accepting them makes them the model's.
        core.runtime()
            .block_on(core.accept_local_model_change(id))
            .expect("accept");
        assert_eq!(
            model_row(&core, "m").integrity,
            Some(LocalModelIntegrity::Intact)
        );
    });
}

/// A change found while an engine serves the file stops that engine: nothing
/// may go on answering from bytes the reader has not accepted.
#[test]
fn a_change_found_stops_the_engine_serving_it() {
    run(|| {
        let (core, dir) = detecting_core();
        let models_dir = dir.path().join("data/models");
        let id = store_model(&core, &models_dir, "m.gguf");
        core.test_register_loaded_local_model("m", 1, chat_harness::ANY_WEIGHTS);
        std::fs::write(models_dir.join("m.gguf"), gguf(b"replaced")).unwrap();
        let _ = core.runtime().block_on(core.verify_local_model(id));
        assert!(core.running_engines().is_empty(), "the engine was stopped");
    });
}

/// The folders detection looks in beside the well-known places: added,
/// listed in the snapshot, scanned, removed — and a model added from one
/// stays added when the folder goes.
#[test]
fn an_added_folder_is_scanned_until_it_is_removed() {
    run(|| {
        let (core, dir) = detecting_core();
        let folder = dir.path().join("my-models");
        std::fs::create_dir_all(folder.join("sub")).unwrap();
        std::fs::write(folder.join("sub/mine.gguf"), gguf(b"mine")).unwrap();
        let path = folder.display().to_string();
        assert!(
            core.runtime()
                .block_on(core.add_local_model_folder("relative/path".into()))
                .is_err(),
            "a folder is an absolute path"
        );
        core.runtime()
            .block_on(core.add_local_model_folder(path.clone()))
            .expect("add folder");
        assert_eq!(
            core.runtime()
                .block_on(core.local_models_state())
                .unwrap()
                .folders,
            std::slice::from_ref(&path)
        );
        let scanned = core
            .runtime()
            .block_on(core.detect_local_models())
            .expect("scan");
        assert_eq!(scanned.len(), 1);
        assert_eq!(scanned[0].spec.source, LocalModelSource::Folder);
        assert_eq!(scanned[0].spec.locator, "sub/mine.gguf");
        core.runtime()
            .block_on(core.add_local_model(scanned[0].spec.clone()))
            .expect("add");

        core.runtime()
            .block_on(core.remove_local_model_folder(path))
            .expect("remove folder");
        assert!(
            core.runtime()
                .block_on(core.detect_local_models())
                .unwrap()
                .is_empty()
        );
        assert_eq!(local_ids(&core), ["mine@local"], "the model stays added");
    });
}

// ===========================================================================
// The record says which weights answered
// ===========================================================================

/// **A local answer records the accepted hash of the file that answered**
/// (`action.model_sha256`), and once the reader accepts other bytes for the
/// model the participant's notices say it was updated — dismissible like an
/// Eidola tag's, until the next answer comes from the new bytes.
#[test]
fn a_local_answer_records_its_hash_and_an_accepted_change_is_an_update() {
    run(|| {
        let (mock, core, _dir) = chat_harness::core_for(MockConfig::default());
        let (path, first) = core
            .runtime()
            .block_on(core.test_add_local_model("tiny"))
            .expect("add");
        core.test_register_loaded_local_model("tiny", mock.port(), &first);

        let result = core
            .runtime()
            .block_on(core.chat("one".into(), "tiny@local".into(), None))
            .expect("turn");
        let space = result.space_id.clone();
        let answered = || -> Vec<Option<String>> {
            core.runtime()
                .block_on(core.test_space_actions(space.clone()))
                .expect("actions")
                .into_iter()
                .filter(|a| a.action_type == eidola_app_core::ActionType::Inference)
                .map(|a| a.model_sha256)
                .collect()
        };
        assert_eq!(answered(), [Some(first.clone())]);
        let agent = || {
            core.runtime()
                .block_on(core.list_space_participants(space.clone()))
                .expect("participants")
                .into_iter()
                .find(|p| p.model_ref.as_deref() == Some("tiny@local"))
                .expect("the model's agent")
        };
        assert!(agent().model_notices.is_empty());

        // The file changes; the turn refuses before anything is sent.
        let mut changed = std::fs::read(&path).unwrap();
        changed.extend_from_slice(b" and more");
        std::fs::write(&path, &changed).unwrap();
        let second = sha256_hex(&changed);
        let mut rx = core.subscribe_changes();
        let err = core
            .runtime()
            .block_on(core.chat("two".into(), "tiny@local".into(), Some(space.clone())))
            .expect_err("changed");
        assert!(
            matches!(err, AppError::LocalModelChanged { .. }),
            "got {err:?}"
        );
        assert_eq!(
            mock.chat_hits(),
            1,
            "nothing was sent for the changed model"
        );
        let emitted = drain(&mut rx);
        assert!(
            emitted.contains(&Change::Space(space.clone())),
            "{emitted:?}"
        );
        assert!(emitted.contains(&Change::LocalModels), "{emitted:?}");
        assert!(
            !emitted.contains(&Change::Record)
                && !emitted.iter().any(|c| matches!(c, Change::Wallet(_))),
            "a refused local turn writes no request and spends nothing: {emitted:?}"
        );

        let mut rx = core.subscribe_changes();
        core.runtime()
            .block_on(core.accept_local_model_change("tiny@local".into()))
            .expect("accept");
        assert!(drain(&mut rx).contains(&Change::Participants));
        assert_eq!(
            agent().model_notices,
            [eidola_app_core::model_catalog::ModelNotice::Updated {
                tag: "tiny".into(),
                previous_sha256: first.clone(),
                current_sha256: second.clone(),
            }]
        );
        core.runtime()
            .block_on(core.dismiss_model_update(space.clone(), agent().id))
            .expect("dismiss");
        assert!(agent().model_notices.is_empty(), "dismissed");

        // Nothing loaded from the old bytes serves on (the gate's refusal
        // stopped it), so the next answer loads afresh, from the new ones.
        core.test_register_loaded_local_model("tiny", mock.port(), &second);
        core.runtime()
            .block_on(core.chat("three".into(), "tiny@local".into(), Some(space.clone())))
            .expect("turn after accepting");
        assert_eq!(answered(), [Some(first), Some(second)]);
        assert!(agent().model_notices.is_empty());
    });
}

// ===========================================================================
// Split models: one model in several files
// ===========================================================================

/// How the part server answers for one file.
#[derive(Clone)]
enum Served {
    Whole(Vec<u8>),
    /// A head that declares all of these bytes, this many of them, silence.
    Stalls(Vec<u8>, usize),
    /// A head that declares all of these bytes, this many of them, the end.
    Cut(Vec<u8>, usize),
    /// The whole file, once the test lets it go.
    Held(Vec<u8>),
    /// A size in answer to a range, and a refusal of the file itself.
    SizeOnly(u64, u16),
    Status(u16),
}

/// A file host: what it serves for each path, whether it answers a range with
/// one, and every request it had (its target, and whether it was for a range).
struct PartServer {
    base: String,
    files: std::sync::Arc<std::sync::Mutex<std::collections::HashMap<String, Served>>>,
    asked: std::sync::Arc<std::sync::Mutex<Vec<(String, bool)>>>,
    release: std::sync::Arc<tokio::sync::Notify>,
}

#[derive(Clone, Copy, PartialEq)]
enum Sizes {
    /// `206` and `Content-Range`.
    Range,
    /// The range is ignored: `200` and the whole `Content-Length`.
    Length,
    /// No length at all, for any file.
    Unsaid,
}

impl PartServer {
    fn start(rt: &tokio::runtime::Runtime, sizes: Sizes) -> Self {
        use tokio::io::{AsyncBufReadExt, AsyncWriteExt};
        let listener = rt
            .block_on(tokio::net::TcpListener::bind("127.0.0.1:0"))
            .unwrap();
        let server = PartServer {
            base: format!("http://{}", listener.local_addr().unwrap()),
            files: Default::default(),
            asked: Default::default(),
            release: Default::default(),
        };
        let (files, asked) = (server.files.clone(), server.asked.clone());
        let release = server.release.clone();
        rt.spawn(async move {
            while let Ok((sock, _)) = listener.accept().await {
                let (files, asked) = (files.clone(), asked.clone());
                let release = release.clone();
                tokio::spawn(async move {
                    let mut sock = tokio::io::BufReader::new(sock);
                    let (mut target, mut range) = (String::new(), false);
                    loop {
                        let mut line = String::new();
                        if sock.read_line(&mut line).await.unwrap_or(0) == 0 {
                            return;
                        }
                        if line == "\r\n" {
                            break;
                        }
                        if target.is_empty() {
                            target = line.split(' ').nth(1).unwrap().to_string();
                        }
                        range |= line.to_ascii_lowercase().starts_with("range:");
                    }
                    asked.lock().unwrap().push((target.clone(), range));
                    let path = target.split('?').next().unwrap();
                    let served = files.lock().unwrap().get(path).cloned();
                    if matches!(served, Some(Served::Held(_))) && !range {
                        release.notified().await;
                    }
                    let (status, size, body, stays) = match served.unwrap_or(Served::Status(404)) {
                        Served::Whole(b) | Served::Held(b) => (200, b.len() as u64, b, false),
                        Served::Stalls(b, n) => (200, b.len() as u64, b[..n].to_vec(), true),
                        Served::Cut(b, n) => (200, b.len() as u64, b[..n].to_vec(), false),
                        Served::SizeOnly(size, _) if range => (200, size, vec![0], false),
                        Served::SizeOnly(_, status) | Served::Status(status) => {
                            (status, 0, Vec::new(), false)
                        }
                    };
                    let head = match sizes {
                        Sizes::Range if range && status == 200 => format!(
                            "HTTP/1.1 206 Partial Content\r\nContent-Range: bytes 0-0/{size}\r\n\
                             Content-Length: 1\r\n"
                        ),
                        Sizes::Unsaid => format!("HTTP/1.1 {status} X\r\n"),
                        _ => format!("HTTP/1.1 {status} X\r\nContent-Length: {size}\r\n"),
                    };
                    let body = if head.contains(" 206 ") {
                        &[0]
                    } else {
                        &body[..]
                    };
                    let _ = sock
                        .write_all(format!("{head}Connection: close\r\n\r\n").as_bytes())
                        .await;
                    let _ = sock.write_all(body).await;
                    let _ = sock.flush().await;
                    if stays && !head.contains(" 206 ") {
                        std::future::pending::<()>().await;
                    }
                });
            }
        });
        server
    }

    fn serve(&self, name: &str, served: Served) {
        self.files
            .lock()
            .unwrap()
            .insert(format!("/repo/{name}"), served);
    }

    fn url(&self, name: &str) -> String {
        format!("{}/repo/{name}", self.base)
    }

    /// The files asked for whole, in order.
    fn fetched(&self) -> Vec<String> {
        let asked = self.asked.lock().unwrap();
        asked
            .iter()
            .filter(|(_, range)| !range)
            .map(|(target, _)| target.clone())
            .collect()
    }
}

fn big(index: u16) -> String {
    format!("big-{index:05}-of-00003.gguf")
}

/// Part `index` of `count` as a splitter writes it: what the part is comes
/// after the model's own keys.
fn part_of(index: u16, count: u16) -> Vec<u8> {
    let mut bytes = b"GGUF\x03\0\0\0".to_vec();
    bytes.extend_from_slice(&0u64.to_le_bytes());
    let text = |bytes: &mut Vec<u8>, s: &str| {
        bytes.extend_from_slice(&(s.len() as u64).to_le_bytes());
        bytes.extend_from_slice(s.as_bytes());
    };
    let first = index == 1;
    bytes.extend_from_slice(&(if first { 4u64 } else { 2 }).to_le_bytes());
    if first {
        for (key, value) in [
            ("general.architecture", "llama"),
            ("general.name", "Big Model"),
        ] {
            text(&mut bytes, key);
            bytes.extend_from_slice(&8u32.to_le_bytes());
            text(&mut bytes, value);
        }
    }
    for (key, value) in [("split.no", index - 1), ("split.count", count)] {
        text(&mut bytes, key);
        bytes.extend_from_slice(&2u32.to_le_bytes());
        bytes.extend_from_slice(&value.to_le_bytes());
    }
    bytes.extend_from_slice(&vec![index as u8; 1000 * usize::from(index)]);
    bytes
}

fn whole_model() -> Vec<u8> {
    (1..=3).flat_map(|k| part_of(k, 3)).collect()
}

/// A core whose detection sees its own store alone, and a server with every
/// part of `big`.
fn split_setup(sizes: Sizes) -> (AppCore, tempfile::TempDir, PartServer) {
    let (core, dir) = bare_core();
    core.test_set_detection_home(dir.path().join("home"));
    let server = PartServer::start(core.runtime(), sizes);
    for k in 1..=3 {
        server.serve(&big(k), Served::Whole(part_of(k, 3)));
    }
    (core, dir, server)
}

fn start(core: &AppCore, url: String) -> Result<String, AppError> {
    core.runtime().block_on(core.download_local_model(url))
}

/// Everything in the store, as paths relative to it.
fn stored(dir: &tempfile::TempDir) -> Vec<String> {
    fn walk(root: &std::path::Path, at: &std::path::Path, out: &mut Vec<String>) {
        for entry in std::fs::read_dir(at).into_iter().flatten().flatten() {
            let path = entry.path();
            out.push(path.strip_prefix(root).unwrap().display().to_string());
            if path.is_dir() {
                walk(root, &path, out);
            }
        }
    }
    let root = dir.path().join("data/models");
    let mut out = Vec::new();
    walk(&root, &root, &mut out);
    out.sort();
    out
}

/// The model is offered nowhere: not to a picker, and not by detection.
fn assert_nowhere(core: &AppCore) {
    assert!(local_ids(core).is_empty(), "{:?}", local_ids(core));
    let detected = core
        .runtime()
        .block_on(core.detect_local_models())
        .expect("detect");
    assert!(detected.is_empty(), "{detected:?}");
}

fn failed(core: &AppCore) -> eidola_app_core::LocalModelInfo {
    wait_for_state(core, |s| {
        s.models
            .iter()
            .any(|m| m.slug == "big" && m.failure.is_some())
    });
    model_row(core, "big")
}

fn finished(core: &AppCore) -> eidola_app_core::LocalModelInfo {
    let state = wait_for_state(core, |s| {
        s.models
            .iter()
            .any(|m| m.slug == "big" && !matches!(m.status, LocalModelStatus::Downloading { .. }))
    });
    let row = state.models.into_iter().find(|m| m.slug == "big").unwrap();
    assert_eq!(row.failure, None);
    row
}

fn downloading(received: u64) -> impl Fn(&eidola_app_core::LocalModelsState) -> bool {
    move |s| {
        s.models.iter().any(|m| {
            m.slug == "big"
                && matches!(m.status, LocalModelStatus::Downloading { received: r, .. }
                    if r >= received)
        })
    }
}

/// A link to any part brings every part, and the model is the one adding the
/// same files from disk makes: the same id, hash, size and name.
#[test]
fn a_link_to_any_part_downloads_the_model_adding_it_from_disk_gives() {
    run(|| {
        for (k, sizes) in [(1, Sizes::Range), (2, Sizes::Length), (3, Sizes::Unsaid)] {
            let (core, dir, server) = split_setup(sizes);
            let id = start(&core, format!("{}?download=true", server.url(&big(k)))).unwrap();
            assert_eq!(id, "big@local");
            let row = finished(&core);
            assert_eq!(row.sha256, Some(sha256_hex(&whole_model())));
            assert_eq!(row.size_bytes, Some(whole_model().len() as u64));
            assert_eq!(row.display_name, "Big Model");
            assert_eq!(row.integrity, Some(LocalModelIntegrity::Intact));
            assert_eq!(row.source_url, Some(server.url(&big(1))));
            assert!(row.selectable());
            assert_eq!(
                stored(&dir),
                [
                    "big".to_string(),
                    format!("big/{}", big(1)),
                    format!("big/{}", big(2)),
                    format!("big/{}", big(3)),
                ]
            );
            assert_eq!(
                server.fetched(),
                [1, 2, 3].map(|n| format!("/repo/{}?download=true", big(n)))
            );

            // The same files, added from a folder of another profile.
            let (other, other_dir) = bare_core();
            let folder = other_dir.path().join("mine");
            std::fs::create_dir_all(&folder).unwrap();
            for n in 1..=3 {
                std::fs::write(folder.join(big(n)), part_of(n, 3)).unwrap();
            }
            let added = other
                .runtime()
                .block_on(other.add_local_model(LocalModelSpec {
                    source: LocalModelSource::File,
                    root: None,
                    locator: folder.join(big(1)).display().to_string(),
                }))
                .unwrap();
            let theirs = model_row(&other, "big");
            assert_eq!(
                (added, theirs.sha256, theirs.size_bytes, theirs.display_name),
                (id, row.sha256, row.size_bytes, row.display_name)
            );

            core.runtime()
                .block_on(core.delete_local_model("big@local".into()))
                .unwrap();
            assert!(stored(&dir).is_empty(), "{:?}", stored(&dir));
        }
    });
}

/// The size shown is every part's from before the first byte of the model,
/// and the progress runs through them all.
#[test]
fn the_size_shown_is_every_parts_from_the_start() {
    run(|| {
        for sizes in [Sizes::Range, Sizes::Length] {
            let (core, _dir, server) = split_setup(sizes);
            server.serve(&big(1), Served::Stalls(part_of(1, 3), 0));
            start(&core, server.url(&big(1))).unwrap();
            let whole = whole_model().len() as u64;
            wait_for_state(&core, |s| {
                s.models.iter().any(|m| {
                    m.status
                        == LocalModelStatus::Downloading {
                            received: 0,
                            total: Some(whole),
                        }
                })
            });

            core.runtime()
                .block_on(core.cancel_local_model_download("big@local".into()))
                .unwrap();
            wait_for_state(&core, |s| s.models.is_empty());
            server.serve(&big(1), Served::Whole(part_of(1, 3)));
            server.serve(&big(2), Served::Stalls(part_of(2, 3), 10));
            start(&core, server.url(&big(1))).unwrap();
            let so_far = part_of(1, 3).len() as u64 + 10;
            wait_for_state(&core, |s| {
                s.models.iter().any(|m| {
                    m.status
                        == LocalModelStatus::Downloading {
                            received: so_far,
                            total: Some(whole),
                        }
                })
            });
        }
    });
}

/// A model that does not fit is refused before any of it is fetched, by what
/// all its parts need.
#[test]
fn a_split_model_larger_than_the_disk_is_refused_before_it_starts() {
    run(|| {
        let (core, dir, server) = split_setup(Sizes::Range);
        // No one part is larger than a disk; the three together are.
        let available = fs4::available_space(dir.path()).unwrap();
        for k in 1..=3 {
            server.serve(&big(k), Served::SizeOnly(available / 2, 500));
        }
        start(&core, server.url(&big(1))).unwrap();
        let failure = failed(&core).failure.unwrap();
        assert!(
            matches!(failure, LocalModelFailure::DownloadTooLarge { needed, .. }
                if needed == available / 2 * 3),
            "{failure:?}"
        );
        assert!(server.fetched().is_empty(), "{:?}", server.fetched());
        assert!(stored(&dir).is_empty());
    });
}

/// A part the server does not have is named before any part is fetched.
#[test]
fn a_missing_part_is_named_before_the_first_byte() {
    run(|| {
        let (core, dir, server) = split_setup(Sizes::Range);
        server.serve(&big(3), Served::Status(404));
        start(&core, server.url(&big(1))).unwrap();
        let row = failed(&core);
        assert_eq!(
            row.failure,
            Some(LocalModelFailure::DownloadPartRefused {
                file_name: big(3),
                status: 404,
            })
        );
        assert!(row.last_error.unwrap().contains(&big(3)));
        assert!(server.fetched().is_empty(), "{:?}", server.fetched());
        assert!(stored(&dir).is_empty());
        assert_nowhere(&core);
    });
}

/// However the second part fails, the first goes with it, and the retry the
/// failed row offers downloads the whole model.
#[test]
fn a_failure_in_a_later_part_leaves_nothing_and_can_be_retried() {
    run(|| {
        let size = part_of(2, 3).len() as u64;
        let wrong = |failure: &LocalModelFailure| {
            *failure == LocalModelFailure::DownloadPartWrong { file_name: big(2) }
        };
        type Says = Box<dyn Fn(&LocalModelFailure) -> bool>;
        let cases: Vec<(Served, Says)> = vec![
            (
                Served::SizeOnly(size, 503),
                Box::new(|f| {
                    *f == LocalModelFailure::DownloadPartRefused {
                        file_name: big(2),
                        status: 503,
                    }
                }),
            ),
            (
                Served::Cut(part_of(2, 3), 40),
                Box::new(|f| matches!(f, LocalModelFailure::DownloadInterrupted { .. })),
            ),
            // Another part, a part of another set, a file that is no part,
            // and a page where a file should be.
            (Served::Whole(part_of(3, 3)), Box::new(wrong)),
            (Served::Whole(part_of(2, 4)), Box::new(wrong)),
            (Served::Whole(gguf(b"whole")), Box::new(wrong)),
            (
                Served::Whole(b"<html>sign in</html>".to_vec()),
                Box::new(wrong),
            ),
        ];
        for (served, says) in cases {
            let (core, dir, server) = split_setup(Sizes::Range);
            server.serve(&big(2), served);
            start(&core, server.url(&big(2))).unwrap();
            let row = failed(&core);
            let failure = row.failure.clone().unwrap();
            assert!(says(&failure), "{failure:?}");
            assert!(!row.on_disk);
            assert_eq!(
                server.fetched(),
                [1, 2].map(|n| format!("/repo/{}", big(n))),
                "no part after the one that failed"
            );
            assert!(stored(&dir).is_empty(), "{failure:?}: {:?}", stored(&dir));
            assert_nowhere(&core);

            server.serve(&big(2), Served::Whole(part_of(2, 3)));
            start(&core, row.source_url.unwrap()).unwrap();
            assert_eq!(finished(&core).sha256, Some(sha256_hex(&whole_model())));
        }
    });
}

/// Until every part is there the model is offered nowhere, and a cancel in a
/// later part removes the earlier ones.
#[test]
fn a_cancel_in_a_later_part_leaves_nothing() {
    run(|| {
        let (core, dir, server) = split_setup(Sizes::Range);
        // The last part short of its end: every part is there by name.
        let last = part_of(3, 3);
        server.serve(&big(3), Served::Stalls(last.clone(), last.len() - 1));
        start(&core, server.url(&big(1))).unwrap();
        wait_for_state(&core, downloading(whole_model().len() as u64 - 1));
        assert!(!stored(&dir).is_empty(), "the parts so far are on disk");
        assert_nowhere(&core);
        let partway = core
            .runtime()
            .block_on(core.local_models_state())
            .expect("state");
        assert!(partway.models.iter().all(|m| !m.selectable()));

        core.runtime()
            .block_on(core.cancel_local_model_download("big@local".into()))
            .unwrap();
        wait_for_state(&core, |s| s.models.is_empty());
        assert!(stored(&dir).is_empty(), "{:?}", stored(&dir));
    });
}

/// A process that ends partway leaves no model, and the next one clears what
/// it left and can download it again.
#[test]
fn a_download_the_app_stopped_partway_is_cleared_by_the_next_start() {
    run(|| {
        let (core, dir, server) = split_setup(Sizes::Range);
        let last = part_of(3, 3);
        server.serve(&big(3), Served::Stalls(last.clone(), last.len() - 1));
        start(&core, server.url(&big(1))).unwrap();
        wait_for_state(&core, downloading(whole_model().len() as u64 - 1));
        drop(core);
        // As far as a crash can leave it: every byte there, and no rename.
        let partial = dir.path().join("data/models/.big.part");
        std::fs::write(partial.join(big(3)), &last).unwrap();
        // What the sweep must leave: anything but a split model's leftover.
        let models = dir.path().join("data/models");
        std::fs::create_dir_all(models.join("kept.part")).unwrap();
        std::fs::write(models.join("one.gguf.part"), b"x").unwrap();

        let client = reqwest::Client::builder().build().unwrap();
        let core = AppCore::with_test_http_client(
            dir.path().to_path_buf(),
            dir.path().join("data"),
            client,
        )
        .expect("reopen");
        core.test_set_detection_home(dir.path().join("home"));
        assert_nowhere(&core);
        assert!(
            core.runtime()
                .block_on(core.local_models_state())
                .unwrap()
                .models
                .is_empty()
        );
        assert_eq!(stored(&dir), ["kept.part", "one.gguf.part"]);

        let server = PartServer::start(core.runtime(), Sizes::Range);
        for k in 1..=3 {
            server.serve(&big(k), Served::Whole(part_of(k, 3)));
        }
        start(&core, server.url(&big(1))).unwrap();
        assert_eq!(finished(&core).sha256, Some(sha256_hex(&whole_model())));
    });
}

/// Nothing in the store is replaced: a folder of the model's name or all of
/// its parts' files refuse the download, and a folder that appears while it
/// runs ends it.
#[test]
fn a_split_download_replaces_nothing_in_the_store() {
    run(|| {
        let (core, dir, server) = split_setup(Sizes::Range);
        let models = dir.path().join("data/models");
        for taken in [vec!["big".to_string()], vec![big(1), big(2), big(3)]] {
            for name in &taken {
                std::fs::create_dir_all(models.join(name)).unwrap();
            }
            let err = start(&core, server.url(&big(3))).expect_err("taken");
            assert!(err.to_string().contains("already in the models directory"));
            for name in &taken {
                std::fs::remove_dir(models.join(name)).unwrap();
            }
        }
        assert!(server.asked.lock().unwrap().is_empty());
        // One part alone is no model, and stays what it was.
        std::fs::write(models.join(big(1)), b"alone").unwrap();

        server.serve(&big(3), Served::Held(part_of(3, 3)));
        start(&core, server.url(&big(1))).unwrap();
        // The same model, by another part, is the same download.
        let err = start(&core, server.url(&big(2))).expect_err("one download");
        assert!(err.to_string().contains("already downloading"), "{err}");
        std::fs::create_dir(models.join("big")).unwrap();
        std::fs::write(models.join("big/mine"), b"mine").unwrap();
        server.release.notify_one();
        assert_eq!(
            failed(&core).failure,
            Some(LocalModelFailure::DownloadNameTaken {
                file_name: "big".into()
            })
        );
        assert_eq!(stored(&dir), ["big", &big(1), "big/mine"]);
        assert_eq!(std::fs::read(models.join(big(1))).unwrap(), b"alone");
    });
}
