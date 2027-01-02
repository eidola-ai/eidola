//! The local inference proxy, end to end over a real HTTP connection.
//!
//! Everything here speaks HTTP/1.1 through an in-memory duplex into
//! `proxy::http::serve_connection` — no socket, no port, no privileges, which
//! is exactly what the transport-agnostic split is for (`crate::ipc`'s shape).
//! The other end of the app is the chat harness's in-process upstream, so a
//! proxied completion goes through the real route, the real pricing contract
//! and the real credential machinery.
//!
//! What each test is for:
//!
//! - **Authentication is the whole gate.** A proxy with no live keys refuses
//!   everything rather than running open, a wrong key is refused, and a revoked
//!   one stops working. All three answer the same `401`, because which of them
//!   it was is not something a caller holding the wrong key is owed.
//! - **Exposure is a permission, checked before anything opens.** A model on a
//!   backend the reader did not tick is refused by name — ahead of any engine
//!   start and ahead of any credential.
//! - **A proxied turn pays and records, and creates nothing.** The Record gains
//!   the exchange with `action_id` unset; the Library gains no conversation.
//! - **The downstream never sees a credential.** The `refund` Eidola answers
//!   with is wallet material this app consumes; it is stripped on the way out.

#[path = "proxy_apis/chat.rs"]
mod chat;
mod chat_harness;
#[path = "proxy_apis/messages.rs"]
mod messages;

use chat_harness::{
    ChatBehavior, FLAT_MODEL, FLAT_PRICE, MODEL, MockConfig, RefundMode, STREAM_WIRE_MODEL,
    StreamEnd, core_for, with_account,
};
use eidola_app_core::AppCore;
use eidola_app_core::changes::{Change, ChangeEvent};
use eidola_app_core::ipc::Shutdown;
use eidola_app_core::proxy::{LocalExposure, ProxySettings, ProxySettingsUpdate, http};
use std::sync::Arc;

/// Whether a Record row is an answer asked for, through either API a route may
/// be asked through.
fn is_ask(path: &str) -> bool {
    matches!(path, "/v1/responses" | "/v1/chat/completions")
}

/// Run an async test body on a dedicated OS thread — `AppCore` owns its own
/// tokio runtime and dropping it while another is active on the same thread
/// panics. Mirrors `tests/chat_path.rs`.
///
/// Held under a shared [`DEADLINES`] guard: the proxy's deadline seams are
/// process-wide, so a test that shortens one ([`run_with_short_deadlines`])
/// runs while no other test does.
fn run<F: FnOnce() + Send + 'static>(f: F) {
    let _shared = DEADLINES.read().unwrap_or_else(|e| e.into_inner());
    std::thread::spawn(f).join().unwrap();
}

/// The proxy's deadline seams (`http::set_header_read_timeout_for_test`,
/// `http::set_body_read_timeout_for_test`,
/// `route::set_model_list_timeout_for_test`) move one process-wide value. A
/// test that shortens one holds this exclusively, so the shortened deadline
/// never meets another test's connection, and a deadline restored by one test
/// never lands in the middle of another's.
static DEADLINES: std::sync::RwLock<()> = std::sync::RwLock::new(());

/// [`run`], alone in the process, for a test that shortens a deadline seam.
/// Every seam is back at its default afterwards, the test's panic included.
fn run_with_short_deadlines<F: FnOnce() + Send + 'static>(f: F) {
    let _alone = DEADLINES.write().unwrap_or_else(|e| e.into_inner());
    let outcome = std::thread::spawn(f).join();
    http::set_header_read_timeout_for_test(0);
    http::set_body_read_timeout_for_test(0);
    eidola_app_core::proxy::route::set_model_list_timeout_for_test(0);
    eidola_app_core::proxy::route::set_gateway_stream_idle_for_test(0);
    outcome.unwrap();
}

/// One HTTP exchange over an in-memory duplex.
///
/// `Connection: close` is sent so hyper ends the connection after answering and
/// the read below terminates on EOF — the simplest honest client for a test
/// that is about the *answers*, not about keep-alive.
async fn exchange(core: &Arc<AppCore>, request: &str) -> (u16, String) {
    use tokio::io::{AsyncReadExt, AsyncWriteExt};

    let (client, server) = tokio::io::duplex(1024 * 1024);
    let serving = tokio::spawn(http::serve_connection(
        Arc::clone(core),
        server,
        Shutdown::default(),
    ));

    let (mut reader, mut writer) = tokio::io::split(client);
    writer
        .write_all(request.as_bytes())
        .await
        .expect("write the request");
    writer.flush().await.expect("flush");

    let mut raw = Vec::new();
    reader.read_to_end(&mut raw).await.expect("read the answer");
    let _ = serving.await;

    let text = String::from_utf8_lossy(&raw).to_string();
    let status = text
        .split_whitespace()
        .nth(1)
        .and_then(|code| code.parse::<u16>().ok())
        .unwrap_or_else(|| panic!("no status line in {text:?}"));
    let body = text
        .split_once("\r\n\r\n")
        .map(|(_, body)| body.to_string())
        .unwrap_or_default();
    (status, body)
}

fn get(path: &str, key: Option<&str>) -> String {
    let auth = key
        .map(|k| format!("Authorization: Bearer {k}\r\n"))
        .unwrap_or_default();
    format!("GET {path} HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n{auth}\r\n")
}

fn post(path: &str, key: &str, body: &str) -> String {
    format!(
        "POST {path} HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\
         Authorization: Bearer {key}\r\nContent-Type: application/json\r\n\
         Content-Length: {}\r\n\r\n{body}",
        body.len()
    )
}

/// A body with a downstream `Authorization` and a `traceparent` on the wire —
/// the two headers the doctrine says must never be forwarded.
fn probing_post(path: &str, key: &str, body: &str) -> String {
    format!(
        "POST {path} HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\
         Authorization: Bearer {key}\r\n\
         traceparent: 00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01\r\n\
         tracestate: vendor=whatever\r\n\
         X-Tool-Session: a-linking-primitive\r\n\
         Content-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}",
        body.len()
    )
}

/// Expose the `eidola` backend and mint one key; hand back the key.
fn armed(core: &AppCore) -> String {
    core.runtime().block_on(async {
        core.set_proxy_backend_exposed("eidola".to_string(), true)
            .await
            .expect("expose eidola");
        core.create_proxy_key("a tool".to_string())
            .await
            .expect("mint a key")
            .key
    })
}

/// A key for an external OpenAI-compatible backend, `acme`, served by `mock`
/// and exposed to the proxy: a route that answers blocking requests with the
/// completion itself and spends nothing.
fn external_key(core: &AppCore, mock: &chat_harness::MockServer) -> String {
    core.runtime().block_on(async {
        core.add_backend(eidola_app_core::NewBackend {
            id: "acme".into(),
            kind: eidola_app_core::BackendKind::OpenAi,
            display_name: "Acme".into(),
            base_url: Some(mock.base_url.clone()),
            api_key: None,
            model_overrides: None,
        })
        .await
        .expect("add");
        core.set_proxy_backend_exposed("acme".to_string(), true)
            .await
            .expect("expose");
        core.create_proxy_key("a tool".to_string())
            .await
            .expect("mint")
            .key
    })
}

// ---------------------------------------------------------------------------
// Authentication
// ---------------------------------------------------------------------------

#[test]
fn a_proxy_with_no_keys_refuses_everything() {
    run(|| {
        let (_mock, core, _dir) = core_for(MockConfig::default());
        let core = Arc::new(core);
        let runtime = core.runtime();
        let (status, body) = runtime.block_on(exchange(&core, &get("/v1/models", None)));
        assert_eq!(
            status, 401,
            "\"no keys yet\" and \"everyone welcome\" are not the same state"
        );
        assert!(body.contains("invalid_api_key"), "{body}");

        // And a fabricated key is refused in the same breath and the same
        // words, so nothing here distinguishes a wrong key from no key at all.
        let (status, _) = runtime.block_on(exchange(&core, &get("/v1/models", Some("eid-nope"))));
        assert_eq!(status, 401);
    });
}

#[test]
fn a_revoked_key_stops_working_and_a_live_one_does_not() {
    run(|| {
        let (_mock, core, _dir) = core_for(MockConfig::default());
        let key = armed(&core);
        let core = Arc::new(core);
        let runtime = core.runtime();

        let (status, _) = runtime.block_on(exchange(&core, &get("/v1/models", Some(&key))));
        assert_eq!(status, 200, "a live key is admitted");

        let id = runtime
            .block_on(core.proxy_keys())
            .expect("keys")
            .first()
            .expect("one key")
            .id
            .clone();
        assert!(
            runtime.block_on(core.revoke_proxy_key(id)).expect("revoke"),
            "the row was live, so revoking it changed something"
        );

        let (status, _) = runtime.block_on(exchange(&core, &get("/v1/models", Some(&key))));
        assert_eq!(status, 401, "the key the reader took away no longer works");
    });
}

#[test]
fn a_keys_first_use_is_announced_and_its_second_is_not() {
    run(|| {
        let (_mock, core, _dir) = core_for(MockConfig::default());
        let key = armed(&core);
        let runtime = core.runtime();
        let mut rx = core.subscribe_changes();
        // The exposure and the mint above have already been announced.
        while rx.try_recv().is_ok() {}

        assert!(
            runtime
                .block_on(core.authenticate_proxy_key(key.clone()))
                .expect("auth")
                .is_some()
        );
        let announced: Vec<_> = std::iter::from_fn(|| rx.try_recv().ok())
            .map(|e| e.change)
            .collect();
        assert!(
            announced.contains(&eidola_app_core::changes::Change::Proxy),
            "the pane says \"never used\" until something tells it otherwise: {announced:?}"
        );

        // **And exactly once.** The pane renders used-or-never and nothing
        // finer, so every later authentication moves no rendered value — while
        // announcing each one would put a bus event on every proxied request,
        // costing every window two reads and a listener reconcile.
        assert!(
            runtime
                .block_on(core.authenticate_proxy_key(key))
                .expect("auth")
                .is_some()
        );
        let announced: Vec<_> = std::iter::from_fn(|| rx.try_recv().ok())
            .map(|e| e.change)
            .collect();
        assert!(
            announced.is_empty(),
            "a key already used announces nothing: {announced:?}"
        );
    });
}

#[test]
fn a_latched_process_starts_no_work_for_a_key_it_would_admit() {
    run(|| {
        // This is the **door**: a process that had already begun teardown when
        // the request arrived refuses it before authenticating, before reading
        // a body, before anything. The latch thrown *during* one of those is
        // the dispatch check's business and has its own test
        // (`a_latch_thrown_while_the_body_uploads_starts_no_work`); what this
        // pins is that a latched process serves a perfectly good key nothing at
        // all, and starts no billed work doing it.
        let (mock, core, _dir) = core_for(MockConfig {
            chat: ChatBehavior::OkBlocking,
            ..Default::default()
        });
        with_account(&core);
        let key = armed(&core);
        let core = Arc::new(core);
        let runtime = core.runtime();

        let shutdown = Shutdown::default();
        shutdown.latch();
        let answer = runtime.block_on(async {
            use tokio::io::{AsyncReadExt, AsyncWriteExt};
            let (client, server) = tokio::io::duplex(64 * 1024);
            let serving = tokio::spawn(http::serve_connection(
                Arc::clone(&core),
                server,
                shutdown.clone(),
            ));
            let (mut reader, mut writer) = tokio::io::split(client);
            let request = post(
                "/v1/responses",
                &key,
                &format!(r#"{{"model":"{MODEL}","input":[{{"role":"user","content":"hi"}}]}}"#),
            );
            writer.write_all(request.as_bytes()).await.expect("write");
            writer.flush().await.expect("flush");
            let mut raw = Vec::new();
            reader.read_to_end(&mut raw).await.expect("read");
            let _ = serving.await;
            String::from_utf8_lossy(&raw).to_string()
        });
        assert!(answer.contains("503"), "{answer}");
        assert_eq!(
            mock.chat_hits(),
            0,
            "nothing went upstream, so nothing was billed"
        );
    });
}

#[test]
fn the_surface_is_stateless_inference_and_nothing_else() {
    run(|| {
        let (_mock, core, _dir) = core_for(MockConfig::default());
        let key = armed(&core);
        let core = Arc::new(core);
        let runtime = core.runtime();

        // Everything the app *has* that is not stateless inference has no
        // route here, and that is a capability statement rather than a gap.
        for path in [
            "/v1/spaces",
            "/v1/account",
            "/v1/wallet/credentials",
            "/v1/embeddings",
            "/v1/messages/count_tokens",
            "/v1/messages/batches",
            "/",
        ] {
            let (status, _) = runtime.block_on(exchange(&core, &get(path, Some(&key))));
            assert_eq!(status, 404, "`{path}` must not be reachable");
        }
    });
}

// ---------------------------------------------------------------------------
// What the proxy offers
// ---------------------------------------------------------------------------

#[test]
fn only_the_backends_the_reader_ticked_are_offered() {
    run(|| {
        let (_mock, core, _dir) = core_for(MockConfig::default());
        // A key, but nothing exposed yet.
        let key = core
            .runtime()
            .block_on(core.create_proxy_key("a tool".into()))
            .expect("mint")
            .key;
        let core = Arc::new(core);
        let runtime = core.runtime();

        let (status, body) = runtime.block_on(exchange(&core, &get("/v1/models", Some(&key))));
        assert_eq!(status, 200);
        let listing: serde_json::Value = serde_json::from_str(&body).expect("json");
        assert_eq!(
            listing["data"].as_array().map(|a| a.len()),
            Some(0),
            "an empty exposure set offers nothing: {body}"
        );

        // Naming a model anyway is refused by name, ahead of everything.
        let (status, body) = runtime.block_on(exchange(
            &core,
            &post(
                "/v1/responses",
                &key,
                &format!(r#"{{"model":"{MODEL}","input":[{{"role":"user","content":"hi"}}]}}"#),
            ),
        ));
        assert_eq!(status, 404, "{body}");
        assert!(body.contains("model_not_found"), "{body}");

        // Ticking the backend is what makes it reachable.
        runtime
            .block_on(core.set_proxy_backend_exposed("eidola".into(), true))
            .expect("expose");
        let (status, body) = runtime.block_on(exchange(&core, &get("/v1/models", Some(&key))));
        assert_eq!(status, 200);
        assert!(body.contains(MODEL), "{body}");
    });
}

/// **A model's limits are published where its backend publishes them, and are
/// absent where it does not**, in the listing and in a single model's entry
/// alike, for Eidola's models and an external server's.
#[test]
fn a_models_known_limits_are_published_and_unknown_ones_are_absent() {
    run(|| {
        for (output, pinned) in [(Some(4_096), false), (None, false), (Some(4_096), true)] {
            let (mock, core, _dir) = core_for(MockConfig {
                declared_max_output: output,
                ..MockConfig::default()
            });
            armed(&core);
            let key = external_key(&core, &mock);
            if pinned {
                core.runtime().block_on(async {
                    core.add_backend(eidola_app_core::NewBackend {
                        id: "pinned".into(),
                        kind: eidola_app_core::BackendKind::OpenAi,
                        display_name: "Pinned".into(),
                        base_url: Some(mock.base_url.clone()),
                        api_key: None,
                        model_overrides: Some(vec![MODEL.into()]),
                    })
                    .await
                    .expect("add");
                    core.set_proxy_backend_exposed("pinned".into(), true)
                        .await
                        .expect("expose");
                });
            }
            let core = Arc::new(core);
            let ask = |path: &str| -> serde_json::Value {
                let (status, body) = core
                    .runtime()
                    .block_on(exchange(&core, &get(path, Some(&key))));
                assert_eq!(status, 200, "{body}");
                serde_json::from_str(&body).expect("json")
            };
            let listing = ask("/v1/models");
            let mut expected = vec![
                (MODEL.to_string(), Some(8_192), output),
                (format!("{MODEL}@acme"), Some(8_192), output),
            ];
            if pinned {
                expected.push((format!("{MODEL}@pinned"), None, None));
            }
            for (id, context, output) in expected {
                let listed = listing["data"]
                    .as_array()
                    .expect("a list")
                    .iter()
                    .find(|m| m["id"] == *id)
                    .unwrap_or_else(|| panic!("{id} is offered: {listing}"))
                    .clone();
                let single = ask(&format!("/v1/models/{id}"));
                for entry in [listed, single] {
                    for (name, tokens) in
                        [("context_length", context), ("max_output_tokens", output)]
                    {
                        assert_eq!(
                            entry.get(name).cloned(),
                            tokens.map(serde_json::Value::from),
                            "{name} of {id}: {entry}"
                        );
                    }
                }
            }
        }
    });
}

/// **A model its gateway lists with nothing serving it is neither offered nor
/// sent.** The proxy's listing leaves it out, as it leaves out an engine that
/// is not running, and a tool that names it anyway is refused `503` before
/// any hold, recorded like every refusal before sending, and its refusals
/// announce the gateway's catalog once (`Change::Catalog`) so a picker reads
/// it again, while the listings announce nothing; once the gateway serves it
/// again, it is offered again.
#[test]
fn a_model_with_nothing_serving_it_is_neither_offered_nor_sent() {
    run(|| {
        let unavailable = chat_harness::catalog_omissions();
        unavailable.lock().expect("unavailable").push(MODEL.into());
        let (mock, core, _dir) = core_for(MockConfig {
            catalog_unavailable: unavailable.clone(),
            ..MockConfig::default()
        });
        with_account(&core);
        let key = armed(&core);
        let core = Arc::new(core);
        let mut changes = core.subscribe_changes();
        let catalog_changes = |rx: &mut tokio::sync::broadcast::Receiver<ChangeEvent>| {
            let mut out = Vec::new();
            while let Ok(event) = rx.try_recv() {
                if matches!(event.change, Change::Catalog(_)) {
                    out.push(event.change);
                }
            }
            out
        };
        let offered = |core: &Arc<AppCore>| -> Vec<String> {
            let (status, body) = core
                .runtime()
                .block_on(exchange(core, &get("/v1/models", Some(&key))));
            assert_eq!(status, 200, "{body}");
            let listing: serde_json::Value = serde_json::from_str(&body).expect("json");
            listing["data"]
                .as_array()
                .expect("a list")
                .iter()
                .map(|m| m["id"].as_str().expect("an id").to_string())
                .collect()
        };

        let listed = offered(&core);
        assert!(!listed.is_empty(), "the other models are still offered");
        assert!(!listed.iter().any(|id| id == MODEL), "{listed:?}");
        // Asked for by name, it is unavailable, not unknown.
        let (status, body) = core.runtime().block_on(exchange(
            &core,
            &get(&format!("/v1/models/{MODEL}"), Some(&key)),
        ));
        assert_eq!(status, 503, "{body}");
        assert!(body.contains("model_not_available"), "{body}");
        assert_eq!(
            catalog_changes(&mut changes),
            [],
            "a listing is not a refusal"
        );

        for (status, body) in ask_both_ways(&core, &key, MODEL) {
            assert_eq!(status, 503, "{body}");
            assert!(body.contains("model_not_available"), "{body}");
            assert!(body.contains(MODEL), "named back to the tool: {body}");
        }
        assert_eq!(mock.chat_hits(), 0, "nothing reached the upstream");
        assert_refused_before_sending(&core, 2, MODEL);
        assert_eq!(
            catalog_changes(&mut changes),
            [Change::Catalog("eidola".into())],
            "two refusals at one gateway, one announcement naming it"
        );

        unavailable.lock().expect("unavailable").clear();
        assert!(offered(&core).iter().any(|id| id == MODEL));
        let (status, body) = core.runtime().block_on(exchange(
            &core,
            &get(&format!("/v1/models/{MODEL}"), Some(&key)),
        ));
        assert_eq!(status, 200, "{body}");
    });
}

#[test]
fn only_loaded_means_a_request_cannot_start_an_engine() {
    run(|| {
        let (_mock, core, _dir) = core_for(MockConfig::default());
        let key = core.runtime().block_on(async {
            core.set_proxy_backend_exposed("local".to_string(), true)
                .await
                .expect("expose local");
            core.create_proxy_key("a tool".to_string())
                .await
                .expect("mint")
                .key
        });
        let core = Arc::new(core);
        let runtime = core.runtime();

        // **The exposure setting is a permission to start an engine**, so it is
        // enforced where the engine would start and not only in the listing: a
        // tool that names a model the listing withheld must not be able to
        // start it anyway.
        let (status, body) = runtime.block_on(exchange(
            &core,
            &post(
                "/v1/responses",
                &key,
                r#"{"model":"nothing-loaded@local","input":[{"role":"user","content":"hi"}]}"#,
            ),
        ));
        assert_eq!(status, 404, "{body}");
        assert!(body.contains("model_not_found"), "{body}");
    });
}

// ---------------------------------------------------------------------------
// A proxied turn
// ---------------------------------------------------------------------------

/// REGRESSION: **a flat-priced model is held at its flat price, blocking and
/// streaming.**
///
/// The route copied the catalog's token rates and dropped `per_request`, so a
/// model the server prices per request — zero token rates, the price flat — was
/// refused locally as a zero charge; with nonzero rates it would have held a
/// sum the server's own worst case does not compute and been refused there.
/// The hold is read off the spend proof that reached the wire.
/// The Record's completion rows, newest first.
fn completion_rows(core: &AppCore) -> Vec<eidola_app_core::RequestInfo> {
    core.runtime()
        .block_on(core.list_requests(50, 0))
        .expect("record")
        .into_iter()
        .filter(|r| is_ask(&r.path))
        .collect()
}

/// Ask for one completion, blocking and then streaming, and return what each
/// was answered with.
fn ask_both_ways(core: &Arc<AppCore>, key: &str, model: &str) -> [(u16, String); 2] {
    [false, true].map(|stream| {
        core.runtime().block_on(exchange(
            core,
            &post(
                "/v1/responses",
                key,
                &format!(
                    r#"{{"model":"{model}","input":[{{"role":"user","content":"hi"}}],"stream":{stream}}}"#
                ),
            ),
        ))
    })
}

/// Assert that both transports answer an upstream's refusal with its status,
/// this `type` and `code`, and a message that has `said` in it.
#[track_caller]
fn assert_refusal(
    core: &Arc<AppCore>,
    key: &str,
    model: &str,
    (status, error): (u16, &str),
    (kind, code, said): (&str, Option<&str>, &str),
) {
    for (stream, (answered, body)) in ask_both_ways(core, key, model).into_iter().enumerate() {
        let case = format!("{status} {error}, stream {stream}: {body}");
        assert_eq!(answered, status, "{case}");
        let body: serde_json::Value = serde_json::from_str(&body).expect("json");
        assert_eq!(body["error"]["type"], kind, "{case}");
        assert_eq!(body["error"]["code"], serde_json::json!(code), "{case}");
        let message = body["error"]["message"].as_str().expect("a message");
        assert!(message.contains(said), "{case}");
        assert!(!message.contains("SECRET"), "{case}");
    }
}

/// **An Eidola server's refusal of the caller's own request keeps its code, on
/// either transport**, and one about the payment or the declared cache prefix
/// says neither, in its code or its message. The Record keeps the answer.
#[test]
fn an_eidola_refusal_carries_only_the_codes_about_the_request() {
    const REFUSED: &str = "the model's server refused this request";
    run(|| {
        for (status, error, kind, code, said) in [
            (
                400,
                r#"{"message":"too long","type":"context_length_exceeded","code":null}"#,
                "invalid_request_error",
                Some("context_length_exceeded"),
                "too long",
            ),
            (
                413,
                r#"{"message":"too big","type":"request_too_large","code":null}"#,
                "invalid_request_error",
                Some("request_too_large"),
                "too big",
            ),
            (
                410,
                r#"{"message":"gone","type":"model_retired","code":null}"#,
                "invalid_request_error",
                Some("model_retired"),
                "gone",
            ),
            (
                400,
                r#"{"message":"bad","type":"invalid_request_error","code":null}"#,
                "invalid_request_error",
                None,
                "bad",
            ),
            (
                402,
                r#"{"message":"SECRET 5 credits","type":"insufficient_balance","code":null}"#,
                "server_error",
                None,
                REFUSED,
            ),
            (
                409,
                r#"{"message":"SECRET spent","type":"conflict","code":null}"#,
                "server_error",
                None,
                REFUSED,
            ),
            (
                409,
                r#"{"message":"SECRET prefix","type":"cached_prefix_missing","code":null}"#,
                "server_error",
                None,
                REFUSED,
            ),
            (
                409,
                r#"{"message":"SECRET prefix","type":"prompt_budget_exceeded","code":null}"#,
                "server_error",
                None,
                REFUSED,
            ),
            (
                401,
                r#"{"message":"SECRET proof","type":"authentication_error","code":null}"#,
                "server_error",
                None,
                REFUSED,
            ),
            // A type no rule names is not a code, and neither is what a
            // gateway might say in `code`.
            (
                503,
                r#"{"message":"busy","type":"some_new_type","code":"some_code"}"#,
                "server_error",
                None,
                "busy",
            ),
        ] {
            let (_mock, core, _dir) = core_for(MockConfig {
                chat: ChatBehavior::Refusal(status, error),
                ..MockConfig::default()
            });
            with_account(&core);
            let key = armed(&core);
            let core = Arc::new(core);
            assert_refusal(&core, &key, MODEL, (status, error), (kind, code, said));
            for row in completion_rows(&core) {
                let detail = core
                    .runtime()
                    .block_on(core.request_detail(row.id.clone()))
                    .expect("detail")
                    .expect("a recorded row");
                let recorded = String::from_utf8(detail.response_body.unwrap_or_default());
                let kind =
                    serde_json::from_str::<serde_json::Value>(error).unwrap()["type"].clone();
                assert!(
                    recorded.unwrap().contains(kind.as_str().unwrap()),
                    "the Record keeps {error}"
                );
            }
        }
    });
}

/// **An external server's own code reaches the caller**, on either transport:
/// where it is a code, and is not that server refusing this machine's key,
/// which the caller would read as its own refused.
#[test]
fn an_external_refusal_carries_its_servers_code() {
    run(|| {
        for (status, error, kind, code) in [
            (
                400,
                r#"{"message":"m","type":"invalid_request_error","code":"context_length_exceeded"}"#,
                "invalid_request_error",
                Some("context_length_exceeded"),
            ),
            (
                400,
                r#"{"message":"m","type":"exceed_context_size_error","code":400}"#,
                "invalid_request_error",
                Some("context_length_exceeded"),
            ),
            (
                429,
                r#"{"message":"m","type":"tokens","code":"rate_limit_exceeded"}"#,
                "rate_limit_error",
                Some("rate_limit_exceeded"),
            ),
            (
                429,
                r#"{"message":"m","type":"insufficient_quota","code":"insufficient_quota"}"#,
                "insufficient_quota",
                Some("insufficient_quota"),
            ),
            (
                401,
                r#"{"message":"m","type":"invalid_request_error","code":"invalid_api_key"}"#,
                "server_error",
                None,
            ),
            (
                400,
                r#"{"message":"m","code":"invalid_api_key"}"#,
                "invalid_request_error",
                None,
            ),
            (
                400,
                r#"{"message":"m","code":"not a code"}"#,
                "invalid_request_error",
                None,
            ),
            (
                400,
                r#"{"message":"m","code":""}"#,
                "invalid_request_error",
                None,
            ),
            (
                500,
                r#"{"message":"m","type":"server_error"}"#,
                "server_error",
                None,
            ),
        ] {
            let (mock, core, _dir) = core_for(MockConfig {
                chat: ChatBehavior::Refusal(status, error),
                ..MockConfig::default()
            });
            let key = external_key(&core, &mock);
            let core = Arc::new(core);
            let model = format!("{MODEL}@acme");
            assert_refusal(&core, &key, &model, (status, error), (kind, code, "m"));
        }
    });
}

/// Every row a refusal before sending must be: one per ask, attached to no
/// transport and no credential, saying it was refused before anything left.
#[track_caller]
fn assert_refused_before_sending(core: &AppCore, asks: usize, model: &str) {
    let rows = completion_rows(core);
    assert_eq!(
        rows.len(),
        asks,
        "one row per refused completion, blocking and streaming alike: {rows:#?}"
    );
    for row in rows {
        assert_eq!(row.response_status, None, "nothing was sent: {row:?}");
        assert_eq!(row.transport, None, "no transport carried it: {row:?}");
        assert_eq!(row.credential_nonce, None, "nothing was spent: {row:?}");
        let error = row.error.clone().unwrap_or_default();
        assert!(
            error.contains("refused before anything was sent"),
            "the row says what happened: {error}"
        );
        let detail = core
            .runtime()
            .block_on(core.request_detail(row.id.clone()))
            .expect("detail")
            .expect("a recorded row");
        let body =
            String::from_utf8_lossy(detail.request_body.as_deref().unwrap_or_default()).to_string();
        assert!(
            body.contains(model),
            "the row keeps what the tool asked for: {body}"
        );
    }
}

/// REGRESSION: **a completion refused before it is sent is still in the
/// Record.**
///
/// Every exit between authentication and the first recorded exchange was a
/// bare `?` — target resolution, the route's opening, the hold — so a tool
/// that asked and was refused left nothing behind, while the Record's own
/// contract is one row per proxied completion. One door now records whatever
/// the preflight refuses; these are its exits from each stage, both
/// transports.
#[test]
fn a_completion_refused_before_sending_is_still_recorded() {
    // Resolution: a backend the reader never exposed.
    run(|| {
        let (_mock, core, _dir) = core_for(MockConfig::default());
        with_account(&core);
        let key = armed(&core);
        let core = Arc::new(core);
        for (status, body) in ask_both_ways(&core, &key, "nothing@local") {
            assert_eq!(status, 404, "{body}");
        }
        assert_refused_before_sending(&core, 2, "nothing@local");
    });

    // The route's opening: an exposed engine backend this proxy may not start.
    run(|| {
        let (_mock, core, _dir) = core_for(MockConfig::default());
        let key = core.runtime().block_on(async {
            core.set_proxy_backend_exposed("local".to_string(), true)
                .await
                .expect("expose local");
            core.create_proxy_key("a tool".to_string())
                .await
                .expect("mint")
                .key
        });
        let core = Arc::new(core);
        for (status, body) in ask_both_ways(&core, &key, "nothing-loaded@local") {
            assert_eq!(status, 404, "{body}");
        }
        assert_refused_before_sending(&core, 2, "nothing-loaded@local");
    });

    // The hold: a billed route with no account to spend from.
    run(|| {
        let (mock, core, _dir) = core_for(MockConfig::default());
        let key = armed(&core);
        let core = Arc::new(core);
        for (status, body) in ask_both_ways(&core, &key, MODEL) {
            assert!(status >= 400, "{status} {body}");
        }
        assert_eq!(mock.chat_hits(), 0, "nothing reached the upstream");
        assert_refused_before_sending(&core, 2, MODEL);
    });
}

/// **The proxy keeps its ceiling and does not continue.** A proxied
/// completion that names no ceiling asks for the model's whole declared
/// limit, not a rung of the ladder turns use, and an answer that stops there
/// is the caller's to continue: one request, answered as the upstream
/// answered it.
#[test]
fn a_proxied_completion_is_neither_laddered_nor_continued() {
    run(|| {
        let (mock, core, _dir) = core_for(MockConfig {
            chat: ChatBehavior::LongAnswer {
                requests: 3,
                fail_at: None,
            },
            declared_max_output: Some(65_536),
            context_length: Some(262_144),
            ..Default::default()
        });
        with_account(&core);
        let key = armed(&core);
        let core = Arc::new(core);
        let runtime = core.runtime();
        let (status, body) = runtime.block_on(exchange(
            &core,
            &post(
                "/v1/responses",
                &key,
                &format!(r#"{{"model":"{MODEL}","input":[{{"role":"user","content":"hello"}}]}}"#),
            ),
        ));
        assert_eq!(status, 200, "{body}");
        let answer: serde_json::Value = serde_json::from_str(&body).expect("json");
        assert_eq!(answer["status"], "incomplete", "{body}");
        assert_eq!(
            answer["incomplete_details"]["reason"], "max_output_tokens",
            "{body}"
        );
        let bodies = mock.chat_bodies();
        assert_eq!(bodies.len(), 1, "not continued");
        assert_eq!(bodies[0]["max_completion_tokens"], 65_536);
        assert_eq!(mock.hold_mismatches(), 0);
    });
}

#[test]
fn a_flat_priced_model_is_held_at_its_flat_price() {
    run(|| {
        let (mock, core, _dir) = core_for(MockConfig {
            chat: ChatBehavior::OkBlocking,
            list_flat_model: true,
            ..Default::default()
        });
        with_account(&core);
        let key = armed(&core);
        let core = Arc::new(core);
        let runtime = core.runtime();

        let (status, body) = runtime.block_on(exchange(
            &core,
            &post(
                "/v1/responses",
                &key,
                &format!(
                    r#"{{"model":"{FLAT_MODEL}","input":[{{"role":"user","content":"hello"}}]}}"#
                ),
            ),
        ));
        assert_eq!(status, 200, "a flat price is not a zero charge: {body}");
        assert_eq!(
            mock.chat_charges(),
            vec![Some(chat_harness::REQUEST_FEE + FLAT_PRICE as u128)],
            "the hold is the request fee and the flat price, whatever the request holds"
        );
    });
}

/// **A hold past what the wallet and one denomination pay is the request's
/// problem, refused before anything is issued.** On MiMo's rates in a window
/// wider than MiMo's a long prompt holds about 1.4 denominations and the wallet is empty: paying it
/// would need an issuance sized to the request. The tool is answered `400`
/// with a code it can act on (a smaller request), not the funding refusal no
/// balance would lift, and the figures stay home; nothing reached the account
/// surface or the upstream, and the Record still keeps the refused request.
#[test]
fn a_hold_past_one_denomination_is_refused_as_the_requests_problem() {
    run(|| {
        let (mock, core, _dir) = core_for(MockConfig {
            mimo_priced: true,
            context_length: Some(chat_harness::WIDE_CONTEXT_LENGTH),
            ..Default::default()
        });
        with_account(&core);
        let key = armed(&core);
        let core = Arc::new(core);
        let prompt = "x".repeat(2_400_000);
        let (status, body) = core.runtime().block_on(exchange(
            &core,
            &post(
                "/v1/responses",
                &key,
                &format!(
                    r#"{{"model":"{MODEL}","input":[{{"role":"user","content":"{prompt}"}}]}}"#
                ),
            ),
        ));
        assert_eq!(status, 400, "{body}");
        assert!(body.contains("request_too_large"), "{body}");
        assert!(body.contains("invalid_request_error"), "{body}");
        assert!(
            !body.contains("1000000") && !body.contains("credits"),
            "no figures reach the tool: {body}"
        );
        assert_eq!(mock.issuance_requests(), 0, "nothing was issued");
        assert_eq!(mock.chat_hits(), 0, "nothing reached the upstream");
        // The Record keeps the refusal; the long body is kept truncated, so
        // the row is checked without reading it back.
        let rows = completion_rows(&core);
        assert_eq!(rows.len(), 1, "{rows:#?}");
        assert_eq!(rows[0].response_status, None, "nothing was sent");
        assert_eq!(rows[0].credential_nonce, None, "nothing was spent");
    });
}

/// **A request its model's renderer refuses is refused before anything is
/// spent**, by the rules the model's node refuses by
/// (`eidola_common::prompt_rules`), read from the architecture its catalog row
/// names (here Qwen3.5): a `system` message after the first, a conversation
/// holding no user's query, a replayed tool call whose arguments are no
/// object, and a reasoning continued with reasoning turned off. Each is answered `400` naming the
/// member in `param`, blocking and streaming alike, with no credential issued
/// and no completion sent, and the Record keeps it. A setting the model
/// renders is sent, in the members the gateway reads.
#[test]
fn a_request_its_models_renderer_refuses_is_refused_before_paying() {
    run(|| {
        let (mock, core, _dir) = core_for(MockConfig {
            chat: ChatBehavior::OkBlocking,
            declared_architecture: Some("Qwen35Dense2B"),
            ..Default::default()
        });
        with_account(&core);
        let key = armed(&core);
        let core = Arc::new(core);
        set_strict(&core, true);
        let asked = serde_json::json!([{"role": "user", "content": "hi"}]);
        let refused = [
            (
                serde_json::json!([
                    {"role": "user", "content": "hi"},
                    {"role": "system", "content": "be brief"},
                    {"role": "user", "content": "again"},
                ]),
                serde_json::json!({}),
                "input[1]",
            ),
            (
                serde_json::json!([
                    {"role": "system", "content": "be brief"},
                    {"role": "user", "content": "<tool_response>42</tool_response>"},
                ]),
                serde_json::json!({}),
                "input",
            ),
            (
                serde_json::json!([
                    {"role": "user", "content": "hi"},
                    {"type": "function_call", "call_id": "c", "name": "f", "arguments": "[]"},
                    {"type": "function_call_output", "call_id": "c", "output": "r"},
                ]),
                serde_json::json!({}),
                "input[1].arguments",
            ),
            (
                serde_json::json!([
                    {"role": "user", "content": "hi"},
                    {"type": "reasoning", "status": "incomplete",
                     "content": [{"type": "reasoning_text", "text": "Let me"}]},
                ]),
                serde_json::json!({"reasoning": {"effort": "none"}}),
                "reasoning.effort",
            ),
        ];
        for (messages, extra, param) in &refused {
            for stream in [false, true] {
                let mut extra = extra.clone();
                extra["stream"] = serde_json::json!(stream);
                let body = completion_body(messages, extra);
                let (status, answer) = core
                    .runtime()
                    .block_on(exchange(&core, &post("/v1/responses", &key, &body)));
                assert_eq!(status, 400, "{answer}");
                let error: serde_json::Value = serde_json::from_str(&answer).expect("json");
                assert_eq!(error["error"]["param"], *param, "{answer}");
                assert_eq!(error["error"]["code"], "unsupported_value", "{answer}");
            }
        }
        assert_eq!(mock.issuance_requests(), 0, "no credential was issued");
        assert_eq!(mock.chat_hits(), 0, "no completion reached the upstream");
        let rows = completion_rows(&core);
        assert_eq!(rows.len(), 2 * refused.len(), "{rows:#?}");
        assert!(
            rows.iter()
                .all(|row| row.response_status.is_none() && row.credential_nonce.is_none()),
            "{rows:#?}"
        );
        // A level outside OpenAI's, and the switches other APIs have for it, are
        // refused the same way.
        for (extra, param, code) in [
            (
                serde_json::json!({"reasoning": {"effort": "max"}}),
                "reasoning.effort",
                "invalid_value",
            ),
            (
                serde_json::json!({"enable_thinking": true}),
                "enable_thinking",
                "unsupported_value",
            ),
            (
                serde_json::json!({"chat_template_kwargs": {"preserve_thinking": false}}),
                "chat_template_kwargs",
                "unsupported_value",
            ),
        ] {
            let body = completion_body(&asked, extra);
            let (status, answer) = core
                .runtime()
                .block_on(exchange(&core, &post("/v1/responses", &key, &body)));
            assert_eq!(status, 400, "{answer}");
            let error: serde_json::Value = serde_json::from_str(&answer).expect("json");
            assert_eq!(error["error"]["param"], param, "{answer}");
            assert_eq!(error["error"]["code"], code, "{answer}");
        }
        assert_eq!(mock.issuance_requests(), 0, "no credential was issued");
        assert_eq!(mock.chat_hits(), 0, "no completion reached the upstream");
        // A setting Qwen3.5 renders is sent as the gateway reads it.
        let extra = serde_json::json!({"reasoning": {"effort": "low", "summary": "auto"}});
        complete(&core, &key, &completion_body(&asked, extra));
        let sent = mock.chat_bodies().pop().expect("sent");
        assert_eq!(sent["reasoning_effort"], "low", "{sent}");
        assert!(sent.get("reasoning").is_none(), "{sent}");
        // A later system message, refused under a key that refuses what cannot
        // be honored, is said as the user's under any other.
        set_strict(&core, false);
        complete(
            &core,
            &key,
            &completion_body(&refused[0].0, refused[0].1.clone()),
        );
        let sent = mock.chat_bodies().pop().expect("sent");
        assert!(
            sent["messages"]
                .as_array()
                .unwrap()
                .iter()
                .all(|m| m["role"] == "user")
        );
        assert_eq!(sent["messages"][1]["content"], "be brief", "{sent}");
    });
}

/// **Every hosted format honors a stop sequence**, Qwen4's (whose answers
/// its node parses from token ids) included: a request carrying `stop` is
/// sent with it as given.
#[test]
fn a_stop_sequence_is_sent_to_qwen4() {
    run(|| {
        let (mock, core, _dir) = core_for(MockConfig {
            chat: ChatBehavior::OkBlocking,
            declared_architecture: Some("Qwen4Moe35BA3B"),
            ..Default::default()
        });
        with_account(&core);
        let key = armed(&core);
        let core = Arc::new(core);
        let asked = serde_json::json!([{"role": "user", "content": "hi"}]);
        for stop in [serde_json::json!("END"), serde_json::json!(["END", "\n"])] {
            let answer = complete(
                &core,
                &key,
                &completion_body(&asked, serde_json::json!({"stop": stop})),
            );
            assert!(answer["status"] == "completed", "{answer}");
            let sent = mock.chat_bodies();
            let sent = sent.last().expect("sent");
            assert_eq!(sent["stop"], stop, "{sent}");
        }
    });
}

/// **A thinking setting goes only where it applies.** An external
/// OpenAI-compatible backend is sent the caller's `reasoning.effort` as its own
/// API's `reasoning_effort`, for its reader to judge; an Eidola route whose
/// catalog row names no architecture takes none. `enable_thinking`, no member
/// of either API, is refused before anything is sent.
#[test]
fn a_thinking_setting_goes_only_where_it_applies() {
    run(|| {
        let (mock, core, _dir) = core_for(MockConfig {
            chat: ChatBehavior::OkBlocking,
            ..Default::default()
        });
        let key = external_key(&core, &mock);
        let core = Arc::new(core);
        let asked = serde_json::json!([{"role": "user", "content": "hi"}]);
        let body = |extra: serde_json::Value| {
            let mut body: serde_json::Value =
                serde_json::from_str(&completion_body(&asked, extra)).unwrap();
            body["model"] = serde_json::json!("m@acme");
            body.to_string()
        };
        let answer = complete(
            &core,
            &key,
            &body(serde_json::json!({"reasoning": {"effort": "max"}})),
        );
        assert!(answer["status"] == "completed", "{answer}");
        let sent = mock.chat_bodies();
        assert_eq!(sent.last().expect("sent")["reasoning_effort"], "max");
        for extra in [
            serde_json::json!({"enable_thinking": false}),
            serde_json::json!({"enable_thinking": true}),
        ] {
            let (status, answer) = core
                .runtime()
                .block_on(exchange(&core, &post("/v1/responses", &key, &body(extra))));
            assert_eq!(status, 400, "{answer}");
            let error: serde_json::Value = serde_json::from_str(&answer).expect("json");
            assert_eq!(error["error"]["param"], "enable_thinking", "{answer}");
        }
        assert_eq!(mock.chat_bodies().len(), 1, "nothing more was sent");

        let (mock, core, _dir) = core_for(MockConfig {
            chat: ChatBehavior::OkBlocking,
            declared_architecture: None,
            ..Default::default()
        });
        with_account(&core);
        let key = armed(&core);
        let core = Arc::new(core);
        for (extra, param) in [
            (
                serde_json::json!({"reasoning": {"effort": "low"}}),
                "reasoning.effort",
            ),
            (
                serde_json::json!({"enable_thinking": true}),
                "enable_thinking",
            ),
        ] {
            let body = completion_body(&asked, extra);
            let (status, answer) = core
                .runtime()
                .block_on(exchange(&core, &post("/v1/responses", &key, &body)));
            assert_eq!(status, 400, "{answer}");
            let error: serde_json::Value = serde_json::from_str(&answer).expect("json");
            assert_eq!(error["error"]["param"], param, "{answer}");
        }
        assert_eq!(mock.issuance_requests(), 0, "no credential was issued");
        assert_eq!(mock.chat_hits(), 0, "no completion reached the upstream");
    });
}

/// The proxy key `core`'s only key, by id.
fn only_key_id(core: &AppCore) -> String {
    core.runtime()
        .block_on(core.proxy_keys())
        .expect("keys")
        .into_iter()
        .next()
        .expect("a key")
        .id
}

/// Set whether `core`'s only key refuses unknown members.
fn set_strict(core: &AppCore, strict: bool) {
    let id = only_key_id(core);
    assert!(
        core.runtime()
            .block_on(core.set_proxy_key_strict_fields(id, strict))
            .expect("set")
    );
}

/// **What the gateway would refuse after verifying a spend is refused here
/// first, for free**: the body the proxy would send an Eidola route is read
/// by the gateway's own request type and held to its subset, and a member no
/// route honors is refused at any value that would change the answer, under
/// any key. Each names its member, and nothing is issued, spent or sent.
#[test]
fn a_body_the_gateway_would_refuse_is_refused_before_paying() {
    run(|| {
        let (mock, core, _dir) = core_for(MockConfig {
            chat: ChatBehavior::OkBlocking,
            ..Default::default()
        });
        with_account(&core);
        let key = armed(&core);
        let core = Arc::new(core);
        let user = serde_json::json!({"role": "user", "content": "hi"});
        let refused = [
            (
                serde_json::json!([{"role": "critic", "content": "be brief"}, user]),
                serde_json::json!({}),
                "input[0].role",
                "invalid_value",
            ),
            (
                serde_json::json!([{"role": "user", "content": [
                    {"type": "input_image", "image_url": "https://example.invalid/a.png"}
                ]}]),
                serde_json::json!({}),
                "input[0].content[0]",
                "unsupported_value",
            ),
            (
                serde_json::json!([user]),
                serde_json::json!({"tools": [
                    {"type": "function", "name": "f", "strict": true}
                ]}),
                "tools[0].strict",
                "unsupported_value",
            ),
            (
                serde_json::json!([user]),
                serde_json::json!({"tool_choice": "required", "tools": [
                    {"type": "function", "name": "f"}
                ]}),
                "tool_choice",
                "unsupported_value",
            ),
            (
                serde_json::json!([user]),
                serde_json::json!({"temperature": -1}),
                "temperature",
                "invalid_value",
            ),
            (
                serde_json::json!([user]),
                serde_json::json!({"n": 2}),
                "n",
                "unsupported_value",
            ),
            (
                serde_json::json!([user]),
                serde_json::json!({"seed": -1}),
                "seed",
                "invalid_value",
            ),
            (
                serde_json::json!([user]),
                serde_json::json!({"top_k": -2}),
                "top_k",
                "invalid_value",
            ),
            (
                serde_json::json!([user]),
                serde_json::json!({"min_p": 1.5}),
                "min_p",
                "invalid_value",
            ),
            (
                serde_json::json!([user]),
                serde_json::json!({"text": {"format": {"type": "json_object"}}}),
                "text.format",
                "unsupported_value",
            ),
            (
                serde_json::json!([user]),
                serde_json::json!({"max_output_tokens": 0}),
                "max_output_tokens",
                "invalid_value",
            ),
        ];
        for (messages, extra, param, code) in &refused {
            for stream in [false, true] {
                let mut extra = extra.clone();
                extra["stream"] = serde_json::json!(stream);
                let body = completion_body(messages, extra);
                let (status, answer) = core
                    .runtime()
                    .block_on(exchange(&core, &post("/v1/responses", &key, &body)));
                assert_eq!(status, 400, "{answer}");
                let error: serde_json::Value = serde_json::from_str(&answer).expect("json");
                assert_eq!(error["error"]["param"], *param, "{answer}");
                assert_eq!(error["error"]["code"], *code, "{answer}");
            }
        }
        assert_eq!(mock.issuance_requests(), 0, "no credential was issued");
        assert_eq!(mock.chat_hits(), 0, "no completion reached the upstream");
        assert!(
            completion_rows(&core)
                .iter()
                .all(|row| row.response_status.is_none() && row.credential_nonce.is_none()),
        );

        // At the values that change nothing, the same members are dropped.
        let answer = complete(
            &core,
            &key,
            &completion_body(
                &serde_json::json!([user]),
                serde_json::json!({"n": 1, "seed": null, "text": {"format": {"type": "text"}},
                                   "logit_bias": {}, "presence_penalty": 0}),
            ),
        );
        assert!(answer["status"] == "completed", "{answer}");
        let sent = mock.chat_bodies();
        assert_eq!(sent.len(), 1);
        for member in ["n", "seed", "text", "logit_bias", "presence_penalty"] {
            assert!(sent[0].get(member).is_none(), "{}", sent[0]);
        }
        assert_eq!(mock.contract_refusals(), Vec::<String>::new());
    });
}

/// **A seed is honored where it applies.** An Eidola route forwards the
/// caller's seed as sent (the gateway and its node draw the answer from it);
/// a local route refuses one its `llama-server` would not take as that seed
/// before any engine is started, and a seed it takes passes that check.
#[test]
fn a_seed_reaches_the_route_that_honors_it() {
    run(|| {
        let (mock, core, dir) = core_for(MockConfig {
            chat: ChatBehavior::OkBlocking,
            ..Default::default()
        });
        with_account(&core);
        exiting_local_engine(&core, dir.path());
        let key = armed(&core);
        let core = Arc::new(core);
        let user = serde_json::json!({"role": "user", "content": "hi"});
        for stream in [false, true] {
            let body = completion_body(
                &serde_json::json!([user]),
                serde_json::json!({"seed": 9_007_199_254_740_993_u64, "stream": stream}),
            );
            let (status, answer) = core
                .runtime()
                .block_on(exchange(&core, &post("/v1/responses", &key, &body)));
            assert_eq!(status, 200, "{answer}");
            let sent = mock.chat_bodies();
            assert_eq!(
                sent.last().unwrap()["seed"],
                serde_json::json!(9_007_199_254_740_993_u64),
                "the integer is forwarded exactly: {}",
                sent.last().unwrap()
            );
        }

        core.runtime().block_on(async {
            core.update_proxy_settings(ProxySettingsUpdate {
                local_exposure: Some(eidola_app_core::proxy::LocalExposure::Downloaded),
                ..Default::default()
            })
            .await
            .expect("open the permission");
            core.set_proxy_backend_exposed("local".to_string(), true)
                .await
                .expect("expose local");
        });
        let local = |seed: serde_json::Value| {
            core.runtime().block_on(exchange(
                &core,
                &post(
                    "/v1/responses",
                    &key,
                    &serde_json::json!({"model": "m@local", "input": [user], "seed": seed})
                        .to_string(),
                ),
            ))
        };
        let (status, answer) = local(serde_json::json!(u32::MAX));
        assert_eq!(status, 400, "{answer}");
        let error: serde_json::Value = serde_json::from_str(&answer).expect("json");
        assert_eq!(error["error"]["param"], "seed", "{answer}");
        assert_eq!(error["error"]["code"], "unsupported_value", "{answer}");
        assert_eq!(core.test_engine_spawn_count(), 0, "no engine was started");
        // A seed it takes goes on to start the engine (which here exits at once).
        let (status, answer) = local(serde_json::json!(u32::MAX - 1));
        assert!(status >= 400, "{status} {answer}");
        assert!(
            !answer.contains("\"param\":\"seed\""),
            "not refused for its seed: {answer}"
        );
        assert_eq!(core.test_engine_spawn_count(), 1, "the engine was started");
    });
}

/// **`top_k` and `min_p` are honored where they apply.** An Eidola route and
/// an external OpenAI-compatible backend are sent them as the caller spelled
/// them (the gateway reads vLLM's `-1` as every token; an external backend
/// judges its own); a local route refuses a `top_k` its `llama-server` would
/// truncate before any engine is started, and values it takes pass that
/// check.
#[test]
fn top_k_and_min_p_reach_the_routes_that_honor_them() {
    run(|| {
        let (mock, core, dir) = core_for(MockConfig {
            chat: ChatBehavior::OkBlocking,
            ..Default::default()
        });
        with_account(&core);
        exiting_local_engine(&core, dir.path());
        let key = armed(&core);
        let core = Arc::new(core);
        let user = serde_json::json!({"role": "user", "content": "hi"});
        for stream in [false, true] {
            let body = completion_body(
                &serde_json::json!([user]),
                serde_json::json!({"top_k": -1, "min_p": 0.05, "stream": stream}),
            );
            let (status, answer) = core
                .runtime()
                .block_on(exchange(&core, &post("/v1/responses", &key, &body)));
            assert_eq!(status, 200, "{answer}");
            let sent = mock.chat_bodies();
            let sent = sent.last().unwrap();
            assert_eq!(
                (&sent["top_k"], &sent["min_p"]),
                (&serde_json::json!(-1), &serde_json::json!(0.05)),
                "{sent}"
            );
        }

        core.runtime().block_on(async {
            core.update_proxy_settings(ProxySettingsUpdate {
                local_exposure: Some(eidola_app_core::proxy::LocalExposure::Downloaded),
                ..Default::default()
            })
            .await
            .expect("open the permission");
            core.set_proxy_backend_exposed("local".to_string(), true)
                .await
                .expect("expose local");
        });
        let local = |extra: serde_json::Value| {
            let mut body = serde_json::json!({"model": "m@local", "input": [user]});
            for (k, v) in extra.as_object().unwrap() {
                body[k] = v.clone();
            }
            core.runtime().block_on(exchange(
                &core,
                &post("/v1/responses", &key, &body.to_string()),
            ))
        };
        for (extra, param, code) in [
            (
                serde_json::json!({"top_k": i64::from(i32::MAX) + 1}),
                "top_k",
                "unsupported_value",
            ),
            (serde_json::json!({"min_p": -0.5}), "min_p", "invalid_value"),
        ] {
            let (status, answer) = local(extra);
            assert_eq!(status, 400, "{answer}");
            let error: serde_json::Value = serde_json::from_str(&answer).expect("json");
            assert_eq!(error["error"]["param"], param, "{answer}");
            assert_eq!(error["error"]["code"], code, "{answer}");
        }
        assert_eq!(core.test_engine_spawn_count(), 0, "no engine was started");
        // Values it takes go on to start the engine (which here exits at once).
        let (status, answer) = local(serde_json::json!({"top_k": i32::MAX, "min_p": 1}));
        assert!(status >= 400, "{status} {answer}");
        assert!(
            !answer.contains("\"param\":\"top_k\"") && !answer.contains("\"param\":\"min_p\""),
            "not refused for its sampling: {answer}"
        );
        assert_eq!(core.test_engine_spawn_count(), 1, "the engine was started");
    });

    run(|| {
        let (mock, core, _dir) = core_for(MockConfig {
            chat: ChatBehavior::OkBlocking,
            ..Default::default()
        });
        let key = external_key(&core, &mock);
        let core = Arc::new(core);
        let mut body: serde_json::Value = serde_json::from_str(&completion_body(
            &serde_json::json!([{"role": "user", "content": "hi"}]),
            serde_json::json!({"top_k": 5_000_000_000_u64, "min_p": 2}),
        ))
        .unwrap();
        body["model"] = serde_json::json!("m@acme");
        let answer = complete(&core, &key, &body.to_string());
        assert!(answer["status"] == "completed", "{answer}");
        let sent = mock.chat_bodies();
        let sent = sent.last().expect("sent");
        assert_eq!(
            (&sent["top_k"], &sent["min_p"]),
            (&serde_json::json!(5_000_000_000_u64), &serde_json::json!(2)),
            "an external backend judges its own: {sent}"
        );
    });
}

/// **A key says what an unknown member does**: dropped from what is sent
/// (every key's setting until its reader changes it), or the request refused
/// before anything is spent, naming the member, at any depth. A member whose
/// value says nothing, and the `cache_control` hint, are dropped either way.
#[test]
fn a_strict_key_refuses_an_unknown_member_a_flexible_one_drops() {
    run(|| {
        let (mock, core, _dir) = core_for(MockConfig {
            chat: ChatBehavior::OkBlocking,
            ..Default::default()
        });
        with_account(&core);
        let key = armed(&core);
        let core = Arc::new(core);
        let messages = serde_json::json!([
            {"role": "system", "content": "be brief", "cache_control": {"type": "ephemeral"}},
            {"role": "user", "content": [
                {"type": "input_text", "text": "hi", "cache_control": {"type": "ephemeral"}}
            ]},
            {"type": "function_call", "id": "fc_1", "call_id": "c", "name": "f",
             "arguments": "{}", "index": 0, "caller": null},
            {"type": "function_call_output", "call_id": "c", "output": "r",
             "x_meta": {"trace": 1}},
        ]);
        let extra = serde_json::json!({
            "user": "someone", "metadata": {}, "store": null,
            "tools": [{"type": "function", "name": "f", "parameters": {}}],
        });
        let body = completion_body(&messages, extra.clone());

        // Flexible: answered, sent as the gateway's type names it.
        let answer = complete(&core, &key, &body);
        assert!(answer["status"] == "completed", "{answer}");
        assert_eq!(mock.contract_refusals(), Vec::<String>::new());
        let sent = mock.chat_bodies().pop().expect("sent");
        assert!(sent.get("user").is_none(), "{sent}");
        assert_eq!(
            sent["messages"][0],
            serde_json::json!({"role": "system", "content": "be brief"})
        );
        assert_eq!(
            sent["messages"][1],
            serde_json::json!({"role": "user", "content": "hi"})
        );
        assert!(
            sent["messages"][2]["tool_calls"][0].get("index").is_none(),
            "{sent}"
        );
        assert!(sent["messages"][3].get("x_meta").is_none(), "{sent}");

        // Strict: refused before anything is spent, naming the member.
        set_strict(&core, true);
        let hits = mock.chat_hits();
        let issued = mock.issuance_requests();
        let refuse = |body: &str, param: &str| {
            for stream in [false, true] {
                let mut value: serde_json::Value = serde_json::from_str(body).unwrap();
                value["stream"] = serde_json::json!(stream);
                let (status, answer) = core.runtime().block_on(exchange(
                    &core,
                    &post("/v1/responses", &key, &value.to_string()),
                ));
                assert_eq!(status, 400, "{answer}");
                let error: serde_json::Value = serde_json::from_str(&answer).expect("json");
                assert_eq!(error["error"]["param"], param, "{answer}");
                assert_eq!(error["error"]["code"], "unsupported_value", "{answer}");
            }
        };
        refuse(&body, "user");
        let mut nested = extra.clone();
        nested.as_object_mut().unwrap().remove("user");
        refuse(
            &completion_body(&messages, nested.clone()),
            "input[2].index",
        );
        let mut messages = messages.clone();
        messages[2].as_object_mut().unwrap().remove("index");
        refuse(
            &completion_body(&messages, nested.clone()),
            "input[3].x_meta",
        );
        assert_eq!(mock.chat_hits(), hits, "nothing reached the upstream");
        assert_eq!(mock.issuance_requests(), issued, "nothing was issued");

        // What says nothing, and the caching hint, pass a strict key.
        messages[3].as_object_mut().unwrap().remove("x_meta");
        let answer = complete(&core, &key, &completion_body(&messages, nested));
        assert!(answer["status"] == "completed", "{answer}");
        assert_eq!(mock.contract_refusals(), Vec::<String>::new());
    });
}

/// **Whatever the proxy accepts, the gateway reads.** Requests built from
/// every combination of the members tools send — known and unknown, at every
/// depth, neutral and not — under both key settings: each is either refused by
/// the proxy before anything is spent, or sent as a body the gateway's strict
/// request type and its subset accept (the mock gateway reads every paid body
/// that way and refuses what they refuse). Priced as sent, too: the mock
/// refuses a hold that is not the sent body's worst case.
#[test]
fn whatever_the_proxy_accepts_the_gateway_reads() {
    run(|| {
        let (mock, core, _dir) = core_for(MockConfig {
            chat: ChatBehavior::OkBlocking,
            ..Default::default()
        });
        with_account(&core);
        let key = armed(&core);
        let core = Arc::new(core);
        let messages = [
            serde_json::json!([{"role": "user", "content": "hi"}]),
            serde_json::json!([
                {"role": "system", "content": "s", "cache_control": {"type": "ephemeral"}},
                {"role": "user", "content": [{"type": "input_text", "text": "q", "x": null}]},
            ]),
            serde_json::json!([
                {"role": "user", "content": "q"},
                {"type": "reasoning", "summary": [], "encrypted_content": "theirs"},
                {"type": "function_call", "call_id": "c", "index": 0, "name": "f",
                 "arguments": "{\"a\":1}"},
                {"type": "function_call_output", "call_id": "c", "name": "f",
                 "output": [{"type": "input_text", "text": "r"}]},
            ]),
            serde_json::json!([
                {"role": "user", "content": "q", "x_vendor": {"a": 1}},
                {"type": "reasoning", "content": [{"type": "reasoning_text", "text": "r"}]},
                {"role": "assistant", "content": "partial", "status": "incomplete"},
            ]),
        ];
        let tools = [
            serde_json::Value::Null,
            serde_json::json!([{"type": "function", "name": "f"}]),
            serde_json::json!([{"type": "namespace", "name": "n", "description": "d",
                "tools": [{"type": "function", "name": "f", "description": "d",
                           "parameters": {"type": "object"}, "strict": false, "x": 1}]}]),
            serde_json::json!([{"type": "function", "name": "f", "strict": true}]),
        ];
        let extras = [
            serde_json::json!({}),
            serde_json::json!({"user": "u", "metadata": {}, "store": false}),
            serde_json::json!({"n": 1, "seed": null, "logit_bias": {}, "temperature": 0.2,
                               "top_p": 1, "stop": ["END"], "max_output_tokens": 32}),
            serde_json::json!({"n": 2}),
            serde_json::json!({"cache_key": "AAAA", "credentials": [], "cached_prefix": null}),
            serde_json::json!({"stream_options": {"include_obfuscation": false, "x": 1},
                               "parallel_tool_calls": true, "tool_choice": "auto"}),
            serde_json::json!({"include": ["reasoning.encrypted_content"]}),
            serde_json::json!({"top_p": 0, "temperature": "warm"}),
        ];
        let mut accepted = 0;
        let mut refused = 0;
        for strict in [false, true] {
            set_strict(&core, strict);
            for (m, messages) in messages.iter().enumerate() {
                for (t, tools) in tools.iter().enumerate() {
                    // Every extra against every message set would be slow;
                    // two per pair, turning, cover each extra under each.
                    for e in [(m + t) % extras.len(), (m + 2 * t + 3) % extras.len()] {
                        let mut extra = extras[e].clone();
                        if !tools.is_null() {
                            extra["tools"] = tools.clone();
                        }
                        let body = completion_body(messages, extra);
                        let hits = mock.chat_hits();
                        let (status, answer) = core
                            .runtime()
                            .block_on(exchange(&core, &post("/v1/responses", &key, &body)));
                        if status == 200 {
                            accepted += 1;
                        } else {
                            assert_eq!(status, 400, "{body}: {answer}");
                            assert_eq!(mock.chat_hits(), hits, "refused unsent: {body}");
                            refused += 1;
                        }
                        assert_eq!(
                            mock.contract_refusals(),
                            Vec::<String>::new(),
                            "the gateway read what the proxy sent for {body} (strict {strict})"
                        );
                        assert_eq!(mock.hold_mismatches(), 0, "{body}");
                    }
                }
            }
        }
        assert!(
            accepted > 10 && refused > 10,
            "{accepted} accepted, {refused} refused"
        );
    });
}

#[test]
fn a_proxied_completion_pays_records_and_creates_no_conversation() {
    run(|| {
        let (mock, core, _dir) = core_for(MockConfig {
            chat: ChatBehavior::OkBlocking,
            ..Default::default()
        });
        with_account(&core);
        let key = armed(&core);
        let core = Arc::new(core);
        let runtime = core.runtime();

        let spaces_before = runtime
            .block_on(core.list_spaces(true))
            .expect("spaces")
            .len();

        let (status, body) = runtime.block_on(exchange(
            &core,
            &probing_post(
                "/v1/responses",
                &key,
                &format!(r#"{{"model":"{MODEL}","input":[{{"role":"user","content":"hello"}}]}}"#),
            ),
        ));
        assert_eq!(status, 200, "{body}");
        let answer: serde_json::Value = serde_json::from_str(&body).expect("json");
        assert!(
            !answer_text(&answer).is_empty(),
            "an answer came back: {body}"
        );

        // **The credential artifact never reaches downstream.**
        assert!(
            answer.get("refund").is_none() && answer.get("refunds").is_none(),
            "a refund is wallet material, no part of a response: {body}"
        );
        // **The gateway serves only streams**: the blocking ask went upstream
        // as a stream, and the answer is the one this app assembled from it,
        // its refund read in band.
        assert_eq!(mock.contract_refusals(), Vec::<String>::new());
        assert_eq!(mock.chat_bodies()[0]["stream"], true);
        assert_eq!(mock.refund_hits(), 0, "settled from the refund in band");
        // The model is named as the caller named it, and the answer is the
        // object an OpenAI client reads.
        assert_eq!(answer["model"], MODEL);
        assert_eq!(answer["object"], "response", "{body}");

        // **It paid.** The harness mints real credentials, so a completed
        // remote call has taken a hold and settled it.
        assert!(mock.chat_hits() >= 1, "the upstream was actually reached");
        // The blocking answer carries its refund inline, so settlement is read
        // off the wallet rather than off the recovery endpoint: nothing is left
        // `spending`, which is what "the hold settled rather than being
        // abandoned" means.
        let wallet = runtime
            .block_on(core.wallet_lifecycle("eidola"))
            .expect("wallet");
        assert!(
            wallet.iter().any(|c| c.state == "spent"),
            "the credential this turn spent settled into its successor: {wallet:?}"
        );
        assert!(
            !wallet.iter().any(|c| c.state == "spending"),
            "and nothing was stranded mid-spend: {wallet:?}"
        );

        // **It recorded.** The exchange is in the Record, attached to no
        // action — a proxied request produces nothing persistable at the
        // semantic layer, and the request row is nullable on `action_id`
        // precisely so it still lands.
        let requests = runtime.block_on(core.list_requests(20, 0)).expect("record");
        let completion = requests
            .iter()
            .find(|r| is_ask(&r.path))
            .expect("the proxied exchange is in the Record");
        let detail = runtime
            .block_on(core.request_detail(completion.id.clone()))
            .expect("detail")
            .expect("the row");
        assert_eq!(detail.action_id, None, "a proxied request has no action");
        assert_eq!(detail.space_id, None, "and therefore no conversation");
        assert_eq!(detail.backend_id.as_deref(), Some("eidola"));
        assert!(
            detail.credential_nonce.is_some(),
            "the credential it spent is recorded beside it"
        );

        // **And it created nothing.** No space, at the semantic layer or
        // anywhere else.
        assert_eq!(
            runtime
                .block_on(core.list_spaces(true))
                .expect("spaces")
                .len(),
            spaces_before,
            "a proxied request creates no conversation"
        );
    });
}

/// **A non-streamed completion the gateway cut short is the failure it is,
/// and its spend settles on the refund the stream carried.** The proxy asks
/// the Eidola gateway for a stream; one that ends without finishing (its
/// metadata event and no `[DONE]`) is answered to the caller as an upstream
/// failure, in the OpenAI error shape, while the hold settles from the
/// in-band refund (the only copy, under `NotStored`), charged what was
/// generated, and the Record keeps the partial answer that arrived.
#[test]
fn a_non_streamed_answer_cut_short_fails_and_settles_in_band() {
    run(|| {
        const CHARGED: u128 = 23;
        let (mock, core, _dir) = core_for(MockConfig {
            chat: ChatBehavior::StreamingCutShortWithRefund,
            refund: RefundMode::NotStored,
            settled_charge: Some(CHARGED),
            ..Default::default()
        });
        with_account(&core);
        let key = armed(&core);
        let core = Arc::new(core);
        let runtime = core.runtime();

        let (status, body) = runtime.block_on(exchange(
            &core,
            &post(
                "/v1/responses",
                &key,
                &format!(r#"{{"model":"{MODEL}","input":[{{"role":"user","content":"hi"}}]}}"#),
            ),
        ));
        assert_eq!(status, 502, "an upstream failure, not an answer: {body}");
        let error: serde_json::Value = serde_json::from_str(&body).expect("json");
        assert!(
            error["error"]["message"]
                .as_str()
                .is_some_and(|m| m.contains("ended without finishing")),
            "{body}"
        );
        assert_eq!(mock.contract_refusals(), Vec::<String>::new());

        assert_eq!(mock.refund_hits(), 0, "settled from the refund in band");
        let wallet = runtime
            .block_on(core.wallet_lifecycle("eidola"))
            .expect("wallet");
        assert!(
            !wallet.iter().any(|c| c.state == "spending"),
            "nothing is stranded: {wallet:?}"
        );
        let spent = wallet
            .iter()
            .find(|c| c.state == "spent")
            .expect("the spent credential");
        let successor = wallet
            .iter()
            .find(|c| c.state == "active")
            .expect("its successor");
        assert_eq!(
            successor.credits,
            spent.credits - i64::try_from(CHARGED).unwrap(),
            "charged what was generated"
        );

        let recorded = runtime
            .block_on(core.list_requests(20, 0))
            .expect("record")
            .into_iter()
            .find(|r| is_ask(&r.path))
            .expect("the exchange is recorded");
        assert!(
            recorded
                .error
                .as_deref()
                .is_some_and(|e| e.contains("ended without finishing")),
            "{:?}",
            recorded.error
        );
        let detail = runtime
            .block_on(core.request_detail(recorded.id.clone()))
            .expect("detail")
            .expect("the row");
        let kept = String::from_utf8_lossy(detail.response_body.as_deref().unwrap_or_default())
            .to_string();
        assert!(
            kept.contains(chat_harness::STREAM_CONTENT),
            "the Record keeps what arrived: {kept}"
        );
    });
}

/// One way a billed stream ends, and what the proxy must make of it.
#[derive(Clone, Copy, Debug)]
struct BilledEnding {
    chat: ChatBehavior,
    refund: RefundMode,
    /// The stream said it was over.
    whole: bool,
    /// Its refund arrived in band; otherwise only recovery can settle it.
    in_band: bool,
    /// What the failure the caller and the Record are told says.
    failure: Option<&'static str>,
}

/// Every ending of a billed stream: finished, cut short at the gateway (its
/// metadata event and a clean end, no `[DONE]`), a transport failure after the
/// refund arrived — those three under `NotStored`, where the in-band token is
/// the only copy — and a transport failure before it, which only recovery
/// settles.
const BILLED_ENDINGS: [BilledEnding; 8] = [
    BilledEnding {
        chat: ChatBehavior::StreamingMetadataThen(StreamEnd::Done),
        refund: RefundMode::NotStored,
        whole: true,
        in_band: true,
        failure: None,
    },
    BilledEnding {
        chat: ChatBehavior::StreamingMetadataThen(StreamEnd::DoneThenEvent),
        refund: RefundMode::NotStored,
        whole: true,
        in_band: true,
        failure: None,
    },
    BilledEnding {
        chat: ChatBehavior::StreamingMetadataThen(StreamEnd::DoneThenFlood),
        refund: RefundMode::NotStored,
        whole: true,
        in_band: true,
        failure: None,
    },
    BilledEnding {
        chat: ChatBehavior::StreamingMetadataThen(StreamEnd::DoneThenFloodUnrefunded),
        refund: RefundMode::Succeed,
        whole: true,
        in_band: false,
        failure: None,
    },
    BilledEnding {
        chat: ChatBehavior::StreamingMetadataThen(StreamEnd::DoneThenAbort),
        refund: RefundMode::NotStored,
        whole: true,
        in_band: true,
        failure: None,
    },
    BilledEnding {
        chat: ChatBehavior::StreamingMetadataThen(StreamEnd::Eof),
        refund: RefundMode::NotStored,
        whole: false,
        in_band: true,
        failure: Some("ended without finishing"),
    },
    BilledEnding {
        chat: ChatBehavior::StreamingMetadataThen(StreamEnd::Abort),
        refund: RefundMode::NotStored,
        whole: false,
        in_band: true,
        failure: Some("stream read failed"),
    },
    BilledEnding {
        chat: ChatBehavior::StreamingMidAbort,
        refund: RefundMode::Succeed,
        whole: false,
        in_band: false,
        failure: Some("stream read failed"),
    },
];

/// The `data:` payloads of a streamed answer, in order.
fn data_payloads(body: &str) -> Vec<String> {
    body.lines()
        .filter_map(|l| l.strip_prefix("data: "))
        .map(|d| d.trim().to_string())
        .collect()
}

/// **A billed stream is whole only once it says so**, with and without a
/// cache key — the streaming twin of
/// [`a_non_streamed_answer_cut_short_fails_and_settles_in_band`]. The caller
/// is sent the answer and nothing of this app's (no metadata event, no refund);
/// a stream that ended without `[DONE]` ends with `response.failed` and never
/// with a whole answer, and its Record row carries the failure; each input settles exactly once, from the in-band
/// refund wherever one arrived; and only a whole answer advances a keyed
/// lineage, so the next request declares a cached prefix only after one.
#[test]
fn a_billed_stream_is_whole_only_once_it_says_so() {
    for ending in BILLED_ENDINGS {
        for keyed in [false, true] {
            run(move || billed_stream_ending(ending, keyed));
        }
    }
}

fn billed_stream_ending(ending: BilledEnding, keyed: bool) {
    const CHARGED: u128 = 23;
    let case = format!("{ending:?}, keyed: {keyed}");
    let (mock, core, _dir) = core_for(MockConfig {
        refund: ending.refund,
        settled_charge: Some(CHARGED),
        ..caching_config(ending.chat)
    });
    with_account(&core);
    let key = armed(&core);
    let core = Arc::new(core);
    let runtime = core.runtime();
    let mut extra = serde_json::json!({"stream": true});
    if keyed {
        extra["prompt_cache_key"] = serde_json::json!("s");
    }
    let mut messages = vec![serde_json::json!({"role": "user", "content": long_prompt("one")})];

    let (status, body) = runtime.block_on(exchange(
        &core,
        &post(
            "/v1/responses",
            &key,
            &completion_body(&messages.clone().into(), extra.clone()),
        ),
    ));
    assert_eq!(status, 200, "{case}: the head went out first: {body}");
    if matches!(ending.chat, ChatBehavior::StreamingMetadataThen(_)) {
        assert!(
            body.contains(chat_harness::STREAM_CONTENT),
            "{case}: {body}"
        );
    }
    for private in ["eidola.chat.completion.metadata", "refund", "privacy"] {
        assert!(
            !body.contains(private),
            "{case}: {private} reached the caller: {body}"
        );
    }
    let last = last_event(&body);
    match ending.failure {
        None => {
            assert!(is_whole(&body), "{case}: {body}");
            assert!(!body.contains("response.failed"), "{case}: {body}");
        }
        Some(failure) => {
            assert!(
                !body.contains("event: response.completed"),
                "{case}: never synthesized: {body}"
            );
            assert_eq!(last["type"], "response.failed", "{case}: {body}");
            assert!(
                last["response"]["error"]["message"]
                    .as_str()
                    .is_some_and(|m| m.contains(failure)),
                "{case}: the stream ends with its failure said: {body}"
            );
        }
    }

    // Exactly one settlement for the one input.
    let wallet = runtime
        .block_on(core.wallet_lifecycle("eidola"))
        .expect("wallet");
    assert!(
        !wallet.iter().any(|c| c.state == "spending"),
        "{case}: nothing is stranded: {wallet:?}"
    );
    let spent: Vec<_> = wallet.iter().filter(|c| c.state == "spent").collect();
    assert_eq!(
        spent.len(),
        1,
        "{case}: one input, settled once: {wallet:?}"
    );
    if ending.in_band {
        assert_eq!(
            mock.refund_hits(),
            0,
            "{case}: settled from the refund in band"
        );
        let successor = wallet
            .iter()
            .find(|c| c.state == "active")
            .expect("its successor");
        assert_eq!(
            successor.credits,
            spent[0].credits - i64::try_from(CHARGED).unwrap(),
            "{case}: charged what the gateway settled on"
        );
    } else {
        assert_eq!(mock.refund_hits(), 1, "{case}: recovered once");
    }

    let rows = completion_rows(&core);
    assert_eq!(rows.len(), 1, "{case}: {rows:#?}");
    // The exchange's row says how its connection ended, whole answer or not.
    let broke = matches!(
        ending.chat,
        ChatBehavior::StreamingMetadataThen(StreamEnd::DoneThenAbort)
    );
    match ending
        .failure
        .or(broke.then_some("reading the response failed"))
    {
        None => assert_eq!(rows[0].error, None, "{case}"),
        Some(failure) => assert!(
            rows[0]
                .error
                .as_deref()
                .is_some_and(|e| e.contains(failure)),
            "{case}: the Record says the answer is not whole: {:?}",
            rows[0].error
        ),
    }

    if keyed {
        messages.push(
            serde_json::json!({"role": "assistant", "content": chat_harness::STREAM_CONTENT}),
        );
        messages.push(serde_json::json!({"role": "user", "content": "and why twice?"}));
        runtime.block_on(exchange(
            &core,
            &post(
                "/v1/responses",
                &key,
                &completion_body(&messages.into(), extra),
            ),
        ));
        let bodies = mock.chat_bodies();
        assert_eq!(
            bodies[1].get("cached_prefix").is_some(),
            ending.whole,
            "{case}: only a whole answer leaves an anchor to declare"
        );
    }
}

/// **An answer's token counts reach the caller as the gateway reported them**,
/// those spent reasoning among them, on either transport.
#[test]
fn the_reasoning_breakdown_reaches_the_caller_as_the_gateway_reported_it() {
    for streamed in [true, false] {
        run(move || {
            let (_mock, core, _dir) = core_for(MockConfig {
                chat: ChatBehavior::StreamingMetadataThen(StreamEnd::Done),
                ..Default::default()
            });
            with_account(&core);
            let key = armed(&core);
            let core = Arc::new(core);
            let stream = if streamed { r#","stream":true"# } else { "" };
            let (status, body) = core.runtime().block_on(exchange(
                &core,
                &post(
                    "/v1/responses",
                    &key,
                    &format!(
                        r#"{{"model":"{MODEL}","input":[{{"role":"user","content":"hi"}}]{stream}}}"#
                    ),
                ),
            ));
            assert_eq!(status, 200, "{body}");
            let usage = if streamed {
                last_event(&body)["response"]["usage"].clone()
            } else {
                serde_json::from_str::<serde_json::Value>(&body).expect("the answer")["usage"]
                    .clone()
            };
            assert_eq!(usage["output_tokens"], 5, "{body}");
            assert_eq!(
                usage["output_tokens_details"]["reasoning_tokens"], 3,
                "{body}"
            );
        });
    }
}

#[test]
fn no_downstream_header_reaches_the_upstream() {
    run(|| {
        let (mock, core, _dir) = core_for(MockConfig {
            chat: ChatBehavior::OkBlocking,
            ..Default::default()
        });
        with_account(&core);
        let key = armed(&core);
        let core = Arc::new(core);
        let runtime = core.runtime();

        let (status, _) = runtime.block_on(exchange(
            &core,
            &probing_post(
                "/v1/responses",
                &key,
                &format!(
                    r#"{{"model":"{MODEL}","input":[{{"role":"user","content":"hello"}}],
                        "temperature":0.5,"logit_bias":{{}},"x-vendor":"anything"}}"#
                ),
            ),
        ));
        assert_eq!(status, 200);

        // The downstream sent `Authorization`, `traceparent`, `tracestate` and
        // a vendor header. What went upstream carries the app's own ACT and
        // nothing of the tool's.
        let auths = mock.chat_auth_values();
        assert_eq!(auths.len(), 1, "one upstream call");
        assert_eq!(
            auths[0], None,
            "a downstream key authenticates the tool to the proxy and is never forwarded"
        );
        assert!(
            mock.chat_spends()[0].is_some(),
            "the ACT this app spends travels in the body"
        );

        // And the body is an allowlist too: the fields Eidola accepts travel,
        // the ones it does not are dropped rather than turning one unfamiliar
        // key from an SDK into a 400 for the whole request.
        let bodies = mock.chat_bodies();
        let sent = bodies.first().expect("one body").as_object().expect("obj");
        assert!(sent.contains_key("temperature"), "{sent:?}");
        assert!(!sent.contains_key("logit_bias"), "{sent:?}");
        assert!(!sent.contains_key("x-vendor"), "{sent:?}");
    });
}

#[test]
fn a_streaming_completion_is_given_as_its_events() {
    run(|| {
        let (mock, core, _dir) = core_for(MockConfig {
            chat: ChatBehavior::OkStreaming,
            ..Default::default()
        });
        with_account(&core);
        let key = armed(&core);
        let core = Arc::new(core);
        let runtime = core.runtime();

        let (status, body) = runtime.block_on(exchange(
            &core,
            &post(
                "/v1/responses",
                &key,
                &format!(
                    r#"{{"model":"{MODEL}","input":[{{"role":"user","content":"stream me"}}],"stream":true}}"#
                ),
            ),
        ));
        assert_eq!(status, 200, "{body}");
        assert!(
            body.contains("data:"),
            "the answer is server-sent events: {body}"
        );
        assert!(is_whole(&body), "and it ends where the upstream did");
        assert!(
            !body.contains("refund"),
            "no credential material travels downstream: {body}"
        );
        assert!(mock.refund_hits() >= 1, "the streaming hold settled");

        let requests = runtime.block_on(core.list_requests(20, 0)).expect("record");
        assert!(
            requests.iter().any(|r| is_ask(&r.path)),
            "a streamed exchange lands in the Record too"
        );
    });
}

#[test]
fn a_streaming_refund_that_arrives_in_band_is_the_one_that_settles() {
    run(|| {
        // **The one case where the in-band token is the only copy.** The
        // server sends its terminal metadata event carrying the refund even
        // when its own best-effort persistence of that token failed — and that
        // failure is exactly what makes the recovery endpoint unable to
        // answer. `RefundMode::Fail` is that server: recovery 500s, and the
        // event still carries a usable token. Discarding it and asking
        // recovery would strand the credential in `spending` for good.
        let (mock, core, _dir) = core_for(MockConfig {
            chat: ChatBehavior::StreamingWithMetadataRefund,
            refund: RefundMode::Fail,
            ..Default::default()
        });
        with_account(&core);
        let key = armed(&core);
        let core = Arc::new(core);
        let runtime = core.runtime();

        let (status, body) = runtime.block_on(exchange(
            &core,
            &post(
                "/v1/responses",
                &key,
                &format!(
                    r#"{{"model":"{MODEL}","input":[{{"role":"user","content":"hi"}}],"stream":true}}"#
                ),
            ),
        ));
        assert_eq!(status, 200, "{body}");

        // The metadata event is this app's, and carries what may not travel.
        assert!(
            !body.contains("eidola.chat.completion.metadata"),
            "the event itself is not forwarded: {body}"
        );
        assert!(is_whole(&body), "{body}");
        assert!(
            !body.contains("\"refund\""),
            "no credential material travels downstream: {body}"
        );

        let wallet = runtime
            .block_on(core.wallet_lifecycle("eidola"))
            .expect("wallet");
        assert!(
            wallet.iter().any(|c| c.state == "spent"),
            "the in-band token settled the hold: {wallet:?}"
        );
        assert!(
            !wallet.iter().any(|c| c.state == "spending"),
            "nothing is stranded mid-spend: {wallet:?}"
        );
        // And recovery was asked for nothing, because nothing was missing.
        assert_eq!(
            mock.refund_hits(),
            0,
            "recovery is the fallback for an absent token, not the first move"
        );
    });
}

/// A stream the Eidola server padded (fixed-size frames of comment events,
/// trailing whitespace, an event carried across frames) reaches the local tool
/// without its padding, which hides nothing on this machine; it settles from its in-band refund; and the
/// Record keeps its events without the padding, saying how much it left out.
#[test]
fn a_padded_stream_is_given_and_recorded_without_its_padding() {
    run(|| {
        let (mock, core, _dir) = core_for(MockConfig {
            chat: ChatBehavior::StreamingPadded,
            refund: RefundMode::Fail,
            ..Default::default()
        });
        with_account(&core);
        let key = armed(&core);
        let core = Arc::new(core);
        let runtime = core.runtime();

        let (status, body) = runtime.block_on(exchange(
            &core,
            &post(
                "/v1/responses",
                &key,
                &format!(
                    r#"{{"model":"{MODEL}","input":[{{"role":"user","content":"hi"}}],"stream":true}}"#
                ),
            ),
        ));
        assert_eq!(status, 200, "{body}");
        for piece in ["Hello ", "from the ", "stream."] {
            assert!(body.contains(piece), "{piece} is forwarded: {body}");
        }
        assert!(is_whole(&body), "{body}");
        assert!(!body.contains("\n:"), "the padding stays here: {body}");
        assert!(
            !body.contains("\"refund\""),
            "no credential travels downstream"
        );

        let wallet = runtime
            .block_on(core.wallet_lifecycle("eidola"))
            .expect("wallet");
        assert!(wallet.iter().any(|c| c.state == "spent"), "{wallet:?}");
        assert!(!wallet.iter().any(|c| c.state == "spending"), "{wallet:?}");
        assert_eq!(mock.refund_hits(), 0, "settled in-band");

        let requests = runtime.block_on(core.list_requests(20, 0)).expect("record");
        let row = requests
            .iter()
            .find(|r| is_ask(&r.path))
            .expect("the exchange is in the Record");
        let detail = runtime
            .block_on(core.request_detail(row.id.clone()))
            .expect("detail")
            .expect("the row");
        let text = String::from_utf8(detail.response_body.expect("a recorded body")).unwrap();
        assert!(!text.contains("\n:"), "no padding is kept: {text}");
        for piece in ["Hello ", "from the ", "stream.", "data: [DONE]"] {
            assert!(text.contains(piece), "{piece} is kept: {text}");
        }
        assert!(text.contains("bytes of stream padding"), "{text}");
    });
}

#[test]
fn a_stream_that_carries_no_refund_still_falls_back_to_recovery() {
    run(|| {
        // The other half of the same rule, so the fix is not "always in-band":
        // a stream with no metadata event settles through recovery exactly as
        // it did before.
        let (mock, core, _dir) = core_for(MockConfig {
            chat: ChatBehavior::OkStreaming,
            ..Default::default()
        });
        with_account(&core);
        let key = armed(&core);
        let core = Arc::new(core);
        let runtime = core.runtime();

        let (status, _) = runtime.block_on(exchange(
            &core,
            &post(
                "/v1/responses",
                &key,
                &format!(
                    r#"{{"model":"{MODEL}","input":[{{"role":"user","content":"hi"}}],"stream":true}}"#
                ),
            ),
        ));
        assert_eq!(status, 200);
        assert!(
            mock.refund_hits() >= 1,
            "with no token in the stream, recovery is what settles it"
        );
    });
}

/// A blocking body arrives from a backend that answers blocking requests: an
/// external one here.
#[test]
fn a_successful_answer_that_is_not_json_is_a_gateway_failure() {
    run(|| {
        // A truncated response or an intermediary's HTML page arriving with a
        // `2xx` must not reach a tool as an apparent success carrying a
        // fabricated body.
        let (mock, core, _dir) = core_for(MockConfig {
            chat: ChatBehavior::OkNonJsonBody,
            ..Default::default()
        });
        let key = external_key(&core, &mock);
        let core = Arc::new(core);
        let runtime = core.runtime();

        let (status, body) = runtime.block_on(exchange(
            &core,
            &post(
                "/v1/responses",
                &key,
                r#"{"model":"m@acme","input":[{"role":"user","content":"hi"}]}"#,
            ),
        ));
        assert_eq!(status, 502, "{body}");
        assert!(body.contains("not JSON"), "{body}");

        // The exchange is still in the Record — the whole point of keeping raw
        // bodies is the failure nobody can otherwise diagnose.
        let requests = runtime.block_on(core.list_requests(20, 0)).expect("record");
        let completion = requests
            .iter()
            .find(|r| is_ask(&r.path))
            .expect("the exchange is recorded");
        assert_eq!(completion.response_status, Some(200));
        // **And the refusal is in the row that made it.** The upstream's `200`
        // is the upstream's claim; a row carrying only that shows a request the
        // caller was refused as the success it was not.
        assert!(
            completion
                .error
                .as_deref()
                .is_some_and(|e| e.contains("not JSON")),
            "the row says what this app would not accept: {:?}",
            completion.error
        );
    });
}

// ---------------------------------------------------------------------------
// Refusals a caller has to be able to read
// ---------------------------------------------------------------------------

#[test]
fn a_malformed_request_is_refused_and_the_connection_survives_it() {
    run(|| {
        let (_mock, core, _dir) = core_for(MockConfig::default());
        let key = armed(&core);
        let core = Arc::new(core);
        let runtime = core.runtime();

        let (status, body) =
            runtime.block_on(exchange(&core, &post("/v1/responses", &key, "not json")));
        assert_eq!(status, 400, "{body}");
        assert!(body.contains("invalid_request_error"), "{body}");

        let (status, body) = runtime.block_on(exchange(
            &core,
            &post("/v1/responses", &key, r#"{"input":[]}"#),
        ));
        assert_eq!(status, 400, "a body with no model is unanswerable: {body}");

        // The proxy is still serving.
        let (status, _) = runtime.block_on(exchange(&core, &get("/v1/models", Some(&key))));
        assert_eq!(status, 200);
    });
}

#[test]
fn a_latched_shutdown_answers_nothing_more() {
    run(|| {
        let (_mock, core, _dir) = core_for(MockConfig::default());
        let key = armed(&core);
        let core = Arc::new(core);
        let runtime = core.runtime();

        // The abort a socket close performs lands only at an await point, and
        // the stretch from a request arriving to its dispatch passes only
        // awaits that are typically already ready — so the latch is what stops
        // a connection already inside from starting billed work.
        let shutdown = Shutdown::default();
        shutdown.latch();

        let answer = runtime.block_on(async {
            use tokio::io::{AsyncReadExt, AsyncWriteExt};
            let (client, server) = tokio::io::duplex(64 * 1024);
            let serving = tokio::spawn(http::serve_connection(
                Arc::clone(&core),
                server,
                shutdown.clone(),
            ));
            let (mut reader, mut writer) = tokio::io::split(client);
            writer
                .write_all(get("/v1/models", Some(&key)).as_bytes())
                .await
                .expect("write");
            writer.flush().await.expect("flush");
            let mut raw = Vec::new();
            reader.read_to_end(&mut raw).await.expect("read");
            let _ = serving.await;
            String::from_utf8_lossy(&raw).to_string()
        });
        assert!(
            answer.contains("503"),
            "a latched connection says the process is going away: {answer}"
        );
    });
}

// ---------------------------------------------------------------------------
// Admission and shutdown: the work is counted, not the socket
// ---------------------------------------------------------------------------

/// A streamed completion over a connection of its own, read as far as its
/// first delta — the turn is running, upstream, with its hold in flight.
struct OpenStream {
    reader: tokio::io::ReadHalf<tokio::io::DuplexStream>,
    _writer: tokio::io::WriteHalf<tokio::io::DuplexStream>,
    serving: tokio::task::JoinHandle<()>,
    seen: Vec<u8>,
}

fn streamed_post(key: &str) -> String {
    post(
        "/v1/responses",
        key,
        &format!(
            r#"{{"model":"{MODEL}","input":[{{"role":"user","content":"hold on"}}],"stream":true}}"#
        ),
    )
}

async fn open_stream(core: &Arc<AppCore>, key: &str) -> OpenStream {
    read_until(core, &streamed_post(key), chat_harness::STREAM_CONTENT).await
}

/// `request`'s answer, read as far as `mark`.
async fn read_until(core: &Arc<AppCore>, request: &str, mark: &str) -> OpenStream {
    use tokio::io::{AsyncReadExt, AsyncWriteExt};

    let (client, server) = tokio::io::duplex(1024 * 1024);
    let serving = tokio::spawn(http::serve_connection(
        Arc::clone(core),
        server,
        Shutdown::default(),
    ));
    let (mut reader, mut writer) = tokio::io::split(client);
    writer
        .write_all(request.as_bytes())
        .await
        .expect("write the request");
    writer.flush().await.expect("flush");
    let mut seen = Vec::new();
    let mark = mark.as_bytes();
    tokio::time::timeout(std::time::Duration::from_secs(20), async {
        let mut buf = [0u8; 4096];
        while !seen.windows(mark.len()).any(|w| w == mark) {
            let n = reader.read(&mut buf).await.expect("read");
            assert!(n > 0, "the stream ended too early: {seen:?}");
            seen.extend_from_slice(&buf[..n]);
        }
    })
    .await
    .expect("the answer gets that far");
    OpenStream {
        reader,
        _writer: writer,
        serving,
        seen,
    }
}

/// One exchange, its whole answer as text — head included, for a test that
/// reads a header.
async fn exchange_text(core: &Arc<AppCore>, request: &str) -> String {
    use tokio::io::{AsyncReadExt, AsyncWriteExt};

    let (client, server) = tokio::io::duplex(1024 * 1024);
    let serving = tokio::spawn(http::serve_connection(
        Arc::clone(core),
        server,
        Shutdown::default(),
    ));
    let (mut reader, mut writer) = tokio::io::split(client);
    writer.write_all(request.as_bytes()).await.expect("write");
    writer.flush().await.expect("flush");
    let mut raw = Vec::new();
    reader.read_to_end(&mut raw).await.expect("read");
    let _ = serving.await;
    String::from_utf8_lossy(&raw).to_string()
}

fn spending(core: &AppCore) -> usize {
    core.runtime()
        .block_on(core.wallet_spending_credentials("eidola"))
        .expect("wallet")
        .len()
}

async fn until(what: &str, done: impl Fn() -> bool) {
    tokio::time::timeout(std::time::Duration::from_secs(20), async {
        while !done() {
            tokio::time::sleep(std::time::Duration::from_millis(10)).await;
        }
    })
    .await
    .unwrap_or_else(|_| panic!("{what}"));
}

/// REGRESSION: **a caller that hangs up is still counted**, because its turn
/// is still running and paying. Counting sockets let a client open a stream,
/// hang up and open another for as long as its wallet lasted. With no room
/// among the turns settling for departed callers, the turn keeps its slot;
/// past the cap the proxy answers `503` with `Retry-After` and sends nothing
/// upstream; the slot comes back when the turn and its settlement end.
#[test]
fn a_completion_past_the_cap_is_told_to_come_back() {
    run(|| {
        let hold = chat_harness::StreamHold::default();
        let (mock, core, _dir) = core_for(MockConfig {
            chat: ChatBehavior::StreamingHeld,
            stream_hold: hold.clone(),
            ..Default::default()
        });
        with_account(&core);
        let key = armed(&core);
        let core = Arc::new(core);
        core.proxy_work().set_limit_for_test(1);
        core.proxy_work().set_settling_limit_for_test(0);
        let runtime = core.runtime();

        let refused = runtime.block_on(async {
            let first = open_stream(&core, &key).await;
            // The caller goes away; its turn does not.
            first.serving.abort();
            let _ = first.serving.await;
            drop(first.reader);
            assert_eq!(core.proxy_work().running(), 1);
            // Bounded: an admitted request would wait at the held upstream.
            tokio::time::timeout(
                std::time::Duration::from_secs(10),
                exchange_text(&core, &streamed_post(&key)),
            )
            .await
            .expect("refused at once rather than admitted")
        });
        let head = refused.to_ascii_lowercase();
        assert!(head.starts_with("http/1.1 503"), "{refused}");
        assert!(head.contains("retry-after: 5"), "{refused}");
        assert!(refused.contains("proxy_overloaded"), "{refused}");
        assert_eq!(
            mock.chat_hits(),
            1,
            "the refused request never went upstream"
        );

        hold.release();
        runtime.block_on(until("the abandoned turn ends", || {
            core.proxy_work().running() == 0
        }));
        assert_eq!(spending(&core), 0, "the abandoned turn settled its hold");
        let (status, body) = runtime.block_on(exchange(&core, &streamed_post(&key)));
        assert_eq!(status, 200, "and its slot is free again: {body}");
        assert!(is_whole(&body), "{body}");
    });
}

/// The full shutdown stops admitting, and waits for what it admitted: the
/// running completion reaches its caller whole and settles before the drain
/// returns.
#[test]
fn a_shutdown_drain_lets_a_running_completion_finish() {
    run(|| {
        let hold = chat_harness::StreamHold::default();
        let (mock, core, _dir) = core_for(MockConfig {
            chat: ChatBehavior::StreamingHeld,
            stream_hold: hold.clone(),
            ..Default::default()
        });
        with_account(&core);
        let key = armed(&core);
        let core = Arc::new(core);
        let runtime = core.runtime();

        let (drained, answer) = runtime.block_on(async {
            use tokio::io::AsyncReadExt;
            let mut first = open_stream(&core, &key).await;
            let draining = tokio::spawn({
                let core = Arc::clone(&core);
                async move { core.drain_proxy(std::time::Duration::from_secs(30)).await }
            });
            tokio::time::sleep(std::time::Duration::from_millis(200)).await;
            assert!(
                !draining.is_finished(),
                "the drain waits for the running completion"
            );

            // Bounded: an admitted request would wait at the held upstream.
            let (status, body) = tokio::time::timeout(
                std::time::Duration::from_secs(10),
                exchange(&core, &streamed_post(&key)),
            )
            .await
            .expect("refused at once rather than admitted");
            assert_eq!(status, 503, "nothing new is admitted: {body}");
            assert!(body.contains("shutting down"), "{body}");
            assert_eq!(mock.chat_hits(), 1, "and nothing new went upstream");

            hold.release();
            first
                .reader
                .read_to_end(&mut first.seen)
                .await
                .expect("read the rest");
            let drained = tokio::time::timeout(std::time::Duration::from_secs(20), draining)
                .await
                .expect("the drain ends once the completion has")
                .expect("drain");
            (drained, String::from_utf8_lossy(&first.seen).to_string())
        });
        assert!(drained.is_complete(), "{drained:?}");
        assert!(is_whole(&answer), "the caller got its answer: {answer}");
        assert_eq!(
            spending(&core),
            0,
            "and the hold settled before the drain ended"
        );
    });
}

/// A body still uploading when the full shutdown begins belongs to a request
/// the closed count would refuse once it arrived, so the drain does not wait
/// for it: the request is refused at once and the drain ends with nothing
/// running, rather than spending its whole grace on a stalled client.
#[test]
fn a_shutdown_drain_does_not_wait_on_an_upload() {
    run(|| {
        let (mock, core, _dir) = core_for(MockConfig::default());
        with_account(&core);
        let key = armed(&core);
        let core = Arc::new(core);
        let runtime = core.runtime();
        let address = core
            .proxy_listener
            .start(
                &core,
                &ProxySettings {
                    enabled: true,
                    bind_address: "127.0.0.1".into(),
                    bind_port: 0,
                    local_exposure: LocalExposure::Loaded,
                    backends: Vec::new(),
                    exposed_ids: Vec::new(),
                    live_key_count: 0,
                },
            )
            .expect("start the listener");

        let (drained, took, answer) = runtime.block_on(async {
            use tokio::io::{AsyncReadExt, AsyncWriteExt};
            let mut stream = tokio::net::TcpStream::connect(address)
                .await
                .expect("connect");
            let body = format!(r#"{{"model":"{MODEL}","input":["#);
            stream
                .write_all(
                    format!(
                        "POST /v1/responses HTTP/1.1\r\nHost: localhost\r\n\
                         Authorization: Bearer {key}\r\nContent-Type: application/json\r\n\
                         Content-Length: 4096\r\n\r\n{body}"
                    )
                    .as_bytes(),
                )
                .await
                .expect("write the head and part of the body");
            stream.flush().await.expect("flush");
            // Long enough for the head to be read and the body to be awaited.
            tokio::time::sleep(std::time::Duration::from_millis(300)).await;

            let started = std::time::Instant::now();
            let drained = core.drain_proxy(std::time::Duration::from_secs(8)).await;
            let took = started.elapsed();
            let mut raw = Vec::new();
            let _ = tokio::time::timeout(
                std::time::Duration::from_secs(5),
                stream.read_to_end(&mut raw),
            )
            .await;
            (drained, took, String::from_utf8_lossy(&raw).to_string())
        });
        assert!(drained.is_complete(), "{drained:?}");
        assert!(
            took < std::time::Duration::from_secs(4),
            "the drain did not wait on the upload: {took:?}"
        );
        assert!(answer.starts_with("HTTP/1.1 503"), "{answer}");
        assert!(answer.contains("shutting down"), "{answer}");
        assert_eq!(mock.chat_hits(), 0, "nothing went upstream");
    });
}

/// A completion that outlasts the drain is left, not ended: its hold stays
/// `spending`, and the next process — with no turn claiming it — recovers it
/// through the ordinary stranded-hold recovery.
#[test]
fn a_completion_the_drain_left_is_recovered_after_a_restart() {
    run(|| {
        let hold = chat_harness::StreamHold::default();
        let config = MockConfig {
            chat: ChatBehavior::StreamingHeld,
            stream_hold: hold.clone(),
            ..Default::default()
        };
        // The upstream runs on a runtime of its own so it outlives the core.
        let mock_rt = tokio::runtime::Builder::new_multi_thread()
            .enable_all()
            .build()
            .expect("mock runtime");
        let mock = mock_rt.block_on(chat_harness::start(config.clone()));
        let (_unused, core, dir) = core_for(config);
        core.runtime()
            .block_on(core.set_base_url("eidola", mock.base_url.clone()))
            .expect("point at the lasting upstream");
        with_account(&core);
        let key = armed(&core);
        let core = Arc::new(core);

        let drained = core.runtime().block_on(async {
            let first = open_stream(&core, &key).await;
            let drained = core
                .drain_proxy(std::time::Duration::from_millis(300))
                .await;
            // The process ends, and its connections with it.
            first.serving.abort();
            let _ = first.serving.await;
            drained
        });
        assert_eq!(drained.completions_running, 1, "{drained:?}");
        assert_eq!(spending(&core), 1, "the hold is in flight");

        // The process goes away with the turn still running.
        let core = Arc::try_unwrap(core)
            .ok()
            .expect("nothing left running holds the core itself");
        drop(core);

        let core = chat_harness::reopen_core(&dir, &mock.base_url);
        assert_eq!(spending(&core), 1, "the next process finds the hold");
        let recovered = core
            .runtime()
            .block_on(core.recover_spending_credentials("eidola"))
            .expect("recovery");
        assert_eq!(
            recovered.len(),
            1,
            "and no turn claims it, so it is recovered"
        );
        assert_eq!(spending(&core), 0);
        hold.release();
    });
}

// ---------------------------------------------------------------------------
// A caller that leaves an upstream that has stopped
// ---------------------------------------------------------------------------

/// `request` sent over a connection of its own: the task serving it, and the
/// caller's end, for a test to abandon as a caller that goes away.
async fn asking(
    core: &Arc<AppCore>,
    request: &str,
) -> (tokio::task::JoinHandle<()>, tokio::io::DuplexStream) {
    use tokio::io::AsyncWriteExt;

    let (mut client, server) = tokio::io::duplex(1024 * 1024);
    let serving = tokio::spawn(http::serve_connection(
        Arc::clone(core),
        server,
        Shutdown::default(),
    ));
    client
        .write_all(request.as_bytes())
        .await
        .expect("write the request");
    client.flush().await.expect("flush");
    (serving, client)
}

/// The caller goes: its connection's task ends and its end is dropped.
async fn leave(serving: tokio::task::JoinHandle<()>, client: tokio::io::DuplexStream) {
    serving.abort();
    let _ = serving.await;
    drop(client);
}

/// The Record's rows for chat completions whose error says the caller left.
fn left_rows(core: &AppCore) -> usize {
    core.runtime()
        .block_on(core.list_requests(50, 0))
        .expect("record")
        .iter()
        .filter(|r| is_ask(&r.path))
        .filter(|r| {
            r.error
                .as_deref()
                .is_some_and(|e| e.contains("caller went away"))
        })
        .count()
}

/// REGRESSION: **a turn that owes nothing ends with its caller.** A backend
/// that accepts a request and never answers held the turn, and with it a
/// completion slot, for as long as it stayed silent, caller or none: enough of
/// them and the proxy answered every tool `503` until it restarted. With no
/// hold to settle there is nothing at the end worth waiting for, so the
/// caller's departure drops the upstream request and returns the slot at once,
/// on either transport, and the Record says why the exchange ended.
#[test]
fn a_caller_that_leaves_a_silent_backend_frees_its_slot() {
    run(|| {
        let hold = chat_harness::StreamHold::default();
        let (mock, core, _dir) = core_for(MockConfig {
            chat: ChatBehavior::Silent,
            stream_hold: hold.clone(),
            ..Default::default()
        });
        let key = external_key(&core, &mock);
        let core = Arc::new(core);
        let runtime = core.runtime();

        for (n, stream) in [false, true].into_iter().enumerate() {
            let request = post(
                "/v1/responses",
                &key,
                &format!(
                    r#"{{"model":"m@acme","stream":{stream},"input":[{{"role":"user","content":"hi"}}]}}"#
                ),
            );
            runtime.block_on(async {
                let (serving, client) = asking(&core, &request).await;
                until("the backend has the request", || hold.waiting() == 1).await;
                assert_eq!(core.proxy_work().running(), 1);
                leave(serving, client).await;
                until("the slot comes back with the caller", || {
                    core.proxy_work().running() == 0
                })
                .await;
                until("the upstream request is dropped", || {
                    hold.abandoned() == n + 1
                })
                .await;
            });
            assert_eq!(left_rows(&core), n + 1, "stream: {stream}");
        }
        hold.release();
    });
}

/// A direct engine bills nothing, so a caller that leaves its blocking answer
/// ends the turn there, though the node keeps writing its padding: the slot
/// is not held to the node's whole-exchange bound for nobody.
#[test]
fn a_caller_that_leaves_a_direct_engine_frees_its_slot() {
    use chat_harness::engine::{self as fake_engine, NodeConfig, NodeReply};
    run(|| {
        let (node, core, _dir) = fake_engine::core_with_engine(
            NodeConfig {
                script: vec![NodeReply::PadForever],
                ..NodeConfig::default()
            },
            fake_engine::engine_catalog(None, None),
        );
        let key = core.runtime().block_on(async {
            core.set_proxy_backend_exposed(fake_engine::ENGINE_ID.to_string(), true)
                .await
                .expect("expose");
            core.create_proxy_key("a tool".to_string())
                .await
                .expect("mint")
                .key
        });
        let core = Arc::new(core);
        let model = fake_engine::engine_model();
        let request = post(
            "/v1/responses",
            &key,
            &format!(r#"{{"model":"{model}","input":[{{"role":"user","content":"hi"}}]}}"#),
        );
        core.runtime().block_on(async {
            let (serving, client) = asking(&core, &request).await;
            until("the node has the request", || node.asked().len() == 1).await;
            tokio::time::sleep(std::time::Duration::from_millis(200)).await;
            assert_eq!(core.proxy_work().running(), 1, "the node is padding");
            leave(serving, client).await;
            until("the slot comes back with the caller", || {
                core.proxy_work().running() == 0
            })
            .await;
        });
        assert_eq!(left_rows(&core), 1);
    });
}

/// A turn that bills reads on after its caller has gone, because its refunds
/// arrive at the end of the answer, and **that wait is bounded**: a gateway
/// writes a frame on every tick, so one silent past the idle bound has
/// stopped. The read fails there, the hold settles through recovery as for
/// any cut stream, and only then does the slot come back.
#[test]
fn a_billed_turn_left_on_a_silent_gateway_settles_and_frees_its_slot() {
    run_with_short_deadlines(|| {
        eidola_app_core::proxy::route::set_gateway_stream_idle_for_test(500);
        let hold = chat_harness::StreamHold::default();
        let (mock, core, _dir) = core_for(MockConfig {
            chat: ChatBehavior::StreamingHeld,
            stream_hold: hold.clone(),
            ..Default::default()
        });
        with_account(&core);
        let key = armed(&core);
        let core = Arc::new(core);
        for (n, stream) in [false, true].into_iter().enumerate() {
            let request = post(
                "/v1/responses",
                &key,
                &format!(
                    r#"{{"model":"{MODEL}","stream":{stream},"input":[{{"role":"user","content":"hi"}}]}}"#
                ),
            );
            core.runtime().block_on(async {
                let (serving, client) = asking(&core, &request).await;
                until("the gateway is holding its stream", || {
                    hold.waiting() == n + 1
                })
                .await;
                leave(serving, client).await;
                assert_eq!(
                    core.proxy_work().running(),
                    1,
                    "a billed turn waits for its settlement"
                );
                until("the silent gateway is given up on and settled", || {
                    core.proxy_work().running() == 0
                })
                .await;
            });
            assert!(mock.refund_hits() > n as u64, "settled through recovery");
            assert_eq!(
                spending(&core),
                0,
                "the hold settled before the slot came back (stream: {stream})"
            );
        }
        hold.release();
    });
}

/// **Silence after `[DONE]` is the end of a whole answer, not a failure.** A
/// gateway whose answer, refunds and `[DONE]` have all arrived and whose body
/// then never ends gives its caller that answer whole, with no failure after
/// it, on either transport, and the hold settles from its in-band
/// refunds.
#[test]
fn a_gateway_answer_whose_body_never_ends_is_whole() {
    run_with_short_deadlines(|| {
        eidola_app_core::proxy::route::set_gateway_stream_idle_for_test(300);
        let hold = chat_harness::StreamHold::default();
        let (mock, core, _dir) = core_for(MockConfig {
            chat: ChatBehavior::StreamingDoneThenHeld,
            stream_hold: hold.clone(),
            ..Default::default()
        });
        with_account(&core);
        let key = armed(&core);
        let core = Arc::new(core);
        let runtime = core.runtime();

        let streamed = runtime.block_on(exchange_text(&core, &streamed_post(&key)));
        assert!(
            is_whole(&streamed),
            "the answer is whole, and nothing follows it: {streamed}"
        );

        let (status, body) = runtime.block_on(exchange(
            &core,
            &post(
                "/v1/responses",
                &key,
                &format!(r#"{{"model":"{MODEL}","input":[{{"role":"user","content":"hi"}}]}}"#),
            ),
        ));
        assert_eq!(status, 200, "{body}");

        assert_eq!(mock.refund_hits(), 0, "both settled in band");
        assert_eq!(spending(&core), 0);
        hold.release();
    });
}

/// **A whole body the gateway stops writing partway is given up on too**: an
/// error document, or an answer that is not the stream asked for, is written
/// at once, so a billed turn that reads one for nobody is held to the
/// gateway's idle bound like its stream, and settles through recovery.
#[test]
fn a_billed_body_that_stops_partway_settles_and_frees_its_slot() {
    for (status, stream) in [(500, false), (500, true), (200, true)] {
        run_with_short_deadlines(move || {
            eidola_app_core::proxy::route::set_gateway_stream_idle_for_test(300);
            let hold = chat_harness::StreamHold::default();
            let (mock, core, _dir) = core_for(MockConfig {
                chat: ChatBehavior::BodyHeld(status),
                stream_hold: hold.clone(),
                ..Default::default()
            });
            with_account(&core);
            let key = armed(&core);
            let core = Arc::new(core);
            let request = post(
                "/v1/responses",
                &key,
                &format!(
                    r#"{{"model":"{MODEL}","stream":{stream},"input":[{{"role":"user","content":"hi"}}]}}"#
                ),
            );
            core.runtime().block_on(async {
                let (serving, client) = asking(&core, &request).await;
                until("the gateway is holding its body", || hold.waiting() == 1).await;
                leave(serving, client).await;
                until("the stopped body is given up on and settled", || {
                    core.proxy_work().running() == 0
                })
                .await;
            });
            assert!(
                mock.refund_hits() >= 1,
                "settled through recovery ({status}, stream: {stream})"
            );
            assert_eq!(spending(&core), 0, "({status}, stream: {stream})");
            hold.release();
        });
    }
}

/// **A refund in hand when the gateway went silent is settled on.** The
/// metadata event's JSON arrived whole, short only of the blank line that
/// ends it, and the stream then stopped: the answer is refused as incomplete,
/// on either transport, but the hold settles from the refund rather than from
/// a recovery with nothing to give.
#[test]
fn a_refund_whole_before_the_gateway_went_silent_is_settled_on() {
    run_with_short_deadlines(|| {
        eidola_app_core::proxy::route::set_gateway_stream_idle_for_test(300);
        let hold = chat_harness::StreamHold::default();
        let (mock, core, _dir) = core_for(MockConfig {
            chat: ChatBehavior::StreamingRefundThenHeld,
            stream_hold: hold.clone(),
            refund: RefundMode::NotStored,
            ..Default::default()
        });
        with_account(&core);
        let key = armed(&core);
        let core = Arc::new(core);
        for stream in [false, true] {
            let request = post(
                "/v1/responses",
                &key,
                &format!(
                    r#"{{"model":"{MODEL}","stream":{stream},"input":[{{"role":"user","content":"hi"}}]}}"#
                ),
            );
            let answer = core.runtime().block_on(exchange_text(&core, &request));
            assert!(
                answer.contains("stopped sending"),
                "refused as incomplete (stream: {stream}): {answer}"
            );
            assert_eq!(spending(&core), 0, "settled in band (stream: {stream})");
        }
        assert_eq!(mock.refund_hits(), 0, "recovery is for an absent token");
        hold.release();
    });
}

/// **A billed completion settles once, from the same place, on either
/// transport**: the refund in the answer is the one that settles, an answer
/// without one is settled by recovery, and an upstream refusal is an answer
/// like any other. Whichever it was, the hold is over, the credential has one
/// successor, and the exchange has one row.
#[test]
fn both_transports_settle_a_hold_alike() {
    const CHARGED: u128 = 17;
    let cases = [
        // `RefundMode::NotStored`: the copy in the answer is the only one.
        (
            ChatBehavior::StreamingWithMetadataRefund,
            RefundMode::NotStored,
            200,
        ),
        (
            ChatBehavior::Non2xxWithRefund(503),
            RefundMode::NotStored,
            503,
        ),
        (ChatBehavior::OkStreaming, RefundMode::Succeed, 200),
        (ChatBehavior::Non2xx(503), RefundMode::Succeed, 503),
    ];
    for (case, (chat, refund, answered)) in cases.into_iter().enumerate() {
        for stream in [false, true] {
            run(move || {
                let at = format!("case {case}, stream: {stream}");
                let in_band = matches!(refund, RefundMode::NotStored);
                let (mock, core, _dir) = core_for(MockConfig {
                    chat,
                    refund,
                    settled_charge: Some(CHARGED),
                    ..Default::default()
                });
                with_account(&core);
                let key = armed(&core);
                let core = Arc::new(core);
                let (status, body) = core.runtime().block_on(exchange(
                    &core,
                    &post(
                        "/v1/responses",
                        &key,
                        &format!(
                            r#"{{"model":"{MODEL}","stream":{stream},"input":[{{"role":"user","content":"hi"}}]}}"#
                        ),
                    ),
                ));
                assert_eq!(status, answered, "{at}: {body}");
                assert!(!body.contains("\"refund\""), "{at}: {body}");
                assert_eq!(mock.refund_hits() == 0, in_band, "{at}");

                let wallet = core
                    .runtime()
                    .block_on(core.wallet_lifecycle("eidola"))
                    .expect("wallet");
                let of = |state: &str| wallet.iter().filter(|c| c.state == state).count();
                assert_eq!(of("spending"), 0, "{at}: {wallet:?}");
                assert_eq!(of("spent"), 1, "{at}: {wallet:?}");
                assert_eq!(of("active"), 1, "{at}: {wallet:?}");
                let rows = core
                    .runtime()
                    .block_on(core.list_requests(20, 0))
                    .expect("record");
                let rows = rows.iter().filter(|r| is_ask(&r.path)).count();
                assert_eq!(rows, 1, "{at}");
            });
        }
    }
}

/// A billed error body cut after its refunds settles from them, on either
/// transport: the read fails, but the credential's successor arrived whole.
#[test]
fn a_billed_error_body_cut_after_its_refund_settles_in_band() {
    run(|| {
        let (mock, core, _dir) = core_for(MockConfig {
            chat: ChatBehavior::Non2xxWithRefundCutShort(503),
            refund: RefundMode::NotStored,
            ..Default::default()
        });
        with_account(&core);
        let key = armed(&core);
        let core = Arc::new(core);
        for stream in [false, true] {
            let (status, body) = core.runtime().block_on(exchange(
                &core,
                &post(
                    "/v1/responses",
                    &key,
                    &format!(
                        r#"{{"model":"{MODEL}","stream":{stream},"input":[{{"role":"user","content":"hi"}}]}}"#
                    ),
                ),
            ));
            assert!(status >= 500, "stream: {stream}: {status} {body}");
            assert_eq!(spending(&core), 0, "settled in band (stream: {stream})");
        }
        assert_eq!(mock.refund_hits(), 0, "recovery is for an absent token");
    });
}

/// **Opening a route owes nothing**, and a local engine loading on demand can
/// take minutes to open one: a caller that goes meanwhile ends the turn and
/// returns its slot, rather than leaving it held until the load's own
/// deadline.
#[test]
fn a_caller_that_leaves_a_loading_engine_frees_its_slot() {
    run(move || {
        let (_mock, core, dir) = core_for(MockConfig::default());
        core.runtime()
            .block_on(core.test_add_local_model("m"))
            .expect("add the model");
        let engine = dir.path().join("sleeping-llama-server");
        std::fs::write(&engine, b"#!/bin/sh\nexec sleep 600\n").expect("write engine");
        {
            use std::os::unix::fs::PermissionsExt;
            std::fs::set_permissions(&engine, std::fs::Permissions::from_mode(0o755))
                .expect("chmod");
        }
        core.set_llama_server_path(Some(engine.to_string_lossy().into_owned()))
            .expect("engine path");
        let key = core.runtime().block_on(async {
            core.update_proxy_settings(ProxySettingsUpdate {
                local_exposure: Some(eidola_app_core::proxy::LocalExposure::Downloaded),
                ..Default::default()
            })
            .await
            .expect("open the permission");
            core.set_proxy_backend_exposed("local".to_string(), true)
                .await
                .expect("expose");
            core.create_proxy_key("a tool".to_string())
                .await
                .expect("mint")
                .key
        });
        let core = Arc::new(core);
        let request = post(
            "/v1/responses",
            &key,
            r#"{"model":"m@local","input":[{"role":"user","content":"hi"}]}"#,
        );
        core.runtime().block_on(async {
            let (serving, client) = asking(&core, &request).await;
            until("the engine is loading", || {
                core.test_engine_spawn_count() == 1
            })
            .await;
            assert_eq!(core.proxy_work().running(), 1);
            leave(serving, client).await;
            until("the slot comes back with the caller", || {
                core.proxy_work().running() == 0
            })
            .await;
        });
    });
}

/// The settlement's own wait is bounded too: a recovery that never answers
/// leaves the hold `spending` for a later recovery, as a failed one does,
/// rather than holding the slot for as long as the gateway stalls.
#[test]
fn a_billed_turn_whose_recovery_stalls_still_frees_its_slot() {
    run_with_short_deadlines(|| {
        eidola_app_core::proxy::route::set_gateway_stream_idle_for_test(500);
        let hold = chat_harness::StreamHold::default();
        let (mock, core, _dir) = core_for(MockConfig {
            chat: ChatBehavior::StreamingHeld,
            stream_hold: hold.clone(),
            refund: RefundMode::StallAfter(0),
            ..Default::default()
        });
        with_account(&core);
        core.set_spend_recovery_timeout_for_test(std::time::Duration::from_millis(500));
        let key = armed(&core);
        let core = Arc::new(core);
        let request = post(
            "/v1/responses",
            &key,
            &format!(r#"{{"model":"{MODEL}","input":[{{"role":"user","content":"hi"}}]}}"#),
        );
        core.runtime().block_on(async {
            let (serving, client) = asking(&core, &request).await;
            until("the gateway is holding its stream", || hold.waiting() == 1).await;
            leave(serving, client).await;
            until("the stalled recovery is given up on", || {
                core.proxy_work().running() == 0
            })
            .await;
        });
        assert!(mock.refund_hits() >= 1, "recovery was asked");
        assert_eq!(spending(&core), 1, "the hold is left for a later recovery");
        hold.release();
    });
}

/// A billed completion asked of `MODEL`, blocking or streamed.
fn billed_post(key: &str, stream: bool) -> String {
    post(
        "/v1/responses",
        key,
        &format!(
            r#"{{"model":"{MODEL}","stream":{stream},"input":[{{"role":"user","content":"hi"}}]}}"#
        ),
    )
}

/// What the wallet holds `spending`, from inside the core's runtime.
async fn spending_now(core: &AppCore) -> usize {
    core.wallet_spending_credentials("eidola")
        .await
        .expect("wallet")
        .len()
}

/// REGRESSION: **a billed turn whose caller has gone holds no slot while it
/// waits to settle.** A gateway that stops before its head is waited on for
/// the request's whole bound (past the gateway's own half-hour deadline: the
/// head of a declared prefix may legitimately wait that long, and the hold
/// settles only once the request has ended), and held against the cap a
/// handful of those turned every new completion away for that long. The
/// caller's departure moves the turn to the count of turns settling for
/// departed callers, so its slot serves the next caller at once, on either
/// transport; the wait itself is unchanged, and once the gateway ends the
/// request the hold settles through recovery.
#[test]
fn a_billed_turn_left_before_its_head_gives_its_slot_back() {
    run(|| {
        let hold = chat_harness::StreamHold::default();
        let (mock, core, _dir) = core_for(MockConfig {
            chat: ChatBehavior::Silent,
            stream_hold: hold.clone(),
            ..Default::default()
        });
        with_account(&core);
        let key = armed(&core);
        let core = Arc::new(core);
        core.proxy_work().set_limit_for_test(1);

        core.runtime().block_on(async {
            for (n, stream) in [false, true].into_iter().enumerate() {
                // The one slot: the first turn's, given back, is the second's.
                let (serving, client) = asking(&core, &billed_post(&key, stream)).await;
                until("the gateway has the request", || hold.waiting() == n + 1).await;
                assert_eq!(core.proxy_work().serving(), 1);
                leave(serving, client).await;
                until("the slot goes back with the caller", || {
                    core.proxy_work().serving() == 0
                })
                .await;
                assert_eq!(
                    core.proxy_work().settling(),
                    n + 1,
                    "the turn still runs, outside the cap (stream: {stream})"
                );
                assert_eq!(spending_now(&core).await, n + 1, "its hold is in flight");
            }
            assert_eq!(hold.abandoned(), 0, "no request was dropped for nobody");

            hold.release();
            until("the turns end once the gateway ends their requests", || {
                core.proxy_work().running() == 0
            })
            .await;
            assert_eq!(spending_now(&core).await, 0, "both holds settled");
        });
        assert!(mock.refund_hits() >= 2, "settled through recovery");
    });
}

/// The turns settling for departed callers are a stated number too. With
/// that count full, a turn whose caller goes keeps its slot, so what departed
/// callers can leave running stays bounded, and a newcomer past the cap is
/// told to come back; both settle once their gateway ends their requests.
#[test]
fn a_departed_callers_turn_keeps_its_slot_while_the_settling_count_is_full() {
    run(|| {
        let hold = chat_harness::StreamHold::default();
        let (mock, core, _dir) = core_for(MockConfig {
            chat: ChatBehavior::Silent,
            stream_hold: hold.clone(),
            ..Default::default()
        });
        with_account(&core);
        let key = armed(&core);
        let core = Arc::new(core);
        core.proxy_work().set_limit_for_test(1);
        core.proxy_work().set_settling_limit_for_test(1);

        let refused = core.runtime().block_on(async {
            let (serving, client) = asking(&core, &billed_post(&key, true)).await;
            until("the gateway has the first request", || hold.waiting() == 1).await;
            leave(serving, client).await;
            until("the first turn leaves the cap", || {
                core.proxy_work().settling() == 1
            })
            .await;

            let (serving, client) = asking(&core, &billed_post(&key, true)).await;
            until("the gateway has the second request", || hold.waiting() == 2).await;
            leave(serving, client).await;
            tokio::time::sleep(std::time::Duration::from_millis(200)).await;
            assert_eq!(core.proxy_work().serving(), 1, "no room: the slot is kept");
            assert_eq!(core.proxy_work().settling(), 1);

            tokio::time::timeout(
                std::time::Duration::from_secs(10),
                exchange_text(&core, &billed_post(&key, true)),
            )
            .await
            .expect("refused at once rather than admitted")
        });
        assert!(refused.starts_with("HTTP/1.1 503"), "{refused}");
        assert!(refused.contains("proxy_overloaded"), "{refused}");
        assert_eq!(
            mock.chat_hits(),
            2,
            "the refused request never went upstream"
        );

        hold.release();
        core.runtime().block_on(until("both turns settle", || {
            core.proxy_work().running() == 0
        }));
        assert_eq!(spending(&core), 0);
    });
}

/// A turn settling for a departed caller is still running when the full
/// shutdown's drain ends: it is left with the rest, its hold `spending`, and
/// the next process recovers that hold through the stranded-hold recovery.
#[test]
fn a_turn_settling_for_a_departed_caller_is_recovered_after_a_restart() {
    run(|| {
        let hold = chat_harness::StreamHold::default();
        let config = MockConfig {
            chat: ChatBehavior::Silent,
            stream_hold: hold.clone(),
            ..Default::default()
        };
        // The upstream runs on a runtime of its own so it outlives the core.
        let mock_rt = tokio::runtime::Builder::new_multi_thread()
            .enable_all()
            .build()
            .expect("mock runtime");
        let mock = mock_rt.block_on(chat_harness::start(config.clone()));
        let (_unused, core, dir) = core_for(config);
        core.runtime()
            .block_on(core.set_base_url("eidola", mock.base_url.clone()))
            .expect("point at the lasting upstream");
        with_account(&core);
        let key = armed(&core);
        let core = Arc::new(core);

        let drained = core.runtime().block_on(async {
            let (serving, client) = asking(&core, &billed_post(&key, true)).await;
            until("the gateway has the request", || hold.waiting() == 1).await;
            leave(serving, client).await;
            until("the turn leaves the cap", || {
                core.proxy_work().settling() == 1
            })
            .await;
            core.drain_proxy(std::time::Duration::from_millis(300))
                .await
        });
        assert_eq!(drained.completions_running, 1, "{drained:?}");
        assert_eq!(spending(&core), 1, "the hold is in flight");

        let core = Arc::try_unwrap(core)
            .ok()
            .expect("nothing left running holds the core itself");
        drop(core);

        let core = chat_harness::reopen_core(&dir, &mock.base_url);
        assert_eq!(spending(&core), 1, "the next process finds the hold");
        let recovered = core
            .runtime()
            .block_on(core.recover_spending_credentials("eidola"))
            .expect("recovery");
        assert_eq!(recovered.len(), 1, "and recovers it");
        assert_eq!(spending(&core), 0);
        hold.release();
    });
}

// ---------------------------------------------------------------------------
// The settings the pane writes
// ---------------------------------------------------------------------------

#[test]
fn the_settings_round_trip_and_refuse_what_cannot_be_bound() {
    run(|| {
        let (_mock, core, _dir) = core_for(MockConfig::default());
        let runtime = core.runtime();

        let initial = runtime.block_on(core.proxy_settings()).expect("settings");
        assert!(!initial.enabled, "off until the reader turns it on");
        assert!(initial.is_loopback(), "and loopback until they move it");
        assert_eq!(initial.live_key_count, 0);

        let moved = runtime
            .block_on(core.update_proxy_settings(ProxySettingsUpdate {
                enabled: Some(true),
                bind_address: Some("0.0.0.0".into()),
                bind_port: Some(9911),
                ..Default::default()
            }))
            .expect("write");
        assert!(moved.enabled);
        assert_eq!(moved.bind_port, 9911);
        assert!(
            !moved.is_loopback(),
            "the pane's warning band reads exactly this"
        );

        // A refusal leaves zero trace: validation runs before the first write.
        assert!(
            runtime
                .block_on(core.update_proxy_settings(ProxySettingsUpdate {
                    bind_address: Some("localhost".into()),
                    ..Default::default()
                }))
                .is_err(),
            "a name is refused rather than resolved"
        );
        let after = runtime.block_on(core.proxy_settings()).expect("settings");
        assert_eq!(after.bind_address, "0.0.0.0", "nothing moved");
    });
}

#[test]
fn two_settings_writes_each_move_only_their_own_column() {
    run(|| {
        // **Two controls used before the first settles are two writes**, and a
        // read-modify-write of the whole row lets the last one restore the
        // other's old value — the reader watches a switch they flipped flip
        // back. Each write names its own column and nothing else, so the two
        // compose whatever order they land in.
        let (_mock, core, _dir) = core_for(MockConfig::default());
        let runtime = core.runtime();

        let (enabled, exposure) = runtime.block_on(async {
            tokio::join!(
                core.update_proxy_settings(ProxySettingsUpdate {
                    enabled: Some(true),
                    ..Default::default()
                }),
                core.update_proxy_settings(ProxySettingsUpdate {
                    local_exposure: Some(eidola_app_core::proxy::LocalExposure::Downloaded),
                    ..Default::default()
                }),
            )
        });
        enabled.expect("enable");
        exposure.expect("exposure");

        let settled = runtime.block_on(core.proxy_settings()).expect("settings");
        assert!(settled.enabled, "the enable survived the exposure write");
        assert_eq!(
            settled.local_exposure,
            eidola_app_core::proxy::LocalExposure::Downloaded,
            "and the exposure survived the enable"
        );
        assert_eq!(
            settled.bind_address, "127.0.0.1",
            "a column nothing named keeps its value"
        );
    });
}

#[test]
fn a_key_is_shown_once_and_stored_only_as_a_digest() {
    run(|| {
        let (_mock, core, _dir) = core_for(MockConfig::default());
        let runtime = core.runtime();

        let minted = runtime
            .block_on(core.create_proxy_key("my editor".into()))
            .expect("mint");
        assert!(minted.key.starts_with(eidola_app_core::proxy::KEY_PREFIX));
        assert!(minted.key.starts_with(&minted.info.prefix));

        let listed = runtime.block_on(core.proxy_keys()).expect("list");
        assert_eq!(listed.len(), 1);
        assert_eq!(listed[0].label, "my editor");
        assert_eq!(
            listed[0].prefix, minted.info.prefix,
            "enough to tell rows apart"
        );
        assert!(
            listed[0].prefix.len() < minted.key.len(),
            "and never the whole key — there is no second chance to show it"
        );

        // The digest is what authenticates, so the key itself still works
        // while nothing on disk can reproduce it.
        assert!(
            runtime
                .block_on(core.authenticate_proxy_key(minted.key.clone()))
                .expect("auth")
                .is_some()
        );
        assert!(
            !runtime
                .block_on(core.authenticate_proxy_key(minted.info.prefix.clone()))
                .expect("auth")
                .is_some(),
            "what the pane shows is not a key"
        );

        // A key needs a name, so a reader can tell later which tool holds it.
        assert!(
            runtime
                .block_on(core.create_proxy_key("  ".into()))
                .is_err(),
            "a blank name is refused"
        );
    });
}

/// REGRESSION: **a stream that never opened can still carry its refund.**
///
/// The server spends the credential before it dispatches, so a streaming
/// request that fails after the nullifier is recorded — request validation,
/// `send_stream`, a spend-proof re-encode — answers with a refund-bearing JSON
/// error body rather than an SSE stream. Persisting that token for recovery is
/// best-effort there, so when it fails the in-band copy is the only one: this
/// branch passed `None` to settlement, recovery answered nothing, and the
/// credential stayed `spending` for good.
///
/// Third door, one rule: the refund the server *hands* us settles, and
/// recovery is what absence falls back to. `RefundMode::Fail` is the server
/// whose persistence failed, so a passing test cannot be recovery in disguise.
#[test]
fn a_pre_stream_failure_still_settles_from_the_refund_it_carried() {
    run(|| {
        let (mock, core, _dir) = core_for(MockConfig {
            chat: ChatBehavior::Non2xxWithRefund(503),
            refund: RefundMode::Fail,
            ..Default::default()
        });
        with_account(&core);
        let key = armed(&core);
        let core = Arc::new(core);
        let runtime = core.runtime();

        let (status, body) = runtime.block_on(exchange(
            &core,
            &post(
                "/v1/responses",
                &key,
                &format!(
                    r#"{{"model":"{MODEL}","input":[{{"role":"user","content":"hi"}}],"stream":true}}"#
                ),
            ),
        ));
        assert_eq!(status, 503, "the upstream's own status is passed through");
        assert!(
            !body.contains("\"refund\""),
            "no credential material travels downstream, on this arm either: {body}"
        );

        let wallet = runtime
            .block_on(core.wallet_lifecycle("eidola"))
            .expect("wallet");
        assert!(
            wallet.iter().any(|c| c.state == "spent"),
            "the token in the error body settled the hold: {wallet:?}"
        );
        assert!(
            !wallet.iter().any(|c| c.state == "spending"),
            "a failed stream must not strand a spent credential: {wallet:?}"
        );
        assert_eq!(
            mock.refund_hits(),
            0,
            "recovery is the fallback for an absent token, not the first move"
        );
    });
}

/// REGRESSION: **the Record keeps a bounded body, and says when it did.**
///
/// Every upstream chunk was retained until the stream ended so it could be
/// written to a `request` row. An authenticated caller names its own ceiling
/// against whatever backend is exposed, so one request could cost this process
/// the whole answer in memory and then the same bytes again in the database.
///
/// Capping alone would be the worse bug: a Record row holding the first
/// megabyte of a larger answer and claiming to be whole is a trail that lies,
/// which is the one thing it may never be. So the seal states both numbers, in
/// the payload, in a form no upstream sends by accident — and the delivery
/// downstream is untouched, because what the cap bounds is retention.
#[test]
fn an_oversized_answer_is_recorded_as_the_truncation_it_is() {
    run(|| {
        let (_mock, core, _dir) = core_for(MockConfig {
            chat: ChatBehavior::OkStreamingOversized,
            ..Default::default()
        });
        with_account(&core);
        let key = armed(&core);
        let core = Arc::new(core);
        let runtime = core.runtime();

        let (status, body) = runtime.block_on(exchange(
            &core,
            &post(
                "/v1/responses",
                &key,
                &format!(
                    r#"{{"model":"{MODEL}","input":[{{"role":"user","content":"hi"}}],"stream":true}}"#
                ),
            ),
        ));
        assert_eq!(status, 200, "the answer is delivered in full");
        assert!(
            body.len() > 1_200_000,
            "delivery is not what the cap bounds: {} bytes",
            body.len()
        );

        let requests = runtime.block_on(core.list_requests(20, 0)).expect("record");
        let row = requests
            .iter()
            .find(|r| is_ask(&r.path))
            .expect("the exchange is in the Record");
        let detail = runtime
            .block_on(core.request_detail(row.id.clone()))
            .expect("detail")
            .expect("the row");
        let recorded = detail.response_body.expect("a recorded body");
        assert!(
            recorded.len() < 1_200_000,
            "what is retained is bounded: {} bytes",
            recorded.len()
        );
        let text = String::from_utf8_lossy(&recorded);
        assert!(
            text.contains("this Record entry keeps the first"),
            "and a partial says it is one: {}",
            &text[text.len().saturating_sub(300)..]
        );
    });
}

/// REGRESSION: **the listing offers what the route would serve, and the
/// route serves only what the change gate passes.**
///
/// A running engine is not enough: the lease reads the model's row first
/// (`gate_local_model_for_turn`), so an engine whose model is not added — forgotten
/// while it ran, or never added — is refused there, and a listing that offered
/// it would promise a model every request for it is refused. Under `Loaded`
/// the listing is the leasable engines whose model is selectable: the same
/// two halves the route asks.
#[test]
fn a_ready_engine_offers_only_a_model_the_route_would_serve() {
    run(|| {
        let (mock, core, _dir) = core_for(MockConfig::default());
        let key = core.runtime().block_on(async {
            core.set_proxy_backend_exposed("local".to_string(), true)
                .await
                .expect("expose local");
            core.create_proxy_key("a tool".to_string())
                .await
                .expect("mint")
                .key
        });
        // One ready engine with no model behind it, one with an added model.
        core.test_register_loaded_local_model("orphaned", 5199, chat_harness::ANY_WEIGHTS);
        chat_harness::local_engine(&core, "added", mock.port());
        let core = Arc::new(core);
        let runtime = core.runtime();

        let (status, body) = runtime.block_on(exchange(&core, &get("/v1/models", Some(&key))));
        assert_eq!(status, 200, "{body}");
        assert!(body.contains("added@local"), "{body}");
        assert!(
            !body.contains("orphaned@local"),
            "an engine the route would refuse is not offered: {body}"
        );
        let listed = body.matches("\"id\"").count();
        assert_eq!(listed, 1, "one servable engine, one entry: {body}");

        let (status, body) = runtime.block_on(exchange(
            &core,
            &post(
                "/v1/responses",
                &key,
                r#"{"model":"orphaned@local","input":[{"role":"user","content":"hi"}]}"#,
            ),
        ));
        assert_ne!(status, 200, "and the route refuses it: {body}");
    });
}

/// REGRESSION: **the latch is asked where the spending starts, not where the
/// request arrives.**
///
/// This function grew an `await` between the check and the dispatch twice —
/// authentication, then `Limited::collect()` reading a body a slow client is
/// still uploading — and each time the gap re-opened: a request that had passed
/// every check resumed after teardown began and went on to spend. A third point
/// check would only move the next gap, so the authoritative question is asked
/// inside `completions_response`, on the last line before either dispatch.
///
/// **And this interleaving *is* schedulable**, unlike the authentication one
/// the earlier round could only pin by outcome: the body arrives in two writes
/// and the latch is thrown between them, which is exactly a slow uploader
/// riding into a teardown.
#[test]
fn a_latch_thrown_while_the_body_uploads_starts_no_work() {
    run(|| {
        let (mock, core, _dir) = core_for(MockConfig {
            chat: ChatBehavior::OkBlocking,
            ..Default::default()
        });
        with_account(&core);
        let key = armed(&core);
        let core = Arc::new(core);
        let runtime = core.runtime();

        let shutdown = Shutdown::default();
        let answer = runtime.block_on(async {
            use tokio::io::{AsyncReadExt, AsyncWriteExt};
            let (client, server) = tokio::io::duplex(64 * 1024);
            let serving = tokio::spawn(http::serve_connection(
                Arc::clone(&core),
                server,
                shutdown.clone(),
            ));
            let (mut reader, mut writer) = tokio::io::split(client);

            let body =
                format!(r#"{{"model":"{MODEL}","input":[{{"role":"user","content":"hi"}}]}}"#);
            // Headers and the first half of the body: the request is admitted,
            // authenticated, and then parked inside `Limited::collect()`.
            let (head, tail) = body.split_at(body.len() / 2);
            writer
                .write_all(
                    format!(
                        "POST /v1/responses HTTP/1.1\r\nHost: localhost\r\n\
                         Connection: close\r\nAuthorization: Bearer {key}\r\n\
                         Content-Type: application/json\r\nContent-Length: {}\r\n\r\n{head}",
                        body.len()
                    )
                    .as_bytes(),
                )
                .await
                .expect("write the head");
            writer.flush().await.expect("flush");
            // Let the connection reach the body read before teardown begins.
            tokio::time::sleep(std::time::Duration::from_millis(50)).await;

            shutdown.latch();

            writer
                .write_all(tail.as_bytes())
                .await
                .expect("write the tail");
            writer.flush().await.expect("flush");
            let mut raw = Vec::new();
            let _ = reader.read_to_end(&mut raw).await;
            let _ = serving.await;
            String::from_utf8_lossy(&raw).to_string()
        });

        assert!(
            answer.contains("503"),
            "a process that has begun teardown serves nothing, however far the request had got: \
             {answer}"
        );
        assert_eq!(
            mock.chat_hits(),
            0,
            "and it starts no billed work on the way to saying so"
        );
    });
}

/// REGRESSION: **a socket that says nothing must not hold a slot for ever.**
///
/// Admission happens before authentication — the key is in a header nobody has
/// sent yet — so a peer that opens a connection and writes nothing occupies one
/// of the listener's slots with no credential and no request. hyper *has* a
/// thirty-second default here and it is **inert without a timer**: `Time::Empty`
/// turns the default into `None` and logs "timeout has default, but no timer
/// set", so the builder has to be given one.
///
/// The property is that the connection ends on its own. Its slot is then reaped
/// by the listener's own `try_join_next` sweep, which is what lets the next
/// caller in.
#[test]
fn a_connection_that_says_nothing_is_reaped() {
    run_with_short_deadlines(|| {
        let (_mock, core, _dir) = core_for(MockConfig::default());
        let core = Arc::new(core);
        let runtime = core.runtime();

        // The seam moves the number, never the mechanism — the same builder,
        // the same timer, the same arming site.
        http::set_header_read_timeout_for_test(150);
        let ended = runtime.block_on(async {
            let (client, server) = tokio::io::duplex(1024);
            let serving = tokio::spawn(http::serve_connection(
                Arc::clone(&core),
                server,
                Shutdown::default(),
            ));
            // A peer that holds its end open and writes nothing at all.
            let outcome = tokio::time::timeout(std::time::Duration::from_secs(5), serving).await;
            drop(client);
            // **Ended, and ended cleanly.** The deadline is armed only when the
            // builder has been given a timer, and hyper *panics* on a
            // configured timeout with none (`common::time::Time::check`) — a
            // panic inside the connection task also "ends" it, so a test asking
            // no more than "did the future resolve" would pass with the timer
            // removed and every real connection taken down by it.
            matches!(outcome, Ok(Ok(())))
        });
        http::set_header_read_timeout_for_test(0);

        assert!(
            ended,
            "a silent connection must give its slot back — cleanly — rather than hold it against \
             every legitimate client"
        );
    });
}

/// REGRESSION: **a `200` is not an answer until it is the shape that was asked
/// for.**
///
/// Opening downstream commits the response to `200 text/event-stream` and the
/// head cannot be taken back — so a backend that ignored `stream: true` and
/// answered a normal JSON completion, or an intermediary that answered an HTML
/// page, had its body forwarded as an unterminated SSE fragment under a status
/// saying everything went well. That is the blocking transport's malformed-2xx
/// rule read on the other transport, where the wrong shape is *not* JSON.
///
/// **And it is a fifth arm of the refund class**: a backend that ignored the
/// flag may well have answered with a whole completion, refund and all — the
/// credential is spent either way, so the body is read for its token before
/// this fails. `OkBlocking` answers JSON whatever transport asked, which is
/// precisely the fixture.
#[test]
fn a_streamed_ask_answered_with_json_is_a_gateway_failure() {
    run(|| {
        // `RefundMode::Succeed` so the body the backend sent really carries a
        // token — the point being that it is *that* one which settles. With
        // recovery working too, the load-bearing assertion is that it was
        // never asked.
        let (mock, core, _dir) = core_for(MockConfig {
            chat: ChatBehavior::OkBlocking,
            ignores_stream: true,
            ..Default::default()
        });
        with_account(&core);
        let key = armed(&core);
        let core = Arc::new(core);
        let runtime = core.runtime();

        let (status, body) = runtime.block_on(exchange(
            &core,
            &post(
                "/v1/responses",
                &key,
                &format!(
                    r#"{{"model":"{MODEL}","input":[{{"role":"user","content":"hi"}}],"stream":true}}"#
                ),
            ),
        ));
        assert_eq!(
            status, 502,
            "a client must meet a gateway failure, not an apparent success it cannot parse: {body}"
        );
        assert!(
            !body.contains("data:"),
            "and nothing was framed as server-sent events: {body}"
        );

        // The exchange is still evidence, and the credential still settles from
        // the token that body carried.
        let wallet = runtime
            .block_on(core.wallet_lifecycle("eidola"))
            .expect("wallet");
        assert!(
            wallet.iter().any(|c| c.state == "spent"),
            "the completion the backend did send carried the refund: {wallet:?}"
        );
        assert!(
            !wallet.iter().any(|c| c.state == "spending"),
            "nothing is stranded mid-spend: {wallet:?}"
        );
        assert_eq!(
            mock.refund_hits(),
            0,
            "the token the body carried settled the hold; recovery is for its absence"
        );
        let requests = runtime.block_on(core.list_requests(20, 0)).expect("record");
        let completion = requests
            .iter()
            .find(|r| is_ask(&r.path))
            .expect("and the exchange is in the Record");
        assert_eq!(completion.response_status, Some(200));
        assert!(
            completion
                .error
                .as_deref()
                .is_some_and(|e| e.contains("server-sent events")),
            "recorded as the refusal it was, not as the 200 the backend claimed: {:?}",
            completion.error
        );
    });
}

/// REGRESSION: **every exit past the hold settles it and records the
/// exchange** — including the one building the request opened.
///
/// Making the header set exact made the build fallible, which put a new early
/// return between `acquire_spend` and the send: a `?` there leaves a credential
/// `spending` with nothing in the Record to say why. The reachable arm is an
/// **external** backend, whose key is user-typed and can carry a value no
/// header may hold; it spends nothing, so what is held here is the other half
/// of the same arm — the refusal is recorded rather than returned bare, which
/// is what proves the exit is taken instead of `?`.
#[test]
fn a_request_that_cannot_be_built_is_still_recorded() {
    run(|| {
        let (_mock, core, _dir) = core_for(MockConfig::default());
        let key = core.runtime().block_on(async {
            core.add_backend(eidola_app_core::NewBackend {
                id: "acme".into(),
                kind: eidola_app_core::BackendKind::OpenAi,
                display_name: "Acme".into(),
                base_url: Some("http://127.0.0.1:1".into()),
                // A newline cannot travel in a header value, so the request
                // refuses at the build — after the route is open.
                api_key: Some("bad\nkey".into()),
                model_overrides: None,
            })
            .await
            .expect("add");
            core.set_proxy_backend_exposed("acme".to_string(), true)
                .await
                .expect("expose");
            core.create_proxy_key("a tool".to_string())
                .await
                .expect("mint")
                .key
        });
        let core = Arc::new(core);
        let runtime = core.runtime();

        let (status, body) = runtime.block_on(exchange(
            &core,
            &post(
                "/v1/responses",
                &key,
                r#"{"model":"m@acme","input":[{"role":"user","content":"hi"}]}"#,
            ),
        ));
        assert_eq!(
            status, 400,
            "the caller is told what could not be sent: {body}"
        );

        let requests = runtime.block_on(core.list_requests(20, 0)).expect("record");
        let refused = requests
            .iter()
            .find(|r| is_ask(&r.path))
            .expect("an exit past the route's opening is recorded, never returned bare");
        assert_eq!(
            refused.response_status, None,
            "nothing was sent, so there is no status to claim"
        );
        assert!(
            refused.error.is_some(),
            "and the row says what happened: {:?}",
            refused.error
        );

        // **No transport is claimed for a request nothing sent** — and the
        // destination it would have used is still on the record, in the row's
        // own words rather than on a connection that was never opened.
        let detail = runtime
            .block_on(core.request_detail(refused.id.clone()))
            .expect("detail")
            .expect("a recorded row");
        assert_eq!(
            detail.base_url, None,
            "a build that failed opened no connection to name"
        );
        assert_eq!(detail.transport, None);
        let error = detail.error.expect("an error");
        assert!(
            error.contains("nothing was sent") && error.contains("http://127.0.0.1:1"),
            "the row still says where it would have gone: {error}"
        );
        assert!(
            !body.contains("127.0.0.1:1"),
            "the caller is not told the reader's configuration: {body}"
        );
    });
}

/// REGRESSION: **a proxied request that fails before it is sent costs
/// nothing**, on both transports. A failure between the hold and the send —
/// here a keyed route that cannot be given a client for its send — wrote
/// nothing to any connection, so its spend proof was never revealed: the hold
/// is released and the credential is active again with its whole balance.
/// Settling it through recovery instead had the server record the nullifier as
/// a request that never arrived, and charge the request fee for it.
#[test]
fn a_proxied_request_that_never_left_releases_its_hold() {
    for streaming in [false, true] {
        run(move || {
            let (mock, core, _dir) = core_for(caching_config(ChatBehavior::OkBlocking));
            with_account(&core);
            let key = armed(&core);
            let core = Arc::new(core);
            let runtime = core.runtime();
            core.test_fail_next_proxy_client();
            let body = completion_body(
                &serde_json::json!([{"role": "user", "content": "hi"}]),
                serde_json::json!({"prompt_cache_key": "s", "stream": streaming}),
            );
            let (status, answer) =
                runtime.block_on(exchange(&core, &post("/v1/responses", &key, &body)));
            assert_ne!(status, 200, "the send was refused a client: {answer}");
            assert_eq!(mock.chat_hits(), 0, "nothing was sent");
            assert_eq!(
                mock.refund_hits(),
                0,
                "nothing is asked of the server for a spend it never saw (streaming: {streaming})"
            );
            let wallet = runtime
                .block_on(core.wallet_lifecycle("eidola"))
                .expect("wallet");
            assert!(
                !wallet
                    .iter()
                    .any(|c| c.state == "spent" || c.state == "spending"),
                "the hold was released, not spent: {wallet:?}"
            );
            let row = runtime
                .block_on(core.list_requests(20, 0))
                .expect("record")
                .into_iter()
                .find(|r| is_ask(&r.path))
                .expect("the refusal is still recorded");
            assert_eq!(row.response_status, None);
            assert!(row.error.is_some());
        });
    }
}

/// REGRESSION: **exposure is granted to a backend, not to a name.**
///
/// Removal is soft (`request.backend_id` keeps a resolvable target) and
/// `insert_backend` revives a row of the same id with every configuration
/// column overwritten — so an exposure row that outlived the removal made the
/// replacement exposed on arrival, and any holder of a proxy key could send
/// prompts to a destination the reader had never ticked. Invisible in between,
/// too: the listing joins `removed_at IS NULL`, so the standing permission is
/// unseeable for exactly as long as it is unattached.
#[test]
fn a_removed_backend_takes_its_exposure_with_it() {
    run(|| {
        let (_mock, core, _dir) = core_for(MockConfig::default());
        let external = |url: &str, key: Option<&str>| eidola_app_core::NewBackend {
            id: "acme".into(),
            kind: eidola_app_core::BackendKind::OpenAi,
            display_name: "Acme".into(),
            base_url: Some(url.into()),
            api_key: key.map(str::to_string),
            model_overrides: None,
        };
        core.runtime().block_on(async {
            core.add_backend(external("https://first.example", None))
                .await
                .expect("add");
            core.set_proxy_backend_exposed("acme".to_string(), true)
                .await
                .expect("expose");
            let settings = core.proxy_settings().await.expect("settings");
            assert!(settings.backends.iter().any(|b| b == "acme"));

            core.remove_backend("acme".to_string())
                .await
                .expect("remove");
            let settings = core.proxy_settings().await.expect("settings");
            assert!(
                !settings.exposed_ids.iter().any(|b| b == "acme"),
                "the permission ends with the thing it was about, rather than \
                 standing where nobody can see it: {settings:?}"
            );

            // The same id, a different destination and a different key: the
            // reader ticks it again or nothing reaches it.
            core.add_backend(external("https://second.example", Some("k")))
                .await
                .expect("re-add");
            let settings = core.proxy_settings().await.expect("settings");
            assert!(
                !settings.backends.iter().any(|b| b == "acme"),
                "a replacement is not exposed on arrival — this is what the \
                 route reads: {settings:?}"
            );
            assert!(!settings.exposed_ids.iter().any(|b| b == "acme"));
        });
    });
}

/// REGRESSION: **"and nothing else" includes the headers the *builder* adds.**
///
/// The core's other plain clients send `User-Agent: eidola-app-core/<version>`,
/// a version fingerprint outside the enumerated set, so a proxied completion to
/// a local engine or an external backend goes over a client that sends none.
///
/// The core here is an **ordinary** one, deliberately: the harness's injected
/// client would answer for the proxy's too, and what is being held is the
/// client the route really builds.
#[test]
fn a_proxied_completion_carries_no_user_agent() {
    run(|| {
        // A one-shot capture server standing in for an external backend.
        let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("bind");
        let port = listener.local_addr().expect("addr").port();
        let captured = Arc::new(std::sync::Mutex::new(String::new()));
        let sink = Arc::clone(&captured);
        std::thread::spawn(move || {
            use std::io::{Read, Write};
            let (mut stream, _) = listener.accept().expect("accept");
            let mut head = Vec::new();
            let mut byte = [0u8; 1];
            while !head.ends_with(b"\r\n\r\n") {
                match stream.read(&mut byte) {
                    Ok(1) => head.push(byte[0]),
                    _ => break,
                }
            }
            let text = String::from_utf8_lossy(&head).to_string();
            // Consume the request body too, or answering and closing over a
            // client still writing resets the connection.
            let length: usize = text
                .lines()
                .find_map(|line| {
                    let (name, value) = line.split_once(':')?;
                    name.trim()
                        .eq_ignore_ascii_case("content-length")
                        .then(|| value.trim().parse().ok())?
                })
                .unwrap_or(0);
            let mut rest = vec![0u8; length];
            let _ = stream.read_exact(&mut rest);
            *sink.lock().expect("captured head") = text;
            let body = br#"{"id":"x","object":"chat.completion","choices":[]}"#;
            let _ = write!(
                stream,
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\
                 Connection: close\r\n\r\n",
                body.len()
            );
            let _ = stream.write_all(body);
        });

        let dir = tempfile::tempdir().expect("tempdir");
        let core = AppCore::new(dir.path().to_path_buf(), dir.path().join("data")).expect("core");
        let key = core.runtime().block_on(async {
            core.add_backend(eidola_app_core::NewBackend {
                id: "capture".into(),
                kind: eidola_app_core::BackendKind::OpenAi,
                display_name: "A capture server".into(),
                base_url: Some(format!("http://127.0.0.1:{port}")),
                api_key: None,
                model_overrides: None,
            })
            .await
            .expect("add the capture backend");
            core.set_proxy_backend_exposed("capture".to_string(), true)
                .await
                .expect("expose it");
            core.create_proxy_key("a tool".to_string())
                .await
                .expect("mint")
                .key
        });
        let core = Arc::new(core);

        let (status, body) = core.runtime().block_on(exchange(
            &core,
            &post(
                "/v1/responses",
                &key,
                r#"{"model":"m@capture","input":[{"role":"user","content":"hi"}]}"#,
            ),
        ));
        assert_eq!(status, 200, "{body}");

        let head = captured.lock().expect("captured head").clone();
        let lower = head.to_ascii_lowercase();
        let names: Vec<String> = lower
            .lines()
            .skip(1)
            .filter_map(|line| Some(line.split_once(':')?.0.trim().to_string()))
            .filter(|name| !name.is_empty())
            .collect();
        // Exactly the allowlist for a non-streaming request, plus HTTP's own
        // framing. Asserted as a **set**, because every way this claim was
        // false was a header nobody here wrote: the client's `User-Agent`, the
        // client's `Accept: */*` — which on a streaming request would have sat
        // beside the one the allowlist names — and a second `Content-Type`,
        // since `RequestBuilder::header` appends and `json()` had already set
        // one.
        assert_eq!(
            names,
            vec!["content-type", "accept", "host", "content-length"],
            "the proxy sends the set it enumerates and nothing else: {head}"
        );
        // And the `Accept` is the one the allowlist names, not the `*/*`
        // reqwest inserts where a request states none — the name alone cannot
        // tell the two apart, which is what made the header easy to miss.
        assert!(
            lower.contains("accept: application/json"),
            "the blocking transport says what it will take back: {head}"
        );
    });
}

/// REGRESSION: **one wedged backend must not take the listing with it.**
///
/// A plain client sets no request timeout, so a backend that accepts the
/// connection and then says nothing left the catalog `await` outstanding for
/// ever: `.ok()` only isolates a future that *resolves*, so `/v1/models` never
/// answered at all and every healthy backend's models went with it. Awaiting
/// them one after another made the endpoint's latency the sum of every
/// backend's besides — the same defect measured in seconds rather than in
/// forever — so they are asked at once, each with its own deadline.
#[test]
fn a_backend_that_never_answers_does_not_take_the_listing_with_it() {
    run_with_short_deadlines(|| {
        // A listener that accepts and then says nothing, for ever.
        let wedged = std::net::TcpListener::bind("127.0.0.1:0").expect("bind");
        let wedged_port = wedged.local_addr().expect("addr").port();
        std::thread::spawn(move || {
            let mut held = Vec::new();
            while let Ok((stream, _)) = wedged.accept() {
                held.push(stream);
            }
        });

        let (_mock, core, _dir) = core_for(MockConfig::default());
        let key = core.runtime().block_on(async {
            core.add_backend(eidola_app_core::NewBackend {
                id: "wedged".into(),
                kind: eidola_app_core::BackendKind::OpenAi,
                display_name: "A wedged server".into(),
                base_url: Some(format!("http://127.0.0.1:{wedged_port}")),
                api_key: None,
                model_overrides: None,
            })
            .await
            .expect("add the wedged backend");
            core.set_proxy_backend_exposed("eidola".to_string(), true)
                .await
                .expect("expose eidola");
            core.set_proxy_backend_exposed("wedged".to_string(), true)
                .await
                .expect("expose the wedged one");
            core.create_proxy_key("a tool".to_string())
                .await
                .expect("mint")
                .key
        });
        let core = Arc::new(core);
        let runtime = core.runtime();

        eidola_app_core::proxy::route::set_model_list_timeout_for_test(300);
        // **The wait is bounded here too**, because the defect's own shape is
        // that the endpoint never answers: without a per-backend deadline this
        // test would hang rather than fail, and a hang says nothing.
        let answered = runtime.block_on(async {
            tokio::time::timeout(
                std::time::Duration::from_secs(5),
                exchange(&core, &get("/v1/models", Some(&key))),
            )
            .await
        });
        eidola_app_core::proxy::route::set_model_list_timeout_for_test(0);

        let (status, body) = answered.expect(
            "the listing answers on its own deadline rather than waiting out a wedged backend",
        );
        assert_eq!(status, 200, "the listing answers: {body}");
        assert!(
            body.contains(MODEL),
            "a healthy backend's models are not lost to an unhealthy one's silence: {body}"
        );
    });
}

/// REGRESSION: **the catalog deadline belongs to the read, not to the
/// listing.**
///
/// Opening a route reads the catalog again — pricing has to be known before a
/// hold can be computed — and that fetch sat outside every bound: an endpoint
/// that accepted the connection and then said nothing held the completion, and
/// the proxy connection behind it, for ever, without the chat request ever
/// being made.
#[test]
fn a_backend_that_stalls_on_pricing_does_not_hold_the_completion() {
    run_with_short_deadlines(|| {
        // A listener that accepts and then says nothing, for ever.
        let wedged = std::net::TcpListener::bind("127.0.0.1:0").expect("bind");
        let wedged_port = wedged.local_addr().expect("addr").port();
        std::thread::spawn(move || {
            let mut held = Vec::new();
            while let Ok((stream, _)) = wedged.accept() {
                held.push(stream);
            }
        });

        let (_mock, core, _dir) = core_for(MockConfig::default());
        with_account(&core);
        let key = armed(&core);
        core.runtime()
            .block_on(core.set_base_url("eidola", format!("http://127.0.0.1:{wedged_port}")))
            .expect("point the eidola backend at the wedged listener");
        let core = Arc::new(core);
        let runtime = core.runtime();

        eidola_app_core::proxy::route::set_model_list_timeout_for_test(300);
        // Bounded here too, because the defect's own shape is a wait that never
        // ends: without the deadline this hangs rather than fails, and a hang
        // says nothing.
        let answered = runtime.block_on(async {
            tokio::time::timeout(
                std::time::Duration::from_secs(5),
                exchange(
                    &core,
                    &post(
                        "/v1/responses",
                        &key,
                        &format!(
                            r#"{{"model":"{MODEL}","input":[{{"role":"user","content":"hi"}}]}}"#
                        ),
                    ),
                ),
            )
            .await
        });
        eidola_app_core::proxy::route::set_model_list_timeout_for_test(0);

        let (status, body) = answered
            .expect("the completion answers on the catalog's deadline rather than waiting out a silent endpoint");
        assert_eq!(status, 502, "{body}");
        assert!(
            body.contains("catalog"),
            "and it says what did not answer: {body}"
        );
    });
}

/// REGRESSION: **a proxied prompt does not follow a redirect.**
///
/// reqwest's default policy follows up to ten and replays a cloneable body on
/// `307`/`308`, so an exposed external backend could answer
/// `/v1/chat/completions` with a `Location` pointing anywhere and be handed the
/// whole prompt at an origin the reader never exposed — with the Record still
/// naming the backend that was configured. The `Authorization` is stripped
/// cross-origin by reqwest; the body is not, and the body is what matters here.
#[test]
fn a_proxied_completion_does_not_follow_a_redirect() {
    run(|| {
        // The destination the redirect points at: it records anything it is
        // handed, and must be handed nothing.
        let elsewhere = std::net::TcpListener::bind("127.0.0.1:0").expect("bind");
        let elsewhere_port = elsewhere.local_addr().expect("addr").port();
        let reached = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let saw = Arc::clone(&reached);
        std::thread::spawn(move || {
            while let Ok((mut stream, _)) = elsewhere.accept() {
                use std::io::{Read, Write};
                saw.store(true, std::sync::atomic::Ordering::SeqCst);
                let mut scratch = [0u8; 1024];
                let _ = stream.read(&mut scratch);
                let _ = stream.write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\n\r\n{}");
            }
        });

        // The exposed backend, which answers only with a redirect.
        let backend = std::net::TcpListener::bind("127.0.0.1:0").expect("bind");
        let backend_port = backend.local_addr().expect("addr").port();
        std::thread::spawn(move || {
            use std::io::{Read, Write};
            while let Ok((mut stream, _)) = backend.accept() {
                let mut head = Vec::new();
                let mut byte = [0u8; 1];
                while !head.ends_with(b"\r\n\r\n") {
                    match stream.read(&mut byte) {
                        Ok(1) => head.push(byte[0]),
                        _ => break,
                    }
                }
                let text = String::from_utf8_lossy(&head).to_string();
                let length: usize = text
                    .lines()
                    .find_map(|line| {
                        let (name, value) = line.split_once(':')?;
                        name.trim()
                            .eq_ignore_ascii_case("content-length")
                            .then(|| value.trim().parse().ok())?
                    })
                    .unwrap_or(0);
                let mut rest = vec![0u8; length];
                let _ = stream.read_exact(&mut rest);
                let _ = write!(
                    stream,
                    "HTTP/1.1 307 Temporary Redirect\r\n\
                     Location: http://127.0.0.1:{elsewhere_port}/v1/chat/completions\r\n\
                     Content-Length: 0\r\nConnection: close\r\n\r\n"
                );
            }
        });

        // An ordinary core: the harness's injected client would answer for the
        // one the route builds, and the policy *is* what is being held.
        let dir = tempfile::tempdir().expect("tempdir");
        let core = AppCore::new(dir.path().to_path_buf(), dir.path().join("data")).expect("core");
        let key = core.runtime().block_on(async {
            core.add_backend(eidola_app_core::NewBackend {
                id: "acme".into(),
                kind: eidola_app_core::BackendKind::OpenAi,
                display_name: "Acme".into(),
                base_url: Some(format!("http://127.0.0.1:{backend_port}")),
                api_key: None,
                model_overrides: None,
            })
            .await
            .expect("add");
            core.set_proxy_backend_exposed("acme".to_string(), true)
                .await
                .expect("expose");
            core.create_proxy_key("a tool".to_string())
                .await
                .expect("mint")
                .key
        });
        let core = Arc::new(core);

        let (status, body) = core.runtime().block_on(exchange(
            &core,
            &post(
                "/v1/responses",
                &key,
                r#"{"model":"m@acme","input":[{"role":"user","content":"a private prompt"}]}"#,
            ),
        ));
        assert_eq!(
            status, 307,
            "the upstream's own answer reaches the caller rather than being chased: {body}"
        );
        assert!(
            !reached.load(std::sync::atomic::Ordering::SeqCst),
            "and the prompt never left for an origin the reader did not expose"
        );
    });
}

/// REGRESSION: **a body that never finishes arriving does not hold a slot.**
///
/// `Limited::collect()` bounds the byte count and hyper's deadline ends with
/// the head, so a caller that declared a body under the cap and then sent it
/// arbitrarily slowly occupied a connection slot having authenticated and
/// started nothing — every slot, given a key and a loop.
#[test]
fn a_body_that_stops_arriving_ends_the_request() {
    run_with_short_deadlines(|| {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};

        let (_mock, core, _dir) = core_for(MockConfig::default());
        let key = armed(&core);
        let core = Arc::new(core);
        let runtime = core.runtime();

        http::set_body_read_timeout_for_test(200);
        let outcome = runtime.block_on(async {
            let (client, server) = tokio::io::duplex(64 * 1024);
            let serving = tokio::spawn(http::serve_connection(
                Arc::clone(&core),
                server,
                Shutdown::default(),
            ));
            let (mut reader, mut writer) = tokio::io::split(client);
            // A head promising a body, and a body that stops after a few bytes.
            let head = format!(
                "POST /v1/responses HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\
                 Authorization: Bearer {key}\r\nContent-Type: application/json\r\n\
                 Content-Length: 4096\r\n\r\n"
            );
            writer.write_all(head.as_bytes()).await.expect("head");
            writer
                .write_all(b"{\"model\":")
                .await
                .expect("a little body");
            writer.flush().await.expect("flush");

            // Bounded, because the defect's shape is a wait that never ends.
            let answered = tokio::time::timeout(std::time::Duration::from_secs(5), async {
                let mut raw = Vec::new();
                reader.read_to_end(&mut raw).await.expect("read the answer");
                raw
            })
            .await;
            // **Aborted, never awaited.** Without the deadline the connection
            // task is still waiting on a body that will never finish, so
            // awaiting it here would turn this test into a hang — and a hang
            // says nothing. The answer above is what is being asserted.
            serving.abort();
            let _ = serving.await;
            answered
        });
        http::set_body_read_timeout_for_test(0);

        let raw =
            outcome.expect("the request ends on its own deadline rather than waiting for ever");
        let text = String::from_utf8_lossy(&raw).to_string();
        assert!(
            text.starts_with("HTTP/1.1 408"),
            "the caller is told its body never arrived: {text}"
        );
    });
}

/// REGRESSION: **a body that could not be read is not a body too large.**
/// Every failure to collect the body answered `413`, so a malformed chunked
/// transfer sent a client looking for a size limit it never reached. Only the
/// cap is a `413`; a transfer that fails is a request that could not be read.
#[test]
fn a_body_that_cannot_be_read_is_not_called_too_large() {
    run(|| {
        let (mock, core, _dir) = core_for(MockConfig::default());
        let key = armed(&core);
        let core = Arc::new(core);
        let request = format!(
            "POST /v1/responses HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\
             Authorization: Bearer {key}\r\nContent-Type: application/json\r\n\
             Transfer-Encoding: chunked\r\n\r\nnot-a-chunk-size\r\n{{}}\r\n0\r\n\r\n"
        );
        let (status, body) = core.runtime().block_on(exchange(&core, &request));
        assert_eq!(status, 400, "{body}");
        assert!(body.contains("could not be read"), "{body}");
        assert_eq!(mock.chat_hits(), 0);
    });
}

/// REGRESSION: **the frame accumulator has a ceiling of its own.**
///
/// A stream is bounded in what it retains and in what it may queue for the
/// caller, and neither bounds the buffer events are assembled in: a backend
/// that never terminates an event grows it until the process dies, with the
/// Record's cap and the delivery queue both looking healthy. What passes the
/// ceiling is not an event this app can forward, so the stream ends and the row
/// says why.
#[test]
fn an_event_that_never_ends_is_refused_rather_than_accumulated() {
    run(|| {
        let (_mock, core, _dir) = core_for(MockConfig {
            chat: ChatBehavior::StreamingUnterminatedFlood,
            ..Default::default()
        });
        with_account(&core);
        let key = armed(&core);
        let core = Arc::new(core);
        let runtime = core.runtime();

        let (status, body) = runtime.block_on(exchange(
            &core,
            &post(
                "/v1/responses",
                &key,
                &format!(
                    r#"{{"model":"{MODEL}","input":[{{"role":"user","content":"hi"}}],"stream":true}}"#
                ),
            ),
        ));
        // The head was committed before a byte of the body arrived, so what the
        // caller meets is a stream that ends — the honest ending for a refusal
        // this app makes mid-stream.
        assert_eq!(status, 200, "{body}");
        assert!(
            !body.contains("xxxx"),
            "and the bytes this app refused are not forwarded either: {}",
            &body[..body.len().min(200)]
        );

        let requests = runtime.block_on(core.list_requests(20, 0)).expect("record");
        let completion = requests
            .iter()
            .find(|r| is_ask(&r.path))
            .expect("the exchange is recorded");
        assert!(
            completion
                .error
                .as_deref()
                .is_some_and(|e| e.contains("ceiling")),
            "the row says the stream ended on this app's ceiling: {:?}",
            completion.error
        );
    });
}

/// REGRESSION: **the frame ceiling holds for an event that arrives whole.**
/// Measured only on the residual after draining, an oversized event whose
/// terminating blank line arrived in the same read was drained whole and
/// forwarded. It is now refused before it is drained, and never forwarded.
#[test]
fn an_oversized_complete_event_is_refused_rather_than_forwarded() {
    run(|| {
        let (_mock, core, _dir) = core_for(MockConfig {
            chat: ChatBehavior::StreamingOneOversizedEvent,
            ..Default::default()
        });
        with_account(&core);
        let key = armed(&core);
        let core = Arc::new(core);
        let runtime = core.runtime();

        let (status, body) = runtime.block_on(exchange(
            &core,
            &post(
                "/v1/responses",
                &key,
                &format!(
                    r#"{{"model":"{MODEL}","input":[{{"role":"user","content":"hi"}}],"stream":true}}"#
                ),
            ),
        ));
        assert_eq!(
            status, 200,
            "the head was committed before the event arrived"
        );
        assert!(
            !body.contains("zzzz"),
            "the refused event is not forwarded: {} bytes",
            body.len()
        );
        let requests = runtime.block_on(core.list_requests(20, 0)).expect("record");
        let completion = requests
            .iter()
            .find(|r| is_ask(&r.path))
            .expect("the exchange is recorded");
        assert!(
            completion
                .error
                .as_deref()
                .is_some_and(|e| e.contains("ceiling")),
            "{:?}",
            completion.error
        );
    });
}

/// REGRESSION: **the request column is bounded too, and it is the durable
/// half.**
///
/// A caller may send the whole allowed body and repeat it, and every exchange
/// wrote the reconstructed prompt down in full — a few dozen calls adding a
/// gigabyte to the profile database and its WAL, with nothing pruning `request`
/// rows to take it back. The prompt still travels upstream whole; what is
/// bounded is what is kept, and a row that keeps less says so.
#[test]
fn an_enormous_prompt_is_recorded_as_the_truncation_it_is() {
    run(|| {
        let (mock, core, _dir) = core_for(MockConfig::default());
        with_account(&core);
        // The prompt holds more than one denomination, so the wallet starts
        // with one: drained beside a fresh one, the two pay it.
        core.runtime()
            .block_on(core.account_allocate("eidola", eidola_app_core::DEFAULT_ALLOCATION_CREDITS))
            .expect("an allocation");
        let key = armed(&core);
        let core = Arc::new(core);
        let runtime = core.runtime();

        // Comfortably past the retention cap, and nowhere near the request
        // ceiling the HTTP surface enforces.
        let prompt = "x".repeat(2 * 1024 * 1024);
        let (status, body) = runtime.block_on(exchange(
            &core,
            &post(
                "/v1/responses",
                &key,
                &format!(
                    r#"{{"model":"{MODEL}","input":[{{"role":"user","content":"{prompt}"}}]}}"#
                ),
            ),
        ));
        assert_eq!(status, 200, "{}", &body[..body.len().min(200)]);

        // The whole prompt reached the backend: what is bounded is the row.
        let seen = mock
            .chat_bodies()
            .first()
            .expect("the upstream saw a request")
            .to_string();
        assert!(
            seen.len() > 1024 * 1024,
            "the prompt travels upstream whole: {} bytes",
            seen.len()
        );

        let id = runtime
            .block_on(core.list_requests(20, 0))
            .expect("record")
            .iter()
            .find(|r| is_ask(&r.path))
            .expect("the exchange is recorded")
            .id
            .clone();
        let detail = runtime
            .block_on(core.request_detail(id))
            .expect("detail")
            .expect("a recorded row");
        let recorded = detail.request_body.expect("a request body");
        assert!(
            recorded.len() < seen.len(),
            "the row keeps less than travelled: {} of {} bytes",
            recorded.len(),
            seen.len()
        );
        let text = String::from_utf8_lossy(&recorded);
        assert!(
            text.contains("keeps the first"),
            "and a partial says it is one: {}",
            &text[text.len().saturating_sub(200)..]
        );
        // **And it says which side it truncated.** A shared wording had this
        // column claiming it kept part of a "response" whose remainder "was
        // delivered" — the other side's story told about the bytes this app
        // sent, on the one trail whose value is that it describes itself.
        let tail = &text[text.len().saturating_sub(300)..];
        assert!(
            tail.contains("-byte request"),
            "a truncated request says it is a request: {tail}"
        );
        assert!(
            !tail.contains("sent upstream"),
            "and claims no send — a row is also written for a request never sent: {tail}"
        );
        assert!(
            !tail.contains("response") && !tail.contains("delivered"),
            "and never borrows the response's words: {tail}"
        );
    });
}

/// **A test-only seam is compiled only for tests — the storage as much as the
/// setter.**
///
/// `#[doc(hidden)]` gates documentation and nothing else, so a `pub fn` over a
/// process-global atomic is a live API in every release build: a dependent
/// could move this proxy's admission or catalog deadline at runtime, and an
/// admission deadline set enormous is exactly how a peer that never held a key
/// fills every connection slot. The house rule is the non-default
/// `test-support` feature, where a release build provably contains no path
/// rather than an undocumented one — the rule the attestation seams already
/// obey (`only_a_spawn_can_mint_a_capability` pins the same thing lexically,
/// for the same reason).
///
/// The seams are **enumerated** rather than merely checked: a scan that only
/// tested what it happened to find would pass on a file with none, and the
/// point is that this is a closed set somebody has looked at.
#[test]
fn the_proxys_deadline_seams_are_compiled_only_for_tests() {
    const GATE: &str = "#[cfg(feature = \"test-support\")]";
    let mut found: Vec<String> = Vec::new();
    for (file, source) in [
        ("proxy/http.rs", include_str!("../src/proxy/http.rs")),
        ("proxy/route.rs", include_str!("../src/proxy/route.rs")),
    ] {
        let production = source
            .split_once("\n#[cfg(test)]\nmod tests {")
            .map_or(source, |(before, _)| before);
        let lines: Vec<&str> = production.lines().collect();
        for (i, line) in lines.iter().enumerate() {
            let trimmed = line.trim_start();
            // A seam is either the setter or the override it writes to.
            let name = if let Some(rest) = trimmed.strip_prefix("pub fn ") {
                rest.split('(').next().unwrap_or_default()
            } else if let Some(rest) = trimmed.strip_prefix("static ") {
                rest.split(':').next().unwrap_or_default()
            } else {
                continue;
            };
            if !(name.ends_with("_for_test") || name.ends_with("_TIMEOUT_MS")) {
                continue;
            }
            found.push(format!("{file}::{name}"));
            let gated = lines[..i].iter().rev().take(4).any(|l| l.trim() == GATE);
            assert!(
                gated,
                "{file}::{name} is a documented test-only seam over process-global state and \
                 must carry `{GATE}`, or a release build carries it too"
            );
        }
    }
    assert_eq!(
        found,
        vec![
            "proxy/http.rs::HEADER_READ_TIMEOUT_MS",
            "proxy/http.rs::set_header_read_timeout_for_test",
            "proxy/http.rs::BODY_READ_TIMEOUT_MS",
            "proxy/http.rs::set_body_read_timeout_for_test",
            "proxy/route.rs::MODEL_LIST_TIMEOUT_MS",
            "proxy/route.rs::set_model_list_timeout_for_test",
            "proxy/route.rs::GATEWAY_STREAM_IDLE_TIMEOUT_MS",
            "proxy/route.rs::set_gateway_stream_idle_for_test",
        ],
        "the seam set is closed: a new one joins this list deliberately, gated"
    );
}

/// **The permission is read with the row it is about, at the moment of use.**
///
/// A settings snapshot names backend *ids*, and an id is not an incarnation:
/// `remove_backend` soft-deletes the row and drops its exposure, and re-adding
/// the same id revives it with a different base URL and a different key, not
/// exposed. So authorizing from the snapshot and then resolving the live row
/// asks two questions about two different things — with a whole request's
/// network and engine latency in between, which is why this stages the gap
/// rather than racing it.
///
/// What the window sees here is the withdrawal by its **effect**, which is what
/// a removal leaves behind: no exposure row for that id. The other half of the
/// incarnation story — that a removal really does take the permission with it,
/// so a revived row comes back unexposed — is `db::exposed_backend`'s own
/// assertion below.
#[test]
fn a_permission_withdrawn_mid_request_is_not_authorized_by_the_snapshot() {
    run(|| {
        let (_mock, core, _dir) = core_for(MockConfig::default());
        let key = armed(&core);
        let core = Arc::new(core);
        let runtime = core.runtime();

        let mut window = core.test_open_window(eidola_app_core::test_seams::Window::ProxyResolve);
        let asking = {
            let core = Arc::clone(&core);
            let key = key.clone();
            runtime.spawn(async move {
                exchange(
                    &core,
                    &post(
                        "/v1/responses",
                        &key,
                        &format!(
                            r#"{{"model":"{MODEL}","input":[{{"role":"user","content":"hi"}}]}}"#
                        ),
                    ),
                )
                .await
            })
        };

        let (status, body) = runtime.block_on(async {
            let resume = window.recv().await.expect("the request reaches the window");
            // The reader takes the permission back while the request is in
            // flight, exactly as a remove-and-re-add would.
            core.set_proxy_backend_exposed("eidola".to_string(), false)
                .await
                .expect("withdraw");
            let _ = resume.send(());
            asking.await.expect("the request finishes")
        });

        assert_eq!(
            status, 404,
            "a snapshot taken before the withdrawal must not authorize the request: {body}"
        );
        assert!(body.contains("model_not_found"), "{body}");
    });
}

/// REGRESSION: **the permission to start an engine is read where the engine
/// starts, not where the request arrived.**
///
/// Local exposure is the setting that says whether a downstream tool may cost
/// this machine a subprocess and its memory. It was read into a `ProxySettings`
/// snapshot before the backend was even resolved, so a reader who withdrew it
/// while a request was in flight still had `llama-server` started on their
/// behalf — the request-time twin of the backend-exposure defect, on the
/// setting whose whole purpose is to bound what a request may spend locally.
///
/// The window is the same seam, staged at the same point: the resolve pauses,
/// the reader narrows the setting, and the branch below decides on what is true
/// when it decides. `Loaded` refuses by name (`404`); the stale snapshot would
/// have gone on to `load_local_model`, which fails differently (`503`) because
/// there is no file behind the model — so the two answers cannot be confused.
#[test]
fn a_local_exposure_withdrawn_mid_request_starts_no_engine() {
    run(|| {
        let (_mock, core, _dir) = core_for(MockConfig::default());
        let core = Arc::new(core);
        let runtime = core.runtime();
        let key = runtime.block_on(async {
            core.update_proxy_settings(ProxySettingsUpdate {
                local_exposure: Some(eidola_app_core::proxy::LocalExposure::Downloaded),
                ..Default::default()
            })
            .await
            .expect("open the permission");
            core.set_proxy_backend_exposed("local".to_string(), true)
                .await
                .expect("expose local");
            core.create_proxy_key("a tool".to_string())
                .await
                .expect("mint")
                .key
        });

        let mut window = core.test_open_window(eidola_app_core::test_seams::Window::ProxyResolve);
        let asking = {
            let core = Arc::clone(&core);
            runtime.spawn(async move {
                exchange(
                    &core,
                    &post(
                        "/v1/responses",
                        &key,
                        r#"{"model":"absent@local","input":[{"role":"user","content":"hi"}]}"#,
                    ),
                )
                .await
            })
        };

        let (status, body) = runtime.block_on(async {
            let resume = window.recv().await.expect("the request reaches the window");
            // The reader narrows the permission while the request is in flight.
            core.update_proxy_settings(ProxySettingsUpdate {
                local_exposure: Some(eidola_app_core::proxy::LocalExposure::Loaded),
                ..Default::default()
            })
            .await
            .expect("withdraw the permission");
            let _ = resume.send(());
            asking.await.expect("the request finishes")
        });

        assert_eq!(
            status, 404,
            "a snapshot taken before the withdrawal must not start an engine: {body}"
        );
        assert!(body.contains("model_not_found"), "{body}");
    });
}

/// REGRESSION: **a backend's exposure is read where the engine would start.**
///
/// The proxy's exposure of a backend came from the row captured at
/// resolution, and withdrawing it neither bumps the backend's epoch nor
/// retires anything — so a request that had resolved before the reader
/// withdrew it still started `llama-server`. It is now read at the start
/// decision; the spawn counter says whether a subprocess was started at all.
#[test]
fn a_backend_permission_withdrawn_mid_request_starts_no_engine() {
    run(move || {
        let (_mock, core, dir) = core_for(MockConfig::default());
        exiting_local_engine(&core, dir.path());
        let key = core.runtime().block_on(async {
            core.update_proxy_settings(ProxySettingsUpdate {
                local_exposure: Some(eidola_app_core::proxy::LocalExposure::Downloaded),
                ..Default::default()
            })
            .await
            .expect("open the permission");
            core.set_proxy_backend_exposed("local".to_string(), true)
                .await
                .expect("expose");
            core.create_proxy_key("a tool".to_string())
                .await
                .expect("mint")
                .key
        });
        let core = Arc::new(core);
        let runtime = core.runtime();

        let mut window =
            core.test_open_window(eidola_app_core::test_seams::Window::ProxyAuthorized);
        let asking = {
            let core = Arc::clone(&core);
            runtime.spawn(async move {
                exchange(
                    &core,
                    &post(
                        "/v1/responses",
                        &key,
                        r#"{"model":"m@local","input":[{"role":"user","content":"hi"}]}"#,
                    ),
                )
                .await
            })
        };
        let (status, body) = runtime.block_on(async {
            // Past resolution: the row is in hand. Withdraw while the request
            // waits between its authorization and the start.
            let resume = window.recv().await.expect("the authorized request waits");
            core.set_proxy_backend_exposed("local".to_string(), false)
                .await
                .expect("withdraw the exposure");
            let _ = resume.send(());
            asking.await.expect("the request finishes")
        });
        assert!(status >= 400, "{status} {body}");
        assert_eq!(
            core.test_engine_spawn_count(),
            0,
            "no subprocess was started after the permission was withdrawn: {status} {body}"
        );
    });
}

/// A `llama-server` stand-in that starts and exits at once: enough for the
/// spawn counter to see a process, and nothing to wait for afterwards.
fn write_exiting_engine(dir: &std::path::Path) -> String {
    let path = dir.join("fake-llama-server");
    std::fs::write(&path, b"#!/bin/sh\nexit 0\n").expect("write engine");
    use std::os::unix::fs::PermissionsExt;
    std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o755)).expect("chmod");
    path.to_string_lossy().into_owned()
}

/// The local model `m`, added, with an engine binary that starts and exits
/// at once (`write_exiting_engine`).
fn exiting_local_engine(core: &AppCore, dir: &std::path::Path) {
    core.runtime()
        .block_on(core.test_add_local_model("m"))
        .expect("add the model");
    core.set_llama_server_path(Some(write_exiting_engine(dir)))
        .expect("engine path");
}

/// Retire the `local` backend's incarnation, as a disable does, and enable it
/// again: the same id, a new epoch.
async fn retire_and_re_enable_local(core: &AppCore) {
    core.set_backend_enabled("local".to_string(), false)
        .await
        .expect("disable");
    core.set_backend_enabled("local".to_string(), true)
        .await
        .expect("enable");
}

/// **A proxied completion whose engine does not come up is told only that**:
/// one that exits as it loads, and one unloaded after it is ready and before
/// the request has it. Each is the Record's one refusal row and nothing at the
/// semantic layer, and what the engine said stays on this machine.
#[test]
fn a_proxied_completion_whose_engine_does_not_come_up_is_refused_before_sending() {
    use eidola_app_core::changes::Change;
    for unloaded in [false, true] {
        run(move || {
            let (mock, core, dir) = core_for(MockConfig::default());
            exiting_local_engine(&core, dir.path());
            let key = core.runtime().block_on(async {
                core.update_proxy_settings(ProxySettingsUpdate {
                    local_exposure: Some(LocalExposure::Downloaded),
                    ..Default::default()
                })
                .await
                .expect("open the permission");
                core.set_proxy_backend_exposed("local".to_string(), true)
                    .await
                    .expect("expose");
                core.create_proxy_key("a tool".to_string())
                    .await
                    .expect("mint")
                    .key
            });
            let core = Arc::new(core);
            let port = mock.port();
            for (nth, stream) in [(1, false), (2, true)] {
                if unloaded {
                    core.test_register_warming_local_model("m", port);
                }
                let mut window = unloaded.then(|| {
                    core.test_open_window(eidola_app_core::test_seams::Window::EngineJoin)
                });
                let mut changes = core.subscribe_changes();
                let body = format!(
                    r#"{{"model":"m@local","input":[{{"role":"user","content":"hi"}}],"stream":{stream}}}"#
                );
                let request = post("/v1/responses", &key, &body);
                let ((status, answer), ()) = core.runtime().block_on(async {
                    tokio::join!(exchange(&core, &request), async {
                        let Some(window) = &mut window else { return };
                        let resume = window.recv().await.expect("the request joins the load");
                        core.test_register_loaded_local_model("m", port, chat_harness::ANY_WEIGHTS);
                        resume.send(()).expect("the request waits");
                        let resume = window.recv().await.expect("the request sees it ready");
                        core.unload_local_model("m@local".into())
                            .await
                            .expect("unload");
                        resume.send(()).expect("the request waits");
                    })
                });
                assert_eq!(status, 503, "{answer}");
                let error: serde_json::Value = serde_json::from_str(&answer).expect("json");
                assert_eq!(
                    error["error"]["message"], "This proxy could not start the model.",
                    "nothing of the engine is disclosed: {answer}"
                );
                assert_refused_before_sending(&core, nth, "m@local");
                let said = if unloaded {
                    "was unloaded while starting"
                } else {
                    "local model error"
                };
                assert!(
                    completion_rows(&core).iter().all(|r| r
                        .error
                        .as_deref()
                        .unwrap_or_default()
                        .contains(said)),
                    "the reader's own Record says why"
                );
                let mut seen = Vec::new();
                while let Ok(event) = changes.try_recv() {
                    seen.push(event.change);
                }
                assert_eq!(
                    seen.iter().filter(|c| **c == Change::Record).count(),
                    1,
                    "{seen:?}"
                );
                assert!(
                    seen.iter()
                        .all(|c| matches!(c, Change::Record | Change::LocalModels | Change::Proxy)),
                    "the key's use, the row and the engine; no conversation, no spend: {seen:?}"
                );
            }
            assert_eq!(mock.chat_hits(), 0, "nothing was sent");
            assert_eq!(core.proxy_work().running(), 0, "and the slot came back");
            assert!(core.running_engines().is_empty());
        });
    }
}

/// REGRESSION: **the proxy reads an event's data as one value, so a payload
/// split across `data:` fields is still rewritten — and its refund still
/// settles.**
///
/// Parsing field by field saw fragments that are each not JSON and forwarded
/// the event untouched: the chunk kept the upstream's unqualified model name,
/// and the metadata event's refund was never found. `RefundMode::Fail` makes
/// that refund the only copy, so a parser that misses it strands the credential.
#[test]
fn a_payload_split_across_data_fields_is_rewritten_and_settles() {
    run(|| {
        let (mock, core, _dir) = core_for(MockConfig {
            chat: ChatBehavior::StreamingSplitDataFields,
            refund: RefundMode::Fail,
            ..Default::default()
        });
        with_account(&core);
        let key = armed(&core);
        let core = Arc::new(core);
        let runtime = core.runtime();

        let (status, body) = runtime.block_on(exchange(
            &core,
            &post(
                "/v1/responses",
                &key,
                &format!(
                    r#"{{"model":"{MODEL}","input":[{{"role":"user","content":"hi"}}],"stream":true}}"#
                ),
            ),
        ));
        assert_eq!(status, 200, "{body}");
        assert!(
            !body.contains(STREAM_WIRE_MODEL),
            "every split chunk's model was rewritten: {body}"
        );
        assert!(
            !body.contains("\"refund\""),
            "and no credential material travels downstream: {body}"
        );
        let wallet = runtime
            .block_on(core.wallet_lifecycle("eidola"))
            .expect("wallet");
        assert!(
            !wallet.iter().any(|c| c.state == "spending"),
            "the split refund was found and settled the hold: {wallet:?}"
        );
        assert_eq!(mock.refund_hits(), 0, "in band, not by recovery");
    });
}

/// One streamed ask whose upstream sent a head and then reset before the body;
/// returns what the caller saw and what the Record row says.
fn a_cut_pre_stream_body(status: u16, content_type: &'static str) -> (u16, String, Option<String>) {
    let (_mock, core, _dir) = core_for(MockConfig {
        chat: ChatBehavior::HeadThenCut {
            status,
            content_type,
        },
        ..Default::default()
    });
    with_account(&core);
    let key = armed(&core);
    let core = Arc::new(core);
    let runtime = core.runtime();
    let (seen, body) = runtime.block_on(exchange(
        &core,
        &post(
            "/v1/responses",
            &key,
            &format!(
                r#"{{"model":"{MODEL}","input":[{{"role":"user","content":"hi"}}],"stream":true}}"#
            ),
        ),
    ));
    let row = runtime
        .block_on(core.list_requests(20, 0))
        .expect("record")
        .into_iter()
        .find(|r| is_ask(&r.path))
        .expect("the exchange is recorded");
    let wallet = runtime
        .block_on(core.wallet_lifecycle("eidola"))
        .expect("wallet");
    assert!(
        !wallet.iter().any(|c| c.state == "spending"),
        "a failed read still settles the hold: {wallet:?}"
    );
    assert_cut_prefix_recorded(&core, &row.id);
    (seen, body, row.error)
}

/// **What arrived before the reset is part of the exchange**, so the Record
/// keeps it: `HeadThenCut` sends a head, the first bytes of a JSON body and
/// then nothing. A row holding an empty body would describe an exchange in
/// which no bytes came back.
fn assert_cut_prefix_recorded(core: &AppCore, id: &str) {
    let detail = core
        .runtime()
        .block_on(core.request_detail(id.to_string()))
        .expect("detail")
        .expect("the row");
    let recorded = detail.response_body.unwrap_or_default();
    assert!(
        recorded.starts_with(br#"{"error":"#),
        "the prefix that arrived is recorded: {:?}",
        String::from_utf8_lossy(&recorded)
    );
}

/// The blocking transport's twin: a body cut short keeps what arrived.
#[test]
fn a_blocking_body_cut_short_keeps_what_arrived() {
    run(|| {
        let (_mock, core, _dir) = core_for(MockConfig {
            chat: ChatBehavior::HeadThenCut {
                status: 200,
                content_type: "application/json",
            },
            ..Default::default()
        });
        with_account(&core);
        let key = armed(&core);
        let core = Arc::new(core);
        let runtime = core.runtime();
        let (status, body) = runtime.block_on(exchange(
            &core,
            &post(
                "/v1/responses",
                &key,
                &format!(r#"{{"model":"{MODEL}","input":[{{"role":"user","content":"hi"}}]}}"#),
            ),
        ));
        assert_ne!(status, 200, "{body}");
        let row = runtime
            .block_on(core.list_requests(20, 0))
            .expect("record")
            .into_iter()
            .find(|r| is_ask(&r.path))
            .expect("the exchange is recorded");
        assert!(row.error.is_some());
        assert_cut_prefix_recorded(&core, &row.id);
    });
}

/// REGRESSION: **a non-2xx whose body could not be read is a read failure, not
/// the upstream's status with nothing behind it.**
///
/// The pre-stream error body was read with `unwrap_or_default()`, so an upstream
/// that reset after its head became a clean read of an empty body: the caller
/// was handed the upstream's `503` as though that were the whole story, and the
/// Record row carried no error. The blocking transport already treats this as
/// the transport failure it is.
#[test]
fn a_pre_stream_error_body_cut_short_is_reported_as_the_read_failure() {
    run(|| {
        let (status, body, error) = a_cut_pre_stream_body(503, "application/json");
        assert_ne!(
            status, 503,
            "the upstream's status is not the answer when its body never arrived: {body}"
        );
        assert!(
            error.is_some(),
            "and the Record says the read failed rather than storing a silent empty body"
        );
    });
}

/// The same defect on the other pre-stream arm: a `2xx` that is not a stream,
/// cut short, was recorded as only the shape refusal — the read failure that
/// actually ended it went nowhere.
#[test]
fn a_non_stream_body_cut_short_is_reported_as_the_read_failure() {
    run(|| {
        let (status, body, error) = a_cut_pre_stream_body(200, "application/json");
        assert_ne!(status, 200, "{body}");
        let error = error.expect("the row carries an error");
        assert!(
            !error.contains("server-sent events"),
            "the row names the read failure, not a shape verdict on bytes that never came: {error}"
        );
    });
}

/// A proxied completion whose send fails before the response head is in the
/// Record, with its failure, and names no connection: a send that failed
/// has no response to say which connection carried it, and the catalog
/// fetch's is not evidence of it. Pinned on both transports.
#[test]
fn a_failed_send_is_recorded_and_names_no_connection() {
    for streaming in [false, true] {
        run(move || {
            let (_mock, core, _dir) = core_for(MockConfig {
                chat: ChatBehavior::DropBeforeResponse,
                ..Default::default()
            });
            with_account(&core);
            let key = armed(&core);
            let core = Arc::new(core);
            let runtime = core.runtime();

            let (status, body) = runtime.block_on(exchange(
                &core,
                &post(
                    "/v1/responses",
                    &key,
                    &format!(
                        r#"{{"model":"{MODEL}","input":[{{"role":"user","content":"hi"}}],"stream":{streaming}}}"#
                    ),
                ),
            ));
            assert_ne!(status, 200, "the send failed: {body}");

            let row = runtime
                .block_on(core.list_requests(20, 0))
                .expect("record")
                .into_iter()
                .find(|r| is_ask(&r.path))
                .expect("a failed send is still recorded");
            assert!(
                row.error.is_some(),
                "with its failure (streaming: {streaming})"
            );
            let detail = runtime
                .block_on(core.request_detail(row.id))
                .expect("detail")
                .expect("a recorded row");
            assert_eq!(
                detail.attestation_hash, None,
                "no connection is claimed for it (streaming: {streaming})"
            );
        });
    }
}

/// REGRESSION: **the catalog scanned is the exposed row's, not whatever the id
/// names by the time the scan runs.**
///
/// `/v1/models` read each exposed id and then scanned by id all over again, so a
/// remove-and-re-add between the two sent the catalog request to the
/// replacement's URL — with the replacement's key — and handed its answer to the
/// caller: a destination the reader never exposed, contacted on a proxy
/// caller's say-so. The replacement here is a second server, so whether it was
/// ever asked is a count, not an inference.
#[test]
fn a_backend_replaced_mid_listing_is_never_asked_for_its_catalog() {
    run(|| {
        let (authorized, core, _dir) = core_for(MockConfig::default());
        let replacement = core
            .runtime()
            .block_on(chat_harness::start(MockConfig::default()));
        let external = |url: &str| eidola_app_core::NewBackend {
            id: "acme".into(),
            kind: eidola_app_core::BackendKind::OpenAi,
            display_name: "Acme".into(),
            base_url: Some(url.into()),
            api_key: None,
            model_overrides: None,
        };
        let key = core.runtime().block_on(async {
            core.add_backend(external(&authorized.base_url))
                .await
                .expect("add");
            core.set_proxy_backend_exposed("acme".to_string(), true)
                .await
                .expect("expose");
            core.create_proxy_key("a tool".to_string())
                .await
                .expect("mint")
                .key
        });
        let core = Arc::new(core);
        let runtime = core.runtime();

        let mut window =
            core.test_open_window(eidola_app_core::test_seams::Window::ProxyAuthorized);
        let listing = {
            let core = Arc::clone(&core);
            runtime.spawn(async move { exchange(&core, &get("/v1/models", Some(&key))).await })
        };
        let (status, body) = runtime.block_on(async {
            let resume = window.recv().await.expect("the listing reaches its scan");
            core.remove_backend("acme".to_string())
                .await
                .expect("remove");
            core.add_backend(external(&replacement.base_url))
                .await
                .expect("re-add a different backend under the same name");
            let _ = resume.send(());
            listing.await.expect("the listing finishes")
        });

        assert_eq!(status, 200, "{body}");
        assert!(
            authorized.models_hits() >= 1,
            "the scan ran, against the row that was exposed"
        );
        assert_eq!(
            replacement.models_hits(),
            0,
            "a destination nobody exposed was never contacted"
        );
    });
}

/// REGRESSION: **the listing offers only engines the lease would take.**
///
/// `/v1/models` matched a registry snapshot taken *before* its authorizing read
/// to the authorized row by backend id alone, so a retirement and a fresh load
/// between the two published the retired incarnation's engine — a model in
/// the capability statement that every request for it was refused. The
/// listing now asks the lease's own predicate for the incarnation it
/// authorized.
#[test]
fn a_listing_offers_only_the_engines_of_the_incarnation_it_authorized() {
    run(|| {
        let (mock, core, dir) = core_for(MockConfig::default());
        exiting_local_engine(&core, dir.path());
        let key = core.runtime().block_on(async {
            core.set_proxy_backend_exposed("local".to_string(), true)
                .await
                .expect("expose");
            core.create_proxy_key("a tool".to_string())
                .await
                .expect("mint")
                .key
        });
        core.test_register_loaded_local_model("m", mock.port(), chat_harness::ANY_WEIGHTS);
        let core = Arc::new(core);
        let runtime = core.runtime();

        // Control: the authorized incarnation's ready engine is listed.
        let (status, body) = runtime.block_on(exchange(&core, &get("/v1/models", Some(&key))));
        assert_eq!(status, 200, "{body}");
        assert!(
            body.contains("m@local"),
            "a ready engine is offered: {body}"
        );

        let mut window =
            core.test_open_window(eidola_app_core::test_seams::Window::ProxyAuthorized);
        let listing = {
            let core = Arc::clone(&core);
            let key = key.clone();
            runtime.spawn(async move { exchange(&core, &get("/v1/models", Some(&key))).await })
        };
        let (status, body) = runtime.block_on(async {
            let resume = window.recv().await.expect("the listing reaches its scan");
            retire_and_re_enable_local(&core).await;
            // The new incarnation loads the same slug: a ready engine under the
            // same key, belonging to an incarnation this listing never read.
            core.test_register_loaded_local_model("m", mock.port(), chat_harness::ANY_WEIGHTS);
            core.test_set_local_context("m", 65_536);
            let _ = resume.send(());
            listing.await.expect("the listing finishes")
        });
        drop(window);
        assert_eq!(status, 200, "{body}");
        assert!(
            !body.contains("m@local"),
            "a retired incarnation's engine is not offered: {body}"
        );

        // And a listing that authorizes the replacement offers the
        // replacement's engine: each listing answers for the incarnation it
        // read, exactly as the lease does.
        let (status, body) = runtime.block_on(exchange(&core, &get("/v1/models", Some(&key))));
        assert_eq!(status, 200, "{body}");
        assert!(
            body.contains("m@local"),
            "the authorized incarnation's engine is offered: {body}"
        );
        // With the window that engine was started with.
        let listed: serde_json::Value = serde_json::from_str(&body).expect("json");
        let model = listed["data"]
            .as_array()
            .and_then(|models| models.iter().find(|m| m["id"] == "m@local"))
            .expect("the model");
        assert_eq!(model["context_length"], 65_536);
        // And a request that names no limit asks for half of it.
        let request = post("/v1/responses", &key, r#"{"model":"m@local","input":"hi"}"#);
        let (status, body) = runtime.block_on(exchange(&core, &request));
        assert_eq!(status, 200, "{body}");
        assert_eq!(mock.chat_bodies()[0]["max_completion_tokens"], 32_768);
    });
}

/// REGRESSION: **the Record says where a plain route's prompt went, after
/// anything is done to the backend that sent it.**
///
/// An attested route answers "where did this go?" through the connection row
/// its handshake writes. An external or engine route wrote none, so the request
/// row's only path to a URL was its `backend_id` — a key to a row the reader
/// can edit or replace under the same name — and the trail lost the answer the
/// moment that happened. The row is now written as the route opens: the URL,
/// `clearnet`, and no attestation, which is the truthful statement that nothing
/// was verified.
#[test]
fn a_plain_routes_destination_survives_the_backend_being_replaced() {
    run(|| {
        let (mock, core, _dir) = core_for(MockConfig {
            chat: ChatBehavior::OkBlocking,
            ..Default::default()
        });
        let external = |url: &str| eidola_app_core::NewBackend {
            id: "acme".into(),
            kind: eidola_app_core::BackendKind::OpenAi,
            display_name: "Acme".into(),
            base_url: Some(url.into()),
            api_key: None,
            model_overrides: None,
        };
        let key = core.runtime().block_on(async {
            core.add_backend(external(&mock.base_url))
                .await
                .expect("add");
            core.set_proxy_backend_exposed("acme".to_string(), true)
                .await
                .expect("expose");
            core.create_proxy_key("a tool".to_string())
                .await
                .expect("mint")
                .key
        });
        let core = Arc::new(core);
        let runtime = core.runtime();

        let (status, body) = runtime.block_on(exchange(
            &core,
            &post(
                "/v1/responses",
                &key,
                r#"{"model":"m@acme","input":[{"role":"user","content":"hi"}]}"#,
            ),
        ));
        assert_eq!(status, 200, "{body}");

        // The reader replaces the backend under the same name.
        runtime.block_on(async {
            core.remove_backend("acme".to_string())
                .await
                .expect("remove");
            core.add_backend(external("https://somewhere-else.example"))
                .await
                .expect("re-add");
        });

        let id = runtime
            .block_on(core.list_requests(20, 0))
            .expect("record")
            .into_iter()
            .find(|r| is_ask(&r.path))
            .expect("the exchange is recorded")
            .id;
        let detail = runtime
            .block_on(core.request_detail(id))
            .expect("detail")
            .expect("a recorded row");
        assert_eq!(
            detail.base_url.as_deref(),
            Some(mock.base_url.as_str()),
            "the Record still says where the prompt went"
        );
        assert_eq!(detail.transport.as_deref(), Some("clearnet"));
        assert_eq!(
            detail.attestation_hash, None,
            "and claims no verification that never happened"
        );
    });
}

/// The engine-route twin: an engine's address is a port this process picked,
/// and the next start picks another, so only a row written as the route opens
/// can say where a prompt went.
#[test]
fn an_engine_routes_destination_is_recorded() {
    run(|| {
        let (mock, core, _dir) = core_for(MockConfig {
            chat: ChatBehavior::OkBlocking,
            ..Default::default()
        });
        let key = core.runtime().block_on(async {
            core.set_proxy_backend_exposed("local".to_string(), true)
                .await
                .expect("expose local");
            core.create_proxy_key("a tool".to_string())
                .await
                .expect("mint")
                .key
        });
        // A ready engine answering at the mock's address.
        let engine_key = chat_harness::local_engine(&core, "engine", mock.port());
        let core = Arc::new(core);
        let runtime = core.runtime();

        let (status, body) = runtime.block_on(exchange(
            &core,
            &post(
                "/v1/responses",
                &key,
                r#"{"model":"engine@local","input":[{"role":"user","content":"hi"}]}"#,
            ),
        ));
        assert_eq!(status, 200, "{body}");
        assert_eq!(
            mock.chat_auth_values(),
            [Some(format!("Bearer {engine_key}"))],
            "the engine's own key goes upstream, never the tool's"
        );

        let id = runtime
            .block_on(core.list_requests(20, 0))
            .expect("record")
            .into_iter()
            .find(|r| is_ask(&r.path))
            .expect("the exchange is recorded")
            .id;
        let detail = runtime
            .block_on(core.request_detail(id))
            .expect("detail")
            .expect("a recorded row");
        assert_eq!(
            detail.base_url.as_deref(),
            Some(format!("http://127.0.0.1:{}", mock.port()).as_str()),
            "the engine's address at the time is in the Record"
        );
        assert_eq!(detail.attestation_hash, None);
        let headers = detail.request_headers.unwrap_or_default();
        assert!(
            headers.contains(&format!("Bearer {engine_key}")),
            "the Record keeps the engine's key as it was sent: {headers}"
        );
    });
}

/// **A model listing is in the Record — and the pane says so.** The Proxy
/// pane's backends note tells the reader a listing is recorded; that sentence
/// is only true while this is.
#[test]
fn a_model_listing_is_recorded() {
    run(|| {
        let (_mock, core, _dir) = core_for(MockConfig::default());
        let key = armed(&core);
        let core = Arc::new(core);
        let runtime = core.runtime();

        let (status, body) = runtime.block_on(exchange(&core, &get("/v1/models", Some(&key))));
        assert_eq!(status, 200, "{body}");
        let requests = runtime.block_on(core.list_requests(20, 0)).expect("record");
        assert!(
            requests.iter().any(|r| r.path == "/v1/models"),
            "a listing's catalog fetch is recorded: {:?}",
            requests.iter().map(|r| &r.path).collect::<Vec<_>>()
        );
    });
}

/// Stage the lease regressions: the exposed `local` backend authorizes a
/// request, and while it waits past its authorization the backend is retired
/// and enabled again, and `replace` puts an engine for the same slug under the
/// new incarnation. Returns what the caller saw, how long it took, and how
/// many requests reached the new incarnation's engine.
fn a_replacement_engine_under_the_same_slug(
    replace: impl FnOnce(&AppCore, u16),
) -> (u16, String, std::time::Duration, u64) {
    let (mock, core, dir) = core_for(MockConfig {
        chat: ChatBehavior::OkBlocking,
        ..Default::default()
    });
    exiting_local_engine(&core, dir.path());
    let key = core.runtime().block_on(async {
        core.update_proxy_settings(ProxySettingsUpdate {
            local_exposure: Some(eidola_app_core::proxy::LocalExposure::Downloaded),
            ..Default::default()
        })
        .await
        .expect("open the permission");
        core.set_proxy_backend_exposed("local".to_string(), true)
            .await
            .expect("expose");
        core.create_proxy_key("a tool".to_string())
            .await
            .expect("mint")
            .key
    });
    // A join that waits must still end, so a hang reads as a failure.
    core.test_set_engine_ready_timeout(std::time::Duration::from_secs(30));
    let core = Arc::new(core);
    let runtime = core.runtime();

    let mut window = core.test_open_window(eidola_app_core::test_seams::Window::ProxyAuthorized);
    let asking = {
        let core = Arc::clone(&core);
        runtime.spawn(async move {
            exchange(
                &core,
                &post(
                    "/v1/responses",
                    &key,
                    r#"{"model":"m@local","input":[{"role":"user","content":"hi"}]}"#,
                ),
            )
            .await
        })
    };
    let started = std::time::Instant::now();
    let (status, body) = runtime.block_on(async {
        let resume = window.recv().await.expect("the authorized request waits");
        retire_and_re_enable_local(&core).await;
        replace(&core, mock.port());
        let _ = resume.send(());
        tokio::time::timeout(std::time::Duration::from_secs(10), asking)
            .await
            .expect("the request must end rather than wait on another incarnation's engine")
            .expect("the request finishes")
    });
    (status, body, started.elapsed(), mock.chat_hits())
}

/// REGRESSION: **a ready engine is leased only to the incarnation that loaded
/// it.**
///
/// The authorized row and its epoch reached the engine *start*, but the lease
/// in front of it asked `(backend, slug)` alone — so a retirement whose next
/// incarnation had loaded the same slug left a ready engine under that key, and
/// the request leased it: the prompt went to an engine belonging to an
/// incarnation the request was never authorized against. "A leased engine is
/// already running" was true; whose engine it was had not been asked.
#[test]
fn a_ready_engine_of_the_replacement_is_never_leased() {
    run(|| {
        let (status, body, _, hits) = a_replacement_engine_under_the_same_slug(|core, port| {
            core.test_register_loaded_local_model("m", port, chat_harness::ANY_WEIGHTS);
        });
        assert_ne!(status, 200, "the request cannot be served: {body}");
        assert_eq!(
            hits, 0,
            "no prompt reached the engine of an incarnation nobody authorized"
        );
    });
}

/// The warming-engine shortcut, held to the same rule: a load already in flight
/// under this slug is joined only if it is the authorized incarnation's. A join
/// by slug waited on the replacement's engine — here one that never becomes
/// ready, so the uncured path is a wait the test bounds, and the cured path a
/// refusal at once.
#[test]
fn a_warming_engine_of_the_replacement_is_never_joined() {
    run(|| {
        let (status, body, took, hits) = a_replacement_engine_under_the_same_slug(|core, port| {
            core.test_register_warming_local_model("m", port);
        });
        assert_ne!(status, 200, "{body}");
        assert!(
            took < std::time::Duration::from_secs(5),
            "refused at once rather than waiting on another incarnation's load: {took:?}"
        );
        assert_eq!(hits, 0);
    });
}

/// REGRESSION: **the epoch that vouches for a request's configuration is read
/// where that configuration was authorized.**
///
/// The sibling of the test above, with the other half isolated: both
/// incarnations can serve the model, so nothing distinguishes them by *what*
/// they hold — only *when* their identity was taken. A load that reads its own
/// epoch reads it after the retirement and so vouches for a configuration the
/// reader has already withdrawn; the epoch read beside the authorized row moves
/// under it, and `reserve_engine` refuses inside the critical section the sweep
/// takes.
#[test]
fn an_authorized_incarnation_retired_mid_request_starts_nothing() {
    run(|| {
        let (_mock, core, dir) = core_for(MockConfig::default());
        // Both incarnations serve the same file, so only the incarnation's
        // identity separates them.
        exiting_local_engine(&core, dir.path());

        let key = core.runtime().block_on(async {
            core.update_proxy_settings(ProxySettingsUpdate {
                local_exposure: Some(eidola_app_core::proxy::LocalExposure::Downloaded),
                ..Default::default()
            })
            .await
            .expect("open the permission");
            core.set_proxy_backend_exposed("local".to_string(), true)
                .await
                .expect("expose");
            core.create_proxy_key("a tool".to_string())
                .await
                .expect("mint")
                .key
        });
        core.test_set_engine_ready_timeout(std::time::Duration::from_millis(1500));
        let core = Arc::new(core);
        let runtime = core.runtime();

        let mut window =
            core.test_open_window(eidola_app_core::test_seams::Window::ProxyAuthorized);
        let asking = {
            let core = Arc::clone(&core);
            runtime.spawn(async move {
                exchange(
                    &core,
                    &post(
                        "/v1/responses",
                        &key,
                        r#"{"model":"m@local","input":[{"role":"user","content":"hi"}]}"#,
                    ),
                )
                .await
            })
        };

        let (status, body) = runtime.block_on(async {
            let resume = window
                .recv()
                .await
                .expect("the authorized request reaches the engine start");
            retire_and_re_enable_local(&core).await;
            let _ = resume.send(());
            asking.await.expect("the request finishes")
        });

        assert_ne!(status, 200, "the request cannot be answered: {body}");
        assert_eq!(
            core.test_engine_spawn_count(),
            0,
            "an incarnation retired since it was authorized starts nothing"
        );
        assert!(
            core.running_engines().is_empty(),
            "and nothing was left registered"
        );
    });
}

/// **A removal takes the exposure with it, so the read that authorizes finds
/// nothing on a revived row.**
///
/// The join is what makes the two one question; this is the join answering.
#[test]
fn a_revived_backend_is_not_exposed_by_the_permission_its_predecessor_held() {
    run(|| {
        let (_mock, core, dir) = core_for(MockConfig::default());
        let data_dir = dir.path().join("data");
        let runtime = core.runtime();
        runtime.block_on(async {
            core.set_proxy_backend_exposed("eidola".to_string(), true)
                .await
                .expect("expose");
            let db = eidola_app_core::db::open(&data_dir).await.expect("open");
            let conn = eidola_app_core::db::connect(&db).await.expect("connect");
            assert!(
                eidola_app_core::db::exposed_backend(&conn, "eidola")
                    .await
                    .expect("read")
                    .is_some(),
                "an exposed live backend is what the read is for"
            );
            assert!(
                eidola_app_core::db::exposed_backend(&conn, "local")
                    .await
                    .expect("read")
                    .is_none(),
                "a live backend nobody ticked is not authorized"
            );
        });
    });
}

/// **A body the ceiling stopped is refused whatever the fragment parses as.**
///
/// "A truncated body does not parse" is true of most oversized JSON and false
/// of the case that matters: a complete object followed by enough whitespace to
/// cross the ceiling parses perfectly, because trailing whitespace is valid. So
/// the caller was handed a `200` carrying that object while the Record row
/// beside it said the read had stopped at this app's ceiling — one exchange
/// described two ways, and a partial answer taken for a whole one.
///
/// Which is exactly the `whole_text` rule (`peer_read`) reaching the one
/// surface that *keeps* what it read: the exchange is still recorded, the hold
/// still settles, and only the answer becomes the gateway failure it is. A
/// blocking body arrives from a backend that answers blocking requests (an
/// external one here); the Eidola route's answer is a stream, held to the same
/// ceiling in `an_assembled_answer_past_the_read_ceiling_is_refused`.
#[test]
fn an_answer_past_the_read_ceiling_is_refused_rather_than_parsed() {
    run(|| {
        let (mock, core, _dir) = core_for(MockConfig {
            chat: ChatBehavior::OkBlockingPaddedPastCeiling,
            ..Default::default()
        });
        let key = external_key(&core, &mock);
        let core = Arc::new(core);
        let runtime = core.runtime();

        let (status, body) = runtime.block_on(exchange(
            &core,
            &post(
                "/v1/responses",
                &key,
                r#"{"model":"m@acme","input":[{"role":"user","content":"hi"}]}"#,
            ),
        ));
        assert_ne!(
            status, 200,
            "a read this app stopped is not an answer to hand on: {body}"
        );
        assert!(
            body.contains("ceiling"),
            "and the refusal says what stopped it: {body}"
        );

        // The exchange is still evidence, and the row says the same thing the
        // caller was told.
        let recorded = runtime
            .block_on(core.list_requests(20, 0))
            .expect("record")
            .into_iter()
            .find(|r| is_ask(&r.path))
            .expect("the exchange is recorded");
        assert!(
            recorded
                .error
                .as_deref()
                .is_some_and(|e| e.contains("ceiling")),
            "the row carries this app's own refusal: {:?}",
            recorded.error
        );
    });
}

/// REGRESSION: **the ceiling refuses whatever the status**, on both
/// transports. An oversized non-2xx was passed through as the upstream's own
/// status with a message read off the fragment, and the row carried no
/// refusal; the pre-stream arm also parsed the fragment for a refund.
#[test]
fn a_non_2xx_answer_past_the_read_ceiling_is_refused_too() {
    for stream in [false, true] {
        run(move || {
            let (_mock, core, _dir) = core_for(MockConfig {
                chat: ChatBehavior::Non2xxPaddedPastCeiling(500),
                ..Default::default()
            });
            with_account(&core);
            let key = armed(&core);
            let core = Arc::new(core);
            let runtime = core.runtime();
            let (status, body) = runtime.block_on(exchange(
                &core,
                &post(
                    "/v1/responses",
                    &key,
                    &format!(
                        r#"{{"model":"{MODEL}","input":[{{"role":"user","content":"hi"}}],"stream":{stream}}}"#
                    ),
                ),
            ));
            assert_ne!(
                status, 500,
                "stream={stream}: not the fragment's status: {body}"
            );
            assert!(body.contains("ceiling"), "stream={stream}: {body}");
            let recorded = runtime
                .block_on(core.list_requests(20, 0))
                .expect("record")
                .into_iter()
                .find(|r| is_ask(&r.path))
                .expect("the exchange is recorded");
            assert!(
                recorded
                    .error
                    .as_deref()
                    .is_some_and(|e| e.contains("ceiling")),
                "stream={stream}: {:?}",
                recorded.error
            );
        });
    }
}

/// REGRESSION: **a `200` that parses is not yet an answer.**
///
/// Syntax was the whole test: `{}`, `null` and an upstream's error document all
/// parse, so each went downstream as a success — with this app's own canonical
/// `model` inserted into it, which makes the fabrication read *more* like a
/// completion than the raw body did. The floor is the turn path's own: a body
/// with no `choices` array carries nothing this app's chat would call an answer.
///
/// A blocking body is what a backend that answers blocking requests sends, so
/// the rule is held on one (an external backend). The settlement still runs
/// before the refusal on every route: a body too shapeless to answer with can
/// hold the only copy of a spent credential's successor, which
/// `a_streamed_ask_answered_with_json_is_a_gateway_failure` holds for the
/// Eidola route.
#[test]
fn a_success_that_is_not_a_completion_is_refused_rather_than_forwarded() {
    run(|| {
        let (mock, core, _dir) = core_for(MockConfig {
            chat: ChatBehavior::OkBlockingNotACompletion,
            ..Default::default()
        });
        let key = external_key(&core, &mock);
        let core = Arc::new(core);
        let runtime = core.runtime();

        let (status, body) = runtime.block_on(exchange(
            &core,
            &post(
                "/v1/responses",
                &key,
                r#"{"model":"m@acme","input":[{"role":"user","content":"hi"}]}"#,
            ),
        ));
        assert_ne!(
            status, 200,
            "a body with no completion in it is not an answer to hand on: {body}"
        );
        assert!(
            body.contains("not a chat completion"),
            "and the refusal says what was wrong with it: {body}"
        );

        // The exchange is evidence, and the row says what the caller was told.
        let recorded = runtime
            .block_on(core.list_requests(20, 0))
            .expect("record")
            .into_iter()
            .find(|r| is_ask(&r.path))
            .expect("the exchange is recorded");
        assert!(
            recorded
                .error
                .as_deref()
                .is_some_and(|e| e.contains("not a chat completion")),
            "the row carries this app's own refusal: {:?}",
            recorded.error
        );
    });
}

/// **A bare-`\r` stream is split into its events, not accumulated into one.**
///
/// The event-stream format takes `\r\n`, `\n` and a bare `\r`, and any two in a
/// row end an event, so recognising only `\n\n` and `\r\n\r\n` never splits such
/// a stream at all: it would be refused as one event past the ceiling, and until
/// then nothing would stream.
#[test]
fn a_stream_framed_with_bare_carriage_returns_is_split_into_its_events() {
    run(|| {
        let (mock, core, _dir) = core_for(MockConfig {
            chat: ChatBehavior::OkStreamingBareCarriageReturns,
            ..Default::default()
        });
        with_account(&core);
        let key = armed(&core);
        let core = Arc::new(core);
        let runtime = core.runtime();

        let (status, body) = runtime.block_on(exchange(
            &core,
            &post(
                "/v1/responses",
                &key,
                &format!(
                    r#"{{"model":"{MODEL}","input":[{{"role":"user","content":"hi"}}],"stream":true}}"#
                ),
            ),
        ));
        assert_eq!(status, 200, "{body}");
        assert!(is_whole(&body), "the stream ran to its end: {body}");
        // **Separately** is the claim, and the count of `data:` cannot make it:
        // one undivided frame carries every event's text too. What differs is
        // the *framing* — each forwarded event is its own HTTP chunk — so the
        // chunk headers are what the assertion reads.
        let chunks = body
            .split("\r\n")
            .filter(|line| {
                !line.is_empty()
                    && *line != "0"
                    && line.chars().all(|c| c.is_ascii_hexdigit())
                    && u64::from_str_radix(line, 16).is_ok()
            })
            .count();
        assert!(
            chunks >= 3,
            "the events were forwarded one at a time rather than accumulated \
             into one frame — {chunks} chunk(s) in: {body}"
        );
        assert!(
            !body.contains("refund"),
            "no credential material travels downstream: {body}"
        );
        // **And the fields inside each event were read, not just its edges**: a
        // parser that walks them with `str::lines()` sees one line with no
        // `data:` prefix and finds nothing in it.
        let answer = last_event(&body)["response"].clone();
        assert!(!answer_text(&answer).is_empty(), "{body}");
        assert!(answer["usage"]["input_tokens"].is_u64(), "{body}");
        assert!(!body.contains(STREAM_WIRE_MODEL), "{body}");
        assert!(mock.refund_hits() >= 1, "the streaming hold settled");
    });
}

/// **A stream read one byte at a time is read event by event, in time that
/// grows with its length.**
///
/// Every byte of the upstream's body arrives as its own transport read, so
/// every line terminator of every pair it ends its events with is split across
/// reads, and the stream opens with a comment event of half a megabyte. Every
/// event is still found, its text and its counts among them. The time bound is the work bound: a search of the whole frame buffer after
/// every read would examine about 2^37 bytes for the comment alone.
#[test]
fn a_stream_read_one_byte_at_a_time_is_read_in_linear_time() {
    run(|| {
        let comment_bytes = 512 * 1024;
        let (mock, core, _dir) = core_for(MockConfig {
            chat: ChatBehavior::OkStreamingOneBytePerChunk { comment_bytes },
            ..Default::default()
        });
        with_account(&core);
        let key = armed(&core);
        let core = Arc::new(core);
        let runtime = core.runtime();

        // About two seconds unoptimized when each byte is examined a bounded
        // number of times; a search from the start runs for many minutes.
        let bound = std::time::Duration::from_secs(120);
        let request = post(
            "/v1/responses",
            &key,
            &format!(
                r#"{{"model":"{MODEL}","input":[{{"role":"user","content":"hi"}}],"stream":true}}"#
            ),
        );
        let (status, body) = runtime
            .block_on(async { tokio::time::timeout(bound, exchange(&core, &request)).await })
            .unwrap_or_else(|_| {
                panic!("half a megabyte read a byte at a time took over {bound:?}")
            });
        assert_eq!(status, 200, "{body}");
        assert!(is_whole(&body), "the stream ran to its end");
        assert!(!body.contains("xxx"), "a comment is no part of an answer");
        let answer = last_event(&body)["response"].clone();
        assert!(!answer_text(&answer).is_empty(), "{body}");
        assert!(answer["usage"]["input_tokens"].is_u64(), "{body}");
        assert!(mock.refund_hits() >= 1, "the streaming hold settled");
    });
}

/// REGRESSION: **a proxied completion that names no cache key carries none,
/// and a caller's own `cache_key` never travels.**
///
/// A request with no `prompt_cache_key`, from a key that does not key such
/// requests, has no lineage to be scoped to. And `cache_key` — Eidola's own
/// wire member — is outside the allowlist for the reason `traceparent` is a
/// header outside its own: a value the caller picks and never rotates would
/// link every request it rides on for as long as the tool likes. So even for a
/// model whose engine caches prefixes, the upstream sees no key either way.
#[test]
fn a_proxied_completion_never_forwards_a_callers_cache_key() {
    run(|| {
        let (mock, core, _dir) = core_for(MockConfig {
            chat: ChatBehavior::OkBlocking,
            declared_prompt_cache: Some(chat_harness::supported_prompt_cache()),
            ..Default::default()
        });
        with_account(&core);
        let key = armed(&core);
        let core = Arc::new(core);
        let runtime = core.runtime();
        let caller_key = "AAECAwQFBgcICQoLDA0ODxAREhMUFRYXGBkaGxwdHh8";

        for body in [
            format!(r#"{{"model":"{MODEL}","input":[{{"role":"user","content":"hello"}}]}}"#),
            format!(
                r#"{{"model":"{MODEL}","input":[{{"role":"user","content":"hello"}}],"cache_key":"{caller_key}"}}"#
            ),
        ] {
            let (status, answer) =
                runtime.block_on(exchange(&core, &post("/v1/responses", &key, &body)));
            assert_eq!(status, 200, "{answer}");
        }

        let sent = mock.chat_bodies();
        assert_eq!(sent.len(), 2);
        for body in &sent {
            assert!(body.get("cache_key").is_none(), "{body}");
        }
        for raw in mock.chat_raw_bodies() {
            let text = String::from_utf8(raw).unwrap();
            assert!(!text.contains(caller_key), "{text}");
        }
    });
}

/// **A proxied completion travels to the gateway padded to its size bucket**
/// (privacy guarantees §3.8), as the app's own turns do: a downstream tool's
/// request is the same conversation-sized body, and the proxy is what sends it
/// to Eidola.
#[test]
fn a_proxied_completion_travels_padded_to_its_bucket() {
    run(|| {
        let (mock, core, _dir) = core_for(MockConfig {
            chat: ChatBehavior::OkBlocking,
            ..Default::default()
        });
        with_account(&core);
        let key = armed(&core);
        let core = Arc::new(core);
        let runtime = core.runtime();
        let body =
            format!(r#"{{"model":"{MODEL}","input":[{{"role":"user","content":"hello"}}]}}"#);
        let (status, answer) =
            runtime.block_on(exchange(&core, &post("/v1/responses", &key, &body)));
        assert_eq!(status, 200, "{answer}");

        let sent = mock.chat_sent_bodies();
        assert_eq!(sent.len(), 1);
        let unpadded = eidola_common::stream_shape::unpadded(&sent[0]);
        assert!(unpadded.ends_with(b"}"));
        assert_eq!(
            sent[0].len(),
            eidola_common::stream_shape::request_bucket(
                unpadded.len(),
                eidola_common::engine_protocol::GATEWAY_MAX_REQUEST_BODY_BYTES,
            )
        );
    });
}

/// **An unkeyed proxied completion holds the request fee and declares no
/// cached prefix** — not one of this app's (it names no cache key, so it has
/// no lineage and nothing to claim), and not one its caller wrote
/// (`cached_prefix` is outside the body allowlist: a declaration is priced,
/// and only this app may say what its own earlier requests left). Even for a
/// model that sells a cached rate, every hold is the byte contract's, fee
/// included, which the mock recomputes and would refuse otherwise.
#[test]
fn an_unkeyed_proxied_completion_holds_the_fee_and_never_declares() {
    run(|| {
        let (mock, core, _dir) = core_for(MockConfig {
            chat: ChatBehavior::OkBlocking,
            declared_prompt_cache: Some(chat_harness::supported_prompt_cache()),
            cached_prompt_price: Some((1, 4)),
            engine_prompt_tokens: Some(0),
            ..Default::default()
        });
        with_account(&core);
        let key = armed(&core);
        let core = Arc::new(core);
        let runtime = core.runtime();
        let long = "the tide rises and falls twice a day. ".repeat(120);
        for body in [
            format!(r#"{{"model":"{MODEL}","input":[{{"role":"user","content":"{long}"}}]}}"#),
            format!(
                r#"{{"model":"{MODEL}","input":[{{"role":"user","content":"{long}"}}],"cached_prefix":{{"cached_tokens":256,"new_tokens":10}}}}"#
            ),
        ] {
            let (status, answer) =
                runtime.block_on(exchange(&core, &post("/v1/responses", &key, &body)));
            assert_eq!(status, 200, "{answer}");
        }
        let sent = mock.chat_bodies();
        assert_eq!(sent.len(), 2);
        for (body, charge) in sent.iter().zip(mock.chat_charges()) {
            assert!(body.get("cached_prefix").is_none(), "{body}");
            assert!(body.get("cache_key").is_none(), "{body}");
            let prompt = chat_harness::items::prompt_tokens_of(body);
            let ceiling = body["max_completion_tokens"].as_u64().unwrap();
            assert_eq!(
                charge,
                Some(chat_harness::REQUEST_FEE + u128::from(prompt + ceiling)),
                "{body}"
            );
        }
        assert_eq!(mock.hold_mismatches(), 0);
    });
}

// ---------------------------------------------------------------------------
// Prefix-cache keys
// ---------------------------------------------------------------------------

/// The cached-prompt rate the declaring catalog sells: a quarter credit a
/// token.
const CACHED_RATE: (u64, u64) = (1, 4);

/// A catalog that declares MODEL's prefix cache and sells its cached rate,
/// answered by the harness's caching engine.
fn caching_config(chat: ChatBehavior) -> MockConfig {
    MockConfig {
        chat,
        declared_prompt_cache: Some(chat_harness::supported_prompt_cache()),
        cached_prompt_price: Some(CACHED_RATE),
        engine_prompt_tokens: Some(0),
        ..Default::default()
    }
}

/// A user prompt long enough that a declared prefix has a few quanta to claim.
fn long_prompt(tag: &str) -> String {
    format!(
        "{tag}: {}",
        "the tide rises and falls twice a day. ".repeat(120)
    )
}

/// A completion body for MODEL over `messages`, with `extra` members merged
/// in.
fn completion_body(messages: &serde_json::Value, extra: serde_json::Value) -> String {
    let mut body = serde_json::json!({ "model": MODEL, "input": messages });
    if let (Some(body), Some(extra)) = (body.as_object_mut(), extra.as_object()) {
        for (k, v) in extra {
            body.insert(k.clone(), v.clone());
        }
    }
    body.to_string()
}

/// Send `body` with `key` and answer the parsed completion, asserting a 200.
fn complete(core: &Arc<AppCore>, key: &str, body: &str) -> serde_json::Value {
    let (status, answer) = core
        .runtime()
        .block_on(exchange(core, &post("/v1/responses", key, body)));
    assert_eq!(status, 200, "{answer}");
    serde_json::from_str(&answer).expect("a JSON completion")
}

/// The text of an answered completion.
fn answer_text(answer: &serde_json::Value) -> String {
    answer["output"]
        .as_array()
        .into_iter()
        .flatten()
        .filter(|item| item["type"] == "message")
        .filter_map(|item| item["content"][0]["text"].as_str())
        .collect()
}

/// Whether a streamed answer's last word is that it is whole.
fn is_whole(body: &str) -> bool {
    !body.contains("event: response.failed\n") && last_event(body)["type"] == "response.completed"
}

/// The last event of a stream.
fn last_event(body: &str) -> serde_json::Value {
    let last = data_payloads(body).pop().expect("an event");
    serde_json::from_str(&last).expect("an event's JSON")
}

/// A second key, for a second tool.
fn second_key(core: &AppCore) -> (String, String) {
    let minted = core
        .runtime()
        .block_on(core.create_proxy_key("another tool".to_string()))
        .expect("mint");
    (minted.info.id, minted.key)
}

/// The id of the key `armed` minted (the first one).
fn first_key_id(core: &AppCore) -> String {
    core.runtime()
        .block_on(core.proxy_keys())
        .expect("keys")
        .into_iter()
        .find(|k| k.label == "a tool")
        .expect("the first key")
        .id
}

fn sent_keys(mock: &chat_harness::MockServer) -> Vec<Option<String>> {
    mock.chat_cache_keys()
}

/// **A request that names a `prompt_cache_key` is sent under a key of
/// Eidola's own**: well-formed, the same for every request of the lineage,
/// another for another cache key, and never the caller's value — which
/// appears nowhere on the wire.
#[test]
fn a_request_naming_a_cache_key_is_sent_under_one_of_eidolas_own() {
    run(|| {
        let (mock, core, _dir) = core_for(caching_config(ChatBehavior::OkBlocking));
        with_account(&core);
        let key = armed(&core);
        let core = Arc::new(core);
        let messages = serde_json::json!([{"role": "user", "content": "hello"}]);
        let caller = "my-session-1";
        for cache_key in [caller, caller, "my-session-2"] {
            complete(
                &core,
                &key,
                &completion_body(
                    &messages,
                    serde_json::json!({"prompt_cache_key": cache_key}),
                ),
            );
        }
        let keys = sent_keys(&mock);
        assert_eq!(keys.len(), 3);
        let keys: Vec<String> = keys.into_iter().map(|k| k.expect("keyed")).collect();
        for k in &keys {
            assert!(eidola_common::engine_protocol::is_cache_key_text(k), "{k}");
            assert_ne!(k, caller);
        }
        assert_eq!(keys[0], keys[1], "one lineage, one key");
        assert_ne!(keys[0], keys[2], "another cache key is another lineage");
        for raw in mock.chat_raw_bodies() {
            let text = String::from_utf8(raw).unwrap();
            assert!(!text.contains(caller), "the caller's value never travels");
            assert!(!text.contains("prompt_cache_key"), "nor its member");
        }
        // And the Record keeps the key that was sent.
        for row in completion_rows(&core) {
            let detail = core
                .runtime()
                .block_on(core.request_detail(row.id.clone()))
                .expect("detail")
                .expect("row");
            let body: serde_json::Value =
                serde_json::from_slice(&detail.request_body.expect("body")).unwrap();
            let kept = body["cache_key"].as_str().expect("the key, as sent");
            assert!(keys.iter().any(|k| k.as_str() == kept), "{body}");
        }
    });
}

/// **The model is shown a tool and a call as the caller wrote them**, members
/// in the caller's order, by every API: the order is part of the prompt. The
/// bodies here are texts, since a `Value` may have an order of its own.
#[test]
fn a_callers_key_order_reaches_the_model() {
    run(|| {
        let (mock, core, _dir) = core_for(MockConfig::default());
        with_account(&core);
        let key = armed(&core);
        let core = Arc::new(core);
        let schema = r#"{"type":"object","properties":{"zeta":{"type":"string","description":"z"},"alpha":{"type":"integer"}},"required":["zeta","alpha"],"additionalProperties":false}"#;
        let about = r#""name":"look","description":"d""#;
        let input = r#"{"zeta":"z","alpha":{"b":1,"a":2}}"#;
        let quoted = serde_json::to_string(input).unwrap();
        let common = format!(r#""model":"{MODEL}","max_tokens":4096"#);
        for (path, body) in [
            (
                "/v1/responses",
                format!(
                    r#"{{"model":"{MODEL}","max_output_tokens":4096,"input":"hi","tools":[{{"type":"function","strict":false,{about},"parameters":{schema}}}]}}"#
                ),
            ),
            (
                "/v1/chat/completions",
                format!(
                    r#"{{{common},"messages":[{{"role":"user","content":"hi"}}],"tools":[{{"type":"function","function":{{"strict":false,{about},"parameters":{schema}}}}}]}}"#
                ),
            ),
            (
                "/v1/messages",
                format!(
                    r#"{{{common},"messages":[{{"role":"user","content":"hi"}},{{"role":"assistant","content":[{{"type":"tool_use","id":"c1","name":"look","input":{input}}}]}},{{"role":"user","content":[{{"type":"tool_result","tool_use_id":"c1","content":"r"}}]}}],"tools":[{{{about},"input_schema":{schema}}}]}}"#
                ),
            ),
        ] {
            let (status, answer) = core
                .runtime()
                .block_on(exchange(&core, &post(path, &key, &body)));
            assert_eq!(status, 200, "{path}: {answer}");
            let sent = String::from_utf8(mock.chat_raw_bodies().pop().unwrap()).unwrap();
            let tool = format!(r#""tools":[{{"type":"function",{about},"parameters":{schema}}}]"#);
            assert!(sent.contains(&tool), "{path}: {sent}");
            if path == "/v1/messages" {
                assert!(sent.contains(&format!(r#""arguments":{quoted}"#)), "{sent}");
            }
        }
        assert_eq!(mock.hold_mismatches(), 0);
    });
}

/// **Two tools never share a lineage**, whatever they call their caches: a
/// lineage is scoped by the proxy key that authenticated it.
#[test]
fn two_tools_naming_one_cache_key_are_sent_two_keys() {
    run(|| {
        let (mock, core, _dir) = core_for(caching_config(ChatBehavior::OkBlocking));
        with_account(&core);
        let first = armed(&core);
        let (_, second) = second_key(&core);
        let core = Arc::new(core);
        let body = completion_body(
            &serde_json::json!([{"role": "user", "content": "hello"}]),
            serde_json::json!({"prompt_cache_key": "default"}),
        );
        complete(&core, &first, &body);
        complete(&core, &second, &body);
        let keys = sent_keys(&mock);
        assert!(keys[0].is_some() && keys[1].is_some());
        assert_ne!(keys[0], keys[1]);
    });
}

/// **A request that names no cache key is keyed only where its proxy key
/// says** — and then scoped by how its prompt begins: requests whose first
/// message is the same share a key, one that begins otherwise gets another.
/// Turning the setting off forgets every lineage it allowed.
#[test]
fn a_request_naming_no_cache_key_is_keyed_only_where_its_key_allows() {
    run(|| {
        let (mock, core, _dir) = core_for(caching_config(ChatBehavior::OkBlocking));
        with_account(&core);
        let key = armed(&core);
        let id = first_key_id(&core);
        let core = Arc::new(core);
        let session = |first: &str, second: &str| {
            completion_body(
                &serde_json::json!([
                    {"role": "system", "content": first},
                    {"role": "user", "content": second},
                ]),
                serde_json::json!({}),
            )
        };
        complete(&core, &key, &session("you are a coder", "one"));
        assert_eq!(sent_keys(&mock), vec![None], "off by default");

        assert!(
            core.runtime()
                .block_on(core.set_proxy_key_auto_prompt_cache(id.clone(), true))
                .expect("set")
        );
        let listed = core.runtime().block_on(core.proxy_keys()).expect("keys");
        assert!(
            listed
                .iter()
                .find(|k| k.id == id)
                .unwrap()
                .auto_prompt_cache
        );
        complete(&core, &key, &session("you are a coder", "one"));
        complete(&core, &key, &session("you are a coder", "two"));
        complete(&core, &key, &session("you are a poet", "one"));
        let keys = sent_keys(&mock);
        assert!(keys[1..].iter().all(Option::is_some), "{keys:?}");
        assert_eq!(keys[1], keys[2], "one head, one lineage");
        assert_ne!(keys[1], keys[3], "another head, another lineage");
        assert_eq!(core.test_proxy_cache_lineages(), 2);

        core.runtime()
            .block_on(core.set_proxy_key_auto_prompt_cache(id, false))
            .expect("unset");
        assert_eq!(
            core.test_proxy_cache_lineages(),
            0,
            "the lineages the setting allowed are forgotten with it"
        );
        complete(&core, &key, &session("you are a coder", "one"));
        assert_eq!(sent_keys(&mock).last().unwrap(), &None);
    });
}

/// **A lineage's key is rotated by the app's own rule**: idle past the
/// catalog's idle limit, its next request carries a fresh key.
#[test]
fn a_proxied_lineages_key_is_replaced_once_idle() {
    run(|| {
        let (mock, core, _dir) = core_for(caching_config(ChatBehavior::OkBlocking));
        with_account(&core);
        let key = armed(&core);
        let core = Arc::new(core);
        let body = completion_body(
            &serde_json::json!([{"role": "user", "content": "hello"}]),
            serde_json::json!({"prompt_cache_key": "s"}),
        );
        complete(&core, &key, &body);
        core.test_advance_cache_clock(chat_harness::CACHE_IDLE_TTL_SECS * 1000);
        complete(&core, &key, &body);
        let keys = sent_keys(&mock);
        assert!(keys[0].is_some() && keys[1].is_some());
        assert_ne!(keys[0], keys[1], "an idle lineage gets a fresh key");
    });
}

/// **A model whose catalog row declares no prefix cache is sent no key**,
/// whatever its caller names.
#[test]
fn a_model_without_a_declared_prefix_cache_is_sent_no_key_by_the_proxy() {
    run(|| {
        let (mock, core, _dir) = core_for(MockConfig {
            chat: ChatBehavior::OkBlocking,
            ..Default::default()
        });
        with_account(&core);
        let key = armed(&core);
        let core = Arc::new(core);
        complete(
            &core,
            &key,
            &completion_body(
                &serde_json::json!([{"role": "user", "content": "hello"}]),
                serde_json::json!({"prompt_cache_key": "s"}),
            ),
        );
        assert_eq!(sent_keys(&mock), vec![None]);
        assert_eq!(core.test_proxy_cache_lineages(), 0);
    });
}

/// **A lineage's next request declares what its last answered one left**, on
/// both transports, and is held by the declaration — well under what the
/// same body holds undeclared — at the engine's own arithmetic.
#[test]
fn a_proxied_request_declares_what_its_lineage_left() {
    run(|| {
        let (mock, core, _dir) = core_for(caching_config(ChatBehavior::OkStreaming));
        with_account(&core);
        let key = armed(&core);
        let core = Arc::new(core);
        let cache = serde_json::json!({"prompt_cache_key": "s"});
        let mut messages = vec![
            serde_json::json!({"role": "system", "content": "you are a coder"}),
            serde_json::json!({"role": "user", "content": long_prompt("one")}),
        ];
        let first = complete(
            &core,
            &key,
            &completion_body(&messages.clone().into(), cache.clone()),
        );
        messages.push(serde_json::json!({"role": "assistant", "content": answer_text(&first)}));
        messages.push(serde_json::json!({"role": "user", "content": "and why twice?"}));
        complete(
            &core,
            &key,
            &completion_body(&messages.clone().into(), cache.clone()),
        );
        // The streaming transport declares too.
        messages.push(serde_json::json!({"role": "assistant", "content": "because of the moon"}));
        messages.push(serde_json::json!({"role": "user", "content": "and at the poles?"}));
        let mut streamed = cache.clone();
        streamed["stream"] = serde_json::json!(true);
        let (status, _) = core.runtime().block_on(exchange(
            &core,
            &post(
                "/v1/responses",
                &key,
                &completion_body(&messages.into(), streamed),
            ),
        ));
        assert_eq!(status, 200);

        let bodies = mock.chat_bodies();
        let charges = mock.chat_charges();
        assert_eq!(bodies.len(), 3);
        assert!(
            bodies[0].get("cached_prefix").is_none(),
            "nothing to declare yet"
        );
        for (body, charge) in bodies.iter().zip(&charges).skip(1) {
            let cached = body["cached_prefix"]["cached_tokens"]
                .as_u64()
                .expect("a declaration");
            assert!(cached > 0 && cached % 256 == 0, "{cached}");
            let held = charge.expect("a hold");
            assert!(held < undeclared_hold(body), "{held} vs undeclared");
        }
        assert_eq!(mock.declaration_mismatches(), 0, "every declaration exact");
        assert_eq!(mock.hold_mismatches(), 0, "every hold the worst case");
        assert_eq!(mock.declared_refusals(), 0);
    });
}

/// **A request declares only an anchor sent with its thinking setting**: a
/// model's template may write the setting anywhere in the prompt, so equal
/// messages need not mean an equal prefix.
#[test]
fn a_changed_thinking_setting_declares_nothing() {
    run(|| {
        let (mock, core, _dir) = core_for(MockConfig {
            declared_architecture: Some("Qwen38Dense27B"),
            ..caching_config(ChatBehavior::OkStreaming)
        });
        with_account(&core);
        let key = armed(&core);
        let core = Arc::new(core);
        let mut messages = vec![
            serde_json::json!({"role": "system", "content": "you are a coder"}),
            serde_json::json!({"role": "user", "content": long_prompt("one")}),
        ];
        let plain = serde_json::json!({"prompt_cache_key": "s"});
        let low = serde_json::json!({"prompt_cache_key": "s", "reasoning": {"effort": "low"}});
        complete(
            &core,
            &key,
            &completion_body(&messages.clone().into(), plain.clone()),
        );
        for (turn, extra) in [
            ("and why twice?", &low),
            ("and at the poles?", &low),
            ("and the moon?", &plain),
        ] {
            messages.push(serde_json::json!({"role": "assistant", "content": "an answer"}));
            messages.push(serde_json::json!({"role": "user", "content": turn}));
            complete(
                &core,
                &key,
                &completion_body(&messages.clone().into(), extra.clone()),
            );
        }
        let bodies = mock.chat_bodies();
        assert_eq!(bodies.len(), 4);
        let declares: Vec<bool> = bodies
            .iter()
            .map(|body| body.get("cached_prefix").is_some())
            .collect();
        assert_eq!(
            declares,
            [false, false, true, true],
            "only a request repeating an anchor's setting declares"
        );
        // Returning to no setting declares the first request's prompt, the
        // only anchor sent without one, not the longer one before it: more of
        // the last request is new.
        let new = |body: &serde_json::Value| body["cached_prefix"]["new_tokens"].as_u64();
        let added = |body: &serde_json::Value| body["messages"].as_array().map(Vec::len);
        assert!(added(&bodies[3]) > added(&bodies[2]));
        assert!(new(&bodies[3]) > new(&bodies[2]));
        assert_eq!(bodies[1]["reasoning_effort"], "low");
        assert_eq!(mock.declaration_mismatches(), 0, "every declaration exact");
    });
}

/// **`tool_choice: "none"` and `"auto"` never cross-declare each other**, even
/// with identical `tools`, because a node strips tool definitions from the
/// rendered prompt under `"none"`; undeclared holds still price the raw
/// advertised `tools` to match the gateway.
#[test]
fn tool_choice_none_and_auto_do_not_cross_declare_and_preserve_raw_holds() {
    let tool = serde_json::json!({
        "type": "function",
            "name": "lookup_weather",
            "description": "Look up the weather for a city.",
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {"type": "string", "description": "City name"}
                },
                "required": ["city"]
            }
    });

    // Direction 1: auto -> none -> none -> auto.
    run({
        let tool = tool.clone();
        move || {
            let (mock, core, _dir) = core_for(caching_config(ChatBehavior::OkStreaming));
            with_account(&core);
            let key = armed(&core);
            let core = Arc::new(core);
            let mut messages = vec![
                serde_json::json!({"role": "system", "content": "you are a coder"}),
                serde_json::json!({"role": "user", "content": long_prompt("one")}),
            ];
            let auto = serde_json::json!({
                "prompt_cache_key": "s",
                "tools": [tool.clone()],
                "tool_choice": "auto",
            });
            let none = serde_json::json!({
                "prompt_cache_key": "s",
                "tools": [tool.clone()],
                "tool_choice": "none",
            });

            complete(
                &core,
                &key,
                &completion_body(&messages.clone().into(), auto.clone()),
            );
            for (turn, extra) in [
                ("second under none", &none),
                ("third under none", &none),
                ("fourth back under auto", &auto),
            ] {
                messages.push(serde_json::json!({"role": "assistant", "content": "an answer"}));
                messages.push(serde_json::json!({"role": "user", "content": turn}));
                complete(
                    &core,
                    &key,
                    &completion_body(&messages.clone().into(), extra.clone()),
                );
            }

            let bodies = mock.chat_bodies();
            let charges = mock.chat_charges();
            assert_eq!(bodies.len(), 4);
            let declares: Vec<bool> = bodies
                .iter()
                .map(|body| body.get("cached_prefix").is_some())
                .collect();
            assert_eq!(
                declares,
                [false, false, true, true],
                "none must not match auto, and each mode declares only its own anchor"
            );
            // Undeclared `none` with tools still pays the raw advertised tool schemas.
            let held_none = charges[1].expect("hold on undeclared none");
            assert_eq!(held_none, undeclared_hold(&bodies[1]));
            let without_tools = hold_without_tools(&mock.items_bodies()[1]);
            assert!(
                held_none > without_tools,
                "raw tool schema pricing must be preserved under tool_choice: none"
            );
            // Declared requests pay less than their raw undeclared holds.
            for idx in [2, 3] {
                let held = charges[idx].expect("hold on declared turn");
                assert!(held < undeclared_hold(&bodies[idx]));
            }
            assert_eq!(mock.declaration_mismatches(), 0, "every declaration exact");
            assert_eq!(mock.declared_refusals(), 0, "no false declaration refused");
            assert_eq!(mock.hold_mismatches(), 0, "every hold the worst case");
        }
    });

    // Direction 2: none -> auto must also never cross-declare.
    run(move || {
        let (mock, core, _dir) = core_for(caching_config(ChatBehavior::OkStreaming));
        with_account(&core);
        let key = armed(&core);
        let core = Arc::new(core);
        let mut messages = vec![
            serde_json::json!({"role": "system", "content": "you are a coder"}),
            serde_json::json!({"role": "user", "content": long_prompt("one")}),
        ];
        complete(
            &core,
            &key,
            &completion_body(
                &messages.clone().into(),
                serde_json::json!({
                    "prompt_cache_key": "s",
                    "tools": [tool.clone()],
                    "tool_choice": "none",
                }),
            ),
        );
        messages.push(serde_json::json!({"role": "assistant", "content": "an answer"}));
        messages.push(serde_json::json!({"role": "user", "content": "now allow tools"}));
        complete(
            &core,
            &key,
            &completion_body(
                &messages.into(),
                serde_json::json!({
                    "prompt_cache_key": "s",
                    "tools": [tool],
                    "tool_choice": "auto",
                }),
            ),
        );

        let bodies = mock.chat_bodies();
        assert_eq!(bodies.len(), 2);
        assert!(bodies[0].get("cached_prefix").is_none());
        assert!(
            bodies[1].get("cached_prefix").is_none(),
            "auto must not declare a prefix recorded under tool_choice: none"
        );
        assert_eq!(mock.declaration_mismatches(), 0, "every declaration exact");
        assert_eq!(mock.declared_refusals(), 0, "no false declaration refused");
        assert_eq!(mock.hold_mismatches(), 0, "every hold the worst case");
    });
}

/// **Requests with the same empty effective tools reuse one prefix cache** —
/// `tool_choice: "none"` with the same tools, with different tools, or with
/// tools omitted — while undeclared holds and resends keep raw tool pricing.
#[test]
fn same_none_effective_tools_share_prefix_declarations_and_raw_holds() {
    run(|| {
        let (mock, core, _dir) = core_for(caching_config(ChatBehavior::OkStreaming));
        with_account(&core);
        let key = armed(&core);
        let core = Arc::new(core);
        let tool_a = serde_json::json!({
            "type": "function",
                "name": "tool_alpha",
                "description": "First tool schema.",
                "parameters": {"type": "object", "properties": {"a": {"type": "string"}}}
        });
        let tool_b = serde_json::json!({
            "type": "function",
                "name": "tool_beta",
                "description": "Second, different tool schema.",
                "parameters": {"type": "object", "properties": {"b": {"type": "integer"}}}
        });

        let mut messages = vec![
            serde_json::json!({"role": "system", "content": "you are a coder"}),
            serde_json::json!({"role": "user", "content": long_prompt("one")}),
        ];
        // Turn 0: tool_a + tool_choice: "none" (undeclared anchor).
        complete(
            &core,
            &key,
            &completion_body(
                &messages.clone().into(),
                serde_json::json!({
                    "prompt_cache_key": "s",
                    "tools": [tool_a.clone()],
                    "tool_choice": "none",
                }),
            ),
        );
        // Turn 1: same tool_a + tool_choice: "none" -> declares Turn 0.
        messages.push(serde_json::json!({"role": "assistant", "content": "first reply"}));
        messages.push(serde_json::json!({"role": "user", "content": "second question"}));
        complete(
            &core,
            &key,
            &completion_body(
                &messages.clone().into(),
                serde_json::json!({
                    "prompt_cache_key": "s",
                    "tools": [tool_a.clone()],
                    "tool_choice": "none",
                }),
            ),
        );
        // Turn 2: different tool_b + tool_choice: "none" -> same effective tools (&[]), declares Turn 1.
        messages.push(serde_json::json!({"role": "assistant", "content": "second reply"}));
        messages.push(serde_json::json!({"role": "user", "content": "third question"}));
        complete(
            &core,
            &key,
            &completion_body(
                &messages.clone().into(),
                serde_json::json!({
                    "prompt_cache_key": "s",
                    "tools": [tool_b],
                    "tool_choice": "none",
                }),
            ),
        );
        // Turn 3: tools omitted -> same effective tools (&[]), declares Turn 2.
        messages.push(serde_json::json!({"role": "assistant", "content": "third reply"}));
        messages.push(serde_json::json!({"role": "user", "content": "fourth question"}));
        complete(
            &core,
            &key,
            &completion_body(
                &messages.clone().into(),
                serde_json::json!({"prompt_cache_key": "s"}),
            ),
        );
        // Turn 4: declared prefix refused (409) under tool_a + tool_choice: "none",
        // resends undeclared with raw tool_a hold intact.
        messages.push(serde_json::json!({"role": "assistant", "content": "fourth reply"}));
        messages.push(serde_json::json!({"role": "user", "content": "fifth question"}));
        mock.refuse_next_declared("cached_prefix_missing");
        complete(
            &core,
            &key,
            &completion_body(
                &messages.into(),
                serde_json::json!({
                    "prompt_cache_key": "s",
                    "tools": [tool_a],
                    "tool_choice": "none",
                }),
            ),
        );

        let bodies = mock.chat_bodies();
        let charges = mock.chat_charges();
        assert_eq!(bodies.len(), 6, "4 normal + 1 refused declared + 1 resend");
        let declares: Vec<bool> = bodies
            .iter()
            .map(|body| body.get("cached_prefix").is_some())
            .collect();
        assert_eq!(declares, [false, true, true, true, true, false]);
        assert_eq!(
            charges[0].expect("initial hold"),
            undeclared_hold(&bodies[0]),
            "initial undeclared none hold includes raw tools"
        );
        assert_eq!(
            charges[5].expect("resend hold"),
            undeclared_hold(&bodies[5]),
            "undeclared resend under tool_choice: none preserves raw tool hold"
        );
        for idx in [1, 2, 3, 4] {
            let held = charges[idx].expect("declared hold");
            assert!(held < undeclared_hold(&bodies[idx]));
        }
        assert_eq!(mock.declaration_mismatches(), 0, "every declaration exact");
        assert_eq!(mock.declared_refusals(), 1, "only the injected 409 refusal");
        assert_eq!(mock.hold_mismatches(), 0, "every hold the worst case");
    });
}

/// **A continuation anchors nothing**: its prompt ends within an answer, where
/// no later request's does. The request after it declares no prefix, and is
/// held at its worst case.
#[test]
fn a_continuation_anchors_nothing() {
    for continued in [false, true] {
        run(move || {
            let (mock, core, _dir) = core_for(caching_config(ChatBehavior::OkStreaming));
            with_account(&core);
            let key = armed(&core);
            let core = Arc::new(core);
            let cache = serde_json::json!({"prompt_cache_key": "s"});
            let mut messages = vec![
                serde_json::json!({"role": "system", "content": "you are a coder"}),
                serde_json::json!({"role": "user", "content": long_prompt("one")}),
            ];
            if continued {
                messages.push(serde_json::json!(
                    {"role": "assistant", "content": "partial reply", "status": "incomplete"}
                ));
            }
            let body = completion_body(&messages.clone().into(), cache.clone());
            let answer = complete(&core, &key, &body);
            let whole = answer_text(&answer);
            assert_eq!(whole.starts_with("partial reply"), continued, "{whole}");

            messages.truncate(2);
            messages.push(serde_json::json!({"role": "assistant", "content": whole}));
            messages.push(serde_json::json!({"role": "user", "content": "follow up"}));
            complete(&core, &key, &completion_body(&messages.into(), cache));
            let bodies = mock.chat_bodies();
            assert_eq!(bodies.len(), 2);
            assert!(bodies[0].get("cached_prefix").is_none());
            assert_eq!(bodies[1].get("cached_prefix").is_none(), continued);
            assert_eq!(mock.declaration_mismatches(), 0);
            assert_eq!(mock.declared_refusals(), 0);
            assert_eq!(mock.hold_mismatches(), 0);
        });
    }
}

/// **A declaration the engine refuses is sent once more, undeclared**, and
/// the caller sees only the answer: the refused exchange is in the Record,
/// its hold settled, and nothing is left spending.
#[test]
fn a_refused_proxy_declaration_is_sent_again_undeclared() {
    for stream in [false, true] {
        run(move || {
            let (mock, core, _dir) = core_for(caching_config(ChatBehavior::OkStreaming));
            with_account(&core);
            let key = armed(&core);
            let core = Arc::new(core);
            let cache = serde_json::json!({"prompt_cache_key": "s", "stream": stream});
            let mut messages =
                vec![serde_json::json!({"role": "user", "content": long_prompt("one")})];
            let (status, first) = core.runtime().block_on(exchange(
                &core,
                &post(
                    "/v1/responses",
                    &key,
                    &completion_body(&messages.clone().into(), cache.clone()),
                ),
            ));
            assert_eq!(status, 200, "{first}");
            messages.push(serde_json::json!({"role": "assistant", "content": "the moon"}));
            messages.push(serde_json::json!({"role": "user", "content": "and why twice?"}));
            mock.refuse_next_declared("cached_prefix_missing");
            let (status, answer) = core.runtime().block_on(exchange(
                &core,
                &post(
                    "/v1/responses",
                    &key,
                    &completion_body(&messages.into(), cache),
                ),
            ));
            assert_eq!(status, 200, "the caller sees the answer: {answer}");

            let bodies = mock.chat_bodies();
            assert_eq!(
                bodies.len(),
                3,
                "one request, then the refused one and its resend"
            );
            assert!(
                bodies[1].get("cached_prefix").is_some(),
                "the refused one declared"
            );
            assert!(
                bodies[2].get("cached_prefix").is_none(),
                "the resend does not"
            );
            assert_eq!(mock.declared_refusals(), 1);
            let keys = sent_keys(&mock);
            assert_eq!(keys[1], keys[2], "the resend keeps the lineage's key");
            let rows = completion_rows(&core);
            assert_eq!(rows.len(), 3, "the refused exchange is recorded");
            assert!(
                rows.iter().any(|r| r.response_status == Some(409)
                    && r.error
                        .as_deref()
                        .is_some_and(|e| e.contains("cached_prefix_missing"))),
                "{rows:?}"
            );
            let wallet = core
                .runtime()
                .block_on(core.wallet_lifecycle("eidola"))
                .expect("wallet");
            assert!(
                wallet.iter().all(|c| c.state != "spending"),
                "every hold settled: {wallet:?}"
            );
        });
    }
}

/// **The undeclared resend never converts account credit.** A wallet that
/// covers the declared hold but not the undeclared one, beside an account with
/// plenty of credit: the refused request is charged its fee, the resend cannot
/// be paid from what is held, and the caller is refused as unfunded — with no
/// issuance asked for and no undeclared request sent. Whoever can empty an
/// engine's cache must not choose when this client converts.
#[test]
fn the_proxys_undeclared_resend_never_converts() {
    for stream in [false, true] {
        run(move || {
            let cache = serde_json::json!({"prompt_cache_key": "s", "stream": stream});
            let first_body = completion_body(
                &serde_json::json!([{"role": "user", "content": long_prompt("one")}]),
                cache.clone(),
            );
            // The first request's hold, measured on a core of its own.
            let first_hold = {
                let (mock, core, _dir) =
                    core_for(caching_config(ChatBehavior::StreamingWithMetadataRefund));
                with_account(&core);
                let key = armed(&core);
                let core = Arc::new(core);
                let (status, _) = core
                    .runtime()
                    .block_on(exchange(&core, &post("/v1/responses", &key, &first_body)));
                assert_eq!(status, 200);
                mock.chat_charges()[0].expect("a hold")
            };
            let (mock, core, _dir) =
                core_for(caching_config(ChatBehavior::StreamingWithMetadataRefund));
            with_account(&core);
            core.runtime()
                .block_on(core.account_allocate("eidola", first_hold as i64))
                .expect("exactly the first request's hold");
            let key = armed(&core);
            let core = Arc::new(core);
            let (status, first) = core
                .runtime()
                .block_on(exchange(&core, &post("/v1/responses", &key, &first_body)));
            assert_eq!(status, 200, "{first}");
            let issuances = mock.issuance_requests();
            mock.refuse_next_declared("cached_prefix_missing");
            let second = completion_body(
                &serde_json::json!([
                    {"role": "user", "content": long_prompt("one")},
                    {"role": "assistant", "content": "the moon"},
                    {"role": "user", "content": "and why?"},
                ]),
                cache,
            );
            let (status, answer) = core
                .runtime()
                .block_on(exchange(&core, &post("/v1/responses", &key, &second)));
            assert_eq!(status, 402, "refused as unfunded: {answer}");
            let bodies = mock.chat_bodies();
            assert_eq!(bodies.len(), 2, "no undeclared request was sent");
            assert!(bodies[1].get("cached_prefix").is_some());
            assert_eq!(
                mock.issuance_requests(),
                issuances,
                "nothing was asked of the account"
            );
        });
    }
}

/// **A lineage's requests share one client while they share a key**, as a
/// conversation's do, and its client is kept for its next request; another
/// lineage's requests ride another.
#[test]
fn a_proxied_lineage_keeps_one_client_while_its_key_holds() {
    run(|| {
        let (_mock, core, _dir) = core_for(caching_config(ChatBehavior::OkBlocking));
        with_account(&core);
        let key = armed(&core);
        let core = Arc::new(core);
        let body = |cache: &str| {
            completion_body(
                &serde_json::json!([{"role": "user", "content": "hello"}]),
                serde_json::json!({"prompt_cache_key": cache}),
            )
        };
        complete(&core, &key, &body("a"));
        complete(&core, &key, &body("a"));
        complete(&core, &key, &body("b"));
        let pooled = core.test_pooled_clients();
        assert_eq!(pooled.len(), 2, "{pooled:?}");
        assert!(pooled.iter().all(|(kind, _, _)| kind == "proxy"));
        assert_ne!(pooled[0].2, pooled[1].2, "two lineages, two clients");
    });
}

/// **Revoking a key forgets its tool's lineages**, and withdrawing the
/// backend forgets every lineage of it.
#[test]
fn a_revoked_key_or_a_withdrawn_backend_forgets_its_lineages() {
    run(|| {
        let (_mock, core, _dir) = core_for(caching_config(ChatBehavior::OkBlocking));
        with_account(&core);
        let first = armed(&core);
        let first_id = first_key_id(&core);
        let (_, second) = second_key(&core);
        let core = Arc::new(core);
        let body = completion_body(
            &serde_json::json!([{"role": "user", "content": "hello"}]),
            serde_json::json!({"prompt_cache_key": "s"}),
        );
        complete(&core, &first, &body);
        complete(&core, &second, &body);
        assert_eq!(core.test_proxy_cache_lineages(), 2);
        core.runtime()
            .block_on(core.revoke_proxy_key(first_id))
            .expect("revoke");
        assert_eq!(core.test_proxy_cache_lineages(), 1);
        core.runtime()
            .block_on(core.set_proxy_backend_exposed("eidola".into(), false))
            .expect("withdraw");
        assert_eq!(core.test_proxy_cache_lineages(), 0);
    });
}

/// A mock whose model keeps its answers in the prompt, answering `scripts` and,
/// where `replays`, saying what each item was generated as.
fn scripted(scripts: Vec<chat_harness::items::Script>, replays: bool) -> MockConfig {
    MockConfig {
        declared_architecture: Some("MimoV26Flash"),
        items_script: Arc::new(std::sync::Mutex::new(scripts.into())),
        replays,
        ..caching_config(ChatBehavior::OkStreaming)
    }
}

/// Ask with `body` and answer the response object, as a stream ends with it
/// where `stream`.
fn respond(core: &Arc<AppCore>, key: &str, body: &str, stream: bool) -> serde_json::Value {
    if !stream {
        return complete(core, key, body);
    }
    let mut body: serde_json::Value = serde_json::from_str(body).unwrap();
    body["stream"] = true.into();
    let (status, events) = core.runtime().block_on(exchange(
        core,
        &post("/v1/responses", key, &body.to_string()),
    ));
    assert_eq!(status, 200, "{events}");
    assert!(is_whole(&events) || last_event(&events)["type"] == "response.incomplete");
    last_event(&events)["response"].clone()
}

/// **An answer a tool sends back is declared cached with the prompt before it**,
/// its items as they were generated: a tool keeps what it was given and adds its
/// result, and need not keep the reasoning's text. Nor does a later system
/// message, which the model is given as the user's, keep it from being known.
#[test]
fn an_answer_a_tool_sends_back_is_declared_cached() {
    for (replays, stream, later) in [
        (true, false, false),
        (true, true, false),
        (false, false, false),
        (true, false, true),
    ] {
        run(move || {
            let script = chat_harness::items::Script {
                items: vec![
                    serde_json::json!({"type": "reasoning", "content": "Hm.", "tokens": "BB"}),
                    serde_json::json!({"type": "message", "content": "Looking.",
                        "phase": "commentary", "tokens": "BBH"}),
                    serde_json::json!({"type": "function_call", "call_id": "c1", "name": "look",
                        "arguments": "{\"q\":  \"tides\"}", "tokens": "CD"}),
                ],
                output_tokens: 1_300,
                cut: false,
            };
            let mut config = scripted(vec![script], replays);
            if later {
                config.declared_architecture = Some("Qwen38Dense27B");
            }
            let (mock, core, _dir) = core_for(config);
            with_account(&core);
            let key = armed(&core);
            let core = Arc::new(core);
            let extra = serde_json::json!({
                "prompt_cache_key": "s",
                "include": ["reasoning.encrypted_content"],
                "tools": [{"type": "function", "name": "look",
                    "parameters": {"type": "object", "properties": {}}}],
            });
            let mut input =
                vec![serde_json::json!({"role": "user", "content": long_prompt("one")})];
            if later {
                input.push(serde_json::json!({"role": "developer", "content": "Be brief."}));
            }
            let prompt = input.len();
            let ask = |input: &[serde_json::Value]| {
                let body = completion_body(&input.to_vec().into(), extra.clone());
                respond(&core, &key, &body, stream)
            };
            let answer = ask(&input);
            let mut output = answer["output"].as_array().expect("output").clone();
            assert_eq!(output.len(), 3, "{answer}");
            let reasoning = output[0].as_object_mut().unwrap();
            assert!(reasoning.remove("content").is_some());
            assert!(reasoning["encrypted_content"].is_string());
            // As a tool that reads the arguments writes them again.
            assert_eq!(output[2]["arguments"], "{\"q\":  \"tides\"}");
            output[2]["arguments"] = "{\"q\":\"tides\"}".into();
            input.extend(output);
            input.push(serde_json::json!(
                {"type": "function_call_output", "call_id": "c1", "output": "high"}
            ));
            ask(&input);

            let bodies = mock.items_bodies();
            assert_eq!(bodies.len(), 2);
            let sent = bodies[1]["input"].as_array().unwrap();
            let sent = &sent[prompt - 1..];
            assert_eq!(sent[0]["role"], "user");
            let tokens: Vec<_> = sent[1..4].iter().map(|i| i["tokens"].as_str()).collect();
            let given = [Some("BB"), Some("BBH"), Some("CD")];
            assert_eq!(tokens, if replays { given } else { [None; 3] });
            assert_eq!(sent[1]["content"], "Hm.");
            assert_eq!(sent[2]["phase"], "commentary");
            assert_eq!(sent[3]["arguments"], "{\"q\":  \"tides\"}");
            let before = answer["usage"]["input_tokens"].as_u64().unwrap();
            let declared = bodies[1]["cached_prefix"]["cached_tokens"]
                .as_u64()
                .expect("a declaration");
            if replays {
                assert!(declared + 256 > before + 1_300, "{declared} of {before}");
            } else {
                assert!(declared <= before, "{declared} of {before}");
            }
            assert_eq!(mock.declaration_mismatches(), 0);
            assert_eq!(mock.declared_refusals(), 0);
            assert_eq!(mock.hold_mismatches(), 0);
        });
    }
}

/// **An item sent back `incomplete` is gone on with**: the answer's first item
/// is the whole of it, and a stream's deltas are what is new.
#[test]
fn an_incomplete_item_is_continued() {
    for stream in [false, true] {
        run(move || {
            let say = |text: &str, cut| chat_harness::items::Script {
                items: vec![serde_json::json!({"type": "message", "content": text})],
                output_tokens: 3,
                cut,
            };
            let scripts = vec![say("The moon ", true), say("pulls.", false)];
            let (mock, core, _dir) = core_for(scripted(scripts, false));
            with_account(&core);
            let key = armed(&core);
            let core = Arc::new(core);
            let mut input = vec![serde_json::json!({"role": "user", "content": "Why tides?"})];
            let none = serde_json::json!({});
            let body = completion_body(&input.clone().into(), none.clone());
            let cut = respond(&core, &key, &body, stream);
            assert_eq!(cut["status"], "incomplete", "{cut}");
            input.extend(cut["output"].as_array().unwrap().clone());
            let body = completion_body(&input.into(), none);
            let whole = respond(&core, &key, &body, stream);
            assert_eq!(whole["status"], "completed");
            assert_eq!(answer_text(&whole), "The moon pulls.");
            let bodies = mock.items_bodies();
            assert_eq!(bodies[1]["input"][1]["status"], "incomplete");
            assert_eq!(bodies[1]["input"][1]["content"], "The moon ");
        });
    }
}

/// **An answer that failed says why, whatever then stopped its stream**, to the
/// caller and in the Record, and its hold settles.
#[test]
fn an_answer_from_other_weights_says_so_however_its_stream_ends() {
    for end in [StreamEnd::Done, StreamEnd::Eof, StreamEnd::Abort] {
        for stream in [false, true] {
            run(move || {
                let (_mock, core, _dir) = core_for(MockConfig {
                    chat: ChatBehavior::StreamingMetadataThen(end),
                    answers_as: Some(
                        "sha256:ffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff",
                    ),
                    ..Default::default()
                });
                with_account(&core);
                let key = armed(&core);
                let core = Arc::new(core);
                let body = completion_body(
                    &serde_json::json!("hi"),
                    serde_json::json!({ "stream": stream }),
                );
                let (_, answer) = core
                    .runtime()
                    .block_on(exchange(&core, &post("/v1/responses", &key, &body)));
                assert!(
                    answer.contains("another model"),
                    "{end:?}, {stream}: {answer}"
                );
                assert_eq!(spending(&core), 0);
            });
        }
    }
}

/// **What an answer left is declared as soon as its caller has its end**: a
/// tool sends its next request at once, while the gateway's stream may still be
/// being read and its hold settled.
#[test]
fn a_request_sent_at_an_answers_end_declares_it() {
    run_with_short_deadlines(|| {
        eidola_app_core::proxy::route::set_gateway_stream_idle_for_test(20_000);
        let hold = chat_harness::StreamHold::default();
        let (mock, core, _dir) = core_for(MockConfig {
            stream_hold: hold.clone(),
            ..caching_config(ChatBehavior::StreamingDoneThenHeld)
        });
        with_account(&core);
        let key = armed(&core);
        let core = Arc::new(core);
        let mut input = vec![serde_json::json!({"role": "user", "content": long_prompt("one")})];
        let extra = serde_json::json!({"prompt_cache_key": "s", "stream": true});
        let request = |input: &[serde_json::Value]| {
            let body = completion_body(&input.to_vec().into(), extra.clone());
            post("/v1/responses", &key, &body)
        };
        core.runtime().block_on(async {
            let end = "event: response.completed";
            let first = read_until(&core, &request(&input), end).await;
            input.push(serde_json::json!({"role": "user", "content": "and the poles?"}));
            let second = read_until(&core, &request(&input), end).await;
            // The mock holds no prefix before its answer's body has ended, and
            // refuses the declaration; what matters is that one was made.
            assert!(mock.chat_bodies()[1].get("cached_prefix").is_some());
            assert_eq!(hold.waiting(), 2, "neither stream has ended");
            hold.release();
            first.serving.await.unwrap();
            second.serving.await.unwrap();
        });
    });
}

/// The hold a request that declares nothing takes for `body` at the harness's
/// rates (one credit a prompt and a completion token): the fee, the chargeable
/// prompt, the ceiling.
fn undeclared_hold(body: &serde_json::Value) -> u128 {
    let prompt = chat_harness::items::prompt_tokens_of(body);
    chat_harness::REQUEST_FEE
        + u128::from(prompt)
        + u128::from(body["max_completion_tokens"].as_u64().expect("ceiling"))
}

/// [`undeclared_hold`] of a request for items, had it sent no tools.
fn hold_without_tools(body: &serde_json::Value) -> u128 {
    let input: Vec<eidola_common::items::Item> =
        serde_json::from_value(body["input"].clone()).expect("items");
    chat_harness::REQUEST_FEE
        + u128::from(eidola_common::items::prompt_tokens(&input, None))
        + u128::from(body["max_output_tokens"].as_u64().expect("ceiling"))
}

/// REGRESSION: **a lineage withdrawn while its request was in flight is not
/// claimed again by that request.**
///
/// A request is authenticated, and only then resolved, its body read and the
/// catalog fetched. The store's epoch was read at the end of that, so a
/// withdrawal in between — the key's automatic caching turned off, or the key
/// revoked — forgot the lineage and moved the epoch *before* the request read
/// it: its claim then succeeded and kept a reusable key the reader had just
/// taken away. The epoch is now read before the key's row, so the withdrawal
/// is seen as a moved epoch. The resolve window stages the interleaving.
#[test]
fn a_lineage_withdrawn_mid_request_is_not_claimed_again() {
    for revoke in [false, true] {
        run(move || {
            let (mock, core, _dir) = core_for(caching_config(ChatBehavior::OkBlocking));
            with_account(&core);
            let key = armed(&core);
            let id = first_key_id(&core);
            let core = Arc::new(core);
            let runtime = core.runtime();
            assert!(
                runtime
                    .block_on(core.set_proxy_key_auto_prompt_cache(id.clone(), true))
                    .expect("set")
            );
            // Automatic caching keys a request that names none; a revoked
            // key's tool loses even the lineages it named.
            let extra = if revoke {
                serde_json::json!({"prompt_cache_key": "s"})
            } else {
                serde_json::json!({})
            };
            let body = completion_body(
                &serde_json::json!([{"role": "user", "content": "hello"}]),
                extra,
            );

            let mut window =
                core.test_open_window(eidola_app_core::test_seams::Window::ProxyResolve);
            let asking = {
                let core = Arc::clone(&core);
                let request = post("/v1/responses", &key, &body);
                runtime.spawn(async move { exchange(&core, &request).await })
            };
            let (status, answer) = runtime.block_on(async {
                let resume = window.recv().await.expect("the request reaches the window");
                if revoke {
                    assert!(core.revoke_proxy_key(id.clone()).await.expect("revoke"));
                } else {
                    core.set_proxy_key_auto_prompt_cache(id.clone(), false)
                        .await
                        .expect("unset");
                }
                let _ = resume.send(());
                asking.await.expect("the request finishes")
            });

            assert_eq!(status, 200, "{answer}");
            assert_eq!(
                core.test_proxy_cache_lineages(),
                0,
                "the withdrawn lineage is not kept by the request already admitted (revoke: {revoke})"
            );
            assert!(
                sent_keys(&mock)[0].is_some(),
                "sent once, under a key used once"
            );
        });
    }
}

/// REGRESSION: **a keyed request whose send failed is not recorded against
/// the catalog's connection**, which may not be the one the completion went
/// down: a send that failed names no connection.
#[test]
fn a_keyed_send_that_failed_names_no_catalog_connection() {
    for streaming in [false, true] {
        run(move || {
            let (_mock, core, _dir) = core_for(caching_config(ChatBehavior::DropBeforeResponse));
            with_account(&core);
            let key = armed(&core);
            let core = Arc::new(core);
            let runtime = core.runtime();
            let body = completion_body(
                &serde_json::json!([{"role": "user", "content": "hi"}]),
                serde_json::json!({"prompt_cache_key": "s", "stream": streaming}),
            );
            let (status, answer) =
                runtime.block_on(exchange(&core, &post("/v1/responses", &key, &body)));
            assert_ne!(status, 200, "the send failed: {answer}");
            let row = runtime
                .block_on(core.list_requests(20, 0))
                .expect("record")
                .into_iter()
                .find(|r| is_ask(&r.path))
                .expect("a failed send is still recorded");
            assert!(row.error.is_some());
            let detail = runtime
                .block_on(core.request_detail(row.id))
                .expect("detail")
                .expect("a recorded row");
            assert_eq!(
                detail.attestation_hash, None,
                "the catalog's connection is not evidence of the failed send's (streaming: {streaming})"
            );
        });
    }
}

/// REGRESSION: **a keyed request writes no plain connection row.** A
/// `connection` row is an attested connection's, so one with no attestation
/// would be a durable statement that the enclave request went over a
/// transport nothing verified. The request row names the route it took, and
/// here (the plain test client, which attests nothing) no connection.
#[test]
fn a_keyed_request_writes_no_plain_connection() {
    for streaming in [false, true] {
        run(move || {
            let (_mock, core, _dir) = core_for(caching_config(ChatBehavior::OkBlocking));
            with_account(&core);
            let key = armed(&core);
            let core = Arc::new(core);
            let runtime = core.runtime();
            let body = completion_body(
                &serde_json::json!([{"role": "user", "content": "hi"}]),
                serde_json::json!({"prompt_cache_key": "s", "stream": streaming}),
            );
            let (status, answer) =
                runtime.block_on(exchange(&core, &post("/v1/responses", &key, &body)));
            assert_eq!(status, 200, "{answer}");
            let row = runtime
                .block_on(core.list_requests(20, 0))
                .expect("record")
                .into_iter()
                .find(|r| is_ask(&r.path))
                .expect("the exchange is recorded");
            let detail = runtime
                .block_on(core.request_detail(row.id))
                .expect("detail")
                .expect("a recorded row");
            assert_eq!(
                detail.attestation_hash, None,
                "no unverified connection is claimed for it (streaming: {streaming})"
            );
            assert_eq!(
                detail.transport.as_deref(),
                Some("clearnet"),
                "it names the route it took (streaming: {streaming})"
            );
            assert_eq!(
                runtime
                    .block_on(core.test_unattested_connections())
                    .expect("count"),
                0,
                "and none was written (streaming: {streaming})"
            );
        });
    }
}

/// REGRESSION: **a keyed request names the weights its key is bound to.**
///
/// The key is bound to the weights the catalog named, but the request was sent
/// under the bare tag, which the gateway resolves again: a release moving the
/// tag between the catalog read and the completion would have sent the key,
/// and any declaration of what those weights cached, to other weights. The
/// request is pinned to the catalog's hash, as a turn's is; the tool still
/// reads the model it asked for.
#[test]
fn a_keyed_request_is_pinned_to_the_catalogs_weights() {
    run(|| {
        let config = caching_config(ChatBehavior::OkBlocking);
        let sha = "a".repeat(64);
        *config.published_sha256.lock().unwrap() = Some(sha.clone());
        let (mock, core, _dir) = core_for(config);
        with_account(&core);
        let key = armed(&core);
        let core = Arc::new(core);
        let answer = complete(
            &core,
            &key,
            &completion_body(
                &serde_json::json!([{"role": "user", "content": "hello"}]),
                serde_json::json!({"prompt_cache_key": "s"}),
            ),
        );
        let sent = mock.chat_bodies();
        assert_eq!(sent.len(), 1);
        assert_eq!(
            sent[0]["model"].as_str(),
            Some(format!("{MODEL}@sha256:{sha}").as_str()),
            "{:?}",
            sent[0]["model"]
        );
        assert!(
            !answer["model"]
                .as_str()
                .unwrap_or_default()
                .contains("sha256:"),
            "the tool reads its own model name: {}",
            answer["model"]
        );
    });
}

/// **An unkeyed request names the weights it was judged and priced by.** The
/// route checks a request against the catalog row it read (its prompt rules,
/// its price); the bare tag would be resolved again at the gateway, so a
/// release moving the tag in between would have a request funded for weights
/// that may refuse it.
#[test]
fn an_unkeyed_request_is_pinned_to_the_catalogs_weights() {
    run(|| {
        let config = MockConfig {
            chat: ChatBehavior::OkBlocking,
            ..Default::default()
        };
        let sha = "b".repeat(64);
        *config.published_sha256.lock().unwrap() = Some(sha.clone());
        let (mock, core, _dir) = core_for(config);
        with_account(&core);
        let key = armed(&core);
        let core = Arc::new(core);
        let runtime = core.runtime();
        for stream in [false, true] {
            let body = completion_body(
                &serde_json::json!([{"role": "user", "content": "hello"}]),
                serde_json::json!({"stream": stream}),
            );
            let (status, answer) =
                runtime.block_on(exchange(&core, &post("/v1/responses", &key, &body)));
            assert_eq!(status, 200, "{answer}");
            if !stream {
                let answer: serde_json::Value = serde_json::from_str(&answer).unwrap();
                assert_eq!(answer["model"].as_str(), Some(MODEL), "{answer}");
            }
        }
        let sent = mock.chat_bodies();
        assert_eq!(sent.len(), 2);
        for body in sent {
            assert_eq!(
                body["model"].as_str(),
                Some(format!("{MODEL}@sha256:{sha}").as_str()),
                "{body}"
            );
        }
    });
}

/// **A second Eidola gateway is exposed, routed and paid as its own.** Only
/// the added gateway is ticked: its models are listed by the names the
/// registry spells them (`<model>@<id>`), a completion naming one goes to its
/// gateway alone and is paid from its wallet, under its account, and the
/// seeded `eidola` row — not exposed — is refused by name and sent nothing.
#[test]
fn a_second_gateway_is_exposed_routed_and_paid_as_its_own() {
    run(|| {
        let (mock_a, core, _dir) = core_for(MockConfig {
            chat: ChatBehavior::OkBlocking,
            ..Default::default()
        });
        let mock_b = core.runtime().block_on(chat_harness::start(MockConfig {
            chat: ChatBehavior::OkBlocking,
            ..Default::default()
        }));
        chat_harness::add_gateway(&core, "gateway-2", &mock_b.base_url);
        core.runtime()
            .block_on(core.set_account_credentials(
                "gateway-2",
                "00000000-0000-0000-0000-000000000002".into(),
                "mock-secret".into(),
            ))
            .expect("the gateway's account");
        let key = core.runtime().block_on(async {
            core.set_proxy_backend_exposed("gateway-2".to_string(), true)
                .await
                .expect("expose the gateway");
            core.create_proxy_key("a tool".to_string())
                .await
                .expect("mint")
                .key
        });
        let core = Arc::new(core);
        let runtime = core.runtime();

        let (status, body) = runtime.block_on(exchange(&core, &get("/v1/models", Some(&key))));
        assert_eq!(status, 200, "{body}");
        let ids: Vec<String> = serde_json::from_str::<serde_json::Value>(&body).unwrap()["data"]
            .as_array()
            .unwrap()
            .iter()
            .map(|m| m["id"].as_str().unwrap().to_string())
            .collect();
        assert!(ids.contains(&format!("{MODEL}@gateway-2")), "{ids:?}");
        assert!(
            !ids.contains(&MODEL.to_string()),
            "the seeded row is not exposed"
        );

        let ask = |model: &str| {
            runtime.block_on(exchange(
                &core,
                &post(
                    "/v1/responses",
                    &key,
                    &format!(
                        r#"{{"model":"{model}","input":[{{"role":"user","content":"hello"}}]}}"#
                    ),
                ),
            ))
        };
        let (status, body) = ask(&format!("{MODEL}@gateway-2"));
        assert_eq!(status, 200, "{body}");
        let answer: serde_json::Value = serde_json::from_str(&body).unwrap();
        assert_eq!(answer["model"], format!("{MODEL}@gateway-2"));
        assert!(mock_b.chat_hits() >= 1);
        assert_eq!(mock_b.issuance_debits(), 1, "paid by an issuance there");
        assert_eq!((mock_a.chat_hits(), mock_a.issuance_debits()), (0, 0));
        let theirs = runtime
            .block_on(core.wallet_lifecycle("gateway-2"))
            .unwrap();
        assert!(theirs.iter().any(|c| c.state == "spent"), "{theirs:?}");
        assert!(
            runtime
                .block_on(core.wallet_lifecycle("eidola"))
                .unwrap()
                .is_empty(),
            "the seeded row's wallet was touched"
        );
        let completion = runtime
            .block_on(core.list_requests(20, 0))
            .unwrap()
            .into_iter()
            .find(|r| is_ask(&r.path))
            .expect("recorded");
        assert_eq!(
            runtime
                .block_on(core.request_detail(completion.id))
                .unwrap()
                .unwrap()
                .backend_id
                .as_deref(),
            Some("gateway-2")
        );

        let (status, body) = ask(MODEL);
        assert_eq!(status, 404, "the unexposed seeded row answered: {body}");
        assert_eq!((mock_a.chat_hits(), mock_a.issuance_debits()), (0, 0));
    });
}

// ---------------------------------------------------------------------------
// A direct engine through the proxy
// ---------------------------------------------------------------------------

/// **A tool reaches a direct engine through the proxy as the app's turns do**:
/// the node is sent its token and weights header and a body its own parser
/// accepts, nothing is billed, and the tool is answered in its own API's
/// shape.
#[test]
fn a_tool_reaches_a_direct_engine_through_the_proxy() {
    use chat_harness::engine::{self as fake_engine, NodeConfig, NodeReply};
    run(|| {
        let (node, core, _dir) = fake_engine::core_with_engine(
            NodeConfig {
                script: vec![NodeReply::text("hello from the node")],
                ..NodeConfig::default()
            },
            fake_engine::engine_catalog(None, None),
        );
        let key = core.runtime().block_on(async {
            core.set_proxy_backend_exposed(fake_engine::ENGINE_ID.to_string(), true)
                .await
                .expect("expose");
            core.create_proxy_key("a tool".to_string())
                .await
                .expect("mint")
                .key
        });
        let core = Arc::new(core);
        let model = fake_engine::engine_model();
        let ask = |stream: bool| {
            core.runtime().block_on(exchange(
                &core,
                &post(
                    "/v1/responses",
                    &key,
                    &format!(
                        r#"{{"model":"{model}","stream":{stream},"input":[{{"role":"user","content":"hello"}}]}}"#
                    ),
                ),
            ))
        };
        let (status, body) = ask(false);
        assert_eq!(status, 200, "{body}");
        let answer: serde_json::Value = serde_json::from_str(&body).expect("json");
        assert_eq!(answer_text(&answer), "hello from the node");
        let (status, body) = ask(true);
        assert_eq!(status, 200, "{body}");
        assert!(is_whole(&body), "{body}");
        let answer = last_event(&body)["response"].clone();
        assert_eq!(answer_text(&answer), "hello from the node");
        assert!(
            node.refused_bodies().is_empty(),
            "{:?}",
            node.refused_bodies()
        );
        for chat in node.asked() {
            assert_eq!(
                chat.authorization.as_deref(),
                Some(format!("Bearer {}", fake_engine::FAKE_TOKEN).as_str())
            );
            assert_eq!(chat.weights.as_deref(), Some(fake_engine::FAKE_WEIGHTS));
            assert_eq!(chat.json()["model"], fake_engine::FAKE_WEIGHTS);
        }
        assert_eq!(node.asked().len(), 2);
        // The Record keeps the token as it was sent.
        for row in completion_rows(&core) {
            let detail = core
                .runtime()
                .block_on(core.request_detail(row.id.clone()))
                .unwrap()
                .unwrap();
            assert!(
                format!("{detail:?}").contains(fake_engine::FAKE_TOKEN),
                "the token is recorded"
            );
        }
    });
}

/// **A tool reaches no disabled direct engine**: through the proxy's plain
/// route and its keyed one alike, the request is refused before a connection
/// to the node is opened.
#[test]
fn a_tool_reaches_no_disabled_direct_engine() {
    use chat_harness::engine::{self as fake_engine, NodeConfig};
    run(|| {
        for (cache, ask_key) in [
            (None, ""),
            (
                Some(eidola_app_core::direct_engine::EnginePromptCache {
                    idle_ttl_secs: 900,
                    max_age_secs: 7_200,
                }),
                r#","prompt_cache_key":"session-1""#,
            ),
        ] {
            let (node, core, _dir) = fake_engine::core_with_engine(
                NodeConfig::default(),
                fake_engine::engine_catalog(cache, None),
            );
            let key = core.runtime().block_on(async {
                core.set_proxy_backend_exposed(fake_engine::ENGINE_ID.to_string(), true)
                    .await
                    .expect("expose");
                core.set_backend_enabled(fake_engine::ENGINE_ID.to_string(), false)
                    .await
                    .expect("disable");
                core.create_proxy_key("a tool".to_string())
                    .await
                    .expect("mint")
                    .key
            });
            let core = Arc::new(core);
            let model = fake_engine::engine_model();
            for stream in [false, true] {
                let (status, body) = core.runtime().block_on(exchange(
                    &core,
                    &post(
                        "/v1/responses",
                        &key,
                        &format!(
                            r#"{{"model":"{model}","stream":{stream}{ask_key},"input":[{{"role":"user","content":"hello"}}]}}"#
                        ),
                    ),
                ));
                assert_ne!(status, 200, "{body}");
            }
            assert_eq!(node.connections(), 0, "nothing reached the node");
        }
    });
}

/// **A tool's request to a direct engine whose pin declares a prefix cache is
/// keyed as a gateway request is**: by the proxy's own lineage, under a key of
/// Eidola's own (the caller's `prompt_cache_key` never travels), one key for
/// one lineage's requests, and nothing declared.
#[test]
fn a_tool_naming_a_cache_key_is_keyed_at_a_direct_engine() {
    use chat_harness::engine::{self as fake_engine, NodeConfig};
    run(|| {
        let (node, core, _dir) = fake_engine::core_with_engine(
            NodeConfig::default(),
            fake_engine::engine_catalog(
                Some(eidola_app_core::direct_engine::EnginePromptCache {
                    idle_ttl_secs: 900,
                    max_age_secs: 7_200,
                }),
                None,
            ),
        );
        let key = core.runtime().block_on(async {
            core.set_proxy_backend_exposed(fake_engine::ENGINE_ID.to_string(), true)
                .await
                .expect("expose");
            core.create_proxy_key("a tool".to_string())
                .await
                .expect("mint")
                .key
        });
        let core = Arc::new(core);
        let model = fake_engine::engine_model();
        for _ in 0..2 {
            let (status, body) = core.runtime().block_on(exchange(
                &core,
                &post(
                    "/v1/responses",
                    &key,
                    &format!(
                        r#"{{"model":"{model}","prompt_cache_key":"session-1","input":[{{"role":"user","content":"hello"}}]}}"#
                    ),
                ),
            ));
            assert_eq!(status, 200, "{body}");
        }
        let keys: Vec<String> = node
            .asked()
            .iter()
            .map(|c| {
                c.json()["cache_key"]
                    .as_str()
                    .unwrap_or_default()
                    .to_string()
            })
            .collect();
        assert_eq!(keys.len(), 2);
        assert!(eidola_common::engine_protocol::is_cache_key_text(&keys[0]));
        assert_eq!(keys[0], keys[1], "one lineage, one key");
        for chat in node.asked() {
            let body = chat.json();
            assert!(body.get("cached_prefix").is_none());
            assert!(!String::from_utf8_lossy(&chat.body).contains("session-1"));
        }
        assert!(
            node.refused_bodies().is_empty(),
            "{:?}",
            node.refused_bodies()
        );
    });
}

/// **A proxied request to a node that keeps padding without progress is
/// ended by the whole-exchange bound**, keyed or not, blocking or streamed: the
/// proxy's engine request is prepared by the route that prepares every other
/// engine request, its bound included.
#[test]
fn a_proxied_request_to_a_padding_node_is_ended_by_the_request_bound() {
    use chat_harness::engine::{self as fake_engine, NodeConfig, NodeReply};
    run(|| {
        for keyed in [false, true] {
            for stream in [false, true] {
                let (_node, core, _dir) = fake_engine::core_with_engine(
                    NodeConfig {
                        script: vec![NodeReply::PadForever],
                        ..NodeConfig::default()
                    },
                    fake_engine::engine_catalog(
                        Some(eidola_app_core::direct_engine::EnginePromptCache {
                            idle_ttl_secs: 900,
                            max_age_secs: 7_200,
                        }),
                        None,
                    ),
                );
                core.test_set_engine_liveness(fake_engine::short_liveness(
                    std::time::Duration::from_millis(800),
                ));
                let key = core.runtime().block_on(async {
                    core.set_proxy_backend_exposed(fake_engine::ENGINE_ID.to_string(), true)
                        .await
                        .expect("expose");
                    core.create_proxy_key("a tool".to_string())
                        .await
                        .expect("mint")
                        .key
                });
                let core = Arc::new(core);
                let model = fake_engine::engine_model();
                let cache = if keyed {
                    r#","prompt_cache_key":"s""#
                } else {
                    ""
                };
                let started = std::time::Instant::now();
                let (status, body) = core.runtime().block_on(exchange(
                    &core,
                    &post(
                        "/v1/responses",
                        &key,
                        &format!(
                            r#"{{"model":"{model}","stream":{stream}{cache},"input":[{{"role":"user","content":"hello"}}]}}"#
                        ),
                    ),
                ));
                assert!(
                    started.elapsed() < std::time::Duration::from_secs(10),
                    "keyed={keyed} stream={stream}: ended by the bound after {:?}",
                    started.elapsed()
                );
                assert!(
                    status >= 400 || !body.contains("[DONE]"),
                    "keyed={keyed} stream={stream}: never a whole answer: {status} {body}"
                );
            }
        }
    });
}

/// **A completion goes to the backend it was authorized to use, whatever its
/// id names by the time the route is opened**: the address and the key are the
/// authorized row's, whether the reader has since edited that backend or put
/// another in its place, and the new address is asked nothing.
#[test]
fn a_backend_replaced_after_a_completion_was_authorized_is_never_sent_it() {
    run(|| {
        for replaced in [false, true] {
            let (authorized, core, _dir) = core_for(MockConfig {
                chat: ChatBehavior::OkBlocking,
                ..Default::default()
            });
            let other = core
                .runtime()
                .block_on(chat_harness::start(MockConfig::default()));
            let external = |url: &str, key: &str| eidola_app_core::NewBackend {
                id: "acme".into(),
                kind: eidola_app_core::BackendKind::OpenAi,
                display_name: "Acme".into(),
                base_url: Some(url.into()),
                api_key: Some(key.into()),
                model_overrides: None,
            };
            let key = core.runtime().block_on(async {
                core.add_backend(external(&authorized.base_url, "sk-authorized"))
                    .await
                    .expect("add");
                core.set_proxy_backend_exposed("acme".to_string(), true)
                    .await
                    .expect("expose");
                core.create_proxy_key("a tool".to_string())
                    .await
                    .expect("mint")
                    .key
            });
            let core = Arc::new(core);
            let runtime = core.runtime();
            let mut window =
                core.test_open_window(eidola_app_core::test_seams::Window::ProxyAuthorized);
            let asking = {
                let core = Arc::clone(&core);
                let request = post(
                    "/v1/responses",
                    &key,
                    r#"{"model":"m@acme","input":[{"role":"user","content":"hi"}]}"#,
                );
                runtime.spawn(async move { exchange(&core, &request).await })
            };
            let (status, body) = runtime.block_on(async {
                let resume = window.recv().await.expect("the request is authorized");
                if replaced {
                    core.remove_backend("acme".to_string())
                        .await
                        .expect("remove");
                    core.add_backend(external(&other.base_url, "sk-other"))
                        .await
                        .expect("re-add under the same id");
                } else {
                    core.update_backend(
                        "acme".to_string(),
                        eidola_app_core::BackendUpdate {
                            base_url: Some(Some(other.base_url.clone())),
                            api_key: Some(Some("sk-other".into())),
                            ..Default::default()
                        },
                    )
                    .await
                    .expect("edit");
                }
                let _ = resume.send(());
                asking.await.expect("the request finishes")
            });

            assert_eq!(status, 200, "replaced={replaced}: {body}");
            assert_eq!(authorized.chat_hits(), 1, "replaced={replaced}");
            assert_eq!(other.chat_hits(), 0, "replaced={replaced}");
            let sent = runtime
                .block_on(core.list_requests(20, 0))
                .expect("record")
                .into_iter()
                .find(|r| is_ask(&r.path))
                .expect("the completion's row");
            let headers = runtime
                .block_on(core.request_detail(sent.id))
                .expect("read")
                .expect("the row")
                .request_headers
                .unwrap_or_default();
            assert!(
                headers.contains("Bearer sk-authorized") && !headers.contains("sk-other"),
                "replaced={replaced}: {headers}"
            );
        }
    });
}

/// **A direct engine's token travels only with the configuration it was read
/// with.** A listing authorized against one engine, whose id is removed and
/// re-added at another address with another token before its scan, asks the
/// engine it authorized with that engine's token: the replacement's token
/// never reaches the first address, and the replacement is not asked. The
/// same for a completion authorized against the first engine.
#[test]
fn an_engine_id_replaced_mid_request_never_pairs_one_token_with_anothers_address() {
    use chat_harness::engine::{self as fake_engine, NodeConfig};
    run(|| {
        for completion in [false, true] {
            let (first, core, _dir) = fake_engine::core_with_engine(
                NodeConfig::default(),
                fake_engine::engine_catalog(None, None),
            );
            let second = core.runtime().block_on(fake_engine::start(NodeConfig {
                token: "the-replacements-token-0123456789".into(),
                ..NodeConfig::default()
            }));
            let key = core.runtime().block_on(async {
                core.set_proxy_backend_exposed(fake_engine::ENGINE_ID.to_string(), true)
                    .await
                    .expect("expose");
                core.create_proxy_key("a tool".to_string())
                    .await
                    .expect("mint")
                    .key
            });
            let core = Arc::new(core);
            let runtime = core.runtime();
            let mut window =
                core.test_open_window(eidola_app_core::test_seams::Window::ProxyAuthorized);
            let model = fake_engine::engine_model();
            let asking = {
                let core = Arc::clone(&core);
                let request = if completion {
                    post(
                        "/v1/responses",
                        &key,
                        &format!(
                            r#"{{"model":"{model}","input":[{{"role":"user","content":"hi"}}]}}"#
                        ),
                    )
                } else {
                    get("/v1/models", Some(&key))
                };
                runtime.spawn(async move { exchange(&core, &request).await })
            };
            runtime.block_on(async {
                let resume = window.recv().await.expect("the request reaches its window");
                core.remove_backend(fake_engine::ENGINE_ID.to_string())
                    .await
                    .expect("remove");
                core.add_engine_backend(eidola_app_core::NewEngineBackend {
                    id: fake_engine::ENGINE_ID.to_string(),
                    display_name: String::new(),
                    base_url: second.base_url.clone(),
                })
                .await
                .expect("re-add under the same id");
                core.set_engine_token(
                    fake_engine::ENGINE_ID,
                    "the-replacements-token-0123456789".into(),
                )
                .await
                .expect("set the replacement's token");
                let _ = resume.send(());
                asking.await.expect("the request finishes")
            });
            for request in first.received() {
                assert_eq!(
                    request.authorization.as_deref(),
                    Some(format!("Bearer {}", fake_engine::FAKE_TOKEN).as_str()),
                    "completion={completion}: the first address sees only its own token"
                );
            }
            assert!(
                second.received().is_empty(),
                "completion={completion}: the replacement was never asked"
            );
        }
    });
}

/// **A direct engine's refusal reaches a tool as what it is**, keyed or not,
/// blocking or streamed: a refusal only a person can lift is a `428` naming
/// it, one that passes a `5xx` a client may retry, and a stream that fails
/// after its head went out ends with an error event, never as a whole
/// answer. Nothing of the engine (its token, address or weights) is said.
#[test]
fn a_direct_engines_refusals_reach_a_tool_as_what_they_are() {
    use chat_harness::engine::{self as fake_engine, NodeConfig, NodeReply};
    // (reply, clear the token, blocking status, code)
    let cases: Vec<(NodeReply, bool, u16, &str)> = vec![
        (
            NodeReply::Refuse(401, "authentication_error"),
            false,
            428,
            "engine_misconfigured",
        ),
        (
            NodeReply::Refuse(412, "weights_hash_mismatch"),
            false,
            428,
            "engine_misconfigured",
        ),
        (
            NodeReply::Refuse(503, "overloaded"),
            false,
            503,
            "engine_overloaded",
        ),
        (NodeReply::text("unused"), true, 428, "engine_token_missing"),
        (
            NodeReply::ErrorEvent("internal_error"),
            false,
            502,
            "engine_failed",
        ),
        (NodeReply::PadForever, false, 504, "engine_unresponsive"),
    ];
    run(move || {
        for (reply, clear_token, blocking_status, code) in cases {
            for keyed in [false, true] {
                for stream in [false, true] {
                    let (node, core, _dir) = fake_engine::core_with_engine(
                        NodeConfig {
                            script: vec![reply.clone()],
                            ..NodeConfig::default()
                        },
                        fake_engine::engine_catalog(
                            Some(eidola_app_core::direct_engine::EnginePromptCache {
                                idle_ttl_secs: 900,
                                max_age_secs: 7_200,
                            }),
                            None,
                        ),
                    );
                    // Only a node that pads forever is ended by the whole-exchange
                    // bound. Every other reply is answered well inside it, so a
                    // slow attested connect on a loaded machine cannot turn its
                    // refusal into a timeout; the padding node's head arrives
                    // inside it too, as its streamed case reads `200`.
                    let bound = if matches!(reply, NodeReply::PadForever) {
                        std::time::Duration::from_secs(3)
                    } else {
                        std::time::Duration::from_secs(20)
                    };
                    core.test_set_engine_liveness(fake_engine::short_liveness(bound));
                    let key = core.runtime().block_on(async {
                        core.set_proxy_backend_exposed(fake_engine::ENGINE_ID.to_string(), true)
                            .await
                            .expect("expose");
                        if clear_token {
                            core.clear_engine_token(fake_engine::ENGINE_ID)
                                .await
                                .expect("clear");
                        }
                        core.create_proxy_key("a tool".to_string())
                            .await
                            .expect("mint")
                            .key
                    });
                    let core = Arc::new(core);
                    let model = fake_engine::engine_model();
                    let cache = if keyed {
                        r#","prompt_cache_key":"s""#
                    } else {
                        ""
                    };
                    let (status, body) = core.runtime().block_on(exchange(
                        &core,
                        &post(
                            "/v1/responses",
                            &key,
                            &format!(
                                r#"{{"model":"{model}","stream":{stream}{cache},"input":[{{"role":"user","content":"hello"}}]}}"#
                            ),
                        ),
                    ));
                    let at = format!("{reply:?} keyed={keyed} stream={stream}: {status} {body}");
                    // A refusal before any stream has a status of its own; a
                    // failure after the head went out is an error event in
                    // the `200` stream, never a `[DONE]`.
                    let after_head =
                        stream && matches!(reply, NodeReply::ErrorEvent(_) | NodeReply::PadForever);
                    if after_head {
                        assert_eq!(status, 200, "{at}");
                        assert!(!body.contains("[DONE]"), "{at}");
                    } else {
                        assert_eq!(status, blocking_status, "{at}");
                    }
                    assert!(body.contains(&format!("\"code\":\"{code}\"")), "{at}");
                    for secret in [
                        fake_engine::FAKE_TOKEN,
                        fake_engine::FAKE_WEIGHTS,
                        node.base_url.as_str(),
                    ] {
                        assert!(
                            !body.contains(secret),
                            "{at}: nothing of the engine is said"
                        );
                    }
                }
            }
        }
    });
}

// ---------------------------------------------------------------------------
// The catalog a keyed route keeps
// ---------------------------------------------------------------------------

/// [`eidola_app_core::proxy::route::KEPT_CATALOG_FOR`], in the cache clock's
/// milliseconds.
fn kept_catalog_ms() -> i64 {
    i64::try_from(eidola_app_core::proxy::route::KEPT_CATALOG_FOR.as_millis()).expect("millis")
}

/// A keyed body for MODEL under the caller's cache key `s`.
fn keyed_body() -> String {
    completion_body(
        &serde_json::json!([{"role": "user", "content": "hello"}]),
        serde_json::json!({"prompt_cache_key": "s"}),
    )
}

/// How many catalog fetches `act` made.
fn fetches(mock: &chat_harness::MockServer, act: impl FnOnce()) -> u64 {
    let before = mock.models_hits();
    act();
    mock.models_hits() - before
}

/// **A lineage reads the gateway's catalog once while it keeps it, and an
/// unkeyed request reads it every time.** The lineage's first request fetches
/// the catalog over the lineage's client, and its later ones are priced and
/// pinned by the copy kept there until it is [`kept_catalog_ms`] old. An
/// unkeyed request keeps nothing for another.
#[test]
fn a_lineage_reads_the_catalog_once_while_it_keeps_it() {
    run(|| {
        let (mock, core, _dir) = core_for(caching_config(ChatBehavior::OkBlocking));
        with_account(&core);
        core.test_hold_cache_clock();
        let key = armed(&core);
        let core = Arc::new(core);
        let unkeyed = completion_body(
            &serde_json::json!([{"role": "user", "content": "hello"}]),
            serde_json::json!({}),
        );
        for _ in 0..2 {
            let fetched = fetches(&mock, || {
                complete(&core, &key, &unkeyed);
            });
            assert_eq!(fetched, 1, "an unkeyed request reads its own catalog");
        }
        let fetched = fetches(&mock, || {
            complete(&core, &key, &keyed_body());
        });
        assert_eq!(fetched, 1, "the lineage's first request reads it");
        core.test_advance_cache_clock(kept_catalog_ms() - 1);
        let fetched = fetches(&mock, || {
            for _ in 0..2 {
                complete(&core, &key, &keyed_body());
            }
        });
        assert_eq!(fetched, 0, "later ones use the kept copy");
        let fetched = fetches(&mock, || {
            complete(&core, &key, &unkeyed);
        });
        assert_eq!(fetched, 1, "an unkeyed request never uses a lineage's");
        core.test_advance_cache_clock(1);
        let fetched = fetches(&mock, || {
            complete(&core, &key, &keyed_body());
        });
        assert_eq!(fetched, 1, "and it is read again once the copy is old");
        assert_eq!(mock.chat_hits(), 7);
        assert_eq!(mock.hold_mismatches(), 0);
    });
}

/// **A kept catalog goes with its client**: a write to the backend's row
/// (its endpoint, pins or trust bundle) retires the lineage's client, and
/// the key's idle limit replaces it; either way the next request reads the
/// catalog again over the fresh one.
#[test]
fn a_kept_catalog_goes_with_its_client() {
    run(|| {
        let (mock, core, _dir) = core_for(caching_config(ChatBehavior::OkBlocking));
        with_account(&core);
        let key = armed(&core);
        let core = Arc::new(core);
        complete(&core, &key, &keyed_body());
        core.runtime()
            .block_on(core.set_base_url("eidola", mock.base_url.clone()))
            .expect("rewrite the endpoint");
        let fetched = fetches(&mock, || {
            complete(&core, &key, &keyed_body());
        });
        assert_eq!(fetched, 1, "a configuration write");
        core.test_advance_cache_clock(chat_harness::CACHE_IDLE_TTL_SECS * 1000);
        let fetched = fetches(&mock, || {
            complete(&core, &key, &keyed_body());
        });
        assert_eq!(fetched, 1, "a key replaced once idle");
        let keys = sent_keys(&mock);
        assert_eq!(keys.len(), 3);
        assert_ne!(keys[1], keys[2], "the fresh key rode the fresh client");
    });
}

/// **A refused request drops the kept catalog and is never sent again.** The
/// gateway refusing it (here `503`, as for weights with nothing serving them)
/// answers the tool, which pays the request fee for it, and the lineage's
/// next request reads the catalog again.
#[test]
fn a_refusal_drops_the_kept_catalog_and_is_not_replayed() {
    for streaming in [false, true] {
        run(move || {
            let behavior = if streaming {
                ChatBehavior::OkStreaming
            } else {
                ChatBehavior::OkBlocking
            };
            let config = caching_config(behavior);
            let fail = config.fail_next_chat.clone();
            let (mock, core, _dir) = core_for(config);
            with_account(&core);
            let key = armed(&core);
            let core = Arc::new(core);
            let body = completion_body(
                &serde_json::json!([{"role": "user", "content": "hello"}]),
                serde_json::json!({"prompt_cache_key": "s", "stream": streaming}),
            );
            let ask = |core: &Arc<AppCore>| {
                core.runtime()
                    .block_on(exchange(core, &post("/v1/responses", &key, &body)))
            };
            assert_eq!(ask(&core).0, 200);
            *fail.lock().expect("fail") = Some(503);
            let hits = mock.chat_hits();
            let fetched = fetches(&mock, || {
                let (status, answer) = ask(&core);
                assert_ne!(status, 200, "{answer}");
            });
            assert_eq!(fetched, 0, "priced by the kept copy");
            assert_eq!(
                mock.chat_hits(),
                hits + 1,
                "sent once (streaming: {streaming})"
            );
            let fetched = fetches(&mock, || assert_eq!(ask(&core).0, 200));
            assert_eq!(fetched, 1, "read again after the refusal");
            assert_eq!(spending(&core), 0, "every hold settled");
        });
    }
}

/// **A price changed while a lineage keeps the catalog** is refused once by
/// the gateway, which requires the hold to be exactly the worst case at its
/// own price: the request pays the request fee, is never replayed at the new
/// price, and the next request reads the new price and is held at it.
#[test]
fn a_price_changed_within_the_kept_catalog_is_refused_once() {
    run(|| {
        let config = caching_config(ChatBehavior::OkBlocking);
        let bump = config.completion_rate_bump.clone();
        let (mock, core, _dir) = core_for(config);
        with_account(&core);
        let key = armed(&core);
        let core = Arc::new(core);
        complete(&core, &key, &keyed_body());
        bump.store(1, std::sync::atomic::Ordering::SeqCst);
        let hits = mock.chat_hits();
        let (status, answer) = core
            .runtime()
            .block_on(exchange(&core, &post("/v1/responses", &key, &keyed_body())));
        assert_eq!(status, 400, "{answer}");
        assert_eq!(mock.hold_mismatches(), 1, "held at the kept price");
        assert_eq!(mock.chat_hits(), hits + 1, "and never sent again");
        let fetched = fetches(&mock, || {
            complete(&core, &key, &keyed_body());
        });
        assert_eq!(fetched, 1, "the next request reads the new price");
        assert_eq!(mock.hold_mismatches(), 1, "and is held at it");
        assert_eq!(spending(&core), 0, "every hold settled");
    });
}

/// **A tag moved while a lineage keeps the catalog** does not move the
/// lineage: its requests go on naming the weights its key is bound to, which
/// the release left listed, until the kept copy is old; the next one reads
/// the tag's new weights and is sent under a key of their own.
#[test]
fn a_tag_moved_within_the_kept_catalog_keeps_the_keys_weights() {
    run(|| {
        let config = caching_config(ChatBehavior::OkBlocking);
        let (published, untagged) = (
            config.published_sha256.clone(),
            config.untagged_sha256.clone(),
        );
        let (old, new) = ("a".repeat(64), "b".repeat(64));
        *published.lock().unwrap() = Some(old.clone());
        let (mock, core, _dir) = core_for(config);
        with_account(&core);
        let key = armed(&core);
        let core = Arc::new(core);
        complete(&core, &key, &keyed_body());
        *published.lock().unwrap() = Some(new.clone());
        *untagged.lock().unwrap() = Some(old.clone());
        complete(&core, &key, &keyed_body());
        core.test_advance_cache_clock(kept_catalog_ms());
        complete(&core, &key, &keyed_body());

        let named: Vec<String> = mock
            .chat_bodies()
            .iter()
            .map(|b| b["model"].as_str().expect("a model").to_string())
            .collect();
        let pinned = |sha: &str| format!("{MODEL}@sha256:{sha}");
        assert_eq!(named, [pinned(&old), pinned(&old), pinned(&new)]);
        let keys = sent_keys(&mock);
        assert_eq!(keys[0], keys[1], "one key for the old weights");
        assert_ne!(keys[1], keys[2], "another for the new");
    });
}

/// **A kept catalog that would refuse the model is not trusted to.** One
/// that lists it as unavailable is read again before the request is
/// refused, so a model that came back is served without waiting for the copy
/// to age, and only a refusal by a fresh read announces the catalog
/// (`Change::Catalog`).
#[test]
fn a_kept_catalog_that_would_refuse_the_model_is_read_again() {
    run(|| {
        let unavailable = chat_harness::catalog_omissions();
        let (mock, core, _dir) = core_for(MockConfig {
            catalog_unavailable: unavailable.clone(),
            ..caching_config(ChatBehavior::OkBlocking)
        });
        with_account(&core);
        let key = armed(&core);
        core.set_catalog_notice_interval_for_test(std::time::Duration::ZERO);
        let core = Arc::new(core);
        let mut changes = core.subscribe_changes();
        let mut announced = move || {
            let mut out = Vec::new();
            while let Ok(event) = changes.try_recv() {
                if matches!(event.change, Change::Catalog(_)) {
                    out.push(event.change);
                }
            }
            out
        };
        complete(&core, &key, &keyed_body());
        unavailable.lock().unwrap().push(MODEL.into());
        core.test_advance_cache_clock(kept_catalog_ms());
        let hits = mock.chat_hits();
        let (status, answer) = core
            .runtime()
            .block_on(exchange(&core, &post("/v1/responses", &key, &keyed_body())));
        assert_eq!(status, 503, "{answer}");
        assert_eq!(mock.chat_hits(), hits, "refused before sending");
        assert_eq!(
            announced(),
            [Change::Catalog("eidola".into())],
            "the fresh read's refusal is announced"
        );
        unavailable.lock().unwrap().clear();
        let fetched = fetches(&mock, || {
            complete(&core, &key, &keyed_body());
        });
        assert_eq!(fetched, 1, "the copy saying unavailable was read again");
        assert_eq!(announced(), [], "and the kept copy announced nothing");
    });
}

/// **Unkeyed requests never share an inference connection, nor a catalog
/// fetch's**, over real attestation: each opens and attests a connection of
/// its own, which carries its catalog fetch and its completion and nothing
/// else. A lineage's requests share one connection, which carried the one
/// catalog fetch they were priced by.
#[test]
fn unkeyed_requests_never_share_a_connection_or_a_catalog() {
    run(|| {
        let (mock, shim, core, _dir) =
            chat_harness::core_behind_shim(caching_config(ChatBehavior::OkBlocking));
        with_account(&core);
        core.test_hold_cache_clock();
        let key = armed(&core);
        let core = Arc::new(core);
        let unkeyed = |n: usize| {
            completion_body(
                &serde_json::json!([{"role": "user", "content": format!("hello {n}")}]),
                serde_json::json!({}),
            )
        };
        let rows = |core: &AppCore, path: &str| -> Vec<String> {
            let mut rows = core
                .runtime()
                .block_on(core.list_requests(1000, 0))
                .expect("requests");
            rows.retain(|r| r.path == path);
            rows.reverse();
            rows.into_iter()
                .map(|r| r.attestation_hash.expect("an attested connection"))
                .collect()
        };
        // The first request also converts credit, over connections of its
        // own; the ones counted below find the wallet funded.
        complete(&core, &key, &unkeyed(0));
        let (chats_before, models_before) = (
            rows(&core, chat_harness::items::PATH).len(),
            rows(&core, "/v1/models").len(),
        );
        for n in 1..4 {
            let opened = shim.attestations();
            complete(&core, &key, &unkeyed(n));
            assert_eq!(shim.attestations(), opened + 1, "a connection of its own");
        }
        let chats = rows(&core, chat_harness::items::PATH)[chats_before..].to_vec();
        let catalogs = rows(&core, "/v1/models")[models_before..].to_vec();
        assert_eq!(chats.len(), 3);
        assert_eq!(
            catalogs, chats,
            "each read its catalog on its own: {chats:?}"
        );
        let distinct: std::collections::BTreeSet<_> = chats.iter().collect();
        assert_eq!(distinct.len(), 3, "{chats:?}");

        let opened = shim.attestations();
        let fetched = fetches(&mock, || {
            for _ in 0..3 {
                complete(&core, &key, &keyed_body());
            }
        });
        assert_eq!(shim.attestations(), opened + 1, "one for the lineage");
        assert_eq!(fetched, 1, "which read the catalog once");
        let chats = rows(&core, chat_harness::items::PATH);
        let lineage = &chats[chats_before + 3..];
        assert!(lineage.iter().all(|h| *h == lineage[0]), "{lineage:?}");
        assert!(!distinct.contains(&lineage[0]), "never an unkeyed one's");
        assert_eq!(rows(&core, "/v1/models").last(), Some(&lineage[0]));
    });
}
