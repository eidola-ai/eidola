//! The interface's domain lifecycle under gpui's test app, over a real core
//! answering from an OpenAI-compatible mock: navigation never cancels a
//! conversation's work, a reader who comes back joins the running entity and
//! finds a failed turn's Retry or a refused post's words waiting, and a
//! conversation reopened while its disposal is being decided is read once
//! the disposal keeps it; and linking an account is the account store's
//! operation, whose refused check rolls the credentials back with no screen
//! holding it.

use std::rc::Rc;
use std::time::Duration;

use eidola_app_core::AppCore;
use eidola_mobile::dev::{DevConfig, seed};
use eidola_mobile::ui::conversation::{Conversation, Rejected};
use eidola_mobile::ui::conversation_view::ConversationView;
use eidola_mobile::ui::stores::Stores;
use gpui::{Entity, TestAppContext};
use wiremock::matchers::{body_partial_json, method, path};
use wiremock::{Mock, MockServer, ResponseTemplate};

/// The mock model: a streamed answer held back by `delay`, so a test can act
/// while the turn is in flight; any unstreamed request (a title) answers at
/// once.
struct Model {
    server: MockServer,
    // The runtime the mock serves on, kept for the test's lifetime.
    _runtime: tokio::runtime::Runtime,
}

impl Model {
    fn start(delay: Duration) -> Self {
        Self::answering(delay, 200)
    }

    /// A model whose streamed answers end, after `delay`, with `status`
    /// (`200`: the answer; anything else: a refusal the turn fails on).
    fn answering(delay: Duration, status: u16) -> Self {
        let runtime = tokio::runtime::Builder::new_multi_thread()
            .worker_threads(1)
            .enable_all()
            .build()
            .unwrap();
        let server = runtime.block_on(async {
            let server = MockServer::start().await;
            let chunk = |delta: serde_json::Value, finish: Option<&str>| {
                format!(
                    "data: {}\n\n",
                    serde_json::json!({
                        "id": "m", "object": "chat.completion.chunk", "created": 1, "model": "stub",
                        "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
                    })
                )
            };
            let body = [
                chunk(serde_json::json!({"role": "assistant"}), None),
                chunk(
                    serde_json::json!({"reasoning_content": "Thinking it over."}),
                    None,
                ),
                chunk(serde_json::json!({"content": "An answer."}), None),
                chunk(serde_json::json!({}), Some("stop")),
                "data: [DONE]\n\n".to_string(),
            ]
            .concat();
            Mock::given(method("POST"))
                .and(path("/v1/chat/completions"))
                .and(body_partial_json(serde_json::json!({"stream": true})))
                .respond_with(if status == 200 {
                    ResponseTemplate::new(200)
                        .set_body_raw(body, "text/event-stream")
                        .set_delay(delay)
                } else {
                    ResponseTemplate::new(status)
                        .set_body_json(serde_json::json!({"error": {"message": "overloaded"}}))
                        .set_delay(delay)
                })
                .mount(&server)
                .await;
            Mock::given(method("POST"))
                .and(path("/v1/chat/completions"))
                .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                    "id": "t", "object": "chat.completion", "created": 1, "model": "stub",
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": "A title"},
                                 "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
                })))
                .mount(&server)
                .await;
            server
        });
        Self {
            server,
            _runtime: runtime,
        }
    }
}

/// A host with no shell behind it: these tests reach none of its calls.
struct NoShell {
    hello: eidola_mobile::protocol::Hello,
}

impl NoShell {
    fn new() -> Self {
        Self {
            hello: eidola_mobile::protocol::Hello {
                contract: 2,
                platform: "test".into(),
                shell: "none".into(),
                methods: vec![],
            },
        }
    }
}

impl eidola_mobile::ui::host::Host for NoShell {
    fn hello(&self) -> &eidola_mobile::protocol::Hello {
        &self.hello
    }
    fn open_external(&self, _: String) -> Unanswered<()> {
        Box::pin(async { Err("no shell".into()) })
    }
    fn bundle_state(&self) -> Unanswered<eidola_app_core::updater::mobile::BundleState> {
        Box::pin(async { Err("no shell".into()) })
    }
    fn check_update(
        &self,
        _: Rc<AppCore>,
    ) -> futures_util::future::LocalBoxFuture<
        'static,
        Result<
            eidola_app_core::updater::mobile::BundleUpdate,
            eidola_app_core::updater::ReleaseCheckError,
        >,
    > {
        Box::pin(async {
            Err(eidola_app_core::updater::ReleaseCheckError::Unreachable(
                "no shell".into(),
            ))
        })
    }
    fn install(
        &self,
        _: Rc<AppCore>,
        _: eidola_app_core::updater::mobile::PendingBundleUpdate,
    ) -> futures_util::future::LocalBoxFuture<
        'static,
        Result<eidola_app_core::updater::mobile::ActivatedBundle, eidola_app_core::error::AppError>,
    > {
        unreachable!("no update is offered")
    }
    fn revert(
        &self,
    ) -> futures_util::future::LocalBoxFuture<
        'static,
        Result<eidola_app_core::updater::mobile::BundleState, eidola_app_core::error::AppError>,
    > {
        unreachable!("nothing reverts")
    }
    fn reload(&self) {}
    fn bundle_text(&self, _: &'static str) -> Unanswered<String> {
        Box::pin(async { Err("no shell".into()) })
    }
}

type Unanswered<T> = futures_util::future::LocalBoxFuture<'static, Result<T, String>>;

/// A real core over a temporary profile, its default agent on the mock.
fn stores(cx: &mut TestAppContext, model: &Model) -> (Stores, tempfile::TempDir) {
    // The core's runtime is real: declare it to the test scheduler.
    cx.executor().allow_parking();
    let _ = rustls::crypto::CryptoProvider::install_default(rustls_rustcrypto::provider());
    let dir = tempfile::tempdir().unwrap();
    let core = AppCore::new(dir.path().to_path_buf(), dir.path().join("data")).unwrap();
    let config = DevConfig {
        base_url: model.server.uri(),
        model: "stub".into(),
        appearance: None,
        tint: None,
        update_fixtures: None,
        eidola: None,
    };
    core.runtime().block_on(seed(&core, &config)).unwrap();
    let stores = cx.update(|cx| Stores::new(Rc::new(core), Rc::new(NoShell::new()), cx));
    (stores, dir)
}

fn wait_until(
    cx: &mut TestAppContext,
    what: &str,
    mut done: impl FnMut(&mut TestAppContext) -> bool,
) {
    for _ in 0..600 {
        cx.run_until_parked();
        if done(cx) {
            return;
        }
        std::thread::sleep(Duration::from_millis(25));
    }
    panic!("timed out waiting until {what}");
}

fn posts(conversation: &Entity<Conversation>, cx: &mut TestAppContext) -> usize {
    conversation.read_with(cx, |c, _| c.transcript().value().map_or(0, Vec::len))
}

/// A new conversation, committed.
fn created(stores: &Stores, cx: &mut TestAppContext) -> Entity<Conversation> {
    let conversation = stores.spaces.update(cx, |s, cx| s.create(cx));
    wait_until(cx, "the space is created", |cx| {
        conversation.read_with(cx, |c, _| !c.is_deciding())
    });
    conversation
}

/// Back while the post is still saving: the save's plan is followed and the
/// answer comes, though no view shows the conversation any more.
#[gpui::test]
fn leaving_while_a_post_saves_still_gets_it_answered(cx: &mut TestAppContext) {
    let model = Model::start(Duration::from_millis(200));
    let (stores, _dir) = stores(cx, &model);
    let conversation = created(&stores, cx);
    let id = conversation.read_with(cx, |c, _| c.id().to_string());

    // Send, and leave in the same breath: the save is in flight.
    stores.spaces.update(cx, |spaces, cx| {
        conversation.update(cx, |c, cx| assert!(c.submit("Hello".into(), None, cx)));
        assert!(conversation.read(cx).is_saving());
        spaces.left(&conversation, cx);
    });
    drop(conversation);

    // Its work settles and the store lets it go.
    wait_until(cx, "the left conversation settles", |cx| {
        stores.spaces.read_with(cx, |s, _| !s.is_held(&id))
    });
    // Reopened, it holds the post and its answer.
    let reopened = stores.spaces.update(cx, |s, cx| s.open(&id, cx));
    wait_until(cx, "the answer is read", |cx| posts(&reopened, cx) == 2);
}

/// Back while an answer streams, then back again: the reader joins the same
/// entity, its turn still running, and the answer lands there.
#[gpui::test]
fn coming_back_joins_the_answer_still_streaming(cx: &mut TestAppContext) {
    let model = Model::start(Duration::from_millis(1500));
    let (stores, _dir) = stores(cx, &model);
    let conversation = created(&stores, cx);
    let id = conversation.read_with(cx, |c, _| c.id().to_string());
    let entity = conversation.entity_id();

    conversation.update(cx, |c, cx| assert!(c.submit("Hello".into(), None, cx)));
    wait_until(cx, "the answer is streaming", |cx| {
        conversation.read_with(cx, |c, _| !c.turns().is_empty())
    });
    stores.spaces.update(cx, |s, cx| s.left(&conversation, cx));
    drop(conversation);
    cx.run_until_parked();
    assert!(stores.spaces.read_with(cx, |s, _| s.is_held(&id)));

    let again = stores.spaces.update(cx, |s, cx| s.open(&id, cx));
    assert_eq!(again.entity_id(), entity, "a second entity for one space");
    assert!(
        again.read_with(cx, |c, _| !c.turns().is_empty()),
        "the running turn was lost"
    );
    wait_until(cx, "the answer lands", |cx| {
        posts(&again, cx) == 2 && again.read_with(cx, |c, _| c.turns().is_empty())
    });
    wait_until(cx, "the hold is released", |cx| {
        stores.spaces.read_with(cx, |s, _| !s.is_held(&id))
    });
}

/// Back while an answer streams, and the turn then fails: the failure and its
/// Retry wait for the reader, who finds them on coming back, and the
/// conversation is let go only once the recovery ends (here, dismissed).
#[gpui::test]
fn a_turn_that_fails_after_the_reader_left_keeps_its_retry(cx: &mut TestAppContext) {
    let model = Model::answering(Duration::from_millis(500), 503);
    let (stores, _dir) = stores(cx, &model);
    let conversation = created(&stores, cx);
    let id = conversation.read_with(cx, |c, _| c.id().to_string());
    let entity = conversation.entity_id();

    conversation.update(cx, |c, cx| assert!(c.submit("Hello".into(), None, cx)));
    wait_until(cx, "the answer is streaming", |cx| {
        conversation.read_with(cx, |c, _| !c.turns().is_empty())
    });
    stores.spaces.update(cx, |s, cx| s.left(&conversation, cx));
    drop(conversation);

    // The turn fails with no view to show it (watched through a weak handle,
    // which keeps nothing alive); the store keeps the conversation for the
    // reader.
    assert!(
        stores.spaces.read_with(cx, |s, _| s.is_held(&id)),
        "a streaming conversation was not held"
    );
    let watched = stores
        .spaces
        .update(cx, |s, cx| s.open(&id, cx))
        .downgrade();
    wait_until(
        cx,
        "the turn has failed or the conversation is gone",
        |cx| {
            watched
                .upgrade()
                .is_none_or(|c| c.read_with(cx, |c, _| !c.is_busy() && c.error().is_some()))
        },
    );
    cx.run_until_parked();
    assert!(
        watched.upgrade().is_some() && stores.spaces.read_with(cx, |s, _| s.is_held(&id)),
        "a failed turn's conversation was let go before the reader saw it"
    );

    let again = stores.spaces.update(cx, |s, cx| s.open(&id, cx));
    assert_eq!(again.entity_id(), entity, "a second entity for one space");
    assert!(
        again.read_with(cx, |c, _| c.error().is_some() && c.can_retry()),
        "the failure notice or its Retry was lost"
    );

    // Dismissed, the recovery ends and nothing holds it any more.
    again.update(cx, |c, cx| c.dismiss_error(cx));
    stores.spaces.update(cx, |s, cx| s.left(&again, cx));
    wait_until(cx, "the hold is released", |cx| {
        stores.spaces.read_with(cx, |s, _| !s.is_held(&id))
    });
}

/// Back while a post saves, and the save is then refused: its words and the
/// notice wait for the reader, and the conversation is let go only once a
/// view has taken the words back into its composer.
#[gpui::test]
fn a_post_refused_after_the_reader_left_keeps_its_words(cx: &mut TestAppContext) {
    let model = Model::start(Duration::ZERO);
    let (stores, _dir) = stores(cx, &model);
    let conversation = created(&stores, cx);
    let id = conversation.read_with(cx, |c, _| c.id().to_string());
    let entity = conversation.entity_id();

    // A reply to a post that does not exist: the save is refused. Sent, and
    // left in the same breath, so the refusal lands with no view to show it.
    let reply_to = Some("no-such-post".to_string());
    stores.spaces.update(cx, |spaces, cx| {
        conversation.update(cx, |c, cx| {
            assert!(c.submit("My words".into(), reply_to.clone(), cx))
        });
        assert!(conversation.read(cx).is_saving());
        spaces.left(&conversation, cx);
    });
    drop(conversation);

    let watched = stores
        .spaces
        .update(cx, |s, cx| s.open(&id, cx))
        .downgrade();
    wait_until(
        cx,
        "the save is refused or the conversation is gone",
        |cx| {
            watched
                .upgrade()
                .is_none_or(|c| c.read_with(cx, |c, _| !c.is_saving()))
        },
    );
    cx.run_until_parked();
    assert!(
        watched.upgrade().is_some() && stores.spaces.read_with(cx, |s, _| s.is_held(&id)),
        "a refused post's conversation was let go before the reader saw it"
    );

    let again = stores.spaces.update(cx, |s, cx| s.open(&id, cx));
    assert_eq!(again.entity_id(), entity, "a second entity for one space");
    assert!(
        again.read_with(cx, |c, _| c.error().is_some()),
        "the refusal's notice was lost"
    );
    assert_eq!(
        again.read_with(cx, |c, _| c.rejected().cloned()),
        Some(Rejected {
            text: "My words".into(),
            reply_to,
        }),
        "the refused post's words were lost"
    );

    // A view takes the words back; nothing holds the conversation any more.
    again.update(cx, |c, cx| assert!(c.take_rejected(cx).is_some()));
    stores.spaces.update(cx, |s, cx| s.left(&again, cx));
    wait_until(cx, "the hold is released", |cx| {
        stores.spaces.read_with(cx, |s, _| !s.is_held(&id))
    });
}

/// Reopened while the disposal of its last visit is still deciding, a space
/// with posts is read once the disposal keeps it.
#[gpui::test]
fn a_conversation_reopened_during_its_disposal_is_read_when_kept(cx: &mut TestAppContext) {
    let model = Model::start(Duration::from_millis(0));
    let (stores, _dir) = stores(cx, &model);
    let conversation = created(&stores, cx);
    let id = conversation.read_with(cx, |c, _| c.id().to_string());
    conversation.update(cx, |c, cx| assert!(c.submit("Hello".into(), None, cx)));
    wait_until(cx, "the exchange settles", |cx| {
        posts(&conversation, cx) == 2 && conversation.read_with(cx, |c, _| !c.is_busy())
    });

    // Leave (the disposal starts deciding) and come straight back.
    stores.spaces.update(cx, |s, cx| s.left(&conversation, cx));
    drop(conversation);
    let reopened = stores.spaces.update(cx, |s, cx| s.open(&id, cx));
    assert!(reopened.read_with(cx, |c, _| c.is_deciding()));
    wait_until(cx, "the kept conversation is read", |cx| {
        !reopened.read_with(cx, |c, _| c.is_deciding()) && posts(&reopened, cx) == 2
    });
}

/// **The account steps turn a disabled Eidola backend on for themselves, and
/// off again when left without an account.** After going on without an
/// account the backend is off, and a disabled backend is sent nothing; the
/// consent page's terms read is the reader asking for it, so it turns the
/// backend on and reaches the gateway (counted at a listener standing in for
/// it), and leaving the steps with no account turns it off again.
#[gpui::test]
fn the_account_steps_turn_the_gateway_on_and_off_again(cx: &mut TestAppContext) {
    let model = Model::start(Duration::ZERO);
    let (stores, _dir) = stores(cx, &model);
    let core = stores.core.clone();
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    let hits = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let counter = hits.clone();
    std::thread::spawn(move || {
        for stream in listener.incoming() {
            counter.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            drop(stream);
        }
    });
    let count = || hits.load(std::sync::atomic::Ordering::SeqCst);
    core.runtime()
        .block_on(core.set_base_url("eidola", format!("https://127.0.0.1:{port}")))
        .unwrap();
    core.runtime()
        .block_on(core.set_backend_enabled("eidola".into(), false))
        .unwrap();
    let enabled = |core: &AppCore| {
        core.runtime()
            .block_on(core.list_backends())
            .unwrap()
            .iter()
            .any(|b| b.id == "eidola" && b.enabled)
    };

    stores.account.update(cx, |a, cx| a.refresh_terms(cx));
    wait_until(cx, "the terms read settles", |cx| {
        stores.account.read_with(cx, |a, _| !a.terms().is_loading())
    });
    assert!(enabled(&core), "the account steps turned the backend on");
    assert!(count() > 0, "the terms read reached the gateway");

    stores.account.update(cx, |a, cx| a.leave_account_steps(cx));
    wait_until(cx, "the backend is off again", |_| !enabled(&core));

    // Left while the read is still on its way: it stays off once both land.
    stores.account.update(cx, |a, cx| {
        a.refresh_terms(cx);
        a.leave_account_steps(cx);
    });
    wait_until(cx, "the read settles", |cx| {
        stores.account.read_with(cx, |a, _| !a.terms().is_loading())
    });
    std::thread::sleep(Duration::from_millis(100));
    cx.run_until_parked();
    assert!(!enabled(&core), "the late read left it off");
}

/// **The onboarding screen going away leaves the account steps, whatever
/// took it away.** Opened on the agreement page with the gateway off, the
/// screen's terms read turns it on; the screen then goes without any of its
/// own controls (as Android's back gesture pops it, or the stack is reset),
/// and the gateway goes off again.
#[gpui::test]
fn the_onboarding_screen_going_away_leaves_the_account_steps(cx: &mut TestAppContext) {
    use eidola_mobile::ui::onboarding::{OnboardingStart, OnboardingView};

    let model = Model::start(Duration::ZERO);
    let (stores, _dir) = stores(cx, &model);
    let core = stores.core.clone();
    core.runtime()
        .block_on(core.set_base_url("eidola", "https://127.0.0.1:1".into()))
        .unwrap();
    core.runtime()
        .block_on(core.set_backend_enabled("eidola".into(), false))
        .unwrap();
    let enabled = |core: &AppCore| {
        core.runtime()
            .block_on(core.list_backends())
            .unwrap()
            .iter()
            .any(|b| b.id == "eidola" && b.enabled)
    };
    cx.update(eidola_mobile::ui::init);
    let window = cx.add_window(|window, cx| {
        OnboardingView::new(stores.clone(), OnboardingStart::AcceptTerms, window, cx)
    });
    wait_until(cx, "the screen's terms read turns the gateway on", |cx| {
        enabled(&core) && stores.account.read_with(cx, |a, _| !a.terms().is_loading())
    });

    window
        .update(cx, |_, window, _| window.remove_window())
        .unwrap();
    // Releases are flushed with the next effects.
    cx.update(|_| {});
    wait_until(cx, "the gateway is off again", |_| !enabled(&core));
}

/// A link whose balance check is refused, started with nothing but the store
/// holding it (the onboarding screen it came from may be gone): its
/// credentials never reach the profile and the refusal waits for whoever
/// looks.
#[gpui::test]
fn a_refused_link_leaves_nothing_with_no_screen_holding_it(cx: &mut TestAppContext) {
    let model = Model::start(Duration::ZERO);
    let (stores, _dir) = stores(cx, &model);
    let core = stores.core.clone();
    // Nothing answers here: the check fails.
    core.runtime()
        .block_on(core.set_base_url("eidola", "https://127.0.0.1:1".into()))
        .unwrap();

    assert!(
        stores
            .account
            .update(cx, |a, cx| a.link("acct_test".into(), "secret".into(), cx))
    );
    // Neither another link nor a creation starts while it runs.
    assert!(stores.account.update(cx, |a, cx| !a.link(
        "acct_other".into(),
        "secret".into(),
        cx
    )));
    assert!(stores.account.update(cx, |a, cx| !a.create(Vec::new(), cx)));

    wait_until(cx, "the link settles", |cx| {
        stores.account.read_with(cx, |a, _| !a.linking())
    });
    assert!(
        stores
            .account
            .read_with(cx, |a, _| matches!(a.link_outcome(), Some(Err(_)))),
        "the refusal is not reported"
    );
    let config = core.config_state();
    assert!(
        !config.has_account && !config.has_account_secret,
        "a refused link left its credentials in the profile"
    );
}

#[gpui::test]
fn a_post_refused_while_the_reader_writes_waits_for_the_field(cx: &mut TestAppContext) {
    let model = Model::start(Duration::ZERO);
    let (stores, _dir) = stores(cx, &model);
    let conversation = created(&stores, cx);
    cx.update(eidola_mobile::ui::init);
    let window = cx.add_window(|window, cx| {
        ConversationView::new(stores.clone(), conversation.clone(), window, cx)
    });
    let view = window.root(cx).unwrap();
    let composer = view.read_with(cx, |v, _| v.composer().clone());

    // A reply to a post that does not exist is refused; by the time the
    // refusal lands, the reader has started writing the next message.
    conversation.update(cx, |c, cx| {
        assert!(c.submit("My words".into(), Some("no-such-post".into()), cx))
    });
    composer.update(cx, |c, cx| c.restore("Next words", None, cx));
    wait_until(cx, "the save is refused", |cx| {
        conversation.read_with(cx, |c, _| !c.is_saving())
    });
    cx.run_until_parked();
    assert_eq!(
        composer.read_with(cx, |c, cx| c.text(cx)),
        "Next words",
        "the refused words replaced what the reader was writing"
    );
    assert!(
        conversation.read_with(cx, |c, _| c.rejected().is_some()),
        "the refused words were dropped while the field was in use"
    );

    // The field empties (the reader's message was sent): the words come back.
    composer.update(cx, |c, cx| c.sent(cx));
    cx.run_until_parked();
    assert_eq!(composer.read_with(cx, |c, cx| c.text(cx)), "My words");
    assert!(conversation.read_with(cx, |c, _| c.rejected().is_none()));
}
