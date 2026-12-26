//! The interface's domain lifecycle under gpui's test app, over a real core
//! answering from an OpenAI-compatible mock: navigation never cancels a
//! conversation's work, a reader who comes back joins the running entity and
//! finds a failed turn's Retry or a refused post's words waiting, and a
//! conversation reopened while its disposal is being decided is read once
//! the disposal keeps it; and linking an account is the account store's
//! operation, whose refused check rolls the credentials back with no screen
//! holding it.

use std::rc::Rc;
use std::sync::Arc;
use std::time::Duration;

use eidola_app_core::AppCore;
use eidola_mobile::dev::{DevConfig, seed};
use eidola_mobile::ui::conversation_view::{ConversationSessions, ConversationView};
use eidola_mobile::ui::stores::Stores;
use gpui::{AppContext as _, Entity, TestAppContext};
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
        Box::pin(async { Err(no_shell()) })
    }
    fn bundle_state(&self) -> Unanswered<eidola_app_core::updater::mobile::BundleState> {
        Box::pin(async { Err(no_shell()) })
    }
    fn check_update(
        &self,
        _: Arc<AppCore>,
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
        _: Arc<AppCore>,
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
    fn bundle_text(
        &self,
        _: &'static str,
    ) -> futures_util::future::LocalBoxFuture<'static, Result<String, String>> {
        Box::pin(async { Err("no shell".into()) })
    }
}

type Unanswered<T> =
    futures_util::future::LocalBoxFuture<'static, Result<T, eidola_mobile::protocol::ShellError>>;

fn no_shell() -> eidola_mobile::protocol::ShellError {
    eidola_mobile::protocol::ShellError::Bridge {
        method: "test",
        message: "no shell".into(),
    }
}

/// A real core over a temporary profile, its default agent on the mock.
fn stores(cx: &mut TestAppContext, model: &Model) -> (Stores, tempfile::TempDir) {
    // The core's runtime is real: declare it to the test scheduler.
    cx.executor().allow_parking();
    let _ = rustls::crypto::CryptoProvider::install_default(eidola_tls::provider());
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
    let stores = cx.update(|cx| Stores::new(Arc::new(core), Rc::new(NoShell::new()), cx));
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

/// A screen can unmount while the app's one window stays alive. This harness
/// exercises the same ConversationSessions cache that AppView uses on Back.
struct Screen {
    visible: Option<Entity<ConversationView>>,
}
impl gpui::Render for Screen {
    fn render(
        &mut self,
        _: &mut gpui::Window,
        _: &mut gpui::Context<Self>,
    ) -> impl gpui::IntoElement {
        use gpui::{ParentElement as _, Styled as _};
        gpui::div().size_full().children(self.visible.clone())
    }
}

struct Session {
    window: gpui::AnyWindowHandle,
    screen: Entity<Screen>,
    cache: Entity<ConversationSessions>,
    view: Option<Entity<ConversationView>>,
    id: String,
    window_input: Entity<eidola_gui_common::window_input::WindowInput>,
}

impl Session {
    fn new(stores: &Stores, cx: &mut TestAppContext) -> Self {
        cx.update(eidola_mobile::ui::init);
        let mut opened = None;
        let window_input = cx.update(eidola_gui_common::window_input::WindowInput::new);
        let window = cx.add_window(|window, cx| {
            let view = cx.new(|cx| {
                ConversationView::new(stores.clone(), None, window_input.clone(), window, cx)
            });
            let screen = cx.new(|_| Screen {
                visible: Some(view.clone()),
            });
            opened = Some((view, screen.clone()));
            gpui_component::Root::new(screen, window, cx)
        });
        let (view, screen) = opened.unwrap();
        let space = view.read_with(cx, |v, _| v.conversation().clone());
        wait_until(cx, "the space is created", |cx| {
            !space.read_with(cx, |s, _| s.row_undecided_for_test())
        });
        let id = space.read_with(cx, |s, _| s.id().to_string());
        let cache = cx.new(|_| ConversationSessions::default());
        cx.run_until_parked();
        Self {
            window: window.into(),
            screen,
            cache,
            view: Some(view),
            id,
            window_input,
        }
    }

    fn shared(&self, cx: &mut TestAppContext) -> Entity<eidola_gui_common::space_view::SpaceView> {
        self.view
            .as_ref()
            .unwrap()
            .read_with(cx, |v, _| v.space_view().clone())
    }

    fn space(&self, cx: &mut TestAppContext) -> Entity<eidola_gui_common::space::Space> {
        self.view
            .as_ref()
            .unwrap()
            .read_with(cx, |v, _| v.conversation().clone())
    }

    fn set_text(&self, text: &str, cx: &mut TestAppContext) {
        let shared = self.shared(cx);
        let editor = shared
            .read_with(cx, |v, _| v.composer_state_for_test())
            .unwrap();
        editor.update(cx, |e, cx| e.set_value(text, cx));
        cx.run_until_parked();
    }

    fn send(&self, cx: &mut TestAppContext) {
        let shared = self.shared(cx);
        let focus = shared.read_with(cx, |v, _| v.focus_handle());
        cx.update_window(self.window, |_, window, cx| {
            focus.dispatch_action(&eidola_gui_common::actions::Send, window, cx);
        })
        .unwrap();
    }

    fn leave(&mut self, cx: &mut TestAppContext) {
        let view = self.view.take().unwrap();
        self.cache.update(cx, |cache, cx| cache.keep(view, cx));
        self.screen.update(cx, |screen, cx| {
            screen.visible = None;
            cx.notify();
        });
        cx.run_until_parked();
    }

    fn return_to(&mut self, stores: &Stores, cx: &mut TestAppContext) {
        let cached = self.cache.update(cx, |cache, _| cache.take(&self.id));
        let view = cached.unwrap_or_else(|| {
            cx.update_window(self.window, |_, window, cx| {
                cx.new(|cx| {
                    ConversationView::new(
                        stores.clone(),
                        Some(self.id.clone()),
                        self.window_input.clone(),
                        window,
                        cx,
                    )
                })
            })
            .unwrap()
        });
        self.screen.update(cx, |screen, cx| {
            screen.visible = Some(view.clone());
            cx.notify();
        });
        self.view = Some(view);
        cx.run_until_parked();
    }
}

#[gpui::test]
fn leaving_while_a_post_saves_still_gets_it_answered(cx: &mut TestAppContext) {
    let model = Model::start(Duration::from_millis(300));
    let (stores, _dir) = stores(cx, &model);
    let mut session = Session::new(&stores, cx);
    session.set_text("Hello", cx);
    session.send(cx);
    session.leave(cx);
    wait_until(cx, "the suspended session settles", |cx| {
        !session
            .cache
            .read_with(cx, |cache, _| cache.contains(&session.id))
    });
    session.return_to(&stores, cx);
    let space = session.space(cx);
    wait_until(cx, "the saved answer is read", |cx| {
        space.read_with(cx, |s, _| s.messages().len() == 2)
    });
}

#[gpui::test]
fn coming_back_joins_the_shared_view_and_answer_still_streaming(cx: &mut TestAppContext) {
    let model = Model::start(Duration::from_millis(1500));
    let (stores, _dir) = stores(cx, &model);
    let mut session = Session::new(&stores, cx);
    let original = session.shared(cx).entity_id();
    session.set_text("Hello", cx);
    session.send(cx);
    let space = session.space(cx);
    wait_until(cx, "the answer is streaming", |cx| {
        space.read_with(cx, |s, _| s.is_streaming())
    });
    session.leave(cx);
    session.return_to(&stores, cx);
    assert_eq!(session.shared(cx).entity_id(), original);
    assert!(space.read_with(cx, |s, _| s.is_streaming()));
    wait_until(cx, "the answer lands", |cx| {
        space.read_with(cx, |s, _| s.messages().len() == 2 && !s.is_busy())
    });
}

#[gpui::test]
fn failed_turn_and_draft_survive_mobile_navigation(cx: &mut TestAppContext) {
    let model = Model::answering(Duration::from_millis(500), 503);
    let (stores, _dir) = stores(cx, &model);
    let mut session = Session::new(&stores, cx);
    let original = session.shared(cx).entity_id();
    session.set_text("Hello", cx);
    session.send(cx);
    let space = session.space(cx);
    wait_until(cx, "the answer is streaming", |cx| {
        space.read_with(cx, |s, _| s.is_streaming())
    });
    session.leave(cx);
    wait_until(cx, "the turn fails", |cx| {
        space.read_with(cx, |s, _| !s.is_busy() && s.failed_turn().is_some())
    });
    assert!(
        session
            .cache
            .read_with(cx, |cache, _| cache.contains(&session.id))
    );
    session.return_to(&stores, cx);
    assert_eq!(session.shared(cx).entity_id(), original);
    assert!(space.read_with(cx, |s, _| s.can_retry()));
    let shared = session.shared(cx);
    cx.update_window(session.window, |_, window, cx| {
        shared.update(cx, |v, cx| {
            v.dismiss_error(window, cx);
            v.create_draft_for_test(None, window, cx);
        });
    })
    .unwrap();
    session.set_text("Unsent words", cx);
    session.leave(cx);
    session.return_to(&stores, cx);
    let editor = session
        .shared(cx)
        .read_with(cx, |v, _| v.composer_state_for_test())
        .unwrap();
    assert_eq!(
        editor.read_with(cx, |e, _| e.value().to_string()),
        "Unsent words"
    );
    editor.update(cx, |e, cx| e.set_value("", cx));
    session.leave(cx);
    assert!(
        !session
            .cache
            .read_with(cx, |cache, _| cache.contains(&session.id))
    );
}

#[gpui::test]
fn shared_draft_identity_survives_phone_tablet_and_keyboard_resizes(cx: &mut TestAppContext) {
    let model = Model::start(Duration::ZERO);
    let (stores, _dir) = stores(cx, &model);
    let session = Session::new(&stores, cx);
    session.set_text("A draft kept through rotation and the keyboard", cx);
    let shared = session.shared(cx);
    let editor = shared
        .read_with(cx, |v, _| v.composer_state_for_test())
        .unwrap();
    let vcx = gpui::VisualTestContext::from_window(session.window, cx);
    for (w, h) in [(390., 700.), (768., 900.), (1024., 600.), (390., 320.)] {
        vcx.simulate_resize(gpui::size(gpui::px(w), gpui::px(h)));
        vcx.run_until_parked();
        assert_eq!(
            shared
                .read_with(&vcx, |v, _| v.composer_state_for_test())
                .unwrap()
                .entity_id(),
            editor.entity_id()
        );
        assert_eq!(
            editor.read_with(&vcx, |e, _| e.value().to_string()),
            "A draft kept through rotation and the keyboard"
        );
    }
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

/// The wallet store reads the expiry summary with the listing, from the
/// profile alone, and notifies when a deadline in it passes, so a wallet
/// screen left open moves that value to what expired without a read.
#[gpui::test]
fn the_wallet_store_notifies_when_a_deadline_passes(cx: &mut TestAppContext) {
    use eidola_app_core::wallet_expiry::{KeyValue, WalletExpiry};
    let model = Model::start(Duration::ZERO);
    let (stores, _dir) = stores(cx, &model);

    stores.wallet.update(cx, |w, cx| w.refresh(cx));
    wait_until(cx, "the wallet read settles", |cx| {
        stores.wallet.read_with(cx, |w, _| w.expiry().is_some())
    });
    stores.wallet.read_with(cx, |w, _| {
        assert_eq!(
            w.expiry(),
            Some(&WalletExpiry::default()),
            "an empty profile holds nothing"
        );
    });

    let imminent = eidola_app_core::now_ms() + 1_500;
    stores.wallet.update(cx, |w, cx| {
        w.set_expiry_for_test(
            WalletExpiry {
                keys: vec![KeyValue {
                    issuer_key_id: "k".into(),
                    spend_until: imminent,
                    unspent: 100_000,
                    settling: 0,
                    converting: 0,
                }],
            },
            cx,
        )
    });
    let notified = Rc::new(std::cell::Cell::new(0));
    let _watch = cx.update(|cx| {
        let notified = notified.clone();
        cx.observe(&stores.wallet, move |_, _| notified.set(notified.get() + 1))
    });
    std::thread::sleep(Duration::from_millis(1_600));
    cx.executor().advance_clock(Duration::from_millis(1_600));
    cx.run_until_parked();
    assert!(notified.get() > 0, "the deadline passed without a notify");
    stores.wallet.read_with(cx, |w, _| {
        let expiry = w.expiry().unwrap();
        assert_eq!(expiry.upcoming(eidola_app_core::now_ms()).count(), 0);
        assert_eq!(
            expiry.lapsed_total(eidola_app_core::now_ms()).credits,
            100_000
        );
    });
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
fn a_post_refused_after_navigation_keeps_its_draft(cx: &mut TestAppContext) {
    let model = Model::start(Duration::ZERO);
    let (stores, _dir) = stores(cx, &model);
    let mut session = Session::new(&stores, cx);
    let shared = session.shared(cx);
    // A quoted source is no longer available when the post reaches the core.
    // The view can accept the gesture; the transaction refuses its stale edge.
    cx.update_window(session.window, |_, window, cx| {
        shared.update(cx, |view, cx| {
            view.seed_draft_quote_for_test(
                None,
                "Words that must come back {{ embed 1 }}",
                vec![(1, "Source", "unavailable quote")],
                window,
                cx,
            );
        });
    })
    .unwrap();
    cx.run_until_parked();
    session.send(cx);
    session.leave(cx);
    wait_until(cx, "the post is refused", |cx| {
        shared.read_with(cx, |view, cx| view.error_for_test(cx).is_some())
    });
    // The shared conversation speaks the phone's language, a failure included.
    let english = shared.read_with(cx, |view, cx| view.error_for_test(cx).unwrap());
    cx.update(|cx| eidola_mobile::ui::i18n::apply("es", cx));
    let spanish = shared.read_with(cx, |view, cx| view.error_for_test(cx).unwrap());
    assert_ne!(spanish, english);
    assert!(spanish.contains("Detalles: «"), "{spanish}");
    cx.update(|cx| eidola_mobile::ui::i18n::apply("en", cx));
    assert!(
        session
            .cache
            .read_with(cx, |cache, _| cache.contains(&session.id))
    );
    session.return_to(&stores, cx);
    let restored = shared
        .read_with(cx, |view, _| view.composer_state_for_test())
        .unwrap();
    assert_eq!(
        restored.read_with(cx, |editor, _| editor.value().to_string()),
        "Words that must come back {{ embed 1 }}"
    );
}

#[gpui::test]
fn inline_edits_and_paused_conversations_survive_back(cx: &mut TestAppContext) {
    let model = Model::start(Duration::ZERO);
    let (stores, _dir) = stores(cx, &model);
    let mut session = Session::new(&stores, cx);
    session.set_text("Original words", cx);
    session.send(cx);
    let space = session.space(cx);
    wait_until(cx, "the exchange settles", |cx| {
        space.read_with(cx, |s, _| s.messages().len() == 2 && !s.is_busy())
    });
    let action = space.read_with(cx, |s, _| s.messages()[0].action_id.clone().unwrap());
    let shared = session.shared(cx);
    cx.update_window(session.window, |_, window, cx| {
        shared.update(cx, |view, cx| {
            view.begin_edit(action.clone().into(), window, cx)
        });
    })
    .unwrap();
    let editor = shared
        .read_with(cx, |v, _| v.post_body_editor_for_test(&action))
        .unwrap();
    editor.update(cx, |e, cx| e.set_value("An unfinished revision", cx));
    session.leave(cx);
    session.return_to(&stores, cx);
    assert_eq!(session.shared(cx).entity_id(), shared.entity_id());
    assert_eq!(
        shared.read_with(cx, |v, _| v.editing_action_id_for_test()),
        Some(action.clone())
    );
    assert_eq!(
        editor.read_with(cx, |e, _| e.value().to_string()),
        "An unfinished revision"
    );
    cx.update_window(session.window, |_, window, cx| {
        shared.update(cx, |view, cx| view.cancel_edit(window, cx));
        space.update(cx, |space, cx| {
            space.emit_cascade_paused_for_test(4, 4, action.clone(), cx)
        });
    })
    .unwrap();
    cx.run_until_parked();
    session.leave(cx);
    assert!(
        session
            .cache
            .read_with(cx, |cache, _| cache.contains(&session.id))
    );
    session.return_to(&stores, cx);
    assert_eq!(
        shared.read_with(cx, |v, _| v.cascade_notice_for_test()),
        Some((4, 4, action))
    );
    cx.update_window(session.window, |_, window, cx| {
        shared.update(cx, |view, cx| view.dismiss_cascade(window, cx));
    })
    .unwrap();
    session.leave(cx);
    assert!(
        !session
            .cache
            .read_with(cx, |cache, _| cache.contains(&session.id))
    );
}

#[gpui::test]
fn leaving_an_empty_shared_space_discards_it_with_the_window_still_open(cx: &mut TestAppContext) {
    let model = Model::start(Duration::ZERO);
    let (stores, _dir) = stores(cx, &model);
    let mut session = Session::new(&stores, cx);
    session.leave(cx);
    assert!(
        !session
            .cache
            .read_with(cx, |cache, _| cache.contains(&session.id))
    );
    wait_until(cx, "the pristine space is discarded", |_| {
        stores
            .core
            .runtime()
            .block_on(stores.core.list_spaces(false))
            .unwrap()
            .is_empty()
    });
    cx.update_window(session.window, |_, window, _| window.refresh())
        .unwrap();
}
