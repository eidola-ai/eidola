//! What the account screen and the Settings list say of terms to accept, over
//! a real core reading an account service that serves them: a refusal while
//! the account is refused over them, a quiet note with the date while it is
//! not yet, the same agreement page from both, and nothing once the agreement
//! is recorded.

use std::cell::RefCell;
use std::rc::Rc;
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::Duration;

use base64::Engine as _;
use eidola_app_core::AppCore;
use eidola_gui_common::probe::{ProbeEntry, clear_window, set_probes_enabled, window_entries};
use eidola_mobile::ui::account_view::AccountView;
use eidola_mobile::ui::nav::{Dest, NavEvent};
use eidola_mobile::ui::onboarding::{OnboardingStart, OnboardingView};
use eidola_mobile::ui::settings::SettingsView;
use eidola_mobile::ui::stores::Stores;
use gpui::{AnyWindowHandle, AppContext as _, Modifiers, Role, TestAppContext, VisualTestContext};
use serde_json::{Value, json};
use wiremock::matchers::any;
use wiremock::{Mock, MockServer, Request, ResponseTemplate};

#[path = "../../eidola-gui/tests/support/a11y.rs"]
mod a11y;
mod no_shell;
use no_shell::NoShell;

/// The account service's answers, and what it was asked.
#[derive(Default)]
struct Service {
    outstanding: Vec<&'static str>,
    upcoming: Vec<Value>,
    /// Every request to the account service, as `METHOD /path`, in order.
    asked: Vec<String>,
}

impl Service {
    fn asked(&self, what: &str) -> usize {
        self.asked.iter().filter(|a| *a == what).count()
    }
}

const MODEL: &str = "eidola-test";
const BALANCES: &str = "GET /v1/account/balances";
const ACCEPT: &str = "POST /v1/account/terms";

/// Held by each test: the probes of every thread share one registry, keyed by
/// window ids that each test numbers from the same start.
static PROBES: Mutex<()> = Mutex::new(());

struct Phone {
    _probes: MutexGuard<'static, ()>,
    service: Arc<Mutex<Service>>,
    stores: Stores,
    _shim: tinfoil_shim_mock::RunningShim,
    _server: MockServer,
    _dir: tempfile::TempDir,
}

impl Phone {
    /// Every request so far but those for the model catalog: the stores read
    /// that as they open, whenever it lands, and it names no account.
    fn asked(&self) -> Vec<String> {
        let service = self.service.lock().unwrap();
        let asked = service.asked.iter().filter(|a| *a != "GET /v1/models");
        asked.cloned().collect()
    }
}

/// A core with an account at a gateway behind the attestation shim, whose
/// account service answers from `service`. The agreement clears both lists.
fn phone(cx: &mut TestAppContext, service: Service) -> Phone {
    let probes = PROBES.lock().unwrap_or_else(|e| e.into_inner());
    set_probes_enabled(true);
    cx.executor().allow_parking();
    let _ = rustls::crypto::CryptoProvider::install_default(eidola_tls::provider());
    let dir = tempfile::tempdir().unwrap();
    let core = AppCore::new(dir.path().to_path_buf(), dir.path().join("data")).unwrap();
    let service = Arc::new(Mutex::new(service));
    let accounts = Arc::new(Mutex::new(String::new()));
    let (state, base_url) = (service.clone(), accounts.clone());
    let answer = move |request: &Request| {
        let asked = format!("{} {}", request.method, request.url.path());
        let mut service = state.lock().unwrap();
        service.asked.push(asked.clone());
        let ok = |body: Value| ResponseTemplate::new(200).set_body_json(body);
        match asked.as_str() {
            "GET /v1/accounts" => ok(json!({ "base_url": *base_url.lock().unwrap() })),
            BALANCES => ok(json!({
                "available": 10_000_000,
                "pools": [],
                "subscription_grant_30d": 0,
                "converted_30d": 0,
                "ever_converted": true,
                "terms_outstanding": service.outstanding,
                "terms_upcoming": service.upcoming,
            })),
            "GET /v1/models" => ok(json!({ "data": [{
                "id": MODEL,
                "context_length": 8192,
                "pricing": {
                    "per_prompt_token": { "value": 1, "scale_factor": 1 },
                    "per_completion_token": { "value": 1, "scale_factor": 1 },
                },
            }]})),
            "GET /v1/terms" => {
                let document = |name: &str| {
                    json!({ "document": name, "version": 5, "sha256": "c".repeat(64),
                            "url": format!("https://www.eidola.ai/{name}/") })
                };
                ok(json!({
                    "documents": [document("terms_of_service"), document("privacy_policy")],
                }))
            }
            ACCEPT => {
                let accepted: Value = serde_json::from_slice(&request.body).unwrap();
                let accepted = accepted["document"].as_str().unwrap();
                service.outstanding.retain(|d| *d != accepted);
                service.upcoming.retain(|t| t["document"] != accepted);
                ResponseTemplate::new(204)
            }
            _ => ResponseTemplate::new(404),
        }
    };
    let cert_dir = dir.path().join("certs");
    tinfoil_shim_mock::ensure_persistent_material(&cert_dir).unwrap();
    let measurement = [0x5a; 48];
    let (server, shim) = core.runtime().block_on(async {
        let server = MockServer::start().await;
        Mock::given(any()).respond_with(answer).mount(&server).await;
        let shim = tinfoil_shim_mock::start(tinfoil_shim_mock::ShimConfig {
            upstream_url: server.uri(),
            listen_addr: "127.0.0.1:0".parse().unwrap(),
            measurement: measurement.to_vec(),
            host_data: [0; 32],
            cert_dir,
            gpus: 0,
            extra_tls_names: Vec::new(),
            misbind: None,
        })
        .await
        .unwrap();
        (server, shim)
    });
    let port = shim.local_addr.port();
    *accounts.lock().unwrap() = format!("https://localhost:{port}");
    core.test_trust_tls_root(shim.tls_ca_der.clone());
    core.runtime().block_on(async {
        core.set_base_url("eidola", format!("https://127.0.0.1:{port}"))
            .await
            .unwrap();
        core.set_hardware_root_ca("eidola", pem(&shim.ark_der))
            .await
            .unwrap();
        core.set_hardware_intermediate_ca("eidola", pem(&shim.ask_der))
            .await
            .unwrap();
        core.trust_measurement(
            "eidola",
            hex::encode(measurement),
            hex::encode([0u8; 32]),
            format!("{:#x}", tinfoil_shim_mock::MOCK_GUEST_POLICY),
        )
        .await
        .unwrap();
        core.set_account_credentials(
            "eidola",
            "00000000-0000-0000-0000-000000000001".into(),
            "secret".into(),
        )
        .await
        .unwrap();
    });
    cx.update(eidola_mobile::ui::init);
    let stores = cx.update(|cx| Stores::new(Arc::new(core), Rc::new(NoShell::new()), cx));
    Phone {
        _probes: probes,
        service,
        stores,
        _shim: shim,
        _server: server,
        _dir: dir,
    }
}

fn pem(der: &[u8]) -> String {
    let b64 = base64::engine::general_purpose::STANDARD.encode(der);
    let lines: Vec<&str> = b64
        .as_bytes()
        .chunks(64)
        .map(|c| std::str::from_utf8(c).unwrap())
        .collect();
    format!(
        "-----BEGIN CERTIFICATE-----\n{}\n-----END CERTIFICATE-----\n",
        lines.join("\n")
    )
}

fn upcoming(document: &str, required_at: &str) -> Value {
    json!({ "document": document, "version": 5, "required_at": required_at })
}

/// What `window` shows, one entry per probe.
fn shown(window: AnyWindowHandle, cx: &mut TestAppContext) -> Vec<(String, ProbeEntry)> {
    let id = window.window_id().as_u64();
    clear_window(id);
    cx.update_window(window, |_, window, cx| {
        window.refresh();
        window.draw(cx).clear(cx);
    })
    .unwrap();
    window_entries(id)
}

fn entry(window: AnyWindowHandle, name: &str, cx: &mut TestAppContext) -> Option<ProbeEntry> {
    shown(window, cx)
        .into_iter()
        .find_map(|(n, entry)| (n == name).then_some(entry))
}

/// What the Settings list says under its Account row, as a screen reader
/// hears it.
fn account_detail(settings: AnyWindowHandle, cx: &mut TestAppContext) -> String {
    let tree = a11y::tree(cx, settings);
    let row = tree.probed("settings/account");
    row.aria["description"].as_str().unwrap().to_owned()
}

fn wait_for(window: AnyWindowHandle, name: &str, cx: &mut TestAppContext) -> ProbeEntry {
    let mut found = None;
    wait_until(cx, name, |cx| {
        found = entry(window, name, cx);
        found.is_some()
    });
    found.unwrap()
}

fn wait_until(
    cx: &mut TestAppContext,
    what: &str,
    mut done: impl FnMut(&mut TestAppContext) -> bool,
) {
    for _ in 0..1200 {
        cx.run_until_parked();
        if done(cx) {
            return;
        }
        std::thread::sleep(Duration::from_millis(25));
    }
    panic!("timed out waiting for {what}");
}

fn tap(window: AnyWindowHandle, name: &str, cx: &mut TestAppContext) {
    let e = wait_for(window, name, cx);
    VisualTestContext::from_window(window, cx).simulate_click(e.bounds.center(), Modifiers::none());
    cx.run_until_parked();
}

/// The account screen, and where it asked to go.
fn account_screen(
    phone: &Phone,
    cx: &mut TestAppContext,
) -> (AnyWindowHandle, Rc<RefCell<Vec<NavEvent>>>) {
    let went = Rc::new(RefCell::new(Vec::new()));
    let window = cx.add_window(|_, cx| AccountView::new(phone.stores.clone(), cx));
    let sink = went.clone();
    let view = window.root(cx).unwrap();
    cx.update(|cx| {
        cx.subscribe(&view, move |_, e: &NavEvent, _| sink.borrow_mut().push(*e))
            .detach();
    });
    (window.into(), went)
}

/// Agree on the page the account screen leads to, as a reader does.
fn agree(phone: &Phone, cx: &mut TestAppContext) {
    let window = cx.add_window(|window, cx| {
        OnboardingView::new(
            phone.stores.clone(),
            OnboardingStart::AcceptTerms,
            window,
            cx,
        )
    });
    let window = window.into();
    let link = wait_for(window, "onboarding/terms/terms-of-service", cx);
    assert!(link.label.contains("(version 5)"), "{}", link.label);
    tap(window, "onboarding/agree", cx);
    tap(window, "onboarding/cta/record-agreement", cx);
    wait_for(window, "onboarding/terms-recorded", cx);
}

/// **An account not refused yet is told quietly, with the date.** The note
/// names each document and its own date, leads to the agreement page, and
/// goes when the balance read that follows the agreement names nothing.
#[gpui::test]
fn a_dated_version_is_noted_until_it_is_agreed_to(cx: &mut TestAppContext) {
    let phone = phone(
        cx,
        Service {
            upcoming: vec![
                upcoming("terms_of_service", "2027-03-01T12:00:00Z"),
                upcoming("privacy_policy", "2027-01-15T12:00:00Z"),
            ],
            ..Service::default()
        },
    );
    let (window, went) = account_screen(&phone, cx);
    let note = wait_for(window, "account/terms/upcoming", cx);
    assert_eq!(note.role, Role::Label, "nothing is refused");
    let line = |name: &str, cx: &mut TestAppContext| entry(window, name, cx).unwrap().label;
    assert_eq!(
        line("account/terms/upcoming/terms-of-service", cx),
        "Terms of Service (version 5): acceptance required from Mar 1, 2027"
    );
    assert_eq!(
        line("account/terms/upcoming/privacy-policy", cx),
        "Privacy Policy (version 5): acceptance required from Jan 15, 2027"
    );
    assert!(entry(window, "account/terms", cx).is_none());

    // The screen's other read is over before the requests are counted.
    wait_until(cx, "the subscription read settles", |cx| {
        phone
            .stores
            .account
            .read_with(cx, |a, _| !a.subscription("eidola").is_loading())
    });
    // The Settings list says it, soonest first, asking nothing.
    let asked = phone.asked();
    let stores = phone.stores.clone();
    let settings = cx.add_window(|_, cx| SettingsView::new(stores, cx)).into();
    assert_eq!(
        account_detail(settings, cx),
        "New terms: acceptance required from Jan 15, 2027"
    );
    assert_eq!(phone.asked(), asked);

    tap(window, "account/terms/review", cx);
    assert_eq!(*went.borrow(), [NavEvent::To(Dest::AcceptTerms)]);
    let read = phone.service.lock().unwrap().asked(BALANCES);
    agree(&phone, cx);
    wait_until(cx, "the note goes", |cx| {
        entry(window, "account/terms/upcoming", cx).is_none()
    });
    assert!(entry(window, "account/terms/review", cx).is_none());
    assert_eq!(account_detail(settings, cx), "Account 00000000…");
    let service = phone.service.lock().unwrap();
    assert_eq!(service.asked(ACCEPT), 2, "both documents");
    assert_eq!(service.asked(BALANCES), read + 1, "one read, no polling");
}

/// **An account refused over its terms is told so, with the same way out**,
/// and it says nothing of a date that has passed.
#[gpui::test]
fn a_refused_account_is_told_until_it_agrees(cx: &mut TestAppContext) {
    let phone = phone(
        cx,
        Service {
            outstanding: vec!["terms_of_service"],
            ..Service::default()
        },
    );
    let (window, went) = account_screen(&phone, cx);
    assert_eq!(wait_for(window, "account/terms", cx).role, Role::Status);
    assert!(entry(window, "account/terms/upcoming", cx).is_none());
    let stores = phone.stores.clone();
    let settings = cx.add_window(|_, cx| SettingsView::new(stores, cx)).into();
    assert_eq!(
        account_detail(settings, cx),
        "New terms to accept before more credits can be converted or bought"
    );
    tap(window, "account/terms/review", cx);
    assert_eq!(*went.borrow(), [NavEvent::To(Dest::AcceptTerms)]);
    agree(&phone, cx);
    wait_until(cx, "the refusal goes", |cx| {
        entry(window, "account/terms", cx).is_none()
    });
}

/// An account with nothing to accept is told nothing.
#[gpui::test]
fn an_account_up_to_date_is_told_nothing(cx: &mut TestAppContext) {
    let phone = phone(cx, Service::default());
    let (window, _) = account_screen(&phone, cx);
    wait_for(window, "account/balance", cx);
    assert!(
        !shown(window, cx)
            .iter()
            .any(|(name, _)| name.starts_with("account/terms"))
    );
}

/// **Someone who never opens the account screen still hears of it, from the
/// balance read a turn makes before it converts.** The Settings line appears
/// on the screen already open, and learning it sends nothing: the turn's own
/// requests are all there are.
#[gpui::test]
fn a_turn_that_converts_puts_the_date_in_settings(cx: &mut TestAppContext) {
    let phone = phone(
        cx,
        Service {
            upcoming: vec![upcoming("terms_of_service", "2027-01-15T12:00:00Z")],
            ..Service::default()
        },
    );
    let stores = phone.stores.clone();
    let settings = cx.add_window(|_, cx| SettingsView::new(stores, cx)).into();
    let detail = |cx: &mut TestAppContext| account_detail(settings, cx);
    assert_eq!(detail(cx), "Account 00000000…");

    // The issuer publishes no key here, so the conversion itself fails after
    // the balance allowed it; the notice does not wait on it.
    let core = phone.stores.core.clone();
    core.runtime()
        .block_on(core.chat("Hello".into(), MODEL.into(), None))
        .expect_err("nothing can be issued");
    let turn = phone.asked();
    let read = turn.iter().position(|a| a == BALANCES).expect("a read");
    assert!(
        turn[read..].contains(&"GET /v1/keys".to_string()),
        "the turn went on to convert: {turn:?}"
    );

    wait_until(cx, "the Settings line", |cx| {
        detail(cx) == "New terms: acceptance required from Jan 15, 2027"
    });
    // Long enough for a request the signal led to, were there one.
    std::thread::sleep(Duration::from_millis(500));
    cx.run_until_parked();
    assert_eq!(phone.asked(), turn, "learning it asked for nothing");
    assert_eq!(turn.iter().filter(|a| *a == BALANCES).count(), 1);
}
