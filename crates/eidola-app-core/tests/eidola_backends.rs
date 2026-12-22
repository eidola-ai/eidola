//! **Two Eidola backends in one profile never share a wallet, an account, a
//! key or a client.** Each test adds a gateway beside the seeded `eidola` row
//! through the registry (`chat_harness::add_gateway`, `AppCore::add_backend`),
//! each reaching a mock gateway of its own, and drives both through the real
//! chat path: a turn at one backend
//! spends only that backend's credentials, the provisioner counts and issues
//! for one backend at a time, a lost issuance and a stranded hold are
//! recovered only at the backend they belong to, and a write to one
//! backend's row forgets only that backend's prefix-cache keys and retires
//! only its pooled clients.
//!
//! The two accounts are given the **same** id and secret, so nothing but the
//! backend tells their rows apart: a filter by account alone would let one
//! backend's issuance be retried at the other.

mod chat_harness;

use chat_harness::{
    KeyWindow, MODEL, MockConfig, MockServer, RefundMode, add_gateway, core_for, start,
    supported_prompt_cache, with_account,
};
use eidola_app_core::changes::{Change, ChangeEvent};
use eidola_app_core::error::AppError;
use eidola_app_core::{
    AppCore, BackendKind, DEFAULT_ALLOCATION_CREDITS, ModelRef, NewBackend, ProvisionOutcome,
    TransportSetting, parse_model_ref, qualified_model_id,
};
use eidola_common::issuer_calendar::IssuerCalendar;

const OTHER: &str = "gateway-2";
const WEEK_SECS: i64 = 7 * 86_400;

fn run<F>(f: F)
where
    F: FnOnce() + Send + 'static,
{
    std::thread::spawn(f).join().unwrap();
}

/// A config whose current issuer key is halfway through its issuing window.
///
/// **One calendar for every mock in this binary**, drawn once: the core checks
/// every gateway's keys against the one calendar it was given (its first
/// mock's), and a calendar drawn from the clock at each call is anchored a
/// second later for every second between two calls, so a second mock started
/// across a second boundary listed keys off the core's calendar. Half an epoch
/// from either edge, it stays mid-epoch for the life of any run.
fn mid_epoch() -> MockConfig {
    static CALENDAR: std::sync::OnceLock<IssuerCalendar> = std::sync::OnceLock::new();
    let calendar = *CALENDAR.get_or_init(|| {
        let now = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_secs() as i64;
        KeyWindow::epoch_ending_at(now + WEEK_SECS / 2, WEEK_SECS as u64).1
    });
    MockConfig {
        issuer_calendar: Some(calendar),
        ..MockConfig::default()
    }
}

/// The seeded `eidola` backend on mock `a`, and [`OTHER`] beside it on mock
/// `b`, each built from its own config.
fn two_backends(
    a: MockConfig,
    b: MockConfig,
) -> (MockServer, MockServer, AppCore, tempfile::TempDir) {
    let (mock_a, core, dir) = core_for(a);
    let mock_b = core.runtime().block_on(start(b));
    add_gateway(&core, OTHER, &mock_b.base_url);
    (mock_a, mock_b, core, dir)
}

/// The account `with_account` links to `eidola`, linked to [`OTHER`] too.
fn with_other_account(core: &AppCore) {
    core.runtime()
        .block_on(core.set_account_credentials(
            OTHER,
            "00000000-0000-0000-0000-000000000001".into(),
            "mock-secret".into(),
        ))
        .expect("the other backend's account");
}

fn on_other() -> String {
    format!("{MODEL}@{OTHER}")
}

fn active(core: &AppCore, backend: &str) -> Vec<(String, i64)> {
    core.runtime()
        .block_on(core.wallet_credentials(backend))
        .expect("credentials")
        .into_iter()
        .map(|c| (c.nonce, c.credits))
        .collect()
}

/// **A turn at one backend spends only that backend's credentials.** The
/// default backend holds a credential that would pay; the other holds none
/// and has no account, so a turn there is refused for want of an account,
/// the credential untouched and nothing sent to either gateway's completion
/// endpoint. With an account of its own, the other backend issues and spends
/// its own, and the default backend's credential is still as it was.
#[test]
fn a_turn_spends_only_its_own_backends_credentials() {
    run(|| {
        let (mock_a, mock_b, core, _dir) = two_backends(mid_epoch(), mid_epoch());
        with_account(&core);
        core.runtime()
            .block_on(core.account_allocate("eidola", 100_000))
            .expect("a credential at the default backend");
        let ours = active(&core, "eidola");
        assert_eq!(ours.len(), 1);

        let refused = core
            .runtime()
            .block_on(core.chat("hello".into(), on_other(), None));
        assert!(
            matches!(refused, Err(AppError::NoAccount)),
            "a turn at a backend with no credentials or account: {refused:?}"
        );
        assert_eq!(
            active(&core, "eidola"),
            ours,
            "another backend's credential moved"
        );
        assert_eq!((mock_a.chat_hits(), mock_b.chat_hits()), (0, 0));

        with_other_account(&core);
        core.runtime()
            .block_on(core.chat("hello".into(), on_other(), None))
            .expect("a turn paid at the other backend");
        assert_eq!(mock_b.chat_hits(), 1);
        assert_eq!(mock_b.issuance_debits(), 1, "it issued its own");
        assert_eq!(mock_a.chat_hits(), 0);
        assert_eq!(mock_a.issuance_debits(), 1);
        assert_eq!(active(&core, "eidola"), ours);
        let theirs = core
            .runtime()
            .block_on(core.wallet_lifecycle(OTHER))
            .unwrap();
        assert!(
            theirs
                .iter()
                .all(|c| !ours.iter().any(|(n, _)| *n == c.nonce)),
            "the other backend's wallet lists the default one's credential"
        );

        // And back: the default backend's turn spends its own credential.
        core.runtime()
            .block_on(core.chat("hello".into(), MODEL.into(), None))
            .expect("a turn at the default backend");
        assert_eq!((mock_a.chat_hits(), mock_b.chat_hits()), (1, 1));
        assert_eq!(mock_b.issuance_debits(), 1);
        assert_ne!(active(&core, "eidola"), ours, "it spent its own");
    });
}

/// **The provisioner's buffer is one backend's.** The default backend holds
/// a whole allocation, well past the threshold; the other has spent lately
/// and holds little. A pass for the other backend counts only its own and
/// issues there; the default backend's pass finds itself covered.
#[test]
fn the_provisioner_counts_and_issues_for_one_backend_at_a_time() {
    run(|| {
        let config = mid_epoch();
        let (mock_a, mock_b, core, _dir) = two_backends(config.clone(), config);
        with_account(&core);
        with_other_account(&core);
        core.runtime()
            .block_on(core.account_allocate("eidola", DEFAULT_ALLOCATION_CREDITS))
            .expect("a full allocation at the default backend");
        core.runtime()
            .block_on(core.account_allocate(OTHER, 100_000))
            .expect("a small one at the other");
        core.runtime()
            .block_on(core.chat("hello".into(), on_other(), None))
            .expect("the other backend spends");
        let (debits_a, debits_b) = (mock_a.issuance_debits(), mock_b.issuance_debits());

        let outcome = core
            .runtime()
            .block_on(core.test_provision_once(OTHER))
            .expect("a pass");
        assert!(
            matches!(outcome, ProvisionOutcome::Issued { .. }),
            "the default backend's credits counted toward the other's buffer: {outcome:?}"
        );
        assert_eq!(mock_b.issuance_debits(), debits_b + 1);
        assert_eq!(
            mock_a.issuance_debits(),
            debits_a,
            "nothing asked of the default"
        );
        assert_eq!(
            core.runtime()
                .block_on(core.test_provision_once("eidola"))
                .expect("a pass"),
            ProvisionOutcome::Idle,
            "the default backend has not spent, whatever the other did"
        );
        assert_eq!(mock_a.issuance_debits(), debits_a);
    });
}

/// **A lost issuance is asked for again only at its own backend.** The other
/// backend's conversion loses its answer; recovery at the default backend
/// finds nothing to ask and sends nothing, though the account is the same;
/// recovery at the other backend recovers it there.
#[test]
fn a_pending_issuance_is_recovered_only_at_its_own_backend() {
    run(|| {
        let (mock_a, mock_b, core, _dir) = two_backends(mid_epoch(), mid_epoch());
        with_account(&core);
        with_other_account(&core);
        mock_b.issuance_knobs().lose_next(1);
        core.runtime()
            .block_on(core.account_allocate(OTHER, 100_000))
            .expect_err("the answer is lost");
        core.test_set_issuance_settle_age(std::time::Duration::ZERO);
        let requests_a = mock_a.issuance_requests();

        let here = core
            .runtime()
            .block_on(core.recover_pending_issuances("eidola"))
            .expect("recovery");
        assert!(
            here.recovered.is_empty() && here.waiting + here.unresolved == 0,
            "the default backend saw the other's issuance: {here:?}"
        );
        assert_eq!(
            mock_a.issuance_requests(),
            requests_a,
            "it was sent to the wrong gateway"
        );

        let there = core
            .runtime()
            .block_on(core.recover_pending_issuances(OTHER))
            .expect("recovery");
        assert_eq!(there.recovered.len(), 1);
        assert_eq!(mock_b.issuance_debits(), 1, "recovered, not debited twice");
        assert_eq!(active(&core, OTHER).len(), 1);
        assert!(active(&core, "eidola").is_empty());
    });
}

/// **A stranded hold is asked for again only at its own backend.** A turn at
/// the other backend leaves its hold in flight (its gateway answers its first
/// recovery provisionally); recovery at the default backend finds no hold
/// and sends no recovery; recovery at the other settles it.
#[test]
fn a_stranded_hold_is_recovered_only_at_its_own_backend() {
    run(|| {
        let (mock_a, mock_b, core, _dir) = two_backends(
            mid_epoch(),
            MockConfig {
                refund: RefundMode::ProvisionalFirst(1),
                ..mid_epoch()
            },
        );
        with_account(&core);
        with_other_account(&core);
        let _ = core
            .runtime()
            .block_on(core.chat("hello".into(), on_other(), None));
        let spending = core
            .runtime()
            .block_on(core.wallet_spending_credentials(OTHER))
            .unwrap();
        assert_eq!(spending.len(), 1, "the hold is left in flight");
        let recoveries_b = mock_b.refund_hits();

        let here = core
            .runtime()
            .block_on(core.recover_spending_credentials("eidola"))
            .expect("recovery");
        assert!(
            here.is_empty(),
            "the default backend recovered another's hold"
        );
        assert_eq!(
            mock_a.refund_hits(),
            0,
            "a recovery went to the wrong gateway"
        );
        assert_eq!(mock_b.refund_hits(), recoveries_b);

        let there = core
            .runtime()
            .block_on(core.recover_spending_credentials(OTHER))
            .expect("recovery");
        assert_eq!(there, vec![spending[0].nonce.clone()]);
        assert!(
            core.runtime()
                .block_on(core.wallet_spending_credentials(OTHER))
                .unwrap()
                .is_empty()
        );
    });
}

/// **A write to one backend's row forgets only that backend's keys and
/// retires only its clients.** Both backends declare a prefix cache and each
/// answers a lineage of its own; moving the default backend's endpoint
/// forgets its lineage's key and retires its pooled client, and the other
/// backend's key and client stand.
#[test]
fn a_backends_write_forgets_only_its_keys_and_clients() {
    run(|| {
        let keyed = || MockConfig {
            declared_prompt_cache: Some(supported_prompt_cache()),
            ..mid_epoch()
        };
        let (mock_a, _mock_b, core, _dir) = two_backends(keyed(), keyed());
        with_account(&core);
        with_other_account(&core);
        core.test_hold_cache_clock();
        let ours = core
            .runtime()
            .block_on(core.chat("hello".into(), MODEL.into(), None))
            .expect("a keyed turn at the default backend")
            .space_id;
        let theirs = core
            .runtime()
            .block_on(core.chat("hello".into(), on_other(), None))
            .expect("a keyed turn at the other")
            .space_id;
        let spaces = |core: &AppCore| -> Vec<String> {
            let mut rows: Vec<String> = core
                .runtime()
                .block_on(core.test_prefix_cache_lineages())
                .unwrap()
                .into_iter()
                .map(|(space, ..)| space)
                .collect();
            rows.sort();
            rows
        };
        let pooled = |core: &AppCore| -> Vec<String> {
            let mut rows: Vec<String> = core
                .test_pooled_clients()
                .into_iter()
                .map(|(space, ..)| space)
                .collect();
            rows.sort();
            rows
        };
        let mut both = vec![ours.clone(), theirs.clone()];
        both.sort();
        assert_eq!(spaces(&core), both, "each lineage holds a key");
        assert_eq!(pooled(&core), both, "and a client");

        // The same gateway, by another spelling: another trust domain.
        let moved = mock_a.base_url.replace("127.0.0.1", "localhost");
        assert_ne!(moved, mock_a.base_url);
        core.runtime()
            .block_on(core.set_base_url("eidola", moved))
            .expect("the default backend moves");
        assert_eq!(spaces(&core), vec![theirs.clone()]);
        assert_eq!(pooled(&core), vec![theirs]);
    });
}

/// **Nothing is sent to a removed backend.** Its account and wallet stay in
/// the database (they may hold the only copy of a secret, and its credentials
/// can be listed), but no account call, issuance or recovery resolves its
/// configuration any more.
#[test]
fn a_removed_backend_is_sent_nothing() {
    run(|| {
        let (_mock_a, mock_b, core, _dir) = two_backends(mid_epoch(), mid_epoch());
        with_other_account(&core);
        core.runtime()
            .block_on(core.account_allocate(OTHER, 100_000))
            .expect("a credential there");
        let (requests, chats) = (mock_b.issuance_requests(), mock_b.chat_hits());
        core.runtime()
            .block_on(core.remove_backend_keeping_holdings(OTHER.into()))
            .expect("removed");

        for refused in [
            core.runtime()
                .block_on(core.account_balances(OTHER))
                .map(|_| ()),
            core.runtime()
                .block_on(core.account_allocate(OTHER, 100_000))
                .map(|_| ()),
            core.runtime()
                .block_on(core.current_terms(OTHER))
                .map(|_| ()),
        ] {
            assert!(
                matches!(refused, Err(AppError::NotConfigured { .. })),
                "a removed backend was asked: {refused:?}"
            );
        }
        assert_eq!(
            (mock_b.issuance_requests(), mock_b.chat_hits()),
            (requests, chats)
        );
        assert_eq!(active(&core, OTHER).len(), 1, "its wallet is kept");
        assert!(
            core.runtime()
                .block_on(core.account_state(OTHER))
                .unwrap()
                .has_account(),
            "its account is kept"
        );
    });
}

/// **A disabled gateway is sent nothing — not even a recovery.** The other
/// backend holds an account, a credential, a hold left in flight and an
/// issuance whose answer was lost; once it is disabled, every door that would
/// reach it (the account reads, the terms, the catalog, a conversion, a
/// recovery of either kind, a provisioner pass, a turn) is refused before a
/// client is built, and its server accepts no connection at all. Enabled
/// again, its in-flight credentials come back.
#[test]
fn a_disabled_gateway_is_sent_nothing_until_it_is_enabled() {
    run(|| {
        let (_mock_a, mock_b, core, _dir) = two_backends(
            mid_epoch(),
            MockConfig {
                refund: RefundMode::ProvisionalFirst(1),
                ..mid_epoch()
            },
        );
        with_account(&core);
        with_other_account(&core);
        let _ = core
            .runtime()
            .block_on(core.chat("hello".into(), on_other(), None));
        assert_eq!(
            core.runtime()
                .block_on(core.wallet_spending_credentials(OTHER))
                .unwrap()
                .len(),
            1,
            "a hold is left in flight"
        );
        mock_b.issuance_knobs().lose_next(1);
        core.runtime()
            .block_on(core.account_allocate(OTHER, 100_000))
            .expect_err("the answer is lost");
        core.test_set_issuance_settle_age(std::time::Duration::ZERO);

        core.runtime()
            .block_on(core.set_backend_enabled(OTHER.into(), false))
            .expect("disabled");
        let quiet = mock_b.connections();
        let rt = core.runtime();
        let disabled = |r: Result<(), AppError>, what: &str| {
            assert!(
                matches!(&r, Err(AppError::BackendDisabled { backend }) if backend == OTHER),
                "{what}: {r:?}"
            );
        };
        disabled(
            rt.block_on(core.account_balances(OTHER)).map(|_| ()),
            "balances",
        );
        disabled(
            rt.block_on(core.account_prices(OTHER)).map(|_| ()),
            "prices",
        );
        disabled(
            rt.block_on(core.account_subscription(OTHER)).map(|_| ()),
            "subscription",
        );
        disabled(rt.block_on(core.current_terms(OTHER)).map(|_| ()), "terms");
        disabled(
            rt.block_on(core.backend_models(OTHER.into())).map(|_| ()),
            "the catalog",
        );
        disabled(
            rt.block_on(core.account_allocate(OTHER, 100_000))
                .map(|_| ()),
            "a conversion",
        );
        disabled(
            rt.block_on(core.recover_spending_credentials(OTHER))
                .map(|_| ()),
            "a stranded hold's recovery",
        );
        disabled(
            rt.block_on(core.recover_pending_issuances(OTHER))
                .map(|_| ()),
            "a lost issuance's retry",
        );
        assert_eq!(
            rt.block_on(core.test_provision_once(OTHER))
                .expect("a pass"),
            ProvisionOutcome::BackendDisabled
        );
        assert!(
            rt.block_on(core.chat("hello".into(), on_other(), None))
                .is_err(),
            "a turn there is refused"
        );
        assert!(
            rt.block_on(core.eidola_trust(OTHER)).is_ok(),
            "its trust is still read, locally"
        );
        assert_eq!(
            mock_b.connections(),
            quiet,
            "the disabled gateway's server accepted a connection"
        );

        // An OpenAI-compatible server, disabled, the same.
        let provider = rt.block_on(start(mid_epoch()));
        rt.block_on(core.add_backend(NewBackend {
            id: "provider".into(),
            kind: BackendKind::OpenAi,
            display_name: String::new(),
            base_url: Some(provider.base_url.clone()),
            api_key: None,
            model_overrides: None,
        }))
        .expect("add a provider");
        rt.block_on(core.set_backend_enabled("provider".into(), false))
            .expect("disabled");
        assert!(
            matches!(
                rt.block_on(core.backend_models("provider".into())),
                Err(AppError::BackendDisabled { .. })
            ),
            "a disabled provider's catalog"
        );
        assert_eq!(provider.connections(), 0, "the provider was sent nothing");

        rt.block_on(core.set_backend_enabled(OTHER.into(), true))
            .expect("enabled again");
        assert_eq!(
            rt.block_on(core.recover_spending_credentials(OTHER))
                .expect("recovery")
                .len(),
            1,
            "the hold comes back once it is on"
        );
        assert_eq!(
            rt.block_on(core.recover_pending_issuances(OTHER))
                .expect("recovery")
                .recovered
                .len(),
            1,
            "and so does the lost issuance"
        );
        assert!(mock_b.connections() > quiet);
    });
}

/// **Account setup turns a disabled gateway on for itself, and off again
/// when left without an account** — the one rule every surface's setup goes
/// through (`enter_account_setup` / `leave_account_setup`), with each step
/// ticketed when the reader takes it, so the reader's order wins over the
/// order the steps arrive in.
#[test]
fn account_setup_turns_a_disabled_gateway_on_and_off_again() {
    run(|| {
        let (_mock_a, mock_b, core, _dir) = two_backends(mid_epoch(), mid_epoch());
        let rt = core.runtime();
        let enabled = |core: &AppCore| {
            core.runtime()
                .block_on(core.list_backends())
                .unwrap()
                .iter()
                .any(|b| b.id == OTHER && b.enabled)
        };
        let off = |core: &AppCore| {
            core.runtime()
                .block_on(core.set_backend_enabled(OTHER.into(), false))
                .unwrap()
        };
        off(&core);

        // Entered, read, left: on for the read, off again after.
        let t = core.account_setup_ticket();
        assert!(rt.block_on(core.enter_account_setup(OTHER, t)).unwrap());
        assert!(enabled(&core), "setup turned it on");
        let quiet = mock_b.connections();
        let _ = rt.block_on(core.current_terms(OTHER));
        assert!(mock_b.connections() > quiet, "the terms read reached it");
        rt.block_on(core.leave_account_setup(OTHER, core.account_setup_ticket()))
            .unwrap();
        assert!(!enabled(&core), "left with no account: off again");
        // Leaving twice is leaving once.
        rt.block_on(core.leave_account_setup(OTHER, core.account_setup_ticket()))
            .unwrap();
        assert!(!enabled(&core));

        // The reader left before the enter arrived: the enter is superseded.
        let entered = core.account_setup_ticket();
        let left = core.account_setup_ticket();
        rt.block_on(core.leave_account_setup(OTHER, left)).unwrap();
        assert!(
            !rt.block_on(core.enter_account_setup(OTHER, entered))
                .unwrap()
        );
        assert!(!enabled(&core), "a late enter does not turn it on");

        // Left while the enable was being written: the leave follows it.
        let (entered, left) = (core.account_setup_ticket(), core.account_setup_ticket());
        let (a, b) = rt.block_on(async {
            tokio::join!(
                core.enter_account_setup(OTHER, entered),
                core.leave_account_setup(OTHER, left)
            )
        });
        a.unwrap();
        b.unwrap();
        assert!(!enabled(&core), "the leave wins, whichever ran first");

        // Left while a read was in flight: nothing late turns it back on.
        let t = core.account_setup_ticket();
        rt.block_on(core.enter_account_setup(OTHER, t)).unwrap();
        let left = core.account_setup_ticket();
        let (_, b) = rt.block_on(async {
            tokio::join!(
                core.current_terms(OTHER),
                core.leave_account_setup(OTHER, left)
            )
        });
        b.unwrap();
        assert!(!enabled(&core), "left during the read: off");

        // An account linked after a leave turned it off: back on, since the
        // account is for it.
        let t = core.account_setup_ticket();
        rt.block_on(core.enter_account_setup(OTHER, t)).unwrap();
        rt.block_on(core.leave_account_setup(OTHER, core.account_setup_ticket()))
            .unwrap();
        assert!(!enabled(&core));
        with_other_account(&core);
        assert!(
            enabled(&core),
            "the account that came of the setup turns it on"
        );

        // With an account, leaving leaves it on.
        off(&core);
        let t = core.account_setup_ticket();
        assert!(rt.block_on(core.enter_account_setup(OTHER, t)).unwrap());
        rt.block_on(core.leave_account_setup(OTHER, core.account_setup_ticket()))
            .unwrap();
        assert!(enabled(&core), "an account leaves it on");

        // A setup entered while it is on turns nothing on, so leaving turns
        // nothing off.
        rt.block_on(core.reset_account(OTHER)).unwrap();
        let t = core.account_setup_ticket();
        assert!(!rt.block_on(core.enter_account_setup(OTHER, t)).unwrap());
        rt.block_on(core.leave_account_setup(OTHER, core.account_setup_ticket()))
            .unwrap();
        assert!(enabled(&core), "it was on before the setup, and stays on");
    });
}

/// **A link waiting on its check is not an account.** The credentials are
/// written only once the gateway answers for them
/// (`link_verified_account`), so a setup left while the check is out sees no
/// account and turns the gateway off; a check that passes afterwards links
/// the account and turns it back on, one that fails leaves it off and the
/// profile without them. A refused check with no leave yet writes nothing,
/// and the leave that follows turns the gateway off.
#[test]
fn a_link_waiting_on_its_check_is_not_an_account() {
    for refused in [false, true] {
        run(move || {
            let (_mock_a, _mock_b, core, _dir) = two_backends(
                mid_epoch(),
                MockConfig {
                    balances_refused: refused,
                    // Long enough that the leave lands while the check is out.
                    balances_delay: std::time::Duration::from_millis(300),
                    ..mid_epoch()
                },
            );
            let rt = core.runtime();
            let enabled = |core: &AppCore| {
                core.runtime()
                    .block_on(core.list_backends())
                    .unwrap()
                    .iter()
                    .any(|b| b.id == OTHER && b.enabled)
            };
            let linked = |core: &AppCore| {
                core.runtime()
                    .block_on(core.account_state(OTHER))
                    .unwrap()
                    .has_account()
            };
            let link = || {
                core.link_verified_account(
                    OTHER,
                    "00000000-0000-0000-0000-000000000001".into(),
                    "mock-secret".into(),
                )
            };
            rt.block_on(core.set_backend_enabled(OTHER.into(), false))
                .unwrap();

            // Left while the check is out.
            let t = core.account_setup_ticket();
            rt.block_on(core.enter_account_setup(OTHER, t)).unwrap();
            let left = core.account_setup_ticket();
            let (checked, gone) = rt.block_on(async {
                tokio::join!(link(), async {
                    tokio::time::sleep(std::time::Duration::from_millis(50)).await;
                    let gone = core.leave_account_setup(OTHER, left).await;
                    // The check is still out: no account yet, so it is off.
                    let off = !core
                        .list_backends()
                        .await
                        .unwrap()
                        .iter()
                        .any(|b| b.id == OTHER && b.enabled);
                    (gone, off)
                })
            });
            let (gone, off_while_checking) = gone;
            gone.unwrap();
            assert!(
                off_while_checking,
                "a link waiting on its check is not an account"
            );
            assert_eq!(
                checked.is_ok(),
                linked(&core),
                "linked exactly when it checked out"
            );
            assert_eq!(
                enabled(&core),
                linked(&core),
                "refused={refused}: on with the account, off without one"
            );
            if refused {
                assert!(!linked(&core), "a refused pair is never written");
            }

            // Refused or not, with no leave yet: then the leave.
            if linked(&core) {
                rt.block_on(core.reset_account(OTHER)).unwrap();
                rt.block_on(core.set_backend_enabled(OTHER.into(), false))
                    .unwrap();
            }
            let t = core.account_setup_ticket();
            rt.block_on(core.enter_account_setup(OTHER, t)).unwrap();
            let checked = rt.block_on(link());
            assert_eq!(checked.is_ok(), !refused);
            assert_eq!(linked(&core), !refused);
            rt.block_on(core.leave_account_setup(OTHER, core.account_setup_ticket()))
                .unwrap();
            assert_eq!(
                enabled(&core),
                !refused,
                "refused={refused}: left after the check, on only with the account"
            );
        });
    }
}

/// **Removing a backend the catalog describes tells the roster's surfaces**,
/// since the notices of a participant on it stop applying; a backend write
/// that leaves which backends the catalog describes as it was does not.
#[test]
fn removing_a_described_backend_tells_the_roster() {
    use eidola_app_core::changes::Change;
    run(|| {
        let (_mock_a, mock_b, core, _dir) = two_backends(mid_epoch(), mid_epoch());
        let mut rx = core.subscribe_changes();
        let drain =
            |rx: &mut tokio::sync::broadcast::Receiver<eidola_app_core::changes::ChangeEvent>| {
                let mut out = Vec::new();
                while let Ok(event) = rx.try_recv() {
                    out.push(event.change);
                }
                out
            };
        core.runtime()
            .block_on(core.set_base_url(OTHER, mock_b.base_url.replace("127.0.0.1", "localhost")))
            .expect("a write that leaves it described");
        assert_eq!(drain(&mut rx), vec![Change::Backends]);
        core.runtime()
            .block_on(core.remove_backend(OTHER.into()))
            .expect("removed");
        let changes = drain(&mut rx);
        assert!(
            changes.contains(&Change::Participants),
            "a removal the catalog's notices depend on went unannounced: {changes:?}"
        );
    });
}

/// **An added gateway starts on this build's pins, follows the profile's
/// transport, and is spelled qualified; the seeded row keeps its
/// protections.** Only the URL it was added with is an override; its
/// measurements and certificates are the compiled-in ones, each overridable
/// on its own row; it takes no API key; its models are `<ref>@<id>`, pins
/// included, while the bare spelling stays the seeded row's, which cannot be
/// removed, re-added or shadowed by an id of its own.
#[test]
fn an_added_gateway_starts_on_the_builds_pins_and_is_spelled_qualified() {
    run(|| {
        let (_mock_a, mock_b, core, _dir) = two_backends(mid_epoch(), mid_epoch());
        let trust = core.runtime().block_on(core.eidola_trust(OTHER)).unwrap();
        assert!(trust.base_url_is_override);
        assert_eq!(trust.base_url, mock_b.base_url);
        assert!(!trust.trusted_measurements_are_override);
        assert!(!trust.has_hardware_root_ca && !trust.has_hardware_intermediate_ca);
        let listed = core.runtime().block_on(core.list_backends()).unwrap();
        let ids: Vec<&str> = listed.iter().map(|b| b.id.as_str()).collect();
        assert_eq!(ids, ["eidola", "local", OTHER], "the built-ins first");
        let row = listed.iter().find(|b| b.id == OTHER).unwrap();
        assert_eq!(row.kind, BackendKind::Eidola);
        assert_eq!(row.transport, TransportSetting::Default);
        assert!(!row.has_api_key && row.model_overrides.is_none());

        // With no URL at all it is the compiled-in gateway, by another name.
        let mut rx = core.subscribe_changes();
        let pinned = add_gateway_without_url(&core, "gateway-3");
        assert_eq!(
            changes(&mut rx),
            vec![Change::Backends, Change::Participants],
            "a described gateway's arrival tells the roster"
        );
        assert_eq!(pinned.base_url, None);
        let trust = core
            .runtime()
            .block_on(core.eidola_trust("gateway-3"))
            .unwrap();
        assert!(!trust.base_url_is_override);
        assert_eq!(trust.base_url, trust.base_url_pin);

        let refused = |new: NewBackend| core.runtime().block_on(core.add_backend(new));
        let gateway = |id: &str| NewBackend {
            id: id.into(),
            kind: BackendKind::Eidola,
            display_name: String::new(),
            base_url: None,
            api_key: None,
            model_overrides: None,
        };
        for (new, what) in [
            (gateway("eidola"), "the seeded id"),
            (gateway(OTHER), "a live id"),
            (
                NewBackend {
                    api_key: Some("k".into()),
                    ..gateway("gateway-4")
                },
                "an API key",
            ),
            (
                NewBackend {
                    base_url: Some("ftp://x".into()),
                    ..gateway("gateway-4")
                },
                "a URL that is not http(s)",
            ),
        ] {
            assert!(
                matches!(refused(new), Err(AppError::Config { .. })),
                "{what} was accepted"
            );
        }
        assert_eq!(changes(&mut rx), vec![], "a refusal announced something");
        assert!(matches!(
            core.runtime()
                .block_on(core.remove_backend("eidola".into())),
            Err(AppError::Config { .. })
        ));
        assert!(matches!(
            core.runtime()
                .block_on(core.remove_backend_keeping_holdings("eidola".into())),
            Err(AppError::Config { .. })
        ));

        assert_eq!(parse_model_ref(MODEL).backend_id, "eidola");
        assert_eq!(qualified_model_id(MODEL, OTHER), on_other());
        let pin = format!("{MODEL}@sha256:{}", "1".repeat(64));
        assert_eq!(qualified_model_id(&pin, OTHER), format!("{pin}@{OTHER}"));
        assert_eq!(
            parse_model_ref(&format!("{pin}@{OTHER}")),
            ModelRef {
                backend_id: OTHER.into(),
                model: pin.clone(),
            }
        );
        assert_eq!(parse_model_ref(&pin).backend_id, "eidola");
    });
}

fn add_gateway_without_url(core: &AppCore, id: &str) -> eidola_app_core::BackendInfo {
    core.runtime()
        .block_on(core.add_backend(NewBackend {
            id: id.into(),
            kind: BackendKind::Eidola,
            display_name: String::new(),
            base_url: None,
            api_key: None,
            model_overrides: None,
        }))
        .expect("added")
}

/// **A gateway holding an account or credentials is removed only when the
/// caller says it knows, and comes back with them only as it was.** The plain
/// removal is refused, typed, naming what it holds, and writes nothing; the
/// explicit one removes it with its account and wallet kept; adding the id
/// again is refused (they are not handed to a new configuration), and
/// restoring it brings back its configuration, account and wallet, whose
/// credential then pays a turn there again.
#[test]
fn a_gateway_holding_an_account_is_removed_only_when_asked_and_restored_whole() {
    run(|| {
        let (mock_a, mock_b, core, _dir) = two_backends(mid_epoch(), mid_epoch());
        with_other_account(&core);
        let held = core.runtime().block_on(core.remove_backend(OTHER.into()));
        let Err(AppError::BackendHeld { backend, holdings }) = held else {
            panic!("an account's backend was removed unasked: {held:?}");
        };
        assert_eq!(backend, OTHER);
        assert!(holdings.account && holdings.wallet_rows == 0);
        core.runtime()
            .block_on(core.account_allocate(OTHER, 100_000))
            .expect("a credential there");
        let held = core.runtime().block_on(core.remove_backend(OTHER.into()));
        let Err(AppError::BackendHeld { holdings, .. }) = held else {
            panic!("{held:?}");
        };
        assert_eq!(holdings.active_credits, 100_000);
        assert!(listed(&core, OTHER), "a refused removal removed it");
        let wallet = active(&core, OTHER);

        let mut rx = core.subscribe_changes();
        core.runtime()
            .block_on(core.remove_backend_keeping_holdings(OTHER.into()))
            .expect("removed, knowingly");
        assert_eq!(
            changes(&mut rx),
            vec![Change::Backends, Change::Participants, Change::Proxy]
        );
        assert!(!listed(&core, OTHER));
        assert_eq!(active(&core, OTHER), wallet, "its wallet is kept");

        let again = core.runtime().block_on(core.add_backend(NewBackend {
            id: OTHER.into(),
            kind: BackendKind::Eidola,
            display_name: String::new(),
            base_url: Some(mock_a.base_url.clone()),
            api_key: None,
            model_overrides: None,
        }));
        assert!(
            matches!(again, Err(AppError::BackendRestorable { ref holdings, .. }) if holdings.account),
            "a removed gateway's account went to a new configuration: {again:?}"
        );
        assert!(!listed(&core, OTHER));
        assert!(matches!(
            core.runtime()
                .block_on(core.restore_backend("eidola".into())),
            Err(AppError::NotConfigured { .. })
        ));

        let restored = core
            .runtime()
            .block_on(core.restore_backend(OTHER.into()))
            .expect("restored");
        assert_eq!(
            changes(&mut rx),
            vec![Change::Backends, Change::Participants],
            "a described gateway's return tells the roster"
        );
        assert_eq!(restored.base_url.as_deref(), Some(mock_b.base_url.as_str()));
        assert_eq!(active(&core, OTHER), wallet);
        assert!(
            core.runtime()
                .block_on(core.account_state(OTHER))
                .unwrap()
                .has_account()
        );
        let (debits_b, chats_a) = (mock_b.issuance_debits(), mock_a.chat_hits());
        core.runtime()
            .block_on(core.chat("hello".into(), on_other(), None))
            .expect("its credential pays again, at its own gateway");
        assert_eq!(mock_b.issuance_debits(), debits_b, "no new issuance");
        assert_eq!(mock_a.chat_hits(), chats_a);
        assert_ne!(active(&core, OTHER), wallet, "it spent its own");
    });
}

/// **A gateway holding nothing is removed plainly and revived afresh.** No
/// account, no wallet: the plain removal goes through, and adding the id
/// again takes the new configuration — nothing of the old one is anyone's.
#[test]
fn a_gateway_holding_nothing_is_removed_plainly_and_revived_afresh() {
    run(|| {
        let (mock_a, _mock_b, core, _dir) = two_backends(mid_epoch(), mid_epoch());
        core.runtime()
            .block_on(core.set_domain_separator(
                OTHER,
                Some("ACT-v1:eidola:inference:staging:2026-03-05".into()),
            ))
            .expect("a separator of its own");
        core.runtime()
            .block_on(core.remove_backend(OTHER.into()))
            .expect("nothing held");
        let revived = add_gateway(&core, OTHER, &mock_a.base_url);
        assert_eq!(revived.base_url.as_deref(), Some(mock_a.base_url.as_str()));
        assert_eq!(
            core.runtime()
                .block_on(core.account_state(OTHER))
                .unwrap()
                .domain_separator,
            eidola_app_core::config::DEFAULT_DOMAIN_SEPARATOR,
            "the old configuration's separator came back"
        );
    });
}

/// **A hold stranded when its gateway was removed is recovered after a
/// restore, at that gateway.** Removed, nothing is asked for it; restored,
/// the recovery door settles it there.
#[test]
fn a_hold_stranded_at_removal_is_recovered_after_restore() {
    run(|| {
        let (mock_a, mock_b, core, _dir) = two_backends(
            mid_epoch(),
            MockConfig {
                refund: RefundMode::ProvisionalFirst(1),
                ..mid_epoch()
            },
        );
        with_other_account(&core);
        let _ = core
            .runtime()
            .block_on(core.chat("hello".into(), on_other(), None));
        let spending = core
            .runtime()
            .block_on(core.wallet_spending_credentials(OTHER))
            .unwrap();
        assert_eq!(spending.len(), 1, "the hold is left in flight");
        core.runtime()
            .block_on(core.remove_backend_keeping_holdings(OTHER.into()))
            .expect("removed");
        let hits = mock_b.refund_hits();
        assert!(matches!(
            core.runtime()
                .block_on(core.recover_spending_credentials(OTHER)),
            Err(AppError::NotConfigured { .. })
        ));
        assert_eq!(mock_b.refund_hits(), hits, "a removed gateway was asked");

        core.runtime()
            .block_on(core.restore_backend(OTHER.into()))
            .expect("restored");
        let recovered = core
            .runtime()
            .block_on(core.recover_spending_credentials(OTHER))
            .expect("recovery");
        assert_eq!(recovered, vec![spending[0].nonce.clone()]);
        assert_eq!(mock_a.refund_hits(), 0);
    });
}

/// **Removing a gateway forgets its prefix-cache keys and retires its pooled
/// clients, and no other's.** Both gateways key a lineage; the removal takes
/// the removed one's key row and client, the seeded one's stand, and a
/// restore starts that lineage afresh.
#[test]
fn removing_a_gateway_forgets_its_keys_and_clients_only() {
    run(|| {
        let keyed = || MockConfig {
            declared_prompt_cache: Some(supported_prompt_cache()),
            ..mid_epoch()
        };
        let (_mock_a, _mock_b, core, _dir) = two_backends(keyed(), keyed());
        with_account(&core);
        with_other_account(&core);
        core.test_hold_cache_clock();
        let ours = core
            .runtime()
            .block_on(core.chat("hello".into(), MODEL.into(), None))
            .expect("keyed turn")
            .space_id;
        core.runtime()
            .block_on(core.chat("hello".into(), on_other(), None))
            .expect("keyed turn there");
        assert_eq!(key_spaces(&core).len(), 2);
        assert_eq!(core.test_pooled_clients().len(), 2);

        core.runtime()
            .block_on(core.remove_backend_keeping_holdings(OTHER.into()))
            .expect("removed");
        assert_eq!(key_spaces(&core), vec![ours.clone()]);
        let pooled: Vec<String> = core
            .test_pooled_clients()
            .into_iter()
            .map(|(space, ..)| space)
            .collect();
        assert_eq!(pooled, vec![ours]);
        core.runtime()
            .block_on(core.restore_backend(OTHER.into()))
            .expect("restored");
        assert_eq!(key_spaces(&core).len(), 1, "a restore brings no key back");
    });
}

/// **One gateway's stalled issuance holds up no turn at another.** A turn at
/// the seeded gateway converts just in time and its gateway never answers,
/// so it holds that gateway's spend and issuance gates; a turn at the other
/// gateway, converting just in time too, is answered meanwhile. With the
/// gates process-wide it would wait out the stalled one's deadline.
#[test]
fn a_stalled_issuance_at_one_gateway_holds_up_no_turn_at_another() {
    run(|| {
        let (mock_a, mock_b, core, _dir) = two_backends(mid_epoch(), mid_epoch());
        with_account(&core);
        with_other_account(&core);
        // The other gateway's turn is held to half of this: room for a whole
        // just-in-time turn on a loaded machine, and still far short of the
        // stalled issuance's deadline it would otherwise wait out.
        let deadline = std::time::Duration::from_secs(12);
        core.test_set_issuance_timeouts(deadline, deadline);
        mock_a.issuance_knobs().stall(true);
        std::thread::scope(|scope| {
            let stalled = scope.spawn(|| {
                core.runtime()
                    .block_on(core.chat("hello".into(), MODEL.into(), None))
            });
            let started = std::time::Instant::now();
            while mock_a.issuance_requests() == 0 {
                assert!(
                    started.elapsed() < deadline,
                    "the stalled issuance never left"
                );
                std::thread::sleep(std::time::Duration::from_millis(10));
            }
            let started = std::time::Instant::now();
            core.runtime()
                .block_on(core.chat("hello".into(), on_other(), None))
                .expect("a turn at the other gateway");
            let took = started.elapsed();
            assert!(
                took < deadline / 2,
                "the other gateway's turn waited {took:?} behind a stalled issuance"
            );
            assert_eq!(mock_b.chat_hits(), 1);
            assert!(stalled.join().unwrap().is_err(), "the stalled turn gave up");
        });
        assert_eq!(mock_a.chat_hits(), 0);
    });
}

/// **Each gateway's provisioner keeps its own times, and one that stalls
/// delays no other's.** Both wallets have spent and run low; the seeded
/// gateway — the one a single loop would visit first — never answers an
/// issuance, and the other gateway, added after the provisioner started, is
/// still topped up within its own interval.
#[test]
fn a_stalled_gateway_delays_no_other_gateways_provisioning() {
    run(|| {
        let (mock_a, core, _dir) = core_for(mid_epoch());
        with_account(&core);
        core.runtime()
            .block_on(core.account_allocate("eidola", 100_000))
            .expect("a small credential");
        core.runtime()
            .block_on(core.chat("hello".into(), MODEL.into(), None))
            .expect("spent at the seeded gateway");
        assert_eq!(mock_a.issuance_debits(), 1, "the turn converted nothing");
        // A provisioner that made the other gateway wait for the stalled one
        // would wait out these; the other gateway's top-up is given half, so
        // a loaded machine has room and a shared wait still fails.
        let stall = std::time::Duration::from_secs(120);
        core.test_set_issuance_timeouts(stall, stall);
        mock_a.issuance_knobs().stall(true);
        core.test_set_provision_interval(
            std::time::Duration::from_millis(200),
            std::time::Duration::from_millis(400),
        );
        core.start_credential_provisioner();

        let mock_b = core.runtime().block_on(start(mid_epoch()));
        add_gateway(&core, OTHER, &mock_b.base_url);
        with_other_account(&core);
        core.runtime()
            .block_on(core.account_allocate(OTHER, 100_000))
            .expect("a small credential there");
        // Counted before the turn: its spend is recorded before the request
        // leaves, so the other gateway's top-up may land before the turn
        // returns. The turn converts nothing itself (as at the seeded gateway).
        let debits = mock_b.issuance_debits();
        core.runtime()
            .block_on(core.chat("hello".into(), on_other(), None))
            .expect("spent there");

        let started = std::time::Instant::now();
        while mock_b.issuance_debits() == debits {
            assert!(
                started.elapsed() < stall / 2,
                "the other gateway was never provisioned beside a stalled one"
            );
            std::thread::sleep(std::time::Duration::from_millis(20));
        }
        // The seeded gateway's pass runs too, on its own times: each of its
        // requests is recorded before it leaves, so it may reach its stalled
        // issuance just after the other gateway's top-up landed.
        let started = std::time::Instant::now();
        while mock_a.issuance_requests() <= 1 {
            assert!(
                started.elapsed() < stall / 2,
                "the seeded gateway's pass ran too"
            );
            std::thread::sleep(std::time::Duration::from_millis(20));
        }
    });
}

/// **What happens at one gateway is announced as that gateway's, and asks
/// nothing of another.** An issuance, a turn's spend, a stranded hold's
/// recovery and a provisioner pass at the other backend each emit
/// `Account` and `Wallet` naming it, never the default backend, and the
/// default backend's server is sent nothing at all — so a subscriber that
/// answers each change at the gateway it names cannot be led to ask another.
#[test]
fn every_wallet_and_account_change_names_its_gateway_and_contacts_no_other() {
    run(|| {
        let config = mid_epoch();
        let (mock_a, mock_b, core, _dir) = two_backends(
            config.clone(),
            MockConfig {
                refund: RefundMode::FailFirst(1),
                ..config
            },
        );
        with_account(&core);
        with_other_account(&core);
        let mut rx = core.subscribe_changes();
        let quiet = mock_a.connections();

        // An explicit issuance.
        core.runtime()
            .block_on(core.account_allocate(OTHER, 100_000))
            .expect("a small credential at the other backend");
        // A spend whose refund is lost, so it is stranded...
        let _ = core
            .runtime()
            .block_on(core.chat("hello".into(), on_other(), None));
        // ...and recovered.
        let _ = core
            .runtime()
            .block_on(core.recover_spending_credentials(OTHER));
        // A provisioner pass, which issues: the backend has spent and holds
        // little.
        let outcome = core
            .runtime()
            .block_on(core.test_provision_once(OTHER))
            .expect("a pass");
        assert!(
            matches!(outcome, ProvisionOutcome::Issued { .. }),
            "{outcome:?}"
        );

        let seen = changes(&mut rx);
        let named: Vec<&str> = seen
            .iter()
            .filter_map(|c| match c {
                Change::Account(b) | Change::Wallet(b) => Some(b.as_str()),
                _ => None,
            })
            .collect();
        assert!(
            seen.contains(&Change::Account(OTHER.into()))
                && seen.contains(&Change::Wallet(OTHER.into())),
            "the issuance and the spend were announced: {seen:?}"
        );
        assert!(
            named.iter().all(|b| *b == OTHER),
            "every wallet and account change names the gateway it happened at: {seen:?}"
        );
        assert!(mock_b.chat_hits() > 0 && mock_b.issuance_debits() >= 2);
        assert!(
            mock_b.refund_hits() >= 2,
            "the hold was stranded once and recovered"
        );
        assert_eq!(
            mock_a.connections(),
            quiet,
            "the default backend's server was sent nothing"
        );
    });
}

fn listed(core: &AppCore, id: &str) -> bool {
    core.runtime()
        .block_on(core.list_backends())
        .unwrap()
        .iter()
        .any(|b| b.id == id)
}

fn key_spaces(core: &AppCore) -> Vec<String> {
    let mut rows: Vec<String> = core
        .runtime()
        .block_on(core.test_prefix_cache_lineages())
        .unwrap()
        .into_iter()
        .map(|(space, ..)| space)
        .collect();
    rows.sort();
    rows
}

fn changes(rx: &mut tokio::sync::broadcast::Receiver<ChangeEvent>) -> Vec<Change> {
    let mut out = Vec::new();
    while let Ok(event) = rx.try_recv() {
        out.push(event.change);
    }
    out
}
