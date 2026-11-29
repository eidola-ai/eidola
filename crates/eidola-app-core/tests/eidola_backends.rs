//! **Two Eidola backends in one profile never share a wallet, an account, a
//! key or a client.** The registry adds no second Eidola backend, so each
//! test stands one beside the seeded `eidola` row through
//! `AppCore::test_insert_eidola_backend`, each reaching a mock gateway of its
//! own, and drives both through the real chat path: a turn at one backend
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
    KeyWindow, MODEL, MockConfig, MockServer, RefundMode, core_for, start, supported_prompt_cache,
    with_account,
};
use eidola_app_core::error::AppError;
use eidola_app_core::{AppCore, DEFAULT_ALLOCATION_CREDITS, ProvisionOutcome};

const OTHER: &str = "gateway-2";
const WEEK_SECS: i64 = 7 * 86_400;

fn run<F>(f: F)
where
    F: FnOnce() + Send + 'static,
{
    std::thread::spawn(f).join().unwrap();
}

/// A config whose current issuer key is halfway through its issuing window,
/// shared by both mocks so the core's one calendar is each one's.
fn mid_epoch() -> MockConfig {
    let now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_secs() as i64;
    let (_, calendar) = KeyWindow::epoch_ending_at(now + WEEK_SECS / 2, WEEK_SECS as u64);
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
    core.runtime()
        .block_on(core.test_insert_eidola_backend(OTHER, &mock_b.base_url))
        .expect("a second Eidola backend");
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
            .block_on(core.remove_backend(OTHER.into()))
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
