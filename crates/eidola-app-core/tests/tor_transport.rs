//! Backends reached over Tor, end to end: a core whose profile's transport,
//! or a backend's own setting, resolves to `tor`, its Tor dialers taken from
//! a stand-in network (`AppCore::test_use_tor_network`, so nothing here
//! touches the Tor network) whose every isolation group is a numbered dialer
//! over TCP, in front of real attestation (`chat_harness::core_behind_shim`:
//! an in-process `tinfoil-shim-mock` before the mock gateway, verified by the
//! production verifier) and, for an external backend, a TLS front
//! (`chat_harness::tls_front`) at names only the stand-in network can reach.
//! The direct route's dialer is replaced by one that fails loudly
//! (`AppCore::test_set_direct_dialer`), so a request that reached the gateway
//! any other way than through a Tor dialer is caught.

mod chat_harness;

use std::collections::BTreeSet;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use chat_harness::{
    ChatBehavior, MODEL, MockConfig, MockServer, RefundMode, supported_prompt_cache, with_account,
};
use eidola_app_core::error::AppError;
use eidola_app_core::tor::{TestTorNetwork, test_tor_dial_error};
use eidola_app_core::transport::{BoxFuture, Dialer, PipeStream, TcpDialer};
use eidola_app_core::{
    AppCore, BackendTransport, BackendUpdate, TorBlockReason, TorFailure, TorState,
    TransportSetting, TransportTargetRefusal,
};

fn run<F>(f: F)
where
    F: FnOnce() + Send + 'static,
{
    std::thread::spawn(f).join().unwrap();
}

/// The stand-in Tor network's record: every isolation group it handed out
/// and every dial each made.
#[derive(Default)]
struct Net {
    groups: AtomicU64,
    /// `(group, port)` of every dial, in order.
    dials: Mutex<Vec<(u64, u16)>>,
    /// Fail every dial with this, when set.
    fail: Mutex<Option<TorFailure>>,
    /// Every dormancy the core asked for, in order.
    dormancy: Mutex<Vec<bool>>,
}

impl Net {
    fn dials(&self) -> Vec<(u64, u16)> {
        self.dials.lock().unwrap().clone()
    }

    fn groups(&self) -> u64 {
        self.groups.load(Ordering::SeqCst)
    }
}

struct FakeTor(Arc<Net>);

impl TestTorNetwork for FakeTor {
    fn dialer(&self) -> Arc<dyn Dialer> {
        let group = self.0.groups.fetch_add(1, Ordering::SeqCst) + 1;
        Arc::new(GroupDialer {
            group,
            net: self.0.clone(),
        })
    }

    fn set_dormant(&self, dormant: bool) {
        self.0.dormancy.lock().unwrap().push(dormant);
    }
}

/// One isolation group: a TCP connection from this machine, recorded.
struct GroupDialer {
    group: u64,
    net: Arc<Net>,
}

impl Dialer for GroupDialer {
    fn dial<'a>(&'a self, host: &'a str, port: u16) -> BoxFuture<'a, std::io::Result<PipeStream>> {
        Box::pin(async move {
            self.net.dials.lock().unwrap().push((self.group, port));
            if let Some(failure) = self.net.fail.lock().unwrap().clone() {
                return Err(test_tor_dial_error(failure));
            }
            // A name under `.example` is an external backend's, which only
            // this network reaches: its TLS front listens on this machine.
            let host = if host.ends_with(".example") {
                "127.0.0.1"
            } else {
                host
            };
            TcpDialer.dial(host, port).await
        })
    }
}

/// The direct route's dialer for a core whose Eidola backend may be reached
/// either way: a TCP connection from this machine, counted.
struct CountedDirect(Arc<AtomicUsize>);

impl Dialer for CountedDirect {
    fn dial<'a>(&'a self, host: &'a str, port: u16) -> BoxFuture<'a, std::io::Result<PipeStream>> {
        self.0.fetch_add(1, Ordering::SeqCst);
        TcpDialer.dial(host, port)
    }
}

/// The direct route's dialer, for a core whose backend is on Tor: counts
/// what it was asked for and fails loudly.
struct NoDirect(Arc<AtomicUsize>);

impl Dialer for NoDirect {
    fn dial<'a>(&'a self, host: &'a str, port: u16) -> BoxFuture<'a, std::io::Result<PipeStream>> {
        self.0.fetch_add(1, Ordering::SeqCst);
        Box::pin(
            async move { panic!("a Tor backend's request was dialed directly to {host}:{port}") },
        )
    }
}

struct TorCore {
    mock: MockServer,
    shim: tinfoil_shim_mock::RunningShim,
    core: AppCore,
    dir: tempfile::TempDir,
    net: Arc<Net>,
    direct: Arc<AtomicUsize>,
}

impl TorCore {
    fn block_on<T>(&self, f: impl std::future::Future<Output = T>) -> T {
        self.core.runtime().block_on(f)
    }

    /// The groups and ports dialed while `act` ran.
    fn dials_during(&self, act: impl FnOnce()) -> Vec<(u64, u16)> {
        let before = self.net.dials().len();
        act();
        self.net.dials()[before..].to_vec()
    }

    /// The isolation groups handed out while `act` ran.
    fn groups_during(&self, act: impl FnOnce()) -> BTreeSet<u64> {
        let before = self.net.groups();
        act();
        (before + 1..=self.net.groups()).collect()
    }

    /// The shim, the update feed (the mock) and the account service's TLS
    /// front.
    fn ports(&self) -> [u16; 3] {
        [
            self.shim.local_addr.port(),
            self.mock.port(),
            self.mock.advertised_account_service_port(),
        ]
    }
}

/// A core behind real attestation whose eidola backend is reached over the
/// stand-in Tor network, its direct dialer failing loudly, its update feed
/// the mock behind the shim's TLS (a Tor client sends nothing but `https`),
/// funded through an account.
fn tor_core(config: MockConfig) -> TorCore {
    let (mock, shim, core, dir) = chat_harness::core_behind_shim(MockConfig {
        declared_prompt_cache: Some(supported_prompt_cache()),
        ..config
    });
    std::fs::write(
        dir.path().join("config.toml"),
        format!("update_feed = \"{}\"\n", feed_url(&shim)),
    )
    .expect("point the updater at the mock");
    let net = Arc::new(Net::default());
    let direct = Arc::new(AtomicUsize::new(0));
    core.test_set_direct_dialer(Arc::new(NoDirect(direct.clone())));
    core.test_use_tor_network(Arc::new(FakeTor(net.clone())));
    core.runtime()
        .block_on(core.set_transport_default(BackendTransport::Tor))
        .expect("the profile, and the eidola backend with it, goes over Tor");
    with_account(&core);
    core.test_hold_cache_clock();
    TorCore {
        mock,
        shim,
        core,
        dir,
        net,
        direct,
    }
}

/// The update feed a Tor core reads: the mock, behind the shim's TLS.
fn feed_url(shim: &tinfoil_shim_mock::RunningShim) -> String {
    format!("https://127.0.0.1:{}", shim.local_addr.port())
}

/// The Record's transport for every chat completion it holds.
fn completion_transports(core: &AppCore) -> Vec<Option<String>> {
    let mut rows = core
        .runtime()
        .block_on(core.list_requests(1000, 0))
        .expect("requests");
    rows.retain(|r| r.path == "/v1/chat/completions");
    rows.reverse();
    rows.into_iter().map(|r| r.transport).collect()
}

/// The isolation groups `dials` were made on.
fn groups_of(dials: &[(u64, u16)]) -> BTreeSet<u64> {
    dials.iter().map(|(group, _)| *group).collect()
}

/// **Every request to a Tor backend goes over Tor, and nothing else does it**:
/// issuance ahead of need, a turn (its catalog, its completion, its refund
/// recovery), an account call, a stranded hold's recovery, a chore, and the
/// updater's check — each dials only through the Tor network's dialers, to
/// the shim or the update feed, and the direct dialer is never asked.
#[test]
fn every_request_to_a_tor_backend_goes_over_tor() {
    run(|| {
        // Halfway through its key's issuing window, so a provisioning pass
        // is never deferred to the next key whatever the clock reads.
        let week = 7 * 24 * 60 * 60;
        let now = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_secs() as i64;
        let (_, calendar) = chat_harness::KeyWindow::epoch_ending_at(now + week / 2, week as u64);
        let t = tor_core(MockConfig {
            chat: ChatBehavior::OkBlockingNoInlineRefund,
            refund: RefundMode::ProvisionalFirst(1),
            router: chat_harness::RouterBehavior::Reply(r#"{"notify": []}"#.into()),
            issuer_calendar: Some(calendar),
            ..MockConfig::default()
        });
        let ports = t.ports();
        let over_tor = |what: &str, act: &dyn Fn()| {
            let dials = t.dials_during(act);
            assert!(!dials.is_empty(), "{what} dialed through Tor");
            for (_, port) in &dials {
                assert!(
                    ports.contains(port),
                    "{what} dialed {port}, not the shim, the feed or the account service"
                );
            }
        };

        over_tor("an issuance", &|| {
            t.block_on(t.core.account_allocate("eidola", 100_000))
                .expect("a small allocation");
        });
        over_tor("a turn", &|| {
            t.block_on(t.core.chat("How do tides work?".into(), MODEL.into(), None))
                .expect("a turn over Tor");
        });
        over_tor("an account call", &|| {
            t.block_on(t.core.account_balances("eidola"))
                .expect("balances");
        });
        over_tor("a recovery", &|| {
            let recovered = t
                .block_on(t.core.recover_spending_credentials("eidola"))
                .expect("recovery");
            assert_eq!(recovered.len(), 1, "the turn's stranded hold");
        });
        over_tor("issuance ahead of need", &|| {
            let outcome = t
                .block_on(t.core.test_provision_once("eidola"))
                .expect("a provisioning pass");
            assert!(
                matches!(outcome, eidola_app_core::ProvisionOutcome::Issued { .. }),
                "the pass issued: {outcome:?}"
            );
        });
        let routed = t.block_on(t.core.create_space(None)).expect("space").id;
        t.block_on(t.core.add_space_participant(
            routed.clone(),
            eidola_app_core::NewParticipant {
                label: "Other".into(),
                model_ref: Some(MODEL.into()),
                system_prompt: None,
                notify_policy: "all".into(),
                reasoning_effort: None,
            },
        ))
        .expect("a second agent");
        let post = t
            .block_on(t.core.post("Who answers?".into(), Some(routed.clone())))
            .expect("post");
        t.block_on(t.core.set_space_router_model(
            routed.clone(),
            Some(chat_harness::ROUTER_REMOTE_MODEL.into()),
        ))
        .expect("route on Eidola's backend");
        over_tor("a chore", &|| {
            t.block_on(
                t.core
                    .plan_notifications(routed.clone(), post.action_id.clone()),
            )
            .expect("plan");
        });
        let feed = t.shim.local_addr.port();
        let dials = t.dials_during(|| {
            let _ = t.block_on(t.core.update_check());
        });
        assert!(
            dials.iter().any(|(_, port)| *port == feed),
            "the update check went over Tor: {dials:?}"
        );
        let dials = t.dials_during(|| {
            let fetcher = t.block_on(t.core.update_fetcher()).expect("a fetcher");
            let _ = t.block_on(fetcher.fetch_url_bounded(
                &format!("{}/release.json", feed_url(&t.shim)),
                "a release document",
                1 << 20,
            ));
        });
        assert_eq!(
            dials.iter().map(|(_, p)| *p).collect::<Vec<_>>(),
            vec![feed],
            "and so did a download"
        );

        assert_eq!(
            t.direct.load(Ordering::SeqCst),
            0,
            "nothing dialed directly"
        );
        let transports = completion_transports(&t.core);
        assert!(!transports.is_empty());
        assert!(
            transports.iter().all(|t| t.as_deref() == Some("tor")),
            "the Record names Tor as every completion's transport: {transports:?}"
        );
        assert_eq!(t.core.test_tor_constructions(), 1, "one Tor client");
    });
}

/// **No two clients share an isolation group, and a lineage's client keeps
/// one**: a lineage's turns ride its pooled client's one dialer; every
/// account call, issuance and recovery takes a group of its own; two
/// participants of one space take two; and no linked request ever dials on a
/// lineage's group.
#[test]
fn every_client_has_an_isolation_group_of_its_own() {
    run(|| {
        let t = tor_core(MockConfig {
            chat: ChatBehavior::OkBlockingNoInlineRefund,
            ..MockConfig::default()
        });
        // Funded first, so the turns below convert nothing.
        t.block_on(t.core.account_allocate("eidola", 1_000_000))
            .expect("an allocation");

        let first_dials = std::cell::RefCell::new(Vec::new());
        let first = t.groups_during(|| {
            let space = t
                .block_on(t.core.chat("How do tides work?".into(), MODEL.into(), None))
                .expect("a keyed turn")
                .space_id;
            *first_dials.borrow_mut() = vec![space];
        });
        assert_eq!(first.len(), 1, "a turn's client is one group");
        let lineage = *first.iter().next().unwrap();
        let space = first_dials.borrow()[0].clone();

        let later = t.groups_during(|| {
            let dials = t.dials_during(|| {
                t.block_on(t.core.chat(
                    "And why two a day?".into(),
                    MODEL.into(),
                    Some(space.clone()),
                ))
                .expect("the lineage's next turn");
            });
            assert!(
                dials.iter().all(|(group, _)| *group == lineage),
                "the lineage's next turn dials, if at all, on its own group: {dials:?}"
            );
        });
        assert!(later.is_empty(), "and it took no new group");

        for (what, act) in [
            (
                "an account call",
                Box::new(|| {
                    t.block_on(t.core.account_balances("eidola"))
                        .expect("balances");
                }) as Box<dyn Fn()>,
            ),
            (
                "another account call",
                Box::new(|| {
                    t.block_on(t.core.account_balances("eidola"))
                        .expect("balances");
                }),
            ),
            (
                "an issuance",
                Box::new(|| {
                    t.block_on(t.core.account_allocate("eidola", 1_000_000))
                        .expect("an allocation");
                }),
            ),
            (
                "a recovery",
                Box::new(|| {
                    t.block_on(t.core.recover_spending_credentials("eidola"))
                        .expect("recovery");
                }),
            ),
        ] {
            let dials = std::cell::RefCell::new(Vec::new());
            let groups = t.groups_during(|| *dials.borrow_mut() = t.dials_during(&*act));
            for group in groups_of(&dials.borrow()) {
                assert!(
                    groups.contains(&group),
                    "{what} dialed only on groups made for it: {group} of {groups:?}"
                );
                assert_ne!(group, lineage, "{what} never rides a lineage's circuit");
            }
        }

        // Two participants of one space: two lineages, two groups.
        let shared = t.block_on(t.core.create_space(None)).expect("space").id;
        let mut agents = Vec::new();
        for label in ["Ada", "Grace"] {
            agents.push(
                t.block_on(t.core.add_space_participant(
                    shared.clone(),
                    eidola_app_core::NewParticipant {
                        label: label.into(),
                        model_ref: Some(MODEL.into()),
                        system_prompt: None,
                        notify_policy: "human".into(),
                        reasoning_effort: None,
                    },
                ))
                .expect("an agent")
                .id,
            );
        }
        let mut seen: Vec<BTreeSet<u64>> = Vec::new();
        for agent in &agents {
            let dials = std::cell::RefCell::new(Vec::new());
            let groups = t.groups_during(|| {
                *dials.borrow_mut() = t.dials_during(|| {
                    let post = t
                        .block_on(t.core.post_reply(
                            "Over to you.".into(),
                            Some(shared.clone()),
                            None,
                        ))
                        .expect("post");
                    let (tx, _rx) = tokio::sync::mpsc::unbounded_channel();
                    t.block_on(t.core.respond_stream_as(
                        shared.clone(),
                        agent.clone(),
                        post.action_id,
                        tx,
                    ))
                    .expect("the agent answers");
                });
            });
            let used = groups_of(&dials.borrow());
            assert!(!used.is_empty(), "a participant's turn dials");
            assert!(used.is_subset(&groups), "on groups made for it");
            assert!(!used.contains(&lineage));
            seen.push(used);
        }
        assert!(
            seen[0].is_disjoint(&seen[1]),
            "two participants never share a circuit: {seen:?}"
        );
        assert_eq!(t.direct.load(Ordering::SeqCst), 0);
    });
}

/// **A dial Tor cannot complete fails the request with Tor's reason, and
/// nothing falls back**: the turn is refused with the typed failure, nothing
/// reaches the shim or the gateway, nothing is issued or spent, and the
/// direct dialer is never asked.
#[test]
fn a_failed_tor_dial_fails_with_its_reason_and_sends_nothing() {
    run(|| {
        let t = tor_core(MockConfig::default());
        *t.net.fail.lock().unwrap() = Some(TorFailure::Blocked {
            reason: TorBlockReason::Filtered,
            message: "connections to Tor seem to be filtered".into(),
        });
        let err = t
            .block_on(t.core.chat("How do tides work?".into(), MODEL.into(), None))
            .expect_err("no Tor, no request");
        assert!(
            matches!(
                err,
                AppError::Tor {
                    failure: TorFailure::Blocked {
                        reason: TorBlockReason::Filtered,
                        ..
                    }
                }
            ),
            "{err:?}"
        );
        assert!(!t.net.dials().is_empty(), "the request did try Tor");
        assert_eq!(t.shim.attestations(), 0, "nothing reached the shim");
        assert_eq!(t.mock.models_hits(), 0);
        assert_eq!(t.mock.chat_hits(), 0);
        assert_eq!(t.mock.issuance_requests(), 0, "nothing converted");
        assert!(
            t.block_on(t.core.wallet_spending_credentials("eidola"))
                .expect("wallet")
                .is_empty(),
            "nothing spent"
        );
        for (what, result) in [
            (
                "an account call",
                t.block_on(t.core.account_balances("eidola")).err(),
            ),
            (
                "an issuance",
                t.block_on(t.core.account_allocate("eidola", 1_000)).err(),
            ),
        ] {
            assert!(
                matches!(result, Some(AppError::Tor { .. })),
                "{what} fails with Tor's reason: {result:?}"
            );
        }
        assert_eq!(t.mock.issuance_requests(), 0);
        assert_eq!(t.direct.load(Ordering::SeqCst), 0, "no fallback");
    });
}

/// **An issuance reaches the account service and the gateway on isolation
/// groups apart**: its debit and its signature never share a circuit, and an
/// account call takes a group of its own that never dials the gateway.
#[test]
fn the_account_service_and_the_gateway_never_share_a_circuit() {
    run(|| {
        let t = tor_core(MockConfig::default());
        let accounts = t.mock.advertised_account_service_port();
        let shim = t.shim.local_addr.port();
        let dials = t.dials_during(|| {
            t.block_on(t.core.account_allocate("eidola", 100_000))
                .expect("an issuance");
        });
        let groups_to = |port: u16| -> BTreeSet<u64> {
            dials
                .iter()
                .filter(|(_, p)| *p == port)
                .map(|(group, _)| *group)
                .collect()
        };
        let (account, gateway) = (groups_to(accounts), groups_to(shim));
        assert!(!account.is_empty() && !gateway.is_empty(), "{dials:?}");
        assert!(account.is_disjoint(&gateway), "{dials:?}");

        let dials = t.dials_during(|| {
            t.block_on(t.core.account_balances("eidola"))
                .expect("balances");
        });
        assert!(!dials.is_empty());
        assert!(
            dials.iter().all(|(group, port)| *port == accounts
                && !account.contains(group)
                && !gateway.contains(group)),
            "an account call dials only the account service, on a group of its own: {dials:?}"
        );
        assert_eq!(
            t.direct.load(Ordering::SeqCst),
            0,
            "nothing dialed directly"
        );
        t.mock.assert_hosts_kept_apart();
    });
}

/// **Changing the transport retires every pooled client and every key**: a
/// lineage's pooled client and its prefix-cache key, made over the direct
/// route, are gone at the write that moves the backend to Tor, and the
/// lineage's next turn sends a key no direct request ever carried, over Tor.
/// Moving back forgets the Tor key the same way.
#[test]
fn a_transport_change_retires_pooled_clients_and_rotates_keys() {
    run(|| {
        let (mock, _shim, core, _dir) = chat_harness::core_behind_shim(MockConfig {
            chat: ChatBehavior::OkBlockingNoInlineRefund,
            declared_prompt_cache: Some(supported_prompt_cache()),
            ..MockConfig::default()
        });
        with_account(&core);
        core.test_hold_cache_clock();
        let net = Arc::new(Net::default());
        core.test_use_tor_network(Arc::new(FakeTor(net.clone())));

        let space = core
            .runtime()
            .block_on(core.chat("How do tides work?".into(), MODEL.into(), None))
            .expect("a direct turn")
            .space_id;
        assert_eq!(
            core.test_pooled_clients().len(),
            1,
            "the lineage's client is pooled"
        );
        let lineages = |core: &AppCore| {
            core.runtime()
                .block_on(core.test_prefix_cache_lineages())
                .expect("lineages")
        };
        assert_eq!(lineages(&core).len(), 1, "and holds a key");
        let direct_key = mock
            .chat_cache_keys()
            .last()
            .cloned()
            .flatten()
            .expect("a key");

        core.runtime()
            .block_on(core.set_backend_transport("eidola".into(), TransportSetting::TOR))
            .expect("over Tor");
        assert!(
            core.test_pooled_clients().is_empty(),
            "retired at the write"
        );
        assert!(
            lineages(&core).is_empty(),
            "the direct key is forgotten at the write"
        );

        core.runtime()
            .block_on(core.chat(
                "And why two a day?".into(),
                MODEL.into(),
                Some(space.clone()),
            ))
            .expect("a Tor turn");
        let tor_key = mock
            .chat_cache_keys()
            .last()
            .cloned()
            .flatten()
            .expect("a key");
        assert_ne!(tor_key, direct_key, "a key never travels both ways");
        assert!(!net.dials().is_empty(), "the turn went over Tor");
        assert_eq!(
            completion_transports(&core),
            vec![Some("clearnet".into()), Some("tor".into())],
            "the Record names each completion's transport"
        );

        core.runtime()
            .block_on(core.set_backend_transport("eidola".into(), TransportSetting::DIRECT))
            .expect("direct again");
        assert!(core.test_pooled_clients().is_empty());
        assert!(lineages(&core).is_empty(), "the Tor key is forgotten too");
        assert_eq!(
            net.dormancy.lock().unwrap().last(),
            Some(&true),
            "and Tor, used by nothing now, is put to sleep"
        );
    });
}

/// **With the transport `direct`, no Tor client is ever constructed** — not
/// for a turn, an account call or an update check, and no Tor directory is
/// made in the profile. Setting `tor` constructs nothing either; the first
/// request does, once, and every later one uses that client.
#[test]
fn a_direct_backend_never_constructs_tor() {
    run(|| {
        let (mock, _shim, core, dir) = chat_harness::core_behind_shim(MockConfig {
            chat: ChatBehavior::OkBlockingNoInlineRefund,
            ..MockConfig::default()
        });
        std::fs::write(
            dir.path().join("config.toml"),
            format!("update_feed = \"{}\"\n", mock.base_url),
        )
        .expect("point the updater at the mock");
        with_account(&core);
        let net = Arc::new(Net::default());
        core.test_use_tor_network(Arc::new(FakeTor(net.clone())));
        let status = |core: &AppCore| core.runtime().block_on(core.tor_status()).expect("status");

        core.runtime()
            .block_on(core.chat("How do tides work?".into(), MODEL.into(), None))
            .expect("a direct turn");
        core.runtime()
            .block_on(core.account_balances("eidola"))
            .expect("balances");
        let _ = core.runtime().block_on(core.update_check());
        assert_eq!(core.test_tor_constructions(), 0, "no Tor client");
        assert_eq!(net.groups(), 0);
        assert!(
            !dir.path().join("data").join("tor").exists(),
            "no Tor directory"
        );
        assert_eq!(status(&core), TorState::Off);
        assert!(
            matches!(
                core.runtime().block_on(core.tor_bootstrap()),
                Err(AppError::NotConfigured { .. })
            ),
            "nothing to start"
        );

        core.runtime()
            .block_on(core.set_transport_default(BackendTransport::Tor))
            .expect("over Tor");
        assert_eq!(
            core.test_tor_constructions(),
            0,
            "the setting starts nothing"
        );
        assert_eq!(status(&core), TorState::NotStarted);

        core.runtime()
            .block_on(core.account_balances("eidola"))
            .expect("balances over Tor");
        core.runtime()
            .block_on(core.account_balances("eidola"))
            .expect("balances over Tor");
        assert_eq!(
            core.test_tor_constructions(),
            1,
            "one client, at the first request"
        );
        assert_eq!(status(&core), TorState::Ready);
        assert_eq!(
            core.runtime()
                .block_on(core.tor_bootstrap())
                .expect("started"),
            TorState::Ready
        );
        assert_eq!(core.test_tor_constructions(), 1);
    });
}

/// **A core whose network is its host's refuses Tor**, before anything is
/// written, with the typed refusal: as the profile's transport, as the
/// Eidola backend's and as an external backend's. Following the profile's
/// transport is no refusal there: it is direct.
#[test]
fn tor_is_refused_where_the_core_cannot_carry_it() {
    run(|| {
        let _ = rustls::crypto::CryptoProvider::install_default(eidola_tls::provider());
        let dir = tempfile::tempdir().expect("tempdir");
        let core = AppCore::with_host_network(
            dir.path().to_path_buf(),
            dir.path().join("data"),
            eidola_app_core::transport::HostNetwork {
                dialer: Arc::new(TcpDialer),
                extra_tls_roots: Vec::new(),
            },
        )
        .expect("a core on a host's network");
        let unsupported = |result: Result<(), AppError>| {
            let refused = result.expect_err("no Tor on a host's network");
            assert!(
                matches!(
                    refused,
                    AppError::TransportUnsupported {
                        transport: BackendTransport::Tor
                    }
                ),
                "{refused:?}"
            );
        };
        unsupported(
            core.runtime()
                .block_on(core.set_transport_default(BackendTransport::Tor)),
        );
        unsupported(
            core.runtime()
                .block_on(core.set_backend_transport("eidola".into(), TransportSetting::TOR)),
        );
        assert_eq!(
            core.runtime()
                .block_on(core.transport_default())
                .expect("the profile's transport"),
            BackendTransport::Direct,
            "nothing was written"
        );

        core.runtime()
            .block_on(core.add_backend(eidola_app_core::NewBackend {
                id: "acme".into(),
                kind: eidola_app_core::BackendKind::OpenAi,
                display_name: "Acme".into(),
                base_url: Some("https://acme.example".into()),
                api_key: None,
                model_overrides: None,
            }))
            .expect("an external backend");
        unsupported(
            core.runtime()
                .block_on(core.set_backend_transport("acme".into(), TransportSetting::TOR)),
        );
        core.runtime()
            .block_on(core.set_backend_transport("acme".into(), TransportSetting::Default))
            .expect("following the profile's transport is direct here");
        let backends = core
            .runtime()
            .block_on(core.list_backends())
            .expect("backends");
        for b in &backends {
            assert_eq!(b.resolved_transport, BackendTransport::Direct, "{}", b.id);
        }
        let eidola = backends.iter().find(|b| b.id == "eidola").expect("eidola");
        assert_eq!(eidola.transport, TransportSetting::Default);
        assert_eq!(core.test_tor_constructions(), 0);
    });
}

/// **Tor sleeps when unused and wakes on use**: past its idle limit the
/// client is put in soft dormancy, and the next request wakes it.
#[test]
fn an_idle_tor_client_sleeps_and_a_request_wakes_it() {
    run(|| {
        let t = tor_core(MockConfig::default());
        t.core
            .test_set_tor_idle_before_dormant(std::time::Duration::from_millis(100));
        t.block_on(t.core.account_balances("eidola"))
            .expect("balances");
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
        while t.net.dormancy.lock().unwrap().last() != Some(&true) {
            assert!(
                std::time::Instant::now() < deadline,
                "the client went to sleep"
            );
            std::thread::sleep(std::time::Duration::from_millis(20));
        }
        t.block_on(t.core.account_balances("eidola"))
            .expect("balances");
        assert!(
            t.net.dormancy.lock().unwrap().contains(&false),
            "the request woke it"
        );
        let _ = &t.dir;
    });
}

/// **A proxied turn goes over Tor too**, on a circuit of its own.
#[cfg(feature = "desktop")]
#[test]
fn a_proxied_turn_goes_over_tor() {
    run(|| {
        let t = tor_core(MockConfig::default());
        t.block_on(t.core.set_proxy_backend_exposed("eidola".into(), true))
            .expect("expose eidola");
        let request =
            eidola_app_core::proxy::route::ProxyChatRequest::from_json(&serde_json::json!({
                "model": MODEL,
                "messages": [{"role": "user", "content": "How do tides work?"}],
            }))
            .expect("a request");
        let groups = t.groups_during(|| {
            let dials = t.dials_during(|| {
                t.block_on(
                    t.core
                        .proxy_chat(request, t.core.proxy_work().admit().expect("admitted")),
                )
                .expect("a proxied turn");
            });
            assert!(!dials.is_empty(), "it dialed through Tor");
        });
        assert!(!groups.is_empty(), "on a group of its own");
        assert!(
            completion_transports(&t.core)
                .iter()
                .all(|t| t.as_deref() == Some("tor")),
            "and the Record says so"
        );
        assert_eq!(t.direct.load(Ordering::SeqCst), 0);
    });
}

/// One backend's row, as listed.
fn backend(core: &AppCore, id: &str) -> eidola_app_core::BackendInfo {
    core.runtime()
        .block_on(core.list_backends())
        .expect("backends")
        .into_iter()
        .find(|b| b.id == id)
        .unwrap_or_else(|| panic!("a `{id}` row"))
}

/// An external OpenAI-compatible backend `id` at `base_url`.
fn add_external(core: &AppCore, id: &str, base_url: &str) {
    core.runtime()
        .block_on(core.add_backend(eidola_app_core::NewBackend {
            id: id.into(),
            kind: eidola_app_core::BackendKind::OpenAi,
            display_name: String::new(),
            base_url: Some(base_url.into()),
            api_key: Some("sk-test".into()),
            model_overrides: None,
        }))
        .expect("an external backend");
}

/// Point external backend `id` at `base_url` and set its transport, in one
/// write.
fn repoint(
    core: &AppCore,
    id: &str,
    base_url: &str,
    transport: TransportSetting,
) -> Result<(), AppError> {
    core.runtime().block_on(core.update_backend(
        id.into(),
        BackendUpdate {
            base_url: Some(Some(base_url.into())),
            transport: Some(transport),
            ..BackendUpdate::default()
        },
    ))
}

/// **The Eidola backend follows the profile's transport unless its row names
/// its own**: it starts at `default`, reached directly; with the profile on
/// Tor it goes over Tor; set `direct` it goes directly whatever the profile
/// says; set `default` again it follows once more. The listing says what each
/// resolves to, and every request goes the way that says.
#[test]
fn the_eidola_backend_follows_the_profiles_transport_unless_it_names_its_own() {
    run(|| {
        let (_mock, _shim, core, _dir) = chat_harness::core_behind_shim(MockConfig::default());
        with_account(&core);
        let net = Arc::new(Net::default());
        core.test_use_tor_network(Arc::new(FakeTor(net.clone())));
        let direct = Arc::new(AtomicUsize::new(0));
        core.test_set_direct_dialer(Arc::new(CountedDirect(direct.clone())));
        // An account call opens a connection of its own, so each one dials.
        let reached = |core: &AppCore| {
            let (tor, dir) = (net.dials().len(), direct.load(Ordering::SeqCst));
            core.runtime()
                .block_on(core.account_balances("eidola"))
                .expect("balances");
            (net.dials().len() > tor, direct.load(Ordering::SeqCst) > dir)
        };
        let (over_tor, directly) = (true, false);
        let is = |core: &AppCore, setting: TransportSetting, resolved: BackendTransport| {
            let eidola = backend(core, "eidola");
            assert_eq!(
                (eidola.transport, eidola.resolved_transport),
                (setting, resolved)
            );
        };

        is(&core, TransportSetting::Default, BackendTransport::Direct);
        assert_eq!(
            reached(&core),
            (directly, true),
            "a fresh profile is direct"
        );

        core.runtime()
            .block_on(core.set_transport_default(BackendTransport::Tor))
            .expect("the profile over Tor");
        is(&core, TransportSetting::Default, BackendTransport::Tor);
        assert_eq!(reached(&core), (over_tor, false), "following it, over Tor");

        core.runtime()
            .block_on(core.set_backend_transport("eidola".into(), TransportSetting::DIRECT))
            .expect("the eidola backend direct");
        is(&core, TransportSetting::DIRECT, BackendTransport::Direct);
        assert_eq!(reached(&core), (directly, true), "its own setting wins");

        core.runtime()
            .block_on(core.set_backend_transport("eidola".into(), TransportSetting::Default))
            .expect("following again");
        is(&core, TransportSetting::Default, BackendTransport::Tor);
        assert_eq!(reached(&core), (over_tor, false));

        core.runtime()
            .block_on(core.set_transport_default(BackendTransport::Direct))
            .expect("the profile direct");
        is(&core, TransportSetting::Default, BackendTransport::Direct);
        assert_eq!(reached(&core), (directly, true));
    });
}

/// **A change of the profile's transport is a change of every backend that
/// follows it**: the Eidola backend's pooled client and its prefix-cache key,
/// made directly, are gone at the write that moves the profile to Tor, and
/// the lineage's next turn sends a key no direct request carried, over Tor.
/// An Eidola backend that names its own transport keeps its key across the
/// profile's change, since nothing it is reached over moved.
#[test]
fn a_change_of_the_profiles_transport_retires_pooled_clients_and_rotates_keys() {
    run(|| {
        let (mock, _shim, core, _dir) = chat_harness::core_behind_shim(MockConfig {
            chat: ChatBehavior::OkBlockingNoInlineRefund,
            declared_prompt_cache: Some(supported_prompt_cache()),
            ..MockConfig::default()
        });
        with_account(&core);
        core.test_hold_cache_clock();
        let net = Arc::new(Net::default());
        core.test_use_tor_network(Arc::new(FakeTor(net.clone())));
        let lineages = |core: &AppCore| {
            core.runtime()
                .block_on(core.test_prefix_cache_lineages())
                .expect("lineages")
        };
        let last_key = || {
            mock.chat_cache_keys()
                .last()
                .cloned()
                .flatten()
                .expect("a key")
        };

        let space = core
            .runtime()
            .block_on(core.chat("How do tides work?".into(), MODEL.into(), None))
            .expect("a direct turn")
            .space_id;
        assert_eq!(core.test_pooled_clients().len(), 1);
        assert_eq!(lineages(&core).len(), 1);
        let direct_key = last_key();

        core.runtime()
            .block_on(core.set_transport_default(BackendTransport::Tor))
            .expect("the profile over Tor");
        assert!(
            core.test_pooled_clients().is_empty(),
            "retired at the write"
        );
        assert!(
            lineages(&core).is_empty(),
            "the direct key is forgotten at the write"
        );
        core.runtime()
            .block_on(core.chat(
                "And why two a day?".into(),
                MODEL.into(),
                Some(space.clone()),
            ))
            .expect("a Tor turn");
        let tor_key = last_key();
        assert_ne!(tor_key, direct_key, "a key never travels both ways");
        assert!(!net.dials().is_empty(), "the turn went over Tor");

        // The Eidola backend set to Tor itself: the profile's change no
        // longer moves it, and its key stands.
        core.runtime()
            .block_on(core.set_backend_transport("eidola".into(), TransportSetting::TOR))
            .expect("the eidola backend over Tor itself");
        assert_eq!(lineages(&core).len(), 1, "nothing it is reached over moved");
        core.runtime()
            .block_on(core.set_transport_default(BackendTransport::Direct))
            .expect("the profile direct");
        assert_eq!(lineages(&core).len(), 1, "and its key stands");
        core.runtime()
            .block_on(core.chat("And the moon?".into(), MODEL.into(), Some(space.clone())))
            .expect("a Tor turn");
        assert_eq!(last_key(), tor_key, "the same key, over Tor still");
        assert_eq!(
            completion_transports(&core),
            vec![
                Some("clearnet".into()),
                Some("tor".into()),
                Some("tor".into())
            ]
        );
    });
}

/// A core on the stand-in Tor network with a TLS front for external
/// backends at `ext.example` and `ext2.example`, the profile on Tor, the
/// Eidola backend's direct dialer failing loudly.
struct ExternalCore {
    mock: MockServer,
    front: tinfoil_shim_mock::RunningShim,
    core: AppCore,
    _shim: tinfoil_shim_mock::RunningShim,
    _dir: tempfile::TempDir,
    net: Arc<Net>,
    direct: Arc<AtomicUsize>,
}

impl ExternalCore {
    fn new() -> Self {
        let (mock, shim, core, dir) = chat_harness::core_behind_shim(MockConfig {
            chat: ChatBehavior::OkBlockingNoInlineRefund,
            ..MockConfig::default()
        });
        let front = chat_harness::tls_front(&core, &mock, &["ext.example", "ext2.example"]);
        let net = Arc::new(Net::default());
        core.test_use_tor_network(Arc::new(FakeTor(net.clone())));
        let direct = Arc::new(AtomicUsize::new(0));
        core.test_set_direct_dialer(Arc::new(NoDirect(direct.clone())));
        core.runtime()
            .block_on(core.set_transport_default(BackendTransport::Tor))
            .expect("the profile over Tor");
        with_account(&core);
        ExternalCore {
            mock,
            front,
            core,
            _shim: shim,
            _dir: dir,
            net,
            direct,
        }
    }

    fn front_url(&self, name: &str) -> String {
        format!("https://{name}:{}", self.front.local_addr.port())
    }

    fn turn(&self, model: &str) -> Result<eidola_app_core::ChatResult, AppError> {
        self.core.runtime().block_on(self.core.chat(
            "How do tides work?".into(),
            model.into(),
            None,
        ))
    }

    /// The isolation groups dialed while `act` ran.
    fn groups_dialed(&self, act: impl FnOnce()) -> BTreeSet<u64> {
        let before = self.net.dials().len();
        act();
        groups_of(&self.net.dials()[before..])
    }
}

/// **An external backend is reached directly until it says otherwise**: with
/// the profile on Tor, a backend added at a plain URL is `direct` and its
/// turn dials nothing on the Tor network; set to follow the profile, at an
/// https URL on a public name, its turn goes over Tor to that name, and the
/// Record says so.
#[test]
fn an_external_backend_is_reached_directly_until_it_says_otherwise() {
    run(|| {
        let t = ExternalCore::new();
        add_external(&t.core, "ext", &t.mock.base_url);
        let ext = backend(&t.core, "ext");
        assert_eq!(
            (ext.transport, ext.resolved_transport),
            (TransportSetting::DIRECT, BackendTransport::Direct),
            "the profile's Tor does not move it"
        );
        let hits = t.mock.chat_hits();
        let dials = t.net.dials().len();
        t.turn("qwen3-8b@ext").expect("a direct external turn");
        assert_eq!(t.mock.chat_hits(), hits + 1);
        assert_eq!(t.net.dials().len(), dials, "nothing dialed over Tor");

        repoint(
            &t.core,
            "ext",
            &t.front_url("ext.example"),
            TransportSetting::Default,
        )
        .expect("following the profile, at an https name");
        assert_eq!(
            backend(&t.core, "ext").resolved_transport,
            BackendTransport::Tor
        );
        let front = t.front.local_addr.port();
        let dialed = t.dials_on(|| {
            t.turn("qwen3-8b@ext").expect("an external turn over Tor");
        });
        assert!(!dialed.is_empty(), "it dialed over Tor");
        assert!(
            dialed.iter().all(|(_, port)| *port == front),
            "to the backend's front only: {dialed:?}"
        );
        assert_eq!(t.mock.chat_hits(), hits + 2);
        assert_eq!(
            completion_transports(&t.core).last().cloned().flatten(),
            Some("tor".into()),
            "the Record names Tor as the external turn's transport"
        );
        assert_eq!(t.direct.load(Ordering::SeqCst), 0);
    });
}

impl ExternalCore {
    fn dials_on(&self, act: impl FnOnce()) -> Vec<(u64, u16)> {
        let before = self.net.dials().len();
        act();
        self.net.dials()[before..].to_vec()
    }
}

/// **One isolation group per external backend**: every request to it — two
/// turns, its catalog, a chore — rides one dialer, none of the Eidola
/// backend's, and a new one once its URL changes. Switching it, the last
/// thing on Tor, to `direct` puts Tor to sleep at once.
#[test]
fn an_external_backend_over_tor_keeps_one_isolation_group() {
    run(|| {
        let t = ExternalCore::new();
        add_external(&t.core, "ext", &t.front_url("ext.example"));
        t.core
            .runtime()
            .block_on(
                t.core
                    .set_backend_transport("ext".into(), TransportSetting::TOR),
            )
            .expect("the external backend over Tor");

        let first = t.groups_dialed(|| {
            t.turn("qwen3-8b@ext").expect("a turn");
            t.turn("qwen3-8b@ext").expect("another turn");
        });
        assert_eq!(first.len(), 1, "two turns, one group: {first:?}");
        let catalog = t.groups_dialed(|| {
            t.core
                .runtime()
                .block_on(t.core.backend_models("ext".into()))
                .expect("its catalog");
        });
        assert_eq!(catalog, first, "its catalog on the same group");
        let routed = t
            .core
            .runtime()
            .block_on(t.core.create_space(None))
            .expect("space")
            .id;
        let post = t
            .core
            .runtime()
            .block_on(t.core.post("Who answers?".into(), Some(routed.clone())))
            .expect("post");
        t.core
            .runtime()
            .block_on(
                t.core
                    .set_space_router_model(routed.clone(), Some("qwen3-8b@ext".into())),
            )
            .expect("route on the external backend");
        let chore = t.groups_dialed(|| {
            let _ = t.core.runtime().block_on(
                t.core
                    .plan_notifications(routed.clone(), post.action_id.clone()),
            );
        });
        assert_eq!(chore, first, "a chore on the same group");
        let account = t.groups_dialed(|| {
            t.core
                .runtime()
                .block_on(t.core.account_balances("eidola"))
                .expect("balances");
        });
        assert!(
            !account.is_empty() && account.is_disjoint(&first),
            "the Eidola backend's are its own"
        );

        repoint(
            &t.core,
            "ext",
            &t.front_url("ext2.example"),
            TransportSetting::TOR,
        )
        .expect("another URL");
        let moved = t.groups_dialed(|| {
            t.turn("qwen3-8b@ext").expect("a turn at the new URL");
        });
        assert_eq!(moved.len(), 1);
        assert!(moved.is_disjoint(&first), "a new URL, a new group");
        assert_eq!(t.direct.load(Ordering::SeqCst), 0);

        // The profile direct, and the backend then: nothing is on Tor.
        t.core
            .runtime()
            .block_on(t.core.set_transport_default(BackendTransport::Direct))
            .expect("the profile direct");
        assert_ne!(
            t.net.dormancy.lock().unwrap().last(),
            Some(&true),
            "the backend still uses Tor"
        );
        t.core
            .runtime()
            .block_on(
                t.core
                    .set_backend_transport("ext".into(), TransportSetting::DIRECT),
            )
            .expect("the backend direct");
        assert_eq!(
            t.net.dormancy.lock().unwrap().last(),
            Some(&true),
            "Tor, used by nothing now, is put to sleep"
        );
    });
}

/// **An external backend reached any way but directly must be https on a
/// public host**: a plain URL, and every loopback, private, link-local,
/// shared, `localhost` or `.local` host, is refused when the setting or the
/// URL is written, with nothing written; and a row that follows the profile
/// from a plain URL, accepted while the profile was direct, is refused at
/// every request once the profile is on Tor, before anything is dialed.
#[test]
fn a_non_direct_external_backend_refuses_plain_and_local_urls() {
    run(|| {
        let t = ExternalCore::new();
        add_external(&t.core, "ext", &t.mock.base_url);
        let refused = |result: Result<(), AppError>, want: TransportTargetRefusal| match result {
            Err(AppError::TransportTargetRefused {
                transport: BackendTransport::Tor,
                refusal,
            }) => assert_eq!(refusal, want),
            other => panic!("refused as {want:?}: {other:?}"),
        };
        refused(
            t.core.runtime().block_on(
                t.core
                    .set_backend_transport("ext".into(), TransportSetting::TOR),
            ),
            TransportTargetRefusal::NotHttps,
        );
        refused(
            t.core.runtime().block_on(
                t.core
                    .set_backend_transport("ext".into(), TransportSetting::Default),
            ),
            TransportTargetRefusal::NotHttps,
        );
        for url in [
            "https://localhost:8443",
            "https://box.localhost",
            "https://printer.local",
            "https://PRINTER.LOCAL.",
            "https://127.0.0.1",
            "https://10.1.2.3",
            "https://172.16.0.1",
            "https://192.168.1.10",
            "https://169.254.0.1",
            "https://100.64.0.1",
            "https://0.0.0.0",
            "https://[::1]",
            "https://[::ffff:192.168.0.1]",
            "https://[fd12::1]",
            "https://[fe80::1]",
        ] {
            let result = repoint(&t.core, "ext", url, TransportSetting::TOR);
            match result {
                Err(AppError::TransportTargetRefused {
                    refusal: TransportTargetRefusal::LocalHost,
                    ..
                }) => {}
                other => panic!("{url} refused as local: {other:?}"),
            }
        }
        let ext = backend(&t.core, "ext");
        assert_eq!(
            ext.transport,
            TransportSetting::DIRECT,
            "nothing was written"
        );
        assert_eq!(ext.base_url.as_deref(), Some(t.mock.base_url.as_str()));

        // Following the profile while it is direct is no refusal...
        t.core
            .runtime()
            .block_on(t.core.set_transport_default(BackendTransport::Direct))
            .expect("the profile direct");
        t.core
            .runtime()
            .block_on(
                t.core
                    .set_backend_transport("ext".into(), TransportSetting::Default),
            )
            .expect("follows a direct profile from a plain URL");
        // ...and once the profile is on Tor, every request is.
        t.core
            .runtime()
            .block_on(t.core.set_transport_default(BackendTransport::Tor))
            .expect("the profile over Tor, under the row");
        let hits = t.mock.chat_hits();
        let groups = t.net.groups();
        let dials = t.net.dials().len();
        match t.turn("qwen3-8b@ext") {
            Err(AppError::TransportTargetRefused {
                refusal: TransportTargetRefusal::NotHttps,
                ..
            }) => {}
            other => panic!("the turn refused: {:?}", other.map(|_| ())),
        }
        match t
            .core
            .runtime()
            .block_on(t.core.backend_models("ext".into()))
        {
            Err(AppError::TransportTargetRefused { .. }) => {}
            other => panic!("the catalog refused: {other:?}"),
        }
        assert_eq!(t.mock.chat_hits(), hits, "nothing was sent");
        assert_eq!(t.net.groups(), groups, "no dialer was made for it");
        assert_eq!(t.net.dials().len(), dials, "nothing was dialed");
        // And its URL cannot be moved to another plain one while it resolves
        // to Tor.
        refused(
            repoint(
                &t.core,
                "ext",
                "http://api.example",
                TransportSetting::Default,
            ),
            TransportTargetRefusal::NotHttps,
        );
        assert_eq!(t.direct.load(Ordering::SeqCst), 0);
    });
}

/// **An external backend's redirect is held to its own rule, every hop**:
/// over Tor its catalog (its one request that follows redirects) follows a
/// hop to another `https` name, and refuses one to a plain URL (`NotHttps`)
/// or to a local host (`LocalHost`) before dialing it: the exit never reads
/// the plain request, and is never asked for the reader's own network.
#[test]
fn an_external_backend_over_tor_holds_every_redirect_hop_to_its_rule() {
    run(|| {
        use wiremock::{Mock, ResponseTemplate, matchers};
        let t = ExternalCore::new();
        let upstream = t.core.runtime().block_on(wiremock::MockServer::start());
        let plain_port = upstream.address().port();
        let front = chat_harness::tls_front_over(
            &t.core,
            &upstream.uri(),
            &["redirector.example", "moved.example"],
        );
        let front_port = front.local_addr.port();
        let to = |location: String| {
            ResponseTemplate::new(302).insert_header("Location", location.as_str())
        };
        t.core.runtime().block_on(async {
            for (path, location) in [
                (
                    "/moved/v1/models",
                    format!("https://moved.example:{front_port}/ok/v1/models"),
                ),
                (
                    "/plain/v1/models",
                    format!("http://plain.example:{plain_port}/ok/v1/models"),
                ),
                (
                    "/lan/v1/models",
                    format!("https://127.0.0.1:{front_port}/ok/v1/models"),
                ),
            ] {
                Mock::given(matchers::path(path))
                    .respond_with(to(location))
                    .mount(&upstream)
                    .await;
            }
            Mock::given(matchers::path("/ok/v1/models"))
                .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                    "object": "list",
                    "data": [{ "id": "m", "object": "model" }],
                })))
                .mount(&upstream)
                .await;
        });
        for id in ["moved", "plain", "lan"] {
            add_external(
                &t.core,
                id,
                &format!("https://redirector.example:{front_port}/{id}"),
            );
            t.core
                .runtime()
                .block_on(
                    t.core
                        .set_backend_transport(id.into(), TransportSetting::TOR),
                )
                .expect("the external backend over Tor");
        }
        let models = |id: &str| t.core.runtime().block_on(t.core.backend_models(id.into()));

        let dialed = t.dials_on(|| {
            let listed = models("moved").expect("a hop to another https name is followed");
            assert_eq!(
                listed.into_iter().map(|m| m.id).collect::<Vec<_>>(),
                vec!["m@moved".to_string()]
            );
        });
        assert_eq!(
            dialed.iter().map(|(_, port)| *port).collect::<Vec<_>>(),
            vec![front_port, front_port],
            "both hops over Tor, to the front"
        );

        for (id, expected) in [
            ("plain", TransportTargetRefusal::NotHttps),
            ("lan", TransportTargetRefusal::LocalHost),
        ] {
            let mut result = None;
            let dialed = t.dials_on(|| result = Some(models(id)));
            match result.expect("ran") {
                Err(AppError::TransportTargetRefused {
                    transport: BackendTransport::Tor,
                    refusal,
                }) if refusal == expected => {}
                other => panic!("`{id}`'s redirect is refused as {expected:?}: {other:?}"),
            }
            assert_eq!(
                dialed.iter().map(|(_, port)| *port).collect::<Vec<_>>(),
                vec![front_port],
                "`{id}`: its first hop alone was dialed"
            );
        }
        let asked = t
            .core
            .runtime()
            .block_on(upstream.received_requests())
            .expect("recorded");
        assert_eq!(
            asked
                .iter()
                .filter(|r| r.url.path() == "/ok/v1/models")
                .count(),
            1,
            "only the followed hop reached its target"
        );
        assert_eq!(t.direct.load(Ordering::SeqCst), 0);
    });
}

/// **The updater follows the profile's transport, not the Eidola
/// backend's**: with the profile on Tor and the Eidola backend direct, the
/// update check goes over Tor; with the profile direct and the Eidola
/// backend on Tor, it does not.
#[test]
fn the_updater_follows_the_profiles_transport() {
    run(|| {
        let (_mock, shim, core, dir) = chat_harness::core_behind_shim(MockConfig::default());
        std::fs::write(
            dir.path().join("config.toml"),
            format!("update_feed = \"{}\"\n", feed_url(&shim)),
        )
        .expect("point the updater at the mock");
        let net = Arc::new(Net::default());
        core.test_use_tor_network(Arc::new(FakeTor(net.clone())));
        let feed = shim.local_addr.port();
        let checked_over_tor = || {
            let before = net.dials().len();
            let _ = core.runtime().block_on(core.update_check());
            net.dials()[before..].iter().any(|(_, port)| *port == feed)
        };

        core.runtime()
            .block_on(core.set_backend_transport("eidola".into(), TransportSetting::DIRECT))
            .expect("the eidola backend direct");
        core.runtime()
            .block_on(core.set_transport_default(BackendTransport::Tor))
            .expect("the profile over Tor");
        assert!(checked_over_tor(), "the profile on Tor: the check over Tor");

        core.runtime()
            .block_on(core.set_backend_transport("eidola".into(), TransportSetting::TOR))
            .expect("the eidola backend over Tor");
        core.runtime()
            .block_on(core.set_transport_default(BackendTransport::Direct))
            .expect("the profile direct");
        assert!(
            !checked_over_tor(),
            "the profile direct: the check direct, whatever the eidola backend says"
        );
    });
}

/// **Nothing constructs Tor while nothing resolves to it**: the profile on
/// Tor, but the Eidola backend direct and an external backend direct — turns
/// on both, an account call and a catalog construct no Tor client, though
/// Tor's status is `not started`, since the updater would use it.
#[test]
fn backends_that_resolve_direct_construct_no_tor() {
    run(|| {
        let t = ExternalCore::new();
        let direct = Arc::new(AtomicUsize::new(0));
        t.core
            .test_set_direct_dialer(Arc::new(CountedDirect(direct.clone())));
        add_external(&t.core, "ext", &t.mock.base_url);
        t.core
            .runtime()
            .block_on(
                t.core
                    .set_backend_transport("eidola".into(), TransportSetting::DIRECT),
            )
            .expect("the eidola backend direct");
        t.turn(MODEL).expect("an Eidola turn");
        t.turn("qwen3-8b@ext").expect("an external turn");
        t.core
            .runtime()
            .block_on(t.core.account_balances("eidola"))
            .expect("balances");
        t.core
            .runtime()
            .block_on(t.core.backend_models("ext".into()))
            .expect("a catalog");
        assert!(
            direct.load(Ordering::SeqCst) > 0,
            "the Eidola backend went direct"
        );
        assert_eq!(t.core.test_tor_constructions(), 0, "no Tor client");
        assert_eq!(t.net.groups(), 0);
        assert_eq!(
            t.core
                .runtime()
                .block_on(t.core.tor_status())
                .expect("status"),
            TorState::NotStarted
        );
        t.core
            .runtime()
            .block_on(t.core.set_transport_default(BackendTransport::Direct))
            .expect("the profile direct");
        assert_eq!(
            t.core
                .runtime()
                .block_on(t.core.tor_status())
                .expect("status"),
            TorState::Off,
            "nothing resolves to Tor"
        );
        assert_eq!(t.core.test_tor_constructions(), 0);
    });
}

/// One non-streaming proxied completion of `model`, asked of the core as the
/// proxy's HTTP surface asks it.
#[cfg(feature = "desktop")]
fn proxied(
    core: &AppCore,
    model: &str,
) -> Result<eidola_app_core::proxy::route::ProxyChatResponse, AppError> {
    let request = eidola_app_core::proxy::route::ProxyChatRequest::from_json(&serde_json::json!({
        "model": model,
        "messages": [{"role": "user", "content": "How do tides work?"}],
    }))
    .expect("a request");
    core.runtime()
        .block_on(core.proxy_chat(request, core.proxy_work().admit().expect("admitted")))
}

/// Expose backend `id` to the proxy.
#[cfg(feature = "desktop")]
fn expose(core: &AppCore, id: &str) {
    core.runtime()
        .block_on(core.set_proxy_backend_exposed(id.into(), true))
        .unwrap_or_else(|e| panic!("expose `{id}`: {e}"));
}

/// **A proxied turn to an external backend on Tor rides that backend's one
/// dialer**: it dials over Tor to the backend's front and nowhere else, on
/// one isolation group, the same group the backend's own turns ride, and the
/// Record names `tor` for it.
#[cfg(feature = "desktop")]
#[test]
fn a_proxied_turn_to_an_external_backend_on_tor_rides_its_one_dialer() {
    run(|| {
        let t = ExternalCore::new();
        add_external(&t.core, "ext", &t.front_url("ext.example"));
        t.core
            .runtime()
            .block_on(
                t.core
                    .set_backend_transport("ext".into(), TransportSetting::TOR),
            )
            .expect("the external backend over Tor");
        expose(&t.core, "ext");
        let hits = t.mock.chat_hits();
        let front = t.front.local_addr.port();

        let dialed = t.dials_on(|| {
            proxied(&t.core, "qwen3-8b@ext").expect("a proxied turn over Tor");
        });
        assert!(!dialed.is_empty(), "it dialed over Tor");
        assert!(
            dialed.iter().all(|(_, port)| *port == front),
            "to the backend's front only: {dialed:?}"
        );
        let proxied_on = groups_of(&dialed);
        assert_eq!(proxied_on.len(), 1, "on one group: {dialed:?}");
        let turn_on = t.groups_dialed(|| {
            t.turn("qwen3-8b@ext").expect("a turn");
        });
        assert_eq!(turn_on, proxied_on, "the backend's one dialer, for both");
        assert_eq!(t.mock.chat_hits(), hits + 2);
        assert_eq!(
            completion_transports(&t.core),
            vec![Some("tor".into()), Some("tor".into())],
            "the Record names Tor for the proxied turn"
        );
        assert_eq!(t.direct.load(Ordering::SeqCst), 0);
    });
}

/// **A proxied turn to an external backend that resolves to Tor at a plain
/// or a local URL is refused before anything is dialed**: rows that follow
/// the profile, accepted at an `http` URL and at a loopback `https` one
/// while the profile was direct, are refused at the proxied request once the
/// profile is on Tor, as `NotHttps` and `LocalHost`, with no dialer made, no
/// dial, and nothing sent.
#[cfg(feature = "desktop")]
#[test]
fn a_proxied_turn_to_a_plain_or_local_backend_on_tor_is_refused() {
    run(|| {
        let t = ExternalCore::new();
        t.core
            .runtime()
            .block_on(t.core.set_transport_default(BackendTransport::Direct))
            .expect("the profile direct");
        add_external(&t.core, "plain", &t.mock.base_url);
        add_external(
            &t.core,
            "loopback",
            &format!("https://127.0.0.1:{}", t.front.local_addr.port()),
        );
        for id in ["plain", "loopback"] {
            t.core
                .runtime()
                .block_on(
                    t.core
                        .set_backend_transport(id.into(), TransportSetting::Default),
                )
                .unwrap_or_else(|e| panic!("`{id}` follows a direct profile: {e}"));
            expose(&t.core, id);
        }
        t.core
            .runtime()
            .block_on(t.core.set_transport_default(BackendTransport::Tor))
            .expect("the profile over Tor, under both rows");

        let hits = t.mock.chat_hits();
        let groups = t.net.groups();
        let dials = t.net.dials().len();
        for (model, want) in [
            ("qwen3-8b@plain", TransportTargetRefusal::NotHttps),
            ("qwen3-8b@loopback", TransportTargetRefusal::LocalHost),
        ] {
            match proxied(&t.core, model) {
                Err(AppError::TransportTargetRefused {
                    transport: BackendTransport::Tor,
                    refusal,
                }) => assert_eq!(refusal, want, "{model}"),
                other => panic!("{model} refused as {want:?}: {:?}", other.map(|_| ())),
            }
        }
        assert_eq!(t.mock.chat_hits(), hits, "nothing was sent");
        assert_eq!(t.net.groups(), groups, "no dialer was made for either");
        assert_eq!(t.net.dials().len(), dials, "nothing was dialed");
        assert_eq!(t.direct.load(Ordering::SeqCst), 0);
    });
}

/// **The proxy's model listing reaches each backend the way it resolves**:
/// the Eidola backend, following the profile onto Tor, over Tor to the shim;
/// an external backend set to Tor over Tor to its front, on its one group,
/// none of the Eidola backend's; and an external backend that is direct,
/// directly, with nothing dialed over Tor to it. Every one of them is in the
/// listing.
#[cfg(feature = "desktop")]
#[test]
fn the_proxys_model_listing_reaches_each_backend_the_way_it_resolves() {
    run(|| {
        let t = ExternalCore::new();
        add_external(&t.core, "ext", &t.front_url("ext.example"));
        t.core
            .runtime()
            .block_on(
                t.core
                    .set_backend_transport("ext".into(), TransportSetting::TOR),
            )
            .expect("the external backend over Tor");
        add_external(&t.core, "plain", &t.mock.base_url);
        for id in ["eidola", "ext", "plain"] {
            expose(&t.core, id);
        }
        assert_eq!(
            backend(&t.core, "eidola").resolved_transport,
            BackendTransport::Tor
        );
        assert_eq!(
            backend(&t.core, "plain").resolved_transport,
            BackendTransport::Direct
        );
        // The Eidola backend's URL is the shim's.
        let shim = url::Url::parse(
            backend(&t.core, "eidola")
                .base_url
                .as_deref()
                .expect("the shim's URL"),
        )
        .expect("a URL")
        .port()
        .expect("a port");
        let (front, plain) = (t.front.local_addr.port(), t.mock.port());
        let models_hits = t.mock.models_hits();

        let mut listed = Vec::new();
        let dialed = t.dials_on(|| {
            listed = t
                .core
                .runtime()
                .block_on(t.core.proxy_models())
                .expect("the proxy's listing")
                .into_iter()
                .map(|m| m.id)
                .collect();
        });
        assert!(listed.iter().any(|id| id == MODEL), "Eidola's: {listed:?}");
        assert!(
            listed.iter().any(|id| id.ends_with("@ext")),
            "the Tor external backend's: {listed:?}"
        );
        assert!(
            listed.iter().any(|id| id.ends_with("@plain")),
            "the direct external backend's: {listed:?}"
        );
        assert_eq!(t.mock.models_hits(), models_hits + 3, "three catalogs");

        let on = |port: u16| -> BTreeSet<u64> {
            dialed
                .iter()
                .filter(|(_, p)| *p == port)
                .map(|(group, _)| *group)
                .collect()
        };
        let (eidola_on, ext_on) = (on(shim), on(front));
        assert!(!eidola_on.is_empty(), "Eidola's over Tor: {dialed:?}");
        assert_eq!(ext_on.len(), 1, "the external one's on one group");
        assert!(eidola_on.is_disjoint(&ext_on), "each on its own groups");
        assert!(on(plain).is_empty(), "the direct one not over Tor");
        assert!(
            dialed.iter().all(|(_, p)| *p == shim || *p == front),
            "to nothing else: {dialed:?}"
        );
        let turn_on = t.groups_dialed(|| {
            t.turn("qwen3-8b@ext").expect("a turn");
        });
        assert_eq!(turn_on, ext_on, "the external backend's one dialer");
        assert_eq!(t.direct.load(Ordering::SeqCst), 0);
    });
}

/// **A proxied turn follows the profile's transport**: the Eidola backend at
/// `default`, a proxied turn goes directly while the profile is direct and
/// over Tor once the profile is on Tor; the row set `direct` takes it
/// directly again whatever the profile says. The Record names each.
#[cfg(feature = "desktop")]
#[test]
fn a_proxied_turn_follows_the_profiles_transport() {
    run(|| {
        let (_mock, _shim, core, _dir) = chat_harness::core_behind_shim(MockConfig::default());
        with_account(&core);
        let net = Arc::new(Net::default());
        core.test_use_tor_network(Arc::new(FakeTor(net.clone())));
        let direct = Arc::new(AtomicUsize::new(0));
        core.test_set_direct_dialer(Arc::new(CountedDirect(direct.clone())));
        expose(&core, "eidola");
        assert_eq!(
            backend(&core, "eidola").transport,
            TransportSetting::Default
        );
        let reached = |core: &AppCore| {
            let (tor, dir) = (net.dials().len(), direct.load(Ordering::SeqCst));
            proxied(core, MODEL).expect("a proxied turn");
            (net.dials().len() > tor, direct.load(Ordering::SeqCst) > dir)
        };
        let (over_tor, directly) = ((true, false), (false, true));

        assert_eq!(reached(&core), directly, "a fresh profile is direct");
        core.runtime()
            .block_on(core.set_transport_default(BackendTransport::Tor))
            .expect("the profile over Tor");
        assert_eq!(reached(&core), over_tor, "following it, over Tor");
        core.runtime()
            .block_on(core.set_backend_transport("eidola".into(), TransportSetting::DIRECT))
            .expect("the eidola backend direct");
        assert_eq!(reached(&core), directly, "its own setting wins");
        assert_eq!(
            completion_transports(&core),
            vec![
                Some("clearnet".into()),
                Some("tor".into()),
                Some("clearnet".into())
            ]
        );
    });
}
