//! An Eidola backend reached over Tor, end to end: a core whose eidola row's
//! transport is `tor`, its Tor dialers taken from a stand-in network
//! (`AppCore::test_use_tor_network`, so nothing here touches the Tor network)
//! whose every isolation group is a numbered dialer over TCP, in front of real
//! attestation (`chat_harness::core_behind_shim`: an in-process
//! `tinfoil-shim-mock` before the mock gateway, verified by the production
//! verifier). The direct route's dialer is replaced by one that fails loudly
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
use eidola_app_core::{AppCore, BackendTransport, TorBlockReason, TorFailure, TorState};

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
            TcpDialer.dial(host, port).await
        })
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

    fn ports(&self) -> [u16; 2] {
        [self.shim.local_addr.port(), self.mock.port()]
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
        .block_on(core.set_backend_transport("eidola".into(), BackendTransport::Tor))
        .expect("the eidola backend goes over Tor");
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
                    "{what} dialed {port}, not the shim or the feed"
                );
            }
        };

        over_tor("an issuance", &|| {
            t.block_on(t.core.account_allocate(100_000))
                .expect("a small allocation");
        });
        over_tor("a turn", &|| {
            t.block_on(t.core.chat("How do tides work?".into(), MODEL.into(), None))
                .expect("a turn over Tor");
        });
        over_tor("an account call", &|| {
            t.block_on(t.core.account_balances()).expect("balances");
        });
        over_tor("a recovery", &|| {
            let recovered = t
                .block_on(t.core.recover_spending_credentials())
                .expect("recovery");
            assert_eq!(recovered.len(), 1, "the turn's stranded hold");
        });
        over_tor("issuance ahead of need", &|| {
            let outcome = t
                .block_on(t.core.test_provision_once())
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
        t.block_on(t.core.account_allocate(1_000_000))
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
                    t.block_on(t.core.account_balances()).expect("balances");
                }) as Box<dyn Fn()>,
            ),
            (
                "another account call",
                Box::new(|| {
                    t.block_on(t.core.account_balances()).expect("balances");
                }),
            ),
            (
                "an issuance",
                Box::new(|| {
                    t.block_on(t.core.account_allocate(1_000_000))
                        .expect("an allocation");
                }),
            ),
            (
                "a recovery",
                Box::new(|| {
                    t.block_on(t.core.recover_spending_credentials())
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
            t.block_on(t.core.wallet_spending_credentials())
                .expect("wallet")
                .is_empty(),
            "nothing spent"
        );
        for (what, result) in [
            (
                "an account call",
                t.block_on(t.core.account_balances()).err(),
            ),
            (
                "an issuance",
                t.block_on(t.core.account_allocate(1_000)).err(),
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
            .block_on(core.set_backend_transport("eidola".into(), BackendTransport::Tor))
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
            .block_on(core.set_backend_transport("eidola".into(), BackendTransport::Direct))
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
            .block_on(core.account_balances())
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
            .block_on(core.set_backend_transport("eidola".into(), BackendTransport::Tor))
            .expect("over Tor");
        assert_eq!(
            core.test_tor_constructions(),
            0,
            "the setting starts nothing"
        );
        assert_eq!(status(&core), TorState::NotStarted);

        core.runtime()
            .block_on(core.account_balances())
            .expect("balances over Tor");
        core.runtime()
            .block_on(core.account_balances())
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
/// written, with the typed refusal; and a transport is refused outright on a
/// backend that is not an Eidola one.
#[test]
fn tor_is_refused_where_the_core_cannot_carry_it() {
    run(|| {
        let _ = rustls::crypto::CryptoProvider::install_default(rustls_rustcrypto::provider());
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
        let refused = core
            .runtime()
            .block_on(core.set_backend_transport("eidola".into(), BackendTransport::Tor))
            .expect_err("no Tor on a host's network");
        assert!(
            matches!(
                refused,
                AppError::TransportUnsupported {
                    transport: BackendTransport::Tor
                }
            ),
            "{refused:?}"
        );
        let eidola = core
            .runtime()
            .block_on(core.list_backends())
            .expect("backends")
            .into_iter()
            .find(|b| b.id == "eidola")
            .expect("the eidola row");
        assert_eq!(
            eidola.transport,
            BackendTransport::Direct,
            "nothing was written"
        );
        assert_eq!(core.test_tor_constructions(), 0);

        core.runtime()
            .block_on(core.add_backend(eidola_app_core::NewBackend {
                id: "acme".into(),
                kind: eidola_app_core::BackendKind::OpenAi,
                display_name: "Acme".into(),
                base_url: Some("https://acme.example".into()),
                api_key: None,
                models_dir: None,
                model_overrides: None,
                engine_path: None,
                auto_start: true,
            }))
            .expect("an external backend");
        assert!(matches!(
            core.runtime()
                .block_on(core.set_backend_transport("acme".into(), BackendTransport::Direct)),
            Err(AppError::Config { .. })
        ));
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
        t.block_on(t.core.account_balances()).expect("balances");
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
        while t.net.dormancy.lock().unwrap().last() != Some(&true) {
            assert!(
                std::time::Instant::now() < deadline,
                "the client went to sleep"
            );
            std::thread::sleep(std::time::Duration::from_millis(20));
        }
        t.block_on(t.core.account_balances()).expect("balances");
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
                t.block_on(t.core.proxy_chat(request))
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
