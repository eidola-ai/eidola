//! Backends reached through the profile's SOCKS pool, end to end: a core
//! whose profile's transport, or a backend's own setting, resolves to
//! `socks5h`, its pool made of in-process SOCKS5 proxies (each a stand-in for
//! one VPN server's in-tunnel proxy, recording every connection it is asked
//! for), in front of real attestation (`chat_harness::core_behind_shim`) and,
//! for an external backend, a TLS front (`chat_harness::tls_front`). The
//! Eidola backend is reached at `https://shim:<port>` and external backends
//! at `*.example` names, which only the stand-in proxies resolve, so a target
//! resolved on this machine would fail. The direct route's dialer is replaced
//! by one that fails loudly (`AppCore::test_set_direct_dialer`), so a request
//! that reached the gateway any way but through the pool is caught.

mod chat_harness;

use std::collections::BTreeSet;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use chat_harness::{
    ChatBehavior, MODEL, MockConfig, MockServer, RefundMode, supported_prompt_cache, with_account,
};
use eidola_app_core::error::AppError;
use eidola_app_core::transport::{BoxFuture, Dialer, PipeStream, TcpDialer};
use eidola_app_core::{
    AppCore, BackendTransport, BackendUpdate, SocksCredentials, SocksEndpoint, SocksFailure,
    SocksPreset, SocksProvider, TransportSetting, TransportTargetRefusal,
};
use tokio::io::{AsyncReadExt as _, AsyncWriteExt as _};

fn run<F>(f: F)
where
    F: FnOnce() + Send + 'static,
{
    std::thread::spawn(f).join().unwrap();
}

/// One connection a stand-in proxy was asked for.
#[derive(Clone, Debug, PartialEq, Eq)]
struct Asked {
    /// The proxy's port: which proxy of the pool carried it.
    proxy: u16,
    /// The authentication methods the client offered.
    methods: Vec<u8>,
    /// The credentials it sent, when the proxy chose them.
    credentials: Option<(String, String)>,
    /// The `CONNECT`'s address type (1 IPv4, 3 a name, 4 IPv6).
    atyp: u8,
    /// The target as sent: a name, or an address.
    host: String,
    port: u16,
}

/// How a stand-in proxy behaves.
#[derive(Clone, Default)]
struct Behaviour {
    /// Choose username/password when it is offered, as a Tor daemon's SOCKS
    /// port does; otherwise no authentication, as a VPN's proxy does.
    prefers_credentials: bool,
    /// Require exactly these credentials.
    requires: Option<(String, String)>,
    /// Refuse every `CONNECT` with this reply code.
    refuse: Option<u8>,
}

/// An in-process SOCKS5 proxy, recording every connection it is asked for
/// and carrying it to this machine: a name under `.example`, or `shim`, is
/// resolved here, by the proxy, to the loopback address.
struct StandIn {
    port: u16,
}

impl StandIn {
    fn start(core: &AppCore, asked: Arc<Mutex<Vec<Asked>>>, behaviour: Behaviour) -> Self {
        let listener = core
            .runtime()
            .block_on(tokio::net::TcpListener::bind("127.0.0.1:0"))
            .expect("bind a stand-in proxy");
        let port = listener.local_addr().unwrap().port();
        core.runtime().spawn(async move {
            loop {
                let Ok((stream, _)) = listener.accept().await else {
                    return;
                };
                let asked = asked.clone();
                let behaviour = behaviour.clone();
                tokio::spawn(async move {
                    let _ = serve(stream, port, asked, behaviour).await;
                });
            }
        });
        StandIn { port }
    }

    fn endpoint(&self) -> SocksEndpoint {
        SocksEndpoint::parse(&format!("127.0.0.1:{}", self.port)).unwrap()
    }
}

async fn serve(
    mut client: tokio::net::TcpStream,
    proxy: u16,
    asked: Arc<Mutex<Vec<Asked>>>,
    behaviour: Behaviour,
) -> std::io::Result<()> {
    let mut head = [0u8; 2];
    client.read_exact(&mut head).await?;
    assert_eq!(head[0], 5, "SOCKS5");
    let mut methods = vec![0u8; head[1] as usize];
    client.read_exact(&mut methods).await?;
    let wants_credentials = behaviour.requires.is_some() || behaviour.prefers_credentials;
    let method = if wants_credentials && methods.contains(&2) {
        2
    } else if behaviour.requires.is_none() && methods.contains(&0) {
        0
    } else {
        0xff
    };
    client.write_all(&[5, method]).await?;
    if method == 0xff {
        return Ok(());
    }
    let mut credentials = None;
    if method == 2 {
        let mut version_len = [0u8; 2];
        client.read_exact(&mut version_len).await?;
        let mut user = vec![0u8; version_len[1] as usize];
        client.read_exact(&mut user).await?;
        let mut plen = [0u8; 1];
        client.read_exact(&mut plen).await?;
        let mut pass = vec![0u8; plen[0] as usize];
        client.read_exact(&mut pass).await?;
        let given = (
            String::from_utf8(user).unwrap(),
            String::from_utf8(pass).unwrap(),
        );
        let ok = behaviour.requires.as_ref().is_none_or(|r| *r == given);
        client.write_all(&[1, if ok { 0 } else { 1 }]).await?;
        if !ok {
            return Ok(());
        }
        credentials = Some(given);
    }
    let mut request = [0u8; 4];
    client.read_exact(&mut request).await?;
    let atyp = request[3];
    let host = match atyp {
        1 => {
            let mut ip = [0u8; 4];
            client.read_exact(&mut ip).await?;
            std::net::Ipv4Addr::from(ip).to_string()
        }
        3 => {
            let mut len = [0u8; 1];
            client.read_exact(&mut len).await?;
            let mut name = vec![0u8; len[0] as usize];
            client.read_exact(&mut name).await?;
            String::from_utf8(name).unwrap()
        }
        4 => {
            let mut ip = [0u8; 16];
            client.read_exact(&mut ip).await?;
            std::net::Ipv6Addr::from(ip).to_string()
        }
        _ => panic!("address type {atyp}"),
    };
    let mut port = [0u8; 2];
    client.read_exact(&mut port).await?;
    let port = u16::from_be_bytes(port);
    asked.lock().unwrap().push(Asked {
        proxy,
        methods,
        credentials,
        atyp,
        host: host.clone(),
        port,
    });
    if let Some(code) = behaviour.refuse {
        client.write_all(&[5, code, 0, 1, 0, 0, 0, 0, 0, 0]).await?;
        return Ok(());
    }
    // The proxy resolves the name: the destinations this suite plays are all
    // on this machine.
    let resolved = if host == "shim" || host.ends_with(".example") {
        "127.0.0.1".to_string()
    } else {
        host
    };
    let mut upstream = match tokio::net::TcpStream::connect((resolved.as_str(), port)).await {
        Ok(upstream) => upstream,
        Err(_) => {
            client.write_all(&[5, 5, 0, 1, 0, 0, 0, 0, 0, 0]).await?;
            return Ok(());
        }
    };
    client.write_all(&[5, 0, 0, 1, 127, 0, 0, 1, 0, 0]).await?;
    let _ = tokio::io::copy_bidirectional(&mut client, &mut upstream).await;
    Ok(())
}

/// The direct route's dialer, for a core whose backend is on the pool:
/// counts what it was asked for and fails loudly.
struct NoDirect(Arc<AtomicUsize>);

impl Dialer for NoDirect {
    fn dial<'a>(&'a self, host: &'a str, port: u16) -> BoxFuture<'a, std::io::Result<PipeStream>> {
        self.0.fetch_add(1, Ordering::SeqCst);
        Box::pin(
            async move { panic!("a SOCKS backend's request was dialed directly to {host}:{port}") },
        )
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

struct SocksCore {
    mock: MockServer,
    shim: tinfoil_shim_mock::RunningShim,
    core: AppCore,
    _dir: tempfile::TempDir,
    proxies: Vec<StandIn>,
    asked: Arc<Mutex<Vec<Asked>>>,
    direct: Arc<AtomicUsize>,
}

impl SocksCore {
    fn block_on<T>(&self, f: impl std::future::Future<Output = T>) -> T {
        self.core.runtime().block_on(f)
    }

    /// The connections the pool was asked for while `act` ran.
    fn asked_during(&self, act: impl FnOnce()) -> Vec<Asked> {
        let before = self.asked.lock().unwrap().len();
        act();
        self.asked.lock().unwrap()[before..].to_vec()
    }

    /// Another proxy for the pool, written to it.
    fn add_proxy(&mut self, behaviour: Behaviour) -> SocksEndpoint {
        let proxy = StandIn::start(&self.core, self.asked.clone(), behaviour);
        let endpoint = proxy.endpoint();
        self.block_on(self.core.add_socks_proxy(endpoint.clone(), None))
            .expect("a proxy for the pool");
        self.proxies.push(proxy);
        endpoint
    }
}

/// A core behind real attestation, reached at `https://shim:<port>` through a
/// pool of `proxies` stand-in proxies behaving as `behaviour`, the profile
/// on `socks5h`, its direct dialer failing loudly, its update feed the mock
/// behind the shim's TLS at its address (a relayed route sends nothing but
/// `https`), funded through an account.
fn socks_core(config: MockConfig, proxies: usize, behaviour: Behaviour) -> SocksCore {
    let (mock, shim, core, dir) = chat_harness::core_behind_shim(MockConfig {
        declared_prompt_cache: Some(supported_prompt_cache()),
        ..config
    });
    std::fs::write(
        dir.path().join("config.toml"),
        format!(
            "update_feed = \"https://127.0.0.1:{}\"\n",
            shim.local_addr.port()
        ),
    )
    .expect("point the updater at the mock");
    core.runtime()
        .block_on(core.set_base_url("eidola", format!("https://shim:{}", shim.local_addr.port())))
        .expect("the gateway by a name only the proxies resolve");
    let direct = Arc::new(AtomicUsize::new(0));
    core.test_set_direct_dialer(Arc::new(NoDirect(direct.clone())));
    let mut t = SocksCore {
        mock,
        shim,
        core,
        _dir: dir,
        proxies: Vec::new(),
        asked: Arc::default(),
        direct,
    };
    for _ in 0..proxies {
        t.add_proxy(behaviour.clone());
    }
    t.block_on(t.core.set_transport_default(BackendTransport::Socks5h))
        .expect("the profile, and the eidola backend with it, through the pool");
    with_account(&t.core);
    t.core.test_hold_cache_clock();
    t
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

fn proxies_of(asked: &[Asked]) -> BTreeSet<u16> {
    asked.iter().map(|a| a.proxy).collect()
}

fn credentials_of(asked: &[Asked]) -> BTreeSet<Option<(String, String)>> {
    asked.iter().map(|a| a.credentials.clone()).collect()
}

/// **Every request to a backend on the pool goes through it, and its target
/// as a name**: issuance, a turn, an account call, a recovery, and the
/// updater's check each ask a proxy of the pool for a connection — to the
/// gateway by the name `shim`, sent as a name for the proxy to resolve (no
/// machine but the proxy could), to the feed by its address — and the direct
/// dialer is never asked. The Record says `socks5h`.
/// **A catalog's route moves with the pool exactly when its backend goes
/// through the pool** (`AppCore::catalog_route`, the identity the backend's
/// prefix-cache keys are bound to): a backend following the profile's
/// `socks5h` moves when the pool does; one set to `direct` does not, and
/// moves when it is set back to follow; and once the profile itself is
/// direct, the pool moves nothing.
#[test]
fn a_catalogs_route_moves_with_the_pool_only_through_it() {
    run(|| {
        let mut t = socks_core(MockConfig::default(), 1, Behaviour::default());
        let route = |t: &SocksCore| {
            t.block_on(t.core.catalog_route("eidola".into()))
                .expect("a route")
        };
        let before = route(&t);
        t.add_proxy(Behaviour::default());
        let pooled = route(&t);
        assert_ne!(before, pooled, "following socks5h, the pool is its route");

        t.block_on(
            t.core
                .set_backend_transport("eidola".into(), eidola_app_core::TransportSetting::DIRECT),
        )
        .expect("direct");
        let direct = route(&t);
        assert_ne!(direct, pooled);
        t.add_proxy(Behaviour::default());
        assert_eq!(
            route(&t),
            direct,
            "set to direct, the pool is not its route"
        );

        t.block_on(
            t.core
                .set_backend_transport("eidola".into(), eidola_app_core::TransportSetting::Default),
        )
        .expect("follow the profile");
        assert_ne!(route(&t), direct, "following the profile again, it moved");
        t.block_on(
            t.core
                .set_transport_default(eidola_app_core::BackendTransport::Direct),
        )
        .expect("the profile goes direct");
        let profile_direct = route(&t);
        t.add_proxy(Behaviour::default());
        assert_eq!(
            route(&t),
            profile_direct,
            "the profile direct, the pool moves nothing"
        );
    });
}

#[test]
fn every_request_to_a_socks_backend_goes_through_the_pool_by_name() {
    run(|| {
        let t = socks_core(
            MockConfig {
                chat: ChatBehavior::OkBlockingNoInlineRefund,
                refund: RefundMode::ProvisionalFirst(1),
                ..MockConfig::default()
            },
            2,
            Behaviour::default(),
        );
        let shim = t.shim.local_addr.port();
        let accounts = t.mock.advertised_account_service_port();
        let to_the_gateway = |what: &str, asked: &[Asked]| {
            assert!(!asked.is_empty(), "{what} went through the pool");
            for a in asked {
                assert_eq!(
                    (a.atyp, a.host.as_str(), a.port),
                    (3, "shim", shim),
                    "{what} asked for the gateway by name: {a:?}"
                );
            }
        };
        let to_the_account_service = |what: &str, asked: &[Asked]| {
            assert!(!asked.is_empty(), "{what} went through the pool");
            for a in asked {
                assert_eq!(
                    (a.atyp, a.host.as_str(), a.port),
                    (3, "localhost", accounts),
                    "{what} asked for the account service by name: {a:?}"
                );
            }
        };
        let asked = t.asked_during(|| {
            t.block_on(t.core.account_allocate("eidola", 100_000))
                .expect("an issuance");
        });
        let (account, gateway): (Vec<Asked>, Vec<Asked>) =
            asked.into_iter().partition(|a| a.port == accounts);
        to_the_gateway("an issuance's keys and signature", &gateway);
        to_the_account_service("an issuance's debit", &account);
        let asked = t.asked_during(|| {
            t.block_on(t.core.chat("How do tides work?".into(), MODEL.into(), None))
                .expect("a turn through the pool");
        });
        to_the_gateway("a turn", &asked);
        let asked = t.asked_during(|| {
            t.block_on(t.core.account_balances("eidola"))
                .expect("balances");
        });
        to_the_account_service("an account call", &asked);
        let asked = t.asked_during(|| {
            let recovered = t
                .block_on(t.core.recover_spending_credentials("eidola"))
                .expect("recovery");
            assert_eq!(recovered.len(), 1, "the turn's stranded hold");
        });
        to_the_gateway("a recovery", &asked);

        let feed = t.shim.local_addr.port();
        let asked = t.asked_during(|| {
            let _ = t.block_on(t.core.update_check());
        });
        assert!(
            asked
                .iter()
                .any(|a| (a.atyp, a.host.as_str(), a.port) == (1, "127.0.0.1", feed)),
            "the update check went through the pool, its address as an address: {asked:?}"
        );

        assert_eq!(
            t.direct.load(Ordering::SeqCst),
            0,
            "nothing dialed directly"
        );
        let transports = completion_transports(&t.core);
        assert!(!transports.is_empty());
        assert!(
            transports.iter().all(|t| t.as_deref() == Some("socks5h")),
            "the Record names the pool as every completion's transport: {transports:?}"
        );
    });
}

/// **Each isolation group keeps one proxy and credentials of its own, and
/// live groups spread across the pool**: with three proxies, two lineages'
/// pooled clients each ride one proxy, never the same one; an account call
/// made while both live takes the third; every connection offers fresh
/// credentials beside no authentication, and a proxy that prefers them (a
/// Tor daemon's SOCKS port) receives the same ones for a group's every
/// connection and different ones for every other group.
#[test]
fn each_group_keeps_one_proxy_and_live_groups_spread_across_the_pool() {
    run(|| {
        let t = socks_core(
            MockConfig {
                chat: ChatBehavior::OkBlockingNoInlineRefund,
                ..MockConfig::default()
            },
            3,
            Behaviour {
                prefers_credentials: true,
                ..Behaviour::default()
            },
        );
        t.block_on(t.core.account_allocate("eidola", 1_000_000))
            .expect("an allocation");
        assert!(
            t.core.test_socks_live_groups().is_empty(),
            "the issuance's group ended with its client"
        );

        let space = t.block_on(t.core.create_space(None)).expect("space").id;
        let mut agents = Vec::new();
        for label in ["Ada", "Grace"] {
            agents.push(
                t.block_on(t.core.add_space_participant(
                    space.clone(),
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
        let answer = |agent: &str| {
            t.asked_during(|| {
                let post = t
                    .block_on(
                        t.core
                            .post_reply("Over to you.".into(), Some(space.clone()), None),
                    )
                    .expect("post");
                let (tx, _rx) = tokio::sync::mpsc::unbounded_channel();
                t.block_on(t.core.respond_stream_as(
                    space.clone(),
                    agent.to_string(),
                    post.action_id,
                    tx,
                ))
                .expect("the agent answers");
            })
        };
        let mut lineages = Vec::new();
        for agent in &agents {
            let mut asked = answer(agent);
            asked.extend(answer(agent));
            assert_eq!(
                proxies_of(&asked).len(),
                1,
                "a lineage's turns ride one proxy: {asked:?}"
            );
            assert_eq!(
                credentials_of(&asked).len(),
                1,
                "with one set of credentials"
            );
            lineages.push(asked);
        }
        for asked in &lineages {
            for a in asked {
                assert_eq!(a.methods, [0, 2], "no authentication, or fresh credentials");
                let (user, pass) = a.credentials.clone().expect("the proxy chose credentials");
                assert_eq!((user.len(), pass.len()), (32, 32), "128 random bits each");
                assert_ne!(user, pass);
            }
        }
        assert!(
            proxies_of(&lineages[0]).is_disjoint(&proxies_of(&lineages[1])),
            "two live groups never share a proxy while another is free"
        );
        assert!(credentials_of(&lineages[0]).is_disjoint(&credentials_of(&lineages[1])));
        assert_eq!(
            t.core.test_socks_live_groups().len(),
            2,
            "both lineages' pooled clients hold their proxies"
        );

        let account = t.asked_during(|| {
            t.block_on(t.core.account_balances("eidola"))
                .expect("balances");
        });
        let held: BTreeSet<u16> = lineages.iter().flat_map(|a| proxies_of(a)).collect();
        assert_eq!(proxies_of(&account).len(), 1);
        assert!(
            proxies_of(&account).is_disjoint(&held),
            "the third group takes the proxy neither lineage holds"
        );
        for lineage in &lineages {
            assert!(credentials_of(&account).is_disjoint(&credentials_of(lineage)));
        }
        assert_eq!(t.direct.load(Ordering::SeqCst), 0);
    });
}

/// **Credentials configured for a proxy are used as given, and only them.**
#[test]
fn configured_credentials_are_used_as_given() {
    run(|| {
        let mut t = socks_core(MockConfig::default(), 0, Behaviour::default());
        let given = ("alice".to_string(), "s3cret".to_string());
        let endpoint = t.add_proxy(Behaviour {
            requires: Some(given.clone()),
            ..Behaviour::default()
        });
        t.block_on(t.core.add_socks_proxy(
            endpoint.clone(),
            Some(SocksCredentials {
                username: given.0.clone(),
                password: given.1.clone(),
            }),
        ))
        .expect("its credentials");
        let asked = t.asked_during(|| {
            t.block_on(t.core.account_balances("eidola"))
                .expect("balances");
            t.block_on(t.core.account_balances("eidola"))
                .expect("balances");
        });
        assert!(!asked.is_empty());
        for a in &asked {
            assert_eq!(a.methods, [2], "only username and password offered");
            assert_eq!(a.credentials.as_ref(), Some(&given));
        }
        let pool = t.block_on(t.core.socks_pool()).expect("pool");
        assert_eq!(pool.proxies[0].username.as_deref(), Some("alice"));
        let listed = serde_json::to_string(&pool).unwrap();
        assert!(!listed.contains("s3cret"), "the password is never surfaced");
    });
}

/// **A dial the pool cannot complete fails with its reason, sends nothing
/// and is retried nowhere**: a proxy that refuses the `CONNECT` fails the
/// turn with its reply code; nothing reaches the shim or the gateway,
/// nothing is issued or spent, and the direct dialer is never asked. With a
/// working proxy beside it, a request given the refusing one fails having
/// asked that proxy alone. A proxy that refuses the credentials, one that is
/// not there (the VPN off), and an empty pool are each refused with their
/// own reason.
#[test]
fn a_failed_socks_dial_fails_with_its_reason_and_sends_nothing() {
    run(|| {
        let mut t = socks_core(MockConfig::default(), 0, Behaviour::default());
        let refusing = t.add_proxy(Behaviour {
            refuse: Some(5),
            ..Behaviour::default()
        });
        let err = t
            .block_on(t.core.chat("How do tides work?".into(), MODEL.into(), None))
            .expect_err("refused at the proxy");
        match &err {
            AppError::Socks {
                failure: SocksFailure::Refused { proxy, code: 5 },
            } => assert_eq!(proxy, &refusing.to_string()),
            other => panic!("refused with the proxy's code: {other:?}"),
        }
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

        // A working proxy beside it: a request given the refusing one is not
        // moved to the other.
        let working = t.add_proxy(Behaviour::default());
        let mut failed = 0;
        for _ in 0..16 {
            // The account service's address, asked of the gateway and kept,
            // so the call below is one request; a failed request forgets it.
            assert!(
                (0..32).any(|_| t.block_on(t.core.account_service_url("eidola")).is_ok()),
                "the gateway named its account service through the working proxy"
            );
            let mut result = None;
            let asked = t.asked_during(|| {
                result = Some(t.block_on(t.core.account_balances("eidola")));
            });
            if result.expect("a result").is_err() {
                failed += 1;
                assert_eq!(
                    asked.iter().map(|a| a.proxy).collect::<Vec<_>>(),
                    vec![t.proxies[0].port],
                    "it asked the refusing proxy, once, and nothing else"
                );
            }
        }
        assert!(failed > 0, "some request was given the refusing proxy");
        t.block_on(t.core.remove_socks_proxy(working)).unwrap();
        t.block_on(t.core.remove_socks_proxy(refusing)).unwrap();

        let fails_with = |t: &SocksCore| {
            t.block_on(t.core.account_balances("eidola"))
                .expect_err("not carried")
        };
        assert!(
            matches!(
                fails_with(&t),
                AppError::Socks {
                    failure: SocksFailure::EmptyPool
                }
            ),
            "an empty pool"
        );

        let gone = {
            let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
            listener.local_addr().unwrap().port()
        };
        let absent = SocksEndpoint::parse(&format!("127.0.0.1:{gone}")).unwrap();
        t.block_on(t.core.add_socks_proxy(absent.clone(), None))
            .expect("a proxy that is not there");
        match fails_with(&t) {
            AppError::Socks {
                failure: SocksFailure::Unreachable { proxy, .. },
            } => assert_eq!(proxy, absent.to_string()),
            other => panic!("unreachable: {other:?}"),
        }
        t.block_on(t.core.remove_socks_proxy(absent)).unwrap();

        let strict = t.add_proxy(Behaviour {
            requires: Some(("someone".into(), "else".into())),
            ..Behaviour::default()
        });
        match fails_with(&t) {
            AppError::Socks {
                failure: SocksFailure::AuthRefused { proxy },
            } => assert_eq!(proxy, strict.to_string()),
            other => panic!("authentication refused: {other:?}"),
        }
        assert_eq!(t.direct.load(Ordering::SeqCst), 0, "no fallback");
    });
}

/// **Changing the pool rotates the keys and retires the clients made through
/// it**: a lineage's pooled client and its prefix-cache key are gone at the
/// write that adds a proxy, and the next turn sends a key no request through
/// the old pool carried; credentials set on a proxy are a change too; a write
/// that changes nothing keeps both. With the Eidola backend direct, a change
/// of the pool touches neither its key nor its client.
#[test]
fn a_pool_change_retires_pooled_clients_and_rotates_keys() {
    run(|| {
        let mut t = socks_core(
            MockConfig {
                chat: ChatBehavior::OkBlockingNoInlineRefund,
                ..MockConfig::default()
            },
            1,
            Behaviour::default(),
        );
        let lineages = |t: &SocksCore| {
            t.block_on(t.core.test_prefix_cache_lineages())
                .expect("lineages")
                .len()
        };
        let last_key = |t: &SocksCore| {
            t.mock
                .chat_cache_keys()
                .last()
                .cloned()
                .flatten()
                .expect("a key")
        };
        let turn = |t: &SocksCore, space: Option<String>| {
            t.block_on(
                t.core
                    .chat("How do tides work?".into(), MODEL.into(), space),
            )
            .expect("a turn through the pool")
            .space_id
        };
        let space = turn(&t, None);
        assert_eq!(t.core.test_pooled_clients().len(), 1);
        assert_eq!(lineages(&t), 1);
        let first = last_key(&t);

        // The same proxy written again, unchanged: nothing moves.
        let endpoint = t.proxies[0].endpoint();
        t.block_on(t.core.add_socks_proxy(endpoint.clone(), None))
            .expect("the same proxy");
        assert_eq!(t.core.test_pooled_clients().len(), 1, "nothing changed");
        assert_eq!(lineages(&t), 1);

        t.add_proxy(Behaviour::default());
        assert!(
            t.core.test_pooled_clients().is_empty(),
            "retired at the write"
        );
        assert_eq!(lineages(&t), 0, "the key is forgotten at the write");
        turn(&t, Some(space.clone()));
        let second = last_key(&t);
        assert_ne!(second, first, "a key never travels through two pools");

        t.block_on(t.core.add_socks_proxy(
            endpoint.clone(),
            Some(SocksCredentials {
                username: "u".into(),
                password: "p".into(),
            }),
        ))
        .expect("credentials of its own");
        assert!(t.core.test_pooled_clients().is_empty());
        assert_eq!(lineages(&t), 0, "credentials are part of the pool");

        // The Eidola backend direct, at an address this machine reaches: the
        // pool is not what it is reached over.
        t.core
            .test_set_direct_dialer(Arc::new(CountedDirect(Arc::default())));
        t.block_on(
            t.core
                .set_backend_transport("eidola".into(), TransportSetting::DIRECT),
        )
        .expect("the eidola backend direct");
        t.block_on(t.core.set_base_url(
            "eidola",
            format!("https://127.0.0.1:{}", t.shim.local_addr.port()),
        ))
        .expect("by its address");
        turn(&t, Some(space.clone()));
        assert_eq!(lineages(&t), 1);
        let proxy = t.proxies[1].endpoint();
        t.block_on(t.core.remove_socks_proxy(proxy))
            .expect("a proxy fewer");
        assert_eq!(lineages(&t), 1, "a direct backend's key stands");
        assert_eq!(
            t.core.test_pooled_clients().len(),
            1,
            "and so does its client: the pool is not what it was built over"
        );
        assert_eq!(
            completion_transports(&t.core),
            vec![
                Some("socks5h".into()),
                Some("socks5h".into()),
                Some("clearnet".into())
            ]
        );
    });
}

/// **The proxy of the server a VPN is connected to is never in the pool**:
/// Mullvad's and IVPN's are refused when added, by every spelling the dialer
/// would reach them by (an IPv4-mapped IPv6 address, the C library's numeric
/// forms, a name's case and trailing dot), and nothing is written; a
/// provider's list that names them by such a spelling has them dropped.
#[test]
fn the_connected_servers_proxy_is_never_added() {
    run(|| {
        let t = socks_core(MockConfig::default(), 1, Behaviour::default());
        for spec in [
            "10.64.0.1:1080",
            "10.1.0.1:1080",
            "socks5.gw.ivpn.net:1080",
            "[::ffff:10.64.0.1]:1080",
            "[::ffff:10.1.0.1]:1080",
            "[::ffff:a40:1]:1080",
            "10.64.1:1080",
            "0xa400001:1080",
            "Socks5.GW.ivpn.net.:1080",
        ] {
            let err = t
                .block_on(
                    t.core
                        .add_socks_proxy(SocksEndpoint::parse(spec).unwrap(), None),
                )
                .expect_err("refused");
            assert!(matches!(err, AppError::Config { .. }), "{spec}: {err:?}");
        }
        // A value over the control protocol arrives as a struct, never
        // through `parse`: a host the dialer would read as a URI authority
        // naming 10.64.0.1 is refused just the same.
        for host in ["ignored@10.64.0.1", "user:pass@10.1.0.1", "10.64.0.1/x"] {
            let err = t
                .block_on(t.core.add_socks_proxy(
                    SocksEndpoint {
                        host: host.to_string(),
                        port: 1080,
                    },
                    None,
                ))
                .expect_err("refused");
            assert!(matches!(err, AppError::Config { .. }), "{host}: {err:?}");
        }
        assert_eq!(
            t.block_on(t.core.socks_pool()).unwrap().proxies.len(),
            1,
            "nothing written"
        );

        let list = Arc::new(Mutex::new(mullvad_list(&[
            ("se", "se-sto-wg-socks5-001.relays.mullvad.net", 1080, true),
            ("se", "0xa400001", 1080, true),
            ("se", "10.1.1", 1080, true),
            ("se", "012.0100.0.1", 1080, true),
        ])));
        let (url, _) = serve_list(&t.core, list);
        t.core.test_set_socks_list_url(url);
        t.block_on(t.core.set_socks_preset(Some(SocksPreset {
            provider: SocksProvider::Mullvad,
            countries: Vec::new(),
        })))
        .expect("Mullvad's list");
        let listed: Vec<String> = t
            .block_on(t.core.socks_pool())
            .unwrap()
            .proxies
            .into_iter()
            .filter(|p| p.provider.is_some())
            .map(|p| p.endpoint.to_string())
            .collect();
        assert_eq!(
            listed,
            ["se-sto-wg-socks5-001.relays.mullvad.net:1080"],
            "the connected server's proxy dropped from the list, by any spelling"
        );
    });
}

/// A one-route HTTP server answering every request with `body`, counting
/// them.
fn serve_list(core: &AppCore, body: Arc<Mutex<String>>) -> (String, Arc<AtomicUsize>) {
    serve_list_gated(core, body, Gate::default())
}

/// Holds the next request [`serve_list_gated`] receives until it is let go.
type Gate = Arc<Mutex<Option<tokio::sync::oneshot::Receiver<()>>>>;

/// [`serve_list`], each request first waiting on the gate when one is set
/// (the first to arrive takes it), then answered with `body` as it is then.
fn serve_list_gated(
    core: &AppCore,
    body: Arc<Mutex<String>>,
    gate: Gate,
) -> (String, Arc<AtomicUsize>) {
    let listener = core
        .runtime()
        .block_on(tokio::net::TcpListener::bind("127.0.0.1:0"))
        .unwrap();
    let url = format!("http://{}/relays", listener.local_addr().unwrap());
    let hits = Arc::new(AtomicUsize::new(0));
    let counted = hits.clone();
    core.runtime().spawn(async move {
        loop {
            let Ok((mut stream, _)) = listener.accept().await else {
                return;
            };
            counted.fetch_add(1, Ordering::SeqCst);
            let held = gate.lock().unwrap().take();
            let body = body.clone();
            tokio::spawn(async move {
                let mut buf = [0u8; 4096];
                let _ = stream.read(&mut buf).await;
                if let Some(held) = held {
                    let _ = held.await;
                }
                let body = body.lock().unwrap().clone();
                let head = format!(
                    "HTTP/1.1 200 OK\r\ncontent-type: application/json\r\ncontent-length: {}\r\n\
                     connection: close\r\n\r\n",
                    body.len()
                );
                let _ = stream.write_all(head.as_bytes()).await;
                let _ = stream.write_all(body.as_bytes()).await;
            });
        }
    });
    (url, hits)
}

/// Mullvad's list as it is shaped: `(country, proxy name, proxy port,
/// active)` per relay.
fn mullvad_list(relays: &[(&str, &str, u16, bool)]) -> String {
    let rows: Vec<serde_json::Value> = relays
        .iter()
        .map(|(country, socks, port, active)| {
            serde_json::json!({
                "hostname": socks.replace("-socks5", ""),
                "country_code": country,
                "active": active,
                "type": "wireguard",
                "socks_name": socks,
                "socks_port": port,
            })
        })
        .collect();
    serde_json::to_string(&rows).unwrap()
}

/// **A preset fills the pool from the provider's list**: only active
/// relays in the chosen countries, never the connected server's proxy; a
/// proxy entered by hand stays; fetched again unchanged, nothing moves;
/// fetched again with other servers, the pool follows and the keys and
/// clients made through it go; a fetch that names nothing writes nothing;
/// clearing the preset removes its proxies and keeps the rest.
#[test]
fn a_preset_fills_the_pool_from_the_providers_list() {
    run(|| {
        let t = socks_core(
            MockConfig {
                chat: ChatBehavior::OkBlockingNoInlineRefund,
                ..MockConfig::default()
            },
            1,
            Behaviour::default(),
        );
        // Two more proxies, reachable by the name `localhost`, for the list.
        let listed = StandIn::start(&t.core, t.asked.clone(), Behaviour::default());
        let other = StandIn::start(&t.core, t.asked.clone(), Behaviour::default());
        let list = Arc::new(Mutex::new(mullvad_list(&[
            ("se", "localhost", listed.port, true),
            ("se", "se-sto-wg-socks5-002.relays.mullvad.net", 1080, false),
            ("nl", "nl-ams-wg-socks5-001.relays.mullvad.net", 1080, true),
            ("us", "us-nyc-wg-socks5-001.relays.mullvad.net", 1080, true),
            ("se", "10.64.0.1", 1080, true),
        ])));
        let (url, hits) = serve_list(&t.core, list.clone());
        t.core.test_set_socks_list_url(url);
        let hosts = |t: &SocksCore| -> Vec<(String, Option<SocksProvider>)> {
            t.block_on(t.core.socks_pool())
                .unwrap()
                .proxies
                .into_iter()
                .map(|p| (p.endpoint.to_string(), p.provider))
                .collect()
        };
        let by_hand = t.proxies[0].endpoint().to_string();
        let mullvad = Some(SocksProvider::Mullvad);
        let lineages = |t: &SocksCore| t.block_on(t.core.test_prefix_cache_lineages()).unwrap();

        let preset = SocksPreset {
            provider: SocksProvider::Mullvad,
            countries: vec!["SE".into(), "nl".into()],
        };
        t.block_on(t.core.set_socks_preset(Some(preset.clone())))
            .expect("Mullvad's list");
        assert_eq!(
            hosts(&t),
            vec![
                (by_hand.clone(), None),
                (format!("localhost:{}", listed.port), mullvad),
                (
                    "nl-ams-wg-socks5-001.relays.mullvad.net:1080".into(),
                    mullvad
                ),
            ],
            "active relays in Sweden and the Netherlands, not the connected server's"
        );
        let pool = t.block_on(t.core.socks_pool()).unwrap();
        assert_eq!(
            pool.preset.map(|p| p.countries),
            Some(vec!["nl".to_string(), "se".to_string()])
        );
        assert!(pool.refreshed_at.is_some());

        // The list down to what this machine can reach, then a turn.
        *list.lock().unwrap() = mullvad_list(&[("se", "localhost", listed.port, true)]);
        t.block_on(t.core.refresh_socks_preset())
            .expect("fetched again");
        assert_eq!(
            hosts(&t),
            vec![
                (by_hand.clone(), None),
                (format!("localhost:{}", listed.port), mullvad),
            ],
            "the pool follows the list"
        );
        let space = t
            .block_on(t.core.chat("How do tides work?".into(), MODEL.into(), None))
            .expect("a turn")
            .space_id;
        assert_eq!(t.core.test_pooled_clients().len(), 1);
        let keys = lineages(&t);
        assert_eq!(keys.len(), 1);

        let fetched = hits.load(Ordering::SeqCst);
        t.block_on(t.core.refresh_socks_preset())
            .expect("unchanged");
        assert_eq!(hits.load(Ordering::SeqCst), fetched + 1, "it was fetched");
        assert_eq!(lineages(&t), keys, "an unchanged list keeps every key");
        assert_eq!(t.core.test_pooled_clients().len(), 1, "and the client");

        *list.lock().unwrap() = mullvad_list(&[("se", "localhost", other.port, true)]);
        t.block_on(t.core.refresh_socks_preset())
            .expect("other servers");
        assert!(lineages(&t).is_empty(), "the pool moved: its keys go");
        assert!(t.core.test_pooled_clients().is_empty(), "and its clients");
        t.block_on(t.core.chat(
            "And why two a day?".into(),
            MODEL.into(),
            Some(space.clone()),
        ))
        .expect("a turn through the new pool");

        // A list that names nothing in the countries asked for writes nothing.
        let err = t
            .block_on(t.core.set_socks_preset(Some(SocksPreset {
                provider: SocksProvider::Mullvad,
                countries: vec!["de".into()],
            })))
            .expect_err("nothing in Germany");
        assert!(matches!(err, AppError::NotConfigured { .. }), "{err:?}");
        assert_eq!(
            t.block_on(t.core.socks_pool())
                .unwrap()
                .preset
                .map(|p| p.countries),
            Some(vec!["nl".to_string(), "se".to_string()]),
            "the preset stands"
        );
        assert_eq!(hosts(&t).len(), 2);

        t.block_on(t.core.set_socks_preset(None))
            .expect("no preset");
        assert_eq!(hosts(&t), vec![(by_hand.clone(), None)], "the hand's stays");
        assert_eq!(t.block_on(t.core.socks_pool()).unwrap().preset, None);
        assert_eq!(t.direct.load(Ordering::SeqCst), 0);
    });
}

/// **A refresh never undoes a preset set while it fetched**: a refresh held
/// at the provider's list while the country filter moves, and another while
/// the preset is cleared, each finds its preset gone when its list arrives
/// and writes nothing — the newer word stands, and neither is an error.
#[test]
fn a_refresh_never_undoes_a_preset_set_while_it_fetched() {
    run(|| {
        let t = socks_core(MockConfig::default(), 1, Behaviour::default());
        let list = Arc::new(Mutex::new(mullvad_list(&[
            ("se", "se-sto-wg-socks5-001.relays.mullvad.net", 1080, true),
            ("nl", "nl-ams-wg-socks5-001.relays.mullvad.net", 1080, true),
        ])));
        let gate = Gate::default();
        let (url, hits) = serve_list_gated(&t.core, list, gate.clone());
        t.core.test_set_socks_list_url(url);
        let mullvad = |countries: &[&str]| SocksPreset {
            provider: SocksProvider::Mullvad,
            countries: countries.iter().map(|c| c.to_string()).collect(),
        };
        let listed = |t: &SocksCore| -> (Vec<String>, Option<SocksPreset>) {
            let pool = t.block_on(t.core.socks_pool()).unwrap();
            let mut hosts: Vec<String> = pool
                .proxies
                .into_iter()
                .filter(|p| p.provider.is_some())
                .map(|p| p.endpoint.host)
                .collect();
            hosts.sort();
            (hosts, pool.preset)
        };
        // A refresh held at the list while `during` runs, then let go.
        let refresh_around = |during: &dyn Fn()| {
            let (release, held) = tokio::sync::oneshot::channel();
            *gate.lock().unwrap() = Some(held);
            let fetched = hits.load(Ordering::SeqCst);
            std::thread::scope(|scope| {
                let refresh = scope.spawn(|| t.block_on(t.core.refresh_socks_preset()));
                let started = std::time::Instant::now();
                while hits.load(Ordering::SeqCst) == fetched {
                    assert!(
                        started.elapsed().as_secs() < 30,
                        "the refresh never fetched"
                    );
                    std::thread::sleep(std::time::Duration::from_millis(5));
                }
                during();
                release.send(()).unwrap();
                refresh
                    .join()
                    .unwrap()
                    .expect("a stale refresh is no error");
            });
        };

        t.block_on(t.core.set_socks_preset(Some(mullvad(&[]))))
            .expect("every country");
        assert_eq!(
            listed(&t),
            (
                vec![
                    "nl-ams-wg-socks5-001.relays.mullvad.net".to_string(),
                    "se-sto-wg-socks5-001.relays.mullvad.net".to_string(),
                ],
                Some(mullvad(&[]))
            )
        );

        refresh_around(&|| {
            t.block_on(t.core.set_socks_preset(Some(mullvad(&["se"]))))
                .expect("Sweden alone, mid-refresh");
        });
        assert_eq!(
            listed(&t),
            (
                vec!["se-sto-wg-socks5-001.relays.mullvad.net".to_string()],
                Some(mullvad(&["se"]))
            ),
            "the filter set mid-refresh stands"
        );

        refresh_around(&|| {
            t.block_on(t.core.set_socks_preset(None))
                .expect("no preset, mid-refresh");
        });
        assert_eq!(
            listed(&t),
            (Vec::new(), None),
            "the preset cleared mid-refresh stays cleared"
        );
    });
}

/// **The pool is refused where the core cannot carry it**: on a host's
/// network (the mobile app) the profile's, the eidola row's and the pool's
/// writes are each refused, and nothing is written.
#[test]
fn socks_is_refused_where_the_core_cannot_carry_it() {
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
        let unsupported = |result: Result<(), AppError>| match result {
            Err(AppError::TransportUnsupported {
                transport: BackendTransport::Socks5h,
            }) => {}
            other => panic!("no SOCKS pool on a host's network: {other:?}"),
        };
        unsupported(
            core.runtime()
                .block_on(core.set_transport_default(BackendTransport::Socks5h)),
        );
        unsupported(
            core.runtime()
                .block_on(core.set_backend_transport("eidola".into(), TransportSetting::SOCKS5H)),
        );
        unsupported(
            core.runtime().block_on(
                core.add_socks_proxy(SocksEndpoint::parse("127.0.0.1:1080").unwrap(), None),
            ),
        );
        assert_eq!(
            core.runtime().block_on(core.transport_default()).unwrap(),
            BackendTransport::Direct
        );
        assert!(
            core.runtime()
                .block_on(core.socks_pool())
                .unwrap()
                .proxies
                .is_empty()
        );
    });
}

/// **An external backend on the pool keeps one proxy, by name, and must be
/// https on a public host**: its turns and catalog ride one proxy with one
/// set of credentials, its target sent as its name, none of the Eidola
/// backend's groups; the Record says `socks5h`; a plain or local URL is
/// refused at the write with nothing written.
#[test]
fn an_external_backend_on_the_pool_keeps_one_group_and_needs_https() {
    run(|| {
        let t = socks_core(
            MockConfig {
                chat: ChatBehavior::OkBlockingNoInlineRefund,
                ..MockConfig::default()
            },
            3,
            Behaviour {
                prefers_credentials: true,
                ..Behaviour::default()
            },
        );
        let front = chat_harness::tls_front(&t.core, &t.mock, &["ext.example"]);
        let front_port = front.local_addr.port();
        t.block_on(t.core.add_backend(eidola_app_core::NewBackend {
            id: "ext".into(),
            kind: eidola_app_core::BackendKind::OpenAi,
            display_name: String::new(),
            base_url: Some(t.mock.base_url.clone()),
            api_key: Some("sk-test".into()),
            model_overrides: None,
        }))
        .expect("an external backend");
        match t.block_on(
            t.core
                .set_backend_transport("ext".into(), TransportSetting::SOCKS5H),
        ) {
            Err(AppError::TransportTargetRefused {
                transport: BackendTransport::Socks5h,
                refusal: TransportTargetRefusal::NotHttps,
            }) => {}
            other => panic!("a plain URL refused: {other:?}"),
        }
        match t.block_on(t.core.update_backend(
            "ext".into(),
            BackendUpdate {
                base_url: Some(Some("https://192.168.1.10".into())),
                transport: Some(TransportSetting::SOCKS5H),
                ..BackendUpdate::default()
            },
        )) {
            Err(AppError::TransportTargetRefused {
                refusal: TransportTargetRefusal::LocalHost,
                ..
            }) => {}
            other => panic!("a local host refused: {other:?}"),
        }
        t.block_on(t.core.update_backend(
            "ext".into(),
            BackendUpdate {
                base_url: Some(Some(format!("https://ext.example:{front_port}"))),
                transport: Some(TransportSetting::SOCKS5H),
                ..BackendUpdate::default()
            },
        ))
        .expect("an https name, through the pool");

        let asked = t.asked_during(|| {
            for _ in 0..2 {
                t.block_on(
                    t.core
                        .chat("How do tides work?".into(), "qwen3-8b@ext".into(), None),
                )
                .expect("an external turn through the pool");
            }
            t.block_on(t.core.backend_models("ext".into()))
                .expect("its catalog");
        });
        assert!(!asked.is_empty());
        for a in &asked {
            assert_eq!(
                (a.atyp, a.host.as_str(), a.port),
                (3, "ext.example", front_port),
                "by its name: {a:?}"
            );
        }
        assert_eq!(proxies_of(&asked).len(), 1, "one proxy: {asked:?}");
        assert_eq!(credentials_of(&asked).len(), 1, "one group");
        let account = t.asked_during(|| {
            t.block_on(t.core.account_balances("eidola"))
                .expect("balances");
        });
        assert!(
            credentials_of(&account).is_disjoint(&credentials_of(&asked)),
            "the Eidola backend's groups are its own"
        );
        assert_eq!(
            completion_transports(&t.core).last().cloned().flatten(),
            Some("socks5h".into())
        );
        assert_eq!(t.direct.load(Ordering::SeqCst), 0);
    });
}

/// **A kept dialer still has its pool's list refreshed**: with the profile
/// direct and only an external backend on the pool, that backend's kept
/// group is the only thing drawing on it, and a request through it finds the
/// list a day old and fetches it once in the background, no more within the
/// hour, while the group itself stands.
#[test]
fn a_kept_external_dialer_refreshes_a_stale_list() {
    run(|| {
        let t = socks_core(
            MockConfig {
                chat: ChatBehavior::OkBlockingNoInlineRefund,
                ..MockConfig::default()
            },
            1,
            Behaviour {
                prefers_credentials: true,
                ..Behaviour::default()
            },
        );
        let listed = StandIn::start(
            &t.core,
            t.asked.clone(),
            Behaviour {
                prefers_credentials: true,
                ..Behaviour::default()
            },
        );
        let list = Arc::new(Mutex::new(mullvad_list(&[(
            "se",
            "localhost",
            listed.port,
            true,
        )])));
        let (url, hits) = serve_list(&t.core, list);
        t.core.test_set_socks_list_url(url);
        t.block_on(t.core.set_socks_preset(Some(SocksPreset {
            provider: SocksProvider::Mullvad,
            countries: Vec::new(),
        })))
        .expect("Mullvad's list");
        assert_eq!(hits.load(Ordering::SeqCst), 1);

        let front = chat_harness::tls_front(&t.core, &t.mock, &["ext.example"]);
        t.block_on(t.core.add_backend(eidola_app_core::NewBackend {
            id: "ext".into(),
            kind: eidola_app_core::BackendKind::OpenAi,
            display_name: String::new(),
            base_url: Some(format!("https://ext.example:{}", front.local_addr.port())),
            api_key: Some("sk-test".into()),
            model_overrides: None,
        }))
        .expect("an external backend");
        t.block_on(
            t.core
                .set_backend_transport("ext".into(), TransportSetting::SOCKS5H),
        )
        .expect("through the pool");
        t.block_on(t.core.set_transport_default(BackendTransport::Direct))
            .expect("the profile direct: nothing else draws on the pool");

        let catalog = || {
            t.block_on(t.core.backend_models("ext".into()))
                .expect("its catalog through the pool");
        };
        let mut asked = t.asked_during(catalog);
        assert_eq!(
            hits.load(Ordering::SeqCst),
            1,
            "a fresh list is not fetched"
        );

        t.block_on(
            t.core
                .test_age_socks_list(std::time::Duration::from_secs(2 * 24 * 60 * 60)),
        )
        .expect("the list two days old");
        let aged = t.block_on(t.core.socks_pool()).unwrap().refreshed_at;
        asked.extend(t.asked_during(catalog));
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
        while t.block_on(t.core.socks_pool()).unwrap().refreshed_at == aged {
            assert!(
                std::time::Instant::now() < deadline,
                "a request through the kept dialer refreshes a stale list"
            );
            std::thread::sleep(std::time::Duration::from_millis(20));
        }
        assert_eq!(hits.load(Ordering::SeqCst), 2, "fetched once");

        t.block_on(
            t.core
                .test_age_socks_list(std::time::Duration::from_secs(2 * 24 * 60 * 60)),
        )
        .expect("stale again");
        asked.extend(t.asked_during(catalog));
        std::thread::sleep(std::time::Duration::from_millis(200));
        assert_eq!(hits.load(Ordering::SeqCst), 2, "not again within the hour");
        assert!(!asked.is_empty());
        assert_eq!(
            credentials_of(&asked).len(),
            1,
            "one group throughout: the refresh left it standing"
        );
        assert_eq!(t.direct.load(Ordering::SeqCst), 0);
    });
}

/// **The updater follows the profile's transport**: with the profile on the
/// pool and the Eidola backend direct, the update check goes through the
/// pool; with the profile direct and the Eidola backend on the pool, it does
/// not.
#[test]
fn the_updater_follows_the_profiles_transport() {
    run(|| {
        let t = socks_core(MockConfig::default(), 1, Behaviour::default());
        t.core
            .test_set_direct_dialer(Arc::new(CountedDirect(Arc::default())));
        let feed = t.shim.local_addr.port();
        let through_the_pool = || {
            let asked = t.asked_during(|| {
                let _ = t.block_on(t.core.update_check());
            });
            asked.iter().any(|a| a.port == feed)
        };
        t.block_on(
            t.core
                .set_backend_transport("eidola".into(), TransportSetting::DIRECT),
        )
        .expect("the eidola backend direct");
        assert!(through_the_pool(), "the profile on the pool: the check too");

        t.block_on(
            t.core
                .set_backend_transport("eidola".into(), TransportSetting::SOCKS5H),
        )
        .expect("the eidola backend on the pool");
        t.block_on(t.core.set_transport_default(BackendTransport::Direct))
            .expect("the profile direct");
        assert!(
            !through_the_pool(),
            "the profile direct: the check direct, whatever the eidola backend says"
        );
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

/// An external backend `id` at `base_url`, reached as `transport` says.
#[cfg(feature = "desktop")]
fn add_external(core: &AppCore, id: &str, base_url: &str, transport: TransportSetting) {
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
    core.runtime()
        .block_on(core.set_backend_transport(id.into(), transport))
        .expect("its transport");
}

/// **A proxied turn to the Eidola backend on the pool goes through it, by
/// name**: with the Eidola backend following the profile onto `socks5h` and
/// the wallet already funded, a proxied turn asks one proxy of the pool, with
/// one set of credentials, for the gateway as the name `shim`; the direct
/// dialer is never asked, and the Record says `socks5h`.
#[cfg(feature = "desktop")]
#[test]
fn a_proxied_turn_goes_through_the_pool_by_name() {
    run(|| {
        let t = socks_core(
            MockConfig::default(),
            2,
            Behaviour {
                prefers_credentials: true,
                ..Behaviour::default()
            },
        );
        t.block_on(t.core.account_allocate("eidola", 1_000_000))
            .expect("an allocation");
        expose(&t.core, "eidola");
        let shim = t.shim.local_addr.port();
        let asked = t.asked_during(|| {
            proxied(&t.core, MODEL).expect("a proxied turn through the pool");
        });
        assert!(!asked.is_empty(), "it went through the pool");
        for a in &asked {
            assert_eq!(
                (a.atyp, a.host.as_str(), a.port),
                (3, "shim", shim),
                "the gateway by name: {a:?}"
            );
        }
        assert_eq!(proxies_of(&asked).len(), 1, "on one proxy: {asked:?}");
        assert_eq!(credentials_of(&asked).len(), 1, "as one group");
        assert_eq!(
            t.direct.load(Ordering::SeqCst),
            0,
            "nothing dialed directly"
        );
        assert_eq!(
            completion_transports(&t.core),
            vec![Some("socks5h".into())],
            "the Record names the pool"
        );
    });
}

/// **A proxied turn to an external backend on the pool rides that backend's
/// one proxy**: its target sent as the backend's name, on the proxy and the
/// credentials the backend's own turns ride, none of the Eidola backend's;
/// the Record says `socks5h`.
#[cfg(feature = "desktop")]
#[test]
fn a_proxied_turn_to_an_external_backend_on_the_pool_rides_its_one_proxy() {
    run(|| {
        let t = socks_core(
            MockConfig {
                chat: ChatBehavior::OkBlockingNoInlineRefund,
                ..MockConfig::default()
            },
            3,
            Behaviour {
                prefers_credentials: true,
                ..Behaviour::default()
            },
        );
        let front = chat_harness::tls_front(&t.core, &t.mock, &["ext.example"]);
        let front_port = front.local_addr.port();
        add_external(
            &t.core,
            "ext",
            &format!("https://ext.example:{front_port}"),
            TransportSetting::SOCKS5H,
        );
        expose(&t.core, "ext");
        let hits = t.mock.chat_hits();

        let asked = t.asked_during(|| {
            proxied(&t.core, "qwen3-8b@ext").expect("a proxied turn through the pool");
        });
        assert!(!asked.is_empty(), "it went through the pool");
        for a in &asked {
            assert_eq!(
                (a.atyp, a.host.as_str(), a.port),
                (3, "ext.example", front_port),
                "by its name: {a:?}"
            );
        }
        assert_eq!(proxies_of(&asked).len(), 1, "one proxy: {asked:?}");
        assert_eq!(credentials_of(&asked).len(), 1, "one group");
        let turn = t.asked_during(|| {
            t.block_on(
                t.core
                    .chat("How do tides work?".into(), "qwen3-8b@ext".into(), None),
            )
            .expect("an external turn through the pool");
        });
        assert_eq!(
            (proxies_of(&turn), credentials_of(&turn)),
            (proxies_of(&asked), credentials_of(&asked)),
            "the backend's one proxy and group, for both"
        );
        let account = t.asked_during(|| {
            t.block_on(t.core.account_balances("eidola"))
                .expect("balances");
        });
        assert!(
            credentials_of(&account).is_disjoint(&credentials_of(&asked)),
            "the Eidola backend's groups are its own"
        );
        assert_eq!(t.mock.chat_hits(), hits + 2);
        assert_eq!(
            completion_transports(&t.core),
            vec![Some("socks5h".into()), Some("socks5h".into())],
            "the Record names the pool for the proxied turn"
        );
        assert_eq!(t.direct.load(Ordering::SeqCst), 0);
    });
}

/// **The proxy's model listing goes through the pool where a backend
/// resolves to it**: the Eidola backend's catalog asks for `shim` by name,
/// an external backend on `socks5h` asks for its name on one proxy with
/// credentials of its own, and a direct external backend asks the pool for
/// nothing. Every one of them is in the listing.
#[cfg(feature = "desktop")]
#[test]
fn the_proxys_model_listing_goes_through_the_pool() {
    run(|| {
        let t = socks_core(
            MockConfig::default(),
            3,
            Behaviour {
                prefers_credentials: true,
                ..Behaviour::default()
            },
        );
        let front = chat_harness::tls_front(&t.core, &t.mock, &["ext.example"]);
        let front_port = front.local_addr.port();
        add_external(
            &t.core,
            "ext",
            &format!("https://ext.example:{front_port}"),
            TransportSetting::SOCKS5H,
        );
        add_external(&t.core, "plain", &t.mock.base_url, TransportSetting::DIRECT);
        for id in ["eidola", "ext", "plain"] {
            expose(&t.core, id);
        }
        let (shim, plain) = (t.shim.local_addr.port(), t.mock.port());
        let models_hits = t.mock.models_hits();

        let mut listed = Vec::new();
        let asked = t.asked_during(|| {
            listed = t
                .block_on(t.core.proxy_models())
                .expect("the proxy's listing")
                .into_iter()
                .map(|m| m.id)
                .collect();
        });
        assert!(listed.iter().any(|id| id == MODEL), "Eidola's: {listed:?}");
        assert!(
            listed.iter().any(|id| id.ends_with("@ext")),
            "the pool's external backend's: {listed:?}"
        );
        assert!(
            listed.iter().any(|id| id.ends_with("@plain")),
            "the direct external backend's: {listed:?}"
        );
        assert_eq!(t.mock.models_hits(), models_hits + 3, "three catalogs");

        let to = |name: &str, port: u16| -> Vec<Asked> {
            asked
                .iter()
                .filter(|a| (a.atyp, a.host.as_str(), a.port) == (3, name, port))
                .cloned()
                .collect()
        };
        let (eidola, ext) = (to("shim", shim), to("ext.example", front_port));
        assert!(!eidola.is_empty(), "Eidola's through the pool: {asked:?}");
        assert_eq!(proxies_of(&ext).len(), 1, "the external one's on one proxy");
        assert_eq!(credentials_of(&ext).len(), 1, "and one group");
        assert!(
            credentials_of(&eidola).is_disjoint(&credentials_of(&ext)),
            "each on its own groups"
        );
        assert!(
            asked.iter().all(|a| a.port != plain),
            "the direct one not through the pool: {asked:?}"
        );
        assert_eq!(
            eidola.len() + ext.len(),
            asked.len(),
            "to nothing else: {asked:?}"
        );
        assert_eq!(t.direct.load(Ordering::SeqCst), 0);
    });
}
