//! The host-socket transport's HTTP against loopback servers: what it writes
//! is what the native client writes, and its redirects and timeouts follow
//! the native client's rules.

use std::sync::{Arc, Mutex};
use std::time::Duration;

use futures_util::StreamExt as _;
use tokio::io::{AsyncReadExt, AsyncWriteExt};

use super::*;

/// One request as a server read it.
#[derive(Debug, Clone)]
struct Seen {
    method: String,
    path: String,
    headers: Vec<(String, String)>,
    body: Vec<u8>,
}

impl Seen {
    fn header(&self, name: &str) -> Option<&str> {
        self.headers
            .iter()
            .find(|(n, _)| n == name)
            .map(|(_, v)| v.as_str())
    }
}

type Answer = Box<dyn Fn(&Seen) -> String + Send + Sync>;

/// A loopback server answering its `n`th connection's request with
/// `answers[n]` (the last one repeated), one request per connection, and
/// recording what it read.
async fn server(answers: Vec<Answer>) -> (u16, Arc<Mutex<Vec<Seen>>>) {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let port = listener.local_addr().unwrap().port();
    let seen = Arc::new(Mutex::new(Vec::new()));
    let log = seen.clone();
    let answers = Arc::new(answers);
    tokio::spawn(async move {
        let mut n = 0;
        while let Ok((mut socket, _)) = listener.accept().await {
            let answers = answers.clone();
            let log = log.clone();
            let index = n.min(answers.len() - 1);
            n += 1;
            tokio::spawn(async move {
                let mut buf = Vec::new();
                let mut byte = [0u8; 1];
                while !buf.ends_with(b"\r\n\r\n") {
                    match socket.read(&mut byte).await {
                        Ok(1) => buf.push(byte[0]),
                        _ => return,
                    }
                }
                let head = String::from_utf8(buf).unwrap();
                let mut lines = head.split("\r\n");
                let mut request_line = lines.next().unwrap().split(' ');
                let method = request_line.next().unwrap().to_string();
                let path = request_line.next().unwrap().to_string();
                let headers: Vec<(String, String)> = lines
                    .filter(|l| !l.is_empty())
                    .map(|l| {
                        let (n, v) = l.split_once(':').unwrap();
                        (n.trim().to_ascii_lowercase(), v.trim().to_string())
                    })
                    .collect();
                let length = headers
                    .iter()
                    .find(|(n, _)| n == "content-length")
                    .map(|(_, v)| v.parse::<usize>().unwrap())
                    .unwrap_or(0);
                let mut body = vec![0u8; length];
                socket.read_exact(&mut body).await.unwrap();
                let request = Seen {
                    method,
                    path,
                    headers,
                    body,
                };
                let answer = (answers[index])(&request);
                log.lock().unwrap().push(request);
                let _ = socket.write_all(answer.as_bytes()).await;
                // Hold the connection for an answer that ends in a stall.
                tokio::time::sleep(Duration::from_secs(5)).await;
            });
        }
    });
    (port, seen)
}

fn ok(body: &'static str) -> Answer {
    Box::new(move |_| {
        format!(
            "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
            body.len()
        )
    })
}

fn redirect(status: &'static str, location: String) -> Answer {
    Box::new(move |_| {
        format!(
            "HTTP/1.1 {status}\r\nLocation: {location}\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
        )
    })
}

fn pipe_client(redirects: Redirects) -> Client {
    // What `AppCore::new` installs, so a test run alone has a provider too.
    let _ = rustls::crypto::CryptoProvider::install_default(eidola_tls::provider());
    let host = HostNetwork {
        dialer: Arc::new(TcpDialer),
        extra_tls_roots: Vec::new(),
    };
    Client::pipe(pipe::PipeClient::plain(
        &host,
        Some(USER_AGENT),
        redirects,
        None,
    ))
}

async fn body_text(response: Response) -> Result<String, Error> {
    let mut stream = response.bytes_stream();
    let mut out = Vec::new();
    while let Some(chunk) = stream.next().await {
        out.extend_from_slice(&chunk?);
    }
    Ok(String::from_utf8(out).unwrap())
}

/// The same request, built the same way, reaches a server with the same head
/// over either transport.
#[tokio::test]
async fn both_transports_write_the_same_request() {
    let _ = rustls::crypto::CryptoProvider::install_default(eidola_tls::provider());
    let (port, seen) = server(vec![ok("{}")]).await;
    let native = Client::native(native::plain_client(Some(USER_AGENT)).unwrap());
    for client in [native, pipe_client(Redirects::Refuse)] {
        let response = client
            .post(format!("http://127.0.0.1:{port}/v1/account?x=1"))
            .basic_auth("id", Some("secret"))
            .header("X-Extra", "a")
            .header("X-Extra", "b")
            .json(&serde_json::json!({ "credits": 3 }))
            .send()
            .await
            .expect("sent");
        assert_eq!(response.status(), StatusCode::OK);
        assert_eq!(body_text(response).await.unwrap(), "{}");
    }
    let seen = seen.lock().unwrap();
    let (native, pipe) = (&seen[0], &seen[1]);
    let sorted = |s: &Seen| {
        let mut h = s.headers.clone();
        h.sort();
        h
    };
    assert_eq!(
        (&native.method, &native.path, sorted(native), &native.body),
        (&pipe.method, &pipe.path, sorted(pipe), &pipe.body)
    );
    assert_eq!(pipe.header("accept"), Some("*/*"));
    assert_eq!(pipe.header("content-type"), Some("application/json"));
}

/// A deferred body is produced only once the connection is open, and sent
/// with the length it declared.
#[tokio::test]
async fn a_deferred_body_is_produced_after_the_connection_opens() {
    let (port, seen) = server(vec![ok("done")]).await;
    let asked = Arc::new(Mutex::new(false));
    let flag = asked.clone();
    let body = deferred_body(async move {
        *flag.lock().unwrap() = true;
        Ok(Bytes::from_static(b"{\"k\":1}"))
    });
    let request = pipe_client(Redirects::Refuse)
        .post(format!("http://127.0.0.1:{port}/x"))
        .header(header::CONTENT_LENGTH, 7)
        .body(body);
    assert!(!*asked.lock().unwrap());
    let response = request.send().await.expect("sent");
    assert_eq!(body_text(response).await.unwrap(), "done");
    assert!(*asked.lock().unwrap());
    assert_eq!(seen.lock().unwrap()[0].body, b"{\"k\":1}");

    // A connection that never opens never asks for the body.
    let asked = Arc::new(Mutex::new(false));
    let flag = asked.clone();
    let body = deferred_body(async move {
        *flag.lock().unwrap() = true;
        Ok(Bytes::new())
    });
    let closed = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let port = closed.local_addr().unwrap().port();
    drop(closed);
    let err = pipe_client(Redirects::Refuse)
        .post(format!("http://127.0.0.1:{port}/x"))
        .body(body)
        .send()
        .await
        .err()
        .expect("refused");
    assert!(!err.is_builder());
    assert!(!*asked.lock().unwrap());

    // A body that fails to be produced, however long it takes to, leaves
    // nothing of its request on the connection it was asked for on, not even
    // the head.
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let port = listener.local_addr().unwrap().port();
    let read = tokio::spawn(async move {
        let (mut socket, _) = listener.accept().await.unwrap();
        let mut received = Vec::new();
        let _ = socket.read_to_end(&mut received).await;
        received
    });
    let err = pipe_client(Redirects::Refuse)
        .post(format!("http://127.0.0.1:{port}/x"))
        .body(deferred_body(async {
            tokio::time::sleep(Duration::from_millis(200)).await;
            Err(std::io::Error::other("the body failed"))
        }))
        .send()
        .await
        .err()
        .expect("refused");
    assert!(err.to_string().contains("the body failed"), "{err}");
    assert!(read.await.unwrap().is_empty());
}

/// The clients that follow redirects, on both transports: the facade
/// follows for each, by the same rules.
fn following_clients() -> Vec<(&'static str, Client)> {
    let _ = rustls::crypto::CryptoProvider::install_default(eidola_tls::provider());
    vec![
        (
            "native",
            Client::native(native::plain_client(Some(USER_AGENT)).unwrap())
                .following(Redirects::Follow),
        ),
        ("pipe", pipe_client(Redirects::Follow)),
    ]
}

/// `303` (and a `POST` answered `301`/`302`) is followed with a `GET` and
/// no body; `307` resends the body.
#[tokio::test]
async fn redirects_rewrite_the_method_as_reqwest_does() {
    for (name, client) in following_clients() {
        let (port, seen) = server(vec![
            redirect("303 See Other", "/b".into()),
            ok("b"),
            redirect("307 Temporary Redirect", "/c".into()),
            ok("c"),
        ])
        .await;
        let response = client
            .post(format!("http://127.0.0.1:{port}/a"))
            .json(&serde_json::json!({ "x": 1 }))
            .send()
            .await
            .unwrap();
        assert_eq!(body_text(response).await.unwrap(), "b", "{name}");
        let response = client
            .post(format!("http://127.0.0.1:{port}/a"))
            .json(&serde_json::json!({ "y": 2 }))
            .send()
            .await
            .unwrap();
        assert_eq!(body_text(response).await.unwrap(), "c", "{name}");

        let seen = seen.lock().unwrap();
        assert_eq!(
            (seen[1].method.as_str(), seen[1].path.as_str()),
            ("GET", "/b"),
            "{name}"
        );
        assert!(seen[1].body.is_empty(), "{name}");
        assert_eq!(seen[1].header("content-type"), None, "{name}");
        assert_eq!(
            (seen[3].method.as_str(), seen[3].path.as_str()),
            ("POST", "/c"),
            "{name}"
        );
        assert_eq!(seen[3].body, br#"{"y":2}"#, "{name}");
    }
}

/// A `307` whose body cannot be produced again is handed back, as is every
/// redirect to a client that refuses them.
#[tokio::test]
async fn a_redirect_that_cannot_be_followed_is_the_answer() {
    let (port, seen) = server(vec![redirect("307 Temporary Redirect", "/b".into())]).await;
    let response = pipe_client(Redirects::Follow)
        .post(format!("http://127.0.0.1:{port}/a"))
        .body(deferred_body(async { Ok(Bytes::from_static(b"once")) }))
        .send()
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::TEMPORARY_REDIRECT);
    let response = pipe_client(Redirects::Refuse)
        .get(format!("http://127.0.0.1:{port}/a"))
        .send()
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::TEMPORARY_REDIRECT);
    assert_eq!(seen.lock().unwrap().len(), 2);
}

/// A hop to another origin drops the credentials; one on the same origin
/// keeps them.
#[tokio::test]
async fn a_cross_origin_hop_drops_the_credentials() {
    for (name, client) in following_clients() {
        let (elsewhere, elsewhere_seen) = server(vec![ok("there")]).await;
        let (port, seen) = server(vec![
            redirect("302 Found", "/same".into()),
            redirect("302 Found", format!("http://127.0.0.1:{elsewhere}/x")),
        ])
        .await;
        let response = client
            .get(format!("http://127.0.0.1:{port}/a"))
            .bearer_auth("token")
            .send()
            .await
            .unwrap();
        assert_eq!(body_text(response).await.unwrap(), "there", "{name}");
        let seen = seen.lock().unwrap();
        assert_eq!(
            seen[1].header("authorization"),
            Some("Bearer token"),
            "{name}"
        );
        assert_eq!(
            elsewhere_seen.lock().unwrap()[0].header("authorization"),
            None,
            "{name}"
        );
    }
}

#[tokio::test]
async fn redirects_stop_after_ten() {
    for (name, client) in following_clients() {
        let (port, seen) = server(vec![redirect("302 Found", "/again".into())]).await;
        let err = client
            .get(format!("http://127.0.0.1:{port}/a"))
            .send()
            .await
            .err()
            .expect("refused");
        assert!(
            err.to_string().contains("too many redirects"),
            "{name}: {err}"
        );
        assert!(!err.never_left(), "{name}");
        assert_eq!(seen.lock().unwrap().len(), 11, "{name}");
    }
}

/// An error the Record keeps names no query value: reqwest's own text
/// carries the URL.
#[tokio::test]
async fn an_error_as_recorded_withholds_the_query() {
    let closed = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let port = closed.local_addr().unwrap().port();
    drop(closed);
    for (name, client) in following_clients() {
        let err = client
            .get(format!("http://127.0.0.1:{port}/model?token=secret"))
            .send()
            .await
            .err()
            .expect("refused");
        let text = err.text_for_record();
        assert!(!text.contains("secret"), "{name}: {text}");
    }
}

/// A request's timeout bounds its body too, not only its head.
#[tokio::test]
async fn a_request_timeout_bounds_the_body() {
    let (port, _) = server(vec![Box::new(|_| {
        "HTTP/1.1 200 OK\r\nContent-Length: 100\r\n\r\npartial".to_string()
    })])
    .await;
    let response = pipe_client(Redirects::Refuse)
        .get(format!("http://127.0.0.1:{port}/a"))
        .timeout(Duration::from_millis(300))
        .send()
        .await
        .unwrap();
    let err = body_text(response).await.unwrap_err();
    assert!(err.to_string().contains("timed out"), "{err}");
}

/// No error from this transport carries the request URL.
#[tokio::test]
async fn errors_carry_no_url() {
    let closed = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let port = closed.local_addr().unwrap().port();
    drop(closed);
    let err = pipe_client(Redirects::Refuse)
        .get(format!("http://127.0.0.1:{port}/model?token=secret"))
        .send()
        .await
        .err()
        .expect("refused");
    let text = crate::error::request_error_text(err);
    assert!(
        !text.contains("secret") && !text.contains("/model"),
        "{text}"
    );
}

/// Credentials in a URL's userinfo travel as reqwest sends them, over either
/// transport: percent-decoded into `Authorization: Basic`, ahead of an
/// explicit `Authorization` (both sent), and never in the request target or
/// `Host`.
#[tokio::test]
async fn url_credentials_are_sent_as_reqwest_sends_them() {
    use base64::Engine as _;

    let _ = rustls::crypto::CryptoProvider::install_default(eidola_tls::provider());
    let (port, seen) = server(vec![ok("{}")]).await;
    let native = Client::native(native::plain_client(Some(USER_AGENT)).unwrap());
    for client in [native, pipe_client(Redirects::Refuse)] {
        let response = client
            .get(format!(
                "http://us%40er:p%3Ass@127.0.0.1:{port}/v1/models?q=1"
            ))
            .header(header::AUTHORIZATION, "Bearer explicit")
            .send()
            .await
            .expect("sent");
        assert_eq!(response.status(), StatusCode::OK);
    }
    let seen = seen.lock().unwrap();
    let basic = format!(
        "Basic {}",
        base64::engine::general_purpose::STANDARD.encode("us@er:p:ss")
    );
    for request in seen.iter() {
        let authorizations: Vec<&str> = request
            .headers
            .iter()
            .filter(|(n, _)| n == "authorization")
            .map(|(_, v)| v.as_str())
            .collect();
        assert_eq!(authorizations, [basic.as_str(), "Bearer explicit"]);
        assert_eq!(request.path, "/v1/models?q=1");
        assert_eq!(
            request.header("host"),
            Some(format!("127.0.0.1:{port}").as_str())
        );
    }
    let mut heads: Vec<Vec<(String, String)>> = seen
        .iter()
        .map(|s| {
            let mut h = s.headers.clone();
            h.sort();
            h
        })
        .collect();
    assert_eq!(heads.pop(), heads.pop());
}

/// Credentials from a URL are dropped on a hop to another origin, like any
/// `Authorization`, and kept on the same one.
#[tokio::test]
async fn url_credentials_do_not_follow_a_cross_origin_redirect() {
    let (elsewhere, elsewhere_seen) = server(vec![ok("there")]).await;
    let (port, seen) = server(vec![
        redirect("302 Found", "/same".into()),
        redirect("302 Found", format!("http://127.0.0.1:{elsewhere}/x")),
    ])
    .await;
    let response = pipe_client(Redirects::Follow)
        .get(format!("http://user:pass@127.0.0.1:{port}/a"))
        .send()
        .await
        .unwrap();
    assert_eq!(body_text(response).await.unwrap(), "there");
    let seen = seen.lock().unwrap();
    assert!(seen[0].header("authorization").is_some());
    assert_eq!(
        seen[1].header("authorization"),
        seen[0].header("authorization")
    );
    assert_eq!(
        elsewhere_seen.lock().unwrap()[0].header("authorization"),
        None
    );
}

/// **A followed redirect carries no `Referer`**, on any client that follows:
/// the first request keeps its query (a signed download URL's credential is
/// for its own host), and no hop after it, on the same origin or another,
/// hears the URL that sent it there.
#[tokio::test]
async fn a_followed_redirect_carries_no_referer() {
    let _ = rustls::crypto::CryptoProvider::install_default(eidola_tls::provider());
    let clients: Vec<(&str, Client)> = vec![
        (
            "native",
            Client::native(native::plain_client(Some(USER_AGENT)).unwrap())
                .following(Redirects::Follow),
        ),
        (
            "update",
            Client::native(native::update_client().unwrap()).following(Redirects::Follow),
        ),
        ("pipe", pipe_client(Redirects::Follow)),
    ];
    for (name, client) in clients {
        let (elsewhere, elsewhere_seen) = server(vec![ok("there")]).await;
        let (port, seen) = server(vec![
            redirect("302 Found", "/same?sig=synthetic-token".into()),
            redirect(
                "302 Found",
                format!("http://127.0.0.1:{elsewhere}/x?sig=synthetic-token"),
            ),
        ])
        .await;
        let response = client
            .get(format!(
                "http://127.0.0.1:{port}/model.gguf?sig=synthetic-token"
            ))
            .send()
            .await
            .unwrap();
        assert_eq!(body_text(response).await.unwrap(), "there", "{name}");
        let seen = seen.lock().unwrap();
        let elsewhere_seen = elsewhere_seen.lock().unwrap();
        assert_eq!(seen[0].path, "/model.gguf?sig=synthetic-token", "{name}");
        let hops = seen.iter().chain(elsewhere_seen.iter());
        let referers: Vec<Option<String>> = hops
            .map(|s| s.header("referer").map(str::to_owned))
            .collect();
        assert_eq!(referers, [None, None, None], "{name}");
    }
}

/// **The Eidola backend is reached through a dialer, natively too**: the
/// attested client of a core with no host is the pipe client over the direct
/// dialer, never reqwest's connector, so the one route's dialer is the only
/// thing that opens a socket to the gateway; and which dialer it is is part
/// of what the client is built from. **A Tor route has only its Tor dialer**:
/// it is the route a Tor dialer builds, its timeouts are Tor's, and a core on
/// a host's network refuses it rather than reach the host's socket.
#[tokio::test]
async fn the_eidola_backend_is_reached_through_a_dialer_on_every_transport() {
    use crate::backends::BackendTransport;
    let _ = rustls::crypto::CryptoProvider::install_default(eidola_tls::provider());
    let pins = [crate::trust_root::server_pin()];
    let host = || HostNetwork {
        dialer: Arc::new(TcpDialer),
        extra_tls_roots: Vec::new(),
    };
    let pins = &pins;
    let build = |transport: Transport, via: Via| async move {
        attesting_client(&transport, via, pins, "https://127.0.0.1:1", None, None).await
    };
    for (transport, route) in [
        (Transport::default(), Route::Direct),
        (Transport::new(Some(host())), Route::Host),
    ] {
        let (client, built) = build(transport, Via::Native)
            .await
            .expect("an attested client");
        assert_eq!(built, route);
        assert!(
            matches!(client.kind, ClientKind::Pipe(ref pipe) if pipe.idle.is_some()),
            "a dialed client that keeps its own connections"
        );
    }
    let (client, built) = build(Transport::default(), Via::Tor(Arc::new(TcpDialer)))
        .await
        .expect("a Tor client");
    assert_eq!(built, Route::Tor);
    match client.kind {
        ClientKind::Pipe(pipe) => {
            assert_eq!(pipe.route, Route::Tor);
            assert_eq!(pipe.connect_timeout, Some(crate::tor::TOR_CONNECT_TIMEOUT));
            assert_eq!(
                pipe.attestation_deadline,
                crate::tor::TOR_ATTESTATION_DEADLINE
            );
            assert!(pipe.timeout_extension > Duration::ZERO);
        }
        #[allow(unreachable_patterns)]
        _ => panic!("a dialed client"),
    }
    assert!(
        matches!(
            build(Transport::new(Some(host())), Via::Tor(Arc::new(TcpDialer))).await,
            Err(AppError::TransportUnsupported { .. })
        ),
        "a host's core never carries Tor"
    );
    let (client, built) = build(Transport::default(), Via::Socks(Arc::new(TcpDialer)))
        .await
        .expect("a SOCKS client");
    assert_eq!(built, Route::Socks);
    assert_eq!(built.record_name(), "socks5h");
    match client.kind {
        ClientKind::Pipe(pipe) => {
            assert_eq!(pipe.route, Route::Socks);
            assert_eq!(
                pipe.connect_timeout,
                Some(crate::socks::SOCKS_CONNECT_TIMEOUT)
            );
            assert_eq!(
                pipe.attestation_deadline,
                crate::socks::SOCKS_ATTESTATION_DEADLINE
            );
            assert!(pipe.timeout_extension > Duration::ZERO);
            assert!(pipe.timeout_extension < Route::Tor.timeout_extension());
        }
        #[allow(unreachable_patterns)]
        _ => panic!("a dialed client"),
    }
    assert!(
        matches!(
            build(
                Transport::new(Some(host())),
                Via::Socks(Arc::new(TcpDialer))
            )
            .await,
            Err(AppError::TransportUnsupported {
                transport: BackendTransport::Socks5h
            })
        ),
        "a host's core never carries the SOCKS pool"
    );
    let identities = [
        Transport::default().eidola_dialer_identity(&BackendTransport::Direct),
        Transport::new(Some(host())).eidola_dialer_identity(&BackendTransport::Direct),
        Transport::default().eidola_dialer_identity(&BackendTransport::Tor),
        Transport::default().eidola_dialer_identity(&BackendTransport::Socks5h),
    ];
    for (i, a) in identities.iter().enumerate() {
        for b in &identities[i + 1..] {
            assert_ne!(a, b);
        }
    }
}

/// A dialer that records the port of every dial it makes over TCP.
struct Recording(Arc<Mutex<Vec<u16>>>);

impl Dialer for Recording {
    fn dial<'a>(&'a self, host: &'a str, port: u16) -> BoxFuture<'a, std::io::Result<PipeStream>> {
        self.0.lock().unwrap().push(port);
        TcpDialer.dial(host, port)
    }
}

/// **A relayed route sends nothing that is not `https`**: the updater's
/// client over Tor or the SOCKS pool, which follows redirects, refuses a plain URL before
/// dialing anything, and a hop from an `https` URL to a plain one before
/// dialing it — the exit or the proxy would read that request and could
/// rewrite its answer.
#[tokio::test]
async fn a_relayed_client_sends_nothing_but_https() {
    use wiremock::{Mock, MockServer, ResponseTemplate, matchers};
    let _ = rustls::crypto::CryptoProvider::install_default(eidola_tls::provider());
    let upstream = MockServer::start().await;
    let plain = format!("{}/plain", upstream.uri());
    Mock::given(matchers::path("/release"))
        .respond_with(ResponseTemplate::new(302).insert_header("Location", plain.as_str()))
        .mount(&upstream)
        .await;
    Mock::given(matchers::path("/plain"))
        .respond_with(ResponseTemplate::new(200).set_body_string("plain"))
        .mount(&upstream)
        .await;
    let roots = tempfile::tempdir().unwrap();
    tinfoil_shim_mock::ensure_persistent_material(roots.path()).unwrap();
    let front = tinfoil_shim_mock::start(tinfoil_shim_mock::ShimConfig {
        upstream_url: upstream.uri(),
        listen_addr: "127.0.0.1:0".parse().unwrap(),
        measurement: vec![0x11; 48],
        host_data: [0x22; 32],
        cert_dir: roots.path().to_path_buf(),
        gpus: 0,
        extra_tls_names: Vec::new(),
        misbind: None,
    })
    .await
    .unwrap();
    let transport = Transport::default();
    transport.test_trust_tls_root(front.tls_ca_der.clone());
    type Relay = fn(Arc<dyn Dialer>) -> Via;
    let relays: [(Relay, crate::backends::BackendTransport); 2] = [
        (Via::Tor, crate::backends::BackendTransport::Tor),
        (Via::Socks, crate::backends::BackendTransport::Socks5h),
    ];
    for (via, expected) in relays {
        let dials = Arc::new(Mutex::new(Vec::new()));
        let client = update_client(&transport, via(Arc::new(Recording(dials.clone())))).unwrap();
        let refused = Some((
            expected.clone(),
            crate::backends::TransportTargetRefusal::NotHttps,
        ));

        let err = client
            .get(plain.clone())
            .send()
            .await
            .err()
            .expect("a plain URL over a relay is refused");
        assert_eq!(err.target_refusal(), refused, "{expected:?}");
        assert!(err.never_left());
        assert!(dials.lock().unwrap().is_empty(), "nothing dialed for it");

        let before = upstream.received_requests().await.unwrap().len();
        let err = client
            .get(format!(
                "https://127.0.0.1:{}/release",
                front.local_addr.port()
            ))
            .send()
            .await
            .err()
            .expect("a redirect to a plain URL over a relay is refused");
        assert_eq!(err.target_refusal(), refused, "{expected:?}");
        assert!(!err.never_left(), "its first hop was sent");
        assert_eq!(
            *dials.lock().unwrap(),
            vec![front.local_addr.port()],
            "only the https hop was dialed"
        );
        let asked: Vec<String> = upstream.received_requests().await.unwrap()[before..]
            .iter()
            .map(|r| r.url.path().to_string())
            .collect();
        assert_eq!(asked, vec!["/release"], "the plain URL was never asked for");
    }
}
