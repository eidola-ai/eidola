//! HTTP/1.1 over streams a [`Dialer`] opens: the host's
//! ([`super::HostNetwork`]), or for the Eidola backend natively the direct
//! one (`tinfoil_verifier::pipe::TcpDialer`).
//!
//! A request dials a stream, runs TLS over it — and for the Eidola backend
//! the attestation check, before a byte of the request is written
//! (`tinfoil_verifier::pipe`) — then speaks HTTP/1.1 through hyper's client
//! connection, whose task runs on [`crate::rt`] until the connection is
//! closed. **A plain client keeps nothing**: its connection closes when the
//! response is read or dropped, so every request is a connection of its own.
//! **An attested client keeps its own connections for its own later
//! requests** ([`IdlePool`]): one whose response was read to its end goes
//! back to the client, and the client's next request to the same origin
//! takes it rather than dialing, so it rides the connection, and the
//! attestation, it was attested on. A client is built per operation, or kept
//! for one lineage while its prefix-cache key holds (`crate::client_pool`),
//! so no connection ever carries requests of two of those. Every connection
//! has an identity this client assigns when it dials ([`ConnectionInfo`]),
//! carried by every response it carries, with the attestation it passed: the
//! Record names the connection behind a response from it, whatever the
//! dialer is.
//!
//! What it carries matches the native client: methods, headers in the order
//! given (with reqwest's defaults — `Accept: */*`, the client's `User-Agent` —
//! added where absent), a body known up front or produced once its connection
//! is open, a streamed response, a whole-request timeout, and reqwest's redirect
//! rules where the client follows redirects.

use std::sync::Arc;
use std::task::{Context, Poll};
use std::time::Duration;

use bytes::Bytes;
use http::header::{self, HeaderMap, HeaderValue};
use http::{Method, StatusCode};
use hyper::body::{Frame, SizeHint};
use tinfoil_verifier::pipe::{ATTESTATION_DEADLINE, AttestingPipe, Dialer, PipeStream, TlsPipe};

use super::{Body, BodyStream, ConnectionInfo, Error, HostNetwork, Redirects, Route};
use crate::rt;

/// The most redirects a following client takes, as reqwest's default policy.
const MAX_REDIRECTS: usize = 10;

/// How long a kept connection may sit unused before the client closes it
/// rather than send on it: reqwest's default.
const IDLE_TIMEOUT: Duration = Duration::from_secs(90);

/// How long a kept connection is given to show it can carry another request
/// (its previous exchange finished in its task) before the client dials
/// instead.
const READY_WAIT: Duration = Duration::from_secs(1);

/// The identity the next dialed connection takes: unique in this process.
static NEXT_CONNECTION: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);

pub(super) struct PipeClient {
    pub(super) dialer: Arc<dyn Dialer>,
    pub(super) tls: PipeTls,
    pub(super) user_agent: Option<&'static str>,
    pub(super) redirects: Redirects,
    /// Bounds dialing and the TLS handshake.
    pub(super) connect_timeout: Option<Duration>,
    /// Bounds an attested connection's inline attestation.
    pub(super) attestation_deadline: Duration,
    /// Added to a request's own timeout: how much longer than a direct one
    /// this client's connections may take to open ([`Route`]).
    pub(super) timeout_extension: Duration,
    /// Which way its connections go: what the Record names their transport,
    /// and whether a failure to open one is Tor's or the SOCKS pool's to
    /// explain.
    pub(super) route: Route,
    /// The connections this client keeps for its own later requests; `None`
    /// for a client that keeps none.
    pub(super) idle: Option<Arc<IdlePool>>,
    /// On a relayed route, refuse every URL whose host is this machine or
    /// its local network, a redirect's included: an external backend's
    /// rule ([`crate::backends::check_external_target`]).
    pub(super) public_hosts_only: bool,
}

/// An attested client's kept connections, each idle, whole, and of this
/// client alone.
#[derive(Default)]
pub(super) struct IdlePool {
    idle: std::sync::Mutex<Vec<IdleConn>>,
}

/// Where a connection goes: what a kept one may be reused for.
type Origin = (bool, String, u16);

struct IdleConn {
    origin: Origin,
    held: Held,
    since: rt::Instant,
}

/// A live connection: the half that sends on it, the switch that closes it,
/// and who it is. Its request body is bytes ([`OutBody`]), so a kept one is
/// `Send` on every target.
struct Held {
    sender: hyper::client::conn::http1::SendRequest<OutBody>,
    /// Dropped with this, which ends the connection's task.
    _close: tokio::sync::oneshot::Sender<()>,
    info: ConnectionInfo,
}

/// How a client's connections are secured.
pub(super) enum PipeTls {
    /// The Eidola backend: TLS, then the attestation check, on every
    /// connection. Only `https` URLs.
    Attesting(AttestingPipe),
    /// TLS to the trust store for `https` URLs; `http` URLs in the clear.
    Plain(TlsPipe),
}

impl PipeClient {
    pub(super) fn plain(
        host: &HostNetwork,
        user_agent: Option<&'static str>,
        redirects: Redirects,
        connect_timeout: Option<Duration>,
    ) -> Self {
        Self {
            dialer: host.dialer.clone(),
            tls: PipeTls::Plain(TlsPipe::new(super::roots_with(host))),
            user_agent,
            redirects,
            connect_timeout,
            attestation_deadline: ATTESTATION_DEADLINE,
            timeout_extension: Duration::ZERO,
            route: Route::Host,
            idle: None,
            public_hosts_only: false,
        }
    }

    /// Send `request`, following redirects if this client does, bounded by
    /// its timeout from here until its body has been read.
    pub(super) async fn execute(&self, request: PipeRequest) -> Result<PipeResponse, Error> {
        let deadline = request
            .timeout
            .map(|timeout| rt::Instant::now() + timeout + self.timeout_extension);
        let sent = self.follow(request);
        let mut response = match deadline {
            Some(deadline) => rt::timeout_at(deadline, sent)
                .await
                .map_err(|_| Error::request("operation timed out"))??,
            None => sent.await?,
        };
        response.deadline = deadline;
        Ok(response)
    }

    /// reqwest's redirect rules: up to [`MAX_REDIRECTS`]; `301`/`302`/`303`
    /// drop the body and its headers and turn anything but `GET`/`HEAD` into
    /// `GET`; `307`/`308` resend the body, and are handed back as the answer
    /// when it cannot be resent (a deferred body is produced once); a hop to
    /// another origin drops the credentials. No `Referer` is added: it would
    /// carry the previous URL, query and all, to the next host.
    async fn follow(&self, mut request: PipeRequest) -> Result<PipeResponse, Error> {
        let mut hops = 0;
        loop {
            let resend = match self.redirects {
                Redirects::Follow => request.body.try_clone(),
                Redirects::Refuse => None,
            };
            let previous = (
                request.method.clone(),
                request.url.clone(),
                request.headers.clone(),
                request.timeout,
            );
            // Only the first hop's request can be one that never left: once
            // a hop has been answered, the request has been sent.
            let response = match self.send_once(request).await {
                Ok(response) => response,
                Err(e) if hops > 0 => return Err(e.after_sending()),
                Err(e) => return Err(e),
            };
            if self.redirects == Redirects::Refuse || !response.status.is_redirection() {
                return Ok(response);
            }
            let (method, url, mut headers, timeout) = previous;
            let next = response
                .headers
                .get(header::LOCATION)
                .and_then(|location| location.to_str().ok())
                .and_then(|location| url.join(location).ok())
                .filter(|next| matches!(next.scheme(), "http" | "https"));
            let Some(next) = next else {
                return Ok(response);
            };
            let (method, body) = match response.status {
                StatusCode::MOVED_PERMANENTLY | StatusCode::FOUND | StatusCode::SEE_OTHER => {
                    for name in [
                        header::TRANSFER_ENCODING,
                        header::CONTENT_ENCODING,
                        header::CONTENT_TYPE,
                        header::CONTENT_LENGTH,
                    ] {
                        headers.remove(name);
                    }
                    let method = match method {
                        Method::GET | Method::HEAD => method,
                        _ => Method::GET,
                    };
                    (method, Body::empty())
                }
                StatusCode::TEMPORARY_REDIRECT | StatusCode::PERMANENT_REDIRECT => match resend {
                    Some(body) => (method, body),
                    None => return Ok(response),
                },
                _ => return Ok(response),
            };
            hops += 1;
            if hops > MAX_REDIRECTS {
                return Err(Error::request("too many redirects"));
            }
            if (next.scheme(), next.host_str(), next.port_or_known_default())
                != (url.scheme(), url.host_str(), url.port_or_known_default())
            {
                for name in [
                    header::AUTHORIZATION,
                    header::COOKIE,
                    header::PROXY_AUTHORIZATION,
                    header::WWW_AUTHENTICATE,
                ] {
                    headers.remove(name);
                }
                headers.remove("cookie2");
            }
            drop(response);
            request = PipeRequest {
                method,
                url: next,
                headers,
                body,
                timeout,
            };
        }
    }

    /// One request on its own connection. A relayed route sends nothing
    /// that is not `https` ([`Route::is_relay`]), and nothing to a local host
    /// for a client that asks for public hosts only: this is every hop's
    /// door, so such a redirect is refused before anything is dialed for it.
    async fn send_once(&self, request: PipeRequest) -> Result<PipeResponse, Error> {
        let PipeRequest {
            method,
            url,
            headers,
            body,
            ..
        } = request;
        if self.route.is_relay() {
            use crate::backends::TransportTargetRefusal;
            let refusal = if url.scheme() != "https" {
                Some(TransportTargetRefusal::NotHttps)
            } else if self.public_hosts_only
                && url.host().is_none_or(crate::backends::host_is_local)
            {
                Some(TransportTargetRefusal::LocalHost)
            } else {
                None
            };
            if let Some(refusal) = refusal {
                return Err(Error::refused_target(refusal, self.route));
            }
        }
        let host = url
            .host_str()
            .ok_or_else(|| Error::builder("URL has no host"))?
            .to_string();
        let port = url
            .port_or_known_default()
            .ok_or_else(|| Error::builder("URL has no port"))?;
        let origin: Origin = (url.scheme() == "https", host.clone(), port);
        let kept = self.checkout(&origin).await;
        let reused = kept.is_some();
        // Everything up to `try_send_request` fails before a byte of the
        // request is written, so such a failure is one that never left.
        let mut held = match kept {
            Some(held) => held,
            None => self.open(&origin).await.map_err(Error::before_sending)?,
        };
        // A deferred body is produced here, and only here: once the
        // connection is open (and, to the Eidola backend, attested), before
        // anything of the request is written. Its durability barrier runs
        // inside it (`Body::behind`), so its bytes wait on that too.
        let body = body
            .into_bytes()
            .await
            .map_err(|e| Error::request(e.to_string()).before_sending())?;

        // `Host` first, as a client writes it; then the request's own
        // headers in order; then the client's defaults where absent.
        let authority = match url.port() {
            Some(port) => format!("{host}:{port}"),
            None => host.clone(),
        };
        let mut head = HeaderMap::with_capacity(headers.len() + 3);
        head.insert(
            header::HOST,
            HeaderValue::try_from(authority).map_err(|e| Error::builder(format!("host: {e}")))?,
        );
        // Iteration names a header once, before all of its values.
        let mut name = None;
        for (next, value) in headers {
            if next.is_some() {
                name = next;
            }
            if let Some(name) = &name {
                head.append(name.clone(), value);
            }
        }
        if !head.contains_key(header::ACCEPT) {
            head.insert(header::ACCEPT, HeaderValue::from_static("*/*"));
        }
        if let Some(agent) = self.user_agent
            && !head.contains_key(header::USER_AGENT)
        {
            head.insert(header::USER_AGENT, HeaderValue::from_static(agent));
        }

        let path = match url.query() {
            Some(query) => format!("{}?{query}", url.path()),
            None => url.path().to_string(),
        };
        let mut outbound = http::Request::new(OutBody(Some(body)));
        *outbound.method_mut() = method;
        *outbound.uri_mut() = path
            .parse()
            .map_err(|e| Error::builder(format!("request target: {e}")))?;
        *outbound.headers_mut() = head;

        let failed = |e: hyper::Error| Error::request(format!("{e}{}", source_text(&e)));
        let response = match held.sender.try_send_request(outbound).await {
            Ok(response) => response,
            // A kept connection its peer closed before anything of the
            // request was written hands the request back untouched: it is
            // sent once on a connection of its own, as reqwest resends a
            // request its pool's connection dropped. Anything else is the
            // request's failure.
            Err(mut e) if reused => match e.take_message() {
                Some(outbound) => {
                    held = self.open(&origin).await.map_err(Error::before_sending)?;
                    held.sender.send_request(outbound).await.map_err(failed)?
                }
                None => return Err(failed(e.into_error())),
            },
            Err(e) => return Err(failed(e.into_error())),
        };
        let (parts, body) = response.into_parts();
        Ok(PipeResponse {
            status: parts.status,
            headers: parts.headers,
            body,
            connection: held.info.clone(),
            held: Some(held),
            keep: self
                .idle
                .as_ref()
                .map(|idle| (Arc::downgrade(idle), origin)),
            deadline: None,
        })
    }

    /// A kept connection to `origin` that can carry a request now, most
    /// recently used first; one idle past [`IDLE_TIMEOUT`], closed by its
    /// peer, or not ready within [`READY_WAIT`] is closed instead.
    async fn checkout(&self, origin: &Origin) -> Option<Held> {
        let idle = self.idle.as_ref()?;
        loop {
            let candidate = {
                let mut kept = idle.idle.lock().expect("idle connections lock poisoned");
                let at = kept.iter().rposition(|c| &c.origin == origin)?;
                kept.remove(at)
            };
            let IdleConn {
                mut held, since, ..
            } = candidate;
            if since.elapsed() >= IDLE_TIMEOUT || held.sender.is_closed() {
                continue;
            }
            if let Ok(Ok(())) = rt::timeout(READY_WAIT, held.sender.ready()).await {
                return Some(held);
            }
        }
    }

    /// Dial a new connection to `origin`, secure it as this client does, and
    /// start its HTTP/1.1 task.
    async fn open(&self, origin: &Origin) -> Result<Held, Error> {
        let (https, host, port) = origin;
        let (stream, attestation) = self.connect(*https, host, *port).await?;
        let (sender, connection) = hyper::client::conn::http1::handshake::<_, OutBody>(
            hyper_util::rt::TokioIo::new(stream),
        )
        .await
        .map_err(|e| Error::request(format!("HTTP handshake: {e}")))?;
        // The connection runs until `close` is dropped: with the response
        // (or its stream) on a client that keeps nothing, or one read only
        // in part; with the client, or when it is put aside, on one that
        // keeps it.
        let (close, closed) = tokio::sync::oneshot::channel::<()>();
        rt::spawn(async move {
            let connection = std::pin::pin!(connection);
            let _ = futures_util::future::select(connection, closed).await;
        });
        Ok(Held {
            sender,
            _close: close,
            info: ConnectionInfo {
                id: NEXT_CONNECTION.fetch_add(1, std::sync::atomic::Ordering::Relaxed),
                attestation: attestation.map(Arc::new),
                transport: self.route.record_name(),
            },
        })
    }

    /// Dial `host:port` and secure it as this client does: the stream, and
    /// for the Eidola backend the attestation it passed.
    async fn connect(
        &self,
        https: bool,
        host: &str,
        port: u16,
    ) -> Result<(PipeStream, Option<tinfoil_verifier::VerifiedAttestation>), Error> {
        match (&self.tls, https) {
            (PipeTls::Attesting(pipe), true) => {
                let handshaken = self
                    .bounded(pipe.handshake(self.dialer.as_ref(), host, port))
                    .await?;
                // The check never reads a clock; this is the one it is given.
                let now = rt::SystemTime::now()
                    .duration_since(rt::UNIX_EPOCH)
                    .map_err(|e| Error::request(format!("system clock: {e}")))?
                    .as_secs();
                match rt::timeout(self.attestation_deadline, handshaken.attest(now)).await {
                    Ok(Ok((stream, attestation))) => Ok((Box::new(stream), Some(attestation))),
                    Ok(Err(e)) => Err(Error::request(format!("attestation failed: {e}"))),
                    Err(_) => Err(Error::request(format!(
                        "attestation failed: {}",
                        tinfoil_verifier::Error::AttestationTimeout {
                            seconds: self.attestation_deadline.as_secs(),
                        }
                    ))),
                }
            }
            (PipeTls::Attesting(_), false) => Err(Error::request(
                "attestation failed: an attested endpoint is reached over TLS, and this URL is not https",
            )),
            (PipeTls::Plain(tls), true) => self
                .bounded(tls.connect(self.dialer.as_ref(), host, port))
                .await
                .map(|stream| (Box::new(stream) as PipeStream, None)),
            (PipeTls::Plain(_), false) => self
                .bounded(async {
                    self.dialer.dial(host, port).await.map_err(|source| {
                        tinfoil_verifier::Error::Dial {
                            target: format!("{host}:{port}"),
                            source,
                        }
                    })
                })
                .await
                .map(|stream| (stream, None)),
        }
    }

    /// `step` within the connect timeout, its error as this transport's: a
    /// Tor dialer's reason kept ([`crate::tor::TorDialFailure`]), and the
    /// SOCKS dialer's ([`crate::socks::SocksDialFailure`]), and a Tor or SOCKS
    /// connection that ran out of time opening reported as its route's
    /// timeout.
    async fn bounded<T>(
        &self,
        step: impl Future<Output = Result<T, tinfoil_verifier::Error>>,
    ) -> Result<T, Error> {
        let done = match self.connect_timeout {
            Some(timeout) => rt::timeout(timeout, step).await.map_err(|_| {
                Error::request("connection timed out")
                    .with_tor(
                        (self.route == Route::Tor).then_some(crate::tor::TorFailure::TimedOut),
                    )
                    .with_socks(
                        (self.route == Route::Socks)
                            .then_some(crate::socks::SocksFailure::TimedOut),
                    )
            })?,
            None => step.await,
        };
        done.map_err(|e| {
            let (tor, socks) = match &e {
                tinfoil_verifier::Error::Dial { source, .. } => (
                    crate::tor::TorDialFailure::of(source),
                    crate::socks::SocksDialFailure::of(source),
                ),
                _ => (None, None),
            };
            Error::request(e.to_string())
                .with_tor(tor)
                .with_socks(socks)
        })
    }
}

/// The causes hyper keeps behind its own message.
fn source_text(e: &(dyn std::error::Error + 'static)) -> String {
    let mut text = String::new();
    let mut source = e.source();
    while let Some(cause) = source {
        text.push_str(": ");
        text.push_str(&cause.to_string());
        source = cause.source();
    }
    text
}

/// A request as the facade builds it.
pub(super) struct PipeRequest {
    pub(super) method: Method,
    pub(super) url: url::Url,
    pub(super) headers: HeaderMap,
    pub(super) body: Body,
    pub(super) timeout: Option<Duration>,
}

impl PipeRequest {
    /// A request for `url`, parsed as reqwest parses it, its userinfo
    /// already split off (`super::split_userinfo`).
    pub(super) fn new(method: Method, url: url::Url) -> Result<Self, Error> {
        if !matches!(url.scheme(), "http" | "https") {
            return Err(Error::builder(format!(
                "URL scheme is not allowed: {}",
                url.scheme()
            )));
        }
        Ok(Self {
            method,
            url,
            headers: HeaderMap::new(),
            body: Body::empty(),
            timeout: None,
        })
    }
}

/// A response whose body is still on the wire.
pub(super) struct PipeResponse {
    pub(super) status: StatusCode,
    pub(super) headers: HeaderMap,
    body: hyper::body::Incoming,
    /// The connection that carried it.
    pub(super) connection: ConnectionInfo,
    /// The connection itself, closed when this is dropped unless it is
    /// handed back first.
    held: Option<Held>,
    /// Where it is handed back once the body has been read to its end, on a
    /// client that keeps its connections.
    keep: Option<(std::sync::Weak<IdlePool>, Origin)>,
    /// The request's timeout, which the body is read within.
    deadline: Option<rt::Instant>,
}

impl PipeResponse {
    /// The body has been read to its end, so its connection can carry the
    /// next request: back to the client that keeps it, or closed.
    fn hand_back(&mut self) {
        let (Some(held), Some((idle, origin))) = (self.held.take(), self.keep.take()) else {
            return;
        };
        if let Some(idle) = idle.upgrade() {
            idle.idle
                .lock()
                .expect("idle connections lock poisoned")
                .push(IdleConn {
                    origin,
                    held,
                    since: rt::Instant::now(),
                });
        }
    }

    pub(super) fn content_length(&self) -> Option<u64> {
        hyper::body::Body::size_hint(&self.body).exact()
    }

    pub(super) fn into_stream(self) -> BodyStream {
        Box::pin(futures_util::stream::unfold(
            Some(self),
            |state| async move {
                let mut response = state?;
                loop {
                    let next = std::future::poll_fn(|cx| {
                        hyper::body::Body::poll_frame(std::pin::Pin::new(&mut response.body), cx)
                    });
                    let frame = match response.deadline {
                        Some(deadline) => match rt::timeout_at(deadline, next).await {
                            Ok(frame) => frame,
                            Err(_) => {
                                return Some((Err(Error::request("operation timed out")), None));
                            }
                        },
                        None => next.await,
                    };
                    match frame {
                        None => {
                            response.hand_back();
                            return None;
                        }
                        Some(Err(e)) => {
                            let error = Error::request(format!(
                                "reading the response body: {e}{}",
                                source_text(&e)
                            ));
                            return Some((Err(error), None));
                        }
                        Some(Ok(frame)) => {
                            // Trailers carry nothing this crate reads.
                            if let Ok(data) = frame.into_data()
                                && !data.is_empty()
                            {
                                return Some((Ok(data), Some(response)));
                            }
                        }
                    }
                }
            },
        ))
    }
}

/// A request body as hyper reads it: its bytes, a deferred one's already
/// produced ([`PipeClient::send_once`]).
struct OutBody(Option<Bytes>);

impl hyper::body::Body for OutBody {
    type Data = Bytes;
    type Error = std::io::Error;

    fn poll_frame(
        mut self: std::pin::Pin<&mut Self>,
        _cx: &mut Context<'_>,
    ) -> Poll<Option<Result<Frame<Bytes>, std::io::Error>>> {
        Poll::Ready(
            self.0
                .take()
                .filter(|bytes| !bytes.is_empty())
                .map(|bytes| Ok(Frame::data(bytes))),
        )
    }

    fn is_end_stream(&self) -> bool {
        self.0.as_ref().is_none_or(Bytes::is_empty)
    }

    fn size_hint(&self) -> SizeHint {
        SizeHint::with_exact(self.0.as_ref().map_or(0, |bytes| bytes.len() as u64))
    }
}
