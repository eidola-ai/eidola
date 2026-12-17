//! The Record's network half: **every request a client of this crate sends
//! is written down by the transport that sends it.**
//!
//! Every client is built from a [`super::Transport`], and every one carries
//! its [`Recorder`], so a new request anywhere in the crate is recorded
//! without asking to be: there is no recording call to forget. A `request`
//! row is written in two steps:
//!
//! - **Before the request leaves** ([`Draft::begin`]): its method, URL, route,
//!   headers and body, inserted ahead of the durability barrier, so the row is
//!   as durable as anything the request carries.
//! - **When the exchange ends** ([`Exchange`]): the send failed; the response
//!   body was read to its end, or its read failed; or the response (or its
//!   body stream, or the send itself) was dropped before then. The status,
//!   headers and the body as it arrived ([`RecordedBody`], bounded) are
//!   written then, with the attested connection that carried them. A drop
//!   writes from a task of its own, since nothing can wait in `Drop`.
//!
//! What a caller adds is what only it knows: which backend and credential a
//! request belongs to ([`super::RequestBuilder::record_backend`],
//! [`super::RequestBuilder::record_credential`]), the action it answered
//! (`db::attach_requests`, with [`super::Response::record_id`]), and its own
//! verdict on an exchange the status does not describe
//! (`db::note_request_error`).
//!
//! **Nothing secret is kept.** A header that carries a credential keeps its
//! scheme and loses its value ([`headers_for_record`]). A query parameter
//! keeps its name and loses its value, in a request's path
//! ([`path_for_record`]), a redirect's `Location` and an error's text alike. A
//! JSON body, sent or received, loses its spend credentials, its prefix-cache
//! key and the values of its secret members
//! ([`crate::recorded::SECRET_MEMBERS`]). A
//! request body's trailing padding and a stream's padding events are counted
//! and not kept, since they carry nothing a reader could use and would crowd
//! what does out of the retention cap.
//!
//! The one way out is explicit and says why
//! ([`super::RequestBuilder::off_record`]): a request that never leaves this
//! machine and that the app repeats on a timer, where a row per attempt would
//! bury every request a reader came to see.

use std::collections::HashMap;
use std::sync::{Arc, Mutex, Weak};

use http::{HeaderMap, Method, StatusCode};

use super::{BodyStream, ConnectionInfo, Error};
use crate::changes::Change;
use crate::recorded::RecordedBody;

/// Where the exchanges of a transport's clients are written: the profile's
/// database, through the core that owns it. A default one records nothing,
/// which is a client built outside a core (a unit test's).
#[derive(Clone, Default)]
pub(crate) struct Recorder {
    sink: Option<Arc<Sink>>,
}

struct Sink {
    core: Weak<crate::Inner>,
    /// The `connection` row written for each attested connection a response
    /// named, by the transport's identity for it (unique in this process).
    /// Held across the write so two responses on one connection write one row.
    connections: tokio::sync::Mutex<HashMap<u64, String>>,
}

impl Recorder {
    pub(crate) fn new(core: Weak<crate::Inner>) -> Self {
        Self {
            sink: Some(Arc::new(Sink {
                core,
                connections: tokio::sync::Mutex::default(),
            })),
        }
    }

    /// The draft of one request's row, which its builder fills in.
    pub(super) fn draft(&self, transport: &'static str) -> Draft {
        Draft {
            sink: self.sink.clone(),
            id: uuid::Uuid::now_v7().to_string(),
            transport,
            backend_id: None,
            credential_nonce: None,
            deferred: None,
        }
    }
}

impl Sink {
    /// A connection of the sink's own: a caller's connection is the caller's,
    /// and may hold a transaction this write must not join.
    async fn conn(&self) -> Option<(Arc<crate::Inner>, turso::Connection)> {
        let core = self.core.upgrade()?;
        match core.db_conn().await {
            Ok(conn) => Some((core, conn)),
            Err(e) => {
                eprintln!("warning: an exchange was not recorded: {e}");
                None
            }
        }
    }

    /// The `connection` row of the attested connection `info` names, written
    /// with its attestation the first time a response names it. `None` for a
    /// connection that passed no attestation: the row's route says how it went.
    async fn connection_row(
        &self,
        conn: &turso::Connection,
        info: Option<&ConnectionInfo>,
        origin: &str,
        now: i64,
    ) -> Option<String> {
        let info = info?;
        let attestation = info.attestation.as_ref()?;
        let mut rows = self.connections.lock().await;
        if let Some(row) = rows.get(&info.id) {
            return Some(row.clone());
        }
        let written = async {
            crate::db::upsert_attestation(
                conn,
                &attestation.attestation_hash,
                &attestation.attestation_doc,
                Some(&attestation.pcr_digest),
                now,
            )
            .await?;
            let row = uuid::Uuid::now_v7().to_string();
            crate::db::insert_connection(
                conn,
                &row,
                origin,
                info.transport,
                Some(&attestation.attestation_hash),
                now,
            )
            .await?;
            Ok::<_, crate::error::AppError>(row)
        }
        .await;
        match written {
            Ok(row) => {
                rows.insert(info.id, row.clone());
                Some(row)
            }
            Err(e) => {
                eprintln!("warning: a connection's attestation was not recorded: {e}");
                None
            }
        }
    }
}

/// What a request's builder knows of its row before the request is built.
pub(super) struct Draft {
    sink: Option<Arc<Sink>>,
    /// The row's id, fixed when the request is made, so a caller that gives
    /// up on a send before any response can still say why on its row.
    id: String,
    /// The Record's name for the route the client's connections take
    /// ([`super::Route::record_name`]).
    transport: &'static str,
    pub(super) backend_id: Option<String>,
    pub(super) credential_nonce: Option<String>,
    /// What the Record keeps of a deferred body, once the transport has
    /// asked for it.
    deferred: Option<Arc<Mutex<Option<Vec<u8>>>>>,
}

impl Draft {
    /// The draft of a redirect's next hop: a row of its own, recorded as
    /// this one is.
    pub(super) fn next_hop(&self) -> Draft {
        Draft {
            sink: self.sink.clone(),
            id: uuid::Uuid::now_v7().to_string(),
            transport: self.transport,
            backend_id: self.backend_id.clone(),
            credential_nonce: self.credential_nonce.clone(),
            deferred: None,
        }
    }

    /// The id of the row this request will have, if it is recorded.
    #[cfg(feature = "desktop")]
    pub(super) fn id(&self) -> Option<&str> {
        self.sink.as_ref().map(|_| self.id.as_str())
    }

    /// Write no row for this request.
    #[cfg(feature = "desktop")]
    pub(super) fn discard(&mut self) {
        self.sink = None;
    }

    /// A deferred body that keeps what the Record keeps of what it produces
    /// for this row: bounded and with its secrets withheld as soon as it is
    /// produced, so no copy of the whole body outlives its send.
    pub(super) fn capture(&mut self, body: super::Body) -> super::Body {
        let super::BodyKind::Deferred(chunk) = body.kind else {
            return body;
        };
        let slot = Arc::new(Mutex::new(None));
        self.deferred = Some(Arc::clone(&slot));
        super::Body {
            kind: super::BodyKind::Deferred(Box::pin(async move {
                let bytes = chunk.await?;
                let kept = crate::recorded::recorded_request(&bytes);
                *slot.lock().unwrap_or_else(|e| e.into_inner()) = Some(kept);
                Ok(bytes)
            })),
        }
    }

    /// Insert the request's row, before it leaves. `body` is the request's
    /// body when it is known up front; a deferred one is recorded when the
    /// exchange ends.
    pub(super) async fn begin(
        self,
        method: &Method,
        url: &url::Url,
        headers: &HeaderMap,
        body: Option<&[u8]>,
    ) -> Exchange {
        let Some(sink) = self.sink else {
            return Exchange { open: None };
        };
        let request_at = crate::now_ms();
        let origin = url.origin().ascii_serialization();
        let path = path_for_record(url);
        let id = self.id;
        let row = crate::db::Request {
            id: id.clone(),
            method: method.to_string(),
            origin: Some(origin.clone()),
            path,
            transport: Some(self.transport.to_string()),
            request_headers: Some(headers_for_record(headers)),
            request_body: body.map(crate::recorded::recorded_request),
            request_at,
            backend_id: self.backend_id,
            credential_nonce: self.credential_nonce,
            ..crate::db::Request::default()
        };
        if let Some((core, conn)) = sink.conn().await {
            match crate::db::insert_request(&conn, &row).await {
                Ok(()) => core.bus.emit(Change::Record),
                Err(e) => eprintln!("warning: an exchange was not recorded: {e}"),
            }
        }
        Exchange {
            open: Some(Box::new(Open {
                sink,
                id,
                origin,
                request_at,
                deferred: self.deferred,
                head: None,
                body: RecordedBody::default(),
                events: None,
            })),
        }
    }
}

/// One request's row while its exchange is under way: written when it ends,
/// however it ends — from a task of its own when it is dropped unfinished.
pub(crate) struct Exchange {
    open: Option<Box<Open>>,
}

struct Open {
    sink: Arc<Sink>,
    id: String,
    origin: String,
    request_at: i64,
    deferred: Option<Arc<Mutex<Option<Vec<u8>>>>>,
    head: Option<Head>,
    body: RecordedBody,
    /// The frame buffer of a server-sent event stream, which is kept event by
    /// event so its padding can be counted and not kept.
    events: Option<EventFrames>,
}

struct Head {
    status: StatusCode,
    headers: String,
    connection: Option<ConnectionInfo>,
}

/// How an exchange ended.
enum Ending {
    /// The send failed, and nothing came back.
    SendFailed(String),
    /// The send was dropped before a response arrived.
    Abandoned,
    /// The response body was read to its end.
    Read,
    /// The response body's read failed.
    ReadFailed(String),
    /// The response, or its body stream, was dropped before the body ended.
    Stopped,
    /// The response was a redirect this app followed, its body unread.
    Followed,
}

impl Exchange {
    /// An exchange that records nothing.
    pub(super) fn none() -> Self {
        Self { open: None }
    }

    /// The row's id, for a caller that attaches it to an action or adds its
    /// verdict. `None` where nothing is recorded.
    pub(crate) fn id(&self) -> Option<&str> {
        self.open.as_ref().map(|open| open.id.as_str())
    }

    /// The response's head has arrived.
    pub(super) fn responded(
        &mut self,
        status: StatusCode,
        headers: &HeaderMap,
        connection: Option<ConnectionInfo>,
    ) {
        if let Some(open) = self.open.as_mut() {
            if is_event_stream(headers) {
                open.events = Some(EventFrames::default());
            }
            open.head = Some(Head {
                status,
                headers: headers_for_record(headers),
                connection,
            });
        }
    }

    /// The send failed.
    pub(super) async fn send_failed(mut self, error: &Error) {
        if let Some(open) = self.open.take() {
            open.write(Ending::SendFailed(error.text_for_record()))
                .await;
        }
    }

    /// The response was a redirect this app followed.
    pub(super) async fn followed(mut self) {
        if let Some(open) = self.open.take() {
            open.write(Ending::Followed).await;
        }
    }

    /// `stream`, kept as it is read, its row written when it ends.
    pub(super) fn tee(self, stream: BodyStream) -> BodyStream {
        if self.open.is_none() {
            return stream;
        }
        use futures_util::StreamExt;
        Box::pin(futures_util::stream::unfold(
            Some((stream, self)),
            |state| async move {
                let (mut stream, mut exchange) = state?;
                match stream.next().await {
                    Some(Ok(bytes)) => {
                        if let Some(open) = exchange.open.as_mut() {
                            open.keep(&bytes);
                        }
                        Some((Ok(bytes), Some((stream, exchange))))
                    }
                    Some(Err(e)) => {
                        if let Some(open) = exchange.open.take() {
                            open.write(Ending::ReadFailed(e.text_for_record())).await;
                        }
                        Some((Err(e), None))
                    }
                    None => {
                        if let Some(open) = exchange.open.take() {
                            open.write(Ending::Read).await;
                        }
                        None
                    }
                }
            },
        ))
    }
}

impl Drop for Exchange {
    fn drop(&mut self) {
        let Some(open) = self.open.take() else {
            return;
        };
        if !crate::rt::in_runtime() {
            return;
        }
        let ending = if open.head.is_some() {
            Ending::Stopped
        } else {
            Ending::Abandoned
        };
        drop(crate::rt::spawn(open.write(ending)));
    }
}

impl Open {
    fn keep(&mut self, bytes: &[u8]) {
        match self.events.as_mut() {
            Some(frames) => frames.push(bytes, &mut self.body),
            None => self.body.push(bytes),
        }
    }

    async fn write(mut self: Box<Self>, ending: Ending) {
        if let Some(frames) = self.events.take() {
            frames.finish(&mut self.body);
        }
        let response_at = crate::now_ms();
        let deferred = self
            .deferred
            .as_ref()
            .and_then(|slot| slot.lock().unwrap_or_else(|e| e.into_inner()).take());
        let (error, read_to_end, note) = match ending {
            Ending::SendFailed(e) => (Some(e), false, None),
            Ending::Abandoned => (
                Some("this app abandoned the request before a response arrived".to_string()),
                false,
                None,
            ),
            Ending::Read => (None, true, None),
            Ending::ReadFailed(e) => (
                Some(format!("reading the response failed: {e}")),
                false,
                None,
            ),
            Ending::Followed => (
                None,
                false,
                Some(
                    "[eidola: this app followed this redirect and did not read its body.]"
                        .to_string(),
                ),
            ),
            Ending::Stopped => (
                None,
                false,
                Some(format!(
                    "\n\n[eidola: this app stopped reading the response here, after {} bytes. \
                     Anything after was not read.]\n",
                    self.body.received
                )),
            ),
        };
        let Some((core, conn)) = self.sink.conn().await else {
            return;
        };
        let connection_id = match &self.head {
            Some(head) => {
                self.sink
                    .connection_row(&conn, head.connection.as_ref(), &self.origin, response_at)
                    .await
            }
            None => None,
        };
        let head = self.head.take();
        let response_body = head.as_ref().map(|_| {
            let mut kept = std::mem::take(&mut self.body).seal_response(read_to_end);
            if let Some(note) = note {
                kept.extend_from_slice(note.as_bytes());
            }
            kept
        });
        let finish = crate::db::FinishedRequest {
            request_body: deferred,
            response_status: head.as_ref().map(|h| i64::from(h.status.as_u16())),
            response_headers: head.map(|h| h.headers),
            response_body,
            response_at,
            duration_ms: response_at - self.request_at,
            error,
            connection_id,
        };
        match crate::db::finish_request(&conn, &self.id, &finish).await {
            Ok(()) => core.bus.emit(Change::Record),
            Err(e) => eprintln!("warning: an exchange's ending was not recorded: {e}"),
        }
    }
}

/// A server-sent event stream's frame buffer: complete events go to the
/// Record one by one ([`RecordedBody::push_event`], which counts padding and
/// does not keep it), and an event that outgrows the retention cap is kept as
/// it is, so the buffer stays bounded whatever the peer sends.
#[derive(Default)]
struct EventFrames {
    buf: Vec<u8>,
    scan: crate::EventScan,
}

impl EventFrames {
    fn push(&mut self, bytes: &[u8], body: &mut RecordedBody) {
        self.buf.extend_from_slice(bytes);
        while let Some((pos, boundary)) = self.scan.next_boundary(&self.buf) {
            let event: Vec<u8> = self.buf.drain(..pos + boundary).collect();
            body.push_event(&event[..pos], &event[pos..]);
        }
        if self.buf.len() > crate::recorded::RECORD_BODY_MAX_BYTES {
            body.push(&self.buf);
            self.buf.clear();
            self.scan = crate::EventScan::default();
        }
    }

    fn finish(self, body: &mut RecordedBody) {
        if !self.buf.is_empty() {
            body.push_event(&self.buf, &[]);
        }
    }
}

/// Whether a response's own headers name server-sent events.
fn is_event_stream(headers: &HeaderMap) -> bool {
    headers.contains_key(http::header::CONTENT_TYPE) && crate::is_event_stream(headers)
}

/// A request's path as the Record keeps it: with the name of each query
/// parameter and none of their values. A signed download URL carries its
/// authorization in the query, and no request this app makes needs a value
/// there to be understood.
pub(super) fn path_for_record(url: &url::Url) -> String {
    if url.query().is_none() {
        return url.path().to_string();
    }
    let names: Vec<String> = url
        .query_pairs()
        .map(|(name, value)| match value.is_empty() {
            true => name.into_owned(),
            false => format!("{name}={}", crate::recorded::WITHHELD_VALUE),
        })
        .collect();
    format!("{}?{}", url.path(), names.join("&"))
}

/// A redirect's `Location` as the Record keeps it: as [`path_for_record`]
/// keeps a request's, each query parameter's name and none of its values,
/// and no fragment. The next hop of a signed download carries its own
/// signature here.
fn location_for_record(location: &str) -> String {
    let location = location.split('#').next().unwrap_or(location);
    let Some((target, query)) = location.split_once('?') else {
        return location.to_string();
    };
    let names: Vec<String> = query
        .split('&')
        .map(|pair| match pair.split_once('=') {
            Some((name, value)) if !value.is_empty() => {
                format!("{name}={}", crate::recorded::WITHHELD_VALUE)
            }
            _ => pair.to_string(),
        })
        .collect();
    format!("{target}?{}", names.join("&"))
}

/// A whole URL as the Record keeps it: its origin and
/// [`path_for_record`].
#[cfg(not(target_family = "wasm"))]
pub(super) fn url_for_record(url: &url::Url) -> String {
    format!(
        "{}{}",
        url.origin().ascii_serialization(),
        path_for_record(url)
    )
}

/// What the Record shows of a header map: a JSON array of `[name, value]`
/// pairs in their order, every name, and every value **except** a secret's —
/// `Authorization` and `Proxy-Authorization` keep their scheme, and a cookie,
/// or any value marked sensitive, keeps nothing.
pub(crate) fn headers_for_record(headers: &HeaderMap) -> String {
    let pairs: Vec<serde_json::Value> = headers
        .iter()
        .map(|(name, value)| {
            let credential =
                name == http::header::AUTHORIZATION || name == http::header::PROXY_AUTHORIZATION;
            let secret = credential
                || name == http::header::COOKIE
                || name == http::header::SET_COOKIE
                || value.is_sensitive();
            let text = String::from_utf8_lossy(value.as_bytes());
            let shown = match (secret, credential) {
                (false, _) if name == http::header::LOCATION => location_for_record(&text),
                (false, _) => text.into_owned(),
                (true, true) => text
                    .split_once(' ')
                    .map(|(scheme, _)| format!("{scheme} <redacted>"))
                    .unwrap_or_else(|| "<redacted>".to_string()),
                (true, false) => "<redacted>".to_string(),
            };
            serde_json::json!([name.as_str(), shown])
        })
        .collect();
    serde_json::Value::Array(pairs).to_string()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_credential_keeps_its_scheme_and_loses_its_value() {
        let mut headers = HeaderMap::new();
        headers.insert(
            http::header::AUTHORIZATION,
            "Basic dXNlcjpzZWNyZXQ=".parse().unwrap(),
        );
        headers.insert(
            http::header::CONTENT_TYPE,
            "application/json".parse().unwrap(),
        );
        let mut token: http::HeaderValue = "abc".parse().unwrap();
        token.set_sensitive(true);
        headers.insert("x-engine-token", token);
        let shown = headers_for_record(&headers);
        assert!(!shown.contains("dXNlcjpzZWNyZXQ="), "{shown}");
        assert!(!shown.contains("abc"), "{shown}");
        assert!(shown.contains("Basic <redacted>"), "{shown}");
        assert!(shown.contains("application/json"), "{shown}");
    }

    #[test]
    fn a_streams_padding_is_counted_and_not_kept() {
        let mut frames = EventFrames::default();
        let mut body = RecordedBody::default();
        frames.push(b": pad\n\ndata: {\"a\"", &mut body);
        frames.push(b":1}\n\n: pad\n\ndata: [DONE]", &mut body);
        frames.finish(&mut body);
        assert_eq!(body.kept, b"data: {\"a\":1}\n\ndata: [DONE]");
        assert_eq!(body.padding, 14);
    }

    #[test]
    fn a_query_keeps_its_names_and_loses_its_values() {
        let url = url::Url::parse(
            "https://cdn.example/models/m.gguf?X-Amz-Signature=abc&X-Amz-Expires=60&download",
        )
        .unwrap();
        assert_eq!(
            path_for_record(&url),
            "/models/m.gguf?X-Amz-Signature=<redacted>&X-Amz-Expires=<redacted>&download"
        );
        let plain = url::Url::parse("https://e.example/v1/models").unwrap();
        assert_eq!(path_for_record(&plain), "/v1/models");

        let mut headers = HeaderMap::new();
        headers.insert(
            http::header::LOCATION,
            "https://cdn.example/m.gguf?sig=abc&flag#frag"
                .parse()
                .unwrap(),
        );
        assert_eq!(
            headers_for_record(&headers),
            r#"[["location","https://cdn.example/m.gguf?sig=<redacted>&flag"]]"#
        );
    }
}
