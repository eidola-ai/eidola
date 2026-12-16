//! Reading an answer from a peer, **bounded as the bytes arrive**.
//!
//! ## The class rule
//!
//! *Every read from a peer is capped while it runs, and every await on a peer
//! has a deadline.* Neither half is optional and neither implies the other: a
//! deadline bounds elapsed time and not bytes (a backend can send gigabytes
//! inside ten seconds), and a cap bounds bytes and not time (a backend can send
//! one byte a minute forever). A "peer" here is anything on the other end of a
//! socket — an external OpenAI-compatible backend, a local engine, the Eidola
//! server — because the property that matters is that this process does not
//! choose what arrives, not who is nominally trusted.
//!
//! `Content-Length` is not the cap. It is a claim by the same party that
//! supplies the body, so it may be used to refuse *early* and never to decide
//! when to stop: the bound is enforced against bytes actually received. That is
//! the rule the updater's `fetch_url_network` already states for signed release
//! documents, and this module is where the rest of the crate says it once.
//!
//! ## Two endings, one reader
//!
//! What a caller does at the ceiling differs by surface and the difference is
//! deliberate:
//!
//! - **An API answer** (a model catalog, an account call) is refused. A
//!   truncated JSON document is not a smaller answer, it is no answer, and the
//!   caller has somewhere honest to put the failure.
//! - **A completion** — proxied, or a chat turn's own — keeps what it read and
//!   records it as the truncation it is, and the exchange fails: the proxy
//!   answers its caller a gateway failure, the turn writes no answer. The
//!   Record is evidence a reader goes looking for, and a body that stopped at
//!   this app's ceiling is a fact about the exchange rather than a reason to
//!   forget it.
//!
//! Both come out of [`read_bounded`]; only the ending differs.

use std::borrow::Cow;

use crate::error::AppError;

/// The ceiling for a small API answer — a model catalog, an account or
/// credential call.
///
/// These documents are kilobytes: a catalog of a hundred models with full
/// pricing is well under a hundred of them. Two megabytes is a ceiling rather
/// than a size, generous enough that no honest server meets it and small enough
/// that a dishonest one cannot spend this process's memory through it.
pub(crate) const API_ANSWER_MAX_BYTES: usize = 2 << 20;

/// The most of one **completion** this app will hold — a blocking answer, or
/// the answer assembled from a stream (its deltas, not the events they arrive
/// in, which [`MAX_ASSEMBLED_STREAM_BYTES`] bounds).
///
/// **The retention cap's other half, and the one the process feels.**
/// [`crate::recorded::RECORD_BODY_MAX_BYTES`] bounds what a `request` row
/// keeps; it cannot bound what reading the answer costs, because a blocking
/// transport buffers the whole body before anything can seal it, and a turn's
/// stream accumulates the deltas it is assembling into an answer. A backend
/// that answers without end — or an intermediary streaming an enormous error
/// page — would otherwise cost this process the whole answer in memory.
///
/// Eight megabytes is far past any completion a model produces (a 128k-token
/// answer is around half a megabyte, and a turn asks for at most 4096 tokens)
/// and far short of a size worth holding. A body that reaches it is not an
/// answer this app can use, so the read stops there and the exchange is
/// recorded as the truncation it is; a stream's answer that reaches it is
/// read on to the stream's end, where its refunds are, and then refused.
pub(crate) const MAX_RESPONSE_BYTES: usize = 8 << 20;

/// The most of a stream, padding aside, that is read to assemble one answer.
///
/// **A stream is an answer in an envelope.** Each delta arrives in an event
/// that repeats the completion's id, model and framing around a few bytes of
/// text, so a long answer's stream is many times the answer's size. The
/// answer assembled from it is held to [`MAX_RESPONSE_BYTES`], as a body is;
/// this bounds the envelope, which is read and not held, at enough for the
/// longest output a catalog model declares with a kilobyte of event around
/// every token. A stream past it is not one an answer comes out of. Both
/// readers of an Eidola stream hold to it: the blocking read that assembles
/// one ([`crate::whole_answer::WholeAnswer::read`]) and a turn's streaming
/// round.
pub(crate) const MAX_ASSEMBLED_STREAM_BYTES: usize = 64 << 20;

/// The most one server-sent event may accumulate before it is refused.
///
/// **The frame accumulator's ceiling.** A stream's bytes go into a buffer and
/// only come out when [`crate::find_event_boundary`] finds the blank line that
/// ends an event, so a backend that sends one enormous event — or never sends a
/// terminator at all — grows that buffer until the process is out of memory,
/// with every other bound on the stream looking perfectly healthy.
///
/// A megabyte is orders of magnitude past any real event: a completion chunk is
/// hundreds of bytes and the terminal metadata event carrying a refund is a few
/// kilobytes. What passes it is not an event this app can use, so the stream
/// ends and the Record says why.
pub(crate) const MAX_SSE_EVENT_BYTES: usize = 1 << 20;

/// Whether an event that has **not** been taken out of the frame buffer yet
/// passes [`MAX_SSE_EVENT_BYTES`]: `complete` is the length of the next
/// complete event, if a boundary has arrived, and `residual` the bytes in the
/// buffer.
///
/// **Both, and the complete one before it is drained.** Checking only what is
/// left after the drain measures an event still accumulating, which is the
/// half that catches a backend that never ends one — and misses the half
/// where the oversized event arrives with its boundary in the same read: the
/// drain takes it whole, the residual is small, and an event of any size up to
/// the whole-stream ceiling is parsed and used.
pub(crate) fn event_past_ceiling(complete: Option<usize>, residual: usize) -> bool {
    complete.is_some_and(|len| len > MAX_SSE_EVENT_BYTES) || residual > MAX_SSE_EVENT_BYTES
}

/// The refusal a completion body past [`MAX_RESPONSE_BYTES`] is answered with,
/// on every consumer and **whatever its status**: the ceiling is this app's own
/// decision to stop reading, so it decides before anything else is asked of
/// the bytes — before the parse (a padded complete object parses perfectly),
/// and before a non-2xx's lenient reading of an error document (a status does
/// not make a fragment whole).
pub(crate) fn answer_past_ceiling(backend_id: &str) -> AppError {
    AppError::Network {
        message: format!(
            "`{backend_id}` sent an answer past the {MAX_RESPONSE_BYTES}-byte ceiling this app \
             reads, so what arrived is a fragment rather than an answer"
        ),
    }
}

/// The refusal an oversized event is answered with, on every streaming
/// consumer.
pub(crate) fn oversized_event(backend_id: &str) -> AppError {
    AppError::Network {
        message: format!(
            "`{backend_id}` sent a single event past the {MAX_SSE_EVENT_BYTES}-byte ceiling this \
             app will hold, or never ended one"
        ),
    }
}

/// The refunds a body that stopped partway had already carried whole: its
/// JSON document, complete before the read failed (what follows it in a
/// padded body is whitespace), so a credential's successor that arrived is
/// settled on rather than left to a recovery that may not have it.
pub(crate) fn refund_in(partial: &BoundedBody) -> Option<serde_json::Value> {
    if partial.over_ceiling {
        return None;
    }
    let body = serde_json::from_slice::<serde_json::Value>(&partial.bytes).ok()?;
    crate::inline_refund(&body).cloned()
}

/// One answer read from a peer, bounded.
#[derive(Debug, Default)]
pub(crate) struct BoundedBody {
    /// What was read, to the ceiling — and **the only count there is**. The
    /// chunk that crosses the ceiling is cut at it and its remainder dropped
    /// unexamined, so a body that stopped at the ceiling is known to be at
    /// least this large and nothing more; a second, larger count would put two
    /// boundaries on one row (bytes "received" past the point the row says
    /// reading stopped).
    pub(crate) bytes: Vec<u8>,
    /// Whether the ceiling is why the read stopped.
    pub(crate) over_ceiling: bool,
}

impl BoundedBody {
    pub(crate) fn text(&self) -> Cow<'_, str> {
        String::from_utf8_lossy(&self.bytes)
    }
}

/// A read that failed part-way, with **what had arrived before it failed**.
///
/// The prefix is part of the exchange: a peer that sent half a body and then
/// reset sent that half, and a surface that records exchanges records it — a
/// row claiming an empty response where bytes arrived is a trail describing an
/// exchange that did not happen. A caller with no record to write converts
/// this into its error (`?` does, through the `From` below) and the prefix is
/// dropped there, deliberately rather than by the reader.
#[derive(Debug)]
pub(crate) struct ReadFailure {
    pub(crate) error: AppError,
    /// Everything read before the failure, to the ceiling.
    pub(crate) partial: BoundedBody,
}

impl From<ReadFailure> for AppError {
    fn from(failure: ReadFailure) -> Self {
        failure.error
    }
}

/// Read a response body, stopping at `ceiling` bytes.
///
/// The bound is applied **while reading**: `Response::text()` and
/// `Response::json()` buffer whatever the peer sends before anything can cap
/// it, so a ceiling checked afterwards is a ceiling on the value and not on the
/// cost. A read that fails hands back the prefix it had ([`ReadFailure`]).
pub(crate) async fn read_bounded(
    response: crate::transport::Response,
    ceiling: usize,
) -> Result<BoundedBody, ReadFailure> {
    read_bounded_within(response, ceiling, None).await
}

/// [`read_bounded`], and with `silence` a body that sends nothing for that
/// long fails, keeping the prefix it had: for a peer that sends what it has at
/// once, so a pause that long is a peer that has stopped.
pub(crate) async fn read_bounded_within(
    response: crate::transport::Response,
    ceiling: usize,
    silence: Option<std::time::Duration>,
) -> Result<BoundedBody, ReadFailure> {
    use futures_util::StreamExt;

    let mut stream = response.bytes_stream();
    let mut body = BoundedBody::default();
    loop {
        let next = match silence {
            Some(silence) => match crate::rt::timeout(silence, stream.next()).await {
                Ok(next) => next,
                Err(_) => {
                    return Err(ReadFailure {
                        error: AppError::Network {
                            message: "the response stopped arriving partway".to_string(),
                        },
                        partial: body,
                    });
                }
            },
            None => stream.next().await,
        };
        let Some(chunk) = next else { break };
        let chunk = match chunk {
            Ok(chunk) => chunk,
            Err(e) => {
                return Err(ReadFailure {
                    error: AppError::Network {
                        message: format!(
                            "failed to read the response: {}",
                            crate::error::request_error_text(e)
                        ),
                    },
                    partial: body,
                });
            }
        };
        let room = ceiling.saturating_sub(body.bytes.len());
        if chunk.len() > room {
            body.bytes.extend_from_slice(&chunk[..room]);
            body.over_ceiling = true;
            break;
        }
        body.bytes.extend_from_slice(&chunk);
    }
    Ok(body)
}

/// Read a small API answer: its status and its text, refused if it passes
/// [`API_ANSWER_MAX_BYTES`].
///
/// The refusal is the honest ending for this shape — a truncated document does
/// not parse, so continuing would only turn a size failure into a confusing
/// syntax one — and it names the ceiling rather than the size, because the size
/// is the peer's claim.
pub(crate) async fn read_api_answer(
    response: crate::transport::Response,
    what: &str,
) -> Result<(http::StatusCode, String), AppError> {
    let status = response.status();
    let body = read_bounded(response, API_ANSWER_MAX_BYTES).await?;
    Ok((status, whole_text(body, what)?))
}

/// The text of a bounded answer, or the size failure a truncated one **is**.
///
/// **`over_ceiling` is not advisory**, which is why the flag becomes a `Result`
/// here rather than being left for each reader to remember. A caller that reads
/// the bytes and drops it gets the worst of both: most oversized JSON truncates
/// into nothing and parses as `Null`, so a silent degradation is reported as
/// success — and the dangerous minority is a *complete* object followed by
/// padding, where the cut lands in the padding, the object parses perfectly,
/// and a partial answer is accepted as a whole one.
pub(crate) fn whole_text(body: BoundedBody, what: &str) -> Result<String, AppError> {
    if body.over_ceiling {
        return Err(AppError::Network {
            message: format!(
                "{what} was larger than the {API_ANSWER_MAX_BYTES}-byte ceiling this app reads"
            ),
        });
    }
    Ok(body.text().into_owned())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A one-shot loopback server answering with `body`. The bound lives on a
    /// real `crate::transport::Response`, so the only honest way to hold it is against
    /// one.
    async fn serving_once(body: Vec<u8>) -> std::net::SocketAddr {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind");
        let addr = listener.local_addr().expect("addr");
        tokio::spawn(async move {
            let Ok((mut socket, _)) = listener.accept().await else {
                return;
            };
            // Read the request first: answering over unread bytes and closing
            // resets the connection, which the client meets as a read failure.
            let mut request = Vec::new();
            let mut byte = [0u8; 1];
            while !request.ends_with(b"\r\n\r\n") {
                match socket.read(&mut byte).await {
                    Ok(1) => request.push(byte[0]),
                    _ => break,
                }
            }
            let head = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\
                 Connection: close\r\n\r\n",
                body.len()
            );
            let _ = socket.write_all(head.as_bytes()).await;
            let _ = socket.write_all(&body).await;
            let _ = socket.shutdown().await;
        });
        addr
    }

    async fn get(addr: std::net::SocketAddr) -> crate::transport::Response {
        let _ = rustls::crypto::CryptoProvider::install_default(eidola_tls::provider());
        reqwest::Client::builder()
            .build()
            .expect("client")
            .get(format!("http://{addr}/"))
            .send()
            .await
            .expect("send")
            .into()
    }

    /// **The bound is on the bytes, not on the value.** A ceiling checked after
    /// `text()` has buffered the whole answer bounds what is kept and not what
    /// the read cost, which is the half a peer can spend.
    #[tokio::test]
    async fn a_peers_answer_is_bounded_while_it_arrives() {
        let addr = serving_once(vec![b'x'; API_ANSWER_MAX_BYTES + 4096]).await;
        let body = read_bounded(get(addr).await, API_ANSWER_MAX_BYTES)
            .await
            .expect("read");
        assert!(
            body.bytes.len() <= API_ANSWER_MAX_BYTES,
            "the read stops at the ceiling rather than after it: {} bytes",
            body.bytes.len()
        );
        assert!(body.over_ceiling, "and it knows why it stopped");
    }

    /// An API answer that passes the ceiling is **refused**, because a
    /// truncated document is not a smaller answer.
    #[tokio::test]
    async fn an_oversized_api_answer_is_refused_rather_than_truncated() {
        let addr = serving_once(vec![b'x'; API_ANSWER_MAX_BYTES + 1]).await;
        let refused = read_api_answer(get(addr).await, "the model list")
            .await
            .expect_err("an answer past the ceiling is no answer");
        assert!(
            refused.to_string().contains("ceiling"),
            "and it says so in the peer's own terms: {refused}"
        );

        // An ordinary answer comes back whole, with its status.
        let addr = serving_once(br#"{"data":[]}"#.to_vec()).await;
        let (status, text) = read_api_answer(get(addr).await, "the model list")
            .await
            .expect("read");
        assert_eq!(status, http::StatusCode::OK);
        assert_eq!(text, r#"{"data":[]}"#);
    }
}
