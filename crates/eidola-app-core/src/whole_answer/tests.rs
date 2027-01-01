//! An Eidola route's stream read into one answer, and the endings that are not
//! one.

use super::*;

const MODEL: &str = "m";

fn reader(ceiling: usize) -> crate::items_answer::Reader {
    crate::items_answer::Reader::new(&[], MODEL, ceiling)
}

fn refunds() -> Value {
    serde_json::json!([{"refund": "cmVmdW5k", "issuer_key_id": "00"}])
}

/// The gateway's event that gives the refunds back.
fn refund_event() -> String {
    serde_json::json!({"type": "response.refund", "id": "r", "privacy": {},
        "verification": {}, "refunds": refunds()})
    .to_string()
}

/// The events of an answer that reasons, says `pieces` and calls a tool, up to
/// its last item's end.
fn opening(pieces: &[&str]) -> Vec<String> {
    let mut events = vec![
        serde_json::json!({"type": "response.created", "id": "r", "model": MODEL,
            "input_tokens": 9, "cached_tokens": 0}),
        serde_json::json!({"type": "item.started", "index": 0, "item": {"type": "reasoning"}}),
        serde_json::json!({"type": "item.delta", "index": 0, "delta": "Hm."}),
        serde_json::json!({"type": "item.done", "index": 0}),
        serde_json::json!({"type": "item.started", "index": 1, "item": {"type": "message"}}),
    ];
    events.extend(
        pieces
            .iter()
            .map(|text| serde_json::json!({"type": "item.delta", "index": 1, "delta": text})),
    );
    events.push(serde_json::json!({"type": "item.done", "index": 1}));
    events.iter().map(Value::to_string).collect()
}

fn done(status: &str) -> String {
    let mut done = serde_json::json!({"type": "response.done", "status": status, "usage": {
        "input_tokens": 9, "cached_tokens": 0, "output_tokens": 4, "reasoning_tokens": 1}});
    if status == "incomplete" {
        done["reason"] = "max_output_tokens".into();
    }
    done.to_string()
}

/// A whole answer as the gateway streams one.
fn whole(pieces: &[&str]) -> Vec<String> {
    let mut events = opening(pieces);
    events.extend([done("completed"), refund_event(), "[DONE]".to_string()]);
    events
}

/// The events, framed as the gateway frames a stream: fixed-size frames, the
/// events waiting plus padding.
fn framed(events: &[String]) -> Vec<u8> {
    use eidola_server_gateway::padding::{Cadence, Framer, StreamEvent};
    let mut framer = Framer::new(Cadence::CLIENT_FACING.frames);
    let mut out = framer.frame();
    for event in events {
        framer.push(&if event == "[DONE]" {
            StreamEvent::Done
        } else {
            StreamEvent::Json(event.clone())
        });
        out.extend(framer.frame());
    }
    while framer.backlog() > 0 {
        out.extend(framer.frame());
    }
    out
}

/// A one-shot loopback server answering `status` with `body` as
/// `content_type`; with `cut`, the response promises more than it sends and
/// the connection closes.
async fn serving_once(
    status: u16,
    content_type: &'static str,
    body: Vec<u8>,
    cut: bool,
) -> crate::transport::Response {
    use tokio::io::{AsyncReadExt, AsyncWriteExt};

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move {
        let Ok((mut socket, _)) = listener.accept().await else {
            return;
        };
        let mut request = Vec::new();
        let mut byte = [0u8; 1];
        while !request.ends_with(b"\r\n\r\n") {
            match socket.read(&mut byte).await {
                Ok(1) => request.push(byte[0]),
                _ => break,
            }
        }
        let length = body.len() + if cut { 4096 } else { 0 };
        let head = format!(
            "HTTP/1.1 {status} OK\r\nContent-Type: {content_type}\r\nContent-Length: {length}\r\n\
             Connection: close\r\n\r\n"
        );
        let _ = socket.write_all(head.as_bytes()).await;
        let _ = socket.write_all(&body).await;
        let _ = socket.shutdown().await;
    });
    let _ = rustls::crypto::CryptoProvider::install_default(eidola_tls::provider());
    reqwest::Client::builder()
        .build()
        .unwrap()
        .get(format!("http://{addr}/"))
        .send()
        .await
        .unwrap()
        .into()
}

/// A whole event stream that arrives in a single read.
fn in_one_read(body: Vec<u8>) -> crate::transport::Response {
    let response = http::Response::builder()
        .header("content-type", "text/event-stream")
        .body(body)
        .unwrap();
    reqwest::Response::from(response).into()
}

async fn read(events: &[String], ceiling: usize, cut: bool) -> Result<Answer, Box<AnswerFailure>> {
    let response = serving_once(200, "text/event-stream", framed(events), cut).await;
    WholeAnswer::Assembled
        .read_by(response, ceiling, "eidola", Some(reader(ceiling)))
        .await
}

async fn refused(events: &[String], ceiling: usize, cut: bool) -> Box<AnswerFailure> {
    match read(events, ceiling, cut).await {
        Ok(_) => panic!("not a whole answer"),
        Err(failure) => failure,
    }
}

/// **The answer is the body a blocking backend writes**: its text, its
/// reasoning, why it ended, and the refunds the stream gave back; and the
/// items it came as.
#[tokio::test]
async fn a_stream_is_read_into_a_blocking_body() {
    for (status, reason) in [("completed", "stop"), ("incomplete", "length")] {
        let mut events = opening(&["Half ", "a loaf."]);
        events.extend([done(status), refund_event(), "[DONE]".to_string()]);
        let answer = read(&events, peer_read::MAX_RESPONSE_BYTES, false)
            .await
            .ok()
            .expect("a whole answer");
        assert!(!answer.body.over_ceiling);
        let body: Value = serde_json::from_slice(&answer.body.bytes).unwrap();
        let choice = &body["choices"][0];
        assert_eq!(choice["message"]["content"], "Half a loaf.");
        assert_eq!(choice["message"]["reasoning_content"], "Hm.");
        assert_eq!(choice["finish_reason"], reason);
        assert_eq!(body["refunds"], refunds());
        assert_eq!(answer.items.expect("its items").items.len(), 2);
    }
}

/// **A stream the gateway cut short is no whole answer**, and its refunds,
/// delivered in band, are handed back to settle the spend: one whose answer
/// never ended, and one that did but never said `[DONE]`.
#[tokio::test]
async fn a_stream_cut_short_is_a_failure_carrying_its_refunds() {
    let mut unfinished = opening(&["Half an an"]);
    unfinished.push(refund_event());
    let mut undone = whole(&["Whole."]);
    undone.pop();
    for events in [unfinished, undone] {
        let failure = refused(&events, peer_read::MAX_RESPONSE_BYTES, false).await;
        assert!(
            failure
                .error
                .to_string()
                .contains("ended without finishing"),
            "{}",
            failure.error
        );
        assert_eq!(failure.refund, Some(refunds()));
    }
}

/// A stream whose read fails partway is a failure, with the refunds it
/// delivered before it (none here).
#[tokio::test]
async fn a_stream_that_breaks_is_a_failure() {
    let failure = refused(&opening(&["Half"]), peer_read::MAX_RESPONSE_BYTES, true).await;
    assert!(failure.error.to_string().contains("stream read failed"));
    assert_eq!(failure.refund, None);
}

/// An answer whose stream said it was over is whole, though the connection
/// then breaks inside the padding after it, or what comes with its end is
/// nothing a node sends.
#[tokio::test]
async fn a_stream_is_whole_whatever_follows_its_end() {
    for after in ["", "event: other\ndata: x\n\n"] {
        let mut stream = framed(&whole(&["Whole."]));
        stream.extend(after.bytes());
        let response = serving_once(200, "text/event-stream", stream, true).await;
        let answer = WholeAnswer::Node(std::time::Duration::from_secs(10))
            .read_by(response, 1_000, "engine", Some(reader(1_000)))
            .await
            .ok()
            .expect("a whole answer");
        let body: Value = serde_json::from_slice(&answer.body.bytes).unwrap();
        assert_eq!(body["choices"][0]["message"]["content"], "Whole.");
    }
}

/// **Nothing after `[DONE]` reaches a reader or fails the read**, though it
/// came in the same read: another event, one past the ceiling of any, or one
/// that never ends. The refunds before it are kept.
#[tokio::test]
async fn nothing_after_a_streams_end_is_read() {
    let idle = std::time::Duration::from_secs(10);
    let flood = "x".repeat(peer_read::MAX_SSE_EVENT_BYTES + 1);
    let item = r#"{"type":"item.delta","index":1,"delta":"More."}"#;
    let delta = r#"{"choices":[{"delta":{"content":"More."}}]}"#;
    for after in [
        format!("data: {item}\n\n"),
        format!("data: {delta}\n\n"),
        format!("data: {{\"type\":\"{flood}\"}}\n\n"),
        format!("data: {flood}"),
    ] {
        let stream = || {
            let mut stream = framed(&whole(&["Whole."]));
            stream.extend(after.bytes());
            in_one_read(stream)
        };
        let of = &after[..after.len().min(60)];
        for strictness in [
            Strictness::Node(idle),
            Strictness::Padded(idle),
            Strictness::Lenient,
        ] {
            let mut events = Vec::new();
            let ceiling = peer_read::MAX_ASSEMBLED_STREAM_BYTES;
            let read = read_events(stream(), "b", ceiling, strictness, |event| {
                events.push(event.to_string());
            })
            .await;
            assert_eq!(events.len(), whole(&["Whole."]).len() - 1, "{of}");
            assert!(!events.iter().any(|event| event.contains("More.")), "{of}");
            assert!(read.finished && read.read_error.is_none(), "{of}");
            // A node sends none.
            if !matches!(strictness, Strictness::Node(_)) {
                assert_eq!(read.refund, Some(refunds()), "{of}");
            }
        }
        for kind in [WholeAnswer::Node(idle), WholeAnswer::Assembled] {
            let answer = kind
                .read_by(stream(), 1_000, "b", Some(reader(1_000)))
                .await
                .ok()
                .expect("a whole answer");
            let body: Value = serde_json::from_slice(&answer.body.bytes).unwrap();
            assert_eq!(body["choices"][0]["message"]["content"], "Whole.", "{of}");
        }
    }
}

/// **An answer of items that could not be read says so**, whether its stream
/// then ends, ends unfinished or breaks.
#[tokio::test]
async fn an_unread_answer_says_why_however_its_stream_ends() {
    let weights = |byte: &str| format!("sha256:{}", byte.repeat(32));
    let created = serde_json::json!({"type": "response.created", "id": "r",
        "model": weights("ff"), "input_tokens": 1, "cached_tokens": 0})
    .to_string();
    let done = [created.clone(), "[DONE]".to_string()];
    for (events, cut) in [(&done[..], false), (&done[..1], false), (&done[..1], true)] {
        let response = serving_once(200, "text/event-stream", framed(events), cut).await;
        let reader = crate::items_answer::Reader::new(&[], &weights("00"), 1_000);
        let Err(failure) = WholeAnswer::Assembled
            .read_by(
                response,
                peer_read::MAX_RESPONSE_BYTES,
                "eidola",
                Some(reader),
            )
            .await
        else {
            panic!("an answer from other weights is not one");
        };
        let said = failure.error.to_string();
        assert!(
            said.contains("another model"),
            "{} {cut}: {said}",
            events.len()
        );
    }
}

/// **The ceiling is on the answer, not on the stream it arrives in.** Every
/// delta comes wrapped in an event many times its size, so a long answer in
/// small deltas is a stream far past the ceiling and an answer well under it;
/// one whose deltas pass the ceiling is refused, with the refunds its end
/// carried.
#[tokio::test]
async fn the_ceiling_counts_the_answer_not_its_envelope() {
    let ceiling = 4096;
    let events = whole(&["y"; 512]);
    assert!(events.iter().map(String::len).sum::<usize>() > 4 * ceiling);
    let answer = read(&events, ceiling, false)
        .await
        .ok()
        .expect("an answer under the ceiling");
    let body: Value = serde_json::from_slice(&answer.body.bytes).unwrap();
    assert_eq!(body["choices"][0]["message"]["content"], "y".repeat(512));

    let failure = refused(&whole(&["y"; 4096]), ceiling, false).await;
    assert!(
        failure.error.to_string().contains("ceiling"),
        "{}",
        failure.error
    );
    assert_eq!(failure.refund, Some(refunds()));
}

/// A `2xx` that is not a stream is refused, after its refunds are read.
#[tokio::test]
async fn a_blocking_body_to_a_stream_ask_is_refused_with_its_refunds() {
    let body = serde_json::json!({
        "choices": [{"message": {"role": "assistant", "content": "x"}}],
        "refunds": refunds(),
    });
    let response = serving_once(
        200,
        "application/json",
        body.to_string().into_bytes(),
        false,
    )
    .await;
    let Err(failure) = WholeAnswer::Assembled
        .read_by(
            response,
            peer_read::MAX_RESPONSE_BYTES,
            "eidola",
            Some(reader(peer_read::MAX_RESPONSE_BYTES)),
        )
        .await
    else {
        panic!("not the shape asked for");
    };
    assert!(failure.error.to_string().contains("not server-sent events"));
    assert_eq!(failure.refund, Some(refunds()));
}

/// A non-2xx is an error document on either transport, read whole with its
/// refunds in it, and a body from any backend but Eidola's is read as it is.
#[tokio::test]
async fn error_documents_and_other_backends_are_read_as_bodies() {
    let body = br#"{"error":{"message":"no"},"refunds":[{"refund":"r"}]}"#.to_vec();
    let response = serving_once(503, "application/json", body.clone(), false).await;
    let answer = WholeAnswer::Assembled
        .read_by(
            response,
            peer_read::MAX_RESPONSE_BYTES,
            "eidola",
            Some(reader(peer_read::MAX_RESPONSE_BYTES)),
        )
        .await
        .ok()
        .expect("read whole");
    assert_eq!(answer.body.bytes, body);
    let response = serving_once(200, "application/json", body.clone(), false).await;
    let answer = WholeAnswer::Body
        .read_by(response, peer_read::MAX_RESPONSE_BYTES, "other", None)
        .await
        .ok()
        .expect("read whole");
    assert_eq!(answer.body.bytes, body);
}
