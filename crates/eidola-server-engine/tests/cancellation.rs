//! A caller that goes away, or stops reading, gives its admission permit back promptly and
//! stops the engine's work for it, in every phase of its request: waiting for a
//! preparation slot, queued in the engine, in a chunked prefill, decoding, and stalled
//! with its connection open. Over real HTTP on raw sockets (so the test controls exactly
//! when the connection ends), with the real chat pipeline in front of the mock executor
//! slowed to a known step time, so "within one step" is measurable.
//!
//! Each test prints the release latency it measured (`--nocapture`).

mod common;

use common::ChatParts as _;

use std::sync::Arc;
use std::time::{Duration, Instant};

use eidola_engine::engine::SchedulerConfig;
use eidola_engine::executor::{Executor, ExecutorError, StepInput, StepOutput};
use eidola_engine::mock::{Geometry, MockConfig, MockExecutor, mimo_like_spec};
use eidola_engine::secret::SaltDeriver;
use eidola_engine::spec::ModelSpec;
use eidola_server_engine::auth::CallerTokens;
use eidola_server_engine::http::{self, AppState};
use eidola_server_engine::worker::{self, Admission};
use serde_json::{Value, json};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpStream;

/// The mock executor's step time.
const STEP: Duration = Duration::from_millis(20);

/// The prefill chunk: a long prompt takes many steps to prefill.
const CHUNK: u32 = 16;

/// The mock executor, every step that runs a row slowed to [`STEP`].
struct Slow(MockExecutor);

impl Executor for Slow {
    fn spec(&self) -> &ModelSpec {
        self.0.spec()
    }
    fn execute(&mut self, step: &StepInput) -> Result<StepOutput, ExecutorError> {
        if !step.seqs.is_empty() {
            std::thread::sleep(STEP);
        }
        self.0.execute(step)
    }
}

/// A node over the slowed mock executor, with `max_seqs` seats, `slots` preparation
/// slots, and connections failed once their writes stall for `write_stall`.
async fn node(max_seqs: u32, slots: usize, write_stall: Duration) -> common::TestNode {
    let (stopped_tx, stopped_rx) = tokio::sync::oneshot::channel();
    std::mem::forget(stopped_rx);
    let model = common::loaded();
    let vocab = model.tokenizer().vocab_size() as u32;
    let spec = mimo_like_spec(
        Geometry::default()
            .vocab(vocab)
            .block_size(16)
            .num_blocks(256),
        128,
        128,
    );
    let engine = worker::spawn(
        move || Ok(Slow(MockExecutor::new(spec, MockConfig::default()))),
        SchedulerConfig {
            max_seqs,
            max_prefill_chunk: CHUNK,
            max_batched_tokens: 64,
            eos_token_ids: Vec::new(),
            speculative: false,
            ..SchedulerConfig::default()
        },
        Duration::from_secs(60),
        stopped_tx,
    )
    .unwrap();
    let admission = Admission::new(8);
    let preparing = Arc::new(tokio::sync::Semaphore::new(slots));
    let drain = eidola_server_engine::drain::Drain::new(
        admission.clone(),
        eidola_server_engine::drain::DrainConfig::DEFAULT,
    );
    let checks = Arc::new(tokio::sync::Semaphore::new(1));
    let state = Arc::new(AppState {
        model_id: common::MODEL_ID.into(),
        executor: "cpu",
        device: None,
        max_model_len: 1024,
        model,
        token: CallerTokens::new(common::TOKEN.into(), "GATEWAY_TOKEN").unwrap(),
        salts: SaltDeriver::new(),
        engine: engine.clone(),
        admission: admission.clone(),
        preparing: preparing.clone(),
        checks: checks.clone(),
        drain: drain.clone(),
        body_read_deadline: http::BODY_READ_DEADLINE,
        overloaded: Default::default(),
        failed: Default::default(),
        streams_failed: Default::default(),
    });
    let telemetry = eidola_server_engine::telemetry::Source::new(&state);
    common::TestNode::serve_with_write_stall(
        eidola_server_engine::Node {
            telemetry,
            router: http::router(state),
            engine,
            admission,
            preparing,
            checks,
            drain,
            weights_hash: common::weights_hash().into(),
            engine_stopped: tokio::sync::oneshot::channel().1,
        },
        write_stall,
    )
    .await
}

/// A streamed chat request's bytes, as the gateway sends it.
fn chat_request(node: &common::TestNode, body: &Value) -> Vec<u8> {
    let mut body = body.clone();
    body["stream"] = true.into();
    body["stream_options"] = json!({"include_usage": true});
    let body = serde_json::to_vec(&body).unwrap();
    let addr = node.base.strip_prefix("http://").unwrap();
    let mut wire = format!(
        "POST /v1/chat/completions HTTP/1.1\r\nhost: {addr}\r\nauthorization: Bearer {}\r\n\
         x-eidola-weights-sha256: {}\r\ncontent-type: application/json\r\n\
         content-length: {}\r\n\r\n",
        common::TOKEN,
        node.weights,
        body.len()
    )
    .into_bytes();
    wire.extend_from_slice(&body);
    wire
}

/// Sends `body` on a connection of its own and returns the connection once the response
/// head has arrived (the stream is open).
async fn open_stream(node: &common::TestNode, body: &Value) -> TcpStream {
    let addr = node.base.strip_prefix("http://").unwrap();
    let mut socket = TcpStream::connect(addr).await.unwrap();
    socket.write_all(&chat_request(node, body)).await.unwrap();
    read_head(&mut socket).await;
    socket
}

async fn read_head(socket: &mut TcpStream) {
    let mut seen = Vec::new();
    let mut byte = [0u8; 1];
    while !seen.ends_with(b"\r\n\r\n") {
        let n = tokio::time::timeout(Duration::from_secs(20), socket.read(&mut byte))
            .await
            .expect("the response head arrived")
            .unwrap();
        assert_eq!(n, 1, "the connection ended before the response head");
        seen.push(byte[0]);
    }
    assert!(
        seen.starts_with(b"HTTP/1.1 200"),
        "{}",
        String::from_utf8_lossy(&seen)
    );
}

/// A long story's request, its prompt about `words` words.
fn long_request(words: usize, max_tokens: u32) -> Value {
    let text = "story ".repeat(words);
    common::request(&text, max_tokens)
}

/// Waits until the node's admission permits in use are `in_flight` and the engine holds
/// `in_engine` requests, and returns how long that took from `since`.
async fn released(
    node: &common::TestNode,
    in_flight: u32,
    in_engine: u64,
    since: Instant,
    limit: Duration,
) -> Duration {
    loop {
        if node.admission.in_flight() == in_flight && node.stats().in_engine == in_engine {
            return since.elapsed();
        }
        assert!(
            since.elapsed() < limit,
            "not released within {limit:?}: {} permits, {:?}",
            node.admission.in_flight(),
            node.stats()
        );
        tokio::time::sleep(Duration::from_millis(1)).await;
    }
}

/// Asserts that the engine runs no further step for the released request.
async fn no_more_steps(node: &common::TestNode) {
    let steps = node.stats().engine_steps;
    tokio::time::sleep(STEP * 10).await;
    assert_eq!(node.stats().engine_steps, steps, "the engine stopped");
}

/// A request in the middle of a chunked prefill stops within a step of its caller's
/// leaving: the prompt's remaining chunks are never computed, and the permit is back by
/// then.
#[tokio::test(flavor = "multi_thread")]
async fn leaving_during_prefill_stops_it_between_chunks() {
    let node = node(4, 4, http::WRITE_STALL_DEADLINE).await;
    let socket = open_stream(&node, &long_request(600, 8)).await;
    let started = node
        .wait_for(Duration::from_secs(20), |s| s.prefill_tokens > 0)
        .await;
    assert_eq!(started.generated_tokens, 0);
    let left = Instant::now();
    drop(socket);
    let took = released(&node, 0, 0, left, Duration::from_secs(5)).await;
    let s = node.stats();
    eprintln!("prefill: permit back {took:?} after the caller left");
    assert_eq!((s.cancelled, s.finished), (1, 0), "{s:?}");
    assert_eq!(s.generated_tokens, 0, "{s:?}");
    // Its prompt is several hundred tokens; at most the chunk in flight and the next
    // (the stats lag a step) ran after the caller left.
    assert!(
        s.prefill_tokens <= started.prefill_tokens + 3 * u64::from(CHUNK),
        "prefill ran on: {} tokens before leaving, {} after",
        started.prefill_tokens,
        s.prefill_tokens
    );
    assert!(took < STEP * 25, "{took:?}");
    no_more_steps(&node).await;
}

/// A decoding request stops within a step of its caller's leaving.
#[tokio::test(flavor = "multi_thread")]
async fn leaving_during_decode_stops_it_within_a_step() {
    let node = node(4, 4, http::WRITE_STALL_DEADLINE).await;
    let socket = open_stream(&node, &long_request(4, 900)).await;
    let decoding = node
        .wait_for(Duration::from_secs(20), |s| s.generated_tokens > 2)
        .await;
    let left = Instant::now();
    drop(socket);
    let took = released(&node, 0, 0, left, Duration::from_secs(5)).await;
    let s = node.stats();
    eprintln!("decode: permit back {took:?} after the caller left");
    assert_eq!((s.cancelled, s.finished), (1, 0), "{s:?}");
    assert!(
        s.generated_tokens <= decoding.generated_tokens + 3,
        "decoding ran on: {} tokens before leaving, {} after",
        decoding.generated_tokens,
        s.generated_tokens
    );
    assert!(took < STEP * 25, "{took:?}");
    no_more_steps(&node).await;
}

/// A request queued behind a running one (one seat) gives its permit back as soon as its
/// caller leaves, and the running request is untouched.
#[tokio::test(flavor = "multi_thread")]
async fn leaving_while_queued_releases_at_once() {
    let node = node(1, 4, http::WRITE_STALL_DEADLINE).await;
    let running = open_stream(&node, &long_request(4, 900)).await;
    // The running stream is read throughout, so only the queued one leaves.
    let mut running = running;
    let reader = tokio::spawn(async move {
        let mut buf = vec![0u8; 1 << 16];
        while running.read(&mut buf).await.is_ok_and(|n| n > 0) {}
    });
    node.wait_for(Duration::from_secs(20), |s| s.running == 1)
        .await;
    let queued = open_stream(&node, &long_request(4, 900)).await;
    node.wait_for(Duration::from_secs(20), |s| s.waiting == 1)
        .await;
    let left = Instant::now();
    drop(queued);
    let took = released(&node, 1, 1, left, Duration::from_secs(5)).await;
    eprintln!("queued: permit back {took:?} after the caller left");
    let s = node.stats();
    assert_eq!((s.cancelled, s.running, s.waiting), (1, 1, 0), "{s:?}");
    assert!(took < STEP * 25, "{took:?}");
    reader.abort();
}

/// A caller that keeps its connection open but stops reading: the engine stops computing
/// for it once its buffer is full, and the connection fails once the node's writes to it
/// have stalled for the deadline, which gives the permit back and closes the connection.
#[tokio::test(flavor = "multi_thread")]
async fn a_stalled_reader_is_dropped_at_the_write_deadline() {
    let write_stall = Duration::from_millis(500);
    let node = node(4, 4, write_stall).await;
    let addr: std::net::SocketAddr = node.base.strip_prefix("http://").unwrap().parse().unwrap();
    let socket = tokio::net::TcpSocket::new_v4().unwrap();
    // A small window, so the node's writes stall soon after this side stops reading.
    socket.set_recv_buffer_size(4096).unwrap();
    let mut socket = socket.connect(addr).await.unwrap();
    socket
        .write_all(&chat_request(&node, &long_request(4, 900)))
        .await
        .unwrap();
    read_head(&mut socket).await;
    let stopped = Instant::now();

    // Nothing more is read. The engine cuts the request off, and the connection's stalled
    // writes then end it.
    let took = released(&node, 0, 0, stopped, Duration::from_secs(60)).await;
    let s = node.stats();
    eprintln!("stalled reader: permit back {took:?} after it stopped reading; {s:?}");
    assert_eq!((s.cancelled, s.finished), (1, 0), "{s:?}");
    no_more_steps(&node).await;

    // The node closed the connection: what it had written drains, then it ends.
    let mut buf = vec![0u8; 1 << 16];
    let ended = tokio::time::timeout(Duration::from_secs(10), async {
        while socket.read(&mut buf).await.is_ok_and(|n| n > 0) {}
    })
    .await;
    assert!(ended.is_ok(), "the node closed the connection");
}

/// A request waiting for a preparation slot holds only its permit, and nothing of it
/// reaches the engine once its caller has left. Its leaving is noticed once the server has
/// read its whole body off the connection: a short body (what fits the server's first
/// read) at once, while the slot is still taken; a long one only once the slot frees and
/// the rest of it is read.
#[tokio::test(flavor = "multi_thread")]
async fn leaving_while_waiting_for_a_slot_never_reaches_the_engine() {
    use std::io::Write;
    let node = node(4, 1, http::WRITE_STALL_DEADLINE).await;
    let addr = node.base.strip_prefix("http://").unwrap().to_string();
    // An upload that sends its head and a few body bytes, then nothing, holds the slot.
    let stall = || {
        let mut s = std::net::TcpStream::connect(&addr).unwrap();
        let head = format!(
            "POST /v1/chat/completions HTTP/1.1\r\nhost: {addr}\r\nauthorization: Bearer {}\r\n\
             x-eidola-weights-sha256: {}\r\ncontent-type: application/json\r\n\
             content-length: 1000000\r\n\r\n{{\"model\":",
            common::TOKEN,
            node.weights
        );
        s.write_all(head.as_bytes()).unwrap();
        s
    };
    let slot_taken = || async {
        let start = Instant::now();
        while node.preparing.available_permits() != 0 {
            assert!(
                start.elapsed() < Duration::from_secs(10),
                "the upload took the slot"
            );
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
    };

    // A short body: noticed while the slot is still taken.
    let stalled = stall();
    slot_taken().await;
    let mut waiter = TcpStream::connect(&addr).await.unwrap();
    waiter
        .write_all(&chat_request(&node, &long_request(4, 900)))
        .await
        .unwrap();
    released(&node, 2, 0, Instant::now(), Duration::from_secs(10)).await;
    let left = Instant::now();
    drop(waiter);
    let took = released(&node, 1, 0, left, Duration::from_secs(5)).await;
    eprintln!("waiting for a slot, short body: permit back {took:?} after the caller left");
    assert_eq!(
        node.preparing.available_permits(),
        0,
        "the upload still holds the slot"
    );

    // A long body: noticed once the slot frees.
    let mut waiter = TcpStream::connect(&addr).await.unwrap();
    waiter
        .write_all(&chat_request(&node, &long_request(150_000, 900)))
        .await
        .unwrap();
    released(&node, 2, 0, Instant::now(), Duration::from_secs(10)).await;
    drop(waiter);
    tokio::time::sleep(Duration::from_millis(300)).await;
    let held = node.admission.in_flight();
    let freed = Instant::now();
    drop(stalled);
    let took = released(&node, 0, 0, freed, Duration::from_secs(10)).await;
    eprintln!(
        "waiting for a slot, long body: {held} permits held while the slot was taken; \
         permit back {took:?} after the slot freed"
    );
    assert_eq!(
        held, 2,
        "a long body's leaving is noticed once the slot frees"
    );
    assert_eq!(node.stats().submitted, 0, "{:?}", node.stats());
    let start = Instant::now();
    while node.preparing.available_permits() != 1 {
        assert!(
            start.elapsed() < Duration::from_secs(10),
            "the slot came back"
        );
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
}
