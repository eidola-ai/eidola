//! The node's graceful shutdown (`eidola_server_engine::drain`): on the signal it takes
//! no new request, refusing it `503 draining` before reading it, and says so on its
//! probes; the streams it took finish within the deadline, and what outlasts it ends as a
//! `length` ending with its usage. Over real HTTP, with the real chat pipeline in front of
//! the mock executor slowed to a known step time, served by the node's own serving loop.

mod common;

use common::ChatParts as _;

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use eidola_common::engine_protocol::{CachedPrefix, PreAdmission, refused_before_admission};
use eidola_engine::engine::{FinishReason as EngineFinish, SchedulerConfig};
use eidola_engine::executor::{Executor, ExecutorError, StepInput, StepOutput};
use eidola_engine::mock::{Geometry, MockConfig, MockExecutor, mimo_like_spec};
use eidola_engine::secret::SaltDeriver;
use eidola_engine::spec::ModelSpec;
use eidola_server_engine::BootError;
use eidola_server_engine::auth::CallerTokens;
use eidola_server_engine::drain::{self, Drain, DrainConfig};
use eidola_server_engine::http::{self, AppState};
use eidola_server_engine::pipeline::Decoder;
use eidola_server_engine::telemetry::{Source, Value as Observed};
use eidola_server_engine::worker::{self, Admission, EngineHandle};
use serde_json::Value;

/// The mock executor's step time.
const STEP: Duration = Duration::from_millis(20);

/// How the mock executor runs.
#[derive(Clone, Default)]
struct Pace {
    /// What every step that runs a row takes.
    step: Duration,
    /// Every token sampled is this one.
    says: Option<u32>,
    /// It runs no row while this is set.
    held: Arc<AtomicBool>,
}

impl Pace {
    /// [`STEP`] a step.
    fn stepping() -> Self {
        Pace {
            step: STEP,
            ..Pace::default()
        }
    }
}

/// The mock executor at a [`Pace`].
struct Slow(MockExecutor, Pace);

impl Executor for Slow {
    fn spec(&self) -> &ModelSpec {
        self.0.spec()
    }
    fn execute(&mut self, step: &StepInput) -> Result<StepOutput, ExecutorError> {
        if !step.seqs.is_empty() {
            while self.1.held.load(Ordering::Acquire) {
                std::thread::sleep(Duration::from_millis(1));
            }
            std::thread::sleep(self.1.step);
        }
        let mut out = self.0.execute(step)?;
        if let Some(token) = self.1.says {
            out.tokens.fill(token);
        }
        Ok(out)
    }
}

/// What serving a node needs, over the slowed mock executor with `max_seqs` seats.
struct Parts {
    router: axum::Router,
    drain: Arc<Drain>,
    engine: EngineHandle,
    telemetry: Source,
    engine_stopped: tokio::sync::oneshot::Receiver<()>,
    /// The routes' state, held so the telemetry can be read once serving has ended.
    state: Arc<AppState>,
}

fn parts(config: DrainConfig, max_seqs: u32, pace: Pace) -> Parts {
    let (stopped_tx, engine_stopped) = tokio::sync::oneshot::channel();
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
        move || Ok(Slow(MockExecutor::new(spec, MockConfig::default()), pace)),
        SchedulerConfig {
            max_seqs,
            max_prefill_chunk: 64,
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
    let drain = Drain::new(admission.clone(), config);
    let state = Arc::new(AppState {
        model_id: common::MODEL_ID.into(),
        executor: "cpu",
        device: None,
        max_model_len: 1024,
        model,
        token: CallerTokens::new(common::TOKEN.into(), "GATEWAY_TOKEN").unwrap(),
        salts: SaltDeriver::new(),
        engine: engine.clone(),
        admission,
        preparing: Arc::new(tokio::sync::Semaphore::new(4)),
        checks: Arc::new(tokio::sync::Semaphore::new(1)),
        drain: drain.clone(),
        body_read_deadline: http::BODY_READ_DEADLINE,
        overloaded: Default::default(),
        failed: Default::default(),
        streams_failed: Default::default(),
    });
    Parts {
        telemetry: Source::new(&state),
        router: http::router(state.clone()),
        state,
        drain,
        engine,
        engine_stopped,
    }
}

/// A node served by [`eidola_server_engine::serve`], drained once `shutdown` is sent.
struct Node {
    base: String,
    client: reqwest::Client,
    drain: Arc<Drain>,
    engine: EngineHandle,
    telemetry: Source,
    _state: Arc<AppState>,
    shutdown: Option<tokio::sync::oneshot::Sender<()>>,
    served: tokio::task::JoinHandle<Result<(), BootError>>,
}

async fn node(config: DrainConfig, max_seqs: u32) -> Node {
    node_at(config, max_seqs, Pace::stepping()).await
}

/// [`node`], its executor at `pace`.
async fn node_at(config: DrainConfig, max_seqs: u32, pace: Pace) -> Node {
    let Parts {
        router,
        drain,
        engine,
        telemetry,
        engine_stopped,
        state,
    } = parts(config, max_seqs, pace);
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let base = format!("http://{}", listener.local_addr().unwrap());
    let (shutdown, signal) = tokio::sync::oneshot::channel::<()>();
    let served = tokio::spawn(eidola_server_engine::serve(
        listener,
        router,
        engine_stopped,
        drain.clone(),
        async move {
            let _ = signal.await;
        },
    ));
    Node {
        base,
        client: common::http_client(),
        drain,
        engine,
        telemetry,
        _state: state,
        shutdown: Some(shutdown),
        served,
    }
}

/// What `body` asks ([`common::asked`]), sent to the node at `base`, as the gateway sends it.
fn ask(client: &reqwest::Client, base: &str, body: &Value) -> reqwest::RequestBuilder {
    client
        .post(format!("{base}/v1/responses"))
        .bearer_auth(common::TOKEN)
        .header("x-eidola-weights-sha256", common::weights_hash())
        .json(&common::asked(body))
}

/// A probe's status and unpadded body.
async fn get(client: &reqwest::Client, base: &str, path: &str) -> (u16, String) {
    let r = client
        .get(format!("{base}{path}"))
        .bearer_auth(common::TOKEN)
        .send()
        .await
        .unwrap();
    let status = r.status().as_u16();
    (status, r.text().await.unwrap().trim_end().to_string())
}

impl Node {
    fn ask(&self, body: &Value) -> reqwest::RequestBuilder {
        ask(&self.client, &self.base, body)
    }

    async fn get(&self, path: &str) -> (u16, String) {
        get(&self.client, &self.base, path).await
    }

    fn begin_drain(&mut self) -> Instant {
        self.shutdown.take().unwrap().send(()).unwrap();
        Instant::now()
    }

    async fn draining(&self) {
        let start = Instant::now();
        while !self.drain.draining() {
            assert!(
                start.elapsed() < Duration::from_secs(5),
                "it began draining"
            );
            tokio::time::sleep(Duration::from_millis(1)).await;
        }
    }

    fn observed(&self, instrument: &str, labels: &[(&str, &str)]) -> Option<Observed> {
        self.telemetry
            .observe()
            .into_iter()
            .find(|o| {
                o.instrument == instrument
                    && labels.iter().all(|&(k, v)| {
                        o.attributes
                            .iter()
                            .any(|kv| kv.key.as_str() == k && kv.value.to_string() == v)
                    })
            })
            .map(|o| o.value)
    }
}

/// A whole stream's events and the answer they join to.
async fn read_stream(response: reqwest::Response) -> (Vec<String>, Value) {
    assert_eq!(response.status().as_u16(), 200);
    let wire = response.bytes().await.unwrap();
    let events = common::events_of(&wire);
    let answer = common::answer_of(&events);
    (events, answer)
}

/// `body`'s refusal: its status and `error.type`.
async fn refusal(response: reqwest::Response) -> (u16, String) {
    let status = response.status().as_u16();
    let v: Value = response.json().await.unwrap();
    (status, v["error"]["type"].as_str().unwrap().to_string())
}

/// **The streams a node took when told to stop finish whole**: their output, finish and
/// usage as they would have been, before the node stops serving, which it does once they
/// have and the withdrawal has run, long before the deadline.
#[tokio::test(flavor = "multi_thread")]
async fn streams_in_flight_finish_whole_within_the_deadline() {
    let config = DrainConfig {
        withdrawal: Duration::from_millis(300),
        deadline: Duration::from_secs(20),
        flush: Duration::from_secs(1),
    };
    let mut node = node(config, 4).await;
    let a = node.ask(&common::request("one", 40)).send().await.unwrap();
    let b = node.ask(&common::request("two", 40)).send().await.unwrap();
    let start = node.begin_drain();
    for response in [a, b] {
        let (events, done) = read_stream(response).await;
        assert_eq!(events.last().unwrap(), "[DONE]");
        assert_eq!(done["finish"], "length", "{done}");
        assert_eq!(done["usage"]["output_tokens"], 40, "{done}");
    }
    let served = tokio::time::timeout(Duration::from_secs(10), &mut node.served)
        .await
        .expect("serving ended")
        .unwrap();
    let took = start.elapsed();
    assert!(served.is_ok(), "{served:?}");
    assert!(took >= config.withdrawal, "it stopped after {took:?}");
    assert!(took < Duration::from_secs(8), "it waited {took:?}");
    assert_eq!(node.drain.streams_cut(), 0);
    let s = node.engine.stats();
    assert_eq!((s.finished, s.cancelled), (2, 0), "{s:?}");
}

/// **A draining node takes nothing new**: a chat request is refused `503 draining`, a
/// refusal made before admission that a gateway sends elsewhere, before its body is read
/// (one that is not even JSON draws the same refusal), and the engine never sees it.
/// The refusals and the drain are in the node's telemetry.
#[tokio::test(flavor = "multi_thread")]
async fn new_requests_during_the_drain_are_refused_before_admission() {
    let config = DrainConfig {
        withdrawal: Duration::from_secs(3),
        deadline: Duration::from_secs(3),
        flush: Duration::from_secs(1),
    };
    let mut node = node(config, 4).await;
    assert_eq!(
        node.observed("engine.node.draining", &[]),
        Some(Observed::Count(0))
    );
    node.begin_drain();
    node.draining().await;

    let (status, kind) = refusal(node.ask(&common::request("hi", 4)).send().await.unwrap()).await;
    assert_eq!((status, kind.as_str()), (503, "draining"));
    assert_eq!(
        refused_before_admission(status, &kind),
        Some(PreAdmission::Draining)
    );
    let unread = node
        .client
        .post(format!("{}/v1/responses", node.base))
        .bearer_auth(common::TOKEN)
        .header("x-eidola-weights-sha256", common::weights_hash())
        .header("content-type", "application/json")
        .body("this is not json")
        .send()
        .await
        .unwrap();
    assert_eq!(refusal(unread).await, (503, "draining".to_string()));
    assert_eq!(node.engine.stats().submitted, 0);

    assert_eq!(
        node.observed("engine.node.requests", &[("outcome", "draining")]),
        Some(Observed::Count(2))
    );
    assert_eq!(
        node.observed("engine.node.draining", &[]),
        Some(Observed::Count(1))
    );
    assert_eq!(
        node.observed("engine.node.admitted", &[]),
        Some(Observed::Count(0))
    );
}

/// **A draining node says so on its probes**: `/healthz` and `/health/ready` answer
/// `503 draining` (the gateway's probes withdraw it from placement), liveness stays `ok`,
/// and the info answer's `draining` is true.
#[tokio::test(flavor = "multi_thread")]
async fn the_probes_report_draining() {
    let config = DrainConfig {
        withdrawal: Duration::from_secs(3),
        deadline: Duration::from_secs(3),
        flush: Duration::from_secs(1),
    };
    let mut node = node(config, 4).await;
    let serving = "ok; weights-storage=dev-writable";
    assert_eq!(node.get("/healthz").await, (200, serving.into()));
    assert_eq!(node.get("/health/ready").await, (200, "ok".into()));
    let (_, info) = node.get("/v1/engine/info").await;
    assert_eq!(
        serde_json::from_str::<Value>(&info).unwrap()["draining"],
        false
    );

    node.begin_drain();
    node.draining().await;
    assert_eq!(node.get("/healthz").await, (503, "draining".into()));
    assert_eq!(node.get("/health/ready").await, (503, "draining".into()));
    assert_eq!(node.get("/health/live").await, (200, "ok".into()));
    let (status, info) = node.get("/v1/engine/info").await;
    assert_eq!(status, 200);
    assert_eq!(
        serde_json::from_str::<Value>(&info).unwrap()["draining"],
        true
    );
}

/// **What outlasts the deadline ends with its usage**: an open stream ends at its next
/// tick as a `length` ending, its final usage the completion tokens it gave out, then
/// `[DONE]`, and is cancelled in the engine; a request that declares a cached prefix and
/// still waits for the engine's admission (its response not opened, nothing of it
/// computed) is refused `503 draining`, for another node to run. Then serving stops.
#[tokio::test(flavor = "multi_thread")]
async fn the_deadline_ends_what_is_left_with_its_usage() {
    let config = DrainConfig {
        withdrawal: Duration::from_millis(200),
        deadline: Duration::from_secs(1),
        flush: Duration::from_secs(2),
    };
    // One seat: the declared request waits behind the long one.
    let mut node = node(config, 1).await;
    let long = node
        .ask(&common::request("go on", 900))
        .send()
        .await
        .unwrap();
    let start = Instant::now();
    while node.engine.stats().generated_tokens < 3 {
        assert!(
            start.elapsed() < Duration::from_secs(20),
            "it never decoded"
        );
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    let mut declared = common::request(&"story ".repeat(300), 8);
    declared["cache_key"] = {
        use base64::Engine as _;
        base64::engine::general_purpose::URL_SAFE_NO_PAD.encode([7u8; 32])
    }
    .into();
    declared["cached_prefix"] = CachedPrefix {
        cached_tokens: 16,
        new_tokens: 1000,
    }
    .to_value();
    let waiting = tokio::spawn(node.ask(&declared).send());
    while node.engine.stats().waiting < 1 {
        assert!(start.elapsed() < Duration::from_secs(20), "it never queued");
        tokio::time::sleep(Duration::from_millis(5)).await;
    }

    let start = node.begin_drain();
    let (events, done) = read_stream(long).await;
    assert_eq!(events.last().unwrap(), "[DONE]");
    assert_eq!(done["finish"], "length", "{done}");
    let generated = done["usage"]["output_tokens"].as_u64().unwrap();
    assert!(generated > 0 && generated < 900, "{done}");
    // The final usage is the count of the last running usage, past which nothing was
    // given out.
    let running: Vec<u64> = events
        .iter()
        .filter_map(|e| serde_json::from_str::<Value>(e).ok())
        .filter(|e| e["type"] != "response.done")
        .filter_map(|e| e["output_tokens"].as_u64())
        .collect();
    assert_eq!(running.last().copied(), Some(generated));
    assert!(start.elapsed() >= config.deadline);

    let (status, kind) = refusal(waiting.await.unwrap().unwrap()).await;
    assert_eq!((status, kind.as_str()), (503, "draining"));
    assert_eq!(
        node.observed("engine.node.requests", &[("outcome", "drain_cut")]),
        Some(Observed::Count(1))
    );

    let served = tokio::time::timeout(Duration::from_secs(10), &mut node.served)
        .await
        .expect("serving ended")
        .unwrap();
    assert!(served.is_ok(), "{served:?}");
    assert!(start.elapsed() < config.deadline + config.flush + Duration::from_secs(1));
    assert_eq!(node.drain.streams_cut(), 1);
    let start = Instant::now();
    while node.engine.stats().in_engine != 0 {
        assert!(
            start.elapsed() < Duration::from_secs(5),
            "the engine let go"
        );
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    let s = node.engine.stats();
    assert_eq!((s.finished, s.cancelled), (0, 2), "{s:?}");
}

/// **A draining stream holds no more than it can still deliver**: an engine faster than
/// the stream cadence fills a stream's queue, and the drain leaves less time than the
/// whole answer would take to write; the stream ends early enough that its ending, its
/// usage and `[DONE]` arrive before serving stops. (Here the connection outlives
/// serving, which in the node it does not, so the test times the ending itself.)
///
/// The engine is held until the drain has begun, and every token is the vocabulary's
/// longest text, so the answer never fits in the time left, however fast either side is.
#[tokio::test(flavor = "multi_thread")]
async fn a_draining_stream_ends_in_time_to_deliver_its_ending() {
    let config = DrainConfig {
        withdrawal: Duration::ZERO,
        deadline: Duration::from_millis(400),
        flush: Duration::from_millis(200),
    };
    let model = common::loaded();
    let tokenizer = model.tokenizer();
    let text = |id: u32| {
        let bytes = tokenizer
            .token_bytes(id)
            .filter(|_| !tokenizer.is_added(id));
        bytes.and_then(|bytes| std::str::from_utf8(bytes).ok())
    };
    let (len, longest) = (0..tokenizer.vocab_size() as u32)
        .filter_map(|id| Some((text(id)?.len(), id)))
        .max()
        .unwrap();
    let now = tokio::time::Instant::now();
    let most = drain::deliverable(now, now + config.deadline + config.flush);
    assert!(900 * len > most, "{len}-byte tokens, {most} bytes");
    let pace = Pace {
        says: Some(longest),
        ..Pace::default()
    };
    let held = pace.held.clone();
    held.store(true, Ordering::Release);
    let mut node = node_at(config, 4, pace).await;
    let long = node
        .ask(&common::request("go on", 900))
        .send()
        .await
        .unwrap();
    let start = Instant::now();
    node.begin_drain();
    node.draining().await;
    held.store(false, Ordering::Release);
    let (events, done) = read_stream(long).await;
    let took = start.elapsed();
    assert!(took < config.deadline + config.flush, "{took:?}");
    assert_eq!(events.last().unwrap(), "[DONE]");
    assert_eq!(done["finish"], "length", "{done}");
    let generated = done["usage"]["output_tokens"].as_u64().unwrap();
    assert!(generated < 900, "it was ended short: {done}");
    assert_eq!(node.drain.streams_cut(), 1);
    let served = tokio::time::timeout(Duration::from_secs(10), &mut node.served)
        .await
        .expect("serving ended")
        .unwrap();
    assert!(served.is_ok(), "{served:?}");
}

/// **A cut short of the context window is no window ending**: a request whose limit
/// is the window's room, ended early by the drain, is continuable as any other
/// `length` ending would be; ended at its limit, it is not.
#[test]
fn a_drain_cut_is_continuable_short_of_the_window() {
    let verdict = |cut_short: bool| {
        let model = common::loaded();
        let output = eidola_engine_chat::OutputConfig::new(None, None);
        let mut decoder =
            Decoder::new(model.clone(), output, Vec::new(), "c".into()).window_bound(true);
        let tokens: Vec<u32> = ["<think>", "weighed", "</think>", "The sky"]
            .iter()
            .flat_map(|piece| model.tokenizer().encode(piece).unwrap())
            .collect();
        decoder.push(&tokens, None).unwrap();
        if cut_short {
            decoder.cut_short();
        }
        let step = decoder.push(&[], Some(EngineFinish::Length)).unwrap();
        step.continuable
    };
    assert_eq!(verdict(true), Some(true));
    assert_eq!(verdict(false), Some(false));
}

const CHILD_ENV: &str = "EIDOLA_ENGINE_DRAIN_TEST_CHILD";

/// The child half of the test below (a no-op unless run as that child): a node run as
/// `main` runs it, stopped by `SIGTERM`.
#[test]
fn child_node_stopped_by_sigterm() {
    if std::env::var_os(CHILD_ENV).is_none() {
        return;
    }
    let config = DrainConfig {
        withdrawal: Duration::from_millis(500),
        deadline: Duration::from_secs(6),
        flush: Duration::from_secs(1),
    };
    let Parts {
        router,
        drain,
        engine,
        engine_stopped,
        state,
        ..
    } = parts(config, 4, Pace::stepping());
    // Only the router may keep the engine running, so it stops once serving ends.
    let cleared = engine.cleared();
    drop((engine, state));
    let result = eidola_server_engine::run(
        "127.0.0.1:0".parse().unwrap(),
        router,
        engine_stopped,
        cleared,
        drain,
        eidola_server_engine::os_shutdown_signal(),
        |addr| {
            use std::io::Write;
            println!("LISTENING {addr}");
            std::io::stdout().flush().unwrap();
        },
    );
    std::process::exit(if result.is_ok() { 0 } else { 3 });
}

/// **`SIGTERM` drains the node**: a stream open when the signal arrives finishes whole,
/// a request sent after it is refused `503 draining`, and the process exits cleanly.
#[tokio::test(flavor = "multi_thread")]
async fn sigterm_drains_the_node() {
    use std::io::BufRead;
    use std::process::{Command, Stdio};
    let _ = common::loaded();
    let mut child = Command::new(std::env::current_exe().unwrap())
        .args([
            "--exact",
            "child_node_stopped_by_sigterm",
            "--nocapture",
            "--test-threads=1",
        ])
        .env(CHILD_ENV, "1")
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .unwrap();
    let stdout = child.stdout.take().unwrap();
    let addr = tokio::task::spawn_blocking(move || {
        let mut lines = std::io::BufReader::new(stdout).lines();
        loop {
            let line = lines
                .next()
                .expect("the child printed its address")
                .unwrap();
            if let Some((_, a)) = line.split_once("LISTENING ") {
                break a.trim().to_string();
            }
        }
    })
    .await
    .unwrap();
    let base = format!("http://{addr}");
    let client = common::http_client();
    let open = ask(&client, &base, &common::request("hi", 40))
        .send()
        .await
        .unwrap();
    // SAFETY: `kill` with a child's pid and a signal number has no memory effects.
    assert_eq!(
        unsafe { libc::kill(child.id() as libc::pid_t, libc::SIGTERM) },
        0
    );
    // A fresh connection: the open stream holds the other.
    let late = common::http_client();
    let start = Instant::now();
    let (status, kind) = loop {
        let r = ask(&late, &base, &common::request("late", 4))
            .send()
            .await
            .unwrap();
        if r.status().as_u16() != 200 {
            break refusal(r).await;
        }
        // Sent before the signal was handled: taken, and finished.
        let _ = r.bytes().await;
        assert!(start.elapsed() < Duration::from_secs(5), "never refused");
    };
    assert_eq!((status, kind.as_str()), (503, "draining"));

    let (events, done) = read_stream(open).await;
    assert_eq!(events.last().unwrap(), "[DONE]");
    assert_eq!(done["finish"], "length", "{done}");
    assert_eq!(done["usage"]["output_tokens"], 40, "{done}");

    let status = loop {
        if let Some(status) = child.try_wait().unwrap() {
            break status;
        }
        if start.elapsed() > Duration::from_secs(15) {
            child.kill().unwrap();
            panic!("the node kept running after its drain");
        }
        tokio::time::sleep(Duration::from_millis(20)).await;
    };
    assert_eq!(status.code(), Some(0), "a clean exit");
}
