//! When a realistic answer's text reaches its client through the padded
//! stream, and how many bytes each event of it takes, with events merged
//! ([`EventSender::send_chunk`]) and sent one event each
//! ([`EventSender::send`]): merging changes what the client reads and how
//! soon, never a frame's size or time.

use std::time::Duration;

use futures_util::StreamExt;
use proptest::prelude::*;
use tokio::time::Instant;

use super::*;
use crate::coalesce::tests::{assemble, delta, done};
use eidola_common::items::events::Event;

/// What a response's `model` echoes: a pinned reference, as shipped clients
/// send it.
const ECHO: &str =
    "qwen3.8-27b@sha256:0d1c2b3a4f5e6d7c8b9a0f1e2d3c4b5a6f7e8d9c0b1a2f3e4d5c6b7a8f9e0d1c";

const WORDS: &str = "The request is priced up front from what it contains, and the \
    engine streams its answer back one step at a time. Each step decodes a token, \
    which the parser splits into reasoning, visible content or a structured tool \
    call before the gateway relays it, unchanged, inside fixed frames that leave \
    nothing about individual tokens observable to anyone watching ciphertext.";

/// About four bytes a token, as English text tokenizes.
fn tokens(n: usize) -> Vec<String> {
    let mut out = Vec::with_capacity(n);
    for word in WORDS.split_whitespace().cycle() {
        if out.len() == n {
            break;
        }
        let word = format!(" {word}");
        if word.len() > 7 {
            let (a, b) = word.split_at(word.len() / 2);
            out.push(a.to_string());
            if out.len() < n {
                out.push(b.to_string());
            }
        } else {
            out.push(word);
        }
    }
    out
}

/// What the handler sends, and when it arrived from the engine.
#[derive(Clone)]
enum Outgoing {
    Chunk(Event),
    Event(StreamEvent),
}

struct Scheduled {
    at: Duration,
    item: Outgoing,
    /// The answer text this item carries.
    text: usize,
}

/// An event of the answer, arriving at `at`.
fn arrives(at: Duration, event: Event) -> Scheduled {
    Scheduled {
        at,
        text: match &event {
            Event::ItemDelta { delta, .. } => delta.len(),
            _ => 0,
        },
        item: Outgoing::Chunk(event),
    }
}

fn started(index: u32, item: serde_json::Value) -> Event {
    Event::ItemStarted {
        index,
        item: serde_json::from_value(item).unwrap(),
    }
}

fn item_done(index: u32) -> Event {
    Event::ItemDone { index, phase: None }
}

/// A reasoning model's answer as the gateway relays it: `response.created` at
/// once, `reasoning` tokens then `content` tokens at `rate` a second after a
/// prefill of `prefill`, then `calls` function calls (each given out whole
/// once its tokens are decoded), `response.done`, the refund and `[DONE]`.
fn answer(
    prefill: Duration,
    rate: f64,
    reasoning: usize,
    content: usize,
    calls: usize,
) -> Vec<Scheduled> {
    let step = Duration::from_secs_f64(1.0 / rate);
    let created = Event::Created {
        id: "resp_0123456789abcdef01234567".to_string(),
        model: ECHO.to_string(),
        input_tokens: 12_000,
        cached_tokens: 0,
    };
    let mut out = vec![arrives(Duration::ZERO, created)];
    let mut at = prefill;
    for (index, (kind, count)) in [("reasoning", reasoning), ("message", content)]
        .into_iter()
        .enumerate()
    {
        let index = u32::try_from(index).unwrap();
        out.push(arrives(
            at,
            started(index, serde_json::json!({"type": kind})),
        ));
        for t in tokens(count) {
            out.push(arrives(at, delta(index, &t)));
            at += step;
        }
        out.push(arrives(at, item_done(index)));
    }
    for index in 2..2 + u32::try_from(calls).unwrap() {
        let arguments = serde_json::json!({
            "path": format!("src/module_{index}.rs"),
            "query": tokens(30).concat(),
        })
        .to_string();
        // The call's tokens are decoded before it is given out.
        at += step * u32::try_from(arguments.len() / 4).unwrap();
        let call = serde_json::json!({
            "type": "function_call",
            "call_id": format!("call_0123456789abcdef{index}"),
            "name": "search_files",
        });
        out.push(arrives(at, started(index, call)));
        out.push(arrives(at, delta(index, &arguments)));
        out.push(arrives(at, item_done(index)));
    }
    out.push(arrives(at, done()));
    out.extend(refund(at));
    out
}

/// What the gateway ends a stream with.
fn refund(at: Duration) -> [Scheduled; 2] {
    let refund = serde_json::json!({
        "type": "response.refund",
        "refunds": [{"refund": "r".repeat(600), "issuer_key_id": "00ff"}],
    });
    [StreamEvent::Json(refund.to_string()), StreamEvent::Done].map(|event| Scheduled {
        at,
        item: Outgoing::Event(event),
        text: 0,
    })
}

/// How a stream reached its client.
struct Delivery {
    frames: usize,
    /// Events the client dispatched that give out text, and their bytes on
    /// the wire.
    text_events: usize,
    text_event_bytes: usize,
    text_bytes: usize,
    /// From the first text's arrival at the gateway to its dispatch.
    first_text: Duration,
    /// From the last text's arrival to `[DONE]`'s dispatch.
    last_text_to_done: Duration,
    mean_text_delay: Duration,
    max_text_delay: Duration,
    /// When each text item completed, after it arrived.
    delays: Vec<Duration>,
    /// The answer's events the client dispatched, as JSON.
    chunks: Vec<serde_json::Value>,
    /// Every other event, in order.
    others: Vec<StreamEvent>,
}

impl Delivery {
    fn report(&self, label: &str) -> String {
        format!(
            "{label}: {frames} frames; {events} text events, {per:.0} B/event, \
             {overhead:.1}% envelope; first text {first} ms; last text to [DONE] {last} ms; \
             text delay mean {mean} ms, max {max} ms",
            frames = self.frames,
            events = self.text_events,
            per = self.text_event_bytes as f64 / self.text_events.max(1) as f64,
            overhead = 100.0 * (self.text_event_bytes - self.text_bytes) as f64
                / self.text_event_bytes.max(1) as f64,
            first = self.first_text.as_millis(),
            last = self.last_text_to_done.as_millis(),
            mean = self.mean_text_delay.as_millis(),
            max = self.max_text_delay.as_millis(),
        )
    }
}

/// Run `schedule` through a channel at `cadence` on a paused clock, its
/// events merged when `merge`. Checks every frame's size and time.
async fn deliver(schedule: Vec<Scheduled>, cadence: Cadence, merge: bool) -> Delivery {
    let frame_bytes = cadence.frames.frame_bytes();
    let tick = cadence.frames.tick();
    let (tx, mut stream) = channel(cadence);
    let start = Instant::now();
    // Each text item's arrival and the answer text through it.
    let mut arrivals = Vec::new();
    let mut through = 0;
    for s in &schedule {
        if s.text > 0 {
            through += s.text;
            arrivals.push((s.at, through));
        }
    }
    let producer = tokio::spawn(async move {
        for s in schedule {
            tokio::time::sleep_until(start + s.at).await;
            match s.item {
                Outgoing::Chunk(event) if merge => {
                    let chunk = Chunk { event, count: None };
                    tx.send_chunk(chunk).await.unwrap();
                }
                Outgoing::Chunk(event) => tx
                    .send(StreamEvent::Json(serde_json::to_string(&event).unwrap()))
                    .await
                    .unwrap(),
                Outgoing::Event(e) => tx.send(e).await.unwrap(),
            }
        }
    });

    let mut reader = eidola_common::stream_shape::StreamReader::new();
    let mut frames = 0usize;
    let mut delivered = Vec::new();
    let mut text_events = 0;
    let mut text_event_bytes = 0;
    let mut text_bytes = 0;
    let mut chunks = Vec::new();
    let mut others = Vec::new();
    let mut done_at = None;
    while let Some(Ok(frame)) = stream.next().await {
        let now = start.elapsed();
        assert_eq!(frame.len(), frame_bytes);
        assert_eq!(
            now,
            tick * u32::try_from(frames).unwrap(),
            "frames go out on the tick"
        );
        frames += 1;
        reader.push(&frame);
        while let Some(event) = reader.next_event().unwrap() {
            match event {
                StreamEvent::Json(data) => {
                    let value: serde_json::Value = serde_json::from_str(&data).unwrap();
                    if value["type"] == "response.refund" {
                        others.push(StreamEvent::Json(data.trim_end().to_string()));
                    } else {
                        let text = value["delta"].as_str().map_or(0, str::len);
                        if text > 0 {
                            text_events += 1;
                            text_event_bytes += StreamEvent::Json(data.trim_end().to_string())
                                .encode()
                                .len();
                            text_bytes += text;
                            delivered.push((now, text_bytes));
                        }
                        chunks.push(value);
                    }
                }
                StreamEvent::Done => {
                    done_at = Some(now);
                    others.push(StreamEvent::Done);
                }
                StreamEvent::Error(_) => unreachable!(),
            }
        }
    }
    producer.await.unwrap();
    let done_at = done_at.expect("[DONE] dispatched");
    let mut delays = Vec::with_capacity(arrivals.len());
    for &(at, through) in &arrivals {
        let (when, _) = delivered
            .iter()
            .find(|(_, total)| *total >= through)
            .expect("every text dispatched");
        delays.push(*when - at);
    }
    Delivery {
        frames,
        text_events,
        text_event_bytes,
        text_bytes,
        first_text: delays.first().copied().unwrap_or_default(),
        last_text_to_done: done_at - arrivals.last().map_or(done_at, |a| a.0),
        mean_text_delay: delays.iter().sum::<Duration>()
            / u32::try_from(delays.len().max(1)).unwrap(),
        max_text_delay: delays.iter().max().copied().unwrap_or_default(),
        delays,
        chunks,
        others,
    }
}

/// The scenarios measured: steady decoding at a large model's rate and a
/// fast one's, and a burst that queues about a megabyte of events.
fn scenarios() -> Vec<(&'static str, Vec<Scheduled>)> {
    vec![
        (
            "steady 40 tok/s",
            answer(Duration::from_millis(400), 40.0, 400, 300, 2),
        ),
        (
            "steady 150 tok/s",
            answer(Duration::from_millis(400), 150.0, 600, 400, 2),
        ),
        (
            "burst 4000 tokens",
            answer(Duration::from_millis(400), 1e6, 2000, 2000, 2),
        ),
    ]
}

/// The numbers behind the frame rate's cost to delivery, sent one by one
/// and merged (run with `--ignored --nocapture`).
#[tokio::test(start_paused = true)]
#[ignore = "a measurement, not a check"]
async fn measure_delivery() {
    for (label, schedule) in scenarios() {
        let plain = deliver(schedule, Cadence::CLIENT_FACING, false).await;
        println!("{}", plain.report(&format!("{label}, one by one")));
        let (_, schedule) = scenarios().into_iter().find(|(l, _)| *l == label).unwrap();
        let merged = deliver(schedule, Cadence::CLIENT_FACING, true).await;
        println!("{}", merged.report(&format!("{label}, merged")));
    }
}

/// On every scenario, merging leaves each frame's size and time as they
/// were, the client assembles the same answer and the same refund,
/// and the stream runs no longer. A stream that never queues runs exactly as
/// long; one that queues a megabyte drains several times sooner.
#[tokio::test(start_paused = true)]
async fn merging_keeps_the_frames_and_the_message_and_drains_a_backlog_sooner() {
    let mut runs = Vec::new();
    for ((label, a), (_, b)) in scenarios().into_iter().zip(scenarios()) {
        let plain = deliver(a, Cadence::CLIENT_FACING, false).await;
        let merged = deliver(b, Cadence::CLIENT_FACING, true).await;
        assert_eq!(assemble(&merged.chunks), assemble(&plain.chunks), "{label}");
        assert_eq!(merged.others, plain.others, "{label}");
        assert_eq!(merged.text_bytes, plain.text_bytes, "{label}");
        assert!(merged.frames <= plain.frames, "{label}");
        for (m, p) in merged.delays.iter().zip(&plain.delays) {
            assert!(m <= p, "{label}: text completed later merged");
        }
        runs.push((label, plain, merged));
    }
    let [(_, steady_plain, steady), _, (_, burst_plain, burst)] = runs.as_slice() else {
        unreachable!()
    };
    assert_eq!(steady.frames, steady_plain.frames);
    assert!(steady.text_events < steady_plain.text_events);
    assert!(burst.last_text_to_done * 5 < burst_plain.last_text_to_done);
    assert!(burst.mean_text_delay * 5 < burst_plain.mean_text_delay);
}

/// An event queued behind a backlog is held until a frame reaches it, taking
/// in the text that arrives meanwhile: answer text decoded at 150 tokens a
/// second behind a 40 KiB function call reaches the client in a few events,
/// not one per frame.
#[tokio::test(start_paused = true)]
async fn a_chunk_behind_a_backlog_takes_in_what_arrives_until_a_frame_reaches_it() {
    let mut schedule = vec![arrives(Duration::ZERO, delta(0, &"x".repeat(40 * 1024)))];
    let step = Duration::from_secs_f64(1.0 / 150.0);
    let mut at = Duration::ZERO;
    for t in tokens(150) {
        at += step;
        schedule.push(arrives(at, delta(1, &t)));
    }
    schedule.push(Scheduled {
        at,
        item: Outgoing::Event(StreamEvent::Done),
        text: 0,
    });
    let merged = deliver(schedule, Cadence::CLIENT_FACING, true).await;
    // The call, then the answer text: 150 tokens arrive over the 20 frames
    // the call takes.
    assert!(merged.text_events <= 3, "{}", merged.text_events);
}

/// What `events` arriving `gaps` apart (in milliseconds) send, then the
/// refund and `[DONE]`.
fn arriving(events: &[Event], gaps: &[u64]) -> Vec<Scheduled> {
    let mut at = Duration::ZERO;
    let mut out: Vec<Scheduled> = events
        .iter()
        .zip(gaps.iter().cycle())
        .map(|(event, gap)| {
            at += Duration::from_millis(*gap);
            arrives(at, event.clone())
        })
        .collect();
    out.extend(refund(at));
    out
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(300))]

    /// Any stream, arriving at any pace, framed at any size: merged, every
    /// frame has the size and time it has unmerged, there are no more of
    /// them, the client assembles the same answer, and the refund and `[DONE]`
    /// follow it.
    #[test]
    fn a_merged_stream_frames_the_same_and_assembles_the_same(
        events in proptest::collection::vec(crate::coalesce::tests::event(), 0..60),
        gaps in proptest::collection::vec(prop_oneof![Just(0u64), 0u64..120], 1..8),
        frame_bytes in prop_oneof![Just(FRAME_BYTES), 64usize..1200],
        max_backlog_bytes in prop_oneof![Just(MAX_BACKLOG_BYTES), 256usize..4096],
    ) {
        let cadence = Cadence {
            frames: eidola_common::stream_shape::Cadence::new(frame_bytes, TICK),
            max_backlog_bytes,
        };
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_time()
            .start_paused(true)
            .build()
            .unwrap();
        let (plain, merged) = runtime.block_on(async {
            (
                deliver(arriving(&events, &gaps), cadence, false).await,
                deliver(arriving(&events, &gaps), cadence, true).await,
            )
        });
        prop_assert_eq!(assemble(&merged.chunks), assemble(&plain.chunks));
        prop_assert_eq!(&merged.others, &plain.others);
        prop_assert!(merged.frames <= plain.frames);
        prop_assert!(merged.chunks.len() <= plain.chunks.len());
        for (m, p) in merged.delays.iter().zip(&plain.delays) {
            prop_assert!(m <= p, "text completed later merged: {m:?} > {p:?}");
        }
    }
}
