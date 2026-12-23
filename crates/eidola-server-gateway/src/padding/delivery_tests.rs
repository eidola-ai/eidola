//! When a realistic answer's text reaches its client through the padded
//! stream, and how many bytes each event of it takes, with chunks merged
//! ([`EventSender::send_chunk`]) and sent one event each
//! ([`EventSender::send`]): merging changes what the client reads and how
//! soon, never a frame's size or time.

use std::time::Duration;

use futures_util::StreamExt;
use proptest::prelude::*;
use tokio::time::Instant;

use super::*;
use crate::types::{ChatCompletionChunk, ChunkChoice, ChunkDelta, FinishReason, Role, Usage};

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
    Chunk(ChatCompletionChunk),
    Event(StreamEvent),
}

struct Scheduled {
    at: Duration,
    item: Outgoing,
    /// The answer text this item carries.
    text: usize,
}

fn chunk(delta: ChunkDelta, finish: Option<FinishReason>) -> ChatCompletionChunk {
    ChatCompletionChunk {
        id: "chatcmpl-0123456789abcdef01234567".to_string(),
        object: "chat.completion.chunk".to_string(),
        created: 1_766_300_000,
        model: ECHO.to_string(),
        choices: vec![ChunkChoice {
            index: 0,
            delta,
            finish_reason: finish,
            continuable: None,
        }],
        usage: None,
    }
}

fn empty_delta() -> ChunkDelta {
    ChunkDelta {
        role: None,
        content: None,
        reasoning_content: None,
        reasoning: None,
        tool_calls: None,
    }
}

/// The text a chunk gives out: reasoning, content and tool calls.
fn text_of(chunk: &ChatCompletionChunk) -> usize {
    chunk
        .choices
        .iter()
        .map(|c| {
            let d = &c.delta;
            d.content.as_ref().map_or(0, String::len)
                + d.reasoning_content.as_ref().map_or(0, String::len)
                + d.reasoning.as_ref().map_or(0, String::len)
                + d.tool_calls.as_ref().map_or(0, |calls| {
                    calls
                        .iter()
                        .map(|c| {
                            c["function"]["name"].as_str().map_or(0, str::len)
                                + c["function"]["arguments"].as_str().map_or(0, str::len)
                        })
                        .sum()
                })
        })
        .sum()
}

/// A reasoning model's answer as the gateway relays it: the role chunk at
/// once, `reasoning` tokens then `content` tokens at `rate` a second after a
/// prefill of `prefill`, then `calls` tool calls (each given out whole once
/// its tokens are decoded), the finish chunk, usage, the metadata event and
/// `[DONE]`.
fn answer(
    prefill: Duration,
    rate: f64,
    reasoning: usize,
    content: usize,
    calls: usize,
) -> Vec<Scheduled> {
    let step = Duration::from_secs_f64(1.0 / rate);
    let mut out = Vec::new();
    let mut role = empty_delta();
    role.role = Some(Role::Assistant);
    role.content = Some(String::new());
    out.push(Scheduled {
        at: Duration::ZERO,
        item: Outgoing::Chunk(chunk(role, None)),
        text: 0,
    });
    let mut at = prefill;
    for t in tokens(reasoning) {
        let mut d = empty_delta();
        d.reasoning_content = Some(t);
        let c = chunk(d, None);
        out.push(Scheduled {
            at,
            text: text_of(&c),
            item: Outgoing::Chunk(c),
        });
        at += step;
    }
    for t in tokens(content) {
        let mut d = empty_delta();
        d.content = Some(t);
        let c = chunk(d, None);
        out.push(Scheduled {
            at,
            text: text_of(&c),
            item: Outgoing::Chunk(c),
        });
        at += step;
    }
    for index in 0..calls {
        let arguments = serde_json::json!({
            "path": format!("src/module_{index}.rs"),
            "query": tokens(30).concat(),
        })
        .to_string();
        // The call's tokens are decoded before it is given out.
        at += step * u32::try_from(arguments.len() / 4).unwrap();
        let mut d = empty_delta();
        d.tool_calls = Some(vec![serde_json::json!({
            "index": index,
            "id": format!("call_0123456789abcdef{index}"),
            "type": "function",
            "function": {"name": "search_files", "arguments": arguments},
        })]);
        let c = chunk(d, None);
        out.push(Scheduled {
            at,
            text: text_of(&c),
            item: Outgoing::Chunk(c),
        });
    }
    let finish = if calls > 0 {
        FinishReason::ToolCalls
    } else {
        FinishReason::Stop
    };
    out.push(Scheduled {
        at,
        item: Outgoing::Chunk(chunk(empty_delta(), Some(finish))),
        text: 0,
    });
    let mut usage = chunk(empty_delta(), None);
    usage.choices.clear();
    usage.usage = Some(Usage {
        prompt_tokens: 12_000,
        completion_tokens: 1_000,
        total_tokens: 13_000,
        completion_tokens_details: None,
    });
    out.push(Scheduled {
        at,
        item: Outgoing::Chunk(usage),
        text: 0,
    });
    let metadata = serde_json::json!({
        "object": "eidola.chat.completion.metadata",
        "id": "chatcmpl-0123456789abcdef01234567",
        "privacy": {"auth_method": "anonymous_credential", "tee": true, "provider": "eidola"},
        "verification": {},
        "refunds": [{"refund": "r".repeat(600), "issuer_key_id": "00ff"}],
    });
    out.push(Scheduled {
        at,
        item: Outgoing::Event(StreamEvent::Json(metadata.to_string())),
        text: 0,
    });
    out.push(Scheduled {
        at,
        item: Outgoing::Event(StreamEvent::Done),
        text: 0,
    });
    out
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
    /// The chunks the client dispatched, as JSON.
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
/// chunks merged when `merge`. Checks every frame's size and time.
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
                Outgoing::Chunk(c) if merge => tx.send_chunk(c).await.unwrap(),
                Outgoing::Chunk(c) => tx
                    .send(StreamEvent::Json(serde_json::to_string(&c).unwrap()))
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
                    if value["object"] != "chat.completion.chunk" {
                        others.push(StreamEvent::Json(data.trim_end().to_string()));
                    } else {
                        let c: ChatCompletionChunk = serde_json::from_value(value.clone()).unwrap();
                        let text = text_of(&c);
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

/// The numbers behind the frame rate's cost to delivery, sent one event a
/// chunk and merged (run with `--ignored --nocapture`).
#[tokio::test(start_paused = true)]
#[ignore = "a measurement, not a check"]
async fn measure_delivery() {
    for (label, schedule) in scenarios() {
        let plain = deliver(schedule, Cadence::CLIENT_FACING, false).await;
        println!("{}", plain.report(&format!("{label}, one event a chunk")));
        let (_, schedule) = scenarios().into_iter().find(|(l, _)| *l == label).unwrap();
        let merged = deliver(schedule, Cadence::CLIENT_FACING, true).await;
        println!("{}", merged.report(&format!("{label}, merged")));
    }
}

/// On every scenario, merging leaves each frame's size and time as they
/// were, the client assembles the same message and the same other events,
/// and the stream runs no longer. A stream that never queues runs exactly as
/// long; one that queues a megabyte drains several times sooner.
#[tokio::test(start_paused = true)]
async fn merging_keeps_the_frames_and_the_message_and_drains_a_backlog_sooner() {
    use crate::coalesce::tests::assemble;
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

/// A chunk queued behind a backlog is held until a frame reaches it, taking
/// in the text that arrives meanwhile: answer text decoded at 150 tokens a
/// second behind a 40 KiB tool call reaches the client in a few chunks, not
/// one per frame.
#[tokio::test(start_paused = true)]
async fn a_chunk_behind_a_backlog_takes_in_what_arrives_until_a_frame_reaches_it() {
    let mut call = empty_delta();
    call.tool_calls = Some(vec![serde_json::json!({
        "index": 0, "id": "call_0", "type": "function",
        "function": {"name": "write_file", "arguments": "x".repeat(40 * 1024)},
    })]);
    let call = chunk(call, None);
    let mut schedule = vec![Scheduled {
        at: Duration::ZERO,
        text: text_of(&call),
        item: Outgoing::Chunk(call),
    }];
    let step = Duration::from_secs_f64(1.0 / 150.0);
    let mut at = Duration::ZERO;
    for t in tokens(150) {
        at += step;
        let mut d = empty_delta();
        d.content = Some(t);
        let c = chunk(d, None);
        schedule.push(Scheduled {
            at,
            text: text_of(&c),
            item: Outgoing::Chunk(c),
        });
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

/// What `pieces` arriving `gaps` apart (in milliseconds) send, then the
/// metadata event and `[DONE]`.
fn arriving(pieces: &[crate::coalesce::tests::Piece], gaps: &[u64]) -> Vec<Scheduled> {
    let mut at = Duration::ZERO;
    let mut out: Vec<Scheduled> = pieces
        .iter()
        .zip(gaps.iter().cycle())
        .map(|(piece, gap)| {
            at += Duration::from_millis(*gap);
            let c = piece.chunk();
            Scheduled {
                at,
                text: text_of(&c),
                item: Outgoing::Chunk(c),
            }
        })
        .collect();
    for item in [
        Outgoing::Event(StreamEvent::Json(
            r#"{"object":"eidola.chat.completion.metadata"}"#.into(),
        )),
        Outgoing::Event(StreamEvent::Done),
    ] {
        out.push(Scheduled { at, item, text: 0 });
    }
    out
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(300))]

    /// Any stream, arriving at any pace, framed at any size: merged, every
    /// frame has the size and time it has unmerged, there are no more of
    /// them, the client assembles the same message, and every other event
    /// arrives in the same order.
    #[test]
    fn a_merged_stream_frames_the_same_and_assembles_the_same(
        pieces in proptest::collection::vec(crate::coalesce::tests::piece(), 0..60),
        gaps in proptest::collection::vec(prop_oneof![Just(0u64), 0u64..120], 1..8),
        frame_bytes in prop_oneof![Just(FRAME_BYTES), 64usize..1200],
        max_backlog_bytes in prop_oneof![Just(MAX_BACKLOG_BYTES), 256usize..4096],
    ) {
        use crate::coalesce::tests::assemble;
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
                deliver(arriving(&pieces, &gaps), cadence, false).await,
                deliver(arriving(&pieces, &gaps), cadence, true).await,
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
