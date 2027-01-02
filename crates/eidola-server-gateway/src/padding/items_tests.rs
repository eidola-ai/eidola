//! An answer's events through the padded stream: framed alike whatever they
//! hold, and a long `replay` at its end no faster or
//! slower than the rest.

use std::time::Duration;

use eidola_common::items::TokenLengths;
use eidola_common::items::events::{Event, Replay, StartedItem, Status, Usage};
use eidola_common::stream_shape::{StreamEvent, StreamReader};
use futures_util::StreamExt;
use proptest::prelude::*;
use tokio::time::Instant;

use super::*;

fn chunk(event: Event) -> Chunk {
    Chunk { event, count: None }
}

fn delta(text: &str) -> Event {
    Event::ItemDelta {
        index: 0,
        delta: text.into(),
        output_tokens: None,
    }
}

/// An answer's end, whose `replay` gives a length for each of `tokens`
/// tokens, or has none.
fn done(tokens: Option<usize>) -> Event {
    Event::Done {
        status: Status::Completed,
        reason: None,
        usage: Usage {
            input_tokens: 12_000,
            cached_tokens: 11_000,
            output_tokens: 1_000,
            reasoning_tokens: 0,
        },
        continuable: None,
        replay: tokens.map(|n| Replay {
            tokens: vec![TokenLengths::from_lengths((0..n).map(|i| i % 7 + 1))],
        }),
    }
}

/// Sends `events`, each after its wait, then the refund and `[DONE]`; returns
/// what each frame dispatched, having checked its size and time.
async fn delivered(events: Vec<(Duration, Event)>, cadence: Cadence) -> Vec<Vec<StreamEvent>> {
    let (tx, mut stream) = channel(cadence);
    let start = Instant::now();
    let producer = tokio::spawn(async move {
        for (wait, event) in events {
            tokio::time::sleep(wait).await;
            tx.send_chunk(chunk(event)).await.unwrap();
        }
        let refund = format!(
            r#"{{"type":"response.refund","refunds":["{}"]}}"#,
            "r".repeat(600)
        );
        tx.send(StreamEvent::Json(refund)).await.unwrap();
        tx.send(StreamEvent::Done).await.unwrap();
    });
    let mut reader = StreamReader::new();
    let mut frames: Vec<Vec<StreamEvent>> = Vec::new();
    while let Some(Ok(frame)) = stream.next().await {
        assert_eq!(frame.len(), cadence.frames.frame_bytes());
        let tick = cadence.frames.tick() * u32::try_from(frames.len()).unwrap();
        assert_eq!(start.elapsed(), tick, "frames go out on the tick");
        reader.push(&frame);
        let mut read = Vec::new();
        while let Some(event) = reader.next_event().unwrap() {
            read.push(event);
        }
        frames.push(read);
    }
    producer.await.unwrap();
    assert_eq!(frames.concat().last(), Some(&StreamEvent::Done));
    frames
}

fn event() -> impl Strategy<Value = Event> {
    prop_oneof![
        8 => ".{0,40}".prop_map(|text: String| delta(&text)),
        1 => Just(Event::ItemStarted { index: 0, item: StartedItem::Message { phase: None } }),
        1 => Just(Event::ItemDone { index: 0, phase: None }),
        1 => Just(Event::NotContinuable),
        1 => (0usize..9000).prop_map(|n| done(Some(n.max(1)))),
    ]
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(200))]

    /// Any events, at any pace, in frames of any size: every frame is the
    /// size and at the time it always is, and the client reads the same text
    /// and the same other events in the same order.
    #[test]
    fn an_answer_is_framed_alike_whatever_it_holds(
        events in proptest::collection::vec((0u64..120, event()), 0..40),
        frame_bytes in prop_oneof![Just(FRAME_BYTES), 64usize..1200],
    ) {
        let cadence = Cadence {
            frames: eidola_common::stream_shape::Cadence::new(frame_bytes, TICK),
            max_backlog_bytes: MAX_BACKLOG_BYTES,
        };
        let sent = events.iter().map(|(ms, e)| (Duration::from_millis(*ms), e.clone())).collect();
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_time()
            .start_paused(true)
            .build()
            .unwrap();
        let frames = runtime.block_on(delivered(sent, cadence));
        // Text runs joined, whoever joined them.
        let joined = |events: Vec<Event>| {
            let mut out: Vec<Event> = Vec::new();
            for event in events {
                match (out.last_mut(), &event) {
                    (
                        Some(Event::ItemDelta { delta: tail, .. }),
                        Event::ItemDelta { delta: more, .. },
                    ) => tail.push_str(more),
                    _ => out.push(event),
                }
            }
            out
        };
        let read: Vec<Event> = frames
            .concat()
            .into_iter()
            .filter_map(|event| match event {
                StreamEvent::Json(json) => serde_json::from_str(&json).ok(),
                _ => None,
            })
            .collect();
        prop_assert_eq!(joined(read), joined(events.into_iter().map(|(_, e)| e).collect()));
    }
}

/// **The notice that an answer can no longer be continued stays where it was
/// sent**, however many events wait with it for one frame: the text before it is
/// merged, the text after it is, and neither with the other.
#[tokio::test(start_paused = true)]
async fn nothing_is_merged_across_the_notice_that_an_answer_cannot_be_continued() {
    let started = || Event::ItemStarted {
        index: 0,
        item: StartedItem::Message { phase: None },
    };
    for (before, after) in [(0, 1), (1, 0), (1, 1), (40, 40), (900, 900)] {
        let mut events = vec![started()];
        events.extend((0..before).map(|_| delta("so far ")));
        events.push(Event::NotContinuable);
        events.extend((0..after).map(|_| delta("from here ")));
        let waiting = events.into_iter().map(|e| (Duration::ZERO, e)).collect();
        let frames = delivered(waiting, Cadence::CLIENT_FACING).await;
        let read: Vec<Event> = frames
            .iter()
            .flatten()
            .filter_map(|event| match event {
                StreamEvent::Json(json) => serde_json::from_str(json).ok(),
                _ => None,
            })
            .collect();
        let at = |event: &Event| matches!(event, Event::NotContinuable);
        assert_eq!(read.iter().filter(|event| at(event)).count(), 1);
        let notice = read.iter().position(at).unwrap();
        let text = |events: &[Event]| -> String {
            let text = events.iter().filter_map(|event| match event {
                Event::ItemDelta { delta, .. } => Some(delta.as_str()),
                _ => None,
            });
            text.collect()
        };
        assert_eq!(text(&read[..notice]), "so far ".repeat(before));
        assert_eq!(text(&read[notice..]), "from here ".repeat(after));
        let deltas = read
            .iter()
            .filter(|event| matches!(event, Event::ItemDelta { .. }));
        // They did wait together, and were merged on either side.
        assert!(before + after < 80 || deltas.count() < (before + after) / 10);
        if before + after <= 80 {
            assert!(
                frames.iter().any(|frame| {
                    let holds = |what: &str| {
                        frame.iter().any(
                            |event| matches!(event, StreamEvent::Json(json) if json.contains(what)),
                        )
                    };
                    holds("not_continuable") && (before == 0 || holds("so far"))
                }),
                "{before} {after}: one frame holds both"
            );
        }
    }
}

/// How long `[DONE]` takes to follow the last text of an answer whose
/// `replay` gives `tokens` lengths, and the bytes of its `response.done`.
async fn ending(tokens: Option<usize>) -> (Duration, usize) {
    let end = done(tokens);
    let bytes = serde_json::to_string(&end).unwrap().len();
    let events = vec![
        (
            Duration::ZERO,
            Event::ItemStarted {
                index: 0,
                item: StartedItem::Message { phase: None },
            },
        ),
        (Duration::ZERO, delta("last words")),
        (
            Duration::ZERO,
            Event::ItemDone {
                index: 0,
                phase: None,
            },
        ),
        (Duration::ZERO, end),
    ];
    let frames = delivered(events, Cadence::CLIENT_FACING).await;
    (TICK * u32::try_from(frames.len() - 1).unwrap(), bytes)
}

/// **A long `replay` goes at the stream's own rate**: it adds the frames its
/// bytes fill, each on its tick, and nothing else. What it adds at three
/// lengths is printed (`--nocapture`).
#[tokio::test(start_paused = true)]
async fn a_replay_adds_the_frames_its_bytes_fill() {
    let (without, short) = ending(None).await;
    for tokens in [1_000, 8_000, 65_536] {
        let (with, long) = ending(Some(tokens)).await;
        let added = with - without;
        println!(
            "{tokens} tokens: {} bytes, {} ms more",
            long - short,
            added.as_millis()
        );
        let frames = (long - short).div_ceil(FRAME_BYTES);
        let whole = TICK * u32::try_from(frames).unwrap();
        assert!(
            added <= whole && added + TICK >= whole,
            "{added:?}, {whole:?}"
        );
    }
}
