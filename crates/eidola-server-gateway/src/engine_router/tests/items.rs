//! Requests for items through the same engines, router and settlement as the
//! chat route's.

use super::*;
use crate::engine_trust::protocol::ValidatedItems;
use eidola_common::items::events::Event;
use serde_json::{Value, json};

/// A cache key, a seed and a credential, each of which a request may carry
/// and none of which may be written anywhere but where it is meant to go.
const SEED: &str = "7310984455120937";

pub(super) async fn responses(
    State(state): State<Arc<EngineState>>,
    headers: HeaderMap,
    body: axum::body::Bytes,
) -> Response {
    if let Some((status, refusal)) = *state.unrouted.lock().unwrap() {
        *state.refused.lock().unwrap() += 1;
        return refusal.answer(status);
    }
    if !authorized(&state, &headers) {
        return error(StatusCode::UNAUTHORIZED, "authentication_error");
    }
    state
        .asked
        .lock()
        .unwrap()
        .push(Received::of(&headers, &body));
    // The node's own type, which has no `credentials` it accepts.
    let request: eidola_common::items::Request = serde_json::from_slice(&body).unwrap();
    assert!(request.credentials.is_none(), "a credential reached a node");
    let mode = *state.mode.lock().unwrap();
    match mode {
        Mode::Overloaded => return error(StatusCode::SERVICE_UNAVAILABLE, kind::OVERLOADED),
        Mode::Fail500 => return error(StatusCode::INTERNAL_SERVER_ERROR, kind::INTERNAL_ERROR),
        Mode::PrefixMissing => return error(StatusCode::CONFLICT, kind::CACHED_PREFIX_MISSING),
        _ => {}
    }
    let mut answer = state.answer.lock().unwrap().clone();
    let rest = answer.split_off(1);
    let first = answer.pop().unwrap();
    shaped_stream(first, mode == Mode::Hold, mode == Mode::Wedge, state, rest)
}

fn event(value: Value) -> Written {
    Written::Event(StreamEvent::Json(value.to_string()))
}

fn created() -> Value {
    json!({"type": "response.created", "id": "resp_1", "model": WEIGHTS_A,
           "input_tokens": PROMPT_TOKENS, "cached_tokens": 0})
}

fn started(index: u32) -> Value {
    json!({"type": "item.started", "index": index, "item": {"type": "message"}})
}

fn said(index: u32, text: &str, output_tokens: u32) -> Value {
    json!({"type": "item.delta", "index": index, "delta": text, "output_tokens": output_tokens})
}

fn item_done(index: u32) -> Value {
    json!({"type": "item.done", "index": index, "phase": "final_answer"})
}

fn counted(output_tokens: u32) -> Value {
    json!({"type": "usage", "output_tokens": output_tokens})
}

fn done(output_tokens: u32) -> Value {
    json!({"type": "response.done", "status": "completed",
           "usage": {"input_tokens": PROMPT_TOKENS, "cached_tokens": 0,
                     "output_tokens": output_tokens, "reasoning_tokens": 0}})
}

/// [`done`] after 3 tokens, with a `replay` of `tokens`.
fn done_with_replay(tokens: Value) -> Value {
    let mut end = done(3);
    end["replay"] = json!({"tokens": tokens});
    end
}

/// How an engine without the route for items refuses a request for them.
#[derive(Clone, Copy, Debug)]
pub(super) enum Refusal {
    Whole,
    /// Part of its body, and then nothing.
    Stalled,
    /// Part of its body, and then the connection's end.
    Dropped,
}

impl Refusal {
    fn answer(self, status: StatusCode) -> Response {
        let begun = futures_util::stream::once(async {
            Ok::<_, std::io::Error>(bytes::Bytes::from_static(b"no such"))
        });
        let body = match self {
            Refusal::Whole => return padded(status, "text/plain", b"no such path".to_vec()),
            Refusal::Stalled => {
                axum::body::Body::from_stream(begun.chain(futures_util::stream::pending()))
            }
            // Once the status and what came before have gone out through the
            // attesting proxy.
            Refusal::Dropped => {
                axum::body::Body::from_stream(begun.chain(futures_util::stream::once(async {
                    tokio::time::sleep(Duration::from_millis(500)).await;
                    Err(std::io::Error::other("dropped"))
                })))
            }
        };
        (status, body).into_response()
    }
}

fn whole() -> Vec<Value> {
    vec![
        created(),
        started(0),
        said(0, "hel", 1),
        said(0, "lo", 2),
        item_done(0),
        counted(3),
        done(3),
    ]
}

impl Engine {
    /// Answers requests for items with `events`, then `[DONE]` where `ends`.
    fn says(&self, events: &[Value], ends: bool) {
        let mut answer: Vec<Written> = events.iter().cloned().map(event).collect();
        if ends {
            answer.push(Written::Event(StreamEvent::Done));
        }
        *self.state.answer.lock().unwrap() = answer;
    }

    fn asked(&self) -> Vec<Received> {
        self.state.asked.lock().unwrap().clone()
    }
}

fn items_text(extra: &str) -> String {
    format!(
        r#"{{"model":"{MODEL_A}","input":[{{"type":"message","role":"user","content":"hi"}}],"max_output_tokens":16{extra}}}"#
    )
}

fn items_request(extra: &str) -> ValidatedItems {
    ValidatedItems::from_bytes(bytes::Bytes::from(items_text(extra))).unwrap()
}

fn hold_of(request: &ValidatedItems) -> u128 {
    crate::charge::RequestPrice::of(request.request(), &catalog_model())
        .hold()
        .unwrap()
}

fn fee() -> u128 {
    eidola_common::pricing::REQUEST_FEE_CREDITS as u128
}

/// What an answer of `output` tokens to [`items_request`] costs: the fee, 1
/// credit a prompt token and 2 an output token.
fn cost(output: u32) -> u128 {
    fee() + PROMPT_TOKENS as u128 + 2 * output as u128
}

async fn one_engine(config: RouterConfig) -> (Engine, EngineRouter) {
    let a = engine(Identity::of(MODEL_A)).await;
    let router = router_with(&[&a], models(), config);
    router
        .apply_placement(&[a.row(MODEL_A, DEPLOYMENT_A)])
        .await;
    router.probe_due().await;
    (a, router)
}

/// Runs `test` with the stack signing a refund needs.
fn on_a_big_stack<F: std::future::Future<Output = ()>>(test: impl FnOnce() -> F + Send + 'static) {
    std::thread::Builder::new()
        .stack_size(64 << 20)
        .spawn(|| {
            tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()
                .unwrap()
                .block_on(test())
        })
        .unwrap()
        .join()
        .unwrap();
}

/// A stream's events as its client reads them, every JSON one parsed.
fn read_events(bytes: &[u8]) -> (Vec<Value>, bool) {
    let mut reader = eidola_common::stream_shape::StreamReader::new();
    reader.push(bytes);
    let (mut events, mut finished) = (Vec::new(), false);
    while let Some(event) = reader.next_event().unwrap() {
        match event {
            StreamEvent::Json(json) => events.push(serde_json::from_str(&json).unwrap()),
            StreamEvent::Done => finished = true,
            StreamEvent::Error(e) => panic!("{e}"),
        }
    }
    (events, finished)
}

/// The text of `events`' deltas by item, and every other event.
fn assembled(events: &[Value]) -> (std::collections::BTreeMap<u64, String>, Vec<Value>) {
    let mut texts = std::collections::BTreeMap::new();
    let mut others = Vec::new();
    for event in events {
        if event["type"] == "item.delta" {
            let text: &mut String = texts.entry(event["index"].as_u64().unwrap()).or_default();
            text.push_str(event["delta"].as_str().unwrap());
        } else {
            others.push(event.clone());
        }
    }
    (texts, others)
}

/// **An answer reaches its client as the node gave it out, without what the
/// node told the gateway alone**: every item's text, whether it can be
/// continued and its `replay` untouched, the model by the client's own name,
/// no running count on a delta or alone, then the refund and `[DONE]`. It is
/// charged by its final usage.
#[test]
fn an_answer_reaches_its_client_without_the_nodes_counts() {
    on_a_big_stack(|| async {
        let (a, router) = one_engine(fast_config()).await;
        let end = json!({"type": "response.done", "status": "incomplete",
            "reason": "max_output_tokens", "continuable": true,
            "replay": {"tokens": [null, "HB"]},
            "usage": {"input_tokens": PROMPT_TOKENS, "cached_tokens": 5,
                      "output_tokens": 9, "reasoning_tokens": 4}});
        let call = json!({"type": "item.started", "index": 1,
            "item": {"type": "function_call", "call_id": "call_1", "name": "f"}});
        let call_done = json!({"type": "item.done", "index": 1});
        let thinking = json!({"type": "item.started", "index": 0, "item": {"type": "reasoning"}});
        let thought = json!({"type": "item.done", "index": 0});
        a.says(
            &[
                created(),
                thinking.clone(),
                said(0, "think", 2),
                said(0, "ing", 4),
                thought.clone(),
                call.clone(),
                counted(6),
                said(1, "{\"a\":", 8),
                said(1, "1}", 9),
                call_done.clone(),
                end.clone(),
            ],
            true,
        );
        let request = items_request("");
        let hold = hold_of(&request);
        let (handler, _, _, _, _) =
            paid_handler_for(&router, request, hold, MAX_REQUEST_DURATION).await;
        let response = handler.await.unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        let bytes = axum::body::to_bytes(response.into_body(), usize::MAX)
            .await
            .unwrap();
        assert_eq!(bytes.len() % crate::padding::FRAME_BYTES, 0);
        let (events, finished) = read_events(&bytes);
        assert!(finished);
        for event in &events {
            assert!(event.get("output_tokens").is_none(), "{event}");
        }
        let (texts, mut others) = assembled(&events);
        assert_eq!(texts[&0], "thinking");
        assert_eq!(texts[&1], "{\"a\":1}");
        let refund = others.pop().unwrap();
        assert_eq!(refund["type"], "response.refund");
        assert_eq!(refund["id"], "resp_1");
        assert_eq!(
            refund["privacy"],
            serde_json::to_value(crate::response::PrivacyMetadata::engine_served()).unwrap()
        );
        assert!(refund["verification"].is_object());
        assert_eq!(refund["refunds"].as_array().unwrap().len(), 1);
        let mut opened = created();
        opened["model"] = MODEL_A.into();
        assert_eq!(others, [opened, thinking, thought, call, call_done, end]);

        let request = items_request("");
        let (status, finished, credits, _) =
            paid_request_for(&router, request, hold, MAX_REQUEST_DURATION).await;
        assert_eq!((status, finished), (200, true));
        assert_eq!(credits, CREDITS - cost(9));
    });
}

/// **What a node is sent**: the gateway's token and the pinned weights, and
/// the client's request without its credentials, without a word about
/// streaming, padded to its size bucket.
#[tokio::test]
async fn a_node_is_sent_the_request_without_its_credentials() {
    use eidola_common::engine_protocol::MAX_REQUEST_BODY_BYTES;
    use eidola_common::stream_shape::request_bucket;

    let (a, router) = one_engine(fast_config()).await;
    a.says(&whole(), true);
    let key = key_text(1);
    let secret = "S3cretT0ken";
    let extra = format!(
        r#","credentials":[{{"token":"{secret}","refund_key":"{secret}"}}],"cache_key":"{key}","seed":{SEED},"top_k":-1,"cached_prefix":null"#
    );
    let sent = items_request(&extra);
    assert_eq!(sent.request().credentials.as_ref().unwrap().0.len(), 1);
    let mut events = router.send_stream(&sent).await.unwrap();
    while let Some(event) = events.recv().await {
        event.unwrap();
    }
    assert!(a.chats().is_empty());
    let [received] = a.asked().try_into().ok().unwrap();
    assert_eq!(
        received.authorization.as_deref(),
        Some(format!("Bearer {TOKEN}").as_str())
    );
    assert_eq!(received.weights.as_deref(), Some(WEIGHTS_A));
    let text = String::from_utf8(received.body).unwrap();
    assert_eq!(
        text.trim_end_matches(' '),
        format!(
            r#"{{"model":"{MODEL_A}","input":[{{"type":"message","role":"user","content":"hi"}}],"max_output_tokens":16,"seed":{SEED},"top_k":0,"cache_key":"{key}"}}"#
        )
    );
    let canonical = text.trim_end_matches(' ').len();
    assert_eq!(
        text.len(),
        request_bucket(canonical, MAX_REQUEST_BODY_BYTES)
    );
    assert!(!text.contains(secret));
}

/// **A stream that breaks the events' order ends as a broken one.** An event
/// the gateway does not know, one out of its place, a count that goes down,
/// a delta without its count, a refund from a node, or an end without
/// `response.done` ends the request where it stands: what came before is the
/// client's, charged by the last good count and never past the hold; the
/// refund comes in the stream, no `[DONE]` does, and the failure counts
/// against the engine.
#[test]
fn a_node_that_breaks_the_order_ends_the_request() {
    let mut cases: Vec<(&str, Vec<Value>, u32)> = Vec::new();
    // Each after an opening that has generated 2 tokens.
    let after = |more: &[Value]| {
        let mut events = vec![created(), started(0), said(0, "hi", 2)];
        events.extend_from_slice(more);
        events
    };
    let mut wrong_prompt = done(3);
    wrong_prompt["usage"]["input_tokens"] = (PROMPT_TOKENS + 1).into();
    let mut uncounted = said(0, "x", 3);
    uncounted.as_object_mut().unwrap().remove("output_tokens");
    for (case, more) in [
        ("unknown", vec![json!({"type": "item.odd", "index": 0})]),
        ("an untyped event", vec![json!({"index": 0})]),
        ("not an object", vec![json!(1)]),
        (
            "an unknown status",
            vec![item_done(0), {
                let mut end = done(3);
                end["status"] = "odd".into();
                end
            }],
        ),
        ("created again", vec![created()]),
        ("an item in an item", vec![started(1)]),
        ("a skipped item", vec![item_done(0), started(2)]),
        ("another item's text", vec![said(1, "x", 3)]),
        ("another item's end", vec![item_done(1)]),
        ("text after its item", vec![item_done(0), said(0, "x", 3)]),
        ("an end in an item", vec![done(3)]),
        ("another prompt", vec![item_done(0), wrong_prompt]),
        ("fewer at the end", vec![item_done(0), done(1)]),
        (
            "a replay of no item",
            vec![item_done(0), done_with_replay(json!([]))],
        ),
        (
            "a replay of more items",
            vec![item_done(0), done_with_replay(json!([null, "B"]))],
        ),
        ("fewer in a delta", vec![said(0, "x", 1)]),
        ("fewer alone", vec![counted(1)]),
        ("an uncounted delta", vec![uncounted]),
        (
            "a refund",
            vec![
                item_done(0),
                json!({"type": "response.refund", "id": "r",
                "privacy": {}, "verification": {}, "refunds": []}),
            ],
        ),
        ("no end", vec![]),
        ("no response.done", vec![item_done(0)]),
    ] {
        // Then as good an ending as there can be, so nothing but the break
        // ends it.
        let closed = more.iter().any(|event| event["type"] == "item.done");
        let ends = more.iter().any(|event| event["type"] == "response.done");
        let mut events = after(&more);
        if !ends && !case.starts_with("no ") {
            events.extend((!closed).then(|| item_done(0)));
            events.push(done(3));
        }
        cases.push((case, events, cost(2).try_into().unwrap()));
    }
    // What follows the end, whose count is the last good one.
    for (case, more) in [
        ("text after the end", said(0, "x", 9)),
        ("a second end", done(9)),
    ] {
        let mut events = after(&[item_done(0), done(3)]);
        events.push(more);
        cases.push((case, events, cost(3).try_into().unwrap()));
    }
    // A count past what was asked for is charged no more than the hold.
    let hold = hold_of(&items_request(""));
    cases.push((
        "past the hold",
        vec![created(), started(0), said(0, "hi", u32::MAX), started(1)],
        (fee() + PROMPT_TOKENS as u128 + 2 * 16).try_into().unwrap(),
    ));
    // Nothing read: the fee and the prompt's bound, as on the chat route.
    let unreported = crate::charge::early_cost(
        None,
        &crate::charge::RequestPrice::of(items_request("").request(), &catalog_model()),
        hold,
    );
    cases.push((
        "not opened",
        vec![started(0)],
        unreported.try_into().unwrap(),
    ));

    on_a_big_stack(move || async move {
        for (case, events, charged) in cases {
            // An engine of its own, so one ending opens no breaker for the
            // next.
            let (a, router) = one_engine(RouterConfig {
                breaker: BreakerConfig {
                    failure_threshold: 1,
                    initial_backoff: Duration::from_secs(60),
                    max_backoff: Duration::from_secs(60),
                },
                ..fast_config()
            })
            .await;
            a.says(&events, true);
            let (status, finished, credits, body) =
                paid_request_for(&router, items_request(""), hold, MAX_REQUEST_DURATION).await;
            assert_eq!(status, 200, "{case}");
            assert!(!finished, "{case}: taken for a whole answer");
            assert_eq!(CREDITS - credits, u128::from(charged), "{case}");
            assert!(CREDITS - credits <= hold, "{case}: past the hold");
            assert_eq!(body["id"], "", "{case}");
            assert!(
                !upstream(&router, MODEL_A, &a.base_url).routable(),
                "{case}: not counted against the engine"
            );
        }
    });
}

/// **An answer that ends early is charged what was generated**: an engine
/// that fails, breaks off or falls silent, by the last running count, which
/// may have come alone.
#[test]
fn an_answer_ended_early_is_charged_what_was_generated() {
    on_a_big_stack(|| async {
        let hold = hold_of(&items_request(""));
        let failure = Written::Event(StreamEvent::Error(
            json!({"error": {"message": "stopped", "type": "engine_unavailable", "code": null}})
                .to_string(),
        ));
        for (mode, ends_with) in [
            (Mode::Serve, Some(failure)),
            (Mode::Serve, None),
            (Mode::Wedge, None),
        ] {
            let (a, router) = one_engine(RouterConfig {
                stream_idle_limit: Duration::from_millis(500),
                ..fast_config()
            })
            .await;
            a.set_mode(mode);
            let output = if mode == Mode::Wedge {
                // The first event alone is out.
                a.says(&[created()], false);
                0
            } else {
                a.says(
                    &[created(), started(0), said(0, "hi", 2), counted(5)],
                    false,
                );
                5
            };
            a.state.answer.lock().unwrap().extend(ends_with);
            let (status, finished, credits, _) =
                paid_request_for(&router, items_request(""), hold, MAX_REQUEST_DURATION).await;
            assert_eq!((status, finished), (200, false), "{mode:?}");
            assert_eq!(credits, CREDITS - cost(output), "{mode:?}");
        }
    });
}

/// The hold of a request by hand: what its items say, by bytes or by token
/// lengths where there are more of those, its tools as a model is shown them,
/// the allowances, its ceiling and the fee.
#[test]
fn a_hold_prices_all_a_request_holds() {
    let request = ValidatedItems::from_bytes(bytes::Bytes::from(format!(
        r#"{{"model":"{MODEL_A}","input":[
            {{"type":"message","role":"user","content":"hi"}},
            {{"type":"reasoning","content":"abc","tokens":"BBB"}}],
           "tools":[{{"type":"function","name":"f","parameters":{{}}}}],
           "max_output_tokens":16}}"#
    )))
    .unwrap();
    // "hi" in 2, "abc" in the 3 tokens it says; 8 an item; the tool's 46
    // bytes and the 13 a `function` adds, at two tokens for three bytes.
    let prompt = 2 + 3 + 2 * 8 + 40 + 32;
    assert_eq!(hold_of(&request), fee() + prompt + 2 * 16);
}

/// **A request refused before an engine generated anything is charged the
/// fee**, as the chat route's is: what no node renders, a hold that is not
/// the worst case, and an engine's own refusals.
#[test]
fn a_refused_request_for_items_is_charged_the_fee() {
    on_a_big_stack(|| async {
        let (a, router) = one_engine(fast_config()).await;
        let declared = format!(
            r#","cache_key":"{}","cached_prefix":{{"cached_tokens":256,"new_tokens":40}}"#,
            key_text(3)
        );
        let hold = hold_of(&items_request(""));
        // 256 cached at 0.25, 40 new at 1, 16 of output at 2.
        assert_eq!(hold_of(&items_request(&declared)), fee() + 64 + 40 + 32);
        for (case, mode, request, hold, status) in [
            (
                "a hold too small",
                Mode::Serve,
                items_request(""),
                hold - 1,
                402,
            ),
            (
                "a hold too large",
                Mode::Serve,
                items_request(""),
                hold + 1,
                400,
            ),
            (
                "the prefix is missing",
                Mode::PrefixMissing,
                items_request(&declared),
                hold_of(&items_request(&declared)),
                409,
            ),
            (
                "the engine failed",
                Mode::Fail500,
                items_request(""),
                hold,
                500,
            ),
            (
                "the engine is full",
                Mode::Overloaded,
                items_request(""),
                hold,
                503,
            ),
        ] {
            a.set_mode(mode);
            let (got, _, credits, _) =
                paid_request_for(&router, request, hold, MAX_REQUEST_DURATION).await;
            assert_eq!(got, status, "{case}");
            assert_eq!(credits, CREDITS - fee(), "{case}");
        }
    });
}

/// **An engine with no route for items is passed over, and stays healthy.**
/// The refusal comes from in front of the node's handlers, in no shape of the
/// node's: the next engine is tried, chat is still routed to the one that
/// refused however often it did, and with no engine that serves items the
/// request is refused and charged the fee.
#[test]
fn an_engine_without_the_route_is_passed_over() {
    on_a_big_stack(|| async {
        for status in [
            StatusCode::NOT_FOUND,
            StatusCode::FORBIDDEN,
            StatusCode::METHOD_NOT_ALLOWED,
        ] {
            let engines = [
                engine(Identity::of(MODEL_A)).await,
                engine(Identity::of(MODEL_A)).await,
            ];
            let refs: Vec<&Engine> = engines.iter().collect();
            let router = router_for(&refs, models());
            let rows: Vec<EnginePlacementRow> = engines
                .iter()
                .map(|e| e.row(MODEL_A, DEPLOYMENT_A))
                .collect();
            router.apply_placement(&rows).await;
            router.probe_due().await;
            let (old, new) = (&engines[0], &engines[1]);
            *old.state.unrouted.lock().unwrap() = Some((status, Refusal::Whole));
            new.says(&whole(), true);
            let key = key_text(key_ranking_first(
                &router,
                MODEL_A,
                &old.base_url,
                &[&new.base_url],
            ));
            let keyed = format!(r#","cache_key":"{key}""#);
            let hold = hold_of(&items_request(&keyed));
            // More refusals than the breaker's threshold.
            for _ in 0..3 {
                let (answered, finished, credits, _) =
                    paid_request_for(&router, items_request(&keyed), hold, MAX_REQUEST_DURATION)
                        .await;
                assert_eq!((answered, finished), (200, true), "{status}");
                assert_eq!(credits, CREDITS - cost(3), "{status}");
            }
            assert_eq!(new.asked().len(), 3);
            assert!(upstream(&router, MODEL_A, &old.base_url).routable());
            router
                .send(&request(MODEL_A, Some(&key), true))
                .await
                .unwrap();
            assert_eq!(old.chats().len(), 1, "chat left the engine it ranks first");

            *new.state.unrouted.lock().unwrap() = Some((status, Refusal::Whole));
            let (answered, _, credits, _) =
                paid_request_for(&router, items_request(&keyed), hold, MAX_REQUEST_DURATION).await;
            assert_eq!(answered, 503, "{status}");
            assert_eq!(credits, CREDITS - fee(), "{status}");
        }
    });
}

/// **Engines without the route use up none of a request's attempts**: one that
/// has it, ranked behind more of them than a request is tried on, answers.
/// An engine that fails is an attempt still.
#[tokio::test]
async fn engines_without_the_route_are_no_attempts() {
    let engines = [
        engine(Identity::of(MODEL_A)).await,
        engine(Identity::of(MODEL_A)).await,
        engine(Identity::of(MODEL_A)).await,
        engine(Identity::of(MODEL_A)).await,
    ];
    let refs: Vec<&Engine> = engines.iter().collect();
    let config = RouterConfig {
        request_attempts: 2,
        ..fast_config()
    };
    let router = router_with(&refs, models(), config);
    let rows: Vec<EnginePlacementRow> = engines
        .iter()
        .map(|e| e.row(MODEL_A, DEPLOYMENT_A))
        .collect();
    router.apply_placement(&rows).await;
    router.probe_due().await;
    let order: Vec<&str> = engines.iter().map(|e| e.base_url.as_str()).collect();
    let key = key_text(key_ranking(&router, MODEL_A, &order));
    let keyed = items_request(&format!(r#","cache_key":"{key}""#));
    let [olds @ .., new] = &engines;
    for old in olds {
        *old.state.unrouted.lock().unwrap() = Some((StatusCode::NOT_FOUND, Refusal::Whole));
    }
    new.says(&whole(), true);
    let mut events = router
        .send_stream(&keyed)
        .await
        .expect("the newest serves it");
    while let Some(event) = events.recv().await {
        event.unwrap();
    }
    assert_eq!(new.asked().len(), 1);
    for old in olds {
        assert_eq!(
            *old.state.refused.lock().unwrap(),
            1,
            "asked once, in order"
        );
        assert!(upstream(&router, MODEL_A, &old.base_url).routable());
    }

    // Two that are at capacity are the two it is tried on.
    *olds[2].state.unrouted.lock().unwrap() = None;
    *olds[1].state.unrouted.lock().unwrap() = None;
    olds[1].set_mode(Mode::Overloaded);
    olds[2].set_mode(Mode::Overloaded);
    assert!(router.send_stream(&keyed).await.is_err());
    assert_eq!(new.asked().len(), 1, "past the attempts a request has");
}

/// **A refusal that does not come whole says nothing of the route**: one whose
/// body stalls or breaks off is a broken answer, returned and counted against
/// the engine, whatever its status.
#[tokio::test]
async fn a_refusal_that_does_not_come_whole_is_a_failure() {
    for status in [
        StatusCode::FORBIDDEN,
        StatusCode::NOT_FOUND,
        StatusCode::METHOD_NOT_ALLOWED,
    ] {
        for refusal in [Refusal::Stalled, Refusal::Dropped] {
            let case = format!("{status} {refusal:?}");
            let engines = [
                engine(Identity::of(MODEL_A)).await,
                engine(Identity::of(MODEL_A)).await,
            ];
            let refs: Vec<&Engine> = engines.iter().collect();
            let config = RouterConfig {
                // A body that breaks off is not waited for.
                stream_idle_limit: match refusal {
                    Refusal::Dropped => Duration::from_secs(60),
                    _ => Duration::from_millis(300),
                },
                ..fast_config()
            };
            let router = router_with(&refs, models(), config);
            let rows: Vec<EnginePlacementRow> = engines
                .iter()
                .map(|e| e.row(MODEL_A, DEPLOYMENT_A))
                .collect();
            router.apply_placement(&rows).await;
            router.probe_due().await;
            let (broken, other) = (&engines[0], &engines[1]);
            let key = key_text(key_ranking_first(
                &router,
                MODEL_A,
                &broken.base_url,
                &[&other.base_url],
            ));
            let keyed = items_request(&format!(r#","cache_key":"{key}""#));
            *broken.state.unrouted.lock().unwrap() = Some((status, refusal));
            other.says(&whole(), true);
            for _ in 0..2 {
                match router.send_stream(&keyed).await {
                    Err(ServerError::Backend { status: got, .. }) => {
                        assert_eq!(got, status.as_u16(), "{case}");
                    }
                    other => panic!("{case}: ok={}", other.is_ok()),
                }
            }
            assert!(other.asked().is_empty(), "{case}: tried elsewhere");
            assert!(
                !upstream(&router, MODEL_A, &broken.base_url).routable(),
                "{case}: not counted against the engine"
            );
        }
    }
}

/// A client that leaves while its engine works releases it, and its spend is
/// settled.
#[test]
fn a_client_that_leaves_an_answer_of_items_releases_its_engine() {
    on_a_big_stack(|| async {
        let (a, router) = one_engine(fast_config()).await;
        a.says(&whole(), true);
        a.set_mode(Mode::Hold);
        let request = items_request("");
        let hold = hold_of(&request);
        let (handler, _, state, key_id, nullifier) =
            paid_handler_for(&router, request, hold, MAX_REQUEST_DURATION).await;
        let stream = handler.await.unwrap();
        assert_eq!(stream.status(), StatusCode::OK);
        drop(stream);
        let until = std::time::Instant::now() + Duration::from_secs(10);
        while a.state.abandoned.load(Ordering::SeqCst) == 0
            || state.live_spends.is_live(&key_id, &nullifier)
        {
            assert!(std::time::Instant::now() < until, "never settled");
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    });
}

/// **Nothing of a request or its answer is logged**, whatever way it ends
/// and however much is asked to be: no span and no log record holds the
/// credential, the cache key, the seed, the prompt or the answer.
#[test]
fn nothing_of_a_request_for_items_is_logged() {
    const PROMPT: &str = "wh1sper";
    const ANSWER: &str = "sh0ut";
    let key = key_text(1);
    let secret = "S3cretT0ken";
    let extra = format!(
        r#","credentials":[{{"token":"{secret}","refund_key":"{secret}"}}],"cache_key":"{key}","seed":{SEED}"#
    );
    let printed = format!("{:?}", items_request(&extra).request());
    for hidden in [secret, &key, SEED] {
        assert!(!printed.contains(hidden), "{hidden} prints");
    }
    std::thread::Builder::new()
        .stack_size(64 << 20)
        .spawn(move || {
            for (case, answer, status) in [
                (
                    "whole",
                    vec![
                        created(),
                        started(0),
                        said(0, ANSWER, 2),
                        item_done(0),
                        done(2),
                    ],
                    200,
                ),
                (
                    "out of order",
                    vec![created(), started(0), said(0, ANSWER, 2), started(1)],
                    200,
                ),
                (
                    "unknown",
                    vec![created(), json!({"type": ANSWER, "index": ANSWER})],
                    200,
                ),
                ("refused", vec![], 500),
            ] {
                let mut answered = 0;
                let captured = crate::telemetry::capture::capture_filtered("trace", || {
                    tokio::runtime::Builder::new_current_thread()
                        .enable_all()
                        .build()
                        .unwrap()
                        .block_on(async {
                            let (a, router) = one_engine(fast_config()).await;
                            if answer.is_empty() {
                                a.set_mode(Mode::Fail500);
                            } else {
                                a.says(&answer, true);
                            }
                            let request = ValidatedItems::from_bytes(bytes::Bytes::from(
                                items_text(&extra).replace(r#""hi""#, &format!("{PROMPT:?}")),
                            ))
                            .unwrap();
                            let hold = hold_of(&request);
                            answered =
                                paid_request_for(&router, request, hold, MAX_REQUEST_DURATION)
                                    .await
                                    .0;
                        });
                });
                assert_eq!(answered, status, "{case}");
                // The engine's own placement is, so the capture works.
                assert!(captured.written.contains("taking traffic"), "{case}");
                for hidden in [secret, &key, SEED, PROMPT, ANSWER] {
                    assert!(!captured.written.contains(hidden), "{case}: {hidden}");
                }
            }
        })
        .unwrap()
        .join()
        .unwrap();
}

/// An items answer's refund event is the shared type's, which the client
/// reads.
#[test]
fn the_refund_event_is_the_shared_one() {
    let refund = crate::response::RefundInfo {
        refund: "r".into(),
        issuer_key_id: "k".into(),
    };
    let text =
        <eidola_common::items::Request as PaidRequest>::refund_event("resp_1".into(), vec![refund]);
    let Event::Refund { id, refunds, .. } = serde_json::from_str(&text).unwrap() else {
        panic!("{text}");
    };
    assert_eq!((id.as_str(), refunds.len()), ("resp_1", 1));
    assert_eq!(refunds[0].issuer_key_id, "k");
}

/// The answer a long one ends as: its `replay` gives a length for each of
/// `tokens` tokens.
fn replayed(tokens: usize) -> Vec<Value> {
    let mut answer = whole();
    let replay = json!({"tokens": [(tokens > 0).then(|| "B".repeat(tokens))]});
    answer.last_mut().unwrap()["replay"] = replay;
    answer
}

/// How much later than without one an answer with a `replay` ends, over both
/// legs: the node's to the gateway, whose event is read whole before any of
/// it goes on, and the gateway's to its client (run with `--ignored
/// --nocapture`).
#[test]
#[ignore = "a measurement, not a check"]
fn measure_what_a_replay_adds() {
    on_a_big_stack(|| async {
        let (a, router) = one_engine(fast_config()).await;
        for tokens in [0, 1_000, 8_000, 65_536] {
            let mut took = Vec::new();
            for _ in 0..5 {
                a.says(&replayed(tokens), true);
                let request = items_request("");
                let hold = hold_of(&request);
                let (handler, _, _, _, _) =
                    paid_handler_for(&router, request, hold, MAX_REQUEST_DURATION).await;
                let started = std::time::Instant::now();
                let response = handler.await.unwrap();
                let bytes = axum::body::to_bytes(response.into_body(), usize::MAX)
                    .await
                    .unwrap();
                took.push(started.elapsed().as_millis());
                assert!(read_events(&bytes).1);
            }
            took.sort_unstable();
            println!("{tokens} tokens: {} ms to [DONE] (of {took:?})", took[2]);
        }
    });
}

/// **A client that leaves while its `replay` is on its way gets back what one
/// that stays does**, against Postgres: both spends are recorded, the one
/// left behind is settled, and recovery answers each with a final refund that
/// completes to the same credits.
///
/// `DATABASE_URL` and `CREDENTIAL_MASTER_KEY` as `just test-integration` sets
/// them.
#[test]
#[ignore = "requires DATABASE_URL"]
fn leaving_during_a_replay_recovers_the_refund_of_staying() {
    use crate::credentials;
    use crate::settlement::{check_presented_spends, record_inputs};
    use base64::Engine as _;
    use base64::engine::general_purpose::URL_SAFE_NO_PAD;

    on_a_big_stack(|| async {
        let (a, router) = one_engine(fast_config()).await;
        a.says(&replayed(65_536), true);
        let pool = eidola_postgres::create_pool(
            &std::env::var("DATABASE_URL").expect("DATABASE_URL must be set"),
            None,
            eidola_postgres::test_support::ssl_cert().as_deref(),
            eidola_common::env::DEFAULT_DATABASE_POOL_SIZE,
        )
        .unwrap();
        let master_key: [u8; 32] =
            hex::decode(std::env::var("CREDENTIAL_MASTER_KEY").unwrap_or_else(|_| "00".repeat(32)))
                .unwrap()
                .try_into()
                .unwrap();
        let cache = Arc::new(tokio::sync::RwLock::new(Default::default()));
        let hash = credentials::ensure_keys(&cache, &master_key, &pool)
            .await
            .unwrap();
        let state = crate::AppState::new(
            crate::backend::Catalog::new(None).unwrap(),
            Some(router.clone()),
            pool,
            master_key,
            cache.clone(),
            None,
            None,
        );
        let hold = hold_of(&items_request(""));
        for leaves in [false, true] {
            let (act, pre_refund, public) = {
                let keys = cache.read().await;
                let (act, pre) = credentials::tests::spend(&keys[&hash], CREDITS, hold);
                (act, pre, keys[&hash].secret_key.public().clone())
            };
            let spends = check_presented_spends(&state, vec![act.clone()])
                .await
                .unwrap();
            let response = crate::handlers::run_paid_request(
                state.clone(),
                items_request(""),
                Ok(crate::backend::ResolvedModel {
                    model: catalog_model(),
                    architecture: eidola_common::architecture::Architecture::MimoV26Flash,
                    echo: MODEL_A.to_string(),
                }),
                record_inputs(state.clone(), spends),
            )
            .await
            .unwrap();
            let mut frames = response.into_body().into_data_stream();
            let mut reader = eidola_common::stream_shape::StreamReader::new();
            // To the item's end, then half of the 1.6 s its `replay` takes.
            let (mut after, mut ended) = (0, false);
            while let Some(frame) = frames.next().await {
                reader.push(&frame.unwrap());
                while let Some(event) = reader.next_event().unwrap() {
                    if let StreamEvent::Json(json) = &event {
                        after += usize::from(json.contains("item.done"));
                        assert!(!leaves || !json.contains("response.done"));
                    }
                    ended |= event == StreamEvent::Done;
                }
                after += usize::from(after > 0);
                if leaves && after > 16 {
                    break;
                }
            }
            assert_eq!(ended, !leaves);
            drop(frames);

            let nullifier = act.spend_proof.nullifier().to_bytes().to_vec();
            let until = std::time::Instant::now() + Duration::from_secs(5);
            while state.live_spends.is_live(&hex::encode(hash), &nullifier) {
                assert!(std::time::Instant::now() < until, "never settled");
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
            let axum::Json(recovered) = credentials::recover_presented_refund(&state, &act)
                .await
                .unwrap();
            assert!(!recovered.provisional, "leaves: {leaves}");
            let refund = URL_SAFE_NO_PAD
                .decode(&recovered.refunds[0].refund)
                .unwrap();
            let token = pre_refund
                .to_credit_token(
                    credentials::params(),
                    &act.spend_proof,
                    &anonymous_credits::p384::Refund::from_cbor(&refund).unwrap(),
                    &public,
                )
                .unwrap();
            let credits = anonymous_credits::p384::scalar_to_credit::<
                { eidola_common::spend_credentials::ACT_L },
            >(&token.credits())
            .unwrap();
            assert_eq!(credits, CREDITS - cost(3), "leaves: {leaves}");
        }
    });
}
