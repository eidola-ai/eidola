//! The host memory a request's parse takes, measured.
//!
//! `api::parse_request` holds the body with its strict parse, then with its
//! order-preserving parse (the strict tree dropped first); its peak is held to the larger
//! of the two parses alone. `eidola_common::engine_deployment::read_slot_bytes` is what a deployment's
//! host-memory check budgets for that per read slot, and `ordered_tree_bytes` what an
//! admitted request keeps. A counting global allocator measures the peak over the
//! densest shapes a body within the JSON value cap
//! (`eidola_common::engine_protocol::MAX_REQUEST_JSON_VALUES`) can take, and over the
//! costliest text, a long run ending in one escape (a decoder that grows its buffer as it
//! goes doubles it for that escape), in each member that holds text, and each must stay
//! within the budget. This binary holds one test, so nothing else allocates while it
//! measures.

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicUsize, Ordering};

use eidola_common::engine_deployment::{
    PREPARED_PER_BODY_BYTE, ordered_tree_bytes, read_slot_bytes,
};
use eidola_common::engine_protocol::{
    GATEWAY_MAX_REQUEST_BODY_BYTES, MAX_REQUEST_BODY_BYTES, MAX_REQUEST_JSON_VALUES,
    check_request_json, check_tool_call_arguments,
};
use eidola_common::items::TokenLengths;
use eidola_engine_chat::{ChatInput, json};
use eidola_server_engine::api::{ChatCompletionRequest, parse_request};
use eidola_server_engine::error::ApiError;
use eidola_server_engine::items;

struct Counting;

static CURRENT: AtomicUsize = AtomicUsize::new(0);
static PEAK: AtomicUsize = AtomicUsize::new(0);
/// Every byte asked for, freed since or not.
static ASKED: AtomicUsize = AtomicUsize::new(0);

unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let p = unsafe { System.alloc(layout) };
        if !p.is_null() {
            let now = CURRENT.fetch_add(layout.size(), Ordering::SeqCst) + layout.size();
            PEAK.fetch_max(now, Ordering::SeqCst);
            ASKED.fetch_add(layout.size(), Ordering::SeqCst);
        }
        p
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) };
        CURRENT.fetch_sub(layout.size(), Ordering::SeqCst);
    }
    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        let p = unsafe { System.realloc(ptr, layout, new_size) };
        if !p.is_null() {
            if new_size >= layout.size() {
                let now = CURRENT.fetch_add(new_size - layout.size(), Ordering::SeqCst)
                    + (new_size - layout.size());
                PEAK.fetch_max(now, Ordering::SeqCst);
            } else {
                CURRENT.fetch_sub(layout.size() - new_size, Ordering::SeqCst);
            }
        }
        p
    }
}

#[global_allocator]
static ALLOC: Counting = Counting;

/// A request whose one tool's `parameters` is `payload` (opaque to the strict types).
fn in_tool_schema(payload: &str) -> String {
    in_tool_schema_after("hi", payload)
}

/// [`in_tool_schema`], with the user's message `text` (escaped here).
fn in_tool_schema_after(text: &str, payload: &str) -> String {
    let text = serde_json::to_string(text).expect("a string serializes");
    format!(
        r#"{{"model":"m","stream":true,"stream_options":{{"include_usage":true}},"messages":[{{"role":"user","content":{text}}}],"tools":[{{"type":"function","function":{{"name":"f","parameters":{payload}}}}}]}}"#
    )
}

/// Text of `len` bytes as one long run with a newline at its end: escaped in a body
/// (`\n`), it is the run a decoder copies before it meets the escape.
fn run_then_escape(len: usize) -> String {
    let mut text = "a".repeat(len - 1);
    text.push('\n');
    text
}

/// `wrap(text)` with `text` [`run_then_escape`] filling the body to `size` bytes.
fn filled(size: usize, wrap: &dyn Fn(&str) -> String) -> String {
    // However many bytes the newline is escaped to in the body.
    let len = size + 1 - wrap("\n").len();
    let body = wrap(&run_then_escape(len));
    assert_eq!(body.len(), size);
    body
}

/// A request with `member` after its other members.
fn with_member(member: &str) -> String {
    format!(
        r#"{{"model":"m","stream":true,"stream_options":{{"include_usage":true}},"messages":[{{"role":"user","content":"hi"}}],{member}}}"#
    )
}

/// A request whose `messages` are `items`.
fn as_messages(items: &str) -> String {
    format!(
        r#"{{"model":"m","stream":true,"stream_options":{{"include_usage":true}},"messages":[{items}]}}"#
    )
}

/// A request whose history holds one tool call with `arguments` as the JSON string
/// `text` (escaped here).
fn in_string_arguments(text: &str) -> String {
    let text = serde_json::to_string(text).expect("a string serializes");
    as_messages(&format!(
        r#"{{"role":"user","content":"hi"}},{{"role":"assistant","tool_calls":[{{"id":"c","type":"function","function":{{"name":"f","arguments":{text}}}}}]}},{{"role":"tool","tool_call_id":"c","content":"x"}}"#
    ))
}

/// The body's values with those its string tool-call arguments encode
/// (`check_tool_call_arguments`), or `None` past the cap.
fn total_values(body: &str) -> Option<usize> {
    let values = check_request_json(body.as_bytes()).ok()?.values;
    let parsed: serde_json::Value = serde_json::from_str(body).ok()?;
    let calls = parsed["messages"]
        .as_array()?
        .iter()
        .filter_map(|m| m.get("tool_calls")?.as_array())
        .flatten();
    check_tool_call_arguments(values, calls).ok()
}

/// `n` copies of `item`, comma-separated.
fn repeated(item: &str, n: usize) -> String {
    vec![item; n].join(",")
}

/// The largest `n` for which `wrap(n)` stays within the value cap, the values its
/// string tool-call arguments encode counted.
fn most_within_cap(wrap: &dyn Fn(usize) -> String) -> usize {
    let (mut lo, mut hi) = (1usize, MAX_REQUEST_JSON_VALUES);
    while lo < hi {
        let mid = (lo + hi).div_ceil(2);
        if total_values(&wrap(mid)).is_some() {
            lo = mid;
        } else {
            hi = mid - 1;
        }
    }
    lo
}

/// `wrap` at [`most_within_cap`].
fn at_cap(wrap: &dyn Fn(usize) -> String) -> String {
    wrap(most_within_cap(wrap))
}

/// `text` as a JSON string.
fn quoted(text: &str) -> String {
    serde_json::to_string(text).expect("a string serializes")
}

/// An items request whose `input` is `items`.
fn as_input(items: &str) -> String {
    format!(r#"{{"model":"m","input":[{items}]}}"#)
}

/// An items request whose one tool's `parameters` is `payload`.
fn in_items_schema(payload: &str) -> String {
    format!(
        r#"{{"model":"m","input":[{{"type":"message","role":"user","content":"hi"}}],"tools":[{{"type":"function","name":"f","parameters":{payload}}}]}}"#
    )
}

/// An items request whose `input` is `items`, with one tool whose `parameters` is
/// `payload`.
fn in_both(items: &str, payload: &str) -> String {
    format!(
        r#"{{"model":"m","input":[{items}],"tools":[{{"type":"function","name":"f","parameters":{payload}}}]}}"#
    )
}

/// An items request whose history holds one call with `arguments` as the string `text`.
fn in_items_arguments(text: &str) -> String {
    let text = quoted(text);
    as_input(&format!(
        r#"{{"type":"function_call","call_id":"c","name":"f","arguments":{text}}},{{"type":"function_call_output","call_id":"c","output":"x"}}"#
    ))
}

/// The densest and the costliest items requests.
fn items_shapes() -> Vec<(&'static str, String)> {
    let most = |wrap: &dyn Fn(usize) -> String| {
        let taken = |body: &str| items::parse_request(body.as_bytes(), "m").is_ok();
        let (mut lo, mut hi) = (1usize, MAX_REQUEST_JSON_VALUES);
        while lo < hi {
            let mid = (lo + hi).div_ceil(2);
            if taken(&wrap(mid)) {
                lo = mid;
            } else {
                hi = mid - 1;
            }
        }
        wrap(lo)
    };
    let nested = |n| {
        let one = format!("{}0{}", "[".repeat(59), "]".repeat(59));
        format!("[{}]", repeated(&one, n))
    };
    let long = |wrap: &dyn Fn(&str) -> String| filled(MAX_REQUEST_BODY_BYTES, wrap);
    let message = r#"{"type":"message","role":"user","content":""}"#;
    vec![
        (
            "minimal message items beside a small tool",
            most(&|n| in_both(&repeated(message, n), "{}")),
        ),
        (
            "minimal message items beside as many values in a tool schema",
            most(&|n| {
                in_both(
                    &repeated(message, n),
                    &format!("[{}]", repeated(r#"{"":0}"#, 2 * n)),
                )
            }),
        ),
        (
            "a long message item beside a small tool, one trailing escape",
            long(&|t| {
                in_both(
                    &format!(
                        r#"{{"type":"message","role":"user","content":{}}}"#,
                        quoted(t)
                    ),
                    "{}",
                )
            }),
        ),
        (
            "a long continued item beside a small tool, one trailing escape",
            long(&|t| {
                in_both(
                    &format!(
                        r#"{{"type":"message","role":"user","content":"hi"}},{{"type":"reasoning","content":{},"status":"incomplete"}}"#,
                        quoted(t)
                    ),
                    "{}",
                )
            }),
        ),
        (
            "minimal reasoning items",
            most(&|n| as_input(&repeated(r#"{"type":"reasoning","content":""}"#, n))),
        ),
        (
            "minimal message items",
            most(&|n| {
                as_input(&repeated(
                    r#"{"type":"message","role":"user","content":""}"#,
                    n,
                ))
            }),
        ),
        (
            "minimal call items",
            most(&|n| {
                as_input(&repeated(
                    r#"{"type":"function_call","call_id":"","name":"","arguments":""}"#,
                    n,
                ))
            }),
        ),
        (
            "an item's text parts",
            most(&|n| {
                as_input(&format!(
                    r#"{{"type":"message","role":"user","content":[{}]}}"#,
                    repeated(r#"{"type":"text","text":""}"#, n)
                ))
            }),
        ),
        (
            "arrays nested 59 deep in an items tool schema",
            most(&|n| in_items_schema(&nested(n))),
        ),
        (
            "one-member objects in an items tool schema",
            most(&|n| in_items_schema(&format!("[{}]", repeated(r#"{"":0}"#, n)))),
        ),
        (
            "numbers in a call item's arguments",
            most(&|n| in_items_arguments(&format!(r#"{{"a":[{}]}}"#, repeated("0", n)))),
        ),
        (
            "a long message item, one trailing escape",
            long(&|t| {
                as_input(&format!(
                    r#"{{"type":"message","role":"user","content":{}}}"#,
                    quoted(t)
                ))
            }),
        ),
        (
            "a long continued item, one trailing escape",
            long(&|t| {
                as_input(&format!(
                    r#"{{"type":"message","role":"user","content":"hi"}},{{"type":"reasoning","content":{},"status":"incomplete"}}"#,
                    quoted(t)
                ))
            }),
        ),
        (
            "a long string in an items tool schema, one trailing escape",
            long(&|t| in_items_schema(&quoted(t))),
        ),
        (
            "a long string in a call item's arguments",
            long(&|t| in_items_arguments(&format!(r#"{{"a":{}}}"#, quoted(t)))),
        ),
        (
            "long token lengths",
            as_input(&format!(
                r#"{{"type":"message","role":"user","content":"hi"}},{{"type":"reasoning","content":"{}","tokens":"{}"}},{{"type":"message","role":"user","content":"hi"}}"#,
                "a".repeat(MAX_REQUEST_BODY_BYTES / 2 - 128),
                TokenLengths::from_lengths(vec![1; MAX_REQUEST_BODY_BYTES / 2 - 128])
                    .unwrap()
                    .as_str()
            )),
        ),
    ]
}

struct Measured {
    body: usize,
    /// The body's values, and with those its string arguments encode.
    values: usize,
    total: usize,
    /// Peak bytes while parsing, the body included.
    peak: usize,
    /// Peak bytes of each parse alone (the strict types, the order-preserving tree),
    /// the body not included.
    strict_peak: usize,
    ordered_peak: usize,
    /// Bytes the accepted request keeps.
    kept: usize,
    /// Bytes it keeps once its string tool-call arguments are decoded, as every
    /// format decodes them before rendering (`normalize_tool_call_arguments`, MiMo's),
    /// and the peak while they are.
    decoded: usize,
    decode_peak: usize,
}

fn measure(body: &str) -> Measured {
    let values = check_request_json(body.as_bytes())
        .expect("within the cap")
        .values;
    let total = total_values(body).expect("within the cap");
    let alone = |parse: &dyn Fn()| {
        let before = CURRENT.load(Ordering::SeqCst);
        PEAK.store(before, Ordering::SeqCst);
        parse();
        PEAK.load(Ordering::SeqCst) - before
    };
    let strict_peak = alone(&|| {
        drop(serde_json::from_str::<ChatCompletionRequest>(body).expect("a valid request"))
    });
    let ordered_peak = alone(&|| drop(json::parse(body).expect("valid JSON")));
    let before = CURRENT.load(Ordering::SeqCst);
    PEAK.store(before, Ordering::SeqCst);
    let request = parse_request(body.as_bytes(), "m").expect("a valid request");
    let kept = CURRENT.load(Ordering::SeqCst) - before;
    let peak = PEAK.load(Ordering::SeqCst) - before;
    PEAK.store(CURRENT.load(Ordering::SeqCst), Ordering::SeqCst);
    let mut input = ChatInput {
        messages: request.messages,
        tools: request.tools,
    };
    input
        .normalize_tool_call_arguments()
        .expect("arguments decode");
    let decoded = CURRENT.load(Ordering::SeqCst) - before;
    let decode_peak = PEAK.load(Ordering::SeqCst) - before;
    drop(input);
    Measured {
        body: body.len(),
        values,
        total,
        peak: peak + body.len(),
        strict_peak,
        ordered_peak,
        kept,
        decoded,
        decode_peak,
    }
}

/// Single-member objects nested 30 deep in a tool schema, as many as the value cap
/// leaves room for, and the user's message a long run of text with one trailing
/// escape filling the body to `size` bytes.
fn nested_then_text(size: usize) -> String {
    let one = format!("{}0{}", r#"{"":"#.repeat(30), "}".repeat(30));
    let payload = |n| format!("[{}]", repeated(&one, n));
    // The message's text is one value whatever its length.
    let n = most_within_cap(&|n| in_tool_schema(&payload(n)));
    let payload = payload(n);
    filled(size, &|t| in_tool_schema_after(t, &payload))
}

#[test]
fn the_densest_bodies_stay_within_the_read_and_admission_budgets() {
    let shapes: Vec<(&str, String)> = vec![
        (
            "one-member objects in a tool schema",
            at_cap(&|n| in_tool_schema(&format!("[{}]", repeated(r#"{"":0}"#, n)))),
        ),
        (
            "empty objects in a tool schema",
            at_cap(&|n| in_tool_schema(&format!("[{}]", repeated("{}", n)))),
        ),
        (
            "empty arrays in a tool schema",
            at_cap(&|n| in_tool_schema(&format!("[{}]", repeated("[]", n)))),
        ),
        (
            "nested arrays in a tool schema",
            at_cap(&|n| in_tool_schema(&format!("[{}]", repeated("[[[[[[[[0]]]]]]]]", n)))),
        ),
        (
            "single-element arrays nested 59 deep in a tool schema",
            at_cap(&|n| {
                let one = format!("{}0{}", "[".repeat(59), "]".repeat(59));
                in_tool_schema(&format!("[{}]", repeated(&one, n)))
            }),
        ),
        (
            "single-member objects nested 30 deep in a tool schema",
            at_cap(&|n| {
                let one = format!("{}0{}", r#"{"":"#.repeat(30), "}".repeat(30));
                in_tool_schema(&format!("[{}]", repeated(&one, n)))
            }),
        ),
        (
            "numbers in a tool schema",
            at_cap(&|n| in_tool_schema(&format!("[{}]", repeated("0", n)))),
        ),
        (
            "short strings in a tool schema",
            at_cap(&|n| in_tool_schema(&format!("[{}]", repeated(r#""""#, n)))),
        ),
        (
            "a wide object in a tool schema",
            at_cap(&|n| {
                let members: Vec<String> = (0..n).map(|i| format!(r#""{i:x}":0"#)).collect();
                in_tool_schema(&format!("{{{}}}", members.join(",")))
            }),
        ),
        (
            "minimal messages",
            at_cap(&|n| as_messages(&repeated(r#"{"role":"user"}"#, n))),
        ),
        (
            "text parts",
            at_cap(&|n| {
                as_messages(&format!(
                    r#"{{"role":"user","content":[{}]}}"#,
                    repeated(r#"{"type":"text","text":""}"#, n)
                ))
            }),
        ),
        (
            "tool calls",
            at_cap(&|n| {
                as_messages(&format!(
                    r#"{{"role":"assistant","tool_calls":[{}]}}"#,
                    repeated(r#"{"function":{"name":""}}"#, n)
                ))
            }),
        ),
        (
            "numbers in a tool call's string arguments",
            at_cap(&|n| in_string_arguments(&format!(r#"{{"a":[{}]}}"#, repeated("0", n)))),
        ),
        (
            "single-element arrays nested 59 deep in a tool call's string arguments",
            at_cap(&|n| {
                let one = format!("{}0{}", "[".repeat(59), "]".repeat(59));
                in_string_arguments(&format!(r#"{{"a":[{}]}}"#, repeated(&one, n)))
            }),
        ),
        (
            "long text",
            as_messages(&format!(
                r#"{{"role":"user","content":"{}"}}"#,
                "a".repeat(eidola_common::engine_protocol::MAX_REQUEST_BODY_BYTES - 64)
            )),
        ),
        (
            "escaped text",
            as_messages(&format!(
                r#"{{"role":"user","content":"{}"}}"#,
                "\\n".repeat((eidola_common::engine_protocol::MAX_REQUEST_BODY_BYTES - 64) / 2)
            )),
        ),
        (
            "long text, one trailing escape",
            filled(MAX_REQUEST_BODY_BYTES, &|t| {
                as_messages(&format!(r#"{{"role":"user","content":{}}}"#, quoted(t)))
            }),
        ),
        (
            "a long text part, one trailing escape",
            filled(MAX_REQUEST_BODY_BYTES, &|t| {
                as_messages(&format!(
                    r#"{{"role":"user","content":[{{"type":"text","text":{}}}]}}"#,
                    quoted(t)
                ))
            }),
        ),
        (
            "long reasoning, one trailing escape",
            filled(MAX_REQUEST_BODY_BYTES, &|t| {
                as_messages(&format!(
                    r#"{{"role":"user","content":"hi"}},{{"role":"assistant","content":"","reasoning_content":{}}},{{"role":"user","content":"go"}}"#,
                    quoted(t)
                ))
            }),
        ),
        (
            "a long string in a tool schema, one trailing escape",
            filled(MAX_REQUEST_BODY_BYTES, &|t| in_tool_schema(&quoted(t))),
        ),
        (
            "a long string in a tool call's string arguments",
            filled(MAX_REQUEST_BODY_BYTES, &|t| {
                in_string_arguments(&format!(r#"{{"a":{}}}"#, quoted(t)))
            }),
        ),
        (
            "nested objects at the value cap, then text with one trailing escape",
            nested_then_text(MAX_REQUEST_BODY_BYTES),
        ),
        (
            "nested objects at the value cap, then text with one trailing escape, at the \
             gateway's body cap",
            nested_then_text(GATEWAY_MAX_REQUEST_BODY_BYTES),
        ),
    ];
    // A per-byte budget cannot bound these: the read slot's budget before the value
    // cap was 96 times the body for the strict tree and 32 for the ordered one, and
    // nested one-member objects exceed it.
    let mut beyond_per_byte = false;
    // Every shape is measured before any bound is enforced, so one run reports them all.
    let mut over = Vec::new();
    macro_rules! check {
        ($ok:expr, $($why:tt)+) => {
            if !$ok {
                over.push(format!($($why)+));
            }
        };
    }
    for (name, body) in &shapes {
        let m = measure(body);
        beyond_per_byte |= m.strict_peak > 96 * m.body || m.ordered_peak > 32 * m.body;
        let read = read_slot_bytes(m.body as u64, m.values as u64);
        let kept = ordered_tree_bytes(m.body as u64, m.total as u64);
        let prepared = kept + m.body as u64 * PREPARED_PER_BODY_BYTE;
        println!(
            "{name}: {} bytes, {} values ({} decoded); peak {} ({:.1} per value), budget {read}; \
             strict {} ({:.2}x body), ordered {} ({:.2}x body); \
             kept {}, decoded {} (peak {}), budget {kept}",
            m.body,
            m.values,
            m.total,
            m.peak,
            m.peak as f64 / m.values as f64,
            m.strict_peak,
            m.strict_peak as f64 / m.body as f64,
            m.ordered_peak,
            m.ordered_peak as f64 / m.body as f64,
            m.kept,
            m.decoded,
            m.decode_peak,
        );
        check!(m.peak as u64 <= read, "{name}: peak {} > {read}", m.peak);
        // The strict tree is dropped before the order-preserving parse: the peak is
        // the larger parse's, not their sum.
        let one_tree = m.body + m.strict_peak.max(m.ordered_peak) + (64 << 10);
        check!(
            m.peak <= one_tree,
            "{name}: peak {} holds both trees (strict {}, ordered {})",
            m.peak,
            m.strict_peak,
            m.ordered_peak
        );
        check!(m.kept as u64 <= kept, "{name}: kept {} > {kept}", m.kept);
        check!(
            m.decoded as u64 <= kept,
            "{name}: decoded {} > {kept}",
            m.decoded
        );
        check!(
            m.decode_peak as u64 <= prepared,
            "{name}: decoding peaks at {} > {prepared}",
            m.decode_peak
        );
    }
    assert!(beyond_per_byte, "no shape exceeds the per-byte budget");

    // An items request is read within the same slot. Beside the messages and tools, as a
    // chat request's, it keeps its token lengths and the item it continues, each part of
    // its body once more.
    for (name, body) in &items_shapes() {
        let values = check_request_json(body.as_bytes())
            .expect("within the cap")
            .values;
        let before = CURRENT.load(Ordering::SeqCst);
        PEAK.store(before, Ordering::SeqCst);
        let request = items::parse_request(body.as_bytes(), "m").expect("a valid request");
        let kept = CURRENT.load(Ordering::SeqCst) - before;
        let peak = PEAK.load(Ordering::SeqCst) - before + body.len();
        drop(request);
        let read = read_slot_bytes(body.len() as u64, values as u64);
        let keeps = ordered_tree_bytes(body.len() as u64, values as u64) + body.len() as u64;
        println!(
            "{name}: {} bytes, {values} values; peak {peak} ({:.2}x body, {:.1} per value), \
             budget {read}; kept {kept}, budget {keeps}",
            body.len(),
            peak as f64 / body.len() as f64,
            peak as f64 / values as f64,
        );
        check!(peak as u64 <= read, "{name}: peak {peak} > {read}");
        check!(kept as u64 <= keeps, "{name}: kept {kept} > {keeps}");
    }

    // A tool costs the parse of its own text, not another of the input beside it.
    let asked = |body: &str| {
        let before = ASKED.load(Ordering::SeqCst);
        drop(items::parse_request(body.as_bytes(), "m").expect("a valid request"));
        ASKED.load(Ordering::SeqCst) - before
    };
    let item = format!(
        r#"{{"type":"message","role":"user","content":"{}"}}"#,
        "a".repeat(1 << 20)
    );
    let (without, with) = (asked(&as_input(&item)), asked(&in_both(&item, "{}")));
    check!(
        with < without + (16 << 10),
        "a small tool beside a long item: {with} bytes asked for, {without} without it"
    );

    // A refused body holds its read slot until the refusal is made: its parse, and the
    // refusal's message, stay within the same budget.
    let refused: Vec<(&str, String)> = vec![
        (
            "a long stop sequence, one trailing escape",
            filled(MAX_REQUEST_BODY_BYTES, &|t| {
                with_member(&format!(r#""stop":{}"#, quoted(t)))
            }),
        ),
        (
            "a long model, one trailing escape",
            filled(MAX_REQUEST_BODY_BYTES, &|t| {
                with_member(&format!(r#""model":{}"#, quoted(t))).replacen(r#""model":"m","#, "", 1)
            }),
        ),
    ];
    for (name, body) in &refused {
        let values = check_request_json(body.as_bytes())
            .expect("within the cap")
            .values;
        let before = CURRENT.load(Ordering::SeqCst);
        PEAK.store(before, Ordering::SeqCst);
        let err = parse_request(body.as_bytes(), "m").expect_err("refused");
        let peak = PEAK.load(Ordering::SeqCst) - before + body.len();
        drop(err);
        let read = read_slot_bytes(body.len() as u64, values as u64);
        println!(
            "{name}: {} bytes, refused; peak {peak} ({:.2}x body), budget {read}",
            body.len(),
            peak as f64 / body.len() as f64
        );
        check!(peak as u64 <= read, "{name}: peak {peak} > {read}");
    }

    assert!(over.is_empty(), "over budget:\n{}", over.join("\n"));

    // Values a string argument encodes count toward the cap: one past it is refused
    // before admission, however few the body's own.
    let over = in_string_arguments(&format!(
        r#"{{"a":[{}]}}"#,
        repeated("0", MAX_REQUEST_JSON_VALUES)
    ));
    assert!(check_request_json(over.as_bytes()).unwrap().values < 64);
    let err = parse_request(over.as_bytes(), "m").unwrap_err();
    assert!(
        matches!(&err, ApiError::InvalidRequest(m) if m.contains("string arguments")),
        "{err:?}"
    );

    // One value past the cap is refused before either parse allocates.
    let over = in_tool_schema(&format!("[{}]", repeated("0", MAX_REQUEST_JSON_VALUES)));
    let before = CURRENT.load(Ordering::SeqCst);
    PEAK.store(before, Ordering::SeqCst);
    let err = parse_request(over.as_bytes(), "m").unwrap_err();
    let peak = PEAK.load(Ordering::SeqCst) - before;
    assert!(
        matches!(&err, ApiError::InvalidRequest(m) if m.contains("JSON values")),
        "{err:?}"
    );
    assert!(peak < 4096, "the refusal allocated {peak} bytes");
}
