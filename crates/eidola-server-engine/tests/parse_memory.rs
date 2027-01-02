//! The host memory a request's parse takes, measured.
//!
//! `items::parse_request` holds the body with its strict parse, then with the
//! conversation it groups out of it, then with an order-preserving parse of its tools (the
//! strict tree dropped first). `eidola_common::engine_deployment::read_slot_bytes` is what a deployment's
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
    check_arguments_texts, check_request_json,
};
use eidola_common::items::{Request, TokenLengths};
use eidola_engine_chat::ChatInput;
use eidola_server_engine::error::ApiError;
use eidola_server_engine::items::{conversation, parse_request};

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

/// `n` copies of `item`, comma-separated.
fn repeated(item: &str, n: usize) -> String {
    vec![item; n].join(",")
}

/// `wrap` at the largest count that parses, the values string arguments encode counted.
fn most(wrap: &dyn Fn(usize) -> String) -> String {
    let taken = |body: &str| parse_request(body.as_bytes(), "m").is_ok();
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
}

/// `text` as a JSON string.
fn quoted(text: &str) -> String {
    serde_json::to_string(text).expect("a string serializes")
}

/// A request whose `input` is `items`.
fn as_input(items: &str) -> String {
    format!(r#"{{"model":"m","input":[{items}]}}"#)
}

/// A request whose one tool's `parameters` is `payload`.
fn in_tool_schema(payload: &str) -> String {
    format!(
        r#"{{"model":"m","input":[{{"type":"message","role":"user","content":"hi"}}],"tools":[{{"type":"function","name":"f","parameters":{payload}}}]}}"#
    )
}

/// A request whose `input` is `items`, with one tool whose `parameters` is
/// `payload`.
fn in_both(items: &str, payload: &str) -> String {
    format!(
        r#"{{"model":"m","input":[{items}],"tools":[{{"type":"function","name":"f","parameters":{payload}}}]}}"#
    )
}

/// A request whose history holds one call with `arguments` as the string `text`.
fn in_string_arguments(text: &str) -> String {
    let text = quoted(text);
    as_input(&format!(
        r#"{{"type":"function_call","call_id":"c","name":"f","arguments":{text}}},{{"type":"function_call_output","call_id":"c","output":"x"}}"#
    ))
}

/// The body's values, and with those its past calls' arguments encode.
fn values_of(body: &str) -> (usize, usize) {
    let values = check_request_json(body.as_bytes())
        .expect("within the cap")
        .values;
    let parsed: serde_json::Value = serde_json::from_str(body).expect("valid JSON");
    let items = parsed["input"].as_array().expect("an input").iter();
    let arguments = items.filter_map(|item| item["arguments"].as_str());
    let total = check_arguments_texts(values, arguments).expect("within the cap");
    (values, total)
}

/// The densest and the costliest requests.
fn shapes() -> Vec<(&'static str, String)> {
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
                    r#"{"type":"function_call","call_id":"","name":"","arguments":"{}"}"#,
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
            "arrays nested 59 deep in a tool schema",
            most(&|n| in_tool_schema(&nested(n))),
        ),
        (
            "one-member objects in a tool schema",
            most(&|n| in_tool_schema(&format!("[{}]", repeated(r#"{"":0}"#, n)))),
        ),
        (
            "objects nested 30 deep in a tool schema",
            most(&|n| in_tool_schema(&format!("[{}]", repeated(&nested_object(), n)))),
        ),
        (
            "empty objects in a tool schema",
            most(&|n| in_tool_schema(&format!("[{}]", repeated("{}", n)))),
        ),
        (
            "empty arrays in a tool schema",
            most(&|n| in_tool_schema(&format!("[{}]", repeated("[]", n)))),
        ),
        (
            "numbers in a tool schema",
            most(&|n| in_tool_schema(&format!("[{}]", repeated("0", n)))),
        ),
        (
            "short strings in a tool schema",
            most(&|n| in_tool_schema(&format!("[{}]", repeated(r#""""#, n)))),
        ),
        (
            "a wide object in a tool schema",
            most(&|n| {
                let members: Vec<String> = (0..n).map(|i| format!(r#""{i:x}":0"#)).collect();
                in_tool_schema(&format!("{{{}}}", members.join(",")))
            }),
        ),
        (
            "arrays nested 59 deep in a call item's arguments",
            most(&|n| in_string_arguments(&format!(r#"{{"a":{}}}"#, nested(n)))),
        ),
        (
            "escaped text",
            as_input(&format!(
                r#"{{"type":"message","role":"user","content":"{}"}}"#,
                "\\n".repeat((MAX_REQUEST_BODY_BYTES - 128) / 2)
            )),
        ),
        (
            "a long text part, one trailing escape",
            long(&|t| {
                as_input(&format!(
                    r#"{{"type":"message","role":"user","content":[{{"type":"text","text":{}}}]}}"#,
                    quoted(t)
                ))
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
        (
            "numbers in a call item's arguments",
            most(&|n| in_string_arguments(&format!(r#"{{"a":[{}]}}"#, repeated("0", n)))),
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
            "a long item before an unfinished one, one trailing escape",
            long(&|t| {
                as_input(&format!(
                    r#"{{"type":"message","role":"user","content":"hi"}},{{"type":"reasoning","content":{}}},{{"type":"unfinished","content":""}}"#,
                    quoted(t)
                ))
            }),
        ),
        (
            "minimal call items before an unfinished one",
            most(&|n| {
                as_input(&format!(
                    r#"{},{{"type":"unfinished","content":""}}"#,
                    repeated(
                        r#"{"type":"function_call","call_id":"","name":"","arguments":"{}"}"#,
                        n
                    )
                ))
            }),
        ),
        (
            "a long string in a tool schema, one trailing escape",
            long(&|t| in_tool_schema(&quoted(t))),
        ),
        (
            "a long string in a call item's arguments",
            long(&|t| in_string_arguments(&format!(r#"{{"a":{}}}"#, quoted(t)))),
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
    /// Peak bytes of the strict parse alone, the body not included.
    strict_peak: usize,
    /// Bytes the accepted request keeps, with what its answer is checked with.
    kept: usize,
    /// Bytes it keeps once its string tool-call arguments are decoded, as every
    /// format decodes them before rendering (`normalize_tool_call_arguments`, MiMo's),
    /// and the peak while they are.
    decoded: usize,
    decode_peak: usize,
}

fn measure(body: &str) -> Measured {
    let (values, total) = values_of(body);
    let before = CURRENT.load(Ordering::SeqCst);
    PEAK.store(before, Ordering::SeqCst);
    drop(serde_json::from_str::<Request>(body).expect("a valid request"));
    let strict_peak = PEAK.load(Ordering::SeqCst) - before;
    let before = CURRENT.load(Ordering::SeqCst);
    PEAK.store(before, Ordering::SeqCst);
    let (request, answer_of) = parse_request(body.as_bytes(), "m").expect("a valid request");
    let kept = CURRENT.load(Ordering::SeqCst) - before;
    let peak = PEAK.load(Ordering::SeqCst) - before;
    PEAK.store(CURRENT.load(Ordering::SeqCst), Ordering::SeqCst);
    let chat = conversation(request.items);
    let mut input = ChatInput {
        messages: chat.messages,
        tools: request.tools,
    };
    input
        .normalize_tool_call_arguments()
        .expect("arguments decode");
    let decoded = CURRENT.load(Ordering::SeqCst) - before;
    let decode_peak = PEAK.load(Ordering::SeqCst) - before;
    drop((input, chat.turns, chat.unfinished, answer_of));
    Measured {
        body: body.len(),
        values,
        total,
        peak: peak + body.len(),
        strict_peak,
        kept,
        decoded,
        decode_peak,
    }
}

/// Single-member objects nested 30 deep.
fn nested_object() -> String {
    format!("{}0{}", r#"{"":"#.repeat(30), "}".repeat(30))
}

/// [`nested_object`]s in a tool schema, as many as the value cap leaves room for, and the
/// user's message a long run of text with one trailing escape filling the body to `size`
/// bytes.
fn nested_then_text(size: usize) -> String {
    let at_cap = most(&|n| in_tool_schema(&format!("[{}]", repeated(&nested_object(), n))));
    // The message's text is one value whatever its length.
    filled(size, &|t| {
        at_cap.replacen(
            r#""content":"hi""#,
            &format!(r#""content":{}"#, quoted(t)),
            1,
        )
    })
}

#[test]
fn the_densest_bodies_stay_within_the_read_and_admission_budgets() {
    // The strict tree past 96 times its body: a per-byte budget cannot bound it.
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
    for (name, body) in &shapes() {
        let m = measure(body);
        beyond_per_byte |= m.strict_peak > 96 * m.body;
        let read = read_slot_bytes(m.body as u64, m.values as u64);
        // Its messages and tools; and its token lengths and the item it continues, each a
        // part of its body once more.
        let tree = ordered_tree_bytes(m.body as u64, m.total as u64);
        let keeps = tree + m.body as u64;
        let prepared = tree + m.body as u64 * PREPARED_PER_BODY_BYTE;
        println!(
            "{name}: {} bytes, {} values ({} decoded); peak {} ({:.2}x body, {:.1} per value), \
             budget {read}; strict {} ({:.2}x body); kept {}, decoded {} (peak {}), budget {keeps}",
            m.body,
            m.values,
            m.total,
            m.peak,
            m.peak as f64 / m.body as f64,
            m.peak as f64 / m.values as f64,
            m.strict_peak,
            m.strict_peak as f64 / m.body as f64,
            m.kept,
            m.decoded,
            m.decode_peak,
        );
        check!(m.peak as u64 <= read, "{name}: peak {} > {read}", m.peak);
        check!(m.kept as u64 <= keeps, "{name}: kept {} > {keeps}", m.kept);
        check!(
            m.decoded as u64 <= keeps,
            "{name}: decoded {} > {keeps}",
            m.decoded
        );
        check!(
            m.decode_peak as u64 <= prepared,
            "{name}: decoding peaks at {} > {prepared}",
            m.decode_peak
        );
    }
    assert!(beyond_per_byte, "no shape exceeds the per-byte budget");

    // A tool costs the parse of its own text, not another of the input beside it.
    let asked = |body: &str| {
        let before = ASKED.load(Ordering::SeqCst);
        drop(parse_request(body.as_bytes(), "m").expect("a valid request"));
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
                format!(
                    r#"{{"model":"m","input":[{{"type":"message","role":"user","content":"hi"}}],"stop":{}}}"#,
                    quoted(t)
                )
            }),
        ),
        (
            "a long model, one trailing escape",
            filled(MAX_REQUEST_BODY_BYTES, &|t| {
                format!(
                    r#"{{"model":{},"input":[{{"type":"message","role":"user","content":"hi"}}]}}"#,
                    quoted(t)
                )
            }),
        ),
    ];
    for (name, body) in &refused {
        let values = check_request_json(body.as_bytes())
            .expect("within the cap")
            .values;
        let before = CURRENT.load(Ordering::SeqCst);
        PEAK.store(before, Ordering::SeqCst);
        let err = parse_request(body.as_bytes(), "m").err().expect("refused");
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
    let err = parse_request(over.as_bytes(), "m").err().expect("refused");
    assert!(
        matches!(&err, ApiError::InvalidRequest(m) if m.contains("its calls' arguments")),
        "{err:?}"
    );

    // One value past the cap is refused before either parse allocates.
    let over = in_tool_schema(&format!("[{}]", repeated("0", MAX_REQUEST_JSON_VALUES)));
    let before = CURRENT.load(Ordering::SeqCst);
    PEAK.store(before, Ordering::SeqCst);
    let err = parse_request(over.as_bytes(), "m").err().expect("refused");
    let peak = PEAK.load(Ordering::SeqCst) - before;
    assert!(
        matches!(&err, ApiError::InvalidRequest(m) if m.contains("JSON values")),
        "{err:?}"
    );
    assert!(peak < 4096, "the refusal allocated {peak} bytes");
}
