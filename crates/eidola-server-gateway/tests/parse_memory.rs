//! The host memory a paid request takes before any spend is verified,
//! measured.
//!
//! The gateway holds a body with its strict parse (`Validated`) while
//! it refuses what a node would refuse: the node's subset, and the prompt
//! rules of the model's format, which read the conversation from the bytes
//! as the node does. A counting global allocator measures the peak over the
//! densest shapes a body within the JSON value cap can take, and each must
//! stay within what one read slot is budgeted
//! (`eidola_common::engine_deployment::read_slot_bytes`). This binary holds
//! one test, so nothing else allocates while it measures.

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicUsize, Ordering};

use eidola_common::architecture::Architecture;
use eidola_common::engine_deployment::read_slot_bytes;
use eidola_common::engine_protocol::{
    GATEWAY_MAX_REQUEST_BODY_BYTES, MAX_REQUEST_JSON_VALUES, check_request_json,
};
use eidola_server_gateway::engine_router::subset;
use eidola_server_gateway::engine_trust::protocol::{ValidatedItems, ValidatedRequest};

struct Counting;

static CURRENT: AtomicUsize = AtomicUsize::new(0);
static PEAK: AtomicUsize = AtomicUsize::new(0);

unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let p = unsafe { System.alloc(layout) };
        if !p.is_null() {
            let now = CURRENT.fetch_add(layout.size(), Ordering::SeqCst) + layout.size();
            PEAK.fetch_max(now, Ordering::SeqCst);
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

const HEAD: &str = r#""model":"m","stream":true,"stream_options":{"include_usage":true}"#;

/// A request whose one tool's `parameters` is `payload`.
fn in_tool_schema(payload: &str) -> String {
    format!(
        r#"{{{HEAD},"messages":[{{"role":"user","content":"hi"}}],"tools":[{{"type":"function","function":{{"name":"f","parameters":{payload}}}}}]}}"#
    )
}

/// A request whose `messages` are `items`.
fn as_messages(items: &str) -> String {
    format!(r#"{{{HEAD},"messages":[{items}]}}"#)
}

/// A request whose history holds one tool call with `arguments` as the object
/// `payload`.
fn in_object_arguments(payload: &str) -> String {
    as_messages(&format!(
        r#"{{"role":"user","content":"hi"}},{{"role":"assistant","content":null,"tool_calls":[{{"id":"c","type":"function","function":{{"name":"f","arguments":{payload}}}}}]}},{{"role":"tool","tool_call_id":"c","content":"x"}}"#
    ))
}

fn repeated(item: &str, n: usize) -> String {
    vec![item; n].join(",")
}

/// `wrap(n)` for the largest `n` within the value cap and the body cap.
fn at_cap(wrap: &dyn Fn(usize) -> String) -> String {
    let fits = |n| {
        let body = wrap(n);
        body.len() <= GATEWAY_MAX_REQUEST_BODY_BYTES && check_request_json(body.as_bytes()).is_ok()
    };
    let (mut lo, mut hi) = (1usize, MAX_REQUEST_JSON_VALUES);
    while lo < hi {
        let mid = (lo + hi).div_ceil(2);
        if fits(mid) { lo = mid } else { hi = mid - 1 }
    }
    wrap(lo)
}

#[test]
fn the_densest_bodies_stay_within_a_read_slot_before_any_spend() {
    let nested = format!("{}0{}", r#"{"":"#.repeat(30), "}".repeat(30));
    let deep = format!("{}0{}", "[".repeat(59), "]".repeat(59));
    let shapes: Vec<(&str, String)> = vec![
        (
            "one-member objects nested 30 deep in a tool schema",
            at_cap(&|n| in_tool_schema(&format!("[{}]", repeated(&nested, n)))),
        ),
        (
            "single-element arrays nested 59 deep in a tool schema",
            at_cap(&|n| in_tool_schema(&format!("[{}]", repeated(&deep, n)))),
        ),
        (
            "one-member objects nested 30 deep in a tool call's object arguments",
            at_cap(&|n| in_object_arguments(&format!(r#"{{"a":[{}]}}"#, repeated(&nested, n)))),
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
                    r#"{{"role":"assistant","tool_calls":[{}]}},{{"role":"user","content":"q"}}"#,
                    repeated(r#"{"function":{"name":""}}"#, n)
                ))
            }),
        ),
        (
            "long text",
            as_messages(&format!(
                r#"{{"role":"user","content":"{}\n"}}"#,
                "a".repeat(GATEWAY_MAX_REQUEST_BODY_BYTES - 200)
            )),
        ),
    ];
    let items = |input: &str, tools: &str| format!(r#"{{"model":"m","input":[{input}]{tools}}}"#);
    let asks = r#"{"type":"message","role":"user","content":"hi"}"#;
    let items_shapes: Vec<(&str, String)> = vec![
        (
            "items: one-member objects nested 30 deep in a tool schema",
            at_cap(&|n| {
                let tools = format!(
                    r#","tools":[{{"type":"function","name":"f","parameters":{{"a":[{}]}}}}]"#,
                    repeated(&nested, n)
                );
                items(asks, &tools)
            }),
        ),
        (
            "items: minimal messages",
            at_cap(&|n| {
                items(
                    &repeated(r#"{"type":"message","role":"user","content":""}"#, n),
                    "",
                )
            }),
        ),
        (
            "items: reasoning with token lengths",
            at_cap(&|n| {
                let item = r#"{"type":"reasoning","content":"a","tokens":"B"}"#;
                items(&format!("{},{asks}", repeated(item, n)), "")
            }),
        ),
        (
            "items: calls",
            at_cap(&|n| {
                let item = r#"{"type":"function_call","call_id":"","name":"","arguments":""}"#;
                items(&format!("{},{asks}", repeated(item, n)), "")
            }),
        ),
        (
            "items: text parts",
            at_cap(&|n| {
                let parts = repeated(r#"{"type":"text","text":""}"#, n);
                items(
                    &format!(r#"{{"type":"message","role":"user","content":[{parts}]}}"#),
                    "",
                )
            }),
        ),
        (
            "items: long text",
            items(
                &format!(
                    r#"{{"type":"message","role":"user","content":"{}\n"}}"#,
                    "a".repeat(GATEWAY_MAX_REQUEST_BODY_BYTES - 200)
                ),
                "",
            ),
        ),
    ];
    let mut over = Vec::new();
    for (name, body) in shapes.iter().chain(&items_shapes) {
        let values = check_request_json(body.as_bytes())
            .expect("within the cap")
            .values;
        let raw = bytes::Bytes::from(body.clone().into_bytes());
        let before = CURRENT.load(Ordering::SeqCst);
        PEAK.store(before, Ordering::SeqCst);
        let architectures = [Architecture::Qwen35Dense2B, Architecture::DeepSeekV41Flash];
        if name.starts_with("items") {
            let validated = ValidatedItems::from_bytes(raw.clone()).expect("the type reads it");
            drop(raw);
            let _ = subset::check_items(&validated);
            for architecture in architectures {
                let _ = subset::check_items_prompt(&validated, architecture);
            }
        } else {
            let mut validated =
                ValidatedRequest::from_bytes(raw.clone()).expect("the type reads it");
            drop(raw);
            let _ = subset::check(&validated);
            for architecture in architectures {
                let _ = subset::check_prompt(&mut validated, architecture);
            }
        }
        let peak = PEAK.load(Ordering::SeqCst) - before + body.len();
        let budget = read_slot_bytes(body.len() as u64, values as u64);
        println!(
            "{name}: {} bytes, {values} values; peak {peak} ({:.1} per value), budget {budget}",
            body.len(),
            peak as f64 / values as f64,
        );
        if peak as u64 > budget {
            over.push(format!("{name}: peak {peak} > {budget}"));
        }
    }
    assert!(over.is_empty(), "{over:#?}");
}
