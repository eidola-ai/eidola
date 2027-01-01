//! An item's text is read once: reading a request takes one copy of a long
//! text beside `serde_json`'s own, however the item's members are ordered,
//! which is what a node's preparation slot counts
//! (`eidola_common::engine_deployment::read_slot_bytes`). Grouping it into
//! chat messages, holding it to a format's rules and pricing it take none. A
//! counting allocator measures each, so this binary holds one test.

#![cfg(feature = "chat-request")]

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicUsize, Ordering};

use eidola_common::items::{Request, chat_messages, check, check_prompt, prompt_tokens};
use eidola_common::prompt_rules::PromptFormat;

struct Counting;

static CURRENT: AtomicUsize = AtomicUsize::new(0);
static PEAK: AtomicUsize = AtomicUsize::new(0);

fn grew(by: usize) {
    let now = CURRENT.fetch_add(by, Ordering::SeqCst) + by;
    PEAK.fetch_max(now, Ordering::SeqCst);
}

unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        grew(layout.size());
        unsafe { System.alloc(layout) }
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) };
        CURRENT.fetch_sub(layout.size(), Ordering::SeqCst);
    }
}

#[global_allocator]
static ALLOC: Counting = Counting;

/// The most `f` held at once beyond what was held before it.
fn peak<T>(f: impl FnOnce() -> T) -> (T, usize) {
    let before = CURRENT.load(Ordering::SeqCst);
    PEAK.store(before, Ordering::SeqCst);
    let out = f();
    (out, PEAK.load(Ordering::SeqCst) - before)
}

#[test]
fn a_long_text_is_read_once_and_copied_nowhere_after() {
    const TEXT: usize = 8 << 20;
    const SLACK: usize = 64 << 10;
    let text = "x".repeat(TEXT);
    // What a string takes on its own.
    let quoted = format!("\"{text}\"");
    let (_, alone) = peak(|| serde_json::from_str::<String>(&quoted).unwrap());

    let user = r#"{"type":"message","role":"user","content":"q"}"#;
    for item in [
        format!(r#"{{"type":"message","role":"user","content":"{text}"}}"#),
        format!(r#"{{"content":"{text}","role":"user","type":"message"}}"#),
        format!(
            r#"{{"content":[{{"text":"{text}","type":"text"}}],"role":"user","type":"message"}}"#
        ),
        format!(r#"{{"content":"{text}","type":"reasoning"}}"#),
        format!(
            r#"{{"arguments":"{{\"a\":\"{text}\"}}","call_id":"1","name":"f","type":"function_call"}}"#
        ),
        format!(r#"{{"output":"{text}","call_id":"1","type":"function_call_output"}}"#),
    ] {
        let shape = &item[..40];
        let body = format!(r#"{{"model":"m","input":[{user},{item},{user}]}}"#);
        let (request, read) = peak(|| serde_json::from_str::<Request>(&body).unwrap());
        // An escaped text also passes through `serde_json`'s scratch buffer,
        // which grows by doubling.
        let copies = if item.contains('\\') { 4 } else { 1 };
        assert!(
            read <= alone * copies + SLACK,
            "{shape}: {read} for a text of {alone}"
        );

        let ((), used) = peak(|| {
            check(&request, 1).unwrap();
            assert_eq!(chat_messages(&request.input).len(), 3);
            prompt_tokens(&request.input, None);
        });
        assert!(used <= SLACK, "{shape}: {used}");
        // A call's arguments are decoded by a format's rule, so only texts are
        // held to nothing.
        if !shape.contains("arguments") {
            let ((), used) = peak(|| {
                check_prompt(PromptFormat::DeepSeekV41, &request.input, None, None).unwrap();
            });
            assert!(used <= SLACK, "{shape}: {used}");
        }
    }
}
