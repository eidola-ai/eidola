//! Muse output parsing takes work linear in its input: many messages, many arguments,
//! long texts, and control tokens that open nothing. Measured in bytes allocated, counted
//! by this binary's allocator, and by a time bound for a scan that allocates nothing.

#[path = "support/muse.rs"]
mod support;

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicUsize, Ordering};

use eidola_engine_chat::json;
use eidola_engine_chat::muse::{self, Begun, EncodeOptions, OutputParser};
use eidola_engine_chat::{PrefixedCallIds, StopCause};
use rustix::time::{ClockId, clock_gettime};
use support::{ids, tokenizer, written};

struct Counting;

static ALLOCATED: AtomicUsize = AtomicUsize::new(0);

// SAFETY: every call is forwarded unchanged to the system allocator.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        ALLOCATED.fetch_add(layout.size(), Ordering::Relaxed);
        // SAFETY: the caller's contract, passed on.
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY: the caller's contract, passed on.
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        ALLOCATED.fetch_add(new_size, Ordering::Relaxed);
        // SAFETY: the caller's contract, passed on.
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static ALLOCATOR: Counting = Counting;

/// Outputs of size `n`, by what there are many of.
fn shapes(n: usize) -> Vec<(&'static str, String)> {
    let call =
        "<atem:function_calls>\n<atem:invoke name=\"f\">\n</atem:invoke>\n</atem:function_calls>";
    let arguments: String = (0..n)
        .map(|i| format!("<atem:parameter name=\"p{i}\">{i}</atem:parameter>\n"))
        .collect();
    let invoke = "<atem:invoke name=\"f\">\n</atem:invoke>\n";
    let later = "<|start|>assistant to=f<|message|>";
    vec![
        (
            "calls",
            format!(
                " to=f<|message|>{call}{}",
                format!("<|eom|>{later}{call}").repeat(n)
            ),
        ),
        (
            "calls in a message",
            format!(" to=f<|message|>{}", invoke.repeat(n)),
        ),
        (
            "arguments",
            format!(
                " to=f<|message|>{}",
                call.replace("\">\n<", &format!("\">\n{arguments}<"))
            ),
        ),
        (
            "text",
            format!(" to=self<|message|>{}", "think about it, ".repeat(n)),
        ),
        (
            "headers in a text",
            format!(" to=self<|message|>a{}", " to=self<|message|>".repeat(n)),
        ),
        (
            "control tokens in a call",
            format!(" to=f<|message|>{}", "a <|message|>".repeat(n)),
        ),
        ("control tokens in a header", "<|eom|>a".repeat(n)),
        ("a header", " to=self".repeat(n)),
        (
            "tags left open",
            format!(" to=f<|message|>{}", "<atem:invoke name=\"f\">".repeat(n)),
        ),
        (
            "quoting",
            format!(
                " to=f<|message|><atem:invoke name=\"{}\">",
                "&amp;&".repeat(n)
            ),
        ),
    ]
}

/// This thread's CPU time in seconds, which a busy machine does not stretch.
fn cpu_seconds() -> f64 {
    let t = clock_gettime(ClockId::ThreadCPUTime);
    t.tv_sec as f64 + t.tv_nsec as f64 / 1e9
}

/// The bytes allocated and the time taken by reading `text`, ended by `cause`.
fn cost(text: &str, cause: StopCause) -> (usize, f64) {
    let t = tokenizer();
    let tools = json::parse(r#"[{"type": "function", "function": {"name": "f"}}]"#).unwrap();
    let prompt = muse::encode(&[], Some(&tools), &EncodeOptions::default()).unwrap();
    let begun = Begun::after(t, &prompt, &ids(&prompt));
    let schemas = muse::tool_schemas(Some(&tools)).unwrap();
    let mut parser =
        OutputParser::new(t, begun, Some(schemas), PrefixedCallIds("c".into())).unwrap();
    let ids = written(text, None);
    let (bytes, seconds) = (ALLOCATED.load(Ordering::Relaxed), cpu_seconds());
    for id in ids {
        parser.push_token(t, id).unwrap();
    }
    parser.finish(cause);
    (
        ALLOCATED.load(Ordering::Relaxed) - bytes,
        cpu_seconds() - seconds,
    )
}

#[test]
fn the_work_follows_the_output() {
    const N: usize = 2_000;
    for cause in [StopCause::EndOfSequence, StopCause::MaxTokens] {
        for ((name, small), (_, large)) in shapes(N).into_iter().zip(shapes(8 * N)) {
            let (small, _) = cost(&small, cause);
            let (large, seconds) = cost(&large, cause);
            assert!(
                large < 12 * small + (1 << 20),
                "{name}: {small} bytes, then {large}"
            );
            assert!(seconds < 20.0, "{name}: {seconds} s");
        }
    }
}
