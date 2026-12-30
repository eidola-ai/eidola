//! Qwen4 output parsing and tokenization take work linear (BPE merging: `n log
//! n`) in their input: many blocks, many parameters in one call, one long
//! word.
//!
//! The parser's measure is bytes allocated, counted by this binary's
//! allocator, as in `mimo_linear_parsing.rs`; time bounds catch a scan that
//! allocates nothing.

#[path = "support/qwen4.rs"]
mod support;

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicUsize, Ordering};

use eidola_engine_chat::PrefixedCallIds;
use eidola_engine_chat::json;
use eidola_engine_chat::qwen4::{OutputParser, tool_schemas};
use rustix::time::{ClockId, clock_gettime};
use support::tokenizer;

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

const CALL_START: u32 = 248058;
const CALL_END: u32 = 248059;

/// The three shapes at size `n` as ids, each with the calls it holds.
fn shapes(n: usize) -> [(Vec<u32>, usize); 3] {
    let t = tokenizer();
    let text = |s: &str| t.encode_ordinary(s).unwrap();
    let call = [
        vec![CALL_START],
        text("\n<function=run>\n<parameter=cmd>\nls\n</parameter>\n</function>\n"),
        vec![CALL_END],
    ]
    .concat();
    let blocks = [call.repeat(n), text("\n")].concat();
    let parameters: String = (0..n)
        .map(|i| format!("<parameter=p{i}>\n{i}\n</parameter>\n"))
        .collect();
    let parameters = [
        vec![CALL_START],
        text(&format!("\n<function=run>\n{parameters}</function>\n")),
        vec![CALL_END],
    ]
    .concat();
    let reasoning = text(&"think about it, ".repeat(n));
    [(blocks, n), (parameters, 1), (reasoning, 0)]
}

/// This thread's CPU time in seconds, which a busy machine does not stretch.
fn cpu_seconds() -> f64 {
    let t = clock_gettime(ClockId::ThreadCPUTime);
    t.tv_sec as f64 + t.tv_nsec as f64 / 1e9
}

/// Bytes allocated and CPU seconds spent parsing `ids`.
fn parsing(ids: &[u32], calls: usize) -> (usize, f64) {
    let t = tokenizer();
    let schemas = tool_schemas(Some(&json::parse(r#"[{"name": "run"}]"#).unwrap())).unwrap();
    let mut parser =
        OutputParser::new(t, false, Some(schemas), PrefixedCallIds("c".into())).unwrap();
    let before = ALLOCATED.load(Ordering::Relaxed);
    let start = cpu_seconds();
    let mut emitted = 0;
    for &id in ids {
        emitted += parser.push_token(t, id).unwrap().tool_calls.len();
    }
    emitted += parser
        .finish(eidola_engine_chat::StopCause::EndOfSequence)
        .0
        .tool_calls
        .len();
    let seconds = cpu_seconds() - start;
    assert_eq!(emitted, calls);
    (ALLOCATED.load(Ordering::Relaxed) - before, seconds)
}

// The only parsing test in this binary; the tokenizer test runs after it.
#[test]
fn parsing_and_tokenizing_are_linear() {
    tokenizer();
    let (small, large) = (shapes(1_000), shapes(16_000));
    for (shape, ((small, small_calls), (large, large_calls))) in
        small.iter().zip(&large).enumerate()
    {
        let (small_bytes, _) = parsing(small, *small_calls);
        let (large_bytes, seconds) = parsing(large, *large_calls);
        assert!(
            large_bytes < small_bytes * 32,
            "shape {shape}: {small_bytes} -> {large_bytes} bytes"
        );
        assert!(seconds < 5.0, "shape {shape}: {seconds} s");
        println!("shape {shape}: {small_bytes} -> {large_bytes} bytes, {seconds:.3} s");
    }

    // One piece of 256 KiB that BPE merges, and one it barely can.
    for word in ["a".repeat(1 << 18), "ʘ\u{301}".repeat(1 << 16)] {
        let start = cpu_seconds();
        let ids = tokenizer().encode_ordinary(&word).unwrap();
        let seconds = cpu_seconds() - start;
        assert_eq!(tokenizer().decode(&ids).unwrap(), word);
        assert!(seconds < 10.0, "{} ids: {seconds} s", ids.len());
        println!("{} bytes, {} ids: {seconds:.3} s", word.len(), ids.len());
    }
}
