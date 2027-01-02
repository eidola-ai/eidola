//! The memory request bodies take while they arrive in small pieces,
//! measured.
//!
//! The body budgets count a body at the length it declares. Bodies here are
//! served over real connections and sent a few bytes per TCP segment, as a
//! slow or hostile client would, and a counting global allocator measures
//! what the gateway holds while they are unfinished: it must stay near what
//! they declare, however many segments carried them. This binary holds one
//! test, so nothing else allocates while it measures.

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;

use eidola_server_gateway::body::LoggedJson;
use tokio::io::{AsyncReadExt, AsyncWriteExt};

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

/// Small bodies, and large ones (past the ungated size, each counted against
/// the large bodies' budget), sent at once.
const SMALL: usize = 14;
const SMALL_BYTES: usize = 64 * 1024;
const LARGE: usize = 24;
const LARGE_BYTES: usize = eidola_server_gateway::UNGATED_REQUEST_BODY_BYTES + 1;
/// What each body sends before it is measured: this many segments of this
/// many bytes, well past the connection's first read buffer (which the
/// first few kilobytes share).
const SEGMENTS: usize = 512;
const SEGMENT_BYTES: usize = 64;
/// What a connection may take beyond its body: hyper's read and write
/// buffers, the connection's task and the request's head.
const PER_CONNECTION: usize = 128 * 1024;

/// A JSON string `len` bytes long.
fn body(len: usize) -> Vec<u8> {
    let mut body = vec![b'x'; len];
    body[0] = b'"';
    body[len - 1] = b'"';
    body
}

/// Send `body`'s head and its first `SEGMENTS` segments, one at a time.
async fn trickle(
    addr: std::net::SocketAddr,
    body: &[u8],
    sent: &tokio::sync::Barrier,
) -> tokio::net::TcpStream {
    let mut stream = tokio::net::TcpStream::connect(addr).await.unwrap();
    stream.set_nodelay(true).unwrap();
    let head = format!(
        "POST /body HTTP/1.1\r\nhost: {addr}\r\ncontent-type: application/json\r\ncontent-length: {}\r\n\r\n",
        body.len()
    );
    stream.write_all(head.as_bytes()).await.unwrap();
    for segment in body[..SEGMENTS * SEGMENT_BYTES].chunks(SEGMENT_BYTES) {
        stream.write_all(segment).await.unwrap();
        tokio::time::sleep(Duration::from_millis(1)).await;
    }
    sent.wait().await;
    stream
}

/// **A body costs what it declares, however it arrives.** Bodies sent a few
/// bytes per segment, the head of each read but none finished, hold no more
/// than their declared lengths and a connection's own buffers; each is then
/// read whole.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn bodies_sent_in_small_pieces_cost_what_they_declare() {
    async fn read(LoggedJson(_): LoggedJson<serde_json::Value>) -> &'static str {
        "ok"
    }
    let app = axum::Router::new().route("/body", axum::routing::post(read));
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });

    let small = std::sync::Arc::new(body(SMALL_BYTES));
    let large = std::sync::Arc::new(body(LARGE_BYTES));
    let bodies: Vec<_> = std::iter::repeat_n(small, SMALL)
        .chain(std::iter::repeat_n(large, LARGE))
        .collect();
    let declared: usize = bodies.iter().map(|b| b.len()).sum();
    let allowed = declared + bodies.len() * PER_CONNECTION;

    // Settle the runtime's and the allocator's own first allocations.
    tokio::time::sleep(Duration::from_millis(100)).await;
    let baseline = CURRENT.load(Ordering::SeqCst);
    PEAK.store(baseline, Ordering::SeqCst);

    let sent = std::sync::Arc::new(tokio::sync::Barrier::new(bodies.len() + 1));
    let senders: Vec<_> = bodies
        .iter()
        .map(|body| {
            let (body, sent) = (body.clone(), sent.clone());
            tokio::spawn(async move {
                let mut stream = trickle(addr, &body, &sent).await;
                // Measured: now the rest, at once.
                sent.wait().await;
                stream
                    .write_all(&body[SEGMENTS * SEGMENT_BYTES..])
                    .await
                    .unwrap();
                let mut answer = [0u8; 12];
                stream.read_exact(&mut answer).await.unwrap();
                answer
            })
        })
        .collect();
    sent.wait().await;
    // Let the server read what was sent.
    tokio::time::sleep(Duration::from_millis(200)).await;
    let held = CURRENT.load(Ordering::SeqCst).saturating_sub(baseline);
    let peak = PEAK.load(Ordering::SeqCst).saturating_sub(baseline);
    sent.wait().await;
    for sender in senders {
        assert_eq!(
            &sender.await.unwrap(),
            b"HTTP/1.1 200",
            "every body is read whole"
        );
    }

    let mib = |b: usize| b as f64 / (1024.0 * 1024.0);
    eprintln!(
        "{} bodies declaring {:.1} MiB, {SEGMENTS} segments of {SEGMENT_BYTES} B each sent: \
         {:.1} MiB held, {:.1} MiB at the peak (allowed {:.1} MiB)",
        bodies.len(),
        mib(declared),
        mib(held),
        mib(peak),
        mib(allowed),
    );
    assert!(
        peak <= allowed,
        "unfinished bodies took {:.1} MiB at their peak, past the {:.1} MiB they declare \
         and their connections' buffers",
        mib(peak),
        mib(allowed),
    );
}
