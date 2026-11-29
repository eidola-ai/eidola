//! Running Turso's futures from Arti's synchronous `Store` trait.
//!
//! Arti calls its directory store synchronously, under a `std::sync::Mutex`,
//! from async code on whatever thread is polling it (a tokio worker, usually).
//! Turso's API is async. [`run`] bridges the two by polling the future on the
//! calling thread until it is ready, parking the thread between polls.
//!
//! This is sound here because of what Turso's futures are: on a file-backed
//! database they are driven entirely by being polled. Each poll steps the
//! statement and runs any pending I/O itself (`TursoStatement::run_io`), and
//! the platform I/O on macOS and Linux performs `pread`/`pwrite` inline, so a
//! future that returns `Pending` has already arranged its own wake-up (an
//! I/O completion, or Turso's busy handler, which wakes before it asks to
//! sleep). Nothing it waits for needs a reactor, a timer or another task, so
//! blocking the calling thread cannot deadlock it, and no runtime is entered,
//! so there is nothing to panic about nesting. The cost is the one Arti's own
//! SQLite store pays: the calling worker is blocked for the duration of the
//! disk operation.
//!
//! The park is bounded ([`REPOLL`]) as a backstop, so that a missed wake-up
//! would cost a short delay rather than a hung worker.

use std::future::Future;
use std::pin::pin;
use std::sync::Arc;
use std::task::{Context, Poll, Wake, Waker};
use std::thread::{self, Thread};
use std::time::Duration;

/// The longest the driver parks before polling again without a wake-up.
const REPOLL: Duration = Duration::from_millis(20);

/// Wakes the thread that is blocked in [`run`].
struct ThreadWaker(Thread);

impl Wake for ThreadWaker {
    fn wake(self: Arc<Self>) {
        self.0.unpark();
    }

    fn wake_by_ref(self: &Arc<Self>) {
        self.0.unpark();
    }
}

/// Poll `future` to completion on the calling thread.
///
/// Only for futures that drive themselves when polled (see the module
/// documentation): a future that waits on a runtime's reactor would never
/// complete here.
pub(crate) fn run<F: Future>(future: F) -> F::Output {
    let mut future = pin!(future);
    let waker = Waker::from(Arc::new(ThreadWaker(thread::current())));
    let mut cx = Context::from_waker(&waker);
    loop {
        if let Poll::Ready(output) = future.as_mut().poll(&mut cx) {
            return output;
        }
        thread::park_timeout(REPOLL);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A future that is pending until another thread wakes it.
    #[test]
    fn completes_on_a_wake_from_another_thread() {
        let (tx, rx) = std::sync::mpsc::channel::<Waker>();
        let ready = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let flag = ready.clone();
        let waker_thread = thread::spawn(move || {
            let waker = rx.recv().unwrap();
            flag.store(true, std::sync::atomic::Ordering::SeqCst);
            waker.wake();
        });
        let mut sent = false;
        let value = run(std::future::poll_fn(|cx| {
            if ready.load(std::sync::atomic::Ordering::SeqCst) {
                return Poll::Ready(7);
            }
            if !sent {
                tx.send(cx.waker().clone()).unwrap();
                sent = true;
            }
            Poll::Pending
        }));
        assert_eq!(value, 7);
        waker_thread.join().unwrap();
    }

    /// The driver runs Turso from inside a tokio worker, as Arti calls it,
    /// without entering a runtime (which would panic) or waiting on one
    /// (which would deadlock a current-thread runtime).
    #[test]
    fn runs_turso_inside_a_current_thread_runtime() {
        let rt = tokio::runtime::Builder::new_current_thread()
            .build()
            .unwrap();
        let n = rt.block_on(async {
            run(async {
                let db = turso::Builder::new_local(":memory:").build().await?;
                let conn = db.connect()?;
                conn.execute("CREATE TABLE t (x INTEGER)", ()).await?;
                conn.execute("INSERT INTO t VALUES (1), (2), (3)", ())
                    .await?;
                let mut rows = conn.query("SELECT count(*) FROM t", ()).await?;
                let row = rows.next().await?.expect("a row");
                row.get::<i64>(0)
            })
        });
        assert_eq!(n.unwrap(), 3);
    }
}
