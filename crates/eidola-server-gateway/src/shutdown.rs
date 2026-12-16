//! Serving until told to stop, then draining what was paid for.
//!
//! A paid request settles in a task of its own, which outlives its client
//! (`handlers::run_paid_request`), so the connections the server waits for
//! on a graceful shutdown say nothing about whether every final refund has
//! been written. Exiting with a settlement still running leaves its spend's
//! provisional refund behind, as a crash does: the whole hold charged. So the
//! server stops taking connections and paid requests at once, and the
//! process exits only once every spend it serves has settled, or at a limit
//! that fits inside the time its platform gives it before killing it.

use std::future::{Future, IntoFuture};
use std::sync::Arc;
use std::time::Duration;

use tokio::net::TcpListener;
use tracing::{info, warn};

use crate::credentials::LiveSpends;

/// How long the paid requests being served when the gateway is told to stop
/// are left to end on their own. A request still running then is ended and
/// settled as one its deadline ended (`handlers::RequestLimit`). A stream
/// whose client is still reading may finish in this time, and one whose
/// engine had not answered may be answered.
pub const DRAIN_END_AFTER: Duration = Duration::from_secs(5);

/// How long after being told to stop the gateway exits, whatever is still
/// running: inside the ten seconds its platform gives a container between
/// `SIGTERM` and `SIGKILL` (Docker's default, which the deployment does not
/// change), with room to flush telemetry. Settling a request ended at
/// [`DRAIN_END_AFTER`] is a signature and a write per input, done long
/// before this.
pub const DRAIN_LIMIT: Duration = Duration::from_secs(8);

/// Serve `app` on `listener` until `signal` resolves, then drain within
/// [`DRAIN_END_AFTER`] and [`DRAIN_LIMIT`].
pub async fn serve(
    listener: TcpListener,
    app: axum::Router,
    live: Arc<LiveSpends>,
    signal: impl Future<Output = ()> + Send,
) -> std::io::Result<()> {
    serve_draining_within(listener, app, live, signal, DRAIN_END_AFTER, DRAIN_LIMIT).await
}

/// [`serve`] with the drain's two bounds given: what tests of the drain run.
pub(crate) async fn serve_draining_within(
    listener: TcpListener,
    app: axum::Router,
    live: Arc<LiveSpends>,
    signal: impl Future<Output = ()> + Send,
    end_after: Duration,
    limit: Duration,
) -> std::io::Result<()> {
    let (stop, stopped) = tokio::sync::oneshot::channel::<()>();
    let mut server = tokio::spawn(
        axum::serve(listener, app)
            .with_graceful_shutdown(async move {
                let _ = stopped.await;
            })
            .into_future(),
    );
    tokio::select! {
        served = &mut server => return served.map_err(std::io::Error::other)?,
        () = signal => {}
    }
    let stopping = tokio::time::Instant::now();
    let give_up_at = stopping + limit;
    // No connection is accepted from here on, and no spend is recorded
    // (`LiveSpends::drain` closes the set before it waits).
    let _ = stop.send(());
    let serving = live.count();
    if serving > 0 {
        info!(target: "eidola_server_gateway", "settling {serving} paid request(s) before exiting");
    }
    let unsettled = live.drain(stopping + end_after, give_up_at).await;
    if unsettled > 0 {
        warn!(target: "eidola_server_gateway",
            "exiting with {unsettled} paid request(s) unsettled; recovery declares their provisional refunds final"
        );
    }
    // What is left of the limit for the connections still open, such as a
    // refund still being handed over; past it they are closed with the
    // process.
    match tokio::time::timeout_at(give_up_at, &mut server).await {
        Ok(served) => served.map_err(std::io::Error::other)?,
        Err(_) => {
            server.abort();
            Ok(())
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::credentials::tests::{Cache, DAY, add_key, spend};

    /// Serve until signalled, with one paid request whose settlement takes
    /// `settling` once the drain ends it (or never), and, if `held`, a
    /// connection whose response never ends: how long after the signal the
    /// server returned, and how many spends were left.
    async fn drained(settling: Option<Duration>, held: bool) -> (Duration, usize) {
        let mut keys = Cache::new();
        let hash = add_key(&mut keys, std::time::SystemTime::now() + DAY);
        let (act, _) = spend(&keys[&hash], 1000, 300);
        let live = Arc::new(LiveSpends::default());
        let served = live.serve(&act).unwrap();
        tokio::spawn({
            let live = live.clone();
            async move {
                live.ending().await;
                match settling {
                    Some(settling) => tokio::time::sleep(settling).await,
                    None => std::future::pending().await,
                }
                drop(served);
            }
        });
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let app = axum::Router::new().route(
            "/",
            axum::routing::get(|| async {
                axum::body::Body::from_stream(futures_util::stream::pending::<
                    Result<bytes::Bytes, std::io::Error>,
                >())
            }),
        );
        let (signal, signalled) = tokio::sync::oneshot::channel::<()>();
        let server = tokio::spawn(serve_draining_within(
            listener,
            app,
            live.clone(),
            async move {
                let _ = signalled.await;
            },
            Duration::from_millis(200),
            Duration::from_secs(1),
        ));
        // A response that never ends holds its connection open.
        let _open = if held {
            let mut open = tokio::net::TcpStream::connect(addr).await.unwrap();
            tokio::io::AsyncWriteExt::write_all(&mut open, b"GET / HTTP/1.1\r\nhost: x\r\n\r\n")
                .await
                .unwrap();
            let mut head = [0u8; 12];
            tokio::io::AsyncReadExt::read_exact(&mut open, &mut head)
                .await
                .unwrap();
            assert_eq!(&head, b"HTTP/1.1 200");
            Some(open)
        } else {
            None
        };

        let signalled_at = std::time::Instant::now();
        signal.send(()).unwrap();
        tokio::time::timeout(Duration::from_secs(5), server)
            .await
            .expect("the server returned")
            .unwrap()
            .unwrap();
        (signalled_at.elapsed(), live.count())
    }

    /// **The server returns once what it serves has settled, and no later
    /// than its limit.** A paid request still running at the drain's first
    /// bound is ended then, and its settlement waited for: the server
    /// returns as soon as it is written. One that cannot settle is left at
    /// the limit, as is a connection still open.
    #[tokio::test]
    async fn a_drain_waits_for_settlement_within_its_limit() {
        let (elapsed, left) = drained(Some(Duration::from_millis(100)), false).await;
        assert_eq!(left, 0, "settled");
        assert!(elapsed >= Duration::from_millis(300), "{elapsed:?}");
        assert!(elapsed < Duration::from_secs(1), "{elapsed:?}");

        let (elapsed, left) = drained(None, true).await;
        assert_eq!(left, 1, "left unsettled");
        assert!(elapsed >= Duration::from_secs(1), "{elapsed:?}");
        assert!(elapsed < Duration::from_secs(3), "{elapsed:?}");
    }
}
