//! A TCP proxy between the servers and their database that can degrade it on
//! demand: added latency, every connection reset (a database restart or a
//! failover), or a black hole (a partition: connections open, nothing moves).
//! TLS passes through untouched; the servers still verify the database's
//! certificate end to end.

use std::net::SocketAddr;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};
use tokio::sync::watch;
use tokio::time::Instant;

/// What the proxy does to traffic.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Fault {
    /// Pass bytes through as they arrive.
    None,
    /// Deliver every chunk this long after it arrived, in each direction.
    Latency(Duration),
    /// Reset every open connection now, and every new one at once, until the
    /// fault changes.
    Reset,
    /// Accept connections and hold every byte, in both directions, until the
    /// fault changes.
    Blackhole,
}

/// A running proxy.
pub struct DbProxy {
    pub addr: SocketAddr,
    fault: watch::Sender<Fault>,
    /// Bumped on every `Reset`, so each open connection ends.
    epoch: watch::Sender<u64>,
    accepted: Arc<AtomicU64>,
    task: tokio::task::JoinHandle<()>,
}

impl DbProxy {
    /// Listen on a free loopback port and forward to `upstream`.
    pub async fn start(upstream: SocketAddr) -> std::io::Result<Self> {
        let listener = TcpListener::bind("127.0.0.1:0").await?;
        let addr = listener.local_addr()?;
        let (fault, fault_rx) = watch::channel(Fault::None);
        let (epoch, epoch_rx) = watch::channel(0u64);
        let accepted = Arc::new(AtomicU64::new(0));
        let counter = accepted.clone();
        let task = tokio::spawn(async move {
            loop {
                let Ok((client, _)) = listener.accept().await else {
                    continue;
                };
                counter.fetch_add(1, Ordering::Relaxed);
                let (fault, epoch) = (fault_rx.clone(), epoch_rx.clone());
                tokio::spawn(connection(client, upstream, fault, epoch));
            }
        });
        Ok(Self {
            addr,
            fault,
            epoch,
            accepted,
            task,
        })
    }

    /// Apply `fault` from now on.
    pub fn set(&self, fault: Fault) {
        if fault == Fault::Reset {
            self.epoch.send_modify(|e| *e += 1);
        }
        self.fault.send_replace(fault);
    }

    /// Connections accepted so far.
    pub fn accepted(&self) -> u64 {
        self.accepted.load(Ordering::Relaxed)
    }
}

impl Drop for DbProxy {
    fn drop(&mut self) {
        self.task.abort();
    }
}

/// Close `stream` with a reset rather than an orderly close.
fn reset(stream: TcpStream) {
    #[allow(deprecated)]
    let _ = stream.set_linger(Some(Duration::ZERO));
    drop(stream);
}

async fn connection(
    client: TcpStream,
    upstream: SocketAddr,
    fault: watch::Receiver<Fault>,
    mut epoch: watch::Receiver<u64>,
) {
    if *fault.borrow() == Fault::Reset {
        return reset(client);
    }
    let Ok(server) = TcpStream::connect(upstream).await else {
        return reset(client);
    };
    let _ = client.set_nodelay(true);
    let _ = server.set_nodelay(true);
    // The servers' side of a connection the proxy drops is reset, as a
    // vanished database's is; the proxy drops it only once the servers have
    // closed their own direction, or on a reset.
    #[allow(deprecated)]
    let _ = client.set_linger(Some(Duration::ZERO));
    epoch.mark_unchanged();
    let (client_read, client_write) = client.into_split();
    let (server_read, server_write) = server.into_split();
    let up = pump(client_read, server_write, fault.clone());
    let down = pump(server_read, client_write, fault);
    // Either direction ending ends the connection; so does a reset.
    tokio::select! {
        _ = up => {}
        _ = down => {}
        _ = epoch.changed() => {}
    }
}

/// Copy `from` to `to` under the current fault.
async fn pump(
    mut from: tokio::net::tcp::OwnedReadHalf,
    mut to: tokio::net::tcp::OwnedWriteHalf,
    fault: watch::Receiver<Fault>,
) {
    // Chunks in arrival order with when each may be delivered: latency delays
    // every chunk by the same amount without serializing the reads.
    let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel::<(Instant, Vec<u8>)>();
    let mut writer_fault = fault.clone();
    let writer = async move {
        while let Some((at, bytes)) = rx.recv().await {
            tokio::time::sleep_until(at).await;
            // A black hole holds what has arrived until it lifts.
            while *writer_fault.borrow_and_update() == Fault::Blackhole {
                if writer_fault.changed().await.is_err() {
                    return;
                }
            }
            if to.write_all(&bytes).await.is_err() {
                return;
            }
        }
        let _ = to.shutdown().await;
    };
    let reader = async move {
        let mut buf = vec![0u8; 64 * 1024];
        loop {
            let n = match from.read(&mut buf).await {
                Ok(0) | Err(_) => return,
                Ok(n) => n,
            };
            let delay = match *fault.borrow() {
                Fault::Latency(d) => d,
                _ => Duration::ZERO,
            };
            if tx
                .send((Instant::now() + delay, buf[..n].to_vec()))
                .is_err()
            {
                return;
            }
        }
    };
    // The reader's end drops the sender, so the writer delivers what is
    // queued and then shuts its half down.
    tokio::join!(writer, reader);
}
