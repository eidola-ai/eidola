//! A TCP relay that passes encrypted bytes between the client and the gateway
//! and can lose the connection an answer is arriving on. It sees what a network
//! sees: TLS records, their lengths and when they came.
use std::collections::VecDeque;
use std::io::{Read, Write};
use std::net::{Shutdown, TcpListener, TcpStream};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

/// How a connection is lost.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Loss {
    /// Closed on both sides.
    Close,
    /// Held open on both sides, passing nothing.
    Silence,
}

/// How long the relay holds each record while it waits to lose a stream's end.
const HOLD: Duration = Duration::from_millis(1_000);
/// A stream that has sent nothing for this long has ended: a stream under way
/// sends a frame every 50 ms, whether or not there is text for it.
const QUIET: Duration = Duration::from_millis(400);
/// Records without a [`QUIET`] between them that make a stream of a response.
const STREAM: usize = 20;
const POLL: Duration = Duration::from_millis(5);

struct Conn {
    client: TcpStream,
    gateway: TcpStream,
    /// When the gateway last sent anything on it.
    heard: Instant,
    silent: bool,
}

#[derive(Default)]
struct State {
    conns: Vec<Conn>,
    /// The records to lose from the end of the next stream to end.
    lose_last: Option<usize>,
    lost_at: Option<Instant>,
    stopped: bool,
}

pub struct Relay {
    pub port: u16,
    state: Arc<Mutex<State>>,
}

impl Relay {
    /// A relay on a loopback port to the gateway's at `to`.
    pub fn start(to: u16) -> Self {
        let listener = TcpListener::bind(("127.0.0.1", 0)).unwrap();
        listener.set_nonblocking(true).unwrap();
        let port = listener.local_addr().unwrap().port();
        let state = Arc::new(Mutex::new(State::default()));
        let shared = state.clone();
        std::thread::spawn(move || {
            while !shared.lock().unwrap().stopped {
                let Ok((client, _)) = listener.accept() else {
                    std::thread::sleep(POLL);
                    continue;
                };
                let Ok(gateway) = connect(to) else {
                    continue;
                };
                for end in [&client, &gateway] {
                    end.set_nonblocking(false).unwrap();
                    end.set_nodelay(true).unwrap();
                    end.set_read_timeout(Some(POLL)).unwrap();
                }
                let n = {
                    let mut state = shared.lock().unwrap();
                    state.conns.push(Conn {
                        client: client.try_clone().unwrap(),
                        gateway: gateway.try_clone().unwrap(),
                        heard: Instant::now(),
                        silent: false,
                    });
                    state.conns.len() - 1
                };
                let (up, down) = (shared.clone(), shared.clone());
                let (from, into) = (client.try_clone().unwrap(), gateway.try_clone().unwrap());
                std::thread::spawn(move || pass_up(&up, n, from, into));
                std::thread::spawn(move || pass_down(&down, n, gateway, client));
            }
        });
        Self { port, state }
    }

    /// Lose the connection the gateway last sent something on, now.
    pub fn lose(&self, how: Loss) -> Instant {
        let mut state = self.state.lock().unwrap();
        let conn = state.conns.iter_mut().max_by_key(|c| c.heard).unwrap();
        conn.silent = true;
        if how == Loss::Close {
            conn.close();
        }
        let now = Instant::now();
        state.lost_at = Some(now);
        now
    }

    /// Lose the last `records` of the next stream to end, and its connection.
    pub fn lose_the_last(&self, records: usize) {
        let mut state = self.state.lock().unwrap();
        state.lose_last = Some(records);
        state.lost_at = None;
    }

    /// When a connection was last lost.
    pub fn lost_at(&self) -> Option<Instant> {
        self.state.lock().unwrap().lost_at
    }
}

impl Drop for Relay {
    fn drop(&mut self) {
        let mut state = self.state.lock().unwrap();
        state.stopped = true;
        for conn in &state.conns {
            conn.close();
        }
    }
}

impl Conn {
    fn close(&self) {
        let _ = self.client.shutdown(Shutdown::Both);
        let _ = self.gateway.shutdown(Shutdown::Both);
    }
}

/// A connection to the gateway's port that takes little it is not asked for:
/// a network that lost a client takes nothing on its behalf.
fn connect(to: u16) -> std::io::Result<TcpStream> {
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_io()
        .build()?;
    runtime.block_on(async {
        let socket = tokio::net::TcpSocket::new_v4()?;
        socket.set_recv_buffer_size(32 * 1024)?;
        let to = std::net::SocketAddr::from(([127, 0, 0, 1], to));
        socket.connect(to).await?.into_std()
    })
}

/// What one read gave.
enum Heard {
    Bytes(usize),
    Nothing,
    Ended,
}

fn read(from: &mut TcpStream, buf: &mut [u8]) -> Heard {
    use std::io::ErrorKind::{Interrupted, TimedOut, WouldBlock};
    match from.read(buf) {
        Ok(0) => Heard::Ended,
        Ok(n) => Heard::Bytes(n),
        Err(e) if [WouldBlock, TimedOut, Interrupted].contains(&e.kind()) => Heard::Nothing,
        Err(_) => Heard::Ended,
    }
}

/// Wait while connection `n` is silent; false once the relay has stopped.
fn passing(state: &Mutex<State>, n: usize) -> bool {
    loop {
        {
            let state = state.lock().unwrap();
            if state.stopped {
                return false;
            }
            if !state.conns[n].silent {
                return true;
            }
        }
        std::thread::sleep(POLL);
    }
}

fn pass_up(state: &Mutex<State>, n: usize, mut from: TcpStream, mut into: TcpStream) {
    let mut buf = [0; 16 * 1024];
    while passing(state, n) {
        match read(&mut from, &mut buf) {
            Heard::Nothing => {}
            Heard::Bytes(got) if into.write_all(&buf[..got]).is_ok() => {}
            _ => break,
        }
    }
    let _ = into.shutdown(Shutdown::Write);
}

fn pass_down(state: &Mutex<State>, n: usize, mut from: TcpStream, mut into: TcpStream) {
    let mut buf = [0; 16 * 1024];
    let mut partial = Vec::new();
    let mut held: VecDeque<(Instant, Vec<u8>)> = VecDeque::new();
    let mut run = 0;
    let mut heard = Instant::now();
    'passing: while passing(state, n) {
        match read(&mut from, &mut buf) {
            Heard::Ended => break,
            Heard::Nothing => {}
            Heard::Bytes(got) => {
                heard = Instant::now();
                state.lock().unwrap().conns[n].heard = heard;
                partial.extend_from_slice(&buf[..got]);
                while let Some(record) = take_record(&mut partial) {
                    held.push_back((heard, record));
                    run += 1;
                }
            }
        }
        let quiet = heard.elapsed() > QUIET;
        let mut hold = Duration::ZERO;
        {
            let mut state = state.lock().unwrap();
            if let Some(last) = state.lose_last {
                hold = if quiet { Duration::ZERO } else { HOLD };
                if quiet && run >= STREAM {
                    for (_, record) in held.drain(..held.len().saturating_sub(last)) {
                        let _ = into.write_all(&record);
                    }
                    // What was written is read before the close is seen.
                    std::thread::sleep(POLL);
                    state.lose_last = None;
                    state.lost_at = Some(Instant::now());
                    state.conns[n].close();
                    break;
                }
            }
        }
        if quiet {
            run = 0;
        }
        while held.front().is_some_and(|(at, _)| at.elapsed() >= hold) {
            let (_, record) = held.pop_front().unwrap();
            if into.write_all(&record).is_err() {
                break 'passing;
            }
        }
    }
    let _ = into.shutdown(Shutdown::Write);
}

/// The first whole TLS record of `bytes`: five bytes of header, the last two
/// its length, and that many more.
fn take_record(bytes: &mut Vec<u8>) -> Option<Vec<u8>> {
    let length = u16::from_be_bytes([*bytes.get(3)?, *bytes.get(4)?]) as usize;
    (bytes.len() >= 5 + length).then(|| bytes.drain(..5 + length).collect())
}
