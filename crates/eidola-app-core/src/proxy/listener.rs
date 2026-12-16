//! The local inference proxy's listener — the second door this process opens.
//!
//! The local database has exactly one writer and this process is holding it, so
//! anything answering for the profile has to live here. That is the whole
//! reason [`crate::ipc`]'s control socket is in this crate, and it is the same
//! reason this is: a proxied request spends from the wallet, reads the backend
//! registry, and writes to the Record, none of which a second process can do.
//!
//! **The disciplines are the control socket's, deliberately.** Binding,
//! admission bounds, a shutdown that ends established work, and a teardown
//! taxonomy honest about what it stops — every one of those was learned once on
//! [`crate::ipc`] and every one applies here, because this door can start
//! *billed* work exactly as that one can. What differs is only what the two
//! doors are for, so the shapes are shared rather than re-derived:
//!
//! | | Control socket | This |
//! |---|---|---|
//! | Transport | Unix socket in the data dir | TCP, address and port the reader chose |
//! | Who may talk | tier-0 peer credentials (same uid) | an API key the reader generated |
//! | Lifetime | bound at launch, closed only by a full shutdown | started and stopped on demand *and* closed only by a full shutdown |
//!
//! ## Who may talk to it, and the honest frame about that
//!
//! There is no peer-credential check here and there cannot be one: TCP has no
//! `SO_PEERCRED`, and the whole point of a bindable address is that the peer
//! may not be on this machine. Authentication is therefore the API key alone
//! (`eidola_app_core::proxy::http`), and **a proxy with no live keys refuses
//! everything** rather than running open.
//!
//! The honest frame: bound to loopback with a key, this exposes to a local
//! process what that process could already get by driving the app — no more,
//! and with an audit trail the app itself leaves. Bound to a routable address
//! it is a plaintext inference endpoint on the network, which is a genuinely
//! different thing, and the surface that sets the address says so. TLS is a
//! later feature; until it exists, loopback is the shape this is safe in.
//!
//! ## Lifetime
//!
//! Started when the reader enables it and whenever its binding moves; stopped
//! when they disable it. **⌘Q's retire does not stop it** — the app outliving
//! its windows is the point, and a tool pointed at this proxy must not lose its
//! endpoint because somebody closed a conversation. Only the full shutdown
//! closes the door, from the same hook that closes the control socket and
//! drains the engines, and for the same reason: everything after it is
//! teardown, and a caller still being served can start a billed turn while it
//! runs. A service manager's stop also drains: it waits a bounded time for the
//! completions already admitted to finish and settle ([`AppCore::drain_proxy`]).

use std::io;
use std::net::SocketAddr;
use std::sync::{Arc, Mutex};

use crate::AppCore;
use crate::error::AppError;
use crate::ipc::Shutdown;
use crate::proxy::{ProxySettings, parse_bind_address};

/// How many consecutive `accept` failures the loop tolerates before giving up.
///
/// The control socket's reasoning, unchanged: some accept errors are transient
/// and self-clearing, some are permanent, and a listener that can only fail
/// must not spin.
const MAX_CONSECUTIVE_ACCEPT_FAILURES: u32 = 16;

/// How long the accept loop waits after a failure before trying again.
const ACCEPT_RETRY_DELAY: std::time::Duration = std::time::Duration::from_millis(100);

/// How many connections this proxy keeps open at once.
///
/// A *connection* here is usually a client that is idle rather than a request
/// in flight: HTTP keep-alive means an editor extension, a terminal agent and a
/// notebook kernel each hold one open between asks. What runs is bounded
/// separately, by [`super::work::MAX_ACTIVE_COMPLETIONS`], counted where the
/// work runs. What this number still bounds is the bodies being read: each
/// request body is buffered whole before it is parsed, so the cap times
/// `MAX_REQUEST_BYTES` is the most upload this process holds at once.
///
/// **An idle connection never keeps a new one out.** At the cap the door asks
/// the connection that has been quiet longest to leave and serves the
/// newcomer; only when every connection has a request in hand is a newcomer
/// turned away, and then with an answer ([`MAX_REFUSALS`]).
pub const MAX_CONNECTIONS: usize = 32;

/// How many connections may be on their way out at once, past
/// [`MAX_CONNECTIONS`].
///
/// A connection asked to leave closes at once if it is idle, and otherwise
/// after the response it is writing. Counted, so that a stream of newcomers
/// evicting connections that turn out to be mid-request cannot grow the
/// socket count without bound.
const MAX_LEAVING: usize = MAX_CONNECTIONS;

/// How many turned-away connections may be told why at once.
///
/// Telling a newcomer "at capacity" takes a response written on a connection
/// of its own (`503` with `Retry-After`), so those are counted too; past this
/// many, a newcomer is dropped without an answer, as every correct client
/// reconnects. Reached only when every one of [`MAX_CONNECTIONS`] has a
/// request in hand and this many more are already being refused.
const MAX_REFUSALS: usize = 8;

/// One admitted connection's standing, shared between its task and the door.
#[derive(Default)]
pub(crate) struct Tenancy {
    /// Under one lock, because a request beginning and the door choosing this
    /// connection to give way race each other: whichever takes the lock first
    /// wins, so a connection is never evicted with a request in hand.
    standing: Mutex<Standing>,
    /// Raised once the door has asked it to leave; watched by the
    /// connection's task and by any request body it is still reading.
    leave: Leave,
}

#[derive(Default)]
struct Standing {
    /// The requests this connection has in hand: from hyper handing one to
    /// the service until its response body is dropped, which for a stream is
    /// when the stream ends.
    requests: usize,
    /// When its last request ended, for choosing which idle connection
    /// leaves; `None` until one has. A connection still on its first request
    /// may have sent it already, unread, so it is never taken for a
    /// keep-alive: until its header timeout it counts as busy.
    quiet_since: Option<crate::rt::Instant>,
    /// Whether the door has asked it to leave.
    leaving: bool,
}

struct Leave(tokio::sync::watch::Sender<bool>);

impl Default for Leave {
    fn default() -> Self {
        Self(tokio::sync::watch::Sender::new(false))
    }
}

impl Tenancy {
    fn standing(&self) -> std::sync::MutexGuard<'_, Standing> {
        self.standing.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Mark a request in hand until the returned guard drops.
    pub(crate) fn begin(self: &Arc<Self>) -> InHand {
        let mut standing = self.standing();
        standing.requests += 1;
        InHand {
            tenancy: Arc::clone(self),
            after_leave: standing.leaving,
        }
    }

    fn is_leaving(&self) -> bool {
        self.standing().leaving
    }

    /// When this connection became an idle keep-alive, or `None` while it
    /// has a request in hand, has not finished one yet, or is leaving.
    fn kept_alive_since(&self) -> Option<crate::rt::Instant> {
        let standing = self.standing();
        if standing.requests > 0 || standing.leaving {
            return None;
        }
        standing.quiet_since
    }

    /// Ask an idle keep-alive to leave, if it still is one. `false` when a
    /// request began since the door looked: that connection stays.
    fn evict_if_kept_alive(&self) -> bool {
        {
            let mut standing = self.standing();
            if standing.requests > 0 || standing.quiet_since.is_none() || standing.leaving {
                return false;
            }
            standing.leaving = true;
        }
        self.leave.0.send_replace(true);
        true
    }

    /// Ask the connection to close once it has no request in hand.
    fn ask_to_leave(&self) {
        self.standing().leaving = true;
        self.leave.0.send_replace(true);
    }

    /// Resolves once the door has asked this connection to leave, whether
    /// before or after this is first polled.
    pub(crate) async fn asked_to_leave(&self) {
        // The sender lives as long as `self`, so the wait cannot fail.
        let _ = self.leave.0.subscribe().wait_for(|leaving| *leaving).await;
    }
}

/// A request in hand on one connection ([`Tenancy::begin`]).
pub(crate) struct InHand {
    tenancy: Arc<Tenancy>,
    after_leave: bool,
}

impl InHand {
    /// Whether the request began after its connection was asked to leave:
    /// one that met a keep-alive given to a newcomer, which it may not
    /// outrun to take the newcomer's place.
    pub(crate) fn began_after_leave(&self) -> bool {
        self.after_leave
    }
}

impl Drop for InHand {
    fn drop(&mut self) {
        let mut standing = self.tenancy.standing();
        standing.quiet_since = Some(crate::rt::Instant::now());
        standing.requests -= 1;
    }
}

/// The connections being served, and whether the door has closed.
///
/// **The flag and the set live under one lock because the race is between
/// them** — the control socket's `Serving`, and for the identical reason:
/// aborting the accept loop only *schedules* its cancellation, so an accept
/// already in hand runs on through straight-line code and reaches the insert.
/// Sweeping the set and then being handed a connection is a peer served by a
/// door that has closed, with billed work one request away. Under one flag that
/// insertion is unrepresentable.
///
/// A `std` mutex, since it is held only across the synchronous half of that
/// decision and never across an `await` — [`ProxyServer::close`] runs on the
/// quit path, off any runtime, and has to be able to take it.
#[derive(Default)]
struct Serving {
    closed: bool,
    connections: tokio::task::JoinSet<()>,
    /// Every connection in `connections`, in admission order.
    tenants: Vec<(tokio::task::Id, Arc<Tenancy>)>,
    /// Connections being told the proxy is at capacity.
    refusals: tokio::task::JoinSet<()>,
    /// Cloned into every connection this set admits, so the shut below reaches
    /// the ones already inside.
    shutdown: Shutdown,
}

impl Serving {
    /// Forget the connections that have ended. **Before any count**: a stale
    /// tally would turn callers away on behalf of connections that hung up
    /// long ago. Never blocks.
    fn reap(&mut self) {
        while let Some(ended) = self.connections.try_join_next_with_id() {
            let id = match ended {
                Ok((id, ())) => id,
                Err(e) => e.id(),
            };
            self.tenants.retain(|(tenant, _)| *tenant != id);
        }
        while self.refusals.try_join_next().is_some() {}
    }

    /// Decide what the door does with one more connection.
    ///
    /// At the cap the quietest idle connection is asked to leave and the
    /// newcomer is served in its place: an idle keep-alive is a client that
    /// reconnects when it next has something to ask, while a newcomer has
    /// something to ask now.
    fn decide(&mut self) -> Admitted {
        if self.closed {
            return Admitted::DoorShut;
        }
        self.reap();
        let staying = self.tenants.iter().filter(|(_, t)| !t.is_leaving()).count();
        let leaving = self.tenants.len() - staying;
        if staying < MAX_CONNECTIONS {
            return Admitted::Yes;
        }
        if leaving < MAX_LEAVING {
            let mut idle: Vec<_> = self
                .tenants
                .iter()
                .filter_map(|(_, t)| Some((t.kept_alive_since()?, t)))
                .collect();
            idle.sort_by_key(|(since, _)| *since);
            // Quietest first; one that took a request since it was looked at
            // turns the eviction down and the next is asked.
            if idle.iter().any(|(_, t)| t.evict_if_kept_alive()) {
                return Admitted::Yes;
            }
        }
        if self.refusals.len() < MAX_REFUSALS {
            Admitted::Refused
        } else {
            Admitted::Dropped
        }
    }

    /// Serve a connection [`Self::decide`] admitted.
    fn seat<F>(&mut self, serve: impl FnOnce(Arc<Tenancy>) -> F)
    where
        F: std::future::Future<Output = ()> + Send + 'static,
    {
        let tenancy = Arc::new(Tenancy::default());
        let id = self.connections.spawn(serve(Arc::clone(&tenancy))).id();
        self.tenants.push((id, tenancy));
    }

    /// Answer a connection [`Self::decide`] refused.
    fn refuse(&mut self, answer: impl std::future::Future<Output = ()> + Send + 'static) {
        self.refusals.spawn(answer);
    }

    /// Shut the door, and end everyone already through it.
    ///
    /// Three layers, three moments: `closed` refuses a connection arriving from
    /// here on; the shutdown latch stops an *already admitted* one from
    /// dispatching anything more; the abort ends the tasks themselves. Latched
    /// **before** the abort, so nothing can read it as still open in the window
    /// between the two.
    fn shut(&mut self) {
        self.shut_door();
        self.connections.abort_all();
    }

    /// Shut the door and ask everyone already through it to leave once the
    /// response they are writing is written — the full shutdown's close,
    /// which lets a completion already running reach its caller while the
    /// process drains. The latch still stops any further dispatch, so a
    /// request that has not yet started its work is answered "shutting down".
    fn shut_gracefully(&mut self) {
        self.shut_door();
        for (_, tenancy) in &self.tenants {
            tenancy.ask_to_leave();
        }
    }

    fn shut_door(&mut self) {
        self.closed = true;
        self.shutdown.latch();
        self.refusals.abort_all();
    }

    /// Whether every connection has ended.
    fn is_empty(&mut self) -> bool {
        self.reap();
        self.connections.is_empty()
    }
}

/// What the door said to one connection.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Admitted {
    Yes,
    /// The listener closed while this connection was in hand.
    DoorShut,
    /// Every one of [`MAX_CONNECTIONS`] has a request in hand: answer this one
    /// `503` and close it.
    Refused,
    /// As `Refused`, with [`MAX_REFUSALS`] already being answered.
    Dropped,
}

type Connections = Arc<Mutex<Serving>>;

/// Why the accept loop stopped, when it stopped on its own.
///
/// **A listener that has given up is not a listener.** The loop returns after
/// [`MAX_CONSECUTIVE_ACCEPT_FAILURES`] and the socket goes with it, but the
/// handle would go on holding a `ProxyServer` — so `address()` kept naming a
/// port nothing was accepting on, the pane kept saying it was listening, and
/// every later reconciliation saw the wanted address already bound and refused
/// to start it again. The state is therefore shared rather than local to the
/// task: what the loop learns, the handle answers with.
type AcceptEnded = Arc<Mutex<Option<String>>>;

/// A bound listener, held for as long as the proxy is running.
pub struct ProxyServer {
    address: SocketAddr,
    accepting: tokio::task::JoinHandle<()>,
    connections: Connections,
    ended: AcceptEnded,
}

impl ProxyServer {
    /// The address this listener bound, or `None` once it has stopped
    /// accepting — a socket that admits nobody is not somewhere to point a
    /// tool.
    pub fn address(&self) -> Option<SocketAddr> {
        self.accept_failure().is_none().then_some(self.address)
    }

    /// The address it bound, whatever has become of it. What a diagnostic
    /// names; never what a reader is told to point at.
    pub fn bound_address(&self) -> SocketAddr {
        self.address
    }

    /// Why accepting stopped, if it has.
    pub fn accept_failure(&self) -> Option<String> {
        self.ended.lock().unwrap_or_else(|e| e.into_inner()).clone()
    }

    /// Test-only: put the listener into the state its accept loop reaches after
    /// [`MAX_CONSECUTIVE_ACCEPT_FAILURES`].
    ///
    /// That state is real and unreachable from a test — it takes an operating
    /// system that refuses sixteen accepts in a row — so the seam exists to
    /// exercise what the *handle* then answers, which is the half this crate
    /// owns.
    #[cfg(feature = "test-support")]
    #[doc(hidden)]
    pub fn fail_accepting_for_test(&self, reason: &str) {
        *self.ended.lock().unwrap_or_else(|e| e.into_inner()) = Some(reason.to_string());
    }

    /// Stop serving.
    ///
    /// Ends the accept loop and the connections it accepted. Ending a
    /// connection is the same event a peer that hung up produces, so it costs
    /// the frames and never the work — a turn already upstream still lands and
    /// still settles its credential.
    pub fn close(&self) {
        self.accepting.abort();
        self.serving().shut();
    }

    /// Stop accepting, and let the connections already open finish the
    /// response each is writing before they close ([`Serving::shut_gracefully`]).
    fn close_gracefully(&self) {
        self.accepting.abort();
        self.serving().shut_gracefully();
    }

    /// Whether every connection this listener admitted has ended.
    fn connections_ended(&self) -> bool {
        self.serving().is_empty()
    }

    fn serving(&self) -> std::sync::MutexGuard<'_, Serving> {
        self.connections.lock().unwrap_or_else(|e| e.into_inner())
    }
}

/// Bind and serve the proxy for one open core.
pub fn serve(core: &Arc<AppCore>, settings: &ProxySettings) -> Result<ProxyServer, AppError> {
    let ip = parse_bind_address(&settings.bind_address)?;
    let address = SocketAddr::new(ip, settings.bind_port);
    let listener = bind_listener(address).map_err(|e| AppError::ProxyRefused {
        refusal: crate::proxy::ProxyRefusal::CannotListen {
            address: address.to_string(),
            reason: e.to_string(),
        },
    })?;
    // The bound address rather than the requested one — they differ if a port
    // of 0 is ever allowed, and a surface that tells a reader where to point
    // their tool must state what happened, not what was asked for.
    let address = listener.local_addr().unwrap_or(address);
    let connections: Connections = Default::default();
    let shutdown = connections
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .shutdown
        .clone();
    let ended: AcceptEnded = Default::default();
    let accepting = core.runtime().spawn(accept_loop(
        Arc::clone(core),
        listener,
        Arc::clone(&connections),
        shutdown,
        Arc::clone(&ended),
    ));
    Ok(ProxyServer {
        address,
        accepting,
        connections,
        ended,
    })
}

fn bind_listener(address: SocketAddr) -> io::Result<std::net::TcpListener> {
    let listener = std::net::TcpListener::bind(address)?;
    listener.set_nonblocking(true)?;
    Ok(listener)
}

async fn accept_loop(
    core: Arc<AppCore>,
    listener: std::net::TcpListener,
    connections: Connections,
    shutdown: Shutdown,
    ended: AcceptEnded,
) {
    // Every way out of this loop that is not a deliberate close records why,
    // so the handle can stop claiming to be listening.
    let give_up = |reason: String| {
        eprintln!("eidola-gui: the local inference proxy stopped accepting: {reason}");
        *ended.lock().unwrap_or_else(|e| e.into_inner()) = Some(reason);
    };
    let listener = match tokio::net::TcpListener::from_std(listener) {
        Ok(listener) => listener,
        Err(e) => {
            give_up(e.to_string());
            return;
        }
    };
    let mut failures = 0u32;
    loop {
        let stream = match listener.accept().await {
            Ok((stream, _peer)) => {
                failures = 0;
                stream
            }
            Err(e) => {
                failures += 1;
                if failures >= MAX_CONSECUTIVE_ACCEPT_FAILURES {
                    give_up(e.to_string());
                    return;
                }
                tokio::time::sleep(ACCEPT_RETRY_DELAY).await;
                continue;
            }
        };
        // Answers are small and latency matters more than packet count on a
        // stream of SSE chunks a person is watching arrive.
        let _ = stream.set_nodelay(true);

        let mut serving = connections.lock().unwrap_or_else(|e| e.into_inner());
        match serving.decide() {
            Admitted::Yes => {
                let core = Arc::clone(&core);
                let shutdown = shutdown.clone();
                serving.seat(move |tenancy| {
                    crate::proxy::http::serve_admitted(core, stream, shutdown, tenancy)
                });
            }
            Admitted::DoorShut => {
                // The listener closed with this connection in hand — dropping
                // the stream gives the peer the same hang-up every other
                // caller just got. Returning rather than looping: the door is
                // shut and the abort we are racing is on its way regardless.
                return;
            }
            Admitted::Refused => {
                serving.refuse(crate::proxy::http::refuse_connection(stream));
            }
            Admitted::Dropped => {
                eprintln!(
                    "eidola-gui: dropped a proxy connection — every one of {MAX_CONNECTIONS} has a \
                     request in hand and {MAX_REFUSALS} more are being refused"
                );
            }
        }
    }
}

/// The process's handle on the proxy, shared by whoever starts it and whoever
/// has to close it.
///
/// It exists because those are two different owners: the settings store starts
/// and stops the listener as the reader's configuration moves, and the full
/// shutdown hook closes it as the first step of teardown — the same closure
/// that closes the control socket, so the order between the two doors and the
/// engine drain stays the order of lines in one body rather than the sequence
/// of separately-registered hooks.
/// The listener, and whether this process has closed the door for good.
///
/// **The flag and the listener live under one lock because a reconcile is a
/// *decision* about the listener** — the `Serving` shape one level down, at the
/// handle. `stop()` is reversible by design (the reader's switch turns the
/// proxy off and on again), so the full shutdown needs a stronger word: a
/// `ProxyStore` read or write already in flight when teardown begins runs its
/// continuation during the shutdown grace, calls `reconcile_listener`, sees the
/// settings still want a proxy, and **binds a new socket** — the endpoint
/// reopening after the doors were closed, accepting billed work while the
/// engines drain. Latched, that start is unrepresentable rather than unlikely:
/// whichever of the two takes the lock first, the other sees a committed
/// decision and answers to it.
#[derive(Default)]
struct Door {
    /// Set once by [`ProxyHandle::retire`] and never cleared.
    retired: bool,
    server: Option<ProxyServer>,
    /// The listener [`ProxyHandle::retire`] closed, kept so the drain can
    /// wait for its connections to finish what they are writing.
    retiring: Option<ProxyServer>,
}

#[derive(Clone, Default)]
pub struct ProxyHandle {
    door: Arc<Mutex<Door>>,
    /// GUI and IPC both apply changes. Never act on a settings snapshot
    /// taken before a competing caller's write-and-bind.
    configuration: Arc<tokio::sync::Mutex<()>>,
    last_refusal: Arc<Mutex<Option<AppError>>>,
    /// How many sockets this handle has bound.
    ///
    /// **A restart is not observable from outside without it.** Whether a
    /// reconcile left a correct listener alone or closed and rebound it on the
    /// same address is invisible in the address it reports — and the *cost* of
    /// getting that wrong is a race (the old socket may or may not have been
    /// released), which is exactly the kind of thing a test must not depend on.
    /// One counter makes "nothing was started" a fact rather than a hope.
    #[cfg(feature = "test-support")]
    binds: Arc<std::sync::atomic::AtomicU64>,
}

impl ProxyHandle {
    /// Apply persisted intent, or reconcile it at startup/on GUI refresh.
    /// A refused bind does not undo the saved preference. The caller gets
    /// both facts so that a CLI start can fail and a GUI can show the remedy.
    pub async fn reconcile(
        &self,
        core: &Arc<AppCore>,
        update: Option<super::ProxySettingsUpdate>,
    ) -> Result<(ProxySettings, Result<(), AppError>), AppError> {
        let _guard = self.configuration.lock().await;
        let settings = match update {
            Some(edit) => core.update_proxy_settings(edit).await?,
            None => core.proxy_settings().await?,
        };
        let bound = if !settings.enabled {
            self.stop();
            Ok(())
        } else {
            let wanted = SocketAddr::new(
                parse_bind_address(&settings.bind_address)?,
                settings.bind_port,
            );
            if self.address() == Some(wanted) {
                Ok(())
            } else {
                self.start(core, &settings).map(|_| ())
            }
        };
        *self.last_refusal.lock().unwrap() = bound.as_ref().err().cloned();
        Ok((settings, bound))
    }

    pub fn bind_refusal(&self) -> Option<AppError> {
        self.last_refusal.lock().unwrap().clone()
    }

    /// Start (or restart) the listener on `settings`' binding.
    ///
    /// **Restart, not reconfigure**: a bound socket's address cannot move, so
    /// the running listener is closed before the new one binds — which also
    /// means an address the OS refuses leaves the proxy *stopped* rather than
    /// still answering on the old one. That is the honest outcome: a reader who
    /// changed the address must not be told it moved when it did not.
    /// **A retired handle starts nothing.** The refusal is typed rather than
    /// silent because the reconcile has an error slot to put it in, and it
    /// reaches no reader in practice: the only way here is a store operation
    /// completing inside the shutdown grace, with every window already closed.
    pub fn start(
        &self,
        core: &Arc<AppCore>,
        settings: &ProxySettings,
    ) -> Result<SocketAddr, AppError> {
        let mut door = self.door.lock().unwrap_or_else(|e| e.into_inner());
        if door.retired {
            return Err(AppError::Internal {
                message: "the proxy was closed for shutdown".to_string(),
            });
        }
        if let Some(running) = door.server.take() {
            running.close();
        }
        let server = serve(core, settings)?;
        // The bound address — a listener a frame old has not given up, and
        // `bound_address` is the one that always answers.
        let address = server.bound_address();
        door.server = Some(server);
        #[cfg(feature = "test-support")]
        self.binds
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        Ok(address)
    }

    /// Stop the listener, if one is running. Idempotent, and **reversible** —
    /// this is what the reader's own switch does, so a later reconcile may
    /// start it again. The full shutdown wants [`ProxyHandle::retire`].
    pub fn stop(&self) {
        let mut door = self.door.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(running) = door.server.take() {
            running.close();
        }
    }

    /// Close the door for the life of the process: stop the listener and refuse
    /// every later start.
    ///
    /// Called from the full shutdown's one `close_door` closure beside the
    /// control socket's close, because "everything after this is teardown" has
    /// to be true of both — and `stop` alone cannot say it, since a reconcile
    /// landing a moment later would honestly read the settings and bind again.
    ///
    /// The connections already open are asked to leave rather than cut off:
    /// each finishes the response it is writing, so a completion that is
    /// running reaches its caller if it ends while the process drains
    /// ([`AppCore::drain_proxy`]), and none can dispatch anything new.
    pub fn retire(&self) {
        let mut door = self.door.lock().unwrap_or_else(|e| e.into_inner());
        door.retired = true;
        if let Some(running) = door.server.take() {
            running.close_gracefully();
            door.retiring = Some(running);
        }
    }

    /// Whether the connections of the listener [`Self::retire`] closed have
    /// all ended.
    fn retired_connections_ended(&self) -> bool {
        let door = self.door.lock().unwrap_or_else(|e| e.into_inner());
        door.retiring
            .as_ref()
            .is_none_or(ProxyServer::connections_ended)
    }

    /// End whatever the retired listener's connections are still writing.
    ///
    /// The last step of a full shutdown, once any drain is over or given up:
    /// a slow reader must not keep a connection's task, and the core it
    /// holds, alive through the teardown that follows.
    pub fn cut_retired_connections(&self) {
        let door = self.door.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(retiring) = &door.retiring {
            retiring.close();
        }
    }

    /// The address the listener is bound to, or `None` when it is not running.
    ///
    /// **Derived from the listener itself, never from the stored setting** —
    /// "the reader asked for this" and "this is where a tool should point" are
    /// different facts, and a bind that failed makes them differ.
    pub fn address(&self) -> Option<SocketAddr> {
        self.door
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .server
            .as_ref()
            .and_then(ProxyServer::address)
    }

    /// Why the listener stopped accepting, if it did.
    ///
    /// **Read at the reconcile, which is also where it is acted on**: a
    /// listener that gave up answers no address, so the next reconciliation
    /// sees nothing bound where the settings want something and starts it
    /// again. Nothing here pushes — the accept loop runs on the core's runtime
    /// and the bus is app-core's to emit on — so the pane learns at its next
    /// notify. Sixteen consecutive refused accepts is an operating system that
    /// has stopped answering, so the honest cost is that a reader may see the
    /// stale line until something else moves.
    pub fn accept_failure(&self) -> Option<String> {
        self.door
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .server
            .as_ref()
            .and_then(ProxyServer::accept_failure)
    }

    /// Whether the listener is running.
    pub fn is_running(&self) -> bool {
        self.address().is_some()
    }

    /// Test-only: how many sockets this handle has bound.
    #[cfg(feature = "test-support")]
    #[doc(hidden)]
    pub fn binds_for_test(&self) -> u64 {
        self.binds.load(std::sync::atomic::Ordering::Relaxed)
    }

    /// Test-only: see [`ProxyServer::fail_accepting_for_test`].
    #[cfg(feature = "test-support")]
    #[doc(hidden)]
    pub fn fail_accepting_for_test(&self, reason: &str) {
        if let Some(server) = self
            .door
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .server
            .as_ref()
        {
            server.fail_accepting_for_test(reason);
        }
    }
}

/// What [`AppCore::drain_proxy`] left behind.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Drained {
    /// Proxied completions still running at the deadline. Each one's hold, if
    /// it has one, stays `spending` in the database for the next process's
    /// stranded-hold recovery.
    pub completions_running: usize,
    /// Whether connections were still open at the deadline and were cut: a
    /// response still being written, perhaps for a completion that had
    /// already finished and settled, did not reach its caller whole.
    pub connections_cut: bool,
}

impl Drained {
    /// Whether everything admitted before the close finished and reached its
    /// caller.
    pub fn is_complete(&self) -> bool {
        self.completions_running == 0 && !self.connections_cut
    }
}

/// How often the drain looks again at what is still running.
const DRAIN_POLL: std::time::Duration = std::time::Duration::from_millis(25);

/// How long a full shutdown waits for proxied completions to finish.
///
/// Short of both service managers' grace before they kill: systemd's
/// `TimeoutStopSec=20` in the unit `eidola service install` writes, and a
/// container runtime's customary ten seconds. A completion that outlasts it
/// loses its delivery; its hold is recovered by the next process, the same as
/// after a crash.
pub const SHUTDOWN_DRAIN: std::time::Duration = std::time::Duration::from_secs(8);

impl AppCore {
    /// The full shutdown's proxy step: close the door for good
    /// ([`ProxyHandle::retire`]), then wait up to `within` for every proxied
    /// completion and its settlement to finish and for the connections still
    /// open to write their last response.
    ///
    /// The connections waited for are those of the listener this core's
    /// [`Self::proxy_listener`] runs, the one every host serves the proxy
    /// through; a listener started with [`serve`] directly is its owner's to
    /// close.
    ///
    /// **What is left at the deadline is left, not ended.** A completion still
    /// running has a hold in flight, and the process going away is the same
    /// event as a crash for it: the credential stays `spending`, no turn in
    /// the next process claims it, and that process's stranded-hold recovery
    /// asks the gateway for its refund ([`crate::Inner::recover_stranded_spends`]).
    /// Nothing here settles, releases or recovers a hold itself.
    ///
    /// The wait runs on this core's runtime, as its completions do, so a host
    /// may call this from an executor with no timer of its own.
    pub async fn drain_proxy(&self, within: std::time::Duration) -> Drained {
        let listener = self.proxy_listener.clone();
        let work = self.proxy_work.clone();
        let draining = self
            .runtime()
            .spawn(async move { drain(&listener, &work, within).await });
        match draining.await {
            Ok(drained) => drained,
            // Only a panic in the wait itself lands here; report what runs.
            Err(_) => Drained {
                completions_running: self.proxy_work.running(),
                connections_cut: !self.proxy_listener.retired_connections_ended(),
            },
        }
    }
}

async fn drain(
    listener: &ProxyHandle,
    work: &super::work::Work,
    within: std::time::Duration,
) -> Drained {
    listener.retire();
    // The count, not only the listener: every connection dispatches through
    // it, whichever listener (or none) admitted it.
    work.close();
    let deadline = crate::rt::Instant::now() + within;
    loop {
        let running = work.running();
        let ended = listener.retired_connections_ended();
        if running == 0 && ended {
            return Drained {
                completions_running: 0,
                connections_cut: false,
            };
        }
        let now = crate::rt::Instant::now();
        if now >= deadline {
            listener.cut_retired_connections();
            return Drained {
                completions_running: running,
                connections_cut: !ended,
            };
        }
        crate::rt::sleep(DRAIN_POLL.min(deadline - now)).await;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_connection_arriving_after_the_sweep_is_refused() {
        // The interleaving this exists for cannot be scheduled from a test: the
        // accept loop's body between two `accept` calls is straight-line code,
        // so an abort landing inside it takes effect only afterwards and the
        // insert happens regardless. What *is* testable is the decision that
        // makes either outcome harmless — a set that has been swept refuses the
        // connection instead of taking it on.
        let runtime = tokio::runtime::Builder::new_current_thread()
            .build()
            .expect("runtime");
        let _guard = runtime.enter();

        let mut serving = Serving::default();
        assert_eq!(
            serving.decide(),
            Admitted::Yes,
            "an open door takes the connection"
        );
        serving.seat(|_| std::future::pending());

        serving.shut();
        assert_eq!(
            serving.decide(),
            Admitted::DoorShut,
            "a connection accepted a moment before the close was served past it"
        );
    }

    #[test]
    fn shutting_reaches_the_connections_already_inside() {
        // The refusal above covers the door. This covers everyone already
        // through it: the latch they each hold is set, so the next request one
        // of them reads is refused rather than dispatched — which an abort
        // alone cannot promise, because it lands only at an await point.
        let runtime = tokio::runtime::Builder::new_current_thread()
            .build()
            .expect("runtime");
        let _guard = runtime.enter();

        let mut serving = Serving::default();
        let held = serving.shutdown.clone();
        assert!(!held.is_latched(), "a serving proxy is not shutting down");

        serving.shut();
        assert!(
            held.is_latched(),
            "a connection admitted before the close would keep dispatching billed work"
        );
    }

    /// Seat `n` connections, each with a request in hand when `busy`.
    fn seat_many(serving: &mut Serving, n: usize, busy: bool) -> Vec<InHand> {
        let mut held = Vec::new();
        for i in 0..n {
            assert_eq!(
                serving.decide(),
                Admitted::Yes,
                "connection {i} is within the cap"
            );
            serving.seat(|tenancy| {
                if busy {
                    held.push(tenancy.begin());
                }
                std::future::pending()
            });
        }
        held
    }

    #[test]
    fn a_client_that_opens_connections_without_end_is_bounded() {
        let runtime = tokio::runtime::Builder::new_current_thread()
            .build()
            .expect("runtime");
        let _guard = runtime.enter();

        // Every connection has a request in hand, so none can give way.
        let mut serving = Serving::default();
        let _held = seat_many(&mut serving, MAX_CONNECTIONS, true);
        for i in 0..MAX_REFUSALS {
            assert_eq!(
                serving.decide(),
                Admitted::Refused,
                "newcomer {i} is told the proxy is at capacity"
            );
            serving.refuse(std::future::pending());
        }
        assert_eq!(
            serving.decide(),
            Admitted::Dropped,
            "and telling them is bounded too"
        );
        assert!(
            serving.tenants.iter().all(|(_, t)| !t.is_leaving()),
            "a connection with a request in hand is never asked to leave"
        );
    }

    /// REGRESSION: idle keep-alive connections filled the cap and every
    /// newcomer was dropped, though none of them was asking for anything.
    #[test]
    fn an_idle_keep_alive_gives_way_to_a_newcomer() {
        let runtime = tokio::runtime::Builder::new_current_thread()
            .build()
            .expect("runtime");
        let _guard = runtime.enter();

        let mut serving = Serving::default();
        // One busy connection, then idle ones whose requests ended one after
        // another: the first of those is the quietest.
        let _busy = seat_many(&mut serving, 1, true);
        let idle = seat_many(&mut serving, MAX_CONNECTIONS - 1, true);
        drop(idle);

        assert_eq!(serving.decide(), Admitted::Yes, "the newcomer is served");
        let leaving: Vec<usize> = serving
            .tenants
            .iter()
            .enumerate()
            .filter(|(_, (_, t))| t.is_leaving())
            .map(|(i, _)| i)
            .collect();
        assert_eq!(
            leaving,
            vec![1],
            "exactly one connection gives way, and it is the quietest idle one"
        );
    }

    /// A connection that has not finished a request yet may be holding one
    /// it sent and the server has not read; closing it would lose that
    /// request without an answer, so it is not taken for an idle keep-alive.
    #[test]
    fn a_connection_on_its_first_request_is_not_taken_for_a_keep_alive() {
        let runtime = tokio::runtime::Builder::new_current_thread()
            .build()
            .expect("runtime");
        let _guard = runtime.enter();

        let mut serving = Serving::default();
        let _fresh = seat_many(&mut serving, MAX_CONNECTIONS, false);
        assert_eq!(serving.decide(), Admitted::Refused);
        assert!(serving.tenants.iter().all(|(_, t)| !t.is_leaving()));
    }

    /// A request beginning and the door choosing its connection to give way
    /// race; whichever comes first wins, so a request in hand is never
    /// evicted and one that meets an eviction knows it.
    #[test]
    fn an_eviction_and_a_request_beginning_cannot_both_win() {
        let tenancy = Arc::new(Tenancy::default());
        drop(tenancy.begin());

        let request = tenancy.begin();
        assert!(!request.began_after_leave());
        assert!(
            !tenancy.evict_if_kept_alive(),
            "a request in hand turns the eviction down"
        );
        drop(request);

        assert!(
            tenancy.evict_if_kept_alive(),
            "an idle keep-alive gives way"
        );
        assert!(
            tenancy.begin().began_after_leave(),
            "and a request arriving after knows its connection was given away"
        );
    }

    #[test]
    fn a_graceful_shut_asks_every_connection_to_leave() {
        let runtime = tokio::runtime::Builder::new_current_thread()
            .build()
            .expect("runtime");
        let _guard = runtime.enter();

        let mut serving = Serving::default();
        let held = serving.shutdown.clone();
        let _busy = seat_many(&mut serving, 2, true);
        let _ = seat_many(&mut serving, 2, false);
        serving.shut_gracefully();
        assert!(
            held.is_latched(),
            "nothing admitted dispatches anything more"
        );
        assert!(serving.tenants.iter().all(|(_, t)| t.is_leaving()));
        assert_eq!(serving.decide(), Admitted::DoorShut);
        assert_eq!(
            serving.connections.len(),
            4,
            "nothing is cut off: each finishes what it is writing"
        );
    }

    #[test]
    fn a_stopped_handle_is_bound_to_nothing() {
        let handle = ProxyHandle::default();
        assert!(!handle.is_running());
        assert_eq!(handle.address(), None);
        // Idempotent: stopping what is not running is not an error.
        handle.stop();
        assert!(!handle.is_running());
    }
}
