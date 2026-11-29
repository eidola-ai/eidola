//! `NetworkStore` — how this profile's requests reach the network: the
//! profile's **default transport**, the **Tor client's status**, and the
//! **SOCKS pool**.
//!
//! One store, because the three are one question asked of the reader (what
//! carries my requests, and is it working), and because the pane that shows
//! them derives what it says about each from the others: whether the pool's
//! emptiness is a warning depends on the default, and whether Tor's status is
//! worth a line depends on what resolves to it. Each backend's *own* setting
//! is not here: it is a column of the backend registry, so it is
//! `BackendsStore`'s (`BackendsStore::set_transport`).
//!
//! Refreshed at launch and on every `Change::Backends` (the default and every
//! pool write emit it, and so does any row's transport, which moves what Tor
//! is in use for), and Tor's status on every `Change::Tor` too.
//!
//! **Writes take the keyed, chained shape** (`ProxyStore`'s, see
//! `crates/eidola-gui/AGENTS.md` → Stores): the pane offers the default, a
//! remove on every hand-entered proxy, the add form, the preset and its
//! refresh all at once, so each is its own slot — except that the preset's
//! refresh runs in the preset's own chain, since both write the preset's rows
//! and a refresh racing a change of the preset would fetch for the old one;
//! same-slot writes are chained, and only the newest write *of each control*
//! reports, so a refused preset change ahead of a refresh still says so.
//! **Each edit advances the cached
//! snapshot as it leaves and takes its own columns back when refused** — the
//! default, one proxy's row, or the preset — and the read that resolves the
//! cells is taken once the last write has settled.
//!
//! **Choosing Tor warms it.** A write that leaves the default on Tor starts the
//! Tor client ([`Self::warm_tor`]), and so does a status read that finds Tor
//! newly in use (`Off` → `NotStarted`) — which is how a backend set to Tor in
//! another pane, another window or the CLI starts it too, without this store
//! orchestrating anyone else's write.

use std::collections::HashMap;
use std::sync::Arc;

use eidola_app_core::error::AppError;
use eidola_app_core::{
    AppCore, BackendTransport, SocksCredentials, SocksEndpoint, SocksPoolInfo, SocksPreset,
    SocksProvider, SocksProxyInfo, TorState,
};
use gpui::{Context, Task};

use crate::bridge::bridge;
use crate::loadable::Loadable;

/// The control a refusal is filed under — **what the pane draws a band
/// beneath**.
///
/// Not the same thing as the slot a write runs in ([`Slot`]): the add form is
/// one control whatever address it names, while two writes about one address —
/// an add and a remove of it — have to be sequenced against each other, so the
/// slots are keyed by address and the reports by control.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum NetworkOp {
    /// The default-transport choice.
    Default,
    /// The add-a-proxy form.
    AddProxy,
    /// One hand-entered proxy's Remove.
    RemoveProxy(SocksEndpoint),
    /// The Mullvad preset (its switch and its countries).
    Preset,
    /// The preset's "fetch again".
    RefreshPreset,
}

/// Where a write runs — the key its chain is sequenced under.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
enum Slot {
    Default,
    /// Every write that assigns one address's row: an add (or a credential
    /// replacement) and a remove of the same proxy must land in the order they
    /// were asked for.
    Proxy(SocksEndpoint),
    /// The preset and the rows its list puts in the pool: a change of the
    /// preset, and a fetch of its list again, in the order they were asked
    /// for.
    Preset,
}

/// Where a landing write stands in its chain, which decides what its landing
/// may do.
#[derive(Clone, Copy, Debug)]
struct Standing {
    /// Nothing is queued behind it in its slot: its landing ends the chain.
    last_in_slot: bool,
    /// No newer write of the same control was asked for in its slot: its
    /// refusal is the one that control reports.
    latest_of_op: bool,
    /// No newer write in its slot carries an edit: the cells' optimism, if
    /// any, is its own.
    latest_edit: bool,
}

impl Standing {
    fn of(landing: Landing) -> Self {
        let current = landing == Landing::Current;
        Self {
            last_in_slot: current,
            latest_of_op: current,
            latest_edit: current,
        }
    }

    fn landing(self) -> Landing {
        if self.latest_of_op {
            Landing::Current
        } else {
            Landing::Superseded
        }
    }
}

/// Something the pane refused **before any write**, because what was typed
/// could not be sent at all. Typed so the words are chosen at render, in the
/// reader's language; app-core's own refusals of the same inputs are
/// `AppError::Config` with an English sentence, which is what the pane would
/// otherwise have to show.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum InputRefusal {
    /// Text that is not `host:port`.
    NotAProxyAddress { value: String },
    /// A username without a password, or a password without a username.
    HalfCredentials,
    /// A username or password RFC 1929 cannot carry (over 255 bytes).
    CredentialTooLong,
    /// Something in the country list that is not a two-letter code.
    NotACountry { value: String },
}

/// A refusal standing under one control: app-core's typed error, or the pane's
/// own refusal of what was typed. **The value, never its text** — the words are
/// chosen at render (`network_copy`).
#[derive(Clone, Debug)]
pub enum NetworkError {
    Core(AppError),
    Input(InputRefusal),
}

/// What one write assigns — and, read from a snapshot, what that assignment
/// displaced.
///
/// **Every write here is an assignment to cells only its slot writes**: the
/// default its one value, a proxy write the row at its address (present with a
/// username, or absent), and the preset its preset — plus, when it clears the
/// preset, the rows the preset's list put there. So the inverse of an edit is
/// the same edit carrying the value it displaced, scoped to those cells, never
/// a snapshot of the whole pool (which would also take back a sibling's pending
/// edit). Rows are addressed by endpoint and the pool kept in endpoint order —
/// the order app-core lists it in — so an inverse stores no position.
///
/// **One address can hold a cell of each slot**: a proxy entered by hand at an
/// address Mullvad's list also names replaces the list's row there (app-core
/// keeps the hand-entered one), so while that write travels the list's row is
/// not in the pool but **beneath the pending write**, as the value its inverse
/// puts back. A list row lives in one of those two places, and an edit of the
/// list's rows reads and writes it wherever it lives: a clear takes it from
/// beneath a pending proxy write as well as from the pool (and so does its
/// capture), and an inverse that puts the list's rows back seats each one
/// beneath a pending write at its address, or in the pool unless a
/// hand-entered row stands there. So neither slot's rollback can take back
/// what the other's write made true: a proxy write's inverse restores the row
/// beneath it as the preset's writes have left it, and the preset's never
/// lands on a hand-entered row.
#[derive(Clone, Debug, PartialEq)]
pub enum NetworkEdit {
    Default(BackendTransport),
    Proxy {
        endpoint: SocksEndpoint,
        row: Option<SocksProxyInfo>,
    },
    Preset {
        preset: Option<SocksPreset>,
        /// `Some` when the write replaces the list's rows (clearing the preset
        /// removes them all); `None` leaves them, since a new preset's rows
        /// are only known once its list has been fetched.
        provider_rows: Option<Vec<SocksProxyInfo>>,
    },
}

impl NetworkEdit {
    /// Assign this edit's cells. `beneath` is the restore points of the
    /// writes in flight: the list's rows a pending proxy write displaced live
    /// there until it lands, so a change of the list's rows reaches them too.
    fn apply(
        &self,
        default: &mut Loadable<BackendTransport>,
        pool: &mut Loadable<SocksPoolInfo>,
        beneath: &mut HashMap<Slot, NetworkEdit>,
    ) {
        match self {
            NetworkEdit::Default(transport) => {
                if let Some(value) = default.value_mut() {
                    *value = transport.clone();
                }
            }
            NetworkEdit::Proxy { endpoint, row } => {
                if let Some(pool) = pool.value_mut() {
                    pool.proxies.retain(|p| &p.endpoint != endpoint);
                    if let Some(row) = row {
                        pool.proxies.push(row.clone());
                    }
                    pool.proxies.sort_by(|a, b| a.endpoint.cmp(&b.endpoint));
                }
            }
            NetworkEdit::Preset {
                preset,
                provider_rows,
            } => {
                if let Some(pool) = pool.value_mut() {
                    pool.preset = preset.clone();
                    if let Some(rows) = provider_rows {
                        let listed = |endpoint: &SocksEndpoint| {
                            rows.iter().find(|r| &r.endpoint == endpoint).cloned()
                        };
                        // Beneath a pending proxy write: what its inverse puts
                        // back, unless that is a row entered by hand.
                        for (slot, point) in beneath.iter_mut() {
                            if let (Slot::Proxy(endpoint), NetworkEdit::Proxy { row, .. }) =
                                (slot, point)
                                && row.as_ref().is_none_or(|r| r.provider.is_some())
                            {
                                *row = listed(endpoint);
                            }
                        }
                        // In the pool: wherever no pending write and no row
                        // entered by hand holds the address.
                        pool.proxies.retain(|p| p.provider.is_none());
                        for row in rows {
                            let held = beneath.contains_key(&Slot::Proxy(row.endpoint.clone()))
                                || pool.proxies.iter().any(|p| p.endpoint == row.endpoint);
                            if !held {
                                pool.proxies.push(row.clone());
                            }
                        }
                        pool.proxies.sort_by(|a, b| a.endpoint.cmp(&b.endpoint));
                    }
                }
            }
        }
    }

    /// Take from `other` every cell it covers that this edit does not, so
    /// this edit puts back all the cells either one assigns. Only a preset's
    /// list rows can be uncovered: a default and a row at one address are one
    /// cell each, and the slot fixes which.
    fn cover(&mut self, other: &Self) {
        if let (
            NetworkEdit::Preset { provider_rows, .. },
            NetworkEdit::Preset {
                provider_rows: Some(theirs),
                ..
            },
        ) = (self, other)
            && provider_rows.is_none()
        {
            *provider_rows = Some(theirs.clone());
        }
    }

    /// The edit that puts these same cells back to what the snapshot holds —
    /// the list's rows read from the pool and from beneath the pending proxy
    /// writes (`beneath`, as for [`Self::apply`]).
    fn displaced_in(
        &self,
        default: &Loadable<BackendTransport>,
        pool: &Loadable<SocksPoolInfo>,
        beneath: &HashMap<Slot, NetworkEdit>,
    ) -> Option<Self> {
        Some(match self {
            NetworkEdit::Default(_) => NetworkEdit::Default(default.value()?.clone()),
            NetworkEdit::Proxy { endpoint, .. } => NetworkEdit::Proxy {
                endpoint: endpoint.clone(),
                row: pool
                    .value()?
                    .proxies
                    .iter()
                    .find(|p| &p.endpoint == endpoint)
                    .cloned(),
            },
            NetworkEdit::Preset { provider_rows, .. } => {
                let pool = pool.value()?;
                NetworkEdit::Preset {
                    preset: pool.preset.clone(),
                    provider_rows: provider_rows.as_ref().map(|_| {
                        let hidden =
                            beneath
                                .iter()
                                .filter_map(|(slot, point)| match (slot, point) {
                                    (Slot::Proxy(_), NetworkEdit::Proxy { row: Some(row), .. })
                                        if row.provider.is_some() =>
                                    {
                                        Some(row)
                                    }
                                    _ => None,
                                });
                        let mut rows: Vec<SocksProxyInfo> = pool
                            .proxies
                            .iter()
                            .filter(|p| p.provider.is_some())
                            .chain(hidden)
                            .cloned()
                            .collect();
                        rows.sort_by(|a, b| a.endpoint.cmp(&b.endpoint));
                        rows.dedup_by(|a, b| a.endpoint == b.endpoint);
                        rows
                    }),
                }
            }
        })
    }
}

/// Whether a landing write is still the one its slot is waiting for (the
/// `ProxyStore` meaning).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Landing {
    Current,
    Superseded,
}

pub struct NetworkStore {
    app_core: Option<Arc<AppCore>>,
    /// The profile's default transport.
    default: Loadable<BackendTransport>,
    /// The SOCKS pool (passwords are never carried).
    pool: Loadable<SocksPoolInfo>,
    /// What the Tor client is doing.
    tor: Loadable<TorState>,
    /// Supersede slots for the three reads.
    default_task: Option<Task<()>>,
    pool_task: Option<Task<()>>,
    tor_task: Option<Task<()>>,
    /// The Tor warm-up in flight. **Re-entry is a no-op**: warming has one
    /// meaning, so a second press (or a second choice of Tor) has nothing newer
    /// to carry, and replacing the first would only drop its continuation.
    warm_task: Option<Task<()>>,
    /// Why the last warm-up failed, when the status cannot say so itself.
    warm_error: Option<AppError>,
    /// Keyed write slots, chained per key (see [`Self::start_op`]).
    op_tasks: HashMap<Slot, (u64, Task<()>)>,
    next_op_gen: u64,
    /// The newest write of each control in each slot still in flight, by
    /// generation: the one whose refusal it reports. Keyed by both, since one
    /// control writes several slots (the add form, one per address) and one
    /// slot carries several controls (the preset and its refresh).
    op_gens: HashMap<(Slot, NetworkOp), u64>,
    /// The newest edit-carrying write of each slot still in flight.
    edit_gens: HashMap<Slot, u64>,
    /// One refusal per control, keyed as the pane draws them.
    op_errors: HashMap<NetworkOp, NetworkError>,
    /// What each slot's cells hold as far as the database is known to agree —
    /// present exactly while a chain of writes on that slot is in flight
    /// (`ProxyStore::restore`'s rule).
    restore: HashMap<Slot, NetworkEdit>,
}

impl NetworkStore {
    pub fn new(app_core: Option<Arc<AppCore>>) -> Self {
        Self {
            app_core,
            default: Loadable::NotLoaded,
            pool: Loadable::NotLoaded,
            tor: Loadable::NotLoaded,
            default_task: None,
            pool_task: None,
            tor_task: None,
            warm_task: None,
            warm_error: None,
            op_tasks: HashMap::new(),
            next_op_gen: 0,
            op_gens: HashMap::new(),
            edit_gens: HashMap::new(),
            op_errors: HashMap::new(),
            restore: HashMap::new(),
        }
    }

    /// A stub store with fixture state (tests). It has no core, so nothing it
    /// is told to do reaches a database or the Tor network.
    pub fn stub(
        default: Option<BackendTransport>,
        pool: Option<SocksPoolInfo>,
        tor: Option<TorState>,
    ) -> Self {
        let mut store = Self::new(None);
        store.default = default.map(Loadable::loaded).unwrap_or_default();
        store.pool = pool.map(Loadable::loaded).unwrap_or_default();
        store.tor = tor.map(Loadable::loaded).unwrap_or_default();
        store
    }

    pub fn default_transport(&self) -> &Loadable<BackendTransport> {
        &self.default
    }

    pub fn pool(&self) -> &Loadable<SocksPoolInfo> {
        &self.pool
    }

    pub fn tor(&self) -> &Loadable<TorState> {
        &self.tor
    }

    /// Test-only: install fixture cells in any state.
    #[doc(hidden)]
    pub fn set_cells_for_test(
        &mut self,
        default: Loadable<BackendTransport>,
        pool: Loadable<SocksPoolInfo>,
        tor: Loadable<TorState>,
        cx: &mut Context<Self>,
    ) {
        self.default = default;
        self.pool = pool;
        self.tor = tor;
        cx.notify();
    }

    /// The refusal standing for one control.
    pub fn op_error(&self, op: &NetworkOp) -> Option<&NetworkError> {
        self.op_errors.get(op)
    }

    /// Whether any write is still in flight — what the resolving read waits
    /// for, and what a test waiting for a batch to finish asks.
    pub fn writing(&self) -> bool {
        !self.op_tasks.is_empty()
    }

    /// Whether the preset's list is being fetched again right now (or is
    /// waiting, in the preset's chain, to be).
    pub fn refreshing_preset(&self) -> bool {
        self.op_gens
            .contains_key(&(Slot::Preset, NetworkOp::RefreshPreset))
    }

    /// Whether Tor is being warmed right now.
    pub fn warming_tor(&self) -> bool {
        self.warm_task.is_some()
    }

    /// Why the last warm-up failed, if it did.
    pub fn warm_error(&self) -> Option<&AppError> {
        self.warm_error.as_ref()
    }

    /// Stand a refusal the pane decided before any write (text that could not
    /// be sent). Filed under the control's own key, so it renders where a
    /// refused write to that control would and the next write there clears it.
    pub fn refuse(&mut self, op: NetworkOp, refusal: InputRefusal, cx: &mut Context<Self>) {
        self.op_errors.insert(op, NetworkError::Input(refusal));
        cx.notify();
    }

    /// Test seam: stand a core refusal for one control, as a refused write
    /// would.
    #[doc(hidden)]
    pub fn set_op_error_for_test(
        &mut self,
        op: NetworkOp,
        error: AppError,
        cx: &mut Context<Self>,
    ) {
        self.op_errors.insert(op, NetworkError::Core(error));
        cx.notify();
    }

    /// Acknowledge one control's refusal. The others stand.
    pub fn clear_op_error(&mut self, op: &NetworkOp, cx: &mut Context<Self>) {
        if self.op_errors.remove(op).is_some() {
            cx.notify();
        }
    }

    /// Forget the refusals whose proxy row the pool no longer has. Only an
    /// answered pool is evidence of absence.
    pub fn forget_op_errors_absent_from_pool(&mut self) {
        let Some(pool) = self.pool.value() else {
            return;
        };
        self.op_errors.retain(|op, _| match op {
            NetworkOp::RemoveProxy(endpoint) => {
                pool.proxies.iter().any(|p| &p.endpoint == endpoint)
            }
            _ => true,
        });
    }

    // -- Reads ---------------------------------------------------------------

    /// Re-read the default and the pool, and Tor's status.
    ///
    /// **The default and the pool defer to a write in flight**: every write
    /// emits its own `Change::Backends`, so a read issued while a second write
    /// is still travelling reads the database between the two and lands after
    /// it, replacing what the reader last asked for with what they took back.
    /// The deferral loses nothing, because the last write of a batch takes the
    /// resolving read on its way out ([`Self::start_op`]). Tor's status is not
    /// optimistic, so it is read regardless.
    pub fn refresh(&mut self, cx: &mut Context<Self>) {
        self.refresh_tor(cx);
        let Some(core) = self.app_core.clone() else {
            return;
        };
        if !self.op_tasks.is_empty() {
            return;
        }
        self.default = std::mem::take(&mut self.default).to_loading();
        let default_core = core.clone();
        self.default_task = Some(cx.spawn(async move |this, cx| {
            let result = bridge(default_core, |c| async move { c.transport_default().await }).await;
            let _ = this.update(cx, |this, cx| {
                this.default_task = None;
                this.default = std::mem::take(&mut this.default).resolve(result);
                cx.notify();
            });
        }));
        self.pool = std::mem::take(&mut self.pool).to_loading();
        self.pool_task = Some(cx.spawn(async move |this, cx| {
            let result = bridge(core, |c| async move { c.socks_pool().await }).await;
            let _ = this.update(cx, |this, cx| {
                this.pool_task = None;
                this.pool = std::mem::take(&mut this.pool).resolve(result);
                this.forget_op_errors_absent_from_pool();
                cx.notify();
            });
        }));
        cx.notify();
    }

    /// Re-read Tor's status (`Change::Tor`, and every refresh).
    pub fn refresh_tor(&mut self, cx: &mut Context<Self>) {
        let Some(core) = self.app_core.clone() else {
            return;
        };
        self.tor = std::mem::take(&mut self.tor).to_loading();
        self.tor_task = Some(cx.spawn(async move |this, cx| {
            let result = bridge(core, |c| async move { c.tor_status().await }).await;
            let _ = this.update(cx, |this, cx| {
                this.tor_task = None;
                this.land_tor_read(result, cx);
            });
        }));
        cx.notify();
    }

    /// A status read's landing — and the edge that warms Tor.
    ///
    /// **`Off` → `NotStarted` is something having just started to resolve to
    /// Tor**: a backend set to Tor here, in the Backends pane, in another
    /// window or from the CLI. Warming on that edge is "choosing Tor warms it"
    /// for every door at once, decided where the one fact that says it is read
    /// — no store orchestrates another's write to get there. A first read (from
    /// nothing) is not an edge: a profile that already had Tor configured at
    /// launch starts it at its first request, as app-core intends.
    fn land_tor_read(&mut self, result: Result<TorState, AppError>, cx: &mut Context<Self>) {
        let was_off = matches!(self.tor.value(), Some(TorState::Off));
        self.tor = std::mem::take(&mut self.tor).resolve(result);
        match self.tor.value() {
            Some(TorState::NotStarted) if was_off => self.warm_tor(cx),
            Some(TorState::Ready) => self.warm_error = None,
            _ => {}
        }
        cx.notify();
    }

    /// Test seam: land a Tor status read as `refresh_tor`'s continuation would.
    #[doc(hidden)]
    pub fn land_tor_read_for_test(
        &mut self,
        result: Result<TorState, AppError>,
        cx: &mut Context<Self>,
    ) {
        self.land_tor_read(result, cx);
    }

    /// Test seam: land a pool read as the resolving read would — the way a
    /// *failed* resolving read is staged.
    #[doc(hidden)]
    pub fn land_pool_read_for_test(
        &mut self,
        result: Result<SocksPoolInfo, AppError>,
        cx: &mut Context<Self>,
    ) {
        self.pool = std::mem::take(&mut self.pool).resolve(result);
        cx.notify();
    }

    /// Start the Tor client now and wait (bounded) for it to bootstrap, so the
    /// status starts moving before the first request needs it.
    ///
    /// The status is what the pane shows, and `Change::Tor` keeps it moving;
    /// this only starts the work. **It installs nothing of its own**: its
    /// landing re-reads the status rather than adopting the state the bootstrap
    /// answered with, so the status cell keeps one writer. A warm-up asked for
    /// while nothing resolves to Tor yet (a choice whose write has not
    /// committed) is answered `NotConfigured` and says nothing — the status
    /// edge above warms it once the write lands.
    pub fn warm_tor(&mut self, cx: &mut Context<Self>) {
        if self.warm_task.is_some() {
            return;
        }
        let Some(core) = self.app_core.clone() else {
            return;
        };
        self.warm_error = None;
        self.warm_task = Some(cx.spawn(async move |this, cx| {
            let result = bridge(core, |c| async move { c.tor_bootstrap().await }).await;
            let _ = this.update(cx, |this, cx| {
                this.warm_task = None;
                match result {
                    Ok(_) | Err(AppError::NotConfigured { .. }) => {}
                    Err(e) => this.warm_error = Some(e),
                }
                this.refresh_tor(cx);
                cx.notify();
            });
        }));
        cx.notify();
    }

    // -- Writes --------------------------------------------------------------

    /// Set the profile's default transport. Choosing Tor warms it once the
    /// write is accepted.
    pub fn set_default(&mut self, transport: BackendTransport, cx: &mut Context<Self>) {
        let warm = transport == BackendTransport::Tor;
        let edit = NetworkEdit::Default(transport.clone());
        self.write(
            Slot::Default,
            NetworkOp::Default,
            Some(edit),
            cx,
            move |core| async move {
                bridge(core, move |c| async move {
                    c.set_transport_default(transport).await
                })
                .await
            },
            move |this, landing, accepted, cx| {
                if warm && accepted && landing == Landing::Current {
                    this.warm_tor(cx);
                }
            },
        );
    }

    /// Add a proxy to the pool, or replace the credentials of the one at its
    /// address.
    pub fn add_proxy(
        &mut self,
        endpoint: SocksEndpoint,
        credentials: Option<SocksCredentials>,
        cx: &mut Context<Self>,
    ) {
        let edit = NetworkEdit::Proxy {
            endpoint: endpoint.clone(),
            row: Some(SocksProxyInfo {
                endpoint: endpoint.clone(),
                username: credentials.as_ref().map(|c| c.username.clone()),
                provider: None,
            }),
        };
        self.write(
            Slot::Proxy(endpoint.clone()),
            NetworkOp::AddProxy,
            Some(edit),
            cx,
            move |core| async move {
                bridge(core, move |c| async move {
                    c.add_socks_proxy(endpoint, credentials).await
                })
                .await
            },
            |_, _, _, _| {},
        );
    }

    /// Remove a proxy from the pool.
    pub fn remove_proxy(&mut self, endpoint: SocksEndpoint, cx: &mut Context<Self>) {
        let edit = NetworkEdit::Proxy {
            endpoint: endpoint.clone(),
            row: None,
        };
        self.write(
            Slot::Proxy(endpoint.clone()),
            NetworkOp::RemoveProxy(endpoint.clone()),
            Some(edit),
            cx,
            move |core| async move {
                bridge(core, move |c| async move {
                    c.remove_socks_proxy(endpoint).await
                })
                .await
            },
            |_, _, _, _| {},
        );
    }

    /// Fill the pool from Mullvad's list, for these countries (none = every
    /// one), or stop (`None`), which removes the rows its list put there.
    pub fn set_preset(&mut self, preset: Option<SocksPreset>, cx: &mut Context<Self>) {
        let edit = NetworkEdit::Preset {
            provider_rows: preset.is_none().then(Vec::new),
            preset: preset.clone(),
        };
        self.write(
            Slot::Preset,
            NetworkOp::Preset,
            Some(edit),
            cx,
            move |core| async move {
                bridge(
                    core,
                    move |c| async move { c.set_socks_preset(preset).await },
                )
                .await
            },
            |_, _, _, _| {},
        );
    }

    /// Fill the pool from Mullvad's list, for these countries (none = every one).
    pub fn use_mullvad(&mut self, countries: Vec<String>, cx: &mut Context<Self>) {
        self.set_preset(
            Some(SocksPreset {
                provider: SocksProvider::Mullvad,
                countries,
            }),
            cx,
        );
    }

    /// Fetch the preset's list again now. Nothing optimistic: what the list
    /// will say is not known until it has been fetched. **It runs in the
    /// preset's chain**, after any change of the preset asked for before it,
    /// so it fetches for the preset that will stand; a change asked for after
    /// it waits for it in turn (and app-core discards a fetch whose preset
    /// moved meanwhile, whichever door moved it). Re-entry while one is
    /// pending is a no-op: a second press has nothing newer to carry.
    pub fn refresh_preset(&mut self, cx: &mut Context<Self>) {
        if self.refreshing_preset() {
            return;
        }
        self.write(
            Slot::Preset,
            NetworkOp::RefreshPreset,
            None,
            cx,
            move |core| async move {
                bridge(core, |c| async move { c.refresh_socks_preset().await }).await
            },
            |_, _, _, _| {},
        );
    }

    /// Test seam: make an edit leave without a write behind it, so a test can
    /// stage that write's landing itself ([`Self::settle_for_test`]).
    #[doc(hidden)]
    pub fn begin_edit_for_test(&mut self, edit: NetworkEdit) {
        let slot = slot_of(&edit);
        self.begin_edit(&slot, &edit);
    }

    /// Test seam: land a write as its completion would. No slot is removed:
    /// the staged write never had one.
    #[doc(hidden)]
    pub fn settle_for_test(
        &mut self,
        op: NetworkOp,
        edit: NetworkEdit,
        landing: Landing,
        result: Result<(), AppError>,
        cx: &mut Context<Self>,
    ) {
        let slot = slot_of(&edit);
        self.settle(slot, op, Some(edit), Standing::of(landing), result, cx);
    }

    /// **Advance the cached snapshot as the write leaves, and remember what it
    /// displaced** — once per chain, while nothing else on these cells is
    /// optimistic (`ProxyStore::begin_settings_edit`'s rule), **and for every
    /// cell a later edit in the chain is the first to change**: a change of
    /// countries leaves the list's rows alone, so a clear behind it is the
    /// first to remove them, and the restore point is extended by what that
    /// clear displaced. A cell already covered keeps the value from before
    /// the chain, which is what the database held.
    fn begin_edit(&mut self, slot: &Slot, edit: &NetworkEdit) {
        if let Some(displaced) = edit.displaced_in(&self.default, &self.pool, &self.restore) {
            match self.restore.get_mut(slot) {
                Some(point) => point.cover(&displaced),
                None => {
                    self.restore.insert(slot.clone(), displaced);
                }
            }
        }
        edit.apply(&mut self.default, &mut self.pool, &mut self.restore);
    }

    /// One write: the edit leaves, the core call runs chained behind any
    /// predecessor in its slot, and the landing keeps the edit's promise.
    fn write<Fut>(
        &mut self,
        slot: Slot,
        op: NetworkOp,
        edit: Option<NetworkEdit>,
        cx: &mut Context<Self>,
        call: impl FnOnce(Arc<AppCore>) -> Fut + 'static,
        after: impl FnOnce(&mut Self, Landing, bool, &mut Context<Self>) + 'static,
    ) where
        Fut: std::future::Future<Output = Result<(), AppError>> + 'static,
    {
        // The opening of every write: its own control's report goes, and
        // nobody else's.
        self.op_errors.remove(&op);
        if let Some(edit) = &edit {
            self.begin_edit(&slot, edit);
        }
        // A stub has no database to agree or refuse, so its edit simply
        // stands — what a stub-backed surface test wants to see — and keeps
        // no restore point that nothing would ever settle.
        let Some(core) = self.app_core.clone() else {
            self.restore.remove(&slot);
            cx.notify();
            return;
        };
        let landed = slot.clone();
        let carries_edit = edit.is_some();
        self.start_op(
            slot,
            op.clone(),
            carries_edit,
            cx,
            call,
            move |this, standing, result, cx| {
                let accepted = result.is_ok();
                this.settle(landed, op, edit, standing, result, cx);
                after(this, standing.landing(), accepted, cx);
            },
            core,
        );
    }

    /// Start a keyed operation, **chained behind any predecessor on that
    /// slot** (`ProxyStore::start_op`'s rule): the successor owns and awaits
    /// its predecessor, so last-wins is true by sequencing; only the chain's
    /// last write removes the slot; the newest write of each control is the
    /// one that reports ([`Standing`]); and the resolving read is taken once
    /// no write is left in flight.
    #[allow(clippy::too_many_arguments)]
    fn start_op<Fut>(
        &mut self,
        slot: Slot,
        op: NetworkOp,
        carries_edit: bool,
        cx: &mut Context<Self>,
        call: impl FnOnce(Arc<AppCore>) -> Fut + 'static,
        settle: impl FnOnce(&mut Self, Standing, Result<(), AppError>, &mut Context<Self>) + 'static,
        core: Arc<AppCore>,
    ) where
        Fut: std::future::Future<Output = Result<(), AppError>> + 'static,
    {
        // Take over the reads for the duration of the write: one already
        // travelling would land after this settles with a snapshot from
        // before it. The debt is discharged by the batch-end read below.
        self.default_task = None;
        self.pool_task = None;
        // A cancelled read leaves its cell `Loading` with no task behind it;
        // put the value it was replacing back, so the edit has something to
        // advance and nothing spins. The batch-end read resolves it.
        self.default = settle_cancelled(std::mem::take(&mut self.default));
        self.pool = settle_cancelled(std::mem::take(&mut self.pool));
        self.next_op_gen += 1;
        let generation = self.next_op_gen;
        let op_key = (slot.clone(), op);
        self.op_gens.insert(op_key.clone(), generation);
        if carries_edit {
            self.edit_gens.insert(slot.clone(), generation);
        }
        let previous = self.op_tasks.remove(&slot).map(|(_, task)| task);
        let key = slot.clone();
        let task = cx.spawn(async move |this, cx| {
            if let Some(previous) = previous {
                previous.await;
            }
            let result = call(core).await;
            let _ = this.update(cx, |this, cx| {
                let standing = Standing {
                    last_in_slot: this.op_tasks.get(&key).map(|(g, _)| *g) == Some(generation),
                    latest_of_op: this.op_gens.get(&op_key) == Some(&generation),
                    latest_edit: this.edit_gens.get(&key) == Some(&generation),
                };
                if standing.latest_of_op {
                    this.op_gens.remove(&op_key);
                }
                if !standing.last_in_slot {
                    settle(this, standing, result, cx);
                    return;
                }
                this.op_tasks.remove(&key);
                this.edit_gens.remove(&key);
                settle(this, standing, result, cx);
                if this.op_tasks.is_empty() {
                    this.refresh(cx);
                }
                cx.notify();
            });
        });
        self.op_tasks.insert(slot, (generation, task));
        cx.notify();
    }

    /// A write's landing — the `ProxyStore::settle_settings` rule, for writes
    /// whose answer carries no snapshot, read off where the write stands
    /// ([`Standing`]):
    ///
    /// - **Accepted, last in its slot**: the edit is what the database now
    ///   holds; the restore point goes with the chain. The batch-end read
    ///   confirms it.
    /// - **Accepted, with writes behind it**: it is now what a refused
    ///   successor restores to (same-slot writes are sequenced, so nothing
    ///   else wrote these cells in between), for every cell it assigned; a
    ///   cell it left alone (a new preset's list rows, unknown until fetched)
    ///   keeps the restore point's value, the nearest known.
    /// - **Refused**: take this slot's cells back to what the database is
    ///   known to hold — *before* the resolving read, which can fail and would
    ///   then keep the refused edit as `Failed { prior }` — unless a newer
    ///   edit in the slot is still travelling, whose optimism is not this
    ///   refusal's to take back (its own landing settles the cells).
    /// - **Reported** under its control only when it is that control's newest
    ///   write: a refused preset change ahead of a refresh in the same chain
    ///   still stands under the preset, while two presses of one control are
    ///   last-wins.
    fn settle(
        &mut self,
        slot: Slot,
        op: NetworkOp,
        edit: Option<NetworkEdit>,
        standing: Standing,
        result: Result<(), AppError>,
        cx: &mut Context<Self>,
    ) {
        match result {
            Ok(()) => {
                if standing.last_in_slot {
                    self.restore.remove(&slot);
                } else if let (Some(confirmed), Some(mut edit)) =
                    (self.restore.get_mut(&slot), edit)
                {
                    // What it assigned is now the database's; a cell it left
                    // alone keeps the value the restore point already holds.
                    edit.cover(confirmed);
                    *confirmed = edit;
                }
            }
            Err(e) => {
                if standing.last_in_slot {
                    if let Some(confirmed) = self.restore.remove(&slot) {
                        confirmed.apply(&mut self.default, &mut self.pool, &mut self.restore);
                    }
                } else if standing.latest_edit
                    && let Some(confirmed) = self.restore.get(&slot).cloned()
                {
                    confirmed.apply(&mut self.default, &mut self.pool, &mut self.restore);
                }
                if standing.latest_of_op {
                    self.op_errors.insert(op, NetworkError::Core(e));
                }
            }
        }
        cx.notify();
    }
}

/// The slot an edit's write runs in.
fn slot_of(edit: &NetworkEdit) -> Slot {
    match edit {
        NetworkEdit::Default(_) => Slot::Default,
        NetworkEdit::Proxy { endpoint, .. } => Slot::Proxy(endpoint.clone()),
        NetworkEdit::Preset { .. } => Slot::Preset,
    }
}

/// A cell whose read was just dropped: `Loading` over a value is not
/// representable (a refresh over data stays `Loaded { stale }`), so only a
/// valueless `Loading` can be left with no task — and it goes back to
/// `NotLoaded`, which is honest about having nothing. A stale value stays as
/// it is; the batch-end read replaces it.
fn settle_cancelled<T>(cell: Loadable<T>) -> Loadable<T> {
    match cell {
        Loadable::Loading => Loadable::NotLoaded,
        other => other,
    }
}

/// Parse the add form's address — the pane's refusal when it is not one.
pub fn parse_proxy_address(text: &str) -> Result<SocksEndpoint, InputRefusal> {
    SocksEndpoint::parse(text).map_err(|_| InputRefusal::NotAProxyAddress {
        value: text.trim().to_string(),
    })
}

/// The add form's credentials: both or neither, each within what RFC 1929
/// carries.
pub fn parse_credentials(
    username: &str,
    password: &str,
) -> Result<Option<SocksCredentials>, InputRefusal> {
    let username = username.trim();
    match (username.is_empty(), password.is_empty()) {
        (true, true) => Ok(None),
        (false, false) => {
            if username.len() > 255 || password.len() > 255 {
                return Err(InputRefusal::CredentialTooLong);
            }
            Ok(Some(SocksCredentials {
                username: username.to_string(),
                password: password.to_string(),
            }))
        }
        _ => Err(InputRefusal::HalfCredentials),
    }
}

/// The preset's country list: two-letter codes separated by commas or spaces,
/// lower-cased, sorted and deduplicated as app-core stores them. Empty is
/// every country.
pub fn parse_countries(text: &str) -> Result<Vec<String>, InputRefusal> {
    let mut out = Vec::new();
    for part in text.split(|c: char| c == ',' || c.is_whitespace()) {
        let part = part.trim();
        if part.is_empty() {
            continue;
        }
        if part.len() != 2 || !part.bytes().all(|b| b.is_ascii_alphabetic()) {
            return Err(InputRefusal::NotACountry {
                value: part.to_string(),
            });
        }
        out.push(part.to_ascii_lowercase());
    }
    out.sort();
    out.dedup();
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn endpoint(host: &str) -> SocksEndpoint {
        SocksEndpoint {
            host: host.into(),
            port: 1080,
        }
    }

    fn row(host: &str, provider: Option<SocksProvider>) -> SocksProxyInfo {
        SocksProxyInfo {
            endpoint: endpoint(host),
            username: None,
            provider,
        }
    }

    fn pool(rows: Vec<SocksProxyInfo>) -> Loadable<SocksPoolInfo> {
        Loadable::loaded(SocksPoolInfo {
            proxies: rows,
            preset: None,
            refreshed_at: None,
        })
    }

    /// An inverse is an assignment by address, so it lands wherever siblings'
    /// edits have moved the list, and restoring it twice changes nothing.
    #[test]
    fn a_proxy_inverse_is_an_idempotent_assignment_by_address() {
        let mut default = Loadable::loaded(BackendTransport::Direct);
        let mut cells = pool(vec![row("a.example", None), row("c.example", None)]);
        let add = NetworkEdit::Proxy {
            endpoint: endpoint("b.example"),
            row: Some(row("b.example", None)),
        };
        let inverse = add.displaced_in(&default, &cells, &HashMap::new()).unwrap();
        add.apply(&mut default, &mut cells, &mut HashMap::new());
        // A sibling removes `a` meanwhile.
        NetworkEdit::Proxy {
            endpoint: endpoint("a.example"),
            row: None,
        }
        .apply(&mut default, &mut cells, &mut HashMap::new());
        inverse.apply(&mut default, &mut cells, &mut HashMap::new());
        inverse.apply(&mut default, &mut cells, &mut HashMap::new());
        let hosts: Vec<_> = cells
            .value()
            .unwrap()
            .proxies
            .iter()
            .map(|p| p.endpoint.host.clone())
            .collect();
        assert_eq!(hosts, vec!["c.example".to_string()]);
    }

    /// Clearing the preset takes its list's rows with it, and its inverse puts
    /// exactly those back — never a hand-entered row.
    #[test]
    fn clearing_the_preset_restores_only_the_lists_rows() {
        let mut default = Loadable::loaded(BackendTransport::Socks5h);
        let mut cells = pool(vec![
            row("a.example", Some(SocksProvider::Mullvad)),
            row("m.example", None),
        ]);
        cells.value_mut().unwrap().preset = Some(SocksPreset {
            provider: SocksProvider::Mullvad,
            countries: vec!["se".into()],
        });
        let clear = NetworkEdit::Preset {
            preset: None,
            provider_rows: Some(Vec::new()),
        };
        let inverse = clear
            .displaced_in(&default, &cells, &HashMap::new())
            .unwrap();
        clear.apply(&mut default, &mut cells, &mut HashMap::new());
        assert_eq!(cells.value().unwrap().proxies.len(), 1);
        assert!(cells.value().unwrap().preset.is_none());
        inverse.apply(&mut default, &mut cells, &mut HashMap::new());
        let v = cells.value().unwrap();
        assert_eq!(v.proxies.len(), 2);
        assert_eq!(v.preset.as_ref().unwrap().countries, vec!["se".to_string()]);
    }

    #[test]
    fn the_form_refuses_what_could_not_be_sent() {
        assert!(parse_proxy_address("10.8.0.1:1080").is_ok());
        assert_eq!(
            parse_proxy_address(" nope "),
            Err(InputRefusal::NotAProxyAddress {
                value: "nope".into()
            })
        );
        assert_eq!(parse_credentials("", ""), Ok(None));
        assert_eq!(
            parse_credentials("u", ""),
            Err(InputRefusal::HalfCredentials)
        );
        assert_eq!(
            parse_credentials("", "p"),
            Err(InputRefusal::HalfCredentials)
        );
        assert_eq!(
            parse_credentials(&"u".repeat(256), "p"),
            Err(InputRefusal::CredentialTooLong)
        );
        assert_eq!(
            parse_countries("SE, nl  se"),
            Ok(vec!["nl".to_string(), "se".to_string()])
        );
        assert_eq!(parse_countries(""), Ok(vec![]));
        assert_eq!(
            parse_countries("se,swe"),
            Err(InputRefusal::NotACountry {
                value: "swe".into()
            })
        );
    }
}
