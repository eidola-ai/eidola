//! The spend gate and the issuance gate's release signal, one of each per
//! Eidola backend, and the local timings of how requests are paid.
//!
//! **The spend gate** ([`SpendGate`]) is what makes choosing a request's
//! inputs, proving them and marking them `spending` one step: a request holds
//! it from its look at the wallet through `insert_spend_inputs`, so two
//! requests never take one input. A request that the wallet cannot pay yet
//! does not hold it while it waits: it leaves, waits outside, and enters again
//! to choose afresh.
//!
//! A request keeps its [`Place`] (a ticket, taken when it first asks) across
//! every entry. The gate goes to the lowest ticket asking whose
//! `not_before` has come, so a request back from a wait is let in ahead of
//! every request that arrived after it, and nobody younger is let in while it
//! asks. A request that has not yet looked is never held back by a waiter
//! that is not asking: a wallet that can pay it now pays it now.
//!
//! **The account line** orders the requests that may act on the account side
//! (a balance read or a conversion): only the oldest of them does, on its own
//! schedule, so a request's account-side reads and conversions happen when
//! they would if it held the gate throughout its wait.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use serde::{Deserialize, Serialize};
use tokio::sync::{Notify, watch};

use crate::rt;

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(PoisonError::into_inner)
}

/// Every Eidola backend's [`SpendGate`].
#[derive(Default)]
pub(crate) struct SpendGates(Mutex<HashMap<String, Arc<SpendGate>>>);

impl SpendGates {
    /// A new place in line at `backend`'s gate, behind every place taken
    /// before it.
    pub(crate) fn join(&self, backend: &str) -> Place {
        let gate = lock(&self.0)
            .entry(backend.to_string())
            .or_default()
            .clone();
        let ticket = {
            let mut state = lock(&gate.state);
            let ticket = state.next_ticket;
            state.next_ticket += 1;
            ticket
        };
        Place { gate, ticket }
    }

    /// How many requests at `backend` are waiting outside the gate now.
    pub(crate) fn waiting(&self, backend: &str) -> u64 {
        lock(&self.0)
            .get(backend)
            .map_or(0, |gate| lock(&gate.state).waiting)
    }
}

/// One backend's spend gate. See the module docs.
pub(crate) struct SpendGate {
    state: Mutex<GateState>,
    /// Bumped whenever a request leaves the account line.
    line_moved: watch::Sender<u64>,
}

impl Default for SpendGate {
    fn default() -> Self {
        Self {
            state: Mutex::default(),
            line_moved: watch::channel(0).0,
        }
    }
}

#[derive(Default)]
struct GateState {
    next_ticket: u64,
    held: bool,
    /// The places asking for the gate, by ticket.
    asking: BTreeMap<u64, Asker>,
    /// The places that may act on the account side, by ticket.
    account_line: BTreeSet<u64>,
    /// Requests waiting outside now (a diagnostic).
    waiting: u64,
}

impl GateState {
    /// Wake whoever is first in line, if the gate is free.
    fn pass_on(&self) {
        if !self.held
            && let Some(first) = self.asking.values().next()
        {
            first.wake.notify_one();
        }
    }
}

struct Asker {
    wake: Arc<Notify>,
}

/// A request's place in line at one backend's gate, kept across every entry.
pub(crate) struct Place {
    gate: Arc<SpendGate>,
    ticket: u64,
}

impl Place {
    /// Take the gate no sooner than `not_before`: when it is free, and this
    /// is the lowest ticket asking. Younger places wait while this one asks,
    /// including until its `not_before`. Dropping the future gives the place
    /// up.
    pub(crate) async fn enter(&self, not_before: rt::Instant) -> Held {
        let wake = Arc::new(Notify::new());
        lock(&self.gate.state).asking.insert(
            self.ticket,
            Asker {
                wake: Arc::clone(&wake),
            },
        );
        let mut asking = Asking {
            gate: &self.gate,
            ticket: self.ticket,
            granted: false,
        };
        loop {
            let sleep_until = {
                let mut state = lock(&self.gate.state);
                let first = state.asking.keys().next() == Some(&self.ticket);
                if first && !state.held {
                    if rt::Instant::now() >= not_before {
                        state.held = true;
                        state.asking.remove(&self.ticket);
                        asking.granted = true;
                        return Held {
                            gate: Arc::clone(&self.gate),
                        };
                    }
                    Some(not_before)
                } else {
                    None
                }
            };
            match sleep_until {
                Some(at) => {
                    let _ = rt::timeout_at(at, wake.notified()).await;
                }
                None => wake.notified().await,
            }
        }
    }

    /// Count this request as waiting outside until the returned value drops.
    pub(crate) fn waiting(&self) -> Waiting {
        lock(&self.gate.state).waiting += 1;
        Waiting {
            gate: Arc::clone(&self.gate),
        }
    }

    /// Join the account line (idempotent) and say whether this place is
    /// first in it: the one request that may act on the account side now.
    /// The place leaves the line when its [`AccountTurn`] drops.
    pub(crate) fn account_turn(&self, turn: &mut Option<AccountTurn>) -> bool {
        let mut state = lock(&self.gate.state);
        if turn.is_none() {
            state.account_line.insert(self.ticket);
            *turn = Some(AccountTurn {
                gate: Arc::clone(&self.gate),
                ticket: self.ticket,
            });
        }
        state.account_line.first() == Some(&self.ticket)
    }

    /// A signal that moves whenever a place leaves the account line.
    pub(crate) fn line_moves(&self) -> watch::Receiver<u64> {
        self.gate.line_moved.subscribe()
    }
}

/// A place asking for the gate; gives the ask up when dropped unanswered.
struct Asking<'a> {
    gate: &'a SpendGate,
    ticket: u64,
    granted: bool,
}

impl Drop for Asking<'_> {
    fn drop(&mut self) {
        if self.granted {
            return;
        }
        let mut state = lock(&self.gate.state);
        state.asking.remove(&self.ticket);
        // This place may have been first, holding back everyone behind it.
        state.pass_on();
    }
}

/// The gate, held. Released on drop, to the next place in line.
pub(crate) struct Held {
    gate: Arc<SpendGate>,
}

impl Drop for Held {
    fn drop(&mut self) {
        let mut state = lock(&self.gate.state);
        state.held = false;
        state.pass_on();
    }
}

/// See [`Place::waiting`].
pub(crate) struct Waiting {
    gate: Arc<SpendGate>,
}

impl Drop for Waiting {
    fn drop(&mut self) {
        let mut state = lock(&self.gate.state);
        state.waiting = state.waiting.saturating_sub(1);
    }
}

/// A place in the account line; leaves it when dropped.
pub(crate) struct AccountTurn {
    gate: Arc<SpendGate>,
    ticket: u64,
}

impl Drop for AccountTurn {
    fn drop(&mut self) {
        lock(&self.gate.state).account_line.remove(&self.ticket);
        self.gate.line_moved.send_modify(|n| *n = n.wrapping_add(1));
    }
}

/// Every Eidola backend's issuance gate, each with a signal that moves every
/// time it is released: every change to a backend's issuances (one landing,
/// one abandoned, one asked for again) is made under its gate, so a release
/// is when one may have changed.
#[derive(Default)]
pub(crate) struct IssuanceGates(Mutex<HashMap<String, Arc<IssuanceGate>>>);

struct IssuanceGate {
    gate: Arc<tokio::sync::Mutex<()>>,
    released: watch::Sender<u64>,
}

impl IssuanceGates {
    fn gate(&self, backend: &str) -> Arc<IssuanceGate> {
        lock(&self.0)
            .entry(backend.to_string())
            .or_insert_with(|| {
                Arc::new(IssuanceGate {
                    gate: Arc::default(),
                    released: watch::channel(0).0,
                })
            })
            .clone()
    }

    /// Wait for `backend`'s issuance gate.
    pub(crate) async fn lock(&self, backend: &str) -> IssuanceHold {
        let gate = self.gate(backend);
        let guard = Arc::clone(&gate.gate).lock_owned().await;
        IssuanceHold {
            guard: Some(guard),
            gate,
        }
    }

    /// `backend`'s issuance gate, if nobody holds it.
    pub(crate) fn try_lock(&self, backend: &str) -> Option<IssuanceHold> {
        let gate = self.gate(backend);
        let guard = Arc::clone(&gate.gate).try_lock_owned().ok()?;
        Some(IssuanceHold {
            guard: Some(guard),
            gate,
        })
    }

    /// A signal that moves at every later release of `backend`'s gate.
    pub(crate) fn releases(&self, backend: &str) -> watch::Receiver<u64> {
        self.gate(backend).released.subscribe()
    }
}

/// An issuance gate, held; released on drop, and the release announced.
pub(crate) struct IssuanceHold {
    guard: Option<tokio::sync::OwnedMutexGuard<()>>,
    gate: Arc<IssuanceGate>,
}

impl Drop for IssuanceHold {
    fn drop(&mut self) {
        drop(self.guard.take());
        self.gate.released.send_modify(|n| *n = n.wrapping_add(1));
    }
}

/// How long one kind of step has taken, over every time it was taken since
/// the app started.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct TimingSummary {
    pub count: u64,
    pub total_ms: u64,
    pub max_ms: u64,
}

impl TimingSummary {
    pub(crate) fn record(&mut self, took: std::time::Duration) {
        let ms = u64::try_from(took.as_millis()).unwrap_or(u64::MAX);
        self.count += 1;
        self.total_ms = self.total_ms.saturating_add(ms);
        self.max_ms = self.max_ms.max(ms);
    }
}

/// How requests at one Eidola backend have been paid since the app started:
/// local diagnostics, kept in memory only, never written down or sent.
/// Each request is counted once per measure, its time summed over every
/// entry and wait it took.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct FundingTimings {
    /// Asking for the spend gate.
    pub queued: TimingSummary,
    /// Holding the spend gate.
    pub in_gate: TimingSummary,
    /// Waiting outside the spend gate for the wallet to be able to pay; only
    /// requests that waited are counted.
    pub waiting: TimingSummary,
    /// Making the spend proofs.
    pub proof: TimingSummary,
    /// Each conversion's request, from the moment it is ready to send to its
    /// answer, stored or refused, or its failure.
    pub conversion: TimingSummary,
    /// Requests waiting outside the spend gate now.
    pub waiting_now: u64,
    /// How old the oldest conversion still unanswered is, when read.
    pub oldest_pending_issuance_ms: Option<u64>,
}

/// [`FundingTimings`] for every backend.
#[derive(Default)]
pub(crate) struct FundingDiagnostics(Mutex<HashMap<String, FundingTimings>>);

impl FundingDiagnostics {
    pub(crate) fn record(&self, backend: &str, f: impl FnOnce(&mut FundingTimings)) {
        f(lock(&self.0).entry(backend.to_string()).or_default());
    }

    pub(crate) fn snapshot(&self, backend: &str) -> FundingTimings {
        lock(&self.0).get(backend).cloned().unwrap_or_default()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    fn rt() -> tokio::runtime::Runtime {
        tokio::runtime::Builder::new_current_thread()
            .enable_time()
            .build()
            .unwrap()
    }

    /// The gate goes to the oldest place asking, whatever order they ask in.
    #[test]
    fn the_gate_goes_to_the_oldest_place_asking() {
        rt().block_on(async {
            let gates = SpendGates::default();
            let (old, young) = (gates.join("b"), gates.join("b"));
            let holder = gates.join("b");
            let held = holder.enter(rt::Instant::now()).await;
            let order = Arc::new(Mutex::new(Vec::new()));
            let now = rt::Instant::now();
            let young_in = {
                let order = Arc::clone(&order);
                async move {
                    let _g = young.enter(now).await;
                    order.lock().unwrap().push("young");
                }
            };
            let old_in = {
                let order = Arc::clone(&order);
                async move {
                    tokio::time::sleep(Duration::from_millis(20)).await;
                    let _g = old.enter(now).await;
                    order.lock().unwrap().push("old");
                }
            };
            let release = async move {
                tokio::time::sleep(Duration::from_millis(50)).await;
                drop(held);
            };
            tokio::join!(young_in, old_in, release);
            assert_eq!(*order.lock().unwrap(), ["old", "young"]);
        });
    }

    /// A place asking with a `not_before` still to come holds back everyone
    /// younger until it has had the gate.
    #[test]
    fn a_place_waiting_for_its_time_holds_back_younger_places() {
        rt().block_on(async {
            let gates = SpendGates::default();
            let (old, young) = (gates.join("b"), gates.join("b"));
            let start = rt::Instant::now();
            let order = Arc::new(Mutex::new(Vec::new()));
            let old_in = {
                let order = Arc::clone(&order);
                async move {
                    let _g = old.enter(start + Duration::from_millis(80)).await;
                    order.lock().unwrap().push(("old", start.elapsed()));
                }
            };
            let young_in = {
                let order = Arc::clone(&order);
                async move {
                    tokio::time::sleep(Duration::from_millis(10)).await;
                    let _g = young.enter(rt::Instant::now()).await;
                    order.lock().unwrap().push(("young", start.elapsed()));
                }
            };
            tokio::join!(old_in, young_in);
            let order = order.lock().unwrap();
            assert_eq!(order[0].0, "old");
            assert!(order[0].1 >= Duration::from_millis(80), "{order:?}");
            assert_eq!(order[1].0, "young");
        });
    }

    /// A place given up while it asks lets the places behind it in.
    #[test]
    fn a_place_given_up_while_asking_lets_the_next_in() {
        rt().block_on(async {
            let gates = SpendGates::default();
            let (old, young) = (gates.join("b"), gates.join("b"));
            let far = rt::Instant::now() + Duration::from_secs(3600);
            assert!(
                tokio::time::timeout(Duration::from_millis(30), old.enter(far))
                    .await
                    .is_err()
            );
            tokio::time::timeout(Duration::from_secs(5), young.enter(rt::Instant::now()))
                .await
                .expect("the younger place is let in");
        });
    }

    /// A place given up while another asks behind it — the gate held and
    /// released meanwhile — never strands the gate.
    #[test]
    fn the_gate_is_never_stranded_by_a_place_given_up() {
        rt().block_on(async {
            let gates = SpendGates::default();
            let holder = gates.join("b");
            let (gone, next) = (gates.join("b"), gates.join("b"));
            let held = holder.enter(rt::Instant::now()).await;
            let gone_in =
                tokio::time::timeout(Duration::from_millis(30), gone.enter(rt::Instant::now()));
            let next_in = async {
                tokio::time::sleep(Duration::from_millis(10)).await;
                tokio::time::timeout(Duration::from_secs(5), next.enter(rt::Instant::now())).await
            };
            let release = async move {
                tokio::time::sleep(Duration::from_millis(60)).await;
                drop(held);
            };
            let (gone_out, next_out, ()) = tokio::join!(gone_in, next_in, release);
            assert!(gone_out.is_err());
            next_out.expect("the place behind is let in");
        });
    }

    /// Only the oldest place in the account line may act, and the line
    /// announces each place that leaves.
    #[test]
    fn the_account_line_lets_only_its_oldest_act() {
        let gates = SpendGates::default();
        let (old, young) = (gates.join("b"), gates.join("b"));
        let (mut old_turn, mut young_turn) = (None, None);
        assert!(old.account_turn(&mut old_turn));
        assert!(!young.account_turn(&mut young_turn));
        let moves = young.line_moves();
        drop(old_turn);
        assert!(moves.has_changed().unwrap());
        assert!(young.account_turn(&mut young_turn));
    }

    /// The issuance gate announces each release.
    #[test]
    fn the_issuance_gate_announces_each_release() {
        rt().block_on(async {
            let gates = IssuanceGates::default();
            let releases = gates.releases("b");
            let held = gates.lock("b").await;
            assert!(gates.try_lock("b").is_none());
            assert!(!releases.has_changed().unwrap());
            drop(held);
            assert!(releases.has_changed().unwrap());
            assert!(gates.try_lock("b").is_some());
        });
    }
}
