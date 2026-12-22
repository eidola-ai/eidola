//! The proxied completions this process is running, counted apart from the
//! sockets that asked for them.
//!
//! A completion is detached from its connection by construction: a turn that
//! has gone upstream is paid for, so a caller that hangs up loses delivery and
//! nothing else, and the turn runs on to its settlement. That makes the
//! listener's socket count a bound on sockets and on nothing billed — one
//! client could open a stream, hang up and open another on the same slot for
//! as long as its wallet lasts. So the work is counted where it runs: a
//! [`Ticket`] is taken at the dispatch and held by the task that runs the turn,
//! and returned only when the turn and its settlement have.
//!
//! **A turn whose caller has gone is counted apart from the cap.** All it does
//! from then on is wait for what it is owed — a gateway's head, the rest of an
//! answer read for its refunds, the refunds themselves — and each of those
//! waits is bounded, the longest by the gateway's own deadline (about half an
//! hour for a gateway that stops before its head). Held against the cap, a
//! handful of those would turn away every new completion for that long. So
//! the turn moves its ticket into a count of its own
//! ([`MAX_SETTLING_COMPLETIONS`]) and its slot goes back to new work; the wait
//! and the settlement are unchanged. When that count is full the turn keeps
//! its slot until there is room, so what departed callers can leave running
//! stays a stated number either way.
//!
//! The same count is what the full shutdown waits on
//! ([`crate::AppCore::drain_proxy`]): stop admitting, let what was admitted
//! finish within a deadline — the turns settling for departed callers
//! included — and leave anything still holding credits to the stranded-hold
//! recovery the next process runs.

use std::sync::Arc;

/// How many proxied completions may run at once for callers still waiting
/// on them.
///
/// What one of them starts is billed, so the aggregate is a stated number
/// rather than whatever the peers ask for. A completion whose caller has
/// gone leaves this count for [`MAX_SETTLING_COMPLETIONS`] when there is room
/// there, and holds its place here until there is.
pub const MAX_ACTIVE_COMPLETIONS: usize = 32;

/// How many proxied completions whose callers have gone may run on to their
/// settlement outside [`MAX_ACTIVE_COMPLETIONS`]: as many again, so what
/// departed callers can leave running is bounded as what waiting ones can
/// hold is.
pub const MAX_SETTLING_COMPLETIONS: usize = 32;

/// The proxy's own count of running completions. Cheap to clone; every clone
/// counts the same work.
#[derive(Clone)]
pub struct Work(Arc<State>);

struct State {
    count: tokio::sync::watch::Sender<Count>,
    /// [`MAX_ACTIVE_COMPLETIONS`] and [`MAX_SETTLING_COMPLETIONS`] unless a
    /// test has lowered them: the property under test is what happens at a
    /// cap, and reaching thirty-two would need thirty-two credentials in
    /// flight.
    #[cfg(feature = "test-support")]
    limits: std::sync::Mutex<(usize, usize)>,
}

/// The counts and whether the door has closed for good, under one lock: a
/// close and an admission racing for it cannot both win, and a ticket moves
/// between the counts in one step.
#[derive(Clone, Copy, Default)]
struct Count {
    /// Completions whose callers are waiting, against the cap.
    serving: usize,
    /// Completions whose callers have gone ([`Ticket::caller_left`]).
    settling: usize,
    closed: bool,
}

/// Why [`Work::admit`] refused.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Refusal {
    /// [`MAX_ACTIVE_COMPLETIONS`] are running.
    AtCapacity,
    /// The process is shutting down ([`Work::close`]).
    Closed,
}

impl Default for Work {
    fn default() -> Self {
        Self(Arc::new(State {
            count: tokio::sync::watch::Sender::new(Count::default()),
            #[cfg(feature = "test-support")]
            limits: std::sync::Mutex::new((MAX_ACTIVE_COMPLETIONS, MAX_SETTLING_COMPLETIONS)),
        }))
    }
}

impl State {
    /// The caps in force: serving, then settling.
    fn limits(&self) -> (usize, usize) {
        #[cfg(feature = "test-support")]
        {
            *self.limits.lock().expect("work limits lock poisoned")
        }
        #[cfg(not(feature = "test-support"))]
        {
            (MAX_ACTIVE_COMPLETIONS, MAX_SETTLING_COMPLETIONS)
        }
    }
}

/// One admitted completion. Returned to whichever count holds it when
/// dropped, which is the one event every way a turn can end shares.
pub struct Ticket {
    state: Arc<State>,
    /// Whether it has moved to the settling count ([`Self::caller_left`]).
    settling: bool,
}

impl Drop for Ticket {
    fn drop(&mut self) {
        let settling = self.settling;
        self.state.count.send_modify(|count| {
            if settling {
                count.settling -= 1;
            } else {
                count.serving -= 1;
            }
        });
    }
}

impl Ticket {
    /// Whether this ticket counts among the completions whose callers have
    /// gone rather than against the cap.
    pub(crate) fn is_settling(&self) -> bool {
        self.settling
    }

    /// The turn's caller has gone, and all the turn does from here is settle:
    /// move out of the cap into the settling count, if that has room. One step
    /// under the counts' lock, so a slot is never counted twice or freed
    /// twice. Returns whether the ticket is settling now.
    pub(crate) fn caller_left(&mut self) -> bool {
        if self.settling {
            return true;
        }
        let (_, limit) = self.state.limits();
        let mut moved = false;
        self.state.count.send_if_modified(|count| {
            if count.settling >= limit {
                return false;
            }
            count.serving -= 1;
            count.settling += 1;
            moved = true;
            true
        });
        self.settling = moved;
        moved
    }

    /// [`Self::caller_left`], waiting for room in the settling count when it
    /// is full: a completion that ends anywhere makes the room, and a waiting
    /// turn takes it then rather than at its next wait. Never completes
    /// while the count stays full, so it is raced against the work.
    pub(crate) async fn settle_when_room(&mut self) {
        // Subscribed before the first look, so a change between the look and
        // the wait is not missed.
        let mut changes = self.state.count.subscribe();
        while !self.caller_left() {
            // The sender lives as long as this ticket's `state`, so the
            // channel cannot close under it.
            if changes.changed().await.is_err() {
                std::future::pending::<()>().await;
            }
        }
    }
}

impl Work {
    /// A ticket for one more completion. The check and the increment are one
    /// step under the channel's lock, so two callers racing for the last slot
    /// cannot both get it, and none gets one after [`Self::close`].
    pub fn admit(&self) -> Result<Ticket, Refusal> {
        let (limit, _) = self.0.limits();
        let mut refusal = None;
        self.0.count.send_if_modified(|count| {
            if count.closed {
                refusal = Some(Refusal::Closed);
                false
            } else if count.serving >= limit {
                refusal = Some(Refusal::AtCapacity);
                false
            } else {
                count.serving += 1;
                true
            }
        });
        match refusal {
            Some(refusal) => Err(refusal),
            None => Ok(Ticket {
                state: Arc::clone(&self.0),
                settling: false,
            }),
        }
    }

    /// Admit nothing more, for the life of the process.
    pub fn close(&self) {
        self.0.count.send_modify(|count| count.closed = true);
    }

    /// Whether `ticket` was admitted by this count, and so is counted in it.
    pub fn issued(&self, ticket: &Ticket) -> bool {
        Arc::ptr_eq(&self.0, &ticket.state)
    }

    /// How many completions are running now, their callers waiting or gone:
    /// what the full shutdown waits on.
    pub fn running(&self) -> usize {
        let count = self.0.count.borrow();
        count.serving + count.settling
    }

    /// How many completions count against [`MAX_ACTIVE_COMPLETIONS`] now.
    pub fn serving(&self) -> usize {
        self.0.count.borrow().serving
    }

    /// How many completions whose callers have gone are running on to their
    /// settlement now, outside the cap.
    pub fn settling(&self) -> usize {
        self.0.count.borrow().settling
    }

    /// Test-only: lower (or restore) the cap.
    #[cfg(feature = "test-support")]
    #[doc(hidden)]
    pub fn set_limit_for_test(&self, limit: usize) {
        self.0.limits.lock().expect("work limits lock poisoned").0 = limit;
    }

    /// Test-only: lower (or restore) the settling count's cap.
    #[cfg(feature = "test-support")]
    #[doc(hidden)]
    pub fn set_settling_limit_for_test(&self, limit: usize) {
        self.0.limits.lock().expect("work limits lock poisoned").1 = limit;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_cap_is_a_count_of_tickets_held() {
        let work = Work::default();
        let tickets: Vec<Ticket> = (0..MAX_ACTIVE_COMPLETIONS)
            .map(|i| {
                work.admit()
                    .unwrap_or_else(|_| panic!("ticket {i} is within the cap"))
            })
            .collect();
        assert_eq!(
            work.admit().err(),
            Some(Refusal::AtCapacity),
            "the cap is a stated number"
        );
        drop(tickets);
        assert_eq!(work.running(), 0);
        assert!(work.admit().is_ok(), "a returned ticket frees its slot");
    }

    #[test]
    fn a_closed_count_admits_nothing_and_still_counts_down() {
        let work = Work::default();
        let ticket = work.admit().expect("a ticket");
        work.close();
        assert_eq!(work.admit().err(), Some(Refusal::Closed));
        assert_eq!(work.running(), 1, "what was admitted still runs");
        drop(ticket);
        assert_eq!(work.running(), 0);
        assert_eq!(work.admit().err(), Some(Refusal::Closed), "for good");
    }

    #[test]
    fn a_ticket_belongs_to_the_count_that_admitted_it() {
        let ours = Work::default();
        let theirs = Work::default();
        let ticket = theirs.admit().expect("admitted");
        assert!(theirs.issued(&ticket));
        assert!(!ours.issued(&ticket));
    }

    #[test]
    fn a_departed_callers_turn_gives_its_slot_back_and_is_still_counted() {
        let work = Work::default();
        let mut tickets: Vec<Ticket> = (0..MAX_ACTIVE_COMPLETIONS)
            .map(|_| work.admit().expect("within the cap"))
            .collect();
        assert_eq!(work.admit().err(), Some(Refusal::AtCapacity));
        assert!(tickets[0].caller_left(), "the settling count has room");
        assert!(tickets[0].caller_left(), "and moving again is a no-op");
        assert_eq!(work.serving(), MAX_ACTIVE_COMPLETIONS - 1);
        assert_eq!(work.settling(), 1);
        assert_eq!(work.running(), MAX_ACTIVE_COMPLETIONS, "still running");
        let newcomer = work.admit().expect("the slot went back to new work");
        drop(tickets.remove(0));
        assert_eq!(
            work.settling(),
            0,
            "a settled turn leaves the count it was in"
        );
        assert_eq!(work.serving(), MAX_ACTIVE_COMPLETIONS);
        drop(newcomer);
        drop(tickets);
        assert_eq!(work.running(), 0);
    }

    #[test]
    fn a_full_settling_count_leaves_the_turn_its_slot() {
        let work = Work::default();
        let mut settled: Vec<Ticket> = (0..MAX_SETTLING_COMPLETIONS)
            .map(|_| {
                let mut ticket = work.admit().expect("admitted");
                assert!(ticket.caller_left());
                ticket
            })
            .collect();
        let mut kept = work.admit().expect("admitted");
        assert!(!kept.caller_left(), "no room: the turn keeps its slot");
        assert!(!kept.is_settling());
        assert_eq!(work.serving(), 1);
        assert_eq!(work.settling(), MAX_SETTLING_COMPLETIONS);
        drop(settled.pop());
        assert!(kept.caller_left(), "room again, so it moves");
        assert_eq!(work.serving(), 0);
        drop(kept);
        drop(settled);
        assert_eq!(work.running(), 0);
    }

    #[tokio::test]
    async fn a_turn_waiting_for_room_takes_it_when_it_comes() {
        let work = Work::default();
        let mut settled: Vec<Ticket> = (0..MAX_SETTLING_COMPLETIONS)
            .map(|_| {
                let mut ticket = work.admit().expect("admitted");
                assert!(ticket.caller_left());
                ticket
            })
            .collect();
        let mut waiting = work.admit().expect("admitted");
        let waited = tokio::spawn(async move {
            waiting.settle_when_room().await;
            waiting
        });
        tokio::task::yield_now().await;
        assert!(!waited.is_finished(), "no room yet");
        drop(settled.pop());
        let waiting = tokio::time::timeout(std::time::Duration::from_secs(5), waited)
            .await
            .expect("room came")
            .expect("joined");
        assert!(waiting.is_settling());
        assert_eq!(work.serving(), 0);
        assert_eq!(work.settling(), MAX_SETTLING_COMPLETIONS);
    }
}
