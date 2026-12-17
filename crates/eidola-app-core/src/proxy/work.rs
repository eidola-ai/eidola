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
//! The same count is what the full shutdown waits on
//! ([`crate::AppCore::drain_proxy`]): stop admitting, let what was admitted
//! finish within a deadline, and leave anything still holding credits to the
//! stranded-hold recovery the next process runs.

use std::sync::Arc;

/// How many proxied completions may run at once.
///
/// What one of them starts is billed, so the aggregate is a stated number
/// rather than whatever the peers ask for. It counts completions whose
/// callers have gone away, since their turns still run and still settle.
pub const MAX_ACTIVE_COMPLETIONS: usize = 32;

/// The proxy's own count of running completions. Cheap to clone; every clone
/// counts the same work.
#[derive(Clone)]
pub struct Work(Arc<State>);

struct State {
    count: tokio::sync::watch::Sender<Count>,
    /// [`MAX_ACTIVE_COMPLETIONS`] unless a test has lowered it: the property
    /// under test is the refusal at the cap, and reaching thirty-two would
    /// need thirty-two credentials in flight.
    #[cfg(feature = "test-support")]
    limit: std::sync::atomic::AtomicUsize,
}

/// The count and whether the door has closed for good, under one lock: a
/// close and an admission racing for it cannot both win.
#[derive(Clone, Copy, Default)]
struct Count {
    running: usize,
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
            limit: std::sync::atomic::AtomicUsize::new(MAX_ACTIVE_COMPLETIONS),
        }))
    }
}

/// One admitted completion. Returned to the count when dropped, which is the
/// one event every way a turn can end shares.
pub struct Ticket(Arc<State>);

impl Drop for Ticket {
    fn drop(&mut self) {
        self.0.count.send_modify(|count| count.running -= 1);
    }
}

impl Work {
    fn limit(&self) -> usize {
        #[cfg(feature = "test-support")]
        {
            self.0.limit.load(std::sync::atomic::Ordering::Relaxed)
        }
        #[cfg(not(feature = "test-support"))]
        {
            MAX_ACTIVE_COMPLETIONS
        }
    }

    /// A ticket for one more completion. The check and the increment are one
    /// step under the channel's lock, so two callers racing for the last slot
    /// cannot both get it, and none gets one after [`Self::close`].
    pub fn admit(&self) -> Result<Ticket, Refusal> {
        let limit = self.limit();
        let mut refusal = None;
        self.0.count.send_if_modified(|count| {
            if count.closed {
                refusal = Some(Refusal::Closed);
                false
            } else if count.running >= limit {
                refusal = Some(Refusal::AtCapacity);
                false
            } else {
                count.running += 1;
                true
            }
        });
        match refusal {
            Some(refusal) => Err(refusal),
            None => Ok(Ticket(Arc::clone(&self.0))),
        }
    }

    /// Admit nothing more, for the life of the process.
    pub fn close(&self) {
        self.0.count.send_modify(|count| count.closed = true);
    }

    /// Whether `ticket` was admitted by this count, and so is counted in it.
    pub fn issued(&self, ticket: &Ticket) -> bool {
        Arc::ptr_eq(&self.0, &ticket.0)
    }

    /// How many completions are running now.
    pub fn running(&self) -> usize {
        self.0.count.borrow().running
    }

    /// Test-only: lower (or restore) the cap.
    #[cfg(feature = "test-support")]
    #[doc(hidden)]
    pub fn set_limit_for_test(&self, limit: usize) {
        self.0
            .limit
            .store(limit, std::sync::atomic::Ordering::Relaxed);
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
}
