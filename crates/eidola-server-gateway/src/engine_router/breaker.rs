//! One upstream's health, as this gateway has observed it.
//!
//! Local to the process and never written anywhere: placement data says
//! where an engine is, never whether it is well. A new upstream takes no
//! traffic until a probe has shown it serving the pinned weights; a healthy
//! one opens after consecutive request failures (or at once on a probe
//! failure or a refusal that means it is misconfigured); an open one takes no
//! traffic until its backoff has passed and a probe succeeds, the backoff
//! doubling with every failed probe up to a ceiling.
//!
//! **A passing probe does not close an open upstream; a served request
//! does.** A probe shows the engine answers `/healthz` and reports the pinned
//! weights, not that it serves chat: one that passes its probes and fails its
//! requests would otherwise open and close on every backoff, at the initial
//! backoff, forever, each time failing requests the gateway returns rather
//! than retries. So a probe that passes moves an open upstream to half-open,
//! which takes one request at a time and keeps the backoff: the first request
//! it serves closes it, and the first it fails opens it again with the
//! backoff doubled.
//!
//! **Admission is decided here, under the breaker's lock, at each attempt.**
//! [`Breaker::admit`] answers whether this request may go to the upstream now
//! and, for a half-open one, takes its single slot in the same step, so two
//! requests cannot both see the slot free; the slot is given back
//! ([`Breaker::release`]) when its request ends, whichever way. A slot taken
//! in one half-open spell is never given back to a later one.
//!
//! **A half-open upstream's verdict is its own request's.** Every verdict
//! names the admission it is for, and only the request holding the current
//! spell's slot closes a half-open upstream or opens it again: one admitted
//! earlier and still in flight says nothing about whether the engine serves
//! requests now.
//!
//! **A draining upstream is withdrawn, not opened.** A node shutting down
//! says so (a `draining` refusal, or its probe), and takes nothing new while
//! it finishes what it took: it is not ill, so nothing waiting on it is told
//! it opened ([`Breaker::opened`]), and it is probed on the periodic interval
//! rather than a backoff, so the process that replaces it at its address
//! takes traffic once a probe passes.

use std::time::{Duration, Instant};

/// The breaker's tuning.
#[derive(Debug, Clone, Copy)]
pub struct BreakerConfig {
    /// Consecutive request failures that open a healthy upstream.
    pub failure_threshold: u32,
    /// The first backoff after opening.
    pub initial_backoff: Duration,
    /// The longest backoff.
    pub max_backoff: Duration,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum State {
    /// Never probed successfully since it appeared in placement.
    Unverified,
    /// Taking traffic; `failures` consecutive request failures so far.
    Healthy { failures: u32 },
    /// Taking no traffic until `until`, then probed.
    Open { until: Instant, backoff: Duration },
    /// A probe passed after it was open: one request at a time (`taken`),
    /// until one is served (healthy) or fails (open again, `backoff`
    /// doubled). `spell` tells this half-open period from later ones.
    HalfOpen {
        backoff: Duration,
        spell: u64,
        taken: bool,
    },
    /// Shutting down: taking no traffic, probed periodically, until a probe
    /// passes (a new process at its address) or fails (gone).
    Draining,
}

/// What a probe found.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Probed {
    /// Serving the pinned weights, and taking requests.
    Serving,
    /// Alive, but draining: taking no new requests.
    Draining,
    /// Anything else.
    Failed,
}

/// The breaker's state when a probe began ([`Breaker::probe_begun`]): a
/// probe's result decides nothing about a breaker that has opened or begun
/// draining since.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ProbeBegun {
    opened: u64,
    drained: u64,
}

/// What [`Breaker::admit`] let through: named by the request's verdict, and
/// handed back to [`Breaker::release`] when the request ends.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Admitted {
    /// A healthy upstream's request.
    Healthy,
    /// A half-open upstream's single request, in the spell it was taken in.
    Trial { spell: u64 },
}

#[derive(Debug, Clone)]
pub struct Breaker {
    state: State,
    /// Half-open spells begun so far.
    spells: u64,
    /// Times it has opened so far: what a probe notes when it begins
    /// ([`Breaker::opened`]), so its result is not taken for news of an
    /// opening it began before.
    opened: u64,
    /// Times it has begun draining so far, for the same reason.
    drained: u64,
}

impl Default for Breaker {
    fn default() -> Self {
        Self::new()
    }
}

impl Breaker {
    /// A breaker for an upstream that has not been probed yet.
    pub fn new() -> Self {
        Self {
            state: State::Unverified,
            spells: 0,
            opened: 0,
            drained: 0,
        }
    }

    /// Times it has opened so far: what a request waiting on the upstream
    /// watches for.
    pub fn opened(&self) -> u64 {
        self.opened
    }

    /// What a probe notes when it begins and hands back with its result
    /// ([`Breaker::on_probe`]).
    pub fn probe_begun(&self) -> ProbeBegun {
        ProbeBegun {
            opened: self.opened,
            drained: self.drained,
        }
    }

    /// Whether it is draining.
    pub fn draining(&self) -> bool {
        self.state == State::Draining
    }

    /// Whether a request could be admitted now: what ranking filters on. It
    /// is a hint, not the gate; [`Breaker::admit`] is.
    pub fn routable(&self) -> bool {
        match self.state {
            State::Healthy { .. } => true,
            State::HalfOpen { taken, .. } => !taken,
            State::Unverified | State::Open { .. } | State::Draining => false,
        }
    }

    /// Whether it takes traffic at all: healthy, or half-open whether or not
    /// its one slot is taken. A taken slot is a request in flight, not a
    /// sign the upstream is gone, so what the catalog publishes does not
    /// flicker with it.
    pub fn serving(&self) -> bool {
        match self.state {
            State::Healthy { .. } | State::HalfOpen { .. } => true,
            State::Unverified | State::Open { .. } | State::Draining => false,
        }
    }

    /// Admit one request now, or refuse it: every request to a healthy
    /// upstream, and to a half-open one only while its slot is free, which
    /// this takes.
    pub fn admit(&mut self) -> Option<Admitted> {
        match &mut self.state {
            State::Healthy { .. } => Some(Admitted::Healthy),
            State::HalfOpen { spell, taken, .. } if !*taken => {
                *taken = true;
                Some(Admitted::Trial { spell: *spell })
            }
            _ => None,
        }
    }

    /// An admitted request has ended. A half-open slot taken in the current
    /// spell is free again; nothing else changes (its verdict, if it had one,
    /// was already recorded).
    pub fn release(&mut self, admitted: Admitted) {
        if let (Admitted::Trial { spell: ended }, State::HalfOpen { spell, taken, .. }) =
            (admitted, &mut self.state)
            && ended == *spell
        {
            *taken = false;
        }
    }

    /// Whether a probe should run now: always for a new, healthy or draining
    /// upstream (the periodic check), and for an open one once its backoff
    /// has passed.
    pub fn probe_due(&self, now: Instant) -> bool {
        match self.state {
            State::Unverified
            | State::Healthy { .. }
            | State::HalfOpen { .. }
            | State::Draining => true,
            State::Open { until, .. } => now >= until,
        }
    }

    /// Whether `admitted` holds the current half-open spell's slot.
    fn is_trial(&self, admitted: Admitted) -> bool {
        matches!(
            (admitted, self.state),
            (Admitted::Trial { spell: held }, State::HalfOpen { spell, .. }) if held == spell
        )
    }

    /// A request the upstream served. A healthy upstream has no failures
    /// counted; a half-open one is healthy if the request was its trial.
    pub fn on_success(&mut self, admitted: Admitted) {
        match self.state {
            State::Healthy { .. } => self.state = State::Healthy { failures: 0 },
            State::HalfOpen { .. } if self.is_trial(admitted) => {
                self.state = State::Healthy { failures: 0 }
            }
            State::HalfOpen { .. } | State::Unverified | State::Open { .. } | State::Draining => {}
        }
    }

    /// A request the upstream failed. Opens a healthy one at the threshold,
    /// and a half-open one at once, its backoff doubled, if the request was
    /// its trial. Returns whether this failure opened it.
    pub fn on_failure(&mut self, admitted: Admitted, now: Instant, config: &BreakerConfig) -> bool {
        let trial = self.is_trial(admitted);
        match &mut self.state {
            State::Healthy { failures } => {
                *failures += 1;
                if *failures >= config.failure_threshold {
                    self.open(now, config.initial_backoff);
                    return true;
                }
                false
            }
            State::HalfOpen { backoff, .. } if trial => {
                let backoff = (*backoff * 2).min(config.max_backoff);
                self.open(now, backoff);
                true
            }
            State::HalfOpen { .. } | State::Unverified | State::Open { .. } | State::Draining => {
                false
            }
        }
    }

    /// The upstream said it is draining: no traffic from now on, and nothing
    /// told it opened. Returns whether this began its drain (it was not
    /// draining already).
    pub fn drain(&mut self) -> bool {
        if self.state == State::Draining {
            return false;
        }
        self.drained += 1;
        self.state = State::Draining;
        true
    }

    /// A refusal that means the upstream is misconfigured (it does not serve
    /// the pinned weights or model, or does not accept the gateway's token):
    /// open at once, whatever the count. Returns whether this opened it (it
    /// was not open already).
    pub fn trip(&mut self, now: Instant, config: &BreakerConfig) -> bool {
        match self.state {
            State::Open { .. } => false,
            State::HalfOpen { backoff, .. } => {
                self.open(now, (backoff * 2).min(config.max_backoff));
                true
            }
            State::Unverified | State::Healthy { .. } | State::Draining => {
                self.open(now, config.initial_backoff);
                true
            }
        }
    }

    /// A probe's result, for a probe begun at `begun`
    /// ([`Breaker::probe_begun`]). Returns whether it made the upstream take
    /// traffic it did not take before: a new upstream verified, an open one
    /// half-open, or a draining one replaced.
    ///
    /// **A probe begun before the breaker last opened or began draining
    /// decides nothing.** It was sent while the upstream was taking traffic,
    /// so its answer may predate whatever opened or drained it; taken as news,
    /// a pass would make the upstream half-open before its backoff had run,
    /// or put a draining one back into service, and a failure would double a
    /// backoff only just set.
    pub fn on_probe(
        &mut self,
        probed: Probed,
        begun: ProbeBegun,
        now: Instant,
        config: &BreakerConfig,
    ) -> bool {
        if begun != self.probe_begun() {
            return false;
        }
        match probed {
            Probed::Serving => {
                let (state, takes_traffic) = match self.state {
                    // A new process at a drained upstream's address, verified
                    // as a new upstream is.
                    State::Unverified | State::Draining => (State::Healthy { failures: 0 }, true),
                    // A periodic probe does not reset the count of failed
                    // requests, nor the backoff: only a served request does.
                    kept @ (State::Healthy { .. } | State::HalfOpen { .. }) => (kept, false),
                    State::Open { backoff, .. } => {
                        self.spells += 1;
                        let half_open = State::HalfOpen {
                            backoff,
                            spell: self.spells,
                            taken: false,
                        };
                        (half_open, true)
                    }
                };
                self.state = state;
                takes_traffic
            }
            Probed::Draining => {
                self.drain();
                false
            }
            Probed::Failed => {
                let backoff = match self.state {
                    State::Open { backoff, .. } | State::HalfOpen { backoff, .. } => {
                        (backoff * 2).min(config.max_backoff)
                    }
                    State::Unverified | State::Healthy { .. } | State::Draining => {
                        config.initial_backoff
                    }
                };
                self.open(now, backoff);
                false
            }
        }
    }

    fn open(&mut self, now: Instant, backoff: Duration) {
        self.opened += 1;
        self.state = State::Open {
            until: now + backoff,
            backoff,
        };
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A probe begun and answered with nothing in between.
    fn probe(b: &mut Breaker, ok: bool, now: Instant) -> bool {
        let begun = b.probe_begun();
        b.on_probe(outcome(ok), begun, now, &CONFIG)
    }

    fn outcome(ok: bool) -> Probed {
        if ok { Probed::Serving } else { Probed::Failed }
    }

    const CONFIG: BreakerConfig = BreakerConfig {
        failure_threshold: 3,
        initial_backoff: Duration::from_secs(5),
        max_backoff: Duration::from_secs(40),
    };

    #[test]
    fn a_new_upstream_takes_no_traffic_until_a_probe_passes() {
        let now = Instant::now();
        let mut b = Breaker::new();
        assert!(!b.routable());
        assert!(b.probe_due(now));
        probe(&mut b, true, now);
        assert!(b.routable());

        let mut failed = Breaker::new();
        probe(&mut failed, false, now);
        assert!(!failed.routable());
        assert!(!failed.probe_due(now));
        assert!(failed.probe_due(now + CONFIG.initial_backoff));
    }

    /// Serving is taking traffic at all: verified and not open. A half-open
    /// upstream whose one slot is taken admits nothing more now, but serves.
    #[test]
    fn an_upstream_serves_from_its_first_passing_probe_until_it_opens() {
        let now = Instant::now();
        let later = now + CONFIG.initial_backoff;
        let mut b = Breaker::new();
        assert!(!b.serving(), "unverified");
        probe(&mut b, true, now);
        assert!(b.serving());
        b.trip(now, &CONFIG);
        assert!(!b.serving(), "open");
        probe(&mut b, true, later);
        assert!(b.serving(), "half-open");
        let trial = b.admit().unwrap();
        assert!(!b.routable());
        assert!(b.serving(), "half-open, its slot taken");
        b.on_failure(trial, later, &CONFIG);
        assert!(!b.serving(), "open again");
    }

    #[test]
    fn consecutive_failures_open_and_a_success_resets_the_count() {
        let now = Instant::now();
        let mut b = Breaker::new();
        probe(&mut b, true, now);
        b.on_failure(Admitted::Healthy, now, &CONFIG);
        b.on_failure(Admitted::Healthy, now, &CONFIG);
        b.on_success(Admitted::Healthy);
        assert!(!b.on_failure(Admitted::Healthy, now, &CONFIG));
        assert!(!b.on_failure(Admitted::Healthy, now, &CONFIG));
        assert!(b.routable(), "two consecutive failures stay below three");
        assert!(
            b.on_failure(Admitted::Healthy, now, &CONFIG),
            "the failure that opens it says so"
        );
        assert!(!b.routable());
        assert!(!b.probe_due(now + CONFIG.initial_backoff / 2));
        assert!(b.probe_due(now + CONFIG.initial_backoff));
    }

    /// Opening is reported once, by the call that opened it: a trip or a
    /// failure while already open changes nothing and says so.
    #[test]
    fn only_the_transition_to_open_is_reported() {
        let now = Instant::now();
        let mut b = Breaker::new();
        probe(&mut b, true, now);
        assert!(b.trip(now, &CONFIG));
        assert!(!b.trip(now, &CONFIG));
        assert!(!b.on_failure(Admitted::Healthy, now, &CONFIG));
    }

    #[test]
    fn a_passing_periodic_probe_keeps_the_failure_count() {
        let now = Instant::now();
        let mut b = Breaker::new();
        probe(&mut b, true, now);
        b.on_failure(Admitted::Healthy, now, &CONFIG);
        b.on_failure(Admitted::Healthy, now, &CONFIG);
        probe(&mut b, true, now);
        b.on_failure(Admitted::Healthy, now, &CONFIG);
        assert!(!b.routable());
    }

    #[test]
    fn failed_probes_double_the_backoff_up_to_the_ceiling() {
        let mut now = Instant::now();
        let mut b = Breaker::new();
        probe(&mut b, true, now);
        b.trip(now, &CONFIG);
        let mut expected = CONFIG.initial_backoff;
        for _ in 0..6 {
            assert!(!b.probe_due(now + expected - Duration::from_millis(1)));
            now += expected;
            assert!(b.probe_due(now));
            probe(&mut b, false, now);
            expected = (expected * 2).min(CONFIG.max_backoff);
        }
        assert_eq!(expected, CONFIG.max_backoff);
        now += expected;
        probe(&mut b, true, now);
        assert!(b.routable());
    }

    /// An upstream that passes its probes and fails its requests: each
    /// passing probe lets one request through at a time and keeps the
    /// backoff, each failed request doubles it, and only a served request
    /// closes the breaker and forgets it.
    #[test]
    fn a_passing_probe_does_not_reset_the_backoff_until_a_request_is_served() {
        let mut now = Instant::now();
        let mut b = Breaker::new();
        probe(&mut b, true, now);
        b.trip(now, &CONFIG);
        let mut expected = CONFIG.initial_backoff;
        for _ in 0..6 {
            assert!(!b.probe_due(now + expected - Duration::from_millis(1)));
            now += expected;
            assert!(b.probe_due(now));
            probe(&mut b, true, now);
            let trial = b.admit().expect("half-open takes a request");
            assert_eq!(b.admit(), None, "one at a time");
            // A periodic probe passing again changes nothing.
            probe(&mut b, true, now);
            assert_eq!(b.admit(), None);
            b.on_failure(trial, now, &CONFIG);
            b.release(trial);
            assert!(!b.routable(), "one failure opens it again");
            assert_eq!(b.admit(), None);
            expected = (expected * 2).min(CONFIG.max_backoff);
        }
        assert_eq!(expected, CONFIG.max_backoff);
        now += expected;
        probe(&mut b, true, now);
        let trial = b.admit().unwrap();
        b.on_success(trial);
        b.release(trial);
        assert!(
            (0..5).all(|_| b.admit() == Some(Admitted::Healthy)),
            "a served request closes it"
        );
        // Healthy again: back to the threshold and the initial backoff.
        b.on_failure(Admitted::Healthy, now, &CONFIG);
        b.on_failure(Admitted::Healthy, now, &CONFIG);
        assert!(b.routable());
        b.on_failure(Admitted::Healthy, now, &CONFIG);
        assert!(!b.routable());
        assert!(b.probe_due(now + CONFIG.initial_backoff));
    }

    /// A half-open slot is taken by admission itself and given back when its
    /// request ends without a verdict; a slot taken in an earlier spell is
    /// never given back to a later one.
    #[test]
    fn a_half_open_slot_is_taken_at_admission_and_given_back_once() {
        let now = Instant::now();
        let later = now + CONFIG.initial_backoff;
        let mut b = Breaker::new();
        probe(&mut b, true, now);
        assert_eq!(b.admit(), Some(Admitted::Healthy));
        b.trip(now, &CONFIG);
        assert_eq!(b.admit(), None, "open admits nothing");
        probe(&mut b, true, later);
        let first = b.admit().unwrap();
        assert!(!b.routable());
        assert_eq!(b.admit(), None);
        // Ended with no verdict (its client left): the slot is free again.
        b.release(first);
        let second = b.admit().unwrap();
        // It fails; a new spell begins after the backoff, and the first
        // spell's slot given back now frees nothing in it.
        b.on_failure(second, later, &CONFIG);
        let again = later + CONFIG.initial_backoff * 2;
        probe(&mut b, true, again);
        let third = b.admit().unwrap();
        b.release(second);
        assert_eq!(b.admit(), None, "the stale release freed nothing");
        b.release(third);
        assert!(b.admit().is_some());
    }

    /// A request admitted before the upstream opened, or in an earlier
    /// half-open spell, and still in flight decides nothing for the current
    /// spell: only the request holding its slot closes it or opens it again.
    #[test]
    fn only_the_current_trial_decides_a_half_open_upstream() {
        let now = Instant::now();
        let mut b = Breaker::new();
        probe(&mut b, true, now);
        let old = b.admit().unwrap();
        b.trip(now, &CONFIG);
        let second = now + CONFIG.initial_backoff;
        probe(&mut b, true, second);
        let trial = b.admit().unwrap();

        b.on_success(old);
        assert_eq!(
            b.admit(),
            None,
            "an earlier request's success closes nothing"
        );
        b.on_failure(old, second, &CONFIG);
        assert!(b.probe_due(second), "nor does its failure open it");

        // The trial fails: open, the backoff doubled.
        b.on_failure(trial, second, &CONFIG);
        let third = second + CONFIG.initial_backoff * 2;
        assert!(!b.probe_due(third - Duration::from_millis(1)));
        probe(&mut b, true, third);
        let next = b.admit().unwrap();

        // The earlier spell's trial is as stale as the healthy request.
        b.on_success(trial);
        assert_eq!(b.admit(), None);
        b.on_failure(trial, third, &CONFIG);
        assert!(b.probe_due(third));

        b.on_success(next);
        assert_eq!(b.admit(), Some(Admitted::Healthy));
    }

    /// A probe begun while the upstream took traffic, answered after
    /// requests opened it, decides nothing: a pass does not make it
    /// half-open before its backoff has run, and a failure does not double
    /// the backoff its opening set. The next probe, begun once the backoff
    /// has passed, decides as usual.
    #[test]
    fn a_probe_begun_before_the_upstream_opened_decides_nothing() {
        let now = Instant::now();
        for ok in [true, false] {
            let mut b = Breaker::new();
            probe(&mut b, true, now);
            let begun = b.probe_begun();
            for _ in 0..CONFIG.failure_threshold {
                b.on_failure(Admitted::Healthy, now, &CONFIG);
            }
            assert!(!b.routable());
            assert!(!b.on_probe(outcome(ok), begun, now, &CONFIG), "{ok}");
            assert!(!b.routable(), "{ok}: still open");
            assert_eq!(b.admit(), None, "{ok}");
            assert!(!b.probe_due(now + CONFIG.initial_backoff / 2), "{ok}");
            let later = now + CONFIG.initial_backoff;
            assert!(b.probe_due(later), "{ok}: the backoff is the opening's");
            assert!(probe(&mut b, true, later), "{ok}: half-open now");
            assert!(b.admit().is_some(), "{ok}");
        }

        // Opened again by a half-open trial's failure while a probe is out.
        let mut b = Breaker::new();
        probe(&mut b, true, now);
        b.trip(now, &CONFIG);
        let later = now + CONFIG.initial_backoff;
        probe(&mut b, true, later);
        let trial = b.admit().unwrap();
        let begun = b.probe_begun();
        b.on_failure(trial, later, &CONFIG);
        assert!(!b.on_probe(Probed::Serving, begun, later, &CONFIG));
        assert_eq!(b.admit(), None);
    }

    /// A draining upstream takes nothing new, whether a refusal or a probe
    /// said so, and is not opened: nothing waiting on it sees an opening, and
    /// what it serves meanwhile counts for nothing. It is probed every
    /// interval; a pass is a new process at its address and serves at once,
    /// a failure is the node gone, and opens it.
    #[test]
    fn a_draining_upstream_is_withdrawn_without_opening() {
        let now = Instant::now();
        for by_probe in [false, true] {
            let mut b = Breaker::new();
            probe(&mut b, true, now);
            let opened = b.opened();
            if by_probe {
                let begun = b.probe_begun();
                assert!(!b.on_probe(Probed::Draining, begun, now, &CONFIG));
            } else {
                assert!(b.drain(), "it began draining");
                assert!(!b.drain(), "once");
            }
            assert!(b.draining());
            assert!(!b.routable() && !b.serving());
            assert_eq!(b.admit(), None);
            assert_eq!(b.opened(), opened, "{by_probe}: not an opening");
            for _ in 0..CONFIG.failure_threshold {
                b.on_failure(Admitted::Healthy, now, &CONFIG);
            }
            b.on_success(Admitted::Healthy);
            assert!(b.draining(), "{by_probe}: its requests decide nothing");
            assert!(b.probe_due(now), "{by_probe}: probed every interval");
            assert!(!probe(&mut b, false, now) && !b.draining(), "gone: open");
            assert_eq!(b.opened(), opened + 1);
            assert!(!b.probe_due(now));

            let mut b = Breaker::new();
            probe(&mut b, true, now);
            b.drain();
            assert!(probe(&mut b, true, now), "{by_probe}: replaced, it serves");
            assert!(b.routable() && b.admit() == Some(Admitted::Healthy));
        }

        // A half-open upstream that drains gives its trial nothing to decide.
        let mut b = Breaker::new();
        probe(&mut b, true, now);
        b.trip(now, &CONFIG);
        probe(&mut b, true, now + CONFIG.initial_backoff);
        let trial = b.admit().unwrap();
        b.drain();
        b.on_success(trial);
        b.release(trial);
        assert!(b.draining() && !b.routable());
    }

    /// A probe begun before the upstream began draining, which passes, does
    /// not put it back into service: its answer may be from before the drain.
    #[test]
    fn a_probe_begun_before_a_drain_decides_nothing() {
        let now = Instant::now();
        let mut b = Breaker::new();
        probe(&mut b, true, now);
        let begun = b.probe_begun();
        b.drain();
        assert!(!b.on_probe(Probed::Serving, begun, now, &CONFIG));
        assert!(b.draining() && !b.routable());
        assert!(probe(&mut b, true, now), "a probe begun since decides");
    }

    /// A probe says it made the upstream take traffic only when it did: a
    /// new upstream verified, or an open one half-open; never a pass that
    /// changes nothing, a half-open one whose slot is taken among them.
    #[test]
    fn a_probe_reports_only_the_change_that_lets_traffic_in() {
        let now = Instant::now();
        let mut b = Breaker::new();
        assert!(probe(&mut b, true, now), "verified");
        assert!(!probe(&mut b, true, now), "healthy already");
        b.trip(now, &CONFIG);
        let later = now + CONFIG.initial_backoff;
        assert!(probe(&mut b, true, later), "half-open");
        let trial = b.admit().unwrap();
        assert!(!b.routable());
        assert!(!probe(&mut b, true, later), "its slot is taken: no change");
        assert!(!probe(&mut b, true, later), "still none");
        b.on_success(trial);
        b.release(trial);
        assert!(!probe(&mut b, true, later), "healthy");
        assert!(!probe(&mut b, false, later), "a failure lets nothing in");
    }

    /// A failing probe of a half-open upstream doubles the backoff too.
    #[test]
    fn a_failing_probe_of_a_half_open_upstream_doubles_the_backoff() {
        let now = Instant::now();
        let mut b = Breaker::new();
        probe(&mut b, true, now);
        b.trip(now, &CONFIG);
        let later = now + CONFIG.initial_backoff;
        probe(&mut b, true, later);
        probe(&mut b, false, later);
        assert!(!b.probe_due(later + CONFIG.initial_backoff * 2 - Duration::from_millis(1)));
        assert!(b.probe_due(later + CONFIG.initial_backoff * 2));
    }

    #[test]
    fn a_trip_opens_at_once_and_a_failing_healthy_probe_too() {
        let now = Instant::now();
        let mut b = Breaker::new();
        probe(&mut b, true, now);
        b.trip(now, &CONFIG);
        assert!(!b.routable());

        let mut c = Breaker::new();
        probe(&mut c, true, now);
        probe(&mut c, false, now);
        assert!(!c.routable());
    }
}
