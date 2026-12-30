//! Bounds on the work a test does, in CPU time of its own thread, which a busy
//! machine does not stretch as it does the time on the clock.

use std::time::Duration;

use rustix::time::{ClockId, clock_gettime};

/// The CPU time `work` takes on this thread, and what it returns.
pub(crate) fn of<T>(work: impl FnOnce() -> T) -> (Duration, T) {
    let now = || {
        let t = clock_gettime(ClockId::ThreadCPUTime);
        Duration::new(t.tv_sec as u64, t.tv_nsec as u32)
    };
    let started = now();
    let out = work();
    (now() - started, out)
}

/// Asserts that the time `work` returns for a size grows linearly with it: 16 times
/// the size takes about 16 times as long, where quadratic work takes 256 times. Each
/// size counts at its best of three.
pub(crate) fn assert_linear(size: usize, work: impl Fn(usize) -> Duration) {
    let best = |n: usize| (0..3).map(|_| work(n)).min().expect("three runs");
    let (small, large) = (best(size), best(16 * size));
    assert!(
        large < small * 64,
        "{size}: {small:?}, {}: {large:?}",
        16 * size
    );
}
