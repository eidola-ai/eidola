//! The host time the executor's steps spend in each stage, summed and kept as
//! histograms by the step's target rows, cheap enough to stay on.
//!
//! A step is timed from one monotonic clock read at each stage boundary. Each interval
//! goes to exactly one stage ([`Stage`]), so a step's stages add up to its whole time,
//! which is kept apart, from the step's first read to its last.
//! At the step's end, each stage's time in that step, and the step's total, go into
//! the bucket of the step's target rows ([`ROW_BUCKETS`]): a count, a sum, and a
//! histogram of eight bins per doubling of nanoseconds, which gives percentiles to
//! within about 6 %. Everything is allocated up front, so the step path neither
//! allocates nor logs. The timers read the clock and nothing else: no launch, copy or
//! output depends on them.

use std::time::Instant;

/// A stage of a step on the host.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Stage {
    /// The pools' maintenance before the rows (`crate::pools::maintain`).
    Maintain,
    /// The rows from the step's sequences, and their checks.
    Rows,
    /// The rung, the scratch's reservation and the program's tables.
    Build,
    /// Tables copied to the device, with any drain the table ring's wrap waits for, and
    /// the seats' resident tables updated from them.
    Upload,
    /// The program's launches queued, or its graphs replayed (and captured, the first
    /// time).
    Launch,
    /// The read-back of the step's tokens (and logits, when asked for). The device's
    /// remaining work on the step shows here.
    Readback,
    /// The rest: the drafter's rows at the accepted drafts, the kept streams, the status
    /// read that waits for them, the tags and the slots; a rowless step's idle scrub.
    Post,
}

impl Stage {
    pub const ALL: [Stage; 7] = [
        Stage::Maintain,
        Stage::Rows,
        Stage::Build,
        Stage::Upload,
        Stage::Launch,
        Stage::Readback,
        Stage::Post,
    ];

    pub fn name(self) -> &'static str {
        match self {
            Stage::Maintain => "maintain",
            Stage::Rows => "rows",
            Stage::Build => "build",
            Stage::Upload => "upload",
            Stage::Launch => "launch",
            Stage::Readback => "readback",
            Stage::Post => "post",
        }
    }
}

const STAGES: usize = Stage::ALL.len();

/// The idle clock's kind for the time between steps ([`crate::memory::IdleTimes`]); a
/// stage's kind is its index in [`Stage::ALL`].
pub const IDLE_BETWEEN: usize = STAGES;
const _: () = assert!(IDLE_BETWEEN < crate::memory::IDLE_KINDS);

/// The name of idle kind `kind`: its stage's, or `between`.
pub fn idle_kind_name(kind: usize) -> &'static str {
    Stage::ALL.get(kind).map_or("between", |s| s.name())
}
/// The stages and the step's total.
const SERIES: usize = STAGES + 1;

/// The buckets of a step's target rows (its host tokens and drafts), inclusive.
pub const ROW_BUCKETS: [(u32, u32); 8] = [
    (0, 0),
    (1, 1),
    (2, 8),
    (9, 64),
    (65, 256),
    (257, 1024),
    (1025, 2048),
    (2049, u32::MAX),
];

const BUCKETS: usize = ROW_BUCKETS.len();
const PER_DOUBLING: usize = 8;
/// Bins to 2⁴⁰ ns (about 18 minutes); longer times fall in the last.
const BINS: usize = PER_DOUBLING * 39;

fn bucket_of(rows: usize) -> usize {
    let rows = u32::try_from(rows).unwrap_or(u32::MAX);
    ROW_BUCKETS
        .iter()
        .position(|&(lo, hi)| lo <= rows && rows <= hi)
        .unwrap_or(BUCKETS - 1)
}

/// The bin of `ns`: below 8 one per nanosecond, from 8 eight per doubling.
fn bin_of(ns: u64) -> usize {
    let i = if ns < PER_DOUBLING as u64 {
        (ns & 7) as usize
    } else {
        let e = 63 - ns.leading_zeros() as usize;
        let sub = ((ns >> (e - 3)) & 7) as usize;
        PER_DOUBLING * (e - 2) + sub
    };
    i.min(BINS - 1)
}

/// The nanoseconds bin `i` holds, `[lo, hi)`.
fn bin_range(i: usize) -> (u64, u64) {
    if i < PER_DOUBLING {
        return (i as u64, i as u64 + 1);
    }
    let e = i / PER_DOUBLING + 2;
    let sub = (i % PER_DOUBLING) as u64;
    let width = 1u64 << (e - 3);
    ((8 + sub) * width, (9 + sub) * width)
}

/// One stage's (or the total's) times in one row bucket.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StageTimes {
    /// The bucket's target rows, inclusive.
    pub rows: (u32, u32),
    /// [`Stage::name`], or `"step"` for the whole step.
    pub stage: &'static str,
    pub steps: u64,
    pub sum_ns: u64,
    pub sum_us: f64,
    pub p50_us: f64,
    pub p90_us: f64,
    pub p99_us: f64,
    /// The upper bound of the highest bin with a step.
    pub max_us: f64,
}

/// The executor's step timers: the step in progress, and every finished step's stages
/// by row bucket.
#[derive(Clone, Debug)]
pub struct HostTimes {
    running: bool,
    cur: Stage,
    began: Instant,
    last: Instant,
    step: [u64; STAGES],
    count: [[u64; SERIES]; BUCKETS],
    sum_ns: [[u64; SERIES]; BUCKETS],
    /// `BUCKETS × SERIES × BINS` counts.
    bins: Vec<u32>,
}

impl Default for HostTimes {
    fn default() -> Self {
        HostTimes {
            running: false,
            cur: Stage::Maintain,
            began: Instant::now(),
            last: Instant::now(),
            step: [0; STAGES],
            count: [[0; SERIES]; BUCKETS],
            sum_ns: [[0; SERIES]; BUCKETS],
            bins: vec![0; BUCKETS * SERIES * BINS],
        }
    }
}

impl HostTimes {
    fn at(bucket: usize, series: usize) -> usize {
        (bucket * SERIES + series) * BINS
    }

    /// Starts a step in [`Stage::Maintain`], dropping a step that never finished.
    pub(crate) fn start(&mut self) {
        self.step = [0; STAGES];
        self.cur = Stage::Maintain;
        self.running = true;
        self.last = Instant::now();
        self.began = self.last;
    }

    /// Ends the current stage and enters `s`, returning the stage it ended. Outside a
    /// step, it only returns the current stage.
    pub(crate) fn enter(&mut self, s: Stage) -> Stage {
        let was = self.cur;
        if self.running {
            let now = Instant::now();
            self.lap(now);
            self.cur = s;
        }
        was
    }

    fn lap(&mut self, now: Instant) {
        let ns = u64::try_from(now.duration_since(self.last).as_nanos()).unwrap_or(u64::MAX);
        self.step[self.cur as usize] = self.step[self.cur as usize].saturating_add(ns);
        self.last = now;
    }

    /// Ends the step, recording its stages in the bucket of its `rows` target rows.
    pub(crate) fn finish(&mut self, rows: usize) {
        self.finish_at(rows, Instant::now());
    }

    fn finish_at(&mut self, rows: usize, now: Instant) {
        if !self.running {
            return;
        }
        self.lap(now);
        self.running = false;
        let b = bucket_of(rows);
        let total = u64::try_from(now.duration_since(self.began).as_nanos()).unwrap_or(u64::MAX);
        for (series, ns) in self.step.into_iter().chain([total]).enumerate() {
            self.count[b][series] += 1;
            self.sum_ns[b][series] = self.sum_ns[b][series].saturating_add(ns);
            let i = Self::at(b, series) + bin_of(ns);
            self.bins[i] = self.bins[i].saturating_add(1);
        }
    }

    /// The steps finished since `earlier` (the same timers, read before).
    pub fn since(&self, earlier: &HostTimes) -> HostTimes {
        let mut d = self.clone();
        d.running = false;
        for b in 0..BUCKETS {
            for s in 0..SERIES {
                d.count[b][s] = d.count[b][s].saturating_sub(earlier.count[b][s]);
                d.sum_ns[b][s] = d.sum_ns[b][s].saturating_sub(earlier.sum_ns[b][s]);
            }
        }
        for (x, e) in d.bins.iter_mut().zip(&earlier.bins) {
            *x = x.saturating_sub(*e);
        }
        d
    }

    /// Steps finished.
    pub fn steps(&self) -> u64 {
        self.count.iter().map(|c| c[STAGES]).sum()
    }

    /// Every bucket with a step: each stage's times, then the whole step's.
    pub fn summary(&self) -> Vec<StageTimes> {
        let names = Stage::ALL.map(Stage::name);
        let mut out = Vec::new();
        for (b, &rows) in ROW_BUCKETS.iter().enumerate() {
            if self.count[b][STAGES] == 0 {
                continue;
            }
            for s in 0..SERIES {
                let bins = &self.bins[Self::at(b, s)..Self::at(b, s) + BINS];
                let steps = self.count[b][s];
                out.push(StageTimes {
                    rows,
                    stage: names.get(s).copied().unwrap_or("step"),
                    steps,
                    sum_ns: self.sum_ns[b][s],
                    sum_us: self.sum_ns[b][s] as f64 / 1e3,
                    p50_us: quantile(bins, steps, 500),
                    p90_us: quantile(bins, steps, 900),
                    p99_us: quantile(bins, steps, 990),
                    max_us: bins
                        .iter()
                        .rposition(|&c| c > 0)
                        .map_or(0.0, |i| bin_range(i).1 as f64 / 1e3),
                });
            }
        }
        out
    }
}

/// The quantile of `per_mille` thousandths of `steps` steps in `bins`, in microseconds:
/// the middle of the bin that holds it.
fn quantile(bins: &[u32], steps: u64, per_mille: u64) -> f64 {
    if steps == 0 {
        return 0.0;
    }
    let rank = (steps * per_mille).div_ceil(1000).clamp(1, steps);
    let mut seen = 0u64;
    for (i, &c) in bins.iter().enumerate() {
        seen += u64::from(c);
        if seen >= rank {
            let (lo, hi) = bin_range(i);
            return (lo + hi) as f64 / 2e3;
        }
    }
    0.0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bins_cover_the_nanoseconds_in_order() {
        let mut next = 0u64;
        for i in 0..BINS - 1 {
            let (lo, hi) = bin_range(i);
            assert_eq!(lo, next, "bin {i} starts where the one before ended");
            assert!(hi > lo);
            assert_eq!(bin_of(lo), i);
            assert_eq!(bin_of(hi - 1), i);
            if hi - lo > 1 {
                // Eight a doubling: no bin wider than an eighth of its start.
                assert!((hi - lo) * 8 <= lo, "bin {i}: [{lo}, {hi})");
            }
            next = hi;
        }
        assert_eq!(bin_of(u64::MAX), BINS - 1);
        assert_eq!(bin_of(next), BINS - 1);
    }

    #[test]
    fn rows_fall_in_their_buckets() {
        for (rows, b) in [(0, 0), (1, 1), (2, 2), (8, 2), (9, 3), (256, 4), (2048, 6)] {
            assert_eq!(bucket_of(rows), b, "{rows} rows");
        }
        assert_eq!(bucket_of(2049), 7);
        assert_eq!(bucket_of(usize::MAX), 7);
    }

    /// A step of explicit stage times, its whole time their sum.
    fn record(t: &mut HostTimes, rows: usize, ns: [u64; STAGES]) {
        let now = Instant::now();
        let whole = std::time::Duration::from_nanos(ns.iter().sum());
        t.running = true;
        t.step = ns;
        t.began = now.checked_sub(whole).expect("a clock past the step");
        t.last = now;
        t.finish_at(rows, now);
    }

    #[test]
    fn percentiles_and_differences() {
        let mut t = HostTimes::default();
        for k in 1..=100u64 {
            record(&mut t, 1, [k * 1000, 0, 0, 0, 0, 0, 0]);
        }
        let before = t.clone();
        for _ in 0..10 {
            record(&mut t, 300, [0, 0, 5_000_000, 0, 0, 0, 0]);
        }
        let s = t.summary();
        let one = |stage: &str, rows: u32| {
            *s.iter()
                .find(|x| x.stage == stage && x.rows.0 <= rows && rows <= x.rows.1)
                .expect("a bucket")
        };
        let m = one("maintain", 1);
        assert_eq!(m.steps, 100);
        assert_eq!(m.sum_ns, 5_050_000, "{m:?}");
        for (p, want) in [(m.p50_us, 50.0), (m.p90_us, 90.0), (m.p99_us, 99.0)] {
            assert!((p - want).abs() <= want * 0.07, "{p} for {want}");
        }
        assert!(m.max_us >= 100.0 && m.max_us <= 100.0 * 1.13, "{m:?}");
        assert_eq!(one("step", 1).sum_ns, m.sum_ns);
        assert_eq!(one("build", 300).steps, 10);
        assert_eq!(t.steps(), 110);

        let d = t.since(&before);
        assert_eq!(d.steps(), 10);
        let ds = d.summary();
        assert!(ds.iter().all(|x| x.rows == (257, 1024)), "{ds:?}");
        let b = ds.iter().find(|x| x.stage == "build").expect("build");
        assert!((b.p50_us - 5000.0).abs() <= 5000.0 * 0.07, "{b:?}");
    }

    #[test]
    fn a_step_is_its_stages() {
        let mut t = HostTimes::default();
        assert_eq!(t.enter(Stage::Build), Stage::Maintain, "outside a step");
        t.finish(3);
        assert_eq!(t.steps(), 0, "no step was started");
        t.start();
        t.enter(Stage::Rows);
        let was = t.enter(Stage::Upload);
        assert_eq!(was, Stage::Rows);
        t.enter(was);
        t.enter(Stage::Post);
        t.finish(3);
        assert_eq!(t.steps(), 1);
        let s = t.summary();
        assert_eq!(s.len(), SERIES);
        let stages: u64 = s
            .iter()
            .filter(|x| x.stage != "step")
            .map(|x| x.sum_ns)
            .sum();
        let total = s.iter().find(|x| x.stage == "step").expect("step").sum_ns;
        assert_eq!(stages, total);
        assert!(s.iter().all(|x| x.steps == 1 && x.rows == (2, 8)));
    }
}
