//! Where spend proofs are verified and credentials signed, and how many at
//! once.
//!
//! Verifying an ACT spend proof is dozens of P-384 multi-scalar
//! multiplications, and the chat spend and refund recovery verify before
//! anything is paid: anyone holding a public key id can send a well-formed
//! proof that fails only at the end. Signing an issuance is the same kind of
//! work, and a relayed authorization can be presented again at no cost. So
//! none of it runs on the async workers, which serve every stream, timer and
//! request, but on a blocking thread, and only [`ProofVerifier`]'s threads'
//! worth at once.
//!
//! Two kinds of work share those threads. Unpaid work (a spend's proofs
//! before its nullifiers are recorded, a recovery's, an issuance) waits for
//! one only briefly and behind a bounded queue, and is otherwise refused at
//! once ([`ServerError::Overloaded`]): nothing was recorded, so nothing is
//! charged or lost, and its client asks again. Paid work (signing the refund
//! of a spend already recorded) is never refused, and is handed a thread
//! before any unpaid work waiting, so a flood of unpaid proofs delays a
//! refund owed by at most the work already running. Paid work cannot starve
//! the unpaid in turn: each refund owed is a spend some unpaid verification
//! admitted.

use std::collections::VecDeque;
use std::num::NonZeroUsize;
use std::sync::{Arc, Mutex, PoisonError};
use std::time::Duration;

use tokio::sync::{Semaphore, oneshot};

use crate::error::ServerError;

/// How many unpaid verifications may wait for a thread, per thread.
pub const QUEUED_PER_THREAD: usize = 4;

/// The longest an unpaid verification waits for a thread before it is
/// refused.
pub const ADMISSION_WAIT: Duration = Duration::from_secs(2);

/// The proofs being verified, and those waiting to be: at most `threads` run
/// at once, paid work first; at most [`QUEUED_PER_THREAD`] unpaid per thread
/// more wait.
#[derive(Clone)]
pub struct ProofVerifier {
    /// The threads, and who waits for one.
    threads: Arc<Threads>,
    /// One permit per unpaid verification admitted, running or waiting.
    admitted: Arc<Semaphore>,
    wait: Duration,
}

impl Default for ProofVerifier {
    fn default() -> Self {
        Self::new(default_threads())
    }
}

/// Half this machine's parallelism, and at least one: the async workers keep
/// the rest whatever proofs arrive.
pub fn default_threads() -> NonZeroUsize {
    let cores = std::thread::available_parallelism().map_or(1, NonZeroUsize::get);
    NonZeroUsize::new(cores / 2).unwrap_or(NonZeroUsize::MIN)
}

impl ProofVerifier {
    /// Verify on at most `threads` threads at once.
    pub fn new(threads: NonZeroUsize) -> Self {
        Self::with_wait(threads, ADMISSION_WAIT)
    }

    /// [`ProofVerifier::new`], waiting `wait` for a thread rather than
    /// [`ADMISSION_WAIT`].
    pub fn with_wait(threads: NonZeroUsize, wait: Duration) -> Self {
        let threads = threads.get();
        Self {
            threads: Arc::new(Threads::new(threads)),
            admitted: Arc::new(Semaphore::new(threads * (1 + QUEUED_PER_THREAD))),
            wait,
        }
    }

    /// Run `work`, unpaid (nothing recorded for it yet), on a blocking thread
    /// once one of this verifier's is free and no paid work waits for it:
    /// refused when the queue is full, or when no thread frees within the
    /// wait. Admission is held until `work` returns, even if the caller has
    /// gone.
    pub async fn unpaid<T: Send + 'static>(
        &self,
        work: impl FnOnce() -> T + Send + 'static,
    ) -> Result<T, ServerError> {
        let Ok(admitted) = self.admitted.clone().try_acquire_owned() else {
            return Err(overloaded());
        };
        let thread = match tokio::time::timeout(self.wait, self.threads.take(Turn::Unpaid)).await {
            Ok(Ok(thread)) => thread,
            Ok(Err(closed)) => return Err(closed),
            Err(_) => return Err(overloaded()),
        };
        run(work, (admitted, thread)).await
    }

    /// Run `work`, a verification for a spend already recorded (signing its
    /// refund), on a blocking thread once one of this verifier's is free,
    /// ahead of any unpaid work waiting. Never refused: a recorded spend's
    /// refund is owed.
    pub async fn paid<T: Send + 'static>(
        &self,
        work: impl FnOnce() -> T + Send + 'static,
    ) -> Result<T, ServerError> {
        let thread = self.threads.take(Turn::Paid).await?;
        run(work, thread).await
    }
}

/// Which queue a caller waits for a thread in.
#[derive(Clone, Copy)]
enum Turn {
    Paid,
    Unpaid,
}

/// The verifier's threads: how many are idle, and who waits for one. A thread
/// given up goes straight to the first paid waiter, else the first unpaid
/// one, else back to idle; so a thread is idle only while nobody waits.
struct Threads {
    queue: Mutex<Queue>,
}

struct Queue {
    idle: usize,
    paid: VecDeque<oneshot::Sender<Thread>>,
    unpaid: VecDeque<oneshot::Sender<Thread>>,
}

/// One of the verifier's threads, held until dropped, when it passes on.
struct Thread(Option<Arc<Threads>>);

impl Threads {
    fn new(threads: usize) -> Self {
        Self {
            queue: Mutex::new(Queue {
                idle: threads,
                paid: VecDeque::new(),
                unpaid: VecDeque::new(),
            }),
        }
    }

    fn queue(&self) -> std::sync::MutexGuard<'_, Queue> {
        self.queue.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// A thread, once one is free and it is `turn`'s. A caller that stops
    /// waiting leaves its place in the queue to the next.
    async fn take(self: &Arc<Self>, turn: Turn) -> Result<Thread, ServerError> {
        let handed = {
            let mut queue = self.queue();
            if queue.idle > 0 {
                queue.idle -= 1;
                return Ok(Thread(Some(self.clone())));
            }
            let (handover, handed) = oneshot::channel();
            let waiting = match turn {
                Turn::Paid => &mut queue.paid,
                Turn::Unpaid => &mut queue.unpaid,
            };
            // Places whose callers stopped waiting, so a queue holds at most
            // the callers waiting now and those gone since the last arrival.
            waiting.retain(|place| !place.is_closed());
            waiting.push_back(handover);
            handed
        };
        handed
            .await
            .map_err(|_| ServerError::Internal("the proof verifier is closed".to_string()))
    }

    /// Pass a thread on: to the first caller still waiting, paid first.
    fn release(self: Arc<Self>) {
        let mut threads = self;
        loop {
            let next = {
                let mut queue = threads.queue();
                let next = queue.paid.pop_front().or_else(|| queue.unpaid.pop_front());
                let Some(next) = next else {
                    queue.idle += 1;
                    return;
                };
                next
            };
            // Sent outside the lock: a thread refused here, or dropped with a
            // receiver that stops waiting after this succeeds, comes back
            // through `release`.
            match next.send(Thread(Some(threads))) {
                Ok(()) => return,
                Err(mut unsent) => match unsent.0.take() {
                    Some(back) => threads = back,
                    None => return,
                },
            }
        }
    }
}

impl Drop for Thread {
    fn drop(&mut self) {
        if let Some(threads) = self.0.take() {
            threads.release();
        }
    }
}

async fn run<T: Send + 'static, P: Send + 'static>(
    work: impl FnOnce() -> T + Send + 'static,
    permits: P,
) -> Result<T, ServerError> {
    tokio::task::spawn_blocking(move || {
        let _permits = permits;
        work()
    })
    .await
    .map_err(|_| ServerError::Internal("a proof verification did not complete".to_string()))
}

fn overloaded() -> ServerError {
    ServerError::Overloaded("too many credentials are being verified; try again".to_string())
}

#[cfg(test)]
impl ProofVerifier {
    pub(crate) fn idle(&self) -> usize {
        self.threads.queue().idle
    }

    /// How many callers wait for a thread: paid, unpaid.
    pub(crate) fn waiting(&self) -> (usize, usize) {
        let queue = self.threads.queue();
        let live = |q: &VecDeque<oneshot::Sender<Thread>>| {
            q.iter().filter(|place| !place.is_closed()).count()
        };
        (live(&queue.paid), live(&queue.unpaid))
    }

    /// Wait until exactly `paid` and `unpaid` callers wait.
    pub(crate) async fn until_waiting(&self, paid: usize, unpaid: usize) {
        let until = std::time::Instant::now() + Duration::from_secs(10);
        while self.waiting() != (paid, unpaid) {
            assert!(
                std::time::Instant::now() < until,
                "waiting {:?}, not {:?}",
                self.waiting(),
                (paid, unpaid)
            );
            tokio::task::yield_now().await;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::mpsc;
    use std::time::Instant;

    /// A verification that runs until `release` is sent to, reporting on
    /// `started` once it holds its thread.
    fn held(
        started: mpsc::Sender<()>,
        release: mpsc::Receiver<()>,
    ) -> impl FnOnce() + Send + 'static {
        move || {
            started.send(()).unwrap();
            release.recv().unwrap();
        }
    }

    /// **Verification is bounded and refuses promptly past its bound.** With
    /// one thread busy and its queue full, the next unpaid verification is
    /// refused at once; one queued past the wait is refused when the wait
    /// ends; a paid one is never refused and runs once the thread frees; and
    /// every permit comes back.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn unpaid_verifications_are_bounded_and_refused_promptly() {
        let wait = Duration::from_millis(300);
        let verifier = ProofVerifier::with_wait(NonZeroUsize::MIN, wait);

        let (started, on_start) = mpsc::channel();
        let (release, on_release) = mpsc::channel();
        let running = tokio::spawn({
            let verifier = verifier.clone();
            async move { verifier.unpaid(held(started, on_release)).await }
        });
        tokio::task::spawn_blocking(move || on_start.recv().unwrap())
            .await
            .unwrap();

        // The queue fills: each waits for the one thread.
        let queued: Vec<_> = (0..QUEUED_PER_THREAD)
            .map(|i| {
                let verifier = verifier.clone();
                tokio::spawn(async move { verifier.unpaid(move || i).await })
            })
            .collect();
        let until = Instant::now() + Duration::from_secs(10);
        while verifier.admitted.available_permits() > 0 {
            assert!(Instant::now() < until, "the queue never filled");
            tokio::task::yield_now().await;
        }

        // Past the queue: refused at once, without waiting for the thread.
        let at = Instant::now();
        let refused = verifier.unpaid(|| ()).await;
        assert!(matches!(refused, Err(ServerError::Overloaded(_))));
        assert!(at.elapsed() < wait / 2, "{:?}", at.elapsed());

        // A paid verification waits rather than being refused.
        let paid = tokio::spawn({
            let verifier = verifier.clone();
            async move { verifier.paid(|| "signed").await }
        });

        // The queue waited past its wait: each is refused.
        for queued in queued {
            assert!(matches!(
                queued.await.unwrap(),
                Err(ServerError::Overloaded(_))
            ));
        }
        assert!(!paid.is_finished());

        release.send(()).unwrap();
        running.await.unwrap().unwrap();
        assert_eq!(paid.await.unwrap().unwrap(), "signed");
        assert_eq!(verifier.idle(), 1);
        assert_eq!(verifier.admitted.available_permits(), 1 + QUEUED_PER_THREAD);
        assert_eq!(verifier.unpaid(|| 7).await.unwrap(), 7);
    }

    /// A caller that goes away while its verification runs does not take
    /// the verification's thread with it: the permit is held until the work
    /// returns.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_dropped_caller_keeps_its_permit_until_the_work_ends() {
        let verifier = ProofVerifier::new(NonZeroUsize::MIN);
        let (started, on_start) = mpsc::channel();
        let (release, on_release) = mpsc::channel();
        let caller = tokio::spawn({
            let verifier = verifier.clone();
            async move { verifier.unpaid(held(started, on_release)).await }
        });
        tokio::task::spawn_blocking(move || on_start.recv().unwrap())
            .await
            .unwrap();
        caller.abort();
        let _ = caller.await;
        assert_eq!(verifier.idle(), 0);
        release.send(()).unwrap();
        let until = Instant::now() + Duration::from_secs(10);
        while verifier.idle() == 0 {
            assert!(Instant::now() < until, "the permit never came back");
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
    }

    /// **An owed refund goes before unpaid work, never behind it.** With the
    /// one thread busy and a full queue of unpaid verifications waiting, two
    /// paid ones that arrive after them run next, in their own order, and
    /// then the unpaid ones in theirs: the flood delays a refund owed only by
    /// the work already running.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn paid_work_runs_before_unpaid_work_waiting() {
        let verifier = ProofVerifier::with_wait(NonZeroUsize::MIN, Duration::from_secs(30));
        let order = Arc::new(Mutex::new(Vec::new()));
        let ran = |label: String| {
            let order = order.clone();
            move || order.lock().unwrap().push(label)
        };

        let (started, on_start) = mpsc::channel();
        let (release, on_release) = mpsc::channel();
        let running = tokio::spawn({
            let verifier = verifier.clone();
            async move { verifier.unpaid(held(started, on_release)).await }
        });
        tokio::task::spawn_blocking(move || on_start.recv().unwrap())
            .await
            .unwrap();

        let mut unpaid = Vec::new();
        for i in 0..QUEUED_PER_THREAD {
            let caller = verifier.clone();
            let work = ran(format!("unpaid {i}"));
            unpaid.push(tokio::spawn(async move { caller.unpaid(work).await }));
            verifier.until_waiting(0, i + 1).await;
        }
        let mut paid = Vec::new();
        for i in 0..2 {
            let caller = verifier.clone();
            let work = ran(format!("paid {i}"));
            paid.push(tokio::spawn(async move { caller.paid(work).await }));
            verifier.until_waiting(i + 1, QUEUED_PER_THREAD).await;
        }

        release.send(()).unwrap();
        running.await.unwrap().unwrap();
        for answer in paid.into_iter().chain(unpaid) {
            answer.await.unwrap().unwrap();
        }
        let expected: Vec<String> = ["paid 0", "paid 1"]
            .into_iter()
            .map(String::from)
            .chain((0..QUEUED_PER_THREAD).map(|i| format!("unpaid {i}")))
            .collect();
        assert_eq!(*order.lock().unwrap(), expected);
        assert_eq!(verifier.idle(), 1);
    }

    /// **A caller that stops waiting gives up its place, not a thread.** A
    /// paid caller dropped while it waits, and unpaid ones that waited past
    /// the wait, are passed over: the thread goes to the next caller still
    /// waiting, and comes back idle once nobody is. Places left by callers
    /// that stopped waiting do not pile up behind a busy thread.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_caller_that_stops_waiting_is_passed_over() {
        let wait = Duration::from_millis(100);
        let verifier = ProofVerifier::with_wait(NonZeroUsize::MIN, wait);
        let (started, on_start) = mpsc::channel();
        let (release, on_release) = mpsc::channel();
        let running = tokio::spawn({
            let verifier = verifier.clone();
            async move { verifier.paid(held(started, on_release)).await }
        });
        tokio::task::spawn_blocking(move || on_start.recv().unwrap())
            .await
            .unwrap();

        // Unpaid callers that each wait out the wait, many times over the
        // queue's bound: refused, and their places do not accumulate.
        for _ in 0..4 * QUEUED_PER_THREAD {
            assert!(matches!(
                verifier.unpaid(|| ()).await,
                Err(ServerError::Overloaded(_))
            ));
        }
        assert!(verifier.threads.queue().unpaid.len() <= 1);
        assert_eq!(verifier.admitted.available_permits(), 1 + QUEUED_PER_THREAD);

        // A paid caller that goes away while it waits.
        let abandoned = tokio::spawn({
            let verifier = verifier.clone();
            async move {
                verifier
                    .paid(|| panic!("ran for a caller that had gone"))
                    .await
            }
        });
        verifier.until_waiting(1, 0).await;
        abandoned.abort();
        assert!(abandoned.await.unwrap_err().is_cancelled());

        // The next caller still waiting gets the thread.
        let patient = ProofVerifier {
            wait: Duration::from_secs(30),
            ..verifier.clone()
        };
        let next = tokio::spawn(async move { patient.unpaid(|| "ran").await });
        verifier.until_waiting(0, 1).await;
        release.send(()).unwrap();
        running.await.unwrap().unwrap();
        assert_eq!(next.await.unwrap().unwrap(), "ran");

        let until = Instant::now() + Duration::from_secs(10);
        while verifier.idle() != 1 {
            assert!(Instant::now() < until, "the thread never came back");
            tokio::task::yield_now().await;
        }
        assert_eq!(verifier.waiting(), (0, 0));
    }
}
