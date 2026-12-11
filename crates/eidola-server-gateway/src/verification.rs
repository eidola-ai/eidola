//! Where spend proofs are verified, and how many at once.
//!
//! Verifying an ACT spend proof is dozens of P-384 multi-scalar
//! multiplications, and the chat spend and refund recovery verify before
//! anything is paid: anyone holding a public key id can send a well-formed
//! proof that fails only at the end. So a proof is never verified on the
//! async workers, which serve every stream, timer and request, but on a
//! blocking thread, and only [`ProofVerifier`]'s threads' worth at once. An
//! unpaid verification waits for one only briefly and behind a bounded
//! queue, and is otherwise refused at once ([`ServerError::Overloaded`]):
//! nothing was verified, read or recorded, so nothing is charged. A paid one
//! (signing the refund of a spend already recorded) is never refused, and
//! waits its turn.

use std::num::NonZeroUsize;
use std::sync::Arc;
use std::time::Duration;

use tokio::sync::Semaphore;

use crate::error::ServerError;

/// How many unpaid verifications may wait for a thread, per thread.
pub const QUEUED_PER_THREAD: usize = 4;

/// The longest an unpaid verification waits for a thread before it is
/// refused.
pub const ADMISSION_WAIT: Duration = Duration::from_secs(2);

/// The proofs being verified, and those waiting to be: at most `threads` run
/// at once, and at most [`QUEUED_PER_THREAD`] per thread more wait.
#[derive(Clone)]
pub struct ProofVerifier {
    /// One permit per verification running.
    running: Arc<Semaphore>,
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
            running: Arc::new(Semaphore::new(threads)),
            admitted: Arc::new(Semaphore::new(threads * (1 + QUEUED_PER_THREAD))),
            wait,
        }
    }

    /// Run `work`, a verification of proofs nobody has paid for yet, on a
    /// blocking thread once one of this verifier's is free: refused when the
    /// queue is full, or when no thread frees within the wait. Admission is
    /// held until `work` returns, even if the caller has gone.
    pub async fn unpaid<T: Send + 'static>(
        &self,
        work: impl FnOnce() -> T + Send + 'static,
    ) -> Result<T, ServerError> {
        let Ok(admitted) = self.admitted.clone().try_acquire_owned() else {
            return Err(overloaded());
        };
        let running =
            match tokio::time::timeout(self.wait, self.running.clone().acquire_owned()).await {
                Ok(Ok(running)) => running,
                _ => return Err(overloaded()),
            };
        run(work, (admitted, running)).await
    }

    /// Run `work`, a verification for a spend already recorded (signing its
    /// refund), on a blocking thread once one of this verifier's is free.
    /// Never refused: a recorded spend's refund is owed, and only a bounded
    /// queue is ever ahead of it.
    pub async fn paid<T: Send + 'static>(
        &self,
        work: impl FnOnce() -> T + Send + 'static,
    ) -> Result<T, ServerError> {
        let running = self
            .running
            .clone()
            .acquire_owned()
            .await
            .map_err(|_| ServerError::Internal("the proof verifier is closed".to_string()))?;
        run(work, running).await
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
        assert_eq!(verifier.running.available_permits(), 1);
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
        assert_eq!(verifier.running.available_permits(), 0);
        release.send(()).unwrap();
        let until = Instant::now() + Duration::from_secs(10);
        while verifier.running.available_permits() == 0 {
            assert!(Instant::now() < until, "the permit never came back");
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
    }
}
