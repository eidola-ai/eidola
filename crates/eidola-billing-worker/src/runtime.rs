//! The worker executes the shared billing workflow over durable database work;
//! it opens no listener and needs neither the account service nor a gateway.

use std::future::Future;
use std::time::Duration;

use eidola_billing::BillingError;
use eidola_billing::runtime::DatabaseHealth;
use eidola_billing::service::{BillingService, DrainReport};
use eidola_billing::store::Store;

const SHUTDOWN_GRACE: Duration = Duration::from_secs(30);
/// How often the worker reads the backlog it reports as gauges.
const BACKLOG_INTERVAL: Duration = Duration::from_secs(30);

/// Retry only durable database work. No timer periodically scans Stripe.
pub async fn work(
    service: BillingService,
    batch_size: i64,
    retry_interval: Duration,
    shutdown: impl Future<Output = ()>,
) -> Result<(), BillingError> {
    if !(1..=100).contains(&batch_size)
        || retry_interval.is_zero()
        || retry_interval > Duration::from_secs(3600)
    {
        return Err(BillingError::Invalid(
            "worker requires batch size 1..=100 and retry interval above zero through 3600 seconds"
                .into(),
        ));
    }
    tokio::pin!(shutdown);
    tokio::select! {
        biased;
        () = &mut shutdown => return Ok(()),
        result = service.store().check_protocol() => result?,
    }
    // The worker answers no health check, so it says this in its log and works
    // on: what needs the missing migration fails on its own.
    tokio::select! {
        biased;
        () = &mut shutdown => return Ok(()),
        result = service.store().check_schema() => {
            if let Err(error) = result {
                DatabaseHealth::new().observe("worker", Err(&error));
            }
        }
    }
    let backlog = tokio::spawn(report_backlog(service.store().clone()));
    let database = DatabaseHealth::new();
    work_loop(
        || {
            let (service, database) = (&service, &database);
            async move {
                let report = service.drain_events(batch_size).await;
                database.observe("worker", report.as_ref().map(|_| ()));
                report
            }
        },
        batch_size,
        retry_interval,
        SHUTDOWN_GRACE,
        shutdown,
    )
    .await;
    backlog.abort();
    Ok(())
}

/// Read the durable backlog on a timer and record it as gauges. Only the
/// database is read; a failed read leaves the last values and is the drain
/// loop's to report.
async fn report_backlog(store: Store) {
    let mut tick = tokio::time::interval(BACKLOG_INTERVAL);
    tick.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
    loop {
        tick.tick().await;
        if let Ok(backlog) = store.backlog().await {
            eidola_billing::metrics::backlog(&backlog);
        }
    }
}

async fn work_loop<D, F>(
    mut drain: D,
    batch_size: i64,
    retry_interval: Duration,
    shutdown_grace: Duration,
    shutdown: impl Future<Output = ()>,
) where
    D: FnMut() -> F,
    F: Future<Output = Result<DrainReport, BillingError>>,
{
    tokio::pin!(shutdown);
    loop {
        let started = std::sync::atomic::AtomicBool::new(false);
        let batch = async {
            started.store(true, std::sync::atomic::Ordering::Relaxed);
            drain().await
        };
        tokio::pin!(batch);
        let report = tokio::select! {
            biased;
            () = &mut shutdown => {
                if started.load(std::sync::atomic::Ordering::Relaxed)
                    && tokio::time::timeout(shutdown_grace, &mut batch).await.is_err() {
                    tracing::warn!("billing shutdown grace elapsed; unfinished work remains recoverable");
                }
                return;
            },
            result = &mut batch => result,
        };
        // Jobs, failures and review items are counted where they happen
        // (`eidola_billing::metrics`); the database's state is logged by the
        // drain closure when it changes.
        let another_batch = match report {
            Ok(report) => report.processed == batch_size as usize && report.failed == 0,
            Err(_) => false,
        };
        if another_batch {
            tokio::task::yield_now().await;
        } else {
            tokio::select! {
                biased;
                () = &mut shutdown => return,
                () = tokio::time::sleep(retry_interval) => {},
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};

    #[tokio::test]
    async fn worker_already_stopping_does_not_start_another_batch() {
        let calls = AtomicUsize::new(0);
        work_loop(
            || async {
                calls.fetch_add(1, Ordering::SeqCst);
                Ok(DrainReport::default())
            },
            32,
            Duration::from_secs(3600),
            Duration::from_secs(30),
            std::future::ready(()),
        )
        .await;
        assert_eq!(calls.load(Ordering::SeqCst), 0);
    }

    #[tokio::test]
    async fn worker_finishes_the_active_batch_on_shutdown_without_starting_another() {
        let calls = Arc::new(AtomicUsize::new(0));
        let entered = Arc::new(tokio::sync::Notify::new());
        let finish = Arc::new(tokio::sync::Notify::new());
        let (stop, stopped) = tokio::sync::oneshot::channel();
        let worker = tokio::spawn({
            let calls = calls.clone();
            let entered = entered.clone();
            let finish = finish.clone();
            async move {
                work_loop(
                    || async {
                        calls.fetch_add(1, Ordering::SeqCst);
                        entered.notify_one();
                        finish.notified().await;
                        Ok(DrainReport {
                            processed: 32,
                            completed: 32,
                            ..Default::default()
                        })
                    },
                    32,
                    Duration::from_secs(3600),
                    Duration::from_secs(5),
                    async {
                        let _ = stopped.await;
                    },
                )
                .await;
            }
        });
        entered.notified().await;
        stop.send(()).unwrap();
        finish.notify_one();
        tokio::time::timeout(Duration::from_secs(2), worker)
            .await
            .unwrap()
            .unwrap();
        assert_eq!(calls.load(Ordering::SeqCst), 1);
    }

    #[tokio::test]
    async fn worker_shutdown_drops_stuck_work_after_its_grace() {
        struct Running(Arc<AtomicUsize>);
        impl Drop for Running {
            fn drop(&mut self) {
                self.0.fetch_add(1, Ordering::SeqCst);
            }
        }
        let dropped = Arc::new(AtomicUsize::new(0));
        let entered = Arc::new(tokio::sync::Notify::new());
        let (stop, stopped) = tokio::sync::oneshot::channel();
        let worker = tokio::spawn({
            let dropped = dropped.clone();
            let entered = entered.clone();
            async move {
                work_loop(
                    || async {
                        let _running = Running(dropped.clone());
                        entered.notify_one();
                        std::future::pending::<()>().await;
                        Ok(DrainReport::default())
                    },
                    32,
                    Duration::from_secs(3600),
                    Duration::ZERO,
                    async {
                        let _ = stopped.await;
                    },
                )
                .await;
            }
        });
        entered.notified().await;
        stop.send(()).unwrap();
        tokio::time::timeout(Duration::from_secs(2), worker)
            .await
            .unwrap()
            .unwrap();
        assert_eq!(dropped.load(Ordering::SeqCst), 1);
    }
}
