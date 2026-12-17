//! Process plumbing shared by the long-running processes that link billing:
//! the account service and the billing worker.

use std::future::Future;
use std::sync::atomic::{AtomicU8, Ordering};

use crate::BillingError;

/// The billing database as this process last found it, logged only when that
/// changes: failing calls, refusing this build's protocol, or answering.
pub struct DatabaseHealth(AtomicU8);

const HEALTHY: u8 = 0;
const FAILING: u8 = 1;
const UNCONFIGURED: u8 = 2;
const INCOMPATIBLE: u8 = 3;
const SCHEMA_BEHIND: u8 = 4;

impl Default for DatabaseHealth {
    fn default() -> Self {
        Self::new()
    }
}

impl DatabaseHealth {
    pub const fn new() -> Self {
        Self(AtomicU8::new(HEALTHY))
    }

    /// Record what one database call found, logging when the state changes.
    /// Errors that say nothing about the database itself leave it as it was.
    /// Returns whether it logged.
    pub fn observe(&self, role: &str, result: Result<(), &BillingError>) -> bool {
        let state = match result {
            Ok(()) => HEALTHY,
            Err(error) => match error.protocol_refusal() {
                Some("not_configured") => UNCONFIGURED,
                Some(_) => INCOMPATIBLE,
                None if error.schema_behind() => SCHEMA_BEHIND,
                None if matches!(error, BillingError::Database(_)) => FAILING,
                None => return false,
            },
        };
        if self.0.swap(state, Ordering::Relaxed) == state {
            return false;
        }
        match (state, result) {
            (HEALTHY, _) => tracing::info!(role, "billing database is answering again"),
            // The error is a fixed description or a SQLSTATE, never row data.
            (FAILING, Err(error)) => tracing::error!(
                role,
                "billing database calls are failing ({error}); billing {role} work waits for it"
            ),
            (UNCONFIGURED, _) => tracing::error!(
                role,
                "billing database names no billing protocol (billing_protocol is empty); \
                 billing {role} work is refused until it does"
            ),
            (SCHEMA_BEHIND, _) => tracing::error!(
                role,
                "the database has not had schema migration {:04}, which this build needs, or this \
                 role may not read schema_migration: apply the migrations \
                 (crates/eidola-schema/README.md), then the grants",
                crate::store::SCHEMA_MIGRATION
            ),
            _ => tracing::error!(
                role,
                "billing database's protocol version is not this build's; billing {role} \
                 work is refused until a compatible build runs"
            ),
        }
        true
    }
}

/// Install both handlers before starting a runtime so a signal cannot arrive
/// between accepting work and installing the shutdown path.
pub fn shutdown_signal() -> Result<impl Future<Output = ()>, BillingError> {
    #[cfg(unix)]
    {
        use tokio::signal::unix::{SignalKind, signal};
        let mut terminate = signal(SignalKind::terminate()).map_err(|_| {
            BillingError::ServiceUnavailable("could not install SIGTERM handler".into())
        })?;
        let mut interrupt = signal(SignalKind::interrupt()).map_err(|_| {
            BillingError::ServiceUnavailable("could not install SIGINT handler".into())
        })?;
        Ok(async move {
            tokio::select! {
                _ = terminate.recv() => {},
                _ = interrupt.recv() => {},
            }
        })
    }
    #[cfg(not(unix))]
    Ok(async {
        let _ = tokio::signal::ctrl_c().await;
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The database's state is logged when it changes and never while it
    /// holds; an error that says nothing about the database changes nothing.
    #[test]
    fn database_health_logs_only_its_transitions() {
        let health = DatabaseHealth::new();
        let down = BillingError::Database("08006".into());
        let refused = BillingError::ServiceUnavailable("billing protocol is incompatible".into());
        let behind = BillingError::ServiceUnavailable(crate::error::SCHEMA_BEHIND.into());
        let busy = BillingError::ServiceUnavailable("billing workers are busy".into());
        assert!(!health.observe("worker", Ok(())));
        assert!(health.observe("worker", Err(&down)));
        assert!(!health.observe("worker", Err(&down)));
        assert!(!health.observe("worker", Err(&busy)));
        assert!(health.observe("worker", Err(&refused)));
        assert!(!health.observe("worker", Err(&refused)));
        assert!(health.observe("worker", Err(&behind)));
        assert!(!health.observe("worker", Err(&behind)));
        assert!(health.observe("worker", Ok(())));
        assert!(!health.observe("worker", Ok(())));
    }
}
