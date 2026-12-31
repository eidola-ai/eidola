//! Process plumbing shared by the long-running processes that link billing:
//! the account service and the billing worker.

use std::future::Future;
use std::sync::Mutex;

use crate::BillingError;

/// What a process last found the billing database doing.
#[derive(Clone, Copy, PartialEq, Eq)]
enum DatabaseState {
    Healthy,
    Failing,
    ProtocolUnconfigured,
    ProtocolIncompatible,
    SchemaBehind,
}

/// The billing database as this process last found it, logged only when that
/// changes: failing calls, refusing this build's protocol, or answering.
pub struct DatabaseHealth(Mutex<DatabaseState>);

impl Default for DatabaseHealth {
    fn default() -> Self {
        Self::new()
    }
}

impl DatabaseHealth {
    pub const fn new() -> Self {
        Self(Mutex::new(DatabaseState::Healthy))
    }

    /// Record what one database call found, logging when the state changes.
    /// Errors that say nothing about the database itself leave it as it was.
    /// Returns whether it logged.
    pub fn observe(&self, role: &str, result: Result<(), &BillingError>) -> bool {
        use BillingError as E;
        let state = match result {
            Ok(()) => DatabaseState::Healthy,
            Err(E::Database(_)) => DatabaseState::Failing,
            Err(E::ProtocolUnconfigured) => DatabaseState::ProtocolUnconfigured,
            Err(E::ProtocolIncompatible) => DatabaseState::ProtocolIncompatible,
            Err(E::SchemaBehind) => DatabaseState::SchemaBehind,
            Err(_) => return false,
        };
        let mut last = self.0.lock().unwrap_or_else(|e| e.into_inner());
        if std::mem::replace(&mut *last, state) == state {
            return false;
        }
        drop(last);
        match (state, result) {
            (DatabaseState::Healthy, _) => {
                tracing::info!(role, "billing database is answering again")
            }
            // The error is a fixed description or a SQLSTATE, never row data.
            (DatabaseState::Failing, result) => tracing::error!(
                role,
                "billing database calls are failing ({}); billing {role} work waits for it",
                result.err().map(ToString::to_string).unwrap_or_default()
            ),
            (DatabaseState::ProtocolUnconfigured, _) => tracing::error!(
                role,
                "billing database names no billing protocol (billing_protocol is empty); \
                 billing {role} work is refused until it does"
            ),
            (DatabaseState::SchemaBehind, _) => tracing::error!(
                role,
                "the database has not had schema migration {:04}, which this build needs, or this \
                 role may not read schema_migration: apply the migrations \
                 (crates/eidola-schema/README.md), then the grants",
                crate::store::SCHEMA_MIGRATION
            ),
            (DatabaseState::ProtocolIncompatible, _) => tracing::error!(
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
        let refused = BillingError::ProtocolIncompatible;
        let behind = BillingError::SchemaBehind;
        let busy = BillingError::Busy;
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
