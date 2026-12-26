//! **A refusal for a model with nothing serving it is news about its
//! backend's catalog.** New work reads the backend's listing before it
//! spends and refuses a model listed unavailable there
//! ([`AppError::ModelNotServing`]). A picker showing an older read of the
//! same listing may still offer that model as served, so the refusal is
//! announced as [`Change::Catalog`] naming the backend, and a surface
//! showing that backend's catalog reads it again through its ordinary
//! catalog fetch.
//!
//! The announcement is local: nothing is sent because of it here, and the
//! refused request is not retried. A burst of refusals at one backend (a
//! fan-out of participants, a tool retrying through the proxy) is
//! announced once per [`NOTICE_INTERVAL`], so it causes one fetch.

use std::collections::HashMap;
use std::sync::Mutex;
use std::time::Duration;

use crate::changes::Change;
use crate::error::AppError;
use crate::rt::Instant;
use crate::{Inner, ModelAvailability, ModelListEntry, find_catalog_entry};

/// The least time between two announcements about one backend's catalog.
pub(crate) const NOTICE_INTERVAL: Duration = Duration::from_secs(30);

/// When each backend's catalog was last announced, by backend id.
pub(crate) struct Notices {
    last: Mutex<HashMap<String, Instant>>,
    interval: Mutex<Duration>,
}

impl Default for Notices {
    fn default() -> Self {
        Self {
            last: Mutex::default(),
            interval: Mutex::new(NOTICE_INTERVAL),
        }
    }
}

impl Notices {
    /// Whether a refusal at `backend` at `now` is announced: the first one,
    /// and then one at least an interval after the last one announced.
    fn admit(&self, backend: &str, now: Instant) -> bool {
        let interval = *self.interval.lock().expect("catalog notice interval");
        let mut last = self.last.lock().expect("catalog notices");
        match last.get(backend) {
            Some(at) if now.saturating_duration_since(*at) < interval => false,
            _ => {
                last.insert(backend.to_string(), now);
                true
            }
        }
    }

    /// Shorten or lengthen the interval (test seam).
    #[cfg(feature = "test-support")]
    pub(crate) fn set_interval(&self, interval: Duration) {
        *self.interval.lock().expect("catalog notice interval") = interval;
    }
}

impl Inner {
    /// The catalog row `reference` names, for **new work**: a turn, a chore or
    /// a proxied completion about to acquire a spend, at `backend`. A row the
    /// catalog no longer lists is [`AppError::ModelUnavailable`]; a row it
    /// lists as unavailable now is [`AppError::ModelNotServing`], which is
    /// also announced ([`Change::Catalog`], at most once per interval per
    /// backend). Both are refused here, before any credential, and neither is
    /// ever answered by another model. `model` is the selection as the caller
    /// names it in the error.
    ///
    /// The listing's availability is advisory: a model listed available can
    /// still be refused by the gateway when the request arrives, which is
    /// settled as any refusal is.
    pub(crate) fn catalog_entry_for_new_work<'a>(
        &self,
        backend: &str,
        models: &'a [ModelListEntry],
        reference: &str,
        model: &str,
    ) -> Result<&'a ModelListEntry, AppError> {
        let found = entry_for_new_work(models, reference, model);
        if matches!(found, Err(AppError::ModelNotServing { .. }))
            && self.catalog_notices.admit(backend, Instant::now())
        {
            self.bus.emit(Change::Catalog(backend.to_string()));
        }
        found
    }
}

/// [`Inner::catalog_entry_for_new_work`] without the announcement: whether
/// a catalog already in hand would serve new work, asked before deciding to
/// read it again rather than refuse.
pub(crate) fn entry_for_new_work<'a>(
    models: &'a [ModelListEntry],
    reference: &str,
    model: &str,
) -> Result<&'a ModelListEntry, AppError> {
    let entry =
        find_catalog_entry(models, reference).ok_or_else(|| AppError::ModelUnavailable {
            model: model.to_string(),
        })?;
    match entry.availability() {
        ModelAvailability::Available => Ok(entry),
        ModelAvailability::Unavailable => Err(AppError::ModelNotServing {
            model: model.to_string(),
        }),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **A burst at one backend is announced once, another backend's is its
    /// own, and the next interval announces again.**
    #[test]
    fn one_announcement_per_backend_per_interval() {
        let notices = Notices::default();
        let start = Instant::now();
        assert!(notices.admit("eidola", start));
        assert!(!notices.admit("eidola", start));
        assert!(!notices.admit("eidola", start + NOTICE_INTERVAL / 2));
        assert!(notices.admit("gw-a", start + NOTICE_INTERVAL / 2));
        assert!(notices.admit("eidola", start + NOTICE_INTERVAL));
        assert!(!notices.admit("eidola", start + NOTICE_INTERVAL));
    }
}
