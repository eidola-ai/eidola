//! Eidola backends' accounts, and what the core keeps in memory of the
//! backend registry for its synchronous readers.
//!
//! **An account belongs to one Eidola backend** and lives in the database
//! beside that backend's row (`backend_account`), never on it: the row
//! travels over the control socket and the secret never does. Every read
//! that signs a request with an account reads it from the database
//! ([`Inner::require_credentials`]); every write goes through one door here
//! and refreshes the in-memory copy in the same step, under the one lock
//! every refresh takes ([`RegistryLock`]).
//!
//! **The in-memory copy is for the synchronous readers only** —
//! [`crate::AppCore::config_state`] and [`crate::AppCore::account_fingerprint`],
//! which a surface takes on its own thread, and the catalog's per-backend
//! questions ([`Inner::catalog_describes`]). This process holds the
//! profile's one writer lock, so nothing else writes the rows it copies, and
//! it is refreshed after every commit that changes them: it is never behind
//! the database while this process answers. Before the database has opened
//! it holds nothing, which reads as no account — the safe answer for its one
//! money question (a payment link minted for an account is opened only while
//! that account is the one linked).

use std::collections::{BTreeMap, BTreeSet};

use crate::backends::{self, BackendKind};
use crate::changes::Change;
use crate::db;
use crate::error::{AccountSecret, AppError};
use crate::{Inner, config, now_ms};

/// One Eidola backend's account, as a trusted in-process surface shows it:
/// the account id and secret it is linked with (the secret prints redacted),
/// the domain separator its issuer keys are checked under, and the
/// credentials' fingerprint ([`config::fingerprint_of`]). In-process only:
/// no control-protocol verb carries it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AccountState {
    pub backend_id: String,
    pub account_id: Option<String>,
    pub account_secret: Option<AccountSecret>,
    pub domain_separator: String,
    pub fingerprint: Option<String>,
}

impl AccountState {
    fn of(backend_id: &str, row: Option<&db::AccountRow>) -> Self {
        let credentials = row.and_then(|r| r.credentials.as_ref());
        AccountState {
            backend_id: backend_id.to_string(),
            account_id: credentials.map(|(id, _)| id.clone()),
            account_secret: credentials.map(|(_, secret)| secret.clone()),
            domain_separator: row
                .and_then(|r| r.domain_separator.clone())
                .unwrap_or_else(|| config::DEFAULT_DOMAIN_SEPARATOR.to_string()),
            fingerprint: credentials
                .map(|(id, secret)| config::fingerprint_of(id, secret.expose())),
        }
    }

    /// Whether an account is linked.
    pub fn has_account(&self) -> bool {
        self.account_id.is_some()
    }
}

/// What [`Inner::registry_write`] guards: the right to write
/// [`RegistryMirror`]. **Every refresh holds it from its first read to its
/// publish, and every account write holds it from its database write through
/// its refresh**, so no account write can commit between a refresh's read
/// and its publish: refreshes publish in the order they read, each one
/// reading every account write committed before it, and an older snapshot
/// can never replace a newer one. A backend write commits outside it and
/// refreshes after, so the refresh that follows it reads it. Holding a guard
/// is the only way to reach the publish ([`Inner::refresh_registry_holding`]).
pub(crate) struct RegistryLock;

/// A refresh stopped between its two reads, for a test.
#[cfg(feature = "test-support")]
pub(crate) struct RefreshPause {
    pub(crate) reached: tokio::sync::oneshot::Sender<()>,
    pub(crate) release: tokio::sync::oneshot::Receiver<()>,
}

/// The registry as this process last committed it: every account row, and
/// the Eidola backends the compiled model catalog describes.
#[derive(Default)]
pub(crate) struct RegistryMirror {
    accounts: BTreeMap<String, db::AccountRow>,
    catalog_backends: BTreeSet<String>,
    /// The live direct engines.
    engines: BTreeSet<String>,
}

/// Whether the model catalog compiled into this build describes what
/// `row` serves: an Eidola backend on this build's own measurements. The
/// catalog is bound to the engine pins this build's gateway serves; a gateway
/// trusted under other measurements may serve other weights under the same
/// tags, so nothing the catalog says about a tag is said of it.
pub(crate) fn catalog_describes(row: &db::BackendRow) -> bool {
    row.kind == BackendKind::Eidola.as_str()
        && row
            .trusted_measurements
            .as_deref()
            .is_none_or(|m| m.trim().is_empty())
}

/// The Eidola backends not removed, in id order.
pub(crate) async fn eidola_backends(
    conn: &turso::Connection,
) -> Result<Vec<db::BackendRow>, AppError> {
    Ok(db::list_backends(conn)
        .await?
        .into_iter()
        .filter(|r| r.kind == BackendKind::Eidola.as_str() && r.removed_at.is_none())
        .collect())
}

/// The Eidola **gateways** not removed, in id order: what holds an account
/// and a wallet, and what a provisioner loop looks after. A direct engine is
/// none of them.
pub(crate) async fn gateway_backends(
    conn: &turso::Connection,
) -> Result<Vec<db::BackendRow>, AppError> {
    Ok(eidola_backends(conn)
        .await?
        .into_iter()
        .filter(|r| r.role.as_deref() != Some(backends::EidolaRole::Engine.as_str()))
        .collect())
}

impl Inner {
    fn registry(&self) -> std::sync::RwLockReadGuard<'_, RegistryMirror> {
        self.registry
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    /// Re-read the rows [`RegistryMirror`] copies, under [`RegistryLock`].
    /// Called with the database's first open and after every commit that
    /// writes a backend row; an account write refreshes through
    /// [`Self::refresh_registry_holding`] with the lock it already holds.
    /// Returns whether the set of backends the catalog describes moved.
    pub(crate) async fn refresh_registry(&self, conn: &turso::Connection) -> bool {
        let held = self.registry_write.lock().await;
        self.refresh_registry_holding(&held, conn).await
    }

    /// After a committed write to a backend row: refresh the registry and
    /// announce it — [`Change::Backends`], and [`Change::Participants`] when
    /// the write moved which backends the compiled catalog describes
    /// ([`catalog_describes`]), since that is what decides whether a
    /// participant's model notices, identity and pins are shown, and the
    /// roster's surfaces refresh on that variant alone. A write that leaves
    /// the set as it was announces only `Backends`.
    pub(crate) async fn announce_backend_write(&self, conn: &turso::Connection) {
        self.forget_engines_served();
        let catalog_moved = self.refresh_registry(conn).await;
        self.bus.emit(Change::Backends);
        if catalog_moved {
            self.bus.emit(Change::Participants);
        }
    }

    /// [`Self::refresh_registry`] for a caller holding [`RegistryLock`]. A
    /// read that fails leaves the copy as it was, is warned about, and moves
    /// nothing.
    async fn refresh_registry_holding(
        &self,
        _held: &tokio::sync::MutexGuard<'_, RegistryLock>,
        conn: &turso::Connection,
    ) -> bool {
        let read = async {
            let accounts = db::list_accounts(conn).await?;
            #[cfg(feature = "test-support")]
            self.pause_registry_refresh().await;
            let backends = db::list_backends(conn).await?;
            Ok::<_, AppError>((accounts, backends))
        }
        .await;
        match read {
            Ok((accounts, backends)) => {
                let mut mirror = self
                    .registry
                    .write()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                mirror.accounts = accounts
                    .into_iter()
                    .map(|a| (a.backend_id.clone(), a))
                    .collect();
                let catalog_backends: BTreeSet<String> = backends
                    .iter()
                    .filter(|r| r.removed_at.is_none() && catalog_describes(r))
                    .map(|r| r.id.clone())
                    .collect();
                mirror.engines = backends
                    .iter()
                    .filter(|r| {
                        r.removed_at.is_none()
                            && r.role.as_deref() == Some(backends::EidolaRole::Engine.as_str())
                    })
                    .map(|r| r.id.clone())
                    .collect();
                let moved = catalog_backends != mirror.catalog_backends;
                mirror.catalog_backends = catalog_backends;
                moved
            }
            Err(e) => {
                eprintln!("warning: could not re-read the backend registry: {e}");
                false
            }
        }
    }

    /// Stop here if a test asked to ([`crate::AppCore::test_pause_next_registry_refresh`]).
    #[cfg(feature = "test-support")]
    async fn pause_registry_refresh(&self) {
        let pause = self
            .test
            .registry_pause
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .take();
        if let Some(pause) = pause {
            let _ = pause.reached.send(());
            let _ = pause.release.await;
        }
    }

    /// `backend`'s account as this process last committed it
    /// ([`RegistryMirror`]).
    pub(crate) fn mirrored_account(&self, backend: &str) -> AccountState {
        AccountState::of(backend, self.registry().accounts.get(backend))
    }

    /// Whether the compiled model catalog describes `backend`
    /// ([`catalog_describes`]), as this process last committed the registry.
    pub(crate) fn catalog_describes_backend(&self, backend: &str) -> bool {
        self.registry().catalog_backends.contains(backend)
    }

    /// Whether `backend` is a live direct engine, as this process last
    /// committed the registry.
    pub(crate) fn registry_engine(&self, backend: &str) -> bool {
        self.registry().engines.contains(backend)
    }

    /// `backend`'s account, read from the database.
    pub(crate) async fn account_state(&self, backend: &str) -> Result<AccountState, AppError> {
        let conn = self.db_conn().await?;
        Ok(AccountState::of(
            backend,
            db::get_account(&conn, backend).await?.as_ref(),
        ))
    }

    /// The credentials `backend`'s account surface is called with, read from
    /// the database; [`AppError::NotConfigured`] when none are linked.
    pub(crate) async fn require_credentials(
        &self,
        backend: &str,
    ) -> Result<(String, AccountSecret), AppError> {
        let conn = self.db_conn().await?;
        db::get_account(&conn, backend)
            .await?
            .and_then(|a| a.credentials)
            .ok_or_else(|| AppError::NotConfigured {
                message: "account not configured".into(),
            })
    }

    /// The domain separator `backend`'s issuer keys are checked under: its
    /// override, else the compiled-in one.
    pub(crate) async fn domain_separator(&self, backend: &str) -> Result<String, AppError> {
        Ok(self.account_state(backend).await?.domain_separator)
    }

    /// See [`crate::AppCore::enter_account_setup`].
    pub(crate) async fn enter_account_setup(
        &self,
        backend: &str,
        ticket: u64,
    ) -> Result<bool, AppError> {
        let mut setups = self.account_setups.lock().await;
        let setup = setups.entry(backend.to_string()).or_default();
        if ticket < setup.latest {
            return Ok(false);
        }
        setup.latest = ticket;
        setup.disabled_on_leave = false;
        let conn = self.db_conn().await?;
        self.require_eidola_backend(&conn, backend).await?;
        let enabled = db::get_backend(&conn, backend)
            .await?
            .is_some_and(|row| row.enabled);
        if enabled {
            return Ok(false);
        }
        // Recorded before it is written, so a leave that follows finds it.
        setup.turned_on = true;
        drop(conn);
        self.set_backend_enabled(backend, true).await?;
        Ok(true)
    }

    /// See [`crate::AppCore::leave_account_setup`].
    pub(crate) async fn leave_account_setup(
        &self,
        backend: &str,
        ticket: u64,
    ) -> Result<(), AppError> {
        let mut setups = self.account_setups.lock().await;
        let setup = setups.entry(backend.to_string()).or_default();
        if ticket < setup.latest {
            return Ok(());
        }
        setup.latest = ticket;
        if !std::mem::take(&mut setup.turned_on) {
            return Ok(());
        }
        if self.account_state(backend).await?.has_account() {
            return Ok(());
        }
        setup.disabled_on_leave = true;
        self.set_backend_enabled(backend, false).await
    }

    /// An account was linked at `backend`: one a setup turned the backend on
    /// for, and then off again because it was left before the account came,
    /// turns it back on — the account is for it.
    async fn account_linked_after_setup(&self, backend: &str) -> Result<(), AppError> {
        let mut setups = self.account_setups.lock().await;
        let Some(setup) = setups.get_mut(backend) else {
            return Ok(());
        };
        if !std::mem::take(&mut setup.disabled_on_leave) {
            return Ok(());
        }
        self.set_backend_enabled(backend, true).await
    }

    /// Link `id` / `secret` to `backend` where it holds no account. `Ok(false)`
    /// when one is linked already: it is never overwritten. Refused for a
    /// backend that is not an Eidola one. Emits [`Change::Config`] (the
    /// surfaces that show an account read it with the config) when it linked.
    pub(crate) async fn link_account(
        &self,
        backend: &str,
        id: &str,
        secret: &str,
    ) -> Result<bool, AppError> {
        if id.is_empty() || secret.is_empty() {
            return Err(AppError::Config {
                message: "an account id and secret are both required".into(),
            });
        }
        // The connection first: the database's first open refreshes the
        // registry under the lock taken next.
        let conn = self.db_conn().await?;
        let held = self.registry_write.lock().await;
        self.require_eidola_backend(&conn, backend).await?;
        #[cfg(feature = "test-support")]
        if self
            .test
            .fail_account_writes
            .load(std::sync::atomic::Ordering::Relaxed)
        {
            return Err(AppError::Database {
                message: "injected failure writing an account".into(),
            });
        }
        let linked = db::link_account(&conn, backend, id, secret, now_ms()).await?;
        self.refresh_registry_holding(&held, &conn).await;
        drop(held);
        if linked {
            // A balance read that outlived a reset may have left the previous
            // account's terms.
            self.announce_terms(self.terms_holds.forget(backend));
            self.bus.emit(Change::Config);
            self.account_linked_after_setup(backend).await?;
        }
        Ok(linked)
    }

    /// Unlink `backend`'s account. Its credentials in the wallet stay (they
    /// are spendable without an account). Emits [`Change::Config`] when one
    /// was linked.
    pub(crate) async fn reset_account(&self, backend: &str) -> Result<(), AppError> {
        let conn = self.db_conn().await?;
        let held = self.registry_write.lock().await;
        let reset = db::reset_account(&conn, backend, now_ms()).await?;
        self.refresh_registry_holding(&held, &conn).await;
        // The account the terms gate refused is no longer this profile's.
        self.announce_terms(self.terms_holds.forget(backend));
        if reset {
            self.bus.emit(Change::Config);
        }
        Ok(())
    }

    /// Set `backend`'s domain-separator override (`None` = the compiled-in
    /// separator). Read by [`config::parse_domain_separator`] before it is
    /// written.
    /// Emits [`Change::Config`].
    pub(crate) async fn set_domain_separator(
        &self,
        backend: &str,
        separator: Option<String>,
    ) -> Result<(), AppError> {
        let separator = separator
            .as_deref()
            .map(config::parse_domain_separator)
            .transpose()?;
        let conn = self.db_conn().await?;
        let held = self.registry_write.lock().await;
        self.require_eidola_backend(&conn, backend).await?;
        db::set_domain_separator(&conn, backend, separator.as_deref(), now_ms()).await?;
        self.refresh_registry_holding(&held, &conn).await;
        self.bus.emit(Change::Config);
        Ok(())
    }

    /// Refuse `backend` unless it is a configured Eidola gateway: a direct
    /// engine bills nothing and holds no account (the schema refuses one
    /// too).
    async fn require_eidola_backend(
        &self,
        conn: &turso::Connection,
        backend: &str,
    ) -> Result<(), AppError> {
        match db::get_backend(conn, backend).await? {
            Some(row)
                if row.kind == BackendKind::Eidola.as_str()
                    && row.removed_at.is_none()
                    && row.role.as_deref() == Some(backends::EidolaRole::Engine.as_str()) =>
            {
                Err(AppError::Config {
                    message: format!(
                        "backend `{backend}` is a direct engine: it has no account or wallet"
                    ),
                })
            }
            Some(row) if row.kind == BackendKind::Eidola.as_str() && row.removed_at.is_none() => {
                Ok(())
            }
            Some(_) => Err(AppError::Config {
                message: format!("backend `{backend}` is not an Eidola backend"),
            }),
            None => Err(AppError::NotConfigured {
                message: format!("no backend named `{backend}` is configured"),
            }),
        }
    }
}

/// `backend`, or the default Eidola backend when none is named: the rule
/// every surface that takes an optional backend reads its argument by.
pub fn backend_or_default(backend: Option<&str>) -> &str {
    backend.unwrap_or(backends::EIDOLA_BACKEND_ID)
}

/// One Eidola backend's account setup, as the reader's last setup step left
/// it ([`crate::AppCore::enter_account_setup`]).
#[derive(Debug, Default)]
pub(crate) struct AccountSetup {
    /// The latest ticket seen: an older one is a step the reader has since
    /// superseded.
    latest: u64,
    /// Setup turned the backend on, and has not been left since.
    turned_on: bool,
    /// A leave turned it off again with no account; an account linked
    /// afterwards (a creation that was still on its way) turns it back on.
    disabled_on_leave: bool,
}
