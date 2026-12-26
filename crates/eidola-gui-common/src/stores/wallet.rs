//! `WalletStore` — each Eidola gateway's credential lifecycle listing and
//! in-flight recovery, keyed by backend id.
//!
//! Owns two cells per gateway:
//! - `lifecycle` — every credential with its computed state (active /
//!   spending / spent / expired), the Wallet pane's listing.
//! - `credentials` — the active (spendable) credentials, which the chat
//!   onboarding stage consults to decide whether to show the plans page.
//! - `expiry` — the wallet's value by issuer key and deadline
//!   (`eidola_app_core::wallet_expiry`), the pane's expiry summary. It is
//!   classified against the clock at render, and a tick slot notifies at its
//!   next deadline or notice window, so a pane left open moves value from
//!   "spend by" to "expired" without a read.
//!
//! All are refreshed together (local reads) on `Change::Wallet(backend)`, for
//! that gateway only, and at startup for the seeded one. A read lands in the cell of
//! the gateway it was issued for, so a pane that has switched gateways is
//! never handed the previous one's listing.

use std::collections::HashMap;
use std::sync::Arc;

use eidola_app_core::wallet_expiry::WalletExpiry;
use eidola_app_core::{AppCore, CredentialInfo, CredentialLifecycleInfo};
use gpui::{Context, Task};

use eidola_app_core::error::AppError;

use crate::bridge::bridge;
use crate::loadable::Loadable;

pub struct WalletStore {
    app_core: Option<Arc<AppCore>>,
    wallets: HashMap<String, Cells>,
}

#[derive(Default)]
struct Cells {
    lifecycle: Loadable<Vec<CredentialLifecycleInfo>>,
    credentials: Loadable<Vec<CredentialInfo>>,
    expiry: Loadable<WalletExpiry>,
    /// Notifies at `expiry`'s next change against the clock (replace =
    /// cancel).
    tick: Option<Task<()>>,
    /// Supersede slot for the combined refresh.
    task: Option<Task<()>>,
    /// Slot for an in-flight recovery (its own slot so it doesn't cancel a
    /// listing refresh).
    recover_task: Option<Task<()>>,
}

static NOT_LOADED: std::sync::LazyLock<Loadable<Vec<CredentialLifecycleInfo>>> =
    std::sync::LazyLock::new(|| Loadable::NotLoaded);
static EXPIRY_NOT_LOADED: std::sync::LazyLock<Loadable<WalletExpiry>> =
    std::sync::LazyLock::new(|| Loadable::NotLoaded);

impl WalletStore {
    pub fn new(app_core: Option<Arc<AppCore>>) -> Self {
        Self {
            app_core,
            wallets: HashMap::new(),
        }
    }

    /// A stub store with fixture lifecycle + active-credential lists for the
    /// seeded gateway (tests).
    pub fn stub(lifecycle: Vec<CredentialLifecycleInfo>, credentials: Vec<CredentialInfo>) -> Self {
        let cells = Cells {
            lifecycle: if lifecycle.is_empty() {
                Loadable::NotLoaded
            } else {
                Loadable::loaded(lifecycle)
            },
            credentials: if credentials.is_empty() {
                Loadable::NotLoaded
            } else {
                Loadable::loaded(credentials)
            },
            ..Cells::default()
        };
        Self {
            app_core: None,
            wallets: HashMap::from([(eidola_app_core::EIDOLA_BACKEND_ID.to_string(), cells)]),
        }
    }

    fn cells(&mut self, backend: &str) -> &mut Cells {
        self.wallets.entry(backend.to_string()).or_default()
    }

    // -- Reads --------------------------------------------------------------

    pub fn lifecycle(&self, backend: &str) -> &Loadable<Vec<CredentialLifecycleInfo>> {
        self.wallets
            .get(backend)
            .map(|c| &c.lifecycle)
            .unwrap_or(&NOT_LOADED)
    }

    /// The lifecycle rows as a slice.
    pub fn lifecycle_rows(&self, backend: &str) -> &[CredentialLifecycleInfo] {
        self.lifecycle(backend)
            .value()
            .map(|v| v.as_slice())
            .unwrap_or(&[])
    }

    /// `backend`'s value by issuer key and deadline.
    pub fn expiry(&self, backend: &str) -> &Loadable<WalletExpiry> {
        self.wallets
            .get(backend)
            .map(|c| &c.expiry)
            .unwrap_or(&EXPIRY_NOT_LOADED)
    }

    /// The active (spendable) credentials as a slice.
    pub fn credentials(&self, backend: &str) -> &[CredentialInfo] {
        self.wallets
            .get(backend)
            .and_then(|c| c.credentials.value())
            .map(|v| v.as_slice())
            .unwrap_or(&[])
    }

    /// True while either listing cell is doing an initial load or is stale —
    /// the wallet pane's "Loading…" hint.
    pub fn is_loading(&self, backend: &str) -> bool {
        let lifecycle = self.lifecycle(backend);
        lifecycle.is_loading()
            || lifecycle.is_stale()
            || self
                .wallets
                .get(backend)
                .is_some_and(|c| c.recover_task.is_some())
    }

    /// Test-only: seat `backend`'s listing.
    #[doc(hidden)]
    pub fn set_lifecycle_for_test(
        &mut self,
        backend: &str,
        lifecycle: Loadable<Vec<CredentialLifecycleInfo>>,
        cx: &mut Context<Self>,
    ) {
        self.cells(backend).lifecycle = lifecycle;
        cx.notify();
    }

    /// Test-only: seat `backend`'s expiry summary, as a read would.
    #[doc(hidden)]
    pub fn set_expiry_for_test(
        &mut self,
        backend: &str,
        expiry: Loadable<WalletExpiry>,
        cx: &mut Context<Self>,
    ) {
        self.cells(backend).expiry = expiry;
        self.arm_tick(backend, cx);
        cx.notify();
    }

    /// Notify at `backend`'s next expiry boundary, replacing any earlier tick.
    fn arm_tick(&mut self, backend: &str, cx: &mut Context<Self>) {
        let now = eidola_app_core::now_ms();
        let cells = self.cells(backend);
        let next = cells.expiry.value().and_then(|e| e.next_change(now));
        let key = backend.to_string();
        cells.tick = next.map(|at| {
            let wait = std::time::Duration::from_millis(u64::try_from(at - now).unwrap_or(0));
            cx.spawn(async move |this, cx| {
                cx.background_executor().timer(wait).await;
                let _ = this.update(cx, |this, cx| {
                    this.arm_tick(&key, cx);
                    cx.notify();
                });
            })
        });
    }

    // -- Refresh ------------------------------------------------------------

    /// Refresh `backend`'s lifecycle listing and active-credential list in
    /// one task. Fire-and-notify supersede slot.
    pub fn refresh(&mut self, backend: &str, cx: &mut Context<Self>) {
        let Some(core) = self.app_core.clone() else {
            return;
        };
        let key = backend.to_string();
        let backend = key.clone();
        let cells = self.cells(&key);
        cells.lifecycle = std::mem::take(&mut cells.lifecycle).to_loading();
        cells.credentials = std::mem::take(&mut cells.credentials).to_loading();
        cells.expiry = std::mem::take(&mut cells.expiry).to_loading();
        cells.task = Some(cx.spawn(async move |this, cx| {
            let result = bridge(core, |c| async move {
                let lifecycle = c.wallet_lifecycle(&backend).await?;
                let active = c.wallet_credentials(&backend).await?;
                let expiry = c.wallet_expiry(&backend).await?;
                Ok((lifecycle, active, expiry))
            })
            .await;
            let _ = this.update(cx, |this, cx| {
                let cells = this.cells(&key);
                match result {
                    Ok((lifecycle, active, expiry)) => {
                        cells.lifecycle = Loadable::loaded(lifecycle);
                        cells.credentials = Loadable::loaded(active);
                        cells.expiry = Loadable::loaded(expiry);
                    }
                    Err(e) => {
                        cells.lifecycle =
                            std::mem::take(&mut cells.lifecycle).resolve(Err(e.clone()));
                        cells.credentials =
                            std::mem::take(&mut cells.credentials).resolve(Err(e.clone()));
                        cells.expiry = std::mem::take(&mut cells.expiry).resolve(Err(e));
                    }
                }
                cells.task = None;
                this.arm_tick(&key, cx);
                cx.notify();
            });
        }));
        cx.notify();
    }

    /// Answer `Change::Wallet(backend)`: re-read that gateway's listing, if a
    /// surface has read it. (A listing is a local read; it is scoped all the
    /// same, so the store's answer to an event is about that event's gateway.)
    /// Whether a surface has read `backend`'s listing (test seam).
    #[doc(hidden)]
    pub fn has_read_for_test(&self, backend: &str) -> bool {
        self.wallets.contains_key(backend)
    }

    pub fn on_wallet_changed(&mut self, backend: &str, cx: &mut Context<Self>) {
        if self.wallets.contains_key(backend) {
            self.refresh(backend, cx);
        }
    }

    /// Re-read every gateway's listing this store holds — local reads only,
    /// the answer to a lagged bus, which may have dropped any of their
    /// changes.
    pub fn refresh_all(&mut self, cx: &mut Context<Self>) {
        let keys: Vec<String> = self.wallets.keys().cloned().collect();
        for key in keys {
            self.refresh(&key, cx);
        }
    }

    /// Attempt recovery of `backend`'s in-flight credentials, then refresh
    /// its listings. `on_done` receives the recovered nonces so the caller can
    /// surface a result message. The whole flow is owned by the gateway's
    /// `recover_task`.
    pub fn recover(
        &mut self,
        backend: &str,
        cx: &mut Context<Self>,
        on_done: impl FnOnce(&mut WalletStore, Result<Vec<String>, AppError>, &mut Context<WalletStore>)
        + 'static,
    ) {
        let Some(core) = self.app_core.clone() else {
            return;
        };
        let key = backend.to_string();
        let backend = key.clone();
        let slot = key.clone();
        self.cells(&slot).recover_task = Some(cx.spawn(async move |this, cx| {
            let result = bridge(core, |c| async move {
                let recovered = c.recover_spending_credentials(&backend).await?;
                let lifecycle = c.wallet_lifecycle(&backend).await?;
                let active = c.wallet_credentials(&backend).await?;
                let expiry = c.wallet_expiry(&backend).await?;
                Ok((recovered, lifecycle, active, expiry))
            })
            .await;
            let _ = this.update(cx, |this, cx| {
                let cells = this.cells(&key);
                cells.recover_task = None;
                let outcome = result.map(|(recovered, lifecycle, active, expiry)| {
                    cells.lifecycle = Loadable::loaded(lifecycle);
                    cells.credentials = Loadable::loaded(active);
                    cells.expiry = Loadable::loaded(expiry);
                    recovered
                });
                if outcome.is_ok() {
                    this.arm_tick(&key, cx);
                }
                cx.notify();
                on_done(this, outcome, cx);
            });
        }));
        cx.notify();
    }
}
