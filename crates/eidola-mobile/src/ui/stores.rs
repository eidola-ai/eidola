//! Mobile app services around the shared GUI stores. Every screen reads the
//! same registry, entities and bus dispatch as desktop; the account steps
//! ([`AccountFlow`]) and the bundle updater remain mobile services.

use std::rc::Rc;
use std::sync::Arc;

use eidola_app_core::AppCore;
use eidola_gui_common::stores::{
    self as shared, AccountStore, BusBridge, SpacesStore, WalletStore,
};
use gpui::{App, AppContext as _, Entity};

use super::account_flow::{AccountFlow, EIDOLA_BACKEND};
use super::host::Host;
use super::update_store::UpdateStore;

#[derive(Clone)]
pub struct Stores {
    pub core: Arc<AppCore>,
    pub host: Rc<dyn Host>,
    pub shared: shared::Stores,
    pub spaces: Entity<SpacesStore>,
    pub account: Entity<AccountStore>,
    pub wallet: Entity<WalletStore>,
    pub account_flow: Entity<AccountFlow>,
    pub updates: Entity<UpdateStore>,
    // Retained for the host's lifetime, just as on desktop.
    pub shared_bus: BusBridge,
}

impl Stores {
    pub fn new(core: Arc<AppCore>, host: Rc<dyn Host>, cx: &mut App) -> Self {
        let shared = shared::Stores::new(core.clone(), cx);
        let shared_bus = shared::install_bus_bridge(&shared, cx);
        shared.config.update(cx, |store, cx| store.refresh(cx));
        shared.spaces.update(cx, |store, cx| store.refresh(cx));
        shared.backends.update(cx, |store, cx| store.refresh(cx));
        shared.models.update(cx, |store, cx| store.refresh(cx));
        let account_flow = cx.new(|_| AccountFlow::new(core.clone(), &shared));
        let updates = cx.new(|cx| UpdateStore::new(core.clone(), host.clone(), cx));
        Self {
            core,
            host,
            spaces: shared.spaces.clone(),
            account: shared.account.clone(),
            wallet: shared.wallet.clone(),
            shared,
            account_flow,
            updates,
            shared_bus,
        }
    }

    /// The linked account's id and secret.
    pub fn credentials(&self, cx: &App) -> Option<(String, String)> {
        let config = self.shared.config.read(cx).state()?;
        Some((config.account_id.clone()?, config.account_secret.clone()?))
    }

    pub fn has_account(&self, cx: &App) -> bool {
        self.credentials(cx).is_some()
    }

    /// Ask the account service for the balance and the subscription, when
    /// there is an account to ask about.
    pub fn refresh_standing(&self, cx: &mut App) {
        if self.has_account(cx) {
            self.account.update(cx, |a, cx| {
                a.refresh_balances(EIDOLA_BACKEND, cx);
                a.refresh_subscription(EIDOLA_BACKEND, cx);
            });
        }
    }
}
