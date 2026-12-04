//! Mobile app services around the shared GUI stores. The Library and space
//! screens use the same registry, Space entities and bus dispatch as desktop;
//! the shell account flow and bundle updater remain mobile services.

use std::rc::Rc;
use std::sync::Arc;

use eidola_app_core::AppCore;
use eidola_app_core::changes::{Change, ChangeEvent};
use eidola_gui_common::stores::{self as shared, BusBridge, SpacesStore};
use gpui::{App, AppContext as _, Entity};
use tokio::sync::broadcast::error::RecvError;

use super::account_store::{AccountStore, WalletStore};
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
        let account = cx.new(|cx| AccountStore::new(core.clone(), cx));
        let wallet = cx.new(|_| WalletStore::new(core.clone()));
        let updates = cx.new(|cx| UpdateStore::new(core.clone(), host.clone(), cx));
        Self {
            core,
            host,
            spaces: shared.spaces.clone(),
            shared,
            account,
            wallet,
            updates,
            shared_bus,
        }
    }
}

/// Forward the change bus to the stores for the app's lifetime — the one
/// place the core's channels meet gpui, and so its one sanctioned detached
/// task: nothing ever needs to cancel it.
pub fn install_bus_bridge(stores: &Stores, preferred_languages: Vec<String>, cx: &mut App) {
    let mut events = stores.core.subscribe_changes();
    let account = stores.account.downgrade();
    let wallet = stores.wallet.downgrade();
    let core = stores.core.clone();
    cx.spawn(async move |cx| {
        loop {
            let received = events.recv().await;
            let dispatched = match received {
                // The appearance and language settings live in the config.
                Ok(ChangeEvent {
                    change: Change::Config,
                    ..
                }) => {
                    let config = core.config_state();
                    cx.update(|cx| {
                        super::theme::set_settings(super::theme::settings_of(&config), cx);
                        super::i18n::apply(
                            super::i18n::resolve(config.language.as_deref(), &preferred_languages),
                            cx,
                        );
                    });
                    // The account's credentials live in the config too.
                    account.update(cx, |a, cx| a.on_config_changed(cx))
                }
                Ok(ChangeEvent {
                    change: Change::Backends,
                    ..
                }) => account.update(cx, |a, cx| a.refresh_backends(cx)),
                // The phone shows the seeded gateway's wallet only; another
                // gateway's event is not its to answer.
                Ok(ChangeEvent {
                    change: Change::Wallet(backend) | Change::Account(backend),
                    ..
                }) => {
                    if backend == super::account_store::EIDOLA_BACKEND {
                        wallet.update(cx, |w, cx| w.on_changed(cx))
                    } else {
                        Ok(())
                    }
                }
                Ok(_) => Ok(()),
                Err(RecvError::Lagged(_)) => {
                    account
                        .update(cx, |a, cx| {
                            a.on_config_changed(cx);
                            a.refresh_backends(cx);
                        })
                        .ok();
                    wallet.update(cx, |w, cx| w.on_changed(cx)).ok();
                    Ok(())
                }
                Err(RecvError::Closed) => break,
            };
            if dispatched.is_err() {
                break;
            }
        }
    })
    .detach();
}
