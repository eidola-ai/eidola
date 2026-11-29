//! `ConfigStore` — the synchronous, write-through projection of app-core's
//! config. Owns the `ConfigState` snapshot and all config mutations
//! (account, appearance, domain separator, update feed, …). Reads are synchronous;
//! writes go straight through to `AppCore` and re-read the snapshot. On a
//! real backend each write also emits `Change::Config`, so other windows'
//! `ConfigStore`s refresh via the bus.
//!
//! Per `crates/eidola-gui/STATE.md`: `ConfigState` is not a `Loadable` — it is
//! always present (read synchronously at construction) on a backed store, and
//! `None` only on a stub. The store keeps a `last_error` for write failures so
//! the settings panes can surface them.
//!
//! **Each Eidola gateway's trust bundle and account are cached per backend
//! id** (`trusts`, `accounts`): every gateway has its own connection, pins and
//! account, and each trust write names the gateway it writes.

use std::collections::HashMap;
use std::sync::Arc;

use eidola_app_core::error::AppError;
use eidola_app_core::{AppCore, BackendKind, ConfigState, EidolaTrust};
use gpui::Context;

/// One Eidola gateway's linked account, as the panes show it. The secret is
/// here because the Account pane shows it (masked until asked for); it never
/// leaves this process.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct GatewayAccount {
    pub account_id: Option<String>,
    pub account_secret: Option<String>,
    pub domain_separator: String,
}

impl GatewayAccount {
    /// Whether an account is linked.
    pub fn has_account(&self) -> bool {
        self.account_id.is_some()
    }
}

pub struct ConfigStore {
    app_core: Option<Arc<AppCore>>,
    /// The current config snapshot. `Some` on a backed store (seeded at
    /// construction, refreshed on `Change::Config`); `None` on a stub until a
    /// test installs one.
    state: Option<ConfigState>,
    /// Each Eidola gateway's connection + trust bundle (base URL,
    /// measurements, hardware CAs), read from its backend row via
    /// `AppCore::eidola_trust` (blocking on the core runtime, off the gpui
    /// main thread) and re-read on each write.
    trusts: HashMap<String, EidolaTrust>,
    /// Each Eidola gateway's linked account, read via `AppCore::account_state`.
    accounts: HashMap<String, GatewayAccount>,
    /// The transitional resolved default inference model — fetched separately
    /// from the (DB-free) `ConfigState` via the async `AppCore::default_model`
    /// (blocking on the core runtime off the gpui main thread; `config_state`
    /// deliberately no longer touches the DB). Re-read on each write and on
    /// `Change::Config`/`Change::Templates`.
    default_model: Option<String>,
    /// The last config-write error, surfaced by the settings panes.
    error: Option<AppError>,
}

impl ConfigStore {
    pub fn new(app_core: Option<Arc<AppCore>>) -> Self {
        let mut store = Self {
            app_core,
            state: None,
            trusts: HashMap::new(),
            accounts: HashMap::new(),
            default_model: None,
            error: None,
        };
        store.reread();
        store
    }

    /// A stub store for tests, with no backend and the given fixture state.
    pub fn stub(state: Option<ConfigState>) -> Self {
        Self {
            app_core: None,
            state,
            trusts: HashMap::new(),
            accounts: HashMap::new(),
            default_model: None,
            error: None,
        }
    }

    /// The transitional resolved default inference model — the seeded default
    /// (`config::DEFAULT_MODEL`) on a stub or before it is known.
    pub fn default_model(&self) -> String {
        self.default_model
            .clone()
            .unwrap_or_else(|| eidola_app_core::config::DEFAULT_MODEL.to_string())
    }

    /// The current config snapshot, if known.
    pub fn state(&self) -> Option<&ConfigState> {
        self.state.as_ref()
    }

    /// `backend`'s resolved connection + trust bundle, if known.
    pub fn eidola_trust(&self, backend: &str) -> Option<&EidolaTrust> {
        self.trusts.get(backend)
    }

    /// `backend`'s linked account as last read. The seeded gateway's answers
    /// from the config snapshot on a stub, which has no core to ask.
    pub fn account(&self, backend: &str) -> GatewayAccount {
        if let Some(account) = self.accounts.get(backend) {
            return account.clone();
        }
        match &self.state {
            Some(state) if backend == eidola_app_core::EIDOLA_BACKEND_ID => GatewayAccount {
                account_id: state.account_id.clone(),
                account_secret: state.account_secret.clone(),
                domain_separator: state.domain_separator.clone(),
            },
            _ => GatewayAccount::default(),
        }
    }

    /// Test-only: install a fixture config snapshot.
    #[doc(hidden)]
    pub fn set_state_for_test(&mut self, state: Option<ConfigState>) {
        self.state = state;
    }

    /// Test-only: install a fixture trust snapshot for the seeded gateway.
    #[doc(hidden)]
    pub fn set_eidola_trust_for_test(&mut self, trust: Option<EidolaTrust>) {
        self.set_gateway_trust_for_test(eidola_app_core::EIDOLA_BACKEND_ID, trust);
    }

    /// Test-only: install a fixture trust snapshot for one gateway.
    #[doc(hidden)]
    pub fn set_gateway_trust_for_test(&mut self, backend: &str, trust: Option<EidolaTrust>) {
        match trust {
            Some(t) => self.trusts.insert(backend.to_string(), t),
            None => self.trusts.remove(backend),
        };
    }

    /// Test-only: install a fixture account for one gateway.
    #[doc(hidden)]
    pub fn set_gateway_account_for_test(&mut self, backend: &str, account: GatewayAccount) {
        self.accounts.insert(backend.to_string(), account);
    }

    /// The last config-write error, if any.
    pub fn error(&self) -> Option<&AppError> {
        self.error.as_ref()
    }

    pub fn clear_error(&mut self, cx: &mut Context<Self>) {
        if self.error.take().is_some() {
            cx.notify();
        }
    }

    /// Re-read the snapshot from the backend (bus-driven on `Change::Config`,
    /// and called by views after a config-mutating op completes elsewhere).
    pub fn refresh(&mut self, cx: &mut Context<Self>) {
        if self.app_core.is_some() {
            self.reread();
            cx.notify();
        }
    }

    /// Read everything this store caches: the config snapshot, the default
    /// model, and each Eidola gateway's trust bundle and account. A gateway
    /// the registry no longer lists drops out of both maps.
    fn reread(&mut self) {
        let Some(core) = self.app_core.clone() else {
            return;
        };
        self.state = Some(core.config_state());
        self.default_model = core.runtime().block_on(core.default_model()).ok();
        let gateways: Vec<String> = core
            .runtime()
            .block_on(core.list_backends())
            .map(|list| {
                list.into_iter()
                    .filter(|b| b.kind == BackendKind::Eidola)
                    .map(|b| b.id)
                    .collect()
            })
            .unwrap_or_else(|_| vec![eidola_app_core::EIDOLA_BACKEND_ID.to_string()]);
        let mut trusts = HashMap::new();
        let mut accounts = HashMap::new();
        for id in gateways {
            if let Ok(trust) = core.runtime().block_on(core.eidola_trust(&id)) {
                trusts.insert(id.clone(), trust);
            }
            if let Ok(state) = core.runtime().block_on(core.account_state(&id)) {
                accounts.insert(
                    id,
                    GatewayAccount {
                        account_id: state.account_id.clone(),
                        account_secret: state
                            .account_secret
                            .as_ref()
                            .map(|s| s.expose().to_string()),
                        domain_separator: state.domain_separator.clone(),
                    },
                );
            }
        }
        self.trusts = trusts;
        self.accounts = accounts;
    }

    fn write(
        &mut self,
        backend: &str,
        cx: &mut Context<Self>,
        f: impl FnOnce(&AppCore, &str) -> Result<(), AppError>,
    ) {
        let Some(core) = self.app_core.clone() else {
            return;
        };
        match f(&core, backend) {
            Ok(()) => {
                self.reread();
                self.error = None;
            }
            Err(e) => self.error = Some(e),
        }
        cx.notify();
    }

    pub fn set_base_url(&mut self, backend: &str, url: String, cx: &mut Context<Self>) {
        // The setter moved to the eidola backend row (async); block on the
        // core runtime off the gpui main thread.
        self.write(backend, cx, |c, b| {
            c.runtime().block_on(c.set_base_url(b, url))
        });
    }

    pub fn clear_base_url_override(&mut self, backend: &str, cx: &mut Context<Self>) {
        self.write(backend, cx, |c, b| {
            c.runtime().block_on(c.clear_base_url_override(b))
        });
    }

    /// Revert the trusted-measurements override back to the built-in pin.
    /// There is no single "clear" core call — untrusting every entry in the
    /// override list reverts to the pin (clearing the last one does it), so
    /// this reads the current override set off the trust snapshot and
    /// untrusts each. Writes through the eidola backend row; emits
    /// `Change::Backends`.
    pub fn revert_trusted_measurements(&mut self, backend: &str, cx: &mut Context<Self>) {
        self.write(backend, cx, |c, b| {
            let keys: Vec<String> = c
                .runtime()
                .block_on(c.eidola_trust(b))
                .map(|t| t.trusted_measurements.iter().map(|m| m.key()).collect())
                .unwrap_or_default();
            for key in keys {
                c.runtime().block_on(c.untrust_measurement(b, key))?;
            }
            Ok(())
        });
    }

    /// Add a trusted enclave measurement to the eidola row's override list.
    /// `spec` is the CLI's `<measurement>:<host_data>:<guest_policy>` spec; a
    /// parse failure is
    /// surfaced in the store's `error` (the settings op-error banner) rather
    /// than silently dropped. Writes through the backend row; emits
    /// `Change::Backends`.
    pub fn trust_measurement(&mut self, backend: &str, spec: String, cx: &mut Context<Self>) {
        self.write(backend, cx, |c, b| {
            c.runtime()
                .block_on(c.trust_measurement_spec(b, spec.trim().to_string()))
                .map(|_| ())
        });
    }

    /// Remove a trusted measurement (by its `<measurement>:<host_data>` key)
    /// from the eidola row's
    /// override list. Clearing the last one reverts to the pin. Writes through
    /// the backend row; emits `Change::Backends`.
    pub fn untrust_measurement(&mut self, backend: &str, key: String, cx: &mut Context<Self>) {
        self.write(backend, cx, |c, b| {
            c.runtime()
                .block_on(c.untrust_measurement(b, key))
                .map(|_| ())
        });
    }

    /// Set the eidola hardware root CA (ARK) PEM override. PEM validation
    /// lives in app-core; a failure lands in the op-error banner.
    pub fn set_hardware_root_ca(&mut self, backend: &str, pem: String, cx: &mut Context<Self>) {
        self.write(backend, cx, |c, b| {
            c.runtime().block_on(c.set_hardware_root_ca(b, pem))
        });
    }

    /// Set the eidola hardware intermediate CA (ASK) PEM override.
    pub fn set_hardware_intermediate_ca(
        &mut self,
        backend: &str,
        pem: String,
        cx: &mut Context<Self>,
    ) {
        self.write(backend, cx, |c, b| {
            c.runtime().block_on(c.set_hardware_intermediate_ca(b, pem))
        });
    }

    /// Remove the eidola hardware root CA override (row column back to NULL).
    pub fn clear_hardware_root_ca(&mut self, backend: &str, cx: &mut Context<Self>) {
        self.write(backend, cx, |c, b| {
            c.runtime().block_on(c.clear_hardware_root_ca(b))
        });
    }

    /// Remove the eidola hardware intermediate CA override.
    pub fn clear_hardware_intermediate_ca(&mut self, backend: &str, cx: &mut Context<Self>) {
        self.write(backend, cx, |c, b| {
            c.runtime().block_on(c.clear_hardware_intermediate_ca(b))
        });
    }

    /// Circadian day/night axis (`appearance`). The theme reacts via its
    /// config observation (`theme::wire_config`), not from here.
    pub fn set_appearance(
        &mut self,
        appearance: eidola_app_core::config::AppearanceSetting,
        cx: &mut Context<Self>,
    ) {
        self.write(eidola_app_core::EIDOLA_BACKEND_ID, cx, |c, _| {
            c.set_appearance(appearance)
        });
    }

    /// Circadian time-of-day axis (`time_of_day_tint`).
    pub fn set_time_of_day_tint(
        &mut self,
        tint: eidola_app_core::config::TimeOfDayTint,
        cx: &mut Context<Self>,
    ) {
        self.write(eidola_app_core::EIDOLA_BACKEND_ID, cx, |c, _| {
            c.set_time_of_day_tint(tint)
        });
    }

    /// Circadian fixed light character (`light_character`, used while the
    /// time-of-day axis is off).
    pub fn set_light_character(
        &mut self,
        character: eidola_app_core::config::LightCharacter,
        cx: &mut Context<Self>,
    ) {
        self.write(eidola_app_core::EIDOLA_BACKEND_ID, cx, |c, _| {
            c.set_light_character(character)
        });
    }

    /// The current resolved type-scale factor (Actual Size = `1.0`); `1.0` on a
    /// stub with no config snapshot.
    pub fn font_scale(&self) -> f32 {
        self.state
            .as_ref()
            .map(|s| s.font_scale)
            .unwrap_or(eidola_app_core::config::FONT_SCALE_DEFAULT)
    }

    /// Persist an explicit type-scale factor (clamped in app-core). The theme
    /// reacts via its config observation (`theme::wire_config`), not from here.
    pub fn set_font_scale(&mut self, scale: f32, cx: &mut Context<Self>) {
        self.write(eidola_app_core::EIDOLA_BACKEND_ID, cx, |c, _| {
            c.set_font_scale(scale)
        });
    }

    /// View → Zoom In: step the type scale up one ladder rung (saturating at the
    /// max). Reads the current scale off the snapshot so it works on any window.
    pub fn zoom_in(&mut self, cx: &mut Context<Self>) {
        let next = eidola_app_core::config::font_scale_step_up(self.font_scale());
        self.set_font_scale(next, cx);
    }

    /// View → Zoom Out: step the type scale down one ladder rung (saturating at
    /// the min).
    pub fn zoom_out(&mut self, cx: &mut Context<Self>) {
        let next = eidola_app_core::config::font_scale_step_down(self.font_scale());
        self.set_font_scale(next, cx);
    }

    /// View → Actual Size: reset the type scale to the designed `1.0`.
    pub fn reset_zoom(&mut self, cx: &mut Context<Self>) {
        self.set_font_scale(eidola_app_core::config::FONT_SCALE_DEFAULT, cx);
    }

    /// Set the default space template (the `default_template` config key) — the
    /// template `New Space` / ⌘N instantiates. `AppCore::set_default_template`
    /// emits both `Change::Config` and `Change::Templates`.
    pub fn set_default_template(&mut self, template_id: String, cx: &mut Context<Self>) {
        self.write(eidola_app_core::EIDOLA_BACKEND_ID, cx, |c, _| {
            c.set_default_template(template_id)
        });
    }

    /// The current default template id (from the config snapshot).
    pub fn default_template(&self) -> Option<String> {
        self.state.as_ref().map(|s| s.default_template.clone())
    }

    #[allow(dead_code)]
    pub fn set_account_credentials(
        &mut self,
        backend: &str,
        id: String,
        secret: String,
        cx: &mut Context<Self>,
    ) {
        self.write(backend, cx, |c, b| {
            c.runtime()
                .block_on(c.set_account_credentials(b, id, secret))
        });
    }
}
