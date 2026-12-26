//! `ConfigStore` — the synchronous, write-through projection of app-core's
//! config on desktop, and an asynchronous projection on the browser event loop.
//! Owns the `ConfigState` snapshot and all config mutations
//! (account, appearance, domain separator, update feed, …). Reads are synchronous;
//! writes go straight through to `AppCore` and re-read the snapshot. Browser
//! database reads use an owned refresh task because there is no blocking runtime. On a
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
//!
//! **A direct engine's bundle is cached beside them** (`engine_trusts`): its
//! address, whether a token is set (never the token), the pins it is checked
//! against and its hardware-CA overrides. Its writes are reported under the
//! control that made them ([`EngineControl`]), keyed by the engine.

use std::collections::HashMap;
use std::sync::Arc;

use eidola_app_core::error::AppError;
use eidola_app_core::{AppCore, BackendKind, ConfigState, EidolaRole, EidolaTrust, EngineTrust};
use gpui::Context;

/// A control of a direct engine's detail whose write can be refused: each
/// refusal stands under its own control.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum EngineControl {
    Address,
    Token,
    Pins,
    RootCa,
    IntermediateCa,
}

/// Why an engine write was refused: what app-core answered, or what the
/// detail refused of what was typed before writing anything. Neither carries
/// a token.
#[derive(Clone, Debug)]
pub enum EngineWriteError {
    Refused(AppError),
    /// The token is not one an engine boots with (16 to 1024 visible ASCII
    /// characters).
    TokenShape,
}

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
    /// Each direct engine's bundle, read via `AppCore::engine_trust`.
    engine_trusts: HashMap<String, EngineTrust>,
    /// Refused engine writes, keyed by engine and control.
    engine_errors: HashMap<(String, EngineControl), EngineWriteError>,
    /// The transitional resolved default inference model — fetched separately
    /// from the (DB-free) `ConfigState` via the async `AppCore::default_model`
    /// (blocking on the core runtime off the gpui main thread; `config_state`
    /// deliberately no longer touches the DB). Re-read on each write and on
    /// `Change::Config`/`Change::Templates`.
    default_model: Option<String>,
    /// The last config-write error, surfaced by the settings panes.
    error: Option<AppError>,
    #[cfg(target_family = "wasm")]
    refresh_task: Option<gpui::Task<()>>,
}

impl ConfigStore {
    pub fn new(app_core: Option<Arc<AppCore>>) -> Self {
        let mut store = Self {
            app_core,
            state: None,
            trusts: HashMap::new(),
            accounts: HashMap::new(),
            engine_trusts: HashMap::new(),
            engine_errors: HashMap::new(),
            default_model: None,
            error: None,
            #[cfg(target_family = "wasm")]
            refresh_task: None,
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
            engine_trusts: HashMap::new(),
            engine_errors: HashMap::new(),
            default_model: None,
            error: None,
            #[cfg(target_family = "wasm")]
            refresh_task: None,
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

    /// Direct engine `backend`'s bundle, if known.
    pub fn engine_trust(&self, backend: &str) -> Option<&EngineTrust> {
        self.engine_trusts.get(backend)
    }

    /// Test-only: install a fixture bundle for one direct engine.
    #[doc(hidden)]
    pub fn set_engine_trust_for_test(&mut self, backend: &str, trust: Option<EngineTrust>) {
        match trust {
            Some(t) => self.engine_trusts.insert(backend.to_string(), t),
            None => self.engine_trusts.remove(backend),
        };
    }

    /// The refusal standing under one control of an engine's detail.
    pub fn engine_error(&self, backend: &str, control: EngineControl) -> Option<&EngineWriteError> {
        self.engine_errors.get(&(backend.to_string(), control))
    }

    /// Acknowledge one engine control's refusal.
    pub fn clear_engine_error(
        &mut self,
        backend: &str,
        control: EngineControl,
        cx: &mut Context<Self>,
    ) {
        if self
            .engine_errors
            .remove(&(backend.to_string(), control))
            .is_some()
        {
            cx.notify();
        }
    }

    /// Test seam: stand a refusal under one engine control.
    #[doc(hidden)]
    pub fn set_engine_error_for_test(
        &mut self,
        backend: &str,
        control: EngineControl,
        error: EngineWriteError,
    ) {
        self.engine_errors
            .insert((backend.to_string(), control), error);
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
    #[cfg(not(target_family = "wasm"))]
    pub fn refresh(&mut self, cx: &mut Context<Self>) {
        if self.app_core.is_some() {
            self.reread();
            cx.notify();
        }
    }

    /// Read everything this store caches: the config snapshot, the default
    /// model, and each Eidola gateway's trust bundle and account. A gateway
    /// the registry no longer lists drops out of both maps.
    #[cfg(not(target_family = "wasm"))]
    fn reread(&mut self) {
        let Some(core) = self.app_core.clone() else {
            return;
        };
        self.state = Some(core.config_state());
        self.default_model = core.runtime().block_on(core.default_model()).ok();
        let eidola: Vec<(String, bool)> = core
            .runtime()
            .block_on(core.list_backends())
            .map(|list| {
                list.into_iter()
                    .filter(|b| b.kind == BackendKind::Eidola)
                    .map(|b| (b.id, b.role == Some(EidolaRole::Engine)))
                    .collect()
            })
            .unwrap_or_else(|_| vec![(eidola_app_core::EIDOLA_BACKEND_ID.to_string(), false)]);
        let (engines, gateways): (Vec<_>, Vec<_>) = eidola.into_iter().partition(|(_, e)| *e);
        let mut engine_trusts = HashMap::new();
        for (id, _) in &engines {
            if let Ok(trust) = core.runtime().block_on(core.engine_trust(id)) {
                engine_trusts.insert(id.clone(), trust);
            }
        }
        self.engine_errors
            .retain(|(id, _), _| engine_trusts.contains_key(id));
        self.engine_trusts = engine_trusts;
        let gateways = gateways.into_iter().map(|(id, _)| id);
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

    /// Browser construction can read the config cache synchronously; database
    /// projections are refreshed by the owned task once the store is an entity.
    #[cfg(target_family = "wasm")]
    fn reread(&mut self) {
        self.state = self.app_core.as_ref().map(|core| core.config_state());
    }

    #[cfg(target_family = "wasm")]
    pub fn refresh(&mut self, cx: &mut Context<Self>) {
        let Some(core) = self.app_core.clone() else {
            return;
        };
        self.reread();
        self.refresh_task = Some(cx.spawn(async move |this, cx| {
            let result = crate::bridge::bridge(core, |core| async move {
                let default_model = core.default_model().await.ok();
                let backends = core.list_backends().await?;
                let mut trusts = HashMap::new();
                let mut accounts = HashMap::new();
                let mut engine_trusts = HashMap::new();
                for backend in backends
                    .into_iter()
                    .filter(|b| b.kind == BackendKind::Eidola)
                {
                    let id = backend.id;
                    if backend.role == Some(EidolaRole::Engine) {
                        if let Ok(trust) = core.engine_trust(&id).await {
                            engine_trusts.insert(id, trust);
                        }
                    } else {
                        if let Ok(trust) = core.eidola_trust(&id).await {
                            trusts.insert(id.clone(), trust);
                        }
                        if let Ok(state) = core.account_state(&id).await {
                            accounts.insert(
                                id,
                                GatewayAccount {
                                    account_id: state.account_id,
                                    account_secret: state
                                        .account_secret
                                        .as_ref()
                                        .map(|s| s.expose().to_string()),
                                    domain_separator: state.domain_separator,
                                },
                            );
                        }
                    }
                }
                Ok((default_model, trusts, accounts, engine_trusts))
            })
            .await;
            let _ = this.update(cx, |this, cx| {
                this.refresh_task = None;
                match result {
                    Ok((default_model, trusts, accounts, engine_trusts)) => {
                        this.default_model = default_model;
                        this.trusts = trusts;
                        this.accounts = accounts;
                        this.engine_errors
                            .retain(|(id, _), _| engine_trusts.contains_key(id));
                        this.engine_trusts = engine_trusts;
                        this.error = None;
                    }
                    Err(error) => this.error = Some(error),
                }
                cx.notify();
            });
        }));
        cx.notify();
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

    #[cfg(not(target_family = "wasm"))]
    pub fn set_base_url(&mut self, backend: &str, url: String, cx: &mut Context<Self>) {
        // The setter moved to the eidola backend row (async); block on the
        // core runtime off the gpui main thread.
        self.write(backend, cx, |c, b| {
            c.runtime().block_on(c.set_base_url(b, url))
        });
    }

    #[cfg(not(target_family = "wasm"))]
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
    #[cfg(not(target_family = "wasm"))]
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
    #[cfg(not(target_family = "wasm"))]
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
    #[cfg(not(target_family = "wasm"))]
    pub fn untrust_measurement(&mut self, backend: &str, key: String, cx: &mut Context<Self>) {
        self.write(backend, cx, |c, b| {
            c.runtime()
                .block_on(c.untrust_measurement(b, key))
                .map(|_| ())
        });
    }

    /// Set the eidola hardware root CA (ARK) PEM override. PEM validation
    /// lives in app-core; a failure lands in the op-error banner.
    #[cfg(not(target_family = "wasm"))]
    pub fn set_hardware_root_ca(&mut self, backend: &str, pem: String, cx: &mut Context<Self>) {
        self.write(backend, cx, |c, b| {
            c.runtime().block_on(c.set_hardware_root_ca(b, pem))
        });
    }

    /// Set the eidola hardware intermediate CA (ASK) PEM override.
    #[cfg(not(target_family = "wasm"))]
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
    #[cfg(not(target_family = "wasm"))]
    pub fn clear_hardware_root_ca(&mut self, backend: &str, cx: &mut Context<Self>) {
        self.write(backend, cx, |c, b| {
            c.runtime().block_on(c.clear_hardware_root_ca(b))
        });
    }

    /// Remove the eidola hardware intermediate CA override.
    #[cfg(not(target_family = "wasm"))]
    pub fn clear_hardware_intermediate_ca(&mut self, backend: &str, cx: &mut Context<Self>) {
        self.write(backend, cx, |c, b| {
            c.runtime().block_on(c.clear_hardware_intermediate_ca(b))
        });
    }

    /// One write of a direct engine's bundle, reported under `control`: its
    /// opening clears that control's refusal, and a refusal stands there.
    #[cfg(not(target_family = "wasm"))]
    fn engine_write(
        &mut self,
        backend: &str,
        control: EngineControl,
        cx: &mut Context<Self>,
        f: impl FnOnce(&AppCore, &str) -> Result<(), AppError>,
    ) -> bool {
        let key = (backend.to_string(), control);
        self.engine_errors.remove(&key);
        let Some(core) = self.app_core.clone() else {
            cx.notify();
            return true;
        };
        let ok = match f(&core, backend) {
            Ok(()) => {
                self.reread();
                true
            }
            Err(e) => {
                self.engine_errors.insert(key, EngineWriteError::Refused(e));
                false
            }
        };
        cx.notify();
        ok
    }

    /// Set a direct engine's token. A token outside the shape an engine boots
    /// with is refused here, before anything is written. Answers whether it
    /// was handed over.
    #[cfg(not(target_family = "wasm"))]
    pub fn set_engine_token(
        &mut self,
        backend: &str,
        token: String,
        cx: &mut Context<Self>,
    ) -> bool {
        if eidola_app_core::backends::EngineToken::new(token.clone()).is_err() {
            self.engine_errors.insert(
                (backend.to_string(), EngineControl::Token),
                EngineWriteError::TokenShape,
            );
            cx.notify();
            return false;
        }
        self.engine_write(backend, EngineControl::Token, cx, move |c, b| {
            c.runtime().block_on(c.set_engine_token(b, token))
        })
    }

    /// Forget a direct engine's token.
    #[cfg(not(target_family = "wasm"))]
    pub fn clear_engine_token(&mut self, backend: &str, cx: &mut Context<Self>) -> bool {
        self.engine_write(backend, EngineControl::Token, cx, |c, b| {
            c.runtime().block_on(c.clear_engine_token(b))
        })
    }

    /// Point a direct engine at another address.
    #[cfg(not(target_family = "wasm"))]
    pub fn set_engine_address(
        &mut self,
        backend: &str,
        url: String,
        cx: &mut Context<Self>,
    ) -> bool {
        self.engine_write(backend, EngineControl::Address, cx, move |c, b| {
            c.runtime().block_on(c.set_base_url(b, url))
        })
    }

    /// Trust a whole pin (its JSON) for a direct engine, which then replaces
    /// this build's engine pins.
    #[cfg(not(target_family = "wasm"))]
    pub fn trust_engine_pin(
        &mut self,
        backend: &str,
        pin_json: String,
        cx: &mut Context<Self>,
    ) -> bool {
        self.engine_write(backend, EngineControl::Pins, cx, move |c, b| {
            c.runtime()
                .block_on(c.trust_engine_pin(b, pin_json))
                .map(|_| ())
        })
    }

    /// Stop trusting one of a direct engine's own pins (by launch identity).
    #[cfg(not(target_family = "wasm"))]
    pub fn untrust_engine_pin(
        &mut self,
        backend: &str,
        key: String,
        cx: &mut Context<Self>,
    ) -> bool {
        self.engine_write(backend, EngineControl::Pins, cx, move |c, b| {
            c.runtime()
                .block_on(c.untrust_measurement(b, key))
                .map(|_| ())
        })
    }

    /// Put a direct engine back on this build's engine pins.
    #[cfg(not(target_family = "wasm"))]
    pub fn revert_engine_pins(&mut self, backend: &str, cx: &mut Context<Self>) -> bool {
        self.engine_write(backend, EngineControl::Pins, cx, |c, b| {
            c.runtime().block_on(c.clear_trusted_measurements(b))
        })
    }

    /// Set (`Some`) or clear (`None`) one of a direct engine's hardware-CA
    /// overrides; `root` names which.
    #[cfg(not(target_family = "wasm"))]
    pub fn set_engine_ca(
        &mut self,
        backend: &str,
        root: bool,
        pem: Option<String>,
        cx: &mut Context<Self>,
    ) -> bool {
        let control = if root {
            EngineControl::RootCa
        } else {
            EngineControl::IntermediateCa
        };
        self.engine_write(backend, control, cx, move |c, b| {
            let rt = c.runtime();
            match (root, pem) {
                (true, Some(pem)) => rt.block_on(c.set_hardware_root_ca(b, pem)),
                (false, Some(pem)) => rt.block_on(c.set_hardware_intermediate_ca(b, pem)),
                (true, None) => rt.block_on(c.clear_hardware_root_ca(b)),
                (false, None) => rt.block_on(c.clear_hardware_intermediate_ca(b)),
            }
        })
    }

    /// The language the app is in: a shipped locale's tag, or `None` to follow
    /// the system. The locale reacts via its config observation
    /// (`i18n::wire_config`), not from here.
    pub fn set_language(&mut self, tag: Option<&str>, cx: &mut Context<Self>) {
        let tag = tag.map(str::to_string);
        self.write(eidola_app_core::EIDOLA_BACKEND_ID, cx, |c, _| {
            c.set_language(tag)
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
    #[cfg(not(target_family = "wasm"))]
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
