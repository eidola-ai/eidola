//! `ConfigStore` — what the app's settings and its Eidola backends' trust hold,
//! and every write to either.
//!
//! **Two halves with two reads.** The config snapshot ([`ConfigState`]) lives
//! in app-core's memory, so it is not a `Loadable`: it is read synchronously,
//! at construction and at every refresh, and is `None` only on a stub. What
//! lives in the database (the default model, each backend's trust and account)
//! is one [`Projection`], read by a task: a refresh or a trust write never
//! holds the UI thread. Desktop construction alone waits for that read, before
//! any window exists, so the first frame has it; the browser cannot wait, and
//! has it once its first refresh lands.
//!
//! An app-wide setting is written to the config file as it is chosen
//! ([`ConfigStore::write_config`]). A write to a backend's row runs in the
//! background, in order ([`ConfigStore::write_gateway`],
//! [`ConfigStore::write_engine`]), and answers whether it was accepted, which
//! is what an editor waits for before it closes.
//!
//! Each write also emits `Change::Config` or `Change::Backends`, so another
//! process's or window's write arrives as a refresh.
//!
//! **Each Eidola gateway's trust bundle and account are cached per backend
//! id** (`trusts`, `accounts`): every gateway has its own connection, pins and
//! account, and each trust write names the gateway it writes.
//!
//! **A direct engine's bundle is cached beside them** (`engine_trusts`): its
//! address, whether a token is set (never the token), the pins it is checked
//! against and its hardware-CA overrides. Its writes are reported under the
//! control that made them ([`TrustControl`]), keyed by the engine.

use std::collections::HashMap;
use std::sync::Arc;

use eidola_app_core::error::AppError;
use eidola_app_core::{AppCore, BackendKind, ConfigState, EidolaRole, EidolaTrust, EngineTrust};
use gpui::{Context, Task};
use tokio::sync::oneshot;

use super::write_queue::{Landing, WriteQueue};
use crate::bridge::{MaybeSend, bridge};

/// One of the two hardware CAs a backend's trust can override.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum CaKind {
    Root,
    Intermediate,
}

/// A control of a backend's trust detail whose write can be refused. Writes
/// are sequenced per control, and a direct engine's refusal stands under its
/// own.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum TrustControl {
    Address,
    Token,
    Pins,
    RootCa,
    IntermediateCa,
}

impl From<CaKind> for TrustControl {
    fn from(kind: CaKind) -> Self {
        match kind {
            CaKind::Root => Self::RootCa,
            CaKind::Intermediate => Self::IntermediateCa,
        }
    }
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
    projection: Projection,
    /// Refused engine writes, keyed by engine and control.
    engine_errors: HashMap<(String, TrustControl), EngineWriteError>,
    /// The last refused config or gateway write, or a failed read of the
    /// backends, surfaced by the settings panes.
    error: Option<AppError>,
    refresh_task: Option<Task<()>>,
    writes: WriteQueue<TrustWrite>,
}

/// Which trust write a slot sequences: one backend's one control. The core
/// serializes the writes of one row whatever they set.
type TrustWrite = (String, TrustControl);

/// What this store caches out of the database.
#[derive(Default)]
struct Projection {
    /// The resolved default inference model.
    default_model: Option<String>,
    /// Each Eidola gateway's connection and trust bundle (base URL,
    /// measurements, hardware CAs).
    trusts: HashMap<String, EidolaTrust>,
    /// Each Eidola gateway's linked account.
    accounts: HashMap<String, GatewayAccount>,
    /// Each direct engine's bundle.
    engine_trusts: HashMap<String, EngineTrust>,
}

/// Read the whole projection. A backend the registry no longer lists, or whose
/// row cannot be read, is absent from it.
async fn read_projection(core: Arc<AppCore>) -> Result<Projection, AppError> {
    let mut out = Projection {
        default_model: core.default_model().await.ok(),
        ..Default::default()
    };
    let backends = core.list_backends().await?;
    for backend in backends
        .into_iter()
        .filter(|b| b.kind == BackendKind::Eidola)
    {
        let id = backend.id;
        if backend.role == Some(EidolaRole::Engine) {
            if let Ok(trust) = core.engine_trust(&id).await {
                out.engine_trusts.insert(id, trust);
            }
            continue;
        }
        if let Ok(trust) = core.eidola_trust(&id).await {
            out.trusts.insert(id.clone(), trust);
        }
        if let Ok(state) = core.account_state(&id).await {
            let account = GatewayAccount {
                account_id: state.account_id,
                account_secret: state
                    .account_secret
                    .as_ref()
                    .map(|s| s.expose().to_string()),
                domain_separator: state.domain_separator,
            };
            out.accounts.insert(id, account);
        }
    }
    Ok(out)
}

impl ConfigStore {
    pub fn new(app_core: Option<Arc<AppCore>>) -> Self {
        #[cfg_attr(target_family = "wasm", allow(unused_mut))]
        let mut store = Self {
            state: app_core.as_ref().map(|core| core.config_state()),
            app_core,
            projection: Projection::default(),
            engine_errors: HashMap::new(),
            error: None,
            refresh_task: None,
            writes: WriteQueue::default(),
        };
        #[cfg(not(target_family = "wasm"))]
        if let Some(core) = store.app_core.clone() {
            let read = core.runtime().block_on(read_projection(core.clone()));
            store.land_projection(read);
        }
        store
    }

    /// A stub store for tests, with no backend and the given fixture state.
    pub fn stub(state: Option<ConfigState>) -> Self {
        Self {
            app_core: None,
            state,
            projection: Projection::default(),
            engine_errors: HashMap::new(),
            error: None,
            refresh_task: None,
            writes: WriteQueue::default(),
        }
    }

    /// The resolved default inference model — the seeded default
    /// (`config::DEFAULT_MODEL`) on a stub or before it is known.
    pub fn default_model(&self) -> String {
        self.projection
            .default_model
            .clone()
            .unwrap_or_else(|| eidola_app_core::config::DEFAULT_MODEL.to_string())
    }

    /// The current config snapshot, if known.
    pub fn state(&self) -> Option<&ConfigState> {
        self.state.as_ref()
    }

    /// `backend`'s resolved connection + trust bundle, if known.
    pub fn eidola_trust(&self, backend: &str) -> Option<&EidolaTrust> {
        self.projection.trusts.get(backend)
    }

    /// Direct engine `backend`'s bundle, if known.
    pub fn engine_trust(&self, backend: &str) -> Option<&EngineTrust> {
        self.projection.engine_trusts.get(backend)
    }

    /// Test-only: install a fixture bundle for one direct engine.
    #[doc(hidden)]
    pub fn set_engine_trust_for_test(&mut self, backend: &str, trust: Option<EngineTrust>) {
        match trust {
            Some(t) => self.projection.engine_trusts.insert(backend.to_string(), t),
            None => self.projection.engine_trusts.remove(backend),
        };
    }

    /// The refusal standing under one control of an engine's detail.
    pub fn engine_error(&self, backend: &str, control: TrustControl) -> Option<&EngineWriteError> {
        self.engine_errors.get(&(backend.to_string(), control))
    }

    /// Acknowledge one engine control's refusal.
    pub fn clear_engine_error(
        &mut self,
        backend: &str,
        control: TrustControl,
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
        control: TrustControl,
        error: EngineWriteError,
    ) {
        self.engine_errors
            .insert((backend.to_string(), control), error);
    }

    /// `backend`'s linked account as last read. The seeded gateway's answers
    /// from the config snapshot on a stub, which has no core to ask.
    pub fn account(&self, backend: &str) -> GatewayAccount {
        if let Some(account) = self.projection.accounts.get(backend) {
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
            Some(t) => self.projection.trusts.insert(backend.to_string(), t),
            None => self.projection.trusts.remove(backend),
        };
    }

    /// Test-only: install a fixture account for one gateway.
    #[doc(hidden)]
    pub fn set_gateway_account_for_test(&mut self, backend: &str, account: GatewayAccount) {
        self.projection
            .accounts
            .insert(backend.to_string(), account);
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

    /// Read everything again: on `Change::Config`, `Change::Backends` and
    /// `Change::Templates`, and by a view after an operation elsewhere changed
    /// an account. The config snapshot is current on return; the projection is
    /// once the task lands. Not read while a trust write is in flight, since
    /// the last of them issues the read (see [`super::write_queue`]).
    pub fn refresh(&mut self, cx: &mut Context<Self>) {
        let Some(core) = self.app_core.clone() else {
            return;
        };
        self.state = Some(core.config_state());
        cx.notify();
        if !self.writes.is_empty() {
            return;
        }
        self.refresh_task = Some(cx.spawn(async move |this, cx| {
            let read = bridge(core, read_projection).await;
            let _ = this.update(cx, |this, cx| {
                this.refresh_task = None;
                this.land_projection(read);
                cx.notify();
            });
        }));
    }

    /// A failed read keeps what was last read, and says so. One that answers
    /// leaves `error` alone: what stands there may be a refused write's.
    fn land_projection(&mut self, read: Result<Projection, AppError>) {
        match read {
            Ok(projection) => {
                self.engine_errors
                    .retain(|(id, _), _| projection.engine_trusts.contains_key(id));
                self.projection = projection;
            }
            Err(error) => self.error = Some(error),
        }
    }

    /// Whether a trust write is still in flight.
    pub fn writing(&self) -> bool {
        !self.writes.is_empty()
    }

    /// Whether what this store shows is what the database holds: no trust write
    /// is in flight, nor the read that follows one.
    pub fn settled(&self) -> bool {
        self.writes.is_empty() && self.refresh_task.is_none()
    }

    /// Set an app-wide setting.
    fn write_config(
        &mut self,
        cx: &mut Context<Self>,
        write: impl FnOnce(&AppCore) -> Result<(), AppError>,
    ) {
        let Some(core) = self.app_core.clone() else {
            return;
        };
        self.error = write(&core).err();
        self.refresh(cx);
    }

    /// Write one Eidola gateway's row. The answer is whether it was accepted;
    /// a refusal stands in [`Self::error`]. A stub accepts everything.
    fn write_gateway<T, Fut>(
        &mut self,
        backend: &str,
        control: TrustControl,
        cx: &mut Context<Self>,
        write: impl FnOnce(Arc<AppCore>, String) -> Fut + MaybeSend + 'static,
    ) -> oneshot::Receiver<bool>
    where
        T: MaybeSend + 'static,
        Fut: Future<Output = Result<T, AppError>> + MaybeSend + 'static,
    {
        self.error = None;
        self.write_row(backend, control, cx, write, |this, error| {
            this.error = Some(error)
        })
    }

    /// Write one direct engine's row. A refusal stands under `control`.
    fn write_engine<T, Fut>(
        &mut self,
        backend: &str,
        control: TrustControl,
        cx: &mut Context<Self>,
        write: impl FnOnce(Arc<AppCore>, String) -> Fut + MaybeSend + 'static,
    ) -> oneshot::Receiver<bool>
    where
        T: MaybeSend + 'static,
        Fut: Future<Output = Result<T, AppError>> + MaybeSend + 'static,
    {
        let key = (backend.to_string(), control);
        self.engine_errors.remove(&key);
        self.write_row(backend, control, cx, write, move |this, error| {
            this.engine_errors
                .insert(key, EngineWriteError::Refused(error));
        })
    }

    /// Write one control of one backend's row. `refused` hears a refusal no
    /// later write on the control has superseded.
    fn write_row<T, Fut>(
        &mut self,
        backend: &str,
        control: TrustControl,
        cx: &mut Context<Self>,
        write: impl FnOnce(Arc<AppCore>, String) -> Fut + MaybeSend + 'static,
        refused: impl FnOnce(&mut Self, AppError) + 'static,
    ) -> oneshot::Receiver<bool>
    where
        T: MaybeSend + 'static,
        Fut: Future<Output = Result<T, AppError>> + MaybeSend + 'static,
    {
        let (answer, answered) = oneshot::channel();
        cx.notify();
        let Some(core) = self.app_core.clone() else {
            let _ = answer.send(true);
            return answered;
        };
        self.refresh_task = None;
        let backend = backend.to_string();
        self.writes.push(
            (backend.clone(), control),
            |this| &mut this.writes,
            cx,
            bridge(core, move |core| write(core, backend)),
            move |this, landing, result, cx| {
                let _ = answer.send(result.is_ok());
                if let Err(error) = result
                    && landing == Landing::Current
                {
                    refused(this, error);
                }
                if this.writes.is_empty() {
                    this.refresh(cx);
                }
                cx.notify();
            },
        );
        answered
    }

    pub fn set_base_url(
        &mut self,
        backend: &str,
        url: String,
        cx: &mut Context<Self>,
    ) -> oneshot::Receiver<bool> {
        self.write_gateway(backend, TrustControl::Address, cx, |c, b| async move {
            c.set_base_url(&b, url).await
        })
    }

    pub fn clear_base_url_override(
        &mut self,
        backend: &str,
        cx: &mut Context<Self>,
    ) -> oneshot::Receiver<bool> {
        self.write_gateway(backend, TrustControl::Address, cx, |c, b| async move {
            c.clear_base_url_override(&b).await
        })
    }

    /// Revert the trusted-measurements override back to the built-in pin.
    pub fn revert_trusted_measurements(
        &mut self,
        backend: &str,
        cx: &mut Context<Self>,
    ) -> oneshot::Receiver<bool> {
        self.write_gateway(backend, TrustControl::Pins, cx, |c, b| async move {
            c.clear_trusted_measurements(&b).await
        })
    }

    /// Add a trusted enclave measurement to the gateway's override list.
    /// `spec` is the CLI's `<measurement>:<host_data>:<guest_policy>`; one that
    /// does not parse is refused.
    pub fn trust_measurement(
        &mut self,
        backend: &str,
        spec: String,
        cx: &mut Context<Self>,
    ) -> oneshot::Receiver<bool> {
        self.write_gateway(backend, TrustControl::Pins, cx, |c, b| async move {
            c.trust_measurement_spec(&b, spec.trim().to_string()).await
        })
    }

    /// Remove a trusted measurement (by its `<measurement>:<host_data>` key)
    /// from the gateway's override list. Clearing the last one reverts to the
    /// pin.
    pub fn untrust_measurement(
        &mut self,
        backend: &str,
        key: String,
        cx: &mut Context<Self>,
    ) -> oneshot::Receiver<bool> {
        self.write_gateway(backend, TrustControl::Pins, cx, |c, b| async move {
            c.untrust_measurement(&b, key).await
        })
    }

    /// Set (`Some`) or clear (`None`) one of a gateway's hardware-CA overrides.
    /// app-core validates the PEM.
    pub fn set_gateway_ca(
        &mut self,
        backend: &str,
        kind: CaKind,
        pem: Option<String>,
        cx: &mut Context<Self>,
    ) -> oneshot::Receiver<bool> {
        self.write_gateway(backend, kind.into(), cx, move |c, b| {
            set_ca(c, b, kind, pem)
        })
    }

    /// Set a direct engine's token. A token outside the shape an engine boots
    /// with is refused here, before anything is written.
    pub fn set_engine_token(
        &mut self,
        backend: &str,
        token: String,
        cx: &mut Context<Self>,
    ) -> oneshot::Receiver<bool> {
        if eidola_app_core::backends::EngineToken::new(token.clone()).is_err() {
            self.engine_errors.insert(
                (backend.to_string(), TrustControl::Token),
                EngineWriteError::TokenShape,
            );
            cx.notify();
            let (answer, answered) = oneshot::channel();
            let _ = answer.send(false);
            return answered;
        }
        self.write_engine(backend, TrustControl::Token, cx, |c, b| async move {
            c.set_engine_token(&b, token).await
        })
    }

    /// Forget a direct engine's token.
    pub fn clear_engine_token(
        &mut self,
        backend: &str,
        cx: &mut Context<Self>,
    ) -> oneshot::Receiver<bool> {
        self.write_engine(backend, TrustControl::Token, cx, |c, b| async move {
            c.clear_engine_token(&b).await
        })
    }

    /// Point a direct engine at another address.
    pub fn set_engine_address(
        &mut self,
        backend: &str,
        url: String,
        cx: &mut Context<Self>,
    ) -> oneshot::Receiver<bool> {
        self.write_engine(backend, TrustControl::Address, cx, |c, b| async move {
            c.set_base_url(&b, url).await
        })
    }

    /// Trust a whole pin (its JSON) for a direct engine, which then replaces
    /// this build's engine pins.
    pub fn trust_engine_pin(
        &mut self,
        backend: &str,
        pin_json: String,
        cx: &mut Context<Self>,
    ) -> oneshot::Receiver<bool> {
        self.write_engine(backend, TrustControl::Pins, cx, |c, b| async move {
            c.trust_engine_pin(&b, pin_json).await
        })
    }

    /// Stop trusting one of a direct engine's own pins (by launch identity).
    pub fn untrust_engine_pin(
        &mut self,
        backend: &str,
        key: String,
        cx: &mut Context<Self>,
    ) -> oneshot::Receiver<bool> {
        self.write_engine(backend, TrustControl::Pins, cx, |c, b| async move {
            c.untrust_measurement(&b, key).await
        })
    }

    /// Put a direct engine back on this build's engine pins.
    pub fn revert_engine_pins(
        &mut self,
        backend: &str,
        cx: &mut Context<Self>,
    ) -> oneshot::Receiver<bool> {
        self.write_engine(backend, TrustControl::Pins, cx, |c, b| async move {
            c.clear_trusted_measurements(&b).await
        })
    }

    /// Set (`Some`) or clear (`None`) one of a direct engine's hardware-CA
    /// overrides.
    pub fn set_engine_ca(
        &mut self,
        backend: &str,
        kind: CaKind,
        pem: Option<String>,
        cx: &mut Context<Self>,
    ) -> oneshot::Receiver<bool> {
        self.write_engine(backend, kind.into(), cx, move |c, b| {
            set_ca(c, b, kind, pem)
        })
    }

    /// The language the app is in: a shipped locale's tag, or `None` to follow
    /// the system. The locale reacts via its config observation
    /// (`i18n::wire_config`), not from here.
    pub fn set_language(&mut self, tag: Option<&str>, cx: &mut Context<Self>) {
        let tag = tag.map(str::to_string);
        self.write_config(cx, |c| c.set_language(tag));
    }

    /// Circadian day/night axis (`appearance`). The theme reacts via its
    /// config observation (`theme::wire_config`), not from here.
    pub fn set_appearance(
        &mut self,
        appearance: eidola_app_core::config::AppearanceSetting,
        cx: &mut Context<Self>,
    ) {
        self.write_config(cx, |c| c.set_appearance(appearance));
    }

    /// Circadian time-of-day axis (`time_of_day_tint`).
    pub fn set_time_of_day_tint(
        &mut self,
        tint: eidola_app_core::config::TimeOfDayTint,
        cx: &mut Context<Self>,
    ) {
        self.write_config(cx, |c| c.set_time_of_day_tint(tint));
    }

    /// Circadian fixed light character (`light_character`, used while the
    /// time-of-day axis is off).
    pub fn set_light_character(
        &mut self,
        character: eidola_app_core::config::LightCharacter,
        cx: &mut Context<Self>,
    ) {
        self.write_config(cx, |c| c.set_light_character(character));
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
        self.write_config(cx, |c| c.set_font_scale(scale));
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
        self.write_config(cx, |c| c.set_default_template(template_id));
    }

    /// The current default template id (from the config snapshot).
    pub fn default_template(&self) -> Option<String> {
        self.state.as_ref().map(|s| s.default_template.clone())
    }
}

async fn set_ca(
    core: Arc<AppCore>,
    backend: String,
    kind: CaKind,
    pem: Option<String>,
) -> Result<(), AppError> {
    match (kind, pem) {
        (CaKind::Root, Some(pem)) => core.set_hardware_root_ca(&backend, pem).await,
        (CaKind::Root, None) => core.clear_hardware_root_ca(&backend).await,
        (CaKind::Intermediate, Some(pem)) => core.set_hardware_intermediate_ca(&backend, pem).await,
        (CaKind::Intermediate, None) => core.clear_hardware_intermediate_ca(&backend).await,
    }
}
