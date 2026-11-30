//! A direct engine's detail: the reader's own Eidola inference node, reached
//! straight from this app with its token. The header (enable, disable,
//! remove), the danger band while any of its trust is overridden, its Network
//! row, then one row per setting, each both display and editor — its address,
//! its token (whether one is set, never the token), the model it serves (asked
//! only when the reader presses Check), the measurements it is checked against
//! with the weights each is bound to, and the two hardware CAs, which are the
//! gateway detail's own rows.
//!
//! **Nothing here contacts the engine but Check.** Opening the detail reads
//! only this profile's own rows; the model row shows what the last check
//! found, kept by `ModelsStore`, and a check is a request the reader made.

use eidola_app_core::error::AppError;
use eidola_app_core::{
    BackendInfo, EnginePinInfo, EngineRefusal, EngineTrust, MeasurementPlatform,
};
use gpui::{
    App, Context, InteractiveElement, IntoElement, ParentElement, SharedString,
    StatefulInteractiveElement, Styled, Window, div, prelude::FluentBuilder, px,
};
use gpui_component::{
    ActiveTheme, RoleOverride, Sizable,
    button::{Button, ButtonVariants},
    h_flex,
    input::{Input, InputContentType, Textarea},
    v_flex,
};

use super::eidola::{measurement_summary, trust_warning_band};
use super::{BackendsSettingsView, CaKind, copy_verb, quiet_verb, short_hash, trust_row};
use crate::i18n::msg;
use crate::loadable::Loadable;
use crate::network_copy::{self, Voice};
use crate::probe::Probe as _;
use crate::stores::config::{EngineControl, EngineWriteError};

/// The focus key of the address row's value column.
const URL_ROW_KEY: &str = "engine-url-row";
/// The focus key of the token row's value column.
const TOKEN_ROW_KEY: &str = "engine-token-row";
/// The focus key of the model row's value column.
const MODEL_ROW_KEY: &str = "engine-model-row";
/// The focus key of the measurements row's value column.
const PINS_ROW_KEY: &str = "engine-pins-row";

/// The focus key of one engine refusal band.
fn band_key(control: EngineControl) -> String {
    format!("engine-error:{control:?}")
}

/// How a measurement line presents.
#[derive(Clone, Copy)]
enum PinRole {
    /// One of the pins the engine is checked against, at this index. `own`
    /// when it is one of the reader's (an override), which can be untrusted.
    Trusted { index: usize, own: bool },
    /// One of this build's pins that the reader's own replaced, at this index
    /// among them: auditable, and trusted again with one verb.
    BuildNotTrusted(usize),
}

impl BackendsSettingsView {
    /// The open backend, when it is a direct engine.
    pub(super) fn open_engine_id(&self, cx: &App) -> Option<String> {
        let id = self.open_backend_id()?;
        self.backends
            .read(cx)
            .get(id)
            .filter(|b| crate::stores::models::is_engine(b))
            .map(|b| b.id.clone())
    }

    // -- The address -----------------------------------------------------------

    /// Reveal the address editor, seeded with the address in use, and focus it.
    pub fn begin_edit_engine_url(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let Some(id) = self.open_engine_id(cx) else {
            return;
        };
        let current = self
            .config
            .read(cx)
            .engine_trust(&id)
            .map(|t| t.base_url.clone())
            .unwrap_or_default();
        self.base_url_state.update(cx, |s, cx| {
            s.set_value(&current, window, cx);
            s.focus(window, cx);
        });
        self.editing_base_url = true;
        cx.notify();
    }

    /// Save the edited address. Nothing typed, or the address already in use,
    /// writes nothing; a refused address keeps the editor with the refusal
    /// beneath it. Answers whether the editor closed.
    pub fn save_engine_url(&mut self, cx: &mut Context<Self>) -> bool {
        let Some(id) = self.open_engine_id(cx) else {
            return false;
        };
        let value = self.base_url_state.read(cx).value().trim().to_string();
        if value.is_empty() {
            return false;
        }
        let current = self
            .config
            .read(cx)
            .engine_trust(&id)
            .map(|t| t.base_url.clone());
        if current.as_deref() == Some(value.as_str())
            || self
                .config
                .update(cx, |c, cx| c.set_engine_address(&id, value, cx))
        {
            self.editing_base_url = false;
        }
        cx.notify();
        !self.editing_base_url
    }

    // -- The token -------------------------------------------------------------

    /// Whether the token row is showing its field (test accessor).
    pub fn editing_token(&self) -> bool {
        self.editing_token
    }

    /// Test seam: the token field.
    #[doc(hidden)]
    pub fn token_input_for_test(&self) -> gpui::Entity<gpui_component::input::InputState> {
        self.token_state.clone()
    }

    /// Reveal the token field, empty, and focus it.
    pub fn begin_edit_token(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        self.token_state.update(cx, |s, cx| {
            s.set_value("", window, cx);
            s.focus(window, cx);
        });
        self.editing_token = true;
        cx.notify();
    }

    /// Hide the token field, emptying it.
    pub fn cancel_edit_token(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        self.token_state
            .update(cx, |s, cx| s.set_value("", window, cx));
        self.editing_token = false;
        cx.notify();
    }

    /// Hand the typed token to the engine's row. **The field is emptied
    /// whatever the answer**, so the token stands nowhere in this window once
    /// it was submitted; a refusal keeps the field open (empty) with the
    /// refusal beneath it. Answers whether the field closed.
    pub fn save_engine_token(&mut self, window: &mut Window, cx: &mut Context<Self>) -> bool {
        let Some(id) = self.open_engine_id(cx) else {
            return false;
        };
        let token = self.token_state.read(cx).value().trim().to_string();
        if token.is_empty() {
            return false;
        }
        self.token_state
            .update(cx, |s, cx| s.set_value("", window, cx));
        if self
            .config
            .update(cx, |c, cx| c.set_engine_token(&id, token, cx))
        {
            self.editing_token = false;
        }
        cx.notify();
        !self.editing_token
    }

    /// Forget the engine's token.
    pub fn clear_engine_token(&mut self, cx: &mut Context<Self>) {
        if let Some(id) = self.open_engine_id(cx) {
            self.config
                .update(cx, |c, cx| c.clear_engine_token(&id, cx));
        }
        cx.notify();
    }

    // -- The model ---------------------------------------------------------------

    /// **Ask the engine which model it serves** — the Check verb, the one
    /// request this detail makes.
    pub fn check_engine(&mut self, cx: &mut Context<Self>) {
        if let Some(id) = self.open_engine_id(cx) {
            self.models.update(cx, |m, cx| m.discover_engine(id, cx));
        }
        cx.notify();
    }

    // -- The measurements --------------------------------------------------------

    /// Whether the measurements row is showing its pin field (test accessor).
    pub fn adding_pin(&self) -> bool {
        self.adding_pin
    }

    /// Test seam: the pin field.
    #[doc(hidden)]
    pub fn pin_input_for_test(&self) -> gpui::Entity<gpui_component::input::TextareaState> {
        self.pin_state.clone()
    }

    /// Reveal the pin field and focus it.
    pub fn begin_add_pin(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        self.adding_pin = true;
        self.pin_state.update(cx, |s, cx| s.focus(window, cx));
        cx.notify();
    }

    /// Hide the pin field without trusting anything.
    pub fn cancel_add_pin(&mut self, cx: &mut Context<Self>) {
        self.adding_pin = false;
        cx.notify();
    }

    /// Trust the pasted pin. A refused one keeps the field, and what was
    /// pasted, with the parser's words beneath it. Answers whether the field
    /// closed.
    pub fn submit_engine_pin(&mut self, window: &mut Window, cx: &mut Context<Self>) -> bool {
        let Some(id) = self.open_engine_id(cx) else {
            return false;
        };
        let json = self.pin_state.read(cx).value().trim().to_string();
        if json.is_empty() {
            return false;
        }
        if self
            .config
            .update(cx, |c, cx| c.trust_engine_pin(&id, json, cx))
        {
            self.pin_state
                .update(cx, |s, cx| s.set_value("", window, cx));
            self.adding_pin = false;
        }
        cx.notify();
        !self.adding_pin
    }

    /// Stop trusting one of the reader's own pins (by launch identity).
    pub fn untrust_engine_pin(&mut self, key: String, cx: &mut Context<Self>) {
        if let Some(id) = self.open_engine_id(cx) {
            self.config
                .update(cx, |c, cx| c.untrust_engine_pin(&id, key, cx));
        }
        cx.notify();
    }

    /// Trust one of this build's pins again, beside the reader's own.
    pub fn trust_build_pin(&mut self, pin_json: String, cx: &mut Context<Self>) {
        if let Some(id) = self.open_engine_id(cx) {
            self.config
                .update(cx, |c, cx| c.trust_engine_pin(&id, pin_json, cx));
        }
        cx.notify();
    }

    /// Put the engine back on this build's pins.
    pub fn revert_engine_pins(&mut self, cx: &mut Context<Self>) {
        if let Some(id) = self.open_engine_id(cx) {
            self.config
                .update(cx, |c, cx| c.revert_engine_pins(&id, cx));
        }
        cx.notify();
    }

    /// Acknowledge one engine control's refusal; its × hands the keyboard back
    /// when the band held it.
    pub fn dismiss_engine_error(
        &mut self,
        control: EngineControl,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        let held = self
            .row_focus(&band_key(control), cx)
            .contains_focused(window, cx);
        if let Some(id) = self.open_engine_id(cx) {
            self.config
                .update(cx, |c, cx| c.clear_engine_error(&id, control, cx));
        }
        self.hand_back_focus(held, window, cx);
        cx.notify();
    }

    /// Test seam: the handle a row's value column tracks, once painted —
    /// `"url"`, `"token"`, `"model"` or `"pins"`.
    #[doc(hidden)]
    pub fn engine_row_focus_for_test(&self, row: &str) -> Option<gpui::FocusHandle> {
        let key = match row {
            "url" => URL_ROW_KEY,
            "token" => TOKEN_ROW_KEY,
            "model" => MODEL_ROW_KEY,
            "pins" => PINS_ROW_KEY,
            _ => return None,
        };
        self.row_focus.borrow().get(key).cloned()
    }

    // -- Rendering ---------------------------------------------------------------

    /// The direct engine detail.
    pub(super) fn engine_detail(
        &self,
        backend: &BackendInfo,
        cx: &Context<Self>,
    ) -> Vec<gpui::AnyElement> {
        let theme = cx.theme();
        let mut out = vec![self.backend_header(
            backend,
            msg::engines_subtitle(cx, backend.id.clone()),
            true,
            cx,
        )];
        if !backend.enabled {
            out.push(
                div()
                    .text_sm()
                    .text_color(theme.muted_foreground)
                    .child(msg::engines_disabled(cx))
                    .into_any_element(),
            );
            return out;
        }
        let Some(trust) = self.config.read(cx).engine_trust(&backend.id).cloned() else {
            out.push(
                div()
                    .text_sm()
                    .text_color(theme.muted_foreground)
                    .child(msg::engines_loading(cx))
                    .into_any_element(),
            );
            return out;
        };
        let overridden = overridden(&trust, cx);
        if !overridden.is_empty() {
            out.push(
                trust_warning_band(
                    "settings/backends/engine/trust-warning",
                    &overridden,
                    true,
                    cx,
                )
                .into_any_element(),
            );
        }
        out.push(self.transport_row(backend, cx));
        out.push(self.engine_url_row(backend, &trust, cx));
        out.push(self.engine_token_row(backend, &trust, cx));
        out.push(self.engine_model_row(backend, cx));
        out.push(self.engine_pins_row(backend, &trust, cx));
        for (kind, label, slug, pem, control) in [
            (
                CaKind::Root,
                msg::backends_eidola_root_ca(cx),
                "root",
                trust.hardware_root_ca_pem.as_deref(),
                EngineControl::RootCa,
            ),
            (
                CaKind::Intermediate,
                msg::backends_eidola_intermediate_ca(cx),
                "intermediate",
                trust.hardware_intermediate_ca_pem.as_deref(),
                EngineControl::IntermediateCa,
            ),
        ] {
            out.push(self.ca_row(
                kind,
                label.clone(),
                slug,
                pem,
                "settings/backends/engine",
                cx,
            ));
            // Beneath the row's value, where the row's own refusals stand.
            if let Some(band) = self.engine_band(backend, control, &format!("ca/{slug}"), label, cx)
            {
                out.push(div().w_full().pl(px(160.)).child(band).into_any_element());
            }
        }
        out
    }

    /// A refusal standing under one of the detail's controls, with its ×.
    fn engine_band(
        &self,
        backend: &BackendInfo,
        control: EngineControl,
        slug: &str,
        subject: SharedString,
        cx: &Context<Self>,
    ) -> Option<gpui::AnyElement> {
        let error = self.config.read(cx).engine_error(&backend.id, control)?;
        let message = write_refusal_text(error, control, cx);
        Some(self.refusal_band(
            &format!("settings/backends/engine/{slug}/error"),
            &band_key(control),
            subject,
            message,
            move |this, window, cx| this.dismiss_engine_error(control, window, cx),
            cx,
        ))
    }

    /// The address: the one in use, and Change… swapping in the editor.
    fn engine_url_row(
        &self,
        backend: &BackendInfo,
        trust: &EngineTrust,
        cx: &Context<Self>,
    ) -> gpui::AnyElement {
        let theme = cx.theme();
        let label = msg::engines_url(cx);
        let mut value = v_flex()
            .track_focus(&self.row_focus(URL_ROW_KEY, cx))
            .flex_1()
            .gap_1();
        if self.editing_base_url {
            value = value
                .child(
                    div()
                        .id("engine-url-input-wrap")
                        .probe_bounds(
                            "settings/backends/engine/url/input",
                            gpui::Role::TextInput,
                            label.clone(),
                        )
                        .w_full()
                        .flex()
                        .child(
                            Input::new(&self.base_url_state)
                                .aria_label(label.clone())
                                .py(crate::theme::INPUT_PY)
                                .flex_1(),
                        ),
                )
                .child(self.save_cancel(
                    "engine-url",
                    "settings/backends/engine/url",
                    msg::backends_save(cx),
                    msg::backends_cancel(cx),
                    URL_ROW_KEY,
                    |this, _, cx| this.save_engine_url(cx),
                    |this, _, cx| {
                        this.cancel_edit_base_url(cx);
                        true
                    },
                    cx,
                ));
        } else {
            let status = msg::engines_url_status(cx);
            value = value
                .child(
                    div()
                        .text_sm()
                        .font_family("Menlo")
                        .child(SharedString::from(trust.base_url.clone())),
                )
                .child(
                    div()
                        .id("engine-url-status")
                        .probe_value(
                            "settings/backends/engine/url/status",
                            gpui::Role::Label,
                            msg::backends_eidola_row_status(
                                cx,
                                label.to_string(),
                                status.to_string(),
                            ),
                            trust.base_url.clone(),
                        )
                        .text_xs()
                        .text_color(theme.muted_foreground)
                        .child(status),
                )
                .child(
                    h_flex().gap_3().text_xs().child(
                        quiet_verb("engine-url-change", msg::backends_eidola_change(cx), cx)
                            .text_xs()
                            .probe(
                                "settings/backends/engine/url/change",
                                gpui::Role::Button,
                                msg::engines_url_change_name(cx),
                            )
                            .on_click(cx.listener(|this, _, window, cx| {
                                this.begin_edit_engine_url(window, cx)
                            })),
                    ),
                );
        }
        if let Some(band) =
            self.engine_band(backend, EngineControl::Address, "url", label.clone(), cx)
        {
            value = value.child(band);
        }
        trust_row(label, cx, value).into_any_element()
    }

    /// The token: whether one is set — never the token — and the verbs that
    /// set, replace or forget it.
    fn engine_token_row(
        &self,
        backend: &BackendInfo,
        trust: &EngineTrust,
        cx: &Context<Self>,
    ) -> gpui::AnyElement {
        let theme = cx.theme();
        let label = msg::engines_token(cx);
        let status = if trust.has_token {
            msg::engines_token_set(cx)
        } else {
            msg::engines_token_unset(cx)
        };
        let mut value = v_flex()
            .track_focus(&self.row_focus(TOKEN_ROW_KEY, cx))
            .flex_1()
            .gap_1()
            .child(
                div()
                    .id("engine-token-status")
                    .probe(
                        "settings/backends/engine/token/status",
                        gpui::Role::Label,
                        msg::backends_eidola_row_status(cx, label.to_string(), status.to_string()),
                    )
                    .text_sm()
                    .text_color(if trust.has_token {
                        theme.muted_foreground
                    } else {
                        theme.warning
                    })
                    .child(status),
            );
        if self.editing_token {
            let field = msg::engines_token_field(cx);
            value = value
                .child(
                    div()
                        .id("engine-token-input-wrap")
                        .probe_bounds(
                            "settings/backends/engine/token/input",
                            gpui::Role::TextInput,
                            field.clone(),
                        )
                        .w_full()
                        .flex()
                        .child(
                            Input::new(&self.token_state)
                                .aria_label(field)
                                // A password field to assistive technology
                                // too: a masked input with no content type
                                // still hands its text over as the node's
                                // value.
                                .content_type(InputContentType::Password)
                                .py(crate::theme::INPUT_PY)
                                .flex_1(),
                        ),
                )
                .child(self.save_cancel(
                    "engine-token",
                    "settings/backends/engine/token",
                    msg::engines_token_save_name(cx),
                    msg::engines_token_cancel_name(cx),
                    TOKEN_ROW_KEY,
                    |this, window, cx| this.save_engine_token(window, cx),
                    |this, window, cx| {
                        this.cancel_edit_token(window, cx);
                        true
                    },
                    cx,
                ));
        } else {
            let (verb, name) = if trust.has_token {
                (
                    msg::engines_token_replace(cx),
                    msg::engines_token_replace_name(cx),
                )
            } else {
                (
                    msg::engines_token_set_verb(cx),
                    msg::engines_token_set_name(cx),
                )
            };
            let mut verbs = h_flex().gap_3().text_xs().child(
                quiet_verb("engine-token-set", verb, cx)
                    .text_xs()
                    .probe(
                        "settings/backends/engine/token/set",
                        gpui::Role::Button,
                        name,
                    )
                    .on_click(cx.listener(|this, _, window, cx| this.begin_edit_token(window, cx))),
            );
            if trust.has_token {
                verbs = verbs.child(
                    quiet_verb("engine-token-clear", msg::engines_token_clear(cx), cx)
                        .text_xs()
                        .probe(
                            "settings/backends/engine/token/clear",
                            gpui::Role::Button,
                            msg::engines_token_clear_name(cx),
                        )
                        .on_click(cx.listener(|this, _, window, cx| {
                            this.press_unmounting(TOKEN_ROW_KEY, window, cx, |this, _, cx| {
                                this.clear_engine_token(cx);
                                true
                            })
                        })),
                );
            }
            value = value.child(verbs);
        }
        if let Some(band) =
            self.engine_band(backend, EngineControl::Token, "token", label.clone(), cx)
        {
            value = value.child(band);
        }
        trust_row(label, cx, value).into_any_element()
    }

    /// The model the engine serves, as the last check found it, and Check.
    fn engine_model_row(&self, backend: &BackendInfo, cx: &Context<Self>) -> gpui::AnyElement {
        let theme = cx.theme();
        let label = msg::engines_model(cx);
        let models = self.models.read(cx);
        let checking = models.engine_checking(&backend.id);
        let cell = models.catalog(&backend.id).clone();
        let mut value = v_flex()
            .track_focus(&self.row_focus(MODEL_ROW_KEY, cx))
            .flex_1()
            .gap_1();
        let status_node = |text: SharedString, value_text: Option<String>, color| {
            let name = msg::backends_eidola_row_status(cx, label.to_string(), text.to_string());
            let node = div().id("engine-model-status");
            let node = match value_text {
                Some(v) => node.probe_value(
                    "settings/backends/engine/model/status",
                    gpui::Role::Label,
                    name,
                    v,
                ),
                None => node.probe(
                    "settings/backends/engine/model/status",
                    gpui::Role::Label,
                    name,
                ),
            };
            node.text_sm().text_color(color).child(text)
        };
        let found = cell.value().and_then(|m| m.first()).cloned();
        if checking {
            value = value.child(status_node(
                msg::engines_model_checking(cx),
                None,
                theme.muted_foreground,
            ));
        } else if let Some(model) = &found {
            let (name, hash) = model_found(model);
            value = value.child(status_node(
                msg::engines_model_found(cx, name, hash),
                model.sha256.clone(),
                theme.foreground,
            ));
        } else if !matches!(cell, Loadable::Failed { .. }) {
            value = value.child(status_node(
                msg::engines_model_unchecked(cx),
                None,
                theme.muted_foreground,
            ));
        }
        let error = match &cell {
            Loadable::Failed { error, .. } if !checking => Some(error.clone()),
            _ => None,
        };
        if let Some(error) = &error {
            let message = check_refusal_text(error, cx);
            value = value.child(
                div()
                    .id("engine-model-error")
                    .probe(
                        "settings/backends/engine/model/error",
                        gpui::Role::Alert,
                        msg::backends_error_about(cx, label.to_string(), message.to_string()),
                    )
                    .w_full()
                    .child(super::error_banner(&message, cx)),
            );
        }
        if !checking {
            let verb = match (&error, &found) {
                (Some(e), _) if check_is_retryable(e) => msg::engines_model_try_again(cx),
                (None, None) if matches!(cell, Loadable::NotLoaded) => msg::engines_model_check(cx),
                _ => msg::engines_model_check_again(cx),
            };
            value = value.child(
                h_flex().gap_3().text_xs().child(
                    quiet_verb("engine-model-check", verb.clone(), cx)
                        .text_xs()
                        // The value is the verb as painted: whether this
                        // press tries again or checks after a change.
                        .probe_value(
                            "settings/backends/engine/model/check",
                            gpui::Role::Button,
                            msg::engines_model_check_name(cx, backend.display_name.clone()),
                            verb,
                        )
                        .on_click(cx.listener(|this, _, window, cx| {
                            this.press_unmounting(MODEL_ROW_KEY, window, cx, |this, _, cx| {
                                this.check_engine(cx);
                                true
                            })
                        })),
                ),
            );
        }
        trust_row(label, cx, value).into_any_element()
    }

    /// The measurements the engine is checked against, each with the weights
    /// it is bound to, and the verbs that change which.
    fn engine_pins_row(
        &self,
        backend: &BackendInfo,
        trust: &EngineTrust,
        cx: &Context<Self>,
    ) -> gpui::AnyElement {
        let theme = cx.theme();
        let label = msg::engines_pins(cx);
        let own = trust.pins_are_override;
        let count = trust.trusted_pins.len() as i64;
        let summary = if own {
            msg::engines_pins_override(cx, count)
        } else {
            msg::engines_pins_build(cx, count)
        };
        let mut value = v_flex()
            .track_focus(&self.row_focus(PINS_ROW_KEY, cx))
            .flex_1()
            .gap_1()
            .child(
                div()
                    .id("engine-pins-status")
                    .probe(
                        "settings/backends/engine/pins/status",
                        gpui::Role::Label,
                        msg::backends_eidola_row_status(cx, label.to_string(), summary.to_string()),
                    )
                    .text_sm()
                    .text_color(if own {
                        theme.danger
                    } else {
                        theme.muted_foreground
                    })
                    .child(summary),
            );
        for (index, pin) in trust.trusted_pins.iter().enumerate() {
            value = value.child(self.pin_line(pin, PinRole::Trusted { index, own }, cx));
        }
        if own {
            let trusted: Vec<String> = trust
                .trusted_pins
                .iter()
                .map(|p| p.measurement.key())
                .collect();
            for (j, pin) in trust
                .compiled_pins
                .iter()
                .filter(|p| !trusted.contains(&p.measurement.key()))
                .enumerate()
            {
                value = value.child(self.pin_line(pin, PinRole::BuildNotTrusted(j), cx));
            }
        }
        let mut verbs = h_flex().gap_3().pt_0p5().text_xs();
        if own {
            verbs = verbs.child(
                quiet_verb("engine-pins-revert", msg::engines_pins_revert(cx), cx)
                    .text_xs()
                    .probe(
                        "settings/backends/engine/pins/revert",
                        gpui::Role::Button,
                        msg::engines_pins_revert_name(cx),
                    )
                    .on_click(cx.listener(|this, _, window, cx| {
                        this.press_unmounting(PINS_ROW_KEY, window, cx, |this, _, cx| {
                            this.revert_engine_pins(cx);
                            true
                        })
                    })),
            );
        }
        if !self.adding_pin {
            verbs = verbs.child(
                quiet_verb("engine-pins-trust-new", msg::engines_pins_trust_new(cx), cx)
                    .text_xs()
                    .probe(
                        "settings/backends/engine/pins/trust-new",
                        gpui::Role::Button,
                        msg::engines_pins_trust_new_name(cx),
                    )
                    .on_click(cx.listener(|this, _, window, cx| this.begin_add_pin(window, cx))),
            );
        }
        value = value.child(verbs);
        if self.adding_pin {
            let field = msg::engines_pins_add_name(cx);
            value = value
                .child(
                    div()
                        .id("engine-pins-add-wrap")
                        .probe_bounds(
                            "settings/backends/engine/pins/add",
                            gpui::Role::TextInput,
                            field.clone(),
                        )
                        .w_full()
                        .flex()
                        .child(Textarea::new(&self.pin_state).aria_label(field).flex_1()),
                )
                .child(
                    div()
                        .text_xs()
                        .text_color(theme.muted_foreground.opacity(0.8))
                        .child(msg::engines_pins_add_hint(cx)),
                )
                .child(self.save_cancel(
                    "engine-pins-add",
                    "settings/backends/engine/pins/add",
                    msg::engines_pins_add_submit_name(cx),
                    msg::engines_pins_add_cancel_name(cx),
                    PINS_ROW_KEY,
                    |this, window, cx| this.submit_engine_pin(window, cx),
                    |this, _, cx| {
                        this.cancel_add_pin(cx);
                        true
                    },
                    cx,
                ));
        }
        if let Some(band) =
            self.engine_band(backend, EngineControl::Pins, "pins", label.clone(), cx)
        {
            value = value.child(band);
        }
        trust_row(label, cx, value).into_any_element()
    }

    /// One measurement: its launch identity, short (the whole pin travels by
    /// Copy), what it is for, and the verbs its place allows.
    fn pin_line(&self, pin: &EnginePinInfo, role: PinRole, cx: &Context<Self>) -> gpui::AnyElement {
        let theme = cx.theme();
        let summary = measurement_summary(&pin.measurement);
        let slug = match role {
            PinRole::Trusted { index, .. } => format!("{index}"),
            PinRole::BuildNotTrusted(j) => format!("build/{j}"),
        };
        let mut verbs = h_flex().gap_3().flex_none().text_xs().child(copy_verb(
            SharedString::from(format!("engine-pin-{slug}-copy")),
            format!("settings/backends/engine/pins/{slug}/copy"),
            msg::engines_pin_copy_name(cx, summary.clone()),
            pin.pin_json.clone(),
            cx,
        ));
        match role {
            PinRole::Trusted { own: true, .. } => {
                let key = pin.measurement.key();
                verbs = verbs.child(
                    quiet_verb(
                        SharedString::from(format!("engine-pin-{slug}-untrust")),
                        msg::backends_eidola_untrust(cx),
                        cx,
                    )
                    .text_xs()
                    .probe(
                        format!("settings/backends/engine/pins/{slug}/untrust"),
                        gpui::Role::Button,
                        msg::engines_pin_untrust_name(cx, summary.clone()),
                    )
                    .aria_value(key.clone())
                    .on_click(cx.listener(move |this, _, window, cx| {
                        let key = key.clone();
                        this.press_unmounting(PINS_ROW_KEY, window, cx, |this, _, cx| {
                            this.untrust_engine_pin(key, cx);
                            true
                        })
                    })),
                );
            }
            PinRole::BuildNotTrusted(_) => {
                let json = pin.pin_json.clone();
                verbs = verbs.child(
                    quiet_verb(
                        SharedString::from(format!("engine-pin-{slug}-trust")),
                        msg::backends_eidola_trust(cx),
                        cx,
                    )
                    .text_xs()
                    .probe(
                        format!("settings/backends/engine/pins/{slug}/trust"),
                        gpui::Role::Button,
                        msg::engines_pin_trust_name(cx, summary.clone()),
                    )
                    .on_click(cx.listener(move |this, _, window, cx| {
                        let json = json.clone();
                        this.press_unmounting(PINS_ROW_KEY, window, cx, |this, _, cx| {
                            this.trust_build_pin(json, cx);
                            true
                        })
                    })),
                );
            }
            PinRole::Trusted { own: false, .. } => {}
        }
        let platform = match pin.measurement.platform {
            MeasurementPlatform::SevSnp => "SEV-SNP",
            MeasurementPlatform::Tdx => "TDX",
        };
        let weights = match &pin.weights_sha256 {
            Some(sha256) => {
                msg::engines_pin_for(cx, weights_name(sha256, false), short_hash(sha256))
            }
            None => msg::engines_pin_any(cx),
        };
        let facts = format!(
            "{platform} · {} · {weights}",
            msg::engines_pin_gpus(cx, pin.expected_gpus.unwrap_or(0) as i64)
        );
        let first = h_flex()
            .w_full()
            .gap_2()
            .items_baseline()
            .child(
                div()
                    .flex_none()
                    .text_xs()
                    .font_family("Menlo")
                    .text_color(theme.muted_foreground)
                    .child(SharedString::from(summary.clone())),
            )
            .child(div().flex_1())
            .child(verbs);
        // That this build's own measurement is not trusted is a state only
        // this tag says; Copy's and Trust's names do not.
        let tag = matches!(role, PinRole::BuildNotTrusted(_)).then(|| {
            let tag = msg::engines_pin_not_trusted(cx);
            div()
                .id(SharedString::from(format!("engine-pin-{slug}-status")))
                .probe(
                    format!("settings/backends/engine/pins/{slug}/status"),
                    gpui::Role::Label,
                    msg::backends_eidola_row_status(cx, summary.clone(), tag.to_string()),
                )
                .flex_none()
                .text_xs()
                .text_color(theme.warning)
                .child(tag)
        });
        v_flex()
            .w_full()
            .child(first)
            .when_some(tag, |col, tag| col.child(tag))
            .child(
                div()
                    .w_full()
                    .min_w_0()
                    .text_xs()
                    .text_color(theme.muted_foreground.opacity(0.8))
                    .child(SharedString::from(facts)),
            )
            .into_any_element()
    }

    /// A Save-and-Cancel pair under an editor, each a hoisted button whose
    /// press asks the row whether it held the keyboard.
    #[allow(clippy::too_many_arguments)]
    fn save_cancel(
        &self,
        id: &'static str,
        probe: &'static str,
        save_name: SharedString,
        cancel_name: SharedString,
        row_key: &'static str,
        save: impl Fn(&mut Self, &mut Window, &mut Context<Self>) -> bool + 'static,
        cancel: impl Fn(&mut Self, &mut Window, &mut Context<Self>) -> bool + 'static,
        cx: &Context<Self>,
    ) -> impl IntoElement {
        let save = std::rc::Rc::new(save);
        let cancel = std::rc::Rc::new(cancel);
        h_flex()
            .gap_2()
            .pt_1()
            .child(
                div()
                    .id(SharedString::from(format!("{id}-save-wrap")))
                    .probe(format!("{probe}/save"), gpui::Role::Button, save_name)
                    .on_click(cx.listener(move |this, _, window, cx| {
                        let save = save.clone();
                        this.press_unmounting(row_key, window, cx, move |this, window, cx| {
                            save(this, window, cx)
                        })
                    }))
                    .child(
                        Button::new(SharedString::from(format!("{id}-save")))
                            .role(RoleOverride::Presentational)
                            .primary()
                            .small()
                            .label(msg::backends_save(cx))
                            .tab_stop(false),
                    ),
            )
            .child(
                div()
                    .id(SharedString::from(format!("{id}-cancel-wrap")))
                    .probe(format!("{probe}/cancel"), gpui::Role::Button, cancel_name)
                    .on_click(cx.listener(move |this, _, window, cx| {
                        let cancel = cancel.clone();
                        this.press_unmounting(row_key, window, cx, move |this, window, cx| {
                            cancel(this, window, cx)
                        })
                    }))
                    .child(
                        Button::new(SharedString::from(format!("{id}-cancel")))
                            .role(RoleOverride::Presentational)
                            .ghost()
                            .small()
                            .label(msg::backends_cancel(cx))
                            .tab_stop(false),
                    ),
            )
    }
}

/// What of an engine's trust is overridden, in the danger band's words. Its
/// address is always its own, so it never counts.
pub(super) fn overridden(trust: &EngineTrust, cx: &App) -> Vec<SharedString> {
    let mut out = Vec::new();
    if trust.pins_are_override {
        out.push(msg::backends_eidola_overridden_measurements(cx));
    }
    if trust.has_hardware_root_ca {
        out.push(msg::backends_eidola_overridden_root_ca(cx));
    }
    if trust.has_hardware_intermediate_ca {
        out.push(msg::backends_eidola_overridden_intermediate_ca(cx));
    }
    out
}

/// A catalog model's name for its weights, with its first tag when asked:
/// "Qwen3.5-2B (qwen3.5-2b)". The hash itself when this build's catalog does
/// not know the weights.
fn weights_name(sha256: &str, with_tag: bool) -> String {
    eidola_app_core::model_catalog::CATALOG
        .iter()
        .find(|row| row.sha256 == sha256)
        .map(|row| match row.tags.first() {
            Some(tag) if with_tag => format!("{} ({tag})", row.name),
            _ => row.name.to_string(),
        })
        .unwrap_or_else(|| short_hash(sha256))
}

/// What the model row says the engine was found serving: its name and the
/// short form of its weights hash.
fn model_found(model: &eidola_app_core::ModelInfo) -> (String, String) {
    match &model.sha256 {
        Some(sha256) => (weights_name(sha256, true), short_hash(sha256)),
        None => (model.id.clone(), String::new()),
    }
}

/// The token a refusal of a check or a turn is worded by, with the hash and
/// the words it carries. `None` for an error no engine sentence covers.
fn refusal_token(error: &AppError) -> Option<(&'static str, String, String)> {
    let none = String::new;
    Some(match error {
        AppError::EngineRefused { refusal, .. } => match refusal {
            EngineRefusal::NoToken => ("no-token", none(), none()),
            EngineRefusal::InfoUnreadable => ("info-unreadable", none(), none()),
            EngineRefusal::UnknownWeights { sha256 } => {
                ("unknown-weights", short_hash(sha256), none())
            }
            EngineRefusal::UnpinnedModelName | EngineRefusal::UnverifiedWeights => {
                ("unverified", none(), none())
            }
            EngineRefusal::UnboundPin { sha256 } => ("unbound-pin", short_hash(sha256), none()),
            EngineRefusal::Misconfigured { status: 401, .. } => ("wrong-token", none(), none()),
            EngineRefusal::Misconfigured {
                status: 412 | 428, ..
            } => ("weights-mismatch", none(), none()),
            EngineRefusal::Misconfigured { .. } => ("no-model", none(), none()),
            EngineRefusal::Overloaded => ("overloaded", none(), none()),
            EngineRefusal::Failed { error_type } => ("failed", none(), error_type.clone()),
            EngineRefusal::Unresponsive => ("unresponsive", none(), none()),
        },
        AppError::BackendDisabled { .. } => ("disabled", none(), none()),
        AppError::Network { message } => ("unreachable", none(), message.clone()),
        AppError::Attestation { message } => ("attestation", none(), message.clone()),
        _ => return None,
    })
}

/// Whether checking again, unchanged, may find a model: the engine was busy,
/// slow or out of reach, or its transport could not carry the request yet.
pub(crate) fn check_is_retryable(error: &AppError) -> bool {
    match error {
        AppError::EngineRefused { refusal, .. } => refusal.is_retryable(),
        AppError::Network { .. } | AppError::Tor { .. } | AppError::Socks { .. } => true,
        _ => false,
    }
}

/// A check's refusal, in the detail's words: a transport's in the network
/// pane's, an engine's in its own, anything else in the error's own text.
fn check_refusal_text(error: &AppError, cx: &App) -> SharedString {
    if let Some(text) = network_copy::transport_error(error, Voice::Active, cx) {
        return text;
    }
    match refusal_token(error) {
        Some((token, hash, words)) => msg::engines_refused(cx, token, hash, words),
        None => msg::engines_refused(cx, "other", String::new(), error.to_string()),
    }
}

/// A refused write's words: the token's shape and a refused pin in this
/// detail's own sentences, anything else as the pane words a refusal.
fn write_refusal_text(error: &EngineWriteError, control: EngineControl, cx: &App) -> SharedString {
    match error {
        EngineWriteError::TokenShape => msg::engines_token_refused_shape(cx),
        EngineWriteError::Refused(AppError::Config { message })
            if control == EngineControl::Pins =>
        {
            msg::engines_pins_refused(cx, message.clone())
        }
        EngineWriteError::Refused(other) => super::refusal_text(other, cx),
    }
}

/// A conversation's notice for a turn a direct engine could not answer —
/// refused by the engine, or not sent because it is off (`engine` says the
/// backend a `BackendDisabled` names is one). `None` for any other error.
pub(crate) fn space_error_copy(error: &AppError, engine: bool, cx: &App) -> Option<String> {
    let backend = match error {
        AppError::EngineRefused { backend, .. } => backend,
        AppError::BackendDisabled { backend } if engine => backend,
        _ => return None,
    };
    let (token, hash, words) = refusal_token(error)?;
    Some(msg::space_error_engine(cx, token, backend.clone(), hash, words).to_string())
}
