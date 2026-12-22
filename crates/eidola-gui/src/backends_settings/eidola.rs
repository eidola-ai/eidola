//! The Eidola service's detail: the enable/disable header, the Network row,
//! and — while enabled — the connection + trust surface. Each trust setting is
//! one row that is both display and editor: the current value at rest, a quiet
//! verb swapping in the input in place. Nothing hides behind a disclosure, and
//! an always-visible danger band names every override that is active.

use eidola_app_core::{BackendInfo, EidolaTrust, MeasurementInfo};
use gpui::{
    Context, Entity, Focusable as _, InteractiveElement, IntoElement, ParentElement, SharedString,
    StatefulInteractiveElement, Styled, Window, div, prelude::FluentBuilder,
};
use gpui_component::{
    ActiveTheme, RoleOverride, Sizable, StyledExt,
    button::{Button, ButtonVariants},
    h_flex,
    input::{Input, InputState, Textarea, TextareaState},
    v_flex,
};

use super::{BackendsSettingsView, CaKind, copy_verb, quiet_verb, trust_row};
use crate::actions::OpenRecord;
use crate::i18n::{fmt, msg};
use crate::probe::{Probe as _, readable};

/// How a measurement line in the trusted-measurements row should present —
/// which verbs it carries and how it's tagged. See `measurement_line`.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum MeasurementRole {
    /// The build pin, and it is the trusted set (no override). Read-only.
    Pinned,
    /// A user override entry at this index in `trusted_measurements`.
    Override(usize),
    /// The build pin while an override set has replaced it — auditable, and
    /// re-addable via a Trust verb.
    PinNotTrusted,
}

/// The focus key of the base-URL row's value column.
const URL_ROW_KEY: &str = "eidola-url-row";
/// The focus key of the trusted-measurements row's value column.
const MEASUREMENTS_ROW_KEY: &str = "eidola-measurements-row";

/// The focus key of one hardware-CA row's value column.
fn ca_row_key(kind: CaKind) -> &'static str {
    match kind {
        CaKind::Root => "eidola-ca-root-row",
        CaKind::Intermediate => "eidola-ca-intermediate-row",
    }
}

impl BackendsSettingsView {
    /// The gateway the trust surface's editors write: the one whose detail is
    /// open, else the seeded one.
    pub(super) fn trust_backend(&self, cx: &gpui::App) -> String {
        self.open_backend_id()
            .filter(|id| {
                self.backends.read(cx).get(id).map(|b| b.kind)
                    == Some(eidola_app_core::BackendKind::Eidola)
            })
            .map(str::to_string)
            .unwrap_or_else(|| eidola_app_core::EIDOLA_BACKEND_ID.to_string())
    }

    /// Whether the trusted-measurements row is showing its add input (test
    /// accessor).
    pub fn adding_measurement(&self) -> bool {
        self.adding_measurement
    }

    /// Reveal the add-a-measurement input ("Trust a measurement…") and focus
    /// it.
    pub fn begin_add_measurement(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        self.adding_measurement = true;
        self.add_measurement_state
            .update(cx, |s, cx| s.focus(window, cx));
        cx.notify();
    }

    /// Hide the add-a-measurement input without adding.
    pub fn cancel_add_measurement(&mut self, cx: &mut Context<Self>) {
        self.adding_measurement = false;
        cx.notify();
    }

    /// Which hardware-CA row is in its edit state, if any (test accessor).
    pub fn editing_ca(&self) -> Option<CaKind> {
        self.editing_ca
    }

    /// Reveal a hardware-CA row's paste-PEM textarea ("Set custom
    /// certificate…" / "Replace…") and focus it.
    pub fn begin_edit_ca(&mut self, kind: CaKind, window: &mut Window, cx: &mut Context<Self>) {
        self.editing_ca = Some(kind);
        let state = match kind {
            CaKind::Root => &self.root_ca_state,
            CaKind::Intermediate => &self.intermediate_ca_state,
        };
        state.update(cx, |s, cx| s.focus(window, cx));
        cx.notify();
    }

    /// Hide the CA textarea without setting anything.
    pub fn cancel_edit_ca(&mut self, cx: &mut Context<Self>) {
        self.editing_ca = None;
        cx.notify();
    }

    /// The add-a-measurement input entity (test seam — behavior tests seed a
    /// triple before calling `submit_add_measurement`).
    #[doc(hidden)]
    pub fn add_measurement_input(&self) -> Entity<InputState> {
        self.add_measurement_state.clone()
    }

    /// A hardware-CA paste-PEM input entity (test seam — behavior tests seed a
    /// PEM before calling `submit_ca`).
    #[doc(hidden)]
    pub fn ca_input(&self, kind: CaKind) -> Entity<TextareaState> {
        match kind {
            CaKind::Root => self.root_ca_state.clone(),
            CaKind::Intermediate => self.intermediate_ca_state.clone(),
        }
    }

    /// Test seam: whether the base-URL editor's input holds the window's
    /// focus — what a keyboard-activated reveal must leave behind.
    #[doc(hidden)]
    pub fn base_url_input_is_focused(&self, window: &Window, cx: &gpui::App) -> bool {
        self.base_url_state
            .read(cx)
            .focus_handle(cx)
            .is_focused(window)
    }

    /// Test seam: the base-URL editor's field.
    #[doc(hidden)]
    pub fn base_url_input_for_test(&self) -> Entity<InputState> {
        self.base_url_state.clone()
    }

    /// Whether the base-URL row is in its edit state (test accessor).
    pub fn editing_base_url(&self) -> bool {
        self.editing_base_url
    }

    /// Enter the base-URL edit state, seeding the input with the resolved
    /// value.
    pub fn begin_edit_base_url(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let current = self
            .config
            .read(cx)
            .eidola_trust(&self.trust_backend(cx))
            .map(|t| t.base_url.clone())
            .unwrap_or_default();
        self.base_url_state.update(cx, |s, cx| {
            s.set_value(&current, window, cx);
            // **A reveal focuses what it revealed.** The affordance that opened
            // this row unmounts as the row becomes the form, so a keyboard
            // reader who pressed Enter on it is left with focus on nothing at
            // all — the window keeps a handle whose element is gone, the
            // dispatch tree has no node for it, and Tab restarts from the top
            // of the window.
            s.focus(window, cx);
        });
        self.editing_base_url = true;
        cx.notify();
    }

    pub fn cancel_edit_base_url(&mut self, cx: &mut Context<Self>) {
        self.editing_base_url = false;
        cx.notify();
    }

    /// Save the edited value as an override. Saving the pin itself is
    /// treated as a revert — the row stays honest about its source.
    pub fn save_base_url(&mut self, cx: &mut Context<Self>) {
        let backend = self.trust_backend(cx);
        let value = self.base_url_state.read(cx).value().trim().to_string();
        if value.is_empty() {
            return;
        }
        let pin = self
            .config
            .read(cx)
            .eidola_trust(&self.trust_backend(cx))
            .map(|t| t.base_url_pin.clone());
        self.config.update(cx, |c, cx| {
            if pin.as_deref() == Some(value.as_str()) {
                c.clear_base_url_override(&backend, cx);
            } else {
                c.set_base_url(&backend, value, cx);
            }
        });
        self.editing_base_url = false;
        cx.notify();
    }

    /// One-click revert from a base-URL override back to the built-in pin.
    pub fn revert_base_url(&mut self, cx: &mut Context<Self>) {
        let backend = self.trust_backend(cx);
        self.config
            .update(cx, |c, cx| c.clear_base_url_override(&backend, cx));
        self.editing_base_url = false;
        cx.notify();
    }

    /// One-click revert of a trusted-measurements override back to the
    /// built-in pin.
    pub fn revert_measurements(&mut self, cx: &mut Context<Self>) {
        let backend = self.trust_backend(cx);
        self.config
            .update(cx, |c, cx| c.revert_trusted_measurements(&backend, cx));
        cx.notify();
    }

    /// Add the trusted measurement in the add field (the CLI's
    /// `<measurement>:<host_data>:<guest_policy>` spec). A parse/validation
    /// failure surfaces in the config store's op-error banner and the input
    /// is kept so the user can fix it; a successful add clears the field.
    pub fn submit_add_measurement(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let backend = self.trust_backend(cx);
        let spec = self
            .add_measurement_state
            .read(cx)
            .value()
            .trim()
            .to_string();
        if spec.is_empty() {
            return;
        }
        self.config
            .update(cx, |c, cx| c.trust_measurement(&backend, spec, cx));
        if self.config.read(cx).error().is_none() {
            self.add_measurement_state
                .update(cx, |s, cx| s.set_value("", window, cx));
            self.adding_measurement = false;
        }
        cx.notify();
    }

    /// The add field's submit, from its Add verb or Enter in the field: on
    /// success the field and both its verbs go, so a press from inside the
    /// row hands the keyboard back; a refused spec keeps them all standing.
    pub fn submit_add_measurement_from(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        self.press_unmounting(MEASUREMENTS_ROW_KEY, window, cx, |this, window, cx| {
            this.submit_add_measurement(window, cx);
            !this.adding_measurement
        });
    }

    /// Test seam: the handle a trust row's value column tracks, once painted
    /// — `"url"`, `"measurements"`, `"ca/root"` or `"ca/intermediate"`.
    #[doc(hidden)]
    pub fn trust_row_focus_for_test(&self, row: &str) -> Option<gpui::FocusHandle> {
        let key = match row {
            "url" => URL_ROW_KEY,
            "measurements" => MEASUREMENTS_ROW_KEY,
            "ca/root" => ca_row_key(CaKind::Root),
            "ca/intermediate" => ca_row_key(CaKind::Intermediate),
            _ => return None,
        };
        self.row_focus.borrow().get(key).cloned()
    }

    /// Untrust a single measurement (by its SNP key). Removing the last one
    /// reverts to the pin.
    pub fn untrust_measurement(&mut self, key: String, cx: &mut Context<Self>) {
        let backend = self.trust_backend(cx);
        self.config
            .update(cx, |c, cx| c.untrust_measurement(&backend, key, cx));
        cx.notify();
    }

    /// Trust a measurement from an explicit spec (not the add-field). Backs
    /// the pin line's "Trust" verb — re-adding the build pin to a trusted set
    /// that overrode it.
    pub fn trust_measurement_spec(&mut self, spec: String, cx: &mut Context<Self>) {
        let backend = self.trust_backend(cx);
        self.config
            .update(cx, |c, cx| c.trust_measurement(&backend, spec, cx));
        cx.notify();
    }

    /// Set a hardware CA override from the pasted PEM. Validation lives in
    /// app-core; a failure lands in the op-error banner and the input is kept.
    pub fn submit_ca(&mut self, kind: CaKind, window: &mut Window, cx: &mut Context<Self>) {
        let backend = self.trust_backend(cx);
        let state = match kind {
            CaKind::Root => &self.root_ca_state,
            CaKind::Intermediate => &self.intermediate_ca_state,
        }
        .clone();
        let pem = state.read(cx).value().trim().to_string();
        if pem.is_empty() {
            return;
        }
        if let Some(engine) = self.open_engine_id(cx) {
            let root = kind == CaKind::Root;
            if self
                .config
                .update(cx, |c, cx| c.set_engine_ca(&engine, root, Some(pem), cx))
            {
                state.update(cx, |s, cx| s.set_value("", window, cx));
                self.editing_ca = None;
            }
            cx.notify();
            return;
        }
        self.config.update(cx, |c, cx| match kind {
            CaKind::Root => c.set_hardware_root_ca(&backend, pem, cx),
            CaKind::Intermediate => c.set_hardware_intermediate_ca(&backend, pem, cx),
        });
        if self.config.read(cx).error().is_none() {
            state.update(cx, |s, cx| s.set_value("", window, cx));
            self.editing_ca = None;
        }
        cx.notify();
    }

    /// Clear a hardware CA override (row column back to NULL — reverts toward
    /// the built-in AMD/Intel vendor chain).
    pub fn clear_ca(&mut self, kind: CaKind, cx: &mut Context<Self>) {
        if let Some(engine) = self.open_engine_id(cx) {
            let root = kind == CaKind::Root;
            self.config
                .update(cx, |c, cx| c.set_engine_ca(&engine, root, None, cx));
            cx.notify();
            return;
        }
        let backend = self.trust_backend(cx);
        self.config.update(cx, |c, cx| match kind {
            CaKind::Root => c.clear_hardware_root_ca(&backend, cx),
            CaKind::Intermediate => c.clear_hardware_intermediate_ca(&backend, cx),
        });
        cx.notify();
    }

    /// The Eidola detail.
    pub(super) fn eidola_detail(
        &self,
        backend: &BackendInfo,
        cx: &Context<Self>,
    ) -> Vec<gpui::AnyElement> {
        let theme = cx.theme();
        let mut out: Vec<gpui::AnyElement> = Vec::new();
        let seeded = backend.id == eidola_app_core::EIDOLA_BACKEND_ID;
        // The seeded gateway is built in: it can be disabled, never removed.
        // An added one is removed through the door that first shows what it
        // holds (`removal.rs`).
        let subtitle = if seeded {
            msg::backends_eidola_subtitle(cx)
        } else {
            msg::backends_gateway_subtitle(cx, backend.id.clone())
        };
        out.push(self.backend_header(backend, subtitle, !seeded, cx));
        if let Some(removal) = self.removal_panel(backend, cx) {
            out.push(removal);
        }
        out.extend(self.catalog_failure(backend, cx));
        if backend.enabled {
            out.push(self.transport_row(backend, cx));
            out.extend(self.eidola_trust_surface(cx));
        } else {
            out.push(
                div()
                    .text_sm()
                    .text_color(theme.muted_foreground)
                    .child(if seeded {
                        msg::backends_eidola_disabled(cx)
                    } else {
                        msg::backends_gateway_disabled(cx)
                    })
                    .into_any_element(),
            );
        }
        out
    }

    /// The connection + trust rows: an always-visible override warning band,
    /// then one row per setting, each both display and editor — base URL,
    /// trusted measurements, and the two hardware CAs — followed by the
    /// read-only domain separator. Reads the config store's cached
    /// `EidolaTrust` (the eidola backend row's bundle, NULL = the embedded
    /// pin) and writes via the async setters.
    fn eidola_trust_surface(&self, cx: &Context<Self>) -> Vec<gpui::AnyElement> {
        let theme = cx.theme();
        let mut out: Vec<gpui::AnyElement> = Vec::new();
        let backend = self.trust_backend(cx);
        let seeded = backend == eidola_app_core::EIDOLA_BACKEND_ID;
        let trust = self.config.read(cx).eidola_trust(&backend).cloned();
        let Some(trust) = trust else {
            out.push(
                div()
                    .text_sm()
                    .text_color(theme.muted_foreground)
                    .child(readable(msg::backends_eidola_loading(cx)))
                    .into_any_element(),
            );
            return out;
        };

        // --- Warning band: always visible when any override is active ---
        let overridden = overridden(&trust, &backend, cx);
        if !overridden.is_empty() {
            out.push(
                trust_warning_band(
                    "settings/backends/eidola/trust-warning",
                    &overridden,
                    false,
                    cx,
                )
                .into_any_element(),
            );
        }

        // --- Base URL: honest about override vs pin --------------------
        // Every verb here but Change… (which focuses the field it reveals)
        // swaps its own control away, so each press asks this column whether
        // it held the keyboard.
        let mut base_value = v_flex()
            .track_focus(&self.row_focus(URL_ROW_KEY, cx))
            .flex_1()
            .gap_1();
        if self.editing_base_url {
            let label = msg::backends_eidola_url(cx);
            base_value = base_value
                .child(
                    // Bounds-only probe for the driver — the labeled Input
                    // node itself is the AT surface (two-regime rule).
                    div()
                        .id("eidola-base-url-input-wrap")
                        .probe_bounds(
                            "settings/backends/eidola/url/base-url",
                            gpui::Role::TextInput,
                            label.clone(),
                        )
                        .w_full()
                        .flex()
                        .child(
                            Input::new(&self.base_url_state)
                                .aria_label(label)
                                .py(crate::theme::INPUT_PY)
                                .flex_1(),
                        ),
                )
                .child(
                    h_flex()
                        .gap_2()
                        .pt_1()
                        .child(
                            div()
                                .id("eidola-save-base-url-wrap")
                                .probe(
                                    "settings/backends/eidola/url/save",
                                    gpui::Role::Button,
                                    msg::backends_save(cx),
                                )
                                .on_click(cx.listener(|this, _, window, cx| {
                                    this.press_unmounting(URL_ROW_KEY, window, cx, |this, _, cx| {
                                        this.save_base_url(cx);
                                        !this.editing_base_url
                                    })
                                }))
                                .child(
                                    Button::new("eidola-save-base-url")
                                        .role(RoleOverride::Presentational)
                                        .primary()
                                        .small()
                                        .label(msg::backends_save(cx))
                                        .tab_stop(false),
                                ),
                        )
                        .child(
                            div()
                                .id("eidola-cancel-base-url-wrap")
                                .probe(
                                    "settings/backends/eidola/url/cancel",
                                    gpui::Role::Button,
                                    msg::backends_cancel(cx),
                                )
                                .on_click(cx.listener(|this, _, window, cx| {
                                    this.press_unmounting(URL_ROW_KEY, window, cx, |this, _, cx| {
                                        this.cancel_edit_base_url(cx);
                                        true
                                    })
                                }))
                                .child(
                                    Button::new("eidola-cancel-base-url")
                                        .role(RoleOverride::Presentational)
                                        .ghost()
                                        .small()
                                        .label(msg::backends_cancel(cx))
                                        .tab_stop(false),
                                ),
                        ),
                );
        } else {
            base_value = base_value.child(
                div()
                    .text_sm()
                    .font_family("Menlo")
                    .child(SharedString::from(trust.base_url.clone())),
            );
            // An added gateway's own address is what it was added for, so it
            // is said plainly rather than in the danger color the seeded
            // gateway's departure from its built-in address takes.
            let status = if !trust.base_url_is_override {
                msg::backends_eidola_url_pin(cx)
            } else if seeded {
                msg::backends_eidola_url_override(cx, trust.base_url_pin.clone())
            } else {
                msg::backends_eidola_url_gateway(cx, trust.base_url_pin.clone())
            };
            // The row's state is a node of its own: it is what tells the
            // reader this value is not the build's, and no verb's name says
            // so. The value it speaks is the URL in use.
            base_value = base_value.child(
                div()
                    .id("eidola-url-status")
                    .probe_value(
                        "settings/backends/eidola/url/status",
                        gpui::Role::Label,
                        msg::backends_eidola_row_status(
                            cx,
                            msg::backends_eidola_url(cx).to_string(),
                            status.to_string(),
                        ),
                        trust.base_url.clone(),
                    )
                    .w_full()
                    .text_xs()
                    .text_color(if trust.base_url_is_override && seeded {
                        theme.danger
                    } else {
                        theme.muted_foreground
                    })
                    .child(status),
            );
            let mut links = h_flex().gap_3().text_xs();
            // Reverting is the seeded gateway's way home; an added gateway's
            // address is what it was added for, and pointing it at Eidola's
            // own would only make it a second name for the seeded one.
            if trust.base_url_is_override && seeded {
                links = links.child(
                    quiet_verb(
                        "eidola-revert-base-url",
                        msg::backends_eidola_revert(cx),
                        cx,
                    )
                    .probe(
                        "settings/backends/eidola/url/revert-to-pin",
                        gpui::Role::Button,
                        msg::backends_eidola_url_revert_name(cx),
                    )
                    .on_click(cx.listener(|this, _, window, cx| {
                        this.press_unmounting(URL_ROW_KEY, window, cx, |this, _, cx| {
                            this.revert_base_url(cx);
                            true
                        })
                    })),
                );
            }
            links = links.child(
                quiet_verb("eidola-edit-base-url", msg::backends_eidola_change(cx), cx)
                    .probe(
                        "settings/backends/eidola/url/change",
                        gpui::Role::Button,
                        msg::backends_eidola_url_change_name(cx),
                    )
                    .on_click(
                        cx.listener(|this, _, window, cx| this.begin_edit_base_url(window, cx)),
                    ),
            );
            base_value = base_value.child(links);
        }
        out.push(trust_row(msg::backends_eidola_url(cx), cx, base_value).into_any_element());

        // --- Trusted measurements: one row, display + editor ------------
        out.push(self.measurements_row(&trust, cx));

        // --- Hardware CAs: one row each, display + editor ---------------
        out.push(self.ca_row(
            CaKind::Root,
            msg::backends_eidola_root_ca(cx),
            "root",
            trust.hardware_root_ca_pem.as_deref(),
            "settings/backends/eidola",
            cx,
        ));
        out.push(self.ca_row(
            CaKind::Intermediate,
            msg::backends_eidola_intermediate_ca(cx),
            "intermediate",
            trust.hardware_intermediate_ca_pem.as_deref(),
            "settings/backends/eidola",
            cx,
        ));

        // --- Connection details: read-only facts about the service ------
        let domain_separator = self.config.read(cx).account(&backend).domain_separator;
        if !domain_separator.is_empty() {
            out.push(
                div()
                    .w_full()
                    .border_t_1()
                    .border_color(theme.border)
                    .into_any_element(),
            );
            // The domain separator is one long unbreakable token, so it gets
            // a stacked row (value under label, full width) rather than the
            // two-column layout.
            out.push(
                v_flex()
                    .w_full()
                    .py_1()
                    .gap_1()
                    .child(
                        div()
                            .text_sm()
                            .text_color(theme.muted_foreground)
                            .child(readable(msg::backends_eidola_domain_separator(cx))),
                    )
                    .child(
                        div()
                            .text_xs()
                            .font_family("Menlo")
                            .text_color(theme.muted_foreground)
                            .child(readable(SharedString::from(domain_separator))),
                    )
                    .into_any_element(),
            );
        }

        out
    }

    /// The trusted-measurements row — display and editor in one place. The
    /// status line, one compact line per measurement (`measurement_line`),
    /// the verbs (revert toward the pin, "Trust a measurement…"), the
    /// reveal-on-demand add input, and a link to the Record — the raw
    /// attestation evidence's home. Full values never render inline; they
    /// travel via the Copy verbs and a11y labels.
    fn measurements_row(&self, trust: &EidolaTrust, cx: &Context<Self>) -> gpui::AnyElement {
        let theme = cx.theme();
        let is_override = trust.trusted_measurements_are_override;
        let count = trust.trusted_measurements.len();

        // Revert, Untrust, Trust, the add field's Add and Cancel each take
        // their own control away, so each press asks this column whether it
        // held the keyboard.
        let mut value = v_flex()
            .track_focus(&self.row_focus(MEASUREMENTS_ROW_KEY, cx))
            .flex_1()
            .gap_1();

        // Status line — danger when overriding the pin.
        let summary = if is_override {
            msg::backends_eidola_measurements_override(cx, count as i64)
        } else {
            msg::backends_eidola_measurements_pin(cx)
        };
        value = value.child(
            div()
                .id("eidola-measurements-status")
                .probe(
                    "settings/backends/eidola/measurements/status",
                    gpui::Role::Label,
                    msg::backends_eidola_row_status(
                        cx,
                        msg::backends_eidola_measurements(cx).to_string(),
                        summary.to_string(),
                    ),
                )
                .text_color(if is_override {
                    theme.danger
                } else {
                    theme.muted_foreground
                })
                .child(summary),
        );

        // The measurement lines.
        if is_override {
            for (idx, m) in trust.trusted_measurements.iter().enumerate() {
                value = value.child(self.measurement_line(m, MeasurementRole::Override(idx), cx));
            }
            // The build pin, if the override set dropped it (an override
            // *replaces* the pin): auditable + re-addable — the "trust
            // official + my canary" flow.
            let pin = &trust.pinned_measurement;
            let pin_trusted = trust
                .trusted_measurements
                .iter()
                .any(|m| m.key() == pin.key());
            if !pin_trusted {
                value = value.child(self.measurement_line(pin, MeasurementRole::PinNotTrusted, cx));
            }
        } else {
            value = value.child(self.measurement_line(
                &trust.pinned_measurement,
                MeasurementRole::Pinned,
                cx,
            ));
        }

        // Verbs: revert toward the pin (the safe direction, only meaningful
        // on an override) and the add-input reveal.
        let mut verbs = h_flex().gap_3().pt_0p5().text_xs();
        if is_override {
            verbs = verbs.child(
                quiet_verb(
                    "eidola-revert-measurements",
                    msg::backends_eidola_revert(cx),
                    cx,
                )
                .text_xs()
                .probe(
                    "settings/backends/eidola/measurements/revert",
                    gpui::Role::Button,
                    msg::backends_eidola_measurements_revert_name(cx),
                )
                .on_click(cx.listener(|this, _, window, cx| {
                    this.press_unmounting(MEASUREMENTS_ROW_KEY, window, cx, |this, _, cx| {
                        this.revert_measurements(cx);
                        true
                    })
                })),
            );
        }
        if !self.adding_measurement {
            verbs = verbs.child(
                quiet_verb(
                    "eidola-begin-add-measurement",
                    msg::backends_eidola_trust_new(cx),
                    cx,
                )
                .text_xs()
                .probe(
                    "settings/backends/eidola/measurements/trust-new",
                    gpui::Role::Button,
                    msg::backends_eidola_trust_new_name(cx),
                )
                .on_click(
                    cx.listener(|this, _, window, cx| this.begin_add_measurement(window, cx)),
                ),
            );
        }
        value = value.child(verbs);

        // The add input, revealed on demand (edit-in-place, like the
        // base-URL row). Enter submits, mirroring the Add verb.
        if self.adding_measurement {
            let label = msg::backends_eidola_add_measurement_name(cx);
            value = value
                .child(
                    div()
                        .id("eidola-add-measurement-wrap")
                        .probe_bounds(
                            "settings/backends/eidola/measurements/add",
                            gpui::Role::TextInput,
                            label.clone(),
                        )
                        .w_full()
                        .flex()
                        .child(
                            Input::new(&self.add_measurement_state)
                                .aria_label(label)
                                .py(crate::theme::INPUT_PY)
                                .flex_1(),
                        ),
                )
                .child(
                    h_flex()
                        .gap_3()
                        .text_xs()
                        .child(
                            quiet_verb("eidola-add-measurement", msg::backends_add_submit(cx), cx)
                                .text_xs()
                                .probe(
                                    "settings/backends/eidola/measurements/add/submit",
                                    gpui::Role::Button,
                                    msg::backends_eidola_add_measurement_submit_name(cx),
                                )
                                .on_click(cx.listener(|this, _, window, cx| {
                                    this.submit_add_measurement_from(window, cx)
                                })),
                        )
                        .child(
                            quiet_verb(
                                "eidola-add-measurement-cancel",
                                msg::backends_cancel(cx),
                                cx,
                            )
                            .text_xs()
                            .probe(
                                "settings/backends/eidola/measurements/add/cancel",
                                gpui::Role::Button,
                                msg::backends_eidola_add_measurement_cancel_name(cx),
                            )
                            .on_click(cx.listener(
                                |this, _, window, cx| {
                                    this.press_unmounting(
                                        MEASUREMENTS_ROW_KEY,
                                        window,
                                        cx,
                                        |this, _, cx| {
                                            this.cancel_add_measurement(cx);
                                            true
                                        },
                                    )
                                },
                            )),
                        ),
                );
        }

        // The raw attestation evidence lives in the Record.
        value = value.child(
            h_flex().pt_0p5().text_xs().child(
                quiet_verb(
                    "eidola-open-record",
                    msg::backends_eidola_open_record(
                        cx,
                        crate::actions::primary_shift_chord("L").to_string(),
                    ),
                    cx,
                )
                .text_xs()
                .probe(
                    "settings/backends/eidola/open-record",
                    gpui::Role::Link,
                    msg::backends_eidola_open_record_name(cx),
                )
                .on_click(|_, window, cx| {
                    window.dispatch_action(Box::new(OpenRecord), cx);
                }),
            ),
        );

        trust_row(msg::backends_eidola_measurements(cx), cx, value).into_any_element()
    }

    /// One compact measurement line: the middle-truncated SEV-SNP launch
    /// digest and HOST_DATA (mono — the full
    /// `<measurement>:<host_data>:<guest_policy>` spec travels via the Copy
    /// verb and the a11y labels), a role tag, and the role's verbs. Copy is
    /// always offered; Untrust only on user-override entries (the build pin
    /// is never untrustable); Trust re-adds a dropped pin.
    fn measurement_line(
        &self,
        m: &MeasurementInfo,
        role: MeasurementRole,
        cx: &Context<Self>,
    ) -> gpui::AnyElement {
        let theme = cx.theme();
        let triple = m.spec();
        let slug = match role {
            MeasurementRole::Override(idx) => format!("{idx}"),
            MeasurementRole::Pinned | MeasurementRole::PinNotTrusted => "pin".to_string(),
        };

        // Only the dropped pin needs an inline marker — the row's status line
        // already says "pinned at build" in the no-override state, and
        // override entries are what the danger-colored status line counts.
        let tag = match role {
            MeasurementRole::PinNotTrusted => Some(msg::backends_eidola_pin_not_trusted(cx)),
            MeasurementRole::Pinned | MeasurementRole::Override(_) => None,
        };

        let mut verbs = h_flex().gap_3().flex_none().text_xs().child(copy_verb(
            SharedString::from(format!("eidola-measurement-{slug}-copy")),
            format!("settings/backends/eidola/measurements/{slug}/copy"),
            msg::backends_eidola_measurement_copy_name(cx, measurement_summary(m)),
            triple.clone(),
            cx,
        ));
        match role {
            MeasurementRole::Pinned => {}
            MeasurementRole::Override(idx) => {
                let key = m.key();
                // Short in the name, whole in the value: a 64-character hex
                // string as an accessible *name* is read out character by
                // character every time the element is focused.
                let aria = msg::backends_eidola_untrust_name(cx, measurement_summary(m));
                verbs = verbs.child(
                    quiet_verb(
                        SharedString::from(format!("eidola-untrust-{idx}")),
                        msg::backends_eidola_untrust(cx),
                        cx,
                    )
                    .text_xs()
                    .probe(
                        format!("settings/backends/eidola/measurements/{idx}/untrust"),
                        gpui::Role::Button,
                        aria,
                    )
                    .aria_value(key.clone())
                    .on_click(cx.listener(move |this, _, window, cx| {
                        let key = key.clone();
                        this.press_unmounting(MEASUREMENTS_ROW_KEY, window, cx, |this, _, cx| {
                            this.untrust_measurement(key, cx);
                            true
                        })
                    })),
                );
            }
            MeasurementRole::PinNotTrusted => {
                verbs = verbs.child(
                    quiet_verb("eidola-trust-pin", msg::backends_eidola_trust(cx), cx)
                        .text_xs()
                        .probe(
                            "settings/backends/eidola/measurements/pin/trust",
                            gpui::Role::Button,
                            msg::backends_eidola_trust_pin_name(cx),
                        )
                        .on_click(cx.listener(move |this, _, window, cx| {
                            let triple = triple.clone();
                            this.press_unmounting(
                                MEASUREMENTS_ROW_KEY,
                                window,
                                cx,
                                |this, _, cx| {
                                    this.trust_measurement_spec(triple, cx);
                                    true
                                },
                            )
                        })),
                );
            }
        }

        h_flex()
            .w_full()
            .gap_2()
            .items_baseline()
            .child(
                div()
                    .flex_none()
                    .text_xs()
                    .font_family("Menlo")
                    .text_color(theme.muted_foreground)
                    .child(gpui::text!(
                        id = SharedString::from(format!("measurement-{slug}")),
                        measurement_summary(m)
                    )),
            )
            .when_some(tag, |line, tag| {
                // That the build's own pin is no longer trusted is a state
                // only this tag says; Copy's and Trust's names do not.
                line.child(
                    div()
                        .id("eidola-measurement-pin-status")
                        .probe(
                            "settings/backends/eidola/measurements/pin/status",
                            gpui::Role::Label,
                            msg::backends_eidola_row_status(
                                cx,
                                measurement_summary(m),
                                tag.to_string(),
                            ),
                        )
                        .min_w_0()
                        .truncate()
                        .text_xs()
                        .text_color(theme.muted_foreground.opacity(0.8))
                        .child(tag),
                )
            })
            .child(div().flex_1())
            .child(verbs)
            .into_any_element()
    }

    /// One hardware-CA row (root or intermediate) — display and editor in one
    /// place. The status line (danger when overridden), then either the
    /// resting verbs (Copy / Replace… / Clear on an override; "Set custom
    /// certificate…" on the vendor-chain pin) or, while editing, the
    /// paste-PEM textarea with Set/Cancel.
    pub(super) fn ca_row(
        &self,
        kind: CaKind,
        label: SharedString,
        slug: &'static str,
        current_pem: Option<&str>,
        prefix: &str,
        cx: &Context<Self>,
    ) -> gpui::AnyElement {
        let theme = cx.theme();
        let is_override = current_pem.is_some();
        let editing = self.editing_ca == Some(kind);
        let subject = label.to_string();

        // Set, Cancel and Clear each take their own control away, so each
        // press asks this column whether it held the keyboard.
        let mut value = v_flex()
            .track_focus(&self.row_focus(ca_row_key(kind), cx))
            .flex_1()
            .gap_1()
            .child({
                let status = if is_override {
                    msg::backends_eidola_ca_override(cx)
                } else {
                    msg::backends_eidola_ca_pin(cx)
                };
                div()
                    .id(SharedString::from(format!("eidola-ca-{slug}-status")))
                    .probe(
                        format!("{prefix}/ca/{slug}/status"),
                        gpui::Role::Label,
                        msg::backends_eidola_row_status(cx, subject.clone(), status.to_string()),
                    )
                    .text_color(if is_override {
                        theme.danger
                    } else {
                        theme.muted_foreground
                    })
                    .child(status)
            });

        if editing {
            let state = match kind {
                CaKind::Root => &self.root_ca_state,
                CaKind::Intermediate => &self.intermediate_ca_state,
            };
            let paste = msg::backends_eidola_ca_paste_name(cx, subject.clone());
            value = value
                .child(
                    div()
                        .id(SharedString::from(format!("eidola-ca-{slug}-input-wrap")))
                        .probe_bounds(
                            format!("{prefix}/ca/{slug}/input"),
                            gpui::Role::TextInput,
                            paste.clone(),
                        )
                        .w_full()
                        .flex()
                        .child(Textarea::new(state).aria_label(paste).flex_1()),
                )
                .child(
                    h_flex()
                        .gap_3()
                        .text_xs()
                        .child(
                            quiet_verb(
                                SharedString::from(format!("eidola-ca-{slug}-set")),
                                msg::backends_eidola_ca_set(cx),
                                cx,
                            )
                            .text_xs()
                            .probe(
                                format!("{prefix}/ca/{slug}/set"),
                                gpui::Role::Button,
                                msg::backends_eidola_ca_set_name(cx, subject.clone()),
                            )
                            .on_click(cx.listener(
                                move |this, _, window, cx| {
                                    this.press_unmounting(
                                        ca_row_key(kind),
                                        window,
                                        cx,
                                        |this, window, cx| {
                                            this.submit_ca(kind, window, cx);
                                            this.editing_ca != Some(kind)
                                        },
                                    )
                                },
                            )),
                        )
                        .child(
                            quiet_verb(
                                SharedString::from(format!("eidola-ca-{slug}-cancel")),
                                msg::backends_cancel(cx),
                                cx,
                            )
                            .text_xs()
                            .probe(
                                format!("{prefix}/ca/{slug}/cancel"),
                                gpui::Role::Button,
                                msg::backends_eidola_ca_cancel_name(cx, subject.clone()),
                            )
                            .on_click(cx.listener(
                                move |this, _, window, cx| {
                                    this.press_unmounting(
                                        ca_row_key(kind),
                                        window,
                                        cx,
                                        |this, _, cx| {
                                            this.cancel_edit_ca(cx);
                                            true
                                        },
                                    )
                                },
                            )),
                        ),
                );
        } else {
            let mut verbs = h_flex().gap_3().text_xs();
            if is_override {
                verbs = verbs
                    .child(copy_verb(
                        SharedString::from(format!("eidola-ca-{slug}-copy")),
                        format!("{prefix}/ca/{slug}/copy"),
                        msg::backends_eidola_ca_copy_name(cx, subject.clone()),
                        current_pem.unwrap_or_default().to_string(),
                        cx,
                    ))
                    .child(
                        quiet_verb(
                            SharedString::from(format!("eidola-ca-{slug}-change")),
                            msg::backends_eidola_ca_replace(cx),
                            cx,
                        )
                        .text_xs()
                        .probe(
                            format!("{prefix}/ca/{slug}/change"),
                            gpui::Role::Button,
                            msg::backends_eidola_ca_replace_name(cx, subject.clone()),
                        )
                        .on_click(cx.listener(
                            move |this, _, window, cx| this.begin_edit_ca(kind, window, cx),
                        )),
                    )
                    .child(
                        quiet_verb(
                            SharedString::from(format!("eidola-ca-{slug}-clear")),
                            msg::backends_eidola_ca_clear(cx),
                            cx,
                        )
                        .text_xs()
                        .probe(
                            format!("{prefix}/ca/{slug}/clear"),
                            gpui::Role::Button,
                            msg::backends_eidola_ca_clear_name(cx, subject.clone()),
                        )
                        .on_click(cx.listener(
                            move |this, _, window, cx| {
                                this.press_unmounting(
                                    ca_row_key(kind),
                                    window,
                                    cx,
                                    |this, _, cx| {
                                        this.clear_ca(kind, cx);
                                        true
                                    },
                                )
                            },
                        )),
                    );
            } else {
                verbs =
                    verbs.child(
                        quiet_verb(
                            SharedString::from(format!("eidola-ca-{slug}-change")),
                            msg::backends_eidola_ca_set_custom(cx),
                            cx,
                        )
                        .text_xs()
                        .probe(
                            format!("{prefix}/ca/{slug}/change"),
                            gpui::Role::Button,
                            msg::backends_eidola_ca_set_custom_name(cx, subject.clone()),
                        )
                        .on_click(cx.listener(
                            move |this, _, window, cx| this.begin_edit_ca(kind, window, cx),
                        )),
                    );
            }
            value = value.child(verbs);
        }

        trust_row(label, cx, value).into_any_element()
    }
}

/// What of `backend`'s trust bundle is overridden, in the warning band's
/// words. An added gateway's own address is what it was added *for*, not a
/// departure from this build's trust — its attestation is still checked
/// against the build's measurements and certificates — so its URL counts only
/// on the seeded gateway, whose built-in address is part of what ships.
pub(super) fn overridden(trust: &EidolaTrust, backend: &str, cx: &gpui::App) -> Vec<SharedString> {
    let mut out = Vec::new();
    if trust.base_url_is_override && backend == eidola_app_core::EIDOLA_BACKEND_ID {
        out.push(msg::backends_eidola_overridden_url(cx));
    }
    if trust.trusted_measurements_are_override {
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

/// Middle-truncated hex for compact display (`ab12cd…90abcd`). Full values
/// never render inline in Settings — they travel via the Copy verbs and a11y
/// labels, and the Record window holds the raw evidence.
fn hex_summary(hex: &str) -> String {
    if hex.len() <= 16 {
        hex.to_string()
    } else {
        format!("{}…{}", &hex[..6], &hex[hex.len() - 6..])
    }
}

/// A launch identity, short: the digest names the release image, HOST_DATA
/// which deployment of it (the digest alone is the same for every one).
pub(super) fn measurement_summary(m: &MeasurementInfo) -> String {
    format!(
        "{} · {}",
        hex_summary(&m.measurement),
        hex_summary(&m.host_data)
    )
}

/// The prominent danger-tinted band shown at the top of the Eidola trust
/// surface whenever any part of the bundle is overridden — mirrors the
/// Updates window's Unverifiable security band. Names exactly which values
/// are overridden and states the consequence plainly. `role=Alert`.
pub(super) fn trust_warning_band(
    probe_name: &'static str,
    overridden: &[SharedString],
    engine: bool,
    cx: &gpui::App,
) -> impl IntoElement {
    let theme = cx.theme();
    let list = fmt::enumeration(cx, overridden);
    let summary = msg::backends_eidola_overridden(cx, list);
    let (name, body) = if engine {
        (
            msg::engines_warning_name(cx, summary.to_string()),
            msg::engines_warning_body(cx),
        )
    } else {
        (
            msg::backends_eidola_warning_name(cx, summary.to_string()),
            msg::backends_eidola_warning_body(cx),
        )
    };
    v_flex()
        .id(probe_name)
        .probe(probe_name, gpui::Role::Alert, name)
        .w_full()
        .px_3()
        .py_3()
        .gap_2()
        .rounded_md()
        .bg(theme.danger.opacity(0.08))
        .child(
            div()
                .font_semibold()
                .text_color(theme.danger)
                .child(msg::backends_eidola_warning_title(cx)),
        )
        .child(div().text_sm().text_color(theme.danger).child(summary))
        .child(
            div()
                .text_xs()
                .text_color(theme.danger)
                .child(readable(body)),
        )
}
