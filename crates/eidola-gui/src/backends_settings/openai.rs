//! An OpenAI-compatible server's detail: the header (how its models are
//! addressed), its connection (where it is and whether a key is set, both
//! display and editor), its Network row, and the models pinned for it.
//!
//! **The address and the key are edited together and saved as one write.** A
//! saved address is asked for its models at once, with whatever key the row
//! holds, so a reader moving to another server must be able to replace the key
//! before anything is sent there.

use eidola_app_core::{BackendInfo, BackendKind, BackendUpdate};
use gpui::{
    App, Context, InteractiveElement, IntoElement, ParentElement, SharedString,
    StatefulInteractiveElement, Styled, Window, div,
};
use gpui_component::{ActiveTheme, h_flex, v_flex};

use super::{BackendsSettingsView, labeled_input, labeled_secret_input, quiet_verb};
use crate::i18n::msg;
use crate::probe::{Probe as _, readable};
use crate::settings_kit::field_row;
use crate::stores::BackendOp;

/// The focus key of the connection row.
const CONNECTION_KEY: &str = "openai-connection";

impl BackendsSettingsView {
    /// The open backend, when it is an OpenAI-compatible server.
    fn open_openai<'a>(&self, cx: &'a App) -> Option<&'a BackendInfo> {
        let id = self.open_backend_id()?;
        self.backends
            .read(cx)
            .get(id)
            .filter(|b| b.kind == BackendKind::OpenAi)
    }

    /// Reveal the connection editor: the address in use, and an empty key
    /// field (a key that is set is never shown).
    pub fn begin_edit_connection(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let Some(url) = self
            .open_openai(cx)
            .map(|b| b.base_url.clone().unwrap_or_default())
        else {
            return;
        };
        self.saving.remove(CONNECTION_KEY);
        self.key_state
            .update(cx, |s, cx| s.set_value("", window, cx));
        self.base_url_state.update(cx, |s, cx| {
            s.set_value(&url, window, cx);
            s.focus(window, cx);
        });
        self.editing_base_url = true;
        cx.notify();
    }

    /// Hide the connection editor without saving, emptying the key field.
    pub fn cancel_edit_connection(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        self.saving.remove(CONNECTION_KEY);
        self.key_state
            .update(cx, |s, cx| s.set_value("", window, cx));
        self.editing_base_url = false;
        cx.notify();
    }

    /// Save the address, and the key when one was typed; an empty key field
    /// keeps the key as it is. A refusal keeps the editor, and what was typed,
    /// with the refusal beneath it.
    pub fn save_connection(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let Some(id) = self.open_openai(cx).map(|b| b.id.clone()) else {
            return;
        };
        if !self.editing_base_url || self.saving.contains_key(CONNECTION_KEY) {
            return;
        }
        let url = self.base_url_state.read(cx).value().trim().to_string();
        let key = self.key_state.read(cx).value().trim().to_string();
        let update = BackendUpdate {
            base_url: Some(Some(url.clone())),
            api_key: (!key.is_empty()).then(|| Some(key.clone())),
            ..BackendUpdate::default()
        };
        let saved = self
            .backends
            .update(cx, |s, cx| s.update_config(id, update, cx));
        self.close_once_saved(
            CONNECTION_KEY,
            saved,
            window,
            cx,
            move |this, window, cx| {
                if this.base_url_state.read(cx).value().trim() != url
                    || this.key_state.read(cx).value().trim() != key
                {
                    return false;
                }
                this.cancel_edit_connection(window, cx);
                true
            },
        );
    }

    /// Forget the server's API key. The verb goes with the key, so a press
    /// from it hands the keyboard to the page.
    pub fn clear_api_key(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let Some(id) = self.open_openai(cx).map(|b| b.id.clone()) else {
            return;
        };
        let update = BackendUpdate {
            api_key: Some(None),
            ..BackendUpdate::default()
        };
        let saved = self
            .backends
            .update(cx, |s, cx| s.update_config(id, update, cx));
        self.close_once_saved(CONNECTION_KEY, saved, window, cx, |_, _, _| true);
    }

    /// Test seam: the API key field.
    #[doc(hidden)]
    pub fn key_input_for_test(&self) -> gpui::Entity<gpui_component::input::InputState> {
        self.key_state.clone()
    }

    pub(super) fn openai_detail(
        &self,
        backend: &BackendInfo,
        cx: &Context<Self>,
    ) -> Vec<gpui::AnyElement> {
        let theme = cx.theme();
        let subtitle = msg::backends_openai_subtitle(cx, backend.id.clone());
        let mut out = vec![self.backend_header(backend, subtitle, true, cx)];
        out.extend(self.catalog_failure(backend, cx));
        out.push(self.connection_row(backend, cx));
        out.push(self.transport_row(backend, cx));
        if let Some(pinned) = &backend.model_overrides {
            out.push(
                div()
                    .text_sm()
                    .text_color(theme.muted_foreground)
                    .child(readable(msg::backends_openai_pinned(
                        cx,
                        crate::i18n::fmt::enumeration(cx, pinned),
                    )))
                    .into_any_element(),
            );
        }
        out
    }

    /// Where the server is and whether a key is set (never the key), with
    /// Change… swapping in the editor for both.
    fn connection_row(&self, backend: &BackendInfo, cx: &Context<Self>) -> gpui::AnyElement {
        let mut col = v_flex()
            .track_focus(&self.row_focus.slot(CONNECTION_KEY, cx))
            .w_full()
            .gap_2();
        col = if self.editing_base_url {
            let hint = if backend.has_api_key {
                msg::backends_openai_key_keep_hint(cx)
            } else {
                msg::backends_add_key_hint(cx)
            };
            col.child(labeled_input(
                msg::backends_add_url(cx),
                "settings/backends/openai/url",
                SharedString::default(),
                &self.base_url_state,
                cx,
            ))
            .child(labeled_secret_input(
                msg::backends_add_key(cx),
                "settings/backends/openai/key",
                hint,
                &self.key_state,
                cx,
            ))
            .child(self.save_cancel(
                "openai-connection",
                "settings/backends/openai/connection",
                msg::backends_openai_save_name(cx),
                msg::backends_openai_cancel_name(cx),
                CONNECTION_KEY,
                |this, window, cx| this.save_connection(window, cx),
                |this, window, cx| {
                    this.cancel_edit_connection(window, cx);
                    true
                },
                cx,
            ))
        } else {
            col.child(self.connection_at_rest(backend, cx))
        };
        if let Some(band) = self.backend_band(&BackendOp::Update(backend.id.clone()), backend, cx) {
            col = col.child(band);
        }
        col.into_any_element()
    }

    fn connection_at_rest(&self, backend: &BackendInfo, cx: &Context<Self>) -> impl IntoElement {
        let theme = cx.theme();
        let label = msg::backends_add_url(cx);
        let url = backend
            .base_url
            .clone()
            .map(SharedString::from)
            .unwrap_or_else(|| msg::backends_openai_no_url(cx));
        let status = if backend.has_api_key {
            msg::backends_openai_key_set(cx)
        } else {
            msg::backends_openai_key_unset(cx)
        };
        let mut verbs = h_flex().gap_3().child(
            quiet_verb("openai-change", msg::backends_eidola_change(cx), cx)
                .text_xs()
                .probe(
                    "settings/backends/openai/connection/change",
                    gpui::Role::Button,
                    msg::backends_openai_change_name(cx),
                )
                .on_click(
                    cx.listener(|this, _, window, cx| this.begin_edit_connection(window, cx)),
                ),
        );
        if backend.has_api_key {
            verbs = verbs.child(
                quiet_verb("openai-key-clear", msg::backends_openai_key_clear(cx), cx)
                    .text_xs()
                    .probe(
                        "settings/backends/openai/key/clear",
                        gpui::Role::Button,
                        msg::backends_openai_key_clear_name(cx),
                    )
                    .on_click(cx.listener(|this, _, window, cx| this.clear_api_key(window, cx))),
            );
        }
        field_row(
            label.clone(),
            cx,
            v_flex()
                .gap_1()
                .child(div().text_sm().font_family("Menlo").child(url.clone()))
                .child(
                    div()
                        .id("openai-connection-status")
                        .probe_value(
                            "settings/backends/openai/connection/status",
                            gpui::Role::Label,
                            msg::backends_eidola_row_status(
                                cx,
                                label.to_string(),
                                status.to_string(),
                            ),
                            url,
                        )
                        .text_xs()
                        .text_color(theme.muted_foreground)
                        .child(status),
                )
                .child(verbs),
        )
    }
}
