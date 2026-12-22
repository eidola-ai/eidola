//! An OpenAI-compatible server's detail: the header (where it is, whether a
//! key is set, how its models are addressed), its Network row, and the models
//! pinned for it.

use eidola_app_core::BackendInfo;
use gpui::{Context, IntoElement, ParentElement, Styled, div};
use gpui_component::ActiveTheme;

use super::BackendsSettingsView;
use crate::i18n::msg;
use crate::probe::readable;

impl BackendsSettingsView {
    pub(super) fn openai_detail(
        &self,
        backend: &BackendInfo,
        cx: &Context<Self>,
    ) -> Vec<gpui::AnyElement> {
        let theme = cx.theme();
        let url = backend
            .base_url
            .clone()
            .unwrap_or_else(|| msg::backends_openai_no_url(cx).to_string());
        let subtitle = if backend.has_api_key {
            msg::backends_openai_subtitle_key(cx, url, backend.id.clone())
        } else {
            msg::backends_openai_subtitle(cx, url, backend.id.clone())
        };
        let mut out = vec![self.backend_header(backend, subtitle, true, cx)];
        out.extend(self.catalog_failure(backend, cx));
        out.push(self.transport_row(backend, cx));
        if let Some(pinned) = &backend.model_overrides {
            out.push(
                div()
                    .text_sm()
                    .text_color(theme.muted_foreground)
                    .child(readable(msg::backends_openai_pinned(
                        cx,
                        crate::i18n::fmt::enumeration(cx, &pinned),
                    )))
                    .into_any_element(),
            );
        }
        out
    }
}
