//! Removing an added Eidola gateway, **safe by construction**.
//!
//! Remove first asks app-core what the gateway holds (`backend_holdings`):
//! a linked account, credits, requests in flight, purchases still being
//! answered, wallet history. A gateway holding nothing is removed as any
//! other backend is. One holding something is **not removed**: its detail
//! shows what a removal would keep, in the reader's words, offers to save the
//! account's recovery file beside the profile, and removes only on a second,
//! distinct action — "Remove and keep them" — which is app-core's explicit
//! door (`remove_backend_keeping_holdings`). The sentence says they come back
//! if a backend is added again under the same name.
//!
//! The plain door is still app-core's decision, not this check's: a gateway
//! that came to hold something between the check and the removal is refused
//! there (`AppError::BackendHeld`), and the refusal stands under its row.

use std::path::PathBuf;

use eidola_app_core::error::AppError;
use eidola_app_core::{BackendHoldings, BackendInfo, BackendKind};
use gpui::{
    AsyncApp, Context, InteractiveElement, IntoElement, ParentElement, SharedString,
    StatefulInteractiveElement, Styled, Task, WeakEntity, Window, div,
};
use gpui_component::{
    ActiveTheme, RoleOverride, Sizable, StyledExt,
    button::{Button, ButtonVariants},
    h_flex, v_flex,
};

use super::{BackendsSettingsView, Page, quiet_verb, refusal_text};
use crate::i18n::msg;
use crate::probe::{Probe as _, readable};

/// A removal under way for one gateway.
pub(super) struct Removal {
    backend: String,
    state: RemovalState,
    /// The holdings read, awaited in this slot (dies with the pane).
    task: Option<Task<()>>,
    export: ExportState,
    export_task: Option<Task<()>>,
}

/// Where a removal stands.
#[derive(Clone, Debug)]
pub enum RemovalState {
    /// Asking app-core what the gateway holds.
    Checking,
    /// It holds something: shown, awaiting the explicit second action.
    Held(BackendHoldings),
    /// The question itself failed.
    Failed(AppError),
}

/// The account's recovery file, if the reader asked for it.
#[derive(Clone, Debug)]
pub enum ExportState {
    NotAsked,
    Saving,
    Saved(PathBuf),
    Failed(AppError),
}

impl Removal {
    pub(super) fn is_for(&self, id: &str) -> bool {
        self.backend == id
    }
}

impl BackendsSettingsView {
    /// Remove a backend. An Eidola gateway goes through the holdings check
    /// first; anything else is removed at once.
    pub fn remove_backend(&mut self, id: String, window: &mut Window, cx: &mut Context<Self>) {
        let backend = self.backends.read(cx).get(&id);
        let kind = backend.map(|b| b.kind);
        // A direct engine holds nothing but its token (app-core's holdings of
        // one are empty by construction), so it is removed as a server is.
        let engine = backend.is_some_and(crate::stores::models::is_engine);
        if kind == Some(BackendKind::Eidola) && !engine {
            self.begin_gateway_removal(id, window, cx);
            return;
        }
        self.remove_now(id, window, cx);
    }

    /// The removal that leaves nothing behind: the plain door, and back to
    /// the list (handing the keyboard there, since the detail goes).
    fn remove_now(&mut self, id: String, window: &mut Window, cx: &mut Context<Self>) {
        let held = self.page_focus.contains_focused(window, cx);
        self.removal = None;
        self.backends.update(cx, |s, cx| s.remove(id, cx));
        self.page = Page::List;
        self.hand_back_focus(held, window, cx);
        cx.notify();
    }

    /// The removal under way, if any: which gateway, and where it stands.
    pub fn removal_state(&self) -> Option<(&str, &RemovalState)> {
        self.removal
            .as_ref()
            .map(|r| (r.backend.as_str(), &r.state))
    }

    /// Ask what `id` holds before removing it. Re-entry for the gateway
    /// already being checked does nothing.
    pub fn begin_gateway_removal(
        &mut self,
        id: String,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        if self
            .removal
            .as_ref()
            .is_some_and(|r| r.backend == id && matches!(r.state, RemovalState::Checking))
        {
            return;
        }
        let rx = self.backends.read(cx).request_holdings(id.clone());
        let handle = window.window_handle();
        let task = rx.map(|rx| {
            let key = id.clone();
            cx.spawn(async move |this: WeakEntity<Self>, cx: &mut AsyncApp| {
                let res = rx.await.unwrap_or_else(|_| {
                    Err(AppError::Internal {
                        message: "holdings read cancelled".into(),
                    })
                });
                // The removal it may complete hands the keyboard back, which
                // takes the window the pane is in.
                let _ = handle.update(cx, |_, window, cx| {
                    this.update(cx, |this, cx| this.land_holdings(&key, res, window, cx))
                });
            })
        });
        self.removal = Some(Removal {
            backend: id,
            state: RemovalState::Checking,
            task,
            export: ExportState::NotAsked,
            export_task: None,
        });
        cx.notify();
    }

    /// Land the holdings read for `id`. Public so tests drive the path the
    /// read's own task does. A read for a gateway whose removal is no longer
    /// the one under way (cancelled, or another gateway's begun) lands nowhere.
    pub fn land_holdings(
        &mut self,
        id: &str,
        res: Result<BackendHoldings, AppError>,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        let Some(removal) = self.removal.as_mut() else {
            return;
        };
        if removal.backend != id || !matches!(removal.state, RemovalState::Checking) {
            return;
        }
        removal.task = None;
        match res {
            Ok(holdings) if !holdings.holds_anything() => {
                self.remove_now(id.to_string(), window, cx);
            }
            Ok(holdings) => {
                removal.state = RemovalState::Held(holdings);
                cx.notify();
            }
            Err(e) => {
                removal.state = RemovalState::Failed(e);
                cx.notify();
            }
        }
    }

    /// The explicit second action: remove the gateway **keeping** its
    /// account and wallet, which return if it is added again by name.
    pub fn confirm_removal_keeping_holdings(
        &mut self,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        let Some(removal) = self.removal.take() else {
            return;
        };
        if !matches!(removal.state, RemovalState::Held(_)) {
            self.removal = Some(removal);
            return;
        }
        let held = self.page_focus.contains_focused(window, cx);
        let id = removal.backend;
        self.backends
            .update(cx, |s, cx| s.remove_keeping_holdings(id, cx));
        self.page = Page::List;
        self.hand_back_focus(held, window, cx);
        cx.notify();
    }

    /// Leave the gateway as it is.
    pub fn cancel_removal(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let held = self.row_focus.holds_focus(REMOVAL_KEY, window, cx);
        self.removal = None;
        self.hand_back_focus(held, window, cx);
        cx.notify();
    }

    /// Save the gateway's account to a recovery file beside the profile.
    ///
    /// The verb becomes "Saving…" (a state, not a control) and, once saved,
    /// the line saying where — so a press from it hands the keyboard to the
    /// page, which the panel stands in.
    pub fn export_recovery_file(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        self.press_unmounting(EXPORT_KEY, window, cx, |this, _, cx| this.start_export(cx));
    }

    /// Test seam: the handle the recovery-file verb tracks, once painted.
    #[doc(hidden)]
    pub fn export_focus_for_test(&self) -> Option<gpui::FocusHandle> {
        self.row_focus.get(EXPORT_KEY)
    }

    /// Hand the export to the store; whether it was handed.
    fn start_export(&mut self, cx: &mut Context<Self>) -> bool {
        let Some(removal) = self.removal.as_mut() else {
            return false;
        };
        if matches!(removal.export, ExportState::Saving) {
            return false;
        }
        let id = removal.backend.clone();
        removal.export = ExportState::Saving;
        let rx = self.backends.read(cx).request_export_account(id.clone());
        let task = rx.map(|rx| {
            cx.spawn(async move |this: WeakEntity<Self>, cx: &mut AsyncApp| {
                let res = rx.await.unwrap_or_else(|_| {
                    Err(AppError::Internal {
                        message: "export cancelled".into(),
                    })
                });
                let _ = this.update(cx, |this, cx| this.land_export(&id, res, cx));
            })
        });
        if let Some(removal) = self.removal.as_mut() {
            removal.export_task = task;
        }
        cx.notify();
        true
    }

    /// Land a recovery-file export for `id`. Public so tests drive it.
    pub fn land_export(
        &mut self,
        id: &str,
        res: Result<PathBuf, AppError>,
        cx: &mut Context<Self>,
    ) {
        let Some(removal) = self.removal.as_mut() else {
            return;
        };
        if removal.backend != id {
            return;
        }
        removal.export_task = None;
        removal.export = match res {
            Ok(path) => ExportState::Saved(path),
            Err(e) => ExportState::Failed(e),
        };
        cx.notify();
    }

    /// The removal's state of the recovery file (test accessor).
    pub fn export_state(&self) -> Option<&ExportState> {
        self.removal.as_ref().map(|r| &r.export)
    }

    /// The removal panel for `backend`'s detail, while one stands for it.
    pub(super) fn removal_panel(
        &self,
        backend: &BackendInfo,
        cx: &Context<Self>,
    ) -> Option<gpui::AnyElement> {
        let removal = self.removal.as_ref().filter(|r| r.backend == backend.id)?;
        let theme = cx.theme();
        let base = format!("settings/backends/{}/removal", backend.id);
        let name = backend.display_name.clone();
        let panel = match &removal.state {
            RemovalState::Checking => v_flex().child(
                div()
                    .text_sm()
                    .italic()
                    .text_color(theme.muted_foreground)
                    .child(readable(msg::backends_removal_checking(cx))),
            ),
            RemovalState::Failed(e) => {
                let message = refusal_text(e, cx);
                v_flex()
                    .gap_2()
                    .child(
                        div()
                            .id(SharedString::from(format!("{base}/error")))
                            .probe(format!("{base}/error"), gpui::Role::Alert, message.clone())
                            .text_sm()
                            .text_color(theme.danger)
                            .child(message),
                    )
                    .child(
                        h_flex().child(
                            quiet_verb(
                                SharedString::from(format!("removal-cancel-{}", backend.id)),
                                msg::backends_cancel(cx),
                                cx,
                            )
                            .probe(
                                format!("{base}/cancel"),
                                gpui::Role::Button,
                                msg::backends_removal_cancel_name(cx, name.clone()),
                            )
                            .on_click(
                                cx.listener(|this, _, window, cx| this.cancel_removal(window, cx)),
                            ),
                        ),
                    )
            }
            RemovalState::Held(holdings) => {
                let mut col = v_flex()
                    .gap_2()
                    .child(
                        div()
                            .font_medium()
                            .text_color(theme.danger)
                            .child(readable(msg::backends_removal_title(cx, name.clone()))),
                    )
                    .child(
                        div()
                            .text_sm()
                            .child(readable(msg::backends_removal_body(cx, backend.id.clone()))),
                    );
                let mut list = v_flex().gap_0p5().pl_3();
                for (i, phrase) in holdings_phrases(holdings, cx).into_iter().enumerate() {
                    list = list.child(
                        div()
                            .id(SharedString::from(format!("{base}/holding/{i}")))
                            .probe(
                                format!("{base}/holding/{i}"),
                                gpui::Role::Label,
                                phrase.clone(),
                            )
                            .text_sm()
                            .child(SharedString::from(format!("· {phrase}"))),
                    );
                }
                col = col.child(list);
                if holdings.account {
                    col = col.child(self.export_row(removal, &base, cx));
                }
                col.child(
                    h_flex()
                        .gap_3()
                        .pt_1()
                        .items_center()
                        .child(
                            div()
                                .id(SharedString::from(format!("{base}/confirm-wrap")))
                                .probe(
                                    format!("{base}/confirm"),
                                    gpui::Role::Button,
                                    msg::backends_removal_confirm_name(cx, name.clone()),
                                )
                                .on_click(cx.listener(|this, _, window, cx| {
                                    this.confirm_removal_keeping_holdings(window, cx)
                                }))
                                .child(
                                    Button::new(SharedString::from(format!(
                                        "removal-confirm-{}",
                                        backend.id
                                    )))
                                    .role(RoleOverride::Presentational)
                                    .danger()
                                    .small()
                                    .label(msg::backends_removal_confirm(cx))
                                    .tab_stop(false),
                                ),
                        )
                        .child(
                            quiet_verb(
                                SharedString::from(format!("removal-cancel-{}", backend.id)),
                                msg::backends_removal_keep(cx),
                                cx,
                            )
                            .probe(
                                format!("{base}/cancel"),
                                gpui::Role::Button,
                                msg::backends_removal_cancel_name(cx, name.clone()),
                            )
                            .on_click(
                                cx.listener(|this, _, window, cx| this.cancel_removal(window, cx)),
                            ),
                        ),
                )
            }
        };
        Some(
            div()
                .id(SharedString::from(base.clone()))
                .track_focus(&self.row_focus.slot(REMOVAL_KEY, cx))
                .probe(
                    base,
                    gpui::Role::Group,
                    msg::backends_removal_name(cx, name),
                )
                .w_full()
                .px_3()
                .py_3()
                .rounded_md()
                .bg(theme.danger.opacity(0.06))
                .child(panel)
                .into_any_element(),
        )
    }

    /// The recovery-file row: the verb, then where it was saved or why not.
    fn export_row(&self, removal: &Removal, base: &str, cx: &Context<Self>) -> gpui::AnyElement {
        let theme = cx.theme();
        let row = h_flex().gap_3().items_baseline().flex_wrap();
        let row = match &removal.export {
            ExportState::Saving => row.child(
                div()
                    .text_sm()
                    .italic()
                    .text_color(theme.muted_foreground)
                    .child(readable(msg::backends_removal_saving(cx))),
            ),
            ExportState::Saved(path) => {
                let line = msg::backends_removal_saved(cx, path.display().to_string());
                row.child(
                    div()
                        .id(SharedString::from(format!("{base}/export/saved")))
                        .probe(
                            format!("{base}/export/saved"),
                            gpui::Role::Label,
                            line.clone(),
                        )
                        .text_sm()
                        .text_color(theme.muted_foreground)
                        .child(line),
                )
            }
            state => {
                let row = row.child(
                    div()
                        .track_focus(&self.row_focus.slot(EXPORT_KEY, cx))
                        .child(
                            quiet_verb(
                                SharedString::from(format!("removal-export-{}", removal.backend)),
                                msg::backends_removal_export(cx),
                                cx,
                            )
                            .probe(
                                format!("{base}/export"),
                                gpui::Role::Button,
                                msg::backends_removal_export_name(cx),
                            )
                            .on_click(cx.listener(
                                |this, _, window, cx| this.export_recovery_file(window, cx),
                            )),
                        ),
                );
                if let ExportState::Failed(e) = state {
                    let message = refusal_text(e, cx);
                    row.child(
                        div()
                            .id(SharedString::from(format!("{base}/export/error")))
                            .probe(
                                format!("{base}/export/error"),
                                gpui::Role::Alert,
                                message.clone(),
                            )
                            .text_sm()
                            .text_color(theme.danger)
                            .child(message),
                    )
                } else {
                    row
                }
            }
        };
        row.into_any_element()
    }
}

/// The focus key the removal panel tracks.
const REMOVAL_KEY: &str = "removal-panel";
/// The focus key of the panel's recovery-file verb.
const EXPORT_KEY: &str = "removal-export";

/// What a gateway holds, one phrase per kind of thing, largest concern
/// first. Only what is there is said.
pub(super) fn holdings_phrases(h: &BackendHoldings, cx: &gpui::App) -> Vec<SharedString> {
    let mut out = Vec::new();
    if h.account {
        out.push(msg::backends_holding_account(cx));
    }
    if h.active_credits > 0 {
        out.push(msg::backends_holding_credits(
            cx,
            h.active_credits,
            crate::plans::format_credits(cx, h.active_credits),
        ));
    }
    if h.spending > 0 {
        out.push(msg::backends_holding_spending(cx, h.spending));
    }
    if h.pending_issuances > 0 {
        out.push(msg::backends_holding_issuances(cx, h.pending_issuances));
    }
    if h.wallet_rows > 0 {
        out.push(msg::backends_holding_history(cx, h.wallet_rows));
    }
    out
}
