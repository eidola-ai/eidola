//! The local backend's detail: what runs models on this computer, the models
//! added to it (each with its state and the verbs that state allows), what
//! detection found (grouped by where it was found), the folders detection
//! also looks in, and a download from a URL.
//!
//! **A model is offered once it is added**, and an added model's file is held
//! to the hash it was accepted with: a changed file shows both hashes and
//! waits for Accept, a missing one waits for its file or a Forget. Delete is
//! offered only for a file Eidola keeps (`LocalModelOrigin::Managed`); every
//! other file is the reader's and is never removed here.
//!
//! Detection runs when this detail opens and when the reader asks — never in
//! the background.
//!
//! Every verb that unmounts itself (most of them: the row moves to another
//! state with other verbs, or goes) asks whether its row held the keyboard
//! and, if it did, hands it to the page.

use eidola_app_core::error::AppError;
use eidola_app_core::{
    BackendInfo, DetectedLocalModel, LocalModelFailure, LocalModelInfo, LocalModelIntegrity,
    LocalModelOrigin, LocalModelSource, LocalModelSpec, LocalModelStatus,
};
use gpui::{
    App, Context, InteractiveElement, IntoElement, ParentElement, SharedString,
    StatefulInteractiveElement, Styled, Window, div, prelude::FluentBuilder, px,
};
use gpui_component::{ActiveTheme, StyledExt, h_flex, input::Input, v_flex};

use super::{
    BackendsSettingsView, fmt_size, quiet_verb, refusal_text, short_hash, subsection_header,
};
use crate::i18n::msg;
use crate::loadable::Loadable;
use crate::probe::{Probe as _, readable};
use crate::stores::{LocalModelsStore, LocalOp};

const INSTALLED: &str = "settings/backends/local/installed";

/// The focus key of whichever retry the models read paints.
const STATE_RETRY_KEY: &str = "local-state-retry";
/// The focus key of whichever retry detection paints.
const DETECT_RETRY_KEY: &str = "local-detect-retry";
/// The focus key of the folders' Add verb.
const FOLDER_ADD_KEY: &str = "local-folder-add";

impl BackendsSettingsView {
    /// Run one verb on a model row, handing the keyboard back when the row
    /// held it — the verb's own element does not survive the state it moves
    /// the row to.
    pub fn act_on_model(
        &mut self,
        id: &str,
        window: &mut Window,
        cx: &mut Context<Self>,
        verb: impl FnOnce(&mut LocalModelsStore, String, &mut Context<LocalModelsStore>),
    ) {
        let held = self.row_focus(id, cx).contains_focused(window, cx);
        let id = id.to_string();
        self.local_models.update(cx, |s, cx| verb(s, id, cx));
        self.hand_back_focus(held, window, cx);
        cx.notify();
    }

    /// Re-run the download a failed row remembers.
    ///
    /// **Its own button does not survive this**: the download starts, the bus
    /// re-reads, and the row comes back as a downloading one whose single verb
    /// is Cancel — so Retry unmounts under the keyboard exactly as Dismiss does,
    /// and owes the same handback.
    pub fn retry_failed_download(
        &mut self,
        id: &str,
        url: String,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        // Re-entry while this URL's transfer is being started does nothing:
        // `LocalModelsStore::download` is where that is decided, for every door
        // at once. Asked here too so the *press* has no effects of its own —
        // the handback below would otherwise move a reader who is standing on
        // this row for an activation that started nothing.
        if self.local_models.read(cx).download_pending(&url) {
            return;
        }
        // And only from a row that still offers it: the press answers to the
        // predicate the render paints Retry by.
        let offers_retry = self
            .local_models
            .read(cx)
            .models()
            .iter()
            .any(|m| m.id == id && failed_download_row(m));
        if !offers_retry {
            return;
        }
        let held = self.row_focus(id, cx).contains_focused(window, cx);
        self.local_models.update(cx, |s, cx| s.download(url, cx));
        self.hand_back_focus(held, window, cx);
        cx.notify();
    }

    /// Forget a standing download failure — which takes the row with it, since
    /// the failure was the whole of it.
    pub fn dismiss_failed_download(
        &mut self,
        id: &str,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        let held = self.row_focus(id, cx).contains_focused(window, cx);
        self.local_models
            .update(cx, |s, cx| s.dismiss_failure(id.to_string(), cx));
        // The row is gone; nothing should keep a handle for it alive.
        self.row_focus.borrow_mut().remove(id);
        self.hand_back_focus(held, window, cx);
    }

    /// Start downloading whatever URL is in the paste field.
    ///
    /// A door onto `LocalModelsStore::download` that needs no pending state of
    /// its own: the field is cleared on submit, so this row never stands as a
    /// second live control over a URL it just handed off.
    pub fn submit_url(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let url = self.url_state.read(cx).value().trim().to_string();
        if url.is_empty() {
            return;
        }
        self.local_models.update(cx, |s, cx| s.download(url, cx));
        let url_state = self.url_state.clone();
        url_state.update(cx, |s, cx| s.set_value("", window, cx));
    }

    /// Look for models on this machine.
    pub fn find_local_models(&mut self, cx: &mut Context<Self>) {
        self.local_models.update(cx, |s, cx| s.scan(cx));
    }

    /// Look again from a door that unmounts itself (the verb becomes
    /// "Looking…", a failure's retry goes with the failure).
    fn find_from(&mut self, key: &str, window: &mut Window, cx: &mut Context<Self>) {
        let held = self.row_focus(key, cx).contains_focused(window, cx);
        self.find_local_models(cx);
        self.hand_back_focus(held, window, cx);
    }

    /// Add one detected model.
    pub fn add_detected(
        &mut self,
        spec: LocalModelSpec,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        let key = found_key(&spec);
        let held = self.row_focus(&key, cx).contains_focused(window, cx);
        self.local_models.update(cx, |s, cx| s.add(spec, cx));
        self.hand_back_focus(held, window, cx);
        cx.notify();
    }

    /// Add the folder in the folder field. Cleared once handed off; a refusal
    /// stands under the folders.
    ///
    /// **Add does not survive its own press**: while the write is out the verb
    /// stands aside for "Saving…", so a press from it hands the keyboard to the
    /// page. Enter in the field leaves the field standing, and a submit that
    /// started nothing (an empty field, a store with no core) replaces nothing.
    pub fn submit_folder(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        self.press_unmounting(FOLDER_ADD_KEY, window, cx, |this, window, cx| {
            let path = this.folder_state.read(cx).value().trim().to_string();
            if path.is_empty() {
                return false;
            }
            this.local_models.update(cx, |s, cx| s.add_folder(path, cx));
            let folder_state = this.folder_state.clone();
            folder_state.update(cx, |s, cx| s.set_value("", window, cx));
            this.local_models.read(cx).folder_op_pending()
        });
    }

    /// Test seam: the handle the folders' Add verb tracks, once painted.
    #[doc(hidden)]
    pub fn folder_add_focus_for_test(&self) -> Option<gpui::FocusHandle> {
        self.row_focus.borrow().get(FOLDER_ADD_KEY).cloned()
    }

    /// Test seam: the folder path field.
    #[doc(hidden)]
    pub fn folder_input_for_test(&self) -> gpui::Entity<gpui_component::input::InputState> {
        self.folder_state.clone()
    }

    /// Stop detection looking in one folder. Its row goes with it.
    pub fn remove_folder(&mut self, path: String, window: &mut Window, cx: &mut Context<Self>) {
        let key = folder_key(&path);
        let held = self.row_focus(&key, cx).contains_focused(window, cx);
        self.local_models
            .update(cx, |s, cx| s.remove_folder(path, cx));
        self.hand_back_focus(held, window, cx);
        cx.notify();
    }

    /// Acknowledge one local refusal, from the × inside the band it takes
    /// away.
    pub fn dismiss_local_error(
        &mut self,
        op: &LocalOp,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        let held = self
            .row_focus(&local_band_key(op), cx)
            .contains_focused(window, cx);
        self.local_models
            .update(cx, |s, cx| s.clear_op_error(op, cx));
        self.hand_back_focus(held, window, cx);
        cx.notify();
    }

    /// Read the local models again, from a failure panel or a stale strip.
    pub fn retry_local_state(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let held = self
            .row_focus(STATE_RETRY_KEY, cx)
            .contains_focused(window, cx);
        self.local_models.update(cx, |s, cx| s.refresh(cx));
        self.hand_back_focus(held, window, cx);
        cx.notify();
    }

    // -- The detail ------------------------------------------------------------

    pub(super) fn local_detail(
        &self,
        backend: &BackendInfo,
        cx: &Context<Self>,
    ) -> Vec<gpui::AnyElement> {
        let theme = cx.theme();
        let store = self.local_models.read(cx);
        let mut out: Vec<gpui::AnyElement> = Vec::new();
        out.push(self.backend_header(backend, msg::backends_local_subtitle(cx), false, cx));
        out.push(
            div()
                .text_xs()
                .text_color(theme.muted_foreground)
                .child(readable(match store.engine_path() {
                    Some(p) => msg::backends_local_engine(cx, p),
                    None => msg::backends_local_no_engine(cx),
                }))
                .into_any_element(),
        );

        // -- Added models ------------------------------------------------------
        out.push(subsection_header(msg::backends_local_added(cx), cx).into_any_element());
        match store.state() {
            Loadable::Failed { error, prior: None } => {
                out.push(
                    div()
                        .w_full()
                        .track_focus(&self.row_focus(STATE_RETRY_KEY, cx).tab_stop(false))
                        .child(crate::participants::load_error_panel(
                            "settings/backends/local/retry",
                            msg::backends_local_load_failed(cx),
                            &crate::error_copy::text(error, cx),
                            msg::backends_retry(cx),
                            cx,
                            cx.listener(|this, _, window, cx| this.retry_local_state(window, cx)),
                        ))
                        .into_any_element(),
                );
            }
            Loadable::NotLoaded | Loadable::Loading => out.push(
                div()
                    .text_sm()
                    .text_color(theme.muted_foreground)
                    .child(readable(msg::backends_local_loading(cx)))
                    .into_any_element(),
            ),
            Loadable::Loaded { .. } | Loadable::Failed { prior: Some(_), .. } => {
                let models = store.models();
                if models.is_empty() {
                    out.push(
                        div()
                            .id("local-none")
                            .probe(
                                "settings/backends/local/none",
                                gpui::Role::Label,
                                msg::backends_local_none(cx),
                            )
                            .text_sm()
                            .text_color(theme.muted_foreground)
                            .child(msg::backends_local_none(cx))
                            .into_any_element(),
                    );
                } else {
                    let mut list = v_flex().w_full();
                    for (idx, model) in models.iter().enumerate() {
                        list = list.child(self.model_row(idx, model, store, cx));
                    }
                    out.push(list.into_any_element());
                }
                if store.state().error().is_some() {
                    out.push(self.stale_strip(
                        "settings/backends/local/stale",
                        STATE_RETRY_KEY,
                        |this, window, cx| this.retry_local_state(window, cx),
                        cx,
                    ));
                }
            }
        }

        // -- On this computer --------------------------------------------------
        out.extend(self.detected_section(store, cx));

        // -- Folders -----------------------------------------------------------
        if let Some(state) = store.state().value() {
            out.extend(self.folders_section(&state.folders, store, cx));
        }

        // -- From a URL --------------------------------------------------------
        out.extend(self.url_section(store, cx));
        out
    }

    /// One added model (or a download, an add or a failure that has no row
    /// yet): its name and size, where it came from, its state, the verbs that
    /// state allows, a progress bar while bytes move, and any error.
    fn model_row(
        &self,
        idx: usize,
        model: &LocalModelInfo,
        store: &LocalModelsStore,
        cx: &Context<Self>,
    ) -> gpui::AnyElement {
        let theme = cx.theme();
        let id = model.id.clone();
        let name = model.display_name.clone();
        let managed = model.origin == LocalModelOrigin::Managed;
        let failed_download = failed_download_row(model);
        let base = format!("{INSTALLED}/{idx}");

        let (status_text, progress, tone) = model_state(model, failed_download, cx);

        let verb =
            |slug: &str,
             label: SharedString,
             aria: SharedString,
             act: fn(&mut LocalModelsStore, String, &mut Context<LocalModelsStore>)| {
                let id = id.clone();
                quiet_verb(
                    SharedString::from(format!("model-{slug}-{}", model.id)),
                    label,
                    cx,
                )
                .on_click(
                    cx.listener(move |this, _, window, cx| this.act_on_model(&id, window, cx, act)),
                )
                .probe(format!("{base}/{slug}"), gpui::Role::Button, aria)
            };

        let mut verbs = h_flex().gap_3().flex_none().flex_wrap();
        match &model.status {
            LocalModelStatus::Downloading { .. } => {
                if managed {
                    verbs = verbs.child(verb(
                        "cancel",
                        msg::backends_cancel(cx),
                        msg::backends_local_cancel_name(cx, name.clone()),
                        |s, id, cx| s.cancel_download(id, cx),
                    ));
                }
            }
            LocalModelStatus::Available if failed_download => {
                if let Some(url) = model.source_url.clone() {
                    if store.download_pending(&url) {
                        // The transfer is being started: a press would do
                        // nothing, so the slot says what is happening instead
                        // (no id, no probe, not a tab stop).
                        verbs = verbs.child(
                            div()
                                .flex_none()
                                .text_sm()
                                .italic()
                                .text_color(theme.muted_foreground)
                                .child(readable(msg::local_model_retry_starting(cx))),
                        );
                    } else {
                        let id_r = id.clone();
                        verbs = verbs.child(
                            quiet_verb(
                                SharedString::from(format!("model-retry-{id}")),
                                msg::local_model_retry(cx),
                                cx,
                            )
                            .on_click(cx.listener(move |this, _, window, cx| {
                                this.retry_failed_download(&id_r, url.clone(), window, cx);
                            }))
                            .probe(
                                format!("{base}/retry"),
                                gpui::Role::Button,
                                msg::local_model_retry_label(cx, name.clone()),
                            ),
                        );
                    }
                }
                let id_x = id.clone();
                verbs = verbs.child(
                    quiet_verb(
                        SharedString::from(format!("model-dismiss-{id}")),
                        msg::local_model_dismiss(cx),
                        cx,
                    )
                    .on_click(cx.listener(move |this, _, window, cx| {
                        this.dismiss_failed_download(&id_x, window, cx);
                    }))
                    .probe(
                        format!("{base}/dismiss"),
                        gpui::Role::Button,
                        msg::local_model_dismiss_label(cx, name.clone()),
                    ),
                );
            }
            LocalModelStatus::Available => match &model.integrity {
                Some(LocalModelIntegrity::Changed { .. }) => {
                    verbs = verbs
                        .child(verb(
                            "accept",
                            msg::backends_local_accept(cx),
                            msg::backends_local_accept_name(cx, name.clone()),
                            |s, id, cx| s.accept_change(id, cx),
                        ))
                        .child(verb(
                            "verify",
                            msg::backends_local_verify(cx),
                            msg::backends_local_verify_name(cx, name.clone()),
                            |s, id, cx| s.verify(id, cx),
                        ))
                        .child(verb(
                            "forget",
                            msg::backends_local_forget(cx),
                            msg::backends_local_forget_name(cx, name.clone()),
                            |s, id, cx| s.forget(id, cx),
                        ));
                    if managed {
                        verbs = verbs.child(verb(
                            "delete",
                            msg::backends_local_delete(cx),
                            msg::backends_local_delete_name(cx, name.clone()),
                            |s, id, cx| s.delete(id, cx),
                        ));
                    }
                }
                Some(LocalModelIntegrity::Missing) => {
                    verbs = verbs.child(verb(
                        "forget",
                        msg::backends_local_forget(cx),
                        msg::backends_local_forget_name(cx, name.clone()),
                        |s, id, cx| s.forget(id, cx),
                    ));
                }
                _ => {
                    verbs = verbs
                        .child(verb(
                            "load",
                            msg::backends_local_load(cx),
                            msg::backends_local_load_name(cx, name.clone()),
                            |s, id, cx| s.load(id, cx),
                        ))
                        .child(verb(
                            "verify",
                            msg::backends_local_verify(cx),
                            msg::backends_local_verify_name(cx, name.clone()),
                            |s, id, cx| s.verify(id, cx),
                        ))
                        .child(verb(
                            "forget",
                            msg::backends_local_forget(cx),
                            msg::backends_local_forget_name(cx, name.clone()),
                            |s, id, cx| s.forget(id, cx),
                        ));
                    if managed {
                        verbs = verbs.child(verb(
                            "delete",
                            msg::backends_local_delete(cx),
                            msg::backends_local_delete_name(cx, name.clone()),
                            |s, id, cx| s.delete(id, cx),
                        ));
                    }
                }
            },
            LocalModelStatus::Hashing { .. } | LocalModelStatus::Loading => {}
            LocalModelStatus::Loaded { pinned, .. } => {
                // Pin protects the engine from *automatic* (LRU) unloading
                // when another model needs the memory; the manual Unload verb
                // stays available either way. Pin keeps its element (only its
                // words change), so it needs no handback.
                let pinned = *pinned;
                let id_p = id.clone();
                verbs = verbs
                    .child(
                        quiet_verb(
                            SharedString::from(format!("model-pin-{id}")),
                            if pinned {
                                msg::backends_local_unpin(cx)
                            } else {
                                msg::backends_local_pin(cx)
                            },
                            cx,
                        )
                        .on_click(cx.listener(move |this, _, _, cx| {
                            this.local_models
                                .update(cx, |s, cx| s.set_pinned(id_p.clone(), !pinned, cx));
                        }))
                        .probe(
                            format!("{base}/pin"),
                            gpui::Role::Button,
                            if pinned {
                                msg::backends_local_unpin_name(cx, name.clone())
                            } else {
                                msg::backends_local_pin_name(cx, name.clone())
                            },
                        ),
                    )
                    .child(verb(
                        "unload",
                        msg::backends_local_unload(cx),
                        msg::backends_local_unload_name(cx, name.clone()),
                        |s, id, cx| s.unload(id, cx),
                    ));
            }
        }

        let mut row = v_flex()
            // The row is the subtree a verb's handback asks about: its verbs
            // are the only tab stops in it. Tracked (focusable), never a stop.
            .track_focus(&self.row_focus(&id, cx))
            .w_full()
            .py_2()
            .gap_0p5()
            .when(idx > 0, |r| r.border_t_1().border_color(theme.border))
            .child(
                h_flex()
                    .w_full()
                    .gap_4()
                    .items_baseline()
                    .child(
                        h_flex()
                            .gap_2()
                            .items_baseline()
                            .flex_1()
                            .min_w_0()
                            .child(gpui::text!(
                                id = SharedString::from(format!("model-name-{id}")),
                                name.clone()
                            ))
                            .children(model.size_bytes.map(|size| {
                                div().text_sm().text_color(theme.muted_foreground).child(
                                    gpui::text!(
                                        id = SharedString::from(format!("model-size-{id}")),
                                        fmt_size(size, cx)
                                    ),
                                )
                            })),
                    )
                    .child(verbs),
            )
            .when_some(origin_line(model, cx), |r, line| {
                r.child(
                    div()
                        .text_xs()
                        .truncate()
                        .text_color(theme.muted_foreground.opacity(0.8))
                        .child(gpui::text!(
                            id = SharedString::from(format!("model-origin-{id}")),
                            line
                        )),
                )
            })
            .child(
                div()
                    .id(SharedString::from(format!("model-state-{id}")))
                    .probe(
                        format!("{base}/state"),
                        gpui::Role::Label,
                        status_text.clone(),
                    )
                    .text_sm()
                    .text_color(match tone {
                        Tone::Quiet => theme.muted_foreground,
                        Tone::Live => theme.link,
                        Tone::Warning => theme.warning,
                        Tone::Danger => theme.danger,
                    })
                    .child(status_text),
            );

        // A changed file shows the hash it was accepted with and the one it
        // has now, short in the name and whole in the value.
        if let (Some(LocalModelIntegrity::Changed { found_sha256 }), Some(accepted)) =
            (&model.integrity, &model.sha256)
        {
            for (slug, hash, line) in [
                (
                    "accepted",
                    accepted.clone(),
                    msg::backends_local_accepted_hash(cx, short_hash(accepted)),
                ),
                (
                    "found",
                    found_sha256.clone(),
                    msg::backends_local_found_hash(cx, short_hash(found_sha256)),
                ),
            ] {
                row = row.child(
                    div()
                        .id(SharedString::from(format!("model-{slug}-hash-{id}")))
                        .probe_value(
                            format!("{base}/{slug}"),
                            gpui::Role::Label,
                            line.clone(),
                            hash,
                        )
                        .text_xs()
                        .font_family("Menlo")
                        .text_color(theme.muted_foreground)
                        .child(line),
                );
            }
        }

        if let Some(fraction) = progress {
            row = row.child(
                div()
                    .mt_1()
                    .w_full()
                    .h(px(3.))
                    .rounded_full()
                    .bg(theme.muted)
                    .child(
                        div()
                            .h_full()
                            .rounded_full()
                            .bg(theme.link)
                            .w(gpui::relative(fraction.clamp(0.0, 1.0))),
                    ),
            );
        }

        if let Some(failed) = failure_text(model, cx) {
            row = row.child(
                div()
                    .id(SharedString::from(format!("model-error-{id}")))
                    .probe(format!("{base}/error"), gpui::Role::Alert, failed.clone())
                    .text_sm()
                    .text_color(theme.danger)
                    .child(failed),
            );
        }

        // A refused verb on this row, or a refused download of what it
        // remembers — two controls, so two bands that can stand together,
        // each under a name (and so an element id) of its own.
        let mut ops = vec![(LocalOp::Model(id.clone()), format!("{base}/refused"))];
        if let Some(url) = &model.source_url {
            ops.push((
                LocalOp::Download(LocalModelsStore::download_key(url)),
                format!("{base}/download/refused"),
            ));
        }
        for (op, probe_name) in ops {
            if let Some(band) = self.local_band(&op, &probe_name, name.clone().into(), cx) {
                row = row.child(div().pt_1().child(band));
            }
        }
        row.into_any_element()
    }

    /// What detection found, grouped by where it was found, with Add on each
    /// file not yet added.
    fn detected_section(
        &self,
        store: &LocalModelsStore,
        cx: &Context<Self>,
    ) -> Vec<gpui::AnyElement> {
        let theme = cx.theme();
        let mut out: Vec<gpui::AnyElement> = Vec::new();
        let looking = matches!(store.detected(), Loadable::Loading)
            || matches!(store.detected(), Loadable::Loaded { stale: true, .. });
        out.push(
            h_flex()
                .w_full()
                .gap_4()
                .items_baseline()
                .child(subsection_header(msg::backends_local_detected(cx), cx))
                .child(div().flex_1())
                .child(if looking {
                    div()
                        .text_sm()
                        .italic()
                        .text_color(theme.muted_foreground)
                        .child(readable(msg::backends_local_looking(cx)))
                        .into_any_element()
                } else {
                    div()
                        .track_focus(&self.row_focus("local-find", cx))
                        .child(
                            quiet_verb(
                                "models-find",
                                if store.detected().has_value() {
                                    msg::backends_local_find_again(cx)
                                } else {
                                    msg::backends_local_find(cx)
                                },
                                cx,
                            )
                            .on_click(cx.listener(|this, _, window, cx| {
                                this.find_from("local-find", window, cx)
                            }))
                            .probe(
                                "settings/backends/local/find",
                                gpui::Role::Button,
                                msg::backends_local_find_name(cx),
                            ),
                        )
                        .into_any_element()
                })
                .into_any_element(),
        );
        out.push(
            div()
                .text_xs()
                .text_color(theme.muted_foreground.opacity(0.8))
                .child(readable(msg::backends_local_detected_lead(cx)))
                .into_any_element(),
        );

        let found: &[DetectedLocalModel] = match store.detected() {
            Loadable::NotLoaded | Loadable::Loading => return out,
            Loadable::Failed { error, prior: None } => {
                out.push(self.detect_failure(error, cx));
                return out;
            }
            Loadable::Failed {
                error,
                prior: Some(prior),
            } => {
                out.push(self.detect_failure(error, cx));
                prior
            }
            Loadable::Loaded { value, .. } => value,
        };
        if found.is_empty() {
            out.push(
                div()
                    .text_sm()
                    .text_color(theme.muted_foreground)
                    .child(readable(msg::backends_local_detected_none(cx)))
                    .into_any_element(),
            );
            return out;
        }

        // Grouped by source, in a fixed order; the index in each probe name
        // counts across the whole listing so it names one file.
        let mut indexed: Vec<(usize, &DetectedLocalModel)> = found.iter().enumerate().collect();
        indexed.sort_by_key(|(i, f)| (source_rank(f.spec.source), *i));
        let mut current: Option<LocalModelSource> = None;
        let mut list = v_flex().w_full();
        for (idx, f) in indexed {
            if current != Some(f.spec.source) {
                current = Some(f.spec.source);
                list = list.child(
                    div()
                        .pt_2()
                        .pb_0p5()
                        .text_xs()
                        .font_medium()
                        .text_color(theme.muted_foreground)
                        .child(readable(source_label(f.spec.source, cx))),
                );
            }
            list = list.child(self.detected_row(idx, f, store, cx));
        }
        out.push(list.into_any_element());
        out
    }

    /// Detection's failure, with a way to ask again.
    fn detect_failure(&self, error: &AppError, cx: &Context<Self>) -> gpui::AnyElement {
        let theme = cx.theme();
        let failed =
            msg::backends_local_detect_failed(cx, crate::error_copy::text(error, cx).to_string());
        h_flex()
            .w_full()
            .gap_3()
            .items_baseline()
            .track_focus(&self.row_focus(DETECT_RETRY_KEY, cx))
            .child(
                div()
                    .id("local-detect-error")
                    .probe(
                        "settings/backends/local/find/error",
                        gpui::Role::Alert,
                        failed.clone(),
                    )
                    .flex_1()
                    .min_w_0()
                    .text_sm()
                    .text_color(theme.danger)
                    .child(failed),
            )
            .child(
                quiet_verb("models-find-retry", msg::backends_retry(cx), cx)
                    .on_click(cx.listener(|this, _, window, cx| {
                        this.find_from(DETECT_RETRY_KEY, window, cx)
                    }))
                    .probe(
                        "settings/backends/local/find/retry",
                        gpui::Role::Button,
                        msg::backends_local_find_name(cx),
                    ),
            )
            .into_any_element()
    }

    /// One detected file: its name, size and quantization, its path, and Add
    /// (or what it already is, or that it is being added).
    fn detected_row(
        &self,
        idx: usize,
        found: &DetectedLocalModel,
        store: &LocalModelsStore,
        cx: &Context<Self>,
    ) -> gpui::AnyElement {
        let theme = cx.theme();
        let key = found_key(&found.spec);
        let mut facts = vec![fmt_size(found.size_bytes, cx)];
        if let Some(q) = &found.quantization {
            facts.push(q.clone());
        }
        if let Some(a) = &found.architecture {
            facts.push(a.clone());
        }
        let action: gpui::AnyElement = if let Some(added) = &found.added_as {
            let said = msg::backends_local_added_as(cx, added.clone());
            div()
                .id(("detected-added", idx))
                .probe(
                    format!("settings/backends/local/found/{idx}/added"),
                    gpui::Role::Label,
                    said.clone(),
                )
                .text_sm()
                .text_color(theme.muted_foreground)
                .flex_none()
                .child(said)
                .into_any_element()
        } else if store.add_pending(&found.spec) {
            div()
                .text_sm()
                .italic()
                .text_color(theme.muted_foreground)
                .flex_none()
                .child(readable(msg::backends_local_adding(cx)))
                .into_any_element()
        } else {
            let spec = found.spec.clone();
            quiet_verb(("detected-add", idx), msg::backends_local_add(cx), cx)
                .on_click(cx.listener(move |this, _, window, cx| {
                    this.add_detected(spec.clone(), window, cx)
                }))
                .probe(
                    format!("settings/backends/local/found/{idx}/add"),
                    gpui::Role::Button,
                    msg::backends_local_add_name(cx, found.display_name.clone()),
                )
                .into_any_element()
        };
        facts.push(found.path.clone());
        let mut row = v_flex()
            .track_focus(&self.row_focus(&key, cx))
            .w_full()
            .py_1p5()
            .gap_0p5()
            .border_t_1()
            .border_color(theme.border.opacity(0.5))
            .child(
                h_flex()
                    .w_full()
                    .gap_4()
                    .items_baseline()
                    .child(div().flex_1().min_w_0().truncate().child(gpui::text!(
                        id = ("detected-name", idx),
                        found.display_name.clone()
                    )))
                    .child(action),
            )
            .child({
                // What the file is (size, quantization, architecture, path)
                // is said by this line alone — Add's name is only the
                // model's — so it is a node of its own, named for the file.
                let facts = SharedString::from(facts.join(" · "));
                div()
                    .id(("detected-facts", idx))
                    .probe_value(
                        format!("settings/backends/local/found/{idx}/file"),
                        gpui::Role::Label,
                        found.display_name.clone(),
                        facts.clone(),
                    )
                    .text_xs()
                    .truncate()
                    .text_color(theme.muted_foreground.opacity(0.8))
                    .child(facts)
            });
        if let Some(band) = self.local_band(
            &LocalOp::Add(LocalModelsStore::add_key(&found.spec)),
            &format!("settings/backends/local/found/{idx}/refused"),
            found.display_name.clone().into(),
            cx,
        ) {
            row = row.child(div().pt_1().child(band));
        }
        row.into_any_element()
    }

    /// The folders detection looks in beside the well-known places, each with
    /// Remove, and a field to add one.
    fn folders_section(
        &self,
        folders: &[String],
        store: &LocalModelsStore,
        cx: &Context<Self>,
    ) -> Vec<gpui::AnyElement> {
        let theme = cx.theme();
        let mut out: Vec<gpui::AnyElement> = Vec::new();
        out.push(subsection_header(msg::backends_local_folders(cx), cx).into_any_element());
        out.push(
            div()
                .text_xs()
                .text_color(theme.muted_foreground.opacity(0.8))
                .child(readable(msg::backends_local_folders_lead(cx)))
                .into_any_element(),
        );
        if !folders.is_empty() {
            let mut list = v_flex().w_full();
            for (i, path) in folders.iter().enumerate() {
                let p = path.clone();
                list = list.child(
                    h_flex()
                        .track_focus(&self.row_focus(&folder_key(path), cx))
                        .w_full()
                        .py_1()
                        .gap_4()
                        .items_baseline()
                        .child(
                            div()
                                .flex_1()
                                .min_w_0()
                                .truncate()
                                .text_sm()
                                .font_family("Menlo")
                                .child(readable(SharedString::from(path.clone()))),
                        )
                        .child(
                            quiet_verb(("folder-remove", i), msg::backends_remove(cx), cx)
                                .on_click(cx.listener(move |this, _, window, cx| {
                                    this.remove_folder(p.clone(), window, cx)
                                }))
                                .probe(
                                    format!("settings/backends/local/folders/{i}/remove"),
                                    gpui::Role::Button,
                                    msg::backends_local_folder_remove_name(cx, path.clone()),
                                ),
                        ),
                );
            }
            out.push(list.into_any_element());
        }
        let label = msg::backends_local_folder_path(cx);
        out.push(
            h_flex()
                .w_full()
                .gap_2()
                .items_center()
                .child(
                    div()
                        .id("folder-path-wrap")
                        .probe_bounds(
                            "settings/backends/local/folders/path",
                            gpui::Role::TextInput,
                            label.clone(),
                        )
                        .flex_1()
                        .min_w_0()
                        .child(
                            Input::new(&self.folder_state)
                                .aria_label(label)
                                .py(crate::theme::INPUT_PY),
                        ),
                )
                .child(if store.folder_op_pending() {
                    div()
                        .text_sm()
                        .italic()
                        .text_color(theme.muted_foreground)
                        .child(readable(msg::backends_local_folder_saving(cx)))
                        .into_any_element()
                } else {
                    div()
                        .track_focus(&self.row_focus(FOLDER_ADD_KEY, cx))
                        .child(
                            quiet_verb("folder-add", msg::backends_local_folder_add(cx), cx)
                                .on_click(
                                    cx.listener(|this, _, window, cx| {
                                        this.submit_folder(window, cx)
                                    }),
                                )
                                .probe(
                                    "settings/backends/local/folders/add",
                                    gpui::Role::Button,
                                    msg::backends_local_folder_add_name(cx),
                                ),
                        )
                        .into_any_element()
                })
                .into_any_element(),
        );
        if let Some(band) = self.local_band(
            &LocalOp::Folders,
            "settings/backends/local/folders/refused",
            msg::backends_local_folders(cx),
            cx,
        ) {
            out.push(band);
        }
        out
    }

    /// The paste-a-URL download, and the refusal of a download that no row
    /// remembers.
    fn url_section(&self, store: &LocalModelsStore, cx: &Context<Self>) -> Vec<gpui::AnyElement> {
        let theme = cx.theme();
        let mut out: Vec<gpui::AnyElement> = Vec::new();
        out.push(subsection_header(msg::backends_local_url_heading(cx), cx).into_any_element());
        out.push(
            div()
                .text_xs()
                .text_color(theme.muted_foreground.opacity(0.8))
                .child(readable(msg::backends_local_url_lead(cx)))
                .into_any_element(),
        );
        let label = msg::backends_local_url_name(cx);
        out.push(
            h_flex()
                .w_full()
                .gap_2()
                .items_center()
                .child(
                    div()
                        .id("models-url-wrap")
                        .probe_bounds(
                            "settings/backends/local/url",
                            gpui::Role::TextInput,
                            label.clone(),
                        )
                        .flex_1()
                        .min_w_0()
                        .child(
                            Input::new(&self.url_state)
                                .aria_label(label)
                                .py(crate::theme::INPUT_PY),
                        ),
                )
                .child(
                    quiet_verb("models-url-download", msg::backends_local_download(cx), cx)
                        .on_click(cx.listener(|this, _, window, cx| this.submit_url(window, cx)))
                        .probe(
                            "settings/backends/local/url/download",
                            gpui::Role::Button,
                            msg::backends_local_download_name(cx),
                        ),
                )
                .into_any_element(),
        );
        // A refused download whose transfer no row remembers stands here.
        // Several can stand at once (each URL is its own transfer), so each
        // is indexed among them, in the store's order: the probe name is the
        // band's element id, and two bands under one name would be one
        // element to gpui and one node to AT.
        let claimed: Vec<String> = store
            .models()
            .iter()
            .filter_map(|m| m.source_url.as_deref().map(LocalModelsStore::download_key))
            .collect();
        let unclaimed = store
            .download_refusals()
            .into_iter()
            .filter(|key| !claimed.contains(key));
        // Each is named for what was pasted, so two standing together are
        // two things a reader can tell apart, in the band and on its ×.
        for (i, key) in unclaimed.enumerate() {
            let subject = SharedString::from(LocalModelsStore::download_subject(&key).to_string());
            if let Some(band) = self.local_band(
                &LocalOp::Download(key),
                &format!("settings/backends/local/url/refused/{i}"),
                subject,
                cx,
            ) {
                out.push(band);
            }
        }
        out
    }

    /// A local refusal's band, beneath the control it was about.
    fn local_band(
        &self,
        op: &LocalOp,
        probe_name: &str,
        subject: SharedString,
        cx: &Context<Self>,
    ) -> Option<gpui::AnyElement> {
        let error = self.local_models.read(cx).op_error(op)?;
        let message = refusal_text(error, cx);
        let op = op.clone();
        Some(self.refusal_band(
            probe_name,
            &local_band_key(&op),
            subject,
            message,
            move |this, window, cx| this.dismiss_local_error(&op, window, cx),
            cx,
        ))
    }

    /// The quiet "couldn't refresh — retry" line over data still shown.
    fn stale_strip(
        &self,
        probe_name: &'static str,
        focus_key: &str,
        retry: impl Fn(&mut Self, &mut Window, &mut Context<Self>) + 'static,
        cx: &Context<Self>,
    ) -> gpui::AnyElement {
        let theme = cx.theme();
        div()
            .id(probe_name)
            .track_focus(&self.verb_focus(focus_key, cx))
            .probe(probe_name, gpui::Role::Button, msg::backends_stale(cx))
            .cursor_pointer()
            .text_xs()
            .text_color(theme.link)
            .hover(|s| s.text_color(theme.foreground))
            .child(msg::backends_stale(cx))
            .on_click(cx.listener(move |this, _, window, cx| retry(this, window, cx)))
            .into_any_element()
    }
}

/// How a row's state line is coloured.
#[derive(Clone, Copy)]
enum Tone {
    Quiet,
    Live,
    Warning,
    Danger,
}

/// A row's state, in words, with progress where bytes are moving.
fn model_state(
    model: &LocalModelInfo,
    failed_download: bool,
    cx: &App,
) -> (SharedString, Option<f32>, Tone) {
    match &model.status {
        LocalModelStatus::Downloading { received, total } => match total {
            Some(t) if *t > 0 => (
                msg::backends_local_state_downloading_of(
                    cx,
                    fmt_size(*received, cx),
                    fmt_size(*t, cx),
                ),
                Some((*received as f64 / *t as f64) as f32),
                Tone::Quiet,
            ),
            _ => (
                msg::backends_local_state_downloading(cx, fmt_size(*received, cx)),
                None,
                Tone::Quiet,
            ),
        },
        LocalModelStatus::Hashing { hashed, total } => (
            msg::backends_local_state_hashing(cx, fmt_size(*hashed, cx), fmt_size(*total, cx)),
            (*total > 0).then(|| (*hashed as f64 / *total as f64) as f32),
            Tone::Quiet,
        ),
        // The state, not the reason — the error line below carries why.
        LocalModelStatus::Available if failed_download => {
            (msg::local_model_not_downloaded(cx), None, Tone::Quiet)
        }
        LocalModelStatus::Available => match &model.integrity {
            Some(LocalModelIntegrity::Changed { .. }) => {
                (msg::backends_local_state_changed(cx), None, Tone::Warning)
            }
            Some(LocalModelIntegrity::Missing) => (
                msg::backends_local_state_missing(
                    cx,
                    model
                        .path
                        .clone()
                        .unwrap_or_else(|| model.file_name.clone()),
                ),
                None,
                Tone::Danger,
            ),
            Some(LocalModelIntegrity::Unverified) => {
                (msg::backends_local_state_unverified(cx), None, Tone::Quiet)
            }
            _ => (msg::backends_local_state_available(cx), None, Tone::Quiet),
        },
        LocalModelStatus::Loading => (msg::backends_local_state_loading(cx), None, Tone::Quiet),
        LocalModelStatus::Loaded { port, pinned, .. } => (
            if *pinned {
                msg::backends_local_state_loaded_pinned(cx, port.to_string())
            } else {
                msg::backends_local_state_loaded(cx, port.to_string())
            },
            None,
            Tone::Live,
        ),
    }
}

/// Where an added model came from, and where its file is.
fn origin_line(model: &LocalModelInfo, cx: &App) -> Option<SharedString> {
    let spec = model.spec.as_ref()?;
    let place = model.path.clone().unwrap_or_else(|| spec.locator.clone());
    Some(msg::backends_local_origin(
        cx,
        source_label(spec.source, cx).to_string(),
        place,
    ))
}

/// The order detection's groups are listed in.
fn source_rank(source: LocalModelSource) -> u8 {
    match source {
        LocalModelSource::Ollama => 0,
        LocalModelSource::LmStudio => 1,
        LocalModelSource::HuggingFace => 2,
        LocalModelSource::LlamaCppCache => 3,
        LocalModelSource::Folder => 4,
        LocalModelSource::File => 5,
        LocalModelSource::Store => 6,
        LocalModelSource::Download => 7,
    }
}

/// Where a model was found, as a group heading names it.
fn source_label(source: LocalModelSource, cx: &App) -> SharedString {
    match source {
        LocalModelSource::Download => msg::backends_local_source_download(cx),
        LocalModelSource::Store => msg::backends_local_source_store(cx),
        LocalModelSource::Ollama => msg::backends_local_source_ollama(cx),
        LocalModelSource::LmStudio => msg::backends_local_source_lmstudio(cx),
        LocalModelSource::HuggingFace => msg::backends_local_source_huggingface(cx),
        LocalModelSource::LlamaCppCache => msg::backends_local_source_llamacpp(cx),
        LocalModelSource::Folder => msg::backends_local_source_folder(cx),
        LocalModelSource::File => msg::backends_local_source_file(cx),
    }
}

/// The focus key a detected row tracks.
fn found_key(spec: &LocalModelSpec) -> String {
    format!("found:{}", LocalModelsStore::add_key(spec))
}

/// The focus key a folder row tracks.
fn folder_key(path: &str) -> String {
    format!("folder:{path}")
}

/// The focus key a local refusal's band tracks.
fn local_band_key(op: &LocalOp) -> String {
    format!("local-error:{op:?}")
}

/// The words for a model's last failed download or load, with what the system,
/// the server or the engine said quoted after them. Of an engine's output that
/// is its last line. A `last_error` that comes with no
/// [`LocalModelInfo::failure`] is quoted whole.
fn failure_text(model: &LocalModelInfo, cx: &App) -> Option<SharedString> {
    use LocalModelFailure as F;
    let last_line = |output: &str| {
        let line = output.lines().rev().find(|line| !line.trim().is_empty());
        line.map(|line| line.trim().to_string())
    };
    let (sentence, detail) = match (&model.failure, &model.last_error) {
        (Some(failure), _) => match failure {
            F::DownloadFailed { detail } => (
                msg::backends_local_failure_download(cx),
                Some(detail.clone()),
            ),
            F::DownloadRefused { status } => (
                msg::backends_local_failure_status(cx, status.to_string()),
                None,
            ),
            F::DownloadInterrupted { detail } => (
                msg::backends_local_failure_interrupted(cx),
                Some(detail.clone()),
            ),
            F::DownloadStalled { seconds } => (
                msg::backends_local_failure_stalled(cx, *seconds as i64),
                None,
            ),
            F::DownloadNotSaved { detail, .. } => {
                (msg::backends_local_failure_save(cx), Some(detail.clone()))
            }
            F::DownloadNameTaken { file_name } => (
                msg::backends_local_failure_name_taken(cx, file_name.clone()),
                None,
            ),
            F::DownloadNotAdded { detail } => (
                msg::backends_local_failure_not_added(cx),
                Some(detail.clone()),
            ),
            F::EngineNotStarted { detail } => {
                (msg::backends_local_failure_start(cx), Some(detail.clone()))
            }
            F::EngineExitedLoading { output, .. } => (
                msg::backends_local_failure_exited_loading(cx),
                last_line(output),
            ),
            F::EngineTimedOut { seconds, output } => (
                msg::backends_local_failure_timeout(cx, *seconds as i64),
                last_line(output),
            ),
            F::EngineExited { output, .. } => {
                (msg::backends_local_failure_exited(cx), last_line(output))
            }
            F::EngineUnguarded { .. } => (msg::backends_local_failure_unguarded(cx), None),
            F::EngineRefusedKey { .. } => (msg::backends_local_failure_key(cx), None),
        },
        (None, Some(said)) => (msg::error_local_model(cx), Some(said.trim().to_string())),
        (None, None) => return None,
    };
    Some(match detail.filter(|detail| !detail.is_empty()) {
        Some(detail) => msg::error_with_detail(cx, sentence.to_string(), detail),
        None => sentence,
    })
}

/// Whether this row is a **standing failure with nothing behind it** — the row
/// app-core synthesizes for a download that failed and left no file.
///
/// It is the one row whose verbs cannot be read off the status: `Available` is
/// also what an added idle file carries, so `on_disk` is the discriminator. A
/// failed download affords Retry (the download again) and Dismiss (the report
/// acknowledged), never Load or Delete, which have no file to act on.
///
/// Never an added model: one whose file went missing is `on_disk == false`
/// too, but it has a row to forget, and its integrity says so.
pub(super) fn failed_download_row(model: &LocalModelInfo) -> bool {
    model.integrity.is_none()
        && !model.on_disk
        && model.last_error.is_some()
        && matches!(model.status, LocalModelStatus::Available)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn row(
        on_disk: bool,
        last_error: Option<&str>,
        status: LocalModelStatus,
        integrity: Option<LocalModelIntegrity>,
    ) -> LocalModelInfo {
        LocalModelInfo {
            id: "ghost@local".into(),
            slug: "ghost".into(),
            display_name: "Ghost".into(),
            file_name: "ghost.gguf".into(),
            size_bytes: None,
            source_url: None,
            status,
            last_error: last_error.map(str::to_string),
            failure: None,
            on_disk,
            spec: None,
            origin: LocalModelOrigin::Managed,
            path: None,
            sha256: None,
            integrity,
        }
    }

    #[test]
    fn only_an_error_with_no_model_behind_it_reads_as_a_failed_download() {
        // The case itself.
        assert!(failed_download_row(&row(
            false,
            Some("HTTP 500"),
            LocalModelStatus::Available,
            None
        )));
        // An added model carrying a *load* failure is still a model: Load and
        // Delete both mean something there.
        assert!(!failed_download_row(&row(
            true,
            Some("engine exited"),
            LocalModelStatus::Available,
            Some(LocalModelIntegrity::Intact)
        )));
        // An added model whose file went missing has a row to forget.
        assert!(!failed_download_row(&row(
            false,
            Some("engine exited"),
            LocalModelStatus::Available,
            Some(LocalModelIntegrity::Missing)
        )));
        // Mid-download rows have no file either, and they afford Cancel.
        assert!(!failed_download_row(&row(
            false,
            Some("HTTP 500"),
            LocalModelStatus::Downloading {
                received: 1,
                total: None
            },
            None
        )));
    }

    #[test]
    fn detection_groups_in_a_fixed_order() {
        let mut sources = [
            LocalModelSource::File,
            LocalModelSource::Ollama,
            LocalModelSource::HuggingFace,
            LocalModelSource::Folder,
        ];
        sources.sort_by_key(|s| source_rank(*s));
        assert_eq!(
            sources,
            [
                LocalModelSource::Ollama,
                LocalModelSource::HuggingFace,
                LocalModelSource::Folder,
                LocalModelSource::File,
            ]
        );
    }
}
