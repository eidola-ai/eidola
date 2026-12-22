//! The **Space Templates** settings pane — the registry of templates a new
//! space is born from.
//!
//! A window-local lens over [`crate::stores::TemplatesStore`] (the registry,
//! refreshed on `Change::Templates`). Lists templates; creates / edits (title,
//! cascade limit, and the owned agent participants — the same field set as the
//! inspector's Participants section, via the shared `participants` helpers);
//! soft-removes; and sets the default (the template `New Space` / ⌘N
//! instantiates, written through `ConfigStore::set_default_template`).
//!
//! Template participant editing works on a **working copy** (`Vec<ParticipantDraft>`)
//! and saves the whole set through `AppCore::update_template` /
//! `create_template` (which replace the template's owned **agent** rows
//! atomically) — templates own those rows outright, so there is no
//! override/referenced fork here (that is a per-space concept). A template's
//! *referenced* globals (`SpaceTemplateInfo::referenced` — the shared "You" a
//! space→template projection carries) are listed **read-only**: they belong to
//! another surface, and no write path here touches them.
//!
//! The **router model** (task 22's may-decline router) is a template setting
//! copied into every space the template instantiates. Its default — `None`,
//! rendered "Off" — is a normal choice, not a degraded one; and because a
//! remote (`eidola`) router bills an inference on *every* post in those spaces,
//! the cost is stated inline under the row whenever a remote reference is
//! selected. It saves through the dedicated
//! `AppCore::set_template_router_model` (composed into `TemplatesStore::create`
//! / `update`), not through the create/update signatures.

use eidola_app_core::{NewTemplateParticipant, ReasoningEffort, SpaceTemplateInfo};
use gpui::{
    AppContext, Context, Entity, FocusHandle, InteractiveElement, IntoElement, ParentElement,
    Render, ScrollHandle, SharedString, StatefulInteractiveElement, Styled, Subscription, Window,
    div, prelude::FluentBuilder,
};
use gpui_component::{
    ActiveTheme, StyledExt, h_flex,
    input::{Input, InputState, Textarea, TextareaState},
    v_flex,
};

use crate::i18n::{fmt, msg};
use crate::participants::{
    CASCADE_LIMITS, DEFAULT_AGENT_SYSTEM_PROMPT, RouterField, cascade_stepper, error_banner,
    field_label, ghost_button, ghost_button_labeled, load_error_panel, model_display, model_field,
    name_field, notify_field, picker_value, quiet_line, reasoning_field, router_field,
    sync_placeholder,
};
use crate::probe::Probe as _;
use crate::space::display_name_for_participant;
use crate::stores::{ConfigStore, Stores, TemplatesStore};

/// The mandatory cost copy under a router row holding a **remote** reference.
/// A remote router bills an inference per post in every space this template
/// makes; an engine-served one is genuinely free (the zero-spend path). Always
/// visible, never a tooltip.
pub fn router_remote_cost_note(cx: &gpui::App) -> SharedString {
    msg::templates_router_cost(cx)
}

/// One agent participant being edited inside a template draft.
struct ParticipantDraft {
    label: Entity<InputState>,
    system_prompt: Entity<TextareaState>,
    model_ref: Option<String>,
    notify_policy: String,
    /// Kept as stored while the model offers no choice of it.
    reasoning_effort: Option<ReasoningEffort>,
}

/// Which model picker is open — at most one at a time (they share
/// `picker_scroll`).
#[derive(Clone, Copy, PartialEq, Eq)]
enum OpenPicker {
    Participant(usize),
    Router,
}

/// The in-progress template editor (create or edit).
struct TemplateDraft {
    /// `None` while creating a brand-new template.
    id: Option<String>,
    title: Entity<InputState>,
    /// Save was pressed over a blank name: the field says so.
    title_refused: bool,
    /// The editor subtree's focus handle — the handback asks containment of it
    /// (see [`TemplatesSettingsView::hand_back_focus`]).
    focus: FocusHandle,
    cascade_limit: i64,
    /// The may-decline router reference; `None` = Off (the default).
    router_model: Option<String>,
    /// What the router was when the draft opened — so a save writes the setting
    /// only when it actually moved (its setter is separate from
    /// `update_template` and emits its own `Change::Templates`).
    router_original: Option<String>,
    participants: Vec<ParticipantDraft>,
    /// The open model picker, if any.
    picker: Option<OpenPicker>,
}

pub struct TemplatesSettingsView {
    stores: Stores,
    templates_store: Entity<TemplatesStore>,
    config: Entity<ConfigStore>,
    draft: Option<TemplateDraft>,
    /// Tracks the open model-picker dropdown's own scroll (see the identical
    /// field on the inspector's Participants section) — one handle, reset to
    /// the top on each open, since at most one picker is open at a time.
    picker_scroll: ScrollHandle,
    /// Where the keyboard goes when the control or form holding it goes away —
    /// the pane's own root.
    focus_handle: FocusHandle,
    _subscriptions: Vec<Subscription>,
}

impl TemplatesSettingsView {
    pub fn new(stores: Stores, _window: &mut Window, cx: &mut Context<Self>) -> Self {
        let templates_store = stores.templates.clone();
        let config = stores.config.clone();
        templates_store.update(cx, |s, cx| s.refresh(cx));
        let mut subs = vec![
            cx.observe(&templates_store, |_, _, cx| cx.notify()),
            cx.observe(&config, |_, _, cx| cx.notify()),
        ];
        subs.push(cx.observe(&stores.backends, |_, _, cx| cx.notify()));
        subs.push(cx.observe(&stores.models, |_, _, cx| cx.notify()));
        subs.push(cx.observe(&stores.local_models, |_, _, cx| cx.notify()));
        Self {
            stores,
            templates_store,
            config,
            draft: None,
            picker_scroll: ScrollHandle::new(),
            focus_handle: cx.focus_handle(),
            _subscriptions: subs,
        }
    }

    fn templates(&self, cx: &gpui::App) -> Vec<SpaceTemplateInfo> {
        self.templates_store.read(cx).list().to_vec()
    }

    fn default_template_id(&self, cx: &gpui::App) -> Option<String> {
        self.config.read(cx).default_template()
    }

    /// Re-fetch the template registry (the Retry affordance on a failed load).
    pub fn retry_load(&mut self, cx: &mut Context<Self>) {
        self.templates_store.update(cx, |s, cx| s.refresh(cx));
        cx.notify();
    }

    // --- Test seams ------------------------------------------------------

    #[doc(hidden)]
    pub fn is_editing(&self) -> bool {
        self.draft.is_some()
    }

    #[doc(hidden)]
    pub fn editing_template_id(&self) -> Option<Option<String>> {
        self.draft.as_ref().map(|d| d.id.clone())
    }

    #[doc(hidden)]
    pub fn draft_title_state(&self) -> Option<Entity<InputState>> {
        self.draft.as_ref().map(|d| d.title.clone())
    }

    #[doc(hidden)]
    pub fn draft_cascade(&self) -> Option<i64> {
        self.draft.as_ref().map(|d| d.cascade_limit)
    }

    #[doc(hidden)]
    pub fn draft_participant_count(&self) -> Option<usize> {
        self.draft.as_ref().map(|d| d.participants.len())
    }

    /// The draft's router reference — outer `None` = not editing, inner `None`
    /// = Off.
    #[doc(hidden)]
    pub fn draft_router_model(&self) -> Option<Option<String>> {
        self.draft.as_ref().map(|d| d.router_model.clone())
    }

    #[doc(hidden)]
    pub fn draft_participant_prompt_state(&self, idx: usize) -> Option<Entity<TextareaState>> {
        self.draft
            .as_ref()?
            .participants
            .get(idx)
            .map(|p| p.system_prompt.clone())
    }

    #[doc(hidden)]
    pub fn draft_participant_prompt(&self, idx: usize, cx: &gpui::App) -> Option<String> {
        self.draft
            .as_ref()?
            .participants
            .get(idx)
            .map(|p| p.system_prompt.read(cx).value().to_string())
    }

    // --- Editing ---------------------------------------------------------

    /// An editable draft seeded from `seed`'s values.
    fn new_participant_draft(
        &self,
        seed: NewTemplateParticipant,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> ParticipantDraft {
        let label_state = cx.new(|cx| InputState::new(window, cx).default_value(&seed.label));
        let placeholder = msg::participants_prompt_placeholder(cx);
        let prompt_state = cx.new(|cx| {
            TextareaState::new(window, cx)
                .auto_grow(2, 8)
                .placeholder(placeholder)
                .default_value(seed.system_prompt.unwrap_or_default())
        });
        ParticipantDraft {
            label: label_state,
            system_prompt: prompt_state,
            model_ref: seed.model_ref,
            notify_policy: seed.notify_policy,
            reasoning_effort: seed.reasoning_effort,
        }
    }

    /// A brand-new agent draft: the resolved default model plus the shared
    /// default system prompt, so the field arrives filled rather than blank.
    fn new_agent_draft(&self, window: &mut Window, cx: &mut Context<Self>) -> ParticipantDraft {
        let default_model = self.stores.config.read(cx).default_model();
        self.new_participant_draft(
            NewTemplateParticipant {
                // not localized: a stored name, the one the default template gives its agent
                label: "Assistant".into(),
                model_ref: Some(default_model),
                system_prompt: Some(DEFAULT_AGENT_SYSTEM_PROMPT.to_string()),
                notify_policy: "human".into(),
                reasoning_effort: None,
            },
            window,
            cx,
        )
    }

    pub fn begin_create(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let placeholder = msg::templates_name(cx);
        let title = cx.new(|cx| InputState::new(window, cx).placeholder(placeholder));
        // A reveal focuses what it revealed — see `backends_settings`'s
        // `begin_edit_base_url` for why an unfocused reveal strands the reader.
        title.update(cx, |s, cx| s.focus(window, cx));
        let agent = self.new_agent_draft(window, cx);
        self.draft = Some(TemplateDraft {
            id: None,
            title,
            title_refused: false,
            focus: cx.focus_handle(),
            cascade_limit: 4,
            router_model: None,
            router_original: None,
            participants: vec![agent],
            picker: None,
        });
        cx.notify();
    }

    pub fn begin_edit(&mut self, template_id: &str, window: &mut Window, cx: &mut Context<Self>) {
        let Some(t) = self.templates(cx).into_iter().find(|t| t.id == template_id) else {
            return;
        };
        let title = cx.new(|cx| InputState::new(window, cx).default_value(&t.title));
        title.update(cx, |s, cx| s.focus(window, cx));
        let participants = t
            .participants
            .iter()
            .map(|p| {
                self.new_participant_draft(
                    NewTemplateParticipant {
                        label: p.label.clone(),
                        model_ref: p.model_ref.clone(),
                        system_prompt: p.system_prompt.clone(),
                        notify_policy: p.notify_policy.clone(),
                        reasoning_effort: p.reasoning_effort,
                    },
                    window,
                    cx,
                )
            })
            .collect();
        self.draft = Some(TemplateDraft {
            id: Some(t.id.clone()),
            title,
            title_refused: false,
            focus: cx.focus_handle(),
            cascade_limit: t.cascade_limit,
            router_model: t.router_model.clone(),
            router_original: t.router_model.clone(),
            participants,
            picker: None,
        });
        cx.notify();
    }

    /// Whether the keyboard is anywhere inside the open editor.
    fn editor_focused(&self, window: &Window, cx: &gpui::App) -> bool {
        self.draft
            .as_ref()
            .is_some_and(|d| d.focus.contains_focused(window, cx))
    }

    /// Give the keyboard back to the pane when what was holding it (`held`,
    /// observed before the change) is no longer on screen.
    fn hand_back_focus(&mut self, held: bool, window: &mut Window, cx: &mut Context<Self>) {
        if held && !self.editor_focused(window, cx) {
            window.focus(&self.focus_handle, cx);
        }
    }

    fn cancel_and_hand_back(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let held = self.editor_focused(window, cx);
        self.cancel_edit(cx);
        self.hand_back_focus(held, window, cx);
    }

    /// Save, and send the keyboard where it is wanted: to the name that has to
    /// be filled in, or back to the pane once the editor has gone.
    fn save_and_hand_back(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let held = self.editor_focused(window, cx);
        self.save(cx);
        match &self.draft {
            Some(draft) => draft.title.update(cx, |s, cx| s.focus(window, cx)),
            None => self.hand_back_focus(held, window, cx),
        }
    }

    pub fn cancel_edit(&mut self, cx: &mut Context<Self>) {
        self.draft = None;
        cx.notify();
    }

    pub fn add_participant(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let agent = self.new_agent_draft(window, cx);
        if let Some(draft) = self.draft.as_mut() {
            draft.participants.push(agent);
        }
        cx.notify();
    }

    pub fn remove_participant(&mut self, idx: usize, cx: &mut Context<Self>) {
        if let Some(draft) = self.draft.as_mut()
            && idx < draft.participants.len()
        {
            draft.participants.remove(idx);
            draft.picker = None;
        }
        cx.notify();
    }

    pub fn set_participant_reasoning(
        &mut self,
        idx: usize,
        effort: Option<ReasoningEffort>,
        cx: &mut Context<Self>,
    ) {
        if let Some(draft) = self.draft.as_mut()
            && let Some(p) = draft.participants.get_mut(idx)
        {
            p.reasoning_effort = effort;
        }
        cx.notify();
    }

    pub fn set_participant_notify(&mut self, idx: usize, policy: &str, cx: &mut Context<Self>) {
        if let Some(draft) = self.draft.as_mut()
            && let Some(p) = draft.participants.get_mut(idx)
        {
            p.notify_policy = policy.to_string();
        }
        cx.notify();
    }

    fn toggle_picker(&mut self, target: OpenPicker, cx: &mut Context<Self>) {
        let mut opened = false;
        if let Some(draft) = self.draft.as_mut() {
            draft.picker = if draft.picker == Some(target) {
                None
            } else {
                opened = true;
                Some(target)
            };
        }
        if opened {
            // A freshly opened picker starts at the top.
            self.picker_scroll = ScrollHandle::new();
        }
        cx.notify();
    }

    pub fn toggle_participant_picker(&mut self, idx: usize, cx: &mut Context<Self>) {
        self.toggle_picker(OpenPicker::Participant(idx), cx);
    }

    pub fn toggle_router_picker(&mut self, cx: &mut Context<Self>) {
        self.toggle_picker(OpenPicker::Router, cx);
    }

    pub fn set_participant_model(&mut self, idx: usize, model_id: &str, cx: &mut Context<Self>) {
        if let Some(draft) = self.draft.as_mut() {
            if let Some(p) = draft.participants.get_mut(idx) {
                p.model_ref = Some(model_id.to_string());
            }
            draft.picker = None;
        }
        cx.notify();
    }

    /// Choose the draft's router reference — `None` is **Off**, the default and
    /// an ordinary choice.
    pub fn set_router_model(&mut self, model_id: Option<&str>, cx: &mut Context<Self>) {
        if let Some(draft) = self.draft.as_mut() {
            draft.router_model = model_id.map(str::to_string);
            draft.picker = None;
        }
        cx.notify();
    }

    pub fn cascade_inc(&mut self, delta: i64, cx: &mut Context<Self>) {
        if let Some(draft) = self.draft.as_mut() {
            draft.cascade_limit =
                (draft.cascade_limit + delta).clamp(*CASCADE_LIMITS.start(), *CASCADE_LIMITS.end());
        }
        cx.notify();
    }

    pub fn save(&mut self, cx: &mut Context<Self>) {
        let Some(mut draft) = self.draft.take() else {
            return;
        };
        let title = draft.title.read(cx).value().trim().to_string();
        if title.is_empty() {
            draft.title_refused = true;
            cx.notify();
            self.draft = Some(draft);
            return;
        }
        let participants: Vec<NewTemplateParticipant> = draft
            .participants
            .iter()
            .map(|p| {
                let label = p.label.read(cx).value().trim().to_string();
                let system_prompt = p.system_prompt.read(cx).value().trim().to_string();
                NewTemplateParticipant {
                    label,
                    model_ref: p.model_ref.clone().filter(|s| !s.is_empty()),
                    system_prompt: if system_prompt.is_empty() {
                        None
                    } else {
                        Some(system_prompt)
                    },
                    notify_policy: p.notify_policy.clone(),
                    reasoning_effort: p.reasoning_effort,
                }
            })
            .collect();
        let cascade_limit = draft.cascade_limit;
        let router = draft.router_model.clone();
        match draft.id {
            Some(id) => {
                // The router has its own setter, so write it only when it moved.
                let router_change = (router != draft.router_original).then_some(router);
                self.templates_store.update(cx, |s, cx| {
                    s.update(
                        id,
                        Some(title),
                        Some(cascade_limit),
                        Some(participants),
                        router_change,
                        cx,
                    )
                })
            }
            None => self.templates_store.update(cx, |s, cx| {
                s.create(title, cascade_limit, participants, router, cx)
            }),
        }
        cx.notify();
    }

    pub fn remove_template(&mut self, id: &str, cx: &mut Context<Self>) {
        self.templates_store
            .update(cx, |s, cx| s.remove(id.to_string(), cx));
        cx.notify();
    }

    pub fn set_default(&mut self, id: &str, cx: &mut Context<Self>) {
        self.config
            .update(cx, |c, cx| c.set_default_template(id.to_string(), cx));
        cx.notify();
    }
}

impl Render for TemplatesSettingsView {
    fn render(&mut self, window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        if let Some(draft) = &self.draft {
            if draft.id.is_none() {
                let name = msg::templates_name(cx);
                sync_placeholder(&draft.title, name, window, cx);
            }
            for p in &draft.participants {
                let prompt = msg::participants_prompt_placeholder(cx);
                sync_placeholder(&p.system_prompt, prompt, window, cx);
            }
        }
        let theme = cx.theme().clone();
        let templates = self.templates(cx);
        let default_id = self.default_template_id(cx);
        let op_error = self
            .templates_store
            .read(cx)
            .op_error()
            .map(|e| crate::error_copy::text(e, cx).to_string());
        // A failed initial registry load must not read as a plausible-empty
        // registry (Default "missing") — `op_error` only covers writes.
        let (load_error, has_value) = {
            let cell = self.templates_store.read(cx).templates();
            (
                cell.error()
                    .map(|e| crate::error_copy::text(e, cx).to_string()),
                cell.has_value(),
            )
        };
        let load_failed_blank = load_error.is_some() && !has_value && self.draft.is_none();

        let mut col = v_flex()
            .id("templates-pane")
            // The handback target has to be a node for focus to be reported on,
            // and a node needs a role; `Region` is a landmark and no tab stop.
            .track_focus(&self.focus_handle)
            .probe(
                "settings/templates/pane",
                gpui::Role::Region,
                msg::templates_title(cx),
            )
            // Escape closes an open model list and nothing else: the editor
            // holds typing, so leaving it stays a deliberate Cancel.
            .on_key_down(cx.listener(|this, ev: &gpui::KeyDownEvent, _, cx| {
                if ev.keystroke.key == "escape"
                    && let Some(draft) = this.draft.as_mut()
                    && draft.picker.take().is_some()
                {
                    cx.stop_propagation();
                    cx.notify();
                }
            }))
            .px_6()
            .py_5()
            .gap_3()
            .w_full()
            .child(
                div()
                    .text_color(theme.muted_foreground)
                    .text_sm()
                    .font_medium()
                    .child(msg::templates_title(cx)),
            )
            .child(quiet_line(
                "settings/templates/lead",
                msg::templates_lead(cx),
                cx,
            ));

        if load_failed_blank {
            let err = load_error.clone().unwrap_or_default();
            col = col.child(load_error_panel(
                "settings/templates/retry",
                msg::templates_load_failed(cx),
                &err,
                msg::participants_retry(cx),
                cx,
                cx.listener(|this, _, _, cx| this.retry_load(cx)),
            ));
            // A refused write and a failed re-list are two different truths and
            // can hold at once (the write's error wins `op_error`, the read's
            // resolves the cell — see `stores::settle_mutation`). This branch
            // owns the whole body, so it must carry the write's error too or the
            // refusal would be silent exactly when the listing went blank.
            if let Some(err) = op_error {
                col = col.child(self.render_op_error(&err, cx));
            }
            return col;
        }

        if self.draft.is_some() {
            col = col.child(self.render_editor(window, cx));
        } else {
            let count = templates.len();
            let mut list = v_flex()
                .id("templates-list")
                .probe(
                    "settings/templates/list",
                    gpui::Role::List,
                    msg::templates_title(cx),
                )
                .w_full()
                .gap_3();
            for (i, t) in templates.iter().enumerate() {
                list = list.child(self.render_row(t, default_id.as_deref(), (i, count), cx));
            }
            col = col.child(list);
            col = col.child(
                div()
                    .id("templates-new")
                    .probe(
                        "settings/templates/new",
                        gpui::Role::Button,
                        msg::templates_new_name(cx),
                    )
                    .mt_1()
                    .cursor_pointer()
                    .text_sm()
                    .text_color(theme.link)
                    .hover(|s| s.text_color(theme.foreground))
                    .child(msg::templates_new(cx))
                    .on_click(cx.listener(|this, _, window, cx| this.begin_create(window, cx))),
            );
        }

        if let Some(err) = op_error {
            col = col.child(self.render_op_error(&err, cx));
        }

        // A refresh failure over existing data: keep the list, offer a quiet retry.
        if load_error.is_some() && has_value {
            col = col.child(
                div()
                    .id("templates-retry")
                    .probe(
                        "settings/templates/retry",
                        gpui::Role::Button,
                        msg::participants_refresh_failed(cx),
                    )
                    .mt_1()
                    .cursor_pointer()
                    .text_xs()
                    .text_color(theme.link)
                    .hover(|s| s.text_color(theme.foreground))
                    .child(msg::participants_refresh_failed(cx))
                    .on_click(cx.listener(|this, _, _, cx| this.retry_load(cx))),
            );
        }

        col
    }
}

impl TemplatesSettingsView {
    /// The write-error banner. One helper because it renders in two places —
    /// under the listing, and under the failed-load panel that owns the body.
    fn render_op_error(&self, err: &str, cx: &Context<Self>) -> impl IntoElement {
        div()
            .id("templates-error")
            .probe(
                "settings/templates/error",
                gpui::Role::Alert,
                err.to_string(),
            )
            .child(error_banner(err, cx))
    }

    fn render_row(
        &self,
        t: &SpaceTemplateInfo,
        default_id: Option<&str>,
        position: (usize, usize),
        cx: &Context<Self>,
    ) -> impl IntoElement {
        let theme = cx.theme();
        let is_default = default_id == Some(t.id.as_str());
        let is_builtin = t.id == eidola_app_core::DEFAULT_TEMPLATE_ID;
        let id = t.id.clone();
        let id_edit = t.id.clone();
        let id_default = t.id.clone();
        let id_remove = t.id.clone();
        let subject = t.title.clone();
        // Referenced rows carry the *wire* label, and a template references the
        // seeded human, whose label is `User` (task 64). The reader's name for
        // a participant comes from the shared presentation rule, here as
        // everywhere else (Codex review, PR #294).
        let mut names: Vec<String> = t
            .referenced
            .iter()
            .map(|r| display_name_for_participant(&r.kind, &r.label, cx))
            .collect();
        names.extend(t.participants.iter().map(|p| p.label.clone()));
        // A router that bills per post shouldn't be hidden a click deep, so the
        // resting row names it — **model and backend**, in the same
        // `<model> · <backend>` shape the picker uses (one helper, so the two
        // can't drift). The backend is the whole point of naming it at rest:
        // `gemma4-31b@eidola` bills an inference on every post where a
        // same-named on-device model is free, and the model name alone cannot
        // tell those apart. Off says nothing — it is the default.
        let names = if names.is_empty() {
            msg::templates_no_agents(cx).to_string()
        } else {
            fmt::enumeration(cx, &names)
        };
        let limit = fmt::number(cx, t.cascade_limit);
        let summary = match t.router_model.as_deref() {
            Some(r) => {
                let (name, backend) = model_display(&self.stores, r, cx);
                let router = picker_value(&name, Some(&backend)).to_string();
                msg::templates_summary_router(cx, limit, router, names)
            }
            None => msg::templates_summary(cx, limit, names),
        };
        // A settled row: the title names it (and says when it is the one ⌘N
        // uses), the summary line is its content — which is where the router
        // and its backend live, so a screen reader hears the billing
        // difference the sighted reader can see.
        let spoken_name = if is_default {
            msg::templates_default_name(cx, subject.clone())
        } else {
            SharedString::from(subject.clone())
        };

        h_flex()
            .id(SharedString::from(format!("template-row-{id}")))
            .probe_value(
                format!("settings/templates/{id}"),
                gpui::Role::ListItem,
                spoken_name,
                summary.clone(),
            )
            .aria_position_in_set(position.0)
            .aria_size_of_set(position.1)
            .w_full()
            .py_2()
            .gap_3()
            .items_start()
            .border_b_1()
            .border_color(theme.border.opacity(0.5))
            .child(
                v_flex()
                    .flex_1()
                    .min_w_0()
                    .gap_0p5()
                    .child(
                        h_flex()
                            .items_center()
                            .gap_2()
                            .child(
                                div()
                                    .font_medium()
                                    .child(SharedString::from(t.title.clone())),
                            )
                            .when(is_default, |el| {
                                el.child(
                                    div()
                                        .px_1p5()
                                        .rounded_sm()
                                        .bg(theme.sidebar_accent)
                                        .text_xs()
                                        .text_color(theme.sidebar_accent_foreground)
                                        .child(msg::templates_default_tag(cx)),
                                )
                            }),
                    )
                    .child(
                        div()
                            .text_xs()
                            .text_color(theme.muted_foreground)
                            .child(summary),
                    ),
            )
            .child(
                h_flex()
                    .gap_1()
                    .flex_wrap()
                    .justify_end()
                    .when(!is_default, |el| {
                        el.child(ghost_button_labeled(
                            SharedString::from(format!("tmpl-default-{id_default}")),
                            SharedString::from(format!(
                                "settings/templates/{id_default}/set-default"
                            )),
                            msg::templates_set_default(cx),
                            msg::templates_set_default_name(cx, subject.clone()),
                            false,
                            cx,
                            // The button goes once this template is the default.
                            cx.listener(move |this, _, window, cx| {
                                this.set_default(&id_default, cx);
                                window.focus(&this.focus_handle, cx);
                            }),
                        ))
                    })
                    .child(ghost_button_labeled(
                        SharedString::from(format!("tmpl-edit-{id_edit}")),
                        SharedString::from(format!("settings/templates/{id_edit}/edit")),
                        msg::participants_edit(cx),
                        msg::participants_edit_name(cx, subject.clone()),
                        false,
                        cx,
                        cx.listener(move |this, _, window, cx| {
                            this.begin_edit(&id_edit, window, cx)
                        }),
                    ))
                    .when(!is_builtin, |el| {
                        el.child(ghost_button_labeled(
                            SharedString::from(format!("tmpl-remove-{id_remove}")),
                            SharedString::from(format!("settings/templates/{id_remove}/remove")),
                            msg::participants_remove(cx),
                            msg::participants_remove_name(cx, subject.clone()),
                            false,
                            cx,
                            // The row goes, and this button with it.
                            cx.listener(move |this, _, window, cx| {
                                this.remove_template(&id_remove, cx);
                                window.focus(&this.focus_handle, cx);
                            }),
                        ))
                    }),
            )
    }

    fn render_editor(&self, window: &mut Window, cx: &mut Context<Self>) -> gpui::AnyElement {
        let theme = cx.theme().clone();
        let Some(draft) = self.draft.as_ref() else {
            return div().into_any_element();
        };

        let name = match draft.id.as_deref() {
            Some(id) => {
                let title = self.templates(cx).into_iter().find(|t| t.id == id);
                msg::templates_editor_name(cx, title.map(|t| t.title).unwrap_or_default())
            }
            None => msg::templates_new_name(cx),
        };
        let mut card = v_flex()
            .id("template-editor")
            .probe("settings/templates/editor", gpui::Role::Group, name)
            .track_focus(&draft.focus)
            .w_full()
            .p_3()
            .gap_3()
            .rounded_md()
            .border_1()
            .border_color(theme.border)
            .bg(theme.secondary.opacity(0.3))
            .child(name_field(
                &draft.title,
                msg::templates_name(cx),
                draft.title_refused,
                "template-title-wrap",
                "settings/templates/editor/title",
                cx,
            ));

        // Cascade limit — a small +/- stepper.
        card = card
            .child(field_label(&msg::participants_cascade(cx), cx))
            .child(
                h_flex()
                    .gap_2()
                    .items_center()
                    .child(cascade_stepper(
                        draft.cascade_limit,
                        "cascade",
                        "settings/templates/editor/cascade",
                        cx,
                        |delta, this: &mut Self, cx| this.cascade_inc(delta, cx),
                    ))
                    .child(quiet_line(
                        "settings/templates/editor/cascade/help",
                        msg::templates_cascade_help(cx),
                        cx,
                    )),
            );

        // Router model — Off by default, with the per-call cost stated inline
        // whenever a remote reference is chosen.
        card = card
            .child(field_label(&msg::participants_router_label(cx), cx))
            .child(self.render_router_field(draft, window, cx));

        // Participants. The referenced globals render from the **live store
        // snapshot** (see `editor_referenced`), the owned agents from the draft.
        card = card.child(
            div()
                .text_xs()
                .text_color(theme.muted_foreground)
                .child(gpui::text!(msg::templates_participants(cx))),
        );
        for (idx, r) in self.editor_referenced(draft, cx).iter().enumerate() {
            card = card.child(self.render_referenced(idx, r, cx));
        }
        for (idx, p) in draft.participants.iter().enumerate() {
            card = card.child(self.render_participant(
                idx,
                p,
                draft.picker == Some(OpenPicker::Participant(idx)),
                window,
                cx,
            ));
        }
        card = card.child(
            div()
                .id("template-add-participant")
                .probe(
                    "settings/templates/editor/add-participant",
                    gpui::Role::Button,
                    msg::templates_add_participant_name(cx),
                )
                .cursor_pointer()
                .text_sm()
                .text_color(theme.link)
                .hover(|s| s.text_color(theme.foreground))
                .child(msg::templates_add_participant(cx))
                .on_click(cx.listener(|this, _, window, cx| this.add_participant(window, cx))),
        );

        card.child(
            h_flex()
                .gap_2()
                .justify_end()
                .child(ghost_button(
                    "template-editor-cancel".into(),
                    "settings/templates/editor/cancel".into(),
                    msg::participants_cancel(cx),
                    false,
                    cx,
                    cx.listener(|this, _, window, cx| this.cancel_and_hand_back(window, cx)),
                ))
                .child(ghost_button(
                    "template-editor-save".into(),
                    "settings/templates/editor/save".into(),
                    msg::templates_save(cx),
                    true,
                    cx,
                    cx.listener(|this, _, window, cx| this.save_and_hand_back(window, cx)),
                )),
        )
        .into_any_element()
    }

    /// The router-model row — the shared [`router_field`] with this surface's
    /// ids, probes, and cost wording (a template's router bills in *every*
    /// space it makes).
    fn render_router_field(
        &self,
        draft: &TemplateDraft,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> gpui::AnyElement {
        router_field(
            &self.stores,
            RouterField {
                id_prefix: "template-router",
                probe_prefix: "settings/templates/editor/router",
                selection: draft.router_model.as_deref(),
                open: draft.picker == Some(OpenPicker::Router),
                cost_note: router_remote_cost_note(cx),
                help: msg::participants_router_help(cx),
                picker_scroll: &self.picker_scroll,
                scrollbar_id: "router-picker-scrollbar",
            },
            window,
            cx,
            |this, _, _, cx| this.toggle_router_picker(cx),
            |id, this: &mut Self, cx| this.set_router_model(id, cx),
        )
    }

    /// The referenced globals the open editor lists, resolved against the
    /// **live registry** rather than carried in the draft.
    ///
    /// A draft holds only what the editor edits, and these rows are read-only
    /// display of config that lives elsewhere and is shared everywhere it is
    /// referenced — so an "edit everywhere" from the Participants window (which
    /// emits `Change::Participants`, routed to this store) must be visible under
    /// an editor that is already open. A clone taken at `begin_edit` would keep
    /// showing the old label and prompt for as long as the editor stayed open.
    /// A create draft has no template id and therefore no referenced rows.
    fn editor_referenced(
        &self,
        draft: &TemplateDraft,
        cx: &gpui::App,
    ) -> Vec<eidola_app_core::TemplateReferencedParticipant> {
        let Some(id) = draft.id.as_deref() else {
            return Vec::new();
        };
        self.templates_store
            .read(cx)
            .list()
            .iter()
            .find(|t| t.id == id)
            .map(|t| t.referenced.clone())
            .unwrap_or_default()
    }

    /// A global this template references — listed so it isn't invisible, and
    /// read-only because it is another surface's row (shared everywhere it is
    /// referenced; no write path here touches it).
    fn render_referenced(
        &self,
        idx: usize,
        r: &eidola_app_core::TemplateReferencedParticipant,
        cx: &Context<Self>,
    ) -> impl IntoElement {
        let theme = cx.theme();
        let display_name = display_name_for_participant(&r.kind, &r.label, cx);
        let policy = r.notify_policy.clone();
        let detail = match r.model_ref.as_deref() {
            Some(m) => {
                let (name, backend) = model_display(&self.stores, m, cx);
                msg::templates_shared_model(
                    cx,
                    policy,
                    picker_value(&name, Some(&backend)).to_string(),
                )
            }
            None => msg::templates_shared_responds(cx, policy),
        };
        // Its effective system prompt is real config a template can carry (a
        // space→template projection preserves a per-membership override), so it
        // is shown rather than silently dropped — read-only like the rest of the
        // row, and part of the spoken content.
        let prompt = r
            .system_prompt
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_string);
        let spoken = match &prompt {
            Some(p) => format!("{detail} · {p}"),
            None => detail.to_string(),
        };
        h_flex()
            .id(SharedString::from(format!("template-referenced-{idx}")))
            // A settled read-only row: the name labels it, the lines under it
            // are its content.
            .probe_value(
                format!("settings/templates/editor/referenced/{idx}"),
                gpui::Role::Label,
                msg::templates_shared_name(cx, display_name.clone()),
                spoken,
            )
            .w_full()
            .p_2p5()
            .gap_2()
            .items_start()
            .justify_between()
            .rounded_md()
            .border_1()
            .border_color(theme.border.opacity(0.4))
            .child(
                v_flex()
                    .gap_0p5()
                    .min_w_0()
                    .child(
                        div()
                            .text_sm()
                            .child(SharedString::from(display_name.clone())),
                    )
                    .child(
                        div()
                            .text_xs()
                            .text_color(theme.muted_foreground)
                            .child(detail),
                    )
                    .when_some(prompt, |el, p| {
                        el.child(
                            div()
                                .text_xs()
                                .text_color(theme.muted_foreground.opacity(0.8))
                                .child(SharedString::from(p)),
                        )
                    }),
            )
            .child(
                div()
                    .px_1p5()
                    .rounded_sm()
                    .bg(theme.secondary)
                    .text_xs()
                    .text_color(theme.muted_foreground)
                    .child(msg::participants_shared_tag(cx)),
            )
    }

    fn render_participant(
        &self,
        idx: usize,
        p: &ParticipantDraft,
        picker_open: bool,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> impl IntoElement + use<> {
        let theme = cx.theme().clone();
        // The fields repeat for every member, so each one's group (and its
        // Remove) says whose they are: by name, or by place while it has none.
        let name = p.label.read(cx).value().trim().to_string();
        let number = fmt::number(cx, idx as i64 + 1);
        let (group, remove) = if name.is_empty() {
            (
                msg::templates_participant_number(cx, number.clone()),
                msg::templates_remove_participant_number(cx, number),
            )
        } else {
            let remove = msg::participants_remove_name(cx, name.clone());
            (SharedString::from(name), remove)
        };
        v_flex()
            .id(SharedString::from(format!("template-participant-{idx}")))
            .probe(
                format!("settings/templates/participant/{idx}"),
                gpui::Role::Group,
                group,
            )
            .w_full()
            .p_2p5()
            .gap_2()
            .rounded_md()
            .border_1()
            .border_color(theme.border.opacity(0.6))
            .child(
                h_flex()
                    .gap_2()
                    .items_center()
                    .child(
                        div()
                            .id(SharedString::from(format!("tp-label-wrap-{idx}")))
                            .flex_1()
                            .probe_bounds(
                                format!("settings/templates/participant/{idx}/name"),
                                gpui::Role::TextInput,
                                msg::participants_name(cx),
                            )
                            .child(
                                Input::new(&p.label)
                                    .aria_label(msg::participants_name(cx))
                                    .py(crate::theme::INPUT_PY),
                            ),
                    )
                    .child(ghost_button_labeled(
                        SharedString::from(format!("tp-remove-{idx}")),
                        SharedString::from(format!("settings/templates/participant/{idx}/remove")),
                        msg::participants_remove(cx),
                        remove,
                        false,
                        cx,
                        // The member's fields go, and this button with them.
                        cx.listener(move |this, _, window, cx| {
                            this.remove_participant(idx, cx);
                            if let Some(draft) = &this.draft {
                                window.focus(&draft.focus, cx);
                            }
                        }),
                    )),
            )
            .child(model_field(
                &self.stores,
                p.model_ref.as_deref(),
                picker_open,
                SharedString::from(format!("settings/templates/participant/{idx}/model")),
                &self.picker_scroll,
                window,
                cx,
                move |this, _, _, cx| this.toggle_participant_picker(idx, cx),
                move |id, this, cx| this.set_participant_model(idx, id, cx),
            ))
            .children(reasoning_field(
                &self.stores,
                p.model_ref.as_deref(),
                p.reasoning_effort,
                &format!("tp-{idx}"),
                &format!("settings/templates/participant/{idx}"),
                cx,
                move |effort, this: &mut Self, cx| this.set_participant_reasoning(idx, effort, cx),
            ))
            .child(
                div()
                    .id(SharedString::from(format!("tp-prompt-wrap-{idx}")))
                    .probe_bounds(
                        format!("settings/templates/participant/{idx}/system-prompt"),
                        gpui::Role::TextInput,
                        msg::participants_prompt(cx),
                    )
                    .child(
                        Textarea::new(&p.system_prompt).aria_label(msg::participants_prompt(cx)),
                    ),
            )
            .child(
                h_flex()
                    .gap_2()
                    .items_center()
                    .child(field_label(&msg::participants_responds(cx), cx))
                    .child(notify_field(
                        &p.notify_policy,
                        &format!("tp-{idx}"),
                        &format!("settings/templates/participant/{idx}"),
                        cx,
                        move |policy, this: &mut Self, cx| {
                            this.set_participant_notify(idx, policy, cx)
                        },
                    )),
            )
    }
}
