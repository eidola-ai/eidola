//! **Participant field helpers** — the shared vocabulary every surface that
//! edits participants speaks.
//!
//! There are three of them: the space inspector's Participants section
//! (`space_view::inspector_participants`, which is where the standalone
//! Participants window went in wave 26.3), the Space Templates settings pane,
//! and the inspector's Space section (for the router picker alone). They share
//! one voice and one set of controls so a model picked in one place reads the
//! same as a model picked in another — and so the two router pickers cannot
//! drift on the thing they must not get wrong (the per-call cost of a remote
//! router).
//!
//! What lives here: the notify-policy vocabulary, the default agent charter,
//! the reasoning field, the model/router picker fields (with their grouped catalogs and accessible
//! names), the chips and ghost buttons, and the two error surfaces
//! (`load_error_panel` for a failed read, `error_banner` for a refused write).
//!
//! **What is localized here, and what is deliberately not.** The words the
//! pickers render themselves come from `locales/*/participants.ftl` — the two
//! field names, their dropdown names, the unset placeholder, the empty state
//! and the router's **Off**. Four things stay English on purpose:
//!
//! - **Caller-supplied labels** (`field_label`, `ghost_button`,
//!   `load_error_panel`'s headline/detail/retry, `error_banner`'s message,
//!   `mode_chip`'s label, `RouterField`'s `cost_note`/`help`). A shared default
//!   would translate one word of a panel whose sentence is still the caller's;
//!   each moves when its own surface does.
//! - **The notify-policy vocabulary** ([`NOTIFY_POLICIES`], [`notify_label`]).
//!   Nothing here renders it: its three read sites compose it into sentences
//!   (`"Responds {}"`, `"Responds: …"`) owned by the Settings and inspector
//!   surfaces, so translating the fragment alone would put a localized word
//!   inside an English sentence — and those sentences are concatenations their
//!   own extraction has to fix rather than translate.
//! - **The backend display names** `"Eidola"` / `"Local"` / `"Via <gateway>"`.
//!   The first two stand in for a registry row's `display_name` column, which
//!   is data rather than copy; the third names the same backend in a group
//!   header. Whether a backend's *name* localizes is one question, answered in
//!   one place, and it is not this batch's to answer.
//! - **[`DEFAULT_AGENT_SYSTEM_PROMPT`]** — a prompt sent to a model, where
//!   translating changes behavior rather than presentation.
//!
//! [`picker_value`]'s `name · backend` join is likewise left alone: it carries
//! no words, only a separator, and its other consumer is a Settings row that
//! composes it into an English sentence.

use gpui::{
    Context, InteractiveElement, IntoElement, ParentElement, ScrollHandle, SharedString,
    StatefulInteractiveElement, Styled, Window, div, prelude::FluentBuilder, px,
};
use gpui_component::{ActiveTheme, h_flex, label::Label, v_flex};

use crate::probe::Probe as _;
use crate::stores::Stores;

/// The three notify-policy values with their human labels. The stored value is
/// the schema enum (`explicit`/`human`/`all`); the label is what a person reads
/// ("Responds: …").
pub const NOTIFY_POLICIES: [(&str, &str); 3] = [
    ("explicit", "when asked"),
    ("human", "to people"),
    ("all", "to everything"),
];

/// The system prompt a newly created agent participant starts from — a short,
/// general-purpose charter rather than a persona, so the field arrives filled
/// with something honest that a person can edit down or replace. Shared so
/// every participant-creating surface offers the same starting point.
pub const DEFAULT_AGENT_SYSTEM_PROMPT: &str = "You are a participant in a shared conversation. Answer plainly, say when \
     you are unsure, and keep replies as short as the question allows.";

pub fn notify_label(policy: &str) -> &'static str {
    NOTIFY_POLICIES
        .iter()
        .find(|(v, _)| *v == policy)
        .map(|(_, l)| *l)
        .unwrap_or("when asked")
}

/// The catalog row a model selection names, where a fetched catalog lists
/// it: by its name, or by the weights a pin holds to.
pub fn catalog_model(
    stores: &Stores,
    selection: &str,
    cx: &gpui::App,
) -> Option<eidola_app_core::ModelInfo> {
    use eidola_app_core::model_reference::ModelReference;
    let wanted = eidola_app_core::parse_model_ref(selection);
    let pinned = match ModelReference::parse(&wanted.model) {
        Ok(ModelReference::Pin { sha256, .. }) => Some(sha256.to_string()),
        _ => None,
    };
    let models = stores.models.read(cx);
    let catalog = models
        .catalogs()
        .iter()
        .find(|c| c.backend.id == wanted.backend_id)?;
    catalog
        .models
        .value()?
        .iter()
        .find(|m| {
            eidola_app_core::parse_model_ref(&m.id).model == wanted.model
                || pinned.is_some() && m.sha256 == pinned
        })
        .cloned()
}

/// The reasoning levels a participant answering with `model_ref` is offered
/// (`ModelInfo::reasoning_choices`), with the model they were read from.
/// `None` where none are: no model, or one whose levels this build does not
/// know — a turn sends it none.
pub fn reasoning_choices(
    stores: &Stores,
    model_ref: Option<&str>,
    cx: &gpui::App,
) -> Option<(
    eidola_app_core::ModelInfo,
    Vec<(
        eidola_app_core::ReasoningEffort,
        eidola_app_core::ReasoningLabel,
    )>,
)> {
    let model = catalog_model(stores, model_ref.filter(|m| !m.is_empty())?, cx)?;
    let choices = model.reasoning_choices();
    (!choices.is_empty()).then_some((model, choices))
}

/// What a reasoning choice reads as; `None` is the model's own default.
pub fn reasoning_label_text(
    label: Option<eidola_app_core::ReasoningLabel>,
    cx: &gpui::App,
) -> SharedString {
    use crate::i18n::msg;
    use eidola_app_core::ReasoningLabel as L;
    match label {
        None => msg::participants_reasoning_default(cx),
        Some(L::Off) => msg::participants_reasoning_off(cx),
        Some(L::On) => msg::participants_reasoning_on(cx),
        Some(L::Low) => msg::participants_reasoning_low(cx),
        Some(L::Medium) => msg::participants_reasoning_medium(cx),
        Some(L::High) => msg::participants_reasoning_high(cx),
        Some(L::ExtraHigh) => msg::participants_reasoning_extra_high(cx),
    }
}

/// An agent's seed field: a labelled input holding the seed as typed (blank
/// for none, [`eidola_app_core::parse_participant_seed`]), what a seed does
/// beneath it, and, after a Save refused for it (`refused`), why. Every
/// editor of an agent's own settings renders the same field.
pub fn seed_field<V: 'static>(
    state: &gpui::Entity<gpui_component::input::InputState>,
    refused: bool,
    id_prefix: &str,
    probe_prefix: &str,
    cx: &Context<V>,
) -> gpui::AnyElement {
    let muted = cx.theme().muted_foreground;
    let label = crate::i18n::msg::participants_seed_label(cx);
    let note = |suffix: &str, text: SharedString, color| {
        div()
            .id(SharedString::from(format!("{id_prefix}-seed-{suffix}")))
            .probe(
                SharedString::from(format!("{probe_prefix}/seed/{suffix}")),
                gpui::Role::Label,
                text.clone(),
            )
            .text_xs()
            .text_color(color)
            .child(text)
    };
    let mut field = v_flex()
        .w_full()
        .gap_1()
        .child(field_label(&label, cx))
        .child(
            div()
                .id(SharedString::from(format!("{id_prefix}-seed-wrap")))
                .probe_bounds(
                    SharedString::from(format!("{probe_prefix}/seed")),
                    gpui::Role::TextInput,
                    label.clone(),
                )
                .child(
                    gpui_component::input::Input::new(state)
                        .aria_label(label)
                        .py(crate::theme::INPUT_PY),
                ),
        );
    if refused {
        let refusal = crate::i18n::msg::participants_seed_invalid(
            cx,
            eidola_app_core::MAX_PARTICIPANT_SEED.to_string(),
        );
        field = field.child(note("refused", refusal, cx.theme().danger));
    }
    field
        .child(note(
            "help",
            crate::i18n::msg::participants_seed_help(cx),
            muted.opacity(0.8),
        ))
        .into_any_element()
}

/// The **Reasoning** field: a labeled row of choices, **Default** first, for
/// a participant whose model offers any ([`reasoning_choices`]); `None`
/// otherwise, where the setting is kept as it stands and not shown.
///
/// A stored level the model does not offer by name is shown as the choice it
/// renders as (`high` on a model whose levels are low, medium and extra high
/// shows as Extra high) and kept until another choice is made.
pub fn reasoning_field<V: 'static>(
    stores: &Stores,
    model_ref: Option<&str>,
    current: Option<eidola_app_core::ReasoningEffort>,
    id_prefix: &str,
    probe_prefix: &str,
    cx: &Context<V>,
    on_pick: impl Fn(Option<eidola_app_core::ReasoningEffort>, &mut V, &mut Context<V>)
    + Clone
    + 'static,
) -> Option<gpui::AnyElement> {
    let (model, choices) = reasoning_choices(stores, model_ref, cx)?;
    let shown = current.and_then(|e| model.reasoning_label(e));
    let name = crate::i18n::msg::participants_reasoning_label(cx);
    let options =
        std::iter::once((None, None)).chain(choices.into_iter().map(|(e, l)| (Some(e), Some(l))));
    let mut row = h_flex()
        .id(SharedString::from(format!("{id_prefix}-reasoning")))
        .probe(
            SharedString::from(format!("{probe_prefix}/reasoning")),
            gpui::Role::Group,
            name.clone(),
        )
        .gap_1()
        .flex_wrap();
    for (effort, label) in options {
        let key = effort.map_or("default", eidola_app_core::ReasoningEffort::as_str);
        let on_pick = on_pick.clone();
        row = row.child(mode_chip(
            SharedString::from(format!("{id_prefix}-reasoning-{key}")),
            SharedString::from(format!("{probe_prefix}/reasoning/{key}")),
            reasoning_label_text(label, cx),
            if current.is_none() {
                effort.is_none()
            } else {
                label.is_some() && label == shown
            },
            cx,
            cx.listener(move |this, _, _, cx| on_pick(effort, this, cx)),
        ));
    }
    Some(
        v_flex()
            .w_full()
            .gap_2()
            .child(field_label(&name, cx))
            .child(row)
            .into_any_element(),
    )
}

/// Which editor writes a referenced global's fields.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum EditMode {
    /// Edit the shared global's own config (edits everywhere).
    Everywhere,
    /// Write the per-membership override (this space only).
    OverrideHere,
}

/// A weights hash as the picker shows it: the first twelve hex digits. The
/// whole hash is in the model's identity line and on `/v1/models`.
pub fn short_hash(sha256: &str) -> String {
    format!("{}…", &sha256[..sha256.len().min(12)])
}

/// The human display for a model selection id: `(model name, backend name)`.
pub fn model_display(
    stores: &Stores,
    selection: &str,
    cx: &gpui::App,
) -> (SharedString, SharedString) {
    let mref = eidola_app_core::parse_model_ref(selection);
    let backend_name = stores
        .backends
        .read(cx)
        .get(&mref.backend_id)
        .map(|b| b.display_name.clone())
        .unwrap_or_else(|| match mref.backend_id.as_str() {
            eidola_app_core::EIDOLA_BACKEND_ID => "Eidola".to_string(),
            eidola_app_core::LOCAL_BACKEND_ID => "Local".to_string(),
            other => other.to_string(),
        });
    // An Eidola pin reads as its tag and the weights it holds to, never as
    // the raw digest reference.
    if let Ok(eidola_app_core::model_reference::ModelReference::Pin { tag, sha256 }) =
        eidola_app_core::model_reference::ModelReference::parse(&mref.model)
    {
        return (
            crate::i18n::msg::participants_model_pinned(cx, tag.to_string(), short_hash(sha256)),
            backend_name.into(),
        );
    }
    let local = stores.local_models.read(cx);
    let model_name = local
        .models()
        .iter()
        .find(|m| m.id == selection)
        .map(|m| m.display_name.clone())
        .unwrap_or_else(|| mref.model.clone());
    (model_name.into(), backend_name.into())
}

/// The grouped list of selectable models — engine groups first, then the
/// fetch-based catalogs. Mirrors the request panel's data sources so a
/// participant's model field offers exactly what an ask can route to.
pub fn model_groups(stores: &Stores, cx: &gpui::App) -> Vec<(String, Vec<(String, String)>)> {
    let mut groups: Vec<(String, Vec<(String, String)>)> = Vec::new();
    let local = stores.local_models.read(cx);
    let backends = stores.backends.read(cx);
    if backends.is_enabled(eidola_app_core::LOCAL_BACKEND_ID) {
        let selectable = local.selectable_models();
        if !selectable.is_empty() {
            let header = backends
                .get(eidola_app_core::LOCAL_BACKEND_ID)
                .map(|b| b.display_name.clone())
                .unwrap_or_else(|| "Local".into());
            groups.push((
                header,
                selectable
                    .into_iter()
                    .map(|m| (m.id, m.display_name))
                    .collect(),
            ));
        }
    }
    for catalog in stores.models.read(cx).catalogs() {
        // An Eidola gateway's models come *via* it; a server's are its own.
        let header = if catalog.backend.kind == eidola_app_core::BackendKind::Eidola {
            format!("Via {}", catalog.backend.display_name)
        } else {
            catalog.backend.display_name.clone()
        };
        if let Some(models) = catalog.models.value()
            && !models.is_empty()
        {
            let eidola = catalog.backend.kind == eidola_app_core::BackendKind::Eidola;
            let mut options = Vec::new();
            for m in models {
                // A model its backend listed with nothing serving it says so.
                // It stays choosable: this list is read at launch, when the
                // backend's route moves and when work there is refused for
                // such a model, so the model may be served again by now, and
                // a turn reads the backend's list again before it spends and
                // refuses it there if it is still not.
                let label = |text: String| {
                    if m.listed_available() {
                        text
                    } else {
                        crate::i18n::msg::participants_model_unavailable(cx, text).to_string()
                    }
                };
                options.push((m.id.clone(), label(m.id.clone())));
                // Beside following an Eidola tag, the choice to **pin** these
                // exact weights: stored qualified (`tag@sha256:<hex>@eidola`),
                // shown with the hash it holds to.
                // Only a model listed under a tag gets one: a model listed by
                // its hash alone (`sha256:<hex>`) is already pinned.
                // An added gateway lists its models under their qualified
                // names, so the tag is the reference's model part and the pin
                // is qualified with that gateway.
                let tag = eidola_app_core::parse_model_ref(&m.id).model;
                if eidola
                    && eidola_app_core::model_reference::is_tag(&tag)
                    && let Some(sha256) = &m.sha256
                {
                    let pin = eidola_app_core::qualified_model_id(
                        &eidola_app_core::model_reference::pinned(Some(&tag), sha256),
                        &catalog.backend.id,
                    );
                    options.push((
                        pin,
                        label(
                            crate::i18n::msg::participants_model_pinned(
                                cx,
                                tag.clone(),
                                short_hash(sha256),
                            )
                            .to_string(),
                        ),
                    ));
                }
            }
            groups.push((header, options));
        }
    }
    groups
}

/// What a model-picker button says it holds, as one spoken line — the same
/// `name · backend` the row renders, or the bare name when there is no backend
/// to qualify (an unset field, the router's "Off").
///
/// This is the picker's **content**, distinct from the label that names it: a
/// picker labelled only "Model" tells a screen reader nothing about which model
/// is selected. It is settled by construction — it moves only when the user
/// picks — which is what makes it safe to ride `aria_value` (see
/// [`crate::probe::Probe::probe_value`]). Shared so the participant field and
/// the Templates pane's router picker cannot drift apart.
pub fn picker_value(name: &SharedString, backend: Option<&SharedString>) -> SharedString {
    match backend {
        Some(b) => SharedString::from(format!("{name} · {b}")),
        None => name.clone(),
    }
}

/// What one option in a model dropdown is *called*, as distinct from what it
/// shows: the visible row is just the model name because the group header above
/// it supplies the backend — but that header is a role-less `div`, so it never
/// reaches the accessibility tree, and two enabled backends serving the same
/// model name produce two rows a screen reader cannot tell apart. Folding the
/// backend into the name is the `ghost_button_labeled` rule (a repeated verb
/// names its subject), in the [`picker_value`] shape the picker buttons already
/// speak — so choosing a model sounds like what the button then reads back.
pub fn option_label(display: &SharedString, backend: &SharedString) -> SharedString {
    picker_value(display, Some(backend))
}

/// A model-picker dropdown field shared by the inspector's Participants section
/// and the Templates pane: a button showing the current model, plus (when `open`) a grouped list
/// of selectable models. `on_pick` receives the chosen model id.
// Distinct, non-groupable params (data, open-state, the picker's scroll handle,
// two callbacks) — a config struct would obscure more than it'd tidy.
#[allow(clippy::too_many_arguments)]
pub fn model_field<V: 'static>(
    stores: &Stores,
    current: Option<&str>,
    open: bool,
    probe_prefix: SharedString,
    picker_scroll: &ScrollHandle,
    cx: &Context<V>,
    on_toggle: impl Fn(&mut V, &gpui::ClickEvent, &mut Window, &mut Context<V>) + 'static,
    on_pick: impl Fn(&str, &mut V, &mut Context<V>) + Clone + 'static,
) -> gpui::AnyElement {
    let theme = cx.theme();
    let (name, backend) = match current {
        Some(sel) if !sel.is_empty() => {
            let (n, b) = model_display(stores, sel, cx);
            (n, Some(b))
        }
        _ => (crate::i18n::msg::participants_model_unset(cx), None),
    };
    let value = picker_value(&name, backend.as_ref());
    let button = h_flex()
        .id(SharedString::from(format!("{probe_prefix}-button")))
        .probe_value(
            probe_prefix.clone(),
            gpui::Role::Button,
            crate::i18n::msg::participants_model_label(cx),
            value,
        )
        .w_full()
        .px_2()
        .py_1()
        .gap_2()
        .items_center()
        .justify_between()
        .rounded_md()
        .border_1()
        .border_color(theme.border)
        .cursor_pointer()
        .hover(|s| s.bg(theme.secondary.opacity(0.5)))
        .child(
            h_flex()
                .gap_1p5()
                .items_baseline()
                .child(div().text_sm().child(name))
                .when_some(backend, |el, b| {
                    el.child(
                        div()
                            .text_xs()
                            .text_color(theme.muted_foreground)
                            .child(SharedString::from(format!("· {b}"))),
                    )
                }),
        )
        .child(
            div()
                .text_xs()
                .text_color(theme.muted_foreground)
                .child(crate::theme::disclosure(true)),
        )
        .on_click(cx.listener(on_toggle));

    let mut col = v_flex().w_full().gap_1().child(button);
    if open {
        let groups = model_groups(stores, cx);
        let mut menu = v_flex()
            .id(SharedString::from(format!("{probe_prefix}-menu")))
            .probe(
                format!("{probe_prefix}/menu"),
                gpui::Role::ListBox,
                crate::i18n::msg::participants_model_list(cx),
            )
            .w_full()
            .max_h(px(220.))
            .overflow_y_scroll()
            .track_scroll(picker_scroll)
            // Keep a model picker's wheel inside the bounded list instead of
            // also moving the settings/inspector pane behind it.
            .on_scroll(cx.listener(|_, _: &gpui::ScrollEvent, _, cx| {
                cx.stop_propagation();
            }))
            .py_1()
            .rounded_md()
            .border_1()
            .border_color(theme.border)
            .bg(theme.background);
        if groups.is_empty() {
            menu = menu.child(
                div()
                    .px_3()
                    .py_2()
                    .text_sm()
                    .text_color(theme.muted_foreground)
                    .child(crate::i18n::msg::participants_model_list_empty(cx)),
            );
        }
        for (gi, (header, models)) in groups.into_iter().enumerate() {
            // The group header is a node-less `div`, so it exists only for the
            // eye — an option's accessible name has to carry the backend itself
            // (see `option_label`).
            let group = SharedString::from(header);
            menu = menu.child(
                div()
                    .px_3()
                    .pt_2()
                    .pb_1()
                    .text_xs()
                    .text_color(theme.muted_foreground)
                    .child(group.clone()),
            );
            for (mi, (id, display)) in models.into_iter().enumerate() {
                let selected = current == Some(id.as_str());
                let pick_id = id.clone();
                let on_pick = on_pick.clone();
                let display = SharedString::from(display);
                menu = menu.child(
                    div()
                        .id(SharedString::from(format!("{probe_prefix}-opt-{gi}-{mi}")))
                        .probe(
                            format!("{probe_prefix}/option/{gi}/{mi}"),
                            gpui::Role::Button,
                            option_label(&display, &group),
                        )
                        .px_3()
                        .py_1()
                        .cursor_pointer()
                        .text_sm()
                        .hover(|s| s.bg(theme.secondary.opacity(0.6)))
                        .when(selected, |el| el.text_color(theme.link))
                        .child(display)
                        .on_click(cx.listener(move |this, _, _, cx| on_pick(&pick_id, this, cx))),
                );
            }
        }
        // The dropdown overflows its max-height with enough models, scrolling
        // independently of the roster body — so it carries its own overlay
        // indicator, a sibling of the scroll container inside a `relative`
        // wrapper (a bounded popover, so no window-corner clearance).
        col = col.child(div().relative().w_full().child(menu).child(
            crate::scrollbar::vertical_floating("model-picker-scrollbar", picker_scroll),
        ));
    }
    // The chosen Eidola model's identity, always visible under the picker: its
    // weights hash and where the weights come from, and where to learn how to
    // check them without trusting this app. From the catalog compiled into
    // this build, so it names exactly what the gateway this build pins serves.
    if let Some((weights, verify)) = current.and_then(|sel| model_identity_lines(stores, sel, cx)) {
        col = col
            .child(
                div()
                    .id(SharedString::from(format!("{probe_prefix}-weights")))
                    .probe(
                        format!("{probe_prefix}/weights"),
                        gpui::Role::Label,
                        weights.clone(),
                    )
                    .text_xs()
                    .text_color(theme.muted_foreground)
                    .child(weights),
            )
            .child(
                div()
                    .id(SharedString::from(format!("{probe_prefix}-verify")))
                    .probe(
                        format!("{probe_prefix}/verify"),
                        gpui::Role::Label,
                        verify.clone(),
                    )
                    .text_xs()
                    .text_color(theme.muted_foreground)
                    .child(verify),
            );
    }
    col.into_any_element()
}

/// The two lines that identify an Eidola model choice: its weights hash
/// (shortened; the whole hash is in the catalog and on `/v1/models`) with its
/// source, and where to learn how to check them. `None` for a choice on any
/// other backend or one this build's catalog does not know.
pub fn model_identity_lines(
    stores: &Stores,
    selection: &str,
    cx: &gpui::App,
) -> Option<(SharedString, SharedString)> {
    let identity = stores.model_identity(selection)?;
    let short = short_hash(&identity.sha256);
    let source = format!(
        "{}@{}",
        identity.repo,
        &identity.revision[..identity.revision.len().min(7)]
    );
    Some((
        crate::i18n::msg::participants_model_weights(cx, short, source),
        crate::i18n::msg::participants_model_verify(cx, identity.doc_url),
    ))
}

/// The sentence a model notice is shown as. `local` says the choice is an
/// on-device model, whose one notice is about its file rather than a tag.
pub fn model_notice_text(
    notice: &eidola_app_core::model_catalog::ModelNotice,
    local: bool,
    cx: &gpui::App,
) -> SharedString {
    use eidola_app_core::model_catalog::ModelNotice;
    match notice {
        ModelNotice::Updated { tag, .. } if local => {
            crate::i18n::msg::participants_model_updated_local(cx, tag.clone())
        }
        ModelNotice::Updated { tag, .. } => {
            crate::i18n::msg::participants_model_updated(cx, tag.clone())
        }
        ModelNotice::NewerAvailable { tag, .. } => {
            crate::i18n::msg::participants_model_newer(cx, tag.clone())
        }
        ModelNotice::Retiring { retire_after, past } => {
            if *past {
                crate::i18n::msg::participants_model_retiring_past(cx, retire_after.clone())
            } else {
                crate::i18n::msg::participants_model_retiring(cx, retire_after.clone())
            }
        }
        ModelNotice::Retired => crate::i18n::msg::participants_model_retired(cx),
    }
}

/// True when a model reference routes to the **remote** eidola backend — the
/// condition (and only condition) for a router row's per-call cost note. The
/// registry answers it; an unloaded registry falls back to the reference's own
/// backend id, which `parse_model_ref` canonicalizes (a bare name is eidola).
pub fn is_remote_ref(stores: &Stores, selection: &str, cx: &gpui::App) -> bool {
    let backend_id = eidola_app_core::parse_model_ref(selection).backend_id;
    match stores.backends.read(cx).get(&backend_id) {
        Some(b) => b.kind == eidola_app_core::BackendKind::Eidola,
        None => backend_id == eidola_app_core::EIDOLA_BACKEND_ID,
    }
}

/// Where a [`router_field`] renders: the element ids and probe names it mints,
/// the copy it carries, and the scroll handle its dropdown tracks. The two
/// router surfaces (a template's, a space's) differ only in these.
pub struct RouterField<'a> {
    /// Prefix for element ids (`{id_prefix}-button`, `-menu`, `-opt-*`, `-cost`).
    pub id_prefix: &'static str,
    /// Prefix for probe names (`{probe_prefix}`, `/menu`, `/option/off`,
    /// `/option/{g}/{m}`, `/cost`).
    pub probe_prefix: &'static str,
    /// The selected reference; `None` is **Off** — the default and an ordinary
    /// choice, never a degraded one.
    pub selection: Option<&'a str>,
    pub open: bool,
    /// The mandatory per-call cost copy for a **remote** selection. Its wording
    /// is the surface's (a template's spaces vs this space), the rule is not:
    /// it is always visible whenever a remote reference is chosen.
    pub cost_note: &'static str,
    /// One quiet line saying what the router does, under the row.
    pub help: &'static str,
    pub picker_scroll: &'a ScrollHandle,
    /// Element id for the dropdown's overlay scroll indicator.
    pub scrollbar_id: &'static str,
}

/// The **router-model** picker — the same qualified references the chat model
/// picker offers, with **Off** leading the list (its resting label too), and the
/// per-call cost stated inline under the row whenever a remote reference is
/// selected.
///
/// Shared by the Space Templates pane and the space inspector, because the thing
/// it must not get wrong is the same in both: a remote router bills an inference
/// on every post, and that is disclosed in the row rather than on hover. Only
/// the ids, the probe names, and the wording of the cost line differ (see
/// [`RouterField`]).
pub fn router_field<V: 'static>(
    stores: &Stores,
    spec: RouterField<'_>,
    cx: &Context<V>,
    on_toggle: impl Fn(&mut V, &gpui::ClickEvent, &mut Window, &mut Context<V>) + 'static,
    on_pick: impl Fn(Option<&str>, &mut V, &mut Context<V>) + Clone + 'static,
) -> gpui::AnyElement {
    let theme = cx.theme();
    let RouterField {
        id_prefix,
        probe_prefix,
        selection,
        open,
        cost_note,
        help,
        picker_scroll,
        scrollbar_id,
    } = spec;
    let (name, backend) = match selection {
        Some(sel) => {
            let (n, b) = model_display(stores, sel, cx);
            (n, Some(b))
        }
        None => (crate::i18n::msg::participants_router_off(cx), None),
    };
    // One reading of the word for the resting label, the option's accessible
    // name and the option's own text: the three are the same choice, and a
    // locale that spelled them apart would name it three ways in one picker.
    let off = crate::i18n::msg::participants_router_off(cx);
    // The picker's *content* is which router is chosen — settled (it moves only
    // on a click) and otherwise unreachable to a screen reader, which would hear
    // "Router model" whether the space bills per post or not. Same shape as the
    // participant model field, deliberately.
    let value = picker_value(&name, backend.as_ref());

    let button = h_flex()
        .id(SharedString::from(format!("{id_prefix}-button")))
        .probe_value(
            probe_prefix,
            gpui::Role::Button,
            crate::i18n::msg::participants_router_label(cx),
            value,
        )
        .w_full()
        .px_2()
        .py_1()
        .gap_2()
        .items_center()
        .justify_between()
        .rounded_md()
        .border_1()
        .border_color(theme.border)
        .cursor_pointer()
        .hover(|s| s.bg(theme.secondary.opacity(0.5)))
        .child(
            h_flex()
                .gap_1p5()
                .items_baseline()
                .child(div().text_sm().child(name))
                .when_some(backend, |el, b| {
                    el.child(
                        div()
                            .text_xs()
                            .text_color(theme.muted_foreground)
                            .child(SharedString::from(format!("· {b}"))),
                    )
                }),
        )
        .child(
            div()
                .text_xs()
                .text_color(theme.muted_foreground)
                .child(crate::theme::disclosure(true)),
        )
        .on_click(cx.listener(on_toggle));

    let mut col = v_flex().w_full().gap_1().child(button);

    if open {
        let off_pick = on_pick.clone();
        let mut menu = v_flex()
            .id(SharedString::from(format!("{id_prefix}-menu")))
            .probe(
                format!("{probe_prefix}/menu"),
                gpui::Role::ListBox,
                crate::i18n::msg::participants_router_list(cx),
            )
            .w_full()
            .max_h(px(220.))
            .overflow_y_scroll()
            .track_scroll(picker_scroll)
            // Keep a router picker's wheel inside the bounded list instead of
            // also moving the settings/inspector pane behind it.
            .on_scroll(cx.listener(|_, _: &gpui::ScrollEvent, _, cx| {
                cx.stop_propagation();
            }))
            .py_1()
            .rounded_md()
            .border_1()
            .border_color(theme.border)
            .bg(theme.background)
            // Off leads the list: it is the default, and it is a choice.
            .child(
                div()
                    .id(SharedString::from(format!("{id_prefix}-opt-off")))
                    .probe(
                        format!("{probe_prefix}/option/off"),
                        gpui::Role::Button,
                        off.clone(),
                    )
                    .px_3()
                    .py_1()
                    .cursor_pointer()
                    .text_sm()
                    .hover(|s| s.bg(theme.secondary.opacity(0.6)))
                    .when(selection.is_none(), |el| el.text_color(theme.link))
                    .child(off)
                    .on_click(cx.listener(move |this, _, _, cx| off_pick(None, this, cx))),
            );
        for (gi, (header, models)) in model_groups(stores, cx).into_iter().enumerate() {
            // The header is node-less chrome; the backend has to ride each
            // option's own name (see `option_label`) — and here it is also the
            // billing difference.
            let group = SharedString::from(header);
            menu = menu.child(
                div()
                    .px_3()
                    .pt_2()
                    .pb_1()
                    .text_xs()
                    .text_color(theme.muted_foreground)
                    .child(group.clone()),
            );
            for (mi, (id, display)) in models.into_iter().enumerate() {
                let selected = selection == Some(id.as_str());
                let pick_id = id.clone();
                let on_pick = on_pick.clone();
                let display = SharedString::from(display);
                menu = menu.child(
                    div()
                        .id(SharedString::from(format!("{id_prefix}-opt-{gi}-{mi}")))
                        .probe(
                            format!("{probe_prefix}/option/{gi}/{mi}"),
                            gpui::Role::Button,
                            option_label(&display, &group),
                        )
                        .px_3()
                        .py_1()
                        .cursor_pointer()
                        .text_sm()
                        .hover(|s| s.bg(theme.secondary.opacity(0.6)))
                        .when(selected, |el| el.text_color(theme.link))
                        .child(display)
                        .on_click(
                            cx.listener(move |this, _, _, cx| on_pick(Some(&pick_id), this, cx)),
                        ),
                );
            }
        }
        col = col.child(div().relative().w_full().child(menu).child(
            crate::scrollbar::vertical_floating(scrollbar_id, picker_scroll),
        ));
    }

    // The cost note is exactly remote-conditional, and always visible when it
    // applies (a cost a person only discovers on hover is not disclosed).
    if selection.is_some_and(|sel| is_remote_ref(stores, sel, cx)) {
        col = col.child(
            div()
                .id(SharedString::from(format!("{id_prefix}-cost")))
                .probe(format!("{probe_prefix}/cost"), gpui::Role::Label, cost_note)
                .text_xs()
                .text_color(theme.warning)
                .child(cost_note),
        );
    }

    col.child(
        div()
            .text_xs()
            .text_color(theme.muted_foreground.opacity(0.8))
            .child(help),
    )
    .into_any_element()
}

pub fn field_label(label: &str, cx: &gpui::App) -> impl IntoElement {
    let theme = cx.theme();
    div()
        .text_xs()
        .text_color(theme.muted_foreground)
        .child(SharedString::from(label.to_string()))
}

/// A small selectable chip (mode toggle / notify option), styled like the
/// General pane's `choice_chip` — active gets the sidebar-accent pill.
pub fn mode_chip(
    id: SharedString,
    probe_name: SharedString,
    label: SharedString,
    active: bool,
    cx: &gpui::App,
    on_click: impl Fn(&gpui::ClickEvent, &mut Window, &mut gpui::App) + 'static,
) -> gpui::Stateful<gpui::Div> {
    let theme = cx.theme();
    let el = div()
        .id(id)
        .probe(probe_name, gpui::Role::Button, label.clone())
        .aria_selected(active)
        .cursor_pointer()
        .px_2()
        .py_0p5()
        .rounded_md()
        .text_sm();
    let el = if active {
        el.bg(theme.sidebar_accent)
            .text_color(theme.sidebar_accent_foreground)
    } else {
        el.text_color(theme.muted_foreground)
            .hover(|s| s.text_color(theme.foreground))
    };
    el.child(label).on_click(on_click)
}

/// A quiet ghost-style action button (Edit / Remove / Cancel / Save …) rendered
/// as a probed styled `div` — `.probe` doesn't apply to gpui-component's
/// `Button`, and this keeps the calm, book-like voice. `primary` fills it with
/// the accent (Save / Add); otherwise it's a quiet ghost.
pub fn ghost_button(
    id: SharedString,
    probe_name: SharedString,
    label: impl Into<SharedString>,
    primary: bool,
    cx: &gpui::App,
    on_click: impl Fn(&gpui::ClickEvent, &mut Window, &mut gpui::App) + 'static,
) -> gpui::Stateful<gpui::Div> {
    let label = label.into();
    ghost_button_labeled(id, probe_name, label.clone(), label, primary, cx, on_click)
}

/// [`ghost_button`] with the accessible name spelled separately from the
/// visible one — for the repeated verbs (Edit / Remove / …) whose row supplies
/// the subject the label is otherwise missing. Sighted readers get the subject
/// from the row; a screen reader hears five identical "Edit"s without it.
#[allow(clippy::too_many_arguments)]
pub fn ghost_button_labeled(
    id: SharedString,
    probe_name: SharedString,
    label: impl Into<SharedString>,
    aria: impl Into<SharedString>,
    primary: bool,
    cx: &gpui::App,
    on_click: impl Fn(&gpui::ClickEvent, &mut Window, &mut gpui::App) + 'static,
) -> gpui::Stateful<gpui::Div> {
    let theme = cx.theme();
    let el = div()
        .id(id)
        .probe(probe_name, gpui::Role::Button, aria)
        .cursor_pointer()
        .px_2p5()
        .py_1()
        .rounded_md()
        .text_sm();
    let label = label.into();
    let el = if primary {
        el.bg(theme.primary)
            .text_color(theme.primary_foreground)
            .hover(|s| s.opacity(0.9))
    } else {
        el.text_color(theme.muted_foreground).hover(|s| {
            s.bg(theme.secondary.opacity(0.6))
                .text_color(theme.foreground)
        })
    };
    el.child(label).on_click(on_click)
}

/// A centered "couldn't load — retry" panel for a failed *initial* store load
/// (vs `error_banner`, the inline write-error strip), so a `Loadable::Failed`
/// never renders as a plausible-empty surface. `retry_probe` is the button's
/// probe name — **and its element id**, because the probe name is already
/// required to be unique per painted element, which is exactly what an element
/// id must be.
///
/// A hard-coded id here was a defect the moment a second caller could co-render:
/// the space inspector's Space and Participants sections read different stores,
/// fail independently, and stand in one panel with no intervening ids, so both
/// buttons resolved to the same `GlobalElementId`. gpui keys per-element state
/// on that id and derives each AccessKit node id from its hash, so the pair
/// shared one `pending_mouse_down` — the first panel's capture-phase mouse-up
/// handler swallowed the press armed on the second — and the second's a11y node
/// was a duplicate id (a `debug_assert`, silently dropped in release). Deriving
/// the id from the probe makes every present and future caller distinct by
/// construction. Regression: `each_failed_section_gets_a_retry_of_its_own`.
///
/// `headline` and `retry_label` are `SharedString`s rather than `&'static str`
/// because a localized surface has neither at compile time (the message is
/// formatted per locale); the callers still on English literals pass them
/// unchanged. **The retry label is the caller's** for the same reason: a shared
/// default here would translate one word of a panel whose headline is still
/// English, which reads worse than a consistently English one.
pub fn load_error_panel(
    retry_probe: &'static str,
    headline: impl Into<SharedString>,
    detail: &str,
    retry_label: impl Into<SharedString>,
    cx: &gpui::App,
    on_retry: impl Fn(&gpui::ClickEvent, &mut Window, &mut gpui::App) + 'static,
) -> impl IntoElement {
    let theme = cx.theme();
    let retry_label = retry_label.into();
    v_flex()
        .w_full()
        .py_8()
        .gap_2()
        .items_center()
        .child(
            div()
                .text_sm()
                .text_color(theme.foreground)
                .child(headline.into()),
        )
        .child(
            div()
                .max_w(px(360.))
                .text_center()
                .text_xs()
                .text_color(theme.muted_foreground)
                .child(SharedString::from(detail.to_string())),
        )
        .child(ghost_button(
            SharedString::from(retry_probe),
            SharedString::from(retry_probe),
            retry_label,
            true,
            cx,
            on_retry,
        ))
}

pub fn error_banner(message: &str, cx: &gpui::App) -> impl IntoElement {
    let theme = cx.theme();
    h_flex()
        .gap_2()
        .px_3()
        .py_2()
        .rounded_md()
        .bg(theme.danger.opacity(0.08))
        .text_color(theme.danger)
        .child(Label::new(SharedString::from(message.to_string())))
}
