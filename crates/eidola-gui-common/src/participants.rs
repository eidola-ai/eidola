//! **Participant field helpers** — the shared vocabulary every surface that
//! edits participants speaks.
//!
//! There are four of them: the space inspector's Participants section
//! (`space_view::inspector_participants`), the Agents and Space Templates
//! settings panes, and the inspector's Space section (for the router picker and
//! the cascade stepper alone). They share one voice and one set of controls so a
//! model picked in one place reads the same as a model picked in another — and
//! so the two router pickers cannot drift on the thing they must not get wrong
//! (the per-call cost of a remote router).
//!
//! What lives here: the notify-policy vocabulary, the default agent charter,
//! the reasoning field, the model/router picker fields (with their grouped
//! catalogs, accessible names and keyboard model), the cascade stepper, the
//! chips and ghost buttons, and the two error surfaces (`load_error_panel` for a
//! failed read, `error_banner` for a refused write).
//!
//! **What is localized here.** The words these helpers render themselves, and
//! the ones their callers repeat (Name, Save, Remove …), come from
//! `locales/*/participants.ftl`. Labels a caller passes in (`field_label`,
//! `ghost_button`, `mode_chip`, `load_error_panel`, [`RouterField`]'s two notes)
//! are the caller's messages. Two things are never translated: a backend's
//! registered name, which is data, and [`DEFAULT_AGENT_SYSTEM_PROMPT`], which a
//! model reads.

use gpui::{
    Context, FocusHandle, InteractiveElement, IntoElement, ParentElement, ScrollHandle,
    SharedString, StatefulInteractiveElement, Styled, Window, div, prelude::FluentBuilder, px,
};
use gpui_component::{ActiveTheme, h_flex, label::Label, v_flex};

use crate::i18n::msg;
use crate::probe::Probe as _;
use crate::stores::Stores;

/// The three notify-policy values, as the schema stores them, in the order the
/// choice is offered. [`notify_label`] says what each reads as.
pub const NOTIFY_POLICIES: [&str; 3] = ["explicit", "human", "all"];

/// The system prompt a newly created agent participant starts from — a short,
/// general-purpose charter rather than a persona, so the field arrives filled
/// with something honest that a person can edit down or replace. Shared so
/// every participant-creating surface offers the same starting point.
// not localized: a prompt a model reads
pub const DEFAULT_AGENT_SYSTEM_PROMPT: &str = "You are a participant in a shared conversation. Answer plainly, say when \
     you are unsure, and keep replies as short as the question allows.";

/// What a notify policy reads as on its own chip, after "Responds". A sentence
/// that says when somebody responds is its own message, selecting on the policy.
/// An unknown policy reads as the most restrained one.
pub fn notify_label(policy: &str, cx: &gpui::App) -> SharedString {
    match policy {
        "human" => msg::participants_notify_human(cx),
        "all" => msg::participants_notify_all(cx),
        _ => msg::participants_notify_explicit(cx),
    }
}

/// The **Responds** choice: the three policies as a named row of chips.
pub fn notify_field<V: 'static>(
    current: &str,
    id_prefix: &str,
    probe_prefix: &str,
    cx: &Context<V>,
    on_pick: impl Fn(&'static str, &mut V, &mut Context<V>) + Clone + 'static,
) -> gpui::Stateful<gpui::Div> {
    let mut row = h_flex()
        .id(SharedString::from(format!("{id_prefix}-notify")))
        .probe(
            SharedString::from(format!("{probe_prefix}/notify")),
            gpui::Role::Group,
            msg::participants_responds(cx),
        )
        .gap_1()
        .flex_wrap();
    for value in NOTIFY_POLICIES {
        let on_pick = on_pick.clone();
        row = row.child(mode_chip(
            SharedString::from(format!("{id_prefix}-notify-{value}")),
            SharedString::from(format!("{probe_prefix}/notify/{value}")),
            notify_label(value, cx),
            current == value,
            cx,
            cx.listener(move |this, _, _, cx| on_pick(value, this, cx)),
        ));
    }
    row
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

/// Why a text field's value was refused, beneath the field: an `Alert`, so it
/// is announced as the refusal it is.
pub fn field_refusal(
    id: SharedString,
    probe_name: SharedString,
    text: SharedString,
    cx: &gpui::App,
) -> impl IntoElement + use<> {
    div()
        .id(id)
        .probe(probe_name, gpui::Role::Alert, text.clone())
        .text_xs()
        .text_color(cx.theme().danger)
        .child(text)
}

/// A text field's accessible name: its label, joined by what is wrong with its
/// value while that is refused. The input widget takes a name and no
/// description, so this is what ties the two together for a reader who comes
/// back to the field.
pub fn field_name(
    label: SharedString,
    refusal: Option<&SharedString>,
    cx: &gpui::App,
) -> SharedString {
    match refusal {
        Some(problem) => {
            msg::participants_field_refused(cx, label.to_string(), problem.to_string())
        }
        None => label,
    }
}

/// A participant's (or template's) name field: the label, the input, and, after
/// a Save refused because it is blank (`refused`), why. The refusal goes once
/// there is something in the field.
pub fn name_field<V: 'static>(
    state: &gpui::Entity<gpui_component::input::InputState>,
    label: SharedString,
    refused: bool,
    id: &str,
    probe_name: &str,
    cx: &Context<V>,
) -> gpui::Div {
    let refusal = (refused && state.read(cx).value().trim().is_empty())
        .then(|| msg::participants_name_required(cx));
    let name = field_name(label.clone(), refusal.as_ref(), cx);
    v_flex()
        .w_full()
        .gap_2()
        .child(field_label(&label, cx))
        .child(
            div()
                .id(SharedString::from(id.to_string()))
                .probe_bounds(
                    SharedString::from(probe_name.to_string()),
                    gpui::Role::TextInput,
                    name.clone(),
                )
                .child(
                    gpui_component::input::Input::new(state)
                        .aria_label(name)
                        .py(crate::theme::INPUT_PY),
                ),
        )
        .when_some(refusal, |el, text| {
            el.child(field_refusal(
                SharedString::from(format!("{id}-refused")),
                SharedString::from(format!("{probe_name}/refused")),
                text,
                cx,
            ))
        })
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
    let label = msg::participants_seed_label(cx);
    let refusal = refused.then(|| {
        msg::participants_seed_invalid(cx, eidola_app_core::MAX_PARTICIPANT_SEED.to_string())
    });
    let name = field_name(label.clone(), refusal.as_ref(), cx);
    let help = msg::participants_seed_help(cx);
    v_flex()
        .w_full()
        .gap_1()
        .child(field_label(&label, cx))
        .child(
            div()
                .id(SharedString::from(format!("{id_prefix}-seed-wrap")))
                .probe_bounds(
                    SharedString::from(format!("{probe_prefix}/seed")),
                    gpui::Role::TextInput,
                    name.clone(),
                )
                .child(
                    gpui_component::input::Input::new(state)
                        .aria_label(name)
                        .py(crate::theme::INPUT_PY),
                ),
        )
        .when_some(refusal, |el, text| {
            el.child(field_refusal(
                SharedString::from(format!("{id_prefix}-seed-refused")),
                SharedString::from(format!("{probe_prefix}/seed/refused")),
                text,
                cx,
            ))
        })
        .child(
            div()
                .id(SharedString::from(format!("{id_prefix}-seed-help")))
                .probe(
                    SharedString::from(format!("{probe_prefix}/seed/help")),
                    gpui::Role::Label,
                    help.clone(),
                )
                .text_xs()
                .text_color(muted.opacity(0.8))
                .child(help),
        )
        .into_any_element()
}

/// The narrowest and widest cascade limit the stepper reaches.
pub const CASCADE_LIMITS: std::ops::RangeInclusive<i64> = 1..=99;

/// The **cascade limit** as a small −/+ stepper: the value on a node of its
/// own, between two buttons that each carry the value too. A press moves the
/// value of the button that holds the keyboard, which is what assistive
/// technology reads out again; the number beside it is not focused, so its own
/// change would go unsaid.
///
/// At a limit the button past it is disabled, says why in its description, and
/// does nothing — but stays focusable, so the press that reached the limit does
/// not take the keyboard with it.
pub fn cascade_stepper<V: 'static>(
    limit: i64,
    id_prefix: &str,
    probe_prefix: &str,
    cx: &Context<V>,
    on_step: impl Fn(i64, &mut V, &mut Context<V>) + Clone + 'static,
) -> impl IntoElement {
    let shown = SharedString::from(crate::i18n::fmt::number(cx, limit));
    let button = |suffix: &str, glyph: &'static str, name, delta: i64, at_limit: bool, why| {
        let on_step = on_step.clone();
        ghost_button_with(
            SharedString::from(format!("{id_prefix}-{suffix}")),
            SharedString::from(format!("{probe_prefix}/{suffix}")),
            glyph,
            name,
            Some(shown.clone()),
            false,
            cx,
            cx.listener(move |this, _, _, cx| {
                if !at_limit {
                    on_step(delta, this, cx)
                }
            }),
        )
        .when(at_limit, |el| {
            el.opacity(0.4).aria_disabled(true).aria_description(why)
        })
    };
    h_flex()
        .gap_1()
        .items_center()
        .child(button(
            "dec",
            "−",
            msg::participants_cascade_decrease(cx),
            -1,
            limit <= *CASCADE_LIMITS.start(),
            msg::participants_cascade_lowest(cx),
        ))
        .child(
            div()
                .id(SharedString::from(format!("{id_prefix}-value")))
                .probe_value(
                    SharedString::from(probe_prefix.to_string()),
                    gpui::Role::Label,
                    msg::participants_cascade(cx),
                    shown.clone(),
                )
                .aria_numeric_value(limit as f64)
                .aria_min_numeric_value(*CASCADE_LIMITS.start() as f64)
                .aria_max_numeric_value(*CASCADE_LIMITS.end() as f64)
                .min_w(px(24.))
                .text_center()
                .text_sm()
                .child(shown.clone()),
        )
        .child(button(
            "inc",
            "+",
            msg::participants_cascade_increase(cx),
            1,
            limit >= *CASCADE_LIMITS.end(),
            msg::participants_cascade_highest(cx),
        ))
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
    let name = msg::participants_reasoning_label(cx);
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
            eidola_app_core::LOCAL_BACKEND_ID => msg::participants_backend_local(cx).to_string(),
            other => other.to_string(),
        });
    // An Eidola pin reads as its tag and the weights it holds to, never as
    // the raw digest reference.
    if let Ok(eidola_app_core::model_reference::ModelReference::Pin { tag, sha256 }) =
        eidola_app_core::model_reference::ModelReference::parse(&mref.model)
    {
        return (
            msg::participants_model_pinned(cx, tag.to_string(), short_hash(sha256)),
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
                .unwrap_or_else(|| msg::participants_backend_local(cx).to_string());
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
            msg::participants_model_via(cx, catalog.backend.display_name.clone()).to_string()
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
                        msg::participants_model_unavailable(cx, text).to_string()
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
                            msg::participants_model_pinned(cx, tag.clone(), short_hash(sha256))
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

/// The keyboard half of one open-or-closed picker, kept between frames under
/// the picker's own element id: the button's focus handle, one per option, and
/// whether the last frame showed the list.
struct PickerFocus {
    button: FocusHandle,
    options: Vec<FocusHandle>,
    open: bool,
}

/// One option of a [`picker`]. `id` is `None` for the router's **Off**.
struct PickerOption {
    /// Appended to the picker's element-id and probe prefixes.
    key: (String, String),
    id: Option<String>,
    display: SharedString,
    label: SharedString,
    selected: bool,
}

/// What a [`picker`] shows, and where.
struct Picker<'a> {
    id_prefix: SharedString,
    probe_prefix: SharedString,
    label: SharedString,
    list_label: SharedString,
    /// The chosen model and its backend, as the resting button shows them.
    name: SharedString,
    backend: Option<SharedString>,
    open: bool,
    /// An option before the first group, for the picker that has one.
    leading: Option<PickerOption>,
    selection: Option<&'a str>,
    scroll: &'a ScrollHandle,
    scrollbar_id: &'static str,
}

/// **The dropdown both model pickers are**: a button that says what is chosen,
/// and while `open` a list of the choices under it.
///
/// The keyboard follows the list. Opening it from the button moves focus to the
/// chosen option (the first, when none is); ↑ ↓ Home and End move between
/// options and Enter picks one; and when the list closes over an option that
/// held the keyboard — by a pick, or by whichever surface owns Escape — focus
/// goes back to the button. A list that shrinks past that option passes focus to
/// its last one. The list is one tab stop, at the option the
/// keyboard is on. A list opened while something else holds the keyboard takes
/// nothing from it.
fn picker<V: 'static>(
    stores: &Stores,
    spec: Picker<'_>,
    window: &mut Window,
    cx: &mut Context<V>,
    on_toggle: impl Fn(&mut V, &gpui::ClickEvent, &mut Window, &mut Context<V>) + 'static,
    on_pick: impl Fn(Option<&str>, &mut V, &mut Context<V>) + Clone + 'static,
) -> gpui::Div {
    let Picker {
        id_prefix,
        probe_prefix,
        label,
        list_label,
        name,
        backend,
        open,
        leading,
        selection,
        scroll,
        scrollbar_id,
    } = spec;
    let groups = if open {
        model_groups(stores, cx)
    } else {
        Vec::new()
    };
    // Each run of options under its header; the leading option has none.
    let mut runs: Vec<(Option<SharedString>, Vec<PickerOption>)> = Vec::new();
    if open && let Some(leading) = leading {
        runs.push((None, vec![leading]));
    }
    for (gi, (header, models)) in groups.into_iter().enumerate() {
        // The header has no node of its own, so an option's accessible name
        // carries the backend (see `option_label`).
        let group = SharedString::from(header);
        let options = models
            .into_iter()
            .enumerate()
            .map(|(mi, (id, display))| {
                let display = SharedString::from(display);
                PickerOption {
                    key: (format!("{gi}-{mi}"), format!("{gi}/{mi}")),
                    label: option_label(&display, &group),
                    selected: selection == Some(id.as_str()),
                    id: Some(id),
                    display,
                }
            })
            .collect();
        runs.push((Some(group), options));
    }
    let count: usize = runs.iter().map(|(_, options)| options.len()).sum();
    // Where each option sits among the list's children, headers included: what
    // the scroll handle counts in.
    let mut rows = Vec::with_capacity(count);
    let mut child = 0;
    for (header, options) in &runs {
        child += usize::from(header.is_some());
        for _ in options {
            rows.push(child);
            child += 1;
        }
    }
    let chosen = runs
        .iter()
        .flat_map(|(_, options)| options)
        .position(|o| o.selected)
        .unwrap_or(0);

    let state = window.use_keyed_state(
        SharedString::from(format!("{id_prefix}-picker-focus")),
        cx,
        |_, cx| PickerFocus {
            button: cx.focus_handle(),
            options: Vec::new(),
            open: false,
        },
    );
    let (button_focus, option_focus, was_open) = state.update(cx, |s, cx| {
        let was_open = std::mem::replace(&mut s.open, open);
        // A closed picker keeps last frame's handles until the check below has
        // asked them, and the next open mints what it is short of.
        while s.options.len() < count {
            s.options.push(cx.focus_handle());
        }
        (s.button.clone(), s.options.clone(), was_open)
    });
    let focused = option_focus.iter().position(|h| h.is_focused(window));
    let move_to = if open && !was_open && count > 0 && button_focus.is_focused(window) {
        scroll.scroll_to_item(rows[chosen]);
        Some(option_focus[chosen].clone())
    } else if !open && was_open && focused.is_some() {
        Some(button_focus.clone())
    } else if open && focused.is_some_and(|at| at >= count) {
        // The list is shorter than it was: a backend or its models went.
        match count.checked_sub(1) {
            Some(last) => {
                scroll.scroll_to_item(rows[last]);
                Some(option_focus[last].clone())
            }
            None => Some(button_focus.clone()),
        }
    } else {
        None
    };
    if let Some(target) = move_to {
        window.defer(cx, move |window, cx| window.focus(&target, cx));
    }

    let value = picker_value(&name, backend.as_ref());
    let covered = crate::focus::tab_stops_suppressed();
    let theme = cx.theme();
    let button = h_flex()
        .id(SharedString::from(format!("{id_prefix}-button")))
        .probe_value(probe_prefix.clone(), gpui::Role::Button, label, value)
        .aria_expanded(open)
        .track_focus(&button_focus.tab_index(0).tab_stop(!covered))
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

    let col = v_flex().w_full().gap_1().child(button);
    if !open {
        return col;
    }

    let key_focus = option_focus.clone();
    let key_scroll = scroll.clone();
    let mut menu = v_flex()
        .id(SharedString::from(format!("{id_prefix}-menu")))
        .probe(
            format!("{probe_prefix}/menu"),
            gpui::Role::ListBox,
            list_label,
        )
        .w_full()
        .max_h(px(220.))
        .overflow_y_scroll()
        .track_scroll(scroll)
        // Keep a model picker's wheel inside the bounded list instead of
        // also moving the settings/inspector pane behind it.
        .on_scroll(cx.listener(|_, _: &gpui::ScrollEvent, _, cx| {
            cx.stop_propagation();
        }))
        .on_key_down(move |ev: &gpui::KeyDownEvent, window, cx| {
            if ev.keystroke.modifiers.modified() {
                return;
            }
            let Some(at) = key_focus.iter().position(|h| h.is_focused(window)) else {
                return;
            };
            let last = rows.len().saturating_sub(1);
            let to = match ev.keystroke.key.as_str() {
                "up" => at.saturating_sub(1),
                "down" => (at + 1).min(last),
                "home" => 0,
                "end" => last,
                _ => return,
            };
            cx.stop_propagation();
            key_scroll.scroll_to_item(rows[to]);
            window.focus(&key_focus[to], cx);
        })
        .py_1()
        .rounded_md()
        .border_1()
        .border_color(theme.border)
        .bg(theme.background);
    if count == 0 {
        let empty = msg::participants_model_list_empty(cx);
        menu = menu.child(
            div()
                .id(SharedString::from(format!("{id_prefix}-empty")))
                .probe(
                    format!("{probe_prefix}/empty"),
                    gpui::Role::Label,
                    empty.clone(),
                )
                .px_3()
                .py_2()
                .text_sm()
                .text_color(theme.muted_foreground)
                .child(empty),
        );
    }
    // The list's one tab stop: the option holding the keyboard, else the one a
    // keyboard arriving here should land on.
    let stop = focused.filter(|i| *i < count).unwrap_or(chosen);
    let mut index = 0;
    for (header, options) in runs {
        if let Some(header) = header {
            menu = menu.child(
                div()
                    .px_3()
                    .pt_2()
                    .pb_1()
                    .text_xs()
                    .text_color(theme.muted_foreground)
                    .child(header),
            );
        }
        for option in options {
            let PickerOption {
                key: (id_key, probe_key),
                id,
                display,
                label,
                selected,
            } = option;
            let on_pick = on_pick.clone();
            let focus = option_focus[index]
                .clone()
                .tab_index(0)
                .tab_stop(index == stop && !covered);
            menu = menu.child(
                div()
                    .id(SharedString::from(format!("{id_prefix}-opt-{id_key}")))
                    .probe(
                        format!("{probe_prefix}/option/{probe_key}"),
                        gpui::Role::ListBoxOption,
                        label,
                    )
                    .aria_selected(selected)
                    .aria_position_in_set(index)
                    .aria_size_of_set(count)
                    .track_focus(&focus)
                    .px_3()
                    .py_1()
                    .cursor_pointer()
                    .text_sm()
                    .hover(|s| s.bg(theme.secondary.opacity(0.6)))
                    .when(selected, |el| el.text_color(theme.link))
                    .child(display)
                    .on_click(cx.listener(move |this, _, _, cx| on_pick(id.as_deref(), this, cx))),
            );
            index += 1;
        }
    }
    // The dropdown overflows its max-height with enough models, scrolling
    // independently of the pane around it — so it carries its own overlay
    // indicator, a sibling of the scroll container inside a `relative`
    // wrapper (a bounded popover, so no window-corner clearance).
    col.child(
        div()
            .relative()
            .w_full()
            .child(menu)
            .child(crate::scrollbar::vertical_floating(scrollbar_id, scroll)),
    )
}

/// A model-picker dropdown field shared by the inspector's Participants section
/// and the Agents and Templates panes: a button showing the current model, plus
/// (when `open`) a grouped list of selectable models. `on_pick` receives the
/// chosen model id.
// Distinct, non-groupable params (data, open-state, the picker's scroll handle,
// two callbacks) — a config struct would obscure more than it'd tidy.
#[allow(clippy::too_many_arguments)]
pub fn model_field<V: 'static>(
    stores: &Stores,
    current: Option<&str>,
    open: bool,
    probe_prefix: SharedString,
    picker_scroll: &ScrollHandle,
    window: &mut Window,
    cx: &mut Context<V>,
    on_toggle: impl Fn(&mut V, &gpui::ClickEvent, &mut Window, &mut Context<V>) + 'static,
    on_pick: impl Fn(&str, &mut V, &mut Context<V>) + Clone + 'static,
) -> gpui::AnyElement {
    let (name, backend) = match current {
        Some(sel) if !sel.is_empty() => {
            let (n, b) = model_display(stores, sel, cx);
            (n, Some(b))
        }
        _ => (msg::participants_model_unset(cx), None),
    };
    let mut col = picker(
        stores,
        Picker {
            id_prefix: probe_prefix.clone(),
            probe_prefix: probe_prefix.clone(),
            label: msg::participants_model_label(cx),
            list_label: msg::participants_model_list(cx),
            name,
            backend,
            open,
            leading: None,
            selection: current,
            scroll: picker_scroll,
            scrollbar_id: "model-picker-scrollbar",
        },
        window,
        cx,
        on_toggle,
        move |id, this: &mut V, cx| {
            if let Some(id) = id {
                on_pick(id, this, cx)
            }
        },
    );
    let theme = cx.theme();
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
        msg::participants_model_weights(cx, short, source),
        msg::participants_model_verify(cx, identity.doc_url),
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
            msg::participants_model_updated_local(cx, tag.clone())
        }
        ModelNotice::Updated { tag, .. } => msg::participants_model_updated(cx, tag.clone()),
        ModelNotice::NewerAvailable { tag, .. } => msg::participants_model_newer(cx, tag.clone()),
        ModelNotice::Retiring { retire_after, past } => {
            // A date this build cannot read is shown as the catalog wrote it.
            let date = crate::i18n::fmt::Date::parse_iso(retire_after)
                .map(|d| crate::i18n::fmt::date(cx, d))
                .unwrap_or_else(|| retire_after.clone());
            if *past {
                msg::participants_model_retiring_past(cx, date)
            } else {
                msg::participants_model_retiring(cx, date)
            }
        }
        ModelNotice::Retired => msg::participants_model_retired(cx),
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
    pub cost_note: SharedString,
    /// One quiet line saying what the router does, under the row.
    pub help: SharedString,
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
    window: &mut Window,
    cx: &mut Context<V>,
    on_toggle: impl Fn(&mut V, &gpui::ClickEvent, &mut Window, &mut Context<V>) + 'static,
    on_pick: impl Fn(Option<&str>, &mut V, &mut Context<V>) + Clone + 'static,
) -> gpui::AnyElement {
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
    // One reading of the word for the resting label, the option's accessible
    // name and the option's own text: the three are the same choice.
    let off = msg::participants_router_off(cx);
    let (name, backend) = match selection {
        Some(sel) => {
            let (n, b) = model_display(stores, sel, cx);
            (n, Some(b))
        }
        None => (off.clone(), None),
    };
    let mut col = picker(
        stores,
        Picker {
            id_prefix: id_prefix.into(),
            probe_prefix: probe_prefix.into(),
            label: msg::participants_router_label(cx),
            list_label: msg::participants_router_list(cx),
            name,
            backend,
            open,
            // Off leads the list: it is the default, and it is a choice.
            leading: Some(PickerOption {
                key: ("off".into(), "off".into()),
                id: None,
                display: off.clone(),
                label: off,
                selected: selection.is_none(),
            }),
            selection,
            scroll: picker_scroll,
            scrollbar_id,
        },
        window,
        cx,
        on_toggle,
        on_pick,
    );
    let theme = cx.theme();

    // The cost note is exactly remote-conditional, and always visible when it
    // applies (a cost a person only discovers on hover is not disclosed).
    if selection.is_some_and(|sel| is_remote_ref(stores, sel, cx)) {
        col = col.child(
            div()
                .id(SharedString::from(format!("{id_prefix}-cost")))
                .probe(
                    format!("{probe_prefix}/cost"),
                    gpui::Role::Label,
                    cost_note.clone(),
                )
                .text_xs()
                .text_color(theme.warning)
                .child(cost_note),
        );
    }

    col.child(
        div()
            .id(SharedString::from(format!("{id_prefix}-help")))
            .probe(
                format!("{probe_prefix}/help"),
                gpui::Role::Label,
                help.clone(),
            )
            .text_xs()
            .text_color(theme.muted_foreground.opacity(0.8))
            .child(help),
    )
    .into_any_element()
}

/// One quiet line of settled text, on a node of its own so that it is read
/// where it stands. The probe name doubles as the element id.
pub fn quiet_line(
    probe_name: impl Into<SharedString>,
    text: SharedString,
    cx: &gpui::App,
) -> gpui::Stateful<gpui::Div> {
    let probe_name = probe_name.into();
    div()
        .id(probe_name.clone())
        .probe(probe_name, gpui::Role::Label, text.clone())
        .text_xs()
        .text_color(cx.theme().muted_foreground.opacity(0.8))
        .child(text)
}

/// Keep an open field's placeholder in the reader's language. It lives in the
/// field's own state, so a form that is already open when the language changes
/// is the one place its words would not follow.
pub fn sync_placeholder<S: PlaceholderField>(
    state: &gpui::Entity<S>,
    text: SharedString,
    window: &mut Window,
    cx: &mut gpui::App,
) {
    if state.read(cx).shown_placeholder() != text {
        state.update(cx, |s, cx| s.show_placeholder(text, window, cx));
    }
}

/// The two field states [`sync_placeholder`] reaches, one line and several.
pub trait PlaceholderField: Sized + 'static {
    fn shown_placeholder(&self) -> SharedString;
    fn show_placeholder(&mut self, text: SharedString, window: &mut Window, cx: &mut Context<Self>);
}

macro_rules! placeholder_field {
    ($($state:ty),*) => {$(
        impl PlaceholderField for $state {
            fn shown_placeholder(&self) -> SharedString {
                self.presentation().placeholder().clone()
            }
            fn show_placeholder(
                &mut self,
                text: SharedString,
                window: &mut Window,
                cx: &mut Context<Self>,
            ) {
                self.set_placeholder(text, window, cx);
            }
        }
    )*};
}

placeholder_field!(
    gpui_component::input::InputState,
    gpui_component::input::TextareaState
);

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
    ghost_button_with(id, probe_name, label, aria, None, primary, cx, on_click)
}

/// [`ghost_button_labeled`], with the accessible value of a button that has
/// one (a stepper's, which reads out what a press changed).
#[allow(clippy::too_many_arguments)]
fn ghost_button_with(
    id: SharedString,
    probe_name: SharedString,
    label: impl Into<SharedString>,
    aria: impl Into<SharedString>,
    value: Option<SharedString>,
    primary: bool,
    cx: &gpui::App,
    on_click: impl Fn(&gpui::ClickEvent, &mut Window, &mut gpui::App) + 'static,
) -> gpui::Stateful<gpui::Div> {
    let theme = cx.theme();
    let el = div().id(id);
    let el = match value {
        Some(value) => el.probe_value(probe_name, gpui::Role::Button, aria, value),
        None => el.probe(probe_name, gpui::Role::Button, aria),
    };
    let el = el.cursor_pointer().px_2p5().py_1().rounded_md().text_sm();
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
/// The headline is an `Alert` with the detail as its value, so the failure is
/// said and not only drawn.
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
    let headline = headline.into();
    let detail = SharedString::from(detail.to_string());
    v_flex()
        .w_full()
        .py_8()
        .gap_2()
        .items_center()
        .child(
            div()
                .id(SharedString::from(format!("{retry_probe}-message")))
                .probe_value(
                    SharedString::from(format!("{retry_probe}/message")),
                    gpui::Role::Alert,
                    headline.clone(),
                    detail.clone(),
                )
                .text_sm()
                .text_color(theme.foreground)
                .child(headline),
        )
        .child(
            div()
                .max_w(px(360.))
                .text_center()
                .text_xs()
                .text_color(theme.muted_foreground)
                .child(detail),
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
