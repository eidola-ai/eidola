//! The inspector's **Participants** section (task 26, wave 26.3) — who is in
//! this conversation, and how each of them answers.
//!
//! This is where the standalone Participants window went. Per-space
//! configuration belongs visually inside the space (task 26's decision), and
//! participants are the per-space setting people actually change, so the roster
//! sits under [`super::inspector`]'s Space section in the same Settings voice:
//! quiet section header, ruled rows, label-left/control-right.
//!
//! **A row is a disclosure, and the disclosure is the editor.** The panel is
//! 320px wide, so a resting row says only what identifies a member (name, the
//! "shared" tag, `model · backend`); opening it grows the full editor — system
//! prompt, model, notify policy, and, for a referenced global, the
//! edit-everywhere-vs-override-here fork. One is open at a time: the editor owns
//! live `InputState` entities and an explicit Save, and a panel this narrow with
//! several open at once is a scroll, not a surface.
//!
//! **The fork** (unchanged from the window it replaces): a participant is either
//! **owned** by this space (`source == ParticipantSource::Owned` — one editor, writing its own
//! config) or a **referenced global** (`source == ParticipantSource::Referenced`), whose editor
//! carries a mode toggle — **Everyone** writes the shared global's own config
//! (`ParticipantsStore::update_everywhere`), **This space only** writes the
//! per-membership override (`ParticipantsStore::set_override`; a cleared field
//! inherits). Switching modes re-seeds the fields from that mode's source.
//!
//! **Where the data lives.** The membership is
//! [`crate::stores::ParticipantsStore`]'s, keyed per space and refreshed on
//! `Change::Participants` — so two windows on one space agree and neither owns a
//! private copy. Only the transient editing bits (which row is open, its input
//! buffers, which picker is open) are view fields.

use eidola_app_core::{ParticipantKind, ParticipantSource};
use std::collections::HashMap;

use eidola_app_core::{
    NewParticipant, ParticipantInfo, ParticipantOverride, ParticipantReference, ParticipantUpdate,
    ReasoningEffort,
};
use gpui::{
    AnyElement, AppContext, Context, Entity, InteractiveElement, IntoElement, ParentElement,
    SharedString, StatefulInteractiveElement, Styled, Window, div, prelude::FluentBuilder as _, px,
};
use gpui_component::{
    ActiveTheme, StyledExt as _, h_flex,
    input::{InputState, Textarea, TextareaState},
    v_flex,
};

use crate::i18n::msg;
use crate::participants::{
    DEFAULT_AGENT_SYSTEM_PROMPT, EditMode, error_banner, field_label, ghost_button,
    ghost_button_labeled, load_error_panel, mode_chip, model_display, model_field, name_field,
    notify_field, picker_value, quiet_line, reasoning_field, sync_placeholder,
};
use crate::probe::Probe as _;
use crate::space::display_name_for_participant;

use super::SpaceView;

/// Row height for the virtualized invite-candidate list. One line by
/// construction (a name, and where a space-owned agent works today), so
/// `uniform_list`'s single-measure layout holds.
const INVITE_ROW_H: gpui::Pixels = gpui::px(22.);

/// The candidate list stops growing here — a form inside a 320px panel, not a
/// page. Below it the list is exactly as tall as its rows.
const INVITE_LIST_MAX_H: gpui::Pixels = gpui::px(180.);

/// The open editor for one participant — the row's disclosure. Holds the field
/// inputs plus the working model/notify/mode, and (for a referenced global) the
/// reference detail the two modes seed from.
pub(crate) struct ParticipantEdit {
    /// The form subtree's focus handle — the handback asks **containment**, not
    /// an enumeration of this form's inputs (see
    /// [`SpaceView::inspector_participant_field_focused`]).
    focus: gpui::FocusHandle,
    pub(crate) participant_id: String,
    kind: ParticipantKind,
    is_referenced: bool,
    reference: Option<ParticipantReference>,
    label: Entity<InputState>,
    system_prompt: Entity<TextareaState>,
    /// The agent's seed as typed: blank for none
    /// ([`eidola_app_core::parse_participant_seed`]). The participant row's
    /// own setting, with no per-space override, so it is shown and written
    /// only when the editor edits the participant itself.
    seed: Entity<InputState>,
    /// Save was pressed over a seed that is not one: the field says so, and
    /// nothing is written until it is.
    seed_refused: bool,
    /// Save (or Share) was pressed over a blank name: the field says so.
    name_refused: bool,
    /// The working model selection (`None` = no model set).
    model_ref: Option<String>,
    notify_policy: String,
    /// The participant row's own reasoning setting: no membership overrides
    /// it, so a referenced global's is edited only everywhere.
    reasoning_effort: Option<ReasoningEffort>,
    mode: EditMode,
    /// Whether "Share this agent…" has been pressed and the editor is showing
    /// its confirmation. It lives **inside the editor** rather than beside it
    /// because sharing is one-way: a flag with its own lifetime would have to be
    /// cleared at every transition that closes this editor (the roster dropping
    /// the row, Remove, the add form, another disclosure), and the one that
    /// forgot would leave an armed irreversible verb over a different
    /// participant. Owned by the thing it describes, it cannot outlive it.
    promote_confirm: bool,
}

impl ParticipantEdit {
    /// The visible fields as an **"edit everywhere"** update — the participant's
    /// own config.
    ///
    /// Shared by the two verbs that write it: Save (for an owned participant, or
    /// a referenced global in Everyone mode) and Share, which saves the draft
    /// before promoting. One reading of "what the fields mean" for both, so the
    /// share can never write a different persona than the save beside it would.
    ///
    /// `None` when the typed seed is not one: nothing may be written then.
    fn as_everywhere_update(&self, cx: &gpui::App) -> Option<ParticipantUpdate> {
        let label = self.label.read(cx).value().trim().to_string();
        let system_prompt = self.system_prompt.read(cx).value().trim().to_string();
        let mut update = ParticipantUpdate {
            label: Some(label),
            notify_policy: Some(self.notify_policy.clone()),
            ..Default::default()
        };
        if self.kind == ParticipantKind::Agent {
            update.model_ref = Some(self.model_ref.clone().filter(|s| !s.is_empty()));
            update.system_prompt = Some((!system_prompt.is_empty()).then_some(system_prompt));
            update.reasoning_effort = Some(self.reasoning_effort);
            update.seed = Some(self.typed_seed(cx)?);
        }
        Some(update)
    }

    /// The seed field read: `None` when what it holds is not a seed.
    fn typed_seed(&self, cx: &gpui::App) -> Option<Option<u32>> {
        eidola_app_core::parse_participant_seed(&self.seed.read(cx).value())
    }

    /// Whether this editor edits the participant's own config (an owned
    /// participant, or a referenced one in "Everyone" mode): the only edit a
    /// seed belongs to, and the only one that needs a name.
    fn edits_the_participant(&self) -> bool {
        !self.is_referenced || self.mode == EditMode::Everywhere
    }

    /// Whether Save may write this edit: refuses, and marks the seed field,
    /// when the edit carries a seed that is not one.
    fn seed_holds(&mut self, cx: &gpui::App) -> bool {
        let holds = self.kind != ParticipantKind::Agent
            || !self.edits_the_participant()
            || self.typed_seed(cx).is_some();
        self.seed_refused = !holds;
        holds
    }

    /// Whether everything typed can be written, marking the fields that cannot
    /// and moving the keyboard to the first of them.
    ///
    /// Only the participant's own name is required. An override's blank name is
    /// a value, "empty in this space", and refusing it would hold back every
    /// other setting of a membership that already has one.
    fn holds(&mut self, window: &mut Window, cx: &mut gpui::App) -> bool {
        self.name_refused =
            self.edits_the_participant() && self.label.read(cx).value().trim().is_empty();
        let seed_holds = self.seed_holds(cx);
        if self.name_refused {
            self.label.update(cx, |s, cx| s.focus(window, cx));
        } else if !seed_holds {
            self.seed.update(cx, |s, cx| s.focus(window, cx));
        }
        !self.name_refused && seed_holds
    }

    /// Whether the editor shows the reasoning setting: it writes the row's
    /// own config, which an override here does not.
    fn edits_reasoning(&self) -> bool {
        self.kind == ParticipantKind::Agent
            && !(self.is_referenced && self.mode == EditMode::OverrideHere)
    }
}

/// The open add-a-participant form (agents only).
pub(crate) struct ParticipantAdd {
    focus: gpui::FocusHandle,
    label: Entity<InputState>,
    system_prompt: Entity<TextareaState>,
    model_ref: Option<String>,
    notify_policy: String,
    reasoning_effort: Option<ReasoningEffort>,
    /// Add was pressed over a blank name: the field says so.
    name_refused: bool,
}

/// **The sentence a grant has to say** (task 37), for each of the two shapes a
/// candidate comes in.
///
/// A shared agent joins by ordinary membership, and what the reader needs to
/// know is what membership *is* here: it can read this conversation. A
/// **space-owned** one cannot join at all without being shared first, so the
/// sentence says that too — including the part that cannot be taken back, and
/// the reassurance promotion actually earns (its persona where it works today
/// is preserved byte-for-byte, because promotion moves ownership, not config).
pub(crate) fn grant_statement(
    label: &str,
    shared: bool,
    home_space_title: Option<&str>,
    cx: &gpui::App,
) -> SharedString {
    let name = label.to_string();
    match (shared, home_space_title) {
        (true, _) => msg::inspector_invite_shared(cx, name),
        (false, Some(home)) => msg::inspector_invite_owned_from(cx, name, home.to_string()),
        (false, None) => msg::inspector_invite_owned(cx, name),
    }
}

/// The open **"Invite an agent…"** form (task 37's grant): the candidates this
/// space could give membership to, and — once one is chosen — the sentence that
/// says what granting it means.
///
/// Its data is a **view-owned read**, not a store cell: the list is a transient
/// picker's material, only ever looked at while this form is open, and killing
/// its fetch when the window closes strands nothing (STATE.md's owner = blast
/// radius). The *write* it leads to is the store's, like every other membership
/// change.
pub(crate) struct InviteForm {
    pub(crate) focus: gpui::FocusHandle,
    /// **The candidate list's single tab stop** — a virtualized list has one
    /// (the Library's rule): `uniform_list` materializes only the visible
    /// window, so a tab stop per row is a tab order that does not contain the
    /// candidates nobody has scrolled to (Codex review, PR #280). Tracked on
    /// the element carrying the `List` role.
    pub(crate) list_focus: gpui::FocusHandle,
    /// The roving cursor over the candidates, read through
    /// [`SpaceView::invite_cursor`] — the listing can be replaced under it by
    /// the form's own read landing.
    pub(crate) cursor: usize,
    /// `None` while the read is in flight — the form says "Loading…" rather
    /// than reading as an empty library.
    pub(crate) candidates: Option<Vec<eidola_app_core::GrantableAgent>>,
    /// A failed read, said out loud rather than shown as "nobody to invite".
    pub(crate) error: Option<eidola_app_core::error::AppError>,
    /// The chosen candidate: `(id, label, shared, home space title)`.
    pub(crate) confirming: Option<(String, SharedString, bool, Option<SharedString>)>,
}

/// The open "Save these participants as a template…" form.
pub(crate) struct TemplateForm {
    focus: gpui::FocusHandle,
    title: Entity<InputState>,
    /// Save was pressed over a blank name: the field says so.
    name_refused: bool,
}

/// A switch to newer weights sent from a notice, waiting to be seen in the
/// roster (`SpaceView::inspector_pending_switches`, keyed by participant).
#[derive(Clone, Debug)]
pub(crate) struct PendingSwitch {
    /// The participant's model the switch replaces.
    previous: Option<String>,
    /// The pin it writes, `tag@sha256:<hex>@eidola`.
    newer: String,
}

/// Which model picker is open. At most one at a time — they share one scroll
/// handle, reset to the top on each open.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum ParticipantPicker {
    Editor,
    Add,
}

impl SpaceView {
    // -- Reads -------------------------------------------------------------

    fn space_id(&self, cx: &gpui::App) -> String {
        self.space.read(cx).id().to_string()
    }

    /// Whether `participant_id` **owns this sub-space** — the other membership
    /// no roster may offer to end.
    ///
    /// Read exactly like the notebook's, and unknown the same way: until the
    /// settings have landed the space cannot be known to be a sub-space, and
    /// Remove is offered as it is anywhere else. That is the honest
    /// degradation — pressing it is refused rather than obeyed.
    fn inspector_participant_owns_this_subspace(
        &self,
        participant_id: &str,
        cx: &gpui::App,
    ) -> bool {
        let space_id = self.space_id(cx);
        self.stores
            .space_settings
            .read(cx)
            .settings(&space_id)
            .value()
            .and_then(|s| s.subspace_owner_participant_id.as_deref())
            == Some(participant_id)
    }

    /// Whether this space is `participant_id`'s own notebook — the one
    /// membership no roster may offer to end.
    fn inspector_participant_owns_this_notebook(
        &self,
        participant_id: &str,
        cx: &gpui::App,
    ) -> bool {
        let space_id = self.space_id(cx);
        self.stores
            .space_settings
            .read(cx)
            .settings(&space_id)
            .value()
            .and_then(|s| s.notebook_owner_participant_id.as_deref())
            == Some(participant_id)
    }

    /// Whether this space is some agent's private **notebook** — `None` while
    /// the settings read has not answered.
    ///
    /// **Flagged, not decided** (task 37): whether an agent may be granted
    /// observer membership of another agent's notebook is one of the two
    /// questions the spec leaves to Mike, so this surface takes the
    /// conservative reading and offers no *new* door here — app-core's rules
    /// are unchanged either way (`add_global_participant` has never refused a
    /// notebook), so nothing here forecloses the answer. If notebooks turn out
    /// to be grantable, deleting [`Self::inspector_offers_grant_door`]'s one
    /// use is the whole change.
    ///
    /// **The three states are three answers**, because that unchanged app-core
    /// rule is exactly what makes the unknown one dangerous: nothing refuses a
    /// notebook grant *underneath* this decision, so a predicate that folds "no
    /// answer yet" into "an ordinary space" offers the door in the window
    /// before the read lands, and confirming it succeeds — a notebook's whole
    /// history handed to an agent by a surface that had decided not to allow it
    /// (Codex review, PR #280). A cell that has not answered knows nothing; only
    /// a listing that answered may say anything (the status menu's rule, and
    /// [`Self::sync_inspector_participant_edit`]'s).
    fn inspector_space_is_a_notebook(&self, cx: &gpui::App) -> Option<bool> {
        let space_id = self.space_id(cx);
        Some(
            self.stores
                .space_settings
                .read(cx)
                .settings(&space_id)
                .value()?
                .notebook_owner_participant_id
                .is_some(),
        )
    }

    /// Whether the roster offers the grant door: only where the settings have
    /// **affirmed** an ordinary conversation. Unknown withholds it — the door
    /// comes back on the frame the read answers.
    fn inspector_offers_grant_door(&self, cx: &gpui::App) -> bool {
        self.inspector_space_is_a_notebook(cx) == Some(false)
    }

    /// This space's membership as the store holds it.
    fn inspector_participants(&self, cx: &gpui::App) -> Vec<ParticipantInfo> {
        let id = self.space_id(cx);
        self.stores.participants.read(cx).list(&id).to_vec()
    }

    /// Whether any of the section's text fields holds the window's focus — read
    /// by [`SpaceView::inspector_field_focused`], which gates type-to-compose
    /// and the close-time focus handoff.
    /// Whether the keyboard is anywhere **inside** one of this section's three
    /// forms.
    ///
    /// **Containment, not an enumeration of inputs.** A form is a subtree — its
    /// fields, its mode chips, its verbs, its model dropdown — and a predicate
    /// that lists the text inputs answers "not held" for everything else in it.
    /// Since this is what the focus handback consults (`hand_back_inspector_focus`),
    /// an enumerated answer drops the keyboard on the floor for exactly the
    /// controls a future edit adds, and re-breaks each time (Codex review, PR
    /// #279). `contains_focused` is the idiom the Library's reveal already uses.
    pub(crate) fn inspector_participant_field_focused(
        &self,
        window: &Window,
        cx: &gpui::App,
    ) -> bool {
        let holds = |focus: &gpui::FocusHandle| focus.contains_focused(window, cx);
        self.inspector_participant_edit
            .as_ref()
            .is_some_and(|e| holds(&e.focus))
            || self
                .inspector_participant_add
                .as_ref()
                .is_some_and(|a| holds(&a.focus))
            || self
                .inspector_template_form
                .as_ref()
                .is_some_and(|t| holds(&t.focus))
            // The invite form is the section's fourth, and it is a form in
            // exactly this sense: its rows and verbs are tab stops, so a
            // keystroke inside it is a keystroke inside the panel.
            || self
                .inspector_invite
                .as_ref()
                .is_some_and(|i| holds(&i.focus))
    }

    // -- Test seams --------------------------------------------------------

    /// The **text input** in this section that holds the keyboard, weakly.
    ///
    /// The companion to [`Self::inspector_participant_field_focused`], and
    /// deliberately a different shape of question. That one is a *predicate*,
    /// so it asks containment: a form is its fields, its chips, its verbs and
    /// its dropdown, and a listed predicate would answer "not held" for
    /// everything the list forgot. This one names a *destination*, where a
    /// forgotten input is not a wrong answer but a fall-through to
    /// [`SpaceView::keyboard_home`] — so listing them is safe here in the way
    /// it is not there.
    ///
    /// **Weak, because that is the liveness answer a `FocusHandle` cannot
    /// give.** A handle tracked on no element still reports itself focused
    /// (this window's whole dead-slot family), while an input state entity
    /// dies with the form that owns it — so a form retired while some other
    /// surface held the keyboard simply fails to upgrade.
    pub(crate) fn inspector_participant_focused_input(
        &self,
        window: &Window,
        cx: &gpui::App,
    ) -> Option<super::inspector::WeakField> {
        use super::inspector::WeakField;
        let held = |input: &Entity<InputState>| {
            gpui::Focusable::focus_handle(input.read(cx), cx)
                .is_focused(window)
                .then(|| WeakField::Input(input.downgrade()))
        };
        let held_multi = |input: &Entity<TextareaState>| {
            gpui::Focusable::focus_handle(input.read(cx), cx)
                .is_focused(window)
                .then(|| WeakField::Textarea(input.downgrade()))
        };
        let edit = self.inspector_participant_edit.as_ref();
        let add = self.inspector_participant_add.as_ref();
        edit.and_then(|e| held(&e.label))
            .or_else(|| edit.and_then(|e| held_multi(&e.system_prompt)))
            .or_else(|| add.and_then(|a| held(&a.label)))
            .or_else(|| add.and_then(|a| held_multi(&a.system_prompt)))
            .or_else(|| {
                self.inspector_template_form
                    .as_ref()
                    .and_then(|t| held(&t.title))
            })
        // The invite form carries no text input — its rows and verbs are the
        // whole of it — so a reader standing in it has no field to be put back
        // into, and the caller falls through.
    }

    /// Which participant's disclosure is open, if any.
    #[doc(hidden)]
    pub fn inspector_editing_participant(&self) -> Option<&str> {
        self.inspector_participant_edit
            .as_ref()
            .map(|e| e.participant_id.as_str())
    }

    #[doc(hidden)]
    pub fn inspector_editing_mode(&self) -> Option<EditMode> {
        self.inspector_participant_edit.as_ref().map(|e| e.mode)
    }

    /// The open disclosure's subtree focus handle (tests).
    #[doc(hidden)]
    pub fn inspector_editing_focus_handle(&self) -> Option<gpui::FocusHandle> {
        self.inspector_participant_edit
            .as_ref()
            .map(|e| e.focus.clone())
    }

    #[doc(hidden)]
    pub fn inspector_editing_label_state(&self) -> Option<Entity<InputState>> {
        self.inspector_participant_edit
            .as_ref()
            .map(|e| e.label.clone())
    }

    #[doc(hidden)]
    pub fn inspector_editing_seed_state(&self) -> Option<Entity<InputState>> {
        self.inspector_participant_edit
            .as_ref()
            .map(|e| e.seed.clone())
    }

    /// Whether the open editor's last Save was refused for its name (tests).
    #[doc(hidden)]
    pub fn inspector_editing_name_refused(&self) -> bool {
        self.inspector_participant_edit
            .as_ref()
            .is_some_and(|e| e.name_refused)
    }

    /// Whether the open editor's last Save was refused for its seed (tests).
    #[doc(hidden)]
    pub fn inspector_editing_seed_refused(&self) -> bool {
        self.inspector_participant_edit
            .as_ref()
            .is_some_and(|e| e.seed_refused)
    }

    #[doc(hidden)]
    pub fn inspector_editing_prompt_state(&self) -> Option<Entity<TextareaState>> {
        self.inspector_participant_edit
            .as_ref()
            .map(|e| e.system_prompt.clone())
    }

    #[doc(hidden)]
    pub fn inspector_adding_participant(&self) -> bool {
        self.inspector_participant_add.is_some()
    }

    #[doc(hidden)]
    pub fn inspector_adding_label_state(&self) -> Option<Entity<InputState>> {
        self.inspector_participant_add
            .as_ref()
            .map(|a| a.label.clone())
    }

    #[doc(hidden)]
    pub fn inspector_adding_prompt(&self, cx: &gpui::App) -> Option<String> {
        self.inspector_participant_add
            .as_ref()
            .map(|a| a.system_prompt.read(cx).value().to_string())
    }

    #[doc(hidden)]
    pub fn inspector_saving_template(&self) -> bool {
        self.inspector_template_form.is_some()
    }

    #[doc(hidden)]
    pub fn inspector_participant_picker_open_for_test(&self) -> bool {
        self.open_inspector_participant_picker().is_some()
    }

    /// Open the add form's model dropdown without a click (tests, driver).
    #[doc(hidden)]
    pub fn inspector_open_add_picker_for_test(&mut self, cx: &mut Context<Self>) {
        if self.inspector_participant_picker != Some(ParticipantPicker::Add) {
            self.inspector_toggle_participant_picker(ParticipantPicker::Add, cx);
        }
    }

    /// The same, for the open disclosure's model dropdown.
    #[doc(hidden)]
    pub fn inspector_open_editor_picker_for_test(&mut self, cx: &mut Context<Self>) {
        if self.inspector_participant_picker != Some(ParticipantPicker::Editor) {
            self.inspector_toggle_participant_picker(ParticipantPicker::Editor, cx);
        }
    }

    // -- Editing -----------------------------------------------------------

    /// Open (or close) a participant's disclosure. Opening seeds the fields from
    /// its effective config; a referenced global starts in the safe
    /// this-space-only mode.
    pub fn inspector_toggle_participant(
        &mut self,
        participant_id: &str,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        if self.inspector_editing_participant() == Some(participant_id) {
            self.inspector_cancel_participant_edit(window, cx);
            return;
        }
        let Some(p) = self
            .inspector_participants(cx)
            .into_iter()
            .find(|p| p.id == participant_id)
        else {
            return;
        };
        self.inspector_participant_add = None;
        self.inspector_template_form = None;
        self.inspector_invite = None;
        self.inspector_participant_picker = None;
        let is_referenced = p.source == ParticipantSource::Referenced;
        let label = cx.new(|cx| InputState::new(window, cx).default_value(&p.label));
        // A reveal focuses what it revealed (the Settings idiom's rule).
        label.update(cx, |s, cx| s.focus(window, cx));
        let prompt_placeholder = msg::participants_prompt_placeholder(cx);
        let system_prompt = cx.new(|cx| {
            TextareaState::new(window, cx)
                .auto_grow(2, 8)
                .placeholder(prompt_placeholder)
                .default_value(p.system_prompt.clone().unwrap_or_default())
        });
        let random = msg::participants_seed_placeholder(cx);
        let seed = cx.new(|cx| {
            InputState::new(window, cx)
                .placeholder(random)
                .default_value(p.seed.map(|s| s.to_string()).unwrap_or_default())
        });
        self.inspector_participant_edit = Some(ParticipantEdit {
            focus: cx.focus_handle(),
            participant_id: p.id.clone(),
            kind: p.kind,
            is_referenced,
            reference: p.reference.clone(),
            label,
            system_prompt,
            seed,
            seed_refused: false,
            name_refused: false,
            model_ref: p.model_ref.clone(),
            notify_policy: p.notify_policy.clone(),
            reasoning_effort: p.reasoning_effort,
            mode: if is_referenced {
                EditMode::OverrideHere
            } else {
                EditMode::Everywhere
            },
            promote_confirm: false,
        });
        cx.notify();
    }

    /// Switch a referenced global's editor between "edit everywhere" and
    /// "override here", re-seeding the visible fields from the mode's source
    /// (the shared base, or the effective/override) — otherwise the toggle would
    /// silently retarget the values already on screen.
    pub fn inspector_set_edit_mode(
        &mut self,
        mode: EditMode,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        // Snapshot the handles so the `self` borrow doesn't straddle the
        // `update` calls below.
        let (label_entity, prompt_entity, reference, already) = {
            let Some(edit) = self.inspector_participant_edit.as_ref() else {
                return;
            };
            (
                edit.label.clone(),
                edit.system_prompt.clone(),
                edit.reference.clone(),
                edit.mode == mode,
            )
        };
        if already {
            return;
        }
        // The two modes require different things of a name, and the field is
        // about to hold the other one's.
        if let Some(edit) = self.inspector_participant_edit.as_mut() {
            edit.name_refused = false;
        }
        let (label, model_ref, notify_policy, prompt) = match (&reference, mode) {
            (Some(r), EditMode::Everywhere) => (
                r.base_label.clone(),
                r.base_model_ref.clone(),
                r.base_notify_policy.clone(),
                r.base_system_prompt.clone().unwrap_or_default(),
            ),
            (Some(r), EditMode::OverrideHere) => (
                r.override_label
                    .clone()
                    .unwrap_or_else(|| r.base_label.clone()),
                r.override_model_ref
                    .clone()
                    .or_else(|| r.base_model_ref.clone()),
                r.override_notify_policy
                    .clone()
                    .unwrap_or_else(|| r.base_notify_policy.clone()),
                r.override_system_prompt
                    .clone()
                    .or_else(|| r.base_system_prompt.clone())
                    .unwrap_or_default(),
            ),
            // Owned participants never switch modes; nothing to re-seed.
            (None, _) => {
                if let Some(edit) = self.inspector_participant_edit.as_mut() {
                    edit.mode = mode;
                }
                cx.notify();
                return;
            }
        };
        label_entity.update(cx, |s, cx| s.set_value(&label, window, cx));
        prompt_entity.update(cx, |s, cx| s.set_value(&prompt, window, cx));
        if let Some(edit) = self.inspector_participant_edit.as_mut() {
            edit.mode = mode;
            edit.model_ref = model_ref;
            edit.notify_policy = notify_policy;
        }
        cx.notify();
    }

    pub fn inspector_set_edit_reasoning(
        &mut self,
        effort: Option<ReasoningEffort>,
        cx: &mut Context<Self>,
    ) {
        if let Some(edit) = self.inspector_participant_edit.as_mut() {
            edit.reasoning_effort = effort;
            cx.notify();
        }
    }

    pub fn inspector_set_add_reasoning(
        &mut self,
        effort: Option<ReasoningEffort>,
        cx: &mut Context<Self>,
    ) {
        if let Some(add) = self.inspector_participant_add.as_mut() {
            add.reasoning_effort = effort;
            cx.notify();
        }
    }

    pub fn inspector_set_edit_notify(&mut self, policy: &str, cx: &mut Context<Self>) {
        if let Some(edit) = self.inspector_participant_edit.as_mut() {
            edit.notify_policy = policy.to_string();
            cx.notify();
        }
    }

    /// Hand the keyboard back to the view root when a form that **was** holding
    /// it has gone and left nothing focused.
    ///
    /// `held` is an observation taken *before* the form was dropped, and it has
    /// to be: the question is asked of the form's own `InputState`s, which die
    /// with it. Every path that closes one of this section's three forms goes
    /// through here — the verbs a reader presses as well as the roster-driven
    /// retire, which is where the rule started (Codex review, PR #279). And the
    /// restore is `set_inspector_open`'s: only from a lender still holding it,
    /// so a form that never had the keyboard cannot take it from whatever does.
    pub(crate) fn hand_back_inspector_focus(
        &mut self,
        held: bool,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        if held && !self.inspector_field_focused(window, cx) {
            window.focus(&self.focus_handle, cx);
        }
    }

    pub fn inspector_cancel_participant_edit(
        &mut self,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        let held = self.inspector_field_focused(window, cx);
        self.inspector_participant_edit = None;
        self.inspector_participant_picker = None;
        self.hand_back_inspector_focus(held, window, cx);
        cx.notify();
    }

    /// Commit the open editor — "edit everywhere" or "override here" per its
    /// mode; an owned participant is always an edit of its own config.
    pub fn inspector_save_participant_edit(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let space_id = self.space_id(cx);
        let held = self.inspector_field_focused(window, cx);
        // A participant's own name left blank, or a seed that is not one, keeps
        // the editor open, saying so, and writes nothing of the edit.
        if let Some(edit) = self.inspector_participant_edit.as_mut()
            && !edit.holds(window, cx)
        {
            cx.notify();
            return;
        }
        let Some(edit) = self.inspector_participant_edit.take() else {
            return;
        };
        let label = edit.label.read(cx).value().trim().to_string();
        let system_prompt = edit.system_prompt.read(cx).value().trim().to_string();
        let is_agent = edit.kind == ParticipantKind::Agent;
        let pid = edit.participant_id.clone();
        let defer_model = self.defers_model_to_switch(&edit);

        if edit.is_referenced && edit.mode == EditMode::OverrideHere {
            // Per-membership overrides. An empty model/prompt on a referenced
            // agent reverts to inherited (`None`). The label is written as it
            // stands: one equal to the base is an (equal) override, and a blank
            // one overrides the name to empty.
            let mut ov = ParticipantOverride {
                label: Some(Some(label)),
                notify_policy: Some(Some(edit.notify_policy.clone())),
                ..Default::default()
            };
            if is_agent {
                if !defer_model {
                    ov.model_ref = Some(edit.model_ref.clone().filter(|s| !s.is_empty()));
                }
                ov.system_prompt = Some((!system_prompt.is_empty()).then_some(system_prompt));
            }
            self.stores
                .participants
                .update(cx, |s, cx| s.set_override(space_id, pid, ov, cx));
        } else {
            let Some(mut update) = edit.as_everywhere_update(cx) else {
                return;
            };
            if defer_model {
                update.model_ref = None;
            }
            // The premise the editor was seeded on: an owned row belongs to this
            // space, a referenced one is a shared identity. Either can move
            // under an open editor (promotion), and the write is where that is
            // caught.
            let expected = match edit.is_referenced {
                true => eidola_app_core::ExpectedScope::Global,
                false => eidola_app_core::ExpectedScope::SpaceOwned {
                    space_id: space_id.clone(),
                },
            };
            self.stores.participants.update(cx, |s, cx| {
                s.update_everywhere(space_id, pid, update, expected, cx)
            });
        }
        self.inspector_participant_picker = None;
        self.hand_back_inspector_focus(held, window, cx);
        cx.notify();
    }

    // -- Sharing (task 36's in-place promotion) ----------------------------

    /// Arm the "Share this agent…" confirmation on the open disclosure.
    ///
    /// Sharing is **one-way** (app-core has no demotion — it would strand
    /// memberships and memory), so it asks first. The confirmation is also where
    /// the reassurance is spoken: promotion moves the row's ownership, never its
    /// configuration, so the agent answers in this space exactly as it does now.
    /// Arm or stand down the share confirmation.
    ///
    /// **Either direction unmounts the control that was pressed** — arming
    /// replaces "Share this agent…" with the confirmation, standing down does
    /// the reverse — and these are real tab stops (`probe(Role::Button)` derives
    /// `focusable()` + `tab_index(0)`), so a keyboard reader is left holding a
    /// handle to something nobody paints. The form itself survives, so the
    /// keyboard goes **to the form**, not out to the view root: the reader is
    /// still editing this participant (Codex review, PR #279).
    fn set_inspector_promote_confirm(
        &mut self,
        armed: bool,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        let Some(edit) = self.inspector_participant_edit.as_mut() else {
            return;
        };
        edit.promote_confirm = armed;
        let form = edit.focus.clone();
        if form.contains_focused(window, cx) {
            window.focus(&form, cx);
        }
        cx.notify();
    }

    pub fn inspector_begin_promote(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        self.set_inspector_promote_confirm(true, window, cx);
    }

    pub fn inspector_cancel_promote(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        self.set_inspector_promote_confirm(false, window, cx);
    }

    /// Confirm the share: `ParticipantsStore::promote` — the open editor's
    /// fields saved, then `AppCore::promote_participant`, in one store op.
    ///
    /// **The draft is what is being shared.** The confirmation renders *inside*
    /// the editor, with name, model, charter and notify policy still on screen
    /// above it, and it promises the agent "keeps this space's persona exactly as
    /// it is" — a sentence a reader can only read against those visible values.
    /// Consuming the draft and promoting the stored row would make it false about
    /// everything they had just typed (Codex review, PR #279). The participant is
    /// space-**owned** at this moment (that is what `can_share` means), so the
    /// save is an ordinary edit of its own config, and promotion's byte-for-byte
    /// guarantee then applies to the values just written. Both core calls travel
    /// in one `bridge` closure — see [`crate::stores::ParticipantsStore::promote`].
    ///
    /// A blank name is refused **before** the first write, the way the add form
    /// refuses one: app-core would reject it anyway, and returning the draft
    /// keeps the rest of the reader's typing (with the confirmation still armed,
    /// over the empty field that is the reason).
    ///
    /// The editor closes, because what it was editing has changed shape: the row
    /// comes back from the re-list as a **referenced global**, whose editor
    /// carries the everywhere-vs-here fork this one was seeded without. Nothing
    /// else is view work — the roster's "shared" tag falls out of the same
    /// re-list.
    /// **A write from the editor while a switch to newer weights is in flight
    /// leaves the model to the switch.** The editor still shows the model the
    /// switch replaces (it follows only once the roster shows the switch
    /// landed), and the store runs a Save or Share after the switch: writing
    /// that model would put the old pin back. So where both write the same
    /// place — an owned agent's row (Save, or the persona Share carries), a
    /// shared agent's "This space" override — an unchanged model is left out;
    /// a model the reader picked is still written, and a shared agent's
    /// "Everyone" save writes its global config, which the switch does not
    /// touch.
    fn defers_model_to_switch(&self, edit: &ParticipantEdit) -> bool {
        let writes_this_space = !(edit.is_referenced && edit.mode == EditMode::Everywhere);
        writes_this_space
            && self
                .inspector_pending_switches
                .get(&edit.participant_id)
                .is_some_and(|p| edit.model_ref == p.previous)
    }

    pub fn inspector_confirm_promote(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let space_id = self.space_id(cx);
        let held = self.inspector_field_focused(window, cx);
        if let Some(edit) = self.inspector_participant_edit.as_mut()
            && !edit.holds(window, cx)
        {
            edit.promote_confirm = edit.promote_confirm && !edit.seed_refused;
            cx.notify();
            return;
        }
        let Some(edit) = self.inspector_participant_edit.take() else {
            return;
        };
        let Some(mut update) = edit.as_everywhere_update(cx) else {
            return;
        };
        if self.defers_model_to_switch(&edit) {
            update.model_ref = None;
        }
        self.inspector_participant_picker = None;
        self.stores.participants.update(cx, |s, cx| {
            s.promote(space_id, edit.participant_id, Some(update), cx)
        });
        self.hand_back_inspector_focus(held, window, cx);
        cx.notify();
    }

    /// Whether the open disclosure is showing its share confirmation (tests).
    #[doc(hidden)]
    pub fn inspector_promote_confirming(&self) -> bool {
        self.inspector_participant_edit
            .as_ref()
            .is_some_and(|e| e.promote_confirm)
    }

    pub fn inspector_remove_participant(
        &mut self,
        participant_id: &str,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        let space_id = self.space_id(cx);
        let pid = participant_id.to_string();
        self.stores
            .participants
            .update(cx, |s, cx| s.remove(space_id, pid, cx));
        if self.inspector_editing_participant() == Some(participant_id) {
            let held = self.inspector_field_focused(window, cx);
            self.inspector_participant_edit = None;
            self.hand_back_inspector_focus(held, window, cx);
        }
        cx.notify();
    }

    // -- Adding ------------------------------------------------------------

    pub fn inspector_begin_add_participant(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        self.inspector_participant_edit = None;
        self.inspector_template_form = None;
        self.inspector_invite = None;
        self.inspector_participant_picker = None;
        let name_placeholder = msg::inspector_add_placeholder(cx);
        let label = cx.new(|cx| InputState::new(window, cx).placeholder(name_placeholder));
        label.update(cx, |s, cx| s.focus(window, cx));
        // A new agent starts from the shared default charter — the same
        // starting point the Templates pane offers, so the two surfaces don't
        // contradict each other on what "a new participant" begins as.
        let prompt_placeholder = msg::participants_prompt_placeholder(cx);
        let system_prompt = cx.new(|cx| {
            TextareaState::new(window, cx)
                .auto_grow(2, 8)
                .placeholder(prompt_placeholder)
                .default_value(DEFAULT_AGENT_SYSTEM_PROMPT)
        });
        self.inspector_participant_add = Some(ParticipantAdd {
            focus: cx.focus_handle(),
            label,
            system_prompt,
            model_ref: Some(self.stores.config.read(cx).default_model()),
            notify_policy: "human".to_string(),
            reasoning_effort: None,
            name_refused: false,
        });
        cx.notify();
    }

    pub fn inspector_set_add_notify(&mut self, policy: &str, cx: &mut Context<Self>) {
        if let Some(add) = self.inspector_participant_add.as_mut() {
            add.notify_policy = policy.to_string();
            cx.notify();
        }
    }

    pub fn inspector_cancel_add_participant(
        &mut self,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        let held = self.inspector_field_focused(window, cx);
        self.inspector_participant_add = None;
        self.inspector_participant_picker = None;
        self.hand_back_inspector_focus(held, window, cx);
        cx.notify();
    }

    pub fn inspector_save_add_participant(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let space_id = self.space_id(cx);
        let held = self.inspector_field_focused(window, cx);
        let Some(mut add) = self.inspector_participant_add.take() else {
            return;
        };
        let label = add.label.read(cx).value().trim().to_string();
        if label.is_empty() {
            // Keep the form open; app-core would refuse an empty label anyway,
            // and not sending saves the round trip.
            add.name_refused = true;
            add.label.update(cx, |s, cx| s.focus(window, cx));
            self.inspector_participant_add = Some(add);
            cx.notify();
            return;
        }
        let system_prompt = add.system_prompt.read(cx).value().trim().to_string();
        let participant = NewParticipant {
            label,
            model_ref: add.model_ref.clone().filter(|s| !s.is_empty()),
            system_prompt: (!system_prompt.is_empty()).then_some(system_prompt),
            notify_policy: add.notify_policy.clone(),
            reasoning_effort: add.reasoning_effort,
        };
        self.stores
            .participants
            .update(cx, |s, cx| s.add(space_id, participant, cx));
        self.inspector_participant_picker = None;
        self.hand_back_inspector_focus(held, window, cx);
        cx.notify();
    }

    // -- Inviting an agent (task 37's grant) -------------------------------

    /// Open the invite form and start its read. The candidates come from
    /// app-core's viewer-scoped listing, so this surface can only ever offer
    /// agents this reader already knows about.
    ///
    /// **The reveal focuses what it revealed** — the Settings idiom every other
    /// form in this section follows (the disclosure, Add and the template form
    /// each focus their first field). It is the mount-side half of the handback
    /// rule, and it is owed here for the same reason: the form *replaces* the
    /// "Invite an agent…" door, which is a real tab stop (`probe(Role::Button)`
    /// derives `focusable()` + `tab_index(0)`), so opening it otherwise leaves
    /// the window holding a handle to something nobody paints — keystrokes
    /// reach nothing and Tab restarts from the window root (Codex review, PR
    /// #280). This form has no text field to focus, so the keyboard goes to the
    /// form itself, which is what `contains_focused` asks about anyway.
    pub fn inspector_begin_invite(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        self.inspector_participant_edit = None;
        self.inspector_participant_add = None;
        self.inspector_template_form = None;
        self.inspector_participant_picker = None;
        let focus = cx.focus_handle();
        window.focus(&focus, cx);
        // **A fresh list starts where its cursor does.** The scroll handle is a
        // view field, so it outlives the form: reopening built a form whose
        // cursor is 0 while the list still showed wherever the last one was
        // left, and Enter armed a candidate nobody could see (Codex review, PR
        // #280). Replaced with the form, the way `quote_elsewhere` replaces the
        // picker's.
        self.inspector_invite_scroll = gpui::UniformListScrollHandle::new();
        self.inspector_invite = Some(InviteForm {
            focus,
            list_focus: cx
                .focus_handle()
                .tab_index(crate::focus::region::MAIN)
                .tab_stop(true),
            cursor: 0,
            candidates: None,
            error: None,
            confirming: None,
        });
        let space_id = self.space_id(cx);
        let Some(core) = self.stores.app_core() else {
            // No backend (stub mode): the form stands empty and honest rather
            // than spinning forever.
            if let Some(form) = self.inspector_invite.as_mut() {
                form.candidates = Some(Vec::new());
            }
            cx.notify();
            return;
        };
        let rx = crate::bridge::list_grantable_agents(core, space_id);
        self.inspector_invite_task = Some(cx.spawn_in(window, async move |this, cx| {
            let result = rx.await;
            this.update(cx, |this, cx| {
                if let Some(form) = this.inspector_invite.as_mut() {
                    match result {
                        Ok(Ok(candidates)) => form.candidates = Some(candidates),
                        Ok(Err(err)) => {
                            form.candidates = Some(Vec::new());
                            form.error = Some(err);
                        }
                        // A dropped receiver is a closing window; say nothing.
                        Err(_) => {}
                    }
                }
                cx.notify();
            })
            .ok();
        }));
        cx.notify();
    }

    /// Arm the confirmation for one candidate — where the consequence is said.
    ///
    /// The candidate rows are tab stops, and the confirmation **replaces** them
    /// inside the same form, so the pressed row unmounts: the keyboard goes to
    /// the form, exactly as it does when the share confirmation replaces a
    /// verb ([`Self::set_inspector_promote_confirm`]) — and, as there, only
    /// from a form that was holding it, so a pointer press from elsewhere in
    /// the window takes nothing.
    pub fn inspector_arm_invite(
        &mut self,
        participant_id: &str,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        let Some(form) = self.inspector_invite.as_mut() else {
            return;
        };
        let Some(candidate) = form
            .candidates
            .as_ref()
            .and_then(|c| c.iter().find(|c| c.id == participant_id))
        else {
            return;
        };
        form.confirming = Some((
            candidate.id.clone(),
            SharedString::from(candidate.label.clone()),
            candidate.shared,
            candidate.home_space_title.clone().map(SharedString::from),
        ));
        let focus = form.focus.clone();
        if focus.contains_focused(window, cx) {
            window.focus(&focus, cx);
        }
        cx.notify();
    }

    /// The invite form's subtree focus handle (tests).
    #[doc(hidden)]
    pub fn inspector_invite_focus_handle(&self) -> Option<gpui::FocusHandle> {
        self.inspector_invite.as_ref().map(|f| f.focus.clone())
    }

    pub fn inspector_cancel_invite(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let held = self.inspector_field_focused(window, cx);
        self.inspector_invite = None;
        self.inspector_invite_task = None;
        self.hand_back_inspector_focus(held, window, cx);
        cx.notify();
    }

    /// Grant the armed candidate membership of this space, as an observer.
    ///
    /// The candidate's `shared` flag is what the **sentence** was written from,
    /// never what the write branches on: whether the row still needs sharing is
    /// decided inside the grant's own transaction (see
    /// `ParticipantsStore::grant_membership`), because another window can share
    /// it between this form's listing and this press.
    pub fn inspector_confirm_invite(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let space_id = self.space_id(cx);
        let Some((participant_id, _, _, _)) = self
            .inspector_invite
            .as_ref()
            .and_then(|f| f.confirming.clone())
        else {
            return;
        };
        self.stores
            .participants
            .update(cx, |s, cx| s.grant_membership(space_id, participant_id, cx));
        self.inspector_cancel_invite(window, cx);
    }

    /// Retire an open invite form over a space that turns out to be a
    /// **notebook** — the door's own lifetime rule, run at the head of `render`
    /// beside [`Self::sync_inspector_participant_edit`].
    ///
    /// The withheld door is a decision about *where* the grant may be made, and
    /// a form is a door left standing: gating the render alone leaves any form
    /// opened while the settings were still unknown mounted and confirmable
    /// after the answer arrives, which app-core will not refuse (Codex review,
    /// PR #280). So the same question that decides the door decides the form
    /// for as long as it is open — "a form is valid only while what it was
    /// opened over still answers to the same shape", where the shape here is
    /// the space's own kind. Only an **affirmed** notebook retires it; unknown
    /// withholds the door but disturbs nothing already open, because unknown is
    /// not evidence either way.
    pub(crate) fn sync_inspector_invite(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        if self.inspector_invite.is_none() || self.inspector_space_is_a_notebook(cx) != Some(true) {
            return;
        }
        // The same exit Cancel takes — the form, its read, and the keyboard it
        // may be holding, through the one handback door.
        self.inspector_cancel_invite(window, cx);
    }

    /// Whether the roster offers the grant door here (the notebook question,
    /// asked of the surface rather than of a painted frame).
    #[doc(hidden)]
    pub fn inspector_offers_grant_door_for_test(&self, cx: &gpui::App) -> bool {
        self.inspector_offers_grant_door(cx)
    }

    /// Seed the invite form's candidates without a backend — the driver and
    /// the visual harness run on stub stores, where there is nothing to list.
    #[doc(hidden)]
    pub fn seed_invite_candidates_for_test(
        &mut self,
        candidates: Vec<eidola_app_core::GrantableAgent>,
        cx: &mut Context<Self>,
    ) {
        if let Some(form) = self.inspector_invite.as_mut() {
            form.candidates = Some(candidates);
        }
        cx.notify();
    }

    /// What the invite form is showing (behavior tests read the transition
    /// here rather than through the painted panel): the candidate labels, and
    /// the sentence an armed candidate is showing.
    #[doc(hidden)]
    pub fn inspector_invite_for_test(
        &self,
        cx: &gpui::App,
    ) -> Option<(Vec<String>, Option<SharedString>)> {
        let form = self.inspector_invite.as_ref()?;
        Some((
            form.candidates
                .as_ref()
                .map(|c| c.iter().map(|c| c.label.clone()).collect())
                .unwrap_or_default(),
            form.confirming.as_ref().map(|(_, label, shared, home)| {
                grant_statement(label, *shared, home.as_deref(), cx)
            }),
        ))
    }

    // -- Save as template --------------------------------------------------

    pub fn inspector_begin_template(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        self.inspector_participant_edit = None;
        self.inspector_participant_add = None;
        self.inspector_invite = None;
        let default_title = self
            .space_title(cx)
            .map(|t| t.to_string())
            .unwrap_or_else(|| msg::inspector_template_default_title(cx).to_string());
        let title = cx.new(|cx| InputState::new(window, cx).default_value(&default_title));
        title.update(cx, |s, cx| s.focus(window, cx));
        self.inspector_template_form = Some(TemplateForm {
            focus: cx.focus_handle(),
            title,
            name_refused: false,
        });
        cx.notify();
    }

    pub fn inspector_cancel_template(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let held = self.inspector_field_focused(window, cx);
        self.inspector_template_form = None;
        self.hand_back_inspector_focus(held, window, cx);
        cx.notify();
    }

    pub fn inspector_save_template(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let space_id = self.space_id(cx);
        let held = self.inspector_field_focused(window, cx);
        let Some(mut form) = self.inspector_template_form.take() else {
            return;
        };
        let title = form.title.read(cx).value().trim().to_string();
        if title.is_empty() {
            form.name_refused = true;
            form.title.update(cx, |s, cx| s.focus(window, cx));
            self.inspector_template_form = Some(form);
            cx.notify();
            return;
        }
        self.stores
            .templates
            .update(cx, |s, cx| s.create_from_space(space_id, title, cx));
        self.hand_back_inspector_focus(held, window, cx);
        cx.notify();
    }

    // -- Pickers & errors --------------------------------------------------

    /// The dropdown that is **actually on screen**, if any — the one door every
    /// reader of the flag goes through.
    ///
    /// The field records a click; this answers the question its readers actually
    /// have. A model dropdown is painted *inside* a form — the open disclosure's
    /// editor, or the add form — so every transition that unmounts that form
    /// takes the dropdown off the screen with it, while the flag stands. A
    /// standing flag then tells [`SpaceView::transient_overlay_open`] that an
    /// overlay owns the keyboard, and the window goes on yielding every arrow,
    /// Escape and printable to something nobody can see (Codex review, PR #278:
    /// "Save these participants as a template…" drops the form the dropdown
    /// hangs in; **Remove** does the same to the editor; so does a re-list that
    /// drops the edited row — see
    /// [`SpaceView::sync_inspector_participant_edit`]).
    ///
    /// Deriving the answer from the owning form is what makes the class
    /// unrepresentable, rather than a clear-the-flag at each transition — the
    /// next of which would forget. A stale flag can never be *revived* either:
    /// the only two things that mount a form ([`Self::inspector_toggle_participant`],
    /// [`Self::inspector_begin_add_participant`]) both reset it. The panel close
    /// keeps its own explicit clear for the other reason — the half-written
    /// editor deliberately survives a mis-hit ⌥⌘I, and the dropdown deliberately
    /// does not.
    pub(crate) fn open_inspector_participant_picker(&self) -> Option<ParticipantPicker> {
        let target = self.inspector_participant_picker?;
        let mounted = match target {
            ParticipantPicker::Editor => self.inspector_participant_edit.is_some(),
            ParticipantPicker::Add => self.inspector_participant_add.is_some(),
        };
        mounted.then_some(target)
    }

    /// Retire an open disclosure whose participant **no longer answers to the
    /// shape it was seeded from** — the roster is what decides whether the
    /// editor paints, so the roster is what has to retire it. Two ways a row
    /// stops answering, and the same reconcile covers both:
    ///
    /// * **It left.** Another window removed it, and the store's re-list is the
    ///   only news this view gets. Nothing paints the editor once its row is
    ///   gone, so every window-local thing hanging off it becomes a claim about
    ///   a surface that is not there: its dropdown (above), and — worse — the
    ///   field focus, which would go on reporting through
    ///   `inspector_field_focused` that a **dead** input holds the keyboard,
    ///   leaving type-to-compose inert until a click revived it.
    /// * **It became something else.** Promotion keeps the participant's id, so
    ///   the re-list carries the same row with `source` flipped to
    ///   `referenced` — invisible to an id check, and the editor is seeded on
    ///   exactly that distinction. Left standing it paints the *owned* form over
    ///   a shared agent: no Everyone/This-space fork, a live "Share this agent…"
    ///   over something that already is one, and a **Save** routed to
    ///   `update_everywhere` — publishing the draft to every space the agent
    ///   joins without the reader ever being shown the choice (Codex review, PR
    ///   #279).
    ///
    /// **Retire rather than re-seed**, because the fork is a decision only the
    /// reader can make: adopting a mode for them would silently retarget the
    /// values on screen to a different destination, which is the very thing
    /// [`Self::inspector_set_edit_mode`] re-seeds to prevent. Re-opening the row
    /// gives the referenced editor, its chips, and its safe default. This is the
    /// same rule [`Self::inspector_confirm_promote`] already applies when *this*
    /// window does the promoting ("what it was editing has changed shape"); all
    /// that is new is that another window's promotion arrives as a re-list
    /// rather than as a verb, and a re-list is not a thing anyone can clean up
    /// after by hand. The armed share confirmation needs no separate handling —
    /// it lives **inside** `ParticipantEdit`, so it cannot outlive it.
    ///
    /// The mirror case cannot arise: promotion is one-way (app-core offers no
    /// demotion), so a `referenced` row never becomes `owned` under an open
    /// editor. `scope` moves with `source` and adds nothing to ask about.
    ///
    /// **Focus comes back from a panel that is holding it** — `set_inspector_open`'s
    /// rule, restored only to a lender who still has nothing.
    pub(crate) fn sync_inspector_participant_edit(
        &mut self,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        self.apply_landed_switch(cx);
        self.sync_inspector_placeholders(window, cx);
        let Some((pid, was_referenced)) = self
            .inspector_participant_edit
            .as_ref()
            .map(|e| (e.participant_id.clone(), e.is_referenced))
        else {
            return;
        };
        let space_id = self.space_id(cx);
        // Only a listing that has answered can say anything about a row: a first
        // load in flight, or a failed one with nothing prior, knows nothing.
        let stale = {
            let store = self.stores.participants.read(cx);
            match store.participants(&space_id).value() {
                Some(list) => match list.iter().find(|p| p.id == pid) {
                    None => true,
                    Some(p) => (p.source == ParticipantSource::Referenced) != was_referenced,
                },
                None => false,
            }
        };
        if !stale {
            return;
        }
        let held = self.inspector_field_focused(window, cx);
        self.inspector_participant_edit = None;
        self.inspector_participant_picker = None;
        self.hand_back_inspector_focus(held, window, cx);
    }

    /// Keep the open forms' placeholders in the reader's language
    /// ([`sync_placeholder`]).
    fn sync_inspector_placeholders(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let prompt = msg::participants_prompt_placeholder(cx);
        if let Some(edit) = &self.inspector_participant_edit {
            sync_placeholder(&edit.system_prompt, prompt, window, cx);
            let random = msg::participants_seed_placeholder(cx);
            sync_placeholder(&edit.seed, random, window, cx);
        } else if let Some(add) = &self.inspector_participant_add {
            sync_placeholder(&add.system_prompt, prompt, window, cx);
            let name = msg::inspector_add_placeholder(cx);
            sync_placeholder(&add.label, name, window, cx);
        }
    }

    /// Apply a pending switch to newer weights to the open editor once the
    /// roster shows it landed, and drop it once the roster shows it never
    /// will. While the write is in flight (the row still on the model the
    /// switch replaced) it waits.
    ///
    /// Landed: an editor writing to this space (an owned agent, or a shared
    /// one's "This space" draft) whose selection is still the model the switch
    /// replaced takes the newer pin, and a shared agent's cached per-space
    /// source does too, so the mode fork re-seeds "This space" with it. A
    /// shared agent's "Everyone" draft is its global config, which the switch
    /// does not touch. Anything else — the row gone, or on a third model
    /// (another window's write) — drops the pending switch and leaves the
    /// editor alone. Each participant's switch settles on its own, so one
    /// row's switch never discards another's.
    fn apply_landed_switch(&mut self, cx: &mut Context<Self>) {
        if self.inspector_pending_switches.is_empty() {
            return;
        }
        let space_id = self.space_id(cx);
        let row_models: HashMap<String, Option<String>> = {
            let store = self.stores.participants.read(cx);
            match store.participants(&space_id).value() {
                Some(list) => list
                    .iter()
                    .filter(|p| self.inspector_pending_switches.contains_key(&p.id))
                    .map(|p| (p.id.clone(), p.model_ref.clone()))
                    .collect(),
                None => return,
            }
        };
        let ids: Vec<String> = self.inspector_pending_switches.keys().cloned().collect();
        for participant_id in ids {
            let Some(pending) = self.inspector_pending_switches.get(&participant_id) else {
                continue;
            };
            match row_models.get(&participant_id) {
                Some(model) if *model == pending.previous => {}
                Some(model) if model.as_deref() == Some(pending.newer.as_str()) => {
                    let Some(pending) = self.inspector_pending_switches.remove(&participant_id)
                    else {
                        continue;
                    };
                    if let Some(edit) = self.inspector_participant_edit.as_mut()
                        && edit.participant_id == participant_id
                    {
                        if !(edit.is_referenced && edit.mode == EditMode::Everywhere)
                            && edit.model_ref == pending.previous
                        {
                            edit.model_ref = Some(pending.newer.clone());
                        }
                        if let Some(reference) = edit.reference.as_mut() {
                            reference.override_model_ref = Some(pending.newer);
                        }
                    }
                }
                _ => {
                    self.inspector_pending_switches.remove(&participant_id);
                }
            }
        }
    }

    pub(crate) fn inspector_toggle_participant_picker(
        &mut self,
        target: ParticipantPicker,
        cx: &mut Context<Self>,
    ) {
        self.inspector_participant_picker =
            if self.open_inspector_participant_picker() == Some(target) {
                None
            } else {
                // A freshly opened picker starts at the top.
                self.inspector_participant_picker_scroll = gpui::ScrollHandle::new();
                Some(target)
            };
        cx.notify();
    }

    /// Close an open participant model picker, reporting whether it was open —
    /// the Escape rung the view root owns, beside the router picker's. Only a
    /// dropdown the reader can *see* consumes the press; a flag standing behind
    /// an unmounted form is tidied away and the press falls to the next rung.
    pub(crate) fn close_inspector_participant_picker(&mut self, cx: &mut Context<Self>) -> bool {
        let was_visible = self.open_inspector_participant_picker().is_some();
        if self.inspector_participant_picker.take().is_none() {
            return false;
        }
        cx.notify();
        was_visible
    }

    /// Select a model into whichever form is open (the picker's target, or the
    /// open form when driven from a test).
    pub fn inspector_select_participant_model(&mut self, model_id: &str, cx: &mut Context<Self>) {
        let target = self.open_inspector_participant_picker().or({
            if self.inspector_participant_edit.is_some() {
                Some(ParticipantPicker::Editor)
            } else if self.inspector_participant_add.is_some() {
                Some(ParticipantPicker::Add)
            } else {
                None
            }
        });
        // The choice closes the dropdown either way.
        self.inspector_participant_picker = None;
        match target {
            Some(ParticipantPicker::Editor) => {
                if let Some(edit) = self.inspector_participant_edit.as_mut() {
                    edit.model_ref = Some(model_id.to_string());
                }
            }
            Some(ParticipantPicker::Add) => {
                if let Some(add) = self.inspector_participant_add.as_mut() {
                    add.model_ref = Some(model_id.to_string());
                }
            }
            None => {}
        }
        cx.notify();
    }

    /// Re-fetch this space's membership — the Retry on a failed load (`ensure`
    /// declines once a `Failed` cell exists, so this is the only path back).
    pub fn inspector_retry_participants(&mut self, cx: &mut Context<Self>) {
        let id = self.space_id(cx);
        self.stores
            .participants
            .update(cx, |s, cx| s.refresh(id, cx));
        cx.notify();
    }

    // -- Render ------------------------------------------------------------

    /// Section 2 — **Participants**. Every space has membership from birth (it
    /// is instantiated from a template when its window opens), so this section
    /// renders unconditionally.
    pub(crate) fn render_inspector_participants_section(
        &self,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> AnyElement {
        let space_id = self.space_id(cx);
        let (muted, border, link, fg) = {
            let theme = cx.theme();
            (
                theme.muted_foreground,
                theme.border,
                theme.link,
                theme.foreground,
            )
        };
        let (load_error, has_value, loading) = {
            let store = self.stores.participants.read(cx);
            let cell = store.participants(&space_id);
            (
                cell.error()
                    .map(|e| crate::error_copy::text(e, cx).to_string()),
                cell.has_value(),
                cell.is_loading(),
            )
        };
        let op_errors = self.stores.participants.read(cx).op_errors_for(&space_id);

        let mut col = v_flex()
            .w_full()
            .gap_2()
            // The ruled group: the section reads as its own block beside the
            // Space rows above it.
            .child(div().w_full().h(px(1.)).bg(border))
            .child(
                div()
                    .pt_1()
                    .text_sm()
                    .font_medium()
                    .text_color(muted)
                    .child(msg::inspector_participants(cx)),
            );

        // "Failed is not empty": a failed *initial* load must not read as an
        // empty roster with a live Add — and `ensure` declines to re-fetch once
        // a `Failed` cell exists, so the Retry is the only way back.
        if load_error.is_some() && !has_value {
            col = col.child(load_error_panel(
                "space/inspector/participants/retry",
                msg::inspector_participants_load_failed(cx),
                load_error.as_deref().unwrap_or_default(),
                msg::participants_retry(cx),
                cx,
                cx.listener(|this, _, _, cx| this.inspector_retry_participants(cx)),
            ));
            // A refused write and a failed re-list can stand at once (see
            // `stores::settle_mutation`); this branch owns the section, so it
            // carries the write's refusal rather than swallowing it.
            if !op_errors.is_empty() {
                col =
                    col.child(self.render_inspector_participants_error(&op_errors, &space_id, cx));
            }
            return col.into_any_element();
        }

        let participants = self.inspector_participants(cx);
        if participants.is_empty() && loading {
            return col
                .child(quiet_line(
                    "space/inspector/participants/loading",
                    msg::participants_loading(cx),
                    cx,
                ))
                .into_any_element();
        }

        let count = participants.len();
        let mut roster = v_flex()
            .id("space-inspector-participants-list")
            .probe(
                "space/inspector/participants/list",
                gpui::Role::List,
                msg::inspector_participants(cx),
            )
            .w_full()
            .gap_2();
        for (i, p) in participants.iter().enumerate() {
            roster = roster.child(
                self.render_inspector_participant(p, window, cx)
                    .aria_position_in_set(i)
                    .aria_size_of_set(count),
            );
        }
        col = col.child(roster);

        col = match self.inspector_participant_add.is_some() {
            true => col.child(self.render_inspector_add_form(window, cx)),
            false => col.child(
                div()
                    .id("space-inspector-participants-add")
                    .probe(
                        "space/inspector/participants/add",
                        gpui::Role::Button,
                        msg::inspector_add_name(cx),
                    )
                    .mt_1()
                    .cursor_pointer()
                    .text_sm()
                    .text_color(link)
                    .hover(move |s| s.text_color(fg))
                    .child(msg::inspector_add(cx))
                    .on_click(cx.listener(|this, _, window, cx| {
                        this.inspector_begin_add_participant(window, cx)
                    })),
            ),
        };

        col = match (
            self.inspector_invite.is_some(),
            self.inspector_offers_grant_door(cx),
        ) {
            (true, _) => col.child(self.render_inspector_invite_form(cx)),
            // A notebook withholds the grant door — and so does a settings read
            // that has not said which this is (see
            // `inspector_space_is_a_notebook`).
            (false, false) => col,
            (false, true) => col.child(
                div()
                    .id("space-inspector-participants-invite")
                    .probe(
                        "space/inspector/participants/invite",
                        gpui::Role::Button,
                        msg::inspector_invite_name(cx),
                    )
                    .cursor_pointer()
                    .text_sm()
                    .text_color(link)
                    .hover(move |s| s.text_color(fg))
                    .child(msg::inspector_invite(cx))
                    .on_click(
                        cx.listener(|this, _, window, cx| this.inspector_begin_invite(window, cx)),
                    ),
            ),
        };

        col =
            match self.inspector_template_form.is_some() {
                true => col.child(self.render_inspector_template_form(cx)),
                false => col.child(
                    div()
                        .id("space-inspector-participants-template")
                        .probe(
                            "space/inspector/participants/template",
                            gpui::Role::Button,
                            msg::inspector_template_name(cx),
                        )
                        .cursor_pointer()
                        .text_xs()
                        .text_color(muted)
                        .hover(move |s| s.text_color(fg))
                        .child(msg::inspector_template(cx))
                        .on_click(cx.listener(|this, _, window, cx| {
                            this.inspector_begin_template(window, cx)
                        })),
                ),
            };

        if !op_errors.is_empty() {
            col = col.child(self.render_inspector_participants_error(&op_errors, &space_id, cx));
        }

        // A failed *refresh* over rows we still hold: keep them, and say the
        // staleness out loud with a quiet retry.
        if load_error.is_some() {
            col = col.child(
                div()
                    .id("space-inspector-participants-retry")
                    .probe(
                        "space/inspector/participants/retry",
                        gpui::Role::Button,
                        msg::participants_refresh_failed(cx),
                    )
                    .cursor_pointer()
                    .text_xs()
                    .text_color(link)
                    .hover(move |s| s.text_color(fg))
                    .child(msg::participants_refresh_failed(cx))
                    .on_click(cx.listener(|this, _, _, cx| this.inspector_retry_participants(cx))),
            );
        }

        col.into_any_element()
    }

    /// One member, as an item of the roster: the disclosure row, the notices
    /// about its model, and its editor when open.
    fn render_inspector_participant(
        &self,
        p: &ParticipantInfo,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> gpui::Stateful<gpui::Div> {
        let theme = cx.theme().clone();
        let (muted, border) = (theme.muted_foreground, theme.border);
        let hover = theme.secondary.opacity(0.4);
        let expanded = self.inspector_editing_participant() == Some(p.id.as_str());
        let is_human = p.kind == ParticipantKind::Human;
        let is_referenced = p.source == ParticipantSource::Referenced;
        let pid = p.id.clone();
        // The reader's name for this participant, never the stored label: the
        // wire label of the seeded human is `User` (task 64) and this surface's
        // contract is that display is unchanged. Same rule the post gutter and
        // the footnote rail read, so one window cannot name one person twice.
        let display_name = display_name_for_participant(p.kind, &p.label, cx);
        let local = p.model_ref.as_deref().is_some_and(|m| {
            eidola_app_core::parse_model_ref(m).backend_id == eidola_app_core::LOCAL_BACKEND_ID
        });

        // The identifying line under the name: for an agent, `model · backend`;
        // for the human it would be meaningless (people have no model), and its
        // absence is what says "person" on a row this compact. An open row drops
        // it — the editor's own Model field is two lines below, and one of them
        // would be repeating the other.
        let detail: Option<SharedString> = if is_human || expanded {
            None
        } else if let Some(model) = p.model_ref.as_deref() {
            let (name, backend) = model_display(&self.stores, model, cx);
            Some(picker_value(&name, Some(&backend)))
        } else {
            Some(msg::participants_no_model(cx))
        };
        // What the row shows beside the name, for a reader who cannot see it:
        // the "shared" tag and the line under the name.
        let spoken = match (&detail, is_referenced) {
            (Some(detail), true) => Some(msg::inspector_participant_shared(cx, detail.to_string())),
            (Some(detail), false) => Some(detail.clone()),
            (None, true) => Some(msg::participants_shared_tag(cx)),
            (None, false) => None,
        };

        // What the user should know about the model choice — an updated tag, a
        // newer model for a pin, a retirement — under the name, open or closed:
        // a notice found only by opening the editor is not given. Beside the
        // row's own button rather than inside it, since a notice can carry a
        // button of its own.
        let notices: Vec<AnyElement> = p
            .model_notices
            .iter()
            .enumerate()
            .map(|(i, notice)| self.render_model_notice(&pid, &display_name, local, i, notice, cx))
            .collect();
        let item = SharedString::from(format!("space-inspector-p-{pid}-item"));
        let item_probe = SharedString::from(format!("space/inspector/participants/{pid}/item"));

        let row = h_flex()
            .id(SharedString::from(format!("space-inspector-p-{pid}")))
            .map(|row| {
                let probe = SharedString::from(format!("space/inspector/participants/{pid}"));
                let name = SharedString::from(display_name.clone());
                match spoken {
                    Some(spoken) => row.probe_value(probe, gpui::Role::Button, name, spoken),
                    None => row.probe(probe, gpui::Role::Button, name),
                }
            })
            .aria_expanded(expanded)
            .w_full()
            .py_1p5()
            .gap_2()
            .items_start()
            .cursor_pointer()
            .hover(move |s| s.bg(hover))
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
                                    .text_sm()
                                    .font_medium()
                                    .child(SharedString::from(display_name.clone())),
                            )
                            .when(is_referenced, |el| {
                                el.child(
                                    div()
                                        .px_1p5()
                                        .rounded_sm()
                                        .bg(theme.muted.opacity(0.5))
                                        .text_xs()
                                        .text_color(muted)
                                        .child(msg::participants_shared_tag(cx)),
                                )
                            }),
                    )
                    .when_some(detail, |el, detail| {
                        el.child(div().text_xs().text_color(muted).truncate().child(detail))
                    }),
            )
            // The chevron says the row opens; its state is on the row's own node
            // (`aria_expanded`), so this is decoration.
            .child(
                div()
                    .text_xs()
                    .text_color(muted)
                    .child(crate::theme::disclosure(expanded)),
            )
            .on_click(cx.listener(move |this, _, window, cx| {
                this.inspector_toggle_participant(&pid, window, cx)
            }));

        v_flex()
            .id(item)
            .probe(item_probe, gpui::Role::ListItem, display_name)
            .w_full()
            .border_b_1()
            .border_color(border.opacity(0.5))
            .child(row)
            .when(!notices.is_empty(), |el| {
                el.child(v_flex().w_full().pb_1p5().gap_0p5().children(notices))
            })
            .when(expanded, |el| {
                el.child(self.render_inspector_participant_editor(p, window, cx))
            })
    }

    /// One model notice on a participant's row: the sentence, and its action
    /// where it has one — **switch** a pin to the newer weights its tag names
    /// now (in this conversation), or **dismiss** a followed tag's "model
    /// updated" notice until the tag moves again. The action's
    /// accessible name carries the participant (`name`): the same verb repeats
    /// on every row that has the notice.
    fn render_model_notice(
        &self,
        pid: &str,
        name: &str,
        local: bool,
        i: usize,
        notice: &eidola_app_core::model_catalog::ModelNotice,
        cx: &mut Context<Self>,
    ) -> AnyElement {
        use eidola_app_core::model_catalog::ModelNotice;
        let warning = cx.theme().warning;
        let text = crate::participants::model_notice_text(notice, local, cx);
        let line = div()
            .id(SharedString::from(format!(
                "space-inspector-p-{pid}-notice-{i}"
            )))
            .probe(
                SharedString::from(format!("space/inspector/participants/{pid}/notice/{i}")),
                gpui::Role::Label,
                text.clone(),
            )
            .text_xs()
            .text_color(warning)
            .child(text);
        let action = match notice {
            ModelNotice::NewerAvailable { .. } => Some((
                "switch",
                msg::participants_model_switch_newer(cx),
                msg::participants_model_switch_newer_for(cx, name.to_string()),
            )),
            ModelNotice::Updated { .. } => Some((
                "dismiss",
                msg::participants_model_dismiss_update(cx),
                msg::participants_model_dismiss_update_for(cx, name.to_string()),
            )),
            _ => None,
        };
        let Some((verb, label, aria)) = action else {
            return line.into_any_element();
        };
        let target = pid.to_string();
        let notice = notice.clone();
        let button = crate::participants::ghost_button_labeled(
            SharedString::from(format!("space-inspector-p-{pid}-notice-{i}-{verb}")),
            SharedString::from(format!(
                "space/inspector/participants/{pid}/notice/{i}/{verb}"
            )),
            label,
            aria,
            false,
            cx,
            cx.listener(move |this, _: &gpui::ClickEvent, window, cx| {
                this.inspector_act_on_model_notice(&target, &notice, window, cx);
            }),
        );
        h_flex()
            .gap_2()
            .items_center()
            .flex_wrap()
            .child(line)
            .child(button)
            .into_any_element()
    }

    /// Act on a model notice of `participant_id` — the Switch and Dismiss
    /// buttons' one handler, `pub` so tests drive exactly what a click does.
    ///
    /// **An open editor over that participant follows a switch, once it has
    /// landed.** The editor holds its own working model selection, and the
    /// roster re-read does not retire it (only a vanished row or a changed
    /// `source` does), so a Save of any other field would write the old pin
    /// back over the switch. The switch is recorded as pending and applied to
    /// the editor by [`Self::sync_inspector_participant_edit`] when the roster
    /// shows the participant on the newer pin; a refused switch never touches
    /// it.
    pub fn inspector_act_on_model_notice(
        &mut self,
        participant_id: &str,
        notice: &eidola_app_core::model_catalog::ModelNotice,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        use eidola_app_core::model_catalog::ModelNotice;
        let space_id = self.space_id(cx);
        let target = participant_id.to_string();
        match notice {
            ModelNotice::NewerAvailable { tag, newer_sha256 } => {
                let current = self
                    .inspector_participants(cx)
                    .into_iter()
                    .find(|p| p.id == participant_id)
                    .and_then(|p| p.model_ref);
                // On the gateway the participant answers through now: an added
                // gateway on this build's measurements has the same notices.
                let gateway = current
                    .as_deref()
                    .map(|m| eidola_app_core::parse_model_ref(m).backend_id)
                    .unwrap_or_else(|| eidola_app_core::EIDOLA_BACKEND_ID.to_string());
                let newer = eidola_app_core::qualified_model_id(
                    &eidola_app_core::model_reference::pinned(Some(tag), newer_sha256),
                    &gateway,
                );
                // The editor follows once the roster shows the switch landed,
                // never here: a switch the core refuses leaves it as it was.
                self.inspector_pending_switches.insert(
                    participant_id.to_string(),
                    PendingSwitch {
                        previous: current,
                        newer,
                    },
                );
                self.stores.participants.update(cx, |store, cx| {
                    store.switch_to_newer_weights(space_id, target, cx)
                });
            }
            ModelNotice::Updated { .. } => {
                self.stores.participants.update(cx, |store, cx| {
                    store.dismiss_model_update(space_id, target, cx)
                });
            }
            _ => return,
        }
        // The notice, and its control with it, goes when the roster re-reads,
        // so the keyboard moves now, unless a field of the panel holds it. An
        // inspector covering the pane keeps it (`inspector_focus`): nothing
        // behind its scrim may take keys. Otherwise it goes home — the open
        // draft or inline edit when there is one, else the view — so it is
        // never left on an element that no longer exists, nor on a root that
        // yields every key to a composing session.
        if !self.inspector_field_focused(window, cx) {
            if self.inspector_covers_pane(window) {
                window.focus(&self.inspector_focus, cx);
            } else {
                let home = self.keyboard_home(cx);
                window.focus(&home, cx);
            }
        }
        cx.notify();
    }

    /// The open disclosure's body — the fork (when referenced), name, model,
    /// system prompt, notify policy, and the row's own verbs.
    fn render_inspector_participant_editor(
        &self,
        p: &ParticipantInfo,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> AnyElement {
        let Some(edit) = self.inspector_participant_edit.as_ref() else {
            return div().into_any_element();
        };
        let is_agent = edit.kind == ParticipantKind::Agent;
        // Three members are never removable: the shared "You"; when this space
        // is an agent's **notebook**, that agent; and when it is an
        // agent-spawned **sub-space**, its owner. The notebook exists only for
        // its agent and is where its `core` memory lives; a sub-space's owner
        // row records who is answerable for the delegation, whose live-room
        // quota it counts against and who its report goes to. Both memberships
        // are structural — nothing can end them and nothing can grant either
        // back — so app-core refuses, and withholding the affordance is the
        // courtesy while the refusal is the guarantee. Until the space's
        // settings have landed neither fact is
        // known and Remove is offered as it is anywhere else — the honest
        // degradation, since pressing it is refused rather than obeyed.
        let can_remove = p.id != eidola_app_core::HUMAN_PARTICIPANT_ID
            && !self.inspector_participant_owns_this_notebook(&p.id, cx)
            && !self.inspector_participant_owns_this_subspace(&p.id, cx);
        let remove_id = p.id.clone();
        let subject = display_name_for_participant(p.kind, &p.label, cx);
        // Only a **space-owned** agent can be shared: a referenced global
        // already is one, and promotion is one-way, so there is deliberately
        // nothing here that reads as "unshare".
        let can_share = is_agent && !edit.is_referenced;

        let mut card = v_flex()
            .id("space-inspector-p-editor")
            // The keyboard rests on the form itself when one of its verbs goes
            // away under it, so the form is a node to report that focus on.
            .probe(
                "space/inspector/participants/editor",
                gpui::Role::Group,
                msg::participants_edit_name(cx, subject.clone()),
            )
            .track_focus(&edit.focus)
            .w_full()
            .pb_3()
            .gap_2();

        if edit.is_referenced {
            let mode = edit.mode;
            card = card
                .child(
                    h_flex()
                        .id("space-inspector-p-mode")
                        .probe(
                            "space/inspector/participants/editor/mode",
                            gpui::Role::Group,
                            msg::inspector_scope(cx),
                        )
                        .gap_2()
                        .child(mode_chip(
                            "space-inspector-p-everywhere".into(),
                            "space/inspector/participants/editor/mode/everywhere".into(),
                            msg::inspector_scope_everywhere(cx),
                            mode == EditMode::Everywhere,
                            cx,
                            cx.listener(|this, _, window, cx| {
                                this.inspector_set_edit_mode(EditMode::Everywhere, window, cx)
                            }),
                        ))
                        .child(mode_chip(
                            "space-inspector-p-override".into(),
                            "space/inspector/participants/editor/mode/override".into(),
                            msg::inspector_scope_here(cx),
                            mode == EditMode::OverrideHere,
                            cx,
                            cx.listener(|this, _, window, cx| {
                                this.inspector_set_edit_mode(EditMode::OverrideHere, window, cx)
                            }),
                        )),
                )
                .child(quiet_line(
                    "space/inspector/participants/editor/mode/note",
                    match mode {
                        EditMode::Everywhere => msg::inspector_scope_everywhere_note(cx),
                        EditMode::OverrideHere => msg::inspector_scope_here_note(cx),
                    },
                    cx,
                ));
        }

        card = card.child(name_field(
            &edit.label,
            msg::participants_name(cx),
            edit.name_refused,
            "space-inspector-p-name-wrap",
            "space/inspector/participants/editor/name",
            cx,
        ));

        if is_agent {
            card = card
                .child(field_label(&msg::participants_model_label(cx), cx))
                .child(self.render_inspector_participant_model(
                    edit.model_ref.as_deref(),
                    ParticipantPicker::Editor,
                    window,
                    cx,
                ))
                .children(
                    edit.edits_reasoning()
                        .then(|| {
                            reasoning_field(
                                &self.stores,
                                edit.model_ref.as_deref(),
                                edit.reasoning_effort,
                                "space-inspector-editor",
                                "space/inspector/participants/editor",
                                cx,
                                |effort, this: &mut Self, cx| {
                                    this.inspector_set_edit_reasoning(effort, cx)
                                },
                            )
                        })
                        .flatten(),
                )
                .child(field_label(&msg::participants_prompt(cx), cx))
                .child(
                    div()
                        .id("space-inspector-p-prompt-wrap")
                        .probe_bounds(
                            "space/inspector/participants/editor/system-prompt",
                            gpui::Role::TextInput,
                            msg::participants_prompt(cx),
                        )
                        .child(
                            Textarea::new(&edit.system_prompt)
                                .aria_label(msg::participants_prompt(cx)),
                        ),
                )
                .child(self.render_inspector_participant_seed(edit, cx))
                .child(field_label(&msg::participants_responds(cx), cx))
                .child(notify_field(
                    &edit.notify_policy,
                    "space-inspector-editor",
                    "space/inspector/participants/editor",
                    cx,
                    |policy, this: &mut Self, cx| this.inspector_set_edit_notify(policy, cx),
                ));
        }

        // Sharing gets its own line rather than a fourth seat in the verb row:
        // the panel is 320px, and a row of four verbs pushed Save off the edge.
        // It is also not a peer of Cancel/Save — those settle this edit, while
        // this one changes what the participant *is*.
        if can_share {
            card = card.child(match edit.promote_confirm {
                true => self.render_inspector_share_confirm(p, cx),
                false => h_flex()
                    .w_full()
                    .child(ghost_button_labeled(
                        "space-inspector-p-share".into(),
                        SharedString::from(format!("space/inspector/participants/{}/share", p.id)),
                        msg::inspector_share(cx),
                        msg::inspector_share_name(cx, subject.clone()),
                        false,
                        cx,
                        cx.listener(|this, _, window, cx| this.inspector_begin_promote(window, cx)),
                    ))
                    .into_any_element(),
            });
        }

        card.child(
            h_flex()
                .w_full()
                .gap_2()
                .items_center()
                .justify_between()
                .child(div().when(can_remove, |el| {
                    el.child(ghost_button_labeled(
                        "space-inspector-p-remove".into(),
                        SharedString::from(format!(
                            "space/inspector/participants/{remove_id}/remove"
                        )),
                        msg::participants_remove(cx),
                        msg::participants_remove_name(cx, subject.clone()),
                        false,
                        cx,
                        cx.listener(move |this, _, window, cx| {
                            this.inspector_remove_participant(&remove_id, window, cx)
                        }),
                    ))
                }))
                .child(
                    h_flex()
                        .gap_2()
                        .child(ghost_button(
                            "space-inspector-p-cancel".into(),
                            "space/inspector/participants/editor/cancel".into(),
                            msg::participants_cancel(cx),
                            false,
                            cx,
                            cx.listener(|this, _, window, cx| {
                                this.inspector_cancel_participant_edit(window, cx)
                            }),
                        ))
                        .child(ghost_button(
                            "space-inspector-p-save".into(),
                            "space/inspector/participants/editor/save".into(),
                            msg::participants_save(cx),
                            true,
                            cx,
                            cx.listener(|this, _, window, cx| {
                                this.inspector_save_participant_edit(window, cx)
                            }),
                        )),
                ),
        )
        .into_any_element()
    }

    /// The agent's seed in its editor: a field when the editor edits the
    /// participant itself, with what a seed does beneath it and, after a
    /// refused Save, why; otherwise a line saying where it is set, since a
    /// seed has no per-space override.
    fn render_inspector_participant_seed(
        &self,
        edit: &ParticipantEdit,
        cx: &mut Context<Self>,
    ) -> AnyElement {
        if edit.edits_the_participant() {
            return crate::participants::seed_field(
                &edit.seed,
                edit.seed_refused,
                "space-inspector-p",
                "space/inspector/participants/editor",
                cx,
            );
        }
        let text = msg::participants_seed_shared(cx);
        v_flex()
            .w_full()
            .gap_1()
            .child(field_label(&msg::participants_seed_label(cx), cx))
            .child(
                div()
                    .id("space-inspector-p-seed-shared")
                    .probe(
                        "space/inspector/participants/editor/seed/shared",
                        gpui::Role::Label,
                        text.clone(),
                    )
                    .text_xs()
                    .text_color(cx.theme().muted_foreground.opacity(0.8))
                    .child(text),
            )
            .into_any_element()
    }

    /// The share confirmation — what "Share this agent…" reveals in place.
    ///
    /// It says the two things a reader needs before an irreversible verb: that
    /// **nothing about this space changes** (promotion moves the row's
    /// ownership, not its configuration — the space keeps the agent as a member
    /// with empty overrides, so its persona here is preserved byte for byte),
    /// and that it **cannot be undone** (there is no demotion; retirement is the
    /// soft-remove).
    fn render_inspector_share_confirm(
        &self,
        p: &ParticipantInfo,
        cx: &mut Context<Self>,
    ) -> AnyElement {
        let theme = cx.theme();
        let muted = theme.muted_foreground;
        let name = display_name_for_participant(p.kind, &p.label, cx);
        let reassurance = msg::inspector_share_note(cx, name.clone());
        v_flex()
            .id("space-inspector-p-share-confirm")
            .probe(
                SharedString::from(format!("space/inspector/participants/{}/share/form", p.id)),
                gpui::Role::Group,
                msg::inspector_share_name(cx, name.clone()),
            )
            .w_full()
            .p_2()
            .gap_2()
            .rounded_md()
            .border_1()
            .border_color(theme.border)
            .bg(theme.secondary.opacity(0.3))
            .child(
                div()
                    .id("space-inspector-p-share-note")
                    .probe(
                        SharedString::from(format!(
                            "space/inspector/participants/{}/share/note",
                            p.id
                        )),
                        gpui::Role::Label,
                        reassurance.clone(),
                    )
                    .text_xs()
                    .text_color(muted)
                    .child(reassurance),
            )
            .child(
                h_flex()
                    .gap_2()
                    .justify_end()
                    .child(ghost_button_labeled(
                        "space-inspector-p-share-cancel".into(),
                        SharedString::from(format!(
                            "space/inspector/participants/{}/share/cancel",
                            p.id
                        )),
                        msg::participants_not_now(cx),
                        msg::inspector_share_cancel_name(cx, name.clone()),
                        false,
                        cx,
                        cx.listener(|this, _, window, cx| {
                            this.inspector_cancel_promote(window, cx)
                        }),
                    ))
                    .child(ghost_button_labeled(
                        "space-inspector-p-share-confirm-button".into(),
                        SharedString::from(format!(
                            "space/inspector/participants/{}/share/confirm",
                            p.id
                        )),
                        msg::inspector_share_confirm(cx),
                        msg::inspector_share_name(cx, name.clone()),
                        true,
                        cx,
                        cx.listener(|this, _, window, cx| {
                            this.inspector_confirm_promote(window, cx)
                        }),
                    )),
            )
            .into_any_element()
    }

    fn render_inspector_add_form(&self, window: &mut Window, cx: &mut Context<Self>) -> AnyElement {
        let theme = cx.theme().clone();
        let Some(add) = self.inspector_participant_add.as_ref() else {
            return div().into_any_element();
        };
        v_flex()
            .id("space-inspector-participants-add-form")
            .probe(
                "space/inspector/participants/add/form",
                gpui::Role::Group,
                msg::inspector_add_name(cx),
            )
            .track_focus(&add.focus)
            .w_full()
            .p_2()
            .gap_2()
            .rounded_md()
            .border_1()
            .border_color(theme.border)
            .bg(theme.secondary.opacity(0.3))
            .child(name_field(
                &add.label,
                msg::participants_name(cx),
                add.name_refused,
                "space-inspector-add-name-wrap",
                "space/inspector/participants/add/name",
                cx,
            ))
            .child(field_label(&msg::participants_model_label(cx), cx))
            .child(self.render_inspector_participant_model(
                add.model_ref.as_deref(),
                ParticipantPicker::Add,
                window,
                cx,
            ))
            .children(reasoning_field(
                &self.stores,
                add.model_ref.as_deref(),
                add.reasoning_effort,
                "space-inspector-add",
                "space/inspector/participants/add",
                cx,
                |effort, this: &mut Self, cx| this.inspector_set_add_reasoning(effort, cx),
            ))
            .child(field_label(&msg::participants_prompt(cx), cx))
            .child(
                div()
                    .id("space-inspector-add-prompt-wrap")
                    .probe_bounds(
                        "space/inspector/participants/add/system-prompt",
                        gpui::Role::TextInput,
                        msg::participants_prompt(cx),
                    )
                    .child(
                        Textarea::new(&add.system_prompt).aria_label(msg::participants_prompt(cx)),
                    ),
            )
            .child(field_label(&msg::participants_responds(cx), cx))
            .child(notify_field(
                &add.notify_policy,
                "space-inspector-add",
                "space/inspector/participants/add",
                cx,
                |policy, this: &mut Self, cx| this.inspector_set_add_notify(policy, cx),
            ))
            .child(
                h_flex()
                    .gap_2()
                    .justify_end()
                    .child(ghost_button(
                        "space-inspector-add-cancel".into(),
                        "space/inspector/participants/add/cancel".into(),
                        msg::participants_cancel(cx),
                        false,
                        cx,
                        cx.listener(|this, _, window, cx| {
                            this.inspector_cancel_add_participant(window, cx)
                        }),
                    ))
                    .child(ghost_button(
                        "space-inspector-add-submit".into(),
                        "space/inspector/participants/add/submit".into(),
                        msg::inspector_add_submit(cx),
                        true,
                        cx,
                        cx.listener(|this, _, window, cx| {
                            this.inspector_save_add_participant(window, cx)
                        }),
                    )),
            )
            .into_any_element()
    }

    /// The invite form: who could join, and — once one is chosen — what
    /// letting them in means.
    fn render_inspector_invite_form(&self, cx: &mut Context<Self>) -> AnyElement {
        let theme = cx.theme();
        let Some(form) = self.inspector_invite.as_ref() else {
            return div().into_any_element();
        };
        let muted = theme.muted_foreground;
        let mut col = v_flex()
            .id("space-inspector-invite-form")
            .track_focus(&form.focus)
            .probe(
                "space/inspector/participants/invite/form",
                gpui::Role::Group,
                msg::inspector_invite_name(cx),
            )
            .w_full()
            .p_2()
            .gap_2()
            .rounded_md()
            .border_1()
            .border_color(theme.border)
            .bg(theme.secondary.opacity(0.3));

        if let Some((id, label, shared, home)) = form.confirming.clone() {
            let statement = grant_statement(&label, shared, home.as_deref(), cx);
            let verb = if shared {
                msg::inspector_invite_confirm_shared(cx)
            } else {
                msg::inspector_invite_confirm_owned(cx)
            };
            let _ = id;
            return col
                .child(
                    div()
                        .id("space-inspector-invite-note")
                        .probe_value(
                            "space/inspector/participants/invite/note",
                            gpui::Role::Label,
                            msg::inspector_invite_note(cx),
                            statement.clone(),
                        )
                        .text_xs()
                        .text_color(muted)
                        .child(statement),
                )
                .child(
                    h_flex()
                        .gap_2()
                        .justify_end()
                        .child(ghost_button(
                            "space-inspector-invite-cancel".into(),
                            "space/inspector/participants/invite/cancel".into(),
                            msg::participants_not_now(cx),
                            false,
                            cx,
                            cx.listener(|this, _, window, cx| {
                                this.inspector_cancel_invite(window, cx)
                            }),
                        ))
                        .child(ghost_button(
                            "space-inspector-invite-confirm".into(),
                            "space/inspector/participants/invite/confirm".into(),
                            verb,
                            true,
                            cx,
                            cx.listener(|this, _, window, cx| {
                                this.inspector_confirm_invite(window, cx)
                            }),
                        )),
                )
                .into_any_element();
        }

        col = col.child(field_label(&msg::inspector_invite_name(cx), cx));
        match form.candidates.as_ref() {
            // A read in flight knows nothing — and an unanswered list is not an
            // empty one (the Agents pane's rule).
            None => {
                col = col.child(quiet_line(
                    "space/inspector/participants/invite/loading",
                    msg::participants_loading(cx),
                    cx,
                ));
            }
            Some(candidates) if candidates.is_empty() => {
                let line = match &form.error {
                    Some(err) => crate::error_copy::text(err, cx),
                    None => msg::inspector_invite_empty(cx),
                };
                let role = match form.error {
                    Some(_) => gpui::Role::Alert,
                    None => gpui::Role::Label,
                };
                col = col.child(
                    div()
                        .id("space-inspector-invite-empty")
                        .probe(
                            "space/inspector/participants/invite/empty",
                            role,
                            line.clone(),
                        )
                        .text_xs()
                        .text_color(muted)
                        .child(line),
                );
            }
            Some(candidates) => {
                // **Bounded and virtualized**, the destination picker's shape
                // (Codex review, PR #280). The size argument is the same one:
                // the candidates are every live agent the viewer could add, and
                // a seeded space owns an agent — so this list grows with the
                // reader's *conversations*, not with a curated roster. The
                // panel around it is itself an `overflow_y_scroll`, which the
                // virtualized-list doctrine warns about, but the warning's
                // mechanism is `ListSizingBehavior::Auto` collapsing with no
                // parent height to fill: the height here is **explicit**
                // (`count × ROW_H`, capped), so nothing collapses, and a
                // bounded inner scroller inside this panel is what its model
                // dropdown already is.
                let count = candidates.len();
                let shown = px((count as f32 * INVITE_ROW_H.to_f64() as f32)
                    .min(INVITE_LIST_MAX_H.to_f64() as f32));
                let list = gpui::uniform_list(
                    "space-inspector-invite-list",
                    count,
                    cx.processor(|this, range: std::ops::Range<usize>, window, cx| {
                        this.render_invite_candidate_rows(range, window, cx)
                    }),
                )
                .h(shown)
                .w_full()
                .track_scroll(&self.inspector_invite_scroll);
                col = col.child(
                    div()
                        .id("space-inspector-invite-list-wrap")
                        // `uniform_list` carries no role (the Library's rule),
                        // so the `List` parent goes on the wrapper.
                        .probe(
                            "space/inspector/participants/invite/list",
                            gpui::Role::List,
                            msg::inspector_invite_list(cx),
                        )
                        // The single tab stop, on the element carrying the
                        // role, with the roving key map riding it.
                        .track_focus(&form.list_focus)
                        // The candidate list is bounded and nested in the
                        // inspector body; its wheel must not scroll that body.
                        .on_scroll(cx.listener(|_, _: &gpui::ScrollEvent, _, cx| {
                            cx.stop_propagation();
                        }))
                        .on_key_down(cx.listener(|this, ev: &gpui::KeyDownEvent, window, cx| {
                            if this.handle_invite_key(ev, window, cx) {
                                cx.stop_propagation();
                            }
                        }))
                        .relative()
                        .w_full()
                        .child(list)
                        .child(crate::scrollbar::vertical_floating(
                            "invite-candidates-scrollbar",
                            &self.inspector_invite_scroll,
                        )),
                );
            }
        }
        // The way out is offered in **every** state — empty and failed
        // included: a form whose only exit is a successful listing is a dead
        // end in exactly the state a reader most needs to leave it.
        col = col.child(h_flex().justify_end().child(ghost_button(
            "space-inspector-invite-close".into(),
            "space/inspector/participants/invite/cancel".into(),
            msg::participants_cancel(cx),
            false,
            cx,
            cx.listener(|this, _, window, cx| this.inspector_cancel_invite(window, cx)),
        )));
        col.into_any_element()
    }

    /// The **effective** cursor over the invite candidates: clamped into the
    /// listing the form currently holds, and `None` while there is nothing to
    /// point at (a read in flight, an empty answer). Derived on read — the
    /// Library's rule, because the form's own fetch can replace the listing
    /// under the cursor.
    fn invite_cursor(&self) -> Option<usize> {
        let form = self.inspector_invite.as_ref()?;
        form.candidates
            .as_ref()?
            .len()
            .checked_sub(1)
            .map(|last| form.cursor.min(last))
    }

    /// The candidate list's roving-focus key map: ↑/↓ move the cursor,
    /// Home/End take its ends, Enter arms the candidate it sits on.
    ///
    /// **Escape is not among them, deliberately.** This form's way out is its
    /// Cancel (offered in every state), and the panel's Escape rungs belong to
    /// its dropdowns; a cursor that consumed Escape would put a rung in front
    /// of both. Five keys, everything else propagates.
    fn handle_invite_key(
        &mut self,
        ev: &gpui::KeyDownEvent,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> bool {
        let Some(form) = self.inspector_invite.as_ref() else {
            return false;
        };
        // The **list** holding focus, not containing it: once Tab has moved on
        // to Cancel, that verb owns the keyboard.
        if !form.list_focus.is_focused(window) || ev.keystroke.modifiers.modified() {
            return false;
        }
        let count = form.candidates.as_ref().map(|c| c.len()).unwrap_or(0);
        let (Some(last), Some(cursor)) = (count.checked_sub(1), self.invite_cursor()) else {
            return false;
        };
        let target = match ev.keystroke.key.as_str() {
            "up" => cursor.saturating_sub(1),
            "down" => (cursor + 1).min(last),
            "home" => 0,
            "end" => last,
            "enter" => {
                let picked = self
                    .inspector_invite
                    .as_ref()
                    .and_then(|f| f.candidates.as_ref())
                    .and_then(|c| c.get(cursor))
                    .map(|c| c.id.clone());
                if let Some(id) = picked {
                    self.inspector_arm_invite(&id, window, cx);
                }
                return true;
            }
            _ => return false,
        };
        self.move_invite_cursor(target, cx);
        true
    }

    /// Move the cursor and scroll it into view — the scroll is what makes one
    /// tab stop equivalent to a per-row one.
    fn move_invite_cursor(&mut self, idx: usize, cx: &mut Context<Self>) {
        if let Some(form) = self.inspector_invite.as_mut() {
            form.cursor = idx;
        }
        self.inspector_invite_scroll
            .scroll_to_item(idx, gpui::ScrollStrategy::Top);
        cx.notify();
    }

    /// **The cursor as the row renders it** — `None` unless the list itself
    /// holds the keyboard.
    ///
    /// The stored cursor is where ↑/↓ left it; whether a row should *say* so is
    /// a different question, and the answer is the Library's: the cursor is the
    /// row's focus identity, so it belongs to the row only while the list is
    /// the focused element. Otherwise the form's own focus (the door's reveal,
    /// before the read has even landed) painted a ring on the first candidate,
    /// and Tab moving on to Cancel left it there — two focus indications for
    /// one focus, and an `aria_active_descendant` claiming a row is focused
    /// while the real focus is a button beside it (Codex review, PR #280).
    fn invite_cursor_row(&self, window: &Window) -> Option<usize> {
        let form = self.inspector_invite.as_ref()?;
        form.list_focus
            .is_focused(window)
            .then(|| self.invite_cursor())
            .flatten()
    }

    /// Test seam over [`Self::invite_cursor_row`] — the same computation the
    /// rows render from, so pinning it pins the render (the Library's
    /// `cursor_and_reveal_for_test` idiom).
    #[doc(hidden)]
    pub fn invite_cursor_row_for_test(&self, window: &Window) -> Option<usize> {
        self.invite_cursor_row(window)
    }

    /// Test seam: where the invite list's roving cursor effectively sits.
    #[doc(hidden)]
    pub fn invite_cursor_for_test(&self) -> Option<usize> {
        self.invite_cursor()
    }

    /// Test seam: the candidate list's own focus handle (its single tab stop).
    #[doc(hidden)]
    pub fn invite_list_focus_handle(&self) -> Option<gpui::FocusHandle> {
        self.inspector_invite.as_ref().map(|f| f.list_focus.clone())
    }

    /// The invite form's dumb indexer: exactly the candidate rows
    /// `uniform_list` asks for.
    ///
    /// The candidates are already a materialized `Vec` on the form (a fetch
    /// result, not a store listing), so the range is a slice — no scan, and
    /// only the visible rows' strings are built.
    fn render_invite_candidate_rows(
        &mut self,
        range: std::ops::Range<usize>,
        window: &Window,
        cx: &mut Context<Self>,
    ) -> Vec<AnyElement> {
        let (muted, fg) = {
            let theme = cx.theme();
            (theme.muted, theme.foreground)
        };
        let Some(form) = self.inspector_invite.as_ref() else {
            return Vec::new();
        };
        let Some(candidates) = form.candidates.as_ref() else {
            return Vec::new();
        };
        let total = candidates.len();
        let visible: Vec<(usize, String, SharedString)> = candidates
            .get(range.clone())
            .unwrap_or_default()
            .iter()
            .enumerate()
            .map(|(offset, c)| {
                let line = match (&c.home_space_title, c.shared) {
                    (_, true) => SharedString::from(c.label.clone()),
                    (Some(home), false) => {
                        msg::inspector_invite_from(cx, c.label.clone(), home.clone())
                    }
                    (None, false) => SharedString::from(c.label.clone()),
                };
                (range.start + offset, c.id.clone(), line)
            })
            .collect();
        // Focus-gated (the row's focus identity), then modality-gated again for
        // the ring alone: a programmatic cursor must not paint a keyboard
        // indicator for a pointer reader.
        let cursor = self.invite_cursor_row(window);
        let on_cursor = |i: usize| cursor == Some(i);
        let keyboard = window.last_input_was_keyboard();
        visible
            .into_iter()
            .map(|(i, id, line)| {
                div()
                    .id(SharedString::from(format!("space-inspector-invite-{i}")))
                    // A managed descendant of the list, never a tab stop.
                    .probe_delegating(
                        format!("space/inspector/participants/invite/{i}"),
                        gpui::Role::ListItem,
                        line.clone(),
                    )
                    // Set position on a virtualized row (the a11y rule).
                    .aria_position_in_set(i)
                    .aria_size_of_set(total)
                    .aria_selected(on_cursor(i))
                    .when(on_cursor(i), |d| d.aria_active_descendant())
                    .w_full()
                    .h(INVITE_ROW_H)
                    .flex()
                    .items_center()
                    .px_1()
                    .rounded_sm()
                    .text_xs()
                    .truncate()
                    .cursor_pointer()
                    .hover(move |s| s.bg(muted).text_color(fg))
                    .when(on_cursor(i) && keyboard, |d| {
                        d.bg(muted)
                            .shadow(crate::focus::ring_shadows(crate::focus::ring_colors()))
                    })
                    .child(line)
                    .on_click(cx.listener(move |this, _, window, cx| {
                        this.inspector_arm_invite(&id, window, cx)
                    }))
                    .into_any_element()
            })
            .collect()
    }

    fn render_inspector_template_form(&self, cx: &mut Context<Self>) -> AnyElement {
        let theme = cx.theme();
        let Some(form) = self.inspector_template_form.as_ref() else {
            return div().into_any_element();
        };
        v_flex()
            .id("space-inspector-template-form")
            .probe(
                "space/inspector/participants/template/form",
                gpui::Role::Group,
                msg::inspector_template_name(cx),
            )
            .track_focus(&form.focus)
            .w_full()
            .p_2()
            .gap_2()
            .rounded_md()
            .border_1()
            .border_color(theme.border)
            .bg(theme.secondary.opacity(0.3))
            .child(name_field(
                &form.title,
                msg::templates_name(cx),
                form.name_refused,
                "space-inspector-template-title-wrap",
                "space/inspector/participants/template/title",
                cx,
            ))
            .child(
                h_flex()
                    .gap_2()
                    .justify_end()
                    .child(ghost_button(
                        "space-inspector-template-cancel".into(),
                        "space/inspector/participants/template/cancel".into(),
                        msg::participants_cancel(cx),
                        false,
                        cx,
                        cx.listener(|this, _, window, cx| {
                            this.inspector_cancel_template(window, cx)
                        }),
                    ))
                    .child(ghost_button(
                        "space-inspector-template-save".into(),
                        "space/inspector/participants/template/save".into(),
                        msg::templates_save(cx),
                        true,
                        cx,
                        cx.listener(|this, _, window, cx| this.inspector_save_template(window, cx)),
                    )),
            )
            .into_any_element()
    }

    /// The model field, delegating to the shared picker widget.
    fn render_inspector_participant_model(
        &self,
        current: Option<&str>,
        target: ParticipantPicker,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> AnyElement {
        let open = self.open_inspector_participant_picker() == Some(target);
        let probe_prefix: SharedString = match target {
            ParticipantPicker::Editor => "space/inspector/participants/editor/model".into(),
            ParticipantPicker::Add => "space/inspector/participants/add/model".into(),
        };
        model_field(
            &self.stores,
            current,
            open,
            probe_prefix,
            &self.inspector_participant_picker_scroll,
            window,
            cx,
            move |this, _, _, cx| this.inspector_toggle_participant_picker(target, cx),
            |id, this: &mut Self, cx| this.inspector_select_participant_model(id, cx),
        )
    }

    /// The membership's write-refusal band — **one per space, listing every
    /// refusal that stands**.
    ///
    /// The store keys refusals per `(space, participant)`, so two independent
    /// writes can both be refused; a band that showed one would be the very
    /// defect keyed reports exist to prevent. But a band under each disclosure
    /// row is not available here the way it is in the Agents pane — this roster
    /// is a compact list of closed rows in a 320px panel — so the one band lists
    /// them, each line **naming its subject**, since the band no longer sits
    /// under the row it is about. A subject the roster cannot name (a refused
    /// *add* has no row yet) speaks for itself and the line stands bare.
    ///
    /// Dismissible for the same reason the panel's other two are: nothing else
    /// clears a refusal until the next write to that same row, so an
    /// unacknowledged one stands indefinitely. The × acknowledges what the band
    /// shows — all of it, matching the one band it dismisses — and never implies
    /// a write succeeded.
    fn render_inspector_participants_error(
        &self,
        errors: &[(String, eidola_app_core::error::AppError)],
        space_id: &str,
        cx: &mut Context<Self>,
    ) -> AnyElement {
        let theme = cx.theme();
        let id = space_id.to_string();
        // Name each subject from the roster the reader is looking at; a refused
        // *add* has no row yet, so its message stands bare.
        let roster = self.inspector_participants(cx);
        let lines: Vec<String> = errors
            .iter()
            .map(|(pid, error)| {
                let message = crate::error_copy::text(error, cx);
                match roster.iter().find(|p| &p.id == pid) {
                    Some(p) => crate::error_copy::about(
                        display_name_for_participant(p.kind, &p.label, cx),
                        message,
                        cx,
                    ),
                    None => message,
                }
                .to_string()
            })
            .collect();
        let mut column = v_flex().flex_1().min_w_0().gap_1();
        for line in &lines {
            column = column.child(error_banner(line, cx));
        }
        h_flex()
            .id("space-inspector-participants-error")
            .probe(
                "space/inspector/participants/error",
                gpui::Role::Alert,
                lines.join(" · "),
            )
            .w_full()
            .gap_2()
            .items_start()
            .justify_between()
            .child(column)
            .child(
                div()
                    .id("space-inspector-participants-error-dismiss")
                    .probe(
                        "space/inspector/participants/error/dismiss",
                        gpui::Role::Button,
                        msg::participants_dismiss(cx),
                    )
                    .cursor_pointer()
                    .text_color(theme.muted_foreground)
                    .hover(|s| s.text_color(theme.foreground))
                    .child("×")
                    .on_click(cx.listener(move |this, _, _, cx| {
                        let id = id.clone();
                        this.stores
                            .participants
                            .update(cx, |s, cx| s.clear_op_error(&id, cx));
                    })),
            )
            .into_any_element()
    }
}
