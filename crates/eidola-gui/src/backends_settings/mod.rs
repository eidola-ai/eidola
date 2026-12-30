//! Backends settings pane — *where an ask can be routed*.
//!
//! One list of backends: the seeded Eidola service, the local backend, then
//! every backend the reader added, each row naming the backend, its kind and
//! its state. A row opens that backend's own detail in place of the list (the
//! Templates pane's list → editor shape), with a back verb above it; **Add
//! backend…** beneath the list opens the add flow the same way. A fresh
//! profile has two rows, and the page is meant to read as calm as that.
//!
//! The details, one per kind:
//!
//! - **Eidola** (`eidola.rs`) — the confidential service's connection + trust
//!   surface: an always-visible danger band whenever any override is active,
//!   then one row per trust setting, each both display and editor (base URL,
//!   trusted measurements, the two hardware CAs), and the read-only domain
//!   separator. Disabled, a short "no account, on-device only" explanation
//!   (disabling `eidola` *is* the on-device-only configuration). The account
//!   itself is a top-level Settings pane, shown only while this backend is
//!   enabled.
//! - **Local** (`local.rs`) — the added models with their state and the verbs
//!   each state allows, the models detection found (grouped by where they
//!   were found), the folders detection also looks in, and a paste-a-URL
//!   download. Detection runs when the detail opens or the reader asks, never
//!   in the background.
//! - **OpenAI-compatible** (`openai.rs`) — the server's URL, key state and
//!   pinned models.
//! - **A direct engine** (`engine.rs`) — the reader's own Eidola inference
//!   node: its address, whether its token is set (never the token), the model
//!   it serves (asked only by its Check verb), the measurements it is checked
//!   against and its hardware CAs.
//!
//! The Eidola service, each gateway and engine and each OpenAI-compatible
//! server also carry a
//! **Network** row (follow the default transport, or Direct, Tor or SOCKS
//! proxies of their own). Local engines carry none — they are always reached
//! directly.
//!
//! **What a kind is, is decided in one place each**: `kind_label` names a
//! backend's kind on its row, `render_detail` routes a backend to its detail,
//! and [`AddKind`] lists what can be added. A new kind is an arm in each.
//!
//! State lives in `BackendsStore` (refreshed by `Change::Backends`) and
//! `LocalModelsStore` (refreshed by `Change::LocalModels`); this view is a
//! lens. Operations route through store methods, which write through
//! app-core — downloads and engine processes are core-owned, so closing
//! this window interrupts nothing. Every refusal is the store's typed error,
//! filed under the control that made it and worded here at render.

mod eidola;
mod engine;
mod local;
mod openai;
mod removal;

pub use removal::{ExportState, RemovalState};

use std::cell::RefCell;
use std::collections::HashMap;

use eidola_app_core::error::AppError;
use eidola_app_core::{
    BackendInfo, BackendKind, BackendTransport, LocalModelIntegrity, LocalModelStatus, NewBackend,
    NewEngineBackend, TransportSetting,
};
use gpui::{
    App, AppContext, ClipboardItem, Context, Entity, FocusHandle, InteractiveElement, IntoElement,
    ParentElement, Render, SharedString, StatefulInteractiveElement, Styled, Subscription, Task,
    Window, div, prelude::FluentBuilder, px,
};
use gpui_component::{
    ActiveTheme, StyledExt, h_flex,
    input::{Input, InputContentType, InputEvent, InputState, TextareaState},
    v_flex,
};

use tokio::sync::oneshot;

use crate::i18n::{fmt, msg};
use crate::loadable::Loadable;
use crate::network_copy;
use crate::probe::{Probe as _, readable};
use crate::stores::{
    BackendOp, BackendsStore, ConfigStore, LocalModelsStore, ModelsStore, NetworkStore, Stores,
};

pub use crate::stores::config::CaKind;

/// A kind of backend the add flow can make: an OpenAI-compatible server,
/// another Eidola gateway, or an Eidola engine of the reader's own, reached
/// directly. A further kind is one more variant here, its label, its fields
/// in `add_page` and what `submit_add` makes of them.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum AddKind {
    OpenAi,
    EidolaGateway,
    EidolaEngine,
}

impl AddKind {
    /// Every kind the add flow offers, in the order its choice lists them.
    pub const ALL: [AddKind; 3] = [
        AddKind::OpenAi,
        AddKind::EidolaGateway,
        AddKind::EidolaEngine,
    ];

    fn slug(self) -> &'static str {
        match self {
            AddKind::OpenAi => "openai",
            AddKind::EidolaGateway => "eidola",
            AddKind::EidolaEngine => "engine",
        }
    }

    fn label(self, cx: &App) -> SharedString {
        match self {
            AddKind::OpenAi => msg::backends_kind_openai(cx),
            AddKind::EidolaGateway => msg::backends_kind_gateway(cx),
            AddKind::EidolaEngine => msg::engines_kind(cx),
        }
    }
}

/// What the add form refused of what was typed, before writing anything.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum AddRefusal {
    /// The engine token is not one a node is started with.
    TokenShape,
}

/// What the pane is showing. View-local, like the Templates editor's draft:
/// which page a reader stands on is theirs, not the registry's.
enum Page {
    /// The list of backends.
    List,
    /// One backend's detail, by id.
    Backend(String),
    /// The add flow.
    Add(AddForm),
}

/// The add flow's inputs, for the kind it is collecting.
struct AddForm {
    kind: AddKind,
    id_state: Entity<InputState>,
    url_state: Entity<InputState>,
    /// API key (optional).
    key_state: Entity<InputState>,
    /// An engine's token (optional, masked, emptied when the form is
    /// submitted).
    token_state: Entity<InputState>,
    /// What the form refused of what was typed.
    refusal: Option<AddRefusal>,
    /// The id an add was handed off under, while it is in flight — the form
    /// stays (its fields with it) until the store says how it landed.
    submitted: Option<String>,
}

pub struct BackendsSettingsView {
    backends: Entity<BackendsStore>,
    local_models: Entity<LocalModelsStore>,
    /// The catalogs: an open backend's failed one is shown, with its Retry;
    /// a direct engine's cell is the model its last check found, and its
    /// Check is a request through this store.
    models: Entity<ModelsStore>,
    /// The config store — the Eidola detail's base-URL + trust rows read the
    /// `EidolaTrust` snapshot from here (it lives on the eidola backend row;
    /// the store keeps a cached copy refreshed on `Change::Backends`) and
    /// write via its async setters.
    config: Entity<ConfigStore>,
    /// The profile's default transport — what a row set to follow it resolves
    /// to, read here so a default just chosen moves every follower at once.
    network: Entity<NetworkStore>,
    page: Page,
    /// An added gateway's removal while it is asked what the gateway holds and
    /// then waits for the reader's second, explicit action.
    removal: Option<removal::Removal>,
    /// The paste-a-URL input (the Local detail's download row).
    url_state: Entity<InputState>,
    /// The Local detail's add-a-folder input.
    folder_state: Entity<InputState>,
    /// The Eidola detail's base-URL editor state.
    base_url_state: Entity<InputState>,
    /// Whether the base-URL row is in its edit state (input + save/cancel).
    editing_base_url: bool,
    /// The trust rows whose save still waits for its answer, which decides
    /// whether that row's editor closes. One wait a row: a second press has
    /// nothing newer to say, and an editor cancelled, reopened or left takes
    /// its wait (never the write) with it.
    saving: HashMap<&'static str, Task<()>>,
    /// Whether the trusted-measurements row is showing its add input
    /// ("Trust a measurement…" revealed it). The same edit-in-place shape as
    /// the base-URL row: the input appears on demand, the row's resting state
    /// stays a value display.
    adding_measurement: bool,
    /// Which hardware-CA row is showing its paste-PEM textarea, if any
    /// ("Set custom certificate…" / "Replace…" revealed it). One at a time —
    /// the two rows share the edit-in-place shape with the base-URL row.
    editing_ca: Option<CaKind>,
    /// The Eidola detail's add-a-measurement input
    /// (`<measurement>:<host_data>:<guest_policy>`).
    add_measurement_state: Entity<InputState>,
    /// The Eidola detail's hardware root-CA paste-PEM input.
    root_ca_state: Entity<TextareaState>,
    /// The Eidola detail's hardware intermediate-CA paste-PEM input.
    intermediate_ca_state: Entity<TextareaState>,
    /// A direct engine's token field (masked; emptied on every reveal and
    /// every submit, so a token stands in no field once handed over).
    token_state: Entity<InputState>,
    /// Whether the engine detail's token row is showing its field.
    editing_token: bool,
    /// A direct engine's paste-a-pin field (a whole JSON pin).
    pin_state: Entity<TextareaState>,
    /// Whether the engine detail's measurements row is showing its field.
    adding_pin: bool,
    /// The pane's own focus handle — where the keyboard goes when a verb
    /// unmounts the element that was holding it and nothing closer survives
    /// (see [`Self::hand_back_focus`]).
    focus_handle: FocusHandle,
    /// The open page's container: where the keyboard goes when a row that
    /// held it opens a detail or the add flow (the row is unmounted by its
    /// own press).
    page_focus: FocusHandle,
    /// One focus handle per subtree a verb can unmount — a list row, a model
    /// row (keyed by its id), a refusal band — minted on first render and
    /// kept for as long as this pane lives.
    ///
    /// The question a handback asks is "was *this* subtree holding the
    /// keyboard": a pointer press moves focus nowhere on macOS, so a coarser
    /// test would take a keyboard reader's place elsewhere in the pane away
    /// from them. Interior-mutable because `render` is `&self` (the height
    /// cache and the space view's reference queue are the same shape).
    /// Bounded by the rows the pane has painted.
    row_focus: RefCell<HashMap<String, FocusHandle>>,
    _subscriptions: Vec<Subscription>,
}

impl BackendsSettingsView {
    pub fn new(stores: Stores, window: &mut Window, cx: &mut Context<Self>) -> Self {
        let backends = stores.backends.clone();
        let local_models = stores.local_models.clone();
        let models = stores.models.clone();
        let config = stores.config.clone();
        let network = stores.network.clone();
        let url_state = cx.new(|cx| {
            InputState::new(window, cx).placeholder("https://huggingface.co/…/model.gguf")
        });
        let folder_state = cx.new(|cx| InputState::new(window, cx).placeholder("/…/models"));
        let base_url_state = cx.new(|cx| InputState::new(window, cx).placeholder("https://…"));
        let add_measurement_state = cx.new(|cx| {
            InputState::new(window, cx).placeholder(eidola_app_core::config::TRUST_SPEC_FORM)
        });
        // Hardware-CA overrides are full PEM blocks — multi-line textareas
        // that grow with the pasted certificate rather than a single-line
        // field that hides all but a sliver of it.
        let root_ca_state = cx.new(|cx| {
            TextareaState::new(window, cx)
                .auto_grow(4, 16)
                // not localized: PEM armor
                .placeholder("-----BEGIN CERTIFICATE-----\n…\n-----END CERTIFICATE-----")
        });
        let intermediate_ca_state = cx.new(|cx| {
            TextareaState::new(window, cx)
                .auto_grow(4, 16)
                // not localized: PEM armor
                .placeholder("-----BEGIN CERTIFICATE-----\n…\n-----END CERTIFICATE-----")
        });
        let token_state = cx.new(|cx| InputState::new(window, cx).masked(true));
        let pin_state = cx.new(|cx| {
            TextareaState::new(window, cx)
                .auto_grow(4, 16)
                .placeholder("{\"platform\": …}")
        });

        let _subscriptions = vec![
            // The registry decides two things the page shows: whether the
            // open backend still exists, and how an add in flight landed.
            cx.observe_in(&backends, window, |this, _, window, cx| {
                this.sync_page(window, cx);
                cx.notify();
            }),
            cx.observe(&local_models, |_, _, cx| cx.notify()),
            cx.observe(&models, |_, _, cx| cx.notify()),
            // The base-URL + trust rows read the config store's cached
            // `EidolaTrust`; re-render when it refreshes (bus `Change::Backends`).
            cx.observe(&config, |_, _, cx| cx.notify()),
            cx.observe(&network, |_, _, cx| cx.notify()),
            // Enter in the token field saves it, mirroring the verb.
            cx.subscribe_in(
                &token_state,
                window,
                |this, _, event: &InputEvent, window, cx| {
                    if matches!(event, InputEvent::PressEnter { .. }) {
                        this.save_engine_token(window, cx);
                    }
                },
            ),
            // Enter in the URL field submits, mirroring the button.
            cx.subscribe_in(
                &url_state,
                window,
                |this, _, event: &InputEvent, window, cx| {
                    if matches!(event, InputEvent::PressEnter { .. }) {
                        this.submit_url(window, cx);
                    }
                },
            ),
            cx.subscribe_in(
                &folder_state,
                window,
                |this, _, event: &InputEvent, window, cx| {
                    if matches!(event, InputEvent::PressEnter { .. }) {
                        this.submit_folder(window, cx);
                    }
                },
            ),
            // Enter in the add-measurement field submits, mirroring the verb.
            cx.subscribe_in(
                &add_measurement_state,
                window,
                |this, _, event: &InputEvent, window, cx| {
                    if matches!(event, InputEvent::PressEnter { .. }) {
                        this.submit_add_measurement(window, cx);
                    }
                },
            ),
        ];

        Self {
            backends,
            local_models,
            models,
            config,
            network,
            page: Page::List,
            removal: None,
            url_state,
            folder_state,
            base_url_state,
            editing_base_url: false,
            saving: HashMap::new(),
            adding_measurement: false,
            editing_ca: None,
            add_measurement_state,
            root_ca_state,
            intermediate_ca_state,
            token_state,
            editing_token: false,
            pin_state,
            adding_pin: false,
            focus_handle: cx.focus_handle(),
            page_focus: cx.focus_handle(),
            row_focus: RefCell::new(HashMap::new()),
            _subscriptions,
        }
    }

    /// The pane's focus handle — the surviving surface a verb hands the
    /// keyboard back to.
    pub fn focus_handle(&self) -> FocusHandle {
        self.focus_handle.clone()
    }

    /// The handle of one subtree a verb can unmount, minted once and reused.
    fn row_focus(&self, key: &str, cx: &App) -> FocusHandle {
        self.row_focus
            .borrow_mut()
            .entry(key.to_string())
            .or_insert_with(|| cx.focus_handle())
            .clone()
    }

    /// [`Self::row_focus`] for a key that a verb itself tracks. gpui takes a
    /// tracked handle's own word on whether Tab stops at it, whatever the
    /// element it is on asks for.
    fn verb_focus(&self, key: &str, cx: &App) -> FocusHandle {
        self.row_focus(key, cx).tab_index(0).tab_stop(true)
    }

    /// Test seam: the handle a model row tracks, once it has painted.
    #[doc(hidden)]
    pub fn model_row_focus_for_test(&self, id: &str) -> Option<FocusHandle> {
        self.row_focus.borrow().get(id).cloned()
    }

    /// Test seam: the handle the open page's container tracks.
    #[doc(hidden)]
    pub fn page_focus_for_test(&self) -> FocusHandle {
        self.page_focus.clone()
    }

    /// Test seam: the handle the list row of `id` tracks, once painted.
    #[doc(hidden)]
    pub fn list_row_focus_for_test(&self, id: &str) -> Option<FocusHandle> {
        self.row_focus.borrow().get(&list_row_key(id)).cloned()
    }

    /// Hand the keyboard back to the pane, but **only from a verb that was
    /// actually holding it** — the handback rule (`AGENTS.md` → focus): a
    /// pointer press moves focus nowhere, so restoring unconditionally would
    /// take a keyboard reader's place somewhere else in the pane away from them.
    ///
    /// The destination is the open page when there is one (it survives every
    /// verb inside it), and the pane on the list.
    fn hand_back_focus(&self, held: bool, window: &mut Window, cx: &mut App) {
        if held {
            let target = match self.page {
                Page::List => &self.focus_handle,
                Page::Backend(_) | Page::Add(_) => &self.page_focus,
            };
            window.focus(target, cx);
        }
    }

    /// A press on a verb whose own control may not survive it: run `act`,
    /// and when the subtree `key` tracks held the keyboard and `act` answers
    /// that the control went, hand the keyboard back.
    ///
    /// `act` answers because some presses leave their control standing — an
    /// empty field submits nothing, a refused parse keeps its editor — and a
    /// press that unmounted nothing has no place to take a reader from.
    fn press_unmounting(
        &mut self,
        key: &str,
        window: &mut Window,
        cx: &mut Context<Self>,
        act: impl FnOnce(&mut Self, &mut Window, &mut Context<Self>) -> bool,
    ) {
        let held = self.row_focus(key, cx).contains_focused(window, cx);
        let went = act(self, window, cx);
        self.hand_back_focus(held && went, window, cx);
    }

    /// Wait for a trust editor's write. Accepted, `close` takes the editor
    /// away and answers whether it did, and the keyboard is handed back when
    /// the subtree `key` tracks holds it by then; refused, the editor stands
    /// with what was typed. The field stays editable meanwhile, so `close`
    /// leaves one whose text is no longer what was submitted.
    fn close_once_saved(
        &mut self,
        key: &'static str,
        saved: oneshot::Receiver<bool>,
        window: &mut Window,
        cx: &mut Context<Self>,
        close: impl FnOnce(&mut Self, &mut Window, &mut Context<Self>) -> bool + 'static,
    ) {
        let wait = cx.spawn_in(window, async move |this, cx| {
            let accepted = saved.await.unwrap_or(false);
            let _ = this.update_in(cx, |this, window, cx| {
                this.saving.remove(key);
                if accepted {
                    this.press_unmounting(key, window, cx, close);
                }
                cx.notify();
            });
        });
        self.saving.insert(key, wait);
        cx.notify();
    }

    // -- Navigation ----------------------------------------------------------

    /// The id of the backend whose detail is open, if one is.
    pub fn open_backend_id(&self) -> Option<&str> {
        match &self.page {
            Page::Backend(id) => Some(id.as_str()),
            _ => None,
        }
    }

    /// Open one backend's detail. Opening the local backend's asks detection
    /// what this machine holds — the one moment it runs unasked.
    pub fn open_backend(&mut self, id: impl Into<String>, cx: &mut Context<Self>) {
        let id = id.into();
        if self.backends.read(cx).get(&id).map(|b| b.kind) == Some(BackendKind::Local) {
            self.local_models.update(cx, |s, cx| s.scan(cx));
        }
        // The trust editors and a removal belong to the detail they were
        // opened in.
        self.saving.clear();
        self.editing_base_url = false;
        self.adding_measurement = false;
        self.editing_ca = None;
        self.editing_token = false;
        self.adding_pin = false;
        if self.removal.as_ref().is_some_and(|r| !r.is_for(&id)) {
            self.removal = None;
        }
        self.page = Page::Backend(id);
        cx.notify();
    }

    /// A list row's press: open the detail, and — when the row held the
    /// keyboard — hand it to the detail, since the press unmounts the row.
    pub fn open_backend_from_row(&mut self, id: &str, window: &mut Window, cx: &mut Context<Self>) {
        let held = self
            .row_focus(&list_row_key(id), cx)
            .contains_focused(window, cx);
        self.open_backend(id.to_string(), cx);
        if held {
            window.focus(&self.page_focus, cx);
        }
    }

    /// Back to the list from a detail or the add flow. A reader on the page's
    /// back verb (or anywhere in the page) lands on the row they came from,
    /// or on the add verb.
    pub fn back_to_list(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let held = self.page_focus.contains_focused(window, cx);
        let from = match &self.page {
            Page::Backend(id) => Some(list_row_key(id)),
            Page::Add(_) => Some(ADD_VERB_KEY.to_string()),
            Page::List => None,
        };
        self.page = Page::List;
        self.removal = None;
        if held {
            let target = from
                .filter(|k| {
                    k == ADD_VERB_KEY
                        || self
                            .backends
                            .read(cx)
                            .list()
                            .iter()
                            .any(|b| list_row_key(&b.id) == *k)
                })
                .map(|k| self.row_focus(&k, cx))
                .unwrap_or_else(|| self.focus_handle.clone());
            window.focus(&target, cx);
        }
        cx.notify();
    }

    /// The pane was selected in the Settings nav. With the Local detail
    /// open, that is the detail showing again, so detection is asked again —
    /// what this machine holds is a live read nothing on the bus invalidates.
    pub fn pane_activated(&mut self, cx: &mut Context<Self>) {
        if let Page::Backend(id) = &self.page
            && self.backends.read(cx).get(id).map(|b| b.kind) == Some(BackendKind::Local)
        {
            self.local_models.update(cx, |s, cx| s.scan(cx));
        }
    }

    /// Reconcile the page with the registry: a backend removed (here or
    /// anywhere) closes its detail, and an add that has landed closes its
    /// form. Either unmounts what the keyboard may be on, so it hands back.
    fn sync_page(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let store = self.backends.read(cx);
        let close = match &self.page {
            Page::Backend(id) => store.state().has_value() && store.get(id).is_none(),
            Page::Add(form) => {
                form.submitted.is_some()
                    && !store.add_pending()
                    && store.op_error(&BackendOp::Add).is_none()
            }
            Page::List => false,
        };
        let refused = matches!(&self.page, Page::Add(form) if form.submitted.is_some())
            && !store.add_pending()
            && store.op_error(&BackendOp::Add).is_some();
        if refused && let Page::Add(form) = &mut self.page {
            form.submitted = None;
        }
        if close {
            let held = self.page_focus.contains_focused(window, cx);
            self.page = Page::List;
            self.hand_back_focus(held, window, cx);
        }
    }

    // -- Operations (public so behavior tests share the click paths) --------

    /// Flip a backend's enabled state.
    pub fn toggle_backend(&mut self, id: String, enabled: bool, cx: &mut Context<Self>) {
        self.backends
            .update(cx, |s, cx| s.set_enabled(id, enabled, cx));
    }

    /// Acknowledge one registry refusal. Its × is a tab stop inside the band
    /// it takes away, so the band is asked whether it held the keyboard.
    pub fn dismiss_backend_error(
        &mut self,
        op: &BackendOp,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        let held = self
            .row_focus(&backend_band_key(op), cx)
            .contains_focused(window, cx);
        self.backends.update(cx, |s, cx| s.clear_op_error(op, cx));
        self.hand_back_focus(held, window, cx);
        cx.notify();
    }

    /// Re-read the registry. Its door is a verb that replaces the surface it
    /// stands in (a failure panel, a stale strip), so it hands back.
    pub fn retry_registry(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let held = self
            .row_focus(REGISTRY_RETRY_KEY, cx)
            .contains_focused(window, cx);
        self.backends.update(cx, |s, cx| s.refresh(cx));
        self.hand_back_focus(held, window, cx);
        cx.notify();
    }

    /// What a row set to follow the default resolves to right now.
    fn default_now(&self, cx: &App) -> Option<BackendTransport> {
        self.network.read(cx).default_transport().value().cloned()
    }

    /// Choose what one backend's requests are carried over. Choosing Tor
    /// also asks for it to be warmed: harmless if the write has not landed yet
    /// (nothing resolves to Tor, so the warm-up starts nothing), and the
    /// status read that follows the write warms it if this did not.
    pub fn set_transport(&mut self, id: String, setting: TransportSetting, cx: &mut Context<Self>) {
        let follows = self.default_now(cx).unwrap_or(BackendTransport::Direct);
        let tor = setting.resolve(&follows) == BackendTransport::Tor;
        self.backends
            .update(cx, |s, cx| s.set_transport(id, setting, follows, cx));
        if tor {
            self.network.update(cx, |s, cx| s.warm_tor(cx));
        }
        cx.notify();
    }

    /// Acknowledge a row's transport refusal. Its × is a tab stop inside the
    /// band it takes away, so the band is asked whether it held the keyboard.
    pub fn dismiss_transport_error(
        &mut self,
        id: &str,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        let held = self
            .row_focus(&transport_band(id), cx)
            .contains_focused(window, cx);
        self.backends
            .update(cx, |s, cx| s.clear_transport_error(id, cx));
        self.hand_back_focus(held, window, cx);
        cx.notify();
    }

    // -- The add flow ----------------------------------------------------------

    /// Open the add flow for `kind` (idempotent; choosing another kind resets
    /// the inputs, since its fields are another kind's).
    pub fn begin_add(&mut self, kind: AddKind, window: &mut Window, cx: &mut Context<Self>) {
        if matches!(&self.page, Page::Add(f) if f.kind == kind) {
            return;
        }
        let (id_hint, url_hint) = match kind {
            AddKind::OpenAi => ("my-server", "http://192.168.1.20:8000"),
            AddKind::EidolaGateway => ("staging", "https://…"),
            AddKind::EidolaEngine => ("my-node", "https://node.example:8443"),
        };
        let id_state = cx.new(|cx| InputState::new(window, cx).placeholder(id_hint));
        let url_state = cx.new(|cx| InputState::new(window, cx).placeholder(url_hint));
        let key_state = cx.new(|cx| InputState::new(window, cx).placeholder(""));
        let token_state = cx.new(|cx| InputState::new(window, cx).masked(true));
        // **A reveal focuses what it revealed**: the verb that opened the flow
        // unmounts as the list becomes the form.
        id_state.update(cx, |s, cx| s.focus(window, cx));
        self.page = Page::Add(AddForm {
            kind,
            id_state,
            url_state,
            key_state,
            token_state,
            refusal: None,
            submitted: None,
        });
        cx.notify();
    }

    /// Close the add flow without adding (back to the list).
    pub fn cancel_add(&mut self, cx: &mut Context<Self>) {
        if matches!(self.page, Page::Add(_)) {
            self.page = Page::List;
            cx.notify();
        }
    }

    /// Submit the add form. Validation lives in app-core; the form stays (its
    /// fields with it) while the add is in flight, closes once it has landed,
    /// and keeps the fields with the refusal beneath them when it is refused.
    ///
    /// Add becomes "Adding…" — a state, not a control — so a press from it
    /// hands the keyboard to the page, which the form stands in.
    pub fn submit_add(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        self.press_unmounting(ADD_SUBMIT_KEY, window, cx, |this, window, cx| {
            this.submit_add_form(window, cx)
        });
    }

    /// Hand the open form's backend to the store; whether it was handed.
    fn submit_add_form(&mut self, window: &mut Window, cx: &mut Context<Self>) -> bool {
        let Page::Add(form) = &mut self.page else {
            return false;
        };
        if form.submitted.is_some() {
            return false;
        }
        form.refusal = None;
        let id = form.id_state.read(cx).value().trim().to_string();
        if form.kind == AddKind::EidolaEngine {
            // The token is taken out of its field at once, whatever happens
            // next: a token stands in no field once the form is submitted.
            let token = form.token_state.read(cx).value().trim().to_string();
            form.token_state
                .update(cx, |s, cx| s.set_value("", window, cx));
            let token = (!token.is_empty()).then_some(token);
            if token
                .as_ref()
                .is_some_and(|t| eidola_app_core::backends::EngineToken::new(t.clone()).is_err())
            {
                form.refusal = Some(AddRefusal::TokenShape);
                cx.notify();
                return false;
            }
            let url = form.url_state.read(cx).value().trim().to_string();
            let new = NewEngineBackend {
                id: id.clone(),
                display_name: String::new(),
                base_url: url,
            };
            form.submitted = Some(id);
            self.backends
                .update(cx, |s, cx| s.add_engine(new, token, cx));
            cx.notify();
            return true;
        }
        let new = match form.kind {
            AddKind::OpenAi => {
                let url = form.url_state.read(cx).value().trim().to_string();
                let key = form.key_state.read(cx).value().trim().to_string();
                NewBackend {
                    id: id.clone(),
                    kind: BackendKind::OpenAi,
                    display_name: String::new(),
                    base_url: Some(url),
                    api_key: (!key.is_empty()).then_some(key),
                    model_overrides: None,
                }
            }
            // Everything but the address follows this build until the
            // gateway's own detail overrides it.
            AddKind::EidolaGateway => {
                let url = form.url_state.read(cx).value().trim().to_string();
                NewBackend {
                    id: id.clone(),
                    kind: BackendKind::Eidola,
                    display_name: String::new(),
                    base_url: (!url.is_empty()).then_some(url),
                    api_key: None,
                    model_overrides: None,
                }
            }
            AddKind::EidolaEngine => unreachable!("handled above"),
        };
        form.submitted = Some(id);
        self.backends.update(cx, |s, cx| s.add(new, cx));
        cx.notify();
        true
    }

    /// Test seam: the handle the add form's Add verb tracks, once painted.
    #[doc(hidden)]
    pub fn add_submit_focus_for_test(&self) -> Option<FocusHandle> {
        self.row_focus.borrow().get(ADD_SUBMIT_KEY).cloned()
    }

    /// Restore the removed backend an add was refused for
    /// (`AppError::BackendRestorable`), in place: the form waits for it as it
    /// waits for an add, and closes once it has landed.
    ///
    /// Restore lives in the refusal it answers, and the press clears that
    /// refusal, so Restore goes with it: a press from it hands the keyboard
    /// to the page.
    pub fn restore_from_add(&mut self, id: String, window: &mut Window, cx: &mut Context<Self>) {
        self.press_unmounting(ADD_RESTORE_KEY, window, cx, |this, _, cx| {
            this.hand_restore(id, cx)
        });
    }

    /// Hand the restore to the store; whether it was handed.
    fn hand_restore(&mut self, id: String, cx: &mut Context<Self>) -> bool {
        let Page::Add(form) = &mut self.page else {
            return false;
        };
        if form.submitted.is_some() {
            return false;
        }
        form.submitted = Some(id.clone());
        self.backends.update(cx, |s, cx| s.restore(id, cx));
        cx.notify();
        true
    }

    /// Test seam: the handle the add refusal's Restore tracks, once painted.
    #[doc(hidden)]
    pub fn add_restore_focus_for_test(&self) -> Option<FocusHandle> {
        self.row_focus.borrow().get(ADD_RESTORE_KEY).cloned()
    }

    /// The open add form's kind, if any (test accessor).
    pub fn adding(&self) -> Option<AddKind> {
        match &self.page {
            Page::Add(f) => Some(f.kind),
            _ => None,
        }
    }

    /// Test seam: the add form's token field.
    #[doc(hidden)]
    pub fn add_token_input_for_test(&self) -> Option<Entity<InputState>> {
        match &self.page {
            Page::Add(f) => Some(f.token_state.clone()),
            _ => None,
        }
    }

    /// What the open add form refused of what was typed (test accessor).
    pub fn add_refusal(&self) -> Option<AddRefusal> {
        match &self.page {
            Page::Add(f) => f.refusal,
            _ => None,
        }
    }

    /// Acknowledge the add form's own refusal; its × hands the keyboard back.
    pub fn dismiss_add_refusal(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let held = self
            .row_focus(ADD_REFUSAL_KEY, cx)
            .contains_focused(window, cx);
        if let Page::Add(form) = &mut self.page {
            form.refusal = None;
        }
        self.hand_back_focus(held, window, cx);
        cx.notify();
    }

    /// Test seam: the add form's inputs, `(id, url, key)`.
    #[doc(hidden)]
    pub fn add_inputs_for_test(
        &self,
    ) -> Option<(Entity<InputState>, Entity<InputState>, Entity<InputState>)> {
        match &self.page {
            Page::Add(f) => Some((f.id_state.clone(), f.url_state.clone(), f.key_state.clone())),
            _ => None,
        }
    }

    // -- Sections --------------------------------------------------------------

    /// The list page: one row per backend, Add backend… beneath, and the
    /// honest states of a registry that has not answered.
    fn list_page(&self, cx: &Context<Self>) -> Vec<gpui::AnyElement> {
        let theme = cx.theme();
        let store = self.backends.read(cx);
        let mut out: Vec<gpui::AnyElement> = Vec::new();
        out.push(
            div()
                .text_xs()
                .text_color(theme.muted_foreground.opacity(0.8))
                .child(readable(msg::backends_lead(cx)))
                .into_any_element(),
        );

        match store.state() {
            Loadable::Failed { error, prior: None } => {
                out.push(
                    div()
                        .w_full()
                        .track_focus(&self.row_focus(REGISTRY_RETRY_KEY, cx).tab_stop(false))
                        .child(crate::participants::load_error_panel(
                            "settings/backends/retry",
                            msg::backends_load_failed(cx),
                            &crate::error_copy::text(error, cx),
                            msg::backends_retry(cx),
                            cx,
                            cx.listener(|this, _, window, cx| this.retry_registry(window, cx)),
                        ))
                        .into_any_element(),
                );
                return out;
            }
            Loadable::NotLoaded | Loadable::Loading => {
                out.push(
                    div()
                        .text_sm()
                        .text_color(theme.muted_foreground)
                        .child(readable(msg::backends_loading(cx)))
                        .into_any_element(),
                );
                return out;
            }
            _ => {}
        }

        let backends = store.list();
        let mut list = v_flex()
            .id("backends-list")
            .probe(
                "settings/backends/list",
                gpui::Role::List,
                msg::backends_title(cx),
            )
            .w_full()
            .border_t_1()
            .border_color(theme.border.opacity(0.5));
        for backend in backends {
            list = list.child(self.list_row(backend, cx));
            if let Some(band) =
                self.backend_band(&BackendOp::Remove(backend.id.clone()), backend, cx)
            {
                list = list.child(band);
            }
        }
        out.push(list.into_any_element());

        if store.state().error().is_some() {
            out.push(
                div()
                    .id("backends-stale")
                    .track_focus(&self.verb_focus(REGISTRY_RETRY_KEY, cx))
                    .probe(
                        "settings/backends/stale",
                        gpui::Role::Button,
                        msg::backends_stale(cx),
                    )
                    .cursor_pointer()
                    .text_xs()
                    .text_color(theme.link)
                    .hover(|s| s.text_color(theme.foreground))
                    .child(msg::backends_stale(cx))
                    .on_click(cx.listener(|this, _, window, cx| this.retry_registry(window, cx)))
                    .into_any_element(),
            );
        }

        out.push(
            div()
                .id("backends-add")
                .track_focus(&self.verb_focus(ADD_VERB_KEY, cx))
                .probe(
                    "settings/backends/add",
                    gpui::Role::Button,
                    msg::backends_add_name(cx),
                )
                .mt_1()
                .cursor_pointer()
                .text_sm()
                .text_color(theme.link)
                .hover(|s| s.text_color(theme.link_hover))
                .child(msg::backends_add(cx))
                .on_click(
                    cx.listener(|this, _, window, cx| this.begin_add(AddKind::ALL[0], window, cx)),
                )
                .into_any_element(),
        );
        // A refused add whose form was closed while it travelled stands here.
        if let Some(band) = self.add_band(cx) {
            out.push(band);
        }
        out
    }

    /// One row of the list: the backend's name, its kind and state beneath,
    /// and a chevron — the whole row opens its detail.
    fn list_row(&self, backend: &BackendInfo, cx: &Context<Self>) -> gpui::AnyElement {
        let theme = cx.theme();
        let RowSummary { line, attention } = self.row_summary(backend, cx);
        // The row is one control, so what it paints is what it says: the
        // note that asks a sighted reader to open it is in the value too.
        let spoken = match &attention {
            Some((note, _)) => SharedString::from(format!("{line} · {note}")),
            None => line.clone(),
        };
        let id = backend.id.clone();
        h_flex()
            .id(SharedString::from(format!("backend-row-{}", backend.id)))
            .track_focus(&self.verb_focus(&list_row_key(&backend.id), cx))
            .probe_value(
                format!("settings/backends/row/{}", backend.id),
                gpui::Role::Button,
                msg::backends_row_name(cx, backend.display_name.clone()),
                spoken,
            )
            .w_full()
            .py_2()
            .gap_3()
            .items_center()
            .cursor_pointer()
            .border_b_1()
            .border_color(theme.border.opacity(0.5))
            .hover(|s| s.bg(theme.muted.opacity(0.35)))
            .child(
                v_flex()
                    .flex_1()
                    .min_w_0()
                    .gap_0p5()
                    .child(
                        div()
                            .font_medium()
                            .text_color(if backend.enabled {
                                theme.foreground
                            } else {
                                theme.muted_foreground
                            })
                            .child(SharedString::from(backend.display_name.clone())),
                    )
                    .child(
                        h_flex()
                            .gap_1()
                            .flex_wrap()
                            .text_xs()
                            .text_color(theme.muted_foreground)
                            .child(line)
                            .when_some(attention, |row, (text, danger)| {
                                row.child(
                                    div()
                                        .text_color(if danger {
                                            theme.danger
                                        } else {
                                            theme.warning
                                        })
                                        .child(format!("· {text}")),
                                )
                            }),
                    ),
            )
            .child(
                div()
                    .flex_none()
                    .text_color(theme.muted_foreground)
                    .child("›"),
            )
            .on_click(
                cx.listener(move |this, _, window, cx| this.open_backend_from_row(&id, window, cx)),
            )
            .into_any_element()
    }

    /// A row's kind-and-state line, and anything about it that wants the
    /// reader's attention (its words, and whether it is a danger rather than a
    /// warning). The line is settled text — counts, never a progress figure —
    /// because it is the row's accessible value.
    fn row_summary(&self, backend: &BackendInfo, cx: &App) -> RowSummary {
        let kind = kind_label(backend, cx);
        let state: SharedString = if !backend.enabled {
            msg::backends_state_off(cx)
        } else {
            match backend.kind {
                BackendKind::Local => {
                    let models = self.local_models.read(cx).models();
                    let added = models.iter().filter(|m| m.integrity.is_some()).count();
                    let loaded = models
                        .iter()
                        .filter(|m| matches!(m.status, LocalModelStatus::Loaded { .. }))
                        .count();
                    msg::backends_state_local(cx, added as i64, loaded as i64)
                }
                // An added gateway, like a server or an engine, is told apart
                // by where it is; the seeded one's address is the build's own.
                BackendKind::Eidola if backend.id == eidola_app_core::EIDOLA_BACKEND_ID => {
                    msg::backends_state_on(cx)
                }
                BackendKind::OpenAi | BackendKind::Eidola => backend
                    .base_url
                    .clone()
                    .map(SharedString::from)
                    .unwrap_or_else(|| msg::backends_state_on(cx)),
            }
        };
        let attention = if !backend.enabled {
            None
        } else {
            match backend.kind {
                // An engine asks for attention when nothing can be sent to it
                // (no token) and when its trust is overridden — both, said
                // together, a danger when the overrides are.
                BackendKind::Eidola if crate::stores::models::is_engine(backend) => self
                    .config
                    .read(cx)
                    .engine_trust(&backend.id)
                    .and_then(|t| {
                        let mut notes = Vec::new();
                        let danger = !engine::overridden(t, cx).is_empty();
                        if danger {
                            notes.push(msg::backends_attention_overrides(cx).to_string());
                        }
                        if !t.has_token {
                            notes.push(msg::engines_attention_no_token(cx).to_string());
                        }
                        (!notes.is_empty()).then(|| (SharedString::from(notes.join(" · ")), danger))
                    }),
                BackendKind::Eidola => self
                    .config
                    .read(cx)
                    .eidola_trust(&backend.id)
                    .filter(|t| !eidola::overridden(t, &backend.id, cx).is_empty())
                    .map(|_| (msg::backends_attention_overrides(cx), true)),
                BackendKind::Local => {
                    let n = self
                        .local_models
                        .read(cx)
                        .models()
                        .iter()
                        .filter(|m| {
                            matches!(
                                m.integrity,
                                Some(
                                    LocalModelIntegrity::Changed { .. }
                                        | LocalModelIntegrity::Missing
                                )
                            )
                        })
                        .count();
                    (n > 0).then(|| (msg::backends_attention_local(cx, n as i64), false))
                }
                _ => None,
            }
        };
        RowSummary {
            line: SharedString::from(format!("{kind} · {state}")),
            attention,
        }
    }

    /// The open page's frame: the back verb, then whatever the page is.
    fn page_frame(
        &self,
        title: SharedString,
        body: Vec<gpui::AnyElement>,
        cx: &Context<Self>,
    ) -> gpui::AnyElement {
        let theme = cx.theme();
        let mut col = v_flex()
            .id("backends-page")
            .track_focus(&self.page_focus)
            .probe("settings/backends/page", gpui::Role::Region, title)
            .w_full()
            .gap_4()
            .child(
                div()
                    .id("backends-back")
                    .probe(
                        "settings/backends/back",
                        gpui::Role::Button,
                        msg::backends_back_name(cx),
                    )
                    .cursor_pointer()
                    .text_sm()
                    .text_color(theme.link)
                    .hover(|s| s.text_color(theme.link_hover))
                    .child(msg::backends_back(cx))
                    .on_click(cx.listener(|this, _, window, cx| this.back_to_list(window, cx))),
            );
        for child in body {
            col = col.child(child);
        }
        col.into_any_element()
    }

    /// One backend's detail, routed by its kind.
    fn render_detail(&self, backend: &BackendInfo, cx: &Context<Self>) -> Vec<gpui::AnyElement> {
        match backend.kind {
            BackendKind::Eidola if crate::stores::models::is_engine(backend) => {
                self.engine_detail(backend, cx)
            }
            BackendKind::Eidola => self.eidola_detail(backend, cx),
            BackendKind::Local => self.local_detail(backend, cx),
            BackendKind::OpenAi => self.openai_detail(backend, cx),
        }
    }

    /// Why `backend`'s models could not be listed, with a Retry that asks
    /// that backend again and no other — while its catalog stands failed. A
    /// failed catalog is otherwise asked again only when its route moves, so
    /// this is the reader's way back, and it is the reader's to take.
    fn catalog_failure(
        &self,
        backend: &BackendInfo,
        cx: &Context<Self>,
    ) -> Option<gpui::AnyElement> {
        if !backend.enabled {
            return None;
        }
        let models = self.models.read(cx);
        let catalog = models.catalog(&backend.id);
        let error = catalog.error().filter(|_| !catalog.is_loading())?;
        let theme = cx.theme();
        let name = backend.display_name.clone();
        let message =
            msg::backends_models_failed(cx, name.clone(), refusal_text(error, cx).to_string());
        let id = backend.id.clone();
        Some(
            v_flex()
                .gap_1()
                .child(
                    div()
                        .id(SharedString::from(format!("models-failed-{}", backend.id)))
                        .probe(
                            format!("settings/backends/{}/models/error", backend.id),
                            gpui::Role::Alert,
                            message.clone(),
                        )
                        .text_sm()
                        .text_color(theme.danger)
                        .child(message),
                )
                .child(
                    h_flex().child(
                        div()
                            .track_focus(&self.row_focus(MODELS_RETRY_KEY, cx))
                            .child(
                                quiet_verb(
                                    SharedString::from(format!("models-retry-{}", backend.id)),
                                    msg::backends_retry(cx),
                                    cx,
                                )
                                .probe(
                                    format!("settings/backends/{}/models/retry", backend.id),
                                    gpui::Role::Button,
                                    msg::backends_models_retry_name(cx, name),
                                )
                                .on_click(cx.listener(
                                    move |this, _, window, cx| {
                                        this.retry_catalog(id.clone(), window, cx)
                                    },
                                )),
                            ),
                    ),
                )
                .into_any_element(),
        )
    }

    /// Ask `id`'s catalog again (the failed catalog's Retry). The failure
    /// goes while the read is out, and Retry with it, so a press from it
    /// hands the keyboard to the page.
    pub fn retry_catalog(&mut self, id: String, window: &mut Window, cx: &mut Context<Self>) {
        self.press_unmounting(MODELS_RETRY_KEY, window, cx, |this, _, cx| {
            this.models.update(cx, |m, cx| m.refresh_backend(id, cx));
            true
        });
    }

    /// Test seam: the handle a failed catalog's Retry tracks, once painted.
    #[doc(hidden)]
    pub fn models_retry_focus_for_test(&self) -> Option<FocusHandle> {
        self.row_focus.borrow().get(MODELS_RETRY_KEY).cloned()
    }

    /// A backend's heading: name + a one-line subtitle on the left, the
    /// enable/disable (and for an added backend, remove) verbs on the right,
    /// and the refusal of either beneath.
    fn backend_header(
        &self,
        backend: &BackendInfo,
        subtitle: SharedString,
        removable: bool,
        cx: &Context<Self>,
    ) -> gpui::AnyElement {
        let theme = cx.theme();
        let id = backend.id.clone();
        let enabled = backend.enabled;
        let name = backend.display_name.clone();

        let mut verbs = h_flex().gap_3().flex_none();
        {
            let id_t = id.clone();
            verbs = verbs.child(
                quiet_verb(
                    SharedString::from(format!("backend-toggle-{}", backend.id)),
                    if enabled {
                        msg::backends_disable(cx)
                    } else {
                        msg::backends_enable(cx)
                    },
                    cx,
                )
                .on_click(cx.listener(move |this, _, _, cx| {
                    this.toggle_backend(id_t.clone(), !enabled, cx);
                }))
                .probe(
                    format!("settings/backends/{}/toggle", backend.id),
                    gpui::Role::Button,
                    if enabled {
                        msg::backends_disable_name(cx, name.clone())
                    } else {
                        msg::backends_enable_name(cx, name.clone())
                    },
                ),
            );
        }
        if removable {
            let id_r = id.clone();
            verbs = verbs.child(
                quiet_verb(
                    SharedString::from(format!("backend-remove-{}", backend.id)),
                    msg::backends_remove(cx),
                    cx,
                )
                .on_click(cx.listener(move |this, _, window, cx| {
                    this.remove_backend(id_r.clone(), window, cx);
                }))
                .probe(
                    format!("settings/backends/{}/remove", backend.id),
                    gpui::Role::Button,
                    msg::backends_remove_name(cx, name.clone()),
                ),
            );
        }

        let mut col = v_flex()
            .w_full()
            .gap_0p5()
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
                            .child(section_header(&backend.display_name, cx))
                            .when(!enabled, |r| {
                                r.child(
                                    div()
                                        .text_xs()
                                        .italic()
                                        .text_color(theme.muted_foreground)
                                        .child(readable(msg::backends_disabled_marker(cx))),
                                )
                            }),
                    )
                    .child(verbs),
            )
            .child(
                div()
                    .text_sm()
                    .text_color(theme.muted_foreground)
                    .child(readable(subtitle)),
            );
        for op in [
            BackendOp::Enable(backend.id.clone()),
            BackendOp::Update(backend.id.clone()),
        ] {
            if let Some(band) = self.backend_band(&op, backend, cx) {
                col = col.child(div().pt_1().child(band));
            }
        }
        col.into_any_element()
    }

    /// A registry refusal's band beneath the control it was about, with its
    /// own ×. The accessible name carries the backend, since AT meets the
    /// alert without the row above it.
    fn backend_band(
        &self,
        op: &BackendOp,
        backend: &BackendInfo,
        cx: &Context<Self>,
    ) -> Option<gpui::AnyElement> {
        let error = self.backends.read(cx).op_error(op)?;
        let message = refusal_text(error, cx);
        let slug = match op {
            BackendOp::Add => "add".to_string(),
            BackendOp::Enable(id) => format!("{id}/toggle"),
            BackendOp::Update(id) => format!("{id}/update"),
            BackendOp::Remove(id) => format!("{id}/remove"),
        };
        Some(self.refusal_band(
            &format!("settings/backends/{slug}/error"),
            &backend_band_key(op),
            backend.display_name.clone().into(),
            message,
            {
                let op = op.clone();
                move |this, window, cx| this.dismiss_backend_error(&op, window, cx)
            },
            cx,
        ))
    }

    /// The add form's refusal, beneath it (or beneath Add backend… when the
    /// form was closed while the add travelled).
    fn add_band(&self, cx: &Context<Self>) -> Option<gpui::AnyElement> {
        let error = self.backends.read(cx).op_error(&BackendOp::Add)?;
        let message = refusal_text(error, cx);
        let band = self.refusal_band(
            "settings/backends/add/error",
            &backend_band_key(&BackendOp::Add),
            msg::backends_add_heading(cx),
            message,
            |this, window, cx| this.dismiss_backend_error(&BackendOp::Add, window, cx),
            cx,
        );
        // A removed backend that still holds an account or a wallet is not
        // handed to a new configuration; the way on is to bring it back, so
        // the band offers that in place (where a form is open to wait on it).
        let restorable = match error {
            AppError::BackendRestorable { backend, .. } if matches!(self.page, Page::Add(_)) => {
                Some(backend.clone())
            }
            _ => None,
        };
        let Some(id) = restorable else {
            return Some(band);
        };
        Some(
            v_flex()
                .w_full()
                .gap_1()
                .child(band)
                .child(
                    h_flex().child(
                        div()
                            .track_focus(&self.row_focus(ADD_RESTORE_KEY, cx))
                            .child(
                                quiet_verb(
                                    "add-restore",
                                    msg::backends_add_restore(cx, id.clone()),
                                    cx,
                                )
                                .probe(
                                    "settings/backends/add/restore",
                                    gpui::Role::Button,
                                    msg::backends_add_restore(cx, id.clone()),
                                )
                                .on_click(cx.listener(
                                    move |this, _, window, cx| {
                                        this.restore_from_add(id.clone(), window, cx)
                                    },
                                )),
                            ),
                    ),
                )
                .into_any_element(),
        )
    }

    /// The shared shape of a refusal standing under its control: the message
    /// in the danger band, an × that dismisses it, and the band's own focus
    /// handle so the × can hand the keyboard back when it takes the band away.
    fn refusal_band(
        &self,
        probe_name: &str,
        focus_key: &str,
        subject: SharedString,
        message: SharedString,
        dismiss: impl Fn(&mut Self, &mut Window, &mut Context<Self>) + 'static,
        cx: &Context<Self>,
    ) -> gpui::AnyElement {
        let theme = cx.theme();
        let dismiss_probe = format!("{probe_name}/dismiss");
        h_flex()
            .id(SharedString::from(probe_name.to_string()))
            .track_focus(&self.row_focus(focus_key, cx))
            .probe(
                probe_name.to_string(),
                gpui::Role::Alert,
                msg::backends_error_about(cx, subject.to_string(), message.to_string()),
            )
            .w_full()
            .gap_2()
            .items_start()
            .child(div().flex_1().min_w_0().child(error_banner(&message, cx)))
            .child(
                div()
                    .id(SharedString::from(dismiss_probe.clone()))
                    .probe(
                        dismiss_probe,
                        gpui::Role::Button,
                        msg::backends_error_dismiss_name(cx, subject.to_string()),
                    )
                    .cursor_pointer()
                    .text_color(theme.muted_foreground)
                    .hover(|s| s.text_color(theme.foreground))
                    .child("×")
                    .on_click(cx.listener(move |this, _, window, cx| dismiss(this, window, cx))),
            )
            .into_any_element()
    }

    /// The add flow: which kind, that kind's fields, Add and Cancel.
    fn add_page(&self, form: &AddForm, cx: &Context<Self>) -> Vec<gpui::AnyElement> {
        let theme = cx.theme();
        let mut out: Vec<gpui::AnyElement> = Vec::new();
        out.push(section_header(&msg::backends_add_heading(cx), cx).into_any_element());

        // The kind, as a choice even while there is one: it says what is
        // being added, and it is where the next kind goes.
        let mut kinds = h_flex().flex_wrap().gap_1();
        for kind in AddKind::ALL {
            let active = form.kind == kind;
            kinds = kinds.child(
                div()
                    .id(SharedString::from(format!("add-kind-{}", kind.slug())))
                    .probe(
                        format!("settings/backends/add/kind/{}", kind.slug()),
                        gpui::Role::Button,
                        msg::backends_add_kind_name(cx, kind.label(cx).to_string()),
                    )
                    .aria_toggled(active.into())
                    .cursor_pointer()
                    .px_2()
                    .py_0p5()
                    .rounded_md()
                    .text_xs()
                    .map(|el| {
                        if active {
                            el.bg(theme.sidebar_accent)
                                .text_color(theme.sidebar_accent_foreground)
                        } else {
                            el.text_color(theme.muted_foreground)
                                .hover(|s| s.text_color(theme.foreground))
                        }
                    })
                    .child(kind.label(cx))
                    .on_click(
                        cx.listener(move |this, _, window, cx| this.begin_add(kind, window, cx)),
                    ),
            );
        }
        out.push(labeled_row(msg::backends_add_kind(cx), kinds, cx).into_any_element());
        if form.kind == AddKind::EidolaEngine {
            out.push(
                div()
                    .pl(px(132.))
                    .text_xs()
                    .text_color(theme.muted_foreground)
                    .child(readable(msg::engines_add_lead(cx)))
                    .into_any_element(),
            );
        }

        let mut col = v_flex().w_full().gap_2();
        col = col.child(labeled_input(
            msg::backends_add_id(cx),
            "settings/backends/add/id",
            msg::backends_add_id_hint(cx),
            &form.id_state,
            cx,
        ));
        match form.kind {
            AddKind::OpenAi => {
                col = col
                    .child(labeled_input(
                        msg::backends_add_url(cx),
                        "settings/backends/add/url",
                        SharedString::default(),
                        &form.url_state,
                        cx,
                    ))
                    .child(labeled_input(
                        msg::backends_add_key(cx),
                        "settings/backends/add/key",
                        msg::backends_add_key_hint(cx),
                        &form.key_state,
                        cx,
                    ));
            }
            AddKind::EidolaGateway => {
                col = col
                    .child(labeled_input(
                        msg::backends_add_url(cx),
                        "settings/backends/add/url",
                        msg::backends_add_gateway_url_hint(cx),
                        &form.url_state,
                        cx,
                    ))
                    .child(
                        div()
                            .pl(px(132.))
                            .text_xs()
                            .text_color(theme.muted_foreground)
                            .child(readable(msg::backends_add_gateway_note(cx))),
                    );
            }
            AddKind::EidolaEngine => {
                // The word the engine's detail uses for the same field.
                col = col
                    .child(labeled_input(
                        msg::engines_url(cx),
                        "settings/backends/add/url",
                        msg::engines_add_url_hint(cx),
                        &form.url_state,
                        cx,
                    ))
                    .child(labeled_secret_input(
                        msg::engines_add_token(cx),
                        "settings/backends/add/token",
                        msg::engines_add_token_hint(cx),
                        &form.token_state,
                        cx,
                    ))
                    .child(
                        div()
                            .pl(px(132.))
                            .text_xs()
                            .text_color(theme.muted_foreground)
                            .child(readable(msg::engines_add_note(cx))),
                    );
            }
        }
        let pending = form.submitted.is_some();
        col = col.child(
            h_flex()
                .gap_4()
                .pt_1()
                .map(|row| {
                    if pending {
                        // The add is on its way: the verb is a settled
                        // decision, so it is a state, not a control.
                        row.child(
                            div()
                                .text_sm()
                                .italic()
                                .text_color(theme.muted_foreground)
                                .child(readable(msg::backends_adding(cx))),
                        )
                    } else {
                        row.child(
                            div()
                                .track_focus(&self.row_focus(ADD_SUBMIT_KEY, cx))
                                .child(
                                    quiet_verb("add-submit", msg::backends_add_submit(cx), cx)
                                        .on_click(cx.listener(|this, _, window, cx| {
                                            this.submit_add(window, cx)
                                        }))
                                        .probe(
                                            "settings/backends/add/submit",
                                            gpui::Role::Button,
                                            msg::backends_add_submit_name(cx),
                                        ),
                                ),
                        )
                    }
                })
                .child(
                    div()
                        .id("add-cancel")
                        .cursor_pointer()
                        .text_sm()
                        .text_color(theme.muted_foreground)
                        .hover(|s| s.text_color(theme.foreground))
                        .child(msg::backends_cancel(cx))
                        .on_click(cx.listener(|this, _, window, cx| this.back_to_list(window, cx)))
                        .probe(
                            "settings/backends/add/cancel",
                            gpui::Role::Button,
                            msg::backends_add_cancel_name(cx),
                        ),
                ),
        );
        out.push(col.into_any_element());
        if let Some(AddRefusal::TokenShape) = form.refusal {
            out.push(self.refusal_band(
                "settings/backends/add/token/error",
                ADD_REFUSAL_KEY,
                msg::engines_add_token(cx),
                msg::engines_token_refused_shape(cx),
                |this, window, cx| this.dismiss_add_refusal(window, cx),
                cx,
            ));
        }
        if let Some(band) = self.add_band(cx) {
            out.push(band);
        }
        out
    }

    /// A backend's Network row: the four choices, what it resolves to now, and
    /// any refusal beneath it.
    fn transport_row(&self, backend: &BackendInfo, cx: &Context<Self>) -> gpui::AnyElement {
        let theme = cx.theme();
        let default = self.default_now(cx);
        let resolves = crate::network_settings::resolution(backend, default.as_ref());
        let name = backend.display_name.clone();
        let default_name = default
            .as_ref()
            .map(|d| network_copy::name(d, cx))
            .unwrap_or_else(|| network_copy::name(&resolves, cx));
        let mut chips = h_flex().flex_wrap().gap_1();
        let choices = [
            (TransportSetting::Default, "default"),
            (TransportSetting::DIRECT, "direct"),
            (TransportSetting::TOR, "tor"),
            (TransportSetting::SOCKS5H, "socks5h"),
        ];
        for (setting, token) in choices {
            let (label, aria) = match &setting {
                TransportSetting::Fixed(t) => (
                    network_copy::name(t, cx),
                    msg::network_backend_choice_name(
                        cx,
                        name.clone(),
                        network_copy::route(t, cx).to_string(),
                    ),
                ),
                _ => (
                    msg::network_backend_follow(cx, default_name.to_string()),
                    msg::network_backend_follow_name(cx, default_name.to_string(), name.clone()),
                ),
            };
            let active = backend.transport == setting;
            let id = backend.id.clone();
            let chosen = setting.clone();
            let chip = div()
                .id(SharedString::from(format!(
                    "backend-transport-{}-{token}",
                    backend.id
                )))
                .probe(
                    format!("settings/backends/{}/transport/{token}", backend.id),
                    gpui::Role::Button,
                    aria,
                )
                .aria_toggled(active.into())
                .cursor_pointer()
                .px_2()
                .py_0p5()
                .rounded_md()
                .text_xs()
                .map(|el| {
                    if active {
                        el.bg(theme.sidebar_accent)
                            .text_color(theme.sidebar_accent_foreground)
                    } else {
                        el.text_color(theme.muted_foreground)
                            .hover(|s| s.text_color(theme.foreground))
                    }
                })
                .child(label)
                .on_click(cx.listener(move |this, _, _, cx| {
                    this.set_transport(id.clone(), chosen.clone(), cx)
                }));
            chips = chips.child(chip);
        }
        let line = msg::network_backend_resolves(
            cx,
            name.clone(),
            network_copy::route(&resolves, cx).to_string(),
        );
        let mut col = v_flex().w_full().gap_1().child(trust_row(
            msg::network_backend_row(cx),
            cx,
            v_flex().flex_1().min_w_0().gap_1().child(chips).child(
                div()
                    .id(SharedString::from(format!(
                        "backend-transport-{}-resolves",
                        backend.id
                    )))
                    .probe_value(
                        format!("settings/backends/{}/transport/resolves", backend.id),
                        gpui::Role::Label,
                        line.clone(),
                        line.clone(),
                    )
                    .text_xs()
                    .text_color(theme.muted_foreground)
                    .child(line),
            ),
        ));
        if let Some(error) = self.backends.read(cx).transport_error(&backend.id) {
            let message = crate::error_copy::text(error, cx);
            let band = format!("settings/backends/{}/transport/error", backend.id);
            let dismiss = format!("{band}/dismiss");
            let subject = msg::network_backend_row(cx);
            let id = backend.id.clone();
            col = col.child(
                h_flex()
                    .id(SharedString::from(band.clone()))
                    .track_focus(&self.row_focus(&transport_band(&backend.id), cx))
                    .probe(
                        band,
                        gpui::Role::Alert,
                        msg::network_error_about(
                            cx,
                            format!("{name} · {subject}"),
                            message.to_string(),
                        ),
                    )
                    .w_full()
                    .gap_2()
                    .items_start()
                    .child(div().flex_1().min_w_0().child(error_banner(&message, cx)))
                    .child(
                        div()
                            .id(SharedString::from(dismiss.clone()))
                            .probe(
                                dismiss,
                                gpui::Role::Button,
                                msg::network_error_dismiss_name(cx, format!("{name} · {subject}")),
                            )
                            .cursor_pointer()
                            .text_color(theme.muted_foreground)
                            .hover(|s| s.text_color(theme.foreground))
                            .child("×")
                            .on_click(cx.listener(move |this, _, window, cx| {
                                this.dismiss_transport_error(&id, window, cx)
                            })),
                    ),
            );
        }
        col.into_any_element()
    }
}

impl Render for BackendsSettingsView {
    fn render(&mut self, _window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let muted = cx.theme().muted_foreground;
        let col = v_flex()
            .id("backends-pane")
            .track_focus(&self.focus_handle)
            // **The handback target has to be a node, and a node needs a
            // role.** gpui registers any element with a tracked handle and an
            // id as focusable, but `set_focus` only reports a node the tree
            // actually has — an element with no role never got one, and the
            // adapter logs "it has an id but no role" and leaves focus at the
            // window root. So the pane names itself: a landmark it was owed
            // anyway. `Region` is a container role, so this adds no tab stop.
            .probe(
                "settings/backends/pane",
                gpui::Role::Region,
                msg::backends_title(cx),
            )
            .px_6()
            .py_5()
            .gap_4()
            .w_full();
        // The pane's own title, in the voice Wallet ("Credentials") and
        // Templates ("Space Templates") already use. It stands on every page,
        // because it is also what keeps the first control — a list row, a
        // detail's way back — clear of the window's drag band, which takes
        // the mouse.
        let col = col.child(
            div()
                .text_color(muted)
                .text_sm()
                .font_medium()
                .child(readable(msg::backends_title(cx))),
        );
        let page: Vec<gpui::AnyElement> = match &self.page {
            Page::List => self.list_page(cx),
            Page::Add(form) => {
                let body = self.add_page(form, cx);
                vec![self.page_frame(msg::backends_add_heading(cx), body, cx)]
            }
            Page::Backend(id) => match self.backends.read(cx).get(id).cloned() {
                Some(backend) => {
                    let body = self.render_detail(&backend, cx);
                    vec![self.page_frame(backend.display_name.clone().into(), body, cx)]
                }
                // Not in the snapshot (a registry that has not answered, or a
                // row just removed before the observer closes the page): the
                // list, which says which of those it is.
                None => self.list_page(cx),
            },
        };
        let mut section = v_flex().w_full().gap_3();
        for child in page {
            section = section.child(child);
        }
        col.child(section)
    }
}

// --- Local helpers (the settings voice — mirrors general.rs) --------------

/// What a list row says about its backend: the kind-and-state line, and the
/// note asking for the reader's attention (its words, and whether it is a
/// danger rather than a warning). The row paints both and speaks both.
struct RowSummary {
    line: SharedString,
    attention: Option<(SharedString, bool)>,
}

/// The focus key of the list row for `id`.
fn list_row_key(id: &str) -> String {
    format!("list-row:{id}")
}

/// The focus key of the Add backend… verb.
const ADD_VERB_KEY: &str = "list-add";
/// The focus key of the add form's Add verb.
const ADD_SUBMIT_KEY: &str = "add-submit";
/// The focus key of a failed catalog's Retry.
const MODELS_RETRY_KEY: &str = "models-retry";
/// The focus key of the add refusal's Restore verb.
const ADD_RESTORE_KEY: &str = "add-restore";
/// The focus key of the add form's own refusal band.
const ADD_REFUSAL_KEY: &str = "add-refusal";

/// The focus key of whichever registry retry is painted (the failure panel or
/// the stale strip; never both).
const REGISTRY_RETRY_KEY: &str = "registry-retry";

/// The focus key a registry refusal's band tracks.
fn backend_band_key(op: &BackendOp) -> String {
    format!("backend-error:{op:?}")
}

/// The focus key a row's transport refusal band tracks.
fn transport_band(id: &str) -> String {
    format!("transport-error:{id}")
}

/// A backend's name as the panes beside this one say it: its own name, with
/// a direct engine marked as the reader's own so it is not taken for a
/// gateway.
pub(crate) fn spoken_name(backend: &BackendInfo, cx: &App) -> String {
    if crate::stores::models::is_engine(backend) {
        msg::engines_named(cx, backend.display_name.clone()).to_string()
    } else {
        backend.display_name.clone()
    }
}

/// A backend's kind, as its row names it.
fn kind_label(backend: &BackendInfo, cx: &App) -> SharedString {
    match backend.kind {
        BackendKind::Eidola if backend.id == eidola_app_core::EIDOLA_BACKEND_ID => {
            msg::backends_kind_eidola(cx)
        }
        BackendKind::Eidola if crate::stores::models::is_engine(backend) => msg::engines_kind(cx),
        BackendKind::Eidola => msg::backends_kind_gateway(cx),
        BackendKind::Local => msg::backends_kind_local(cx),
        BackendKind::OpenAi => msg::backends_kind_openai(cx),
    }
}

/// The words for a refused registry or local-model write: the local-model
/// refusals and a gateway's holdings in this pane's own sentences, and anything
/// else in the shared ones ([`crate::error_copy`]).
pub(crate) fn refusal_text(error: &AppError, cx: &App) -> SharedString {
    match error {
        AppError::LocalModelChanged {
            accepted_sha256,
            found_sha256,
            ..
        } => msg::backends_local_refused_changed(
            cx,
            short_hash(found_sha256),
            short_hash(accepted_sha256),
        ),
        AppError::LocalModelMissing { path, .. } => {
            msg::backends_local_refused_missing(cx, path.clone())
        }
        AppError::LocalModelNotDownloaded { model } => {
            msg::backends_local_refused_not_added(cx, model.clone())
        }
        AppError::BackendHeld { backend, holdings } => msg::backends_refused_held(
            cx,
            backend.clone(),
            fmt::enumeration(cx, &removal::holdings_phrases(holdings, cx)),
        ),
        AppError::BackendRestorable { backend, holdings } => msg::backends_refused_restorable(
            cx,
            backend.clone(),
            fmt::enumeration(cx, &removal::holdings_phrases(holdings, cx)),
        ),
        other => crate::error_copy::text(other, cx),
    }
}

/// A hash as a reader can compare it at a glance: the algorithm and its first
/// twelve hex digits.
pub(crate) fn short_hash(hex: &str) -> String {
    format!("sha256:{}…", &hex[..12.min(hex.len())])
}

/// A quiet "Copy" text verb that places `value` on the clipboard. Mirrors the
/// Record window's copy affordance (`write_to_clipboard`); the click touches
/// no view state, so it takes a plain handler rather than `cx.listener`.
fn copy_verb(
    id: impl Into<gpui::ElementId>,
    probe_name: String,
    aria: SharedString,
    value: String,
    cx: &gpui::App,
) -> gpui::Stateful<gpui::Div> {
    let theme = cx.theme();
    div()
        .id(id)
        .probe(probe_name, gpui::Role::Button, aria)
        // The name says *what* is copied, short enough to hear; the value
        // carries the payload itself for AT that reads it on request.
        .aria_value(value.clone())
        .flex_none()
        .text_xs()
        .cursor_pointer()
        .text_color(theme.link)
        .hover(|s| s.text_color(theme.link_hover))
        .child(msg::backends_copy(cx))
        .on_click(move |_, _, cx| {
            cx.write_to_clipboard(ClipboardItem::new_string(value.clone()));
        })
}

fn section_header(label: &str, cx: &gpui::App) -> gpui::Div {
    let theme = cx.theme();
    div()
        .text_color(theme.foreground)
        .font_medium()
        .child(readable(SharedString::from(label.to_string())))
}

/// A two-column label/value field row (mirrors general.rs's `field_row`),
/// used by the Eidola detail's connection + trust surface and the Network
/// row.
fn trust_row<C: IntoElement>(
    label: impl Into<SharedString>,
    cx: &gpui::App,
    child: C,
) -> impl IntoElement {
    let theme = cx.theme();
    h_flex()
        .w_full()
        .gap_4()
        .py_1()
        .items_start()
        .child(
            div()
                .w(px(144.))
                .flex_none()
                .text_sm()
                .text_color(theme.muted_foreground)
                .child(label.into()),
        )
        .child(div().flex_1().min_w_0().child(child))
}

fn subsection_header(label: impl Into<SharedString>, cx: &gpui::App) -> impl IntoElement {
    let theme = cx.theme();
    div()
        .pt_2()
        .text_color(theme.muted_foreground)
        .text_sm()
        .font_medium()
        .child(readable(label.into()))
}

/// A refusal's words in the danger band. They wrap: a refusal is a sentence
/// or two, and the band is as wide as the control it stands under.
fn error_banner(message: &str, cx: &gpui::App) -> impl IntoElement {
    let theme = cx.theme();
    div()
        .w_full()
        .min_w_0()
        .px_3()
        .py_2()
        .rounded_md()
        .bg(theme.danger.opacity(0.08))
        .text_sm()
        .text_color(theme.danger)
        .child(SharedString::from(message.to_string()))
}

/// A quiet text verb (the settings surface's button voice).
fn quiet_verb(
    id: impl Into<gpui::ElementId>,
    label: impl Into<SharedString>,
    cx: &gpui::App,
) -> gpui::Stateful<gpui::Div> {
    let theme = cx.theme();
    div()
        .id(id)
        .cursor_pointer()
        .flex_none()
        .text_sm()
        .text_color(theme.link)
        .hover(|s| s.text_color(theme.link_hover))
        .child(label.into())
}

/// A label beside something that is not a text field (the add flow's kind).
fn labeled_row<C: IntoElement>(label: SharedString, child: C, cx: &gpui::App) -> impl IntoElement {
    let theme = cx.theme();
    h_flex()
        .w_full()
        .gap_3()
        .items_center()
        .child(
            div()
                .w(px(120.))
                .flex_none()
                .text_sm()
                .text_color(theme.muted_foreground)
                .child(label),
        )
        .child(div().flex_1().min_w_0().child(child))
}

/// A labelled input row for the add form.
fn labeled_input(
    label: SharedString,
    probe_name: &str,
    hint: SharedString,
    state: &Entity<InputState>,
    cx: &gpui::App,
) -> impl IntoElement {
    let theme = cx.theme();
    let mut row = v_flex().w_full().gap_0p5().child(
        h_flex()
            .w_full()
            .gap_3()
            .items_center()
            .child(
                div()
                    .w(px(120.))
                    .flex_none()
                    .text_sm()
                    .text_color(theme.muted_foreground)
                    .child(label.clone()),
            )
            .child(
                div()
                    .id(SharedString::from(probe_name.to_string()))
                    .probe_bounds(probe_name.to_string(), gpui::Role::TextInput, label.clone())
                    .flex_1()
                    .min_w_0()
                    .child(
                        Input::new(state)
                            .aria_label(label)
                            .py(crate::theme::INPUT_PY),
                    ),
            ),
    );
    if !hint.is_empty() {
        row = row.child(
            div()
                .pl(px(132.))
                .text_xs()
                .text_color(theme.muted_foreground.opacity(0.8))
                .child(readable(hint)),
        );
    }
    row
}

/// A labelled masked input row for the add form: a secret, which the field
/// hides and hands to assistive technology as a password.
fn labeled_secret_input(
    label: SharedString,
    probe_name: &str,
    hint: SharedString,
    state: &Entity<InputState>,
    cx: &gpui::App,
) -> impl IntoElement {
    let theme = cx.theme();
    v_flex()
        .w_full()
        .gap_0p5()
        .child(
            h_flex()
                .w_full()
                .gap_3()
                .items_center()
                .child(
                    div()
                        .w(px(120.))
                        .flex_none()
                        .text_sm()
                        .text_color(theme.muted_foreground)
                        .child(label.clone()),
                )
                .child(
                    div()
                        .id(SharedString::from(probe_name.to_string()))
                        .probe_bounds(probe_name.to_string(), gpui::Role::TextInput, label.clone())
                        .flex_1()
                        .min_w_0()
                        .child(
                            Input::new(state)
                                .aria_label(label)
                                .content_type(InputContentType::Password)
                                .py(crate::theme::INPUT_PY),
                        ),
                ),
        )
        .child(
            div()
                .pl(px(132.))
                .text_xs()
                .text_color(theme.muted_foreground.opacity(0.8))
                .child(readable(hint)),
        )
}

/// A model file's size, as the reader's language writes one.
fn fmt_size(bytes: u64, cx: &gpui::App) -> String {
    fmt::bytes(cx, bytes, fmt::ByteUnits::Decimal)
}
