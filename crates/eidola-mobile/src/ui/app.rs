//! The app's one window: booting, the stack of screens (`super::nav`), and
//! the frame they sit in.
//!
//! **The bundle confirms after it has drawn.** Boot opens the profile
//! ([`crate::boot::prepare`]) while this window shows "Opening…"; once the
//! first screen (the Library, or the first run) has been drawn, the next
//! frame confirms the bundle with the shell
//! (`bundle.confirm`). A bundle that boots but cannot draw never confirms, and
//! the shell falls back at the next launch (`mobile/shell-contract.md` →
//! Provisional activation). A boot that fails shows why, and never confirms.
//!
//! **The frame avoids everything that covers the page**: the notch, the status
//! bar, the home indicator and the software keyboard. The webview reports the
//! safe areas (`env(safe-area-inset-*)`) and the keyboard (the visual
//! viewport), and `Window::fully_visible_bounds` is their intersection; the
//! screens are laid out inside it while the paper fills the whole viewport.
//! (`insets().ime` stays zero on the web, so the visual viewport is what
//! carries the keyboard.) On Android the shell already pads the webview by
//! the system bars and the keyboard, so the same rule leaves nothing more to
//! avoid.

use std::rc::Rc;
use std::sync::Arc;

use eidola_app_core::AppCore;
use eidola_gui_common::loadable::Loadable;
use eidola_gui_common::probe::Probe as _;
use eidola_gui_common::stores::ConfigStore;
use eidola_gui_common::window_input::WindowInput;
use futures_util::future::LocalBoxFuture;
use gpui::{
    AnyElement, AppContext as _, Context, Entity, FocusHandle, InteractiveElement as _,
    IntoElement, MouseButton, ParentElement as _, Render, Role, SharedString,
    StatefulInteractiveElement as _, Styled as _, Subscription, Task, Window, div, px,
};
use gpui_component::ActiveTheme as _;

use super::about::{AboutView, LicencesView};
use super::account_flow::EIDOLA_BACKEND;
use super::account_view::{AccountView, WalletView};
use super::appearance::AppearanceView;
use super::conversation_view::{ConversationSessions, ConversationView, ConversationViewEvent};
use super::host::Host;
use super::i18n::{self, msg};
use crate::boot::BootError;
use crate::protocol::ShellError;

use super::library::{LibraryEvent, LibraryView};
use super::nav::{self, Dest, NavEvent};
use super::onboarding::{OnboardingStart, OnboardingView};
use super::purchase::PurchaseView;
use super::settings::SettingsView;
use super::shell_copy;
use super::stores::Stores;
use super::theme;
use super::updates_view::UpdatesView;
use super::widgets::{focus_screen, keep_keyboard};
use super::{HEADER_HEIGHT, TOUCH, scaled};

/// Confirms the bundle with its shell (`bundle.confirm`). An error means
/// nothing more can be kept in this session
/// ([`BootError::ends_session`]); it is shown as a failed start.
pub type Confirm = Box<dyn FnOnce() -> LocalBoxFuture<'static, Result<(), BootError>>>;

/// What a successful boot hands the interface.
pub struct Booted {
    pub core: AppCore,
    pub host: Rc<dyn Host>,
    pub confirm: Confirm,
}

/// The boot, as the window's first task runs it: the shell, the profile, the
/// database. An error is what the failure screen words.
pub type Boot = LocalBoxFuture<'static, Result<Booted, BootError>>;

/// One screen of the stack.
enum Screen {
    Library(Entity<LibraryView>),
    Conversation(Entity<ConversationView>),
    Onboarding(Entity<OnboardingView>),
    Settings(Entity<SettingsView>),
    Account(Entity<AccountView>),
    Wallet(Entity<WalletView>),
    Purchase(Entity<PurchaseView>),
    Appearance(Entity<AppearanceView>),
    Updates(Entity<UpdatesView>),
    About(Entity<AboutView>),
    Licences(Entity<LicencesView>),
}

impl Screen {
    fn element(&self) -> AnyElement {
        match self {
            Screen::Library(v) => v.clone().into_any_element(),
            Screen::Conversation(v) => v.clone().into_any_element(),
            Screen::Onboarding(v) => v.clone().into_any_element(),
            Screen::Settings(v) => v.clone().into_any_element(),
            Screen::Account(v) => v.clone().into_any_element(),
            Screen::Wallet(v) => v.clone().into_any_element(),
            Screen::Purchase(v) => v.clone().into_any_element(),
            Screen::Appearance(v) => v.clone().into_any_element(),
            Screen::Updates(v) => v.clone().into_any_element(),
            Screen::About(v) => v.clone().into_any_element(),
            Screen::Licences(v) => v.clone().into_any_element(),
        }
    }
}

/// Why the app did not start, in the reader's language.
fn start_failure(error: &BootError, cx: &gpui::App) -> SharedString {
    let reason = match error {
        BootError::Profile(error) => eidola_gui_common::error_copy::text(error, cx),
        BootError::Shell(error) => shell_copy::text(error, cx),
        BootError::Confirm(error) => {
            return msg::app_confirm_failed(cx, shell_copy::text(error, cx).to_string());
        }
    };
    msg::app_start_failed_detail(cx, reason.to_string())
}

/// Keep the theme and the language on what the profile's config says, now and
/// at every change of it. App-lifetime, so detached.
fn follow_config(stores: &Stores, preferred_languages: Vec<String>, cx: &mut gpui::App) {
    let config = stores.shared.config.clone();
    let follow = move |config: Entity<ConfigStore>, cx: &mut gpui::App| {
        let Some(state) = config.read(cx).state() else {
            return;
        };
        let settings = theme::settings_of(state);
        let language = i18n::resolve(state.language.as_deref(), &preferred_languages);
        theme::set_settings(settings, cx);
        i18n::apply(language, cx);
    };
    follow(config.clone(), cx);
    cx.observe(&config, follow).detach();
}

enum AppState {
    Starting,
    Failed(BootError),
    /// Booted; the first screen waits for the account check.
    Ready {
        stores: Box<Stores>,
        /// The screen stack, the root first. Empty until the first screen
        /// is chosen.
        stack: Vec<Screen>,
        sessions: Entity<ConversationSessions>,
    },
}

pub struct AppView {
    state: AppState,
    boot_task: Option<Task<()>>,
    /// Taken by the first frame that shows the booted app.
    confirm: Option<Confirm>,
    confirm_task: Option<Task<()>>,
    pending_navigation: Vec<Navigation>,
    /// One subscription per screen on the stack.
    subscriptions: Vec<Subscription>,
    _back: Option<Task<()>>,
    _foreground: Option<Task<()>>,
    _first_screen: Option<Subscription>,
    external_task: Option<Task<()>>,
    external_error: Option<ShellError>,
    external_dismiss: FocusHandle,
    window_input: Entity<WindowInput>,
}

impl AppView {
    /// The account store of an open profile.
    #[doc(hidden)]
    pub fn account_for_test(&self) -> Option<Entity<eidola_gui_common::stores::AccountStore>> {
        match &self.state {
            AppState::Ready { stores, .. } => Some(stores.account.clone()),
            _ => None,
        }
    }

    pub fn new(
        boot: Boot,
        preferred_languages: Vec<String>,
        _window: &mut Window,
        cx: &mut Context<Self>,
    ) -> Self {
        let weak = cx.entity().downgrade();
        let external = weak.clone();
        cx.set_global(eidola_gui_common::host::HostServices {
            open_space: Rc::new(move |cx, _, id| {
                weak.update(cx, |this, cx| {
                    this.pending_navigation
                        .push(Navigation::Open(LibraryEvent::Open(id)));
                    cx.notify();
                })
                .ok();
            }),
            open_url: Rc::new(move |cx, url| {
                external
                    .update(cx, |this, cx| this.open_external(url, cx))
                    .ok();
            }),
            ..Default::default()
        });
        // Until the profile is open and its language is known, the phone's own.
        i18n::apply(i18n::resolve(None, &preferred_languages), cx);
        let boot_task = cx.spawn(async move |this, cx| {
            let result = boot.await;
            this.update(cx, |this, cx| this.booted(result, preferred_languages, cx))
                .ok();
        });
        // The system's back gesture (Android), one listener for the app.
        let back = nav::system_back_events().map(|mut events| {
            cx.spawn(async move |this, cx| {
                while events.recv().await.is_some() {
                    if this
                        .update(cx, |this, cx| {
                            eidola_gui_common::host::abandon_pending_opens(cx);
                            this.pending_navigation.push(Navigation::SystemBack);
                            cx.notify();
                        })
                        .is_err()
                    {
                        break;
                    }
                }
            })
        });
        // Back from the browser after a checkout: the balance is read again.
        let foreground = nav::foreground_events().map(|mut events| {
            cx.spawn(async move |this, cx| {
                while events.recv().await.is_some() {
                    let returned = this.update(cx, |this, cx| {
                        if let AppState::Ready { stores, .. } = &this.state {
                            stores
                                .account_flow
                                .update(cx, |f, cx| f.returned_to_foreground(cx));
                        }
                    });
                    if returned.is_err() {
                        break;
                    }
                }
            })
        });
        Self {
            state: AppState::Starting,
            boot_task: Some(boot_task),
            confirm: None,
            confirm_task: None,
            pending_navigation: Vec::new(),
            subscriptions: Vec::new(),
            _back: back,
            _foreground: foreground,
            _first_screen: None,
            external_task: None,
            external_error: None,
            external_dismiss: cx.focus_handle().tab_index(0).tab_stop(true),
            window_input: WindowInput::new(cx),
        }
    }

    /// The booted app's stores.
    #[cfg(feature = "dev")]
    pub fn stores_for_test(&self) -> Option<Stores> {
        match &self.state {
            AppState::Ready { stores, .. } => Some(stores.as_ref().clone()),
            _ => None,
        }
    }

    fn open_external(&mut self, url: String, cx: &mut Context<Self>) {
        let AppState::Ready { stores, .. } = &self.state else {
            return;
        };
        let open = stores.host.open_external(url);
        self.external_error = None;
        self.external_task = Some(cx.spawn(async move |this, cx| {
            let result = open.await;
            this.update(cx, |this, cx| {
                this.external_task = None;
                this.external_error = result.err();
                cx.notify();
            })
            .ok();
        }));
    }

    fn booted(
        &mut self,
        result: Result<Booted, BootError>,
        preferred_languages: Vec<String>,
        cx: &mut Context<Self>,
    ) {
        self.boot_task = None;
        match result {
            Err(reason) => {
                log::error!("boot failed: {reason}");
                self.state = AppState::Failed(reason);
            }
            Ok(booted) => {
                let core = Arc::new(booted.core);
                let stores = Stores::new(core, booted.host, cx);
                follow_config(&stores, preferred_languages, cx);
                theme::start_clock(cx);
                self.confirm = Some(booted.confirm);
                // The first screen: the first run when there is no account
                // and the reader has not chosen to go on without one (the
                // Eidola backend is still enabled), else the Library. Waits
                // for the registry read, so nothing flashes.
                let backends = stores.shared.backends.clone();
                self._first_screen = Some(cx.observe(&backends, |this, _, cx| {
                    this.choose_first_screen(cx);
                }));
                self.state = AppState::Ready {
                    stores: Box::new(stores),
                    stack: Vec::new(),
                    sessions: cx.new(|_| ConversationSessions::default()),
                };
                self.choose_first_screen(cx);
            }
        }
        cx.notify();
    }

    fn choose_first_screen(&mut self, cx: &mut Context<Self>) {
        let AppState::Ready { stores, stack, .. } = &self.state else {
            return;
        };
        if !stack.is_empty() {
            self._first_screen = None;
            return;
        }
        let backends = stores.shared.backends.read(cx);
        if matches!(backends.state(), Loadable::NotLoaded | Loadable::Loading) {
            return;
        }
        // A failed read errs toward showing the first run, which the reader
        // can leave.
        let first_run = !stores.has_account(cx) && backends.is_enabled(EIDOLA_BACKEND);
        self._first_screen = None;
        self.pending_navigation
            .push(Navigation::First { first_run });
        cx.notify();
    }

    fn subscribe(&mut self, screen: &Screen, cx: &mut Context<Self>) -> Subscription {
        fn nav(this: &mut AppView, event: NavEvent, cx: &mut Context<AppView>) {
            if matches!(event, NavEvent::Back | NavEvent::Home) {
                eidola_gui_common::host::abandon_pending_opens(cx);
            }
            this.pending_navigation.push(Navigation::Nav(event));
            cx.notify();
        }
        match screen {
            Screen::Library(v) => cx.subscribe(v, |this, _, event: &LibraryEvent, cx| {
                this.pending_navigation.push(match event {
                    LibraryEvent::Settings => Navigation::Nav(NavEvent::To(Dest::Settings)),
                    other => Navigation::Open(other.clone()),
                });
                cx.notify();
            }),
            Screen::Conversation(v) => cx.subscribe(
                v,
                |this, _, event: &ConversationViewEvent, cx| match event {
                    ConversationViewEvent::Back => nav(this, NavEvent::Back, cx),
                },
            ),
            Screen::Onboarding(v) => cx.subscribe(v, |this, _, e: &NavEvent, cx| nav(this, *e, cx)),
            Screen::Settings(v) => cx.subscribe(v, |this, _, e: &NavEvent, cx| nav(this, *e, cx)),
            Screen::Account(v) => cx.subscribe(v, |this, _, e: &NavEvent, cx| nav(this, *e, cx)),
            Screen::Wallet(v) => cx.subscribe(v, |this, _, e: &NavEvent, cx| nav(this, *e, cx)),
            Screen::Purchase(v) => cx.subscribe(v, |this, _, e: &NavEvent, cx| nav(this, *e, cx)),
            Screen::Appearance(v) => cx.subscribe(v, |this, _, e: &NavEvent, cx| nav(this, *e, cx)),
            Screen::Updates(v) => cx.subscribe(v, |this, _, e: &NavEvent, cx| nav(this, *e, cx)),
            Screen::About(v) => cx.subscribe(v, |this, _, e: &NavEvent, cx| nav(this, *e, cx)),
            Screen::Licences(v) => cx.subscribe(v, |this, _, e: &NavEvent, cx| nav(this, *e, cx)),
        }
    }
}

/// A navigation asked for by a screen, carried out at the next render (where
/// there is a window to build the next screen's editors in).
enum Navigation {
    /// The first screen, once the account check answered.
    First {
        first_run: bool,
    },
    Open(LibraryEvent),
    Nav(NavEvent),
    /// Android's back gesture: its history entry is already gone.
    SystemBack,
}

impl AppView {
    fn build(
        &self,
        dest: Dest,
        stores: &Stores,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> Screen {
        let s = stores.clone();
        match dest {
            Dest::Settings => Screen::Settings(cx.new(|cx| SettingsView::new(s, cx))),
            Dest::Account => Screen::Account(cx.new(|cx| AccountView::new(s, cx))),
            Dest::Wallet => Screen::Wallet(cx.new(|cx| WalletView::new(s, cx))),
            Dest::Purchase => Screen::Purchase(cx.new(|cx| PurchaseView::new(s, cx))),
            Dest::Appearance => Screen::Appearance(cx.new(|cx| AppearanceView::new(s, cx))),
            Dest::Updates => Screen::Updates(cx.new(|cx| UpdatesView::new(s, cx))),
            Dest::About => Screen::About(cx.new(|cx| AboutView::new(s, cx))),
            Dest::Licences => Screen::Licences(cx.new(|cx| LicencesView::new(s, cx))),
            Dest::SetUpAccount => Screen::Onboarding(
                cx.new(|cx| OnboardingView::new(s, OnboardingStart::Choose, window, cx)),
            ),
            Dest::AcceptTerms => Screen::Onboarding(
                cx.new(|cx| OnboardingView::new(s, OnboardingStart::AcceptTerms, window, cx)),
            ),
        }
    }

    fn push(&mut self, screen: Screen, cx: &mut Context<Self>) {
        let subscription = self.subscribe(&screen, cx);
        if let AppState::Ready { stack, .. } = &mut self.state {
            if !stack.is_empty() {
                nav::history::pushed();
            }
            stack.push(screen);
            self.subscriptions.push(subscription);
        }
    }

    /// Pop the top screen (never the root). A conversation left behind is
    /// handed to the store, which discards it if nothing was written.
    fn pop(&mut self, window: &mut Window, cx: &mut Context<Self>) -> bool {
        let AppState::Ready {
            stack, sessions, ..
        } = &mut self.state
        else {
            return false;
        };
        if stack.len() <= 1 {
            return false;
        }
        eidola_gui_common::host::abandon_pending_opens(cx);
        let top = stack.pop();
        self.subscriptions.pop();
        if let Some(Screen::Conversation(view)) = top {
            sessions.update(cx, |sessions, cx| sessions.keep(view, cx));
        }
        window.dismiss_virtual_keyboard();
        if let Some(Screen::Conversation(view)) = stack.last() {
            view.update(cx, |view, cx| view.activate(window, cx));
        } else {
            focus_screen(window, cx);
        }
        true
    }

    fn navigate(&mut self, navigation: Navigation, window: &mut Window, cx: &mut Context<Self>) {
        let AppState::Ready { stores, stack, .. } = &self.state else {
            return;
        };
        let stores = stores.as_ref().clone();
        let root_is_library = matches!(stack.first(), Some(Screen::Library(_)));
        match navigation {
            Navigation::First { first_run } => {
                let screen = if first_run {
                    Screen::Onboarding(cx.new(|cx| {
                        OnboardingView::new(stores.clone(), OnboardingStart::Welcome, window, cx)
                    }))
                } else {
                    Screen::Library(cx.new(|cx| LibraryView::new(stores.clone(), cx)))
                };
                self.push(screen, cx);
                focus_screen(window, cx);
            }
            Navigation::Open(event) => {
                let id = match event {
                    LibraryEvent::Open(id) => Some(id),
                    _ => None,
                };
                // A cross-space reference may lead to a screen already in
                // this stack. Return to that lens so one space has one set of
                // drafts and quote offers in the app's one window.
                let existing = id.as_ref().and_then(|id| match &self.state {
                    AppState::Ready { stack, .. } => stack.iter().position(|screen| {
                        matches!(screen, Screen::Conversation(view)
                            if view.read(cx).conversation().read(cx).id() == id)
                    }),
                    _ => None,
                });
                if let Some(index) = existing {
                    while matches!(&self.state, AppState::Ready { stack, .. } if stack.len() > index + 1)
                    {
                        if self.pop(window, cx) {
                            nav::history::popped();
                        }
                    }
                    return;
                }
                let cached = match &mut self.state {
                    AppState::Ready { sessions, .. } => id
                        .as_ref()
                        .and_then(|id| sessions.update(cx, |sessions, _| sessions.take(id))),
                    _ => None,
                };
                // A new conversation's title; a resumed one takes focus back to
                // where the keyboard's commands reach it.
                focus_screen(window, cx);
                let view = if let Some(view) = cached {
                    view.update(cx, |view, cx| view.activate(window, cx));
                    view
                } else {
                    cx.new(|cx| {
                        ConversationView::new(
                            stores.clone(),
                            id,
                            self.window_input.clone(),
                            window,
                            cx,
                        )
                    })
                };
                self.push(Screen::Conversation(view), cx);
            }
            Navigation::Nav(NavEvent::To(dest)) => {
                let screen = self.build(dest, &stores, window, cx);
                self.push(screen, cx);
                focus_screen(window, cx);
            }
            Navigation::Nav(NavEvent::Back) => {
                if self.pop(window, cx) {
                    nav::history::popped();
                }
            }
            Navigation::SystemBack => {
                self.pop(window, cx);
            }
            Navigation::Nav(NavEvent::Home) => {
                if root_is_library {
                    while self.pop(window, cx) {}
                    nav::history::reset();
                } else {
                    // The first run was the root: the Library replaces it.
                    while self.pop(window, cx) {}
                    nav::history::reset();
                    if let AppState::Ready { stack, .. } = &mut self.state {
                        stack.clear();
                    }
                    self.subscriptions.clear();
                    window.dismiss_virtual_keyboard();
                    let library = cx.new(|cx| LibraryView::new(stores.clone(), cx));
                    self.push(Screen::Library(library), cx);
                    focus_screen(window, cx);
                }
            }
        }
    }
}

impl Render for AppView {
    fn render(&mut self, window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        for navigation in std::mem::take(&mut self.pending_navigation) {
            self.navigate(navigation, window, cx);
        }

        let background = cx.theme().background;
        let viewport = window.viewport_size();
        // The viewport reads 0×0 on the first frame in a webview: draw the
        // paper and ask for another frame rather than laying out into nothing.
        if viewport.width <= px(0.) || viewport.height <= px(0.) {
            window.request_animation_frame();
            return div()
                .id("app")
                .size_full()
                .bg(background)
                .into_any_element();
        }
        let visible = window.fully_visible_bounds();

        let content = match &self.state {
            AppState::Starting => status(
                "app/starting",
                Role::Status,
                msg::app_starting(cx),
                None,
                cx,
            )
            .into_any_element(),
            AppState::Failed(reason) => status(
                "app/start-failed",
                Role::Alert,
                msg::app_start_failed(cx),
                Some(start_failure(reason, cx)),
                cx,
            )
            .into_any_element(),
            AppState::Ready { stack, .. } if stack.is_empty() => status(
                "app/starting",
                Role::Status,
                msg::app_starting(cx),
                None,
                cx,
            )
            .into_any_element(),
            AppState::Ready { stack, .. } => {
                // The first frame that shows the booted app has been drawn by
                // the time the next one starts: confirm then.
                if let Some(confirm) = self.confirm.take() {
                    let this = cx.entity().downgrade();
                    window.on_next_frame(move |_, cx| {
                        this.update(cx, |this, cx| {
                            this.confirm_task = Some(cx.spawn(async move |this, cx| {
                                let Err(reason) = confirm().await else {
                                    return;
                                };
                                log::error!("bundle.confirm failed: {reason}");
                                this.update(cx, |this, cx| {
                                    this.state = AppState::Failed(reason);
                                    cx.notify();
                                })
                                .ok();
                            }));
                        })
                        .ok();
                    });
                }
                stack
                    .last()
                    .map(Screen::element)
                    .unwrap_or_else(|| div().into_any_element())
            }
        };

        let external_error = self.external_error.as_ref().map(|error| {
            let text = msg::account_door_failed(cx, shell_copy::text(error, cx).to_string());
            div()
                .absolute()
                .left(visible.left() + px(12.))
                .top(visible.top() + HEADER_HEIGHT)
                .w((visible.size.width - px(24.)).max(px(0.)))
                .p_3()
                .rounded_lg()
                .bg(cx.theme().secondary)
                .text_color(cx.theme().secondary_foreground)
                .text_size(scaled(cx, 16.))
                .child(
                    div()
                        .id("external-link-error")
                        .probe("app/external-error", Role::Alert, text.clone())
                        .child(text),
                )
                .child(
                    div()
                        .id("external-link-dismiss")
                        .probe(
                            "app/external-dismiss",
                            Role::Button,
                            msg::conversation_dismiss(cx),
                        )
                        .track_focus(&self.external_dismiss)
                        .min_h(TOUCH)
                        .flex()
                        .items_center()
                        .justify_end()
                        .on_mouse_down(MouseButton::Left, keep_keyboard)
                        .on_click(cx.listener(|this, _, window, cx| {
                            this.external_error = None;
                            // The button goes with the notice: hand on the
                            // focus it held (a tap gives it none).
                            if this.external_dismiss.is_focused(window) {
                                focus_screen(window, cx);
                            }
                            cx.notify();
                        }))
                        .child(msg::conversation_dismiss(cx)),
                )
        });
        div()
            .id("app")
            .on_modifiers_changed(cx.listener(|this, event, _, cx| {
                this.window_input.update(cx, |input, cx| {
                    input.update_modifiers(event, cx);
                });
            }))
            .size_full()
            .relative()
            .bg(background)
            .text_color(cx.theme().foreground)
            .child(
                div()
                    .absolute()
                    .left(visible.left())
                    .top(visible.top())
                    .w(visible.size.width)
                    .h(visible.size.height)
                    .child(content),
            )
            .children(external_error)
            .into_any_element()
    }
}

/// What stands in for the screens before there are any, said when it appears.
fn status(
    name: &'static str,
    role: Role,
    line: SharedString,
    detail: Option<SharedString>,
    cx: &Context<AppView>,
) -> impl IntoElement {
    let muted = cx.theme().muted_foreground;
    let element = div().id(name);
    match &detail {
        Some(detail) => element.probe_value(name, role, line.clone(), detail.clone()),
        None => element.probe(name, role, line.clone()),
    }
    .size_full()
    .flex()
    .flex_col()
    .items_center()
    .justify_center()
    .gap_2()
    .px(px(24.))
    .child(
        div()
            .font_family(eidola_theme::FONT_FAMILY)
            .text_size(scaled(cx, 19.))
            .text_center()
            .child(line),
    )
    .children(detail.map(|d| {
        div()
            .text_size(scaled(cx, 14.))
            .text_color(muted)
            .text_center()
            .child(d)
    }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use gpui::{TestAppContext, VisualTestContext};

    struct NoShell;

    impl crate::client::Transport for NoShell {
        fn call(
            &self,
            _: u64,
            _: String,
        ) -> futures_util::future::BoxFuture<'static, Result<String, String>> {
            Box::pin(async { Err("no shell in the navigation test".into()) })
        }
    }

    #[gpui::test]
    fn resumed_spaces_receive_keyboard_actions_without_changing_the_draft(cx: &mut TestAppContext) {
        // The shared stores receive changes from the core's real runtime.
        cx.executor().allow_parking();
        let dir = tempfile::tempdir().unwrap();
        let core = Arc::new(AppCore::new(dir.path().into(), dir.path().join("data")).unwrap());
        cx.update(super::super::init);
        let host = Rc::new(super::super::host::ShellHost::new(
            crate::client::ShellClient::new(NoShell),
            crate::protocol::Hello {
                contract: 2,
                platform: "test".into(),
                shell: "none".into(),
                methods: vec![],
            },
            super::super::host::Page {
                reload: Box::new(|| {}),
                fetch_text: Box::new(|_| Box::pin(async { Err("no bundle".into()) })),
            },
        ));
        let stores = cx.update(|cx| Stores::new(core, host, cx));
        let mut app = None;
        let window = cx.add_window(|window, cx| {
            let view = cx.new(|cx| {
                let mut app =
                    AppView::new(Box::pin(std::future::pending()), Vec::new(), window, cx);
                app.state = AppState::Ready {
                    stores: Box::new(stores.clone()),
                    stack: Vec::new(),
                    sessions: cx.new(|_| ConversationSessions::default()),
                };
                app.navigate(Navigation::First { first_run: false }, window, cx);
                app
            });
            app = Some(view.clone());
            gpui_component::Root::new(view, window, cx)
        });
        let app = app.unwrap();
        let mut vcx = VisualTestContext::from_window(window.into(), cx);
        let navigate = |navigation, vcx: &mut VisualTestContext| {
            vcx.update(|window, cx| {
                app.update(cx, |app, cx| app.navigate(navigation, window, cx));
            });
            vcx.run_until_parked();
        };
        navigate(Navigation::Open(LibraryEvent::New), &mut vcx);
        let shared = app.read_with(&vcx, |app, cx| match &app.state {
            AppState::Ready { stack, .. } => match stack.last().unwrap() {
                Screen::Conversation(view) => view.read(cx).space_view().clone(),
                _ => panic!("expected a space"),
            },
            _ => panic!("expected the booted app"),
        });
        let id = shared.read_with(&vcx, |view, cx| view.space().read(cx).id().to_string());
        let editor = shared
            .read_with(&vcx, |view, _| view.composer_state_for_test())
            .unwrap();
        editor.update(&mut vcx, |editor, cx| {
            editor.set_value("Keep these words and this cursor", cx);
            editor.begin_selection_for_test(5, 1, false, cx);
        });
        let selection = editor.read_with(&vcx, |editor, _| editor.selection());

        // Ordinary Back, a cross-space reference to a stacked screen, and a
        // cached draft opened from the Library all activate the same view.
        let find_chord = if cfg!(target_os = "macos") {
            "cmd-f"
        } else {
            "ctrl-f"
        };
        for route in 0..3 {
            if route < 2 {
                navigate(Navigation::Open(LibraryEvent::New), &mut vcx);
            }
            if route != 1 {
                navigate(Navigation::Nav(NavEvent::Back), &mut vcx);
            }
            if route != 0 {
                navigate(Navigation::Open(LibraryEvent::Open(id.clone())), &mut vcx);
            }
            vcx.simulate_keystrokes(find_chord);
            vcx.run_until_parked();
            assert!(
                shared.read_with(&vcx, |view, _| view.find_open_for_test()),
                "Find did not reach the resumed space on route {route}"
            );
            assert_eq!(
                editor.read_with(&vcx, |editor, _| editor.value().to_string()),
                "Keep these words and this cursor"
            );
            assert_eq!(
                editor.read_with(&vcx, |editor, _| editor.selection()),
                selection
            );
            vcx.update(|window, cx| {
                shared.update(cx, |view, cx| view.close_find(window, cx));
            });
        }
    }

    /// The app starts in the phone's language, before the profile that holds
    /// the reader's choice is open; so a profile that will not open says why
    /// in that language, with the raw cause quoted.
    #[gpui::test]
    fn a_failed_start_is_told_in_the_phones_language(cx: &mut TestAppContext) {
        cx.update(super::super::init);
        let mut app = None;
        cx.add_window(|window, cx| {
            let view = cx.new(|cx| {
                AppView::new(
                    Box::pin(async {
                        Err(BootError::Profile(
                            eidola_app_core::error::AppError::Database {
                                message: "disk I/O error".into(),
                            },
                        ))
                    }),
                    vec!["fr-CA".into()],
                    window,
                    cx,
                )
            });
            app = Some(view.clone());
            gpui_component::Root::new(view, window, cx)
        });
        cx.run_until_parked();
        app.unwrap().read_with(cx, |app, cx| {
            assert_eq!(msg::app_starting(cx), "Ouverture…");
            let AppState::Failed(error) = &app.state else {
                panic!("the boot failed");
            };
            assert_eq!(
                start_failure(error, cx),
                "La base de données locale a signalé une erreur. Détails\u{a0}: «\u{a0}disk I/O error\u{a0}»"
            );
        });
    }
}
