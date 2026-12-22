//! A mobile navigation frame around the shared desktop SpaceView. The reading
//! tree, branch gestures, minimap, drafts, find and inspector all belong to
//! `eidola-gui-common`; this screen only supplies the app's back navigation.

use std::collections::HashMap;

use eidola_gui_common::actions::ToggleInspector;
use eidola_gui_common::space::Space;
use eidola_gui_common::space_view::SpaceView;
use eidola_gui_common::window_input::WindowInput;
use gpui::{
    App, AppContext as _, Context, Entity, EventEmitter, InteractiveElement as _, IntoElement,
    ParentElement as _, Render, Role, SharedString, StatefulInteractiveElement as _, Styled as _,
    Subscription, Window, div, prelude::FluentBuilder as _, px,
};
use gpui_component::{ActiveTheme as _, Icon};
use gpui_kit_assets::IconName;

use super::i18n::msg;
use super::stores::Stores;
use super::widgets::screen_focus;
use super::{HEADER_HEIGHT, TOUCH, scaled};
use eidola_gui_common::probe::Probe as _;

pub enum ConversationViewEvent {
    Back,
}

pub struct ConversationView {
    stores: Stores,
    view: Entity<SpaceView>,
    space: Entity<Space>,
    _subscriptions: Vec<Subscription>,
}

impl EventEmitter<ConversationViewEvent> for ConversationView {}

impl ConversationView {
    pub fn new(
        stores: Stores,
        space_id: Option<String>,
        window_input: Entity<WindowInput>,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> Self {
        let view = cx.new(|cx| {
            SpaceView::new_mobile(
                stores.shared.clone(),
                space_id,
                window_input,
                HEADER_HEIGHT,
                window,
                cx,
            )
        });
        let space = view.read(cx).space().clone();
        let subscriptions = vec![
            cx.observe(&stores.spaces, |_, _, cx| cx.notify()),
            cx.observe(&space, |_, _, cx| cx.notify()),
            cx.observe(&view, |_, _, cx| cx.notify()),
        ];
        Self {
            stores,
            view,
            space,
            _subscriptions: subscriptions,
        }
    }

    pub fn conversation(&self) -> &Entity<Space> {
        &self.space
    }

    pub fn space_view(&self) -> &Entity<SpaceView> {
        &self.view
    }

    /// A retained screen is visible again in the app's one window. Restore
    /// action routing without changing its editor selection or raising the
    /// software keyboard; a touch on the draft still controls text entry.
    pub fn activate(&self, window: &mut Window, cx: &mut App) {
        let focus = self.view.read(cx).focus_handle();
        window.focus(&focus, cx);
    }

    /// Leaving the screen must not cancel an answer, lose a failed turn, or
    /// discard words. AppView keeps just these sessions until they are quiet.
    pub fn needs_keeping(&self, cx: &App) -> bool {
        self.view.read(cx).needs_keeping(cx)
    }
}

impl Render for ConversationView {
    fn render(&mut self, _window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let theme = cx.theme();
        let id = self.space.read(cx).id();
        let title = self
            .stores
            .spaces
            .read(cx)
            .list()
            .iter()
            .find(|s| s.id == id)
            .and_then(|s| s.title.clone())
            .map(SharedString::from)
            .unwrap_or_else(|| msg::conversation_untitled(cx));
        let header = div()
            .h(HEADER_HEIGHT)
            .flex_none()
            .flex()
            .items_center()
            .gap_1()
            .px(px(4.))
            .border_b_1()
            .border_color(theme.border)
            .child(
                div()
                    .id("conversation-back")
                    .probe(
                        "conversation/back",
                        Role::Button,
                        msg::conversation_back(cx),
                    )
                    .size(TOUCH)
                    .flex()
                    .items_center()
                    .justify_center()
                    .rounded_full()
                    .active(|s| s.bg(theme.secondary))
                    .on_click(cx.listener(|_, _, window, cx| {
                        window.dismiss_virtual_keyboard();
                        cx.emit(ConversationViewEvent::Back);
                    }))
                    .child(Icon::new(IconName::ChevronLeft).size(px(26.))),
            )
            .child(
                div()
                    .id("conversation-title")
                    .probe("conversation/title", Role::Label, title.clone())
                    .when_some(screen_focus(cx), |d, focus| d.track_focus(&focus))
                    .flex_1()
                    .min_w_0()
                    .truncate()
                    .font_family(eidola_theme::FONT_FAMILY)
                    .text_size(scaled(cx, 19.))
                    // The space below is laid out for this header's height.
                    .line_height(scaled(cx, 24.))
                    .child(title),
            )
            .child(
                div()
                    .id("conversation-inspector")
                    .probe(
                        "conversation/inspector",
                        Role::Button,
                        msg::conversation_details(cx),
                    )
                    .aria_expanded(self.view.read(cx).is_inspector_open())
                    .size(TOUCH)
                    .flex()
                    .items_center()
                    .justify_center()
                    .rounded_full()
                    .active(|s| s.bg(theme.secondary))
                    .on_click(cx.listener(|this, _, window, cx| {
                        window.dismiss_virtual_keyboard();
                        this.view.update(cx, |view, cx| {
                            view.toggle_inspector(&ToggleInspector, window, cx);
                        });
                    }))
                    .child(Icon::new(IconName::Settings).size(px(22.))),
            );
        div()
            .size_full()
            .flex()
            .flex_col()
            .child(header)
            .child(div().flex_1().min_h_0().relative().child(self.view.clone()))
    }
}

/// Suspended mobile screens whose drafts or running work outlive navigation.
/// Each entry observes the actual shared view and drops itself when the view
/// no longer has work to preserve. The desktop's window lifetime stays intact.
#[derive(Default)]
pub struct ConversationSessions {
    views: HashMap<String, (Entity<ConversationView>, Subscription)>,
}

impl ConversationSessions {
    pub fn keep(&mut self, view: Entity<ConversationView>, cx: &mut Context<Self>) {
        if !view.read(cx).needs_keeping(cx) {
            return;
        }
        let id = view.read(cx).conversation().read(cx).id().to_string();
        let key = id.clone();
        let observed = cx.observe(&view, move |this, view, cx| {
            if !view.read(cx).needs_keeping(cx) {
                this.views.remove(&key);
            }
        });
        self.views.insert(id, (view, observed));
    }

    pub fn take(&mut self, id: &str) -> Option<Entity<ConversationView>> {
        self.views.remove(id).map(|(view, _)| view)
    }

    pub fn contains(&self, id: &str) -> bool {
        self.views.contains_key(id)
    }
}
