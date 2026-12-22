//! The pieces every settings-like screen is built from, so they read as one
//! app: a header with its back chevron, rows that lead somewhere, pill
//! buttons, section labels, notes, a value with a Copy verb, and a text field.
//!
//! Every control is at least [`TOUCH`] tall, carries a probe (role, localized
//! label, stable name), and keeps the keyboard where it is unless it is a
//! field. Text follows the reader's text size ([`scaled`]).
//!
//! **What is on screen is also in the accessibility tree**: a section's
//! heading and a paragraph are readable nodes; what changes by itself is a
//! live region ([`status_note`], [`error_note`], [`spoken_status`]); a control
//! that takes no tap says so. A new screen takes focus to its title
//! ([`screen_focus`]), which is what moves a screen reader to it.

use std::time::Duration;

use gpui::{
    AnyElement, App, AppContext as _, ClickEvent, Context, Entity, FocusHandle, Focusable, Global,
    Hsla, InteractiveElement as _, IntoElement, MouseButton, ParentElement, Render, Role,
    SharedString, StatefulInteractiveElement, Styled, Subscription, Task, Window, div,
    prelude::FluentBuilder as _, px,
};
use gpui_component::{ActiveTheme as _, Icon};
use gpui_kit_assets::IconName;
use gpui_markdown_editor::{MarkdownEditor, MarkdownEditorEvent, MarkdownEditorState};

use super::i18n::msg;
use super::theme;
use super::{GUTTER, HEADER_HEIGHT, TOUCH, scaled};
use eidola_gui_common::probe::Probe as _;

pub type OnClick = Box<dyn Fn(&ClickEvent, &mut Window, &mut App) + 'static>;

/// A tap on a control that is not a field must not take focus from one (the
/// keyboard would drop).
pub fn keep_keyboard(_: &gpui::MouseDownEvent, window: &mut Window, _: &mut App) {
    window.prevent_default();
}

/// The focus of the screen on show: its title holds it, or for the first run
/// its page. One handle for the app's one window, since one screen shows.
struct ScreenFocus(FocusHandle);

impl Global for ScreenFocus {}

/// Before the window opens.
pub fn install_screen_focus(cx: &mut App) {
    let handle = cx.focus_handle();
    cx.set_global(ScreenFocus(handle));
}

/// The handle a screen's title tracks.
pub fn screen_focus(cx: &App) -> Option<FocusHandle> {
    cx.try_global::<ScreenFocus>().map(|f| f.0.clone())
}

/// Move focus to the screen that has just come on show.
pub fn focus_screen(window: &mut Window, cx: &mut App) {
    if let Some(handle) = screen_focus(cx) {
        window.focus(&handle, cx);
    }
}

/// A control that takes no tap now: out of the tab order, and said to be
/// unavailable, since its dimming is all that shows it.
pub fn unavailable<E: StatefulInteractiveElement>(element: E, cx: &App) -> E {
    element
        .tab_stop(false)
        .aria_description(msg::nav_unavailable(cx))
}

/// A screen's header, whose title takes the screen's focus: the back chevron (when there is somewhere to go back
/// to), the title, and room for one trailing control.
pub fn header(
    name: &'static str,
    title: SharedString,
    back: Option<OnClick>,
    trailing: Option<AnyElement>,
    cx: &App,
) -> impl IntoElement {
    header_focusing(name, title, back, trailing, screen_focus(cx), cx)
}

/// [`header`], its title tracking `focus` (none where the screen's focus goes
/// to something else).
pub fn header_focusing(
    name: &'static str,
    title: SharedString,
    back: Option<OnClick>,
    trailing: Option<AnyElement>,
    focus: Option<FocusHandle>,
    cx: &App,
) -> impl IntoElement {
    let theme = cx.theme();
    let secondary = theme.secondary;
    div()
        .min_h(HEADER_HEIGHT)
        .flex_none()
        .flex()
        .items_center()
        .gap_1()
        .px(px(4.))
        .border_b_1()
        .border_color(theme.border)
        .map(|d| match back {
            Some(on_back) => d.child(
                div()
                    .id(SharedString::from(format!("{name}-back")))
                    .probe(format!("{name}/back"), Role::Button, msg::nav_back(cx))
                    .size(TOUCH)
                    .flex()
                    .items_center()
                    .justify_center()
                    .rounded_full()
                    .active(move |s| s.bg(secondary))
                    .on_mouse_down(MouseButton::Left, keep_keyboard)
                    .on_click(on_back)
                    .child(Icon::new(IconName::ChevronLeft).size(px(26.))),
            ),
            None => d.child(div().w(px(16.)).flex_none()),
        })
        .child(
            div()
                .id(SharedString::from(format!("{name}-title")))
                .probe(format!("{name}/title"), Role::Label, title.clone())
                .when_some(focus, |d, focus| d.track_focus(&focus))
                .flex_1()
                .min_w_0()
                .truncate()
                .font_family(eidola_theme::FONT_FAMILY)
                .text_size(scaled(cx, 19.))
                .line_height(scaled(cx, 24.))
                .child(title),
        )
        .child(match trailing {
            Some(el) => el,
            None => div().size(TOUCH).flex_none().into_any_element(),
        })
}

/// A row that leads somewhere: a label, an optional detail beneath it, and a
/// chevron.
pub fn nav_row(
    name: &'static str,
    label: SharedString,
    detail: Option<SharedString>,
    detail_color: Option<Hsla>,
    on_click: OnClick,
    cx: &App,
) -> impl IntoElement {
    let theme = cx.theme();
    let secondary = theme.secondary;
    let muted = theme.muted_foreground;
    div()
        .id(name)
        .probe(name, Role::Button, label.clone())
        .when_some(detail.clone(), |d, detail| d.aria_description(detail))
        .w_full()
        .min_h(px(56.))
        .px(GUTTER)
        .py(px(10.))
        .flex()
        .items_center()
        .gap_3()
        .border_b_1()
        .border_color(theme.border)
        .active(move |s| s.bg(secondary))
        .on_mouse_down(MouseButton::Left, keep_keyboard)
        .on_click(on_click)
        .child(
            div()
                .flex_1()
                .min_w_0()
                .flex()
                .flex_col()
                .gap(px(2.))
                .child(
                    div()
                        .font_family(eidola_theme::FONT_FAMILY)
                        .text_size(scaled(cx, 18.))
                        .child(label),
                )
                .children(detail.map(|d| {
                    div()
                        .text_size(scaled(cx, 14.))
                        .text_color(detail_color.unwrap_or(muted))
                        .child(d)
                })),
        )
        .child(
            Icon::new(IconName::ChevronRight)
                .size(px(18.))
                .text_color(muted),
        )
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Pill {
    Primary,
    Secondary,
    Danger,
}

/// A pill button. A disabled one paints its label, dimmed, and takes no tap.
pub fn pill(
    name: impl Into<SharedString>,
    label: SharedString,
    kind: Pill,
    enabled: bool,
    on_click: OnClick,
    cx: &App,
) -> impl IntoElement {
    let theme = cx.theme();
    let name = name.into();
    let (bg, fg) = match kind {
        Pill::Primary => (theme.primary, theme.primary_foreground),
        Pill::Secondary => (theme.secondary, theme.secondary_foreground),
        Pill::Danger => (theme.danger, theme.danger_foreground),
    };
    div()
        .id(name.clone())
        .probe(name, Role::Button, label.clone())
        .min_h(TOUCH)
        .min_w(TOUCH)
        // A label longer than the screen wraps.
        .max_w_full()
        .px(px(20.))
        .py(px(8.))
        .flex()
        .items_center()
        .justify_center()
        .rounded_full()
        .bg(bg)
        .text_color(fg)
        .text_size(scaled(cx, 16.))
        .text_center()
        .when(!enabled, |d| unavailable(d, cx).opacity(0.45))
        .on_mouse_down(MouseButton::Left, keep_keyboard)
        .when(enabled, |d| d.on_click(on_click))
        .child(div().min_w_0().child(label))
}

/// A small heading over a group of rows.
pub fn section(label: SharedString, cx: &App) -> impl IntoElement {
    div()
        .px(GUTTER)
        .pt(px(22.))
        .pb(px(6.))
        .text_size(scaled(cx, 13.))
        .text_color(cx.theme().muted_foreground)
        .child(readable(label))
}

/// A paragraph of quiet explanation.
pub fn note(text: SharedString, cx: &App) -> impl IntoElement {
    quiet(div(), readable(text), cx)
}

/// Text with a node of its own, which a screen reader reads as it stands
/// (a plain string child has none). The words are its id, so no two of the same
/// may stand side by side.
pub fn readable(text: SharedString) -> gpui::Text {
    gpui::text!(id = text.clone(), text)
}

/// A [`note`] that appears or changes by itself (loading, done), so a screen
/// reader says it when it does.
pub fn status_note(
    name: impl Into<SharedString>,
    text: SharedString,
    cx: &App,
) -> impl IntoElement {
    let name = name.into();
    let element = div()
        .id(name.clone())
        .probe(name, Role::Status, text.clone());
    quiet(element, text, cx)
}

fn quiet(
    element: impl Styled + ParentElement + IntoElement,
    text: impl IntoElement,
    cx: &App,
) -> impl IntoElement {
    element
        .px(GUTTER)
        .py(px(6.))
        .text_size(scaled(cx, 14.))
        .line_height(scaled(cx, 20.))
        .text_color(cx.theme().muted_foreground)
        .child(text)
}

/// A change of state that the screen shows only in passing (a button's label
/// while it works), said once by a screen reader. Takes no room.
pub fn spoken_status(name: &'static str, text: SharedString) -> impl IntoElement {
    div()
        .id(name)
        .probe(name, Role::Status, text)
        .absolute()
        .size(px(1.))
}

/// A refusal, said where it happened.
pub fn error_note(name: impl Into<SharedString>, text: SharedString, cx: &App) -> impl IntoElement {
    let name = name.into();
    div()
        .id(name.clone())
        .probe(name, Role::Alert, text.clone())
        .mx(GUTTER)
        .my(px(6.))
        .px(px(12.))
        .py(px(10.))
        .rounded_lg()
        .border_1()
        .border_color(cx.theme().danger)
        .text_size(scaled(cx, 14.))
        .line_height(scaled(cx, 20.))
        .text_color(cx.theme().danger)
        .child(text)
}

/// The row whose value was copied last, until its confirmation goes again.
struct Copied {
    key: &'static str,
    _clear: Task<()>,
}

impl Global for Copied {}

const COPIED_FOR: Duration = Duration::from_secs(3);

fn copy(key: &'static str, text: String, cx: &mut App) {
    cx.write_to_clipboard(gpui::ClipboardItem::new_string(text));
    let clear = cx.spawn(async move |cx| {
        cx.background_executor().timer(COPIED_FOR).await;
        cx.update(|cx| {
            cx.remove_global::<Copied>();
            cx.refresh_windows();
        });
    });
    cx.set_global(Copied { key, _clear: clear });
    cx.refresh_windows();
}

/// A labelled value with a Copy verb (an account id, a secret, a digest).
pub fn copy_row(
    key: &'static str,
    label: SharedString,
    value: SharedString,
    to_copy: String,
    cx: &App,
) -> impl IntoElement {
    let spoken = value.clone();
    copy_row_spoken(key, label, value, spoken, to_copy, cx)
}

/// [`copy_row`] where what is shown, what is spoken and what is copied differ:
/// a masked secret shows its mask, is said to be hidden, and copies the secret.
pub fn copy_row_spoken(
    key: &'static str,
    label: SharedString,
    value: SharedString,
    spoken: SharedString,
    to_copy: String,
    cx: &App,
) -> impl IntoElement {
    let copied = cx.try_global::<Copied>().is_some_and(|c| c.key == key);
    let theme = cx.theme();
    let copy_label = msg::nav_copy_label(cx, label.to_string());
    div()
        .px(GUTTER)
        .py(px(8.))
        .flex()
        .flex_col()
        .gap_1()
        .child(
            div()
                .text_size(scaled(cx, 13.))
                .text_color(theme.muted_foreground)
                .child(label.clone()),
        )
        .child(
            div()
                .flex()
                .items_center()
                .gap_2()
                .child(
                    div()
                        .id(SharedString::from(format!("{key}-value")))
                        .probe(
                            format!("{key}/value"),
                            Role::Label,
                            msg::nav_labelled(cx, label.to_string(), spoken.to_string()),
                        )
                        .flex_1()
                        .min_w_0()
                        .font_family(theme::MONO_FAMILY)
                        .text_size(scaled(cx, 14.))
                        .line_height(scaled(cx, 20.))
                        .child(value),
                )
                .child(
                    div()
                        .id(SharedString::from(format!("{key}-copy")))
                        .probe(format!("{key}/copy"), Role::Button, copy_label)
                        .flex_none()
                        .min_h(TOUCH)
                        .px(px(14.))
                        .flex()
                        .items_center()
                        .rounded_full()
                        .bg(theme.secondary)
                        .text_color(theme.secondary_foreground)
                        .text_size(scaled(cx, 15.))
                        .on_mouse_down(MouseButton::Left, keep_keyboard)
                        .on_click(move |_, _, cx| copy(key, to_copy.clone(), cx))
                        .child(if copied {
                            msg::nav_copied(cx)
                        } else {
                            msg::nav_copy(cx)
                        }),
                )
                .when(copied, |d| {
                    d.child(
                        div()
                            .id(SharedString::from(format!("{key}-copied")))
                            .probe(format!("{key}/copied"), Role::Status, msg::nav_copied(cx))
                            .absolute()
                            .size(px(1.)),
                    )
                }),
        )
}

/// A labelled line of text (a figure, a version).
pub fn value_row(
    name: &'static str,
    label: SharedString,
    value: SharedString,
    mono: bool,
    cx: &App,
) -> impl IntoElement {
    let theme = cx.theme();
    div()
        .id(name)
        .probe(
            name,
            Role::Label,
            msg::nav_labelled(cx, label.to_string(), value.to_string()),
        )
        .px(GUTTER)
        .py(px(8.))
        .flex()
        .flex_col()
        .gap(px(2.))
        .child(
            div()
                .text_size(scaled(cx, 13.))
                .text_color(theme.muted_foreground)
                .child(label),
        )
        .child(
            div()
                .when(mono, |d| {
                    d.font_family(theme::MONO_FAMILY).text_size(scaled(cx, 14.))
                })
                .when(!mono, |d| {
                    d.font_family(eidola_theme::FONT_FAMILY)
                        .text_size(scaled(cx, 18.))
                })
                .line_height(scaled(cx, 22.))
                .child(value),
        )
}

/// A digest in four groups of sixteen, as the shell's sheet shows it.
pub fn grouped_digest(digest: &str) -> SharedString {
    digest
        .as_bytes()
        .chunks(16)
        .map(|c| String::from_utf8_lossy(c).into_owned())
        .collect::<Vec<_>>()
        .join(" ")
        .into()
}

/// A one-line text field using the same markdown editor as the shared draft,
/// so the system keyboard and its input methods behave the same way. A touch
/// inside the field asks for the keyboard.
pub struct TextField {
    editor: Entity<MarkdownEditorState>,
    /// The value as assistive technology is told it: taken when the field is
    /// left or cleared, so typing does not make it read the whole again. While
    /// the field is edited, the page's own text control says what is typed.
    spoken: SharedString,
    _subscriptions: [Subscription; 2],
}

impl TextField {
    pub fn new(window: &mut Window, cx: &mut Context<Self>) -> Self {
        let editor = cx.new(|cx| MarkdownEditorState::new(window, cx));
        let handle = editor.focus_handle(cx).tab_index(0).tab_stop(true);
        let subscriptions = [
            cx.subscribe(&editor, |_, _, _: &MarkdownEditorEvent, cx| cx.notify()),
            cx.on_blur(&handle, window, |this, _, cx| {
                this.spoken = this.value(cx).into();
                cx.notify();
            }),
        ];
        Self {
            editor,
            spoken: SharedString::default(),
            _subscriptions: subscriptions,
        }
    }

    /// The text, with any line breaks and surrounding space a paste or the
    /// return key left in a one-line value taken out.
    pub fn value(&self, cx: &App) -> String {
        let editor = self.editor.read(cx);
        editor
            .value()
            .split(['\n', '\r'])
            .map(str::trim)
            .collect::<Vec<_>>()
            .join("")
    }

    /// End an open composition, so the value read next is what is shown.
    pub fn commit(&mut self, cx: &mut Context<Self>) {
        self.editor.update(cx, |e, cx| {
            if e.is_composing() {
                e.end_composition(cx);
            }
        });
    }

    pub fn clear(&mut self, cx: &mut Context<Self>) {
        self.editor.update(cx, |e, cx| e.set_value("", cx));
        self.spoken = SharedString::default();
    }
}

impl Focusable for TextField {
    fn focus_handle(&self, cx: &App) -> FocusHandle {
        self.editor.focus_handle(cx)
    }
}

/// How a [`TextField`] is drawn: its probe, its accessible name and its
/// placeholder are the host's, and so is `error`, what is wrong with its value
/// (said with the field; the host shows it).
pub fn text_field(
    field: &Entity<TextField>,
    name: &'static str,
    label: SharedString,
    placeholder: SharedString,
    error: Option<SharedString>,
    cx: &App,
) -> impl IntoElement {
    let theme = cx.theme();
    let state = field.read(cx);
    let border = if error.is_some() {
        theme.danger
    } else {
        theme.border
    };
    let empty = state.editor.read(cx).value().is_empty() && !state.editor.read(cx).is_composing();
    let mut style = theme::prose_style(cx);
    style.font_family = theme::MONO_FAMILY.into();
    style.font_size = scaled(cx, 16.);
    div()
        .mx(GUTTER)
        .my(px(4.))
        .flex()
        .flex_col()
        .gap_1()
        .child(
            div()
                .text_size(scaled(cx, 13.))
                .text_color(theme.muted_foreground)
                .child(label.clone()),
        )
        .child(
            div()
                .id(name)
                .probe(name, Role::TextInput, label)
                .aria_placeholder(placeholder.clone())
                .when(!state.spoken.is_empty(), |d| {
                    d.aria_value(state.spoken.clone())
                })
                .when_some(error, |d, error| d.aria_description(error))
                // A one-line value has no use for a tab character: the key
                // moves between the fields, as everywhere else.
                .capture_action(|_: &gpui_markdown_editor::editor::Tab, window, cx| {
                    cx.stop_propagation();
                    window.focus_next(cx);
                })
                .capture_action(|_: &gpui_markdown_editor::editor::ShiftTab, window, cx| {
                    cx.stop_propagation();
                    window.focus_prev(cx);
                })
                .relative()
                .min_h(TOUCH)
                .px(px(14.))
                .py(px(10.))
                .rounded(px(12.))
                .border_1()
                .border_color(border)
                .bg(theme.background)
                .capture_any_mouse_down(|_, window, _| window.request_virtual_keyboard())
                .child(MarkdownEditor::new(&state.editor).style(style))
                .when(empty, |d| {
                    d.child(
                        div()
                            .absolute()
                            .top(px(10.))
                            .left(px(14.))
                            .right(px(14.))
                            .font_family(theme::MONO_FAMILY)
                            .text_size(scaled(cx, 16.))
                            .text_color(theme.muted_foreground)
                            .child(placeholder),
                    )
                }),
        )
}

impl Render for TextField {
    fn render(&mut self, _window: &mut Window, _cx: &mut Context<Self>) -> impl IntoElement {
        div()
    }
}

/// A read-only block of markdown in the prose style (an onboarding page's
/// words). The text is the host's to push each render, so a locale change
/// reads in the new language.
pub struct Prose {
    editor: Entity<MarkdownEditorState>,
    shown: SharedString,
}

impl Prose {
    pub fn new(window: &mut Window, cx: &mut Context<Self>) -> Self {
        Self {
            editor: cx.new(|cx| MarkdownEditorState::new(window, cx)),
            shown: SharedString::default(),
        }
    }

    /// Show `text`, if it is not already what is shown.
    pub fn sync(&mut self, text: SharedString, cx: &mut Context<Self>) {
        if self.shown != text {
            self.shown = text.clone();
            self.editor
                .update(cx, |e, cx| e.set_value(text.to_string(), cx));
        }
    }

    /// The words without their markdown marks, for a screen reader: the first
    /// heading, and what follows it.
    pub fn spoken(&self) -> (SharedString, SharedString) {
        spoken_markdown(&self.shown)
    }
}

/// The app's own pages mark headings, emphasis and bullets, and nothing else.
fn spoken_markdown(markdown: &str) -> (SharedString, SharedString) {
    let mut lines = markdown
        .lines()
        .map(|line| {
            line.trim_start_matches(['#', '-'])
                .replace('*', "")
                .trim()
                .to_owned()
        })
        .filter(|line| !line.is_empty());
    let heading = lines.next().unwrap_or_default();
    (heading.into(), lines.collect::<Vec<_>>().join("\n").into())
}

impl Render for Prose {
    fn render(&mut self, _window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        div().px(GUTTER).child(
            MarkdownEditor::new(&self.editor)
                .style(theme::prose_style(cx))
                .disabled(true),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_page_is_spoken_without_its_marks() {
        let (heading, rest) =
            spoken_markdown("## *Your* control\n\nYou decide:\n\n- **Only you** can — read.\n");
        assert_eq!(heading, "Your control");
        assert_eq!(rest, "You decide:\nOnly you can — read.");
    }
}
