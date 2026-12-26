//! Linux client-side window decorations — the window chrome layer.
//!
//! On Wayland there is no server-drawn titlebar unless the compositor offers
//! one via `zxdg_toplevel_decoration_v1`: KDE's KWin does, GNOME's Mutter
//! never does. Every Eidola window therefore *requests*
//! [`WindowDecorations::Client`] and draws its own chrome when the request is
//! granted (`Decorations::Client`), while degrading to no chrome at all when
//! the compositor insists on server-side decorations (`Decorations::Server` —
//! KDE with the user's "force SSD" preference). macOS never reaches this
//! module's rendering paths: [`ChromeRoot::wrap`] is an identity there.
//!
//! **This module is the single CSD authority.** gpui-component's root plugin
//! would wrap every client-decorated window in its own CSD layer
//! (`window_border()`: 20px shadow padding, a 1px frame in a hard-coded grey,
//! `set_client_inset`, and resize hit zones), stacking a second ring of
//! shadow padding, a second frame, and resize zones at the wrong edge under
//! ours. The app switches that wrapper off once at startup
//! (`gpui_component::set_window_border_enabled(false, cx)`, carried on our
//! gpui-component branch until upstream releases it). The root also paints an
//! opaque `bg(theme.background)`; [`themed_root`] makes it transparent so it
//! cannot fill our shadow padding.
//!
//! The layer has three parts:
//!
//! - [`ChromeRoot`] — a wrapper view installed between `gpui_component::Root`
//!   and each window's real view. It renders the zed-style CSD frame: shadow
//!   padding on untiled edges, a 1px `theme.border` frame with rounded *top*
//!   corners, resize-edge mouse handling (`start_window_resize`), the resize
//!   cursor, and the window-controls overlay.
//! - [`window_controls`] — the ghost-button cluster (minimize / zoom / close)
//!   painted at the window's top-right, in our quiet voice rather than a
//!   fake-native theme. Buttons render only for capabilities the compositor
//!   reports (`window.window_controls()`); close is always present. Deferred
//!   at a high priority so window chrome paints (and hit-tests) above any
//!   view content, including other deferred layers.
//! - Corner helpers — [`round_top_client_corners`] for full-bleed view
//!   surfaces and [`controls_reserve`] for view layouts that keep their own
//!   content clear of the cluster.
//!
//! **Containment first, corner duty second.** The inner frame clips every
//! descendant to its rect (`overflow_hidden`) — and gpui deferred draws
//! re-apply the content mask captured at their tree position, so even the
//! space view's deferred composer/minimap overlays cannot paint into the
//! shadow band. What the clip *cannot* do is follow the curve: gpui content
//! masks are strictly rectangular, so the rounded corner notches stay each
//! corner-touching surface's own duty. All four corners round: window roots
//! apply [`round_client_corners`]; bands that own part of an edge use the
//! top/bottom/single-corner variants (Settings nav band: `tl` + `bl`; the
//! space composer bar: bottom — its geometry is clamped so its bottom edge
//! always coincides with the window's); full-height edge strips keep
//! [`corner_clearance`] away from the arcs (the minimap). The helpers are
//! no-ops on macOS / SSD / tiled edges, so views apply them unconditionally.

use gpui::{
    Action, AnyView, App, AppContext, Context, CursorStyle, Decorations, Div, FocusHandle, Hsla,
    InteractiveElement, IntoElement, KeyDownEvent, MouseButton, ParentElement, Render,
    SharedString, Stateful, StatefulInteractiveElement, Styled, Subscription, Tiling, Window, div,
    prelude::FluentBuilder, px,
};
use gpui_component::{ActiveTheme, Icon, IconName, Root, Sizable, ThemeStyled as _, h_flex};

use crate::i18n::msg;
use crate::probe::Probe;

pub use eidola_gui_common::chrome::*;

/// Construct the `gpui_component::Root` for an Eidola window. On Linux the
/// background is made transparent (Root's default opaque
/// `bg(theme.background)` would fill [`ChromeRoot`]'s shadow padding with a
/// hard-edged cliff instead of letting the desktop show through). The
/// background moves into the chrome layer: the client frame paints it inside
/// the visible border, and the `Decorations::Server` arm paints it edge to
/// edge. See the module docs.
pub fn themed_root(view: AnyView, window: &mut Window, cx: &mut Context<Root>) -> Root {
    let root = Root::new(view, window, cx);
    if cfg!(target_os = "linux") {
        root.bg(gpui::transparent_black())
    } else {
        root
    }
}

/// The wrapper view between `gpui_component::Root` and a window's real view.
/// On macOS [`ChromeRoot::wrap`] returns the view unchanged (the render tree
/// is bit-identical to before this module existed); on Linux it interposes
/// the CSD frame and the primary menu.
pub struct ChromeRoot {
    child: AnyView,
    /// The primary menu while it is open. Lives here (not on views) because
    /// the menu is window chrome — every window gets the same one.
    menu: Option<OpenMenu>,
}

/// The open primary menu, which holds the keyboard: one tab stop, moved by the
/// arrow keys.
struct OpenMenu {
    /// What had the keyboard before the menu took it, and gets it back.
    previous: Option<FocusHandle>,
    panel: FocusHandle,
    /// One per row, in order.
    rows: Vec<FocusHandle>,
    active: usize,
    /// Focus leaving the menu by any road closes it.
    _focus_out: Subscription,
}

/// One command of the primary menu.
struct MenuRow {
    slug: SharedString,
    label: SharedString,
    chord: Option<String>,
    action: Box<dyn Action>,
}

impl ChromeRoot {
    /// Public (not just crate-visible) so integration tests can wrap a
    /// view the way the production window builders do.
    pub fn wrap(child: AnyView, cx: &mut App) -> AnyView {
        if cfg!(target_os = "macos") {
            return child;
        }
        Self::always(child, cx)
    }

    /// [`Self::wrap`] on every platform, for the tests of the chrome itself.
    #[doc(hidden)]
    pub fn always(child: AnyView, cx: &mut App) -> AnyView {
        cx.new(|_| ChromeRoot { child, menu: None }).into()
    }
}

gpui::actions!(chrome, [TogglePrimaryMenu]);

impl Render for ChromeRoot {
    fn render(&mut self, window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let decorations = window.window_decorations();

        match decorations {
            Decorations::Server => {
                // A native (server-drawn) titlebar handles controls, drag,
                // and resize — but the primary menu is *app* chrome, not
                // window management, so it renders in both modes. The window
                // background is painted here (edge to edge) because
                // `themed_root` makes Root's own background transparent.
                window.set_client_inset(px(0.));
                div()
                    .id("window-chrome")
                    .relative()
                    .size_full()
                    .bg(cx.theme().background)
                    .on_action(cx.listener(|this, _: &TogglePrimaryMenu, window, cx| {
                        this.toggle_menu(window, cx)
                    }))
                    .child(self.child.clone())
                    .children(self.menu_layer(cx))
                    .into_any_element()
            }
            Decorations::Client { tiling } => {
                window.set_client_inset(SHADOW_SIZE);
                self.render_client_frame(tiling, window, cx)
                    .into_any_element()
            }
        }
    }
}

impl ChromeRoot {
    fn render_client_frame(
        &mut self,
        tiling: Tiling,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> Stateful<Div> {
        let border = cx.theme().border;
        let background = cx.theme().background;
        let menu = self.menu_layer(cx);

        div()
            .id("window-backdrop")
            .size_full()
            .map(|el| round_client_corners(el, window))
            .when(!tiling.top, |el| el.pt(SHADOW_SIZE))
            .when(!tiling.bottom, |el| el.pb(SHADOW_SIZE))
            .when(!tiling.left, |el| el.pl(SHADOW_SIZE))
            .when(!tiling.right, |el| el.pr(SHADOW_SIZE))
            // Start an interactive resize on mouse-down in the hit band.
            .on_mouse_down(MouseButton::Left, move |e, window, cx| {
                let size = window.window_bounds().get_bounds().size;
                if let Some(edge) = resize_edge(e.position, SHADOW_SIZE, size, tiling) {
                    // The press is the resize and nothing else: stop the
                    // bubble so no ancestor also answers it.
                    cx.stop_propagation();
                    window.start_window_resize(edge);
                }
            })
            .on_action(
                cx.listener(|this, _: &TogglePrimaryMenu, window, cx| this.toggle_menu(window, cx)),
            )
            .child(
                // The inner frame. Chrome overlays (controls, primary menu)
                // live *inside* it so their absolute positions resolve
                // against the visible frame, not the shadow-padded backdrop.
                div()
                    .relative()
                    .size_full()
                    .cursor(CursorStyle::Arrow)
                    .map(|el| round_client_corners(el, window))
                    // Containment, not convention: clip every descendant —
                    // including deferred overlays, which re-apply the content
                    // mask captured at their tree position — to the frame's
                    // rect, so nothing can ever paint over the shadow band.
                    // The mask is rectangular (gpui masks carry no radii), so
                    // the rounded corner *notches* remain each corner-touching
                    // surface's own duty — see the module docs.
                    .overflow_hidden()
                    .bg(background)
                    .border_color(border)
                    .when(!tiling.top, |el| el.border_t_1())
                    .when(!tiling.bottom, |el| el.border_b_1())
                    .when(!tiling.left, |el| el.border_l_1())
                    .when(!tiling.right, |el| el.border_r_1())
                    .when(!tiling.is_tiled(), |el| {
                        el.shadow(vec![
                            gpui::BoxShadow::new(
                                px(0.),
                                px(2.),
                                Hsla {
                                    h: 0.,
                                    s: 0.,
                                    l: 0.,
                                    a: 0.35,
                                },
                            )
                            .blur_radius(SHADOW_SIZE - px(4.)),
                        ])
                    })
                    .child(self.child.clone())
                    // Window chrome paints (and hit-tests) above everything
                    // the view renders: the deferred pass runs after the
                    // whole normal-pass tree (and the space view's layered
                    // composer/minimap stay in the normal pass).
                    .children(
                        window_controls(window, cx)
                            .map(|controls| gpui::deferred(controls).with_priority(100)),
                    )
                    .children(menu),
            )
            // Resize cursors: declarative zones over the hit band. Placed
            // after the inner frame so they sit above content at the edges.
            .children(resize_cursor_zones(tiling))
    }
}

/// Transparent, listener-less strips and corner squares covering the resize
/// hit band, each carrying its `.cursor(...)`. gpui resolves the cursor per
/// pointer move against painted hitboxes, so this needs no re-render
/// choreography and cannot go stale the way an imperatively set cursor can
/// (an earlier paint-phase-canvas version requested the cursor with a
/// full-window hitbox, which outlived the pointer's stay in the band until
/// the next repaint — the "stuck resize arrow"). The zones carry no
/// listeners: the actual resize starts from the backdrop's mouse-down via
/// [`resize_edge`], whose geometry these zones mirror (strips: the shadow
/// margin plus [`RESIZE_INNER_REACH`] inside the frame edge; corners: 1.5×
/// the shadow size, pushed after the strips so they win hit-testing).
///
/// Coordinates are relative to the backdrop's padded content box (the
/// frame's outer edge), so the shadow margin is at negative offsets.
fn resize_cursor_zones(tiling: Tiling) -> Vec<gpui::AnyElement> {
    if tiling.top && tiling.bottom && tiling.left && tiling.right {
        return Vec::new();
    }

    // Outer offset (into the shadow margin) and strip thickness.
    let out = px(0.) - SHADOW_SIZE;
    let strip = SHADOW_SIZE + RESIZE_INNER_REACH;
    let corner = SHADOW_SIZE * 1.5;
    let zone = || div().absolute();

    let mut zones: Vec<gpui::AnyElement> = Vec::new();

    if !tiling.top {
        zones.push(
            zone()
                .top(out)
                .left(if tiling.left { px(0.) } else { out })
                .right(if tiling.right { px(0.) } else { out })
                .h(strip)
                .cursor(CursorStyle::ResizeUpDown)
                .into_any_element(),
        );
    }
    if !tiling.bottom {
        zones.push(
            zone()
                .bottom(out)
                .left(if tiling.left { px(0.) } else { out })
                .right(if tiling.right { px(0.) } else { out })
                .h(strip)
                .cursor(CursorStyle::ResizeUpDown)
                .into_any_element(),
        );
    }
    if !tiling.left {
        zones.push(
            zone()
                .left(out)
                .top(if tiling.top { px(0.) } else { out })
                .bottom(if tiling.bottom { px(0.) } else { out })
                .w(strip)
                .cursor(CursorStyle::ResizeLeftRight)
                .into_any_element(),
        );
    }
    if !tiling.right {
        zones.push(
            zone()
                .right(out)
                .top(if tiling.top { px(0.) } else { out })
                .bottom(if tiling.bottom { px(0.) } else { out })
                .w(strip)
                .cursor(CursorStyle::ResizeLeftRight)
                .into_any_element(),
        );
    }

    // Corners after strips so their diagonal cursors win where they overlap.
    if !tiling.top && !tiling.left {
        zones.push(
            zone()
                .top(out)
                .left(out)
                .w(corner)
                .h(corner)
                .cursor(CursorStyle::ResizeUpLeftDownRight)
                .into_any_element(),
        );
    }
    if !tiling.top && !tiling.right {
        zones.push(
            zone()
                .top(out)
                .right(out)
                .w(corner)
                .h(corner)
                .cursor(CursorStyle::ResizeUpRightDownLeft)
                .into_any_element(),
        );
    }
    if !tiling.bottom && !tiling.left {
        zones.push(
            zone()
                .bottom(out)
                .left(out)
                .w(corner)
                .h(corner)
                .cursor(CursorStyle::ResizeUpRightDownLeft)
                .into_any_element(),
        );
    }
    if !tiling.bottom && !tiling.right {
        zones.push(
            zone()
                .bottom(out)
                .right(out)
                .w(corner)
                .h(corner)
                .cursor(CursorStyle::ResizeUpLeftDownRight)
                .into_any_element(),
        );
    }

    zones
}

impl ChromeRoot {
    fn toggle_menu(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        if self.menu.is_some() {
            return self.close_menu(window, cx);
        }
        let panel = cx.focus_handle();
        let rows: Vec<_> = menu_rows(cx)
            .iter()
            .flatten()
            .map(|_| cx.focus_handle())
            .collect();
        let previous = window.focused(cx);
        rows[0].focus(window, cx);
        let _focus_out = cx.on_focus_out(&panel, window, |this, _, _, cx| {
            this.menu = None;
            cx.notify();
        });
        self.menu = Some(OpenMenu {
            previous,
            panel,
            rows,
            active: 0,
            _focus_out,
        });
        cx.notify();
    }

    /// Close the menu and give the keyboard back to what had it.
    fn close_menu(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        if let Some(menu) = self.menu.take() {
            if let Some(previous) = menu.previous {
                previous.focus(window, cx);
            }
            cx.notify();
        }
    }

    /// Run a command as if from where the reader was: a command about a view
    /// is answered on the way up from that view's focus.
    fn choose(&mut self, action: Box<dyn Action>, window: &mut Window, cx: &mut Context<Self>) {
        self.close_menu(window, cx);
        window.dispatch_action(action, cx);
    }

    fn menu_key(&mut self, event: &KeyDownEvent, window: &mut Window, cx: &mut Context<Self>) {
        if event.keystroke.key == "escape" {
            cx.stop_propagation();
            return self.close_menu(window, cx);
        }
        let Some(menu) = &mut self.menu else { return };
        let Some(next) =
            crate::focus::roving_target(&event.keystroke, menu.active, menu.rows.len())
        else {
            return;
        };
        cx.stop_propagation();
        menu.active = next;
        menu.rows[next].focus(window, cx);
        cx.notify();
    }

    /// The primary menu — the Linux stand-in for the macOS app/Space menus
    /// (GNOME's "primary menu" idiom, in our voice): a quiet italic "Eidola"
    /// wordmark in the window's top-left corner that opens a popover of the
    /// app-scoped commands, each with its chord rendered beside it (so the
    /// popover doubles as the keyboard-reference card). Rendered in both
    /// decoration modes — a native titlebar replaces window *management*,
    /// not the app's command surface. Returns the affordance and (when open)
    /// the popover panel, deferred so chrome paints above view content.
    ///
    /// Dismissal: click-out, a second click on the wordmark, F10 (the
    /// desktop-standard primary-menu key, bound in `install_keybindings`),
    /// Escape, tabbing away, or selecting an item. The menu takes the keyboard
    /// while it is open and gives it back when it closes.
    fn menu_layer(&mut self, cx: &mut Context<Self>) -> Vec<gpui::AnyElement> {
        let open = self.menu.is_some();
        let panel = open.then(|| self.render_menu_panel(cx));
        let theme = cx.theme();

        let wordmark = div()
            .id("chrome-menu")
            .probe("chrome/menu", gpui::Role::Button, msg::chrome_menu(cx))
            .aria_expanded(open)
            .absolute()
            .top_0()
            .left_0()
            .h(CONTROL_HEIGHT)
            .px_4()
            .flex()
            .items_center()
            .text_sm()
            .italic()
            .cursor_pointer()
            .text_color(if open {
                theme.foreground
            } else {
                theme.muted_foreground
            })
            .hover(|s| s.text_color(theme.foreground))
            // Both-phase press swallow so the drag band beneath never arms.
            .on_mouse_down(MouseButton::Left, |_, window, cx| {
                window.prevent_default();
                cx.stop_propagation();
            })
            .on_click(cx.listener(|this, _, window, cx| {
                cx.stop_propagation();
                this.toggle_menu(window, cx);
            }))
            .child("Eidola");

        let mut layer: Vec<gpui::AnyElement> = vec![
            gpui::deferred(wordmark)
                .with_priority(100)
                .into_any_element(),
        ];

        layer
            .extend(panel.map(|panel| gpui::deferred(panel).with_priority(101).into_any_element()));
        layer
    }

    fn render_menu_panel(&mut self, cx: &mut Context<Self>) -> Stateful<Div> {
        let groups = menu_rows(cx);
        let len = groups.iter().map(Vec::len).sum();
        // The registry of templates can change while the menu is open.
        let menu = self.menu.as_mut().expect("the menu is open");
        menu.rows.resize_with(len, || cx.focus_handle());
        menu.active = menu.active.min(len - 1);
        let (rows, active) = (menu.rows.clone(), menu.active);
        let panel = menu.panel.clone();

        let theme = cx.theme();
        let mut place = 0;
        gpui_component::v_flex()
            .id("chrome-menu-panel")
            .track_focus(&panel)
            .probe("chrome/menu/panel", gpui::Role::Menu, msg::chrome_menu(cx))
            .occlude()
            .absolute()
            .top(CONTROL_HEIGHT)
            .left(px(8.))
            .w(px(260.))
            .popover_style(cx)
            .py_1()
            .on_key_down(cx.listener(Self::menu_key))
            .on_mouse_down_out(cx.listener(|this, _, window, cx| this.close_menu(window, cx)))
            .children(groups.into_iter().enumerate().flat_map(|(group, items)| {
                let separator = (group > 0).then(|| {
                    div()
                        .my_1()
                        .h(px(1.))
                        .w_full()
                        .bg(theme.border)
                        .into_any_element()
                });
                let items: Vec<_> = items
                    .into_iter()
                    .map(|row| {
                        let at = place;
                        place += 1;
                        menu_item(row, &rows[at], at, len, at == active, cx).into_any_element()
                    })
                    .collect();
                separator.into_iter().chain(items)
            }))
    }
}

/// The primary menu's commands, in groups with a line between them: the macOS
/// menus' commands that a pointer has no other road to, under the same words.
///
/// The first group acts on the space in front (the macOS "Space" menu, with
/// Find and the quote verbs of "Edit"; Undo, Cut, Copy and Paste are the
/// keyboard's here), and its commands do nothing without one. The second is
/// "View", and the rest are the app's.
fn menu_rows(cx: &App) -> Vec<Vec<MenuRow>> {
    use crate::actions::{
        About, ActualSize, CheckForUpdates, FindInSpace, NewSpace, NewSpaceFromTemplate,
        OpenLibrary, OpenRecord, OpenSettings, Quit, Quote, QuoteElsewhere, QuoteInReply,
        ToggleInspector, ToggleProxy, ZoomIn, ZoomOut, primary_alt_chord, primary_chord,
        primary_shift_chord,
    };
    fn row(
        slug: impl Into<SharedString>,
        label: SharedString,
        chord: Option<String>,
        action: impl Action,
    ) -> MenuRow {
        MenuRow {
            slug: slug.into(),
            label,
            chord,
            action: Box::new(action),
        }
    }

    // Read as the menu is drawn, so a template created, renamed or removed in
    // Settings is as it now stands. Empty until the registry loads.
    let templates = cx
        .try_global::<crate::AppGlobal>()
        .map(|g| g.stores.templates.read(cx).list().to_vec())
        .unwrap_or_default();
    let mut space = vec![row(
        "new-space",
        msg::menu_new_space(cx),
        Some(primary_chord("N")),
        NewSpace,
    )];
    space.extend(templates.into_iter().enumerate().map(|(i, t)| {
        row(
            format!("template/{i}"),
            msg::menu_new_space_from(cx, t.title),
            None,
            NewSpaceFromTemplate { template_id: t.id },
        )
    }));
    space.extend([
        row(
            "inspector",
            msg::menu_inspector(cx),
            Some(primary_alt_chord("I")),
            ToggleInspector,
        ),
        row(
            "find",
            msg::menu_find(cx),
            Some(primary_chord("F")),
            FindInSpace,
        ),
        row("quote", msg::menu_quote(cx), None, Quote),
        row(
            "quote-in-reply",
            msg::menu_quote_in_reply(cx),
            None,
            QuoteInReply,
        ),
        row(
            "quote-elsewhere",
            msg::menu_quote_elsewhere(cx),
            None,
            QuoteElsewhere,
        ),
    ]);
    vec![
        space,
        vec![
            row(
                "actual-size",
                msg::menu_actual_size(cx),
                Some(primary_chord("0")),
                ActualSize,
            ),
            row(
                "zoom-in",
                msg::menu_zoom_in(cx),
                Some(primary_chord("+")),
                ZoomIn,
            ),
            row(
                "zoom-out",
                msg::menu_zoom_out(cx),
                Some(primary_chord("-")),
                ZoomOut,
            ),
        ],
        vec![
            row(
                "library",
                msg::menu_library(cx),
                Some(primary_chord("L")),
                OpenLibrary,
            ),
            row(
                "record",
                msg::menu_record(cx),
                Some(primary_shift_chord("L")),
                OpenRecord,
            ),
            row("proxy", msg::menu_proxy(cx), None, ToggleProxy),
            row(
                "settings",
                msg::menu_settings(cx),
                Some(primary_chord(",")),
                OpenSettings,
            ),
            row(
                "updates",
                msg::menu_check_updates(cx),
                None,
                CheckForUpdates,
            ),
            row("about", msg::menu_about(cx), None, About),
        ],
        vec![row(
            "quit",
            msg::menu_quit(cx),
            Some(primary_chord("Q")),
            Quit,
        )],
    ]
}

/// One row of the primary-menu popover: label left, muted chord right.
fn menu_item(
    row: MenuRow,
    focus: &FocusHandle,
    place: usize,
    len: usize,
    active: bool,
    cx: &Context<ChromeRoot>,
) -> Stateful<Div> {
    let theme = cx.theme();
    let MenuRow {
        slug,
        label,
        chord,
        action,
    } = row;
    h_flex()
        .id(slug.clone())
        .track_focus(&focus.clone().tab_stop(active))
        .probe(
            format!("chrome/menu/{slug}"),
            gpui::Role::MenuItem,
            label.clone(),
        )
        .aria_position_in_set(place)
        .aria_size_of_set(len)
        .when_some(chord.clone(), |el, chord| el.aria_keyshortcuts(chord))
        .px_3()
        .py_1p5()
        .gap_6()
        .justify_between()
        .cursor_pointer()
        .hover(|s| s.bg(theme.muted.opacity(0.5)))
        .on_click(cx.listener(move |this, _, window, cx| {
            cx.stop_propagation();
            this.choose(action.boxed_clone(), window, cx);
        }))
        .child(div().text_sm().child(label))
        .children(chord.map(|c| div().text_xs().text_color(theme.muted_foreground).child(c)))
}

/// The window-controls cluster: quiet ghost buttons at the window's
/// top-right — minimize / zoom (per compositor capabilities) and close.
/// `None` when this window draws no chrome (macOS, SSD).
fn window_controls(window: &Window, cx: &App) -> Option<Div> {
    if !is_client_decorated(window) {
        return None;
    }
    let caps = window.window_controls();
    let maximized = window.is_maximized();

    Some(
        h_flex()
            .absolute()
            .top_0()
            .right_0()
            .h(CONTROL_HEIGHT)
            .when(caps.minimize, |el| {
                el.child(control_button(
                    "chrome-minimize",
                    "chrome/controls/minimize",
                    msg::chrome_minimize(cx),
                    IconName::WindowMinimize,
                    cx,
                    |window, _| window.minimize_window(),
                ))
            })
            .when(caps.maximize, |el| {
                el.child(control_button(
                    "chrome-zoom",
                    "chrome/controls/zoom",
                    if maximized {
                        msg::chrome_restore(cx)
                    } else {
                        msg::chrome_maximize(cx)
                    },
                    if maximized {
                        IconName::WindowRestore
                    } else {
                        IconName::WindowMaximize
                    },
                    cx,
                    |window, _| window.zoom_window(),
                ))
            })
            .child(control_button(
                "chrome-close",
                "chrome/controls/close",
                msg::chrome_close(cx),
                IconName::WindowClose,
                cx,
                |window, _| window.remove_window(),
            )),
    )
}

fn control_button(
    id: &'static str,
    probe_name: &'static str,
    label: SharedString,
    icon: IconName,
    cx: &App,
    on_click: fn(&mut Window, &mut App),
) -> Stateful<Div> {
    let theme = cx.theme();
    div()
        .id(id)
        .probe(probe_name, gpui::Role::Button, label)
        .flex()
        .items_center()
        .justify_center()
        .w(CONTROL_WIDTH)
        .h_full()
        .text_color(theme.muted_foreground)
        .hover(|s| s.bg(theme.muted.opacity(0.5)).text_color(theme.foreground))
        // Swallow the press so the drag band beneath never arms a window
        // move (same both-phase blocking as the Library's reveal buttons).
        .on_mouse_down(MouseButton::Left, |_, window, cx| {
            window.prevent_default();
            cx.stop_propagation();
        })
        .on_click(move |_, window, cx| {
            cx.stop_propagation();
            on_click(window, cx);
        })
        .child(Icon::new(icon).small())
}

/// Which resize edge (if any) the position falls on, honoring tiled edges.
/// The straight-edge band spans the whole shadow margin plus
/// [`RESIZE_INNER_REACH`] inside the visible frame (so the cursor flips to a
/// resize arrow *at* the border, where the eye looks for it); corner zones
/// reach 1.5× the shadow size, mirroring zed.
#[cfg(test)]
mod tests {
    use super::*;
    use gpui::{Pixels, ResizeEdge, Size, point, size};

    fn win() -> Size<Pixels> {
        size(px(800.), px(600.))
    }

    fn edge_at(x: f32, y: f32) -> Option<ResizeEdge> {
        resize_edge(point(px(x), px(y)), SHADOW_SIZE, win(), Tiling::default())
    }

    #[test]
    fn band_spans_margin_and_inner_reach() {
        // Whole shadow margin hits…
        assert_eq!(edge_at(400., 2.), Some(ResizeEdge::Top));
        assert_eq!(edge_at(400., 11.), Some(ResizeEdge::Top));
        // …and so do the first few px inside the visible frame edge (12px).
        assert_eq!(edge_at(400., 15.), Some(ResizeEdge::Top));
        assert_eq!(edge_at(400., 585.), Some(ResizeEdge::Bottom));
        assert_eq!(edge_at(15., 300.), Some(ResizeEdge::Left));
        assert_eq!(edge_at(785., 300.), Some(ResizeEdge::Right));
        // Deeper into content is not a resize.
        assert_eq!(edge_at(400., 20.), None);
        assert_eq!(edge_at(400., 300.), None);
    }

    #[test]
    fn corners_take_precedence() {
        assert_eq!(edge_at(10., 10.), Some(ResizeEdge::TopLeft));
        assert_eq!(edge_at(790., 10.), Some(ResizeEdge::TopRight));
        assert_eq!(edge_at(10., 590.), Some(ResizeEdge::BottomLeft));
        assert_eq!(edge_at(790., 590.), Some(ResizeEdge::BottomRight));
    }

    #[test]
    fn tiled_edges_do_not_resize() {
        let tiling = Tiling {
            top: true,
            ..Tiling::default()
        };
        assert_eq!(
            resize_edge(point(px(400.), px(2.)), SHADOW_SIZE, win(), tiling),
            None
        );
        // The other edges keep working.
        assert_eq!(
            resize_edge(point(px(400.), px(585.)), SHADOW_SIZE, win(), tiling),
            Some(ResizeEdge::Bottom)
        );
    }
}
