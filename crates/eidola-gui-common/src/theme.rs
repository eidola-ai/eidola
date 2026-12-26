//! View-facing typography shared by desktop and mobile hosts.
use gpui::{App, SharedString};
/// Snapshot the focus ring's two colors out of the palette that was just
/// installed, so `probe_inner` — which has no `App` to ask — can build the
/// ring. Called from the two paths that ever change the theme. The ring is the
/// palette's own accent (`ring`: a muted blue-grey by day, the brand's warm
/// orange by night) at the day/night alpha; the spacer is the paper it sits on.
pub fn snapshot_ring_colors(cx: &App) {
    let theme = gpui_component::Theme::global(cx);
    let alpha = if theme.is_dark() {
        crate::focus::RING_ALPHA_NIGHT
    } else {
        crate::focus::RING_ALPHA_DAY
    };
    crate::focus::set_ring_colors(crate::focus::RingColors {
        ring: gpui::Hsla {
            a: alpha,
            ..theme.ring
        },
        paper: theme.background,
    });
}

/// The current base type-scale factor from the theme global (`1.0` when the
/// theme hasn't been installed yet, e.g. a bare test `App`). Read by the prose
/// surface ([`crate::space_view::prose_style`]) — the one place the type ramp
/// is spelled in absolute pixels rather than `rems()`, so it doesn't ride the
/// scaled `rem_size` automatically and must multiply the factor itself.
pub fn font_scale(cx: &App) -> f32 {
    cx.try_global::<FontScale>()
        .map_or(eidola_app_core::config::FONT_SCALE_DEFAULT, |s| s.0)
}

struct FontScale(f32);
impl gpui::Global for FontScale {}

/// Hosts publish their typography scale whenever they apply a palette.
pub fn set_font_scale(scale: f32, cx: &mut App) {
    cx.set_global(FontScale(scale));
}

/// Vertical padding for a single-line gpui-component `Input`, in rems so it
/// follows the type scale. The widget's default (8px a side inside a 2rem
/// frame) leaves less room than its 1.25rem line at our font sizes, and the
/// line is centered and clipped to that room, which cuts off descenders. A
/// quarter rem a side keeps the frame height and gives the line its full
/// height. Applied at every `Input` site.
pub const INPUT_PY: gpui::Rems = gpui::Rems(0.25);

/// The ground of a failure card that floats over the page: the paper with a
/// breath of the danger colour in it, opaque so that no text shows through.
/// Its words are `foreground`; the danger colour itself is too dim on it at
/// night.
pub fn danger_ground(theme: &gpui_component::Theme) -> gpui::Hsla {
    theme.background.blend(theme.danger.opacity(0.1))
}

/// The label of a default-size (Medium) gpui-component `Button`, at the 1rem
/// the app's buttons are designed at. The component sets a Medium button's
/// content to 0.875rem, which a `text_base()` on the button cannot reach, so
/// the label goes in as its own child instead of through `Button::label`.
pub fn button_label(label: impl Into<SharedString>) -> impl gpui::IntoElement {
    use gpui::{ParentElement as _, Styled as _};
    gpui::div()
        .min_w_0()
        .whitespace_nowrap()
        .text_ellipsis()
        .text_base()
        .child(label.into())
}

struct ProseMonospace(SharedString);
impl gpui::Global for ProseMonospace {}
/// Web hosts supply an embedded code face; native hosts keep desktop typography.
pub fn set_prose_monospace(family: SharedString, cx: &mut App) {
    cx.set_global(ProseMonospace(family));
}
pub fn prose_monospace(cx: &App) -> Option<SharedString> {
    cx.try_global::<ProseMonospace>().map(|f| f.0.clone())
}

/// Web's embedded Newsreader face has no disclosure triangles. Use the
/// bundled chevrons there; native hosts keep their existing text and metrics.
pub fn disclosure(expanded: bool) -> gpui::AnyElement {
    use gpui::IntoElement as _;
    #[cfg(target_arch = "wasm32")]
    {
        use gpui::Styled as _;
        gpui_component::Icon::new(if expanded {
            gpui_component::IconName::ChevronDown
        } else {
            gpui_component::IconName::ChevronRight
        })
        .size(gpui::px(12.))
        .into_any_element()
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        (if expanded { "▾" } else { "▸" }).into_any_element()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use eidola_theme::{LightCharacter, circadian_day, circadian_night};
    use gpui_component::Theme;

    fn contrast(a: gpui::Hsla, b: gpui::Hsla) -> f32 {
        let luminance = |color: gpui::Hsla| {
            let c = color.to_rgb();
            let linear = |v: f32| {
                if v <= 0.04045 {
                    v / 12.92
                } else {
                    ((v + 0.055) / 1.055).powf(2.4)
                }
            };
            0.2126 * linear(c.r) + 0.7152 * linear(c.g) + 0.0722 * linear(c.b)
        };
        let (a, b) = (luminance(a), luminance(b));
        (a.max(b) + 0.05) / (a.min(b) + 0.05)
    }

    /// The cards, strips and panels that float over a conversation.
    #[gpui::test]
    fn floating_surfaces_are_opaque_and_legible_in_every_palette(cx: &mut gpui::TestAppContext) {
        cx.update(|cx| {
            gpui_component::init(cx);
            for character in [
                LightCharacter::Cool,
                LightCharacter::Neutral,
                LightCharacter::Warm,
            ] {
                for config in [circadian_day(character, 1.), circadian_night(character, 1.)] {
                    let name = config.name.clone();
                    Theme::global_mut(cx).apply_config(&std::rc::Rc::new(config));
                    let theme = Theme::global(cx);
                    for (ground, words) in [
                        (danger_ground(theme), theme.foreground),
                        (danger_ground(theme), theme.muted_foreground),
                        (theme.muted, theme.muted_foreground),
                        (theme.background, theme.muted_foreground),
                        (theme.popover, theme.muted_foreground),
                        (theme.popover, theme.foreground),
                    ] {
                        assert_eq!(ground.a, 1., "{name}");
                        let contrast = contrast(ground, words);
                        assert!(contrast >= 4.5, "{name}: {contrast} on {ground:?}");
                    }
                }
            }
        });
    }
}
