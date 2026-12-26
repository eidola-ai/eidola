//! Visual style for the editor — fonts, sizes, paragraph spacing, and the
//! handful of colors needed for rendering. All colors are pulled from
//! `gpui_component::Theme` so Day / Night switching is automatic.
//!
//! Caller-tunable knobs mirror `gpui_component::TextViewStyle` so the chat
//! transcript renderer and the editor stay in lockstep when configured
//! identically.

use std::sync::Arc;

use gpui::{App, FontWeight, Hsla, Pixels, Rems, SharedString, px, rems};
use gpui_component::Theme;

/// Function: heading level (1..=6) + base font size → final heading size.
pub type HeadingFontSize = Arc<dyn Fn(u8, Pixels) -> Pixels + Send + Sync + 'static>;

/// Function: heading level (1..=6) → font weight. Overrides the default
/// bold-h1/h2, semibold-h3+ ramp when set.
pub type HeadingWeight = Arc<dyn Fn(u8) -> FontWeight + Send + Sync + 'static>;

/// Every color a `MarkdownStyle` derives from the theme, declared once: the
/// name, the field it lives in, and the expression that derives it.
///
/// The list is consumed three times — building a style ([`MarkdownStyle::from_theme`]),
/// re-deriving one each frame ([`MarkdownStyle::refresh_theme_colors`]), and
/// recording that a caller overrode one — so a color cannot be derived in one
/// place and forgotten in another. The hand-maintained refresh list this
/// replaces had drifted twice: the three highlight washes were never refreshed
/// (stale across a live Day/Night flip), and the four colors a caller *can*
/// override were re-derived unconditionally, silently discarding the override.
macro_rules! theme_colors {
    ($($variant:ident => $field:ident, $derive:expr;)+) => {
        #[derive(Debug, Clone, Copy, PartialEq, Eq)]
        enum ThemeColor {
            $($variant,)+
        }

        impl ThemeColor {
            /// Every theme-derived color, in declaration order.
            const ALL: &'static [ThemeColor] = &[$(ThemeColor::$variant,)+];

            /// This color's value under `theme`.
            fn derive(self, theme: &Theme) -> Hsla {
                match self {
                    $(ThemeColor::$variant => ($derive)(theme),)+
                }
            }

            /// The field this color lives in.
            fn slot(self, style: &mut MarkdownStyle) -> &mut Hsla {
                match self {
                    $(ThemeColor::$variant => &mut style.$field,)+
                }
            }
        }

        impl MarkdownStyle {
            $(
                #[doc = concat!("Override `", stringify!($field), "` (see the field).")]
                ///
                /// Recorded as the caller's own decision, so the per-frame
                /// theme refresh leaves it alone. Every registered color gets
                /// one of these, generated from the same list — a color cannot
                /// be theme-refreshed and un-overridable at the same time.
                pub fn $field(self, color: Hsla) -> Self {
                    self.override_color(ThemeColor::$variant, color)
                }
            )+
        }
    };
}

theme_colors! {
    Text => text_color, |theme: &Theme| theme.foreground;
    Delimiter => delimiter_color, |theme: &Theme| theme.muted_foreground;
    Background => background, |theme: &Theme| theme.background;
    Caret => caret_color, |theme: &Theme| theme.caret;
    Selection => selection_color, |theme: &Theme| theme.selection;
    HighlightBase => highlight_color, |theme: &Theme| if theme.mode.is_dark() {
        gpui::hsla(0.115, 0.55, 0.55, 0.18)
    } else {
        gpui::hsla(0.115, 0.85, 0.55, 0.16)
    };
    HighlightOverlay => highlight_overlay_color, |theme: &Theme| if theme.mode.is_dark() {
        gpui::hsla(0.085, 0.42, 0.54, 0.24)
    } else {
        gpui::hsla(0.095, 0.80, 0.60, 0.28)
    };
    HighlightAccent => highlight_accent_color, |theme: &Theme| if theme.mode.is_dark() {
        gpui::hsla(0.080, 0.52, 0.55, 0.40)
    } else {
        gpui::hsla(0.085, 0.92, 0.56, 0.58)
    };
    CodeBlockBackground => code_block_background, |theme: &Theme| theme.muted;
    CodeBlockContentBackground => code_block_content_background,
        |theme: &Theme| shift_lightness(theme.muted, -0.04);
    BlockquoteBorder => blockquote_border_color, |theme: &Theme| theme.border;
    BlockquoteText => blockquote_text_color, |theme: &Theme| theme.muted_foreground;
    InlineCodeBackground => inline_code_background, |theme: &Theme| theme.accent;
    Link => link_color, |theme: &Theme| theme.link;
    ThematicBreak => thematic_break_color, |theme: &Theme| theme.border;
    TableRule => table_rule_color, |theme: &Theme| theme.border;
    EmphasisDot => emphasis_dot_color, |theme: &Theme| {
        let mut c = theme.foreground;
        c.a *= 0.8;
        c
    };
    // A GFM alert's bar and title take its kind's status color, as on
    // the website (`www/static/site.css` `.markdown-alert-*`).
    AlertNote => alert_note_color, |theme: &Theme| theme.info;
    AlertTip => alert_tip_color, |theme: &Theme| theme.success;
    AlertImportant => alert_important_color, |theme: &Theme| theme.accent_foreground;
    AlertWarning => alert_warning_color, |theme: &Theme| theme.warning;
    AlertCaution => alert_caution_color, |theme: &Theme| theme.danger;
}

/// One bit per color in the override mask, so the mask cannot run out of room
/// unnoticed.
const _: () = assert!(ThemeColor::ALL.len() <= 32);

impl ThemeColor {
    const fn bit(self) -> u32 {
        1 << (self as u32)
    }
}

/// The words an alert's title row shows in place of its `[!KIND]` tag:
/// English, as GitHub prints them, unless a localized host sets its own.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AlertTitles {
    pub note: SharedString,
    pub tip: SharedString,
    pub important: SharedString,
    pub warning: SharedString,
    pub caution: SharedString,
}

impl AlertTitles {
    pub fn of(&self, kind: crate::syntax::AlertKind) -> &SharedString {
        use crate::syntax::AlertKind;
        match kind {
            AlertKind::Note => &self.note,
            AlertKind::Tip => &self.tip,
            AlertKind::Important => &self.important,
            AlertKind::Warning => &self.warning,
            AlertKind::Caution => &self.caution,
        }
    }
}

impl Default for AlertTitles {
    fn default() -> Self {
        use crate::syntax::AlertKind;
        Self {
            note: AlertKind::Note.title().into(),
            tip: AlertKind::Tip.title().into(),
            important: AlertKind::Important.title().into(),
            warning: AlertKind::Warning.title().into(),
            caution: AlertKind::Caution.title().into(),
        }
    }
}

#[derive(Clone)]
pub struct MarkdownStyle {
    pub font_family: SharedString,
    pub mono_font_family: SharedString,
    pub font_size: Pixels,
    pub line_height: Rems,
    pub paragraph_gap: Rems,
    /// Extra vertical breathing room added at the boundary between
    /// two blocks whose container chains don't match when either is in
    /// a list (paragraph → list, or moving in / out of a nested list):
    /// it gives back what `list_item_gap_factor` takes from a list's
    /// edge, so a list sits about a paragraph gap from its neighbours.
    /// Split half-and-half between the two adjacent blocks. A quote's
    /// edge gets none: its blocks keep the paragraph rhythm already.
    pub container_boundary_gap: Rems,

    /// Base size for headings. The `heading_font_size` callback (if any)
    /// scales this per level. Default is `font_size`.
    pub heading_base_font_size: Pixels,
    pub heading_font_size: Option<HeadingFontSize>,

    /// Per-level heading weight. When `None`, the default ramp applies
    /// (h1/h2 bold, h3+ semibold — weight carries hierarchy). Set it to
    /// impose a uniform or custom weight (e.g. the prose surface pins every
    /// heading to Medium and lets the size ramp carry hierarchy instead).
    pub heading_weight: Option<HeadingWeight>,

    /// Mono font size used for code blocks. Defaults to the theme's
    /// `mono_font_size`.
    pub mono_font_size: Pixels,
    /// Background of the rounded outer code-block fill. The fence
    /// rows (opening / closing fences) sit on this bg; the content
    /// area gets `code_block_content_background` painted over it as
    /// an inset strip. Defaults to `theme.muted`.
    pub code_block_background: Hsla,
    /// Background of the inner content strip — slightly darker than
    /// `code_block_background` so the code area reads as inset
    /// inside the fence frame. Defaults to a 4% darker shade of
    /// `code_block_background`.
    pub code_block_content_background: Hsla,
    /// Inner padding (top, right, bottom, left equal) inside the code
    /// block fill, before content shaping.
    pub code_block_padding: Pixels,
    /// Vertical breathing room between the fence rows and the content
    /// area inside the code-block content strip. Inserted both above
    /// the first content line and below the last so the code text
    /// doesn't sit flush against the fence rows.
    pub code_block_content_padding_y: Pixels,
    /// Corner radius of the code-block fill. Defaults to the theme's
    /// `radius`.
    pub code_block_radius: Pixels,

    /// Total horizontal indent contributed by one blockquote level —
    /// applied to the leaf content's left edge. Includes both the
    /// border-bar width and the gap between the bar and content.
    /// Nested blockquotes apply this indent cumulatively, one per
    /// level.
    pub blockquote_indent: Pixels,
    /// Vertical gap between blocks that live inside a list item,
    /// expressed as a fraction of `paragraph_gap`. List items should
    /// read as lines within one block — visibly tighter than the
    /// paragraph rhythm — with the full `paragraph_gap` (plus
    /// `container_boundary_gap`) only at the boundary between the
    /// list and its non-list neighbors. 1.0 reproduces the old
    /// "every item is a paragraph" spacing.
    pub list_item_gap_factor: f32,
    /// Horizontal indent contributed by one list-item container —
    /// applied to the leaf content's left edge so each item's content
    /// (marker plus body) sits inset from the surrounding prose. The
    /// marker glyph itself sits at the start of this indent and is
    /// part of the shaped line, so a longer marker (`12.`) and a
    /// shorter one (`-`) currently occupy different fractions of the
    /// indent — visual alignment of the marker column across items is
    /// a future polish item.
    pub list_indent: Pixels,
    /// Width of the per-level left border bar painted at the start of
    /// the indent block. The bar sits at the level's left edge; the
    /// content sits `blockquote_indent` further right.
    pub blockquote_border_width: Pixels,
    /// Horizontal inset for the *outermost* (level 0) border bar so it
    /// doesn't sit flush against the editor's leading edge. Inner
    /// nested bars inherit the same inset by virtue of being painted
    /// at `blockquote_border_inset + level * blockquote_indent`.
    pub blockquote_border_inset: Pixels,
    /// Color of the per-level left border bar. Defaults to the
    /// theme's `border` so the bar reads as chrome rather than
    /// content.
    pub blockquote_border_color: Hsla,
    /// Text inside a plain quote: quieter than the body, as the website
    /// sets a `<blockquote>`. An alert's body keeps `text_color` (an
    /// alert is content, not an aside) unless a plain quote encloses it.
    pub blockquote_text_color: Hsla,

    pub text_color: Hsla,
    pub delimiter_color: Hsla,
    pub background: Hsla,
    pub caret_color: Hsla,
    pub selection_color: Hsla,
    /// Wash painted behind host-supplied highlight ranges on
    /// [`crate::highlight::HighlightLayer::Base`] (see [`crate::highlight`])
    /// — a quiet warm underlay, deliberately fainter than the selection so a
    /// selection over highlighted text still reads. The default is a
    /// low-alpha amber derived from the theme's mode (the same warm family in
    /// day and night); hosts can override per palette.
    pub highlight_color: Hsla,
    /// Wash for [`crate::highlight::HighlightLayer::Overlay`] — the same warm
    /// family, one step stronger, so a range on the layer above the base
    /// reads as a distinct decoration rather than a deeper merge.
    ///
    /// **Night is not day at a lower alpha.** A saturated yellow over a cool
    /// dark ground reads as olive and fights warm-grey body text, which is why
    /// the dark values sit closer to the warm-orange end of the family at a
    /// much lower saturation: the reader should see a mark on the words, not a
    /// block behind them.
    pub highlight_overlay_color: Hsla,
    /// Wash for [`crate::highlight::HighlightLayer::Accent`] — the strongest
    /// of the three, for the one range a host singles out among many. Its gap
    /// from the overlay above is what carries "*this* one of the several", so
    /// it is a real step rather than a nudge.
    pub highlight_accent_color: Hsla,

    /// Font family for *inline* code spans. Defaults to
    /// `mono_font_family`, but is exposed separately because inline
    /// code sits on the same shaped line as body text: gpui's
    /// `TextRun` carries no per-run font size, so an inline span
    /// cannot be sized independently of its line (~0.9× of body is
    /// what good typography wants when the body is a serif). The
    /// achievable lever is the *family* — hosts pairing a low-x-height
    /// body face (e.g. a bookish serif) with a tall mono (Menlo) can
    /// point this at an x-height-compatible mono so inline code reads
    /// at the body's visual size, while fenced blocks (whole lines of
    /// mono, no serif neighbors) keep `mono_font_family`.
    pub inline_code_font_family: SharedString,
    /// Background color of an inline code span. Defaults to the
    /// theme's `accent` — the same chip color `gpui-component`'s
    /// `TextView` paints behind inline code in the chat transcript,
    /// keeping the two surfaces in lockstep.
    pub inline_code_background: Hsla,
    /// Text color for inline link text. Defaults to the theme's
    /// `primary` (the accent color used for actionable text in
    /// `gpui-component`).
    pub link_color: Hsla,
    /// Color used to paint the rule line of a thematic break.
    /// Defaults to the theme's `border` so rules read as chrome
    /// rather than content.
    pub thematic_break_color: Hsla,
    /// Thickness (in px) of the thematic-break rule line.
    pub thematic_break_thickness: Pixels,
    /// Font weight for table header cells. Defaults to `SEMIBOLD`, the
    /// website's `th`: weight carries the header, never size, in the
    /// book idiom of hairline-ruled tables.
    pub table_header_weight: FontWeight,
    /// Color of the table's hairline rules, one under the header row
    /// and one between every two body rows, all at this strength.
    /// Defaults to the theme's `border`, like the thematic break —
    /// table rules are chrome, not content.
    pub table_rule_color: Hsla,
    /// A table's text size as a fraction of `font_size` (the website
    /// sets tables a little smaller than the body). Defaults to 1.
    pub table_font_size_factor: f32,
    /// A table's line height as a multiple of its own font size; `None`
    /// takes `line_height`.
    pub table_line_height: Option<f32>,
    /// Space above and below each row's text, inside the rules.
    pub table_cell_padding_y: Pixels,
    /// Space between two columns' boxes.
    pub table_column_gap: Pixels,
    /// Color of the 着重号 emphasis dots painted under emphasized CJK
    /// characters (see [`crate::cjk`]). The text color at slightly
    /// reduced alpha in both modes: the dots are emphasis, so they read
    /// as part of the text, but they sit in the quiet-UI register — a
    /// mark under the line, never a second voice competing with it.
    pub emphasis_dot_color: Hsla,
    /// Diameter of one emphasis dot, as a fraction of the run's font
    /// size, and how far below the baseline its center sits. Kept in
    /// the descender space so a dot never reaches the row below.
    pub emphasis_dot_size_factor: f32,
    pub emphasis_dot_baseline_offset_factor: f32,

    /// The face of small chrome labels set in the prose — a GFM alert's
    /// title. Defaults to the theme's UI font, which a prose host keeps
    /// when it swaps the body face, so the label reads as chrome.
    pub label_font_family: SharedString,
    /// An alert title's size as a fraction of `font_size` (the website's
    /// 11px label over its 17px body).
    pub alert_title_size_factor: f32,
    /// The gap between an alert's title and its first block.
    pub alert_title_gap: Pixels,
    /// Per-kind alert colors; see [`Self::alert_color`].
    pub alert_note_color: Hsla,
    pub alert_tip_color: Hsla,
    pub alert_important_color: Hsla,
    pub alert_warning_color: Hsla,
    pub alert_caution_color: Hsla,

    /// What an alert's title row says, by kind.
    pub alert_titles: AlertTitles,

    /// Which theme-derived colors the caller set explicitly, one bit per
    /// [`ThemeColor`]. [`MarkdownStyle::refresh_theme_colors`] re-derives the
    /// rest every frame, so an override survives a Day/Night flip and
    /// everything else follows it. Only the builder methods record a bit — a
    /// direct write to a public color field is not an override and *is*
    /// re-derived.
    color_overrides: u32,
}

impl MarkdownStyle {
    /// Build a style anchored to the active `gpui_component::Theme`. Every
    /// color comes from the [`theme_colors!`] registry, so it is the same
    /// derivation [`Self::refresh_theme_colors`] applies each frame.
    pub fn from_theme(cx: &App) -> Self {
        let theme = Theme::global(cx);
        let color = |c: ThemeColor| c.derive(theme);
        Self {
            font_family: theme.font_family.clone(),
            mono_font_family: theme.mono_font_family.clone(),
            font_size: theme.font_size,
            line_height: rems(1.5),
            paragraph_gap: rems(1.0),
            container_boundary_gap: rems(0.5),

            heading_base_font_size: theme.font_size,
            heading_font_size: None,
            heading_weight: None,

            mono_font_size: theme.mono_font_size,
            code_block_background: color(ThemeColor::CodeBlockBackground),
            code_block_content_background: color(ThemeColor::CodeBlockContentBackground),
            code_block_padding: px(12.0),
            code_block_content_padding_y: px(12.0),
            code_block_radius: theme.radius,

            blockquote_indent: px(20.0),
            blockquote_border_width: px(3.0),
            blockquote_border_inset: px(6.0),
            blockquote_border_color: color(ThemeColor::BlockquoteBorder),
            blockquote_text_color: color(ThemeColor::BlockquoteText),

            list_item_gap_factor: 0.35,
            list_indent: px(8.0),

            text_color: color(ThemeColor::Text),
            delimiter_color: color(ThemeColor::Delimiter),
            background: color(ThemeColor::Background),
            caret_color: color(ThemeColor::Caret),
            selection_color: color(ThemeColor::Selection),
            highlight_color: color(ThemeColor::HighlightBase),
            highlight_overlay_color: color(ThemeColor::HighlightOverlay),
            highlight_accent_color: color(ThemeColor::HighlightAccent),

            inline_code_font_family: theme.mono_font_family.clone(),
            inline_code_background: color(ThemeColor::InlineCodeBackground),
            link_color: color(ThemeColor::Link),
            thematic_break_color: color(ThemeColor::ThematicBreak),
            thematic_break_thickness: px(1.0),
            table_header_weight: FontWeight::SEMIBOLD,
            table_rule_color: color(ThemeColor::TableRule),
            table_font_size_factor: 1.0,
            table_line_height: None,
            table_cell_padding_y: px(6.0),
            table_column_gap: px(16.0),
            emphasis_dot_color: color(ThemeColor::EmphasisDot),
            emphasis_dot_size_factor: 0.13,
            emphasis_dot_baseline_offset_factor: 0.17,

            label_font_family: theme.font_family.clone(),
            alert_title_size_factor: 11.0 / 17.0,
            alert_title_gap: px(4.0),
            alert_note_color: color(ThemeColor::AlertNote),
            alert_tip_color: color(ThemeColor::AlertTip),
            alert_important_color: color(ThemeColor::AlertImportant),
            alert_warning_color: color(ThemeColor::AlertWarning),
            alert_caution_color: color(ThemeColor::AlertCaution),
            alert_titles: AlertTitles::default(),

            color_overrides: 0,
        }
    }

    /// Re-derive every theme color the caller has **not** overridden.
    ///
    /// The element calls this each frame, so a style a host built once still
    /// follows a live Day/Night flip; a color the host set through a builder
    /// method is left alone. Registered colors are the [`theme_colors!`] list,
    /// which is also what `from_theme` builds from — there is no second list
    /// to keep in step.
    pub fn refresh_theme_colors(&mut self, cx: &App) {
        let theme = Theme::global(cx);
        for &color in ThemeColor::ALL {
            if self.color_overrides & color.bit() == 0 {
                *color.slot(self) = color.derive(theme);
            }
        }
    }

    /// Record a caller's explicit color, so the per-frame refresh keeps it.
    fn override_color(mut self, color: ThemeColor, value: Hsla) -> Self {
        *color.slot(&mut self) = value;
        self.color_overrides |= color.bit();
        self
    }

    pub fn font_size(mut self, size: Pixels) -> Self {
        self.font_size = size;
        self.heading_base_font_size = size;
        self
    }

    pub fn paragraph_gap(mut self, gap: Rems) -> Self {
        self.paragraph_gap = gap;
        self
    }

    pub fn container_boundary_gap(mut self, gap: Rems) -> Self {
        self.container_boundary_gap = gap;
        self
    }

    pub fn line_height(mut self, height: Rems) -> Self {
        self.line_height = height;
        self
    }

    pub fn heading_base_font_size(mut self, size: Pixels) -> Self {
        self.heading_base_font_size = size;
        self
    }

    pub fn heading_font_size<F>(mut self, f: F) -> Self
    where
        F: Fn(u8, Pixels) -> Pixels + Send + Sync + 'static,
    {
        self.heading_font_size = Some(Arc::new(f));
        self
    }

    pub fn heading_weight<F>(mut self, f: F) -> Self
    where
        F: Fn(u8) -> FontWeight + Send + Sync + 'static,
    {
        self.heading_weight = Some(Arc::new(f));
        self
    }

    pub fn mono_font_size(mut self, size: Pixels) -> Self {
        self.mono_font_size = size;
        self
    }

    pub fn code_block_padding(mut self, pad: Pixels) -> Self {
        self.code_block_padding = pad;
        self
    }

    pub fn code_block_content_padding_y(mut self, pad: Pixels) -> Self {
        self.code_block_content_padding_y = pad;
        self
    }

    pub fn code_block_radius(mut self, radius: Pixels) -> Self {
        self.code_block_radius = radius;
        self
    }

    pub fn blockquote_indent(mut self, indent: Pixels) -> Self {
        self.blockquote_indent = indent;
        self
    }

    pub fn blockquote_border_width(mut self, width: Pixels) -> Self {
        self.blockquote_border_width = width;
        self
    }

    pub fn blockquote_border_inset(mut self, inset: Pixels) -> Self {
        self.blockquote_border_inset = inset;
        self
    }

    pub fn list_indent(mut self, indent: Pixels) -> Self {
        self.list_indent = indent;
        self
    }

    pub fn list_item_gap_factor(mut self, factor: f32) -> Self {
        self.list_item_gap_factor = factor;
        self
    }

    pub fn inline_code_font_family(mut self, family: impl Into<SharedString>) -> Self {
        self.inline_code_font_family = family.into();
        self
    }

    /// The wash color for one highlight layer. Total by construction — every
    /// [`crate::highlight::HighlightLayer`] has a color, so a host that paints
    /// on a layer can never get an unstyled wash.
    pub fn highlight_layer_color(&self, layer: crate::highlight::HighlightLayer) -> Hsla {
        match layer {
            crate::highlight::HighlightLayer::Base => self.highlight_color,
            crate::highlight::HighlightLayer::Overlay => self.highlight_overlay_color,
            crate::highlight::HighlightLayer::Accent => self.highlight_accent_color,
        }
    }

    /// The body text color of a block inside `containers`: quieter
    /// inside a plain quote (at any depth), the body color otherwise.
    pub fn text_color_in(&self, containers: &[crate::render_spec::Container]) -> Hsla {
        let in_plain_quote = containers.iter().any(|c| {
            matches!(
                c,
                crate::render_spec::Container::BlockQuote { alert: None, .. }
            )
        });
        if in_plain_quote {
            self.blockquote_text_color
        } else {
            self.text_color
        }
    }

    /// Give each alert's title row in `blocks` this style's words. A title
    /// showing its source (the caret is on it) keeps it.
    pub(crate) fn title_alerts(&self, blocks: &mut [crate::render_spec::RenderBlock]) {
        for block in blocks {
            if let crate::render_spec::BlockKind::AlertTitle { kind } = block.kind {
                for title in &mut block.substitutions {
                    title.display = self.alert_titles.of(kind).to_string();
                }
            }
        }
    }

    /// The color of an alert of `kind`: its bar and its title.
    pub fn alert_color(&self, kind: crate::syntax::AlertKind) -> Hsla {
        use crate::syntax::AlertKind;
        match kind {
            AlertKind::Note => self.alert_note_color,
            AlertKind::Tip => self.alert_tip_color,
            AlertKind::Important => self.alert_important_color,
            AlertKind::Warning => self.alert_warning_color,
            AlertKind::Caution => self.alert_caution_color,
        }
    }

    /// Every field equal except the two heading functions, which cannot be
    /// compared: they matter only through the size and weight they give
    /// a heading, which a caller comparing two styles for one block
    /// compares itself. Hosts may build those functions afresh each
    /// frame, so comparing them by pointer would call every frame's style
    /// new.
    pub fn eq_ignoring_heading_fns(&self, other: &Self) -> bool {
        let MarkdownStyle {
            font_family,
            mono_font_family,
            font_size,
            line_height,
            paragraph_gap,
            container_boundary_gap,
            heading_base_font_size,
            mono_font_size,
            code_block_background,
            code_block_content_background,
            code_block_padding,
            code_block_content_padding_y,
            code_block_radius,
            blockquote_indent,
            list_item_gap_factor,
            list_indent,
            blockquote_border_width,
            blockquote_border_inset,
            blockquote_border_color,
            blockquote_text_color,
            text_color,
            delimiter_color,
            background,
            caret_color,
            selection_color,
            highlight_color,
            highlight_overlay_color,
            highlight_accent_color,
            inline_code_font_family,
            inline_code_background,
            link_color,
            thematic_break_color,
            thematic_break_thickness,
            table_header_weight,
            table_rule_color,
            table_font_size_factor,
            table_line_height,
            table_cell_padding_y,
            table_column_gap,
            emphasis_dot_color,
            emphasis_dot_size_factor,
            emphasis_dot_baseline_offset_factor,
            label_font_family,
            alert_title_size_factor,
            alert_title_gap,
            alert_note_color,
            alert_tip_color,
            alert_important_color,
            alert_warning_color,
            alert_caution_color,
            alert_titles,
            color_overrides,
            heading_font_size: _,
            heading_weight: _,
        } = self;
        *font_family == other.font_family
            && *mono_font_family == other.mono_font_family
            && *font_size == other.font_size
            && *line_height == other.line_height
            && *paragraph_gap == other.paragraph_gap
            && *container_boundary_gap == other.container_boundary_gap
            && *heading_base_font_size == other.heading_base_font_size
            && *mono_font_size == other.mono_font_size
            && *code_block_background == other.code_block_background
            && *code_block_content_background == other.code_block_content_background
            && *code_block_padding == other.code_block_padding
            && *code_block_content_padding_y == other.code_block_content_padding_y
            && *code_block_radius == other.code_block_radius
            && *blockquote_indent == other.blockquote_indent
            && *list_item_gap_factor == other.list_item_gap_factor
            && *list_indent == other.list_indent
            && *blockquote_border_width == other.blockquote_border_width
            && *blockquote_border_inset == other.blockquote_border_inset
            && *blockquote_border_color == other.blockquote_border_color
            && *blockquote_text_color == other.blockquote_text_color
            && *text_color == other.text_color
            && *delimiter_color == other.delimiter_color
            && *background == other.background
            && *caret_color == other.caret_color
            && *selection_color == other.selection_color
            && *highlight_color == other.highlight_color
            && *highlight_overlay_color == other.highlight_overlay_color
            && *highlight_accent_color == other.highlight_accent_color
            && *inline_code_font_family == other.inline_code_font_family
            && *inline_code_background == other.inline_code_background
            && *link_color == other.link_color
            && *thematic_break_color == other.thematic_break_color
            && *thematic_break_thickness == other.thematic_break_thickness
            && *table_header_weight == other.table_header_weight
            && *table_rule_color == other.table_rule_color
            && *table_font_size_factor == other.table_font_size_factor
            && *table_line_height == other.table_line_height
            && *table_cell_padding_y == other.table_cell_padding_y
            && *table_column_gap == other.table_column_gap
            && *emphasis_dot_color == other.emphasis_dot_color
            && *emphasis_dot_size_factor == other.emphasis_dot_size_factor
            && *emphasis_dot_baseline_offset_factor == other.emphasis_dot_baseline_offset_factor
            && *label_font_family == other.label_font_family
            && *alert_title_size_factor == other.alert_title_size_factor
            && *alert_title_gap == other.alert_title_gap
            && *alert_note_color == other.alert_note_color
            && *alert_tip_color == other.alert_tip_color
            && *alert_important_color == other.alert_important_color
            && *alert_warning_color == other.alert_warning_color
            && *alert_caution_color == other.alert_caution_color
            && *alert_titles == other.alert_titles
            && *color_overrides == other.color_overrides
    }

    /// Final font size for `level` (1..=6). Uses the callback if set,
    /// otherwise a sensible default.
    pub fn size_for_heading(&self, level: u8) -> Pixels {
        let base = self.heading_base_font_size;
        if let Some(f) = &self.heading_font_size {
            return f(level, base);
        }
        let mult: f32 = match level {
            1 => 1.5,
            2 => 1.25,
            3 => 1.125,
            _ => 1.0,
        };
        px(f32::from(base) * mult)
    }

    /// Final font weight for `level` (1..=6). Uses the `heading_weight`
    /// callback if set, otherwise the default ramp (h1/h2 bold, h3+ semibold).
    pub fn weight_for_heading(&self, level: u8) -> FontWeight {
        if let Some(f) = &self.heading_weight {
            return f(level);
        }
        if self.heading_is_bold(level) {
            FontWeight::BOLD
        } else {
            FontWeight::SEMIBOLD
        }
    }

    /// h1 / h2 are bold; h3+ are semibold. Only consulted for the default
    /// weight ramp — a `heading_weight` override supersedes it.
    pub fn heading_is_bold(&self, level: u8) -> bool {
        level <= 2
    }
}

/// Shift the lightness of an HSLA color by `delta` (in the 0..=1
/// space), clamping to the valid range. Negative values darken,
/// positive values lighten. Used to derive the code-block content
/// strip color from the outer fill so a Day/Night theme switch keeps
/// them in proportion automatically.
pub(crate) fn shift_lightness(mut color: Hsla, delta: f32) -> Hsla {
    color.l = (color.l + delta).clamp(0.0, 1.0);
    color
}
