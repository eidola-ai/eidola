//! LaTeX math, typeset at build time as the app typesets it.
//!
//! The app's editor (`crates/gpui-markdown-editor/src/math.rs`) parses and
//! lays out `$…$` and `$$…$$` with RaTeX and paints RaTeX's display list
//! itself; this module walks the same display list into inline SVG: glyphs
//! as `<text>` in the KaTeX faces the site publishes (see [`FONT_FILES`]),
//! rules and filled rectangles as `<rect>`, radicals and stretched
//! delimiters as `<path>`. An item in RaTeX's default black is drawn in
//! `currentColor`, so math follows the page's day and night as the app's
//! follows its theme; a colour the source names (`\color{red}`) stays.
//!
//! Sizes are the app's: inline math at the body's 17px, display math at its
//! 14px mono size, set at the left of the column.
//!
//! The SVG resets font style and weight, so a formula inside `*…*` or
//! `**…**` keeps the faces RaTeX chose rather than inheriting the
//! emphasis; each glyph that is bold or italic says so itself.
//!
//! Everything a style attribute would carry is an SVG attribute instead:
//! the page's content security policy refuses inline styles. An inline
//! formula's SVG is as tall as the math above its baseline, its bottom edge
//! on the text baseline, with what hangs below drawn past it
//! (`overflow="visible"`), so math and text share a baseline with no
//! per-formula CSS. A formula that hangs below is set with an empty SVG of
//! that depth under it, in a `.math-inline` column whose baseline is the
//! first's bottom edge, so the line makes room for it.

use std::fmt::Write as _;

use ratex_layout::{LayoutOptions, layout, to_display_list};
use ratex_types::display_item::{DisplayItem, DisplayList};
use ratex_types::math_style::MathStyle;
use ratex_types::path_command::PathCommand;

use crate::render::escape_html;

/// The KaTeX faces RaTeX lays out with, published under
/// `/assets/fonts/katex/` and named by `site.css`'s `@font-face` rules.
pub const FONT_FILES: &[&str] = &[
    "KaTeX_Main-Regular.ttf",
    "KaTeX_Main-Bold.ttf",
    "KaTeX_Main-Italic.ttf",
    "KaTeX_Main-BoldItalic.ttf",
    "KaTeX_Math-Italic.ttf",
    "KaTeX_Math-BoldItalic.ttf",
    "KaTeX_AMS-Regular.ttf",
    "KaTeX_Caligraphic-Regular.ttf",
    "KaTeX_Caligraphic-Bold.ttf",
    "KaTeX_Fraktur-Regular.ttf",
    "KaTeX_Fraktur-Bold.ttf",
    "KaTeX_SansSerif-Regular.ttf",
    "KaTeX_SansSerif-Bold.ttf",
    "KaTeX_SansSerif-Italic.ttf",
    "KaTeX_Script-Regular.ttf",
    "KaTeX_Typewriter-Regular.ttf",
    "KaTeX_Size1-Regular.ttf",
    "KaTeX_Size2-Regular.ttf",
    "KaTeX_Size3-Regular.ttf",
    "KaTeX_Size4-Regular.ttf",
];

/// The bytes of one of [`FONT_FILES`], or of the faces' licence
/// (`OFL.txt`) and notice (`FONT_NOTICE.txt`), from the crate RaTeX ships
/// them in.
pub fn font_bytes(name: &str) -> Option<std::borrow::Cow<'static, [u8]>> {
    ratex_katex_fonts::ttf_bytes(name)
}

/// The body size inline math is set at, and the mono size display math
/// is: the app's prose (`eidola_theme::prose`).
const INLINE_EM_PX: f64 = 17.0;
const DISPLAY_EM_PX: f64 = 14.0;

/// Typeset `latex` as inline (`$…$`) or display (`$$…$$`) math, as SVG.
pub fn render(latex: &str, display: bool) -> Result<String, String> {
    let label = latex.trim();
    let nodes = ratex_parser::parser::parse(latex.trim()).map_err(|e| e.to_string())?;
    let options = LayoutOptions {
        style: if display {
            MathStyle::Display
        } else {
            MathStyle::Text
        },
        ..LayoutOptions::default()
    };
    let list = to_display_list(&layout(&nodes, &options));
    let em = if display { DISPLAY_EM_PX } else { INLINE_EM_PX };
    Ok(svg(&list, em, display, label))
}

/// The formula's SVG, named by its LaTeX for what reads the page aloud.
fn svg(list: &DisplayList, em: f64, display: bool, label: &str) -> String {
    let width = list.width * em;
    let above = list.height * em;
    let height = if display {
        (list.height + list.depth) * em
    } else {
        above
    };
    let mut out = String::new();
    let _ = write!(
        out,
        "<svg class=\"math\" xmlns=\"http://www.w3.org/2000/svg\" width=\"{w}\" height=\"{h}\" \
         viewBox=\"0 0 {w} {h}\" overflow=\"visible\" fill=\"currentColor\" \
         font-style=\"normal\" font-weight=\"normal\" role=\"img\" \
         aria-label=\"{label}\">",
        w = n(width),
        h = n(height),
        label = escape_html(label),
    );
    for item in &list.items {
        match item {
            DisplayItem::GlyphPath {
                x,
                y,
                scale,
                font,
                char_code,
                color,
                ..
            } => {
                let id = ratex_font::FontId::parse(font).unwrap_or(ratex_font::FontId::MainRegular);
                let ch = ratex_font::math_alpha::katex_ttf_glyph_char(id, *char_code);
                let (family, weight, italic) = face(font);
                let _ = write!(
                    out,
                    "<text x=\"{}\" y=\"{}\" font-family=\"{family}\" font-size=\"{}\"{}{}{}>{}</text>",
                    n(x * em),
                    n(y * em),
                    n(scale * em),
                    if weight { " font-weight=\"bold\"" } else { "" },
                    if italic { " font-style=\"italic\"" } else { "" },
                    fill(color),
                    escape_html(&ch.to_string()),
                );
            }
            DisplayItem::Line {
                x,
                y,
                width,
                thickness,
                color,
                ..
            } => {
                let thick = (thickness * em).max(1.0);
                let _ = write!(
                    out,
                    "<rect x=\"{}\" y=\"{}\" width=\"{}\" height=\"{}\"{}/>",
                    n(x * em),
                    n(y * em - thick / 2.0),
                    n(width * em),
                    n(thick),
                    fill(color),
                );
            }
            DisplayItem::Rect {
                x,
                y,
                width,
                height,
                color,
            } => {
                let _ = write!(
                    out,
                    "<rect x=\"{}\" y=\"{}\" width=\"{}\" height=\"{}\"{}/>",
                    n(x * em),
                    n(y * em),
                    n(width * em),
                    n(height * em),
                    fill(color),
                );
            }
            DisplayItem::Path {
                x,
                y,
                commands,
                fill: filled,
                color,
            } => {
                let at = |px: f64, py: f64| format!("{} {}", n((x + px) * em), n((y + py) * em));
                let mut d = String::new();
                for cmd in commands {
                    match *cmd {
                        PathCommand::MoveTo { x, y } => d.push_str(&format!("M{}", at(x, y))),
                        PathCommand::LineTo { x, y } => d.push_str(&format!("L{}", at(x, y))),
                        PathCommand::QuadTo { x1, y1, x, y } => {
                            d.push_str(&format!("Q{} {}", at(x1, y1), at(x, y)))
                        }
                        PathCommand::CubicTo {
                            x1,
                            y1,
                            x2,
                            y2,
                            x,
                            y,
                        } => d.push_str(&format!("C{} {} {}", at(x1, y1), at(x2, y2), at(x, y))),
                        PathCommand::Close => d.push('Z'),
                    }
                }
                if *filled {
                    let _ = write!(out, "<path d=\"{d}\"{}/>", fill(color));
                } else {
                    // A cancel line: stroked, at the app's width
                    // (`gpui_markdown_editor::math::STROKE_EM`).
                    let _ = write!(
                        out,
                        "<path d=\"{d}\" fill=\"none\" stroke=\"{}\" stroke-width=\"{}\"/>",
                        stroke(color),
                        n((STROKE_EM * em).max(1.0)),
                    );
                }
            }
        }
    }
    out.push_str("</svg>");
    let depth = list.depth * em;
    if display || depth <= 0.0 {
        return out;
    }
    // What hangs below the baseline is reserved by an empty SVG as tall
    // under it, in a column whose baseline is the formula's bottom edge:
    // the line grows to hold a deep formula, as the app's row does.
    format!(
        "<span class=\"math-inline\">{out}<svg class=\"math-depth\" \
         xmlns=\"http://www.w3.org/2000/svg\" width=\"0\" height=\"{}\" \
         aria-hidden=\"true\"></svg></span>",
        n(depth)
    )
}

/// A RaTeX face name (`Main-Regular`, `Math-Italic`, …) as the family,
/// weight and slant `site.css` registers it under — the app's own split
/// (`make_gpui_font`).
fn face(font: &str) -> (String, bool, bool) {
    let (root, style) = font.split_once('-').unwrap_or((font, "Regular"));
    let (bold, italic) = match style {
        "Bold" => (true, false),
        "Italic" => (false, true),
        "BoldItalic" => (true, true),
        _ => (false, false),
    };
    (format!("KaTeX_{root}"), bold, italic)
}

/// A fill attribute for an item's colour: none for RaTeX's default black,
/// which takes the SVG's `currentColor`.
fn fill(color: &ratex_types::Color) -> String {
    match rgba(color) {
        Some(rgba) => format!(" fill=\"{rgba}\""),
        None => String::new(),
    }
}

/// A stroke colour for an item: `currentColor` for RaTeX's default black.
fn stroke(color: &ratex_types::Color) -> String {
    rgba(color).unwrap_or_else(|| "currentColor".to_string())
}

/// An item's colour as CSS, or `None` for RaTeX's default black.
fn rgba(color: &ratex_types::Color) -> Option<String> {
    if color.r == 0.0 && color.g == 0.0 && color.b == 0.0 && color.a == 1.0 {
        return None;
    }
    let c = |v: f32| (v.clamp(0.0, 1.0) * 255.0).round() as u8;
    Some(format!(
        "rgba({},{},{},{})",
        c(color.r),
        c(color.g),
        c(color.b),
        n(f64::from(color.a.clamp(0.0, 1.0)))
    ))
}

/// The width of a stroke-only path, in em: the app's
/// (`gpui_markdown_editor::math::STROKE_EM`).
const STROKE_EM: f64 = 0.046;

/// A coordinate, to a hundredth of a pixel, without trailing zeros.
fn n(v: f64) -> String {
    let s = format!("{v:.2}");
    let s = s.trim_end_matches('0').trim_end_matches('.');
    if s == "-0" {
        "0".to_string()
    } else {
        s.to_string()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn inline_math_is_svg_on_the_baseline() {
        let svg = render("x^2", false).unwrap();
        assert!(svg.starts_with("<svg class=\"math\""), "{svg}");
        assert!(svg.contains("overflow=\"visible\""));
        assert!(svg.contains("font-family=\"KaTeX_Math\""), "{svg}");
        assert!(!svg.contains(" style="), "the page refuses inline styles");
    }

    #[test]
    fn a_deep_inline_formula_reserves_its_depth() {
        let svg = render(r"\dfrac{1}{\dfrac{1}{\dfrac{1}{x}}}", false).unwrap();
        assert!(
            svg.starts_with("<span class=\"math-inline\"><svg class=\"math\""),
            "{svg}"
        );
        let depth: f64 = svg
            .split("class=\"math-depth\"")
            .nth(1)
            .and_then(|s| s.split("height=\"").nth(1))
            .and_then(|s| s.split('"').next())
            .and_then(|h| h.parse().ok())
            .expect("a depth spacer");
        assert!(depth > 40.0, "{svg}");
        // Display math is a block of its whole height; no spacer.
        let svg = render(r"\dfrac{1}{x}", true).unwrap();
        assert!(!svg.contains("math-depth"), "{svg}");
    }

    #[test]
    fn a_formula_keeps_its_faces_inside_emphasis() {
        let svg = render(r"\mathrm{d}x", false).unwrap();
        assert!(
            svg.contains("font-style=\"normal\" font-weight=\"normal\""),
            "{svg}"
        );
    }

    #[test]
    fn a_fraction_draws_its_rule() {
        let svg = render(r"\frac{a}{b}", true).unwrap();
        assert!(svg.contains("<rect"), "{svg}");
    }

    #[test]
    fn a_named_colour_stays_and_black_follows_the_page() {
        let svg = render(r"\color{red}{x} y", false).unwrap();
        assert!(svg.contains("fill=\"rgba(255,0,0,1)\""), "{svg}");
    }

    #[test]
    fn a_cancel_line_is_stroked_not_filled() {
        let svg = render(r"\cancel{x}", false).unwrap();
        assert!(
            svg.contains("fill=\"none\" stroke=\"currentColor\" stroke-width=\"1\""),
            "{svg}"
        );
        let svg = render(r"\color{red}{\cancel{x}}", false).unwrap();
        assert!(svg.contains("stroke=\"rgba(255,0,0,1)\""), "{svg}");
    }

    #[test]
    fn broken_latex_is_an_error() {
        assert!(render(r"\frac{a", false).is_err());
    }

    #[test]
    fn every_face_is_shipped() {
        for file in FONT_FILES.iter().chain(&["OFL.txt", "FONT_NOTICE.txt"]) {
            assert!(font_bytes(file).is_some(), "{file}");
        }
    }
}
