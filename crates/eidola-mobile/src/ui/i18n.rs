//! Localization — what only the phone app says, and the locale it says it in.
//!
//! What the two apps both say is in the shared catalogue
//! (`eidola_gui_common::i18n::msg`, imported as `shared`), as are the active
//! locale and how it is chosen. This crate's own `locales/<tag>/*.ftl` go
//! through the same build-time checks into the module below, with one typed
//! accessor per English message — `msg::library_title(cx)`. **Nothing is read
//! at runtime**: the bundle digest is what a reader verifies, and a
//! translation loaded from anywhere else would be an unmeasured input able to
//! rewrite what the app says.
//!
//! **State holds the value, render chooses the words**: a view keeps the typed
//! value (an `AppError`, a count) and formats it here at render, so a locale
//! change repaints in the new language. Probe names never localize; the labels
//! do.

use eidola_gui_common::i18n::Catalog;
use gpui::{App, SharedString};

pub use eidola_gui_common::i18n::{
    Arg, Args, SOURCE_LOCALE, active_locale, fmt, msg as shared, resolve,
};

include!(concat!(env!("OUT_DIR"), "/i18n_generated.rs"));

static CATALOG: Catalog = Catalog::new(LOCALES);

/// Format in a locale named explicitly — the generated `msg_in` accessors.
pub fn format_in(tag: &str, id: &str, args: Option<&Args>) -> SharedString {
    CATALOG.format_in(tag, id, args)
}

/// Format in the active locale — the generated `msg` accessors.
pub fn format(cx: &App, id: &str, args: Option<&Args>) -> SharedString {
    CATALOG.format(cx, id, args)
}

/// Switch the active locale and repaint. The one path a locale changes through.
pub fn apply(tag: &str, cx: &mut App) {
    eidola_gui_common::i18n::apply(tag, cx);
    // What the page's elements say is in this language, whatever the page's
    // own is: a screen reader picks its voice by it.
    #[cfg(target_family = "wasm")]
    crate::web::set_document_language(active_locale(cx));
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_shipped_locale_carries_the_whole_source_locale() {
        for (tag, _) in LOCALES {
            let bundle = eidola_i18n::runtime::bundle_for(LOCALES, tag);
            for id in MESSAGE_IDS {
                assert!(bundle.get_message(id).is_some(), "`{tag}` lacks `{id}`");
            }
        }
    }

    #[test]
    fn the_five_locales_ship_and_are_negotiated() {
        let tags: Vec<&str> = LOCALES.iter().map(|(t, _)| *t).collect();
        assert_eq!(tags, ["en", "es", "fr", "zh-Hans", "zh-Hant"]);
        assert!(eidola_gui_common::i18n::available_locales().eq(tags));
        assert_eq!(resolve(None, &["zh-TW".into()]), "zh-Hant");
        assert_eq!(resolve(None, &["zh-CN".into()]), "zh-Hans");
        assert_eq!(resolve(None, &["fr-CA".into(), "en".into()]), "fr");
        assert_eq!(resolve(Some("es"), &["fr".into()]), "es");
        assert_eq!(resolve(Some("auto"), &["de".into()]), "en");
    }

    /// Every message is translated into every locale, unless its English
    /// comment says with a reason that it reads the same in all of them.
    #[test]
    fn every_message_is_translated_or_marked_as_deliberately_not() {
        assert!(
            MISSING_TRANSLATIONS.is_empty(),
            "these messages render in English in these locales. Translate them, or put \
             `# untranslated: <reason>` in the message's comment in `locales/en/`: {MISSING_TRANSLATIONS:#?}"
        );
    }

    /// Every message formats in every locale with every variable it takes —
    /// a translation that broke a placeable would show raw ids on screen.
    #[test]
    fn every_message_formats_in_every_locale() {
        for (tag, _) in LOCALES {
            let bundle = eidola_i18n::runtime::bundle_for(LOCALES, tag);
            for (id, vars) in MESSAGE_VARS {
                let pattern = bundle.get_message(id).and_then(|m| m.value()).unwrap();
                for args in eidola_i18n::runtime::sample_args(vars) {
                    let mut errors = Vec::new();
                    let text = bundle.format_pattern(pattern, Some(&args), &mut errors);
                    assert!(errors.is_empty(), "`{id}` in `{tag}`: {errors:?}");
                    assert!(
                        !text.contains('{'),
                        "`{id}` in `{tag}` left a placeable: {text}"
                    );
                    assert_eq!(format_in(tag, id, Some(&args)).as_ref(), text);
                }
            }
        }
    }
}
