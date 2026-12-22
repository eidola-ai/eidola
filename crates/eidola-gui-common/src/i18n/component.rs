//! gpui-component's own words, in the active locale.
//!
//! The component library writes a few strings itself: the menu a text field
//! opens on a right click or a long press, and nothing else in the widgets the
//! apps use. It keeps them in a `rust-i18n` table that has no Spanish or
//! French, and follows a process-wide locale of its own. So [`follow`] points
//! that locale at ours, and [`Words`] is layered over the library's table to
//! answer those strings from Fluent (`locales/*/component.ftl`), where they are
//! held to the same rules as every other message.
//!
//! A widget added later that brings words of its own needs its keys in
//! [`WORDS`]; until then it reads as the library's table has it, which is
//! English for a Spanish or French reader.

use std::borrow::Cow;
use std::sync::Once;

use gpui::SharedString;

use super::{SOURCE_LOCALE, ZH_HANS, ZH_HANT, msg_in};

type Accessor = fn(&str) -> SharedString;

/// The library's keys the apps show, and the message that words each.
// not localized: the library's own keys
const WORDS: &[(&str, Accessor)] = &[
    ("Input.Cut", msg_in::component_input_cut),
    ("Input.Copy", msg_in::component_input_copy),
    ("Input.Paste", msg_in::component_input_paste),
    ("Input.Select All", msg_in::component_input_select_all),
    ("Input.No Guesses Found", msg_in::component_input_no_guesses),
    (
        "Input.Learn Spelling",
        msg_in::component_input_learn_spelling,
    ),
];

/// The library's tag for one of our locales. It names Chinese by region, and
/// what [`WORDS`] does not cover is looked up under that name.
fn library_tag(tag: &'static str) -> &'static str {
    match tag {
        ZH_HANS => "zh-CN",
        ZH_HANT => "zh-TW",
        other => other,
    }
}

/// Our locale for one of the library's tags.
fn our_tag(library_tag: &str) -> Option<&'static str> {
    super::available_locales().find(|tag| self::library_tag(tag) == library_tag)
}

/// Point the library at `tag`. The locale is the process's, not the `App`'s.
pub(super) fn follow(tag: &'static str) {
    static LAYERED: Once = Once::new();
    LAYERED.call_once(|| {
        // What `rust_i18n::extend!` expands to, with a backend of ours in place
        // of a table of YAML files.
        gpui_component::_rust_i18n_extend(&Words, NAMESPACE);
    });
    gpui_component::set_locale(library_tag(tag));
}

/// The prefix the library's keys arrive under.
const NAMESPACE: &str = "gpui_component";

/// [`WORDS`], as the library asks for them.
struct Words;

impl rust_i18n::Backend for Words {
    fn available_locales(&self) -> Vec<Cow<'_, str>> {
        super::available_locales()
            .map(|tag| Cow::Borrowed(library_tag(tag)))
            .collect()
    }

    fn translate(&self, locale: &str, key: &str) -> Option<Cow<'_, str>> {
        let key = key.strip_prefix(NAMESPACE)?.strip_prefix('.')?;
        let (_, word) = WORDS.iter().find(|(known, _)| *known == key)?;
        Some(Cow::Owned(word(our_tag(locale)?).to_string()))
    }

    fn messages_for_locale(&self, locale: &str) -> Option<Vec<(Cow<'_, str>, Cow<'_, str>)>> {
        let tag = our_tag(locale)?;
        Some(
            WORDS
                .iter()
                .map(|(key, word)| {
                    (
                        Cow::Owned(format!("{NAMESPACE}.{key}")),
                        Cow::Owned(word(tag).to_string()),
                    )
                })
                .collect(),
        )
    }
}

#[cfg(test)]
mod tests {
    use rust_i18n::Backend as _;

    use super::*;

    /// The library's own lookup, with the locale named so that tests running
    /// beside this one cannot move it.
    fn says(tag: &'static str, key: &str) -> Option<String> {
        gpui_component::_rust_i18n_try_translate(library_tag(tag), key).map(Cow::into_owned)
    }

    #[test]
    fn the_librarys_menu_speaks_every_shipped_locale() {
        follow(SOURCE_LOCALE);
        for (tag, expected) in [
            ("en", "Select All"),
            ("es", "Seleccionar todo"),
            ("fr", "Tout sélectionner"),
            ("zh-Hans", "全选"),
            ("zh-Hant", "全選"),
        ] {
            assert_eq!(says(tag, "Input.Select All").as_deref(), Some(expected));
            for (key, word) in WORDS {
                assert_eq!(says(tag, key).as_deref(), Some(word(tag).as_ref()));
            }
        }
        // What we do not word is still the library's.
        assert_eq!(says("zh-Hant", "Dialog.cancel").as_deref(), Some("取消"));
        assert_eq!(says("fr", "Dialog.cancel").as_deref(), Some("Cancel"));
    }

    /// A key the library no longer has would leave its string to the library.
    /// Its own Chinese and English tables name every key we word.
    #[test]
    fn every_key_is_one_the_library_asks_for() {
        follow(SOURCE_LOCALE);
        let library = gpui_component::_rust_i18n_backend();
        for (key, _) in WORDS {
            for locale in ["en", "zh-CN", "zh-TW"] {
                assert!(library.translate(locale, key).is_some(), "{locale}: {key}");
            }
        }
    }
}
