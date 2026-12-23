//! A locale change on the phone reaches everything that words the interface:
//! this app's messages, what it shares with the desktop app, and the component
//! library. One test in its own binary, because the library's locale belongs to
//! the process and a test beside it could move it.

use eidola_mobile::ui::i18n::{self, fmt};
use gpui::TestAppContext;

#[gpui::test]
fn a_locale_change_reaches_every_layer(cx: &mut TestAppContext) {
    cx.update(|cx| {
        for (tag, library, untitled, figure, paste) in [
            (
                "fr",
                "fr",
                "Conversation sans titre",
                "12\u{a0}500",
                "Coller",
            ),
            ("zh-Hant", "zh-TW", "未命名對話", "12,500", "貼上"),
            ("es", "es", "Conversación sin título", "12.500", "Pegar"),
            ("zh-Hans", "zh-CN", "未命名对话", "12,500", "粘贴"),
            ("en", "en", "Untitled conversation", "12,500", "Paste"),
        ] {
            i18n::apply(tag, cx);
            assert_eq!(i18n::active_locale(cx), tag);
            assert_eq!(i18n::msg::library_untitled(cx), untitled);
            assert_eq!(eidola_gui_common::i18n::active_locale(cx), tag);
            assert_eq!(fmt::number(cx, 12_500), figure);
            assert_eq!(&*gpui_component::locale(), library);
            assert_eq!(
                gpui_component::_rust_i18n_try_translate(library, "Input.Paste").as_deref(),
                Some(paste)
            );
        }
    });
}
