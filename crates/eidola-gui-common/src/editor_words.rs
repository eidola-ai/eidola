//! The markdown editor's own words, in the reader's language.
//!
//! The editor is a library with no locale, so its host supplies what it shows
//! (an alert's title) and what it tells a screen reader (`accessible`). Both
//! are asked for by every message on every frame, so each locale's are worded
//! once.

use std::cell::RefCell;
use std::collections::HashMap;
use std::rc::Rc;

use gpui::{App, SharedString};
use gpui_markdown_editor::{Accessibility, AccessibilityWords, AlertTitles};

use crate::i18n::{active_locale, msg_in};

#[derive(Clone)]
struct Words {
    spoken: AccessibilityWords,
    titles: AlertTitles,
}

thread_local! {
    static WORDS: RefCell<HashMap<&'static str, Words>> = RefCell::default();
}

fn words(cx: &App) -> Words {
    let locale = active_locale(cx);
    WORDS.with_borrow_mut(|words| {
        words
            .entry(locale)
            .or_insert_with(|| Words {
                spoken: AccessibilityWords {
                    code: msg_in::editor_code(locale),
                    code_in: Rc::new(move |language| {
                        msg_in::editor_code_in(locale, language.to_owned())
                    }),
                    quote: msg_in::editor_quote(locale),
                    table: msg_in::editor_table(locale),
                    image: msg_in::editor_image(locale),
                    footnote: Rc::new(move |number| {
                        msg_in::editor_footnote(locale, number.to_string())
                    }),
                },
                titles: AlertTitles {
                    note: msg_in::editor_alert_note(locale),
                    tip: msg_in::editor_alert_tip(locale),
                    important: msg_in::editor_alert_important(locale),
                    warning: msg_in::editor_alert_warning(locale),
                    caution: msg_in::editor_alert_caution(locale),
                },
            })
            .clone()
    })
}

/// How an editor named `label` is described to assistive technology. For text
/// that has settled: a streaming reply is left undescribed.
pub fn accessibility(label: impl Into<SharedString>, cx: &App) -> Accessibility {
    Accessibility::new(label).words(words(cx).spoken)
}

/// The titles an alert's kind is shown under.
pub fn alert_titles(cx: &App) -> AlertTitles {
    words(cx).titles
}
