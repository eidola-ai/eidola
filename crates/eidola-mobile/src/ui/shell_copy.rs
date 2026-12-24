//! What a failed call to the shell says to the reader: a sentence chosen by
//! the kind of failure, in their language, with the shell's own words (which
//! are English, for whoever looks into it) quoted after it — as
//! `eidola_gui_common::error_copy` words the core's errors.

use gpui::{App, SharedString};

use super::i18n::msg;
use crate::protocol::{CONTRACT, Code, ShellError};

/// The failure, in whole sentences.
pub fn text(error: &ShellError, cx: &App) -> SharedString {
    match error {
        ShellError::Refused { code, message, .. } => {
            let kind = match code {
                Code::UnknownMethod => "unknown",
                Code::NotFound => "not-found",
                Code::Io => "io",
                Code::BadRequest
                | Code::InvalidState
                | Code::ConnectFailed
                | Code::Closed
                | Code::Other(_) => "other",
            };
            let detail = if message.is_empty() {
                code.as_str()
            } else {
                message
            };
            quoting(msg::shell_refused(cx, kind), detail, cx)
        }
        ShellError::Bridge { message, .. } => quoting(msg::shell_unreachable(cx), message, cx),
        ShellError::Malformed { detail, .. } => quoting(msg::shell_unreadable(cx), detail, cx),
        ShellError::Contract { contract, .. } => {
            msg::shell_contract(cx, contract.to_string(), CONTRACT.to_string())
        }
    }
}

/// `sentence`, with what another program reported quoted after it.
pub fn quoting(sentence: SharedString, detail: &str, cx: &App) -> SharedString {
    if detail.trim().is_empty() {
        return sentence;
    }
    eidola_gui_common::i18n::msg::error_with_detail(cx, sentence.to_string(), detail.to_owned())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ui::i18n;

    #[gpui::test]
    fn a_shell_failure_is_worded_and_its_cause_quoted(cx: &mut gpui::TestAppContext) {
        cx.update(|cx| {
            let refused = |code, message: &str| ShellError::Refused {
                method: "bundle.state",
                code,
                message: message.into(),
            };
            i18n::apply("fr", cx);
            assert_eq!(
                text(&refused(Code::Io, "disk full"), cx),
                "Le shell n’a pas pu lire ou écrire ses fichiers. Détails\u{a0}: «\u{a0}disk full\u{a0}»"
            );
            // No words of its own: its code stands for them.
            assert_eq!(
                text(&refused(Code::Other("new_code".into()), ""), cx),
                "Le shell a refusé la demande. Détails\u{a0}: «\u{a0}new_code\u{a0}»"
            );
            i18n::apply("zh-Hant", cx);
            let old = ShellError::Contract {
                contract: 1,
                missing: vec!["shell.openExternal".into()],
            };
            let words = text(&old, cx);
            assert!(words.contains('1') && words.contains(&CONTRACT.to_string()));
            assert!(!words.contains("contract"), "{words}");
        });
    }
}
