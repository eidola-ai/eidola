//! Showing text this CLI did not write — model answers and reasoning, backend
//! error bodies, server-supplied names, update-channel messages — on a
//! terminal.
//!
//! A terminal acts on control characters in what it is sent: CSI sequences
//! move the cursor and rewrite what is on screen, OSC sequences set titles and
//! hyperlinks and, where the terminal allows it, write the clipboard (OSC 52).
//! Remote text is data, so on a terminal each control in it is shown as a
//! visible stand-in instead. The replacement is per character with no state:
//! a sequence split across stream chunks is as inert as a whole one, because
//! the ESC (or 8-bit introducer) that would start it never reaches the
//! terminal.
//!
//! Off a terminal the text passes through byte-exact, so scripts and pipes see
//! what the backend sent. Styling the CLI emits itself is written around this
//! text, never through it.

use std::borrow::Cow;
use std::fmt;
use std::io::IsTerminal;

/// `text` with every terminal control made inert:
///
/// - `\n` and `\t` are kept;
/// - `\r` is dropped — a CRLF line end looks the same without it, and a bare
///   one could otherwise return to the start of the line and overwrite it;
/// - other C0 controls and DEL become caret notation (`^[` for ESC, `^G`,
///   `^?`), as `cat -v` shows them;
/// - C1 controls (U+0080–U+009F, which include the 8-bit CSI and OSC
///   introducers) become `<U+009B>`-style code points.
///
/// Everything else, all printable Unicode included, is unchanged.
pub fn inert(text: &str) -> Cow<'_, str> {
    if !text.chars().any(is_control) {
        return Cow::Borrowed(text);
    }
    let mut out = String::with_capacity(text.len() + 8);
    for c in text.chars() {
        match c {
            '\n' | '\t' => out.push(c),
            '\r' => {}
            '\0'..='\x1f' => {
                out.push('^');
                out.push(char::from(c as u8 + 0x40));
            }
            '\x7f' => out.push_str("^?"),
            '\u{80}'..='\u{9f}' => out.push_str(&format!("<U+{:04X}>", c as u32)),
            _ => out.push(c),
        }
    }
    Cow::Owned(out)
}

fn is_control(c: char) -> bool {
    matches!(c, '\0'..='\x08' | '\x0b'..='\x1f' | '\x7f'..='\u{9f}')
}

/// `value` as it should appear on a stream: [`inert`] when `terminal`,
/// otherwise exactly as its `Display` writes it. Width and alignment
/// (`{:<16}`) apply in both cases.
pub struct Shown<T> {
    value: T,
    terminal: bool,
}

impl<T: fmt::Display> fmt::Display for Shown<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.terminal {
            f.pad(&inert(&self.value.to_string()))
        } else {
            self.value.fmt(f)
        }
    }
}

/// Remote text bound for stdout (`println!`).
pub fn out<T: fmt::Display>(value: T) -> Shown<T> {
    Shown {
        value,
        terminal: std::io::stdout().is_terminal(),
    }
}

/// Remote text bound for stderr (`eprintln!`).
pub fn err<T: fmt::Display>(value: T) -> Shown<T> {
    Shown {
        value,
        terminal: std::io::stderr().is_terminal(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn csi_and_osc_become_visible_and_inert() {
        assert_eq!(inert("\x1b[2J\x1b[31mred"), "^[[2J^[[31mred");
        // OSC 52 clipboard write, BEL- and ST-terminated.
        assert_eq!(inert("\x1b]52;c;cHduZWQ=\x07"), "^[]52;c;cHduZWQ=^G");
        assert_eq!(inert("\x1b]52;c;eA==\x1b\\"), "^[]52;c;eA==^[\\");
        // 8-bit CSI and OSC.
        assert_eq!(
            inert("\u{9b}31m\u{9d}0;t\u{9c}"),
            "<U+009B>31m<U+009D>0;t<U+009C>"
        );
    }

    #[test]
    fn every_control_is_replaced() {
        let all: String = (0u32..=0x9f).filter_map(char::from_u32).collect();
        let shown = inert(&all);
        assert!(
            !shown
                .chars()
                .any(|c| c.is_control() && c != '\n' && c != '\t'),
            "{shown:?}"
        );
        assert!(shown.contains("^@") && shown.contains("^?") && shown.contains("<U+0080>"));
    }

    #[test]
    fn text_newlines_tabs_and_unicode_are_kept() {
        let text = "naïve café — 日本語 🦀\n\tindented\u{a0}nbsp";
        assert!(matches!(inert(text), Cow::Borrowed(t) if t == text));
        assert_eq!(inert("one\r\ntwo\rthree"), "one\ntwothree");
    }

    #[test]
    fn shown_is_exact_off_a_terminal_and_padded_on_one() {
        let raw = "\x1b[1mbold";
        let off = Shown {
            value: raw,
            terminal: false,
        };
        assert_eq!(off.to_string(), raw);
        let on = Shown {
            value: "\x07",
            terminal: true,
        };
        assert_eq!(format!("[{on:<4}]"), "[^G  ]");
    }
}
