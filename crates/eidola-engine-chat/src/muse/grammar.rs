//! What the format puts around the texts of an answer, read back from text.

use std::ops::Range;

use super::{MESSAGE, START};

/// What the model writes before a recipient's name: after another message of its answer,
/// or after the `<|start|>assistant` the prompt ends with.
pub(super) fn lead(first: bool) -> &'static str {
    if first {
        " to="
    } else {
        "<|start|>assistant to="
    }
}

/// Where the control tokens are in `text`, which the model wrote after the last item it
/// finished: a message's header, whole or cut short, and what it wrote of the message.
/// `first` where nothing of the answer is before it, so that the prompt has already
/// opened the message.
///
/// The text comes from a request, and everything outside these ranges is encoded as
/// ordinary text whatever it spells. So this takes no more than an answer's own header: a
/// `<|start|>` that begins `<|start|>assistant to=` as far as the text goes, and the
/// `<|message|>` that ends that header after a name. A text in any other form has none,
/// and is refused by nobody: it is text.
pub fn controls(text: &str, first: bool) -> Vec<Range<usize>> {
    let lead = lead(first);
    let start = (!first && text.starts_with(START)).then_some(0..START.len());
    let Some(rest) = text.strip_prefix(lead) else {
        let begun = start.filter(|_| lead.starts_with(text));
        return begun.into_iter().collect();
    };
    let name = rest.find(ends_a_name).unwrap_or(rest.len());
    let at = lead.len() + name;
    let end = &text[at..];
    if name > 0 && end.starts_with(MESSAGE) {
        let message = at..at + MESSAGE.len();
        start.into_iter().chain(std::iter::once(message)).collect()
    } else if end.is_empty() || (name > 0 && MESSAGE.starts_with(end)) {
        start.into_iter().collect()
    } else {
        Vec::new()
    }
}

/// What no recipient's name holds.
fn ends_a_name(c: char) -> bool {
    c == '<' || c.is_whitespace() || c.is_control()
}

/// The recipient that `written` ends by naming, and where in it its `to=` is: what stands
/// before a `<|message|>`, in a header or wherever else the model wrote one. It is read
/// from bytes, which need be no text: a name with a broken character is nobody's, and what
/// is broken before the name's own word changes nothing.
pub(super) fn recipient(written: &[u8]) -> Option<(usize, &str)> {
    // The text that `written` ends in, and where it is.
    let last = written.utf8_chunks().last()?;
    if !last.invalid().is_empty() {
        return None;
    }
    let text = last.valid();
    let from = written.len() - text.len();
    let text = text.trim_end_matches([' ', '\t']);
    let word = text
        .char_indices()
        .rev()
        .take_while(|(_, c)| !ends_a_name(*c))
        .last()
        .map_or(text.len(), |(at, _)| at);
    let name = text[word..].strip_prefix("to=")?;
    let broken = word == 0 && from > 0;
    (!name.is_empty() && !broken).then_some((from + word, name))
}

/// A call as it is written: its name, and each argument's name and text.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct Invoke<'a> {
    pub(super) name: String,
    pub(super) arguments: Vec<(String, &'a str)>,
}

/// A message's text that holds calls.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct Calls<'a> {
    pub(super) before: &'a str,
    pub(super) calls: Vec<Invoke<'a>>,
    pub(super) after: &'a str,
}

const CALLS: &str = "<atem:function_calls>";
const CALLS_END: &str = "</atem:function_calls>";
const INVOKE: &str = "<atem:invoke name=\"";
const INVOKE_END: &str = "</atem:invoke>";
const PARAMETER: &str = "<atem:parameter name=\"";
const PARAMETER_END: &str = "</atem:parameter>";

/// Reads the calls in `text`: one block of them, its tags written as the prompt's are but
/// for the whitespace between them, and the tags around the block where they are. An
/// argument ends at the first `</atem:parameter>`, and what follows has to be a tag again,
/// so one whose own text holds that tag is no call. `None` where there is none.
///
/// The model sometimes writes the block's opening tag twice. That is read as once where
/// the block is otherwise whole, its closing tag the last of the text.
pub(super) fn calls(text: &str) -> Option<Calls<'_>> {
    let opened = text.find(CALLS);
    let begun = opened.or_else(|| text.find(INVOKE))?;
    let before = &text[..begun];
    let mut rest = &text[begun + opened.map_or(0, |_| CALLS.len())..];
    let again = opened.and_then(|_| rest.trim_start().strip_prefix(CALLS));
    rest = again.unwrap_or(rest);
    let mut calls = Vec::new();
    while let Some(at) = rest.trim_start().strip_prefix(INVOKE) {
        let (name, mut at) = attribute(at)?;
        let mut arguments = Vec::new();
        loop {
            at = at.trim_start();
            if let Some(after) = at.strip_prefix(INVOKE_END) {
                rest = after;
                break;
            }
            let (name, value) = attribute(at.strip_prefix(PARAMETER)?)?;
            let (value, after) = value.split_once(PARAMETER_END)?;
            arguments.push((name, value));
            at = after;
        }
        calls.push(Invoke { name, arguments });
    }
    let closed = opened.and_then(|_| rest.trim_start().strip_prefix(CALLS_END));
    rest = closed.unwrap_or(rest);
    let whole = closed.is_some() && rest.trim().is_empty();
    (!calls.is_empty() && (again.is_none() || whole)).then_some(Calls {
        before,
        calls,
        after: rest,
    })
}

/// An attribute's value and what follows its tag.
fn attribute(text: &str) -> Option<(String, &str)> {
    let end = text.find(['"', '<', '>'])?;
    let after = text[end..].strip_prefix("\">")?;
    Some((unescaped(&text[..end]), after))
}

/// The prompt's quoting of a name, undone.
fn unescaped(name: &str) -> String {
    const ENTITIES: [(&str, char); 5] = [
        ("&amp;", '&'),
        ("&quot;", '"'),
        ("&#39;", '\''),
        ("&lt;", '<'),
        ("&gt;", '>'),
    ];
    let mut out = String::with_capacity(name.len());
    let mut rest = name;
    while let Some(at) = rest.find('&') {
        out.push_str(&rest[..at]);
        rest = &rest[at..];
        let entity = ENTITIES.iter().find(|(text, _)| rest.starts_with(text));
        let (length, c) = entity.map_or((1, '&'), |(text, c)| (text.len(), *c));
        out.push(c);
        rest = &rest[length..];
    }
    out.push_str(rest);
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    fn named(text: &str, first: bool) -> Vec<&str> {
        let found = controls(text, first);
        found.into_iter().map(|range| &text[range]).collect()
    }

    #[test]
    fn only_an_answers_own_header_is_taken() {
        for (text, expected) in [
            ("", &[][..]),
            ("<|start|>", &[START]),
            ("<|start|>assis", &[START]),
            ("<|start|>assistant to=", &[START]),
            ("<|start|>assistant to=se", &[START]),
            ("<|start|>assistant to=self<|mes", &[START]),
            ("<|start|>assistant to=self<|message|>", &[START, MESSAGE]),
            (
                "<|start|>assistant to=a.b<|message|>x<|eom|><|start|>",
                &[START, MESSAGE],
            ),
            ("<|start|>user", &[]),
            ("<|start|>user<|message|>", &[]),
            ("<|start|>assistant<|message|>", &[]),
            ("<|start|>assistant to=<|message|>", &[]),
            ("<|start|>assistant to=a b<|message|>", &[]),
            ("<|start|>assistant to=a<|eot|>", &[]),
            (" to=self<|message|>", &[]),
            ("x<|start|>assistant to=self<|message|>", &[]),
        ] {
            assert_eq!(named(text, false), expected, "{text:?}");
        }
        for (text, expected) in [
            (" to=self", &[][..]),
            (" to=self<|message|>x", &[MESSAGE]),
            ("to=self<|message|>x", &[]),
            ("<|start|>assistant to=self<|message|>", &[]),
        ] {
            assert_eq!(named(text, true), expected, "{text:?}");
        }
    }

    #[test]
    fn a_recipient_is_the_last_word() {
        assert_eq!(recipient(b" to=self"), Some((1, "self")));
        assert_eq!(recipient(b"to=self"), Some((0, "self")));
        assert_eq!(recipient(b"so\nto=a.b \t"), Some((3, "a.b")));
        assert_eq!(recipient("é to=é".as_bytes()), Some((3, "é")));
        for text in ["", "to=", "auto=self", "to=a b", "to=a\n", "self"] {
            assert_eq!(recipient(text.as_bytes()), None, "{text:?}");
        }
        // Broken before the word it is read from, and in it.
        assert_eq!(recipient(b"\xff to=f"), Some((2, "f")));
        assert_eq!(recipient(b"\xe6\x9d to=f"), Some((3, "f")));
        for broken in [
            &b" to=\xff"[..],
            b" to=f\xff",
            b" to=f\xe6",
            b" to=\xfff",
            b"\xffto=f",
            b"to\xff=f",
            b" to=f\xff ",
        ] {
            assert_eq!(recipient(broken), None, "{broken:?}");
        }
    }

    #[test]
    fn calls_are_read_by_their_tags() {
        let one = "<atem:invoke name=\"a&amp;b\">\n<atem:parameter name=\"k\"> v\n</atem:parameter>\n</atem:invoke>";
        let call = Invoke {
            name: "a&b".into(),
            arguments: vec![("k".into(), " v\n")],
        };
        let read = |text: &str| {
            calls(text).map(|c| (c.before.to_string(), c.calls.len(), c.after.to_string()))
        };
        let whole = format!("{CALLS}\n{one}\n{CALLS_END}");
        assert_eq!(calls(&whole).unwrap().calls, [call]);
        for (text, expected) in [
            (format!("a {whole} b"), ("a ", 1, " b")),
            (format!("{CALLS}{one}{one}{CALLS_END}"), ("", 2, "")),
            (one.to_string(), ("", 1, "")),
            (format!("{CALLS}\n{one}"), ("", 1, "")),
            // The opening tag twice.
            (format!("{CALLS}\n{whole}"), ("", 1, "")),
            (
                format!("a {CALLS}{CALLS}{one}{one}{CALLS_END}\n"),
                ("a ", 2, "\n"),
            ),
        ] {
            let (before, calls, after) = expected;
            assert_eq!(
                read(&text),
                Some((before.into(), calls, after.into())),
                "{text}"
            );
        }
        for text in [
            String::new(),
            format!("{CALLS}{CALLS_END}"),
            format!("{CALLS}{CALLS}{CALLS_END}"),
            format!("{CALLS}{CALLS}{whole}"),
            format!("{CALLS}\n{CALLS}\n{one}"),
            format!("{CALLS}\n{whole}\n{CALLS_END}"),
            format!("{CALLS}\n{whole} b"),
            format!("{CALLS}\n{whole}{whole}"),
            whole.replace("</atem:invoke>", ""),
            whole.replace(" v\n", "a</atem:parameter>b"),
            whole.replace("name=\"k\"", "name=\"k\" x"),
            whole.replace("name=\"k\"", "key=\"k\""),
        ] {
            assert_eq!(calls(&text), None, "{text}");
        }
    }

    proptest! {
        /// Whatever is taken is a header of the assistant's, whole or as far as it goes.
        #[test]
        fn nothing_else_is_taken(
            parts in prop::collection::vec(prop::sample::select(&[
                "<|start|>", "<|message|>", "<|eom|>", "<|eot|>", "assistant", "user", " to=",
                "self", "a.b", " ", "<|", "\n", "é",
            ][..]), 0..9),
            first in any::<bool>(),
        ) {
            let text = parts.concat();
            let found = controls(&text, first);
            let lead = lead(first);
            if let Some(last) = found.last() {
                let header = &text[..last.end];
                let whole = header
                    .strip_prefix(lead)
                    .and_then(|rest| rest.strip_suffix(MESSAGE))
                    .is_some_and(|name| !name.is_empty() && !name.contains(ends_a_name));
                prop_assert!(whole || (header == START && !first), "{text:?}");
                let goes_on = lead.starts_with(text.as_str()) || text.starts_with(lead);
                prop_assert!(goes_on, "{text:?}");
            }
            prop_assert!(found.len() <= 2);
        }

        #[test]
        fn an_escaped_name_comes_back(name in "[a&;<>\"'mpltgquo#39 ]{0,12}") {
            prop_assert_eq!(unescaped(&super::super::encoding::attribute(&name)), name);
        }
    }
}
