//! Where a click on a link goes.
//!
//! A host opts in with [`crate::MarkdownEditor::on_link_click`]; without it a
//! link is styled and inert, which is what an editable surface usually wants
//! (a click there places the caret). With it, a plain click on a link's text
//! reports a [`LinkTarget`]: a URL for the host to open, or an offset in this
//! document for the host to scroll to — the editor resolves what it can
//! itself, so a host never re-derives markdown structure:
//!
//! - a `#fragment` link names a heading by the website's slug rule (GitHub's:
//!   lowercase, punctuation dropped, a dash for each space or hyphen, `-2`,
//!   `-3` for repeats, or the heading's own `{#id}`), and resolves to it;
//! - a footnote reference resolves to its note.
//!
//! A `#fragment` naming no heading here reports nothing: there is nowhere to
//! go.

use std::ops::Range;

use crate::syntax::{NodeKind, SyntaxNode};

/// Where a clicked link goes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LinkTarget {
    /// A destination outside this document, as the markdown wrote it. The
    /// host decides what it may open.
    Url(String),
    /// A source offset in this document: a heading a `#fragment` named, or
    /// the note a footnote reference points at.
    Offset(usize),
}

/// A clickable span of the document and where it goes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LinkSpan {
    pub range: Range<usize>,
    pub target: LinkTarget,
}

/// Every clickable span in `tree`, in document order.
pub fn link_spans(source: &str, tree: &[SyntaxNode]) -> Vec<LinkSpan> {
    let headings = heading_ids(source, tree);
    let mut notes: Vec<(usize, usize)> = Vec::new();
    collect_notes(tree, &mut notes);
    let mut out = Vec::new();
    collect_spans(tree, &headings, &notes, &mut out);
    out
}

/// The span under `offset`, if any. A span claims its edges too, so a click
/// on its last character's right half still counts.
pub fn span_at(spans: &[LinkSpan], offset: usize) -> Option<&LinkSpan> {
    spans
        .iter()
        .rev()
        .find(|s| s.range.start <= offset && offset <= s.range.end)
}

fn collect_spans(
    nodes: &[SyntaxNode],
    headings: &[(String, usize)],
    notes: &[(usize, usize)],
    out: &mut Vec<LinkSpan>,
) {
    for node in nodes {
        match &node.kind {
            NodeKind::Link {
                text_range,
                dest_url,
                ..
            } => {
                let target = match dest_url.strip_prefix('#') {
                    Some(fragment) => headings
                        .iter()
                        .find(|(id, _)| id == fragment)
                        .map(|(_, at)| LinkTarget::Offset(*at)),
                    None => Some(LinkTarget::Url(dest_url.clone())),
                };
                if let Some(target) = target {
                    out.push(LinkSpan {
                        range: text_range.clone(),
                        target,
                    });
                }
            }
            NodeKind::FootnoteReference { number } => {
                if let Some((_, at)) = notes.iter().find(|(n, _)| n == number) {
                    out.push(LinkSpan {
                        range: node.range.clone(),
                        target: LinkTarget::Offset(*at),
                    });
                }
            }
            _ => {}
        }
        collect_spans(&node.children, headings, notes, out);
    }
}

fn collect_notes(nodes: &[SyntaxNode], out: &mut Vec<(usize, usize)>) {
    for node in nodes {
        if let NodeKind::FootnoteDefinition { number, .. } = node.kind {
            out.push((number, node.range.start));
        }
        collect_notes(&node.children, out);
    }
}

/// Each heading's id, as the website assigns it, and where it starts.
pub fn heading_ids(source: &str, tree: &[SyntaxNode]) -> Vec<(String, usize)> {
    let mut headings = Vec::new();
    collect_headings(source, tree, &mut headings);
    let mut used: Vec<String> = Vec::new();
    let mut out = Vec::new();
    for (explicit, text, at) in headings {
        let base = explicit.unwrap_or_else(|| slugify(&text));
        let mut id = base.clone();
        let mut n = 1;
        while used.contains(&id) {
            n += 1;
            id = format!("{base}-{n}");
        }
        used.push(id.clone());
        out.push((id, at));
    }
    out
}

/// `(explicit id, plain text, start)` for every heading, in order.
fn collect_headings(
    source: &str,
    nodes: &[SyntaxNode],
    out: &mut Vec<(Option<String>, String, usize)>,
) {
    for node in nodes {
        if let NodeKind::Heading {
            delimiter_ranges, ..
        } = &node.kind
        {
            let explicit = delimiter_ranges.iter().find_map(|r| {
                let block = source.get(r.clone())?.trim();
                let inner = block.strip_prefix('{')?.strip_suffix('}')?;
                inner
                    .split_whitespace()
                    .find_map(|attr| attr.strip_prefix('#'))
                    .map(str::to_string)
            });
            let text = heading_text(&source[node.range.clone()]);
            out.push((explicit, text, node.range.start));
            continue;
        }
        collect_headings(source, &node.children, out);
    }
}

/// A heading's words as the website reads them for its slug: pulldown-cmark's
/// text and code events over the heading's own source, read with the
/// editor's options, so an entity is the character it names (`&amp;` is `&`)
/// and smart punctuation is as printed, exactly as the site's
/// `markdown::plain_text` sees them.
fn heading_text(heading: &str) -> String {
    use pulldown_cmark::{Event, Parser};
    let mut out = String::new();
    for event in Parser::new_ext(heading, crate::parser::options()) {
        match event {
            Event::Text(t) | Event::Code(t) => out.push_str(&t),
            Event::SoftBreak | Event::HardBreak => out.push(' '),
            _ => {}
        }
    }
    out
}

/// The website's slug rule (`crates/eidola-www/src/markdown.rs`), GitHub's:
/// lowercase, punctuation dropped (not dashed), each space or hyphen a dash.
pub fn slugify(text: &str) -> String {
    let mut slug = String::new();
    for c in text.chars() {
        if c.is_alphanumeric() || c == '_' {
            slug.extend(c.to_lowercase());
        } else if c == ' ' || c == '-' {
            slug.push('-');
        }
    }
    slug
}

#[cfg(test)]
mod tests {
    use super::*;

    fn spans(src: &str) -> Vec<LinkSpan> {
        link_spans(src, &crate::parser::parse(src))
    }

    #[test]
    fn a_link_goes_to_its_url() {
        let src = "See [the docs](https://example.com/x) now.";
        let s = spans(src);
        assert_eq!(s.len(), 1);
        assert_eq!(&src[s[0].range.clone()], "the docs");
        assert_eq!(s[0].target, LinkTarget::Url("https://example.com/x".into()));
    }

    #[test]
    fn a_fragment_goes_to_the_heading_the_website_would_name() {
        let src = "# What's pinned\n\n## Again\n\n## Again\n\n## Named {#custom}\n\n\
                   [one](#whats-pinned) [two](#again-2) [three](#custom) [none](#nowhere)";
        let s = spans(src);
        let at = |needle: &str| src.find(needle).unwrap();
        assert_eq!(s[0].target, LinkTarget::Offset(0));
        assert_eq!(s[1].target, LinkTarget::Offset(at("## Again\n\n## Named")));
        assert_eq!(s[2].target, LinkTarget::Offset(at("## Named")));
        assert_eq!(s.len(), 3, "a fragment naming no heading goes nowhere");
    }

    #[test]
    fn an_entity_in_a_heading_slugs_as_the_character_it_names() {
        let src = "# A &amp; B\n\n[jump](#a--b)";
        let s = spans(src);
        assert_eq!(s.len(), 1, "the link names the heading");
        assert_eq!(s[0].target, LinkTarget::Offset(0));
    }

    #[test]
    fn a_footnote_reference_goes_to_its_note() {
        let src = "Claim[^n].\n\n[^n]: The note.";
        let s = spans(src);
        assert_eq!(s.len(), 1);
        assert_eq!(s[0].target, LinkTarget::Offset(src.find("[^n]:").unwrap()));
    }

    #[test]
    fn the_slug_rule_is_the_websites() {
        assert_eq!(
            slugify("Trust root: technical specification"),
            "trust-root-technical-specification"
        );
        assert_eq!(slugify("What\u{2019}s pinned"), "whats-pinned");
        assert_eq!(slugify("URL index — no hashes"), "url-index--no-hashes");
    }
}
