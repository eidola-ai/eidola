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

use std::collections::{HashMap, HashSet};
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

/// Every clickable span in `tree`, in document order. The headings' ids
/// are worked out only when a `#fragment` link needs one.
pub fn link_spans(source: &str, tree: &[SyntaxNode]) -> Vec<LinkSpan> {
    spans_and_headings(source, tree).0
}

fn spans_and_headings(source: &str, tree: &[SyntaxNode]) -> (Vec<LinkSpan>, Headings) {
    let mut headings = Headings::Unread;
    let mut notes: Vec<(usize, usize)> = Vec::new();
    collect_notes(tree, &mut notes);
    let mut out = Vec::new();
    collect_spans(source, tree, &mut headings, &notes, &mut out);
    (out, headings)
}

/// The document's heading ids, read on first use.
enum Headings {
    Unread,
    Read(HashMap<String, usize>),
}

impl Headings {
    fn offset_of(&mut self, source: &str, id: &str) -> Option<usize> {
        if let Headings::Unread = self {
            let mut by_id = HashMap::new();
            for (id, at) in heading_ids(source) {
                by_id.entry(id).or_insert(at);
            }
            *self = Headings::Read(by_id);
        }
        match self {
            Headings::Read(by_id) => by_id.get(id).copied(),
            Headings::Unread => None,
        }
    }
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
    source: &str,
    nodes: &[SyntaxNode],
    headings: &mut Headings,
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
                        .offset_of(source, &decode_fragment(fragment))
                        .map(LinkTarget::Offset),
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
        collect_spans(source, &node.children, headings, notes, out);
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

/// Each heading's id, as the website assigns it, and where it starts: the
/// first of `base`, `base-2`, `base-3`, … no earlier heading took.
///
/// The suffix search for a base resumes where its last one stopped (ids
/// are only ever added, so every suffix below it is still taken), which
/// keeps a run of identical headings linear rather than quadratic.
pub fn heading_ids(source: &str) -> Vec<(String, usize)> {
    let bases = headings(source)
        .into_iter()
        .map(|(explicit, text, at)| (explicit.unwrap_or_else(|| slugify(&text)), at));
    unique_ids(bases, &mut 0)
}

/// [`heading_ids`]' suffix rule over `(base, start)` pairs, counting each
/// id it tries in `probes`.
fn unique_ids(
    bases: impl IntoIterator<Item = (String, usize)>,
    probes: &mut usize,
) -> Vec<(String, usize)> {
    let mut used: HashSet<String> = HashSet::new();
    let mut last_suffix: HashMap<String, usize> = HashMap::new();
    let mut out = Vec::new();
    for (base, at) in bases {
        let mut n = last_suffix.get(&base).copied().unwrap_or(1);
        let mut id = if n == 1 {
            base.clone()
        } else {
            format!("{base}-{n}")
        };
        *probes += 1;
        while used.contains(&id) {
            n += 1;
            id = format!("{base}-{n}");
            *probes += 1;
        }
        last_suffix.insert(base, n);
        used.insert(id.clone());
        out.push((id, at));
    }
    out
}

/// `(explicit id, plain text, start)` for every heading, in order, read
/// as the website reads them for its slugs: pulldown-cmark over the whole
/// document with the editor's options, so an entity is the character it
/// names (`&amp;` is `&`), a reference link its text (its definition can be
/// anywhere), smart punctuation as printed, and `{#id}` the heading's own
/// id: text, code and raw HTML as text, as the site's `markdown::plain_text`
/// takes them after its `raw_html_as_text`.
fn headings(source: &str) -> Vec<(Option<String>, String, usize)> {
    use pulldown_cmark::{Event, Parser, Tag, TagEnd};
    let mut out = Vec::new();
    let mut open: Option<(Option<String>, String, usize)> = None;
    // The body only, as `parser::parse` reads it: a heading-shaped line in
    // the frontmatter is metadata, not a place to go.
    let body = crate::parser::body_start(source);
    for (event, range) in
        Parser::new_ext(&source[body..], crate::parser::options()).into_offset_iter()
    {
        match event {
            Event::Start(Tag::Heading { id, .. }) => {
                open = Some((
                    id.map(|id| id.to_string()),
                    String::new(),
                    body + range.start,
                ));
            }
            Event::End(TagEnd::Heading(_)) => out.extend(open.take()),
            Event::Text(t) | Event::Code(t) => {
                if let Some((_, text, _)) = open.as_mut() {
                    text.push_str(&t);
                }
            }
            // Raw HTML is text on the site too (`raw_html_as_text`), and
            // its comments are dropped.
            Event::InlineHtml(html) if !html.starts_with("<!--") => {
                if let Some((_, text, _)) = open.as_mut() {
                    text.push_str(&html);
                }
            }
            Event::SoftBreak | Event::HardBreak => {
                if let Some((_, text, _)) = open.as_mut() {
                    text.push(' ');
                }
            }
            _ => {}
        }
    }
    out
}

/// A `#fragment` as the heading id it names: percent-decoded, as a browser
/// decodes one before matching it (`#%E4%B8%AD` names the heading `中`).
fn decode_fragment(fragment: &str) -> String {
    let bytes = fragment.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        let hex = |b: u8| (b as char).to_digit(16);
        if bytes[i] == b'%'
            && let (Some(hi), Some(lo)) = (
                bytes.get(i + 1).and_then(|&b| hex(b)),
                bytes.get(i + 2).and_then(|&b| hex(b)),
            )
        {
            out.push((hi * 16 + lo) as u8);
            i += 3;
        } else {
            out.push(bytes[i]);
            i += 1;
        }
    }
    String::from_utf8(out).unwrap_or_else(|_| fragment.to_string())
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
    fn a_reference_link_in_a_heading_slugs_as_its_text() {
        let src = "# [Title][r]\n\n[jump](#title)\n\n[r]: https://example.com\n";
        let s = spans(src);
        assert!(
            s.iter().any(|s| s.target == LinkTarget::Offset(0)),
            "the fragment names the heading: {s:?}"
        );
    }

    #[test]
    fn inline_html_in_a_heading_is_part_of_its_id() {
        let src = "# A <kbd>B</kbd><!-- c -->\n\n[jump](#a-kbdbkbd)";
        assert_eq!(spans(src)[0].target, LinkTarget::Offset(0));
    }

    #[test]
    fn a_heading_in_the_frontmatter_is_not_a_place_to_go() {
        let src = "+++\n# Title\ntitle = \"Page\"\n+++\n\n# Title\n\n[jump](#title)";
        assert_eq!(
            spans(src)[0].target,
            LinkTarget::Offset(src.find("\n# Title\n\n").unwrap() + 1)
        );
    }

    #[test]
    fn an_encoded_fragment_names_the_heading_it_encodes() {
        let src = "# 中文\n\n[jump](#%E4%B8%AD%E6%96%87)";
        assert_eq!(spans(src)[0].target, LinkTarget::Offset(0));
    }

    #[test]
    fn a_footnote_reference_goes_to_its_note() {
        let src = "Claim[^n].\n\n[^n]: The note.";
        let s = spans(src);
        assert_eq!(s.len(), 1);
        assert_eq!(s[0].target, LinkTarget::Offset(src.find("[^n]:").unwrap()));
    }

    /// The suffix rule, stated plainly: the first of `base`, `base-2`, …
    /// no earlier heading took.
    fn reference_ids(bases: &[&str]) -> Vec<String> {
        let mut used: Vec<String> = Vec::new();
        for base in bases {
            let mut id = base.to_string();
            let mut n = 1;
            while used.contains(&id) {
                n += 1;
                id = format!("{base}-{n}");
            }
            used.push(id);
        }
        used
    }

    fn ids(bases: &[&str]) -> (Vec<String>, usize) {
        let mut probes = 0;
        let ids = unique_ids(bases.iter().map(|b| (b.to_string(), 0)), &mut probes);
        (ids.into_iter().map(|(id, _)| id).collect(), probes)
    }

    #[test]
    fn repeated_and_explicit_ids_take_the_first_free_suffix() {
        let cases: &[&[&str]] = &[
            &["a", "a", "a"],
            &["a-2", "a", "a", "a"],
            &["a", "a", "a-2", "a-2", "a"],
            &["a", "a-3", "a", "a", "a", "a-3"],
            &["x", "x-2-2", "x-2", "x", "x-2", "x-2"],
        ];
        for bases in cases {
            assert_eq!(ids(bases).0, reference_ids(bases), "{bases:?}");
        }
    }

    #[test]
    fn identical_headings_take_linear_work() {
        for n in [1_000usize, 4_000] {
            let bases = vec!["same"; n];
            let (got, probes) = ids(&bases);
            assert_eq!(got.last().unwrap(), &format!("same-{n}"));
            assert!(probes <= 2 * n, "{n} headings tried {probes} ids");
        }
        // Explicit ids squatting on the suffixes are each stepped over once.
        let squatters: Vec<String> = (2..1_000).map(|n| format!("a-{n}")).collect();
        let mut bases: Vec<&str> = squatters.iter().map(String::as_str).collect();
        bases.extend(std::iter::repeat_n("a", 3_000));
        let (got, probes) = ids(&bases);
        assert_eq!(got.last().unwrap(), "a-3998");
        assert!(probes <= 2 * bases.len(), "tried {probes} ids");
    }

    #[test]
    fn spans_without_a_fragment_link_never_read_the_headings() {
        let src = "# a\n\n# a\n\n[out](https://example.com) and a note[^n].\n\n[^n]: n";
        let (spans, headings) = spans_and_headings(src, &crate::parser::parse(src));
        assert_eq!(spans.len(), 2);
        assert!(matches!(headings, Headings::Unread));
        let src = "# a\n\n[in](#a)";
        let (_, headings) = spans_and_headings(src, &crate::parser::parse(src));
        assert!(matches!(headings, Headings::Read(_)));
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
