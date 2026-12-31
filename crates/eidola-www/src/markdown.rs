//! Markdown rendering: pulldown-cmark with heading anchors and repo-aware
//! link rewriting.
//!
//! Docs pages are rendered straight from the repo's `docs/` tree, so their
//! relative links need translation: a `.md` link that resolves inside
//! `docs/` becomes a site route (`client.md` -> `/docs/client/`); anything
//! else that resolves inside the repo becomes a GitHub blob URL (the site
//! doesn't host source files). A relative image is the exception: the site
//! publishes the file itself (see [`MEDIA_ROUTE`]). Absolute URLs,
//! fragments, and site-absolute paths pass through untouched.
//!
//! The same resolution serves the markdown copies the site publishes beside
//! each doc: [`rewrite_source`] changes only link destinations and leaves
//! every other byte of the source as written.

use std::ops::Range;

use pulldown_cmark::{
    Alignment, CodeBlockKind, CowStr, Event, HeadingLevel, LinkType, Options, Parser, Tag, TagEnd,
    html,
};

use crate::content::{Heading, docs_route};
use crate::diagram;
use crate::render::escape_html;

const GITHUB_BLOB_BASE: &str = "https://github.com/eidola-ai/eidola/blob/main";

/// Rendered page body plus metadata extracted along the way.
pub struct Rendered {
    pub html: String,
    /// Text of the first `# h1`, used as the page title fallback.
    pub first_heading: Option<String>,
    /// Plain text of the first paragraph, for blog-index snippets.
    pub first_paragraph: Option<String>,
    /// h1/h2/h3 headings in document order, for the in-page table of
    /// contents (the h1 gives the rail a scroll-to-top entry).
    pub headings: Vec<Heading>,
    /// Repo-relative paths of the images the page shows from the repo,
    /// which the build publishes under [`MEDIA_ROUTE`].
    pub images: Vec<String>,
}

/// Where the site publishes an image a page shows from the repo: its
/// repo-relative path under this route. The site serves it itself — the
/// page's content security policy admits images from the site alone, and
/// a GitHub blob URL is a web page, not an image.
pub const MEDIA_ROUTE: &str = "/media/";

/// Where a link destination points, resolved against the file it is
/// written in.
#[derive(Debug, PartialEq, Eq)]
pub enum Target {
    /// A fragment, a site-absolute path, an absolute URL or `mailto:`:
    /// meaningful as written.
    AsWritten,
    /// A doc the site serves: its path relative to `docs/`, and the
    /// fragment (`#…`, or empty).
    Doc { rel: String, fragment: String },
    /// Anything else in the repository: its repo-relative path, and the
    /// fragment.
    Repo { path: String, fragment: String },
}

/// Resolve one link destination. `source_dir` is the repo-relative
/// directory of the file it appears in (e.g. `docs` or
/// `docs/contributing`; empty for site-authored pages, whose links should
/// already be site-absolute or external).
pub fn resolve(dest: &str, source_dir: &str) -> Target {
    if dest.starts_with('#')
        || dest.starts_with('/')
        || dest.contains("://")
        || dest.starts_with("mailto:")
    {
        return Target::AsWritten;
    }
    let (path, fragment) = match dest.split_once('#') {
        Some((p, f)) => (p, format!("#{f}")),
        None => (dest, String::new()),
    };
    let repo_path = join_path(source_dir, path);
    if repo_path.ends_with(".md")
        && let Some(rel) = repo_path.strip_prefix("docs/")
        && !rel.starts_with("contributing/")
    {
        return Target::Doc {
            rel: rel.to_string(),
            fragment,
        };
    }
    Target::Repo {
        path: repo_path,
        fragment,
    }
}

/// `path` as written in a file of the directory `dir`, from the repository's
/// root: `.` and `..` resolved, escapes left alone.
fn join_path(dir: &str, path: &str) -> String {
    let mut parts: Vec<&str> = Vec::new();
    for seg in dir.split('/').chain(path.split('/')) {
        match seg {
            "" | "." => {}
            ".." => {
                parts.pop();
            }
            _ => parts.push(seg),
        }
    }
    parts.join("/")
}

/// The GitHub page for a repository file the site does not host.
pub fn github_blob(path: &str, fragment: &str) -> String {
    format!("{GITHUB_BLOB_BASE}/{path}{fragment}")
}

/// Rewrite one link destination for the rendered page: a doc becomes its
/// route, any other repository file its GitHub page.
fn rewrite_link(dest: &str, source_dir: &str) -> String {
    match resolve(dest, source_dir) {
        Target::AsWritten => dest.to_string(),
        Target::Doc { rel, fragment } => format!("{}{}", docs_route(&rel), fragment),
        Target::Repo { path, fragment } => github_blob(&path, &fragment),
    }
}

/// The parser options every reading of a source shares, so the markdown
/// copy finds the same links the rendered page drew.
fn options() -> Options {
    let mut options = Options::empty();
    options.insert(Options::ENABLE_TABLES);
    options.insert(Options::ENABLE_FOOTNOTES);
    options.insert(Options::ENABLE_STRIKETHROUGH);
    options.insert(Options::ENABLE_SMART_PUNCTUATION);
    options.insert(Options::ENABLE_HEADING_ATTRIBUTES);
    options.insert(Options::ENABLE_GFM);
    options.insert(Options::ENABLE_TASKLISTS);
    options.insert(Options::ENABLE_MATH);
    options
}

/// What a destination [`rewrite_source`] hands its callback belongs to.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Dest {
    /// A link: inline, a reference definition no image uses, or a
    /// `mermaid` `click`.
    Link,
    /// An inline image, or a reference definition an image uses, which
    /// the site publishes itself (see [`image_path`]).
    Image,
}

/// Rewrite the link destinations of a markdown source and leave every other
/// byte as written. `rewrite` gets each destination and what it belongs to,
/// and returns its replacement, or `None` to keep it. It sees inline links
/// and images, reference definitions, and the targets of a `mermaid` block's
/// `click` statements, which the rendered page also treats as links. A
/// destination whose bytes cannot be found in the source (one written with
/// escapes) is an error rather than a link left behind.
pub fn rewrite_source(
    src: &str,
    rewrite: &dyn Fn(&str, Dest) -> Option<String>,
) -> Result<String, String> {
    let parser = Parser::new_ext(src, options());
    let mut edits: Vec<(Range<usize>, String)> = Vec::new();
    // The destination's bytes, searched for in `span` after `after`.
    let locate = |span: Range<usize>, after: &str, dest: &str| -> Result<Range<usize>, String> {
        let text = &src[span.clone()];
        let from = match after {
            "](" => text.rfind(after),
            _ => text.find(after),
        }
        .map(|i| i + after.len());
        let at = from
            .and_then(|from| text[from..].find(dest).map(|i| span.start + from + i))
            .ok_or_else(|| format!("cannot find the link destination `{dest}` in `{text}`"))?;
        Ok(at..at + dest.len())
    };

    // A definition an image uses is the image's destination: the site
    // publishes the file, and a link sharing the definition then reaches
    // the file too, which is no worse than its GitHub page.
    let image_defs: Vec<Range<usize>> = {
        let mut images = Parser::new_ext(src, options());
        let labels: Vec<String> = images
            .by_ref()
            .filter_map(|event| match event {
                Event::Start(Tag::Image {
                    link_type: LinkType::Reference | LinkType::Collapsed | LinkType::Shortcut,
                    id,
                    ..
                }) => Some(id.to_string()),
                _ => None,
            })
            .collect();
        labels
            .iter()
            .filter_map(|label| images.reference_definitions().get(label))
            .map(|def| def.span.clone())
            .collect()
    };
    for (_, def) in parser.reference_definitions().iter() {
        let kind = if image_defs.contains(&def.span) {
            Dest::Image
        } else {
            Dest::Link
        };
        if let Some(new) = rewrite(&def.dest, kind) {
            edits.push((locate(def.span.clone(), "]:", &def.dest)?, new));
        }
    }
    for (event, range) in parser.into_offset_iter() {
        match event {
            Event::Start(Tag::Link {
                link_type: LinkType::Inline,
                dest_url,
                ..
            }) => {
                if let Some(new) = rewrite(&dest_url, Dest::Link) {
                    edits.push((locate(range, "](", &dest_url)?, new));
                }
            }
            Event::Start(Tag::Image {
                link_type: LinkType::Inline,
                dest_url,
                ..
            }) => {
                if let Some(new) = rewrite(&dest_url, Dest::Image) {
                    edits.push((locate(range, "](", &dest_url)?, new));
                }
            }
            Event::Start(Tag::CodeBlock(CodeBlockKind::Fenced(lang)))
                if lang.as_ref() == "mermaid" =>
            {
                let mut start = range.start;
                for line in src[range].split_inclusive('\n') {
                    let target = line
                        .trim_start()
                        .strip_prefix("click ")
                        .and_then(|rest| rest.split('"').nth(1));
                    if let Some(target) = target
                        && let Some(new) = rewrite(target, Dest::Link)
                    {
                        edits.push((locate(start..start + line.len(), "\"", target)?, new));
                    }
                    start += line.len();
                }
            }
            _ => {}
        }
    }

    edits.sort_by_key(|(range, _)| range.start);
    let mut out = String::with_capacity(src.len());
    let mut at = 0;
    for (range, new) in edits {
        out.push_str(&src[at..range.start]);
        out.push_str(&new);
        at = range.end;
    }
    out.push_str(&src[at..]);
    Ok(out)
}

/// The repo path of the image a relative destination names, resolved
/// against the page's directory and percent-decoded (`my%20figure.png` is
/// the file `my figure.png`): the file the site publishes under
/// [`MEDIA_ROUTE`], at [`image_url`]. `None` for anything else, which
/// passes through.
pub fn image_path(dest: &str, source_dir: &str) -> Option<String> {
    if dest.starts_with('/') || dest.contains("://") || dest.starts_with("data:") {
        return None;
    }
    let path = dest.split(['#', '?']).next().unwrap_or("");
    Some(percent_decode(&join_path(source_dir, path)))
}

/// The site URL of the image a destination names, from the repo path
/// [`image_path`] gave for it: the path's [`media_url`], and the query and
/// fragment the destination was written with (an SVG's
/// `#svgView(viewBox(...))` names the part of it to show).
pub fn image_url(dest: &str, path: &str) -> String {
    let tail = dest.find(['?', '#']).map_or("", |at| &dest[at..]);
    format!("{}{tail}", media_url(path))
}

/// The site URL of a published image, from its repo path: [`MEDIA_ROUTE`]
/// and the path, each byte outside a URL path's plain characters
/// percent-encoded.
fn media_url(path: &str) -> String {
    let mut out = String::from(MEDIA_ROUTE);
    for b in path.bytes() {
        if b.is_ascii_alphanumeric() || b"/-._~".contains(&b) {
            out.push(b as char);
        } else {
            out.push_str(&format!("%{b:02X}"));
        }
    }
    out
}

/// `%XX` escapes decoded; a malformed escape, or bytes that decode to no
/// UTF-8, leave the text as written.
fn percent_decode(text: &str) -> String {
    let bytes = text.as_bytes();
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
    String::from_utf8(out).unwrap_or_else(|_| text.to_string())
}

/// Slugify heading text into an anchor id, matching GitHub's convention —
/// the docs' authored fragment links (e.g. `gaps.md#first-install-downgrade`,
/// `#whats-pinned`) were written against GitHub's rendering: lowercase,
/// punctuation dropped (not dashed), each space/hyphen becomes a dash.
fn slugify(text: &str) -> String {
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

/// Raw HTML is text, as the app shows it (it renders no HTML): a block of
/// it is a paragraph of its source, an inline tag its own characters, and
/// only comments go unshown — a block of nothing but comments goes
/// entirely. This runs first, on pulldown-cmark's own events, so the HTML
/// the generator writes itself afterwards is untouched.
fn raw_html_as_text(events: &mut Vec<Event>) {
    let is_comment = |html: &str| html.trim_start().starts_with("<!--");
    let mut i = 0;
    while i < events.len() {
        if matches!(events[i], Event::Start(Tag::HtmlBlock)) {
            let end = events[i..]
                .iter()
                .position(|e| matches!(e, Event::End(TagEnd::HtmlBlock)))
                .map(|off| i + off)
                .unwrap_or(events.len() - 1);
            let text: String = events[i + 1..end]
                .iter()
                .filter_map(|e| match e {
                    Event::Html(t) | Event::Text(t) => Some(t.as_ref()),
                    _ => None,
                })
                .collect();
            let shown = strip_comments(&text);
            // Line by line, as the app shapes the block's source lines.
            let replacement: Vec<Event> = if shown.trim().is_empty() {
                Vec::new()
            } else {
                let mut events = vec![Event::Start(Tag::Paragraph)];
                for (n, line) in shown.trim_end().lines().enumerate() {
                    if n > 0 {
                        events.push(Event::HardBreak);
                    }
                    events.push(Event::Text(CowStr::from(line.to_string())));
                }
                events.push(Event::End(TagEnd::Paragraph));
                events
            };
            let n = replacement.len();
            events.splice(i..=end, replacement);
            i += n;
            continue;
        }
        match &events[i] {
            Event::InlineHtml(html) if is_comment(html) => {
                events.remove(i);
                continue;
            }
            Event::InlineHtml(html) | Event::Html(html) => {
                events[i] = Event::Text(html.clone());
            }
            _ => {}
        }
        i += 1;
    }
}

/// `text` without its `<!-- … -->` comments (an unclosed one runs to the
/// end, as HTML reads it).
fn strip_comments(text: &str) -> String {
    let mut out = String::new();
    let mut rest = text;
    while let Some(open) = rest.find("<!--") {
        out.push_str(&rest[..open]);
        match rest[open + 4..].find("-->") {
            Some(close) => rest = &rest[open + 4 + close + 3..],
            None => return out,
        }
    }
    out.push_str(rest);
    out
}

/// Give each ordered list the digit count of its widest number, as a
/// `digits-N` class `site.css` indents the list by, as the app does: the
/// app reserves room for the widest marker in the list, so `9.` and `10.`
/// items share one text edge. A class rather than a `style` attribute,
/// which the page's content security policy refuses. One digit is the
/// stylesheet's default, so it carries no class.
fn ordered_list_widths(events: &[Event]) -> Vec<(usize, Event<'static>)> {
    let mut out = Vec::new();
    for i in 0..events.len() {
        let Event::Start(Tag::List(Some(start))) = events[i] else {
            continue;
        };
        let mut depth = 0usize;
        let mut items = 0u64;
        for ev in &events[i + 1..] {
            match ev {
                Event::Start(Tag::List(_)) => depth += 1,
                Event::End(TagEnd::List(_)) if depth == 0 => break,
                Event::End(TagEnd::List(_)) => depth -= 1,
                Event::Start(Tag::Item) if depth == 0 => items += 1,
                _ => {}
            }
        }
        let widest = start + items.saturating_sub(1);
        let digits = widest.to_string().len();
        if digits == 1 {
            continue;
        }
        let start_attr = if start == 1 {
            String::new()
        } else {
            format!(" start=\"{start}\"")
        };
        out.push((
            i,
            Event::Html(CowStr::from(format!(
                "<ol{start_attr} class=\"digits-{digits}\">\n"
            ))),
        ));
    }
    out
}

/// Mark task items as the app draws them: the checkbox is the item's
/// marker (`☐ ` / `☑ ` where a bullet would be), and a list holding any
/// task is indented for the `- [ ] ` its source spells, as the app indents
/// it. Classes `site.css` styles; the checkbox itself stays, hidden from
/// sight, for what reads the page aloud.
fn task_lists(events: &[Event]) -> Vec<(usize, Event<'static>)> {
    let mut out = Vec::new();
    // A tight item's marker follows its start; a loose item's (items a
    // blank line apart) opens the item's paragraph.
    let task_of = |events: &[Event], item: usize| match (events.get(item + 1), events.get(item + 2))
    {
        (Some(Event::TaskListMarker(done)), _) => Some(*done),
        (Some(Event::Start(Tag::Paragraph)), Some(Event::TaskListMarker(done))) => Some(*done),
        _ => None,
    };
    for i in 0..events.len() {
        if matches!(events[i], Event::Start(Tag::Item))
            && let Some(done) = task_of(events, i)
        {
            let class = if done { "task done" } else { "task" };
            out.push((
                i,
                Event::Html(CowStr::from(format!("<li class=\"{class}\">"))),
            ));
        }
        if !matches!(events[i], Event::Start(Tag::List(None))) {
            continue;
        }
        let mut depth = 0usize;
        let mut has_task = false;
        for (j, ev) in events.iter().enumerate().skip(i + 1) {
            match ev {
                Event::Start(Tag::List(_)) => depth += 1,
                Event::End(TagEnd::List(_)) if depth == 0 => break,
                Event::End(TagEnd::List(_)) => depth -= 1,
                Event::Start(Tag::Item) if depth == 0 => {
                    has_task |= task_of(events, j).is_some();
                }
                _ => {}
            }
        }
        if has_task {
            out.push((i, Event::Html(CowStr::from("<ul class=\"tasks\">\n"))));
        }
    }
    out
}

/// Annotate lists for `site.css` ([`ordered_list_widths`], [`task_lists`]),
/// each read from the events as parsed and applied together: a pass that
/// replaced a list's opening as it went would hide that list's structure
/// from the next (a nested ordered list's opening, replaced, left its
/// closing unpaired and cut short the scan for a task beside it).
fn mark_lists(events: &mut [Event]) {
    let marks: Vec<_> = ordered_list_widths(events)
        .into_iter()
        .chain(task_lists(events))
        .collect();
    for (i, mark) in marks {
        events[i] = mark;
    }
}

/// Set emphasized CJK as the app does: upright with a 着重号 dot under each
/// character, since slanted Han reads as an artifact, while Latin text in
/// the same emphasis stays italic. Each CJK run of an emphasized text
/// event is wrapped in a `.cjk-em` span `site.css` styles, split by the
/// app's own rule (`cjk::cjk_segments`).
fn mark_cjk_emphasis(events: &mut Vec<Event>) {
    // Adjacent text first, as the app shapes it: pulldown-cmark ends a
    // text event at an entity, which would part a mark from the character
    // it rides (`ㄓㄨ&#x2CB;`, a tone mark; `葛&#xE0100;`, a variation
    // selector) and leave it outside the upright span.
    events.dedup_by(|next, prev| match (prev, next) {
        (Event::Text(a), Event::Text(b)) => {
            *a = CowStr::from(format!("{a}{b}"));
            true
        }
        _ => false,
    });
    let mut depth = 0usize;
    let mut i = 0;
    while i < events.len() {
        match &events[i] {
            Event::Start(Tag::Emphasis) => depth += 1,
            Event::End(TagEnd::Emphasis) => depth = depth.saturating_sub(1),
            Event::Text(text) if depth > 0 => {
                let segments = crate::cjk::cjk_segments(text);
                if !segments.is_empty() {
                    let text = text.to_string();
                    let mut pieces: Vec<Event> = Vec::new();
                    let mut at = 0;
                    for seg in segments {
                        if seg.start > at {
                            pieces.push(Event::Text(CowStr::from(text[at..seg.start].to_string())));
                        }
                        pieces.push(Event::Html(CowStr::from("<span class=\"cjk-em\">")));
                        pieces.push(Event::Text(CowStr::from(text[seg.clone()].to_string())));
                        pieces.push(Event::Html(CowStr::from("</span>")));
                        at = seg.end;
                    }
                    if at < text.len() {
                        pieces.push(Event::Text(CowStr::from(text[at..].to_string())));
                    }
                    let n = pieces.len();
                    events.splice(i..=i, pieces);
                    i += n;
                    continue;
                }
            }
            _ => {}
        }
        i += 1;
    }
}

/// Typeset `$…$` and `$$…$$` as the app does (see [`crate::math`]). A
/// paragraph holding one display formula and nothing else is that formula
/// as a block, as the app promotes it. LaTeX that does not typeset shows
/// as its source, the delimiters muted, as the app falls back.
fn typeset_math(events: &mut Vec<Event>) {
    let formula = |latex: &str, display: bool| match crate::math::render(latex, display) {
        Ok(svg) => svg,
        Err(_) => {
            let delim = if display { "$$" } else { "$" };
            format!(
                "<code class=\"math-source\"><span class=\"math-delim\">{delim}</span>{}\
                 <span class=\"math-delim\">{delim}</span></code>",
                escape_html(latex)
            )
        }
    };
    let mut i = 0;
    while i < events.len() {
        // A paragraph of nothing but display formulas — one, or several
        // `$$` blocks with no blank line between, which the app reads as
        // blocks of their own: each formula becomes a block.
        if matches!(events[i], Event::Start(Tag::Paragraph))
            && let Some(len) = events[i + 1..]
                .iter()
                .position(|e| matches!(e, Event::End(TagEnd::Paragraph)))
            && events[i + 1..i + 1 + len]
                .iter()
                .any(|e| matches!(e, Event::DisplayMath(_)))
            && events[i + 1..i + 1 + len].iter().all(|e| {
                matches!(
                    e,
                    Event::DisplayMath(_) | Event::SoftBreak | Event::HardBreak
                )
            })
        {
            let blocks: Vec<Event> = events[i + 1..i + 1 + len]
                .iter()
                .filter_map(|e| match e {
                    Event::DisplayMath(latex) => Some(Event::Html(CowStr::from(format!(
                        "<div class=\"math-display\">{}</div>\n",
                        formula(latex, true)
                    )))),
                    _ => None,
                })
                .collect();
            let n = blocks.len();
            events.splice(i..i + len + 2, blocks);
            i += n;
            continue;
        }
        let html = match &events[i] {
            Event::InlineMath(latex) => Some(formula(latex, false)),
            Event::DisplayMath(latex) => Some(formula(latex, true)),
            _ => None,
        };
        if let Some(html) = html {
            events[i] = Event::InlineHtml(CowStr::from(html));
        }
        i += 1;
    }
}

/// Draw footnotes as the app does: a reference is its note's number in
/// superscript digits, a link to the note; a note opens with its number
/// where the `[^label]:` was. Numbers follow first appearance, a reference
/// or a note — pulldown-cmark's order, and the app's. A note's id is its
/// number (`fn-1`), which no two notes share; a slug of the label is not,
/// since `[^a.b]` and `[^ab]` slug alike.
fn number_footnotes(events: &mut Vec<Event>) {
    // A label as pulldown-cmark matches it: case aside, whitespace runs
    // one space (`[^A]` is the note `[^a]:`), as the editor keys it.
    let mut labels: Vec<String> = Vec::new();
    let mut number = |label: &str| {
        let key = label
            .split_whitespace()
            .collect::<Vec<_>>()
            .join(" ")
            .to_lowercase();
        match labels.iter().position(|l| *l == key) {
            Some(i) => i + 1,
            None => {
                labels.push(key);
                labels.len()
            }
        }
    };
    let mut pending_label: Option<String> = None;
    let mut i = 0;
    while i < events.len() {
        match &events[i] {
            Event::FootnoteReference(label) => {
                let n = number(label);
                let html = format!(
                    "<a class=\"footnote-ref\" href=\"#fn-{n}\">{}</a>",
                    superscript(n)
                );
                events[i] = Event::InlineHtml(CowStr::from(html));
            }
            Event::Start(Tag::FootnoteDefinition(label)) => {
                let n = number(label);
                events[i] = Event::Html(CowStr::from(format!(
                    "<div class=\"footnote-definition\" id=\"fn-{n}\">"
                )));
                pending_label = Some(format!("{} ", superscript(n)));
            }
            Event::Start(Tag::Paragraph) if pending_label.is_some() => {
                let label = pending_label.take().unwrap_or_default();
                events.insert(i + 1, Event::InlineHtml(CowStr::from(label)));
                i += 1;
            }
            Event::End(TagEnd::FootnoteDefinition) => {
                if let Some(label) = pending_label.take() {
                    events.insert(i, Event::Html(CowStr::from(format!("<p>{label}</p>"))));
                    i += 1;
                }
                events[i] = Event::Html(CowStr::from("</div>\n"));
            }
            _ => {}
        }
        i += 1;
    }
}

/// The app's superscript digits for a footnote's number
/// (`gpui_markdown_editor::render::superscript`).
fn superscript(number: usize) -> String {
    number
        .to_string()
        .chars()
        .map(|d| match d {
            '0' => '⁰',
            '1' => '¹',
            '2' => '²',
            '3' => '³',
            '4' => '⁴',
            '5' => '⁵',
            '6' => '⁶',
            '7' => '⁷',
            '8' => '⁸',
            _ => '⁹',
        })
        .collect()
}

/// Write each code block as the app draws one: a label row naming the
/// language (the whole info string, as the editor shows it), the code,
/// and an empty closing row. `site.css` styles `.code-block`.
fn frame_code_blocks(events: &mut Vec<Event>) {
    let mut i = 0;
    while i < events.len() {
        let info = match &events[i] {
            Event::Start(Tag::CodeBlock(CodeBlockKind::Fenced(info))) => info.to_string(),
            Event::Start(Tag::CodeBlock(CodeBlockKind::Indented)) => String::new(),
            _ => {
                i += 1;
                continue;
            }
        };
        let end = events[i..]
            .iter()
            .position(|e| matches!(e, Event::End(TagEnd::CodeBlock)))
            .map(|off| i + off)
            .unwrap_or(events.len() - 1);
        let code: String = events[i + 1..end]
            .iter()
            .filter_map(|e| match e {
                Event::Text(t) => Some(t.as_ref()),
                _ => None,
            })
            .collect();
        let lang = info.split_whitespace().next().unwrap_or("");
        let class = if lang.is_empty() {
            String::new()
        } else {
            format!(" class=\"language-{}\"", escape_html(lang))
        };
        let html = format!(
            "<div class=\"code-block\"><div class=\"code-label\">{}</div>\
             <pre><code{class}>{}</code></pre><div class=\"code-label\"></div></div>\n",
            escape_html(info.trim()),
            escape_html(&code),
        );
        events.splice(i..=end, [Event::Html(CowStr::from(html))]);
        i += 1;
    }
}

/// Give each cell of an aligned column a class `site.css` styles.
/// pulldown-cmark writes the alignment as a `style` attribute, which the
/// page's content security policy refuses.
fn align_cells_by_class(events: &mut [Event]) {
    let mut columns: Vec<Alignment> = Vec::new();
    let mut tag = "td";
    let mut column = 0;
    for event in events {
        match event {
            Event::Start(Tag::Table(alignments)) => columns = alignments.clone(),
            Event::Start(Tag::TableHead) => (tag, column) = ("th", 0),
            Event::Start(Tag::TableRow) => (tag, column) = ("td", 0),
            Event::Start(Tag::TableCell) => {
                let class = match columns.get(column) {
                    Some(Alignment::Left) => Some("align-left"),
                    Some(Alignment::Center) => Some("align-center"),
                    Some(Alignment::Right) => Some("align-right"),
                    Some(Alignment::None) | None => None,
                };
                if let Some(class) = class {
                    *event = Event::Html(CowStr::from(format!("<{tag} class=\"{class}\">")));
                }
                column += 1;
            }
            _ => {}
        }
    }
}

fn plain_text(events: &[Event]) -> String {
    let mut out = String::new();
    for ev in events {
        match ev {
            Event::Text(t) | Event::Code(t) => out.push_str(t),
            Event::SoftBreak | Event::HardBreak => out.push(' '),
            _ => {}
        }
    }
    out
}

/// Render a markdown body to HTML. Fails only on a `mermaid` block that
/// cannot be drawn (see [`diagram`]).
pub fn render(body: &str, source_dir: &str) -> Result<Rendered, String> {
    let mut events: Vec<Event> = Parser::new_ext(body, options()).collect();
    raw_html_as_text(&mut events);

    // Rewrite link and image destinations.
    let mut images: Vec<String> = Vec::new();
    for ev in &mut events {
        match ev {
            Event::Start(Tag::Link { dest_url, .. }) => {
                *dest_url = CowStr::from(rewrite_link(dest_url, source_dir));
            }
            Event::Start(Tag::Image { dest_url, .. }) => {
                if let Some(path) = image_path(dest_url, source_dir) {
                    *dest_url = CowStr::from(image_url(dest_url, &path));
                    images.push(path);
                }
            }
            _ => {}
        }
    }

    // Assign ids to headings that lack one, and capture metadata.
    let mut first_heading = None;
    let mut first_paragraph = None;
    let mut headings: Vec<Heading> = Vec::new();
    let mut used_ids: Vec<String> = Vec::new();
    let mut i = 0;
    while i < events.len() {
        match &events[i] {
            Event::Start(Tag::Heading { level, id, .. }) => {
                let level = *level;
                let explicit = id.clone();
                let end = events[i..]
                    .iter()
                    .position(|e| matches!(e, Event::End(TagEnd::Heading(_))))
                    .map(|off| i + off)
                    .unwrap_or(events.len());
                let text = plain_text(&events[i + 1..end]);
                if level == HeadingLevel::H1 && first_heading.is_none() {
                    first_heading = Some(text.clone());
                }
                let mut slug = match explicit {
                    Some(id) => id.to_string(),
                    None => slugify(&text),
                };
                let base = slug.clone();
                let mut n = 1;
                while used_ids.contains(&slug) {
                    n += 1;
                    slug = format!("{base}-{n}");
                }
                used_ids.push(slug.clone());
                if matches!(
                    level,
                    HeadingLevel::H1 | HeadingLevel::H2 | HeadingLevel::H3
                ) {
                    headings.push(Heading {
                        level: match level {
                            HeadingLevel::H1 => 1,
                            HeadingLevel::H2 => 2,
                            _ => 3,
                        },
                        id: slug.clone(),
                        text: text.clone(),
                    });
                }
                if let Event::Start(Tag::Heading { id, .. }) = &mut events[i] {
                    *id = Some(CowStr::from(slug));
                }
                i = end;
            }
            Event::Start(Tag::Paragraph) if first_paragraph.is_none() => {
                let end = events[i..]
                    .iter()
                    .position(|e| matches!(e, Event::End(TagEnd::Paragraph)))
                    .map(|off| i + off)
                    .unwrap_or(events.len());
                first_paragraph = Some(plain_text(&events[i + 1..end]));
                i = end;
            }
            _ => i += 1,
        }
    }

    // Mermaid blocks become inline SVG, once every heading has its id so a
    // labelled line can be checked against the section it links to.
    let mut drawn = 0;
    let mut i = 0;
    while i < events.len() {
        let is_mermaid = matches!(
            &events[i],
            Event::Start(Tag::CodeBlock(CodeBlockKind::Fenced(lang))) if lang.as_ref() == "mermaid"
        );
        if !is_mermaid {
            i += 1;
            continue;
        }
        let end = events[i..]
            .iter()
            .position(|e| matches!(e, Event::End(TagEnd::CodeBlock)))
            .map(|off| i + off)
            .unwrap_or(events.len() - 1);
        let source: String = events[i + 1..end]
            .iter()
            .filter_map(|e| match e {
                Event::Text(t) => Some(t.as_ref()),
                _ => None,
            })
            .collect();
        let svg = diagram::render(
            &source,
            &diagram::Context {
                index: drawn,
                sections: &used_ids,
                link: &|target| rewrite_link(target, source_dir),
                slug: &slugify,
            },
        )
        .map_err(|e| format!("diagram {}: {e}", drawn + 1))?;
        events.splice(i..=end, [Event::Html(CowStr::from(svg))]);
        drawn += 1;
        i += 1;
    }

    mark_lists(&mut events);
    mark_cjk_emphasis(&mut events);
    typeset_math(&mut events);
    number_footnotes(&mut events);
    frame_code_blocks(&mut events);
    align_cells_by_class(&mut events);

    let mut out = String::new();
    html::push_html(&mut out, events.into_iter());
    Ok(Rendered {
        html: out,
        first_heading,
        first_paragraph,
        headings,
        images,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn docs_md_links_become_routes() {
        assert_eq!(rewrite_link("client.md", "docs"), "/docs/client/");
        assert_eq!(
            rewrite_link("architecture/state.md", "docs"),
            "/docs/architecture/state/"
        );
        assert_eq!(
            rewrite_link("../paradigm.md", "docs/contributing"),
            "/docs/paradigm/"
        );
        assert_eq!(
            rewrite_link("client.md#trust", "docs"),
            "/docs/client/#trust"
        );
        assert_eq!(rewrite_link("README.md", "docs"), "/docs/");
    }

    #[test]
    fn out_of_docs_links_go_to_github() {
        assert_eq!(
            rewrite_link("../README.md", "docs"),
            "https://github.com/eidola-ai/eidola/blob/main/README.md"
        );
        assert_eq!(
            rewrite_link("../crates/eidola-schema/schema.sql", "docs"),
            "https://github.com/eidola-ai/eidola/blob/main/crates/eidola-schema/schema.sql"
        );
        assert_eq!(
            rewrite_link("contributing/README.md", "docs"),
            "https://github.com/eidola-ai/eidola/blob/main/docs/contributing/README.md"
        );
    }

    /// The rewrite the per-page markdown copy makes of a link: repository
    /// files to GitHub, everything else as written.
    fn to_github(dest: &str, _: Dest) -> Option<String> {
        match resolve(dest, "docs") {
            Target::Repo { path, fragment } => Some(github_blob(&path, &fragment)),
            _ => None,
        }
    }

    #[test]
    fn source_rewrite_changes_only_the_destinations_it_is_asked_to() {
        let src = "# T\n\nSee [`../README.md`](../README.md), [a doc](client.md#x), \
                   [here](#y) and ![img](../brand/mark.svg \"the mark\").\n\n\
                   A [ref][r] and [another][s].\n\n`[code](../x.md)`\n\n\
                   [r]: ../scripts/a.py\n[s]: <gaps.md>\n";
        let out = rewrite_source(src, &to_github).unwrap();
        assert_eq!(
            out,
            "# T\n\nSee [`../README.md`](https://github.com/eidola-ai/eidola/blob/main/README.md), \
             [a doc](client.md#x), [here](#y) and \
             ![img](https://github.com/eidola-ai/eidola/blob/main/brand/mark.svg \"the mark\").\n\n\
             A [ref][r] and [another][s].\n\n`[code](../x.md)`\n\n\
             [r]: https://github.com/eidola-ai/eidola/blob/main/scripts/a.py\n[s]: <gaps.md>\n"
        );
        // Nothing to rewrite: the bytes come back unchanged.
        let plain = "# T\n\n[a](b.md) and [c](#d).\n";
        assert_eq!(rewrite_source(plain, &to_github).unwrap(), plain);
    }

    #[test]
    fn source_rewrite_tells_an_image_from_a_link() {
        let src = "[a](x.png) ![b](x.png) [c][r]\n\n[r]: x.png\n";
        let seen = std::cell::RefCell::new(Vec::new());
        rewrite_source(src, &|dest, kind| {
            seen.borrow_mut().push((dest.to_string(), kind));
            None
        })
        .unwrap();
        let mut seen = seen.into_inner();
        seen.sort_by_key(|(_, kind)| *kind == Dest::Image);
        assert_eq!(
            seen.iter().map(|(_, k)| *k).collect::<Vec<_>>(),
            [Dest::Link, Dest::Link, Dest::Image]
        );
    }

    #[test]
    fn source_rewrite_reaches_mermaid_click_targets() {
        let src = "```mermaid\nflowchart TB\n  a --> b\n  click a \"#here\"\n  \
                   click b \"../crates/x/README.md#y\"\n```\n";
        let out = rewrite_source(src, &to_github).unwrap();
        assert!(out.contains("click a \"#here\"\n"));
        assert!(out.contains(
            "click b \"https://github.com/eidola-ai/eidola/blob/main/crates/x/README.md#y\"\n"
        ));
    }

    #[test]
    fn source_rewrite_refuses_a_destination_it_cannot_find() {
        // The parser unescapes `\(`, so the destination it reports is not
        // the bytes written; leaving that link behind would be silent.
        let src = "[a](../x\\(1\\).md)\n";
        assert!(rewrite_source(src, &to_github).is_err());
    }

    #[test]
    fn absolute_and_fragment_links_untouched() {
        assert_eq!(
            rewrite_link("https://x.example/", "docs"),
            "https://x.example/"
        );
        assert_eq!(rewrite_link("#anchor", "docs"), "#anchor");
        assert_eq!(rewrite_link("/blog/", ""), "/blog/");
    }

    #[test]
    fn headings_get_ids_and_metadata_is_extracted() {
        let r = render(
            "# The Title\n\nFirst para.\n\n## A section\n\n## A section\n",
            "",
        )
        .unwrap();
        assert_eq!(r.first_heading.as_deref(), Some("The Title"));
        assert_eq!(r.first_paragraph.as_deref(), Some("First para."));
        assert!(r.html.contains("<h1 id=\"the-title\">"));
        assert!(r.html.contains("<h2 id=\"a-section\">"));
        assert!(r.html.contains("<h2 id=\"a-section-2\">"));
    }

    #[test]
    fn gfm_alerts_render_with_kind_classes() {
        // ENABLE_GFM: the `[!NOTE]` marker line is consumed and the kind
        // arrives as a class site.css styles (colored rule + label).
        let r = render("> [!NOTE]\n> Markers become classes.\n", "").unwrap();
        assert!(
            r.html
                .contains("<blockquote class=\"markdown-alert-note\">")
        );
        assert!(r.html.contains("Markers become classes."));
        assert!(!r.html.contains("[!NOTE]"));
    }

    #[test]
    fn an_ordered_list_names_its_widest_numbers_digits() {
        let r = render("8. eight\n9. nine\n10. ten\n", "").unwrap();
        assert!(
            r.html.contains("<ol start=\"8\" class=\"digits-2\">"),
            "{}",
            r.html
        );
        assert!(r.html.contains("<li>ten</li>"));
        // A nested list's items are its own, not the outer list's.
        let r = render("9. a\n   1. x\n   2. y\n", "").unwrap();
        assert!(r.html.contains("<ol start=\"9\">"), "{}", r.html);
        assert!(r.html.contains("<ol>"), "{}", r.html);
    }

    #[test]
    fn a_columns_alignment_is_a_class() {
        let r = render("| a | b | c |\n| :- | :-: | -: |\n| 1 | 2 | 3 |\n", "").unwrap();
        assert!(!r.html.contains("style="), "{}", r.html);
        assert!(
            r.html.contains("<td class=\"align-left\">1</td>"),
            "{}",
            r.html
        );
        assert!(r.html.contains("<td class=\"align-center\">2</td>"));
        assert!(r.html.contains("<th class=\"align-right\">c</th>"));
        // Only a cell's own markup: prose that quotes the attribute keeps it.
        let r = render("Write `<td style=\"text-align: left\">`.\n", "").unwrap();
        assert!(r.html.contains("style=\"text-align: left\""), "{}", r.html);
    }

    #[test]
    fn a_code_block_is_framed_with_its_language() {
        let r = render("```rust title=x\nfn main() { 1 < 2 }\n```\n", "").unwrap();
        assert!(
            r.html.contains(
                "<div class=\"code-block\"><div class=\"code-label\">rust title=x</div>\
                 <pre><code class=\"language-rust\">fn main() { 1 &lt; 2 }\n</code></pre>\
                 <div class=\"code-label\"></div></div>"
            ),
            "{}",
            r.html
        );
        let r = render("```\nplain\n```\n", "").unwrap();
        assert!(
            r.html
                .contains("<div class=\"code-label\"></div><pre><code>plain\n</code></pre>"),
            "{}",
            r.html
        );
    }

    #[test]
    fn task_items_carry_their_state_as_classes() {
        let r = render("- [ ] todo\n- [x] done\n- plain\n", "").unwrap();
        assert!(r.html.contains("<ul class=\"tasks\">"), "{}", r.html);
        assert!(
            r.html
                .contains("<li class=\"task\"><input disabled=\"\" type=\"checkbox\"/>"),
            "{}",
            r.html
        );
        assert!(r.html.contains(
            "<li class=\"task done\"><input disabled=\"\" type=\"checkbox\" checked=\"\"/>"
        ));
        assert!(r.html.contains("<li>plain</li>"));
        let r = render("- [ ] one\n\n- [x] two\n", "").unwrap();
        assert!(r.html.contains("<ul class=\"tasks\">"), "{}", r.html);
        assert!(r.html.contains("<li class=\"task\">"), "{}", r.html);
        assert!(r.html.contains("<li class=\"task done\">"), "{}", r.html);
    }

    #[test]
    fn emphasized_cjk_is_marked_and_latin_stays_italic() {
        let r = render("*Latin 中文 more*\n", "").unwrap();
        assert!(
            r.html
                .contains("<em>Latin <span class=\"cjk-em\">中文</span> more</em>"),
            "{}",
            r.html
        );
        let r = render("中文 plain\n", "").unwrap();
        assert!(!r.html.contains("cjk-em"));
    }

    #[test]
    fn a_relative_image_is_published_by_the_site() {
        let r = render("![fig](assets/fig.png)\n", "docs/architecture").unwrap();
        assert!(
            r.html
                .contains("src=\"/media/docs/architecture/assets/fig.png\""),
            "{}",
            r.html
        );
        assert_eq!(
            r.images,
            vec!["docs/architecture/assets/fig.png".to_string()]
        );
        let r = render("![x](https://example.com/x.png)\n", "docs").unwrap();
        assert!(r.images.is_empty());
    }

    #[test]
    fn math_is_typeset_and_prices_are_text() {
        let r = render("Inline $x^2$ here.\n\n$$\\frac{a}{b}$$\n", "").unwrap();
        assert!(
            r.html.contains("<p>Inline <svg class=\"math\""),
            "{}",
            r.html
        );
        assert!(
            r.html.contains("<div class=\"math-display\"><svg"),
            "{}",
            r.html
        );
        let r = render("It costs $5 and $10.\n", "").unwrap();
        assert!(r.html.contains("$5 and $10"), "{}", r.html);
        let r = render("Broken $\\frac{a}$ here.\n", "").unwrap();
        assert!(r.html.contains("class=\"math-source\""), "{}", r.html);
    }

    #[test]
    fn display_math_on_its_own_lines_is_a_block() {
        // No blank line between the two: pulldown-cmark reads one
        // paragraph, the app two blocks.
        let r = render("Before.\n\n$$\na\n$$\n$$\nb\n$$\n\nAfter.\n", "").unwrap();
        assert_eq!(
            r.html.matches("<div class=\"math-display\"><svg").count(),
            2,
            "{}",
            r.html
        );
    }

    #[test]
    fn a_mark_written_as_an_entity_stays_with_its_character() {
        let r = render("*ㄓㄨ&#x2CB;* and *葛&#xE0100;*\n", "").unwrap();
        assert!(
            r.html.contains("<span class=\"cjk-em\">ㄓㄨˋ</span>"),
            "{}",
            r.html
        );
        assert!(
            r.html.contains("<span class=\"cjk-em\">葛\u{E0100}</span>"),
            "{}",
            r.html
        );
    }

    #[test]
    fn footnotes_are_numbered_as_the_app_numbers_them() {
        let r = render("Text[^b] and[^a].\n\n[^a]: Alpha.\n[^b]: Beta.\n", "").unwrap();
        assert!(
            r.html
                .contains("Text<a class=\"footnote-ref\" href=\"#fn-1\">¹</a> and<a class=\"footnote-ref\" href=\"#fn-2\">²</a>."),
            "{}",
            r.html
        );
        assert!(
            r.html
                .contains("<div class=\"footnote-definition\" id=\"fn-2\">\n<p>² Alpha.</p>"),
            "{}",
            r.html
        );
        assert!(r.html.contains("<p>¹ Beta.</p>"), "{}", r.html);
    }

    #[test]
    fn a_footnote_label_is_one_label_whatever_its_case() {
        let r = render("Claim[^A].\n\n[^a]: Note.\n", "").unwrap();
        assert!(r.html.contains("href=\"#fn-1\">¹</a>"), "{}", r.html);
        assert!(r.html.contains("id=\"fn-1\">\n<p>¹ Note."), "{}", r.html);
    }

    #[test]
    fn a_nested_wide_ordered_list_leaves_the_task_beside_it_marked() {
        let r = render("- parent\n\n  10. sub\n\n- [ ] task\n", "").unwrap();
        assert!(r.html.contains("<ul class=\"tasks\">"), "{}", r.html);
        assert!(r.html.contains("class=\"digits-2\""), "{}", r.html);
    }

    #[test]
    fn two_notes_whose_labels_slug_alike_keep_their_own_ids() {
        let r = render("A[^a.b] and B[^ab].\n\n[^a.b]: One.\n[^ab]: Two.\n", "").unwrap();
        assert!(r.html.contains("href=\"#fn-1\">¹</a>"), "{}", r.html);
        assert!(r.html.contains("href=\"#fn-2\">²</a>"), "{}", r.html);
        assert!(r.html.contains("id=\"fn-1\">\n<p>¹ One."), "{}", r.html);
        assert!(r.html.contains("id=\"fn-2\">\n<p>² Two."), "{}", r.html);
    }

    #[test]
    fn raw_html_is_text_and_comments_are_gone() {
        let r = render(
            "a <!-- note --> b <kbd>K</kbd>\n\n<!-- alone -->\n\n<div>\nx <!-- y -->\n</div>\n",
            "",
        )
        .unwrap();
        assert!(
            r.html.contains("<p>a  b &lt;kbd&gt;K&lt;/kbd&gt;</p>"),
            "{}",
            r.html
        );
        assert!(!r.html.contains("alone"), "{}", r.html);
        assert!(!r.html.contains("<div>"), "{}", r.html);
        assert!(
            r.html
                .contains("<p>&lt;div&gt;<br />\nx <br />\n&lt;/div&gt;</p>"),
            "{}",
            r.html
        );
    }

    #[test]
    fn an_encoded_image_path_names_the_file_it_encodes() {
        let r = render("![fig](assets/my%20figure.png)\n", "docs").unwrap();
        assert_eq!(r.images, vec!["docs/assets/my figure.png".to_string()]);
        assert!(
            r.html
                .contains("src=\"/media/docs/assets/my%20figure.png\""),
            "{}",
            r.html
        );
    }

    #[test]
    fn an_images_fragment_stays_with_it() {
        let r = render(
            "![fig](assets/fig.svg#svgView(viewBox(0,0,10,10)))\n",
            "docs",
        )
        .unwrap();
        assert_eq!(r.images, vec!["docs/assets/fig.svg".to_string()]);
        assert!(
            r.html
                .contains("src=\"/media/docs/assets/fig.svg#svgView(viewBox(0,0,10,10))\""),
            "{}",
            r.html
        );
    }

    #[test]
    fn a_headings_raw_html_is_part_of_its_id() {
        // The editor's `link::heading_ids` gives the same id.
        let r = render("# A <kbd>B</kbd><!-- c -->\n", "").unwrap();
        assert!(r.html.contains("id=\"a-kbdbkbd\""), "{}", r.html);
    }

    #[test]
    fn slugs_match_github() {
        assert_eq!(
            slugify("Trust root: technical specification"),
            "trust-root-technical-specification"
        );
        // Apostrophes drop rather than dash — the convention the docs'
        // authored anchors rely on (smart punctuation may have curled the
        // quote by the time it reaches slugify).
        assert_eq!(slugify("What's pinned"), "whats-pinned");
        assert_eq!(slugify("What\u{2019}s pinned"), "whats-pinned");
        // Em dashes drop, leaving a dash per surrounding space.
        assert_eq!(slugify("URL index — no hashes"), "url-index--no-hashes");
    }
}
