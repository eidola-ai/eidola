//! The HTML shell: one layout for every page, mirroring the app's chrome —
//! a transparent title band that content fades under, a centered reading
//! column, and a quiet footer.

use crate::content::{Page, PageKind};

pub const BASE_URL: &str = "https://www.eidola.ai";

/// One sidebar entry: the doc's path relative to `docs/`, its resolved
/// route and its short label.
pub struct NavPage {
    pub doc: String,
    pub route: String,
    pub label: String,
}

/// A titled group of sidebar entries (title may be empty for the
/// unlabeled top group).
pub struct NavSection {
    pub title: String,
    pub pages: Vec<NavPage>,
}

/// The docs-nav list markup, shared by the wide-screen sidebar and the
/// narrow-screen disclosure. The current page is marked with
/// `aria-current` (which the CSS styles) rather than a class.
fn docs_nav_list(sections: &[NavSection], current_route: &str) -> String {
    let mut html = String::new();
    for section in sections {
        html.push_str("<div class=\"docs-nav-group\">\n");
        if !section.title.is_empty() {
            html.push_str(&format!(
                "<p class=\"docs-nav-title\">{}</p>\n",
                escape_html(&section.title)
            ));
        }
        html.push_str("<ul>\n");
        for page in &section.pages {
            let current = if page.route == current_route {
                " aria-current=\"page\""
            } else {
                ""
            };
            html.push_str(&format!(
                "<li><a href=\"{}\"{}>{}</a></li>\n",
                escape_html(&page.route),
                current,
                escape_html(&page.label)
            ));
        }
        html.push_str("</ul>\n</div>\n");
    }
    html
}

pub fn escape_html(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for c in s.chars() {
        match c {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            _ => out.push(c),
        }
    }
    out
}

/// Human date for bylines: `2026-07-13` -> `July 13, 2026`.
pub fn human_date(iso: &str) -> String {
    let parts: Vec<&str> = iso.splitn(3, '-').collect();
    let [year, month, day] = parts[..] else {
        return iso.to_string();
    };
    const MONTHS: [&str; 12] = [
        "January",
        "February",
        "March",
        "April",
        "May",
        "June",
        "July",
        "August",
        "September",
        "October",
        "November",
        "December",
    ];
    let m: usize = month.parse().unwrap_or(0);
    if m == 0 || m > 12 {
        return iso.to_string();
    }
    format!(
        "{} {}, {}",
        MONTHS[m - 1],
        day.trim_start_matches('0'),
        year
    )
}

/// Render a full page. `docs_nav` supplies the docs sidebar, rendered on
/// `Doc` pages only. Blog nav and the Atom `<link>` are included only when
/// the build produced them (`has_blog` / `has_feed`).
pub fn layout(
    page: &Page,
    docs_nav: Option<&[NavSection]>,
    has_blog: bool,
    has_feed: bool,
) -> String {
    let title = match page.kind {
        PageKind::Home => "Eidola".to_string(),
        _ => format!("{} · Eidola", escape_html(&page.title)),
    };
    let description = page
        .description
        .as_deref()
        .map(|d| {
            format!(
                "<meta name=\"description\" content=\"{}\">\n",
                escape_html(d)
            )
        })
        .unwrap_or_default();
    let feed = if has_feed {
        "<link rel=\"alternate\" type=\"application/atom+xml\" title=\"Eidola blog\" href=\"/blog/atom.xml\">\n"
    } else {
        ""
    };
    let canonical = format!("{}{}", BASE_URL, page.route);
    // The page's markdown, for readers (language models especially) that
    // would rather have the source than the rendering.
    let markdown = page
        .markdown_path
        .as_deref()
        .map(|path| {
            format!(
                "<link rel=\"alternate\" type=\"text/markdown\" href=\"{}\">\n",
                escape_html(path)
            )
        })
        .unwrap_or_default();
    let nav_class = |prefix: &str| {
        if page.route.starts_with(prefix) {
            " class=\"active\""
        } else {
            ""
        }
    };
    let blog_nav = if has_blog {
        format!(
            "<a href=\"/blog/\"{nav_blog}>Blog</a>\n",
            nav_blog = nav_class("/blog/"),
        )
    } else {
        String::new()
    };
    let byline = match (&page.kind, &page.date) {
        (PageKind::Post, Some(date)) => format!(
            "<p class=\"byline\"><time datetime=\"{}\">{}</time></p>\n",
            escape_html(date),
            escape_html(&human_date(date))
        ),
        _ => String::new(),
    };
    let draft_notice = if page.draft {
        "<p class=\"draft-notice\">Draft — excluded from the published site.</p>\n"
    } else {
        ""
    };
    // Versioned legal documents get machine-readable identity in the head
    // (the server's terms-acceptance poller and any verifier can read it)
    // and a visible version line above the title (conspicuous versioning —
    // the hash links to the exact bytes it identifies at `source.md`).
    let (legal_meta, version_line) = match (&page.version, &page.source_sha256) {
        (Some(version), Some(hash)) => {
            let required_from_meta = page
                .required_from
                .as_deref()
                .map(|d| {
                    format!(
                        "<meta name=\"eidola:required-from\" content=\"{}\">\n",
                        escape_html(d)
                    )
                })
                .unwrap_or_default();
            let required_from_text = page
                .required_from
                .as_deref()
                .map(|d| {
                    format!(
                        " · existing accounts must accept it from {}",
                        escape_html(&human_date(d))
                    )
                })
                .unwrap_or_default();
            (
                format!(
                    "<meta name=\"eidola:version\" content=\"{version}\">\n<meta name=\"eidola:source-sha256\" content=\"{hash}\">\n{required_from_meta}"
                ),
                format!(
                    "<p class=\"byline doc-version\">Version {version}{required_from_text} · <a href=\"source.md\">source</a> · sha256 <code>{hash}</code></p>\n"
                ),
            )
        }
        // Hash-versioned docs (`HASH_PUBLISHED_DOCS`): the content hash
        // *is* the version. The line identifies only the copy being
        // rendered — a release attestation pins the hash of the copy at
        // its release commit, which can differ from what the site
        // currently serves — so it links the exact bytes and the git
        // history rather than claiming any release status. The bytes it
        // links are the doc's markdown copy, the same bytes as
        // `source.md`, where the doc's links to other docs resolve.
        (None, Some(hash)) => {
            let source = escape_html(page.markdown_path.as_deref().unwrap_or("source.md"));
            let history = page
                .source_path
                .as_deref()
                .map(|p| {
                    format!(
                        " · <a href=\"https://github.com/eidola-ai/eidola/commits/main/{}\">history</a>",
                        escape_html(p)
                    )
                })
                .unwrap_or_default();
            (
                format!("<meta name=\"eidola:source-sha256\" content=\"{hash}\">\n"),
                format!(
                    "<p class=\"byline doc-version\">Versioned by content hash · sha256 <code>{hash}</code> · <a href=\"{source}\">source</a>{history}</p>\n"
                ),
            )
        }
        _ => (String::new(), String::new()),
    };
    let main_class = match page.kind {
        PageKind::Home => "prose home",
        _ => "prose",
    };
    // The docs sidebar renders twice from one source: a sticky rail in
    // the left gutter (wide screens) and a native <details> disclosure
    // above the content (narrow screens) — CSS shows exactly one.
    let (sidebar, inline_nav) = match (page.kind, docs_nav) {
        (PageKind::Doc, Some(sections)) => {
            let list = docs_nav_list(sections, &page.route);
            (
                format!(
                    "<nav class=\"docs-sidebar\" aria-label=\"Documentation\">\n{list}</nav>\n"
                ),
                format!(
                    "<details class=\"docs-nav-inline\">\n<summary>Documentation</summary>\n<nav aria-label=\"Documentation\">\n{list}</nav>\n</details>\n"
                ),
            )
        }
        _ => (String::new(), String::new()),
    };
    // The in-page ToC rail: docs and posts with enough structure to be
    // worth navigating (the h1 doesn't count toward the threshold — it's
    // the scroll-to-top entry, not structure). toc.js drives the
    // scroll-spy state.
    let structure = page.headings.iter().filter(|h| h.level >= 2).count();
    let toc = if matches!(page.kind, PageKind::Doc | PageKind::Post) && structure >= 3 {
        let mut items = String::new();
        for heading in &page.headings {
            items.push_str(&format!(
                "<li class=\"toc-h{}\"><a href=\"#{}\">{}</a></li>\n",
                heading.level,
                escape_html(&heading.id),
                escape_html(&heading.text)
            ));
        }
        format!("<nav class=\"toc\" aria-label=\"On this page\">\n<ul>\n{items}</ul>\n</nav>\n")
    } else {
        String::new()
    };
    let toc_script = if toc.is_empty() {
        ""
    } else {
        "<script defer src=\"/assets/toc.js\"></script>\n"
    };
    // Docs render straight from the repo, so offer the door back into it.
    let edit = match (page.kind, &page.source_path) {
        (PageKind::Doc, Some(source)) => format!(
            "<p class=\"page-edit\"><a href=\"https://github.com/eidola-ai/eidola/edit/main/{}\">Edit this page on GitHub</a></p>\n",
            escape_html(source)
        ),
        _ => String::new(),
    };

    format!(
        r#"<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title}</title>
{description}<link rel="canonical" href="{canonical}">
<link rel="icon" href="/favicon.svg" type="image/svg+xml">
<link rel="apple-touch-icon" href="/apple-touch-icon.png">
<link rel="stylesheet" href="/assets/circadian.css">
<link rel="stylesheet" href="/assets/site.css">
<meta http-equiv="Content-Security-Policy" content="default-src 'self'; script-src 'self'; style-src 'self'; img-src 'self';">
{feed}{markdown}<meta property="og:title" content="{title}">
<meta property="og:url" content="{canonical}">
{legal_meta}<script defer src="/assets/zones.js"></script>
<script defer src="/assets/circadian.js"></script>
{toc_script}</head>
<body>
<header class="site-header">
<a class="wordmark" href="/">Eidola</a>
<nav>
{blog_nav}<a href="/docs/"{nav_docs}>Docs</a>
<a href="https://github.com/eidola-ai/eidola">GitHub</a>
</nav>
</header>
<div class="layout">
{sidebar}<main class="{main_class}">
{inline_nav}{draft_notice}{byline}{version_line}{body}{edit}</main>
{toc}</div>
<footer class="site-footer">
<span>© 2026 <a href="/about/">Eidola, Inc.</a></span>
<nav>
<a href="/privacy/">Privacy</a>
<a href="/terms/">Terms</a>
</nav>
<details class="appearance">
<summary aria-label="Appearance" title="Appearance">☀</summary>
<div class="appearance-options" role="group" aria-label="Appearance">
<button data-appearance="auto">auto</button><button data-appearance="system">system</button><button data-appearance="day">day</button><button data-appearance="night">night</button>
</div>
</details>
</footer>
</body>
</html>
"#,
        title = title,
        description = description,
        canonical = canonical,
        feed = feed,
        markdown = markdown,
        blog_nav = blog_nav,
        nav_docs = nav_class("/docs/"),
        main_class = main_class,
        sidebar = sidebar,
        inline_nav = inline_nav,
        toc = toc,
        toc_script = toc_script,
        edit = edit,
        draft_notice = draft_notice,
        byline = byline,
        legal_meta = legal_meta,
        version_line = version_line,
        body = page.html,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dates_humanize() {
        assert_eq!(human_date("2026-07-13"), "July 13, 2026");
        assert_eq!(human_date("2026-01-05"), "January 5, 2026");
        assert_eq!(human_date("garbage"), "garbage");
    }

    fn doc_page() -> Page {
        Page {
            kind: PageKind::Doc,
            route: "/docs/client/".into(),
            title: "The client".into(),
            description: None,
            date: None,
            draft: false,
            html: "<h1>The client</h1>".into(),
            headings: Vec::new(),
            source_path: Some("docs/client.md".into()),
            version: None,
            required_from: None,
            source_sha256: None,
            source_raw: None,
            markdown_path: None,
            summary: None,
            images: Vec::new(),
        }
    }

    fn page_html(page: &Page, docs_nav: Option<&[NavSection]>) -> String {
        layout(page, docs_nav, true, true)
    }

    #[test]
    fn versioned_pages_get_meta_and_version_line() {
        let mut page = doc_page();
        page.kind = PageKind::Page;
        page.route = "/terms/".into();
        page.version = Some(3);
        page.required_from = Some("2026-08-01".into());
        page.source_sha256 = Some("ab".repeat(32));
        let html = page_html(&page, None);
        assert!(html.contains("<meta name=\"eidola:version\" content=\"3\">"));
        assert!(html.contains(&format!(
            "<meta name=\"eidola:source-sha256\" content=\"{}\">",
            "ab".repeat(32)
        )));
        assert!(html.contains("<meta name=\"eidola:required-from\" content=\"2026-08-01\">"));
        assert!(
            html.contains(
                "Version 3 · existing accounts must accept it from August 1, 2026 · <a href=\"source.md\">source</a>"
            )
        );

        // Unversioned pages get none of it.
        let html = page_html(&doc_page(), None);
        assert!(!html.contains("eidola:version"));
        assert!(!html.contains("doc-version"));
    }

    #[test]
    fn hash_versioned_docs_get_hash_line_without_version() {
        let mut page = doc_page();
        page.route = "/docs/privacy-guarantees/".into();
        page.source_path = Some("docs/privacy-guarantees.md".into());
        page.source_sha256 = Some("cd".repeat(32));
        page.markdown_path = Some("/docs/privacy-guarantees.md".into());
        let html = page_html(&page, None);
        assert!(html.contains(&format!(
            "<meta name=\"eidola:source-sha256\" content=\"{}\">",
            "cd".repeat(32)
        )));
        assert!(!html.contains("eidola:version"));
        assert!(html.contains(&format!(
            "Versioned by content hash · sha256 <code>{}</code> · \
             <a href=\"/docs/privacy-guarantees.md\">source</a> · \
             <a href=\"https://github.com/eidola-ai/eidola/commits/main/docs/privacy-guarantees.md\">history</a>",
            "cd".repeat(32)
        )));
    }

    #[test]
    fn pages_with_markdown_link_it_as_an_alternate() {
        let mut page = doc_page();
        assert!(!page_html(&page, None).contains("text/markdown"));
        page.markdown_path = Some("/docs/client.md".into());
        assert!(
            page_html(&page, None).contains(
                "<link rel=\"alternate\" type=\"text/markdown\" href=\"/docs/client.md\">"
            )
        );
    }

    #[test]
    fn layout_marks_active_nav_and_titles() {
        let html = page_html(&doc_page(), None);
        assert!(html.contains("<title>The client · Eidola</title>"));
        assert!(html.contains("<a href=\"/docs/\" class=\"active\">"));
        assert!(html.contains("<a href=\"/blog/\">Blog</a>"));
        assert!(html.contains("atom.xml"));
        assert!(html.contains("rel=\"canonical\" href=\"https://www.eidola.ai/docs/client/\""));
    }

    #[test]
    fn blog_chrome_is_omitted_when_the_build_has_no_posts() {
        let html = layout(&doc_page(), None, false, false);
        assert!(!html.contains("href=\"/blog/\""));
        assert!(!html.contains("atom.xml"));
        assert!(html.contains("<a href=\"/docs/\" class=\"active\">"));
    }

    #[test]
    fn feed_link_is_independent_of_blog_nav() {
        let html = layout(&doc_page(), None, true, false);
        assert!(html.contains("<a href=\"/blog/\">Blog</a>"));
        assert!(!html.contains("atom.xml"));
    }

    #[test]
    fn docs_pages_get_sidebar_with_current_marker() {
        let nav = vec![NavSection {
            title: "Start here".into(),
            pages: vec![
                NavPage {
                    doc: "client.md".into(),
                    route: "/docs/client/".into(),
                    label: "The client".into(),
                },
                NavPage {
                    doc: "server.md".into(),
                    route: "/docs/server/".into(),
                    label: "The server".into(),
                },
            ],
        }];
        let html = page_html(&doc_page(), Some(&nav));
        assert!(html.contains("class=\"docs-sidebar\""));
        assert!(html.contains("class=\"docs-nav-inline\""));
        assert!(html.contains("<a href=\"/docs/client/\" aria-current=\"page\">The client</a>"));
        assert!(html.contains("<a href=\"/docs/server/\">The server</a>"));
        assert!(html.contains("<p class=\"docs-nav-title\">Start here</p>"));

        // Non-doc pages never get the sidebar, even when nav is supplied.
        let mut home = doc_page();
        home.kind = PageKind::Home;
        home.route = "/".into();
        let html = page_html(&home, Some(&nav));
        assert!(!html.contains("docs-sidebar"));
    }

    #[test]
    fn docs_pages_get_edit_links() {
        let html = page_html(&doc_page(), None);
        assert!(html.contains(
            "<a href=\"https://github.com/eidola-ai/eidola/edit/main/docs/client.md\">Edit this page on GitHub</a>"
        ));

        // Posts and pages don't (their sources aren't repo docs).
        let mut post = doc_page();
        post.kind = PageKind::Post;
        post.source_path = None;
        assert!(!page_html(&post, None).contains("page-edit"));
    }

    #[test]
    fn toc_renders_for_structured_docs_and_posts_only() {
        use crate::content::Heading;
        let heading = |level: u8, id: &str, text: &str| Heading {
            level,
            id: id.into(),
            text: text.into(),
        };

        let mut page = doc_page();
        page.headings = vec![
            heading(1, "the-client", "The client"),
            heading(2, "one", "One"),
            heading(3, "one-a", "One A"),
            heading(2, "two", "Two"),
        ];
        let html = page_html(&page, None);
        assert!(html.contains("class=\"toc\""));
        assert!(html.contains("<li class=\"toc-h1\"><a href=\"#the-client\">The client</a></li>"));
        assert!(html.contains("<li class=\"toc-h3\"><a href=\"#one-a\">One A</a></li>"));
        assert!(html.contains("/assets/toc.js"));

        // Too little structure -> no rail, no script. The h1 is the
        // scroll-to-top entry, so it doesn't count toward the threshold.
        let mut short = doc_page();
        short.headings = vec![
            heading(1, "title", "Title"),
            heading(2, "only", "Only"),
            heading(2, "other", "Other"),
        ];
        let html = page_html(&short, None);
        assert!(!html.contains("class=\"toc\""));
        assert!(!html.contains("/assets/toc.js"));

        // Plain pages never get one, however long.
        let mut plain = doc_page();
        plain.kind = PageKind::Page;
        plain.headings = vec![
            heading(2, "a", "A"),
            heading(2, "b", "B"),
            heading(2, "c", "C"),
        ];
        assert!(!page_html(&plain, None).contains("class=\"toc\""));
    }
}
