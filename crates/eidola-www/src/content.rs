//! Content loading: front matter, routes, and page metadata.

use serde::Deserialize;

/// Optional TOML front matter, fenced by `+++` lines (Zola-style).
#[derive(Debug, Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FrontMatter {
    pub title: Option<String>,
    pub description: Option<String>,
    /// `YYYY-MM-DD`. For blog posts this overrides the filename prefix.
    pub date: Option<String>,
    /// Drafts are excluded from `build` unless `--drafts` is passed
    /// (`serve` always includes them).
    #[serde(default)]
    pub draft: bool,
    /// Monotonically increasing version for legal documents (terms of
    /// service, privacy policy). Versioned pages get a visible version
    /// line, `eidola:*` meta tags, and their raw source published at
    /// `<route>/source.md` — the artifact whose SHA-256 the server's
    /// terms-acceptance gate polls. CI enforces that any change to the
    /// file's bytes increments this by exactly one
    /// (`scripts/check-legal-doc-versions.sh`).
    pub version: Option<i64>,
    /// `YYYY-MM-DD` from which existing accounts must accept the version
    /// (versioned legal documents only). Without it they must at once.
    pub required_from: Option<String>,
}

/// Split a source file into front matter and markdown body. Files without
/// a leading `+++` fence are all body (docs pages have no front matter).
pub fn split_front_matter(src: &str) -> Result<(FrontMatter, &str), String> {
    let Some(rest) = src.strip_prefix("+++") else {
        return Ok((FrontMatter::default(), src));
    };
    let Some((raw, body)) = rest.split_once("\n+++") else {
        return Err("unterminated +++ front matter fence".into());
    };
    let matter: FrontMatter =
        toml::from_str(raw).map_err(|e| format!("invalid front matter: {e}"))?;
    if let Some(date) = &matter.required_from {
        if matter.version.is_none() {
            return Err("required_from needs a version".into());
        }
        if !is_date(date) {
            return Err(format!("required_from is not a YYYY-MM-DD date: {date:?}"));
        }
    }
    // Skip the remainder of the closing fence line.
    let body = body.strip_prefix('\n').unwrap_or(body);
    Ok((matter, body))
}

/// What kind of page this is; drives layout details (title format, nav
/// highlight, whether a date byline renders).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PageKind {
    Home,
    Page,
    Post,
    Doc,
}

/// A heading collected during rendering, for the in-page table of
/// contents (h1–h3; the h1 renders as the rail's scroll-to-top entry).
pub struct Heading {
    pub level: u8,
    pub id: String,
    pub text: String,
}

/// A fully-loaded page, ready to render.
pub struct Page {
    pub kind: PageKind,
    /// Site route with leading and trailing slash, e.g. `/docs/client/`.
    pub route: String,
    pub title: String,
    pub description: Option<String>,
    /// `YYYY-MM-DD`, blog posts only.
    pub date: Option<String>,
    pub draft: bool,
    /// Rendered markdown body.
    pub html: String,
    /// h1/h2/h3 headings, in document order.
    pub headings: Vec<Heading>,
    /// Repo-relative source path (docs pages only) — drives the
    /// edit-on-GitHub link.
    pub source_path: Option<String>,
    /// Legal-document version from front matter (versioned pages only).
    pub version: Option<i64>,
    /// `YYYY-MM-DD` from which existing accounts must accept the version
    /// (versioned pages only).
    pub required_from: Option<String>,
    /// Hex SHA-256 of the exact source file bytes (versioned pages only) —
    /// the acceptance hash.
    pub source_sha256: Option<String>,
    /// The exact source file bytes (versioned pages only), published at
    /// `<route>/source.md` so the hashed artifact is always retrievable.
    pub source_raw: Option<String>,
    /// Site path of the page's markdown, for the head's `alternate` link:
    /// a doc's copy at its `docs/` path, a legal document's `source.md`.
    pub markdown_path: Option<String>,
    /// Plain text of the first paragraph, which `llms.txt` lists beside a
    /// doc.
    pub summary: Option<String>,
    /// Repo paths of the images the page shows, which the site publishes
    /// if the page is published.
    pub images: Vec<String>,
}

/// Whether `date` is a real `YYYY-MM-DD` date in this century.
fn is_date(date: &str) -> bool {
    let bytes = date.as_bytes();
    let shaped = bytes.len() == 10
        && bytes.iter().enumerate().all(|(i, b)| match i {
            4 | 7 => *b == b'-',
            _ => b.is_ascii_digit(),
        });
    if !shaped || !date.starts_with("20") {
        return false;
    }
    let number = |r: std::ops::Range<usize>| date[r].parse::<u32>().unwrap_or(0);
    let (year, month, day) = (number(0..4), number(5..7), number(8..10));
    let days = match month {
        1 | 3 | 5 | 7 | 8 | 10 | 12 => 31,
        4 | 6 | 9 | 11 => 30,
        2 if year % 4 == 0 && (year % 100 != 0 || year % 400 == 0) => 29,
        2 => 28,
        _ => 0,
    };
    (1..=days).contains(&day)
}

/// Derive the site route for a docs source path relative to `docs/`
/// (e.g. `architecture/state.md` -> `/docs/architecture/state/`,
/// `README.md` -> `/docs/`).
pub fn docs_route(rel: &str) -> String {
    let stripped = rel.strip_suffix(".md").unwrap_or(rel);
    if stripped == "README" {
        return "/docs/".to_string();
    }
    if let Some(dir) = stripped.strip_suffix("/README") {
        return format!("/docs/{dir}/");
    }
    format!("/docs/{stripped}/")
}

/// Parse `YYYY-MM-DD-slug` from a blog post file stem.
pub fn post_stem_parts(stem: &str) -> Option<(&str, &str)> {
    if stem.len() < 12 {
        return None;
    }
    let (date, rest) = stem.split_at(10);
    let bytes = date.as_bytes();
    let digits = |r: std::ops::Range<usize>| bytes[r].iter().all(u8::is_ascii_digit);
    if digits(0..4) && bytes[4] == b'-' && digits(5..7) && bytes[7] == b'-' && digits(8..10) {
        rest.strip_prefix('-').map(|slug| (date, slug))
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn front_matter_roundtrip() {
        let (m, body) =
            split_front_matter("+++\ntitle = \"Hi\"\ndraft = true\n+++\n\n# Body\n").unwrap();
        assert_eq!(m.title.as_deref(), Some("Hi"));
        assert!(m.draft);
        assert_eq!(body, "\n# Body\n");
    }

    #[test]
    fn no_front_matter_is_all_body() {
        let (m, body) = split_front_matter("# Just a doc\n").unwrap();
        assert!(m.title.is_none());
        assert_eq!(body, "# Just a doc\n");
    }

    #[test]
    fn unknown_front_matter_keys_are_errors() {
        assert!(split_front_matter("+++\nttile = \"typo\"\n+++\n").is_err());
    }

    #[test]
    fn required_from_is_a_real_date_on_a_versioned_document() {
        let matter = |lines: &str| split_front_matter(&format!("+++\n{lines}\n+++\n")).map(|m| m.0);
        for date in ["2027-01-01", "2028-02-29", "2000-02-29", "2027-12-31"] {
            let m = matter(&format!("version = 2\nrequired_from = \"{date}\"")).unwrap();
            assert_eq!(m.required_from.as_deref(), Some(date));
        }
        for date in [
            "2027-02-29",
            "2100-02-29",
            "2027-04-31",
            "2027-00-10",
            "2027-13-01",
            "2027-04-00",
            "2027-4-1",
            "2027/01/01",
            "0227-01-01",
            "2027-01-01T00:00:00Z",
            "20é7-01-1",
            "",
        ] {
            assert!(
                matter(&format!("version = 2\nrequired_from = \"{date}\"")).is_err(),
                "{date}"
            );
        }
        assert!(matter("version = 2\nrequired_from = 2027-01-01").is_err());
        assert!(matter("required_from = \"2027-01-01\"").is_err());
    }

    #[test]
    fn docs_routes() {
        assert_eq!(docs_route("README.md"), "/docs/");
        assert_eq!(docs_route("client.md"), "/docs/client/");
        assert_eq!(
            docs_route("architecture/state.md"),
            "/docs/architecture/state/"
        );
        assert_eq!(docs_route("contributing/README.md"), "/docs/contributing/");
    }

    #[test]
    fn post_stems() {
        assert_eq!(
            post_stem_parts("2026-07-13-hello-world"),
            Some(("2026-07-13", "hello-world"))
        );
        assert_eq!(post_stem_parts("not-a-date-post"), None);
    }
}
