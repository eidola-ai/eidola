//! The Eidola website generator.
//!
//! A small, deliberate static-site generator (see the workspace
//! conventions: pure Rust, pinned in `Cargo.lock`, no external SSG
//! binary). It renders three content sources into one site:
//!
//! - `www/pages/*.md` — standalone pages (`index.md` is the home page)
//! - `www/blog/YYYY-MM-DD-<slug>.md` — blog posts (`/blog/<slug>/`); the
//!   index, Atom feed, and Blog chrome are generated only when there is
//!   something to put in them
//! - `docs/**/*.md` — the repo docs, rendered under `/docs/` with `.md`
//!   links rewritten to routes (or GitHub for files the site doesn't host)
//!
//! Each doc is also published as markdown at its own path under `/docs/`
//! (`/docs/guide/local-models.md`), linked from its page's head, and the
//! docs are listed for language models at `/llms.txt` and given whole at
//! `/llms-full.txt`.
//!
//! `www/static/**` is copied verbatim to `/assets/`, except `robots.txt`
//! and `favicon.svg`-style root files listed in [`ROOT_STATIC`]. The
//! circadian palette stylesheet is generated (not committed) by
//! [`circadian::stylesheet`], so its values stay pinned by unit tests.
//!
//! Output is deterministic: inputs are read in sorted order and no
//! timestamps are embedded beyond content dates.

pub mod circadian;
/// Which characters are CJK and which take an emphasis dot: the editor's
/// own module, compiled here from its one source file rather than copied,
/// so the website marks exactly the characters the app marks. The editor
/// crate itself is out of reach (it brings gpui); this file is std alone.
#[allow(dead_code)]
#[path = "../../gpui-markdown-editor/src/cjk.rs"]
mod cjk;
pub mod content;
pub mod diagram;
pub mod markdown;
pub mod math;
pub mod render;
pub mod serve;

use std::collections::BTreeSet;
use std::fs;
use std::path::{Path, PathBuf};

use content::{Page, PageKind, post_stem_parts, split_front_matter};
use markdown::{Dest, Target};
use render::{BASE_URL, NavPage, NavSection, escape_html, layout};
use serde::Deserialize;

pub type Error = Box<dyn std::error::Error + Send + Sync>;

/// Static files that belong at the site root rather than under `/assets/`.
///
/// The two icons are generated from the brand master by `just update-brand`
/// (see `brand/AGENTS.md`) — edit that, not the copies in `www/static/`.
const ROOT_STATIC: &[&str] = &["robots.txt", "favicon.svg", "apple-touch-icon.png", "CNAME"];

/// Docs (paths relative to `docs/`) whose exact source bytes are published
/// at `<route>/source.md` with their SHA-256 in the page identity. These
/// are hash-versioned documents: the content hash *is* the version —
/// release attestations pin the hash of the copy at the release commit,
/// and the site identifies the copy it renders the same way. Deliberately
/// not the legal-document `version` front matter: front matter would
/// change the bytes the release attestation hashes, and a monotonic
/// version number would imply ongoing-conduct semantics these documents
/// reject.
const HASH_PUBLISHED_DOCS: &[&str] = &["privacy-guarantees.md"];

/// Lowercase hex SHA-256 — the same whole-file-bytes hash
/// `release-tool attest` computes for `privacy_guarantees_doc_sha256`.
fn sha256_hex(bytes: &[u8]) -> String {
    use sha2::{Digest, Sha256};
    Sha256::digest(bytes)
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect()
}

pub struct BuildOptions {
    /// Repo root (the directory containing `www/` and `docs/`).
    pub root: PathBuf,
    /// Output directory; recreated on each build.
    pub out: PathBuf,
    /// Include pages/posts marked `draft = true`.
    pub include_drafts: bool,
}

pub struct BuildStats {
    pub pages: usize,
    pub posts: usize,
    pub docs: usize,
}

fn read_dir_sorted(dir: &Path) -> Result<Vec<PathBuf>, Error> {
    let mut entries: Vec<PathBuf> = fs::read_dir(dir)
        .map_err(|e| format!("reading {}: {e}", dir.display()))?
        .map(|entry| entry.map(|e| e.path()))
        .collect::<Result<_, _>>()?;
    entries.sort();
    Ok(entries)
}

fn load_page(path: &Path, kind: PageKind, route: String, source_dir: &str) -> Result<Page, Error> {
    let src = fs::read_to_string(path).map_err(|e| format!("reading {}: {e}", path.display()))?;
    let (matter, body) =
        split_front_matter(&src).map_err(|e| format!("{}: {e}", path.display()))?;
    let rendered =
        markdown::render(body, source_dir).map_err(|e| format!("{}: {e}", path.display()))?;
    let title = matter
        .title
        .or(rendered.first_heading)
        .ok_or_else(|| format!("{}: no title (front matter or # heading)", path.display()))?;
    let description = matter.description.or(match kind {
        PageKind::Post => rendered.first_paragraph.clone(),
        _ => None,
    });
    // Versioned legal documents publish their exact source bytes and the
    // SHA-256 of those bytes — the acceptance hash the server's
    // terms-acceptance gate polls and verifies.
    let (source_sha256, source_raw) = if matter.version.is_some() {
        (Some(sha256_hex(src.as_bytes())), Some(src.clone()))
    } else {
        (None, None)
    };
    let markdown_path = source_raw.as_ref().map(|_| format!("{route}source.md"));
    Ok(Page {
        kind,
        route,
        title,
        description,
        date: matter.date,
        draft: matter.draft,
        html: rendered.html,
        headings: rendered.headings,
        source_path: None,
        version: matter.version,
        required_from: matter.required_from,
        source_sha256,
        source_raw,
        markdown_path,
        summary: rendered.first_paragraph,
        images: rendered.images,
    })
}

fn write_page(
    out: &Path,
    page: &Page,
    docs_nav: Option<&[NavSection]>,
    has_blog: bool,
    has_feed: bool,
) -> Result<(), Error> {
    let rel = page.route.trim_matches('/');
    let dir = if rel.is_empty() {
        out.to_path_buf()
    } else {
        out.join(rel)
    };
    fs::create_dir_all(&dir)?;
    fs::write(
        dir.join("index.html"),
        layout(page, docs_nav, has_blog, has_feed),
    )?;
    if let Some(raw) = &page.source_raw {
        fs::write(dir.join("source.md"), raw)?;
    }
    Ok(())
}

/// `www/docs-nav.toml` — the docs sidebar structure. Each page entry is
/// `[path-relative-to-docs, sidebar-label]`.
#[derive(Deserialize)]
struct DocsNavFile {
    sections: Vec<DocsNavSection>,
}

#[derive(Deserialize)]
struct DocsNavSection {
    title: String,
    pages: Vec<(String, String)>,
}

/// Load and validate the docs nav: every entry must point at a real docs
/// page, and every docs page must appear exactly once — so the sidebar
/// can never silently drift from the docs tree.
fn load_docs_nav(www: &Path, doc_paths: &[String]) -> Result<Vec<NavSection>, Error> {
    let path = www.join("docs-nav.toml");
    let raw = fs::read_to_string(&path).map_err(|e| format!("reading {}: {e}", path.display()))?;
    let parsed: DocsNavFile =
        toml::from_str(&raw).map_err(|e| format!("{}: {e}", path.display()))?;

    let mut seen: Vec<&str> = Vec::new();
    for section in &parsed.sections {
        for (page, _) in &section.pages {
            if !doc_paths.iter().any(|p| p == page) {
                return Err(format!("docs-nav.toml lists {page}, which is not in docs/").into());
            }
            if seen.contains(&page.as_str()) {
                return Err(format!("docs-nav.toml lists {page} twice").into());
            }
            seen.push(page);
        }
    }
    let missing: Vec<&str> = doc_paths
        .iter()
        .map(String::as_str)
        .filter(|p| !seen.contains(p))
        .collect();
    if !missing.is_empty() {
        return Err(format!(
            "docs pages missing from www/docs-nav.toml: {} (every doc must appear in the sidebar)",
            missing.join(", ")
        )
        .into());
    }

    Ok(parsed
        .sections
        .into_iter()
        .map(|section| NavSection {
            title: section.title,
            pages: section
                .pages
                .into_iter()
                .map(|(path, label)| NavPage {
                    route: content::docs_route(&path),
                    doc: path,
                    label,
                })
                .collect(),
        })
        .collect())
}

fn copy_tree(from: &Path, to: &Path) -> Result<(), Error> {
    fs::create_dir_all(to)?;
    for path in read_dir_sorted(from)? {
        let name = path.file_name().expect("read_dir yields named entries");
        if path.is_dir() {
            copy_tree(&path, &to.join(name))?;
        } else {
            fs::copy(&path, to.join(name))?;
        }
    }
    Ok(())
}

/// Collect `.md` files under `docs/`, returning paths relative to it.
/// `docs/contributing/` holds internal contributor runbooks and stays on
/// GitHub rather than being published on the website.
fn collect_docs(dir: &Path, prefix: &str, into: &mut Vec<String>) -> Result<(), Error> {
    for path in read_dir_sorted(dir)? {
        let name = path
            .file_name()
            .expect("read_dir yields named entries")
            .to_string_lossy()
            .into_owned();
        if prefix.is_empty() && name == "contributing" {
            continue;
        }
        let rel = if prefix.is_empty() {
            name.clone()
        } else {
            format!("{prefix}/{name}")
        };
        if path.is_dir() {
            collect_docs(&path, &rel, into)?;
        } else if name.ends_with(".md") {
            into.push(rel);
        }
    }
    Ok(())
}

fn blog_index(posts: &[Page]) -> Page {
    let mut html = String::from("<h1>Blog</h1>\n<ul class=\"post-list\">\n");
    for post in posts {
        let date = post.date.as_deref().unwrap_or("");
        let snippet = post
            .description
            .as_deref()
            .map(|d| format!("<p>{}</p>", escape_html(d)))
            .unwrap_or_default();
        html.push_str(&format!(
            "<li><time datetime=\"{date}\">{human}</time><a href=\"{route}\">{title}</a>{snippet}</li>\n",
            date = escape_html(date),
            human = escape_html(&render::human_date(date)),
            route = escape_html(&post.route),
            title = escape_html(&post.title),
            snippet = snippet,
        ));
    }
    html.push_str("</ul>\n");
    Page {
        kind: PageKind::Page,
        route: "/blog/".into(),
        title: "Blog".into(),
        description: Some("Notes from the people building Eidola.".into()),
        date: None,
        draft: false,
        html,
        headings: Vec::new(),
        source_path: None,
        version: None,
        required_from: None,
        source_sha256: None,
        source_raw: None,
        markdown_path: None,
        summary: None,
        images: Vec::new(),
    }
}

fn atom_feed(posts: &[&Page]) -> String {
    let updated = posts
        .iter()
        .filter_map(|p| p.date.as_deref())
        .max()
        .unwrap_or("2026-01-01");
    let mut entries = String::new();
    for post in posts {
        let url = format!("{}{}", BASE_URL, post.route);
        let date = post.date.as_deref().unwrap_or(updated);
        entries.push_str(&format!(
            r#"<entry>
<title>{title}</title>
<link href="{url}"/>
<id>{url}</id>
<updated>{date}T00:00:00Z</updated>
<content type="html">{content}</content>
</entry>
"#,
            title = escape_html(&post.title),
            url = url,
            date = date,
            content = escape_html(&post.html),
        ));
    }
    format!(
        r#"<?xml version="1.0" encoding="utf-8"?>
<feed xmlns="http://www.w3.org/2005/Atom">
<title>Eidola blog</title>
<link href="{base}/blog/"/>
<link rel="self" href="{base}/blog/atom.xml"/>
<id>{base}/blog/</id>
<updated>{updated}T00:00:00Z</updated>
{entries}</feed>
"#,
        base = BASE_URL,
        updated = updated,
        entries = entries,
    )
}

/// A doc's markdown copy, served at its `docs/` path. The copies keep the
/// tree's layout, so a link from one doc to another resolves on the site
/// exactly as written; only a link to another repository file changes, to
/// its GitHub page, and a relative image to the site's copy of it, as on
/// the rendered page.
fn markdown_copy(src: &str, source_dir: &str) -> Result<String, String> {
    markdown::rewrite_source(src, &|dest, kind| {
        if kind == Dest::Image
            && let Some(path) = markdown::image_path(dest, source_dir)
        {
            return Some(markdown::image_url(dest, &path));
        }
        match markdown::resolve(dest, source_dir) {
            Target::Repo { path, fragment } => Some(markdown::github_blob(&path, &fragment)),
            _ => None,
        }
    })
}

/// A doc's markdown with every link absolute, for reading away from its own
/// URL (`llms-full.txt`): a doc becomes its markdown copy's URL, and a bare
/// fragment the same section of this doc's copy.
fn markdown_absolute(src: &str, source_dir: &str, rel: &str) -> Result<String, String> {
    markdown::rewrite_source(src, &|dest, kind| {
        if kind == Dest::Image
            && let Some(path) = markdown::image_path(dest, source_dir)
        {
            return Some(format!("{BASE_URL}{}", markdown::image_url(dest, &path)));
        }
        match markdown::resolve(dest, source_dir) {
            Target::Doc { rel, fragment } => Some(format!("{BASE_URL}/docs/{rel}{fragment}")),
            Target::Repo { path, fragment } => Some(markdown::github_blob(&path, &fragment)),
            Target::AsWritten if dest.starts_with('#') => {
                Some(format!("{BASE_URL}/docs/{rel}{dest}"))
            }
            Target::AsWritten if dest.starts_with('/') => Some(format!("{BASE_URL}{dest}")),
            Target::AsWritten => None,
        }
    })
}

/// One `llms.txt` list entry: a linked title and, when there is one, the
/// page's summary after a colon.
fn llms_entry(title: &str, url: &str, note: Option<&str>) -> String {
    match note {
        Some(note) => format!("- [{title}]({url}): {note}\n"),
        None => format!("- [{title}]({url})\n"),
    }
}

/// `/llms.txt` (the llmstxt.org convention): the site's summary, then the
/// docs as markdown in sidebar order, each with its first paragraph, then
/// the legal documents' sources.
fn llms_txt(
    home: Option<&Page>,
    nav: &[NavSection],
    doc_pages: &[Page],
    legal: &[&Page],
) -> String {
    let by_doc = |doc: &str| {
        doc_pages
            .iter()
            .find(|p| p.source_path.as_deref() == Some(&format!("docs/{doc}")))
    };
    let mut out = String::from("# Eidola\n\n");
    if let Some(description) = home.and_then(|h| h.description.as_deref()) {
        out.push_str(&format!("> {description}\n\n"));
    }
    out.push_str(&format!(
        "The documentation is below, one Markdown file per page; \
         [llms-full.txt]({BASE_URL}/llms-full.txt) has all of it in one file.\n"
    ));
    for section in nav {
        // The sidebar's untitled group takes its first entry's label.
        let title = match (section.title.as_str(), section.pages.first()) {
            ("", Some(first)) => first.label.as_str(),
            (title, _) => title,
        };
        out.push_str(&format!("\n## {title}\n\n"));
        for entry in &section.pages {
            let page = by_doc(&entry.doc);
            out.push_str(&llms_entry(
                page.map_or(entry.label.as_str(), |p| p.title.as_str()),
                &format!("{BASE_URL}/docs/{}", entry.doc),
                page.and_then(|p| p.summary.as_deref()),
            ));
        }
    }
    if !legal.is_empty() {
        out.push_str("\n## Legal\n\n");
        for page in legal {
            let Some(path) = &page.markdown_path else {
                continue;
            };
            out.push_str(&llms_entry(
                &page.title,
                &format!("{BASE_URL}{path}"),
                page.description.as_deref(),
            ));
        }
    }
    out
}

/// `/llms-full.txt`: every doc in sidebar order, links made absolute, each
/// introduced by the URL it is served at alone.
fn llms_full_txt(nav: &[NavSection], absolute: &[(String, String)]) -> String {
    let mut out = String::from(
        "# Eidola documentation\n\nEvery page of the documentation, in the order the site lists \
         them. Each begins after a rule, with the URL it is served at on its own.\n",
    );
    for entry in nav.iter().flat_map(|s| &s.pages) {
        let Some((_, body)) = absolute.iter().find(|(rel, _)| *rel == entry.doc) else {
            continue;
        };
        out.push_str(&format!(
            "\n---\n\nSource: {BASE_URL}/docs/{}\n\n{}",
            entry.doc,
            body.trim_end()
        ));
        out.push('\n');
    }
    out
}

fn sitemap(routes: &[String]) -> String {
    let mut xml = String::from(
        "<?xml version=\"1.0\" encoding=\"utf-8\"?>\n<urlset xmlns=\"http://www.sitemaps.org/schemas/sitemap/0.9\">\n",
    );
    for route in routes {
        xml.push_str(&format!("<url><loc>{BASE_URL}{route}</loc></url>\n"));
    }
    xml.push_str("</urlset>\n");
    xml
}

pub fn build(opts: &BuildOptions) -> Result<BuildStats, Error> {
    let www = opts.root.join("www");
    let docs = opts.root.join("docs");
    if !www.is_dir() || !docs.is_dir() {
        return Err(format!(
            "{} does not look like the repo root (missing www/ or docs/)",
            opts.root.display()
        )
        .into());
    }
    if opts.out.exists() {
        fs::remove_dir_all(&opts.out)?;
    }
    fs::create_dir_all(&opts.out)?;

    let mut routes: Vec<String> = Vec::new();
    let mut pages: Vec<Page> = Vec::new();

    // Standalone pages.
    for path in read_dir_sorted(&www.join("pages"))? {
        if path.extension().is_none_or(|e| e != "md") {
            continue;
        }
        let stem = path.file_stem().unwrap().to_string_lossy().into_owned();
        let (kind, route) = if stem == "index" {
            (PageKind::Home, "/".to_string())
        } else {
            (PageKind::Page, format!("/{stem}/"))
        };
        pages.push(load_page(&path, kind, route, "")?);
    }

    // Blog posts, newest first.
    let mut posts: Vec<Page> = Vec::new();
    let blog_dir = www.join("blog");
    if blog_dir.is_dir() {
        for path in read_dir_sorted(&blog_dir)? {
            if path.extension().is_none_or(|e| e != "md") {
                continue;
            }
            let stem = path.file_stem().unwrap().to_string_lossy().into_owned();
            let Some((date, slug)) = post_stem_parts(&stem) else {
                return Err(format!(
                    "{}: blog posts must be named YYYY-MM-DD-<slug>.md",
                    path.display()
                )
                .into());
            };
            let route = format!("/blog/{slug}/");
            let mut post = load_page(&path, PageKind::Post, route, "")?;
            if post.date.is_none() {
                post.date = Some(date.to_string());
            }
            posts.push(post);
        }
    }
    posts.retain(|p| opts.include_drafts || !p.draft);
    posts.sort_by(|a, b| b.date.cmp(&a.date));

    // Docs.
    let mut doc_paths = Vec::new();
    collect_docs(&docs, "", &mut doc_paths)?;
    let docs_nav = load_docs_nav(&www, &doc_paths)?;
    let mut doc_pages: Vec<Page> = Vec::new();
    // Each doc's markdown copy, by its path relative to `docs/`.
    let mut doc_markdown: Vec<(String, String)> = Vec::new();
    // The same docs with every link absolute, for `llms-full.txt`.
    let mut doc_markdown_absolute: Vec<(String, String)> = Vec::new();
    for rel in &doc_paths {
        let route = content::docs_route(rel);
        let source_dir = match rel.rsplit_once('/') {
            Some((dir, _)) => format!("docs/{dir}"),
            None => "docs".to_string(),
        };
        let mut page = load_page(&docs.join(rel), PageKind::Doc, route, &source_dir)?;
        page.source_path = Some(format!("docs/{rel}"));
        page.markdown_path = Some(format!("/docs/{rel}"));
        let src =
            fs::read_to_string(docs.join(rel)).map_err(|e| format!("reading docs/{rel}: {e}"))?;
        let copy = markdown_copy(&src, &source_dir).map_err(|e| format!("docs/{rel}: {e}"))?;
        if HASH_PUBLISHED_DOCS.contains(&rel.as_str()) {
            if copy != src {
                return Err(format!(
                    "docs/{rel} is published byte for byte, because its hash is its version, \
                     so it may link only to docs the site serves: a link to any other \
                     repository file would have to be rewritten in the copy"
                )
                .into());
            }
            page.source_sha256 = Some(sha256_hex(src.as_bytes()));
            page.source_raw = Some(src.clone());
        }
        let absolute =
            markdown_absolute(&src, &source_dir, rel).map_err(|e| format!("docs/{rel}: {e}"))?;
        doc_markdown.push((rel.clone(), copy));
        doc_markdown_absolute.push((rel.clone(), absolute));
        doc_pages.push(page);
    }

    pages.retain(|p| opts.include_drafts || !p.draft);
    // Only what a published page shows is published: a draft left out
    // takes its images with it.
    let images: BTreeSet<&String> = pages
        .iter()
        .chain(&posts)
        .chain(&doc_pages)
        .flat_map(|p| &p.images)
        .collect();

    let published_posts: Vec<&Page> = posts.iter().filter(|p| !p.draft).collect();
    let has_blog = !posts.is_empty();
    let has_feed = !published_posts.is_empty();

    // Write everything.
    let stats = BuildStats {
        pages: pages.len(),
        posts: posts.len(),
        docs: doc_pages.len(),
    };
    for page in &pages {
        write_page(&opts.out, page, None, has_blog, has_feed)?;
        routes.push(page.route.clone());
    }
    if has_blog {
        let index = blog_index(&posts);
        write_page(&opts.out, &index, None, has_blog, has_feed)?;
        routes.push(index.route.clone());
    }
    for post in &posts {
        write_page(&opts.out, post, None, has_blog, has_feed)?;
        if !post.draft {
            routes.push(post.route.clone());
        }
    }
    for page in &doc_pages {
        write_page(&opts.out, page, Some(&docs_nav), has_blog, has_feed)?;
        routes.push(page.route.clone());
    }
    // The docs as markdown, at their paths under `docs/`, and the two
    // files that list them for language models.
    for (rel, copy) in &doc_markdown {
        let path = opts.out.join("docs").join(rel);
        fs::create_dir_all(path.parent().expect("a doc path has a parent"))?;
        fs::write(path, copy)?;
    }
    let legal: Vec<&Page> = pages.iter().filter(|p| p.version.is_some()).collect();
    fs::write(
        opts.out.join("llms.txt"),
        llms_txt(
            pages.iter().find(|p| p.kind == PageKind::Home),
            &docs_nav,
            &doc_pages,
            &legal,
        ),
    )?;
    fs::write(
        opts.out.join("llms-full.txt"),
        llms_full_txt(&docs_nav, &doc_markdown_absolute),
    )?;

    if has_feed {
        fs::create_dir_all(opts.out.join("blog"))?;
        fs::write(opts.out.join("blog/atom.xml"), atom_feed(&published_posts))?;
    }

    routes.sort();
    fs::write(opts.out.join("sitemap.xml"), sitemap(&routes))?;

    // The KaTeX faces math is set in, and their licence and notice.
    let katex = opts.out.join("assets/fonts/katex");
    fs::create_dir_all(&katex)?;
    for name in math::FONT_FILES
        .iter()
        .chain(&["OFL.txt", "FONT_NOTICE.txt"])
    {
        let bytes = math::font_bytes(name).ok_or_else(|| format!("KaTeX font {name} missing"))?;
        fs::write(katex.join(name), bytes)?;
    }

    // The images pages show from the repo, published where their pages
    // point (`markdown::MEDIA_ROUTE`). One that is not there fails the
    // build, as a missing nav entry does, rather than a broken picture.
    for image in &images {
        let from = opts.root.join(image);
        if image.split('/').any(|seg| seg == "..") || !from.is_file() {
            return Err(
                format!("an image points at {image}, which is not a file in the repo").into(),
            );
        }
        let to = opts
            .out
            .join(markdown::MEDIA_ROUTE.trim_matches('/'))
            .join(image);
        if let Some(dir) = to.parent() {
            fs::create_dir_all(dir)?;
        }
        fs::copy(&from, &to)?;
    }

    // Static assets: root files at /, the rest under /assets/.
    let static_dir = www.join("static");
    let assets = opts.out.join("assets");
    fs::create_dir_all(&assets)?;
    for path in read_dir_sorted(&static_dir)? {
        let name = path
            .file_name()
            .expect("read_dir yields named entries")
            .to_string_lossy()
            .into_owned();
        if path.is_dir() {
            copy_tree(&path, &assets.join(&name))?;
        } else if ROOT_STATIC.contains(&name.as_str()) {
            fs::copy(&path, opts.out.join(&name))?;
        } else {
            fs::copy(&path, assets.join(&name))?;
        }
    }

    // The generated circadian palette stylesheet.
    fs::write(assets.join("circadian.css"), circadian::stylesheet())?;

    Ok(stats)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_markdown_copy_shows_the_sites_image_and_links_the_repo_file() {
        let src = "![fig](assets/fig.png) and [the file](assets/fig.png)\n";
        assert_eq!(
            markdown_copy(src, "docs/guide").unwrap(),
            "![fig](/media/docs/guide/assets/fig.png) and \
             [the file](https://github.com/eidola-ai/eidola/blob/main/docs/guide/assets/fig.png)\n"
        );
        assert_eq!(
            markdown_copy("![v](d.svg#svgView(viewBox(0,0,1,1)))\n", "docs").unwrap(),
            "![v](/media/docs/d.svg#svgView(viewBox(0,0,1,1)))\n",
            "an image's fragment stays with it"
        );
        let src_ref = "![fig][f] and [the file][f]\n\n[f]: assets/fig.png\n";
        assert_eq!(
            markdown_copy(src_ref, "docs/guide").unwrap(),
            "![fig][f] and [the file][f]\n\n[f]: /media/docs/guide/assets/fig.png\n",
            "a definition an image uses is the image's"
        );
        assert!(
            markdown_absolute(src, "docs/guide", "guide/x.md")
                .unwrap()
                .starts_with(&format!(
                    "![fig]({BASE_URL}/media/docs/guide/assets/fig.png)"
                ))
        );
    }
}
