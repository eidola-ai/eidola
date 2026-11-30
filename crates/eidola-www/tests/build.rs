//! End-to-end build test against the real repo content: builds the actual
//! site into a temp dir and asserts the structural invariants (routes,
//! link rewriting, assets). Content-only regressions are also caught in
//! CI by the website workflow's validating build.

use std::fs;
use std::path::{Path, PathBuf};

use eidola_www::{BuildOptions, build};

fn repo_root() -> PathBuf {
    // crates/eidola-www -> repo root
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .ancestors()
        .nth(2)
        .expect("workspace layout")
        .to_path_buf()
}

fn out_dir(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("eidola-www-test-{name}-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    dir
}

fn read(out: &Path, rel: &str) -> String {
    fs::read_to_string(out.join(rel)).unwrap_or_else(|e| panic!("missing {rel} in built site: {e}"))
}

#[test]
fn builds_the_real_site() {
    let out = out_dir("real");
    let stats = build(&BuildOptions {
        root: repo_root(),
        out: out.clone(),
        include_drafts: false,
    })
    .expect("site builds");

    // The three content sources all produced pages.
    assert!(stats.pages >= 3, "home + privacy + terms");
    assert!(stats.docs >= 10, "the docs tree");

    // Home page.
    let home = read(&out, "index.html");
    assert!(home.contains("<title>Eidola</title>"));
    assert!(home.contains("Intelligence should be intimate"));
    assert!(home.contains("/assets/circadian.css"));
    assert!(home.contains("class=\"prose home\""));

    // Legal documents: versioned, with the acceptance identity published
    // three ways — meta tags, the visible version line, and the exact
    // source bytes at <route>/source.md (the artifact the server's
    // terms-acceptance poller fetches and hashes).
    for (page, src) in [
        ("terms", "www/pages/terms.md"),
        ("privacy", "www/pages/privacy.md"),
    ] {
        let html = read(&out, &format!("{page}/index.html"));
        let source = read(&out, &format!("{page}/source.md"));
        let repo_bytes = fs::read_to_string(repo_root().join(src)).unwrap();
        assert_eq!(
            source, repo_bytes,
            "{page}/source.md must be byte-identical to {src}"
        );
        use sha2::{Digest, Sha256};
        let hash: String = Sha256::digest(repo_bytes.as_bytes())
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect();
        assert!(
            html.contains(&format!(
                "<meta name=\"eidola:source-sha256\" content=\"{hash}\">"
            )),
            "{page} page must carry the source hash of {src}"
        );
        assert!(html.contains("<meta name=\"eidola:version\" content=\""));
        assert!(html.contains("class=\"byline doc-version\""));
        assert!(html.contains("<a href=\"source.md\">source</a>"));
    }
    assert!(read(&out, "privacy/index.html").contains("Privacy policy"));
    assert!(read(&out, "terms/index.html").contains("Terms of service"));

    // Hash-versioned docs (HASH_PUBLISHED_DOCS): privacy-guarantees
    // publishes its exact source bytes and their SHA-256 — the same
    // whole-file hash `release-tool attest` signs — with no version
    // number, plus a history link for reaching release-pinned copies.
    {
        let html = read(&out, "docs/privacy-guarantees/index.html");
        let source = read(&out, "docs/privacy-guarantees/source.md");
        let repo_bytes =
            fs::read_to_string(repo_root().join("docs/privacy-guarantees.md")).unwrap();
        assert_eq!(
            source, repo_bytes,
            "docs/privacy-guarantees/source.md must be byte-identical to docs/privacy-guarantees.md"
        );
        use sha2::{Digest, Sha256};
        let hash: String = Sha256::digest(repo_bytes.as_bytes())
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect();
        assert!(html.contains(&format!(
            "<meta name=\"eidola:source-sha256\" content=\"{hash}\">"
        )));
        assert!(!html.contains("eidola:version"));
        assert!(html.contains(&format!(
            "Versioned by content hash · sha256 <code>{hash}</code> · \
             <a href=\"/docs/privacy-guarantees.md\">source</a>"
        )));
        // The markdown copy at the doc's own path is the same bytes, and
        // there its links to other docs resolve.
        assert_eq!(read(&out, "docs/privacy-guarantees.md"), repo_bytes);
        assert!(html.contains(
            "<a href=\"https://github.com/eidola-ai/eidola/commits/main/docs/privacy-guarantees.md\">history</a>"
        ));
    }

    // Docs: index + a nested page, with .md links rewritten to routes and
    // out-of-docs (including docs/contributing/) links rewritten to GitHub.
    let docs_index = read(&out, "docs/index.html");
    assert!(docs_index.contains("href=\"/docs/paradigm/\""));
    assert!(docs_index.contains("https://github.com/eidola-ai/eidola/blob/main/README.md"));
    assert!(
        docs_index
            .contains("https://github.com/eidola-ai/eidola/blob/main/docs/contributing/README.md")
    );
    assert!(!out.join("docs/contributing/index.html").exists());
    assert!(out.join("docs/guide/getting-started/index.html").exists());

    // Docs sidebar: on every docs page (both renderings), current page
    // marked, driven by www/docs-nav.toml — and never on non-doc pages.
    let architecture = read(&out, "docs/architecture/index.html");
    assert!(architecture.contains("class=\"docs-sidebar\""));
    assert!(architecture.contains("class=\"docs-nav-inline\""));
    assert!(
        architecture
            .contains("<a href=\"/docs/architecture/\" aria-current=\"page\">Architecture</a>")
    );
    assert!(architecture.contains("<p class=\"docs-nav-title\">Start here</p>"));
    assert!(architecture.contains("<p class=\"docs-nav-title\">User guide</p>"));
    assert!(docs_index.contains("<a href=\"/docs/\" aria-current=\"page\">Overview</a>"));
    assert!(!home.contains("docs-sidebar"));

    // In-page ToC: on structured docs (entries link the generated
    // heading ids), never on plain pages like privacy.
    let releases = read(&out, "docs/releases/index.html");
    assert!(releases.contains("class=\"toc\""));
    assert!(releases.contains("<a href=\"#the-compiled-in-trust-root\">"));
    assert!(releases.contains("class=\"toc-h1\""));
    assert!(releases.contains("/assets/toc.js"));
    assert!(!read(&out, "privacy/index.html").contains("class=\"toc\""));
    assert!(read(&out, "assets/toc.js").contains("aria-current"));

    // A mermaid block is drawn as an inline SVG: its lines link to the
    // page's own sections and its nodes through the page's link rewriting,
    // and the source block itself is gone.
    assert!(architecture.contains("<figure class=\"diagram\"><svg"));
    assert!(architecture.contains("<a href=\"#chat\">"));
    assert!(architecture.contains("<h4 id=\"chat\">"));
    assert!(architecture.contains("<a href=\"#the-gateway\"><title>Gateway</title>"));
    assert!(!architecture.contains("language-mermaid"));

    // Every docs page carries an edit link to its own source; nothing
    // else does.
    assert!(
        architecture.contains("https://github.com/eidola-ai/eidola/edit/main/docs/architecture.md")
    );
    assert!(
        read(&out, "docs/guide/getting-started/index.html")
            .contains("edit/main/docs/guide/getting-started.md")
    );
    assert!(!home.contains("page-edit"));
    assert!(!read(&out, "privacy/index.html").contains("page-edit"));

    // Every doc is published as markdown at its path under docs/, linked
    // from its page's head. Links between docs stay as written (the
    // copies keep the tree's layout, so they resolve); a link to any other
    // repository file becomes its GitHub page, as on the rendered page.
    // Docs without such a link are their source byte for byte.
    let docs_md = read(&out, "docs/README.md");
    assert!(docs_md.contains("](paradigm.md)"));
    assert!(docs_md.contains("](https://github.com/eidola-ai/eidola/blob/main/README.md)"));
    assert!(
        docs_md.contains(
            "](https://github.com/eidola-ai/eidola/blob/main/docs/contributing/README.md)"
        )
    );
    assert!(!docs_md.contains("](../"));
    assert!(
        docs_index
            .contains("<link rel=\"alternate\" type=\"text/markdown\" href=\"/docs/README.md\">")
    );
    assert_eq!(
        read(&out, "docs/guide/local-models.md"),
        fs::read_to_string(repo_root().join("docs/guide/local-models.md")).unwrap()
    );
    let architecture_md = read(&out, "docs/architecture.md");
    assert!(architecture_md.contains("```mermaid"));
    assert!(architecture_md.contains("click pg \"anonymous-credits.md#"));
    assert!(
        read(&out, "terms/index.html")
            .contains("<link rel=\"alternate\" type=\"text/markdown\" href=\"/terms/source.md\">")
    );
    assert!(!home.contains("text/markdown"));

    // llms.txt lists every doc's markdown in sidebar order, then the legal
    // sources; llms-full.txt holds every doc with its links made absolute.
    let llms = read(&out, "llms.txt");
    assert!(llms.starts_with("# Eidola\n\n> "));
    assert!(llms.contains("\n## Start here\n"));
    assert!(llms.contains("(https://www.eidola.ai/docs/guide/getting-started.md): "));
    assert!(llms.contains("(https://www.eidola.ai/terms/source.md)"));
    assert!(llms.find("/docs/paradigm.md").unwrap() < llms.find("/docs/architecture.md").unwrap());
    let full = read(&out, "llms-full.txt");
    assert_eq!(
        full.matches("\nSource: https://www.eidola.ai/docs/")
            .count(),
        stats.docs
    );
    assert!(full.contains("](https://www.eidola.ai/docs/paradigm.md)"));
    assert!(full.contains("](https://www.eidola.ai/docs/architecture.md#"));
    assert!(!full.contains("](../"));
    assert!(!full.contains("](#"));

    // Blog: with no published posts the index, feed, and chrome are
    // omitted; the draft example post must not publish.
    assert!(!out.join("blog/index.html").exists());
    assert!(!out.join("blog/atom.xml").exists());
    assert!(!out.join("blog/example-post/index.html").exists());
    assert!(!home.contains("href=\"/blog/\""));
    assert!(!home.contains("atom.xml"));

    // Assets: generated palette css, handwritten css, runtime js, fonts,
    // root-level static files.
    let palette = read(&out, "assets/circadian.css");
    assert!(palette.contains(":root[data-palette=\"night-warm\"]"));
    assert!(read(&out, "assets/site.css").contains("Newsreader"));
    assert!(read(&out, "assets/circadian.js").contains("canonicalHour"));
    assert!(read(&out, "assets/zones.js").contains("America/Los_Angeles"));
    assert!(out.join("assets/fonts/newsreader-latin.woff2").exists());
    assert!(out.join("robots.txt").exists());
    assert!(out.join("favicon.svg").exists());
    assert!(out.join("apple-touch-icon.png").exists());

    // Sitemap covers the key routes, and omits the unpublished blog.
    let sitemap = read(&out, "sitemap.xml");
    for route in [
        "/",
        "/docs/architecture/",
        "/docs/guide/getting-started/",
        "/privacy/",
        "/terms/",
    ] {
        assert!(
            sitemap.contains(&format!("<loc>https://www.eidola.ai{route}</loc>")),
            "sitemap missing {route}"
        );
    }
    assert!(!sitemap.contains("/blog/"));

    fs::remove_dir_all(&out).ok();
}

#[test]
fn drafts_are_included_when_requested() {
    let out = out_dir("drafts");
    build(&BuildOptions {
        root: repo_root(),
        out: out.clone(),
        include_drafts: true,
    })
    .expect("site builds");

    let post = read(&out, "blog/example-post/index.html");
    assert!(post.contains("draft-notice"));
    // Drafts render on the index (so they can be found) but never enter
    // the feed or sitemap. With no published posts the feed is omitted.
    let blog = read(&out, "blog/index.html");
    assert!(blog.contains("example-post"));
    assert!(read(&out, "sitemap.xml").contains("/blog/"));
    assert!(!out.join("blog/atom.xml").exists());
    assert!(!read(&out, "sitemap.xml").contains("example-post"));
    assert!(read(&out, "index.html").contains("href=\"/blog/\""));
    assert!(!read(&out, "index.html").contains("atom.xml"));

    fs::remove_dir_all(&out).ok();
}

fn copy_dir(from: &Path, to: &Path) {
    fs::create_dir_all(to).unwrap();
    for entry in fs::read_dir(from).unwrap() {
        let path = entry.unwrap().path();
        let dest = to.join(path.file_name().unwrap());
        if path.is_dir() {
            copy_dir(&path, &dest);
        } else {
            fs::copy(&path, &dest).unwrap();
        }
    }
}

#[test]
fn a_hash_published_doc_may_not_link_outside_the_served_docs() {
    // Its markdown is served byte for byte, so a link the copy would have
    // to rewrite fails the build instead of shipping broken or altered.
    let root = out_dir("hash-link-root");
    copy_dir(&repo_root().join("www"), &root.join("www"));
    copy_dir(&repo_root().join("docs"), &root.join("docs"));
    let doc = root.join("docs/privacy-guarantees.md");
    let mut src = fs::read_to_string(&doc).unwrap();
    src.push_str("\nSee [the script](../scripts/weights-hash.py).\n");
    fs::write(&doc, src).unwrap();

    let out = out_dir("hash-link-out");
    let err = build(&BuildOptions {
        root: root.clone(),
        out: out.clone(),
        include_drafts: false,
    })
    .err()
    .expect("the build refuses");
    assert!(
        err.to_string()
            .contains("docs/privacy-guarantees.md is published byte for byte"),
        "{err}"
    );
    fs::remove_dir_all(&root).ok();
    fs::remove_dir_all(&out).ok();
}

#[test]
fn a_draft_left_out_takes_its_images_with_it() {
    let root = out_dir("draft-image-root");
    copy_dir(&repo_root().join("www"), &root.join("www"));
    copy_dir(&repo_root().join("docs"), &root.join("docs"));
    // A page in `www/pages/` names repo paths from the root.
    fs::write(root.join("kept.png"), b"png").unwrap();
    fs::write(
        root.join("www/pages/unfinished.md"),
        "+++\ntitle = \"Unfinished\"\ndraft = true\n+++\n\n\
         ![kept](kept.png) ![not yet](not-yet.png)\n",
    )
    .unwrap();

    let out = out_dir("draft-image-out");
    build(&BuildOptions {
        root: root.clone(),
        out: out.clone(),
        include_drafts: false,
    })
    .expect("a draft's missing image does not stop the published site");
    assert!(!out.join("media/kept.png").exists());

    let err = build(&BuildOptions {
        root: root.clone(),
        out: out.clone(),
        include_drafts: true,
    })
    .err()
    .expect("with drafts, the missing image fails the build");
    assert!(err.to_string().contains("not-yet.png"), "{err}");
    fs::remove_dir_all(&root).ok();
    fs::remove_dir_all(&out).ok();
}
