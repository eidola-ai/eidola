# eidola-www — static-site generator

Pure-Rust SSG (`pulldown-cmark`, `merman`, RaTeX) for `www.eidola.ai`. Renders `www/` and **`docs/` directly** (excluding `docs/contributing/`), plus raw markdown at `/docs/...`, `/llms.txt`, and `/llms-full.txt`.

## Non-obvious constraints

- **Docs nav:** adding/removing a doc requires updating `www/docs-nav.toml` or the build fails.
- **Flat Stripe routes:** `www/pages/payment-complete.md`, `www/pages/payment-canceled.md`, and `www/pages/billing.md` are flat routes pinned in `crates/eidola-server-gateway/src/account.rs` — never rename/remove without updating the gateway.
- **Legal docs:** exact bytes publish at `/terms/source.md` and `/privacy/source.md`, which the account service polls. `required_from = "YYYY-MM-DD"` gives existing accounts until that date to accept a version; read `crates/eidola-server-accounts/AGENTS.md` before publishing one.
- **Hash-versioned docs:** `HASH_PUBLISHED_DOCS` in `src/lib.rs` (e.g. `docs/privacy-guarantees.md`) omit `version` front matter and may link only to site-served docs (rewrites fail the build).
- **Mermaid (`src/diagram.rs`):** flowcharts only, compiled to themed SVG. Build fails without `accTitle:`/`accDescr:`, valid `click` targets, or **a heading matching every labelled line**. Use `class`, never `linkStyle`.
- **CSP & rendering:** `style-src 'self'` forbids inline `style` attributes (use CSS classes). Raw HTML renders as text (comments dropped).
- **Math & media:** `src/math.rs` compiles math via RaTeX; relative images publish under `/media/<repo path>` (missing images fail the build).
- **Theme:** `src/circadian.rs` repeats the app palette in `crates/eidola-theme/src/lib.rs`; that crate's tests fail when the two differ.
- **Brand:** `www/static/favicon.svg` and `www/static/apple-touch-icon.png` come from `just update-brand` (`brand/AGENTS.md`); never hand-edit. Header `Eidola` wordmark stays text.

## Build and serve

```sh
just build www          # static build to target/www
just run www            # serve 127.0.0.1:8000 with drafts + rebuild-on-change
cargo test -p eidola-www
```

Deployed via `.github/workflows/website.yml`.
