# eidola-notepad — Agent Development Guide

Personal macOS markdown editor (one window per file) sharing `gpui-markdown-editor` and `eidola-gui`'s writing surface. **Not** part of the product or release artifacts — no account, backend, `AppCore`, or DB lock.

## Visuals & appearance

- Reuses theme, prose style, page geometry, titlebar, scrollbar, and `chrome::themed_root` from `eidola-gui` (GPL-3.0-only).
- Reads Eidola's `config.toml` read-only on activation (no DB lock); View ▸ Zoom is session-local.
- Sets `set_image_base_dir` to the document folder and restores `ImageSources::Any` after `theme::install`; image files load only through its bounded, non-blocking reader (`image_file::IMAGE_FILES`, the editor's `ImageFiles` hook).

## Document & app invariants (`src/document.rs`, `src/file.rs`, `src/lib.rs`)

- **Format round-trip:** `file::decode` strips BOM, CRLF/CR, and trailing newline into `Format`; `file::encode` restores them byte-for-byte. Non-UTF-8 files are refused.
- **Atomic saves:** Serialized writes use an exclusive sibling temp file (preserving mode/group), refuse ACLs/probe failures, write through symlinks, and rename atomically. Save As appends `.md` and prompts on collision.
- **Dirty & close:** Dirty is `buffer != saved_text`. Close paths use `review_unsaved`; ⌘Q loops dirty windows (Dock Quit / logout bypasses menu).
- **External changes & edit rules:** Activation checks mtime (silent reload if clean, prompt if dirty). First edit promotes lone mid-paragraph newlines (byte-0 frontmatter exempt).
- **Launch & menus:** Launch `on_open_urls` **must run in a spawned `update`**, never bare `run`. Follow `eidola-gui` menu rules (`bind_keys` before `set_menus`, `"Window"` menu, clipboard `os_action`s)
- **Accessibility:** The editor owns the document's text-field node (`MarkdownEditor::accessible`); its wrapper is `probe_bounds` only, or the text is read twice.

## Build & test

- `just build notepad` / `just run notepad` — build, bundle dev `.app` (`scripts/package-notepad-app.sh`), and open.
- `cargo test -p eidola-notepad` — unit, `tests/behavior.rs`, `tests/app.rs`.
- `EIDOLA_RUN_VISUAL_TESTS=1 cargo test -p eidola-notepad --test visual` — local macOS snapshots.
