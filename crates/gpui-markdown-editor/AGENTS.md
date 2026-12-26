# gpui-markdown-editor — Agent Development Guide

Synchronous WYSIWYG markdown editor widget shared by `crates/eidola-gui`, `crates/eidola-notepad`, and mobile wasm32. Keep free of Eidola symbols, async code, and I/O.

## Core goals & constraints

- **Valid CommonMark, single document:** Preserves CommonMark (plus `\n\n` breaks) across nested containers and inert leaves (fences, math, frontmatter, tables); delimiters hide outside cursor and reveal dimmed inside.
- **Pixel-fidelity with chat rendering:** `eidola-gui` renders posts in `disabled` mode and composes in editable mode; both must match pixel-for-pixel.
- **Read-only dispatch:** `disabled` routes strictly through `update::update_readonly` (skips `enforce_invariants`) so read-only buffers never mutate under host sync.
- **Wasm32 & pins:** Library compiles on `wasm32` (`gpui_platform` is native/demo-only). Pin `gpui*`/`gpui-component` in exact `=` lockstep with `crates/eidola-gui`; `pulldown-cmark` tracks `eidola-ai/pulldown-cmark` (`eidola`).

## Architecture & host seams

- **Pipeline:** `EditorState + EditorEvent → update() → parse() → render() → BlockElement` (one `Element` per block, per-line `display_to_source` maps).
- **State / element (`src/editor.rs`):** `MarkdownEditorState` entity (`Focusable`, `EntityInputHandler`, `EventEmitter`, `ShapeCache`) vs ephemeral `MarkdownEditor`; call `gpui_markdown_editor::init(cx)` at startup.
- **Scroll, IME & perf:** No internal vertical scroll (hosts query `content_height()`, `caret_content_y()`, `content_y_for_offset()`, `reveal_offset_horizontally()`). Wait until `!is_composing()` before acting on buffer meaning (`end_composition` emits final `Change`). Use `BlockIndex` + `LineGlyphs` (no per-byte walks); new layout inputs must join `ShapeCache`'s key and `MarkdownStyle::eq_ignoring_heading_fns`.

## Key invariants

- **Container chain (`src/analysis.rs`, `src/render.rs`):** `RenderBlock::containers` is outermost-first; use `analysis.rs` helpers (`chain_continuation_prefix`, `chain_outer_prefix_bytes`, `chain_pair_shape`) instead of hand-rolling prefixes, and preserve `render::render` post-pass order.
- **Delimiter atomicity & forbidden positions (`src/embed.rs`, `src/table.rs`):** Hidden chrome (blockquote middle lines, table pipes, mapped `{{ embed N }}` blocks) marks interior offsets **forbidden** (`is_forbidden_position_with`), snapping carets/clicks and deleting atomically. Broken tables use parser-history `TableGuard`, never heuristics.
- **Inert highlights (`src/highlight.rs`):** `HighlightLayers` (`Base`/`Overlay`/`Accent`) live on `MarkdownEditorState`, never `EditorState` — invisible to `value()`, copy, `update()`, and canonicalization, with no forbidden positions or `Change`. Only plain `Base` clicks fire `on_highlight_click`.
- **Accessibility (`src/accessibility.rs`):** Opt-in per frame via `MarkdownEditor::accessible`; text still streaming opts in as `growing`, or every token is a change to report. What is read is what is shown, taken from `RenderBlock`s and laid-out lines, never from the markdown. A construct that draws in place of its bytes needs a reading there. Take roles from `accessibility::roles`: `Role::Heading` and `Role::Table` read as nothing on macOS.
- **CJK emphasis dots (`src/cjk.rs`):** `*emphasis*` on CJK paints 着重号 dots instead of italic. Mixed-script runs split into Latin (italic) and CJK (upright + dots) via `is_cjk_script` (split, includes punctuation) and `takes_emphasis_dot` (alphanumeric only); compiled into `crates/eidola-www`.
- **Clipboard (`src/update.rs`):** Normalize CRLF/CR → LF, then route `InsertText`, `Paste { text, internal }` (`CLIPBOARD_SENTINEL` marks internal copies; external pastes widen verbatim fences or canonicalize/pad/prefix), and `PastePlain`. Pair `perform` with `can_perform`; defer reading the editor inside `on_context_menu`.
- **Theme override survival (`src/style.rs`):** Declare every theme color once in `theme_colors!`. Builders record overrides surviving theme flips; direct field writes do not.

## Testing & commands

- `cargo test -p gpui-markdown-editor` — CI behavior gate (`tests/behavior.rs`, `tests/readonly.rs`, `tests/table.rs`, `tests/embed.rs`, `tests/highlight.rs`, `tests/links.rs`, `tests/accessibility.rs`).
- `EIDOLA_RUN_VISUAL_TESTS=1 cargo test -p gpui-markdown-editor --test visual` — local macOS snapshots (`UPDATE_SNAPSHOTS=1`, `VISUAL_FILTER=<substr>`; add `-p eidola-gui --tests` without `metal` CLI).
- `cargo run -p gpui-markdown-editor --bin demo` — standalone demo.
