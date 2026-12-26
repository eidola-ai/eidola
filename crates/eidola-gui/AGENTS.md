# crates/eidola-gui — gpui-based Eidola

Native gpui client. Read root `AGENTS.md`, `crates/eidola-app-core/AGENTS.md`, and **`crates/eidola-gui/STATE.md` first** (state/async doctrine).

## Store / view boundary

- Views never call `AppCore` directly; they observe `../eidola-gui-common/src/stores/` (`Stores` in `AppGlobal`) and call store methods (`../eidola-gui-common/src/bridge.rs`).
- `stores::install_bus_bridge` is the one sanctioned `.detach()` for domain plumbing (`BusBridge::quiesce()` stops dispatch on quit); `theme::wire_config`'s clock is the other app-lifetime task.
- **Mandatory `gpui_component::Root`:** Wrap every window root (`chrome::themed_root`) before `cx.open_window`; `gpui_component::Input` panics without it.
- Utility windows are `AppGlobal` singletons; space windows are lenses over shared `Entity<Space>`.

## SpaceView (`../eidola-gui-common/src/space_view/`)

- Recursively nested scrollers (vertical root→leaf, horizontal branch snap) + minimap, composer, find bar, inspector.
- **Virtualization & height cache (`layout.rs`):** Only viewport ± `VIRT_MARGIN` posts mount `MarkdownEditor`; cache keys on `(body_width, font_scale)`, not raw width; compact settled posts reserve action-row height.
- **Warm pass:** `warm_remaining` briefly mounts unmeasured on-path posts for prepaint measurement (never off-branch siblings).
- **Identity & motion:** `PostData::item_id` forwards drafts/focus across edited action IDs. Programmatic jumps use `PageGlide`; gestures/keyboard nav cancel glides.

## App lifecycle, IPC & proxy (`src/lifecycle.rs`, `src/ipc.rs`, `../eidola-gui-common/src/proxy.rs`)

- **macOS two-tier quit:** Stays `Regular` at zero windows (⌘N works). **⌘Q** retires to `Accessory` (deferred close; keeps status item, stores, engines, IPC, proxy alive); **Status menu ▸ Quit** (`QuitApp`) runs full shutdown. `base_window_options` restores `Regular` on open.
- **Linux:** Windowed launches quit on last window (no tray); long-lived mode is `--windowless` (`SIGTERM`/`SIGINT` → `cx.quit()`).
- **Ordered shutdown (`install_shutdown`):** One `on_app_quit` hook: close IPC + proxy → `BusBridge::quiesce()` → `AppCore::shutdown_engines()` (live registry) → yield.
- **IPC (`src/ipc.rs`) & local proxy (`src/proxy.rs`):** Both survive retire and latch closed before aborting on full shutdown (`0600` `<data_dir>/eidola.sock`, same-uid creds, cap 8; TCP proxy, API-key auth, cap 32, reconciled by parsed `SocketAddr` for IPv6).

## Theme — Circadian (`src/theme.rs`, `crates/eidola-theme`)

- Shared palettes (Day `#ffffff`, Night `#15191e`, solar tints), schedule, and `prose_style` live in wasm-compatible `crates/eidola-theme`; `src/solar.rs` reads tzdb.
- Six static Newsreader TTFs (gpui macOS ignores variable-font weight axes). `theme::install` sets `ImageSources::EmbeddedOnly`.
- `font_scale` scales `UI_FONT_SIZE` and `prose_style`; single-line `Input`s need `.py(theme::INPUT_PY)`.
- `apply` syncs `NSAppearance`; `observe_window_appearance` defers a tick for GNOME portal `RefCell` safety.

## Localization (`../eidola-gui-common/locales/`, `../eidola-gui-common/build.rs`, `crates/eidola-i18n`)

- **Compile-time Fluent only — never runtime-loaded.** The shared crate's `build.rs` embeds its `locales/<tag>/*.ftl` as typed `i18n::msg::*` accessors (security boundary: binary hash is trust root).
- `eidola-i18n` validates FTL, canonical tags, IDs, variables, cycles, and Fluent's 100-placeable limit; `-fixed-` terms cannot be overridden.
- Every message ships in every locale: `# untranslated: <reason>` in the English comment is the only exception. `tests/ui/hardcoded_strings.rs` refuses English in app source unless `// not localized: <reason>` marks it; figures, dates, relative times, and lists go through `i18n::fmt`.
- **Errors:** stores and views hold the typed `AppError`; render words it with `error_copy::text` (`crates/eidola-gui-common/src/error_copy.rs`), never `to_string()`.

## macOS UX & `.app` bundling

- **Init order (`src/lib.rs`):** `gpui_component::init` → `install_keybindings` → `install_menus` (`set_menus` snapshots shortcuts; binding after `init` lets `secondary-f` beat `Input`'s `cmd-f`).
- Use `secondary_key_binding`, keep `WINDOW_MENU_INDEX` on the Window menu (`setWindowsMenu:` takes it by position; gpui only knows the English name), `cx.defer` `Minimize`/`Zoom`, and register `CloseWindow` per-view.
- **`.app` bundle required:** Bare `cargo run -p eidola-gui` breaks shortcuts with no key window. Use `just build gui` / `just run gui` (`scripts/package-gui-app.sh`; `Contents/MacOS/` bundles `Eidola`, `eidola-cli`, `llama-server`; `ai.eidola.app.macos`).

## Linux Wayland-only CSD (`src/chrome.rs`)

- **Wayland only — no X11.** `gpui_platform` uses `wayland` + `font-kit` (`libxkbcommon-x11-dev` needed at link time; binary stays X11-free). Releases use Nix (`nix build .#eidola-gui-linux-nix`).
- Call `set_window_border_enabled(false, cx)` after `init` so gpui-component's border never stacks under `ChromeRoot`.
- Use `chrome::content_size`, `chrome::round_client_corners`, declarative `.cursor(...)` resize divs, and wordmark / **F10** for primary menu (`ai.eidola.app`).

## `gpui` / `gpui-component` pinning

- Exact `=` pins in lockstep with `gpui-markdown-editor` (`gpui*`, `gpui-component`, `gpui-kit-assets`). `[patch.crates-io]` carries `eidola-ai/gpui-component` (border opt-out) and `eidola-ai/zed` (`eidola-gpui-0.3.0` for every gpui package so one resolves: Rust 1.97, iOS `touchend`, web + test accessibility; `eidola-gpui-pre-macros-0.3.16` export); `pulldown-cmark` tracks `eidola-ai/pulldown-cmark` (`eidola`).
- On gpui bumps, check the published `.crate` files match the release tag and run the editor suite in parallel.
- **Fork tag rule:** Tag the locked SHA `pin-<shortsha>` before force-pushing any rebased `eidola-ai` fork branch (`gpui-component`, `zed`, `pulldown-cmark`, `turso`).

## Testing & accessibility probes

- **CI (`cargo test -p eidola-gui`):** `tests/behavior.rs`, `tests/stores.rs` (bind `Backing` guard to drain tokio), `tests/probe.rs` (AccessKit + opt-out scan).
- **Local macOS:** `tests/visual.rs` (`just render-snapshots[-update]`), `examples/driver.rs` (`just driver`), `crates/eidola-gui/manual-verification.md`.
- **Probes (`../eidola-gui-common/src/probe.rs`):** Annotate interactive UI with `.probe` (`probe_delegating`, `probe_value`, `probe_bounds`), derive shared IDs from `name_prefix`, and take the thread-local RAII guard.
- **Widgets & caveats:** Hoisted (`Button`, `Checkbox`): `RoleOverride::Presentational` + `.tab_stop(false)` (`aria_toggled`). Focus-bearing (`Input`, `Textarea`, `Switch`): label right after construction inside `probe_bounds`. Never add `Role::Heading` (broken on `accesskit_macos`); a heading takes `gpui_markdown_editor::accessibility::roles::HEADING`. Put `Role::List`/roving focus on `uniform_list`'s container with `aria_position_in_set`/`aria_size_of_set` on rows; hand focus back on unmount/prune.
