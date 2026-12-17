# eidola-mobile — Agent Development Guide

`eidola-app-core` on `wasm32-unknown-unknown` (no `desktop`), hosted by `mobile/` shells over `mobile/shell-contract.md`, with a gpui phone UI (`src/ui/`). GPL-3.0-only + store permission (`LICENSE.md`).

## Layout

- `protocol`, `client`: Contract codec, `Hello` check, `ShellError`, `ShellClient<T>` (`call` posts eagerly so drop never cancels).
- `socket`, `files`: `ShellDialer` (`tcp.*`) and `ShellFiles` (`files.*`).
- `boot`, `update`: Profile boot + confirm; `ShellBundles` (`bundle.*`) + self-update.
- `ui`: Target-independent gpui phone UI (`src/ui/`).
- `dev`, `fixture`, `selftest`: Feature-gated (`dev`, `self-test`) harnesses (never in releases).
- `web` (wasm32): Entry points over `js/bridge.js`; all other modules test natively via `tests/fake_shell/`.

## Bridge, pipe, boot and durability

- `js/bridge.js`: wasm-bindgen snippet (no inline scripts) moving strings only; JSON/base64/IDs/errors stay in Rust.
- Never pass `u64` across wasm-bindgen (`BigInt` breaks `JSON.stringify`).
- Never panic on shell replies (`ShellError::Malformed`; unknown codes -> `Code::Other`).
- `Hello::check`: requires contract version >= 2 and all `REQUIRED_METHODS` first.
- `socket.rs`: pull `tcp.receive` (<= 1/socket); buffered `tcp.send` (256 KiB, 1 in flight); drop/abort posts `tcp.close`; strip IPv6 brackets.
- `boot.rs`: `prepare` runs hello, `HostProfile::load`, `AppCore::on_host`, `open_database`, `flush_storage`.
- Confirmation: `bundle.confirm` runs only after `prepare` **and** first frame (`window.on_next_frame`); offline confirms, failures revert next launch. On trial, a database migration stays in memory until confirmed (`ProfileImage::hold_migration`), so anything run between the two waits with `boot::settle`, never `flush_storage`.
- Durability barrier: `files.*` writes/WAL syncs posted before a network call must finish before `tcp.connect` (`debug.syncLog`).

## Self-update trust boundary

- `eidola_app_core::updater::mobile` decides trust; `update.rs` maps `BundleStore` to `bundle.*`.
- `check` stages nothing; rejected releases warn (never offered); claims changes need opt-in; check and install exclude each other.
- Install downloads over the pipe, checks manifest hashes, runs `bundle.{begin,write,seal,activate}` (seal digest/count/length must match), and reloads into trial.

## UI and localization

- Follows `crates/eidola-gui/STATE.md`: stores own `AppCore`/tasks; navigation never cancels work; pending/streaming states are overlays.
- Embed fonts (`Newsreader`, `KaTeX Typewriter`) and icons (`gpui_kit_assets`); system fallback handles emoji/CJK.
- External/checkout links use `shell.openExternal` (check `account_fingerprint`); consent binds to rendered `(document, sha256)` pairs.
- Localization (`locales/`, `build.rs`): compile-time Fluent via `eidola-i18n` (`en`, `es`, `fr`, `zh-Hans`, `zh-Hant`); sync `mobile/ios/Info.plist` `CFBundleLocalizations`.

## Build, licences and wasm32 traps

- **`RUSTFLAGS` trap**: `.cargo/config.toml` sets `--cfg getrandom_backend="wasm_js"`; never set `RUSTFLAGS` (`mobile/build-bundle.sh` refuses).
- `--profile mobile`: fat LTO, 1 CGU, no `strip` (keeps `target_features`), 8 MiB stack (`-zstack-size` for Turso).
- Release bundle (`oci/eidola-mobile-bundle/Containerfile`, StageX + `-Zbuild-std`) differs from host rustup `just mobile-bundle`.
- `crates/mobile-licences` writes `licences.json` offline (needs host + wasm `cargo fetch`), checking store permission, `FORKS`, and `crates/mobile-licences/notices/`.

## Commands

```bash
# wasm32 clippy (RUSTFLAGS unset)
cargo clippy -p eidola-app-core -p tinfoil-verifier -p eidola-mobile --target wasm32-unknown-unknown --no-default-features -- -D warnings
cargo clippy -p eidola-mobile --target wasm32-unknown-unknown --features self-test -- -D warnings
cargo clippy -p eidola-mobile --target wasm32-unknown-unknown --features dev -- -D warnings

# Native tests (-p eidola-gui on macOS for shaders; park_on for boots)
cargo test -p eidola-mobile

# Bundles and gates
just mobile-bundle
just mobile-bundle-repro
just mobile-bundle-release
just mobile-self-test ios     # or android
just mobile-ios-ui-test
just mobile-android-ui-test
```
