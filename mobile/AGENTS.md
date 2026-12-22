# Mobile shells — Agent Development Guide

Thin iOS (`ios/`, Swift) and Android (`android/`, Kotlin, no Gradle) webview shells for `crates/eidola-mobile`. Treated as platform code: iOS Store binaries cannot be verified, so both stay minimal and dependency-free.

Contract: `mobile/shell-contract.md`.

## Doctrine

- **Untrusted host**: Moves bytes/ciphertext only; zero trust, attestation, or update decisions.
- **No shell networking**: Safe Browsing, fraud checks, and telemetry off.
- **Seven jobs only**: serve bundle, TCP pipe, flat files, bundle store + provisional activation, digest sheet, viewport/keyboard/Android back, `https:` to system browser. Anything else updates `docs/apps.md`.
- **No third-party deps**: System frameworks only (+ R8-shrunk `kotlin-stdlib` on Android).
- **No webview storage**: Non-persistent `WKWebsiteDataStore` (iOS); DOM storage off (Android).
- **Safe parsing**: Validate paths once (`SchemeHandler.target` / `bundlePath`), no force-unwraps.
- **Additive contract & parity**: Bump version in `shell-contract.md`, both shells, and `contract-test/`; move both platforms together.
- **Licences**: MIT OR Apache-2.0 (`LICENSE.md`). Bump `crates/mobile-licences/notices/` when `android/tools.sh` bumps Kotlin.

## Icons

Generated from `brand/` via `just update-brand` (macOS) into `ios/AppIcon.icon` and `android/res/`; never hand-edit (`brand/AGENTS.md`).

## Platform notes

- **iOS**: Hand-written `EidolaShell.xcodeproj`; sync `ios/Info.plist` `CFBundleLocalizations`, the project's `knownRegions` and `*.lproj` with `crates/eidola-mobile/locales/`. `F_FULLFSYNC` (file + dir), no backup; IDs `ai.eidola.app.ios` / `.dev` (`IOS_TEAM` for `--device`); not reproducibly verifiable (Apple re-signs).
- **Android**: `aapt2` -> `kotlinc -no-jdk` -> R8 -> stored zip -> `zipalign` -> `apksigner` v2+v3 (`--aab` for Play). `android/tools.sh` SHA-256-checks pinned tools and unpacks fresh (no local SDK). Unsigned APKs match `android/reproducible.sha256` (macOS/Linux); signed strip back (`android/tools/strip_apk_signature.py`). IDs `ai.eidola.app.android` (permanent) / `.dev`; manual signing (`releases/README.md`).

## Commands

Embeds app bundle by default (`contract-test/` for tests/`repro.sh`); debug builds expose `debug.syncLog`. See `device-checklist.md` and `crates/eidola-mobile/AGENTS.md`.

```bash
just mobile-ios-sim                # --bundle DIR, --release, --device
just mobile-ios-test               # LOCAL GATE (no macOS CI)
just mobile-ios-ui-test
just mobile-android                # --bundle DIR, --debug, --aab
just mobile-android-test
just mobile-android-ui-test
just mobile-android-repro          # APK+AAB repro + reproducible.sha256
mobile/android/test-connect.sh
mobile/android/test-tools-cache.sh
```

## CI triggers

- `.github/workflows/mobile-shells.yml`: `mobile/`, `crates/eidola-mobile/`, shared UI crates, toolchain/lockfile pins (Android host tests on PRs; Android + bundle repro on `main`).
- `.github/workflows/mobile-bundle-release.yml` (`main`): Two x86-64 envs match StageX bundle.
- `.github/workflows/mobile-bundle-cross-arch.yml` (weekly): Native x86-64 vs. arm64 match.
