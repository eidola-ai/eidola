# brand — the Eidola mark

Single geometry source (`brand/generate.py`) for every square brand asset (macOS/iOS/Android/Linux icons, favicon, touch icon).

## Legal rule

- **Never export, trace, or embed an SF Symbol into a brand asset.**
- The macOS status-item glyph (`crates/eidola-gui/src/status_item/macos.rs`, `circle.hexagongrid`) is runtime-only.

## Geometry and Icon Composer

- Seven pointy-top hexagons (`GAP = 0.16`, `CORNER = 0.12`; outer 12 vertices co-circular).
- 16 pt `.icns` slot uses reduced detail (`GAP_SMALL = 0.24`, square corners); `Assets.car` uses full detail.
- **Do not flatten the superellipse into `.icon` layers** (`brand/AppIcon.icon/`, `mobile/ios/AppIcon.icon/`): paint only fill + mark so the OS applies the squircle, Liquid Glass, dark, and tinted styles.
- Flattened desktop tiles (`app-icon-*.svg`, `.icns`, Linux PNGs) use an 824/1024 superellipse (`n = 5`, no drop shadow).
- Android adaptive vectors (`mobile/android/res/`) keep the mark inside the 66 dp safe circle (day ground; foreground doubles as monochrome).

## Circadian palette

Follows `crates/eidola-theme/src/lib.rs` (by hand; nothing checks it):

- Light (default, desktop tiles, Android): paper `#ffffff`→`#f1f1f1`, ink `#15191e`.
- Dark (dark `.icon`, touch icon): night `#232a33`→`#11151a`, warm `#c39669`.
- Tinted: white mark, no top-level fill.
- Favicon: bare mark, no ground (`#15191e` day, `#d4d0c8` dark).

## Regenerating

```sh
just update-brand      # macOS only: full Xcode (iconutil + actool + ictool)
```

- `brand/generate.py` writes vector masters and installs all derived outputs (`crates/eidola-gui/Support/{AppIcon.icns,Assets.car}`, `www/static/{favicon.svg,apple-touch-icon.png}`, `releases/linux/icons/`, `mobile/ios/AppIcon.icon/`, `mobile/android/res/`).
- All outputs are committed; never hand-edit them.
- Regenerating (or newer Xcode rewriting `Assets.car`) moves desktop `narHash` / `archiveSha256` — **release-time only, never in a feature PR**.
