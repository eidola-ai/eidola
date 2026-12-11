# eidola-apple — detached Apple signatures

Pure-Rust contract for detaching, applying, and inspecting macOS app signatures. **Never invoke `codesign`, `signapple`, or any macOS tool.**

## Placement invariant

- `eidola-placement.json` pins per-slice fat placement, Mach headers, `__LINKEDIT` (keep recorded `vmsize`; never infer), `LC_CODE_SIGNATURE`, superblob hash, length, and file hash.
- `apply` checks canonical packing and target order/alignment (no gaps/trailing bytes) and rewrites existing `LC_CODE_SIGNATURE` — never inserts load commands; refuses unsigned slices by path and arch.
- Validates exact unsigned file set/hashes, detached root (dir with `eidola-placement.json`, never `.app`), Mach-Os, and seals before mutating anything.
- Symlink-aware checks on every component/leaf; symlinks refused (static archives only, not concurrent races).
- **Non-atomic writes:** validation is all-or-nothing, but write errors leave a partial bundle — stage a private copy and promote only on success.

## Detached layout and inspection

```text
eidola-placement.json
Eidola.app/Contents/MacOS/<bin>.<arch>sign
Eidola.app/Contents/_CodeSignature/CodeResources   # optional seal
Eidola.app/Contents/CodeResources                  # optional ticket
```

- `apply` removes omitted seal (`_CodeSignature/CodeResources` only) or ticket; `detach` verifies in-memory reconstruction, refuses overlapping roots/strays, and clears prior output.
- `inspect` checks all slices of `Info.plist`'s main binary agree on identifier, Team ID, hardened runtime, entitlements (XML and DER forms parsed and required equal) and designated requirement (canonical text, `requirement_text`). No CMS or chain check — callers hold the facts to the pinned policy (`updater::install::check_signature_fields`), and the macOS updater has Security.framework authenticate them.

## Regression commands

```sh
cargo test -p eidola-apple
just apple-roundtrip
just verify-apple <unsigned> <signature_bundle>
just test-verify-apple
```
