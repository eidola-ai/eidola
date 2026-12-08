# CI, Branch Flow & Release Artifacts — Agent Guide

Doctrine for `.github/workflows/` and `.github/scripts/`. See `crates/measure-enclave/AGENTS.md` for enclave measurement and `releases/README.md` / `docs/releases.md` for release rotations.

## Branch flow (`next` → `main`)

- **`next` is the integration trunk; `main` is promotion-only.** Never commit directly to `main`. All PRs target `next` (`enforce-branching-strategy.yml` auto-retargets as a convenience; `Guard` in `artifacts.yml` is the real gate).
- **Cheap gates on `next` PRs:** `rust-checks`, `cla`, `dependency-review`, `zizmor`, `pinact`.
- **Expensive gate on `main` only:** `Build & Verify Artifacts` (`artifacts.yml`) runs on `main` pushes, `v*` tags, and the `next` → `main` promotion PR.
- **Promotion:** Maintainers comment `/promote` on a green `next` → `main` PR. `promote.yml` checks required checks are in `pass` (not `skipped`), then fast-forwards `main` via the promotion GitHub App. `branch-guard.yml` asserts `main ⊆ next`.
- **Never green for invalid heads:** `Guard` fails fast for non-promotion PRs into `main`; `artifact-manifest` (`Verify artifact manifest`) uses `if: ${{ always() }}` + `scripts/require-needs-success.py` so skipped/cancelled upstream jobs still fail the required check.

## `rust-checks.yml` invariants & footguns

- **Engine test scope:** `.github/scripts/run-workspace-tests.py` selects only expensive engine suites after the full workspace build on `next` PRs. Cargo path closures and rustc dep-info determine inputs; bubblewrap restricts runtime repository reads to the same crate directories, including on full push/promotion runs. Embed exceptional shared fixtures with `include_str!`/`include_bytes!`; never add an unenforced input map. Missing dep-info or workspace build scripts/proc macros run the affected engine suite unconditionally. Ordinary tests (including whole-repository policy audits), doctests and specialized checks always run. OCI rehearsal has its own manifest/Containerfile/kernel scope.
- **Workspace binary reuse & caching:** `workspace` builds test binaries once (`cargo test --no-run --message-format=json`) and reuses them for TLS-only Postgres billing tests and `EIDOLA_TEST_TRANSPORT=pipe` `chat_path` tests (avoiding duplicate feature-unification builds). Target caches use `actions/cache` + `.github/scripts/prune-cargo-target.py` (`rust-cache` caches registry/git only).
- **wasm32 `RUSTFLAGS` trap:** Never set `RUSTFLAGS` in the `targets` job — it clobbers `.cargo/config.toml`'s `--cfg getrandom_backend="wasm_js"`.
- **OCI stub rehearsal (`scripts/check-oci-stub-workspace.sh`):** Every `[[example]]`/`[[test]]`/`[[bench]]` must declare an explicit `path` so `cargo fetch --locked` resolves over stubbed Containerfile workspaces. Nix-based Containerfiles must expose an `eval` stage.
- **Ungated fast checks:** `check-manifest-determinism.sh`, `test-shipping-zip.sh`, `test-weights-hash.sh`, `test-platform-endorsements-drift.sh`, and `check-legal-doc-versions.sh` run on every PR regardless of scope.
- **Nix filtered-source blind spot:** `rust-checks` builds the full workspace, while Nix desktop packages build per-package filtered sources (`flake.nix`'s `mkFilteredSrc`). Adding or moving any cross-crate `path` dep (including `[dev-dependencies]`) can break promotion — test `.#eidola-cli-macos-universal` (or platform GUI) locally. Register non-Cargo build/test inputs once in `flake.nix`'s `keepNonCargoInput` (never include `artifact-manifest.json`).

## `artifacts.yml` & determinism boundary

- **Single trust root across jobs:** `oci` builds gateway/postgres/cli/cli-arm64, stamps `deploy/gateway/tinfoil-config.yml`, recomputes `releases/trust/server-enclave.json`, and passes them to `apple`, `linux-gui`, `linux-deb-arm64`, and `mobile`. `artifact-manifest` enforces byte equality with committed files and posts exact suggestions on PR mismatch.
- **Manifest determinism & Apple signing custody:** Signing outputs must **never** enter `artifact-manifest.json`. `scripts/check-manifest-determinism.sh` asserts no `needs:` ancestor of `artifact-manifest` is a signing job and no manifest-producing job holds a signing environment. Its workflow scanner is a strict YAML subset parser: avoid anchors/aliases, merge keys, escaped keys, inline flow-mapping job bodies, or job-level `uses:` in `artifact-manifest`'s ancestry. Future Apple signing must be a separate downstream job (`docs/contributing/release-apple-signing-yubikey.md`).
- **Build cache isolation:** `CACHE_REGISTRY` (`ghcr.io/<owner>/eidola-buildcache`) is set only for the promotion PR: every push (`v*` tags and `main`) builds cold, and untrusted PRs cannot poison layers.
- **Build-input mirror (`docs/contributing/build-input-mirror.md`):** `v*` tags build **mirror-only**, so a tag builds only what the preceding cold `main` push (read-write, `mirror-write` environment) mirrored. Every Containerfile URL `ADD` is `ADD --checksum=sha256:… ${FETCH}https://…` with `ARG FETCH=""` in its stage (`scripts/check-containerfile-fetch.py`).

## Releases (`release.yml`, `sign-release.yml`)

- **Tag = workspace version:** Clients compare `CARGO_PKG_VERSION`, not git tags; bump `[workspace.package] version` before tagging (`scripts/check-tag-version.sh` enforces this before signing). Only client crates inherit it: every crate a server image links is fixed at `0.0.0`, so a client-only release rebuilds the gateway, engine and billing images to the same digests (`scripts/check-server-crate-versions.py`).
- **Isolated OIDC signing:** Signing is `sign-release.yml`, the workflow clients pin; `release.yml` creates the release and publishes assets, and holds no `id-token: write`. In `sign-release.yml` only `sign` holds it (Fulcio keyless `cosign sign-blob`), and it signs only once the tag's release exists; keep it a top-level workflow (never reusable). `scripts/check-signing-identity.sh` checks against the previous release's pin first.
- **Provider cross-check & asset publishing:** `artifacts.yml`'s `provider-cross-check` holds every pinned enclave (gateway and each engine, SEV-SNP and TDX) to the provider's own CLI, `cvmc measure` and signed manifests, each file hash-pinned and attested (`.github/scripts/provider-cross-check.sh`); `release.yml` creates the release only after the tag's run passes it. Any job running a provider binary keeps `contents: read`, no OIDC, no outputs, and runs it in its last step. `scripts/release-assets.sh` re-hashes measured files against the signed manifest before upload; `wait-budget` asserts every cross-workflow wait's timeout coverage. Signed macOS/Android installables are uploaded via `release-tool attest`, never measured in the manifest.
- **Image tags:** `main`, `v*`, `sha-<short>` (never `:latest`). Preserve legacy `ghcr.io/<owner>/eidola-server` images; renaming manifest key `eidola-server` requires a schema rotation.

## Toolchains, dependencies & other workflows

- **StageX (`oci/*/Containerfile`):** Keep all StageX images on one release (`oci/pallet-rust`), pinned by **linux/amd64 manifest digest** (not index). Move `oci/pallet-rust`, all `pallet-rust` pins, `rust-toolchain.toml`, and `flake.nix`'s `rustToolchainSha256` together (plus musl/LLVM in `eidola-cli-arm64` and OpenSSL/glibc in `eidola-server-engine`). Update `oci/eidola-server-engine/Containerfile` (`AS kernels`) in the same commit as kernel image changes (`just engine-kernels-image`).
- **Nix:** `apple` pins Nix 2.32.4 due to macOS's 65535-byte sandbox profile limit on Crane's vendor derivation; verify a sandboxed macOS universal build before bumping.
- **Licenses & scheduled drift checks:** Keep `deny.toml` (`ring` banned — RustCrypto only) aligned with `dependency-review.yml`. `advisories.yml` and `platform-endorsements-drift.yml` run daily. Dependabot ignores major bumps of `der`, `spki`, `x509-cert`, `rsa`, and `ed25519-dalek` so RustCrypto moves together.
- **Mobile & website:** `mobile-shells.yml` runs Android tests + reproducible APK/bundle checks (`main` only); `mobile-bundle-release.yml` verifies cross-environment StageX bundle reproducibility on `main`; `website.yml` validates `docs/`/`www/` on PRs and deploys on `main`.
