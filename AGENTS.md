# AGENTS.md

Guidance for AI coding agents working in this repository.

Eidola is a privacy-preserving AI chat system: an OpenAI-compatible gateway and Eidola's own inference engines in confidential enclaves, plus native desktop GUI, mobile (`wasm32`), and CLI clients sharing one Rust core. Read the scoped `AGENTS.md` before non-trivial work in that subtree:

| Area | Doc |
|---|---|
| App core (chat path, sub-spaces, wallet, local DB, local models, proxy, IPC, Tor/SOCKS) | `crates/eidola-app-core/AGENTS.md` |
| Gateway (endpoints, issuance, TEE pins, routing, **anonymous-credits review checklist**) | `crates/eidola-server-gateway/AGENTS.md` |
| Account service (accounts, issuance authorizations, webhooks), billing library & worker/support CLI | `crates/eidola-server-accounts/AGENTS.md`, `crates/eidola-billing/AGENTS.md`, `crates/eidola-billing-worker/AGENTS.md` |
| Server Postgres schema & migrations | `crates/eidola-schema/README.md` |
| Desktop GUI (`gpui`, state doctrine, a11y, localization) | `crates/eidola-gui/AGENTS.md`, `crates/eidola-gui/STATE.md` |
| Markdown editor & standalone notepad | `crates/gpui-markdown-editor/AGENTS.md`, `crates/eidola-notepad/AGENTS.md` |
| CLI (IPC client mode, commands, Linux systemd service) | `crates/eidola-cli/AGENTS.md` |
| Mobile app (`wasm32`) & native iOS/Android shells | `crates/eidola-mobile/AGENTS.md`, `mobile/AGENTS.md`, `mobile/shell-contract.md` |
| Inference engine (`-model`, `-chat`, `-cpu`, `-kernels`, `-cuda`) | `crates/eidola-engine/AGENTS.md`, `crates/eidola-engine/architectures/` |
| Inference node server (weights hash, CC-GPU checks) | `crates/eidola-server-engine/AGENTS.md` |
| Verifier, enclave measurement, Tor, Apple detached sigs | `crates/tinfoil-verifier/AGENTS.md`, `crates/measure-enclave/AGENTS.md`, `crates/eidola-tor/AGENTS.md`, `crates/eidola-apple/AGENTS.md` |
| CI, branch flow, release artifacts | `.github/AGENTS.md` |
| Website generator & brand assets | `crates/eidola-www/AGENTS.md`, `brand/AGENTS.md` |
| Public design & threat-model docs | `docs/` (`anonymous-credits.md`, `privacy-guarantees.md`, `model-identity.md`) |

## Branch flow

`next` is the integration trunk; `main` is verified and promotion-only. **Never commit directly to `main`** — target all PRs at `next`. Maintainers promote via `/promote` on the `next` → `main` PR once `Build & Verify Artifacts` passes (fast-forward only).

## Code Review Rules

On `next` → `main` promotion PRs, check the combined effect of changes across PRs against the previous final release's `docs/privacy-guarantees.md`. Flag regressions and weakened promises with the affected guarantee and source location.

## Essential commands

Prerequisites: `rustup`, `direnv`, `docker`. Run `just` (`just --list`) for all recipes (`just`, `rumdl`, and `cargo-deny` are pinned in `crates/devtools/` via `.envrc`).

- `just build {gateway,accounts,billing,cli,gui,notepad,www,engine-server}` / `just run ...` — local builds (`gui`/`notepad` also build macOS `.app` bundles).
- `just test` — workspace `cargo test`. `just test-billing` runs Postgres-backed billing tests against a disposable `BILLING_TEST_DATABASE_URL`.
- `just check` — clippy, rustfmt, `rumdl check`, `cargo-deny`, toolchain sync, and manifest-determinism checks (`just lint-md-fix` auto-fixes markdown).
- `just dev` / `just services` + `just dev-gateway` / `just down` — container vs. host gateway over the local Qwen3.5-2B CPU stack. `just dev-credit <account-uuid>` funds local accounts; `just dev-test` checks a paid turn. `just client-local` / `just client-reset` switch client trust to the dev shim (quit any GUI first). See README → Server.
- `just update-openapi` — regenerate the gateway's and account service's `openapi.json` after changing their endpoints.
- `just update-brand` — regenerate committed icons/favicons from `brand/generate.py` (macOS + full Xcode only).
- `just update-manifest` — regenerate `artifact-manifest.json` + `releases/trust/server-enclave.json`. **Release-time only; never run in feature PRs.**

## Workspace invariants

- **Shared core & single-writer DB:** Desktop GUI, CLI, and mobile link `eidola-app-core` directly (no FFI). `AppCore::new` holds an exclusive `flock` on the local DB; the GUI or foreground headless host serves IPC + local proxy; ordinary CLI commands never fall back to owning the profile.
- **Local DB migrations:** `crates/eidola-app-core/schema/schema.sql` is the baseline a new database starts from. Since v0.1.0, every change to it also adds a numbered migration in `schema/migrations/` (never edit the anchor `0000_v0.1.0.sql`), applied on open. Turso defaults `foreign_keys` OFF — `db::connect()` enables it per connection.
- **Live server schema (`crates/eidola-schema`):** Old and new binaries share the database during rollouts. Change `schema.sql` only together with a migration beside it, and defer contract steps until no running binary needs the old shape (README). Procedures go into binaries; invariants stay in the schema.
- **Shared contracts (`eidola-common`):** Pricing, outer chat request schema, issuer calendar, engine protocol, traffic shaping, `models/` catalog parsing, spend credentials, and `EIDOLA_ENV_PREFIX` env reading live in `eidola-common` for bit-identical cross-boundary behavior. Only add deps already in every consumer's graph.
- **Anonymous-credit doctrine:** Every change to credentials, billing, wallet, or charging code MUST satisfy the review checklist in `crates/eidola-server-gateway/AGENTS.md` and keep `docs/anonymous-credits.md` accurate.
- **Chat-path harness:** Any change to `eidola-app-core`'s chat path MUST extend `tests/chat_path.rs` and the exit-point table in `tests/bus.rs`.
- **One Rust version everywhere:** `rust-toolchain.toml` tracks `oci/pallet-rust` (enforced by `scripts/check-rust-toolchain.sh`); move it only with a StageX release.
- **Crate layout:** Keep pure Rust crates and utilities under `crates/` (dev tools in `crates/devtools/`); do not create a top-level `tools/` directory. Prefer pure Rust dependencies.
- **Server OpenAPI:** Annotate gateway and account service endpoints with `#[utoipa::path]` + `ToSchema`, register in `OpenApiRouter`, and run `just update-openapi`.
- **Desktop sidecar (`llama-server`):** Always resolved as a sibling of the running executable — never scan `$PATH`. Shipped binaries are copied into Nix payloads (never store-path references).
- **Deterministic release manifests:** `artifact-manifest.json` contains only source-derived values (`scripts/check-manifest-determinism.sh`); signing outputs belong only in `attestation.json`. Rotate schemas accept-side one release before emit-side (`releases/README.md`).
- **Brand & localization:** Never hand-edit derived brand assets or use Apple SF Symbols as icons/logos/trademarks (`brand/AGENTS.md`). GUI and mobile Fluent translations are compile-time build inputs; keep `eidola-app-core` locale-free.
- **Licensing & CLA:** Server/engine/billing crates are `AGPL-3.0-only`; app/GUI/CLI/mobile/theme/i18n are `GPL-3.0-only` (mobile-linked crates carry the section 7 app-store permission); others are `MIT OR Apache-2.0`; `docs/`/`www/` are `CC-BY-4.0`. Update `LICENSE.md` and `REUSE.toml` when adding crates or changing buckets, and keep `deny.toml` aligned with `dependency-review.yml`. CLA state lives in `CLA-*.md` / `CLA-SIGNERS.txt`.

## Keeping `AGENTS.md` lean

Do **not** update `AGENTS.md` on routine changes. Only add or edit entries for non-obvious invariants, security/privacy checklists, sharp footguns, or build/test rules that cannot be enforced by types, lints, or tests. Put module rationale in `//!` / `///` docstrings beside code, leave history in git commits, and prune superseded prose so root `AGENTS.md` and scoped files stay under ~6 KB.
