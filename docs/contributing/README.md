# Contributor runbooks

Operational runbooks and procedures for people working on Eidola — active contributors, new contributors getting oriented, release officers, and technical readers auditing how the project operates.

If you are looking for conceptual docs, user guides, or privacy guarantees, start one level up in [`docs/`](../README.md).

## Runbooks in this directory

| Runbook | Who it is for | What it covers |
| --- | --- | --- |
| [`release-attestant-yubikey.md`](release-attestant-yubikey.md) | Release officers | Provisioning a YubiKey 5 as a **human-presence** release-attestation signing key (touch required), capturing Yubico hardware provenance, and signing releases via `just release-attest`. |
| [`release-macos-signing.md`](release-macos-signing.md) | Release & CI maintainers | How CI signs and notarizes the macOS app on every release tag, the protected `apple-signing` environment and its secrets, and the release order from tag to published `release.json`. |
| [`rebuilding-platform-images.md`](rebuilding-platform-images.md) | Maintainers & auditors | Rebuilding Tinfoil's confidential-VM boot images (`cvmimage`) from public source, verifying byte-for-byte parity with pinned releases, and recording each rebuild. |
| [`build-input-mirror.md`](build-input-mirror.md) | Contributors & CI maintainers | How release builds fetch their pinned inputs (Containerfile `ADD`s, base images) through the build-input mirror proxy and its R2 bucket: modes, the cold `main` rehearsal, and mirror-only tags. |

## Quick orientation for contributors

Before opening a pull request:

- **Branch flow:** Target `next` for all feature, bugfix, and dependency PRs — never commit directly to `main`. `main` is promotion-only (fast-forwarded from `next` via `/promote` after the full artifact-verification chain passes). See [`.github/AGENTS.md`](../../.github/AGENTS.md).
- **Licensing and CLA:** Every Git author and committer email in a PR must have a matching entry in [`CLA-SIGNERS.txt`](../../CLA-SIGNERS.txt). See [`CONTRIBUTING.md`](../../CONTRIBUTING.md) and [`LICENSE.md`](../../LICENSE.md).
- **Local checks:** Run `just check` (clippy, rustfmt, markdown linting, `cargo-deny`, and manifest-determinism checks) and `just test` before requesting review.
- **Privacy review:** Read [`docs/privacy-guarantees.md`](../privacy-guarantees.md) before changing anything on the client, gateway, or engine paths, and call out any change that touches an invariant in your PR description.

## Promotion review and release notes

Prepare [release notes](../../releases/notes/README.md) with the version bump. The [promotion review](promotion-review.md) checks the combined changes since the previous final release, including earlier promotions. A promotion does not require a release or a version bump.

## Related contributor docs across the repository

- **[`CONTRIBUTING.md`](../../CONTRIBUTING.md)** — CLA signing, per-component licensing, and Git history permanence.
- **[`README.md`](../../README.md#developing)** — Local dev prerequisites (`rustup`, `direnv`, `docker`), container vs. host-mode server loops, local client trust overrides (`just client-local`), GUI/CLI builds, and website builds.
- **[`releases/README.md`](../../releases/README.md)** — Trust-root build inputs, attestant-key rotation, CI workflow rotation, template updates, and document schema rotations.
- **[`deploy/engine/README.md`](../../deploy/engine/README.md)** — Committed inference-engine deployment configs, platform-endorsement vendoring, and launch-identity pinning.
- **[`crates/eidola-billing-worker/README.md`](../../crates/eidola-billing-worker/README.md)** — Account service and billing worker deployment, and private support CLI playbook.
- **[`AGENTS.md`](../../AGENTS.md)** — Workspace architecture map and index of area-specific engineering docs (`crates/*/AGENTS.md`).
