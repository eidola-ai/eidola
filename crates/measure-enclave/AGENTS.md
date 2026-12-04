# measure-enclave — launch-identity measurement

Deterministic TEE launch-identity tools for Tinfoil firmware-less IGVM releases (cvmimage v0.15+, SEV-SNP and TDX):

- `measure-enclave` — gateway SEV-SNP identity → `releases/trust/server-enclave.json`.
- `measure-tdx-igvm` — TDX launch identity (`MRTD` + `MRCONFIGID`, no host policy).
- `measure-engine-enclaves` — `deploy/engine/*/*` pins → `releases/trust/engine-enclaves.json`.
- `vendor-platform-endorsements` — offline-verified TDX endorsements.

## Gateway (`measure-enclave`)

- Computes SEV-SNP `MEASUREMENT` (`PAGE_INFO` chain, BSP-only VMSA), `HOST_DATA` (SHA-256 of the gateway config's measured form: its canonical JSON from platform 0.15.5-rc.1 on, `eidola_common::platform_config`; `measured-config` prints it), and `POLICY`; refuses `+gpu`.
- **Flow:** OCI digest → `deploy/gateway/tinfoil-config.yml` (`X@sha256:<manifest>`) → `releases/trust/server-enclave.json` (breaks CLI circular ref) → CLI/desktop builds → `artifact-manifest.json` (`.github/AGENTS.md`).
- `eidola_common::platform_config` reproduces the provider's YAML→JSON translation (`tinfoil-config` `yamlconfig`) and refuses any spelling its YAML reader might take differently (anchors, tags, `yes`, `010`, `1_0`, unquoted decimals where an integer goes): quote or respell. Its schema must follow the provider's when a `cvm-version` bump moves it; the fixture test in `eidola-common/tests/fixtures/platform-config/` holds it to `tinfoil container config` output, and CI's provider cross-check to the CLI itself.
- **Any edit to a value in `deploy/gateway/tinfoil-config.yml` changes `HOST_DATA` / gateway identity** (comments and layout do not). Regenerate via `just update-manifest` — **release-time only, never in a feature PR**.
- `scripts/artifact-manifest.sh` re-hashes cached files; CI passes `--verify-attestations`.

## Shared IGVM and TDX rules

- `MRTD` accumulates `MEM.PAGE.ADD` + `MR.EXTEND` (2 MiB zero pages → 512 4 KiB pages); `MRCONFIGID` = SHA-256 of the measured config ‖ 16 zero bytes.
- Both TEEs refuse unmeasured/shared page data and host-filled parameter areas outside `VpCount` / `MemoryMap`.
- `cvm-version` (`X@sha256:<manifest>`, or `+gpu` for `cuda`) must match manifest, image hash, and recomputed digest.

## Engine deployments (`measure-engine-enclaves`)

- Layout: `deploy/engine/<name>/<variant>/` (`tinfoil-config.yml` + `deployment.json`), keyed by weights hash.
- Shared deny-unknown-fields validator (`check_deployment`): widen schema and validator together (`crates/eidola-server-gateway/AGENTS.md`).
- Reads `releases/trust/cvm-releases/`, measures local IGVMs (`--release-dir`, offline), validates pins (`tinfoil_verifier::validate_pins`), checks per-model agreement.
- **Gateway build gate:** re-derives engine pins from committed configs, vendored manifests, and newest endorsements; fails PRs on drift or unpinned dirs. CI (`artifacts.yml`) verifies provenance and diffs `engine-enclaves.json`.
- **Release order:** `just update-manifest` builds the node image, stamps its digest into every `deploy/engine/**/tinfoil-config.yml`, re-measures, then builds the gateway. CI's engine job (`artifact-manifest.sh check-engine-configs`) refuses a config naming any other image.

## TDX platform endorsements

- Policy + `ppids` derive offline from `releases/trust/platform-endorsements/<tag>/` + `releases/trust/sigstore-trusted-root.json` (`crates/tinfoil-verifier/AGENTS.md`) — **never hand-write in `deployment.json`**.
- Update via `just engine-platform-endorsements <platform-vX.Y.Z>`; drift checked by `.github/workflows/platform-endorsements-drift.yml`.

## Commands

```sh
cargo test -p measure-enclave
just engine-platform-endorsements <platform-vX.Y.Z>
cargo run -p measure-enclave --bin measure-engine-enclaves -- --release-dir <dir> --output releases/trust/engine-enclaves.json
```
