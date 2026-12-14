# Rebuilding the platform's boot images

The gateway and every inference engine boot confidential-VM images built by our hosting platform from [`tinfoilsh/cvmimage`](https://github.com/tinfoilsh/cvmimage). Eidola pins each image by hash (`cvm-version` in each `tinfoil-config.yml`) rather than building it in our own release pipeline.

This runbook documents how to independently rebuild a pinned `cvmimage` release from its public source, confirm byte-for-byte parity with the published files, and record the result.

The [daily CVM check](../../.github/workflows/cvm-update.yml) looks for a newer stable `vX.Y.Z` release than the [source pin](../../scripts/rebuild-platform-image/pin) on `next`. It ignores drafts, prereleases and the separate `platform-v…` endorsement series. It skips a release with an open update PR or mismatch issue. The schedule runs from `main` at 09:17 UTC and can also be dispatched manually.

The workflow verifies the checksum file's GitHub attestation against the provider's release workflow, tag and exact source commit, then checks every published artifact against that file. The isolated rebuild has read-only repository access. Only a successful build with a complete but different set of hashes raises a mismatch issue, with the expected and observed SHA-256 values. A failed download, invalid provenance, missing output or compiler failure fails the run and is retried on the next schedule.

On a match, a fresh runner fetches just the manifests and four IGVM images, bound to the same attested checksum file. It verifies the measurements with Eidola's own code and opens a bot-signed PR against `next`. The PR changes the deployment configs, vendored manifests, measurements, test cases and this record. Review the upstream changes, especially the guest's config schema and trust assumptions, before merging. A maintainer may need to approve the PR checks. The [release process](../../releases/README.md) still builds the actual OCI images, stamps their digests and regenerates the final client pins and artifact manifest. Deploy the new gateway under its new name before publishing clients.

## Rebuilt releases

Every `cvmimage` release rebuilt so far, with the SHA-256 of its CPU release manifest (pinned by the gateway's `cvm-version`) and GPU release manifest (pinned by GPU engines' `cvm-version`).

> [!IMPORTANT]
> **Do not delete older rows.** `crates/tinfoil-verifier`'s `the_gateway_capture_record_is_the_release_it_names` test parses this table directly to assert that every captured gateway fixture belongs to a rebuilt release listed here.

| Release | Rebuilt | CPU manifest SHA-256 | GPU manifest SHA-256 | Result |
| --- | --- | --- | --- | --- |
| v0.15.8 | 2026-12-13 | `d1855b33bd0c386abe61693a579f19ecdbada2f052bfa9ebc0cd116b5005f9f4` | `5f328fdbb69cb1430e15bcc0f4ca11ecffd9afd85301fe27691a147b81511883` | every file byte-identical |
| v0.15.6 | 2026-12-04 | `4cd5668429c44a411c7d5386f3ab02da41c058254c45565421328cb19cbaa72d` | `7fa7abc415cfddbeb6b88a9f9746212fc97cb6d091bc492b00f2e996e5382c11` | every file byte-identical |
| v0.15.4-rc.2 | 2026-11-20 | `689c945f62d8f8507d5051dfdc97abc019e7ea5c9cc153557fe8b6850db45dc2` | `de67844398b970d5bbddd9ab42f7cded933b49d268ca0b7f8e86861b2e1f2094` | every file byte-identical |
| v0.15.3-rc.1 | 2026-11-11 | `ddd2e76a629df1bd4ec507441a387ac5db010ebc1bda3e372756e095df8692eb` | `1421cbb45dc428f6270d106d8eb68faab3ce7ca02ff2fbb2dc0968605004579f` | every file byte-identical |

## Procedure

Run from the repository root with Docker, Git, Bash, curl, Python 3.11+, the GitHub CLI signed in for public attestation checks, and the repository's Rust toolchain for measurement. Use native x86-64 Linux or Docker Desktop with Rosetta on Apple Silicon. Allow at least 16 GB of RAM and 35 GB of free disk for both kernels, the Nix store, the downloaded artifacts and the rebuilt copies.

### Reproduce the pinned release

```bash
set -euo pipefail
S=scripts/rebuild-platform-image
R=$(mktemp -d)
read -r tag commit < "$S/pin"
python3 -I "$S/cvm.py" fetch "$R" "$tag" "$commit"
"$S/reproduce.sh" "$R" "$tag" "$commit"
python3 -I "$S/cvm.py" compare "$R" "$tag" "$commit"
```

To use a local clone, set `CVM_REPOSITORY="$HOME/Code/cvmimage"` for `reproduce.sh`. The builder copies a clean checkout of the specified tag, checks its commit and never switches the original checkout. Use a fresh scratch directory for each run. The wrapper removes its temporary Docker volumes on exit. The published files in `$R/published` and the results in `$R/out/release` remain available for inspection.

The [builder](../../scripts/rebuild-platform-image/) installs the Nix release pinned by the source checkout. It builds `cvm-compiler`, `shipping-image` and `variants.gpu.shipping-image`, then runs upstream's `image/release-igvm.sh` unchanged. Set `JOBS` for parallel Nix builds (default 1) and `CORES` for parallelism within each build (default all). Only the checkout, builder scripts, dedicated volumes and output directory are mounted. Keep the Docker socket, credentials, published files and host home directory outside the container.

The host hashes all 17 rebuilt outputs and the regenerated checksums file itself. It requires exactly the expected names and regular files. To compare the directories directly as well, run `diff -qr "$R/published" "$R/out/release"`.

### Adopt a newer release locally

Set `tag` and `commit` to the new stable tag and its full source commit instead of reading the old pin, then repeat the commands above. After a successful comparison, run the following in a clean worktree.

```bash
python3 -I "$S/cvm.py" adopt "$R" "$tag" "$commit"
cargo check --locked -p eidola-server-gateway
git diff --stat
```

The updater checks the comparison again, vendors both manifests, appends the four known answers, checks all four launch measurements and remeasures the deployments against the OCI digests currently in their configs. Keep the old table rows for the gateway attestation fixtures. Avoid running `just update-manifest` in a feature PR.

## Deviations and host notes

1. **Single-user Nix in a container instead of `nix/install.sh --daemon`.** Upstream's installer expects systemd and refuses a pre-existing `/nix`. The Nix tarball, checksum, store path, and `nix.conf` settings match upstream.
2. **`filter-syscalls = false` under Rosetta.** On Apple Silicon under Rosetta, Nix cannot load its `x86_64` seccomp BPF filter (`Invalid argument`). That filter blocks setuid/setgid and xattr/ACL creation inside builds — hardening that does not affect NAR output. On a native `x86_64` Linux host, leave `filter-syscalls` at its default (`true`).
3. **Container flags `seccomp=unconfined` and `systempaths=unconfined`** (without `--privileged` or added capabilities). Nix's build sandbox requires `unshare(CLONE_NEWUSER)` and `/proc` mounts, which Docker's default seccomp profile and masked `/proc` reject. On Ubuntu 24.04 the workflow also loads a user namespace profile for just the two Nix containers.
4. **Pinned nixpkgs `jq` for `release-igvm.sh`.** Upstream's CI workflow uses whatever `jq` sits on the runner; manifest bytes depend on `jq`'s JSON formatting, which nixpkgs's `jq 1.8.2` reproduced identically.
5. **Single cross-host rebuild.** Running this once independently compares against the provider's CI build; `--check` repeated builds are not run here.

## What a rebuild does and does not establish

**What it establishes:** The published bytes are the deterministic output of that commit's Nix graph — public source plus the hash-pinned external inputs listed below.

**What it still trusts:**

- **The NixOS binary cache (`cache.nixos.org`).** Substituters stay enabled to match upstream's build configuration (signed store paths come from the cache: compilers, binutils, `systemd-repart`, `erofs-utils`, bootstrap Go, etc.). The measured guest outputs themselves are built locally: kernel, `nvidia-open` modules, Go toolchain, Tinfoil Go binaries, initrd, rootfs, disk images, `cvmc`, and `nvattest`. Passing `--option substituters ''` would eliminate cache trust at a steep wall-clock cost.
- **Hash-pinned binary archives inside the measured rootfs (not built from source):**
  - Ubuntu 26.04 `.deb` packages from `snapshot.ubuntu.com` or the Ubuntu archive with the same hash (`libc6`, `ca-certificates`, `e2fsprogs`, `iproute2`, `nftables`, `busybox-static`, etc.).
  - Prebuilt static Docker binaries (`dockerd`, `containerd`, `containerd-shim-runc-v2`, `runc`).
  - GPU variant only: NVIDIA userspace libraries, fabric manager, `persistenced`, container toolkit, and GPU firmware blobs (from NVIDIA's CUDA apt repo).
  - *(The kernel itself is built from Ubuntu's `linux-source` deb, and NVIDIA kernel modules are built from the open-source `nvidia-open` tree.)*
- **Network during the build:** Only fixed-output derivations (which declare their hash before fetching) and the pinned nixpkgs tarball (`restrict-eval` with one allowed URI); Nix sandboxing remains on.
- **Release tooling outside Nix:** Upstream's workflow runs `release-igvm.sh` using the runner's `jq` and `sha256sum`.

**Checked separately:** Sigstore build-provenance attestations on the release files are verified by `scripts/artifact-manifest.sh --verify-attestations`, and `measure-enclave`'s known-answer tests verify that Eidola's independent measurement calculation reproduces all four launch digests from the IGVM images.

## Last rebuild log for v0.15.8 (2026-12-13)

All 17 published files and the checksum file itself reproduced byte for byte.

- [Source commit `a62cc18c2ed4777ccfa50afe83538f7c7257db89`](https://github.com/tinfoilsh/cvmimage/commit/a62cc18c2ed4777ccfa50afe83538f7c7257db89)
- [Release checksums](https://github.com/tinfoilsh/cvmimage/releases/download/v0.15.8/tinfoil-inference-v0.15.8-checksums.sha256) with SHA-256 `02a42d69f24ea8f66456e1823825cd938d0409bfe553981a3500a955461cfbdb`
- The annotated tag object was `206f7eb93bc0edfd918ee4eb0a7c292858610afd`. GitHub verified the provenance of both release manifests and the checksum file at this tag and commit.
- The build used a fresh Nix store on Apple Silicon with Docker Desktop, Rosetta, 14 CPUs and a 24 GiB memory limit. Two Nix jobs ran with up to 12 cores each. The compiler took 4m 39s, the CPU image 19m 05s, the GPU image 45m 06s and packaging 32s. A direct `diff -qr` also matched all 18 files.
- Inputs included Nix 2.35.1, nixpkgs `f49e816f5626998d0b70d713bd2cdc70d2207c56`, Ubuntu snapshot `20261209`, Linux `7.0.0-48.48`, Docker 29.10.1 and NVIDIA 595.112.13.

This release includes the [Secure TSC frequency fix](https://github.com/tinfoilsh/cvmimage/pull/551) for AMD guests and [periodic clock correction](https://github.com/tinfoilsh/cvmimage/pull/552) using signed timestamps. The SEV-SNP guest policy remains `0x30133`. Eidola independently reproduced all four launch measurements. The provider's CLI agreed with all five measured config hashes.

| Artifact | SHA-256 (published and rebuilt) |
| --- | --- |
| `cvmc-v0.15.8` | `c4d5f08db18d1e3a8bd897c9ea01e4bfbb2808cb550c435ac88e70658265f95c` |
| `tinfoil-inference-v0.15.8+gpu-manifest.json` | `5f328fdbb69cb1430e15bcc0f4ca11ecffd9afd85301fe27691a147b81511883` |
| `tinfoil-inference-v0.15.8+gpu.initrd` | `a911d202298dea84397bfa45846cf55bf38fe426df784ec9f252380a4f284c7e` |
| `tinfoil-inference-v0.15.8+gpu.raw` | `6d5baaa53ddae56e6dbe790d60fd3faf3a7660b5de9555d9d20bdf994c315fac` |
| `tinfoil-inference-v0.15.8+gpu.vmlinuz` | `5c7a6d22ef0dd00fe550b5974aef136a0ab78836b6dbb884a724470b1ce3b53d` |
| `tinfoil-inference-v0.15.8-manifest.json` | `d1855b33bd0c386abe61693a579f19ecdbada2f052bfa9ebc0cd116b5005f9f4` |
| `tinfoil-inference-v0.15.8.initrd` | `a911d202298dea84397bfa45846cf55bf38fe426df784ec9f252380a4f284c7e` |
| `tinfoil-inference-v0.15.8.raw` | `594dbd4b87938f3b573e5c1e96962b80cbe80f451c2f06d49f91f2e209c959c5` |
| `tinfoil-inference-v0.15.8.vmlinuz` | `0832496525e20437be2d02674af3720f1cf14299f04a920e28c489f00fbca3a7` |
| `tinfoil-snp-v0.15.8+gpu.igvm` | `9de525d92ed112e0f8d2c2569add2b7cdb35c1f3a152bb84f289be493e20ba4d` |
| `tinfoil-snp-v0.15.8+gpu.igvm.manifest.json` | `083321a2a964e66be1a3afd1a08ace52fae0d401cbd8a50fc5e8c31043cd47a3` |
| `tinfoil-snp-v0.15.8.igvm` | `d93be863e3ade3f813d74162b0031d3b976d51b38924928aa5ff998002e9d340` |
| `tinfoil-snp-v0.15.8.igvm.manifest.json` | `c81145573817999ab06e1663eec2a72ac144cff801c326876ec1e3e81aaa1dbd` |
| `tinfoil-tdx-v0.15.8+gpu.igvm` | `b7163268552ac944a03dbeb6d30e70c9628d995f6416b026a1c8931a30519123` |
| `tinfoil-tdx-v0.15.8+gpu.igvm.manifest.json` | `3c545e44111c4c2dd4d813a8d59334d8df051e13f62c3bea64dba8538739c76b` |
| `tinfoil-tdx-v0.15.8.igvm` | `0939bfb8e3c90d4b7ade97eaf992f3a940b85f43f4351aa00779a8ae6265cf7d` |
| `tinfoil-tdx-v0.15.8.igvm.manifest.json` | `c135829e3cbe3a209b4e189d34ddce4fdab7005547e82ea3934cf769ae09be71` |
