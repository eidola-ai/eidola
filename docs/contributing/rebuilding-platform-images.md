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
| v0.15.10 | 2026-12-18 | `ececdb1489253d0142cc7719f6efa7d5498df10c25dc829f526e2fb409bf410a` | `4b6b1a48e8e73df360118e160909fc6388cbba2da6fc70e34af73aa0bf814bfb` | every file byte-identical |
| v0.15.9 | 2026-12-16 | `fd61671855b4ef092e30ed08f80e6e9a6eb91cf9366f12613d58a5392290c164` | `f027ce7ed11fab97a5ca7bb58ed1398f8b02f519f02af03d92dd2f0e45c0943c` | every file byte-identical |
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

## Last rebuild log for v0.15.10 (2026-12-18)

All 17 published files and the checksum file itself reproduced byte for byte.

- [Source commit `c76a36d71ada2b8cb68d599998e600aaea731bde`](https://github.com/tinfoilsh/cvmimage/commit/c76a36d71ada2b8cb68d599998e600aaea731bde)
- [Release checksums](https://github.com/tinfoilsh/cvmimage/releases/download/v0.15.10/tinfoil-inference-v0.15.10-checksums.sha256) with SHA-256 `7be8767f2665a086a24107cebd33db57ecce06a8024f0167c1f39f700a6a376e`
- [GitHub Actions rebuild](https://github.com/eidola-ai/eidola/actions/runs/50330271339/attempts/1) on Linux x86-64

| Artifact | SHA-256 (published and rebuilt) |
| --- | --- |
| `cvmc-v0.15.10` | `c4d5f08db18d1e3a8bd897c9ea01e4bfbb2808cb550c435ac88e70658265f95c` |
| `tinfoil-inference-v0.15.10+gpu-manifest.json` | `4b6b1a48e8e73df360118e160909fc6388cbba2da6fc70e34af73aa0bf814bfb` |
| `tinfoil-inference-v0.15.10+gpu.initrd` | `a911d202298dea84397bfa45846cf55bf38fe426df784ec9f252380a4f284c7e` |
| `tinfoil-inference-v0.15.10+gpu.raw` | `00af679b84e788a14f437b1909df348fe07420bb166917bed9ae516d167455fc` |
| `tinfoil-inference-v0.15.10+gpu.vmlinuz` | `5c7a6d22ef0dd00fe550b5974aef136a0ab78836b6dbb884a724470b1ce3b53d` |
| `tinfoil-inference-v0.15.10-manifest.json` | `ececdb1489253d0142cc7719f6efa7d5498df10c25dc829f526e2fb409bf410a` |
| `tinfoil-inference-v0.15.10.initrd` | `a911d202298dea84397bfa45846cf55bf38fe426df784ec9f252380a4f284c7e` |
| `tinfoil-inference-v0.15.10.raw` | `48b99a5befa812fec0a1a54a2466f61d0554fc5f07d5758aeb900d9ac1a3112b` |
| `tinfoil-inference-v0.15.10.vmlinuz` | `0832496525e20437be2d02674af3720f1cf14299f04a920e28c489f00fbca3a7` |
| `tinfoil-snp-v0.15.10+gpu.igvm` | `611ea1356eee69f39c173f8c6ef333164e3997fcc11822bca3e74b8fdf327a9c` |
| `tinfoil-snp-v0.15.10+gpu.igvm.manifest.json` | `f0eff35ac2a56f4212112310342d7caa9b509068ee2b157934cc4a54d68655b2` |
| `tinfoil-snp-v0.15.10.igvm` | `e65247acd0f06e21b050a2ba01e7f1a191715a558e579e08850679fa12d4032b` |
| `tinfoil-snp-v0.15.10.igvm.manifest.json` | `ff7f444f3968648531e7ea0127b4a9650401bcfd82cf80fbc798a1f91d1d136a` |
| `tinfoil-tdx-v0.15.10+gpu.igvm` | `ecfa764cafdf406293d4dce3a869c244c16cf6d93d196f893599a492b75bf8ed` |
| `tinfoil-tdx-v0.15.10+gpu.igvm.manifest.json` | `532f9beb008f0ea7b564d7502270324a8c255612c54a52358ac1d6370a2b5bcd` |
| `tinfoil-tdx-v0.15.10.igvm` | `b953c0c592add8fdd2fffedac653c1b4a2ab01188b98230c744e09db5eb6e297` |
| `tinfoil-tdx-v0.15.10.igvm.manifest.json` | `ae87d03e9beec6ea18b061c2bec99102603ac84fef67113620cff00425dd2960` |
