# Rebuilding the platform's boot images

The gateway and every inference engine boot confidential-VM images built by our hosting platform from [`tinfoilsh/cvmimage`](https://github.com/tinfoilsh/cvmimage). Eidola pins each image by hash (`cvm-version` in each `tinfoil-config.yml`) rather than building it in our own release pipeline.

This runbook documents how to independently rebuild a pinned `cvmimage` release from its public source, confirm byte-for-byte parity with the published files, and record the result.

**When to run this:** Before attesting a release and whenever any `cvm-version` pin changes. After verifying a new release, update the rebuild comment above `cvm-version` in every `tinfoil-config.yml` that pins it (a comment is not part of a config's measured form, so this leaves `HOST_DATA` / `MRCONFIGID` unchanged on releases from 0.15.5-rc.1 on; on earlier releases the file's own bytes are measured, so it changes them), prepend a row to **Rebuilt releases** below, and replace the **Last rebuild log** section at the bottom.

Helper scripts live in [`scripts/rebuild-platform-image/`](../../scripts/rebuild-platform-image/) (`Dockerfile`, `install-nix.sh`, `build.sh`, `compile-igvm.sh`, and `release.sh`). When bumping to a new `cvmimage` release, update its tag, commit hash, and Nix pins in those scripts first.

## Rebuilt releases

Every `cvmimage` release rebuilt so far, with the SHA-256 of its CPU release manifest (pinned by the gateway's `cvm-version`) and GPU release manifest (pinned by GPU engines' `cvm-version`).

> [!IMPORTANT]
> **Do not delete older rows.** `crates/tinfoil-verifier`'s `the_gateway_capture_record_is_the_release_it_names` test parses this table directly to assert that every captured gateway fixture belongs to a rebuilt release listed here.

| Release | Rebuilt | CPU manifest SHA-256 | GPU manifest SHA-256 | Result |
| --- | --- | --- | --- | --- |
| v0.15.6 | 2026-12-04 | `4cd5668429c44a411c7d5386f3ab02da41c058254c45565421328cb19cbaa72d` | `7fa7abc415cfddbeb6b88a9f9746212fc97cb6d091bc492b00f2e996e5382c11` | every file byte-identical |
| v0.15.4-rc.2 | 2026-11-20 | `689c945f62d8f8507d5051dfdc97abc019e7ea5c9cc153557fe8b6850db45dc2` | `de67844398b970d5bbddd9ab42f7cded933b49d268ca0b7f8e86861b2e1f2094` | every file byte-identical |
| v0.15.3-rc.1 | 2026-11-11 | `ddd2e76a629df1bd4ec507441a387ac5db010ebc1bda3e372756e095df8692eb` | `1421cbb45dc428f6270d106d8eb68faab3ce7ca02ff2fbb2dc0968605004579f` | every file byte-identical |

## Procedure

### Prerequisites

- **Docker** (native `linux/amd64`, or Apple Silicon with Docker Desktop + Rosetta x86_64 emulation enabled).
- **Memory:** Allocate at least **16 GB** to the Docker VM (14 GB+ for the GPU build container — the GPU kernel's final `vmlinux` link exceeds 12 GB under parallel jobs, so the GPU build runs with `JOBS=1`).
- **Disk:** About **25 GB** free (~15 GB for the Nix store volume and ~8.5 GB in the scratch directory for published and rebuilt `.raw` disks).
- **Isolation:** Do not pass `--privileged`, do not mount the Docker socket, and do not mount your home directory or credentials. Containers receive only the scratch directory, named volumes for `/nix` and the builder's home, and network access for Nix substitutes and fixed-output fetches.

Set `V` to the `cvmimage` release tag, `R` to an empty working directory outside the repository, and `S` to the repository's `scripts/rebuild-platform-image` directory.

### 0. Fetch the published release and check it against our pins

```sh
V=v0.15.6
mkdir -p "$R/published" && cd "$R/published"

for f in \
  "tinfoil-inference-$V-manifest.json" \
  "tinfoil-inference-$V%2Bgpu-manifest.json" \
  "tinfoil-inference-$V-checksums.sha256"
do
  curl -sfL -A curl/8 -O "https://github.com/tinfoilsh/cvmimage/releases/download/$V/$f"
done
mv "tinfoil-inference-$V%2Bgpu-manifest.json" "tinfoil-inference-$V+gpu-manifest.json"

for f in \
  "cvmc-$V" \
  "tinfoil-inference-$V."{initrd,vmlinuz,raw} \
  "tinfoil-inference-$V+gpu."{initrd,vmlinuz,raw} \
  "tinfoil-"{snp,tdx}"-$V.igvm"{,.manifest.json} \
  "tinfoil-"{snp,tdx}"-$V+gpu.igvm"{,.manifest.json}
do
  curl -sfL -A curl/8 -o "$f" "https://images.tinfoil.sh/cvm/$(printf %s "$f" | sed 's/+/%2B/g')"
done

# Confirm the manifest hash matches the gateway's cvm-version pin and all checksums pass:
shasum -a 256 "tinfoil-inference-$V-manifest.json"
sed 's#  \./#  #' "tinfoil-inference-$V-checksums.sha256" | shasum -a 256 -c
```

The download is about 4.4 GB (mostly the two ~2.17 GB `.raw` disks).

### 1. Build the builder image and install pinned Nix

`Dockerfile` starts from a digest-pinned `debian:bookworm-slim` image with `curl`, `xz-utils`, `ca-certificates`, and `git`, and writes `/etc/nix/nix.conf` (`sandbox=true`, `sandbox-fallback=false`, `restrict-eval=true`, `allowed-uris=https://github.com/NixOS/nixpkgs/archive/`). `install-nix.sh` follows upstream's `nix/install.sh`, verifying the Nix tarball checksum, installing single-user (`--no-daemon`), and asserting the expected Nix store path and settings.

```sh
cd "$S"
docker build --platform linux/amd64 -t cvmrepro-builder:1 .
docker volume create cvmrepro-nix
docker run --rm --platform linux/amd64 -v cvmrepro-nix:/nix \
  debian:bookworm-slim@sha256:734a72b3d6142a71993b4bc580ca01d8ca687f77a2c422d96a961d3376b179bc \
  chown 1000:1000 /nix

SEC="--security-opt seccomp=unconfined --security-opt systempaths=unconfined"
docker run --rm --platform linux/amd64 $SEC \
  -v cvmrepro-nix:/nix -v cvmrepro-home:/home/builder \
  -u builder cvmrepro-builder:1 install-nix.sh
```

### 2. Build `cvm-compiler` and both shipping images

`build.sh` clones the `cvmimage` tag into the builder's home volume, refuses to continue unless `HEAD` matches the exact expected commit hash and the tree is clean, and runs `nix-build -I . -A <attr>` for each target.

```sh
# CPU variant + cvmc compiler
docker run --rm --platform linux/amd64 --memory 12g --cpus 12 $SEC \
  -v cvmrepro-nix:/nix -v cvmrepro-home:/home/builder -v "$S:/scripts:ro" \
  -u builder cvmrepro-builder:1 /scripts/build.sh cvm-compiler shipping-image

# GPU variant (JOBS=1 and >=14 GB RAM to avoid OOM during vmlinux link)
docker run --rm --platform linux/amd64 --memory 14g --cpus 12 -e JOBS=1 $SEC \
  -v cvmrepro-nix:/nix -v cvmrepro-home:/home/builder -v "$S:/scripts:ro" \
  -u builder cvmrepro-builder:1 /scripts/build.sh variants.gpu.shipping-image
```

### 3. Compile IGVM images and compare against published checksums

`release.sh` runs upstream's unmodified `image/release-igvm.sh` using `jq`, `coreutils`, and `gawk` from the pinned nixpkgs, verifies every rebuilt output against the published checksums file, and compares the regenerated checksums file byte for byte with `cmp`.

```sh
docker run --rm --platform linux/amd64 --memory 8g $SEC \
  -v cvmrepro-nix:/nix -v cvmrepro-home:/home/builder \
  -v "$R/out:/out" -v "$R/published:/pub:ro" -v "$S:/scripts:ro" \
  -u builder cvmrepro-builder:1 /scripts/release.sh
```

*(For a smaller, offline check with `--network none`, `compile-igvm.sh` runs `cvmc build` and `cvmc measure` standalone over any given kernel, initrd, and root hash.)*

### 4. Clean up

```sh
docker volume rm cvmrepro-nix cvmrepro-home && docker image rm cvmrepro-builder:1
```

## Deviations and host notes

1. **Single-user Nix in a container instead of `nix/install.sh --daemon`.** Upstream's installer expects systemd and refuses a pre-existing `/nix`. The Nix tarball, checksum, store path, and `nix.conf` settings match upstream.
2. **`filter-syscalls = false` under Rosetta.** On Apple Silicon under Rosetta, Nix cannot load its `x86_64` seccomp BPF filter (`Invalid argument`). That filter blocks setuid/setgid and xattr/ACL creation inside builds — hardening that does not affect NAR output. On a native `x86_64` Linux host, leave `filter-syscalls` at its default (`true`).
3. **Container flags `seccomp=unconfined` and `systempaths=unconfined`** (without `--privileged` or added capabilities). Nix's build sandbox requires `unshare(CLONE_NEWUSER)` and `/proc` mounts, which Docker's default seccomp profile and masked `/proc` reject.
4. **Pinned nixpkgs `jq` for `release-igvm.sh`.** Upstream's CI workflow uses whatever `jq` sits on the runner; manifest bytes depend on `jq`'s JSON formatting, which nixpkgs's `jq 1.8.2` reproduced identically.
5. **Single cross-host rebuild.** Running this once independently compares against the provider's CI build; `--check` repeated builds are not run here.

## What a rebuild does and does not establish

**What it establishes:** The published bytes are the deterministic output of that commit's Nix graph — public source plus the hash-pinned external inputs listed below.

**What it still trusts:**

- **The NixOS binary cache (`cache.nixos.org`).** Substituters stay enabled to match upstream's build configuration (~480 signed store paths come from the cache: compilers, binutils, `systemd-repart`, `erofs-utils`, bootstrap Go, etc.). The measured guest outputs themselves are built locally: kernel, `nvidia-open` modules, Go toolchain, Tinfoil Go binaries, initrd, rootfs, disk images, `cvmc`, and `nvattest`. Passing `--option substituters ''` would eliminate cache trust at a steep wall-clock cost.
- **Hash-pinned binary archives inside the measured rootfs (not built from source):**
  - Ubuntu 26.04 `.deb` packages from `snapshot.ubuntu.com` (`libc6`, `ca-certificates`, `e2fsprogs`, `iproute2`, `nftables`, `busybox-static`, etc.).
  - Prebuilt static Docker binaries (`dockerd`, `containerd`, `containerd-shim-runc-v2`, `runc`).
  - GPU variant only: NVIDIA userspace libraries, fabric manager, `persistenced`, container toolkit, and GPU firmware blobs (from NVIDIA's CUDA apt repo).
  - *(The kernel itself is built from Ubuntu's `linux-source` deb, and NVIDIA kernel modules are built from the open-source `nvidia-open` tree.)*
- **Network during the build:** Only fixed-output derivations (which declare their hash before fetching) and the pinned nixpkgs tarball (`restrict-eval` with one allowed URI); Nix sandboxing remains on.
- **Release tooling outside Nix:** Upstream's workflow runs `release-igvm.sh` using the runner's `jq` and `sha256sum`.

**Checked separately:** Sigstore build-provenance attestations on the release files are verified by `scripts/artifact-manifest.sh --verify-attestations`, and `measure-enclave`'s known-answer tests verify that Eidola's independent measurement calculation reproduces all four launch digests from the IGVM images.

## Last rebuild log: v0.15.6 (2026-12-04)

**Result:** All 17 entries in `tinfoil-inference-v0.15.6-checksums.sha256` — both variants' kernel, initrd, raw disk, SEV-SNP and TDX IGVM images and their `cvmc` manifests, both release manifests, and `cvmc` — plus the checksums file itself rebuilt **byte-identical** (`cmp`).

- **Source:** `https://github.com/tinfoilsh/cvmimage`, annotated tag `v0.15.6` (tag object `bf291e35cc7ae48e358d5efe14286693e37102a3`, commit `dcdd74d3872c9dda6e6b59054c705839634260d0`, 2026-12-01; tag is unsigned so the commit hash is the pin).
- **Upstream pins:** unchanged from `v0.15.4-rc.2`: Nix 2.35.1; nixpkgs `f49e816f5626998d0b70d713bd2cdc70d2207c56`; Ubuntu snapshot `20261027`; `docker-29.6.2.tgz`; `linux-source-7.0.0`; NVIDIA CUDA apt `595.71.05`; 477 Hydra cache paths.
- **Host:** Apple Silicon Mac, Docker Desktop 29.10.1 (32 GB Linux VM, Rosetta `x86_64` emulation enabled).
- **Wall-clock time (~1 h 14 min total):** fetch and check 3m 27s · `cvm-compiler` (cold store) 7m 30s · CPU `shipping-image` 16m 11s · GPU `shipping-image` (`JOBS=1`) 46m 24s · `release-igvm.sh` 37s. Scratch directory ~8.2 GB.
- **Changes from `v0.15.4-rc.2`:** The guest boots only from a JSON config, and the measured config is its canonical JSON form (tinfoil-config v0.3.x `yamlconfig`; from `v0.15.5-rc.1`), so HOST_DATA / MRCONFIGID are the SHA-256 of that form, not of the YAML file. Debug mode is now read from the measured config (the host's debug toolbox is part of the config, so it changes the config hash and no pin accepts it). Both kernels are byte-identical to `v0.15.4-rc.2`'s; the initrd changed and is identical for both variants. SEV-SNP guest policy (`0x30133`) and every pin above are unchanged.
- **Launch values (matched published & `measure-enclave`):** CPU SEV-SNP `34980d38…02a7`, CPU TDX MRTD `f95f7ad6…1942`, GPU SEV-SNP `e0fd1723…9927`, GPU TDX MRTD `788d62bf…0c17`, CPU dm-verity root `566fb19e…1086`.

| Artifact | SHA-256 (published = rebuilt) |
| --- | --- |
| `tinfoil-snp-v0.15.6.igvm` (pinned `igvm_sha256`) | `42fff5214bf3efb3916d79eb7d4aaa6dc0fb29d66c756329b3f8244d553d78d6` |
| `tinfoil-inference-v0.15.6-manifest.json` (gateway and CPU engine `cvm-version` pin) | `4cd5668429c44a411c7d5386f3ab02da41c058254c45565421328cb19cbaa72d` |
| `tinfoil-inference-v0.15.6+gpu-manifest.json` (GPU engines' `cvm-version` pin) | `7fa7abc415cfddbeb6b88a9f9746212fc97cb6d091bc492b00f2e996e5382c11` |
| `tinfoil-tdx-v0.15.6.igvm` | `6b40329695a153cdc1f341accdd651637b1d5d208a00aa3baedf8cc891f2aebe` |
| `tinfoil-snp-v0.15.6+gpu.igvm` | `a08d4c77b9ab2e275c5a0aded444793c6c35d5b1d64a245a6e55d1d4bb00c49a` |
| `tinfoil-tdx-v0.15.6+gpu.igvm` | `43f7f92ff0c2b1956c9b47acd6bb69dc639b814a8ee6f95974ff22b4044b7483` |
| `tinfoil-inference-v0.15.6.vmlinuz` (identical to `v0.15.4-rc.2`) | `e71c23ddd20d70972dd215bb188b35bce907c291c10ae5070683818832b57915` |
| `tinfoil-inference-v0.15.6+gpu.vmlinuz` (identical to `v0.15.4-rc.2`) | `3819a7d90aa695fc70c54c10716c038f637990192eb3b6693a73a4b060705c82` |
| `initrd` (identical for both variants) | `5e353bf4a2d96811e8b0a4e50a6645cdbc1c5b6d02db659f94af9b473b878cdb` |
| `tinfoil-inference-v0.15.6.raw` | `4b127a9ff5954f797f6a2ab9ee278a4afb0dec712d1e0943acea37da44312a85` |
| `tinfoil-inference-v0.15.6+gpu.raw` | `4b0fb56f1bfded137ed6cedc0b4e4c581aec51cb381c2e29fe7b02d02bfc8e4d` |
| `cvmc-v0.15.6` | `c9ab3cfe13a2337c6851905bef81ada641d547a443bee13b3e8602f2ab4c2375` |
