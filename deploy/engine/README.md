# Engine deployments

One directory per Eidola-hosted engine deployment: `deploy/engine/<name>/<variant>/`, holding the deployment's `tinfoil-config.yml` and its `deployment.json` (the weights' architecture and provenance, the GPU count, and the TEE it is pinned on). `<name>` is for people (the model's family, say); a deployment is identified by the weights it serves: its node's `ENGINE_MODEL_ID` must be its `ENGINE_WEIGHTS_SHA256`, it is pinned under that hash in `releases/trust/engine-enclaves.json`, and the hash must have a served row in the model catalog (`models/`, see its README).

`deployment.json` names the weights' architecture, an implemented `eidola_common::architecture::Architecture` (`"architecture": "MimoV26Flash"`), which the gateway's build holds to the model's catalog row; a stub architecture (`MimoV26Pro` today) is refused. It names the TEE the deployment is pinned on, exactly one of `"sev_snp": {}` (AMD SEV-SNP: the pin is the release image's launch digest, the config's hash as HOST_DATA and the image's guest policy, as the gateway is pinned for clients) and `"tdx": {…}` (Intel TDX, with its machines: below). The platform publishes every release image for both. The committed GPU deployments are TDX; the CPU one is SEV-SNP.

A deployment's sizing (the VM's `cpus` and `memory`, its KV budgets and host tier) is not pinned: no report attests the machine's size, and a node sized past its machine refuses to boot or serves less. `eidola_common::engine_deployment::check_fits` says whether a sizing fits a VM and a supported GPU, and is the tool to size one with. A test in `eidola-common` runs it over every deployment here, on the GPU the `<variant>` directory names (`b300x1`).

A deployment's one container is the node's release image, `ghcr.io/eidola-ai/eidola-server-engine@sha256:<digest>` (built by `oci/eidola-server-engine/Containerfile`; `just engine-image` prints the digest a source tree builds to), with `ENGINE_KERNELS_DIR: "/opt/eidola/kernels"`, where that image ships the GPU kernels. Every deployment names the image its own tree builds: `just update-manifest` stamps that digest into each config before it re-measures the pins, and the artifacts workflow refuses a config naming any other.

The node reads every variable under the prefix `EIDOLA_ENV_PREFIX` names (read bare; it must match `^[A-Z][A-Z0-9_]*_$`), with no fallback to the bare name, as the gateway and the billing binary read their own. Secrets on the container platform are organisation-scoped and arrive under their own names, so a deployment's env must declare a prefix, and every other name in it carries that prefix: the committed configs set `EIDOLA_ENV_PREFIX: "ENGINE_"`, their env is `ENGINE_MODEL_ID`, `ENGINE_WEIGHTS_DIR`, …, and their secrets are `ENGINE_GATEWAY_TOKEN`, the token the gateway's `GATEWAY_ENGINE_TOKEN` carries, and `ENGINE_OTEL_EXPORTER_OTLP_ENDPOINT` and `ENGINE_OTEL_EXPORTER_OTLP_HEADERS`, where the node's telemetry goes (empty, it exports none). None is measured, so supplying or rotating one changes no pin. `ENGINE_GATEWAY_TOKEN` may list up to four tokens separated by whitespace, each a separately revocable caller credential: to rotate the gateway's token without a cutover, set it to the old and new tokens and restart the nodes, move `GATEWAY_ENGINE_TOKEN` to the new one and restart every gateway replica (each reads its token only at startup), confirm each reaches the nodes, then drop the old one and restart the nodes again. Another caller gets a token of its own in the same list. `just run engine-server` sets no prefix, so it uses the names as written.

A `cuda` deployment runs on the platform release's GPU image (`cvm-version: X+gpu@sha256:<that image's release manifest>`; the CPU image refuses GPUs) with `ENGINE_GPU_CC: "required"`, so the node checks its GPUs' confidential-computing mode before opening one; `not-required` is for unpinned development boots on a GPU without confidential computing, and the gateway's build refuses to pin it. A `cpu` deployment (the reference executor, with no GPU at all) runs on the release's CPU image (`cvm-version: X@sha256:<its manifest>`), attaches no GPU, asks for no GPU evidence (`expected_gpus` absent), and sets `ENGINE_KV_BLOCKS` in place of the CUDA executor's settings.

Four deployments are committed, all pinned and not launched: `mimo-v2.6-flash/b300x1/`, MiMo-V2.6-Flash on one B300, `qwen3.8-27b/b200x1/`, Qwen3.8-27B on one B200 (its machines the platform endorsements' `tdx-b200-1-5-20-prod`), `qwen3.5-2b/cpu16/`, Qwen3.5-2B on the cpu executor with no GPU, on SEV-SNP (16 vCPUs, 32 GiB, the prefix cache off), and `qwen4-35b-a3b/b200x1/`, Qwen4-35B-A3B on one B200 (the same machines as Qwen3.8-27B). Each one's weights pack is the modelwrap schema 1 pack of its catalog row's `repo@revision` (reproducible: `modelwrap --schema 1 <repo>@<revision>` rebuilds the reference from the repository).

Host sizing reserves a request's preparation and its life separately. Up to eight requests at once (`MAX_REQUESTS` if fewer) are read, parsed and prepared, each in a preparation slot of 1,032 MiB at the body and JSON-value caps: the body with both parses, then prompt normalization and tokenization at 22 times the body cap. The allocation tests cover NFC expansion, long pre-tokens, tool rendering and both body caps: the largest preparation increment in those cap-sized measurements is below 20 times the body, leaving over 10% margin. A request past the slots waits for one holding only its admission permit. Every admitted request (`MAX_REQUESTS`) then keeps, to its last token, its ids (48 bytes per position of `MAX_MODEL_LEN`), its output's reading and the chunks that give it out (992 bytes per token of the most a node generates for one request, 65,536 tokens or the window if smaller), what it keeps of its body (72 MiB at the caps: its tool schemas and stop sequences) and 2 MiB; `eidola-server-engine`'s `tests/live_memory.rs` measures each part. The derived reservations below include process headroom and block tables; GPU rows also show their host KV tier. The sizing calculations are covered by tests in `eidola-common`; the gateway's pin validation does not check that these reservations fit the committed VM sizes.

| Deployment | Admitted requests | Each live (MiB) | `host_memory_bytes` (GiB) | With host KV tier (GiB) | VM (GiB) |
|---|---:|---:|---:|---:|---:|
| MiMo-V2.6-Flash | 64 | 184 | 23.609375 | 87.609375 | 192 |
| Qwen3.8-27B | 64 | 148 | 21.32421875 | 133.32421875 | 192 |
| Qwen3.5-2B CPU | 8 | 90.25 | 12.76760864 | 12.76760864 | 32 |
| Qwen4-35B-A3B | 128 | 184 | 35.15625 | 147.15625 | 256 |

The CPU total is about 19.8 GB including its attention KV, recurrent-state buffers and 4.5 GB of mapped weights. Use this derived sizing for capacity decisions; estimates in hash-pinned configuration comments are informational.

Every deployment committed here must be pinned in `releases/trust/engine-enclaves.json`, and every pin there must match the files here: the gateway's build checks both directions and refuses to build otherwise. Layout, the pin's derivation, and the release-time measurement are in `crates/measure-enclave/AGENTS.md`.

## The image: platform release manifests

A pin's launch measurement (MRTD on TDX, the launch digest on SEV-SNP) is the measurement of the platform image its config's `cvm-version` names, in its TEE's form. The release manifest that `cvm-version` pins by hash is vendored verbatim at `releases/trust/cvm-releases/v<tag>/tinfoil-inference-v<version>-manifest.json`, where `<version>` is the config's version (including `+gpu` for GPU images) and `<tag>` the release number without that suffix. Every gateway build requires the manifest to be there, to hash to the config's pin, to describe that release, to state a launch with no measured boot (format 1, zero RTMRs), and to state exactly the pin's measurement for its TEE's image; anything else fails the build, naming the deployment. `measure-engine-enclaves` reads the same file by the same rule and checks that the image it names measures to it, and the `main` branch's artifacts workflow reruns that measurement from the published image on every run.

Choosing a release for a deployment (a new `cvm-version`) therefore vendors its manifest. It is a release asset of `tinfoilsh/cvmimage`; download it into an empty directory and compare its hash with the pin before copying it in (the build compares it again):

```bash
read -r tag commit < scripts/rebuild-platform-image/pin
V=${tag#v} F="tinfoil-inference-v$V+gpu-manifest.json"
curl -sfL -A curl/8 -o "$F" "https://github.com/tinfoilsh/cvmimage/releases/download/v$V/tinfoil-inference-v$V%2Bgpu-manifest.json"
shasum -a 256 "$F"   # must equal the @sha256: in cvm-version
mkdir -p releases/trust/cvm-releases/v$V && cp "$F" releases/trust/cvm-releases/v$V/
```

Then fetch the image the manifest names for the deployment's TEE (`tinfoil-tdx-v<version>.igvm` or `tinfoil-snp-v<version>.igvm` from `https://images.tinfoil.sh/cvm/`, `+` written `%2B`; `measure-engine-enclaves --images` lists them) and re-measure. A vendored manifest no deployment names fails the gateway's build, so remove it in the change that moves the last deployment off it. Rebuilding the release from source is a separate check, in `docs/contributing/rebuilding-platform-images.md`. Independently of all of this, `artifacts.yml`'s provider cross-check holds every pin to the provider's own tools (`tinfoil container config` for the config's measured digest, `cvmc measure` for the image) on the promotion PR, `main` and every release tag.

## The machines: platform endorsements

A TDX deployment's machine policy (TDX module, TD attributes, XFAM, TCB floors, QE vendor) and the hosts it may run on (by PPID) are never written by hand. The platform provider publishes them as signed platform endorsements, `platform-vX.Y.Z` releases of `tinfoilsh/cvmimage`, and `deployment.json` names one policy of one release, with the hash of that release's file, plus the three PCK platform flags the endorsements do not carry:

```json
"tdx": {
  "platform_endorsements": {
    "release": "platform-v0.1.11",
    "sha256": "ba0ccfbe8fb8a92d77a072ffeab362dc4b67faa0c88e7114eee7939ad9dd9548",
    "policy": "tdx-b300-prod"
  },
  "dynamic_platform": "true",
  "cached_keys": "true",
  "smt_enabled": "false"
}
```

The release is vendored under `releases/trust/platform-endorsements/<tag>/` (`platform-endorsements.json` and its Sigstore bundle, `attestation.sigstore.json`). `measure-enclave` and every gateway build verify it offline against the committed `releases/trust/sigstore-trusted-root.json` and derive the pin's policy and PPID allowlist from it; nothing in any build reads the network.

**Adopting a release** is the one step that downloads anything:

```bash
just engine-platform-endorsements platform-vX.Y.Z
```

It fetches the release's `platform-endorsements.json` and GitHub's attestations for its digest into an empty temporary directory, verifies them exactly as the build does (the provider's `.github/workflows/platform-release.yml` at exactly that tag, on a GitHub-hosted runner, logged in Rekor, about a file with that hash), and writes only what verified, then prints the file's hash and its TDX policies. Review the diff against the release it replaces (floors raised or lowered, machines added or retired), point each deployment's `deployment.json` at the new release and hash, re-measure (`measure-engine-enclaves`), and remove a vendored release no deployment names any more, except the newest, which stays as the baseline the drift check compares against. The gateway's build holds all of this: every TDX deployment names the newest vendored release, with no exception, and no vendored release but the newest is one nothing names. So the order of operations matters when a new release would cut a running deployment off (a machine it retires, a TCB floor its host does not meet):

1. Move that deployment to machines the new release accepts, or retire it: its directory, its pin, and its placement go first.
2. Then vendor the release and move every remaining deployment to it, in one change.

The scheduled `platform-endorsements-drift` workflow reports when the provider has published a release newer than the newest vendored one, or than one a deployment names.
