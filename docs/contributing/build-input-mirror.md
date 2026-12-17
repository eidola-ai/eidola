# Build-input mirror

A release is built from a clean slate: tag builds use no layer cache and no binary cache, so every artifact a release attests comes from a fresh compile. That makes a release build fetch every one of its inputs from wherever it lives upstream — a tarball on a project's own web server, a base image on Docker Hub — and a release can fail for no better reason than one of those hosts being slow that hour. The build-input mirror removes that dependency: the inputs a release build reads are copied, ahead of time, into a store Eidola controls, and the release build reads them from there.

## Trust model

The mirror is an availability store, not a trusted one. Every input a release image is built from is already pinned in the source tree by its hash: a Containerfile `ADD` carries `--checksum=sha256:…`, every base image is named `FROM …@sha256:…`, and `Cargo.lock` records every crate's SHA-256. BuildKit and cargo verify those hashes themselves, whatever server the bytes came from. Nix takes a store path from a binary cache only when a key it trusts (cache.nixos.org's) signed it, or when the path is content-addressed and named by the hash of its contents, as every source a Nix build fetches is; and it holds every archive to the hash the path's metadata gives. A mirror that served the wrong bytes could make a build fail, but it could not change what a successful build produces.

The proxy in front of the mirror (`crates/eidola-input-mirror`) adds checks of its own. It never serves or uploads digest-addressed content (an image manifest or layer, a crate) whose bytes do not hash to the digest it was asked for, and it never serves mirrored content that does not match the key it is stored under. It publishes a URL's content only when it matches the URL's pin (below), so no upstream can put bytes in the mirror that no build would accept. In read-write mode it overwrites such an object with the verified copy it fetched upstream. Everything it uploads it has fetched itself, from the upstream named in the request. It fetches only from public addresses: a URL, a redirect or a host name's resolved address that is loopback, link-local, private or otherwise non-public is refused, so an upstream cannot point it at the runner's own network and have the answer published.

## Layout

The mirror is a Cloudflare R2 bucket, read anonymously at `https://mirror.eidola.ai` and written through R2's S3 API:

- `cache/sha256/<hex>` — content, keyed by its SHA-256.
- `cache/url/<hex>` — for a URL, keyed by the SHA-256 of the URL as written, a pointer whose body is the SHA-256 of the content last fetched from it.
- `release/…` — the same layout, reserved for the inputs of published releases.

Reads try `release/` first, then `cache/`. The proxy only ever writes `cache/`.

## The proxy

`eidola-input-mirror serve` listens on `127.0.0.1` and offers four interfaces:

- `/http/<URL>` fetches a URL. Containerfiles write every `ADD` of a URL as `ADD --checksum=sha256:… ${FETCH}https://…`, with `ARG FETCH=""` in the same stage. With `FETCH` unset the build fetches each URL from its host exactly as written; CI sets it to the proxy's `http://127.0.0.1:5055/http/`. Images built either way are identical: the proxy serves the same bytes, without the `Last-Modified` and `ETag` headers that vary between servers, and none of the stages holding these `ADD`s is a final image stage. `scripts/check-containerfile-fetch.py` (run by `just check` and in CI) fails on any URL `ADD` that is not pinned or does not take the prefix. BuildKit sends the proxy only the URL, so `input-mirror.sh start` hands the proxy every `ADD`'s pin in a pins file (`check-containerfile-fetch.py --pins`, the proxy's `--pins`).
- `/v2/…` is the OCI pull API, configured in BuildKit as a mirror of `docker.io`. Manifests and blobs requested by digest are served from the mirror, or fetched from Docker Hub's registry (with its anonymous token flow), verified, served and stored. A manifest requested by tag is passed through from Docker Hub and never stored: tags move, and nothing a release builds is named by tag alone.
- `/crates/` is a sparse cargo registry in front of crates.io. Its `config.json` has cargo download each package as `/crates/download/<name>/<version>/<sha256>`, so packages are content named by digest, like image blobs; index files are handled like `/http/` URLs. Containerfiles fetch crates with `cargo-fetch` (`oci/cargo-fetch.sh`) rather than `cargo fetch`, in a stage with `ARG CRATES=""`. With `CRATES` unset it is `cargo fetch`; CI sets it to the proxy's `http://127.0.0.1:5055/crates/`, and the script has cargo fetch through the proxy, then moves the registry directories cargo names after the proxy to the names it gives crates.io's, as though it had fetched from crates.io. The offline build that follows compiles the same files at the same paths under the same package identities either way, so the images are identical; the paths matter because they are compiled into binaries. (Index files are served with their content's hash as `ETag`, without which cargo would not use its cached copies offline.) Cargo holds the index to the lockfile's checksums and builds from each package's own manifest, so a wrong index file can make a build fail but cannot change what it builds. `check-containerfile-fetch.py` fails on any `cargo fetch` in a Containerfile, and on `cargo-fetch` in a stage without `ARG CRATES`.
- `/nix/` is a Nix binary cache in front of cache.nixos.org, which CI's Nix jobs use as their substituter (`input-mirror.sh nix`). A store path's metadata (its `.narinfo`) is handled like a `/http/` URL. Its archive (a NAR) is named by a hash, of the file or of the archive inside it, so its URL never changes what it serves: the mirror is read first, and Nix holds the archive to the hash its metadata gives. A path that no source has is not a miss: Nix asks for every path before it builds it, and builds what no substituter has; the record notes it as absent. What a build fetches itself rather than substitutes (sources, toolchains, crates, flake inputs) cache.nixos.org does not have. `/nix/upload/` takes it, in read-write mode, as a binary cache `nix copy --to` writes: `input-mirror.sh nix-upload` uploads every content-addressed path in the store that a fixed-output derivation produced or that is a flake input, and every path cache.nixos.org signed, with its signature: the proxy is built before it becomes the substituter, and what that build substituted is reused without being asked for again (`eidola-input-mirror nix-uploads`; `nix copy` skips what the mirror already holds). It stores an archive only when it hashes to its name, and metadata only when its archive is in the mirror and it carries a content address or a signature, for Nix to check.

Pinned downloads made on the runner rather than in BuildKit go through `/http/` too, naming their pin in the request: `${HOST_FETCH:+${HOST_FETCH}sha256:<hex>/}<url>`, where CI sets `HOST_FETCH` to the proxy's `/http/`. They are the platform's confidential-VM release files the enclave measurements are computed from (`verified_download` in `scripts/artifact-manifest.sh`, the provider cross-check's `get`, the `engine-enclaves` job), and the Android build tools (`mobile/android/tools/fetch.sh`). Each is held to its pin, or to its build provenance where the pin comes from a file that is itself attested, before anything uses it. The provider's release checksums are such a file: the cross-check downloads them unpinned, verifies their attestation, then asks the proxy for them again pinned to their hash, which publishes them.

It runs in one of three modes:

- **read-write** — a miss is fetched upstream, verified, served and uploaded to `cache/`.
- **read-through** — a miss is fetched upstream and served; nothing is ever written. Read-write without write credentials falls back to this, with a warning.
- **mirror-only** — upstream is never contacted; a miss is an error.

Content named by digest is looked up in the mirror first. A URL is fetched upstream first and the mirror is only its fallback, so the URL's pointer always follows its current content: a URL whose content changed, and whose `ADD` checksum was updated to match, never gets the old bytes back from the mirror. A pinned `/http/` URL is held to its pin both ways: upstream content matching none of its pins is neither served nor published, and the mirror is then looked up by the pins themselves, not by the URL's pointer. The content of a URL with no pin is served but never published.

Every request's outcome is appended to a JSON-lines record: what was served and from where, every miss, every absent Nix path, every upload, every URL served without a pin and every upstream answer that did not match its pin. The record matters most in mirror-only mode, because BuildKit treats a registry mirror as optional: when the proxy cannot serve an image, BuildKit quietly fetches it from Docker Hub itself and the build succeeds. `eidola-input-mirror check` reads the record and fails a mirror-only run that missed anything, and any run whose proxy did not stop cleanly: a proxy that died partway leaves BuildKit pulling from Docker Hub unrecorded. Nix is as forgiving: configured with other caches too, it substitutes from them, so `check --nix` fails a job whose Nix builds asked the proxy for nothing.

## In CI

The image builds in `artifacts.yml` and the mobile bundle reproducibility workflows prepare the proxy before starting BuildKit. They route `docker.io` pulls, Containerfile `ADD`s and crates through it, then check and upload its record. Release jobs that download platform files or Android tools on the runner (`HOST_FETCH`) also use the proxy. The provider cross-check stops it before running any provider binaries.

The Cargo jobs compile the proxy from crates pinned by `Cargo.lock`. Outside tag builds they can reuse the executable across jobs with matching sources, toolchain, runner distribution and architecture. Only `main` saves it. The independent provider cross-check always builds its own copy.

The Nix jobs (`apple`, `linux-gui`, `linux-deb-arm64`) build the proxy with `nix build .#eidola-input-mirror` on runners that may lack Cargo. They set `NIX_CONFIG` to override the substituters that `cachix use` writes to the user's configuration. The proxy replaces cache.nixos.org and comes before all other configured caches, including Cachix. On pushes to `main`, the jobs upload what their builds fetched before stopping the proxy. At shutdown, they check that Nix used it.

Each mobile workflow routes crates through the proxy in the build that uses the pinned BuildKit. The Docker engine's own builder runs its steps in a separate network that cannot reach the proxy. Comparing the two builds also checks that fetching through the proxy produces the same result as a plain `cargo fetch`.

- **Tags (`v*`) run mirror-only.** A release build fetches no image input from upstream, and the job fails if it tried. Crates, the platform's release files, the Android tools and the Nix builds are the exception for now: a tag leaves `CRATES` and `HOST_FETCH` empty and fetches them from their hosts, and its Nix jobs run no proxy and substitute from cache.nixos.org, until `main` has filled the mirror with them.
- **Pushes to `main` run read-write**, holding the write credentials of the `mirror-write` environment, which only `main` may use. The environment names the bucket in two variables, `MIRROR_S3_ENDPOINT` and `MIRROR_S3_BUCKET`, and holds its access key pair in two secrets, `MIRROR_S3_ACCESS_KEY_ID` and `MIRROR_S3_SECRET_ACCESS_KEY`; for the Nix jobs it also holds `CACHIX_AUTH_TOKEN`, which they push the project's binary cache with. (Pushes to `next` fill that cache too, before a promotion, with a token of their own from the `cachix-write` environment: `.github/workflows/nix-cache.yml`.) They also build without any layer cache, exactly as a tag does, and without the caches of the platform's release files and the Android tools. A push to `main` is therefore a full rehearsal of the release that may follow it: it fetches every input the tag will need, and so fills the mirror before the tag replays it.
- **Everything else** (pull requests, forks, the scheduled checks) runs read-through: the mirror is a fallback, never written.

## What is mirrored

The mirror covers the image builds' own inputs: every Containerfile `ADD` of a URL (source tarballs, patches, the `wasm-bindgen` crate), every base image BuildKit pulls from Docker Hub, and the crates the image builds fetch; the platform's release files and the Android build tools; and the desktop Nix builds' inputs, what they substitute from cache.nixos.org and what they fetch themselves. Crates, release files, tools and Nix inputs are not yet read from it on tags.

These inputs of a release are not yet mirrored:

- crates from crates.io on tags, and in the jobs that build on the runner rather than in an image (the proxy itself among them); git dependencies, fetched from their repositories (on GitHub, with a submodule on the Tor Project's GitLab) by the image builds and, as the Nix builds evaluate, by those too;
- the Nix installer, and the GPU kernel image's Nix build (inside BuildKit): its nixpkgs, `cache.nixos.org` and the CUDA toolkit;
- images the runner's Docker daemon pulls outside BuildKit: the BuildKit image itself, the QEMU emulator, and the Nix image the Linux desktop packages are built in.

Two parts of the design are not yet in place: copying a release's inputs into `release/` (the record's `served` events name every input's digest and URL, which is what that step needs), and the lifecycle rule that expires unused objects from `cache/`.

## Running it locally

```sh
cargo build --release -p eidola-input-mirror
target/release/eidola-input-mirror serve --mode read-through --record /tmp/mirror.jsonl
FETCH=http://127.0.0.1:5055/http/ CRATES=http://127.0.0.1:5055/crates/ docker buildx bake …
```

`--store-dir DIR` keeps the mirror in a local directory instead of R2 (writable in read-write mode). A `docker-container` builder reaches a proxy on the host at `host.docker.internal` on Docker Desktop, or at `127.0.0.1` when created with `--driver-opt network=host`; to send its `docker.io` pulls through the proxy, create it with a BuildKit configuration naming the proxy as a `docker.io` mirror, as `artifacts.yml` does.
