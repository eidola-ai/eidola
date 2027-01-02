# Eidola

This is an early work in progress. This repository is intended as a monorepo for [Eidola](https://www.eidola.ai), and will include many different kinds of files, from functional code to configuration to documentation.

Over the coming months, its shape will change substantially as we port several external proofs-of-concept into a coherent, maintainable single source of truth.

## Licensing

Eidola is open source under per-component licenses: the server is AGPL-3.0-only, the app layer (app core, GUI, CLI) is GPL-3.0-only, and the reusable libraries, utilities, and everything else default to MIT OR Apache-2.0; documentation and website content are CC-BY-4.0. [`LICENSE.md`](LICENSE.md) is the full map, including the trademark notice and the carve-out for Eidola, Inc.'s legal documents.

## Documentation

For an explanation of how Eidola works, what it commits to, and what it doesn't yet defend against, start with [`docs/paradigm.md`](docs/paradigm.md). The full documentation index is at [`docs/README.md`](docs/README.md), and includes:

- [Privacy guarantees](docs/privacy-guarantees.md) — the specific properties human attestants commit to with every release.
- [Threat model](docs/threat-model.md) — who Eidola defends against, who it doesn't.
- [Architecture](docs/architecture.md) — how the client, gateway, and inference engine fit together.
- [Verifiable releases](docs/releases.md) and [apps & platform verification](docs/apps.md) — how new code becomes trustable and how downloads verify on each platform.
- [Known gaps](docs/gaps.md) — what we don't yet defend against.

## Contributing

Pull requests are checked for CLA coverage. Every Git author and committer email in a PR must match an entry in `CLA-SIGNERS.txt` for the current hash of `CLA-INDIVIDUAL.md` or `CLA-CORPORATE.md`.

To sign, add the appropriate entry to `CLA-SIGNERS.txt` in a commit to this repository. The signer entry plus the relevant Git history are the signature record; there is no separate PDF or email flow.

## Developing

**Prerequisites:** `rustup`, `direnv`, `docker`

The Rust toolchain version is pinned in `rust-toolchain.toml` (the Rust of the pinned StageX release that builds the server images) and installed automatically by rustup. On first `cd` into the repo, `direnv` builds the pinned Rust-based dev tools (including `just` itself) from `crates/devtools/` and puts them on `PATH`, so `rustup` + `direnv` is the whole setup — no separate `just` install. Run `just` to see all available recipes.

All Rust workspace packages live under `crates/`, including the code generation binary `generate-openapi` and operational utilities such as `tinfoil-shim-mock` and `measure-enclave`. `crates/devtools/` is its own small workspace, excluded from the main one, that version-pins upstream Rust-based dev tools — `just`, the [rumdl](https://rumdl.dev/) markdown linter, and [cargo-deny](https://github.com/EmbarkStudios/cargo-deny) — in its own `Cargo.lock`; `.envrc` builds them and direnv exposes them on `PATH`. `just check` runs rumdl and cargo-deny, and `just lint-md-fix` applies auto-fixes.

On macOS, we recommend the optional [post-checkout hook](scripts/hooks/post-checkout) for parallel Git worktrees, especially when running multiple coding agents. It uses APFS copy-on-write to seed `target/` and `crates/devtools/target/` independently from other worktrees on the same volume. Enable it only if you trust their build artifacts. From the main checkout, `cp -nv scripts/hooks/post-checkout .git/hooks/` installs it in Git’s default hooks directory without replacing an existing hook.

### Run a separate development profile

Leave your installed Eidola running. In a development shell, select an absolute directory for the build from this checkout.

```bash
export EIDOLA_PROFILE_DIR="$HOME/.eidola-dev"
just run gui                  # or just run cli serve for a headless owner
```

In another terminal, use the same environment variable or pass the directory explicitly.

```bash
just run cli --profile-dir "$HOME/.eidola-dev" proxy status
```

Both the GUI and the CLI accept `--profile-dir DIR`, which takes precedence over `EIDOLA_PROFILE_DIR`. The profile keeps preferences in `DIR/config/config.toml` and the database, lock and control socket in `DIR/data/`. A new profile starts with the built-in service pins and no accounts or conversations. With neither option set, Eidola uses the usual platform directories. Keep the path short enough for the Unix socket at `DIR/data/eidola.sock`.

To test against the local stack, export the variable **before** running `just client-local` and keep it set for `just client-reset`. Stop only the owner of that profile for offline changes. If both profiles serve inference over HTTP, choose different ports with `eidola proxy configure --port`. The Linux `eidola service` commands manage the default profile only. On macOS, `just run gui` opens a separate process. To launch a built bundle directly, use `open -n /path/to/Eidola.app --args --profile-dir "$HOME/.eidola-dev"`.

### Server

The server requires environment variables to work correctly. See .env.example. Every database connection is verified TLS; `sslmode=disable` is refused. For local development, `DATABASE_URL=postgres://eidola@localhost/eidola?sslmode=verify-full` reaches the Postgres container from `compose.yaml`, which serves only TLS with a certificate from a private root that `scripts/dev-postgres-tls.sh` makes; `DATABASE_SSL_CERT` is that root (`.dev-certs/postgres/ca.pem`), which `just services` writes into `.env.local`. For production, point `DATABASE_URL` at an external Postgres with `sslmode=verify-full`, and provide `DATABASE_SSL_CERT` only if the database's certificate does not chain to the default WebPKI roots.

The local stack serves the released **Qwen3.5-2B** checkpoint through Eidola's CPU engine: client → gateway shim → gateway → engine shim → CPU node. It exercises attestation verification, anonymous credential issuance, charging and refunds. The shims supply mock hardware evidence; this is a development environment, with no confidential-computing guarantee.

Install Docker and Python 3.11+ alongside the Rust development tools. No GPU, CUDA toolkit, Nix or Stripe account is needed for local chat. The first start downloads about **4.6 GB** from the catalog's pinned Hugging Face revision and verifies every file; subsequent starts reuse it. Allow about 16 GB of memory for Docker and the stack. The CPU executor is the numerics reference, so expect slow generation, especially for the app's longer prompts. Only `qwen3.5-2b` has local placement; other catalog models return unavailable. `just test-dev` checks the development scripts and Compose configuration without starting services.

**Full container stack:**

```bash
just dev                     # build, download/verify, seed placement, wait for readiness
just dev-test                # optional: a paid chat through the whole stack
                             # uses a temporary app profile, no OS trust changes
docker compose logs -f
just down                    # keeps database, certificates and downloaded weights
```

**Host gateway:** keep the CPU node, database, shims, account service, and optional billing worker in containers while rebuilding the gateway with Cargo:

```bash
just services                # also writes the complete host environment to .env.local
just dev-gateway              # source .env.local and run the development entry point
# In another terminal: just dev-test
```

Switching to `just services` stops the container gateway and updates placement for the host's network; switching back to `just dev` updates it for Docker. Stop a host gateway before switching back. `just db-reset` is destructive: it recreates the local server database; rerun `just dev` or `just services` afterwards to restore placement, and use a fresh local account/wallet.

**Load harness:** `just load` measures the paid gateway path and the account service without the CPU stack or its weights. It starts its own disposable Postgres container (or a fresh database on a loopback server given with `--database-url`), a mock engine node behind the attestation shim mock, and optimized builds of the account service and the development gateway, then runs paid chat at an arrival rate and size mix, unauthenticated load against the pre-payment limits, registration, issuance and recovery, and the same paid load with the database slowed, reset and partitioned. It prints aggregate latencies, refusals by status, the settlement of every spend, readiness and the gateway's resident memory (`just load --help` for the knobs). `just load-smoke` is the seconds-long run CI makes.

Both modes expose loopback-only endpoints: PostgreSQL `localhost:5432` (verified TLS), the client shim `https://localhost:8443`, the engine shim `https://localhost:8453`, the account service `http://localhost:8081`, and the container gateway `http://localhost:8080`. The native CPU development image builds for the Docker host's architecture (ARM64 or x86-64); the small StageX PostgreSQL image still uses amd64 emulation on ARM. The host gateway binds `0.0.0.0:8080` so Docker can reach it. These are local development images; release image builds remain unchanged.

The **development gateway is a separate entry point**, `cargo run -p eidola-server-gateway --features local-dev --example local_gateway`. It shares the production startup but substitutes one explicit mock engine deployment, local CA roots and `dev-writable` storage. It still verifies the handshake, exact catalog weights and bearer token, and refuses to start unless its engine passes the probe. The production `eidola-server-gateway` binary always uses compiled production pins and read-only storage, including when built with that feature. Plain `cargo run -p eidola-server-gateway` is therefore not the local chat entry point.

Optional settings go in `.env` (see `.env.example`); it is not needed for the defaults. Set `EIDOLA_DEV_WEIGHTS_DIR` to reuse a checkpoint elsewhere; its covered files must match `models/qwen/qwen3.5-2b.toml` exactly. The default directory is `.dev-models/qwen3.5-2b/`, outside the Docker build context. Interrupted downloads reuse completed, verified files and retry the incomplete file; a changed existing file is refused rather than overwritten.

To use your GUI or CLI with the stack, follow **CLI** below (`just client-local`, including the printed OS trust command). A fresh local account can be funded without Stripe:

```bash
just run cli account create --accept-terms
just dev-credit <account-uuid>              # adds 1,000,000 development credits
# Start the desktop app or `just run cli serve` in another terminal first.
just run cli chat --model qwen3.5-2b@eidola "Say hello briefly."
```

`dev-credit` only reaches this Compose project's PostgreSQL container over its Unix socket; it never uses `DATABASE_URL`. Each invocation adds the requested credits as a manual adjustment under the account lock. Issuance, spending, fees and refunds still follow the real path. Keep development accounts separate from production accounts: `client-local` changes the connection and trust bundle, not the account or wallet.

Accounts live on the **account service** (`eidola-server-accounts`), not the gateway. Both workflows run it in a container: the gateway's `GET /v1/accounts` points clients to it, and clients call it directly for accounts, terms, balances, checkout, and credential issuance. Issuing credentials returns an authorization authenticated under the account service's development key, which the client relays to the gateway's `POST /v1/credentials/issue`; the gateway's default `ISSUANCE_AUTHORIZATION_KEYS` holds that same key. When a Stripe **test** key is supplied as `STRIPE_API_KEY`, both workflows also run the billing worker and Stripe CLI forwarding to the account service's webhook route. Removing the key and rerunning stops those processes. The worker has no HTTP listener. The local image carries the same binaries as `just run accounts` and `just run billing`; the independently deployable release images are `eidola-server-accounts:dev` and `eidola-billing-worker:dev` (`docker buildx bake server-accounts billing-worker`). See the [billing playbook](crates/eidola-billing-worker/README.md) for checkout testing, separate process roles, and private support commands.

### CLI

Every desktop install carries the `eidola` command-line client from the same build as the app, so the two never drift apart. The Debian package installs it as `/usr/bin/eidola`, and the Linux Nix payload has it at `bin/eidola`. On macOS it is `Eidola.app/Contents/MacOS/eidola-cli` (the name differs because the default macOS volume is case-insensitive and `eidola` would collide with the app's own `Eidola`). To put it on your `PATH`, open **Settings → General → Command line**. If you can write to `/usr/local/bin`, choose **Install** and the app links `/usr/local/bin/eidola` to the copy of Eidola you are running; otherwise it shows the `sudo` command that does the same, for you to run in Terminal. The row shows whether the link is installed, and helps you update it when the app has moved. The app never asks for your password for this, and it never replaces an `eidola` that some other program put there. To do the same by hand, link it onto your `PATH` as `eidola` (any directory on it will do):

```bash
sudo mkdir -p /usr/local/bin
sudo ln -s /Applications/Eidola.app/Contents/MacOS/eidola-cli /usr/local/bin/eidola
```

Commands work with Eidola running or not. While the desktop app (or `eidola serve` on a headless machine) is running, it does the work and its windows show the change; otherwise the command opens the profile itself until it is done. `eidola chat`, `eidola proxy`, and `eidola model load` and `unload` need it running. To end the macOS app, choose **Quit Eidola** from its menu bar icon: ⌘Q closes its windows and leaves it running there. `serve` stays in the foreground; on Linux `eidola service install --headless` and `eidola service start` run it under user systemd. A missing owner never turns a chat into a one-shot wallet process.

`eidola proxy start`, `stop`, and `status` manage only the inference listener. Settings survive restarts. Use `proxy expose <backend>` to offer its models and `proxy key create <label>` to print a new bearer key once; `proxy key list` shows IDs and settings, not secrets, `proxy key fields <id> strict|flexible` sets whether a request member Eidola does not take is refused or dropped, `proxy key cache <id> auto|named` sets whether requests that name no cache (`prompt_cache_key`, or Claude Code's session) are cached too, and `proxy key revoke <id>` withdraws access. These controls require the profile owner's Unix user and are not HTTP endpoints.

**Container deployment:** Mount a profile directory writable by the image user (UID 65534) at `/profile`. Start the owner with `docker run --name eidola -v "$PWD/profile:/profile" -p 127.0.0.1:11437:11437 <verified-image> serve`. Then run `docker exec eidola /eidola proxy configure --bind 0.0.0.0 --port 11437` and `docker exec eidola /eidola proxy start`. This opts into plaintext HTTP inside the bridge network: publish only on host loopback and keep untrusted containers off that network. Do not publish the control socket. Use `serve --proxy` to require successful binding at startup. Replace the container with a verified release image to update; keep the volume. Configure it the same way, with `docker exec eidola /eidola <command>`.

**Session-only agent launch:** With OpenCode 2.x or Codex 0.180.0 or newer installed on `PATH`, supply an existing inference key through `EIDOLA_PROXY_KEY` for the invocation and run `eidola launch opencode --model <model>@<backend>` or `eidola launch codex --model <model>@<backend>`. `--prompt '…'` runs one prompt instead of opening the interactive terminal. Use `--address 127.0.0.1:<port>` for a different loopback port, including a published container port. The agent runs in the current working directory. The launcher does not create a key, edit the agent's own settings, or require a profile on this machine. It first asks the running proxy for the model, with that key, and gives the agent the limits it uses, where they are known. Each agent names its session's cache (`prompt_cache_key`), so its turns reuse a hosted model's prefix cache whatever the key's own cache setting is. The agent still handles its own session history and permissions. Codex needs no login here, and keeps its launched sessions in a folder of their own instead of `~/.codex`: see [Launching a coding agent](docs/guide/tools-and-cli.md#launching-a-coding-agent).

To run the CLI against a local development stack:

`just client-local` performs steps 2 and 3 below — it reads the shim's cert set, writes the overrides, and prints (never runs) the one `sudo` command that has to trust the mock TLS root. `just client-reset` clears every override back to the built-in trust-root pins. The steps below are what those recipes automate, and the reference for doing it by hand. Both recipes configure the [selected profile](#run-a-separate-development-profile) for the GUI and CLI. Quit the app or stop `eidola serve` for that profile first.

1. **Start the stack:** `just dev` (starts Postgres, the gateway, Qwen3.5-2B on the CPU, and both attestation shims).
2. **Trust the Mock TLS Root:** On its first boot the shim generates two independent root CAs in `./.dev-certs/`:
   - `tls-ca.pem` + `tls-ca.key` — the **TLS** trust anchor (RSA PKCS#1 v1.5). This is what you trust in your OS keychain.
   - `ark.pem` + `ark.key` + `ask.pem` + `ask.key` — the **SEV-SNP attestation** chain (RSA-PSS, required by AMD's attestation format). These are *not* TLS roots and should not go in your keychain; they are passed to the CLI via `--hardware-root-ca` / `--hardware-intermediate-ca` instead.

   The split exists because Apple's Security framework does not support RSA-PSS in chain validation, so the SEV-SNP chain (which the `sev` crate requires to be PSS) cannot double as the TLS trust anchor. The shim reuses all six files on every subsequent boot, so once you trust `tls-ca.pem` your OS keychain entry survives shim restarts. The trust root flows from the filesystem only — never from the shim's API. To rotate the roots, delete `.dev-certs/` and re-run the steps below.

   Trusting `tls-ca.pem` is a **machine-wide** grant that outlives the stack: whoever can read `.dev-certs/tls-ca.key` can mint a certificate this machine accepts for any host. The shim writes its private keys `0600` (and tightens an existing key it finds more permissive), but remove the trust when you are done with local dev — `just client-reset` prints the command.
   - **macOS (terminal):** `sudo security add-trusted-cert -d -r trustRoot -k /Library/Keychains/System.keychain .dev-certs/tls-ca.pem`
   - **macOS (UI):** Open Keychain Access, drag `tls-ca.pem` into the **System** keychain, double-click it, expand **Trust**, and set "When using this certificate" to **Always Trust**.
   - **Linux:** `sudo cp .dev-certs/tls-ca.pem /usr/local/share/ca-certificates/eidola-dev.crt && sudo update-ca-certificates`
3. **Configure the CLI:**

   ```bash
   cargo run -p eidola-cli -- configure \
     --base-url https://localhost:8443 \
     --hardware-root-ca .dev-certs/ark.pem \
     --hardware-intermediate-ca .dev-certs/ask.pem \
     --trust-measurement 000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000:0000000000000000000000000000000000000000000000000000000000000000:0x30133
   ```

   `--trust-measurement` takes the server's SEV-SNP launch identity as `<measurement>:<host_data>:<guest_policy>`: the launch digest of the platform release image (96 hex), the HOST_DATA it is launched with, which is the SHA-256 of its `tinfoil-config.yml` in measured form (64 hex; `cargo run -p measure-enclave --bin measured-config -- deploy/gateway/tinfoil-config.yml | sha256sum`), and the guest policy (`0x30133`). The mock shim advertises a zero digest and a zero HOST_DATA, so the dev spec is two zero blocks and the policy. Both `--hardware-root-ca` and `--hardware-intermediate-ca` are required when pointing the CLI at the local mock shim — without ASK, the verifier falls back to AMD's production Genoa ASK, which obviously isn't signed by your local mock ARK and the chain fails to verify. (If you ever rotate `.dev-certs/`, re-run this `configure` command to refresh the embedded certs.)

   The connection + trust bundle these flags set — base URL, hardware CAs, and trusted measurements — is stored on the `eidola` backend row in the local database (`~/Library/Application Support/eidola/eidola.db` on macOS); each is a per-column override of the embedded trust-root pin. Other CLI settings (default template and account credentials) live in `~/Library/Application Support/eidola/config.toml`.

   To go back to the released service, clear each override — `configure --clear-base-url --clear-hardware-root-ca --clear-hardware-intermediate-ca --clear-trusted-measurements` (or just `just client-reset`). A cleared column *is* the pin, so nothing else is needed. Prefer `--clear-trusted-measurements` over `--untrust-measurement <measurement>:<host_data>` when reverting: dropping the list by key leaves the column non-NULL, and a list that no longer names the pinned measurement rejects the real enclave. Note that accounts and wallet credentials are per-server: the account in `config.toml` was issued by whichever server you were pointed at, so expect to create one on the local stack (`eidola account create --accept-terms`) and to hit the mismatch in reverse on the way back.

Consider installing [bacon](https://github.com/Canop/bacon) (`cargo install bacon`) for convenience.

### Local inference

The client can run models entirely on-device through its bundled inference engine (a statically-linked [llama.cpp](https://github.com/ggml-org/llama.cpp) `llama-server`, shipped inside every release desktop artifact) — no account, credentials, or network required for the inference itself, and no system llama.cpp install. For dev builds the sidecar isn't produced by cargo: run `just engine` once and point `EIDOLA_LLAMA_SERVER` at `crates/eidola-gui/build/llama-server/bin/llama-server` (or set `llama_server_path` in `config.toml`). Then:

```bash
cargo run -p eidola-cli -- model scan                          # GGUF models Ollama, LM Studio, the Hugging Face cache or llama.cpp keep here
cargo run -p eidola-cli -- model add llama3:latest             # add one (a name `scan` prints, or a .gguf path)
cargo run -p eidola-cli -- model download <.gguf or Hugging Face file URL>
cargo run -p eidola-cli -- chat "hello" --model llama3:latest@local
```

Local models are identified as `<slug>@local` — the same `<model>@<backend>` form every configured backend uses. A model is selectable once it is **added**: a download into the app data directory (`~/Library/Application Support/eidola/models/` on macOS) adds itself, and a file another tool keeps is found by `eidola model scan` (or **Settings → Backends → Local → Find models**) and added in place. Adding records the SHA-256 of the file's bytes, which every local answer records as the weights it came from; a file that changes afterwards (a rewrite, an Ollama tag or Hugging Face ref that moved) is not loaded until you accept its new hash (`eidola model accept`). **A request loads its engine on demand**, evicting least-recently-used idle engines when memory runs short (pin a loaded model in **Settings → Backends** — or `eidola model pin` — to protect it from automatic unloading).

### Backends

Where an ask can be routed is configurable. Besides the built-in **Eidola** (confidential service) and **local** (on-device models) backends, you can add any OpenAI-compatible server — a self-hosted vLLM/Ollama box, or a conventional provider you choose to trust without confidential-computing guarantees:

```bash
cargo run -p eidola-cli -- backend add openai my-vllm --url http://192.168.1.20:8000 --api-key sk-…
cargo run -p eidola-cli -- chat "hello" --model "qwen3-8b@my-vllm"
cargo run -p eidola-cli -- backend disable eidola   # no-account, on-device-only mode
```

Models on a configured backend are addressed as `<model>@<backend-id>`. Because not every "OpenAI-compatible" server implements `GET /v1/models`, a backend's model list can be pinned manually (`--models a,b`). In the GUI, **Settings → Backends** manages all of this, and the model picker groups models per backend with per-backend retry/refresh.

### GUI

Build, run, and test the gpui-based desktop app (macOS 13 Ventura or later, or Linux under Wayland) from the command line:

```bash
just build gui      # cargo build + package Eidola.app (on macOS)
just run gui        # build and open Eidola.app (macOS) / run the binary (Linux)
just test           # cargo test
```

On macOS, `just build gui` produces `crates/eidola-gui/build/Eidola.app`; on Linux, `just run gui` runs the binary directly (the Linux GUI is Wayland-only). See `crates/eidola-gui/AGENTS.md` for the architecture details.

The `local` on-device backend runs a bundled, statically-linked llama.cpp `llama-server` — release desktop artifacts ship it, so no system llama.cpp install is needed. For dev, `just engine` (Nix) materializes the sidecar and `just build gui` copies it into the dev `Eidola.app` at `Contents/MacOS/llama-server` — beside the main binary, the same place the release bundle puts it, since the engine is resolved as a sibling of the running executable. Without it the GUI's Local tab shows an honest missing-engine state (or point `llama_server_path` at your own build).

### Website

The public site ([www.eidola.ai](https://www.eidola.ai)) lives in this repo: content in `www/`, generator in `crates/eidola-www` (see its README), and the docs section rendered directly from `docs/`. It adopts the app's circadian theme.

```bash
just build www      # build the static site to target/www
just run www        # local dev server at http://127.0.0.1:8000 (drafts included)
```

Deploys to GitHub Pages on promotion to `main` via `.github/workflows/website.yml`; PRs that touch site inputs get a validating build.

See more available commands:

```bash
just
```

**Updating generated files:**

```bash
just update-openapi    # OpenAPI spec
just update-manifest   # artifact-manifest.json (OCI images, desktop binaries, enclave measurements)
```

This uses the pinned BuildKit builder (targeting `linux/amd64`) for the OCI images, the local Nix build for the host platform's native desktop payloads (the macOS universal CLI and GUI `.app` on macOS; the Linux GUI on Linux) plus their flake-built `.tar.gz` archives, and the `measure-enclave` binary to compute SEV-SNP and TDX measurements from `deploy/gateway/tinfoil-config.yml`. The Linux GUI `narHash` / `archiveSha256` are always regenerated: natively on Linux, and on macOS by reproducing CI's native `x86_64-linux` build inside a pinned `linux/amd64` Nix container (`docker` required — the same assumption the StageX pipeline already makes). Only the macOS hashes are host-exclusive (they can't be cross-built from Linux), so on a Linux host they're carried over from the committed manifest; CI verifies the full set on both platforms. How to check a published download: [`docs/apps.md`](docs/apps.md).

To compute enclave measurements independently (without rebuilding images):

```bash
just measure
```
