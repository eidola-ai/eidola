# Deployments

Each file here describes something Eidola runs, and every enclave's file is measured: its SHA-256 is part of the launch identity its clients pin, so the bytes here are what runs, and a change to one is a new identity, released like any other.

- `gateway/tinfoil-config.yml` is the gateway's Tinfoil Container configuration. The SHA-256 of its measured form — the canonical JSON the platform translates it to (`tinfoil container config`, or `measure-enclave`'s `measured-config`), in which comments and layout do not appear — is the gateway's HOST_DATA, recorded in `releases/trust/server-enclave.json` and compiled into every client (`crates/measure-enclave/AGENTS.md`). It is never a build input of the gateway's own image: the config names that image by digest.
- `engine/<name>/<variant>/` is one inference engine deployment, pinned by the gateway's own build (`engine/README.md`).

The account service and the billing worker are not enclaves and have no file here. They run as ordinary containers outside the attested boundary, deployed by the digests a release's `artifact-manifest.json` records (`crates/eidola-billing-worker/README.md`). The gateway's config names, as secrets, where it sends clients to find the account service (`GATEWAY_ACCOUNTS_BASE_URL`) and the keys used to verify issuance authorizations (`GATEWAY_ISSUANCE_AUTHORIZATION_KEYS`); the account service holds an active key as its own secret.

The gateway's two capacity settings are secrets too, so they can be sized to the host without a release: `GATEWAY_DATABASE_POOL_SIZE` (database connections, 1 to 128; every replica's pool counts against the database's connection limit) and `GATEWAY_PROOF_VERIFICATION_THREADS` (spend proofs verified at once). The platform deploys a config only once every secret it declares exists, so create both first: `8` and `1` keep the gateway's defaults on its two vCPUs.

A config says what an enclave runs and how it is set up. It names the secrets the enclave is given, but never their values: those are credentials for services outside the enclave, trusted as their operator is, and supplied at deployment (`crates/eidola-server-gateway/AGENTS.md` → Tinfoil Containers / TEE integration).

Deploying is not part of a release and is not described here. A release publishes the gateway's config; an operator deploys those exact bytes with the platform's CLI (`tinfoil container create <name> --config <file>`), and a client accepts the result only if it attests to the identity that release measured.

## Health checks

Use `GET /health/live` to decide whether to restart an instance and `GET /health/ready` to decide whether to route traffic to it. Both run on the application listener without authentication. Check the status code (`200` or `503`). Bodies are fixed text (`ok` or `unavailable`) with the usual padding on the gateway and engine. Responses specify `Cache-Control: no-store`.

| Service | Liveness | Readiness | Existing path |
|---|---|---|---|
| Gateway | HTTP responds | PostgreSQL answers over a verified connection within two seconds, and has had the [schema migration](../crates/eidola-schema/README.md#what-a-database-has-had) this build needs | `/health` keeps its liveness JSON |
| Accounts | HTTP responds | PostgreSQL accepts this build's billing ingress protocol within two seconds, and has had the schema migration this build needs | `/healthz` keeps its empty readiness response |
| Engine | The engine watchdog reports a healthy executor | Same as liveness. The listener opens after model verification and loading. A full request queue is temporary. | `/healthz` keeps the storage-mode response the gateway checks |

Give the engine enough time to load its weights before enforcing liveness. Deploy engines with the matching measured shim paths before deploying the gateway that pins them, then roll out clients. The gateway continues to check `/healthz` and `/v1/engine/info` for each engine.

Monitor individual models and the Stripe-backed price catalog separately. A single unavailable model or payment provider leaves other routes usable. The billing worker has no HTTP listener. Monitor [billing work and failures](../crates/eidola-billing-worker/README.md) through its metrics.
