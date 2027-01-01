# eidola-server-gateway — Agent Development Guide

OpenAI-compatible Axum proxy for anonymous credentials and routing to Eidola's pinned engines (`eidola-server-engine`, sole upstream). Plain HTTP behind the Tinfoil shim; static musl StageX `FROM scratch` image. It knows no account: the linked account surface is the account service (`crates/eidola-server-accounts/AGENTS.md`), outside the attested boundary.

## Anonymous-credits review checklist

Every change to credentials, issuance, spends, refunds, recovery, pricing, or billing schema must satisfy every item below and keep [docs/anonymous-credits.md](../../docs/anonymous-credits.md) accurate:

- Is every spend still paid in full, up front, by an amount fixed by the request alone: by what it contains and what it declares, never by what an engine's cache held?
- Is a request that declares a cached prefix still refused before any work unless the declaration holds, and never repriced or clamped?
- Does every path after a nullifier is recorded still issue a refund, under the spent token's own key, and overwrite the provisional one, within the request deadline, and still charge at least the request fee?
- Is the hold still exactly the worst case, on both sides, as the sum of a request's shares?
- Are a request's inputs still recorded all or none, taken by the client all or none under the spend gate, charged in input order, and refunded each under its own key?
- Does a credential still travel only in the request body, and never into a log or an engine?
- Is every key use still checked against its deadline, and no nullifier pruned while its key could accept a spend?
- Is every balance check still serialized with its debit?
- Does nothing new persist, log or export a charge, a refund amount, a timestamp per spend, or a value derived from a request's content, outside the enclave?
- Does nothing new give two clients different keys, contexts or separators?
- Is every issuer key still on the public calendar, one per epoch, with its windows bound into its encryption, and does the client still refuse a key that is off the calendar or is not the one it recorded for the epoch?
- Does the client still check what the issuer chose (context, amount, key) before storing a token?
- Is no new value made to outlive the key it was issued under?
- Is every issuance still either ahead of need at a time no request decides, or the just-in-time fallback, and is its amount still the standard size rule? Does a request sent again after a refused declaration still convert nothing?
- Is the ceiling the client asks for still a function of the request and public numbers alone?
- Does every debit for an issuance still happen in the account service's transaction that records it, after the stored lookup and a check of the request's proof, under the account lock?
- Does the gateway still sign an issuance only under an authorization made under a configured authorization key, over this exact request's digest, amount and key, for a key it holds that still accepts spends, whose issue window has opened and that is its epoch's only key, and still persist and log nothing per issuance?
- Does the gateway still take no account identifier, and the account service still see no credential, nullifier, spend or issuance response, and keep a blinded request only as its digest?
- Does no idempotency key, request digest or authorization ever reach the inference surface or a log?
- Is a hold released without recovery only for a request that certainly never left (failed before any byte of it was written)?

## Core invariants

- **Two request types, one paid path:** `/v1/chat/completions` and `/v1/responses` (`eidola_common::items`) differ only in `request::PaidRequest` and `answer::Reading`; checks, pricing, spends, routing, relay and refunds are generic over them, so never branch on the route elsewhere. Node-only counts come off in `answer::Chunk::for_client`.
- **Chat wire & bounds:** Require `stream: true` (`400` pre-spend). The request type is `eidola_common::chat_request`, strict at every depth (tools and tool calls are kept as sent, held to a strict shape); what a node would refuse (its subset, the model's prompt rules) is refused `400` before any proof is verified. Cap JSON at 24 MiB (`GATEWAY_MAX_REQUEST_BODY_BYTES`), depth ≤ 64 / values ≤ 2^18; read every unverified body under a deadline (`408`) and a memory budget (> 2 MiB by permits, smaller by bytes; `503` + `Retry-After`), copied into one buffer as it arrives (a held hyper frame pins its whole read buffer). Verify spend proofs and sign issuances only via `verification::ProofVerifier` (blocking threads, bounded; owed refunds first; unpaid refused when full).
- **Pricing & sealed refunds (`src/credentials.rs`):** Price via `eidola_common::{pricing, prompt_charge}` from request/declared `cached_prefix` (never engine `cached_tokens`); charge `REQUEST_FEE_CREDITS` on every recorded nullifier (refusals/recoveries included) and settle early endings in a detached task. Require a 32-byte `refund_key` pre-record; seal refunds under that key alone (HKDF+AES-256-GCM, never `CREDENTIAL_MASTER_KEY`). Prune nullifiers only after `accept_until + RETENTION_PAST_ACCEPT`.
- **DB & issuance:** PostgreSQL 17+ (`crates/eidola-schema`: live, changed only by migration, shared with the account service) over verified TLS (`sslmode=disable` refused; use `sslmode=verify-full`). Every database wait is bounded (`db.rs`); never abandon a statement client-side: an abandoned commit can land with its acknowledgement lost. The gateway reads and writes issuer keys, nullifiers and recovery only; no account, ledger, terms or Stripe code or dependency. `POST /v1/credentials/issue` verifies an `eidola_common::issuance_authorization` against `ISSUANCE_AUTHORIZATION_KEYS` (absent: `503`); `GET /v1/accounts` returns `ACCOUNTS_BASE_URL` (https, or http to loopback; absent: `503`).
- **Shaping (`src/padding.rs`):** Stream 2048 B / 50 ms frames (`eidola_common::stream_shape`, `no-transform`, no compression); pad non-stream responses to ≥ 4 KiB buckets with fixed messages. Canonicalize/pad engine bodies to `request_bucket`; read node streams via `StreamReader`.
- **OTLP (`src/telemetry.rs`):** OTLP exports metrics/logs via bundled-roots clients (`FROM scratch`); no `TextMapPropagator`, no trace IDs on logs, spans by `info_span!` and `in_span`, never `#[instrument]` (`eidola_telemetry::trace`), redacted `ServerError::Display`, per-request events as counters.

## Catalog, routing & naming

- **Catalog & pins:** `models/` and `releases/trust/engine-enclaves.json` bind 1:1 by weights hash in `build.rs` (checked offline against engine configs, `releases/trust/cvm-releases/`, and Sigstore-verified `releases/trust/platform-endorsements/`). Resolve `tag`, `tag@sha256:<hex>`, or `sha256:<hex>` at the edge.
- **Routing (`src/engine_router/`):** `engine_placement` is availability only; each upstream uses a per-model `tinfoil-verifier` client, `/healthz` + `/v1/engine/info` probe, local breaker, and HRW `cache_key` affinity (scrubbed, never serialized). Rollout: engines → gateway → clients → shift → retire.
- **Legacy artifact key:** Image is `ghcr.io/eidola-ai/eidola-server-gateway`, but its `artifact-manifest.json` key stays `eidola-server` (two-release rotation, `releases/README.md`); `releases/artifacts.json` maps it to its bake target.

## Environment & commands

Read all vars (`RUST_LOG`, `OTEL_*`) via `eidola_common::env` under `EIDOLA_ENV_PREFIX` (`GATEWAY_` in `deploy/gateway/tinfoil-config.yml`), no bare fallback; parse intervals via `Env::refresh_secs` (refuses `0`).

- **Required:** `DATABASE_URL`, `CREDENTIAL_MASTER_KEY` (32-byte hex; keep stable).
- **Optional:** `DATABASE_PASSWORD`, `DATABASE_SSL_CERT`, `DATABASE_POOL_SIZE` (1–128, default 8), `BIND_ADDR`, `ACCOUNTS_BASE_URL`, `ISSUANCE_AUTHORIZATION_KEYS` (whitespace-separated 32-byte HMAC keys, hex; secret: any one can authorize issuance), `PRICING_OVERRIDES` (weights-hash JSON; invalid fails boot), `OTEL_EXPORTER_OTLP_*`, `ENGINE_TOKEN`, `ENGINE_PLACEMENT_REFRESH_SECS`, `PROOF_VERIFICATION_THREADS` (default half the cores). The two capacity settings are declared secrets in deployment, which must exist before a deploy (`deploy/README.md`).
- **Commands:** `just update-openapi` (`openapi.json`), `just dev`/`services`/`down` (`compose.yaml`), `cargo test -p eidola-server-gateway`, `just test-integration`.

## Local CPU stack

- `just dev` runs the gateway in Docker; `just services` writes mode-0600 `.env.local` for `just dev-gateway`. Stop the host gateway before switching back. Both use the exact catalog Qwen3.5-2B weights, two independent mock shim roots and TLS Postgres (README → Server).
- Production `main.rs` always uses compiled pins and `verified-readonly`, even with `local-dev`. Only `examples/local_gateway.rs` supplies `engine_router::local` to shared `serve.rs`: mock deployment, local roots, exact `dev-writable` contract, attested probe required before listening.
- `dev-credit` must use only Compose's local Postgres, never `DATABASE_URL`; lock the open account and record `manual_adjustment`. Issuance/spend/refund paths remain real. `dev-test` uses a temporary client profile; its server account remains until `db-reset`.
- The account service runs in a container in both modes; its development `ISSUANCE_AUTHORIZATION_KEY` is the gateway's default `ISSUANCE_AUTHORIZATION_KEYS` (checked by `test-dev`).
- `test-dev` checks orchestration without starting services. Stripe secret capture needs both `billing` and `stripe` profiles even with `--no-deps`. Never source user `.env` as shell; only the generated, quoted `.env.local`.
