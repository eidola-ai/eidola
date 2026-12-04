# eidola-server-accounts — Agent Development Guide

The linked account service: accounts, terms acceptance, prices, checkout and the portal, balances and the ledger, repair requests, the debit for a credential issuance, and the Stripe webhook receiver. Ordinary Axum server outside the attested boundary; static StageX `FROM scratch` image (`oci/eidola-server-accounts/Containerfile`, manifest schema 7+). Every change must satisfy the anonymous-credits checklist in `crates/eidola-server-gateway/AGENTS.md` and keep [docs/anonymous-credits.md](../../docs/anonymous-credits.md) accurate.

## Invariants

- **No issuer key:** `POST /v1/account/credentials` debits and returns an `eidola_common::issuance_authorization` (HMAC-SHA256 under `ISSUANCE_AUTHORIZATION_KEY`) over the blinded request's digest, amount and key; the client relays it to the gateway, which signs. This server reads only the public columns of `issuer_key` and never receives a credential, nullifier, spend or issuance response.
- **Idempotent issuance (`db.rs`):** Stored lookup first, then key/terms/closure/balance checks and the debit, in one transaction under the account row lock that stores the digest and authorization. A retry under the same idempotency key and digest gets the stored authorization with no second debit. Prune `credential_issuance` only after its key's `accept_until + RETENTION_PAST_ACCEPT`.
- **Mutations through `eidola-billing` only;** webhooks verify, store identities only, and ack after commit (`webhooks.rs`, `crates/eidola-billing/AGENTS.md`).
- **Account secrets:** 32 random bytes, stored as SHA-256 and compared in constant time (`auth.rs`); never logged.
- **Telemetry:** fixed-label counters only (outcome, method, route template); no account, amount or digest in a metric or log.

## Environment & commands

Read every variable via `eidola_common::env` under `EIDOLA_ENV_PREFIX` (`ACCOUNTS_` in deployment); `main.rs` lists them. `just update-openapi` regenerates `openapi.json`; `just test-billing` runs the database tests against `BILLING_TEST_DATABASE_URL`.
