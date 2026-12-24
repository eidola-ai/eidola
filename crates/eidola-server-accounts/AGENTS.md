# eidola-server-accounts — Agent Development Guide

The linked account service: accounts, terms acceptance, prices, checkout and the portal, balances and the ledger, repair requests, the debit for a credential issuance, and the Stripe webhook receiver. Ordinary Axum server outside the attested boundary; static StageX `FROM scratch` image (`oci/eidola-server-accounts/Containerfile`, manifest schema 7+). Every change must satisfy the anonymous-credits checklist in `crates/eidola-server-gateway/AGENTS.md` and keep [docs/anonymous-credits.md](../../docs/anonymous-credits.md) accurate.

## Invariants

- **No issuer key:** `POST /v1/account/credentials` debits and returns an `eidola_common::issuance_authorization` (HMAC-SHA256 under `ISSUANCE_AUTHORIZATION_KEY`) over the blinded request's digest, amount and key; the client relays it to the gateway, which signs. This server reads only the public columns of `issuer_key` and never receives a credential, nullifier, spend or issuance response.
- **Idempotent issuance (`db.rs`, debit in `eidola_billing::issuance`):** Stored lookup first, then key/terms/closure/balance checks and the debit, in one transaction under the account row lock that stores the digest, key and amount. Never store the authorization: every answer, a retry's too, makes it afresh from the stored row under the current `ISSUANCE_AUTHORIZATION_KEY`, so a rotated key strands no paid issuance. A retry under the same idempotency key and digest is authorized again with no second debit. Before the debit, refuse a key stored with another domain separator than `spend_credentials::DOMAIN_SEPARATOR` and check the request with `IssuanceRequest::verify` under that separator's parameters (the gateway's refusal comes after the debit, and nothing could complete it). Prune `credential_issuance` only after its key's `accept_until + RETENTION_PAST_ACCEPT`.
- **Mutations through `eidola-billing` only;** webhooks verify, store identities only, and ack after commit (`webhooks.rs`, `crates/eidola-billing/AGENTS.md`).
- **Dated terms (`terms.rs`):** a legal document's `required_from` is recorded once, permanently, by whichever running instance sees the version first. Before publishing a dated version, every running account service must understand `required_from`: an older one records the version as required at once.
- **Account secrets:** 32 random bytes, stored as SHA-256 and compared in constant time (`auth.rs`); never logged.
- **Telemetry:** fixed-label counters and histograms only (outcome, method, route template, status) plus unlabelled aggregate `credentials.debited_credits`; never an account, per-request amount, or digest in a metric, log, or span. Spans are `info_span!` with explicit fields, never `#[instrument]` (here and in `eidola-billing`), and are exported only for a request carrying a sampled `traceparent` (`eidola_telemetry::trace`, as on the gateway).

## Environment & commands

Read every variable via `eidola_common::env` under `EIDOLA_ENV_PREFIX` (`ACCOUNTS_` in deployment); `main.rs` lists them. `just update-openapi` regenerates `openapi.json`; `just test-billing` runs the database tests against `BILLING_TEST_DATABASE_URL`.
