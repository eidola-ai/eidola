# eidola-billing — Agent Development Guide

Sole owner of account balance mutations, purchase valuation, refunds, disputes, and closure for `eidola-server-accounts` and `eidola-billing-worker` — neither may add its own mutation path, and the gateway links none of it. Check changes against the checklist in `crates/eidola-server-gateway/AGENTS.md` and [docs/anonymous-credits.md](../../docs/anonymous-credits.md): linked account surface only (no ACT spend, nullifier, recovery key, or inference trail).

## Ownership & concurrency

- **Modules:** `stripe.rs` owns pinned Stripe transport (`StripeClient::send`, `STRIPE_OPERATIONS`, fixed-list errors, once-per-op 401/403 logs); `service.rs` owns authoritative reads and prepare → submit → observe workflows (the account service only enqueues/reads repairs); `store.rs` owns transactions over `crates/eidola-schema/schema.sql` (live; changed only by migration, see its README).
- **Account row lock:** Every balance mutation shares the account row lock with the issuance debit (`issuance.rs`, called by the account service; stored idempotent lookup first, then key/account check). Closure blocks new issuances irreversibly while paid retries recover.
- **Advisory locks & snapshots:** `ReconciliationGuard` and `EventGuard` hold session advisory locks on detached connections (commit on same connection; drop closes it) — connect directly to Postgres, never PgBouncer transaction pooling. `apply_observations` commits atomically; never hold SQL transactions across Stripe I/O.
- **Identity & protocol:** Purchases key on provider source (never event ID) keeping price/currency/expiry. Repairs share `billing.reconcile:<uuid>` with requested/completed generations; `billing_protocol` splits `ingress_version` from `execution_version`.

## Refunds, disputes, closure & webhooks

- **Refunds & operation UUIDs:** Reserve exact eligible credits before Stripe calls under an explicit operation UUID (goodwill = cash-only; unmatched refunds flag for review, never debit credits). Cumulative rounding caps at remaining cash; zero-cash cancellations finish locally. First submission time is immutable (DB clock); only first-attempt rejection fails definitively — ambiguous/retry failures stay `submitting`. Never release expired holds into expired credits (`retry_refund` or alternate payout).
- **Disputes & closure:** Chargebacks value at purchase cash price (uncovered = monetary debt; free credits stay usable); only succeeded refunds lower targets; wins restore expiries. Closure freezes eligibility (`billing_close_requested_at` iff `closing`/`closed`), stops checkout/issuance, and queues durable local work in-transaction.
- **Thin webhooks (`webhook.rs`, served by `eidola-server-accounts`):** Verify all `v1` signatures (≤ 5 min skew); accept `v2.core.event` thin events only (refuse snapshots `400`). `billing_event` stores identities/scheduling only, never payloads.

## Telemetry & tests

- **`metrics.rs`:** Post-commit counts, fixed-list labels, zero IDs or amounts.
- **Tests:** `just test-billing` (with ignored tests) against disposable `BILLING_TEST_DATABASE_URL` over verified TLS (`sslmode=disable` refused); never use live Stripe keys or prod DB.
