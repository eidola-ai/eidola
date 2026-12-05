# eidola-billing-worker — Agent Development Guide

The billing worker and the private support commands, linking `eidola-billing` and connecting directly to PostgreSQL and Stripe with the caller's credentials. Check changes against [docs/anonymous-credits.md](../../docs/anonymous-credits.md) and `crates/eidola-billing/AGENTS.md`.

## Boundaries & credentials

- **Presentation layer only:** Thin wrapper over `eidola-billing`; never add balance mutation paths, an HTTP listener or account endpoints (those are `eidola-server-accounts`'s).
- **Role separation:** `work` runs in its own image (`oci/eidola-billing-worker/Containerfile`, manifest schema 7+) and deploys apart from the account service, which receives the webhooks; neither starts the other. The worker takes DB + `STRIPE_API_KEY`, never the webhook secret.
- **Env-only secrets:** Read vars via `eidola_common::env::Env` under `EIDOLA_ENV_PREFIX` (`BILLING_WORKER_`; unprefixed for support commands) — never `std::env::var`, CLI args, logs, or output.
- **Playbook:** Keep `README.md` aligned with service failure states (uncertain submissions, expired holds).

## Runtime, support & testing

- **Support CLI:** Refunds require an explicit operation UUID (reuse = retry); keep ordinary vs goodwill refunds distinct; previews never mutate; JSON output; reconciliation never debits credits from external refunds.
- **Shutdown & OTLP (`runtime.rs`, `telemetry.rs`):** SIGTERM/SIGINT interrupts stalled startup checks and gives an active batch a 30 s grace dropping DB guards; the worker scans durable work only. OTLP metrics/logs (bundled roots, no traces) run for `work` only; logs emit fixed categories, never IDs or bodies.
- **Tests:** Run `tests/worker.rs` ignored tests via `just test-billing` against `BILLING_TEST_DATABASE_URL`.
