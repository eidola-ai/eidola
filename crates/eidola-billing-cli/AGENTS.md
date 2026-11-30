# eidola-billing-cli — Agent Development Guide

Private billing CLI linking `eidola-billing`, connecting directly to PostgreSQL and Stripe with caller credentials. Check changes against [docs/anonymous-credits.md](../../docs/anonymous-credits.md) and `crates/eidola-billing/AGENTS.md`.

## Boundaries & credentials

- **Presentation layer only:** Thin wrapper over `eidola-billing`; never add balance mutation paths or gateway admin endpoints.
- **Role separation:** `serve-webhooks` and `work` share one image (`oci/eidola-billing/Containerfile`, manifest schema 5+) but deploy separately and never start each other. Receiver takes DB + `STRIPE_WEBHOOK_SECRET` (no API key); worker takes DB + `STRIPE_API_KEY` (no listener).
- **Env-only secrets:** Read vars via `eidola_common::env::Env` under `EIDOLA_ENV_PREFIX` (`BILLING_RECEIVER_`, `BILLING_WORKER_`; unprefixed for CLI) — never `std::env::var`, CLI args, logs, or output.
- **Playbook:** Keep `crates/eidola-billing-cli/README.md` aligned with service failure states (uncertain submissions, expired holds).

## Runtime, support & testing

- **Support CLI:** Refunds require an explicit operation UUID (reuse = retry); keep ordinary vs goodwill refunds distinct; previews never mutate; JSON output; reconciliation never debits credits from external refunds.
- **Receiver (`runtime.rs`):** Signature verification (multi-`v1`, ≤ 5 min skew) and parsing live in `eidola-billing::webhook`. Accept `v2.core.event` thin events only, refuse snapshots, store identities only (no payloads), ack after durable enqueue; `/healthz` checks DB + ingress protocol.
- **Shutdown & OTLP (`telemetry.rs`):** SIGTERM/SIGINT interrupts stalled startup checks and gives active work a 30 s grace dropping DB guards; worker scans durable work only. OTLP metrics/logs (bundled roots, no traces) run for `serve-webhooks`/`work` only; logs emit fixed categories, never IDs or bodies.
- **Tests:** Run `tests/receiver.rs` ignored tests via `just test-billing` against `BILLING_TEST_DATABASE_URL`.
