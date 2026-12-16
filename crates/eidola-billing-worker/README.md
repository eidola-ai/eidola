# Billing support playbook

`eidola-billing-worker` runs the billing worker and provides private operator commands. It connects directly to PostgreSQL and Stripe using the credentials of the human or workload running it. Stripe's webhooks are received by the account service (`eidola-server-accounts`), which also serves the account API. Neither server has an administrative refund or adjustment endpoint. The account service's account-holder repair endpoint records a durable request scoped to the authenticated account; workers reconcile that account and its stored Stripe customer.

The [terms of service](../../www/pages/terms.md) govern eligibility. This playbook describes how to carry out that policy; it does not narrow legal remedies or replace case-specific judgment.

## Setup and authority

Build with `cargo build -p eidola-billing-worker`. The binary is `eidola-billing-worker`. Supply `DATABASE_URL`, optional `DATABASE_PASSWORD`, `DATABASE_SSL_CERT` and `DATABASE_POOL_SIZE` (1 to 128, default 8), and `STRIPE_API_KEY` through the environment or the workload's secret facility. Database TLS uses the same verification rules as the gateway and the account service. Never put secrets in arguments, support notes, screenshots, or output files.

Every variable is read under the prefix `EIDOLA_ENV_PREFIX` names (read bare; it must match `^[A-Z][A-Z0-9_]*_$`), with no fallback to the bare name, as the servers read theirs. Deployments use it because secrets on the container platform are organisation-scoped and arrive under their own names, so each role needs its own: the account service runs with `ACCOUNTS_` (`ACCOUNTS_DATABASE_URL`, `ACCOUNTS_STRIPE_API_KEY`, `ACCOUNTS_STRIPE_WEBHOOK_SECRET`, `ACCOUNTS_ISSUANCE_AUTHORIZATION_KEY`) and the worker with `BILLING_WORKER_` (`BILLING_WORKER_DATABASE_URL`, `BILLING_WORKER_STRIPE_API_KEY`). Leave it unset for the support commands on an operator's machine, which then read the names as written.

The database records its authenticated `current_user` for billing operations. Use distinct database and Stripe credentials for different operators/workloads; a typed operator name is not an authorization mechanism. Access control and deployment of this private tool are outside both servers.

Configure the Stripe billing portal for cancellation and payment-method management, without plan switching or prorations. Automatic grants support the fixed-price subscription periods and one-time purchases created by our checkout. A changed price, proration, or unsupported payment requires investigation; the CLI cannot refund or grant credits for a payment without a verified purchase record. Establish its provenance before an audited correction or separately recorded payment remedy, and reconcile any provider refund. Do not invent a credit amount to make an unsupported payment fit.

Commands return JSON. Account and payment references in that output are private support data. Keep case references concise; do not copy customer messages or payment details into reasons. No command inspects, identifies, redeems, or revokes ACTs.

## Account service and worker processes

Run the two roles independently, with as many replicas of each as needed:

```sh
eidola-server-accounts
eidola-billing-worker work --batch-size 32 --retry-interval-secs 5
```

The account service takes the database settings above, `STRIPE_API_KEY` for its account API (prices, checkout, subscription, portal), `STRIPE_WEBHOOK_SECRET`, and `ISSUANCE_AUTHORIZATION_KEY`, the 32-byte hex key used to authenticate issuance authorizations with HMAC-SHA256 (the gateway's `ISSUANCE_AUTHORIZATION_KEYS` must hold it too). Its [`main.rs`](../eidola-server-accounts/src/main.rs) lists every variable. It does not execute reconciliation or start workers. Direct Stripe webhooks to `POST /v1/webhooks/stripe` on this stable deployment. It serves plain HTTP behind the deployment's HTTPS termination. `GET /health/live` checks HTTP responsiveness. `GET /health/ready` (also available at the legacy `/healthz` path) checks database connectivity and the ingress protocol. Neither calls Stripe. Monitor `GET /v1/prices` separately to check that the price catalog is available. The webhook route limits request bodies to 2 MiB, authenticates the exact raw bytes with at most five minutes of clock skew in either direction, and stores only the supported event's ID, type, and related object's ID. Keep the host clock synchronized. It acknowledges a supported event only after the database commits it; a failed write returns a non-success response for Stripe to retry. Unsupported event types are acknowledged without storing them, including events that name no related object.

The webhook route accepts only Stripe's *thin* events, which carry an event's ID, type and related object's ID but none of that object's contents, so no customer email or billing detail reaches it. It refuses a snapshot event with 400. In Stripe's dashboard, create the endpoint's event destination with the **Thin** payload and select these events:

```text
v1.checkout.session.completed
v1.checkout.session.async_payment_succeeded
v1.checkout.session.async_payment_failed
v1.invoice.paid
v1.invoice.payment_succeeded
v1.charge.succeeded
v1.charge.refunded
v1.refund.created
v1.refund.updated
v1.refund.failed
v1.charge.dispute.created
v1.charge.dispute.updated
v1.charge.dispute.closed
v1.charge.dispute.funds_withdrawn
v1.charge.dispute.funds_reinstated
```

`STRIPE_WEBHOOK_SECRET` is that destination's signing secret (`whsec_…`); every destination has its own. Retire any snapshot destination pointed at this endpoint: its deliveries are refused, and they fail visibly in Stripe's delivery log rather than being processed. The list is `BILLING_EVENT_TYPES` in the shared billing crate, which `compose.yaml`'s stripe-cli forwards for local development.

The worker needs the database settings and `STRIPE_API_KEY`, but no webhook secret. It opens no HTTP listener. Its timer retries pending database work, including webhook observations, account repair requests, and interrupted refunds/closures; it never periodically scans Stripe accounts. Each process handles one batch at a time. Scale worker containers for parallel accounts. Database locks coordinate duplicate deliveries, multiple workers, and direct support commands; durable operation identities and Stripe idempotency remain necessary when a process loses a provider response.

Both roles handle SIGTERM and SIGINT. The account service stops accepting connections and allows active requests up to 30 seconds to finish. Workers stop taking new batches and allow an active batch up to 30 seconds to finish. After that, incomplete work remains durable and its database locks are released when the process exits. Set the container termination grace longer than 30 seconds. Runtime logs report fixed failure categories to stderr without event bodies, account references, or credentials.

### Telemetry

Each role exports OpenTelemetry metrics and logs over OTLP/HTTP when `OTEL_EXPORTER_OTLP_ENDPOINT` is set and not empty, read under the role's prefix like every other variable; support commands export nothing. No traces are exported. The account service needs `ACCOUNTS_OTEL_EXPORTER_OTLP_ENDPOINT` and, for an authenticated collector such as Grafana Cloud, `ACCOUNTS_OTEL_EXPORTER_OTLP_HEADERS` (`Authorization=Basic%20<base64>`, comma-separated `key=value` pairs, values percent-encoded); the worker needs `BILLING_WORKER_OTEL_EXPORTER_OTLP_ENDPOINT` and `BILLING_WORKER_OTEL_EXPORTER_OTLP_HEADERS`. Optional, under the same prefixes: `OTEL_SERVICE_NAME` (default `eidola-server-accounts` or `eidola-billing-worker`), `OTEL_EXPORTER_OTLP_TIMEOUT` and `OTEL_EXPORTER_OTLP_{METRICS,LOGS}_TIMEOUT` (milliseconds, default 10 s), and `RUST_LOG`. Do not also give a container the bare `OTEL_EXPORTER_OTLP_HEADERS`: the exporter merges it over the prefixed headers.

Metrics carry fixed labels only: no account, customer, event, charge or refund identifier, no per-object amount, and no Stripe-authored text. Useful signals:

- Sales: `billing.purchases{sale, currency}` and `billing.purchases.amount` (summed minor units), with `sale` one of `one_time`, `subscription_start`, `subscription_renewal`.
- Money going back: `billing.refunds{status, origin}`, `billing.disputes{outcome}`, `billing.account.closures{stage}`.
- Stripe health: `stripe.requests{operation, status, error_type}` and `stripe.request.duration`. A 401 or 403 is also logged once per operation, naming it, so a restricted key's missing permission is identifiable.
- Account API: `credentials.issuance{outcome}`, `credentials.debited_credits` (compare against the gateway's `credentials.issued_credits` to catch credit signed outside the ledger), `terms.feed.polls`, and `http.server.request.duration{http.route}`.
- Ingress: `billing.webhook.deliveries{event_type, outcome}`. A run of `bad_signature` means the signing secret is wrong, and is also logged; a run of `stale_timestamp` means the clock is off.
- Backlog: `billing.work.pending`, `billing.work.failing` and `billing.work.oldest_age` per `job_type`, `billing.refunds.open{state}`, `billing.refunds.submitting.oldest_age`, `billing.review.open{source}`, and `billing.jobs{job_type, outcome}` with `billing.jobs.retries`.

Logs are kept to operator conditions, once per change of state: database calls starting to fail or the database refusing the build's protocol version, and the database answering again; signature or clock failures; Stripe refusing the key; pending work of a kind or protocol version the worker cannot run; and why a role stopped.

Each role has its own image: [oci/eidola-server-accounts/Containerfile](../../oci/eidola-server-accounts/Containerfile) and [oci/eidola-billing-worker/Containerfile](../../oci/eidola-billing-worker/Containerfile), which also carries the support commands. The artifacts workflow builds them reproducibly and publishes them as `ghcr.io/eidola-ai/eidola-server-accounts` and `ghcr.io/eidola-ai/eidola-billing-worker` (tags `main`, `sha-<short>` and each release's `v*`); from manifest schema 7 a release's `artifact-manifest.json` records their digests under those names, so deploy by digest. Both services run outside the attested boundary: nothing verifies the images at runtime, and a digest is checked by pulling it or by rebuilding. To build them locally, from the repository root:

```sh
docker buildx bake server-accounts billing-worker
docker run --rm --env-file /path/to/accounts.env -p 8080:8080 \
  eidola-server-accounts:dev
docker run --rm --env-file /path/to/worker.env \
  eidola-billing-worker:dev work --batch-size 32 --retry-interval-secs 5
```

Both images are non-root and static; the worker image runs `work` or an operator command, and no role starts implicitly. Keep secret files outside the repository. Production hostname, TLS, credentials, replication, monitoring, and deployment manifests belong to the operator's deployment configuration, which may live in a private repository. Monitor pending-work age and repeated failures in `billing_event` (`billing.work.oldest_age`, `billing.work.failing`), and alert on aging `submitting` refunds well before their 23-hour safe retry window closes (`billing.refunds.submitting.oldest_age`); a healthy account service confirms durable delivery, not that the worker has completed the financial effect.

Ingress and financial execution have separate database protocol versions. An account service may continue recording v1 requests while compatible workers evolve. Workers and direct operator commands refuse incompatible execution versions before performing financial work. An incompatible change requires stopping and draining old workers/operator processes before changing the execution version/schema and starting the new build; do not change that version underneath an admitted operation. Unsupported job kinds or versions remain pending for review rather than being silently marked complete.

## Inspect and repair

```sh
eidola-billing-worker inspect --account "$BILLING_ACCOUNT_ID"
eidola-billing-worker reconcile --account "$BILLING_ACCOUNT_ID"
eidola-billing-worker drain-events --limit 32
```

`inspect` reads local records. `reconcile` fetches current Stripe state, verifies purchase provenance, and atomically applies that account's purchases, refunds, and disputes. It also resumes already-approved refund operations and account closures. It cannot choose a new discretionary credit effect.

The account service durably records verified webhook identities before acknowledging them. Separately deployed workers drain this database work queue, including interrupted internal operations. Provider facts are fetched through the same reconciliation path. Events can arrive twice or out of order without creating a second business operation.

Account holders request repair through authenticated `POST /v1/account/reconcile` and read its status through `GET /v1/account/reconcile`; neither requires accepting new terms or a configured Stripe client. The response tracks requested and completed generations so a request arriving during a running repair remains pending. A completed report records observations and unresolved review items; it is not a promise that a pending Stripe refund has settled. Direct `eidola-billing-worker reconcile` remains available to an operator under the same account lock.

Read `review` items in the result. Unknown grant terms, unsupported payment funding, or an ambiguous old refund attempt require investigation. Do not guess cash value from credit face value. An unexplained external refund is recorded without canceling credits; decide any remedy explicitly.

## Refund an eligible balance

1. Establish the account and purchase from the authenticated account or payment evidence. A payment receipt can support cancellation/refund without restoring a lost account secret. Verify evidence before acting; an account ID alone is not proof of entitlement.
2. Review the remaining unconverted credits, purchase price, expiration, prior refunds, disputes, and the time the request was received. For multiple purchases, each is valued at its own price.
3. Generate an operation UUID and retain it with the case. Quote the request, then execute that exact request using the same UUID.

```sh
eidola-billing-worker new-operation
eidola-billing-worker refund --account "$BILLING_ACCOUNT_ID" \
  --purchase "$BILLING_PURCHASE_ID" --operation "$BILLING_OPERATION_ID" \
  --credits 1000000 --reason 'case 123: unused balance requested'
eidola-billing-worker refund --account "$BILLING_ACCOUNT_ID" \
  --purchase "$BILLING_PURCHASE_ID" --operation "$BILLING_OPERATION_ID" \
  --credits 1000000 --reason 'case 123: unused balance requested' --execute
```

The quote makes no mutations and can become stale. Execution rechecks current state, reserves the exact credits in the database, then calls Stripe, then records the result. The reservation prevents concurrent conversion. Rounding the cash amount never consumes extra credits. A repeated operation UUID with different instructions is refused.

For a delayed support request whose eligible credits expired before an operator could reserve them, do not reject the request merely because time passed. Review the receipt timestamp and account ledger, excluding credits converted after the request. Use an explicitly valued cash-only remedy for credits that have already expired; record the case and basis. This is a policy remedy when owed, not necessarily goodwill. The tool does not reconstruct a backdated refund request automatically.

## Cash-only exceptions and remedies

```sh
eidola-billing-worker refund --account "$BILLING_ACCOUNT_ID" \
  --purchase "$BILLING_PURCHASE_ID" --operation "$BILLING_OPERATION_ID" \
  --cash-minor 500 --reason 'case 124: reviewed cash-only remedy'
```

Add `--execute` after reviewing the quote. `--cash-minor` is expressed in the original payment currency's smallest unit. It cannot be combined with `--credits`, and it causes no credit deduction. Use it for approved goodwill, non-delivery remedies, or other reviewed exceptions. A cash-only refund still counts toward the amount already returned for that payment.

Examples needing judgment include a subscription that renewed while its holder reviewed new terms, a timely refund request handled after expiration, and a valid service-failure claim despite ACT conversion. An ACT conversion is not proof that usable service was delivered. Preserve mandatory remedies; do not promise recovery or tracing of the customer's anonymous tokens.

## Interrupted or failed refunds

```sh
eidola-billing-worker resume-refund --operation "$BILLING_OPERATION_ID"
```

Use the same operation after a timeout, lost response, process crash, or uncertain provider error. Reconciliation first searches for the refund under its durable operation metadata. A safe retry uses the same Stripe idempotency key. An uncertain attempt older than the conservative retry window is refused for review; generating a new UUID is not a remedy for uncertainty.

A rejected retry does not prove that the original request failed. For example, a changed API key may allow reads but refuse refund creation while Stripe is still recovering the first request. The operation stays `submitting`; do not release its credits, replace the attempt, or arrange an alternate payout until the original outcome is established.

If the retry window expires with no refund object, preserve the hold and escalate to Stripe using the operation's idempotency key (`eidola/refund/v1/<operation UUID>`) and request records. An empty refund list is not proof that an earlier request cannot still complete. A crash before the POST, or a database failure after receiving a rejection, can also leave this conservative state. There is deliberately no force-fail command: resolve the provider outcome first, then arrange a reviewed, audited repair under the account's normal locks if no provider object can resolve it. Never bypass the hold merely to finish closure.

| State | Operator action |
| --- | --- |
| `prepared` | Resume to send the authorized refund, or release it if it should not proceed. |
| `submitting` | Outcome is uncertain. Resume/reconcile; do not release or create an unrelated replacement. |
| `pending`, `requires_action` | Follow the provider's pending/action state. Webhooks reconcile the result; credits remain reserved. |
| `succeeded` | The recorded cash return and credit effect are complete. |
| `failed`, `canceled` | Keep the reservation while choosing a remedy. Retry with a new attempt ID, arrange an alternate payout, or release eligible credits. |
| `released` | Credits were restored. This operation cannot send money later. |
| `superseded` | A replacement attempt owns the same reservation. Follow the replacement operation. |

```sh
eidola-billing-worker retry-refund --operation "$BILLING_OPERATION_ID" \
  --new-operation "$BILLING_REPLACEMENT_ID" --reason 'case 123: definitive failure, retry'
eidola-billing-worker release-refund --operation "$BILLING_OPERATION_ID"
```

A replacement is allowed only after definitive failure/cancellation and transfers the existing reservation; it does not reserve or debit credits again. This preserves a timely request even after the original credits expire. Releasing an expired hold is refused: restoring already-expired credits would erase the customer's frozen refund entitlement.

If the original payment method cannot receive the refund, arrange an approved alternate payout and retain its evidence. Then record the completed payout:

```sh
eidola-billing-worker confirm-external-refund --operation "$BILLING_OPERATION_ID" \
  --reference 'case 123: alternate payout reference'
```

This command records money already returned; it does not send money. It is refused for an ambiguous in-flight Stripe attempt. Establish that there is no competing payout before paying by another route. The external return remains part of the payment's refund accounting.

Later observations of the failed Stripe refund cannot undo the alternate settlement. An unexpected additional Stripe return is recorded as separate cash and flagged for review. Releasing a hold or recording an alternate payout on a closing account also queues another closure pass, so no webhook or repeated close command is needed.

## Subscriptions and account closure

```sh
eidola-billing-worker cancel-subscriptions --account "$BILLING_ACCOUNT_ID"
eidola-billing-worker close --account "$BILLING_ACCOUNT_ID" --reason 'case 125: customer closure'
eidola-billing-worker close --account "$BILLING_ACCOUNT_ID" --reason 'case 125: customer closure' --execute
```

Cancellation stops renewals; granted credits keep their expiry. It does not implicitly refund them. Close without `--execute` displays the current records. Executing closure freezes new purchases/conversions first, preserves the eligible balance at closure, cancels subscriptions, and refunds that balance after prior returns and chargebacks. Pending refunds leave closure resumable. Repeating the command, account repair, or a queued job resumes the recorded closure.

A checkout already underway can finish after closure. Reconciliation records that payment and refunds its credits instead of leaving a closed account with unusable paid value. Closing an account never revokes previously issued ACTs. Deleting credentials on a device is not account closure or cancellation.

Reviewing new terms does not itself cancel a subscription or authorize closure. The existing terms and renewal authorization continue until acceptance or cancellation; handle exceptional refund requests individually.

## Chargebacks and externally initiated refunds

No operator command should mimic a chargeback by manually debiting credits. Reconcile the authoritative dispute. Inquiries move no funds. A real reversal deducts its full cash value, using the original purchase prices of affected credits, including across purchases; any uncovered debt persists separately from credit expiry. Prior refunds and reversals are accounted for once. A win undoes the recorded effect with the original expiration dates.

A dispute alone does not establish fraud or close the account. Any remaining positive spendable balance stays usable; already-issued ACTs cannot be traced or clawed back. Payment blocking belongs in Stripe and privately authorized support actions. Determine fraud or termination independently of ledger repair.

If someone refunds through the Stripe dashboard, reconcile it. The cash record must agree with Stripe, but there is no inferred permission to cancel credits. The result is flagged for review. Use the internal tool for future refunds so the intended credit effect is recorded before the cash request.
