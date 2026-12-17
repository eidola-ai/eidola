# Infrastructure and vendors

This is the complete list of third parties that process data in the operation of Eidola's service, website, and business — what each one is for, and exactly what it can see. Inference content never reaches any of these parties in a form they can read, link, or keep, and most of them never see anything about you at all.

## Processors — parties handling data on our behalf

| Vendor | Role | What it sees |
| --- | --- | --- |
| **Stripe** | Payment processing | Your payment details, email, and transaction history — the full payment identity. Also acts as an *independent controller* under [its own policy](https://stripe.com/privacy) for network-wide fraud prevention and its legal compliance; that role is Stripe's own and not assignable by us. |
| **PlanetScale** | Managed PostgreSQL hosting for the billing database | Pseudonymous billing records: account UUIDs, secret hashes, the credit ledger (amounts, timings, expiries), Stripe customer references, and encrypted credential-issuer keys. Separately, for anonymous spends: each spent credential's nullifier, with its refund encrypted under a key that needs the client's own secret, under no account and no timestamp. No names, emails, IP addresses, or content. |
| **Grafana Cloud** | Telemetry (OpenTelemetry traces, metrics, logs) | Operational telemetry only. Each service includes its pinned image reference, image digest, and deployment configuration digest when available. From the gateway and engines it is limited to generic, unidentifiable fields: counters and histograms aggregated across requests (latency by route and operation, token and issued-credit totals, stream outcomes), never a per-request record — **no traces are sent for ordinary traffic, on any surface.** The exception is a request that explicitly asks to be traced by sending a `traceparent`, which is how we profile our own traffic in production. From the account service and billing worker: request and job counts, Stripe call counts, aggregate debited credits, and purchases, refunds, and disputes with their amounts by kind and currency, never an account or a Stripe identifier; the account service sends a trace only for a request that asks for one the same way. Never content. |
| **Google Workspace** | Company email | The contents of email you send us and we send you — the one store of ordinary personal information we hold. |
| **Cloudflare** | Object storage (R2) for the mirror of release-build inputs | Public build inputs only — the source archives, base images and packages release builds compile from — and the requests that read them. No user data and no content. Nothing is trusted from it: every input is checked against a hash pinned in the source tree ([build-input mirror](contributing/build-input-mirror.md)). |
| **GitHub** | Repository, releases, CI, and website hosting (GitHub Pages) | Public repository activity under GitHub's own terms; standard short-lived web-server logs (visitor IPs) for the website and release downloads, which we do not receive. |

## Infrastructure inside the trust boundary

| Vendor | Role | What it sees |
| --- | --- | --- |
| **Tinfoil** | Confidential-compute hosting, for the gateway, the inference engines and billing | Ciphertext, attested enclaves, and network metadata (connection IPs, timing, volume). Inference content is decrypted only inside enclaves whose measurements are verified on every connection: the client verifies the gateway's, and the gateway verifies each engine's against the deployments its own build pins — see [Architecture](architecture.md#the-inference-engine) and the [threat model](threat-model.md). We treat Tinfoil's network layer as potentially logging transport metadata, like any network operator. Tinfoil also stores the credentials our services are deployed with, so it is in a position to read what our billing database and Stripe keys can reach. |

## Independent platforms we participate in

| Platform | Role | Notes |
| --- | --- | --- |
| **Apple** | Developer ID code signing and notarization for direct macOS distribution | Receives each notarized release binary and the Apple developer-team identity attached to it. Apple can revoke the certificate or notarization trust used by Gatekeeper; see [Apps & platform verification](apps.md#macos-and-apple-signing). It does not process Eidola inference content or ordinary account data. |
| **Matrix.org Foundation** | Homeserver hosting our public community rooms | An independent controller under its own privacy policy. Room content is public and federates to servers nobody controls; see the privacy policy's community section. |
