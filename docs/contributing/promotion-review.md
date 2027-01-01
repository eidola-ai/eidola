# Reviewing a promotion

On a same-repository `next` → `main` PR, [Review promotion](../../.github/workflows/promotion-review.yml) runs when the PR opens, reopens or changes head. Each report is a new public comment. The usual GitHub code and security reviews run independently. The review is advisory. It cannot authorize a release or substitute for an attestant's judgment.

## Review scope

The comparison starts at the highest final release tag in the candidate's history, even if it matches the workspace version. A release candidate or a previous promotion never resets the comparison. The reviewer reads the [instructions](../../.github/reviews/promotion.md) and [report format](../../.github/reviews/promotion.schema.json) from the proposed commit and assesses the earlier promises against the combined changes. A section assessment can identify gaps. It does not certify coverage.

Prepare [user-facing notes](../../releases/notes/README.md) with the version bump or earlier. Cover everything significant since the previous GA. One file serves the RCs and final release. Before a bump, the reviewer considers drafts for later versions and ignores notes for shipped releases. After a bump, it reviews only the target version. It suggests amendments when useful and can offer a draft if notes are absent. It never commits notes.

A promotion may update a download link or publish a blog post without preparing a release. Neither notes nor a version bump are prerequisites. The review still considers the entire range, including changed promises and files embedded in release artifacts. The existing build gates are unchanged.

## Promoting

1. Read the public report and investigate the findings. Check the candidate SHA and the linked comparison. Each change to `next` needs a fresh report.
2. When the checks are green, a repository writer can comment `/promote`. For a material privacy, security or disclosure concern, explain the decision in the same public comment. For example, `/promote 12345.1 The new restriction is intentional and the notes explain its effect.` Use the run and attempt printed in the latest report. Never put sensitive incident details in public comments.
3. A concern remains relevant across reruns on the same commit range, even if a later review omits it. New suggestions or coverage gaps alone require no acknowledgment. Missing, failed, stale or incomplete reviews block promotion. After a provider failure or a new GA tag, use **Re-run all jobs** on the review workflow and wait for publication before commenting again.

This is a development check. The comments are ordinary GitHub records and can be removed by someone with sufficient access. They are outside the signed release and offline client verification.

## How the CI review runs

The [review job](../../.github/workflows/promotion-review.yml) runs a checksum-pinned OpenCode CLI against an Eidola proxy. Its checkout is read-only, with full history and no persisted checkout credentials. A Linux namespace limits the reviewer to the checkout, system tools, disposable storage and a local relay. Only the relay sends the proxy credential. It accepts streaming Chat Completions requests for one model and never follows redirects. The ordinary Codex integration is independent. Local development and tests require neither OpenCode nor a provider account.

The reviewer has 28 tool rounds, then a tool-free opportunity to finish within a hard request limit. The runner requires a successful inspection tool call and a final response. It can strip a JSON code fence. It never asks the model to change an incomplete verdict to pass validation. A separate job checks the format, range, section coverage and draft policy. Only the publisher can comment, and it has no checkout or proxy credential.

An otherwise valid incomplete report gets a public warning and the publication check fails. Investigate its gaps before starting a fresh review. Material concerns in that report still count on reruns. A malformed report, wrong range, or missing final answer fails without a comment.

## One-time setup for repository administrators

1. Run a dedicated Eidola profile with a backend that supports streamed Chat Completions and tool use, on an Eidola version whose proxy serves `/v1/chat/completions`. For Tinfoil, point an OpenAI-compatible backend at the local verifying Tinfoil Proxy and keep the upstream credential there on the host. Expose just the review backend in Eidola and create a dedicated, revocable Eidola proxy key. Check the exact model ID in the proxy's `GET /v1/models` response.
2. Keep [Eidola on loopback](../guide/tools-and-cli.md) behind a TLS reverse proxy reachable from GitHub-hosted runners. Allow `POST /v1/chat/completions`, forward the bearer header and stream responses without buffering or redirects. Allow request bodies up to 2 MiB and long responses. Limit usage and monitor spending on the host. Protect the proxy profile and logs as sensitive data.
3. Create the [GitHub environment](https://github.com/eidola-ai/eidola/settings/environments) **promotion-review**. Under **Selected branches and tags**, add the branch pattern `refs/pull/*/merge`. Require a trusted reviewer and disable administrator bypass. A solo maintainer who initiates promotions must be able to approve their own runs. [GitHub matches the PR merge ref](https://docs.github.com/en/actions/reference/workflows-and-actions/deployments-and-environments#deployment-branches-and-tags), so selecting only `next` or `main` will block these jobs.
4. Set the three values below **on the environment**. Keep the key out of repository and organization secrets. The review job needs no OpenAI federation, account or API key.
5. Approve only **Review changes since GA** on a same-repository `next` → `main` promotion after checking the proposed workflow, scripts and head. The branch pattern also matches unrelated PRs, which could change their own workflow to request this environment. Decline those requests. Approval grants use of the key to the job and conveys no approval of the promotion.
6. Verify the first report and require **Publish promotion review** on `main` once it has run. The `/promote` workflow runs from the default branch. Until the new guard reaches that branch, check the report and respond publicly to material concerns from all attempts before promoting.

| Environment setting | Kind | Example |
| --- | --- | --- |
| `EIDOLA_REVIEW_BASE_URL` | Variable | `https://review.example.org/v1` |
| `EIDOLA_REVIEW_MODEL` | Variable | `kimi-k3-1-pro@tfreview` |
| `EIDOLA_REVIEW_API_KEY` | Secret | Dedicated Eidola proxy key, without the `Bearer ` prefix |

Changes to the reviewer on PRs to `next` run a [Linux smoke test](../../.github/workflows/test-promotion-review.yml) with a simulated upstream, no environment and no paid requests.
