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

## One-time setup for repository administrators

The [Codex Action](https://github.com/openai/codex-action#github-actions-oidc) uses a dedicated OpenAI API project service account with model access and API billing. The existing GitHub Codex connection needs no changes. Local development and tests do not require a model or credentials.

1. In OpenAI Platform, open **Organization settings → Security → Workload Identity Provider**. Follow the [GitHub federation guide](https://developers.openai.com/api/docs/guides/workload-identity-federation/github-actions). Create an OIDC provider with GitHub discovery, issuer `https://token.actions.githubusercontent.com` and audience `https://api.openai.com` (the Action default).
2. Map it to the dedicated service account. Limit the mapping to model requests (`api.model.request`) and require **all** the following claims. The trailing wildcard covers the changing PR number. Keep write tokens disabled for fork PRs. The workflow additionally checks that the head repository is this one.
3. Add the provider ID and service account ID to [GitHub Actions repository variables](https://github.com/eidola-ai/eidola/settings/variables/actions) as `OPENAI_IDENTITY_PROVIDER_ID` and `OPENAI_SERVICE_ACCOUNT_ID`. These are identifiers. Do not add an API key.
4. Verify the first promotion's report and add **Publish promotion review** from GitHub Actions as a required check on `main` once it has run. The `/promote` command runs from the default branch, so its explicit report and acknowledgment checks take effect after the first promotion containing this change. For that first promotion, check the report and respond to material concerns manually before invoking `/promote`.

| Claim | Required value |
| --- | --- |
| `repository` | `eidola-ai/eidola` |
| `repository_id` | `1113327111` |
| `event_name` | `pull_request` |
| `base_ref` | `main` |
| `head_ref` | `next` |
| `workflow_ref` | `eidola-ai/eidola/.github/workflows/promotion-review.yml@refs/pull/*` |

Only the read-only review job can request a GitHub identity token. A separate job validates and formats the report, and a third job can publish a comment without a checkout. No model job has promotion or release credentials.
