"""GitHub API helpers for scheduled dependency updates against next."""

import json
import os
import subprocess


def api(*args, payload=None):
    cmd = ["gh", "api", *args]
    if payload is not None:
        cmd += ["--method", "POST", "--input", "-"]
    return subprocess.check_output(
        cmd, text=True, input=json.dumps(payload) if payload is not None else None
    ).strip()


def has_open_pr(repo, name):
    branches = api(f"repos/{repo}/pulls?state=open&base=next&per_page=100",
                   "--paginate", "--jq", '.[] | select(.user.login == "github-actions[bot]") | .head.ref')
    return any(b.startswith(f"automation/{name}-") for b in branches.splitlines())


# Use GitHub's signed bot commits. No maintainer signing key or PAT in Actions.
COMMIT = """
mutation($input: CreateCommitOnBranchInput!) {
  createCommitOnBranch(input: $input) { commit { oid signature { isValid } } }
}"""


def open_pr(repo, base, name, title, body, files):
    branch = f"automation/{name}-{os.environ['GITHUB_RUN_ID']}-{os.environ['GITHUB_RUN_ATTEMPT']}"
    api(f"repos/{repo}/git/refs", payload={"ref": f"refs/heads/{branch}", "sha": base})
    response = json.loads(api("graphql", payload={"query": COMMIT, "variables": {"input": {
        "branch": {"repositoryNameWithOwner": repo, "branchName": branch},
        "expectedHeadOid": base, "message": {"headline": title}, "fileChanges": files,
    }}}))
    signature = response["data"]["createCommitOnBranch"]["commit"]["signature"]
    if not signature or not signature["isValid"]:
        raise ValueError("GitHub did not sign the bot commit")
    print(json.loads(api(f"repos/{repo}/pulls", payload={
        "title": title, "body": body, "base": "next", "head": branch,
    }))["html_url"])
