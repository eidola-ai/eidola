#!/usr/bin/env python3
"""GitHub side effects of the scheduled CVM check, separate from the builder."""

import base64
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cvm


def gh(*args, payload=None):
    cmd = ["gh", "api", *args]
    if payload is not None:
        cmd += ["--method", "POST", "--input", "-"]
    return subprocess.check_output(
        cmd, text=True, input=json.dumps(payload) if payload is not None else None
    ).strip()


def newest(tags, current):
    candidates = [tag for tag in tags if cvm.STABLE.fullmatch(tag)]
    if not candidates:
        raise ValueError("no stable CVM releases found")
    latest = max(candidates, key=cvm.version)
    return latest if cvm.version(latest) > cvm.version(current) else None


def already_reported(repo, tag):
    branches = gh(f"repos/{repo}/pulls?state=open&base=next&per_page=100",
                  "--paginate", "--jq", '.[] | select(.user.login == "github-actions[bot]") | .head.ref')
    if any(b.startswith(f"automation/cvm-{tag}-") for b in branches.splitlines()):
        return True
    titles = gh(f"repos/{repo}/issues?state=open&per_page=100", "--paginate", "--jq",
                '.[] | select(.pull_request == null and .user.login == "github-actions[bot]") | .title')
    return issue_title(tag) in titles.splitlines()


def discover(repo):
    tags = gh(f"repos/{cvm.UPSTREAM}/releases?per_page=100", "--paginate", "--jq",
              ".[] | select(.draft == false and .prerelease == false) | .tag_name")
    current, _ = cvm.PIN.read_text().split()
    tag = newest(tags.splitlines(), current)
    if not tag or already_reported(repo, tag):
        print(f"No pending CVM update (pinned {current})")
        return
    commit = gh(f"repos/{cvm.UPSTREAM}/commits/{tag}", "--jq", ".sha")
    if not re.fullmatch("[0-9a-f]{40}", commit):
        raise ValueError("unexpected upstream commit")
    with tempfile.TemporaryDirectory() as tmp:
        digest = cvm.attest(tag, commit, Path(tmp))
    base = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    print(f"Reproduce {tag} ({commit}) against {digest}")
    with open(os.environ["GITHUB_OUTPUT"], "a") as out:
        print(f"tag={tag}\ncommit={commit}\ndigest={digest}\nbase={base}", file=out)


def issue_title(tag):
    return f"CVM {tag} failed to reproduce"


def mismatch(tag, annotations):
    # Only the host-side comparison, after a successful container exit, emits
    # this annotation. Do not quote arbitrary compiler or runner logs in an issue.
    prefix = f"CVM hash mismatch {tag} "
    names = {*cvm.filenames(tag), cvm.checksum_file(tag)}
    for item in annotations:
        message = item["message"]
        if not message.startswith(prefix):
            continue
        rows = []
        for line in message[len(prefix):].split(" | "):
            match = re.fullmatch(r"(\S+) expected ([a-f0-9]{64}) rebuilt ([a-f0-9]{64})", line)
            if not match or match[1] not in names or match[2] == match[3]:
                raise ValueError("malformed CVM mismatch annotation")
            rows.append(f"| `{match[1]}` | `{match[2]}` | `{match[3]}` |")
        return "\n".join(rows)
    return None


def report(repo, tag, body):
    # The isolated build job has no outputs or write permission. Its failed
    # check distinguishes a digest mismatch from an ordinary build failure.
    run = os.environ["GITHUB_RUN_ID"]
    attempt = os.environ["GITHUB_RUN_ATTEMPT"]
    jobs = json.loads(gh(f"repos/{repo}/actions/runs/{run}/attempts/{attempt}/jobs"))
    job, = (j for j in jobs["jobs"] if j["name"] == "Reproduce CVM")
    check = int(job["check_run_url"].rsplit("/", 1)[1])
    annotations = gh(f"repos/{repo}/check-runs/{check}/annotations?per_page=100",
                     "--paginate", "--slurp")
    rows = mismatch(tag, (a for page in json.loads(annotations) for a in page))
    if not rows:
        print("No completed comparison reported a mismatch. See the failed build.")
        return
    if already_reported(repo, tag):
        return
    message = (f"The source build completed but produced different bytes.\n\n{body}\n\n"
               f"| File | Published SHA-256 | Rebuilt SHA-256 |\n| --- | --- | --- |\n{rows}")
    print(json.loads(gh(f"repos/{repo}/issues", payload={
        "title": issue_title(tag), "body": message,
    }))["html_url"])


# Use GitHub's signed bot commits. No maintainer signing key or PAT in Actions.
COMMIT = """
mutation($input: CreateCommitOnBranchInput!) {
  createCommitOnBranch(input: $input) { commit { oid signature { isValid } } }
}"""


def changes():
    # Only these inputs can be proposed, even if the build left other files.
    paths = [cvm.PIN, cvm.DOC, cvm.GATEWAY, cvm.RELEASES,
             cvm.TRUST / "engine-enclaves.json", cvm.TRUST / "server-enclave.json",
             Path("crates/measure-enclave/tests/fixtures/published-igvms.txt"),
             *Path("deploy/engine").glob("*/*/tinfoil-config.yml")]
    subprocess.run(["git", "add", "-A", "--", *paths], check=True)
    subprocess.run(["git", "diff", "--cached", "--check"], check=True)
    names = subprocess.check_output(["git", "diff", "--cached", "--name-only", "-z",
                                     "--no-renames", "--", *paths], text=True)
    additions, deletions = [], []
    for name in names.rstrip("\0").split("\0"):
        path = Path(name)
        if path.is_file() and not path.is_symlink():
            contents = base64.b64encode(path.read_bytes()).decode("ascii")
            additions.append({"path": name, "contents": contents})
        elif not path.exists() and cvm.RELEASES in path.parents:
            deletions.append({"path": name})
        else:
            raise ValueError(f"unexpected change to {name}")
    if not additions or not deletions:
        raise ValueError("no CVM release rotation staged")
    return {"additions": additions, "deletions": deletions}


def propose(repo, tag, body):
    if already_reported(repo, tag):
        return
    base = os.environ["BASE"]
    # An unrelated merge during the long rebuild need not lose the result.
    current = gh(f"repos/{repo}/contents/{cvm.PIN}?ref=next", "--jq", ".content")
    if cvm.version(base64.b64decode(current).decode().split()[0]) >= cvm.version(tag):
        print("The base has already adopted this or a newer release")
        return
    branch = f"automation/cvm-{tag}-{os.environ['GITHUB_RUN_ID']}-{os.environ['GITHUB_RUN_ATTEMPT']}"
    title = f"Update Tinfoil CVM to {tag}"
    files = changes()
    gh(f"repos/{repo}/git/refs", payload={"ref": f"refs/heads/{branch}", "sha": base})
    response = json.loads(gh("graphql", payload={"query": COMMIT, "variables": {"input": {
        "branch": {"repositoryNameWithOwner": repo, "branchName": branch},
        "expectedHeadOid": base, "message": {"headline": title}, "fileChanges": files,
    }}}))
    if not response["data"]["createCommitOnBranch"]["commit"]["signature"]["isValid"]:
        raise ValueError("GitHub did not sign the bot commit")
    message = (f"All CPU and GPU artifacts and the checksum file reproduced byte for byte.\n\n"
               f"{body}\n\nReview the platform changes and run the normal release process "
               "before deployment. The gateway measurement and client URL will change.")
    print(json.loads(gh(f"repos/{repo}/pulls", payload={
        "title": title, "body": message, "base": "next", "head": branch,
    }))["html_url"])


def main():
    repo = os.environ["GITHUB_REPOSITORY"]
    action = sys.argv[1]
    if action == "discover":
        discover(repo)
        return
    tag = os.environ["TAG"]
    cvm.version(tag)
    body = (f"[Release](https://github.com/{cvm.UPSTREAM}/releases/tag/{tag}) · "
            f"[Source](https://github.com/{cvm.UPSTREAM}/commit/{os.environ['COMMIT']}) · "
            f"[Rebuild]({os.environ['RUN_URL']})\n\n"
            f"Attested checksum file SHA-256 `{os.environ['DIGEST']}`")
    {"report": report, "propose": propose}[action](repo, tag, body)


if __name__ == "__main__":
    main()
