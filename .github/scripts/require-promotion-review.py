"""Require a published review and, for material concerns, public disposition.

Run only from the trusted main branch in the existing /promote workflow.
Never load code from the PR or execute a maintainer's explanation.
"""

import json
import os
from pathlib import Path
import re
import runpy
import subprocess

RECEIPT = re.compile(
    r"<!-- eidola-review (\d+\.\d+) ([a-f0-9]{40}) ([a-f0-9]{40}) (incomplete-)?(material|advisory) -->"
)


def check(pr, sha, base, run, comments, command):
    if (run.get("conclusion") != "success" or run["status"] != "completed"
            or run["head_sha"] != sha or run["event"] != "pull_request"
            or not any(p["number"] == pr and p["head"]["sha"] == sha for p in run["pull_requests"])):
        raise ValueError("The latest promotion review for this PR head must succeed")
    key = f"{run['id']}.{run['run_attempt']}"
    current = []
    material = False
    for comment in comments:
        if (comment.get("user") or {}).get("login") != "github-actions[bot]":
            continue
        match = RECEIPT.fullmatch(comment["body"].partition("\n")[0])
        if not match or match[2] != base or match[3] != sha:
            continue
        # Retrying the same candidate cannot silently erase an objection.
        material |= match[5] == "material"
        if match[1] == key and not match[4]:
            current.append(comment["id"])
    if len(current) != 1 or current[0] >= command["id"]:
        raise ValueError("Wait for the current public review before requesting promotion")
    body = command["body"].strip()
    if not material and body == "/promote":
        return
    command_parts = body.split(maxsplit=2)
    if (len(command_parts) != 3 or command_parts[:2] != ["/promote", key]
            or command_parts[2] == "<reason>"):
        raise ValueError(f"Respond to material concerns on this head with /promote {key} <reason>")


def main():
    event = json.loads(Path(os.environ["GITHUB_EVENT_PATH"]).read_text())
    repo = os.environ["GITHUB_REPOSITORY"]
    pr = event["issue"]["number"]

    def api(path, *args):
        return json.loads(subprocess.check_output(["gh", "api", f"repos/{repo}/{path}", *args]))

    candidate = api(f"pulls/{pr}")
    head = candidate["head"]
    if (candidate["base"]["ref"] != "main" or candidate["state"] != "open"
            or head["repo"]["full_name"] != repo or head["ref"] != "next"):
        raise ValueError("Expected an open next → main promotion in this repository")
    sha = head["sha"]
    runs = api("actions/workflows/promotion-review.yml/runs"
               f"?event=pull_request&head_sha={sha}&per_page=1")["workflow_runs"]
    if not runs:
        raise ValueError("Missing promotion review for this head")
    # All shipped GAs are ancestors of main. If a GA was tagged between
    # review and promotion, a fresh review must use the new baseline.
    review = runpy.run_path(str(Path(__file__).with_name("promotion-review.py")))
    _, base = review["baseline"]()
    pages = api(f"issues/{pr}/comments?per_page=100", "--paginate", "--slurp")
    check(pr, sha, base, runs[0], (c for page in pages for c in page), event["comment"])
    print(f"reviewed_sha={sha}")


if __name__ == "__main__":
    main()
