"""Prepare, validate and render a review of the changes since the last GA."""

import json
import os
from pathlib import Path
import re
import runpy
import subprocess
import sys
import unicodedata

ROOT = Path(__file__).resolve().parents[2]
REVIEWS = ROOT / ".github/reviews"
SCRIPTS = ROOT / "scripts"
precedence = runpy.run_path(str(SCRIPTS / "previous-release.py"))["precedence"]


def git(*args):
    return subprocess.check_output(["git", *args], text=True).strip()


def baseline():
    # A promotion may happen before the next version bump. Include the
    # already-shipped workspace version, unlike the signing guard.
    if git("rev-parse", "--is-shallow-repository") != "false":
        raise ValueError("Fetch full history and tags before reviewing")
    tags = git("tag", "--merged", "HEAD", "--list", "v*").splitlines()
    finals = [tag for tag in tags if "-" not in tag and precedence(tag[1:])]
    if not finals:
        raise ValueError("No GA tag in the candidate's history")
    tag = max(finals, key=lambda t: precedence(t[1:]))
    return tag, git("rev-parse", "--verify", f"refs/tags/{tag}^{{commit}}")


def scope(expected_head):
    head = git("rev-parse", "HEAD")
    if head != expected_head:
        raise ValueError("Checkout does not match the promotion head")
    tag, base = baseline()
    version = subprocess.check_output(
        [sys.executable, "-I", SCRIPTS / "workspace-version.py", "Cargo.toml"],
        text=True,
    ).strip()
    files = git("ls-tree", "-r", "--name-only", head, "--", "releases/notes").splitlines()
    # A new draft can land before Cargo.toml changes. Never review a
    # previous release's notes or guess a version for a website promotion.
    if precedence(version) < precedence(tag[1:]):
        raise ValueError("Workspace version predates the latest GA")
    before_bump = version == tag[1:]
    notes = []
    for path in files:
        if not re.fullmatch(r"releases/notes/[0-9]+\.[0-9]+\.[0-9]+\.txt", path):
            continue
        target = Path(path).stem
        key = precedence(target)
        if key and key > precedence(tag[1:]) and (before_bump or version == target):
            notes.append(path)

    sections = set()
    for sha in (base, head):
        document = git("show", f"{sha}:docs/privacy-guarantees.md")
        numbers = re.findall(r"^## (\d+)\. ", document, re.MULTILINE)
        if not numbers:
            raise ValueError("Could not identify numbered privacy sections")
        sections.update(map(int, numbers))
    return dict(base=base, head=head, tag=tag, version=version, before_bump=before_bump,
                notes=notes, sections=sorted(sections))


def prompt(info):
    instructions = (REVIEWS / "promotion.md").read_text()
    state = "No version bump. A release is not required." if info["before_bump"] else "Version bumped."
    return f"""{instructions}
## Review inputs

Previous GA {info['tag']} at {info['base']}
Candidate {info['head']} (workspace {info['version']}). {state}
Inspect with git diff {info['base']} {info['head']}
Required section numbers {info['sections']}
Upcoming notes to assess (read at candidate): {', '.join(info['notes']) or 'none'}
"""


def validate(report, info, *, allow_incomplete=False):
    # Check the exact schema subset we use, including types and extra
    # fields, independently of the provider's structured-output support.
    def check(value, spec, field=None):
        kind = spec["type"]
        types = {"object": dict, "array": list, "integer": int, "string": str, "boolean": bool}
        if type(value) is not types[kind]:
            raise ValueError(f"Expected {kind} in review")
        if kind == "object":
            if set(value) != set(spec["properties"]):
                raise ValueError("Unexpected or missing review fields")
            for key, child in spec["properties"].items():
                check(value[key], child, key)
        elif kind == "array":
            for item in value:
                check(item, spec["items"])
        elif kind == "string":
            if not value.strip() and field != "draft":
                raise ValueError("Empty review field")
            if any(c != "\n" and unicodedata.category(c) in ("Cc", "Cf", "Cs") for c in value):
                raise ValueError("Control character in report")

    check(report, json.loads((REVIEWS / "promotion.schema.json").read_text()))
    if (not allow_incomplete and not report["completed"]) or any(report[k] != info[k] for k in ("base", "head")):
        raise ValueError("Incomplete review or wrong commit range")
    if sorted(s["number"] for s in report["sections"]) != info["sections"]:
        raise ValueError("Expected exactly one assessment per privacy section")
    if report["draft"]:
        if info["notes"]:
            raise ValueError("Unexpected rewrite of existing notes")
        runpy.run_path(str(SCRIPTS / "prepare-release-notes.py"))["validate"](report["draft"].encode())


def block(text):
    # Literal Markdown preserves text without allowing mentions, images,
    # command impersonation, links or fences to escape the block.
    return "\n".join("    " + line for line in text.splitlines())


def render(report, info, repo, run, *, allow_incomplete=False):
    validate(report, info, allow_incomplete=allow_incomplete)
    base, head = info["base"], info["head"]
    url = f"https://github.com/{repo}"
    status = "material" if report["material"] else "advisory"
    if not report["completed"]:
        status = "incomplete-" + status
    lines = [
        f"<!-- eidola-review {run} {base} {head} {status} -->",
        "## Promotion review",
        f"[{info['tag']} → {head[:12]}]({url}/compare/{base}..{head}) · "
        f"[OpenCode run]({url}/actions/runs/{run.replace('.', '/attempts/')}) · "
        f"[Instructions]({url}/blob/{head}/.github/reviews/promotion.md)",
        block(report["summary"]),
    ]
    if not report["completed"]:
        lines.insert(2, "**Incomplete review. Promotion is blocked. Investigate the gaps and re-run all jobs.**")
        if report["material"]:
            lines += ["### ⚠️ Material concerns remain relevant on rerun", *map(block, report["material"])]
    elif report["material"]:
        lines += ["### ⚠️ Material concerns require a public response",
                  *map(block, report["material"]),
                  f"After investigating, a maintainer can explain the decision with "
                  f"`/promote {run} <reason>`. A changed candidate requires a new review."]
    else:
        lines.append("No new material concerns reported. Human attestants remain responsible for review.")
        lines.append(f"If a prior run raised material concerns on this range, use `/promote {run} <reason>`.")
    for title, field in [("Disclosed changes", "disclosed"), ("Questions and coverage gaps", "gaps")]:
        if report[field]:
            lines += ["### " + title, *map(block, report[field])]
    lines += ["### Release notes"]
    if info["notes"]:
        lines.append(", ".join(f"[{p}]({url}/blob/{head}/{p})" for p in info["notes"]))
    elif info["before_bump"]:
        lines.append("No upcoming notes yet. This promotion does not require a release.")
    lines += [block(report["notes"]), *map(block, report["suggestions"])]
    if report["draft"]:
        lines += ["<details><summary>Optional draft for maintainers</summary>", block(report["draft"]), "</details>"]
    lines.append("<details><summary>Privacy guarantees by section</summary>")
    for section in sorted(report["sections"], key=lambda s: s["number"]):
        lines += [f"**§{section['number']}**", block(section["assessment"])]
    lines.append("</details>")
    body = "\n\n".join(lines)
    if len(body.encode()) > 60000:
        raise ValueError("Report too large for a single public comment")
    return body


if __name__ == "__main__":
    info = scope(os.environ["HEAD_SHA"])
    if sys.argv[1] == "prepare":
        print(prompt(info))
    elif sys.argv[1] == "render":
        run = f"{os.environ['GITHUB_RUN_ID']}.{os.environ['GITHUB_RUN_ATTEMPT']}"
        report = json.loads(os.environ["REPORT"])
        body = render(report, info, os.environ["GITHUB_REPOSITORY"], run, allow_incomplete=True)
        print("completed=" + json.dumps(report["completed"]))
        # Single-line JSON, never raw model output in an Actions command file.
        print("payload=" + json.dumps({"body": body}, ensure_ascii=False))
    else:
        sys.exit("Expected prepare or render")
