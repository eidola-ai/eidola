#!/usr/bin/env python3
"""Update flake.nix to the latest stable llama.cpp release. Run from the repo root with gh and Nix."""

import argparse
import base64
import json
import os
from pathlib import Path
import re
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import github_update as github

UPSTREAM = "ggml-org/llama.cpp"
FLAKE = Path("flake.nix")
BUILD = r"b[1-9][0-9]*"
TAG = rf"(?:{BUILD}|v[0-9]+\.[0-9]+\.[0-9]+)"
REV = r"[0-9a-f]{40}"
HASH = r"sha256-[A-Za-z0-9+/]{43}="
PIN = re.compile(
    r'^        llamaServerPin = \{\n'
    rf'          tag = "(?P<tag>{TAG})";\n'
    r'          build = "(?P<build>[1-9][0-9]*)";\n'
    rf'          rev = "(?P<rev>{REV})";\n'
    rf'          hash = "(?P<hash>{HASH})";\n'
    r'        \};$', re.MULTILINE
)


def tag_commit(tag):
    # Stable tags can be annotated. Never use the release's target_commitish
    # (possibly a branch) or the SHA of the tag object as the source revision.
    obj = json.loads(github.api(f"repos/{UPSTREAM}/git/ref/tags/{tag}"))["object"]
    if obj["type"] == "tag" and re.fullmatch(REV, obj["sha"]):
        obj = json.loads(github.api(f"repos/{UPSTREAM}/git/tags/{obj['sha']}"))["object"]
    if obj["type"] != "commit" or not re.fullmatch(REV, obj["sha"]):
        raise ValueError(f"{tag} did not resolve to a commit")
    return obj["sha"]


def latest():
    release = json.loads(github.api(f"repos/{UPSTREAM}/releases/latest"))
    tag = release["tag_name"]
    if release["draft"] or release["prerelease"] or not re.fullmatch(TAG, tag):
        raise ValueError("expected a published stable llama.cpp release")
    rev = tag_commit(tag)
    # Older stable releases were bNNNN. Now the release supplies the matching
    # build number as an asset, while most bNNNN releases are prereleases.
    build = tag
    if tag.startswith("v"):
        assets = [a for a in release["assets"] if a["name"] == "nightly-tag.txt"]
        if len(assets) != 1:
            raise ValueError(f"expected one nightly-tag.txt for {tag}")
        asset = int(assets[0]["id"])
        build = github.api(f"repos/{UPSTREAM}/releases/assets/{asset}",
                           "-H", "Accept: application/octet-stream")
        if not re.fullmatch(BUILD, build) or tag_commit(build) != rev:
            raise ValueError(f"nightly-tag.txt does not identify the release commit for {tag}")
    return tag, build[1:], rev


def newer(old, tag, build, rev):
    if (tag == old["tag"] or build == old["build"]) and rev != old["rev"]:
        raise ValueError("upstream changed the commit for a pinned llama.cpp tag")
    if int(build) <= int(old["build"]):
        return False
    if old["tag"].startswith("v"):
        # A maintenance release can have a higher build number on an older line.
        if not tag.startswith("v"):
            return False
        return tuple(map(int, tag[1:].split("."))) > tuple(map(int, old["tag"][1:].split(".")))
    return True


def prefetch(rev):
    result = subprocess.check_output([
        "nix", "--extra-experimental-features", "nix-command", "store", "prefetch-file",
        "--json", "--unpack", "--name", "source", f"https://github.com/{UPSTREAM}/archive/{rev}.tar.gz",
    ], text=True)
    return json.loads(result)["hash"]


def pin_block(tag, build, rev, digest):
    return f'''        llamaServerPin = {{
          tag = "{tag}";
          build = "{build}";
          rev = "{rev}";
          hash = "{digest}";
        }};'''


def update(action):
    text = FLAKE.read_text()
    pins = list(PIN.finditer(text))
    if len(pins) != 1:
        raise ValueError("expected exactly one llamaServerPin in flake.nix")
    old = pins[0]
    tag, build, rev = latest()
    if not newer(old, tag, build, rev):
        print(f"No newer llama.cpp release (pinned {old['tag']}, latest {tag})")
        return

    name = f"llama-cpp-{tag}"
    if action != "update":
        repo = os.environ["GITHUB_REPOSITORY"]
        if github.has_open_pr(repo, name):
            print(f"Already proposed {tag}")
            return

    if action == "propose":
        # Re-resolve the release in the write job. Only accept the hash for
        # the exact commit the read-only job built, never a patch or branch.
        if rev != os.environ["REV"]:
            raise ValueError("llama.cpp release changed during the build")
        digest = os.environ["HASH"]
    else:
        digest = prefetch(rev)
    if not re.fullmatch(HASH, digest):
        raise ValueError("expected an unpacked Nix SHA-256 hash")

    text = text[:old.start()] + pin_block(tag, build, rev, digest) + text[old.end():]
    print(f"llama.cpp {old['tag']} -> {tag} (b{build}, {rev}, {digest})")
    if action == "propose":
        base = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
        url = f"https://github.com/{UPSTREAM}"
        body = (f"[Release]({url}/releases/tag/{tag}) · [Changes]({url}/compare/{old['rev']}...{rev})\n\n"
                f"Build b{build} at {rev}. The Linux llama-server build passed.")
        files = {"additions": [{"path": "flake.nix", "contents": base64.b64encode(text.encode()).decode()}]}
        github.open_pr(repo, base, name, f"Update llama.cpp to {tag}", body, files)
    else:
        FLAKE.write_text(text)
        if action == "check":
            with open(os.environ["GITHUB_OUTPUT"], "a") as out:
                print(f"rev={rev}\nhash={digest}", file=out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", nargs="?", choices=("update", "check", "propose"), default="update",
                        help="update locally (default), or check and propose in GitHub Actions")
    update(parser.parse_args().action)
