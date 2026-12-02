#!/usr/bin/env python3
"""Print the release a tree follows, as artifact-manifest.json records it.

    python3 -I scripts/previous-release.py [REPO]

REPO (default: this repository) must have its history and tags fetched.
Prints the manifest's `previous_release` value as JSON: `null`, or
`{"git_commit": "<the tag's commit>", "version": "<MAJOR.MINOR.PATCH>"}`.

The release a tree follows is the highest final release below the tree's
version (`[workspace.package] version` in the root `Cargo.toml`) among the
release tags (`vMAJOR.MINOR.PATCH[-PRE]`, no build metadata) merged into
HEAD, by semantic-version precedence. History rules out a release cut on
another line; the version rules out tags that are not releases and picks
the right one of several tags on one commit. A pre-release is never a
previous release: no client installs one, so the chain runs from final
release to final release, though the tree itself may be a pre-release.

The value is `null` when no release precedes the tree, and when the one
that does is a `v0.0.x` release: those predate the first public release,
no installed client holds their trust root, and the chain starts at the
release after them.

This is the one implementation of the rule the scripts share
(`scripts/artifact-manifest.sh` records it, `scripts/check-signing-identity.sh`
holds the committed value to it); `release-tool` reads the recorded value.
Stdlib only; runs git; no network.
"""

import json
import re
import subprocess
import sys
import tomllib
from pathlib import Path

NUMBER = r"(?:0|[1-9][0-9]*)"
IDENT = r"(?:0|[1-9][0-9]*|[0-9]*[A-Za-z-][0-9A-Za-z-]*)"
VERSION = re.compile(
    r"(%s)\.(%s)\.(%s)(?:-(%s(?:\.%s)*))?" % (NUMBER, NUMBER, NUMBER, IDENT, IDENT)
)


def precedence(version):
    """Semantic-version sort key for VERSION, or None if it is not one."""
    m = VERSION.fullmatch(version)
    if not m:
        return None
    major, minor, patch, pre = m.groups()
    core = (int(major), int(minor), int(patch))
    if pre is None:
        # A release sorts above every pre-release of its version.
        return core + ((1,),)
    # Identifiers compare left to right, numeric ones as numbers and below
    # alphanumeric ones, and a longer list wins when one is a prefix of the
    # other.
    ids = tuple((0, int(i), "") if i.isdigit() else (1, 0, i) for i in pre.split("."))
    return core + ((0,) + ids,)


def git(repo, *args):
    return subprocess.run(
        ["git", "-C", str(repo), *args], check=True, capture_output=True, text=True
    ).stdout


def previous_release(repo):
    # A shallow clone has neither the history nor, usually, the tags the
    # rule reads, and would answer null without a word.
    if git(repo, "rev-parse", "--is-shallow-repository").strip() != "false":
        sys.exit("error: %s is a shallow clone; fetch its full history and tags" % repo)
    with open(Path(repo) / "Cargo.toml", "rb") as handle:
        version = tomllib.load(handle)["workspace"]["package"]["version"]
    current = precedence(version)
    if current is None:
        sys.exit(
            "error: workspace version %r is not MAJOR.MINOR.PATCH[-PRE]" % version
        )

    finals = []
    for tag in git(repo, "tag", "--merged", "HEAD", "--list", "v*").split():
        candidate = tag[1:]
        key = precedence(candidate)
        if key is not None and "-" not in candidate and key < current:
            finals.append((key, candidate, tag))
    if not finals:
        return None
    _, previous, tag = max(finals)
    if previous.startswith("0.0."):
        return None
    commit = git(repo, "rev-parse", "--verify", "refs/tags/%s^{commit}" % tag).strip()
    return {"git_commit": commit, "version": previous}


def main():
    if len(sys.argv) > 2:
        sys.exit("usage: previous-release.py [REPO]")
    repo = sys.argv[1] if len(sys.argv) == 2 else Path(__file__).resolve().parent.parent
    print(json.dumps(previous_release(repo), sort_keys=True))


if __name__ == "__main__":
    main()
