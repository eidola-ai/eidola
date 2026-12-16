#!/usr/bin/env python3
"""Print the release version: `[workspace.package] version` in Cargo.toml.

That line is the only place a release's version is written. The clients
report it (`CARGO_PKG_VERSION`), the release tag must name it
(`scripts/check-tag-version.sh`), and every build that writes a version into
a bundle or package outside Cargo reads it from here: the macOS apps'
Info.plists, the Android shell's manifest and the iOS shell's project.
Those files carry `0.0.0`, which is never a release.

    scripts/workspace-version.py [--android-version-code] [CARGO_TOML]

CARGO_TOML defaults to this repository's. With --android-version-code it
prints the Android `versionCode` instead, MMMmmmppbb: MAJOR * 10000000 +
MINOR * 10000 + PATCH * 100 + BUILD. It rises with every release, as
Android requires of an update. BUILD is 00: the two digits are kept for a
second upload of one version to a store, which needs a higher code for the
same version, so that adding them later renumbers nothing. Play's ceiling,
2100000000, bounds MAJOR at 210; MINOR is at most 999 and PATCH at most 99.

Only a final version (MAJOR.MINOR.PATCH) is accepted: Apple's bundle version
strings and Android's version code have no place for anything else, and a
release is never tagged on a pre-release workspace version.

Stdlib only, Python 3.9 and later (macOS's own python3).
"""

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def workspace_version(manifest: Path) -> str:
    in_table = False
    for line in manifest.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line.startswith("["):
            in_table = line == "[workspace.package]"
            continue
        m = re.fullmatch(r'version\s*=\s*"([^"]*)"\s*(#.*)?', line) if in_table else None
        if m:
            return m.group(1)
    sys.exit(f"error: {manifest} declares no [workspace.package] version")


def main() -> None:
    args = sys.argv[1:]
    code = "--android-version-code" in args
    rest = [a for a in args if a != "--android-version-code"]
    if len(rest) > 1 or any(a.startswith("-") for a in rest):
        sys.exit(f"usage: {sys.argv[0]} [--android-version-code] [CARGO_TOML]")
    manifest = Path(rest[0]) if rest else ROOT / "Cargo.toml"

    version = workspace_version(manifest)
    m = re.fullmatch(r"(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)", version)
    if not m:
        sys.exit(f"error: the workspace version {version!r} is not MAJOR.MINOR.PATCH")
    if not code:
        print(version)
        return
    major, minor, patch = (int(g) for g in m.groups())
    build = 0
    code = major * 10_000_000 + minor * 10_000 + patch * 100 + build
    if minor > 999 or patch > 99 or not 0 < code <= 2_100_000_000:
        sys.exit(
            f"error: {version} has no Android version code "
            "(MMMmmmppbb: MAJOR at most 210, MINOR at most 999, PATCH at most 99)"
        )
    print(code)


if __name__ == "__main__":
    main()
