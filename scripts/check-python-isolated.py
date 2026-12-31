#!/usr/bin/env python3
"""Hold the pipeline's Python to `python3 -I`.

Without `-I`, Python imports from the script's directory or the current one
before the standard library, and obeys `PYTHONPATH` and the other `PYTHON*`
variables: a stray `json.py` in a build directory would run. `-I` turns that off.
A script that needs a module beside it adds its own directory to `sys.path`.

This reads the tracked files under PIPELINE for the text of a call: `python3`,
then an option, a quote, a variable, a path to a `.py` file, or a continued line.
It cannot see an interpreter held in a variable, or a script started through
its `#!` line.

Python 3 standard library only.
"""

import re
import subprocess
import sys
from pathlib import Path

PIPELINE = (".github", "brand", "docker-bake.hcl", "flake.nix", "justfile", "mobile", "oci", "scripts")

# Device and simulator test harnesses: no build, check or release runs them.
ALLOWED = {
    "mobile/android/test-emulator.sh",
    "mobile/android/test-ui.sh",
    "mobile/ios/simulator.sh",
    "mobile/ios/test-sim.sh",
    "mobile/ios/test-space-ui.sh",
    "mobile/ios/test-ui.sh",
    "mobile/self-test.sh",
    "mobile/tools/account_stack.sh",
}

BARE = re.compile(r"""\bpython3?[ \t]+(?!-I\b)(?:-|["'$\\]|[\w./-]+\.py\b)|\bshell:[ \t]*python""")

SELF_TEST = {
    "python3 -I scripts/a.py": False,
    "python3 -I -c 'import json'": False,
    "# Bash and python3 (stdlib only).": False,
    "#!/usr/bin/env python3": False,
    "pkgs.python3 ]": False,
    "python3 scripts/a.py": True,
    'x="$(python3 "$HERE/a.py")"': True,
    "python3 ${./scripts/a.py} x": True,
    "json | python3 -c '": True,
    "python3 - <<'PY'": True,
    "python3 -m http.server": True,
    "python3 \\": True,
    "shell: python": True,
}


def main():
    wrong = [text for text, bare in SELF_TEST.items() if bool(BARE.search(text)) != bare]
    if wrong:
        sys.exit(f"error: this check misreads {wrong}")
    root = Path(__file__).resolve().parent.parent
    files = subprocess.check_output(["git", "ls-files", "-z", "--", *PIPELINE], cwd=root, text=True).split("\0")
    this = Path(__file__).resolve().relative_to(root).as_posix()
    found = 0
    for name in filter(None, files):
        path = root / name
        if name in ALLOWED or name == this or name.endswith(".md") or not path.is_file():
            continue
        for number, line in enumerate(path.read_text(errors="replace").splitlines(), 1):
            if BARE.search(line):
                print(f"error: {name}:{number}: run Python as `python3 -I`: {line.strip()[:100]}", file=sys.stderr)
                found += 1
    if found:
        return 1
    print("every Python call in the pipeline is isolated")


if __name__ == "__main__":
    sys.exit(main())
