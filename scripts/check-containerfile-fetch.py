#!/usr/bin/env python3
"""Hold every Containerfile `ADD` of a URL to the build-input mirror's template.

An `ADD` that fetches a URL must pin it and must be routable through the
mirror (docs/contributing/build-input-mirror.md):

    ARG FETCH=""
    ADD --checksum=sha256:<64 hex> ${FETCH}https://host/path /dest

that is, a `--checksum=sha256:` flag, every URL source written as
`${FETCH}http(s)://…`, and `ARG FETCH` declared in the same stage (a global
`ARG` does not reach a stage unless redeclared there). Unset, `FETCH` is empty
and the build fetches upstream as written; CI sets it to the proxy's `/http/`
prefix.

    scripts/check-containerfile-fetch.py [ROOT]   (default: the repository root)
    scripts/check-containerfile-fetch.py --self-test

Python 3 standard library only; no network, no Docker.
"""

import re
import sys
import tempfile
from pathlib import Path

CHECKSUM = re.compile(r"^--checksum=sha256:[0-9a-f]{64}$")
URL_SOURCE = re.compile(r"^\$\{FETCH\}https?://\S+$")
HEREDOC = re.compile(r"<<(-?)[\"']?([A-Za-z_][A-Za-z0-9_]*)[\"']?")


def instructions(text):
    """(line number, instruction) pairs, continuation lines joined and
    heredoc bodies and comments skipped."""
    lines = text.splitlines()
    i = 0
    while i < len(lines):
        start = i
        line = lines[i]
        i += 1
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        while line.rstrip().endswith("\\") and i < len(lines):
            line = line.rstrip()[:-1] + " " + lines[i]
            i += 1
        yield start + 1, line.strip()
        for strip_tabs, word in HEREDOC.findall(line):
            while i < len(lines):
                body = lines[i].lstrip("\t") if strip_tabs else lines[i]
                i += 1
                if body == word:
                    break


def check_file(path, display):
    errors = []
    fetch_declared = False
    for number, instruction in instructions(path.read_text()):
        keyword, _, rest = instruction.partition(" ")
        keyword = keyword.upper()
        if keyword == "FROM":
            fetch_declared = False
        elif keyword == "ARG" and re.match(r"^FETCH(=|$)", rest.strip()):
            fetch_declared = True
        elif keyword == "ADD" and "://" in rest:
            where = f"{display}:{number}"
            if rest.lstrip().startswith("["):
                errors.append(f"{where}: ADD of a URL in JSON form; write it as `ADD --checksum=… ${{FETCH}}https://… DEST`")
                continue
            words = rest.split()
            flags = [w for w in words if w.startswith("--")]
            sources = [w for w in words if not w.startswith("--")][:-1]
            if not any(CHECKSUM.match(f) for f in flags):
                errors.append(f"{where}: ADD of a URL without --checksum=sha256:<hex>")
            for source in sources:
                if "://" in source and not URL_SOURCE.match(source):
                    errors.append(f"{where}: URL source {source} is not written as ${{FETCH}}https://…")
            if not fetch_declared:
                errors.append(f"{where}: ADD of a URL in a stage that does not declare `ARG FETCH`")
    return errors


def check(root):
    files = sorted(root.glob("oci/*/Containerfile")) + sorted(root.glob("scripts/*/Dockerfile"))
    if not files:
        return [f"no Containerfiles under {root}"]
    errors = []
    for path in files:
        errors += check_file(path, path.relative_to(root))
    return errors


GOOD = """FROM base AS fetch
COPY a b
ARG FETCH=""
ADD --checksum=sha256:{h} \\
    ${{FETCH}}https://example.org/a.tar.gz /build/
RUN <<-'EOF'
	ADD https://not-an-instruction.example
EOF
"""

BAD = {
    "no checksum": "FROM x\nARG FETCH=\"\"\nADD ${{FETCH}}https://example.org/a /a\n",
    "no prefix": "FROM x\nARG FETCH=\"\"\nADD --checksum=sha256:{h} https://example.org/a /a\n",
    "no ARG in stage": "ARG FETCH=\"\"\nFROM x\nADD --checksum=sha256:{h} ${{FETCH}}https://example.org/a /a\n",
    "ARG in another stage": "FROM x AS one\nARG FETCH=\"\"\nFROM x AS two\nADD --checksum=sha256:{h} \\\n  ${{FETCH}}https://example.org/a /a\n",
    "JSON form": "FROM x\nARG FETCH=\"\"\nADD [\"https://example.org/a\", \"/a\"]\n",
    "short checksum": "FROM x\nARG FETCH=\"\"\nADD --checksum=sha256:abc ${{FETCH}}https://example.org/a /a\n",
}


def self_test():
    h = "0" * 64
    failures = 0
    cases = [("the template", GOOD, True)] + [(name, text, False) for name, text in BAD.items()]
    for name, text, want_pass in cases:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "oci" / "x" / "Containerfile"
            path.parent.mkdir(parents=True)
            path.write_text(text.format(h=h))
            errors = check(Path(tmp))
        if (not errors) != want_pass:
            failures += 1
            print(f"FAIL: {name}: expected {'pass' if want_pass else 'fail'}, got {errors or 'pass'}", file=sys.stderr)
        else:
            print(f"ok: {name} ({'pass' if want_pass else 'fail'})")
    return 1 if failures else 0


def main(argv):
    if argv[1:] == ["--self-test"]:
        return self_test()
    root = Path(argv[1]) if len(argv) > 1 else Path(__file__).resolve().parent.parent
    errors = check(root)
    for error in errors:
        print(f"error: {error}", file=sys.stderr)
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
