#!/usr/bin/env python3
"""Hold every Containerfile to the build-input mirror's templates, and to
what image builders other than BuildKit need.

An `ADD` that fetches a URL must pin it and must be routable through the
mirror (docs/contributing/build-input-mirror.md):

    ARG FETCH=""
    ADD --checksum=sha256:<64 hex> ${FETCH}https://host/path /dest

that is, a `--checksum=sha256:` flag, every URL source written as
`${FETCH}http(s)://…`, and `ARG FETCH` declared in the same stage (a global
`ARG` does not reach a stage unless redeclared there). Unset, `FETCH` is empty
and the build fetches upstream as written; CI sets it to the proxy's `/http/`
prefix.

Crates are fetched by `cargo-fetch` (oci/cargo-fetch.sh), never `cargo fetch`
itself, in a stage that declares `ARG CRATES`:

    ARG CRATES=""
    COPY --chmod=0755 oci/cargo-fetch.sh /usr/local/bin/cargo-fetch
    RUN cargo-fetch --locked --target ${TARGET}

Unset, `CRATES` is empty and `cargo-fetch` is `cargo fetch`; CI sets it to the
proxy's crates.io registry.

A base image is named with its registry (`FROM docker.io/stagex/…`,
`FROM docker.io/library/debian…`): Buildah does not assume Docker Hub.

StageX's pallets set a login shell, whose profile configures the toolchain. A
stage built from one, directly or through other stages, restates it before its
first `RUN`, because Buildah's OCI format does not carry `SHELL` from one stage
to the next:

    FROM docker.io/stagex/pallet-rust:… AS base
    SHELL ["/bin/sh", "-l", "-c"]

    scripts/check-containerfile-fetch.py [ROOT]   (default: the repository root)
    scripts/check-containerfile-fetch.py --pins [ROOT]
    scripts/check-containerfile-fetch.py --self-test

`--pins` prints each fetched URL with the SHA-256 its `--checksum` pins it to,
one `<sha256> <url>` per line: the pins file the proxy holds Containerfile
fetches to (its `--pins`), since BuildKit sends the proxy only the URL.

Python 3 standard library only; no network, no Docker.
"""

import re
import sys
import tempfile
from pathlib import Path

CHECKSUM = re.compile(r"^--checksum=sha256:[0-9a-f]{64}$")
URL_SOURCE = re.compile(r"^\$\{FETCH\}https?://\S+$")
HEREDOC = re.compile(r"<<(-?)[\"']?([A-Za-z_][A-Za-z0-9_]*)[\"']?")
CARGO_FETCH = re.compile(r"(^|[^\w-])cargo\s+fetch\b")
LOGIN_SHELL = '["/bin/sh", "-l", "-c"]'
PALLET = re.compile(r"(^|/)stagex/pallet-")
HELPER = re.compile(r"(^|[^\w-])cargo-fetch\b")


def instructions(text):
    """(line number, instruction, heredoc bodies) triples, continuation lines
    joined and comments skipped."""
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
        bodies = []
        for strip_tabs, word in HEREDOC.findall(line):
            body = []
            while i < len(lines):
                text_line = lines[i].lstrip("\t") if strip_tabs else lines[i]
                i += 1
                if text_line == word:
                    break
                body.append(text_line)
            bodies.append("\n".join(body))
        yield start + 1, line.strip(), "\n".join(bodies)


def check_file(path, display):
    errors = []
    fetch_declared = False
    crates_declared = False
    stages = {}  # name -> whether the stage descends from a StageX pallet
    pallet = shell_set = False
    for number, instruction, body in instructions(path.read_text()):
        keyword, _, rest = instruction.partition(" ")
        keyword = keyword.upper()
        if keyword == "FROM":
            fetch_declared = False
            crates_declared = False
            shell_set = False
            words = [w for w in rest.split() if not w.startswith("--")]
            image = words[0]
            if image.lower() in stages:
                pallet = stages[image.lower()]
            else:
                pallet = bool(PALLET.search(image))
                registry, slash, _ = image.partition("/")
                if image != "scratch" and not (slash and ("." in registry or ":" in registry)):
                    errors.append(f"{display}:{number}: base image {image} does not name its registry (docker.io/…)")
            if len(words) == 3:
                stages[words[2].lower()] = pallet
        elif keyword == "SHELL":
            shell_set = rest.strip() == LOGIN_SHELL
        elif keyword == "ARG" and re.match(r"^FETCH(=|$)", rest.strip()):
            fetch_declared = True
        elif keyword == "ARG" and re.match(r"^CRATES(=|$)", rest.strip()):
            crates_declared = True
        elif keyword == "RUN":
            commands = "\n".join(
                line for line in (rest + "\n" + body).splitlines() if not line.lstrip().startswith("#")
            )
            where = f"{display}:{number}"
            if pallet and not shell_set:
                errors.append(f"{where}: RUN in a StageX pallet stage without `SHELL {LOGIN_SHELL}`")
            if CARGO_FETCH.search(commands):
                errors.append(f"{where}: `cargo fetch`; fetch crates with `cargo-fetch` (oci/cargo-fetch.sh)")
            if HELPER.search(commands) and not crates_declared:
                errors.append(f"{where}: `cargo-fetch` in a stage that does not declare `ARG CRATES`")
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


def containerfiles(root):
    return sorted(root.glob("oci/*/Containerfile")) + sorted(root.glob("scripts/*/Dockerfile"))


def check(root):
    files = containerfiles(root)
    if not files:
        return [f"no Containerfiles under {root}"]
    errors = []
    for path in files:
        errors += check_file(path, path.relative_to(root))
    return errors


def pins(root):
    """Sorted, distinct `(sha256, url)` pairs: every URL a Containerfile
    fetches, with the SHA-256 of its `ADD`'s `--checksum`. Run after `check`,
    which holds every such `ADD` to the template."""
    found = set()
    for path in containerfiles(root):
        for _, instruction, _ in instructions(path.read_text()):
            keyword, _, rest = instruction.partition(" ")
            if keyword.upper() != "ADD" or "://" not in rest or rest.lstrip().startswith("["):
                continue
            words = rest.split()
            checksums = [w.split(":", 1)[1] for w in words if CHECKSUM.match(w)]
            for source in words:
                if checksums and URL_SOURCE.match(source):
                    found.add((checksums[0], source.removeprefix("${FETCH}")))
    return sorted(found)


GOOD = """FROM docker.io/stagex/pallet-rust:1 AS base
FROM --platform=linux/amd64 base AS fetch
SHELL ["/bin/sh", "-l", "-c"]
COPY a b
ARG FETCH=""
ADD --checksum=sha256:{h} \\
    ${{FETCH}}https://example.org/a.tar.gz /build/
RUN <<-'EOF'
	ADD https://not-an-instruction.example
EOF
ARG CRATES=""
COPY --chmod=0755 oci/cargo-fetch.sh /usr/local/bin/cargo-fetch
RUN cargo-fetch --locked --target x
RUN <<-'EOF'
	# not `cargo fetch` itself
	RUSTC_BOOTSTRAP=1 cargo-fetch -Zbuild-std=std
EOF
"""

BAD = {
    "no checksum": "FROM r.io/x\nARG FETCH=\"\"\nADD ${{FETCH}}https://example.org/a /a\n",
    "no prefix": "FROM r.io/x\nARG FETCH=\"\"\nADD --checksum=sha256:{h} https://example.org/a /a\n",
    "no ARG in stage": "ARG FETCH=\"\"\nFROM r.io/x\nADD --checksum=sha256:{h} ${{FETCH}}https://example.org/a /a\n",
    "ARG in another stage": "FROM r.io/x AS one\nARG FETCH=\"\"\nFROM r.io/x AS two\nADD --checksum=sha256:{h} \\\n  ${{FETCH}}https://example.org/a /a\n",
    "JSON form": "FROM r.io/x\nARG FETCH=\"\"\nADD [\"https://example.org/a\", \"/a\"]\n",
    "short checksum": "FROM r.io/x\nARG FETCH=\"\"\nADD --checksum=sha256:abc ${{FETCH}}https://example.org/a /a\n",
    "cargo fetch": "FROM r.io/x\nARG CRATES=\"\"\nRUN cargo fetch --locked\n",
    "cargo fetch in a heredoc": "FROM r.io/x\nARG CRATES=\"\"\nRUN <<-'EOF'\n\tset -eux\n\tRUSTC_BOOTSTRAP=1 cargo fetch -Zbuild-std\nEOF\n",
    "cargo fetch after &&": "FROM r.io/x\nRUN cd y && cargo  fetch\n",
    "cargo-fetch without ARG CRATES": "FROM r.io/x\nRUN cargo-fetch --locked\n",
    "ARG CRATES in another stage": "FROM r.io/x AS one\nARG CRATES=\"\"\nFROM one AS two\nRUN cargo-fetch --locked\n",
    "Docker Hub short name": "FROM stagex/core-make:1\n",
    "Docker Hub official short name": "FROM --platform=linux/amd64 debian:trixie AS x\n",
    "pallet without SHELL": "FROM docker.io/stagex/pallet-rust:1\nRUN true\n",
    "SHELL only in the parent stage": 'FROM docker.io/stagex/pallet-rust:1 AS a\nSHELL ["/bin/sh", "-l", "-c"]\nRUN true\nFROM a AS b\nRUN true\n',
    "SHELL after RUN": 'FROM docker.io/stagex/pallet-rust:1\nRUN true\nSHELL ["/bin/sh", "-l", "-c"]\n',
    "another SHELL": 'FROM docker.io/stagex/pallet-rust:1\nSHELL ["/bin/sh", "-c"]\nRUN true\n',
}


def self_test():
    h = "0" * 64
    failures = 0
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "oci" / "x" / "Containerfile"
        path.parent.mkdir(parents=True)
        path.write_text(GOOD.format(h=h) + GOOD.format(h=h))
        want = [(h, "https://example.org/a.tar.gz")]
        if pins(Path(tmp)) != want:
            failures += 1
            print(f"FAIL: pins: expected {want}, got {pins(Path(tmp))}", file=sys.stderr)
        else:
            print("ok: pins")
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
    args = argv[1:]
    print_pins = args[:1] == ["--pins"]
    if print_pins:
        args = args[1:]
    root = Path(args[0]) if args else Path(__file__).resolve().parent.parent
    errors = check(root)
    for error in errors:
        print(f"error: {error}", file=sys.stderr)
    if errors:
        return 1
    if print_pins:
        for sha256, url in pins(root):
            print(f"{sha256} {url}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
