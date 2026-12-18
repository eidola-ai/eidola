#!/usr/bin/env python3
"""Prepare the exact release-notes.txt asset and the start of the GitHub body.

Run from the checked-out tag's repository root with TAG and an output
directory. Display the notes literally in Markdown, even for a message
containing links, HTML or code fences.
"""

import subprocess
import sys
from pathlib import Path

LIMIT = 8192
DISALLOWED = {
    0x061C, 0x200E, 0x200F,       # Arabic, left-to-right and right-to-left marks
    *range(0x2028, 0x202F),       # line/paragraph separators and bidi formatting
    *range(0x2066, 0x206A),       # bidi isolates
    0xFEFF,                       # byte order mark
}


def validate(data):
    if not 1 <= len(data) <= LIMIT:
        raise ValueError(f"expected 1 to {LIMIT} bytes")
    text = data.decode("utf-8")
    if not text.strip():
        raise ValueError("expected non-blank text")
    for char in text:
        point = ord(char)
        if (point < 32 and char != "\n") or 0x7F <= point <= 0x9F or point in DISALLOWED:
            raise ValueError(f"invalid character U+{point:04X}, use plain text with LF newlines")


def prepare(tag, output):
    # Validate the tag and base version before using either in a file path.
    guard = Path(__file__).resolve().with_name("check-tag-version.sh")
    subprocess.run([guard, tag, Path.cwd()], check=True)
    version = tag[1:].partition("-")[0]
    source = Path("releases/notes") / f"{version}.txt"
    if any(path.is_symlink() for path in (source, source.parent, source.parent.parent)):
        sys.exit(f"{source}: release notes must not use symlinks")
    try:
        with source.open("rb") as notes:
            data = notes.read(LIMIT + 1)
    except FileNotFoundError:
        data = f"Eidola {tag}".encode("utf-8")
    try:
        validate(data)
    except ValueError as error:
        sys.exit(f"{source}: {error}")

    (output / "release-notes.txt").write_bytes(data)
    # A Markdown indented code block cannot be closed by a fence in the text.
    # Leave a blank line before the workflow appends its enclave measurements.
    body = b"".join(b"    " + line + b"\n" for line in data.splitlines()) + b"\n"
    (output / "release-notes.md").write_bytes(body)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit("usage: prepare-release-notes.py TAG OUTPUT_DIRECTORY")
    prepare(sys.argv[1], Path(sys.argv[2]))
