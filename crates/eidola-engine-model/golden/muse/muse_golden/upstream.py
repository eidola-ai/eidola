"""The released checkpoints' recorded bytes: every file is checked against
`upstream-sha256.json` before anything reads it.

The list holds, for the pinned revision of each repository, every published
file's size, its SHA-256 (a weight shard's is its Git LFS object id from the
repository's listing; a small file's was computed from bytes whose Git blob
id, also recorded, equals the listing's). `nvfp4` is the model, `drafter` its
NVFP4 drafter, `bf16` the BF16 release. A size that matches says nothing about
the bytes.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
LIST = json.loads((HERE / "upstream-sha256.json").read_text())


class Mismatch(Exception):
    """A file's bytes are not the recorded ones."""


def record(key: str, name: str) -> dict:
    if name not in LIST[key]["files"]:
        raise Mismatch(f"{name}: not a recorded file of {LIST[key]['repository']}")
    return LIST[key]["files"][name]


def check_file(key: str, path: Path) -> None:
    rec = record(key, path.name)
    if path.stat().st_size != rec["size"]:
        raise Mismatch(f"{path.name}: {path.stat().st_size} bytes, recorded {rec['size']}")
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 24):
            h.update(chunk)
    if h.hexdigest() != rec["sha256"]:
        raise Mismatch(f"{path.name}: digest {h.hexdigest()}, recorded {rec['sha256']}")


def check_dir(key: str, directory: Path) -> None:
    """Check every recorded file and that no other weight file is present."""
    names = set(LIST[key]["files"]) - {".gitattributes"}
    for name in sorted(names | {p.name for p in directory.glob("*.safetensors")}):
        if not (directory / name).exists():
            raise Mismatch(f"{name}: missing from {directory}")
        check_file(key, directory / name)
