"""The released checkpoint's recorded bytes: every file is checked against
`upstream-sha256.json` before anything reads it.

The list holds, for the pinned revision of `Qwen/Qwen4-35B-A3B-FP8`, the size
of every published file and its SHA-256 (a weight shard's is its Git LFS
object id from the repository's tree listing; a small file's was computed from
bytes whose Git blob id, also recorded, equals the listing's) or, for the few
small files never fetched here before, its Git blob id alone.

A truncation is a set of whole upstream files: `prefix` is every shard holding
a tensor of checkpoint layers 0-3, the drafter, the embedding, the head or the
final mixer (read from the hash-checked shard index); `full` is every shard.
A size that matches says nothing about the bytes.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
LIST = json.loads((HERE / "upstream-sha256.json").read_text())
REPO, REVISION = LIST["repository"], LIST["revision"]
assert (REPO, REVISION) == ("Qwen/Qwen4-35B-A3B-FP8", "4d35041fcd017a5608bd83bb65388757919d029c")

INDEX = "model.safetensors.index.json"
# The small files every run reads beside the weights (the tokenizer is the
# checkpoint's own code, loaded only after its bytes are checked).
SMALL = [
    "config.json", "generation_config.json", "LICENSE", INDEX,
    "tokenizer_config.json", "tokenization_qwen4.py", "encoding_qwen4.py", "tiktoken.model",
]  # fmt: skip
PREFIX_LAYERS = 4


class Mismatch(Exception):
    """A file's bytes are not the recorded ones."""


def record(name: str) -> dict:
    if name not in LIST["files"]:
        raise Mismatch(f"{name}: not a recorded upstream file")
    return LIST["files"][name]


def digest_of(path: Path, rec: dict) -> str:
    if "sha256" in rec:
        h = hashlib.sha256()
    else:
        h = hashlib.sha1()
        h.update(b"blob %d\0" % path.stat().st_size)
    with open(path, "rb") as f:
        while chunk := f.read(1 << 24):
            h.update(chunk)
    return h.hexdigest()


def check_file(path: Path, name: str | None = None) -> None:
    rec = record(name or path.name)
    if path.stat().st_size != rec["size"]:
        raise Mismatch(f"{path.name}: {path.stat().st_size} bytes, recorded {rec['size']}")
    want = rec.get("sha256", rec.get("git_sha1"))
    got = digest_of(path, rec)
    if got != want:
        raise Mismatch(f"{path.name}: digest {got}, recorded {want}")


def shards(directory: Path, truncation: str) -> list[str]:
    """The weight files of `truncation`, from the (checked) shard index."""
    check_file(directory / INDEX)
    weight_map = json.loads((directory / INDEX).read_text())["weight_map"]
    if truncation == "full":
        return sorted(set(weight_map.values()))
    assert truncation == "prefix", truncation

    def wanted(name: str) -> bool:
        if name.startswith("mtp.") or name == "lm_head.weight":
            return True
        if name.startswith("model.language_model.layers."):
            return int(name.split(".")[3]) < PREFIX_LAYERS
        return name.startswith("model.language_model.")

    return sorted({f for n, f in weight_map.items() if wanted(n)})


def files_of(directory: Path, truncation: str) -> list[str]:
    return SMALL + shards(directory, truncation)


def check_dir(directory: Path, truncation: str) -> list[str]:
    """Check every file `truncation` needs and every safetensors file present."""
    names = sorted(set(files_of(directory, truncation)) | {p.name for p in directory.glob("*.safetensors")})
    for name in names:
        path = directory / name
        if not path.exists():
            raise Mismatch(f"{name}: missing from {directory}")
        check_file(path)
    return names
