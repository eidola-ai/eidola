#!/usr/bin/env python3
"""Run extract-static-cli.py over small OCI exports built here."""

import gzip
import hashlib
import io
import json
from pathlib import Path
import struct
import subprocess
import sys
import tarfile
import tempfile
import unittest

SCRIPT = Path(__file__).with_name("extract-static-cli.py")
LAYER = "application/vnd.oci.image.layer.v1.tar+gzip"
MANIFEST = "application/vnd.oci.image.manifest.v1+json"
AMD64, ARM64 = 62, 183
PT_LOAD, PT_DYNAMIC, PT_INTERP = 1, 2, 3
DT_NEEDED = 1


def elf(machine=AMD64, segment=PT_LOAD, kind=2, bits=2):
    """A header, one program header, and one dynamic entry it can cover."""
    ident = b"\x7fELF" + bytes([bits, 1, 1]) + bytes(9)
    header = ident + struct.pack("<HHIQQQIHHHHHH", kind, machine, 1, 0, 64, 0, 0, 64, 56, 1, 0, 0, 0)
    program = struct.pack("<IIQQQQQQ", segment, 0, 120, 0, 0, 16, 16, 0)
    return header + program + struct.pack("<qQ", DT_NEEDED, 0)


def tar(files):
    out = io.BytesIO()
    with tarfile.open(fileobj=out, mode="w:") as archive:
        for name, data in files:
            member = tarfile.TarInfo(name)
            member.size = len(data)
            archive.addfile(member, io.BytesIO(data))
    return out.getvalue()


def digest(data):
    return "sha256:" + hashlib.sha256(data).hexdigest()


def export(layers, corrupt=False, copies=1):
    """An OCI layout holding `layers`, and its manifest's digest."""
    blobs = [gzip.compress(tar(files), mtime=0) for files in layers]
    manifest = json.dumps({"layers": [{"mediaType": LAYER, "digest": digest(b)} for b in blobs]}).encode()
    index = {"manifests": [{"mediaType": MANIFEST, "digest": digest(manifest)}] * copies}
    files = [("index.json", json.dumps(index).encode()), ("blobs/sha256/" + digest(manifest)[7:], manifest)]
    for blob in blobs:
        files.append(("blobs/sha256/" + digest(blob)[7:], blob + b"\0" if corrupt else blob))
    return tar(files), digest(manifest)


class ExtractTests(unittest.TestCase):
    def extract(self, layers, arch="amd64", want=None, **kwargs):
        layout, recorded = export(layers, **kwargs)
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            (tmp / "image.tar").write_bytes(layout)
            result = subprocess.run(
                [sys.executable, "-I", str(SCRIPT), str(tmp / "image.tar"), want or recorded, str(tmp / "out"), arch],
                capture_output=True, text=True,
            )
            out = tmp / "out"
            self.assertEqual(out.exists(), result.returncode == 0, result.stderr)
            return out.read_bytes() if out.exists() else result.stderr

    def test_writes_the_binary_the_image_carries(self):
        for arch, machine in (("amd64", AMD64), ("arm64", ARM64)):
            binary = elf(machine)
            self.assertEqual(self.extract([[("etc/passwd", b"")], [("./eidola", binary)]], arch), binary)

    def test_refuses_another_image_or_a_blob_that_is_not_its_digest(self):
        layers = [[("eidola", elf())]]
        self.assertIn("the build recorded", self.extract(layers, want="sha256:" + "0" * 64))
        self.assertIn("hashes to", self.extract(layers, corrupt=True))
        self.assertIn("holds 2 manifests", self.extract(layers, copies=2))

    def test_requires_exactly_one_binary(self):
        self.assertIn("0 times", self.extract([[("other", b"")]]))
        self.assertIn("2 times", self.extract([[("eidola", elf())], [("/eidola", elf())]]))
        self.assertIn("2 times", self.extract([[("eidola", elf())], [(".wh.eidola", b"")]]))

    def test_refuses_a_binary_that_is_not_a_static_executable_for_the_arch(self):
        for binary, message in (
            (b"#!/bin/sh\n", "not an ELF"),
            (elf(bits=1), "not a 64-bit"),
            (elf(ARM64), "for ELF machine"),
            (elf(kind=1), "not an executable"),
            (elf(segment=PT_INTERP), "program interpreter"),
            (elf(segment=PT_DYNAMIC), "shared library"),
        ):
            with self.subTest(message=message):
                self.assertIn(message, self.extract([[("eidola", binary)]]))


if __name__ == "__main__":
    unittest.main()
