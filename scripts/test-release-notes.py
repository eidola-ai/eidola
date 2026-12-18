#!/usr/bin/env python3
"""Exercise the tag workflow's notes preparation in a disposable checkout."""

import runpy
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

PREPARE = Path(__file__).resolve().with_name("prepare-release-notes.py")


class ReleaseNotes(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        (self.root / "Cargo.toml").write_text('[workspace.package]\nversion = "1.2.3"\n')
        self.notes = self.root / "releases/notes/1.2.3.txt"
        self.notes.parent.mkdir(parents=True)

    def prepare(self, tag="v1.2.3", *, valid=True):
        result = subprocess.run(
            [sys.executable, "-I", PREPARE, tag, self.root], cwd=self.root, capture_output=True
        )
        self.assertEqual(result.returncode == 0, valid, result.stderr)
        asset = self.root / "release-notes.txt"
        self.assertEqual(asset.exists(), valid)
        if valid:
            return asset.read_bytes()

    def test_committed_notes_before_tagging(self):
        module = runpy.run_path(str(PREPARE))
        directory = PREPARE.parents[1] / "releases/notes"
        self.assertFalse(directory.parent.is_symlink() or directory.is_symlink())
        for path in directory.glob("*.txt"):
            with self.subTest(path=path.name):
                self.assertRegex(path.name, r"^[0-9]+\.[0-9]+\.[0-9]+\.txt$")
                self.assertFalse(path.is_symlink())
                with path.open("rb") as notes:
                    module["validate"](notes.read(module["LIMIT"] + 1))

    def test_fallback_uses_the_full_tag(self):
        self.notes.parent.rmdir()
        self.assertEqual(self.prepare("v1.2.3-rc.2"), b"Eidola v1.2.3-rc.2")

    def test_release_candidate_and_final_use_exact_bytes(self):
        data = "• Updated model\n\n```\n![image](example)".encode()
        self.notes.write_bytes(data)
        for tag in ["v1.2.3-rc.2", "v1.2.3"]:
            self.assertEqual(self.prepare(tag), data)
            self.assertEqual(
                (self.root / "release-notes.md").read_bytes(),
                "    • Updated model\n    \n    ```\n    ![image](example)\n\n".encode(),
            )

    def test_byte_limit_and_final_newline(self):
        data = ("é" * 4095 + "x\n").encode()
        self.notes.write_bytes(data)
        self.assertEqual(self.prepare(), data)

    def test_refuse_invalid_file_instead_of_falling_back(self):
        for data in [
            b"", b"  \n", b"\xff", b"x\t", b"x\r\n", b"x\x00", b"x\x7f",
            "x\u0085".encode(), "x\u2028".encode(), "\ufeffx".encode(),
            "x\u061c".encode(), "x\u200e".encode(), "x\u202e".encode(),
            "x\u2066".encode(), ("é" * 4096 + "x").encode(),
        ]:
            with self.subTest(data=data[:10]):
                self.notes.write_bytes(data)
                self.prepare(valid=False)

    def test_refuse_symlinks_and_wrong_tags(self):
        self.prepare("v1.2.4", valid=False)
        self.notes.symlink_to(self.root / "Cargo.toml")
        self.prepare(valid=False)


if __name__ == "__main__":
    unittest.main()
