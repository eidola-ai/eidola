"""Offline tests for the local updater and scheduled llama.cpp PR."""

import base64
import importlib.util
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

spec = importlib.util.spec_from_file_location("llama", Path(__file__).with_name("update-llama-cpp.py"))
llama = importlib.util.module_from_spec(spec)
spec.loader.exec_module(llama)

TAG = "v1.2.3"
REV = "a" * 40
HASH = "sha256-" + "A" * 43 + "="
RELEASE = {"tag_name": TAG, "prerelease": False, "draft": False,
           "assets": [{"name": "nightly-tag.txt", "id": 42}]}
COMMIT = json.dumps({"object": {"type": "commit", "sha": REV}})


class Releases(unittest.TestCase):
    def test_stable_version_and_build_must_both_advance(self):
        old = dict(tag="v1.9.0", build="10000", rev="b" * 40)
        self.assertTrue(llama.newer(old, "v1.10.0", "10001", REV))
        self.assertFalse(llama.newer(old, "v1.8.1", "10001", REV))
        self.assertFalse(llama.newer(old, "v1.10.0", "9999", REV))
        self.assertFalse(llama.newer(old, "b10001", "10001", REV))
        with self.assertRaises(ValueError):
            llama.newer(old, "v1.9.0", "10001", REV)

    @patch.object(llama.github, "api")
    def test_annotated_release_and_matching_build(self, gh):
        obj = json.dumps({"object": {"type": "tag", "sha": "b" * 40}})
        gh.side_effect = [json.dumps(RELEASE), obj, COMMIT, "b10000", COMMIT]
        self.assertEqual(llama.latest(), (TAG, "10000", REV))
        self.assertTrue(gh.call_args.args[0].endswith("/git/ref/tags/b10000"))
        gh.side_effect = [json.dumps(dict(RELEASE, tag_name="b9999")), COMMIT]
        self.assertEqual(llama.latest(), ("b9999", "9999", REV))

    @patch.object(llama.github, "api")
    def test_reject_bad_releases(self, gh):
        for change in (dict(prerelease=True), dict(draft=True), dict(tag_name="v1.2.3-rc1"),
                       dict(tag_name="b1\nfoo=bar"), dict(assets=[])):
            with self.subTest(change=change), self.assertRaises(ValueError):
                gh.side_effect = [json.dumps(RELEASE | change), COMMIT]
                llama.latest()
        for build, commit in [("not a build", COMMIT), ("b10000", COMMIT.replace(REV, "c" * 40)),
                              ("b10000", COMMIT.replace(REV, "abcd"))]:
            with self.subTest(build=build), self.assertRaises(ValueError):
                gh.side_effect = [json.dumps(RELEASE), COMMIT, build, commit]
                llama.latest()


class Updates(unittest.TestCase):
    def setUp(self):
        temp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.flake = temp / "flake.nix"
        self.output = temp / "output"
        text = llama.FLAKE.read_text()
        pin, = llama.PIN.finditer(text)
        old = llama.pin_block("b9999", "9999", "b" * 40, "sha256-" + "B" * 42 + "A=")
        self.original = text[:pin.start()] + old + text[pin.end():]
        self.flake.write_text(self.original)
        self.enterContext(patch.object(llama, "FLAKE", self.flake))
        self.latest = self.enterContext(patch.object(llama, "latest", return_value=(TAG, "10000", REV)))
        self.prefetch = self.enterContext(patch.object(llama, "prefetch", return_value=HASH))
        self.gh = self.enterContext(patch.object(llama.github, "api", return_value=""))
        self.enterContext(patch.dict(os.environ, GITHUB_OUTPUT=str(self.output), GITHUB_REPOSITORY="org/repo",
                                     GITHUB_RUN_ID="123", GITHUB_RUN_ATTEMPT="1", REV=REV, HASH=HASH))

    def test_updates_exactly_one_pin_and_then_skips(self):
        llama.update("check")
        text = self.flake.read_text()
        self.assertEqual(llama.PIN.sub("", text), llama.PIN.sub("", self.original))
        self.assertEqual(llama.PIN.search(text).groupdict(), dict(tag=TAG, build="10000", rev=REV, hash=HASH))
        self.assertEqual(self.output.read_text(), f"rev={REV}\nhash={HASH}\n")
        llama.update("update")
        self.latest.return_value = ("b9998", "9998", "c" * 40)
        llama.update("update")
        self.prefetch.assert_called_once_with(REV)
        self.assertEqual(self.flake.read_text(), text)

    def test_fail_before_editing_an_unexpected_pin_or_hash(self):
        for text in ("", self.original * 2):
            self.flake.write_text(text)
            with self.assertRaises(ValueError):
                llama.update("update")
            self.assertEqual(self.flake.read_text(), text)
        self.flake.write_text(self.original)
        self.prefetch.return_value = "invalid"
        with self.assertRaises(ValueError):
            llama.update("update")
        self.assertEqual(self.flake.read_text(), self.original)

    def test_open_pr_or_changed_release_does_not_publish(self):
        self.gh.return_value = f"automation/llama-cpp-{TAG}-123-1"
        llama.update("check")
        self.prefetch.assert_not_called()
        self.assertFalse(self.output.exists())
        self.gh.return_value = ""
        self.latest.return_value = (TAG, "10000", "c" * 40)
        with self.assertRaises(ValueError):
            llama.update("propose")
        self.assertTrue(all("payload" not in call.kwargs for call in self.gh.call_args_list))

    @patch.object(llama.subprocess, "check_output", return_value="base")
    def test_signed_pr_only_changes_flake(self, git):
        signed = {"commit": {"signature": {"isValid": True}}}
        self.gh.side_effect = ["", "", json.dumps({"data": {"createCommitOnBranch": signed}}),
                               '{"html_url":"test PR"}']
        llama.update("propose")
        self.prefetch.assert_not_called()
        mutation = self.gh.call_args_list[-2].kwargs["payload"]["variables"]["input"]
        self.assertEqual(mutation["expectedHeadOid"], "base")
        file, = mutation["fileChanges"]["additions"]
        self.assertEqual(file["path"], "flake.nix")
        llama.update("update")
        self.assertEqual(base64.b64decode(file["contents"]), self.flake.read_bytes())
        self.assertEqual(self.gh.call_args.kwargs["payload"]["base"], "next")

    @patch.object(llama.subprocess, "check_output", return_value="base")
    def test_unsigned_commit_stops_before_opening_pr(self, git):
        unsigned = {"commit": {"signature": {"isValid": False}}}
        self.gh.side_effect = ["", "", json.dumps({"data": {"createCommitOnBranch": unsigned}})]
        with self.assertRaisesRegex(ValueError, "did not sign"):
            llama.update("propose")
        self.assertEqual(self.gh.call_args.args[0], "graphql")


if __name__ == "__main__":
    unittest.main()
