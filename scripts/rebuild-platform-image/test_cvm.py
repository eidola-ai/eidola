"""Offline checks for the scheduled update. No Docker, network or credentials."""

import base64
import contextlib
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import automation
import cvm

TAG = "v0.15.10"
OLD = "v0.15.9"
COMMIT = "a" * 40
REPO = "example/eidola"


class Releases(unittest.TestCase):
    def test_source_pin_matches_deployments_and_rebuild_record(self):
        tag, commit = cvm.PIN.read_text().split()
        cvm.version(tag)
        self.assertRegex(commit, "^[a-f0-9]{40}$")
        doc = cvm.DOC.read_text()
        row = next(line for line in doc.splitlines() if line.startswith(f"| {tag} |"))
        self.assertIn(commit, doc)
        for config in [cvm.GATEWAY, *Path("deploy/engine").glob("*/*/tinfoil-config.yml")]:
            text = config.read_text()
            variant = "+gpu" if f"cvm-version: {tag[1:]}+gpu@" in text else ""
            digest = cvm.sha256(cvm.RELEASES / tag / cvm.manifest(tag, variant))
            self.assertIn(f"cvm-version: {tag[1:]}{variant}@sha256:{digest}", text)
            self.assertIn(digest, row)

    def test_stable_order_and_no_downgrade(self):
        tags = [OLD, "platform-v8.0.0", "v0.15.11-rc.1", TAG, "v1.0.0+gpu", "v1.2.3/x"]
        self.assertEqual(automation.newest(tags, OLD), TAG)
        self.assertIsNone(automation.newest(tags, TAG))
        self.assertIsNone(automation.newest(tags, "v2.0.0"))
        with self.assertRaises(ValueError):
            automation.newest(["v02.1.0", "platform-v1.0.0", "v0.9.8-rc.1"], TAG)

    @patch.object(automation.github, "api")
    def test_skip_open_pr_or_issue(self, gh):
        gh.return_value = f"automation/cvm-{TAG}-100-1"
        self.assertTrue(automation.already_reported(REPO, TAG))
        gh.side_effect = ["feature", automation.issue_title(TAG), "feature", automation.issue_title(OLD)]
        self.assertTrue(automation.already_reported(REPO, TAG))
        self.assertFalse(automation.already_reported(REPO, TAG))

    @patch.object(automation.github, "api")
    @patch.object(automation, "changes", return_value={"additions": [], "deletions": []})
    @patch.dict(os.environ, BASE=COMMIT, GITHUB_RUN_ID="123", GITHUB_RUN_ATTEMPT="1")
    def test_proposal_is_signed_and_targets_next(self, changes, gh):
        result = {"commit": {"signature": {"isValid": True}}}
        pin = base64.b64encode(f"{OLD} {COMMIT}".encode()).decode()
        gh.side_effect = ["", "", pin, "", json.dumps({"data": {"createCommitOnBranch": result}}),
                          '{"html_url":"test PR"}']
        automation.propose(REPO, TAG, "body")
        mutation = gh.call_args_list[-2].kwargs["payload"]["variables"]["input"]
        self.assertEqual(mutation["expectedHeadOid"], COMMIT)
        pr = gh.call_args.kwargs["payload"]
        self.assertEqual(pr["base"], "next")
        self.assertEqual(mutation["branch"], {"repositoryNameWithOwner": REPO, "branchName": pr["head"]})
        self.assertTrue(pr["head"].startswith(f"automation/cvm-{TAG}-"))


class Reproduction(unittest.TestCase):
    def setUp(self):
        tmp = self.enterContext(tempfile.TemporaryDirectory())
        self.enterContext(contextlib.chdir(tmp))
        self.published = Path("published")
        self.rebuilt = Path("out/release")
        self.sums = self.published / cvm.checksum_file(TAG)
        self.published.mkdir()
        self.rebuilt.mkdir(parents=True)
        for name in cvm.filenames(TAG):
            (self.published / name).write_text(name)
        for variant in cvm.VARIANTS:
            igvm = {}
            for tee, field in (("tdx", "mrtd"), ("snp", "measurement")):
                igvm[tee] = cvm.sha256(self.published / f"tinfoil-{tee}-{TAG}{variant}.igvm")
                igvm[f"{tee}_launch"] = {field: "1" * 96}
            (self.published / cvm.manifest(TAG, variant)).write_text(json.dumps({"igvm": igvm}))
        self.sums.write_text("".join(f"{cvm.sha256(f)}  ./{f.name}\n"
                                     for f in sorted(self.published.iterdir())))
        for f in self.published.iterdir():
            (self.rebuilt / f.name).write_bytes(f.read_bytes())

    def test_missing_duplicate_and_out_of_tree_names(self):
        lines = self.sums.read_text().splitlines(keepends=True)
        self.assertEqual(len(lines), 17)
        for invalid in (lines[1:], lines + lines[:1], [lines[0].replace("./", "../")] + lines[1:]):
            self.sums.write_text("".join(invalid))
            with self.assertRaises(ValueError):
                cvm.checksums(TAG, self.sums)

    def test_exact_match_and_incomplete_output(self):
        self.assertEqual(cvm.compare(TAG, self.published, self.rebuilt), [])
        path = self.rebuilt / f"cvmc-{TAG}"
        path.unlink()
        with self.assertRaises(ValueError):
            cvm.compare(TAG, self.published, self.rebuilt)
        path.symlink_to(self.published.resolve() / path.name)
        with self.assertRaises(ValueError):
            cvm.compare(TAG, self.published, self.rebuilt)

    @patch.dict(os.environ, GITHUB_ACTIONS="true", GITHUB_RUN_ID="123", GITHUB_RUN_ATTEMPT="1")
    @patch.object(automation.github, "api")
    def test_only_completed_mismatch_creates_issue(self, gh):
        jobs = json.dumps({"jobs": [{"name": "Reproduce CVM", "check_run_url": "checks/456"}]})
        gh.side_effect = [jobs, '[[{"message":"compiler exited 1"}]]']
        automation.report(REPO, TAG, "proof")
        self.assertEqual(gh.call_count, 2)

        # Preserve the builder's original checksums to catch trusting that file.
        name = f"tinfoil-inference-{TAG}+gpu.raw"
        (self.rebuilt / name).write_bytes(b"changed")
        out = io.StringIO()
        with patch.object(sys, "argv", ["cvm.py", "compare", ".", TAG, COMMIT]), \
                contextlib.redirect_stdout(out), self.assertRaises(SystemExit) as err:
            cvm.main()
        self.assertEqual(err.exception.code, 1)
        annotation = out.getvalue().split("::error::")[1].strip()
        gh.side_effect = [jobs, json.dumps([[{"message": annotation}]]), "", "",
                          '{"html_url":"test issue"}']
        automation.report(REPO, TAG, "proof")
        self.assertEqual(gh.call_args.args[0], f"repos/{REPO}/issues")
        body = gh.call_args.kwargs["payload"]["body"]
        self.assertIn(cvm.sha256(self.rebuilt / name), body)
        self.assertIn(cvm.sha256(self.published / name), body)
        with self.assertRaises(ValueError):
            automation.mismatch(TAG, [{"message": annotation.replace(name, "@someone")}])

    @patch.object(cvm, "measure")
    @patch.object(cvm.subprocess, "run")
    def test_adopt_advances_all_pins_and_preserves_history(self, run, measure):
        for path in [cvm.DOC, cvm.PIN, cvm.GATEWAY]:
            path.parent.mkdir(parents=True, exist_ok=True)
        cvm.DOC.write_text(f"| {OLD} | old row |\n\n## Last rebuild log\n")
        cvm.PIN.write_text(f"{OLD} {'b' * 40}\n")
        vectors = Path("crates/measure-enclave/tests/fixtures/published-igvms.txt")
        vectors.parent.mkdir(parents=True)
        vectors.write_text("old vector\n")
        (cvm.RELEASES / OLD).mkdir(parents=True)
        engine = Path("deploy/engine/test/gpu/tinfoil-config.yml")
        engine.parent.mkdir(parents=True)
        for config, variant in [(cvm.GATEWAY, ""), (engine, "+gpu")]:
            old = cvm.RELEASES / OLD / cvm.manifest(OLD, variant)
            old.write_text("old")
            version = OLD[1:] + variant
            config.write_text(f"# Platform release {version} was rebuilt from source on 2025-01-01\n"
                              f"cvm-version: {version}@sha256:{cvm.sha256(old)}\n")
        cvm.adopt(TAG, COMMIT, self.published, "2026-12-13", "test")
        measure.assert_called_once_with(TAG, self.published)
        run.assert_called_once()
        self.assertFalse((cvm.RELEASES / OLD).exists())
        self.assertEqual(len(vectors.read_text().splitlines()), 5)
        self.assertIn(f"| {OLD} | old row |", cvm.DOC.read_text())
        for config, variant in [(cvm.GATEWAY, ""), (engine, "+gpu")]:
            new = cvm.RELEASES / TAG / cvm.manifest(TAG, variant)
            self.assertIn(f"{TAG[1:]}{variant}@sha256:{cvm.sha256(new)}", config.read_text())
        self.assertEqual(cvm.PIN.read_text().split(), [TAG, COMMIT])


if __name__ == "__main__":
    unittest.main()
