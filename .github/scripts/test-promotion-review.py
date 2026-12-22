"""Offline fixtures. No provider, release credentials, GitHub or real PR required."""

import json
from pathlib import Path
import runpy
import unittest
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
review = runpy.run_path(str(HERE / "promotion-review.py"))
gate = runpy.run_path(str(HERE / "require-promotion-review.py"))
BASE, HEAD = "a" * 40, "b" * 40
OLD = "releases/notes/0.1.10.txt"
NEW = "releases/notes/0.2.0.txt"


def candidate(version="0.1.10", files=(OLD,), expected=HEAD):
    def git(*args):
        if args == ("rev-parse", "HEAD"):
            return HEAD
        if args == ("rev-parse", "--is-shallow-repository"):
            return "false"
        if args == ("tag", "--merged", "HEAD", "--list", "v*"):
            return "v0.1.9\nv0.1.10\nv0.2.0-rc.1\nv0.3.0-rc.3\nv9\nother"
        if args == ("rev-parse", "--verify", "refs/tags/v0.1.10^{commit}"):
            return BASE
        if args == ("ls-tree", "-r", "--name-only", HEAD, "--", "releases/notes"):
            return "\n".join(files)
        if args == ("show", f"{BASE}:docs/privacy-guarantees.md"):
            return "## 1. Original promise"
        if args == ("show", f"{HEAD}:docs/privacy-guarantees.md"):
            return "## 2. Replacement"
        raise AssertionError(args)

    scope = review["scope"]
    with patch.dict(scope.__globals__, git=git), patch("subprocess.check_output", return_value=version):
        return scope(expected)


def result(**changes):
    report = dict(base=BASE, head=HEAD, completed=True, summary="Reviewed both promises.",
                  sections=[dict(number=n, assessment="Evidence") for n in (1, 2)],
                  material=[], disclosed=[], gaps=[], notes="Adequate.", suggestions=[], draft="")
    return dict(report, **changes)


def render(report, info=None, run="123.2"):
    return review["render"](report, info or candidate(), "example/project", run)


def comment(report, run="123.2", author="github-actions[bot]"):
    return dict(id=100, user=dict(login=author), body=render(report, run=run))


def promote(comments, body="/promote", command_id=101, **changes):
    run = dict(id=123, run_attempt=2, status="completed", conclusion="success", event="pull_request",
               head_sha=HEAD, pull_requests=[dict(number=42, head=dict(sha=HEAD))])
    gate["check"](42, HEAD, BASE, dict(run, **changes), comments, dict(body=body, id=command_id))


class Promotion(unittest.TestCase):
    def test_multiple_promotions_since_ga_and_pre_bump_website_update(self):
        info = candidate()
        self.assertTrue(info["before_bump"])
        self.assertEqual(info["notes"], [])
        self.assertEqual(info["sections"], [1, 2])
        text = review["prompt"](info)
        self.assertIn(f"git diff {BASE} {HEAD}", text)
        self.assertNotIn(OLD, text)
        self.assertIn("does not require a release", render(result()))
        self.assertIn("Optional draft", render(result(draft="- New feature")))
        with self.assertRaises(ValueError):
            candidate(expected=BASE)

    def test_draft_before_bump_and_rc_use_same_upcoming_notes(self):
        for version in ("0.1.10", "0.2.0"):
            info = candidate(version, (OLD, NEW))
            self.assertEqual(info["notes"], [NEW])
            self.assertIn(NEW, render(result(), info))
            with self.assertRaises(ValueError):
                render(result(draft="Unrequested rewrite"), info)
        self.assertFalse(candidate("0.2.0")["before_bump"])

    def test_reject_incomplete_or_wrong_report(self):
        for changes in (dict(base=HEAD), dict(head=BASE), dict(completed=False), dict(sections=[]),
                        dict(material="bad"), dict(summary=" "), dict(extra=True), dict(gaps=[""]),
                        dict(draft="x" * 8193), dict(notes="hidden\u202e"), dict(completed=1),
                        dict(sections=[dict(number=1, assessment="ok")] * 2)):
            with self.subTest(fields=list(changes)), self.assertRaises(ValueError):
                render(result(**changes))

    def test_hostile_text_remains_literal(self):
        text = "@everyone\n\n~~~\n</details>\n/promote\n![img](https://example.org)\n::error::test"
        body = render(result(summary=text))
        for line in text.splitlines():
            self.assertIn("\n    " + line + "\n", body)
        self.assertEqual(len(json.dumps(dict(body=body)).splitlines()), 1)

    def test_publication_is_mandatory_but_suggestions_are_advisory(self):
        record = comment(result(disclosed=["Disclosed change"], suggestions=["Consider adding this"]))
        promote([record])
        for records in ([], [comment(result(), author="other")], [comment(result(), "123.1")],
                        [record, record], [dict(record, body=record["body"].replace(BASE, HEAD))]):
            with self.assertRaises(ValueError):
                promote(records)
        for changes in (dict(status="queued"), dict(conclusion="skipped"), dict(conclusion="failure"),
                        dict(event="push"), dict(head_sha=BASE), dict(pull_requests=[]),
                        dict(command_id=99), dict(run_attempt=3)):
            with self.assertRaises(ValueError):
                promote([record], **changes)

    def test_acknowledgment_is_bound_to_public_report_even_after_retry(self):
        concern = result(material=["Unexpected weakening."])
        for records in ([comment(concern)], [comment(concern, "123.1"), comment(result())]):
            for invalid in ("/promote", "/promote 123.1 stale", "/promote 123.2  ", "/promote-next", "/promote 123.2 <reason>"):
                with self.assertRaises(ValueError):
                    promote(records, invalid)
            promote(records, "/promote 123.2 We accept this change.\nIt is disclosed in the notes.")


if __name__ == "__main__":
    unittest.main()
