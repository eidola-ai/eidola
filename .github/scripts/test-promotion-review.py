"""Offline fixtures. No provider, release credentials, GitHub or real PR required."""

import json
import os
from pathlib import Path
import runpy
import subprocess
import tempfile
import threading
import unittest
from unittest.mock import MagicMock, patch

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

    def test_publish_incomplete_without_a_receipt_and_retain_concerns(self):
        def partial(run):
            report = result(completed=False, material=["A concern"], gaps=["Missing evidence"])
            body = review["render"](report, candidate(), "example/project", run, allow_incomplete=True)
            self.assertIn("Promotion is blocked", body)
            self.assertIn("Missing evidence", body)
            self.assertNotIn("/promote", body)
            return dict(comment(result()), body=body)

        with self.assertRaises(ValueError):
            promote([partial("123.2")], "/promote 123.2 Accepted")
        records = [partial("123.1"), comment(result())]
        with self.assertRaises(ValueError):
            promote(records)
        promote(records, "/promote 123.2 Investigated the earlier concern.")


runner = runpy.run_path(str(HERE / "run-promotion-review.py"))
MODEL = "kimi-k3-1-pro@review"


class Reviewer(unittest.TestCase):
    def test_final_event_and_inspection_required(self):
        text = dict(type="text", part=dict(text="```json\n" + json.dumps(result()) + "\n```"))
        tool = dict(type="tool_use", part=dict(state=dict(status="completed")))
        stop = dict(type="step_finish", part=dict(reason="stop"))

        def parse(*events):
            return json.loads(runner["report"](map(json.dumps, events)))

        self.assertEqual(parse(tool, text, stop), result())
        for events in [(text, stop), (tool, text), (tool, text, stop, dict(type="error")),
                       (tool, text, dict(type="retry"), stop), (tool, text, tool, stop),
                       (tool, dict(type="text", part=dict(text="broken")), stop)]:
            with self.assertRaises(ValueError):
                parse(*events)

    def test_relay_budget_and_isolation(self):
        url = "https://example.org/v1"
        with tempfile.TemporaryDirectory() as directory:
            for bad in ["http://example.org/v1", url + "?token", "https://user@host/v1", ""]:
                with self.assertRaises(ValueError):
                    runner["Relay"](directory, MODEL, "prompt", bad, "fake")
            with runner["Relay"](directory, MODEL, "prompt", url, "fake") as relay:
                for bad in [dict(model="other", stream=True), dict(model=MODEL, stream=False)]:
                    with self.assertRaises(ValueError):
                        relay.prepare(bad)
                relay.rounds = runner["TOOL_ROUNDS"]
                data = json.loads(relay.prepare(dict(model=MODEL, messages=[], stream=True,
                                                     tools=["tool"], tool_choice="auto")))
                self.assertNotIn("tools", data)
                self.assertNotIn("tool_choice", data)
                self.assertIn("completed to false", data["messages"][-1]["content"])
                relay.requests = runner["MAX_REQUESTS"]
                with self.assertRaises(ValueError):
                    relay.prepare(data)
        with patch.dict(os.environ, EIDOLA_REVIEW_API_KEY="do-not-pass", GITHUB_OUTPUT="/host/output"):
            child = runner["environment"](MODEL)
        self.assertNotIn("do-not-pass", str(child))
        self.assertNotIn("GITHUB_OUTPUT", child)

    @unittest.skipUnless(os.getenv("TEST_OPENCODE"), "only in the Linux sandbox smoke test")
    def test_sandboxed_git_call_and_stream(self):
        # Use the installed CLI, the real sandbox, and both sides of the socket.
        # Replace only the outbound HTTPS connection. No deployment or credentials.
        head = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
        observed = []

        def chunk(delta, reason=None):
            choice = dict(index=0, delta=delta, finish_reason=reason)
            event = dict(id="chatcmpl-1", model=MODEL, object="chat.completion.chunk",
                         created=1, choices=[choice])
            return ("data: " + json.dumps(event) + "\n\n").encode()

        def upstream(host, port, timeout):
            connection = MagicMock()

            def request(verb, path, body, headers):
                data = json.loads(body)
                observed.append((host, verb, path, headers["Authorization"], data["model"]))
                last = data["messages"][-1]
                if last["role"] == "tool":
                    answer = json.dumps(result(head=last["content"].strip()))
                    parts = [chunk(dict(role="assistant", content=answer)), chunk({}, "stop")]
                else:
                    args = dict(command="git rev-parse HEAD", description="Read candidate commit")
                    call = dict(index=0, id="call_1", type="function",
                                function=dict(name="shell", arguments=json.dumps(args)))
                    parts = [chunk(dict(role="assistant", tool_calls=[call])), chunk({}, "tool_calls")]
                response = connection.getresponse.return_value
                response.status = 200
                response.__iter__.return_value = iter(parts + [b"data: [DONE]\n\n"])

            connection.request.side_effect = request
            return connection

        with tempfile.TemporaryDirectory() as directory, patch.dict(
            runner["Handler"].do_POST.__globals__, HTTPSConnection=upstream
        ), runner["Relay"](directory, MODEL, "Inspect HEAD", "https://proxy.invalid/v1", "fake") as relay:
            threading.Thread(target=relay.serve_forever, daemon=True).start()
            try:
                command = runner["sandbox"](Path(os.environ["RUNNER_TEMP"]) / "opencode",
                                            directory, MODEL, "Inspect HEAD")
                events = subprocess.check_output(command, env=runner["environment"](MODEL),
                                                 stdin=subprocess.DEVNULL, timeout=90)
            finally:
                relay.shutdown()
        self.assertEqual(observed, [("proxy.invalid", "POST", "/v1/chat/completions",
                                     "Bearer fake", MODEL)] * 2)
        self.assertEqual(json.loads(runner["report"](events.splitlines())), result(head=head))


if __name__ == "__main__":
    unittest.main()
