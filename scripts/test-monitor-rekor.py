#!/usr/bin/env python3
"""Offline fixtures for scripts/monitor-rekor.py. No signatures or network."""

import base64
import contextlib
import io
import json
import runpy
import sys
import tempfile
import unittest
import urllib.request
from pathlib import Path
from unittest.mock import patch

SCRIPT = Path(__file__).with_name("monitor-rekor.py")
MONITOR = runpy.run_path(str(SCRIPT))
UUID = "a" * 80


def encode(data):
    return base64.b64encode(data).decode()


class Discovery(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.pins = self.root / "pins.json"
        self.pins.write_text(json.dumps({"trusted_attestants": [{"ecdsa_p384_spki": encode(b"key")}]}))
        self.public = encode(b"-----BEGIN PUBLIC KEY-----\na2V5\n-----END PUBLIC KEY-----\n")
        self.body = {
            "kind": "hashedrekord", "apiVersion": "0.0.1",
            "spec": {"signature": {"publicKey": {"content": self.public}, "content": encode(b"sig")},
                     "data": {"hash": {"algorithm": "sha384", "value": "12" * 48}}},
        }
        self.record = {"logID": "ab" * 32, "logIndex": 4431388769,
                       "body": encode(json.dumps(self.body).encode())}

    def save(self, label):
        proof = {"canonicalizedBody": self.record["body"], "logIndex": str(self.record["logIndex"]),
                 "logId": {"keyId": encode(bytes.fromhex(self.record["logID"]))}}
        bundle = {
            "verificationMaterial": {"tlogEntries": [proof]},
            "messageSignature": {"signature": encode(b"sig"),
                                 "messageDigest": {"algorithm": "SHA2_384", "digest": encode(b"\x12" * 48)}},
        }
        (self.root / f"{label}-user.bundle.json").write_text(json.dumps(bundle))

    def check(self, expected, *args, ids=None):
        def fetch(request, timeout):
            self.assertTrue(request.full_url.startswith(MONITOR["API"]))
            path = request.full_url[len(MONITOR["API"]):]
            if path == "/index/retrieve":
                query = json.loads(request.data)
                self.assertEqual(query, {"publicKey": {"format": "x509", "content": self.public}})
                return io.BytesIO(json.dumps([UUID] if ids is None else ids).encode())
            self.assertIn(path, ["/log/entries/" + UUID, "/log/entries?logIndex=4431388769"])
            self.assertEqual(request.get_method(), "GET")
            return io.BytesIO(json.dumps({UUID: self.record}).encode())

        output = io.StringIO()
        with patch.object(sys, "argv", [str(SCRIPT), "--pins", str(self.pins), *args]), \
                patch.object(urllib.request, "urlopen", fetch), \
                contextlib.redirect_stdout(output), contextlib.redirect_stderr(output):
            status = MONITOR["main"]()
        self.assertEqual(status, expected, output.getvalue())
        return output.getvalue()

    def test_search_unexplained_and_explicit_single_entry(self):
        self.assertIn("UNEXPLAINED", self.check(1))
        self.save("release")
        self.assertIn("RELEASE RECEIPT", self.check(0, "--receipts", str(self.root)))
        self.assertIn("No history search", self.check(0, "--receipts", str(self.root), "--index", "4431388769"))

    def test_retry_and_abandoned_require_exact_receipts(self):
        for label in ("retry", "abandoned", "attestation"):
            self.save(label)
            self.assertIn(label.upper() + " RECEIPT", self.check(0, "--receipts", str(self.root)))
            (self.root / f"{label}-user.bundle.json").unlink()

    def test_missing_or_changed_results(self):
        self.save("release")
        for ids in ([], ["../injected"], [UUID, None]):
            self.assertIn("GAP", self.check(2, "--receipts", str(self.root), ids=ids))
        for field, value in (("logID", "ff" * 32), ("logIndex", 4431388770)):
            with patch.dict(self.record, {field: value}):
                self.assertIn("no exact match", self.check(2, "--receipts", str(self.root)))
        self.body["spec"]["signature"]["content"] = encode(b"other")
        self.record["body"] = encode(json.dumps(self.body).encode())
        self.assertIn("UNEXPLAINED", self.check(2, "--receipts", str(self.root)))

    def test_wrong_key_and_unsupported_records(self):
        for change in ({"kind": "other"}, {"spec": {"data": {}}, "kind": "hashedrekord"}):
            with patch.dict(self.body, change):
                self.record["body"] = encode(json.dumps(self.body).encode())
                self.assertIn("GAP", self.check(2))
        self.body["spec"]["signature"]["publicKey"]["content"] = "wrong"
        self.record["body"] = encode(json.dumps(self.body).encode())
        self.assertIn("GAP", self.check(2))

    def test_forward_monitor_uses_der_sha256(self):
        self.assertEqual(self.check(0, "--monitor-config"),
                         'monitoredValues:\n  fingerprints:\n'
                         '    - "2c70e12b7a0646f92279f427c7b38e7334d8e5389cff167a1dc30e73f826b683"\n'
                         'outputIdentities: matches.txt\n')


if __name__ == "__main__":
    unittest.main()
