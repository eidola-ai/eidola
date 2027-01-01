"""The node client's streaming contract and deployment overrides, without a GPU.

    python3 -I crates/eidola-engine-cuda/scripts/qwen4_node_test.py
"""

import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))

import qwen4_node as node  # noqa: E402


def started(index, kind):
    return {"type": "item.started", "index": index, "item": {"type": kind}}


def delta(index, text, tokens):
    return {"type": "item.delta", "index": index, "delta": text, "output_tokens": tokens}


def events():
    return [
        {"type": "response.created", "id": "r", "model": "sha256:" + "a" * 64,
         "input_tokens": 12, "cached_tokens": 0},
        started(0, "reasoning"),
        delta(0, "Think ", 1),
        delta(0, "carefully.", 2),
        {"type": "item.done", "index": 0},
        started(1, "message"),
        delta(1, "café\u2028", 4),
        {"type": "usage", "output_tokens": 5},
        delta(1, "ok", 6),
        {"type": "item.done", "index": 1, "phase": "final_answer"},
        {"type": "response.done", "status": "completed", "usage": {
            "input_tokens": 12, "cached_tokens": 0, "output_tokens": 7, "reasoning_tokens": 3}},
        "[DONE]",
    ]


def sse(items):
    return b"".join(
        ("data: " + (item if isinstance(item, str) else json.dumps(item, ensure_ascii=False))
         + "  \r\n\r\n: padding\r\n\r\n").encode()
        for item in items
    )


class Chat(unittest.TestCase):
    def setUp(self):
        self.client = node.Node("http://localhost", "token", "a" * 64, "model")

    def test_chat_asks_for_items_with_identity(self):
        def request(method, url, token, body, headers):
            self.assertEqual(method, "POST")
            self.assertEqual(url, "http://localhost/v1/responses")
            self.assertEqual(token, "token")
            self.assertEqual(headers, {"X-Eidola-Weights-Sha256": "a" * 64})
            self.assertEqual(body, {
                "model": "model", "input": [{"type": "message", "role": "user", "content": "hi"}],
                "max_output_tokens": 32, "temperature": 0.0,
            })
            return 200, sse(events())

        with patch.object(node, "request", side_effect=request):
            self.assertEqual(self.client.chat("hi", 32)["status"], 200)

    def test_chat_assembles_padded_deltas_and_final_usage(self):
        with patch.object(node, "request", return_value=(200, sse(events()))):
            result = self.client.chat("hi", 32)
        self.assertEqual(result["reasoning"], "Think carefully.")
        self.assertEqual(result["content"], "café\u2028ok")
        self.assertEqual(result["finish"], "completed")
        self.assertEqual(result["prompt_tokens"], 12)
        self.assertEqual(result["completion_tokens"], 7)

    def test_chat_fails_stream_errors_and_incomplete_streams(self):
        # A failed stream is a failed request (no status, the error kept), never an
        # answer: the check records it and carries on.
        full = events()
        streams = [
            (sse(full[:-1]), "without [DONE]"),
            (sse(full[:-2] + full[-1:]), "without its response.done"),
            (sse(full[:6]) + b'event: error\ndata: {"error":{"message":"unavailable"}}\n\n', "unavailable"),
        ]
        for raw, why in streams:
            with self.subTest(raw=raw), patch.object(node, "request", return_value=(200, raw)):
                result = self.client.chat("hi", 32)
            self.assertIsNone(result["status"])
            self.assertIn(why, result["error"]["error"]["message"])
            self.assertNotIn("content", result)

    def test_chat_preserves_http_errors(self):
        error = {"error": {"message": "overloaded"}}
        with patch.object(node, "request", return_value=(503, json.dumps(error).encode())):
            result = self.client.chat("hi", 32)
        self.assertEqual(result["status"], 503)
        self.assertEqual(result["error"], error)


class Overrides(unittest.TestCase):
    def test_check_uses_the_overridden_environment(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            config, log, out = (root / name for name in ("config.yml", "node.log", "result.json"))
            config.write_text('\n'.join([
                '- EIDOLA_ENV_PREFIX: "ENGINE_"', '- ENGINE_MODEL_ID: "original"',
                '- ENGINE_MAX_SEQS: "5"', '- ENGINE_KV_BLOCK_SIZE: "16"',
                '- ENGINE_WEIGHTS_SHA256: "' + "a" * 64 + '"',
            ]) + '\n')
            log.write_text("kv_blocks=3 scratch=4096\n")
            overrides = [
                "--set", "MAX_SEQS=3", "--set", "MODEL_ID=custom",
                "--set", "KV_BLOCK_SIZE=32", "--set", "WEIGHTS_SHA256=" + "b" * 64,
            ]
            seen = []

            def request(method, url, token, body=None, headers=None, **kwargs):
                if method == "POST":
                    seen.append((body, headers))
                    return 200, sse(events())
                if url.endswith("/v1/engine/info"):
                    return 200, b'{"executor":"cuda","device":{"compute_capability":"10.0"}}'
                return 200, b"ok"

            for burst, expected in [([], 3), (["--burst", "2"], 2)]:
                argv = ["qwen4_node.py", "check", "--config", str(config), *overrides,
                        "--base", "http://localhost", "--token", "token",
                        "--log", str(log), "--out", str(out), *burst]
                seen.clear()
                with (patch.object(sys, "argv", argv),
                      patch.object(node, "request", side_effect=request),
                      patch.object(node, "wait_ready", return_value=0),
                      patch.object(node, "HEALTH", [("health", ["ok"])]),
                      patch.object(node, "EVAL", [("eval", ["ok"])]),
                      patch.object(node, "Memory") as memory,
                      patch.object(node, "log")):
                    memory.return_value.peak = 1
                    memory.return_value.total = 2
                    memory.return_value.samples = 1
                    self.assertEqual(node.main(), 0)
                result = json.loads(out.read_text())
                self.assertEqual(result["burst"]["requests"], expected)
                self.assertEqual(result["burst"]["answered"], expected)
                self.assertEqual(len(seen), expected + 2)
                self.assertEqual(result["kv_positions"], 96)
                self.assertTrue(all(b["model"] == "custom" for b, _ in seen))
                self.assertTrue(all(h["X-Eidola-Weights-Sha256"] == "b" * 64 for _, h in seen))

            env = io.StringIO()
            with (patch.object(sys, "argv", ["qwen4_node.py", "env", "--config", str(config), *overrides]),
                  contextlib.redirect_stdout(env)):
                self.assertEqual(node.main(), 0)
            for name, value in result["deployment"].items():
                self.assertIn(f"ENGINE_{name}={value}\n", env.getvalue())

    def test_check_fails_on_unexpected_serial_fallback_in_node_log(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            config, log, out = (root / name for name in ("config.yml", "node.log", "result.json"))
            config.write_text('\n'.join([
                '- EIDOLA_ENV_PREFIX: "ENGINE_"',
                '- ENGINE_MODEL_ID: "qwen4"',
                '- ENGINE_MAX_SEQS: "2"',
                '- ENGINE_KV_BLOCK_SIZE: "16"',
                '- ENGINE_MAX_BATCHED_TOKENS: "2048"',
                '- ENGINE_MAX_PREFILL_CHUNK: "512"',
                '- ENGINE_WEIGHTS_SHA256: "' + "a" * 64 + '"',
            ]) + '\n')
            log.write_text(
                "kv_blocks=168138 scratch=4096\n"
                'INFO Qwen4 serves with the serial DeltaNet recurrence throughout reason="test"\n'
            )

            def request(method, url, token, body=None, headers=None, **kwargs):
                if method == "POST":
                    return 200, sse(events())
                if url.endswith("/v1/engine/info"):
                    return 200, b'{"executor":"cuda","device":{"compute_capability":"10.0"}}'
                return 200, b"ok"

            argv = [
                "qwen4_node.py", "check", "--config", str(config),
                "--base", "http://localhost", "--token", "token",
                "--log", str(log), "--out", str(out), "--burst", "1",
            ]
            with (patch.object(sys, "argv", argv),
                  patch.object(node, "request", side_effect=request),
                  patch.object(node, "wait_ready", return_value=0),
                  patch.object(node, "HEALTH", [("health", ["ok"])]),
                  patch.object(node, "EVAL", [("eval", ["ok"])]),
                  patch.object(node, "Memory") as memory,
                  patch.object(node, "log")):
                memory.return_value.peak = 1
                memory.return_value.total = 2
                memory.return_value.samples = 1
                self.assertEqual(node.main(), 1)
            result = json.loads(out.read_text())
            self.assertTrue(result["expects_hybrid"])
            self.assertTrue(result["pools"]["serial_fallback"])
            failed = [c["check"] for c in result["checks"] if not c["ok"]]
            self.assertEqual(failed, ["the node did not fall back to serial DeltaNet"])


if __name__ == "__main__":
    unittest.main()
