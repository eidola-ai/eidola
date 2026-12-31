"""Smoke test: real OpenCode 2.x -> recording relay -> real Eidola proxy -> scripted
local model. The relay sees what OpenCode itself sends, which the proxy does not
pass on whole (its cache key, for one).

Run `cargo build -p eidola-cli && python3 -I scripts/test-cli-launch.py`.
No account, downloaded model, provider credential, or personal config required.
"""

import http.client
import json
import os
from pathlib import Path
import socket
import subprocess
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


BINARY = Path(__file__).resolve().parents[1] / "target/debug/eidola"
MARKER = "read-the-local-fixture-7305"
CONTEXT, OUTPUT = 123_456, 7_890


class Upstream(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_GET(self):
        assert self.path == "/v1/models"
        body = json.dumps({"object": "list", "data": [
            {"id": "fixture", "context_length": CONTEXT, "max_output_tokens": OUTPUT}]}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        assert self.path == "/v1/chat/completions"
        assert body["stream"] and body["model"] == "fixture"
        tools = {t["function"]["name"] for t in body.get("tools", [])}
        seen = any(m["role"] == "tool" and MARKER in str(m["content"])
                   for m in body["messages"])
        if seen:
            self.server.completed.set()
        if "read" in tools and not any(m["role"] == "tool" for m in body["messages"]):
            delta = {"tool_calls": [{"index": 0, "id": "call_1", "type": "function",
                                     "function": {"name": "read", "arguments": json.dumps(
                                         {"path": str(self.server.fixture)})}}]}
            finish = "tool_calls"
        else:
            delta, finish = {"content": "Fixture complete."}, "stop"
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        for part, stop in [({"role": "assistant"}, None), (delta, None), ({}, finish)]:
            chunk = {"id": "fixture-turn", "object": "chat.completion.chunk", "created": 1,
                     "model": "fixture", "choices": [{"index": 0, "delta": part, "finish_reason": stop}]}
            self.wfile.write(b"data: " + json.dumps(chunk).encode() + b"\n\n")
        self.wfile.write(b"data: [DONE]\n\n")


class Relay(BaseHTTPRequestHandler):
    """Pass each request to the proxy and its answer back, keeping the bodies."""

    def log_message(self, *args):
        pass

    def forward(self):
        body = self.rfile.read(int(self.headers.get("Content-Length", 0)))
        if body:
            self.server.asked.append(json.loads(body))
        proxy = http.client.HTTPConnection("127.0.0.1", self.server.proxy_port, timeout=60)
        headers = {name: self.headers[name] for name in ("Authorization", "Content-Type")
                   if name in self.headers}
        proxy.request(self.command, self.path, body, headers)
        answer = proxy.getresponse()
        self.send_response(answer.status)
        self.send_header("Content-Type", answer.getheader("Content-Type"))
        self.end_headers()
        while part := answer.read1():
            self.wfile.write(part)
        proxy.close()

    do_GET = do_POST = forward


def main():
    with tempfile.TemporaryDirectory(dir="/tmp") as directory, ThreadingHTTPServer(
        ("127.0.0.1", 0), Upstream
    ) as upstream, ThreadingHTTPServer(("127.0.0.1", 0), Relay) as relay:
        root = Path(directory)
        workspace = root / "project"
        workspace.mkdir()
        upstream.fixture = workspace / "fixture.txt"
        upstream.fixture.write_text(MARKER)
        upstream.completed = threading.Event()
        relay.asked = []
        for server in (upstream, relay):
            threading.Thread(target=server.serve_forever, daemon=True).start()
        env = {"PATH": os.environ["PATH"], "HOME": directory,
               "XDG_CONFIG_HOME": str(root / "config"), "XDG_DATA_HOME": str(root / "data"),
               "XDG_STATE_HOME": str(root / "state"), "XDG_CACHE_HOME": str(root / "cache")}

        def cli(*args, check=True, timeout=20):
            return subprocess.run([BINARY, *args], cwd=workspace, env=env, check=check,
                                  stdout=subprocess.PIPE, text=True, timeout=timeout)

        cli("backend", "add", "openai", "mock", "--url",
            f"http://127.0.0.1:{upstream.server_port}")
        with subprocess.Popen([BINARY, "serve"], cwd=workspace, env=env) as owner:
            try:
                deadline = time.monotonic() + 10
                while cli("proxy", "status", check=False).returncode:
                    assert owner.poll() is None and time.monotonic() < deadline
                    time.sleep(0.05)
                with socket.socket() as ephemeral:
                    ephemeral.bind(("127.0.0.1", 0))
                    port = str(ephemeral.getsockname()[1])
                cli("proxy", "configure", "--port", port)
                cli("proxy", "expose", "mock")
                cli("proxy", "start")
                env["EIDOLA_PROXY_KEY"] = cli("proxy", "key", "create", "smoke").stdout.strip()
                relay.proxy_port = int(port)
                result = cli("launch", "opencode", "--address", f"127.0.0.1:{relay.server_port}",
                             "--model", "fixture@mock", "--prompt", "Read fixture.txt.", timeout=90)
                assert upstream.completed.is_set(), "model did not receive the read tool result"
                assert "Fixture complete." in result.stdout, result.stdout
                turns = [body for body in relay.asked
                         if any(t["function"]["name"] == "read" for t in body.get("tools", []))]
                keys = {body.get("prompt_cache_key") for body in turns}
                assert len(turns) >= 2 and len(keys) == 1 and all(keys), \
                    f"one session, one cache key: {keys}"
                ceilings = {body.get("max_tokens", body.get("max_completion_tokens"))
                            for body in turns}
                assert ceilings == {OUTPUT}, f"the model's own output limit: {ceilings}"
            finally:
                owner.terminate()
                owner.wait(timeout=10)
                upstream.shutdown()
                relay.shutdown()
    print("Streamed read call, tool result, final response, cache key and output limit verified.")


if __name__ == "__main__":
    main()
