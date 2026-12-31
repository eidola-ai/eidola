"""Smoke test: real OpenCode 2.x -> real Eidola proxy -> scripted local model.

Run `cargo build -p eidola-cli && python3 -I scripts/test-cli-launch.py`.
No account, downloaded model, provider credential, or personal config required.
"""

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


class Upstream(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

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


def main():
    with tempfile.TemporaryDirectory(dir="/tmp") as directory, ThreadingHTTPServer(
        ("127.0.0.1", 0), Upstream
    ) as upstream:
        root = Path(directory)
        workspace = root / "project"
        workspace.mkdir()
        upstream.fixture = workspace / "fixture.txt"
        upstream.fixture.write_text(MARKER)
        upstream.completed = threading.Event()
        threading.Thread(target=upstream.serve_forever, daemon=True).start()
        env = {"PATH": os.environ["PATH"], "HOME": directory,
               "XDG_CONFIG_HOME": str(root / "config"), "XDG_DATA_HOME": str(root / "data"),
               "XDG_STATE_HOME": str(root / "state"), "XDG_CACHE_HOME": str(root / "cache")}

        def cli(*args, check=True, timeout=20):
            return subprocess.run([BINARY, *args], cwd=workspace, env=env, check=check,
                                  stdout=subprocess.PIPE, text=True, timeout=timeout)

        cli("backend", "add", "openai", "mock", "--models", "fixture", "--url",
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
                result = cli("launch", "opencode", "--address", f"127.0.0.1:{port}",
                             "--model", "fixture@mock", "--prompt", "Read fixture.txt.", timeout=90)
                assert upstream.completed.is_set(), "model did not receive the read tool result"
                assert "Fixture complete." in result.stdout, result.stdout
            finally:
                owner.terminate()
                owner.wait(timeout=10)
                upstream.shutdown()
    print("Streamed read call, tool result and final response verified.")


if __name__ == "__main__":
    main()
