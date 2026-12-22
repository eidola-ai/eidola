"""Run the CI reviewer without exposing the proxy key or the runner to its tools."""

from http.client import HTTPSConnection
from http.server import BaseHTTPRequestHandler
import json
import os
from pathlib import Path
import re
import runpy
from socketserver import UnixStreamServer
import subprocess
import tempfile
import threading
from urllib.parse import urlsplit

REVIEW = runpy.run_path(str(Path(__file__).with_name("promotion-review.py")))
TOOL_ROUNDS = 28
MAX_REQUESTS = TOOL_ROUNDS + 6  # Include retries, auxiliary requests and finalization.
MAX_REPORT = 96 * 1024  # Sent as one environment variable to the validation job.


def instructions(info):
    schema = json.loads((REVIEW["REVIEWS"] / "promotion.schema.json").read_text())
    if info["notes"]:
        schema["properties"]["draft"]["const"] = ""
    return (REVIEW["prompt"](info) +
            "\nUse focused reads and simple read-only git commands, one per shell call. "
            "Use at most 24 tool rounds. Include source references and disclose gaps. "
            "Return one bare JSON object matching this schema:\n" + json.dumps(schema))


def environment(model):
    permissions = [{"action": "*", "effect": "deny", "resource": "*"}]
    for tool in ("read", "glob", "grep"):
        permissions.append({"action": tool, "effect": "allow", "resource": "*"})
    for command in ("rev-parse", "diff", "show", "log", "ls-tree", "grep", "shortlog", "cat-file"):
        permissions.append({"action": "shell", "effect": "allow", "resource": f"git {command} *"})
    provider = {
        "name": "Eidola", "package": "@opencode/ai/providers/openai-compatible",
        "env": ["REVIEW_TOKEN"], "settings": {"baseURL": "http://127.0.0.1:8080/v1"},
        "models": {model: {"name": model}},
    }
    config = dict(model=f"eidola/{model}", small_model=f"eidola/{model}",
                  enabled_providers=["eidola"], providers={"eidola": provider}, permissions=permissions)
    # An allowlist, including a placeholder for the SDK. No Actions tokens, command
    # file paths, user configuration, provider URL or real proxy key in the child.
    return dict(PATH="/usr/bin:/bin", HOME="/tmp", LANG="C.UTF-8", REVIEW_TOKEN="local",
                OPENCODE_CONFIG_CONTENT=json.dumps(config), OPENCODE_DISABLE_AUTOUPDATE="true",
                OPENCODE_DISABLE_PROJECT_CONFIG="true", OPENCODE_DISABLE_MODELS_FETCH="true",
                OPENCODE_DISABLE_CLAUDE_CODE="true", OPENCODE_DISABLE_GZIP="true")


def sandbox(binary, directory, model, prompt):
    # Private network namespace. The only bridge is the narrow Unix socket
    # below. The checkout includes history, with checkout credentials disabled.
    return [
        "bwrap", "--unshare-all", "--die-with-parent", "--new-session",
        "--ro-bind", "/usr", "/usr", "--symlink", "usr/bin", "/bin",
        "--symlink", "usr/lib", "/lib", "--symlink", "usr/lib64", "/lib64",
        "--ro-bind", "/etc/passwd", "/etc/passwd", "--ro-bind", "/etc/group", "/etc/group",
        "--proc", "/proc", "--dev", "/dev", "--tmpfs", "/tmp",
        "--ro-bind", str(binary), "/opencode", "--ro-bind", str(directory), "/relay",
        "--ro-bind", str(Path.cwd()), "/repo", "--chdir", "/repo",
        "/bin/sh", "-c",
        'socat TCP4-LISTEN:8080,bind=127.0.0.1,reuseaddr,fork UNIX-CONNECT:/relay/api & exec "$@"',
        "review", "/opencode", "run", "--standalone", "--format", "json",
        "--model", f"eidola/{model}", "--title", "Promotion review", prompt,
    ]


class Relay(UnixStreamServer):
    """Only forward bounded streaming chat requests for the configured model."""

    def __init__(self, directory, model, prompt, url, key):
        target = urlsplit(url)
        if (target.scheme != "https" or not target.hostname or target.username is not None
                or target.query or target.fragment or not target.path.rstrip("/").endswith("/v1")
                or not re.fullmatch(r"[\w.@:+-]+", model) or not key.strip()):
            raise ValueError("Check the promotion-review environment URL, model and credential")
        self.target, self.key, self.model, self.prompt = target, key, model, prompt
        self.requests = self.rounds = 0
        super().__init__(str(Path(directory) / "api"), Handler)

    def prepare(self, data):
        self.requests += 1
        if self.requests > MAX_REQUESTS:
            raise ValueError("Request budget exhausted")
        if data.get("model") != self.model or data.get("stream") is not True:
            raise ValueError("Unexpected model or request type")
        if data.get("tools"):
            self.rounds += 1
            if self.rounds > TOOL_ROUNDS:
                data.pop("tools")
                data.pop("tool_choice", None)
                data["messages"].append(dict(role="user", content=self.prompt +
                    "\nTool budget reached. Conclude from existing evidence now. "
                    "Preserve all findings and limitations. If incomplete, set completed to false."))
        return json.dumps(data, ensure_ascii=False).encode()


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *_):
        pass  # No model text, upstream errors or request headers in public CI logs.

    def do_POST(self):
        if self.path != "/v1/chat/completions":
            return self.send_error(404)
        try:
            size = int(self.headers.get("Content-Length", "0"))
            if not 0 < size <= 2 * 1024 * 1024:
                return self.send_error(413)
            body = self.server.prepare(json.loads(self.rfile.read(size)))
        except (ValueError, AttributeError, KeyError, TypeError):
            return self.send_error(400)
        target = self.server.target
        conn = HTTPSConnection(target.hostname, target.port, timeout=180)
        try:
            # No redirects, caller-supplied URL or forwarded client headers.
            conn.request("POST", target.path.rstrip("/") + "/chat/completions", body, {
                "Authorization": "Bearer " + self.server.key, "Content-Type": "application/json",
                "Accept": "text/event-stream",
            })
            response = conn.getresponse()
            if response.status != 200:
                print(f"Eidola proxy returned HTTP {response.status}", flush=True)
                return self.send_error(response.status)
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            for line in response:
                self.wfile.write(line)
                if line.strip() == b"data: [DONE]":
                    self.wfile.write(b"\n")
                    break
        finally:
            conn.close()


def report(events):
    # A tool result, a partial turn or an earlier message before an error
    # can never be the final answer. Strip only a single presentation fence.
    answer = None
    inspected = finished = False
    for line in events:
        event = json.loads(line)
        if event["type"] == "error":
            raise ValueError("OpenCode reported an error")
        if event["type"] in ("step_start", "tool_use", "retry"):
            answer = None
        if event["type"] == "tool_use":
            state = event["part"]["state"]
            inspected |= state["status"] == "completed" and state.get("metadata", {}).get("exit", 0) == 0
        finished = event["type"] == "step_finish" and event["part"]["reason"] == "stop"
        if event["type"] == "text":
            answer = event["part"]["text"].strip()
    if not answer or not finished or not inspected:
        raise ValueError("Expected a completed inspection tool call and a final OpenCode report")
    fence = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", answer, re.DOTALL)
    value = json.loads(fence[1] if fence else answer)
    packed = json.dumps(value, separators=(",", ":"), ensure_ascii=False)
    if len(packed.encode()) > MAX_REPORT:
        raise ValueError("Review too large")
    return packed


def main():
    key = os.environ.pop("EIDOLA_REVIEW_API_KEY")
    model = os.environ["EIDOLA_REVIEW_MODEL"]
    prompt = instructions(REVIEW["scope"](os.environ["HEAD_SHA"]))
    binary = Path(os.environ["RUNNER_TEMP"]) / "opencode"
    with tempfile.TemporaryDirectory() as directory, Relay(
        directory, model, prompt, os.environ["EIDOLA_REVIEW_BASE_URL"], key
    ) as relay:
        threading.Thread(target=relay.serve_forever, daemon=True).start()
        try:
            result = subprocess.run(sandbox(binary, directory, model, prompt), env=environment(model),
                                    stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                                    stderr=subprocess.DEVNULL, timeout=1800)
            if result.returncode or not relay.rounds:
                raise ValueError(f"Review failed (exit {result.returncode}, {relay.requests} proxy requests)")
            output = report(result.stdout.splitlines())
        finally:
            relay.shutdown()
    print(f"Review finished in {relay.requests} requests")
    with open(os.environ["GITHUB_OUTPUT"], "a") as f:
        print("report=" + output, file=f)


if __name__ == "__main__":
    main()
