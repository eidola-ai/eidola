"""The Qwen4 session's node client: the node's environment from the committed
deployment, and the end-to-end check through the node's HTTP API.

    python3 -I qwen4_node.py <command> [options]      (standard library only)

Commands:

- `env --config Y [--set NAME=VALUE ...]`: the environment the deployment's
  config `Y` measures (`EIDOLA_ENV_PREFIX` and every variable under it), each
  `--set` replacing or adding the variable `NAME` under the prefix; a line a
  variable, `NAME=VALUE`, for `env -i`.
- `check --config Y [--set NAME=VALUE ...] --base URL --token T --log L --out F [--pid P]`: waits for
  the node at `URL` (whose log is `L`) to be ready, then through its API:
  `/v1/engine/info` (the CUDA executor on a compute capability 10 device); the
  health prompts, greedy, each finished and holding its answer; a short eval,
  its items at once, greedy, scored on the answer; and the sizing burst,
  `--burst` requests (by default the config's `MAX_SEQS`) at once, each a
  prompt of about 1,800 tokens, with the device's memory sampled throughout:
  every request answered, the node healthy after it. The pools the node
  derived and its step scratch bound are read from its log. Writes `F` and
  exits non-zero when a check fails.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import re
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

AGENT = "python-urllib"

HEALTH = [
    ("What is the capital of France? Answer in one word.", ["paris"]),
    ("What is 17 + 25? Reply with the number only.", ["42"]),
    (
        "Write two sentences about the sea, then list three colours of the sky at dusk, "
        "one a line, and end with the word done.",
        ["done"],
    ),
]

EVAL = [
    ("What is the capital of Japan?", ["tokyo"]),
    ("What is the capital of Italy?", ["rome"]),
    ("What is the capital of Canada?", ["ottawa"]),
    ("What is the capital of Australia?", ["canberra"]),
    ("What is the capital of Egypt?", ["cairo"]),
    ("What is 12 times 12?", ["144"]),
    ("What is 100 minus 37?", ["63"]),
    ("What is 2 to the power of 10?", ["1024", "1,024"]),
    ("What is the chemical symbol for gold?", ["au"]),
    ("How many days are there in a leap year?", ["366"]),
    ("What is the largest planet in the Solar System?", ["jupiter"]),
    ("Who wrote the play Hamlet?", ["shakespeare"]),
    ("Which element has atomic number 1?", ["hydrogen"]),
    ("How many legs does a spider have?", ["8", "eight"]),
    ("What is the opposite of the word 'hot'?", ["cold"]),
    ("At sea level, at how many degrees Celsius does water boil?", ["100"]),
    ("What is the square root of 81?", ["9", "nine"]),
    ("Which ocean is the largest?", ["pacific"]),
    ("In which continent is Kenya?", ["africa"]),
    ("What gas do plants take in from the air for photosynthesis?", ["carbon dioxide", "co2", "co₂"]),
]

PASSAGE = (
    "The harbour wakes before the town does. Gulls work the tide line, a ferry warms its "
    "engines, and the fish market hoses down the stones while the bakery two streets up "
    "pulls its first trays. By seven the cafes have their chairs out, the school bus has "
    "made its loop, and the lighthouse keeper, who has not kept a light in twenty years, "
    "walks his dog along the breakwater and counts the boats. "
)


def log(msg: str) -> None:
    print(f"{time.strftime('%H:%M:%S')} {msg}", flush=True)


def deployment_env(config: Path, overrides=()) -> tuple[str, dict]:
    """The deployment's measured environment: its prefix, and every variable."""
    values = {}
    for line in config.read_text().splitlines():
        m = re.match(r'^\s*-\s*([A-Z][A-Z0-9_]*):\s*"(.*)"\s*$', line)
        if m:
            values[m.group(1)] = m.group(2)
    prefix = values.get("EIDOLA_ENV_PREFIX", "")
    for item in overrides:
        name, sep, value = item.partition("=")
        if not sep or not re.fullmatch(r"[A-Z][A-Z0-9_]*", name):
            sys.exit(f"--set {item!r} is not NAME=VALUE")
        values[prefix + name] = value
    for name, value in values.items():
        if "\n" in value:
            sys.exit(f"{name} holds a newline")
    return prefix, values


def cmd_env(args) -> int:
    _, values = deployment_env(Path(args.config), args.set or [])
    for name, value in values.items():
        print(f"{name}={value}")
    return 0


def request(method: str, url: str, token: str | None, body=None, headers=None, timeout=3600):
    h = {"User-Agent": AGENT}
    if token:
        h["Authorization"] = f"Bearer {token}"
    if body is not None:
        h["Content-Type"] = "application/json"
    h.update(headers or {})
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(url, data=data, headers=h, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, r.read()
    except urllib.error.HTTPError as e:
        return e.code, e.read()


def alive(pid: int | None) -> bool:
    if not pid:
        return True
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def wait_ready(base: str, pid: int | None, seconds: float) -> float:
    began = time.time()
    while time.time() - began < seconds:
        if not alive(pid):
            raise SystemExit("the node exited before it was ready (see its log)")
        try:
            status, _ = request("GET", f"{base}/healthz", None, timeout=5)
            if status == 200:
                return time.time() - began
        except (urllib.error.URLError, ConnectionError, TimeoutError):
            pass
        time.sleep(2)
    raise SystemExit(f"the node was not ready in {seconds} s")


def read_stream(raw: bytes) -> tuple[dict | None, dict | None]:
    """A node's event stream joined into one `chat.completion`: the deltas'
    `reasoning_content` and `content` concatenated, the last finish reason and
    the final usage (the chunk without choices the stream ends with). Padding
    (comment events, trailing whitespace, blank lines after `[DONE]`)
    dispatches nothing. Returns the completion, or the error body of an
    `event: error`, or of a stream without `[DONE]`, a finish reason or its
    final usage."""
    reasoning, content, finish, usage, done = [], [], None, None, False
    kind, data = "message", []
    for line in raw.decode().split("\n") + [""]:
        line = line.rstrip("\r")
        if line == "":
            if data and not done:
                payload = "\n".join(data)
                if kind == "error":
                    return None, json.loads(payload)
                if payload.strip() == "[DONE]":
                    done = True
                else:
                    chunk = json.loads(payload)
                    choices = chunk.get("choices") or []
                    for choice in choices:
                        delta = choice.get("delta") or {}
                        reasoning.append(delta.get("reasoning_content") or "")
                        content.append(delta.get("content") or "")
                        finish = choice.get("finish_reason") or finish
                    if not choices:
                        usage = chunk.get("usage") or usage
            kind, data = "message", []
        elif line.startswith(":"):
            continue
        else:
            field, _, value = line.partition(":")
            value = value[1:] if value.startswith(" ") else value
            if field == "event":
                kind = value
            elif field == "data":
                data.append(value)
    for missing, what in ((not done, "[DONE]"), (finish is None, "a finish reason"), (usage is None, "its final usage")):
        if missing:
            return None, {"error": {"message": f"the stream ended without {what}", "type": "client"}}
    message = {"role": "assistant", "reasoning_content": "".join(reasoning), "content": "".join(content)}
    return {"choices": [{"message": message, "finish_reason": finish}], "usage": usage}, None


class Node:
    def __init__(self, base: str, token: str, weights: str, model: str):
        self.base, self.token, self.weights, self.model = base, token, weights, model

    def chat(self, text: str, max_tokens: int, temperature: float = 0.0) -> dict:
        """One request, as the gateway sends it: a stream with its usage (the only
        answer the node gives), read whole and joined."""
        body = {
            "model": self.model,
            "messages": [{"role": "user", "content": text}],
            "max_completion_tokens": max_tokens,
            "temperature": temperature,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        began = time.time()
        status, raw = request(
            "POST",
            f"{self.base}/v1/chat/completions",
            self.token,
            body,
            {"X-Eidola-Weights-Sha256": self.weights},
        )
        seconds = time.time() - began
        out = {"status": status, "seconds": round(seconds, 3)}
        if status != 200:
            try:
                out["error"] = json.loads(raw)
            except ValueError:
                out["error"] = {"raw": raw[:2000].decode(errors="replace")}
            return out
        v, error = read_stream(raw)
        if error is not None:
            out.update(status=None, error=error)
            return out
        choice = v["choices"][0]
        usage = v["usage"]
        out.update(
            reasoning=choice["message"]["reasoning_content"],
            content=choice["message"]["content"],
            finish=choice["finish_reason"],
            prompt_tokens=usage["prompt_tokens"],
            completion_tokens=usage["completion_tokens"],
        )
        return out


def holds(text: str, answers: list[str]) -> bool:
    t = text.lower()
    return any(re.search(rf"(?<![\w]){re.escape(a)}(?![\w])", t) for a in answers)


class Memory(threading.Thread):
    """The device's memory, sampled every half second."""

    def __init__(self):
        super().__init__(daemon=True)
        self.peak, self.total, self.samples, self.stop = 0, 0, 0, threading.Event()

    def run(self):
        while not self.stop.is_set():
            try:
                out = subprocess.run(
                    ["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader,nounits", "-i", "0"],
                    capture_output=True, text=True, timeout=10,
                ).stdout.strip()
                used, total = (int(x) for x in out.split(","))
                self.peak, self.total = max(self.peak, used), total
                self.samples += 1
            except (OSError, ValueError, subprocess.TimeoutExpired):
                pass
            self.stop.wait(0.5)


def from_log(path: Path) -> dict:
    text = path.read_text(errors="replace") if path.exists() else ""
    found: dict = {}
    for key in ("kv_blocks", "state_buffers", "host_kv_blocks", "host_state_buffers", "draft_tokens", "scratch"):
        m = re.search(rf"\b{key}=(\d+)", text)
        if m:
            found[key] = int(m.group(1))
    m = re.search(r"\bprofile=\"?(\w+)", text)
    if m:
        found["profile"] = m.group(1)
    serial_line = next(
        (line.strip() for line in text.splitlines() if "Qwen4 serves with the serial DeltaNet recurrence throughout" in line),
        None,
    )
    found["serial_fallback"] = serial_line is not None
    if serial_line is not None:
        found["serial_fallback_line"] = serial_line
    return found


def cmd_check(args) -> int:
    prefix, values = deployment_env(Path(args.config), args.set or [])
    get = lambda n: values[prefix + n]
    model, weights = get("MODEL_ID"), args.weights or get("WEIGHTS_SHA256")
    seats = int(get("MAX_SEQS"))
    burst = args.burst or seats
    checks, result = [], {"deployment": {k[len(prefix):]: v for k, v in values.items() if k.startswith(prefix)}}

    def check(what: str, ok: bool, detail="") -> None:
        checks.append({"check": what, "ok": bool(ok), "detail": detail})
        log(f"{'ok    ' if ok else 'FAILED'} {what} {detail}")

    result["ready_seconds"] = round(wait_ready(args.base, args.pid, args.ready_seconds), 1)
    node = Node(args.base, args.token, weights, model)
    status, raw = request("GET", f"{args.base}/v1/engine/info", args.token)
    info = json.loads(raw) if status == 200 else {}
    result["info"] = info
    check("the info endpoint answers", status == 200, status)
    check("the executor is CUDA", info.get("executor") == "cuda", info.get("executor"))
    cc = (info.get("device") or {}).get("compute_capability", "")
    check("the device is compute capability 10", cc.startswith("10."), cc)

    health = []
    for text, answers in HEALTH:
        r = node.chat(text, args.max_tokens)
        r["prompt"] = text
        health.append(r)
        ok = r["status"] == 200 and r.get("finish") == "stop" and holds(r.get("content", ""), answers)
        check(f"health: {text[:40]}", ok, repr(r.get("content", r.get("error")))[:200])
    result["health"] = health

    with concurrent.futures.ThreadPoolExecutor(len(EVAL)) as pool:
        answers = list(pool.map(lambda item: node.chat(item[0] + " Give the answer only.", args.max_tokens), EVAL))
    scored = []
    for (q, want), r in zip(EVAL, answers):
        r.update(prompt=q, right=r["status"] == 200 and holds(r.get("content", ""), want))
        scored.append(r)
    right = sum(r["right"] for r in scored)
    result["eval"] = {"items": scored, "right": right, "of": len(EVAL)}
    check("every eval request is answered", all(r["status"] == 200 for r in scored))
    check(f"the eval scores at least {args.eval_floor}", right >= args.eval_floor * len(EVAL), f"{right}/{len(EVAL)}")

    memory = Memory()
    memory.start()
    long = PASSAGE * 22
    began = time.time()
    with concurrent.futures.ThreadPoolExecutor(burst) as pool:
        runs = list(pool.map(lambda i: node.chat(f"Note {i}. {long}\nSummarise the passage in one sentence.", 64), range(burst)))
    memory.stop.set()
    memory.join()
    status, _ = request("GET", f"{args.base}/healthz", None, timeout=10)
    answered = [r for r in runs if r["status"] == 200 and r.get("completion_tokens", 0) > 0]
    result["burst"] = {
        "requests": burst,
        "answered": len(answered),
        "seconds": round(time.time() - began, 1),
        "prompt_tokens": sorted({r.get("prompt_tokens", 0) for r in answered})[-1:] or [0],
        "errors": [r.get("error") for r in runs if r["status"] != 200][:5],
        "device_memory_peak_mib": memory.peak,
        "device_memory_total_mib": memory.total,
        "memory_samples": memory.samples,
    }
    check(f"all {burst} burst requests are answered", len(answered) == burst, f"{len(answered)}/{burst}")
    check("the node is healthy after the burst", status == 200 and alive(args.pid), status)
    check("the device's memory was sampled", memory.samples > 0, memory.samples)
    check("the device stayed within its memory", memory.peak <= memory.total, f"{memory.peak}/{memory.total} MiB")

    pools = from_log(Path(args.log))
    result["pools"] = pools
    check("the node logged its pools and step scratch bound", "kv_blocks" in pools and "scratch" in pools, pools)
    block = int(get("KV_BLOCK_SIZE"))
    step_tokens = int(values.get(prefix + "MAX_BATCHED_TOKENS", "64"))
    prefill_chunk = int(values.get(prefix + "MAX_PREFILL_CHUNK", "64"))
    expects_hybrid = block >= 2 and (64 % block == 0) and step_tokens >= 64 and prefill_chunk >= 64
    result["expects_hybrid"] = expects_hybrid
    if expects_hybrid:
        check(
            "the node did not fall back to serial DeltaNet",
            not pools["serial_fallback"],
            pools.get("serial_fallback_line", ""),
        )
    if "kv_blocks" in pools:
        result["kv_positions"] = pools["kv_blocks"] * block
    result["checks"] = checks
    Path(args.out).write_text(json.dumps(result, indent=1) + "\n")
    failed = [c["check"] for c in checks if not c["ok"]]
    log(f"{len(checks) - len(failed)}/{len(checks)} checks passed; {args.out}")
    return 1 if failed else 0


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    e = sub.add_parser("env")
    e.add_argument("--config", required=True)
    e.add_argument("--set", action="append")
    c = sub.add_parser("check")
    c.add_argument("--config", required=True)
    c.add_argument("--set", action="append")
    c.add_argument("--base", required=True)
    c.add_argument("--token", required=True)
    c.add_argument("--weights", help="the weights hash, if not the config's")
    c.add_argument("--log", required=True)
    c.add_argument("--out", required=True)
    c.add_argument("--pid", type=int)
    c.add_argument("--burst", type=int)
    c.add_argument("--max-tokens", type=int, default=4096)
    c.add_argument("--eval-floor", type=float, default=0.8)
    c.add_argument("--ready-seconds", type=float, default=1800)
    args = p.parse_args()
    return cmd_env(args) if args.command == "env" else cmd_check(args)


if __name__ == "__main__":
    sys.exit(main())
