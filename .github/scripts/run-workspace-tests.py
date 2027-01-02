#!/usr/bin/env python3
"""Reuse the full Cargo test build, selecting only the expensive engine suites.

Ordinary tests and doctests always run. Engine tests run when their Cargo path
closure or rustc dep-info inputs change. All declared path edges are included
(optional, target-specific, build and dev), deliberately over-selecting.
Dependency packages contribute library dep-info, not their unrelated unit tests.

Runtime repository reads are enforced by bubblewrap: an engine test can see only
its own package and that same path closure. System tools/libraries, its executable
and fresh scratch directories are also available. This view applies on full runs
too. Embed exceptional cross-package fixtures with include_str!/include_bytes!
to let rustc track them. Never add an unenforced external-input map.

No workspace build scripts or proc macros currently occur in engine closures.
If added, run that suite on every PR: arbitrary compile-time filesystem reads
cannot be inferred soundly from rerun-if-changed. Missing/unrecognized dep-info
also runs the suite. A sandbox setup failure fails the job, never runs unconfined.

Test executables run concurrently, `--jobs` at a time (default: the usable CPUs),
longest first. Each one's output is printed as one group when it exits. One that
outlasts SUITE_LIMIT is killed and fails: its output, printed then, names the
test that hung, which the job's own limit would discard.
"""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor

ENGINES = frozenset((
    "eidola-engine", "eidola-engine-model", "eidola-engine-chat",
    "eidola-engine-image",
    "eidola-engine-cpu", "eidola-engine-kernels", "eidola-engine-cuda",
    "eidola-server-engine",
))
# This cheap repository policy audit intentionally scans all sources/manifests
# and invokes Cargo. It is ALWAYS run, outside the selective engine suites.
ALWAYS = {("eidola-engine-cuda", "deepseek_staged_release")}
# The suites that took longest on CI, longest first, start before every other
# suite: the job takes at least as long as its longest suite, so that one must
# not start last. Only the order depends on this list.
SLOW_FIRST = (
    ("eidola-engine-cuda", "qwen4_host"),
    ("eidola-engine-cuda", "deepseek_host"),
    ("eidola-engine-cuda", "qwen4_whole"),
    ("eidola-engine-cuda", "qwen_host"),
    ("eidola-engine-kernels", "deepseek_gemm_tc_host"),
    ("eidola-app-core", "chat_path"),
    ("eidola-server-engine", "live_memory"),
    ("eidola-engine-cpu", "qwen4_engine"),
    ("eidola-server-engine", "prepare_memory"),
    ("eidola-engine-cpu", "qwen_engine"),
)


# Seconds. About three times what the longest suite takes on CI.
SUITE_LIMIT = 45 * 60


def global_change(path):
    return (Path(path).name in ("Cargo.toml", "Cargo.lock")
            or path.startswith((".github/", ".cargo/", "rust-toolchain")))


def workspace(metadata):
    root = Path(metadata["workspace_root"]).resolve()
    packages = {p["id"]: p for p in metadata["packages"] if p["id"] in metadata["workspace_members"]}
    directories = {Path(p["manifest_path"]).parent.resolve(): pid for pid, p in packages.items()}
    if len(directories) != len(packages):
        raise ValueError("duplicate package directories")
    for directory in directories:
        if directory == root or not directory.is_relative_to(root):
            raise ValueError(f"expected packages below workspace root: {directory}")
    graph = {}
    for pid, package in packages.items():
        graph[pid] = set()
        for dep in package["dependencies"]:
            if dep.get("path"):
                # Match paths, not names: dependency aliases must retain edges.
                graph[pid].add(directories[Path(dep["path"]).resolve()])
    return root, packages, graph


def closure(graph, start):
    result, pending = set(), [start]
    while pending:
        pid = pending.pop()
        if pid not in result:
            result.add(pid)
            pending.extend(graph[pid] - result)
    return result


def dep_info(artifact):
    """Read rustc's first Makefile rule, beside this exact build's artifact.

    Accept the ordinary format and escaped spaces emitted by rustc. Unusual
    Makefile syntax/filenames fail closed instead of guessing how to unescape.
    No globbing: stale .d files from other builds cannot affect selection.
    """
    candidates = set()
    for filename in artifact["filenames"]:
        path = Path(filename)
        if path.suffix in (".rlib", ".rmeta", ".so", ".dylib", ".a"):
            candidates.add(path.with_name(path.stem.removeprefix("lib") + ".d"))
        elif str(path) == artifact.get("executable"):
            candidates.add(path.with_suffix(".d"))
    existing = sorted(p for p in candidates if p.is_file())
    if len(existing) != 1:
        raise ValueError(f"expected one dep-info file for {artifact['target']['name']}: {existing}")
    lines = existing[0].read_text().splitlines()
    if any(line and not line.startswith("#") and ":" not in line for line in lines):
        raise ValueError(f"unsupported multiline dep-info: {existing[0]}")
    line = lines[0]
    _, separator, rhs = line.partition(": ")
    if not separator or not rhs:
        raise ValueError(f"unrecognized dep-info: {existing[0]}")
    # Rustc escapes spaces with backslashes, but other Make metacharacters have
    # changed representation across compiler versions. Prefer a full test run.
    sentinel = "\0"
    rhs = rhs.replace("\\ ", sentinel)
    if any(c in rhs for c in "\\#$\t\r\n:"):
        raise ValueError(f"unsupported dep-info escaping: {existing[0]}")
    paths = [Path(word.replace(sentinel, " ")) for word in rhs.split(" ") if word]
    if not paths:
        raise ValueError(f"empty dep-info: {existing[0]}")
    return paths


def engine_plan(metadata, artifacts, changed, full=False):
    root, packages, graph = workspace(metadata)
    builds = {}
    for artifact in artifacts:
        if artifact.get("reason") == "compiler-artifact" and artifact["package_id"] in packages:
            builds.setdefault(artifact["package_id"], []).append(artifact)
    result = {}
    for pid, package in packages.items():
        if package["name"] not in ENGINES:
            continue
        deps = closure(graph, pid)
        directories = sorted(Path(packages[d]["manifest_path"]).parent.resolve() for d in deps)
        reason = "full run" if full or any(global_change(p) for p in changed) else None
        if reason is None:
            try:
                inputs = set()
                for dep in deps:
                    if any(set(t["kind"]) & {"custom-build", "proc-macro"} for t in packages[dep]["targets"]):
                        raise ValueError(f"{packages[dep]['name']} has a build script or proc macro")
                    # Only executed test units and linked libraries contribute
                    # inputs. Cargo also emits ordinary binaries for integration
                    # tests, but this runner does not expose those at runtime.
                    # Their unhashed executable paths have no adjacent .d file.
                    units = [a for a in builds.get(dep, []) if (
                        a["profile"]["test"] and dep == pid
                    ) or (
                        not a["profile"]["test"] and set(a["target"]["kind"]) &
                        {"lib", "rlib", "dylib", "cdylib", "staticlib"}
                    )]
                    if not units:
                        # Optional/target-specific dependencies might not be
                        # built. Their directories still select the consumer.
                        continue
                    for unit in units:
                        for path in dep_info(unit):
                            path = root / path
                            inputs.add(Path(os.path.abspath(path)))
                            inputs.add(path.resolve())
                if not builds.get(pid):
                    raise ValueError("no build artifacts for engine package")
                for path in changed:
                    absolute = root / path
                    if absolute in inputs or absolute.resolve() in inputs or any(
                        absolute.is_relative_to(directory) for directory in directories
                    ):
                        reason = f"changed input: {path}"
                        break
            except (OSError, ValueError, IndexError, KeyError, TypeError) as error:
                reason = f"conservative full suite: {error}"
        result[pid] = {"run": reason is not None, "reason": reason or "no changed inputs",
                       "directories": directories}
    return result


def sandbox_command(directories, directory, executable, target):
    # Start with an empty filesystem, rather than masking a checkout in a bind
    # of /. That avoids aliases through HOME, /tmp, /proc/<host-pid>/root, .git,
    # the build tree and symlinks. This is input isolation, not a security policy
    # for hostile tests: system files and the host network remain available.
    command = ["bwrap", "--unshare-pid", "--unshare-ipc", "--die-with-parent", "--new-session"]
    for system in ("/usr", "/etc", "/bin", "/sbin", "/lib", "/lib64"):
        path = Path(system)
        if path.is_symlink():
            command += ["--symlink", os.readlink(path), system]
        elif path.exists():
            command += ["--ro-bind", system, system]
    command += ["--proc", "/proc", "--dev", "/dev", "--tmpfs", "/tmp",
                "--dir", "/var", "--symlink", "/tmp", "/var/tmp",
                "--dir", "/home/test", "--setenv", "HOME", "/home/test",
                "--setenv", "TMPDIR", "/tmp", "--setenv", "PATH", "/usr/bin:/bin",
                "--dir", str(target / "tmp")]
    for path in directories:
        command += ["--ro-bind", str(path), str(path)]
    command += ["--ro-bind", str(executable), str(executable),
                "--chdir", str(directory), str(executable)]
    return command


def usable_cpus():
    try:
        return len(os.sched_getaffinity(0))
    except AttributeError:
        return os.cpu_count() or 1


class MemoryPeak:
    """Sample the host's memory in use (RAM and swap) while the suites run."""

    def __init__(self, interval=2.0):
        self.peak, self.interval = None, interval
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self.sample, daemon=True)

    def __enter__(self):
        if Path("/proc/meminfo").is_file():
            self.thread.start()
        return self

    def __exit__(self, *exc):
        self.stop.set()
        if self.thread.is_alive():
            self.thread.join()

    def sample(self):
        while True:
            try:
                info = {}
                for line in Path("/proc/meminfo").read_text().splitlines():
                    key, _, value = line.partition(":")
                    info[key] = int(value.split()[0]) * 1024
                used = (info["MemTotal"] - info["MemAvailable"]
                        + info.get("SwapTotal", 0) - info.get("SwapFree", 0))
                self.peak = max(self.peak or 0, used)
            except (OSError, ValueError, KeyError, IndexError):
                return
            if self.stop.wait(self.interval):
                return


def execute(metadata, artifacts, plan, summary=None, jobs=1):
    packages = {p["id"]: p for p in metadata["packages"]}
    tests = [a for a in artifacts if a.get("reason") == "compiler-artifact"
             and a["profile"]["test"] and a.get("executable")]
    if not tests:
        raise ValueError("the workspace test build produced no test executables")
    missing = set(plan) - {a["package_id"] for a in tests}
    if missing:
        raise ValueError(f"engine packages without test executables: {sorted(missing)}")
    runs = []
    for artifact in tests:
        pid = artifact["package_id"]
        name = packages[pid]["name"]
        key = (name, artifact["target"]["name"])
        label = f"{name} / {artifact['target']['name']}"
        engine = plan.get(pid) if key not in ALWAYS else None
        if engine and not engine["run"]:
            print(f"Skip {label}: {engine['reason']}", flush=True)
            continue
        directory = Path(artifact["manifest_path"]).parent
        executable = Path(artifact["executable"])
        command = (sandbox_command(engine["directories"], directory, executable,
                                   Path(metadata["target_directory"]))
                   if engine else [str(executable)])
        rank = (SLOW_FIRST.index(key) if key in SLOW_FIRST
                else len(SLOW_FIRST) + (0 if name in ENGINES else 1))
        runs.append((rank, label, command, directory))
    # A stable sort: within a rank, suites keep Cargo's order.
    runs.sort(key=lambda run: run[0])
    failed, lock = [], threading.Lock()

    def run(entry):
        _, label, command, directory = entry
        start = time.monotonic()
        with tempfile.TemporaryFile() as log:
            try:
                status = subprocess.run(command, cwd=directory, stdin=subprocess.DEVNULL,
                                        stdout=log, stderr=subprocess.STDOUT,
                                        timeout=SUITE_LIMIT).returncode
            except subprocess.TimeoutExpired:
                log.write(f"\n{label} was killed after {SUITE_LIMIT} seconds\n".encode())
                status = 1
            except OSError as error:
                log.write(f"Could not run {label}: {error}\n".encode())
                status = 1
            elapsed = time.monotonic() - start
            log.seek(0)
            with lock:
                print(f"::group::{label} ({elapsed:.1f}s{', FAILED' if status else ''})",
                      flush=True)
                output = log.read().decode(errors="replace")
                # Workflow commands are read only at the start of a line.
                sys.stdout.write(output if not output or output.endswith("\n") else output + "\n")
                print("::endgroup::", flush=True)
                if summary:
                    with open(summary, "a") as out:
                        out.write(f"{label}: {elapsed:.1f}s{' (FAILED)' if status else ''}\n")
                if status:
                    failed.append(label)

    start = time.monotonic()
    with MemoryPeak() as memory, ThreadPoolExecutor(max_workers=max(1, jobs)) as pool:
        list(pool.map(run, runs))
    report = f"{len(runs)} test executables, {max(1, jobs)} at a time: {time.monotonic() - start:.1f}s"
    if memory.peak is not None:
        report += f", peak memory in use {memory.peak / 2**30:.1f} GiB"
    print(report, flush=True)
    if summary:
        with open(summary, "a") as out:
            out.write(report + "\n")
    # Preserve the full workspace doctest pass, including when a binary fails.
    if subprocess.run(["cargo", "test", "--doc"]).returncode:
        failed.append("workspace doctests")
    for label in sorted(failed):
        print(f"::error::test executable failed: {label}")
    return int(bool(failed))


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--artifacts", required=True, type=Path)
    parser.add_argument("--base", help="PR base commit; omitted for full push/promotion runs")
    parser.add_argument("--plan-only", action="store_true")
    parser.add_argument("--jobs", type=int, default=usable_cpus(),
                        help="test executables to run at once (default: the usable CPUs)")
    args = parser.parse_args()
    metadata = json.loads(subprocess.check_output(
        ["cargo", "metadata", "--no-deps", "--format-version", "1", "--locked"], text=True))
    artifacts = [json.loads(line) for line in args.artifacts.read_text().splitlines()]
    changed = [] if not args.base else [os.fsdecode(p) for p in subprocess.check_output(
        ["git", "diff", "--name-only", "--no-renames", "-z", args.base, "HEAD"]).split(b"\0") if p]
    plan = engine_plan(metadata, artifacts, changed, full=not args.base)
    for pid, decision in plan.items():
        print(f"{pid}: {'RUN' if decision['run'] else 'SKIP'}: {decision['reason']}", flush=True)
    if args.plan_only:
        return 0
    return execute(metadata, artifacts, plan, os.environ.get("GITHUB_STEP_SUMMARY"), args.jobs)


if __name__ == "__main__":
    sys.exit(main())
