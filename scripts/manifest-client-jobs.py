#!/usr/bin/env python3
"""Run independent manifest clients after their shared trust inputs are written.

One native Nix build overlaps a bounded pool of Docker builds. Each worker is
a fresh artifact-manifest.sh process, so its shell globals and output files
cannot race. Process groups and container IDs belong only to this invocation.
"""

import argparse
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import time


def positive_int(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return number


def client_jobs(host_os, linux_arm64, mobile):
    # Start the long Linux builds first. Native Nix has its own slot and
    # does not consume the Docker VM's memory budget.
    if host_os == "Darwin":
        jobs = [("macos", "native"), ("linux-amd64", "docker")]
        if linux_arm64:
            jobs.append(("linux-arm64", "docker"))
    else:
        jobs = [("linux", "native")]
    jobs.append(("cli", "docker"))
    if mobile:
        jobs.append(("mobile", "docker"))
    return jobs


def stop_jobs(running, work_dir):
    for process, _, _, _ in running.values():
        # Reap exited leaders first: Darwin can return EPERM when a group
        # contains only an unreaped zombie, masking the original failure.
        process.poll()
        try:
            os.killpg(process.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
    # docker run's client can exit before its container. Remove only the
    # containers whose IDs these workers wrote, never shared buildx builders.
    for cid_file in work_dir.glob("*/linux-*.cid"):
        cid = cid_file.read_text().strip()
        if re.fullmatch(r"[0-9a-f]{64}", cid):
            try:
                subprocess.run(
                    ["docker", "rm", "-f", cid], check=False,
                    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=10,
                )
            except (OSError, subprocess.TimeoutExpired):
                print(f"warning: could not remove manifest container {cid}", file=sys.stderr)
    deadline = time.monotonic() + 3
    while any(p.poll() is None for p, _, _, _ in running.values()) and time.monotonic() < deadline:
        time.sleep(0.05)
    for process, _, _, log in running.values():
        # Also kill descendants if their shell has already exited.
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        process.wait()
        log.close()


def run_jobs(script, jobs, work_dir, docker_jobs, worker_args):
    pending = list(jobs)
    running = {}
    timings = {}
    old_handlers = {}

    def interrupted(signum, _frame):
        raise InterruptedError(f"received signal {signum}")

    for sig in (signal.SIGINT, signal.SIGTERM):
        old_handlers[sig] = signal.signal(sig, interrupted)
    try:
        while pending or running:
            # Observe failures before filling any newly vacant slots.
            for name, (process, pool, started, log) in list(running.items()):
                status = process.poll()
                if status is None:
                    continue
                elapsed = time.monotonic() - started
                timings[name] = {"seconds": round(elapsed, 3), "exit_code": status}
                print(f"timing: {name:34s} {int(elapsed) // 60:3d}m{int(elapsed) % 60:02d}s", file=sys.stderr, flush=True)
                if status != 0:
                    raise RuntimeError(f"{name} failed (exit {status}); see {work_dir / (name + '.log')}")
                partial = work_dir / f"{name}.json"
                if not partial.is_file():
                    raise RuntimeError(f"{name} produced no partial manifest; see {work_dir / (name + '.log')}")
                log.close()
                del running[name]
            for name, pool in list(pending):
                limit = 1 if pool == "native" else docker_jobs
                if sum(p == pool for _, p, _, _ in running.values()) >= limit:
                    continue
                job_dir = work_dir / name
                job_dir.mkdir()
                log_path = work_dir / f"{name}.log"
                log = log_path.open("wb")
                env = {**os.environ, "TMPDIR": str(job_dir), "EIDOLA_MANIFEST_JOB_DIR": str(job_dir)}
                command = [
                    str(script), "_update-client", "--targets", name,
                    "--output", str(work_dir / f"{name}.json"),
                    "--metadata-file", str(job_dir / "metadata.json"), *worker_args,
                ]
                try:
                    process = subprocess.Popen(command, env=env, stdout=log, stderr=log, start_new_session=True)
                except BaseException:
                    log.close()
                    raise
                running[name] = (process, pool, time.monotonic(), log)
                pending.remove((name, pool))
                print(f"Building {name}; log: {log_path}", file=sys.stderr, flush=True)
            if running:
                time.sleep(0.1)
    finally:
        # Ignore repeated signals while cleaning up our process groups.
        for sig in old_handlers:
            signal.signal(sig, signal.SIG_IGN)
        stop_jobs(running, work_dir)
        (work_dir / "timings.json").write_text(json.dumps(timings, indent=2, sort_keys=True) + "\n")
        for sig, handler in old_handlers.items():
            signal.signal(sig, handler)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work-dir", required=True, type=Path)
    parser.add_argument("--docker-jobs", type=positive_int, default=2)
    parser.add_argument("--host-os", choices=["Darwin", "Linux"], required=True)
    parser.add_argument("--linux-arm64", action="store_true")
    parser.add_argument("--mobile", action="store_true")
    parser.add_argument("worker_args", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    worker_args = args.worker_args
    if worker_args[:1] == ["--"]:
        worker_args = worker_args[1:]
    script = Path(__file__).resolve().with_name("artifact-manifest.sh")
    try:
        run_jobs(script, client_jobs(args.host_os, args.linux_arm64, args.mobile), args.work_dir.resolve(), args.docker_jobs, worker_args)
    except (RuntimeError, OSError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
