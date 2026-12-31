#!/usr/bin/env python3
"""Exercise the real supervisor and update coordinator with inexpensive workers."""

import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import tempfile
import time
import unittest

ROOT = Path(__file__).resolve().parent.parent
SUPERVISOR = ROOT / "scripts/manifest-client-jobs.py"

WORKER = r'''#!/usr/bin/env python3
import json, os, signal, subprocess, sys, time
from pathlib import Path
args = sys.argv[1:]
name = args[args.index("--targets") + 1]
out = Path(args[args.index("--output") + 1])
def event(kind):
    with open(os.environ["EVENTS"], "a") as f:
        f.write(json.dumps([kind, name, time.monotonic(), os.getpid()]) + "\n")
event("start")
mode = os.environ.get("MODE", "success")
if mode in ("fail", "cancel"):
    if name == "linux-arm64":
        # A descendant that refuses TERM must not survive cancellation.
        child = subprocess.Popen([sys.executable, "-I", "-c", "import signal,time; signal.signal(signal.SIGTERM, signal.SIG_IGN); time.sleep(30)"])
        Path(os.environ["CHILD_PID"]).write_text(str(child.pid))
        Path(os.environ["EIDOLA_MANIFEST_JOB_DIR"], "linux-arm64.cid").write_text("a" * 64)
    if mode == "fail" and name == "linux-amd64":
        time.sleep(0.5)
        sys.exit(17)
    time.sleep(30)
else:
    time.sleep(0.6 if name in ("macos", "linux") else 0.25)
if mode != "missing":
    out.write_text(json.dumps({"schema_version": 6, "artifacts": {name: {}}}))
event("end")
'''


class Supervisor(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="manifest-jobs-test.")
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        shutil.copy(SUPERVISOR, self.root)
        worker = self.root / "artifact-manifest.sh"
        worker.write_text(WORKER)
        worker.chmod(0o755)
        self.work = self.root / "work"
        self.work.mkdir()
        self.env = {**os.environ, "EVENTS": str(self.root / "events"), "CHILD_PID": str(self.root / "child")}
        docker = self.root / "docker"
        docker.write_text('#!/bin/sh\nprintf "%s\\n" "$*" >> "$DOCKER_CALLS"\n')
        docker.chmod(0o755)
        self.env.update(PATH=str(self.root) + os.pathsep + os.environ["PATH"], DOCKER_CALLS=str(self.root / "docker-calls"))

    def command(self, jobs=2, host="Darwin"):
        return ["python3", "-I", str(self.root / SUPERVISOR.name), "--work-dir", str(self.work),
                "--host-os", host, "--docker-jobs", str(jobs)]

    def events(self):
        return [json.loads(line) for line in (self.root / "events").read_text().splitlines()]

    def test_bounded_pool_overlaps_native_and_refills_without_waiting_for_it(self):
        result = subprocess.run(self.command(), env=self.env, capture_output=True, text=True, timeout=15)
        self.assertEqual(result.returncode, 0, result.stderr)
        active = set()
        max_docker = 0
        overlap = False
        for kind, name, _, _ in self.events():
            if kind == "start":
                active.add(name)
            else:
                active.remove(name)
            docker = len(active - {"macos"})
            self.assertLessEqual(docker, 2)
            max_docker = max(max_docker, docker)
            overlap |= "macos" in active and "cli" in active
        self.assertEqual(max_docker, 2)
        self.assertTrue(overlap)
        timings = json.loads((self.work / "timings.json").read_text())
        self.assertEqual(set(timings), {"macos", "linux-amd64", "linux-arm64", "cli", "mobile"})
        for name, timing in timings.items():
            self.assertEqual(timing["exit_code"], 0)
            self.assertGreater(timing["seconds"], 0)
            self.assertTrue((self.work / f"{name}.json").exists())
            self.assertTrue((self.work / f"{name}.log").exists())

    def test_one_docker_slot_and_linux_native_job(self):
        result = subprocess.run(self.command(jobs=1, host="Linux"), env=self.env, capture_output=True, text=True, timeout=15)
        self.assertEqual(result.returncode, 0, result.stderr)
        active = set()
        for kind, name, _, _ in self.events():
            if kind == "start":
                active.add(name)
            else:
                active.remove(name)
            self.assertLessEqual(len(active - {"linux"}), 1)
        self.assertEqual({e[1] for e in self.events()}, {"linux", "cli", "mobile"})

    def assert_stopped(self):
        for kind, _, _, pid in self.events():
            if kind == "start":
                with self.assertRaises(ProcessLookupError):
                    os.kill(pid, 0)
        child = int((self.root / "child").read_text())
        # Linux may retain an orphan zombie until PID 1 reaps it; it cannot
        # execute work. macOS normally reaps it before this check.
        state = subprocess.run(["ps", "-o", "stat=", "-p", str(child)], capture_output=True, text=True).stdout.strip()
        self.assertTrue(not state or state.startswith("Z"), state)
        self.assertIn("rm -f " + "a" * 64, (self.root / "docker-calls").read_text())

    def test_failure_stops_siblings_and_does_not_start_pending_jobs(self):
        result = subprocess.run(self.command(), env={**self.env, "MODE": "fail"}, capture_output=True, text=True, timeout=15)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("linux-amd64 failed (exit 17)", result.stderr)
        self.assertFalse({"cli", "mobile"} & {e[1] for e in self.events()})
        self.assert_stopped()

    def test_term_cleans_process_groups_and_owned_container(self):
        process = subprocess.Popen(self.command(), env={**self.env, "MODE": "cancel"}, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        self.addCleanup(lambda: process.poll() is None and process.kill())
        deadline = time.monotonic() + 10
        while not (self.root / "child").exists() and time.monotonic() < deadline:
            time.sleep(0.05)
        self.assertTrue((self.root / "child").exists())
        process.send_signal(signal.SIGTERM)
        _, stderr = process.communicate(timeout=15)
        self.assertNotEqual(process.returncode, 0)
        self.assertIn("received signal", stderr)
        self.assert_stopped()

    def test_missing_partial_is_failure(self):
        result = subprocess.run(self.command(), env={**self.env, "MODE": "missing"}, capture_output=True, text=True, timeout=15)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("produced no partial manifest", result.stderr)


# Only expensive build/measurement helpers are replaced. The production
# coordinator, worker dispatch, schema predicates, carry-over, composition,
# completeness guard and subprocess supervisor all run unchanged.
BUILD_STUBS = r'''
event() { printf '%s\n' "$*" >> "$REPO_ROOT/events"; }
release_fields() { cat "$REPO_ROOT/release-fields.json"; }
ensure_builder() { event builder; }
build_metadata() {
  case "$TARGETS" in
    server-engine*) event engine ;;
    server) test -f "$ENGINE_ENCLAVES_FILE"; event gateway ;;
    *)
      test -f "$SERVER_ENCLAVE_FILE"
      event "cli builder=$BUILDER_NAME selected=$BUILDER_SELECTED ensure=$ENSURE_BUILDER push=$PUSH_MODE settings=${BUILDX_SET_ARGS[*]}"
      if [[ "${FAIL_CLIENT:-}" == cli ]]; then return 19; fi
      ;;
  esac
}
stamp_engine_configs() { event stamp-engine; }
measure_engine_enclaves() { echo '{}' > "$ENGINE_ENCLAVES_FILE"; event engine-pins; }
stamp_config_digests() { event stamp-gateway; }
compute_measurements() { jq 'del(.schema_version)' "$REPO_ROOT/enclave.json"; }
client() {
  test -s "$SERVER_ENCLAVE_FILE"
  event "$1"
  if [[ "${WAIT_CLIENT:-}" == 1 ]]; then
    echo "$$" > "$REPO_ROOT/$1.pid"
    sleep 30
  fi
  sleep 0.2
}
build_macos_artifacts() { client macos; }
build_linux_gui_artifact() { client linux; }
run_linux_nix_container() { client "linux-$1"; }
build_mobile_artifacts() { client mobile; }
extract_static_cli() { :; }
rows() {
  jq --argjson schema "$MANIFEST_SCHEMA_VERSION" --arg pattern "$1" \
    '{schema_version: $schema, artifacts: (.artifacts | with_entries(select(.key | test($pattern))))}' "$REPO_ROOT/expected.json"
}
print_oci_partial_for_targets() { rows "^eidola-($(IFS='|'; echo "$*"))$"; }
print_static_cli_manifest() { rows "^eidola-cli-linux-static-${STATIC_CLI_ARCH}$"; }
print_macos_manifest() { rows '^eidola-gui-macos-'; }
print_linux_gui_manifest() { rows '^eidola-gui-linux-(nix|deb)-amd64$'; }
print_linux_deb_manifest() { rows '^eidola-gui-linux-deb-arm64$'; }
print_mobile_manifest() {
  if [[ "${OMIT_MOBILE:-}" == 1 ]]; then rows '^nothing$'; else rows '^eidola-mobile-'; fi
}
'''


class Coordinator(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="manifest-update-test.")
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        (self.root / "scripts").mkdir()
        (self.root / "releases/trust").mkdir(parents=True)
        (self.root / "tmp").mkdir()
        (self.root / "bin").mkdir()
        source = (ROOT / "scripts/artifact-manifest.sh").read_text()
        source = source.replace('\ncase "$COMMAND" in\n', BUILD_STUBS + '\ncase "$COMMAND" in\n')
        script = self.root / "scripts/artifact-manifest.sh"
        script.write_text(source)
        script.chmod(0o755)
        shutil.copy(SUPERVISOR, self.root / "scripts")
        fixtures = ROOT / "scripts/fixtures"
        # The fixture for the schema the script emits today, so the
        # composition is held to the artifact set that schema requires.
        emitted = re.search(r"^MANIFEST_SCHEMA_VERSION=(\d+)$", source, re.M).group(1)
        shutil.copy(fixtures / f"manifest-determinism/good-schema-{emitted}-emitted.json", self.root / "expected.json")
        (self.root / "releases").mkdir(exist_ok=True)
        shutil.copy(ROOT / "releases/artifacts.json", self.root / "releases")
        shutil.copy(fixtures / "manifest-composition/release-fields.json", self.root / "release-fields.json")
        shutil.copy(fixtures / "manifest-composition/server-enclave.json", self.root / "enclave.json")
        shutil.copy(self.root / "expected.json", self.root / "artifact-manifest.json")
        uname = self.root / "bin/uname"
        uname.write_text('#!/bin/sh\nif [ "$1" = -s ]; then echo "$TEST_HOST"; else echo x86_64; fi\n')
        uname.chmod(0o755)
        # Exercise the stock macOS Bash 3.2 as well as CI's Linux Bash.
        (self.root / "bin/bash").symlink_to("/bin/bash")
        subprocess.run(["git", "init", "-q", str(self.root)], check=True)
        self.env = {**os.environ, "TMPDIR": str(self.root / "tmp"), "TEST_HOST": "Darwin",
                    "PATH": str(self.root / "bin") + os.pathsep + os.environ["PATH"]}

    def run_update(self, *flags, **env):
        return subprocess.run(["bash", "scripts/artifact-manifest.sh", "update", "--ensure-builder",
                               "--builder", "test-builder", "--push", "--set", "*.args.TEST=literal value", *flags],
                              cwd=self.root, env={**self.env, **env}, capture_output=True, text=True, timeout=20)

    def test_trust_order_and_byte_identical_composition_on_both_hosts(self):
        for host in ("Darwin", "Linux"):
            with self.subTest(host=host):
                (self.root / "events").write_text("")
                for name in ("server-enclave.json", "engine-enclaves.json"):
                    (self.root / "releases/trust" / name).unlink(missing_ok=True)
                result = self.run_update(TEST_HOST=host)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertEqual((self.root / "artifact-manifest.json").read_bytes(), (self.root / "expected.json").read_bytes())
                events = (self.root / "events").read_text().splitlines()
                self.assertEqual(events[:6], ["builder", "engine", "stamp-engine", "engine-pins", "gateway", "stamp-gateway"])
                self.assertEqual(events.count("builder"), 1)
                self.assertIn("cli builder=test-builder selected=1 ensure=0 push=1 settings=*.args.TEST=literal value", events)
                self.assertEqual(set(events[6:]) - {e for e in events if e.startswith("cli ")},
                                 {"macos", "linux-amd64", "linux-arm64", "mobile"} if host == "Darwin" else {"linux", "mobile"})
                self.assertIn("all client artifacts", result.stderr)

    def test_only_a_host_that_built_every_row_reports_a_reproduction(self):
        digest = hashlib.sha256((self.root / "expected.json").read_bytes()).hexdigest()
        result = self.run_update("--complete")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn(f"Manifest SHA-256: {digest}\n", result.stdout)

        result = self.run_update(TEST_HOST="Linux")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertNotIn("Manifest SHA-256", result.stdout)
        self.assertIn("Not a full reproduction", result.stderr)

        # Refused before anything is built.
        (self.root / "events").write_text("")
        result = self.run_update("--complete", TEST_HOST="Linux")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("only a macOS host", result.stderr)
        self.assertEqual((self.root / "events").read_text(), "")

    def test_worker_failure_preserves_existing_manifest(self):
        before = (self.root / "artifact-manifest.json").read_bytes()
        result = self.run_update(FAIL_CLIENT="cli")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("cli failed (exit 19)", result.stderr)
        self.assertEqual((self.root / "artifact-manifest.json").read_bytes(), before)
        self.assertNotIn("timing: total", result.stderr)

    def test_incomplete_composition_preserves_existing_manifest(self):
        before = (self.root / "artifact-manifest.json").read_bytes()
        result = self.run_update(OMIT_MOBILE="1")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("missing:", result.stderr)
        self.assertEqual((self.root / "artifact-manifest.json").read_bytes(), before)

    def test_parent_term_reaches_workers_and_preserves_manifest(self):
        before = (self.root / "artifact-manifest.json").read_bytes()
        process = subprocess.Popen(["bash", "scripts/artifact-manifest.sh", "update"], cwd=self.root,
                                   env={**self.env, "WAIT_CLIENT": "1"}, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        self.addCleanup(lambda: process.poll() is None and process.kill())
        deadline = time.monotonic() + 10
        while len(list(self.root.glob("*.pid"))) < 3 and time.monotonic() < deadline:
            time.sleep(0.05)
        self.assertEqual(len(list(self.root.glob("*.pid"))), 3)
        process.send_signal(signal.SIGTERM)
        process.communicate(timeout=15)
        self.assertEqual(process.returncode, 143)
        for path in self.root.glob("*.pid"):
            with self.assertRaises(ProcessLookupError):
                os.kill(int(path.read_text()), 0)
        self.assertEqual((self.root / "artifact-manifest.json").read_bytes(), before)

    def test_explicit_builder_is_selected_without_initializing_it(self):
        original = self.root / "scripts/original-artifact-manifest.sh"
        shutil.copy(ROOT / "scripts/artifact-manifest.sh", original)
        docker = self.root / "bin/docker"
        docker.write_text('#!/bin/sh\nprintf "%s\\n" "$@" > docker-args\n')
        docker.chmod(0o755)
        result = subprocess.run(["bash", str(original), "build", "--targets", "cli", "--builder", "selected-builder"],
                                cwd=self.root, env=self.env, capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        args = (self.root / "docker-args").read_text().splitlines()
        self.assertEqual(args[:3], ["buildx", "bake", "cli"])
        self.assertEqual(args[args.index("--builder") + 1], "selected-builder")


if __name__ == "__main__":
    unittest.main()
