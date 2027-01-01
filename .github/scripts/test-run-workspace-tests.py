#!/usr/bin/env python3
"""Selection, execution and real Linux input-isolation regressions."""

import contextlib
import importlib.util
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

SCRIPT = Path(__file__).with_name("run-workspace-tests.py")
spec = importlib.util.spec_from_file_location("runner", SCRIPT)
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)


class SelectionTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name).resolve()
        self.target = self.root / "target"
        (self.target / "debug/deps").mkdir(parents=True)
        self.packages, self.artifacts = [], []
        self.package("common")
        self.package("eidola-engine-model")
        self.package("eidola-engine", ["common", "eidola-engine-model"])
        self.package("app", ["common"])
        for p in self.packages:
            self.artifact(p["name"])
            self.artifact(p["name"], test=True)

    def package(self, name, deps=()):
        directory = self.root / "crates" / name
        directory.mkdir(parents=True)
        (directory / "src").mkdir()
        (directory / "src/lib.rs").write_text("// source\n")
        self.packages.append({
            "id": name, "name": name, "manifest_path": str(directory / "Cargo.toml"),
            "targets": [{"kind": ["lib"]}],
            "dependencies": [{"name": dep, "path": str(self.root / "crates" / dep)} for dep in deps],
        })

    def artifact(self, name, test=False, extra=()):
        stem = name.replace("-", "_") + ("-test" if test else "-lib")
        binary = self.target / "debug/deps" / stem
        files = [str(binary)] if test else [str(binary.with_name("lib" + stem + ".rlib"))]
        inputs = [f"crates/{name}/src/lib.rs", *extra]
        depfile = binary.with_suffix(".d")
        depfile.write_text(f"{binary}: " + " ".join(p.replace(" ", "\\ ") for p in inputs) + "\n")
        artifact = {"reason": "compiler-artifact", "package_id": name,
                    "manifest_path": str(self.root / "crates" / name / "Cargo.toml"),
                    "profile": {"test": test}, "executable": str(binary) if test else None,
                    "filenames": files, "target": {"name": name, "kind": ["lib"]}}
        self.artifacts.append(artifact)
        return artifact, depfile

    def metadata(self):
        return {"workspace_root": str(self.root), "target_directory": str(self.target),
                "packages": self.packages, "workspace_members": [p["id"] for p in self.packages]}

    def plan(self, paths, full=False):
        return runner.engine_plan(self.metadata(), self.artifacts, paths, full)

    def selected(self, paths):
        return {pid for pid, p in self.plan(paths).items() if p["run"]}

    def test_path_closure_includes_fixture_addition_deletion_and_reverse_dependents(self):
        self.assertEqual(self.selected(["crates/eidola-engine-model/new-fixture.json"]),
                         {"eidola-engine", "eidola-engine-model"})
        self.assertEqual(self.selected(["crates/common/deleted-fixture.json"]), {"eidola-engine"})
        self.assertFalse(self.selected(["crates/app/src/lib.rs"]))

    def test_optional_target_dev_build_and_renamed_edges(self):
        edge = self.packages[2]["dependencies"][0]
        for kind in (None, "dev", "build"):
            edge.update(kind=kind, name="alias", rename="local_common", optional=True, target="cfg(windows)")
            self.assertEqual(self.selected(["crates/common/data.json"]), {"eidola-engine"})

    def test_external_compile_inputs_select_automatically(self):
        self.artifact("eidola-engine-model", test=True, extra=["external/with space.json"])
        self.assertEqual(self.selected(["external/with space.json"]), {"eidola-engine-model"})
        self.artifact("eidola-engine-model", extra=["external/library.json"])
        self.assertEqual(self.selected(["external/library.json"]), {"eidola-engine", "eidola-engine-model"})

    def test_dependency_unit_tests_do_not_infect_consumers(self):
        self.artifact("common", test=True, extra=["deploy/engine/pin.json"])
        self.assertFalse(self.selected(["deploy/engine/pin.json"]))
        self.artifact("common", extra=["deploy/engine/pin.json"])
        self.assertEqual(self.selected(["deploy/engine/pin.json"]), {"eidola-engine"})

    def test_changed_symlink_and_resolved_compile_input(self):
        (self.root / "external").mkdir()
        (self.root / "external/real").write_text("fixture")
        (self.root / "external/link").symlink_to("real")
        self.artifact("eidola-engine-model", test=True, extra=["external/link"])
        for name in ("real", "link"):
            self.assertIn("eidola-engine-model", self.selected([f"external/{name}"]))

    def test_missing_malformed_and_unsupported_dep_info_run_the_suite(self):
        _, depfile = self.artifact("eidola-engine-model", test=True)
        for value in (None, "", "garbage", "test: file\\name", "test: $input", "test: #input"):
            with self.subTest(value=value):
                if value is None:
                    depfile.unlink()
                else:
                    depfile.write_text(value)
                self.assertTrue(self.plan(["unrelated.json"])["eidola-engine-model"]["run"])

    def test_workspace_build_scripts_and_proc_macros_disable_selection(self):
        for kind in ("custom-build", "proc-macro"):
            self.packages[0]["targets"] = [{"kind": [kind]}]
            self.assertEqual(self.selected(["unrelated.json"]), {"eidola-engine"})

    def test_global_changes_and_full_runs(self):
        for path in ("Cargo.lock", "crates/deleted/Cargo.toml", "rust-toolchain.toml",
                     ".cargo/config.toml", ".github/workflows/rust-checks.yml"):
            self.assertEqual(self.selected([path]), {"eidola-engine", "eidola-engine-model"})
        self.assertTrue(all(p["run"] for p in self.plan([], full=True).values()))

    def test_manifest_rotation_does_not_select_engine_suites(self):
        self.artifact("common", test=True, extra=["deploy/engine/a/tinfoil-config.yml"])
        self.assertFalse(self.selected(["artifact-manifest.json", "releases/trust/server-enclave.json",
                                       "deploy/gateway/tinfoil-config.yml", "deploy/engine/a/tinfoil-config.yml"]))

    def test_unexecuted_binary_does_not_require_unavailable_dep_info(self):
        artifact = {**self.artifacts[2], "target": {"name": "server", "kind": ["bin"]},
                    "filenames": [str(self.target / "debug/server")],
                    "executable": str(self.target / "debug/server"), "profile": {"test": False}}
        self.artifacts.append(artifact)
        self.assertFalse(self.selected(["unrelated.json"]))

    def test_unrelated_stale_dep_info_is_not_read(self):
        (self.target / "debug/deps/eidola_engine_model-stale.d").write_text("x: unrelated.json\n")
        self.assertFalse(self.selected(["unrelated.json"]))

    def test_invalid_graph_cannot_silently_skip(self):
        self.packages[2]["dependencies"][0]["path"] = "/outside"
        with self.assertRaises(KeyError):
            self.plan(["unrelated.json"])

    def test_execution_runs_ordinary_and_policy_tests_and_aggregates_failures(self):
        self.package("eidola-engine-cuda")
        policy, _ = self.artifact("eidola-engine-cuda", test=True)
        policy["target"]["name"] = "deepseek_staged_release"
        plan = self.plan(["unrelated.json"])
        ran = []

        def run(command, **kwargs):
            ran.append(command)
            if command[0] == "cargo":
                return subprocess.CompletedProcess(command, 1)
            self.assertEqual(kwargs["cwd"], self.root / "crates" / next(
                a["package_id"] for a in self.artifacts if a.get("executable") == command[0]))
            return subprocess.CompletedProcess(command, 1 if "common-test" in command[0] else 0)

        # Expected failures must not emit real GitHub Actions annotations.
        with contextlib.redirect_stdout(io.StringIO()), patch.object(runner.subprocess, "run", side_effect=run):
            self.assertEqual(runner.execute(self.metadata(), self.artifacts, plan), 1)
        self.assertEqual(len(ran), 4)  # common, app, policy audit, doctests
        self.assertFalse(any(command[0] == "bwrap" for command in ran))
        self.assertEqual(ran[-1], ["cargo", "test", "--doc"])

    def test_selected_and_full_engine_runs_use_identical_isolation(self):
        commands = []
        for plan in (self.plan(["crates/eidola-engine-model/src/lib.rs"]), self.plan([], full=True)):
            with patch.object(runner.subprocess, "run", side_effect=lambda c, **kw:
                              (commands.append(c) or subprocess.CompletedProcess(c, 0))):
                self.assertEqual(runner.execute(self.metadata(), self.artifacts, plan), 0)
        self.assertEqual(commands[:len(commands)//2], commands[len(commands)//2:])
        self.assertEqual(sum(c[0] == "bwrap" for c in commands), 4)

    def test_executables_run_concurrently_longest_first_with_grouped_output(self):
        self.package("eidola-engine-cuda")
        self.artifact("eidola-engine-cuda", test=True)
        plan = self.plan([], full=True)
        lock, running, peak, order = threading.Lock(), [0], [0], []

        def run(command, **kwargs):
            if command[0] == "cargo":
                return subprocess.CompletedProcess(command, 0)
            executable = command[-1]
            with lock:
                order.append(Path(executable).name)
                running[0] += 1
                peak[0] = max(peak[0], running[0])
            # No final newline: the group must still close.
            kwargs["stdout"].write(f"output of {Path(executable).name}".encode())
            time.sleep(0.05)
            with lock:
                running[0] -= 1
            return subprocess.CompletedProcess(command, 0)

        out = io.StringIO()
        with patch.object(runner.subprocess, "run", side_effect=run), \
                patch.object(runner, "SLOW_FIRST", (("app", "app"),)):
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(runner.execute(self.metadata(), self.artifacts, plan, jobs=1), 0)
            self.assertEqual(order, ["app-test", "eidola_engine_model-test", "eidola_engine-test",
                                     "eidola_engine_cuda-test", "common-test"])
            order.clear()
            with contextlib.redirect_stdout(out):
                self.assertEqual(runner.execute(self.metadata(), self.artifacts, plan, jobs=3), 0)
        self.assertEqual(peak[0], 3)
        self.assertEqual(sorted(order), sorted(["app-test", "eidola_engine_model-test", "eidola_engine-test",
                                                "eidola_engine_cuda-test", "common-test"]))
        # Each executable's output sits alone inside its own closed group.
        lines = out.getvalue().splitlines()
        outputs = [i for i, line in enumerate(lines) if line.startswith("output of ")]
        self.assertEqual(len(outputs), 5)
        for i in outputs:
            name = lines[i].removeprefix("output of ").removesuffix("-test").replace("_", "-")
            self.assertTrue(lines[i - 1].startswith(f"::group::{name} / "), lines[i - 1:i + 2])
            self.assertEqual(lines[i + 1], "::endgroup::")

    def test_a_hung_executable_is_killed_and_its_output_kept(self):
        plan = self.plan(["unrelated.json"])
        real = subprocess.run

        def run(command, **kwargs):
            if command[0] == "cargo":
                return subprocess.CompletedProcess(command, 0)
            if "common-test" not in command[0]:
                return subprocess.CompletedProcess(command, 0)
            return real([sys.executable, "-c",
                         "import time; print('test stuck ...', flush=True); time.sleep(60)"], **kwargs)

        out, start = io.StringIO(), time.monotonic()
        with contextlib.redirect_stdout(out), patch.object(runner, "SUITE_LIMIT", 3), \
                patch.object(runner.subprocess, "run", side_effect=run):
            self.assertEqual(runner.execute(self.metadata(), self.artifacts, plan), 1)
        self.assertLess(time.monotonic() - start, 30)
        self.assertIn("test stuck ...", out.getvalue())
        self.assertIn("common / common was killed after 3 seconds", out.getvalue())

    def test_no_executables_fails(self):
        with self.assertRaisesRegex(ValueError, "no test executables"):
            runner.execute(self.metadata(), [], {})


class SandboxTests(unittest.TestCase):
    def setUp(self):
        if sys.platform != "linux" or shutil.which("bwrap") is None:
            if os.environ.get("EIDOLA_REQUIRE_TEST_SANDBOX"):
                self.fail("Linux and bubblewrap are required in CI")
            self.skipTest("requires Linux and bubblewrap (mandatory in workspace CI)")
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name).resolve()
        self.package = self.root / "repo/crates/engine"
        self.dependency = self.root / "repo/crates/dep"
        self.target = self.root / "repo/target"
        self.package.mkdir(parents=True)
        self.dependency.mkdir(parents=True)
        self.target.mkdir()
        (self.package / "allowed").write_text("own")
        (self.dependency / "allowed").write_text("dep")
        self.hidden = self.root / "repo/unrelated.json"
        self.hidden.write_text("hidden")
        (self.package / "alias").symlink_to(self.hidden)
        (self.target / "other-artifact").write_text("hidden")

    def command(self, body):
        executable = self.target / "test-bin"
        executable.write_text("#!/bin/sh\nset -eu\n" + body + "\n")
        executable.chmod(0o755)
        command = runner.sandbox_command([self.package, self.dependency], self.package, executable, self.target)
        return subprocess.run(command, capture_output=True, text=True)

    def test_real_view_has_inputs_scratch_compiler_and_correct_cwd(self):
        source = self.package / "main.cc"
        source.write_text("int main() { return 0; }\n")
        out = self.target / "tmp/compiled"
        result = self.command(f'''[ "$PWD" = '{self.package}' ]
[ "$(cat allowed)" = own ]
[ "$(cat ../dep/allowed)" = dep ]
echo scratch > /tmp/scratch
c++ '{source}' -o '{out}'
'{out}'
''')
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertFalse(out.exists(), "scratch must be private to this test process")

    def test_real_view_denies_sibling_root_build_tree_symlink_and_host_process_aliases(self):
        result = self.command(f'''! cat '{self.hidden}'
! cat alias
! cat '{self.target}/other-artifact'
! cat /proc/1/root'{self.hidden}'
! echo changed > allowed
[ ! -e '{self.hidden}' ]
''')
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual((self.package / "allowed").read_text(), "own")
        # Directory enumeration sees only the allowed packages, not a view of
        # all repository files whose contents happen to be unreadable.
        result = self.command('find ../.. -type f')
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertNotIn("unrelated.json", result.stdout)
        self.assertNotIn("other-artifact", result.stdout)


if __name__ == "__main__":
    unittest.main()
