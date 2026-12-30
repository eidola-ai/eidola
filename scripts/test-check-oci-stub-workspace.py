#!/usr/bin/env python3
"""Exercise the rehearsal's orchestration with a fake Docker CLI; no network."""

import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

SCRIPT = Path(__file__).with_name("check-oci-stub-workspace.sh")
STUB = SCRIPT.parent.parent / "oci" / "stub-workspace.sh"


class RehearsalTests(unittest.TestCase):
    def run_rehearsal(self, fail=False, stub_step="RUN stub-workspace\n"):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "scripts").mkdir()
            shutil.copy(SCRIPT, root / "scripts" / SCRIPT.name)
            (root / "crates/example").mkdir(parents=True)
            for name in ("Cargo.toml", "Cargo.lock", "rust-toolchain.toml", "crates/example/Cargo.toml"):
                (root / name).write_text("# stub fixture\n")
            for name, image in (("one", "stagex/rust:1"), ("two", "rust:2")):
                directory = root / "oci" / name
                directory.mkdir(parents=True)
                (directory / "Containerfile").write_text(
                    f"FROM {image}\nCOPY --parents crates/*/Cargo.toml /src/\n"
                    "COPY --chmod=0755 oci/stub-workspace.sh /usr/local/bin/stub-workspace\n"
                    f"{stub_step}RUN cargo fetch --locked\n"
                )
            shutil.copy(STUB, root / "oci" / STUB.name)
            (root / "oci/kernels").mkdir(parents=True)
            (root / "oci/kernels/Containerfile").write_text(
                "FROM nix AS eval\nRUN nix-instantiate /src\nFROM eval AS build\nRUN nix-build /src\n"
            )
            bin_dir = root / "bin"
            bin_dir.mkdir()
            docker = bin_dir / "docker"
            docker.write_text('''#!/usr/bin/env python3
import json, os, pathlib, sys
args = sys.argv[1:]
with open(os.environ["DOCKER_LOG"], "a") as log:
    log.write(json.dumps(args) + "\\n")
if args == ["volume", "create"]:
    print("disposable-downloads")
elif args[0] == "run":
    source = pathlib.Path(args[args.index("-v") + 1].removesuffix(":/src"))
    assert (source / "crates/example/src/lib.rs").is_file(), "stub not generated"
    assert args[-2:] == ["fetch", "--locked"]
    if os.environ.get("FAIL_FETCH") == "1":
        sys.exit(1)
elif args[:2] == ["buildx", "build"]:
    assert args[args.index("--target") + 1] == "eval"
elif args != ["volume", "rm", "disposable-downloads"]:
    raise AssertionError(args)
''')
            docker.chmod(0o755)
            env = {**os.environ, "PATH": f"{bin_dir}:{os.environ['PATH']}",
                   "DOCKER_LOG": str(root / "docker.log"), "FAIL_FETCH": str(int(fail))}
            result = subprocess.run(["bash", str(root / "scripts" / SCRIPT.name)],
                                    env=env, capture_output=True, text=True)
            calls = [json.loads(line) for line in (root / "docker.log").read_text().splitlines()]
            return result, calls

    def test_each_image_resolves_fresh_sources_using_one_disposable_download_cache(self):
        result, calls = self.run_rehearsal()
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        runs = [c for c in calls if c[0] == "run"]
        self.assertEqual(len(runs), 2)
        self.assertEqual([c[-3] for c in runs], ["stagex/rust:1", "rust:2"])
        self.assertNotEqual(runs[0][runs[0].index("-v") + 1], runs[1][runs[1].index("-v") + 1])
        for call in runs:
            self.assertEqual(call[call.index("--mount") + 1],
                             "type=volume,source=disposable-downloads,target=/cargo")
            self.assertEqual(call[call.index("--env") + 1], "CARGO_HOME=/cargo")
        self.assertEqual(calls[0], ["volume", "create"])
        self.assertEqual(calls[-1], ["volume", "rm", "disposable-downloads"])
        self.assertEqual(len([c for c in calls if c[:2] == ["buildx", "build"]]), 1)

    def test_failed_fetch_is_not_hidden_and_download_volume_is_removed(self):
        result, calls = self.run_rehearsal(fail=True)
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(len([c for c in calls if c[0] == "run"]), 2)
        self.assertEqual(calls[-1], ["volume", "rm", "disposable-downloads"])

    def test_an_image_that_does_not_stub_is_an_error(self):
        result, calls = self.run_rehearsal(stub_step="")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("does not stub", result.stderr)
        self.assertEqual([c for c in calls if c[0] == "run"], [])

    def test_the_stubs_cover_libraries_binaries_and_build_scripts(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifests = {
                "plain": "[package]\n",
                "binary": "[[bin]]\n",
                "script": "[target.'cfg(unix)'.build-dependencies]\n",
            }
            (root / "Cargo.toml").write_text("[workspace]\n")
            for name, manifest in manifests.items():
                (root / "crates" / name).mkdir(parents=True)
                (root / "crates" / name / "Cargo.toml").write_text(manifest)
            subprocess.run([str(STUB)], cwd=root, check=True)
            stubs = sorted(str(p.relative_to(root)) for p in root.rglob("*.rs"))
            self.assertEqual(stubs, [
                "crates/binary/src/lib.rs", "crates/binary/src/main.rs", "crates/plain/src/lib.rs",
                "crates/script/build.rs", "crates/script/src/lib.rs",
            ])


if __name__ == "__main__":
    unittest.main()
