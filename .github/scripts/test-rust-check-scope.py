#!/usr/bin/env python3
"""Check that OCI input scoping cannot skip its manifest-only rehearsals."""
import importlib.util
from pathlib import Path
import subprocess
import sys
import unittest

SCRIPT = Path(__file__).with_name("rust-check-scope.py")
spec = importlib.util.spec_from_file_location("scope", SCRIPT)
scope = importlib.util.module_from_spec(spec)
spec.loader.exec_module(scope)


class ScopeTests(unittest.TestCase):
    def test_oci_inputs(self):
        for path in ("Cargo.toml", "Cargo.lock", "crates/new/Cargo.toml",
                     "rust-toolchain.toml", ".cargo/config.toml", ".dockerignore",
                     "oci/new/Containerfile", "oci/stub-workspace.sh", "crates/eidola-engine-kernels/nix/default.nix",
                     "crates/eidola-engine-kernels/csrc/new.h", "crates/eidola-engine-kernels/src/lib.rs",
                     "scripts/check-oci-stub-workspace.sh", "scripts/test-check-oci-stub-workspace.py",
                     ".github/scripts/run-workspace-tests.py", ".github/workflows/rust-checks.yml"):
            with self.subTest(path=path):
                self.assertTrue(scope.plan([path])["oci"])

    def test_source_and_manifest_rotations_do_not_rehearse_oci(self):
        for path in ("crates/eidola-gui/src/main.rs", "releases/trust/server-enclave.json",
                     "artifact-manifest.json", "deploy/engine/a/tinfoil-config.yml", "docs/README.md"):
            self.assertFalse(scope.plan([path])["oci"])

    def test_full_and_markdown(self):
        self.assertEqual(scope.plan([], full=True), {"oci": True, "markdown": True})
        self.assertTrue(scope.plan(["crates/a/AGENTS.md"])["markdown"])
        self.assertTrue(scope.plan([".rumdl.toml"])["markdown"])
        for path in ("crates/devtools/Cargo.toml", "crates/devtools/Cargo.lock", "rust-toolchain.toml"):
            with self.subTest(path=path):
                self.assertTrue(scope.plan([path])["markdown"])
        self.assertFalse(scope.plan(["crates/a/lib.rs"])["markdown"])

    def test_cli_nul_paths_and_full(self):
        result = subprocess.run([sys.executable, "-I", str(SCRIPT)],
                                input=b"docs/with\nnewline.md\0docs/with spaces.md\0", capture_output=True, check=True)
        self.assertIn(b"markdown=true\n", result.stdout)
        result = subprocess.run([sys.executable, "-I", str(SCRIPT), "--full"], capture_output=True, check=True)
        self.assertIn(b"oci=true\n", result.stdout)


if __name__ == "__main__":
    unittest.main()
