#!/usr/bin/env python3
"""Exercise development orchestration without a daemon, model or real account."""
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parent.parent


class Development(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        (self.root / "scripts").mkdir()
        (self.root / "bin").mkdir()
        (self.root / "models/qwen").mkdir(parents=True)
        for name in ["dev.sh", "dev-credit.sh"]:
            shutil.copy(ROOT / "scripts" / name, self.root / "scripts" / name)
        shutil.copy(ROOT / "models/qwen/qwen3.5-2b.toml", self.root / "models/qwen")
        self.executable("scripts/dev-postgres-tls.sh", "#!/bin/sh\nmkdir -p .dev-certs/postgres\nprintf 'test root' > .dev-certs/postgres/ca.pem\n")
        (self.root / "scripts/weights-hash.py").write_text("import sys\nassert sys.argv[1] == 'download'\n")
        # Behave like Compose's already-resolved config, including a secret
        # with shell metacharacters. The script must preserve it as data.
        self.config = {"services": {
            "gateway": {"environment": {
                "CREDENTIAL_MASTER_KEY": "0" * 64,
                "ENGINE_TOKEN": "dev-token",
                "BIND_ADDR": "0.0.0.0:8080",
                "OTEL_EXPORTER_OTLP_HEADERS": "literal'$(touch injected);$foo",
            }},
            "billing-server": {"environment": {
                "STRIPE_API_KEY": "",
            }},
            "engine": {"volumes": [{"source": str(self.root / "weights"), "target": "/weights"}]},
        }}
        self.executable("bin/docker", '''#!/usr/bin/env python3
import json, os, sys
args = sys.argv[1:]
body = sys.stdin.read() if "psql" in args and "-tAc" not in args else ""
with open("calls.jsonl", "a") as f:
    f.write(json.dumps({"args": args, "body": body, "upstream": os.environ.get("SHIM_UPSTREAM_URL")}) + "\\n")
if args[-3:] == ["config", "--format", "json"]:
    print(open("resolved.json").read())
if "-tAc" in args: print("1")
if "--print-secret" in args: print("whsec_test")
if "--print-secret" in args and not all(
    ["--profile", profile] in [args[i:i+2] for i in range(len(args)-1)]
    for profile in ("billing", "stripe")
):
    sys.exit("no such service: billing-server")
if os.environ.get("FAIL_ENGINE") and "up" in args and "engine-shim" in args:
    sys.exit(1)
''')
        self.env = {**os.environ, "PATH": str(self.root / "bin") + os.pathsep + os.environ["PATH"]}
        self.env.pop("STRIPE_API_KEY", None)

    def executable(self, name, text):
        path = self.root / name
        path.write_text(text)
        path.chmod(0o755)

    def start(self, mode):
        (self.root / "resolved.json").write_text(json.dumps(self.config))
        result = subprocess.run(["bash", "scripts/dev.sh", mode], cwd=self.root, env=self.env, text=True, capture_output=True)
        calls = [json.loads(line) for line in (self.root / "calls.jsonl").read_text().splitlines()]
        return result, calls

    def test_container_and_host_networks_and_mode_changes(self):
        for mode, url, upstream in [
            ("--container", "https://engine-shim:8443", "http://gateway:8080"),
            ("--host", "https://localhost:8453", "http://host.docker.internal:8080"),
        ]:
            with self.subTest(mode=mode):
                (self.root / "calls.jsonl").write_text("")
                result, calls = self.start(mode)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertIn("Local CPU stack is running", result.stdout)
                self.assertTrue(any("url=" + url in c["args"] for c in calls))
                starts = [c for c in calls if "up" in c["args"]]
                self.assertEqual(starts[-1]["upstream"], upstream)
                self.assertTrue(all("--wait" in c["args"] for c in starts))
                self.assertEqual("gateway" in starts[-1]["args"], mode == "--container")
                self.assertIn("billing-server", starts[-1]["args"])
                self.assertTrue(any("stop" in c["args"] and "billing-worker" in c["args"] for c in calls))
                if mode == "--host":
                    self.assertTrue(any(c["args"][-2:] == ["stop", "gateway"] for c in calls))
                self.assertEqual((self.root / ".env.local").stat().st_mode & 0o777, 0o600)
                value = subprocess.check_output(["bash", "-c", 'source .env.local; printf %s "$OTEL_EXPORTER_OTLP_HEADERS"'], cwd=self.root, text=True)
                self.assertEqual(value, self.config["services"]["gateway"]["environment"]["OTEL_EXPORTER_OTLP_HEADERS"])
                self.assertFalse((self.root / "injected").exists())

    def test_stripe_is_read_from_resolved_dotenv(self):
        self.config["services"]["billing-server"]["environment"]["STRIPE_API_KEY"] = "sk_test_fixture"
        result, calls = self.start("--container")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertTrue(any("--print-secret" in c["args"] for c in calls))
        self.assertTrue(any("up" in c["args"] and "billing-worker" in c["args"] for c in calls))

    def test_failed_engine_never_announces_readiness_or_starts_gateway(self):
        self.env["FAIL_ENGINE"] = "1"
        result, calls = self.start("--container")
        self.assertNotEqual(result.returncode, 0)
        self.assertNotIn("Local CPU stack is running", result.stdout)
        self.assertFalse(any("up" in c["args"] and "gateway" in c["args"] for c in calls))

    def test_credit_arguments_are_rejected_before_docker(self):
        for account, credits in [("not-a-uuid", "1"), ("a" * 8 + "-aaaa-aaaa-aaaa-" + "a" * 12, "-1")]:
            result = subprocess.run(["bash", "scripts/dev-credit.sh", account, credits], cwd=self.root, env=self.env, capture_output=True)
            self.assertNotEqual(result.returncode, 0)
        self.assertFalse((self.root / "calls.jsonl").exists())


class ComposeContract(unittest.TestCase):
    def test_cpu_service_and_mock_identity_match_the_catalog_and_router(self):
        import tomllib
        config = json.loads(subprocess.check_output(
            ["docker", "compose", "--profile", "*", "config", "--format", "json"], cwd=ROOT
        ))
        catalog = tomllib.loads((ROOT / "models/qwen/qwen3.5-2b.toml").read_text())
        engine = config["services"]["engine"]
        gateway = config["services"]["gateway"]
        shim = config["services"]["engine-shim"]
        self.assertEqual(engine["environment"]["MODEL_ID"], catalog["sha256"])
        self.assertEqual(engine["environment"]["WEIGHTS_SHA256"], catalog["sha256"])
        self.assertEqual(engine["environment"]["GATEWAY_TOKEN"], gateway["environment"]["ENGINE_TOKEN"])
        self.assertEqual(engine["environment"]["WEIGHTS_STORAGE"], "dev-writable")
        self.assertEqual(engine["environment"]["EXECUTOR"], "cpu")
        self.assertEqual(int(engine["environment"]["MAX_MODEL_LEN"]), catalog["capabilities"]["context_length"])
        self.assertNotIn("platform", engine)
        self.assertNotIn("platform", gateway)
        self.assertEqual(engine["image"], gateway["image"])
        self.assertFalse(engine.get("ports"))
        health = config["services"]["postgres"]["healthcheck"]["test"]
        self.assertEqual(health[1], "psql")
        self.assertIn("sslmode=verify-full", health[2])
        local = (ROOT / "crates/eidola-server-gateway/src/engine_router/local.rs").read_text()
        self.assertIn('"' + shim["environment"]["DEV_MEASUREMENT"] + '"', local)
        self.assertIn('"' + shim["environment"]["DEV_HOST_DATA"] + '"', local)
        self.assertEqual(gateway["command"], ["local-gateway"])

    @unittest.skipUnless(importlib.util.find_spec("cryptography"), "needs the cryptography package")
    def test_billing_server_signs_for_the_authority_the_gateway_trusts(self):
        from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
        from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat
        config = json.loads(subprocess.check_output(
            ["docker", "compose", "--profile", "*", "config", "--format", "json"], cwd=ROOT,
            env={k: v for k, v in os.environ.items() if k not in ("ISSUANCE_SIGNING_KEY", "ISSUANCE_AUTHORITY_KEYS", "BILLING_BASE_URL")},
        ))
        billing = config["services"]["billing-server"]
        gateway = config["services"]["gateway"]
        seed = bytes.fromhex(billing["environment"]["ISSUANCE_SIGNING_KEY"])
        public = Ed25519PrivateKey.from_private_bytes(seed).public_key().public_bytes(Encoding.Raw, PublicFormat.Raw)
        self.assertEqual(gateway["environment"]["ISSUANCE_AUTHORITY_KEYS"], public.hex())
        published = billing["ports"][0]
        self.assertEqual(gateway["environment"]["BILLING_BASE_URL"], f"http://localhost:{published['published']}")
        self.assertNotIn("STRIPE_API_KEY", gateway["environment"])
        self.assertNotIn("profiles", billing)


if __name__ == "__main__":
    unittest.main()
