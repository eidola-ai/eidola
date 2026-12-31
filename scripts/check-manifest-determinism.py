#!/usr/bin/env python3
"""Enforce that `artifact-manifest.json` can never record a key-dependent value.

The manifest is the one document anyone can regenerate byte-identically from
source on a machine that holds no keys, and `release-tool` refuses to attest a
release whose published manifest differs from the committed one. Apple envelope
material (the signed installable's hash, the detached signature bundle's hash,
the Team ID, the signing identifier, the notarization ticket) belongs one layer
up, in the human attestation, which is signed and already non-deterministic
(docs/verification.md, docs/trust-root.md).

  0. The file is one document, and one every reader agrees on: no repeated
     members (parsers keep the last and drop the rest, so a file with two
     `artifacts` members would be checked as one reading and signed as the
     whole bytes) and no NaN or Infinity (Python accepts them, JSON has no such
     literal, and the client's parser refuses the whole document).
  1. The document's envelope and every artifact entry carry exactly the fields
     they are allowed: determinism dies to any unvalidated field, not only to
     key-shaped ones. The envelope's release fields, which the next release's
     tool reads instead of this tree, are held to their exact shapes.
  2. No key anywhere in the document names signing material.

The other half, that no signing job feeds the job composing the manifest, is
`crates/release-tool/tests/artifact_manifest_ancestry.rs`.

With no arguments the committed manifest is checked, and then the fixtures: every
`bad-*.json` must be refused and every `good-*.json` accepted.

Usage: scripts/check-manifest-determinism.py [--manifest PATH]
"""

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FIXTURES = ROOT / "scripts/fixtures/manifest-determinism"

# The client reads `schema_version` as a u64.
U64_MAX = 2**64 - 1
SIGNING = re.compile("sign|notar|ticket|team|cert|staple|apple", re.IGNORECASE)
ALLOWED = {
    "oci": ["digest", "platform", "type"],
    "nix": ["archiveSha256", "narHash", "platform", "type"],
    "file": ["platform", "sha256", "type"],
    "bundle": ["digest", "files", "platform", "sha256", "type"],
}
BUNDLE_FILE = ["path", "sha256", "size"]
HEX64 = re.compile("^sha256:[0-9a-f]{64}$")
SHA256_HEX = re.compile("^[0-9a-f]{64}$")
COMMIT_HEX = re.compile("^[0-9a-f]{40}$")
FINAL_VERSION = re.compile("^(0|[1-9][0-9]*)[.](0|[1-9][0-9]*)[.](0|[1-9][0-9]*)$")


def keyset(violations, who, obj, want):
    if sorted(obj) != sorted(want):
        violations.append(
            "{}: allows exactly {} — found {}".format(
                who, ", ".join(sorted(want)), ", ".join(sorted(obj)) or "nothing"
            )
        )


def walk_keys(node, out):
    if isinstance(node, dict):
        for key, value in node.items():
            out.add(key)
            walk_keys(value, out)
    elif isinstance(node, list):
        for item in node:
            walk_keys(item, out)


def check_bundle(name, entry, violations):
    # The nested listing is held to exact key sets like every other level,
    # and its digest to the contract definition of one: the sha256sum line
    # of every file, in path order, hashed together
    # (mobile/shell-contract.md, Bundle digest). A digest that is not that
    # function is a row every client refuses, so the gate refuses it first.
    files = entry.get("files")
    if not isinstance(files, list) or not files:
        violations.append("artifacts.{}.files: not a non-empty list".format(name))
        return
    lines = []
    for i, item in enumerate(files):
        where = "artifacts.{}.files[{}]".format(name, i)
        if not isinstance(item, dict):
            violations.append("{}: not an object".format(where))
            return
        keyset(violations, where, item, BUNDLE_FILE)
        sha = item.get("sha256")
        path = item.get("path")
        if not isinstance(sha, str) or not HEX64.match(sha) or not isinstance(path, str):
            violations.append("{}: needs a string path and a sha256:<64 hex>".format(where))
            return
        lines.append((path.encode(), sha[len("sha256:"):]))
    if [p for p, _ in lines] != sorted(set(p for p, _ in lines)):
        violations.append(
            "artifacts.{}.files: not sorted by path, each path once".format(name)
        )
    digest = hashlib.sha256(
        b"".join(h.encode() + b"  " + p + b"\n" for p, h in sorted(lines))
    ).hexdigest()
    if entry.get("digest") != "sha256:" + digest:
        violations.append(
            "artifacts.{}.digest: {} is not the digest of its files (sha256:{})".format(
                name, json.dumps(entry.get("digest")), digest
            )
        )


def check(text):
    """Every violation in the manifest `text`."""
    violations = []

    def note_constant(literal):
        violations.append(
            "non-standard JSON constant `{}` — JSON has no such literal, and the "
            "client reads these bytes with a parser that refuses the whole "
            "document".format(literal)
        )
        return 0.0

    def note_duplicates(pairs):
        seen = set()
        for key, _ in pairs:
            if key in seen:
                violations.append(
                    'duplicate member "{}" — parsers keep one and drop the other, so '
                    "the document checked here is not the document whose bytes get "
                    "signed".format(key)
                )
            seen.add(key)
        return dict(pairs)

    try:
        manifest = json.loads(
            text, object_pairs_hook=note_duplicates, parse_constant=note_constant
        )
    except ValueError as exc:
        return ["not parseable as JSON: {}".format(exc)]
    if not isinstance(manifest, dict):
        return violations + ["manifest: not a JSON object"]

    # The envelope: a nonce, a run ID or a build timestamp does not have to look
    # like signing material to break determinism — it only has to be a field
    # nobody validated. Key sets are equalities at every level, so an added
    # field and a dropped one are both violations.
    keyset(
        violations,
        "manifest",
        manifest,
        [
            "artifacts",
            "enclave",
            "previous_release",
            "privacy_guarantees_sha256",
            "schema_version",
            "update_policy_sha256",
        ],
    )

    # The release fields: source-derived (scripts/artifact-manifest.sh,
    # releases/README.md), and read by the tool of the release after this one,
    # which never checks this tree out. Exact shapes, so nothing else fits.
    for field in ("privacy_guarantees_sha256", "update_policy_sha256"):
        value = manifest.get(field)
        if not isinstance(value, str) or not SHA256_HEX.match(value):
            violations.append(
                "manifest.{}: {} is not 64 lowercase hex".format(field, json.dumps(value))
            )
    previous = manifest.get("previous_release")
    if previous is not None:
        if not isinstance(previous, dict):
            violations.append("manifest.previous_release: neither null nor an object")
        else:
            keyset(violations, "previous_release", previous, ["git_commit", "version"])
            version = previous.get("version")
            if not isinstance(version, str) or not FINAL_VERSION.match(version):
                violations.append(
                    "previous_release.version: {} is not a final release version "
                    "(MAJOR.MINOR.PATCH, no leading v)".format(json.dumps(version))
                )
            elif version.startswith("0.0."):
                violations.append(
                    "previous_release.version: {} predates public releases, which "
                    "is recorded as null".format(version)
                )
            commit = previous.get("git_commit")
            if not isinstance(commit, str) or not COMMIT_HEX.match(commit):
                violations.append(
                    "previous_release.git_commit: {} is not 40 lowercase hex".format(
                        json.dumps(commit)
                    )
                )

    version = manifest.get("schema_version")
    if isinstance(version, bool) or not isinstance(version, int):
        violations.append(
            "manifest.schema_version: {} is not an integer".format(json.dumps(version))
        )
    elif version < 1:
        violations.append(
            "manifest.schema_version: {} is not a positive integer".format(version)
        )
    elif version > U64_MAX:
        violations.append(
            "manifest.schema_version: {} exceeds the u64 the client parses it "
            "as".format(version)
        )

    artifacts = manifest.get("artifacts")
    if not isinstance(artifacts, dict):
        violations.append("manifest.artifacts: not an object")
        artifacts = {}
    elif not artifacts:
        violations.append(
            "manifest.artifacts: empty — a manifest that records nothing proves nothing"
        )

    enclave = manifest.get("enclave")
    if not isinstance(enclave, dict):
        violations.append("manifest.enclave: not an object")
    else:
        keyset(violations, "enclave", enclave, ["cvm_version", "igvm_sha256", "sev_snp"])
        snp = enclave.get("sev_snp")
        if not isinstance(snp, dict):
            violations.append("enclave.sev_snp: not an object")
        else:
            keyset(violations, "enclave.sev_snp", snp, ["guest_policy", "host_data", "measurement"])

    # Field allow-list per artifact type. `oci` records the image digest; `nix`
    # records the store-path checkpoint plus the archive hash a user can check
    # without Nix; `file` records the sha256 of one published file; `bundle`
    # (the mobile app bundle) records the sha256 of its container, its bundle digest
    # and a listing of its files, each an object with exactly a path, a size and
    # a sha256 — the listing is a list rather than an object keyed by path, so a
    # file name never becomes a key for the deny-list below to misread.
    for name, entry in artifacts.items():
        if not isinstance(entry, dict):
            violations.append("artifacts.{}: not an object".format(name))
            continue
        kind = entry.get("type")
        if kind not in ALLOWED:
            violations.append(
                "artifacts.{}: unknown type {} (allowed: oci, nix, file, bundle)".format(
                    name, json.dumps(kind)
                )
            )
            continue
        if sorted(entry) != sorted(ALLOWED[kind]):
            violations.append(
                "artifacts.{}: type \"{}\" allows exactly {} — found {}".format(
                    name, kind, ", ".join(sorted(ALLOWED[kind])), ", ".join(sorted(entry))
                )
            )
            continue
        if kind == "bundle":
            check_bundle(name, entry, violations)

    # No key anywhere may name signing material, at any depth. Artifact names
    # are keys too, so `eidola-gui-macos-signed-zip` trips this as readily as a
    # `team_id` field would.
    keys = set()
    walk_keys(manifest, keys)
    for key in sorted(keys):
        if SIGNING.search(key):
            violations.append(
                "key \"{}\" names signing material — Apple envelope hashes and "
                "identities belong in the human attestation, not the "
                "manifest".format(key)
            )
    return violations


def self_test():
    """Whether every bad fixture is refused and every good one accepted."""
    bad = sorted(FIXTURES.glob("bad-*.json"))
    good = sorted(FIXTURES.glob("good-*.json"))
    wrong = ["{} was accepted".format(f.name) for f in bad if not check(f.read_bytes())]
    wrong += ["{} was refused".format(f.name) for f in good if check(f.read_bytes())]
    # An empty glob is silence, not success.
    wrong += ["no {} fixture".format(k) for k, v in (("bad-*", bad), ("good-*", good)) if not v]
    for line in wrong:
        print("  FAIL: {}".format(line), file=sys.stderr)
    print("  ({} refused fixtures, {} accepted)".format(len(bad), len(good)))
    return not wrong


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--manifest", type=Path, help="check this file, and no fixture")
    args = parser.parse_args()
    violations = check((args.manifest or ROOT / "artifact-manifest.json").read_bytes())
    for line in violations:
        print("  VIOLATION: {}".format(line), file=sys.stderr)
    if violations:
        sys.exit("FAIL: {} determinism violation(s).".format(len(violations)))
    if not args.manifest and not self_test():
        sys.exit("FAIL: the check no longer tells its fixtures apart.")
    print("OK: artifact-manifest.json records nothing key-dependent.")


if __name__ == "__main__":
    main()
