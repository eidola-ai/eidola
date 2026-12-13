#!/usr/bin/env python3
"""Fetch, compare and adopt a stable Tinfoil CVM release. Run from the repo root."""

import argparse
import datetime
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys

UPSTREAM = "tinfoilsh/cvmimage"
PIN = Path("scripts/rebuild-platform-image/pin")
TRUST = Path("releases/trust")
RELEASES = TRUST / "cvm-releases"
DOC = Path("docs/contributing/rebuilding-platform-images.md")
GATEWAY = Path("deploy/gateway/tinfoil-config.yml")
VARIANTS = ("", "+gpu")
NUMBER = r"(?:0|[1-9][0-9]{0,8})"
STABLE = re.compile(rf"v{NUMBER}\.{NUMBER}\.{NUMBER}")


def version(tag):
    if not STABLE.fullmatch(tag):
        raise ValueError(f"invalid stable CVM tag {tag!r}")
    return tuple(map(int, tag[1:].split(".")))


def sha256(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def manifest(tag, variant):
    return f"tinfoil-inference-{tag}{variant}-manifest.json"


def checksum_file(tag):
    return f"tinfoil-inference-{tag}-checksums.sha256"


def filenames(tag, pins_only=False):
    # Never use paths supplied by a checksum file, or accept a partial list.
    for variant in VARIANTS:
        yield manifest(tag, variant)
        for tee in ("snp", "tdx"):
            image = f"tinfoil-{tee}-{tag}{variant}.igvm"
            yield image
            if not pins_only:
                yield image + ".manifest.json"
        if not pins_only:
            for ext in ("initrd", "vmlinuz", "raw"):
                yield f"tinfoil-inference-{tag}{variant}.{ext}"
    if not pins_only:
        yield f"cvmc-{tag}"


def checksums(tag, path):
    hashes = {}
    for line in path.read_text(encoding="ascii").splitlines():
        match = re.fullmatch(r"([0-9a-f]{64})  \./(.+)", line)
        if not match or match[2] in hashes:
            raise ValueError("invalid or duplicate release checksum")
        hashes[match[2]] = match[1]
    if hashes.keys() != set(filenames(tag)):
        raise ValueError("unexpected CVM release file set")
    return hashes


def download(tag, dest):
    name = dest.name.replace("+", "%2B")
    if name.endswith(("-manifest.json", "-checksums.sha256")):
        url = f"https://github.com/{UPSTREAM}/releases/download/{tag}/{name}"
    else:
        url = f"https://images.tinfoil.sh/cvm/{name}"
    subprocess.run(["curl", "-fsSL", "--proto", "=https", "--retry", "4",
                    "-A", "curl/8", "-o", dest, url], check=True)


def attest(tag, commit, directory):
    """Bind every expected digest to the release workflow, tag AND source tree."""
    path = directory / checksum_file(tag)
    download(tag, path)
    subprocess.run([
        "gh", "attestation", "verify", path, "-R", UPSTREAM,
        "--signer-workflow", f"{UPSTREAM}/.github/workflows/release.yml",
        "--source-ref", f"refs/tags/{tag}", "--source-digest", commit,
        "--deny-self-hosted-runners",
    ], check=True)
    checksums(tag, path)
    return sha256(path)


def fetch(tag, commit, directory, digest, pins_only):
    directory.mkdir()
    path = directory / checksum_file(tag)
    if digest:
        # CI carries only the digest verified in discovery across jobs.
        download(tag, path)
        if sha256(path) != digest:
            raise ValueError("published checksum file changed since verification")
    else:
        attest(tag, commit, directory)
    hashes = checksums(tag, path)
    for name in filenames(tag, pins_only):
        download(tag, directory / name)
        if sha256(directory / name) != hashes[name]:
            raise ValueError(f"published {name} disagrees with attested checksum")


def compare(tag, published, rebuilt):
    """Only a complete, successful build can give a hash mismatch verdict."""
    expected = checksums(tag, published / checksum_file(tag))
    expected[checksum_file(tag)] = sha256(published / checksum_file(tag))
    if rebuilt.is_symlink() or {f.name for f in rebuilt.iterdir()} != expected.keys():
        raise ValueError("wrong set of rebuilt files")
    differences = []
    for name, wanted in sorted(expected.items()):
        path = rebuilt / name
        if path.is_symlink() or not path.is_file():
            raise ValueError(f"missing regular output {name}")
        actual = sha256(path)
        if actual != wanted:
            differences.append(f"{name} expected {wanted} rebuilt {actual}")
    return differences


def record_images(tag, published):
    # Test all four images, including the two that no deployment boots.
    vectors = Path("crates/measure-enclave/tests/fixtures/published-igvms.txt")
    with vectors.open("a") as output:
        for variant in VARIANTS:
            igvm = json.loads((published / manifest(tag, variant)).read_bytes())["igvm"]
            for tee, field in (("snp", "measurement"), ("tdx", "mrtd")):
                name = f"tinfoil-{tee}-{tag}{variant}.igvm"
                launch = igvm[tee + "_launch"][field]
                if igvm[tee] != sha256(published / name) or not re.fullmatch("[0-9a-f]{96}", launch):
                    raise ValueError(f"invalid manifest for {name}")
                print(name, igvm[tee], launch, file=output)
    subprocess.run([
        "cargo", "test", "--locked", "-p", "measure-enclave", "--lib", "published_release_",
    ], env=dict(os.environ, SNP_IGVM_DIR=str(published.resolve()),
                TDX_IGVM_DIR=str(published.resolve())), check=True)


def measure(tag, published):
    def run(binary, *args):
        return subprocess.check_output([
            "cargo", "run", "--locked", "-q", "-p", "measure-enclave",
            "--bin", binary, "--", *args,
        ])

    run("measure-engine-enclaves", "--release-dir", published,
        "--output", TRUST / "engine-enclaves.json")
    gateway = json.loads(run(
        "measure-enclave", "--config", GATEWAY,
        "--release-manifest", published / manifest(tag, ""),
        "--igvm", published / f"tinfoil-snp-{tag}.igvm",
    ))
    (TRUST / "server-enclave.json").write_text(
        json.dumps({"schema_version": 2, **gateway}, indent=2, sort_keys=True) + "\n"
    )


def replace_once(text, old, new):
    if text.count(old) != 1:
        raise ValueError(f"expected exactly one {old!r}")
    return text.replace(old, new)


def adopt(tag, commit, published, date, evidence):
    old, _ = PIN.read_text().split()
    if version(tag) <= version(old):
        raise ValueError(f"{tag} does not advance {old}")
    hashes = checksums(tag, published / checksum_file(tag))
    for name in filenames(tag, pins_only=True):
        if sha256(published / name) != hashes[name]:
            raise ValueError(f"{name} changed before measurement")

    configs = [GATEWAY, *sorted(Path("deploy/engine").glob("*/*/tinfoil-config.yml"))]
    old_hashes = {v: sha256(RELEASES / old / manifest(old, v)) for v in VARIANTS}
    for config in configs:
        text = config.read_text()
        v = "+gpu" if f"cvm-version: {old[1:]}+gpu@" in text else ""
        before = f"{old[1:]}{v}"
        after = f"{tag[1:]}{v}"
        text = replace_once(text, f"cvm-version: {before}@sha256:{old_hashes[v]}",
                            f"cvm-version: {after}@sha256:{hashes[manifest(tag, v)]}")
        text, count = re.subn(
            rf"^# Platform release {re.escape(before)} was rebuilt from source on [0-9-]+",
            f"# Platform release {after} was rebuilt from source on {date}", text, flags=re.M,
        )
        if count != 1:
            raise ValueError(f"{config} lacks rebuild note")
        config.write_text(text)

    (RELEASES / tag).mkdir()
    for v in VARIANTS:
        name = manifest(tag, v)
        (RELEASES / tag / name).write_bytes((published / name).read_bytes())
        (RELEASES / old / manifest(old, v)).unlink()
    (RELEASES / old).rmdir()
    record_images(tag, published)
    measure(tag, published)
    PIN.write_text(f"{tag} {commit}\n")

    cpu, gpu = (hashes[manifest(tag, v)] for v in VARIANTS)
    text, marker, _ = DOC.read_text().partition("## Last rebuild log")
    if not marker:
        raise ValueError("missing rebuild log")
    row = f"| {tag} | {date} | `{cpu}` | `{gpu}` | every file byte-identical |"
    text = replace_once(text, f"| {old} |", f"{row}\n| {old} |")
    checksum = sha256(published / checksum_file(tag))
    log = f"""## Last rebuild log for {tag} ({date})

All {len(hashes)} published files and the checksum file itself reproduced byte for byte.

- [Source commit `{commit}`](https://github.com/{UPSTREAM}/commit/{commit})
- [Release checksums](https://github.com/{UPSTREAM}/releases/download/{tag}/{checksum_file(tag)}) with SHA-256 `{checksum}`
- {evidence}

| Artifact | SHA-256 (published and rebuilt) |
| --- | --- |
"""
    DOC.write_text(text + log + "".join(
        f"| `{name}` | `{digest}` |\n" for name, digest in sorted(hashes.items())
    ))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["fetch", "compare", "adopt"])
    parser.add_argument("work", type=Path)
    parser.add_argument("tag", nargs="?")
    parser.add_argument("commit", nargs="?")
    parser.add_argument("--digest", help="previously attested SHA-256 of the checksums")
    parser.add_argument("--pins-only", action="store_true")
    parser.add_argument("--run-url", help="successful CI reproduction of this exact checksum file")
    args = parser.parse_args()
    tag, commit = (args.tag, args.commit) if args.tag else PIN.read_text().split()
    version(tag)
    if not re.fullmatch("[0-9a-f]{40}", commit or ""):
        parser.error("expected the full Git source commit")
    published = args.work / "published"
    if args.action == "fetch":
        fetch(tag, commit, published, args.digest, args.pins_only)
        return
    if args.digest and sha256(published / checksum_file(tag)) != args.digest:
        parser.error("checksum file changed")
    if args.run_url:
        if not args.digest or args.action != "adopt":
            parser.error("CI adoption requires a verified checksum digest")
        evidence = f"[GitHub Actions rebuild]({args.run_url}) on Linux x86-64"
    else:
        differences = compare(tag, published, args.work / "out/release")
        if differences:
            for line in differences:
                print(line)
            if os.getenv("GITHUB_ACTIONS"):
                print(f"::error::CVM hash mismatch {tag} " + " | ".join(differences))
            sys.exit(1)
        print(f"{tag}: all files and checksums reproduced byte for byte")
        evidence = "Rebuilt locally in the Docker builder"
    if args.action == "adopt":
        today = datetime.datetime.now(datetime.timezone.utc).date()
        adopt(tag, commit, published, today, evidence)


if __name__ == "__main__":
    main()
