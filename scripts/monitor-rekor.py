#!/usr/bin/env python3
"""Look for unexplained uses of pinned P-384 keys in public Rekor v1.

Advisory discovery only. See docs/contributing/monitor-rekor.md for coverage
limits and the distinction between a receipt match and a verified release.
"""

import argparse
import base64
import hashlib
import http.client
import json
import re
import sys
import textwrap
import urllib.request
from pathlib import Path

API = "https://rekor.sigstore.dev/api/v1"
PINS = Path(__file__).resolve().parents[1] / "releases/trust/trust-constants.json"
ERRORS = (OSError, http.client.HTTPException, ValueError, KeyError, TypeError, RecursionError)


def decode(text):
    return base64.b64decode(text, validate=True)


def keys(path):
    result = {}
    for pin in json.loads(path.read_bytes())["trusted_attestants"]:
        der = decode(pin["ecdsa_p384_spki"])
        lines = textwrap.wrap(base64.b64encode(der).decode(), 64)
        pem = "\n".join(["-----BEGIN PUBLIC KEY-----", *lines, "-----END PUBLIC KEY-----", ""])
        result[base64.b64encode(pem.encode()).decode()] = hashlib.sha256(der).hexdigest()
    if not result:
        raise ValueError("no pinned keys")
    return result


def request(path, query=None):
    data = json.dumps(query).encode() if query else None
    req = urllib.request.Request(API + path, data, {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=30) as response:
        limit = 4 * 1024 * 1024
        data = response.read(limit + 1)
        if len(data) > limit:
            raise ValueError("oversized response")
        return json.loads(data)


def details(body):
    entry = json.loads(body)
    if entry["kind"] != "hashedrekord" or entry["apiVersion"] != "0.0.1":
        raise ValueError("unexpected record type")
    spec = entry["spec"]
    digest = spec["data"]["hash"]
    if digest["algorithm"] != "sha384" or not re.fullmatch("[0-9a-f]{96}", digest["value"]):
        raise ValueError("unexpected payload hash")
    signature = spec["signature"]
    sig = decode(signature["content"])
    if not sig:
        raise ValueError("empty signature")
    return signature["publicKey"]["content"], digest["value"], sig


def receipts(directory, pins):
    # Compare the entire logged body, including key, digest and signature.
    # Labels are supplied by the operator. Never trust names from the log.
    known = {}
    if directory is None:
        return known
    if not directory.is_dir():
        raise ValueError(f"missing receipt directory {directory}")
    for path in directory.rglob("*.bundle.json"):
        if not path.name.startswith(("attestation-", "release-", "retry-", "abandoned-")):
            raise ValueError(f"unrecognized receipt name {path}")
        bundle = json.loads(path.read_bytes())
        [proof] = bundle["verificationMaterial"]["tlogEntries"]
        body = decode(proof["canonicalizedBody"])
        public, digest, sig = details(body)
        message = bundle["messageSignature"]
        wanted = {
            "algorithm": "SHA2_384",
            "digest": base64.b64encode(bytes.fromhex(digest)).decode(),
        }
        if (
            public not in pins
            or message["messageDigest"] != wanted
            or sig != decode(message["signature"])
        ):
            raise ValueError(f"unexpected key or inconsistent signature in {path}")
        key = (decode(proof["logId"]["keyId"]).hex(), int(proof["logIndex"]), body)
        if key in known:
            raise ValueError(f"duplicate receipt {path} and {known[key]}")
        known[key] = path
    if not known:
        raise ValueError(f"no .bundle.json receipts in {directory}")
    return known


def inspect(record, pins, known, expected=None):
    body = decode(record["body"])
    public, digest, signature = details(body)
    if public not in pins or (expected is not None and expected != public):
        raise ValueError("record key differs from queried pins")
    index, log = record["logIndex"], record["logID"]
    if type(index) is not int or index < 0 or not re.fullmatch("[0-9a-f]{64}", log):
        raise ValueError("bad log index or ID")
    receipt = known.pop((log, index, body), None)
    label = "UNEXPLAINED"
    if receipt:
        label = f"{receipt.name.split('-', 1)[0].upper()} RECEIPT {receipt}"
    print(f"{label}  index={index}  log={log}\n"
          f"  key-sha256={pins[public]}\n  payload-sha384={digest}\n"
          f"  signature-sha256={hashlib.sha256(signature).hexdigest()}")
    return 0 if receipt else 1


def search(pins, known):
    print("Partial coverage only. The public Rekor v1 search index can omit entries.",
          file=sys.stderr)
    status = 0
    for public, fingerprint in pins.items():
        try:
            ids = request("/index/retrieve", {"publicKey": {"format": "x509", "content": public}})
            if not isinstance(ids, list) or not ids:
                raise ValueError("no indexed entries")
        except ERRORS as error:
            print(f"GAP key={fingerprint} {error!r}", file=sys.stderr)
            status = 2
            continue
        for uuid in ids:
            try:
                if not re.fullmatch("[a-f0-9]{64}([a-f0-9]{16})?", uuid):
                    raise ValueError("invalid entry ID")
                record = request("/log/entries/" + uuid)[uuid]
                status = max(status, inspect(record, pins, known, public))
            except ERRORS as error:
                print(f"GAP key={fingerprint} id={uuid!r} {error!r}", file=sys.stderr)
                status = 2
    for (_, index, _), path in known.items():
        print(f"GAP no exact match for index={index} {path}", file=sys.stderr)
        status = 2
    return status


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pins", type=Path, default=PINS, help="trusted trust-constants.json")
    parser.add_argument("--receipts", type=Path, help="directory of independently reviewed bundles")
    parser.add_argument("--monitor-config", action="store_true", help="print YAML offline and exit")
    parser.add_argument("--index", type=int, help="inspect one monitor hit, skipping search")
    args = parser.parse_args()
    pins = keys(args.pins)
    if args.monitor_config:
        if args.receipts or args.index is not None:
            parser.error("--monitor-config only accepts --pins")
        print("monitoredValues:\n  fingerprints:")
        for fingerprint in pins.values():
            print(f'    - "{fingerprint}"')
        print("outputIdentities: matches.txt")
        return 0
    known = receipts(args.receipts, pins)
    if args.index is None:
        return search(pins, known)
    if args.index < 0:
        parser.error("negative index")
    print("Checking one Rekor v1 entry only. No history search.", file=sys.stderr)
    entries = request(f"/log/entries?logIndex={args.index}")
    if not isinstance(entries, dict):
        raise ValueError("expected a log entry response")
    [record] = entries.values()
    if record["logIndex"] != args.index:
        raise ValueError("wrong log index")
    return inspect(record, pins, known)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except ERRORS as error:
        print(f"GAP {error!r}", file=sys.stderr)
        sys.exit(2)
