"""Fetch a released repository's files at its pinned revision, each checked
against `upstream-sha256.json` before it gets the name anything loads.

    uv run python fetch_checkpoint.py --dir <dir> [--repository nvfp4|drafter|bf16]

Each file is downloaded whole, from its first byte, under a name nothing loads,
hashed while it streams, and renamed only when its size and SHA-256 are the
recorded ones. A partial download is never resumed: a failed attempt is deleted
and the next one starts again. A file already present is checked, never
trusted, and one that does not match stops the run.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import os
import sys
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from muse_golden import upstream  # noqa: E402


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def fetch(key: str, name: str, dest: Path, attempts: int = 4) -> None:
    final, rec, repo = dest / name, upstream.record(key, name), upstream.LIST[key]
    if final.exists():
        upstream.check_file(key, final)
        return
    url = f"https://huggingface.co/{repo['repository']}/resolve/{repo['revision']}/{name}"
    partial = dest / f".{name}.partial-{os.getpid()}"
    for attempt in range(1, attempts + 1):
        h, got = hashlib.sha256(), 0
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "fetch"})
            with urllib.request.urlopen(req, timeout=120) as resp, open(partial, "wb") as f:
                while chunk := resp.read(1 << 22):
                    f.write(chunk)
                    h.update(chunk)
                    got += len(chunk)
            if (got, h.hexdigest()) != (rec["size"], rec["sha256"]):
                raise upstream.Mismatch(f"{got} bytes with digest {h.hexdigest()}, not the recorded file")
            partial.replace(final)
            log(f"{name}: {got / 1e9:.2f} GB, matches")
            return
        except Exception as e:  # noqa: BLE001 - every failure starts over; the last one raises
            partial.unlink(missing_ok=True)
            log(f"{name}: attempt {attempt} failed: {e}")
            if attempt == attempts:
                raise
            time.sleep(5 * attempt)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", type=Path, required=True)
    ap.add_argument("--repository", choices=sorted(upstream.LIST), default="nvfp4")
    a = ap.parse_args()
    a.dir.mkdir(parents=True, exist_ok=True)
    names = sorted(set(upstream.LIST[a.repository]["files"]) - {".gitattributes"})
    with concurrent.futures.ThreadPoolExecutor(4) as pool:
        list(pool.map(lambda n: fetch(a.repository, n, a.dir), names))
    upstream.check_dir(a.repository, a.dir)
    log(f"all {len(names)} files match the recorded hashes")
    return 0


if __name__ == "__main__":
    sys.exit(main())
