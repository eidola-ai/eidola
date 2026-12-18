# Looking for use of Eidola’s release keys in Rekor v1

From a checkout you trust, run the following with Python 3.11 or newer.

```sh
python3 -I scripts/monitor-rekor.py
```

The script sends each **public P-384 key** from [the local pins](../../releases/trust/trust-constants.json) to [Sigstore’s public search endpoint](https://github.com/sigstore/rekor/blob/main/openapi.yaml) and reads the returned log entries. Sigstore sees the queries and the caller’s IP address. Receipts stay local. Use `--pins path/to/trust-constants.json` to check an earlier key set separately after a rotation.

**Coverage is always partial.** The deprecated v1 index can miss entries. The tool looks for Eidola’s raw-key SHA-384 hashedrekord format. A different key encoding, a certificate or a different entry type may evade discovery. Unlogged signatures, ML-DSA signatures and Rekor v2 are outside its scope. Nothing here participates in update verification.

## Account for each result

Without receipts, every result is unexplained. Keep an independent directory of bundles from releases you reviewed, with a subdirectory per tag. Include both `attestation-<id>.bundle.json` (the human’s claims) and `release-<id>.bundle.json` (the release transition). Keep only trusted reference copies there. A fresh download from the distributor could itself be part of an incident.

```sh
python3 -I scripts/monitor-rekor.py --receipts "$HOME/eidola-receipts"
```

- **RECEIPT** means the log ID, index and full logged body match, including key, signature and digest. A receipt alone cannot tell you what content was signed, whether the paired ML-DSA signature exists, or whether the release is legitimate. Verify the actual documents and proofs separately.
- **UNEXPLAINED** means there is no exact match. Record the index and digests. Ask the key holder to account for the use before trusting another release. A repeat signature on the same payload still needs its own explanation.
- **GAP** means a query failed, a record was unexpected, the index returned nothing, or a supplied receipt had no exact match. Investigate missing results even when other entries matched.

For an independently confirmed retry or abandoned attempt, retain its original bundle as `retry-<description>.bundle.json` or `abandoned-<description>.bundle.json`. Document the reason alongside it. The script prints that label only for an exact receipt match. If the bundle is lost, keep the entry unexplained.

Exit status is 0 for matched observations, 1 for unexplained use and 2 for a detected gap or error. Gaps take precedence. Even status 0 cannot establish that the log or search results are complete. The script compares evidence without checking signatures or verifying inclusion proofs.

## Watch future entries independently

[Sigstore’s Rekor Monitor](https://github.com/sigstore/rekor-monitor/tree/f2d069168d4aafa463151c1fe9ca719ea5037cdc) can scan new entries by key fingerprint without relying on the search index. Build `rekor_monitor` with `make build` from that revision and put it on your PATH. Generate a local configuration and initialize a checkpoint in a persistent directory.

```sh
mkdir -p "$HOME/eidola-monitor"
python3 -I scripts/monitor-rekor.py --monitor-config > "$HOME/eidola-monitor/keys.yaml"
cd "$HOME/eidola-monitor"
rekor_monitor --once --url https://rekor.sigstore.dev --config-file keys.yaml --file checkpoint.txt
```

The first run saves a checkpoint. Repeat the last command from the same directory at least hourly. Keep and review stderr, `checkpoint.txt` and `matches.txt` (created on a match). Treat missing checkpoints, failed lookups or parse errors as gaps. Keep previous keys under observation when refreshing the configuration. Never run two monitors on the same checkpoint concurrently.

For a one-off smoke test with the v0.1.1 pins, start in the Eidola checkout. Use a separate temporary directory and checkpoint. [The v1 scan](https://github.com/sigstore/rekor-monitor/blob/f2d069168d4aafa463151c1fe9ca719ea5037cdc/pkg/rekor/v1/client.go#L44-L56) excludes its lower bound for this range. It should report the attestation at 4431388769.

```sh
scratch="$(mktemp -d)"
python3 -I scripts/monitor-rekor.py --monitor-config > "$scratch/config.yaml"
printf 'startIndex: 4431388768\nendIndex: 4431388770\n' >> "$scratch/config.yaml"
(cd "$scratch" && rekor_monitor --once --url https://rekor.sigstore.dev --config-file config.yaml --file test.txt)
```

Look up an individual hit directly even when the search index omits it. This checks just that index.

```sh
python3 -I scripts/monitor-rekor.py --index 4431388769 --receipts "$HOME/eidola-receipts"
```

To rerun the offline fixtures, use `python3 -I scripts/test-monitor-rekor.py`.
