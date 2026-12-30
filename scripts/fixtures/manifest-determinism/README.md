# manifest-determinism fixtures

Documents `scripts/check-manifest-determinism.py` must **reject** (`bad-*`), and a few it must **accept** (`good-*`): shapes the client already accepts that no committed manifest carries yet, so the release that first emits one does not meet a gate that refuses it. Every default run of the check re-runs them and fails if one is accepted, or if either class is missing — a check that has stopped catching anything is a worse outcome than a check that fails.

None of these is a real manifest.

| Fixture | The hole it keeps closed |
| --- | --- |
| `bad-signed-block.json` | Envelope material in the manifest: a top-level `signing` block with a Team ID and a ticket hash, plus a per-row Apple signature hash. Caught by the key deny-list and the per-type field allow-list. |
| `bad-build-nonce.json` | A well-formed manifest carrying extra top-level fields (`build_nonce`, `run_id`) that name no signing material at all. Only the exact top-level key set catches this — determinism dies to any unvalidated field, not just to key-shaped ones. |
| `bad-empty-artifacts.json` | `artifacts: {}`. A manifest that records nothing would otherwise satisfy every per-entry rule vacuously. |
| `bad-out-of-range-schema.json` | `schema_version: 1e100` — integral, positive, and unreadable as the u64 the client parses that field into. A double-based reader sees nothing wrong with it. |
| `bad-duplicate-members.json` | Two `artifacts` members in one file. Every JSON parser keeps one and drops the other, so the first — carrying a forbidden row — disappears before any check runs, and the document validated stops being the document signed. Caught by a duplicate-aware parse before anything else reads the file. |
| `bad-fractional-schema.json` | `schema_version: 2.5`. The client reads that field with `as_u64()`, so a non-integer is malformed *there*; the gate has to reject what the verifier would. |
| `bad-json-constant.json` | `"narHash": Infinity`. Python accepts it, JSON has no such literal, and the client's parser refuses the whole document — the checked bytes would be unreadable to every reader that matters. |
| `bad-bundle-file-field.json` | A field added to one file of the mobile bundle's listing (`mtime`). The listing is nested, and held to an exact key set like every other level. |
| `bad-bundle-digest.json` | A mobile bundle row whose `digest` is not the digest of its own listing (`mobile/shell-contract.md` → Bundle digest). Every client refuses such a row, so the gate does first. |
| `bad-missing-previous-release.json` | A manifest without `previous_release`. The release after this one never checks this tree out and reads the previous release's commit from here, so the envelope's release fields are held to the same exact key set as the rest of it. |
| `bad-previous-release-tag-name.json` | `previous_release.version` written as the tag (`v0.1.0`) rather than the version. Recorded values have one spelling. |
| `bad-abbreviated-previous-commit.json` | `previous_release.git_commit` abbreviated. Only the full 40-hex commit names one commit for good. |
| `bad-prepublic-previous-release.json` | `previous_release` naming a `v0.0.x` release. Those predate public releases and are recorded as `null`, so the chain cannot start below `v0.1.0`. |
| `bad-uppercase-policy-digest.json` | `update_policy_sha256` in uppercase hex. Digests are compared as strings, so only lowercase is accepted. |

`good-schema-7-emitted.json` is accepted rather than refused: the manifest `scripts/artifact-manifest.sh` composes with its own producers over the inputs in `../manifest-composition/` (`scripts/test-manifest-composition.sh`, which requires it byte for byte and rewrites it with `--update`). App-core's claims check, the mobile updater's row reader and `release-tool` read it too, so the gate and the client agree on every row's shape and on the bundle digest.
