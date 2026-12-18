# Release notes

To include user-facing notes, commit `releases/notes/<version>.txt` through a PR to `next` before tagging. For example, `0.1.2.txt` supplies both `v0.1.2-rc.1` and `v0.1.2`. Describe the changes since the previous final release in a few short bullets. Put the most visible changes first, call out any change to privacy or security guarantees and state any action users need to take.

Use plain UTF-8 text, at most 8,192 bytes, with LF line endings. Avoid tabs, control characters, bidirectional formatting and byte order marks. The release workflow rejects blank or invalid files. A missing file falls back to the release name, such as `Eidola v0.1.2`. Always supply notes when weakening a guarantee as required by the [privacy guarantees](../../docs/privacy-guarantees.md#how-this-document-evolves).

The workflow publishes the exact file bytes as `release-notes.txt`. GitHub also displays the text literally above the enclave measurements. Use the asset for verification because the GitHub release body can be edited.

To preview both files from the repository root, use a tag matching the workspace version.

```sh
out="$(mktemp -d)"
python3 -I scripts/prepare-release-notes.py v0.1.2 "$out"
cat "$out/release-notes.md"
```
