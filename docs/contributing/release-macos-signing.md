# Signing the macOS app

A release's macOS app exists in two forms. The **unsigned app** is built reproducibly from source, packed into `eidola-gui-macos-universal-unsigned.zip`, and recorded in the CI-signed `artifact-manifest.json` under `eidola-gui-macos-universal-zip`; anyone can rebuild it, and attestants do. The **signed app** is that same app signed with Eidola's Apple Developer ID identity and notarized by Apple, so it opens on a Mac without a Gatekeeper warning. A signature depends on a key and a timestamp, so the signed app can never be rebuilt from source. It is bound back to the unsigned app by its **detached signatures**: the signature material alone, which applied to the unsigned app gives the signed app byte for byte (`just verify-apple`). See [`docs/apps.md`](../apps.md#macos-and-apple-signing) for what this lets a user check.

CI signs and notarizes the app for every `v*` tag, pre-releases included, so each release candidate rehearses it. A release carries both results:

| Asset | What it is |
| --- | --- |
| `Eidola-<version>-macos-universal.zip` | The signed, notarized and stapled app, packed by `scripts/pack-shipping-zip.sh` |
| `eidola-gui-<version>-macos-universal.sigbundle.zip` | Its detached signatures: `eidola-placement.json` and the signature material under `Eidola.app/`, packed the same way |

`<version>` is the tag without its `v`.

## The order of a release

1. Push the tag.
2. The tag's own workflows run:
   - **Build & Verify Artifacts** (`artifacts.yml`) builds and measures every artifact, creates the release once the engine measurements and provider cross-check pass, attaches the measured files once every build has passed, then signs, notarizes and attaches the macOS app (below).
   - **Sign Release** (`sign-release.yml`), dispatched on the tag by Build & Verify Artifacts once the release exists, signs `artifact-manifest.json` and attaches it.
3. Attestants reproduce, verify and attest the release (`just release-reproduce <tag>` on any Mac they exclusively control, then `just release-verify <tag>` and `just release-attest <tag>`; `--dry-run` for a pre-release). Attestation covers the reproducible release, so it can start as soon as the manifest is signed, while the macOS signing runs.
4. Once the release carries enough attestations and both signed macOS files, a maintainer dispatches **Publish Release** (`publish-release.yml`) with the tag: in the Actions tab, or `gh workflow run publish-release.yml -f tag=<tag>`. The preceding push to `main` caches the pinned `just` and a separate `release-tool` built from the commit identified by `previous_release` in the manifest (the tag itself for the first release). The workflow rebuilds either tool on a cache miss. It runs `just release-publish <tag>`, which checks every attestation and release signature against the threshold the tag's clients pin and the macOS files against the unsigned build, then uploads `release.json` and marks the release latest. For a pre-release it runs the same checks with `--rehearse`, publishes nothing, and keeps the `release.json` it would have published as the run's `release-rehearsal` artifact.

## The CI jobs

Signing is two jobs at the end of `artifacts.yml`, run only for a tag, after `publish-assets` has attached the unsigned zip.

**`macos-sign`** runs on a GitHub-hosted macOS runner, in the `apple-signing` environment, with read-only repository access. It:

1. refuses a release that already carries either signed file;
2. downloads `eidola-gui-macos-universal-unsigned.zip` from the release and checks its sha256 against the tag's committed manifest row, in a step that has no secret;
3. runs `scripts/sign-macos-release.sh sign`, the only step given the Apple secrets: it imports the Developer ID identity into a temporary keychain, signs inside-out, deletes the keychain, notarizes with the API key, deletes the key, staples the ticket, packs the signed zip and verifies it as it ships (`codesign --verify --deep --strict`, `spctl --assess`, `stapler validate`);
4. deletes the keychain and key files again in an `if: always()` step, in case the script was killed before its own cleanup ran;
5. hands the signed zip on as a workflow artifact, with its sha256 as a job output.

**`macos-signed-assets`** runs on a GitHub-hosted runner with no Apple secret. It checks the signed zip against the SHA-256 reported by `macos-sign` and downloads the unsigned zip. The read-only `tag-release-tool` job builds `release-tool` from the tag in parallel with the images. Before running it, `macos-signed-assets` checks the binary against that job's SHA-256. It then runs `scripts/sign-macos-release.sh detach` to extract and pack the signatures. Both `release-tool apple check-signed --manifest` and `scripts/verify-apple.sh` use that same binary to check the three files before upload. Only `macos-signed-assets` can write the signed assets to the release.

CI never replaces a signed file already on the release: a new signature never reproduces the old bytes, and the attached file may already have been downloaded, checked or named in `release.json`. To sign again, delete both signed files from the release first (`gh release delete-asset <tag> <name>`), then re-run the jobs. A failed `macos-signed-assets` can be re-run on its own: it reuses the artifacts and digests from `macos-sign` and `tag-release-tool`.

## The `apple-signing` environment

The Apple secrets exist only as secrets of the `apple-signing` environment (repository **Settings → Environments**):

- **Deployment branches and tags:** *Selected branches and tags*, with the single tag rule `v*` and no branch. No other ref can run a job in it.
- **Environment secrets:**

  | Secret | Value |
  | --- | --- |
  | `APPLE_DEVELOPER_ID_P12_BASE64` | The Developer ID Application certificate and its private key, exported as a `.p12` with the certificate chain, base64-encoded |
  | `APPLE_DEVELOPER_ID_P12_PASSWORD` | The `.p12`'s export password |
  | `APPLE_NOTARY_API_KEY_P8_BASE64` | An App Store Connect API key (`.p8`, **Users and Access → Integrations → Team Keys**, *Developer* role), base64-encoded |
  | `APPLE_NOTARY_API_KEY_ID` | That key's ID |
  | `APPLE_NOTARY_API_ISSUER_ID` | The team's issuer ID, shown above the key list |

  For example, `base64 -i developer-id.p12 | gh secret set APPLE_DEVELOPER_ID_P12_BASE64 --env apple-signing`. The signing identity is whichever Developer ID Application identity the `.p12` holds; it must hold exactly one, and its chain must validate on the runner (export the intermediate certificate with it).

GitHub's hosted runner gives each job a fresh macOS VM, discarded when the job ends, so no key material outlives the job: the identity exists in the job only as the environment's secret and, for the minutes it is needed, in a keychain the job deletes. No repository or organization secret holds Apple material.

## Running it by hand

The same script signs on any Mac with Xcode, `gh` (with write access to the repository's releases) and a Rust toolchain. With the five variables above in the environment and the tag checked out with a clean tree:

```sh
git checkout <tag>
just release-sign-macos <tag>
```

This refuses a release that already carries a signed file, downloads the unsigned zip, runs `scripts/sign-macos-release.sh all` (the `sign` and `detach` steps of the two CI jobs, in that order) into `target/macos-signing/<tag>/`, and attaches both files to the release. During signing the temporary keychain is on your keychain search list; deleting it at the end takes it off. If a run is interrupted, `scripts/sign-macos-release.sh cleanup` deletes anything it left.

The script's commands can also be run one at a time (`check`, `sign`, `detach`, `cleanup`); `scripts/sign-macos-release.sh --help` describes them.

## What signing must preserve

The signed app has to reduce to the unsigned app plus the detached signatures (`crates/eidola-apple/AGENTS.md`), which fixes how it is signed:

- Inside-out, never `--deep`: every other executable in `Contents/MacOS` (`llama-server`, `eidola-cli`), then the bundle, which signs `Contents/MacOS/Eidola` and seals the rest.
- Every signature with `--options runtime` and `--timestamp`. Installed clients assume the hardened runtime, so `release-tool apple check-signed` refuses an app without it. The app takes no entitlements.
- Executables only in `Contents/MacOS`, and no symlinks or nested bundles: the detached layout carries nothing else, and the script refuses such a bundle before signing.
- Extended attributes cleared before signing, so the seal covers only what the unsigned build holds. Signing adds only `Contents/_CodeSignature/CodeResources` and the stapled ticket, `Contents/CodeResources`.
