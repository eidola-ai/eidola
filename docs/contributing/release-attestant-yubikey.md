# Provisioning a YubiKey as a release-attestant key

This runbook is for a release officer provisioning a fresh YubiKey 5 (such as a 5C) as the hardware half of a release-attestant key pair — the ECDSA P-384 key pinned as `ecdsa_p384_spki` in `releases/trust/trust-constants.json` (`trusted_attestants`) and used with `just release-attest`. The other half of the pair is a passphrase-sealed ML-DSA-87 key file ([Step 5](#5-generate-the-ml-dsa-87-key)); see [`releases/README.md`](../../releases/README.md#attestant-keys) for the key-pair layout.

For how human attestations fit into Eidola's trust root, see [`docs/releases.md`](../releases.md#the-compiled-in-trust-root). For rotating a key that is already in service, see [`releases/README.md`](../../releases/README.md#rotating-an-attestant-key).

> [!IMPORTANT]
> **This is the human-presence key and must require physical touch.** Never weaken its PIN or touch policy, and never connect it to an unattended machine.

Once the public key is pinned, [monitor Rekor for unexplained uses](monitor-rekor.md).

## Why a YubiKey, and the four key decisions

The attestant key authorizes software updates for every client. Generating it on a purpose-built hardware token — where the private key is non-exportable and requires both a PIN and a physical touch for every signature — is materially stronger than a software key derived on a general-purpose computer, where the private key sits in RAM or on disk and can be exfiltrated if the machine is compromised.

Four decisions govern provisioning, and two of them are **immutable** once the key is generated:

- **Slot `9c` ("Digital Signature").** The PIV standard mandates that slot `9c` requires the PIN on *every* private-key operation. The other slots are wrong for this role: `9a` (Authentication) caches the PIN for the whole session, `9e` (Card Authentication) requires no PIN at all, and `9d` (Key Management) is for decryption. Slot `9c` enforces "one PIN entry → one signature" in hardware.
- **Algorithm `ECCP384` (NIST P-384).** The client verifier accepts only ECDSA P-384 over SHA-384 as the classical attestant key. Stock `cosign` signs over SHA-256 with any PKCS#11 key, so build the patched `cosign` [below](#build-cosign-with-pkcs11-support). Every YubiKey 5 firmware supports P-384 in PIV.
- **PIN policy `ALWAYS` (immutable).** Default for slot `9c`, set explicitly here: requires the PIN on every signature.
- **Touch policy `ALWAYS` (immutable).** Requires a physical touch on every signature so malware that scrapes the PIN still cannot sign without a human present. Because `cosign sign-blob` makes one signature per invocation, `ALWAYS` costs one touch per attestation.

Always generate the key **on the device** — never import one.

## Prerequisites

### macOS

```bash
# ykman for provisioning; yubico-piv-tool provides libykcs11 for cosign.
brew install ykman yubico-piv-tool

ykman piv info   # sanity check; record the firmware version and serial
```

The PKCS#11 library lives at `/opt/homebrew/lib/libykcs11.dylib` on Apple Silicon (`/usr/local/lib/libykcs11.dylib` on Intel).

### Linux

Install `yubikey-manager` (`ykman`), `yubico-piv-tool` (provides `libykcs11.so`), and `pcscd` through your distro package manager, and ensure the `pcscd` service is running before running `ykman piv info`.

### Build `cosign` with PKCS#11 support

PKCS#11 support in `cosign` is a compile-time build tag. Prebuilt binaries from Homebrew and GitHub Releases omit `pivkey` / `pkcs11key`, so signing with a `pkcs11:` URI fails with `This cosign was not built with pkcs11-tool support!`.

`cosign`'s PKCS#11 signer also hashes with SHA-256 whatever the key's curve, while the verifier requires SHA-384 for a P-384 key. Unpatched, `cosign sign-blob` fails its own check with `invalid signature when validating ASN.1 encoded signature`. [`cosign-pkcs11-hash-for-curve.patch`](cosign-pkcs11-hash-for-curve.patch) makes the signer hash with SHA-384 for P-384 (and SHA-512 for P-521), as `cosign` does for file and KMS keys.

Build `cosign` v3.1.6 from source with the patch, cgo, and the PKCS#11 tags:

```bash
# Requires Go and a C toolchain (on macOS: Xcode Command Line Tools).
git clone --depth 1 --branch v3.1.6 https://github.com/sigstore/cosign.git
cd cosign
git apply /path/to/eidola/docs/contributing/cosign-pkcs11-hash-for-curve.patch
CGO_ENABLED=1 go build -tags=pivkey,pkcs11key -o "$(go env GOPATH)/bin/cosign" ./cmd/cosign
```

Make sure `$(go env GOPATH)/bin` precedes any Homebrew/system `cosign` on your `PATH` (confirm with `which cosign`). *(Cloud KMS URIs such as `awskms:`, `gcpkms:`, `azurekms:`, and `hashivault:` work with stock `cosign` if you ever use KMS instead of PKCS#11.)*

## Provisioning steps

### Restrict the device to PIV over USB

Dedicate this device to release signing: enable only PIV over USB and disable all applications over NFC, if present. This reduces exposed functionality and prevents incidental use for everyday authentication. Application availability is separate from the signing key's PIN and touch policies; keep both policies `ALWAYS` as specified below.

**Existing signing keys can adopt this configuration without rotation.** These commands do not reset applications or change the PIV private key, certificate, PIN/touch policies, or hardware provenance. No trust-root update is needed. For an already provisioned key, record its Digital Signature fingerprint with `just release-list-keys` before proceeding, then follow the verification below and stop: do not repeat the subsequent factory-credential, retry-count, or key-generation steps.

Unplug other YubiKeys and select the signing device explicitly by serial. Keep only this device connected throughout the remaining provisioning steps, which use unqualified `ykman` commands.

```bash
ykman list --serials

# Replace with the signing key's actual serial:
SIGNING_YK_SERIAL='12345678'
ykman --device "$SIGNING_YK_SERIAL" info

ykman --device "$SIGNING_YK_SERIAL" config usb \
  --enable PIV \
  --disable OTP \
  --disable U2F \
  --disable FIDO2 \
  --disable OATH \
  --disable OPENPGP \
  --disable HSMAUTH
```

For an NFC-capable model only, also disable all applications over NFC. Skip this for a plain 5C:

```bash
ykman --device "$SIGNING_YK_SERIAL" config nfc --disable-all
```

USB and NFC settings are independent; disabling an application does not erase its credentials and can be reversed. See Yubico's [application configuration reference](https://docs.yubico.com/software/yubikey/tools/ykman/Config_Commands.html).

Unplug and reconnect the device, then check the configuration:

```bash
ykman --device "$SIGNING_YK_SERIAL" info
ykman --device "$SIGNING_YK_SERIAL" piv info
```

Confirm only PIV is enabled over USB and, if applicable, no applications are enabled over NFC. For an existing signing key, run `just release-list-keys` again and confirm the Digital Signature fingerprint matches both the recorded value and the pinned key. Before returning it to storage, sign and verify a harmless test message using the existing PKCS#11 setup. Listing keys alone does not exercise signing; a release-attestation dry run does not sign either. Do not reset PIV or regenerate the key to apply these settings.

### 1. Change factory credentials

Factory defaults are PIN `123456`, PUK `12345678`, and a well-known management key — change all three before generating keys:

```bash
# Optional: set retry counts FIRST — `set-retries` resets PIN and PUK to defaults.
# ykman piv access set-retries 3 3

ykman piv access change-pin    # 6–8 chars; entered per release signature
ykman piv access change-puk    # unblocks the PIN after too many wrong tries — store safely

# Generate a random management key and protect it behind the PIN:
ykman piv access change-management-key --generate --protect
```

Store the PUK as carefully as the PIN: if the PIN locks (default 3 failed attempts) and the PUK is lost, the PIV application cannot be unblocked without resetting the whole device and losing the key.

### 2. Generate the signing key on-device

```bash
ykman piv keys generate \
  --algorithm ECCP384 \
  --pin-policy ALWAYS \
  --touch-policy ALWAYS \
  9c attestant-pub.pem
```

`attestant-pub.pem` contains only the **public** key — the private key never leaves the token.

### 3. Generate a self-signed certificate into slot `9c`

`libykcs11` only exposes a slot's key as a PKCS#11 object when a certificate is stored alongside it:

```bash
ykman piv certificates generate \
  --subject "CN=Eidola Release Attestant" \
  9c attestant-pub.pem
```

### 4. Discover the PKCS#11 URI and public key

Use `release-tool`'s built-in enumerator. It reads only public objects on the token, so it **never prompts for or prints a PIN**. It prints the cosign `--key` URI (identifying the token by stable label rather than a volatile `slot-id`) and the public key (base64 SPKI DER and SHA-256 fingerprint), reconstructed identically to what `release-tool attest` derives at sign time:

```bash
just release-list-keys
```

Example output:

```text
  YubiKey PIV #12345678  (serial 12345678)
    algorithm   : ECDSA-P384
    label       : Private key for Digital Signature
    id          : 02
    fingerprint : 4e1c0a8f93b2d7e65a0f1c8b4d9e2a73f6051b8c2d4e7a9f0b3c6d8e1a2f4b7c
    spki        : MHYwEAYHKoZIzj0CAQYFK4EEACIDYgAE…
    uri         : pkcs11:token=YubiKey%20PIV%20%2312345678;id=%02;type=private?module-path=/opt/homebrew/lib/libykcs11.dylib
```

Select the **Digital Signature** entry (`id 02`, `Private key for Digital Signature`) — that is the slot `9c` key you just generated. Ignore the second entry (`id 19`, `Private key for PIV Attestation`): that is factory slot `F9`, which cannot sign releases and is used only to vouch for hardware provenance in Step 7. Any key with an algorithm the client verifier rejects is flagged with its public key omitted.

The printed `uri` contains no secret and is safe to persist as `EIDOLA_ATTESTANT_COSIGN_KEY`.

> [!WARNING]
> **Avoid `cosign pkcs11-tool list-keys-uris`.** It prints your PIV PIN in plaintext inside every URI (`…&pin-value=<PIN>`) and identifies tokens by a volatile `slot-id` that breaks cosign's interactive PIN prompt. If you ever run it and the PIN appears in a terminal log, paste, or screen share, treat the PIN as exposed and rotate it immediately with `ykman piv access change-pin`.

### 5. Generate the ML-DSA-87 key

No hardware key that signs ML-DSA is commercially available, so the post-quantum half of the pair is a passphrase-sealed key file managed by `release-tool`:

```bash
cargo run -p release-tool -- ml-dsa keygen --out ~/eidola-attestant.ml-dsa-87.json
```

It prompts for a passphrase (at least 16 characters), writes a `0600` file sealing the private seed with Argon2id + XChaCha20-Poly1305, and prints the `ml_dsa_87_spki` to pin beside the P-384 key. Run `cargo run -p release-tool -- ml-dsa public-key <file>` to print the public key and its fingerprint again without entering the passphrase.

Keep the key file — and any backup of it — only on devices under your exclusive physical control, as affirmed by the `signing_freely` attestation claim. Treat the passphrase as defense in depth, not a license to store the file in cloud sync or shared storage.

### 6. Pin the key pair

Add an entry to `trusted_attestants` in `releases/trust/trust-constants.json` with the `spki` from Step 4 as `ecdsa_p384_spki` and the `ml_dsa_87_spki` from Step 5. `crates/eidola-app-core/build.rs` embeds that file at compile time, and clients reject any attestation not signed by both keys of one pinned entry.

Add your display name and the lowercase SHA-256 fingerprint of your P-384 public key’s DER SubjectPublicKeyInfo to [the attestant roster](../../releases/trust/attestant-labels.json). A key rotation also requires updating this fingerprint.

- **Rotating a key:** Replace your entry's pair in the same release (see [`releases/README.md`](../../releases/README.md#rotating-an-attestant-key)). For a new attestant, append an entry.

If you kept `attestant-pub.pem` from Step 2, you can double-check `ecdsa_p384_spki` offline without touching the device: it is the PEM file's base64 body joined onto one line.

### 7. Capture on-device hardware provenance

Factory slot `F9` can issue a Yubico-signed attestation certificate proving that your slot `9c` key was generated on-hardware and recording its `pin-policy` and `touch-policy`. Committing this bundle lets external auditors verify the key genuinely lives on a hardware token rather than taking it on faith. **No client or build step consults this evidence** — it is strictly auditor-facing (see [`releases/trust/attestant-provenance/README.md`](../../releases/trust/attestant-provenance/README.md)).

```bash
just release-provenance-capture your-name   # captures the cert bundle + fills meta.json
just release-provenance-check               # confirms the cert matches a pinned P-384 key
```

Inspect the derived `product` string in `meta.json` to confirm it reads sensibly. (`just release-provenance-enrich` re-derives metadata fields offline from a committed cert if you ever rebuild a bundle.) `release-provenance-check` asserts that the cert's public-key fingerprint matches a key pinned in `trust-constants.json` so provenance cannot silently drift from the pinned key; verifying the chain to Yubico's root CA stays a documented `openssl` step in that README.

## Signing releases with the key

Export your attestant identity once (for example, in your shell profile or `.envrc`), using the `uri` from Step 4:

```bash
# Carries no secret — safe to persist.
export EIDOLA_ATTESTANT_COSIGN_KEY='pkcs11:token=YubiKey%20PIV%20%2312345678;id=%02;type=private?module-path=/opt/homebrew/lib/libykcs11.dylib'
export EIDOLA_ATTESTANT_ML_DSA_KEY="$HOME/eidola-attestant.ml-dsa-87.json"
export EIDOLA_ATTESTANT_ID='your-name'
export EIDOLA_ATTESTANT_NAME='Your Name'
export EIDOLA_ATTESTANT_JURISDICTION='the State of California, United States'
```

Attesting claims that you reproduced the release yourself, so build it before you sign. From a clean checkout of the tag:

```bash
just release-reproduce vX.Y.Z   # rebuild everything; prints the git commit and the manifest SHA-256
```

This is a long build and needs a Mac, because a Linux host cannot build every artifact. It needs no signing key and can run on a different machine from the one you attest on, as long as that machine is under your exclusive physical control. Keep the two values it prints. A hash that only CI has produced is not a reproduction. If your build does not match, do not attest the release.

Once CI has built and signed the tag, check it out on the machine that has your signing keys, then:

```bash
just release-verify vX.Y.Z   # check CI's signature and the committed manifest, and list the changes to review
just release-attest vX.Y.Z   # ask for your manifest SHA-256, render claims, prompt to affirm each, sign with both keys
just release-attest vX.Y.Z-rc.N --dry-run   # rehearse on a release candidate: no affirmation, signature or upload
```

`release-attest` first asks for the manifest SHA-256 your build produced and stops if it is not the published one. Check that the commit in the `manifest_reproduced` claim names the source you built before you affirm it. If you did not reproduce the release, type `skip`: the tool then leaves that claim out, and the attestation does not count toward the required minimum.

`release-verify` and `release-attest` build `release-tool` from the release the tag's manifest names as `previous_release` (or from the tag itself for the first release), in a worktree under `target/release-tool/`: a release is attested with what its predecessor's clients embed (`releases/README.md`, "Who attests a release"). The first run for a predecessor takes a full build.

For a `pkcs11:` key, `release-attest` asks for the PIN once if `COSIGN_PKCS11_PIN` is unset. It passes the prompted PIN only to cosign. The tool sets `COSIGN_PKCS11_IGNORE_CERTIFICATE` so that the Sigstore bundle carries the pinned public key instead of the slot certificate.

If the ML-DSA-87 file is missing, connect the drive and press Enter to check again. The tool checks both keys against the predecessor's pins and unseals the ML-DSA key before showing any claims. After it reports that the key is unlocked, you can disconnect the ML-DSA drive. A rejected PIN or incorrect passphrase stops the run. Check the credentials before starting again.

Review the Sigstore notice and the signing guidance. Type `yes` only for claims you affirm. To skip a claim, type `skip`, then enter a public, signed note or `/none` to omit it. Review any omissions before signing. Authorize the release transition separately. Each document has its own signing prompt. Check the filename, press Enter when ready, and touch the YubiKey when it flashes. Type `q` at the readiness prompt to cancel. The tool makes the local ML-DSA-87 signature first and verifies both signatures before upload.

A missed touch or disconnected token can return you to the readiness prompt. Press Enter to try the same document again. The tool keeps the local signature and the affirmed claims. If cosign may have already logged the signature (for example, a Rekor timeout), the tool stops. Check the existing evidence before retrying.

If the attestation uploaded but signing the transition failed, run `just release-attest vX.Y.Z --resume --dry-run` to check the uploaded evidence without either key. Then run `just release-attest vX.Y.Z --resume` to authorize and sign the pending transition. This requires a predecessor tool with `--resume` support. It refuses partial signature pairs and published releases, and never overwrites the attestation.

`release-attest` uploads your attestation and your signatures over the release statement, and nothing else. Once enough attestations are on the release and CI has uploaded the signed macOS assets, a maintainer dispatches the Publish Release workflow, which assembles `release.json` and marks the release latest ([`release-macos-signing.md`](release-macos-signing.md)).

All five values can also be passed per invocation instead of via environment variables:

```bash
just release-attest vX.Y.Z \
  --cosign-key 'pkcs11:token=YubiKey%20PIV%20%2312345678;id=%02;type=private?module-path=/opt/homebrew/lib/libykcs11.dylib' \
  --ml-dsa-key ~/eidola-attestant.ml-dsa-87.json \
  --attestant-id your-name \
  --attestant-name "Your Name" \
  --jurisdiction "the State of California, United States"
```

## Operational notes

- **Record device metadata outside the repo:** YubiKey serial (from `ykman piv info`), firmware version, pinned key fingerprints (P-384 and ML-DSA-87), and role (primary / backup), so key rotations stay unambiguous.
- **Interactive use only:** Never wire a human attestant key into unattended CI, and never weaken its PIN or touch policy to "make automation easier." CI signs `artifact-manifest.json` separately via keyless Fulcio/OIDC.
- **Firmware is fixed:** YubiKey firmware cannot be updated in place; simply record the version at provisioning time. Any YubiKey 5 series device supports `ECCP384` in PIV slot `9c`.
