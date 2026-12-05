# Provisioning a YubiKey as a release-attestant key

This runbook is for a release officer provisioning a fresh YubiKey 5 (such as a 5C) as the hardware half of a human release attestant — the ECDSA P-384 key pinned as `ecdsa_p384_spki` in a `trusted_attestants` entry of `releases/trust/trust-constants.json`, which signs each release attestation via `just release-attest`. The other half of the entry is an ML-DSA-87 key file `release-tool` holds ([Step 7](#7-generate-the-ml-dsa-87-key)); see [`releases/README.md`](../../releases/README.md#attestant-keys) for why an attestant signs with both.

For how human attestations fit into Eidola's trust root, see [`docs/releases.md`](../releases.md#the-compiled-in-trust-root). For rotating a key that is already in service, see [`releases/README.md`](../../releases/README.md#rotating-an-attestant-key).

> [!IMPORTANT]
> **This is the human-presence key and must require physical touch.** Do not confuse it with the separate unattended [Apple CI signing YubiKey](release-apple-signing-yubikey.md), which must **not** require touch.

## Why a YubiKey, and the four key decisions

The attestant key authorizes software updates for every client. Generating it on a purpose-built hardware token — where the private key is non-exportable and requires both a PIN and a physical touch for every signature — is materially stronger than a software key derived on a general-purpose computer, where the private key sits in RAM or on disk and can be exfiltrated if the machine is compromised.

Four decisions govern provisioning, and two of them are **immutable** once the key is generated:

- **Slot `9c` ("Digital Signature").** The PIV standard mandates that slot `9c` requires the PIN on *every* private-key operation. The other slots are wrong for this role: `9a` (Authentication) caches the PIN for the whole session, `9e` (Card Authentication) requires no PIN at all, and `9d` (Key Management) is for decryption. Slot `9c` enforces "one PIN entry → one signature" in hardware.
- **Algorithm `ECCP384` (NIST P-384).** The client verifier accepts no other classical attestant key, and requires the signature over SHA-384, which is what cosign signs for a P-384 key. Every YubiKey 5 firmware supports P-384 in PIV.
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

PKCS#11 support in `cosign` is a compile-time build tag. Prebuilt binaries from Homebrew and GitHub Releases omit `pivkey` / `pkcs11key`, so signing with a `pkcs11:` URI fails with `This cosign was not built with pkcs11-tool support!`. Build `cosign` from source with cgo and those tags enabled:

```bash
# Requires a C toolchain (on macOS: Xcode Command Line Tools).
# This is the `go install` equivalent of cosign's `cosign-pivkey-pkcs11key` Makefile target.
CGO_ENABLED=1 go install -tags=pivkey,pkcs11key github.com/sigstore/cosign/v3/cmd/cosign@latest
```

Make sure `$(go env GOPATH)/bin` precedes any Homebrew/system `cosign` on your `PATH` (confirm with `which cosign`). Use cosign v3: it signs a P-384 key over SHA-384, which the verifier requires, where v2 signs SHA-256 through PKCS#11. `release-tool attest` verifies each new signature as clients will before uploading it, so a cosign that signs otherwise stops the attestation rather than publishing one no client accepts. *(Note: `cosign-pivkey-pkcs11key` is only a Makefile target name, not a Go package path. Cloud KMS URIs such as `awskms:`, `gcpkms:`, `azurekms:`, and `hashivault:` work with stock `cosign` if you ever use KMS instead of PKCS#11.)*

## Provisioning steps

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

Use `release-tool`'s built-in enumerator. It reads only public objects on the token, so it **never prompts for or prints a PIN**. It prints the cosign `--key` URI (identifying the token by stable label rather than a volatile `slot-id`), and the public key as base64 SPKI DER with its SHA-256 fingerprint, reconstructed identically to what `release-tool attest` derives at sign time:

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

Select the **Digital Signature** entry (`id 02`, `Private key for Digital Signature`) — that is the slot `9c` key you just generated. Ignore the second entry (`id 19`, `Private key for PIV Attestation`): that is factory slot `F9`, which cannot sign releases and is used only to vouch for hardware provenance in Step 6. Any key with an algorithm the client verifier rejects, such as a P-256 key from an earlier provisioning, is flagged with its public key omitted.

The printed `uri` contains no secret and is safe to persist as `EIDOLA_ATTESTANT_COSIGN_KEY`.

> [!WARNING]
> **Avoid `cosign pkcs11-tool list-keys-uris`.** It prints your PIV PIN in plaintext inside every URI (`…&pin-value=<PIN>`) and identifies tokens by a volatile `slot-id` that breaks cosign's interactive PIN prompt. If you ever run it and the PIN appears in a terminal log, paste, or screen share, treat the PIN as exposed and rotate it immediately with `ykman piv access change-pin`.

### 5. Pin the key

Put the `spki` from Step 4 in `ecdsa_p384_spki` of your entry in `trusted_attestants` in `releases/trust/trust-constants.json`, beside the `ml_dsa_87_spki` from Step 7. `crates/eidola-app-core/build.rs` embeds that file at compile time, and clients reject any attestation not signed by both keys of one pinned entry.

- **Adding a new attestant (or rotating an active key):** Append the new entry while **keeping** any currently active entries during the overlap window, then follow the two-release procedure in [`releases/README.md`](../../releases/README.md#rotating-an-attestant-key). Never delete an active entry in the same release that introduces its replacement.

If you kept `attestant-pub.pem` from Step 2, you can double-check the value offline without touching the device: its base64 body is the `spki`.

### 6. Capture on-device hardware provenance

Factory slot `F9` can issue a Yubico-signed attestation certificate proving that your slot `9c` key was generated on-hardware and recording its `pin-policy` and `touch-policy`. Committing this bundle lets external auditors verify the key genuinely lives on a hardware token rather than taking it on faith. **No client or build step consults this evidence** — it is strictly auditor-facing (see [`releases/trust/attestant-provenance/README.md`](../../releases/trust/attestant-provenance/README.md)).

```bash
just release-provenance-capture your-name   # captures the cert bundle + fills meta.json
just release-provenance-check               # confirms the cert matches a pinned P-384 key
```

Inspect the derived `product` string in `meta.json` to confirm it reads sensibly. (`just release-provenance-enrich` re-derives metadata fields offline from a committed cert if you ever rebuild a bundle.) `release-provenance-check` asserts that the cert's public-key fingerprint matches a key pinned in `trust-constants.json` so provenance cannot silently drift from the pinned key; verifying the chain to Yubico's root CA stays a documented `openssl` step in that README.

### 7. Generate the ML-DSA-87 key

No production YubiKey signs ML-DSA, so the post-quantum half of the attestant is a key file `release-tool` generates, seals under a passphrase, and signs with in process:

```bash
cargo run -p release-tool -- ml-dsa keygen --out ~/eidola-attestant.ml-dsa-87.json
```

It asks for a passphrase twice (at least 16 characters), writes a new file readable only by you, and prints the `ml_dsa_87_spki` to pin beside the P-384 key. The file holds the public key in the clear and the key's 32-byte seed sealed with XChaCha20-Poly1305 under an Argon2id key (1 GiB, three passes) derived from the passphrase; the seal also covers the public key and the KDF parameters, so editing either makes the file unopenable rather than weaker. `cargo run -p release-tool -- ml-dsa public-key <file>` prints the public key again without the passphrase.

Keep the file, and any backup of it, on hardware under your exclusive physical control: the attestation's `signing_freely` claim affirms that the signing keys are. The passphrase protects a copy that leaves that control; it is not a reason to let one.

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

For a release tag that CI has already built and signed, check out the tag, regenerate its manifest (`just update-manifest`, which must leave the tree clean), then:

```bash
just release-verify vX.Y.Z   # check CI's signed manifest against the regenerated one; show the diff to review
just release-attest vX.Y.Z   # render claims, prompt to affirm each, sign with the YubiKey
just release-attest vX.Y.Z-rc.N --dry-run   # rehearse on a release candidate: no affirmation, signature or upload
```

Both build `release-tool` from the release the tag's manifest names as `previous_release` (or from the tag itself for the first release), in a worktree under `target/release-tool/`: a release is attested with what its predecessor's clients embed (`releases/README.md`, "Who attests a release"). The first run for a predecessor takes a full build.

When `EIDOLA_ATTESTANT_COSIGN_KEY` is a `pkcs11:` URI and `COSIGN_PKCS11_PIN` is unset, `release-attest` prompts for your PIN once (without echo) and passes it to its `cosign` subprocesses. Before showing any claim it asks for the ML-DSA-87 key file's passphrase and unseals it. After you review and affirm each claim by typing `yes`, `cosign sign-blob` asks for a physical touch on the YubiKey for each document, and the tool adds its ML-DSA-87 signature of the same bytes. (`COSIGN_PASSWORD` is unused for PKCS#11 keys; `release-tool` also checks that the two keys are the halves of one attestant the previous release pins, and refuses any other: it is built from that release, and those are the keys the clients updating to this release hold. It checks every signature against the pinned keys before uploading anything.)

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
