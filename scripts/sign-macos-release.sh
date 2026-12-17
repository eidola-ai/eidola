#!/usr/bin/env bash
# Developer ID signing and notarization of a release's macOS app, and the
# detached signature material that binds the signed app back to the
# reproducible unsigned build.
#
# The input is the unsigned shipping zip a release publishes
# (`eidola-gui-macos-universal-unsigned.zip`), whose sha256 the tag's
# `artifact-manifest.json` records under `eidola-gui-macos-universal-zip`.
# Every command checks that first, and `sign` checks it before it touches
# any secret. The outputs are the two files the release carries beside it:
#
#   Eidola-<version>-macos-universal.zip                    the signed app
#   eidola-gui-<version>-macos-universal.sigbundle.zip      its detached signatures
#
# Commands:
#
#   check   --unsigned ZIP --manifest JSON
#       The unsigned zip's sha256 against the manifest row. No secrets.
#
#   sign    --unsigned ZIP --manifest JSON --version X.Y.Z --out DIR
#       macOS only. Signs inside-out (every other Mach-O in Contents/MacOS,
#       then the bundle) with the hardened runtime and a secure timestamp,
#       notarizes, staples, and verifies the packed result with codesign,
#       spctl and stapler. Writes the signed zip to DIR.
#
#   detach  --unsigned ZIP --shipped ZIP --manifest JSON --version X.Y.Z --out DIR
#           [--release-tool PATH]
#       Any platform. Lifts the signatures into the detached layout with
#       `release-tool apple detach`, packs them, and checks the three files
#       with `release-tool apple check-signed` and `scripts/verify-apple.sh`.
#       Writes the signature bundle to DIR.
#
#   all     --unsigned ZIP --manifest JSON --version X.Y.Z --out DIR
#           [--release-tool PATH]
#       `sign`, then `detach` over its output: the by-hand path on a Mac.
#
#   cleanup
#       Deletes the temporary keychain and key files `sign` creates, if any
#       remain. `sign` does this itself on every exit it can trap.
#
# `sign` reads these from the environment, and nothing else secret:
#
#   APPLE_DEVELOPER_ID_P12_BASE64     the Developer ID Application identity (.p12), base64
#   APPLE_DEVELOPER_ID_P12_PASSWORD   its export password
#   APPLE_NOTARY_API_KEY_P8_BASE64    an App Store Connect API key (.p8), base64
#   APPLE_NOTARY_API_KEY_ID           that key's ID
#   APPLE_NOTARY_API_ISSUER_ID        its issuer ID
#
# The signing identity is the one Developer ID Application identity the
# .p12 holds; no name is configured. Each variable is removed from the
# environment once consumed, and the keychain and key file are deleted as
# soon as notarization returns, so nothing after that — stapling, packing,
# the release tool, cargo — runs with a secret in reach.
#
# Signing follows the detached-signature contract
# (`crates/eidola-apple/AGENTS.md`): only Mach-Os in Contents/MacOS can be
# carried, so a Mach-O anywhere else, a nested bundle or a symlink is
# refused before signing; no `--deep`; extended attributes are cleared so
# codesign seals nothing the unsigned build does not hold; the only files
# signing may add are `_CodeSignature/CodeResources` and the stapled ticket.
# The repository has no entitlements for the app, so none are passed.
#
# Containers are packed by `scripts/pack-shipping-zip.sh`, the recipe the
# unsigned zip is built with.

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MANIFEST_KEY="eidola-gui-macos-universal-zip"
SECRET_VARS="APPLE_DEVELOPER_ID_P12_BASE64 APPLE_DEVELOPER_ID_P12_PASSWORD APPLE_NOTARY_API_KEY_P8_BASE64 APPLE_NOTARY_API_KEY_ID APPLE_NOTARY_API_ISSUER_ID"
# Where `sign` keeps the keychain and key files, so `cleanup` can find them
# from another process.
SECRETS_DIR="${RUNNER_TEMP:-${TMPDIR:-/tmp}}"
SECRETS_DIR="${SECRETS_DIR%/}/eidola-apple-signing"
KEYCHAIN="$SECRETS_DIR/signing.keychain-db"

usage() {
  sed -n '2,/^$/{s/^# \{0,1\}//;p;}' "${BASH_SOURCE[0]}" >&2
  exit 2
}

die() {
  echo "sign-macos-release: $*" >&2
  exit 1
}

absolute() {
  case "$1" in
  /*) printf '%s\n' "$1" ;;
  *) printf '%s\n' "$PWD/$1" ;;
  esac
}

sha256_of() {
  if command -v sha256sum >/dev/null 2>&1; then
    sha256sum "$1" | cut -d' ' -f1
  else
    shasum -a 256 "$1" | cut -d' ' -f1
  fi
}

command="${1:-}"
[ -n "$command" ] || usage
shift

unsigned=""
shipped=""
manifest=""
version=""
out=""
release_tool=""
while [ "$#" -gt 0 ]; do
  case "$1" in
  --unsigned) unsigned="$(absolute "${2:?--unsigned needs a path}")"; shift 2 ;;
  --shipped) shipped="$(absolute "${2:?--shipped needs a path}")"; shift 2 ;;
  --manifest) manifest="$(absolute "${2:?--manifest needs a path}")"; shift 2 ;;
  --version) version="${2:?--version needs a value}"; shift 2 ;;
  --out) out="$(absolute "${2:?--out needs a path}")"; shift 2 ;;
  --release-tool) release_tool="$(absolute "${2:?--release-tool needs a path}")"; shift 2 ;;
  -h | --help) usage ;;
  *) die "unknown argument: $1" ;;
  esac
done

require() {
  local name value
  for name in "$@"; do
    case "$name" in
    unsigned) value="$unsigned" ;;
    shipped) value="$shipped" ;;
    manifest) value="$manifest" ;;
    version) value="$version" ;;
    out) value="$out" ;;
    esac
    [ -n "$value" ] || die "$command needs --$name"
  done
}

check_version() {
  # The asset names carry it, and a client reads nothing else of it.
  [[ "$version" =~ ^[0-9]+\.[0-9]+\.[0-9]+(-[0-9A-Za-z.-]+)?$ ]] ||
    die "--version must be the tag without its v (X.Y.Z or X.Y.Z-PRE): $version"
}

shipped_name() { printf 'Eidola-%s-macos-universal.zip\n' "$version"; }
sigbundle_name() { printf 'eidola-gui-%s-macos-universal.sigbundle.zip\n' "$version"; }

# ── check ────────────────────────────────────────────────────────────────

check_unsigned() {
  [ -f "$unsigned" ] || die "no such file: $unsigned"
  [ -f "$manifest" ] || die "no such file: $manifest"
  local recorded actual
  recorded="$(python3 -I - "$manifest" "$MANIFEST_KEY" <<'PY'
import json, re, sys
with open(sys.argv[1], "rb") as f:
    manifest = json.load(f)
row = manifest.get("artifacts", {}).get(sys.argv[2])
if not isinstance(row, dict):
    sys.exit("artifact-manifest.json records no `{}` row".format(sys.argv[2]))
value = row.get("sha256")
if not isinstance(value, str) or not re.fullmatch(r"sha256:[0-9a-f]{64}", value):
    sys.exit("`{}`'s sha256 is not `sha256:<64 lowercase hex>`: {!r}".format(sys.argv[2], value))
print(value[len("sha256:"):])
PY
  )" || die "cannot read the $MANIFEST_KEY row from $manifest"
  actual="$(sha256_of "$unsigned")"
  if [ "$actual" != "$recorded" ]; then
    die "$unsigned has sha256 $actual, but $manifest records $recorded for $MANIFEST_KEY"
  fi
  echo "unsigned build matches the manifest's $MANIFEST_KEY row: sha256:$actual"
}

# The one `.app` at the root of an extracted container; refuses a wrapper,
# a second entry or no bundle at all.
sole_app() {
  local root="$1" label="$2" entries
  entries="$(find "$root" -mindepth 1 -maxdepth 1 | wc -l | tr -d ' ')"
  [ "$entries" = 1 ] || die "the $label container's root must hold exactly one .app, not $entries entries"
  local app
  app="$(find "$root" -mindepth 1 -maxdepth 1 -type d -name '*.app')"
  [ -n "$app" ] || die "the $label container's root holds no .app bundle"
  printf '%s\n' "$app"
}

# ── cleanup ──────────────────────────────────────────────────────────────

cleanup_secrets() {
  if [ -e "$KEYCHAIN" ] && command -v security >/dev/null 2>&1; then
    # Also takes it off the search list.
    security delete-keychain "$KEYCHAIN" >/dev/null 2>&1 || true
  fi
  rm -rf "$SECRETS_DIR"
}

drop_secret_env() {
  local name
  for name in $SECRET_VARS; do
    unset "$name"
  done
}

# ── sign ─────────────────────────────────────────────────────────────────

is_macho() {
  case "$(od -An -N4 -tx1 <"$1" | tr -d ' \n')" in
  feedfacf | cffaedfe | feedface | cefaedfe | cafebabe | bebafeca | cafebabf | bfbafeca) return 0 ;;
  *) return 1 ;;
  esac
}

# What signing will change, and what the detached contract can carry back.
# Returns the nested executables to sign, innermost first.
plan_nested_code() {
  local app="$1" main="$2" path rel
  path="$(find "$app" -type l -print -quit)"
  [ -z "$path" ] || die "${path#"$app/"} is a symlink, which the detached contract refuses"
  for rel in Contents/Frameworks Contents/PlugIns Contents/Library Contents/XPCServices Contents/Helpers Contents/SharedSupport; do
    [ ! -e "$app/$rel" ] || die "the bundle has $rel; nested bundles are outside the detached contract"
  done
  if [ -n "$(find "$app/Contents/MacOS" -mindepth 1 ! -type f -print -quit)" ]; then
    die "Contents/MacOS holds something other than regular files"
  fi
  while IFS= read -r path; do
    case "$path" in
    "$app/Contents/MacOS/"*) ;;
    *) if is_macho "$path"; then
      die "${path#"$app/"} is a Mach-O outside Contents/MacOS, which the detached contract cannot carry"
    fi ;;
    esac
  done < <(find "$app" -type f | LC_ALL=C sort)
  [ -f "$app/Contents/MacOS/$main" ] || die "the bundle has no Contents/MacOS/$main (CFBundleExecutable)"
  while IFS= read -r path; do
    is_macho "$path" || die "${path#"$app/"} is not a Mach-O; Contents/MacOS may hold only executables"
    [ "$(basename "$path")" = "$main" ] || printf '%s\n' "$path"
  done < <(find "$app/Contents/MacOS" -mindepth 1 -maxdepth 1 -type f | LC_ALL=C sort)
}

sign_release() {
  [ "$(uname -s)" = Darwin ] || die "sign runs on macOS only (codesign, notarytool, stapler)"
  local name
  for name in codesign security xcrun ditto spctl xattr plutil openssl zip unzip; do
    command -v "$name" >/dev/null 2>&1 || die "sign requires $name"
  done

  # Everything that can be refused without a key is refused here.
  local work
  work="$(mktemp -d "${TMPDIR:-/tmp}/eidola-macos-sign.XXXXXX")"
  # shellcheck disable=SC2064 # expand now: $work is local
  trap "cleanup_secrets; rm -rf '$work'" EXIT
  trap 'exit 1' HUP INT TERM

  mkdir "$work/tree"
  unzip -q "$unsigned" -d "$work/tree"
  local app main
  app="$(sole_app "$work/tree" unsigned)"
  main="$(plutil -extract CFBundleExecutable raw -o - "$app/Contents/Info.plist")" ||
    die "cannot read CFBundleExecutable from the bundle's Info.plist"
  chmod -R u+w "$app"
  # A downloaded or extracted copy can carry provenance or quarantine
  # attributes; codesign would seal what the unsigned build does not hold.
  xattr -cr "$app"
  # To a file rather than through a pipe, so a refusal stops the script.
  plan_nested_code "$app" "$main" >"$work/nested"
  local nested=()
  local path
  while IFS= read -r path; do
    nested+=("$path")
  done <"$work/nested"

  mkdir -p "$out"
  [ ! -e "$out/$(shipped_name)" ] || die "$out/$(shipped_name) already exists"

  for name in $SECRET_VARS; do
    [ -n "${!name:-}" ] || die "sign needs $name in the environment"
  done

  # ── secrets in reach from here until notarization returns ──
  cleanup_secrets
  (umask 077 && mkdir -p "$SECRETS_DIR")
  local keychain_password
  keychain_password="$(openssl rand -hex 32)"
  security create-keychain -p "$keychain_password" "$KEYCHAIN"
  security set-keychain-settings -lut 7200 "$KEYCHAIN"
  security unlock-keychain -p "$keychain_password" "$KEYCHAIN"
  (umask 077 && printf '%s' "$APPLE_DEVELOPER_ID_P12_BASE64" | base64 --decode >"$SECRETS_DIR/identity.p12") ||
    die "APPLE_DEVELOPER_ID_P12_BASE64 is not base64"
  security import "$SECRETS_DIR/identity.p12" -k "$KEYCHAIN" -f pkcs12 \
    -P "$APPLE_DEVELOPER_ID_P12_PASSWORD" -T /usr/bin/codesign >/dev/null ||
    die "cannot import the Developer ID identity (wrong password, or not a .p12)"
  rm -f "$SECRETS_DIR/identity.p12"
  unset APPLE_DEVELOPER_ID_P12_BASE64 APPLE_DEVELOPER_ID_P12_PASSWORD
  security set-key-partition-list -S apple-tool:,apple:,codesign: -s \
    -k "$keychain_password" "$KEYCHAIN" >/dev/null
  # On the search list so codesign can build the chain from what the .p12
  # carries; deleting the keychain takes it off again.
  local search=()
  while IFS= read -r path; do
    path="${path#"${path%%[![:space:]]*}"}"
    path="${path#\"}"
    path="${path%\"}"
    [ -z "$path" ] || search+=("$path")
  done < <(security list-keychains -d user)
  security list-keychains -d user -s "$KEYCHAIN" ${search[@]+"${search[@]}"}
  unset keychain_password

  # Exactly one valid Developer ID Application identity, named by its
  # SHA-1 so nothing else in any keychain can be picked instead.
  local identities identity
  identities="$(security find-identity -v -p codesigning "$KEYCHAIN" |
    awk '/"Developer ID Application: / { print $2 }')"
  [ -n "$identities" ] ||
    die "the .p12 holds no valid Developer ID Application identity (an invalid one is usually a missing intermediate: export the .p12 with its certificate chain)"
  [ "$(printf '%s\n' "$identities" | wc -l | tr -d ' ')" = 1 ] ||
    die "the .p12 holds more than one Developer ID Application identity"
  identity="$identities"
  echo "signing as $(security find-identity -v -p codesigning "$KEYCHAIN" | awk -v id="$identity" '$2 == id { $1 = ""; $2 = ""; sub(/^ +/, ""); print }')"

  # Inside-out, never --deep: each nested executable, then the bundle,
  # which signs the main executable and seals the rest.
  for path in ${nested[@]+"${nested[@]}"} "$app"; do
    echo "codesign ${path#"$work/tree/"}"
    codesign --force --timestamp --options runtime \
      --sign "$identity" --keychain "$KEYCHAIN" "$path"
  done
  codesign --verify --strict --verbose=2 "$app"

  security delete-keychain "$KEYCHAIN"

  (umask 077 && printf '%s' "$APPLE_NOTARY_API_KEY_P8_BASE64" | base64 --decode >"$SECRETS_DIR/notary-key.p8") ||
    die "APPLE_NOTARY_API_KEY_P8_BASE64 is not base64"
  unset APPLE_NOTARY_API_KEY_P8_BASE64
  # A transport for the submission only; what ships is packed below.
  ditto -c -k --keepParent "$app" "$work/notarize.zip"
  local args=(--key "$SECRETS_DIR/notary-key.p8"
    --key-id "$APPLE_NOTARY_API_KEY_ID" --issuer "$APPLE_NOTARY_API_ISSUER_ID")
  echo "submitting to the Apple notary service"
  local submitted=0
  xcrun notarytool submit "$work/notarize.zip" "${args[@]}" \
    --wait --timeout 2h --output-format json >"$work/notary.json" || submitted=$?
  local status id
  status="$(python3 -I -c 'import json, sys; print(json.load(open(sys.argv[1])).get("status", ""))' "$work/notary.json" 2>/dev/null || true)"
  id="$(python3 -I -c 'import json, sys; print(json.load(open(sys.argv[1])).get("id", ""))' "$work/notary.json" 2>/dev/null || true)"
  echo "notarization ${id:-(no id)}: ${status:-(no status)}"
  if [ "$submitted" -ne 0 ] || [ "$status" != Accepted ]; then
    cat "$work/notary.json" >&2 || true
    if [ -n "$id" ]; then
      xcrun notarytool log "$id" "${args[@]}" >&2 || true
    fi
    die "notarization did not succeed"
  fi
  cleanup_secrets
  drop_secret_env
  # ── no secret in reach from here ──

  xcrun stapler staple "$app"

  pack "$work/tree" "$out/$(shipped_name)"

  # Verified as it ships: extracted from the packed zip, as a download is.
  mkdir "$work/verify"
  ditto -x -k "$out/$(shipped_name)" "$work/verify"
  local shipped_app
  shipped_app="$(sole_app "$work/verify" shipped)"
  codesign --verify --deep --strict --verbose=2 "$shipped_app"
  spctl --assess --type execute -vv "$shipped_app"
  xcrun stapler validate "$shipped_app"
  shipped="$out/$(shipped_name)"
  echo "signed: $shipped (sha256:$(sha256_of "$shipped"))"
}

pack() {
  "$REPO_ROOT/scripts/pack-shipping-zip.sh" "$1" "$2"
}

# ── detach ───────────────────────────────────────────────────────────────

release_tool_run() {
  if [ -n "$release_tool" ]; then
    "$release_tool" "$@"
  else
    (cd "$REPO_ROOT" && cargo run -q --locked -p release-tool -- "$@")
  fi
}

detach_release() {
  [ -f "$shipped" ] || die "no such file: $shipped"
  [ -z "$release_tool" ] || [ -x "$release_tool" ] || die "not an executable: $release_tool"
  local work
  work="$(mktemp -d "${TMPDIR:-/tmp}/eidola-macos-detach.XXXXXX")"
  # shellcheck disable=SC2064 # expand now: $work is local
  trap "rm -rf '$work'" EXIT
  trap 'exit 1' HUP INT TERM

  mkdir "$work/unsigned" "$work/shipped"
  unzip -q "$unsigned" -d "$work/unsigned"
  unzip -q "$shipped" -d "$work/shipped"
  local unsigned_app shipped_app
  unsigned_app="$(sole_app "$work/unsigned" unsigned)"
  shipped_app="$(sole_app "$work/shipped" shipped)"
  [ "$(basename "$unsigned_app")" = "$(basename "$shipped_app")" ] ||
    die "the unsigned build holds $(basename "$unsigned_app") but the signed one holds $(basename "$shipped_app")"

  mkdir -p "$out"
  [ ! -e "$out/$(sigbundle_name)" ] || die "$out/$(sigbundle_name) already exists"
  release_tool_run apple detach "$shipped_app" "$unsigned_app" "$work/detached" >/dev/null
  pack "$work/detached" "$out/$(sigbundle_name)"

  release_tool_run apple check-signed \
    --unsigned-artifact "$unsigned" \
    --signature-bundle "$out/$(sigbundle_name)" \
    --shipped-artifact "$shipped" \
    --manifest "$manifest"
  (cd "$REPO_ROOT" && EIDOLA_RELEASE_TOOL="$release_tool" \
    ./scripts/verify-apple.sh "$unsigned" "$out/$(sigbundle_name)")
  echo "signature bundle: $out/$(sigbundle_name) (sha256:$(sha256_of "$out/$(sigbundle_name)"))"
}

case "$command" in
check)
  require unsigned manifest
  check_unsigned
  ;;
sign)
  require unsigned manifest version out
  check_version
  check_unsigned
  sign_release
  ;;
detach)
  require unsigned shipped manifest version out
  check_version
  check_unsigned
  drop_secret_env
  detach_release
  ;;
all)
  [ -z "$shipped" ] || die "all signs the app itself; --shipped is for detach"
  require unsigned manifest version out
  check_version
  [ ! -e "$out/$(sigbundle_name)" ] || die "$out/$(sigbundle_name) already exists"
  check_unsigned
  # Each runs in its own subshell, so each one's exit trap fires when it
  # finishes; the secrets are gone before detach builds or runs anything.
  (sign_release)
  shipped="$out/$(shipped_name)"
  (drop_secret_env; detach_release)
  ;;
cleanup)
  cleanup_secrets
  ;;
-h | --help | help) usage ;;
*) die "unknown command: $command" ;;
esac
