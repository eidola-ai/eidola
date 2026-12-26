#!/usr/bin/env bash
# Builds the iOS shell with the bundle it embeds.
#   build.sh [--bundle DIR] [--release] [--device]
# --bundle  the bundle to embed (default: the app, built by ../build-bundle.sh; the tests embed
#           ../contract-test)
# --release the Release configuration, as ai.eidola.app.ios (default Debug, as ai.eidola.app.ios.dev:
#           console in the system log, inspectable)
# --device  an iPhoneOS build signed by the team in the project (needs that Apple ID in Xcode),
#           or by the team IOS_TEAM names; default is an unsigned Simulator build.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
BUNDLE=
CONFIG=Debug
DEVICE=false
while (($#)); do
  case "$1" in
    --bundle) BUNDLE="$(cd "$2" && pwd)"; shift 2 ;;
    --release) CONFIG=Release; shift ;;
    --device) DEVICE=true; shift ;;
    *) echo "unknown argument $1" >&2; exit 2 ;;
  esac
done
if [[ -z "$BUNDLE" ]]; then
  "$HERE/../build-bundle.sh" >&2
  BUNDLE="$HERE/../build/bundle"
fi
test -f "$BUNDLE/index.html" || { echo "$BUNDLE has no index.html" >&2; exit 1; }
# The digest tool refuses a file the shell would not serve; it prints the digest the shell will show.
DIGEST="$(python3 -I "$HERE/../tools/bundle_digest.py" "$BUNDLE")"
rm -rf "$HERE/build/bundle"
mkdir -p "$HERE/build"
cp -R "$BUNDLE" "$HERE/build/bundle"

if $DEVICE; then
  SDK=(-sdk iphoneos -destination generic/platform=iOS -allowProvisioningUpdates ${IOS_TEAM:+"DEVELOPMENT_TEAM=$IOS_TEAM"})
  PRODUCTS="$CONFIG-iphoneos"
else
  SDK=(-sdk iphonesimulator -destination 'generic/platform=iOS Simulator' CODE_SIGNING_ALLOWED=NO)
  PRODUCTS="$CONFIG-iphonesimulator"
fi
# The project's versions are the placeholder 0.0.0; the build carries the workspace version in
# Cargo.toml, as both the marketing version and the build number.
VERSION="$(python3 -I "$HERE/../../scripts/workspace-version.py")"
xcodebuild -project "$HERE/EidolaShell.xcodeproj" -scheme EidolaShell -configuration "$CONFIG" \
  -derivedDataPath "$HERE/build/DerivedData" "${SDK[@]}" \
  MARKETING_VERSION="$VERSION" CURRENT_PROJECT_VERSION="$VERSION" -quiet build
echo "app:    $HERE/build/DerivedData/Build/Products/$PRODUCTS/EidolaShell.app"
echo "bundle: $BUNDLE"
echo "digest: $DIGEST"
