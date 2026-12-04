#!/usr/bin/env bash
# Focused space-view test, without the billing Docker stack. The development
# bundle uses the existing model stub. Owns its simulator, never another app's
# profile. DEVICE_TYPE can select an iPad mini; SHOTS are in the xcresult.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
source "$HERE/simulator.sh"
UDID="$(simulator_udid "${UI_SIMULATOR:-eidola-shared-space}")"
xcrun simctl boot "$UDID" 2>/dev/null || true
xcrun simctl bootstatus "$UDID" -b >/dev/null
PORT="${STUB_PORT:-8890}"
OUT="$HERE/build/space-ui"
mkdir -p "$OUT"
python3 "$HERE/../tools/openai_stub.py" --port "$PORT" --delay 0.01 >"$OUT/stub.log" 2>&1 &
STUB=$!
trap 'kill "$STUB" 2>/dev/null || true' EXIT
BUNDLE="${SPACE_UI_BUNDLE:-$HERE/../build/bundle-dev}"
if [[ -z "${SPACE_UI_BUNDLE:-}" ]]; then
  "$HERE/../build-bundle.sh" --dev-backend "http://127.0.0.1:$PORT" --out "$BUNDLE"
fi
"$HERE/build.sh" --bundle "$BUNDLE"
xcrun simctl uninstall "$UDID" ai.eidola.app.ios.dev 2>/dev/null || true
xcodebuild -project "$HERE/EidolaShell.xcodeproj" -scheme EidolaShell \
  -configuration Debug -derivedDataPath "$HERE/build/DerivedData" -destination "id=$UDID" \
  -resultBundlePath "$OUT/run-$(date +%s).xcresult" \
  -only-testing:EidolaShellUITests/PhoneUITests/testConversation \
  -collect-test-diagnostics never CODE_SIGNING_ALLOWED=NO test
