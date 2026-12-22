#!/usr/bin/env bash
# CI only. Install in the job's private temporary directory, outside the checkout.
set -euo pipefail
sudo apt-get update
sudo apt-get install -y --no-install-recommends apparmor-profiles bubblewrap ripgrep socat
profile=/usr/share/apparmor/extra-profiles/bwrap-userns-restrict
if [[ -f "$profile" && -d /sys/kernel/security/apparmor ]]; then
  sudo apparmor_parser -r "$profile"
fi

cd "$RUNNER_TEMP"
curl --fail --silent --show-error --location --retry 3 --proto '=https' \
  https://github.com/anomalyco/opencode/releases/download/v2.5.1/opencode-linux-x64.tar.gz \
  --output opencode.tar.gz
echo '44fb9fb3de611c98ea42a1f5b5fc016952044f69afafd392b86f867b64291def  opencode.tar.gz' | sha256sum --check
tar -xzf opencode.tar.gz opencode
