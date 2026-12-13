#!/usr/bin/env bash
# Run as `builder` with /nix owned by builder. Same pins as cvmimage nix/install.sh.
set -Eeuo pipefail
version=$(< /source/nix/nix-version)
sha256=$(< /source/nix/nix-x86_64-linux.sha256)
store_path=$(< /source/nix/nix-x86_64-linux-store-path)
[[ "$version" =~ ^[0-9]+\.[0-9]+\.[0-9]+$ &&
   "$sha256" =~ ^[0-9a-f]{64}$ &&
   "$store_path" =~ ^/nix/store/[a-z0-9]{32}-nix- &&
   "${store_path##*-}" == "$version" ]] || exit 1
release="nix-$version-x86_64-linux"

tmp="$(mktemp -d)"
curl --retry 3 --fail --location --proto '=https' --tlsv1.2 -A curl/8 \
  --output "$tmp/$release.tar.xz" \
  "https://releases.nixos.org/nix/nix-$version/$release.tar.xz"
echo "$sha256  $tmp/$release.tar.xz" | sha256sum --check --strict
tar --extract --xz --file "$tmp/$release.tar.xz" --directory "$tmp"
"$tmp/$release/install" --no-daemon --yes --no-channel-add --no-modify-profile
rm -rf "$tmp"
nix="$HOME/.nix-profile/bin/nix"
[ "$(readlink -f "$nix")" = "$store_path/bin/nix" ] || { echo bad store path; exit 1; }
show() { "$nix" --extra-experimental-features nix-command config show "$1"; }
for kv in sandbox=true sandbox-fallback=false restrict-eval=true \
          allowed-uris=https://github.com/NixOS/nixpkgs/archive/; do
  [ "$(show "${kv%%=*}")" = "${kv#*=}" ] || { echo "bad setting $kv"; exit 1; }
done
"$nix" --version
