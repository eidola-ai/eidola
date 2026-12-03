#!/usr/bin/env bash
# Refuse to sign a release that the clients updating to it will reject.
#
# A release's manifest signature is checked by the clients of the release
# before it, against the CI identity and issuer *they* embed: the pins in
# `releases/trust/trust-constants.json` as committed at the previous
# release, not as committed now. Moving a pin is a rotation that spans two
# releases (releases/README.md → Rotating the CI signing workflow): the
# release that commits a new pattern is still signed under the old one, and
# only the release after it is signed under the new one. This check is what
# holds that order. The signing job's identity has to match those pins and
# be bound to the tag being released, or nothing is signed and the release
# stops here, before any client can see it.
#
#   scripts/check-signing-identity.sh IDENTITY TAG [REPO]
#
# IDENTITY is the Fulcio SAN the signing job's token carries,
# `$GITHUB_SERVER_URL/$GITHUB_WORKFLOW_REF` for a top-level workflow, and
# its issuer is `$SIGNING_ISSUER` (default: GitHub Actions'). TAG is the
# tag being released; that it names the workspace version is
# scripts/check-tag-version.sh's check, which runs beside this one. REPO (default:
# this repository) must have TAG's commit checked out and its history and
# tags fetched.
#
# The previous release is the one the manifest about to be signed records,
# `previous_release` in REPO's `artifact-manifest.json`: that is what the
# signature covers, and what the next release's tool reads. The recorded
# value must be the one `scripts/previous-release.py` computes for REPO, so
# a stale or hand-edited field stops here; its tag must exist and name its
# commit, and the pins are read from that commit. A `null` previous release
# (the first release, or the first after the v0.0.x releases, which predate
# public ones) has no installed client yet: its signer is held to the pins
# of its own tree, the ones its own clients will check the next release
# against. The pattern is matched as the client matches it (`*` is any run
# of characters, everything else literal, anchored at both ends); the
# issuer, exactly.
#
# Bash, git and python3 (stdlib only); no network.
set -euo pipefail

if [ "$#" -lt 2 ] || [ "$#" -gt 3 ]; then
  echo "usage: $0 IDENTITY TAG [REPO]" >&2
  exit 2
fi
identity="$1"
tag="$2"
scripts="$(cd "$(dirname "$0")" && pwd)"
repo="${3:-$(cd "$scripts/.." && pwd)}"
issuer="${SIGNING_ISSUER:-https://token.actions.githubusercontent.com}"
constants="releases/trust/trust-constants.json"

case "$identity" in
  *"@refs/tags/$tag") ;;
  *)
    echo "error: the signing identity \`$identity\` is not bound to the tag being released ($tag)" >&2
    exit 1
    ;;
esac

recorded="$(python3 -I -c '
import json, sys
manifest = json.load(open(sys.argv[1]))
if not isinstance(manifest, dict) or "previous_release" not in manifest:
    sys.exit("error: %s records no previous_release" % sys.argv[1])
print(json.dumps(manifest["previous_release"], sort_keys=True))
' "$repo/artifact-manifest.json")"

if [ "$recorded" = "null" ]; then
  previous=""
  if ! pins="$(cat "$repo/$constants" 2>/dev/null)"; then
    echo "error: this tree has no $constants, so the identity its clients pin cannot be read" >&2
    exit 1
  fi
  source="$tag's own tree (no release precedes it)"
else
  read -r previous commit < <(printf '%s' "$recorded" | python3 -I -c '
import json, sys
value = json.load(sys.stdin)
if not isinstance(value, dict) or sorted(value) != ["git_commit", "version"]:
    sys.exit("error: previous_release is neither null nor {version, git_commit}")
print(value["version"], value["git_commit"])
')
  if [ -z "${commit:-}" ]; then
    echo "error: the manifest's previous_release is malformed: $recorded" >&2
    exit 1
  fi
  if ! tagged="$(git -C "$repo" rev-parse --verify --quiet "refs/tags/v$previous^{commit}")"; then
    echo "error: the manifest's previous release v$previous has no tag here" >&2
    exit 1
  fi
  if [ "$tagged" != "$commit" ]; then
    echo "error: the manifest names $commit for v$previous, but its tag names $tagged" >&2
    exit 1
  fi
  if ! pins="$(git -C "$repo" show "$commit:$constants" 2>/dev/null)"; then
    echo "error: v$previous has no $constants, so the identity its clients pin cannot be read" >&2
    exit 1
  fi
  source="v$previous"
fi

computed="$(python3 -I "$scripts/previous-release.py" "$repo")"
if [ "$recorded" != "$computed" ]; then
  cat >&2 <<EOF
error: artifact-manifest.json records a previous release this tree does not follow.
  recorded:  $recorded
  computed:  $computed
Refresh the manifest's release fields (scripts/artifact-manifest.sh release-fields).
EOF
  exit 1
fi

if printf '%s' "$pins" | python3 -I -c '
import json, re, sys
identity, issuer, source = sys.argv[1:]
pins = json.load(sys.stdin)
pattern = pins.get("expected_ci_identity_pattern")
pinned_issuer = pins.get("expected_ci_issuer")
if not isinstance(pattern, str) or not pattern or not isinstance(pinned_issuer, str):
    sys.exit("error: %s pins no expected_ci_identity_pattern and expected_ci_issuer" % source)
regex = ".*".join(re.escape(part) for part in pattern.split("*"))
if re.fullmatch(regex, identity, re.DOTALL) and pinned_issuer == issuer:
    print("%s pins `%s` from %s; `%s` from %s matches it." % (source, pattern, pinned_issuer, identity, issuer))
    sys.exit(0)
print("  they pin:     %s from %s" % (pattern, pinned_issuer), file=sys.stderr)
print("  this job is:  %s from %s" % (identity, issuer), file=sys.stderr)
sys.exit(1)
' "$identity" "$issuer" "$source"; then
  exit 0
fi
cat >&2 <<EOF
error: the clients that check $tag would reject its signature (pins from $source, above).
A release is signed under the identity the release before it pins
(releases/README.md → Rotating the CI signing workflow). If the pin moved
in this release, sign it from the workflow the old pin names, and move the
signing to the new workflow only after this release is out.
EOF
exit 1
