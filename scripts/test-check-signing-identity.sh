#!/usr/bin/env bash
# Teeth for scripts/check-signing-identity.sh, over a throwaway git history
# whose releases pin the CI identity the way releases/trust/ does and whose
# manifests record their previous release the way artifact-manifest.json
# does. Bash, git and python3 only; no network.
set -euo pipefail

root="$(cd "$(dirname "$0")/.." && pwd)"
check="$root/scripts/check-signing-identity.sh"
previous_release="$root/scripts/previous-release.py"
work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT

repo="$work/repo"
base="https://github.com/eidola-ai/eidola/.github/workflows"
old="$base/tinfoil-build.yml"
new="$base/sign-release.yml"
issuer="https://token.actions.githubusercontent.com"

git init -q "$repo"
git -C "$repo" config user.email test@example.invalid
git -C "$repo" config user.name test
git -C "$repo" config commit.gpgsign false
git -C "$repo" config tag.gpgsign false
git -C "$repo" commit -q --allow-empty -m "before any release"

# Commit a tree at VERSION pinning PATTERN. Its manifest records RECORDED as
# its previous release, or by default what scripts/previous-release.py
# computes, as `scripts/artifact-manifest.sh` would.
tree() {
  local version="$1" pattern="$2" recorded="${3:-}"
  printf '[workspace.package]\nversion = "%s"\n' "$version" > "$repo/Cargo.toml"
  if [ "$pattern" = "-" ]; then
    rm -rf "$repo/releases"
  else
    mkdir -p "$repo/releases/trust"
    printf '{"expected_ci_identity_pattern": "%s", "expected_ci_issuer": "%s"}\n' \
      "$pattern" "$issuer" > "$repo/releases/trust/trust-constants.json"
  fi
  if [ -z "$recorded" ]; then
    recorded="$(python3 -I "$previous_release" "$repo")"
  fi
  printf '{"previous_release": %s}\n' "$recorded" > "$repo/artifact-manifest.json"
  git -C "$repo" add -A
  git -C "$repo" commit -q --allow-empty -m "$version pinning $pattern, after $recorded"
}

commit_of() {
  git -C "$repo" rev-parse "refs/tags/$1^{commit}"
}

failures=0
expect() {
  local want="$1" name="$2" identity="$3" tag="$4" at="${5:-$repo}" got=pass
  "$check" "$identity" "$tag" "$at" > "$work/out" 2>&1 || got=fail
  if [ "$got" = "$want" ]; then
    echo "ok: $name ($got)"
  else
    echo "FAIL: $name: expected $want, got $got" >&2
    sed 's/^/  /' "$work/out" >&2
    failures=$((failures + 1))
  fi
}

# The first release follows nothing: no installed client pins anything yet,
# so its signer is held to the pins of its own tree.
tree 0.0.8 "$old@refs/tags/v*"
expect pass "a release with no predecessor is held to its own pins" \
  "$old@refs/tags/v0.0.8" v0.0.8
expect fail "and only to them" \
  "$new@refs/tags/v0.0.8" v0.0.8
git -C "$repo" tag v0.0.8

# The v0.0.x releases predate the public ones and are recorded as no
# previous release at all.
tree 0.1.0 "$old@refs/tags/v*"
expect pass "a v0.0.x predecessor binds nothing; the tree's own pins do" \
  "$old@refs/tags/v0.1.0" v0.1.0
expect fail "so another workflow cannot sign the first public release" \
  "$new@refs/tags/v0.1.0" v0.1.0
expect fail "the tag binding holds" \
  "$old@refs/tags/v0.0.9" v0.1.0
git -C "$repo" tag v0.1.0

# The release that moves the pin: its own tree names the new workflow, and
# its clients will require it, but it is checked by v0.1.0's clients.
tree 0.1.1 "$new@refs/tags/v*"
expect pass "the pin-moving release is signed by the old workflow" \
  "$old@refs/tags/v0.1.1" v0.1.1
expect fail "signing moved in the same release as the pin" \
  "$new@refs/tags/v0.1.1" v0.1.1
git -C "$repo" tag v0.1.1

tree 0.1.2 "$new@refs/tags/v*"
expect pass "the release after it is signed by the new workflow" \
  "$new@refs/tags/v0.1.2" v0.1.2
expect fail "and the old workflow can no longer sign" \
  "$old@refs/tags/v0.1.2" v0.1.2
expect fail "an identity bound to another tag" \
  "$new@refs/tags/v0.1.1" v0.1.2
expect fail "another repository's workflow of the same name" \
  "https://github.com/someone-else/eidola/.github/workflows/sign-release.yml@refs/tags/v0.1.2" v0.1.2
expect fail "a tag that is not a release" \
  "$new@refs/tags/latest" latest
SIGNING_ISSUER="https://token.example.invalid" expect fail "a token from another issuer" \
  "$new@refs/tags/v0.1.2" v0.1.2

# The manifest's record is what gets signed, so it has to be the one the
# tree computes, and its tag has to agree with it.
v011="$(commit_of v0.1.1)"
v010="$(commit_of v0.1.0)"
tree 0.1.2 "$new@refs/tags/v*" null
expect fail "a manifest recording no previous release when there is one" \
  "$new@refs/tags/v0.1.2" v0.1.2
tree 0.1.2 "$new@refs/tags/v*" "{\"git_commit\": \"$v010\", \"version\": \"0.1.0\"}"
expect fail "a stale previous release, whose pins would let the old workflow sign" \
  "$old@refs/tags/v0.1.2" v0.1.2
tree 0.1.2 "$new@refs/tags/v*" "{\"git_commit\": \"$v010\", \"version\": \"0.1.1\"}"
expect fail "a previous release whose tag names another commit" \
  "$new@refs/tags/v0.1.2" v0.1.2
tree 0.1.2 "$new@refs/tags/v*" "{\"git_commit\": \"$v011\", \"version\": \"0.1.5\"}"
expect fail "a previous release with no tag" \
  "$new@refs/tags/v0.1.2" v0.1.2
tree 0.1.2 "$new@refs/tags/v*" "{\"git_commit\": \"$v011\", \"tag\": \"v0.1.1\", \"version\": \"0.1.1\"}"
expect fail "a previous release with a field the record does not have" \
  "$new@refs/tags/v0.1.2" v0.1.2
tree 0.1.2 "$new@refs/tags/v*"
expect pass "and the recomputed record passes again" \
  "$new@refs/tags/v0.1.2" v0.1.2
git -C "$repo" tag v0.1.2

# Versions order numerically: v0.1.10 follows v0.1.9, though it sorts
# before it as text, so v0.1.11's clients-to-satisfy are v0.1.10's.
tree 0.1.9 "$old@refs/tags/v*"
git -C "$repo" tag v0.1.9
tree 0.1.10 "$new@refs/tags/v*"
git -C "$repo" tag v0.1.10
tree 0.1.11 "$old@refs/tags/v*"
expect pass "the previous release is the highest version, not the last in text order" \
  "$new@refs/tags/v0.1.11" v0.1.11

# A pre-release is checked by the last final release, and is never a
# previous release itself: no client installs one. It is tagged on a
# commit building its final version.
tree 1.0.0 "$old@refs/tags/v*"
expect pass "a release candidate is checked by the last final release" \
  "$new@refs/tags/v1.0.0-rc.1" v1.0.0-rc.1
expect fail "not by its own pins" \
  "$old@refs/tags/v1.0.0-rc.1" v1.0.0-rc.1
git -C "$repo" tag v1.0.0-rc.1
(
  cd "$repo"
  python3 -I "$root/scripts/review-promotion.py" --prompt-only \
    --expect-range "$(commit_of v0.1.10)..$(git rev-parse HEAD)" > "$work/candidate"
  grep -Fq "v0.1.10" "$work/candidate"
)
tree 1.0.0 "$old@refs/tags/v*"
expect pass "a release candidate's pin binds nothing" \
  "$new@refs/tags/v1.0.0" v1.0.0
expect fail "the previous final release's pin still does" \
  "$old@refs/tags/v1.0.0" v1.0.0
git -C "$repo" tag v1.0.0

# A promotion can precede the version bump. The advisory review should
# cover changes since the latest final release, even when that final has
# the same workspace version. The signing guard's rule stays unchanged.
tree 1.0.0 "$old@refs/tags/v*"
(
  cd "$repo"
  review="$root/scripts/review-promotion.py"
  prior="$(commit_of v1.0.0)"
  current="$(git rev-parse HEAD)"
  python3 -I "$review" --summary > "$work/summary"
  grep -Fq -- "--expect-range $prior..$current" "$work/summary"
  python3 -I "$review" --prompt-only --expect-range "$prior..$current" > "$work/prompt"
  grep -Fq "git diff $prior $current" "$work/prompt"
  if python3 -I "$review" --prompt-only --expect-range "$prior..$prior" >/dev/null 2>&1; then
    echo "FAIL: promotion review accepted a stale candidate" >&2
    exit 1
  fi
)

# Tags that are not releases are not previous releases, wherever they sit.
tree 1.0.1 "$new@refs/tags/v*"
git -C "$repo" tag immut-test-1
git -C "$repo" tag v1.0.1+build.1
tree 1.0.2 "$old@refs/tags/v*"
expect pass "a non-release tag in the history is ignored" \
  "$old@refs/tags/v1.0.2" v1.0.2

# A release on another line is not in this one's history.
git -C "$repo" checkout -q -b other HEAD~1
tree 1.5.0 "$new@refs/tags/v*"
git -C "$repo" tag v1.5.0
git -C "$repo" checkout -q -
tree 2.0.0 "$new@refs/tags/v*"
expect pass "a release outside the tag's history is ignored" \
  "$old@refs/tags/v2.0.0" v2.0.0

# A shallow clone cannot see the history the record is checked against,
# even with every tag fetched.
git clone -q --depth 1 "file://$repo" "$work/shallow"
git -C "$work/shallow" fetch -q --depth 1 origin 'refs/tags/*:refs/tags/*'
expect fail "a shallow clone" \
  "$old@refs/tags/v2.0.0" v2.0.0 "$work/shallow"

# A previous release without trust constants cannot be satisfied knowingly.
tree 2.0.0 -
git -C "$repo" tag v2.0.0
tree 2.0.1 "$new@refs/tags/v*"
expect fail "a previous release with no readable pin" \
  "$new@refs/tags/v2.0.1" v2.0.1

if [ "$failures" -gt 0 ]; then
  echo "check-signing-identity: $failures failure(s)" >&2
  exit 1
fi
echo "check-signing-identity: all cases behaved as documented."
