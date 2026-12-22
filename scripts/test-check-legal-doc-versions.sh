#!/usr/bin/env bash
# Drive scripts/check-legal-doc-versions.sh over a throwaway repository: the
# version steps, and every way `required_from` can be written.
set -euo pipefail

script="$(cd "$(dirname "$0")" && pwd)/check-legal-doc-versions.sh"
work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT
cd "$work"
failures=0

doc() { printf '+++\ntitle = "T"\n%s\n+++\n\nrequired_from = body text\n' "$1"; }

git init -q
mkdir -p www/pages
doc 'version = 1' >|www/pages/terms.md
doc 'version = 1' >|www/pages/privacy.md
git add .
git -c user.name=t -c user.email=t@example.invalid -c commit.gpgsign=false commit -qm base

expect() {
  local want="$1" front="$2" got
  doc "$front" >|www/pages/terms.md
  if "$script" HEAD >/dev/null 2>&1; then got=pass; else got=fail; fi
  if [ "$got" != "$want" ]; then
    printf 'FAIL: expected %s, got %s:\n%s\n' "$want" "$got" "$front" >&2
    failures=$((failures + 1))
  fi
}
dated() { expect "$1" "$(printf 'version = 2\n%s' "$2")"; }

expect pass 'version = 1'
expect pass 'version = 2'
expect fail 'version = 3'
expect fail "$(printf 'version = 1\nrequired_from = "2027-01-01"')"

dated pass 'required_from = "2027-01-01"'
dated pass 'required_from="2028-02-29"  '
dated pass 'required_from = "2027-08-09"'
dated fail 'required_from = "2027-02-29"'
dated fail 'required_from = "2100-02-29"'
dated fail 'required_from = "2027-04-31"'
dated fail 'required_from = "2027-00-10"'
dated fail 'required_from = "2027-13-01"'
dated fail 'required_from = "2027-04-00"'
dated fail 'required_from = "2027-4-1"'
dated fail 'required_from = "2027/01/01"'
dated fail 'required_from = "0227-01-01"'
dated fail 'required_from = "2027-01-01T00:00:00Z"'
dated fail 'required_from = ""'
dated fail 'required_from = 2027-01-01'
dated fail "required_from = '2027-01-01'"
dated fail 'required_from = "2027-01-01" # note'
dated fail '# required_from = "2027-01-01"'
dated fail '"required_from" = "2027-01-01"'
dated fail 'required_from'
dated fail "$(printf 'required_from = "2027-01-01"\r')"
dated fail "$(printf 'required_from = "2027-01-01"\nrequired_from = "2027-01-01"')"

if [ "$failures" -ne 0 ]; then
  echo "$failures case(s) failed" >&2
  exit 1
fi
echo "check-legal-doc-versions: all cases pass"
