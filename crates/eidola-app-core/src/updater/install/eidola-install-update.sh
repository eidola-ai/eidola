#!/bin/sh
# Installs an Eidola update as root, from bytes only root can change.
#
#   eidola-install-update <package> <sha256>
#
# The `.deb` ships this as /usr/libexec/eidola/eidola-install-update, and the
# app runs it through `pkexec` (`updater::install::desktop`). The app checked
# the package it downloaded against the release's signed manifest, but the
# file sits in the user's profile, where anything running as that user can
# replace it before root reads it. So the check is made again here, on a copy
# in a directory only root can write, and apt installs that copy. <sha256> is
# the hash the app read from the signed manifest.
set -eu

PATH=/usr/sbin:/usr/bin:/sbin:/bin
export PATH
umask 077

APT_GET=/usr/bin/apt-get
WORK_ROOT=/var/tmp
# Far above any release: a bound on what a substituted file can make root
# copy.
MAX_BYTES=2147483648

fail() {
  status=$1
  shift
  echo "eidola-install-update: $*" >&2
  exit "$status"
}

[ $# -eq 2 ] || fail 2 "usage: eidola-install-update <package> <sha256>"
src=$1
want=$2
case $want in
  *[!0-9a-f]*) fail 2 "the expected hash must be lowercase hex" ;;
esac
[ ${#want} -eq 64 ] || fail 2 "the expected hash must be a SHA-256"
[ -f "$src" ] || fail 2 "$src is not a file"

held=$(mktemp -d "$WORK_ROOT/eidola-update.XXXXXXXXXX")
trap 'rm -rf "$held"' EXIT
trap 'exit 1' HUP INT TERM
pkg=$held/eidola.deb

# One read of the user's file. Until the hash matches, the copy may hold
# anything root can read, so it stays unreadable to everyone else.
head -c $((MAX_BYTES + 1)) < "$src" > "$pkg"
size=$(wc -c < "$pkg")
[ $((size)) -le "$MAX_BYTES" ] || fail 3 "$src is larger than any release"
got=$(sha256sum "$pkg" | cut -d ' ' -f 1)
[ "$got" = "$want" ] ||
  fail 3 "$src is not the package the update verified (its SHA-256 is $got); nothing was installed"

# The copy is the verified release now. apt reads local packages as its
# unprivileged `_apt` user where it can, so let it.
chmod 0755 "$held"
chmod 0644 "$pkg"
"$APT_GET" install -y "$pkg"
