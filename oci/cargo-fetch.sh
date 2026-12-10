#!/bin/sh
# `cargo fetch` for the image builds, through the build-input mirror when
# CRATES names it (docs/contributing/build-input-mirror.md). Each Containerfile
# that fetches crates copies this in as `cargo-fetch`, calls it where it would
# call `cargo fetch`, and declares `ARG CRATES=""` in the same stage.
#
# With CRATES empty, this is `cargo fetch`.
#
# With CRATES set to the proxy's crates.io registry (CI sets
# `http://127.0.0.1:5055/crates/`), cargo fetches the same packages through
# the proxy instead: the same index files, and the same packages, each checked
# against the lockfile's checksum as it is downloaded and unpacked exactly as
# from crates.io. Cargo keeps them under directories named after the proxy's
# registry; they are then moved to the directories named after crates.io, as
# though cargo had fetched them from there. (The proxy gives each index file an
# ETag, without which cargo would not use its cached copy offline.) The
# offline build that follows reads crates.io's index and packages from those
# directories and compiles the same files at the same paths under the same
# package identities, so its binaries are byte for byte those a plain fetch
# gives. That matters because the paths are compiled into binaries.
#
# The build reads each package's own manifest, and the index only to resolve
# what the lockfile already pins, so a wrong index can make it fail but cannot
# change what it builds. Git dependencies are fetched from their repositories
# either way.
set -eu

if [ -z "${CRATES:-}" ]; then
	exec cargo fetch "$@"
fi

registry="${CARGO_HOME:-$HOME/.cargo}/registry"
# The directory name cargo derives from crates.io's source: its host and a
# hash of the source.
crates_io=index.crates.io-1949cf8c6b5b557f

cargo fetch "$@" \
	--config "source.crates-io.replace-with = 'build-input-mirror'" \
	--config "source.build-input-mirror.registry = 'sparse+$CRATES'"

# The proxy's registry is the one directory not named for crates.io. An
# earlier fetch may have filled crates.io's directories already: an entry
# there stays, being the same file or package.
for part in index cache src; do
	mkdir -p "$registry/$part/$crates_io"
	for dir in "$registry/$part"/*; do
		if [ "$(basename "$dir")" = "$crates_io" ]; then
			continue
		fi
		if [ "$part" = index ]; then
			# The index cache, one file per package name, by path.
			cp -R "$dir/." "$registry/$part/$crates_io/"
		else
			for entry in "$dir"/* "$dir"/.[!.]*; do
				[ -e "$entry" ] || continue
				target="$registry/$part/$crates_io/$(basename "$entry")"
				if [ ! -e "$target" ]; then
					mv "$entry" "$target"
				fi
			done
		fi
		rm -rf "$dir"
	done
done
