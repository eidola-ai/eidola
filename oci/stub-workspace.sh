#!/bin/sh
# Stubs the workspace's sources, over its manifests alone, so an image build
# can fetch and compile the dependency graph in a layer that only a manifest
# change invalidates. Each Containerfile that builds the workspace copies this
# in as `stub-workspace` and runs it in the directory holding the root
# Cargo.toml; scripts/check-oci-stub-workspace.sh rehearses the result.
#
# Every crate gets a lib.rs, and a main.rs if it declares a `[[bin]]`, so
# cargo can resolve every workspace member. A crate with build-dependencies
# also gets a build.rs: without a build script cargo never compiles those, and
# as host units (`--target` is explicit) they share nothing with the target
# graph, so the real build would compile them all.
set -eu

find . -name Cargo.toml -not -path ./Cargo.toml | while read -r manifest; do
	crate="$(dirname "$manifest")"
	mkdir -p "$crate/src"
	touch "$crate/src/lib.rs"
	if grep -q '^\[\[bin\]\]' "$manifest"; then
		echo 'fn main(){}' >"$crate/src/main.rs"
	fi
	if grep -Eq '^\[(.+\.)?build-dependencies[].]' "$manifest"; then
		echo 'fn main(){}' >"$crate/build.rs"
	fi
done
