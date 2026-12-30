#!/usr/bin/env bash
# Regenerate the committed OpenAPI specifications of the gateway and the
# account service.
set -euo pipefail

if ! git rev-parse --show-toplevel >/dev/null 2>&1; then
    echo "error: not in a git repository" >&2
    exit 1
fi

REPO_ROOT="$(git rev-parse --show-toplevel)"
mkdir -p "$REPO_ROOT/target"

SOURCE_SPEC="$REPO_ROOT/target/openapi_gen.json"
(cd "$REPO_ROOT" && cargo run -q -p generate-openapi > "$SOURCE_SPEC")

copy_spec() {
  local source="$1" dest="$2"
  echo "Copying OpenAPI spec..."
  echo "  Source: $source"
  echo "  Dest:   $dest"
  cp "$source" "$dest"
  chmod +w "$dest"
}

copy_spec "$SOURCE_SPEC" "$REPO_ROOT/crates/eidola-server-gateway/openapi.json"

ACCOUNTS_SPEC="$REPO_ROOT/target/openapi_accounts_gen.json"
(cd "$REPO_ROOT" && cargo run -q -p generate-openapi -- accounts > "$ACCOUNTS_SPEC")
copy_spec "$ACCOUNTS_SPEC" "$REPO_ROOT/crates/eidola-server-accounts/openapi.json"

echo "Done. Review changes and commit:"
echo "  git status"
