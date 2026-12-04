#!/usr/bin/env bash
# Regenerate the committed OpenAPI specifications: the gateway's, from
# SOURCE_SPEC when one is given (the flake's build of it) or generated here,
# and the billing server's, always generated here.
set -euo pipefail

if ! git rev-parse --show-toplevel >/dev/null 2>&1; then
    echo "error: not in a git repository" >&2
    exit 1
fi

REPO_ROOT="$(git rev-parse --show-toplevel)"
SOURCE_SPEC="${1:-}"
mkdir -p "$REPO_ROOT/target"

if [[ -z "$SOURCE_SPEC" ]]; then
  echo "No input provided. Generating locally..."
  SOURCE_SPEC="$REPO_ROOT/target/openapi_gen.json"
  (cd "$REPO_ROOT" && cargo run -q -p generate-openapi > "$SOURCE_SPEC")
fi

copy_spec() {
  local source="$1" dest="$2"
  echo "Copying OpenAPI spec..."
  echo "  Source: $source"
  echo "  Dest:   $dest"
  cp "$source" "$dest"
  chmod +w "$dest"
}

copy_spec "$SOURCE_SPEC" "$REPO_ROOT/crates/eidola-server-gateway/openapi.json"

BILLING_SPEC="$REPO_ROOT/target/openapi_billing_gen.json"
(cd "$REPO_ROOT" && cargo run -q -p generate-openapi -- billing > "$BILLING_SPEC")
copy_spec "$BILLING_SPEC" "$REPO_ROOT/crates/eidola-server-billing/openapi.json"

echo "Done. Review changes and commit:"
echo "  git status"
