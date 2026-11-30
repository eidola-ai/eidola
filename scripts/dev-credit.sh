#!/usr/bin/env bash
# A disposable local account's seed money. Deliberately uses only the Compose
# Postgres container's Unix socket, never DATABASE_URL or a remote endpoint.
set -euo pipefail
cd "$(dirname "$0")/.."
account=${1:-}
credits=${2:-1000000}
[[ "$account" =~ ^[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}$ ]] || {
    echo 'Usage: just dev-credit <account-uuid> [positive-credits]' >&2; exit 1;
}
[[ "$credits" =~ ^[1-9][0-9]{0,9}$ ]] || { echo 'Credits must be 1..9999999999' >&2; exit 1; }
docker compose exec -T postgres psql -U eidola -d eidola -v ON_ERROR_STOP=1 \
    -v account="$account" -v credits="$credits" <<'SQL'
BEGIN;
-- gset fails on no row: a missing or closed account receives nothing.
SELECT id FROM account WHERE id = :'account'::uuid AND billing_state = 'open' FOR UPDATE \gset
INSERT INTO credit_ledger(account_id, delta, reason, memo)
VALUES (:'id'::uuid, :'credits'::bigint, 'manual_adjustment', 'Local development seed credits');
COMMIT;
SQL
