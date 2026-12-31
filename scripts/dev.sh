#!/usr/bin/env bash
# Start the local CPU stack, detached: scripts/dev.sh [--container|--host].
# Both modes run a catalog Qwen3.5-2B node, two mock attestation shims, the
# account service and TLS Postgres. --host leaves the gateway to
# `just dev-gateway`.
# Downloads ~4.6 GB of pinned weights once (Python 3.11+); set
# EIDOLA_DEV_WEIGHTS_DIR to reuse an existing catalog-exact checkpoint.
# Stripe test billing (the webhook listener and the billing worker) starts
# when STRIPE_API_KEY is set.
# Stop with `just down`; data and weights survive.
set -euo pipefail
cd "$(dirname "$0")/.."
MODE=container
case "${1:-}" in
    --container|"") ;;
    --host) MODE=host ;;
    -h|--help) sed -n '2,/^set /p' "$0" | sed '$d;s/^# \{0,1\}//'; exit 0 ;;
    *) echo "Usage: $0 [--container|--host]" >&2; exit 1 ;;
esac
[ "$#" -le 1 ] || { echo "Too many arguments" >&2; exit 1; }
python3 -I -c 'import tomllib' || { echo 'Python 3.11+ is required' >&2; exit 1; }
docker info >/dev/null

# Let Compose resolve .env, interpolation and exported overrides once. Never
# source a user-written dotenv file as shell. This temporary file has secrets.
config=$(mktemp)
trap 'rm -f "$config"' EXIT
export DEV_MODEL_SHA256
DEV_MODEL_SHA256=$(python3 -I -c 'import tomllib; print(tomllib.load(open("models/qwen/qwen3.5-2b.toml", "rb"))["sha256"])')
docker compose --profile '*' config --format json > "$config"
config_env() {
    python3 -I -c 'import json,sys; print(json.load(open(sys.argv[1]))["services"][sys.argv[2]]["environment"].get(sys.argv[3]) or "", end="")' "$config" "$1" "$2"
}
STRIPE_API_KEY=$(config_env accounts STRIPE_API_KEY)
export STRIPE_API_KEY
weights=$(python3 -I -c 'import json,sys; print(next(v["source"] for v in json.load(open(sys.argv[1]))["services"]["engine"]["volumes"] if v["target"] == "/weights"))' "$config")
if [ -d "$weights" ] && [ -n "$(ls -A "$weights")" ]; then
    # The downloader also reuses complete files, and can resume after a failed
    # first fetch. It refuses a changed existing file rather than overwriting it.
    echo "==> Checking/reusing Qwen3.5-2B at $weights..."
else
    echo "==> Downloading Qwen3.5-2B (~4.6 GB) to $weights..."
fi
python3 -I scripts/weights-hash.py download models/qwen/qwen3.5-2b.toml "$weights"

echo '==> Building native CPU development image and Postgres...'
CARGO_PROFILE="${CARGO_PROFILE:-docker-dev}" docker buildx bake local postgres
if [ -n "$STRIPE_API_KEY" ]; then
    docker buildx bake stripe-cli
fi
./scripts/dev-postgres-tls.sh
export DATABASE_SSL_CERT
DATABASE_SSL_CERT=$(cat .dev-certs/postgres/ca.pem)
docker compose up -d --wait --wait-timeout 120 postgres
schema=$(docker compose exec -T postgres psql -U eidola -d eidola -tAc \
    "SELECT 1 FROM information_schema.tables WHERE table_schema='public' AND table_name='account'")
if [ -z "$schema" ]; then
    docker compose exec -T postgres psql -U eidola -d eidola \
        -v ON_ERROR_STOP=1 -f - -q < crates/eidola-schema/schema.sql
else
    echo '==> Keeping existing database (just db-reset recreates it).'
fi

# Reconcile mode changes: never leave a container gateway occupying the host
# gateway's port, or old billing workers using a previous set of credentials.
if [ "$MODE" = host ]; then
    docker compose --profile gateway stop gateway
fi
if [ -z "$STRIPE_API_KEY" ]; then
    docker compose --profile stripe --profile billing stop stripe-cli billing-worker
fi

export SHIM_UPSTREAM_URL
if [ "$MODE" = container ]; then
    SHIM_UPSTREAM_URL=http://gateway:8080
    engine_url=https://engine-shim:8443
else
    SHIM_UPSTREAM_URL=http://host.docker.internal:8080
    engine_url=https://localhost:8453
fi
# Placement still names a weights hash and one deployment, never a tag.
# The local gateway accepts only this mock deployment; a production gateway
# ignores the row even if accidentally pointed at this database.
docker compose exec -T postgres psql -U eidola -d eidola -v ON_ERROR_STOP=1 \
    -v model="$DEV_MODEL_SHA256" -v url="$engine_url" <<'SQL'
BEGIN;
INSERT INTO engine_placement(model_id, deployment, base_url, enabled)
VALUES (:'model', '4242424242424242424242424242424242424242424242424242424242424242', :'url', true)
ON CONFLICT (model_id, base_url) DO UPDATE
SET deployment = EXCLUDED.deployment, enabled = true, updated_at = now();
DELETE FROM engine_placement
WHERE model_id = :'model'
  AND deployment = '4242424242424242424242424242424242424242424242424242424242424242'
  AND base_url <> :'url';
COMMIT;
SQL

# Engine readiness includes the checkpoint load; the shim is healthy only
# when its TLS endpoint can reach the node. Roots are separate from the
# client-facing shim, so its first boot never races certificate generation.
docker compose up -d --wait --wait-timeout 600 engine engine-shim
services=(shim accounts)
profiles=()
[ "$MODE" != container ] || { services+=(gateway); profiles+=(--profile gateway); }
export STRIPE_WEBHOOK_SECRET=""
if [ -n "$STRIPE_API_KEY" ]; then
    # Compose validates the listener's services across profiles even with
    # --no-deps, so enable both profiles for this one-off command too.
    STRIPE_WEBHOOK_SECRET=$(docker compose --profile billing --profile stripe run --rm --no-deps stripe-cli listen --print-secret)
    [ -n "$STRIPE_WEBHOOK_SECRET" ] || { echo 'No Stripe webhook secret returned' >&2; exit 1; }
    services+=(billing-worker stripe-cli)
    profiles+=(--profile billing --profile stripe)
fi
docker compose ${profiles[@]+"${profiles[@]}"} up -d --wait --wait-timeout 120 "${services[@]}"

# Always write a complete, safely shell-quoted host environment, including
# the resolved dotenv values. `just dev-gateway` sources only this file.
python3 -I - "$config" <<'PY'
import json, os, shlex, sys, tempfile
values = json.load(open(sys.argv[1]))["services"]["gateway"]["environment"]
values.update(DATABASE_URL="postgres://eidola@localhost/eidola?sslmode=verify-full",
              DATABASE_SSL_CERT=open(".dev-certs/postgres/ca.pem").read(),
              DEV_ENGINE_CERT_DIR=os.path.abspath(".dev-certs/engine"))
fd, path = tempfile.mkstemp(prefix=".env.local.", dir=".")
with os.fdopen(fd, "w") as f:
    f.write("# Generated by scripts/dev.sh. Use with just dev-gateway after just services.\n")
    for key, value in values.items():
        f.write(f"{key}={shlex.quote(str(value or ''))}\n")
os.replace(path, ".env.local")
PY
cat <<EOT

==> Local CPU stack is running ($MODE mode).
    Gateway shim:   https://localhost:8443 -> $SHIM_UPSTREAM_URL
    CPU engine:     https://localhost:8453 (mock attestation, Qwen3.5-2B)
    Account service: http://localhost:8081
    PostgreSQL:     localhost:5432 (verified TLS)
EOT
[ "$MODE" != host ] || echo '    Start the host gateway: just dev-gateway'
cat <<'EOT'

    Configure the client: just client-local
    Create an account:    just run cli account create --accept-terms
    Fund that account:    just dev-credit <account-uuid>
    Chat:                 just run cli chat --model qwen3.5-2b@eidola "Say hello briefly."
    Logs:                 docker compose logs -f
    Stop:                 just down

The CPU reference executor is for validation; generation is slow. Other
catalog models have no local placement. Stripe is optional for chat; set a
Stripe test key in .env to exercise checkout and its webhooks and worker too.
EOT
