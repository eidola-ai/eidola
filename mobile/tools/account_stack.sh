#!/usr/bin/env bash
# The account side of the local dev stack, for the phone interface's UI tests, over the compose
# stack's TLS-only PostgreSQL, everything else cargo-built on this machine:
#   - the real gateway, behind an attesting tinfoil-shim-mock;
#   - the real billing server, the account service the gateway names (`GET /v1/billing`), with
#     tools/billing_edge_stub.py in front of it standing in for the payment processor (the billing
#     server runs without a Stripe key), behind a second tinfoil-shim-mock serving only as its TLS
#     front (the app reaches the account service over plain TLS and never asks it to attest).
# Both fronts' certificates chain to the one TLS root in DIR/certs. The terms gate is on, pinned
# to this checkout's www/pages/terms.md and privacy.md, so the first run's consent page has
# documents to show.
#   account_stack.sh up DIR [ADDRESS]  starts it; writes DIR/eidola.json (what a development bundle
#                                      is told to trust: the gateway shim's port, its hardware CAs,
#                                      the TLS root, its measurement) and DIR/pids; logs to DIR.
#                                      ADDRESS is where the phone reaches this machine (default
#                                      127.0.0.1; the Android emulator's is 10.0.2.2): the gateway
#                                      names the account service there.
#   account_stack.sh down DIR          stops what `up` started (and the database container)
# Both certificates also name 10.0.2.2 and ADDRESS. With ACCOUNT_STACK_HOST set to this machine's
# LAN address, both fronts listen on the LAN and their certificates name that address too, for a
# physical device. Needs docker (the database) and the database image `just services` builds.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
CMD="${1:-}"
DIR="${2:-}"
ADDRESS="${3:-127.0.0.1}"
[[ ( "$CMD" == up || "$CMD" == down ) && -n "$DIR" ]] || { echo "usage: account_stack.sh up DIR [ADDRESS] | down DIR" >&2; exit 2; }
mkdir -p "$DIR" && DIR="$(cd "$DIR" && pwd)"
GATEWAY_PORT=18080
EDGE_PORT=18081
BILLING_PORT=18082
SHIM_PORT=18446
BILLING_FRONT_PORT=18447
MEASUREMENT="$(printf '5e%.0s' $(seq 48))"
HOST_DATA="$(printf '0%.0s' $(seq 64))"
# Development only, not secrets: the billing server's issuance-authorization seed and its public
# half, the key the gateway accepts authorizations under.
ISSUANCE_SIGNING_KEY="$(printf '11%.0s' $(seq 32))"
ISSUANCE_AUTHORITY_KEYS=d04ab232742bb4ab3a1368bd4615e4e6d0224ab71a016baf8520a332c9778737

if [[ "$CMD" == down ]]; then
  [[ -f "$DIR/pids" ]] && while read -r pid; do kill "$pid" 2>/dev/null || true; done <"$DIR/pids"
  rm -f "$DIR/pids"
  (cd "$ROOT" && docker compose stop postgres >/dev/null 2>&1) || true
  exit 0
fi

sha256() { if command -v sha256sum >/dev/null; then sha256sum "$@"; else shasum -a 256 "$@"; fi; }
wait_port() { for _ in $(seq 120); do nc -z 127.0.0.1 "$1" 2>/dev/null && return 0; sleep 0.5; done; echo "nothing on $1" >&2; return 1; }

# The database: TLS only, its root trusted by the gateway and the billing server.
(cd "$ROOT" && ./scripts/dev-postgres-tls.sh >/dev/null && docker compose up -d postgres >/dev/null)
# Ready means the server the image ends on, the one with TLS on: on a new volume the image first
# runs a server without it to apply its init scripts, then stops it, so a plain readiness check can
# pass just before the database goes down to restart.
for i in $(seq 60); do
  [[ "$(cd "$ROOT" && docker compose exec -T postgres psql -U eidola -d eidola -tAc 'SHOW ssl' 2>/dev/null)" == on ]] && break
  [[ $i == 60 ]] && { echo "postgres did not start" >&2; exit 1; }
  sleep 1
done
PRESENT="$(cd "$ROOT" && docker compose exec -T postgres psql -U eidola -d eidola -tAc \
  "SELECT 1 FROM information_schema.tables WHERE table_schema='public' AND table_name='account'" 2>/dev/null || true)"
if [[ -z "$PRESENT" ]]; then
  (cd "$ROOT" && docker compose exec -T postgres psql -U eidola -d eidola -v ON_ERROR_STOP=1 \
    -f /docker-entrypoint-initdb.d/schema.sql -q)
fi

(cd "$ROOT" && cargo build -q -p eidola-server-gateway -p eidola-server-billing -p tinfoil-shim-mock)
BIN="${CARGO_TARGET_DIR:-$ROOT/target}/debug"
DATABASE_URL="postgres://eidola@localhost/eidola?sslmode=verify-full"
DATABASE_SSL_CERT="$(cat "$ROOT/.dev-certs/postgres/ca.pem")"
LAN="${ACCOUNT_STACK_HOST:-}"
BIND=127.0.0.1
[[ -n "$LAN" ]] && BIND=0.0.0.0
NAMES="10.0.2.2${LAN:+,$LAN}"
case ",localhost,127.0.0.1,$NAMES," in *",$ADDRESS,"*) ;; *) NAMES="$NAMES,$ADDRESS" ;; esac
: >"$DIR/pids"

env -i PATH="$PATH" HOME="$HOME" \
  DATABASE_URL="$DATABASE_URL" DATABASE_SSL_CERT="$DATABASE_SSL_CERT" \
  BIND_ADDR="127.0.0.1:$BILLING_PORT" \
  ISSUANCE_SIGNING_KEY="$ISSUANCE_SIGNING_KEY" \
  TERMS_OF_SERVICE_SHA256="$(sha256 "$ROOT/www/pages/terms.md" | cut -d' ' -f1)" \
  TERMS_OF_SERVICE_URL=https://www.eidola.ai/terms/ \
  PRIVACY_POLICY_SHA256="$(sha256 "$ROOT/www/pages/privacy.md" | cut -d' ' -f1)" \
  PRIVACY_POLICY_URL=https://www.eidola.ai/privacy/ \
  "$BIN/eidola-server-billing" >"$DIR/billing.log" 2>&1 &
echo $! >>"$DIR/pids"
wait_port "$BILLING_PORT"
# The first acceptance submission is refused, so the first run meets an account created with its
# agreement unrecorded (and a checkout refused for it) and records it again.
python3 "$HERE/billing_edge_stub.py" --port "$EDGE_PORT" --upstream "http://127.0.0.1:$BILLING_PORT" --refuse-terms 1 \
  >"$DIR/edge.log" 2>&1 &
echo $! >>"$DIR/pids"
wait_port "$EDGE_PORT"
mkdir -p "$DIR/certs"
CERT_DIR="$DIR/certs" LISTEN_ADDR="$BIND:$BILLING_FRONT_PORT" UPSTREAM_URL="http://127.0.0.1:$EDGE_PORT" \
  EXTRA_TLS_NAMES="$NAMES" "$BIN/tinfoil-shim-mock" >"$DIR/billing-front.log" 2>&1 &
echo $! >>"$DIR/pids"
wait_port "$BILLING_FRONT_PORT"

env -i PATH="$PATH" HOME="$HOME" \
  DATABASE_URL="$DATABASE_URL" DATABASE_SSL_CERT="$DATABASE_SSL_CERT" \
  CREDENTIAL_MASTER_KEY="$(printf '0%.0s' $(seq 64))" \
  BIND_ADDR="127.0.0.1:$GATEWAY_PORT" \
  ENGINE_TOKEN=dev-engine-token-not-a-secret \
  BILLING_BASE_URL="https://$ADDRESS:$BILLING_FRONT_PORT" \
  ISSUANCE_AUTHORITY_KEYS="$ISSUANCE_AUTHORITY_KEYS" \
  "$BIN/eidola-server-gateway" >"$DIR/gateway.log" 2>&1 &
echo $! >>"$DIR/pids"
wait_port "$GATEWAY_PORT"
# Started once the billing front is up, so the two never race to create the certificates.
CERT_DIR="$DIR/certs" LISTEN_ADDR="$BIND:$SHIM_PORT" UPSTREAM_URL="http://127.0.0.1:$GATEWAY_PORT" \
  DEV_MEASUREMENT="$MEASUREMENT" EXTRA_TLS_NAMES="$NAMES" "$BIN/tinfoil-shim-mock" >"$DIR/shim.log" 2>&1 &
echo $! >>"$DIR/pids"
wait_port "$SHIM_PORT"

python3 - "$DIR" "$SHIM_PORT" "$MEASUREMENT" "$HOST_DATA" >"$DIR/eidola.json" <<'PY'
import json, sys
d, port, measurement, host_data = sys.argv[1:]
pem = lambda name: open(f"{d}/certs/{name}").read()
print(json.dumps({
    "port": int(port), "measurement": measurement, "host_data": host_data, "guest_policy": "0x30133",
    "ark_pem": pem("ark.pem"), "ask_pem": pem("ask.pem"), "tls_ca_pem": pem("tls-ca.pem"),
}, indent=1))
PY
echo "account stack: shim https://127.0.0.1:$SHIM_PORT -> gateway :$GATEWAY_PORT, which names" \
  "https://$ADDRESS:$BILLING_FRONT_PORT -> edge :$EDGE_PORT -> billing server :$BILLING_PORT; $DIR/eidola.json"
