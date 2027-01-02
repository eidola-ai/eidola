-- Phase: expand
-- Requires: nothing
-- Apply: psql -X "$DATABASE_URL" -v ON_ERROR_STOP=1 -f <this file>
--
-- One issuer key per domain separator and epoch, not per epoch alone. The
-- v0.2.0 calendar's epochs are 35 days long and every one begins where an
-- older, 7-day epoch did, so the older calendar's keys would otherwise hold
-- the new keys' places. Every row that satisfied the old constraint satisfies
-- this one.
--
-- An older gateway left running beside a new one issues until the next 35-day
-- boundary (2027-01-07, then 2027-02-11): it takes the new key it finds there
-- for its own epoch's, refuses it, and mints none until its next epoch, a week
-- later. Retire older gateways before then. They go on accepting the tokens they issued.
BEGIN;
SET LOCAL ROLE pg_database_owner;
SET LOCAL lock_timeout = '5s';
SET LOCAL statement_timeout = '10s';

-- squawk-ignore ban-drop-constraint -- the one added below keeps one key per epoch for each separator, and the older binary mints only when it finds no key at all for its epoch
ALTER TABLE issuer_key DROP CONSTRAINT one_key_per_epoch;
-- squawk-ignore disallowed-unique-constraint, constraint-missing-not-valid, ban-new-write-restriction -- the table holds a row per epoch, so the index is built at once, and it allows all the old one did
ALTER TABLE issuer_key ADD CONSTRAINT one_key_per_epoch UNIQUE (domain_separator, issue_from);

COMMENT ON TABLE issuer_key IS
    'Credential issuer key pairs, one per domain separator and epoch of the '
    'public issuer calendar (eidola_common::issuer_calendar: 35-day epochs '
    'from the Unix epoch; a key issues for its epoch and is accepted for one '
    'more). The private key is '
    'encrypted at rest under a TEE-held master key, with the id, public key, '
    'domain separator and all three windows bound into the encryption as '
    'associated data: a row whose plain columns were edited does not decrypt, '
    'and the gateway refuses it. The public key and domain separator are '
    'served publicly via GET /v1/keys. Race-safe provisioning is handled by '
    'serializable transactions in the application layer.';

INSERT INTO schema_migration (number, name, previous) VALUES (5, '0005_issuer_key_per_separator', 4);
COMMIT;
