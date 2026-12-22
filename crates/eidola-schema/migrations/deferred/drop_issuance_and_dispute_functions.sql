-- Phase: contract
-- Requires: every running account service resolves and prunes issuances by its own queries (eidola_billing::issuance::resolve_issuance_key, PRUNE_ISSUANCE_BATCH), and every running account service, billing worker and support CLI settles disputes by its own (eidola-billing's debt module), so none calls resolve_issuance_key, prune_expired_issuances, billing_refresh_charge, billing_set_dispute_target or billing_collect_debt; once this is applied, an account service that still does fails every issuance and logs "issuance pruning failed" every hour, and a billing binary that still does fails every purchase, refund and dispute it records
-- Apply: psql -X "$DATABASE_URL" -v ON_ERROR_STOP=1 -f <this file>, after the last account service, billing worker and support CLI that call these functions are retired
--
-- Drops the issuance key check, the single-statement issuance pruning and the
-- dispute settlement functions. Promote it with the same change in
-- schema.sql: remove the five functions, the comments on them and the notes
-- above them.
BEGIN;
SET LOCAL ROLE pg_database_owner;
SET LOCAL lock_timeout = '5s';
SET LOCAL statement_timeout = '10s';
-- squawk-ignore ban-drop-function -- no running account service calls it (Requires)
DROP FUNCTION resolve_issuance_key(UUID, BYTEA, TEXT);
-- squawk-ignore ban-drop-function -- no running account service calls it (Requires)
DROP FUNCTION prune_expired_issuances(INTERVAL);
-- squawk-ignore ban-drop-function -- no running billing binary calls it (Requires)
DROP FUNCTION billing_refresh_charge(TEXT);
-- squawk-ignore ban-drop-function -- no running billing binary calls it (Requires)
DROP FUNCTION billing_set_dispute_target(TEXT, NUMERIC);
-- squawk-ignore ban-drop-function -- no running billing binary calls it (Requires)
DROP FUNCTION billing_collect_debt(TEXT);
COMMIT;
