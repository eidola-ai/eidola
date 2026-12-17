-- Phase: contract
-- Requires: every running gateway prunes nullifiers in batches by its own query (db::PRUNE_NULLIFIER_BATCH), so none calls prune_expired_nullifiers(INTERVAL); a gateway that still does logs "nullifier pruning failed" every hour once this is applied
-- Apply: psql -X "$DATABASE_URL" -v ON_ERROR_STOP=1 -f <this file>, after the last gateway that calls the function is retired
--
-- Drops the single-statement pruning function. Promote it with the same
-- change in schema.sql: remove the function, its comment and the note above it.
BEGIN;
SET LOCAL ROLE pg_database_owner;
SET LOCAL lock_timeout = '5s';
SET LOCAL statement_timeout = '1min';
-- squawk-ignore ban-drop-function -- no running gateway calls it (Requires)
DROP FUNCTION prune_expired_nullifiers(INTERVAL);
COMMIT;
