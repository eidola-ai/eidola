-- Phase: contract
-- Requires: every running account service records issuances and reads balances by its own queries (eidola_billing::issuance::record_credential_issuance, eidola_billing::balance::available_balance), so none calls record_credential_issuance, debit_account or available_balance; one that still does fails every issuance and balance read once this is applied
-- Apply: psql -X "$DATABASE_URL" -v ON_ERROR_STOP=1 -f <this file>, after the last account service that calls these functions is retired
--
-- Drops the issuance debit and balance functions. Promote it with the same
-- change in schema.sql (remove the three functions, their comments and the
-- notes above them, and the mentions in the credit_ledger and
-- credential_issuance comments), and move the tests that still call them
-- (eidola-billing's store and service tests, the account service's billing
-- support test) onto the account service's queries or direct SQL.
BEGIN;
SET LOCAL ROLE pg_database_owner;
SET LOCAL lock_timeout = '5s';
SET LOCAL statement_timeout = '10s';
-- squawk-ignore ban-drop-function -- no running account service calls it (Requires)
DROP FUNCTION record_credential_issuance(UUID, BYTEA, BYTEA, TEXT, BIGINT);
-- squawk-ignore ban-drop-function -- no running account service calls it (Requires)
DROP FUNCTION debit_account(UUID, BIGINT, TEXT, TEXT, TEXT, BOOLEAN, TEXT, TEXT);
-- squawk-ignore ban-drop-function -- no running account service calls it (Requires)
DROP FUNCTION available_balance(UUID);
COMMIT;
