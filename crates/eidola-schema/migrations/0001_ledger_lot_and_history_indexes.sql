-- Phase: expand
-- Requires: nothing
-- Apply: psql -X "$DATABASE_URL" -v ON_ERROR_STOP=1 -f <this file>, before deploying an account service that pages the ledger or debits by its own query
-- Transaction: none
--
-- Builds the account's lot index (balance and debit allocation, index-only
-- over unexpired entries) and its history index (the ledger endpoint's
-- pages), each without blocking writes. The lot index's key starts with the
-- balance index's whole key, so every query that used the balance index,
-- including the functions older account services call, is served by the lot
-- index, and the balance index is dropped here too. A failed CREATE INDEX
-- CONCURRENTLY leaves an INVALID index of that name: drop it and run the file
-- again.
SET lock_timeout = '5s';
CREATE INDEX CONCURRENTLY IF NOT EXISTS idx_ledger_account_lots
    ON credit_ledger (account_id, expires_at, purchase_id) INCLUDE (delta);
CREATE INDEX CONCURRENTLY IF NOT EXISTS idx_ledger_account_history
    ON credit_ledger (account_id, created_at, id);
DROP INDEX CONCURRENTLY IF EXISTS idx_ledger_account_balance;
