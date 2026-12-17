-- Phase: expand
-- Requires: nothing
-- Apply: psql -X "$DATABASE_URL" -v ON_ERROR_STOP=1 -f <this file>, before deploying an account service that pages the ledger
--
-- Ledger entries take their time when they are written, under the account
-- lock every writer holds until it commits, rather than when their
-- transaction began, so an account's entries commit in (created_at, id)
-- order. Existing entries keep their times. Changing a default takes a brief
-- exclusive lock on credit_ledger; lock_timeout makes a blocked attempt fail
-- instead of queueing every ledger query behind it, and it can be rerun.
BEGIN;
SET LOCAL lock_timeout = '5s';
SET LOCAL statement_timeout = '10s';
-- squawk-ignore ban-set-default -- older binaries' entries move from their transaction's start to their insert, and no reader compares the two
ALTER TABLE credit_ledger ALTER COLUMN created_at SET DEFAULT clock_timestamp();
COMMENT ON COLUMN credit_ledger.created_at IS
    'When this ledger entry was written in our system, by the clock read at '
    'the insert (not the transaction''s start). Every writer holds the account '
    'row lock until it commits, so an account''s entries commit in '
    '(created_at, id) order and the ledger endpoint''s cursor never passes an '
    'entry that commits later. NOT the upstream event timestamp — for that, '
    'look up the stripe_event_id via Stripe''s API.';
COMMIT;
