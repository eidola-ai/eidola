-- Phase: expand
-- Requires: 0001 and 0002 are applied (checked below)
-- Apply: psql -X "$DATABASE_URL" -v ON_ERROR_STOP=1 -f <this file>, then grant the gateway, account service and billing roles SELECT (number) on schema_migration, before deploying a binary whose readiness reads it
--
-- Records which migrations a database has had. The first row covers every
-- migration before it, so this file checks that 0001 and 0002 took effect
-- before it says so. It also checks that everything in `public` belongs to
-- pg_database_owner, the role it and every later migration run as, since only
-- an object's owner may change it. Each later migration records itself, and its row names
-- the one before it, so a migration applied twice or out of order fails.
BEGIN;
SET LOCAL ROLE pg_database_owner;
SET LOCAL lock_timeout = '5s';
SET LOCAL statement_timeout = '10s';

DO $$
DECLARE
    v_stray TEXT;
BEGIN
    SELECT string_agg(o.name, ', ' ORDER BY o.name) INTO v_stray FROM (
        SELECT c.relname::TEXT AS name FROM pg_class c
        WHERE c.relnamespace = 'public'::regnamespace AND c.relkind IN ('r', 'p', 'v', 'm', 'S')
          AND c.relowner <> 'pg_database_owner'::regrole
        UNION ALL
        SELECT p.oid::regprocedure::TEXT FROM pg_proc p
        WHERE p.pronamespace = 'public'::regnamespace
          AND p.proowner <> 'pg_database_owner'::regrole
          AND NOT EXISTS (SELECT 1 FROM pg_depend d
                          WHERE d.classid = 'pg_proc'::regclass AND d.objid = p.oid
                            AND d.deptype = 'e')
    ) o;
    IF v_stray IS NOT NULL THEN
        RAISE EXCEPTION 'not owned by pg_database_owner: %', v_stray
            USING HINT = 'ALTER each one''s owner to pg_database_owner first, or recreate a development database.';
    END IF;
    IF (SELECT count(*) FROM pg_index
        WHERE indexrelid IN (to_regclass('public.idx_ledger_account_lots'),
                             to_regclass('public.idx_ledger_account_history'))
          AND indisvalid) <> 2
       OR to_regclass('public.idx_ledger_account_balance') IS NOT NULL THEN
        RAISE EXCEPTION 'migration 0001 is not applied, or left an INVALID index: apply it first';
    END IF;
    IF (SELECT pg_get_expr(d.adbin, d.adrelid)
        FROM pg_attribute a JOIN pg_attrdef d ON d.adrelid = a.attrelid AND d.adnum = a.attnum
        WHERE a.attrelid = 'public.credit_ledger'::regclass AND a.attname = 'created_at')
       IS DISTINCT FROM 'clock_timestamp()' THEN
        RAISE EXCEPTION 'migration 0002 is not applied: apply it first';
    END IF;
END;
$$;

CREATE TABLE schema_migration (
    number     BIGINT PRIMARY KEY CHECK (number > 0),
    name       TEXT NOT NULL UNIQUE,
    previous   BIGINT REFERENCES schema_migration(number),
    applied_at TIMESTAMPTZ NOT NULL DEFAULT clock_timestamp(),
    applied_by TEXT NOT NULL DEFAULT session_user,
    CONSTRAINT follows_previous CHECK (previous = number - 1)
);
COMMENT ON TABLE schema_migration IS
    'The numbered migrations this database has had. The lowest row stands for '
    'itself and every migration before it: a database made from schema.sql '
    'starts with one row, for the newest migration at the time. A binary is '
    'ready only once the migration it needs, or a later one, is here.';
COMMENT ON COLUMN schema_migration.previous IS
    'The migration before this one, which must be here already; NULL only on '
    'the lowest row.';

INSERT INTO schema_migration (number, name) VALUES (3, '0003_schema_migration');
COMMIT;
