-- Phase: expand
-- Requires: nothing
-- Apply: psql -X "$DATABASE_URL" -v ON_ERROR_STOP=1 -f <this file>
--
-- Comments only: a document version's first_required_at may be a future date,
-- the one the published document names. No query depends on this migration.
BEGIN;
SET LOCAL ROLE pg_database_owner;
SET LOCAL lock_timeout = '5s';
SET LOCAL statement_timeout = '10s';

COMMENT ON TABLE required_document_version IS
    'Append-only record of every legal-document version this cluster has '
    'observed as published. One row per (document, version); rows are never '
    'updated or deleted. The highest version per document is the one new '
    'accounts must accept and the only one anyone can, so monotonicity is '
    'structural — a stale poll or a website briefly serving old content '
    'inserts nothing new and can never regress the requirement. An account '
    'that has accepted an earlier version is held to the earliest '
    'first_required_at among the versions newer than it, so a later version '
    'can bring that deadline forward but never extend it. The full history '
    'answers "which version was being enforced on date X" forever (the '
    'acceptance-record counterpart in account_acceptance answers "what did '
    'this account agree to, and when"). Fed by the terms-feed poller and/or the '
    'startup env seed, both through the same insert-if-absent. Empty '
    'table = acceptance gate disabled. CI enforces that a published '
    'document''s bytes never change without a version increment, which is '
    'what makes the integer ordering trustworthy; a same-version row with '
    'a different hash is a contract violation the poller detects and '
    'refuses to record.';

COMMENT ON COLUMN required_document_version.first_required_at IS
    'When accounts that accepted an earlier version are first held to this '
    'one: the date the document names (required_from, at 12:00 UTC), or when '
    'the version was first observed if that is later or it names none. May be '
    'in the future. Never overwritten — later observations of the same '
    'version are no-ops.';

COMMENT ON TABLE account_acceptance IS
    'Append-only record of terms-of-service / privacy-policy acceptance. '
    'Each row binds an account to the SHA-256 of the exact document text it '
    'accepted (the same accept-by-hash mechanism the repository''s CLA uses), '
    'so a dispute can be resolved against the precise version in git history. '
    'Rows are never updated or deleted; re-accepting an already-accepted '
    'version is a no-op that preserves the original timestamp. The versions '
    'to accept, and when each is required, live in '
    'required_document_version (advanced by the terms-feed '
    'poller and/or seeded from server configuration).';

COMMENT ON COLUMN account_acceptance.version IS
    'The document''s front-matter version number at acceptance time, '
    'stamped from the requiring server''s view. The acceptance gate looks '
    'only at required versions newer than MAX(version), so accepting a '
    'version satisfies every earlier one.';

INSERT INTO schema_migration (number, name, previous) VALUES (4, '0004_document_required_from', 3);
COMMIT;
