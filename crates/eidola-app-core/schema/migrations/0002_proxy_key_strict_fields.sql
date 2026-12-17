-- A proxy key says how the proxy treats a member of a request that
-- Eidola's request type does not name: dropped (`strict_fields` 0, every
-- key's setting until its reader changes it) or refused.

ALTER TABLE proxy_key ADD COLUMN strict_fields INTEGER NOT NULL DEFAULT 0 CHECK (
    strict_fields IN (0, 1)
);
