-- Every request this app sends is in the Record, written by the transport.
-- A request names its own destination (`origin`, `transport`); a
-- `connection` row is kept only for an attested connection, and names
-- neither a provider nor a close.
--
-- A request that went over an unattested connection keeps that
-- connection's base URL and route, which is what the Record showed for it,
-- and stops naming the connection.

ALTER TABLE request ADD COLUMN origin TEXT;
ALTER TABLE request ADD COLUMN transport TEXT;

UPDATE request
SET origin = (SELECT c.base_url FROM connection c WHERE c.id = request.connection_id),
    transport = (SELECT c.transport FROM connection c WHERE c.id = request.connection_id)
WHERE connection_id IS NOT NULL;

UPDATE request
SET connection_id = NULL
WHERE connection_id IN (SELECT id FROM connection WHERE attestation_hash IS NULL);

CREATE TABLE connection_next (
    id                TEXT PRIMARY KEY,        -- UUIDv7
    base_url          TEXT NOT NULL,           -- the origin it was opened to
    transport         TEXT NOT NULL CHECK (transport IN (
                          'tor', 'clearnet', 'ohttp', 'socks5h'
                      )),
    attestation_hash  TEXT REFERENCES attestation(hash),
    opened_at         INTEGER NOT NULL,
    created_at        INTEGER NOT NULL
);

INSERT INTO connection_next (id, base_url, transport, attestation_hash, opened_at, created_at)
SELECT id, base_url, transport, attestation_hash, opened_at, created_at
FROM connection
WHERE attestation_hash IS NOT NULL;

DROP TABLE connection;
ALTER TABLE connection_next RENAME TO connection;

CREATE INDEX idx_connection_attestation
    ON connection (attestation_hash)
    WHERE attestation_hash IS NOT NULL;
