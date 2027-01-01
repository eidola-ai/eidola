-- v0.2.0's issuer calendar has longer epochs, numbered afresh, and a new domain
-- separator. The record of which key each epoch had is kept per separator, and
-- starts empty: no number in the old one names an epoch of the new calendar.
DROP TABLE issuer_key_epoch;
CREATE TABLE issuer_key_epoch (
    backend_id    TEXT NOT NULL REFERENCES backend(id),
    backend_role  TEXT NOT NULL DEFAULT 'gateway' CHECK (backend_role = 'gateway'),
    scope         TEXT NOT NULL,
    domain_separator TEXT NOT NULL,
    epoch         INTEGER NOT NULL,
    issuer_key_id TEXT NOT NULL,
    -- ms since epoch; for the reader, nothing decides on it.
    first_seen    INTEGER NOT NULL,

    PRIMARY KEY (backend_id, scope, domain_separator, epoch),
    FOREIGN KEY (backend_id, backend_role) REFERENCES backend(id, role)
);

-- No v0.2.0 gateway accepts a credential from before the change, or answers for
-- one, so both deadlines of every key pass now: what is left shows as expired,
-- a spend still waiting for its refund is not waited for, and an issuance still
-- waiting for its answer no longer holds up a new one. A deadline already
-- passed keeps its date. `max` holds the two in order if the clock steps back
-- between the statements.
UPDATE issuer_key SET spend_until = min(spend_until, strftime('%s', 'now') * 1000);
UPDATE issuer_key SET accept_until = max(spend_until, min(accept_until, strftime('%s', 'now') * 1000));
