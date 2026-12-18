-- Unsent replies are saved with their space: the text, the post they reply
-- to, and the passages they quote.

CREATE TABLE draft (
    id                TEXT PRIMARY KEY,        -- UUIDv7
    space_id          TEXT NOT NULL REFERENCES space(id),
    parent_action_id  TEXT,
    body              TEXT NOT NULL,
    created_at        INTEGER NOT NULL,
    updated_at        INTEGER NOT NULL,
    FOREIGN KEY (parent_action_id, space_id)
        REFERENCES action (id, space_id)
);

CREATE INDEX idx_draft_space ON draft (space_id);

CREATE TABLE draft_reference (
    draft_id              TEXT NOT NULL REFERENCES draft(id),
    ordinal               INTEGER NOT NULL CHECK (ordinal >= 1),
    antecedent_action_id  TEXT NOT NULL REFERENCES action(id),
    content_block_id      TEXT REFERENCES content_block(id),
    range_start           INTEGER,
    range_end             INTEGER,
    annotation            TEXT,
    PRIMARY KEY (draft_id, ordinal),
    CHECK (
        (range_start IS NULL AND range_end IS NULL)
        OR
        (range_start IS NOT NULL AND range_end IS NOT NULL
         AND range_start >= 0 AND range_end > range_start)
    )
);
