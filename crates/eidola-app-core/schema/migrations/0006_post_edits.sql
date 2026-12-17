-- Unsaved edits of posts already in a space are kept as drafts too.

ALTER TABLE draft ADD COLUMN edits_action_id TEXT REFERENCES action(id);

CREATE TABLE draft_removal (
    draft_id  TEXT NOT NULL REFERENCES draft(id),
    ordinal   INTEGER NOT NULL CHECK (ordinal >= 1),
    PRIMARY KEY (draft_id, ordinal)
);
