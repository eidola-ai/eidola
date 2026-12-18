-- The windows open on this profile, so the next launch can reopen them.

CREATE TABLE open_window (
    id               TEXT PRIMARY KEY,        -- UUIDv7
    position         INTEGER NOT NULL,
    kind             TEXT NOT NULL
                     CHECK (kind IN ('space', 'library', 'settings', 'record')),
    space_id         TEXT REFERENCES space(id),
    display          TEXT,
    x                REAL NOT NULL,
    y                REAL NOT NULL,
    width            REAL NOT NULL CHECK (width > 0),
    height           REAL NOT NULL CHECK (height > 0),
    state            TEXT NOT NULL
                     CHECK (state IN ('windowed', 'maximized', 'fullscreen')),
    active_draft_id  TEXT,
    inspector_open   INTEGER NOT NULL DEFAULT 0 CHECK (inspector_open IN (0, 1)),
    CHECK ((kind = 'space') = (space_id IS NOT NULL))
);

CREATE INDEX idx_open_window_space ON open_window (space_id);
