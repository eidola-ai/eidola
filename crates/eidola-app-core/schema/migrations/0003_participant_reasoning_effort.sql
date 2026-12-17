-- A participant may set how much its model reasons before it answers:
-- OpenAI's `reasoning_effort` levels, sent on a route whose model names its
-- prompt format. NULL (every participant's setting until its reader changes
-- it) leaves the model at its own default.

ALTER TABLE participant ADD COLUMN reasoning_effort TEXT CHECK (
    reasoning_effort IN ('none', 'minimal', 'low', 'medium', 'high', 'xhigh')
);
