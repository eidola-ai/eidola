-- A turn's output is kept as the items it came in. Each item is a block, in
-- order, as before; what a block could not say is its message's place in the
-- turn, the namespace a call names its tool in, and how its text was split
-- into tokens. All are NULL on every existing row, where none was given.

ALTER TABLE content_block ADD COLUMN phase TEXT CHECK (
    phase IS NULL OR (block_type = 'text' AND phase IN ('commentary', 'final_answer'))
);
ALTER TABLE content_block ADD COLUMN tool_namespace TEXT CHECK (
    tool_namespace IS NULL OR block_type = 'tool_use'
);
ALTER TABLE content_block ADD COLUMN token_lengths TEXT CHECK (
    token_lengths IS NULL OR block_type IN ('text', 'thinking', 'tool_use')
);

-- The lengths are of the text beside them, and of no other.
CREATE TRIGGER content_block_forget_token_lengths
AFTER UPDATE OF text_content, data ON content_block
WHEN OLD.text_content IS NOT NEW.text_content OR OLD.data IS NOT NEW.data
BEGIN
    UPDATE content_block SET token_lengths = NULL WHERE id = NEW.id;
END;

-- A lineage's anchor may reach past its answer: the items it came back as,
-- how many there are, and the tokens they take after the prompt's.
ALTER TABLE prefix_cache_key ADD COLUMN resume_answer_digest BLOB CHECK (
    resume_answer_digest IS NULL OR length(resume_answer_digest) = 32
);
ALTER TABLE prefix_cache_key ADD COLUMN resume_answer_items INTEGER;
ALTER TABLE prefix_cache_key ADD COLUMN resume_answer_tokens INTEGER;
