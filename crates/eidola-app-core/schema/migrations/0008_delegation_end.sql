-- How a delegated conversation ended has a column of its own, beside the note a
-- person may write about a quote.

ALTER TABLE action_antecedent ADD COLUMN delegation_end TEXT;

-- It was kept in the note, marked by this 18-character prefix.
UPDATE action_antecedent
    SET delegation_end = substr(annotation, 19), annotation = NULL
    WHERE substr(annotation, 1, 18) = 'eidola:delegation/';
