-- News catalysts, fixes of 26 Nov: how an item was sized, whether its PDF was read, and the new "exchange query" cause of a move.

ALTER TABLE news_catalyst_items
    ADD COLUMN IF NOT EXISTS size_note    TEXT,              -- how the bases were found: 'rev 4q' | 'rev annualised from 3q' | 'mcap from a later snapshot' ... ; NULL = nothing to note
    ADD COLUMN IF NOT EXISTS pdf_status   TEXT,              -- ok | no_text_layer | fetch_failed | no_url | not_needed (India only; NULL = not tried)
    ADD COLUMN IF NOT EXISTS pdf_attempts INT NOT NULL DEFAULT 0,
    ADD COLUMN IF NOT EXISTS pdf_read_at  TIMESTAMPTZ;       -- when the attachment was last read for the amount, client, period and duration

-- An NSE "clarification on price / volume movement" is an exchange query: no news behind the move.
DO $$
DECLARE c TEXT;
BEGIN
    FOR c IN SELECT conname FROM pg_constraint
             WHERE conrelid = 'movers_explained'::regclass AND contype = 'c' AND pg_get_constraintdef(oid) ILIKE '%cause%'
    LOOP
        EXECUTE format('ALTER TABLE movers_explained DROP CONSTRAINT %I', c);
    END LOOP;
    ALTER TABLE movers_explained ADD CONSTRAINT movers_explained_cause_check
        CHECK (cause IN ('news', 'results', 'sector', 'exchange_query', 'none'));
END $$;

ALTER TABLE movers_explained
    ADD COLUMN IF NOT EXISTS window_from TIMESTAMPTZ;        -- the previous session's close: the news window starts there

-- Items read before this migration: say how their text was got, so the amount pass knows which attachments to read again.
UPDATE news_catalyst_items SET pdf_status = CASE
        WHEN market <> 'IN' THEN 'not_needed'
        WHEN url IS NULL THEN 'no_url'
        WHEN text_source = 'pdf' THEN 'ok_3p'
        ELSE 'fetch_failed' END,
    pdf_attempts = CASE WHEN market = 'IN' AND url IS NOT NULL THEN 1 ELSE 0 END
WHERE pdf_status IS NULL;
