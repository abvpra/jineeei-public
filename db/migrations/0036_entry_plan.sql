-- Focus plan step 3: entry follow-ups. A paper list can use the approved entry plan (a limit order below the signal close)
-- instead of the next open. The limit is stored on the pick when the list is saved (point in time) with its last valid day.
ALTER TABLE paper_batches ADD COLUMN IF NOT EXISTS entry TEXT NOT NULL DEFAULT 'E0';
ALTER TABLE paper_batches ADD COLUMN IF NOT EXISTS entry_plan JSONB;
ALTER TABLE paper_picks ADD COLUMN IF NOT EXISTS entry_limit NUMERIC(14,4);
ALTER TABLE paper_picks ADD COLUMN IF NOT EXISTS entry_expires DATE;
