-- Several paper lists per market and signal day: the weekly lead-rules list ('weekly') and
-- lists sent from the Movers study, one per exit setting (e.g. 't10-s3-h10'). Each list
-- keeps its own take-profit / stop / horizon, control picks and owner's selection.
ALTER TABLE paper_batches ADD COLUMN IF NOT EXISTS list_key TEXT NOT NULL DEFAULT 'weekly';
ALTER TABLE paper_batches ADD COLUMN IF NOT EXISTS label TEXT;
ALTER TABLE paper_batches ADD COLUMN IF NOT EXISTS source TEXT NOT NULL DEFAULT 'weekly';
ALTER TABLE paper_picks ADD COLUMN IF NOT EXISTS list_key TEXT NOT NULL DEFAULT 'weekly';

ALTER TABLE paper_picks DROP CONSTRAINT IF EXISTS paper_picks_market_signal_date_fkey;
ALTER TABLE paper_picks DROP CONSTRAINT IF EXISTS paper_picks_market_signal_date_symbol_kind_key;
ALTER TABLE paper_batches DROP CONSTRAINT IF EXISTS paper_batches_pkey;
ALTER TABLE paper_batches ADD PRIMARY KEY (market, signal_date, list_key);
ALTER TABLE paper_picks ADD CONSTRAINT paper_picks_list_symbol_kind_key
    UNIQUE (market, signal_date, list_key, symbol, kind);
ALTER TABLE paper_picks ADD CONSTRAINT paper_picks_list_fkey
    FOREIGN KEY (market, signal_date, list_key)
    REFERENCES paper_batches (market, signal_date, list_key) ON DELETE CASCADE;
UPDATE paper_batches SET label = 'Weekly lead rules' WHERE label IS NULL;
