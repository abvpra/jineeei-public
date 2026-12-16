-- Record the first date a collector run covered, so "which days were fully collected"
-- comes from successful runs rather than from "any row exists for that day".
ALTER TABLE ingest_runs ADD COLUMN IF NOT EXISTS range_from DATE;

-- Earlier us_eod runs wrote their range into the message as "YYYY-MM-DD..YYYY-MM-DD symbols=N".
UPDATE ingest_runs
SET range_from = substring(message FROM '^(\d{4}-\d{2}-\d{2})\.\.')::date
WHERE collector = 'us_eod' AND range_from IS NULL AND message ~ '^\d{4}-\d{2}-\d{2}\.\.';

-- Gap reports: sessions with too few rows, and exchange events (series moves, halts) that
-- are reported for information but are not data gaps.
ALTER TABLE gap_reports ADD COLUMN IF NOT EXISTS partial_sessions DATE[] NOT NULL DEFAULT '{}';
ALTER TABLE gap_reports ADD COLUMN IF NOT EXISTS events JSONB NOT NULL DEFAULT '{}';
