-- "Rally the day before results" study (spec claude/jineeei-eve-rally-spec.md).
-- 1. The time a results release became public (SEC 8-K acceptance time for the US), next to its date. India's release time is
--    read from the NSE announcements already stored in news_items. Filled by `jineeei us-events`; rows without it are dropped
--    by the study (and counted), never guessed.
ALTER TABLE event_dates ADD COLUMN IF NOT EXISTS released_at TIMESTAMPTZ;

-- 2. One stored run of the study per market (too slow to run inside a request; the Research > Results panel and the
--    verdict board read the newest).
CREATE TABLE IF NOT EXISTS eve_rally_runs (
    id            BIGSERIAL PRIMARY KEY,
    market        TEXT NOT NULL CHECK (market IN ('IN', 'US')),
    window_start  DATE,
    window_end    DATE,
    result        JSONB NOT NULL,
    created_at    TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS eve_rally_runs_idx ON eve_rally_runs (market, created_at DESC);
