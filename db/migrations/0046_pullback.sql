-- "Buy the half pullback after a strong results jump" (research/pullback.py): one stored run per market and source
-- (too slow to run inside a request: the exit engine replays every trade; the Research pages read the newest).
CREATE TABLE IF NOT EXISTS pullback_runs (
    id            BIGSERIAL PRIMARY KEY,
    market        TEXT NOT NULL CHECK (market IN ('IN', 'US')),
    source        TEXT NOT NULL CHECK (source IN ('strong', 'results')),
    window_start  DATE,
    window_end    DATE,
    result        JSONB NOT NULL,
    created_at    TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS pullback_runs_idx ON pullback_runs (market, source, created_at DESC);
