-- "52-week-low break" study (config/low_break.toml): one stored run per market; Research > Results shows the newest.
CREATE TABLE IF NOT EXISTS low_break_runs (
    id            BIGSERIAL PRIMARY KEY,
    market        TEXT NOT NULL CHECK (market IN ('IN', 'US')),
    window_start  DATE,
    window_end    DATE,
    result        JSONB NOT NULL,
    created_at    TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS low_break_runs_idx ON low_break_runs (market, created_at DESC);
