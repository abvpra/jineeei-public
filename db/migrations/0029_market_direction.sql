-- ML brain Step 4: market direction (benchmark up/down over 1 / 5 / 20 sessions) and the drift it adds to the
-- stock-level range. One stored result per market and run date (the full report as JSON).
CREATE TABLE IF NOT EXISTS market_direction (
    market      TEXT NOT NULL,
    as_of       DATE NOT NULL,
    created_at  TIMESTAMPTZ NOT NULL DEFAULT now(),
    result      JSONB NOT NULL,
    PRIMARY KEY (market, as_of)
);
