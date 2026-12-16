-- Range finder: stocks that swing between a floor and a ceiling. The Swing desk watchlist gets a 'range' mode with price levels,
-- and the stored runs (the live list, the history study) get a table.
ALTER TABLE swing_watch DROP CONSTRAINT IF EXISTS swing_watch_mode_check;
ALTER TABLE swing_watch ADD CONSTRAINT swing_watch_mode_check CHECK (mode IN ('day', 'run', 'range'));
ALTER TABLE swing_watch ADD COLUMN IF NOT EXISTS range_floor     REAL;   -- the range's lowest close in the window
ALTER TABLE swing_watch ADD COLUMN IF NOT EXISTS range_ceiling   REAL;   -- ... and its highest
ALTER TABLE swing_watch ADD COLUMN IF NOT EXISTS sell_level      REAL;   -- range mode: a close at or above this sells (the ceiling zone)
ALTER TABLE swing_watch ADD COLUMN IF NOT EXISTS rebuy_level     REAL;   -- range mode: a close at or below this buys (the floor zone)
ALTER TABLE swing_watch ADD COLUMN IF NOT EXISTS stop_level      REAL;   -- range mode: a close at or below this means the range broke down
ALTER TABLE swing_watch ADD COLUMN IF NOT EXISTS break_up_level  REAL;   -- range mode: a close at or above this means the range broke up
ALTER TABLE swing_watch ADD COLUMN IF NOT EXISTS range_window    INT;    -- sessions the range was measured over

CREATE TABLE IF NOT EXISTS range_runs (
    id          BIGSERIAL PRIMARY KEY,
    kind        TEXT NOT NULL CHECK (kind IN ('live', 'study')),
    market      TEXT NOT NULL CHECK (market IN ('IN', 'US')),
    as_of       DATE NOT NULL,                -- live: the close it is for; study: the last session used
    result      JSONB NOT NULL,
    created_at  TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS range_runs_idx ON range_runs (kind, market, created_at DESC);
