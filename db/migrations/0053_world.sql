-- World markets: daily closes of 19 indices / rates / commodities (collector "world"), point in time.
-- Each series records the zone and clock time its close happens, so a close is a real instant (DST included) and the
-- Markets page / lead-lag study can pair an Indian day with the US session that closed before it, never one that closes after.
CREATE TABLE IF NOT EXISTS world_series (
    series      TEXT PRIMARY KEY,
    name        TEXT NOT NULL,
    region      TEXT NOT NULL,
    kind        TEXT NOT NULL CHECK (kind IN ('price', 'vol', 'fx', 'yield', 'commodity')),
    tz          TEXT NOT NULL,           -- IANA zone of the exchange / convention
    open_time   TEXT,                    -- local clock time of the open ('HH:MM'), empty for 24-hour markets
    close_time  TEXT NOT NULL,           -- local clock time of the close ('HH:MM')
    note        TEXT
);

CREATE TABLE IF NOT EXISTS world_daily (
    series       TEXT NOT NULL REFERENCES world_series (series),
    trade_date   DATE NOT NULL,          -- the session's local date
    open         NUMERIC(18,6),
    high         NUMERIC(18,6),
    low          NUMERIC(18,6),
    close        NUMERIC(18,6) NOT NULL,
    close_at     TIMESTAMPTZ NOT NULL,   -- the instant this close happened (local date + close_time in tz)
    source       TEXT NOT NULL,          -- nse / yahoo / stooq / fred / cboe / alpaca_SPY ... ('alpaca_*' and 'fred_*proxy' rows are stand-ins)
    collected_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    PRIMARY KEY (series, trade_date)
);
CREATE INDEX IF NOT EXISTS world_daily_date_idx ON world_daily (trade_date);

-- One row per lead-lag study run (jineeei world-study); the Markets page shows the newest.
CREATE TABLE IF NOT EXISTS world_runs (
    id            BIGSERIAL PRIMARY KEY,
    window_start  DATE,
    window_end    DATE,
    result        JSONB NOT NULL,
    created_at    TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS world_runs_idx ON world_runs (created_at DESC);

-- Aligned world returns for the Indian stock models (research/regime.py world_update). Filled ONLY while the latest lead-lag study has a passing model;
-- empty otherwise. Aligned = known by the close of that Indian session (the US session before it, Asia that day), never a later US close.
ALTER TABLE regime_daily ADD COLUMN IF NOT EXISTS world_spx_ret REAL;
ALTER TABLE regime_daily ADD COLUMN IF NOT EXISTS world_ixic_ret REAL;
ALTER TABLE regime_daily ADD COLUMN IF NOT EXISTS world_rut_ret REAL;
ALTER TABLE regime_daily ADD COLUMN IF NOT EXISTS world_vix_chg REAL;
ALTER TABLE regime_daily ADD COLUMN IF NOT EXISTS world_asia_ret REAL;
ALTER TABLE regime_daily ADD COLUMN IF NOT EXISTS world_usdinr_ret REAL;
ALTER TABLE regime_daily ADD COLUMN IF NOT EXISTS world_us10y_chg REAL;
ALTER TABLE regime_daily ADD COLUMN IF NOT EXISTS world_brent_ret REAL;
