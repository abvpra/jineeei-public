-- Results nowcast (2026-10-26): business updates filed before results (monthly sales / turnover,
-- quarterly deposits and advances), read from the NSE announcement PDFs.

-- One row per number: market, company, period, metric (and segment: net / gross / total / ...).
-- value is in rupees crore for money metrics (revenue, deposits, advances), in units for volumes
-- and in percent for ratios (casa). yoy_pct is the growth as the company states it.
CREATE TABLE IF NOT EXISTS business_updates (
    market        TEXT        NOT NULL,
    symbol        TEXT        NOT NULL,
    kind          TEXT        NOT NULL CHECK (kind IN ('monthly', 'quarterly')),
    period_start  DATE,
    period_end    DATE        NOT NULL,
    metric        TEXT        NOT NULL,   -- revenue | units | deposits | advances | casa
    segment       TEXT        NOT NULL DEFAULT '',
    value         DOUBLE PRECISION,
    unit          TEXT,                    -- cr | units | pct
    prior_value   DOUBLE PRECISION,        -- the same period a year earlier, if the filing states it
    yoy_pct       DOUBLE PRECISION,        -- growth in percent, as stated
    filed_at      TIMESTAMPTZ NOT NULL,    -- when NSE got the filing (the point-in-time stamp)
    source_url    TEXT        NOT NULL,
    parse_method  TEXT        NOT NULL,    -- regex | manual
    confidence    REAL        NOT NULL,
    reviewed      BOOLEAN     NOT NULL DEFAULT FALSE,
    quote         TEXT,                    -- the sentence the numbers came from
    ingested_at   TIMESTAMPTZ NOT NULL DEFAULT now(),
    PRIMARY KEY (market, symbol, kind, period_end, metric, segment)
);
CREATE INDEX IF NOT EXISTS business_updates_filed_idx ON business_updates (market, filed_at DESC);

-- Which announcement PDFs were looked at, so each is fetched once (and failures are retried a few times).
CREATE TABLE IF NOT EXISTS business_update_files (
    source_url   TEXT PRIMARY KEY,
    market       TEXT        NOT NULL,
    symbol       TEXT        NOT NULL,
    kind         TEXT        NOT NULL,
    headline     TEXT,
    filed_at     TIMESTAMPTZ NOT NULL,
    status       TEXT        NOT NULL,     -- ok | no_numbers | failed
    attempts     INT         NOT NULL DEFAULT 1,
    rows_found   INT         NOT NULL DEFAULT 0,
    last_error   TEXT,
    updated_at   TIMESTAMPTZ NOT NULL DEFAULT now()
);

-- The Recommended pool gets a sixth source: "Nowcast" (strong business updates before results).
ALTER TABLE recommended_pool DROP CONSTRAINT IF EXISTS recommended_pool_source_check;
ALTER TABLE recommended_pool ADD CONSTRAINT recommended_pool_source_check
    CHECK (source IN ('movers', 'algo', 'event_rule', 'results', 'nowcast', 'prediction', 'manual'));
