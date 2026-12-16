-- Fundamentals, ownership, results and news for the Marks (Prediction) engine.
-- Every table records when a fact became known, so scores can be rebuilt point-in-time.

-- Valuation snapshot. India: NSE quote page (P/E, sector P/E, industry, shares issued).
-- US: computed from SEC filings (trailing-12-month EPS) and SIC industry.
CREATE TABLE IF NOT EXISTS fundamentals (
    market          TEXT NOT NULL,
    symbol          TEXT NOT NULL,
    as_of           DATE NOT NULL,
    pe              NUMERIC(14,4),
    sector_pe       NUMERIC(14,4),
    eps_ttm         NUMERIC(18,6),
    shares_out      NUMERIC(20,0),
    sector          TEXT,
    industry        TEXT,
    basic_industry  TEXT,
    source          TEXT NOT NULL,
    ingested_at     TIMESTAMPTZ NOT NULL DEFAULT now(),
    PRIMARY KEY (market, symbol, as_of)
);

-- Quarterly results. available_on = first day the market could know them (filing date when
-- the source gives it, otherwise a conservative estimate after the quarter end).
CREATE TABLE IF NOT EXISTS quarterly_results (
    market        TEXT NOT NULL,
    symbol        TEXT NOT NULL,
    period_end    DATE NOT NULL,
    consolidated  BOOLEAN NOT NULL DEFAULT FALSE,
    period_start  DATE,
    revenue       NUMERIC(22,2),
    net_profit    NUMERIC(22,2),
    eps           NUMERIC(14,4),
    available_on  DATE,
    source        TEXT NOT NULL,
    ingested_at   TIMESTAMPTZ NOT NULL DEFAULT now(),
    PRIMARY KEY (market, symbol, period_end, consolidated)
);

-- Shareholding pattern per quarter (India). Percentages of total shares.
CREATE TABLE IF NOT EXISTS shareholding (
    market        TEXT NOT NULL,
    symbol        TEXT NOT NULL,
    period_end    DATE NOT NULL,
    promoter_pct  NUMERIC(7,3),
    fii_pct       NUMERIC(7,3),
    dii_pct       NUMERIC(7,3),
    mf_pct        NUMERIC(7,3),
    public_pct    NUMERIC(7,3),
    filed_on      DATE,
    source        TEXT NOT NULL,
    ingested_at   TIMESTAMPTZ NOT NULL DEFAULT now(),
    PRIMARY KEY (market, symbol, period_end)
);

-- News and company filings, stored so news rules can be backtested later.
CREATE TABLE IF NOT EXISTS news_items (
    id            TEXT PRIMARY KEY,
    market        TEXT NOT NULL,
    symbol        TEXT NOT NULL,
    published_at  TIMESTAMPTZ NOT NULL,
    headline      TEXT NOT NULL,
    summary       TEXT,
    url           TEXT,
    source        TEXT NOT NULL,
    kind          TEXT NOT NULL,
    ingested_at   TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS news_items_symbol_idx ON news_items (market, symbol, published_at DESC);
CREATE INDEX IF NOT EXISTS news_items_time_idx ON news_items (market, published_at DESC);

-- Nightly Marks snapshot: what the ranking said on each day (for later validation).
CREATE TABLE IF NOT EXISTS marks_daily (
    market         TEXT NOT NULL,
    as_of          DATE NOT NULL,
    symbol         TEXT NOT NULL,
    instrument_id  INT,
    total          NUMERIC(6,2),
    rank           INT,
    coverage       NUMERIC(5,3),
    components     JSONB NOT NULL,
    PRIMARY KEY (market, as_of, symbol)
);
