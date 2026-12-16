-- Project Jineeei — Phase 0 schema
-- Works on plain PostgreSQL 16; uses TimescaleDB hypertables/compression when the extension is available.

DO $$
BEGIN
    IF EXISTS (SELECT 1 FROM pg_available_extensions WHERE name = 'timescaledb') THEN
        CREATE EXTENSION IF NOT EXISTS timescaledb;
    ELSE
        RAISE NOTICE 'timescaledb not available: tables stay plain PostgreSQL';
    END IF;
END $$;

-- ---------------------------------------------------------------- reference

CREATE TABLE IF NOT EXISTS instruments (
    id          SERIAL PRIMARY KEY,
    market      TEXT NOT NULL CHECK (market IN ('IN', 'US')),
    symbol      TEXT NOT NULL,
    series      TEXT NOT NULL DEFAULT '',          -- NSE series (EQ, BE, ...); '' for US
    isin        TEXT,
    name        TEXT,
    industry    TEXT,
    currency    TEXT NOT NULL,
    created_at  TIMESTAMPTZ NOT NULL DEFAULT now(),
    UNIQUE (market, symbol, series)
);

-- Universe membership over time (keeps history so backtests avoid survivorship bias).
CREATE TABLE IF NOT EXISTS universe_members (
    universe       TEXT NOT NULL,                 -- 'NIFTY100', 'US_TOP50', 'US_ADR', 'US_BENCH'
    instrument_id  INT  NOT NULL REFERENCES instruments(id),
    added_on       DATE NOT NULL,
    removed_on     DATE,
    PRIMARY KEY (universe, instrument_id, added_on)
);

CREATE TABLE IF NOT EXISTS market_holidays (
    market        TEXT NOT NULL,
    holiday_date  DATE NOT NULL,
    description   TEXT,
    PRIMARY KEY (market, holiday_date)
);

-- ---------------------------------------------------------------- prices

CREATE TABLE IF NOT EXISTS ohlcv_daily (
    trade_date     DATE    NOT NULL,
    instrument_id  INT     NOT NULL REFERENCES instruments(id),
    open           NUMERIC(18,4),
    high           NUMERIC(18,4),
    low            NUMERIC(18,4),
    close          NUMERIC(18,4) NOT NULL,
    adj_close      NUMERIC(18,4),                 -- split/dividend adjusted (US now; IN in Phase 1)
    prev_close     NUMERIC(18,4),
    last_price     NUMERIC(18,4),
    vwap           NUMERIC(18,4),
    volume         BIGINT,
    turnover       NUMERIC(22,2),                 -- in local currency units
    trades         BIGINT,
    source         TEXT NOT NULL,
    ingested_at    TIMESTAMPTZ NOT NULL DEFAULT now(),
    PRIMARY KEY (instrument_id, trade_date)
);
CREATE INDEX IF NOT EXISTS ohlcv_daily_date_idx ON ohlcv_daily (trade_date);

-- NSE delivery data (rule 3: FII buying + rising delivery %)
CREATE TABLE IF NOT EXISTS nse_delivery_daily (
    trade_date     DATE NOT NULL,
    instrument_id  INT  NOT NULL REFERENCES instruments(id),
    traded_qty     BIGINT,
    deliv_qty      BIGINT,
    deliv_pct      NUMERIC(7,2),
    PRIMARY KEY (instrument_id, trade_date)
);

CREATE TABLE IF NOT EXISTS index_daily (
    trade_date   DATE NOT NULL,
    market       TEXT NOT NULL,
    index_name   TEXT NOT NULL,
    open         NUMERIC(14,4),
    high         NUMERIC(14,4),
    low          NUMERIC(14,4),
    close        NUMERIC(14,4) NOT NULL,
    volume       BIGINT,
    turnover_cr  NUMERIC(18,2),
    pe           NUMERIC(10,2),
    pb           NUMERIC(10,2),
    div_yield    NUMERIC(8,2),
    source       TEXT NOT NULL,
    PRIMARY KEY (market, index_name, trade_date)
);

-- ---------------------------------------------------------------- flows

CREATE TABLE IF NOT EXISTS fii_dii_flows (
    trade_date   DATE NOT NULL,
    category     TEXT NOT NULL CHECK (category IN ('FII', 'DII')),
    buy_cr       NUMERIC(14,2),                   -- ₹ crore, NSE+BSE+MSEI combined (provisional)
    sell_cr      NUMERIC(14,2),
    net_cr       NUMERIC(14,2),
    source       TEXT NOT NULL,
    ingested_at  TIMESTAMPTZ NOT NULL DEFAULT now(),
    PRIMARY KEY (trade_date, category)
);

-- ---------------------------------------------------------------- operations

CREATE TABLE IF NOT EXISTS ingest_runs (
    id           BIGSERIAL PRIMARY KEY,
    collector    TEXT NOT NULL,
    target_date  DATE,
    started_at   TIMESTAMPTZ NOT NULL DEFAULT now(),
    finished_at  TIMESTAMPTZ,
    status       TEXT NOT NULL DEFAULT 'running'
                 CHECK (status IN ('running', 'ok', 'empty', 'not_published', 'error')),
    rows         INT DEFAULT 0,
    message      TEXT
);
CREATE INDEX IF NOT EXISTS ingest_runs_collector_idx ON ingest_runs (collector, started_at DESC);

CREATE TABLE IF NOT EXISTS gap_reports (
    id          BIGSERIAL PRIMARY KEY,
    checked_at  TIMESTAMPTZ NOT NULL DEFAULT now(),
    market      TEXT NOT NULL,
    window_from DATE NOT NULL,
    window_to   DATE NOT NULL,
    missing_sessions  DATE[] NOT NULL DEFAULT '{}',
    missing_symbols   JSONB  NOT NULL DEFAULT '{}',   -- {"2026-10-16": ["TCS", ...]}
    ok          BOOLEAN NOT NULL
);

-- ---------------------------------------------------------------- views

CREATE OR REPLACE VIEW v_daily_coverage AS
SELECT o.trade_date, i.market, count(*) AS rows
FROM ohlcv_daily o JOIN instruments i ON i.id = o.instrument_id
GROUP BY 1, 2;

CREATE OR REPLACE VIEW v_universe_current AS
SELECT u.universe, i.*
FROM universe_members u JOIN instruments i ON i.id = u.instrument_id
WHERE u.removed_on IS NULL;

-- ---------------------------------------------------------------- timescale

DO $$
BEGIN
    IF EXISTS (SELECT 1 FROM pg_extension WHERE extname = 'timescaledb') THEN
        PERFORM create_hypertable('ohlcv_daily', 'trade_date',
                                  chunk_time_interval => INTERVAL '1 year',
                                  if_not_exists => TRUE, migrate_data => TRUE);
        PERFORM create_hypertable('nse_delivery_daily', 'trade_date',
                                  chunk_time_interval => INTERVAL '1 year',
                                  if_not_exists => TRUE, migrate_data => TRUE);
        PERFORM create_hypertable('index_daily', 'trade_date',
                                  chunk_time_interval => INTERVAL '1 year',
                                  if_not_exists => TRUE, migrate_data => TRUE);
        ALTER TABLE ohlcv_daily SET (timescaledb.compress,
                                     timescaledb.compress_segmentby = 'instrument_id');
        PERFORM add_compression_policy('ohlcv_daily', INTERVAL '180 days', if_not_exists => TRUE);
    END IF;
END $$;
