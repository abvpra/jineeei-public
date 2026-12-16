-- Groww Trade API (read-only). Phase 1: holdings and order/trade history sync. Phase 2 (config groww.live):
-- live ticks, the 15:20 point-in-time snapshot, and 1-minute bars (a TimescaleDB hypertable when available).

-- fills imported from Groww, and the link from any fill (manual too) to the broker trade it matched
ALTER TABLE fills DROP CONSTRAINT IF EXISTS fills_source_check;
ALTER TABLE fills ADD CONSTRAINT fills_source_check CHECK (source IN ('manual', 'import', 'move', 'groww'));
ALTER TABLE fills ADD COLUMN IF NOT EXISTS broker_ref TEXT;
CREATE UNIQUE INDEX IF NOT EXISTS fills_broker_ref_uq ON fills (broker_ref) WHERE broker_ref IS NOT NULL AND deleted_at IS NULL;

-- one audit row per import (button, nightly or CLI)
CREATE TABLE IF NOT EXISTS groww_sync_runs (
    id           BIGSERIAL PRIMARY KEY,
    trigger      TEXT NOT NULL,                       -- nightly | button | cli
    started_at   TIMESTAMPTZ NOT NULL DEFAULT now(),
    finished_at  TIMESTAMPTZ,
    status       TEXT NOT NULL DEFAULT 'running' CHECK (status IN ('running', 'ok', 'partial', 'failed', 'skipped')),
    counts       JSONB NOT NULL DEFAULT '{}'::jsonb,  -- holdings added/updated/unchanged, trades matched/imported/outside ...
    details      JSONB NOT NULL DEFAULT '{}'::jsonb,  -- per-stock lines for the page
    error        TEXT                                 -- redacted
);
CREATE INDEX IF NOT EXISTS groww_sync_runs_idx ON groww_sync_runs (started_at DESC);

-- every executed broker trade seen, once (the ext_id is Groww's trade id, or "order:<id>" when only the order is known)
CREATE TABLE IF NOT EXISTS groww_trades (
    id           BIGSERIAL PRIMARY KEY,
    ext_id       TEXT NOT NULL UNIQUE,
    order_id     TEXT NOT NULL,
    symbol       TEXT NOT NULL,
    side         TEXT NOT NULL CHECK (side IN ('buy', 'sell')),
    qty          NUMERIC(18,6) NOT NULL,
    price        NUMERIC(18,6) NOT NULL,
    traded_at    TIMESTAMPTZ NOT NULL,
    status       TEXT NOT NULL CHECK (status IN ('matched', 'imported', 'outside', 'skipped')),
    note         TEXT,
    fill_id      BIGINT REFERENCES fills(id),
    run_id       BIGINT REFERENCES groww_sync_runs(id),
    created_at   TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS groww_trades_sym_idx ON groww_trades (symbol, traded_at);

-- Phase 2: the latest live price per stock (written by the WebSocket feed or the REST LTP)
CREATE TABLE IF NOT EXISTS live_ticks (
    market      TEXT NOT NULL,
    symbol      TEXT NOT NULL,
    price       NUMERIC(18,6) NOT NULL,
    ts          TIMESTAMPTZ NOT NULL,                 -- the exchange time of the price
    source      TEXT NOT NULL,                        -- groww-ws | groww-ltp
    updated_at  TIMESTAMPTZ NOT NULL DEFAULT now(),
    PRIMARY KEY (market, symbol)
);

-- Phase 2: near-close signals (15:20 IST). Point in time: written once per session and stock, never changed.
CREATE TABLE IF NOT EXISTS intraday_snapshot (
    session_date  DATE NOT NULL,
    market        TEXT NOT NULL,
    symbol        TEXT NOT NULL,
    price         NUMERIC(18,6) NOT NULL,
    day_open      NUMERIC(18,6),
    day_high      NUMERIC(18,6),
    day_low       NUMERIC(18,6),
    prev_close    NUMERIC(18,6),
    volume        BIGINT,
    quote_time    TIMESTAMPTZ,
    captured_at   TIMESTAMPTZ NOT NULL,
    source        TEXT NOT NULL,
    PRIMARY KEY (session_date, market, symbol)
);
CREATE OR REPLACE FUNCTION intraday_snapshot_frozen() RETURNS trigger AS $$
BEGIN
    RAISE EXCEPTION 'intraday_snapshot rows are point in time and never change';
END $$ LANGUAGE plpgsql;
DROP TRIGGER IF EXISTS intraday_snapshot_frozen ON intraday_snapshot;
CREATE TRIGGER intraday_snapshot_frozen BEFORE UPDATE ON intraday_snapshot
    FOR EACH ROW EXECUTE FUNCTION intraday_snapshot_frozen();

-- Phase 2: 1-minute bars for the watchlist (retention in config/groww.toml, enforced by `jineeei groww-bars`)
CREATE TABLE IF NOT EXISTS bars_1m (
    market  TEXT NOT NULL,
    symbol  TEXT NOT NULL,
    ts      TIMESTAMPTZ NOT NULL,                    -- the bar's start
    open    DOUBLE PRECISION NOT NULL,
    high    DOUBLE PRECISION NOT NULL,
    low     DOUBLE PRECISION NOT NULL,
    close   DOUBLE PRECISION NOT NULL,
    volume  BIGINT,
    PRIMARY KEY (market, symbol, ts)
);
DO $$
BEGIN
    IF EXISTS (SELECT 1 FROM pg_extension WHERE extname = 'timescaledb') THEN
        PERFORM create_hypertable('bars_1m', 'ts', chunk_time_interval => INTERVAL '7 days',
                                  if_not_exists => TRUE, migrate_data => TRUE);
    END IF;
END $$;
