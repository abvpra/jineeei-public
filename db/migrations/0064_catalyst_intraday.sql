-- The catalyst-intraday paper test (owner's rule of 27 Nov 2026, lane IN:news:intraday, experimental). Paper only: nothing here places an order.
-- A daily list frozen at 09:10 from the 08:40 "Tomorrow's catalysts" card, a random control, and three variants (A, B, C) plus the buy-the-open
-- baseline simulated on the same stocks from minute bars (or the 15-minute watch snapshots, marked approx).

-- One list per session. `config` is the rule set the list was frozen with (the test is judged under the rules it ran under).
CREATE TABLE IF NOT EXISTS catalyst_intraday_lists (
    market            TEXT NOT NULL,
    day               DATE NOT NULL,                    -- the session the list is for
    label             TEXT NOT NULL,                    -- "catalyst-intraday 2026-12-03"
    frozen_at         TIMESTAMPTZ NOT NULL,
    source            TEXT NOT NULL,                    -- card_0840 (the stored 08:40 card) | rebuilt (no 08:40 card existed)
    card_generated_at TIMESTAMPTZ,
    config            JSONB NOT NULL,
    skipped           JSONB NOT NULL DEFAULT '[]'::jsonb,   -- card stocks left out and why
    telegram_list_at  TIMESTAMPTZ,
    telegram_eod_at   TIMESTAMPTZ,
    scored_at         TIMESTAMPTZ,
    PRIMARY KEY (market, day)
);

-- The frozen stocks: picks and the random control. Point in time: never changed after the insert.
CREATE TABLE IF NOT EXISTS catalyst_intraday_picks (
    market            TEXT NOT NULL,
    day               DATE NOT NULL,
    symbol            TEXT NOT NULL,
    kind              TEXT NOT NULL CHECK (kind IN ('pick', 'control')),
    rank              INT,
    news_id           TEXT,
    type              TEXT,
    bucket            TEXT,
    amount            DOUBLE PRECISION,
    amount_unit       TEXT,
    headline          TEXT,
    liquidity         DOUBLE PRECISION,                 -- percentile of 20-session traded value (1 = most traded)
    evaluator_verdict TEXT,
    evaluator_mark    DOUBLE PRECISION,
    PRIMARY KEY (market, day, symbol)
);
CREATE OR REPLACE FUNCTION catalyst_intraday_picks_frozen() RETURNS trigger AS $$
BEGIN
    RAISE EXCEPTION 'catalyst_intraday_picks rows are point in time and never change';
END $$ LANGUAGE plpgsql;
DROP TRIGGER IF EXISTS catalyst_intraday_picks_frozen ON catalyst_intraday_picks;
CREATE TRIGGER catalyst_intraday_picks_frozen BEFORE UPDATE ON catalyst_intraday_picks
    FOR EACH ROW EXECUTE FUNCTION catalyst_intraday_picks_frozen();

-- What the 15-minute watch saw for the frozen stocks: one price per stock per run (the fallback path when minute bars are missing).
CREATE TABLE IF NOT EXISTS catalyst_intraday_ticks (
    market    TEXT NOT NULL,
    symbol    TEXT NOT NULL,
    ts        TIMESTAMPTZ NOT NULL,
    price     DOUBLE PRECISION NOT NULL,
    day_high  DOUBLE PRECISION,
    day_low   DOUBLE PRECISION,
    source    TEXT,
    PRIMARY KEY (market, symbol, ts)
);

-- One simulated trade per stock, variant and day. Variants: A (stop -1%), B (stop -2%), C (break of the first 15 minutes), OPEN (baseline).
CREATE TABLE IF NOT EXISTS catalyst_intraday_trades (
    market          TEXT NOT NULL,
    day             DATE NOT NULL,
    symbol          TEXT NOT NULL,
    kind            TEXT NOT NULL CHECK (kind IN ('pick', 'control')),
    variant         TEXT NOT NULL CHECK (variant IN ('A', 'B', 'C', 'OPEN')),
    status          TEXT NOT NULL CHECK (status IN ('traded', 'no_trade', 'no_data')),
    no_trade_reason TEXT,
    source          TEXT,                                -- bars | snapshots
    approx          BOOLEAN NOT NULL DEFAULT FALSE,
    entry_at        TIMESTAMPTZ,
    entry           DOUBLE PRECISION,
    qty             INT,
    legs            JSONB,                               -- [{at, price, qty, reason}] the sells
    exit_reason     TEXT,                                -- stop | tp2 | time (the last leg)
    hit2            BOOLEAN,                             -- price reached entry +2% (before a stop)
    hit5            BOOLEAN,
    stopped         BOOLEAN,
    gross           DOUBLE PRECISION,                    -- rupees before costs
    fees            DOUBLE PRECISION,
    net             DOUBLE PRECISION,                    -- rupees after costs
    ret             DOUBLE PRECISION,                    -- net / invested
    scored_at       TIMESTAMPTZ NOT NULL DEFAULT now(),
    PRIMARY KEY (market, day, symbol, variant)
);
CREATE INDEX IF NOT EXISTS catalyst_intraday_trades_day ON catalyst_intraday_trades (market, day DESC);
