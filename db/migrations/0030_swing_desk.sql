-- Swing desk: a watchlist of stocks traded "sell after a rise, re-buy after a dip", and the daily zone signals
-- saved before the outcome is known.
CREATE TABLE IF NOT EXISTS swing_watch (
    id          SERIAL PRIMARY KEY,
    market      TEXT NOT NULL,
    symbol      TEXT NOT NULL,
    sell_up     REAL NOT NULL DEFAULT 0.07,   -- sell zone: up this much (see mode)
    rebuy_down  REAL NOT NULL DEFAULT 0.05,   -- buy zone: this far below the last sell
    mode        TEXT NOT NULL DEFAULT 'day' CHECK (mode IN ('day', 'run')),   -- day: a one-day gain; run: above the last buy
    max_hold    INT,                          -- sessions after which holding is flagged
    stop        REAL,                         -- stop: this far below the last buy
    max_out     INT NOT NULL DEFAULT 30,      -- sessions out of the stock before a re-buy is flagged anyway
    state       TEXT NOT NULL DEFAULT 'holding' CHECK (state IN ('holding', 'out')),
    ref_price   REAL,                         -- the last buy price (holding) or last sell price (out)
    state_since DATE,
    note        TEXT,
    active      BOOLEAN NOT NULL DEFAULT TRUE,
    created_at  TIMESTAMPTZ NOT NULL DEFAULT now(),
    UNIQUE (market, symbol)
);

CREATE TABLE IF NOT EXISTS swing_signals (
    market        TEXT NOT NULL,
    symbol        TEXT NOT NULL,
    as_of         DATE NOT NULL,
    signal        TEXT NOT NULL,              -- sell | buy | stop | time | hold | wait
    state         TEXT NOT NULL,
    price         REAL,
    ref_price     REAL,
    trigger_price REAL,
    reason        TEXT,
    warnings      JSONB NOT NULL DEFAULT '[]'::jsonb,
    params        JSONB NOT NULL DEFAULT '{}'::jsonb,
    created_at    TIMESTAMPTZ NOT NULL DEFAULT now(),
    PRIMARY KEY (market, symbol, as_of)
);
