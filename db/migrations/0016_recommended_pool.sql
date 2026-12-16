-- "Recommended stocks": a pool that the Movers study, the weekly algos, the event-study rule
-- (52-week-high breakout on volume) and the owner's own predictions fill. The ML evaluation scores the
-- pool on several models and keeps the few it believes in. Every pool entry says who put it there.
CREATE TABLE IF NOT EXISTS recommended_pool (
    id          BIGSERIAL PRIMARY KEY,
    market      TEXT NOT NULL CHECK (market IN ('IN', 'US')),
    symbol      TEXT NOT NULL,
    source      TEXT NOT NULL CHECK (source IN ('movers', 'algo', 'event_rule', 'prediction', 'manual')),
    detail      TEXT NOT NULL DEFAULT '',          -- the rule, or "#<prediction id>"
    added_on    DATE NOT NULL,                     -- the signal date (close the pick was made on)
    rank        INT,                               -- rank within its source and rule (1 = best)
    note        TEXT,
    created_at  TIMESTAMPTZ NOT NULL DEFAULT now(),
    removed_at  TIMESTAMPTZ,                       -- set when the owner takes it out
    UNIQUE (market, symbol, source, detail, added_on)
);
CREATE INDEX IF NOT EXISTS recommended_pool_market_idx ON recommended_pool (market, added_on);

-- One evaluation run: how each model did on history (walk-forward) and what it says about the pool.
CREATE TABLE IF NOT EXISTS pool_runs (
    id          BIGSERIAL PRIMARY KEY,
    market      TEXT NOT NULL CHECK (market IN ('IN', 'US')),
    created_at  TIMESTAMPTZ NOT NULL DEFAULT now(),
    as_of       DATE NOT NULL,                     -- the feature day the pool was scored on
    params      JSONB NOT NULL,                    -- target, stop, horizon, cost, folds
    models      JSONB NOT NULL,                    -- per model: track record on history
    picks       JSONB NOT NULL,                    -- the pool, scored; the chosen ones flagged
    walk        JSONB,                             -- the walk-forward record (reused for up to a week)
    note        TEXT
);
CREATE INDEX IF NOT EXISTS pool_runs_market_idx ON pool_runs (market, created_at DESC);
