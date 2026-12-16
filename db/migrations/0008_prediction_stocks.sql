-- Per-stock scorecard of the prediction test: for which stocks did higher/lower marks line up
-- with the later move, and for which did they not? One row per stock and horizon, rebuilt by
-- every `predict-eval` run over its test window.
CREATE TABLE IF NOT EXISTS prediction_stocks (
    model          TEXT NOT NULL,
    market         TEXT NOT NULL,
    horizon        INT NOT NULL,
    symbol         TEXT NOT NULL,
    name           TEXT,
    window_start   DATE NOT NULL,
    window_end     DATE NOT NULL,
    n              INT NOT NULL,           -- sessions with both a prediction and an outcome
    n_eff          REAL NOT NULL,          -- independent periods (n / horizon): how much to trust it
    hit_rate       REAL,                   -- share of sessions where predicted and actual direction agreed
    z              REAL,                   -- hit rate vs a coin flip, in standard errors
    status         TEXT NOT NULL,          -- worked | failed | mixed
    clear          BOOLEAN NOT NULL DEFAULT FALSE,   -- |z| >= 2: unlikely to be luck
    avg_marks      REAL,
    avg_predicted  REAL,                   -- average predicted excess return (fraction)
    avg_actual     REAL,                   -- average actual excess return (fraction)
    edge           REAL,                   -- average excess return from following the call
    bias           TEXT,                   -- overrated | underrated | timing | ok
    traits         JSONB NOT NULL DEFAULT '{}'::jsonb,  -- volatility, beta, sector, size, component marks ...
    PRIMARY KEY (model, market, horizon, symbol)
);
CREATE INDEX IF NOT EXISTS prediction_stocks_status ON prediction_stocks (model, market, horizon, status);
