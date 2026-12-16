-- Prediction evaluation: does a higher mark really mean a bigger move?
-- `model` names a scoring variant (weights + components), so several can be compared side by side.

-- One row per evaluation run: what was tested and the headline result.
CREATE TABLE IF NOT EXISTS prediction_runs (
    id            BIGSERIAL PRIMARY KEY,
    model         TEXT NOT NULL,
    market        TEXT NOT NULL,
    created_at    TIMESTAMPTZ NOT NULL DEFAULT now(),
    start_date    DATE NOT NULL,          -- first evaluated session
    end_date      DATE NOT NULL,          -- last scored session
    horizons      INT[] NOT NULL,
    weights       JSONB NOT NULL,         -- weights actually used (news etc. dropped)
    params        JSONB NOT NULL DEFAULT '{}'::jsonb,
    summary       JSONB NOT NULL DEFAULT '{}'::jsonb   -- per horizon: hit rate, IC, luck band ...
);
CREATE INDEX IF NOT EXISTS prediction_runs_model ON prediction_runs (model, market, created_at DESC);

-- Marks as they would have been computed on each past session (point-in-time).
CREATE TABLE IF NOT EXISTS prediction_marks (
    model          TEXT NOT NULL,
    market         TEXT NOT NULL,
    as_of          DATE NOT NULL,
    symbol         TEXT NOT NULL,
    instrument_id  INT,
    total          REAL,
    rank           INT,
    coverage       REAL,
    close          DOUBLE PRECISION,       -- adjusted close on as_of: the prediction's start price
    components     JSONB NOT NULL DEFAULT '{}'::jsonb,
    PRIMARY KEY (model, market, as_of, symbol)
);

-- Predicted vs actual movement per stock, session and horizon (in trading sessions).
-- Returns are fractions (0.012 = +1.2%). "excess" = vs the average liquid stock that day.
CREATE TABLE IF NOT EXISTS prediction_outcomes (
    model             TEXT NOT NULL,
    market            TEXT NOT NULL,
    as_of             DATE NOT NULL,
    symbol            TEXT NOT NULL,
    horizon           INT NOT NULL,
    total             REAL,
    predicted_excess  REAL,               -- NULL until enough earlier outcomes exist to calibrate
    target_date       DATE,               -- session the horizon ends on (NULL while in the future)
    actual_return     REAL,
    actual_excess     REAL,
    hit               BOOLEAN,            -- predicted and actual excess have the same sign
    PRIMARY KEY (model, market, as_of, horizon, symbol)
);
CREATE INDEX IF NOT EXISTS prediction_outcomes_open
    ON prediction_outcomes (model, market, horizon) WHERE actual_return IS NULL;

-- Accuracy per session and horizon, across all scored stocks.
CREATE TABLE IF NOT EXISTS prediction_accuracy (
    model                 TEXT NOT NULL,
    market                TEXT NOT NULL,
    as_of                 DATE NOT NULL,
    horizon               INT NOT NULL,
    n                     INT NOT NULL,       -- stocks with both a prediction and an outcome
    hit_rate              REAL,               -- share of correct directions vs the market
    rank_ic               REAL,               -- Spearman correlation of marks with actual excess
    slope                 REAL,               -- calibration used: excess return per 50 marks
    top10_excess          REAL,               -- average excess of the 10 best-marked stocks
    top_decile_excess     REAL,
    bottom_decile_excess  REAL,
    spread                REAL,               -- top decile minus bottom decile
    mae                   REAL,               -- mean |predicted - actual excess|
    PRIMARY KEY (model, market, as_of, horizon)
);
