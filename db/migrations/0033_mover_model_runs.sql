-- Mover model runs (hub plan phase C, ML plan 2a-4): one row per training/judging run of a mover recipe
-- (mover_in_10, mover_us_10, ...): the walk-forward record with its baselines, the gate verdict and the latest picks.
-- The lane stays "experimental" until the gate passes AND the owner approves it in config/mover_model.toml.
CREATE TABLE IF NOT EXISTS mover_model_runs (
    id          BIGSERIAL PRIMARY KEY,
    market      TEXT NOT NULL CHECK (market IN ('IN', 'US')),
    recipe      TEXT NOT NULL,
    created_at  TIMESTAMPTZ NOT NULL DEFAULT now(),
    as_of       DATE NOT NULL,                     -- the session the picks were scored on (their data ends at this close)
    params      JSONB NOT NULL,                    -- horizon, target, stop, cost, models, rows, seconds
    walk        JSONB,                             -- the walk-forward record (reused for up to a week)
    gate        JSONB,                             -- the held-out tests and whether each passed
    picks       JSONB NOT NULL,                    -- the day's top stocks with probability and drivers
    status      TEXT NOT NULL DEFAULT 'experimental' CHECK (status IN ('experimental', 'passed_gate')),
    note        TEXT
);
CREATE INDEX IF NOT EXISTS mover_model_runs_idx ON mover_model_runs (market, recipe, created_at DESC);
