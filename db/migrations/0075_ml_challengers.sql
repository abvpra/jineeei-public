-- ML challengers (ML step 5, part C1): one row per report-only run of the tabular challengers (TabICL, TabPFN) against the mover model's
-- walk-forward. Nothing reads this table to choose, rank or trade: it is a report.
CREATE TABLE IF NOT EXISTS ml_challenger_runs (
    id       BIGSERIAL PRIMARY KEY,
    market   TEXT NOT NULL CHECK (market IN ('IN', 'US')),
    recipe   TEXT NOT NULL,
    horizon  INTEGER NOT NULL,
    as_of    DATE NOT NULL,                     -- the last session of the table the run was judged on
    run_at   TIMESTAMPTZ NOT NULL DEFAULT now(),
    record   JSONB NOT NULL                     -- per model: dev / held-out / all verdicts, seconds, rows used; who was not available and why
);
CREATE INDEX IF NOT EXISTS ml_challenger_runs_idx ON ml_challenger_runs (market, horizon, run_at DESC);
