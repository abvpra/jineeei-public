-- Focus plan section 7: the verdict board. `jineeei verdicts` runs the history studies one by one (each in its own process) and
-- stores one row per study and lane: the verdict (above / inside / below / too few), the key numbers, and what it changed or
-- would change (never applied by itself). The Research > Verdicts page shows the newest good row per lane.
CREATE TABLE IF NOT EXISTS verdict_runs (
    id           BIGSERIAL PRIMARY KEY,
    market       TEXT NOT NULL CHECK (market IN ('IN', 'US')),
    started_at   TIMESTAMPTZ NOT NULL DEFAULT now(),
    finished_at  TIMESTAMPTZ,
    steps        JSONB NOT NULL DEFAULT '[]'::jsonb,   -- [{study, status, seconds, rows}]
    summary      TEXT
);

CREATE TABLE IF NOT EXISTS verdict_rows (
    id        BIGSERIAL PRIMARY KEY,
    run_id    BIGINT REFERENCES verdict_runs(id),
    market    TEXT NOT NULL CHECK (market IN ('IN', 'US')),
    study     TEXT NOT NULL,
    lane      TEXT NOT NULL,                           -- '*' for a study-level row (a failure, or nothing to judge)
    label     TEXT NOT NULL,
    status    TEXT NOT NULL CHECK (status IN ('ok', 'failed', 'skipped', 'killed')),
    verdict   TEXT,                                    -- above | inside | below | too_few | confirmed | not_confirmed
    headline  TEXT,
    numbers   JSONB NOT NULL DEFAULT '{}'::jsonb,
    changed   TEXT,                                    -- what it changed, or would change pending approval
    link      TEXT,
    seconds   NUMERIC,
    ran_at    TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS verdict_rows_idx ON verdict_rows (market, study, lane, ran_at DESC);
