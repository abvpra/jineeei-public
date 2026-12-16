-- One run per collector step per window (windows.py): timer and catch-up runs skip a step that already finished for the window.
CREATE TABLE IF NOT EXISTS collector_windows (
    step        TEXT        NOT NULL,
    window_key  TEXT        NOT NULL,
    status      TEXT        NOT NULL DEFAULT 'running',   -- running | ok | failed
    started_at  TIMESTAMPTZ NOT NULL DEFAULT now(),
    finished_at TIMESTAMPTZ,
    PRIMARY KEY (step, window_key)
);

-- What the gap check found besides missing sessions: bad bars and FII/DII days. They made a report "not ok" without being shown anywhere.
ALTER TABLE gap_reports ADD COLUMN IF NOT EXISTS anomalies JSONB NOT NULL DEFAULT '[]';
ALTER TABLE gap_reports ADD COLUMN IF NOT EXISTS flow_gaps  DATE[] NOT NULL DEFAULT '{}';

-- Wall-clock duration includes time the machine was asleep (one nse_fundamentals run showed 492,947 s); this is the time the process actually ran.
ALTER TABLE ingest_runs ADD COLUMN IF NOT EXISTS active_seconds REAL;

-- The automatic catch-up (catchup.py): every chain it queued, with the problems that caused it. A problem is tried at most twice.
CREATE TABLE IF NOT EXISTS catchup_runs (
    id         BIGSERIAL PRIMARY KEY,
    started_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    problems   JSONB       NOT NULL,      -- the schedule-health problem keys it was started for
    jobs       JSONB       NOT NULL,      -- the chain, in order
    queue_id   TEXT
);
CREATE INDEX IF NOT EXISTS catchup_runs_started_idx ON catchup_runs (started_at DESC);
