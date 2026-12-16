-- The dashboard never runs a heavy job or study itself. "Run" puts a row in job_queue; the separate `jineeei job-runner` process
-- (jineeei-jobrunner.service) takes them one at a time. Studies write their result to study_runs; the Research tabs read the last one.
CREATE TABLE IF NOT EXISTS job_queue (
    id           BIGSERIAL PRIMARY KEY,
    name         TEXT        NOT NULL,                -- a key of web.jobs.JOBS, or 'study:<kind>'
    params       JSONB,                               -- for a study: {"market": "IN", "params": {...}}
    queue_id     TEXT,                                -- rows queued together run in order; a failure cancels the rest of the chain
    seq          INT         NOT NULL DEFAULT 0,
    status       TEXT        NOT NULL DEFAULT 'queued', -- queued | running | ok | problems | failed | cancelled
    trigger      TEXT        NOT NULL DEFAULT 'manual', -- manual (a button) | catchup (the automatic catch-up) | weekly
    requested_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    started_at   TIMESTAMPTZ,
    finished_at  TIMESTAMPTZ,
    exit_code    INT,
    log_tail     TEXT
);
CREATE INDEX IF NOT EXISTS job_queue_status_idx ON job_queue (status, requested_at);
CREATE INDEX IF NOT EXISTS job_queue_queue_idx ON job_queue (queue_id, seq);

CREATE TABLE IF NOT EXISTS study_runs (
    id          BIGSERIAL PRIMARY KEY,
    kind        TEXT        NOT NULL,                 -- event-study | movers | entry-timing | results | strong-results | nowcast
    market      TEXT        NOT NULL,
    params_key  TEXT        NOT NULL,                 -- the canonical JSON of the parameters
    params      JSONB       NOT NULL,
    result      JSONB,                                -- null when the run found nothing to study (error says why)
    error       TEXT,
    seconds     REAL,
    computed_at TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS study_runs_key_idx ON study_runs (kind, market, params_key, computed_at DESC);
