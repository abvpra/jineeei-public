-- Schedule health: one row per scheduled job run and per step inside it (timer, manual button or CLI), a heartbeat every
-- 15 minutes (a gap means the machine was off), and the alerts already sent (so a problem is told once).
CREATE TABLE IF NOT EXISTS job_runs (
    id           BIGSERIAL PRIMARY KEY,
    job          TEXT NOT NULL,                 -- in-collect, in-process, us-collect, ..., trades-watch-in, verdicts, ...
    step         TEXT,                          -- NULL for the job row; marks, paper, features, pool, ... for a step
    parent_id    BIGINT REFERENCES job_runs(id) ON DELETE CASCADE,
    trigger      TEXT NOT NULL DEFAULT 'cli' CHECK (trigger IN ('timer', 'manual', 'cli')),
    started_at   TIMESTAMPTZ NOT NULL DEFAULT now(),
    finished_at  TIMESTAMPTZ,
    status       TEXT NOT NULL DEFAULT 'running'
                 CHECK (status IN ('running', 'ok', 'failed', 'killed', 'skipped', 'partial')),
    exit_code    INT,
    message      TEXT,                          -- the error, or what was skipped
    log_tail     TEXT,                          -- last 30 lines, secrets redacted
    host         TEXT
);
CREATE INDEX IF NOT EXISTS job_runs_job_idx ON job_runs (job, started_at DESC);
CREATE INDEX IF NOT EXISTS job_runs_parent_idx ON job_runs (parent_id);
CREATE INDEX IF NOT EXISTS job_runs_started_idx ON job_runs (started_at DESC) WHERE step IS NULL;

CREATE TABLE IF NOT EXISTS heartbeats (
    at    TIMESTAMPTZ PRIMARY KEY DEFAULT now(),
    host  TEXT
);

CREATE TABLE IF NOT EXISTS schedule_alerts (
    key          TEXT PRIMARY KEY,              -- job|scheduled time|status: one message per problem
    kind         TEXT NOT NULL,
    first_sent   TIMESTAMPTZ NOT NULL DEFAULT now(),
    message      TEXT
);
