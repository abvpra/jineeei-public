-- Slow, resumable India fundamentals: what was fetched when, what is waiting, and whether the
-- background collector has paused itself after NSE blocked it.

-- Last attempt and last success of each per-stock task (quote, results list, holdings list, ...).
CREATE TABLE IF NOT EXISTS fetch_state (
    market        TEXT NOT NULL,
    symbol        TEXT NOT NULL,
    task          TEXT NOT NULL,
    last_attempt  TIMESTAMPTZ,
    last_success  TIMESTAMPTZ,
    last_error    TEXT,
    PRIMARY KEY (market, symbol, task)
);

-- XBRL files found in filing lists and not read yet (they live on NSE's archives host).
CREATE TABLE IF NOT EXISTS pending_files (
    url           TEXT PRIMARY KEY,
    market        TEXT NOT NULL,
    symbol        TEXT NOT NULL,
    kind          TEXT NOT NULL,          -- 'results' | 'holdings'
    period_end    DATE NOT NULL,
    consolidated  BOOLEAN NOT NULL DEFAULT FALSE,
    period_start  DATE,
    filed_on      DATE,
    source        TEXT NOT NULL,
    extra         JSONB NOT NULL DEFAULT '{}'::jsonb,
    added_at      TIMESTAMPTZ NOT NULL DEFAULT now(),
    attempts      INT NOT NULL DEFAULT 0,
    done_at       TIMESTAMPTZ,
    last_error    TEXT
);
CREATE INDEX IF NOT EXISTS pending_files_todo ON pending_files (market, kind) WHERE done_at IS NULL;

-- One row per background collector: paused after two failed runs in a row.
CREATE TABLE IF NOT EXISTS collector_state (
    name          TEXT PRIMARY KEY,
    paused        BOOLEAN NOT NULL DEFAULT FALSE,
    failed_runs   INT NOT NULL DEFAULT 0,
    reason        TEXT,
    last_run      TIMESTAMPTZ,
    last_message  TEXT,
    updated_at    TIMESTAMPTZ NOT NULL DEFAULT now()
);
