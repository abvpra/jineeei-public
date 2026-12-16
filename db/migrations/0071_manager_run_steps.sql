-- "Jineeei trades" round 2 (7 Dec 2026): live run progress and a per-run stop. Paper only.

-- The steps of a run, written by the prepare step, the events endpoint (parsed from Claude Code's stream-json) and the orders endpoint. A step can be written
-- more than once (active, then done): the reader keeps the last row of each `key`, in the order the keys first appeared. `kind` 'note' is the model's own
-- sentence between tool calls (first sentence, at most 160 characters); never thinking, never a tool input other than a stock symbol or a search query,
-- never the run token.
CREATE TABLE IF NOT EXISTS manager_run_steps (
    id      BIGSERIAL PRIMARY KEY,
    run_id  BIGINT NOT NULL REFERENCES manager_runs(id) ON DELETE CASCADE,
    seq     INTEGER NOT NULL,
    at      TIMESTAMPTZ NOT NULL DEFAULT now(),
    key     TEXT NOT NULL,
    label   TEXT NOT NULL,
    detail  TEXT,
    state   TEXT NOT NULL DEFAULT 'done' CHECK (state IN ('waiting', 'active', 'done', 'failed', 'skipped')),
    pct     INTEGER CHECK (pct BETWEEN 0 AND 100),
    kind    TEXT NOT NULL DEFAULT 'step' CHECK (kind IN ('step', 'note')),
    parent  TEXT,
    UNIQUE (run_id, seq)
);
CREATE INDEX IF NOT EXISTS manager_run_steps_run_idx ON manager_run_steps (run_id, seq);

-- "Stop this run": the owner stops ONE run (its events call then answers 423 and the runner stops Claude Code). The global kill switch is not touched.
ALTER TABLE manager_runs ADD COLUMN IF NOT EXISTS stop_requested_at TIMESTAMPTZ;
ALTER TABLE manager_runs ADD COLUMN IF NOT EXISTS stop_reason TEXT;
