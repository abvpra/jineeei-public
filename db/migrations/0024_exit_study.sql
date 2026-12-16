-- Results of the Exit study (jineeei exit-study). One row per run; the Research > Exits tab shows the latest.
CREATE TABLE IF NOT EXISTS exit_study_runs (
    id            BIGSERIAL PRIMARY KEY,
    market        TEXT NOT NULL,
    exit_version  INT NOT NULL,
    window_start  DATE,
    window_end    DATE,
    result        JSONB NOT NULL,
    created_at    TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS exit_study_runs_market ON exit_study_runs (market, created_at DESC);
