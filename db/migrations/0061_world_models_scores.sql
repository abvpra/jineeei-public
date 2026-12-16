-- The lead-lag study's passing models, kept so a nightly step can score "Tomorrow / next week" without refitting, and each night's scores.
-- world_models: the fitted set of every target with a passing model from one study run (pickled by research/world_leadlag.py; only the newest run is kept).
CREATE TABLE IF NOT EXISTS world_models (
    run_id     BIGINT NOT NULL REFERENCES world_runs (id) ON DELETE CASCADE,
    target     TEXT NOT NULL,
    payload    BYTEA NOT NULL,
    models     TEXT[] NOT NULL,
    fit_date   DATE NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    PRIMARY KEY (run_id, target)
);

-- world_scores: one row per evening (as_of = the Indian date it was scored). The prediction date and the fit date are inside the result.
CREATE TABLE IF NOT EXISTS world_scores (
    as_of     DATE PRIMARY KEY,
    run_id    BIGINT,
    scored_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    result    JSONB NOT NULL
);
