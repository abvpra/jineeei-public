-- The p_hold exit policy: a paper list can follow it (no stop, sell at entry +gain or the v0 first target, else after the maximum
-- hold; `fixed` = the target / stop / horizon of the list). And the record's review: after every 30 closed shadow pairs it proposes
-- which exit policy a market should run (a proposal; the owner approves in the page or the command, and sets it in config/exits.toml).
ALTER TABLE paper_batches ADD COLUMN IF NOT EXISTS exit_policy TEXT NOT NULL DEFAULT 'fixed';

CREATE TABLE IF NOT EXISTS exit_policy_reviews (
    id               BIGSERIAL PRIMARY KEY,
    market           TEXT NOT NULL CHECK (market IN ('IN', 'US')),
    milestone        INT NOT NULL,
    at               TIMESTAMPTZ NOT NULL DEFAULT now(),
    closed           INT NOT NULL,
    current_policy   TEXT NOT NULL,
    proposed_policy  TEXT,
    summary          TEXT NOT NULL,
    numbers          JSONB NOT NULL DEFAULT '{}'::jsonb,
    state            TEXT NOT NULL DEFAULT 'open' CHECK (state IN ('open', 'kept', 'approved', 'dismissed')),
    decided_at       TIMESTAMPTZ,
    decided_by       TEXT,
    decision_note    TEXT,
    UNIQUE (market, milestone)
);
