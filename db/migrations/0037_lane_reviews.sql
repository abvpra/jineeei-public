-- Focus plan section 4: the live review of a lane after every N closed trades (config/lanes.toml [review]). A review is a
-- PROPOSAL: it never changes a status. `state` open -> approved | dismissed by the owner (approving writes lane_log, with this id);
-- `kept` = the review ran and proposed no change. One review per lane per milestone (30, 60, ...).
CREATE TABLE IF NOT EXISTS lane_reviews (
    id              BIGSERIAL PRIMARY KEY,
    lane            TEXT NOT NULL,
    milestone       INT NOT NULL,                    -- closed // every_closed at the time (1 = the first 30)
    at              TIMESTAMPTZ NOT NULL DEFAULT now(),
    closed          INT NOT NULL,
    current_status  TEXT NOT NULL,
    proposed_status TEXT CHECK (proposed_status IN ('trusted', 'lead', 'experimental', 'failed')),
    summary         TEXT NOT NULL,
    numbers         JSONB NOT NULL DEFAULT '{}',
    state           TEXT NOT NULL DEFAULT 'open' CHECK (state IN ('open', 'approved', 'dismissed', 'kept')),
    decided_at      TIMESTAMPTZ,
    decided_by      TEXT,
    decision_note   TEXT,
    UNIQUE (lane, milestone)
);
CREATE INDEX IF NOT EXISTS lane_reviews_state_idx ON lane_reviews (state, lane);
