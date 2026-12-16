-- Lane registry (focus plan, 2 Nov 2026, section 1). config/lanes.toml lists every lane with its starting status;
-- every status the owner sets afterwards is a row here (who, when, why). Append-only: the effective status of a lane is
-- its latest row, else the toml's. Nothing is ever changed by a study or a review on its own (proposals: migration 0036).
CREATE TABLE IF NOT EXISTS lane_log (
    id          BIGSERIAL PRIMARY KEY,
    lane        TEXT NOT NULL,                       -- 'IN:rule:momentum'
    at          TIMESTAMPTZ NOT NULL DEFAULT now(),
    actor       TEXT NOT NULL,                       -- who decided
    old_status  TEXT NOT NULL,
    new_status  TEXT NOT NULL CHECK (new_status IN ('trusted', 'lead', 'experimental', 'failed')),
    reason      TEXT NOT NULL,
    via         TEXT NOT NULL DEFAULT 'cli',         -- cli | page | review
    proposal_id BIGINT                               -- the review proposal this approves, if any
);
CREATE INDEX IF NOT EXISTS lane_log_idx ON lane_log (lane, id DESC);

DROP TRIGGER IF EXISTS lane_log_append_only ON lane_log;
CREATE TRIGGER lane_log_append_only BEFORE UPDATE OR DELETE ON lane_log
    FOR EACH ROW EXECUTE FUNCTION trades_append_only();
