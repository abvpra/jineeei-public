-- Console approvals for the Observation tracker (13 Nov 2026): `jineeei observe --approve meta` / `--revoke meta`, so the owner does not hand-edit
-- config/observe.toml on the server. Append-only: the newest row per key wins and the older rows are the history of who switched what, when.
-- A row overrides the matching `approved` / `order_approved` setting of config/observe.toml; with no row the file decides.
CREATE TABLE IF NOT EXISTS observe_approvals (
    id          BIGSERIAL PRIMARY KEY,
    key         TEXT NOT NULL CHECK (key IN ('meta', 'calibration', 'calibration_order')),
    value       BOOLEAN NOT NULL,
    set_at      TIMESTAMPTZ NOT NULL DEFAULT now(),
    approved_on DATE,                  -- the day the approval was given (the live head-to-head counts from here)
    actor       TEXT,
    note        TEXT
);
CREATE INDEX IF NOT EXISTS observe_approvals_key_idx ON observe_approvals (key, id DESC);
