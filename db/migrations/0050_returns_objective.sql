-- The 2-week return objective (13 Nov 2026): labels ret10 / ret10_x on the observation rows, the return model's order beside the meta model's in
-- the nightly shadow, and a fourth console approval switch (`jineeei observe --approve returns`).

-- ret10 = close(session 10) / open(entry session) - 1 - round-trip cost; bench10 = the benchmark's return over the same days; ret10_x = ret10 - bench10.
-- The old touch labels (win, touches, best gain, worst drop) stay as they are.
ALTER TABLE observation_cohorts ADD COLUMN IF NOT EXISTS ret10   REAL;
ALTER TABLE observation_cohorts ADD COLUMN IF NOT EXISTS bench10 REAL;
ALTER TABLE observation_cohorts ADD COLUMN IF NOT EXISTS ret10_x REAL;

-- The return model's scores / order of the pool candidates, stored every night next to the meta model's (same row, same old order).
ALTER TABLE observe_orders ADD COLUMN IF NOT EXISTS ret_has_model BOOLEAN NOT NULL DEFAULT FALSE;
ALTER TABLE observe_orders ADD COLUMN IF NOT EXISTS ret_live      BOOLEAN NOT NULL DEFAULT FALSE;   -- the return order was in force that night (gate open)
ALTER TABLE observe_orders ADD COLUMN IF NOT EXISTS ret_scores    JSONB NOT NULL DEFAULT '{}'::jsonb;  -- pool candidate -> the return model score (the predicted median, or median per spread)
ALTER TABLE observe_orders ADD COLUMN IF NOT EXISTS ret_order     JSONB NOT NULL DEFAULT '[]'::jsonb;  -- [{symbol, rank}] the displayed Recommended top, return model's order

-- A fourth switch: `returns` (the return-model order). Append-only table, so only the allowed keys change.
ALTER TABLE observe_approvals DROP CONSTRAINT IF EXISTS observe_approvals_key_check;
ALTER TABLE observe_approvals ADD CONSTRAINT observe_approvals_key_check CHECK (key IN ('meta', 'calibration', 'calibration_order', 'returns'));
