-- Focus plan section 6: the owner's holdings and a "hold until profit" exit option.
--  * A trade can be moved to Existing holdings: an in-kind sell fill (source 'move') at the close, the trade points at the
--    holding (moved_to_holding_id) and the holding points back (from_trade_id). Everything about the trade stays.
--  * A holding has an exit mode: v0 (the exit engine) or thesis (no price stop; advice only on Evaluator red, two weak quarters
--    in a row, a news shock or an incident note, and a review date), a review date and a one-line thesis.
--  * Incident notes the owner writes ("promoter arrested", "plant fire") are advice triggers in thesis mode; each fires once.
ALTER TABLE fills DROP CONSTRAINT IF EXISTS fills_source_check;
ALTER TABLE fills ADD CONSTRAINT fills_source_check CHECK (source IN ('manual', 'import', 'move'));

ALTER TABLE holdings_existing ADD COLUMN IF NOT EXISTS exit_mode TEXT NOT NULL DEFAULT 'v0';
ALTER TABLE holdings_existing DROP CONSTRAINT IF EXISTS holdings_exit_mode_check;
ALTER TABLE holdings_existing ADD CONSTRAINT holdings_exit_mode_check CHECK (exit_mode IN ('v0', 'thesis'));
ALTER TABLE holdings_existing ADD COLUMN IF NOT EXISTS review_date DATE;
ALTER TABLE holdings_existing ADD COLUMN IF NOT EXISTS thesis TEXT;
ALTER TABLE holdings_existing ADD COLUMN IF NOT EXISTS from_trade_id BIGINT REFERENCES trades(id);

ALTER TABLE trades ADD COLUMN IF NOT EXISTS moved_to_holding_id BIGINT REFERENCES holdings_existing(id);

CREATE TABLE IF NOT EXISTS holding_incidents (
    id           BIGSERIAL PRIMARY KEY,
    holding_id   BIGINT NOT NULL REFERENCES holdings_existing(id),
    noted_on     DATE NOT NULL,
    note         TEXT NOT NULL,
    handled_on   DATE,                 -- the evening it produced advice
    created_at   TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS holding_incidents_idx ON holding_incidents (holding_id, handled_on);

-- A move to Existing holdings leaves the account in kind: a withdrawal of the shares' value at the close (end_of_day: it happens
-- after the day's price move, so that day's return stays right) with the cost basis of what left (basis: so the 20% guardrail
-- compares the account with the capital still in the test, not with money that left as shares).
ALTER TABLE cash_ledger ADD COLUMN IF NOT EXISTS end_of_day BOOLEAN NOT NULL DEFAULT FALSE;
ALTER TABLE cash_ledger ADD COLUMN IF NOT EXISTS basis NUMERIC(18,4);
