-- "Update" (position adjustment): the owner sets a position to the broker's numbers (total quantity and average price).
-- It is stored as a fill of side 'adjust' (qty = the new total, price = the new average; the old and new numbers, the note and who did it are in
-- `adjust`). It is not a trade: cash, the record, realised P&L, the tax view, advice stats and sizing never see it.
ALTER TABLE fills DROP CONSTRAINT IF EXISTS fills_side_check;
ALTER TABLE fills ADD CONSTRAINT fills_side_check CHECK (side IN ('buy', 'sell', 'adjust'));
ALTER TABLE fills ADD COLUMN IF NOT EXISTS adjust JSONB;
ALTER TABLE trades ADD COLUMN IF NOT EXISTS adjusted BOOLEAN NOT NULL DEFAULT FALSE;

-- One row per update, for a Trades-slot position (kind 'trade', fill_id) or an Existing holding (kind 'holding'): the audit, the undo, and
-- the Groww notice (Groww's numbers when its sync disagreed with what the owner set; never overwritten silently).
CREATE TABLE IF NOT EXISTS position_adjustments (
    id             BIGSERIAL PRIMARY KEY,
    market         TEXT NOT NULL CHECK (market IN ('IN', 'US')),
    kind           TEXT NOT NULL CHECK (kind IN ('trade', 'holding')),
    trade_id       BIGINT REFERENCES trades(id),
    holding_id     BIGINT REFERENCES holdings_existing(id),
    fill_id        BIGINT REFERENCES fills(id),
    symbol         TEXT NOT NULL,
    old_qty        NUMERIC(18,6) NOT NULL,
    old_avg        NUMERIC(18,6) NOT NULL,
    new_qty        NUMERIC(18,6) NOT NULL,
    new_avg        NUMERIC(18,6) NOT NULL,
    note           TEXT,
    made_by        TEXT NOT NULL DEFAULT 'owner',
    at             TIMESTAMPTZ NOT NULL DEFAULT now(),
    undone_at      TIMESTAMPTZ,
    mybook_event_id BIGINT,
    groww_qty      NUMERIC(18,6),
    groww_avg      NUMERIC(18,6),
    groww_seen_at  TIMESTAMPTZ,
    groww_state    TEXT CHECK (groww_state IS NULL OR groww_state IN ('open', 'used', 'kept')),
    CHECK ((trade_id IS NULL) <> (holding_id IS NULL))
);
CREATE INDEX IF NOT EXISTS position_adjustments_idx ON position_adjustments (market, symbol, at);
