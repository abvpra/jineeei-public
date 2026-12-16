-- Focus plan section 5: equal, small positions. Every trade stores how big it was against the slot when it was bought:
-- {slot, tolerance, cost, ratio, over_slot, over_budget, cash_after, reason}. A buy above 1.2x the slot, or one that takes cash
-- below zero (more than the money put in), needs a reason, stored here and shown in the record. Older trades have NULL.
ALTER TABLE trades ADD COLUMN IF NOT EXISTS sizing JSONB;
