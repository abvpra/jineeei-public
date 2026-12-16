-- Recommended hub phase E: the "New listings" lane. The pool gets a seventh source, and a stock's listing kind records whether
-- the owner set it (the nightly classifier never overrides an owner's choice).
ALTER TABLE recommended_pool DROP CONSTRAINT IF EXISTS recommended_pool_source_check;
ALTER TABLE recommended_pool ADD CONSTRAINT recommended_pool_source_check
    CHECK (source IN ('movers', 'algo', 'event_rule', 'results', 'nowcast', 'new_listing', 'prediction', 'manual'));

ALTER TABLE instruments ADD COLUMN IF NOT EXISTS listing_kind_set BOOLEAN NOT NULL DEFAULT FALSE;
