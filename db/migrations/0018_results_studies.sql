-- Results studies (2026-10-26).
-- 1. The Recommended pool gets a fifth source: "Strong results" (quarterly profit up > 30% q/q and
--    y/y, positive bases, no recent loss or big fall; research/strong_results.py).
ALTER TABLE recommended_pool DROP CONSTRAINT IF EXISTS recommended_pool_source_check;
ALTER TABLE recommended_pool ADD CONSTRAINT recommended_pool_source_check
    CHECK (source IN ('movers', 'algo', 'event_rule', 'results', 'prediction', 'manual'));

-- 2. Feature table: the Movers study's results-reaction features and its three new rules
--    (run "jineeei features --market X --rebuild" once to fill past days).
ALTER TABLE features_daily
    ADD COLUMN IF NOT EXISTS results_ahead            REAL,
    ADD COLUMN IF NOT EXISTS results_react            REAL,
    ADD COLUMN IF NOT EXISTS results_react_vol        REAL,
    ADD COLUMN IF NOT EXISTS results_since            REAL,
    ADD COLUMN IF NOT EXISTS since_react              REAL,
    ADD COLUMN IF NOT EXISTS rule_results_runup       REAL,
    ADD COLUMN IF NOT EXISTS rule_results_runup_rank  INT,
    ADD COLUMN IF NOT EXISTS rule_post_drop_rebound   REAL,
    ADD COLUMN IF NOT EXISTS rule_post_drop_rebound_rank INT,
    ADD COLUMN IF NOT EXISTS rule_post_results_weak   REAL,
    ADD COLUMN IF NOT EXISTS rule_post_results_weak_rank INT;
