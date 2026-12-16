-- Movers rule "52-week breakout after a positive results reaction" (breakout_results).
-- Run "jineeei features --market X --rebuild --from <date>" to fill past days.
ALTER TABLE features_daily
    ADD COLUMN IF NOT EXISTS rule_breakout_results      REAL,
    ADD COLUMN IF NOT EXISTS rule_breakout_results_rank INT;
