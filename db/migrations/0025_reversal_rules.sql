-- Movers short-term reversal rules (reversal_dip, oversold_uptrend).
-- Run "jineeei features --market X --rebuild --from <date>" to fill past days.
ALTER TABLE features_daily
    ADD COLUMN IF NOT EXISTS rule_reversal_dip            REAL,
    ADD COLUMN IF NOT EXISTS rule_reversal_dip_rank       INT,
    ADD COLUMN IF NOT EXISTS rule_oversold_uptrend        REAL,
    ADD COLUMN IF NOT EXISTS rule_oversold_uptrend_rank   INT;
