-- Observation tracker: which label recipe produced a row's ret10 / bench10 / ret10_x, and the benchmark dates it used.
-- label_version < the config's [label] version means the row is re-labelled by the next `observe` run (v2 = the benchmark over the
-- stock's own entry date and exit date, NIFTY 500 / SPY, the same round-trip cost on both sides). NULL = labelled before versions existed.
ALTER TABLE observation_cohorts ADD COLUMN IF NOT EXISTS label_version   SMALLINT;
ALTER TABLE observation_cohorts ADD COLUMN IF NOT EXISTS bench_entry_date DATE;
ALTER TABLE observation_cohorts ADD COLUMN IF NOT EXISTS bench_exit_date  DATE;
ALTER TABLE observation_cohorts ADD COLUMN IF NOT EXISTS bench_ref        TEXT;   -- 'open' (the benchmark's open of the entry date) or 'prev_close' (its open was missing)
