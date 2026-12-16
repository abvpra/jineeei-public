-- The models' top stocks across the whole liquid universe (not only the pool), stored with each run.
ALTER TABLE pool_runs ADD COLUMN IF NOT EXISTS top JSONB;
