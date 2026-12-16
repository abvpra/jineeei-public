-- "Jineeei trades" round 3 (7 Dec 2026). Paper only.

-- A tooltip for a run-card step (the Done row's token split: "14 in + 3,450 out + 169,150 cache").
ALTER TABLE manager_run_steps ADD COLUMN IF NOT EXISTS tip TEXT;

-- Extended thinking for the run: the token budget it was started with (NULL = off). The thinking TEXT is never stored on the page, in steps or in Telegram.
ALTER TABLE manager_runs ADD COLUMN IF NOT EXISTS thinking_budget INTEGER;
