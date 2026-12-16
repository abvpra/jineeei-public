-- The owner's own handling of his picks ("my exits"), tracked next to the rule-based outcome:
-- an optional real buy price, per-exit Auto/Manual switches (take profit, stop loss, time
-- limit) and a manual close (date + price he typed).
ALTER TABLE paper_picks ADD COLUMN IF NOT EXISTS my_entry_price NUMERIC(14,4);
ALTER TABLE paper_picks ADD COLUMN IF NOT EXISTS my_auto JSONB NOT NULL DEFAULT '{}';
ALTER TABLE paper_picks ADD COLUMN IF NOT EXISTS my_close_date DATE;
ALTER TABLE paper_picks ADD COLUMN IF NOT EXISTS my_close_price NUMERIC(14,4);
ALTER TABLE paper_picks ADD COLUMN IF NOT EXISTS my_closed_at TIMESTAMPTZ;
ALTER TABLE paper_picks ADD COLUMN IF NOT EXISTS my_status TEXT;          -- pending | open | closed
ALTER TABLE paper_picks ADD COLUMN IF NOT EXISTS my_exit_date DATE;
ALTER TABLE paper_picks ADD COLUMN IF NOT EXISTS my_exit_price NUMERIC(14,4);
ALTER TABLE paper_picks ADD COLUMN IF NOT EXISTS my_exit_reason TEXT;     -- manual | target | stop | time
ALTER TABLE paper_picks ADD COLUMN IF NOT EXISTS my_ret_net NUMERIC(10,6);
ALTER TABLE paper_picks ADD COLUMN IF NOT EXISTS my_days_held INT;
