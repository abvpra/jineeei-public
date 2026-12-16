-- "Jineeei trades" panel (6 Dec 2026): owner overrides (rare), the entry context for the record, the mute switch. Paper only.

-- A force sell is an exec order with origin 'owner_override' (its fill closes the trade with exit_reason 'owner_override'; the trade is scored on its
-- own row and left out of the model's record and the verdict).
ALTER TABLE manager_exec_orders DROP CONSTRAINT IF EXISTS manager_exec_orders_origin_check;
ALTER TABLE manager_exec_orders ADD CONSTRAINT manager_exec_orders_origin_check CHECK (origin IN ('manager', 'exit', 'shadow', 'control', 'owner_override'));
ALTER TABLE manager_exec_orders ADD COLUMN IF NOT EXISTS override_reason TEXT;

-- What the model was shown about the stock when it bought: {"lane": ..., "stage": ...}, for "by lane" and "by stage at entry" in the record.
ALTER TABLE manager_plans ADD COLUMN IF NOT EXISTS context JSONB NOT NULL DEFAULT '{}'::jsonb;

-- Mute the fill / exit / NAV messages (the security alerts are never muted), like the Trades page.
ALTER TABLE manager_accounts ADD COLUMN IF NOT EXISTS mute BOOLEAN NOT NULL DEFAULT FALSE;
