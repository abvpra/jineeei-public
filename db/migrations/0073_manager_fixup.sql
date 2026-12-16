-- One fix-up submission for format-only rejections (7 Dec 2026). Paper only.
-- fixup_symbols: set when EVERY rejection of the first submission had only the code "schema"; the same token may then submit those symbols once more.
ALTER TABLE manager_runs ADD COLUMN IF NOT EXISTS fixup_symbols TEXT[];
ALTER TABLE manager_runs ADD COLUMN IF NOT EXISTS fixup_used_at TIMESTAMPTZ;
