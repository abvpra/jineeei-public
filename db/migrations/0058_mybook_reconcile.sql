-- My Book reconciliation (4b item 1): events that come from the broker's order history carry the broker's trade id (once each),
-- and the reconciliation's own result is stored as a run so the page can say when and how the log was brought in line.
ALTER TABLE mybook_events ADD COLUMN IF NOT EXISTS broker_ref TEXT;
CREATE UNIQUE INDEX IF NOT EXISTS mybook_events_broker_ref_uq ON mybook_events (broker_ref) WHERE broker_ref IS NOT NULL;

ALTER TABLE mybook_runs DROP CONSTRAINT IF EXISTS mybook_runs_kind_check;
ALTER TABLE mybook_runs ADD CONSTRAINT mybook_runs_kind_check CHECK (kind IN ('screen', 'study', 'radar', 'radar_study', 'reconcile'));
