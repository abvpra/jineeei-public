-- Advice whose trigger has passed (results date gone, target no longer reached on the current average, a v0 advice on a holding)
-- is expired by the evening run: a new state on the owner's action log (append-only; the reason says why).
ALTER TABLE exit_advice_actions DROP CONSTRAINT IF EXISTS exit_advice_actions_state_check;
ALTER TABLE exit_advice_actions ADD CONSTRAINT exit_advice_actions_state_check
    CHECK (state IN ('done', 'partly', 'ignored', 'superseded', 'undone', 'expired'));
