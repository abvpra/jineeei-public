-- The owner's own forecasts ("predictions log"): saved before the outcome is known, scored
-- automatically against daily bars, compared with how often a random forecast of that size hits.
-- A prediction has one or more ordered legs (a touch of a level inside a date window, a close
-- beyond a level, or a move in a direction) and an optional trade plan.
CREATE TABLE IF NOT EXISTS predictions (
    id            BIGSERIAL PRIMARY KEY,
    market        TEXT NOT NULL CHECK (market IN ('IN', 'US')),
    symbol        TEXT NOT NULL,
    created_at    TIMESTAMPTZ NOT NULL DEFAULT now(),   -- server time, immutable
    stated_at     TIMESTAMPTZ,                          -- when the owner says he made it (back-entered)
    ref_price     NUMERIC(18,4),                        -- last close when it was saved
    thesis        TEXT NOT NULL DEFAULT '',
    tags          TEXT[] NOT NULL DEFAULT '{}',
    status        TEXT NOT NULL DEFAULT 'open' CHECK (status IN ('open', 'scored', 'cancelled')),
    cancelled_at  TIMESTAMPTZ,
    plan_entry    NUMERIC(18,4),
    plan_target   NUMERIC(18,4),
    plan_stop     NUMERIC(18,4),                        -- a daily close at or below it exits
    plan_exit_by  DATE,
    plan_result   JSONB
);
CREATE INDEX IF NOT EXISTS predictions_symbol_idx ON predictions (market, symbol);

CREATE TABLE IF NOT EXISTS prediction_legs (
    id             BIGSERIAL PRIMARY KEY,
    prediction_id  BIGINT NOT NULL REFERENCES predictions (id) ON DELETE CASCADE,
    leg_no         INT NOT NULL,
    kind           TEXT NOT NULL CHECK (kind IN ('touch_below', 'touch_above', 'close_below', 'close_above',
                                                 'direction_up', 'direction_down')),
    level          NUMERIC(18,4),                       -- price, for the touch / close kinds
    pct            NUMERIC(8,4),                        -- fraction (0.05 = 5%), for the direction kinds
    window_start   DATE NOT NULL,
    window_end     DATE NOT NULL,
    hit            BOOLEAN,                             -- NULL while waiting
    hit_date       DATE,
    best_price     NUMERIC(18,4),                       -- closest approach inside the window
    miss_by_pct    NUMERIC(8,4),
    days_off       INT,                                 -- sessions from the window (negative = early); misses only
    base_rate      NUMERIC(6,4),                        -- how often a random forecast this size hit
    scored_at      TIMESTAMPTZ,
    UNIQUE (prediction_id, leg_no),
    CHECK (window_end >= window_start),
    CHECK ((level IS NOT NULL AND level > 0) OR (pct IS NOT NULL AND pct > 0))
);

-- A saved forecast cannot be rewritten: only its status, scores and the cancel time may change.
CREATE OR REPLACE FUNCTION predictions_immutable() RETURNS trigger AS $$
BEGIN
    IF NEW.market <> OLD.market OR NEW.symbol <> OLD.symbol OR NEW.created_at <> OLD.created_at
       OR NEW.stated_at IS DISTINCT FROM OLD.stated_at OR NEW.ref_price IS DISTINCT FROM OLD.ref_price
       OR NEW.thesis <> OLD.thesis OR NEW.tags <> OLD.tags OR NEW.plan_entry IS DISTINCT FROM OLD.plan_entry
       OR NEW.plan_target IS DISTINCT FROM OLD.plan_target OR NEW.plan_stop IS DISTINCT FROM OLD.plan_stop
       OR NEW.plan_exit_by IS DISTINCT FROM OLD.plan_exit_by THEN
        RAISE EXCEPTION 'a saved prediction cannot be edited; cancel it (before its first window) and enter a new one';
    END IF;
    RETURN NEW;
END $$ LANGUAGE plpgsql;
DROP TRIGGER IF EXISTS predictions_immutable_t ON predictions;
CREATE TRIGGER predictions_immutable_t BEFORE UPDATE ON predictions
    FOR EACH ROW EXECUTE FUNCTION predictions_immutable();

CREATE OR REPLACE FUNCTION prediction_legs_immutable() RETURNS trigger AS $$
BEGIN
    IF NEW.prediction_id <> OLD.prediction_id OR NEW.leg_no <> OLD.leg_no OR NEW.kind <> OLD.kind
       OR NEW.level IS DISTINCT FROM OLD.level OR NEW.pct IS DISTINCT FROM OLD.pct
       OR NEW.window_start <> OLD.window_start OR NEW.window_end <> OLD.window_end THEN
        RAISE EXCEPTION 'a saved prediction leg cannot be edited';
    END IF;
    RETURN NEW;
END $$ LANGUAGE plpgsql;
DROP TRIGGER IF EXISTS prediction_legs_immutable_t ON prediction_legs;
CREATE TRIGGER prediction_legs_immutable_t BEFORE UPDATE ON prediction_legs
    FOR EACH ROW EXECUTE FUNCTION prediction_legs_immutable();
