-- Champion / challenger for the meta-labeling model (14 Nov 2026). Every night the Recommended order of the old ranking and the order
-- the meta model would give are both stored, with the meta scores of the pool candidates they were made from. Once the pool run's
-- 10 sessions have passed, the outcomes of both orders' top picks are stored too, so the live head-to-head never recomputes the past.
CREATE TABLE IF NOT EXISTS observe_orders (
    id           BIGSERIAL PRIMARY KEY,
    market       TEXT NOT NULL CHECK (market IN ('IN', 'US')),
    as_of        DATE NOT NULL,                  -- the pool run's feature day (the close the lists were made on)
    created_at   TIMESTAMPTZ NOT NULL DEFAULT now(),
    has_model    BOOLEAN NOT NULL DEFAULT FALSE, -- a meta model could be fitted that night (else both orders are the old one)
    live         BOOLEAN NOT NULL DEFAULT FALSE, -- the new order was in force that night (gate open)
    meta_scores  JSONB NOT NULL DEFAULT '{}'::jsonb,   -- pool candidate -> meta score (chance of +10% before -5%)
    p_means      JSONB NOT NULL DEFAULT '{}'::jsonb,   -- pool candidate -> the models' mean p (for the displayed, calibrated chance)
    old_order    JSONB NOT NULL DEFAULT '[]'::jsonb,   -- [{symbol, rank}] the displayed Recommended top, old ranking
    new_order    JSONB NOT NULL DEFAULT '[]'::jsonb,   -- the same, meta model's order
    status       TEXT NOT NULL DEFAULT 'open' CHECK (status IN ('open', 'complete')),
    outcomes     JSONB,                          -- symbol -> {win, best_gain, worst_drop, ret_d10} of both orders' top picks, when complete
    UNIQUE (market, as_of)
);
CREATE INDEX IF NOT EXISTS observe_orders_idx ON observe_orders (market, as_of);

-- Telegram alerts the tracker sent (so a standing proposal is not repeated every night).
CREATE TABLE IF NOT EXISTS observe_alerts (
    id        BIGSERIAL PRIMARY KEY,
    market    TEXT NOT NULL CHECK (market IN ('IN', 'US')),
    kind      TEXT NOT NULL,
    sent_at   TIMESTAMPTZ NOT NULL DEFAULT now(),
    text      TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS observe_alerts_idx ON observe_alerts (market, kind, sent_at DESC);
