-- New listings: the young-stock features and the two Movers rules (features_daily), what kind of listing a stock is, and
-- estimated lock-up expiries. Run "jineeei features --market X --rebuild --from <date>" to fill past days.
ALTER TABLE features_daily
    ADD COLUMN IF NOT EXISTS age                        REAL,
    ADD COLUMN IF NOT EXISTS new_listing                REAL,
    ADD COLUMN IF NOT EXISTS near_high_l                REAL,
    ADD COLUMN IF NOT EXISTS breakout_l                 REAL,
    ADD COLUMN IF NOT EXISTS base_len                   REAL,
    ADD COLUMN IF NOT EXISTS base_depth                 REAL,
    ADD COLUMN IF NOT EXISTS mom_l                      REAL,
    ADD COLUMN IF NOT EXISTS near_high_any              REAL,
    ADD COLUMN IF NOT EXISTS mom_any                    REAL,
    ADD COLUMN IF NOT EXISTS mom12_1_missing            REAL,
    ADD COLUMN IF NOT EXISTS near_high_missing          REAL,
    ADD COLUMN IF NOT EXISTS rule_listing_breakout      REAL,
    ADD COLUMN IF NOT EXISTS rule_listing_breakout_rank INT,
    ADD COLUMN IF NOT EXISTS rule_listing_momentum      REAL,
    ADD COLUMN IF NOT EXISTS rule_listing_momentum_rank INT;

-- ipo | adr_listing | direct | unknown. Lock-ups are estimated for ipo and unknown only (the owner edits it).
ALTER TABLE instruments ADD COLUMN IF NOT EXISTS listing_kind TEXT NOT NULL DEFAULT 'unknown'
    CHECK (listing_kind IN ('ipo', 'adr_listing', 'direct', 'unknown'));

CREATE TABLE IF NOT EXISTS lockups (
    market      TEXT NOT NULL,
    symbol      TEXT NOT NULL,
    unlock_date DATE NOT NULL,
    kind        TEXT NOT NULL,          -- us_180, in_anchor_30, in_anchor_90, in_pre_ipo_6m, in_promoter_18m
    share_pct   REAL,                   -- share of equity unlocking, when known
    source      TEXT NOT NULL DEFAULT 'rule',
    estimated   BOOLEAN NOT NULL DEFAULT TRUE,
    PRIMARY KEY (market, symbol, unlock_date, kind)
);
