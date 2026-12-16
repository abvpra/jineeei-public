-- Treat India and the US as two independent markets with the same depth of data.

ALTER TABLE instruments
    ADD COLUMN IF NOT EXISTS asset_type  TEXT,           -- 'Stock' (common equity), 'ETF', 'Other'
    ADD COLUMN IF NOT EXISTS exchange    TEXT,
    ADD COLUMN IF NOT EXISTS vendor_symbol TEXT,         -- symbol as the listing source spells it (e.g. BRK-B)
    ADD COLUMN IF NOT EXISTS listed_on   DATE,
    ADD COLUMN IF NOT EXISTS delisted_on DATE,
    ADD COLUMN IF NOT EXISTS active      BOOLEAN NOT NULL DEFAULT TRUE;

-- NSE main-board equity is common stock by definition.
UPDATE instruments SET asset_type = 'Stock', exchange = 'NSE'
WHERE market = 'IN' AND asset_type IS NULL;

-- Point-in-time liquidity universes (IN_LIQ, US_LIQ): which instruments were tradable and liquid
-- enough on each date. Backtests read this table, so they never use future knowledge.
CREATE TABLE IF NOT EXISTS universe_snapshots (
    universe       TEXT    NOT NULL,
    as_of          DATE    NOT NULL,
    instrument_id  INT     NOT NULL REFERENCES instruments(id),
    rank           INT     NOT NULL,
    avg_traded_value NUMERIC(22,2) NOT NULL,          -- 20-session average, local currency
    PRIMARY KEY (universe, as_of, instrument_id)
);
CREATE INDEX IF NOT EXISTS universe_snapshots_inst_idx ON universe_snapshots (instrument_id, as_of);

CREATE OR REPLACE VIEW v_universe_latest AS
SELECT s.universe, s.as_of, s.rank, s.avg_traded_value, i.*
FROM universe_snapshots s
JOIN instruments i ON i.id = s.instrument_id
WHERE s.as_of = (SELECT max(as_of) FROM universe_snapshots s2 WHERE s2.universe = s.universe);
