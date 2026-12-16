-- ML brain Step 2a-2/2a-3: the mover model's table. One row per stock per session of the mover universe (India IN_MOVER,
-- US US_LIQ), point in time: features known at that day's close plus the labels that arrive later. Separate from
-- features_daily because that table's Marks and ranks are relative to the 500-stock IN_LIQ universe.
-- Built by `jineeei mover-features` (research/mover_features.py).
CREATE TABLE IF NOT EXISTS mover_daily (
    market          TEXT NOT NULL,
    as_of           DATE NOT NULL,
    symbol          TEXT NOT NULL,
    instrument_id   INT NOT NULL,
    close           DOUBLE PRECISION,   -- adjusted close
    price           REAL,               -- unadjusted close (the price band the stock trades in)
    -- already moved
    ret1 REAL, ret3 REAL, ret5 REAL, ret20 REAL, gap REAL,
    -- trend and breakout
    mom12_1 REAL, near_high REAL, breakout REAL, dist20 REAL, dist55 REAL, dist252 REAL,
    days_since_hi REAL, first_above200 REAL, ma200_dist REAL,
    -- volatility squeeze
    bbw_pct REAL, vol5_60 REAL, volat REAL,
    -- volume and turnover
    vol_ratio REAL, vol_ratio3 REAL, vol_ratio5 REAL, turn_ratio REAL, turn_ratio3 REAL, deliv_change REAL,
    -- size, circuits
    turn20 REAL, turn_rank REAL, circ20 REAL, locked_today REAL,
    -- context
    excess5 REAL, sector5 REAL,
    -- events and results
    days_to_event REAL, days_since_event REAL, event_soon REAL, event_recent REAL,
    results_ahead REAL, results_react REAL, results_react_vol REAL, results_since REAL, since_react REAL,
    -- news (keyword reader), last 5 calendar days
    news_n5 REAL, news_pos5 REAL, news_neg5 REAL,
    -- tradability
    hist_n INT, eligible SMALLINT,
    -- labels (empty until the future is known)
    touch10_5 SMALLINT, touch10_10 SMALLINT, trade10_5 REAL, trade10_10 REAL,
    runup_5 REAL, drawdn_5 REAL, big2 SMALLINT, big3 SMALLINT, big5 SMALLINT,
    next_gap REAL, next_locked SMALLINT,
    PRIMARY KEY (market, as_of, symbol)
);
CREATE INDEX IF NOT EXISTS mover_daily_day ON mover_daily (market, as_of);
