-- Daily feature table for the ML brain (plan item 10): what was known at each close, and what happened next.
-- Built by `jineeei features`; column list mirrors src/jineeei/research/features.py (a test checks they match).

CREATE TABLE IF NOT EXISTS features_daily (
    market         TEXT NOT NULL,
    as_of          DATE NOT NULL,
    symbol         TEXT NOT NULL,
    instrument_id  INT NOT NULL,
    close          DOUBLE PRECISION,   -- adjusted close on as_of
    -- Marks (point in time): each part a 0-100 percentile among the day's liquid stocks (news_neg: 0-100 badness);
    -- marks_* use the default weights in config/marks.toml
    mk_valuation             REAL,
    mk_fii                   REAL,
    mk_dii                   REAL,
    mk_results               REAL,
    mk_comeback              REAL,
    mk_momentum              REAL,
    mk_quality               REAL,
    mk_near_high             REAL,
    mk_low_vol               REAL,
    mk_delivery              REAL,
    mk_news                  REAL,
    mk_news_pos              REAL,
    mk_news_neg              REAL,
    mk_pre_event             REAL,
    marks_total              REAL,
    marks_coverage           REAL,
    marks_rank               INT,
    -- Movers start-day features (research/movers.py FEATURES)
    ret5                     REAL,
    ret20                    REAL,
    mom12_1                  REAL,
    near_high                REAL,
    breakout                 REAL,
    vol_ratio                REAL,
    vol_ratio5               REAL,
    gap                      REAL,
    volat                    REAL,
    excess5                  REAL,
    sector5                  REAL,
    deliv_change             REAL,
    event_soon               REAL,
    event_recent             REAL,
    -- Movers rules: score (higher = buy first; empty = not eligible today) and order among the day's liquid stocks
    rule_momentum            REAL,
    rule_momentum_rank       INT,
    rule_breakout_volume     REAL,
    rule_breakout_volume_rank INT,
    rule_early_move          REAL,
    rule_early_move_rank     INT,
    rule_trend_quality       REAL,
    rule_trend_quality_rank  INT,
    rule_pre_event           REAL,
    rule_pre_event_rank      INT,
    rule_post_event          REAL,
    rule_post_event_rank     INT,
    rule_rebound             REAL,
    rule_rebound_rank        INT,
    rule_sector_wave         REAL,
    rule_sector_wave_rank    INT,
    rule_high_vol            REAL,
    rule_high_vol_rank       INT,
    -- extras; mkt_* are the equal-weighted liquid universe's return, the same for every stock that day
    ret1                     REAL,
    vol20                    REAL,
    beta60                   REAL,
    turn_rank                REAL,
    mkt_ret5                 REAL,
    mkt_ret20                REAL,
    days_to_event            REAL,
    days_since_event         REAL,
    PRIMARY KEY (market, as_of, symbol)
);
CREATE INDEX IF NOT EXISTS features_daily_day ON features_daily (market, as_of);

-- Forward returns (fractions: 0.012 = +1.2%), close to close, h sessions ahead; empty until the future is known
-- or when the stock has no close then. ex_univ = minus the median of that day's liquid stocks, ex_idx = minus
-- the benchmark's return (India NIFTY 100, US SPY). Returns are clipped to -90%..+200% like prediction_outcomes.
CREATE TABLE IF NOT EXISTS labels_daily (
    market         TEXT NOT NULL,
    as_of          DATE NOT NULL,
    symbol         TEXT NOT NULL,
    instrument_id  INT NOT NULL,
    fwd_ret_1                REAL,
    ex_univ_1                REAL,
    ex_idx_1                 REAL,
    fwd_ret_5                REAL,
    ex_univ_5                REAL,
    ex_idx_5                 REAL,
    fwd_ret_20               REAL,
    ex_univ_20               REAL,
    ex_idx_20                REAL,
    PRIMARY KEY (market, as_of, symbol)
);
CREATE INDEX IF NOT EXISTS labels_daily_day ON labels_daily (market, as_of);
