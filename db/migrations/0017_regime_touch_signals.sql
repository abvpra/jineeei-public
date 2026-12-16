-- ML brain prepare phase: P3 (market regime + target-touch labels) and P5 (signals registry + weekly baskets).
-- Numbered 0017 so it never collides with 0015/0016 from other chats; migrations apply once each by name.

-- P3a. Market regime: one row per market per session, the same for every stock that day.
-- Built by `jineeei features` (research/regime.py); join to features_daily on (market, as_of).
CREATE TABLE IF NOT EXISTS regime_daily (
    market        TEXT NOT NULL,
    as_of         DATE NOT NULL,
    idx_ret5      REAL,   -- benchmark return over 5 / 20 / 60 sessions (IN NIFTY 100, US SPY)
    idx_ret20     REAL,
    idx_ret60     REAL,
    idx_ma50      REAL,   -- benchmark close / its 50- and 200-session average - 1
    idx_ma200     REAL,
    idx_vol20     REAL,   -- benchmark 20-session volatility, annualised
    idx_dd252     REAL,   -- benchmark close / its 252-session high - 1 (<= 0)
    vix           REAL,   -- India VIX / Cboe VIX close (empty where not stored)
    vix_chg5      REAL,   -- VIX / VIX 5 sessions earlier - 1
    vix_pct252    REAL,   -- today's VIX as a percentile (0-1) of its last 252 sessions
    breadth_up    REAL,   -- share of the day's liquid stocks that rose
    breadth_up5   REAL,   -- its 5-session average
    breadth_ma50  REAL,   -- share of liquid stocks above their 50- / 200-session average close
    breadth_ma200 REAL,
    hi_lo_52      REAL,   -- share at a 52-week closing high minus share at a 52-week closing low
    disp20        REAL,   -- cross-sectional standard deviation of the liquid stocks' 20-session returns
    fii_net5      REAL,   -- India only: FII / DII net cash buying over the last 5 / 20 sessions, ₹ crore
    fii_net20     REAL,
    dii_net5      REAL,
    dii_net20     REAL,
    PRIMARY KEY (market, as_of)
);

-- P3b. Target-touch labels, added to labels_daily (research/features.py TOUCH_COLS).
-- Trade: buy at the NEXT session's open (adjusted), then daily closes; sessions counted from the entry day.
-- touch{T}_{h}: 1 = a close reached +T% before a close at the stop (-4%), -1 = stop first, 0 = neither in h sessions.
-- trade{T}_{h}: that trade's return before costs (exit at the target close, the stop close, or the h-th close).
-- held{T}_{h}:  sessions held. runup_h / drawdn_h: best / worst close vs the entry within h sessions.
-- Empty until all h sessions are known (or the stock has no bar to enter on).
ALTER TABLE labels_daily
    ADD COLUMN IF NOT EXISTS touch5_5   SMALLINT,
    ADD COLUMN IF NOT EXISTS touch5_10  SMALLINT,
    ADD COLUMN IF NOT EXISTS touch5_15  SMALLINT,
    ADD COLUMN IF NOT EXISTS touch10_5  SMALLINT,
    ADD COLUMN IF NOT EXISTS touch10_10 SMALLINT,
    ADD COLUMN IF NOT EXISTS touch10_15 SMALLINT,
    ADD COLUMN IF NOT EXISTS trade5_5   REAL,
    ADD COLUMN IF NOT EXISTS trade5_10  REAL,
    ADD COLUMN IF NOT EXISTS trade5_15  REAL,
    ADD COLUMN IF NOT EXISTS trade10_5  REAL,
    ADD COLUMN IF NOT EXISTS trade10_10 REAL,
    ADD COLUMN IF NOT EXISTS trade10_15 REAL,
    ADD COLUMN IF NOT EXISTS held5_5    SMALLINT,
    ADD COLUMN IF NOT EXISTS held5_10   SMALLINT,
    ADD COLUMN IF NOT EXISTS held5_15   SMALLINT,
    ADD COLUMN IF NOT EXISTS held10_5   SMALLINT,
    ADD COLUMN IF NOT EXISTS held10_10  SMALLINT,
    ADD COLUMN IF NOT EXISTS held10_15  SMALLINT,
    ADD COLUMN IF NOT EXISTS runup_5    REAL,
    ADD COLUMN IF NOT EXISTS runup_10   REAL,
    ADD COLUMN IF NOT EXISTS runup_15   REAL,
    ADD COLUMN IF NOT EXISTS drawdn_5   REAL,
    ADD COLUMN IF NOT EXISTS drawdn_10  REAL,
    ADD COLUMN IF NOT EXISTS drawdn_15  REAL;

-- P5a. Signals registry: any algo's daily ranked list (Marks, a Movers rule, later an ML recipe).
-- rank 1 = first pick. Built-in signals are copied from features_daily by `jineeei signals`.
CREATE TABLE IF NOT EXISTS signals_daily (
    market   TEXT NOT NULL,
    as_of    DATE NOT NULL,
    signal   TEXT NOT NULL,
    symbol   TEXT NOT NULL,
    score    REAL,
    rank     INT NOT NULL,
    PRIMARY KEY (market, as_of, signal, symbol)
);
CREATE INDEX IF NOT EXISTS signals_daily_sig ON signals_daily (market, signal, as_of, rank);

-- P5b. Weekly-basket evaluation results, one row per market + signal for each run.
CREATE TABLE IF NOT EXISTS signal_eval (
    id       BIGSERIAL PRIMARY KEY,
    run_at   TIMESTAMPTZ NOT NULL DEFAULT now(),
    market   TEXT NOT NULL,
    signal   TEXT NOT NULL,
    params   JSONB NOT NULL,
    stats    JSONB NOT NULL,
    verdict  TEXT
);
CREATE INDEX IF NOT EXISTS signal_eval_latest ON signal_eval (market, signal, run_at DESC);
