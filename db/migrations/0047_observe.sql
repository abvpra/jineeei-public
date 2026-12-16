-- Observation tracker (13 Nov 2026): every candidate that enters the whole pool or the Recommended top 10 is watched for N sessions
-- with no trade rules (no stop, no target, no exit): the path of the price after the next open. One row per (stock, entry day).
-- The entry features are frozen the night the stock entered (point in time: prices, pool entries, model runs and Evaluator marks
-- up to that close only). Backfilled rows are marked origin = 'history'. Baseline rows are random liquid stocks on the same days.
CREATE TABLE IF NOT EXISTS observation_cohorts (
    id            BIGSERIAL PRIMARY KEY,
    market        TEXT NOT NULL CHECK (market IN ('IN', 'US')),
    symbol        TEXT NOT NULL,
    entry_day     DATE NOT NULL,                 -- the close the stock entered on; the watch starts at the next session's open
    kind          TEXT NOT NULL DEFAULT 'cohort' CHECK (kind IN ('cohort', 'baseline')),
    origin        TEXT NOT NULL DEFAULT 'live' CHECK (origin IN ('live', 'history')),
    basis         TEXT NOT NULL DEFAULT '',      -- pool | top10 | pool+top10 | signals | baseline
    in_pool       BOOLEAN NOT NULL DEFAULT FALSE,
    in_top10      BOOLEAN NOT NULL DEFAULT FALSE,
    fresh         BOOLEAN NOT NULL DEFAULT TRUE, -- no earlier row of this stock whose window still overlaps this one
    -- entry features (frozen at entry_day's close)
    close         REAL,
    sources       JSONB NOT NULL DEFAULT '[]'::jsonb,   -- pool entries: "source:detail"
    lanes         JSONB NOT NULL DEFAULT '[]'::jsonb,   -- lane ids
    scores        JSONB NOT NULL DEFAULT '{}'::jsonb,   -- per model: p (chance of +10% before -5%) and rank percentile, as stored then
    p_mean        REAL,                          -- mean of the voting models' p: the predicted chance used for calibration
    ensemble_pct  REAL,
    agree         INT,
    voters        INT,
    top_rank      INT,                           -- rank in the Recommended top list (1 = first), when in it
    stage         TEXT,
    ret5          REAL,                          -- 5-day return before entry
    eval_verdict  TEXT,
    eval_mark     REAL,
    eval_flags    JSONB NOT NULL DEFAULT '[]'::jsonb,   -- Evaluator checks that were red or amber: "id:status"
    sector        TEXT,
    vol20         REAL,
    days_to_results REAL,
    features      JSONB NOT NULL DEFAULT '{}'::jsonb,   -- the numeric inputs of the meta model, the same facts again in one place
    created_at    TIMESTAMPTZ NOT NULL DEFAULT now(),
    -- the path (empty until the first session after entry)
    status        TEXT NOT NULL DEFAULT 'open' CHECK (status IN ('open', 'complete', 'no_data')),
    sessions      INT NOT NULL DEFAULT 0,        -- sessions observed so far (the entry session is session 1)
    entry_date    DATE,                          -- the entry session
    entry_px      REAL,                          -- adjusted open of the entry session
    best_gain     REAL,                          -- highest high / entry - 1
    worst_drop    REAL,                          -- lowest low / entry - 1
    day_best      INT,
    day_worst     INT,
    first_extreme TEXT,                          -- up | down | same_day: which of the best and worst came first
    ret_d5        REAL,                          -- close of session 5 / entry - 1
    ret_d10       REAL,                          -- close of the last session / entry - 1
    touch_up5     BOOLEAN, touch_up10 BOOLEAN, touch_up15 BOOLEAN,
    touch_dn5     BOOLEAN, touch_dn8 BOOLEAN,
    dd_before_best REAL,                         -- worst peak-to-trough drop before the best day
    dip_before_best REAL,                        -- lowest low on the days before the best day (0 when the best day is the first)
    win           SMALLINT,                      -- 1 = +10% reached on an earlier day than -5%; 0 otherwise (a same-day touch of both is a loss)
    path          JSONB,                         -- per session: [high, low, close] vs entry (for the page and for re-reading with other widths)
    updated_at    TIMESTAMPTZ,
    UNIQUE (market, symbol, entry_day, kind)
);
CREATE INDEX IF NOT EXISTS observation_cohorts_day ON observation_cohorts (market, entry_day);
CREATE INDEX IF NOT EXISTS observation_cohorts_open ON observation_cohorts (market, status);

-- The latest analysis for the Observation page and the verdict board: distributions, calibration, dip stats, widths, the meta model.
CREATE TABLE IF NOT EXISTS observe_analysis (
    id        BIGSERIAL PRIMARY KEY,
    market    TEXT NOT NULL CHECK (market IN ('IN', 'US')),
    ran_at    TIMESTAMPTZ NOT NULL DEFAULT now(),
    n_rows    INT NOT NULL DEFAULT 0,            -- completed cohort rows behind it
    result    JSONB NOT NULL
);
CREATE INDEX IF NOT EXISTS observe_analysis_idx ON observe_analysis (market, ran_at DESC);
