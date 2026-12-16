-- News catalysts (25 Nov 2026): what the filings and news say, how big it is for the company, when it could first be
-- traded, and what the market did next. Advice / research only.

-- One row per announcement / news item that passed the keyword pre-filter and was read by the local model.
-- Numbers are kept only when they were found in the text (validated); amounts are stored in INR crore (India)
-- or USD million (US), see amount_unit.
CREATE TABLE IF NOT EXISTS news_catalyst_items (
    news_id          TEXT NOT NULL,                 -- news_items.id
    model            TEXT NOT NULL,
    prompt_version   INT  NOT NULL,
    market           TEXT NOT NULL,
    symbol           TEXT NOT NULL,
    published_at     TIMESTAMPTZ NOT NULL,          -- the point-in-time stamp (when the exchange / wire published it)
    release_timing   TEXT NOT NULL CHECK (release_timing IN ('pre_open', 'market_hours', 'after_close', 'holiday')),
    first_session    DATE,                          -- first session whose OPEN comes after publication (day 1)
    ref_session      DATE,                          -- session of the last close before publication (the gap's base)
    type             TEXT NOT NULL,                 -- order_win, sales_update, approval, acquisition, buyback, fund_raise, guidance, other
    direction        SMALLINT,                      -- -1 / 0 / +1 for the stock's price, as read
    amount           DOUBLE PRECISION,              -- in amount_unit; NULL when not stated or not found in the text
    amount_unit      TEXT,                          -- INR_cr | USD_m
    amount_text      TEXT,                          -- as written in the filing
    counterparty     TEXT,                          -- govt | private | export | unknown
    counterparty_name TEXT,
    period_text      TEXT,                          -- e.g. '3 years'
    period_months    DOUBLE PRECISION,
    yoy_pct          DOUBLE PRECISION,              -- stated year-on-year growth (sales updates)
    order_book       DOUBLE PRECISION,              -- stated order book after the order, same unit as amount
    repeat_client    BOOLEAN,
    first_of_kind    BOOLEAN,
    text_source      TEXT NOT NULL,                 -- pdf | text_only
    validated        BOOLEAN NOT NULL,              -- every number kept was found in the text
    dropped          TEXT[] NOT NULL DEFAULT '{}',  -- fields the model gave that were not found in the text, and so were dropped
    -- materiality (news_materiality.py): ratios at publication time, point in time
    mat_rev_pct      DOUBLE PRECISION,              -- amount / trailing-4-quarter revenue
    mat_mcap_pct     DOUBLE PRECISION,              -- amount / market cap
    mat_growth_pp    DOUBLE PRECISION,              -- stated growth minus the mean of the company's last 4 updates (percentage points)
    mat_book_pct     DOUBLE PRECISION,              -- amount / order book before the order
    bucket           TEXT,                          -- small | meaningful | large | transformational | unsized
    headline         TEXT,
    url              TEXT,
    extracted_at     TIMESTAMPTZ NOT NULL DEFAULT now(),
    PRIMARY KEY (news_id, model)
);
CREATE INDEX IF NOT EXISTS news_catalyst_items_time ON news_catalyst_items (market, published_at DESC);
CREATE INDEX IF NOT EXISTS news_catalyst_items_symbol ON news_catalyst_items (market, symbol, published_at DESC);

-- Which items were looked at and how it went, so each is read once (a failed one is retried a few times) and the
-- backfill can resume.
CREATE TABLE IF NOT EXISTS news_catalyst_seen (
    news_id     TEXT NOT NULL,
    model       TEXT NOT NULL,
    status      TEXT NOT NULL,        -- extracted | not_a_catalyst | no_text | failed
    attempts    INT  NOT NULL DEFAULT 1,
    last_error  TEXT,
    updated_at  TIMESTAMPTZ NOT NULL DEFAULT now(),
    PRIMARY KEY (news_id, model)
);

-- "Movers explained": the day's top gainers and losers against the index, and what the news says caused each move.
CREATE TABLE IF NOT EXISTS movers_explained (
    market      TEXT NOT NULL,
    as_of       DATE NOT NULL,
    symbol      TEXT NOT NULL,
    side        TEXT NOT NULL CHECK (side IN ('gain', 'loss')),
    ret         DOUBLE PRECISION,       -- the day's return
    rel_ret     DOUBLE PRECISION,       -- minus the index's return
    rank        INT NOT NULL,           -- 1 = biggest on its side
    cause       TEXT NOT NULL CHECK (cause IN ('news', 'results', 'sector', 'none')),
    news_id     TEXT,
    news_type   TEXT,
    cause_text  TEXT,                   -- one line
    llm         BOOLEAN NOT NULL DEFAULT FALSE,   -- the line was written by the local model (else by a rule)
    big         BOOLEAN NOT NULL DEFAULT FALSE,   -- a large move (counted in the weekly no-news tally)
    created_at  TIMESTAMPTZ NOT NULL DEFAULT now(),
    PRIMARY KEY (market, as_of, symbol)
);
CREATE INDEX IF NOT EXISTS movers_explained_day ON movers_explained (market, as_of DESC);

-- The news-catalyst study: one stored run per market (Research > Results shows the newest, the verdict board reads it).
CREATE TABLE IF NOT EXISTS news_catalyst_runs (
    id            BIGSERIAL PRIMARY KEY,
    kind          TEXT NOT NULL DEFAULT 'study',     -- study (gap and tradable variants) | intraday (daily-bar day-1 study) | minute (minute-bar rules)
    market        TEXT NOT NULL CHECK (market IN ('IN', 'US')),
    window_start  DATE,
    window_end    DATE,
    result        JSONB NOT NULL,
    created_at    TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS news_catalyst_runs_idx ON news_catalyst_runs (kind, market, created_at DESC);

-- The watchlist for a session: the 08:40 "Tomorrow's catalysts" list, kept so the 15-minute watch knows which stocks to follow.
CREATE TABLE IF NOT EXISTS news_intraday_watch (
    market      TEXT NOT NULL,
    day         DATE NOT NULL,            -- the session the list is for
    symbol      TEXT NOT NULL,
    news_id     TEXT,
    type        TEXT,
    bucket      TEXT,
    score       DOUBLE PRECISION,
    ref_close   DOUBLE PRECISION,         -- close of the last session before the news (the gap's base)
    created_at  TIMESTAMPTZ NOT NULL DEFAULT now(),
    PRIMARY KEY (market, day, symbol)
);

-- What the 15-minute watch saw: one price per stock per run (the opening range comes from 1-minute bars when stored, else from these).
CREATE TABLE IF NOT EXISTS news_intraday_ticks (
    market  TEXT NOT NULL,
    symbol  TEXT NOT NULL,
    ts      TIMESTAMPTZ NOT NULL,
    price   DOUBLE PRECISION NOT NULL,
    source  TEXT,
    PRIMARY KEY (market, symbol, ts)
);

-- Paper entries of the lane IN:news:intraday (experimental). Never an order: a record that is scored like the Paper test.
CREATE TABLE IF NOT EXISTS news_intraday_paper (
    id           BIGSERIAL PRIMARY KEY,
    market       TEXT NOT NULL,
    day          DATE NOT NULL,
    symbol       TEXT NOT NULL,
    rule         TEXT NOT NULL,           -- orb15 | orb30 (range break) | vwap
    entered_at   TIMESTAMPTZ NOT NULL,
    entry        DOUBLE PRECISION NOT NULL,
    stop         DOUBLE PRECISION NOT NULL,
    target       DOUBLE PRECISION,
    range_high   DOUBLE PRECISION,
    range_low    DOUBLE PRECISION,
    open_price   DOUBLE PRECISION,
    source       TEXT NOT NULL,           -- bars (1-minute bars) | ticks (15-minute prices)
    news_id      TEXT,
    type         TEXT,
    bucket       TEXT,
    status       TEXT NOT NULL DEFAULT 'open' CHECK (status IN ('open', 'closed')),
    exit_at      TIMESTAMPTZ,
    exit_price   DOUBLE PRECISION,
    exit_reason  TEXT,                    -- stop | target | time | fade
    ret          DOUBLE PRECISION,        -- after intraday costs
    open_ret     DOUBLE PRECISION,        -- the same day bought at the open and sold at the exit time, after costs (the comparison)
    approx       BOOLEAN NOT NULL DEFAULT FALSE,   -- scored from the daily bar, not minute data
    UNIQUE (market, day, symbol, rule)
);
CREATE INDEX IF NOT EXISTS news_intraday_paper_day ON news_intraday_paper (market, day DESC);

-- A stock's range break / fading state as last seen, so each is told once per day.
CREATE TABLE IF NOT EXISTS news_intraday_state (
    market  TEXT NOT NULL,
    day     DATE NOT NULL,
    symbol  TEXT NOT NULL,
    state   TEXT NOT NULL,                -- watching | range_break | fading
    seen_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    PRIMARY KEY (market, day, symbol, state)
);
