-- ML brain Step 3: the news reader. A local model (Ollama) labels each headline / filing item with a type and a
-- sentiment; the owner spot-checks ~100 of them; features over the last 1-5 sessions are stored sparsely.
CREATE TABLE IF NOT EXISTS news_labels (
    news_id         TEXT NOT NULL,            -- news_items.id
    model           TEXT NOT NULL,
    prompt_version  INT  NOT NULL,
    type            TEXT NOT NULL,            -- results, order_win, guidance, mna, management_change, pledge, fund_raise,
                                              -- dividend_buyback, legal_regulatory, credit_rating, routine
    sentiment       SMALLINT NOT NULL,        -- -2 .. +2 for the stock's price
    confidence      REAL,
    seconds         REAL,
    labelled_at     TIMESTAMPTZ NOT NULL DEFAULT now(),
    sample          BOOLEAN NOT NULL DEFAULT FALSE,   -- part of a bake-off sample (the spot-check page serves these first)
    PRIMARY KEY (news_id, model)
);
CREATE INDEX IF NOT EXISTS news_labels_model_idx ON news_labels (model, labelled_at DESC);

-- The owner's spot-check: was this label right?
CREATE TABLE IF NOT EXISTS news_label_checks (
    news_id       TEXT NOT NULL,
    model         TEXT NOT NULL,
    verdict       TEXT NOT NULL CHECK (verdict IN ('right', 'wrong')),
    correct_type  TEXT,
    checked_at    TIMESTAMPTZ NOT NULL DEFAULT now(),
    PRIMARY KEY (news_id, model)
);

-- Features per stock-day from the labels of the last `window` sessions (sparse: a stock-day with no labelled news has no
-- row, which a join reads as zero). Built by `jineeei news-features`.
CREATE TABLE IF NOT EXISTS news_features_daily (
    market          TEXT NOT NULL,
    as_of           DATE NOT NULL,
    symbol          TEXT NOT NULL,
    model           TEXT NOT NULL,
    llm_n5          REAL, llm_sent_mean5 REAL, llm_sent_min5 REAL, llm_sent_max5 REAL,
    llm_pos5        REAL, llm_neg5 REAL,
    llm_results5    REAL, llm_order5 REAL, llm_guidance5 REAL, llm_dilution5 REAL, llm_legal5 REAL,
    llm_rating5     REAL, llm_mgmt5 REAL, llm_mna5 REAL,
    llm_sent_day    REAL,             -- today's mean sentiment
    llm_react       REAL,             -- that day's return minus the market's median return
    llm_mkt_sent    REAL,             -- the day's mean sentiment over every labelled item in the market
    PRIMARY KEY (market, as_of, symbol, model)
);
CREATE INDEX IF NOT EXISTS news_features_daily_day ON news_features_daily (market, as_of);
