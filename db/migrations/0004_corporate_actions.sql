-- Corporate actions (bonus, split, consolidation, dividends...). `factor` is the multiplier
-- applied to prices BEFORE ex_date to make them comparable with prices from ex_date onwards:
-- 0.5 for a 1:1 bonus or a 2-for-1 split, 10 for a 1-for-10 consolidation. NULL = no price
-- adjustment (dividends, rights and anything not parsed).
CREATE TABLE IF NOT EXISTS corporate_actions (
    market      TEXT NOT NULL,
    symbol      TEXT NOT NULL,
    ex_date     DATE NOT NULL,
    kind        TEXT NOT NULL,
    factor      NUMERIC(16,8),
    subject     TEXT NOT NULL,
    source      TEXT NOT NULL,
    ingested_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    PRIMARY KEY (market, symbol, ex_date, kind, subject)
);
CREATE INDEX IF NOT EXISTS corporate_actions_ex_idx ON corporate_actions (market, ex_date);
