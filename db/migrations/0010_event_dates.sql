-- Dates the market waits for, by company: results releases and dividend ex-dates. India's come
-- from quarterly_results / corporate_actions / board-meeting notices; this table holds the
-- others (US: SEC 8-K earnings releases, Alpha Vantage's earnings calendar, Alpaca dividends).
-- Used by the Marks "Day before an event" part.
CREATE TABLE IF NOT EXISTS event_dates (
    market      TEXT NOT NULL,
    symbol      TEXT NOT NULL,
    event_date  DATE NOT NULL,
    kind        TEXT NOT NULL,                  -- results | dividend
    source      TEXT NOT NULL,                  -- sec_8k | alphavantage_calendar | alpaca
    ingested_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    PRIMARY KEY (market, symbol, event_date, kind)
);
CREATE INDEX IF NOT EXISTS event_dates_date_idx ON event_dates (market, event_date);
