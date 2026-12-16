-- Groww live data plan switched on (3 Dec 2026). Read-only: nothing here relates to orders.

-- Where a 1-minute bar came from: Groww's historical candles ('candles', the reference) or the WebSocket feed's ticks
-- aggregated into minutes during the session ('ticks'; replaced by the candles when `groww-bars` fetches them).
ALTER TABLE bars_1m ADD COLUMN IF NOT EXISTS source TEXT NOT NULL DEFAULT 'candles';

-- Stock-days whose minute bars are kept past the retention window (the catalyst day-1 history and its control stocks),
-- and the backfill's progress per stock-day (`jineeei news-minute-sync`).
CREATE TABLE IF NOT EXISTS bars_1m_keep (
    market    TEXT NOT NULL,
    symbol    TEXT NOT NULL,
    day       DATE NOT NULL,                             -- IST session date
    reason    TEXT NOT NULL CHECK (reason IN ('catalyst', 'control')),
    status    TEXT NOT NULL DEFAULT 'pending' CHECK (status IN ('pending', 'ok', 'partial', 'empty', 'error')),
    bars      INT NOT NULL DEFAULT 0,
    tries     INT NOT NULL DEFAULT 0,
    tried_at  TIMESTAMPTZ,
    note      TEXT,
    PRIMARY KEY (market, symbol, day)
);
CREATE INDEX IF NOT EXISTS bars_1m_keep_status ON bars_1m_keep (status);

-- Groww API calls per minute and type, written by every process (CLI, timers, dashboard), for the Data page's
-- "API usage vs the rate limits". Counts only: no paths, parameters, tokens or answers.
CREATE TABLE IF NOT EXISTS groww_api_usage (
    minute     TIMESTAMPTZ NOT NULL,
    kind       TEXT NOT NULL,                            -- auth | live_data | non_trading | historical
    calls      INT NOT NULL DEFAULT 0,
    errors     INT NOT NULL DEFAULT 0,                   -- HTTP >= 400 or no answer
    throttled  INT NOT NULL DEFAULT 0,                   -- HTTP 429
    PRIMARY KEY (minute, kind)
);
