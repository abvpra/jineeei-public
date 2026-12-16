-- Data gaps build (6 Dec 2026): run markers, network events, days that cannot be rebuilt, foreign-filer annual figures.

-- One row per session whose Trades advice step ran to the end (even when it wrote no advice: a quiet day has no exit_advice row, so the rows
-- alone cannot say whether the step ran). Completeness counts these.
CREATE TABLE IF NOT EXISTS advice_runs (
    market      TEXT NOT NULL CHECK (market IN ('IN', 'US')),
    as_of       DATE NOT NULL,                    -- the session the advice was written for
    ran_at      TIMESTAMPTZ NOT NULL DEFAULT now(),
    created     INT NOT NULL DEFAULT 0,           -- advice rows written by this run
    source      TEXT NOT NULL DEFAULT 'run',      -- run (written by the step) | job_log (rebuilt from an ok `trades` step of the run log)
    note        TEXT,
    PRIMARY KEY (market, as_of)
);

-- Network trouble seen by the collectors' shared retry policy (src/jineeei/netpolicy.py): a row per host and kind, at most one every few minutes
-- while it fails, plus a "recovered" row when the host answers again. The Data page's network line reads this.
CREATE TABLE IF NOT EXISTS network_events (
    id        BIGSERIAL PRIMARY KEY,
    at        TIMESTAMPTZ NOT NULL DEFAULT now(),
    host      TEXT NOT NULL,
    kind      TEXT NOT NULL CHECK (kind IN ('dns', 'connect', 'recovered')),
    tries     INT,
    message   TEXT,
    job       TEXT
);
CREATE INDEX IF NOT EXISTS network_events_at_idx ON network_events (at DESC);

-- Sessions of a completeness item that can no longer be rebuilt point in time (the data they need is gone, or was never kept). They show as
-- "lost" on the Data page: no Fill button, not "missing".
CREATE TABLE IF NOT EXISTS data_lost (
    market     TEXT NOT NULL CHECK (market IN ('IN', 'US')),
    item       TEXT NOT NULL,                     -- completeness item key (marks, pool, evaluator, rally, observe, ...)
    day        DATE NOT NULL,
    reason     TEXT NOT NULL,
    marked_at  TIMESTAMPTZ NOT NULL DEFAULT now(),
    PRIMARY KEY (market, item, day)
);

-- SEC filer kind per US stock (domestic 10-K/10-Q filer, or a foreign private issuer on 20-F / 40-F / 6-K) and the annual figures read for
-- foreign filers (their quarters are mostly not in XBRL).
CREATE TABLE IF NOT EXISTS sec_filers (
    symbol      TEXT PRIMARY KEY,
    cik         BIGINT,
    kind        TEXT NOT NULL CHECK (kind IN ('domestic', 'foreign', 'unknown')),
    forms       TEXT[] NOT NULL DEFAULT '{}',
    interim     BOOLEAN NOT NULL DEFAULT FALSE,   -- interim (quarter-length) figures were found
    checked_on  DATE NOT NULL,
    note        TEXT
);

CREATE TABLE IF NOT EXISTS annual_results (
    market        TEXT NOT NULL,
    symbol        TEXT NOT NULL,
    period_end    DATE NOT NULL,
    period_start  DATE,
    revenue       NUMERIC(22,2),
    net_profit    NUMERIC(22,2),
    eps           NUMERIC(14,4),
    currency      TEXT,
    form          TEXT,
    available_on  DATE,
    source        TEXT NOT NULL,
    ingested_at   TIMESTAMPTZ NOT NULL DEFAULT now(),
    PRIMARY KEY (market, symbol, period_end)
);
