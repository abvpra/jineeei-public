-- Paper picks: a forward log of the lead rules' picks, the owner's own subset of them, and a
-- random control, each tracked to a real exit. Written once per signal day (the week's last
-- session); never edited afterwards except by the outcome tracker and the owner's selection,
-- which locks when the entry session opens.

CREATE TABLE IF NOT EXISTS paper_batches (
    market        TEXT NOT NULL,
    signal_date   DATE NOT NULL,             -- picks use data up to this day's close
    entry_date    DATE NOT NULL,             -- next session: bought at its open
    lock_at       TIMESTAMPTZ NOT NULL,      -- owner's selection closes when the entry session opens
    target        NUMERIC(6,4) NOT NULL,     -- take profit, e.g. 0.10
    stop          NUMERIC(6,4) NOT NULL,     -- stop loss, e.g. 0.05 (0 = none)
    horizon       INT NOT NULL,              -- sessions held at most, counting the entry session
    cost          NUMERIC(6,4) NOT NULL,     -- round trip
    rules         TEXT[] NOT NULL,
    created_at    TIMESTAMPTZ NOT NULL DEFAULT now(),
    universe_n    INT,                       -- every liquid stock bought the same way (filled once closed)
    universe_avg  NUMERIC(10,6),
    universe_win  NUMERIC(6,4),
    PRIMARY KEY (market, signal_date)
);

CREATE TABLE IF NOT EXISTS paper_picks (
    id              BIGSERIAL PRIMARY KEY,
    market          TEXT NOT NULL,
    signal_date     DATE NOT NULL,
    symbol          TEXT NOT NULL,
    kind            TEXT NOT NULL CHECK (kind IN ('algo', 'control')),
    rules           TEXT[] NOT NULL DEFAULT '{}',   -- which rules picked it (algo)
    reasons         JSONB NOT NULL DEFAULT '{}',    -- the numbers behind the pick, at signal time
    signal_close    NUMERIC(14,4),
    owner_pick      BOOLEAN NOT NULL DEFAULT FALSE,
    owner_note      TEXT,
    owner_picked_at TIMESTAMPTZ,
    status          TEXT NOT NULL DEFAULT 'pending', -- pending | open | closed | no_entry
    entry_date      DATE,
    entry_price     NUMERIC(14,4),                   -- raw open of the entry session
    exit_date       DATE,
    exit_price      NUMERIC(14,4),                   -- raw close at exit
    exit_reason     TEXT,                            -- target | stop | time
    ret_net         NUMERIC(10,6),                   -- closed: after costs; open: mark to market
    days_held       INT,
    max_up          NUMERIC(10,6),
    max_down        NUMERIC(10,6),
    updated_at      TIMESTAMPTZ,
    UNIQUE (market, signal_date, symbol, kind),
    FOREIGN KEY (market, signal_date) REFERENCES paper_batches (market, signal_date) ON DELETE CASCADE
);
CREATE INDEX IF NOT EXISTS paper_picks_status_idx ON paper_picks (market, status);
