-- "Jineeei trades" AI manager, TASK 2 (security layer + runner). Paper only. Portfolio accounting, fills and P&L are TASK 3.

-- Kill switch and other flags: ('stopped', 'true'|'false', ...). Anything the owner flips is logged in manager_flag_log.
CREATE TABLE IF NOT EXISTS manager_flags (
    key         TEXT PRIMARY KEY,
    value       TEXT NOT NULL,
    updated_at  TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_by  TEXT
);
CREATE TABLE IF NOT EXISTS manager_flag_log (
    id          BIGSERIAL PRIMARY KEY,
    key         TEXT NOT NULL,
    value       TEXT NOT NULL,
    at          TIMESTAMPTZ NOT NULL DEFAULT now(),
    by          TEXT,
    note        TEXT
);

-- One row per run: issued -> running -> done | blocked | failed | usage_limit | killed.
CREATE TABLE IF NOT EXISTS manager_runs (
    id              BIGSERIAL PRIMARY KEY,
    market          TEXT NOT NULL CHECK (market IN ('IN', 'US')),
    trigger         TEXT NOT NULL DEFAULT 'cli',
    status          TEXT NOT NULL DEFAULT 'issued'
                    CHECK (status IN ('issued', 'running', 'done', 'blocked', 'failed', 'usage_limit', 'killed')),
    note            TEXT,                               -- why it was blocked ("no trades: data incomplete"), or the error
    started_at      TIMESTAMPTZ NOT NULL DEFAULT now(),
    finished_at     TIMESTAMPTZ,
    nonce           TEXT,                               -- the run token's nonce (the token itself is never stored)
    expires_at      TIMESTAMPTZ,
    orders_used_at  TIMESTAMPTZ,                        -- set once, atomically, by the first POST /orders: a second use is a 409
    model           TEXT,
    transcript      TEXT NOT NULL DEFAULT '',           -- the stream-json lines the runner uploaded, in order
    transcript_hash TEXT,
    state           JSONB NOT NULL DEFAULT '{}'::jsonb, -- parsed so far: search queries, result URLs, denied tool attempts, usage, turns
    turns           INT,
    tokens_in       BIGINT,
    tokens_out      BIGINT,
    tokens_cache    BIGINT,
    cost_usd        NUMERIC(10, 4),                     -- API-equivalent cost reported by Claude Code (the Pro login is not billed per token)
    duration_s      NUMERIC(10, 1),
    web_queries     JSONB,
    denied          JSONB,
    summary         JSONB
);
CREATE INDEX IF NOT EXISTS manager_runs_market_idx ON manager_runs (market, started_at DESC);

-- What the model was shown in a run (get_brief / get_stock): the numbers its reasons are checked against, and an audit trail.
CREATE TABLE IF NOT EXISTS manager_served (
    id          BIGSERIAL PRIMARY KEY,
    run_id      BIGINT NOT NULL REFERENCES manager_runs(id) ON DELETE CASCADE,
    kind        TEXT NOT NULL CHECK (kind IN ('brief', 'stock')),
    key         TEXT NOT NULL,                          -- market, or the symbol
    body        JSONB NOT NULL,
    created_at  TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS manager_served_run_idx ON manager_served (run_id);

-- Every order the manager proposed, accepted or rejected, and why. Prices are never in here: TASK 3 fills from stored prices.
CREATE TABLE IF NOT EXISTS manager_orders (
    id          BIGSERIAL PRIMARY KEY,
    run_id      BIGINT NOT NULL REFERENCES manager_runs(id) ON DELETE CASCADE,
    market      TEXT NOT NULL CHECK (market IN ('IN', 'US')),
    seq         INT NOT NULL,                           -- position in the submitted batch
    symbol      TEXT,
    side        TEXT,
    status      TEXT NOT NULL CHECK (status IN ('accepted', 'rejected')),
    why         TEXT NOT NULL,                          -- "ok" or every reason it was refused, "; " separated
    codes       TEXT[] NOT NULL DEFAULT '{}',
    order_json  JSONB NOT NULL,                         -- the order as submitted (rejected ones too)
    money       NUMERIC(14, 2),
    created_at  TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS manager_orders_market_idx ON manager_orders (market, created_at DESC);
CREATE INDEX IF NOT EXISTS manager_orders_run_idx ON manager_orders (run_id);
