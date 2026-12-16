-- "Jineeei trades" AI manager, TASK 3: the money side. PAPER ONLY, fake money, no broker anywhere.
-- One accounting for every account: the manager's own and its three baselines that trade through the same engine (a rules-only shadow and a
-- random control). Everything is derived from the fills and the ledger by one function (manager/accounting.account); manager_lots and
-- manager_equity_daily are written from that same replay, so they cannot disagree with it.

CREATE TABLE IF NOT EXISTS manager_accounts (
    id            SERIAL PRIMARY KEY,
    market        TEXT NOT NULL CHECK (market IN ('IN', 'US')),
    kind          TEXT NOT NULL DEFAULT 'manager' CHECK (kind IN ('manager', 'shadow', 'control')),
    currency      TEXT NOT NULL,
    start_capital NUMERIC(16, 2) NOT NULL,
    started_on    DATE NOT NULL,                 -- the day the initial credit was made (the baselines start on the same day)
    processed_to  DATE,                          -- the last session the engine has settled for this account
    warnings      JSONB NOT NULL DEFAULT '[]'::jsonb,  -- data the engine could not use (a dividend with no stored amount, a missing bar ...)
    created_at    TIMESTAMPTZ NOT NULL DEFAULT now(),
    UNIQUE (market, kind)
);

-- Every money movement. amount is signed (cash in +, cash out -); balance is the cash after this row. Rows are never edited: a mistake is
-- a `correction` row. split_adjust moves no money (amount 0, meta = the factor): it changes units and cost per unit only.
CREATE TABLE IF NOT EXISTS manager_ledger (
    id            BIGSERIAL PRIMARY KEY,
    account_id    INT NOT NULL REFERENCES manager_accounts(id) ON DELETE CASCADE,
    trade_date    DATE NOT NULL,
    kind          TEXT NOT NULL CHECK (kind IN ('initial_credit', 'buy', 'sell', 'fee', 'dividend', 'split_adjust', 'correction')),
    symbol        TEXT,
    amount        NUMERIC(18, 4) NOT NULL,
    balance       NUMERIC(18, 4) NOT NULL,
    fill_id       BIGINT,
    order_id      BIGINT,
    meta          JSONB NOT NULL DEFAULT '{}'::jsonb,
    note          TEXT,
    created_at    TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS manager_ledger_acct_idx ON manager_ledger (account_id, trade_date, id);
-- one initial credit per account, ever
CREATE UNIQUE INDEX IF NOT EXISTS manager_ledger_one_credit ON manager_ledger (account_id) WHERE kind = 'initial_credit';
-- one dividend / split row per stock per ex-date, so a re-run of the engine never pays twice
CREATE UNIQUE INDEX IF NOT EXISTS manager_ledger_one_corp ON manager_ledger (account_id, symbol, trade_date, kind) WHERE kind IN ('dividend', 'split_adjust');

-- The orders the engine executes: the manager's accepted buys / sells, the exits the plans generate, and the baselines' own orders.
-- state: accepted -> pending -> filled | expired | cancelled | rejected_at_fill (state_reason says why).
CREATE TABLE IF NOT EXISTS manager_exec_orders (
    id            BIGSERIAL PRIMARY KEY,
    account_id    INT NOT NULL REFERENCES manager_accounts(id) ON DELETE CASCADE,
    origin        TEXT NOT NULL CHECK (origin IN ('manager', 'exit', 'shadow', 'control')),
    source_order  BIGINT REFERENCES manager_orders(id) ON DELETE SET NULL,   -- the model's accepted order, when there is one
    copy_of       BIGINT,                                                    -- control: the manager exec order whose plan and day it copies
    run_id        BIGINT REFERENCES manager_runs(id) ON DELETE SET NULL,
    symbol        TEXT NOT NULL,
    side          TEXT NOT NULL CHECK (side IN ('buy', 'sell')),
    entry_type    TEXT NOT NULL DEFAULT 'open' CHECK (entry_type IN ('open', 'limit')),
    limit_pct     NUMERIC(8, 3),                                             -- limit: percent below (buy) / above (sell) the reference close
    ref_px        NUMERIC(18, 4),                                            -- the server's last close when it was accepted (never the model's)
    limit_px      NUMERIC(18, 4),
    valid_days    INT NOT NULL DEFAULT 1,
    money         NUMERIC(18, 4),                                            -- buy: the most to spend (fees included); sell: the value to sell (partial)
    sell_all      BOOLEAN NOT NULL DEFAULT FALSE,                            -- sell: everything held
    plan          JSONB NOT NULL DEFAULT '{}'::jsonb,                        -- buy: target, stop | thesis, max_hold_days, add_plan
    state         TEXT NOT NULL DEFAULT 'accepted' CHECK (state IN ('accepted', 'pending', 'filled', 'expired', 'cancelled', 'rejected_at_fill')),
    state_reason  TEXT,
    exit_reason   TEXT,                                                      -- origin 'exit': target | stop | max_hold | gap_target | gap_stop | ...
    accepted_at   TIMESTAMPTZ NOT NULL DEFAULT now(),
    eligible_from DATE NOT NULL,                                             -- the first session whose open is after acceptance
    expires_on    DATE,
    resolved_on   DATE,                                                      -- the session it was filled, expired or rejected on (NULL while it is open)
    reason        TEXT,
    created_at    TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS manager_exec_orders_acct_idx ON manager_exec_orders (account_id, state, id);
CREATE INDEX IF NOT EXISTS manager_exec_orders_src_idx ON manager_exec_orders (source_order);

CREATE TABLE IF NOT EXISTS manager_fills (
    id            BIGSERIAL PRIMARY KEY,
    account_id    INT NOT NULL REFERENCES manager_accounts(id) ON DELETE CASCADE,
    order_id      BIGINT NOT NULL REFERENCES manager_exec_orders(id) ON DELETE CASCADE,
    trade_date    DATE NOT NULL,
    symbol        TEXT NOT NULL,
    side          TEXT NOT NULL CHECK (side IN ('buy', 'sell')),
    units         NUMERIC(18, 4) NOT NULL,
    price         NUMERIC(18, 4) NOT NULL,
    gross         NUMERIC(18, 4) NOT NULL,                                   -- units x price
    fees          NUMERIC(18, 4) NOT NULL DEFAULT 0,
    fee_detail    JSONB NOT NULL DEFAULT '{}'::jsonb,
    realised      NUMERIC(18, 4),                                            -- sell: proceeds - fees - FIFO cost of the lots it consumed
    source        TEXT NOT NULL DEFAULT 'bar',                               -- bar (stored daily bar) | live (the live feed)
    created_at    TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS manager_fills_acct_idx ON manager_fills (account_id, trade_date, id);

-- FIFO lots, open and closed: written from the replay of the fills and corporate actions (units and cost are after splits; cost includes the buy fee).
CREATE TABLE IF NOT EXISTS manager_lots (
    id            BIGSERIAL PRIMARY KEY,
    account_id    INT NOT NULL REFERENCES manager_accounts(id) ON DELETE CASCADE,
    fill_id       BIGINT NOT NULL,
    symbol        TEXT NOT NULL,
    opened_on     DATE NOT NULL,
    units_orig    NUMERIC(18, 4) NOT NULL,
    units_left    NUMERIC(18, 4) NOT NULL,
    cost_left     NUMERIC(18, 4) NOT NULL,                                   -- cost of the units still held, buy fee included
    fees_paid     NUMERIC(18, 4) NOT NULL DEFAULT 0,
    closed_on     DATE,
    UNIQUE (account_id, fill_id)
);

-- The plan set when a buy is accepted; its levels are fixed from the fill price. One live plan per stock per account.
CREATE TABLE IF NOT EXISTS manager_plans (
    id            BIGSERIAL PRIMARY KEY,
    account_id    INT NOT NULL REFERENCES manager_accounts(id) ON DELETE CASCADE,
    symbol        TEXT NOT NULL,
    order_id      BIGINT REFERENCES manager_exec_orders(id) ON DELETE SET NULL,
    state         TEXT NOT NULL DEFAULT 'pending' CHECK (state IN ('pending', 'open', 'closed', 'void')),
    target_pct    NUMERIC(8, 3),
    stop_pct      NUMERIC(8, 3),
    thesis        TEXT,                                                      -- a thesis plan has no price stop
    max_hold_days INT,
    add_plan      BOOLEAN NOT NULL DEFAULT FALSE,
    entry_px      NUMERIC(18, 4),
    target_px     NUMERIC(18, 4),
    stop_px       NUMERIC(18, 4),
    opened_on     DATE,
    closed_on     DATE,
    exit_reason   TEXT,
    reason        TEXT,
    sources       JSONB NOT NULL DEFAULT '[]'::jsonb,
    run_id        BIGINT REFERENCES manager_runs(id) ON DELETE SET NULL,
    created_at    TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS manager_plans_acct_idx ON manager_plans (account_id, state, symbol);

-- Every accepted revision of a plan (target / stop / max_hold), with its reason. A rejected one is in manager_orders with its reason code.
CREATE TABLE IF NOT EXISTS manager_plan_revisions (
    id            BIGSERIAL PRIMARY KEY,
    plan_id       BIGINT NOT NULL REFERENCES manager_plans(id) ON DELETE CASCADE,
    account_id    INT NOT NULL REFERENCES manager_accounts(id) ON DELETE CASCADE,
    run_id        BIGINT REFERENCES manager_runs(id) ON DELETE SET NULL,
    trade_date    DATE NOT NULL,
    old           JSONB NOT NULL,
    new           JSONB NOT NULL,
    reason        TEXT NOT NULL,
    created_at    TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS manager_equity_daily (
    account_id    INT NOT NULL REFERENCES manager_accounts(id) ON DELETE CASCADE,
    trade_date    DATE NOT NULL,
    cash          NUMERIC(18, 4) NOT NULL,
    invested      NUMERIC(18, 4) NOT NULL,                                   -- the cost of what is held
    market_value  NUMERIC(18, 4) NOT NULL,
    realised      NUMERIC(18, 4) NOT NULL,                                   -- cumulative, after fees
    unrealised    NUMERIC(18, 4) NOT NULL,
    nav           NUMERIC(18, 4) NOT NULL,
    exposure_pct  NUMERIC(8, 3),
    PRIMARY KEY (account_id, trade_date)
);

-- The Sunday review's final text (at most 1,500 characters), labelled model-written wherever it is shown.
CREATE TABLE IF NOT EXISTS manager_notes (
    id            BIGSERIAL PRIMARY KEY,
    market        TEXT NOT NULL CHECK (market IN ('IN', 'US')),
    run_id        BIGINT REFERENCES manager_runs(id) ON DELETE SET NULL,
    kind          TEXT NOT NULL DEFAULT 'review',
    text          TEXT NOT NULL,
    created_at    TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS manager_notes_market_idx ON manager_notes (market, created_at DESC);

-- A revision the model proposes is a manager_orders row too (side 'revise'); an accepted one is applied to the plan at once and logged above.
