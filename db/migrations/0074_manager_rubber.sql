-- Rubber sizing, switching and the limit-vs-open scorecard (12 Dec 2026). Paper only.
-- pair_id: a switch's two exec orders (the sell of the held stock and the buy it funds) share it (= the sell's id); the engine fills the sell first and cancels the buy if the sell does not fill.
ALTER TABLE manager_exec_orders ADD COLUMN IF NOT EXISTS pair_id BIGINT;
CREATE INDEX IF NOT EXISTS manager_exec_orders_pair_idx ON manager_exec_orders (pair_id) WHERE pair_id IS NOT NULL;

-- One row per accepted switch; scored 20 sessions after the sell filled: did the bought stock beat the sold one, after fees?
CREATE TABLE IF NOT EXISTS manager_switches (
    id            BIGSERIAL PRIMARY KEY,
    account_id    INT NOT NULL REFERENCES manager_accounts(id) ON DELETE CASCADE,
    pair_id       BIGINT NOT NULL UNIQUE,
    sell_order    BIGINT,
    buy_order     BIGINT,
    sold          TEXT NOT NULL,
    bought        TEXT NOT NULL,
    day           DATE NOT NULL,                 -- the local day the switch was accepted
    edge_pct      NUMERIC(8, 3),                 -- the edge the model claimed
    filled_on     DATE,
    sell_px       NUMERIC(18, 4),
    buy_px        NUMERIC(18, 4),
    scored_on     DATE,
    sold_ret_pct  NUMERIC(10, 3),                -- the sold stock, sell price to the scoring close
    bought_ret_pct NUMERIC(10, 3),               -- the bought stock, buy price to the scoring close
    fee_pct       NUMERIC(8, 3),                 -- round-trip fees, percent of the money
    gap_pct       NUMERIC(10, 3),                -- bought - sold - fees
    created_at    TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS manager_switches_acct_idx ON manager_switches (account_id, day);

-- A limit buy against buying at the open of its first session, over the same plan (target, stop, max hold), after fees.
CREATE TABLE IF NOT EXISTS manager_limit_scorecard (
    id            BIGSERIAL PRIMARY KEY,
    account_id    INT NOT NULL REFERENCES manager_accounts(id) ON DELETE CASCADE,
    order_id      BIGINT NOT NULL UNIQUE,        -- the manager_exec_orders row
    symbol        TEXT NOT NULL,
    limit_px      NUMERIC(18, 4),
    open_px       NUMERIC(18, 4),                -- the open the limit skipped (first session)
    first_session DATE NOT NULL,
    filled        BOOLEAN NOT NULL,
    limit_result_pct NUMERIC(10, 3),             -- NULL when unfilled
    open_result_pct  NUMERIC(10, 3),
    open_ended    BOOLEAN NOT NULL DEFAULT FALSE,  -- the open-buy had not exited yet: marked at the last close
    scored_on     DATE NOT NULL,
    created_at    TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS manager_limit_scorecard_acct_idx ON manager_limit_scorecard (account_id, scored_on);
