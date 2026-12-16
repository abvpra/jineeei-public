-- Trades: the real-money test (spec: claude/jineeei-trades-spec.md). Separate from the paper test.
-- Point in time: buy-day lists are frozen at the lock; advice rows are never changed (what the owner
-- did with them goes in exit_advice_actions); fills are corrected only with a trade_audit row.

CREATE TABLE IF NOT EXISTS trade_accounts (
    id             SERIAL PRIMARY KEY,
    market         TEXT NOT NULL UNIQUE CHECK (market IN ('IN', 'US')),
    broker         TEXT NOT NULL,
    currency       TEXT NOT NULL,
    start_capital  NUMERIC(18,4) NOT NULL,
    slots          INT NOT NULL,
    slot_size      NUMERIC(18,4) NOT NULL,
    settings       JSONB NOT NULL DEFAULT '{}'::jsonb,   -- ranking_source, shadows, cost_model, mute, paused ...
    created_at     TIMESTAMPTZ NOT NULL DEFAULT now()
);

-- Manual cash movements. Buys, sells and their fees come from the fills, so they can't disagree.
CREATE TABLE IF NOT EXISTS cash_ledger (
    id          BIGSERIAL PRIMARY KEY,
    account_id  INT NOT NULL REFERENCES trade_accounts(id),
    entry_date  DATE NOT NULL,
    kind        TEXT NOT NULL CHECK (kind IN ('deposit', 'withdrawal', 'dividend', 'fee', 'adjustment')),
    amount      NUMERIC(18,4) NOT NULL,                  -- account currency; + into the account, - out of it
    fx_rate     NUMERIC(12,4),                           -- US: rupees per dollar at this deposit
    note        TEXT,
    deleted_at  TIMESTAMPTZ,
    created_at  TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS cash_ledger_idx ON cash_ledger (account_id, entry_date);

-- One row per buy day. `candidates` never changes once the list has locked (the code refuses; a rebuild
-- before the lock is allowed and counted).
CREATE TABLE IF NOT EXISTS buy_days (
    id                 BIGSERIAL PRIMARY KEY,
    account_id         INT NOT NULL REFERENCES trade_accounts(id),
    buy_session        DATE NOT NULL,
    signal_date        DATE NOT NULL,                    -- the close the list was made from
    source             TEXT NOT NULL,                    -- recommended | a signals_daily signal | a Movers rule
    candidates         JSONB NOT NULL,                   -- rank, symbol, eligible, excluded reason, evaluator, close, qty, stop, t1
    free_slots         INT NOT NULL,
    buys               INT NOT NULL,                     -- buys this day = min(3, free slots, eligible)
    run_info           JSONB NOT NULL DEFAULT '{}'::jsonb,   -- which processing run the list came from
    locked_at          TIMESTAMPTZ NOT NULL,             -- the buy session's open
    rebuilds           INT NOT NULL DEFAULT 0,
    chosen             JSONB NOT NULL DEFAULT '[]'::jsonb,   -- append-only: [{at, symbols, after_open}]
    created_at         TIMESTAMPTZ NOT NULL DEFAULT now(),
    UNIQUE (account_id, buy_session)
);

CREATE TABLE IF NOT EXISTS trades (
    id                 BIGSERIAL PRIMARY KEY,
    account_id         INT NOT NULL REFERENCES trade_accounts(id),
    symbol             TEXT NOT NULL,
    origin             TEXT NOT NULL CHECK (origin IN ('system', 'mine')),
    buy_day_id         BIGINT REFERENCES buy_days(id),
    opened_on          DATE NOT NULL,
    entry_avg          NUMERIC(18,6) NOT NULL,
    qty_bought         NUMERIC(18,6) NOT NULL,
    qty_open           NUMERIC(18,6) NOT NULL,
    levels             JSONB NOT NULL,                   -- stop, t1, disaster ... frozen at entry
    exit_plan_version  INT NOT NULL,
    sector             TEXT,
    status             TEXT NOT NULL DEFAULT 'open' CHECK (status IN ('open', 'closed')),
    closed_on          DATE,
    realised_pnl       NUMERIC(18,4) NOT NULL DEFAULT 0, -- after fees
    thesis             TEXT,
    notes              TEXT,
    created_at         TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS trades_acct_idx ON trades (account_id, status);

CREATE TABLE IF NOT EXISTS fills (
    id           BIGSERIAL PRIMARY KEY,
    trade_id     BIGINT NOT NULL REFERENCES trades(id),
    side         TEXT NOT NULL CHECK (side IN ('buy', 'sell')),
    filled_at    TIMESTAMPTZ NOT NULL,
    qty          NUMERIC(18,6) NOT NULL,
    price        NUMERIC(18,6) NOT NULL,
    fees         NUMERIC(18,4) NOT NULL DEFAULT 0,
    fees_detail  JSONB NOT NULL DEFAULT '{}'::jsonb,
    source       TEXT NOT NULL DEFAULT 'manual' CHECK (source IN ('manual', 'import')),
    advice_id    BIGINT,
    deleted_at   TIMESTAMPTZ,
    created_at   TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS fills_trade_idx ON fills (trade_id, filled_at);

CREATE TABLE IF NOT EXISTS holdings_existing (
    id           BIGSERIAL PRIMARY KEY,
    market       TEXT NOT NULL CHECK (market IN ('IN', 'US')),
    broker       TEXT NOT NULL,
    symbol       TEXT NOT NULL,
    qty          NUMERIC(18,6) NOT NULL,
    avg_price    NUMERIC(18,6) NOT NULL,
    buy_date     DATE,                                   -- needed for the tax advice
    added_on     DATE NOT NULL,                          -- the plan starts here, not at the average price
    ref_close    NUMERIC(18,6) NOT NULL,                 -- the close on that day
    levels       JSONB NOT NULL,
    active       BOOLEAN NOT NULL DEFAULT TRUE,
    note         TEXT,
    created_at   TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS holdings_existing_idx ON holdings_existing (market, active);

-- Never updated or deleted (a trigger below enforces it).
CREATE TABLE IF NOT EXISTS exit_advice (
    id                 BIGSERIAL PRIMARY KEY,
    trade_id           BIGINT REFERENCES trades(id),
    holding_id         BIGINT REFERENCES holdings_existing(id),
    market             TEXT NOT NULL,
    advice_date        DATE NOT NULL,                    -- the evening it was made on
    rule               TEXT NOT NULL,
    action             TEXT NOT NULL CHECK (action IN ('sell', 'hold')),
    frac               NUMERIC(8,6) NOT NULL DEFAULT 0,
    qty                NUMERIC(18,6) NOT NULL DEFAULT 0,
    headline           TEXT NOT NULL,
    reason             TEXT NOT NULL,
    levels             JSONB NOT NULL,                   -- the ladder and numbers behind it
    exit_plan_version  INT NOT NULL,
    extra              JSONB NOT NULL DEFAULT '{}'::jsonb,   -- tax hold, warnings
    created_at         TIMESTAMPTZ NOT NULL DEFAULT now(),
    CHECK ((trade_id IS NULL) <> (holding_id IS NULL))
);
CREATE INDEX IF NOT EXISTS exit_advice_trade_idx ON exit_advice (trade_id, advice_date);
CREATE INDEX IF NOT EXISTS exit_advice_holding_idx ON exit_advice (holding_id, advice_date);

-- What the owner did with each advice (append-only; the latest row is the state).
CREATE TABLE IF NOT EXISTS exit_advice_actions (
    id             BIGSERIAL PRIMARY KEY,
    advice_id      BIGINT NOT NULL REFERENCES exit_advice(id),
    state          TEXT NOT NULL CHECK (state IN ('done', 'partly', 'ignored', 'superseded', 'undone')),
    reason         TEXT,                                 -- why ignored (a short list, plus text)
    note           TEXT,
    qty_done       NUMERIC(18,6),
    fill_id        BIGINT,
    superseded_by  BIGINT,
    at             TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS exit_advice_actions_idx ON exit_advice_actions (advice_id, at);

CREATE TABLE IF NOT EXISTS trade_journal (
    id         BIGSERIAL PRIMARY KEY,
    trade_id   BIGINT NOT NULL REFERENCES trades(id),
    note       TEXT NOT NULL,
    tag        TEXT CHECK (tag IN ('plan', 'fear', 'greed', 'fomo')),
    at         TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS trade_audit (
    id          BIGSERIAL PRIMARY KEY,
    table_name  TEXT NOT NULL,
    row_id      BIGINT NOT NULL,
    field       TEXT NOT NULL,
    old         TEXT,
    new         TEXT,
    reason      TEXT,
    at          TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS trade_audit_idx ON trade_audit (table_name, row_id);

-- One Telegram alert per stock per level per day.
CREATE TABLE IF NOT EXISTS trade_alerts (
    id          BIGSERIAL PRIMARY KEY,
    market      TEXT NOT NULL,
    alert_date  DATE NOT NULL,
    symbol      TEXT NOT NULL,
    kind        TEXT NOT NULL,                           -- stop | t1 | disaster | back_over ...
    sent        BOOLEAN NOT NULL DEFAULT FALSE,
    detail      JSONB NOT NULL DEFAULT '{}'::jsonb,
    at          TIMESTAMPTZ NOT NULL DEFAULT now(),
    UNIQUE (market, alert_date, symbol, kind)
);

CREATE OR REPLACE FUNCTION trades_append_only() RETURNS trigger AS $$
BEGIN
    RAISE EXCEPTION '% is append-only', TG_TABLE_NAME;
END;
$$ LANGUAGE plpgsql;
DROP TRIGGER IF EXISTS exit_advice_append_only ON exit_advice;
CREATE TRIGGER exit_advice_append_only BEFORE UPDATE OR DELETE ON exit_advice
    FOR EACH ROW EXECUTE FUNCTION trades_append_only();
DROP TRIGGER IF EXISTS trade_audit_append_only ON trade_audit;
CREATE TRIGGER trade_audit_append_only BEFORE UPDATE OR DELETE ON trade_audit
    FOR EACH ROW EXECUTE FUNCTION trades_append_only();
DROP TRIGGER IF EXISTS exit_advice_actions_append_only ON exit_advice_actions;
CREATE TRIGGER exit_advice_actions_append_only BEFORE UPDATE OR DELETE ON exit_advice_actions
    FOR EACH ROW EXECUTE FUNCTION trades_append_only();
