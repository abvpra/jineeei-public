-- "Jineeei trades" AI manager: accounts you can fund and run. PAPER ONLY, fake money, no broker anywhere.
-- One account per market for now (UNIQUE (market, kind) stays; several accounts later). The existing manager account becomes "the account".
-- `mode` can only be 'paper' (a CHECK): a real-money mode is not built and is shown locked.
-- The simulated test (Replay run) lives in its own account of kind 'test': its orders, fills, ledger rows and plans are tagged simulated = TRUE (a trigger
-- copies the flag from the account), and it is not in the nightly settle, the baselines, the verdicts or the Telegram NAV lines.

ALTER TABLE manager_accounts DROP CONSTRAINT IF EXISTS manager_accounts_kind_check;
ALTER TABLE manager_accounts ADD CONSTRAINT manager_accounts_kind_check CHECK (kind IN ('manager', 'shadow', 'control', 'test'));
ALTER TABLE manager_accounts
    ADD COLUMN IF NOT EXISTS name       TEXT,
    ADD COLUMN IF NOT EXISTS model      TEXT NOT NULL DEFAULT 'opus' CHECK (model IN ('opus', 'sonnet')),
    ADD COLUMN IF NOT EXISTS schedule   TEXT NOT NULL DEFAULT 'daily' CHECK (schedule IN ('daily', 'manual')),
    ADD COLUMN IF NOT EXISTS guardrails JSONB NOT NULL DEFAULT '{}'::jsonb,   -- overrides of [guardrails] in manager.toml, within the caps in [account_caps]
    ADD COLUMN IF NOT EXISTS mode       TEXT NOT NULL DEFAULT 'paper' CHECK (mode = 'paper'),
    ADD COLUMN IF NOT EXISTS status     TEXT NOT NULL DEFAULT 'active' CHECK (status IN ('active', 'paused', 'archived')),
    ADD COLUMN IF NOT EXISTS simulated  BOOLEAN NOT NULL DEFAULT FALSE;

ALTER TABLE manager_ledger DROP CONSTRAINT IF EXISTS manager_ledger_kind_check;
ALTER TABLE manager_ledger ADD CONSTRAINT manager_ledger_kind_check
    CHECK (kind IN ('initial_credit', 'buy', 'sell', 'fee', 'dividend', 'split_adjust', 'correction', 'deposit', 'withdrawal'));

ALTER TABLE manager_ledger        ADD COLUMN IF NOT EXISTS simulated BOOLEAN NOT NULL DEFAULT FALSE;
ALTER TABLE manager_fills         ADD COLUMN IF NOT EXISTS simulated BOOLEAN NOT NULL DEFAULT FALSE;
ALTER TABLE manager_exec_orders   ADD COLUMN IF NOT EXISTS simulated BOOLEAN NOT NULL DEFAULT FALSE;
ALTER TABLE manager_plans         ADD COLUMN IF NOT EXISTS simulated BOOLEAN NOT NULL DEFAULT FALSE;
ALTER TABLE manager_equity_daily  ADD COLUMN IF NOT EXISTS simulated BOOLEAN NOT NULL DEFAULT FALSE;
ALTER TABLE manager_runs          ADD COLUMN IF NOT EXISTS simulated BOOLEAN NOT NULL DEFAULT FALSE;
ALTER TABLE manager_orders        ADD COLUMN IF NOT EXISTS simulated BOOLEAN NOT NULL DEFAULT FALSE;
ALTER TABLE manager_runs          ADD COLUMN IF NOT EXISTS run_mode TEXT NOT NULL DEFAULT 'normal' CHECK (run_mode IN ('normal', 'replay'));

CREATE OR REPLACE FUNCTION manager_tag_from_account() RETURNS trigger AS $$
BEGIN
    NEW.simulated := COALESCE((SELECT simulated FROM manager_accounts WHERE id = NEW.account_id), FALSE);
    RETURN NEW;
END $$ LANGUAGE plpgsql;
CREATE OR REPLACE FUNCTION manager_tag_from_run() RETURNS trigger AS $$
BEGIN
    NEW.simulated := COALESCE((SELECT simulated FROM manager_runs WHERE id = NEW.run_id), FALSE);
    RETURN NEW;
END $$ LANGUAGE plpgsql;
DROP TRIGGER IF EXISTS manager_tag_ledger ON manager_ledger;
CREATE TRIGGER manager_tag_ledger BEFORE INSERT ON manager_ledger FOR EACH ROW EXECUTE FUNCTION manager_tag_from_account();
DROP TRIGGER IF EXISTS manager_tag_fills ON manager_fills;
CREATE TRIGGER manager_tag_fills BEFORE INSERT ON manager_fills FOR EACH ROW EXECUTE FUNCTION manager_tag_from_account();
DROP TRIGGER IF EXISTS manager_tag_exec ON manager_exec_orders;
CREATE TRIGGER manager_tag_exec BEFORE INSERT ON manager_exec_orders FOR EACH ROW EXECUTE FUNCTION manager_tag_from_account();
DROP TRIGGER IF EXISTS manager_tag_plans ON manager_plans;
CREATE TRIGGER manager_tag_plans BEFORE INSERT ON manager_plans FOR EACH ROW EXECUTE FUNCTION manager_tag_from_account();
DROP TRIGGER IF EXISTS manager_tag_equity ON manager_equity_daily;
CREATE TRIGGER manager_tag_equity BEFORE INSERT ON manager_equity_daily FOR EACH ROW EXECUTE FUNCTION manager_tag_from_account();
DROP TRIGGER IF EXISTS manager_tag_orders ON manager_orders;
CREATE TRIGGER manager_tag_orders BEFORE INSERT ON manager_orders FOR EACH ROW EXECUTE FUNCTION manager_tag_from_run();

-- Everything the owner does to an account (create, edit, deposit, withdraw, pause, resume, archive, run now, clear simulated test): who, when, what.
CREATE TABLE IF NOT EXISTS manager_audit (
    id          BIGSERIAL PRIMARY KEY,
    at          TIMESTAMPTZ NOT NULL DEFAULT now(),
    market      TEXT NOT NULL,
    account_id  INT,                      -- no foreign key: the audit outlives a deleted (simulated) account
    action      TEXT NOT NULL,
    by          TEXT NOT NULL DEFAULT 'owner',
    detail      JSONB NOT NULL DEFAULT '{}'::jsonb
);
CREATE INDEX IF NOT EXISTS manager_audit_market_idx ON manager_audit (market, id DESC);

-- "Run now": the web server only writes a request; a root-side timer starts the sandboxed manual run (deploy/systemd/jineeei-manager-requests.*).
CREATE TABLE IF NOT EXISTS manager_run_requests (
    id          BIGSERIAL PRIMARY KEY,
    market      TEXT NOT NULL CHECK (market IN ('IN', 'US')),
    mode        TEXT NOT NULL DEFAULT 'normal' CHECK (mode IN ('normal', 'replay')),
    status      TEXT NOT NULL DEFAULT 'pending' CHECK (status IN ('pending', 'claimed', 'done', 'cancelled')),
    requested_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    claimed_at  TIMESTAMPTZ,
    run_id      BIGINT
);
CREATE INDEX IF NOT EXISTS manager_run_requests_idx ON manager_run_requests (market, status, id);
