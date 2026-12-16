-- Stock Evaluator: a fixed checklist of risks and supports for each recommended stock, with a 0-100 mark.
-- Rows are never changed: a re-evaluation is a new row, so the card can say "amber on entry, red now".
CREATE TABLE IF NOT EXISTS evaluations (
    id                 BIGSERIAL PRIMARY KEY,
    market             TEXT NOT NULL CHECK (market IN ('IN', 'US')),
    as_of              DATE NOT NULL,             -- the close the evaluation was made on
    symbol             TEXT NOT NULL,
    context            TEXT NOT NULL,             -- pool | top | manual
    sources            TEXT[] NOT NULL DEFAULT '{}',
    hold_sessions      INT NOT NULL,
    verdict            TEXT NOT NULL CHECK (verdict IN ('red', 'amber', 'green')),
    mark               REAL NOT NULL,             -- 0-100
    n_red              INT NOT NULL,
    n_amber            INT NOT NULL,
    n_support          INT NOT NULL,
    n_unknown          INT NOT NULL,
    checks             JSONB NOT NULL,            -- every check: id, status, value, evidence, link
    evaluator_version  INT NOT NULL,
    created_at         TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS evaluations_symbol_idx ON evaluations (market, symbol, created_at DESC);
CREATE INDEX IF NOT EXISTS evaluations_day_idx ON evaluations (market, as_of);
