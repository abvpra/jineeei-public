-- My Book (14 Nov 2026): the owner's own method as five buckets, the decision log and the owner's themes. Advice only: nothing here trades.
--  * mybook_positions   which bucket each Existing holding belongs to (owner's choice), the frozen add-ladder, the theme of a theme holding.
--  * mybook_events      the decision log: every buy / add / sell the owner records, with his reason, the system's view at that moment and the outcome after 20 / 60 sessions.
--  * mybook_themes / mybook_theme_members   the owner's conviction themes (thesis, keywords, members, yearly review date).
--  * mybook_facts       numbers the system does not collect (debt / equity, ROE, pledged promoter shares, ASM / GSM stage, gross margin, order inflow ...), typed by the owner or loaded by a collector.
--  * mybook_runs        stored screens (candidates per bucket), the history tests of buckets 1-3, the theme radar and its history test.

CREATE TABLE IF NOT EXISTS mybook_positions (
    holding_id   BIGINT PRIMARY KEY REFERENCES holdings_existing(id),
    market       TEXT NOT NULL CHECK (market IN ('IN', 'US')),
    symbol       TEXT NOT NULL,
    bucket       TEXT NOT NULL CHECK (bucket IN ('quality_sale', 'panic_leader', 'compounder', 'luck', 'theme')),
    theme_id     BIGINT,
    plan         JSONB NOT NULL DEFAULT '{}'::jsonb,   -- bucket 1: first buy, the add levels (frozen when the position is assigned), vol scale
    note         TEXT,
    assigned_on  DATE NOT NULL,
    created_at   TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS mybook_positions_idx ON mybook_positions (market, bucket);

CREATE TABLE IF NOT EXISTS mybook_events (
    id           BIGSERIAL PRIMARY KEY,
    market       TEXT NOT NULL CHECK (market IN ('IN', 'US')),
    holding_id   BIGINT REFERENCES holdings_existing(id),
    symbol       TEXT NOT NULL,
    bucket       TEXT,
    kind         TEXT NOT NULL CHECK (kind IN ('open', 'buy', 'add', 'sell')),   -- 'open' = the position as it stood when it was assigned (no decision)
    event_date   DATE NOT NULL,
    qty          NUMERIC(18,6) NOT NULL,
    price        NUMERIC(18,6) NOT NULL,
    reason       TEXT,
    beyond_plan  BOOLEAN NOT NULL DEFAULT FALSE,
    warnings     JSONB NOT NULL DEFAULT '[]'::jsonb,   -- what the plan said at that moment (cap, ladder, thesis check)
    system_view  JSONB NOT NULL DEFAULT '{}'::jsonb,   -- Evaluator, Marks rank, pool / top list, bucket screen: the system's opinion when he decided
    outcomes     JSONB NOT NULL DEFAULT '{}'::jsonb,   -- {"20": {"ret", "index", "date"}, "60": {...}}
    created_at   TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS mybook_events_idx ON mybook_events (market, event_date);
CREATE INDEX IF NOT EXISTS mybook_events_holding_idx ON mybook_events (holding_id, event_date);

CREATE TABLE IF NOT EXISTS mybook_themes (
    id           BIGSERIAL PRIMARY KEY,
    market       TEXT NOT NULL CHECK (market IN ('IN', 'US')),
    name         TEXT NOT NULL,
    thesis       TEXT NOT NULL,
    keywords     TEXT[] NOT NULL DEFAULT '{}',      -- words the news / filings reader looks for to suggest peers
    review_date  DATE,
    active       BOOLEAN NOT NULL DEFAULT TRUE,
    created_at   TIMESTAMPTZ NOT NULL DEFAULT now(),
    UNIQUE (market, name)
);

CREATE TABLE IF NOT EXISTS mybook_theme_members (
    theme_id   BIGINT NOT NULL REFERENCES mybook_themes(id),
    symbol     TEXT NOT NULL,
    added_on   DATE NOT NULL,
    source     TEXT NOT NULL DEFAULT 'owner' CHECK (source IN ('owner', 'suggested')),
    note       TEXT,
    PRIMARY KEY (theme_id, symbol)
);

CREATE TABLE IF NOT EXISTS mybook_facts (
    market      TEXT NOT NULL CHECK (market IN ('IN', 'US')),
    symbol      TEXT NOT NULL,
    key         TEXT NOT NULL,                     -- debt_equity | roe | pledged_pct | surveillance | gross_margin | order_inflow | export_orders ...
    as_of       DATE NOT NULL,                     -- the period end (quarterly metrics) or the day the number was typed
    value_num   DOUBLE PRECISION,
    value_text  TEXT,
    source      TEXT NOT NULL DEFAULT 'owner',
    note        TEXT,
    created_at  TIMESTAMPTZ NOT NULL DEFAULT now(),
    PRIMARY KEY (market, symbol, key, as_of)
);

CREATE TABLE IF NOT EXISTS mybook_runs (
    id          BIGSERIAL PRIMARY KEY,
    market      TEXT NOT NULL CHECK (market IN ('IN', 'US')),
    kind        TEXT NOT NULL CHECK (kind IN ('screen', 'study', 'radar', 'radar_study')),
    as_of       DATE NOT NULL,
    result      JSONB NOT NULL,
    created_at  TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS mybook_runs_idx ON mybook_runs (market, kind, created_at DESC);
