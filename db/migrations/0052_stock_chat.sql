-- Stock page > Chat tab: the conversation per stock, and every verdict the tab showed (scored later, never tuned automatically).
-- No secrets are stored here: not the API key, not .env values (the code redacts them before anything is written).

CREATE TABLE IF NOT EXISTS stock_chats (
    id              BIGSERIAL PRIMARY KEY,
    market          TEXT NOT NULL CHECK (market IN ('IN', 'US')),
    symbol          TEXT NOT NULL,
    ts              TIMESTAMPTZ NOT NULL DEFAULT now(),
    thread          INT NOT NULL DEFAULT 1,            -- "New chat" starts the next thread of this stock
    role            TEXT NOT NULL CHECK (role IN ('user', 'assistant')),
    text            TEXT NOT NULL,
    fact_pack_hash  TEXT,                              -- the fact pack the answer was written from (rebuilt for every question)
    verdict         JSONB,                             -- the rule verdict shown with the answer (action, line, rules fired)
    provider        TEXT,                              -- ollama | anthropic | none (the rules answered alone)
    model           TEXT,
    tokens          INT NOT NULL DEFAULT 0,            -- input + output
    cost            NUMERIC(12,6) NOT NULL DEFAULT 0,  -- US dollars (ollama = 0)
    meta            JSONB NOT NULL DEFAULT '{}'::jsonb -- tokens in / out, tools used, unverified numbers, errors
);
CREATE INDEX IF NOT EXISTS stock_chats_stock ON stock_chats (market, symbol, thread, id);
CREATE INDEX IF NOT EXISTS stock_chats_day ON stock_chats (ts);

CREATE TABLE IF NOT EXISTS stock_verdicts (
    id              BIGSERIAL PRIMARY KEY,
    market          TEXT NOT NULL CHECK (market IN ('IN', 'US')),
    symbol          TEXT NOT NULL,
    as_of           DATE NOT NULL,                     -- the close the fact pack was made on
    ts              TIMESTAMPTZ NOT NULL DEFAULT now(),-- when the tab first showed it
    price           NUMERIC(18,4) NOT NULL,            -- the close it was made on
    action          TEXT NOT NULL,                     -- Buy | Add | Hold | Hold, don't add yet | Trim | Sell | Avoid
    held            BOOLEAN NOT NULL DEFAULT FALSE,
    rules           JSONB NOT NULL DEFAULT '[]'::jsonb,-- every rule that fired, with its numbers
    verdict_hash    TEXT NOT NULL,                     -- action + rules: the same verdict on the same day is stored once
    fact_pack_hash  TEXT,
    chat_id         BIGINT,
    outcomes        JSONB NOT NULL DEFAULT '{}'::jsonb,-- {"10": {ret, index, excess, hit, date}, "20": ..., "60": ...} filled by the nightly scoring
    UNIQUE (market, symbol, as_of, verdict_hash)
);
CREATE INDEX IF NOT EXISTS stock_verdicts_stock ON stock_verdicts (market, symbol, as_of DESC);
