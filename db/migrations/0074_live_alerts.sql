-- Live Telegram alerts (research/live_alerts.py, run at the end of the 1-minute manager-watch). Paper / read-only: messages only, no orders.
-- live_alerts_sent: one row per alert actually sent, so a stock gets each kind at most once a day (the primary key is the guard).
CREATE TABLE IF NOT EXISTS live_alerts_sent (
    market   TEXT NOT NULL,
    day      DATE NOT NULL,                       -- the market's local session date
    symbol   TEXT NOT NULL,
    kind     TEXT NOT NULL CHECK (kind IN ('move3', 'high52', 'low52', 'orb')),
    sent_at  TIMESTAMPTZ NOT NULL DEFAULT now(),
    detail   TEXT,
    PRIMARY KEY (market, day, symbol, kind)
);
-- live_alert_mutes: the owner's per-kind switch from the Data page (a row overrides config/alerts.toml); live_alert_mute_log audits each change.
CREATE TABLE IF NOT EXISTS live_alert_mutes (
    kind        TEXT PRIMARY KEY CHECK (kind IN ('move3', 'high52', 'low52', 'orb')),
    muted       BOOLEAN NOT NULL,
    changed_at  TIMESTAMPTZ NOT NULL DEFAULT now(),
    changed_by  TEXT NOT NULL DEFAULT 'owner'
);
CREATE TABLE IF NOT EXISTS live_alert_mute_log (
    id          BIGSERIAL PRIMARY KEY,
    kind        TEXT NOT NULL,
    muted       BOOLEAN NOT NULL,
    changed_at  TIMESTAMPTZ NOT NULL DEFAULT now(),
    changed_by  TEXT NOT NULL DEFAULT 'owner'
);
