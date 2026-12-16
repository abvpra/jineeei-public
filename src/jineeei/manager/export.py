"""CSV export of the manager's real account (orders, fills, positions, ledger, runs). Simulated-test rows are never in it. Read-only."""

from __future__ import annotations

import csv
import io

from . import accounting as A
from . import panel

WHAT = ("orders", "fills", "positions", "ledger", "runs")


def _safe(v):
    """A text cell that starts with = + - @ is made harmless for a spreadsheet; numbers stay numbers."""
    if isinstance(v, str) and v[:1] in ("=", "+", "-", "@") and not _num(v):
        return "'" + v
    return v


def _num(s: str) -> bool:
    try:
        float(s)
        return True
    except ValueError:
        return False


def rows(conn, market: str, what: str, cfg: dict) -> list[dict]:
    row = A.account_row(conn, market, "manager")
    aid = row["id"] if row else None
    if what == "orders":
        cols = ("id", "origin", "symbol", "side", "entry_type", "limit_px", "money", "sell_all", "state", "state_reason", "accepted_at", "eligible_from", "expires_on", "resolved_on",
                "exit_reason", "override_reason", "reason", "run_id")
        return [dict(zip(cols, r, strict=True)) for r in conn.execute(f"SELECT {', '.join(cols)} FROM manager_exec_orders WHERE account_id = %s AND origin IN ('manager', 'exit', 'owner_override') "
                                                                      "ORDER BY id", (aid,))] if aid else []
    if what == "fills":
        cols = ("id", "trade_date", "symbol", "side", "units", "price", "gross", "fees", "realised", "source", "order_id")
        return [dict(zip(cols, r, strict=True)) for r in conn.execute(f"SELECT {', '.join(cols)} FROM manager_fills WHERE account_id = %s ORDER BY id", (aid,))] if aid else []
    if what == "positions":
        a = A.account(conn, market, row["processed_to"] if row else None, "manager", cfg) if row else None
        out = []
        for p in (panel.positions(conn, market, a, cfg) if a else []):
            pl = p.get("plan") or {}
            out.append({"symbol": p["symbol"], "units": p["units"], "avg_cost": p["avg_cost"], "last_px": p["last_px"], "value": p["value"], "pnl": p["pnl"], "pnl_pct": p["pnl_pct"],
                        "days_held": p["days_held"], "opened": p["opened"], "target_px": pl.get("target_px"), "stop_px": pl.get("stop_px"), "max_hold_days": pl.get("max_hold_days"),
                        "thesis": pl.get("thesis"), "reason": p.get("reason_full")})
        return out
    if what == "ledger":
        cols = ("id", "trade_date", "kind", "symbol", "amount", "balance", "note")
        return [dict(zip(cols, r, strict=True)) for r in conn.execute(f"SELECT {', '.join(cols)} FROM manager_ledger WHERE account_id = %s ORDER BY id", (aid,))] if aid else []
    cols = ("id", "trigger", "status", "note", "started_at", "finished_at", "turns", "tokens_in", "tokens_out", "cost_usd", "duration_s", "run_mode")
    out = [dict(zip(cols, r, strict=True)) for r in conn.execute(f"SELECT {', '.join(cols)} FROM manager_runs WHERE market = %s AND NOT simulated ORDER BY id", (market,))]
    searches = {r["id"]: r["searches"] for r in panel.runs(conn, market, 500)}
    return [r | {"searches": searches.get(r["id"])} for r in out]


# the header row of each export, so an empty one is still a valid CSV
COLS = {
    "orders": ("id", "origin", "symbol", "side", "entry_type", "limit_px", "money", "sell_all", "state", "state_reason", "accepted_at", "eligible_from", "expires_on", "resolved_on",
               "exit_reason", "override_reason", "reason", "run_id"),
    "fills": ("id", "trade_date", "symbol", "side", "units", "price", "gross", "fees", "realised", "source", "order_id"),
    "positions": ("symbol", "units", "avg_cost", "last_px", "value", "pnl", "pnl_pct", "days_held", "opened", "target_px", "stop_px", "max_hold_days", "thesis", "reason"),
    "ledger": ("id", "trade_date", "kind", "symbol", "amount", "balance", "note"),
    "runs": ("id", "trigger", "status", "note", "started_at", "finished_at", "turns", "tokens_in", "tokens_out", "cost_usd", "duration_s", "run_mode", "searches"),
}


def csv_text(data: list[dict], what: str | None = None) -> str:
    buf = io.StringIO()
    cols = list(data[0]) if data else list(COLS.get(what or "", ()))
    if not cols:
        return ""
    w = csv.DictWriter(buf, fieldnames=cols, lineterminator="\n")
    w.writeheader()
    for r in data:
        w.writerow({k: _safe(v) for k, v in r.items()})
    return buf.getvalue()
