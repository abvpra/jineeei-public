"""The catalyst lane "Results in 10 sessions" (hub plan phase D): events known in advance.

A momentum leader (top fifth by 12-1 month return among the eligible mover stocks) whose results date is confirmed and
falls 8..12 sessions after the signal day. The plan is the one the results study tested: buy the next open, sell at the
close of the session before results (the exit engine's results rule), so a results gap is never held.

Where the date comes from, and what "confirmed" means:
  US   Alpha Vantage's earnings calendar (`event_dates`, source alphavantage_calendar). A calendar date counts only if it
       fits the company's own quarterly cadence: the last SEC 8-K item 2.02 (the earnings *release*, not a later 10-Q)
       was `gap_min`..`gap_max` days earlier. A date that does not fit is a projection and is left out.
  IN   a board-meeting intimation that names the results date (`news_items`). A stock with two different future dates in
       its notices is left out.
Point in time: only dates already stored on the signal day are used. Experimental until the owner switches it on in
config/catalyst.toml; it never enters the top 10, and every run's picks are saved as a paper list with a random control.
"""

from __future__ import annotations

import datetime as dt
import tomllib
from pathlib import Path

import pandas as pd

from ..calendars import expected_sessions
from ..config import CONFIG_DIR
from . import data, events, paper

CONFIG = CONFIG_DIR / "catalyst.toml"
SOURCE = {"US": "alphavantage_calendar", "IN": "notice"}
MAX_AHEAD_DAYS = 24  # calendar days looked ahead (12 sessions is at most about 18)


def load_config(path: Path | None = None) -> dict:
    with open(path or CONFIG, "rb") as f:
        return tomllib.load(f)


def recipe_of(market: str) -> str:
    return f"catalyst_{market.lower()}"


def approved(cfg: dict, recipe: str) -> bool:
    return bool((cfg.get("approved") or {}).get(recipe, False))


def cadence_ok(prev_release: dt.date | None, results: dt.date, cfg: dict) -> bool:
    """A calendar date fits when the last real release (8-K 2.02) was a quarter earlier."""
    if prev_release is None:
        return False
    return cfg["gap_min"] <= (results - prev_release).days <= cfg["gap_max"]


def sessions_ahead(conn, market: str, as_of: dt.date, results: dt.date) -> tuple[int | None, dt.date | None]:
    """(k, exit date): the results date is the k-th session after `as_of`; the exit is the close of the session before
    it. (None, None) if the results date is not a session."""
    s = expected_sessions(conn, market, as_of + dt.timedelta(days=1), results)
    if not s or s[-1] != results:
        return None, None
    k = len(s)
    return k, (s[-2] if k >= 2 else as_of)


def _day(conn, market: str, as_of: dt.date | None) -> tuple[dt.date | None, pd.DataFrame]:
    if as_of is None:
        as_of = conn.execute("SELECT max(as_of) FROM mover_daily WHERE market = %s", (market,)).fetchone()[0]
    if as_of is None:
        return None, pd.DataFrame()
    df = data.query("SELECT symbol, close, mom12_1 FROM mover_daily WHERE market = %(m)s AND as_of = %(d)s AND eligible = 1",
                    {"m": market, "d": as_of}, conn)  # fmt: skip
    df["mom12_1"] = pd.to_numeric(df["mom12_1"], errors="coerce")
    df["mom_pct"] = df["mom12_1"].rank(pct=True)
    return as_of, df


def _prev_release(conn, symbols: list[str], as_of: dt.date) -> dict[str, dt.date]:
    rows = conn.execute("SELECT symbol, max(event_date) FROM event_dates WHERE market = 'US' AND kind = 'results' "
                        "AND source = 'sec_8k' AND event_date <= %s AND symbol = ANY(%s) GROUP BY symbol",
                        (as_of, symbols)).fetchall()  # fmt: skip
    return {s: d for s, d in rows}


def upcoming(conn, market: str, as_of: dt.date | None = None, cfg: dict | None = None) -> dict:
    """Momentum leaders with a confirmed results date `window_min`..`window_max` sessions ahead, best momentum first,
    and how many stocks each filter left out."""
    cfg = cfg or load_config()
    as_of, day = _day(conn, market, as_of)
    skipped = {"leaders": 0, "dated": 0, "unconfirmed": 0, "outside_window": 0}
    if as_of is None or day.empty:
        return {"as_of": as_of, "rows": [], "skipped": skipped, "reason": "No mover features yet (run mover-features)."}
    lead = day[day["mom_pct"] >= cfg["mom_min_pct"]]
    skipped["leaders"] = len(lead)
    ev = events.load_events(conn, market, as_of + dt.timedelta(days=1), as_of + dt.timedelta(days=MAX_AHEAD_DAYS))
    ev = ev[(ev["kind"] == "results") & (ev["source"] == SOURCE[market]) & ev["symbol"].isin(lead["symbol"])]
    prev = _prev_release(conn, sorted(ev["symbol"].unique()), as_of) if market == "US" and len(ev) else {}
    support = {r[0] for r in conn.execute("SELECT DISTINCT symbol FROM recommended_pool WHERE market = %s "
                                          "AND source = 'nowcast' AND removed_at IS NULL", (market,)).fetchall()}  # fmt: skip
    rows = []
    for sym, g in ev.groupby("symbol"):
        dates = sorted({pd.Timestamp(d).date() for d in g["event_date"]})
        skipped["dated"] += 1
        if market == "IN" and len(dates) > 1:
            skipped["unconfirmed"] += 1
            continue
        d = dates[0]
        if market == "US" and not cadence_ok(prev.get(sym), d, cfg):
            skipped["unconfirmed"] += 1
            continue
        k, exit_date = sessions_ahead(conn, market, as_of, d)
        if k is None or not cfg["window_min"] <= k <= cfg["window_max"]:
            skipped["outside_window"] += 1
            continue
        r = lead[lead["symbol"] == sym].iloc[0]
        rows.append({"symbol": sym, "close": None if pd.isna(r["close"]) else float(r["close"]),
                     "results_date": d.isoformat(), "sessions_ahead": k, "exit_date": exit_date.isoformat(),
                     "mom12_1": float(r["mom12_1"]), "mom_pct": float(r["mom_pct"]), "source": SOURCE[market],
                     "last_release": prev[sym].isoformat() if sym in prev else None,
                     "nowcast_strong": sym in support})  # fmt: skip
    rows.sort(key=lambda x: (-x["mom12_1"], x["symbol"]))
    return {"as_of": as_of, "rows": rows, "skipped": skipped, "reason": None}


def make_shadow(conn, market: str, as_of: dt.date, rows: list[dict], cfg: dict, now: dt.datetime | None = None) -> list[dict]:
    """Saves the picks as paper lists, whatever the lane's status: one list per distance to results (the horizon is the
    sessions held, entry session included, so the exit is the close before results), each with a random control."""
    recipe = recipe_of(market)
    _day_as_of, day = _day(conn, market, as_of)
    eligible = [str(s) for s in day["symbol"]] if not day.empty else []
    out = []
    for k in sorted({r["sessions_ahead"] for r in rows}):
        sel = [r for r in rows if r["sessions_ahead"] == k]
        params = {"target": cfg["target"], "stop": cfg["stop"], "horizon": k - 1}
        items = [{"symbol": r["symbol"], "rules": [recipe], "ranks": {recipe: i + 1}, "close": r["close"],
                  "reasons": {"catalyst": {"results_date": r["results_date"], "sessions_ahead": k, "exit_date": r["exit_date"],
                                           "mom12_1": r["mom12_1"]}}} for i, r in enumerate(sel)]  # fmt: skip
        key = f"lane-{recipe}-{paper.list_key(params)}"
        label = f"Results in 10 sessions · results in {k} sessions, sell the session before"
        try:
            out.append(paper.save_list(conn, market, as_of, key, label, "lane", params, items, eligible, now=now))
        except paper.Locked as e:
            out.append({"created": False, "reason": str(e)})
    return out


def run(conn, market: str, now: dt.datetime | None = None) -> dict:
    cfg = load_config()
    u = upcoming(conn, market, None, cfg)
    picks = u["rows"][: cfg["top_k"]]
    shadow = make_shadow(conn, market, u["as_of"], picks, cfg, now) if picks else []
    return {"ok": u["as_of"] is not None, "as_of": u["as_of"], "picks": picks, "skipped": u["skipped"], "shadow": shadow,
            "reason": u["reason"]}


def text_report(market: str, r: dict) -> str:
    L = [f"Results in 10 sessions · {market} · signal day {r['as_of']}"]
    if not r["ok"]:
        return L[0] + "\n" + (r.get("reason") or "nothing to show")
    s = r["skipped"]
    L.append(f"{s['leaders']} momentum leaders; {s['dated']} with a results date ahead; {s['unconfirmed']} unconfirmed; "
             f"{s['outside_window']} outside the window; {len(r['picks'])} picked")
    for i, p in enumerate(r["picks"], 1):
        L.append(f"  #{i} {p['symbol']:12} results {p['results_date']} (in {p['sessions_ahead']} sessions), sell {p['exit_date']}, "
                 f"12-1 momentum {p['mom12_1']:+.0%}" + ("  · nowcast strong" if p["nowcast_strong"] else ""))
    return "\n".join(L)
