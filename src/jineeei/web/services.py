"""Data behind each dashboard page. Read-only; heavy frames are cached per trading day."""

from __future__ import annotations

import collections
import datetime as dt
import decimal
import json
import logging
import math
import os
import threading
import time
import tomllib

import numpy as np
import pandas as pd

from ..calendars import expected_sessions
from ..checks.gaps import latest_published
from ..collectors import business_updates, us_eod
from ..config import CONFIG_DIR
from ..research import (
    catalyst,
    check,
    data,
    entry_timing,
    evaluator,
    events,
    growth,
    lanes,
    marks,
    movers,
    new_listings,
    news_sentiment,
    nowcast,
    outlook,
    paper,
    pool,
    pool_eval,
    predictions,
    results_study,
    returns,
    sic,
    stage,
    strong_results,
)
from . import live

log = logging.getLogger(__name__)
BENCH = {"IN": "NIFTY 100", "US": "SPY"}
MKT_NAME = {"IN": "India", "US": "US"}
CLEAN_SESSIONS_FOR_GATE = 10


def _clean(v):
    """JSON-safe scalars: NaN/inf -> None, numpy -> python, dates -> ISO."""
    if v is None:
        return None
    if isinstance(v, float | np.floating):
        return None if not math.isfinite(float(v)) else float(v)
    if isinstance(v, decimal.Decimal):
        return float(v) if v.is_finite() else None
    if isinstance(v, np.integer):
        return int(v)
    if isinstance(v, np.bool_):
        return bool(v)
    if isinstance(v, np.datetime64):
        return None if np.isnat(v) else pd.Timestamp(v).date().isoformat()
    if isinstance(v, pd.Timestamp | dt.datetime | dt.date):
        return v.date().isoformat() if isinstance(v, pd.Timestamp | dt.datetime) else v.isoformat()
    return v


def records(df: pd.DataFrame, cols: list[str] | None = None) -> list[dict]:
    df = df[cols] if cols else df
    return [{k: _clean(v) for k, v in r.items()} for r in df.to_dict("records")]


def goals() -> dict:
    with open(CONFIG_DIR / "goals.toml", "rb") as f:
        return tomllib.load(f)


class Cache:
    """Tiny keyed cache: values are rebuilt when the key (e.g. last session) changes. A least-recently-used cap (MAX_ITEMS entries) keeps the web
    process from growing without bound: the studies are no longer computed here, but the heavy per-stock frames still are cached."""

    MAX_ITEMS = int(os.environ.get("JINEEEI_CACHE_ITEMS", "16"))

    def __init__(self, max_items: int | None = None):
        self._d: collections.OrderedDict = collections.OrderedDict()
        self._lock = threading.Lock()
        self.max_items = max_items or self.MAX_ITEMS

    def clear(self) -> None:
        with self._lock:
            self._d.clear()

    def __len__(self) -> int:
        return len(self._d)

    def get(self, key, build):
        with self._lock:
            if key in self._d:
                self._d.move_to_end(key)
                return self._d[key]
        value = build()
        with self._lock:
            # keep only the latest key per name (first element), then the least recently used beyond the cap
            for k in [k for k in self._d if k[0] == key[0]]:
                del self._d[k]
            self._d[key] = value
            while len(self._d) > self.max_items:
                self._d.popitem(last=False)
        return value


CACHE = Cache()


# ------------------------------------------------------------------ helpers
def last_session(conn, market: str) -> dt.date | None:
    v = data.query(
        "SELECT max(o.trade_date) AS d FROM ohlcv_daily o JOIN instruments i "
        "ON i.id = o.instrument_id WHERE i.market = %s",
        (market,),
        conn,
    )["d"].iloc[0]
    return None if pd.isna(v) else pd.Timestamp(v).date()


def benchmark_series(conn, market: str, start: dt.date, end: dt.date) -> pd.Series:
    if market == "IN":
        df = data.query(
            "SELECT trade_date, close FROM index_daily WHERE market = 'IN' AND index_name = %s "
            "AND trade_date BETWEEN %s AND %s ORDER BY 1",
            (BENCH["IN"], start, end),
            conn,
        )
        return df.set_index("trade_date")["close"] if len(df) else _empty_series()
    px = data.prices("US", start, end, symbols=[BENCH["US"]], conn=conn)
    return px.set_index("trade_date")["adj_close"] if len(px) else _empty_series()


def _empty_series() -> pd.Series:
    return pd.Series(dtype=float, index=pd.DatetimeIndex([], name="trade_date"))


def _change(s: pd.Series, n: int) -> float | None:
    s = s.dropna()
    return float(s.iloc[-1] / s.iloc[-1 - n] - 1) if len(s) > n else None


def clean_streak(conn, market: str) -> dict:
    """Consecutive complete sessions ending at the latest published one (Phase 0 gate)."""
    end = latest_published(market)
    sessions = expected_sessions(conn, market, end - dt.timedelta(days=70), end)
    counts = dict(
        data.query(
            "SELECT o.trade_date, count(*) AS n FROM ohlcv_daily o JOIN instruments i "
            "ON i.id = o.instrument_id WHERE i.market = %s AND o.trade_date >= %s GROUP BY 1",
            (market, end - dt.timedelta(days=70)),
            conn,
        ).itertuples(index=False, name=None)
    )
    counts = {pd.Timestamp(k).date(): v for k, v in counts.items()}
    if market == "US":
        need = us_eod.MIN_COVERAGE * us_eod.expected_rows_per_day(conn)
        extra = set(sessions)
    else:
        need = 0.9 * float(np.median(list(counts.values()))) if counts else 1
        extra = {
            pd.Timestamp(d).date()
            for d in data.query(
                "SELECT DISTINCT trade_date FROM index_daily WHERE market = 'IN' "
                "AND index_name = %s AND trade_date >= %s",
                (BENCH["IN"], end - dt.timedelta(days=70)),
                conn,
            )["trade_date"]
        }
    streak = 0
    first_bad = None
    for d in reversed(sessions):
        if counts.get(d, 0) >= need and d in extra:
            streak += 1
        else:
            first_bad = d
            break
    return {
        "streak": streak,
        "required": CLEAN_SESSIONS_FOR_GATE,
        "last_incomplete": _clean(first_bad),
    }


# ------------------------------------------------------------------ pages
def trades_pnl(conn, market: str) -> dict | None:
    """The real Trades account of a market for the Overview: value, money put in, profit and the time-weighted return (None without an account or
    any cash event). Deposits are not profit: pnl = value - net money put in; `twr` is the return the account earned."""
    from ..research import trades

    try:
        if trades.get_account(conn, market) is None:
            return None
        cur = trades.account_curve(conn, market)
        if not cur["days"]:
            return None
        d = cur["days"][-1]
        invested = float(d["invested"])
        opened = conn.execute("SELECT count(*) FILTER (WHERE t.status = 'open'), count(*) FILTER (WHERE t.status = 'closed') FROM trades t "
                              "JOIN trade_accounts a ON a.id = t.account_id WHERE a.market = %s", (market,)).fetchone()  # fmt: skip
        return {"as_of": d["date"].isoformat(), "value": float(d["value"]), "invested": invested, "pnl": float(d["value"]) - invested,
                "pnl_pct": (float(d["value"]) / invested - 1) if invested > 1e-9 else None, "twr": cur["twr"],
                "open": int(opened[0]), "closed": int(opened[1])}  # fmt: skip
    except Exception:
        log.exception("overview: trades P&L failed for %s", market)
        conn.rollback()
        return None


def phase_status(conn, market: str, gate: dict, phases: list[dict]) -> dict:
    """Which phase the market is really in, from stored evidence (not a fixed label): each phase's gate is checked where it can be, and the market
    is in the first phase whose gate is not met. {id, name, checks: [{id, met, text}], live} (a check that cannot be computed says so: met None)."""
    req = int(phases[0].get("clean_sessions_required", 10)) if phases else 10
    checks = [{"id": 0, "met": gate["streak"] >= gate["required"], "text": f"{gate['streak']} of {gate['required']} clean sessions in a row"}]
    live_trades = None
    try:
        reg, rec = lanes.registry(conn, market), lanes.records(conn, market)
        trusted = [lid for lid, ln in reg.items() if ln["status"] == "trusted"]
        checks.append({"id": 1, "met": len(trusted) >= 2, "text": f"{len(trusted)} lane{'' if len(trusted) == 1 else 's'} trusted (needs 2 with positive out-of-sample results)"})
        proven = [lid for lid, r in rec.items() if r["paper"]["n"] >= 100 and (r["paper"]["avg"] or 0) > 0 and (r["control"]["avg"] is None or r["paper"]["avg"] > r["control"]["avg"])]
        best = max((r["paper"]["n"] for r in rec.values()), default=0)
        checks.append({"id": 2, "met": bool(proven), "text": f"{len(proven)} lane{'' if len(proven) == 1 else 's'} with 100+ paper trades, profitable and above the random control (most closed: {best})"})
        t = trades_pnl(conn, market)
        live_trades = t is not None and (t["open"] + t["closed"]) > 0
        checks.append({"id": 3, "met": None, "text": ("real Trades account with " + f"{t['open']} open, {t['closed']} closed positions" if live_trades else "no real trades yet") + "; live results are judged against paper by you"})
    except Exception:
        log.exception("overview: phase status failed for %s", market)
        conn.rollback()
        checks += [{"id": i, "met": None, "text": "not computed"} for i in (1, 2, 3) if i not in {c["id"] for c in checks}]
    cur = next((c["id"] for c in checks if c["met"] is not True), 3)
    if live_trades:
        cur = 3
    name = next((p["name"] for p in phases if p["id"] == cur), "")
    return {"id": cur, "name": name, "checks": checks, "live": bool(live_trades), "required": req}


def overview(conn) -> dict:
    g = goals()
    out: dict = {"goal": g.get("goal", {}), "phases": g.get("phases", []), "markets": {}}
    for m in ("IN", "US"):
        last = last_session(conn, m)
        if last is None:
            out["markets"][m] = {"name": g["markets"][m]["name"], "last_session": None}
            continue
        bench = benchmark_series(conn, m, last - dt.timedelta(days=400), last)
        ytd = bench[bench.index >= pd.Timestamp(last.year, 1, 1)]
        breadth = data.query(
            """
            WITH u AS (SELECT instrument_id FROM universe_snapshots
                       WHERE universe = %(u)s AND as_of = %(d)s),
                 b AS (SELECT o.instrument_id, o.trade_date, o.close,
                              lag(o.close) OVER (PARTITION BY o.instrument_id
                                                 ORDER BY o.trade_date) AS prev
                       FROM ohlcv_daily o JOIN u USING (instrument_id)
                       WHERE o.trade_date BETWEEN %(d)s::date - 10 AND %(d)s)
            SELECT count(*) FILTER (WHERE close > prev) AS up,
                   count(*) FILTER (WHERE close < prev) AS down,
                   count(*) FILTER (WHERE close = prev) AS flat
            FROM b WHERE trade_date = %(d)s
            """,
            {"u": f"{m}_LIQ", "d": last},
            conn,
        ).iloc[0]
        out["markets"][m] = {
            "name": g["markets"][m]["name"],
            "last_session": last.isoformat(),
            "benchmark": {
                "name": BENCH[m],
                "close": _clean(bench.iloc[-1]) if len(bench) else None,
                "chg_1d": _change(bench, 1),
                "chg_1m": _change(bench, 21),
                "chg_ytd": float(ytd.iloc[-1] / ytd.iloc[0] - 1) if len(ytd) > 1 else None,
                "series": [[t.date().isoformat(), _clean(v)] for t, v in bench.tail(260).items()],
            },
            "breadth": {k: int(breadth[k] or 0) for k in ("up", "down", "flat")},
            "gate": clean_streak(conn, m),
            "trades": trades_pnl(conn, m),
            "capital": g["markets"][m].get("capital", 0),
            "currency": g["markets"][m].get("currency"),
        }
        out["markets"][m]["phase"] = phase_status(conn, m, out["markets"][m]["gate"], out["phases"])
    runs = data.query(
        """
        SELECT DISTINCT ON (collector) collector, status, target_date,
               to_char(finished_at AT TIME ZONE 'Asia/Kolkata', 'YYYY-MM-DD HH24:MI') AS finished_at,
               rows, message
        FROM ingest_runs ORDER BY collector, id DESC
        """,
        conn=conn,
    )
    out["runs"] = records(runs.sort_values("finished_at", ascending=False, na_position="last"))
    out["gaps"] = records(
        data.query(
            """
            SELECT DISTINCT ON (market) market, checked_at, ok, cardinality(missing_sessions) AS
                   missing_sessions, cardinality(partial_sessions) AS partial_sessions
            FROM gap_reports ORDER BY market, checked_at DESC
            """,
            conn=conn,
        )
    )
    return out


MAX_RUN_SECONDS = 6 * 3600  # no collector run takes longer; more means the machine was asleep or the process was stopped meanwhile


def run_seconds(runs: pd.DataFrame) -> pd.Series:
    """How long each collector run really ran: the process's own clock when it was recorded, else finish - start, and nothing at all for a wall-clock
    duration that cannot be real (one run showed 492,947 s: the machine was off)."""
    wall = (runs["finished_at"] - runs["started_at"]).dt.total_seconds()
    wall = wall.where(wall <= MAX_RUN_SECONDS)
    return runs["active_seconds"].astype(float).where(runs["active_seconds"].notna(), wall)


def _market_frame(conn, market: str, last: dt.date) -> pd.DataFrame:
    def build():
        px = data.prices(
            market, last - dt.timedelta(days=60), last, universe=f"{market}_LIQ",
            history_days=400, conn=conn,
        )  # fmt: skip
        return check.features(px) if len(px) else px

    return CACHE.get(("market", market, last), build)


def market(conn, m: str) -> dict:
    last = last_session(conn, m)
    if last is None:
        return {"market": m, "last_session": None}
    f = _market_frame(conn, m, last)
    today = f.loc[(f["trade_date"] == pd.Timestamp(last)) & f["in_universe"]].copy()
    cols = ["symbol", "close", "ret", "vol_ratio"] + (["deliv_pct"] if m == "IN" else [])
    out = {
        "market": m,
        "last_session": last.isoformat(),
        "universe_size": len(today),
        "gainers": records(today.nlargest(10, "ret"), cols),
        "losers": records(today.nsmallest(10, "ret"), cols),
        "highs": records(
            today.loc[today["breakout"]].sort_values("vol_ratio", ascending=False).head(20),
            cols,
        ),
        "high_count": int(today["breakout"].sum()),
    }
    # Breadth: share of the liquid universe closing up, per day (last ~40 sessions)
    u = f.loc[f["in_universe"] & f["ret"].notna()]
    breadth = u.groupby("trade_date")["ret"].agg(lambda r: float((r > 0).mean()))
    out["breadth"] = [[t.date().isoformat(), v] for t, v in breadth.items()]
    bench = benchmark_series(conn, m, last - dt.timedelta(days=370), last)
    out["benchmark"] = {
        "name": BENCH[m],
        "series": [[t.date().isoformat(), _clean(v)] for t, v in bench.items()],
    }
    if m == "IN":
        flows = data.fii_dii(last - dt.timedelta(days=120), last, conn=conn)
        out["flows"] = [
            {"date": t.date().isoformat(), "fii": _clean(r.get("FII")), "dii": _clean(r.get("DII"))}
            for t, r in flows.iterrows()
        ]
    else:
        etf = data.prices("US", last - dt.timedelta(days=120), last, universe="US_BENCH", conn=conn)
        rows = []
        names = dict(
            data.query(
                "SELECT symbol, name FROM instruments WHERE market = 'US' AND symbol = ANY(%s)",
                (list(etf["symbol"].unique()) if len(etf) else [],),
                conn,
            ).itertuples(index=False, name=None)
        )
        for sym, g in etf.groupby("symbol"):
            s = g.set_index("trade_date")["adj_close"]
            rows.append({"symbol": sym, "name": names.get(sym), "r1d": _change(s, 1),
                         "r1w": _change(s, 5), "r1m": _change(s, 21), "r3m": _change(s, 63)})  # fmt: skip
        out["sectors"] = sorted(rows, key=lambda r: (r["r1m"] is None, -(r["r1m"] or 0)))
    return out


def symbols(conn, m: str, q: str, limit: int = 20) -> list[dict]:
    q = (q or "").strip().upper()
    return records(
        data.query(
            """
            SELECT i.symbol, max(i.name) AS name, max(i.asset_type) AS asset_type,
                   max(s.rank) FILTER (WHERE s.as_of IS NOT NULL) AS liq_rank
            FROM instruments i
            LEFT JOIN v_universe_latest s ON s.id = i.id AND s.universe = %(u)s
            WHERE i.market = %(m)s AND (i.symbol LIKE %(p)s OR upper(i.name) LIKE %(c)s)
            GROUP BY i.symbol
            ORDER BY (i.symbol = %(q)s) DESC, max(s.rank) NULLS LAST, i.symbol
            LIMIT %(n)s
            """,
            {"m": m, "u": f"{m}_LIQ", "p": f"{q}%", "c": f"%{q}%", "q": q, "n": limit},
            conn,
        )
    )


RESULTS_MIN_RELEASES = 6  # below this many real releases the card says "too few to judge" and shows no averages
NEAR_ZERO = growth.NEAR_ZERO
RUNUPS, DRIFTS = (10, 5), (5, 20)


def growth_cell(p0, base, r0, rb) -> dict:
    """Profit growth against one base quarter for the Overview card: the one shared rule (research/growth.py)."""
    return growth.profit_growth(p0, base, r0, rb)


def _runup_drift(c: np.ndarray, b: np.ndarray | None, pre: int, t0: int) -> dict:
    """Run-up over the k sessions before the release (close[pre-k] -> close[pre]) and drift over the h sessions after the first reaction
    close (close[t0] -> close[t0+h]); raw and minus the index over the same sessions. None where a session is missing."""
    out = {}
    def ret(a, i, j):
        if a is None or i < 0 or j >= len(a) or not (a[i] > 0) or not np.isfinite(a[j]):
            return None
        return float(a[j] / a[i] - 1)

    for k in RUNUPS:
        r, br = ret(c, pre - k, pre), ret(b, pre - k, pre)
        out[f"runup_{k}"], out[f"runup_{k}_ex"] = _clean(r), _clean(None if r is None or br is None else r - br)
    for h in DRIFTS:
        r, br = ret(c, t0, t0 + h), ret(b, t0, t0 + h)
        out[f"drift_{h}"], out[f"drift_{h}_ex"] = _clean(r), _clean(None if r is None or br is None else r - br)
    return out


def results_study_view(conn, m: str) -> dict:
    """What the market-wide results study says (newest run): the run-up lanes' check-period average, win share and luck band, and the status
    of the 'Results in 10 sessions' lane. Read-only; {'available': False, 'why'} when no run is stored."""
    try:
        newest = conn.execute("SELECT run_id, ran_at FROM verdict_rows WHERE market = %s AND study = 'results_study' AND status IN ('ok', 'skipped') "
                              "ORDER BY ran_at DESC, id DESC LIMIT 1", (m,)).fetchone()
        if newest is None:
            return {"available": False, "why": "the market-wide results study has not run yet"}
        rs = conn.execute("SELECT lane, label, verdict, headline, numbers FROM verdict_rows WHERE market = %s AND study = 'results_study' "
                          "AND status IN ('ok', 'skipped') AND run_id IS NOT DISTINCT FROM %s AND ran_at = %s ORDER BY id",
                          (m, newest[0], newest[1])).fetchall()  # fmt: skip
    except Exception:
        log.warning("verdict store unreadable for the results history card", exc_info=True)
        try:
            conn.rollback()
        except Exception:
            log.debug("rollback after a failed verdict read also failed", exc_info=True)
        return {"available": False, "why": "the verdict store could not be read"}
    lane_rows = []
    for lane, label, verdict, headline, numbers in rs:
        if lane.startswith("results:runup") or lane == "results:us_date":
            nums = numbers if isinstance(numbers, dict) else {}
            lane_rows.append({"lane": lane, "label": label, "verdict": verdict, "headline": headline, "n": nums.get("n"), "avg": nums.get("avg"),
                          "win": nums.get("win"), "band": nums.get("band")})  # fmt: skip
    status = None
    try:
        reg = lanes.registry(conn, m)
        ln = reg.get(lanes.lane_id(m, "lane:catalyst"))
        status = ln and {"lane": ln["label"], "status": ln["status"], "evidence": (ln.get("evidence") or {}).get("note")}
    except Exception:
        log.warning("lane registry unavailable for the results history card", exc_info=True)
    return {"available": True, "as_of": newest[1].date().isoformat() if hasattr(newest[1], "date") else str(newest[1])[:10],
            "lanes": lane_rows, "lane_status": status}  # fmt: skip


def results_summary(rows: list[dict], study: dict | None) -> dict:
    """Up / down count, average and median reaction, average size of the move, average run-up and share of positive run-ups over the
    REAL releases (an estimated date is a deadline guess, so no price move is measured around it). Below RESULTS_MIN_RELEASES real releases:
    "too few to judge", counts only, no averages (so no one reads a pattern into three quarters)."""
    real = [r for r in rows if r.get("real") and r.get("react") is not None]
    n = len(real)
    out = {"n": n, "n_estimated": sum(1 for r in rows if not r.get("real")), "min_releases": RESULTS_MIN_RELEASES,
           "up": sum(1 for r in real if r["react"] > 0), "down": sum(1 for r in real if r["react"] < 0),
           "market_study": study}  # fmt: skip
    if n < RESULTS_MIN_RELEASES:
        return out | {"verdict": "too few to judge", "note": f"{n} real release(s) with a price reaction; {RESULTS_MIN_RELEASES} are needed before an average means anything."}

    def vals(key):
        return [r[key] for r in real if r.get(key) is not None]

    def mean(v):
        return float(np.mean(v)) if v else None

    def share(v):
        return float(np.mean([x > 0 for x in v])) if v else None

    reacts = vals("react")
    out |= {"avg_react": mean(reacts), "median_react": float(np.median(reacts)), "avg_move": mean([abs(x) for x in reacts])}
    for k in RUNUPS:
        v, vx = vals(f"runup_{k}"), vals(f"runup_{k}_ex")
        out |= {f"avg_runup_{k}": mean(v), f"avg_runup_{k}_ex": mean(vx), f"share_positive_runup_{k}": share(v), f"runups_{k}": len(v)}
    for h in DRIFTS:
        v = vals(f"drift_{h}")
        out |= {f"avg_drift_{h}": mean(v), f"share_positive_drift_{h}": share(v), f"drifts_{h}": len(v)}
    sh = out["share_positive_runup_10"]
    out["verdict"] = ("no run-up data" if sh is None else "run-up mostly positive" if sh >= 0.65 else "run-up mostly negative" if sh <= 0.35 else "run-up mixed")
    out["note"] = (f"Descriptive only: {n} releases of one stock cannot prove a pattern; the market-wide study (market_study) is the test.")
    return out


def _results_quarter_table(conn, m: str, symbol: str, as_of: dt.date | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The stock's quarters with their release dates (real where an event date or a board-meeting notice says so, else the filing-delay estimate):
    (quarter table, the event dates behind it). The results card and the Overview's quarter table both read the release dates from here, so
    "price 5 sessions after results" is measured from the date the results card shows."""
    q = data.query(
        """SELECT symbol, period_end, consolidated, revenue, net_profit, available_on, source
           FROM quarterly_results WHERE market = %(m)s AND symbol = %(s)s AND net_profit IS NOT NULL
           AND (%(a)s::date IS NULL OR available_on <= %(a)s::date)""",
        {"m": m, "s": symbol, "a": as_of}, conn)  # fmt: skip
    ev = data.query(
        "SELECT symbol, event_date, kind, source FROM event_dates WHERE market = %(m)s AND symbol = %(s)s "
        "AND kind = 'results' AND (%(a)s::date IS NULL OR event_date <= %(a)s::date + 14)", {"m": m, "s": symbol, "a": as_of}, conn)  # fmt: skip
    if m == "IN":
        nt = data.query(
            """SELECT symbol, published_at, headline, summary FROM news_items WHERE market = 'IN'
               AND symbol = %(s)s AND lower(headline || ' ' || coalesce(summary, '')) LIKE '%%board meeting%%'
               AND (%(a)s::date IS NULL OR published_at::date <= %(a)s::date)""",
            {"s": symbol, "a": as_of}, conn)  # fmt: skip
        if len(nt):
            ev = pd.concat([ev, events.notice_events(nt)], ignore_index=True)
    if len(ev):
        ev["event_date"] = pd.to_datetime(ev["event_date"])
    qt = strong_results.quarter_table(q, ev if len(ev) else None, m)
    return qt, ev


def results_dates(conn, m: str, symbol: str, px: pd.DataFrame, last: dt.date, n: int = 8, bench: pd.Series | None = None,
                  as_of: dt.date | None = None) -> dict:
    """The last `n` quarterly results release dates of one stock, how the price reacted (close the
    day before -> first close after the release date), the run-up over the 10 and 5 sessions before and the drift over the 5 and 20
    after (raw and against the index), profit growth (n/m where a ratio means nothing), a summary and the market-wide results-study
    verdict, and the next announced date if known."""
    qt, ev = _results_quarter_table(conn, m, symbol, as_of)
    rows = []
    if len(qt):
        p = px.sort_values("trade_date").drop_duplicates("trade_date", keep="last")
        idx = pd.DatetimeIndex(p["trade_date"])
        c = p["adj_close"].to_numpy(dtype=float)
        v = p["volume"].to_numpy(dtype=float)
        pre, t0 = movers.filing_sessions(idx, qt["filing_date"]) if len(idx) else ([], [])
        b = None
        if bench is not None and len(bench) and len(idx):
            b = bench.sort_index().reindex(idx, method="ffill").to_numpy(dtype=float)
        for i, r in enumerate(qt.itertuples()):
            react = vr = None
            if len(idx) and 0 <= pre[i] and t0[i] < len(idx) and c[pre[i]] > 0:
                react = _clean(c[t0[i]] / c[pre[i]] - 1)
                base = np.nanmean(v[max(0, pre[i] - 19) : pre[i] + 1])
                vr = (
                    _clean(np.nanmax(v[pre[i] + 1 : t0[i] + 1]) / base)
                    if base and base > 0
                    else None
                )
            qg, yg = growth_cell(r.P0, r.P1, r.R0, r.R1), growth_cell(r.P0, r.P4, r.R0, r.R4)
            if yg["why"] == "no base":
                yg["why"] = f"no quarter stored a year earlier ({int(r.quarters_stored)} stored)"
            rd = _runup_drift(c, b, int(pre[i]), int(t0[i])) if len(idx) and 0 <= pre[i] and t0[i] < len(idx) else _runup_drift(c[:0], None, 0, 0)
            rows.append({"period_end": r.period_end.date().isoformat(),
                         "released": r.filing_date.date().isoformat(), "real": bool(r.date_real),
                         "source": r.date_source, "basis": r.basis, "profit": _clean(r.P0),
                         "qoq": _clean(qg["value"]), "yoy": _clean(yg["value"]),
                         "qoq_why": qg["why"], "yoy_why": yg["why"],
                         "margin_chg_qoq": _clean(qg["margin_chg"]), "margin_chg_yoy": _clean(yg["margin_chg"]),
                         "react": react, "react_vol": vr, **rd})  # fmt: skip
        rows = sorted(rows, key=lambda x: x["period_end"], reverse=True)[:n]
    upcoming = None
    if len(ev):
        fut = movers.results_dates(ev.assign(kind="results"))
        fut = fut.loc[fut["filing_date"] > pd.Timestamp(last)]
        if len(fut):
            upcoming = {
                "date": fut["filing_date"].iloc[0].date().isoformat(),
                "source": fut["source"].iloc[0],
            }
    return {"quarters": rows, "upcoming": upcoming, "summary": results_summary(rows, results_study_view(conn, m))}


def stock(conn, m: str, symbol: str, years: float = 2, as_of: dt.date | None = None) -> dict:
    """The Overview payload. `as_of` (default: the market's last session; the page never passes it) cuts every price series there and keeps
    only results public by then, so the chat's card registry can be asked about an earlier day."""
    last = as_of or last_session(conn, m) or dt.date.today()
    # at least 6 years: the outlook needs a long history for its tails and calibration
    load_years = max(years, 6)
    px = data.prices(
        m, last - dt.timedelta(days=int(365.25 * load_years) + 40), last, symbols=[symbol],
        conn=conn,
    )  # fmt: skip
    info = data.query(
        """
        SELECT i.symbol, max(i.name) AS name, max(i.isin) AS isin, max(i.asset_type) AS asset_type,
               max(i.exchange) AS exchange, min(i.listed_on) AS listed_on,
               max(i.industry) AS industry,
               string_agg(DISTINCT nullif(i.series, ''), '/') AS series
        FROM instruments i WHERE i.market = %s AND i.symbol = %s GROUP BY i.symbol
        """,
        (m, symbol),
        conn,
    )
    if info.empty:
        return {"found": False}
    rank = data.query(
        "SELECT rank, avg_traded_value FROM v_universe_latest WHERE universe = %s AND symbol = %s",
        (f"{m}_LIQ", symbol),
        conn,
    )
    actions = data.query(
        "SELECT ex_date, kind, factor, subject FROM corporate_actions WHERE market = %s "
        "AND symbol = %s ORDER BY ex_date DESC LIMIT 50",
        (m, symbol),
        conn,
    )
    px = px.sort_values("trade_date").drop_duplicates("trade_date", keep="last")
    shown = px.loc[
        px["trade_date"] >= pd.Timestamp(last - dt.timedelta(days=int(365.25 * years) + 40))
    ]
    bars = []
    for r in shown.itertuples(index=False):
        f = r.adj_factor if pd.notna(r.adj_factor) else 1.0
        bars.append([
            r.trade_date.date().isoformat(),
            _clean(r.open * f if pd.notna(r.open) else None),
            _clean(r.high * f if pd.notna(r.high) else None),
            _clean(r.low * f if pd.notna(r.low) else None),
            _clean(r.adj_close),
            _clean(r.volume),
            _clean(getattr(r, "deliv_pct", None)),
            _clean(r.close),
        ])  # fmt: skip
    closes = px.set_index("trade_date")["adj_close"]
    year = closes.tail(252)
    vols = px["volume"].tail(20)
    turn = px["turnover"].tail(20) if "turnover" in px else pd.Series(dtype=float)
    bench = benchmark_series(conn, m, last - dt.timedelta(days=int(365.25 * 3.2)), last)
    stale = (last - px["trade_date"].iloc[-1].date()).days if len(px) else None
    return {
        "found": True,
        "info": records(info)[0],
        "last_session": last.isoformat(),
        "stale_days": stale,
        "liq_rank": _clean(rank["rank"].iloc[0]) if len(rank) else None,
        "bars": bars,
        "actions": records(actions),
        "results_dates": results_dates(conn, m, symbol, px, last, bench=bench, as_of=as_of),
        "stats": {
            "last": _clean(closes.iloc[-1]) if len(closes) else None,
            "chg_1d": _change(closes, 1),
            "chg_1m": _change(closes, 21),
            "chg_1y": _change(closes, 251),
            "high_52w": _clean(year.max()) if len(year) else None,
            "low_52w": _clean(year.min()) if len(year) else None,
            "avg_volume_20d": _clean(vols.mean()) if len(vols) else None,
            "avg_turnover_20d": _clean(turn.mean()) if len(turn) else None,
        },
        "performance": performance(conn, m, last, closes, bench),
        "risk": (rk := risk(closes, bench)),
        "liquidity": liquidity(px),
        "unusual": unusual_causes(conn, m, symbol, unusual_days(px, bench), px, as_of),
        "outlook": _jsonify(outlook.forecast(closes)) if len(closes) else {"ok": False},
        "market_view": _market_view(conn, m, rk.get("beta_1y")),
        "listing": _listing_chip(conn, m, symbol, px, closes, last),
    }


def _listing_chip(conn, m: str, symbol: str, px: pd.DataFrame, closes: pd.Series, last: dt.date) -> dict | None:
    """For a stock listed less than a year ago: sessions since listing, the high since listing (first 3 sessions left out), its
    kind and the lock-up dates ahead (the Stock page chip, new-listings spec section 8)."""
    if not len(px):
        return None
    listed = conn.execute("SELECT min(listed_on), max(listing_kind) FROM instruments WHERE market = %s AND symbol = %s", (m, symbol)).fetchone()
    start = pd.Timestamp(listed[0]) if listed and listed[0] else None
    own = px[px["trade_date"] >= start] if start is not None else px
    age = len(own)
    if age >= new_listings.NEW_AGE or age < 1:
        return None
    c = closes.loc[own["trade_date"]].dropna()
    hi = c.iloc[3:].max() if len(c) > 3 else None
    return {"age": age, "kind": listed[1] if listed else None, "high_since_listing": _clean(hi) if hi is not None else None,
            "near_high_l": _clean(c.iloc[-1] / max(hi, c.iloc[-1])) if hi is not None and len(c) else None,
            "lockups": _jsonify(new_listings.upcoming(conn, m, symbol, last - dt.timedelta(days=3), last + dt.timedelta(days=400))[:4])}


def _jsonify(v):
    if isinstance(v, dict):
        return {k: _jsonify(x) for k, x in v.items()}
    if isinstance(v, list | tuple):
        return [_jsonify(x) for x in v]
    return _clean(v)


# Look-back windows for "recent growth", as calendar offsets from the last session.
WINDOWS = [("1D", None), ("1W", 7), ("2W", 14), ("1M", 30), ("3M", 91), ("6M", 182),
           ("YTD", "ytd"), ("1Y", 365), ("3Y", 1096)]  # fmt: skip


def _base_index(index: pd.DatetimeIndex, last: dt.date, w) -> int | None:
    """Row whose close a window's return is measured from (the last close on or before
    the window start; for 1D the previous session)."""
    if not len(index):
        return None
    if w is None:
        return len(index) - 2 if len(index) > 1 else None
    start = (
        pd.Timestamp(last.year - 1, 12, 31)
        if w == "ytd"
        else pd.Timestamp(last) - pd.Timedelta(days=w)
    )
    i = int(index.searchsorted(start, side="right")) - 1
    return i if 0 <= i < len(index) - 1 else None


def _window_returns(conn, m: str, last: dt.date) -> pd.DataFrame:
    """Returns over each window for every stock in today's liquid universe (cached daily)."""

    def build():
        f = _market_frame(conn, m, last)
        if f.empty:
            return pd.DataFrame()
        wide = f.pivot_table(index="trade_date", columns="instrument_id", values="adj_close")
        members = f.loc[(f["trade_date"] == pd.Timestamp(last)) & f["in_universe"], "instrument_id"]
        wide = wide[[c for c in wide.columns if c in set(members)]]
        out = {}
        for label, w in WINDOWS:
            i = _base_index(wide.index, last, w)
            out[label] = wide.iloc[-1] / wide.iloc[i] - 1 if i is not None else np.nan
        return pd.DataFrame(out)

    return CACHE.get(("winret", m, last), build)


def performance(conn, m: str, last: dt.date, closes: pd.Series, bench: pd.Series) -> list[dict]:
    universe = _window_returns(conn, m, last)
    rows = []
    for label, w in WINDOWS:
        i = _base_index(closes.index, last, w)
        r = float(closes.iloc[-1] / closes.iloc[i] - 1) if i is not None else None
        j = _base_index(bench.index, last, w)
        b = float(bench.iloc[-1] / bench.iloc[j] - 1) if j is not None else None
        pct = None
        if r is not None and label in universe:
            u = universe[label].dropna()
            if len(u) >= 10:
                pct = float((u < r).mean())
        rows.append({
            "window": label, "since": _clean(closes.index[i]) if i is not None else None,
            "ret": r, "bench": b, "excess": None if r is None or b is None else r - b,
            "pctile": pct,
        })  # fmt: skip
    return rows


def risk(closes: pd.Series, bench: pd.Series) -> dict:
    r = closes.pct_change().dropna()
    y = r.tail(252)
    out = {
        "vol_20d": _clean(r.tail(20).std() * np.sqrt(252)) if len(r) >= 20 else None,
        "vol_1y": _clean(y.std() * np.sqrt(252)) if len(y) >= 120 else None,
        "beta_1y": None,
        "corr_1y": None,
        "max_dd_1y": None,
    }
    if len(y) >= 120 and len(bench) > 120:
        both = pd.concat([y, bench.pct_change()], axis=1, join="inner").dropna()
        if len(both) >= 100 and both.iloc[:, 1].var() > 0:
            cov = both.cov().iloc[0, 1]
            out["beta_1y"] = _clean(cov / both.iloc[:, 1].var())
            out["corr_1y"] = _clean(both.corr().iloc[0, 1])
    yc = closes.tail(253)
    if len(yc) > 20:
        out["max_dd_1y"] = _clean((yc / yc.cummax() - 1).min())
    return out


def liquidity(px: pd.DataFrame) -> dict:
    """Is money flowing in or out? Turnover against its own history, how much of it traded
    on up days, and (India) the value actually taken into delivery."""
    t = px.tail(260).copy()
    if t.empty:
        return {}
    turnover = t["turnover"].astype(float)
    turnover = turnover.where(turnover > 0, t["close"] * t["volume"])
    t["value"] = turnover
    prev20 = turnover.shift().rolling(20, min_periods=10).mean()
    last20, last120 = turnover.tail(20), turnover.tail(120)
    up = t["ret"].tail(20) > 0
    out = {
        "today": _clean(turnover.iloc[-1]),
        "vs_20d": _clean(turnover.iloc[-1] / prev20.iloc[-1]) if prev20.notna().iloc[-1] else None,
        "avg_20d": _clean(last20.mean()),
        "avg_120d": _clean(last120.mean()),
        "trend": _clean(last20.mean() / last120.mean() - 1) if len(last120) >= 60 else None,
        "up_share_20d": _clean(last20[up.to_numpy()].sum() / last20.sum())
        if last20.sum()
        else None,
        "series": [
            [d.date().isoformat(), _clean(v), _clean(a)]
            for d, v, a in zip(
                t["trade_date"].tail(120), turnover.tail(120), prev20.tail(120), strict=True
            )
        ],
    }
    if "deliv_pct" in t and t["deliv_pct"].notna().any():
        dv = turnover * t["deliv_pct"] / 100
        dp = t["deliv_pct"]
        out["deliv_today"] = _clean(dp.iloc[-1])
        out["deliv_avg_20d"] = _clean(dp.shift().tail(20).mean())
        out["deliv_value_20d"] = _clean(dv.tail(20).mean())
        out["deliv_value_trend"] = (
            _clean(dv.tail(20).mean() / dv.tail(120).mean() - 1)
            if dv.tail(120).count() >= 60
            else None
        )
    return out


def unusual_days(px: pd.DataFrame, bench: pd.Series, lookback: int = 130) -> list[dict]:
    """Recent sessions that moved far more than this stock usually does, or on very heavy
    volume: the days that most likely carried news."""
    t = px.tail(lookback + 60).set_index("trade_date")
    if len(t) < 40:
        return []
    br = bench.pct_change().reindex(t.index)
    ex = t["ret"] - br.fillna(0)
    sd = ex.shift().rolling(60, min_periods=30).std()
    vr = t["volume"] / t["volume"].shift().rolling(20, min_periods=10).mean()
    z = (ex / sd).tail(lookback)
    df = pd.DataFrame({"ret": t["ret"], "excess": ex, "z": z, "vol_ratio": vr}).tail(lookback)
    df = df.loc[(df["z"].abs() >= 2.5) | (df["vol_ratio"] >= 3)]
    df = df.reindex(df["z"].abs().sort_values(ascending=False).index).head(10)
    return [
        {"date": d.date().isoformat(), "ret": _clean(r.ret), "excess": _clean(r.excess),
         "z": _clean(r.z), "vol_ratio": _clean(r.vol_ratio)}
        for d, r in df.sort_index(ascending=False).iterrows()
    ]  # fmt: skip


def unusual_causes(conn, m: str, symbol: str, rows: list[dict], px: pd.DataFrame, as_of: dt.date | None = None, per_day: int = 2) -> list[dict]:
    """Adds `causes` to each unusual day: the results release and the stored news and filings that could have moved the price that session,
    i.e. published after the previous session's close and up to this session's close (market time). Read from what is stored, so a
    cause from months ago is found even when the live feed no longer lists it. Results first, then filings, then the other headlines."""
    if not rows:
        return rows
    tz, close_t = (live.IST, dt.time(15, 30)) if m == "IN" else (live.NY, dt.time(16, 0))
    days = sorted(pd.to_datetime(px["trade_date"]).dt.date.unique())
    first = pd.Timestamp(min(r["date"] for r in rows)).date() - dt.timedelta(days=7)
    news = conn.execute(
        "SELECT published_at, headline, url, source, kind FROM news_items WHERE market = %s AND symbol = %s AND published_at >= %s ORDER BY published_at",
        (m, symbol, dt.datetime.combine(first, dt.time(), tzinfo=dt.UTC))).fetchall()  # fmt: skip
    qt, _ev = _results_quarter_table(conn, m, symbol, as_of)
    released = {pd.Timestamp(r.filing_date).date(): (pd.Timestamp(r.period_end).date(), bool(r.date_real)) for r in qt.itertuples()} if len(qt) else {}
    rank = {"results": 0, "filing": 1}
    for r in rows:
        d = dt.date.fromisoformat(r["date"])
        prev = max((x for x in days if x < d), default=d - dt.timedelta(days=1))
        lo = dt.datetime.combine(prev, close_t, tzinfo=tz)
        hi = dt.datetime.combine(d, close_t, tzinfo=tz)
        causes = []
        for rel, (pe, real) in released.items():
            # a release on the day (before the close) or after the previous close moves this session
            if prev <= rel <= d and real:
                causes.append({"kind": "results", "text": f"Quarterly results for {pe:%b %Y} released on {rel:%d %b}", "time": rel.isoformat(), "url": None})
        for t, headline, url, source, kind in news:
            t = t if t.tzinfo else t.replace(tzinfo=dt.UTC)
            if lo < t.astimezone(tz) <= hi:
                causes.append({"kind": kind or "news", "text": headline, "url": url, "time": t.astimezone(tz).isoformat(timespec="minutes"), "source": source})
        causes.sort(key=lambda c: (rank.get(c["kind"], 2), c["time"]))
        r["causes"] = causes[:per_day]
    return rows


def news_with_reaction(conn, m: str, symbol: str, items: list[dict]) -> list[dict]:
    """Attach the market's reaction to each item: the stock's move vs the benchmark on the
    first session that could react (after-hours items move the next session)."""
    if not items:
        return items
    last = last_session(conn, m) or dt.date.today()
    px = data.prices(m, last - dt.timedelta(days=220), last, symbols=[symbol], conn=conn)
    if px.empty:
        return items
    px = px.sort_values("trade_date").drop_duplicates("trade_date", keep="last")
    bench = benchmark_series(conn, m, last - dt.timedelta(days=230), last)
    s = px.set_index("trade_date")
    br = bench.pct_change().reindex(s.index)
    vr = s["volume"] / s["volume"].shift().rolling(20, min_periods=10).mean()
    tz, close_t = (live.IST, dt.time(15, 30)) if m == "IN" else (live.NY, dt.time(16, 0))
    out = []
    for it in items:
        t = dt.datetime.fromisoformat(it["time"]).astimezone(tz)
        day = pd.Timestamp(t.date() + dt.timedelta(days=1) if t.time() >= close_t else t.date())
        i = s.index.searchsorted(day)
        r = None
        if i < len(s):
            d = s.index[i]
            ret = s["ret"].iloc[i]
            r = {"date": d.date().isoformat(), "ret": _clean(ret),
                 "excess": _clean(ret - br.iloc[i]) if pd.notna(br.iloc[i]) else None,
                 "vol_ratio": _clean(vr.iloc[i])}  # fmt: skip
        out.append({**it, "local_time": t.strftime("%Y-%m-%d %H:%M"), "reaction": r})
    return out


def _research_frame(conn, m: str, years: int) -> pd.DataFrame:
    last = last_session(conn, m)

    def build():
        start = last - dt.timedelta(days=365 * years)
        px = data.prices(m, start, last, universe=f"{m}_LIQ", history_days=400, conn=conn)
        return check.features(px) if len(px) else px

    return CACHE.get(("research", m, years, last), build)


MIN_EVENTS = 30  # below this the luck band (and any average) is mostly noise
HZ = {5: "1 week", 10: "2 weeks", 20: "1 month", 60: "3 months"}


class NoData(Exception):
    """Raised when a page has nothing to show; carries a hint for fixing it."""

    def __init__(self, message: str, hint: str | None = None, run: dict | None = None):
        super().__init__(message)
        self.message, self.hint, self.run = message, hint, run  # `run`: what the page's Run button queues (a stored study that has not been run)


def _events(u: pd.DataFrame, day_no: pd.Series, vol: float, deliv: float | None, horizon: int):
    mask = u["breakout"] & (u["vol_ratio"] >= vol)
    after_vol = int(mask.sum())
    if deliv is not None and "deliv_change" in u:
        mask &= u["deliv_change"] >= deliv
    raw = u.loc[mask]
    return after_vol, raw, check.one_per_window(raw, day_no, horizon)


def event_study(
    conn, m: str, years: int = 3, vol: float = 2.0, horizon: int = 20, deliv: float | None = None
) -> dict:
    if last_session(conn, m) is None:
        raise NoData(
            f"No {MKT_NAME[m]} prices in the database yet.",
            "Run the backfill first: " + ("jineeei nse-eod --from 2021-01-01" if m == "IN"
                                          else "jineeei us-eod --from 2016-01-01"),
        )  # fmt: skip
    f = _research_frame(conn, m, years)
    if f.empty or not f["in_universe"].any():
        raise NoData(
            f"No {m}_LIQ liquid-universe snapshots for this period.",
            "Build them with: jineeei universe (Data page → Rebuild recent universes).",
        )
    if m != "IN":
        deliv = None  # delivery data exists only for NSE
    g = f.groupby("instrument_id", sort=False)
    f = f.assign(fwd=(g["adj_close"].shift(-horizon) / f["adj_close"] - 1).clip(-0.9, 2.0))
    u = f.loc[f["in_universe"] & f["fwd"].notna()].copy()
    if u.empty:
        raise NoData(
            f"No stock-days with a complete {HZ.get(horizon, f'{horizon}-day')} outcome yet.",
            "Choose a shorter holding period or a longer history.",
        )
    u["excess"] = u["fwd"] - u.groupby("trade_date")["fwd"].transform("mean")
    day_no = f["trade_date"].rank(method="dense")
    after_vol, raw, ev = _events(u, day_no, vol, deliv, horizon)
    hz = HZ.get(horizon, f"{horizon} days")
    funnel = [
        {"step": f"Liquid stock-days with a known {hz} outcome", "n": len(u)},
        {"step": "closed at a 52-week high", "n": int(u["breakout"].sum())},
        {"step": f"…on volume ≥ {vol:g}× the 20-day average", "n": after_vol},
    ]
    if deliv is not None:
        funnel.append({"step": f"…with delivery ≥ {deliv:+g} pts vs its 20-day average",
                       "n": len(raw)})  # fmt: skip
    funnel.append({"step": "events (first signal per stock per holding window)", "n": len(ev)})
    out = {
        "market": m,
        "window": [_clean(u["trade_date"].min()), _clean(u["trade_date"].max())],
        "days": int(u["trade_date"].nunique()),
        "signals": len(raw),
        "events": len(ev),
        "min_events": MIN_EVENTS,
        "funnel": funnel,
        "params": {"years": years, "vol": vol, "horizon": horizon, "deliv": deliv},
        "warnings": [],
    }
    if len(ev) < MIN_EVENTS:
        return out | {
            "status": "too_few",
            "note": f"Too few events for statistics ({len(ev)} of the {MIN_EVENTS} needed).",
            "suggestions": _suggestions(u, day_no, years, vol, deliv, horizon, len(ev)),
        }
    placebo = check.matched_placebo(u, ev)
    lo, hi = np.percentile(placebo, [2.5, 97.5])
    excess = float(ev["excess"].mean())
    by_year = ev.groupby(ev["trade_date"].dt.year)["excess"].agg(["count", "mean"])
    if len(ev) < 100:
        out["warnings"].append(
            f"Small sample ({len(ev)} events): the luck band is wide and one or two big winners "
            "can carry the average. Treat the result as a hint, not evidence."
        )
    if years <= 1:
        out["warnings"].append("One year of history covers a single market mood; check 3y or 5y.")
    if len(by_year) >= 2:
        signs = np.sign(by_year["mean"])
        if excess > 0 and (signs < 0).sum() >= max(1, len(by_year) // 2):
            out["warnings"].append(
                "The average is positive but half or more of the years are negative: the "
                "result depends on a few periods."
            )
    edges = np.linspace(-0.3, 0.3, 25)
    hist, _ = np.histogram(ev["excess"].clip(-0.3, 0.3), bins=edges)
    recent = ev.sort_values("trade_date", ascending=False).head(15)
    return out | {
        "status": "ok",
        "mean_fwd": float(ev["fwd"].mean()),
        "median_fwd": float(ev["fwd"].median()),
        "excess": excess,
        "beat_rate": float((ev["excess"] > 0).mean()),
        "placebo": [float(lo), float(hi)],
        "verdict": "inside" if lo <= excess <= hi else "outside",
        "by_year": [
            {"year": int(y), "n": int(r["count"]), "excess": float(r["mean"])}
            for y, r in by_year.iterrows()
        ],
        "hist": {"edges": [float(e) for e in edges], "counts": [int(c) for c in hist]},
        "recent": records(recent, ["trade_date", "symbol", "close", "vol_ratio", "fwd", "excess"]),
    }


def _suggestions(u, day_no, years, vol, deliv, horizon, events) -> list[dict]:
    """One-knob changes that would give enough events, each with its real event count."""
    tries = []
    if deliv is not None:
        for d in (None, 0.0, 5.0, 10.0):
            if d is None or d < deliv:
                tries.append(({"deliv": d}, "no delivery filter" if d is None
                              else f"delivery ≥ {d:+g} pts"))  # fmt: skip
    for v in (1.5, 2.0, 2.5, 3.0):
        if v < vol:
            tries.append(({"vol": v}, f"volume ≥ {v:g}×"))
    for h in (5, 10):
        if h < horizon:
            tries.append(({"horizon": h}, f"hold {HZ[h]}"))
    out = []
    for change, label in tries:
        p = {"vol": vol, "deliv": deliv, "horizon": horizon} | change
        _, _, ev = _events(u, day_no, p["vol"], p["deliv"], p["horizon"])
        out.append({"label": label, "change": change, "events": len(ev)})
    combo = {"vol": min(vol, 2.0), "deliv": None}
    if (combo["vol"], combo["deliv"]) != (vol, deliv) and sum(
        (combo["vol"] != vol, combo["deliv"] != deliv)
    ) > 1:
        _, _, ev = _events(u, day_no, combo["vol"], None, horizon)
        out.append({"label": "volume ≥ 2× and no delivery filter", "change": combo,
                    "events": len(ev)})  # fmt: skip
    for y in (3, 5):
        if y > years:
            est = round(events * y / years)
            out.append({"label": f"{y} years of history", "change": {"years": y},
                        "events": est, "estimate": True})  # fmt: skip
    # enough events first, smallest loosening first among those
    out.sort(key=lambda s: (s["events"] < MIN_EVENTS,
                            s["events"] if s["events"] >= MIN_EVENTS else -s["events"]))  # fmt: skip
    return out[:6]


def _market_view(conn, m: str, beta) -> list[dict]:
    """The drift the market-direction model adds to this stock's range (only horizons where a model beat luck)."""
    from ..research import market_direction

    try:
        return _jsonify(market_direction.stock_view(market_direction.latest(conn, m), beta))
    except Exception:  # noqa: BLE001 - the range must still show if the market view can't be read
        conn.rollback()
        return []


def market_direction_view(conn, m: str) -> dict:
    """The latest stored market-direction run (made by `jineeei market-direction`; too slow for a request)."""
    from ..research import market_direction

    r = market_direction.latest(conn, m)
    if r is None:
        raise NoData(
            f"Market direction hasn't been run for {MKT_NAME[m]} yet.",
            f"Run it on the server: jineeei market-direction --market {m}",
        )
    return _jsonify(r)


def swing_page(conn) -> dict:
    """The Swing desk: every watchlist stock with today's zone (computed on the latest stored closes)."""
    from ..research import resolver, swing

    rows = []
    for w in swing.list_watch(conn):
        c = swing._close(conn, w["market"], w["symbol"], days=90)
        item = {k: w[k] for k in ("id", "market", "symbol", "sell_up", "rebuy_down", "mode", "max_hold", "stop", "max_out",
                                  "state", "ref_price", "state_since", "note", *swing.RANGE_COLS)}  # fmt: skip
        if len(c) >= 2:
            z = swing.zone(w, c)
            z["warnings"] = swing.warnings_for(conn, w["market"], w["symbol"], z["as_of"], z["signal"])
            item["signal"] = {k: z[k] for k in ("signal", "reason", "price", "trigger_price", "as_of", "warnings")}
        else:
            item["signal"] = None
        item["decision"] = resolver.resolve_swing(item)
        rows.append(item)
    return _jsonify({"watch": rows})


def range_finder_view(conn, m: str) -> dict:
    """The latest stored Range finder list (made by `jineeei range-finder` and every night); the screen reads thousands of closes, so not per request."""
    from ..research import range_finder

    r = range_finder.latest(conn, "live", m)
    if r is None:
        raise NoData(
            f"The Range finder hasn't been run for {MKT_NAME[m]} yet.",
            f"Run it on the server: jineeei range-finder --market {m}",
        )
    return _jsonify(r)


def range_finder_why_view(conn, m: str, symbol: str) -> dict:
    """Why a stock is, or is not, on the Range finder list (computed now on the latest stored closes: a few seconds)."""
    from ..research import range_finder

    return _jsonify(range_finder.why(conn, m, symbol))


def range_finder_study_view(conn, m: str) -> dict:
    from ..research import range_finder

    r = range_finder.latest(conn, "study", m)
    if r is None:
        raise NoData(
            f"The Range finder study hasn't been run for {MKT_NAME[m]} yet.",
            f"Run it on the server: jineeei range-finder --market {m} --study",
        )
    return _jsonify(r)


def swing_study_view(conn, m: str, symbol: str, owner: dict) -> dict:
    from ..research import swing

    c = swing._close(conn, m, symbol.upper())
    if c.empty:
        raise KeyError(symbol)
    return _jsonify(swing.study(c, m, owner))


def swing_record_view(conn, m: str | None) -> dict:
    from ..research import swing

    return _jsonify({"rows": swing.record(conn, m)})


def verdicts_view(conn, m: str) -> dict:
    """The verdict board: the newest good row per study and lane (made by `jineeei verdicts`; the studies are far too slow for a request)."""
    from ..research import verdicts

    return _jsonify(verdicts.board(conn, m))


def observe_view(conn, m: str) -> dict:
    """The Observation tracker's latest stored analysis (made nightly by `jineeei observe`) and its row counts."""
    from ..research import observe, observe_stats

    r = observe_stats.latest(conn, m)
    if r is None:
        raise NoData(
            f"The Observation tracker has no analysis for {MKT_NAME[m]} yet.",
            f"Run it on the server: jineeei observe --market {m} --backfill",
        )
    return _jsonify(r | {"counts": observe.counts(conn, m)})


def exit_study_view(conn, m: str) -> dict:
    """The latest stored Exit study run (made by `jineeei exit-study`; too slow to run inside a request)."""
    from ..research import exit_study

    r = exit_study.latest(conn, m)
    if r is None:
        raise NoData(
            f"The Exit study hasn't been run for {MKT_NAME[m]} yet.",
            f"Run it on the server: jineeei exit-study --market {m}",
        )
    return _jsonify(r)


def pullback_view(conn, m: str, source: str = "strong") -> dict:
    """The latest stored "half pullback after a strong results jump" run (made by `jineeei pullback`; the exit engine replays every trade,
    too slow for a request). `source`: "strong" (the Strong-results rule's quarters) or "results" (any strong results jump)."""
    from ..research import pullback

    if source not in pullback.SOURCES:
        raise NoData("Unknown source for the pullback study.", "Use strong or results.")
    r = pullback.latest(conn, m, source)
    if r is None:
        raise NoData(f"The half-pullback study hasn't been run for {MKT_NAME[m]} yet.",
                     f"Run it on the server: jineeei pullback --market {m}")  # fmt: skip
    return _jsonify(r)


def eve_rally_view(conn, m: str) -> dict:
    """The latest stored "Rally the day before results" run (made by `jineeei eve-rally`)."""
    from ..research import eve_rally

    r = eve_rally.latest(conn, m)
    if r is None:
        hint = f"Run it on the server: jineeei eve-rally --market {m}"
        if m == "US":
            hint += " (after jineeei us-events, which stores the SEC filing times)"
        raise NoData(f"The eve-of-results study hasn't been run for {MKT_NAME[m]} yet.", hint)
    return _jsonify(r)


def low_break_view(conn, m: str) -> dict:
    """The latest stored "52-week-low break" run (made by `jineeei low-break`)."""
    from ..research import low_break

    r = low_break.latest(conn, m)
    if r is None:
        raise NoData(f"The 52-week-low break study hasn't been run for {MKT_NAME[m]} yet.", f"Run it on the server: jineeei low-break --market {m}")
    return _jsonify(r)


def news_catalysts_view(conn, m: str) -> dict:
    """Markets page: "Tomorrow's catalysts" (built from the stored news items each time it is asked, nothing is stored) and today's intraday paper entries."""
    from ..research import news_catalyst, news_watch

    card = news_catalyst.build(conn, m)
    card["intraday"] = news_watch.record(conn, 30) if m == "IN" else None
    return _jsonify(card)


def catalyst_intraday_view(conn, m: str) -> dict:
    """Paper test page: the catalyst-intraday paper test (owner's rule): record per variant, the control and the baseline, the review, the latest frozen list."""
    from ..research import catalyst_intraday as ci

    if m != "IN":
        raise NoData("The catalyst-intraday paper test is India only.", "")
    out = ci.record(conn) | {"latest": ci.latest_list(conn)}
    if not out["lists"]:
        raise NoData("No catalyst-intraday list has been frozen yet.", "The first list is frozen at 09:10 IST on the next session (jineeei catalyst-intraday-freeze --market IN).")
    return _jsonify(out)


def catalyst_intraday_refresh(conn, m: str) -> dict:
    """Paper test page, Refresh: scores the finished sessions again from the latest stored prices and returns the page's view (no Telegram)."""
    from ..research import catalyst_intraday as ci

    if m != "IN":
        raise NoData("The catalyst-intraday paper test is India only.", "")
    done = ci.refresh(conn)
    return _jsonify({"refresh": done} | catalyst_intraday_view(conn, m))


def ml_challengers_view(conn, m: str) -> dict:
    """Recommended page, lane "Before the rally": the latest report-only run of the tabular challengers (TabICL, TabPFN) per horizon.
    Nothing here feeds a pick; an empty `runs` just means `jineeei ml-challengers` has not been run."""
    from ..research import challengers

    latest = challengers.latest(conn, m)
    return _jsonify({"market": m, "report_only": True, "headline": challengers.HEADLINE, "names": challengers.NAMES,
                     "runs": [latest[h] for h in sorted(latest, reverse=True)]})  # fmt: skip


def movers_explained_view(conn, m: str) -> dict:
    """Markets page: the latest "Movers explained" (made after the close by `jineeei movers-explained`)."""
    from ..research import movers_explained

    r = movers_explained.latest(conn, m)
    if not r.get("as_of"):
        raise NoData(f"No movers have been explained for {MKT_NAME[m]} yet.", f"Run it on the server: jineeei movers-explained --market {m}")
    return _jsonify(r)


def news_study_view(conn, m: str) -> dict:
    """The latest stored news-catalyst studies: the backlog's read / to-read progress, gap and tradable variants, day-1 intraday on daily bars, the minute-bar
    rules, and the paper record."""
    from ..research import news_study, news_watch

    out = {"study": news_study.latest(conn, m, "study"), "intraday": news_study.latest(conn, m, "intraday"), "minute": news_study.latest(conn, m, "minute"),
           "progress": news_study.latest(conn, m, "progress"), "paper": news_watch.record(conn, 90) if m == "IN" else None}  # fmt: skip
    out["paper_text"] = news_watch.record_text(out["paper"]) if out["paper"] else None
    if not any(out[k] for k in ("study", "intraday", "minute", "progress")):
        raise NoData(f"The news-catalyst studies haven't been run for {MKT_NAME[m]} yet.", f"Run it on the server: jineeei news-study --market {m}")
    return _jsonify(out)


def intraday_study_view(conn, m: str) -> dict:
    """The latest stored intraday study on Tomorrow's catalysts (made by `jineeei intraday-study`; the page never computes it)."""
    from ..research import intraday_study

    r = intraday_study.latest(conn, m)
    if r is None:
        raise NoData(f"The intraday study hasn't been run for {MKT_NAME[m]} yet.", f"Run it on the server: jineeei intraday-study --market {m}")
    return _jsonify(r)


def advice_scorecard_view(conn, m: str) -> dict:
    """Trades / Holdings page: what the price did after every exit advice, per rule. Reads the result stored by the nightly run
    (or `jineeei advice-scorecard --store`); the page never computes it."""
    from ..research import advice_scorecard

    r = advice_scorecard.stored(conn, m)
    if r is None:
        raise NoData(f"The advice scorecard hasn't been stored for {MKT_NAME[m]} yet.", f"It is stored every night after the trades step; or run: jineeei advice-scorecard --market {m} --store")
    return _jsonify(r)


def news_reader_view(conn, model: str | None = None) -> dict:
    """The News reader tab: labels and accuracy per model, plus the next label to spot-check."""
    from ..research import news_reader

    out = news_reader.summary(conn)
    out["types"] = out["types"]
    out["all_types"] = news_reader.TYPES
    out["next"] = (news_reader.next_to_check(conn, model or None, 1) or [None])[0]
    return _jsonify(out)


def stock_ranking(conn, m: str, symbol: str) -> dict:
    """Where one stock stands in every ranking the system keeps: Marks, each Movers rule (ranked only when the stock
    satisfies it today), the models (LightGBM and the others) and the ensemble, the Recommended pool sources, the
    Evaluator and the paper lists. Stored data only; nothing is recomputed."""
    from ..research import features

    paper.float_numeric(conn)
    rule_cols = [c for k in features.RULE_NAMES for c in (f"rule_{k}", f"rule_{k}_rank")]
    cols = ["as_of", "close", "marks_total", "marks_coverage", "marks_rank", *rule_cols]
    rows = conn.execute(
        f"SELECT {', '.join(cols)} FROM features_daily WHERE market = %s AND symbol = %s ORDER BY as_of DESC LIMIT 6",
        (m, symbol)).fetchall()  # fmt: skip
    if not rows:
        raise NoData(f"{symbol} has no stored ranking data.",
                     "Rankings cover the liquid universe and come from the nightly feature build (jineeei features).")  # fmt: skip
    now, then = dict(zip(cols, rows[0], strict=True)), (dict(zip(cols, rows[-1], strict=True)) if len(rows) > 1 else None)
    as_of = now["as_of"]
    counts = conn.execute(
        "SELECT count(*), count(marks_rank), " + ", ".join(f"count(rule_{k})" for k in features.RULE_NAMES)
        + " FROM features_daily WHERE market = %s AND as_of = %s", (m, as_of)).fetchone()  # fmt: skip
    universe = int(counts[0])
    algos = []

    def add(key, label, kind, rank, of, score, prev, about=None, avoid=False):
        algos.append({"key": key, "label": label, "kind": kind, "rank": rank, "of": of, "score": score, "prev_rank": prev,
                      "pct": None if rank is None or not of else 100.0 * (1 - (rank - 1) / of), "about": about, "avoid": avoid,
                      "satisfied": rank is not None})  # fmt: skip

    add("marks_default", "Marks (default weights)", "marks", now["marks_rank"], int(counts[1]), now["marks_total"],
        then and then["marks_rank"], "Percentile marks across valuation, results, momentum, news and more.")  # fmt: skip
    for i, k in enumerate(features.RULE_NAMES):
        meta = movers.RULES.get(k, {})
        add(f"movers_{k}", meta.get("label", k), "rule", now[f"rule_{k}_rank"], int(counts[2 + i]), now[f"rule_{k}"],
            then and then[f"rule_{k}_rank"], meta.get("why"), bool(meta.get("avoid")))  # fmt: skip
    # the models: stored top-50 lists, and the last pool run's full-universe percentiles for pool stocks
    models: list[dict] = []
    sig = conn.execute(
        "SELECT DISTINCT ON (signal) signal, as_of, rank, score FROM signals_daily WHERE market = %s AND symbol = %s "
        "AND signal LIKE 'ml\\_%%' ORDER BY signal, as_of DESC", (m, symbol)).fetchall()  # fmt: skip
    top_as_of = dict(conn.execute("SELECT signal, max(as_of) FROM signals_daily WHERE market = %s AND signal LIKE 'ml\\_%%' GROUP BY signal", (m,)).fetchall())  # fmt: skip
    run = conn.execute("SELECT as_of, created_at, picks, top FROM pool_runs WHERE market = %s ORDER BY created_at DESC LIMIT 1", (m,)).fetchone()  # fmt: skip
    pick = next((p for p in (run[2] if run else []) if p.get("symbol") == symbol and p.get("scored")), None)
    topi = next((i for i, p in enumerate(run[3] if run else []) if p.get("symbol") == symbol), None)
    ens = None
    if pick:
        ens = {"pct": pick["ensemble_pct"], "agree": pick.get("agree"), "voters": pick.get("voters"), "chosen": bool(pick.get("chosen")),
               "why": pick.get("why"), "source": "pool", "rank_in_top": None if topi is None else topi + 1}  # fmt: skip
        for name, pct in (pick.get("pct") or {}).items():
            models.append({"key": name, "pct": 100.0 * pct, "p": (pick.get("p") or {}).get(name), "top50": None})
    elif run and topi is not None:
        t = run[3][topi]
        ens = {"pct": t["ensemble_pct"], "agree": t.get("agree"), "voters": t.get("voters"), "chosen": False, "why": t.get("why"),
               "source": "top", "rank_in_top": topi + 1}  # fmt: skip
        for name, pv in (t.get("p") or {}).items():
            models.append({"key": name, "pct": None, "p": pv, "top50": None})
    stored = {r[0]: r for r in sig}
    for name, r in stored.items():
        k = name.removeprefix("ml_")
        if k == "ensemble":
            continue
        entry = next((x for x in models if x["key"] == k), None)
        if entry is None:
            # the 2-week return model's score is an expected return, not a chance of +10%: it goes in its own field and column
            val = float(r[3]) if r[3] is not None else None
            entry = ({"key": k, "pct": None, "p": None, "expected": val, "top50": None} if k == "returns"
                     else {"key": k, "pct": None, "p": val, "top50": None})  # fmt: skip
            models.append(entry)
        entry["top50"] = {"rank": r[2], "as_of": r[1], "current": top_as_of.get(name) == r[1]}
    if "ml_ensemble" in stored:
        r = stored["ml_ensemble"]
        ens = (ens or {"pct": None, "agree": None, "voters": None, "chosen": False, "why": None, "source": "signals", "rank_in_top": None}) | {
            "top50": {"rank": r[2], "as_of": r[1], "current": top_as_of.get("ml_ensemble") == r[1]}}  # fmt: skip
    if ens is not None and (ens.get("agree") is None or ens.get("voters") is None):
        # the stored ensemble row carries no vote: count it from the models that scored this stock (top fifth = agrees); none scored = not stored
        voted = [x["pct"] for x in models if x.get("pct") is not None and x["key"] != "returns"]
        ens["agree"], ens["voters"] = (sum(v >= 80 for v in voted), len(voted)) if voted else (None, None)
    memberships = conn.execute(
        "SELECT source, detail, rank, added_on, note FROM recommended_pool WHERE market = %s AND symbol = %s AND removed_at IS NULL "
        "AND added_on >= %s ORDER BY added_on DESC, source, detail", (m, symbol, as_of - dt.timedelta(days=pool.ACTIVE_DAYS))).fetchall()  # fmt: skip
    ev = conn.execute(
        "SELECT as_of, verdict, mark, n_red, n_amber, n_support, n_unknown, created_at FROM evaluations WHERE market = %s AND symbol = %s "
        "ORDER BY created_at DESC LIMIT 1", (m, symbol)).fetchone()  # fmt: skip
    lists = conn.execute(
        "SELECT b.signal_date, b.label, b.source, p.rules, p.owner_pick FROM paper_picks p JOIN paper_batches b ON b.market = p.market "
        "AND b.signal_date = p.signal_date AND b.list_key = p.list_key WHERE p.market = %s AND p.symbol = %s AND p.kind = 'algo' "
        "ORDER BY b.signal_date DESC, b.label LIMIT 12", (m, symbol)).fetchall()  # fmt: skip
    in_top = sum(1 for a in algos if a["pct"] is not None and a["pct"] >= 90 and not a["avoid"])
    return _jsonify({
        "symbol": symbol, "as_of": as_of, "universe": universe, "algos": algos, "models": models, "ensemble": ens,
        "run_as_of": run[0] if run else None, "in_top_decile": in_top,
        "rule_labels": {k: v.get("label", k) for k, v in movers.RULES.items()},
        "satisfied": sum(1 for a in algos if a["kind"] == "rule" and a["satisfied"] and not a["avoid"]),
        "pool": [{"source": r[0], "detail": r[1], "rank": r[2], "added_on": r[3], "note": r[4]} for r in memberships],
        "evaluation": ev and {"as_of": ev[0], "verdict": ev[1], "mark": ev[2], "reds": ev[3], "cautions": ev[4], "supports": ev[5],
                              "unknown": ev[6], "at": ev[7]},
        "lists": [{"signal_date": r[0], "label": r[1], "source": r[2], "rules": r[3], "owner_pick": bool(r[4])} for r in lists],
    })


def movers_study(
    conn,
    m: str,
    years: int = 5,
    target: float = 0.10,
    stop: float = 0.05,
    top: int = 5,
    horizon: int = 20,
    exit_before: bool = False,
) -> dict:
    """The Movers study (research/movers.py) on the liquid universe, cached per trading day."""
    last = last_session(conn, m)
    if last is None:
        raise NoData(
            f"No {MKT_NAME[m]} prices in the database yet.",
            "Run the backfill first: " + ("jineeei nse-eod --from 2021-01-01" if m == "IN"
                                          else "jineeei us-eod --from 2016-01-01"),
        )  # fmt: skip
    p = movers.Params(
        target=target, stop=stop, top=top, horizon=horizon, exit_before_event=exit_before
    )

    def build():
        start = last - dt.timedelta(days=365 * years)
        px = data.prices(m, start, last, universe=f"{m}_LIQ", history_days=400, conn=conn)
        if px.empty or not px["in_universe"].any():
            raise NoData(
                f"No {m}_LIQ liquid-universe snapshots for this period.",
                "Build them with: jineeei universe (Data page → Rebuild recent universes).",
            )
        events, sectors = movers.inputs(conn, m, start - dt.timedelta(days=400), last)
        return movers.study(px, m, p, events, sectors)

    r = CACHE.get(("movers", m, years, target, stop, top, horizon, exit_before, last), build)
    if not r.get("ok"):
        raise NoData(r.get("reason", "Not enough history for the movers study."),
                     "Choose a longer history or a shorter holding period.")  # fmt: skip
    g = goals().get("goal", {})
    lo, hi = g.get("annual_return_low"), g.get("annual_return_high")
    need = {"annual": [lo, hi], "monthly": [movers.needed_per_month(lo) if lo else None,
                                            movers.needed_per_month(hi) if hi else None]}  # fmt: skip
    return _jsonify(r | {"years": years, "needed": need, "min_trades": movers.MIN_TRADES})


def entry_timing_study(conn, m: str, years: int = 5, target: float = 0.10, stop: float = 0.05, top: int = 5,
                       horizon: int = 20) -> dict:  # fmt: skip
    """Hub phase B: the Entry timing study (research/entry_timing.py), cached per trading day. Only a proposal."""
    last = last_session(conn, m)
    if last is None:
        raise NoData(f"No {MKT_NAME[m]} prices in the database yet.", "Run the price backfill first.")
    p = movers.Params(target=target, stop=stop, top=top, horizon=horizon, step=3)

    def build():
        return entry_timing.run(conn, m, years=years, p=p)

    r = CACHE.get(("entry_timing", m, years, target, stop, top, horizon, last), build)
    if not r.get("ok"):
        raise NoData(r.get("reason", "Not enough history for the entry timing study."),
                     "Choose a longer history or a shorter holding period.")  # fmt: skip
    return _jsonify(r | {"years": years})


def pe_vs_peers(conn, m: str, as_of: dt.date) -> dict[str, dict]:
    """Per stock, from the marks computed on (or just before) `as_of`: its P/E, the median P/E
    of its peer group (profitable peers in the same liquid universe), and the marks' 0-100
    'P/E vs peers' score (higher = cheaper than peers; loss-making = 0)."""
    day = conn.execute("SELECT max(as_of) FROM marks_daily WHERE market = %s AND as_of <= %s",
                       (m, as_of)).fetchone()[0]  # fmt: skip
    if day is None:  # no marks that early: use the oldest available
        day = conn.execute("SELECT min(as_of) FROM marks_daily WHERE market = %s", (m,)).fetchone()[
            0
        ]
    if day is None:
        return {}
    rows = conn.execute(
        "SELECT symbol, components FROM marks_daily WHERE market = %s AND as_of = %s", (m, day)
    ).fetchall()
    df = pd.DataFrame([{
        "symbol": sym, "pe": (c.get("detail") or {}).get("pe"),
        "group": (c.get("detail") or {}).get("peer_group"),
        "loss": bool((c.get("detail") or {}).get("loss_making")),
        "estimated": bool((c.get("detail") or {}).get("pe_estimated")),
        "manual": bool((c.get("detail") or {}).get("pe_manual")),
        "score": (c.get("scores") or {}).get("valuation"),
    } for sym, c in rows])  # fmt: skip
    if df.empty:
        return {}
    df["pe"] = pd.to_numeric(df["pe"], errors="coerce")
    ok = df[(df["pe"] > 0) & ~df["loss"]]
    med = ok.groupby("group")["pe"].median()
    cnt = ok.groupby("group")["pe"].size()
    out = {}
    for r in df.itertuples():
        pe = None if pd.isna(r.pe) or r.loss else float(r.pe)
        pm = med.get(r.group)
        out[r.symbol] = {
            "pe": pe, "peer_median": None if pm is None or pd.isna(pm) else float(pm),
            "peers": int(cnt.get(r.group, 0)), "group": r.group, "loss": r.loss,
            "estimated": r.estimated, "manual": r.manual,
            "score": None if r.score is None or pd.isna(r.score) else float(r.score),
            "as_of": day,
        }  # fmt: skip
    return out


def paper_view(conn, m: str, signal_date: dt.date | None = None, key: str | None = None) -> dict:
    """Next-buy lists (algo picks + the owner's subset) and the paper-trade record."""
    last = last_session(conn, m)
    if last is None:
        raise NoData(f"No {MKT_NAME[m]} prices in the database yet.", "Run the backfill first.")
    lists = [{"signal_date": d, "list_key": k, "label": lb, "source": src}
             for d, k, lb, src in conn.execute(
                 "SELECT signal_date, list_key, label, source FROM paper_batches WHERE market = %s "
                 "ORDER BY signal_date DESC, (list_key = 'weekly') DESC, list_key", (m,))]  # fmt: skip
    sel = None
    if signal_date:
        sel = next((x for x in lists if x["signal_date"] == signal_date
                    and (key is None or x["list_key"] == key)), None)  # fmt: skip
    sel = sel or (lists[0] if lists else None)
    detail = paper.batch_detail(conn, m, sel["signal_date"], sel["list_key"]) if sel else None
    rules = {k: {"label": v["label"], "why": v["why"]} for k, v in movers.RULES.items()}
    rules["recommended"] = {"label": "Recommended stocks (models)",
                            "why": "Chosen by the models on the Recommended page: ranked top by the ensemble of models."}  # fmt: skip
    if detail:
        b = detail["batch"]
        for r in detail["picks"]:
            c = r.get("signal_close")
            r["target_price"] = c * (1 + b["target"]) if c else None
            r["stop_price"] = c * (1 - b["stop"]) if c and b["stop"] else None
        val = pe_vs_peers(conn, m, sel["signal_date"])
        for r in detail["picks"]:
            r["valuation"] = val.get(r["symbol"])
    weekly_today = any(x["signal_date"] == last and x["list_key"] == paper.WEEKLY for x in lists)
    nxt = paper.next_session(conn, m, last)
    stale = paper.now_utc() >= paper.opens_at(m, nxt)  # the last close's buying open has passed
    return _jsonify({
        "market": m, "last_session": last, "next_session": nxt, "stale": stale,
        "can_create": not weekly_today and not stale, "week_end": paper.week_end(conn, m, last),
        "lists": lists, "selected": sel, "detail": detail, "record": paper.record(conn, m),
        "rules": rules, "lead_rules": list(paper.LEAD_RULES), "params": paper.PARAMS,
        "opens": {"tz": paper.OPENS[m][0], "time": paper.OPENS[m][1].strftime("%H:%M")},
    })  # fmt: skip


def ops(conn, days: int = 90) -> dict:
    t0 = time.perf_counter()
    marks: dict[str, int] = {}

    def lap(name: str) -> None:
        marks[name] = int((time.perf_counter() - t0) * 1000)

    cov = data.query(
        """
        SELECT i.market, o.trade_date, count(*) AS rows
        FROM ohlcv_daily o JOIN instruments i ON i.id = o.instrument_id
        WHERE o.trade_date >= CURRENT_DATE - %s::int GROUP BY 1, 2 ORDER BY 2
        """,
        (days,),
        conn,
    )
    coverage = {
        m: [[t.date().isoformat(), int(n)] for t, n in zip(g["trade_date"], g["rows"], strict=True)]
        for m, g in cov.groupby("market")
    }
    lap("coverage")
    runs = data.query(
        "SELECT id, collector, target_date, status, rows, started_at, finished_at, message, active_seconds "
        "FROM ingest_runs ORDER BY id DESC LIMIT 80",
        conn=conn,
    )
    if len(runs):
        runs["secs"] = run_seconds(runs)
        runs = runs.drop(columns=["active_seconds"])
        runs["started_at"] = (
            runs["started_at"].dt.tz_convert("Asia/Kolkata").dt.strftime("%Y-%m-%d %H:%M")
        )
    else:
        runs["secs"] = []
    gaps = data.query(
        """
        SELECT DISTINCT ON (market) market, checked_at, window_from, window_to, ok,
               missing_sessions, partial_sessions, missing_symbols, events, anomalies, flow_gaps
        FROM gap_reports ORDER BY market, checked_at DESC
        """,
        conn=conn,
    )
    if len(gaps):
        gaps["checked_at"] = (
            gaps["checked_at"].dt.tz_convert("Asia/Kolkata").dt.strftime("%Y-%m-%d %H:%M")
        )
        gaps["missing_sessions"] = gaps["missing_sessions"].map(lambda v: [str(d) for d in v])
        gaps["partial_sessions"] = gaps["partial_sessions"].map(lambda v: [str(d) for d in v])
        gaps["flow_gaps"] = gaps["flow_gaps"].map(lambda v: [str(d) for d in v])
    lap("runs+gaps")
    try:
        from ..collectors import nse_trickle

        fundamentals = _jsonify(nse_trickle.status(conn))
    except Exception as e:  # noqa: BLE001 — tables missing before the migration, etc.
        fundamentals = {"error": f"{type(e).__name__}: {e}"}
    lap("fundamentals")
    expected_us = int(us_eod.MIN_COVERAGE * us_eod.expected_rows_per_day(conn))
    lap("expected")
    return {
        "fundamentals": fundamentals,
        "coverage": coverage,
        "expected": {"US": expected_us},
        "runs": records(runs.drop(columns=["finished_at"])),
        "gaps": records(gaps),
        "tables": records(
            data.query(
                """
                SELECT relname AS table, n_live_tup AS rows,
                       pg_size_pretty(pg_total_relation_size(relid)) AS size
                FROM pg_stat_user_tables ORDER BY pg_total_relation_size(relid) DESC LIMIT 12
                """,
                conn=conn,
            )
        ),
        "timing_ms": {**marks, "total": int((time.perf_counter() - t0) * 1000)},  # where the time goes (cumulative), for the next slow load
    }


def signals(conn, m: str) -> dict:
    mk = market(conn, m)
    cands = [dict(c) for c in mk.get("highs", [])]
    # the raw screen lists breakouts on any volume; mark the ones that meet the tested rules
    # (breakout_volume: >= 2x volume) and the ones that also follow a positive results reaction (breakout_results)
    react: dict[str, tuple] = {}
    if cands and mk.get("last_session"):
        try:
            react = {r[0]: r[1:] for r in conn.execute(
                "SELECT symbol, rule_breakout_results, results_react, results_since FROM features_daily "
                "WHERE market = %s AND as_of = %s AND symbol = ANY(%s)",
                (m, mk["last_session"], [c["symbol"] for c in cands])).fetchall()}  # fmt: skip
        except Exception:  # noqa: BLE001 - the feature table may not have the column yet
            conn.rollback()
    for c in cands:
        c["meets_rule"] = (c.get("vol_ratio") or 0) >= movers.BR_VOLUME
        score, rr, since = react.get(c["symbol"], (None, None, None))
        c["breakout_results"] = score is not None
        c["results_react"] = _clean(float(rr)) if rr is not None else None
        c["results_since"] = _clean(float(since)) if since is not None else None
    return {
        "market": m,
        "last_session": mk.get("last_session"),
        "validated": False,
        "candidates": cands,
        "rule": "52-week-high breakout, ranked by volume vs 20-day average",
        "rules_note": "✓ = meets the tested rule (breakout on ≥ 2× volume); ★ = also within 10 sessions of results "
        "the market liked (52-week breakout after a positive results reaction).",
    }


# ------------------------------------------------------------------ prediction (marks)
COMPONENT_HINTS = {
    "valuation": "No P/E for this stock: it has no quote-page P/E and no reported quarters yet. Run Fundamentals (Data page, weekly on Saturdays). With peers missing it already ranks on P/E alone against all liquid stocks.",
    "fii": "Needs shareholding patterns: run Fundamentals; a 2-year history: jineeei fundamentals --market IN --history 8",
    "dii": "Needs shareholding patterns: run Fundamentals.",
    "results": "Needs quarterly results: run Fundamentals.",
    "quality": "Needs four quarters of results: run Fundamentals.",
    "comeback": "Needs 2+ years of prices for the stock.",
    "momentum": "Needs 1 year of prices.",
    "near_high": "Needs ~10 months of prices.",
    "low_vol": "Needs ~7 months of prices.",
    "delivery": "Needs NSE delivery data (collected daily).",
    "news": "Needs stored news: the News job runs daily (US also needs Alpaca keys).",
    "news_pos": "Good-news keywords in the last 3 weeks' headlines. Needs stored news (News job; history: jineeei news --days 90).",
    "news_neg": "Bad-news keywords in the last 3 weeks' headlines, scored 0-100 and deducted from the total. Needs stored news.",
    "bank": "Banks only: net interest income growth against loan growth, the gross NPA trend and the share of income that is not interest. Needs the bank lines of the results filings (Fundamentals job). Price-to-book vs peers needs book values, which are not stored yet.",
    "pre_event": "Stocks with results or a dividend ex-date tomorrow, judged by how they moved around their own past ones. India: needs stored results (Fundamentals) and corporate actions (jineeei nse-corp-actions --from <date>). US: needs the US events job (jineeei us-events; SEC_USER_AGENT, Alpaca and Alpha Vantage keys).",
}


def _snapshot_rows(snap: pd.DataFrame) -> pd.DataFrame:
    """marks_daily rows as the ranking frame the pages use."""
    return pd.DataFrame({
        "symbol": snap["symbol"], "instrument_id": snap["instrument_id"], "total": snap["total"],
        "rank": snap["rank"], "coverage": snap["coverage"],
        "name": snap["components"].map(lambda c: c.get("name")),
        "eligible": snap["components"].map(lambda c: c.get("eligible", True)),
        "scores": snap["components"].map(lambda c: c.get("scores", {})),
        "detail": snap["components"].map(lambda c: c.get("detail", {})),
    })  # fmt: skip


def ranking(conn, m: str) -> tuple[pd.DataFrame, dict]:
    """Today's ranking: the nightly snapshot if it is for the latest session, else computed
    now (cached until the next session). Returns (rows, info)."""
    last = last_session(conn, m)
    if last is None:
        raise NoData(f"No {MKT_NAME[m]} prices yet.", "Run the backfill first.")
    # P/E values typed in since the last session aren't in the nightly snapshot: score fresh
    fresh = int(conn.execute("SELECT count(*) FROM manual_pe WHERE market = %s AND entered_on >= %s",
                             (m, last)).fetchone()[0])  # fmt: skip
    snap = data.query(
        "SELECT symbol, instrument_id, total, rank, coverage, components FROM marks_daily "
        "WHERE market = %s AND as_of = %s ORDER BY rank",
        (m, last),
        conn,
    )
    if len(snap) and not fresh:
        rows = _snapshot_rows(snap)
        return rows, {"as_of": last.isoformat(), "source": "nightly snapshot"}

    def build():
        inp = marks.load(conn, m, last)
        inp["manual_pe"] = marks.manual_pe_frame(
            conn, m, dt.date.today(), list(inp["snap"]["symbol"])
        )
        return marks.score(inp)

    rows = CACHE.get(("ranking", m, last, fresh), build)
    if rows.empty:
        raise NoData(
            f"No {m}_LIQ liquid universe to score yet.",
            "Build it with: jineeei universe (Data page → Rebuild recent universes).",
        )
    return rows, {
        "as_of": last.isoformat(),
        "source": "computed now (the nightly job stores history)",
    }


def _freshness(conn, m: str) -> list[dict]:
    q = data.query(
        """
        SELECT 'fundamentals' AS what, count(DISTINCT symbol) AS n, max(as_of)::text AS latest
          FROM fundamentals WHERE market = %(m)s AND as_of > CURRENT_DATE - 30
        UNION ALL
        SELECT 'quarterly results', count(DISTINCT symbol), max(period_end)::text
          FROM quarterly_results WHERE market = %(m)s AND period_end > CURRENT_DATE - 200
        UNION ALL
        SELECT 'shareholding (FII/DII)', count(DISTINCT symbol), max(period_end)::text
          FROM shareholding WHERE market = %(m)s AND fii_pct IS NOT NULL
               AND period_end > CURRENT_DATE - 200
        UNION ALL
        SELECT 'news (3 weeks)', count(*), max(published_at)::date::text
          FROM news_items WHERE market = %(m)s AND published_at > now() - interval '21 days'
        """,
        {"m": m},
        conn,
    )
    out = records(q)
    if m == "US":
        out = [r for r in out if not r["what"].startswith("shareholding")]
    return out


def _backtest_file(m: str) -> dict | None:
    import json

    from .jobs import REPORT_DIR

    p = REPORT_DIR / f"marks-backtest-{m}.json"
    try:
        return json.loads(p.read_text())
    except (OSError, ValueError):
        return None


def prediction(conn, m: str) -> dict:
    rows, info = ranking(conn, m)
    w = marks.weights(m)
    comps = [
        {"key": k, "label": marks.COMPONENTS[k]["label"], "source": marks.COMPONENTS[k]["source"],
         "weight": w[k], "price_only": k in marks.PRICE_ONLY,
         "deduct": k in marks.DEDUCT, "optional": k in marks.OPTIONAL,
         "coverage": float(rows["scores"].map(lambda s, k=k: s.get(k) is not None).mean()) if len(rows) else 0,
         "hint": COMPONENT_HINTS.get(k)}
        for k in w
    ]  # fmt: skip
    keep = ("close", "ret_1m", "pe", "loss_making", "peer_group", "fii_chg", "dii_chg", "growth",
            "margin", "momentum", "news_count")  # fmt: skip
    out_rows = [
        {"symbol": r.symbol, "name": r.name, "total": _clean(r.total), "rank": int(r.rank),
         "coverage": _clean(r.coverage), "eligible": bool(r.eligible), "scores": r.scores,
         "detail": {k: _jsonify(r.detail.get(k)) for k in keep}}
        for r in rows.itertuples()
    ]  # fmt: skip
    return {
        "market": m,
        **info,
        "components": comps,
        "rows": out_rows,
        "eligible_coverage": marks.ELIGIBLE_COVERAGE,
        "freshness": _freshness(conn, m),
        "backtest": _backtest_file(m),
    }


def stock_marks(conn, m: str, symbol: str) -> dict:
    rows, info = ranking(conn, m)
    hit = rows.loc[rows["symbol"] == symbol]
    if hit.empty:
        raise NoData(
            f"{symbol} isn't in today's {m}_LIQ liquid universe, so it has no marks.",
            "Marks rank only liquid stocks (India top 500, US top 1,000 by traded value).",
        )
    r = hit.iloc[0]
    detail = r["detail"]
    grp = detail.get("peer_group")
    peers = rows.loc[rows["detail"].map(lambda d: d.get("peer_group") == grp)]
    pes = [p.get("pe") for p in peers["detail"] if p.get("pe") and p.get("pe") > 0]
    q = {"m": m, "s": symbol}
    results = data.query(
        "SELECT period_end, consolidated, revenue, net_profit, eps, available_on FROM quarterly_results "
        "WHERE market = %(m)s AND symbol = %(s)s ORDER BY period_end DESC LIMIT 12", q, conn)  # fmt: skip
    holdings = data.query(
        "SELECT period_end, promoter_pct, fii_pct, dii_pct, mf_pct, public_pct, filed_on FROM shareholding "
        "WHERE market = %(m)s AND symbol = %(s)s ORDER BY period_end DESC LIMIT 12", q, conn)  # fmt: skip
    news = data.query(
        "SELECT published_at, headline, summary, url, source, kind FROM news_items WHERE market = %(m)s "
        "AND symbol = %(s)s AND published_at > now() - interval '21 days' ORDER BY published_at DESC LIMIT 30",
        q, conn)  # fmt: skip

    def text(v):  # NULL columns arrive as NaN, which is not valid JSON
        return None if v is None or (isinstance(v, float) and math.isnan(v)) else v

    items = [{"time": pd.Timestamp(n.published_at).isoformat(), "headline": n.headline, "summary": text(n.summary),
              "url": text(n.url), "source": n.source, "kind": n.kind,
              "sent": news_sentiment.item_sentiment(n.headline, text(n.summary))} for n in news.itertuples()]  # fmt: skip
    w = marks.weights(m)
    mpe = data.query(
        "SELECT pe, entered_on FROM manual_pe WHERE market = %(m)s AND symbol = %(s)s "
        "ORDER BY entered_on DESC LIMIT 1", q, conn)  # fmt: skip
    manual = None if mpe.empty or pd.isna(mpe["pe"].iloc[0]) else {
        "pe": _clean(float(mpe["pe"].iloc[0])), "entered_on": _clean(mpe["entered_on"].iloc[0])}  # fmt: skip
    return {
        "symbol": symbol, **info, "manual_pe": manual,
        "total": _clean(r["total"]), "rank": int(r["rank"]), "of": len(rows),
        "coverage": _clean(r["coverage"]), "eligible": bool(r["eligible"]), "scores": r["scores"],
        "detail": _jsonify(detail), "weights": w,
        "components": [{"key": k, "label": marks.COMPONENTS[k]["label"], "source": marks.COMPONENTS[k]["source"],
                        "hint": COMPONENT_HINTS.get(k), "deduct": k in marks.DEDUCT} for k in w],
        "peer_group": grp, "peer_median_pe": float(np.median(pes)) if pes else None,
        "sector_peers": sector_top(conn, m, symbol, rows),
        "results": records(results), "holdings": records(holdings),
        "news": news_with_reaction(conn, m, symbol, items) if items else [],
    }  # fmt: skip


def sector_top(conn, m: str, symbol: str, rows: pd.DataFrame, top: int = 5) -> dict:
    """The largest stocks in this stock's sector. India: by market value (shares x last close).
    US: shares outstanding aren't collected yet, so by traded value (liquidity rank)."""
    f = data.query(
        """SELECT DISTINCT ON (symbol) symbol, sector, industry, shares_out FROM fundamentals
           WHERE market = %s ORDER BY symbol, as_of DESC""", (m,), conn)  # fmt: skip
    if m == "US":  # SEC rows stored before sector names still say "SIC 73"
        f["sector"] = [sic.label(a, b) if isinstance(a, str) else a for a, b in zip(f["sector"], f["industry"], strict=True)]
    f = f.set_index("symbol").reindex(rows["symbol"])
    # the same peer group the P/E comparison uses (India: basic industry, then industry, then sector; US: industry), so "Same sector" lists
    # real peers (auto components, not every carmaker); the broad classification is only the fallback when the stock has no narrow group
    grp = rows.set_index("symbol")["detail"].map(lambda d: (d or {}).get("peer_group"))
    mine = grp.get(symbol)
    if isinstance(mine, str) and mine != "whole market":
        label = mine
        members = grp.index[grp == mine]
    else:
        me = f.loc[symbol] if symbol in f.index else None
        key = "sector" if me is not None and isinstance(me["sector"], str) else "industry"
        lvl = marks.peer_level(conn, m, symbol)  # US: the 4-digit SIC industry when it has peers, else the 2-digit sector
        if lvl and me is not None:
            key = lvl[0]
        label = me[key] if me is not None and isinstance(me[key], str) else None
        if label is None:
            return {"sector": None, "by": None, "rows": [], "stocks": 0}
        members = f.index[f[key] == label]
    sub = rows.set_index("symbol").loc[members]
    last = data.query(
        """SELECT DISTINCT ON (i.symbol) i.symbol, o.close FROM ohlcv_daily o JOIN instruments i
             ON i.id = o.instrument_id WHERE i.market = %s AND i.symbol = ANY(%s)
           ORDER BY i.symbol, o.trade_date DESC""", (m, list(members)), conn).set_index("symbol")["close"]  # fmt: skip
    shares = pd.to_numeric(f.loc[members, "shares_out"], errors="coerce")
    cap = (shares * last.reindex(members).astype(float)).where(lambda x: x > 0)
    if cap.notna().sum() >= min(3, len(members)) and cap.notna().any():
        by, size = "market value", cap
    else:  # no share counts: rank by traded value instead
        snap = data.query(
            """SELECT i.symbol, s.rank FROM universe_snapshots s JOIN instruments i ON i.id = s.instrument_id
               WHERE s.universe = %s AND s.as_of = (SELECT max(as_of) FROM universe_snapshots
                                                    WHERE universe = %s)""",
            (f"{m}_LIQ", f"{m}_LIQ"), conn).drop_duplicates("symbol").set_index("symbol")["rank"]  # fmt: skip
        by, size = "traded value", -snap.reindex(members).astype(float)  # smaller rank = bigger
    order = size.sort_values(ascending=False, na_position="last")
    pos = {sym: i + 1 for i, sym in enumerate(order.index)}

    def row(sym):
        r = sub.loc[sym]
        d = r["detail"] or {}
        return {"symbol": sym, "name": r.get("name"), "size_rank": pos[sym], "total": _clean(r["total"]),
                "rank": int(r["rank"]), "cap": _clean(cap.get(sym)) if by == "market value" else None,
                "ret_1m": _clean(d.get("ret_1m")), "pe": _clean(d.get("pe"))}  # fmt: skip

    shown = [row(x) for x in order.index[:top]]
    return {"sector": label, "by": by, "stocks": len(members), "rows": shown,
            "me": None if symbol in order.index[:top] or symbol not in pos else row(symbol)}  # fmt: skip


QUARTERS_SHOWN = 8


def _plain_growth(new, old) -> float | None:
    """Growth for display (not clipped like the marks): None when the earlier figure is
    missing, zero or a loss, where a percentage would mislead."""
    if new is None or old is None or pd.isna(new) or pd.isna(old) or old <= 0:
        return None
    return float((new - old) / old)


def _statement_series(res: pd.DataFrame) -> pd.DataFrame:
    """One consistent series (the statement the latest quarter is reported on), newest first."""
    if res.empty:
        return res
    res = res.sort_values("period_end", ascending=False)
    res = res.loc[res["consolidated"] == res["consolidated"].iloc[0]].drop_duplicates("period_end")
    return res.reset_index(drop=True)


def _quarter_rows(ser: pd.DataFrame) -> list[dict]:
    """Each stored quarter with margin and growth against the previous quarter and the same
    quarter a year earlier (matched by date, so a missing quarter shows no growth, not a wrong one)."""
    ends = pd.to_datetime(ser["period_end"]).reset_index(drop=True)

    def back(i: int, months: int):
        gap = (ends - (ends[i] - pd.DateOffset(months=months))).abs()
        j = int(gap.idxmin())
        return ser.iloc[j] if gap[j] <= pd.Timedelta(days=20) else None

    out = []
    for i in range(len(ser)):
        r, prev, yoy = ser.iloc[i], back(i, 3), back(i, 12)
        rev, npf, eps = r["revenue"], r["net_profit"], r["eps"]

        def g(col, o, r=r):
            return None if o is None else _plain_growth(r[col], o[col])

        # profit growth: "n/m" with the margin change when a ratio means nothing (growth_cell), "no base" when the quarter is not stored
        pq = growth_cell(npf, None if prev is None else prev["net_profit"], rev, None if prev is None else prev["revenue"])
        py = growth_cell(npf, None if yoy is None else yoy["net_profit"], rev, None if yoy is None else yoy["revenue"])
        if py["why"] == "no base":
            py["why"] = f"no quarter stored a year earlier ({len(ser)} stored)"
        out.append({
            "period_end": ends[i].date().isoformat(), "available_on": r["available_on"],
            "revenue": rev, "net_profit": npf, "eps": eps,
            "margin": float(npf / rev) if pd.notna(rev) and pd.notna(npf) and rev > 0 else None,
            "rev_yoy": g("revenue", yoy), "rev_qoq": g("revenue", prev),
            "np_yoy": py["value"], "np_qoq": pq["value"], "np_yoy_why": py["why"], "np_qoq_why": pq["why"],
            "margin_chg_yoy": py["margin_chg"], "margin_chg_qoq": pq["margin_chg"],
            "eps_yoy": g("eps", yoy),
        })  # fmt: skip
    return out


def _last4(ser: pd.DataFrame) -> pd.DataFrame | None:
    """The newest four quarters if they are consecutive (about one year), else None."""
    g = ser.head(4)
    if len(g) < 4:
        return None
    span = (pd.Timestamp(g["period_end"].iloc[0]) - pd.Timestamp(g["period_end"].iloc[3])).days
    return g if 250 <= span <= 300 else None


def _sum4(g: pd.DataFrame | None, col: str) -> float | None:
    return float(g[col].sum()) if g is not None and g[col].notna().all() else None


def _attach_prices(quarters: list[dict], px: pd.DataFrame, released: dict[str, tuple[pd.Timestamp, bool]] | None = None) -> None:
    """Share price (split-adjusted) at each quarter end, its move over the quarter, and the move over the five sessions from the release day.
    `released` is {period_end: (release date, real)} from the same table the results card reads (_results_quarter_table); a quarter missing
    there falls back to its stored `available_on` (a filing-delay estimate)."""
    ser = pd.Series(dtype=float)
    if len(px):
        ser = px.set_index(pd.to_datetime(px["trade_date"]))["adj_close"].astype(float).dropna()

    def at(day):  # last close on or before `day`, only if the stored history reaches back that far
        if ser.empty or ser.index[0] > day:
            return None
        return float(ser.iloc[ser.index.searchsorted(day, side="right") - 1])

    for q in quarters:
        end = pd.Timestamp(q["period_end"])
        q["price"], before = at(end), at(end - pd.DateOffset(months=3))
        q["price_qoq"] = q["price"] / before - 1 if q["price"] and before else None
        q["react_5d"] = None
        rel, real = (released or {}).get(q["period_end"]) or (q.get("available_on"), False)
        q["released"], q["released_real"] = (pd.Timestamp(rel).date().isoformat() if rel is not None else None), bool(real)
        if rel is not None and len(ser):
            i = int(ser.index.searchsorted(pd.Timestamp(rel), side="left"))
            if 0 < i and i + 4 < len(ser):
                q["react_5d"] = float(ser.iloc[i + 4] / ser.iloc[i - 1] - 1)


def stock_fundamentals(conn, m: str, symbol: str, shown: int = QUARTERS_SHOWN) -> dict:
    """What the Overview tab shows under the chart: the last `shown` quarters, EPS and P/E, and
    where the P/E sits against peers. Cheap: reads stored results, the fundamentals table and the
    nightly marks snapshot; it never runs the scoring."""
    q = {"m": m, "s": symbol}
    if data.query(
        "SELECT 1 FROM instruments WHERE market = %(m)s AND symbol = %(s)s LIMIT 1", q, conn
    ).empty:
        return {"found": False}
    res = data.query(
        "SELECT period_end, consolidated, revenue, net_profit, eps, available_on FROM quarterly_results "
        "WHERE market = %(m)s AND symbol = %(s)s ORDER BY period_end DESC LIMIT 40", q, conn)  # fmt: skip
    ser = _statement_series(res)
    quarters = _quarter_rows(ser) if len(ser) else []
    cur, prev = _last4(ser), _last4(ser.iloc[4:]) if len(ser) > 4 else None
    ttm = {"eps": _sum4(cur, "eps"), "eps_prev": _sum4(prev, "eps"),
           "revenue": _sum4(cur, "revenue"), "net_profit": _sum4(cur, "net_profit"),
           "profitable_quarters": int((cur["net_profit"] > 0).sum()) if cur is not None else None,
           "to": pd.Timestamp(cur["period_end"].iloc[0]).date().isoformat() if cur is not None else None}  # fmt: skip
    ttm["eps_growth"] = _plain_growth(ttm["eps"], ttm["eps_prev"])
    ttm["margin"] = (ttm["net_profit"] / ttm["revenue"]
                     if ttm["revenue"] and ttm["net_profit"] is not None and ttm["revenue"] > 0 else None)  # fmt: skip

    if quarters:
        since = pd.Timestamp(quarters[min(shown, len(quarters)) - 1]["period_end"]) - pd.Timedelta(
            days=130
        )
        series = data.prices(m, since.date(), dt.date.today(), symbols=[symbol], conn=conn)
        qt, _ev = _results_quarter_table(conn, m, symbol)
        released = {r.period_end.date().isoformat(): (r.filing_date, bool(r.date_real)) for r in qt.itertuples()} if len(qt) else {}
        _attach_prices(
            quarters[:shown], series[["trade_date", "adj_close"]] if len(series) else series, released
        )
    px = data.query(
        "SELECT o.trade_date, o.close FROM ohlcv_daily o JOIN instruments i ON i.id = o.instrument_id "
        "WHERE i.market = %(m)s AND i.symbol = %(s)s ORDER BY o.trade_date DESC LIMIT 1", q, conn)  # fmt: skip
    price = float(px["close"].iloc[0]) if len(px) and pd.notna(px["close"].iloc[0]) else None
    fund = data.query(
        "SELECT as_of, pe, sector_pe, eps_ttm, shares_out, sector, industry, basic_industry FROM fundamentals "
        "WHERE market = %(m)s AND symbol = %(s)s ORDER BY as_of DESC LIMIT 1", q, conn)  # fmt: skip
    f = fund.iloc[0] if len(fund) else None

    def num(k):
        return None if f is None or pd.isna(f[k]) else float(f[k])

    mpe = data.query("SELECT pe, entered_on FROM manual_pe WHERE market = %(m)s AND symbol = %(s)s "
                     "ORDER BY entered_on DESC LIMIT 1", q, conn)  # fmt: skip
    manual = None if mpe.empty or pd.isna(mpe["pe"].iloc[0]) else float(mpe["pe"].iloc[0])

    eps, eps_src = ttm["eps"], "last four quarters' EPS"
    if eps is None and num("eps_ttm") is not None:
        eps, eps_src = num("eps_ttm"), "trailing EPS on the exchange page"
    loss = eps is not None and eps <= 0
    pe, pe_src = None, None
    if eps and eps > 0 and price:
        pe, pe_src = price / eps, f"price ÷ {eps_src}"
    elif not loss and num("pe") is not None:
        pe, pe_src = num("pe"), "exchange quote page"
    elif not loss and manual is not None:
        pe, pe_src = manual, "typed by you"
    shares = num("shares_out")
    ov = live.cached_overview(symbol) if m == "US" else None  # a forward / analyst P/E next to the GAAP one, only from what is already cached
    fwd = ov["forward_pe"] if ov and ov.get("forward_pe") and ov["forward_pe"] > 0 else None
    valuation = {"pe": pe, "pe_source": pe_src, "loss_making": loss, "price": price,
                 "forward_pe": fwd, "forward_pe_source": f"Alpha Vantage, stored {ov['fetched'][:10]}" if fwd else None,
                 "price_date": px["trade_date"].iloc[0] if len(px) else None, "eps_used": eps,
                 "quote_pe": num("pe"), "quote_pe_date": f["as_of"] if f is not None else None,
                 "sector_pe": (None if num("sector_pe") is not None and num("pe") is not None and abs(num("sector_pe") - num("pe")) <= 1e-6 * max(1.0, num("pe"))
                               else num("sector_pe")),  # a sector figure equal to the stock's own P/E is bad data, not a sector figure
                 "market_cap": price * shares if price and shares else None,
                 "sector": None if f is None else (sic.label(f["sector"], f["industry"]) if m == "US" else f["sector"]), "industry": None if f is None else f["industry"],
                 "basic_industry": None if f is None else f["basic_industry"]}  # fmt: skip

    snap = data.query(
        "SELECT as_of, symbol, instrument_id, total, rank, coverage, components FROM marks_daily "
        "WHERE market = %(m)s AND as_of = (SELECT max(as_of) FROM marks_daily WHERE market = %(m)s) "
        "ORDER BY rank", q, conn)  # fmt: skip
    peers = sector = mk = None
    if len(snap):
        rows = _snapshot_rows(snap)
        mine = rows.loc[rows["symbol"] == symbol]
        if len(mine):
            d = mine.iloc[0]["detail"] or {}
            grp = d.get("peer_group")
            pes = [x.get("pe") for sym, x in zip(rows["symbol"], rows["detail"], strict=True)
                   if sym != symbol and (x or {}).get("peer_group") == grp and (x or {}).get("pe")
                   and x["pe"] > 0]  # fmt: skip
            mine_pe = d.get("pe") or pe
            med = float(np.median(pes)) if pes else None
            peers = {"group": grp, "n": len(pes), "median_pe": med, "my_pe": mine_pe,
                     "premium": mine_pe / med - 1 if med and mine_pe and mine_pe > 0 else None,
                     "cheaper_than": float(np.mean([p > mine_pe for p in pes]))
                     if pes and mine_pe and mine_pe > 0 else None,
                     "whole_market": grp == "whole market"}  # fmt: skip
            sector = sector_top(conn, m, symbol, rows)
            mk = {
                "total": mine.iloc[0]["total"],
                "rank": int(mine.iloc[0]["rank"]),
                "of": len(rows),
            }
        snap_date = snap["as_of"].iloc[0]
    else:
        snap_date = None

    last = last_session(conn, m) or dt.date.today()
    nxt = None
    try:
        ev = events.load_events(conn, m, last, last + dt.timedelta(days=60))
        ev = ev.loc[
            (ev["symbol"] == symbol) & (pd.to_datetime(ev["event_date"]) >= pd.Timestamp(last))
        ]
        if len(ev):
            e = ev.sort_values("event_date").iloc[0]
            nxt = {"kind": e["kind"], "date": pd.Timestamp(e["event_date"]).date().isoformat()}
    except Exception:  # noqa: BLE001 - event tables may be empty on a fresh install
        conn.rollback()

    holding = None
    if m == "IN":
        h = data.query(
            "SELECT period_end, promoter_pct, fii_pct, dii_pct, mf_pct, public_pct FROM shareholding "
            "WHERE market = %(m)s AND symbol = %(s)s ORDER BY period_end DESC LIMIT 2", q, conn)  # fmt: skip
        if len(h):
            holding = {"period_end": h["period_end"].iloc[0]}
            for c in ("promoter", "fii", "dii", "mf", "public"):
                v = h[f"{c}_pct"]
                holding[c] = v.iloc[0]
                holding[f"{c}_chg"] = (float(v.iloc[0] - v.iloc[1])
                                       if len(h) > 1 and pd.notna(v.iloc[0]) and pd.notna(v.iloc[1]) else None)  # fmt: skip

    return _jsonify({
        "found": True, "symbol": symbol, "as_of": last, "statement": None if ser.empty else
        ("consolidated" if bool(ser["consolidated"].iloc[0]) else "standalone"),
        "stored_quarters": len(quarters), "wanted": shown, "quarters": quarters[:shown], "ttm": ttm,
        "valuation": valuation, "peers": peers, "sector_peers": sector, "marks": mk,
        "marks_as_of": snap_date, "next_event": nxt, "holding": holding,
    })  # fmt: skip


PREDICTION_STATUSES = ("open", "scored", "cancelled", "all")


def predictions_view(
    conn, status: str = "open", market: str | None = None, symbol: str | None = None
) -> dict:
    """The owner's forecasts with each leg's state (waiting / hit / missed), how far the price is
    from the level now, the trade plan's result so far, and the record against base rates."""
    rows = predictions.load(conn, status)
    everything = rows if status == "all" else predictions.load(conn, "all")
    last: dict = {}
    pairs = sorted({(p["market"], p["symbol"]) for p in rows})
    for m, sym in pairs:
        r = conn.execute(
            "SELECT o.trade_date, o.close FROM ohlcv_daily o JOIN instruments i ON i.id = o.instrument_id "
            "WHERE i.market = %s AND i.symbol = %s ORDER BY o.trade_date DESC LIMIT 1", (m, sym)).fetchone()  # fmt: skip
        last[(m, sym)] = (r[0], float(r[1])) if r else (None, None)
    out = []
    for p in rows:
        if (market and p["market"] != market) or (symbol and p["symbol"] != symbol):
            continue
        day, px = last[(p["market"], p["symbol"])]
        today = predictions.market_today(p["market"])
        legs = []
        for lg in p["legs"]:
            state = "waiting" if lg["hit"] is None else "hit" if lg["hit"] else "missed"
            away = (lg["level"] / px - 1) if lg["level"] and px else None
            legs.append({**lg, "state": state, "away_pct": away, "days_left": max(0, (lg["window_end"] - today).days),
                         "starts_in": max(0, (lg["window_start"] - today).days)})  # fmt: skip
        stamps = {
            k: p[k].isoformat() if p[k] else None
            for k in ("created_at", "stated_at", "cancelled_at")
        }
        out.append({**p, **stamps, "legs": legs, "last_close": px, "last_close_date": day,
                    "back_entered": p["stated_at"] is not None})  # fmt: skip
    return _jsonify({"predictions": out, "record": predictions.record(everything), "status": status,
                     "min_scored": predictions.MIN_SCORED})  # fmt: skip


def stock_prediction(conn, m: str, symbol: str, model: str = "marks") -> dict:
    """One stock's prediction record over the test window: for every session the call (beat
    or lag the average stock), and what happened after 1, 5 and 20 sessions."""
    run = data.query(
        """SELECT id, model, start_date, end_date, horizons, created_at, weights, params FROM prediction_runs
           WHERE market = %s AND model = %s ORDER BY id DESC LIMIT 1""", (m, model), conn)  # fmt: skip
    if run.empty:
        raise NoData(f"The prediction hasn't been tested yet for {MKT_NAME[m]}.",
                     "Open Prediction test and run the test (or `jineeei predict-eval`).")  # fmt: skip
    r0 = run.iloc[0]
    start = pd.Timestamp(r0["start_date"]).date()
    horizons = [int(x) for x in r0["horizons"]]
    mk = data.query(
        """SELECT as_of, total, rank, coverage, close FROM prediction_marks
           WHERE model = %s AND market = %s AND symbol = %s AND as_of >= %s ORDER BY as_of""",
        (model, m, symbol, start), conn)  # fmt: skip
    if mk.empty:
        raise NoData(f"{symbol} has no tested predictions.",
                     "It wasn't in the liquid universe during the test window, or lacked data.")  # fmt: skip
    oc = data.query(
        """SELECT as_of, horizon, predicted_excess, target_date, actual_return, actual_excess, hit
           FROM prediction_outcomes WHERE model = %s AND market = %s AND symbol = %s AND as_of >= %s
           ORDER BY as_of""", (model, m, symbol, start), conn)  # fmt: skip
    days = {}
    for h in horizons:
        o = oc.loc[oc["horizon"] == h].set_index("as_of")
        g = mk.merge(o.drop(columns="horizon"), left_on="as_of", right_index=True, how="left")
        days[str(h)] = records(g)
    summary = {}
    for h in horizons:
        o = oc.loc[(oc["horizon"] == h) & oc["hit"].notna()]
        n, hits = len(o), int(o["hit"].astype(bool).sum())
        neff = max(n / h, 1.0)
        se = 0.5 / math.sqrt(neff)
        pend = oc.loc[
            (oc["horizon"] == h) & oc["actual_return"].isna() & oc["predicted_excess"].notna()
        ]
        latest = pend.sort_values("as_of").iloc[-1] if len(pend) else None
        summary[str(h)] = {
            "n": n, "right": hits, "wrong": n - hits, "hit_rate": hits / n if n else None,
            "independent": neff, "band": [0.5 - 1.96 * se, 0.5 + 1.96 * se],
            "pending": len(pend),
            "latest": None if latest is None else {"as_of": _clean(latest["as_of"]),
                "predicted_excess": _clean(latest["predicted_excess"])},
        }  # fmt: skip
    stock = data.query(
        """SELECT horizon, status, clear, hit_rate, bias, edge FROM prediction_stocks
           WHERE model = %s AND market = %s AND symbol = %s""", (model, m, symbol), conn)  # fmt: skip
    return {"symbol": symbol, "model": model, "horizons": horizons,
            "weights": {**r0["weights"], **{k: 0.0 for k in _whatif_keys(r0["weights"], m)
                                            if k not in r0["weights"]}},
            "components": [{"key": k, "label": marks.COMPONENTS[k]["label"],
                            "source": marks.COMPONENTS[k]["source"],
                            "deduct": k in marks.DEDUCT} for k in marks.COMPONENTS
                           if k in _whatif_keys(r0["weights"], m)],
            "start": _clean(r0["start_date"]), "end": _clean(r0["end_date"]),
            "extras": (r0["params"] or {}).get("extras"),
            "days": days, "summary": summary,
            "verdict": {str(x.horizon): {"status": x.status, "clear": bool(x.clear), "bias": x.bias}
                        for x in stock.itertuples()}}  # fmt: skip


# ------------------------------------------------------------------ what if: other weights
WHATIF_MIN_STOCKS = 30


def _whatif_frame(conn, m: str, model: str, h: int, run_id: int, start: dt.date, keys: list[str]):
    """Every tested stock-day of one run (eligible stocks only) with its stored component scores."""
    df = data.query(
        """SELECT o.as_of, o.symbol, o.total, o.predicted_excess, o.target_date, o.actual_return,
                  o.actual_excess, p.rank, p.close, p.components
           FROM prediction_outcomes o JOIN prediction_marks p
             ON p.model = o.model AND p.market = o.market AND p.as_of = o.as_of AND p.symbol = o.symbol
           WHERE o.model = %s AND o.market = %s AND o.horizon = %s AND o.as_of >= %s
           ORDER BY o.as_of""", (model, m, h, start), conn)  # fmt: skip
    if df.empty:
        return df, np.empty((0, len(keys)))
    comps = pd.DataFrame(list(df["components"]), index=df.index).reindex(columns=keys)
    scores = comps.apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
    df = df.drop(columns="components")
    for c in ("total", "predicted_excess", "actual_return", "actual_excess"):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    # the calibration slope each day used (marks -> predicted excess), recovered from what was stored
    mean = df.groupby("as_of")["total"].transform("mean")
    dev = df["total"] - mean
    ratio = (df["predicted_excess"] * 50 / dev).where(dev.abs() > 0.5)
    df["slope"] = ratio.groupby(df["as_of"]).transform("median")
    return df, scores


def _whatif_keys(weights: dict, m: str) -> list[str]:
    """Components a re-test can weigh: those the run used, plus the optional extras (news, day
    before an event), which every run stores at weight 0 so they can be tried afterwards."""
    return list(weights) + [
        k for k in marks.EXTRAS if k not in weights and m in marks.COMPONENTS[k]["markets"]
    ]


def _totals(scores: np.ndarray, w: np.ndarray, keys: list[str]) -> np.ndarray:
    """Marks for every row of stored component scores under weights `w` (as marks.combine)."""
    ded = np.array([k in marks.DEDUCT for k in keys])
    wp = np.where(ded, 0.0, w)
    have = ~np.isnan(scores)
    filled = np.where(have, scores, 0.0)
    den = have @ wp
    base = np.where(den > 0, (filled @ wp) / np.where(den > 0, den, 1), np.nan)
    if ded.any() and wp.sum() > 0:
        base = np.clip(base - filled @ np.where(ded, w, 0.0) / wp.sum(), 0, 100)
    return np.round(base, 1)


def _whatif_score(
    df: pd.DataFrame, scores: np.ndarray, w: np.ndarray, keys: list[str]
) -> pd.DataFrame:
    """New total, rank and calibrated prediction for every row under weights `w`.
    Deduct components (bad news) take marks off instead of entering the average, as in
    marks.combine."""
    base = _totals(scores, w, keys)
    out = df.copy()
    out["new_total"] = np.round(base, 1)
    day = out.groupby("as_of")["new_total"]
    out["new_rank"] = day.rank(ascending=False, method="first")
    out["new_pred"] = out["slope"] * (out["new_total"] - day.transform("mean")) / 50
    out["new_hit"] = np.where(
        out["actual_excess"].notna() & out["new_pred"].notna() & (out["new_pred"] != 0),
        np.sign(out["new_pred"]) == np.sign(out["actual_excess"]), None)  # fmt: skip
    return out


def _whatif_stats(o: pd.DataFrame, h: int) -> dict:
    """Accuracy, correlation, top 10 and top-vs-bottom decile for scored rows (as in the test)."""
    g = o.loc[o["actual_excess"].notna() & o["new_total"].notna()].copy()
    if g.empty:
        return {"days": 0}
    hits = g["new_hit"].dropna().astype(bool)
    day = g.groupby("as_of")
    g["n"] = day["new_total"].transform("size")
    g = g.loc[g["n"] >= WHATIF_MIN_STOCKS].copy()
    if g.empty:
        return {"days": 0}
    day = g.groupby("as_of")
    r1, r2 = day["new_total"].rank(), day["actual_excess"].rank()
    c1, c2 = (
        r1 - r1.groupby(g["as_of"]).transform("mean"),
        r2 - r2.groupby(g["as_of"]).transform("mean"),
    )
    num = (c1 * c2).groupby(g["as_of"]).sum()
    den = np.sqrt((c1**2).groupby(g["as_of"]).sum() * (c2**2).groupby(g["as_of"]).sum())
    ic = (num / den.where(den > 0)).dropna().sort_index()
    top = g.sort_values("new_total", ascending=False).groupby("as_of").head(10)
    top10 = top.groupby("as_of")["actual_excess"].mean()
    rk = g.groupby("as_of")["new_total"].rank(method="first")
    dec = np.ceil(rk * 10 / g["n"])
    spread = (g["actual_excess"].where(dec == 10).groupby(g["as_of"]).mean()
              - g["actual_excess"].where(dec == 1).groupby(g["as_of"]).mean())  # fmt: skip
    indep = ic.iloc[::h]
    t = (float(indep.mean() / (indep.std(ddof=1) / math.sqrt(len(indep))))
         if len(indep) > 2 and indep.std(ddof=1) > 0 else None)  # fmt: skip
    return {"days": len(ic), "independent": len(indep),
            "hit_rate": float(hits.mean()) if len(hits) else None, "rank_ic": float(ic.mean()),
            "ic_t": t, "top10_excess": float(top10.mean()), "spread": float(spread.mean())}  # fmt: skip


def prediction_whatif(conn, m: str, model: str | None, horizon: int, weights: dict[str, float],
                      symbol: str | None = None) -> dict:  # fmt: skip
    """Re-score the stored test window with other weights, without re-running the engine.
    Same stocks and days as the stored run; only the weighted average of the stored component
    scores changes. Returns how the new combination does on all stocks vs the default, and
    (optionally) one stock's day-by-day calls."""
    runs = data.query(
        """SELECT id, model, start_date, horizons, weights, summary FROM prediction_runs
           WHERE market = %s ORDER BY id DESC LIMIT 200""", (m,), conn)  # fmt: skip
    if runs.empty:
        raise NoData(f"The prediction hasn't been tested yet for {MKT_NAME[m]}.",
                     "Run the test on the Prediction test page first.")  # fmt: skip
    models = list(dict.fromkeys(runs["model"]))
    model = model if model in models else ("marks" if "marks" in models else models[0])
    r0 = runs.loc[runs["model"] == model].iloc[0]
    horizons = [int(x) for x in r0["horizons"]]
    h = horizon if horizon in horizons else (5 if 5 in horizons else horizons[-1])
    run = {"id": int(r0["id"]), "start": r0["start_date"], "weights": r0["weights"]}
    start = pd.Timestamp(run["start"]).date()
    keys = _whatif_keys(run["weights"], m)
    sm = (r0["summary"] or {}).get(str(h), {})
    components = CACHE.get((f"ptest-comp-{m}", model, h, run["id"]),
                           lambda: _component_ics(conn, m, model, h, start))  # fmt: skip
    base = {"all_summaries": {str(h): sm}, "components": components}
    default = np.array([float(run["weights"].get(k, 0.0)) for k in keys])
    w = np.array([max(0.0, float(weights.get(k, run["weights"].get(k, 0.0)))) for k in keys])
    if not any(x > 0 and k not in marks.DEDUCT for k, x in zip(keys, w, strict=True)):
        raise NoData("Every weight is zero.", "Give at least one component a weight above 0.")
    df, scores = CACHE.get((f"whatif-{m}-{model}-{h}", run["id"]),
                           lambda: _whatif_frame(conn, m, model, h, run["id"], start, keys))  # fmt: skip
    if df.empty:
        raise NoData("No tested stock-days to re-score.", "Run the prediction test first.")
    new, old = _whatif_score(df, scores, w, keys), _whatif_score(df, scores, default, keys)
    s_new, s_old = _whatif_stats(new, h), _whatif_stats(old, h)
    sm = base["all_summaries"].get(str(h), {})
    ic_band = sm.get("ic_band")
    if not s_new.get("days") or (s_new.get("independent") or 0) < 3:
        verdict = "too few independent periods to judge"
    elif ic_band and s_new["rank_ic"] > ic_band[1]:
        verdict = "better than luck"
    elif ic_band and s_new["rank_ic"] < ic_band[0]:
        verdict = "worse than luck (marks point the wrong way)"
    else:
        verdict = "inside the luck band: no evidence yet"
    pos_sum = float(sum(x for k, x in zip(keys, w, strict=True) if k not in marks.DEDUCT)) or 1.0
    shares = {k: float(v / pos_sum) for k, v in zip(keys, w, strict=True)}  # deduct: max marks off
    out = {"model": model, "horizon": h, "weights": dict(zip(keys, w.tolist(), strict=True)),
           "default_weights": dict(zip(keys, default.tolist(), strict=True)), "shares": shares,
           "custom": bool(not np.allclose(w, default)), "new": s_new, "default": s_old,
           "verdict": verdict, "bands": {"hit": sm.get("hit_band"), "ic": ic_band,
                                         "top10": sm.get("top10_band")},
           "components": base["components"], "stock": None}  # fmt: skip
    if symbol:
        out["stock"] = _whatif_stock(conn, m, model, h, start, symbol, new, keys, scores, df)
    return out


def _whatif_stock(conn, m, model, h, start, symbol, new, keys, scores, df) -> dict | None:
    mk = data.query(
        """SELECT as_of, total, rank, close FROM prediction_marks
           WHERE model = %s AND market = %s AND symbol = %s AND as_of >= %s ORDER BY as_of""",
        (model, m, symbol, start), conn)  # fmt: skip
    if mk.empty:
        return None
    mine = new.loc[new["symbol"] == symbol]
    days = mk[["as_of", "close"]].merge(
        mine[["as_of", "new_total", "new_rank", "new_pred", "target_date", "actual_return",
              "actual_excess", "new_hit"]], on="as_of", how="left")  # fmt: skip
    days = days.rename(columns={"new_total": "total", "new_rank": "rank", "new_pred": "predicted_excess",
                                "new_hit": "hit"})  # fmt: skip
    days["hit"] = days["hit"].map(lambda v: None if v is None or pd.isna(v) else bool(v))
    done = days["hit"].dropna()
    n, right = len(done), int(done.sum())
    neff = max(n / h, 1.0)
    se = 0.5 / math.sqrt(neff)
    pend = days.loc[days["actual_return"].isna() & days["predicted_excess"].notna()]
    latest = pend.iloc[-1] if len(pend) else None
    row = mine.sort_values("as_of").iloc[-1] if len(mine) else None
    idx = mine.index[-1] if len(mine) else None
    latest_scores = ({k: _clean(v) for k, v in zip(keys, scores[df.index.get_loc(idx)], strict=True)}
                     if idx is not None else {})  # fmt: skip
    return {"days": records(days),
            "summary": {"n": n, "right": right, "wrong": n - right, "hit_rate": right / n if n else None,
                        "independent": neff, "band": [0.5 - 1.96 * se, 0.5 + 1.96 * se],
                        "pending": len(pend),
                        "latest": None if latest is None else {
                            "as_of": _clean(latest["as_of"]), "predicted_excess": _clean(latest["predicted_excess"])}},
            "latest_scores": latest_scores,
            "latest_as_of": _clean(row["as_of"]) if row is not None else None,
            "latest_total": _clean(row["new_total"]) if row is not None else None}  # fmt: skip


# ------------------------------------------------------------------ best mixes for one stock
SEARCH_MIXES = 400
FIT_SHARE = 0.6  # first part of the stock's days picks the mix, the rest checks it
MIN_FIT_DAYS = 15
NULL_SHIFTS = 60


def _candidate_mixes(
    keys: list[str], avail: list[str], default: np.ndarray, n: int, seed: int
) -> list[np.ndarray]:
    """Weight vectors to try (integers 0-30 like the sliders): the default, each part alone,
    all available parts equal, then random mixes of 2-6 parts (sometimes with a bad-news
    deduction)."""
    rng = np.random.default_rng(seed)
    ix = {k: i for i, k in enumerate(keys)}
    pos = [k for k in avail if k not in marks.DEDUCT]
    ded = [k for k in avail if k in marks.DEDUCT]
    out: dict[tuple, np.ndarray] = {}

    def add(v: np.ndarray):
        if (v > 0).any() and any(v[ix[k]] > 0 for k in pos):
            out.setdefault(tuple(v.tolist()), v)

    add(default.copy())
    for k in pos:
        v = np.zeros(len(keys))
        v[ix[k]] = 10
        add(v)
    v = np.zeros(len(keys))
    for k in pos:
        v[ix[k]] = 10
    add(v)
    tries = 0
    while len(out) < n and tries < n * 20 and pos:
        tries += 1
        k = int(rng.integers(2, min(6, len(pos)) + 1)) if len(pos) > 1 else 1
        v = np.zeros(len(keys))
        for name in rng.choice(pos, size=k, replace=False):
            v[ix[str(name)]] = int(rng.integers(3, 31))
        if ded and rng.random() < 0.3:
            v[ix[str(rng.choice(ded))]] = int(rng.integers(5, 21))
        add(v)
    return list(out.values())


def _mix_label(keys: list[str], w: np.ndarray) -> list[dict]:
    items = [(k, float(x)) for k, x in zip(keys, w, strict=True) if x > 0]
    return [{"key": k, "label": marks.COMPONENTS[k]["label"], "weight": x, "deduct": k in marks.DEDUCT}
            for k, x in sorted(items, key=lambda t: -t[1])]  # fmt: skip


def stock_best_weights(conn, m: str, symbol: str, horizon: int = 5, model: str = "marks",
                       n: int = SEARCH_MIXES) -> dict:  # fmt: skip
    """Try many weight mixes on one stock's day-by-day record and report the best ones, with
    the honest part: the mix is picked on the first 60% of the stock's days and checked on the
    rest, and compared with what the best of the same number of mixes gets by luck alone."""
    runs = data.query(
        """SELECT id, start_date, horizons, weights FROM prediction_runs
           WHERE market = %s AND model = %s ORDER BY id DESC LIMIT 1""", (m, model), conn)  # fmt: skip
    if runs.empty:
        raise NoData(f"The prediction hasn't been tested yet for {MKT_NAME[m]}.",
                     "Open Prediction test and run the test (or `jineeei predict-eval`).")  # fmt: skip
    r0 = runs.iloc[0]
    horizons = [int(x) for x in r0["horizons"]]
    h = horizon if horizon in horizons else (5 if 5 in horizons else horizons[-1])
    start = pd.Timestamp(r0["start_date"]).date()
    keys = _whatif_keys(r0["weights"], m)
    df, scores = CACHE.get((f"whatif-{m}-{model}-{h}", int(r0["id"])),
                           lambda: _whatif_frame(conn, m, model, h, int(r0["id"]), start, keys))  # fmt: skip
    if df.empty:
        raise NoData("No tested stock-days to search.", "Run the prediction test first.")
    mine = (df["symbol"] == symbol).to_numpy()
    act = df["actual_excess"].to_numpy(dtype=float)
    ok_mine = mine & ~np.isnan(act)
    if ok_mine.sum() < 2 * MIN_FIT_DAYS:
        raise NoData(f"{symbol} has too few tested days with a result ({int(ok_mine.sum())}).",
                     "It needs about 40 or more; a longer test window (--months 6) gives more.")  # fmt: skip
    # parts this stock actually has scores for
    sc_mine = scores[mine]
    avail = [k for i, k in enumerate(keys) if np.isfinite(sc_mine[:, i]).mean() >= 0.5]
    default = np.array([float(r0["weights"].get(k, 0.0)) for k in keys])
    seed = int(pd.util.hash_array(np.array([symbol, m, str(h)], dtype=object)).sum() % (2**31 - 1))
    mixes = _candidate_mixes(keys, avail, default, n, seed)

    code, uniq = pd.factorize(df["as_of"], sort=True)
    slope = df["slope"].to_numpy(dtype=float)
    sa_all = np.sign(act)
    mine_idx = np.flatnonzero(ok_mine)
    order = mine_idx[np.argsort(df["as_of"].to_numpy()[mine_idx], kind="stable")]
    cut = int(len(order) * FIT_SHARE)
    fit_rows = order[:cut]  # the check starts h days later, so no result straddles the split
    sa_fit = sa_all[fit_rows]
    n_days = len(uniq)

    S = np.zeros((len(mixes), len(order)), dtype=np.int8)  # predicted sign on this stock's days
    for i, w in enumerate(mixes):
        tot = _totals(scores, w, keys)
        good = ~np.isnan(tot)
        cnt = np.bincount(code, weights=good.astype(float), minlength=n_days)
        sm = np.bincount(code, weights=np.where(good, tot, 0.0), minlength=n_days)
        mean = np.where(cnt > 0, sm / np.where(cnt > 0, cnt, 1), np.nan)
        pred = slope * (tot - mean[code]) / 50
        sp = np.sign(np.nan_to_num(pred))
        S[i] = sp[order]

    def hits(rows_pos: slice, shift: int = 0):
        sp = S[:, rows_pos]
        sa = np.roll(sa_all[order][rows_pos], shift)
        used = sp != 0
        n_used = used.sum(axis=1)
        right = ((sp == sa) & used).sum(axis=1)
        return np.where(n_used > 0, right / np.maximum(n_used, 1), np.nan), n_used

    fit_sl, chk_sl = slice(0, cut), slice(cut + h, len(order))
    fit_hit, fit_n = hits(fit_sl)
    chk_hit, chk_n = hits(chk_sl)
    all_hit, _ = hits(slice(0, len(order)))  # this stock's whole record
    rng = np.random.default_rng(seed + 1)
    lucky = []
    for _ in range(NULL_SHIFTS):  # same mixes against this stock's results moved to the wrong days
        sh = int(rng.integers(h + 2, max(h + 3, cut - h - 1)))
        sp = S[:, fit_sl]
        sa = np.roll(sa_fit, sh)
        used = sp != 0
        r = np.where(
            used.sum(axis=1) > 0,
            ((sp == sa) & used).sum(axis=1) / np.maximum(used.sum(axis=1), 1),
            np.nan,
        )
        lucky.append(np.nanmax(np.where(fit_n >= MIN_FIT_DAYS, r, np.nan)))
    lucky = np.array(lucky)

    eligible = np.flatnonzero((fit_n >= MIN_FIT_DAYS) & ~np.isnan(fit_hit))
    ranked = eligible[np.argsort(-fit_hit[eligible], kind="stable")]
    top, seen = [], set()
    for i in ranked:
        key = tuple(np.round(mixes[i] / max(mixes[i].max(), 1) * 4).astype(int).tolist())
        if key in seen:
            continue
        seen.add(key)
        top.append(int(i))
        if len(top) >= 6:
            break
    di = next((i for i, w in enumerate(mixes) if np.array_equal(w, default)), None)

    def row(i: int) -> dict:
        w = mixes[i]
        return {"weights": dict(zip(keys, w.tolist(), strict=True)), "mix": _mix_label(keys, w),
                "fit_hit": _clean(fit_hit[i]), "fit_n": int(fit_n[i]),
                "check_hit": _clean(chk_hit[i]) if chk_n[i] else None, "check_n": int(chk_n[i]),
                "all_hit": _clean(all_hit[i])}  # fmt: skip

    chk_days = len(order[chk_sl])
    se = 0.5 / math.sqrt(max(chk_days / h, 1.0))
    top_check = [chk_hit[i] for i in top if chk_n[i] and not np.isnan(chk_hit[i])]
    best_fit = float(fit_hit[top[0]]) if top else None
    lo, hi = _clean(np.nanpercentile(lucky, 50)), _clean(np.nanpercentile(lucky, 95))
    if not top:
        verdict = "no mix had enough days with a call to judge"
    elif best_fit <= hi:
        verdict = "luck"
    elif top_check and float(np.mean(top_check)) > 0.5 + 1.96 * se:
        verdict = "holds"
    else:
        verdict = "no_hold"
    return {
        "symbol": symbol, "horizon": h, "horizons": horizons, "tested": len(mixes), "available": avail,
        "split": {"fit_from": _clean(df["as_of"].to_numpy()[fit_rows[0]]) if len(fit_rows) else None,
                  "fit_to": _clean(df["as_of"].to_numpy()[fit_rows[-1]]) if len(fit_rows) else None,
                  "check_from": _clean(df["as_of"].to_numpy()[order[chk_sl][0]]) if chk_days else None,
                  "check_to": _clean(df["as_of"].to_numpy()[order[chk_sl][-1]]) if chk_days else None,
                  "fit_days": len(fit_rows), "check_days": int(chk_days),
                  "fit_periods": len(fit_rows) / h, "check_periods": chk_days / h},
        "luck": {"best_median": lo, "best_p95": hi, "check_band": [0.5 - 1.96 * se, 0.5 + 1.96 * se]},
        "default": row(di) if di is not None else None, "top": [row(i) for i in top],
        "top_check_avg": float(np.mean(top_check)) if top_check else None, "verdict": verdict,
    }  # fmt: skip


# ------------------------------------------------------------------ prediction test
def _ic(a: pd.Series, b: pd.Series) -> float | None:
    ok = a.notna() & b.notna()
    if ok.sum() < 10:
        return None
    ra, rb = a[ok].rank(), b[ok].rank()
    if ra.std() == 0 or rb.std() == 0:
        return None
    return float(np.corrcoef(ra, rb)[0, 1])


def _component_ics(conn, m: str, model: str, h: int, start: dt.date) -> list[dict]:
    """Per component: how well its score alone lined up with the actual moves (rank
    correlation per day, averaged), with a t-value from non-overlapping periods."""
    df = data.query(
        """SELECT p.as_of, p.components, o.total, o.actual_excess
           FROM prediction_marks p JOIN prediction_outcomes o
             ON o.model = p.model AND o.market = p.market AND o.as_of = p.as_of AND o.symbol = p.symbol
           WHERE p.model = %s AND p.market = %s AND o.horizon = %s AND p.as_of >= %s
             AND o.actual_excess IS NOT NULL""",
        (model, m, h, start), conn)  # fmt: skip
    if df.empty:
        return []
    comps = pd.DataFrame(list(df["components"]), index=df.index).astype(float)
    comps["total"] = df["total"].astype(float)
    out = []
    for k in comps.columns:
        daily = pd.Series({d: _ic(comps.loc[g.index, k], g["actual_excess"])
                           for d, g in df.groupby("as_of")}, dtype=float).dropna().sort_index()  # fmt: skip
        if daily.empty:
            continue
        if (
            k in marks.DEDUCT
        ):  # a good deduction is one that predicts the *lag*: flip so + always helps
            daily = -daily
        indep = daily.iloc[::h]
        sd = indep.std(ddof=1) if len(indep) > 2 else float("nan")
        t = (
            float(indep.mean() / (sd / math.sqrt(len(indep))))
            if sd and math.isfinite(sd) and sd > 0
            else None
        )
        label = "Total marks" if k == "total" else marks.COMPONENTS.get(k, {}).get("label", k)
        out.append({"key": k, "label": label, "source": marks.COMPONENTS.get(k, {}).get("source"),
                    "ic": float(daily.mean()), "positive_days": float((daily > 0).mean()),
                    "days": len(daily), "independent": len(indep), "t": t, "deduct": k in marks.DEDUCT,
                    "coverage": float(comps[k].notna().mean())})  # fmt: skip
    return sorted(out, key=lambda r: (r["key"] != "total", -(r["ic"] or 0)))


def prediction_test(conn, m: str, model: str | None = None, horizon: int = 20) -> dict:
    """Everything the Prediction test page shows for one market, model and horizon."""
    runs = data.query(
        """SELECT id, model, created_at, start_date, end_date, horizons, weights, params, summary
           FROM prediction_runs WHERE market = %s ORDER BY id DESC LIMIT 200""", (m,), conn)  # fmt: skip
    if runs.empty:
        raise NoData(f"The prediction hasn't been tested yet for {MKT_NAME[m]}.",
                     f"Click “Run the test now” below, or run `jineeei predict-eval --market {m}` on the "
                     "server (a few minutes). After that it updates every night.")  # fmt: skip
    models = list(dict.fromkeys(runs["model"]))
    model = model if model in models else ("marks" if "marks" in models else models[0])
    mr = runs.loc[runs["model"] == model]
    run = mr.iloc[0]
    horizons = [int(x) for x in run["horizons"]]
    h = horizon if horizon in horizons else (20 if 20 in horizons else horizons[-1])
    start = pd.Timestamp(run["start_date"]).date()
    q = (model, m, h, start)
    acc = data.query(
        """SELECT as_of, n, hit_rate, rank_ic, slope, top10_excess, top_decile_excess,
                  bottom_decile_excess, spread, mae FROM prediction_accuracy
           WHERE model = %s AND market = %s AND horizon = %s AND as_of >= %s ORDER BY as_of""",
        q, conn)  # fmt: skip
    dec = data.query(
        """WITH o AS (SELECT total, predicted_excess, actual_excess, hit,
                             ntile(10) OVER (PARTITION BY as_of ORDER BY total) AS decile
                      FROM prediction_outcomes
                      WHERE model = %s AND market = %s AND horizon = %s AND as_of >= %s
                        AND actual_excess IS NOT NULL AND total IS NOT NULL)
           SELECT decile, count(*) AS n, avg(total) AS marks, avg(actual_excess) AS actual,
                  avg(predicted_excess) AS predicted, avg(hit::int) AS hit_rate
           FROM o GROUP BY decile ORDER BY decile""", q, conn)  # fmt: skip
    pending = data.query(
        """SELECT as_of, count(*) AS n FROM prediction_outcomes
           WHERE model = %s AND market = %s AND horizon = %s AND actual_return IS NULL
           GROUP BY as_of ORDER BY as_of""", q[:3], conn)  # fmt: skip
    latest = data.query(
        """SELECT o.symbol, o.total, o.predicted_excess, p.rank FROM prediction_outcomes o
           JOIN prediction_marks p ON p.model = o.model AND p.market = o.market
                AND p.as_of = o.as_of AND p.symbol = o.symbol
           WHERE o.model = %s AND o.market = %s AND o.horizon = %s
             AND o.as_of = (SELECT max(as_of) FROM prediction_outcomes WHERE model = %s AND market = %s)
           ORDER BY o.total DESC NULLS LAST LIMIT 10""", (model, m, h, model, m), conn)  # fmt: skip
    # growth of the top 10 vs the market, chaining non-overlapping holding periods
    growth, cum = [], 0.0
    for r in acc.iloc[::h].itertuples():
        if r.top10_excess is not None and math.isfinite(r.top10_excess):
            cum = (1 + cum) * (1 + r.top10_excess) - 1
            growth.append({"as_of": _clean(r.as_of), "cum": cum, "step": r.top10_excess})
    comp_key = (f"ptest-comp-{m}", model, h, int(run["id"]))
    components = CACHE.get(comp_key, lambda: _component_ics(conn, m, model, h, start))
    summary = run["summary"] or {}
    history = [{"run_id": int(r.id), "created": _clean(r.created_at), "end": _clean(r.end_date),
                **{k: (r.summary or {}).get(str(h), {}).get(k)
                   for k in ("verdict", "hit_rate", "rank_ic", "top10_excess", "days")}}
               for r in mr.head(30).itertuples()]  # fmt: skip
    return {
        "market": m, "model": model, "models": models, "horizon": h, "horizons": horizons,
        "run": {"id": int(run["id"]), "created": _clean(run["created_at"]),
                "start": _clean(run["start_date"]), "end": _clean(run["end_date"]),
                "weights": run["weights"], "params": run["params"]},
        "summary": summary.get(str(h), {}), "all_summaries": summary,
        "daily": records(acc), "deciles": records(dec), "growth": growth,
        "components": components, "latest": records(latest),
        "latest_as_of": _clean(pending["as_of"].iloc[-1]) if len(pending) else None,
        "pending": {"days": len(pending), "predictions": int(pending["n"].sum()) if len(pending) else 0},
        "history": history,
    }  # fmt: skip


def prediction_test_day(conn, m: str, model: str, horizon: int, day: dt.date) -> dict:
    """One session in detail: the best- and worst-marked stocks, predicted vs actual."""
    df = data.query(
        """SELECT symbol, total, predicted_excess, actual_return, actual_excess, hit, target_date
           FROM prediction_outcomes WHERE model = %s AND market = %s AND horizon = %s AND as_of = %s
           ORDER BY total DESC NULLS LAST""", (model, m, horizon, day), conn)  # fmt: skip
    if df.empty:
        raise NoData(f"No predictions stored for {day.isoformat()}.", "Pick a day from the table.")
    df["rank"] = np.arange(1, len(df) + 1)
    acc = data.query(
        """SELECT n, hit_rate, rank_ic, top10_excess, spread FROM prediction_accuracy
           WHERE model = %s AND market = %s AND horizon = %s AND as_of = %s""",
        (model, m, horizon, day), conn)  # fmt: skip
    return {"as_of": day.isoformat(), "horizon": horizon, "n": len(df),
            "target_date": _clean(df["target_date"].dropna().iloc[0]) if df["target_date"].notna().any() else None,
            "accuracy": records(acc)[0] if len(acc) else None,
            "top": records(df.head(15)), "bottom": records(df.tail(15).iloc[::-1])}  # fmt: skip


def prediction_stocks(conn, m: str, model: str = "marks", horizon: int = 20) -> dict:
    """Stocks where the marks called the direction right (worked) and wrong (failed) over the
    test window, with what the failed ones have in common."""
    from ..research import predict_eval as pe

    df = data.query(
        """SELECT symbol, name, window_start, window_end, n, n_eff, hit_rate, z, status, clear,
                  avg_marks, avg_predicted, avg_actual, edge, bias, traits
           FROM prediction_stocks WHERE model = %s AND market = %s AND horizon = %s""",
        (model, m, horizon), conn)  # fmt: skip
    if df.empty:
        raise NoData(f"No per-stock results for {MKT_NAME[m]} yet.",
                     f"Run `jineeei predict-eval --market {m}` (or “Run the test now”) to build them.")  # fmt: skip
    tr = pd.DataFrame(list(df["traits"]), index=df.index)
    flat = pd.concat([df.drop(columns="traits"), tr], axis=1)
    labels = {k: v.get("label", k) for k, v in marks.COMPONENTS.items()}
    prof = pe.failure_profile(flat, labels)
    luck = pe.luck_expectation(flat)
    keep = [
        "symbol",
        "name",
        "status",
        "clear",
        "n",
        "n_eff",
        "hit_rate",
        "z",
        "avg_marks",
        "avg_predicted",
        "avg_actual",
        "edge",
        "bias",
        "sector",
        "vol",
        "beta",
        "size_pct",
    ]
    rows = flat[[c for c in keep if c in flat.columns]].sort_values("hit_rate", ascending=False)
    return {
        "market": m, "model": model, "horizon": horizon,
        "window": {"start": _clean(df["window_start"].iloc[0]), "end": _clean(df["window_end"].iloc[0])},
        "rules": {"worked": pe.WORKED_HIT, "failed": pe.FAILED_HIT, "min_days": pe.MIN_STOCK_DAYS},
        "counts": {"stocks": len(flat), "worked": int((flat["status"] == "worked").sum()),
                   "failed": int((flat["status"] == "failed").sum()),
                   "mixed": int((flat["status"] == "mixed").sum()),
                   "clear_worked": int(((flat["status"] == "worked") & flat["clear"]).sum()),
                   "clear_failed": int(((flat["status"] == "failed") & flat["clear"]).sum())},
        "luck": luck, "median_independent": float(flat["n_eff"].median()),
        "profile": prof, "stocks": records(rows),
    }  # fmt: skip


def prediction_stocks_csv(conn, m: str, model: str, horizon: int) -> str:
    """Everything per stock, traits included, for a spreadsheet."""
    df = data.query(
        """SELECT symbol, name, status, clear, n, n_eff, hit_rate, z, avg_marks, avg_predicted,
                  avg_actual, edge, bias, traits FROM prediction_stocks
           WHERE model = %s AND market = %s AND horizon = %s ORDER BY hit_rate DESC, edge DESC""",
        (model, m, horizon), conn)  # fmt: skip
    if df.empty:
        raise NoData(
            f"No per-stock results for {MKT_NAME[m]} yet.", "Run the prediction test first."
        )
    tr = pd.DataFrame(list(df["traits"]), index=df.index)
    return pd.concat([df.drop(columns="traits"), tr], axis=1).to_csv(index=False)


def expected_return_info(run: dict | None, m: str) -> dict | None:
    """What the "Expected 2-week return" column means and whether the model behind it is trusted: its target (minus the benchmark or not), the
    verdict of its held-out weeks (`passed` = it beat random stocks and the most volatile stocks on the basket mean and median after costs)."""
    if not run:
        return None
    rr = run.get("returns") or {}
    ep = (run.get("params") or {}).get("expected_return") or {}
    if not rr and not ep:
        return None
    target = rr.get("target") or ep.get("target") or "ret10_x"
    return {"target": target, "relative": target == "ret10_x", "benchmark": returns.benchmark_name(returns.load_config(), m), "status": rr.get("status") or ep.get("status"),
            "trusted": rr.get("status") == "passed", "why": rr.get("why") or rr.get("reason") or ep.get("note"), "rank_by": rr.get("rank_by"), "kind": rr.get("kind") or ep.get("kind"),
            "scored": ep.get("scored")}  # fmt: skip


def market_forecast(conn, m: str) -> dict | None:
    """The market's own direction forecast (research/market_direction.py), kept apart from the stocks' expected returns: per horizon the model that
    beat luck (or the base rate when none did), its chance of a rise and expected move with the 80% range. None when it was never run."""
    from ..research import market_direction

    try:
        r = market_direction.latest(conn, m)
    except Exception:  # noqa: BLE001 - the Recommended page must load without it
        conn.rollback()
        return None
    if not r or not r.get("ok"):
        return None
    out = []
    for label, h in (r.get("horizons") or {}).items():
        if not h.get("ok"):
            continue
        models = (h.get("now") or {}).get("models") or {}
        key = h.get("use") or "base"
        v = models.get(key)
        if not v:
            continue
        out.append({"horizon": label, "days": h.get("days"), "model": key, "edge": bool(h.get("use")), "p_up": v.get("p_up"), "expected_move": v.get("expected_move"), "lo": v.get("lo"), "hi": v.get("hi")})
    return {"as_of": r.get("as_of"), "horizons": out} if out else None


def pool_view(conn, m: str) -> dict:
    """The Recommended pool (who put each stock there) joined with the latest model run: the
    5 to 10 chosen stocks first, every model's track record on history, and how it was judged."""
    last = last_session(conn, m)
    if last is None:
        raise NoData(f"No {MKT_NAME[m]} prices in the database yet.", "Run the backfill first.")
    entries = pool.active(conn, m, last)
    row = conn.execute(
        "SELECT id, created_at, as_of, params, models, picks, walk, note, top FROM pool_runs "
        "WHERE market = %s ORDER BY created_at DESC LIMIT 1", (m,)).fetchone()  # fmt: skip
    run = None
    scored: dict[str, dict] = {}
    top: list[dict] = []
    if row:
        rid, created, as_of, params, models, picks, walk, note, top = row
        top = top or []
        scored = {p["symbol"]: p for p in picks or []}
        run = {"id": rid, "created_at": created.isoformat(timespec="seconds"), "as_of": as_of,
               "params": params, "models": models, "note": note,
               "folds": len((walk or {}).get("folds", [])), "from": (walk or {}).get("from"),
               "to": (walk or {}).get("to"), "random": (walk or {}).get("random"),
               "voters": (walk or {}).get("voters"), "ok": bool((walk or {}).get("ok")),
               "integrated": (walk or {}).get("integrated"), "returns": (walk or {}).get("returns")}  # fmt: skip
    symbols = sorted({e["symbol"] for e in entries} | set(scored) | {t["symbol"] for t in top})
    names = dict(conn.execute("SELECT symbol, name FROM instruments WHERE market = %s AND symbol = ANY(%s)",
                              (m, symbols)).fetchall()) if symbols else {}  # fmt: skip
    out = []
    for e in entries:
        r = scored.get(e["symbol"], {})
        out.append({"symbol": e["symbol"], "name": names.get(e["symbol"]), "sources": e["sources"],
                    "entries": e["entries"], "first_added": e["first_added"], "last_added": e["last_added"],
                    "scored": bool(r.get("scored")), "chosen": bool(r.get("chosen")), "weak": bool(r.get("weak")),
                    "close": r.get("close"), "ensemble_pct": r.get("ensemble_pct"), "agree": r.get("agree"),
                    "voters": r.get("voters"), "p": r.get("p"), "pct": r.get("pct"),
                    "days_to_event": r.get("days_to_event"), "why": r.get("why"), "exp": r.get("exp")})  # fmt: skip
    out.sort(
        key=lambda r: (not r["chosen"], -(r["ensemble_pct"] or 0), -len(r["sources"]), r["symbol"])
    )
    ev = evaluator.latest(conn, m, symbols) if symbols else {}
    for r in out:
        r["evaluation"] = ev.get(r["symbol"])
    in_pool = {e["symbol"]: e["sources"] for e in entries}
    chosen = {r["symbol"] for r in out if r["chosen"]}
    top = [t | {"name": names.get(t["symbol"]), "sources": in_pool.get(t["symbol"], []),
                "chosen": t["symbol"] in chosen, "evaluation": ev.get(t["symbol"])} for t in top]  # fmt: skip
    rec_top = pool_eval.recommended_top(conn, m, timing=False)
    rec = {r["symbol"]: r["rank"] for r in rec_top["rows"]}
    recx = {r["symbol"]: r for r in rec_top["rows"]}
    held = pool_eval.held_map(conn, m)
    tcfg = stage.load_config(m)
    tm = stage.annotate(conn, m, run["as_of"] if run else last,
                        [r["symbol"] for r in out] + [t["symbol"] for t in top], tcfg)  # fmt: skip
    reg = lanes.registry(conn, m)
    ln = lanes.for_symbols(conn, m, [r["symbol"] for r in out] + [t["symbol"] for t in top], run["as_of"] if run else last, reg=reg)
    for r in out:
        r["rec_rank"] = rec.get(r["symbol"])
        r["timing"] = tm.get(r["symbol"])
        r["lanes"] = ln.get(r["symbol"])
        r["held"] = held.get(r["symbol"])
        r["skip_reason"] = (recx.get(r["symbol"]) or {}).get("skip_reason")
    top = [t | {"rec_rank": rec.get(t["symbol"]), "timing": tm.get(t["symbol"]), "lanes": ln.get(t["symbol"]), "held": held.get(t["symbol"]),
                "skip_reason": (recx.get(t["symbol"]) or {}).get("skip_reason")} for t in top]  # fmt: skip
    byx = {t["symbol"]: t for t in top} | {r["symbol"]: r for r in out}
    rec_names = dict(conn.execute("SELECT symbol, name FROM instruments WHERE market = %s AND symbol = ANY(%s)", (m, list(recx))).fetchall()) if recx else {}
    recommended = [{"symbol": x["symbol"], "rank": x["rank"], "orig_rank": x.get("orig_rank"), "sector": x.get("sector"), "held": x.get("held"),
                    "skip_reason": x.get("skip_reason"), "name": rec_names.get(x["symbol"]), "close": x.get("close"),
                    "chance": x.get("chance"), "order_score": x.get("order_score"), "exp": x.get("exp"),
                    **{k: (byx.get(x["symbol"]) or {}).get(k) for k in ("timing", "lanes", "evaluation", "agree", "voters", "ensemble_pct", "why")}}
                   for x in rec_top["rows"]]  # fmt: skip
    nxt = paper.next_session(conn, m, last)
    opens = paper.opens_at(m, nxt)
    stale = bool(run) and run["as_of"] != last  # the ranking is older than the latest prices
    why = None
    if not run:
        why = "The pool hasn't been ranked yet."
    elif stale:
        why = f"The last ranking is from the {run['as_of']:%d %b} close, the latest prices are from {last:%d %b}. Rank again first."
    elif paper.now_utc() >= opens:
        why = (f"The {nxt:%d %b} market open has passed, so a list from the {last:%d %b} close would be decided "
               "with hindsight. The next ranking is saved to Paper test automatically before the next open.")  # fmt: skip
    return _clean_all({"market": m, "as_of": last, "pool": out, "run": run, "top": top,
                       "recommended": recommended, "recommended_order": rec_top.get("order"),
                       "expected": expected_return_info(run, m), "market_forecast": market_forecast(conn, m), "sector_skipped": rec_top.get("sector_skipped") or [], "stage_excluded": rec_top.get("stage_excluded") or [], "driver_warning": rec_top.get("driver_warning"),
                       "diversify": pool_eval.diversify_config(),
                       "paper": {"ok": why is None, "why": why, "entry_date": nxt, "opens_at": opens.isoformat()},
                       "labels": pool.SOURCE_LABEL, "sources": list(pool.SOURCES),
                       "stage_rules": {"labels": stage.LABELS, **tcfg["stage"], "limit_below": tcfg["hint"]["limit_below"]},
                       "target": pool_eval.TARGET, "stop": pool_eval.STOP, "horizon": pool_eval.HORIZON,
                       "top_k": pool_eval.TOP_K, "active_days": pool.ACTIVE_DAYS,
                       "evaluated_at": max((v["created_at"] for v in ev.values()), default=None),
                       "lanes": lanes_view(conn, m), "lane_registry": lanes.view(conn, m),
                       "lightgbm": pool_eval.lightgbm_available()})  # fmt: skip


def lanes_view(conn, m: str) -> list[dict]:
    """The experimental lanes beside the top 10 (hub plan): today the mover model's "Before the rally". Each lane has its
    own verdict and paper-shadow record. A lane never enters `pool_eval.recommended_top` while it is experimental."""
    from ..research import mover_model

    cfg = mover_model.load_config()
    out = []
    for h in (10, 5):
        recipe = mover_model.recipe_of(m, h)
        run = mover_model.latest_run(conn, m, recipe)
        if run is None:
            if h == 10:
                out.append({"key": "rally", "recipe": recipe, "title": "Before the rally", "status": "not_run",
                            "horizon": h, "picks": [], "approved": False})  # fmt: skip
            continue
        picks = run["picks"][: cfg["top_k"]]
        symbols = [p["symbol"] for p in picks]
        names = dict(conn.execute("SELECT symbol, name FROM instruments WHERE market = %s AND symbol = ANY(%s)",
                                  (m, symbols)).fetchall()) if symbols else {}  # fmt: skip
        ev = evaluator.latest(conn, m, symbols) if symbols else {}
        tm = stage.annotate(conn, m, run["as_of"], symbols, stage.load_config(m)) if symbols else {}
        appr = mover_model.approved(cfg, recipe)
        walk = run["walk"] or {}
        best = walk.get("best")
        hold = (walk.get("models", {}).get(best) or {}).get("hold") if best else None
        out.append({
            "key": "rally" if h == 10 else f"rally{h}", "recipe": recipe, "title": "Before the rally" + ("" if h == 10 else f" ({h} sessions)"),
            "horizon": h, "approved": appr, "status": "approved" if appr and run["status"] == "passed_gate" else run["status"],
            "as_of": run["as_of"], "created_at": run["created_at"], "note": run["note"], "gate": run["gate"],
            "ok": bool(walk.get("ok")), "reason": walk.get("reason"),
            "target": run["params"].get("target"), "stop": run["params"].get("stop"),
            "held_out_from": walk.get("held_out_from"), "base_hit": walk.get("base_hit"), "best": best, "hold": hold,
            "baselines": {k: v.get("hold") for k, v in (walk.get("baselines") or {}).items()},
            "random": (walk.get("baselines") or {}).get("random", {}).get("hold"),
            "shadow": paper.lane_record(conn, m, recipe),
            "picks": [p | {"name": names.get(p["symbol"]), "timing": tm.get(p["symbol"]), "evaluation": ev.get(p["symbol"])}
                      for p in picks],
        })  # fmt: skip
    out.append(catalyst_lane(conn, m))
    out.append(new_listing_lane(conn, m))
    return out


def new_listing_lane(conn, m: str) -> dict:
    """Phase E: the "New listings" lane: the pool's `new_listing` entries with their age, high since listing, lock-up dates and
    Evaluator mark, and which one is today's wildcard (the same `wildcard_pick` the Trades buy day uses)."""
    rec = pool_eval.recommended_top(conn, m, timing=False)
    as_of = rec["run"]["as_of"] if rec["run"] else paper.last_session(conn, m)
    base = {"key": "listings", "kind": "listings", "title": "New listings", "status": "experimental", "approved": False,
            "as_of": as_of, "ok": as_of is not None, "picks": [], "wildcard_count": pool_eval.wildcard_count()}
    if as_of is None:
        return base | {"reason": "No prices yet."}
    cands = pool_eval.wildcards(conn, m, as_of)
    symbols = [c["symbol"] for c in cands]
    ev = evaluator.latest(conn, m, symbols) if symbols else {}
    wild = {c["symbol"] for c in pool_eval.wildcard_pick(conn, m, as_of, cands, ev)} if base["wildcard_count"] else set()
    tm = stage.annotate(conn, m, as_of, symbols, stage.load_config(m)) if symbols else {}
    names = dict(conn.execute("SELECT symbol, name FROM instruments WHERE market = %s AND symbol = ANY(%s)", (m, symbols)).fetchall()) if symbols else {}  # fmt: skip
    cols = ["age", "near_high_l", "base_len", "base_depth", "mom_l"]
    feat = {r[0]: dict(zip(cols, r[1:], strict=True)) for r in conn.execute(
        f"SELECT DISTINCT ON (symbol) symbol, {', '.join(cols)} FROM features_daily WHERE market = %s AND symbol = ANY(%s) AND as_of <= %s "
        "ORDER BY symbol, as_of DESC", (m, symbols, as_of)).fetchall()} if symbols else {}  # fmt: skip
    kinds = dict(conn.execute("SELECT symbol, listing_kind FROM instruments WHERE market = %s AND symbol = ANY(%s)", (m, symbols)).fetchall()) if symbols else {}  # fmt: skip
    rows = []
    for c in cands:
        sym = c["symbol"]
        lock = new_listings.upcoming(conn, m, sym, as_of - dt.timedelta(days=3), as_of + dt.timedelta(days=400))
        rows.append(c | {"name": names.get(sym), "timing": tm.get(sym), "evaluation": ev.get(sym), "features": feat.get(sym) or {},
                         "listing_kind": kinds.get(sym), "lockups": lock[:3], "wildcard": sym in wild})  # fmt: skip
    return base | {"picks": rows, "shadow": paper.lane_record(conn, m, "wildcard", like="tsh-%-wildcard"),
                   "note": "Not part of the model ranking: a lane of its own, judged on its own record."}


def catalyst_lane(conn, m: str) -> dict:
    """Phase D: "Results in 10 sessions", momentum leaders with a confirmed results date 8-12 sessions ahead. Computed from
    what is stored (no run needed); its paper shadow is saved by `jineeei catalyst` / the nightly process."""
    cfg = catalyst.load_config()
    recipe = catalyst.recipe_of(m)
    u = catalyst.upcoming(conn, m, None, cfg)
    picks = u["rows"][: cfg["top_k"]]
    symbols = [p["symbol"] for p in picks]
    names = dict(conn.execute("SELECT symbol, name FROM instruments WHERE market = %s AND symbol = ANY(%s)",
                              (m, symbols)).fetchall()) if symbols else {}  # fmt: skip
    ev = evaluator.latest(conn, m, symbols) if symbols else {}
    tm = stage.annotate(conn, m, u["as_of"], symbols, stage.load_config(m)) if symbols and u["as_of"] else {}
    appr = catalyst.approved(cfg, recipe)
    return {"key": "catalyst", "kind": "catalyst", "recipe": recipe, "title": "Results in 10 sessions",
            "status": "approved" if appr else "experimental", "approved": appr, "as_of": u["as_of"], "ok": u["as_of"] is not None,
            "reason": u["reason"], "skipped": u["skipped"], "window": [cfg["window_min"], cfg["window_max"]],
            "note": (cfg.get("notes") or {}).get(m.lower()), "shadow": paper.lane_record(conn, m, recipe),
            "picks": [p | {"name": names.get(p["symbol"]), "timing": tm.get(p["symbol"]), "evaluation": ev.get(p["symbol"])}
                      for p in picks]}  # fmt: skip


# ------------------------------------------------------------------ results studies
def _results_inputs(conn, m: str, years: int) -> dict:
    """Prices, filings, quarters and the price panel, loaded once per market, history and session."""
    last = last_session(conn, m)
    if last is None:
        raise NoData(f"No {MKT_NAME[m]} prices in the database yet.", "Run the backfill first.")

    def build():
        inp = strong_results.load(conn, m, years)
        if inp.get("ok"):
            inp["panel"] = results_study.Panel(inp["px"])
        return inp

    inp = CACHE.get(("results-inp", m, years, last), build)
    if not inp.get("ok"):
        raise NoData(inp.get("reason", "Nothing to study yet."),
                     "Build the liquid universes first (Data page → Rebuild recent universes).")  # fmt: skip
    return inp


def results_view(conn, m: str, years: int = 5) -> dict:
    """Results event study: run-up, reaction (sell the news) and drift after the reaction."""
    inp = _results_inputs(conn, m, years)

    def build():
        panel = inp["panel"]
        ev = results_study.event_table(panel, inp["filings"], None, inp["quarters"], inp["valuation"],
                                       inp["sectors"], inp.get("cashflow"))  # fmt: skip
        return results_study.study(panel, ev, m)

    r = CACHE.get(("results", m, years, inp["end"]), build)
    if not r.get("ok"):
        raise NoData(r.get("reason", "Not enough results filings yet."),
                     "India: let the fundamentals collector fill results and run `jineeei news --days 90`; "
                     "US: run `jineeei us-events --from 2021-01-01`.")  # fmt: skip
    return _jsonify(r | {"years": years})


def strong_view(conn, m: str, years: int = 5, **kw) -> dict:
    """The Strong-results rule on history, plus the stocks that qualify now."""
    inp = _results_inputs(conn, m, years)
    p = strong_results.SParams(**kw).resolved(m)

    def build():
        panel, qt = inp["panel"], inp["quarters"]
        ev = strong_results.build_events(panel, qt, p, inp.get("news"), inp["filings"], inp["valuation"],
                                         inp["sectors"])  # fmt: skip
        r = strong_results.study(panel, ev, qt, m, p)
        r["current"] = strong_results.current_from(
            panel, qt, p, inp.get("news"), inp["filings"], inp["end"], m
        )
        return r

    key = ("strong", m, years, inp["end"], tuple(sorted(kw.items())))
    r = CACHE.get(key, build)
    in_pool = {sym for (sym,) in conn.execute(
        "SELECT DISTINCT symbol FROM recommended_pool WHERE market = %s AND source = 'results' AND removed_at IS NULL "
        "AND added_on >= %s", (m, inp["end"] - dt.timedelta(days=pool.ACTIVE_DAYS)))}  # fmt: skip
    cur = [x | {"in_pool": x["symbol"] in in_pool} for x in r.get("current") or []]
    return _jsonify(r | {"current": cur, "years": years, "pool_days": strong_results.POOL_DAYS})


def nowcast_view(conn, m: str, years: int = 5, **kw) -> dict:
    """The results nowcast: coverage of the business updates read so far, accuracy, the history test
    and the stocks that pass the rule now. Returns the coverage even when there is too little to test."""
    inp = _results_inputs(conn, m, years)
    p = nowcast.NParams(**kw).resolved(m)
    upd = nowcast.load_updates(conn, m, p.min_conf)
    cov = nowcast.coverage(conn, m)

    def build():
        return nowcast.run(conn, m, years, p, inp=inp | {"updates": upd, "coverage": cov})

    key = ("nowcast", m, years, inp["end"], len(upd), json.dumps(cov, default=str, sort_keys=True), tuple(sorted(kw.items())))
    r = CACHE.get(key, build)
    in_pool = {sym for (sym,) in conn.execute(
        "SELECT DISTINCT symbol FROM recommended_pool WHERE market = %s AND source = 'nowcast' AND removed_at IS NULL "
        "AND added_on >= %s", (m, inp["end"] - dt.timedelta(days=pool.ACTIVE_DAYS)))}  # fmt: skip
    cur = [x | {"in_pool": x["symbol"] in in_pool} for x in r.get("current") or []]
    return _jsonify(r | {"coverage": cov, "current": cur, "years": years, "filers": r.get("filers") or nowcast.filers(upd)[:60]})


def nowcast_review(conn, m: str) -> dict:
    return _jsonify({"rows": business_updates.review_queue(conn, m, 100), "status": business_updates.status(conn, m),
                     "min_confidence": business_updates.MIN_CONFIDENCE})  # fmt: skip


def _clean_all(v):
    if isinstance(v, dict):
        return {k: _clean_all(x) for k, x in v.items()}
    if isinstance(v, list | tuple):
        return [_clean_all(x) for x in v]
    return _clean(v)
