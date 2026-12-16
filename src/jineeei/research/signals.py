"""Signals registry (ML plan P5): every algo's daily ranked list in one table, `signals_daily`.

A signal is just a name: each session it ranks stocks (rank 1 = first pick, `score` higher = better).
The weekly-basket evaluator (research/baskets.py) scores every signal the same way, so a new algo
(an ML recipe, an owner idea) is one more name written with `write()`.

Built-in signals are copied from features_daily by `sync()` (the numbers are already there):
  marks_default      Marks total under config/marks.toml weights, stocks with coverage >= 60% only
  movers_<rule>      each Movers rule's score and order (momentum, breakout_volume, post_event, ...)
Only the top TOP_KEEP of each day are kept; the evaluator needs a handful per week.
"""

from __future__ import annotations

import datetime as dt

import numpy as np
import pandas as pd

from . import features, marks, movers

TOP_KEEP = 50
RESYNC_DAYS = 10  # the last days are copied again each run (feature rows can be rebuilt)


def builtins(market: str) -> dict[str, dict]:
    """name -> {sql score column, sql rank column, extra condition, description}."""
    out = {
        "marks_default": {
            "score": "marks_total",
            "rank": "marks_rank",
            "where": f"marks_coverage >= {marks.ELIGIBLE_COVERAGE}",
            "about": "Marks total, default weights (stocks with >= 60% of the data)",
        }
    }
    for k in features.RULE_NAMES:
        about = movers.RULES[k].get("label", k)
        out[f"movers_{k}"] = {
            "score": f"rule_{k}",
            "rank": f"rule_{k}_rank",
            "where": "TRUE",
            "about": f"Movers rule: {about}",
        }
    return out


def sync(wconn, market: str, rebuild: bool = False, top: int = TOP_KEEP) -> dict:
    """Copy the built-in signals from features_daily into signals_daily (new days + the last few)."""
    done: dict[str, int] = {}
    for name, b in builtins(market).items():
        since = None
        if not rebuild:
            last = wconn.execute("SELECT max(as_of) FROM signals_daily WHERE market = %s AND signal = %s",
                                 (market, name)).fetchone()[0]  # fmt: skip
            since = last - dt.timedelta(days=RESYNC_DAYS) if last else None
        cond = "AND as_of >= %(s)s" if since else ""
        p = {"m": market, "n": name, "s": since, "top": top}
        wconn.execute(
            f"DELETE FROM signals_daily WHERE market = %(m)s AND signal = %(n)s {cond}", p
        )
        # ranks among the stocks that pass the condition, so rank 1 is always the first pick
        cur = wconn.execute(
            f"""INSERT INTO signals_daily (market, as_of, signal, symbol, score, rank)
                SELECT market, as_of, %(n)s, symbol, score, rk FROM (
                    SELECT market, as_of, symbol, {b["score"]} AS score,
                           row_number() OVER (PARTITION BY as_of ORDER BY {b["rank"]}) AS rk
                    FROM features_daily
                    WHERE market = %(m)s AND {b["rank"]} IS NOT NULL AND {b["where"]} {cond}) x
                WHERE rk <= %(top)s""",
            p,
        )
        done[name] = cur.rowcount
    wconn.commit()
    return done


def write(wconn, market: str, signal: str, as_of: dt.date, scores: pd.Series,
          top: int = TOP_KEEP) -> int:  # fmt: skip
    """Store one day of an external signal: `scores` indexed by symbol, higher = pick first."""
    from ..db import upsert

    s = scores.astype(float)
    s = s[np.isfinite(s)].sort_values(ascending=False, kind="stable").head(top)
    wconn.execute("DELETE FROM signals_daily WHERE market = %s AND signal = %s AND as_of = %s",
                  (market, signal, as_of))  # fmt: skip
    rows = [(market, as_of, signal, sym, float(v), i + 1) for i, (sym, v) in enumerate(s.items())]
    n = upsert(wconn, "signals_daily", ["market", "as_of", "signal", "symbol", "score", "rank"],
               ["market", "as_of", "signal", "symbol"], rows)  # fmt: skip
    wconn.commit()
    return n


def names(rconn, market: str) -> list[str]:
    rows = rconn.execute(
        "SELECT DISTINCT signal FROM signals_daily WHERE market = %s ORDER BY 1", (market,)
    ).fetchall()
    return [r[0] for r in rows]
