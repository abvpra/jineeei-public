"""The integrated model's paper shadow (review fixes C, 24 Nov 2026).

The integrated LightGBM only ranks Recommended when its gate passes, so while it is a challenger it has no record of its own and the lane
review could never judge it. Every nightly pool run now also saves the integrated ensemble's top picks of the liquid universe as a paper
list (rules ["integrated"], lane `model:integrated`), tracked with the pool's own exits and set against a random control like every other
lane. It changes nothing a stock is shown or bought on. The picks are chosen before the outcome is known (the last stored session's data)."""

from __future__ import annotations

import datetime as dt
import logging

import pandas as pd

from . import paper

log = logging.getLogger(__name__)
TOP = 5
RULE = "integrated"


def top_symbols(latest: pd.DataFrame, voters: list[str], n: int = TOP) -> list[str]:
    """The `n` liquid stocks the integrated models rank highest on the latest feature day (mean of their percentile ranks; ties broken by symbol)."""
    cols = [f"r_{v}" for v in voters if f"r_{v}" in latest]
    if latest.empty or not cols:
        return []
    ens = latest[cols].mean(axis=1)
    d = pd.DataFrame({"symbol": latest["symbol"].astype(str), "score": ens.to_numpy(float)}).dropna()
    d = d.sort_values(["score", "symbol"], ascending=[False, True], kind="stable")
    return d["symbol"].head(n).tolist()


def save(conn, market: str, as_of: dt.date, symbols: list[str], now: dt.datetime | None = None) -> dict:
    """Saves `symbols` as the day's integrated paper list. Never raises: a locked or empty list is a result, not an error."""
    if not symbols:
        return {"created": False, "reason": "no integrated scores"}
    try:
        params, pol = paper.list_exits(market)
        got = paper.latest_picks(conn, market, as_of, chosen={RULE: symbols})
        for p in got["picks"]:
            p["rules"] = [RULE]
        key = "lane-integrated-" + ("hold" if pol == "p_hold" else paper.list_key(params))
        return paper.save_list(conn, market, as_of, key, "Integrated model (paper shadow)", "lane", params, got["picks"], got["eligible"],
                               now=now, exit_policy=pol)  # fmt: skip
    except paper.Locked as e:
        return {"created": False, "reason": str(e)}
    except Exception as e:  # a shadow must never stop the pool run
        log.exception("integrated shadow failed")
        conn.rollback()
        return {"created": False, "reason": f"{type(e).__name__}: {e}"[:200]}


