"""Weekly-basket evaluator (ML plan P5): the owner's yardstick for every signal.

Each week, on its last session, take a signal's top N stocks (default 5), buy each at the next
session's open and hold it under the target-touch rule (labels_daily, research/features.py): sell at
the first close at +target, or at the -4% stop, else at the h-th session's close. Per signal:

  * touch rate (share reaching +target before the stop) and stop rate;
  * average trade after costs (IN 0.35%, US 0.10% round trip), win rate, average basket, worst basket;
  * base rate: the same trade on every liquid stock those weeks;
  * luck band: random baskets of the same size on the same weeks, 300 times (95% band of the average
    trade and of the touch rate). Verdict: above / inside / below the band, or too few (< 30 trades);
  * turnover and cost: picks per week, share of new names vs the previous week, average holding,
    how many weekly baskets are open at once (h sessions / 5), net edge per trade;
  * the whole grid (+5% / +10% x 5 / 10 / 15 sessions) and the headline cell by year.

Only weeks whose labels are complete count (the last ~3 weeks wait for their future). Nothing here
picks a winner on the period it reports: it scores lists already decided by each signal.
"""

from __future__ import annotations

import datetime as dt
import json

import numpy as np
import pandas as pd

from . import data, features, movers

REPS = 300
MIN_TRADES = movers.MIN_TRADES
DEFAULT_TOP = 5
DEFAULT_TARGET = 10
DEFAULT_H = 15


def week_days(rconn, market: str, start=None, end=None) -> list[pd.Timestamp]:
    """The last stored feature session of each calendar week."""
    q = "SELECT DISTINCT as_of FROM features_daily WHERE market = %s"
    p: list = [market]
    if start:
        q += " AND as_of >= %s"
        p.append(start)
    if end:
        q += " AND as_of <= %s"
        p.append(end)
    d = data.query(q + " ORDER BY 1", p, rconn)
    if d.empty:
        return []
    s = pd.to_datetime(d["as_of"])
    wk = s.dt.isocalendar()
    return list(s.groupby([wk["year"], wk["week"]]).max().sort_values())


def load(rconn, market: str, days: list[pd.Timestamp], signals: list[str]) -> tuple:
    """Labels of every liquid stock on the given days, and the signals' ranked rows."""
    lab = data.query(
        f"SELECT l.as_of, l.symbol, f.ret5, {', '.join('l.' + c for c in features.TOUCH_COLS)} "
        "FROM labels_daily l LEFT JOIN features_daily f USING (market, as_of, symbol) "
        "WHERE l.market = %s AND l.as_of = ANY(%s)",
        (market, [d.date() for d in days]),
        rconn,
    )
    sig = data.query(
        "SELECT as_of, signal, symbol, rank FROM signals_daily WHERE market = %s "
        "AND signal = ANY(%s) AND as_of = ANY(%s) ORDER BY signal, as_of, rank",
        (market, signals, [d.date() for d in days]),
        rconn,
    )
    for df in (lab, sig):
        if len(df):
            df["as_of"] = pd.to_datetime(df["as_of"])
    return lab, sig


def _cells():
    return [(t, h) for t in features.TOUCH_TARGETS for h in features.TOUCH_H]


def evaluate_signal(lab: pd.DataFrame, sig: pd.DataFrame, cost: float, top: int, target: int,
                    h: int, max_ret5: float | None = None, reps: int = REPS,
                    seed: int = 7) -> dict:  # fmt: skip
    """Stats of one signal's weekly baskets (see module doc). `lab` holds every liquid stock's labels
    on the weekly days; `sig` the signal's rows (as_of, symbol, rank)."""
    tcol, trc, hcol = f"touch{target}_{h}", f"trade{target}_{h}", f"held{target}_{h}"
    rng = np.random.default_rng(seed)
    univ = lab.loc[lab[trc].notna()]
    by_day = {d: g for d, g in univ.groupby("as_of")}
    picks, weeks, prev, new_share, missing = [], [], None, [], 0
    for d, g in sig.groupby("as_of"):
        u = by_day.get(d)
        if u is None or u.empty:  # labels not known yet for this week
            continue
        m = g.merge(u, on=["as_of", "symbol"], how="left").sort_values("rank")
        if max_ret5 is not None:
            m = m.loc[~(m["ret5"] > max_ret5)]
        missing += int(m.head(top)[trc].isna().sum())
        b = m.loc[m[trc].notna()].head(top)
        if b.empty:
            continue
        picks.append(b)
        weeks.append((d, u))
        names = set(b["symbol"])
        if prev is not None:
            new_share.append(len(names - prev) / len(names))
        prev = names
    out: dict = {"weeks": len(weeks), "trades": 0, "missing_labels": missing,
                 "params": {"top": top, "target": target, "horizon": h, "cost": cost,
                            "stop": features.TOUCH_STOP, "max_ret5": max_ret5}}  # fmt: skip
    if not picks:
        out["verdict"] = "too_few"
        return out
    P = pd.concat(picks, ignore_index=True)
    net = P[trc].to_numpy(dtype=float) - cost
    bask = P.groupby("as_of")[trc].mean() - cost
    out.update(
        trades=len(P), first_week=str(P["as_of"].min().date()), last_week=str(P["as_of"].max().date()),
        touch=float((P[tcol] == 1).mean()), stopped=float((P[tcol] == -1).mean()),
        avg_trade=float(net.mean()), median_trade=float(np.median(net)),
        win_rate=float((net > 0).mean()), avg_held=float(P[hcol].mean()),
        avg_basket=float(bask.mean()), worst_basket=float(bask.min()), best_basket=float(bask.max()),
        weeks_positive=float((bask > 0).mean()),
        picks_per_week=float(len(P) / len(weeks)),
        new_names=float(np.mean(new_share)) if new_share else None,
        open_baskets=float(np.ceil(P[hcol].mean() / 5)),
        trades_per_year=float(len(P) / len(weeks) * 52),
        avg_trade_lcb=float(net.mean() - 1.96 * net.std(ddof=1) / np.sqrt(len(net)))
        if len(net) > 1 else None,
    )  # fmt: skip
    # base rate: every liquid stock on the same weeks, each week weighted like the basket
    k = P.groupby("as_of").size()
    bt, bn = [], []
    sums, hits = np.zeros(reps), np.zeros(reps)
    for d, u in weeks:
        n = int(k.get(d, 0))
        tr = u[trc].to_numpy(dtype=float) - cost
        tc = (u[tcol].to_numpy() == 1).astype(float)
        bt.append(tc.mean() * n)
        bn.append(tr.mean() * n)
        sel = rng.integers(0, len(u), size=(reps, n))
        sums += tr[sel].sum(axis=1)
        hits += tc[sel].sum(axis=1)
    n = int(k.sum())
    out["base_touch"], out["base_trade"] = float(sum(bt) / n), float(sum(bn) / n)
    out["luck_trade"] = [float(x) for x in np.percentile(sums / n, [2.5, 50, 97.5])]
    out["luck_touch"] = [float(x) for x in np.percentile(hits / n, [2.5, 50, 97.5])]
    lo, _, hi = out["luck_trade"]
    v = out["avg_trade"]
    out["verdict"] = ("too_few" if len(P) < MIN_TRADES else
                      "above" if v > hi else "below" if v < lo else "inside")  # fmt: skip
    # the whole grid on the same picks (picks are chosen once; cells only change the exit rule)
    grid = {}
    for t2, h2 in _cells():
        c = P[f"trade{t2}_{h2}"].to_numpy(dtype=float)
        ok = np.isfinite(c)
        if not ok.any():
            continue
        ub = univ.loc[univ["as_of"].isin(P["as_of"])]
        grid[f"{t2}_{h2}"] = {
            "touch": float((P.loc[ok, f"touch{t2}_{h2}"] == 1).mean()),
            "avg_trade": float(c[ok].mean() - cost),
            "base_touch": float((ub[f"touch{t2}_{h2}"] == 1).mean()),
            "base_trade": float(ub[f"trade{t2}_{h2}"].mean() - cost),
        }
    out["grid"] = grid
    yr = P.assign(y=P["as_of"].dt.year, net=P[trc] - cost, hit=P[tcol] == 1).groupby("y")
    out["by_year"] = {str(y): {"trades": len(g), "avg_trade": float(g["net"].mean()),
                               "touch": float(g["hit"].mean())} for y, g in yr}  # fmt: skip
    return out


def run(rconn, wconn, market: str, signals_: list[str] | None = None, top: int = DEFAULT_TOP,
        target: int = DEFAULT_TARGET, h: int = DEFAULT_H, start=None, end=None,
        max_ret5: float | None = None, reps: int = REPS, store: bool = True) -> dict:  # fmt: skip
    """Evaluate the signals (default: every stored one) and store each result in signal_eval."""
    from . import signals as sg

    if target not in features.TOUCH_TARGETS or h not in features.TOUCH_H:
        raise ValueError(
            f"target must be one of {features.TOUCH_TARGETS}, horizon one of {features.TOUCH_H}"
        )
    names = signals_ or sg.names(rconn, market)
    days = week_days(rconn, market, start, end)
    res = {
        "market": market,
        "signals": {},
        "weeks": len(days),
        "ran_at": dt.datetime.now().isoformat(),
    }
    if not names or not days:
        res["reason"] = (
            "no signals or no feature days yet (run `jineeei features` and `jineeei signals`)"
        )
        return res
    lab, sig = load(rconn, market, days, names)
    cost = movers.COSTS[market]
    for nm in names:
        s = sig.loc[sig["signal"] == nm]
        r = evaluate_signal(lab, s, cost, top, target, h, max_ret5, reps)
        res["signals"][nm] = r
        if store and r.get("trades"):
            wconn.execute(
                "INSERT INTO signal_eval (market, signal, params, stats, verdict) VALUES (%s, %s, %s, %s, %s)",
                (market, nm, json.dumps(r["params"]),
                 json.dumps({k: v for k, v in r.items() if k != "params"}), r["verdict"]),
            )  # fmt: skip
    if store:
        wconn.commit()
    return res


def _pct(x, d=1) -> str:
    return (
        "  —  "
        if x is None or (isinstance(x, float) and not np.isfinite(x))
        else f"{x * 100:+.{d}f}%"
    )


def text_report(res: dict) -> str:
    m = res["market"]
    if not res["signals"]:
        return f"baskets {m}: {res.get('reason', 'nothing to evaluate')}"
    # the header describes the signal with the most trades (its weeks, its base rate)
    any_r = max((r for r in res["signals"].values() if r.get("trades")), key=lambda r: r["trades"],
                default=None)  # fmt: skip
    if any_r is None:
        return (
            f"baskets {m}: no week has target-touch labels yet ({res['weeks']} feature weeks stored). "
            f"Run `jineeei features --market {m}` once: it fills them for the stored days."
        )
    p = any_r["params"]
    lines = [
        f"Weekly baskets {m}: top {p['top']} each week, buy next open, +{p['target']}% target / "
        f"-{p['stop'] * 100:.0f}% stop / {p['horizon']} sessions, cost {p['cost'] * 100:.2f}%"
        + (
            f", skipping stocks up > {p['max_ret5'] * 100:.0f}% last week"
            if p.get("max_ret5")
            else ""
        ),
        (
            f"Weeks {any_r['first_week']} .. {any_r['last_week']} ({any_r['weeks']}). Base rate (every "
            f"liquid stock, same weeks): touch "
            f"{any_r['base_touch'] * 100:.0f}%, avg trade {_pct(any_r['base_trade'], 2)}."
        ),
        "",
        (
            f"{'signal':<28}{'trades':>7}{'touch':>7}{'stop':>6}{'avg':>8}{'luck band (95%)':>20}"
            f"{'verdict':>9}{'win':>6}{'worst wk':>9}{'new':>5}"
        ),
    ]
    order = sorted(res["signals"].items(), key=lambda kv: -(kv[1].get("avg_trade") or -9))
    for nm, r in order:
        if not r.get("trades"):
            lines.append(f"{nm:<28}{'0':>7}   (no complete week)")
            continue
        lo, _, hi = r["luck_trade"]
        lines.append(
            f"{nm:<28}{r['trades']:>7}{r['touch'] * 100:>6.0f}%{r['stopped'] * 100:>5.0f}%"
            f"{_pct(r['avg_trade'], 2):>8}{_pct(lo, 2) + '..' + _pct(hi, 2):>20}{r['verdict']:>9}"
            f"{r['win_rate'] * 100:>5.0f}%{_pct(r['worst_basket']):>9}"
            f"{(r['new_names'] or 0) * 100:>4.0f}%"
        )
    best = order[0]
    if best[1].get("grid"):
        lines += ["", f"Grid for {best[0]} (touch rate / avg trade after costs; base in brackets):"]
        for key, c in best[1]["grid"].items():
            t, h = key.split("_")
            lines.append(f"  +{t}% in {h:>2}: touch {c['touch'] * 100:3.0f}% ({c['base_touch'] * 100:.0f}%), "
                         f"avg {_pct(c['avg_trade'], 2)} ({_pct(c['base_trade'], 2)})")  # fmt: skip
        lines.append("By year: " + ", ".join(f"{y} {_pct(v['avg_trade'], 2)} ({v['trades']})"
                                             for y, v in best[1]["by_year"].items()))  # fmt: skip
    lines += ["", (f"A verdict needs {MIN_TRADES}+ trades. Weekly entries held {p['horizon']} sessions "
                  f"keep about {int(any_r['open_baskets'])} baskets open at once. Research, not advice.")]  # fmt: skip
    return "\n".join(lines)
