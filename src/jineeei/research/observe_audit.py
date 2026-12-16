"""`jineeei observe --audit`: the numbers behind the three questions the Observation page can raise, read straight from the stored rows so nothing is guessed.

1. How the completed cohort rows split (origin x fresh x status), so History / Live / Cohort (fresh) can be reconciled.
2. The meta model's folds: what the old equal-day plan did (sizes, purge gap, which block failed and why) next to the plan in force.
3. The benchmark of each row: the stock's path and the benchmark's path over the SAME two dates, with the cost on both sides, N sample rows, and the
   market's return per entry day (every row of one entry day shares one benchmark return, so a group that clusters on a few days implies a different
   "market" than one spread over many)."""

from __future__ import annotations

import datetime as dt

import numpy as np
import pandas as pd

from . import observe, observe_meta, observe_stats, returns


def partition(conn, market: str) -> dict:
    rows = conn.execute("SELECT kind, origin, fresh, status, count(*) FROM observation_cohorts WHERE market = %s GROUP BY 1, 2, 3, 4 ORDER BY 1, 2, 3, 4", (market,)).fetchall()
    return {"rows": [{"kind": k, "origin": o, "fresh": bool(f), "status": s, "n": int(n)} for k, o, f, s, n in rows]}


def folds_report(conn, market: str, cfg: dict) -> dict:
    df = observe_stats.load_frame(conn, market)
    m = cfg["meta"]
    cand = observe_meta.candidates(df, cfg) if len(df) else df
    ed = list(cand["entry_day"]) if len(cand) else []
    return {"label": observe_meta.label_of(cfg), "candidates": len(ed), "legacy": observe_meta.legacy_folds(ed, m) if ed else [], "plan": observe_meta.plan_folds(ed, m)}


def benchmark_report(conn, market: str, cfg: dict, n: int = 5, rcfg: dict | None = None, seed: int = 7) -> dict:
    """Group medians (ret10, bench10, ret10_x), the market per entry day, and `n` sample rows recomputed from the raw bars (not from the stored labels)."""
    rcfg = rcfg or returns.load_config()
    n_all, cost = int(cfg["path"]["sessions"]), returns.cost_of(rcfg, market)
    rows = conn.execute(
        "SELECT id, symbol, entry_day, kind, in_pool, ret10, bench10, ret10_x, label_version, bench_entry_date, bench_exit_date, bench_ref FROM observation_cohorts "
        "WHERE market = %s AND status = 'complete' ORDER BY entry_day, symbol", (market,)).fetchall()  # fmt: skip
    df = pd.DataFrame(rows, columns=["id", "symbol", "entry_day", "kind", "in_pool", "ret10", "bench10", "ret10_x", "label_version", "bench_entry_date", "bench_exit_date", "bench_ref"])
    out: dict = {"market": market, "benchmark": returns.benchmark_name(rcfg, market), "cost": cost, "label_version": int(rcfg["label"].get("version", 1)), "rows": len(df)}
    if df.empty:
        return out | {"groups": [], "days": [], "samples": []}
    for c in ("ret10", "bench10", "ret10_x"):
        df[c] = df[c].astype(float)
    groups = []
    for name, sub in (("cohort · whole pool", df[(df["kind"] == "cohort") & df["in_pool"]]), ("cohort · all", df[df["kind"] == "cohort"]), ("random liquid stocks", df[df["kind"] == "baseline"])):
        groups.append({"group": name, "n": len(sub), "ret10": _med(sub["ret10"]), "bench10": _med(sub["bench10"]), "ret10_x": _med(sub["ret10_x"]), "with_bench": int(sub["bench10"].notna().sum()),
                       "days": int(sub["entry_day"].nunique())})  # fmt: skip
    out["groups"] = groups
    by = df.groupby("entry_day").agg(n=("id", "size"), bench10=("bench10", "median"), bench_min=("bench10", "min"), bench_max=("bench10", "max"), ret10=("ret10", "median"))
    out["days"] = [{"entry_day": str(d.date() if hasattr(d, "date") else d), "n": int(r.n), "bench10": _f(r.bench10), "bench_spread": _f(r.bench_max - r.bench_min), "ret10": _f(r.ret10)} for d, r in by.iterrows()]
    out["old_version_rows"] = int((df["label_version"].fillna(0) < out["label_version"]).sum())
    out["samples"] = _samples(conn, market, df, n, n_all, cost, rcfg, seed)
    return out


def _med(s: pd.Series):
    s = s.dropna()
    return float(s.median()) if len(s) else None


def _f(x):
    return None if x is None or not np.isfinite(x) else float(x)


def _samples(conn, market: str, df: pd.DataFrame, n: int, n_all: int, cost: float, rcfg: dict, seed: int) -> list[dict]:
    pick = df[df["bench10"].notna()]
    if pick.empty or n <= 0:
        return []
    pick = pick.sample(min(n, len(pick)), random_state=seed).sort_values("entry_day")
    by, _ = observe.bars_by_symbol(conn, market, sorted(set(pick["symbol"])), min(pick["entry_day"]) + dt.timedelta(days=1), dt.date.today() + dt.timedelta(days=1))
    bars = returns.benchmark_bars(conn, market, min(pick["entry_day"]) - dt.timedelta(days=15), dt.date.today() + dt.timedelta(days=5), rcfg)
    out = []
    for r in pick.itertuples():
        g = by.get(r.symbol)
        if g is None:
            continue
        win = g[g["trade_date"] > r.entry_day].dropna(subset=["ao", "ac"]).head(n_all)
        if len(win) < n_all:
            continue
        e_date, x_date = win["trade_date"].iloc[0], win["trade_date"].iloc[n_all - 1]
        w = returns.bench_window(bars, e_date, x_date)
        s0, s1 = float(win["ao"].iloc[0]), float(win["ac"].iloc[n_all - 1])
        out.append({"symbol": r.symbol, "entry_day": str(r.entry_day), "stock_entry_date": str(e_date), "stock_exit_date": str(x_date), "stock_open": s0, "stock_close": s1,
                    "stock_ret_gross": s1 / s0 - 1, "stock_ret10": s1 / s0 - 1 - cost,
                    "bench_entry_date": str(w["entry_date"]) if w else None, "bench_exit_date": str(w["exit_date"]) if w else None, "bench_entry": w and w["entry"], "bench_exit": w and w["exit"],
                    "bench_ref": w and w["ref"], "bench_ret_gross": (w["exit"] / w["entry"] - 1) if w else None, "bench10": (w["exit"] / w["entry"] - 1 - cost) if w else None,
                    "stored": {"ret10": _f(r.ret10), "bench10": _f(r.bench10), "ret10_x": _f(r.ret10_x), "label_version": None if pd.isna(r.label_version) else int(r.label_version)}})  # fmt: skip
    return out


def audit(conn, market: str, cfg: dict | None = None, n: int = 5) -> dict:
    cfg = cfg or observe.effective_config(conn)
    return {"market": market, "partition": partition(conn, market), "folds": folds_report(conn, market, cfg), "benchmark": benchmark_report(conn, market, cfg, n)}


def _p(x, d=2) -> str:
    return "—" if x is None else f"{x * 100:+.{d}f}%"


def render(a: dict) -> str:
    L = [f"=== observe audit {a['market']} ==="]
    L.append("-- rows by kind / origin / fresh / status")
    L += [f"   {r['kind']:<9} {r['origin']:<8} {'fresh ' if r['fresh'] else 'repeat'} {r['status']:<9} {r['n']:>6}" for r in a["partition"]["rows"]]
    f = a["folds"]
    pl = f["plan"]
    L.append(f"-- meta model folds ({f['label']}, {f['candidates']} pool rows with the label)")
    L.append(f"   {pl['days']} entry days {pl['first_day']} .. {pl['last_day']}; purge {pl['purge_sessions']} sessions; need {pl['min_train_rows']} train / {pl['min_test_rows']} test rows")
    L.append("   old plan (equal days per block):")
    L += [f"     fold {x['fold']}: test {x['test_from']}..{x['test_to']} ({x['n_test']} rows), train before {x['train_before']} = {x['n_train']} rows" + ("  SKIPPED" if x["skipped"] else "") for x in f["legacy"]]
    L.append("   plan in force (expanding, by rows):" + (f" NO FOLD FITS: {pl['reason']}" if not pl["folds"] else ""))
    L += [f"     fold {x['fold']}: test {x['test_from']}..{x['test_to']} ({x['n_test']} rows), train before {x['train_before']} = {x['n_train']} rows, {x['n_purged']} purged" for x in pl["folds"]]
    b = a["benchmark"]
    L.append(f"-- benchmark {b['benchmark']}, cost {b['cost']:.2%} on both sides, label version {b['label_version']}; {b['rows']} completed rows, {b.get('old_version_rows', 0)} on an older version")
    L += [f"   {g['group']:<22} n={g['n']:>5} on {g['days']:>3} days | stock {_p(g['ret10'])}  market {_p(g['bench10'])}  beyond {_p(g['ret10_x'])}  ({g['with_bench']} with a benchmark)" for g in b.get("groups", [])]
    L.append("   market per entry day (every row of a day shares it):")
    L += [f"     {d['entry_day']}  rows {d['n']:>4}  market {_p(d['bench10'])}  spread {_p(d['bench_spread'])}  stock median {_p(d['ret10'])}" for d in b.get("days", [])]
    L.append(f"   {len(b.get('samples', []))} sample rows, recomputed from the raw bars:")
    for s in b.get("samples", []):
        L.append(f"     {s['symbol']} entry {s['stock_entry_date']} -> exit {s['stock_exit_date']}: stock open {s['stock_open']:.2f} close {s['stock_close']:.2f} gross {_p(s['stock_ret_gross'])} net {_p(s['stock_ret10'])}")
        L.append(f"         market {s['bench_entry_date']} ({s['bench_ref']}) {s['bench_entry']} -> {s['bench_exit_date']} {s['bench_exit']}: gross {_p(s['bench_ret_gross'])} net {_p(s['bench10'])}; stored {s['stored']}")  # fmt: skip
    return "\n".join(L)
