"""Markets page > World: the data behind the chart, correlations, rolling correlation, decoupling table and the lead-lag card.

Everything is read-only (the page's connection is the read-only research connection). Series keys are checked against config/world.toml,
never passed on as free text.
"""

from __future__ import annotations

import datetime as dt

from ..collectors import world as collector
from ..research import regime, world_leadlag
from ..research import world_markets as wm

VIEWS = ("rebased", "pct", "ratio")
FREQS = ("daily", "weekly", "monthly")
PRESETS = [
    {"label": "NIFTY 50 / S&P 500", "num": "nifty50", "den": "spx"},
    {"label": "NIFTY 50 in US dollars", "num": "nifty50", "den": "usdinr"},
    {"label": "NIFTY BANK / NIFTY 50", "num": "niftybank", "den": "nifty50"},
    {"label": "Gold / S&P 500", "num": "gold", "den": "spx"},
]


class BadRequest(ValueError):
    pass


def keys_of(
    raw: str | list[str] | None, meta: dict, minimum: int = 1, maximum: int = 19
) -> list[str]:
    items = raw.split(",") if isinstance(raw, str) else (raw or [])
    ks = [k.strip() for k in items if isinstance(k, str) and k.strip()]
    ks = list(dict.fromkeys(ks))
    bad = [k for k in ks if k not in meta]
    if bad:
        raise BadRequest(f"Unknown series: {', '.join(bad[:3])}.")
    if not minimum <= len(ks) <= maximum:
        raise BadRequest(
            f"Pick {minimum}" + (f" to {maximum}" if maximum != minimum else "") + " series."
        )
    return ks


def catalog(conn) -> dict:
    cfg = collector.load_config()
    rows = conn.execute(
        "SELECT series, min(trade_date), max(trade_date), count(*), array_agg(DISTINCT source) FROM world_daily GROUP BY series"
    ).fetchall()
    have = {r[0]: r for r in rows}
    today = dt.date.today()
    limit = cfg["charts"]["min_gap_days"]
    out = []
    for s in cfg["series"]:
        r = have.get(s["key"])
        srcs = sorted(r[4]) if r else []
        out.append({"key": s["key"], "name": s["name"], "region": s["region"], "kind": s["kind"], "tz": s["tz"], "open_time": s.get("open_time") or None,
                    "close_time": s["close_time"], "note": s.get("note"), "rows": r[3] if r else 0, "first": str(r[1]) if r else None, "last": str(r[2]) if r else None,
                    "sources": srcs, "stand_in": bool(r and any(x.startswith(("alpaca_", "fred_")) and x.endswith(("SPY", "QQQ", "DIA", "proxy")) for x in srcs)),
                    "stale": (r is None) or (today - r[2]).days > limit + 2})  # fmt: skip
    return {"series": out, "defaults": cfg["charts"]["default_keys"], "ranges": list(wm.RANGE_DAYS), "views": list(VIEWS), "presets": PRESETS,
            "windows": cfg["correlation"]["windows"], "freqs": list(FREQS), "rolling_days": cfg["correlation"]["rolling_days"], "has_data": bool(rows)}  # fmt: skip


def _frames(conn, keys: list[str], days: int | None = None) -> tuple[dict, dict]:
    meta = wm.meta()
    start = None
    if days:  # counted back from the newest stored close, not from today: a late collector must not blank the chart
        last = conn.execute(
            "SELECT max(trade_date) FROM world_daily WHERE series = ANY(%s)", (list(keys),)
        ).fetchone()[0]
        start = (last - dt.timedelta(days=days)) if last else None
    frames = wm.load(conn, keys, start)
    return frames, {k: v["kind"] for k, v in meta.items()}


def chart(
    conn, keys: str, rng: str, view: str, num: str | None, den: str | None, log: bool, rebase: bool
) -> dict:
    meta = wm.meta()
    if rng not in wm.RANGE_DAYS:
        raise BadRequest("Range must be one of " + ", ".join(wm.RANGE_DAYS) + ".")
    if view not in VIEWS:
        raise BadRequest("View must be rebased, pct or ratio.")
    if view == "ratio":
        ks = keys_of([num, den], meta, 2, 2)
    else:
        ks = keys_of(keys, meta, 1, 8)
    frames, kinds = _frames(conn, ks, wm.RANGE_DAYS[rng] + 20)
    return wm.chart(
        frames,
        kinds,
        ks,
        rng,
        view,
        num,
        den,
        log,
        rebase,
        collector.load_config()["charts"]["min_gap_days"],
    )


def correlations(conn, keys: str, window: str, freq: str) -> dict:
    meta = wm.meta()
    if window not in wm.RANGE_DAYS:
        raise BadRequest("Window must be one of " + ", ".join(wm.RANGE_DAYS) + ".")
    if freq not in FREQS:
        raise BadRequest("Frequency must be daily, weekly or monthly.")
    ks = keys_of(keys, meta, 2, 19)
    ks_load = list(dict.fromkeys([*ks, wm.HOME]))
    frames, kinds = _frames(conn, ks_load, wm.RANGE_DAYS[window] + 60)
    if wm.HOME not in frames:
        return {
            "keys": [],
            "same": [],
            "aligned": [],
            "note": wm.SAME_NOTE,
            "empty": "No NIFTY 50 closes are stored yet: run the world collector.",
        }
    out = wm.correlation_matrix(frames, kinds, ks, window, freq)
    out["labels"] = [meta[k]["name"] for k in out["keys"]]
    return out


def rolling(conn, a: str, b: str, window: int, span: str, basis: str) -> dict:
    meta = wm.meta()
    cfg = collector.load_config()["correlation"]
    keys_of([a, b], meta, 2, 2)
    if span not in wm.RANGE_DAYS:
        raise BadRequest("Span must be one of " + ", ".join(wm.RANGE_DAYS) + ".")
    if basis not in ("aligned", "same"):
        raise BadRequest("Basis must be aligned or same.")
    if not 20 <= window <= 250:
        raise BadRequest("Window must be between 20 and 250 days.")
    frames, kinds = _frames(conn, list(dict.fromkeys([a, b, wm.HOME, "vix", "spx"])))
    if wm.HOME not in frames:
        return {
            "a": a,
            "b": b,
            "dates": [],
            "corr": [],
            "shade": {"vix": [], "drawdown": []},
            "empty": "No NIFTY 50 closes are stored yet.",
        }
    out = wm.rolling_correlation(
        frames,
        kinds,
        a,
        b,
        window,
        min(cfg["rolling_min"], window),
        span,
        basis,
        cfg["us_drawdown"],
    )
    out["names"] = [meta[a]["name"], meta[b]["name"]]
    return out


def decoupling(conn, a: str = "nifty50", b: str = "spx") -> dict:
    meta = wm.meta()
    keys_of([a, b], meta, 2, 2)
    cfg = collector.load_config()["decoupling"]
    frames, kinds = _frames(conn, [a, b, wm.HOME])
    if wm.HOME not in frames:
        return {"a": a, "b": b, "windows": {}, "note": "No NIFTY 50 closes are stored yet."}
    flows = regime.flows(conn, dt.date(2000, 1, 1), dt.date(2100, 1, 1))
    out = wm.decoupling(
        frames,
        kinds,
        flows,
        a=a,
        b=b,
        months=tuple(cfg["windows_months"]),
        min_move=cfg["min_move"],
        min_coverage=cfg["flow_min_coverage"],
    )
    out["names"] = [meta[a]["name"], meta[b]["name"]]
    return out


WHEN = {1: "tomorrow", 5: "next week (5 sessions)", 21: "next month (21 sessions)"}


def leadlag_card(conn) -> dict:
    """The 'Tomorrow / next week' card: each passing model's prediction with its check-period record, labelled experimental until the lane is approved."""
    from ..research import lanes

    lane_id = world_leadlag.load_config()["lane"]
    lane = lanes.registry(conn).get(lane_id) or {}
    approved = bool(lane.get("approved_by_owner")) and lane.get("status") in ("trusted", "lead")
    out = {
        "lane": {
            "id": lane_id,
            "status": lane.get("status", "experimental"),
            "approved": approved,
            "experimental": not approved,
        },
        "has_run": False,
    }
    r = world_leadlag.latest(conn)
    if not r or not r.get("ok"):
        return out | {
            "message": "The lead-lag study has not been run yet (jineeei world-study, or the Run buttons on Schedule health)."
        }
    night = world_leadlag.latest_scores(conn)
    by_key = {(x["target"], x["model"]): x for x in (night or {}).get("predictions", [])}
    wait_key = {(x["target"], x["model"]): x for x in (night or {}).get("waiting", [])}
    fit_date = r["stored_at"][:10]
    rows = []
    for p in r.get("passing", []):
        p = dict(p)
        p["when"] = WHEN.get(p.get("horizon"), f"next {p.get('horizon')} sessions")
        n = by_key.get((p["target"], p["model"]))
        if n:  # tonight's scoring from the stored fitted models: the prediction date and the fit date are different things
            p["live"] = {k: n[k] for k in ("signal", "direction", "for_date", "stale", "asia_gap_missing", "inputs_pending")}
            p["scored"] = {"as_of": night["as_of"], "closes_through": n["closes_through"], "fit_date": n["fit_date"], "trained_through": n.get("trained_through"), "source": "nightly"}
        elif (p["target"], p["model"]) in wait_key:  # an input has not closed yet tonight: nothing is scored, and the old study prediction is not shown as tonight's
            w = wait_key[(p["target"], p["model"])]
            p["live"] = None
            p["scored"] = {"as_of": night["as_of"], "closes_through": night.get("closes_through"), "fit_date": w["fit_date"], "trained_through": None, "source": "waiting", "waiting_for": w["waiting_for"]}
        elif p.get("live"):  # no nightly score yet: the study's own live prediction, fitted and predicted on the same day
            p["scored"] = {"as_of": fit_date, "closes_through": None, "fit_date": fit_date, "trained_through": None, "source": "study"}
        rows.append(p)
    return out | {"has_run": True, "nightly": None if not night else {"as_of": night["as_of"], "closes_through": night.get("closes_through"), "errors": night.get("errors", [])}, "run": {"id": r["run_id"], "stored_at": r["stored_at"], "window": r.get("window"), "config": r.get("config")}, "passing": rows,
                  "candidates": world_leadlag.best_candidates(r), "inverse": r.get("inverse"), "notes": r.get("notes", []), "lightgbm": r.get("lightgbm"),
                  "targets": {k: {"label": t["label"], "tradable": t.get("tradable"), "check_from": t.get("check_from"), "check_to": t.get("check_to"), "check_rows": t.get("check_rows"),
                                  "models_tried": t.get("models_tried"), "band": t.get("band"), "ok": t.get("ok"), "reason": t.get("reason")} for k, t in r["targets"].items()}}  # fmt: skip
