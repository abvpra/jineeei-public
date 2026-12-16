"""The Research studies the page used to compute inside a request, now stored.

The web process never runs one: `view()` returns the last stored run of a study with exactly these parameters (or a "not run yet" answer that carries
what the Run button must queue). `run_and_store()` is what the job-runner process executes (`jineeei study-run`): it computes with the same code as
before (web/services.py) and writes the result to `study_runs`. Parameters are normalised (defaults filled, types fixed) so the page and the job
agree on the key."""

from __future__ import annotations

import datetime as dt
import json
import time

from . import services

# kind -> the defaults of its parameters, the markets it exists for and the services function that computes it
KINDS: dict[str, dict] = {
    "event-study": {"label": "Event study", "markets": ("IN", "US"), "defaults": {"years": 3, "vol": 2.0, "horizon": 20, "deliv": None}},
    "movers": {"label": "Movers study", "markets": ("IN", "US"), "defaults": {"years": 5, "target": 0.10, "stop": 0.05, "top": 5, "horizon": 20, "exit_before": False}},
    "entry-timing": {"label": "Entry timing study", "markets": ("IN", "US"), "defaults": {"years": 5, "target": 0.10, "stop": 0.05, "top": 5, "horizon": 20}},
    "results": {"label": "Results study", "markets": ("IN", "US"), "defaults": {"years": 5}},
    "strong-results": {"label": "Strong-results rule", "markets": ("IN", "US"), "defaults": {"years": 5, "growth": 0.30, "drop": 0.20, "target": 0.15, "stop": 0.08, "hold": 20, "entry": "close_t0"}},
    "nowcast": {"label": "Results nowcast", "markets": ("IN",), "defaults": {"years": 5, "growth": 0.25, "need_accel": True, "need_margin": True}},
}


_FLOATS = {"deliv"}  # parameters whose default is None but that are numbers (30 and 30.0 must be the same key)


class UnknownStudy(KeyError):
    pass


def normalise(kind: str, market: str, params: dict | None) -> dict:
    """The parameters with defaults filled in and only the known keys kept (an unknown key is an error, never silently dropped)."""
    if kind not in KINDS:
        raise UnknownStudy(f"unknown study {kind!r}")
    if market not in KINDS[kind]["markets"]:
        raise UnknownStudy(f"{kind} does not exist for {market}")
    d = KINDS[kind]["defaults"]
    extra = set(params or {}) - set(d)
    if extra:
        raise UnknownStudy(f"unknown parameter(s) for {kind}: {', '.join(sorted(extra))}")
    out = dict(d)
    for k, v in (params or {}).items():
        if v is None or isinstance(d[k], bool):
            out[k] = v
        elif d[k] is not None:
            out[k] = type(d[k])(v)
        else:
            out[k] = float(v) if k in _FLOATS else v
    return out


def key_of(params: dict) -> str:
    return json.dumps(params, sort_keys=True, default=str)


def run_info(kind: str, market: str, params: dict) -> dict:
    """What the page's Run button sends back to POST /api/studies/run."""
    return {"kind": kind, "market": market, "params": params, "label": KINDS[kind]["label"]}


def view(conn, kind: str, market: str, params: dict | None) -> dict:
    """The last stored run of this study. Never computes. Raises NoData (carrying `run`) when there is none or the last run found nothing."""
    p = normalise(kind, market, params)
    row = conn.execute(
        "SELECT result, error, seconds, computed_at FROM study_runs WHERE kind = %s AND market = %s AND params_key = %s ORDER BY computed_at DESC, id DESC LIMIT 1",
        (kind, market, key_of(p))).fetchone()  # fmt: skip
    run = run_info(kind, market, p)
    if row is None:
        raise services.NoData(f"The {KINDS[kind]['label']} has not been run with these settings yet.", "Press Run: it is queued for the job runner and the page shows the result when it is done.", run=run)
    result, error, seconds, at = row
    if result is None:
        raise services.NoData(error or "The last run found nothing to study.", "Press Run to try again after the data has been collected.", run=run)
    return result | {"stored": {"computed_at": at.isoformat(timespec="seconds"), "seconds": None if seconds is None else round(float(seconds), 1), "run": run}}


def compute(conn, kind: str, market: str, params: dict) -> dict:
    """Runs the study with the services code (the job runner only). Raises NoData when there is not enough data."""
    p = params
    if kind == "event-study":
        return services.event_study(conn, market, p["years"], p["vol"], p["horizon"], p["deliv"])
    if kind == "movers":
        return services.movers_study(conn, market, p["years"], p["target"], p["stop"], p["top"], p["horizon"], p["exit_before"])
    if kind == "entry-timing":
        return services.entry_timing_study(conn, market, p["years"], p["target"], p["stop"], p["top"], p["horizon"])
    if kind == "results":
        return services.results_view(conn, market, p["years"])
    if kind == "strong-results":
        return services.strong_view(conn, market, p["years"], growth_qoq=p["growth"], growth_yoy=p["growth"], drop=p["drop"], target=p["target"], stop=p["stop"], hold=p["hold"], entry=p["entry"])
    if kind == "nowcast":
        return services.nowcast_view(conn, market, p["years"], growth=p["growth"], need_accel=p["need_accel"], need_margin=p["need_margin"])
    raise UnknownStudy(kind)


def run_and_store(conn, wconn, kind: str, market: str, params: dict | None) -> dict:
    """compute() on `conn` (read-only is fine), then save the outcome on `wconn`. Returns {"ok": bool, "seconds": float, "error": str|None}."""
    p = normalise(kind, market, params)
    t0 = time.monotonic()
    result = error = None
    try:
        result = compute(conn, kind, market, p)
    except services.NoData as e:
        error = e.message
    secs = time.monotonic() - t0
    wconn.execute(
        "INSERT INTO study_runs (kind, market, params_key, params, result, error, seconds, computed_at) VALUES (%s, %s, %s, %s::jsonb, %s::jsonb, %s, %s, %s)",
        (kind, market, key_of(p), json.dumps(p), None if result is None else json.dumps(result, default=str), error, secs, dt.datetime.now(dt.UTC)))  # fmt: skip
    wconn.execute("DELETE FROM study_runs WHERE kind = %s AND market = %s AND params_key = %s AND id NOT IN (SELECT id FROM study_runs WHERE kind = %s AND market = %s AND params_key = %s ORDER BY computed_at DESC, id DESC LIMIT 3)",
                  (kind, market, key_of(p), kind, market, key_of(p)))  # fmt: skip
    wconn.commit()
    return {"ok": result is not None, "seconds": secs, "error": error}
